//! Nemotron-Labs-Image: a Nemotron-H LM (`nemotron_h.zig`) that writes an image as rows
//! of codebook tokens, which the L24SQ ViT (`l24sq_vit.zig`) decodes to pixels, one code
//! per 16x16 patch. The model card's infer.py is the reference.
//!
//! After the prompt the model writes <|img_start|>, the text "height=H width=W", then
//! H/16 rows each opened by <|vis_row|> and holding W/16 <|vis_i|> tokens (id =
//! vision_start + i), then <|img_end|>. The reference samples the whole vocabulary freely
//! and rejects any output that is malformed or whose header names another size; here
//! the grammar is enforced instead, which keeps only the outputs the reference would
//! accept: before <|img_start|> nothing of the image's own vocabulary may be drawn, the
//! size header for the requested size and every row marker and <|img_end|> are forced,
//! and a row's codes are drawn from the vision range alone (the softmax renormalized
//! over it, the full softmax as vLLM's top_k=-1).
//!
//! Sampled freely, the header names another size often enough at temperature 0.9 to
//! fail a render, more so below 1024x1024, and the codes written under a wrong header
//! are laid out for that size.

const std = @import("std");
const tp_core = @import("tp_core");
const chat_template = @import("../llm/chat_template.zig");

const Tokenizer = tp_core.tokenizer.Tokenizer;
const sample = tp_core.sample;

pub const patch = 16;

/// The model card's system prompt, verbatim.
pub const system_prompt = "Generate an image matching the requested resolution by detailing the color, " ++
    "quantity, text, shape, size, texture, spatial relationships of the objects and background.";

/// The ids of the image vocabulary.
pub const Vocab = struct {
    img_start: u32,
    img_end: u32,
    vis_row: u32,
    vision_start: u32,
    /// Exclusive.
    vision_end: u32,

    /// `codebook` is the decoder's codebook size, which the vision range must span.
    pub fn fromTokenizer(tok: *const Tokenizer, codebook: usize) !Vocab {
        const v: Vocab = .{
            .img_start = tok.specialId("<|img_start|>") orelse return error.NotAnImageModel,
            .img_end = tok.specialId("<|img_end|>") orelse return error.NotAnImageModel,
            .vis_row = tok.specialId("<|vis_row|>") orelse return error.NotAnImageModel,
            .vision_start = tok.specialId("<|vis_0|>") orelse return error.NotAnImageModel,
            .vision_end = 0,
        };
        var buf: [32]u8 = undefined;
        const last = try std.mem.print(&buf, "<|vis_{d}|>", .{codebook - 1});
        const last_id = tok.specialId(last) orelse return error.CodebookMismatch;
        if (last_id != v.vision_start + codebook - 1) return error.CodebookMismatch;
        var r = v;
        r.vision_end = last_id + 1;
        return r;
    }

    pub fn isVision(self: Vocab, id: u32) bool {
        return id >= self.vision_start and id < self.vision_end;
    }

    /// A vision code or one of the image framing tokens.
    pub fn isImage(self: Vocab, id: u32) bool {
        return self.isVision(id) or id == self.img_start or id == self.img_end or id == self.vis_row;
    }
};

/// Whether `store` is a Nemotron-Labs-Image language model: a Nemotron-H GGUF whose
/// vocabulary holds the image tokens. A chat checkpoint of the same architecture has
/// the same tensor names, so the vocabulary is the only tell.
pub fn isImageCheckpoint(store: tp_core.weights.WeightStore) bool {
    const g = switch (store) {
        .gguf => |g| g,
        else => return false,
    };
    const arch = g.getStr("general.architecture") orelse return false;
    if (!std.mem.eql(u8, arch, "nemotron_h_moe")) return false;
    const tokens = g.getArr("tokenizer.ggml.tokens") orelse return false;
    var it = tokens.iterate();
    while (it.next()) |v| switch (v) {
        .str => |t| if (std.mem.eql(u8, t, "<|img_start|>")) return true,
        else => return false,
    };
    return false;
}

pub fn checkSize(width: usize, height: usize) !void {
    if (width == 0 or height == 0 or width % patch != 0 or height % patch != 0) return error.SizeNotMultipleOf16;
}

/// The prompt infer.py builds: the system prompt, "Generate a WxH image.\n\n" + `prompt`
/// as the user turn, and the assistant turn opened with thinking off.
pub fn buildPrompt(
    gpa: std.mem.Allocator,
    tmpl: *const chat_template.ChatTemplate,
    tok: *const Tokenizer,
    width: usize,
    height: usize,
    prompt: []const u8,
    out: *std.ArrayList(u32),
) !void {
    try checkSize(width, height);
    const user = try gpa.print("Generate a {d}x{d} image.\n\n{s}", .{ width, height, prompt });
    defer gpa.free(user);
    const msgs = [_]chat_template.Message{
        .{ .role = .system, .content = system_prompt },
        .{ .role = .user, .content = user },
    };
    try tmpl.renderIds(tok, gpa, .{ .messages = &msgs, .add_generation_prompt = true, .enable_thinking = false }, out);
}

/// The size header the model writes after <|img_start|>: digits are single tokens and
/// " width" carries its space, so `Tokenizer.encode` of this text is the model's own
/// tokenization.
pub fn sizeHeader(buf: []u8, width: usize, height: usize) ![]u8 {
    return std.mem.print(buf, "height={d} width={d}", .{ height, width });
}

/// The context one render needs: the prompt, at most `preamble_max` free tokens, the
/// size header (no longer in tokens than in bytes), the rows and <|img_end|>.
pub fn contextNeed(prompt_len: usize, opts: Options) !usize {
    var buf: [64]u8 = undefined;
    const header = try sizeHeader(&buf, opts.width, opts.height);
    const rows = opts.height / patch;
    return prompt_len + opts.preamble_max + header.len + rows * (opts.width / patch + 1) + 1;
}

/// What the next token may be.
pub const Next = union(enum) {
    /// Anything but the image vocabulary other than <|img_start|>.
    preamble,
    /// A vision code.
    code,
    /// Exactly this id.
    forced: u32,
    done,
};

/// The image grammar as a state machine over emitted tokens.
pub const Grammar = struct {
    vocab: Vocab,
    rows: usize,
    cols: usize,
    /// Free tokens allowed before <|img_start|>, which is forced after them.
    preamble_max: usize,
    /// The size header's ids, forced after <|img_start|>.
    size: []const u32,
    preamble_len: usize = 0,
    started: bool = false,
    size_at: usize = 0,
    row: usize = 0,
    col: usize = 0,
    in_rows: bool = false,
    finished: bool = false,

    pub fn init(vocab: Vocab, width: usize, height: usize, preamble_max: usize, size: []const u32) Grammar {
        return .{ .vocab = vocab, .rows = height / patch, .cols = width / patch, .preamble_max = preamble_max, .size = size };
    }

    pub fn next(self: *const Grammar) Next {
        if (self.finished) return .done;
        if (!self.in_rows) {
            if (!self.started) return if (self.preamble_len >= self.preamble_max) .{ .forced = self.vocab.img_start } else .preamble;
            if (self.size_at < self.size.len) return .{ .forced = self.size[self.size_at] };
            return .{ .forced = self.vocab.vis_row };
        }
        if (self.col < self.cols) return .code;
        if (self.row + 1 < self.rows) return .{ .forced = self.vocab.vis_row };
        return .{ .forced = self.vocab.img_end };
    }

    /// Record an emitted token, which must be one `next` allowed.
    pub fn push(self: *Grammar, id: u32) !void {
        switch (self.next()) {
            .done => return error.GrammarDone,
            .forced => |f| if (id != f) return error.GrammarViolation,
            .code => if (!self.vocab.isVision(id)) return error.GrammarViolation,
            .preamble => if (self.vocab.isImage(id) and id != self.vocab.img_start) return error.GrammarViolation,
        }
        if (!self.in_rows) {
            if (!self.started) {
                if (id == self.vocab.img_start) self.started = true else self.preamble_len += 1;
            } else if (self.size_at < self.size.len) {
                self.size_at += 1;
            } else {
                self.in_rows = true;
            }
            return;
        }
        if (self.col < self.cols) {
            self.col += 1;
            return;
        }
        if (id == self.vocab.img_end) {
            self.finished = true;
            return;
        }
        self.row += 1;
        self.col = 0;
    }
};

pub const Options = struct {
    width: usize,
    height: usize,
    /// infer.py's 0.9; 0 is greedy.
    temperature: f32 = 0.9,
    seed: u64 = 42,
    preamble_max: usize = 48,
    stop: ?Stop = null,
};

/// Polled before every token: an error stops the render with it (a cancel, or an
/// unload requested while paused).
pub const Stop = struct {
    ctx: *anyopaque,
    poll: *const fn (ctx: *anyopaque) ?anyerror,
};

pub const Progress = struct {
    ctx: *anyopaque,
    /// Called after each finished row with every code written so far, row-major.
    row: *const fn (ctx: *anyopaque, done: usize, total: usize, codes: []const u32) void,
};

pub const Result = struct {
    /// rows * cols codebook indices, row-major.
    codes: []u32,
    /// Everything generated after the prompt.
    ids: []u32,

    pub fn deinit(self: *Result, gpa: std.mem.Allocator) void {
        gpa.free(self.codes);
        gpa.free(self.ids);
        self.* = undefined;
    }
};

/// Generate one image's codes. `model` is a stepper: `prefill(ids)` and
/// `step(io, ids, logits)`, its cache empty on entry.
pub fn generate(
    model: anytype,
    io: std.Io,
    gpa: std.mem.Allocator,
    tok: *const Tokenizer,
    vocab: Vocab,
    prompt_ids: []const u32,
    opts: Options,
    progress: ?Progress,
) !Result {
    try checkSize(opts.width, opts.height);
    if (prompt_ids.len == 0) return error.EmptyPrompt;
    var size_buf: [64]u8 = undefined;
    var size: std.ArrayList(u32) = .empty;
    defer size.deinit(gpa);
    try tok.encode(gpa, try sizeHeader(&size_buf, opts.width, opts.height), &size);
    var grammar = Grammar.init(vocab, opts.width, opts.height, opts.preamble_max, size.items);
    const n_codes = grammar.rows * grammar.cols;
    const codes = try gpa.alloc(u32, n_codes);
    errdefer gpa.free(codes);
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(gpa);
    try ids.ensureTotalCapacity(gpa, try contextNeed(0, opts));

    const logits = try gpa.alloc(f32, model.vocab());
    defer gpa.free(logits);
    var prng = std.Random.DefaultPrng.init(opts.seed);
    const rand = prng.random();

    if (prompt_ids.len > 1) try model.prefill(prompt_ids[0 .. prompt_ids.len - 1]);
    try model.step(io, prompt_ids[prompt_ids.len - 1 ..], logits);
    var n: usize = 0;
    while (true) {
        if (opts.stop) |s| if (s.poll(s.ctx)) |err| return err;
        const id: u32 = switch (grammar.next()) {
            .done => break,
            .forced => |f| f,
            .code => vocab.vision_start + sample.sampleFull(logits[vocab.vision_start..vocab.vision_end], opts.temperature, rand),
            .preamble => blk: {
                @memset(logits[vocab.vision_start..vocab.vision_end], -std.math.inf(f32));
                logits[vocab.img_end] = -std.math.inf(f32);
                logits[vocab.vis_row] = -std.math.inf(f32);
                break :blk sample.sampleFull(logits, opts.temperature, rand);
            },
        };
        try grammar.push(id);
        ids.appendAssumeCapacity(id);
        if (vocab.isVision(id)) {
            codes[n] = id - vocab.vision_start;
            n += 1;
            if (n % grammar.cols == 0) if (progress) |p| p.row(p.ctx, n / grammar.cols, grammar.rows, codes[0..n]);
        }
        // Feed the token, computing only the logits the next choice reads: the vision
        // rows for a code, none before a forced token.
        switch (grammar.next()) {
            .done => break,
            .forced => try model.prefill(&.{id}),
            .code => if (comptime @hasDecl(@TypeOf(model.*), "stepRows"))
                try model.stepRows(io, &.{id}, logits[vocab.vision_start..vocab.vision_end], vocab.vision_start)
            else
                try model.step(io, &.{id}, logits),
            .preamble => try model.step(io, &.{id}, logits),
        }
    }
    std.debug.assert(n == n_codes);
    return .{ .codes = codes, .ids = try ids.toOwnedSlice(gpa) };
}

test "the grammar forces the size header, the row markers and the end, and rejects what it does not allow" {
    const v: Vocab = .{ .img_start = 100, .img_end = 101, .vis_row = 102, .vision_start = 200, .vision_end = 300 };
    var g = Grammar.init(v, 32, 48, 8, &.{ 50, 51 });
    try std.testing.expectEqual(Next.preamble, g.next());
    try std.testing.expectError(error.GrammarViolation, g.push(250));
    try std.testing.expectError(error.GrammarViolation, g.push(102));
    try g.push(5);
    try g.push(100);
    try std.testing.expectEqual(Next{ .forced = 50 }, g.next());
    try std.testing.expectError(error.GrammarViolation, g.push(51));
    try g.push(50);
    try g.push(51);
    try std.testing.expectEqual(Next{ .forced = 102 }, g.next());
    try g.push(102);
    for (0..3) |r| {
        for (0..2) |_| {
            try std.testing.expectEqual(Next.code, g.next());
            try std.testing.expectError(error.GrammarViolation, g.push(5));
            try g.push(200 + @as(u32, @intCast(r)));
        }
        const want: u32 = if (r < 2) 102 else 101;
        try std.testing.expectEqual(Next{ .forced = want }, g.next());
        try std.testing.expectError(error.GrammarViolation, g.push(200));
        try g.push(want);
    }
    try std.testing.expectEqual(Next.done, g.next());
}

test "a preamble that runs long is closed by force" {
    const v: Vocab = .{ .img_start = 100, .img_end = 101, .vis_row = 102, .vision_start = 200, .vision_end = 300 };
    var g = Grammar.init(v, 16, 16, 2, &.{50});
    try g.push(5);
    try std.testing.expectEqual(Next.preamble, g.next());
    try g.push(6);
    try std.testing.expectEqual(Next{ .forced = 100 }, g.next());
    try g.push(100);
    try std.testing.expectEqual(Next{ .forced = 50 }, g.next());
    try g.push(50);
    try std.testing.expectEqual(Next{ .forced = 102 }, g.next());
}

/// A stepper whose logits favour, at each step, the token a fixed script names.
const ScriptModel = struct {
    script: []const u32,
    at: usize = 0,
    prefilled: usize = 0,

    fn vocab(_: *const ScriptModel) usize {
        return 160_000;
    }
    fn prefill(self: *ScriptModel, ids: []const u32) !void {
        // A token fed without logits still takes its place in the script.
        if (self.at > 0) self.at += ids.len else self.prefilled += ids.len;
    }
    fn step(self: *ScriptModel, _: std.Io, ids: []const u32, logits: []f32) !void {
        std.debug.assert(ids.len == 1);
        @memset(logits, 0);
        if (self.at < self.script.len) logits[self.script[self.at]] = 50;
        self.at += 1;
    }
};

test "generate writes the requested size header and follows the model inside the grammar" {
    const gpa = std.testing.allocator;
    var tok = try tp_core.tokenizer.Tokenizer.init(gpa);
    defer tok.deinit();
    // Past the base vocabulary, so the header text cannot collide with them.
    const v: Vocab = .{ .img_start = 152_000, .img_end = 152_001, .vis_row = 152_002, .vision_start = 152_100, .vision_end = 152_200 };
    var size: std.ArrayList(u32) = .empty;
    defer size.deinit(gpa);
    try tok.encode(gpa, "height=16 width=32", &size);
    // The model wants a row where the header goes, then code 7, then a text token where
    // a code must go (the grammar draws code 0 instead, the argmax of an all-zero range).
    var script: std.ArrayList(u32) = .empty;
    defer script.deinit(gpa);
    try script.append(gpa, v.img_start);
    try script.appendNTimes(gpa, v.vis_row, size.items.len);
    try script.appendSlice(gpa, &.{ v.vis_row, v.vision_start + 7, 5 });
    var m: ScriptModel = .{ .script = script.items };
    const Rows = struct {
        seen: [4]u32 = undefined,
        calls: usize = 0,
        fn row(c: *anyopaque, done: usize, total: usize, codes: []const u32) void {
            const self: *@This() = @ptrCast(@alignCast(c));
            std.debug.assert(total == 1 and codes.len == 2 * done);
            @memcpy(self.seen[0..codes.len], codes);
            self.calls += 1;
        }
    };
    var rows: Rows = .{};
    var r = try generate(&m, std.testing.io, gpa, &tok, v, &.{ 1, 2, 3 }, .{ .width = 32, .height = 16, .temperature = 0 }, .{ .ctx = &rows, .row = Rows.row });
    defer r.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 2), m.prefilled);
    try std.testing.expectEqualSlices(u32, &.{ 7, 0 }, r.codes);
    try std.testing.expectEqual(@as(usize, 1), rows.calls);
    try std.testing.expectEqualSlices(u32, &.{ 7, 0 }, rows.seen[0..2]);
    try std.testing.expectEqual(v.img_start, r.ids[0]);
    try std.testing.expectEqualSlices(u32, size.items, r.ids[1..][0..size.items.len]);
    try std.testing.expectEqual(v.vis_row, r.ids[1 + size.items.len]);
    try std.testing.expectEqual(v.img_end, r.ids[r.ids.len - 1]);
    try std.testing.expect(r.ids.len <= try contextNeed(0, .{ .width = 32, .height = 16 }));
}

pub const default_gguf = @import("build_options").model_root ++ "/checkpoints/nemotron-labs-image/Nemotron-Labs-Image-30B-A3B-q4_k.gguf";

test "the GGUF's tokenizer and template build the prompt and size header ids the model reads and writes" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    try @import("../test_gate.zig").requireModelFile(io, default_gguf);
    var g = try tp_core.gguf.Gguf.open(gpa, io, default_gguf);
    defer g.deinit();
    var tok = try Tokenizer.initFromGguf(gpa, &g);
    defer tok.deinit();
    var tmpl = (try chat_template.ChatTemplate.fromGguf(gpa, &g)) orelse return error.NoChatTemplate;
    defer tmpl.deinit();

    const Fixture = struct {
        framing: struct { @"<|img_start|>": u32, @"<|img_end|>": u32, @"<|vis_row|>": u32 },
        vision_start: u32,
        vision_end: u32,
        cases: []const struct { width: usize, height: usize, prompt: []const u8, ids: []const u32 },
    };
    const parsed = try std.json.parseFromSlice(Fixture, gpa, @embedFile("assets/nemotron_image_prompt.json"), .{ .ignore_unknown_fields = true });
    defer parsed.deinit();
    const f = parsed.value;

    const v = try Vocab.fromTokenizer(&tok, f.vision_end - f.vision_start);
    try std.testing.expectEqual(f.framing.@"<|img_start|>", v.img_start);
    try std.testing.expectEqual(f.framing.@"<|img_end|>", v.img_end);
    try std.testing.expectEqual(f.framing.@"<|vis_row|>", v.vis_row);
    try std.testing.expectEqual(f.vision_start, v.vision_start);
    try std.testing.expectEqual(f.vision_end, v.vision_end);

    for (f.cases) |c| {
        var ids: std.ArrayList(u32) = .empty;
        defer ids.deinit(gpa);
        try buildPrompt(gpa, &tmpl, &tok, c.width, c.height, c.prompt, &ids);
        errdefer {
            const got = tok.decodeAlloc(gpa, ids.items) catch "";
            std.debug.print("prompt {s}\n got {any}\nwant {any}\n{s}\n", .{ c.prompt, ids.items, c.ids, got });
        }
        try std.testing.expectEqualSlices(u32, c.ids, ids.items);
    }

    // The ids the model wrote after <|img_start|> at greedy, which the forced header
    // must reproduce.
    const written = [_]struct { w: usize, h: usize, ids: []const u32 }{
        .{ .w = 1024, .h = 1024, .ids = &.{ 7911, 1061, 1049, 1048, 1050, 1052, 5465, 1061, 1049, 1048, 1050, 1052 } },
        .{ .w = 1152, .h = 1728, .ids = &.{ 7911, 1061, 1049, 1055, 1050, 1056, 5465, 1061, 1049, 1049, 1053, 1050 } },
    };
    for (written) |c| {
        var buf: [64]u8 = undefined;
        var ids: std.ArrayList(u32) = .empty;
        defer ids.deinit(gpa);
        try tok.encode(gpa, try sizeHeader(&buf, c.w, c.h), &ids);
        try std.testing.expectEqualSlices(u32, c.ids, ids.items);
    }
}

pub const Params = struct {
    prompt: []const u8,
    seed: u64,
    width: usize,
    height: usize,
    temperature: f32,
    model: []const u8,
    model_hash: []const u8 = "",
    decoder: []const u8,
    version: []const u8 = "",
};

/// The PNG `parameters` block: A1111's field names where A1111 has the field, and
/// `Temperature`, which it has no sampler of this kind to need.
pub fn paramsText(gpa: std.mem.Allocator, p: Params) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.print(gpa, "{s}\nSeed: {d}, Size: {d}x{d}, Temperature: {d}, Model: {s}", .{ p.prompt, p.seed, p.width, p.height, p.temperature, p.model });
    if (p.model_hash.len > 0) try out.print(gpa, ", Model hash: {s}", .{p.model_hash});
    try out.print(gpa, ", VAE: {s}", .{p.decoder});
    if (p.version.len > 0) try out.print(gpa, ", Version: TensorPencil {s}", .{p.version});
    return out.toOwnedSlice(gpa);
}

test "paramsText writes what the render used" {
    const t = try paramsText(std.testing.allocator, .{ .prompt = "a fox", .seed = 7, .width = 1024, .height = 880, .temperature = 0.9, .model = "nemo", .model_hash = "abcdef0123", .decoder = "tok", .version = "1.2" });
    defer std.testing.allocator.free(t);
    try std.testing.expectEqualStrings("a fox\nSeed: 7, Size: 1024x880, Temperature: 0.9, Model: nemo, Model hash: abcdef0123, VAE: tok, Version: TensorPencil 1.2", t);
}
