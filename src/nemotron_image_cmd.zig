//! `nemotron-image`: one Nemotron-Labs-Image render on the CPU, prompt to PNG. The LM
//! writes the codes (`models/nemotron_image.zig`) and the L24SQ ViT decodes them.
//! `--codes-out` saves the codes and `--codes-in` decodes saved ones without the LM.

const std = @import("std");
const Io = std.Io;
const tp = @import("TensorPencil");
const nemotron_h = tp.models.nemotron_h;
const nimg = tp.models.nemotron_image;
const l24sq = tp.models.l24sq_vit;
const nemotron_h_cuda = tp.models.nemotron_h_cuda;
const chat_template = tp.llm.chat_template;

const usage =
    \\usage: nemotron-image --model <lm.gguf> --decoder <tokenizer.safetensors> --prompt <text>
    \\         [--width 1024] [--height 1024] [--seed 42] [--temp 0.9] [--out out.png]
    \\         [--codes-out codes.json] [--codes-in codes.json] [--no-hash]
    \\         [--backend cpu|zig-cuda|cuda]
    \\         [--probe N]   greedy N tokens with no grammar, each with its top logits
    \\         [--chat TEXT]  a plain user turn, greedy, no image grammar, printed as text
    \\         [--gemv-bench] time the decode GEMVs at this model's shapes on CUDA
    \\         [--bench N]   time rounds of prefill + N greedy decode steps, with hashes
    \\                       of the ids and logits that an exact change leaves alone
    \\         [--check N]   the device forward against the CPU's over the prompt and N
    \\                       greedy steps; non-zero exit when they disagree
    \\         [--check-control N]  the same comparison of the CPU against itself with
    \\                       exact activations: the noise floor --check is read against
    \\
;

const Backend = enum { cpu, @"zig-cuda", cuda };

const Codes = struct { height: usize, width: usize, codes: []const u32 };

pub fn cli(gpa: std.mem.Allocator, io: Io, stdout: *Io.Writer, args: []const []const u8) !void {
    var model_path: []const u8 = "";
    var decoder_path: []const u8 = "";
    var prompt: []const u8 = "";
    var out_path: []const u8 = "nemotron_image.png";
    var codes_out: []const u8 = "";
    var codes_in: []const u8 = "";
    var opts: nimg.Options = .{ .width = 1024, .height = 1024 };
    var hash = true;
    var probe: usize = 0;
    var bench: usize = 0;
    var chat_text: []const u8 = "";
    var gemv_bench = false;
    var check: usize = 0;
    var control = false;
    var backend: Backend = .cpu;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--no-hash")) {
            hash = false;
            continue;
        }
        if (std.mem.eql(u8, a, "--gemv-bench")) {
            gemv_bench = true;
            continue;
        }
        if (i + 1 >= args.len) return usageError(stdout);
        const v = args[i + 1];
        i += 1;
        if (std.mem.eql(u8, a, "--model")) {
            model_path = v;
        } else if (std.mem.eql(u8, a, "--decoder")) {
            decoder_path = v;
        } else if (std.mem.eql(u8, a, "--prompt")) {
            prompt = v;
        } else if (std.mem.eql(u8, a, "--out")) {
            out_path = v;
        } else if (std.mem.eql(u8, a, "--codes-out")) {
            codes_out = v;
        } else if (std.mem.eql(u8, a, "--codes-in")) {
            codes_in = v;
        } else if (std.mem.eql(u8, a, "--width")) {
            opts.width = try std.fmt.parseInt(usize, v, 10);
        } else if (std.mem.eql(u8, a, "--height")) {
            opts.height = try std.fmt.parseInt(usize, v, 10);
        } else if (std.mem.eql(u8, a, "--seed")) {
            opts.seed = try std.fmt.parseInt(u64, v, 10);
        } else if (std.mem.eql(u8, a, "--temp")) {
            opts.temperature = try std.fmt.parseFloat(f32, v);
        } else if (std.mem.eql(u8, a, "--check")) {
            check = try std.fmt.parseInt(usize, v, 10);
        } else if (std.mem.eql(u8, a, "--check-control")) {
            check = try std.fmt.parseInt(usize, v, 10);
            control = true;
        } else if (std.mem.eql(u8, a, "--backend")) {
            backend = std.meta.stringToEnum(Backend, v) orelse return usageError(stdout);
        } else if (std.mem.eql(u8, a, "--chat")) {
            chat_text = v;
        } else if (std.mem.eql(u8, a, "--bench")) {
            bench = try std.fmt.parseInt(usize, v, 10);
        } else if (std.mem.eql(u8, a, "--probe")) {
            probe = try std.fmt.parseInt(usize, v, 10);
        } else return usageError(stdout);
    }
    if (gemv_bench) return gemvBench(gpa, io, stdout);
    if (chat_text.len > 0) prompt = chat_text;
    if (decoder_path.len == 0 or (codes_in.len == 0 and (model_path.len == 0 or prompt.len == 0))) return usageError(stdout);
    try nimg.checkSize(opts.width, opts.height);

    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var ph = Phases.start(io, stdout);
    var dst = try tp.safetensors.SafeTensors.open(gpa, io, decoder_path);
    defer dst.deinit();
    var decoder = try l24sq.Model.load(gpa, .{ .safetensors = &dst });
    defer decoder.deinit();
    ph.lap("decoder");

    // Outlives the language model, whose weights leave the device before the decode.
    const be: ?*tp.gpu.cuda.Backend = switch (backend) {
        .cpu => null,
        .@"zig-cuda" => try tp.gpu.cuda.Backend.init(gpa),
        .cuda => try tp.gpu.cuda.Backend.initLibs(gpa),
    };
    defer if (be) |b| b.deinit();

    var codes: []const u32 = undefined;
    var params: []u8 = "";
    if (codes_in.len > 0) {
        const bytes = try Io.Dir.cwd().readFileAlloc(io, codes_in, arena, .limited(64 << 20));
        const saved = try std.json.parseFromSliceLeaky(Codes, arena, bytes, .{});
        opts.width = saved.width;
        opts.height = saved.height;
        codes = saved.codes;
    } else {
        var g = try tp.gguf.Gguf.open(gpa, io, model_path);
        defer g.deinit();
        ph.lap("gguf open");
        var tok = try tp.tokenizer.Tokenizer.initFromGguf(gpa, &g);
        defer tok.deinit();
        ph.lap("tokenizer");
        var tmpl = (try chat_template.ChatTemplate.fromGguf(gpa, &g)) orelse return error.NoChatTemplate;
        defer tmpl.deinit();
        ph.lap("template");
        const vocab = try nimg.Vocab.fromTokenizer(&tok, decoder.cfg.codebook);
        var prompt_ids: std.ArrayList(u32) = .empty;
        defer prompt_ids.deinit(gpa);
        if (chat_text.len > 0) {
            const msgs = [_]chat_template.Message{.{ .role = .user, .content = chat_text }};
            try tmpl.renderIds(&tok, gpa, .{ .messages = &msgs, .add_generation_prompt = true, .enable_thinking = false }, &prompt_ids);
        } else try nimg.buildPrompt(gpa, &tmpl, &tok, opts.width, opts.height, prompt, &prompt_ids);

        var lm = try nemotron_h.Model.load(gpa, &g);
        defer lm.deinit();
        ph.lap("model");
        const grid = (opts.width / nimg.patch) * (opts.height / nimg.patch);
        const ctx = try nimg.contextNeed(prompt_ids.items.len, opts);
        try stdout.print("prompt {d} tokens, {d}x{d} = {d} codes, {s}\n", .{ prompt_ids.items.len, opts.width, opts.height, grid, @tagName(backend) });
        try stdout.flush();

        var cpu = if (backend == .cpu or check > 0 or control) try nemotron_h.CpuModel.init(gpa, io, &lm, .fixed(ctx)) else null;
        defer if (cpu) |*m| m.deinit();
        if (be != null) ph.lap("cuda context");
        var dev = if (be) |b| try nemotron_h_cuda.CudaLM.init(gpa, io, b, &lm, .fixed(ctx)) else null;
        defer if (dev) |*m| m.deinit();
        if (dev) |*m| {
            ph.lap("device init");
            const bytes = try m.warmWeights();
            const t0 = ph.t;
            ph.lap("weights to the device");
            const s = @as(f64, @floatFromInt(ph.t - t0)) / 1e9;
            try stdout.print("[load] {d:.2} GB at {d:.2} GB/s\n", .{ @as(f64, @floatFromInt(bytes)) / 1e9, @as(f64, @floatFromInt(bytes)) / 1e9 / s });
        }

        if (control) {
            var exact: ExactCpu = .{ .m = try nemotron_h.CpuModel.init(gpa, io, &lm, .fixed(ctx)) };
            defer exact.m.deinit();
            return checkBackends(&cpu.?, &exact, io, gpa, stdout, &tok, prompt_ids.items, check);
        }
        if (check > 0) return checkBackends(&cpu.?, &(dev orelse return error.CheckNeedsADevice), io, gpa, stdout, &tok, prompt_ids.items, check);
        if (chat_text.len > 0) {
            if (dev) |*m| return chatTurn(m, io, gpa, stdout, &tok, prompt_ids.items, 400);
            return chatTurn(&cpu.?, io, gpa, stdout, &tok, prompt_ids.items, 400);
        }
        if (bench > 0) {
            if (dev) |*m| return benchDecode(m, io, gpa, stdout, prompt_ids.items, bench);
            return benchDecode(&cpu.?, io, gpa, stdout, prompt_ids.items, bench);
        }
        if (probe > 0) {
            if (dev) |*m| return probeTokens(m, io, gpa, stdout, &tok, prompt_ids.items, probe);
            return probeTokens(&cpu.?, io, gpa, stdout, &tok, prompt_ids.items, probe);
        }
        var pr: ProgressPrinter = .{ .io = io, .out = stdout, .t0 = Io.Clock.awake.now(io).nanoseconds, .cols = opts.width / nimg.patch };
        const progress: nimg.Progress = .{ .ctx = &pr, .row = ProgressPrinter.row };
        var r = if (dev) |*m|
            try nimg.generate(m, io, gpa, &tok, vocab, prompt_ids.items, opts, progress)
        else
            try nimg.generate(&cpu.?, io, gpa, &tok, vocab, prompt_ids.items, opts, progress);
        defer r.deinit(gpa);
        codes = try arena.dupe(u32, r.codes);
        if (codes_out.len > 0) {
            var buf: Io.Writer.Allocating = .init(arena);
            try std.json.Stringify.value(Codes{ .height = opts.height, .width = opts.width, .codes = codes }, .{}, &buf.writer);
            try Io.Dir.cwd().writeFile(io, .{ .sub_path = codes_out, .data = buf.written() });
        }
        var hashes: tp.pipeline.HashCache = .{ .compute = hash };
        defer hashes.deinit(arena);
        params = try nimg.paramsText(arena, .{
            .prompt = prompt,
            .seed = opts.seed,
            .width = opts.width,
            .height = opts.height,
            .temperature = opts.temperature,
            .model = stem(model_path),
            .model_hash = hashes.autoV2(arena, io, model_path),
            .decoder = stem(decoder_path),
            .version = @import("version").string,
        });
    }

    const gh = opts.height / nimg.patch;
    const gw = opts.width / nimg.patch;
    if (codes.len != gh * gw) return error.CodeCountMismatch;
    const rgb = try arena.alloc(u8, 3 * opts.width * opts.height);
    const t0 = Io.Clock.awake.now(io).nanoseconds;
    if (be) |b| {
        const used0 = b.deviceUsed();
        b.resetUsedPeak();
        try tp.models.l24sq_vit_cuda.decode(&decoder, b, io, gpa, codes, gh, gw, rgb);
        try stdout.print("decoded in {d:.2}s (cuda), {d} MiB of VRAM at its peak\n", .{ secondsSince(io, t0), (b.usedPeak() - used0) >> 20 });
    } else {
        try decoder.decode(io, gpa, codes, gh, gw, rgb);
        try stdout.print("decoded in {d:.2}s (cpu)\n", .{secondsSince(io, t0)});
    }
    var png: std.ArrayList(u8) = .empty;
    const texts: []const tp.image.TextChunk = if (params.len > 0) &.{.{ .keyword = "parameters", .text = params }} else &.{};
    try tp.image.encodePngRgbText(arena, &png, rgb, opts.width, opts.height, texts);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = out_path, .data = png.items });
    try stdout.print("wrote {s}\n", .{out_path});
    try stdout.flush();
}

/// The decode GEMVs at this model's q5_0 shapes, and llama.cpp's reference shape, in
/// GB/s of weight read: the dense dp4a GEMV and the routed one over 6 experts.
fn gemvBench(gpa: std.mem.Allocator, io: Io, stdout: *Io.Writer) !void {
    const be = try tp.gpu.cuda.Backend.init(gpa);
    defer be.deinit();
    const Shape = struct { name: []const u8, rows: usize, cols: usize, experts: usize };
    const shapes = [_]Shape{
        .{ .name = "llama.cpp ref 4096x14336", .rows = 4096, .cols = 14336, .experts = 0 },
        .{ .name = "ssm_in 10304x2688", .rows = 10304, .cols = 2688, .experts = 0 },
        .{ .name = "shared up 3712x2688", .rows = 3712, .cols = 2688, .experts = 0 },
        .{ .name = "shared down 2688x3712", .rows = 2688, .cols = 3712, .experts = 0 },
        .{ .name = "experts up 6x1856x2688", .rows = 1856, .cols = 2688, .experts = 128 },
        .{ .name = "experts down 6x2688x1856", .rows = 2688, .cols = 1856, .experts = 128 },
    };
    const dt: tp.DType = .q5_0;
    var prng = std.Random.DefaultPrng.init(7);
    const rnd = prng.random();
    const reps = 200;
    for (shapes) |sh| {
        const n_w = if (sh.experts > 0) sh.experts else 1;
        const per = dt.storageBytes(sh.rows * sh.cols);
        const w = try gpa.alloc(u8, n_w * per);
        defer gpa.free(w);
        rnd.bytes(w);
        tp.quants.pinScales(dt, w, 0x2A66, 0x251F);
        const xh = try gpa.alloc(f32, sh.cols);
        defer gpa.free(xh);
        for (xh) |*v| v.* = rnd.floatNorm(f32);
        var x_d = try be.tensorCreate(sh.cols * 4);
        defer be.tensorDestroy(&x_d);
        try be.tensorUpload(x_d, std.mem.sliceAsBytes(xh));
        const slots = 6;
        var y_d = try be.tensorCreate((slots + 64) * sh.rows * 4);
        defer be.tensorDestroy(&y_d);
        var q8 = try be.tensorCreate(sh.cols / 32 * 40);
        defer be.tensorDestroy(&q8);
        if (sh.experts > 0) {
            var ids: [slots]u32 = .{ 3, 17, 40, 77, 101, 126 };
            try be.tensorUpload(y_d.slice(0, slots * 4), std.mem.sliceAsBytes(&ids));
        }
        var best: f64 = std.math.inf(f64);
        for (0..5) |_| {
            var sink: [1]f32 = undefined;
            try be.tensorDownload(y_d.slice(0, 4), std.mem.sliceAsBytes(&sink));
            const t0 = Io.Clock.awake.now(io).nanoseconds;
            for (0..reps) |_| {
                if (sh.experts > 0) {
                    try be.opQuantizeQ81Rows(x_d, q8, 1, sh.cols);
                    try be.opGemvExperts(dt, y_d, 64, q8, true, w, 1, sh.rows, sh.cols, slots, slots);
                } else {
                    try be.opGemvQuantizeX(x_d, sh.cols);
                    try be.opGemvQuantDualQ8(dt, y_d, w, 1, sh.rows, sh.cols);
                }
            }
            try be.tensorDownload(y_d.slice(0, 4), std.mem.sliceAsBytes(&sink));
            best = @min(best, @as(f64, @floatFromInt(Io.Clock.awake.now(io).nanoseconds - t0)) / reps);
        }
        const copies: usize = if (sh.experts > 0) slots else 1;
        const bytes: f64 = @floatFromInt(per * copies);
        try stdout.print("{s:<28} {d:7.1} us  {d:6.0} GB/s\n", .{ sh.name, best / 1e3, bytes / best });
        try stdout.flush();
    }
}

/// Greedy text after `prompt` until the end of the turn or `max` tokens, printed as it
/// decodes.
fn chatTurn(model: anytype, io: Io, gpa: std.mem.Allocator, stdout: *Io.Writer, tok: *const tp.tokenizer.Tokenizer, prompt: []const u32, max: usize) !void {
    const logits = try gpa.alloc(f32, model.vocab());
    defer gpa.free(logits);
    try model.prefill(prompt[0 .. prompt.len - 1]);
    try model.step(io, prompt[prompt.len - 1 ..], logits);
    for (0..max) |_| {
        const id = tp.sample.argmax(logits);
        if (id == tok.turn_end or (tok.eos != null and id == tok.eos.?)) break;
        const piece = try tok.decodeAlloc(gpa, &.{id});
        defer gpa.free(piece);
        try stdout.writeAll(piece);
        try stdout.flush();
        try model.step(io, &.{id}, logits);
    }
    try stdout.writeAll("\n");
}

/// Rounds of (reset, prefill, `n` greedy steps through `step`), the first a warm-up.
fn benchDecode(model: anytype, io: Io, gpa: std.mem.Allocator, stdout: *Io.Writer, prompt: []const u32, n: usize) !void {
    const logits = try gpa.alloc(f32, model.vocab());
    defer gpa.free(logits);
    const ids = try gpa.alloc(u32, n);
    defer gpa.free(ids);
    for (0..4) |round| {
        const r = model.resetCache();
        if (@typeInfo(@TypeOf(r)) == .error_union) try r;
        const t0 = Io.Clock.awake.now(io).nanoseconds;
        try model.prefill(prompt[0 .. prompt.len - 1]);
        try model.step(io, prompt[prompt.len - 1 ..], logits);
        const t1 = Io.Clock.awake.now(io).nanoseconds;
        for (ids) |*id| {
            id.* = tp.sample.argmax(logits);
            try model.step(io, &.{id.*}, logits);
        }
        const t2 = Io.Clock.awake.now(io).nanoseconds;
        const pp = @as(f64, @floatFromInt(prompt.len)) / (@as(f64, @floatFromInt(t1 - t0)) / 1e9);
        const tg = @as(f64, @floatFromInt(n)) / (@as(f64, @floatFromInt(t2 - t1)) / 1e9);
        try stdout.print("bench round {d}{s}: pp {d} @ {d:.1} tok/s, tg {d} @ {d:.2} tok/s ({d:.2} ms/token), ids {x:0>16}, logits {x:0>16}\n", .{
            round,                                                 if (round == 0) " (warm-up)" else "",
            prompt.len,                                            pp,
            n,                                                     tg,
            1000 / tg,                                             std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(ids)),
            std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(logits)),
        });
        try stdout.flush();
    }
}

/// Greedy, ungated: what the model writes on its own, for comparing against another
/// engine on the same file.
fn probeTokens(model: anytype, io: Io, gpa: std.mem.Allocator, stdout: *Io.Writer, tok: *const tp.tokenizer.Tokenizer, prompt: []const u32, n: usize) !void {
    const logits = try gpa.alloc(f32, model.vocab());
    defer gpa.free(logits);
    try model.prefill(prompt[0 .. prompt.len - 1]);
    try model.step(io, prompt[prompt.len - 1 ..], logits);
    for (0..n) |_| {
        var top: [5]tp.sample.Candidate = undefined;
        const sel = tp.sample.topK(logits, &top);
        for (sel) |c| {
            const piece = try tok.decodeAlloc(gpa, &.{c.id});
            defer gpa.free(piece);
            try stdout.print(" {d}({s})={d:.3}", .{ c.id, piece, c.logit });
        }
        try stdout.writeAll("\n");
        try stdout.flush();
        try model.step(io, &.{sel[0].id}, logits);
    }
}

/// The device forward against the CPU's: both prefill the prompt, then take `n` steps
/// on the CPU's greedy tokens. Each step's logits are compared by their largest gap
/// against their spread, and by whether the two pick the same token.
fn checkBackends(cpu: *nemotron_h.CpuModel, dev: anytype, io: Io, gpa: std.mem.Allocator, stdout: *Io.Writer, tok: *const tp.tokenizer.Tokenizer, prompt: []const u32, n: usize) !void {
    const vocab = cpu.vocab();
    const a = try gpa.alloc(f32, vocab);
    defer gpa.free(a);
    const b = try gpa.alloc(f32, vocab);
    defer gpa.free(b);
    try cpu.prefill(prompt[0 .. prompt.len - 1]);
    try dev.prefill(prompt[0 .. prompt.len - 1]);
    var id = prompt[prompt.len - 1];
    var worst: f64 = 0;
    var flips: usize = 0;
    for (0..n + 1) |i| {
        try cpu.step(io, &.{id}, a);
        try dev.step(io, &.{id}, b);
        var gap: f64 = 0;
        var sum: f64 = 0;
        var sq: f64 = 0;
        for (a, b) |x, y| {
            gap = @max(gap, @abs(@as(f64, x) - y));
            sum += x;
            sq += @as(f64, x) * x;
        }
        const mean = sum / @as(f64, @floatFromInt(vocab));
        const sd = @sqrt(@max(sq / @as(f64, @floatFromInt(vocab)) - mean * mean, 1e-30));
        const ta = tp.sample.argmax(a);
        const tb = tp.sample.argmax(b);
        if (ta != tb) flips += 1;
        worst = @max(worst, gap / sd);
        const piece = try tok.decodeAlloc(gpa, &.{ta});
        defer gpa.free(piece);
        try stdout.print("step {d}: max gap {d:.4} ({d:.4} of the logit spread), top {d}({s}) / {d}{s}\n", .{ i, gap, gap / sd, ta, piece, tb, if (ta == tb) "" else "  DIFFERS" });
        try stdout.flush();
        id = ta;
    }
    // Quantizing each GEMV's activation to q8 moves this model's logits by up to ~0.4 of
    // their spread (--check-control on the q4_k file), so two q8 paths differ by ~0.6.
    const ok = worst < 1.0 and flips == 0;
    try stdout.print("{s}: worst gap {d:.4} of the spread, {d} top-token flips\n", .{ if (ok) "PASS" else "FAIL", worst, flips });
    try stdout.flush();
    if (!ok) return error.DeviceMismatch;
}

/// A CPU stepper whose block-quant GEMMs keep their activations f32.
const ExactCpu = struct {
    m: nemotron_h.CpuModel,

    fn prefill(self: *ExactCpu, ids: []const u32) !void {
        const saved = tp.ops.matmul.exact_activations;
        tp.ops.matmul.exact_activations = true;
        defer tp.ops.matmul.exact_activations = saved;
        try self.m.prefill(ids);
    }
    fn step(self: *ExactCpu, io: Io, ids: []const u32, logits: []f32) !void {
        const saved = tp.ops.matmul.exact_activations;
        tp.ops.matmul.exact_activations = true;
        defer tp.ops.matmul.exact_activations = saved;
        try self.m.step(io, ids, logits);
    }
};

/// Prints how long each load phase took.
const Phases = struct {
    io: Io,
    out: *Io.Writer,
    t: i96,

    fn start(io: Io, out: *Io.Writer) Phases {
        return .{ .io = io, .out = out, .t = Io.Clock.awake.now(io).nanoseconds };
    }

    fn lap(self: *Phases, what: []const u8) void {
        const now = Io.Clock.awake.now(self.io).nanoseconds;
        self.out.print("[load] {s}: {d:.2}s\n", .{ what, @as(f64, @floatFromInt(now - self.t)) / 1e9 }) catch {};
        self.out.flush() catch {};
        self.t = now;
    }
};

const ProgressPrinter = struct {
    io: Io,
    out: *Io.Writer,
    t0: i96,
    cols: usize,

    fn row(ctx: *anyopaque, done: usize, total: usize, _: []const u32) void {
        const self: *ProgressPrinter = @ptrCast(@alignCast(ctx));
        if (done % 4 != 0 and done != total) return;
        const s = secondsSince(self.io, self.t0);
        const toks: f64 = @floatFromInt(done * (self.cols + 1));
        self.out.print("row {d}/{d}  {d:.1}s  {d:.1} tok/s\n", .{ done, total, s, toks / s }) catch {};
        self.out.flush() catch {};
    }
};

fn secondsSince(io: Io, t0: i96) f64 {
    return @as(f64, @floatFromInt(Io.Clock.awake.now(io).nanoseconds - t0)) / 1e9;
}

fn stem(path: []const u8) []const u8 {
    const base = std.fs.path.basename(path);
    return if (std.mem.findScalarLast(u8, base, '.')) |dot| base[0..dot] else base;
}

fn usageError(stdout: *Io.Writer) !void {
    try stdout.writeAll(usage);
    try stdout.flush();
    return error.InvalidArgument;
}
