//! Nemotron-Labs-Image's image tokenizer DECODER (`l24sq_vit`): a grid of codebook
//! indices, one per patch, to RGB pixels. CPU reference, f32 compute. The reference
//! is `modeling_l24sq_vit.py` from the model download (`L24SQViTModel.decode`),
//! pinned by tools/gen_l24sq_fixtures.py.
//!
//! codes -> codebook rows -> L2 normalize -> post_quant_embed -> `layers` blocks of
//! [x += attn(rms(x)); x += swiglu(rms(x))] -> rms -> Linear + tanh -> conv_out (a
//! Linear to 3*p*p) -> unpatchify -> clamp to [-1, 1].
//!
//! Conventions that are silent wrong answers:
//! - Each codebook row is L2-normalized (F.normalize, eps 1e-12) before
//!   post_quant_embed. The release's rows are already unit length, so only the
//!   tiny fixture can catch a missing norm.
//! - 2-D rope: the first half of each head rotates by the patch ROW, the second
//!   half by the COLUMN, each half rotate-half (NeoX) within itself, with
//!   inv_freq theta^(-2i/(head_dim/2)) for i < head_dim/4.
//! - Attention is bidirectional over the whole grid, scale 1/sqrt(head_dim).
//! - conv_out's output index is c*p*p + sh*p + sw, i.e. the reference's
//!   "(hh ww) (c sh sw) -> c (hh sh) (ww sw)".
//! - RMSNorm eps is 1e-6, and no block linear has a bias.
//! - A pixel is round((x + 1) / 2 * 255) after the clamp, torch's round (half to
//!   even), as the model card's script writes it.
//!
//! The head count is not in the file (`release_head_dim` is the release's). The
//! encoder, `quant_embed` and `decoder.distill_mlp` (unused at inference) are not
//! loaded.

const std = @import("std");
const tp_core = @import("tp_core");
const ops = @import("tp_ops");
const loader = @import("loader.zig");

const WeightStore = tp_core.weights.WeightStore;
const DType = tp_core.dtype.DType;
const Weight = ops.matmul.Weight;

/// 16 heads of 64 over the release's width of 1024.
pub const release_head_dim = 64;

pub const Config = struct {
    codebook: usize,
    embed_dim: usize,
    width: usize,
    layers: usize,
    heads: usize,
    mlp_hidden: usize,
    /// Width of the Linear + tanh head before conv_out; 0 when the checkpoint has
    /// none (`use_ffn_output = False`) and conv_out reads the trunk directly.
    ffn_out: usize,
    patch: usize,
    rope_theta: f64 = 10000.0,
    eps: f32 = 1e-6,

    pub fn headDim(self: Config) usize {
        return self.width / self.heads;
    }

    pub fn detect(store: WeightStore) !Config {
        return detectWith(store, release_head_dim);
    }

    pub fn detectWith(store: WeightStore, head_dim: usize) !Config {
        const cb = dims2(store, "quantize.embedding.weight") orelse return error.MissingTensor;
        const post = dims2(store, "post_quant_embed.weight") orelse return error.MissingTensor;
        if (post[1] != cb[1]) return error.ShapeMismatch;
        const width = post[0];
        if (head_dim == 0 or head_dim % 4 != 0 or width % head_dim != 0) return error.ShapeMismatch;

        var layers: usize = 0;
        var buf: [96]u8 = undefined;
        while (store.get(try std.mem.print(&buf, "decoder.blocks.{d}.norm1.weight", .{layers})) != null) layers += 1;
        if (layers == 0) return error.MissingTensor;
        const gate = dims2(store, "decoder.blocks.0.mlp.gate_proj.weight") orelse return error.MissingTensor;

        const ffn_out: usize = if (dims2(store, "decoder.ffn.0.weight")) |f| f[0] else 0;
        const out = dims2(store, "decoder.conv_out.weight") orelse return error.MissingTensor;
        if (out[1] != if (ffn_out != 0) ffn_out else width) return error.ShapeMismatch;
        const patch = std.math.sqrt(out[0] / 3);
        if (3 * patch * patch != out[0]) return error.ShapeMismatch;

        return .{
            .codebook = cb[0],
            .embed_dim = cb[1],
            .width = width,
            .layers = layers,
            .heads = width / head_dim,
            .mlp_hidden = gate[0],
            .ffn_out = ffn_out,
            .patch = patch,
        };
    }
};

/// A 2-D tensor's dims, copied out of the by-value view.
fn dims2(store: WeightStore, name: []const u8) ?[2]usize {
    const view = store.get(name) orelse return null;
    const s = view.info.shape.slice();
    if (s.len != 2) return null;
    return .{ s[0], s[1] };
}

pub const Block = struct {
    norm1: []const f32,
    q: Weight,
    k: Weight,
    v: Weight,
    o: Weight,
    norm2: []const f32,
    gate: Weight,
    up: Weight,
    down: Weight,
};

pub const Model = struct {
    arena: std.heap.ArenaAllocator,
    cfg: Config,
    /// Raw codebook rows in the checkpoint dtype; only the rows a decode names are read.
    codebook: []const u8,
    codebook_dtype: DType,
    post_w: Weight,
    post_b: []const f32,
    blocks: []Block,
    norm: []const f32,
    ffn_w: ?Weight,
    ffn_b: []const f32,
    out_w: Weight,
    out_b: []const f32,

    /// The model borrows the store's tensor bytes: keep the store open while it lives.
    pub fn load(gpa: std.mem.Allocator, store: WeightStore) !Model {
        return loadAs(gpa, store, try Config.detect(store));
    }

    pub fn loadAs(gpa: std.mem.Allocator, store: WeightStore, cfg: Config) !Model {
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const a = arena.allocator();
        const w = cfg.width;

        const cb = store.get("quantize.embedding.weight") orelse return error.MissingTensor;
        switch (cb.info.dtype) {
            .f32, .f16, .bf16 => {},
            else => return error.UnsupportedDType,
        }
        if (cb.bytes.len != cb.info.dtype.storageBytes(cfg.codebook * cfg.embed_dim)) return error.ShapeMismatch;

        const blocks = try a.alloc(Block, cfg.layers);
        const p = "decoder.blocks.";
        for (blocks, 0..) |*b, i| b.* = .{
            .norm1 = try loader.indexedVector(a, store, p, i, "norm1.weight", w),
            .q = try loader.indexedMatrix(store, p, i, "attn.q_proj.weight", w, w),
            .k = try loader.indexedMatrix(store, p, i, "attn.k_proj.weight", w, w),
            .v = try loader.indexedMatrix(store, p, i, "attn.v_proj.weight", w, w),
            .o = try loader.indexedMatrix(store, p, i, "attn.out_proj.weight", w, w),
            .norm2 = try loader.indexedVector(a, store, p, i, "norm2.weight", w),
            .gate = try loader.indexedMatrix(store, p, i, "mlp.gate_proj.weight", cfg.mlp_hidden, w),
            .up = try loader.indexedMatrix(store, p, i, "mlp.up_proj.weight", cfg.mlp_hidden, w),
            .down = try loader.indexedMatrix(store, p, i, "mlp.down_proj.weight", w, cfg.mlp_hidden),
        };

        const head_in = if (cfg.ffn_out != 0) cfg.ffn_out else w;
        const pp3 = 3 * cfg.patch * cfg.patch;
        return .{
            .cfg = cfg,
            .codebook = cb.bytes,
            .codebook_dtype = cb.info.dtype,
            .post_w = try loader.matrix(store, "post_quant_embed.weight", w, cfg.embed_dim),
            .post_b = try loader.vector(a, store, "post_quant_embed.bias", w),
            .blocks = blocks,
            .norm = try loader.vector(a, store, "decoder.norm.weight", w),
            .ffn_w = if (cfg.ffn_out != 0) try loader.matrix(store, "decoder.ffn.0.weight", cfg.ffn_out, w) else null,
            .ffn_b = if (cfg.ffn_out != 0) try loader.vector(a, store, "decoder.ffn.0.bias", cfg.ffn_out) else &.{},
            .out_w = try loader.matrix(store, "decoder.conv_out.weight", pp3, head_in),
            .out_b = try loader.vector(a, store, "decoder.conv_out.bias", pp3),
            .arena = arena,
        };
    }

    pub fn deinit(self: *Model) void {
        self.arena.deinit();
        self.* = undefined;
    }

    /// Pixel size of a `gh` x `gw` grid.
    pub fn imageSize(self: *const Model, gh: usize, gw: usize) struct { height: usize, width: usize } {
        return .{ .height = gh * self.cfg.patch, .width = gw * self.cfg.patch };
    }

    /// Decode row-major `codes` (`gh * gw` of them) to interleaved RGB8, `[H][W][3]`.
    pub fn decode(self: *const Model, io: std.Io, gpa: std.mem.Allocator, codes: []const u32, gh: usize, gw: usize, out_rgb8: []u8) !void {
        const sz = self.imageSize(gh, gw);
        if (out_rgb8.len != 3 * sz.height * sz.width) return error.ShapeMismatch;
        const planar = try gpa.alloc(f32, out_rgb8.len);
        defer gpa.free(planar);
        try self.decodeF32(io, gpa, codes, gh, gw, planar);
        toRgb8(out_rgb8, planar, sz.height * sz.width);
    }

    /// Decode row-major `codes` to the reference's float output: planar `[3][H][W]`,
    /// clamped to [-1, 1].
    pub fn decodeF32(self: *const Model, io: std.Io, gpa: std.mem.Allocator, codes: []const u32, gh: usize, gw: usize, out: []f32) !void {
        const cfg = self.cfg;
        const n = gh * gw;
        if (out.len != 3 * n * cfg.patch * cfg.patch) return error.ShapeMismatch;
        const w = cfg.width;
        const hd = cfg.headDim();
        const x = try gpa.alloc(f32, n * w);
        defer gpa.free(x);
        try self.embed(io, gpa, codes, gh, gw, x);

        var freqs = try ops.rope.rotateHalfFreqs(gpa, @max(gh, gw), hd / 2, cfg.rope_theta);
        defer freqs.deinit(gpa);
        const rows = try gpa.alloc(usize, n);
        defer gpa.free(rows);
        const cols = try gpa.alloc(usize, n);
        defer gpa.free(cols);
        for (rows, cols, 0..) |*r, *c, t| {
            r.* = t / gw;
            c.* = t % gw;
        }

        var s = try Scratch.init(gpa, n, cfg);
        defer s.deinit(gpa);
        for (self.blocks) |*b| {
            ops.norm.rmsNorm(s.normed, x, b.norm1, cfg.eps);
            try ops.matmul.matmul(io, gpa, s.q, s.normed, n, b.q, null);
            try ops.matmul.matmul(io, gpa, s.k, s.normed, n, b.k, null);
            try ops.matmul.matmul(io, gpa, s.v, s.normed, n, b.v, null);
            for ([_][]f32{ s.q, s.k }) |t| {
                ops.rope.applyRotateHalfPosSpan(t, freqs, rows, cfg.heads, hd, 0, hd / 2);
                ops.rope.applyRotateHalfPosSpan(t, freqs, cols, cfg.heads, hd, hd / 2, hd / 2);
            }
            try ops.attention.attention(io, gpa, s.attn, s.q, s.k, s.v, .{
                .seq_q = n,
                .seq_kv = n,
                .n_heads = cfg.heads,
                .n_kv_heads = cfg.heads,
                .head_dim = hd,
            });
            try ops.matmul.matmul(io, gpa, s.tmp, s.attn, n, b.o, null);
            for (x, s.tmp) |*xi, t| xi.* += t;

            ops.norm.rmsNorm(s.normed, x, b.norm2, cfg.eps);
            try ops.matmul.matmul(io, gpa, s.gate, s.normed, n, b.gate, null);
            try ops.matmul.matmul(io, gpa, s.up, s.normed, n, b.up, null);
            ops.act.siluMul(s.gate, s.up);
            try ops.matmul.matmul(io, gpa, s.tmp, s.gate, n, b.down, null);
            for (x, s.tmp) |*xi, t| xi.* += t;
        }
        ops.norm.rmsNorm(x, x, self.norm, cfg.eps);

        const pp3 = 3 * cfg.patch * cfg.patch;
        const pix = try gpa.alloc(f32, n * pp3);
        defer gpa.free(pix);
        if (self.ffn_w) |fw| {
            const h = try gpa.alloc(f32, n * cfg.ffn_out);
            defer gpa.free(h);
            try ops.matmul.matmul(io, gpa, h, x, n, fw, self.ffn_b);
            ops.act.tanh(h);
            try ops.matmul.matmul(io, gpa, pix, h, n, self.out_w, self.out_b);
        } else {
            try ops.matmul.matmul(io, gpa, pix, x, n, self.out_w, self.out_b);
        }
        unpatchify(out, pix, gh, gw, cfg.patch);
    }

    /// The trunk's input for row-major `codes`: each code's L2-normalized codebook row
    /// through post_quant_embed, `[gh*gw][width]` into `x`. Rejects a code past the
    /// codebook. The host half of every backend's decode.
    pub fn embed(self: *const Model, io: std.Io, gpa: std.mem.Allocator, codes: []const u32, gh: usize, gw: usize, x: []f32) !void {
        const cfg = self.cfg;
        const n = gh * gw;
        if (n == 0) return error.EmptyGrid;
        if (codes.len != n or x.len != n * cfg.width) return error.ShapeMismatch;
        for (codes) |c| if (c >= cfg.codebook) return error.CodeOutOfRange;
        const z = try gpa.alloc(f32, n * cfg.embed_dim);
        defer gpa.free(z);
        self.lookup(codes, z);
        try ops.matmul.matmul(io, gpa, x, z, n, self.post_w, self.post_b);
    }

    /// conv_out's token rows `[gh*gw][3*p*p]` to interleaved RGB8 `[H][W][3]`, clamped
    /// as the reference clamps. The host tail of a device decode.
    pub fn finish(self: *const Model, gpa: std.mem.Allocator, pix: []const f32, gh: usize, gw: usize, out_rgb8: []u8) !void {
        const sz = self.imageSize(gh, gw);
        if (out_rgb8.len != 3 * sz.height * sz.width or pix.len != out_rgb8.len) return error.ShapeMismatch;
        const planar = try gpa.alloc(f32, out_rgb8.len);
        defer gpa.free(planar);
        unpatchify(planar, pix, gh, gw, self.cfg.patch);
        toRgb8(out_rgb8, planar, sz.height * sz.width);
    }

    /// L2-normalized codebook rows for `codes` (already range-checked) into `z`.
    fn lookup(self: *const Model, codes: []const u32, z: []f32) void {
        const e = self.cfg.embed_dim;
        const row_bytes = self.codebook_dtype.storageBytes(e);
        for (codes, 0..) |c, t| {
            const dst = z[t * e ..][0..e];
            tp_core.safetensors.convertToF32(self.codebook_dtype, self.codebook[c * row_bytes ..][0..row_bytes], dst) catch unreachable;
            var ss: f32 = 0;
            for (dst) |v| ss += v * v;
            const inv = 1.0 / @max(@sqrt(ss), 1e-12);
            for (dst) |*v| v.* *= inv;
        }
    }
};

/// Token rows `[gh*gw][3*p*p]` to a planar `[3][gh*p][gw*p]` image, clamped to [-1, 1].
fn unpatchify(out: []f32, pix: []const f32, gh: usize, gw: usize, p: usize) void {
    const iw = gw * p;
    const plane = gh * p * iw;
    for (0..gh) |hh| for (0..gw) |ww| {
        const tok = pix[(hh * gw + ww) * 3 * p * p ..][0 .. 3 * p * p];
        for (0..3) |c| for (0..p) |sh| {
            const src = tok[(c * p + sh) * p ..][0..p];
            const dst = out[c * plane + (hh * p + sh) * iw + ww * p ..][0..p];
            for (dst, src) |*d, v| d.* = std.math.clamp(v, -1.0, 1.0);
        };
    };
}

/// Planar `[3][hw]` floats in [-1, 1] to interleaved RGB8.
fn toRgb8(out: []u8, planar: []const f32, hw: usize) void {
    for (0..3) |c| for (planar[c * hw ..][0..hw], 0..) |x, i| {
        out[i * 3 + c] = @intFromFloat(roundHalfEven(std.math.clamp((x + 1.0) / 2.0 * 255.0, 0.0, 255.0)));
    };
}

fn roundHalfEven(v: f32) f32 {
    const f = @floor(v);
    const d = v - f;
    if (d != 0.5) return @round(v);
    return if (@mod(f, 2.0) == 0) f else f + 1.0;
}

/// Per-decode activation buffers for `n` tokens.
const Scratch = struct {
    normed: []f32,
    q: []f32,
    k: []f32,
    v: []f32,
    attn: []f32,
    tmp: []f32,
    gate: []f32,
    up: []f32,

    fn init(gpa: std.mem.Allocator, n: usize, cfg: Config) !Scratch {
        var s: Scratch = undefined;
        var done: usize = 0;
        errdefer inline for (@typeInfo(Scratch).@"struct".field_names, 0..) |name, i| {
            if (i < done) gpa.free(@field(s, name));
        };
        const sizes = [_]usize{ n * cfg.width, n * cfg.width, n * cfg.width, n * cfg.width, n * cfg.width, n * cfg.width, n * cfg.mlp_hidden, n * cfg.mlp_hidden };
        inline for (@typeInfo(Scratch).@"struct".field_names, 0..) |name, i| {
            @field(s, name) = try gpa.alloc(f32, sizes[i]);
            done = i + 1;
        }
        return s;
    }

    fn deinit(self: *Scratch, gpa: std.mem.Allocator) void {
        inline for (@typeInfo(Scratch).@"struct".field_names) |name| gpa.free(@field(self, name));
        self.* = undefined;
    }
};

// --- tests -----------------------------------------------------------------

const SafeTensors = tp_core.safetensors.SafeTensors;
const build_options = @import("build_options");
const test_gate = @import("../test_gate.zig");

const Case = struct {
    codes: []u32,
    gh: usize,
    gw: usize,
    want: []f32,

    fn read(gpa: std.mem.Allocator, st: *const SafeTensors) !Case {
        const cv = try st.require("test.codes");
        if (cv.info.dtype != .i32) return error.UnsupportedDType;
        const cs = cv.info.shape.slice();
        if (cs.len != 2) return error.ShapeMismatch;
        const gh = cs[0];
        const gw = cs[1];
        const codes = try gpa.alloc(u32, gh * gw);
        errdefer gpa.free(codes);
        for (codes, 0..) |*c, i| c.* = @intCast(std.mem.readInt(i32, cv.bytes[i * 4 ..][0..4], .little));
        const want = try (try st.require("test.image")).toF32Alloc(gpa);
        return .{ .codes = codes, .gh = gh, .gw = gw, .want = want };
    }

    fn deinit(self: *Case, gpa: std.mem.Allocator) void {
        gpa.free(self.codes);
        gpa.free(self.want);
    }

    /// Max abs difference of the model's decode from the reference's.
    fn maxErr(self: *const Case, io: std.Io, gpa: std.mem.Allocator, model: *const Model) !f32 {
        const got = try gpa.alloc(f32, self.want.len);
        defer gpa.free(got);
        try model.decodeF32(io, gpa, self.codes, self.gh, self.gw, got);
        var m: f32 = 0;
        for (self.want, got) |e, g| m = @max(m, @abs(e - g));
        return m;
    }
};

const tiny_fixture = @embedFile("assets/l24sq_vit_ref.safetensors");

fn fixtureHeadDim(st: *const SafeTensors) !usize {
    const s = (WeightStore{ .safetensors = st }).metaString("head_dim") orelse return error.MissingMetadata;
    return std.fmt.parseInt(usize, s, 10);
}

test "l24sq decoder matches the reference decode" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var st = try SafeTensors.initFromSlice(gpa, tiny_fixture);
    defer st.deinit();
    const store: WeightStore = .{ .safetensors = &st };

    const cfg = try Config.detectWith(store, try fixtureHeadDim(&st));
    try std.testing.expectEqual(Config{
        .codebook = 50,
        .embed_dim = 24,
        .width = 64,
        .layers = 2,
        .heads = 4,
        .mlp_hidden = 192,
        .ffn_out = 96,
        .patch = 8,
    }, cfg);

    var model = try Model.loadAs(gpa, store, cfg);
    defer model.deinit();
    var case = try Case.read(gpa, &st);
    defer case.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 3), case.gh);
    try std.testing.expectEqual(@as(usize, 5), case.gw);

    const err = try case.maxErr(io, gpa, &model);
    errdefer std.debug.print("l24sq tiny: max abs err {e}\n", .{err});
    try std.testing.expect(err < 1e-5);
}

test "l24sq decoder refuses a code past the codebook and a wrong grid" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var st = try SafeTensors.initFromSlice(gpa, tiny_fixture);
    defer st.deinit();
    const store: WeightStore = .{ .safetensors = &st };
    var model = try Model.loadAs(gpa, store, try Config.detectWith(store, try fixtureHeadDim(&st)));
    defer model.deinit();

    var codes: [6]u32 = @splat(0);
    var out: [3 * 6 * 8 * 8]f32 = undefined;
    codes[4] = 50;
    try std.testing.expectError(error.CodeOutOfRange, model.decodeF32(io, gpa, &codes, 2, 3, &out));
    codes[4] = 49;
    try std.testing.expectError(error.ShapeMismatch, model.decodeF32(io, gpa, &codes, 3, 3, &out));
    try std.testing.expectError(error.EmptyGrid, model.decodeF32(io, gpa, codes[0..0], 0, 3, out[0..0]));
    try model.decodeF32(io, gpa, &codes, 2, 3, &out);
}

test "l24sq pixels are interleaved and round half to even" {
    // 0.0 maps to exactly 127.5, which torch.round takes to 128.
    const planar = [_]f32{
        0.0, -1.0, // R
        1.0, 0.5, // G
        -1.0, -0.5, // B
    };
    var out: [6]u8 = undefined;
    toRgb8(&out, &planar, 2);
    try std.testing.expectEqualSlices(u8, &.{ 128, 255, 0, 0, 191, 64 }, &out);
    for ([_][2]f32{ .{ 0.5, 0 }, .{ 1.5, 2 }, .{ 126.5, 126 }, .{ 127.5, 128 }, .{ 126.4, 126 }, .{ 126.6, 127 } }) |c|
        try std.testing.expectEqual(c[1], roundHalfEven(c[0]));
}

const real_ckpt = build_options.model_root ++ "/vae/nemotron_labs_image_tokenizer.safetensors";
const real_fixture = @embedFile("assets/l24sq_vit_real.safetensors");

test "l24sq release decoder matches the reference on the real checkpoint" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    try test_gate.requireModelFile(io, real_ckpt);

    var ref = try SafeTensors.initFromSlice(gpa, real_fixture);
    defer ref.deinit();
    const want_sha = (WeightStore{ .safetensors = &ref }).metaString("checkpoint_sha256") orelse return error.MissingMetadata;
    const got_sha = try fileSha256(io, gpa, real_ckpt);
    if (!std.mem.eql(u8, &got_sha, want_sha)) {
        std.debug.print("l24sq real: {s} is not the file the fixture was made from\n", .{real_ckpt});
        return error.FixtureFileMismatch;
    }

    var st = try SafeTensors.open(gpa, io, real_ckpt);
    defer st.deinit();
    const store: WeightStore = .{ .safetensors = &st };
    const cfg = try Config.detectWith(store, try fixtureHeadDim(&ref));
    try std.testing.expectEqual(try Config.detect(store), cfg);
    try std.testing.expectEqual(@as(usize, 196560), cfg.codebook);
    try std.testing.expectEqual(@as(usize, 24), cfg.layers);
    try std.testing.expectEqual(@as(usize, 16), cfg.heads);
    try std.testing.expectEqual(@as(usize, 2752), cfg.mlp_hidden);
    try std.testing.expectEqual(@as(usize, 16), cfg.patch);

    var model = try Model.loadAs(gpa, store, cfg);
    defer model.deinit();
    var case = try Case.read(gpa, &ref);
    defer case.deinit(gpa);
    const err = try case.maxErr(io, gpa, &model);
    errdefer std.debug.print("l24sq real: max abs err {e}\n", .{err});
    try std.testing.expect(err < 2e-4);
}

/// Lowercase hex sha256 of a file, read in bounded chunks.
fn fileSha256(io: std.Io, gpa: std.mem.Allocator, path: []const u8) ![64]u8 {
    const file = try std.Io.Dir.cwd().openFile(io, path, .{ .mode = .read_only });
    defer file.close(io);
    const buf = try gpa.alloc(u8, 16 << 20);
    defer gpa.free(buf);
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    var off: u64 = 0;
    while (true) {
        const got = try file.readPositionalAll(io, buf, off);
        h.update(buf[0..got]);
        off += got;
        if (got < buf.len) break;
    }
    var hex: [64]u8 = undefined;
    _ = try std.mem.print(&hex, "{x}", .{&h.finalResult()});
    return hex;
}
