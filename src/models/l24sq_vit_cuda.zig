//! The L24SQ decoder on CUDA: the adapter for `l24sq_vit_dev.zig`. Linears run through
//! `lin_cuda.towerLinear` (the release's f32 weights in the f16 tensor-core regime; the
//! model card decodes in bf16), attention through the bidirectional tensor-core kernel.
//!
//! A decode uploads the decoder's weights and frees them when it returns: it runs beside
//! the language model, whose weights take nearly the whole card and which gives back
//! only the room `deviceNeed` asks for.

const std = @import("std");
const test_device = @import("tp_gpu").test_device;
const lin_cuda = @import("lin_cuda.zig");
const l24sq_vit = @import("l24sq_vit.zig");
const l24sq_vit_dev = @import("l24sq_vit_dev.zig");
const cuda = @import("tp_gpu").cuda;
const ops = @import("tp_ops");

const Model = l24sq_vit.Model;
const Backend = cuda.Backend;
const Buf = cuda.backend.DeviceBuffer;
const Weight = ops.matmul.Weight;

/// Row-major `codes` to interleaved RGB8 on `be`; `Model.decode`'s contract.
pub fn decode(m: *const Model, be: *Backend, io: std.Io, gpa: std.mem.Allocator, codes: []const u32, gh: usize, gw: usize, out_rgb8: []u8) !void {
    const mark = be.scratchMark();
    defer be.releaseScratchGrown(mark);
    var d: Dev = .{ .be = be, .m = m };
    defer d.deinit();
    defer evict(be, m);
    try l24sq_vit_dev.decode(&d, m, io, gpa, codes, gh, gw, out_rgb8);
}

/// An upper bound on the VRAM `decode` takes for `n` tokens: every weight at its host
/// size (f32, no narrower than any device copy) and `activationBytes`.
pub fn deviceNeed(m: *const Model, n: usize) u64 {
    var weights: u64 = 0;
    for (m.blocks) |*blk| {
        inline for (.{ "q", "k", "v", "o", "gate", "up", "down" }) |f| weights += @field(blk, f).bytes.len;
    }
    if (m.ffn_w) |fw| weights += fw.bytes.len;
    weights += m.out_w.bytes.len;
    return weights + activationBytes(m, n);
}

/// The activation buffers `decode` makes for `n` tokens, with a quarter more for GEMM
/// staging and attention scratch.
pub fn activationBytes(m: *const Model, n: usize) u64 {
    const cfg = m.cfg;
    const inner = @max(cfg.mlp_hidden, cfg.ffn_out);
    const acts = 4 * n * (7 * cfg.width + inner + cfg.mlp_hidden + 3 * cfg.patch * cfg.patch);
    return acts + acts / 4;
}

/// The VRAM a decode needs, learned from measured peaks: `deviceNeed`'s bound until a
/// decode has been recorded, then the largest recorded grid's peak, plus the
/// activations of the extra tokens for a larger grid.
pub const Need = struct {
    tokens: usize = 0,
    peak: u64 = 0,

    /// What the driver takes beside the measured peak, which counts only the backend's
    /// own allocations: a decode measured at 652 MiB failed with 768 MiB free.
    const margin: u64 = 256 << 20;

    pub fn estimate(self: Need, m: *const Model, n: usize) u64 {
        if (self.tokens == 0) return deviceNeed(m, n);
        const grow = if (n > self.tokens) activationBytes(m, n) - activationBytes(m, self.tokens) else 0;
        return self.peak + grow + margin;
    }

    pub fn record(self: *Need, n: usize, peak: u64) void {
        if (n >= self.tokens) self.* = .{ .tokens = n, .peak = peak };
    }
};

/// Free every device copy made of `m`'s weights and norm vectors.
fn evict(be: *Backend, m: *const Model) void {
    const E = struct {
        fn w(b: *Backend, x: Weight) void {
            b.evictWeightRange(x.bytes);
        }
        fn v(b: *Backend, x: []const f32) void {
            b.evictWeightRange(std.mem.sliceAsBytes(x));
        }
    };
    for (m.blocks) |*blk| {
        inline for (.{ "q", "k", "v", "o", "gate", "up", "down" }) |f| E.w(be, @field(blk, f));
        E.v(be, blk.norm1);
        E.v(be, blk.norm2);
    }
    E.v(be, m.norm);
    if (m.ffn_w) |fw| E.w(be, fw);
    if (m.ffn_b.len > 0) E.v(be, m.ffn_b);
    E.w(be, m.out_w);
    E.v(be, m.out_b);
}

const Bufs = struct {
    x: Buf = .{},
    normed: Buf = .{},
    q: Buf = .{},
    k: Buf = .{},
    v: Buf = .{},
    attn: Buf = .{},
    t: Buf = .{},
    gate: Buf = .{},
    up: Buf = .{},
    pix: Buf = .{},
};

/// The `l24sq_vit_dev` adapter.
const Dev = struct {
    be: *Backend,
    m: *const Model,
    b: Bufs = .{},
    freqs: Buf = .{},
    rows: Buf = .{},
    cols: Buf = .{},
    sin_off: usize = 0,

    fn deinit(d: *Dev) void {
        inline for (@typeInfo(Bufs).@"struct".field_names) |name| d.be.tensorDestroy(&@field(d.b, name));
        inline for (.{ &d.freqs, &d.rows, &d.cols }) |b| d.be.tensorDestroy(b);
    }

    /// The buffers for `n` tokens, the rope table and each token's grid row and column.
    pub fn setup(d: *Dev, gpa: std.mem.Allocator, n: usize, gh: usize, gw: usize) !void {
        const cfg = d.m.cfg;
        const w = cfg.width;
        const inner = @max(cfg.mlp_hidden, cfg.ffn_out);
        inline for (.{ "x", "normed", "q", "k", "v", "attn", "t" }) |f| @field(d.b, f) = try d.be.tensorCreate(n * w * 4);
        d.b.gate = try d.be.tensorCreate(n * inner * 4);
        d.b.up = try d.be.tensorCreate(n * cfg.mlp_hidden * 4);
        d.b.pix = try d.be.tensorCreate(n * 3 * cfg.patch * cfg.patch * 4);

        const hd = cfg.headDim();
        var freqs = try ops.rope.rotateHalfFreqs(gpa, @max(gh, gw), hd / 2, cfg.rope_theta);
        defer freqs.deinit(gpa);
        d.sin_off = freqs.cos.len;
        d.freqs = try d.be.tensorCreate(2 * d.sin_off * 4);
        try d.be.tensorUpload(d.freqs.slice(0, d.sin_off * 4), std.mem.sliceAsBytes(freqs.cos));
        try d.be.tensorUpload(d.freqs.slice(d.sin_off * 4, d.sin_off * 4), std.mem.sliceAsBytes(freqs.sin));

        const pos = try gpa.alloc(u32, 2 * n);
        defer gpa.free(pos);
        for (0..n) |t| {
            pos[t] = @intCast(t / gw);
            pos[n + t] = @intCast(t % gw);
        }
        d.rows = try d.be.tensorCreate(n * 4);
        d.cols = try d.be.tensorCreate(n * 4);
        try d.be.tensorUpload(d.rows, std.mem.sliceAsBytes(pos[0..n]));
        try d.be.tensorUpload(d.cols, std.mem.sliceAsBytes(pos[n..]));
    }

    pub fn upload(d: *Dev, b: Buf, data: []const f32) !void {
        try d.be.tensorUpload(b.slice(0, data.len * 4), std.mem.sliceAsBytes(data));
    }

    pub fn download(d: *Dev, b: Buf, dst: []f32) !void {
        try d.be.tensorDownload(b.slice(0, dst.len * 4), std.mem.sliceAsBytes(dst));
    }

    pub fn linear(d: *Dev, y: Buf, x: Buf, m: usize, w: Weight, bias: ?[]const f32) !void {
        try lin_cuda.towerLinear(d.be, y, x, m, w, bias, null);
    }

    pub fn rms(d: *Dev, x: Buf, out: Buf, which: l24sq_vit_dev.Norm, n: usize) !void {
        const w = switch (which) {
            .block1 => |i| d.m.blocks[i].norm1,
            .block2 => |i| d.m.blocks[i].norm2,
            .final => d.m.norm,
        };
        const handle = try d.be.smallBuffer(std.mem.sliceAsBytes(w));
        const wb: Buf = .{ .buf = handle, .mem = .null_handle, .size = 0 };
        try d.be.groupRmsNorm(x, out, wb, n, d.m.cfg.width, 1, d.m.cfg.eps);
    }

    pub fn add(d: *Dev, x: Buf, y: Buf, n: usize) !void {
        try d.be.opAdd(x, y, n);
    }

    pub fn siluMul(d: *Dev, a: Buf, b: Buf, n: usize) !void {
        try d.be.siluMul(a, b, n);
    }

    pub fn tanh(d: *Dev, a: Buf, n: usize) !void {
        try d.be.opTanh(a, n);
    }

    /// The first half of every head rotates by the token's grid row, the second by its
    /// column.
    pub fn rope(d: *Dev, qk: Buf, n: usize) !void {
        const cfg = d.m.cfg;
        const hd = cfg.headDim();
        try d.be.opRopeHalfSpanPos(qk, d.rows, d.freqs, n, cfg.heads, hd / 4, d.sin_off, hd, 0);
        try d.be.opRopeHalfSpanPos(qk, d.cols, d.freqs, n, cfg.heads, hd / 4, d.sin_off, hd, hd / 2);
    }

    pub fn attention(d: *Dev, n: usize) !void {
        const cfg = d.m.cfg;
        const hd = cfg.headDim();
        try d.be.opAttnTC(d.b.q, d.b.k, d.b.v, d.b.attn, n, cfg.heads, cfg.heads, hd, 1.0 / @sqrt(@as(f32, @floatFromInt(hd))));
    }
};

// Gated on a CUDA device and the real decoder checkpoint: the device decode against the
// CPU decode on a seeded grid. The device runs f16 tensor-core GEMMs, so the comparison
// is on pixels: a convention error (rope half, unpatchify order) moves most pixels by
// tens of levels, the f16 regime by one or two.
test "the CUDA decode matches the CPU decode" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const path = @import("build_options").model_root ++ "/vae/nemotron_labs_image_tokenizer.safetensors";
    try @import("../test_gate.zig").requireModelFile(io, path);
    const be = try test_device.cudaBackend(gpa);
    defer be.deinit();
    var st = try @import("tp_core").safetensors.SafeTensors.open(gpa, io, path);
    defer st.deinit();
    var m = try Model.load(gpa, .{ .safetensors = &st });
    defer m.deinit();

    const gh = 12;
    const gw = 20;
    var codes: [gh * gw]u32 = undefined;
    var prng = std.Random.DefaultPrng.init(17);
    for (&codes) |*c| c.* = prng.random().uintLessThan(u32, @intCast(m.cfg.codebook));
    const sz = m.imageSize(gh, gw);
    const want = try gpa.alloc(u8, 3 * sz.height * sz.width);
    defer gpa.free(want);
    const got = try gpa.alloc(u8, want.len);
    defer gpa.free(got);
    try m.decode(io, gpa, &codes, gh, gw, want);
    try decode(&m, be, io, gpa, &codes, gh, gw, got);

    var worst: u8 = 0;
    var sum: u64 = 0;
    for (want, got) |a, b| {
        const dlt = if (a > b) a - b else b - a;
        worst = @max(worst, dlt);
        sum += dlt;
    }
    const mean = @as(f64, @floatFromInt(sum)) / @as(f64, @floatFromInt(want.len));
    errdefer std.debug.print("cuda decode vs cpu: mean |d| {d:.3} levels, worst {d}\n", .{ mean, worst });
    try std.testing.expect(mean < 1.0);
    try std.testing.expect(worst <= 16);
}

test "Need bounds a decode by formula, then by the largest measured peak" {
    const gpa = std.testing.allocator;
    const SafeTensors = @import("tp_core").safetensors.SafeTensors;
    const WeightStore = @import("tp_core").weights.WeightStore;
    var st = try SafeTensors.initFromSlice(gpa, @embedFile("assets/l24sq_vit_ref.safetensors"));
    defer st.deinit();
    const store: WeightStore = .{ .safetensors = &st };
    const head_dim = try std.fmt.parseInt(usize, store.metaString("head_dim").?, 10);
    var m = try Model.loadAs(gpa, store, try l24sq_vit.Config.detectWith(store, head_dim));
    defer m.deinit();

    var need: Need = .{};
    try std.testing.expectEqual(deviceNeed(&m, 40), need.estimate(&m, 40));
    try std.testing.expect(deviceNeed(&m, 40) > deviceNeed(&m, 10));
    need.record(40, 1000);
    try std.testing.expectEqual(1000 + Need.margin, need.estimate(&m, 40));
    try std.testing.expectEqual(1000 + Need.margin, need.estimate(&m, 10));
    try std.testing.expectEqual(1000 + Need.margin + activationBytes(&m, 90) - activationBytes(&m, 40), need.estimate(&m, 90));
    // A smaller grid's peak does not replace a larger one's.
    need.record(10, 500);
    try std.testing.expectEqual(1000 + Need.margin, need.estimate(&m, 40));
}
