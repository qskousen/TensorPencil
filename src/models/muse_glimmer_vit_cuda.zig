//! The Muse Glimmer vision tower on CUDA: the adapter for
//! `muse_glimmer_vit_dev.zig`. Separate q/k/v/o and FFN linears with biases run
//! through `lin_cuda.towerLinear`; the tower's full attention and its 32x32
//! window blocks both use `opAttnBatched` with a bounds table, at the true
//! 96-wide heads (no tensor-core padding).

const std = @import("std");
const test_device = @import("tp_gpu").test_device;
const test_gate = @import("../test_gate.zig");
const lin_cuda = @import("lin_cuda.zig");
const tower_cuda = @import("tower_cuda.zig");
const muse = @import("muse_glimmer_vit.zig");
const muse_dev = @import("muse_glimmer_vit_dev.zig");
const cuda = @import("tp_gpu").cuda;
const ops = @import("tp_ops");

const Vit = muse.Vit;
const Backend = cuda.Backend;
const Buf = cuda.backend.DeviceBuffer;
const Weight = ops.matmul.Weight;

fn sized(b: Buf, off_bytes: usize, size: usize) Buf {
    return .{ .buf = @fromBackingInt(@intCast(@backingInt(b.buf) + off_bytes)), .mem = b.mem, .size = size };
}

pub fn encode(vit: *const Vit, be: *Backend, gpa: std.mem.Allocator, rgb: []const u8, width: usize, height: usize) !Vit.Encoded {
    const scope = tower_cuda.Scope.begin(be);
    defer scope.end(be);
    var d: Dev = .{ .be = be, .cfg = vit.cfg };
    defer d.deinit();
    return muse_dev.encode(&d, vit, gpa, rgb, width, height);
}

const Bufs = struct { x: Buf = .{}, normed: Buf = .{}, big: Buf = .{}, t: Buf = .{} };

const Dev = struct {
    be: *Backend,
    cfg: muse.Config,
    b: Bufs = .{},
    q: Buf = .{},
    k: Buf = .{},
    v: Buf = .{},
    freqs: Buf = .{},
    pos_w: Buf = .{},
    pos_h: Buf = .{},
    bounds: Buf = .{},
    sin_off: usize = 0,
    np: usize = 0,

    fn deinit(d: *Dev) void {
        inline for (.{ &d.b.x, &d.b.normed, &d.b.big, &d.b.t, &d.q, &d.k, &d.v, &d.freqs, &d.pos_w, &d.pos_h, &d.bounds }) |b| d.be.tensorDestroy(b);
    }

    pub fn setup(d: *Dev, gpa: std.mem.Allocator, prep: *const muse.Vit.Prepared) !void {
        const cfg = d.cfg;
        const be = d.be;
        const np = prep.np();
        const nm = np / 4;
        const embed_len = @max(np * cfg.dim, nm * cfg.proj_dim);
        const big_len = @max(np * cfg.ffn, np * cfg.kdim());
        const sizes = [_]usize{ embed_len, embed_len, big_len, embed_len, np * cfg.dim, np * cfg.dim, np * cfg.dim };
        inline for (.{ &d.b.x, &d.b.normed, &d.b.big, &d.b.t, &d.q, &d.k, &d.v }, sizes) |b, n| b.* = try be.tensorCreate(n * 4);

        d.np = np;
        d.sin_off = prep.sin_off;
        const table = try gpa.alloc(f32, 2 * prep.sin_off);
        defer gpa.free(table);
        @memcpy(table[0..prep.sin_off], prep.rope_cos);
        @memcpy(table[prep.sin_off..], prep.rope_sin);
        d.freqs = try be.tensorCreate(table.len * 4);
        try be.tensorUpload(d.freqs, std.mem.sliceAsBytes(table));

        const pos = try muse.ropePositions(gpa, prep, cfg.n_heads);
        defer {
            gpa.free(pos.w);
            gpa.free(pos.h);
        }
        d.pos_w = try be.tensorCreate(pos.w.len * 4);
        d.pos_h = try be.tensorCreate(pos.h.len * 4);
        try be.tensorUpload(d.pos_w, std.mem.sliceAsBytes(pos.w));
        try be.tensorUpload(d.pos_h, std.mem.sliceAsBytes(pos.h));

        const bt = try gpa.alloc(u32, 4 * np);
        defer gpa.free(bt);
        for (0..prep.win_offsets.len - 1) |wi| {
            const start = prep.win_offsets[wi];
            const end = prep.win_offsets[wi + 1];
            for (start..end) |row| {
                bt[row] = @intCast(start);
                bt[np + row] = @intCast(end);
            }
        }
        for (0..np) |row| {
            bt[2 * np + row] = 0;
            bt[3 * np + row] = @intCast(np);
        }
        d.bounds = try be.tensorCreate(bt.len * 4);
        try be.tensorUpload(d.bounds, std.mem.sliceAsBytes(bt));
    }

    pub fn beginBatch(d: *Dev) !void {
        try d.be.beginBatch();
    }
    pub fn endBatch(d: *Dev) !void {
        try d.be.endBatch();
    }
    pub fn abortBatch(d: *Dev) void {
        if (d.be.batching()) d.be.abortBatch();
    }
    pub fn upload(d: *Dev, b: Buf, data: []const f32) !void {
        try d.be.tensorUpload(sized(b, 0, data.len * 4), std.mem.sliceAsBytes(data));
    }
    pub fn download(d: *Dev, b: Buf, dst: []f32) !void {
        try d.be.tensorDownload(sized(b, 0, dst.len * 4), std.mem.sliceAsBytes(dst));
    }
    pub fn linear(d: *Dev, y: Buf, x: Buf, m: usize, w: Weight, bias: ?[]const f32) !void {
        try lin_cuda.towerLinear(d.be, y, x, m, w, bias, null);
    }
    pub fn layerNorm(d: *Dev, x: Buf, y: Buf, w: []const f32, bias: []const f32, rows: usize) !void {
        try d.be.opLayerNorm(x, y, w, bias, rows, d.cfg.dim, d.cfg.eps);
    }
    pub fn add(d: *Dev, x: Buf, y: Buf, n: usize) !void {
        try d.be.opAdd(x, y, n);
    }
    pub fn gelu(d: *Dev, x: Buf, n: usize) !void {
        try d.be.geluErf(x, n);
    }
    pub fn attention(d: *Dev, blk: *const muse.Block, l: usize, np: usize) !Buf {
        const cfg = d.cfg;
        const be = d.be;
        const hd = cfg.headDim();
        const half = cfg.ropeHalf();
        const rows = np * cfg.n_heads;
        try d.linear(d.q, d.b.normed, np, blk.q, blk.q_b);
        try d.linear(d.k, d.b.normed, np, blk.k, blk.k_b);
        try d.linear(d.v, d.b.normed, np, blk.v, blk.v_b);
        inline for (.{ d.q, d.k }) |x| {
            try be.opRopeInterSpanPos(x, d.pos_w, d.freqs, rows, hd, half, d.sin_off, 0);
            try be.opRopeInterSpanPos(x, d.pos_h, d.freqs, rows, hd, half, d.sin_off, 2 * half);
        }
        const off_bytes: usize = if (cfg.isGlobal(l)) 2 * np * 4 else 0;
        try be.opAttnBatched(d.q, d.k, d.v, d.b.normed, sized(d.bounds, off_bytes, 2 * np * 4), np, cfg.n_heads, cfg.n_heads, hd, 1.0 / @sqrt(@as(f32, @floatFromInt(hd))));
        return d.b.normed;
    }
};

// --- tests -----------------------------------------------------------------

test "cuda muse glimmer vit matches cpu encode" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const path = "/mnt/watch/models/llm/TheDrummer/Amuse-Glummer-30B-v1-GGUF/mmproj-TheDrummer_Amuse-Glummer-30B-v1-f16.gguf";
    try test_gate.requireModelFile(io, path);
    const be = try test_device.cudaBackend(gpa);
    defer be.deinit();

    var g = try @import("tp_core").gguf.Gguf.open(gpa, io, path);
    defer g.deinit();
    var vit = try muse.Vit.load(gpa, &g);
    defer vit.deinit();

    const cases = [_]struct { w: usize, h: usize }{
        .{ .w = 64, .h = 64 },
        .{ .w = 224, .h = 224 },
        // Non-square and wider than one 32-patch window (two windows, partial edge).
        .{ .w = 896, .h = 56 },
    };
    for (cases) |case| {
        const pixels = try gpa.alloc(u8, case.w * case.h * 3);
        defer gpa.free(pixels);
        for (0..case.h) |y| for (0..case.w) |x| {
            const i = (y * case.w + x) * 3;
            pixels[i] = @intCast((x * 4) % 256);
            pixels[i + 1] = @intCast((y * 2) % 256);
            pixels[i + 2] = 128;
        };

        var want = try vit.encode(io, gpa, pixels, case.w, case.h);
        defer want.deinit(gpa);
        var got = try encode(&vit, be, gpa, pixels, case.w, case.h);
        defer got.deinit(gpa);

        std.debug.assert(want.grid_w == got.grid_w and want.grid_h == got.grid_h);
        std.debug.assert(want.embeds.len == got.embeds.len);
        const pd = vit.cfg.proj_dim;
        var num: f64 = 0;
        var den: f64 = 0;
        var min_cos: f64 = 1;
        var mean_cos: f64 = 0;
        var t: usize = 0;
        while (t * pd < want.embeds.len) : (t += 1) {
            var dot: f64 = 0;
            var na: f64 = 0;
            var nb: f64 = 0;
            for (want.embeds[t * pd ..][0..pd], got.embeds[t * pd ..][0..pd]) |a, b| {
                dot += @as(f64, a) * b;
                na += @as(f64, a) * a;
                nb += @as(f64, b) * b;
                num += (@as(f64, a) - b) * (@as(f64, a) - b);
                den += @as(f64, a) * a;
            }
            const c = dot / (@sqrt(na) * @sqrt(nb));
            min_cos = @min(min_cos, c);
            mean_cos += c;
        }
        mean_cos /= @as(f64, @floatFromInt(want.embeds.len / pd));
        errdefer std.debug.print("cuda muse vit parity {d}x{d}: min cos {d:.6}, mean cos {d:.6}, rel RMSE {d:.6}\n", .{ case.w, case.h, min_cos, mean_cos, @sqrt(num / den) });
        try std.testing.expect(min_cos > 0.95);
        try std.testing.expect(mean_cos > 0.998);
        try std.testing.expect(@sqrt(num / den) < 0.05);
    }
}
