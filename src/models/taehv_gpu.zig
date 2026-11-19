//! Vulkan decode for the approx VAEs: the adapter for `taehv_dev.zig` (taew2_1) and
//! `taesd_dev.zig` (TAESD). Every conv goes through `conv_gpu.conv2dEpi`; the
//! weights upload on first use and stay cached across preview steps.
const std = @import("std");
const wan_vae = @import("wan_vae.zig");
const conv_gpu = @import("conv_gpu.zig");
const taehv = @import("taehv.zig");
const taehv_dev = @import("taehv_dev.zig");
const taesd = @import("taesd.zig");
const taesd_dev = @import("taesd_dev.zig");
const sd_unet_gpu = @import("sd_unet_gpu.zig");
const gpu_context = @import("tp_gpu").context;

const Context = gpu_context.Context;
const DeviceBuffer = gpu_context.DeviceBuffer;

const none: DeviceBuffer = .{ .buf = .null_handle, .mem = .null_handle, .size = 0 };

/// A decoder's device buffers, kept across decodes so a live preview allocates
/// them once; `init` with the activation width the decoder takes (`taehv_act`,
/// `taesd_act`).
pub const Scratch = struct {
    act: gpu_context.Dt,
    x: DeviceBuffer = none,
    t: DeviceBuffer = none,
    u: DeviceBuffer = none,
    /// The head's f32 RGB.
    out: DeviceBuffer = none,
    stage: DeviceBuffer = none,
    patch: DeviceBuffer = none,
    /// The RGB8 image, four bytes a word.
    rgb: DeviceBuffer = none,

    pub fn init(act: gpu_context.Dt) Scratch {
        var b: Scratch = .{ .act = act };
        inline for (.{ "x", "t", "u" }) |f| @field(b, f).dt = act;
        return b;
    }

    pub fn deinit(self: *Scratch, ctx: *Context) void {
        inline for (.{ "x", "t", "u", "out", "stage", "patch", "rgb" }) |name| ctx.tensorDestroy(&@field(self, name));
    }
};

/// TAEHV's activation width.
pub const taehv_act: gpu_context.Dt = .f32;
/// TAESD's: the input clamp bounds its activations by the weights alone, which keep them
/// under 140.
pub const taesd_act: gpu_context.Dt = .f16;

/// `taehv_dev.decode` on this backend, into a `taehv_act` scratch. Caller frees.
pub fn decode(dec: *const taehv.Decoder, ctx: *Context, scratch: *Scratch, gpa: std.mem.Allocator, z: []const f32, zh: usize, zw: usize) ![]u8 {
    std.debug.assert(scratch.act == taehv_act);
    return taehv_dev.decode(Dev{ .ctx = ctx, .bufs = scratch }, dec, gpa, z, zh, zw);
}

/// `taesd_dev.decode` on this backend, into a `taesd_act` scratch. Caller frees.
pub fn decodeTaesd(dec: *const taesd.Decoder, ctx: *Context, scratch: *Scratch, gpa: std.mem.Allocator, z: []const f32, zh: usize, zw: usize) ![]u8 {
    std.debug.assert(scratch.act == taesd_act);
    return taesd_dev.decode(Dev{ .ctx = ctx, .bufs = scratch }, dec, gpa, z, zh, zw);
}

/// The `taehv_dev` and `taesd_dev` adapter.
const Dev = struct {
    ctx: *Context,
    bufs: *Scratch,

    /// Sizes `x`, `t` and `u` for `elems` activations, so no conv regrows one mid-batch.
    pub fn reserve(d: Dev, elems: usize) !void {
        inline for (.{ "x", "t", "u" }) |f| try d.ctx.ensureDeviceBuffer(&@field(d.bufs, f), elems * d.bufs.act.bytes());
    }

    /// `data` into `b` at the activation width.
    pub fn upload(d: Dev, b: *DeviceBuffer, data: []const f32) !void {
        try d.ctx.ensureDeviceBuffer(&d.bufs.stage, data.len * 4);
        try d.ctx.tensorUpload(d.bufs.stage, std.mem.sliceAsBytes(data));
        try d.ctx.ensureDeviceBuffer(b, data.len * b.dt.bytes());
        try d.ctx.opElt(gpu_context.eltCopy(.f32, b.dt), d.bufs.stage, b.*, null, null, .{ .u0 = @intCast(data.len) }, data.len, 1, 1);
    }

    /// `n` f32 [0,1] values of `src` as RGB8 bytes into `rgb`, in the batch.
    pub fn packRgb8(d: Dev, src: DeviceBuffer, n: usize) !void {
        try d.ctx.ensureDeviceBuffer(&d.bufs.rgb, (n + 3) / 4 * 4);
        try d.ctx.opElt(.rgb8_pack, src, null, null, d.bufs.rgb, .{ .u0 = @intCast((n + 3) / 4), .u1 = @intCast(n) }, (n + 3) / 4, 1, 1);
    }

    /// The `n` bytes `packRgb8` wrote. Caller frees.
    pub fn downloadRgb8(d: Dev, gpa: std.mem.Allocator, n: usize) ![]u8 {
        const rgb = try gpa.alloc(u8, n);
        errdefer gpa.free(rgb);
        try d.ctx.tensorDownload(d.bufs.rgb, rgb);
        return rgb;
    }

    pub fn beginBatch(d: Dev) !void {
        try d.ctx.beginBatch();
    }

    pub fn endBatch(d: Dev) !void {
        try d.ctx.endBatch();
    }

    pub fn abortBatch(d: Dev) void {
        if (d.ctx.batching) d.ctx.endBatch() catch {};
    }

    pub fn conv(d: Dev, src: *const DeviceBuffer, dst: *DeviceBuffer, h: usize, w: usize, cv: wan_vae.Conv2d, up: bool, epi: conv_gpu.Epilogue) !void {
        try convAt(d.ctx, d.bufs, src, dst, h, w, cv, up, epi);
    }
};

/// 3x3 (optionally with a fused nearest-2x upsample) or 1x1 conv, through the shared
/// conv (`conv_gpu.conv2dEpi`).
fn convAt(ctx: *Context, bufs: *Scratch, src: *const DeviceBuffer, dst: *DeviceBuffer, h: usize, w: usize, cv: wan_vae.Conv2d, up: bool, epi: conv_gpu.Epilogue) !void {
    const n_out = if (up) 4 * h * w else h * w;
    try ctx.ensureDeviceBuffer(dst, n_out * cv.co * dst.dt.bytes());
    try conv_gpu.conv2dEpi(ctx, &bufs.patch, dst, src, h, w, cv.asOps(), if (up) .upsample2x else .stride1, null, 1.0, epi);
}

// --- tests -----------------------------------------------------------------

// Full-decoder parity against the CPU taehv reference on random weights and a
// random latent. Gated like the other GPU tests (needs the marker + device).
test "gpu taehv decode matches cpu reference" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    std.Io.Dir.cwd().access(io, "testdata/gpu-tests", .{}) catch return error.SkipZigTest;
    var ctx = Context.init(gpa, std.testing.io) catch return error.SkipZigTest;
    defer ctx.deinit();

    var dec = try syntheticDecoder(gpa);
    defer dec.deinit();

    const zh = 6;
    const zw = 5;
    var prng = std.Random.DefaultPrng.init(7);
    const rand = prng.random();
    const z = try gpa.alloc(f32, taehv.latent_channels * zh * zw);
    defer gpa.free(z);
    for (z) |*v| v.* = rand.floatNorm(f32);

    const want = try dec.decode(io, gpa, z, zh, zw);
    defer gpa.free(want);
    var scratch: Scratch = .init(taehv_act);
    defer scratch.deinit(ctx);
    const got = try decode(&dec, ctx, &scratch, gpa, z, zh, zw);
    defer gpa.free(got);

    try std.testing.expectEqual(want.len, got.len);
    var max_diff: u32 = 0;
    for (want, got) |e, a| max_diff = @max(max_diff, @abs(@as(i32, e) - @as(i32, a)));
    errdefer std.debug.print("taehv gpu parity: len={d} max_u8_diff={d}\n", .{ got.len, max_diff });
    // f16 tensor-core convs vs f32 CPU: allow a couple of 8-bit levels.
    try std.testing.expect(max_diff <= 2);
}

test "gpu single coop conv float parity" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    std.Io.Dir.cwd().access(io, "testdata/gpu-tests", .{}) catch return error.SkipZigTest;
    var ctx = Context.init(gpa, std.testing.io) catch return error.SkipZigTest;
    defer ctx.deinit();
    if (ctx.pipe_coop_f16w == .null_handle) return error.SkipZigTest;

    const h = 6;
    const w = 5;
    const ci = 128;
    const co = 256;
    var prng = std.Random.DefaultPrng.init(3);
    const rand = prng.random();
    const wd = try gpa.alloc(f32, co * 9 * ci);
    defer gpa.free(wd);
    for (wd) |*x| x.* = rand.floatNorm(f32) * 0.05;
    const bd = try gpa.alloc(f32, co);
    defer gpa.free(bd);
    for (bd) |*x| x.* = rand.floatNorm(f32) * 0.05;
    const in = try gpa.alloc(f32, h * w * ci);
    defer gpa.free(in);
    for (in) |*x| x.* = rand.floatNorm(f32);
    const cv: wan_vae.Conv2d = .{ .w = .{ .krsc = wd }, .b = bd, .co = co, .ci = ci, .k = 3 };

    var bufs: Scratch = .init(.f32);
    defer bufs.deinit(ctx);
    try ctx.ensureDeviceBuffer(&bufs.x, in.len * 4);
    try ctx.tensorUpload(bufs.x, std.mem.sliceAsBytes(in));
    try ctx.beginBatch();
    try convAt(ctx, &bufs, &bufs.x, &bufs.t, h, w, cv, false, .{});
    try ctx.endBatch();
    const got = try gpa.alloc(f32, h * w * co);
    defer gpa.free(got);
    try ctx.tensorDownload(bufs.t, std.mem.sliceAsBytes(got));

    var max_err: f32 = 0;
    for (0..h) |y| for (0..w) |xx| for (0..co) |o| {
        var acc: f64 = bd[o];
        for (0..3) |ky| for (0..3) |kx| {
            const sy = @as(isize, @intCast(y + ky)) - 1;
            const sx = @as(isize, @intCast(xx + kx)) - 1;
            if (sy < 0 or sy >= h or sx < 0 or sx >= w) continue;
            for (0..ci) |cc| acc += @as(f64, wd[((o * 3 + ky) * 3 + kx) * ci + cc]) *
                in[(@as(usize, @intCast(sy)) * w + @as(usize, @intCast(sx))) * ci + cc];
        };
        max_err = @max(max_err, @abs(@as(f32, @floatCast(acc)) - got[(y * w + xx) * co + o]));
    };
    errdefer std.debug.print("single coop conv max_err={d:.5}\n", .{max_err});
    try std.testing.expect(max_err < 5e-2);
}

/// Build a TAEHV Decoder with random weights matching the real channel geometry
/// (no checkpoint needed), so the GPU/CPU paths can be compared directly.
fn syntheticDecoder(gpa: std.mem.Allocator) !taehv.Decoder {
    var arena = std.heap.ArenaAllocator.init(gpa);
    errdefer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(99);
    const rand = prng.random();

    const mkConv = struct {
        fn f(al: std.mem.Allocator, r: std.Random, ci: usize, co: usize, k: usize) !wan_vae.Conv2d {
            const wd = try al.alloc(f32, co * k * k * ci);
            // He-style init (std = 1/sqrt(fan_in)) so per-layer gain is ~1 and
            // activations stay O(1) through the deep net, the well-conditioned
            // regime real trained weights live in, where f16 error stays bounded.
            // (Larger weights make the net exponentially amplify f16 rounding,
            // which is a property of the weights, not the GEMM.)
            const std_dev = 1.0 / @sqrt(@as(f32, @floatFromInt(k * k * ci)));
            for (wd) |*x| x.* = r.floatNorm(f32) * std_dev;
            const bd = try al.alloc(f32, co);
            for (bd) |*x| x.* = r.floatNorm(f32) * 0.02;
            return .{ .w = .{ .krsc = wd }, .b = bd, .co = co, .ci = ci, .k = k };
        }
    }.f;

    const conv_in = try mkConv(a, rand, 16, 256, 3);
    const specs = [3]struct { n: usize, sc_co: usize, tg_co: usize }{
        .{ .n = 256, .sc_co = 128, .tg_co = 256 },
        .{ .n = 128, .sc_co = 64, .tg_co = 256 },
        .{ .n = 64, .sc_co = 64, .tg_co = 128 },
    };
    var stages: [3]taehv.Stage = undefined;
    for (&stages, specs) |*stage, s| {
        var mb: [3]taehv.MemBlock = undefined;
        for (&mb) |*b| b.* = .{
            .conv0 = try mkConv(a, rand, s.n, s.n, 3),
            .conv2 = try mkConv(a, rand, s.n, s.n, 3),
            .conv4 = try mkConv(a, rand, s.n, s.n, 3),
            .n = s.n,
        };
        var tg = try mkConv(a, rand, s.n, s.tg_co, 1);
        tg.w = .{ .krsc = tg.krsc()[0 .. s.n * s.n] }; // first-frame slice (first n output rows)
        tg.co = s.n;
        tg.b = tg.b[0..s.n];
        stage.* = .{ .mb = mb, .tgrow = tg, .sc = try mkConv(a, rand, s.n, s.sc_co, 3), .n = s.n };
    }
    var out: taehv.Decoder = .{
        .arena = undefined,
        .conv_in = conv_in,
        .stages = stages,
        .head_conv = try mkConv(a, rand, 64, 3, 3),
    };
    // Last: a copy taken before the fields above allocate misses their chunks.
    out.arena = arena;
    return out;
}
