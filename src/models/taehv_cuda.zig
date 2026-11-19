//! CUDA decode for the approx VAEs: the adapter for `taehv_dev.zig` (taew2_1) and
//! `taesd_dev.zig` (TAESD). Every conv goes through `conv_cuda.conv2dEpi`.
const std = @import("std");
const cuda = @import("tp_gpu").cuda;
const wan_vae = @import("wan_vae.zig");
const conv_cuda = @import("conv_cuda.zig");
const taehv = @import("taehv.zig");
const taehv_dev = @import("taehv_dev.zig");
const taesd = @import("taesd.zig");
const taesd_dev = @import("taesd_dev.zig");
const sd_unet_cuda = @import("sd_unet_cuda.zig");

const Backend = cuda.Backend;
const Buf = cuda.backend.DeviceBuffer;

/// A decoder's device buffers, kept across decodes so a live preview allocates
/// them once; `init` with the activation width the decoder takes (`taehv_act`,
/// `taesd_act`).
pub const Scratch = struct {
    act: cuda.backend.Dt,
    x: Buf = .{},
    t: Buf = .{},
    u: Buf = .{},
    /// The head's f32 RGB.
    out: Buf = .{},
    stage: Buf = .{},
    patch: Buf = .{},
    /// The RGB8 image, four bytes a word.
    rgb: Buf = .{},

    pub fn init(act: cuda.backend.Dt) Scratch {
        var b: Scratch = .{ .act = act };
        inline for (.{ "x", "t", "u" }) |f| @field(b, f).dt = act;
        return b;
    }

    pub fn deinit(self: *Scratch, be: *Backend) void {
        inline for (.{ "x", "t", "u", "out", "stage", "patch", "rgb" }) |name| be.tensorDestroy(&@field(self, name));
    }
};

/// TAEHV's activation width.
pub const taehv_act: cuda.backend.Dt = .f32;
/// TAESD's: the input clamp bounds its activations by the weights alone, which keep them
/// under 140.
pub const taesd_act: cuda.backend.Dt = .f16;

/// `taehv_dev.decode` on this backend, into a `taehv_act` scratch. Caller frees.
pub fn decode(dec: *const taehv.Decoder, be: *Backend, scratch: *Scratch, gpa: std.mem.Allocator, z: []const f32, zh: usize, zw: usize) ![]u8 {
    std.debug.assert(scratch.act == taehv_act);
    return taehv_dev.decode(Dev{ .be = be, .bufs = scratch }, dec, gpa, z, zh, zw);
}

/// `taesd_dev.decode` on this backend, into a `taesd_act` scratch. Caller frees.
pub fn decodeTaesd(dec: *const taesd.Decoder, be: *Backend, scratch: *Scratch, gpa: std.mem.Allocator, z: []const f32, zh: usize, zw: usize) ![]u8 {
    std.debug.assert(scratch.act == taesd_act);
    return taesd_dev.decode(Dev{ .be = be, .bufs = scratch }, dec, gpa, z, zh, zw);
}

/// The `taehv_dev` and `taesd_dev` adapter.
const Dev = struct {
    be: *Backend,
    bufs: *Scratch,

    /// Sizes `x`, `t` and `u` for `elems` activations, so no conv regrows one mid-batch.
    pub fn reserve(d: Dev, elems: usize) !void {
        inline for (.{ "x", "t", "u" }) |f| try d.be.ensureDeviceBuffer(&@field(d.bufs, f), elems * d.bufs.act.bytes());
    }

    /// `data` into `b` at the activation width.
    pub fn upload(d: Dev, b: *Buf, data: []const f32) !void {
        try d.be.ensureDeviceBuffer(&d.bufs.stage, data.len * 4);
        try d.be.tensorUpload(d.bufs.stage, std.mem.sliceAsBytes(data));
        try d.be.ensureDeviceBuffer(b, data.len * b.dt.bytes());
        try d.be.opCast(d.bufs.stage, b.*, data.len, 0);
    }

    /// `n` f32 [0,1] values of `src` as RGB8 bytes into `rgb`, in the batch.
    pub fn packRgb8(d: Dev, src: Buf, n: usize) !void {
        try d.be.ensureDeviceBuffer(&d.bufs.rgb, (n + 3) / 4 * 4);
        try d.be.opRgb8Pack(src, d.bufs.rgb, n);
    }

    /// The `n` bytes `packRgb8` wrote. Caller frees.
    pub fn downloadRgb8(d: Dev, gpa: std.mem.Allocator, n: usize) ![]u8 {
        const rgb = try gpa.alloc(u8, n);
        errdefer gpa.free(rgb);
        try d.be.tensorDownload(d.bufs.rgb, rgb);
        return rgb;
    }

    pub fn beginBatch(d: Dev) !void {
        try d.be.beginBatch();
    }

    pub fn endBatch(d: Dev) !void {
        try d.be.endBatch();
    }

    pub fn abortBatch(d: Dev) void {
        if (d.be.batching()) d.be.abortBatch();
    }

    pub fn conv(d: Dev, src: *const Buf, dst: *Buf, h: usize, w: usize, cv: wan_vae.Conv2d, up: bool, epi: conv_cuda.Epilogue) !void {
        try convAt(d.be, d.bufs, src, dst, h, w, cv, up, epi);
    }
};

/// 3x3 (optionally with a fused nearest-2x upsample) or 1x1 conv, through the shared
/// conv (`conv_cuda.conv2dEpi`).
fn convAt(be: *Backend, bufs: *Scratch, src: *const Buf, dst: *Buf, h: usize, w: usize, cv: wan_vae.Conv2d, up: bool, epi: conv_cuda.Epilogue) !void {
    const n_out = if (up) 4 * h * w else h * w;
    try be.ensureDeviceBuffer(dst, n_out * cv.co * dst.dt.bytes());
    try conv_cuda.conv2dEpi(be, &bufs.patch, dst, src, h, w, cv.asOps(), if (up) .upsample2x else .stride1, null, 1.0, epi);
}
