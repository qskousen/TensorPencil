//! The taew2_1 (TAEHV) approx VAE decode, the live per-step preview, written once for
//! every GPU backend over an adapter (`taehv_cuda.Dev`, `taehv_gpu.Dev`).
//!
//! The input Clamp (tanh(x/3)*3) runs on the host before upload, on the small latent.
//! Each stage's spatial Upsample is fused into that stage's 3x3 conv (`up`), which is
//! valid because it commutes with the per-pixel TGrow 1x1 conv between them.
//!
//! The adapter holds `bufs` (`x` the running activation and `t`/`u` scratch, all at the
//! adapter's activation width and sized by `reserve`, and `out`, the head's f32 RGB) and
//! supplies `conv` (with an epilogue: a relu, or a residual then a relu), `upload` (f32
//! in, cast to the buffer's width) and the batch and transfer ops.

const std = @import("std");
const wan_vae = @import("wan_vae.zig");
const taehv = @import("taehv.zig");

/// Planar `[16][zh][zw]` sampler latent to RGB8 `[8*zh][8*zw][3]`. Caller frees.
pub fn decode(d: anytype, dec: *const taehv.Decoder, gpa: std.mem.Allocator, z: []const f32, zh: usize, zw: usize) ![]u8 {
    std.debug.assert(z.len == taehv.latent_channels * zh * zw);
    const b = d.bufs;
    try d.reserve(taehv.spatial_scale * taehv.spatial_scale * zh * zw * 64);
    {
        const rows = try wan_vae.planarToRows(gpa, z, taehv.latent_channels, zh * zw);
        defer gpa.free(rows);
        for (rows) |*v| v.* = std.math.tanh(v.* / 3.0) * 3.0;
        try d.upload(&b.x, rows);
    }

    var h = zh;
    var w = zw;
    try d.beginBatch();
    errdefer d.abortBatch();
    try d.conv(&b.x, &b.t, h, w, dec.conv_in, false, .{ .relu = true });
    std.mem.swap(@TypeOf(b.x), &b.x, &b.t);

    for (dec.stages, 0..) |stage, si| {
        for (stage.mb) |mb| try memBlock(d, h, w, mb);
        // TGrow 1x1 (the first-frame slice), then the 3x3 with its fused 2x upsample.
        try d.conv(&b.x, &b.t, h, w, stage.tgrow, false, .{});
        std.mem.swap(@TypeOf(b.x), &b.x, &b.t);
        // The relu before the head, on the last stage's output.
        try d.conv(&b.x, &b.t, h, w, stage.sc, true, .{ .relu = si + 1 == dec.stages.len });
        std.mem.swap(@TypeOf(b.x), &b.x, &b.t);
        h *= 2;
        w *= 2;
    }

    try d.conv(&b.x, &b.out, h, w, dec.head_conv, false, .{});
    try d.packRgb8(b.out, h * w * 3);
    try d.endBatch();
    return d.downloadRgb8(gpa, h * w * 3);
}

/// MemBlock (past=0): `x = relu(conv4(relu(conv2(relu(conv0(x))))) + x)`.
fn memBlock(d: anytype, h: usize, w: usize, mb: taehv.MemBlock) !void {
    const b = d.bufs;
    try d.conv(&b.x, &b.t, h, w, mb.conv0, false, .{ .relu = true });
    try d.conv(&b.t, &b.u, h, w, mb.conv2, false, .{ .relu = true });
    try d.conv(&b.u, &b.t, h, w, mb.conv4, false, .{ .res = b.x, .relu = true });
    std.mem.swap(@TypeOf(b.x), &b.x, &b.t);
}
