//! The TAESD approx VAE decode (`taesd.zig`), written once for every GPU backend over
//! the adapter TAEHV's decode already uses (`taehv_cuda.Dev`, `taehv_gpu.Dev`).
//!
//! The input Clamp runs on the host, on the small latent. Each Upsample is fused into
//! the conv that follows it (`up`). The adapter's `bufs` are taehv_dev.zig's, plus
//! `out`, the head's f32 RGB.

const std = @import("std");
const wan_vae = @import("wan_vae.zig");
const taesd = @import("taesd.zig");

const spatial = taesd.spatial_scale;

/// Planar `[latent_channels][zh][zw]` sampler latent to RGB8 `[8*zh][8*zw][3]`.
/// Caller frees.
pub fn decode(d: anytype, dec: *const taesd.Decoder, gpa: std.mem.Allocator, z: []const f32, zh: usize, zw: usize) ![]u8 {
    if (z.len != dec.latent_channels * zh * zw) return error.LatentSizeMismatch;
    const b = d.bufs;
    try d.reserve(spatial * spatial * zh * zw * dec.width);
    {
        const rows = try wan_vae.planarToRows(gpa, z, dec.latent_channels, zh * zw);
        defer gpa.free(rows);
        taesd.clampIn(rows);
        try d.upload(&b.x, rows);
    }

    var h = zh;
    var w = zw;
    try d.beginBatch();
    errdefer d.abortBatch();
    try d.conv(&b.x, &b.t, h, w, dec.conv_in, false, .{ .relu = true });
    std.mem.swap(@TypeOf(b.x), &b.x, &b.t);

    var stage: usize = 0;
    for (dec.blocks, 0..) |blk, i| {
        try block(d, h, w, blk);
        if (stage < dec.up.len and i == taesd.up_after[stage]) {
            try d.conv(&b.x, &b.t, h, w, dec.up[stage], true, .{});
            std.mem.swap(@TypeOf(b.x), &b.x, &b.t);
            h *= 2;
            w *= 2;
            stage += 1;
        }
    }
    try d.conv(&b.x, &b.out, h, w, dec.head, false, .{});
    try d.packRgb8(b.out, h * w * 3);
    try d.endBatch();
    return d.downloadRgb8(gpa, h * w * 3);
}

/// `x = relu(conv4(relu(conv2(relu(conv0(x))))) + x)`.
fn block(d: anytype, h: usize, w: usize, blk: taesd.Block) !void {
    const b = d.bufs;
    try d.conv(&b.x, &b.t, h, w, blk.conv0, false, .{ .relu = true });
    try d.conv(&b.t, &b.u, h, w, blk.conv2, false, .{ .relu = true });
    try d.conv(&b.u, &b.t, h, w, blk.conv4, false, .{ .res = b.x, .relu = true });
    std.mem.swap(@TypeOf(b.x), &b.x, &b.t);
}
