//! The L24SQ decoder's trunk and head on the device, written once over a backend adapter
//! (`l24sq_vit_cuda.Dev`). The host keeps the two ends: the codebook lookup and
//! post_quant_embed (`Model.embed`, a 24-wide input no tensor-core GEMM tiles), and the
//! unpatchify to RGB8 (`Model.finish`).
//!
//! The adapter holds `b` (`x`, `normed`, `q`, `k`, `v`, `attn`, `t`, `gate`, `up`,
//! `pix`; sized by its `setup`, which also uploads the rope tables and the grid
//! positions) and supplies `linear`, `rms` (a block's norm by index, or the final one),
//! `add`, `siluMul`, `tanh`, `rope` (both 2-D halves of every head), `attention` and the
//! transfers.

const std = @import("std");
const l24sq_vit = @import("l24sq_vit.zig");

const Model = l24sq_vit.Model;

pub const Norm = union(enum) { block1: usize, block2: usize, final };

/// Row-major `codes` (`gh * gw`) to interleaved RGB8, as `Model.decode`.
pub fn decode(d: anytype, m: *const Model, io: std.Io, gpa: std.mem.Allocator, codes: []const u32, gh: usize, gw: usize, out_rgb8: []u8) !void {
    const cfg = m.cfg;
    const n = gh * gw;
    const w = cfg.width;
    const sz = m.imageSize(gh, gw);
    if (out_rgb8.len != 3 * sz.height * sz.width) return error.ShapeMismatch;

    const x = try gpa.alloc(f32, n * w);
    defer gpa.free(x);
    try m.embed(io, gpa, codes, gh, gw, x);
    try d.setup(gpa, n, gh, gw);
    const b = d.b;
    try d.upload(b.x, x);

    for (m.blocks, 0..) |*blk, i| {
        try d.rms(b.x, b.normed, .{ .block1 = i }, n);
        try d.linear(b.q, b.normed, n, blk.q, null);
        try d.linear(b.k, b.normed, n, blk.k, null);
        try d.linear(b.v, b.normed, n, blk.v, null);
        try d.rope(b.q, n);
        try d.rope(b.k, n);
        try d.attention(n);
        try d.linear(b.t, b.attn, n, blk.o, null);
        try d.add(b.x, b.t, n * w);

        try d.rms(b.x, b.normed, .{ .block2 = i }, n);
        try d.linear(b.gate, b.normed, n, blk.gate, null);
        try d.linear(b.up, b.normed, n, blk.up, null);
        try d.siluMul(b.gate, b.up, n * cfg.mlp_hidden);
        try d.linear(b.t, b.gate, n, blk.down, null);
        try d.add(b.x, b.t, n * w);
    }
    try d.rms(b.x, b.normed, .final, n);
    if (m.ffn_w) |fw| {
        try d.linear(b.gate, b.normed, n, fw, m.ffn_b);
        try d.tanh(b.gate, n * cfg.ffn_out);
        try d.linear(b.pix, b.gate, n, m.out_w, m.out_b);
    } else {
        try d.linear(b.pix, b.normed, n, m.out_w, m.out_b);
    }

    const pix = try gpa.alloc(f32, n * 3 * cfg.patch * cfg.patch);
    defer gpa.free(pix);
    try d.download(b.pix, pix);
    try m.finish(gpa, pix, gh, gw, out_rgb8);
}
