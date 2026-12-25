//! The Muse Glimmer vision tower on the device, written once for every GPU
//! backend over an adapter (`muse_glimmer_vit_cuda.Dev`, `muse_glimmer_vit_gpu.Dev`).
//! The host keeps the preprocessing and the learned-position interpolation
//! (`Vit.prepare`); blocks run in window order, and window layers use the
//! block-diagonal attention bounds the adapter uploads. The projector's 2x2
//! pixel shuffle runs on the host between the blocks and the three-layer MLP.

const std = @import("std");
const muse = @import("muse_glimmer_vit.zig");
const Weight = @import("tp_ops").matmul.Weight;

const Vit = muse.Vit;

pub fn encode(d: anytype, vit: *const Vit, gpa: std.mem.Allocator, rgb: []const u8, width: usize, height: usize) !Vit.Encoded {
    const cfg = vit.cfg;
    const dim = cfg.dim;
    const kdim = cfg.kdim();
    var prep = try vit.prepare(gpa, rgb, width, height);
    defer prep.deinit(gpa);
    const np = prep.np();
    const nm = np / 4;
    const merged_dim = 4 * dim;

    try d.setup(gpa, &prep);
    const b = d.b;
    try d.beginBatch();
    errdefer d.abortBatch();

    try d.upload(b.big, prep.patches);
    try d.linear(b.x, b.big, np, Weight.fromF32(vit.patch_w, dim, kdim), null);
    try d.upload(b.t, prep.pos);
    try d.add(b.x, b.t, np * dim);

    try d.layerNorm(b.x, b.x, vit.pre_ln_w, vit.pre_ln_b, np);
    for (vit.blocks, 0..) |*blk, l| {
        try d.layerNorm(b.x, b.normed, blk.ln1_w, blk.ln1_b, np);
        const a = try d.attention(blk, l, np);
        try d.linear(b.t, a, np, blk.out, blk.out_b);
        try d.add(b.x, b.t, np * dim);

        try d.layerNorm(b.x, b.normed, blk.ln2_w, blk.ln2_b, np);
        try d.linear(b.big, b.normed, np, blk.up, blk.up_b);
        try d.gelu(b.big, np * cfg.ffn);
        try d.linear(b.t, b.big, np, blk.down, blk.down_b);
        try d.add(b.x, b.t, np * dim);
    }
    try d.layerNorm(b.x, b.x, vit.post_ln_w, vit.post_ln_b, np);
    try d.endBatch();

    const x_host = try gpa.alloc(f32, np * dim);
    defer gpa.free(x_host);
    try d.download(b.x, x_host);

    const h0 = try gpa.alloc(f32, nm * merged_dim);
    defer gpa.free(h0);
    const grid_w = prep.grid_w;
    const grid_h = prep.grid_h;
    for (0..grid_h) |by| for (0..grid_w) |bx| {
        const o = by * grid_w + bx;
        for (0..2) |dy| for (0..2) |dx| {
            const s_i = dy * 2 + dx;
            const raster = (2 * by + dy) * prep.pw + (2 * bx + dx);
            const t = prep.inv_perm[raster];
            const tok = x_host[t * dim ..][0..dim];
            for (0..dim) |c| h0[o * merged_dim + c * 4 + s_i] = tok[c];
        };
    };

    try d.beginBatch();
    errdefer d.abortBatch();
    try d.upload(b.normed, h0);
    try d.linear(b.t, b.normed, nm, vit.mm0, null);
    try d.gelu(b.t, nm * cfg.proj_hidden);
    try d.linear(b.big, b.t, nm, vit.mm1, null);
    try d.gelu(b.big, nm * cfg.proj_hidden);
    try d.linear(b.normed, b.big, nm, vit.mm2, null);
    try d.endBatch();

    const embeds = try gpa.alloc(f32, nm * cfg.proj_dim);
    errdefer gpa.free(embeds);
    try d.download(b.normed, embeds);
    @import("tp_ops").norm.rmsNormUnit(embeds, embeds, cfg.proj_dim, cfg.perception_eps);
    return .{ .embeds = embeds, .grid_w = prep.grid_w, .grid_h = prep.grid_h };
}
