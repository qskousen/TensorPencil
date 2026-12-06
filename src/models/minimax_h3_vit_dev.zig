//! The Qwen3-VL vision tower (`minimax_h3_vit`) on the device, written once for every
//! backend over an adapter. Beers' per-step forward (`beers_dev`) runs it; H3's encode
//! (`minimax_h3_vit_cuda`) still has its own copy.
//!
//! The host keeps the per-resolution prep (`Prep`): the position table interpolated and
//! put in merged block order, and the 2-D rope as one `[np][hd/2]` table per token, so
//! the rope is the same `rope` op every other stage uses. The patches arrive in merged
//! block order and nothing here permutes tokens.
//!
//! The adapter supplies `linear`, `gemms`, `layerNorm`, `add`, `gelu` (tanh, the
//! blocks'), `geluErf` (the mergers'), `rope`, `attention` and `copy`, and holds the
//! tower's buffers in `d.tb`: `x`, `nrm`, `q`, `k`, `v`, `attn`, `big` (FFN and merger
//! hidden), `t` (a sublayer's output).

const std = @import("std");
const h3vit = @import("minimax_h3_vit.zig");

const Vit = h3vit.Vit;
const Merger = h3vit.Merger;
const Config = h3vit.Config;

/// The host tables a resolution needs, uploaded by the adapter.
pub const Prep = struct {
    /// `[np][dim]`, merged block order.
    pos: []f32,
    /// `[np][hd/2]` cos, then as many sin.
    rope: []f32,

    pub fn init(gpa: std.mem.Allocator, v: *const Vit, gh: usize, gw: usize) !Prep {
        const cfg = v.cfg;
        const np = gh * gw;
        const dim = cfg.dim;
        const pos_row = try gpa.alloc(f32, np * dim);
        defer gpa.free(pos_row);
        h3vit.interpolatePos(pos_row, v.pos_embed, cfg.pos_grid, dim, gh, gw);
        const pos = try gpa.alloc(f32, np * dim);
        errdefer gpa.free(pos);
        h3vit.mergeOrder(pos, pos_row, dim, gh, gw, cfg.merge);
        return .{ .pos = pos, .rope = try ropeRows(gpa, cfg, gh, gw) };
    }

    pub fn deinit(self: *Prep, gpa: std.mem.Allocator) void {
        gpa.free(self.pos);
        gpa.free(self.rope);
        self.* = undefined;
    }

    pub fn half(cfg: Config) usize {
        return cfg.headDim() / 2;
    }
};

/// `vit35.applyVisionRope` as a per-token rotate-half table: token `t`'s first
/// `freqsPerAxis` angles from its patch row, the rest from its column.
pub fn ropeRows(gpa: std.mem.Allocator, cfg: Config, gh: usize, gw: usize) ![]f32 {
    const np = gh * gw;
    const fa = cfg.freqsPerAxis();
    const n = 2 * fa;
    const tab = try h3vit.ropeTable(gpa, cfg, gh, gw);
    defer gpa.free(tab.cos);
    defer gpa.free(tab.sin);
    const py = try gpa.alloc(u32, np);
    defer gpa.free(py);
    const px = try gpa.alloc(u32, np);
    defer gpa.free(px);
    h3vit.patchCoords(py, px, gh, gw, cfg.merge);
    const out = try gpa.alloc(f32, 2 * np * n);
    for (0..np) |t| for (0..n) |i| {
        const p: usize = if (i < fa) py[t] else px[t];
        const j = if (i < fa) i else i - fa;
        out[t * n + i] = tab.cos[p * fa + j];
        out[np * n + t * n + i] = tab.sin[p * fa + j];
    };
    return out;
}

/// Where the tower's outputs go: `merged` gets the main merger's `[tokens][out_dim]`,
/// `deepstack[i]` the i-th DeepStack merger's (an empty slice skips them all), and `pe`
/// the patch embedding before the position table is added.
pub fn Outputs(comptime Buf: type) type {
    return struct { merged: Buf, deepstack: []const Buf = &.{}, pe: ?Buf = null };
}

/// The tower over `np` patches already in `patches` (`[np][patchDim]`), with the
/// resolution's position table in `pos` and rope table `rope`.
pub fn forward(d: anytype, v: *const Vit, np: usize, patches: anytype, pos: anytype, rope: anytype, out: Outputs(@TypeOf(patches))) !void {
    const cfg = v.cfg;
    const dim = cfg.dim;
    const hd = cfg.headDim();
    const heads = cfg.n_heads;
    const tokens = np / (cfg.merge * cfg.merge);
    const b = d.tb;
    std.debug.assert(out.deepstack.len == 0 or out.deepstack.len == cfg.n_deepstack);

    try d.linear(b.x, patches, np, v.patch_w, v.patch_b);
    if (out.pe) |pe| try d.copy(pe, 0, b.x, 0, np * dim);
    try d.add(b.x, pos, np * dim);
    d.trace("vit_in", b.x, np * dim);

    for (v.blocks, 0..) |*blk, bi| {
        try d.layerNorm(b.x, b.nrm, blk.norm1_w, blk.norm1_b, np, dim, cfg.eps);
        try d.gemms(b.nrm, np, &blk.qkv_planes, &.{ blk.qkv_b[0..dim], blk.qkv_b[dim..][0..dim], blk.qkv_b[2 * dim ..][0..dim] }, &.{ b.q, b.k, b.v });
        try d.rope(b.q, np, heads, hd, rope);
        try d.rope(b.k, np, heads, hd, rope);
        try d.attention(b.q, b.k, b.v, b.attn, np, np, heads, heads, hd);
        try d.linear(b.t, b.attn, np, blk.proj, blk.proj_b);
        try d.add(b.x, b.t, np * dim);

        try d.layerNorm(b.x, b.nrm, blk.norm2_w, blk.norm2_b, np, dim, cfg.eps);
        try d.linear(b.big, b.nrm, np, blk.fc1, blk.fc1_b);
        try d.gelu(b.big, np * cfg.ffn);
        try d.linear(b.t, b.big, np, blk.fc2, blk.fc2_b);
        try d.add(b.x, b.t, np * dim);

        // DeepStack reads this block's OUTPUT.
        if (out.deepstack.len > 0) for (cfg.deepstack_indexes[0..cfg.n_deepstack], 0..) |idx, di| {
            if (idx == bi) try merger(d, &v.deepstack[di], cfg, np, tokens, out.deepstack[di]);
        };
    }
    d.trace("vit_out", b.x, np * dim);
    try merger(d, &v.merger, cfg, np, tokens, out.merged);
}

/// LayerNorm at one of two widths, the 2x2 merge, `fc2(geluErf(fc1))`. The merge is a
/// reinterpret: tokens are in block order, so four consecutive rows are one merged row.
fn merger(d: anytype, m: *const Merger, cfg: Config, np: usize, tokens: usize, out: anytype) !void {
    const b = d.tb;
    const md = cfg.mergeDim();
    // A DeepStack merger norms the POST-merge width, the main one each pre-merge token.
    if (m.post_merge_norm)
        try d.layerNorm(b.x, b.nrm, m.norm_w, m.norm_b, tokens, md, cfg.eps)
    else
        try d.layerNorm(b.x, b.nrm, m.norm_w, m.norm_b, np, cfg.dim, cfg.eps);
    try d.linear(b.big, b.nrm, tokens, m.fc1, m.fc1_b);
    try d.geluErf(b.big, tokens * md);
    try d.linear(out, b.big, tokens, m.fc2, m.fc2_b);
}
