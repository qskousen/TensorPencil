//! The Anima (Cosmos-Predict2 `MiniTrainDIT`) device forward, written once for every GPU
//! backend over an adapter (`anima_cuda.Dev`, `anima_gpu.Dev`). `body` runs between the
//! adapter's upload of the step's (folded) modulation table and patches and its download
//! of the sequence; the final layer runs on the host (`DiT.finalize`).
//!
//! `body` runs over one or more lanes (`cfg_lanes.Lanes`), one per conditioning: each
//! block runs for every lane before the next, and only the residual `x_d` is per lane
//! (`Workspace.lane_fields`). A lane's context, and so its cross-attention length, is its
//! own session's.
//!
//! The adapter holds `ws` (`x_d` the residual, `nrm_d`, `q_d`/`k_d`/`v_d`, `attn_d`,
//! `dlt_d`, `mlp_d`), read through the pointer at each call since selecting a lane swaps
//! its handles, and supplies the ops: `lnMod` (weightless LayerNorm plus the
//! table's scale and shift), `qkNormRope` (self-attention's per-head norms and
//! split-half rope), `qNorm` (cross-attention's query norm), `selfAttn`, `crossAttn`
//! (against block `bi`'s cached K/V), `gelu` and `gatedAdd`. The op order here is what
//! keeps a backend bit-identical when it moves.
//!
//! At f16 the residual is stored divided by `streamDiv`: the embed writes `x / div`, every
//! reader is a LayerNorm taking `eps / div^2`, each sublayer's f32 delta is added times
//! `1 / div`, and the host multiplies the downloaded stream back.

const std = @import("std");
const anima = @import("anima.zig");
const Weight = @import("tp_ops").matmul.Weight;
const cfg_lanes = @import("cfg_lanes.zig");

/// Weight bytes the largest block reads, the window a lockstep forward keeps
/// (`cfg_lanes.weightBytes`). The cross keys and values are each session's own.
pub fn blockWeightBytes(model: *const anima.DiT) u64 {
    var most: u64 = 0;
    for (model.blocks) |*blk| {
        const sa = &blk.self_attn;
        const ca = &blk.cross_attn;
        most = @max(most, cfg_lanes.weightBytes(&[_]Weight{ sa.q, sa.k, sa.v, sa.out, ca.q, ca.out, blk.mlp1, blk.mlp2 }));
    }
    return most;
}

/// The dtype the residual, the norm output and the MLP buffer are stored at when `want`
/// is asked for, on either backend; the attention block and the sublayer delta stay f32.
pub fn streamDtFor(want: Act) Act {
    return @import("lin.zig").streamAct(Act, want);
}

const Act = @import("tp_gpu").context.Dt;

/// The exact power of two an f16 residual is stored divided by: it reaches ~2.6e5 by the
/// late blocks, four times f16's 65504, while every gated delta stays under 700.
pub fn streamDiv(dt: Act) f32 {
    return if (dt == .f16) 32 else 1;
}

pub fn body(ls: anytype, model: *const anima.DiT, seq: usize, cancel: ?*std.atomic.Value(bool)) !void {
    const div = streamDiv(ls.ws.x_d.dt);
    try ls.each(embed, .{1 / div});
    for (model.blocks, 0..) |*blk, bi| {
        if (cancel) |c| if (c.load(.acquire)) return error.Canceled;
        // Weight prefetch, once for every lane.
        try ls.ds[0].blockBegin(bi);
        try ls.each(block, .{ model.cfg, blk, bi, seq, bi * 9 * model.cfg.dim, div });
    }
}

fn embed(d: anytype, k: f32) !void {
    try d.embed(k);
}

/// One `Block`: three sublayers of the same shape (modulated LayerNorm, sublayer, gated
/// residual) reading successive thirds of the table `[shift | scale | gate]`, scale
/// already `1 +`'d. Only self-attention takes RoPE.
fn block(d: anytype, cfg: anima.Config, blk: anytype, bi: usize, seq: usize, base: usize, div: f32) !void {
    const ws = d.ws;
    const dim = cfg.dim;
    const eps = cfg.norm_eps / (div * div);

    try d.lnMod(seq, base + dim, base, eps);
    const qkv = [_]Weight{ blk.self_attn.q, blk.self_attn.k, blk.self_attn.v };
    try d.gemms(try d.prep(ws.nrm_d, seq, dim, &qkv), &.{ ws.q_d, ws.k_d, ws.v_d }, &qkv);
    // Anima's Q/K norms take the BLOCKS' 1e-6, not `finfo(f32).eps` as Z-Image's do.
    try d.qkNormRope(blk.self_attn.qnorm, blk.self_attn.knorm, seq);
    try d.selfAttn(seq);
    try d.linear(ws.dlt_d, ws.attn_d, seq, blk.self_attn.out);
    d.trace("  self.dlt", bi, ws.dlt_d, seq * dim);
    try d.gatedAdd(seq, base + 2 * dim, 1 / div);
    d.trace("  self.res", bi, ws.x_d, seq * dim);

    // Cross-attention onto the adapter's output: no RoPE, and K/V come from the
    // session's per-image cache rather than from two GEMMs.
    try d.lnMod(seq, base + 4 * dim, base + 3 * dim, eps);
    try d.linear(ws.q_d, ws.nrm_d, seq, blk.cross_attn.q);
    try d.qNorm(blk.cross_attn.qnorm, seq);
    try d.crossAttn(bi, seq);
    try d.linear(ws.dlt_d, ws.attn_d, seq, blk.cross_attn.out);
    d.trace("  cross.dlt", bi, ws.dlt_d, seq * dim);
    try d.gatedAdd(seq, base + 5 * dim, 1 / div);
    d.trace("  cross.res", bi, ws.x_d, seq * dim);

    try d.lnMod(seq, base + 7 * dim, base + 6 * dim, eps);
    try d.linear(ws.mlp_d, ws.nrm_d, seq, blk.mlp1);
    // `nn.GELU()` with the default `approximate='none'`: the erf form, not tanh.
    try d.gelu(seq * cfg.mlp_dim);
    d.trace("  mlp.hid", bi, ws.mlp_d, seq * cfg.mlp_dim);
    try d.linear(ws.dlt_d, ws.mlp_d, seq, blk.mlp2);
    d.trace("  mlp.dlt", bi, ws.dlt_d, seq * dim);
    try d.gatedAdd(seq, base + 8 * dim, 1 / div);
    d.trace("  mlp.res", bi, ws.x_d, seq * dim);
}
