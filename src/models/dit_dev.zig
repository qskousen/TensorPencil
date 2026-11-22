//! The krea2 DiT device forward, written once for every GPU backend over an adapter
//! (`dit_cuda.Dev`, `dit_gpu.Dev`). `body` runs between the adapter's upload of the
//! modulation tables, the text rows and the patches, and its download of the image rows,
//! over one or more lanes (`cfg_lanes.Lanes`): each block runs for every lane before the
//! next, and only the residual `x` and the patches / output rows are per lane
//! (`Workspace.lane_fields`). A lane's text length is its own `sess.seq_txt`.
//!
//! The adapter holds `sess` and supplies `bufs()` (`x` the residual, `t1` the norm and
//! projection scratch, `attn` the attention output, `mv` / `fin` the modulation tables,
//! read off the workspace at each call since selecting a lane swaps its handles) and the
//! ops below. Per block it returns a plan (`AttnPlan`, `MlpPlan`): which projections share one
//! staged f16 activation (`Stage`, a fused norm or gate kernel writing the fp8 GEMMs'
//! operand), and which buffer, at which dtype, each output lands in. That is where a
//! backend's fast paths live, so each plan reproduces its backend's own branch
//! conditions; the op order here is what keeps an output bit-identical when it moves.
//! Attention proper (q/k norm, rope, scores, softmax, P@V) is one adapter op. An adapter
//! whose type declares `can_stage = false` never stages, and needs no staging ops.

const std = @import("std");
const dit = @import("dit.zig");
const Weight = @import("tp_ops").matmul.Weight;
const cfg_lanes = @import("cfg_lanes.zig");

const F = dit.features;

/// Weight bytes the largest block reads, the window a lockstep forward keeps
/// (`cfg_lanes.weightBytes`).
pub fn blockWeightBytes(model: *const dit.DiT) u64 {
    var most: u64 = 0;
    for (model.blocks) |*blk| {
        const a = &blk.attn;
        most = @max(most, cfg_lanes.weightBytes(&[_]Weight{ a.wq, a.wk, a.wv, a.gate, a.wo, blk.mlp.gate, blk.mlp.up, blk.mlp.down }));
    }
    return most;
}

pub fn Stage(comptime Buf: type) type {
    return struct { buf: Buf, scale: f32 };
}

pub fn AttnPlan(comptime Buf: type) type {
    return struct {
        /// q/k/v/gate read one staged activation; null runs the norm into `t1`.
        stage: ?Stage(Buf),
        q: Buf,
        k: Buf,
        v: Buf,
        g: Buf,
        /// `attn * sigmoid(g)` staged for `wo`; null multiplies in place.
        wo_stage: ?Stage(Buf),
        wo_out: Buf,
    };
}

pub fn MlpPlan(comptime Buf: type) type {
    return struct {
        /// Rows per pass: the gate/up intermediates are `[tile][mlp_dim]`.
        tile: usize,
        stage: ?Stage(Buf),
        mg: Buf,
        mu: Buf,
        down_stage: ?Stage(Buf),
        down_out: Buf,
    };
}

pub fn body(ls: anytype, model: *const dit.DiT, n_img: usize, cancel: ?*std.atomic.Value(bool)) !void {
    try ls.each(patchEmbed, .{n_img});
    for (model.blocks, 0..) |*blk, bi| {
        // Between blocks, so a stop lands mid-step; the adapter aborts its batch.
        if (cancel) |c| if (c.load(.acquire)) return error.Canceled;
        // Weight prefetch, once for every lane.
        try ls.ds[0].blockBegin(bi);
        try ls.each(block, .{ model, blk, bi, n_img });
    }
    try ls.each(finish, .{n_img});
}

fn patchEmbed(d: anytype, n_img: usize) !void {
    try d.patchEmbed(d.sess.seq_txt, n_img);
}

fn block(d: anytype, model: *const dit.DiT, blk: *const dit.Block, bi: usize, n_img: usize) !void {
    const b = d.bufs();
    const seq_txt = d.sess.seq_txt;
    const seq = seq_txt + n_img;
    const can_stage = @TypeOf(d).can_stage;
    const mb = bi * 6 * F;

    const att_ws = [_]Weight{ blk.attn.wq, blk.attn.wk, blk.attn.wv, blk.attn.gate };
    const ap = try d.attnPlan(blk, seq);
    const ag = if (can_stage and ap.stage != null) blk_: {
        const st = ap.stage.?;
        try d.rmsMod16(b.x, st, b.mv, mb + 0 * F, mb + 1 * F, seq);
        break :blk_ d.prepStaged(st, seq, F, &att_ws);
    } else blk_: {
        try d.rmsMod(b.x, b.t1, b.mv, mb + 0 * F, mb + 1 * F, seq);
        break :blk_ try d.prep(b.t1, seq, F, &att_ws);
    };
    try d.gemms(ag, &.{ ap.q, ap.k, ap.v, ap.g }, &att_ws);
    try d.attention(blk, ap, seq);
    if (can_stage and ap.wo_stage != null) {
        const st = ap.wo_stage.?;
        try d.gateStage(b.attn, ap.g, st, seq);
        try d.gemms(d.prepStaged(st, seq, blk.attn.wo.cols, &.{blk.attn.wo}), &.{ap.wo_out}, &.{blk.attn.wo});
    } else {
        try d.gateMul(b.attn, ap.g, seq);
        try d.linear(ap.wo_out, b.attn, seq, blk.attn.wo);
    }
    try d.gatedAdd(b.x, ap.wo_out, b.mv, mb + 2 * F, seq);

    const mlp_ws = [_]Weight{ blk.mlp.gate, blk.mlp.up };
    const mp = try d.mlpPlan(blk, seq);
    var c0: usize = 0;
    while (c0 < seq) : (c0 += mp.tile) {
        const tile = @min(mp.tile, seq - c0);
        const xo = try d.rowsAt(b.x, c0, F);
        const mg = if (can_stage and mp.stage != null) blk_: {
            const st = mp.stage.?;
            try d.rmsMod16(xo, st, b.mv, mb + 3 * F, mb + 4 * F, tile);
            break :blk_ d.prepStaged(st, tile, F, &mlp_ws);
        } else blk_: {
            try d.rmsMod(xo, b.t1, b.mv, mb + 3 * F, mb + 4 * F, tile);
            break :blk_ try d.prep(b.t1, tile, F, &mlp_ws);
        };
        try d.gemms(mg, &.{ mp.mg, mp.mu }, &mlp_ws);
        if (can_stage and mp.down_stage != null) {
            const st = mp.down_stage.?;
            try d.siluStage(mp.mg, mp.mu, st, tile);
            try d.gemms(d.prepStaged(st, tile, blk.mlp.down.cols, &.{blk.mlp.down}), &.{mp.down_out}, &.{blk.mlp.down});
        } else {
            try d.siluMulLinear(mp.down_out, mp.mg, mp.mu, tile, blk.mlp.down);
        }
        try d.gatedAdd(xo, mp.down_out, b.mv, mb + 5 * F, tile);
    }

    if (model.act_steer) |st| {
        // A capture sums each block's rows over the lanes in lane order, the order two
        // forwards add them in.
        if (st.capture != null) try d.steerCapture(st, seq, seq_txt, bi);
        // Image rows only: the text rows are the conditioning the blocks read.
        const sc = st.scale * if (st.curve_at.len > bi) st.curve_at[bi] else 1;
        if (sc != 0) try d.steer(st, seq, seq_txt, bi, sc);
    }
}

/// The norm runs over every row; the text rows' share is negligible next to downloading
/// the hidden image rows for a host finalize.
fn finish(d: anytype, n_img: usize) !void {
    const b = d.bufs();
    const seq_txt = d.sess.seq_txt;
    try d.rmsMod(b.x, b.t1, b.fin, 0, F, seq_txt + n_img);
    try d.finalLinear(seq_txt, n_img);
}
