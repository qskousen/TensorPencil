//! The SD UNet device forward, written once for every GPU backend over an adapter
//! (`sd_unet_cuda.Dev`, `sd_unet_gpu.Dev`). `body` runs between the adapter's upload of
//! the latent into `ws.xin` and its download of `ws.eps`, inside one recording batch,
//! over one or more lanes (`cfg_lanes.Lanes`): each block is a function of an adapter,
//! run for every lane before the next block, so it must leave only `lane_fields` live.
//!
//! The adapter holds `u` (the UNet), `ws` (the workspace, whose activation buffers go by
//! the names below and which this file swaps between) and `ctx_seq`, and supplies the
//! ops: `groupNorm`, `conv` (LoRA hits included), `resConv` (a ResBlock's first conv
//! plus its timestep projection, which one backend folds into the bias and the other
//! adds after), `add`, `concatSkip`, `setSkip`, `layerNorm`, `gemm`, `gemms` (bias-free
//! linears sharing one input), `crossKv` (the K/V projections off the text
//! conditioning), `selfAttn`, `crossAttn` and `geglu`. Each adapter keeps its
//! backend's own dispatch sequence, which is what keeps a backend's output
//! bit-identical when it moves onto this file.

const std = @import("std");
const sd_unet = @import("sd_unet.zig");
const ops = @import("tp_ops");
const cfg_lanes = @import("cfg_lanes.zig");

pub const SampleMode = ops.conv.SampleMode;

/// Weight bytes the largest step of `body` (a ResBlock, a transformer block, a
/// projection or a sampling conv) reads, the window a lockstep forward keeps
/// (`cfg_lanes.weightBytes`).
pub fn blockWeightBytes(u: *const sd_unet.UNet) u64 {
    var most = @max(convBytes(u.stem), convBytes(u.out_conv));
    for ([_][]const sd_unet.Stage{ u.input_stages, u.output_stages }) |stages| for (stages) |st| {
        if (st.res) |rb| most = @max(most, resBytes(rb));
        if (st.attn) |sp| most = @max(most, spatialBytes(sp));
        if (st.sample) |cv| most = @max(most, convBytes(cv));
    };
    return @max(most, resBytes(u.mid_res1), resBytes(u.mid_res2), spatialBytes(u.mid_attn));
}

/// A conv's device weight: both backends convert a dense one to 16 bits once and cache a
/// block quant as stored.
fn convBytes(cv: ops.conv.Conv2d) u64 {
    const n = cv.co * cv.patchLen();
    return switch (cv.w) {
        .krsc => n * 2,
        .torch => |t| if (t.w.dtype.isBlockQuant()) cfg_lanes.weightBytes(&[_]ops.matmul.Weight{t.w}) else n * 2,
    };
}

fn resBytes(rb: sd_unet.ResBlock) u64 {
    return convBytes(rb.in_conv) + convBytes(rb.out_conv) + (if (rb.skip) |sk| convBytes(sk) else 0) +
        cfg_lanes.weightBytes(&[_]ops.matmul.Weight{rb.emb.w});
}

fn spatialBytes(sp: sd_unet.SpatialTransformer) u64 {
    var most = @max(projBytes(sp.proj_in), projBytes(sp.proj_out));
    for (sp.blocks) |b| most = @max(most, cfg_lanes.weightBytes(&[_]ops.matmul.Weight{
        b.attn1.q, b.attn1.k, b.attn1.v, b.attn1.out.w, b.attn2.q, b.attn2.k, b.attn2.v, b.attn2.out.w, b.ff_proj.w, b.ff_out.w,
    }));
    return most;
}

fn projBytes(p: sd_unet.Proj) u64 {
    return switch (p) {
        .conv => |cv| convBytes(cv),
        .linear => |l| cfg_lanes.weightBytes(&[_]ops.matmul.Weight{l.w}),
    };
}

pub fn body(ls: anytype, lat_h: usize, lat_w: usize, cancel: ?*std.atomic.Value(bool)) !void {
    const u = ls.ds[0].u;
    // Host-side shape state is the same for every lane; reading the skip widths off
    // whichever lane is selected is reading them off all of them.
    const ws = ls.ws;
    var h = lat_h;
    var w = lat_w;
    var ch = u.cfg.model_channels;
    // ResBlocks in `ResBlockIter`'s order, which is the order below.
    var rb_ord: usize = 0;

    try ls.each(stem, .{ h, w, ch });

    for (u.input_stages, 0..) |stage, si| {
        if (cancel) |c| if (c.load(.acquire)) return error.Canceled;
        if (stage.res) |rb| {
            try ls.each(resStep, .{ rb, rb_ord, h, w });
            rb_ord += 1;
            ch = rb.out_ch;
        }
        if (stage.attn) |st| try spatial(ls, st, h, w);
        if (stage.sample_kind == .down) {
            try ls.each(sample, .{ stage.sample.?, h, w, SampleMode.stride2, @as(?[2]usize, null) });
            h = (h + 1) / 2;
            w = (w + 1) / 2;
        }
        try ls.each(setSkip, .{ si + 1, h, w, ch });
    }

    try ls.each(resStep, .{ u.mid_res1, rb_ord, h, w });
    rb_ord += 1;
    ch = u.mid_res1.out_ch;
    try spatial(ls, u.mid_attn, h, w);
    try ls.each(resStep, .{ u.mid_res2, rb_ord, h, w });
    rb_ord += 1;
    ch = u.mid_res2.out_ch;

    var skip_top = u.input_stages.len + 1;
    for (u.output_stages) |stage| {
        if (cancel) |c| if (c.load(.acquire)) return error.Canceled;
        skip_top -= 1;
        const rb = stage.res.?;
        try ls.each(concatRes, .{ skip_top, ch, rb, rb_ord, h, w });
        rb_ord += 1;
        ch = rb.out_ch;
        if (stage.attn) |st| try spatial(ls, st, h, w);
        if (stage.sample_kind == .up) {
            // LDM's `Upsample`: nearest up then a 3x3, fused into the patch gather. The
            // target is the grid the NEXT skip was stored at, not twice this one: the
            // encoder halved rounding up, so `2 * h` overshoots an odd dimension by a
            // row. The last output stage never upsamples, so a shallower skip exists.
            std.debug.assert(skip_top > 0);
            const target = ws.skip_hw[skip_top - 1];
            try ls.each(sample, .{ stage.sample.?, h, w, SampleMode.upsample2x, @as(?[2]usize, target) });
            h = target[0];
            w = target[1];
        }
    }

    try ls.each(out, .{ h, w, ch });
}

/// Elements the skip stack holds once a forward at this latent size has filled it.
pub fn skipElems(u: *const sd_unet.UNet, lat_h: usize, lat_w: usize) usize {
    var h = lat_h;
    var w = lat_w;
    var ch = u.cfg.model_channels;
    var total = h * w * ch;
    for (u.input_stages) |stage| {
        if (stage.res) |rb| ch = rb.out_ch;
        if (stage.sample_kind == .down) {
            h = (h + 1) / 2;
            w = (w + 1) / 2;
        }
        total += h * w * ch;
    }
    return total;
}

fn stem(d: anytype, h: usize, w: usize, ch: usize) !void {
    const ws = d.ws;
    try d.conv(&ws.cur, &ws.xin, h, w, d.u.stem, .stride1, null);
    try d.setSkip(0, &ws.cur, h * w * ch, ch, h, w);
}

fn setSkip(d: anytype, i: usize, h: usize, w: usize, ch: usize) !void {
    try d.setSkip(i, &d.ws.cur, h * w * ch, ch, h, w);
}

/// A down- or upsampling convolution of `cur`.
fn sample(d: anytype, cv: anytype, h: usize, w: usize, mode: SampleMode, out_hw: ?[2]usize) !void {
    const ws = d.ws;
    try d.conv(&ws.alt, &ws.cur, h, w, cv, mode, out_hw);
    std.mem.swap(@TypeOf(ws.cur), &ws.cur, &ws.alt);
}

fn resStep(d: anytype, rb: sd_unet.ResBlock, ordinal: usize, h: usize, w: usize) !void {
    try res(d, rb, ordinal, h, w);
    std.mem.swap(@TypeOf(d.ws.cur), &d.ws.cur, &d.ws.alt);
}

/// An output stage's ResBlock over the current activation and the popped skip,
/// concatenated along channels (current first).
fn concatRes(d: anytype, skip_top: usize, ch: usize, rb: sd_unet.ResBlock, ordinal: usize, h: usize, w: usize) !void {
    const ws = d.ws;
    try d.concatSkip(ws.alt, ws.cur, ch, ws.skips[skip_top], ws.skip_ch[skip_top], h * w);
    std.mem.swap(@TypeOf(ws.cur), &ws.cur, &ws.alt);
    try resStep(d, rb, ordinal, h, w);
}

fn out(d: anytype, h: usize, w: usize, ch: usize) !void {
    const ws = d.ws;
    try d.groupNorm(&ws.t1, &ws.cur, h * w, ch, d.u.out_norm, true);
    try d.conv(&ws.eps, &ws.t1, h, w, d.u.out_conv, .stride1, null);
}

/// A ResBlock from `ws.cur` into `ws.alt` (which it may swap with its own scratch to
/// get there; `t2` is scratch either way). `cur` must survive to the residual add, so
/// the first norm is out of place.
fn res(d: anytype, rb: sd_unet.ResBlock, ordinal: usize, h: usize, w: usize) !void {
    const ws = d.ws;
    const n = h * w;
    try d.groupNorm(&ws.t1, &ws.cur, n, rb.in_ch, rb.in_norm, true);
    try d.resConv(&ws.alt, &ws.t1, h, w, rb, ordinal);
    try d.groupNorm(&ws.t1, &ws.alt, n, rb.out_ch, rb.out_norm, true);
    try d.conv(&ws.t2, &ws.t1, h, w, rb.out_conv, .stride1, null);
    const out_n = n * rb.out_ch;
    if (rb.skip) |sk| {
        // `alt` held the first conv's output, which the second norm has consumed.
        try d.conv(&ws.alt, &ws.cur, h, w, sk, .stride1, null);
        try d.add(ws.alt, ws.t2, out_n);
    } else {
        try d.add(ws.t2, ws.cur, out_n);
        std.mem.swap(@TypeOf(ws.cur), &ws.t2, &ws.alt);
    }
}

/// A SpatialTransformer, in place on `ws.cur` (it ends in an outer residual add). Its
/// residual stream `ws.stream` is carried from block to block.
fn spatial(ls: anytype, st: sd_unet.SpatialTransformer, h: usize, w: usize) !void {
    try ls.each(spatialIn, .{ st, h, w });
    for (st.blocks) |b| try ls.each(transformerBlock, .{ b, st.channels, h * w });
    try ls.each(spatialOut, .{ st, h, w });
}

fn spatialIn(d: anytype, st: sd_unet.SpatialTransformer, h: usize, w: usize) !void {
    const ws = d.ws;
    try d.groupNorm(&ws.nb, &ws.cur, h * w, st.channels, st.norm, false);
    try proj(d, &ws.stream, &ws.nb, h, w, st.proj_in);
}

fn transformerBlock(d: anytype, b: sd_unet.TransformerBlock, ch: usize, n: usize) !void {
    const ws = d.ws;
    const heads = d.u.cfg.headsAt(ch);
    const hd = ch / heads;

    // attn1: self-attention over pixels.
    try d.layerNorm(&ws.nb, &ws.stream, n, ch, b.norm1);
    try d.gemms(&ws.nb, n, &.{ &ws.q, &ws.k, &ws.v }, &.{ b.attn1.q, b.attn1.k, b.attn1.v });
    try d.selfAttn(n, heads, hd);
    try d.gemm(&ws.nb, &ws.ao, n, b.attn1.out.w, b.attn1.out.b);
    try d.add(ws.stream, ws.nb, n * ch);

    // attn2: cross-attention onto the text conditioning, `ctx_seq` keys, not `n`.
    try d.layerNorm(&ws.nb, &ws.stream, n, ch, b.norm2);
    try d.gemm(&ws.q, &ws.nb, n, b.attn2.q, null);
    try d.crossKv(b.attn2.k, b.attn2.v);
    try d.crossAttn(n, heads, hd);
    try d.gemm(&ws.nb, &ws.ao, n, b.attn2.out.w, b.attn2.out.b);
    try d.add(ws.stream, ws.nb, n * ch);

    // ff: GEGLU, whose halves are (value, gate) and whose gate is erf-GELU.
    try d.layerNorm(&ws.nb, &ws.stream, n, ch, b.norm3);
    try d.gemm(&ws.ff, &ws.nb, n, b.ff_proj.w, b.ff_proj.b);
    try d.geglu(ws.ff, ws.gated, n, b.inner);
    try d.gemm(&ws.nb, &ws.gated, n, b.ff_out.w, b.ff_out.b);
    try d.add(ws.stream, ws.nb, n * ch);
}

fn spatialOut(d: anytype, st: sd_unet.SpatialTransformer, h: usize, w: usize) !void {
    const ws = d.ws;
    try proj(d, &ws.nb, &ws.stream, h, w, st.proj_out);
    try d.add(ws.cur, ws.nb, h * w * st.channels);
}

/// A SpatialTransformer's in/out projection: a 1x1 convolution in SD1.5, an
/// `nn.Linear` in SDXL. On channel-last activations both are the same GEMM.
fn proj(d: anytype, dst: anytype, src: anytype, h: usize, w: usize, p: sd_unet.Proj) !void {
    switch (p) {
        .conv => |cv| try d.conv(dst, src, h, w, cv, .stride1, null),
        .linear => |lin| try d.gemm(dst, src, h * w, lin.w, lin.b),
    }
}

test "a conv's device bytes: 16 bits for a dense weight whatever it is stored as, a block quant as stored" {
    const W = ops.matmul.Weight;
    const f32s: [8 * 9 * 4]f32 = @splat(0);
    const raw: [8 * 9 * 4 * 4]u8 = @splat(0);
    var cv: ops.conv.Conv2d = .{ .w = .{ .krsc = &f32s }, .co = 8, .ci = 4, .k = 3 };
    try std.testing.expectEqual(@as(u64, 8 * 36 * 2), convBytes(cv));
    cv.w = .{ .torch = .{ .w = W{ .bytes = &raw, .dtype = .f32, .rows = 8, .cols = 36 } } };
    try std.testing.expectEqual(@as(u64, 8 * 36 * 2), convBytes(cv));
    cv.w = .{ .torch = .{ .w = W{ .bytes = raw[0 .. 8 * 18], .dtype = .q4_0, .rows = 8, .cols = 36 } } };
    try std.testing.expectEqual(@as(u64, 8 * 18), convBytes(cv));
}
