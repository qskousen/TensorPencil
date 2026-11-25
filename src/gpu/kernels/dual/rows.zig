//! Row dual-target kernel bodies: one subgroup per row, lanes strided over the
//! row, subgroups striding over rows (see ../dual.zig). The host passes the ROW
//! count and sizes the launch with `dual_table.rowGroups`. Every lane of a subgroup
//! shares its row, so the early return on the row bound is uniform and the
//! reductions see every lane.

const k = @import("../dual.zig");
const Dt = k.Dt;
const Env = k.Env;

/// Row iteration shared by every body here.
inline fn Rows(e: Env) struct { row: u32, step: u32, lane: u32, lanes: u32 } {
    return .{ .row = k.sgGlobal(e), .step = k.sgTotal(e), .lane = e.sgLane(), .lanes = e.sgSize() };
}

/// Lanes-strided sum over a row with `unroll` independent accumulators, so each
/// lane keeps that many loads in flight: one load per iteration is latency-bound
/// on a single wide row (an LLM decode norm). `f` maps the loaded value.
inline fn stridedSum(e: Env, r: anytype, base: u32, dim: u32, comptime dt: Dt, comptime f: anytype) f32 {
    const unroll = 8;
    var acc: [unroll]f32 = @splat(0);
    var i = r.lane;
    while (i + (unroll - 1) * r.lanes < dim) : (i += unroll * r.lanes) {
        inline for (0..unroll) |u_| {
            const u: u32 = @intCast(u_);
            const v = e.ldT(.a, dt, base + i + u * r.lanes);
            acc[u] += f(v);
        }
    }
    while (i < dim) : (i += r.lanes) acc[0] += f(e.ldT(.a, dt, base + i));
    var s: f32 = 0;
    inline for (0..unroll) |u| s += acc[u];
    return s;
}

// The apply loops below are NOT unrolled the way `stridedSum` is: eight strided
// loads followed by eight stores in one loop body, in any form tried, crashes the
// NVIDIA SPIR-V compiler at pipeline creation. The one shape that would pay for it,
// a single wide row, is the LLM decode norm, which the CUDA wrapper keeps on its
// hand block-per-row kernel anyway.

inline fn sq(v: f32) f32 {
    return v * v;
}
inline fn id(v: f32) f32 {
    return v;
}

/// ggml_l2_norm: a[row] /= max(|a[row]|, f0). u0 = rows, u1 = dim.
pub inline fn l2normRows(e: Env) void {
    const r = Rows(e);
    const dim = e.u(1);
    var row = r.row;
    while (row < e.u(0)) : (row += r.step) {
        const base = row * dim;
        const scale = 1.0 / @max(@sqrt(k.sgSum(stridedSum(e, r, base, dim, .f32, sq))), e.f(0));
        var i = r.lane;
        while (i < dim) : (i += r.lanes) e.st(.a, base + i, e.ld(.a, base + i) * scale);
    }
}

/// The Wan VAE's channel norm: b[row] = a[row] * sqrt(dim) / max(|a[row]|, f0) * c,
/// then silu when u2. a and b in `dt`. u0 = rows, u1 = dim.
pub inline fn vaeNorm(e: Env, comptime dt: Dt) void {
    const r = Rows(e);
    const dim = e.u(1);
    var row = r.row;
    while (row < e.u(0)) : (row += r.step) {
        const base = row * dim;
        const inv = @sqrt(@as(f32, @floatFromInt(dim))) / @max(@sqrt(k.sgSum(stridedSum(e, r, base, dim, dt, sq))), e.f(0));
        var i = r.lane;
        while (i < dim) : (i += r.lanes) {
            var v = e.ldT(.a, dt, base + i) * inv * e.ld(.c, i);
            if (e.u(2) != 0) v = k.silu(v);
            e.stT(.b, dt, base + i, v);
        }
    }
}

/// `l2normRows` over rows that come in groups strided by u3 elements, the first u2
/// consecutive dim-wide rows of each group. u0 = rows, u1 = dim, u2 = rows per
/// group, u3 = group stride (elements).
pub inline fn l2normRowsG(e: Env) void {
    const r = Rows(e);
    const dim = e.u(1);
    var row = r.row;
    while (row < e.u(0)) : (row += r.step) {
        const base = (row / e.u(2)) * e.u(3) + (row % e.u(2)) * dim;
        const scale = 1.0 / @max(@sqrt(k.sgSum(stridedSum(e, r, base, dim, .f32, sq))), e.f(0));
        var i = r.lane;
        while (i < dim) : (i += r.lanes) e.st(.a, base + i, e.ld(.a, base + i) * scale);
    }
}

inline fn rmsInv(e: Env, r: anytype, base: u32, dim: u32, comptime dt: Dt) f32 {
    return 1.0 / @sqrt(k.sgSum(stridedSum(e, r, base, dim, dt, sq)) / @as(f32, @floatFromInt(dim)) + e.f(0));
}

/// b[row] = a[row] * rsqrt(mean(a[row]^2) + f0) * c, a and b in `dt`. u0 = rows, u1 = dim.
pub inline fn rmsnorm(e: Env, comptime dt: Dt) void {
    const r = Rows(e);
    const dim = e.u(1);
    var row = r.row;
    while (row < e.u(0)) : (row += r.step) {
        const base = row * dim;
        const inv = rmsInv(e, r, base, dim, dt);
        var i = r.lane;
        while (i < dim) : (i += r.lanes) e.stT(.b, dt, base + i, e.ldT(.a, dt, base + i) * inv * e.ld(.c, i));
    }
}

/// Per-head `rmsnorm` then RoPE, the normed values kept in registers, so a row is
/// bit-identical to the two kernels in turn followed by a cast to `out`.
/// a = x [rows][dim] in `in`, b = norm weight [dim], c = freqs (cos at
/// `pos * u5 + p`, sin u2 past it), d = out [rows][dim] in `out`, which may be a.
/// The first u5 pairs rotate, rotate-half (p with p + u5) or interleaved (2p with
/// 2p + 1) when u6 is set; the rest of the row is only normed.
/// u0 = rows (positions * heads), u1 = dim, u3 = heads, u4 = position of row 0.
/// f0 = eps, f1 = output scale.
pub inline fn normRope(e: Env, comptime in: Dt, comptime out: Dt) void {
    const r = Rows(e);
    const dim = e.u(1);
    const pairs = e.u(5);
    const inter = e.u(6) != 0;
    const scale = e.f(1);
    var row = r.row;
    while (row < e.u(0)) : (row += r.step) {
        const base = row * dim;
        const inv = rmsInv(e, r, base, dim, in);
        const pos = row / e.u(3) + e.u(4);
        var p = r.lane;
        while (p < pairs) : (p += r.lanes) {
            const at_lo = if (inter) 2 * p else p;
            const at_hi = if (inter) 2 * p + 1 else p + pairs;
            const lo = e.ldT(.a, in, base + at_lo) * inv * e.ld(.b, at_lo);
            const hi = e.ldT(.a, in, base + at_hi) * inv * e.ld(.b, at_hi);
            const cos_v = e.ld(.c, pos * pairs + p);
            const sin_v = e.ld(.c, e.u(2) + pos * pairs + p);
            e.stT(.d, out, base + at_lo, (lo * cos_v - hi * sin_v) * scale);
            e.stT(.d, out, base + at_hi, (hi * cos_v + lo * sin_v) * scale);
        }
        var i = 2 * pairs + r.lane;
        while (i < dim) : (i += r.lanes) e.stT(.d, out, base + i, e.ldT(.a, in, base + i) * inv * e.ld(.b, i) * scale);
    }
}

/// Residual-stream steering: move each row along a unit direction.
///
/// a = rows in `dt`, c = the direction (u4 offset, dim wide). u0 = rows, u1 = dim,
/// u2 = op (0 scales the component already there, 1 injects the direction),
/// u3 = keep the row's length, u4 = direction offset, u5 = first row. f0 = scale.
///
/// The first row is a parameter rather than a view: a Vulkan view's offset must meet the
/// storage alignment, and a row offset need not.
pub inline fn actSteer(e: Env, comptime dt: Dt) void {
    const r = Rows(e);
    const dim = e.u(1);
    const doff = e.u(4);
    var row = r.row;
    while (row < e.u(0)) : (row += r.step) {
        const base = (e.u(5) + row) * dim;
        const before = if (e.u(3) != 0) k.sgSum(stridedSum(e, r, base, dim, dt, sq)) else 0;

        // gain needs the row's component along the direction; add needs its length.
        var acc: f32 = 0;
        if (e.u(2) == 0) {
            var i = r.lane;
            while (i < dim) : (i += r.lanes) acc += e.ldT(.a, dt, base + i) * e.ld(.c, doff + i);
        } else {
            var i = r.lane;
            while (i < dim) : (i += r.lanes) acc += sq(e.ldT(.a, dt, base + i));
        }
        const m = k.sgSum(acc);
        // gain SUBTRACTS the component, add ADDS the direction.
        const step = if (e.u(2) == 0) -e.f(0) * m else e.f(0) * @sqrt(m);

        var i = r.lane;
        while (i < dim) : (i += r.lanes) e.stT(.a, dt, base + i, e.ldT(.a, dt, base + i) + step * e.ld(.c, doff + i));

        if (e.u(3) != 0) {
            const after = k.sgSum(stridedSum(e, r, base, dim, dt, sq));
            if (after > 0 and before > 0) {
                const renorm = @sqrt(before / after);
                var j = r.lane;
                while (j < dim) : (j += r.lanes) e.stT(.a, dt, base + j, e.ldT(.a, dt, base + j) * renorm);
            }
        }
    }
}

/// y[u2 + t * u4 + row] = f0 * dot(a[row * u1 ..][0..u1], b[t * u1 ..][0..u1]) for row < u0
/// and t < u3, one subgroup a weight row, which stays in cache across the t: a skinny
/// f32 weight (a router) has too few rows to fill a k-split GEMV. u1 % 4 == 0.
pub inline fn gemvRowsF32(e: Env) void {
    const r = Rows(e);
    const cols = e.u(1);
    var row = r.row;
    while (row < e.u(0)) : (row += r.step) {
        const base = row * cols;
        var t: u32 = 0;
        while (t < e.u(3)) : (t += 1) {
            var acc: f32 = 0;
            var i = r.lane * 4;
            while (i < cols) : (i += r.lanes * 4) {
                const w = e.ld4(.a, base + i);
                const x = e.ld4(.b, t * cols + i);
                acc += w[0] * x[0] + w[1] * x[1] + w[2] * x[2] + w[3] * x[3];
            }
            const total = k.sgSum(acc);
            if (r.lane == 0) e.st(.c, e.u(2) + t * e.u(4) + row, total * e.f(0));
        }
    }
}

/// One token of the Mamba2 state update, `ssm.mamba2Step`, one subgroup per (head, p)
/// row of the state, each lane owning states lane, lane + lanes, ...: a = state
/// [heads][P][N] (in place), b = the conv output [x | B | C] whose x is overwritten with
/// y (a row reads only its own x), c = the in_proj row with dt from word u4, d =
/// [dt_bias | a | D], each `heads` long. u0 = heads * P (the rows), u1 = P, u2 = N,
/// u3 = heads a group.
pub inline fn mamba2Step(e: Env) void {
    const r = Rows(e);
    const inner = e.u(0);
    const pd = e.u(1);
    const n = e.u(2);
    const heads = inner / pd;
    const groups = heads / e.u(3);
    var row = r.row;
    while (row < inner) : (row += r.step) {
        const h = row / pd;
        const g = h / e.u(3);
        const dt = k.softplus(e.ld(.c, e.u(4) + h) + e.ld(.d, h));
        const decay = k.exp(dt * e.ld(.d, heads + h));
        const xp = e.ld(.b, row);
        const dx = dt * xp;
        const bb = inner + g * n;
        const cb = inner + groups * n + g * n;
        var acc: f32 = 0;
        var s = r.lane;
        while (s < n) : (s += r.lanes) {
            const sv = e.ld(.a, row * n + s) * decay + dx * e.ld(.b, bb + s);
            e.st(.a, row * n + s, sv);
            acc += sv * e.ld(.b, cb + s);
        }
        const y = k.sgSum(acc);
        if (r.lane == 0) e.st(.b, row, y + e.ld(.d, 2 * heads + h) * xp);
    }
}

/// `rmsnorm` over groups: flattened groups are the rows, u1 their width, u2 the
/// groups per original row (the weight is u2*u1 wide).
pub inline fn groupRmsnorm(e: Env) void {
    const r = Rows(e);
    const width = e.u(1);
    var row = r.row;
    while (row < e.u(0)) : (row += r.step) {
        const base = row * width;
        const wbase = (row % e.u(2)) * width;
        const inv = rmsInv(e, r, base, width, .f32);
        var i = r.lane;
        while (i < width) : (i += r.lanes) e.st(.b, base + i, e.ld(.a, base + i) * inv * e.ld(.c, wbase + i));
    }
}

/// Fused rmsnorm + AdaLN: b = a * inv * c[premul + col] + c[shift + col], the
/// pre-norm weight already folded into premul. Offsets are u2 and u3, or per row
/// u2 + d[row]*u4 and u3 + d[row]*u4 when u4 != 0 (d holds u32 row labels, a
/// denoise mask). a and b in `dt`. u0 = rows, u1 = dim, f0 = eps.
pub inline fn rmsMod(e: Env, comptime dt: Dt) void {
    const r = Rows(e);
    const dim = e.u(1);
    // Row offsets into a, b and the index buffer, so a caller can drive a row RANGE
    // without an offset view of the buffer: a Vulkan `DeviceBuffer` is a handle with
    // nowhere to put one. Zero for a caller that passes whole buffers.
    const a_off = e.u(5) * dim;
    const b_off = e.u(6) * dim;
    const d_off: u32 = @intFromFloat(e.f(1));
    var row = r.row;
    while (row < e.u(0)) : (row += r.step) {
        const src = a_off + row * dim;
        const dst = b_off + row * dim;
        var pre = e.u(2);
        var sh = e.u(3);
        if (e.u(4) != 0) {
            const lab = e.ldW(.d, d_off + row) * e.u(4);
            pre += lab;
            sh += lab;
        }
        const inv = rmsInv(e, r, src, dim, dt);
        var i = r.lane;
        while (i < dim) : (i += r.lanes) e.stT(.b, dt, dst + i, e.ldT(.a, dt, src + i) * inv * e.ld(.c, pre + i) + e.ld(.c, sh + i));
    }
}

/// `rmsMod` writing f16 pairs scaled by f0, for a GEMM that reads half precision.
/// Rows at or past u5 are real padding (a tile-aligned batch), so they are zeroed
/// rather than normalized: their input is uninitialized and an rms over it would
/// be an inf. b = out words, dim even. u0 = rows, u1 = dim, u2 = premul offset,
/// u3 = shift offset, u5 = real rows, f0 = eps, f1 = scale. a in `dt`.
pub inline fn rmsModH16(e: Env, comptime dt: Dt) void {
    const r = Rows(e);
    const dim = e.u(1);
    var row = r.row;
    while (row < e.u(0)) : (row += r.step) {
        const base = row * dim;
        if (row >= e.u(5)) {
            var z = r.lane * 2;
            while (z < dim) : (z += r.lanes * 2) e.stW(.b, (base + z) >> 1, 0);
            continue;
        }
        const inv = rmsInv(e, r, base, dim, dt);
        var i = r.lane * 2;
        while (i < dim) : (i += r.lanes * 2) {
            const lo = (e.ldT(.a, dt, base + i) * inv * e.ld(.c, e.u(2) + i) + e.ld(.c, e.u(3) + i)) * e.f(1);
            const hi = (e.ldT(.a, dt, base + i + 1) * inv * e.ld(.c, e.u(2) + i + 1) + e.ld(.c, e.u(3) + i + 1)) * e.f(1);
            e.stW(.b, (base + i) >> 1, k.packH16(lo, hi));
        }
    }
}

/// Two-pass mean and inverse deviation of a row (deviation-based variance, since
/// the shifted E[x^2]-E[x]^2 form cancels once the mean is large).
inline fn lnStats(e: Env, r: anytype, base: u32, dim: u32, comptime dt: Dt) [2]f32 {
    const dimf: f32 = @floatFromInt(dim);
    const mean = k.sgSum(stridedSum(e, r, base, dim, dt, id)) / dimf;
    // Deviations need the mean, so this pass is written out.
    const unroll = 8;
    var acc: [unroll]f32 = @splat(0);
    var i = r.lane;
    while (i + (unroll - 1) * r.lanes < dim) : (i += unroll * r.lanes) {
        inline for (0..unroll) |u_| {
            const u: u32 = @intCast(u_);
            const dv = e.ldT(.a, dt, base + i + u * r.lanes) - mean;
            acc[u] += dv * dv;
        }
    }
    while (i < dim) : (i += r.lanes) {
        const dv = e.ldT(.a, dt, base + i) - mean;
        acc[0] += dv * dv;
    }
    var v: f32 = 0;
    inline for (0..unroll) |u| v += acc[u];
    return .{ mean, 1.0 / @sqrt(k.sgSum(v) / dimf + e.f(0)) };
}

/// LayerNorm with weight and bias: b = (a - mean) * inv * c + d, a and b `dt`.
/// u0 = rows, u1 = dim, f0 = eps.
pub inline fn layernorm(e: Env, comptime dt: Dt) void {
    layernormIo(e, dt, dt);
}

/// `layernorm` from an f32 a into b at `out`.
pub inline fn layernormFrom32(e: Env, comptime out: Dt) void {
    layernormIo(e, .f32, out);
}

inline fn layernormIo(e: Env, comptime in: Dt, comptime out: Dt) void {
    const r = Rows(e);
    const dim = e.u(1);
    var row = r.row;
    while (row < e.u(0)) : (row += r.step) {
        const base = row * dim;
        const st = lnStats(e, r, base, dim, in);
        var i = r.lane;
        while (i < dim) : (i += r.lanes) e.stT(.b, out, base + i, (e.ldT(.a, in, base + i) - st[0]) * st[1] * e.ld(.c, i) + e.ld(.d, i));
    }
}

/// Fused weightless LayerNorm + AdaLN: b = (a - mean) * inv * c[u2 + col] + c[u3 +
/// col], the (1 + scale) fold already in premul. u0 = rows, u1 = dim, f0 = eps.
pub inline fn lnMod(e: Env, comptime dt: Dt) void {
    const r = Rows(e);
    const dim = e.u(1);
    var row = r.row;
    while (row < e.u(0)) : (row += r.step) {
        const base = row * dim;
        const st = lnStats(e, r, base, dim, dt);
        var i = r.lane;
        while (i < dim) : (i += r.lanes) e.stT(.b, dt, base + i, (e.ldT(.a, dt, base + i) - st[0]) * st[1] * e.ld(.c, e.u(2) + i) + e.ld(.c, e.u(3) + i));
    }
}

/// GroupNorm pass 1, one subgroup per (group, partial): lanes walk a contiguous
/// slice of the group's positions x channels and write {count, mean, m2} to
/// d[partial*3]. Shifted sums about the group's first element, then one merge
/// across lanes, so the cancellation the plain sum-of-squares form suffers at a
/// large mean stays bounded by the spread. a = x [n][c] (`dt`).
/// u0 = groups*chunks (partials), u1 = channels, u2 = chunks per group,
/// u3 = per_group, u4 = positions.
pub inline fn gnStats(e: Env, comptime dt: Dt) void {
    const r = Rows(e);
    const nch = e.u(2);
    const per_group = e.u(3);
    var p = r.row;
    while (p < e.u(0)) : (p += r.step) {
        const g = p / nch;
        const chunk = p % nch;
        const total = e.u(4) * per_group;
        const c0 = g * per_group;
        const shift = e.ldT(.a, dt, c0);
        var n: f32 = 0;
        var s1: f32 = 0;
        var s2: f32 = 0;
        var i = chunk * r.lanes + r.lane;
        while (i < total) : (i += nch * r.lanes) {
            const at = (i / per_group) * e.u(1) + c0 + i % per_group;
            const dv = e.ldT(.a, dt, at) - shift;
            n += 1;
            s1 += dv;
            s2 += dv * dv;
        }
        const count = k.sgSum(n);
        const sum1 = k.sgSum(s1);
        const sum2 = k.sgSum(s2);
        if (r.lane == 0) {
            var mean: f32 = 0;
            var m2: f32 = 0;
            if (count > 0) {
                const t = sum1 / count;
                mean = shift + t;
                m2 = @max(sum2 - sum1 * t, 0);
            }
            e.st(.d, p * 3, count);
            e.st(.d, p * 3 + 1, mean);
            e.st(.d, p * 3 + 2, m2);
        }
    }
}


/// Per-row dynamic int8 scale = max|a[row]| / 127, clamped off zero, to b[row].
/// u0 = rows, u1 = cols.
pub inline fn rowmaxI8(e: Env) void {
    const r = Rows(e);
    const cols = e.u(1);
    var row = r.row;
    while (row < e.u(0)) : (row += r.step) {
        var amax: f32 = 0;
        var i = r.lane;
        while (i < cols) : (i += r.lanes) amax = @max(amax, @abs(e.ld(.a, row * cols + i)));
        const m = k.sgMax(amax);
        if (r.lane == 0) e.st(.b, row, @max(m / 127.0, 1e-12));
    }
}
