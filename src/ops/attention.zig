//! Softmax attention with grouped-query support.
//!
//! Streaming formulation: scores for one (head, query) pair at a time, so
//! memory is O(seq_kv) per task instead of O(seq^2). Activations are
//! [seq, n_heads * head_dim] row-major, matching the rest of the engine. A long
//! plain non-causal attention (a ViT, a VAE mid-block) instead runs per head as two
//! GEMMs around a row softmax (`attentionGemm`), the streaming loop being a dot
//! product per key.

const std = @import("std");
const vmath = @import("vmath.zig");
const cancel = @import("cancel.zig");
const matmul = @import("matmul.zig");

pub const Params = struct {
    seq_q: usize,
    seq_kv: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    /// Causal masking (Qwen text encoder / LLM decode). Queries are the LAST
    /// seq_q positions of the kv sequence: query i attends to keys
    /// [0, seq_kv - seq_q + i]. seq_q == seq_kv is the classic full-sequence
    /// case; seq_q == 1 with a longer seq_kv is KV-cached decode.
    causal: bool = false,
    /// Per-key boolean mask, true = attend (Krea 2 text refiner). Length seq_kv.
    key_mask: ?[]const bool = null,
    /// Per-query EXCLUSIVE key bound, length seq_q, overriding `causal` and
    /// `bidirectional`. SenseNova's block-causal prefix is exactly this: a
    /// reference image's tokens all share one time index and see each other in
    /// full, everything else is causal, and because the time index never
    /// decreases along the sequence each query's allowed set stays the
    /// contiguous range `[0, kv_end[i])`.
    kv_end: ?[]const u32 = null,
    /// Score scale; defaults to 1/sqrt(head_dim).
    scale: ?f32 = null,
    /// Sliding-window attention (Gemma 3 local layers): 0 = disabled (full
    /// causal). When > 0 (and causal), query at absolute position p attends
    /// only keys in [p - window + 1, p]. Requires causal.
    window: usize = 0,
    /// Bidirectional block (Gemma 3/4 image-token prefill): every query attends
    /// FORWARD to the whole kv sequence (keys [.., seq_kv)) instead of stopping
    /// at its own position, so a contiguous image block sees itself in full.
    /// The causal-to-prefix and sliding-window LOWER bound still track each
    /// query's OWN absolute position (a Gemma image block is smaller than the
    /// window, so extending kv_end never clips a legitimate prefix key).
    /// Requires causal (image prefill is always a causal-model prefill).
    bidirectional: bool = false,
    /// Local attention for a non-causal encoder: query i attends the keys j with
    /// |i - j| <= radius (HF's bidirectional sliding window). 0 = disabled.
    /// Requires !causal and seq_q == seq_kv.
    radius: usize = 0,
    /// Ring-buffer KV storage (gemma3/gemma4 LOCAL layers, TODO lever 1): 0 =
    /// linear (row = absolute position). When > 0, key/value for absolute
    /// position j lives at row `j % ring`, so k/v hold `ring` rows instead of
    /// `seq_kv`. Scores/positions stay absolute; only the K/V data row wraps.
    ring: usize = 0,
};

pub const Error = matmul.Error;

/// The size from which a plain non-causal attention runs as GEMMs.
const gemm_min_scores = 1 << 16;

/// out[seq_q, n_heads*head_dim] = softmax(q k^T * scale) v, per head.
/// KV head h_kv = h / (n_heads / n_kv_heads) (repeat_interleave semantics).
pub fn attention(
    io: std.Io,
    gpa: std.mem.Allocator,
    out: []f32,
    q: []const f32,
    k: []const f32,
    v: []const f32,
    params: Params,
) Error!void {
    // A radius that reaches every key is no window, and must not cost the GEMM path.
    var p = params;
    if (p.radius + 1 >= p.seq_kv) p.radius = 0;
    const hd = p.head_dim;
    // Ring layers store `ring` rows instead of the full seq_kv (row = pos%ring).
    const kv_rows = if (p.ring != 0) p.ring else p.seq_kv;
    std.debug.assert(q.len == p.seq_q * p.n_heads * hd);
    std.debug.assert(k.len == kv_rows * p.n_kv_heads * hd);
    std.debug.assert(v.len == kv_rows * p.n_kv_heads * hd);
    std.debug.assert(out.len == q.len);
    std.debug.assert(p.n_heads % p.n_kv_heads == 0);
    if (p.causal) std.debug.assert(p.seq_q <= p.seq_kv);
    if (p.bidirectional) std.debug.assert(p.causal);
    if (p.radius != 0) std.debug.assert(!p.causal and p.seq_q == p.seq_kv);
    if (p.key_mask) |mask| std.debug.assert(mask.len == p.seq_kv);
    if (p.kv_end) |e| {
        std.debug.assert(e.len == p.seq_q);
        for (e) |x| std.debug.assert(x <= p.seq_kv);
    }

    const plain = !p.causal and !p.bidirectional and p.key_mask == null and p.kv_end == null and
        p.window == 0 and p.radius == 0 and p.ring == 0;
    if (plain and p.seq_q * p.seq_kv >= gemm_min_scores) return attentionGemm(io, gpa, out, q, k, v, p);

    // Split each head's queries into chunks so even single-head attention
    // (the VAE mid-block: 1 head over all spatial positions) parallelizes.
    const n_threads = std.Thread.getCpuCount() catch 1;
    const small = p.seq_q * p.seq_kv * hd < (1 << 16);
    const want_tasks: usize = if (small or n_threads == 1) 1 else 2 * n_threads;
    const rep = p.n_heads / p.n_kv_heads;
    const kv_grouped = rep >= 4 and rep <= 64 and rep % 4 == 0 and p.seq_q >= 16 and n_threads > 1;
    const tok = cancel.token;

    if (kv_grouped) {
        // One task owns a KV head's whole GQA group and a query chunk: every
        // key/value row is loaded once and shared by the group's query heads.
        const want_kv_tasks = 4 * n_threads;
        const q_chunks = @max(1, std.math.divCeil(usize, want_kv_tasks, p.n_kv_heads) catch unreachable);
        const q_chunk_len = std.math.divCeil(usize, p.seq_q, q_chunks) catch unreachable;
        const q_blocks = std.math.divCeil(usize, p.seq_q, q_chunk_len) catch unreachable;
        const n_tasks = p.n_kv_heads * q_blocks;
        const scratch = try gpa.alloc(f32, n_tasks * rep * p.seq_kv);
        defer gpa.free(scratch);
        var group: std.Io.Group = .init;
        defer group.cancel(io);
        var task: usize = 0;
        for (0..p.n_kv_heads) |hk| {
            var q_start: usize = 0;
            while (q_start < p.seq_q) : (q_start += q_chunk_len) {
                const q_end = @min(q_start + q_chunk_len, p.seq_q);
                const sl = rep * p.seq_kv;
                group.async(io, kvHeadTask, .{ out, q, k, v, p, hk, q_start, q_end, scratch[task * sl ..][0..sl], tok });
                task += 1;
            }
        }
        try group.await(io);
        if (cancel.canceled(tok)) return error.Canceled;
        return;
    }

    const q_chunks = @max(1, std.math.divCeil(usize, want_tasks, p.n_heads) catch unreachable);
    const q_chunk_len = std.math.divCeil(usize, p.seq_q, q_chunks) catch unreachable;
    const n_tasks = p.n_heads * q_chunks;

    const scratch = try gpa.alloc(f32, n_tasks * p.seq_kv);
    defer gpa.free(scratch);

    if (n_tasks == 1) {
        headTask(out, q, k, v, p, 0, 0, p.seq_q, scratch, tok);
        if (cancel.canceled(tok)) return error.Canceled;
        return;
    }

    var group: std.Io.Group = .init;
    defer group.cancel(io);
    var task: usize = 0;
    for (0..p.n_heads) |h| {
        var q_start: usize = 0;
        while (q_start < p.seq_q) : (q_start += q_chunk_len) {
            const q_end = @min(q_start + q_chunk_len, p.seq_q);
            group.async(io, headTask, .{ out, q, k, v, p, h, q_start, q_end, scratch[task * p.seq_kv ..][0..p.seq_kv], tok });
            task += 1;
        }
    }
    try group.await(io);
    if (cancel.canceled(tok)) return error.Canceled;
}

/// GQA-grouped twin of `headTask`: one KV head's `rep` query heads share each
/// loaded K/V row. Scores stay [rep][seq_kv] per task, and every vector dot and
/// value accumulation runs in the same d/j order as `headTask`, so the
/// result is bit-identical to running each head separately.
fn kvHeadTask(
    out: []f32,
    q: []const f32,
    k: []const f32,
    v: []const f32,
    p: Params,
    hk: usize,
    q_start: usize,
    q_end: usize,
    scores: []f32,
    tok: cancel.Token,
) void {
    const hd = p.head_dim;
    const rep = p.n_heads / p.n_kv_heads;
    const q_stride = p.n_heads * hd;
    const kv_stride = p.n_kv_heads * hd;
    const scale = p.scale orelse 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    const vlen = comptime std.simd.suggestVectorLength(f32) orelse 8;
    const Vec = @Vector(vlen, f32);
    const G = 4;
    const zero: Vec = @splat(0);
    var maxs_buf: [64]f32 = undefined;
    var invs_buf: [64]f32 = undefined;
    const maxs = maxs_buf[0..rep];
    const invs = invs_buf[0..rep];

    for (q_start..q_end) |i| {
        if (cancel.canceled(tok)) return;
        const causal_end = if (p.causal) p.seq_kv - p.seq_q + i + 1 else p.seq_kv;
        var kv_end = if (p.kv_end) |e| @as(usize, e[i]) else if (p.bidirectional) p.seq_kv else causal_end;
        var kv_start = if (p.window != 0 and causal_end > p.window) causal_end - p.window else 0;
        if (p.radius != 0) {
            kv_start = i -| p.radius;
            kv_end = @min(kv_end, i + p.radius + 1);
        }
        @memset(maxs, -std.math.inf(f32));

        var j = kv_start;
        while (j < kv_end) : (j += 1) {
            if (p.key_mask) |mask| if (!mask[j]) {
                for (0..rep) |r| scores[r * p.seq_kv + j] = -std.math.inf(f32);
                continue;
            };
            const jr = if (p.ring != 0) j % p.ring else j;
            const krow = k[jr * kv_stride + hk * hd ..][0..hd];
            var grp: usize = 0;
            while (grp < rep / G) : (grp += 1) {
                var acc: [G]Vec = .{ zero, zero, zero, zero };
                var d: usize = 0;
                while (d + vlen <= hd) : (d += vlen) {
                    const kvv: Vec = krow[d..][0..vlen].*;
                    inline for (0..G) |hh| {
                        const r = grp * G + hh;
                        const qrow = q[i * q_stride + (hk * rep + r) * hd ..][0..hd];
                        const qv: Vec = qrow[d..][0..vlen].*;
                        acc[hh] += qv * kvv;
                    }
                }
                inline for (0..G) |hh| {
                    const r = grp * G + hh;
                    var sum: f32 = @reduce(.Add, acc[hh]);
                    const qrow = q[i * q_stride + (hk * rep + r) * hd ..][0..hd];
                    var dd: usize = d;
                    while (dd < hd) : (dd += 1) sum += qrow[dd] * krow[dd];
                    const sc = sum * scale;
                    scores[r * p.seq_kv + j] = sc;
                    maxs[r] = @max(maxs[r], sc);
                }
            }
        }

        for (0..rep) |r| {
            const row = scores[r * p.seq_kv ..][0..p.seq_kv];
            if (maxs[r] == -std.math.inf(f32)) {
                invs[r] = 0;
                continue;
            }
            const mx: Vec = @splat(maxs[r]);
            var acc: Vec = zero;
            var jj: usize = kv_start;
            while (jj + vlen <= kv_end) : (jj += vlen) {
                const e = vmath.expVec(@as(Vec, row[jj..][0..vlen].*) - mx);
                row[jj..][0..vlen].* = e;
                acc += e;
            }
            var denom: f32 = @reduce(.Add, acc);
            while (jj < kv_end) : (jj += 1) {
                const e = @exp(row[jj] - maxs[r]);
                row[jj] = e;
                denom += e;
            }
            invs[r] = 1.0 / denom;
        }

        var grp2: usize = 0;
        while (grp2 < rep / G) : (grp2 += 1) {
            var d: usize = 0;
            while (d < hd) {
                if (d + vlen <= hd) {
                    var accv: [G]Vec = .{ zero, zero, zero, zero };
                    var jj: usize = kv_start;
                    while (jj < kv_end) : (jj += 1) {
                        const jr = if (p.ring != 0) jj % p.ring else jj;
                        const vvec: Vec = v[jr * kv_stride + hk * hd + d ..][0..vlen].*;
                        inline for (0..G) |hh| {
                            const r = grp2 * G + hh;
                            const inv = invs[r];
                            const w = if (inv == 0) 0.0 else scores[r * p.seq_kv + jj] * inv;
                            if (w != 0) accv[hh] += @as(Vec, @splat(w)) * vvec;
                        }
                    }
                    inline for (0..G) |hh| {
                        const r = grp2 * G + hh;
                        const orow = out[i * q_stride + (hk * rep + r) * hd + d ..][0..vlen];
                        orow.* = accv[hh];
                    }
                    d += vlen;
                } else {
                    var sums: [G]f32 = .{ 0, 0, 0, 0 };
                    var jj: usize = kv_start;
                    while (jj < kv_end) : (jj += 1) {
                        const jr = if (p.ring != 0) jj % p.ring else jj;
                        const vv = v[jr * kv_stride + hk * hd + d];
                        inline for (0..G) |hh| {
                            const r = grp2 * G + hh;
                            const inv = invs[r];
                            const w = if (inv == 0) 0.0 else scores[r * p.seq_kv + jj] * inv;
                            if (w != 0) sums[hh] += w * vv;
                        }
                    }
                    inline for (0..G) |hh| {
                        const r = grp2 * G + hh;
                        out[i * q_stride + (hk * rep + r) * hd + d] = sums[hh];
                    }
                    d += 1;
                }
            }
        }
    }
}

/// Per KV head: K `[seq_kv][hd]` and V transposed `[hd][seq_kv]` gathered once, then
/// for each query head on it and each chunk of queries, `S = (Q * scale) K^T`, a row
/// softmax, and `O = P V`. Chunks keep `S` to about 16 MiB.
fn attentionGemm(io: std.Io, gpa: std.mem.Allocator, out: []f32, q: []const f32, k: []const f32, v: []const f32, p: Params) Error!void {
    const hd = p.head_dim;
    const rep_ = p.n_heads / p.n_kv_heads;
    const scale = p.scale orelse 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    const qc = std.math.clamp((4 << 20) / p.seq_kv, 1, p.seq_q);
    const kh = try gpa.alloc(f32, p.seq_kv * hd);
    defer gpa.free(kh);
    const vt = try gpa.alloc(f32, hd * p.seq_kv);
    defer gpa.free(vt);
    const qh = try gpa.alloc(f32, qc * hd);
    defer gpa.free(qh);
    const sc = try gpa.alloc(f32, qc * p.seq_kv);
    defer gpa.free(sc);
    const oh = try gpa.alloc(f32, qc * hd);
    defer gpa.free(oh);
    const kv_stride = p.n_kv_heads * hd;
    const q_stride = p.n_heads * hd;

    for (0..p.n_kv_heads) |hk| {
        for (0..p.seq_kv) |j| {
            const src_k = k[j * kv_stride + hk * hd ..][0..hd];
            @memcpy(kh[j * hd ..][0..hd], src_k);
            for (v[j * kv_stride + hk * hd ..][0..hd], 0..) |x, d| vt[d * p.seq_kv + j] = x;
        }
        const kw = matmul.Weight.fromF32(kh, p.seq_kv, hd);
        const vw = matmul.Weight.fromF32(vt, hd, p.seq_kv);
        for (hk * rep_..(hk + 1) * rep_) |h| {
            var q0: usize = 0;
            while (q0 < p.seq_q) : (q0 += qc) {
                const n = @min(qc, p.seq_q - q0);
                for (0..n) |i| for (q[(q0 + i) * q_stride + h * hd ..][0..hd], qh[i * hd ..][0..hd]) |x, *d| {
                    d.* = x * scale;
                };
                const s = sc[0 .. n * p.seq_kv];
                try matmul.matmul(io, gpa, s, qh[0 .. n * hd], n, kw, null);
                try softmaxRows(io, s, n, p.seq_kv);
                try matmul.matmul(io, gpa, oh[0 .. n * hd], s, n, vw, null);
                for (0..n) |i| @memcpy(out[(q0 + i) * q_stride + h * hd ..][0..hd], oh[i * hd ..][0..hd]);
            }
        }
    }
}

/// `softmaxRow` over `n` rows of `len`, spread over the cores.
fn softmaxRows(io: std.Io, s: []f32, n: usize, len: usize) Error!void {
    const tasks = @min(n, 2 * (std.Thread.getCpuCount() catch 1));
    if (tasks <= 1) {
        softmaxSpan(s, 0, n, len);
        return;
    }
    const per = std.math.divCeil(usize, n, tasks) catch unreachable;
    var group: std.Io.Group = .init;
    defer group.cancel(io);
    var r: usize = 0;
    while (r < n) : (r += per) group.async(io, softmaxSpan, .{ s, r, @min(r + per, n), len });
    try group.await(io);
}

fn softmaxSpan(s: []f32, r0: usize, r1: usize, len: usize) void {
    for (r0..r1) |i| softmaxRow(s[i * len ..][0..len]);
}

fn softmaxRow(row: []f32) void {
    var mx = -std.math.inf(f32);
    for (row) |x| mx = @max(mx, x);
    var sum: f32 = 0;
    const vlen = vmath.vlen;
    const mv: vmath.Vec = @splat(mx);
    var acc: vmath.Vec = @splat(0);
    var j: usize = 0;
    while (j + vlen <= row.len) : (j += vlen) {
        const e = vmath.expVec(@as(vmath.Vec, row[j..][0..vlen].*) - mv);
        row[j..][0..vlen].* = e;
        acc += e;
    }
    sum = @reduce(.Add, acc);
    while (j < row.len) : (j += 1) {
        row[j] = @exp(row[j] - mx);
        sum += row[j];
    }
    const inv = 1.0 / sum;
    for (row) |*x| x.* *= inv;
}

fn headTask(
    out: []f32,
    q: []const f32,
    k: []const f32,
    v: []const f32,
    p: Params,
    h: usize,
    q_start: usize,
    q_end: usize,
    scores: []f32,
    tok: cancel.Token,
) void {
    const hd = p.head_dim;
    const rep = p.n_heads / p.n_kv_heads;
    const h_kv = h / rep;
    const q_stride = p.n_heads * hd;
    const kv_stride = p.n_kv_heads * hd;
    const scale = p.scale orelse 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));

    for (q_start..q_end) |i| {
        if (cancel.canceled(tok)) return; // attention() reports error.Canceled
        const qrow = q[i * q_stride + h * hd ..][0..hd];
        // Causal upper bound for THIS query's own position; the sliding-window
        // lower bound tracks it too. A bidirectional block extends only the
        // upper bound forward to the full sequence (keys added after the query).
        const causal_end = if (p.causal) p.seq_kv - p.seq_q + i + 1 else p.seq_kv;
        var kv_end = if (p.kv_end) |e| @as(usize, e[i]) else if (p.bidirectional) p.seq_kv else causal_end;
        // Sliding window: drop keys older than `window` positions back.
        var kv_start = if (p.window != 0 and causal_end > p.window) causal_end - p.window else 0;
        if (p.radius != 0) {
            kv_start = i -| p.radius;
            kv_end = @min(kv_end, i + p.radius + 1);
        }

        var max_score = -std.math.inf(f32);
        for (kv_start..kv_end) |j| {
            if (p.key_mask) |mask| if (!mask[j]) {
                scores[j] = -std.math.inf(f32);
                continue;
            };
            const jr = if (p.ring != 0) j % p.ring else j;
            const krow = k[jr * kv_stride + h_kv * hd ..][0..hd];
            const s = dot(qrow, krow) * scale;
            scores[j] = s;
            max_score = @max(max_score, s);
        }

        const orow = out[i * q_stride + h * hd ..][0..hd];
        @memset(orow, 0);
        if (max_score == -std.math.inf(f32)) continue; // fully masked row

        var denom: f32 = 0;
        {
            const vlen = vmath.vlen;
            const mx: vmath.Vec = @splat(max_score);
            var acc: vmath.Vec = @splat(0);
            var j: usize = kv_start;
            while (j + vlen <= kv_end) : (j += vlen) {
                const e = vmath.expVec(@as(vmath.Vec, scores[j..][0..vlen].*) - mx);
                scores[j..][0..vlen].* = e;
                acc += e;
            }
            denom = @reduce(.Add, acc);
            while (j < kv_end) : (j += 1) {
                const e = @exp(scores[j] - max_score);
                scores[j] = e;
                denom += e;
            }
        }
        const inv = 1.0 / denom;
        for (kv_start..kv_end) |j| {
            const weight = scores[j] * inv;
            if (weight == 0) continue;
            const jr = if (p.ring != 0) j % p.ring else j;
            const vrow = v[jr * kv_stride + h_kv * hd ..][0..hd];
            for (orow, vrow) |*o, vv| o.* += weight * vv;
        }
    }
}

pub const TreeParams = struct {
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    /// Score scale; defaults to 1/sqrt(head_dim).
    scale: ?f32 = null,
};

/// Tree-verify attention (speculative tree drafting):
/// `parents.len` query nodes, node i attending the full committed prefix
/// plus its own ancestor chain among the batch rows (parents[i] < i;
/// parents[0] == 0 is the root, which attends only the prefix and itself).
/// q/out are [n][n_heads*hd]; k/v_prefix are the cached rows
/// [prefix_len][n_kv_heads*hd]; k/v_tree are the batch rows [n][kv_dim].
/// Serial per (node, head), verify batches are tiny and this is the
/// reference implementation for the GPU kernels, not a production CPU path.
pub fn attentionTree(
    gpa: std.mem.Allocator,
    out: []f32,
    q: []const f32,
    k_prefix: []const f32,
    v_prefix: []const f32,
    k_tree: []const f32,
    v_tree: []const f32,
    parents: []const u32,
    p: TreeParams,
) error{OutOfMemory}!void {
    const hd = p.head_dim;
    const n = parents.len;
    const q_stride = p.n_heads * hd;
    const kv_stride = p.n_kv_heads * hd;
    const prefix_len = k_prefix.len / kv_stride;
    std.debug.assert(q.len == n * q_stride and out.len == q.len);
    std.debug.assert(k_prefix.len == prefix_len * kv_stride and v_prefix.len == k_prefix.len);
    std.debug.assert(k_tree.len == n * kv_stride and v_tree.len == k_tree.len);
    std.debug.assert(p.n_heads % p.n_kv_heads == 0);
    const rep = p.n_heads / p.n_kv_heads;
    const scale = p.scale orelse 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));

    const scores = try gpa.alloc(f32, prefix_len + n);
    defer gpa.free(scores);
    var anc: [64]u32 = undefined; // ancestor chain, root first (n <= spec.max_tree_nodes)
    std.debug.assert(n <= anc.len);

    for (0..n) |i| {
        // Node i's ancestor chain (including itself), depth order.
        var depth: usize = 0;
        {
            var j: u32 = @intCast(i);
            while (true) {
                anc[depth] = j;
                depth += 1;
                if (j == 0) break;
                std.debug.assert(parents[j] < j);
                j = parents[j];
            }
            std.mem.reverse(u32, anc[0..depth]);
        }
        const kv_len = prefix_len + depth;

        for (0..p.n_heads) |h| {
            const h_kv = h / rep;
            const qrow = q[i * q_stride + h * hd ..][0..hd];

            var max_score = -std.math.inf(f32);
            for (0..kv_len) |j| {
                const krow = if (j < prefix_len)
                    k_prefix[j * kv_stride + h_kv * hd ..][0..hd]
                else
                    k_tree[anc[j - prefix_len] * kv_stride + h_kv * hd ..][0..hd];
                const s = dot(qrow, krow) * scale;
                scores[j] = s;
                max_score = @max(max_score, s);
            }

            var denom: f32 = 0;
            for (scores[0..kv_len]) |*s| {
                s.* = @exp(s.* - max_score);
                denom += s.*;
            }
            const inv = 1.0 / denom;

            const orow = out[i * q_stride + h * hd ..][0..hd];
            @memset(orow, 0);
            for (0..kv_len) |j| {
                const weight = scores[j] * inv;
                const vrow = if (j < prefix_len)
                    v_prefix[j * kv_stride + h_kv * hd ..][0..hd]
                else
                    v_tree[anc[j - prefix_len] * kv_stride + h_kv * hd ..][0..hd];
                for (orow, vrow) |*o, vv| o.* += weight * vv;
            }
        }
    }
}

fn dot(a: []const f32, b: []const f32) f32 {
    const vlen = comptime std.simd.suggestVectorLength(f32) orelse 8;
    const Vec = @Vector(vlen, f32);
    var acc: Vec = @splat(0);
    var i: usize = 0;
    while (i + vlen <= a.len) : (i += vlen) {
        const av: Vec = a[i..][0..vlen].*;
        const bv: Vec = b[i..][0..vlen].*;
        acc += av * bv;
    }
    var sum: f32 = @reduce(.Add, acc);
    while (i < a.len) : (i += 1) sum += a[i] * b[i];
    return sum;
}

// Reference values generated by tools/gen_op_fixtures.py (torch sdpa):
// seq 3, heads 2, kv_heads 1, head_dim 4, layout [seq, heads*hd].
const attn_q = [_]f32{ -1.12583983, -1.1523602, -0.250578582, -0.433878809, 0.166455343, 0.87438184, -0.143473849, -0.111609332, 0.848710358, 0.692009151, -0.31601277, -2.11521935, 0.931826591, 1.25900924, 2.00498056, 0.0537369028, 0.468096405, -0.157712445, 1.44366014, 0.266049415, 0.618056655, -0.412802219, -0.841064811, -2.31604195 };
const attn_k = [_]f32{ 0.370393544, 1.45650256, 0.939809918, 0.774848819, 0.191869423, 1.26379478, -1.29043508, -0.791102707, -0.0208794735, -0.718480051, 0.518636763, -1.31252193 };
const attn_v = [_]f32{ 0.191995069, 0.542771339, -2.21877933, 0.258984536, -1.02970219, -0.50075841, 0.273367733, -0.918099999, -0.0404210873, 0.288116813, -0.00753730815, -0.914495468 };
const attn_out = [_]f32{ -0.233936831, 0.140385717, -0.156303599, -0.80384618, -0.3932935, 0.0334626585, -0.734680712, -0.463540882, -0.583657682, -0.13896063, -0.0424246602, -0.813088059, 0.0828519836, 0.443475634, -1.80830443, 0.0511539057, 0.00270056119, 0.361810803, -1.23623109, -0.249404013, -0.469629675, -0.0521637946, 0.05305776, -0.882563472 };
const attn_causal_out = [_]f32{ 0.191995069, 0.542771339, -2.21877933, 0.258984536, 0.191995069, 0.542771339, -2.21877933, 0.258984536, -0.866005778, -0.360934854, -0.0605574213, -0.760381341, 0.0977972746, 0.46231094, -2.02662444, 0.168226555, 0.00270056119, 0.361810803, -1.23623109, -0.249404013, -0.469629675, -0.0521637946, 0.05305776, -0.882563472 };

test "gqa attention matches torch sdpa" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var out: [24]f32 = undefined;
    try attention(io, gpa, &out, &attn_q, &attn_k, &attn_v, .{
        .seq_q = 3,
        .seq_kv = 3,
        .n_heads = 2,
        .n_kv_heads = 1,
        .head_dim = 4,
    });
    for (attn_out, out) |e, a| try std.testing.expectApproxEqAbs(e, a, 3e-6);
}

test "attention honors the threadlocal cancel token" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var out: [24]f32 = undefined;
    var flag = std.atomic.Value(bool).init(true);
    cancel.token = &flag;
    defer cancel.token = null;
    try std.testing.expectError(error.Canceled, attention(io, gpa, &out, &attn_q, &attn_k, &attn_v, .{
        .seq_q = 3,
        .seq_kv = 3,
        .n_heads = 2,
        .n_kv_heads = 1,
        .head_dim = 4,
    }));
}

test "causal attention matches torch sdpa" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var out: [24]f32 = undefined;
    try attention(io, gpa, &out, &attn_q, &attn_k, &attn_v, .{
        .seq_q = 3,
        .seq_kv = 3,
        .n_heads = 2,
        .n_kv_heads = 1,
        .head_dim = 4,
        .causal = true,
    });
    for (attn_causal_out, out) |e, a| try std.testing.expectApproxEqAbs(e, a, 3e-6);
}

test "sliding-window attention" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const p: Params = .{ .seq_q = 3, .seq_kv = 3, .n_heads = 2, .n_kv_heads = 1, .head_dim = 4, .causal = true };

    // window >= seq_kv is identical to full causal.
    {
        var out: [24]f32 = undefined;
        var pw = p;
        pw.window = 3;
        try attention(io, gpa, &out, &attn_q, &attn_k, &attn_v, pw);
        for (attn_causal_out, out) |e, a| try std.testing.expectApproxEqAbs(e, a, 3e-6);
    }
    // window == 1: query i attends only key i, so each output row is that
    // position's V (softmax over a single key), for both GQA heads.
    {
        var out: [24]f32 = undefined;
        var pw = p;
        pw.window = 1;
        try attention(io, gpa, &out, &attn_q, &attn_k, &attn_v, pw);
        for (0..3) |i| {
            for (0..2) |h| {
                for (0..4) |d| {
                    try std.testing.expectApproxEqAbs(attn_v[i * 4 + d], out[i * 8 + h * 4 + d], 3e-6);
                }
            }
        }
    }
}

test "bidirectional block attends the full sequence forward" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    // A whole-batch bidirectional block (image-token prefill, no prefix) makes
    // every query attend every key forward AND back, identical to plain
    // non-causal attention, even though `causal` is set.
    {
        var out: [24]f32 = undefined;
        try attention(io, gpa, &out, &attn_q, &attn_k, &attn_v, .{
            .seq_q = 3,
            .seq_kv = 3,
            .n_heads = 2,
            .n_kv_heads = 1,
            .head_dim = 4,
            .causal = true,
            .bidirectional = true,
        });
        for (attn_out, out) |e, a| try std.testing.expectApproxEqAbs(e, a, 3e-6);
    }
    // With a prefix (seq_q < seq_kv): the block queries (rows 1,2) still attend
    // the whole kv sequence, the prefix key 0 AND the forward key 2, so their
    // outputs equal the corresponding full-attention rows. Confirms the forward
    // extension is not clipped by the query's own causal position.
    {
        var out: [16]f32 = undefined;
        try attention(io, gpa, &out, attn_q[8..], &attn_k, &attn_v, .{
            .seq_q = 2,
            .seq_kv = 3,
            .n_heads = 2,
            .n_kv_heads = 1,
            .head_dim = 4,
            .causal = true,
            .bidirectional = true,
        });
        for (attn_out[8..], out) |e, a| try std.testing.expectApproxEqAbs(e, a, 3e-6);
    }
}

test "bidirectional window bounds only the backward reach" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    // window=1 + bidirectional: query i attends [i, seq_kv). The last query
    // (row 2) sees only key 2 (its own position; nothing forward), so its
    // output is that key's V. Row 0 has no backward reach clipped, so the
    // forward extension still lets it see the whole sequence (== full row 0).
    var out: [24]f32 = undefined;
    try attention(io, gpa, &out, &attn_q, &attn_k, &attn_v, .{
        .seq_q = 3,
        .seq_kv = 3,
        .n_heads = 2,
        .n_kv_heads = 1,
        .head_dim = 4,
        .causal = true,
        .bidirectional = true,
        .window = 1,
    });
    // Row 0 == full-attention row 0 (nothing behind it to window off).
    for (0..8) |i| try std.testing.expectApproxEqAbs(attn_out[i], out[i], 3e-6);
    // Row 2 collapses to key 2's V for both GQA heads (single-key softmax).
    for (0..2) |h| for (0..4) |d| {
        try std.testing.expectApproxEqAbs(attn_v[2 * 4 + d], out[2 * 8 + h * 4 + d], 3e-6);
    };
}

test "the GEMM path matches the streaming one" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    // Long enough to take the GEMM path, GQA, a head width off any SIMD multiple.
    const p: Params = .{ .seq_q = 300, .seq_kv = 300, .n_heads = 4, .n_kv_heads = 2, .head_dim = 40, .scale = 0.3 };
    try std.testing.expect(p.seq_q * p.seq_kv >= gemm_min_scores);
    var rng = std.Random.DefaultPrng.init(7);
    const r = rng.random();
    const q = try gpa.alloc(f32, p.seq_q * p.n_heads * p.head_dim);
    defer gpa.free(q);
    const k = try gpa.alloc(f32, p.seq_kv * p.n_kv_heads * p.head_dim);
    defer gpa.free(k);
    const v = try gpa.alloc(f32, k.len);
    defer gpa.free(v);
    for (q) |*x| x.* = r.floatNorm(f32);
    for (k) |*x| x.* = r.floatNorm(f32);
    for (v) |*x| x.* = r.floatNorm(f32);
    const want = try gpa.alloc(f32, q.len);
    defer gpa.free(want);
    const got = try gpa.alloc(f32, q.len);
    defer gpa.free(got);
    // A key mask of all-true forces the streaming loop with the same math.
    const mask = try gpa.alloc(bool, p.seq_kv);
    defer gpa.free(mask);
    @memset(mask, true);
    var ps = p;
    ps.key_mask = mask;
    try attention(io, gpa, want, q, k, v, ps);
    try attention(io, gpa, got, q, k, v, p);
    var maxd: f32 = 0;
    for (want, got) |a, b| maxd = @max(maxd, @abs(a - b));
    errdefer std.debug.print("gemm vs streaming: max abs {d}\n", .{maxd});
    try std.testing.expect(maxd < 1e-5);
}

test "radius clips both directions" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const p: Params = .{ .seq_q = 3, .seq_kv = 3, .n_heads = 2, .n_kv_heads = 1, .head_dim = 4 };
    var out: [24]f32 = undefined;
    var rp = p;
    rp.radius = 1;
    try attention(io, gpa, &out, &attn_q, &attn_k, &attn_v, rp);
    // Row 1 reaches every key, so it is the unmasked row.
    var full: [24]f32 = undefined;
    try attention(io, gpa, &full, &attn_q, &attn_k, &attn_v, p);
    for (8..16) |i| try std.testing.expectApproxEqAbs(full[i], out[i], 3e-6);
    // Row 0 sees keys {0, 1} and row 2 sees {1, 2}: full attention over those two.
    var two: [16]f32 = undefined;
    const p2: Params = .{ .seq_q = 2, .seq_kv = 2, .n_heads = 2, .n_kv_heads = 1, .head_dim = 4 };
    try attention(io, gpa, &two, attn_q[0..16], attn_k[0..8], attn_v[0..8], p2);
    for (0..8) |i| try std.testing.expectApproxEqAbs(two[i], out[i], 3e-6);
    try attention(io, gpa, &two, attn_q[8..24], attn_k[4..12], attn_v[4..12], p2);
    for (0..8) |i| try std.testing.expectApproxEqAbs(two[8 + i], out[16 + i], 3e-6);
    // Teeth: the clipped rows differ from the unmasked ones.
    try std.testing.expect(@abs(full[0] - out[0]) > 1e-4);
}

test "cached decode attention matches the full causal rows" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    // seq_q < seq_kv, causal: query i is absolute position seq_kv - seq_q + i,
    // so outputs must equal the corresponding rows of the full causal run.
    inline for (.{ 1, 2 }) |seq_q| {
        var out: [seq_q * 8]f32 = undefined;
        try attention(io, gpa, &out, attn_q[(3 - seq_q) * 8 ..], &attn_k, &attn_v, .{
            .seq_q = seq_q,
            .seq_kv = 3,
            .n_heads = 2,
            .n_kv_heads = 1,
            .head_dim = 4,
            .causal = true,
        });
        for (attn_causal_out[(3 - seq_q) * 8 ..], out) |e, a| try std.testing.expectApproxEqAbs(e, a, 3e-6);
    }
}

test "key mask restricts attention" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    // With only key 0 visible, every output row equals v[0] (per kv head).
    var out: [24]f32 = undefined;
    const mask = [_]bool{ true, false, false };
    try attention(io, gpa, &out, &attn_q, &attn_k, &attn_v, .{
        .seq_q = 3,
        .seq_kv = 3,
        .n_heads = 2,
        .n_kv_heads = 1,
        .head_dim = 4,
        .key_mask = &mask,
    });
    for (0..3) |i| {
        for (0..2) |h| {
            for (0..4) |d| {
                try std.testing.expectApproxEqAbs(attn_v[d], out[i * 8 + h * 4 + d], 1e-6);
            }
        }
    }
}

test "tree attention on a chain matches causal attention" {
    const gpa = std.testing.allocator;
    // Prefix = position 0; tree = a 2-node chain at positions 1, 2. Every
    // node's output must equal the corresponding full-causal row.
    const parents = [_]u32{ 0, 0 }; // node 1 is the root's child
    var out: [16]f32 = undefined;
    try attentionTree(
        gpa,
        &out,
        attn_q[8..24], // queries for positions 1, 2
        attn_k[0..4], // prefix K (position 0)
        attn_v[0..4],
        attn_k[4..12], // batch K (positions 1, 2)
        attn_v[4..12],
        &parents,
        .{ .n_heads = 2, .n_kv_heads = 1, .head_dim = 4 },
    );
    for (attn_causal_out[8..24], out) |e, a| try std.testing.expectApproxEqAbs(e, a, 3e-6);
}

test "tree attention: a node never sees its sibling branch" {
    const gpa = std.testing.allocator;
    // Nodes: A (root, position 1), B and C both children of A (position 2).
    // B carries garbage K/V; C's output must still equal the full-causal row
    // for the chain prefix->A->C, proof it attends only its own ancestors.
    const junk = [_]f32{ 100, -100, 100, -100 };
    const q = attn_q[8..16] ++ junk ++ junk ++ attn_q[16..24];
    const k_tree = attn_k[4..8] ++ junk ++ attn_k[8..12];
    const v_tree = attn_v[4..8] ++ junk ++ attn_v[8..12];
    const parents = [_]u32{ 0, 0, 0 };
    var out: [24]f32 = undefined;
    try attentionTree(
        gpa,
        &out,
        q,
        attn_k[0..4],
        attn_v[0..4],
        k_tree,
        v_tree,
        &parents,
        .{ .n_heads = 2, .n_kv_heads = 1, .head_dim = 4 },
    );
    // Node A (row 0) = causal row 1; node C (row 2) = causal row 2.
    for (attn_causal_out[8..16], out[0..8]) |e, a| try std.testing.expectApproxEqAbs(e, a, 3e-6);
    for (attn_causal_out[16..24], out[16..24]) |e, a| try std.testing.expectApproxEqAbs(e, a, 3e-6);
}

test "kv_end bounds each query independently" {
    // Against a brute-force reference rather than against `causal`, because the
    // point of the bound is the case causality cannot express: a block whose
    // queries see PAST their own position, to the end of their block.
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const seq = 7;
    const heads = 2;
    const hd = 4;

    var prng = std.Random.DefaultPrng.init(3);
    const rnd = prng.random();
    const q = try gpa.alloc(f32, seq * heads * hd);
    defer gpa.free(q);
    const k = try gpa.alloc(f32, seq * heads * hd);
    defer gpa.free(k);
    const v = try gpa.alloc(f32, seq * heads * hd);
    defer gpa.free(v);
    for ([_][]f32{ q, k, v }) |buf| for (buf) |*x| {
        x.* = rnd.floatNorm(f32);
    };

    // Rows 2..4 are one block: causal outside it, bidirectional within.
    const ends = [seq]u32{ 1, 2, 5, 5, 5, 6, 7 };
    const got = try gpa.alloc(f32, q.len);
    defer gpa.free(got);
    try attention(io, gpa, got, q, k, v, .{
        .seq_q = seq,
        .seq_kv = seq,
        .n_heads = heads,
        .n_kv_heads = heads,
        .head_dim = hd,
        .causal = true,
        .kv_end = &ends,
    });

    const scale = 1.0 / @sqrt(@as(f32, hd));
    for (0..seq) |i| {
        for (0..heads) |h| {
            var w: [seq]f32 = undefined;
            var mx = -std.math.inf(f32);
            for (0..ends[i]) |j| {
                var dp: f32 = 0;
                for (0..hd) |d| dp += q[(i * heads + h) * hd + d] * k[(j * heads + h) * hd + d];
                w[j] = dp * scale;
                mx = @max(mx, w[j]);
            }
            var den: f32 = 0;
            for (0..ends[i]) |j| {
                w[j] = @exp(w[j] - mx);
                den += w[j];
            }
            for (0..hd) |d| {
                var acc: f32 = 0;
                for (0..ends[i]) |j| acc += w[j] / den * v[(j * heads + h) * hd + d];
                const g = got[(i * heads + h) * hd + d];
                errdefer std.debug.print("query {d} head {d} dim {d}: want {d} got {d}\n", .{ i, h, d, acc, g });
                try std.testing.expectApproxEqAbs(acc, g, 1e-5);
            }
        }
    }
}

test "fully masked rows produce zeros" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var out: [24]f32 = undefined;
    const mask = [_]bool{ false, false, false };
    try attention(io, gpa, &out, &attn_q, &attn_k, &attn_v, .{
        .seq_q = 3,
        .seq_kv = 3,
        .n_heads = 2,
        .n_kv_heads = 1,
        .head_dim = 4,
        .key_mask = &mask,
    });
    for (out) |o| try std.testing.expectEqual(@as(f32, 0), o);
}
