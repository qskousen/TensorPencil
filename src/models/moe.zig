//! Mixture-of-experts on the CPU: `route` picks each token's experts and weights from the
//! router logits, and `forward` runs the selected experts of one `Bank` and sums their
//! outputs by those weights. K2 Horizon and Nemotron-H both run through here; their
//! device forwards route with kernels that must select exactly as `route` does.
//!
//! Selection ranks by the gated score plus the correction bias, but weights by the gated
//! score alone. The normalizing sum is floored at 2^-14 as llama.cpp's is, where
//! DeepSeek-style references add 1e-20; the two agree unless every selected score is ~0.

const std = @import("std");
const ops = @import("tp_ops");

const Gguf = @import("tp_core").gguf.Gguf;
const Weight = ops.matmul.Weight;

pub const Gating = enum { softmax, sigmoid };

pub const Routing = struct {
    gating: Gating,
    /// Divide the selected weights by their sum.
    normalize: bool,
    scale: f32 = 1,
};

/// Gate `logits` (per row of `n_experts`) in place and pick each row's `n_used` best by
/// score plus `bias`, weighted as `r` says.
pub fn route(
    r: Routing,
    logits: []f32,
    bias: []const f32,
    seq: usize,
    n_experts: usize,
    n_used: usize,
    selected: []usize,
    weights: []f32,
) void {
    for (0..seq) |t| {
        const row = logits[t * n_experts ..][0..n_experts];
        switch (r.gating) {
            .sigmoid => ops.act.sigmoid(row),
            .softmax => {
                var mx = -std.math.inf(f32);
                for (row) |v| mx = @max(mx, v);
                var sum: f32 = 0;
                for (row) |*v| {
                    v.* = @exp(v.* - mx);
                    sum += v.*;
                }
                for (row) |*v| v.* /= sum;
            },
        }
        const si = selected[t * n_used ..][0..n_used];
        const sw = weights[t * n_used ..][0..n_used];
        @memset(sw, -std.math.inf(f32));
        for (row, 0..) |p, e| {
            const score = p + bias[e];
            var at: usize = 0;
            while (at < n_used and score <= sw[at]) : (at += 1) {}
            if (at == n_used) continue;
            var j = n_used - 1;
            while (j > at) : (j -= 1) {
                sw[j] = sw[j - 1];
                si[j] = si[j - 1];
            }
            sw[at] = score;
            si[at] = e;
        }
        var sum: f32 = 0;
        for (si, sw) |e, *w| {
            w.* = row[e];
            sum += w.*;
        }
        if (r.normalize) {
            for (sw) |*w| w.* /= @max(sum, 6.103515625e-5);
        }
        if (r.scale != 1) {
            for (sw) |*w| w.* *= r.scale;
        }
    }
}

pub const Act = enum {
    /// silu(gate) * up
    swiglu,
    /// max(up, 0)^2
    relu2,
    /// silu(up)
    silu,
};

/// One weight per expert for each projection the experts have. `gate` is present exactly
/// for `swiglu`; without `down` an expert's output is its activated first projection.
pub const Bank = struct {
    act: Act,
    gate: []const Weight = &.{},
    up: []const Weight,
    down: []const Weight = &.{},

    pub fn count(self: Bank) usize {
        return self.up.len;
    }

    pub fn inner(self: Bank) usize {
        return self.up[0].rows;
    }

    pub fn outWidth(self: Bank) usize {
        return if (self.down.len > 0) self.down[0].rows else self.up[0].rows;
    }

    fn valid(self: Bank) bool {
        if (self.up.len == 0) return false;
        if ((self.act == .swiglu) != (self.gate.len > 0)) return false;
        if (self.gate.len > 0 and self.gate.len != self.up.len) return false;
        return self.down.len == 0 or self.down.len == self.up.len;
    }
};

/// The `count` experts of one [count, rows, cols] GGUF tensor, as views into it.
pub fn loadExperts(a: std.mem.Allocator, g: *const Gguf, name: []const u8, count: usize, rows: usize, cols: usize) ![]Weight {
    const view = g.get(name) orelse return error.MissingTensor;
    const shape = view.info.shape.slice();
    if (shape.len != 3 or shape[0] != count or shape[1] != rows or shape[2] != cols) return error.ShapeMismatch;
    const bytes_per = view.info.dtype.storageBytes(rows * cols);
    if (view.bytes.len != count * bytes_per) return error.ShapeMismatch;
    const out = try a.alloc(Weight, count);
    for (out, 0..) |*w, i| {
        w.* = Weight.init(view.bytes[i * bytes_per ..][0..bytes_per], view.info.dtype, rows, cols);
    }
    return out;
}

/// Routers are tiny and their GEMM runs at every batch width; a quantized one would take
/// the small-m GEMV path, which quantizes the activation, so keep them f32.
pub fn loadRouter(a: std.mem.Allocator, g: *const Gguf, name: []const u8, rows: usize, cols: usize) !Weight {
    const view = g.get(name) orelse return error.MissingTensor;
    const shape = view.info.shape.slice();
    if (shape.len != 2 or shape[0] != rows or shape[1] != cols) return error.ShapeMismatch;
    if (view.info.dtype == .f32) return Weight.init(view.bytes, .f32, rows, cols);
    const f = try view.toF32Alloc(a);
    return Weight.init(std.mem.sliceAsBytes(f), .f32, rows, cols);
}

/// The widest batch a `Scratch` serves: `inner` and `out` the largest of any bank it runs.
pub const Dims = struct { seq: usize, used: usize, experts: usize, hidden: usize, inner: usize, out: usize };

pub const Scratch = struct {
    token_ids: []usize,
    token_weights: []f32,
    expert_in: []f32,
    expert_a: []f32,
    expert_b: []f32,
    expert_out: []f32,
    expert_counts: []usize,
    expert_starts: []usize,
    /// One row per (token, selected expert) slot, packed by expert (`packSlots`).
    slot_row: []usize,
    slot_in: []f32,
    slot_a: []f32,
    slot_b: []f32,
    slot_out: []f32,
    jobs: []ops.matmul.BatchGemv,
    dims: Dims,

    pub fn init(gpa: std.mem.Allocator, d: Dims) !Scratch {
        var s: Scratch = undefined;
        s.dims = d;
        const slots = d.seq * d.used;
        inline for (fields) |f| @field(s, f) = &.{};
        errdefer s.deinit(gpa);
        s.token_ids = try gpa.alloc(usize, d.seq);
        s.token_weights = try gpa.alloc(f32, d.seq);
        s.expert_in = try gpa.alloc(f32, d.seq * d.hidden);
        s.expert_a = try gpa.alloc(f32, d.seq * d.inner);
        s.expert_b = try gpa.alloc(f32, d.seq * d.inner);
        s.expert_out = try gpa.alloc(f32, d.seq * d.out);
        s.expert_counts = try gpa.alloc(usize, d.experts);
        s.expert_starts = try gpa.alloc(usize, d.experts);
        s.slot_row = try gpa.alloc(usize, slots);
        s.slot_in = try gpa.alloc(f32, slots * d.hidden);
        s.slot_a = try gpa.alloc(f32, slots * d.inner);
        s.slot_b = try gpa.alloc(f32, slots * d.inner);
        s.slot_out = try gpa.alloc(f32, slots * d.out);
        s.jobs = try gpa.alloc(ops.matmul.BatchGemv, 2 * d.experts);
        return s;
    }

    const fields = .{ "token_ids", "token_weights", "expert_in", "expert_a", "expert_b", "expert_out", "expert_counts", "expert_starts", "slot_row", "slot_in", "slot_a", "slot_b", "slot_out", "jobs" };

    pub fn deinit(self: *Scratch, gpa: std.mem.Allocator) void {
        inline for (fields) |f| gpa.free(@field(self, f));
        self.* = undefined;
    }
};

/// out[t] = sum over k of weights[t*used + k] * expert selected[t*used + k] (x[t]), the
/// experts taken from `bank`. `out` is `seq` rows of `bank.outWidth()`.
pub fn forward(
    io: std.Io,
    gpa: std.mem.Allocator,
    bank: Bank,
    x: []const f32,
    seq: usize,
    used: usize,
    selected: []const usize,
    weights: []const f32,
    out: []f32,
    s: *Scratch,
) !void {
    std.debug.assert(bank.valid());
    const d = s.dims;
    if (seq > d.seq or used > d.used or bank.count() > d.experts or bank.inner() > d.inner or bank.outWidth() > d.out)
        return error.ScratchTooSmall;
    if (forwardSlots(io, gpa, bank, x, seq, used, selected, weights, out, s)) |_| return else |err| switch (err) {
        error.QuantBackendUnavailable => {},
        else => return err,
    }
    try forwardPerExpert(io, gpa, bank, x, seq, used, selected, weights, out, s);
}

fn activate(act: Act, a: []f32, b: []const f32) void {
    switch (act) {
        .swiglu => ops.act.siluMul(a, b),
        .relu2 => ops.act.relu2(a),
        .silu => ops.act.silu(a),
    }
}

fn forwardPerExpert(io: std.Io, gpa: std.mem.Allocator, bank: Bank, x: []const f32, seq: usize, used: usize, selected: []const usize, weights: []const f32, out: []f32, s: *Scratch) !void {
    const hidden = s.dims.hidden;
    const inner = bank.inner();
    const width = bank.outWidth();
    @memset(out[0 .. seq * width], 0);
    for (0..bank.count()) |e| {
        const n = gatherExpert(hidden, x, seq, selected, weights, used, e, s);
        if (n == 0) continue;
        const xin = s.expert_in[0 .. n * hidden];
        const a = s.expert_a[0 .. n * inner];
        const b = s.expert_b[0 .. n * inner];
        if (bank.act == .swiglu) try expertMatmul(io, gpa, a, xin, n, bank.gate[e]);
        try expertMatmul(io, gpa, if (bank.act == .swiglu) b else a, xin, n, bank.up[e]);
        activate(bank.act, a, b);
        const y = if (bank.down.len > 0) blk: {
            const y = s.expert_out[0 .. n * width];
            try expertMatmul(io, gpa, y, a, n, bank.down[e]);
            break :blk y;
        } else a;
        scatterExpert(out, width, y, n, s.token_ids, s.token_weights);
    }
}

/// The routed blocks with the batch's slots packed by expert: each expert with fewer than
/// `small_m_max` rows is one job of one threaded GEMV pass per linear (`quantGemvBatch`,
/// every weight row read once for its rows), where a loop over experts paid a fork and
/// join per matrix; one with more takes the GEMM. The slots then combine in each token's
/// selection order, so a single row is exactly the decode step. QuantBackendUnavailable
/// (not block-quant, ggml absent, `exact_activations`) comes before `out` is written.
fn forwardSlots(io: std.Io, gpa: std.mem.Allocator, bank: Bank, x: []const f32, seq: usize, used: usize, selected: []const usize, weights: []const f32, out: []f32, s: *Scratch) !void {
    const hidden = s.dims.hidden;
    const inner = bank.inner();
    const width = bank.outWidth();
    const swiglu = bank.act == .swiglu;
    // gate and up share one GEMV pass, so one dtype; down runs its own.
    const dt = bank.up[0].dtype;
    if (!dt.isBlockQuant()) return error.QuantBackendUnavailable;
    for (bank.up) |w| if (w.dtype != dt) return error.QuantBackendUnavailable;
    for (bank.gate) |w| if (w.dtype != dt) return error.QuantBackendUnavailable;
    const dt_down = if (bank.down.len > 0) bank.down[0].dtype else dt;
    if (!dt_down.isBlockQuant()) return error.QuantBackendUnavailable;
    for (bank.down) |w| if (w.dtype != dt_down) return error.QuantBackendUnavailable;

    const pk = packSlots(s, x, hidden, selected[0 .. seq * used], used, bank.count());
    var n: usize = 0;
    for (pk.counts, pk.starts, 0..) |m, r, e| if (m > 0 and m < ops.matmul.small_m_max) {
        const xin = s.slot_in[r * hidden ..][0 .. m * hidden];
        if (swiglu) {
            s.jobs[n] = .{ .y = s.slot_a[r * inner ..][0 .. m * inner], .x = xin, .w = bank.gate[e].bytes, .m = m };
            n += 1;
        }
        s.jobs[n] = .{ .y = (if (swiglu) s.slot_b else s.slot_a)[r * inner ..][0 .. m * inner], .x = xin, .w = bank.up[e].bytes, .m = m };
        n += 1;
    };
    if (n > 0) try ops.matmul.quantGemvBatch(io, dt, s.jobs[0..n], inner, hidden);
    for (pk.counts, pk.starts, 0..) |m, r, e| if (m >= ops.matmul.small_m_max) {
        const xin = s.slot_in[r * hidden ..][0 .. m * hidden];
        if (swiglu) try expertMatmul(io, gpa, s.slot_a[r * inner ..][0 .. m * inner], xin, m, bank.gate[e]);
        try expertMatmul(io, gpa, (if (swiglu) s.slot_b else s.slot_a)[r * inner ..][0 .. m * inner], xin, m, bank.up[e]);
    };
    activate(bank.act, s.slot_a[0 .. pk.rows * inner], s.slot_b[0 .. pk.rows * inner]);
    if (bank.down.len == 0) {
        combineSlots(out, s.slot_a, s.slot_row, seq, used, width, weights);
        return;
    }
    n = 0;
    for (pk.counts, pk.starts, 0..) |m, r, e| if (m > 0 and m < ops.matmul.small_m_max) {
        s.jobs[n] = .{ .y = s.slot_out[r * width ..][0 .. m * width], .x = s.slot_a[r * inner ..][0 .. m * inner], .w = bank.down[e].bytes, .m = m };
        n += 1;
    };
    if (n > 0) try ops.matmul.quantGemvBatch(io, dt_down, s.jobs[0..n], width, inner);
    for (pk.counts, pk.starts, 0..) |m, r, e| if (m >= ops.matmul.small_m_max) {
        try expertMatmul(io, gpa, s.slot_out[r * width ..][0 .. m * width], s.slot_a[r * inner ..][0 .. m * inner], m, bank.down[e]);
    };
    combineSlots(out, s.slot_out, s.slot_row, seq, used, width, weights);
}

const Packed = struct { rows: usize, counts: []const usize, starts: []const usize };

/// Pack the slots by expert, token order within one: `slot_row[slot]` is the slot's row,
/// and row r of `slot_in` the input of the token it routes.
fn packSlots(s: *Scratch, x: []const f32, hidden: usize, selected: []const usize, used: usize, n_experts: usize) Packed {
    const counts = s.expert_counts[0..n_experts];
    const starts = s.expert_starts[0..n_experts];
    @memset(counts, 0);
    for (selected) |e| counts[e] += 1;
    var acc: usize = 0;
    for (counts, starts) |c, *st| {
        st.* = acc;
        acc += c;
    }
    @memset(counts, 0);
    for (selected, 0..) |e, at| {
        const r = starts[e] + counts[e];
        counts[e] += 1;
        s.slot_row[at] = r;
        @memcpy(s.slot_in[r * hidden ..][0..hidden], x[at / used * hidden ..][0..hidden]);
    }
    return .{ .rows = selected.len, .counts = counts, .starts = starts };
}

/// out[t] = sum over k of weights[t * used + k] * rows[slot_row[t * used + k]], in k order.
fn combineSlots(out: []f32, rows: []const f32, slot_row: []const usize, seq: usize, used: usize, width: usize, weights: []const f32) void {
    @memset(out[0 .. seq * width], 0);
    for (0..seq) |t| {
        const dst = out[t * width ..][0..width];
        for (0..used) |k| {
            const scale = weights[t * used + k];
            for (dst, rows[slot_row[t * used + k] * width ..][0..width]) |*d, v| d.* += v * scale;
        }
    }
}

fn gatherExpert(hidden: usize, x: []const f32, seq: usize, selected: []const usize, weights: []const f32, used: usize, expert: usize, s: *Scratch) usize {
    var n: usize = 0;
    for (0..seq) |t| for (0..used) |k| {
        const at = t * used + k;
        if (selected[at] != expert) continue;
        s.token_ids[n] = t;
        s.token_weights[n] = weights[at];
        @memcpy(s.expert_in[n * hidden ..][0..hidden], x[t * hidden ..][0..hidden]);
        n += 1;
    };
    return n;
}

fn scatterExpert(out: []f32, width: usize, values: []const f32, n: usize, ids: []const usize, weights: []const f32) void {
    for (0..n) |i| {
        const dst = out[ids[i] * width ..][0..width];
        const src = values[i * width ..][0..width];
        const scale = weights[i];
        for (dst, src) |*d, v| d.* += v * scale;
    }
}

/// A block-quant GEMM above `small_m_max` rows quantizes its activation; keep every chunk
/// under it so an expert's rows run the same arithmetic however many tokens route there.
pub fn expertMatmul(io: std.Io, gpa: std.mem.Allocator, y: []f32, x: []const f32, rows: usize, w: Weight) !void {
    if (!w.dtype.isBlockQuant() or rows < ops.matmul.small_m_max) {
        return ops.matmul.matmul(io, gpa, y, x, rows, w, null);
    }
    const chunk = ops.matmul.small_m_max - 1;
    var off: usize = 0;
    while (off < rows) : (off += chunk) {
        const n = @min(chunk, rows - off);
        try ops.matmul.matmul(
            io,
            gpa,
            y[off * w.rows ..][0 .. n * w.rows],
            x[off * w.cols ..][0 .. n * w.cols],
            n,
            w,
            null,
        );
    }
}

fn randomWeights(gpa: std.mem.Allocator, r: std.Random, count: usize, rows: usize, cols: usize) ![]Weight {
    const out = try gpa.alloc(Weight, count);
    for (out) |*w| {
        const f = try gpa.alloc(f32, rows * cols);
        for (f) |*v| v.* = r.floatNorm(f32) * 0.3;
        w.* = Weight.init(std.mem.sliceAsBytes(f), .f32, rows, cols);
    }
    return out;
}

fn freeWeights(gpa: std.mem.Allocator, ws: []Weight) void {
    for (ws) |w| gpa.free(@as([]const f32, @alignCast(std.mem.bytesAsSlice(f32, w.bytes))));
    gpa.free(ws);
}

fn quantWeights(gpa: std.mem.Allocator, r: std.Random, dt: @FieldType(Weight, "dtype"), count: usize, rows: usize, cols: usize) ![]Weight {
    const quants = @import("tp_core").quants;
    const out = try gpa.alloc(Weight, count);
    const f = try gpa.alloc(f32, rows * cols);
    defer gpa.free(f);
    const per = dt.storageBytes(rows * cols);
    const bytes = try gpa.alloc(u8, count * per);
    for (out, 0..) |*w, i| {
        for (f) |*v| v.* = r.floatNorm(f32) * 0.05;
        _ = quants.quantizeChunk(dt, f, bytes[i * per ..][0..per], rows, cols, null) catch |err| {
            gpa.free(bytes);
            gpa.free(out);
            return err;
        };
        w.* = Weight.init(bytes[i * per ..][0..per], dt, rows, cols);
    }
    return out;
}

test "the slot path runs what the per-expert path runs, with up and down in different block quants" {
    const gpa = std.testing.allocator;
    const hidden = 256;
    const inner = 512;
    const experts = 6;
    const used = 3;
    const seq = 20; // expert 0 takes 17 rows, past small_m_max, so its GEMM arm runs too
    var prng = std.Random.DefaultPrng.init(11);
    const r = prng.random();
    const up = quantWeights(gpa, r, .q4_k, experts, inner, hidden) catch |err| switch (err) {
        error.QuantBackendUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer {
        gpa.free(up[0].bytes.ptr[0 .. up.len * up[0].bytes.len]);
        gpa.free(up);
    }
    const down = try quantWeights(gpa, r, .q6_k, experts, hidden, inner);
    defer {
        gpa.free(down[0].bytes.ptr[0 .. down.len * down[0].bytes.len]);
        gpa.free(down);
    }
    const x = try gpa.alloc(f32, seq * hidden);
    defer gpa.free(x);
    for (x) |*v| v.* = r.floatNorm(f32);
    var selected: [seq * used]usize = undefined;
    var weights: [seq * used]f32 = undefined;
    for (0..seq) |t| for (0..used) |k| {
        selected[t * used + k] = if (k == 0 and t < 17) 0 else 1 + (t + k) % (experts - 1);
        weights[t * used + k] = 0.2 + 0.1 * @as(f32, @floatFromInt(k));
    };
    var s = try Scratch.init(gpa, .{ .seq = seq, .used = used, .experts = experts, .hidden = hidden, .inner = inner, .out = hidden });
    defer s.deinit(gpa);
    const bank: Bank = .{ .act = .relu2, .up = up, .down = down };
    const slot = try gpa.alloc(f32, seq * hidden);
    defer gpa.free(slot);
    const per = try gpa.alloc(f32, seq * hidden);
    defer gpa.free(per);
    forwardSlots(std.testing.io, gpa, bank, x, seq, used, &selected, &weights, slot, &s) catch |err| switch (err) {
        error.QuantBackendUnavailable => return error.SkipZigTest,
        else => return err,
    };
    try forwardPerExpert(std.testing.io, gpa, bank, x, seq, used, &selected, &weights, per, &s);
    var scale: f32 = 0;
    for (per) |v| scale = @max(scale, @abs(v));
    try std.testing.expect(scale > 0);
    for (slot, per) |a, b| {
        errdefer std.debug.print("slot {d} per-expert {d} (max |y| {d})\n", .{ a, b, scale });
        try std.testing.expectApproxEqAbs(b, a, 1e-5 * scale);
    }
}

test "route picks by biased score and weights by the gated score" {
    var logits = [_]f32{ 0.0, 2.0, -1.0, 1.0 };
    const bias = [_]f32{ 0.0, 0.0, 5.0, 0.0 };
    var sel: [2]usize = undefined;
    var w: [2]f32 = undefined;
    route(.{ .gating = .sigmoid, .normalize = true, .scale = 2.5 }, &logits, &bias, 1, 4, 2, &sel, &w);
    try std.testing.expectEqualSlices(usize, &.{ 2, 1 }, &sel);
    const s2 = 1 / (1 + @exp(@as(f32, 1.0)));
    const s1 = 1 / (1 + @exp(@as(f32, -2.0)));
    try std.testing.expectApproxEqRel(2.5 * s2 / (s1 + s2), w[0], 1e-6);
    try std.testing.expectApproxEqRel(2.5 * s1 / (s1 + s2), w[1], 1e-6);
}

test "every expert form matches its dense formula, and the slot path the per-expert path" {
    const gpa = std.testing.allocator;
    const hidden = 8;
    const inner = 6;
    const experts = 5;
    const used = 2;
    const seq = 3;
    var prng = std.Random.DefaultPrng.init(7);
    const r = prng.random();
    const gate = try randomWeights(gpa, r, experts, inner, hidden);
    defer freeWeights(gpa, gate);
    const up = try randomWeights(gpa, r, experts, inner, hidden);
    defer freeWeights(gpa, up);
    const down = try randomWeights(gpa, r, experts, hidden, inner);
    defer freeWeights(gpa, down);
    var x: [seq * hidden]f32 = undefined;
    for (&x) |*v| v.* = r.floatNorm(f32);
    const selected = [_]usize{ 1, 4, 4, 0, 2, 1 };
    const weights = [_]f32{ 0.7, 0.3, 0.5, 0.5, 1.2, -0.2 };
    var s = try Scratch.init(gpa, .{ .seq = seq, .used = used, .experts = experts, .hidden = hidden, .inner = inner, .out = hidden });
    defer s.deinit(gpa);

    const banks = [_]Bank{
        .{ .act = .swiglu, .gate = gate, .up = up, .down = down },
        .{ .act = .relu2, .up = up, .down = down },
        .{ .act = .silu, .up = up },
    };
    for (banks) |bank| {
        const width = bank.outWidth();
        var got: [seq * hidden]f32 = undefined;
        try forward(std.testing.io, gpa, bank, &x, seq, used, &selected, &weights, got[0 .. seq * width], &s);
        var want: [seq * hidden]f32 = @splat(0);
        for (0..seq) |t| for (0..used) |k| {
            const e = selected[t * used + k];
            const xt = x[t * hidden ..][0..hidden];
            var a: [inner]f32 = undefined;
            for (&a, 0..) |*av, i| {
                const dot = struct {
                    fn f(w: Weight, row: usize, v: []const f32) f32 {
                        const m: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, w.bytes));
                        var acc: f32 = 0;
                        for (m[row * w.cols ..][0..w.cols], v) |p, q| acc += p * q;
                        return acc;
                    }
                }.f;
                const u = dot(bank.up[e], i, xt);
                av.* = switch (bank.act) {
                    .swiglu => blk: {
                        const g = dot(bank.gate[e], i, xt);
                        break :blk g / (1 + @exp(-g)) * u;
                    },
                    .relu2 => @max(u, 0) * @max(u, 0),
                    .silu => u / (1 + @exp(-u)),
                };
            }
            for (0..width) |o| {
                var y: f32 = a[o % inner];
                if (bank.down.len > 0) {
                    const m: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, bank.down[e].bytes));
                    y = 0;
                    for (m[o * inner ..][0..inner], a) |p, q| y += p * q;
                }
                want[t * width + o] += weights[t * used + k] * y;
            }
        };
        for (got[0 .. seq * width], want[0 .. seq * width]) |g, w| {
            errdefer std.debug.print("{s}: got {d} want {d}\n", .{ @tagName(bank.act), g, w });
            try std.testing.expectApproxEqAbs(w, g, 1e-4);
        }
    }
}
