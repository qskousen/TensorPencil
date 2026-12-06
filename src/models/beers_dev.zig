//! Beers' denoising step on the device, written once for every backend over an adapter
//! (`beers_cuda.Dev`, `beers_gpu.Dev`, and the CPU one this file's test drives).
//!
//! Rows stay in the tower's merged block order from the patches to x0: the gate works
//! row by row, and the heads attend in full with a rope table per row, so only the rows'
//! own coordinates matter. The low head's merged rows unmerge into that order with a
//! width-1 pixel shuffle (`unmergeIsShuffle` pins it). The host turns x0 back into a
//! planar latent (`planarFromBlock`).
//!
//! In the language model the time token sits between the prefix and the image. It sees
//! only the prefix and itself, and nothing reads its output, so its K/V at every layer
//! depend on the prefix and t alone: `primeTime` computes them once per t into a
//! session slot, and the step's batch is the image rows, attending the prefix, that
//! slot's row and themselves.
//!
//! In each head the time token is the LAST row, so the image rows a head's final
//! projection reads start at row 0.
//!
//! The adapter holds the step's buffers in `d.b` (`Sizes` gives each one's element
//! count) and the tower's view of them in `d.tb`, and supplies `linear`, `gemms`,
//! `rmsNorm`, `layerNorm`, `add`, `silu`, `gelu`, `geluErf`, `siluMulLinear`, `rope`
//! (rotate-half over the first `2 * table.half` of each head, one table row per row),
//! `attention` (unmasked, any head width, GQA), `causalAttention` (square, GQA, for
//! `prefill`), `copy` (element offsets),
//! `pixelShuffle`, `addRowScaled` and `trace`. The session `s` holds `n_prefix`, `gh`,
//! `gw`, the prefix K/V (`[layer][k, v][n_prefix][kv_dim]`), the device tables
//! `Tables` lists, the time slots `time_kv` (`[slot][layer][k, v][kv_dim]`) and the slot
//! the step reads (`time_slot`).

const std = @import("std");
const beers = @import("beers.zig");
const qwen3 = @import("qwen3.zig");
const h3vit = @import("minimax_h3_vit.zig");
const h3vit_dev = @import("minimax_h3_vit_dev.zig");
const ops = @import("tp_ops");

const Model = beers.Model;
const Config = beers.Config;
const HeadConfig = beers.HeadConfig;
const cell_dim = beers.cell_dim;

/// The rows a step attends with, for a `gh x gw` cell grid.
pub const Grid = struct {
    gh: usize,
    gw: usize,

    pub fn cells(g: Grid) usize {
        return g.gh * g.gw;
    }
    pub fn merged(g: Grid) usize {
        return g.cells() / 4;
    }
};

/// The most model times one `primeTime` takes.
pub const prime_rows = 128;

/// Elements of one time slot: K and V at every layer the model holds.
pub fn timeSlotLen(model: *const Model) usize {
    return model.lm.layers.len * 2 * model.cfg.lm.kvDim();
}

/// Which model time each time slot holds. Once full, a new time takes the slot after the
/// last one claimed.
pub const TimeCache = struct {
    t: []u32,
    n: usize = 0,
    next: usize = 0,

    pub fn init(gpa: std.mem.Allocator, slots: usize) !TimeCache {
        return .{ .t = try gpa.alloc(u32, slots) };
    }

    pub fn deinit(c: *TimeCache, gpa: std.mem.Allocator) void {
        gpa.free(c.t);
        c.* = undefined;
    }

    pub fn find(c: *const TimeCache, t: f32) ?usize {
        return std.mem.findScalar(u32, c.t[0..c.n], @bitCast(t));
    }

    pub fn claim(c: *TimeCache, t: f32) usize {
        const slot = c.next;
        c.t[slot] = @bitCast(t);
        c.n = @max(c.n, slot + 1);
        c.next = (slot + 1) % c.t.len;
        return slot;
    }
};

/// Slots for a schedule of `n` times: room for a second-order sampler's midpoints too.
pub fn timeSlots(n: usize) usize {
    return 2 * n + 4;
}

/// The time token's embedding for each of `ts`, `[ts.len][hidden]`, into `out`.
pub fn timeTokens(model: *const Model, io: std.Io, gpa: std.mem.Allocator, ts: []const f32, out: []f32) !void {
    const hid = model.cfg.lm.hidden;
    for (ts, 0..) |t, i| try model.time_token.forward(io, gpa, t, out[i * hid ..][0..hid]);
}

/// The times of `ts` a cache does not hold, each once, in order.
pub fn missingTimes(gpa: std.mem.Allocator, c: *const TimeCache, ts: []const f32) ![]f32 {
    var out: std.ArrayList(f32) = .empty;
    errdefer out.deinit(gpa);
    for (ts) |t| {
        if (c.find(t) != null or std.mem.findScalar(u32, @ptrCast(out.items), @bitCast(t)) != null) continue;
        try out.append(gpa, t);
    }
    return out.toOwnedSlice(gpa);
}

fn pad(rows: usize) usize {
    return std.mem.alignForward(usize, rows, 128);
}

/// Element counts of the step's buffers. Rows are padded to 128: a quantized linear and
/// the tiled attention both store whole 128-row tiles.
pub const Sizes = struct {
    patches: usize,
    tvec: usize,
    pe: usize,
    x: usize,
    q: usize,
    k: usize,
    kcat: usize,
    g: usize,
    one: usize,
    lo: usize,

    pub fn of(cfg: Config, prefix_cap: usize, g: Grid) Sizes {
        const c = pad(g.cells());
        const r = pad(g.merged());
        const h = pad(g.cells() + 1);
        const vd = cfg.vit.dim;
        const lm = cfg.lm;
        const heads = [_]struct { rows: usize, c: HeadConfig }{ .{ .rows = r, .c = cfg.low }, .{ .rows = h, .c = cfg.high }, .{ .rows = c, .c = cfg.post } };
        var x = @max(c * vd, r * lm.hidden);
        var q = @max(c * vd, r * lm.qDim());
        var k = @max(c * vd, r * lm.kvDim());
        var gg = @max(c * cfg.vit.ffn, r * lm.intermediate);
        for (heads) |hh| {
            x = @max(x, hh.rows * hh.c.dim);
            q = @max(q, hh.rows * hh.c.n_heads * hh.c.headDim());
            k = @max(k, hh.rows * hh.c.n_kv * hh.c.headDim());
            gg = @max(gg, hh.rows * hh.c.mlp());
        }
        // The gate: its hidden in `q`, its row scalars and adapter bottleneck in `k`.
        q = @max(q, c * cfg.high.dim);
        k = @max(k, c * @max(beers.gate_rows, cfg.gate_bottleneck));
        return .{
            .patches = c * cfg.vit.patchDim(),
            .tvec = beers.timeRowsLen(cfg),
            .pe = c * vd,
            .x = x,
            .q = q,
            .k = k,
            .kcat = pad(prefix_cap + 1 + g.merged()) * lm.kvDim(),
            .g = gg,
            .one = lm.qDim(),
            .lo = @max(pad(g.merged()) * @max(lm.hidden, cfg.low.out), c * @max(cfg.high.out, cfg.post.dim)),
        };
    }

    /// What `prefill` reads over `n` prefix rows; the buffers it never touches get one
    /// element.
    pub fn prefill(cfg: Config, n: usize) Sizes {
        const r = pad(n);
        const lm = cfg.lm;
        return .{
            .patches = 1,
            .tvec = 1,
            .pe = 1,
            .x = r * lm.hidden,
            .q = r * lm.qDim(),
            .k = r * lm.kvDim(),
            .kcat = 1,
            .g = r * lm.intermediate,
            .one = 1,
            .lo = 1,
        };
    }
};

/// Every linear `step` runs, for a backend's plan and support scan. The time MLPs run on
/// the host (`Model.timeRows`) and are not here.
pub fn deviceLins(gpa: std.mem.Allocator, model: *const Model) ![]ops.matmul.Weight {
    var out: std.ArrayList(ops.matmul.Weight) = .empty;
    errdefer out.deinit(gpa);
    const v = &model.vit;
    try out.appendSlice(gpa, &.{ v.patch_w, v.merger.fc1, v.merger.fc2 });
    for (v.blocks) |*b| try out.appendSlice(gpa, &.{ b.qkv_planes[0], b.qkv_planes[1], b.qkv_planes[2], b.proj, b.fc1, b.fc2 });
    for (model.lm.layers) |*l| try out.appendSlice(gpa, &.{ l.q, l.k, l.v, l.o, l.gate, l.up, l.down });
    for ([_]*const beers.Head{ &model.low, &model.high, &model.post }) |h| {
        for (h.blocks) |*b| try out.appendSlice(gpa, &.{ b.q, b.k, b.v, b.o, b.gate, b.up, b.down });
        if (h.final) |f| try out.append(gpa, f);
    }
    const gt = &model.gate;
    try out.appendSlice(gpa, &.{ gt.fc1, gt.fc2_rows, gt.ad1, gt.ad2 });
    return out.toOwnedSlice(gpa);
}

// --- host prep ---------------------------------------------------------------

/// A rope table on the host: `[rows][half]` cos, then as many sin.
pub const Table = struct {
    data: []f32,
    half: usize,
};

/// Everything a session uploads that depends on the grid and the prefix length.
pub const Tables = struct {
    /// The tower's position table, `[cells][vit.dim]` in block order.
    vit_pos: []f32,
    vit: Table,
    lm: Table,
    /// The time token's position, on every one of `prime_rows` rows.
    time: Table,
    low: Table,
    high: Table,
    post: Table,

    /// `time_pos` is the generation block's time token position (`prefillChat`).
    pub fn init(gpa: std.mem.Allocator, model: *const Model, time_pos: usize, g: Grid) !Tables {
        const cfg = model.cfg;
        var prep = try h3vit_dev.Prep.init(gpa, &model.vit, g.gh, g.gw);
        errdefer prep.deinit(gpa);
        const lm = try lmTable(gpa, cfg, time_pos, g, false);
        errdefer gpa.free(lm.data);
        const time = try lmTable(gpa, cfg, time_pos, g, true);
        errdefer gpa.free(time.data);
        const low = try headTable(gpa, cfg.low, g, true);
        errdefer gpa.free(low.data);
        const high = try headTable(gpa, cfg.high, g, false);
        errdefer gpa.free(high.data);
        const post = try headTable(gpa, cfg.post, g, false);
        return .{
            .vit_pos = prep.pos,
            .vit = .{ .data = prep.rope, .half = h3vit_dev.Prep.half(cfg.vit) },
            .lm = lm,
            .time = time,
            .low = low,
            .high = high,
            .post = post,
        };
    }

    pub fn deinit(self: *Tables, gpa: std.mem.Allocator) void {
        gpa.free(self.vit_pos);
        inline for (.{ self.vit, self.lm, self.time, self.low, self.high, self.post }) |t| gpa.free(t.data);
        self.* = undefined;
    }
};

/// The language model's M-RoPE rows as `Cond.fromPrefill` lays them out: the image
/// block's, or with `time` the time token's position `time_pos` on `prime_rows` rows.
fn lmTable(gpa: std.mem.Allocator, cfg: Config, time_pos: usize, g: Grid, time: bool) !Table {
    const seq = 1 + g.merged();
    const pos = try gpa.alloc(f32, 3 * seq);
    defer gpa.free(pos);
    try beers.blockPositions(gpa, pos, 0, time_pos, g.gh, g.gw);
    var freqs = try ops.rope.mropeInterleavedFreqs(gpa, pos, seq, qwen3.head_dim, cfg.lm.rope_dims, cfg.lm.rope_theta);
    defer freqs.deinit(gpa);
    const half = qwen3.head_dim / 2;
    const rows = if (time) prime_rows else g.merged();
    const out = try gpa.alloc(f32, 2 * rows * half);
    for (0..rows) |r| {
        const src = if (time) 0 else 1 + r;
        @memcpy(out[r * half ..][0..half], freqs.cos[src * half ..][0..half]);
        @memcpy(out[(rows + r) * half ..][0..half], freqs.sin[src * half ..][0..half]);
    }
    return .{ .data = out, .half = half };
}

/// The language model's rope rows for a text prefix at positions `0..n`, where every
/// M-RoPE axis carries the same position.
pub fn textTable(gpa: std.mem.Allocator, cfg: Config, n: usize) !Table {
    const pos = try gpa.alloc(f32, 3 * n);
    defer gpa.free(pos);
    for (0..3) |a| for (0..n) |t| {
        pos[a * n + t] = @floatFromInt(t);
    };
    var freqs = try ops.rope.mropeInterleavedFreqs(gpa, pos, n, qwen3.head_dim, cfg.lm.rope_dims, cfg.lm.rope_theta);
    defer freqs.deinit(gpa);
    const half = qwen3.head_dim / 2;
    const out = try gpa.alloc(f32, 2 * n * half);
    @memcpy(out[0 .. n * half], freqs.cos);
    @memcpy(out[n * half ..], freqs.sin);
    return .{ .data = out, .half = half };
}

/// A head's rows: the low head's merged tokens in raster order over the merged grid
/// (`merged_grid`), the others' cells in block order, then the unrotated time token
/// when the head has one.
fn headTable(gpa: std.mem.Allocator, c: HeadConfig, g: Grid, merged_grid: bool) !Table {
    const half = 2 * c.ropeFreqs();
    const n = if (merged_grid) g.merged() else g.cells();
    const rows = n + @intFromBool(c.time_token);
    const out = try gpa.alloc(f32, 2 * rows * half);
    errdefer gpa.free(out);
    const py = try gpa.alloc(u32, n);
    defer gpa.free(py);
    const px = try gpa.alloc(u32, n);
    defer gpa.free(px);
    if (merged_grid) {
        const mw = g.gw / 2;
        for (py, px, 0..) |*y, *x, m| {
            y.* = @intCast(m / mw);
            x.* = @intCast(m % mw);
        }
    } else h3vit.patchCoords(py, px, g.gh, g.gw, 2);
    for (0..rows) |r| {
        const cr = out[r * half ..][0..half];
        const sr = out[rows * half + r * half ..][0..half];
        if (r == n) {
            @memset(cr, 1);
            @memset(sr, 0);
        } else beers.headAngles(c, py[r], px[r], cr, sr);
    }
    return .{ .data = out, .half = half };
}

/// The tower's patch matrix from a sampler's planar latent.
pub fn patchesFromPlanar(gpa: std.mem.Allocator, cfg: Config, z: []const f32, g: Grid, out: []f32) !void {
    const cells = try gpa.alloc(f32, g.cells() * cell_dim);
    defer gpa.free(cells);
    beers.cellsFromPlanar(cells, z, g.cells());
    try beers.statePatches(gpa, cfg.vit, cells, g.gh, g.gw, out);
}

/// Block-order cell rows to a sampler's planar `[cell_dim][cells]` latent.
pub fn planarFromBlock(gpa: std.mem.Allocator, out: []f32, x: []const f32, g: Grid) !void {
    const cells = g.cells();
    std.debug.assert(out.len == cells * cell_dim and x.len == out.len);
    const py = try gpa.alloc(u32, cells);
    defer gpa.free(py);
    const px = try gpa.alloc(u32, cells);
    defer gpa.free(px);
    h3vit.patchCoords(py, px, g.gh, g.gw, 2);
    for (0..cells) |r| {
        const c = py[r] * g.gw + px[r];
        for (0..cell_dim) |kk| out[kk * cells + c] = x[r * cell_dim + kk];
    }
}

/// Raster cell rows from block-order ones.
pub fn rasterFromBlock(gpa: std.mem.Allocator, x: []const f32, g: Grid, width: usize) ![]f32 {
    const out = try gpa.alloc(f32, x.len);
    const py = try gpa.alloc(u32, g.cells());
    defer gpa.free(py);
    const px = try gpa.alloc(u32, g.cells());
    defer gpa.free(px);
    h3vit.patchCoords(py, px, g.gh, g.gw, 2);
    for (0..g.cells()) |r| @memcpy(out[(py[r] * g.gw + px[r]) * width ..][0..width], x[r * width ..][0..width]);
    return out;
}

/// Stage outputs a device check compares, copied to the host as a step passes them.
pub const Trace = struct {
    gpa: std.mem.Allocator,
    seen: std.StringHashMapUnmanaged([]f32) = .empty,

    /// A fresh `n`-element slot for stage `what`, replacing any earlier one.
    pub fn slot(self: *Trace, what: []const u8, n: usize) ![]f32 {
        const host = try self.gpa.alloc(f32, n);
        errdefer self.gpa.free(host);
        const gop = try self.seen.getOrPut(self.gpa, what);
        if (gop.found_existing) self.gpa.free(gop.value_ptr.*);
        gop.value_ptr.* = host;
        return host;
    }

    pub fn get(self: *const Trace, what: []const u8) ?[]f32 {
        return self.seen.get(what);
    }

    pub fn deinit(self: *Trace) void {
        var it = self.seen.valueIterator();
        while (it.next()) |v| self.gpa.free(v.*);
        self.seen.deinit(self.gpa);
    }
};

// --- the step ----------------------------------------------------------------

/// One x0 prediction: from the patches (`b.patches`) and time rows (`b.tvec`) the
/// adapter uploaded, to `[cells][cell_dim]` in block order in `b.lo`.
pub fn step(d: anytype, model: *const Model, s: anytype, cancel: ?*std.atomic.Value(bool)) !void {
    const cfg = model.cfg;
    const g: Grid = .{ .gh = s.gh, .gw = s.gw };
    const cells = g.cells();
    const merged = g.merged();
    const hid = cfg.lm.hidden;
    const gd = cfg.high.dim;
    const b = d.b;

    try h3vit_dev.forward(d, &model.vit, cells, b.patches, s.vit_pos, s.tab_vit, .{ .merged = b.lo, .pe = b.pe });
    d.trace("vit_merged", b.lo, merged * hid);
    d.trace("vit_patch", b.pe, cells * cfg.vit.dim);

    try lmForward(d, model, s, g, cancel);

    // The low head over the final-normed image rows, its time token last.
    try d.copy(b.x, 0, b.nrm, 0, merged * hid);
    d.trace("lm_img", b.x, merged * hid);
    try d.copy(b.x, merged * hid, b.tvec, hid, cfg.low.dim);
    try head(d, &model.low, merged, s.tab_low, b.lo);
    d.trace("low", b.lo, merged * cfg.low.out);

    try d.pixelShuffle(b.x, b.lo, merged, 1, gd, cfg.low_patch);
    d.trace("gate_low", b.x, cells * gd);
    try gate(d, &model.gate, cells);
    d.trace("gated", b.nrm, cells * gd);

    try d.copy(b.x, 0, b.nrm, 0, cells * gd);
    try d.copy(b.x, cells * gd, b.tvec, hid + cfg.low.dim, gd);
    try head(d, &model.high, cells, s.tab_high, b.lo);
    d.trace("high", b.lo, cells * cell_dim);

    try d.copy(b.x, 0, b.lo, 0, cells * cell_dim);
    try head(d, &model.post, cells, s.tab_post, b.lo);
    d.trace("x0", b.lo, cells * cell_dim);
}

/// The language model over the image rows, against the prefix and the time slot
/// `s.time_slot`. Leaves the final-normed rows in `b.nrm`.
fn lmForward(d: anytype, model: *const Model, s: anytype, g: Grid, cancel: ?*std.atomic.Value(bool)) !void {
    const lm = model.cfg.lm;
    const b = d.b;
    const hid = lm.hidden;
    const hd = qwen3.head_dim;
    const rows = g.merged();
    const np = s.n_prefix;
    const kvd = lm.kvDim();
    const eps = lm.rms_eps;
    const slot = s.time_slot * timeSlotLen(model);

    try d.copy(b.x, 0, b.lo, 0, rows * hid);
    for (model.lm.layers, 0..) |*l, li| {
        if (cancel) |c| if (c.load(.acquire)) return error.Canceled;
        try lmKv(d, s, lm, li);
        try d.copy(b.kcat, np * kvd, s.time_kv, slot + 2 * li * kvd, kvd);
        try d.copy(b.vcat, np * kvd, s.time_kv, slot + (2 * li + 1) * kvd, kvd);

        try lmQkv(d, l, lm, rows, s.tab_lm);
        try d.copy(b.kcat, (np + 1) * kvd, b.k, 0, rows * kvd);
        try d.copy(b.vcat, (np + 1) * kvd, b.v, 0, rows * kvd);
        try d.attention(b.q, b.kcat, b.vcat, b.attn, rows, np + 1 + rows, lm.n_heads, lm.n_kv_heads, hd);
        try lmRest(d, l, lm, rows);
    }
    try d.rmsNorm(b.x, b.nrm, model.lm.final_norm, rows, hid, eps);
}

/// `beers.prefill` for a text prefix of `n` tokens whose embeddings the adapter put in
/// `b.x`: each layer's K and V into `kv` as `[layer][k, v][n][kv_dim]`. `tab` is
/// `textTable`'s. A prefix holding the time token or an image block is the CPU's.
pub fn prefill(d: anytype, model: *const Model, n: usize, tab: anytype, kv: anytype, cancel: ?*std.atomic.Value(bool)) !void {
    const lm = model.cfg.lm;
    const b = d.b;
    const kvd = lm.kvDim();
    for (model.lm.layers, 0..) |*l, li| {
        if (cancel) |c| if (c.load(.acquire)) return error.Canceled;
        try lmQkv(d, l, lm, n, tab);
        try d.copy(kv, 2 * li * n * kvd, b.k, 0, n * kvd);
        try d.copy(kv, (2 * li + 1) * n * kvd, b.v, 0, n * kvd);
        // Nothing reads the last layer's output.
        if (li + 1 == model.lm.layers.len) break;
        try d.causalAttention(b.q, b.k, b.v, b.attn, n, lm.n_heads, lm.n_kv_heads, qwen3.head_dim);
        try lmRest(d, l, lm, n);
    }
}

/// The time token's K/V at every layer for `n` model times, whose token embeddings the
/// adapter put in `b.x`'s rows, into `s.time_kv` at `slots`. Each row attends the
/// prefix and itself, one row at a time.
pub fn primeTime(d: anytype, model: *const Model, s: anytype, n: usize, slots: []const usize) !void {
    const lm = model.cfg.lm;
    const b = d.b;
    const hd = qwen3.head_dim;
    const np = s.n_prefix;
    const kvd = lm.kvDim();
    const qd = lm.qDim();
    const tl = timeSlotLen(model);
    std.debug.assert(slots.len == n and n <= prime_rows);
    for (model.lm.layers, 0..) |*l, li| {
        try lmKv(d, s, lm, li);
        try lmQkv(d, l, lm, n, s.tab_time);
        const last = li + 1 == model.lm.layers.len;
        for (slots, 0..) |slot, i| {
            try d.copy(s.time_kv, slot * tl + 2 * li * kvd, b.k, i * kvd, kvd);
            try d.copy(s.time_kv, slot * tl + (2 * li + 1) * kvd, b.v, i * kvd, kvd);
            if (last) continue;
            try d.copy(b.kcat, np * kvd, b.k, i * kvd, kvd);
            try d.copy(b.vcat, np * kvd, b.v, i * kvd, kvd);
            try d.copy(b.q1, 0, b.q, i * qd, qd);
            try d.attention(b.q1, b.kcat, b.vcat, b.a1, 1, np + 1, lm.n_heads, lm.n_kv_heads, hd);
            try d.copy(b.attn, i * qd, b.a1, 0, qd);
        }
        // The last layer's K/V is all a later step reads of it.
        if (!last) try lmRest(d, l, lm, n);
    }
}

/// Layer `li`'s prefix K/V into the front of `kcat` and `vcat`.
fn lmKv(d: anytype, s: anytype, lm: qwen3.Config, li: usize) !void {
    const b = d.b;
    const np = s.n_prefix;
    const kvd = lm.kvDim();
    try d.copy(b.kcat, 0, s.prefix_kv, (2 * li) * np * kvd, np * kvd);
    try d.copy(b.vcat, 0, s.prefix_kv, (2 * li + 1) * np * kvd, np * kvd);
}

/// A layer's normed, roped q and k and its v for `rows` rows of `b.x`.
fn lmQkv(d: anytype, l: anytype, lm: qwen3.Config, rows: usize, tab: anytype) !void {
    const b = d.b;
    const hd = qwen3.head_dim;
    try d.rmsNorm(b.x, b.nrm, l.input_norm, rows, lm.hidden, lm.rms_eps);
    try d.gemms(b.nrm, rows, &.{ l.q, l.k, l.v }, &.{ null, null, null }, &.{ b.q, b.k, b.v });
    try d.rmsNorm(b.q, b.q, l.q_norm, rows * lm.n_heads, hd, lm.rms_eps);
    try d.rmsNorm(b.k, b.k, l.k_norm, rows * lm.n_kv_heads, hd, lm.rms_eps);
    try d.rope(b.q, rows, lm.n_heads, hd, tab);
    try d.rope(b.k, rows, lm.n_kv_heads, hd, tab);
}

/// A layer from its attention output in `b.attn`: the projection, the residual and the
/// MLP.
fn lmRest(d: anytype, l: anytype, lm: qwen3.Config, rows: usize) !void {
    const b = d.b;
    const hid = lm.hidden;
    try d.linear(b.dlt, b.attn, rows, l.o, null);
    try d.add(b.x, b.dlt, rows * hid);
    try d.rmsNorm(b.x, b.nrm, l.post_norm, rows, hid, lm.rms_eps);
    try d.gemms(b.nrm, rows, &.{ l.gate, l.up }, &.{ null, null }, &.{ b.g, b.u });
    try d.siluMulLinear(b.dlt, b.g, b.u, rows, l.down);
    try d.add(b.x, b.dlt, rows * hid);
}

/// A head stack over `b.x`: `n` image rows, then the time token if the head has one.
/// Writes the projected image rows (or, with no projection, the stream's) to `out`.
fn head(d: anytype, h: *const beers.Head, n: usize, tab: anytype, out: anytype) !void {
    const c = h.cfg;
    const b = d.b;
    const dim = c.dim;
    const hd = c.headDim();
    const rows = n + @intFromBool(c.time_token);
    const eps = beers.rms_eps;
    for (h.blocks) |*blk| {
        try d.rmsNorm(b.x, b.nrm, blk.in_norm, rows, dim, eps);
        try d.gemms(b.nrm, rows, &.{ blk.q, blk.k, blk.v }, &.{ null, null, null }, &.{ b.q, b.k, b.v });
        try d.rmsNorm(b.q, b.q, blk.q_norm, rows * c.n_heads, hd, eps);
        try d.rmsNorm(b.k, b.k, blk.k_norm, rows * c.n_kv, hd, eps);
        try d.rope(b.q, rows, c.n_heads, hd, tab);
        try d.rope(b.k, rows, c.n_kv, hd, tab);
        try d.attention(b.q, b.k, b.v, b.attn, rows, rows, c.n_heads, c.n_kv, hd);
        try d.linear(b.dlt, b.attn, rows, blk.o, null);
        try d.add(b.x, b.dlt, rows * dim);
        try d.rmsNorm(b.x, b.nrm, blk.post_norm, rows, dim, eps);
        try d.gemms(b.nrm, rows, &.{ blk.gate, blk.up }, &.{ null, null }, &.{ b.g, b.u });
        try d.siluMulLinear(b.dlt, b.g, b.u, rows, blk.down);
        try d.add(b.x, b.dlt, rows * dim);
    }
    if (h.final) |f| {
        try d.rmsNorm(b.x, b.nrm, h.final_norm, n, dim, eps);
        try d.linear(out, b.nrm, n, f, h.final_b);
    } else {
        try d.copy(out, 0, b.x, 0, n * dim);
    }
}

/// `HiGate` over `rows` cells: the unmerged low rows in `b.x`, the patch embedding in
/// `b.pe`; `LN(low + gate(low) * LN(adapter(LN(patch))))` into `b.nrm`.
fn gate(d: anytype, gt: *const beers.Gate, rows: usize) !void {
    const b = d.b;
    const dim = gt.fc1.cols;
    const bn = gt.ad1.rows;
    const eps = beers.ln_eps;
    try d.linear(b.nrm, b.x, rows, gt.fc1, gt.fc1_b);
    try d.silu(b.nrm, rows * dim);
    try d.linear(b.k, b.nrm, rows, gt.fc2_rows, gt.fc2_rows_b);
    try d.layerNorm(b.pe, b.dlt, gt.patch_norm_w, gt.patch_norm_b, rows, dim, eps);
    try d.linear(b.v, b.dlt, rows, gt.ad1, gt.ad1_b);
    try d.silu(b.v, rows * bn);
    try d.linear(b.q, b.v, rows, gt.ad2, gt.ad2_b);
    try d.layerNorm(b.q, b.attn, gt.hi_norm_w, gt.hi_norm_b, rows, dim, eps);
    try d.addRowScaled(b.x, b.attn, b.k, rows, dim, beers.gate_rows);
    try d.layerNorm(b.x, b.nrm, gt.out_norm_w, gt.out_norm_b, rows, dim, eps);
}

// --- tests -------------------------------------------------------------------

/// The adapter over host slices, on the CPU ops: what makes `step` testable without a
/// device, and the reference a backend's adapter answers to op by op.
const HostDev = struct {
    io: std.Io,
    gpa: std.mem.Allocator,
    b: Bufs,
    tb: TowerBufs,
    /// Every traced stage, owned.
    seen: std.StringHashMapUnmanaged([]f32) = .empty,

    const Buf = []f32;
    const Bufs = struct { patches: Buf, tvec: Buf, pe: Buf, x: Buf, nrm: Buf, dlt: Buf, q: Buf, k: Buf, v: Buf, kcat: Buf, vcat: Buf, attn: Buf, g: Buf, u: Buf, q1: Buf, a1: Buf, lo: Buf };
    const TowerBufs = struct { x: Buf, nrm: Buf, q: Buf, k: Buf, v: Buf, attn: Buf, big: Buf, t: Buf };

    fn init(io: std.Io, gpa: std.mem.Allocator, sz: Sizes) !HostDev {
        var b: Bufs = undefined;
        const counts = .{ sz.patches, sz.tvec, sz.pe, sz.x, sz.x, sz.x, sz.q, sz.k, sz.k, sz.kcat, sz.kcat, sz.q, sz.g, sz.g, sz.one, sz.one, sz.lo };
        inline for (@typeInfo(Bufs).@"struct".field_names, 0..) |name, i| {
            @field(b, name) = try gpa.alloc(f32, counts[i]);
            @memset(@field(b, name), std.math.nan(f32));
        }
        return .{ .io = io, .gpa = gpa, .b = b, .tb = .{ .x = b.x, .nrm = b.nrm, .q = b.q, .k = b.k, .v = b.v, .attn = b.attn, .big = b.g, .t = b.dlt } };
    }

    fn deinit(d: *HostDev) void {
        inline for (@typeInfo(Bufs).@"struct".field_names) |name| d.gpa.free(@field(d.b, name));
        var it = d.seen.valueIterator();
        while (it.next()) |v| d.gpa.free(v.*);
        d.seen.deinit(d.gpa);
    }

    pub fn linear(d: *HostDev, y: Buf, x: Buf, rows: usize, w: ops.matmul.Weight, bias: ?[]const f32) !void {
        try ops.matmul.matmul(d.io, d.gpa, y[0 .. rows * w.rows], x[0 .. rows * w.cols], rows, w, bias);
    }
    pub fn gemms(d: *HostDev, x: Buf, rows: usize, ws: []const ops.matmul.Weight, biases: []const ?[]const f32, ys: []const Buf) !void {
        for (ws, biases, ys) |w, bias, y| try d.linear(y, x, rows, w, bias);
    }
    pub fn rmsNorm(_: *HostDev, x: Buf, y: Buf, w: []const f32, rows: usize, dim: usize, eps: f32) !void {
        std.debug.assert(w.len == dim);
        ops.norm.rmsNorm(y[0 .. rows * dim], x[0 .. rows * dim], w, eps);
    }
    pub fn layerNorm(_: *HostDev, x: Buf, y: Buf, w: []const f32, bias: []const f32, rows: usize, dim: usize, eps: f32) !void {
        std.debug.assert(w.len == dim);
        ops.norm.layerNorm(y[0 .. rows * dim], x[0 .. rows * dim], w, bias, eps);
    }
    pub fn add(_: *HostDev, x: Buf, y: Buf, n: usize) !void {
        for (x[0..n], y[0..n]) |*a, b| a.* += b;
    }
    pub fn silu(_: *HostDev, x: Buf, n: usize) !void {
        ops.act.silu(x[0..n]);
    }
    pub fn gelu(_: *HostDev, x: Buf, n: usize) !void {
        ops.act.geluTanh(x[0..n]);
    }
    pub fn geluErf(_: *HostDev, x: Buf, n: usize) !void {
        ops.act.geluErf(x[0..n]);
    }
    pub fn siluMulLinear(d: *HostDev, y: Buf, g: Buf, u: Buf, rows: usize, w: ops.matmul.Weight) !void {
        ops.act.siluMul(g[0 .. rows * w.cols], u[0 .. rows * w.cols]);
        try d.linear(y, g, rows, w, null);
    }
    pub fn rope(_: *HostDev, x: Buf, rows: usize, heads: usize, hd: usize, tab: Table) !void {
        const half = tab.half;
        const n_tab = tab.data.len / (2 * half);
        std.debug.assert(rows <= n_tab and 2 * half <= hd);
        for (0..rows) |r| {
            const cr = tab.data[r * half ..][0..half];
            const sr = tab.data[(n_tab + r) * half ..][0..half];
            for (0..heads) |h| {
                const v = x[(r * heads + h) * hd ..][0..hd];
                for (0..half) |i| {
                    const x1 = v[i];
                    const x2 = v[i + half];
                    v[i] = x1 * cr[i] - x2 * sr[i];
                    v[i + half] = x2 * cr[i] + x1 * sr[i];
                }
            }
        }
    }
    pub fn attention(d: *HostDev, q: Buf, k: Buf, v: Buf, out: Buf, q_rows: usize, kv_rows: usize, heads: usize, kv_heads: usize, hd: usize) !void {
        try ops.attention.attention(d.io, d.gpa, out[0 .. q_rows * heads * hd], q[0 .. q_rows * heads * hd], k[0 .. kv_rows * kv_heads * hd], v[0 .. kv_rows * kv_heads * hd], .{
            .seq_q = q_rows,
            .seq_kv = kv_rows,
            .n_heads = heads,
            .n_kv_heads = kv_heads,
            .head_dim = hd,
            .causal = false,
        });
    }
    pub fn causalAttention(d: *HostDev, q: Buf, k: Buf, v: Buf, out: Buf, rows: usize, heads: usize, kv_heads: usize, hd: usize) !void {
        try ops.attention.attention(d.io, d.gpa, out[0 .. rows * heads * hd], q[0 .. rows * heads * hd], k[0 .. rows * kv_heads * hd], v[0 .. rows * kv_heads * hd], .{
            .seq_q = rows,
            .seq_kv = rows,
            .n_heads = heads,
            .n_kv_heads = kv_heads,
            .head_dim = hd,
            .causal = true,
        });
    }
    pub fn copy(_: *HostDev, dst: Buf, dst_off: usize, src: Buf, src_off: usize, n: usize) !void {
        @memcpy(dst[dst_off..][0..n], src[src_off..][0..n]);
    }
    /// `nn.PixelShuffle(r)` on a channel-last plane, the `pixel_shuffle` kernel's index map.
    pub fn pixelShuffle(_: *HostDev, dst: Buf, src: Buf, h: usize, w: usize, co: usize, r: usize) !void {
        const ow = w * r;
        for (0..h * w * co * r * r) |i| {
            const ch = i % co;
            const px = (i / co) % ow;
            const py = i / (co * ow);
            dst[i] = src[((py / r) * w + px / r) * (co * r * r) + ch * r * r + (py % r) * r + px % r];
        }
    }
    pub fn addRowScaled(_: *HostDev, x: Buf, y: Buf, s: Buf, rows: usize, width: usize, stride: usize) !void {
        for (0..rows * width) |i| x[i] += s[(i / width) * stride] * y[i];
    }
    pub fn trace(d: *HostDev, what: []const u8, buf: Buf, n: usize) void {
        const copy_ = d.gpa.dupe(f32, buf[0..n]) catch @panic("oom");
        const gop = d.seen.getOrPut(d.gpa, what) catch @panic("oom");
        if (gop.found_existing) d.gpa.free(gop.value_ptr.*);
        gop.value_ptr.* = copy_;
    }
};

const HostSession = struct {
    n_prefix: usize,
    gh: usize,
    gw: usize,
    prefix_kv: []f32,
    vit_pos: []f32,
    tab_vit: Table,
    tab_lm: Table,
    tab_time: Table,
    tab_low: Table,
    tab_high: Table,
    tab_post: Table,
    time_kv: []f32,
    time_slot: usize,
};


test "the step on host slices is the CPU forward, stage by stage" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const T = beers.testing;
    var fx = try @import("tp_core").safetensors.SafeTensors.initFromSlice(gpa, T.fixture);
    defer fx.deinit();
    const tm = try T.Tiny.init(gpa, &fx);
    defer tm.deinit(gpa);
    const model = &tm.model;
    const cfg = model.cfg;
    const g: Grid = .{ .gh = 4, .gw = 6 };

    const ids = try T.u32s(gpa, &fx, "cond.ids");
    defer gpa.free(ids);
    const prefix = ids[0 .. std.mem.findScalar(u32, ids, cfg.ids.boi).? + 1];
    const kv = try beers.prefill(model, io, gpa, prefix);
    defer gpa.free(kv);
    const x = try T.f32s(gpa, &fx, "in.latents");
    defer gpa.free(x);
    const t = (try T.f32s(gpa, &fx, "in.t"));
    defer gpa.free(t);

    // The CPU forward, traced.
    var cond = try beers.Cond.fromPrefill(model, gpa, kv, prefix.len, prefix.len, g.gh, g.gw);
    defer cond.deinit(gpa);
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const cells = g.cells();
    const tr: beers.Trace = .{
        .vit_merged = try a.alloc(f32, g.merged() * cfg.lm.hidden),
        .vit_patch = try a.alloc(f32, cells * cfg.vit.dim),
        .lm_img = try a.alloc(f32, g.merged() * cfg.lm.hidden),
        .low = try a.alloc(f32, g.merged() * cfg.low.out),
        .gate_low = try a.alloc(f32, cells * cfg.high.dim),
        .gated = try a.alloc(f32, cells * cfg.high.dim),
        .high = try a.alloc(f32, cells * cell_dim),
    };
    const want = try a.alloc(f32, cells * cell_dim);
    try model.predictX0(io, gpa, &cond, x, t[0], want, &tr);

    // The step.
    var tabs = try Tables.init(gpa, model, prefix.len, g);
    defer tabs.deinit(gpa);
    var d = try HostDev.init(io, gpa, Sizes.of(cfg, prefix.len, g));
    defer d.deinit();
    try beers.statePatches(gpa, cfg.vit, x, g.gh, g.gw, d.b.patches[0 .. cells * cfg.vit.patchDim()]);
    try model.timeRows(io, gpa, t[0], d.b.tvec);
    // Two slots ahead of the one the step reads, primed in one batch with another time.
    const time_kv = try a.alloc(f32, 3 * timeSlotLen(model));
    @memset(time_kv, std.math.nan(f32));
    var s: HostSession = .{
        .n_prefix = prefix.len,
        .gh = g.gh,
        .gw = g.gw,
        .prefix_kv = kv,
        .vit_pos = tabs.vit_pos,
        .tab_vit = tabs.vit,
        .tab_lm = tabs.lm,
        .tab_time = tabs.time,
        .tab_low = tabs.low,
        .tab_high = tabs.high,
        .tab_post = tabs.post,
        .time_kv = time_kv,
        .time_slot = 2,
    };
    const ts = [_]f32{ 0.25 * t[0], t[0] };
    try timeTokens(model, io, gpa, &ts, d.b.x);
    try primeTime(&d, model, &s, ts.len, &.{ 0, 2 });
    try step(&d, model, &s, null);

    const same_order = .{ .{ "vit_merged", tr.vit_merged.? }, .{ "vit_patch", tr.vit_patch.? }, .{ "lm_img", tr.lm_img.? }, .{ "low", tr.low.? } };
    inline for (same_order) |st| {
        const e = T.rel(st[1], d.seen.get(st[0]).?);
        errdefer std.debug.print("{s}: rel L2 {e}\n", .{ st[0], e });
        try std.testing.expect(e < 1e-5);
    }
    const blocked = .{ .{ "gate_low", tr.gate_low.?, cfg.high.dim }, .{ "gated", tr.gated.?, cfg.high.dim }, .{ "high", tr.high.?, cell_dim }, .{ "x0", want, cell_dim } };
    inline for (blocked) |st| {
        const got = try rasterFromBlock(gpa, d.seen.get(st[0]).?, g, st[2]);
        defer gpa.free(got);
        const e = T.rel(st[1], got);
        errdefer std.debug.print("{s}: rel L2 {e}\n", .{ st[0], e });
        try std.testing.expect(e < 1e-5);
    }

    // And the planar round trip the pipeline takes.
    const planar = try a.alloc(f32, cells * cell_dim);
    try planarFromBlock(gpa, planar, d.b.lo[0 .. cells * cell_dim], g);
    const want_planar = try a.alloc(f32, cells * cell_dim);
    beers.planarFromCells(want_planar, want, cells);
    try std.testing.expect(T.rel(want_planar, planar) < 1e-5);
}

test "the prefill on host slices is the CPU prefill" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const T = beers.testing;
    var fx = try @import("tp_core").safetensors.SafeTensors.initFromSlice(gpa, T.fixture);
    defer fx.deinit();
    const tm = try T.Tiny.init(gpa, &fx);
    defer tm.deinit(gpa);
    const model = &tm.model;
    const cfg = model.cfg;

    const ids = try T.u32s(gpa, &fx, "cond.ids");
    defer gpa.free(ids);
    const prefix = ids[0 .. std.mem.findScalar(u32, ids, cfg.ids.boi).? + 1];
    const n = prefix.len;
    const want = try beers.prefill(model, io, gpa, prefix);
    defer gpa.free(want);

    var d = try HostDev.init(io, gpa, Sizes.prefill(cfg, n));
    defer d.deinit();
    try qwen3.embedTokens(model.lm.embed, prefix, d.b.x[0 .. n * cfg.lm.hidden]);
    const tab = try textTable(gpa, cfg, n);
    defer gpa.free(tab.data);
    const got = try gpa.alloc(f32, want.len);
    defer gpa.free(got);
    try prefill(&d, model, n, tab, got, null);
    const e = T.rel(want, got);
    errdefer std.debug.print("prefill K/V rel L2 {e}\n", .{e});
    try std.testing.expect(e < 1e-5);
}

test "the low head's unmerge is a width-1 pixel shuffle into block order" {
    var d: HostDev = undefined;
    const merged = 3;
    const ch = 2;
    var src: [merged * ch * 4]f32 = undefined;
    for (&src, 0..) |*v, i| v.* = @floatFromInt(i);
    var dst: [src.len]f32 = undefined;
    try d.pixelShuffle(&dst, &src, merged, 1, ch, 2);
    // Row `4m + 2ph + pw` channel `c` is the low row `m`'s element `c * 4 + ph * 2 + pw`.
    for (0..merged) |m| for (0..2) |ph| for (0..2) |pw| for (0..ch) |c| {
        try std.testing.expectEqual(src[m * ch * 4 + c * 4 + ph * 2 + pw], dst[(4 * m + 2 * ph + pw) * ch + c]);
    };
}
