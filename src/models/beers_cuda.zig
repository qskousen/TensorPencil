//! Beers' denoising step on CUDA: `beers_dev.step` over this backend's ops. The prefix
//! is prefilled here too (`prefill`), its K/V passing through the host as the
//! conditioning, and uploaded once per session; each model time's time-token K/V is
//! primed once (`prime`).

const std = @import("std");
const beers = @import("beers.zig");
const dev = @import("beers_dev.zig");
const qwen3 = @import("qwen3.zig");
const lin_cuda = @import("lin_cuda.zig");
const cuda = @import("tp_gpu").cuda;
const ops = @import("tp_ops");

const Model = beers.Model;
const Backend = cuda.Backend;
const Buf = cuda.backend.DeviceBuffer;
const Weight = ops.matmul.Weight;

/// Every attention through the f32 naive kernel, so a device check can hold the rest
/// of the step to the exact forward.
pub var force_attn_f32: bool = false;

pub fn linPlan(gpa: std.mem.Allocator, model: *const Model) !lin_cuda.Plan {
    const lins = try dev.deviceLins(gpa, model);
    defer gpa.free(lins);
    var p = try lin_cuda.plan(lins, .{ .blockq = lin_cuda.blockq_gemm }, "beers cuda");
    // A Qwen LM's hidden outliers overflow f16 where a GEMM stages its input at 16 bits.
    p.act16 = .bf16;
    return p;
}

/// Whether the CUDA arms can run every linear; a refusal is logged by name.
pub fn supported(gpa: std.mem.Allocator, model: *const Model) bool {
    _ = linPlan(gpa, model) catch return false;
    return true;
}

/// A rope table on the device: `[rows][half]` cos, then as many sin.
pub const Table = struct {
    buf: Buf = .{},
    half: usize = 0,
    rows: usize = 0,
};

/// One conditioning at one grid: the prefix K/V and every table a step reads.
pub const Session = struct {
    n_prefix: usize,
    gh: usize,
    gw: usize,
    plan: lin_cuda.Plan,
    /// `[layer][k, v][n_prefix][kv_dim]`.
    prefix_kv: Buf = .{},
    vit_pos: Buf = .{},
    tab_vit: Table = .{},
    tab_lm: Table = .{},
    tab_time: Table = .{},
    tab_low: Table = .{},
    tab_high: Table = .{},
    tab_post: Table = .{},
    /// 0, 1, 2, ...: the rope kernel's position per row, each table indexed by row.
    iota: Buf = .{},
    /// `[slot][layer][k, v][kv_dim]`, which time each holds in `times`.
    time_kv: Buf = .{},
    times: dev.TimeCache,
    /// The slot the next step reads.
    time_slot: usize = 0,

    /// `prefix_kv` is `beers.prefillChat`'s output for an `n_prefix`-token prefix whose
    /// next position is `time_pos`. `slots`
    /// model times stay primed at once (`beers_dev.timeSlots`).
    pub fn init(gpa: std.mem.Allocator, be: *Backend, model: *const Model, prefix_kv: []const f32, n_prefix: usize, time_pos: usize, gh: usize, gw: usize, slots: usize) !Session {
        if (gh % 2 != 0 or gw % 2 != 0) return error.UnsupportedShape;
        const g: dev.Grid = .{ .gh = gh, .gw = gw };
        var times = try dev.TimeCache.init(gpa, slots);
        errdefer times.deinit(gpa);
        var self: Session = .{ .n_prefix = n_prefix, .gh = gh, .gw = gw, .plan = try linPlan(gpa, model), .times = times };
        errdefer self.deinit(gpa, be);

        const lins = try dev.deviceLins(gpa, model);
        defer gpa.free(lins);
        try lin_cuda.presize(be, self.plan, lins);

        self.prefix_kv = try upload(be, prefix_kv);
        var tabs = try dev.Tables.init(gpa, model, time_pos, g);
        defer tabs.deinit(gpa);
        self.vit_pos = try upload(be, tabs.vit_pos);
        inline for (.{ .{ "tab_vit", tabs.vit }, .{ "tab_lm", tabs.lm }, .{ "tab_time", tabs.time }, .{ "tab_low", tabs.low }, .{ "tab_high", tabs.high }, .{ "tab_post", tabs.post } }) |t| {
            @field(self, t[0]) = .{ .buf = try upload(be, t[1].data), .half = t[1].half, .rows = t[1].data.len / (2 * t[1].half) };
        }

        const iota = try gpa.alloc(u32, @max(g.cells() + 1, dev.prime_rows));
        defer gpa.free(iota);
        for (iota, 0..) |*p, i| p.* = @intCast(i);
        self.iota = try be.tensorCreate(iota.len * 4);
        try be.tensorUpload(self.iota, std.mem.sliceAsBytes(iota));
        self.time_kv = try be.tensorCreate(slots * dev.timeSlotLen(model) * 4);
        return self;
    }

    pub fn deinit(self: *Session, gpa: std.mem.Allocator, be: *Backend) void {
        inline for (.{ "prefix_kv", "vit_pos", "iota", "time_kv" }) |name| be.tensorDestroy(&@field(self, name));
        inline for (.{ "tab_vit", "tab_lm", "tab_time", "tab_low", "tab_high", "tab_post" }) |name| be.tensorDestroy(&@field(self, name).buf);
        self.times.deinit(gpa);
        self.* = undefined;
    }
};

fn upload(be: *Backend, data: []const f32) !Buf {
    var b = try be.tensorCreate(@max(data.len, 1) * 4);
    errdefer be.tensorDestroy(&b);
    try be.tensorUpload(b.slice(0, data.len * 4), std.mem.sliceAsBytes(data));
    return b;
}

const Bufs = struct { patches: Buf, tvec: Buf, pe: Buf, x: Buf, nrm: Buf, dlt: Buf, q: Buf, k: Buf, v: Buf, kcat: Buf, vcat: Buf, attn: Buf, g: Buf, u: Buf, q1: Buf, a1: Buf, lo: Buf };
const TowerBufs = struct { x: Buf, nrm: Buf, q: Buf, k: Buf, v: Buf, attn: Buf, big: Buf, t: Buf };

/// The step's activations, f32, for one grid and a prefix up to `prefix_cap` tokens.
pub const Workspace = struct {
    b: Bufs,
    prefix_cap: usize,
    grid: dev.Grid,

    pub fn init(be: *Backend, model: *const Model, prefix_cap: usize, g: dev.Grid) !Workspace {
        return initSizes(be, dev.Sizes.of(model.cfg, prefix_cap, g), prefix_cap, g);
    }

    fn initSizes(be: *Backend, sz: dev.Sizes, prefix_cap: usize, g: dev.Grid) !Workspace {
        const counts = .{ sz.patches, sz.tvec, sz.pe, sz.x, sz.x, sz.x, sz.q, sz.k, sz.k, sz.kcat, sz.kcat, sz.q, sz.g, sz.g, sz.one, sz.one, sz.lo };
        var b: Bufs = undefined;
        inline for (@typeInfo(Bufs).@"struct".field_names) |name| @field(b, name) = .{};
        errdefer {
            inline for (@typeInfo(Bufs).@"struct".field_names) |name| be.tensorDestroy(&@field(b, name));
        }
        // Zeroed once: the padded rows a tile reads past the live ones stay finite.
        inline for (@typeInfo(Bufs).@"struct".field_names, 0..) |name, i| {
            @field(b, name) = try be.tensorCreate(counts[i] * 4);
            try be.tensorZero(@field(b, name), counts[i] * 4);
        }
        return .{ .b = b, .prefix_cap = prefix_cap, .grid = g };
    }

    pub fn deinit(self: *Workspace, be: *Backend) void {
        inline for (@typeInfo(Bufs).@"struct".field_names) |name| be.tensorDestroy(&@field(self.b, name));
        self.* = undefined;
    }
};

pub const Trace = dev.Trace;

/// Prime the time-token K/V of every model time in `ts` the session does not hold yet.
pub fn prime(model: *const Model, be: *Backend, sess: *Session, ws: *Workspace, io: std.Io, gpa: std.mem.Allocator, ts: []const f32) !void {
    const todo = try dev.missingTimes(gpa, &sess.times, ts);
    defer gpa.free(todo);
    const hid = model.cfg.lm.hidden;
    const host = try gpa.alloc(f32, @min(todo.len, dev.prime_rows) * hid);
    defer gpa.free(host);
    var slots: [dev.prime_rows]usize = undefined;
    var d = Dev.of(be, sess, ws, null);
    var at: usize = 0;
    while (at < todo.len) {
        const chunk = todo[at..][0..@min(todo.len - at, dev.prime_rows)];
        try dev.timeTokens(model, io, gpa, chunk, host);
        try be.tensorUpload(ws.b.x.slice(0, chunk.len * hid * 4), std.mem.sliceAsBytes(host[0 .. chunk.len * hid]));
        for (chunk, slots[0..chunk.len]) |t, *slot| slot.* = sess.times.claim(t);
        try be.beginBatch();
        errdefer if (be.batching()) be.abortBatch();
        try dev.primeTime(&d, model, sess, chunk.len, slots[0..chunk.len]);
        try be.endBatch();
        at += chunk.len;
    }
}

/// `beers.prefill` on this device, the K/V back on the host in its layout.
pub fn prefill(model: *const Model, be: *Backend, gpa: std.mem.Allocator, ids: []const u32, cancel: ?*std.atomic.Value(bool)) ![]f32 {
    const cfg = model.cfg;
    const n = ids.len;
    const hid = cfg.lm.hidden;
    const plan = try linPlan(gpa, model);
    const lins = try dev.deviceLins(gpa, model);
    defer gpa.free(lins);
    try lin_cuda.presize(be, plan, lins);

    var ws = try Workspace.initSizes(be, dev.Sizes.prefill(cfg, n), 0, .{ .gh = 0, .gw = 0 });
    defer ws.deinit(be);
    const host_tab = try dev.textTable(gpa, cfg, n);
    defer gpa.free(host_tab.data);
    var tab: Table = .{ .buf = try upload(be, host_tab.data), .half = host_tab.half, .rows = n };
    defer be.tensorDestroy(&tab.buf);
    const iota = try gpa.alloc(u32, n);
    defer gpa.free(iota);
    for (iota, 0..) |*p, i| p.* = @intCast(i);
    var iota_buf = try be.tensorCreate(n * 4);
    defer be.tensorDestroy(&iota_buf);
    try be.tensorUpload(iota_buf, std.mem.sliceAsBytes(iota));

    // Sized for the config's depth as the CPU's is; a model cut shorter leaves zeros.
    const out = try gpa.alloc(f32, cfg.lm.n_layers * 2 * n * cfg.lm.kvDim());
    errdefer gpa.free(out);
    const run = out[0 .. model.lm.layers.len * 2 * n * cfg.lm.kvDim()];
    @memset(out[run.len..], 0);
    var kv = try be.tensorCreate(run.len * 4);
    defer be.tensorDestroy(&kv);
    {
        const x = try gpa.alloc(f32, n * hid);
        defer gpa.free(x);
        try qwen3.embedTokens(model.lm.embed, ids, x);
        try be.tensorUpload(ws.b.x.slice(0, x.len * 4), std.mem.sliceAsBytes(x));
    }

    var d = Dev.bare(be, plan, &ws, iota_buf);
    try be.beginBatch();
    errdefer if (be.batching()) be.abortBatch();
    try dev.prefill(&d, model, n, tab, kv, cancel);
    try be.endBatch();
    try be.downloadF32(kv.slice(0, run.len * 4), run);
    return out;
}

/// One x0 prediction for the planar latent `z` (`[cell_dim][cells]`) at model time `t`,
/// into `out`, planar too.
pub fn forward(
    model: *const Model,
    be: *Backend,
    sess: *Session,
    ws: *Workspace,
    io: std.Io,
    gpa: std.mem.Allocator,
    out: []f32,
    z: []const f32,
    t: f32,
    trace: ?*Trace,
    cancel: ?*std.atomic.Value(bool),
) !void {
    const cfg = model.cfg;
    const g: dev.Grid = .{ .gh = sess.gh, .gw = sess.gw };
    std.debug.assert(ws.grid.gh == g.gh and ws.grid.gw == g.gw and sess.n_prefix <= ws.prefix_cap);
    const cells = g.cells();
    const pd = cells * cfg.vit.patchDim();
    const n_out = cells * beers.cell_dim;
    std.debug.assert(z.len == n_out and out.len == n_out);

    try prime(model, be, sess, ws, io, gpa, &.{t});
    sess.time_slot = sess.times.find(t).?;

    const host = try gpa.alloc(f32, @max(pd, n_out, beers.timeRowsLen(cfg)));
    defer gpa.free(host);
    try dev.patchesFromPlanar(gpa, cfg, z, g, host[0..pd]);
    try be.tensorUpload(ws.b.patches.slice(0, pd * 4), std.mem.sliceAsBytes(host[0..pd]));
    const tl = beers.timeRowsLen(cfg);
    try model.timeRows(io, gpa, t, host[0..tl]);
    try be.tensorUpload(ws.b.tvec.slice(0, tl * 4), std.mem.sliceAsBytes(host[0..tl]));

    const b = ws.b;
    var d = Dev.of(be, sess, ws, trace);
    if (trace == null) try be.beginBatch();
    errdefer if (be.batching()) be.abortBatch();
    try dev.step(&d, model, sess, cancel);
    if (trace == null) try be.endBatch();

    try be.downloadF32(b.lo.slice(0, n_out * 4), host[0..n_out]);
    try dev.planarFromBlock(gpa, out, host[0..n_out], g);
}

/// `beers_dev`'s ops on this backend.
const Dev = struct {
    be: *Backend,
    plan: lin_cuda.Plan,
    b: Bufs,
    tb: TowerBufs,
    iota: Buf,
    trace_to: ?*Trace,

    fn of(be: *Backend, sess: *const Session, ws: *const Workspace, trace_to: ?*Trace) Dev {
        var d = bare(be, sess.plan, ws, sess.iota);
        d.trace_to = trace_to;
        return d;
    }

    fn bare(be: *Backend, plan: lin_cuda.Plan, ws: *const Workspace, iota: Buf) Dev {
        const b = ws.b;
        return .{
            .be = be,
            .plan = plan,
            .b = b,
            .tb = .{ .x = b.x, .nrm = b.nrm, .q = b.q, .k = b.k, .v = b.v, .attn = b.attn, .big = b.g, .t = b.dlt },
            .iota = iota,
            .trace_to = null,
        };
    }

    pub fn linear(d: *Dev, y: Buf, x: Buf, rows: usize, w: Weight, bias: ?[]const f32) !void {
        try lin_cuda.linear(d.be, d.plan, y, x, rows, w, bias);
    }

    pub fn gemms(d: *Dev, x: Buf, rows: usize, ws: []const Weight, biases: []const ?[]const f32, ys: []const Buf) !void {
        const g = try lin_cuda.prep(d.be, d.plan, x, rows, ws[0].cols, ws);
        for (ws, biases, ys) |w, bias, y| try lin_cuda.gemm(d.be, d.plan, g, y, w, bias);
    }

    pub fn rmsNorm(d: *Dev, x: Buf, y: Buf, w: []const f32, rows: usize, dim: usize, eps: f32) !void {
        std.debug.assert(w.len == dim);
        try d.be.qkNorm(x, y, try normBuf(d.be, w), rows, dim, eps);
    }

    pub fn layerNorm(d: *Dev, x: Buf, y: Buf, w: []const f32, bias: []const f32, rows: usize, dim: usize, eps: f32) !void {
        try d.be.opLayerNorm(x, y, w, bias, rows, dim, eps);
    }

    pub fn add(d: *Dev, x: Buf, y: Buf, n: usize) !void {
        try d.be.opAdd(x, y, n);
    }

    pub fn silu(d: *Dev, x: Buf, n: usize) !void {
        try d.be.opSilu(x, n);
    }

    pub fn gelu(d: *Dev, x: Buf, n: usize) !void {
        try d.be.gelu(x, n);
    }

    pub fn geluErf(d: *Dev, x: Buf, n: usize) !void {
        try d.be.geluErf(x, n);
    }

    pub fn siluMulLinear(d: *Dev, y: Buf, g: Buf, u: Buf, rows: usize, w: Weight) !void {
        try d.be.siluMul(g, u, rows * w.cols);
        try d.linear(y, g, rows, w, null);
    }

    pub fn rope(d: *Dev, x: Buf, rows: usize, heads: usize, hd: usize, tab: Table) !void {
        std.debug.assert(rows <= tab.rows);
        try d.be.opRopeHalfSpanPos(x, d.iota, tab.buf, rows, heads, tab.half, tab.rows * tab.half, hd, 0);
    }

    pub fn attention(d: *Dev, q: Buf, k: Buf, v: Buf, out: Buf, q_rows: usize, kv_rows: usize, heads: usize, kv_heads: usize, hd: usize) !void {
        const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
        if (force_attn_f32)
            try d.be.attn(q, k, v, out, q_rows, kv_rows, heads, kv_heads, hd, scale, false)
        else
            try d.be.opAttnCrossGqa(q, k, v, out, q_rows, kv_rows, heads, kv_heads, hd, scale);
    }

    pub fn causalAttention(d: *Dev, q: Buf, k: Buf, v: Buf, out: Buf, rows: usize, heads: usize, kv_heads: usize, hd: usize) !void {
        try d.be.attn(q, k, v, out, rows, rows, heads, kv_heads, hd, 1.0 / @sqrt(@as(f32, @floatFromInt(hd))), true);
    }

    pub fn copy(d: *Dev, dst: Buf, dst_off: usize, src: Buf, src_off: usize, n: usize) !void {
        try d.be.tensorCopy(dst, dst_off * 4, src, src_off * 4, n * 4);
    }

    pub fn pixelShuffle(d: *Dev, dst: Buf, src: Buf, h: usize, w: usize, co: usize, r: usize) !void {
        try d.be.opPixelShuffle(dst, src, h, w, co, r);
    }

    pub fn addRowScaled(d: *Dev, x: Buf, y: Buf, s: Buf, rows: usize, width: usize, stride: usize) !void {
        try d.be.opAddRowScaled(x, y, s, rows, width, stride);
    }

    pub fn trace(d: *Dev, what: []const u8, buf: Buf, n: usize) void {
        const t = d.trace_to orelse return;
        const host = t.slot(what, n) catch @panic("oom");
        d.be.downloadF32(buf.slice(0, n * 4), host) catch @panic("trace download failed");
    }
};

fn normBuf(be: *Backend, weights: []const f32) !Buf {
    const h = try be.smallBuffer(std.mem.sliceAsBytes(weights));
    return .{ .buf = h, .size = weights.len * 4 };
}
