//! Beers' denoising step and prefix prefill on Vulkan: `beers_dev` over this backend's
//! ops, the twin of `beers_cuda`. Attention is `attn_gpu.runAny`, one scratch per head
//! shape; the prefill's causal attention is `attn_causal_batched`.

const std = @import("std");
const beers = @import("beers.zig");
const dev = @import("beers_dev.zig");
const qwen3 = @import("qwen3.zig");
const lin_gpu = @import("lin_gpu.zig");
const attn_gpu = @import("attn_gpu.zig");
const gpu = @import("tp_gpu").context;
const ops = @import("tp_ops");

const Model = beers.Model;
const Buf = gpu.DeviceBuffer;
const Weight = ops.matmul.Weight;

/// Every attention through the f32 kernels, for the device check.
pub var force_attn_f32: bool = false;

/// bf16 staging, as `beers_cuda.linPlan` says why.
const lin_use: lin_gpu.Use = .{ .blockq = .auto, .act16 = .bf16 };

pub fn linPlan(gpa: std.mem.Allocator, ctx: *const gpu.Context, model: *const Model) !lin_gpu.Plan {
    const lins = try dev.deviceLins(gpa, model);
    defer gpa.free(lins);
    return lin_gpu.plan(ctx, lins, lin_use, "beers vulkan");
}

/// Whether every linear has a route here; a refusal is logged by name. Without tensor
/// cores attention runs the per-thread kernels, which is slow but correct.
pub fn supported(gpa: std.mem.Allocator, ctx: *gpu.Context, model: *const Model) bool {
    const lins = dev.deviceLins(gpa, model) catch return false;
    defer gpa.free(lins);
    return lin_gpu.runs(ctx, lins, lin_use, null, "beers vulkan");
}

/// A rope table on the device: `[rows][half]` cos, then as many sin.
pub const Table = struct {
    buf: Buf = .none,
    half: usize = 0,
    rows: usize = 0,
};

/// One conditioning at one grid, as `beers_cuda.Session`.
pub const Session = struct {
    n_prefix: usize,
    gh: usize,
    gw: usize,
    plan: lin_gpu.Plan,
    lin: lin_gpu.Lin,
    prefix_kv: Buf = .none,
    vit_pos: Buf = .none,
    tab_vit: Table = .{},
    tab_lm: Table = .{},
    tab_time: Table = .{},
    tab_low: Table = .{},
    tab_high: Table = .{},
    tab_post: Table = .{},
    iota: Buf = .none,
    time_kv: Buf = .none,
    times: dev.TimeCache,
    time_slot: usize = 0,

    pub fn init(gpa: std.mem.Allocator, ctx: *gpu.Context, model: *const Model, prefix_kv: []const f32, n_prefix: usize, time_pos: usize, gh: usize, gw: usize, slots: usize) !Session {
        if (gh % 2 != 0 or gw % 2 != 0) return error.UnsupportedShape;
        const g: dev.Grid = .{ .gh = gh, .gw = gw };
        const lins = try dev.deviceLins(gpa, model);
        defer gpa.free(lins);
        const plan = try linPlan(gpa, ctx, model);
        try lin_gpu.presize(ctx, plan, lins);
        var times = try dev.TimeCache.init(gpa, slots);
        errdefer times.deinit(gpa);
        var lin = try lin_gpu.Lin.init(gpa, ctx, lin_gpu.maxRows(lins), 0, 0);
        errdefer lin.deinit();
        var self: Session = .{ .n_prefix = n_prefix, .gh = gh, .gw = gw, .plan = plan, .lin = lin, .times = times };
        errdefer self.deinit(gpa, ctx);

        self.prefix_kv = try upload(ctx, prefix_kv);
        var tabs = try dev.Tables.init(gpa, model, time_pos, g);
        defer tabs.deinit(gpa);
        self.vit_pos = try upload(ctx, tabs.vit_pos);
        inline for (.{ .{ "tab_vit", tabs.vit }, .{ "tab_lm", tabs.lm }, .{ "tab_time", tabs.time }, .{ "tab_low", tabs.low }, .{ "tab_high", tabs.high }, .{ "tab_post", tabs.post } }) |t| {
            @field(self, t[0]) = .{ .buf = try upload(ctx, t[1].data), .half = t[1].half, .rows = t[1].data.len / (2 * t[1].half) };
        }

        const iota = try gpa.alloc(u32, @max(g.cells() + 1, dev.prime_rows));
        defer gpa.free(iota);
        for (iota, 0..) |*p, i| p.* = @intCast(i);
        self.iota = try ctx.tensorCreate(iota.len * 4);
        try ctx.tensorUpload(self.iota, std.mem.sliceAsBytes(iota));
        self.time_kv = try ctx.tensorCreate(slots * dev.timeSlotLen(model) * 4);
        return self;
    }

    pub fn deinit(self: *Session, gpa: std.mem.Allocator, ctx: *gpu.Context) void {
        inline for (.{ "prefix_kv", "vit_pos", "iota", "time_kv" }) |name| ctx.tensorDestroy(&@field(self, name));
        inline for (.{ "tab_vit", "tab_lm", "tab_time", "tab_low", "tab_high", "tab_post" }) |name| ctx.tensorDestroy(&@field(self, name).buf);
        self.lin.deinit();
        self.times.deinit(gpa);
        self.* = undefined;
    }
};

fn upload(ctx: *gpu.Context, data: []const f32) !Buf {
    var b = try ctx.tensorCreate(@max(data.len, 1) * 4);
    errdefer ctx.tensorDestroy(&b);
    try ctx.tensorUpload(b, std.mem.sliceAsBytes(data));
    return b;
}

const Bufs = struct { patches: Buf, tvec: Buf, pe: Buf, x: Buf, nrm: Buf, dlt: Buf, q: Buf, k: Buf, v: Buf, kcat: Buf, vcat: Buf, attn: Buf, g: Buf, u: Buf, q1: Buf, a1: Buf, lo: Buf };
const TowerBufs = struct { x: Buf, nrm: Buf, q: Buf, k: Buf, v: Buf, attn: Buf, big: Buf, t: Buf };

/// An attention scratch for one head shape, at the most rows any head of it runs.
const Attn = struct {
    heads: usize,
    kv_heads: usize,
    hd: usize,
    q: usize,
    kv: usize,
    sc: attn_gpu.AnyScratch,
};

/// The step's activations, f32, as `beers_cuda.Workspace`, and the attention scratch.
pub const Workspace = struct {
    b: Bufs,
    attn: [5]Attn,
    n_attn: usize = 0,
    prefix_cap: usize,
    grid: dev.Grid,

    pub fn init(ctx: *gpu.Context, model: *const Model, prefix_cap: usize, g: dev.Grid) !Workspace {
        const cfg = model.cfg;
        var self = try initSizes(ctx, dev.Sizes.of(cfg, prefix_cap, g), prefix_cap, g);
        errdefer self.deinit(ctx);

        const cap = attn_gpu.s_bytes_cap;
        const lm = cfg.lm;
        const shapes = [_]struct { q: usize, kv: usize, heads: usize, kv_heads: usize, hd: usize }{
            .{ .q = g.cells(), .kv = g.cells(), .heads = cfg.vit.n_heads, .kv_heads = cfg.vit.n_heads, .hd = cfg.vit.headDim() },
            .{ .q = g.merged(), .kv = prefix_cap + 1 + g.merged(), .heads = lm.n_heads, .kv_heads = lm.n_kv_heads, .hd = @import("qwen3.zig").head_dim },
            .{ .q = g.merged() + 1, .kv = g.merged() + 1, .heads = cfg.low.n_heads, .kv_heads = cfg.low.n_kv, .hd = cfg.low.headDim() },
            .{ .q = g.cells() + 1, .kv = g.cells() + 1, .heads = cfg.high.n_heads, .kv_heads = cfg.high.n_kv, .hd = cfg.high.headDim() },
            .{ .q = g.cells(), .kv = g.cells(), .heads = cfg.post.n_heads, .kv_heads = cfg.post.n_kv, .hd = cfg.post.headDim() },
        };
        // Heads of one shape share a scratch at the largest of their row counts: the
        // high head's is the tower's plus its time token.
        for (shapes) |s| {
            const a = for (self.attn[0..self.n_attn]) |*a| {
                if (a.heads == s.heads and a.kv_heads == s.kv_heads and a.hd == s.hd) break a;
            } else blk: {
                self.n_attn += 1;
                self.attn[self.n_attn - 1] = .{ .heads = s.heads, .kv_heads = s.kv_heads, .hd = s.hd, .q = 0, .kv = 0, .sc = .none };
                break :blk &self.attn[self.n_attn - 1];
            };
            a.q = @max(a.q, s.q);
            a.kv = @max(a.kv, s.kv);
        }
        for (self.attn[0..self.n_attn]) |*a| a.sc = try attn_gpu.AnyScratch.init(ctx, a.q, a.kv, a.heads, a.kv_heads, a.hd, cap);
        return self;
    }

    /// The buffers alone, with no attention scratch: enough for `prefill`.
    fn initSizes(ctx: *gpu.Context, sz: dev.Sizes, prefix_cap: usize, g: dev.Grid) !Workspace {
        const counts = .{ sz.patches, sz.tvec, sz.pe, sz.x, sz.x, sz.x, sz.q, sz.k, sz.k, sz.kcat, sz.kcat, sz.q, sz.g, sz.g, sz.one, sz.one, sz.lo };
        var self: Workspace = .{ .b = undefined, .attn = undefined, .prefix_cap = prefix_cap, .grid = g };
        inline for (@typeInfo(Bufs).@"struct".field_names) |name| @field(self.b, name) = .none;
        errdefer self.deinit(ctx);

        // Zeroed once: the padded rows a tile reads past the live ones stay finite.
        inline for (@typeInfo(Bufs).@"struct".field_names, 0..) |name, i| {
            @field(self.b, name) = try ctx.tensorCreate(counts[i] * 4);
            try zeroFill(ctx, @field(self.b, name), counts[i] * 4);
        }
        return self;
    }

    pub fn deinit(self: *Workspace, ctx: *gpu.Context) void {
        inline for (@typeInfo(Bufs).@"struct".field_names) |name| ctx.tensorDestroy(&@field(self.b, name));
        for (self.attn[0..self.n_attn]) |*a| a.sc.deinit(ctx);
        self.* = undefined;
    }

    fn scratch(self: *const Workspace, heads: usize, kv_heads: usize, hd: usize) *const attn_gpu.AnyScratch {
        for (self.attn[0..self.n_attn]) |*a| if (a.heads == heads and a.kv_heads == kv_heads and a.hd == hd) return &a.sc;
        unreachable;
    }
};

var zero_chunk: [1 << 20]f32 = @splat(0);

fn zeroFill(ctx: *gpu.Context, b: Buf, bytes: usize) !void {
    const chunk = std.mem.sliceAsBytes(&zero_chunk);
    var off: usize = 0;
    while (off < bytes) : (off += chunk.len) try ctx.tensorUploadAt(b, off, chunk[0..@min(chunk.len, bytes - off)]);
}

pub const Trace = dev.Trace;

/// As `beers_cuda.prime`.
pub fn prime(model: *const Model, ctx: *gpu.Context, sess: *Session, ws: *Workspace, io: std.Io, gpa: std.mem.Allocator, ts: []const f32) !void {
    const todo = try dev.missingTimes(gpa, &sess.times, ts);
    defer gpa.free(todo);
    const hid = model.cfg.lm.hidden;
    const host = try gpa.alloc(f32, @min(todo.len, dev.prime_rows) * hid);
    defer gpa.free(host);
    var slots: [dev.prime_rows]usize = undefined;
    var d = Dev.of(ctx, sess, ws, null);
    var at: usize = 0;
    while (at < todo.len) {
        const chunk = todo[at..][0..@min(todo.len - at, dev.prime_rows)];
        try dev.timeTokens(model, io, gpa, chunk, host);
        try ctx.tensorUpload(ws.b.x, std.mem.sliceAsBytes(host[0 .. chunk.len * hid]));
        for (chunk, slots[0..chunk.len]) |t, *slot| slot.* = sess.times.claim(t);
        try ctx.beginBatch();
        errdefer if (ctx.batching) ctx.abortBatch();
        try dev.primeTime(&d, model, sess, chunk.len, slots[0..chunk.len]);
        try ctx.endBatch();
        at += chunk.len;
    }
}

/// As `beers_cuda.prefill`.
pub fn prefill(model: *const Model, ctx: *gpu.Context, gpa: std.mem.Allocator, ids: []const u32, cancel: ?*std.atomic.Value(bool)) ![]f32 {
    const cfg = model.cfg;
    const n = ids.len;
    const hid = cfg.lm.hidden;
    const lins = try dev.deviceLins(gpa, model);
    defer gpa.free(lins);
    const plan = try linPlan(gpa, ctx, model);
    try lin_gpu.presize(ctx, plan, lins);
    var lin = try lin_gpu.Lin.init(gpa, ctx, lin_gpu.maxRows(lins), 0, 0);
    defer lin.deinit();

    var ws = try Workspace.initSizes(ctx, dev.Sizes.prefill(cfg, n), 0, .{ .gh = 0, .gw = 0 });
    defer ws.deinit(ctx);
    const host_tab = try dev.textTable(gpa, cfg, n);
    defer gpa.free(host_tab.data);
    var tab: Table = .{ .buf = try upload(ctx, host_tab.data), .half = host_tab.half, .rows = n };
    defer ctx.tensorDestroy(&tab.buf);
    const iota = try gpa.alloc(u32, n);
    defer gpa.free(iota);
    for (iota, 0..) |*p, i| p.* = @intCast(i);
    var iota_buf = try ctx.tensorCreate(n * 4);
    defer ctx.tensorDestroy(&iota_buf);
    try ctx.tensorUpload(iota_buf, std.mem.sliceAsBytes(iota));

    // Sized for the config's depth as the CPU's is; a model cut shorter leaves zeros.
    const out = try gpa.alloc(f32, cfg.lm.n_layers * 2 * n * cfg.lm.kvDim());
    errdefer gpa.free(out);
    const run = out[0 .. model.lm.layers.len * 2 * n * cfg.lm.kvDim()];
    @memset(out[run.len..], 0);
    var kv = try ctx.tensorCreate(run.len * 4);
    defer ctx.tensorDestroy(&kv);
    {
        const x = try gpa.alloc(f32, n * hid);
        defer gpa.free(x);
        try qwen3.embedTokens(model.lm.embed, ids, x);
        try ctx.tensorUpload(ws.b.x, std.mem.sliceAsBytes(x));
    }

    var d = Dev.bare(ctx, &lin, plan, &ws, iota_buf);
    try ctx.beginBatch();
    errdefer if (ctx.batching) ctx.abortBatch();
    try dev.prefill(&d, model, n, tab, kv, cancel);
    try ctx.endBatch();
    try ctx.downloadF32At(kv, 0, run);
    return out;
}

/// As `beers_cuda.forward`.
pub fn forward(
    model: *const Model,
    ctx: *gpu.Context,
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

    try prime(model, ctx, sess, ws, io, gpa, &.{t});
    sess.time_slot = sess.times.find(t).?;

    // Uploads before the batch: each one flushes it.
    const host = try gpa.alloc(f32, @max(pd, n_out, beers.timeRowsLen(cfg)));
    defer gpa.free(host);
    try dev.patchesFromPlanar(gpa, cfg, z, g, host[0..pd]);
    try ctx.tensorUpload(ws.b.patches, std.mem.sliceAsBytes(host[0..pd]));
    const tl = beers.timeRowsLen(cfg);
    try model.timeRows(io, gpa, t, host[0..tl]);
    try ctx.tensorUpload(ws.b.tvec, std.mem.sliceAsBytes(host[0..tl]));

    const b = ws.b;
    var d = Dev.of(ctx, sess, ws, trace);
    if (trace == null) try ctx.beginBatch();
    errdefer if (ctx.batching) ctx.abortBatch();
    try dev.step(&d, model, sess, cancel);
    if (trace == null) try ctx.endBatch();

    try ctx.downloadF32At(b.lo, 0, host[0..n_out]);
    try dev.planarFromBlock(gpa, out, host[0..n_out], g);
}

/// `beers_dev`'s ops on this backend.
const Dev = struct {
    ctx: *gpu.Context,
    lin: *const lin_gpu.Lin,
    plan: lin_gpu.Plan,
    iota: Buf,
    ws: *const Workspace,
    b: Bufs,
    tb: TowerBufs,
    trace_to: ?*Trace,

    fn of(ctx: *gpu.Context, sess: *const Session, ws: *const Workspace, trace_to: ?*Trace) Dev {
        var d = bare(ctx, &sess.lin, sess.plan, ws, sess.iota);
        d.trace_to = trace_to;
        return d;
    }

    fn bare(ctx: *gpu.Context, lin: *const lin_gpu.Lin, plan: lin_gpu.Plan, ws: *const Workspace, iota: Buf) Dev {
        const b = ws.b;
        return .{
            .ctx = ctx,
            .lin = lin,
            .plan = plan,
            .iota = iota,
            .ws = ws,
            .b = b,
            .tb = .{ .x = b.x, .nrm = b.nrm, .q = b.q, .k = b.k, .v = b.v, .attn = b.attn, .big = b.g, .t = b.dlt },
            .trace_to = null,
        };
    }

    pub fn linear(d: *Dev, y: Buf, x: Buf, rows: usize, w: Weight, bias: ?[]const f32) !void {
        try d.lin.linearAt(d.plan, y, 0, x, 0, rows, w, bias);
    }

    pub fn gemms(d: *Dev, x: Buf, rows: usize, ws: []const Weight, biases: []const ?[]const f32, ys: []const Buf) !void {
        const g = try d.lin.prep(d.plan, x, rows, ws[0].cols, ws);
        for (ws, biases, ys) |w, bias, y| try d.lin.gemm(d.plan, g, y, w, .{ .bias = bias });
    }

    pub fn rmsNorm(d: *Dev, x: Buf, y: Buf, w: []const f32, rows: usize, dim: usize, eps: f32) !void {
        std.debug.assert(w.len == dim);
        try d.ctx.opRmsNorm(x, y, try small(d.ctx, w), rows, dim, eps);
    }

    pub fn layerNorm(d: *Dev, x: Buf, y: Buf, w: []const f32, bias: []const f32, rows: usize, dim: usize, eps: f32) !void {
        try d.ctx.opElt(.layernorm, x, y, try small(d.ctx, w), try small(d.ctx, bias), .{ .u0 = @intCast(rows), .u1 = @intCast(dim), .f0 = eps }, rows, 1, 1);
    }

    pub fn add(d: *Dev, x: Buf, y: Buf, n: usize) !void {
        try d.ctx.opElt(.add, x, y, null, null, .{ .u0 = @intCast(n) }, n, 1, 1);
    }

    pub fn silu(d: *Dev, x: Buf, n: usize) !void {
        try d.ctx.opElt(.silu, x, null, null, null, .{ .u0 = @intCast(n) }, n, 1, 1);
    }

    pub fn gelu(d: *Dev, x: Buf, n: usize) !void {
        try d.ctx.opElt(.gelu, x, null, null, null, .{ .u0 = @intCast(n) }, n, 1, 1);
    }

    pub fn geluErf(d: *Dev, x: Buf, n: usize) !void {
        try d.ctx.opElt(.gelu_erf, x, null, null, null, .{ .u0 = @intCast(n) }, n, 1, 1);
    }

    pub fn siluMulLinear(d: *Dev, y: Buf, g: Buf, u: Buf, rows: usize, w: Weight) !void {
        const n = rows * w.cols;
        try d.ctx.opElt(.silu_mul, g, u, null, null, .{ .u0 = @intCast(n) }, n, 1, 1);
        try d.linear(y, g, rows, w, null);
    }

    pub fn rope(d: *Dev, x: Buf, rows: usize, heads: usize, hd: usize, tab: Table) !void {
        std.debug.assert(rows <= tab.rows and 2 * tab.half <= hd);
        const total = rows * heads * tab.half;
        try d.ctx.opElt(.rope_half_span_pos, x, d.iota, tab.buf, null, .{
            .u0 = @intCast(total),
            .u1 = @intCast(tab.half),
            .u2 = @intCast(tab.rows * tab.half),
            .u3 = @intCast(heads),
            .u4 = @intCast(hd),
            .u5 = 0,
        }, total, 1, 1);
    }

    pub fn attention(d: *Dev, q: Buf, k: Buf, v: Buf, out: Buf, q_rows: usize, kv_rows: usize, heads: usize, kv_heads: usize, hd: usize) !void {
        const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
        try attn_gpu.runAny(d.ctx, d.ws.scratch(heads, kv_heads, hd), q, k, v, out, .{ .q_rows = q_rows, .kv_rows = kv_rows, .heads = heads, .kv_heads = kv_heads, .hd = hd, .scale = scale }, force_attn_f32);
    }

    pub fn causalAttention(d: *Dev, q: Buf, k: Buf, v: Buf, out: Buf, rows: usize, heads: usize, kv_heads: usize, hd: usize) !void {
        try d.ctx.opElt(.attn_causal_batched, q, k, v, out, .{
            .u0 = @intCast(rows),
            .u1 = @intCast(heads),
            .u2 = @intCast(kv_heads),
            .u3 = @intCast(hd),
            .u4 = @intCast(rows),
            .u5 = 0,
            .u6 = 0,
            .f0 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd))),
        }, rows * heads, 1, 1);
    }

    pub fn copy(d: *Dev, dst: Buf, dst_off: usize, src: Buf, src_off: usize, n: usize) !void {
        try d.ctx.opElt(gpu.eltCopy(.f32, .f32), src, dst, null, null, .{ .u0 = @intCast(n), .u2 = @intCast(dst_off), .u3 = @intCast(src_off) }, n, 1, 1);
    }

    pub fn pixelShuffle(d: *Dev, dst: Buf, src: Buf, h: usize, w: usize, co: usize, r: usize) !void {
        const total = h * w * co * r * r;
        try d.ctx.opElt(.pixel_shuffle, src, dst, null, null, .{ .u0 = @intCast(total), .u1 = @intCast(co), .u2 = @intCast(r), .u3 = @intCast(w) }, total, 1, 1);
    }

    pub fn addRowScaled(d: *Dev, x: Buf, y: Buf, s: Buf, rows: usize, width: usize, stride: usize) !void {
        const n = rows * width;
        try d.ctx.opElt(.add_row_scaled, x, y, s, null, .{ .u0 = @intCast(n), .u1 = @intCast(width), .u2 = @intCast(stride) }, n, 1, 1);
    }

    pub fn trace(d: *Dev, what: []const u8, buf: Buf, n: usize) void {
        const t = d.trace_to orelse return;
        const host = t.slot(what, n) catch @panic("oom");
        d.ctx.downloadF32At(buf, 0, host) catch @panic("trace download failed");
    }
};

fn small(ctx: *gpu.Context, w: []const f32) !Buf {
    return .{ .buf = try ctx.smallBuffer(std.mem.sliceAsBytes(w)), .mem = .null_handle, .size = 0 };
}
