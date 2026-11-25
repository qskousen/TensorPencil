//! Nemotron-H on CUDA: `nemotron_h_dev`'s forward over this file's `Dev`. The routed
//! experts run as one routed GEMV per projection (`gemvx`) with the routes chosen on the
//! device, so a step waits on the host only for its logits.
//!
//! When the weights do not all fit, `warmWeights` leaves the expert banks of the last
//! MoE blocks in host memory and those blocks run their routed experts on the CPU
//! (`moe.forward`, the CPU reference's own path); everything else stays on the device.
//! `TP_NEMOTRON_HOST_MOE=N` puts N blocks there regardless, to check that path.
//!
//! One `CudaLM` serves many renders: its weights stay resident between them, `makeRoom`
//! hands expert banks back for something else to run (the image decoder), and the next
//! `warmWeights` uploads only what is missing.
//!
//! The route buffer holds, in words, [ids | weights | up rows | down rows] for the
//! batch's `n * used` slots (`RouteLayout`); `gemvx` reads a slot's expert from word s,
//! so the ids must sit at word 0.

const std = @import("std");
const nemotron_h = @import("nemotron_h.zig");
const nemotron_h_dev = @import("nemotron_h_dev.zig");
const moe = @import("moe.zig");
const qwen3 = @import("qwen3.zig");
const lin_cuda = @import("lin_cuda.zig");
const cuda = @import("tp_gpu").cuda;
const test_device = @import("tp_gpu").test_device;
const ops = @import("tp_ops");
const kvmod = @import("tp_core").kv_cache;
const bnd = @import("tp_runtime").boundary;

const Backend = cuda.Backend;
const Buf = cuda.backend.DeviceBuffer;
const Weight = ops.matmul.Weight;
const Config = nemotron_h.Config;

/// Rows a forward takes at once.
const chunk_rows = 256;

/// Every expert of a bank as one contiguous byte range, the layout `gemvx` reads.
fn bankBytes(ws: []const Weight) ![]const u8 {
    const first = ws[0];
    for (ws, 0..) |w, i| {
        if (w.dtype != first.dtype or w.scale != first.scale or w.bytes.len != first.bytes.len) return error.UnsupportedCheckpoint;
        if (@intFromPtr(w.bytes.ptr) != @intFromPtr(first.bytes.ptr) + i * first.bytes.len) return error.UnsupportedCheckpoint;
    }
    return first.bytes.ptr[0 .. ws.len * first.bytes.len];
}

/// Word offsets in the route buffer. The row regions start 64-byte aligned: the f32
/// `gemvx` and the q8 staging read them with vector loads.
const RouteLayout = struct {
    up: usize,
    down: usize,
    words: usize,

    fn of(slots: usize, ff: usize, hidden: usize) RouteLayout {
        const up = std.mem.alignForward(usize, 2 * slots, 16);
        const down = std.mem.alignForward(usize, up + slots * ff, 16);
        return .{ .up = up, .down = down, .words = down + slots * hidden };
    }
};

/// A block's small f32 tensors on the device.
const LayerDev = struct {
    norm: Buf,
    /// Mamba: [conv w [ch][taps] | conv bias [ch]].
    conv_wb: ?Buf = null,
    /// Mamba: [dt_bias | a | D].
    params: ?Buf = null,
    ssm_norm: ?Buf = null,
    /// MoE: the routing correction bias.
    bias: ?Buf = null,

    fn deinit(self: *LayerDev, be: *Backend) void {
        be.tensorDestroy(&self.norm);
        inline for (.{ "conv_wb", "params", "ssm_norm", "bias" }) |f| if (@field(self, f)) |*b| be.tensorDestroy(b);
    }
};

fn upload(be: *Backend, parts: []const []const f32) !Buf {
    var n: usize = 0;
    for (parts) |p| n += p.len;
    var buf = try be.tensorCreate(n * 4);
    errdefer be.tensorDestroy(&buf);
    var off: usize = 0;
    for (parts) |p| {
        try be.tensorUpload(buf.slice(off * 4, p.len * 4), std.mem.sliceAsBytes(p));
        off += p.len;
    }
    return buf;
}

pub const CudaLM = struct {
    gpa: std.mem.Allocator,
    be: *Backend,
    lm: *const nemotron_h.Model,
    cfg: *const Config,
    lin_plan: lin_cuda.Plan,
    bufs: Bufs,
    layer_dev: []LayerDev,
    final_norm: Buf,
    /// 0, 1, 2, ...: each slot's own row, for `moe_combine`.
    iota: Buf,
    kv_k: []Buf,
    kv_v: []Buf,
    conv_state: []Buf,
    ssm_state: []Buf,
    capacity: usize,
    len: usize = 0,
    host_x: []f32,
    io: std.Io,
    /// Per block: its routed experts run on the CPU.
    host_moe: []bool,
    cpu: ?HostMoe = null,

    pub fn init(gpa: std.mem.Allocator, io: std.Io, be: *Backend, lm: *const nemotron_h.Model, cap: kvmod.Capacity) !CudaLM {
        const c = &lm.cfg;
        if (cap.kv_dtype != .f32) return error.UnsupportedKvDtype;
        // Decode touches every weight each token: one evicted is one re-uploaded per token.
        be.pinAllWeights();
        const lin_plan = blk: {
            var arena = std.heap.ArenaAllocator.init(gpa);
            defer arena.deinit();
            break :blk try lin_cuda.plan(try lm.deviceLins(arena.allocator()), lin_cuda.Use.llm(chunk_rows), "nemotron_h cuda");
        };
        for (lm.layers) |layer| switch (layer) {
            .moe => |e| {
                _ = try bankBytes(e.up);
                _ = try bankBytes(e.down);
                if (!e.up[0].dtype.isBlockQuant() or !e.down[0].dtype.isBlockQuant()) return error.UnsupportedCheckpoint;
            },
            else => {},
        };

        var self: CudaLM = .{
            .gpa = gpa,
            .be = be,
            .lm = lm,
            .cfg = c,
            .lin_plan = lin_plan,
            .bufs = undefined,
            .layer_dev = &.{},
            .final_norm = undefined,
            .iota = undefined,
            .kv_k = &.{},
            .kv_v = &.{},
            .conv_state = &.{},
            .ssm_state = &.{},
            .capacity = cap.max,
            .host_x = &.{},
            .io = io,
            .host_moe = &.{},
        };
        self.bufs = try Bufs.init(be, c, chunk_rows);
        errdefer self.bufs.deinit(be);
        self.final_norm = try upload(be, &.{lm.final_norm});
        errdefer be.tensorDestroy(&self.final_norm);
        {
            const n = chunk_rows * c.n_experts_used;
            const ids = try gpa.alloc(u32, n);
            defer gpa.free(ids);
            for (ids, 0..) |*v, i| v.* = @intCast(i);
            self.iota = try be.tensorCreate(n * 4);
            try be.tensorUpload(self.iota, std.mem.sliceAsBytes(ids));
        }
        errdefer be.tensorDestroy(&self.iota);

        self.layer_dev = try gpa.alloc(LayerDev, lm.layers.len);
        var made: usize = 0;
        errdefer {
            for (self.layer_dev[0..made]) |*ld| ld.deinit(be);
            gpa.free(self.layer_dev);
        }
        for (lm.layers, self.layer_dev) |layer, *ld| {
            switch (layer) {
                .mamba => |m| ld.* = .{
                    .norm = try upload(be, &.{m.norm}),
                    .conv_wb = try upload(be, &.{ m.conv_w, m.conv_b }),
                    .params = try upload(be, &.{ m.dt_bias, m.a, m.d }),
                    .ssm_norm = try upload(be, &.{m.ssm_norm}),
                },
                .attn => |a| ld.* = .{ .norm = try upload(be, &.{a.norm}) },
                .moe => |e| ld.* = .{ .norm = try upload(be, &.{e.norm}), .bias = try upload(be, &.{e.bias}) },
            }
            made += 1;
        }

        self.kv_k = try allocBufs(gpa, be, c.count(.attn), cap.max * c.kvDim() * 4);
        errdefer freeBufs(gpa, be, self.kv_k);
        self.kv_v = try allocBufs(gpa, be, c.count(.attn), cap.max * c.kvDim() * 4);
        errdefer freeBufs(gpa, be, self.kv_v);
        self.conv_state = try allocBufs(gpa, be, c.count(.mamba), c.convStateLen() * 4);
        errdefer freeBufs(gpa, be, self.conv_state);
        self.ssm_state = try allocBufs(gpa, be, c.count(.mamba), c.mamba.stateLen() * 4);
        errdefer freeBufs(gpa, be, self.ssm_state);
        self.host_x = try gpa.alloc(f32, chunk_rows * c.hidden);
        errdefer gpa.free(self.host_x);
        self.host_moe = try gpa.alloc(bool, lm.layers.len);
        @memset(self.host_moe, false);
        try self.resetCache();
        return self;
    }

    /// Room for `max` positions. Grows the attention caches only; the weights stay.
    pub fn ensureCapacity(self: *CudaLM, max: usize) !void {
        if (max <= self.capacity) return;
        const c = self.cfg;
        const k = try allocBufs(self.gpa, self.be, c.count(.attn), max * c.kvDim() * 4);
        errdefer freeBufs(self.gpa, self.be, k);
        const v = try allocBufs(self.gpa, self.be, c.count(.attn), max * c.kvDim() * 4);
        freeBufs(self.gpa, self.be, self.kv_k);
        freeBufs(self.gpa, self.be, self.kv_v);
        self.kv_k = k;
        self.kv_v = v;
        self.capacity = max;
    }

    fn allocBufs(gpa: std.mem.Allocator, be: *Backend, n: usize, size: usize) ![]Buf {
        const out = try gpa.alloc(Buf, n);
        var made: usize = 0;
        errdefer {
            for (out[0..made]) |*b| be.tensorDestroy(b);
            gpa.free(out);
        }
        for (out) |*b| {
            b.* = try be.tensorCreate(size);
            made += 1;
        }
        return out;
    }

    fn freeBufs(gpa: std.mem.Allocator, be: *Backend, bufs: []Buf) void {
        for (bufs) |*b| be.tensorDestroy(b);
        gpa.free(bufs);
    }

    pub fn deinit(self: *CudaLM) void {
        const be = self.be;
        self.releaseWeights();
        for (self.layer_dev) |*ld| ld.deinit(be);
        self.gpa.free(self.layer_dev);
        freeBufs(self.gpa, be, self.kv_k);
        freeBufs(self.gpa, be, self.kv_v);
        freeBufs(self.gpa, be, self.conv_state);
        freeBufs(self.gpa, be, self.ssm_state);
        be.tensorDestroy(&self.final_norm);
        be.tensorDestroy(&self.iota);
        self.bufs.deinit(be);
        self.gpa.free(self.host_x);
        self.gpa.free(self.host_moe);
        if (self.cpu) |*h| h.deinit(self.gpa);
        self.* = undefined;
    }

    /// Upload every weight not already resident, the experts a bank at a time, so the
    /// first forward computes instead of copying. Returns the bytes uploaded. When they
    /// cannot all fit beside what the GPU already holds, the expert banks of the last MoE
    /// blocks stay on the host instead, as few as it takes. Another process can take VRAM while the
    /// upload runs, so an out-of-memory frees what landed and plans again from what is
    /// free then, with one block more on the host.
    pub fn warmWeights(self: *CudaLM) !usize {
        var at_least = hostOverride();
        while (true) {
            const placed = try self.placeHostBlocks(at_least);
            for (self.lm.layers, self.host_moe) |layer, host| if (host) self.evictBank(layer.moe);
            var bytes: usize = 0;
            if (self.eachWeight(&bytes, upload1)) |_| {
                if (placed > 0) {
                    if (self.cpu == null) self.cpu = try HostMoe.init(self.gpa, self.cfg);
                    std.log.info("[offload] nemotron_h: the routed experts of {d} of {d} MoE blocks run on the CPU", .{ placed, self.cfg.count(.moe) });
                }
                return bytes;
            } else |err| {
                if (err != error.DeviceOutOfMemory or placed == self.cfg.count(.moe)) return err;
                self.releaseWeights();
                at_least = placed + 1;
                std.log.warn("[offload] nemotron_h: VRAM went to another process during the upload; planning again with {d} MoE blocks on the CPU", .{at_least});
            }
        }
    }

    /// Mark the last MoE blocks host-resident until the device weights fit in the free
    /// VRAM measured now, and at least `min` of them. Returns how many.
    fn placeHostBlocks(self: *CudaLM, min: usize) !usize {
        @memset(self.host_moe, false);
        const free = self.be.freeMiB() << 20;
        // KV, recurrent state and activations are already allocated; this covers what the
        // first forward allocates (attention scratch, the q8 staging of the GEMMs).
        const headroom: u64 = 512 << 20;
        var placed: usize = 0;
        var l = self.lm.layers.len;
        while (true) {
            var need: usize = 0;
            try self.eachWeight(&need, countMissing);
            if (need + headroom <= free and placed >= min) return placed;
            // The next MoE block from the end goes to the host.
            while (l > 0 and self.lm.layers[l - 1] != .moe) l -= 1;
            if (l == 0) {
                std.log.err("nemotron_h needs {d:.1} GB of VRAM with every expert on the host and the GPU has {d:.1} GB free", .{ @as(f64, @floatFromInt(need + headroom)) / 1e9, @as(f64, @floatFromInt(free)) / 1e9 });
                return error.DeviceOutOfMemory;
            }
            l -= 1;
            self.host_moe[l] = true;
            placed += 1;
        }
    }

    fn hostOverride() usize {
        const raw = std.c.getenv("TP_NEMOTRON_HOST_MOE") orelse return 0;
        return std.fmt.parseInt(usize, std.mem.span(raw), 10) catch 0;
    }

    /// Free the device copy of every weight `warmWeights` placed, returning the VRAM.
    pub fn releaseWeights(self: *CudaLM) void {
        var n: usize = 0;
        self.eachWeight(&n, evict1) catch {};
    }

    fn evict1(b: *Backend, w: []const u8, total: *usize) !void {
        b.evictWeightRange(w);
        total.* += w.len;
    }

    fn countMissing(b: *Backend, w: []const u8, total: *usize) !void {
        if (!b.resident(w)) total.* += w.len;
    }

    fn upload1(b: *Backend, w: []const u8, total: *usize) !void {
        if (b.resident(w)) return;
        _ = try b.residentWeight(w);
        total.* += w.len;
    }

    /// Upload what `makeRoom` gave back, keeping the placement `warmWeights` chose.
    pub fn restore(self: *CudaLM) !void {
        var n: usize = 0;
        try self.eachWeight(&n, upload1);
    }

    /// Give back the expert banks of the last device-resident MoE blocks until `bytes`
    /// of VRAM are free, or none is left. Returns how many blocks gave theirs back.
    pub fn makeRoom(self: *CudaLM, bytes: u64) usize {
        var freed: usize = 0;
        var l = self.lm.layers.len;
        while (self.be.freeMiB() << 20 < bytes and l > 0) {
            l -= 1;
            const e = switch (self.lm.layers[l]) {
                .moe => |e| e,
                else => continue,
            };
            if (self.host_moe[l] or !self.be.resident(bankBytes(e.up) catch unreachable)) continue;
            self.evictBank(e);
            freed += 1;
        }
        return freed;
    }

    fn evictBank(self: *CudaLM, e: nemotron_h.Moe) void {
        self.be.evictWeightRange(bankBytes(e.up) catch unreachable);
        self.be.evictWeightRange(bankBytes(e.down) catch unreachable);
    }

    /// `visit` on every weight the device forward reads, each expert bank as one range.
    fn eachWeight(self: *CudaLM, total: *usize, comptime visit: fn (*Backend, []const u8, *usize) anyerror!void) !void {
        const be = self.be;
        try visit(be, self.lm.head.bytes, total);
        for (self.lm.layers, self.host_moe) |layer, host| switch (layer) {
            .mamba => |m| {
                try visit(be, m.in.bytes, total);
                try visit(be, m.out.bytes, total);
            },
            .attn => |a| {
                inline for (.{ "q", "k", "v", "o" }) |name| try visit(be, @field(a, name).bytes, total);
            },
            .moe => |e| {
                try visit(be, e.router.bytes, total);
                try visit(be, e.shared_up.bytes, total);
                try visit(be, e.shared_down.bytes, total);
                if (!host) {
                    try visit(be, try bankBytes(e.up), total);
                    try visit(be, try bankBytes(e.down), total);
                }
            },
        };
    }

    pub fn cached(self: *const CudaLM) usize {
        return self.len;
    }
    pub fn remaining(self: *const CudaLM) usize {
        return self.capacity - self.len;
    }
    pub fn capacityMax(self: *const CudaLM) usize {
        return self.capacity;
    }
    pub fn vocab(self: *const CudaLM) usize {
        return self.cfg.vocab;
    }

    pub fn resetCache(self: *CudaLM) !void {
        self.len = 0;
        for (self.conv_state) |b| try self.be.tensorZero(b, b.size);
        for (self.ssm_state) |b| try self.be.tensorZero(b, b.size);
    }

    /// Forward `ids` and write the logits of the last one.
    pub fn step(self: *CudaLM, io: std.Io, ids: []const u32, logits: []f32) !void {
        try self.stepRows(io, ids, logits, 0);
    }

    /// `step` writing only the logits of vocabulary rows [row0, row0 + logits.len).
    pub fn stepRows(self: *CudaLM, _: std.Io, ids: []const u32, logits: []f32, row0: usize) !void {
        try kvmod.checkRoom(self.remaining(), ids.len);
        var off: usize = 0;
        while (off < ids.len) {
            const n = @min(chunk_rows, ids.len - off);
            try self.chunk(ids[off..][0..n], if (off + n == ids.len) logits else null, row0);
            off += n;
        }
    }

    /// Forward `ids` without the head.
    pub fn prefill(self: *CudaLM, ids: []const u32) !void {
        try kvmod.checkRoom(self.remaining(), ids.len);
        var it = bnd.chunks(ids.len, chunk_rows);
        while (try it.next(self)) |c| try self.chunk(ids[c.start..][0..c.len], null, 0);
    }

    fn chunk(self: *CudaLM, ids: []const u32, logits: ?[]f32, row0: usize) !void {
        const c = self.cfg;
        const b = &self.bufs;
        const n = ids.len;
        const x = self.host_x[0 .. n * c.hidden];
        try qwen3.embedTokens(self.lm.embed, ids, x);
        try self.be.tensorUpload(b.x.slice(0, x.len * 4), std.mem.sliceAsBytes(x));
        var d: Dev = .{ .s = self, .cfg = c, .lm = self.lm, .bufs = b };
        try nemotron_h_dev.forward(&d, n);
        if (logits) |out| {
            std.debug.assert(row0 + out.len <= c.vocab);
            const head = self.lm.head;
            try self.be.groupRmsNorm(b.x.slice((n - 1) * c.hidden * 4, c.hidden * 4), b.normed, self.final_norm, 1, c.hidden, 1, c.rms_eps);
            // Rows of the head from its cached whole weight, by the kernel the whole head
            // takes, so each logit is the one a full step writes.
            if (out.len < c.vocab and lin_cuda.routeOn(self.be, self.lin_plan, head, 1) == .gemv_q) {
                try self.be.opGemvQuantRows(head.dtype, b.logits, b.normed, head.bytes, head.scale, row0, out.len, c.hidden);
                try self.be.tensorDownload(b.logits.slice(0, out.len * 4), std.mem.sliceAsBytes(out));
            } else {
                try lin_cuda.linear(self.be, self.lin_plan, b.logits, b.normed, 1, head, null);
                try self.be.tensorDownload(b.logits.slice(row0 * 4, out.len * 4), std.mem.sliceAsBytes(out));
            }
        }
        self.len += n;
    }

    /// A host block's routed experts: the normed rows down, `moe.forward` on the CPU,
    /// the result up into `y`.
    fn cpuExperts(self: *CudaLM, el: *const nemotron_h.Moe, n: usize) !void {
        const c = self.cfg;
        const h = &self.cpu.?;
        const b = &self.bufs;
        const used = c.n_experts_used;
        const x = h.x[0 .. n * c.hidden];
        try self.be.tensorDownload(b.normed.slice(0, x.len * 4), std.mem.sliceAsBytes(x));
        const logits = h.logits[0 .. n * c.n_experts];
        try ops.matmul.matmul(self.io, self.gpa, logits, x, n, el.router, null);
        const sel = h.selected[0 .. n * used];
        const wts = h.weights[0 .. n * used];
        moe.route(c.routing, logits, el.bias, n, c.n_experts, used, sel, wts);
        const y = h.y[0 .. n * c.hidden];
        try moe.forward(self.io, self.gpa, el.bank(), x, n, used, sel, wts, y, &h.scratch);
        try self.be.tensorUpload(b.y.slice(0, y.len * 4), std.mem.sliceAsBytes(y));
    }

    fn attend(self: *CudaLM, slot: usize, n: usize) !void {
        const c = self.cfg;
        const b = &self.bufs;
        const pos0 = self.len;
        const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim)));
        if (n >= tc_attn_min) {
            try self.be.opAttnTCCausal(b.q, self.kv_k[slot], self.kv_v[slot], b.attn, n, pos0 + n, c.n_heads, c.n_kv_heads, c.head_dim, scale, pos0);
            return;
        }
        const splits: usize = if (n == 1) 32 else if (n < 32) 8 else 1;
        try self.be.opAttnDecode(b.q, self.kv_k[slot], self.kv_v[slot], b.attn, b.attn_scratch, pos0 + 1, n, c.n_heads, c.n_kv_heads, c.head_dim, splits, scale, 0, 0, false, .f32);
    }
};

/// Batches this long attend through the tensor-core path; the split kernel is scalar.
const tc_attn_min = 64;

/// `nemotron_h_dev`'s adapter.
const Dev = struct {
    s: *CudaLM,
    cfg: *const Config,
    lm: *const nemotron_h.Model,
    bufs: *Bufs,

    pub fn norm(d: *Dev, l: usize, n: usize) !void {
        const b = d.bufs;
        try d.s.be.groupRmsNorm(b.x.slice(0, n * d.cfg.hidden * 4), b.normed, d.s.layer_dev[l].norm, n, d.cfg.hidden, 1, d.cfg.rms_eps);
    }
    pub fn linear(d: *Dev, y: Buf, x: Buf, n: usize, w: Weight) !void {
        try lin_cuda.linear(d.s.be, d.s.lin_plan, y, x, n, w, null);
    }
    pub fn view(_: *Dev, buf: Buf, off: usize, len: usize) !Buf {
        return buf.slice(off, len);
    }
    pub fn add(d: *Dev, dst: Buf, src: Buf, n: usize) !void {
        try d.s.be.opAdd(dst, src, n);
    }
    pub fn siluMul(d: *Dev, a: Buf, b: Buf, n: usize) !void {
        try d.s.be.siluMul(a, b, n);
    }
    pub fn relu2(d: *Dev, a: Buf, n: usize) !void {
        try d.s.be.opRelu2(a, n);
    }

    pub fn convStep(d: *Dev, l: usize, row: Buf) !void {
        const c = d.cfg;
        try d.s.be.opMamba2ConvStep(d.s.conv_state[c.slots[l]], row, c.mamba.inner(), d.s.layer_dev[l].conv_wb.?, d.bufs.conv, c.convChannels(), c.conv_kernel);
    }
    pub fn scanStep(d: *Dev, l: usize, row: Buf) !void {
        const c = d.cfg;
        const m = c.mamba;
        try d.s.be.opMamba2Step(d.s.ssm_state[c.slots[l]], d.bufs.conv, row, m.inner() + c.convChannels(), d.s.layer_dev[l].params.?, m.inner(), m.head_dim, m.state, m.heads / m.groups);
    }
    pub fn gatedNorm(d: *Dev, l: usize, z: Buf, out: Buf) !void {
        const c = d.cfg;
        try d.s.be.groupRmsNorm(z, out, d.s.layer_dev[l].ssm_norm.?, 1, c.mamba.inner(), c.mamba.groups, c.rms_eps);
    }

    pub fn storeKv(d: *Dev, l: usize, n: usize) !void {
        const c = d.cfg;
        const slot = c.slots[l];
        const bytes = n * c.kvDim() * 4;
        const at = d.s.len * c.kvDim() * 4;
        try d.s.be.tensorCopy(d.s.kv_k[slot], at, d.bufs.k, 0, bytes);
        try d.s.be.tensorCopy(d.s.kv_v[slot], at, d.bufs.v, 0, bytes);
    }
    pub fn attend(d: *Dev, l: usize, n: usize) !void {
        try d.s.attend(d.cfg.slots[l], n);
    }

    /// The routed experts of `n` rows of `normed` into `y`.
    pub fn experts(d: *Dev, l: usize, el: *const nemotron_h.Moe, n: usize) !void {
        if (d.s.host_moe[l]) return d.s.cpuExperts(el, n);
        const c = d.cfg;
        const b = d.bufs;
        const be = d.s.be;
        const used = c.n_experts_used;
        const ff = c.expert_ff;
        const slots = n * used;
        const lay = RouteLayout.of(slots, ff, c.hidden);
        const up_at = lay.up;
        const down_at = lay.down;
        try d.linear(b.route_logits, b.normed, n, el.router);
        try be.opMoeRoute(b.route_logits, d.s.layer_dev[l].bias.?, b.route, n, c.n_experts, used, c.routing.normalize, c.routing.scale, 0, slots);
        try be.opQuantizeQ81Rows(b.normed, b.q8, n, c.hidden);
        try be.opGemvExperts(el.up[0].dtype, b.route, up_at, b.q8, true, try bankBytes(el.up), el.up[0].scale, ff, c.hidden, slots, used);
        const up = b.route.slice(up_at * 4, slots * ff * 4);
        try be.opRelu2(up, slots * ff);
        try be.opQuantizeQ81Rows(up, b.q8, slots, ff);
        try be.opGemvExperts(el.down[0].dtype, b.route, down_at, b.q8, true, try bankBytes(el.down), el.down[0].scale, c.hidden, ff, slots, 1);
        try be.opMoeCombine(b.y, b.route.slice(down_at * 4, slots * c.hidden * 4), d.s.iota, b.route.slice(slots * 4, slots * 4), n, used, c.hidden);
    }
};

/// Host buffers for the blocks whose routed experts run on the CPU.
const HostMoe = struct {
    x: []f32,
    logits: []f32,
    selected: []usize,
    weights: []f32,
    y: []f32,
    scratch: moe.Scratch,

    fn init(gpa: std.mem.Allocator, c: *const Config) !HostMoe {
        const used = c.n_experts_used;
        var h: HostMoe = undefined;
        h.scratch = try moe.Scratch.init(gpa, .{ .seq = chunk_rows, .used = used, .experts = c.n_experts, .hidden = c.hidden, .inner = c.expert_ff, .out = c.hidden });
        errdefer h.scratch.deinit(gpa);
        h.x = try gpa.alloc(f32, chunk_rows * c.hidden);
        errdefer gpa.free(h.x);
        h.logits = try gpa.alloc(f32, chunk_rows * c.n_experts);
        errdefer gpa.free(h.logits);
        h.selected = try gpa.alloc(usize, chunk_rows * used);
        errdefer gpa.free(h.selected);
        h.weights = try gpa.alloc(f32, chunk_rows * used);
        errdefer gpa.free(h.weights);
        h.y = try gpa.alloc(f32, chunk_rows * c.hidden);
        return h;
    }

    fn deinit(self: *HostMoe, gpa: std.mem.Allocator) void {
        gpa.free(self.x);
        gpa.free(self.logits);
        gpa.free(self.selected);
        gpa.free(self.weights);
        gpa.free(self.y);
        self.scratch.deinit(gpa);
    }
};

const Bufs = struct {
    x: Buf,
    normed: Buf,
    y: Buf,
    proj: Buf,
    conv: Buf,
    ssm_y: Buf,
    q: Buf,
    k: Buf,
    v: Buf,
    attn: Buf,
    attn_scratch: Buf,
    route_logits: Buf,
    route: Buf,
    q8: Buf,
    shared: Buf,
    shared_out: Buf,
    logits: Buf,

    const fields = [_][]const u8{ "x", "normed", "y", "proj", "conv", "ssm_y", "q", "k", "v", "attn", "attn_scratch", "route_logits", "route", "q8", "shared", "shared_out", "logits" };

    fn init(be: *Backend, c: *const Config, rows: usize) !Bufs {
        const slots = rows * c.n_experts_used;
        const q8_rows = @max(rows * c.hidden, slots * c.expert_ff) / 32 * 40;
        const sizes = [fields.len]usize{
            rows * c.hidden * 4,
            rows * c.hidden * 4,
            rows * c.hidden * 4,
            rows * c.inProjRows() * 4,
            c.convChannels() * 4,
            rows * c.mamba.inner() * 4,
            rows * c.qDim() * 4,
            rows * c.kvDim() * 4,
            rows * c.kvDim() * 4,
            rows * c.qDim() * 4,
            @max(32 * 8, rows) * c.n_heads * (c.head_dim + 4) * 4,
            rows * c.n_experts * 4,
            RouteLayout.of(slots, c.expert_ff, c.hidden).words * 4,
            q8_rows,
            rows * c.shared_ff * 4,
            rows * c.hidden * 4,
            c.vocab * 4,
        };
        var self: Bufs = undefined;
        var made: usize = 0;
        errdefer inline for (fields, 0..) |name, i| if (i < made) be.tensorDestroy(&@field(self, name));
        inline for (fields, sizes) |name, size| {
            @field(self, name) = try be.tensorCreate(size);
            made += 1;
        }
        return self;
    }

    fn deinit(self: *Bufs, be: *Backend) void {
        inline for (fields) |name| be.tensorDestroy(&@field(self, name));
        self.* = undefined;
    }
};

const ssm = @import("ssm.zig");

fn randomFill(r: std.Random, xs: []f32, scale: f32) void {
    for (xs) |*v| v.* = r.floatNorm(f32) * scale;
}

test "the Mamba2 conv and scan kernels step as ssm.zig does, token after token" {
    const gpa = std.testing.allocator;
    const be = try test_device.cudaBackend(gpa);
    defer be.deinit();
    const m: ssm.Mamba2 = .{ .heads = 8, .head_dim = 16, .groups = 2, .state = 32 };
    const inner = m.inner();
    const ch = inner + 2 * m.groups * m.state;
    const taps = 4;
    const rows = inner + ch + m.heads;
    const tokens = 6;
    var prng = std.Random.DefaultPrng.init(21);
    const r = prng.random();

    const proj = try gpa.alloc(f32, tokens * rows);
    defer gpa.free(proj);
    randomFill(r, proj, 1);
    const w = try gpa.alloc(f32, ch * taps + ch);
    defer gpa.free(w);
    randomFill(r, w, 0.5);
    var params: [3 * 8]f32 = undefined;
    randomFill(r, &params, 0.5);
    for (params[8..16]) |*a| a.* = -@abs(a.*) - 0.1;

    const conv_st = try gpa.alloc(f32, ch * (taps - 1));
    defer gpa.free(conv_st);
    @memset(conv_st, 0);
    const s = try gpa.alloc(f32, m.stateLen());
    defer gpa.free(s);
    @memset(s, 0);
    const conv = try gpa.alloc(f32, ch);
    defer gpa.free(conv);
    const got = try gpa.alloc(f32, ch);
    defer gpa.free(got);

    var d_proj = try be.tensorCreate(proj.len * 4);
    defer be.tensorDestroy(&d_proj);
    try be.tensorUpload(d_proj, std.mem.sliceAsBytes(proj));
    var d_w = try upload(be, &.{w});
    defer be.tensorDestroy(&d_w);
    var d_params = try upload(be, &.{&params});
    defer be.tensorDestroy(&d_params);
    var d_conv_st = try be.tensorCreate(conv_st.len * 4);
    defer be.tensorDestroy(&d_conv_st);
    try be.tensorZero(d_conv_st, d_conv_st.size);
    var d_s = try be.tensorCreate(s.len * 4);
    defer be.tensorDestroy(&d_s);
    try be.tensorZero(d_s, d_s.size);
    var d_conv = try be.tensorCreate(ch * 4);
    defer be.tensorDestroy(&d_conv);

    for (0..tokens) |t| {
        const row = proj[t * rows ..][0..rows];
        ssm.convStep(conv_st, w[0 .. ch * taps], w[ch * taps ..], row[inner..][0..ch], conv, ch, taps);
        ssm.mamba2Step(m, s, conv[0..inner], conv[inner..][0 .. m.groups * m.state], conv[inner + m.groups * m.state ..][0 .. m.groups * m.state], row[inner + ch ..][0..m.heads], params[0..8], params[8..16], params[16..24], conv[0..inner]);

        const d_row = d_proj.slice(t * rows * 4, rows * 4);
        try be.opMamba2ConvStep(d_conv_st, d_row, inner, d_w, d_conv, ch, taps);
        try be.opMamba2Step(d_s, d_conv, d_row, inner + ch, d_params, inner, m.head_dim, m.state, m.heads / m.groups);
        try be.tensorDownload(d_conv, std.mem.sliceAsBytes(got));
        for (conv, got, 0..) |want, have, i| {
            errdefer std.debug.print("token {d} element {d}: device {d} cpu {d}\n", .{ t, i, have, want });
            try std.testing.expectApproxEqAbs(want, have, 2e-5 * @max(1, @abs(want)));
        }
    }
}

test "the routed experts match moe.forward, exactly with f32 activations and to rounding with q8" {
    const gpa = std.testing.allocator;
    const be = try test_device.cudaBackend(gpa);
    defer be.deinit();
    const quants = @import("tp_core").quants;
    const hidden = 256;
    const ff = 128;
    const experts = 8;
    const used = 3;
    const seq = 5;
    const slots = seq * used;
    var prng = std.Random.DefaultPrng.init(5);
    const r = prng.random();

    // q5_0 banks, one contiguous tensor each, as a GGUF stores them.
    const Bank = struct {
        bytes: []u8,
        ws: []Weight,
        fn make(a: std.mem.Allocator, rr: std.Random, n: usize, rows: usize, cols: usize) !@This() {
            const per = @as(@FieldType(Weight, "dtype"), .q5_0).storageBytes(rows * cols);
            const bytes = try a.alloc(u8, n * per);
            const f = try a.alloc(f32, rows * cols);
            defer a.free(f);
            const ws = try a.alloc(Weight, n);
            for (ws, 0..) |*w, i| {
                randomFill(rr, f, 0.05);
                _ = try quants.quantizeChunk(.q5_0, f, bytes[i * per ..][0..per], rows, cols, null);
                w.* = Weight.init(bytes[i * per ..][0..per], .q5_0, rows, cols);
            }
            return .{ .bytes = bytes, .ws = ws };
        }
        fn free(self: @This(), a: std.mem.Allocator) void {
            a.free(self.bytes);
            a.free(self.ws);
        }
    };
    const up = Bank.make(gpa, r, experts, ff, hidden) catch |err| switch (err) {
        error.QuantBackendUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer up.free(gpa);
    const down = try Bank.make(gpa, r, experts, hidden, ff);
    defer down.free(gpa);

    var x: [seq * hidden]f32 = undefined;
    randomFill(r, &x, 1);
    var logits: [seq * experts]f32 = undefined;
    randomFill(r, &logits, 1);
    var bias: [experts]f32 = undefined;
    randomFill(r, &bias, 0.3);
    const routing: moe.Routing = .{ .gating = .sigmoid, .normalize = true, .scale = 2.5 };

    // CPU: exact activations, so the reference has no activation quantization.
    var sel: [slots]usize = undefined;
    var wts: [slots]f32 = undefined;
    var cpu_logits = logits;
    moe.route(routing, &cpu_logits, &bias, seq, experts, used, &sel, &wts);
    var s = try moe.Scratch.init(gpa, .{ .seq = seq, .used = used, .experts = experts, .hidden = hidden, .inner = ff, .out = hidden });
    defer s.deinit(gpa);
    var want: [seq * hidden]f32 = undefined;
    const saved = ops.matmul.exact_activations;
    ops.matmul.exact_activations = true;
    defer ops.matmul.exact_activations = saved;
    try moe.forward(std.testing.io, gpa, .{ .act = .relu2, .up = up.ws, .down = down.ws }, &x, seq, used, &sel, &wts, &want, &s);

    var d_x = try upload(be, &.{&x});
    defer be.tensorDestroy(&d_x);
    var d_logits = try upload(be, &.{&logits});
    defer be.tensorDestroy(&d_logits);
    var d_bias = try upload(be, &.{&bias});
    defer be.tensorDestroy(&d_bias);
    const lay = RouteLayout.of(slots, ff, hidden);
    const up_at = lay.up;
    const down_at = lay.down;
    var d_route = try be.tensorCreate(lay.words * 4);
    defer be.tensorDestroy(&d_route);
    var d_q8 = try be.tensorCreate(@max(seq * hidden, slots * ff) / 32 * 40);
    defer be.tensorDestroy(&d_q8);
    var d_y = try be.tensorCreate(seq * hidden * 4);
    defer be.tensorDestroy(&d_y);
    var iota: [slots]u32 = undefined;
    for (&iota, 0..) |*v, i| v.* = @intCast(i);
    var d_iota = try be.tensorCreate(slots * 4);
    defer be.tensorDestroy(&d_iota);
    try be.tensorUpload(d_iota, std.mem.sliceAsBytes(&iota));

    try be.opMoeRoute(d_logits, d_bias, d_route, seq, experts, used, true, 2.5, 0, slots);
    var dev_ids: [slots]u32 = undefined;
    try be.tensorDownload(d_route.slice(0, slots * 4), std.mem.sliceAsBytes(&dev_ids));
    for (sel, dev_ids) |a, b| try std.testing.expectEqual(@as(u32, @intCast(a)), b);

    for ([_]bool{ false, true }) |q8| {
        const xin = if (q8) blk: {
            try be.opQuantizeQ81Rows(d_x, d_q8, seq, hidden);
            break :blk d_q8;
        } else d_x;
        try be.opGemvExperts(.q5_0, d_route, up_at, xin, q8, bankBytes(up.ws) catch unreachable, 1, ff, hidden, slots, used);
        const d_up = d_route.slice(up_at * 4, slots * ff * 4);
        try be.opRelu2(d_up, slots * ff);
        const din = if (q8) blk: {
            try be.opQuantizeQ81Rows(d_up, d_q8, slots, ff);
            break :blk d_q8;
        } else d_up;
        try be.opGemvExperts(.q5_0, d_route, down_at, din, q8, bankBytes(down.ws) catch unreachable, 1, hidden, ff, slots, 1);
        try be.opMoeCombine(d_y, d_route.slice(down_at * 4, slots * hidden * 4), d_iota, d_route.slice(slots * 4, slots * 4), seq, used, hidden);
        var got: [seq * hidden]f32 = undefined;
        try be.tensorDownload(d_y, std.mem.sliceAsBytes(&got));
        var scale: f32 = 0;
        for (want) |v| scale = @max(scale, @abs(v));
        // f32: the same products in another order. q8: two int8 activations per output.
        const tol: f32 = if (q8) 3e-2 else 1e-5;
        for (want, got, 0..) |a, b, i| {
            errdefer std.debug.print("q8={} [{d}]: device {d} cpu {d} (max |y| {d})\n", .{ q8, i, b, a, scale });
            try std.testing.expectApproxEqAbs(a, b, tol * scale);
        }
    }
}
