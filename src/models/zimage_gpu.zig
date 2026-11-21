//! GPU-resident Z-Image (`NextDiT`) forward on Vulkan: the two `noise_refiner`
//! blocks and the whole 30-block trunk run on the device, with the small paths kept on
//! the host exactly as `dit_gpu` keeps krea2's.
//!
//! Host-side, because none of it depends on the timestep or is worth a kernel: the
//! caption half (`cap_embedder`, the pad and both `context_refiner` blocks, all built
//! with `modulation=False`, so it is computed once per image rather than per step); the
//! timestep MLP and every block's AdaLN linear, precomputed for the whole schedule at
//! `Session.init`; patchify and the final layer.
//!
//! Two mappings that are not obvious. Z-Image's modulation has no shift, and the device
//! `modulate` kernel computes `(1 + c[scale_off]) * x + c[shift_off]`, so
//! `zimage.modulationTable` appends one zero block and `shift_off` points at it: exactly
//! equal, and both backends read the same table. The gates are tanh'd on the host inside
//! that same table, which costs nothing at one `dim`-wide vector per block per step and
//! saves a kernel.
//!
//! The fused `qkv` weight is split into three zero-copy row views rather than
//! de-interleaved after one wide GEMM, so three GEMMs write straight into contiguous
//! q/k/v buffers. The device weight cache keys on the host pointer, so the three views
//! cache separately, but it also means the whole fused tensor must never be uploaded as
//! well: part 0 shares its pointer.
//!
//! Attention runs the tensor-core scores/PV pipeline. That is a REQUIREMENT, not an
//! optimization: `attn_full` is one thread per (query, head) looping every key, so
//! anything above ~768px trips the GPU watchdog and fails with `error_device_lost`
//! rather than merely running slowly. `attn_full` stays behind `force_attn_full` as the
//! reference the device test compares against. No head padding is needed, head_dim is
//! exactly the 128 `coopmat.buildGemmAttnOut` tiles, and every GEMM width is a
//! multiple of 128.

const std = @import("std");
const test_device = @import("tp_gpu").test_device;
const build_options = @import("build_options");
const zimage = @import("zimage.zig");
const zimage_dev = @import("zimage_dev.zig");
const cfg_lanes = @import("cfg_lanes.zig");
const dev_trace = @import("dev_trace.zig");
const lin = @import("lin.zig");
const lin_gpu = @import("lin_gpu.zig");
const attn_gpu = @import("attn_gpu.zig");
const gpu = @import("tp_gpu").context;
const ops = @import("tp_ops");

const DiT = zimage.DiT;
const File = @This();
const Buf = gpu.DeviceBuffer;
const Weight = ops.matmul.Weight;

/// Force the correctness-first `attn_full` path even where the tensor-core scores
/// pipeline exists. For A/B and for reproducing a mismatch; the device test runs both.
pub var force_attn_full: bool = false;


/// Per-image cache: everything constant across sampling steps.
pub const Session = struct {
    cfg: zimage.Config,
    lat_h: usize,
    lat_w: usize,
    cap_padded: usize,
    n_img: usize,
    img_padded: usize,
    /// `cap_padded + img_padded`, the joint sequence the trunk runs on.
    seq: usize,

    /// The refined caption half, `[cap_padded][dim]`, uploaded once.
    cap_d: Buf,
    /// The learned image pad token, `[dim]`, uploaded once.
    x_pad_d: Buf,
    /// Interleaved-RoPE table for the JOINT sequence: `cos` then `sin`,
    /// `seq * half` each.
    freqs_d: Buf,
    /// The image half's own table, i.e. the same positions the image tokens hold in
    /// the joint sequence. A separate upload rather than an offset into
    /// `freqs_d`, because `opElt` binds whole buffers: the `noise_refiner` runs on
    /// the image tokens alone and its `rope_inter` needs row 0 of its table to be the
    /// image's first position, not the caption's.
    img_freqs_d: Buf,

    /// The schedule this session precomputed for, and the per-sigma modulation
    /// tables + final-layer scales. Indexed by `tv`.
    sigmas: []f32,
    /// `[sigmas.len][modulatedBlocks * 4 * dim + dim]`, host-side; uploaded per step.
    mods: []f32,
    /// `[sigmas.len][dim]`.
    finals: []f32,
    mod_stride: usize,
    /// Every block linear's dispatch, and what it decided for this checkpoint.
    lin: lin_gpu.Lin,
    lin_plan: lin_gpu.Plan,

    pub fn init(
        gpa: std.mem.Allocator,
        io: std.Io,
        ctx: *gpu.Context,
        model: *const DiT,
        lat_h: usize,
        lat_w: usize,
        cap: []const f32,
        cap_padded: usize,
        sigmas: []const f32,
    ) !Session {
        const cfg = model.cfg;
        std.debug.assert(cap.len == cap_padded * cfg.dim);
        const h = lat_h / cfg.patch;
        const w = lat_w / cfg.patch;
        const n_img = h * w;
        const img_padded = cfg.padded(n_img);
        const seq = cap_padded + img_padded;
        const half = cfg.head_dim / 2;
        var l = try lin_gpu.Lin.init(gpa, ctx, lin_gpu.maxRows(model.device_lins), 0, 0);
        errdefer l.deinit();
        var lp = try lin_gpu.plan(ctx, model.device_lins, lin_use, "zimage_gpu");
        if (model.lora) |st| {
            lp.lora = st;
            try l.presizeLora(st, model.device_lins, std.mem.alignForward(usize, seq, 128));
        }

        var self: Session = .{
            .lin = l,
            .lin_plan = lp,
            .cfg = cfg,
            .lat_h = lat_h,
            .lat_w = lat_w,
            .cap_padded = cap_padded,
            .n_img = n_img,
            .img_padded = img_padded,
            .seq = seq,
            .cap_d = undefined,
            .x_pad_d = undefined,
            .freqs_d = undefined,
            .img_freqs_d = undefined,
            .sigmas = &.{},
            .mods = &.{},
            .finals = &.{},
            .mod_stride = model.modulatedBlocks() * 4 * cfg.dim + cfg.dim,
        };
        var made: usize = 0;
        errdefer {
            const bufs = [_]*Buf{ &self.cap_d, &self.x_pad_d, &self.freqs_d, &self.img_freqs_d };
            for (bufs[0..made]) |b| ctx.tensorDestroy(b);
            if (self.sigmas.len != 0) gpa.free(self.sigmas);
            if (self.mods.len != 0) gpa.free(self.mods);
            if (self.finals.len != 0) gpa.free(self.finals);
        }

        self.cap_d = try ctx.tensorCreate(cap.len * 4);
        made += 1;
        try ctx.tensorUpload(self.cap_d, std.mem.sliceAsBytes(cap));
        self.x_pad_d = try ctx.tensorCreate(cfg.dim * 4);
        made += 1;
        try ctx.tensorUpload(self.x_pad_d, std.mem.sliceAsBytes(model.x_pad_token));

        // Both rope tables, laid out cos-then-sin the way `rope_inter` reads them
        // (`u2 = sin_off` in elements).
        {
            var joint = try model.ropeFreqs(gpa, cap_padded, h, w);
            defer joint.deinit(gpa);
            const flat = try gpa.alloc(f32, 2 * seq * half);
            defer gpa.free(flat);
            @memcpy(flat[0 .. seq * half], joint.cos);
            @memcpy(flat[seq * half ..], joint.sin);
            self.freqs_d = try ctx.tensorCreate(flat.len * 4);
            made += 1;
            try ctx.tensorUpload(self.freqs_d, std.mem.sliceAsBytes(flat));

            const iflat = try gpa.alloc(f32, 2 * img_padded * half);
            defer gpa.free(iflat);
            @memcpy(iflat[0 .. img_padded * half], joint.cos[cap_padded * half ..]);
            @memcpy(iflat[img_padded * half ..], joint.sin[cap_padded * half ..]);
            self.img_freqs_d = try ctx.tensorCreate(iflat.len * 4);
            made += 1;
            try ctx.tensorUpload(self.img_freqs_d, std.mem.sliceAsBytes(iflat));
        }

        // Precompute the whole schedule's modulation, as `dit_gpu` does with its
        // timestep vectors: it is ~2 MB per sigma and turns a per-step CPU GEMV
        // chain into a per-step upload.
        self.sigmas = try gpa.dupe(f32, sigmas);
        self.mods = try gpa.alloc(f32, sigmas.len * self.mod_stride);
        self.finals = try gpa.alloc(f32, sigmas.len * cfg.dim);
        for (sigmas, 0..) |s, i| {
            const adaln = try model.adalnInput(io, gpa, s);
            defer gpa.free(adaln);
            const tbl = try model.modulationTable(io, gpa, adaln);
            defer gpa.free(tbl);
            @memcpy(self.mods[i * self.mod_stride ..][0..self.mod_stride], tbl);
            const fin = try model.finalScale(io, gpa, adaln);
            defer gpa.free(fin);
            @memcpy(self.finals[i * cfg.dim ..][0..cfg.dim], fin);
        }
        return self;
    }

    pub fn deinit(self: *Session, gpa: std.mem.Allocator, ctx: *gpu.Context) void {
        ctx.tensorDestroy(&self.cap_d);
        ctx.tensorDestroy(&self.x_pad_d);
        ctx.tensorDestroy(&self.freqs_d);
        ctx.tensorDestroy(&self.img_freqs_d);
        gpa.free(self.sigmas);
        gpa.free(self.mods);
        gpa.free(self.finals);
        self.lin.deinit();
        self.* = undefined;
    }

    /// The precomputed modulation + final scale for `sigma`, or null when the caller
    /// probed a sigma that is not on the schedule this session was built for (a
    /// teacher-forced measurement); `forward` then recomputes on the fly.
    fn tv(self: *const Session, sigma: f32) ?StepMod {
        for (self.sigmas, 0..) |s, i| {
            if (s == sigma) return .{
                .mods = self.mods[i * self.mod_stride ..][0..self.mod_stride],
                .final = self.finals[i * self.cfg.dim ..][0..self.cfg.dim],
            };
        }
        return null;
    }
};

/// One step's modulation, either from the session's precomputed schedule or built
/// on the fly for an off-schedule sigma. A named type because both producers must
/// agree on it.
const StepMod = struct { mods: []const f32, final: []const f32 };

/// Per-resolution device scratch, shared by both conditioning branches. A lockstep
/// forward adds an `initLane` per session past the first.
pub const Workspace = struct {
    x_d: Buf, // [seq][dim] the joint sequence
    img_d: Buf, // [img_padded][dim] the image half during the refiner stage
    nrm_d: Buf, // [seq][dim] modulated pre-norm
    dlt_d: Buf, // [seq][dim] sublayer output
    q_d: Buf,
    k_d: Buf,
    v_d: Buf,
    attn_d: Buf,
    mg_d: Buf, // [seq][mlp_dim]
    mu_d: Buf,
    mv_d: Buf, // the whole modulation table for this step
    imgin_d: Buf, // [n_img][patchDim] raw patches
    /// Sized for the TRUNK sequence, the longer of the two the forward runs (the
    /// `noise_refiner` sees only the image half); a shorter one batches more heads.
    attn: attn_gpu.Scratch,

    const fields = [_][]const u8{ "x_d", "img_d", "nrm_d", "dlt_d", "q_d", "k_d", "v_d", "attn_d", "mg_d", "mu_d", "mv_d", "imgin_d" };

    /// What a forward carries from one block to the next (`cfg_lanes`): the joint
    /// residual. The refiner's `img_d` is computed once for every lane.
    pub const lane_fields = .{"x_d"};

    const Layout = struct { elems: [fields.len]usize, dts: [fields.len]gpu.Dt, seq: usize };

    fn layout(model: *const DiT, lat_h: usize, lat_w: usize, cap_padded_cap: usize, act: gpu.Dt) Layout {
        const cfg = model.cfg;
        const n_img = (lat_h / cfg.patch) * (lat_w / cfg.patch);
        const img_padded = cfg.padded(n_img);
        const seq = cap_padded_cap + img_padded;
        const seq_pad = std.mem.alignForward(usize, seq, 128);
        return .{
            .seq = seq,
            // The attention block and the sublayer delta stay f32
            // (`zimage_cuda.Workspace.act` says why); each buffer is sized at the dtype
            // it is tagged with.
            .dts = .{ act, act, act, .f32, .f32, .f32, .f32, .f32, act, act, .f32, .f32 },
            .elems = .{
                seq * cfg.dim,
                img_padded * cfg.dim,
                seq * cfg.dim,
                // A GEMM output, and the int8 and fp8 GEMMs store whole 128-row tiles.
                seq_pad * cfg.dim,
                // q/k/v are 128-row PADDED: the f16 conversion writes whole padded
                // rows, and `opAttnOut` writes `rows_pad` of them back into `attn_d`.
                seq_pad * cfg.qDim(),
                seq_pad * cfg.kvDim(),
                seq_pad * cfg.kvDim(),
                seq_pad * cfg.qDim(),
                seq_pad * cfg.mlp_dim,
                seq_pad * cfg.mlp_dim,
                model.modulatedBlocks() * 4 * cfg.dim + cfg.dim,
                n_img * cfg.patchDim(),
            },
        };
    }

    pub fn init(ctx: *gpu.Context, model: *const DiT, lat_h: usize, lat_w: usize, cap_padded_cap: usize, act: gpu.Dt) !Workspace {
        var self = try create(ctx, model, lat_h, lat_w, cap_padded_cap, act, fields);
        errdefer self.deinit(ctx);
        const cfg = model.cfg;
        self.attn = try attn_gpu.Scratch.init(ctx, layout(model, lat_h, lat_w, cap_padded_cap, act).seq, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, attn_gpu.s_bytes_cap);
        return self;
    }

    /// A workspace holding only `lane_fields`: a second session's lane for
    /// `forwardLanes`.
    pub fn initLane(ctx: *gpu.Context, model: *const DiT, lat_h: usize, lat_w: usize, cap_padded_cap: usize, act: gpu.Dt) !Workspace {
        return create(ctx, model, lat_h, lat_w, cap_padded_cap, act, lane_fields);
    }

    /// Device bytes `initLane` takes.
    pub fn laneBytes(model: *const DiT, lat_h: usize, lat_w: usize, cap_padded_cap: usize, act: gpu.Dt) u64 {
        const l = layout(model, lat_h, lat_w, cap_padded_cap, act);
        var total: u64 = 0;
        inline for (fields, l.elems, l.dts) |name, n, dt| {
            inline for (lane_fields) |f| {
                if (comptime std.mem.eql(u8, name, f)) total += n * dt.bytes();
            }
        }
        return total;
    }

    /// A workspace with the buffers in `which` created, every other one and the
    /// attention scratch empty.
    fn create(ctx: *gpu.Context, model: *const DiT, lat_h: usize, lat_w: usize, cap_padded_cap: usize, act: gpu.Dt, comptime which: anytype) !Workspace {
        const l = layout(model, lat_h, lat_w, cap_padded_cap, act);
        var self: Workspace = undefined;
        inline for (fields) |name| @field(self, name) = .none;
        self.attn = .none;
        errdefer self.deinit(ctx);
        inline for (fields, l.elems, l.dts) |name, n, dt| {
            inline for (which) |f| {
                if (comptime std.mem.eql(u8, name, f)) @field(self, name) = try ctx.tensorCreate(n * dt.bytes());
            }
            @field(self, name).dt = dt;
        }
        return self;
    }

    pub fn deinit(self: *Workspace, ctx: *gpu.Context) void {
        inline for (fields) |name| ctx.tensorDestroy(&@field(self, name));
        self.attn.deinit(ctx);
        self.* = undefined;
    }
};

/// What Z-Image's linears run under: its activations pass f16's range, so every route
/// that narrows one stages it in bf16 or not at all.
const lin_use: lin_gpu.Use = .{ .blockq = .auto, .act16 = .bf16 };

/// Whether this context can run every block linear this checkpoint has.
pub fn supported(ctx: *gpu.Context, model: *const DiT) bool {
    if (model.layers.len == 0) return false;
    return lin_gpu.runs(ctx, model.device_lins, lin_use, model.lora, "zimage_gpu");
}

/// One denoiser forward. `out`/`x_lat` are planar `[channels][lat_h][lat_w]`.
pub fn forward(
    model: *const DiT,
    ctx: *gpu.Context,
    sess: *Session,
    ws: *Workspace,
    io: std.Io,
    gpa: std.mem.Allocator,
    out: []f32,
    x_lat: []const f32,
    sigma: f32,
    cancel: ?*std.atomic.Value(bool),
) !void {
    return forwardLanes(model, ctx, &.{sess}, ws, &.{}, io, gpa, &.{out}, x_lat, sigma, cancel);
}

/// `forward` for each of `sessions` over the same latent and sigma, block by block in
/// lockstep (`cfg_lanes`); `spare[i]` is an `initLane` workspace for `sessions[i + 1]`.
/// Each `outs[i]` is what `forward` with `sessions[i]` alone writes, bit for bit. The
/// sessions must share a caption length, which places the image rows (`zimage_dev`).
pub fn forwardLanes(
    model: *const DiT,
    ctx: *gpu.Context,
    sessions: []const *Session,
    ws: *Workspace,
    spare: []Workspace,
    io: std.Io,
    gpa: std.mem.Allocator,
    outs: []const []f32,
    x_lat: []const f32,
    sigma: f32,
    cancel: ?*std.atomic.Value(bool),
) !void {
    std.debug.assert(sessions.len == outs.len and sessions.len <= cfg_lanes.max_lanes and spare.len + 1 >= sessions.len);
    const cfg = model.cfg;
    const dim = cfg.dim;
    const s0 = sessions[0];
    std.debug.assert(x_lat.len == cfg.channels * s0.lat_h * s0.lat_w);
    for (sessions, outs) |sess, out| {
        std.debug.assert(out.len == x_lat.len);
        std.debug.assert(sess.lat_h == s0.lat_h and sess.lat_w == s0.lat_w);
        if (sess.cap_padded != s0.cap_padded) return error.CondLengthMismatch;
    }

    // The step's modulation, from the precomputed schedule where possible; every session
    // holds the same one.
    var owned_mods: ?[]f32 = null;
    var owned_final: ?[]f32 = null;
    defer if (owned_mods) |b| gpa.free(b);
    defer if (owned_final) |b| gpa.free(b);
    const step = s0.tv(sigma) orelse blk: {
        const adaln = try model.adalnInput(io, gpa, sigma);
        defer gpa.free(adaln);
        owned_mods = try model.modulationTable(io, gpa, adaln);
        owned_final = try model.finalScale(io, gpa, adaln);
        break :blk StepMod{ .mods = owned_mods.?, .final = owned_final.? };
    };
    const patches = try zimage.patchify(gpa, cfg, x_lat, s0.lat_h, s0.lat_w);
    defer gpa.free(patches);
    try ctx.tensorUpload(ws.mv_d, std.mem.sliceAsBytes(step.mods));
    try ctx.tensorUpload(ws.imgin_d, std.mem.sliceAsBytes(patches));
    for (sessions) |sess| try lin_gpu.presize(ctx, sess.lin_plan, model.device_lins);

    var ds: [cfg_lanes.max_lanes]Dev = undefined;
    for (sessions, ds[0..sessions.len]) |sess, *d| d.* = .{
        .model = model,
        .ctx = ctx,
        .sess = sess,
        .ws = ws,
        .geom = .{ .n_img = sess.n_img, .img_padded = sess.img_padded, .seq = sess.seq },
        .zero_off = @intCast(model.zeroShiftOffset()),
    };
    var ls: cfg_lanes.Lanes(Dev, Workspace) = .{ .ds = ds[0..sessions.len], .ws = ws, .spare = spare };
    defer ls.select(0);

    try ctx.beginBatch();
    errdefer if (ctx.batching) ctx.abortBatch();
    try zimage_dev.body(&ls, model, cancel);
    try ctx.endBatch();

    const img_rows = try gpa.alloc(f32, s0.n_img * dim);
    defer gpa.free(img_rows);
    const final = try gpa.alloc(f32, s0.n_img * cfg.patchDim());
    defer gpa.free(final);
    for (sessions, outs, 0..) |sess, out, i| {
        ls.select(i);
        // A 16-bit stream that overflowed can leave the output finite (`allFinite`).
        if (ws.x_d.dt != .f32 and !try ctx.allFinite(ws.x_d, sess.seq * dim)) return error.NonFiniteActivation;
        try ctx.downloadF32At(ws.x_d, sess.cap_padded * dim, img_rows);
        try model.finalLayer(io, gpa, final, img_rows, step.final, sess.n_img);
        zimage.unpatchify(cfg, out, final, sess.lat_h, sess.lat_w);
    }
}

/// `zimage_dev`'s ops on this backend.
const Dev = struct {
    model: *const DiT,
    ctx: *gpu.Context,
    sess: *Session,
    ws: *Workspace,
    geom: struct { n_img: usize, img_padded: usize, seq: usize },
    /// The modulation table's trailing ZERO block: Z-Image's modulation has no shift,
    /// and this is how the shared `modulate` kernel expresses that.
    zero_off: u32,

    /// `x_embedder` (the one weight the loader materializes to f32, so it takes the f32
    /// arm), then the learned pad token broadcast into the tail rows.
    pub fn embed(d: Dev) !void {
        const dim = d.model.cfg.dim;
        try d.sess.lin.linearAt(d.sess.lin_plan, d.ws.img_d, 0, d.ws.imgin_d, 0, d.sess.n_img, d.model.x_embedder.w, d.model.x_embedder.b);
        for (d.sess.n_img..d.sess.img_padded) |r| {
            try d.ctx.opElt(gpu.eltCopy(.f32, d.ws.img_d.dt), d.sess.x_pad_d, d.ws.img_d, null, null, .{ .u0 = @intCast(dim), .u2 = @intCast(r * dim), .u3 = 0 }, dim, 1, 1);
        }
    }

    pub fn blockBegin(_: Dev, _: zimage_dev.Stage, _: usize) !void {}

    /// The caption rows, then the image rows, into the joint sequence.
    pub fn join(d: Dev) !void {
        const dim = d.model.cfg.dim;
        const cap = d.sess.cap_padded * dim;
        const img = d.sess.img_padded * dim;
        try d.ctx.opElt(gpu.eltCopy(.f32, d.ws.x_d.dt), d.sess.cap_d, d.ws.x_d, null, null, .{ .u0 = @intCast(cap), .u2 = 0, .u3 = 0 }, cap, 1, 1);
        try d.ctx.opElt(gpu.eltCopy(d.ws.img_d.dt, d.ws.x_d.dt), d.ws.img_d, d.ws.x_d, null, null, .{ .u0 = @intCast(img), .u2 = @intCast(cap), .u3 = 0 }, img, 1, 1);
    }

    /// DIAGNOSTIC (`TP_ZIMAGE_TRACE`), as `zimage_cuda`'s: a download per call.
    pub fn trace(d: Dev, what: []const u8, i: usize, buf: Buf, elems: usize) void {
        if (!dev_trace.on("TP_ZIMAGE_TRACE")) return;
        const host = d.ctx.gpa.alloc(f32, elems) catch return;
        defer d.ctx.gpa.free(host);
        d.ctx.downloadF32At(buf, 0, host) catch return;
        dev_trace.report("zimage-vk", what, i, host);
    }

    /// The norm, then the modulation's scale (`1 + scale`, with no shift).
    pub fn modNorm(d: Dev, x: Buf, nrm: Buf, rows: usize, off: usize, norm_w: []const f32) !void {
        const cfg = d.model.cfg;
        try rmsNorm(d.ctx, x, nrm, norm_w, rows, cfg.dim, cfg.norm_eps);
        try d.ctx.opElt(gpu.eltAt("modulate", nrm.dt), nrm, null, d.ws.mv_d, null, .{
            .u0 = @intCast(rows * cfg.dim),
            .u1 = @intCast(cfg.dim),
            .u2 = @intCast(off),
            .u3 = d.zero_off,
        }, rows * cfg.dim, 1, 1);
    }

    pub fn prep(d: Dev, x: Buf, m: usize, cols: usize, group: []const Weight) !lin_gpu.Group {
        return d.sess.lin.prep(d.sess.lin_plan, x, m, cols, group);
    }

    pub fn gemms(d: Dev, g: lin_gpu.Group, ys: []const Buf, group: []const Weight) !void {
        for (ys, group) |y, w| try d.sess.lin.gemm(d.sess.lin_plan, g, y, w, .{});
    }

    pub fn linear(d: Dev, y: Buf, x: Buf, m: usize, w: Weight) !void {
        try d.sess.lin.linear(d.sess.lin_plan, y, 0, x, m, w);
    }

    pub fn qkNormRope(d: Dev, qnorm: []const f32, knorm: []const f32, rows: usize, stage: zimage_dev.Stage) !void {
        const cfg = d.model.cfg;
        const ctx = d.ctx;
        const ws = d.ws;
        const half = cfg.head_dim / 2;
        const freqs = if (stage == .image) d.sess.img_freqs_d else d.sess.freqs_d;
        const sin_off = (if (stage == .image) d.sess.img_padded else d.sess.seq) * half;
        ctx.independent(2);
        inline for (.{ .{ ws.q_d, qnorm, cfg.n_heads }, .{ ws.k_d, knorm, cfg.n_kv_heads } }) |t| {
            try ctx.opNormRope(t[0], t[0], try normBuf(ctx, t[1]), freqs, .{ .rows = rows * t[2], .dim = cfg.head_dim, .heads = t[2], .pairs = half, .sin_off = sin_off, .eps = cfg.qk_eps, .interleaved = true });
        }
    }

    pub fn scale(d: Dev, buf: Buf, n: usize, f: f32) !void {
        if (buf.dt != .f32) return error.UnsupportedDtype;
        try d.ctx.opElt(.scale_f32, buf, buf, null, null, .{ .u0 = @intCast(n), .f0 = f }, n, 1, 1);
    }

    pub fn attention(d: Dev, rows: usize) !void {
        const cfg = d.model.cfg;
        try File.attention(d.ctx, cfg, d.ws, rows, 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.head_dim))));
    }

    pub fn rowNorm(d: Dev, buf: Buf, w: []const f32, rows: usize, eps: f32) !void {
        try rmsNorm(d.ctx, buf, buf, w, rows, d.model.cfg.dim, eps);
    }

    /// The gate was `tanh`'d on the host, inside the table.
    pub fn gatedAdd(d: Dev, x: Buf, t: Buf, rows: usize, off: usize) !void {
        const dim = d.model.cfg.dim;
        const plain = x.dt == t.dt;
        if (!plain and t.dt != .f32) return error.UnsupportedDtype;
        const op = if (plain) gpu.eltAt("gated_add", x.dt) else gpu.eltAt("gated_add_scaled", x.dt);
        try d.ctx.opElt(op, x, t, d.ws.mv_d, null, .{ .u0 = @intCast(rows * dim), .u1 = @intCast(dim), .u2 = @intCast(off), .f0 = 1 }, rows * dim, 1, 1);
    }

    pub fn siluMul(d: Dev, mg: Buf, mu: Buf, n: usize, f: f32) !void {
        if (mg.dt != mu.dt) return error.UnsupportedDtype;
        const op = if (f == 1) gpu.eltAt("silu_mul", mg.dt) else gpu.eltAt("silu_mul_scaled", mg.dt);
        try d.ctx.opElt(op, mg, mu, null, null, .{ .u0 = @intCast(n), .f0 = f }, n, 1, 1);
    }
};

/// Attention over `rows` positions, q/k/v already normed and rope'd in `ws.q_d`/`k_d`/
/// `v_d`, result into `ws.attn_d`. `attn_full` is the reference the device test holds
/// the tensor-core path to (`attn_gpu`).
fn attention(ctx: *gpu.Context, cfg: zimage.Config, ws: *Workspace, rows: usize, scale: f32) !void {
    try attn_gpu.run(ctx, &ws.attn, ws.q_d, ws.k_d, ws.v_d, ws.attn_d, .{
        .rows = rows,
        .heads = cfg.n_heads,
        .kv_heads = cfg.n_kv_heads,
        .hd = cfg.head_dim,
        .scale = scale,
    }, force_attn_full);
}

/// Weighted RMSNorm over `[rows][dim]`, `x -> out` (may alias).
///
/// The SUBGROUP kernel wherever it exists. `Elt.rmsnorm` gives each THREAD a whole
/// row, so a warp's 32 loads land `dim * 4` bytes apart and each is its own sector fetch.
/// Measured at Z-Image's own geometries at 1056x1584 (`vk-norm-bench`):
///
///     Q/K, 205440 x 128:       37 GB/s thread-per-row vs 555 subgroup, 15.2x
///     sandwich, 6848 x 3840:  114 GB/s thread-per-row vs 345 subgroup,  3.0x
///
/// Not bit-identical: the row sum becomes a subgroup tree where it was serial. It is
/// the more accurate of the two, and `ln_mod_sg` next door already reduces that way, but it
/// does move the parity figures, so the gated forward test's bound is the thing to watch.
fn rmsNorm(ctx: *gpu.Context, x: Buf, out: Buf, weights: []const f32, rows: usize, dim: usize, eps: f32) !void {
    const w = try normBuf(ctx, weights);
    try ctx.opRmsNorm(x, out, w, rows, dim, eps);
}

fn normBuf(ctx: *gpu.Context, weights: []const f32) !Buf {
    // smallBuffer caches by pointer; wrap the raw handle for opElt.
    const buf = try ctx.smallBuffer(std.mem.sliceAsBytes(weights));
    return .{ .buf = buf, .mem = .null_handle, .size = 0 };
}

// --- tests ------------------------------------------------------------------
//
// Two tiers. The first two need no device at all and pin the pieces a GPU port
// gets wrong, the weight split and the modulation layout, both of which are pure
// conventions that produce a plausible image when muddled. The device tests below
// them check each kernel against the CPU op it reproduces, then the whole forward
// against `zimage.DiT.predict`.

const testing = std.testing;
const test_gate = @import("../test_gate.zig");
const safetensors = @import("tp_core").safetensors;

fn relL2(want: []const f32, got: []const f32) f64 {
    var num: f64 = 0;
    var den: f64 = 0;
    for (want, got) |e, a| {
        const d = @as(f64, e) - @as(f64, a);
        num += d * d;
        den += @as(f64, e) * e;
    }
    return if (den > 0) @sqrt(num / den) else @sqrt(num);
}

test "the modulation table is laid out the way the device kernels index it" {
    // Three conventions in one buffer, none of which fail loudly:
    //  - the chunk ORDER is `scale_msa, gate_msa, scale_mlp, gate_mlp`;
    //  - the two GATE chunks are already `tanh`'d (the device has no tanh kernel);
    //  - a trailing ZERO block exists, which is what lets the shared `modulate`
    //    kernel, `(1 + c[scale_off]) * x + c[shift_off]`, express Z-Image's
    //    shift-free modulation. A missing zero block would add whatever followed.
    const gpa = testing.allocator;
    const io = testing.io;
    try test_gate.requireIntegration();
    try test_gate.requireModelFile(io, zit_ckpt);

    var ck = try safetensors.SafeTensors.open(gpa, io, zit_ckpt);
    defer ck.deinit();
    var cfg = zimage.z_image;
    cfg.n_layers = 2;
    var model = try DiT.load(gpa, .{ .safetensors = &ck }, cfg);
    defer model.deinit();

    const adaln = try model.adalnInput(io, gpa, 0.75);
    defer gpa.free(adaln);
    const tbl = try model.modulationTable(io, gpa, adaln);
    defer gpa.free(tbl);

    const n = model.modulatedBlocks();
    try testing.expectEqual(@as(usize, 4), n); // 2 noise_refiner + 2 trunk layers
    try testing.expectEqual(n * 4 * cfg.dim + cfg.dim, tbl.len);
    try testing.expectEqual(n * 4 * cfg.dim, model.zeroShiftOffset());
    for (tbl[model.zeroShiftOffset()..]) |v| try testing.expectEqual(@as(f32, 0), v);

    // Every gate is a tanh output, so strictly inside (-1, 1); the scales are not
    // bounded that way, and asserting BOTH is what distinguishes "tanh applied" from
    // "the chunks happen to be small".
    var any_scale_outside = false;
    for (0..n) |b| {
        const blk = tbl[b * 4 * cfg.dim ..][0 .. 4 * cfg.dim];
        for (blk[1 * cfg.dim ..][0..cfg.dim]) |g| try testing.expect(@abs(g) < 1.0);
        for (blk[3 * cfg.dim ..][0..cfg.dim]) |g| try testing.expect(@abs(g) < 1.0);
        for (blk[0..cfg.dim]) |sc| {
            if (@abs(sc) >= 1.0) any_scale_outside = true;
        }
    }
    try testing.expect(any_scale_outside);
}

const zit_ckpt = build_options.model_root ++ "/checkpoints/zit/unstableRevolution_V2Fp16.safetensors";

test "Z-Image gpu attention matches ops.attention at the model's head geometry" {
    // `attn_full` at 30 heads x 128, Z-Image's exact shape, and the one place the
    // GPU path uses a different algorithm (online softmax) from the CPU's two-pass
    // form rather than the same one in a different order.
    const gpa = testing.allocator;
    const io = testing.io;
    try test_gate.requireIntegration();
    const ctx = try test_device.vulkanContext(gpa, io);
    defer ctx.deinit();

    const cfg = zimage.z_image;
    const seq = 96;
    const qd = cfg.qDim();
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.head_dim)));

    var prng = std.Random.DefaultPrng.init(7);
    const rnd = prng.random();
    const q = try gpa.alloc(f32, seq * qd);
    defer gpa.free(q);
    const k = try gpa.alloc(f32, seq * qd);
    defer gpa.free(k);
    const v = try gpa.alloc(f32, seq * qd);
    defer gpa.free(v);
    for ([_][]f32{ q, k, v }) |buf| for (buf) |*x| {
        x.* = rnd.floatNorm(f32);
    };

    const want = try gpa.alloc(f32, seq * qd);
    defer gpa.free(want);
    try ops.attention.attention(io, gpa, want, q, k, v, .{
        .seq_q = seq,
        .seq_kv = seq,
        .n_heads = cfg.n_heads,
        .n_kv_heads = cfg.n_kv_heads,
        .head_dim = cfg.head_dim,
    });

    var q_d = try ctx.tensorCreate(q.len * 4);
    defer ctx.tensorDestroy(&q_d);
    var k_d = try ctx.tensorCreate(k.len * 4);
    defer ctx.tensorDestroy(&k_d);
    var v_d = try ctx.tensorCreate(v.len * 4);
    defer ctx.tensorDestroy(&v_d);
    var o_d = try ctx.tensorCreate(want.len * 4);
    defer ctx.tensorDestroy(&o_d);
    try ctx.tensorUpload(q_d, std.mem.sliceAsBytes(q));
    try ctx.tensorUpload(k_d, std.mem.sliceAsBytes(k));
    try ctx.tensorUpload(v_d, std.mem.sliceAsBytes(v));
    try ctx.opElt(.attn_full, q_d, k_d, v_d, o_d, .{
        .u0 = seq,
        .u1 = @intCast(cfg.n_heads),
        .u2 = @intCast(cfg.n_kv_heads),
        .u3 = @intCast(cfg.head_dim),
        .f0 = scale,
    }, seq * cfg.n_heads, 1, 1);

    const got = try gpa.alloc(f32, want.len);
    defer gpa.free(got);
    try ctx.tensorDownload(o_d, std.mem.sliceAsBytes(got));
    const rel = relL2(want, got);
    errdefer std.debug.print("attn rel L2 {e:.4}\n", .{rel});
    try testing.expect(rel < 1e-5); // measured 4.9e-7
}

test "Z-Image gpu forward matches the CPU forward on a real checkpoint" {
    // The definitive one: same weights, same latent, same conditioning, both
    // forwards. Truncated to 2 trunk layers so it loads in seconds, the loop bound
    // is not what a kernel port gets wrong, the block's shape is.
    const gpa = testing.allocator;
    const io = testing.io;
    try test_gate.requireIntegration();
    try test_gate.requireModelFile(io, zit_ckpt);
    const ctx = try test_device.vulkanContext(gpa, io);
    defer ctx.deinit();

    var ck = try safetensors.SafeTensors.open(gpa, io, zit_ckpt);
    defer ck.deinit();
    var cfg = zimage.z_image;
    cfg.n_layers = 2;
    var model = try DiT.load(gpa, .{ .safetensors = &ck }, cfg);
    defer model.deinit();
    if (!supported(ctx, &model)) return error.SkipZigTest;

    const lat = 16; // 8x8 = 64 image tokens, exactly two pad buckets
    const seq_txt = 20;
    var prng = std.Random.DefaultPrng.init(11);
    const rnd = prng.random();

    const ctxv = try gpa.alloc(f32, seq_txt * cfg.cap_dim);
    defer gpa.free(ctxv);
    for (ctxv) |*v| v.* = rnd.floatNorm(f32);
    const x_lat = try gpa.alloc(f32, cfg.channels * lat * lat);
    defer gpa.free(x_lat);
    for (x_lat) |*v| v.* = rnd.floatNorm(f32);

    const sigma: f32 = 0.75;
    const cap = try model.capTokens(io, gpa, ctxv, seq_txt);
    defer gpa.free(cap);
    const cap_padded = cfg.padded(seq_txt);

    const want = try gpa.alloc(f32, x_lat.len);
    defer gpa.free(want);
    {
        const adaln = try model.adalnInput(io, gpa, sigma);
        defer gpa.free(adaln);
        try model.predict(io, gpa, want, x_lat, lat, lat, cap, cap_padded, adaln, null);
    }

    // Both attention paths, and they must agree with the CPU independently.
    // `attn_full` is the correctness reference but trips the GPU watchdog at
    // production resolutions; the tensor-core scores/PV path is what actually runs.
    // Testing only the fast one would leave the fallback free to rot, and testing only
    // the slow one is what let the watchdog problem reach a render.
    // The f16 arm stores the stream at 16 bits beside buffers that stay f32, which is
    // where a buffer sized at the wrong width shows up.
    const saved = force_attn_full;
    defer force_attn_full = saved;
    const Arm = struct { full: bool, act: gpu.Dt };
    for ([_]Arm{ .{ .full = true, .act = .f32 }, .{ .full = false, .act = .f32 }, .{ .full = false, .act = .f16 } }) |arm| {
        const full = arm.full;
        force_attn_full = full;
        if (!full and !attn_gpu.tensorCores(ctx)) continue; // no scores pipeline here

        var sess = try Session.init(gpa, io, ctx, &model, lat, lat, cap, cap_padded, &.{ sigma, 0 });
        defer sess.deinit(gpa, ctx);
        var ws = try Workspace.init(ctx, &model, lat, lat, cap_padded, arm.act);
        defer ws.deinit(ctx);

        const got = try gpa.alloc(f32, x_lat.len);
        defer gpa.free(got);
        try forward(&model, ctx, &sess, &ws, io, gpa, got, x_lat, sigma, null);

        const rel = relL2(want, got);
        errdefer std.debug.print("zimage gpu forward ({s}, {t}) rel L2 {e:.4}\n", .{ if (full) "attn_full" else "tensor-core", arm.act, rel });
        // The GEMMs run f16 tensor cores against the CPU's f32 accumulation, which is
        // the regime `sd_unet_cuda` already sits in: measured 2.15e-4 with `attn_full`
        // and 2.19e-4 with the tensor-core path, i.e. the attention choice is not
        // what the residual is made of.
        try testing.expect(rel < 1e-3);
    }
}
