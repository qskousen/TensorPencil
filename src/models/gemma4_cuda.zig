//! Gemma 4 text stack on the CUDA backends (cuda / zig-cuda). Mirrors
//! gemma4.zig's CPU forward op-for-op. Prefill runs in 128-row chunks; decode
//! is per-op (no graph capture). Ported from gemma4.zig + the gemma3_cuda
//! structure, including the hybrid CPU/GPU layer split (host-resident layers
//! run gemma4.layerForward against a PerLayerKvCache shadow; dynamic offload
//! migrates layers as the KV grows). Unlike gemma3's uniform linear shadow,
//! the host shadow here keeps the LOCAL layers' ring layout (PerLayerKvCache
//! speaks rings natively), so migrate/promote/checkpoint copies are raw and
//! wholesale, no ring<->linear segment translation.
//!
//! Differences from gemma3_cuda:
//!   - Per-layer attention geometry: LOCAL layers head_dim 256 / 8 KV heads,
//!     GLOBAL layers head_dim 512 / 1 KV head (MQA). Per-layer KV strides;
//!     activation buffers sized for the max (global q/o, local kv).
//!   - Attention score scale is 1.0 (folded into the QK norms), not 1/sqrt(hd).
//!   - GLOBAL layers (head_dim 512) use the generic naive `attn` op (arbitrary
//!     head_dim, full causal); LOCAL layers use opAttnDecode's flash-split
//!     h256 kernel with the sliding-window mask.
//!   - V is RMS-normalized per head_dim with NO weight (a shared ones buffer
//!     through qkNorm); GLOBAL layers have no v_proj, so V reuses the RAW K
//!     projection (copied before k_norm/rope).
//!   - GLOBAL-layer RoPE divides by rope_freqs (proportional RoPE), baked into
//!     the device freqs table at upload.
//!   - Per-layer scalar out_scale (opScale) multiplies the whole layer output.
//!   - Final logits tanh-softcapped + suppress_tokens forced -inf (host-side).

const std = @import("std");
const test_device = @import("tp_gpu").test_device;
const init_defaults = @import("tp_core").init_defaults;
const gemma4 = @import("gemma4.zig");
const lin_cuda = @import("lin_cuda.zig");
const qwen3 = @import("qwen3.zig");
const cuda = @import("tp_gpu").cuda;
const ops = @import("tp_ops");
const kvmod = @import("tp_core").kv_cache;
const sample = @import("tp_core").sample;
const residency = @import("tp_runtime").residency;
const bnd = @import("tp_runtime").boundary;
const seqmod = @import("tp_runtime").seq;
const transformer = @import("transformer.zig");
const transformer_gpu = @import("transformer_gpu.zig");

const Backend = cuda.Backend;
const Buf = cuda.backend.DeviceBuffer;

/// Map the session KV dtype onto the backend's kernel-format tag.
fn kvFmt(dt: kvmod.KvDtype) cuda.backend.KvFmt {
    return switch (dt) {
        .f32 => .f32,
        .f16 => .f16,
        .q8_0 => .q8_0,
    };
}

const Growable = Backend.GrowableTensor;

/// KV chunks per head in the local-layer decode attention split.
const nsplit = 32;
const nsplit_prefill = 8;
/// Rows per batched-prefill chunk (also the activation-buffer height).
// Rows per prefill batch. 256, not 128: the m>1 linear path expands the whole
// weight matrix to f16 per call, so the expansion cost is amortized over the
// chunk. Measured on gemma4 31B Q4_K_M / 3090 over a 3394-token prompt:
// 128 -> 208 tok/s, 256 -> 265, 512 -> 267. 256 captures nearly all of it
// without the larger activation buffers and KV ring 512 would pin.
const prefill_chunk = 256;

// The largest single forward batch (a text chunk or a whole bidirectional
// image block) is `cfg.maxBatch()`, runtime, sized from the vision token
// budget (`cfg.image_budget`), so bigger budgets grow the buffers/ring without
// inflating the default/text-only case. Activation-buffer height rounds it up
// to a multiple of 128 (opMatmulQuant pads output rows to /128).
fn bufRows(cfg: gemma4.Config) usize {
    return std.mem.alignForward(usize, cfg.maxBatch(), 128);
}

/// Activation-buffer height for a session that has not seen an image. A text
/// prefill never batches more than `prefill_chunk`, so this is all a text-only
/// conversation can use, and `ensureBufRows` grows to `bufRows` the first time an
/// image block actually arrives.
///
/// Sizing for the image block up front cost a text-only chat the whole
/// difference: at the `max` vision budget that is a 1152-row buffer set against a
/// 256-row one, ~800 MiB of activation scratch held for a picture nobody sent.
/// Having a tower CONFIGURED is not the same as using it, and the buffers cannot
/// tell the difference at load, which is why this is decided at the image
/// instead.
fn textBufRows() usize {
    return std.mem.alignForward(usize, prefill_chunk, 128);
}

/// Rows a LOCAL (sliding-window) layer's KV ring holds: the window plus one
/// max-batch of slack, so within a single prefill batch (queries span
/// `window + seq - 1` positions) the ring can't alias a still-needed key
/// against a freshly-written one. Fixed for the session (never grows).
/// CEILING for the ring: the window plus the largest batch a session could ever
/// prefill in one pass. Only reached once an image block actually arrives.
fn localRingMax(cfg: gemma4.Config) usize {
    return cfg.sliding_window + cfg.maxBatch();
}

/// Ring size for a session that has not seen an image: the window plus the text
/// prefill chunk, which is the largest batch text alone can produce.
///
/// The slack exists because within ONE batch the queries span
/// `window + seq - 1` positions, so the ring must hold that many rows without
/// aliasing a still-needed key against a freshly-written one. Sizing it for the
/// vision budget regardless cost a text-only conversation the whole difference:
/// against llama.cpp, which uses the identical formula with its `n_ubatch`, ours
/// was 2144 rows to its 1536. With the text chunk it is 1280 -- smaller than
/// llama.cpp's.
fn localRingText(cfg: gemma4.Config) usize {
    return cfg.sliding_window + prefill_chunk;
}

/// Bytes a LOCAL ring commits to cover `rows` positions, for layer `l`.
///
/// Position p lives at ring row `p % ring`, so while `len <= ring` only rows
/// [0, len) are ever addressed: a committed PREFIX is enough and the buffer
/// grows with the conversation, exactly like a GLOBAL layer's. It stops at the
/// ring, past which it wraps and needs all of it.
///
/// These used to commit the whole ring at load. Gemma's pattern makes most
/// layers local, so that is the bulk of the model's K/V allocated up front for a
/// window the conversation has not reached.
fn ringBytes(cfg: gemma4.Config, dt: kvmod.KvDtype, l: usize, ring: usize, rows: usize) usize {
    return dt.sizeBytes(@min(rows, ring) * cfg.kvDim(l));
}

/// Live ring rows for layer `l` at length `len`: what migrate/promote actually
/// need to copy. A position past `len` has never been written, so copying the
/// whole ring moved uninitialized bytes; now that the ring commits lazily those
/// rows may not be mapped at all, which would fault. The host shadow is sized at
/// the full ring either way (`hostShadowCache`), so the destination is always in
/// bounds; it is the device side that shrank.
fn liveRingRows(ring: usize, len: usize) usize {
    return @min(len, ring);
}

/// Kill-switch for the LOCAL-layer sliding-window ring cache (TODO lever 1).
/// When false, every layer reserves full context (pre-ring behaviour), kept
/// for A/B validation that ring output is token-identical.
const enable_local_ring = true;

/// This layer uses the sliding-window ring: a LOCAL layer, ring enabled.
fn usesRing(cfg: gemma4.Config, l: usize) bool {
    return enable_local_ring and !cfg.isGlobal(l);
}

fn nbuf(be: *Backend, weights: []const f32) !Buf {
    return .{ .buf = try be.smallBuffer(std.mem.sliceAsBytes(weights)), .mem = .null_handle, .size = 0 };
}

pub const CudaLM = struct {
    lm: *const gemma4.Model,
    /// What `lin_cuda.plan` decided for this checkpoint, passed to every linear.
    lin_plan: lin_cuda.Plan,
    /// Activation prep shared between projectQKV and projectAttnGate (same input).
    qkv_group: ?lin_cuda.Group = null,
    be: *Backend,
    gpa: std.mem.Allocator,
    cfg: gemma4.Config,
    arena: std.heap.ArenaAllocator,
    capacity: usize,
    initial_capacity: usize,
    max_capacity: usize,
    /// KV-cache element storage type (f32 / f16); selects the attention kernel
    /// variant and the per-element byte stride of k_cache/v_cache.
    kv_dtype: kvmod.KvDtype,
    len: usize,
    /// Rows each LOCAL sliding-window ring holds. Starts at `localRingText` and
    /// grows once, to `localRingMax`, when the first image block arrives
    /// (`growLocalRing`). The ring MODULUS is baked into position addressing
    /// (`p % ring`), so growing it is a remap of every live row, not a resize.
    ring_rows: usize = 0,
    /// Rows the activation buffers are currently allocated for. Starts at the
    /// text prefill chunk and grows once, to `bufRows`, when the first image
    /// block arrives (`ensureBufRows`).
    buf_rows: usize = 0,
    /// Set for the duration of a bidirectional image-block prefill: the
    /// `attention` stepper reads it and lets every query in the batch attend
    /// the whole block forward (llama.cpp marks image spans non-causal).
    bidir_prefill: bool = false,
    /// Rows the RoPE tables currently cover. Grows with `capacity`; the sin
    /// offsets below are derived from it, so the two move together or every
    /// rotation past the old row count reads the wrong half of the buffer.
    rope_rows: usize = 0,
    /// sin-table offsets within each freqs buffer (= rope_rows * half).
    sin_off_global: usize,
    sin_off_local: usize,
    /// Global-layer (theta 1e6 + proportional rope_freqs) and local-layer
    /// (theta 1e4) RoPE tables, cos then sin.
    freqs_global: Buf,
    freqs_local: Buf,
    /// Device ones vector (len head_dim_global), for the weightless V RMS-norm.
    ones: Buf,
    /// The suppress list as ready-made penalty entries: the device suppress
    /// mask reuses the penalize scatter with an infinite presence penalty
    /// (see suppressLogits). Arena-owned; empty when the model has none.
    suppress_pen: []const sample.PenaltyEntry,
    bufs: Bufs,
    /// Per-layer K/V caches (variable stride = kvDim(l)).
    k_cache: []Growable = &.{},
    v_cache: []Growable = &.{},
    /// Io for the host matmuls of a hybrid split's CPU-resident layers; set
    /// by the step entry points, or seeded by the session owner BEFORE the
    /// first forward (tp-gui prefills before any step, and an over-budget
    /// model has host layers from init). null fails the host path closed
    /// (error.SplitIoUnset) instead of undefined-pointer UB.
    io: ?std.Io = null,
    /// Hybrid CPU/GPU split: CPU-resident layers run host matmuls (dynamic
    /// offload migrates more to the host as the KV cache grows). null = fully
    /// device-resident (gemma4 is per-op already, so nothing else changes).
    split: ?Split = null,
    /// The frontend's turn hook, run between prefill chunks: enact a
    /// coordinator-published residency ceiling, park on a pause, stop on a
    /// cancel. The decode loop reaches the same three through
    /// `engine.checkpoint`; prefill never does, so without this a turn's slow
    /// half runs uncoordinated and unstoppable. null on the CLI.
    boundary: ?bnd.Hook = null,

    /// Which layers a hybrid CPU/GPU split pushes to the host. Gemma4 is
    /// uniform attention (no recurrent layers), so both policies reduce to a
    /// descending-layer order; kept for interface parity with qwen35_cuda.
    pub const CpuSplitPolicy = enum { tail, attn };

    /// CPU-resident layers of a hybrid split + the host state they need.
    /// Allocated with `gpa`; freed by `freeSplit`. Mirrors gemma3_cuda.Split
    /// with gemma4's per-layer KV geometry: the host shadow is a
    /// PerLayerKvCache whose LOCAL layers keep the SAME fixed ring layout as
    /// the device rings, so migrate/promote/checkpoint are wholesale raw
    /// copies.
    pub const Split = struct {
        /// Per-layer: compute on the device? (false = host).
        on_gpu: []bool,
        n_cpu: usize,
        policy: CpuSplitPolicy,
        /// Host K/V for the CPU-resident layers (full n_layers slots; only the
        /// CPU layers' slots are used). Grows in lockstep with the device
        /// caches; `len` tracks the device `len`.
        cache: kvmod.PerLayerKvCache,
        /// Host activation scratch, sized once for the largest batch
        /// (transformer.layerForward slices it down to each call's seq).
        scratch: gemma4.Scratch,
        /// Host RoPE tables (0 = global with the proportional `rope_freqs`
        /// factors, 1 = local), rebuilt together on capacity growth.
        rope: ops.rope.RopeTables(2),
        /// Host hidden buffer ([max_batch * hidden]).
        hx: []f32,
        /// Does the live hidden currently sit in `hx` (vs device `bufs.x`)?
        on_host: bool = false,
        /// Dynamic offload: migrate more layers GPU->CPU as the KV grows.
        dynamic: bool = false,
        /// Migration priority (layer indices); order[0..next) are already on CPU.
        order: []usize = &.{},
        next: usize = 0,
        /// VRAM ceiling (bytes) the dynamic scheduler keeps device usage under.
        budget: u64 = 0,
    };

    /// One sequence's context (see `tp_runtime.seq`). `host` is the split's
    /// `cache` and `rope`, present exactly when a split is armed. The device RoPE
    /// tables are not in it: they only grow, and cover every sequence.
    pub const Seq = struct {
        capacity: usize = 0,
        max_capacity: usize = 0,
        len: usize = 0,
        ring_rows: usize = 0,
        k_cache: []Growable = &.{},
        v_cache: []Growable = &.{},
        host: ?Host = null,

        pub const Host = struct { cache: kvmod.PerLayerKvCache, rope: ops.rope.RopeTables(2) };
    };

    /// An empty text sequence for the current layer placement: device K/V for
    /// the device layers (LOCAL layers a text-sized ring), and the split's host
    /// side when one is armed.
    fn seqAlloc(self: *const CudaLM, initial: usize, max: usize) !Seq {
        const cfg = self.cfg;
        const be = self.be;
        const dt = self.kv_dtype;
        const ring = localRingText(cfg);
        var s: Seq = .{ .capacity = initial, .max_capacity = max, .ring_rows = ring };
        errdefer self.seqFree(&s);
        s.k_cache = try self.gpa.alloc(Growable, cfg.n_layers);
        @memset(s.k_cache, .{});
        s.v_cache = try self.gpa.alloc(Growable, cfg.n_layers);
        @memset(s.v_cache, .{});
        for (s.k_cache, s.v_cache, 0..) |*kb, *vb, l| {
            if (self.split) |*sp| if (!sp.on_gpu[l]) continue;
            const kvd = cfg.kvDim(l);
            if (usesRing(cfg, l)) {
                kb.* = try be.growableCreate(ringBytes(cfg, dt, l, ring, initial), ringBytes(cfg, dt, l, ring, std.math.maxInt(usize)));
                vb.* = try be.growableCreate(ringBytes(cfg, dt, l, ring, initial), ringBytes(cfg, dt, l, ring, std.math.maxInt(usize)));
            } else {
                kb.* = try be.growableCreate(dt.sizeBytes(initial * kvd), dt.sizeBytes(max * kvd));
                vb.* = try be.growableCreate(dt.sizeBytes(initial * kvd), dt.sizeBytes(max * kvd));
            }
        }
        if (self.split != null) {
            var cache = try self.hostShadowCacheAt(ring, initial, dt);
            errdefer cache.deinit(self.gpa);
            const rope = try ops.rope.RopeTables(2).init(self.gpa, .{
                .{ .head_dim = cfg.head_dim_global, .theta = cfg.rope_theta, .freq_factors = self.lm.rope_freqs },
                .{ .head_dim = cfg.head_dim_local, .theta = cfg.rope_theta_local },
            }, initial);
            s.host = .{ .cache = cache, .rope = rope };
        }
        return s;
    }

    fn seqFree(self: *const CudaLM, s: *Seq) void {
        for (s.k_cache) |*b| self.be.growableDestroy(b);
        for (s.v_cache) |*b| self.be.growableDestroy(b);
        self.gpa.free(s.k_cache);
        self.gpa.free(s.v_cache);
        if (s.host) |*h| {
            h.cache.deinit(self.gpa);
            h.rope.deinit(self.gpa);
        }
        s.* = .{};
    }

    /// A second, empty text sequence of `rows` committed rows that never grows,
    /// so running it can never ask the dynamic split to migrate a layer.
    pub fn seqCreate(self: *CudaLM, rows: usize) !Seq {
        if (rows > self.max_capacity) return error.ContextFull;
        try self.growRope(rows);
        return self.seqAlloc(rows, rows);
    }

    /// Exchange the live sequence with `s`.
    pub fn seqSwap(self: *CudaLM, s: *Seq) void {
        seqmod.swapShared(Seq, self, s);
        if (self.split) |*sp| {
            const h = &s.host.?;
            std.mem.swap(kvmod.PerLayerKvCache, &sp.cache, &h.cache);
            std.mem.swap(ops.rope.RopeTables(2), &sp.rope, &h.rope);
        } else std.debug.assert(s.host == null);
    }

    pub fn seqDestroy(self: *CudaLM, s: *Seq) void {
        self.seqFree(s);
    }

    pub fn init(gpa: std.mem.Allocator, be: *Backend, lm: *const gemma4.Model, cap: kvmod.Capacity) !CudaLM {
        const cfg = lm.cfg;
        // The weight-noise curve is written in normalized depth, so it cannot be
        // evaluated until something says how deep the stack is.
        be.weight_noise.setDepth(cfg.n_layers);

        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const alloc = arena.allocator();

        const lin_plan = try lin_cuda.plan(try lm.deviceLins(alloc), lin_cuda.Use.llm(bufRows(cfg)), "gemma4 cuda");

        var self: CudaLM = init_defaults.of(CudaLM);
        self.lm = lm;
        self.lin_plan = lin_plan;
        self.be = be;
        self.gpa = gpa;
        self.cfg = cfg;
        self.initial_capacity = cap.initial;
        self.kv_dtype = cap.kv_dtype;
        // RoPE tables cover the COMMITTED capacity, not `cap.max`, and grow with
        // it in `growRope`. Sized at `cap.max` they were the single largest
        // activation allocation on a long-context model: at the GUI's 128k
        // ceiling, 256 MiB (global, head_dim 512) + 128 MiB (local, 256) held up
        // front for context a conversation will almost never reach, while the K/V
        // they sit beside grows lazily. The table is DERIVED from position, so
        // rebuilding it costs nothing but the upload.
        self.rope_rows = cap.initial;
        self.sin_off_global = cap.initial * (cfg.head_dim_global / 2);
        self.sin_off_local = cap.initial * (cfg.head_dim_local / 2);

        self.freqs_global = try uploadFreqs(be, gpa, cap.initial, cfg.head_dim_global, cfg.rope_theta, 1.0, lm.rope_freqs);
        errdefer be.tensorDestroy(&self.freqs_global);
        self.freqs_local = try uploadFreqs(be, gpa, cap.initial, cfg.head_dim_local, cfg.rope_theta_local, 1.0, null);
        errdefer be.tensorDestroy(&self.freqs_local);

        // A buffer of its own: a small-buffer entry would be keyed on the host
        // address freed here, and served to whatever upload lands there next.
        const ones_len = @max(cfg.head_dim_global, if (cfg.embed_norm) cfg.hidden else 0);
        const ones_host = try gpa.alloc(f32, ones_len);
        defer gpa.free(ones_host);
        @memset(ones_host, 1.0);
        self.ones = try be.tensorCreate(ones_host.len * 4);
        errdefer be.tensorDestroy(&self.ones);
        try be.tensorUpload(self.ones, std.mem.sliceAsBytes(ones_host));

        self.buf_rows = textBufRows();
        self.bufs = try Bufs.init(be, cfg, self.buf_rows);

        var first = try self.seqAlloc(cap.initial, cap.max);
        self.seqSwap(&first);
        errdefer {
            var live: Seq = .{};
            self.seqSwap(&live);
            self.seqFree(&live);
        }

        const spen = try alloc.alloc(sample.PenaltyEntry, lm.suppress_tokens.len);
        for (spen, lm.suppress_tokens) |*e, id| e.* = .{ .id = id, .count = 1 };
        self.suppress_pen = spen;

        self.arena = arena;
        return self;
    }

    /// Replace the live sequence's device K/V with empty text-sized ones at the
    /// initial capacity, keeping the split's host side.
    fn renewDeviceKv(self: *CudaLM) !void {
        var fresh = try self.seqAlloc(self.initial_capacity, self.max_capacity);
        defer self.seqFree(&fresh);
        std.mem.swap([]Growable, &self.k_cache, &fresh.k_cache);
        std.mem.swap([]Growable, &self.v_cache, &fresh.v_cache);
        self.capacity = self.initial_capacity;
        self.ring_rows = fresh.ring_rows;
    }

    /// Rebuild the KV cache at a new element dtype (GUI f32<->f16 toggle),
    /// keeping the model WEIGHTS resident: free the K/V buffers, re-create them
    /// at `dtype`, and reset the committed length to 0 so the next forward
    /// re-prefills the whole transcript. gemma4 decodes straight through
    /// `opAttnDecode` (no captured graph to invalidate).
    pub fn reinitCache(self: *CudaLM, dtype: kvmod.KvDtype) !void {
        self.kv_dtype = dtype;
        try self.renewDeviceKv();
        self.len = 0;
        if (self.split) |*sp| {
            // The host shadow stores the device dtype; rebuild it to match.
            const cache = try self.hostShadowCache(dtype);
            sp.cache.deinit(self.gpa);
            sp.cache = cache;
        }
    }

    /// Build the split's host K/V shadow: per-layer dims, LOCAL layers with the
    /// SAME ring layout as the device rings (`ring_rows`), full-context
    /// linear rows for GLOBAL layers, at the current `self.capacity`.
    fn hostShadowCache(self: *CudaLM, dtype: kvmod.KvDtype) !kvmod.PerLayerKvCache {
        return self.hostShadowCacheAt(self.ring_rows, self.capacity, dtype);
    }

    /// The shadow mirrors the DEVICE ring layout, so its ring size is a parameter
    /// rather than read from `ring_rows`: `growLocalRing` builds the replacement
    /// at the new size while the old one is still live and being read from.
    fn hostShadowCacheAt(self: *const CudaLM, ring: usize, rows: usize, dtype: kvmod.KvDtype) !kvmod.PerLayerKvCache {
        const cfg = self.cfg;
        const dims = try cfg.kvDims(self.gpa);
        defer self.gpa.free(dims);
        const rings = try self.gpa.alloc(usize, cfg.n_layers);
        defer self.gpa.free(rings);
        for (rings, 0..) |*r, l| r.* = if (usesRing(cfg, l)) ring else 0;
        return kvmod.PerLayerKvCache.init(self.gpa, rows, dims, rings, dtype);
    }

    /// Build a device RoPE table (cos[rows*half] ++ sin[rows*half]) with an
    /// optional per-dim frequency-factor divisor (global layers).
    fn uploadFreqs(be: *Backend, gpa: std.mem.Allocator, rows: usize, head_dim: usize, theta: f64, freq_scale: f64, factors: ?[]const f32) !Buf {
        const half = head_dim / 2;
        var freqs = try ops.rope.rotateHalfFreqsFactored(gpa, rows, head_dim, theta, freq_scale, factors);
        defer freqs.deinit(gpa);
        const fp = try gpa.alloc(f32, 2 * rows * half);
        defer gpa.free(fp);
        @memcpy(fp[0 .. rows * half], freqs.cos);
        @memcpy(fp[rows * half ..], freqs.sin);
        var buf = try be.tensorCreate(fp.len * 4);
        errdefer be.tensorDestroy(&buf);
        try be.tensorUpload(buf, std.mem.sliceAsBytes(fp));
        return buf;
    }

    pub fn deinit(self: *CudaLM) void {
        const be = self.be;
        self.freeSplit();
        var live: Seq = .{};
        self.seqSwap(&live);
        self.seqFree(&live);
        be.tensorDestroy(&self.freqs_global);
        be.tensorDestroy(&self.freqs_local);
        be.tensorDestroy(&self.ones);
        self.bufs.deinit(be);
        self.arena.deinit();
        self.* = undefined;
    }

    /// Free an armed split's host state and disarm it (deinit/resetResidency).
    fn freeSplit(self: *CudaLM) void {
        if (self.split) |*sp| {
            sp.cache.deinit(self.gpa);
            sp.scratch.deinit(self.gpa);
            sp.rope.deinit(self.gpa);
            self.gpa.free(sp.hx);
            self.gpa.free(sp.on_gpu);
            self.gpa.free(sp.order);
            self.split = null;
        }
    }

    pub fn cached(self: *const CudaLM) usize {
        return self.len;
    }
    pub fn remaining(self: *const CudaLM) usize {
        return self.capacity - self.len;
    }
    pub fn capacityMax(self: *const CudaLM) usize {
        return self.max_capacity;
    }
    /// Device VRAM (bytes) currently in use by this backend, for the
    /// end-of-response telemetry (`session.statsOf`).
    pub fn vramUsed(self: *const CudaLM) u64 {
        return self.be.deviceUsed();
    }
    /// Reset the session to an empty context (KV rows are overwritten lazily on
    /// the next prefill; nothing recurrent to zero). A split's host shadow
    /// tracks the device length, so truncate it in lockstep.
    pub fn resetCache(self: *CudaLM) !void {
        self.len = 0;
        if (self.split) |*sp| sp.cache.truncate(0);
    }
    pub fn vocab(self: *const CudaLM) usize {
        return self.cfg.vocab;
    }

    /// Opts this stepper into `transformer_gpu`'s TP_DUMP_LAYERS tracing. Flip
    /// to true to bisect a divergence down to the op; the hashes cost a device
    /// download per traced buffer, so it does not belong on by default.
    pub const debug_trace = false;

    /// Layers currently resident on the HOST (0 = fully device-resident), for
    /// recording residency at the moment of a forward rather than after one.
    pub fn hostLayers(self: *const CudaLM) usize {
        return if (self.split) |sp| sp.n_cpu else 0;
    }

    /// Fixed byte size of a turn checkpoint (see `checkpoint`): every LOCAL
    /// (sliding-window) layer's full KV ring (per-layer kvDim). GLOBAL layers
    /// are append-only, truncation alone rolls them back, but a LOCAL ring
    /// OVERWRITES its oldest rows as generation advances, so a rollback
    /// further than the ring slack needs them restored. Context-independent.
    pub fn checkpointBytes(self: *const CudaLM) usize {
        const cfg = self.cfg;
        const dt = self.kv_dtype;
        // A session whose context ceiling is below the ring can never wrap it:
        // only `max_capacity` rows are ever allocated/addressable, so snapshot
        // that prefix (the live capacity may still be smaller while growing).
        const ring = @min(self.ring_rows, self.max_capacity);
        var total: usize = 0;
        for (0..cfg.n_layers) |l| {
            if (usesRing(cfg, l)) total += 2 * dt.sizeBytes(ring * cfg.kvDim(l));
        }
        return total;
    }

    /// Snapshot the non-append-only context state at the current position into
    /// `out` (`checkpointBytes` long): each LOCAL layer's ring, wholesale, read
    /// from whichever side currently owns the layer (the host shadow keeps the
    /// same ring-row layout, so both sides copy raw). Owner-agnostic, so layers
    /// may migrate between snapshot and restore. Pair with
    /// `restoreCheckpoint(out, q)` where `q == cached()` at snapshot time.
    pub fn checkpoint(self: *CudaLM, out: []u8) !void {
        std.debug.assert(out.len == self.checkpointBytes());
        try self.checkpointRings(.save, out);
    }

    /// Roll the context back to `q` committed tokens (a turn boundary) using a
    /// snapshot taken there: GLOBAL layers just truncate (rows past `q` are
    /// overwritten by the next write, on the device growables and the split's
    /// host shadow alike); LOCAL rings are restored wholesale into each
    /// layer's CURRENT owner, bringing back the rows the discarded response
    /// overwrote.
    pub fn restoreCheckpoint(self: *CudaLM, snap: []const u8, q: usize) !void {
        std.debug.assert(snap.len == self.checkpointBytes());
        std.debug.assert(q <= self.len);
        self.len = q;
        if (self.split) |*sp| sp.cache.truncate(q);
        try self.checkpointRings(.restore, snap);
    }

    const CheckpointDir = enum { save, restore };

    /// Shared body of checkpoint/restoreCheckpoint: move every LOCAL layer's
    /// ring between the snapshot buffer (ring-row format, K then V per layer)
    /// and the layer's current owner, a wholesale device copy or, host-side,
    /// a raw memcpy of the shadow's identical ring block.
    fn checkpointRings(self: *CudaLM, comptime dir: CheckpointDir, buf: if (dir == .save) []u8 else []const u8) !void {
        const cfg = self.cfg;
        const ring = @min(self.ring_rows, self.max_capacity);
        const dt = self.kv_dtype;
        var off: usize = 0;
        for (0..cfg.n_layers) |l| {
            if (!usesRing(cfg, l)) continue;
            const ring_bytes = dt.sizeBytes(ring * cfg.kvDim(l));
            const bk = buf[off..][0..ring_bytes];
            const bv = buf[off + ring_bytes ..][0..ring_bytes];
            const on_gpu = if (self.split) |*sp| sp.on_gpu[l] else true;
            if (on_gpu) {
                if (comptime dir == .save) {
                    try self.be.tensorDownload(self.k_cache[l].buf.slice(0, ring_bytes), bk);
                    try self.be.tensorDownload(self.v_cache[l].buf.slice(0, ring_bytes), bv);
                } else {
                    try self.be.tensorUpload(self.k_cache[l].buf.slice(0, ring_bytes), bk);
                    try self.be.tensorUpload(self.v_cache[l].buf.slice(0, ring_bytes), bv);
                }
            } else {
                const sp = &self.split.?;
                const hk = sp.cache.kRowBytes(l, 0, ring);
                const hv = sp.cache.vRowBytes(l, 0, ring);
                if (comptime dir == .save) {
                    @memcpy(bk, hk);
                    @memcpy(bv, hv);
                } else {
                    @memcpy(hk, bk);
                    @memcpy(hv, bv);
                }
            }
            off += 2 * ring_bytes;
        }
    }

    // --- Hybrid CPU/GPU split (residency hooks + scheduling delegates) ------

    /// Total device footprint of one layer's streamable weights (quantized
    /// bytes), the projection + MLP matrices; norms are negligible. GLOBAL
    /// layers have no v_proj (V reuses the raw K projection). `anytype` avoids
    /// naming gemma4's private `Layer` type.
    fn layerDeviceBytes(layer: anytype) usize {
        const v_bytes = if (layer.v) |vw| vw.bytes.len else 0;
        const g_bytes = if (layer.attn_gate) |gw| gw.bytes.len else 0;
        return layer.q.bytes.len + layer.k.bytes.len + v_bytes + layer.o.bytes.len +
            layer.gate.bytes.len + layer.up.bytes.len + layer.down.bytes.len + g_bytes;
    }

    /// Move layer `l`'s live K/V device->host, free its device K/V + weights,
    /// and mark it CPU-resident (a `residency` hook). The host shadow stores
    /// the same dtype AND (for LOCAL layers) the same ring layout as the
    /// device caches, so every copy is raw, rings move wholesale.
    pub fn migrateLayer(self: *CudaLM, l: usize) !void {
        const cfg = self.cfg;
        const sp = &self.split.?;
        const kvd = cfg.kvDim(l);
        const dt = self.kv_dtype;
        if (self.len > 0) {
            const rows = if (usesRing(cfg, l)) liveRingRows(self.ring_rows, self.len) else self.len;
            try self.be.tensorDownload(self.k_cache[l].buf.slice(0, dt.sizeBytes(rows * kvd)), sp.cache.kRowBytes(l, 0, rows));
            try self.be.tensorDownload(self.v_cache[l].buf.slice(0, dt.sizeBytes(rows * kvd)), sp.cache.vRowBytes(l, 0, rows));
        }
        self.be.growableDestroy(&self.k_cache[l]);
        self.be.growableDestroy(&self.v_cache[l]);
        // Free the migrated layer's device weights (the host path reads them from
        // the GGUF mapping), the bulk of the reclaimed VRAM.
        const layer = &self.lm.layers[l];
        self.be.evictWeightBytes(layer.q.bytes);
        self.be.evictWeightBytes(layer.k.bytes);
        if (layer.v) |vw| self.be.evictWeightBytes(vw.bytes);
        self.be.evictWeightBytes(layer.o.bytes);
        self.be.evictWeightBytes(layer.gate.bytes);
        self.be.evictWeightBytes(layer.up.bytes);
        self.be.evictWeightBytes(layer.down.bytes);
        if (layer.attn_gate) |gw| self.be.evictWeightBytes(gw.bytes);
        sp.on_gpu[l] = false;
        sp.n_cpu += 1;
        std.log.debug("[offload] layer {d} (attn) -> CPU at ctx {d} ({d}/{d} on CPU)", .{ l, self.len, sp.n_cpu, cfg.n_layers });
    }

    /// Migrate layers to the host until `@min(budget - deviceUsed, headroom)`
    /// reaches `needed_free` bytes, or nothing is left. Fixed-target variant used
    /// by the VRAM coordinator (free room for the image model). No-op without a
    /// dynamic split. (ensureCapacity keeps its own loop, whose target shrinks per
    /// iteration as layers migrate, a fixed target here can't express that.)
    pub fn offloadUntilFree(self: *CudaLM, needed_free: u64) !void {
        return residency.offloadUntilFree(self, needed_free);
    }

    /// Migrate layers until the LLM's actual total device usage is ≤ `target`
    /// bytes (balanced mode: settle the LLM to its share only when an image model
    /// loads). Live `deviceUsed()`, one-way + idempotent. See qwen35_cuda.
    pub fn offloadToBudget(self: *CudaLM, target: u64) !void {
        return residency.offloadToBudget(self, target);
    }

    /// `residency.demand` hook: this layer's weight bytes alone (no KV). Lets the
    /// demand estimate separate "weights not uploaded yet", which the backend's
    /// pinned-bytes counter already accounts for globally, from the device KV a
    /// promote has to re-create.
    pub fn layerWeightBytes(self: *CudaLM, l: usize) usize {
        return layerDeviceBytes(&self.lm.layers[l]);
    }

    /// Upload every device-resident weight NOW, so the one-time host->device copy
    /// is not charged to the first forward. Mirrors `layerDeviceBytes` exactly,
    /// the same tensors it counts are the ones warmed here, so the two cannot
    /// drift. See `Backend.warmWeight` for why this exists.
    ///
    /// Skips layers the CPU split placed on the host and is best-effort
    /// throughout: anything that will not fit still works, it just pays the copy
    /// on first use as before.
    pub fn warmWeights(self: *CudaLM) void {
        const be = self.be;
        be.warmWeight(self.lm.head.bytes);
        for (self.lm.layers, 0..) |*layer, l| {
            if (self.split) |*sp| if (!sp.on_gpu[l]) continue;
            be.warmWeight(layer.q.bytes);
            be.warmWeight(layer.k.bytes);
            // gemma4's `v` is optional (shared-KV layers carry none).
            if (layer.v) |vw| be.warmWeight(vw.bytes);
            be.warmWeight(layer.o.bytes);
            be.warmWeight(layer.gate.bytes);
            be.warmWeight(layer.up.bytes);
            be.warmWeight(layer.down.bytes);
            if (layer.attn_gate) |gw| be.warmWeight(gw.bytes);
        }
    }

    /// `residency.demand` hook: the head, the one device weight that is not per-layer.
    /// The embeddings are looked up on the host.
    pub fn nonLayerDeviceBytes(self: *CudaLM) u64 {
        return self.lm.head.bytes.len;
    }

    /// `residency.promoteBack` cost hook: VRAM a promote of layer `l` needs, its
    /// streamable weights, the KV it re-commits (fixed ring for LOCAL layers, the
    /// current capacity for GLOBAL), plus slack.
    pub fn promoteCost(self: *CudaLM, l: usize) usize {
        const cfg = self.cfg;
        const rows = if (usesRing(cfg, l)) self.ring_rows else self.capacity;
        const kv = 2 * self.kv_dtype.sizeBytes(rows * cfg.kvDim(l));
        return layerDeviceBytes(&self.lm.layers[l]) + kv + residency.promote_slack;
    }

    /// Bring layer `l` back onto the GPU, preserving its accumulated K/V:
    /// re-create the device K/V and upload the host rows (wholesale ring for
    /// LOCAL, [0,len) for GLOBAL). Weights re-cache lazily on the next GPU
    /// forward. Reverse of migrateLayer.
    pub fn promoteLayer(self: *CudaLM, l: usize) !void {
        const cfg = self.cfg;
        const sp = &self.split.?;
        const kvd = cfg.kvDim(l);
        const dt = self.kv_dtype;
        if (usesRing(cfg, l)) {
            self.k_cache[l] = try self.be.growableCreate(ringBytes(cfg, dt, l, self.ring_rows, self.capacity), ringBytes(cfg, dt, l, self.ring_rows, std.math.maxInt(usize)));
            self.v_cache[l] = try self.be.growableCreate(ringBytes(cfg, dt, l, self.ring_rows, self.capacity), ringBytes(cfg, dt, l, self.ring_rows, std.math.maxInt(usize)));
        } else {
            self.k_cache[l] = try self.be.growableCreate(dt.sizeBytes(self.capacity * kvd), dt.sizeBytes(self.max_capacity * kvd));
            self.v_cache[l] = try self.be.growableCreate(dt.sizeBytes(self.capacity * kvd), dt.sizeBytes(self.max_capacity * kvd));
        }
        if (self.len > 0) {
            const rows = if (usesRing(cfg, l)) liveRingRows(self.ring_rows, self.len) else self.len;
            try self.be.tensorUpload(self.k_cache[l].buf.slice(0, dt.sizeBytes(rows * kvd)), sp.cache.kRowBytes(l, 0, rows));
            try self.be.tensorUpload(self.v_cache[l].buf.slice(0, dt.sizeBytes(rows * kvd)), sp.cache.vRowBytes(l, 0, rows));
        }
        sp.on_gpu[l] = true;
        sp.n_cpu -= 1;
        std.log.debug("[promote] layer {d} -> GPU at ctx {d} ({d}/{d} on CPU)", .{ l, self.len, sp.n_cpu, cfg.n_layers });
    }

    /// Migrate CPU layers back onto the GPU (LIFO by offload order), stopping
    /// before the next one would overflow `budget`. Keeps the split armed
    /// (offload can fire again). Returns the number promoted; 0 without a split.
    pub fn promoteLayers(self: *CudaLM, budget: u64) !usize {
        return residency.promoteBack(self, budget);
    }

    /// New-chat reset: drop the split, shrink every K/V cache back to the initial
    /// capacity (frees the grown VRAM), clear the context, and re-arm dynamic
    /// offload for the fresh small context. KV is discarded, so no host->device
    /// copy is needed (unlike promoteLayers).
    pub fn resetResidency(self: *CudaLM, budget: u64) !void {
        self.freeSplit();
        try self.renewDeviceKv();
        try self.resetCache();
        _ = try self.autoOffload(budget);
    }

    /// Always arm the dynamic split (text sessions; `budget == 0` = no offload).
    /// Free when the model fits (0 layers on CPU, per-op decode), and migrates
    /// layers on demand as the KV cache grows, so over-budget growth degrades
    /// via CPU offload (faster than weight streaming) rather than the streaming
    /// fallback. See qwen35_cuda.autoOffload for the measured rationale.
    pub fn autoOffload(self: *CudaLM, budget: u64) !bool {
        if (budget == 0) return false;
        try self.enableCpuSplit(.attn, budget, true);
        return true;
    }

    /// Arm a dynamic CPU split ON DEMAND with ALL layers still resident (nothing
    /// migrated yet), so `residency.migrateNext` can then move layers host-ward
    /// one at a time under VRAM pressure, even when no split was pre-armed (the
    /// tp-llm case; the GUI arms via the vram Arbiter, the CLI never does).
    /// Idempotent. Unlike `enableCpuSplit`, this does NOT run the budget planner
    /// (which, called mid-life with weights already resident and near-zero
    /// headroom, would offload almost everything at once); the retry loops
    /// migrate exactly as many layers as the pressure needs.
    fn ensureOffloadArmed(self: *CudaLM) !void {
        if (self.split != null) return;
        const cfg = self.cfg;
        const n = cfg.n_layers;
        const gpa = self.gpa;
        const order = try gpa.alloc(usize, n); // last layer offloads first
        errdefer gpa.free(order);
        for (0..n) |i| order[i] = n - 1 - i;
        const on_gpu = try gpa.alloc(bool, n);
        errdefer gpa.free(on_gpu);
        @memset(on_gpu, true);
        var cache = try self.hostShadowCache(self.kv_dtype);
        errdefer cache.deinit(gpa);
        cache.len = self.len; // host shadow tracks committed length (migrateLayer copies live rows)
        var scratch = try gemma4.Scratch.init(gpa, cfg.maxBatch(), cfg);
        errdefer scratch.deinit(gpa);
        var rope = try ops.rope.RopeTables(2).init(gpa, .{
            .{ .head_dim = cfg.head_dim_global, .theta = cfg.rope_theta, .freq_factors = self.lm.rope_freqs },
            .{ .head_dim = cfg.head_dim_local, .theta = cfg.rope_theta_local },
        }, self.capacity);
        errdefer rope.deinit(gpa);
        const hx = try gpa.alloc(f32, cfg.maxBatch() * cfg.hidden);
        errdefer gpa.free(hx);
        self.split = .{
            .on_gpu = on_gpu,
            .n_cpu = 0,
            .policy = .attn,
            .cache = cache,
            .scratch = scratch,
            .rope = rope,
            .hx = hx,
            .dynamic = true,
            .order = order,
            .next = 0,
            .budget = std.math.maxInt(u64),
        };
    }

    /// Place layers on the host until the device-resident weights fit under
    /// `budget` (bytes). `dynamic` packs the GPU now (head-only reserve) and
    /// migrates on demand as the KV grows; static reserves generously. No-op
    /// static split (all fit) leaves `self.split == null`. Mirrors
    /// gemma3_cuda.enableCpuSplit with gemma4's per-layer KV geometry.
    pub fn enableCpuSplit(self: *CudaLM, policy: CpuSplitPolicy, budget: u64, dynamic: bool) !void {
        const cfg = self.cfg;
        const n = cfg.n_layers;
        const gpa = self.gpa;

        const per = try gpa.alloc(usize, n);
        defer gpa.free(per);
        for (self.lm.layers, 0..) |*layer, l| per[l] = layerDeviceBytes(layer);

        // Device memory that must stay resident: KV + LM head + slack. Per-layer
        // KV widths; LOCAL ring layers hold only `ring_rows`.
        var kv_bytes: usize = 0;
        for (0..n) |l| {
            const rows = if (usesRing(cfg, l)) self.ring_rows else self.capacity;
            kv_bytes += 2 * self.kv_dtype.sizeBytes(rows * cfg.kvDim(l));
        }
        const reserve = if (dynamic)
            self.lm.head.bytes.len
        else
            kv_bytes + self.lm.head.bytes.len + (512 << 20);
        // Eviction order: last layer leaves first (descending). gemma4 is
        // all-attention, so `.attn` and `.tail` coincide.
        const order = try gpa.alloc(usize, n);
        errdefer gpa.free(order);
        for (0..n) |i| order[i] = n - 1 - i;

        const on_gpu = try gpa.alloc(bool, n);
        errdefer gpa.free(on_gpu);
        @memset(on_gpu, true);
        const n_cpu = residency.splitHostCount(self, budget, reserve, dynamic, per, order);
        if (n_cpu == 0 and !dynamic) {
            gpa.free(on_gpu);
            gpa.free(order);
            return; // everything fits resident, no split needed
        }

        // Host state for the CPU-resident layers (sized to the current KV
        // capacity; grows with the device via ensureCapacity). The host shadow
        // stores the SAME dtype and ring layout as the device caches, so
        // migrate/promote and the ring checkpoints are raw byte copies.
        var cache = try self.hostShadowCache(self.kv_dtype);
        errdefer cache.deinit(gpa);
        // The host shadow tracks the SAME committed length as the device from
        // the moment the split arms (per-step commits keep them in lockstep
        // afterwards). Armed mid-conversation (imageReclaim), starting at 0
        // would make host layers attend over nothing; migrateLayer copies each
        // migrated layer's live rows so declaring them committed is correct.
        cache.len = self.len;
        var scratch = try gemma4.Scratch.init(gpa, cfg.maxBatch(), cfg);
        errdefer scratch.deinit(gpa);
        var rope = try ops.rope.RopeTables(2).init(gpa, .{
            .{ .head_dim = cfg.head_dim_global, .theta = cfg.rope_theta, .freq_factors = self.lm.rope_freqs },
            .{ .head_dim = cfg.head_dim_local, .theta = cfg.rope_theta_local },
        }, self.capacity);
        errdefer rope.deinit(gpa);
        const hx = try gpa.alloc(f32, cfg.maxBatch() * cfg.hidden);
        errdefer gpa.free(hx);

        self.split = .{
            .on_gpu = on_gpu,
            .n_cpu = 0, // the placement loops below mark + count the host layers
            .policy = policy,
            .cache = cache,
            .scratch = scratch,
            .rope = rope,
            .hx = hx,
            .dynamic = dynamic,
            .order = order,
            .next = n_cpu,
            .budget = budget,
        };

        // Place the statically-planned layers on the host. `migrateLayer` copies
        // any live rows (none before the first token), frees the device K/V AND
        // evicts the layer's device weights, which is the only thing that
        // actually reclaims VRAM here: `warmWeights` uploads and PINS every
        // weight during load, so a layer merely marked host-resident keeps its
        // full footprint on the card while computing on the CPU.
        for (order[0..n_cpu]) |l| try self.migrateLayer(l);
    }

    /// Device bytes a grow to `target` rows would commit across the still
    /// on-GPU, growable (non-ring GLOBAL) layers, per-layer KV widths summed
    /// (gemma3's uniform `liveSlots * add` doesn't apply here).
    /// Rebuild the device RoPE tables to cover `rows`. The table is a pure
    /// function of position, so this reuploads rather than preserving anything.
    ///
    /// Both tables and BOTH sin offsets move together: the offset is where the
    /// sin half starts inside the buffer, so a table grown without its offset
    /// updated sends every rotation past the old row count reading cos as sin.
    fn growRope(self: *CudaLM, rows: usize) !void {
        if (rows <= self.rope_rows) return;
        const cfg = self.cfg;
        var g = try uploadFreqs(self.be, self.gpa, rows, cfg.head_dim_global, cfg.rope_theta, 1.0, self.lm.rope_freqs);
        errdefer self.be.tensorDestroy(&g);
        const l = try uploadFreqs(self.be, self.gpa, rows, cfg.head_dim_local, cfg.rope_theta_local, 1.0, null);
        self.be.tensorDestroy(&self.freqs_global);
        self.be.tensorDestroy(&self.freqs_local);
        self.freqs_global = g;
        self.freqs_local = l;
        self.rope_rows = rows;
        self.sin_off_global = rows * (cfg.head_dim_global / 2);
        self.sin_off_local = rows * (cfg.head_dim_local / 2);
    }

    fn growBytes(self: *CudaLM, target: usize) u64 {
        const add = target - self.capacity;
        var need: u64 = 0;
        for (0..self.cfg.n_layers) |l| {
            if (self.split) |*sp| if (!sp.on_gpu[l]) continue;
            // A ring's increment is capped at the window, so it contributes only
            // until it is whole; charging it the global increment forever is what
            // made this over-reserve and migrate layers it did not need to.
            need += if (usesRing(self.cfg, l))
                2 * (ringBytes(self.cfg, self.kv_dtype, l, self.ring_rows, target) -| ringBytes(self.cfg, self.kv_dtype, l, self.ring_rows, self.capacity))
            else
                2 * self.kv_dtype.sizeBytes(add * self.cfg.kvDim(l));
        }
        return need;
    }

    pub fn ensureCapacity(self: *CudaLM, min_rows: usize) !void {
        const target = (try kvmod.growPlan(self.capacity, self.max_capacity, min_rows)) orelse return;

        // Dynamic offload: migrate layers GPU->CPU until there's headroom to grow
        // the device KV, instead of streaming weights (the cliff). Each migrated
        // layer frees its device KV + weight VRAM (and shrinks the next need,
        // recompute per iteration). Mirrors gemma3_cuda.
        if (self.split) |*sp| if (sp.dynamic) {
            while (true) {
                // The margin must cover the forward's LARGEST single
                // allocation, not a flat guess. `promoteBack` already reserves
                // exactly this before bringing a layer back, for exactly this
                // reason; growing the K/V into the same budget without it is the
                // same mistake on the other path. The card is allowed to fill to
                // zero free once other processes satisfy the reserve (that is
                // what the reserve MEANS), so nothing above us is keeping the
                // forward's scratch any room -- this is where it has to come
                // from. A flat 32 MiB let the grow land 13 MiB short of a 220 MiB
                // dequant buffer, which the OOM handler then paid for by dumping
                // four layers to the host.
                const need = self.growBytes(target) + residency.promoteReserve(self);
                const free = @min(sp.budget -| self.be.deviceUsed(), self.be.headroom());
                if (free >= need) break;
                if (!(try residency.migrateNext(self))) break; // nothing left; fall through
            }
        };

        // Grow device KV of the layers still on the GPU (LOCAL rings grow too,
        // capped at the ring). Physical VRAM can be
        // exhausted even when the proactive migration above thought there was
        // room: a resident image model on another CUDA context may grab it
        // between the headroom check and this commit. On a real OOM, offload
        // one more layer to the CPU and retry the whole grow, so a full window
        // only ever fails once nothing is left to migrate. growableEnsure is
        // idempotent, so re-running the loop is cheap.
        grow: while (true) {
            for (0..self.cfg.n_layers) |l| {
                if (self.split) |*sp| if (!sp.on_gpu[l]) continue;
                // Byte size MUST match how the buffers were created (kv_dtype
                // block math), or an f16/q8_0 cache requests f32-sized growth,
                // overshoots its VA reservation, and growableEnsure fails with
                // DeviceOutOfMemory -> ContextFull once the window grows past
                // ~max_capacity/2.
                const bytes = if (usesRing(self.cfg, l))
                    ringBytes(self.cfg, self.kv_dtype, l, self.ring_rows, target)
                else
                    self.kv_dtype.sizeBytes(target * self.cfg.kvDim(l));
                for ([2]*Growable{ &self.k_cache[l], &self.v_cache[l] }) |b| {
                    self.be.growableEnsure(b, bytes) catch |err| switch (err) {
                        error.DeviceOutOfMemory, error.OutOfMemory => {
                            // Arm the split on demand (tp-llm never pre-arms one)
                            // so KV growth can offload a layer and retry instead
                            // of dead-ending at ContextFull.
                            self.ensureOffloadArmed() catch return error.ContextFull;
                            if (try residency.migrateNext(self)) continue :grow;
                            return error.ContextFull;
                        },
                        else => return err,
                    };
                }
            }
            break;
        }
        // The device RoPE tables cover `capacity`, so they grow with it.
        try self.growRope(target);

        // A hybrid split keeps host KV/RoPE for its CPU layers; grow them in
        // lockstep so host positions stay aligned with the device len.
        if (self.split) |*sp| {
            sp.cache.grow(self.gpa, target) catch return error.ContextFull;
            sp.rope.regrow(self.gpa, target) catch return error.ContextFull;
        }
        self.capacity = target;
    }

    pub fn step(self: *CudaLM, io: std.Io, ids: []const u32, logits: []f32) !void {
        try kvmod.checkRoom(self.remaining(), ids.len);
        self.io = io;
        std.debug.assert(ids.len >= 1 and ids.len <= self.remaining());
        std.debug.assert(logits.len == self.cfg.vocab);
        var off: usize = 0;
        while (off < ids.len) {
            const n: usize = @min(prefill_chunk, ids.len - off);
            const last = (off + n == ids.len);
            try self.embedChunk(ids[off..][0..n], if (last) .{ .host = logits } else .none);
            off += n;
        }
    }

    /// Forward `ids`, leaving the last row's RAW logits resident in
    /// bufs.logits for the on-device sampling ops.
    fn forwardDeviceLogits(self: *CudaLM, io: std.Io, ids: []const u32) !void {
        self.io = io;
        std.debug.assert(ids.len >= 1 and ids.len <= self.remaining());
        var off: usize = 0;
        while (off < ids.len) {
            const n: usize = @min(prefill_chunk, ids.len - off);
            const last = (off + n == ids.len);
            try self.embedChunk(ids[off..][0..n], if (last) .device else .none);
            off += n;
        }
    }

    /// Force the suppress_tokens to -inf on the DEVICE logits, mirroring
    /// finalizeLogits's masking: reuses the penalize scatter with an infinite
    /// presence penalty, repeat penalty 1.0 leaves the logit itself untouched
    /// (x/1 is exact) and any finite logit minus +inf is exactly -inf.
    fn suppressLogits(self: *CudaLM, lg: Buf) !void {
        const sp: sample.Params = .{ .repeat_penalty = 1.0, .presence_penalty = std.math.inf(f32) };
        var off: usize = 0;
        while (off < self.suppress_pen.len) {
            const n: usize = @min(sample.max_penalty_window, self.suppress_pen.len - off);
            try self.be.opPenalize(lg, self.suppress_pen[off..][0..n], sp);
            off += n;
        }
    }

    /// Greedy decode without the vocab download. The tanh softcap is strictly
    /// MONOTONIC, so the argmax over the raw (suppressed) device logits is the
    /// argmax over the finalized logits, no device tanh needed. Matches
    /// sample.argmax up to softcap rounding collapsing two distinct raw logits
    /// onto one capped value (needs |logit| far beyond real model output).
    pub fn stepArgmax(self: *CudaLM, io: std.Io, ids: []const u32) !u32 {
        return self.stepArgmaxPen(io, ids, &.{}, .{});
    }

    /// `stepArgmax` with sampling penalties. Penalties are NOT monotonic over
    /// the capped logits, so the winner comes from the finalized candidate set
    /// (stepSelectPen's superset argument) instead of a raw device argmax.
    pub fn stepArgmaxPen(self: *CudaLM, io: std.Io, ids: []const u32, pen: []const sample.PenaltyEntry, sp: sample.Params) !u32 {
        try kvmod.checkRoom(self.remaining(), ids.len);
        if (pen.len != 0) {
            const cap = self.maxSelect();
            const out_id = try self.gpa.alloc(u32, cap);
            defer self.gpa.free(out_id);
            const out_logit = try self.gpa.alloc(f32, cap);
            defer self.gpa.free(out_logit);
            const count = try self.stepSelectPen(io, ids, pen, sp, out_id, out_logit);
            var best: usize = 0; // highest logit, ties to the lowest id (sample.argmax)
            for (1..count) |i| {
                if (out_logit[i] > out_logit[best] or
                    (out_logit[i] == out_logit[best] and out_id[i] < out_id[best])) best = i;
            }
            return out_id[best];
        }
        try self.forwardDeviceLogits(io, ids);
        const be = self.be;
        const b = &self.bufs;
        const lg = b.logits.slice(0, self.cfg.vocab * 4);
        try self.suppressLogits(lg);
        try be.opArgmax(lg, self.cfg.vocab, b.argmax_out, &b.argmax_v, &b.argmax_i);
        var idf: [1]f32 = undefined;
        try be.tensorDownload(b.argmax_out, std.mem.sliceAsBytes(&idf));
        return @intFromFloat(idf[0]);
    }

    /// Max candidates stepSelect can return (host buffer sizing for the engine).
    pub fn maxSelect(self: *const CudaLM) usize {
        _ = self;
        return cuda.backend.topk_lanes * cuda.backend.topk_m;
    }

    /// Stochastic decode: on-device suppress + top-k over the RAW logits (the
    /// monotonic softcap preserves the selection), then the candidates are
    /// finalized on the host, exact softcap (bit-identical tanh), suppress
    /// mask, penalties (gemma4.finalizeCandidates). Returns the candidate count.
    pub fn stepSelect(self: *CudaLM, io: std.Io, ids: []const u32, out_id: []u32, out_logit: []f32) !usize {
        return self.stepSelectPen(io, ids, &.{}, .{}, out_id, out_logit);
    }

    pub fn stepSelectPen(self: *CudaLM, io: std.Io, ids: []const u32, pen: []const sample.PenaltyEntry, sp: sample.Params, out_id: []u32, out_logit: []f32) !usize {
        try kvmod.checkRoom(self.remaining(), ids.len);
        try self.forwardDeviceLogits(io, ids);
        const be = self.be;
        const b = &self.bufs;
        const lg = b.logits.slice(0, self.cfg.vocab * 4);
        try self.suppressLogits(lg);
        const count = try be.opTopK(lg, self.cfg.vocab, &b.topk_v, &b.topk_i);
        std.debug.assert(count <= out_id.len and count <= out_logit.len);
        try be.tensorDownload(b.topk_v, std.mem.sliceAsBytes(out_logit[0..count]));
        var idx_f: [cuda.backend.topk_lanes * cuda.backend.topk_m]f32 = undefined;
        try be.tensorDownload(b.topk_i, std.mem.sliceAsBytes(idx_f[0..count]));
        for (out_id[0..count], idx_f[0..count]) |*o, f| o.* = @intFromFloat(f);
        self.lm.finalizeCandidates(out_id[0..count], out_logit[0..count], pen, sp);
        return count;
    }

    /// Prefill text tokens (no logits), for interleaving with prefillImage.
    pub fn prefill(self: *CudaLM, ids: []const u32) !void {
        try kvmod.checkRoom(self.remaining(), ids.len);
        var it = bnd.chunks(ids.len, prefill_chunk);
        while (try it.next(self)) |c| try self.embedChunk(ids[c.start..][0..c.len], .none);
    }

    /// Prefill one image's projected embeddings ([n*hidden], injected UNSCALED)
    /// at the next sequential positions. grid dims carried for interface parity.
    /// Grow every LOCAL sliding-window ring to `new_ring` rows, preserving the
    /// live window. No-op once big enough, so only the first image in a session
    /// pays for it.
    ///
    /// This is a REMAP, not a resize: a ring stores position p at row
    /// `p % ring`, so changing the modulus moves almost every live row. The live
    /// window is read out by ABSOLUTE position through the old ring
    /// (`kvmod.ringSegments`) and written back through the new one, which visits
    /// each position exactly once in both directions.
    ///
    /// It stages through host memory rather than copying device-to-device
    /// because the K/V element type is f32/f16/q8_0 and only the BYTE layout is
    /// common to all three; `dt.sizeBytes` is the single width contract, and a
    /// host round trip speaks bytes. It is one transfer of `window` rows per
    /// local layer, once per session.
    ///
    /// Host-resident layers of an armed split are remapped in `split.cache`
    /// (which mirrors the device ring layout) by the same mapping, or a promote
    /// would restore rows the device now addresses differently.
    fn growLocalRing(self: *CudaLM, new_ring: usize) !void {
        if (new_ring <= self.ring_rows) return;
        const cfg = self.cfg;
        const dt = self.kv_dtype;
        const old_ring = self.ring_rows;
        const live = liveRingRows(old_ring, self.len);

        // Absolute-position staging for one layer's K and V.
        const widest = cfg.maxKvDim();
        const stage = try self.gpa.alloc(u8, 2 * dt.sizeBytes(live * widest));
        defer self.gpa.free(stage);

        // An armed split's host shadow mirrors the ring layout, so it is rebuilt
        // at the new geometry and every host-resident layer is carried across:
        // LOCAL ones through the same remap, GLOBAL ones linearly. Built before
        // the loop because the old one is still being read from.
        var new_cache: ?kvmod.PerLayerKvCache = null;
        errdefer if (new_cache) |*c| c.deinit(self.gpa);
        if (self.split != null) {
            new_cache = try self.hostShadowCacheAt(new_ring, self.capacity, dt);
            new_cache.?.len = self.len;
            const sp = &self.split.?;
            for (0..cfg.n_layers) |l| {
                if (usesRing(cfg, l) or sp.on_gpu[l] or self.len == 0) continue;
                // GLOBAL host layer: linear rows, straight copy.
                @memcpy(new_cache.?.kRowBytes(l, 0, self.len), sp.cache.kRowBytes(l, 0, self.len));
                @memcpy(new_cache.?.vRowBytes(l, 0, self.len), sp.cache.vRowBytes(l, 0, self.len));
            }
        }

        for (0..cfg.n_layers) |l| {
            if (!usesRing(cfg, l)) continue;
            const kvd = cfg.kvDim(l);
            const row = dt.sizeBytes(kvd);
            const half = dt.sizeBytes(live * kvd);
            const ks = stage[0..half];
            const vs = stage[half..][0..half];
            const on_dev = if (self.split) |*sp| sp.on_gpu[l] else true;

            if (live > 0) {
                // Read by absolute position through the OLD ring.
                for (kvmod.ringSegments(self.len, old_ring)) |sg| {
                    if (sg.n == 0) continue;
                    const at = (sg.abs - (self.len - live)) * row;
                    if (on_dev) {
                        try self.be.tensorDownload(self.k_cache[l].buf.slice(sg.dev * row, sg.n * row), ks[at..][0 .. sg.n * row]);
                        try self.be.tensorDownload(self.v_cache[l].buf.slice(sg.dev * row, sg.n * row), vs[at..][0 .. sg.n * row]);
                    } else {
                        const sp = &self.split.?;
                        @memcpy(ks[at..][0 .. sg.n * row], sp.cache.kRowBytes(l, sg.dev, sg.n));
                        @memcpy(vs[at..][0 .. sg.n * row], sp.cache.vRowBytes(l, sg.dev, sg.n));
                    }
                }
            }

            if (on_dev) {
                self.be.growableDestroy(&self.k_cache[l]);
                self.be.growableDestroy(&self.v_cache[l]);
                const max_b = dt.sizeBytes(new_ring * kvd);
                const init_b = dt.sizeBytes(@min(self.capacity, new_ring) * kvd);
                self.k_cache[l] = try self.be.growableCreate(init_b, max_b);
                self.v_cache[l] = try self.be.growableCreate(init_b, max_b);
            }

            if (live == 0) continue;
            // Write by absolute position through the NEW ring.
            for (kvmod.ringSegments(self.len, new_ring)) |sg| {
                if (sg.n == 0) continue;
                // The new window is a superset of the old (new_ring > old_ring),
                // so clip to the positions actually staged.
                const first = @max(sg.abs, self.len - live);
                const n = (sg.abs + sg.n) -| first;
                if (n == 0) continue;
                const at = (first - (self.len - live)) * row;
                const dev = (sg.dev + (first - sg.abs)) * row;
                if (on_dev) {
                    try self.be.tensorUpload(self.k_cache[l].buf.slice(dev, n * row), ks[at..][0 .. n * row]);
                    try self.be.tensorUpload(self.v_cache[l].buf.slice(dev, n * row), vs[at..][0 .. n * row]);
                } else {
                    @memcpy(new_cache.?.kRowBytes(l, dev / row, n), ks[at..][0 .. n * row]);
                    @memcpy(new_cache.?.vRowBytes(l, dev / row, n), vs[at..][0 .. n * row]);
                }
            }
        }
        if (new_cache) |c| {
            const sp = &self.split.?;
            sp.cache.deinit(self.gpa);
            sp.cache = c;
            new_cache = null;
        }
        self.ring_rows = new_ring;
        std.log.info("[vram] LOCAL K/V rings grown {d} -> {d} rows for a {d}-token image block", .{ old_ring, new_ring, new_ring - cfg.sliding_window });
    }

    /// Grow the activation buffers to hold `rows` in one batch. No-op once big
    /// enough, so the first image in a session pays one reallocation and the
    /// rest pay nothing.
    ///
    /// Safe to reallocate between forwards because these are pure per-forward
    /// scratch: nothing carries across a call, unlike the K/V caches. The
    /// batch must not be open (this is called before `beginBatch`), or the
    /// queued kernels would still reference the freed buffers.
    fn ensureBufRows(self: *CudaLM, rows: usize) !void {
        const want = std.mem.alignForward(usize, rows, 128);
        if (want <= self.buf_rows) return;
        std.debug.assert(!self.be.batching());
        _ = self.be.ctx.api.cuStreamSynchronize(self.be.ctx.stream);
        self.bufs.deinit(self.be);
        self.bufs = try Bufs.init(self.be, self.cfg, want);
        self.buf_rows = want;
        std.log.info("[vram] activation buffers grown to {d} rows for a {d}-token image block", .{ want, rows });
    }

    pub fn prefillImage(self: *CudaLM, embeds: []const f32, grid_w: usize, grid_h: usize) !void {
        try kvmod.checkRoom(self.remaining(), embeds.len / self.cfg.hidden);
        _ = grid_w;
        _ = grid_h;
        const cfg = self.cfg;
        const total = embeds.len / cfg.hidden;
        if (cfg.variant == .muse_glimmer) {
            // Causal image tokens: chunk like text, no ring or buffer growth.
            var off: usize = 0;
            while (off < total) {
                try bnd.check(self);
                const n: usize = @min(prefill_chunk, total - off);
                try self.forwardRows(embeds[off * cfg.hidden ..][0 .. n * cfg.hidden], .none);
                off += n;
            }
            return;
        }
        // A bidirectional image block must be one batch (a later chunk's KV is
        // not committed when an earlier chunk runs); it fits in maxBatch rows.
        std.debug.assert(total <= cfg.maxBatch());
        // First image in this session: the buffers and the LOCAL rings were both
        // sized for text. Rings first -- it reallocates K/V, and doing it after
        // the buffers would leave a wider activation set alive across the churn
        // for no reason.
        try self.growLocalRing(localRingMax(cfg));
        try self.ensureBufRows(total);
        self.bidir_prefill = true;
        defer self.bidir_prefill = false;
        try self.forwardRows(embeds, .none);
    }

    /// Where a forward leaves the last row's logits: nowhere (prefill), a host
    /// buffer (download + finalize, the CPU-sampling path), or resident on
    /// the device in bufs.logits, RAW (no softcap/suppress), for the GPU
    /// sampling path, which suppresses on-device and finalizes the downloaded
    /// candidates host-side (gemma4.finalizeCandidates).
    const LogitsOut = union(enum) { none, host: []f32, device };

    fn embedChunk(self: *CudaLM, ids: []const u32, out: LogitsOut) !void {
        const cfg = self.cfg;
        const n = ids.len;
        const x = try self.gpa.alloc(f32, n * cfg.hidden);
        defer self.gpa.free(x);
        try qwen3.embedTokens(self.lm.embed, ids, x);
        if (cfg.embed_norm) {
            ops.norm.rmsNormUnit(x, x, cfg.hidden, cfg.rms_eps);
        } else {
            const scale = cfg.embedScale();
            for (x) |*v| v.* *= scale;
        }
        try self.forwardRows(x, out);
    }

    /// One batched forward over `n` pre-embedded rows at positions [len, len+n).
    /// When `logits` is set the last row's final-normed hidden feeds the LM head
    /// (then tanh softcap + suppress-token masking, host-side). Advances len.
    // --- transformer_gpu.decoderLayer stepper methods (faithful lift of the
    // former forwardRows loop). gemma4 has PER-LAYER geometry, so the
    // geometry-sensitive ops take `l` and read cfg.headDim(l)/nKv(l)/qDim(l). ---

    pub fn normInput(self: *CudaLM, layer: anytype, seq: usize) !void {
        const cfg = self.cfg;
        try self.be.qkNorm(self.bufs.x, self.bufs.normed, try nbuf(self.be, layer.input_norm), seq, cfg.hidden, cfg.rms_eps);
    }
    pub fn projectQKV(self: *CudaLM, l: usize, layer: anytype, seq: usize) !void {
        const cfg = self.cfg;
        const b = &self.bufs;
        const kv_dim = cfg.kvDim(l);
        const group = if (layer.attn_gate) |gw|
            &.{ layer.q, layer.k, layer.v orelse layer.k, gw }
        else
            &.{ layer.q, layer.k, layer.v orelse layer.k };
        const g = try lin_cuda.prep(self.be, self.lin_plan, b.normed, seq, cfg.hidden, group);
        try lin_cuda.gemm(self.be, self.lin_plan, g, b.q, layer.q, null);
        try lin_cuda.gemm(self.be, self.lin_plan, g, b.k, layer.k, null);
        // V: its own projection, or (global layers) the RAW K projection copied
        // BEFORE k_norm/rope mutate k.
        if (layer.v) |vw| {
            try lin_cuda.gemm(self.be, self.lin_plan, g, b.v, vw, null);
        } else {
            try self.be.tensorCopy(b.v, 0, b.k, 0, seq * kv_dim * 4);
        }
        if (layer.attn_gate != null) self.qkv_group = g;
    }
    pub fn normQK(self: *CudaLM, l: usize, layer: anytype, seq: usize) !void {
        const cfg = self.cfg;
        const b = &self.bufs;
        const hd = cfg.headDim(l);
        if (cfg.variant == .muse_glimmer and !(cfg.nope_global and cfg.isGlobal(l))) {
            // Muse weights keep the GGUF NORM layout and rope rotates adjacent
            // pairs: fuse per-head norm + interleaved rope in one pass (applyRope
            // then skips Muse), including the position offset for cached steps.
            const global = cfg.isGlobal(l);
            const freqs = if (global) self.freqs_global else self.freqs_local;
            const sin_off = if (global) self.sin_off_global else self.sin_off_local;
            try self.be.normRope(b.q, b.q, try nbuf(self.be, layer.q_norm), freqs, .{ .rows = seq * cfg.n_heads, .dim = hd, .heads = cfg.n_heads, .pairs = hd / 2, .sin_off = sin_off, .eps = cfg.rms_eps, .pos0 = self.len, .interleaved = true });
            try self.be.normRope(b.k, b.k, try nbuf(self.be, layer.k_norm), freqs, .{ .rows = seq * cfg.nKv(l), .dim = hd, .heads = cfg.nKv(l), .pairs = hd / 2, .sin_off = sin_off, .eps = cfg.rms_eps, .pos0 = self.len, .interleaved = true });
            return;
        }
        try self.be.qkNorm(b.q, b.q, try nbuf(self.be, layer.q_norm), seq * cfg.n_heads, hd, cfg.rms_eps);
        try self.be.qkNorm(b.k, b.k, try nbuf(self.be, layer.k_norm), seq * cfg.nKv(l), hd, cfg.rms_eps);
    }
    pub fn normV(self: *CudaLM, l: usize, seq: usize) !void {
        const cfg = self.cfg;
        // Weightless RMS over head_dim (shared `ones` weight buffer).
        try self.be.qkNorm(self.bufs.v, self.bufs.v, self.ones, seq * cfg.nKv(l), cfg.headDim(l), cfg.rms_eps);
    }
    pub fn applyRope(self: *CudaLM, l: usize, seq: usize, pos0: usize) !void {
        const cfg = self.cfg;
        const b = &self.bufs;
        const global = cfg.isGlobal(l);
        if (cfg.variant == .muse_glimmer) return; // fused interleaved norm+rope in normQK
        if (cfg.nope_global and global) return;
        const freqs = if (global) self.freqs_global else self.freqs_local;
        const sin_off = if (global) self.sin_off_global else self.sin_off_local;
        const hd = cfg.headDim(l);
        try self.be.ropeHalf(b.q, freqs, seq, cfg.n_heads, hd / 2, sin_off, pos0);
        try self.be.ropeHalf(b.k, freqs, seq, cfg.nKv(l), hd / 2, sin_off, pos0);
    }
    /// Store `n` K/V elements from `src` (+`src_off` elems) into cache buffer
    /// `dst` at row-element offset `dst_off`. f32 caches copy raw; f16/q8_0
    /// caches convert the f32 projection on store (opStoreKvF16/Q8). All
    /// offsets and `n` are element counts (dtype-agnostic).
    fn storeKv(self: *CudaLM, dst: Buf, dst_off: usize, src: Buf, src_off: usize, n: usize) !void {
        switch (self.kv_dtype) {
            .f16 => try self.be.opStoreKvF16(dst, dst_off, src, src_off, n),
            .q8_0 => try self.be.opStoreKvQ8(dst, dst_off, src, src_off, n),
            .f32 => try self.be.tensorCopy(dst, dst_off * 4, src, src_off * 4, n * 4),
        }
    }

    pub fn appendKV(self: *CudaLM, l: usize, seq: usize, pos0: usize) !void {
        const cfg = self.cfg;
        const b = &self.bufs;
        const kv_dim = cfg.kvDim(l);
        if (!usesRing(cfg, l)) {
            try self.storeKv(self.k_cache[l].buf, pos0 * kv_dim, b.k, 0, seq * kv_dim);
            try self.storeKv(self.v_cache[l].buf, pos0 * kv_dim, b.v, 0, seq * kv_dim);
            return;
        }
        // LOCAL layer: write into the ring at row pos0%ring, splitting the copy
        // when it wraps the ring boundary (seq <= max_batch < ring, so at most
        // one wrap).
        const ring = self.ring_rows;
        const start = pos0 % ring;
        const first = @min(seq, ring - start);
        try self.storeKv(self.k_cache[l].buf, start * kv_dim, b.k, 0, first * kv_dim);
        try self.storeKv(self.v_cache[l].buf, start * kv_dim, b.v, 0, first * kv_dim);
        if (first < seq) {
            const rest = seq - first;
            try self.storeKv(self.k_cache[l].buf, 0, b.k, first * kv_dim, rest * kv_dim);
            try self.storeKv(self.v_cache[l].buf, 0, b.v, first * kv_dim, rest * kv_dim);
        }
    }
    pub fn attention(self: *CudaLM, l: usize, seq: usize, pos0: usize) !void {
        const cfg = self.cfg;
        const b = &self.bufs;
        const ns: usize = if (seq == 1) nsplit else nsplit_prefill;
        const window: usize = if (cfg.isGlobal(l)) 0 else cfg.sliding_window;
        const ring: usize = if (usesRing(cfg, l)) self.ring_rows else 0;
        // TP_DUMP_ATTN: the exact shape of every attention call. Two callers
        // that disagree on the result must first be asked whether they are even
        // making the same call.
        if (l == 0 and std.c.getenv("TP_DUMP_ATTN") != null) {
            std.debug.print("[attn l={d}] len={d} seq={d} heads={d} kv={d} hd={d} ns={d} window={d} ring={d} bidir={} kvfmt={t}\n", .{
                l, pos0 + 1, seq, cfg.n_heads, cfg.nKv(l), cfg.headDim(l), ns, window, ring, self.bidir_prefill, kvFmt(self.kv_dtype),
            });
        }
        try self.be.opAttnDecode(b.q, self.k_cache[l].buf, self.v_cache[l].buf, b.attn, b.attn_scratch, pos0 + 1, seq, cfg.n_heads, cfg.nKv(l), cfg.headDim(l), ns, cfg.attn_scale, window, ring, self.bidir_prefill, kvFmt(self.kv_dtype));
    }
    pub fn projectO(self: *CudaLM, l: usize, layer: anytype, seq: usize) !void {
        _ = l;
        try lin_cuda.linear(self.be, self.lin_plan, self.bufs.t, self.bufs.attn, seq, layer.o, null);
    }
    pub fn postAttnNorm(self: *CudaLM, layer: anytype, seq: usize) !void {
        const cfg = self.cfg;
        try self.be.qkNorm(self.bufs.t, self.bufs.t, try nbuf(self.be, layer.post_attn_norm), seq, cfg.hidden, cfg.post_norm_eps);
    }
    /// Fused post-attention norm + residual add into `x`.
    pub fn postAttnNormFuse(self: *CudaLM, layer: anytype, seq: usize) !void {
        const cfg = self.cfg;
        try self.be.qkNormAdd(self.bufs.t, self.bufs.x, try nbuf(self.be, layer.post_attn_norm), seq, cfg.hidden, cfg.post_norm_eps);
    }
    pub fn addResidual(self: *CudaLM, seq: usize) !void {
        try self.be.opAdd(self.bufs.x, self.bufs.t, seq * self.cfg.hidden);
    }
    pub fn normPreFfn(self: *CudaLM, layer: anytype, seq: usize) !void {
        const cfg = self.cfg;
        try self.be.qkNorm(self.bufs.x, self.bufs.normed, try nbuf(self.be, layer.pre_ffn_norm), seq, cfg.hidden, cfg.rms_eps);
    }
    pub fn projectGateUp(self: *CudaLM, layer: anytype, seq: usize) !void {
        const b = &self.bufs;
        const g = try lin_cuda.prep(self.be, self.lin_plan, b.normed, seq, self.cfg.hidden, &.{ layer.gate, layer.up });
        try lin_cuda.gemm(self.be, self.lin_plan, g, b.gate, layer.gate, null);
        try lin_cuda.gemm(self.be, self.lin_plan, g, b.up, layer.up, null);
    }
    pub fn activate(self: *CudaLM, comptime act: transformer.Activation, seq: usize) !void {
        const n = seq * self.cfg.intermediate;
        switch (act) {
            .silu_mul => try self.be.siluMul(self.bufs.gate, self.bufs.up, n),
            .gelu_tanh_mul => try self.be.geluMul(self.bufs.gate, self.bufs.up, n),
        }
    }
    pub fn projectDown(self: *CudaLM, layer: anytype, seq: usize) !void {
        try lin_cuda.linear(self.be, self.lin_plan, self.bufs.t, self.bufs.gate, seq, layer.down, null);
    }
    pub fn postFfnNorm(self: *CudaLM, layer: anytype, seq: usize) !void {
        const cfg = self.cfg;
        try self.be.qkNorm(self.bufs.t, self.bufs.t, try nbuf(self.be, layer.post_ffn_norm), seq, cfg.hidden, cfg.post_norm_eps);
    }
    /// Fused post-FFN norm + residual add into `x`.
    pub fn postFfnNormFuse(self: *CudaLM, layer: anytype, seq: usize) !void {
        const cfg = self.cfg;
        try self.be.qkNormAdd(self.bufs.t, self.bufs.x, try nbuf(self.be, layer.post_ffn_norm), seq, cfg.hidden, cfg.post_norm_eps);
    }
    pub fn outScale(self: *CudaLM, layer: anytype, seq: usize) !void {
        if (layer.out_scale != 1.0) try self.be.opScale(self.bufs.x, layer.out_scale, seq * self.cfg.hidden);
    }
    pub fn projectAttnGate(self: *CudaLM, l: usize, layer: anytype, seq: usize) !void {
        _ = l;
        if (self.qkv_group) |g| {
            self.qkv_group = null;
            try lin_cuda.gemm(self.be, self.lin_plan, g, self.bufs.gate, layer.attn_gate.?, null);
        } else {
            try lin_cuda.linear(self.be, self.lin_plan, self.bufs.gate, self.bufs.normed, seq, layer.attn_gate.?, null);
        }
    }
    pub fn gateAttn(self: *CudaLM, l: usize, seq: usize) !void {
        try self.be.sigmoidMul(self.bufs.attn, self.bufs.gate, seq * self.cfg.qDim(l));
    }

    /// Forward a batch, offloading layers to the CPU and retrying if the device
    /// OOMs, so VRAM pressure degrades to a hybrid split instead of failing.
    /// Safe at this boundary: a failed `forwardRowsOnce` aborts its batch
    /// (errdefer) and does NOT advance `self.len`, so migrating layers (which
    /// copies only committed KV `[0,len)`) and re-running is idempotent. Each
    /// OOM round moves a few layers to bound the retries; if nothing is left to
    /// migrate, the request genuinely can't fit and the OOM propagates.
    fn forwardRows(self: *CudaLM, x_host: []const f32, out: LogitsOut) !void {
        // Draw the batch's weight perturbation here rather than in each of the
        // three drivers above (step / forwardDeviceLogits / prefill) or in
        // prefillImage: this is the one point every one of them funnels through,
        // so a driver added later cannot silently skip it. Outside the retry loop,
        // so an OOM retry re-runs the batch against the SAME perturbed weights.
        // No-op while sigma is 0. See cuda/wnoise.zig.
        self.be.weight_noise.tick();
        while (true) {
            return self.forwardRowsOnce(x_host, out) catch |err| switch (err) {
                error.DeviceOutOfMemory, error.OutOfMemory => {
                    try self.ensureOffloadArmed();
                    var moved: usize = 0;
                    while (moved < 4) : (moved += 1) {
                        if (!(try residency.migrateNext(self))) break;
                    }
                    if (moved == 0) return err; // nothing left on the GPU to move
                    std.log.info("[vram] forward OOM at ctx {d}: offloaded {d} layer(s) to CPU, retrying", .{ self.len, moved });
                    continue;
                },
                else => return err,
            };
        }
    }

    fn forwardRowsOnce(self: *CudaLM, x_host: []const f32, out: LogitsOut) !void {
        const be = self.be;
        const cfg = self.cfg;
        const b = &self.bufs;
        const n = x_host.len / cfg.hidden;
        const eps = cfg.rms_eps;
        const pos0 = self.len;
        std.debug.assert(n >= 1 and n <= self.buf_rows and n <= self.remaining());

        try be.tensorUpload(b.x.slice(0, n * cfg.hidden * 4), std.mem.sliceAsBytes(x_host));

        try be.beginBatch();
        errdefer if (be.batching()) be.abortBatch();

        // Hybrid split: each chunk begins with the hidden on the device (bufs.x).
        if (self.split) |*sp| sp.on_host = false;

        for (self.lm.layers, 0..) |*layer, l| {
            // Hybrid CPU/GPU split: run host-resident layers on the CPU via the
            // shared gemma4.layerForward, ferrying the hidden across the
            // device<->host boundary only when residency changes.
            if (self.split) |*sp| {
                if (!sp.on_gpu[l]) {
                    if (!sp.on_host) {
                        try be.tensorDownload(b.x.slice(0, n * cfg.hidden * 4), std.mem.sliceAsBytes(sp.hx[0 .. n * cfg.hidden]));
                        sp.on_host = true;
                    }
                    const host_io = self.io orelse return error.SplitIoUnset;
                    try gemma4.layerForward(host_io, self.gpa, cfg, layer, sp.hx[0 .. n * cfg.hidden], n, sp.rope.get(0), sp.rope.get(1), &sp.cache, l, self.bidir_prefill, &sp.scratch);
                    continue;
                }
                if (sp.on_host) {
                    try be.tensorUpload(b.x.slice(0, n * cfg.hidden * 4), std.mem.sliceAsBytes(sp.hx[0 .. n * cfg.hidden]));
                    sp.on_host = false;
                }
            }
            if (cfg.attn_gate) {
                try transformer_gpu.decoderLayer(transformer.muse_glimmer_spec, self, layer, l, n, pos0);
            } else {
                try transformer_gpu.decoderLayer(transformer.gemma4_spec, self, layer, l, n, pos0);
            }
        }

        // If the last layers ran on the host (the descending order migrates
        // the last layers first, so this is the common case), bring the final
        // hidden back to the device for the LM head.
        if (self.split) |*sp| if (sp.on_host) {
            try be.tensorUpload(b.x.slice(0, n * cfg.hidden * 4), std.mem.sliceAsBytes(sp.hx[0 .. n * cfg.hidden]));
            sp.on_host = false;
        };

        if (out != .none) {
            const h = cfg.hidden;
            try be.qkNorm(b.x.slice((n - 1) * h * 4, h * 4), b.t, try nbuf(be, self.lm.final_norm), 1, h, eps);
            try self.lmHead(b.logits, b.t);
            try be.endBatch();
            self.len += n;
            if (self.split) |*sp| sp.cache.commit(n); // keep host len == device len
            switch (out) {
                .host => |dst| {
                    try be.tensorDownload(b.logits.slice(0, cfg.vocab * 4), std.mem.sliceAsBytes(dst));
                    self.lm.finalizeLogits(dst); // tanh softcap + suppress tokens
                },
                .device => {}, // RAW logits stay resident for the GPU sampling path
                .none => unreachable,
            }
        } else {
            try be.endBatch();
            self.len += n;
            if (self.split) |*sp| sp.cache.commit(n);
        }
    }

    /// Which layer the coming launches belong to, for the weight-noise curve.
    /// Called by `transformer_gpu.decoderLayer*`.
    pub fn noiseAtLayer(self: *CudaLM, l: usize) void {
        self.be.weight_noise.atLayer(l);
    }

    fn lmHead(self: *CudaLM, y: Buf, x: Buf) !void {
        // The head is the far end of the curve (t = 1), so a curve that decays in
        // depth leaves token selection alone, which is what keeps a heavily
        // perturbed model fluent instead of gibbering.
        self.be.weight_noise.atHead();
        try lin_cuda.linear(self.be, self.lin_plan, y, x, 1, self.lm.head, null);
    }
};

const Bufs = struct {
    x: Buf,
    normed: Buf,
    q: Buf,
    k: Buf,
    v: Buf,
    attn: Buf,
    gate: Buf,
    up: Buf,
    t: Buf,
    attn_scratch: Buf,
    logits: Buf,
    argmax_v: Buf,
    argmax_i: Buf,
    argmax_out: Buf,
    topk_v: Buf,
    topk_i: Buf,

    fn init(be: *Backend, cfg: gemma4.Config, rows: usize) !Bufs {
        // Height in rows, already 128-aligned by the caller (opMatmulQuant pads
        // its output rows to a multiple of 128, so GEMM-output buffers must
        // reserve the padded height).
        const pc = rows;
        // The flash-split scratch row is (hd+4) f32; size it for the larger
        // (global) head_dim so both local and global attention fit.
        const hd_max = @max(cfg.head_dim_global, cfg.head_dim_local);
        var self: Bufs = undefined;
        var created: usize = 0;
        errdefer inline for (@typeInfo(Bufs).@"struct".field_names, 0..) |name, i| {
            if (i < created) be.tensorDestroy(&@field(self, name));
        };
        const sizes = [_]usize{
            pc * cfg.hidden, // x
            pc * cfg.hidden, // normed
            pc * cfg.maxQDim(), // q
            pc * cfg.maxKvDim(), // k
            pc * cfg.maxKvDim(), // v
            pc * cfg.maxQDim(), // attn
            pc * cfg.intermediate, // gate
            pc * cfg.intermediate, // up
            pc * cfg.hidden, // t
            @max(cfg.n_heads * nsplit, pc * cfg.n_heads * nsplit_prefill) * (hd_max + 4), // attn_scratch
            cfg.vocab, // logits
            4096, // argmax_v (>= opArgmax lane count)
            4096, // argmax_i
            1, // argmax_out (1 id)
            cuda.backend.topk_lanes * cuda.backend.topk_m, // topk_v
            cuda.backend.topk_lanes * cuda.backend.topk_m, // topk_i
        };
        inline for (@typeInfo(Bufs).@"struct".field_names, 0..) |name, i| {
            be.noteBuf(name, sizes[i] * 4);
            @field(self, name) = try be.tensorCreate(sizes[i] * 4);
            created = i + 1;
        }
        return self;
    }

    fn deinit(self: *Bufs, be: *Backend) void {
        inline for (@typeInfo(Bufs).@"struct".field_names) |name| be.tensorDestroy(&@field(self, name));
        self.* = undefined;
    }
};

// Gated on -Dintegration + a CUDA device + the real 12B checkpoint: greedy
// regeneration after `restoreCheckpoint` must be TOKEN-IDENTICAL. Geometry as
// in the gemma3_cuda test: prompt > ring (wrapped) and generation > ring slack,
// so the discarded response OVERWRITES live-window rows that only the
// checkpoint's ring snapshot can bring back. Also re-runs under a
// mid-conversation CPU split (wholesale ring migrate + owner-aware restore),
// asserting repeatability there and bit-identity again after promoting back
// (hybrid CPU/GPU arithmetic isn't guaranteed bit-identical to all-GPU, so the
// split leg can't compare to seq1 directly, mirrors the gemma3_cuda test).
test "checkpoint restore regenerates token-identical on the real model" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const test_gate = @import("../test_gate.zig");
    const Gguf = @import("tp_core").gguf.Gguf;
    const path = "/home/qt/genai/lmstudio/models/gemma-4-12b-it-qat-q4_0.gguf";
    try test_gate.requireModelFile(io, path);
    const be = try test_device.cudaBackend(gpa);
    defer be.deinit();

    var g = try Gguf.open(gpa, io, path);
    defer g.deinit();
    var lm = try gemma4.Model.load(gpa, &g);
    defer lm.deinit();

    const ring = localRingText(lm.cfg); // the session's ring until an image arrives
    const prompt_len = ring + 64;
    const n_gen = (ring - lm.cfg.sliding_window) + 64;
    const total = prompt_len + n_gen + 8;
    var model = try CudaLM.init(gpa, be, &lm, .{ .initial = total, .max = total });
    defer model.deinit();

    const prompt = try gpa.alloc(u32, prompt_len);
    defer gpa.free(prompt);
    for (prompt, 0..) |*t, i| t.* = @intCast(1000 + (i * 37) % 50000);
    try model.prefill(prompt[0 .. prompt.len - 1]);
    const q = model.cached();
    const snap = try gpa.alloc(u8, model.checkpointBytes());
    defer gpa.free(snap);
    try model.checkpoint(snap);

    const seq1 = try gpa.alloc(u32, n_gen);
    defer gpa.free(seq1);
    var cur: u32 = prompt[prompt.len - 1];
    for (seq1) |*t| {
        cur = try model.stepArgmax(io, &.{cur});
        t.* = cur;
    }

    try model.restoreCheckpoint(snap, q);
    try std.testing.expectEqual(q, model.cached());
    const seq2 = try gpa.alloc(u32, n_gen);
    defer gpa.free(seq2);
    cur = prompt[prompt.len - 1];
    for (seq2) |*t| {
        cur = try model.stepArgmax(io, &.{cur});
        t.* = cur;
    }
    try std.testing.expectEqualSlices(u32, seq1, seq2);

    // Mid-conversation split: migrate a slice of layers to the host, restore,
    // and assert two restored continuations agree (repeatability).
    try model.enableCpuSplit(.tail, std.math.maxInt(u64), true);
    model.io = io; // the session owner's contract (host layers need it)
    try model.offloadToBudget(be.deviceUsed() * 4 / 5);
    try model.restoreCheckpoint(snap, q);
    const seq3 = try gpa.alloc(u32, n_gen);
    defer gpa.free(seq3);
    cur = prompt[prompt.len - 1];
    for (seq3) |*t| {
        cur = try model.stepArgmax(io, &.{cur});
        t.* = cur;
    }
    try model.restoreCheckpoint(snap, q);
    const seq4 = try gpa.alloc(u32, n_gen);
    defer gpa.free(seq4);
    cur = prompt[prompt.len - 1];
    for (seq4) |*t| {
        cur = try model.stepArgmax(io, &.{cur});
        t.* = cur;
    }
    try std.testing.expectEqualSlices(u32, seq3, seq4);

    // Promote everything back and restore once more: the rings round-trip
    // host->device wholesale, so an owner-misdirected restore would now surface
    // as divergence from the all-GPU baseline.
    _ = try model.promoteLayers(std.math.maxInt(u64));
    try model.restoreCheckpoint(snap, q);
    const seq5 = try gpa.alloc(u32, n_gen);
    defer gpa.free(seq5);
    cur = prompt[prompt.len - 1];
    for (seq5) |*t| {
        cur = try model.stepArgmax(io, &.{cur});
        t.* = cur;
    }
    try std.testing.expectEqualSlices(u32, seq1, seq5);

    // f16 KV variant: rebuild the cache at f16 (context cleared, host shadow
    // rebuilt at f16 too, the split stays armed), re-prefill, and repeat the
    // checkpoint round-trip, the ring snapshot/restore is dtype-agnostic byte
    // copies, but the dtype-scaled byte sizing must agree.
    try model.reinitCache(.f16);
    try model.prefill(prompt[0 .. prompt.len - 1]);
    const q16 = model.cached();
    const snap16 = try gpa.alloc(u8, model.checkpointBytes());
    defer gpa.free(snap16);
    try model.checkpoint(snap16);
    const seq6 = try gpa.alloc(u32, n_gen);
    defer gpa.free(seq6);
    cur = prompt[prompt.len - 1];
    for (seq6) |*t| {
        cur = try model.stepArgmax(io, &.{cur});
        t.* = cur;
    }
    try model.restoreCheckpoint(snap16, q16);
    const seq7 = try gpa.alloc(u32, n_gen);
    defer gpa.free(seq7);
    cur = prompt[prompt.len - 1];
    for (seq7) |*t| {
        cur = try model.stepArgmax(io, &.{cur});
        t.* = cur;
    }
    try std.testing.expectEqualSlices(u32, seq6, seq7);

    // f16 + split: the host shadow stores packed f16 (byte-identical to the
    // device rings), so migrate + owner-aware restore must stay exact within
    // the f16 session (repeatability across two restored continuations).
    try model.offloadToBudget(be.deviceUsed() * 4 / 5);
    try model.restoreCheckpoint(snap16, q16);
    const seq8 = try gpa.alloc(u32, n_gen);
    defer gpa.free(seq8);
    cur = prompt[prompt.len - 1];
    for (seq8) |*t| {
        cur = try model.stepArgmax(io, &.{cur});
        t.* = cur;
    }
    try model.restoreCheckpoint(snap16, q16);
    const seq9 = try gpa.alloc(u32, n_gen);
    defer gpa.free(seq9);
    cur = prompt[prompt.len - 1];
    for (seq9) |*t| {
        cur = try model.stepArgmax(io, &.{cur});
        t.* = cur;
    }
    try std.testing.expectEqualSlices(u32, seq8, seq9);

    // q8_0 KV variant: rebuild the cache at q8_0 (host shadow rebuilt too),
    // re-prefill, and repeat the checkpoint round-trip, the ring snapshots
    // stay raw byte copies of the ggml blocks at the block-aware size.
    _ = try model.promoteLayers(std.math.maxInt(u64));
    try model.reinitCache(.q8_0);
    try model.prefill(prompt[0 .. prompt.len - 1]);
    const q8 = model.cached();
    const snap8 = try gpa.alloc(u8, model.checkpointBytes());
    defer gpa.free(snap8);
    try model.checkpoint(snap8);
    const seq10 = try gpa.alloc(u32, n_gen);
    defer gpa.free(seq10);
    cur = prompt[prompt.len - 1];
    for (seq10) |*t| {
        cur = try model.stepArgmax(io, &.{cur});
        t.* = cur;
    }
    // Offload most layers mid-session, restore, and regenerate twice: the
    // owner-aware ring restore + host-shadow attention must be repeatable.
    try model.offloadToBudget(be.deviceUsed() * 4 / 5);
    try model.restoreCheckpoint(snap8, q8);
    const seq11 = try gpa.alloc(u32, n_gen);
    defer gpa.free(seq11);
    cur = prompt[prompt.len - 1];
    for (seq11) |*t| {
        cur = try model.stepArgmax(io, &.{cur});
        t.* = cur;
    }
    try model.restoreCheckpoint(snap8, q8);
    const seq12 = try gpa.alloc(u32, n_gen);
    defer gpa.free(seq12);
    cur = prompt[prompt.len - 1];
    for (seq12) |*t| {
        cur = try model.stepArgmax(io, &.{cur});
        t.* = cur;
    }
    try std.testing.expectEqualSlices(u32, seq11, seq12);
}

// The initial split plan must respect the card's LIVE free VRAM, not just the
// abstract budget: with most of the card occupied (another process, a resident
// image model), a generous budget must still plan layers onto the host,
// planning them all resident faults at the first prefill instead (weight
// uploads + lazy PTX JIT collide at zero free). Mirrors the gemma3_cuda test.
test "cpu split plan respects live free VRAM" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const test_gate = @import("../test_gate.zig");
    const Gguf = @import("tp_core").gguf.Gguf;
    const path = "/home/qt/genai/lmstudio/models/gemma-4-12b-it-qat-q4_0.gguf";
    try test_gate.requireModelFile(io, path);
    const be = try test_device.cudaBackend(gpa);
    defer be.deinit();

    var g = try Gguf.open(gpa, io, path);
    defer g.deinit();
    var lm = try gemma4.Model.load(gpa, &g);
    defer lm.deinit();
    var model = try CudaLM.init(gpa, be, &lm, .{ .initial = 64, .max = 256 });
    defer model.deinit();

    // Leave ~3 GiB free: far less than the checkpoint's layer weights, so a
    // live-aware plan MUST place some layers on the host.
    var balloon = try test_gate.VramBalloon.inflateToFree(gpa, be, 3 << 30);
    defer balloon.deinit();

    try model.enableCpuSplit(.attn, 1 << 40, true); // budget far beyond the card
    errdefer std.debug.print("n_cpu={d}, free={d} MiB\n", .{
        if (model.split) |sp| sp.n_cpu else 0, be.ctx.freeMiB(),
    });
    try std.testing.expect(model.split != null);
    try std.testing.expect(model.split.?.n_cpu > 0);
}

// A hybrid split's host layers can run BEFORE any step(): the tp-gui turn flow
// prefills first, and an over-budget model has host layers from init. With the
// stepper's `io` unseeded that must fail closed (error.SplitIoUnset), and work
// once the session owner seeds it (engine/chat.zig Session.init does).
test "cpu split prefill before any step needs a seeded io" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const test_gate = @import("../test_gate.zig");
    const Gguf = @import("tp_core").gguf.Gguf;
    const path = "/home/qt/genai/lmstudio/models/gemma-4-12b-it-qat-q4_0.gguf";
    try test_gate.requireModelFile(io, path);
    const be = try test_device.cudaBackend(gpa);
    defer be.deinit();

    var g = try Gguf.open(gpa, io, path);
    defer g.deinit();
    var lm = try gemma4.Model.load(gpa, &g);
    defer lm.deinit();
    var model = try CudaLM.init(gpa, be, &lm, .{ .initial = 128, .max = 256 });
    defer model.deinit();

    // A budget below the weight total statically places tail layers on the
    // host right away (kept small so the Debug host prefill stays quick).
    try model.enableCpuSplit(.tail, 5 << 30, true);
    try std.testing.expect(model.split.?.n_cpu > 0);

    var prompt: [24]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast(1000 + (i * 37) % 50000);
    try std.testing.expectError(error.SplitIoUnset, model.prefill(prompt[0 .. prompt.len - 1]));
    try std.testing.expectEqual(@as(usize, 0), model.cached());

    model.io = io; // the session owner's contract (tp-gui seeds this at init)
    try model.prefill(prompt[0 .. prompt.len - 1]);
    try std.testing.expectEqual(prompt.len - 1, model.cached());
    const next = try model.stepArgmax(io, prompt[prompt.len - 1 ..]);
    try std.testing.expect(next < lm.cfg.vocab);
}

/// One text prefill + one image block + a step, on a fresh model, returning the
/// final RAW logits. `pregrow` sizes the activation buffers for the image block
/// BEFORE any forward, i.e. the way they were sized unconditionally before
/// `ensureBufRows` existed. Also reports the buffer height before and after the
/// image, so the caller can assert the grow actually happened.
const ImageRun = struct { rows_before: usize, rows_after: usize, ring_after: usize };

fn imageRunForTest(
    gpa: std.mem.Allocator,
    io: std.Io,
    be: *Backend,
    lm: *const gemma4.Model,
    pregrow: bool,
    prompt_len: usize,
    logits: []f32,
) !ImageRun {
    const cfg = lm.cfg;
    const n_img = cfg.image_budget;
    const total = prompt_len + n_img + 8;
    std.debug.assert(prompt_len > localRingText(cfg)); // the ring must have wrapped
    var model = try CudaLM.init(gpa, be, lm, .{ .initial = total, .max = total });
    defer model.deinit();
    if (pregrow) {
        // How the session looked before either lazy path existed: rings and
        // buffers sized for the image block from the very first token.
        try model.growLocalRing(localRingMax(cfg));
        try model.ensureBufRows(bufRows(cfg));
    }

    const prompt = try gpa.alloc(u32, prompt_len);
    defer gpa.free(prompt);
    for (prompt, 0..) |*t, i| t.* = @intCast(1000 + (i * 37) % 50000);
    try model.prefill(prompt);
    const rows_before = model.buf_rows;

    // Synthetic embeddings: the tower is irrelevant here, what is under test is
    // the stepper's buffer sizing, and a deterministic block isolates it.
    const embeds = try gpa.alloc(f32, n_img * cfg.hidden);
    defer gpa.free(embeds);
    for (embeds, 0..) |*e, i| e.* = @sin(@as(f32, @floatFromInt(i % 977)) * 0.031) * 0.5;
    try model.prefillImage(embeds, 16, 16);

    try model.step(io, &.{prompt[prompt.len - 1]}, logits);
    return .{ .rows_before = rows_before, .rows_after = model.buf_rows, .ring_after = model.ring_rows };
}

// Gated on -Dintegration + a CUDA device + the real 12B checkpoint: an image
// block arriving in a session that started TEXT-ONLY must produce exactly the
// logits it would have produced had the activation buffers been sized for the
// image all along.
//
// The buffers now start at the text prefill chunk and `ensureBufRows`
// reallocates them on the first image, which is what lets a conversation with no
// images avoid carrying the vision budget. That reallocation is the ONLY
// difference between the two runs, so any divergence is the reallocation: a
// stale pointer, a batch left open across the free, or a height that did not
// grow.
//
// Compares LOGITS, not sampled tokens. A whole image block dominates a short
// prompt, so the argmax is the same under perturbations the logits catch easily
// -- an earlier version of this test compared tokens and passed with a
// deliberately corrupted prompt.
test "an image block after a text-only start matches buffers sized for it up front" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const test_gate = @import("../test_gate.zig");
    const Gguf = @import("tp_core").gguf.Gguf;
    const path = "/home/qt/genai/lmstudio/models/gemma-4-12b-it-qat-q4_0.gguf";
    try test_gate.requireModelFile(io, path);
    const be = try test_device.cudaBackend(gpa);
    defer be.deinit();

    var g = try Gguf.open(gpa, io, path);
    defer g.deinit();
    var lm = try gemma4.Model.load(gpa, &g);
    defer lm.deinit();

    // The image block must exceed the text height, or this exercises no grow.
    try std.testing.expect(bufRows(lm.cfg) > textBufRows());

    const lazy = try gpa.alloc(f32, lm.cfg.vocab);
    defer gpa.free(lazy);
    const eager = try gpa.alloc(f32, lm.cfg.vocab);
    defer gpa.free(eager);

    // Sequentially, not side by side: two of these models do not fit on the card.
    // Prompt longer than the TEXT ring, so it has already wrapped when the image
    // arrives: that is the case `growLocalRing` exists for, and the one a plain
    // block copy would get wrong.
    const prompt_len = localRingText(lm.cfg) + 300;
    const a = try imageRunForTest(gpa, io, be, &lm, false, prompt_len, lazy);
    const b = try imageRunForTest(gpa, io, be, &lm, true, prompt_len, eager);

    // The rings grew to the image size on the lazy run, and the eager run
    // started there.
    try std.testing.expectEqual(localRingMax(lm.cfg), a.ring_after);
    try std.testing.expectEqual(localRingMax(lm.cfg), b.ring_after);
    // The mechanism fired: text height before the image, image height after.
    try std.testing.expectEqual(textBufRows(), a.rows_before);
    try std.testing.expectEqual(bufRows(lm.cfg), a.rows_after);
    // And the eager run never grew, because it started big.
    try std.testing.expectEqual(bufRows(lm.cfg), b.rows_before);
    try std.testing.expectEqual(b.rows_before, b.rows_after);

    try std.testing.expectEqualSlices(f32, eager, lazy);
}
