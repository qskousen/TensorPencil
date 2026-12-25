//! CUDA `GpuBackend`, the model-facing surface on top of the thin
//! driver `Context` (cu.zig/context.zig) and the hand-PTX `kernels`. Mirrors the
//! method surface of the Vulkan `gpu.Context` so a generic (comptime-dispatched)
//! `dit_gpu.forward` runs on either backend. Buffers are CUDA device pointers
//! wrapped as opaque `Handle`s; a "batch" is just the context stream.
//!
//! Value types (`DeviceBuffer`, `EltPush`) are defined here with the same field names
//! the Vulkan context uses, so dit_gpu's anonymous literals (`.{ .u0 = ... }`) coerce
//! against `@TypeOf(ctx)`.

const std = @import("std");
const test_device = @import("../test_device.zig");
const builtin = @import("builtin");
const cu = @import("cu.zig");
const ctxmod = @import("context.zig");
const host_stamp = @import("../host_stamp.zig");
const host_keyed = @import("../host_keyed.zig");
const weight_pin = @import("../weight_pin.zig");
const static_data = @import("tp_core").static_data;
const file_origin = @import("tp_core").file_origin;
const shared_weights = @import("shared_weights.zig");
const kernels = @import("kernels.zig");
const n_igemm_kinds = @typeInfo(kernels.IgemmKind).@"enum".field_names.len;
const sage = @import("sage.zig");
const elt = @import("elt.zig");
const dual_ptx = @embedFile("dual_ptx");
const dual_table = @import("../kernels/dual_table.zig");
pub const Dt = dual_table.Dt;
const iq_grid = @import("../kernels/iq_grid.zig");
const cublaslt = @import("cublaslt.zig");
const cudnn = @import("cudnn.zig");
const dtypes = @import("tp_core").dtype;
const sample = @import("tp_core").sample;

const Context = ctxmod.Context;

/// `NoSuitableDevice` and `LibraryUnavailable` mean the machine lacks the device or the
/// vendor libraries; init reports a fault on a device that exists as anything else.
pub const Error = error{ CudaError, OutOfMemory, NoSuitableDevice, LibraryUnavailable, DeviceOutOfMemory, UnsupportedWidth, UnsupportedDtype, UnsupportedKernelArm };

/// Coordinator hook for freeing VRAM held by a DIFFERENT device context on the
/// same card (see `Backend.foreign_reclaim`). One type for both backends.
pub const ForeignReclaim = @import("../context.zig").ForeignReclaim;

/// io/allocator-free env-var presence check (std.posix.getenv / std.os.environ
/// are gone; we link libc, so call getenv directly).
extern fn getenv(name: [*:0]const u8) ?[*:0]const u8;
fn envSet(name: [*:0]const u8) bool {
    return getenv(name) != null;
}

/// Opt-in for q2_0's two-row decode GEMV (`gemvQ2_0Q8X2Ptx`). Cached on first use
/// so the choice cannot change between the kernel pick and the grid size.
var q2_x2_cache: ?bool = null;
fn q2X2() bool {
    if (q2_x2_cache == null) q2_x2_cache = envSet("TP_Q2_X2");
    return q2_x2_cache.?;
}

/// KV storage format of the flash-decode attention / KV store ops (mirrors
/// llm.kv_cache.KvDtype; defined in elt.zig next to the kernels).
pub const KvFmt = elt.KvFmt;

/// GPU top-k selection (opTopK): `topk_lanes` lanes each keep their `topk_m`
/// highest candidates. `topk_m` MUST match `dual/elt.zig`'s `topk_m` (both arms launch that kernel). See context.opTopK for the rationale.
pub const topk_m = 8;
pub const topk_lanes = 1024;

/// Which set of compute kernels the heavy op methods dispatch to.
///  - hand_ptx: the pure-Zig hand-emitted PTX kernels (`--backend zig-cuda`).
///  - libs:     NVIDIA's cuBLASLt / cuDNN, dlopen'd (`--backend cuda`, Phase 2).
pub const KernelMode = enum { hand_ptx, libs };

/// dlopen'd cuBLASLt + cuDNN handles for the `.libs` kernel mode. Handles are
/// bound to the backend's CUDA stream; the workspace is cuBLASLt's scratch.
pub const Libs = struct {
    lt: cublaslt.Api,
    lt_handle: cublaslt.Handle = null,
    dnn: cudnn.Api,
    dnn_handle: cudnn.Handle = null,
    workspace: ctxmod.Buffer = .{},
};

/// cuBLASLt matmul workspace (device scratch); 32 MiB is ample for the DiT
/// GEMM shapes on sm_86.
const lt_workspace_bytes: usize = 32 << 20;

/// DIAGNOSTIC ONLY: skip the int8 irescale pass (produces garbage output) to
/// measure its batched cost, the ceiling on what fusing dequant could save.
pub var bench_skip_rescale: bool = false;

/// The two engines a `.libs` W8A8 GEMM can run on: cuBLASLt into the s32 scratch then
/// `irescale`, or the hand fused kernel. Their epilogues are the same f32 operations in
/// the same order, so they store the same bytes and the choice only moves time.
pub const I8Route = enum { lt, hand };

const I8Shape = struct { m: u32, n: u32, k: u32 };

/// DIAGNOSTIC ONLY: run every `.libs` W8A8 GEMM the hand kernel can take on this
/// route instead of the measured one.
pub var i8_route_force: ?I8Route = null;

/// DIAGNOSTIC ONLY: in `opGemmBf16`, skip the f32->bf16 activation pad and the
/// `bias_compact` output pass, leaving only the GEMM itself (produces garbage
/// output). The isolation measurement behind any "the GEMM is/isn't the
/// bottleneck" claim: `zimage-cuda-bench` times the op with this off and on, so
/// the difference IS the two streaming passes' cost rather than an estimate.
pub var bench_gemm_only: bool = false;

/// A/B knob: the hand-PTX kernel `opGemm16LdDev` runs a 16-bit linear on. `pipe` is
/// the cp.async-pipelined GEMM (sm_80 and `co % 128 == 0`, else `epi`), `epi` the
/// older 128x128 GEMM with the store fused, `hgemm` that GEMM storing a padded plane
/// `bias_compact` re-reads. Every one sums in the same order and stores the same bytes.
pub const Gemm16Path = enum { pipe, epi, hgemm };
pub var gemm16_path: Gemm16Path = .pipe;
/// A/B knob: the pipe's tile, or null for `Backend.gemm16Tile`'s pick.
pub var gemm16_tile: ?kernels.IgemmTile = null;

/// Numeric kind of a cuBLASLt matmul plan: int8 A/B -> s32 D (32I compute) or
/// f16 A/B -> f32 D (32F compute, HMMA). Both are the TN case with the same
/// layout mapping; only the data/compute/scale types differ.
const LtKind = enum { i8, f16, bf16, f32 };

/// One cuBLASLt plan is valid for exactly one of these shapes. A struct rather
/// than packed bits: `m` is a pixel count and reaches millions at high resolution,
/// and a key that silently wrapped would hand back a plan for a different shape.
const LtKey = struct { kind: LtKind, n: usize, m: usize, k: usize, bias: bool, d: Dt = .f32, pick: Lt16Pick = .heuristic };

/// How a cuBLASLt plan with a 16-bit D picks its algorithm; one with an f32 or s32 D
/// always takes the heuristic's top pick.
pub const Lt16Pick = enum {
    /// The top pick with nothing excluded: a split-K may add its partial sums at D's
    /// width, up to 64 bf16 ulps off on a short GEMM. `lt16-bench`'s baseline arm.
    output_reduce,
    /// The top pick among algorithms that add partial sums in f32, and with a bias
    /// epilogue, among those with no split-K at all: a split-K rounds its f32 sum to D
    /// before adding the bias, and rounds again after (1.5 ulps).
    heuristic,
    /// The fastest of the top `lt16_candidates` accurate algorithms when it beats the
    /// top pick by `lt16_min_gain`, timed by the shape's first GEMM wherever accuracy
    /// changed the top pick. With a bias, the race also takes the split-K algorithms
    /// with no epilogue over a D the bias was first written into (`LtPlan.prefill`).
    timed,
};
pub var lt16_pick: Lt16Pick = .timed;
/// How many heuristic candidates `ltTime` races, at most `lt16_max_candidates`.
pub var lt16_candidates: usize = 8;
pub const lt16_max_candidates = 16;
const lt16_min_gain = 1.05;

/// One cuDNN 3x3 convolution plan is valid for exactly one of these shapes.
const ConvKey = struct { h: usize, w: usize, ci: usize, co: usize, bf16: bool };

/// A cached cuBLASLt matmul plan for one (kind,n,m,k) shape: the operation
/// descriptor, the three matrix layouts (no data pointer baked in), and the
/// selected algo. Destroyed in `Backend.deinit`.
const LtPlan = struct {
    key: LtKey,
    desc: cublaslt.MatmulDesc,
    adesc: cublaslt.MatrixLayout,
    bdesc: cublaslt.MatrixLayout,
    ddesc: cublaslt.MatrixLayout,
    algo: cublaslt.MatmulAlgo,
    /// `algo` is a split-K on `plain` with beta 1, over a D `ltLaunch` first fills with
    /// the bias: its reduction then adds the bias in f32 before the one rounding to D.
    prefill: bool = false,
    /// `desc` without the bias epilogue, on a biased 16-bit D that `ltTime` races.
    plain: cublaslt.MatmulDesc = null,
    /// The f32 bias a `prefill` algorithm writes, set per call like the epilogue's pointer.
    fill_bias: DeviceBuffer = .{},
    /// `ltRun` times the candidates before its first GEMM, then clears this for good.
    untimed: bool = false,
};

/// Which split-K reductions `ltHeuristic` may return: any, only those adding the
/// partial sums in f32, or none (no split-K).
const LtReduce = enum { any, f32_partials, none };

/// Opaque device-buffer / memory token (a CUdeviceptr for `buf`; unused for
/// `mem`). `null_handle` == 0 (a valid alloc never returns device ptr 0).
pub const Handle = enum(u64) { null_handle = 0, _ };

pub const DeviceBuffer = struct {
    buf: Handle = .null_handle,
    mem: Handle = .null_handle,
    size: u64 = 0,
    /// Component attribution for the VRAM meter (see mem_tag). Set from the
    /// context's current tag at real allocation (tensorCreate); carried back to
    /// the context at free (tensorDestroy). Non-owning views keep `.other`.
    tag: ctxmod.MemTag = .other,
    /// Picks the instance of a dtype-generic kernel; views keep it, and so does a regrow.
    dt: Dt = .f32,

    pub fn ptr(self: DeviceBuffer) cu.CUdeviceptr {
        return @backingInt(self.buf);
    }

    /// The same memory read as `dt`.
    pub fn as(self: DeviceBuffer, dt: Dt) DeviceBuffer {
        var v = self;
        v.dt = dt;
        return v;
    }

    /// A non-owning view offset `off_elems` f32 elements into this buffer, for a
    /// kernel launch that touches a sub-region (e.g. one item of a batched
    /// activation). `mem` is cleared, views never free.
    pub fn viewF32(self: DeviceBuffer, off_elems: usize) DeviceBuffer {
        return self.viewBytes(off_elems * @sizeOf(f32));
    }

    /// A view `off` BYTES in, for buffers whose element width the caller knows
    /// (an f16 activation stream, say).
    pub fn viewBytes(self: DeviceBuffer, off: u64) DeviceBuffer {
        return dbOffset(self, off);
    }

    /// `size` bytes from `off` in, non-owning.
    pub fn slice(self: DeviceBuffer, off: u64, size: u64) DeviceBuffer {
        var v = dbOffset(self, off);
        v.size = size;
        return v;
    }
};

fn dbFromPtr(p: cu.CUdeviceptr, size: u64) DeviceBuffer {
    return .{ .buf = @fromBackingInt(@intCast(p)), .mem = .null_handle, .size = size };
}

/// A non-owning view of `b` offset `off` bytes in (for a kernel launch that
/// touches a sub-region). `mem` is cleared, views never free.
///
/// Public so a model file can drive a per-item launch over a batched activation,
/// `clip_text_cuda` runs one causal `attn` per prompt chunk this way.
pub fn dbOffset(b: DeviceBuffer, off: u64) DeviceBuffer {
    return .{ .buf = @fromBackingInt(@intCast(@backingInt(b.buf) + off)), .mem = .null_handle, .size = if (b.size > off) b.size - off else 0, .dt = b.dt };
}

/// Push constants for eltwise/attention kernels (matches the Vulkan EltPush).
pub const EltPush = extern struct {
    u0: u32 = 0,
    u1: u32 = 0,
    u2: u32 = 0,
    u3: u32 = 0,
    u4: u32 = 0,
    u5: u32 = 0,
    f0: f32 = 0,
    f1: f32 = 0,
};

const WeightEntry = struct {
    db: DeviceBuffer,
    last_use: u64 = 0,
    /// `Context.launch_seq` at the last fetch: equal to the current one means an op
    /// holds this handle and has not launched on it yet (`Backend.opHolds`).
    fetch_seq: u64 = 0,
    /// Identity for weight noise: what separates one weight's perturbation from
    /// another's when the jitter keys on a block's offset WITHIN its weight (an
    /// absolute device address is not stable across runs, so a sweep keyed on one
    /// cannot be reproduced). Assigned in first-touch order, which is layer order,
    /// so the same session shape reassigns the same ids. A weight evicted and
    /// re-uploaded gets a new id and so a new perturbation; LLM weights are pinned
    /// and never stream, which is the only path this matters on.
    noise_id: u32 = 0,
    /// Pinned entries (first-touch, up to pin_budget) are evicted only as the
    /// reclaim ladder's last rung, and never on an LLM backend.
    pinned: bool = false,
    /// Cached while a weight scope was open (weightScopeBegin): released as
    /// a group by weightScopeEnd. The GPU ViT tags its weights so a
    /// mid-session image encode can drop exactly them, not the resident
    /// LLM weights a captured decode graph has baked pointers into.
    scoped: bool = false,
    /// Prefetched but not yet read by any op. Shielded from eviction: evicting
    /// now would discard a transfer that hasn't paid for itself, and the op it
    /// was prefetched for would re-upload it synchronously (double transfer).
    awaiting_use: bool = false,
    /// The host bytes the entry was uploaded from (`host_stamp`), checked on each hit.
    stamp: host_stamp.Stamp = .{},
    upload_ev: cu.CUevent = null,
    /// prefetch generation (0 = not prefetched / synchronously uploaded). A hit
    /// with pf_gen > pf_completed is still in flight on the prefetch thread; the
    /// consumer waits until pf_completed >= pf_gen before using it.
    pf_gen: u64 = 0,
};

const WeightAlias = struct {
    db: DeviceBuffer,
    owner_key: usize,
    owner_noise_id: u32,
    noise_id: u32,
    stamp: host_stamp.Stamp = .{},
};

/// A `bias16` entry and the f32 host bias it was converted from.
const Bias16 = struct { db: DeviceBuffer, stamp: host_stamp.Stamp = .{} };
const ConstEntry = struct { key: usize, db: DeviceBuffer };

const WeightCache = host_keyed.HostKeyed(Backend, usize, WeightEntry, .{ .addr = keyAddr, .release = Backend.releaseWeight });
/// Views into their owner's buffer: nothing to free.
const AliasCache = host_keyed.HostKeyed(Backend, usize, WeightAlias, .{ .addr = keyAddr, .release = releaseNothing });
const Bias16Cache = host_keyed.HostKeyed(Backend, usize, Bias16, .{ .addr = keyAddr, .release = releaseBias16 });
const BqScaleCache = host_keyed.HostKeyed(Backend, BqScaleKey, BqScale, .{ .addr = BqScaleKey.addr, .release = releaseBqScale });

/// Cache keys are host addresses; the top byte tags a converted copy of the weight
/// at that address (user-space addresses stay below 2^47 on every OS this targets).
const key_addr_mask: usize = (1 << 56) - 1;

fn keyAddr(key: usize) usize {
    return key & key_addr_mask;
}

fn releaseNothing(_: *Backend, _: usize, _: *WeightAlias) void {}

fn releaseBias16(be: *Backend, _: usize, b: *Bias16) void {
    be.tensorDestroy(&b.db);
}

fn releaseBqScale(be: *Backend, _: BqScaleKey, b: *BqScale) void {
    be.tensorDestroy(&b.db);
}

/// A queued weight upload for the prefetch thread: memcpy `bytes` (mmap) into a
/// pinned slot then async-DMA into `db`, recording `ev` (compute waits on it).
const PrefetchReq = struct { bytes: []const u8, db: DeviceBuffer, ev: cu.CUevent, gen: u64, after: ?cu.CUevent = null };
const pf_ring_sz = 512;

const PfTest = struct {
    hold: std.atomic.Value(bool) = .init(false),
    waited: std.atomic.Value(bool) = .init(false),
};

/// Routine streaming eviction skips entries at or below this size. The OOM
/// path may still reclaim them when they are the only available weights.
const evict_min_size: u64 = 4 << 20;

/// A weight buffer evicted but not yet freed: its `ev` (recorded on the compute
/// stream at eviction) signals once the weight's last GEMM finishes, at which
/// point cuMemFree is safe. Deferring the free avoids a per-eviction full sync,
/// so streaming re-uploads overlap compute.
const PendingFree = struct { db: DeviceBuffer, ev: cu.CUevent };

/// Identifies a cached scale row set. The output width belongs in the key because a
/// 4-bit decode divides the same absmax by 7 where an 8-bit one divides by 127, so
/// the two are different numbers for the same weight.
const BqScaleKey = struct {
    ptr: usize,
    bits: u8,
    rotate: bool,

    fn addr(k: BqScaleKey) usize {
        return k.ptr;
    }
};

/// A weight's row scales and how many rows they cover: a row view sharing the weight's
/// address computes fewer, which the whole weight must not be served.
const BqScale = struct { db: DeviceBuffer, rows: usize, stamp: host_stamp.Stamp = .{} };

/// Live weight-noise state; see `weight_noise.zig`.
pub const WeightNoise = @import("../weight_noise.zig").WeightNoise;

/// A/B knob for the weighted rmsnorm: false sends every shape to the hand
/// block-per-row kernel that `qkNorm` otherwise keeps for a few wide rows.
/// `dual-cuda-test` measures the two.
pub var rms_dual: bool = true;
/// Whether a raw checkpoint weight may share one device copy with the other
/// backends in this process that load it (`shared_weights.zig`). Off for an A/B.
pub var share_weights: bool = true;

/// A/B knob for attention: true sends f32 operands `flash_attn` takes to the three-pass
/// scores / softmax-stats / P@V pipeline instead, at the head widths that pipeline runs
/// (multiples of 128), so neither `attnWidth` nor `attnReads16` moves under it.
pub var force_tc_attn: bool = false;

/// A/B knob: `attnReads16` false off the library backend, so callers store attention
/// operands f32. Read when a caller sizes its buffers.
pub var force_attn_f32_operands: bool = false;

/// A/B knob: int4 convrot runs W4A4 on the s4 `mma` whatever the device's s4 rate.
pub var force_s4_mma: bool = false;

/// DIAGNOSTIC: `hgemmInto` stores an f32 plane and compacts it in a second pass, the
/// arithmetic its fused store must match bit for bit (`lin-cuda-test`).
pub var split_hgemm_epilogue: bool = false;

/// Attention scratch (S+P) a backend starts with. Public because the pipeline's
/// cold residency estimate has to assume the same reserve the pin site keeps
/// under its budget (`armDenoiserResidency`), before any backend exists.
pub const default_attn_scratch_budget: usize = 2 << 30;

pub const Backend = struct {
    ctx: *Context,
    gpa: std.mem.Allocator,
    /// Live weight-noise state, read by every block-quant kernel launch below.
    /// An all-zero curve leaves those kernels bit-identical.
    weight_noise: WeightNoise = .{},
    /// First-touch counter behind `WeightEntry.noise_id`.
    noise_id_next: u32 = 0,

    // capability booleans read in dit_gpu's hot gate expressions. Start all
    // false (the opMatmul + f32-eltwise parity path); light up as kernels land.
    caps_coop: bool = false,
    caps_coop_c16: bool = false,
    caps_coop_i8_fs16: bool = false,
    caps_scores: bool = false,

    batching_on: bool = false,

    // Compute-kernel dispatch: hand-PTX (default) or the dlopen'd libraries.
    // `libs` is populated by initLibs when `kernels == .libs`.
    kernels: KernelMode = .hand_ptx,
    libs: ?Libs = null,

    // weight cache: host pointer -> uploaded device buffer (LRU-stamped for
    // streaming: under memory pressure the least-recently-used weights are
    // evicted and re-uploaded on next use, see reserveForWeights/evictOneWeight).
    weights: WeightCache = .{},
    /// `constBuffer`'s uploads, in upload order, so a mark is a count.
    consts: std.ArrayList(ConstEntry) = .empty,
    /// `warmWeightGroup`'s members after the first, each a view of the group's buffer.
    weight_aliases: AliasCache = .{},
    use_counter: u64 = 0,
    /// Device addresses of cached weights a caller holds across launches (`hold`).
    held: [4]cu.CUdeviceptr = undefined,
    held_n: usize = 0,
    /// A weight scope is open: new cache entries are tagged for group
    /// release (see WeightEntry.scoped).
    weight_scope: bool = false,
    /// --vram-budget ceiling on our own device footprint (bytes); 0 = no cap
    /// (only the live cuMemGetInfo headroom bounds the weight cache).
    budget_override: u64 = 0,
    /// `--vram-budget min`: keep no weight resident past the in-flight set.
    /// Independent of `budget_override`, which is a byte ceiling.
    min_weights: bool = false,
    /// Total weights evicted over the backend's lifetime. Nonzero means weight
    /// streaming is (or has been) active, device weight pointers are not
    /// stable, so anything that bakes them in (the CudaLM decode graph) must
    /// stay on per-op launches.
    evictions: u64 = 0,
    /// First-touch weight pinning: newly cached weights are pinned (immune to
    /// eviction) until their total reaches this cap; later weights stream.
    /// 0 = off. Must stay off for the diffusion pipeline: first-touch would
    /// pin the single-use text encoder and stream the whole DiT. LLM sessions
    /// set maxInt via `pinAllWeights`, LLM weights are NEVER streamed (an LLM
    /// that doesn't fit degrades via the CPU layer split, never per-token
    /// PCIe re-uploads); a weight that physically can't pin is a hard
    /// DeviceOutOfMemory the model's offload machinery handles.
    pin_budget: u64 = 0,
    /// Bytes currently claimed against pin_budget.
    pinned_bytes: u64 = 0,
    /// Tag charged to weight-cache allocations, and the flag for "this is an LLM
    /// backend" that `lmTagScope` reads. Null on the diffusion backend, where the
    /// live phase tag is already the right answer. See `enableLlmMemTags`.
    weight_tag: ?ctxmod.MemTag = null,
    /// Largest single `tensorCreate` request seen (see `largestAllocation`).
    max_alloc_bytes: u64 = 0,
    /// Largest weight buffer the cache has held, the unit `pinMeasured`'s window is in.
    max_weight_bytes: u64 = 0,
    /// Pins demoted to make room; a count for logs and tests.
    demotions: u64 = 0,
    /// High-water of `nonWeightBytes` since `resetWorkingSetPeak` (`weight_pin.noteWorkingSet`).
    ws_peak: u64 = 0,
    /// Live-VRAM floor kept free by first-touch pinning (pinNew) and prefetch
    /// (prefetchWeight). pin_budget is computed BEFORE the per-image working set
    /// (activations + attention scratch, gigabytes at high resolution) is
    /// allocated and is blind to other processes on the card, so it can
    /// over-commit, and a pinned weight comes back only through the reclaim
    /// ladder's slow last rung (a sync and a re-stream). Gating each pin on
    /// live free VRAM staying above this floor makes pinning self-limit to
    /// genuinely-free memory and stream the rest, the low-VRAM case just streams
    /// more. 0 = disabled (only refuse a pin that physically won't fit): the LLM
    /// decode path leaves it off (its residency is managed by pin_budget +
    /// offload); the diffusion pipeline sets it to its activation-scratch reserve.
    pin_floor: u64 = 0,
    /// CROSS-CONTEXT reclaim: the last rung of both OOM ladders. When this
    /// backend's own cache has nothing left to give, ask an external coordinator
    /// to free `needed` bytes held by ANOTHER device context on the same card,
    /// then retry the allocation. Null (the default, and the whole CLI) leaves
    /// both ladders ending exactly where they always did.
    ///
    /// Why it can't be done locally: the GUI runs the LLM and the image model in
    /// SEPARATE contexts, so `evictOneWeight` and the recycle pool below can only
    /// ever reach this model's own bytes, and an LLM pins all of its weights, so
    /// for the LLM those rungs reclaim nothing at all. Without this hook a
    /// resident-but-idle image model was an immovable reservation, and any LLM
    /// allocation that didn't fit under it (prefill activations, a promoted
    /// layer's weight upload) failed the turn outright with DeviceOutOfMemory
    /// while gigabytes sat evictable in the other context.
    ///
    /// The callee frees memory in the peer's context, which leaves THAT context
    /// current on this thread, `foreignReclaim` re-binds ours before retrying.
    foreign_reclaim: ?ForeignReclaim = null,
    /// Last evictOneWeight skip-reason tally, for the tensorCreate OOM diagnostic
    /// ([oom-dbg]). A failed eviction is now routine (the recycle pool, not the
    /// cache, usually holds the reclaimable bytes), so the breakdown is recorded
    /// here and only printed on a genuine unrecoverable OOM instead of per call.
    evict_skip: struct { pin: u32 = 0, awaiting: u32 = 0, mru: u32 = 0, pf: u32 = 0, small: u32 = 0 } = .{},
    /// async weight uploads: set once a prefetch thread is running, so
    /// re-uploads run on the transfer stream (overlapping compute) with a
    /// per-weight completion event the compute stream waits on.
    async_uploads: bool = false,
    /// evicted-but-not-yet-freed weight buffers (deferred free; async path only).
    free_pending: std.ArrayList(PendingFree) = .empty,
    /// Bytes held by free_pending. Counted as available by reserveForWeights:
    /// deferred frees keep device_used inflated until their events signal, and
    /// without this credit the headroom loop would evict the entire unpinned
    /// cache (including just-prefetched weights) on every upload.
    pending_free_bytes: u64 = 0,
    /// See `weightUploadBytes`.
    weight_upload_bytes: u64 = 0,
    /// Recycled streamed-weight buffers by exact size (async path). Streamed
    /// decode cycles the same handful of weight sizes every token, and
    /// cuMemAlloc/cuMemFree cost ~0.3-1 ms each under an active DMA queue,
    /// per-token churn was 2x slower than the transfers themselves. Buffers
    /// here still count in ctx.device_used (they are still held).
    weight_pool: std.AutoHashMapUnmanaged(u64, std.ArrayList(DeviceBuffer)) = .empty,
    /// Total bytes in streamed circulation (unpinned cache entries + deferred
    /// frees + pool), diffusion streaming accounting; always 0 under the LLM
    /// pin-all mode.
    streamed_bytes: u64 = 0,

    // ---- prefetch thread (block-ahead async weight streaming) ----
    // Lock-free single-producer (main) / single-consumer (thread) ring. when the ring is
    // empty the consumer BLOCKS on `pf_wake` instead of spin-yielding (a
    // yield-spin pinned a core whenever a session stayed resident but idle).
    pf_thread: ?std.Thread = null,
    pf_io: std.Io = undefined, // set by enableAsyncStreaming before the thread spawns
    pf_ring: [pf_ring_sz]PrefetchReq = undefined,
    pf_head: std.atomic.Value(u64) = std.atomic.Value(u64).init(0), // enqueue cursor (main writes)
    pf_tail: std.atomic.Value(u64) = std.atomic.Value(u64).init(0), // dequeue cursor (thread writes)
    pf_completed: std.atomic.Value(u64) = std.atomic.Value(u64).init(0), // last gen whose DMA+event is queued
    pf_shutdown: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    // Wake signal for the prefetch thread: bumped on every enqueue and on
    // shutdown so the idle thread blocks (futex) instead of busy-spinning on an
    // empty ring, a resident-but-idle CUDA session otherwise pinned a core.
    pf_wake: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    pf_gen: u64 = 0, // last assigned generation (main-only)
    /// Test builds only: `hold` parks the prefetch thread before it takes a request,
    /// and `waited` is set once the main thread blocks on an unissued one.
    pf_test: if (builtin.is_test) PfTest else void = if (builtin.is_test) .{} else {},

    // fp8-e4m3 GEMM scratch (opMatmulFp8): the decoded weight and converted
    // activations. Weights stay fp8 in the cache (streaming-friendly); decoded per GEMM
    // into w16, activations converted into a16, then the validated f16 buildHgemm.
    fp8_w16: DeviceBuffer = .{},
    /// The W·A32 weight-only GEMM's f32 weight (`intRowF32`).
    wo_w32: DeviceBuffer = .{},
    /// One activation row rotated into an int8 convrot weight's basis (`opI8Gemv`).
    rot_act: DeviceBuffer = .{},
    fp8_a16: DeviceBuffer = .{},
    /// q8-quantized decode activation (opGemvQuantizeX / opGemvQuantQ8).
    q8_act: DeviceBuffer = .{},
    /// Split-K partial planes for pipe MMQ on small-row linears (see
    /// `opMatmulQuantMmqPipePreppedAt`).
    mmq_partial: DeviceBuffer = .{},
    /// Per-step penalty-entry wire for opPenalize (id + subtract pairs; tiny,
    /// at most sample.max_penalty_window entries, uploaded each sampled token).
    pen_wire: DeviceBuffer = .{},

    // Decode-graph state (see stateSetup): device address of g_state and the
    // graph-mode kernel entries sharing it.
    state_ptr: cu.CUdeviceptr = 0,
    f_kv_append_s: cu.CUfunction = null,
    f_kv_append_s_f16: cu.CUfunction = null,
    f_kv_append_s_q8: cu.CUfunction = null,
    f_rope_half_s: cu.CUfunction = null,
    f_attn_split_s: cu.CUfunction = null,
    f_attn_split_s_f16: cu.CUfunction = null,
    f_attn_split_s_q8: cu.CUfunction = null,
    f_attn_split_h256_s: cu.CUfunction = null,
    f_attn_split_h256_s_f16: cu.CUfunction = null,
    f_attn_split_h256_s_q8: cu.CUfunction = null,

    // f16 tensor-core VAE conv scratch (opConvF16): padded f16 weight + activation
    // and the f32 GEMM output, reused across convs.
    conv_w16: DeviceBuffer = .{},
    conv_a16: DeviceBuffer = .{},
    conv_c: DeviceBuffer = .{},
    // `hgemmPadN`: a weight copied to a whole number of 128-row tiles, and a device
    // zero bias for its compaction.
    hg_wpad: DeviceBuffer = .{},
    hg_zero: DeviceBuffer = .{},
    // `weightF16`: a dense weight's source bytes on their way into a cached f16
    // copy, and a block-quant conv's per-call decode in patch order.
    conv_stage: DeviceBuffer = .{},
    conv_wk: DeviceBuffer = .{},

    // int8 prep state (opI8Prep -> opI8Gemm contract).
    i8_x: DeviceBuffer = .{},
    i8_scale: DeviceBuffer = .{},
    /// The prep's ROW staging, only for reductions too wide for shared memory
    /// (`kernels.prepNeedsGlobalStage`). Never allocated otherwise.
    i8_rot: DeviceBuffer = .{},
    i8_m: usize = 0,
    i8_mpad: usize = 0,
    i8_cols: usize = 0,
    // s32 GEMM accumulator scratch for the cuBLASLt int8 path (.libs mode): the
    // hand-PTX fused kernel folds the rescale into the C-store and needs no acc
    // buffer, but cuBLASLt emits raw s32, rescaled by a separate irescale pass.
    i8_acc: DeviceBuffer = .{},
    // Transient int8 form of a packed W4A8 weight (w4a8ToI8): one buffer at the
    // model's widest weight, reused by every GEMM. Keeping it transient is the whole
    // reason the format costs 4 bits per weight here instead of 8, see opI8GemmW4A8.
    w4a8_i8: DeviceBuffer = .{},
    /// The NVFP4 prep's block-scale words (`kernels.nvf4ScaleBytes` over the padded
    /// rows), its codes going to `i8_x` and its row scales to `i8_scale`.
    f4_sa: DeviceBuffer = .{},
    /// An NVFP4 weight's block-scale words for the `nvf4` GEMM, rebuilt each call.
    f4_sb: DeviceBuffer = .{},
    /// A block-quant weight decoded to convrot int8, for `opI8GemmBlockQ`. ONE buffer
    /// serves every linear in turn, which is the whole point: the packed weight stays
    /// resident and never expands in VRAM.
    bq_i8: DeviceBuffer = .{},
    /// LoRA sidecar scratch: the `[m][rank]` A-GEMM output and the `[m][n]` delta
    /// (the latter unused where the accumulate is fused into the B GEMM). Shared
    /// by every linear, so it is sized once to the widest factor a render asks
    /// for. `lora_cuda.borrowed` hands these out; `lin_cuda.presizeLora` sizes
    /// them. H3 sizes its own instead, because it applies over row ranges of a
    /// fused output and knows its widest before the first block.
    lora_lo: DeviceBuffer = .{},
    lora_hi: DeviceBuffer = .{},
    /// The sidecar's other terms: a LoKr's per-group product, a diff's or DoRA's base
    /// product (`lora_out`), and DoRA's rescaled input or LoKr's stacked groups (`lora_in`).
    lora_out: DeviceBuffer = .{},
    lora_in: DeviceBuffer = .{},
    /// `lin_cuda`'s f32 copy of a 16-bit activation and f32 output plane, for a route
    /// that reads or writes only f32.
    lin_x32: DeviceBuffer = .{},
    lin_y32: DeviceBuffer = .{},
    /// `lin_cuda`'s smoothed f32 activation, an SVDQuant group's prep input.
    lin_xs: DeviceBuffer = .{},
    /// `allFinite`'s flag word.
    finite_flag: DeviceBuffer = .{},

    // tensor-core attention scratch (per-head, reused across heads/calls; grown
    // to the largest seq seen). f16 Q/K/Vt tiles, f32 scores, f16 probs, f32 out.
    attn_qh: DeviceBuffer = .{},
    attn_kh: DeviceBuffer = .{},
    attn_vth: DeviceBuffer = .{},
    attn_s: DeviceBuffer = .{},
    attn_p: DeviceBuffer = .{}, // materialized softmax probs (non-fused path only)
    attn_md: DeviceBuffer = .{}, // per-row {max, 1/sum} f32 pairs (fused path)
    attn_oh: DeviceBuffer = .{},

    // Head-padded Q/K/V/O for hand-PTX cross-attention, when `hd` is narrower than
    // the P@V tile. K/V carry `seq_kv` rows and Q/O `seq_q`, so these cannot be the
    // square path's buffers.
    xattn_qp: DeviceBuffer = .{},
    xattn_kp: DeviceBuffer = .{},
    xattn_vp: DeviceBuffer = .{},
    xattn_op: DeviceBuffer = .{},

    // cuDNN fused-SDPA attention (.libs mode): plan cache, f16 Q/K/V/O scratch,
    // and the SDPA workspace. `seq_q` and `seq_kv` are separate because cross-
    // attention uses the same plan machinery at a rectangular shape.
    sdpa_plans: std.AutoHashMapUnmanaged(SdpaKey, cudnn.SdpaPlan) = .empty,
    // cuDNN 3x3 NHWC convolution plans, keyed by shape. Built once per shape
    // instead of per call: a UNet issues tens of convolutions a step over a handful
    // of distinct shapes.
    conv_plans: std.AutoHashMapUnmanaged(ConvKey, cudnn.ConvPlan) = .empty,
    // f16 copies of per-channel biases, for the f16-D GEMM epilogue. Keyed by host
    // pointer like the weight cache.
    bias16: Bias16Cache = .{},
    // fused int8-GEMM+dequant plans (cuDNN op graph), keyed by packed (m,n,k,d_f16).
    // When `use_fused_i8`, opI8GemmLibs uses these instead of cuBLASLt+irescale,
    // the s32 accumulator never round-trips to DRAM.
    mdq_plans: std.AutoHashMapUnmanaged(u64, cudnn.MatmulDequantPlan) = .empty,
    use_fused_i8: bool = false,
    /// The engine each W8A8 GEMM shape runs on in `.libs` mode, see `i8Route`.
    i8_routes: std.AutoHashMapUnmanaged(I8Shape, I8Route) = .empty,
    /// Set between `graphCaptureBegin` and `graphCaptureEnd`, where nothing may be timed.
    capturing: bool = false,
    cudnn_q16: DeviceBuffer = .{},
    cudnn_k16: DeviceBuffer = .{},
    cudnn_v16: DeviceBuffer = .{},
    cudnn_o16: DeviceBuffer = .{},
    cudnn_ws: DeviceBuffer = .{},
    // f16 copies of f32 Q/K/V for `flash_attn`, which reads 16-bit operands.
    fa_q16: DeviceBuffer = .{},
    fa_k16: DeviceBuffer = .{},
    fa_v16: DeviceBuffer = .{},
    // `flash_attn` per (hd, in dtype, out dtype); modules live in `elt_mods`.
    fa_fns: std.AutoHashMapUnmanaged(u32, cu.CUfunction) = .empty,
    /// ComfyUI's int8 attention (`opSageAttn`): its kernels, and its quantized
    /// operands, which `sage-attn-cuda-test` reads back.
    sage_fns: std.AutoHashMapUnmanaged(u32, cu.CUfunction) = .empty,
    sage_q8: DeviceBuffer = .{},
    sage_k8: DeviceBuffer = .{},
    sage_v8: DeviceBuffer = .{},
    sage_qs: DeviceBuffer = .{},
    sage_ks: DeviceBuffer = .{},
    sage_vs: DeviceBuffer = .{},
    sage_vmax: DeviceBuffer = .{},
    sage_anchor: DeviceBuffer = .{},

    // cached PTX modules / functions.
    prep_mods: std.AutoHashMapUnmanaged(usize, cu.CUfunction) = .empty, // keyed by cols
    /// `kernels.buildConvPipe` per (operand, output) dtype pair, built on first use.
    conv_pipe_fns: std.AutoHashMapUnmanaged(usize, cu.CUfunction) = .empty,
    /// The 16-bit linear form of the same kernel per (operand, output, tile).
    gemm16_pipe_fns: std.AutoHashMapUnmanaged(usize, cu.CUfunction) = .empty,
    /// CTAs of the 128x128 pipe the device runs at once, 0 until first asked.
    gemm16_slots: usize = 0,
    prep_owned: std.ArrayList(ctxmod.Module) = .empty,
    /// The hand-PTX GEMMs with the rescale fused, per `kernels.IgemmKind` and output dtype.
    fused_mods: [n_igemm_kinds]std.EnumArray(Dt, ?ctxmod.Module) = @splat(.initFill(null)),
    fused_fns: [n_igemm_kinds]std.EnumArray(Dt, cu.CUfunction) = @splat(.initFill(null)),
    /// The NVFP4 activation prep, per input dtype.
    f4prep_mods: std.EnumArray(Dt, ?ctxmod.Module) = .initFill(null),
    f4prep_fns: std.EnumArray(Dt, cu.CUfunction) = .initFill(null),
    // irescale (s32 acc * act_scale[row] * weight_scale[col]) for the cuBLASLt int8
    // path (.libs mode), one per output dtype.
    irescale_mods: [3]?ctxmod.Module = @splat(null),
    irescale_fns: [3]cu.CUfunction = @splat(null),
    // cuBLASLt matmul plans (desc + layouts + heuristic algo), keyed by shape.
    // Layouts hold no data pointer, so a plan is reused across
    // steps/blocks/weights of the same shape, the expensive heuristic query
    // runs once, and the timed matmul is a pure enqueue.
    lt_plans: std.AutoHashMapUnmanaged(LtKey, LtPlan) = .empty,
    // Warmup attribution (TP_WARMUP_PROFILE): wall time in cuBLASLt heuristic
    // queries and cuDNN SDPA plan builds (first-touch per shape).
    lt_heur_ns: u64 = 0,
    lt_heur_count: u32 = 0,
    // ... and in `ltTime`, the shapes it raced candidates for.
    lt_time_ns: u64 = 0,
    lt_time_count: u32 = 0,
    sdpa_ns: u64 = 0,
    sdpa_count: u32 = 0,
    wt_stall_ns: u64 = 0, // main-thread time spun waiting for weight prefetch
    // Block-quant weight decode (`opI8GemmBlockQ`), keyed by width, format and rotation:
    // `bq_prep_mods` computes a whole row's scale, `bq_dec_mods` decodes a chunk with it.
    bq_prep_mods: std.AutoHashMapUnmanaged(usize, cu.CUfunction) = .empty,
    bq_dec_mods: std.AutoHashMapUnmanaged(usize, cu.CUfunction) = .empty,
    /// Per-weight row scales, computed on first use and kept: a weight's scale is a
    /// property of the weight, and only an activation's changes per call.
    bq_scales: BqScaleCache = .{},
    bq_mods_owned: std.ArrayList(ctxmod.Module) = .empty,
    // int4 (W4A4) variants: prep quantizes to s4 and the GEMM is m16n8k64.s4.
    i4_prep_mods: std.AutoHashMapUnmanaged(usize, cu.CUfunction) = .empty,
    i4_prep_owned: std.ArrayList(ctxmod.Module) = .empty,
    mm_mod: ?ctxmod.Module = null,
    mm_fn: cu.CUfunction = null,
    hgemm_mod: ?ctxmod.Module = null,
    hgemm_fn: cu.CUfunction = null,
    hgemm_x_mod: ?ctxmod.Module = null,
    hgemm_x_fn: cu.CUfunction = null,
    mmq_q4k_mod: ?ctxmod.Module = null,
    mmq_q4k_fn: cu.CUfunction = null,
    mmq_pipe_mod: ?ctxmod.Module = null,
    mmq_pipe_fn: cu.CUfunction = null,
    mmq_pipe5_mod: ?ctxmod.Module = null,
    mmq_pipe5_fn: cu.CUfunction = null,
    mmq_pipe_iq4_mod: ?ctxmod.Module = null,
    mmq_pipe_iq4_fn: cu.CUfunction = null,
    /// The 96-token-tile twins of the three above: a prompt of 97..192 tokens
    /// splits into two 96 tiles (192) instead of two 128 tiles (256).
    mmq_pipe96_mod: ?ctxmod.Module = null,
    mmq_pipe96_fn: cu.CUfunction = null,
    mmq_pipe96_5_mod: ?ctxmod.Module = null,
    mmq_pipe96_5_fn: cu.CUfunction = null,
    mmq_pipe96_iq4_mod: ?ctxmod.Module = null,
    mmq_pipe96_iq4_fn: cu.CUfunction = null,
    mmq_pipe5_64_mod: ?ctxmod.Module = null,
    mmq_pipe5_64_fn: cu.CUfunction = null,
    mmq_pipe96_5_64_mod: ?ctxmod.Module = null,
    mmq_pipe96_5_64_fn: cu.CUfunction = null,
    mmq_pipe16_5_64_mod: ?ctxmod.Module = null,
    mmq_pipe16_5_64_fn: cu.CUfunction = null,
    /// 64-row (2-warp-row) twins of the q4_k pipelined kernels.
    mmq_pipe64_mod: ?ctxmod.Module = null,
    mmq_pipe64_fn: cu.CUfunction = null,
    mmq_pipe96_64_mod: ?ctxmod.Module = null,
    mmq_pipe96_64_fn: cu.CUfunction = null,
    mmq_pipe16_64_mod: ?ctxmod.Module = null,
    mmq_pipe16_64_fn: cu.CUfunction = null,
    /// 64-token-tile variants (128 rows) for shapes whose 96-tile grid leaves
    /// SMs underfilled (the quarter-wave floor).
    mmq_pipe64t_mod: ?ctxmod.Module = null,
    mmq_pipe64t_fn: cu.CUfunction = null,
    mmq_pipe64t_5_mod: ?ctxmod.Module = null,
    mmq_pipe64t_5_fn: cu.CUfunction = null,
    /// 16-token-tile kernels for narrow-output linears (rows <= 512): the grid is
    /// row-tile limited there, and 16-wide token tiles give 3-6x more blocks with
    /// identical per-output arithmetic.
    mmq_pipe16_mod: ?ctxmod.Module = null,
    mmq_pipe16_fn: cu.CUfunction = null,
    mmq_pipe16_5_mod: ?ctxmod.Module = null,
    mmq_pipe16_5_fn: cu.CUfunction = null,
    mmq_pipe6_mod: ?ctxmod.Module = null,
    mmq_pipe6_fn: cu.CUfunction = null,
    mmq_pipe6_96_mod: ?ctxmod.Module = null,
    mmq_pipe6_96_fn: cu.CUfunction = null,
    mmq_pipe6_64_mod: ?ctxmod.Module = null,
    mmq_pipe6_64_fn: cu.CUfunction = null,
    mmq_pipe6_96_64_mod: ?ctxmod.Module = null,
    mmq_pipe6_96_64_fn: cu.CUfunction = null,
    mmq_pipe6_w8_mod: ?ctxmod.Module = null,
    mmq_pipe6_w8_fn: cu.CUfunction = null,
    mmq_pipe6_96_w8_mod: ?ctxmod.Module = null,
    mmq_pipe6_96_w8_fn: cu.CUfunction = null,
    mmq_pipe6_expert_mod: ?ctxmod.Module = null,
    mmq_pipe6_expert_fn: cu.CUfunction = null,
    mmq_pipe1_mod: ?ctxmod.Module = null,
    mmq_pipe1_fn: cu.CUfunction = null,
    mmq_pipe8_mod: ?ctxmod.Module = null,
    mmq_pipe8_fn: cu.CUfunction = null,
    /// One slot per q2_0 block geometry (see elt.Q2Geom); a checkpoint only ever
    /// uses one, but the two entry points differ so they cannot share a module.
    mmq_pipe2_mod: [2]?ctxmod.Module = .{ null, null },
    mmq_pipe2_fn: [2]cu.CUfunction = .{ null, null },
    /// `gdn_delta_chunk` bakes `d` in (the state walk is fully unrolled), so the
    /// module is cached together with the `d` it was built for.
    gdn_chunk_mod: ?ctxmod.Module = null,
    gdn_chunk_fn: cu.CUfunction = null,
    gdn_chunk_d: usize = 0,
    /// `attn_split_g` unrolls the query-head group, so the module is cached with
    /// the `group` it was built for.
    attn_g_mod: ?ctxmod.Module = null,
    attn_g_fn: cu.CUfunction = null,
    attn_g_group: usize = 0,
    hgemm_bf16_mod: ?ctxmod.Module = null, // native bf16 MMA (dense bf16 DiT)
    hgemm_bf16_fn: cu.CUfunction = null,
    /// `hgemm_epi` per operand (f16, bf16) and output dtype.
    hgemm_epi_mods: [2]std.EnumArray(Dt, ?ctxmod.Module) = @splat(.initFill(null)),
    hgemm_epi_fns: [2]std.EnumArray(Dt, cu.CUfunction) = @splat(.initFill(null)),
    hgemm_b_mod: ?ctxmod.Module = null,
    hgemm_b_fn: cu.CUfunction = null,
    hgemm_bc16_mod: ?ctxmod.Module = null,
    hgemm_bc16_fn: cu.CUfunction = null,
    hgemm_ao_mod: ?ctxmod.Module = null,
    hgemm_ao_fn: cu.CUfunction = null, // fused attn-out P@V (P computed from S+MD)
    hgemm_ao32_mod: ?ctxmod.Module = null,
    hgemm_ao32_fn: cu.CUfunction = null, // ... reading f32 scores

    // tensor-core attention: batch `G` heads per launch (grid.z), G derived so the
    // scores+probs scratch stays under `attn_scratch_budget`. attn_batched=false
    // falls back to the per-head loop (A/B reference).
    attn_batched: bool = true,
    /// Fused attention output: the softmax pass emits only per-row {max, 1/sum}
    /// (softmax_md_f16, one S read) and the P@V GEMM recomputes P from S+MD during
    /// A-staging (hgemm_attnout), no P materialization. Eliminates the P write +
    /// the extra softmax S reads (the Vulkan-parity win). Off = the materialized
    /// softmax_row_f16 -> P -> hgemm_batched path (kept as the A/B reference).
    attn_fused: bool = true,
    attn_scratch_budget: usize = default_attn_scratch_budget,

    // eltwise module cache: PTX string pointer -> function.
    elt_fns: std.AutoHashMapUnmanaged(usize, cu.CUfunction) = .empty,
    elt_mods: std.ArrayList(ctxmod.Module) = .empty,
    // The dual-target kernel module (gpu/kernels/dual.zig, one PTX text with
    // many entries) and its functions by entry name.
    dual_mod: ?ctxmod.Module = null,
    dual_fns: std.StringHashMapUnmanaged(cu.CUfunction) = .empty,

    // per-category profiler (sync-per-op device timing; the plan's methodology).
    profile: bool = false,
    zero_bias_host: []f32 = &.{},
    prof: Prof = .{},
    ptimer: ?ctxmod.Context.Timer = null,

    /// `dequant` is the block-quant weight -> f16 expansion `opMatmulQuant` does
    /// before its tensor-core GEMM. Kept separate from `matmul`, which would otherwise
    /// hide the fact that a batched prefill re-expands the WHOLE weight matrix on every
    /// call.
    pub const ProfCat = enum { matmul, dequant, prep, attn, elt, attn_scores, attn_softmax, attn_pv };
    pub const Prof = struct {
        /// Sized from ProfCat so adding a category can't desync the arrays.
        const ncat = @typeInfo(ProfCat).@"enum".field_names.len;
        ms: [ncat]f64 = @splat(0),
        n: [ncat]u32 = @splat(0),
        pub fn reset(self: *Prof) void {
            self.* = .{};
        }
    };

    /// Host-side zeros for a `null` bias on a path that still needs one (the
    /// hand-PTX arm's `bias_compact` does the m-pad compaction as well as the
    /// add, so it runs either way). Grown, never shrunk, and handed out WHOLE,
    /// the device weight cache keys on the host pointer and sizes from the first
    /// call, so a narrow slice cached first would leave every wider call reading
    /// past the end.
    pub fn zeroBias(self: *Backend, co: usize) Error![]const f32 {
        if (self.zero_bias_host.len < co) {
            const old = std.mem.sliceAsBytes(self.zero_bias_host);
            if (old.len != 0) {
                // Both device caches key on this host address, and an allocator that
                // hands it out again would have that data served these zeros.
                self.evictWeightRange(old);
            }
            self.gpa.free(self.zero_bias_host);
            self.zero_bias_host = self.gpa.alloc(f32, co) catch return error.OutOfMemory;
            @memset(self.zero_bias_host, 0);
        }
        return self.zero_bias_host;
    }

    /// Begin timing the next op (no-op unless `profile`). Pairs with `ptoc`.
    fn ptic(self: *Backend) void {
        if (!self.profile) return;
        if (self.ptimer == null) self.ptimer = self.ctx.timerCreate() catch null;
        if (self.ptimer) |t| self.ctx.timerBegin(t) catch {};
    }
    /// End timing and accumulate into category `c` (syncs the stream, exact
    /// host timing, matching the Vulkan --profile sync-per-op mode).
    fn ptoc(self: *Backend, c: ProfCat) void {
        if (!self.profile) return;
        if (self.ptimer) |t| {
            const ms = self.ctx.timerEndMs(t) catch return;
            self.prof.ms[@backingInt(c)] += ms;
            self.prof.n[@backingInt(c)] += 1;
        }
    }

    pub fn init(gpa: std.mem.Allocator) Error!*Backend {
        const self = try gpa.create(Backend);
        errdefer gpa.destroy(self);
        const c = try gpa.create(Context);
        errdefer gpa.destroy(c);
        c.* = try Context.init(gpa);
        self.* = .{ .ctx = c, .gpa = gpa };
        return self;
    }

    /// Make this backend's CUDA context current on the calling thread. CUDA
    /// driver contexts are per-thread state: a thread that issues device work
    /// (memcpy, launches) must have the context current or the driver returns
    /// CUDA_ERROR_INVALID_CONTEXT. `init` leaves the context current on the
    /// creating thread; any other thread that drives the backend (e.g. a UI
    /// app's generation worker) must call this once before its first device op.
    pub fn bindThread(self: *Backend) void {
        _ = self.ctx.api.cuCtxSetCurrent(self.ctx.ctx);
    }

    /// Build a backend in `.libs` mode: the normal driver Context plus dlopen'd
    /// cuBLASLt + cuDNN handles bound to the compute stream. Returns an error
    /// (caller falls back to CPU) if the driver, either library, or a handle is
    /// unavailable. The CUDA context is current after `init`, which cuBLASLt /
    /// cuDNN handle creation requires.
    pub fn initLibs(gpa: std.mem.Allocator) Error!*Backend {
        const self = try Backend.init(gpa);
        errdefer self.deinit();
        self.kernels = .libs;
        // Ships OFF: the cuDNN fused int8 GEMM+dequant is bit-exact but measured
        // NEUTRAL vs cuBLASLt+irescale (cuDNN's int8 matmul is ~0.22 s/step slower
        // than cuBLASLt IMMA, exactly canceling the irescale round-trip it removes).
        // cuBLASLt IMMA is the more-proven path; the fused graph stays dormant +
        // documented (MatmulDequantPlan, cuda-libs-i8fused-test).
        self.use_fused_i8 = false;

        var lt = cublaslt.Api.load() catch return error.LibraryUnavailable;
        errdefer lt.deinit();
        var lt_h: cublaslt.Handle = null;
        if (lt.cublasLtCreate(&lt_h) != cublaslt.SUCCESS) return error.CudaError;
        errdefer _ = lt.cublasLtDestroy(lt_h);

        // The library is LOADED here but its handle is NOT created: `cudnnCreate`
        // allocates cuDNN's internal device state, and an LLM session never
        // reaches it (attention goes through `opAttnDecode`; the cuDNN paths are
        // conv, SDPA and the dormant fused int8 matmul, all diffusion). Creating
        // it regardless was pure footprint on every chat session. See `dnnHandle`.
        var dnn = cudnn.Api.load() catch return error.LibraryUnavailable;
        errdefer dnn.deinit();

        const ws = try self.ctx.alloc(lt_workspace_bytes);

        self.libs = .{ .lt = lt, .lt_handle = lt_h, .dnn = dnn, .dnn_handle = null, .workspace = ws };
        return self;
    }

    /// The cuDNN handle, created on first use. `cudnnCreate` allocates device
    /// memory for cuDNN's internal state, so a session that never runs a conv,
    /// an SDPA plan or the fused int8 matmul never pays for it -- which is every
    /// LLM session, since attention there goes through `opAttnDecode`.
    ///
    /// Callers must go through this rather than reading `libs.dnn_handle`, or the
    /// first cuDNN call of a session gets a null handle.
    fn dnnHandle(self: *Backend) Error!cudnn.Handle {
        const L = &(self.libs orelse return error.CudaError);
        if (L.dnn_handle) |h| return h;
        var h: cudnn.Handle = null;
        if (L.dnn.cudnnCreate(&h) != cudnn.SUCCESS) return error.CudaError;
        _ = L.dnn.cudnnSetStream(h, self.ctx.stream);
        L.dnn_handle = h;
        return h;
    }

    pub fn deinit(self: *Backend) void {
        self.gpa.free(self.zero_bias_host);
        if (envSet("TP_WARMUP_PROFILE")) {
            std.debug.print(
                "[warmup] ptx-jit/load {d:.2}s ({d} mods) · cuBLASLt heuristic {d:.2}s ({d} shapes), timing {d:.2}s ({d} shapes) · cuDNN sdpa {d:.2}s ({d} plans) · HtoD {d:.2}GB (fill {d:.2}s, slot-wait {d:.2}s) · weight-prefetch stall {d:.2}s\n",
                .{
                    @as(f64, @floatFromInt(self.ctx.jit_ns)) / 1e9,        self.ctx.jit_count,
                    @as(f64, @floatFromInt(self.lt_heur_ns)) / 1e9,        self.lt_heur_count,
                    @as(f64, @floatFromInt(self.lt_time_ns)) / 1e9,        self.lt_time_count,
                    @as(f64, @floatFromInt(self.sdpa_ns)) / 1e9,           self.sdpa_count,
                    @as(f64, @floatFromInt(self.ctx.htod_bytes)) / 1e9,    @as(f64, @floatFromInt(self.ctx.stage_read_ns)) / 1e9,
                    @as(f64, @floatFromInt(self.ctx.stage_wait_ns)) / 1e9, @as(f64, @floatFromInt(self.wt_stall_ns)) / 1e9,
                },
            );
        }
        if (self.pf_thread) |t| {
            self.pf_shutdown.store(true, .release);
            self.pfWakeWorker(); // unpark it if it's blocked on an empty ring
            t.join(); // drains queued prefetches, then exits
        }
        // Every request is issued now; wait for the DMAs and the kernels so the frees
        // below never race them.
        _ = self.ctx.api.cuStreamSynchronize(self.ctx.xfer_stream);
        _ = self.ctx.api.cuStreamSynchronize(self.ctx.stream);
        if (self.libs) |*L| {
            var cit = self.conv_plans.valueIterator();
            while (cit.next()) |p| p.deinit(&L.dnn);
            self.conv_plans.deinit(self.gpa);
            var sit = self.sdpa_plans.valueIterator();
            while (sit.next()) |p| p.deinit(&L.dnn);
            self.sdpa_plans.deinit(self.gpa);
            var mit = self.mdq_plans.valueIterator();
            while (mit.next()) |p| p.deinit(&L.dnn);
            self.mdq_plans.deinit(self.gpa);
            self.i8_routes.deinit(self.gpa);
            var pit = self.lt_plans.valueIterator();
            while (pit.next()) |p| {
                _ = L.lt.cublasLtMatmulDescDestroy(p.desc);
                if (p.plain != null) _ = L.lt.cublasLtMatmulDescDestroy(p.plain);
                _ = L.lt.cublasLtMatrixLayoutDestroy(p.adesc);
                _ = L.lt.cublasLtMatrixLayoutDestroy(p.bdesc);
                _ = L.lt.cublasLtMatrixLayoutDestroy(p.ddesc);
            }
            self.lt_plans.deinit(self.gpa);
            self.ctx.free(&L.workspace);
            if (L.dnn_handle != null) _ = L.dnn.cudnnDestroy(L.dnn_handle);
            if (L.lt_handle != null) _ = L.lt.cublasLtDestroy(L.lt_handle);
            L.dnn.deinit();
            L.lt.deinit();
            self.libs = null;
        }
        self.drainPending();
        self.free_pending.deinit(self.gpa);
        self.drainPool();
        self.weight_pool.deinit(self.gpa);
        inline for (host_keyed_fields) |f| @field(self, f).deinit(self, self.gpa);
        self.prep_mods.deinit(self.gpa);
        self.conv_pipe_fns.deinit(self.gpa);
        self.gemm16_pipe_fns.deinit(self.gpa);
        for (self.prep_owned.items) |m| m.unload(self.ctx);
        self.prep_owned.deinit(self.gpa);
        self.bq_prep_mods.deinit(self.gpa);
        self.bq_dec_mods.deinit(self.gpa);
        for (self.bq_mods_owned.items) |m| m.unload(self.ctx);
        self.bq_mods_owned.deinit(self.gpa);
        self.i4_prep_mods.deinit(self.gpa);
        for (self.i4_prep_owned.items) |m| m.unload(self.ctx);
        self.i4_prep_owned.deinit(self.gpa);
        for (&self.fused_mods) |*mods| for (&mods.values) |m| if (m) |mm| mm.unload(self.ctx);
        for (&self.f4prep_mods.values) |m| if (m) |mm| mm.unload(self.ctx);
        if (self.mm_mod) |m| m.unload(self.ctx);
        if (self.hgemm_mod) |m| m.unload(self.ctx);
        if (self.hgemm_x_mod) |m| m.unload(self.ctx);
        if (self.mmq_q4k_mod) |m| m.unload(self.ctx);
        if (self.mmq_pipe_mod) |m| m.unload(self.ctx);
        if (self.mmq_pipe5_mod) |m| m.unload(self.ctx);
        if (self.mmq_pipe_iq4_mod) |m| m.unload(self.ctx);
        if (self.mmq_pipe96_mod) |m| m.unload(self.ctx);
        if (self.mmq_pipe96_5_mod) |m| m.unload(self.ctx);
        if (self.mmq_pipe96_iq4_mod) |m| m.unload(self.ctx);
        if (self.mmq_pipe16_mod) |m| m.unload(self.ctx);
        if (self.mmq_pipe16_5_mod) |m| m.unload(self.ctx);
        if (self.mmq_pipe64_mod) |m| m.unload(self.ctx);
        if (self.mmq_pipe96_64_mod) |m| m.unload(self.ctx);
        if (self.mmq_pipe16_64_mod) |m| m.unload(self.ctx);
        if (self.mmq_pipe64t_mod) |m| m.unload(self.ctx);
        if (self.mmq_pipe64t_5_mod) |m| m.unload(self.ctx);
        if (self.mmq_pipe5_64_mod) |m| m.unload(self.ctx);
        if (self.mmq_pipe96_5_64_mod) |m| m.unload(self.ctx);
        if (self.mmq_pipe16_5_64_mod) |m| m.unload(self.ctx);
        if (self.mmq_pipe6_mod) |m| m.unload(self.ctx);
        if (self.mmq_pipe6_96_mod) |m| m.unload(self.ctx);
        if (self.mmq_pipe6_64_mod) |m| m.unload(self.ctx);
        if (self.mmq_pipe6_96_64_mod) |m| m.unload(self.ctx);
        if (self.mmq_pipe6_w8_mod) |m| m.unload(self.ctx);
        if (self.mmq_pipe6_96_w8_mod) |m| m.unload(self.ctx);
        if (self.mmq_pipe6_expert_mod) |m| m.unload(self.ctx);
        if (self.mmq_pipe1_mod) |m| m.unload(self.ctx);
        if (self.mmq_pipe8_mod) |m| m.unload(self.ctx);
        for (self.mmq_pipe2_mod) |mo| if (mo) |m| m.unload(self.ctx);
        if (self.gdn_chunk_mod) |m| m.unload(self.ctx);
        if (self.attn_g_mod) |m| m.unload(self.ctx);
        if (self.hgemm_bf16_mod) |m| m.unload(self.ctx);
        for (&self.hgemm_epi_mods) |*mods| for (&mods.values) |m| if (m) |mm| mm.unload(self.ctx);
        if (self.hgemm_b_mod) |m| m.unload(self.ctx);
        if (self.hgemm_bc16_mod) |m| m.unload(self.ctx);
        if (self.hgemm_ao_mod) |m| m.unload(self.ctx);
        if (self.hgemm_ao32_mod) |m| m.unload(self.ctx);
        for (self.elt_mods.items) |m| m.unload(self.ctx);
        self.elt_mods.deinit(self.gpa);
        self.elt_fns.deinit(self.gpa);
        self.fa_fns.deinit(self.gpa);
        self.sage_fns.deinit(self.gpa);
        if (self.dual_mod) |m| m.unload(self.ctx);
        self.dual_fns.deinit(self.gpa);
        for (self.irescale_mods) |mm| if (mm) |m| m.unload(self.ctx);
        inline for (scratch_fields) |f| self.tensorDestroy(&@field(self, f));
        for (self.consts.items) |*c| self.tensorDestroy(&c.db);
        self.consts.deinit(self.gpa);
        if (self.ptimer) |t| self.ctx.timerDestroy(t);
        self.ctx.deinit();
        self.gpa.destroy(self.ctx);
        const gpa = self.gpa;
        gpa.destroy(self);
    }

    pub fn deviceName(self: *Backend) []const u8 {
        return self.ctx.deviceName();
    }

    /// Enable async weight streaming: allocate a pinned staging ring and spawn a
    /// prefetch thread. The DiT driver prefetches block N+1's weights (via
    /// prefetchWeight) while block N computes; the thread does the mmap->pinned
    /// memcpy + async DMA off the main thread, so the upload overlaps compute.
    /// No-op / falls back to synchronous uploads if pinning or the thread fails.
    /// 128 MiB slots cover the largest DiT weight (mlp ~101 MiB).
    pub fn enableAsyncStreaming(self: *Backend, io: std.Io) void {
        if (!self.ctx.initStaging(128 << 20, io)) return;
        self.pf_io = io; // used by the thread to block/wake on the empty-ring futex
        self.pf_thread = std.Thread.spawn(.{}, prefetchLoop, .{self}) catch return;
        self.async_uploads = true;
    }

    /// LLM weight residency: pin EVERY weight on first touch (immune to LRU
    /// eviction), so decode never degrades to per-token PCIe re-streaming,
    /// an LLM that outgrows VRAM offloads whole layers to the CPU instead
    /// (measured ~2.5x faster than streaming, and streaming's LRU-vs-cyclic-
    /// walk pathology re-uploads ~the whole model per token the moment the
    /// budget falls short). A weight that physically can't allocate is a hard
    /// DeviceOutOfMemory for the model's offload machinery to handle. Never
    /// call on a diffusion backend (see pin_budget).
    pub fn pinAllWeights(self: *Backend) void {
        self.pin_budget = std.math.maxInt(u64);
    }

    /// Keep current pins but make later weight-cache misses evictable.
    pub fn freezeWeightPins(self: *Backend) void {
        self.pin_budget = self.pinned_bytes;
    }

    /// Block the prefetch thread until `pf_wake` changes from `expect` (an
    /// enqueue or shutdown bumps it). Uses `std.Io`'s cross-platform futex; the
    /// uncancelable variant is safe from this raw (non-Io-runtime) thread.
    fn pfWaitForWork(self: *Backend, expect: u32) void {
        self.pf_io.futexWaitUncancelable(u32, &self.pf_wake.raw, expect);
    }

    /// Wake the prefetch thread if it's parked in `pfWaitForWork`. Bumps `pf_wake`
    /// (release) BEFORE the wake so a park racing it observes the new value.
    fn pfWakeWorker(self: *Backend) void {
        _ = self.pf_wake.fetchAdd(1, .release);
        self.pf_io.futexWake(u32, &self.pf_wake.raw, 1);
    }

    /// Prefetch-thread body: drain the request ring, uploading each weight through
    /// the pinned staging ring on the transfer stream (blocks THIS thread on the
    /// mmap->pinned memcpy and slot reuse, never the main thread). Advances
    /// pf_completed so consumers know a weight's upload event is recorded.
    fn prefetchLoop(self: *Backend) void {
        _ = self.ctx.api.cuCtxSetCurrent(self.ctx.ctx);
        while (true) {
            const tail = self.pf_tail.load(.monotonic);
            const head = self.pf_head.load(.acquire); // publishes the ring slot
            if (tail == head) {
                if (self.pf_shutdown.load(.acquire)) return; // drained + shutdown
                // Ring empty: sleep until an enqueue (or shutdown) bumps pf_wake,
                // instead of yield-spinning. Sample the wake signal, then re-check
                // for work published in the meantime so no wakeup is lost, the
                // producer stores head BEFORE bumping pf_wake, so if it raced in
                // after our top-of-loop head load, either the re-check sees it or
                // pf_wake has already moved past `w` and the wait returns at once.
                const w = self.pf_wake.load(.acquire);
                if (self.pf_head.load(.acquire) != head or self.pf_shutdown.load(.acquire)) continue;
                self.pfWaitForWork(w);
                continue;
            }
            if (builtin.is_test) while (self.pf_test.hold.load(.acquire)) std.Thread.yield() catch {};
            const req = self.pf_ring[tail % pf_ring_sz];
            const cb = ctxmod.Buffer{ .ptr = req.db.ptr(), .bytes = @intCast(req.db.size) };
            if (req.after) |after| _ = self.ctx.api.cuStreamWaitEvent(self.ctx.xfer_stream, after, 0);
            self.ctx.uploadStaged(cb, req.bytes, req.ev) catch {};
            self.pf_tail.store(tail + 1, .release);
            self.pf_completed.store(req.gen, .release); // FIFO: gens complete in order
        }
    }

    /// Queue a weight upload for the prefetch thread (main thread). Allocates the
    /// device buffer + event now (touching the cache/budget, which is main-only)
    /// and enqueues the mmap->device copy for the thread. No-op if already cached.
    pub fn prefetchWeight(self: *Backend, bytes: []const u8) void {
        if (!self.async_uploads) return;
        const key = @intFromPtr(bytes.ptr);
        self.use_counter += 1;
        if (self.aliasWeight(key, bytes)) |_| return;
        if (self.weights.map.getPtr(key)) |e| {
            e.last_use = self.use_counter;
            return; // already resident or in flight
        }
        // Bound prefetch-ahead by live VRAM (see pin_floor; off -> no throttle,
        // the LLM path). A prefetched weight is held `awaiting_use` (unevictable)
        // until the compute consumes it, so prefetching under pressure piles up
        // unreclaimable bytes and starves the current block's activation scratch
        // the exact OOM the [oom-dbg] "await=N" tally reports. When free VRAM is
        // at the floor, skip the prefetch: cachedWeight sync-loads the weight on
        // demand once the block's scratch has freed, and prefetch resumes as room
        // opens.
        // Unknown reading: skip too. Prefetch is an optimization and cachedWeight
        // sync-loads on miss, so declining costs speed where guessing costs an OOM.
        if (self.pin_floor != 0) {
            const mi = self.ctx.memGetInfo();
            if (mi == null or mi.?.free < bytes.len + self.pin_floor) return;
        }
        self.reserveForWeights(bytes.len);
        const pin = self.pinNew(bytes.len);
        const db = self.weightBufAcquire(bytes.len, pin) catch {
            if (pin) self.pinned_bytes -|= bytes.len; // refund the unused claim
            return; // best-effort; cachedWeight sync-falls-back on miss
        };
        const ev = self.ctx.eventCreate() catch return self.prefetchAbandon(db, pin, null);
        const head = self.pf_head.load(.monotonic);
        if (head - self.pf_tail.load(.acquire) >= pf_ring_sz) return self.prefetchAbandon(db, pin, ev); // ring full
        // Once queued, the cache entry is the only owner of the buffer and event, so its
        // slot is reserved before the request goes into the ring.
        self.weights.ensureUnusedCapacity(self.gpa, 1) catch return self.prefetchAbandon(db, pin, ev);
        self.pf_gen += 1;
        const gen = self.pf_gen;
        self.weight_upload_bytes += bytes.len;
        self.pf_ring[head % pf_ring_sz] = .{ .bytes = bytes, .db = db, .ev = ev, .gen = gen };
        self.pf_head.store(head + 1, .release); // publish the slot to the thread
        self.pfWakeWorker(); // unpark the prefetch thread if it was blocked on an empty ring
        self.weights.putAssumeCapacity(key, bytes, .{ .db = db, .last_use = self.use_counter, .pinned = pin, .scoped = self.weight_scope, .noise_id = self.nextNoiseId(), .awaiting_use = true, .upload_ev = ev, .pf_gen = gen });
    }

    /// Undo a prefetch that was never queued: its buffer goes back to the pool and its
    /// pin claim back to streamed circulation. `cachedWeight` loads the weight on use.
    fn prefetchAbandon(self: *Backend, db: DeviceBuffer, pin: bool, ev: ?cu.CUevent) void {
        if (ev) |e| self.ctx.eventDestroy(e);
        if (pin) {
            self.pinned_bytes -|= db.size;
            self.streamed_bytes += db.size;
        }
        self.poolPut(db);
    }

    // ---- buffers ------------------------------------------------------------

    pub fn tensorCreate(self: *Backend, size: u64) Error!DeviceBuffer {
        const db = try self.allocBuffer(size);
        weight_pin.noteWorkingSet(self);
        return db;
    }

    /// `tensorCreate` without the working-set note, for a weight's buffer: its bytes join
    /// `streamed_bytes` only once this returns.
    fn allocBuffer(self: *Backend, size: u64) Error!DeviceBuffer {
        return self.allocLadder(size, DeviceBuffer, plainAlloc);
    }

    fn plainAlloc(self: *Backend, size: u64) ctxmod.Error!DeviceBuffer {
        const b = try self.ctx.alloc(@intCast(size));
        var db = dbFromPtr(b.ptr, size);
        db.tag = b.tag; // carry the component tag for accurate free-time accounting
        return db;
    }

    /// Run `raw` under the budget and the reclaim ladder: what every weight and
    /// activation allocation goes through.
    fn allocLadder(self: *Backend, size: u64, comptime R: type, comptime raw: fn (*Backend, u64) ctxmod.Error!R) Error!R {
        // High-water the largest single allocation this model has ever asked for.
        // The residency planner needs it: a promote loop that fills to the ceiling
        // and leaves only a fixed margin will OOM the moment a forward pass wants a
        // transient buffer bigger than that margin, and "how big does this model's
        // biggest buffer get" is not something worth predicting when the allocator
        // can just report it. Recorded on REQUEST, not on success, so an allocation
        // that OOM'd still teaches the planner how much room to leave next time.
        if (size > self.max_alloc_bytes) self.max_alloc_bytes = size;
        while (true) {
            // An explicit --vram-budget is a CEILING, not a hint. Refuse to go past
            // it and run the same reclaim ladder a physical OOM runs, so the budget
            // reaches everything device memory goes to (the recycle pool, deferred
            // frees, activations), not just the weight cache the reserve loop steers.
            // Inert when no budget is set.
            if (self.budgetOvershoot(size) != 0) {
                // Unlike a physical OOM, this fires while the stream is still busy:
                // the rungs below free buffers outright (the pool, an unconsumed
                // prefetch) and queued kernels may still be reading them. Drain
                // first so nothing is in flight when they go.
                _ = self.ctx.api.cuStreamSynchronize(self.ctx.stream);
                if (self.reclaimRung(size, true)) continue;
                return self.allocFailed(size, true);
            }
            if (raw(self, size)) |r| {
                return r;
            } else |err| {
                if (err != error.DeviceOutOfMemory) return error.CudaError;
                if (self.reclaimRung(size, false)) continue;
                return self.allocFailed(size, false);
            }
        }
    }

    /// Give up on an allocation. Drains the stream first: the caller unwinds
    /// through `errdefer`s that free buffers, and kernels queued against them
    /// are still in flight, which surfaces as CUDA_ERROR_ILLEGAL_ADDRESS at the
    /// next synchronize, losing the context. A failure has nothing left to be
    /// fast about, so pay the stall and let the error be the error.
    ///
    /// `budget_bound` separates the two ways to run out: the card is full, or
    /// the card has room and `--vram-budget` is what said no. Only weights
    /// stream, so a budget under the activation working set cannot be met at
    /// any streaming level, and "DeviceOutOfMemory" on a card with 20 GB free
    /// sends the reader hunting the wrong thing.
    fn allocFailed(self: *Backend, size: u64, budget_bound: bool) Error {
        _ = self.ctx.api.cuStreamSynchronize(self.ctx.stream);
        if (budget_bound) std.log.err(
            "[vram] --vram-budget {d}MB refused a {d}MB allocation with {d}MB already held. " ++
                "Activations cannot stream, so raise the budget or render smaller.",
            .{ self.budget_override >> 20, size >> 20, self.ctx.device_used >> 20 },
        );
        // What the ladder could not free, and why, from its last pass.
        const es = self.evict_skip;
        std.log.err("[vram] held: pinned={d}MB streamed={d}MB pending={d}MB free={d}MB · te={d} dit={d} vae={d} latent={d} other={d}MB · cache={d} unevictable: pin={d} await={d} mru={d} pf={d} small={d}", .{
            self.pinned_bytes >> 20,                 self.streamed_bytes >> 20,           self.pending_free_bytes >> 20,
            self.ctx.freeMiB(),                      self.memTagUsed(.te) >> 20,          self.memTagUsed(.dit) >> 20,
            self.memTagUsed(.vae) >> 20,             self.memTagUsed(.latent) >> 20,      self.memTagUsed(.other) >> 20,
            self.weights.map.count(),                es.pin,                              es.awaiting,
            es.mru,                                  es.pf,                               es.small,
        });
        return error.DeviceOutOfMemory;
    }

    /// Final OOM-ladder rung: ask the coordinator to free `needed` bytes held by
    /// another device context on this card (see `foreign_reclaim`). Returns true
    /// when something was freed, i.e. the caller should retry.
    ///
    /// Terminates: the peer's residency strictly decreases on each success and it
    /// reports 0 once it has nothing evictable left, so a retry loop guarded on
    /// this cannot spin.
    fn foreignReclaim(self: *Backend, needed: u64) bool {
        return self.requestForeignRoom(needed) != 0;
    }

    /// Ask the coordinator to free `needed` bytes held by another device context
    /// on this card; returns the bytes it actually freed. Same rung as the OOM
    /// ladder's last step, reachable WITHOUT an allocation having failed, because
    /// the residency planner needs it: `residency.promoteBack` declines to promote
    /// when the card is full, and declining allocates nothing, so the OOM path can
    /// never fire on its behalf. No hook (the CLI, tp-llm) returns 0.
    pub fn requestForeignRoom(self: *Backend, needed: u64) u64 {
        const fr = self.foreign_reclaim orelse return 0;
        const got = fr.call(fr.ctx, needed);
        // The peer's context was made current on this thread to free its memory.
        // Restore ours before the caller retries, or the retry allocates into (or
        // outright fails against) the wrong context.
        self.bindThread();
        if (got == 0) return 0;
        std.log.info("[vram] cross-context reclaim: needed {d} MiB, another context freed {d} MiB ({d} MiB now free)", .{
            needed >> 20, got >> 20, self.ctx.freeMiB(),
        });
        return got;
    }

    /// Synchronously drain all deferred-frees (teardown / evictWeights).
    fn drainPending(self: *Backend) void {
        for (self.free_pending.items) |pf| {
            _ = self.ctx.api.cuEventSynchronize(pf.ev);
            self.ctx.eventDestroy(pf.ev);
            var db = pf.db;
            self.tensorDestroy(&db);
        }
        self.free_pending.clearRetainingCapacity();
        self.pending_free_bytes = 0;
    }

    /// Headroom for a new weight upload (bytes). Bounded by the live device-free
    /// query (cuMemGetInfo, sees other processes) and, if set, our --vram-budget
    /// ceiling minus what we already hold.
    /// Live free device memory (headroom), for the dynamic KV/layer offload
    /// scheduler to decide when to migrate a layer to the host.
    pub fn headroom(self: *Backend) u64 {
        return self.budgetHeadroom();
    }
    /// Stands in for the live reading when the card cannot be asked. Large enough
    /// that `@min(budget, used + headroom())` collapses to the budget, small
    /// enough that the additions its callers do cannot overflow.
    const headroom_unknown: u64 = 1 << 60;

    fn budgetHeadroom(self: *Backend) u64 {
        // A failed query is not zero headroom. Every caller sheds residency when
        // this is small, so returning 0 for "could not ask" offloads the model to
        // the host to free memory that was never short.
        const mi = self.ctx.memGetInfo() orelse {
            if (self.budget_override != 0) return self.budget_override -| self.ctx.device_used;
            return headroom_unknown;
        };
        const live = mi.free * 9 / 10; // 10% margin (frag/overhead)
        if (self.budget_override != 0) {
            return @min(self.budget_override -| self.ctx.device_used, live);
        }
        return live;
    }

    /// Free any deferred-free buffers whose last-GEMM event has signaled (async
    /// path). Non-blocking (cuEventQuery); called at the top of reserveForWeights.
    fn reclaimPending(self: *Backend) void {
        var i: usize = 0;
        while (i < self.free_pending.items.len) {
            const pf = self.free_pending.items[i];
            if (self.ctx.api.cuEventQuery(pf.ev) == cu.CUDA_SUCCESS) {
                self.ctx.eventDestroy(pf.ev);
                self.pending_free_bytes -= pf.db.size;
                self.poolPut(pf.db); // recycle, cuMemFree under DMA load costs ~1 ms
                _ = self.free_pending.swapRemove(i);
            } else i += 1;
        }
    }

    /// Block on the oldest deferred-free buffer and reclaim it (the reactive path
    /// when a fresh alloc physically OOMs). Returns false if none pending.
    fn blockOldestPending(self: *Backend) bool {
        if (self.free_pending.items.len == 0) return false;
        const pf = self.free_pending.orderedRemove(0);
        _ = self.ctx.api.cuEventSynchronize(pf.ev);
        self.ctx.eventDestroy(pf.ev);
        self.pending_free_bytes -= pf.db.size;
        self.streamed_bytes -|= pf.db.size;
        var db = pf.db;
        self.tensorDestroy(&db);
        return true;
    }

    /// Evict the least-recently-used cached weight (false if the cache holds only
    /// the protected MRU).
    ///
    /// CRITICAL: never evict the MOST-recently-used weight. An op (e.g. opI8Gemm)
    /// fetches its weight, then fetches weight_scale, that second fetch's reserve
    /// must not free the weight the imminent kernel reads. Unlike Vulkan (where
    /// eviction flushes recorded ops already bound to the weight), CUDA launches
    /// after both fetches, so the just-fetched weight is protected here instead.
    ///
    /// Async path: DEFER the free (record a compute-stream event; reclaim once the
    /// weight's last GEMM signals) so eviction doesn't stall the pipeline, the
    /// buffer lingers a moment (soft-over-budget, physical VRAM has room) and the
    /// next weight uploads concurrently. Sync path: cuStreamSynchronize then free.
    /// Total device bytes currently held (weights + KV + buffers).
    pub fn memGetInfo(self: *Backend) ?ctxmod.Context.MemInfo {
        return self.ctx.memGetInfo();
    }

    pub fn freeMiB(self: *Backend) u64 {
        return self.ctx.freeMiB();
    }

    pub fn deviceUsed(self: *Backend) u64 {
        return self.ctx.device_used;
    }

    /// `weight_pin.pinMeasured`, demoting the pins above a lowered cap.
    pub fn pinMeasured(self: *Backend, working_set: u64, margin: u64, lockstep_block: ?u64) ?u64 {
        const cap = weight_pin.pinMeasured(self, working_set, margin, lockstep_block) orelse return null;
        while (self.pinned_bytes > cap and self.evictOneWeight(true, true)) {}
        return cap;
    }

    /// Host-to-device weight bytes this backend has uploaded so far, prefetched or
    /// on a miss. A step's difference is what re-streamed during it, which no
    /// cache count can say: a weight that is not cached may be one nobody reads.
    pub fn weightUploadBytes(self: *const Backend) u64 {
        return self.weight_upload_bytes;
    }

    /// High-water of `deviceUsed` since `resetUsedPeak`.
    pub fn usedPeak(self: *Backend) u64 {
        return self.ctx.device_used_peak;
    }
    pub fn resetUsedPeak(self: *Backend) void {
        self.ctx.device_used_peak = self.ctx.device_used;
    }

    /// Device bytes held outside the weight cache: activations, scratch, workspaces.
    /// `streamed_bytes` counts the deferred frees and the pool too, so this is exact.
    pub fn nonWeightBytes(self: *const Backend) u64 {
        return self.ctx.device_used -| (self.pinned_bytes + self.streamed_bytes);
    }

    /// The most `nonWeightBytes` reached since `resetWorkingSetPeak`.
    pub fn workingSetPeak(self: *const Backend) u64 {
        return self.ws_peak;
    }
    pub fn resetWorkingSetPeak(self: *Backend) void {
        weight_pin.resetWorkingSetPeak(self);
    }

    /// Bytes held by UNPINNED cached weights, i.e. VRAM that will free itself
    /// (evict + re-stream on next use) under allocation pressure. Added to the
    /// live free VRAM this is the room actually reachable for pinning the next
    /// model, even when another process holds part of the card.
    pub fn evictableWeightBytes(self: *Backend) u64 {
        return self.streamed_bytes;
    }

    /// Bytes held by PINNED cached weights (the resident model kept off the LRU).
    pub fn pinnedWeightBytes(self: *Backend) u64 {
        return self.pinned_bytes;
    }

    /// The largest single device allocation this backend has been asked for. The
    /// residency planner keeps at least this much free so a promote cannot leave
    /// the card too full for the next forward's transient buffers. Self-tuning: it
    /// starts at 0 and learns the real figure on the first prefill.
    pub fn largestAllocation(self: *Backend) u64 {
        return self.max_alloc_bytes;
    }

    /// Bytes currently held by the dequant staging buffers `opMatmulQuant` sizes
    /// to the widest weight it has been asked to expand. Zero until the first
    /// BATCHED forward, which is exactly why `residency.demand` has to predict
    /// them for a cold model and net off this figure once they exist.
    pub fn dequantScratchBytes(self: *Backend) u64 {
        return self.fp8_w16.size + self.fp8_a16.size;
    }

    /// Enable MEASURED per-component device-memory attribution (VRAM meter). The
    /// pipeline turns this on for the diffusion backend only; LLM decode leaves
    /// it off so its allocator stays a plain counter.
    pub fn enableMemTags(self: *Backend) void {
        self.ctx.track_tags = true;
    }

    /// Turn on attribution for an LLM session. Unlike the diffusion pipeline,
    /// which brackets each stage and so names every allocation as it makes it,
    /// an LLM has no phases: it allocates its activation buffers once and then
    /// runs. So the standing tag is `lm_act` and the paths that are NOT
    /// activations (the weight cache, K/V, dequant staging) override it locally.
    /// `lm_act` therefore reads as "everything the stepper allocated that isn't
    /// one of the named three", which is exactly the residual worth seeing.
    ///
    /// Call before the MODEL allocates anything. Whatever the backend itself
    /// already holds (`initLibs` takes the cuBLASLt workspace) is seeded into
    /// `other` rather than asserted away: tagging is skipped at alloc time while
    /// it is off but applied at free time regardless, so those buffers would
    /// decrement a counter they never incremented, saturate it at zero, and leave
    /// the partition permanently short of `deviceUsed`.
    pub fn enableLlmMemTags(self: *Backend) void {
        self.ctx.track_tags = true;
        self.weight_tag = .lm_weights;
        self.ctx.mem_tag_used[@backingInt(ctxmod.MemTag.other)] = self.ctx.device_used;
        self.ctx.mem_tag = .lm_act;
    }

    /// Attribute allocations made until `end()` to `tag`, restoring whatever was
    /// current before. Saving and restoring rather than setting back to `.other`
    /// is what lets these nest: a weight upload triggered from inside a tagged
    /// phase must not silently retag the rest of that phase.
    const TagScope = struct {
        ctx: *ctxmod.Context,
        prev: ctxmod.MemTag,
        fn end(self: TagScope) void {
            self.ctx.mem_tag = self.prev;
        }
    };
    fn tagScope(self: *Backend, tag: ctxmod.MemTag) TagScope {
        const s: TagScope = .{ .ctx = self.ctx, .prev = self.ctx.mem_tag };
        self.ctx.mem_tag = tag;
        return s;
    }

    /// A tag scope that applies ONLY on an LLM backend. Null on the diffusion
    /// one, whose phase brackets (`te`/`dit`/`vae`) already own these bytes: a
    /// weight uploaded or a staging buffer allocated mid-DiT belongs to the DiT,
    /// and retagging it would move it out of the segment it was measured for.
    fn lmTagScope(self: *Backend, tag: ctxmod.MemTag) ?TagScope {
        if (self.weight_tag == null) return null;
        return self.tagScope(tag);
    }

    /// Live device bytes per tag, indexed by `@intFromEnum`. Sums to
    /// `deviceUsed()` once every allocation path attributes its bytes; the
    /// difference is what nothing has claimed, which is the number worth looking
    /// at rather than one hidden inside a component.
    pub fn memTagBreakdown(self: *Backend) [ctxmod.MemTag.count]u64 {
        var out: [ctxmod.MemTag.count]u64 = @splat(0);
        for (&out, 0..) |*v, i| v.* = self.ctx.memTagUsed(@fromBackingInt(@intCast(i)));
        return out;
    }

    /// Report one named activation buffer as it is created (TP_DUMP_VRAM only).
    /// The tag totals say how big `lm_act` is; this says WHICH buffer it is,
    /// which is the next question every time and is otherwise a rebuild away.
    /// Callers pass the struct field name, so the list follows the buffer table
    /// rather than being a second copy of it that can drift.
    pub fn noteBuf(_: *Backend, name: []const u8, size: u64) void {
        if (std.c.getenv("TP_DUMP_VRAM") == null) return;
        std.debug.print("[vram-dbg] buf {s: <14} {d: >6} KiB\n", .{ name, size >> 10 });
    }

    /// How many PTX modules the driver has JIT'd, and the wall time it spent.
    /// Their cubins live in device memory the allocator never sees, so this is a
    /// standing suspect for the gap between our counters and the driver's
    /// per-process figure.
    pub fn jitStats(self: *Backend) struct { count: u64, ns: u64 } {
        return .{ .count = self.ctx.jit_count, .ns = self.ctx.jit_ns };
    }

    /// Free resident weights so the footprint fits `budget` (the GUI VRAM limit
    /// lowered while idle). Coarse: if over budget, drop the whole weight cache,
    /// the next generate() re-uploads what fits its (new) pin budget. Caller must
    /// bind the context and ensure no worker is in flight.
    pub fn trimToBudget(self: *Backend, budget: u64) void {
        if (@as(u64, self.ctx.device_used) <= budget) return;
        self.evictWeights();
    }
    pub fn setMemTag(self: *Backend, tag: ctxmod.MemTag) void {
        self.ctx.setMemTag(tag);
    }
    pub fn memTagUsed(self: *Backend, tag: ctxmod.MemTag) u64 {
        return self.ctx.memTagUsed(tag);
    }

    /// Free every device copy of the weight `bytes` (`evictWeightRange`): the dynamic
    /// offload scheduler migrates a layer to the host, so its weights won't be read on
    /// the device again. Refunds the pin claim (LLM weights are always pinned), so a
    /// migrated-back layer can pin again. No-op if not resident.
    pub fn evictWeightBytes(self: *Backend, bytes: []const u8) void {
        self.evictWeightRange(bytes);
    }

    /// The map fields keyed by a host address, which every eviction below walks, and
    /// those keyed on something else (a shape, a size, a static PTX text, a device
    /// buffer). `constBuffer`'s `consts` keys on static data, which is never freed.
    const host_keyed_fields = host_keyed.fieldsOf(Backend, &.{
        "consts",        "free_pending", "weight_pool",   "sdpa_plans",   "conv_plans",
        "mdq_plans",     "i8_routes",    "fa_fns",        "sage_fns",     "prep_mods",
        "conv_pipe_fns", "prep_owned",   "lt_plans",      "bq_prep_mods", "bq_dec_mods",
        "bq_mods_owned", "i4_prep_mods", "i4_prep_owned", "elt_fns",      "elt_mods",
        "dual_fns",      "gemm16_pipe_fns",
    });

    /// Free the device copy of every weight, and everything derived from one (a
    /// converted copy, a 16-bit bias, block-quant row scales, a group view), keyed
    /// anywhere inside `bytes`. A caller that hands a GEMM a SUB-SLICE of a buffer keys
    /// the cache on that inner pointer (a fused linear's rows out of one LoRA B factor,
    /// `lora_cuda.applyRange`), so evicting the buffer's own address alone leaves those
    /// entries behind to be served to whatever the allocator hands the address to next.
    pub fn evictWeightRange(self: *Backend, bytes: []const u8) void {
        const lo = @intFromPtr(bytes.ptr);
        const hi = lo + bytes.len;
        const any = blk: {
            inline for (host_keyed_fields) |f| if (@field(self, f).anyIn(lo, hi)) break :blk true;
            break :blk false;
        };
        if (!any) return;
        _ = self.ctx.api.cuStreamSynchronize(self.ctx.stream);
        inline for (host_keyed_fields) |f| @field(self, f).evictRange(self, lo, hi);
    }

    fn derivedKey(bytes: []const u8, out: Dt) usize {
        return derivedAddrKey(@intFromPtr(bytes.ptr), out);
    }

    fn derivedAddrKey(a: usize, out: Dt) usize {
        std.debug.assert(a & ~key_addr_mask == 0);
        return a | (@as(usize, @backingInt(out) + 1) << 56);
    }

    fn evictWeightKey(self: *Backend, key: usize) void {
        _ = self.weights.remove(self, key);
    }

    fn releaseWeight(self: *Backend, _: usize, e: *WeightEntry) void {
        self.retireUpload(e);
        _ = self.ctx.api.cuStreamSynchronize(self.ctx.stream);
        if (e.pinned) self.pinned_bytes -|= e.db.size else self.streamed_bytes -|= e.db.size;
        if (e.db.buf == .null_handle) return;
        switch (shared_weights.table.drop(e.db.ptr())) {
            .not_shared => self.tensorDestroy(&e.db),
            .held => self.ctx.uncharge(@intCast(e.db.size), e.db.tag),
            .last => |a| {
                self.ctx.uncharge(@intCast(e.db.size), e.db.tag);
                shared_weights.destroy(self.ctx, a);
            },
        }
        e.db = .{};
    }

    /// Wait until the prefetch thread has issued every request up to `gen`: it no
    /// longer reads that request's host bytes, and its DMA and event are queued.
    fn awaitIssued(self: *Backend, gen: u64) void {
        if (self.pf_completed.load(.acquire) >= gen) return;
        if (builtin.is_test) self.pf_test.waited.store(true, .release);
        const t0 = ctxmod.monoNs();
        while (self.pf_completed.load(.acquire) < gen) std.Thread.yield() catch {};
        self.wt_stall_ns += ctxmod.monoNs() -% t0;
    }

    /// Order the compute stream after `e`'s upload and drop its event. Whatever frees
    /// `e.db` must come through here first: a prefetch still in the ring has not
    /// recorded the event yet, so waiting on it alone would not wait at all.
    fn retireUpload(self: *Backend, e: *WeightEntry) void {
        self.awaitIssued(e.pf_gen);
        const ev = e.upload_ev orelse return;
        self.ctx.computeWaitEvent(ev) catch {};
        self.ctx.eventDestroy(ev);
        e.upload_ev = null;
    }

    /// `pins` also takes pinned weights, demoting them to streamed: the last thing
    /// a diffusion backend can give up, since activations cannot stream. Ignored on
    /// an LLM backend (`pinAllWeights`), whose weights must never stream.
    fn evictOneWeight(self: *Backend, allow_small: bool, pins: bool) bool {
        const take_pins = pins and weight_pin.demotable(self);
        // An unissued prefetch is passed over rather than waited for, which would
        // block this thread on every request queued ahead of it.
        const completed = self.pf_completed.load(.acquire);
        var mru_use: u64 = 0;
        var it0 = self.weights.map.valueIterator();
        while (it0.next()) |e| {
            if (e.last_use > mru_use) mru_use = e.last_use;
        }
        var lru_key: usize = undefined;
        var lru_use: u64 = std.math.maxInt(u64);
        var sk_pin: usize = 0;
        var sk_await: usize = 0;
        var sk_mru: usize = 0;
        var sk_pf: usize = 0;
        var sk_small: usize = 0;
        var it = self.weights.map.iterator();
        while (it.next()) |e| {
            if (e.value_ptr.pinned and !take_pins) {
                sk_pin += 1;
                continue;
            }
            if (e.value_ptr.awaiting_use) {
                sk_await += 1;
                continue;
            } // prefetched, not yet consumed
            if (e.value_ptr.last_use == mru_use or self.opHolds(e.value_ptr)) {
                sk_mru += 1;
                continue;
            } // protect the MRU and what an op holds
            if (e.value_ptr.pf_gen > completed) {
                sk_pf += 1;
                continue;
            }
            if (!allow_small and e.value_ptr.db.size <= evict_min_size) {
                sk_small += 1;
                continue;
            } // norms/scales: not worth a sync stall
            if (e.value_ptr.last_use < lru_use) {
                lru_use = e.value_ptr.last_use;
                lru_key = e.key_ptr.*;
            }
        }
        if (lru_use == std.math.maxInt(u64)) {
            // Record why nothing was evictable; `allocFailed` prints it iff the
            // whole reclaim ladder (incl. the pool drain) then fails. Not logged here:
            // a failed eviction is normal under streaming (the pool holds the
            // reclaimable bytes) and the caller usually recovers.
            self.evict_skip = .{ .pin = @intCast(sk_pin), .awaiting = @intCast(sk_await), .mru = @intCast(sk_mru), .pf = @intCast(sk_pf), .small = @intCast(sk_small) };
            return false; // only the MRU remains
        }
        self.evictions += 1;
        const e = self.weights.map.fetchRemove(lru_key).?;
        if (e.value.pinned) {
            weight_pin.demote(self, e.value.db.size);
            self.streamed_bytes += e.value.db.size;
        }
        var ent = e.value;
        self.retireUpload(&ent); // the deferred-free event below then follows the DMA
        const db = ent.db;
        if (self.async_uploads) {
            if (self.ctx.eventCreate()) |rev| {
                _ = self.ctx.api.cuEventRecord(rev, self.ctx.stream); // after this weight's last GEMM
                if (self.free_pending.append(self.gpa, .{ .db = db, .ev = rev })) |_| {
                    self.pending_free_bytes += db.size;
                    return true; // deferred free; reclaimed lazily
                } else |_| self.ctx.eventDestroy(rev);
            } else |_| {}
        }
        // sync path (async off, or event/append failed): a launch may still
        // reference the buffer, so synchronize before freeing.
        _ = self.ctx.api.cuStreamSynchronize(self.ctx.stream);
        self.streamed_bytes -|= db.size;
        var d = db;
        self.tensorDestroy(&d);
        return true;
    }

    /// LAST-resort reclaim (below evictOneWeight + the pool drain in tensorCreate's
    /// OOM ladder): free the prefetched-but-unconsumed weight FARTHEST from use.
    /// Normally these `awaiting_use` buffers are protected, we prefetched them and
    /// will consume them soon, but when another process grows its VRAM AFTER we
    /// sized the prefetch (our free-memory estimate is now stale), reclaiming them
    /// is the only way to avoid a hard OOM. Prefetch is FIFO (the DiT walks blocks
    /// in order), so the HIGHEST gen is consumed last: evicting it is least
    /// disruptive, it just re-streams synchronously much later, once nearer
    /// weights have freed room. Returns false if no safe candidate exists.
    ///
    /// Only prefetches the thread has issued are taken, since dropping one still in
    /// the ring waits for every request ahead of it. Frees synchronously (a stall
    /// is fine on the about-to-OOM path).
    fn evictNewestPrefetch(self: *Backend) bool {
        const completed = self.pf_completed.load(.acquire);
        var best_key: usize = undefined;
        var best_gen: u64 = 0;
        var found = false;
        var it = self.weights.map.iterator();
        while (it.next()) |e| {
            if (e.value_ptr.pinned) continue;
            if (!e.value_ptr.awaiting_use) continue; // only prefetched-not-consumed
            if (e.value_ptr.pf_gen > completed) continue; // DMA in flight / ring-owned, NEVER free
            if (e.value_ptr.db.size <= evict_min_size) continue; // not worth the sync stall
            if (!found or e.value_ptr.pf_gen > best_gen) { // farthest from use = highest gen
                best_gen = e.value_ptr.pf_gen;
                best_key = e.key_ptr.*;
                found = true;
            }
        }
        if (!found) return false;
        self.evictions += 1; // invalidate any captured graph (matches evictOneWeight)
        std.log.info("[vram] out of room: dropped the farthest-out prefetch gen={d} ({d}MB), it re-streams when reached", .{ best_gen, self.weights.map.get(best_key).?.db.size >> 20 });
        _ = self.weights.remove(self, best_key);
        return true;
    }

    /// Evict cached weights LRU-first, INCLUDING pinned ones (under VAE-decode
    /// memory pressure the resident DiT pin must yield), until at least `want`
    /// bytes are freed or nothing more is evictable, and return the bytes freed.
    /// Unlike `evictOneWeight` (streaming backstop: defers frees, protects the
    /// pin) this is the "make just enough room, keep the rest resident" path:
    /// it frees SYNCHRONOUSLY (the caller is on a decode OOM path and needs the
    /// VRAM available for an immediate retry) and stops the moment `want` is met,
    /// so the untouched weights stay cached instead of a full `evictWeights`
    /// nuke. Dropped weights re-stream from their mmap on next use. Protects the
    /// MRU (the caller will reuse it immediately on retry) and any weight a
    /// prefetch is mid-DMA into.
    pub fn evictToFree(self: *Backend, want: u64) u64 {
        if (want == 0) return 0;
        // The buffers may still back queued reads / in-flight prefetch DMAs.
        _ = self.ctx.api.cuStreamSynchronize(self.ctx.stream);
        _ = self.ctx.api.cuStreamSynchronize(self.ctx.xfer_stream);
        self.drainPending(); // realize any already-deferred frees first
        std.log.info("[evict] evictToFree want={d}MB: cache={d} entries pinned={d}MB streamed={d}MB free={d}MB", .{
            want >> 20, self.weights.map.count(), self.pinned_bytes >> 20, self.streamed_bytes >> 20, self.ctx.freeMiB(),
        });
        var freed: u64 = 0;
        var n: usize = 0;
        var skipped_protected: usize = 0;
        while (freed < want) {
            var mru_use: u64 = 0;
            var it0 = self.weights.map.valueIterator();
            while (it0.next()) |e| {
                if (e.last_use > mru_use) mru_use = e.last_use;
            }
            const completed = self.pf_completed.load(.acquire);
            var lru_key: usize = undefined;
            var lru_use: u64 = std.math.maxInt(u64);
            skipped_protected = 0;
            var it = self.weights.map.iterator();
            while (it.next()) |e| {
                if (e.value_ptr.awaiting_use) {
                    skipped_protected += 1;
                    continue; // prefetched, not yet consumed
                }
                if (e.value_ptr.last_use == mru_use or self.opHolds(e.value_ptr)) {
                    skipped_protected += 1;
                    continue; // protect the MRU and what an op holds
                }
                if (e.value_ptr.pf_gen > completed) {
                    skipped_protected += 1;
                    continue; // in-flight prefetch
                }
                if (e.value_ptr.last_use < lru_use) {
                    lru_use = e.value_ptr.last_use;
                    lru_key = e.key_ptr.*;
                }
            }
            if (lru_use == std.math.maxInt(u64)) break; // only protected entries left
            self.evictions += 1;
            freed += self.weights.map.get(lru_key).?.db.size;
            n += 1;
            _ = self.weights.remove(self, lru_key);
        }
        std.log.info("[evict] evictToFree freed={d}MB in {d} weights ({d} protected, cache now {d}, free={d}MB)", .{
            freed >> 20, n, skipped_protected, self.weights.map.count(), self.ctx.freeMiB(),
        });
        return freed;
    }

    /// Get a device buffer for a weight upload. Exact-size reuse from the
    /// recycling pool first, streamed diffusion decode cycles the same
    /// handful of sizes every step, and cuMemAlloc/cuMemFree under an active
    /// DMA queue cost more than the transfers they serve.
    fn weightBufAcquire(self: *Backend, size: u64, pinned: bool) Error!DeviceBuffer {
        self.max_weight_bytes = @max(self.max_weight_bytes, size);
        if (self.poolPop(size)) |db| {
            if (pinned) self.streamed_bytes -|= size; // leaves streamed circulation
            return db;
        }
        const ts = if (self.weight_tag) |t| self.tagScope(t) else null;
        defer if (ts) |s| s.end();
        const db = try self.allocBuffer(size);
        if (!pinned) self.streamed_bytes += size;
        return db;
    }

    fn poolPop(self: *Backend, size: u64) ?DeviceBuffer {
        const list = self.weight_pool.getPtr(size) orelse return null;
        if (list.items.len == 0) return null;
        list.items.len -= 1;
        return list.items.ptr[list.items.len];
    }

    /// Return a buffer to the recycling pool (real-freed only if bookkeeping
    /// allocation fails, or when the budget has no room to hold it).
    fn poolPut(self: *Backend, db: DeviceBuffer) void {
        // Pooled bytes are still ours: they count in `device_used` and the card
        // cannot hand them to anyone else. Recycling them is worth it only while
        // there is room under the budget to hold them, so above it the pool
        // dissolves rather than parking the model's whole working set off-books.
        if (self.min_weights or self.budgetOvershoot(0) != 0) return self.poolPutFailed(db);
        const g = self.weight_pool.getOrPut(self.gpa, db.size) catch return self.poolPutFailed(db);
        if (!g.found_existing) g.value_ptr.* = .empty;
        g.value_ptr.append(self.gpa, db) catch return self.poolPutFailed(db);
    }

    fn poolPutFailed(self: *Backend, db: DeviceBuffer) void {
        self.streamed_bytes -|= db.size;
        var d = db;
        self.tensorDestroy(&d);
    }

    /// Free every pooled buffer for real (evictWeights / deinit).
    fn drainPool(self: *Backend) void {
        var it = self.weight_pool.valueIterator();
        while (it.next()) |list| {
            for (list.items) |db| {
                var d = db;
                self.tensorDestroy(&d);
            }
            list.deinit(self.gpa);
        }
        self.weight_pool.clearRetainingCapacity();
    }

    /// Free recycled pool buffers for real to reclaim VRAM (tensorCreate OOM
    /// backstop). The pool holds streamed-weight buffers by size to dodge
    /// cuMemAlloc/Free churn in steady-state decode, but those bytes stay in
    /// `streamed_bytes`/device_used and are invisible to evictOneWeight, so a
    /// large NON-weight allocation (activation scratch) can OOM with gigabytes
    /// sitting idle in the pool. Under that OOM the churn-avoidance trade must
    /// yield: free the pool, adjusting streamed_bytes. Returns bytes freed.
    fn drainPoolForOom(self: *Backend) u64 {
        var freed: u64 = 0;
        var it = self.weight_pool.valueIterator();
        while (it.next()) |list| {
            for (list.items) |db| {
                var d = db;
                self.streamed_bytes -|= d.size;
                freed += d.size;
                self.tensorDestroy(&d);
            }
            list.clearRetainingCapacity();
        }
        return freed;
    }

    /// Make room for a `need`-byte weight upload: reclaim ready deferred-frees, then
    /// evict LRU weights while the budget lacks headroom. On the DiT's fixed block
    /// walk this becomes sequential weight streaming; createBuffer's OOM retry is
    /// the reactive backstop if this can't free enough.
    fn reserveForWeights(self: *Backend, need: u64) void {
        self.reclaimPending();
        // `--vram-budget min`: hold nothing but the set this forward is using.
        // The policy below already refuses to evict the MRU, an unconsumed
        // prefetch and an in-flight one, so "shed everything evictable" leaves
        // exactly the in-flight weights and nothing else, at any resolution and
        // without a byte figure to get wrong.
        if (self.min_weights) {
            while (self.evictOneWeight(false, false) or self.evictOneWeight(true, false)) {}
            return;
        }
        // pending_free_bytes: deferred frees WILL come back without another
        // eviction; counting them stops the loop from over-evicting while
        // their events are still in flight.
        while (self.budgetHeadroom() + self.pending_free_bytes < need + self.budgetOvershoot(0)) {
            if (!self.evictOneWeight(false, false) and !self.evictOneWeight(true, false)) return;
        }
    }

    /// Bytes our own footprint would be past an explicit `--vram-budget` once an
    /// `incoming`-byte allocation lands (pass 0 to ask about what we hold now).
    /// Always 0 when no budget is set: that is the driver-managed default, where
    /// `budgetHeadroom`'s live reading is the whole story.
    ///
    /// `budgetHeadroom` saturates at 0, so "exactly at the budget" and "13 GB
    /// past it" read the same. The reserve loop then compares that 0 against
    /// one upload's `need` and the deferred-free credit covers it, so the first
    /// eviction's own pending bytes authorize the next upload, and the next,
    /// without bound: the cache grew to the whole model under a 256 MB budget.
    /// Adding the overshoot back makes the loop free what the budget is short
    /// by, not merely what one upload asks for.
    fn budgetOvershoot(self: *Backend, incoming: u64) u64 {
        if (self.budget_override == 0) return 0;
        return (self.ctx.device_used + incoming) -| self.budget_override;
    }

    /// One rung of the reclaim ladder, cheapest first; true when it freed
    /// something and the caller should retry. Shared by the physical-OOM retry
    /// and the budget ceiling so both degrade the same way: to weight streaming,
    /// then to sacrificing the recycle pool, rather than to a failure.
    ///
    /// Ordered so it converges under a budget: an async eviction only DEFERS its
    /// free, leaving `device_used` untouched, and the bytes come back through
    /// the two pending rungs above it on the next pass.
    ///
    /// Past the streamable cache, the two diverge. Another context freeing memory
    /// cannot raise our budget, so a budget refusal demotes pinned weights instead,
    /// and before dropping prefetches: a demotion lowers the pin cap once, where a
    /// dropped prefetch is refilled and dropped again on every step. A physical OOM
    /// tries the other context first and demotes only when that came up empty.
    fn reclaimRung(self: *Backend, size: u64, budget_bound: bool) bool {
        self.reclaimPending();
        if (self.blockOldestPending()) return true;
        if (self.evictOneWeight(true, false)) return true;
        if (self.drainPoolForOom() > 0) return true; // sacrifice the recycle pool
        if (budget_bound and self.evictOneWeight(true, true)) return true;
        if (self.evictNewestPrefetch()) return true; // drop the farthest-out prefetch
        if (!budget_bound and self.foreignReclaim(size)) return true;
        return self.evictOneWeight(true, true);
    }

    pub fn tensorDestroy(self: *Backend, db: *DeviceBuffer) void {
        if (db.buf != .null_handle) {
            var b = ctxmod.Buffer{ .ptr = db.ptr(), .bytes = @intCast(db.size), .tag = db.tag };
            self.ctx.free(&b);
        }
        db.* = .{};
    }

    /// A device buffer that grows in place (KV caches under dynamic context):
    /// `buf.buf` is the base of a `va_size`-byte VMM virtual-address
    /// reservation with `buf.size` bytes of physical memory committed. Growth
    /// commits more physical chunks, the pointer never moves, so recorded
    /// offsets and captured graphs stay valid. When the driver lacks the VMM
    /// entry points, or initial == max, `va_size` is 0 and `buf` is a plain
    /// full-size allocation (committed up front; growth is then free).
    pub const GrowableTensor = struct {
        buf: DeviceBuffer = .{},
        va_size: u64 = 0,
        handles: std.ArrayList(cu.CUmemGenericAllocationHandle) = .empty,
    };

    /// Every growable buffer in the engine is a K/V cache (or recurrent state),
    /// so the tag is set here rather than asked of each stepper: five callers
    /// bracketing their own allocations is five places for one to be missed, and
    /// a missed one shows up as unattributed VRAM, which is the exact thing this
    /// accounting exists to rule out.
    pub fn growableCreate(self: *Backend, initial: u64, max: u64) Error!GrowableTensor {
        std.debug.assert(initial <= max and max > 0);
        const ts = self.lmTagScope(.lm_kv);
        defer if (ts) |s| s.end();
        if (initial == max or !self.ctx.vmmAvailable()) {
            return .{ .buf = try self.tensorCreate(max) };
        }
        const gran: u64 = self.ctx.vmm_granularity;
        const va = (max + gran - 1) / gran * gran;
        const base = self.ctx.vmmReserve(@intCast(va)) catch return error.CudaError;
        var gt: GrowableTensor = .{ .buf = dbFromPtr(base, 0), .va_size = va };
        // Carried on the buffer, not re-read at grow/free time: a K/V cache grows
        // during a forward, long after whatever phase created it.
        gt.buf.tag = self.ctx.mem_tag;
        errdefer self.growableDestroy(&gt);
        try self.growableEnsure(&gt, initial);
        return gt;
    }

    /// Grow the committed size to at least `min_bytes` (granularity-rounded).
    /// Under VRAM pressure this evicts LRU weights into the streaming path
    /// (the tensorCreate backstop) before giving up. In place: no copies, no
    /// synchronization, existing contents untouched.
    pub fn growableEnsure(self: *Backend, gt: *GrowableTensor, min_bytes: u64) Error!void {
        if (gt.buf.size >= min_bytes) return;
        if (gt.va_size == 0 or min_bytes > gt.va_size) return error.DeviceOutOfMemory;
        const gran: u64 = self.ctx.vmm_granularity;
        const target = @min(gt.va_size, (min_bytes + gran - 1) / gran * gran);
        const delta = target - gt.buf.size; // committed size stays gran-aligned
        try gt.handles.ensureUnusedCapacity(self.gpa, 1);
        while (true) {
            const h = self.ctx.vmmCommit(gt.buf.ptr(), @intCast(gt.buf.size), @intCast(delta), gt.buf.tag) catch |err| {
                if (err != error.DeviceOutOfMemory) return error.CudaError;
                self.reclaimPending();
                if (self.blockOldestPending()) continue;
                if (self.evictOneWeight(true, false)) continue;
                if (self.foreignReclaim(delta)) continue; // another context on this card
                return error.DeviceOutOfMemory;
            };
            gt.handles.appendAssumeCapacity(h);
            gt.buf.size = target;
            weight_pin.noteWorkingSet(self);
            return;
        }
    }

    pub fn growableDestroy(self: *Backend, gt: *GrowableTensor) void {
        if (gt.va_size != 0) {
            // In-flight kernels may still read the range; unmap is immediate.
            _ = self.ctx.api.cuStreamSynchronize(self.ctx.stream);
            self.ctx.vmmFree(gt.buf.ptr(), @intCast(gt.va_size), @intCast(gt.buf.size), gt.handles.items, gt.buf.tag);
            gt.handles.deinit(self.gpa);
        } else if (gt.buf.buf != .null_handle) {
            self.tensorDestroy(&gt.buf);
        }
        gt.* = .{};
    }

    pub fn ensureDeviceBuffer(self: *Backend, db: *DeviceBuffer, size: u64) Error!void {
        if (db.size >= size and db.buf != .null_handle) return;
        // Queued-but-unexecuted kernels may still read the old buffer;
        // cuMemFree does not wait for them (use-after-free, intermittent
        // garbage under load, the CUDA twin of the Vulkan rule
        // "ensureDeviceBuffer flushes the batch before reallocating").
        // Growth is rare (scratch reaches its high-water mark quickly), so
        // the sync is cheap.
        if (db.buf != .null_handle) _ = self.ctx.api.cuStreamSynchronize(self.ctx.stream);
        const dt = db.dt;
        defer db.dt = dt;
        self.tensorDestroy(db);
        // The two dequant staging buffers are attributed here, by identity,
        // rather than at their half-dozen call sites: they are grown from
        // whichever quantized GEMM happens to be widest, and a bracket missed at
        // one of those sites would silently charge the biggest one to `lm_act`.
        const staging = db == &self.fp8_w16 or db == &self.fp8_a16;
        const ts = if (staging) self.lmTagScope(.lm_dequant) else null;
        defer if (ts) |s| s.end();
        db.* = try self.tensorCreate(size);
    }

    pub fn tensorUpload(self: *Backend, db: DeviceBuffer, bytes: []const u8) Error!void {
        const b = ctxmod.Buffer{ .ptr = db.ptr(), .bytes = @intCast(db.size) };
        self.ctx.upload(b, bytes) catch return error.CudaError;
    }

    pub fn tensorDownload(self: *Backend, db: DeviceBuffer, out: []u8) Error!void {
        const b = ctxmod.Buffer{ .ptr = db.ptr(), .bytes = @intCast(db.size) };
        self.ctx.download(b, out) catch return error.CudaError;
    }

    /// Whether the first `n` elements of `db` are all finite, at its `dt`: one pass and a
    /// 4-byte download (`Context.allFinite` says why a forward asks).
    pub fn allFinite(self: *Backend, db: DeviceBuffer, n: usize) Error!bool {
        try self.ensureDeviceBuffer(&self.finite_flag, 4);
        const zero: u32 = 0;
        try self.tensorUpload(self.finite_flag, std.mem.asBytes(&zero));
        try self.dualElemsAt("flag_nonfinite", db.dt, db, null, null, self.finite_flag, .{ @intCast(n), 0, 0, 0, 0, 0, 0 }, .{ 0, 0 }, n);
        var flag: u32 = 0;
        try self.tensorDownload(self.finite_flag, std.mem.asBytes(&flag));
        return flag == 0;
    }

    /// The first `host.len` elements of `db`, widened to f32 from its `dt`.
    pub fn downloadF32(self: *Backend, db: DeviceBuffer, host: []f32) Error!void {
        const gpa = self.gpa;
        if (db.dt == .f32) return self.tensorDownload(db, std.mem.sliceAsBytes(host));
        const raw = gpa.alloc(u16, host.len) catch return error.OutOfMemory;
        defer gpa.free(raw);
        try self.tensorDownload(db, std.mem.sliceAsBytes(raw));
        for (host, raw) |*h, r| h.* = switch (db.dt) {
            .f16 => @as(f16, @bitCast(r)),
            .bf16 => @bitCast(@as(u32, r) << 16),
            .f32 => unreachable,
        };
    }

    pub fn tensorCopy(self: *Backend, dst: DeviceBuffer, dst_off: u64, src: DeviceBuffer, src_off: u64, size: u64) Error!void {
        self.ctx.check(self.ctx.api.cuMemcpyDtoD(dst.ptr() + dst_off, src.ptr() + src_off, @intCast(size)), "cuMemcpyDtoD") catch return error.CudaError;
    }

    pub fn tensorZero(self: *Backend, dst: DeviceBuffer, size: usize) Error!void {
        self.ctx.memsetD8Async(.{ .ptr = dst.ptr(), .bytes = @intCast(size) }, 0, size) catch return error.CudaError;
    }

    /// Cached small upload keyed by host pointer; returns the raw device handle.
    pub fn smallBuffer(self: *Backend, bytes: []const u8) Error!Handle {
        return (try self.cachedWeight(bytes)).buf;
    }

    /// Force one weight resident NOW rather than on its first use.
    ///
    /// This exists so weight upload stops being counted as prefill.
    /// `cachedWeight` uploads lazily, so without a warm-up pass the host->device
    /// copy of every weight lands inside the FIRST forward, i.e. inside the `pp`
    /// timer, which both inflates our prefill number and makes it incomparable to
    /// llama.cpp, whose `prompt eval time` excludes upload because it offloads at
    /// model-load time. Measured on Bonsai-27B: a warm 13-token one-shot prefill
    /// took 743 ms, against 14 ms for the same prompt on a later turn of the SAME
    /// process. That difference is almost entirely this copy.
    ///
    /// Best-effort by design: a weight that cannot be made resident (VRAM budget,
    /// a layer the split placed on the host) is simply skipped, and the normal
    /// on-demand path still handles it correctly at first use.
    pub fn warmWeight(self: *Backend, bytes: []const u8) void {
        if (bytes.len == 0) return;
        _ = self.cachedWeight(bytes) catch return;
    }

    /// An in-flight `uploadInto`. `ev` is recorded on the transfer stream once
    /// the last piece's DMA is queued; `gen` is the ring generation that records it.
    pub const StagedUpload = struct { ev: ?cu.CUevent, gen: u64 };

    /// Async upload of `bytes` into the caller-owned `db` through the prefetch
    /// ring, in slot-sized pieces, with no weight-cache entry. The DMA waits for
    /// `after` (a compute-stream event) when given, so a buffer the GPU is still
    /// reading can be refilled without a host sync. Call `uploadIntoWait` before
    /// launching anything that reads `db`. Falls back to a synchronous upload
    /// when there is no prefetch thread.
    pub fn uploadInto(self: *Backend, db: DeviceBuffer, bytes: []const u8, after: ?cu.CUevent) Error!StagedUpload {
        std.debug.assert(bytes.len <= db.size);
        if (!self.async_uploads or self.ctx.staging_size == 0) {
            if (after) |a| _ = self.ctx.api.cuStreamWaitEvent(self.ctx.xfer_stream, a, 0);
            _ = self.ctx.api.cuStreamSynchronize(self.ctx.xfer_stream);
            const cb = ctxmod.Buffer{ .ptr = db.ptr(), .bytes = @intCast(db.size) };
            self.ctx.uploadWeight(cb, bytes) catch return error.CudaError;
            return .{ .ev = null, .gen = 0 };
        }
        const ev = self.ctx.eventCreate() catch return error.CudaError;
        const piece = self.ctx.staging_size;
        var off: usize = 0;
        var gen: u64 = 0;
        while (off < bytes.len) : (off += piece) {
            const n = @min(piece, bytes.len - off);
            var head = self.pf_head.load(.monotonic);
            while (head - self.pf_tail.load(.acquire) >= pf_ring_sz) {
                std.Thread.yield() catch {};
                head = self.pf_head.load(.monotonic);
            }
            self.pf_gen += 1;
            gen = self.pf_gen;
            var dst = db.viewBytes(off);
            dst.size = n;
            self.pf_ring[head % pf_ring_sz] = .{ .bytes = bytes[off..][0..n], .db = dst, .ev = ev, .gen = gen, .after = if (off == 0) after else null };
            self.pf_head.store(head + 1, .release);
            self.pfWakeWorker();
        }
        return .{ .ev = ev, .gen = gen };
    }

    /// Make the compute stream wait for an `uploadInto`, then release its event.
    pub fn uploadIntoWait(self: *Backend, u: StagedUpload) void {
        const ev = u.ev orelse return;
        self.awaitIssued(u.gen);
        self.ctx.computeWaitEvent(ev) catch {};
        self.ctx.eventDestroy(ev);
    }

    /// Record an event at the current tail of the compute stream.
    pub fn recordCompute(self: *Backend) Error!cu.CUevent {
        const ev = self.ctx.eventCreate() catch return error.CudaError;
        self.ctx.check(self.ctx.api.cuEventRecord(ev, self.ctx.stream), "cuEventRecord(compute)") catch return error.CudaError;
        return ev;
    }

    pub fn eventDestroy(self: *Backend, ev: cu.CUevent) void {
        self.ctx.eventDestroy(ev);
    }

    /// The device copy of a weight, uploading and caching it on a miss.
    pub fn residentWeight(self: *Backend, bytes: []const u8) Error!DeviceBuffer {
        return self.cachedWeight(bytes);
    }

    /// Cache equal contiguous slices as one CUDA allocation.
    pub fn warmWeightGroup(self: *Backend, first: []const u8, count: usize) void {
        if (first.len == 0 or count == 0) return;
        const full = first.ptr[0 .. first.len * count];
        const owner = self.cachedWeight(full) catch return;
        const owner_key = @intFromPtr(first.ptr);
        const owner_noise_id = self.weights.map.get(owner_key).?.noise_id;
        for (1..count) |i| {
            const key = owner_key + i * first.len;
            var db = owner.viewBytes(i * first.len);
            db.size = first.len;
            self.weight_aliases.put(self.gpa, key, full[i * first.len ..][0..first.len], .{
                .db = db,
                .owner_key = owner_key,
                .owner_noise_id = owner_noise_id,
                .noise_id = self.nextNoiseId(),
            }) catch return;
        }
    }

    /// Free the attention scratch (the ~seq² scores plane dominates). The VAE calls
    /// this after its mid-block attention so the plane doesn't stay resident through
    /// the 8x upsampling. Syncs first (recorded ops may read it).
    pub fn freeAttnScratch(self: *Backend) void {
        _ = self.ctx.api.cuStreamSynchronize(self.ctx.stream);
        inline for (.{
            "attn_qh",   "attn_kh",   "attn_vth",  "attn_s",    "attn_p",  "attn_md",   "attn_oh",
            "xattn_qp",  "xattn_kp",  "xattn_vp",  "xattn_op",  "fa_q16",  "fa_k16",    "fa_v16",
            "cudnn_q16", "cudnn_k16", "cudnn_v16", "cudnn_o16", "sage_q8", "sage_k8",   "sage_v8",
            "sage_qs",   "sage_ks",   "sage_vs",   "sage_vmax", "sage_anchor",
        }) |f| self.tensorDestroy(&@field(self, f));
    }

    /// Every `DeviceBuffer` field: scratch grown by `ensureDeviceBuffer` or a table made
    /// on first use, each recreated when null, so any may be freed between calls. A
    /// buffer that must survive that cannot be a plain `DeviceBuffer` field here.
    const scratch_fields = blk: {
        const info = @typeInfo(Backend).@"struct";
        var names: []const []const u8 = &.{};
        for (info.field_names, info.field_types) |name, T| {
            if (T == DeviceBuffer) names = names ++ &[_][]const u8{name};
        }
        break :blk names;
    };
    /// The scratch fields' sizes, the device bytes of `zeroBias`'s table, then how many
    /// `constBuffer` tables there were.
    pub const ScratchMark = [scratch_fields.len + 2]u64;

    /// The scratch sizes now, for `releaseScratchGrown`.
    pub fn scratchMark(self: *const Backend) ScratchMark {
        var m: ScratchMark = undefined;
        inline for (scratch_fields, 0..) |f, i| m[i] = @field(self, f).size;
        m[scratch_fields.len] = self.zeroBiasDeviceBytes();
        m[scratch_fields.len + 1] = self.consts.items.len;
        return m;
    }

    /// The bytes every scratch buffer and constant table holds, the part of
    /// `deviceUsed` that `releaseScratchGrown` may free.
    pub fn scratchBytes(self: *const Backend) u64 {
        var n: u64 = self.zeroBiasDeviceBytes();
        inline for (scratch_fields) |f| n += @field(self, f).size;
        for (self.consts.items) |c| n += c.db.size;
        return n;
    }

    /// The device copy of `bytes`, a table in the binary's static data (comptime or a
    /// global), which no model owns and the weight caches refuse. Uploaded on first use
    /// and counted with the scratch, so `releaseScratchGrown` frees one a forward made.
    pub fn constBuffer(self: *Backend, bytes: []const u8) Error!DeviceBuffer {
        const key = @intFromPtr(bytes.ptr);
        for (self.consts.items) |c| if (c.key == key and c.db.size >= bytes.len) return c.db;
        if (std.debug.runtime_safety and static_data.supported) std.debug.assert(static_data.contains(bytes));
        self.consts.ensureUnusedCapacity(self.gpa, 1) catch return error.OutOfMemory;
        var db = try self.tensorCreate(bytes.len);
        errdefer self.tensorDestroy(&db);
        try self.tensorUpload(db, bytes);
        self.consts.appendAssumeCapacity(.{ .key = key, .db = db });
        return db;
    }

    /// The device copies of `zeroBias`'s table, which the weight cache holds under the
    /// table's host address: backend state made on first use, like a scratch field.
    fn zeroBiasDeviceBytes(self: *const Backend) u64 {
        const lo = @intFromPtr(self.zero_bias_host.ptr);
        const hi = lo + self.zero_bias_host.len * @sizeOf(f32);
        var n: u64 = 0;
        if (hi == lo) return 0;
        var it = self.weights.map.iterator();
        while (it.next()) |e| {
            const a = e.key_ptr.* & key_addr_mask;
            if (a >= lo and a < hi) n += e.value_ptr.db.size;
        }
        var bit = self.bias16.map.iterator();
        while (bit.next()) |e| {
            const a = e.key_ptr.* & key_addr_mask;
            if (a >= lo and a < hi) n += e.value_ptr.db.size;
        }
        return n;
    }

    /// Free every scratch buffer that grew since `mark`: what a one-off forward (a
    /// vision tower) sized must not stay resident under the model that runs next, which
    /// regrows what it needs. A buffer that did not grow keeps its address, so a
    /// captured graph reading it stays valid. Not inside a capture.
    pub fn releaseScratchGrown(self: *Backend, mark: ScratchMark) void {
        std.debug.assert(!self.capturing);
        var synced = false;
        inline for (scratch_fields, 0..) |f, i| {
            const db = &@field(self, f);
            if (db.size > mark[i]) {
                if (!synced) {
                    _ = self.ctx.api.cuStreamSynchronize(self.ctx.stream);
                    synced = true;
                }
                const dt = db.dt;
                self.tensorDestroy(db);
                db.dt = dt;
            }
        }
        if (self.zeroBiasDeviceBytes() > mark[scratch_fields.len]) self.evictWeightRange(std.mem.sliceAsBytes(self.zero_bias_host));
        const keep: usize = @intCast(mark[scratch_fields.len + 1]);
        if (self.consts.items.len > keep) {
            if (!synced) _ = self.ctx.api.cuStreamSynchronize(self.ctx.stream);
            for (self.consts.items[keep..]) |*c| self.tensorDestroy(&c.db);
            self.consts.shrinkRetainingCapacity(keep);
        }
    }

    /// Open a weight scope: weights cached from now on are tagged and
    /// released together by weightScopeEnd. Pre-existing entries (cache
    /// hits during the scope) are untouched, the GPU ViT wraps its encode
    /// in a scope so a mid-session image drops exactly the ViT's weights,
    /// not the resident LLM weights whose device pointers a captured
    /// decode graph has baked in.
    pub fn weightScopeBegin(self: *Backend) void {
        self.weight_scope = true;
    }

    /// Free every weight cached since weightScopeBegin and drop its cache
    /// entry (the scope's host-pointer keys may die with the caller's
    /// arena). Syncs first: recorded ops may still read the buffers. Not
    /// an eviction, the `evictions` counter (the decode-graph guard)
    /// stays untouched.
    pub fn weightScopeEnd(self: *Backend) void {
        self.weight_scope = false;
        _ = self.ctx.api.cuStreamSynchronize(self.ctx.stream);
        _ = self.ctx.api.cuStreamSynchronize(self.ctx.xfer_stream);
        // Everything else keyed at a scoped weight's address (its 16-bit bias, its
        // block-quant scales) goes with it. Re-scanned per address, so no allocation
        // can leave a scoped entry behind.
        while (true) {
            var it = self.weights.map.iterator();
            const a = while (it.next()) |e| {
                if (e.value_ptr.scoped) break keyAddr(e.key_ptr.*);
            } else return;
            inline for (host_keyed_fields) |f| @field(self, f).evictRange(self, a, a + 1);
        }
    }

    /// Free all UNPINNED cached weights (keep the pinned prefix), returning bytes
    /// freed. The diffusion pipeline calls this right after encode to drop the
    /// transient text encoder before sampling: at that point the DiT hasn't been
    /// touched this image, so the only unpinned entries are the encoder's, and a
    /// DiT pinned by a PREVIOUS queued image (the GUI keeps it resident across the
    /// queue) is pinned, so it survives. Reliable regardless of buffer-pool tag
    /// reuse (keys on the `pinned` flag, set at cache time). Any stray leftover
    /// streamed weight also goes, which is harmless (it re-streams on next use).
    pub fn evictUnpinned(self: *Backend) u64 {
        _ = self.ctx.api.cuStreamSynchronize(self.ctx.stream);
        _ = self.ctx.api.cuStreamSynchronize(self.ctx.xfer_stream); // in-flight prefetch DMAs
        self.drainPending();
        var doomed: std.ArrayList(usize) = .empty;
        defer doomed.deinit(self.gpa);
        var it = self.weights.map.iterator();
        while (it.next()) |e| {
            if (!e.value_ptr.pinned) doomed.append(self.gpa, e.key_ptr.*) catch return 0;
        }
        var freed: u64 = 0;
        for (doomed.items) |key| {
            freed += self.weights.map.get(key).?.db.size;
            _ = self.weights.remove(self, key);
        }
        return freed;
    }

    /// Keep the newest unpinned weights within `limit` bytes.
    pub fn trimUnpinned(self: *Backend, limit: u64) u64 {
        if (self.streamed_bytes <= limit) return 0;
        _ = self.ctx.api.cuStreamSynchronize(self.ctx.stream);
        _ = self.ctx.api.cuStreamSynchronize(self.ctx.xfer_stream);
        self.drainPending();
        const Candidate = struct { key: usize, last_use: u64 };
        var candidates: std.ArrayList(Candidate) = .empty;
        defer candidates.deinit(self.gpa);
        var it = self.weights.map.iterator();
        while (it.next()) |e| {
            if (!e.value_ptr.pinned and !self.opHolds(e.value_ptr))
                candidates.append(self.gpa, .{ .key = e.key_ptr.*, .last_use = e.value_ptr.last_use }) catch return 0;
        }
        std.mem.sort(Candidate, candidates.items, {}, struct {
            fn less(_: void, a: Candidate, b: Candidate) bool {
                return a.last_use < b.last_use;
            }
        }.less);
        var freed: u64 = 0;
        for (candidates.items) |candidate| {
            if (self.streamed_bytes <= limit) break;
            freed += self.weights.map.get(candidate.key).?.db.size;
            _ = self.weights.remove(self, candidate.key);
        }
        return freed;
    }

    pub fn evictWeights(self: *Backend) void {
        _ = self.ctx.api.cuStreamSynchronize(self.ctx.stream);
        _ = self.ctx.api.cuStreamSynchronize(self.ctx.xfer_stream); // in-flight prefetch DMAs
        self.drainPending();
        inline for (host_keyed_fields) |f| @field(self, f).evictAll(self);
        self.drainPool();
        self.pinned_bytes = 0;
        self.streamed_bytes = 0;
    }


    fn nextNoiseId(self: *Backend) u32 {
        self.noise_id_next +%= 1;
        return self.noise_id_next;
    }

    /// Weight-noise key for a launch against `bytes`. One extra hashmap lookup
    /// per GEMM (nanoseconds against a millisecond kernel) buys every op the same
    /// signature it had before: the identity rides in a parameter slot the ABI
    /// already carried unused. Returns 0 when noise is off, and for an uncached
    /// weight, where the caller is about to upload it anyway.
    fn noiseKey(self: *Backend, bytes: []const u8) u32 {
        if (!self.weight_noise.on()) return 0;
        const key = @intFromPtr(bytes.ptr);
        if (self.weight_aliases.map.get(key)) |alias| {
            if (self.weights.map.get(alias.owner_key)) |owner|
                if (owner.noise_id == alias.owner_noise_id) return self.weight_noise.key(alias.noise_id);
        }
        const e = self.weights.map.getPtr(key) orelse return 0;
        return self.weight_noise.key(e.noise_id);
    }

    /// A group member's view, while the group's upload it was taken from is cached.
    fn aliasWeight(self: *Backend, key: usize, bytes: []const u8) ?DeviceBuffer {
        const alias = self.weight_aliases.get(key, bytes, "cuda weight group") orelse return null;
        if (self.weights.map.getPtr(alias.owner_key)) |owner| {
            if (owner.noise_id == alias.owner_noise_id) {
                self.touch(owner);
                return alias.db;
            }
        }
        _ = self.weight_aliases.remove(self, key);
        return null;
    }

    /// Upload+cache a weight blob (int8 weights / scales), keyed by host pointer.
    /// Under memory pressure the LRU weight is evicted to make room; this weight
    /// re-uploads here on its next use (the host bytes are the mmap'd checkpoint).
    /// When async_uploads is on, the (re)upload runs on the transfer stream and
    /// the compute stream waits on a per-weight event before the dependent GEMM,
    /// so a re-upload overlaps the previous op's compute.
    fn cachedWeight(self: *Backend, bytes: []const u8) Error!DeviceBuffer {
        return self.cachedWeightAt(@intFromPtr(bytes.ptr), bytes);
    }

    fn cachedWeightAt(self: *Backend, key: usize, bytes: []const u8) Error!DeviceBuffer {
        self.use_counter += 1;
        if (self.aliasWeight(key, bytes)) |db| return db;
        // A cached entry too small for `bytes` means the SAME host pointer was
        // cached earlier as a shorter slice (e.g. a shared zero-bias buffer
        // sliced to different GEMM widths). Returning it would read the tail out
        // of bounds, drop it and re-upload at the larger size. Sync first: the
        // stale buffer may still back queued reads.
        if (self.weights.get(key, bytes, "cuda weight cache")) |e| if (e.db.size < bytes.len) {
            _ = self.weights.remove(self, key);
        };
        if (self.weights.map.getPtr(key)) |e| {
            self.touch(e);
            e.awaiting_use = false; // consumed: the prefetch paid off, evictable again
            const gen = e.pf_gen;
            const ev = e.upload_ev;
            const db = e.db;
            self.awaitIssued(gen); // block-ahead: usually already issued
            if (ev) |x| self.ctx.computeWaitEvent(x) catch {};
            return db;
        }
        // Miss (not prefetched, e.g. the f32 first/last layers): plain synchronous
        // upload. The staging ring is used ONLY by the prefetch thread, so the main
        // thread never touches it here (no race).
        self.reserveForWeights(bytes.len);
        if (self.shareKey(key, bytes)) |sk| if (try self.sharedWeight(key, bytes, sk)) |db| return db;
        self.weight_upload_bytes += bytes.len;
        const pin = self.pinNew(bytes.len);
        // Refund the pin claim if the alloc/upload below fails: an OOM-retry
        // loop (forward -> offload -> retry) otherwise re-claims the same weight
        // every attempt and pinned_bytes runs away into phantom terabytes.
        errdefer if (pin) {
            self.pinned_bytes -|= bytes.len;
        };
        const db = try self.weightBufAcquire(bytes.len, pin);
        errdefer {
            if (!pin) self.streamed_bytes -|= db.size;
            var d = db;
            self.tensorDestroy(&d);
        }
        // Reserved before the copy: a pageable HtoD can return with its DMA still in
        // flight, and freeing the buffer under it is not safe.
        try self.weights.ensureUnusedCapacity(self.gpa, 1);
        // Weight-aware upload: reads through a registered `WeightReader` when one
        // owns these bytes (see Context.uploadWeight), else a plain HtoD.
        {
            const cb = ctxmod.Buffer{ .ptr = db.ptr(), .bytes = @intCast(db.size) };
            self.ctx.uploadWeight(cb, bytes) catch return error.CudaError;
        }
        self.weights.putAssumeCapacity(key, bytes, .{ .db = db, .last_use = self.use_counter, .fetch_seq = self.ctx.launch_seq, .pinned = pin, .scoped = self.weight_scope, .noise_id = self.nextNoiseId() });
        return db;
    }

    /// The key another backend in this process would upload `bytes` under, when
    /// they are a raw weight from a checkpoint file at least one VMM granule long.
    fn shareKey(self: *const Backend, key: usize, bytes: []const u8) ?shared_weights.Key {
        if (!share_weights or key != @intFromPtr(bytes.ptr)) return null;
        const g = self.ctx.vmm_granularity;
        if (g == 0 or bytes.len < g) return null;
        const at = file_origin.locate(bytes) orelse return null;
        return .{ .file = at.file, .offset = at.offset, .len = bytes.len, .dev = self.ctx.dev };
    }

    /// `cachedWeightAt`'s miss for a shareable weight: adopt the copy another
    /// backend uploaded, else upload one and publish it if it pins. Charged and
    /// pinned exactly like a private weight. Null for a streamed weight nobody
    /// holds, which takes the recycle pool instead.
    fn sharedWeight(self: *Backend, key: usize, bytes: []const u8, sk: shared_weights.Key) Error!?DeviceBuffer {
        try self.weights.ensureUnusedCapacity(self.gpa, 1);
        const adopted = shared_weights.table.adopt(sk);
        errdefer if (adopted) |p| switch (shared_weights.table.drop(p)) {
            .last => |a| shared_weights.destroy(self.ctx, a),
            else => {},
        };
        const pin = self.pinNew(bytes.len);
        if (adopted == null and !pin) return null;
        errdefer if (pin) {
            self.pinned_bytes -|= bytes.len;
        };
        const ts = if (self.weight_tag) |t| self.tagScope(t) else null;
        defer if (ts) |s| s.end();
        const ptr = adopted orelse try self.publishWeight(bytes, sk);
        // Charged here even when published, so every holder charges the same way.
        self.ctx.charge(bytes.len, self.ctx.mem_tag);
        if (!pin) self.streamed_bytes += bytes.len;
        var db = dbFromPtr(ptr, bytes.len);
        db.tag = self.ctx.mem_tag;
        self.weights.putAssumeCapacity(key, bytes, .{ .db = db, .last_use = self.use_counter, .fetch_seq = self.ctx.launch_seq, .pinned = pin, .scoped = self.weight_scope, .noise_id = self.nextNoiseId() });
        return db;
    }

    /// Upload `bytes` into a new VMM buffer and publish it, holding one reference.
    fn publishWeight(self: *Backend, bytes: []const u8, sk: shared_weights.Key) Error!cu.CUdeviceptr {
        self.max_weight_bytes = @max(self.max_weight_bytes, bytes.len);
        self.weight_upload_bytes += bytes.len;
        const a = try self.allocLadder(bytes.len, shared_weights.Alloc, sharedAlloc);
        var a_owned = true;
        defer if (a_owned) shared_weights.destroy(self.ctx, a);
        self.ctx.uploadWeight(.{ .ptr = a.ptr, .bytes = a.va }, bytes) catch return error.CudaError;
        // Another context may read it as soon as it is published, and a pageable
        // HtoD can return with its DMA still in flight.
        if (self.ctx.api.cuCtxSynchronize() != cu.CUDA_SUCCESS) return error.CudaError;
        const ptr = shared_weights.table.publish(sk, a) orelse return error.OutOfMemory;
        a_owned = ptr != a.ptr;
        return ptr;
    }

    fn sharedAlloc(self: *Backend, size: u64) ctxmod.Error!shared_weights.Alloc {
        return shared_weights.create(self.ctx, @intCast(size));
    }

    fn touch(self: *Backend, e: *WeightEntry) void {
        e.last_use = self.use_counter;
        e.fetch_seq = self.ctx.launch_seq;
    }

    /// Whether an op still needs `e`: fetched since the last launch (an op gathers its
    /// weight, scale and bias, then may grow a scratch, and only then launches), or held
    /// across launches (`hold`). Eviction for room never takes one of these.
    fn opHolds(self: *const Backend, e: *const WeightEntry) bool {
        if (e.fetch_seq == self.ctx.launch_seq) return true;
        for (self.held[0..self.held_n]) |p| if (p == e.db.ptr()) return true;
        return false;
    }

    /// Keep `db`, a cached weight, out of eviction until `unhold`, for a caller that
    /// launches on it more than once (a conv's bands) while other fetches and
    /// allocations happen in between. Nests.
    pub fn hold(self: *Backend, db: DeviceBuffer) void {
        std.debug.assert(self.held_n < self.held.len);
        self.held[self.held_n] = db.ptr();
        self.held_n += 1;
    }

    pub fn unhold(self: *Backend) void {
        self.held_n -= 1;
    }

    /// Whether the weight cache holds `bytes` under their own address.
    pub fn resident(self: *const Backend, bytes: []const u8) bool {
        return self.weights.map.contains(@intFromPtr(bytes.ptr));
    }

    fn pinNew(self: *Backend, size: u64) bool {
        return weight_pin.claim(self, size);
    }

    // ---- submission (single-stream: batch == stream) ------------------------

    pub fn beginBatch(self: *Backend) Error!void {
        self.batching_on = true;
    }
    pub fn endBatch(self: *Backend) Error!void {
        self.batching_on = false;
        self.ctx.synchronize() catch return error.CudaError;
    }
    pub fn abortBatch(self: *Backend) void {
        self.batching_on = false;
        _ = self.ctx.api.cuStreamSynchronize(self.ctx.stream);
    }
    pub fn independent(self: *Backend, n: usize) void {
        _ = self;
        _ = n; // no-op: single-stream ordering is a superset of the elided barriers
    }
    pub fn batching(self: *Backend) bool {
        return self.batching_on;
    }

    // ---- int8 GEMM pair -----------------------------------------------------

    fn prepFn(self: *Backend, cols: usize, in_dt: Dt, q: kernels.PrepOut, rotate: bool, stage_global: bool, load: kernels.PrepLoad) Error!cu.CUfunction {
        const key = cols | (@as(usize, @backingInt(in_dt)) << 43) |
            (if (rotate) @as(usize, 0) else @as(usize, 1) << 41) |
            (if (stage_global) @as(usize, 1) << 42 else 0) |
            (@as(usize, @intFromEnum(q)) << 46) |
            (if (load.vec) @as(usize, 1) << 50 else 0) |
            (if (load.silu_mul) @as(usize, 1) << 51 else 0);
        if (self.prep_mods.get(key)) |f| return f;
        // Distinguish the two failures: `UnsupportedWidth` means the FWHT would give
        // each thread zero butterflies (cols < 1024), which is a silent non-rotation the
        // generator now refuses, reporting it as OutOfMemory would send a reader after
        // memory. No live linear is that narrow (the narrowest here is 1024).
        const ptx = kernels.buildPrep(self.gpa, cols, q, in_dt, .none, 0, rotate, stage_global, load) catch |e| switch (e) {
            error.UnsupportedWidth => {
                std.log.err("prep: {d}-wide reduction is narrower than one convrot group per thread", .{cols});
                return error.UnsupportedWidth;
            },
            else => return error.OutOfMemory,
        };
        defer self.gpa.free(ptx);
        var mod = self.ctx.loadModule(ptx) catch return error.CudaError;
        const f = mod.getFunction(self.ctx, if (q == .e4m3) "f8prep" else if (rotate) "iprep" else "iprep_nr") catch return error.CudaError;
        self.ctx.setMaxDynamicShared(f, kernels.prepSharedBytes(cols, stage_global)) catch return error.CudaError;
        self.prep_owned.append(self.gpa, mod) catch return error.OutOfMemory;
        self.prep_mods.put(self.gpa, key, f) catch return error.OutOfMemory;
        return f;
    }

    /// The fused GEMM of `kind` storing `out`.
    fn fusedFn(self: *Backend, kind: kernels.IgemmKind, out: Dt) Error!cu.CUfunction {
        const slot = @intFromEnum(kind);
        if (self.fused_mods[slot].get(out) != null) return self.fused_fns[slot].get(out);
        const ptx = kernels.buildIgemmPipe(self.gpa, 64, true, kind, true, out) catch return error.OutOfMemory;
        defer self.gpa.free(ptx);
        var mod = self.ctx.loadModule(ptx) catch return error.CudaError;
        const name = kind.entry(true, false);
        const f = mod.getFunction(self.ctx, name) catch return error.CudaError;
        self.fused_mods[slot].set(out, mod);
        self.fused_fns[slot].set(out, f);
        if (out == .f32 and kind != .s4) self.logOccupancy(name, f, mmq_pipe_threads);
        return f;
    }

    /// One launch of a fused GEMM against the prepped activation: `ws_db` per-column
    /// scales, or `wsc` for the kinds that take one scalar. `nvf4` also reads `f4_sa`
    /// and `f4_sb`.
    fn launchFused(self: *Backend, kind: kernels.IgemmKind, y: DeviceBuffer, w_db: DeviceBuffer, ws_db: ?DeviceBuffer, wsc: f32, rows: usize, bias_ptr: u64) Error!void {
        const f = try self.fusedFn(kind, y.dt);
        var pa = self.i8_x.ptr();
        var pb = w_db.ptr();
        var pc = y.ptr();
        var pn: u32 = @intCast(rows);
        var pk: u32 = @intCast(self.i8_cols);
        var pas = self.i8_scale.ptr();
        var pws: u64 = if (ws_db) |b| b.ptr() else 0;
        var pbias = bias_ptr;
        var pm: u32 = @intCast(self.i8_m);
        var pwsc = wsc;
        var psa = self.f4_sa.ptr();
        var psb = self.f4_sb.ptr();
        var pg = [_]?*anyopaque{ @ptrCast(&pa), @ptrCast(&pb), @ptrCast(&pc), @ptrCast(&pn), @ptrCast(&pk), @ptrCast(&pas), @ptrCast(&pws), @ptrCast(&pbias), @ptrCast(&pm), @ptrCast(&pwsc), @ptrCast(&pc), @ptrCast(&pc), @ptrCast(&pn), @ptrCast(&psa), @ptrCast(&psb) };
        const np: usize = if (kind == .nvf4) pg.len else pg.len - 2;
        self.ctx.launch(f, .{ @intCast(rows / 128), @intCast(self.i8_mpad / 128), 1 }, .{ 128, 1, 1 }, 0, pg[0..np]) catch return error.CudaError;
    }

    fn matmulFn(self: *Backend) Error!cu.CUfunction {
        if (self.mm_mod != null) return self.mm_fn;
        const src = kernels.buildSgemm(self.gpa) catch return error.OutOfMemory;
        defer self.gpa.free(src);
        var mod = self.ctx.loadModule(src) catch return error.CudaError;
        self.mm_fn = mod.getFunction(self.ctx, "sgemm") catch return error.CudaError;
        self.mm_mod = mod;
        return self.mm_fn;
    }

    fn hgemmFn(self: *Backend) Error!cu.CUfunction {
        if (self.hgemm_mod != null) return self.hgemm_fn;
        const ptx = kernels.buildHgemm(self.gpa, false, false, false, false, true, false) catch return error.OutOfMemory;
        defer self.gpa.free(ptx);
        var mod = self.ctx.loadModule(ptx) catch return error.CudaError;
        self.hgemm_fn = mod.getFunction(self.ctx, "hgemm") catch return error.CudaError;
        self.hgemm_mod = mod;
        return self.hgemm_fn;
    }

    fn hgemmExpertsFn(self: *Backend) Error!cu.CUfunction {
        if (self.hgemm_x_mod != null) return self.hgemm_x_fn;
        const ptx = kernels.buildHgemmExperts(self.gpa) catch return error.OutOfMemory;
        defer self.gpa.free(ptx);
        var mod = self.ctx.loadModule(ptx) catch return error.CudaError;
        self.hgemm_x_fn = mod.getFunction(self.ctx, "hgemm_experts") catch return error.CudaError;
        self.hgemm_x_mod = mod;
        return self.hgemm_x_fn;
    }

    /// Grouped f16 GEMM over routed experts in one launch: for each of `tiles`
    /// `kernels.hgemmGroup` entries in `groups`, y[offset..][count][rows] =
    /// W16[expert][rows][cols] @ A16[offset..][count][cols]. A16 needs 128 readable
    /// rows from every offset; y is written only within each tile's count.
    pub fn opGemmF16Experts(self: *Backend, y: DeviceBuffer, w16: DeviceBuffer, a16: DeviceBuffer, groups: DeviceBuffer, tiles: usize, rows: usize, cols: usize) Error!void {
        std.debug.assert(rows % 128 == 0 and cols % 32 == 0 and tiles >= 1);
        self.ptic();
        defer self.ptoc(.matmul);
        const f = try self.hgemmExpertsFn();
        var pa = a16.ptr();
        var pb = w16.ptr();
        var pc = y.ptr();
        var pn: u32 = @intCast(rows);
        var pk: u32 = @intCast(cols);
        var pg = groups.ptr();
        var params = [_]?*anyopaque{ @ptrCast(&pa), @ptrCast(&pb), @ptrCast(&pc), @ptrCast(&pn), @ptrCast(&pk), @ptrCast(&pg) };
        self.ctx.launch(f, .{ @intCast(rows / 128), @intCast(tiles), 1 }, .{ 128, 1, 1 }, 0, &params) catch return error.CudaError;
    }

    fn hgemmEpiFn(self: *Backend, op: Dt, out: Dt) Error!cu.CUfunction {
        const slot = @intFromBool(op == .bf16);
        if (self.hgemm_epi_mods[slot].get(out) != null) return self.hgemm_epi_fns[slot].get(out);
        const ptx = kernels.buildHgemmEpi(self.gpa, op == .bf16, out) catch return error.OutOfMemory;
        defer self.gpa.free(ptx);
        var mod = self.ctx.loadModule(ptx) catch return error.CudaError;
        const f = mod.getFunction(self.ctx, "hgemm_epi") catch return error.CudaError;
        self.hgemm_epi_mods[slot].set(out, mod);
        self.hgemm_epi_fns[slot].set(out, f);
        return f;
    }

    /// `dst[m][co]` (from element `dst_off`) = `a16[m_pad][k_pad]` @ `w16[co_pad][k_pad]`ᵀ
    /// * `mul` + bias, on the hand tensor-core GEMM with the store fused.
    fn hgemmInto(self: *Backend, dst: DeviceBuffer, dst_off: usize, a16: DeviceBuffer, w16: DeviceBuffer, m: usize, m_pad: usize, co: usize, co_pad: usize, k_pad: usize, bias: []const f32, mul: f32, op: Dt) Error!void {
        const b_db = try self.cachedWeight(std.mem.sliceAsBytes(bias));
        if (split_hgemm_epilogue) {
            try self.ensureDeviceBuffer(&self.conv_c, m_pad * co_pad * 4);
            try self.launchHgemm(if (op == .bf16) try self.hgemmBf16Fn() else try self.hgemmFn(), a16, w16, self.conv_c, m_pad, co_pad, k_pad);
            const u_bc = [7]u32{ @intCast(m * co), @intCast(co), @intCast(co_pad), @intCast(dst_off), 0, 0, 0 };
            return self.dualElemsAt("bias_compact", dst.dt, self.conv_c, b_db, null, dst, u_bc, .{ mul, 0 }, m * co);
        }
        const f = try self.hgemmEpiFn(op, dst.dt);
        var pa = a16.ptr();
        var pb = w16.ptr();
        var pc = dst.ptr() + @as(u64, dst_off * dst.dt.bytes());
        var pn: u32 = @intCast(co_pad);
        var pk: u32 = @intCast(k_pad);
        var pbias = b_db.ptr();
        var pm: u32 = @intCast(m);
        var pco: u32 = @intCast(co);
        var pmul = mul;
        var params = [_]?*anyopaque{ @ptrCast(&pa), @ptrCast(&pb), @ptrCast(&pc), @ptrCast(&pn), @ptrCast(&pk), @ptrCast(&pbias), @ptrCast(&pm), @ptrCast(&pco), @ptrCast(&pmul) };
        self.ctx.launch(f, .{ @intCast(co_pad / 128), @intCast(m_pad / 128), 1 }, .{ 128, 1, 1 }, 0, &params) catch return error.CudaError;
    }

    /// Native bf16 tensor-core GEMM (dense bf16 DiT): same tiling as hgemmFn but
    /// the MMA consumes bf16 A/B directly (f32 accumulate), no f16 round trip.
    /// Ampere+ (sm_80) only; callers must gate on cc_major >= 8.
    fn hgemmBf16Fn(self: *Backend) Error!cu.CUfunction {
        if (self.hgemm_bf16_mod != null) return self.hgemm_bf16_fn;
        const ptx = kernels.buildHgemm(self.gpa, false, false, false, true, true, false) catch return error.OutOfMemory;
        defer self.gpa.free(ptx);
        var mod = self.ctx.loadModule(ptx) catch return error.CudaError;
        self.hgemm_bf16_fn = mod.getFunction(self.ctx, "hgemm") catch return error.CudaError;
        self.hgemm_bf16_mod = mod;
        return self.hgemm_bf16_fn;
    }

    fn hgemmBatchedFn(self: *Backend) Error!cu.CUfunction {
        if (self.hgemm_b_mod != null) return self.hgemm_b_fn;
        const ptx = kernels.buildHgemm(self.gpa, true, false, false, false, true, false) catch return error.OutOfMemory;
        defer self.gpa.free(ptx);
        var mod = self.ctx.loadModule(ptx) catch return error.CudaError;
        self.hgemm_b_fn = mod.getFunction(self.ctx, "hgemm_batched") catch return error.CudaError;
        self.hgemm_b_mod = mod;
        return self.hgemm_b_fn;
    }

    /// Batched hgemm with f16 C output (scores -> softmax path).
    fn hgemmBatchedC16Fn(self: *Backend) Error!cu.CUfunction {
        if (self.hgemm_bc16_mod != null) return self.hgemm_bc16_fn;
        const ptx = kernels.buildHgemm(self.gpa, true, true, false, false, true, false) catch return error.OutOfMemory;
        defer self.gpa.free(ptx);
        var mod = self.ctx.loadModule(ptx) catch return error.CudaError;
        self.hgemm_bc16_fn = mod.getFunction(self.ctx, "hgemm_batched_c16") catch return error.CudaError;
        self.hgemm_bc16_mod = mod;
        return self.hgemm_bc16_fn;
    }

    /// `hgemm_attnout` reading f32 scores. See `buildHgemm`'s `a_f32`.
    fn hgemmAttnOutA32Fn(self: *Backend) Error!cu.CUfunction {
        if (self.hgemm_ao32_mod != null) return self.hgemm_ao32_fn;
        const ptx = kernels.buildHgemm(self.gpa, true, false, true, false, true, true) catch return error.OutOfMemory;
        defer self.gpa.free(ptx);
        var mod = self.ctx.loadModule(ptx) catch return error.CudaError;
        self.hgemm_ao32_fn = mod.getFunction(self.ctx, "hgemm_attnout_a32") catch return error.CudaError;
        self.hgemm_ao32_mod = mod;
        return self.hgemm_ao32_fn;
    }

    /// Fused attention-output GEMM: O = P@V where P = exp(S-max)/sum is recomputed
    /// from S (f16) + the per-row MD table during A-staging (no P materialization).
    fn hgemmAttnOutFn(self: *Backend) Error!cu.CUfunction {
        if (self.hgemm_ao_mod != null) return self.hgemm_ao_fn;
        const ptx = kernels.buildHgemm(self.gpa, true, false, true, false, true, false) catch return error.OutOfMemory;
        defer self.gpa.free(ptx);
        var mod = self.ctx.loadModule(ptx) catch return error.CudaError;
        self.hgemm_ao_fn = mod.getFunction(self.ctx, "hgemm_attnout") catch return error.CudaError;
        self.hgemm_ao_mod = mod;
        return self.hgemm_ao_fn;
    }

    /// Plain f32 GEMM: y[m][rows] = scale*(x[m][cols] @ Wᵀ) (+bias). y_off/x_off
    /// are BYTE offsets to the first row. Only f32 weights (dtype_f8=false) are
    /// supported here, the int8 checkpoint's non-int8 layers (first/last) are f32.
    pub fn opMatmul(self: *Backend, y: DeviceBuffer, y_off: u64, x: DeviceBuffer, x_off: u64, m: usize, w_bytes: []const u8, dtype_f8: bool, rows: usize, cols: usize, scale: f32, bias: ?[]const f32) Error!void {
        std.debug.assert(!dtype_f8); // fp8 path (fp8 checkpoint) not built on CUDA yet
        return self.opMatmulDev(y, y_off, x, x_off, m, try self.cachedWeight(w_bytes), rows, cols, scale, bias);
    }

    /// `opMatmul` against an f32 weight already on the device.
    pub fn opMatmulDev(self: *Backend, y: DeviceBuffer, y_off: u64, x: DeviceBuffer, x_off: u64, m: usize, w_db: DeviceBuffer, rows: usize, cols: usize, scale: f32, bias: ?[]const f32) Error!void {
        self.hold(w_db);
        defer self.unhold();
        self.ptic();
        defer self.ptoc(.matmul);
        const f = try self.matmulFn();
        var bias_ptr: cu.CUdeviceptr = w_db.ptr(); // dummy (unread when hasbias=0)
        var hasbias: u32 = 0;
        if (bias) |bb| {
            const bdb = try self.cachedWeight(std.mem.sliceAsBytes(bb));
            bias_ptr = bdb.ptr();
            hasbias = 1;
        }
        var py = y.ptr();
        var px = x.ptr();
        var pw = w_db.ptr();
        var pm: u32 = @intCast(m);
        var pn: u32 = @intCast(rows);
        var pk: u32 = @intCast(cols);
        var pscale: f32 = scale;
        var pyoff: u32 = @intCast(y_off / 4);
        var pxoff: u32 = @intCast(x_off / 4);
        var pg = [_]?*anyopaque{
            @ptrCast(&py), @ptrCast(&px), @ptrCast(&pw),     @ptrCast(&bias_ptr),
            @ptrCast(&pm), @ptrCast(&pn), @ptrCast(&pk),     @ptrCast(&pscale),
            @ptrCast(&pyoff), @ptrCast(&pxoff), @ptrCast(&hasbias),
        };
        // `kernels.buildSgemm`: one 16x16 block per 64x64 tile of y.
        self.ctx.launch(f, .{ @intCast((rows + 63) / 64), @intCast((m + 63) / 64), 1 }, .{ 16, 16, 1 }, 0, &pg) catch return error.CudaError;
    }

    /// fp8-e4m3 GEMM: `y[m][rows] = x[m][cols] @ (W * scale)ᵀ + bias`, `x` and `y` at
    /// their own dtypes. The weight decodes per call into an `op` scratch (exact in bf16;
    /// f16 holds e4m3 times a typical scale) and runs `opGemm16`.
    pub fn opMatmulFp8(self: *Backend, y: DeviceBuffer, x: DeviceBuffer, m: usize, w_bytes: []const u8, scale: f32, rows: usize, cols: usize, bias: []const f32, op: Dt) Error!void {
        const fp8_lut = try self.constBuffer(std.mem.sliceAsBytes(&dtypes.f8_e4m3_to_f32_table));
        const w_db = try self.cachedWeight(w_bytes);
        {
            self.ptic();
            defer self.ptoc(.dequant);
            try self.ensureDeviceBuffer(&self.fp8_w16, rows * cols * 2);
            const u = [7]u32{ @intCast(rows * cols), 0, 0, 0, 0, 0, 0 };
            if (op == .bf16)
                try self.dualPairs("dequant_fp8_bf16", w_db, self.fp8_w16, fp8_lut, null, u, .{ scale, 0 }, rows * cols)
            else
                try self.dualPairs("dequant_fp8_f16", w_db, self.fp8_w16, fp8_lut, null, u, .{ scale, 0 }, rows * cols);
        }
        try self.opGemm16(y, 0, x, m, self.fp8_w16.as(op), rows, cols, bias, 1.0, op);
    }

    /// NVFP4 GEMM: `y[m][rows] f32 = x[m][cols] f32 @ Wᵀ`, W a packed NVFP4 weight.
    ///
    /// Structurally the fp8 path above: the 4-bit weight streams through the cache, is
    /// decoded to a 16-bit scratch, and a 16-bit GEMM produces f32. Weight-only
    /// quantization, which is what NVFP4 is on anything below Blackwell, its tensor
    /// cores are sm_100+, and ComfyUI itself falls back to exactly this shape (its log
    /// calls it "emulated ops"): keep the weight 4-bit resident, dequantize per call.
    ///
    /// `scales` are the UNSWIZZLED per-block fp8 bytes and `levels` the `[256][16]` f16
    /// table, both built once by the loader, so the resident cost is
    /// `rows*cols/2 + rows*cols/16 + 8192` instead of the 2 bytes/weight an f16 copy
    /// would take.
    ///
    /// Shares `fp8_w16`/`fp8_a16` with the fp8 path. They hold the same thing (an f16
    /// weight and activation scratch at the same sizes) and no forward uses both formats
    /// for one GEMM, so one pair serves both rather than doubling the scratch.
    pub fn opMatmulNvfp4(
        self: *Backend,
        y: DeviceBuffer,
        x: DeviceBuffer,
        m: usize,
        packed_bytes: []const u8,
        scales: []const u8,
        levels: []const u8,
        rows: usize,
        cols: usize,
        /// At least `rows` entries.
        bias: []const f32,
    ) Error!void {
        self.ptic();
        defer self.ptoc(.matmul);
        std.debug.assert(packed_bytes.len == rows * cols / 2);
        std.debug.assert(scales.len == rows * cols / 16);
        std.debug.assert(bias.len >= rows);
        const w_db = try self.cachedWeight(packed_bytes);
        const s_db = try self.cachedWeight(scales);
        const l_db = try self.cachedWeight(levels);
        const mpad = std.mem.alignForward(usize, m, 128);
        try self.ensureDeviceBuffer(&self.fp8_w16, rows * cols * 2);
        try self.ensureDeviceBuffer(&self.fp8_a16, mpad * cols * 2);
        const f_deq = try self.eltFn(elt.nvfp4_decode_ptx, "nvfp4_decode");
        const threads = rows * cols / 8; // 8 elements (4 packed bytes) per thread
        try self.eltLaunch(f_deq, w_db, s_db, l_db, self.fp8_w16, .{ @intCast(threads), 0, 0, 0, 0, 0 }, .{ 0, 0 }, threads);
        // cuBLASLt takes an arbitrary `m` and writes exactly `m` rows, so the libs
        // arm needs neither the padded staging buffer nor the compaction pass below, the
        // same fast path `opGemmBf16` takes. Forcing it through them cost two extra kernels
        // per GEMM plus ~2x the output volume in traffic (486 MB written + 481 MB
        // read-and-rewritten for one 1120x1680 MLP weight), which is what made `cuda`
        // measure SLOWER than the hand-PTX arm at small sizes, which is the opposite
        // of the expected ordering.
        if (self.kernels == .libs) {
            try self.ensureDeviceBuffer(&self.fp8_a16, m * cols * 2);
            try self.pad2d("pad_bf16", x, self.fp8_a16, m * cols, cols, m, cols, 1.0);
            const b_db = try self.cachedWeight(std.mem.sliceAsBytes(bias));
            try self.ltMatmulBf16Bias(y, self.fp8_w16, self.fp8_a16, rows, m, cols, b_db.ptr());
            return;
        }
        // bf16, not f16, see `ops/nvfp4.zig`. The decoded weights are tiny, but this
        // converts the ACTIVATION to the same format, and Z-Image's trunk activations pass
        // f16's 65504 ceiling: an f16 path rendered it solid white on all three backends
        // identically. `f32_to_bf16_pad2d` zeroes the m-padding the GEMM's C tiles read.
        try self.pad2d("pad_bf16", x, self.fp8_a16, mpad * cols, cols, m, cols, 1.0);
        // The GEMM writes `mpad` rows, not `m`, `launchHgemm` dispatches
        // `grid.y = mpad/128` and each block stores a whole 128x128 C tile, and the
        // cuBLASLt arm is handed `mpad` too. So it CANNOT write straight into a caller
        // buffer sized for `m`: measured as `CUDA_ERROR_ILLEGAL_ADDRESS` on Z-Image's
        // first `[10240, 3840]` MLP weight at m=288/mpad=384, i.e. 3.9 MB past the end of
        // a workspace sized `m*rows`. It stages into the padded `conv_c` and compacts,
        // exactly as `opGemmBf16` does for the same reason.
        const f_hg = try self.hgemmBf16Fn();
        const b_db = try self.cachedWeight(std.mem.sliceAsBytes(bias));
        if (rows % 128 != 0) return self.hgemmPadN(f_hg, self.fp8_a16, self.fp8_w16, y, m, mpad, rows, cols, b_db);
        try self.ensureDeviceBuffer(&self.conv_c, mpad * rows * 4);
        try self.launchHgemm(f_hg, self.fp8_a16, self.fp8_w16, self.conv_c, mpad, rows, cols);
        // Strip the row padding into the tight `y`, adding the bias on the way.
        try self.dualElems("bias_compact", self.conv_c, b_db, null, y, .{ @intCast(m * rows), @intCast(rows), @intCast(rows), 0, 0, 0, 0 }, .{ 1.0, 0 }, m * rows);
    }

    /// Decode a packed NVFP4 weight to bf16 in `fp8_w16` and return it, the decode half of
    /// `opMatmulNvfp4`, exposed so a device test can check the kernel against
    /// `ops.nvfp4.decode` without a GEMM in the way.
    pub fn nvfp4ToBf16(
        self: *Backend,
        packed_bytes: []const u8,
        scales: []const u8,
        levels: []const u8,
        rows: usize,
        cols: usize,
    ) Error!DeviceBuffer {
        const w_db = try self.cachedWeight(packed_bytes);
        const s_db = try self.cachedWeight(scales);
        const l_db = try self.cachedWeight(levels);
        try self.ensureDeviceBuffer(&self.fp8_w16, rows * cols * 2);
        const f = try self.eltFn(elt.nvfp4_decode_ptx, "nvfp4_decode");
        const threads = rows * cols / 8;
        try self.eltLaunch(f, w_db, s_db, l_db, self.fp8_w16, .{ @intCast(threads), 0, 0, 0, 0, 0 }, .{ 0, 0 }, threads);
        return self.fp8_w16;
    }

    /// Fused fp8 GEMV for m=1 decode: y[rows] f32 = scale * (W fp8 [rows][cols] @ x).
    /// One 256-thread block per row, inline LUT dequant, no f16 scratch, each
    /// weight byte is read exactly once (memory-bound optimal for decode).
    pub fn opGemvFp8(self: *Backend, y: DeviceBuffer, x: DeviceBuffer, w_bytes: []const u8, scale: f32, rows: usize, cols: usize) Error!void {
        self.ptic();
        defer self.ptoc(.matmul);
        std.debug.assert(cols % 8 == 0);
        const fp8_lut = try self.constBuffer(std.mem.sliceAsBytes(&dtypes.f8_e4m3_to_f32_table));
        const w_db = try self.cachedWeight(w_bytes);
        const f = try self.eltFn(elt.gemv_fp8_ptx, "gemv_fp8");
        try self.rowLaunch(f, w_db, x, y, fp8_lut, .{ @intCast(rows), @intCast(cols), 0, 0, 0, 0 }, .{ scale, 0 }, rows);
    }

    /// Multi-input fused fp8 GEMV: y[i][rows] f32 = scale * (W @ x_i) for
    /// i < n (n <= 4), reading the fp8 weight once for all inputs, the
    /// small-batch regime (speculative verify, short multi-turn prefills)
    /// where opMatmulFp8's dequant-to-f16-scratch round trip costs ~5x the
    /// weight traffic. x must have 4 rows of backing store; rows beyond n
    /// may be garbage (their outputs are predicated off).
    pub fn opGemvFp8N(self: *Backend, y: DeviceBuffer, x: DeviceBuffer, w_bytes: []const u8, scale: f32, rows: usize, cols: usize, n: usize) Error!void {
        self.ptic();
        defer self.ptoc(.matmul);
        std.debug.assert(cols % 8 == 0 and rows % 8 == 0 and n >= 1 and n <= 4);
        const fp8_lut = try self.constBuffer(std.mem.sliceAsBytes(&dtypes.f8_e4m3_to_f32_table));
        const w_db = try self.cachedWeight(w_bytes);
        const f = try self.eltFn(elt.gemv_fp8n_ptx, "gemv_fp8n");
        try self.rowLaunch(f, w_db, x, y, fp8_lut, .{ @intCast(rows), @intCast(cols), @intCast(n), 0, 0, 0 }, .{ scale, 0 }, rows / 8);
    }

    /// Whether this block-quant dtype has BOTH CUDA entry points a model needs:
    /// `opGemvQuant`'s decode kernel and `opMatmulQuant`'s dequant-to-f16. Both
    /// switch on dtype with `else => unreachable`, so a caller holding a weight in
    /// a block format with no kernel must check here and refuse rather than
    /// discover it as a panic mid-forward.
    ///
    /// `.q2_0_g64` is deliberately absent while `.q2_0_g128` is present: they
    /// share a GGUF type id and differ in block stride, so there is no kernel that
    /// serves both and running the wrong one is silent corruption, not a fault.
    pub fn quantKernelSupported(dt: dtypes.DType) bool {
        return switch (dt) {
            .q4_0, .q8_0, .q4_k, .q5_k, .q6_k, .iq4_nl, .iq4_xs, .q1_0, .q2_0_g64, .q2_0_g128 => true,
            .q2_k, .q3_k, .iq2_xxs, .iq2_xs, .iq3_xxs, .iq3_s, .q4_1, .q5_0, .q5_1 => true,
            else => false,
        };
    }

    /// The codebook blob `iq_grid` the four IQ formats decode through, uploaded on
    /// first use. Null for every other format: their decode is arithmetic and the
    /// kernels leave the table slot unread.
    fn iqTable(self: *Backend, dt: dtypes.DType) Error!?DeviceBuffer {
        switch (dt) {
            // The four grid formats, plus the two that index the 16-value
            // iq4_nl codebook out of the same blob.
            .iq2_xxs, .iq2_xs, .iq3_xxs, .iq3_s, .iq4_nl, .iq4_xs => {},
            else => return null,
        }
        return try self.constBuffer(&iq_grid.blob);
    }

    /// Fused ggml block-quant GEMV for m=1 decode: y[rows] f32 =
    /// scale * (W quant [rows][cols] @ x), inline dequant, each weight byte
    /// read exactly once (memory-bound optimal, like opGemvFp8). cols must be
    /// a whole number of blocks; the k-quant kernels stage per-sub-block
    /// scales in an 8 KiB shared table, capping cols at 32768.
    pub fn opGemvQuant(self: *Backend, dt: dtypes.DType, y: DeviceBuffer, x: DeviceBuffer, w_bytes: []const u8, scale: f32, rows: usize, cols: usize) Error!void {
        return self.opGemvQuantRows(dt, y, x, w_bytes, scale, 0, rows, cols);
    }

    /// `opGemvQuant` over the weight's rows [row0, row0 + rows) only, reading the cached
    /// whole weight: each row's sum is the one the whole launch makes. `y` gets `rows`.
    pub fn opGemvQuantRows(self: *Backend, dt: dtypes.DType, y: DeviceBuffer, x: DeviceBuffer, w_bytes: []const u8, scale: f32, row0: usize, rows: usize, cols: usize) Error!void {
        self.ptic();
        defer self.ptoc(.matmul);
        std.debug.assert(cols % dt.blockElems() == 0);
        // Weight noise hashes the row index, which an offset view would shift.
        std.debug.assert(row0 == 0 or !self.weight_noise.on());
        const whole = try self.cachedWeight(w_bytes);
        const w_db = if (row0 == 0) whole else whole.viewBytes(row0 * dt.storageBytes(cols));
        // The formats with no hand-written PTX take the dual row kernel, the same
        // body the Vulkan arm runs (kernels/dual/quant.zig). It stages no scales in
        // shared, so the `cols` cap below is not its to obey.
        switch (dt) {
            inline .q2_k, .q3_k, .iq2_xxs, .iq2_xs, .iq3_xxs, .iq3_s, .q4_1, .q5_0, .q5_1 => |t| {
                const tbl = try self.iqTable(dt);
                return self.dualRows("gemv_dual_" ++ @tagName(t), w_db, x, y, tbl, .{ @intCast(rows), @intCast(cols), 0, 0, 0, 0, 0 }, .{ scale, 0 }, (rows + 1) / 2);
            },
            else => {},
        }
        std.debug.assert(cols <= 32768);
        const f = switch (dt) {
            .q4_0 => try self.eltFn(elt.gemv_q4_0_ptx, "gemv_q4_0"),
            .q8_0 => try self.eltFn(elt.gemv_q8_0_ptx, "gemv_q8_0"),
            .q4_k => try self.eltFn(elt.gemv_q4_k_ptx, "gemv_q4_k"),
            .q5_k => try self.eltFn(elt.gemv_q5_k_ptx, "gemv_q5_k"),
            .q6_k => try self.eltFn(elt.gemv_q6_k_ptx, "gemv_q6_k"),
            .iq4_nl => try self.eltFn(elt.gemv_iq4_nl_ptx, "gemv_iq4_nl"),
            .iq4_xs => try self.eltFn(elt.gemv_iq4_xs_ptx, "gemv_iq4_xs"),
            .q1_0 => try self.eltFn(elt.gemv_q1_0_ptx, "gemv_q1_0"),
            .q2_0_g64 => try self.eltFn(elt.gemv_q2_0_g64_ptx, "gemv_q2_0_g64"),
            .q2_0_g128 => try self.eltFn(elt.gemv_q2_0_g128_ptx, "gemv_q2_0_g128"),
            else => unreachable,
        };
        // q5_k/q6_k run warp-per-row (8 rows per block); the kernel guards
        // `row < rows`, so a non-multiple-of-8 row count (e.g. Gemma 3's
        // 262145-token tied head) just leaves the last block's extra warps
        // idle, round the grid UP so every row is covered.
        const warp_per_row = dt == .q5_k or dt == .q6_k or dt == .iq4_nl or dt == .q1_0 or dt == .q2_0_g64 or dt == .q2_0_g128;
        const grid = if (warp_per_row) (rows + 7) / 8 else rows;
        try self.rowLaunch(f, w_db, x, y, null, .{ @intCast(rows), @intCast(cols), 0, 0, 0, self.noiseKey(w_bytes) }, .{ scale, self.weight_noise.sigma() }, grid);
    }

    /// Quantize a decode activation vector x (f32[cols]) into the shared q8
    /// scratch (SoA: f32 d[cols/32] then i8 qs[cols], so the GEMVs load
    /// vectors) for the dp4a GEMV path. Call once per distinct x, then any
    /// number of opGemvQuantQ8.
    pub fn opGemvQuantizeX(self: *Backend, x: DeviceBuffer, cols: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        std.debug.assert(cols % 32 == 0);
        const nblk = cols / 32;
        // d[nblk] f32 | qs[cols] i8 | s[nblk] f32 (Σq per block, MMQ's min term).
        try self.ensureDeviceBuffer(&self.q8_act, nblk * 8 + cols);
        const f = try self.eltFn(elt.quantize_q8_1_ptx, "quantize_q8_1");
        try self.rowLaunch(f, x, self.q8_act, null, null, .{ @intCast(nblk), 0, 0, 0, 0, 0 }, .{ 0, 0 }, (nblk + 7) / 8);
    }

    /// `opGemvQuantizeX` into a layout sized for `pad` elements while only
    /// quantizing the first `real`, the region offsets (qs at nblk*4, sums at
    /// nblk*4 + cols) are a function of the TOKEN COUNT, so a tiled consumer that
    /// reads whole 128-token tiles past the real count needs the bigger layout,
    /// not just a zeroed tail on the small one. The whole buffer is zeroed first
    /// so the padded tokens contribute nothing (zero scale, zero quants, zero sum).
    pub fn opGemvQuantizeXPadded(self: *Backend, x: DeviceBuffer, real: usize, pad: usize) Error!void {
        std.debug.assert(real % 32 == 0 and pad % 32 == 0 and pad >= real);
        if (pad == real) return self.opGemvQuantizeX(x, real);
        self.ptic();
        defer self.ptoc(.elt);
        const nblk_real = real / 32;
        const nblk_pad = pad / 32;
        const bytes = nblk_pad * 8 + pad;
        try self.ensureDeviceBuffer(&self.q8_act, bytes);
        self.ctx.memsetD8Async(.{ .ptr = self.q8_act.ptr(), .bytes = @intCast(bytes) }, 0, bytes) catch return error.CudaError;
        const f = try self.eltFn(elt.quantize_q8_1_ptx, "quantize_q8_1");
        // u0 = nblk_pad sets the LAYOUT; the grid only covers the real blocks, so
        // the kernel's `blk >= u0` guard never fires and nothing past `real` runs.
        try self.rowLaunch(f, x, self.q8_act, null, null, .{ @intCast(nblk_pad), 0, 0, 0, 0, 0 }, .{ 0, 0 }, (nblk_real + 7) / 8);
    }

    /// dp4a block-quant GEMV for m=1 decode against the q8 activation
    /// written by opGemvQuantizeX: y[rows] f32 = scale * (W quant @ x̂).
    /// Integer dot products (llama.cpp mmvq math), ~2.5x less ALU than
    /// opGemvQuant's f32 path, which stays as the q8_0/q4_k fallback.
    pub fn opGemvQuantQ8(self: *Backend, dt: dtypes.DType, y: DeviceBuffer, w_bytes: []const u8, scale: f32, rows: usize, cols: usize) Error!void {
        self.ptic();
        defer self.ptoc(.matmul);
        std.debug.assert(cols % 256 == 0 and rows % 8 == 0);
        std.debug.assert(self.q8_act.size >= cols / 32 * 4 + cols);
        const w_db = try self.cachedWeight(w_bytes);
        // `TP_Q2_X2` selects q2_0's two-row kernel (see gemvQ2_0Q8X2Ptx). Off by
        // default and env-gated rather than compiled out, so the two forms can be
        // A/B'd from ONE binary, which matters here because this box drifts
        // several percent between sessions and only an interleaved comparison of
        // the same build is trustworthy.
        const x2 = q2X2() and rows % 16 == 0 and (dt == .q2_0_g64 or dt == .q2_0_g128);
        const f = switch (dt) {
            .q5_k => try self.eltFn(elt.gemv_q5_k_q8_ptx, "gemv_q5_k_q8"),
            .q6_k => try self.eltFn(elt.gemv_q6_k_q8_ptx, "gemv_q6_k_q8"),
            // These kernels carry a token dimension (grid.y); n = 1 here.
            .q1_0 => try self.eltFn(elt.gemv_q1_0_q8_ptx, "gemv_q1_0_q8"),
            .q2_0_g64 => if (x2)
                try self.eltFn(elt.gemv_q2_0_g64_q8x2_ptx, "gemv_q2_0_g64_q8x2")
            else
                try self.eltFn(elt.gemv_q2_0_g64_q8_ptx, "gemv_q2_0_g64_q8"),
            .q2_0_g128 => if (x2)
                try self.eltFn(elt.gemv_q2_0_g128_q8x2_ptx, "gemv_q2_0_g128_q8x2")
            else
                try self.eltFn(elt.gemv_q2_0_g128_q8_ptx, "gemv_q2_0_g128_q8"),
            else => unreachable,
        };
        const nt: u32 = if (quantQ8BatchSupported(dt)) 1 else 0;
        try self.rowLaunch(f, w_db, self.q8_act, y, null, .{ @intCast(rows), @intCast(cols), nt, 0, 0, self.noiseKey(w_bytes) }, .{ scale, self.weight_noise.sigma() }, if (x2) rows / 16 else rows / 8);
    }

    /// Whether `opGemvQuantQ8Batch` has a kernel for this dtype, i.e. whether its
    /// dp4a GEMV carries the token dimension in grid.y.
    pub fn quantQ8BatchSupported(dt: dtypes.DType) bool {
        return dt == .q1_0 or dt == .q2_0_g64 or dt == .q2_0_g128;
    }

    /// Whether this dtype's GEMM/GEMV kernels honor `weight_noise`. The authority
    /// for it, because it is a property of which kernels were actually wired: a
    /// weight in any other dtype passes through untouched, so a UI
    /// offering the knob for such a checkpoint would be lying. Notably NOT here: the
    /// fp8/bf16/int8-convrot GEMMs, and the dequant-to-f16 fallback, which is the
    /// batched route for q4_0 and iq4_nl (they have no MMQ pipe), so those two are
    /// perturbed at decode and not through a long prefill.
    pub fn weightNoiseSupported(dt: dtypes.DType) bool {
        return switch (dt) {
            .q4_0, .q8_0, .q4_k, .q5_k, .q6_k, .iq4_nl, .iq4_xs, .q1_0, .q2_0_g64, .q2_0_g128 => true,
            else => false,
        };
    }

    pub fn routedExpertGemvEnabled(self: *const Backend) bool {
        return !self.weight_noise.on();
    }

    /// Whether a DUAL row GEMV exists for this format, the body the Vulkan arm
    /// also runs, with its q8_1-activation twin.
    ///
    /// Every block quant has one. The formats that are not `dualGemvOnly` also
    /// have a hand-written kernel, and the dual arm is the A/B against it, on one
    /// weight in one process, which is the only way to ask whether the hand
    /// kernels still earn their keep. Nothing routes there unless `dual_decode`
    /// says so; on Vulkan, where the hand kernels lose, routing does.
    pub fn dualGemvSupported(dt: dtypes.DType) bool {
        return dt.isBlockQuant();
    }

    /// Whether the dual GEMV is this format's ONLY decode, so routing must take
    /// it rather than treat it as a choice.
    pub fn dualGemvOnly(dt: dtypes.DType) bool {
        return switch (dt) {
            .q2_k, .q3_k, .iq2_xxs, .iq2_xs, .iq3_xxs, .iq3_s, .q4_1, .q5_0, .q5_1 => true,
            else => false,
        };
    }

    /// The dual row GEMV against the f32 activation. `opGemvQuant` already takes
    /// this path for the formats it is the only decode for; this is the explicit
    /// form, which q4_k's A/B needs because for q4_k `opGemvQuant` means the
    /// hand-written kernel.
    pub fn opGemvQuantDualF32(self: *Backend, dt: dtypes.DType, y: DeviceBuffer, x: DeviceBuffer, w_bytes: []const u8, scale: f32, rows: usize, cols: usize) Error!void {
        self.ptic();
        defer self.ptoc(.matmul);
        std.debug.assert(dualGemvSupported(dt) and cols % dt.blockElems() == 0);
        const w_db = try self.cachedWeight(w_bytes);
        const tbl = try self.iqTable(dt);
        switch (dt) {
            inline else => |t| if (comptime !t.isBlockQuant()) unreachable else try self.dualRows(
                "gemv_dual_" ++ @tagName(t),
                w_db,
                x,
                y,
                tbl,
                .{ @intCast(rows), @intCast(cols), 0, 0, 0, 0, 0 },
                .{ scale, 0 },
                // Two rows a subgroup (`quant.gemvQ2`).
                (rows + 1) / 2,
            ),
        }
    }

    /// The dual row GEMV against the q8_1 activation `opGemvQuantizeX` staged.
    /// Four int8 products per instruction instead of eight scalar ones; the
    /// weight decode is the same.
    pub fn opGemvQuantDualQ8(self: *Backend, dt: dtypes.DType, y: DeviceBuffer, w_bytes: []const u8, scale: f32, rows: usize, cols: usize) Error!void {
        self.ptic();
        defer self.ptoc(.matmul);
        std.debug.assert(dualGemvSupported(dt) and cols % dt.blockElems() == 0);
        std.debug.assert(self.q8_act.size >= cols / 32 * 4 + cols);
        const w_db = try self.cachedWeight(w_bytes);
        const tbl = try self.iqTable(dt);
        switch (dt) {
            inline else => |t| if (comptime !t.isBlockQuant()) unreachable else try self.dualRows(
                "gemv_dual_" ++ @tagName(t) ++ "_q8",
                w_db,
                self.q8_act,
                y,
                tbl,
                .{ @intCast(rows), @intCast(cols), 0, 0, 0, 0, 0 },
                .{ scale, 0 },
                rows,
            ),
        }
    }

    /// Whether `opGemvQuantQ8N` has a kernel for this dtype. Wider coverage than
    /// `quantQ8BatchSupported`, at 8 tokens per launch instead of all of them.
    pub fn quantQ8NSupported(dt: dtypes.DType) bool {
        return dt == .q4_0 or dt == .q8_0 or dt == .q4_k or dt == .q5_k or dt == .q6_k or dt == .iq4_xs;
    }

    /// Batched dp4a GEMV: `y[n][rows] = scale * (W @ x_t)` for all `n` tokens in
    /// ONE launch (grid.y = token), against the q8 activation written by a single
    /// `opGemvQuantizeX(x, n*cols)`.
    ///
    /// This exists for the SKINNY weights a GEMM cannot take: qwen35's GDN
    /// `ssm_alpha`/`ssm_beta` are [48, hidden], and `launchHgemm` computes
    /// `grid.x = rows/128`, so rows=48 would launch a zero-sized grid
    /// (`CUDA_ERROR_INVALID_VALUE`). The alternative, calling the single-token GEMV
    /// once per token for them, is a large part of the per-token GDN loop's 46% share
    /// of prefill.
    pub fn opGemvQuantQ8Batch(self: *Backend, dt: dtypes.DType, y: DeviceBuffer, w_bytes: []const u8, scale: f32, rows: usize, cols: usize, n: usize) Error!void {
        self.ptic();
        defer self.ptoc(.matmul);
        std.debug.assert(quantQ8BatchSupported(dt));
        std.debug.assert(cols % 256 == 0 and rows % 8 == 0 and n >= 1);
        std.debug.assert(self.q8_act.size >= n * (cols / 32 * 4 + cols));
        const w_db = try self.cachedWeight(w_bytes);
        const f = switch (dt) {
            .q1_0 => try self.eltFn(elt.gemv_q1_0_q8_ptx, "gemv_q1_0_q8"),
            .q2_0_g64 => try self.eltFn(elt.gemv_q2_0_g64_q8_ptx, "gemv_q2_0_g64_q8"),
            .q2_0_g128 => try self.eltFn(elt.gemv_q2_0_g128_q8_ptx, "gemv_q2_0_g128_q8"),
            else => unreachable, // gated by quantQ8BatchSupported above
        };
        try self.rowLaunch2(f, w_db, self.q8_act, y, null, .{ @intCast(rows), @intCast(cols), @intCast(n), 0, 0, 0 }, .{ scale, 0 }, rows / 8, n);
    }

    /// Grouped dp4a GEMV for small-batch prefill: y[i][rows] f32 = scale *
    /// (W quant @ x̂_(row_off+i)) for ng <= 8 activation rows staged by ONE
    /// opGemvQuantizeX(x, n*cols), the weight streams once per pass instead
    /// of the dequant-to-f16 GEMM's ~6.5x traffic for small chunks.
    pub fn opGemvQuantQ8N(self: *Backend, dt: dtypes.DType, y: DeviceBuffer, w_bytes: []const u8, scale: f32, rows: usize, cols: usize, ng: usize, row_off: usize, n_total: usize) Error!void {
        self.ptic();
        defer self.ptoc(.matmul);
        std.debug.assert(cols % 256 == 0 and rows % 8 == 0);
        std.debug.assert(ng >= 1 and ng <= 8 and row_off + ng <= n_total);
        std.debug.assert(quantQ8NSupported(dt));
        std.debug.assert(self.q8_act.size >= n_total * cols / 32 * 4 + n_total * cols);
        const w_db = try self.cachedWeight(w_bytes);
        const f = switch (dt) {
            .q4_0 => try self.eltFn(elt.gemv_q4_0_q8n_ptx, "gemv_q4_0_q8n"),
            .q8_0 => try self.eltFn(elt.gemv_q8_0_q8n_ptx, "gemv_q8_0_q8n"),
            .q4_k => try self.eltFn(elt.gemv_q4_k_q8n_ptx, "gemv_q4_k_q8n"),
            .q5_k => try self.eltFn(elt.gemv_q5_k_q8n_ptx, "gemv_q5_k_q8n"),
            .q6_k => try self.eltFn(elt.gemv_q6_k_q8n_ptx, "gemv_q6_k_q8n"),
            .iq4_xs => try self.eltFn(elt.gemv_iq4_xs_q8n_ptx, "gemv_iq4_xs_q8n"),
            else => unreachable,
        };
        try self.rowLaunch(f, w_db, self.q8_act, y, null, .{ @intCast(rows), @intCast(cols), @intCast(ng), @intCast(row_off), @intCast(n_total * cols / 32), self.noiseKey(w_bytes) }, .{ scale, self.weight_noise.sigma() }, rows / 8);
    }

    pub fn opGemvQ6Experts(self: *Backend, y: DeviceBuffer, first: []const u8, expert_count: usize, expert_ids: DeviceBuffer, scale: f32, rows: usize, cols: usize, packed_rows: usize, groups: usize) Error!void {
        const all = first.ptr[0 .. first.len * expert_count];
        const w_db = try self.cachedWeight(all);
        try self.opGemvQ6ExpertsDev(y, w_db, expert_ids, scale, rows, cols, packed_rows, groups);
    }

    /// `opGemvQ6Experts` on an already-resident expert group (e.g. a staging buffer).
    pub fn opGemvQ6ExpertsDev(self: *Backend, y: DeviceBuffer, w_db: DeviceBuffer, expert_ids: DeviceBuffer, scale: f32, rows: usize, cols: usize, packed_rows: usize, groups: usize) Error!void {
        self.ptic();
        defer self.ptoc(.matmul);
        std.debug.assert(cols % 256 == 0 and rows % 8 == 0 and groups >= 1 and packed_rows >= groups);
        std.debug.assert(!self.weight_noise.on());
        const f = try self.eltFn(elt.gemv_q6_k_q8_expert_ptx, "gemv_q6_k_q8_expert");
        try self.rowLaunch(f, w_db, self.q8_act, y, expert_ids, .{ @intCast(rows), @intCast(cols), 0, @intCast(rows / 8), @intCast(packed_rows * cols / 32), 0 }, .{ scale, 0 }, rows / 8 * groups);
    }

    /// Column tiles per warp / warps per block for the MMQ kernel. nt*8 = 128
    /// tokens per weight pass: below that MMQ re-reads the weight often enough
    /// to lose its traffic advantage over the dequant+f16-GEMM fallback.
    const mmq_nt = 16;
    const mmq_warps = 4;
    /// Tokens covered by one MMQ block (grid.x granularity).
    pub const mmq_tile_n = mmq_nt * 8;
    /// Rows covered by one MMQ block (grid.y granularity); `rows` must divide it.
    pub const mmq_tile_rows = 16 * mmq_warps;

    fn mmqQ4kFn(self: *Backend) Error!cu.CUfunction {
        if (self.mmq_q4k_mod != null) return self.mmq_q4k_fn;
        const ptx = kernels.buildMmqQ4K(self.gpa, mmq_nt, mmq_warps) catch return error.OutOfMemory;
        defer self.gpa.free(ptx);
        var mod = self.ctx.loadModule(ptx) catch return error.CudaError;
        self.mmq_q4k_fn = mod.getFunction(self.ctx, "mmq_q4_k") catch return error.CudaError;
        self.mmq_q4k_mod = mod;
        return self.mmq_q4k_fn;
    }

    fn mmqPipeFnTile(self: *Backend, kq: kernels.KQuant, tile: usize, bm: usize) Error!cu.CUfunction {
        const pipelined = kq == .q4_k and (tile == 16 or tile == mmq_pipe_tile96 or tile == 64) and std.c.getenv("TP_MMQ_SYNC") == null;
        const bm64 = pipelined and bm == 64;
        const slot: usize = switch (kq) {
            .q4_k => 0,
            .q5_k => 1,
            .iq4_xs => 2,
        };
        const mod_field = switch (slot) {
            0 => if (bm64) (if (tile == mmq_pipe_tile96) &self.mmq_pipe96_64_mod else &self.mmq_pipe16_64_mod) else if (tile == 16) &self.mmq_pipe16_mod else if (tile == mmq_pipe_tile96) &self.mmq_pipe96_mod else if (tile == 64) &self.mmq_pipe64t_mod else &self.mmq_pipe_mod,
            1 => if (bm == 64) (if (tile == mmq_pipe_tile96) &self.mmq_pipe96_5_64_mod else &self.mmq_pipe16_5_64_mod) else if (tile == 16) &self.mmq_pipe16_5_mod else if (tile == mmq_pipe_tile96) &self.mmq_pipe96_5_mod else if (tile == 64) &self.mmq_pipe64t_5_mod else &self.mmq_pipe5_mod,
            2 => if (tile == mmq_pipe_tile96) &self.mmq_pipe96_iq4_mod else &self.mmq_pipe_iq4_mod,
            else => unreachable,
        };
        const fn_field = switch (slot) {
            0 => if (bm64) (if (tile == mmq_pipe_tile96) &self.mmq_pipe96_64_fn else &self.mmq_pipe16_64_fn) else if (tile == 16) &self.mmq_pipe16_fn else if (tile == mmq_pipe_tile96) &self.mmq_pipe96_fn else if (tile == 64) &self.mmq_pipe64t_fn else &self.mmq_pipe_fn,
            1 => if (bm == 64) (if (tile == mmq_pipe_tile96) &self.mmq_pipe96_5_64_fn else &self.mmq_pipe16_5_64_fn) else if (tile == 16) &self.mmq_pipe16_5_fn else if (tile == mmq_pipe_tile96) &self.mmq_pipe96_5_fn else if (tile == 64) &self.mmq_pipe64t_5_fn else &self.mmq_pipe5_fn,
            2 => if (tile == mmq_pipe_tile96) &self.mmq_pipe96_iq4_fn else &self.mmq_pipe_iq4_fn,
            else => unreachable,
        };
        if (mod_field.* != null) return fn_field.*;
        if (std.c.getenv("TP_MMQ_DEBUG") != null) std.debug.print("[mmq-kern] kq={t} tile={d} bm={d}\n", .{ kq, tile, bm });
        const ptx = if (pipelined)
            kernels.buildMmqPipeQ4KPipe(self.gpa, tile, bm) catch return error.OutOfMemory
        else
            kernels.buildMmqPipeQ4K(self.gpa, kq, tile, if (slot == 1) bm else 128) catch return error.OutOfMemory;
        defer self.gpa.free(ptx);
        var mod = self.ctx.loadModule(ptx) catch return error.CudaError;
        const entry = if (pipelined) "mmq_pipe_q4_k_pipe" else kq.entry();
        fn_field.* = mod.getFunction(self.ctx, entry) catch return error.CudaError;
        if (pipelined) self.ctx.setMaxDynamicShared(fn_field.*, kernels.mmqPipeQ4KPipeShared(tile, bm)) catch return error.CudaError;
        mod_field.* = mod;
        self.logOccupancy(entry, fn_field.*, 128);
        return fn_field.*;
    }

    fn mmqPipe8Fn(self: *Backend) Error!cu.CUfunction {
        if (self.mmq_pipe8_mod != null) return self.mmq_pipe8_fn;
        const ptx = kernels.buildMmqPipeQ8_0(self.gpa) catch return error.OutOfMemory;
        defer self.gpa.free(ptx);
        var mod = self.ctx.loadModule(ptx) catch return error.CudaError;
        self.mmq_pipe8_fn = mod.getFunction(self.ctx, "mmq_pipe_q8_0") catch return error.CudaError;
        self.mmq_pipe8_mod = mod;
        self.logOccupancy("mmq_pipe_q8_0", self.mmq_pipe8_fn, mmq_pipe_threads);
        return self.mmq_pipe8_fn;
    }

    fn mmqPipe6Fn(self: *Backend, tile: usize, bm: usize, w8: bool) Error!cu.CUfunction {
        const mod_field = switch (bm) {
            64 => if (w8) (if (tile == mmq_pipe_tile96) &self.mmq_pipe6_96_w8_mod else &self.mmq_pipe6_w8_mod) else (if (tile == mmq_pipe_tile96) &self.mmq_pipe6_96_64_mod else &self.mmq_pipe6_64_mod),
            else => if (w8) (if (tile == mmq_pipe_tile96) &self.mmq_pipe6_96_w8_mod else &self.mmq_pipe6_w8_mod) else (if (tile == mmq_pipe_tile96) &self.mmq_pipe6_96_mod else &self.mmq_pipe6_mod),
        };
        const fn_field = switch (bm) {
            64 => if (w8) (if (tile == mmq_pipe_tile96) &self.mmq_pipe6_96_w8_fn else &self.mmq_pipe6_w8_fn) else (if (tile == mmq_pipe_tile96) &self.mmq_pipe6_96_64_fn else &self.mmq_pipe6_64_fn),
            else => if (w8) (if (tile == mmq_pipe_tile96) &self.mmq_pipe6_96_w8_fn else &self.mmq_pipe6_w8_fn) else (if (tile == mmq_pipe_tile96) &self.mmq_pipe6_96_fn else &self.mmq_pipe6_fn),
        };
        if (mod_field.* != null) return fn_field.*;
        const ptx = if (w8)
            kernels.buildMmqPipeQ6KW8(self.gpa, tile, bm) catch return error.OutOfMemory
        else
            kernels.buildMmqPipeQ6K(self.gpa, tile, bm) catch return error.OutOfMemory;
        defer self.gpa.free(ptx);
        var mod = self.ctx.loadModule(ptx) catch return error.CudaError;
        fn_field.* = mod.getFunction(self.ctx, "mmq_pipe_q6_k") catch return error.CudaError;
        mod_field.* = mod;
        const threads: usize = if (w8) 256 else mmq_pipe_threads;
        self.logOccupancy("mmq_pipe_q6_k", fn_field.*, threads);
        return fn_field.*;
    }

    fn mmqPipe6ExpertFn(self: *Backend) Error!cu.CUfunction {
        if (self.mmq_pipe6_expert_mod != null) return self.mmq_pipe6_expert_fn;
        const ptx = kernels.buildMmqPipeQ6KExperts(self.gpa) catch return error.OutOfMemory;
        defer self.gpa.free(ptx);
        var mod = self.ctx.loadModule(ptx) catch return error.CudaError;
        self.mmq_pipe6_expert_fn = mod.getFunction(self.ctx, "mmq_pipe_q6_k_experts") catch return error.CudaError;
        self.mmq_pipe6_expert_mod = mod;
        self.logOccupancy("mmq_pipe_q6_k_experts", self.mmq_pipe6_expert_fn, mmq_pipe_threads);
        return self.mmq_pipe6_expert_fn;
    }

    fn mmqPipe2Fn(self: *Backend, dt: dtypes.DType) Error!cu.CUfunction {
        const g: elt.Q2Geom = if (dt == .q2_0_g64) elt.q2_g64 else elt.q2_g128;
        const i: usize = if (dt == .q2_0_g64) 0 else 1;
        if (self.mmq_pipe2_mod[i] != null) return self.mmq_pipe2_fn[i];
        const ptx = kernels.buildMmqPipeQ2_0(self.gpa, g) catch return error.OutOfMemory;
        defer self.gpa.free(ptx);
        var name_buf: [32]u8 = undefined;
        const name = std.mem.printSentinel(&name_buf, "mmq_pipe_q2_0_{s}", .{g.tag}, 0) catch unreachable;
        var mod = self.ctx.loadModule(ptx) catch return error.CudaError;
        self.mmq_pipe2_fn[i] = mod.getFunction(self.ctx, name) catch return error.CudaError;
        self.mmq_pipe2_mod[i] = mod;
        return self.mmq_pipe2_fn[i];
    }

    fn mmqPipe1Fn(self: *Backend) Error!cu.CUfunction {
        if (self.mmq_pipe1_mod != null) return self.mmq_pipe1_fn;
        const ptx = kernels.buildMmqPipeQ1_0(self.gpa) catch return error.OutOfMemory;
        defer self.gpa.free(ptx);
        var mod = self.ctx.loadModule(ptx) catch return error.CudaError;
        self.mmq_pipe1_fn = mod.getFunction(self.ctx, "mmq_pipe_q1_0") catch return error.CudaError;
        self.mmq_pipe1_mod = mod;
        self.logOccupancy("mmq_pipe_q1_0", self.mmq_pipe1_fn, mmq_pipe_threads);
        return self.mmq_pipe1_fn;
    }

    /// Shape alignment in the output-row dimension for the pipe MMQ (and the
    /// token tile for the 128-token-only kernels).
    pub const mmq_pipe_tile = 128;
    /// Output rows per block in the k-quant pipe kernels (4 warps, 128x{128,96}).
    pub const mmq_pipe_rows = 128;
    /// Smaller token tile the k-quant pipe kernels also build for prompts that
    /// pad better at 96 than 128.
    pub const mmq_pipe_tile96 = 96;
    /// Threads per pipe-MMQ block.
    pub const mmq_pipe_threads = 128;

    /// Row tile width the pipe-MMQ token dimension uses for `m` real tokens:
    /// 96 when that pads the token count smaller than 128 (m in 1..96 or
    /// 97..192 -> 96 or 192), else 128. `allow96` is false when the group holds
    /// a format whose kernel only has the 128-token tile (q6_k, q8_0, q1_0, q2_0).
    pub fn mmqPipeNpad(m: usize, allow96: bool) usize {
        const p128 = std.mem.alignForward(usize, m, mmq_pipe_tile);
        if (!allow96 or std.c.getenv("TP_MMQ_NO96") != null) return p128;
        const p96 = ((m + mmq_pipe_tile96 - 1) / mmq_pipe_tile96) * mmq_pipe_tile96;
        return if (p96 < p128) p96 else p128;
    }

    /// Whether this dtype's pipe kernel has the 96-token tile variant.
    pub fn mmqPipeTile96Supported(dt: dtypes.DType) bool {
        return dt == .q4_k or dt == .q5_k or dt == .q6_k or dt == .iq4_xs;
    }

    /// K slab width the k-quant pipe kernel uses for `dt` (q4_k defaults to 128,
    /// q5_k/iq4_xs stay at 64; TP_MMQ_K64 forces 64 for an A/B).
    pub fn mmqPipeKstep(dt: dtypes.DType) usize {
        return if ((dt == .q4_k or dt == .q6_k) and std.c.getenv("TP_MMQ_K64") == null) 128 else 64;
    }

    /// Print a kernel's register/shared cost and the occupancy it buys, under
    /// `TP_KERNEL_INFO`. Costs one driver call at module-load time and answers the
    /// question `ncu` would, without needing the performance counters unlocked.
    fn logOccupancy(self: *Backend, name: []const u8, f: cu.CUfunction, threads: usize) void {
        if (!envSet("TP_KERNEL_INFO")) return;
        const occ = self.ctx.kernelOccupancy(f, threads) catch return;
        var local: c_int = 0;
        _ = self.ctx.api.cuFuncGetAttribute(&local, cu.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, f);
        std.log.info("[kernel] {s}: {d} regs, {d} B local, {d} B shared, {d} block(s)/SM at {d} threads ({d} warps/scheduler)", .{
            name,              occ.regs, local, occ.shared, occ.blocks_per_sm, threads,
            occ.blocks_per_sm * (threads / 32) / 4,
        });
    }

    /// Whether `opMatmulQuantMmqPipe` has a kernel for this shape/dtype. Having a
    /// kernel is not the same as it being the fastest choice, q6_k's is correct
    /// and after the padded-shared inline kernel became faster than dequant+f16
    /// it is routed by default too; `TP_NO_MMQ6` keeps the fallback reachable.
    pub fn mmqPipeSupported(dt: dtypes.DType, rows: usize, cols: usize) bool {
        return (dt == .q4_k or dt == .q5_k or dt == .q6_k or dt == .iq4_xs or dt == .q1_0 or
            dt == .q8_0 or dt == .q2_0_g64 or dt == .q2_0_g128) and
            cols % 256 == 0 and rows % mmq_pipe_tile == 0;
    }

    /// Whether a pipe-MMQ kernel exists for this dtype at all, shape aside. For a caller
    /// that picks a route before it knows the shapes; `mmqPipeSupported` is the full check.
    pub fn mmqPipeDtype(dt: dtypes.DType) bool {
        return dt == .q4_k or dt == .q5_k or dt == .q6_k or dt == .iq4_xs or dt == .q1_0 or
            dt == .q8_0 or dt == .q2_0_g64 or dt == .q2_0_g128;
    }

    /// Whether MMQ is a WIN for this dtype, i.e. what a model should route on.
    /// Measured on a 3090 at n=256: q4_k 1.6-2.0x vs dequant+f16; q6_k 0.87-0.98x.
    ///
    /// q1_0's margin is the largest of the three and for a structural reason: the
    /// dequant+f16 fallback expands a 1.125-bpw weight to 16 bits, so it moves ~14x
    /// the bytes MMQ reads, where for q4_k it is only ~3.5x.
    pub fn mmqPipeFaster(dt: dtypes.DType, rows: usize, cols: usize) bool {
        if (!mmqPipeSupported(dt, rows, cols)) return false;

        // q2_0 measured +61% prefill (486 -> 780 tok/s, Bonsai-27B, 1937-token
        // prompt, interleaved same-binary A/B) with decode unchanged. `TP_NO_MMQ2`
        // keeps the dequant+f16 path reachable for future A/B from one build.
        if (dt == .q2_0_g64 or dt == .q2_0_g128) return !envSet("TP_NO_MMQ2");
        // q5_k reads the same nibbles as q4_k plus a 32-byte fifth-bit plane, so it
        // moves 176/144 of q4_k's bytes against a dequant+f16 fallback that expands
        // 5.5 bpw to 16. `TP_NO_MMQ5` keeps that fallback reachable from one build.
        if (dt == .q5_k) return !envSet("TP_NO_MMQ5");
        // iq4_xs is the widest margin of the k-quant family: 4.25 bpw expanded to
        // 16 by the fallback, and no min term to fold. `TP_NO_MMQ_IQ4` A/Bs it.
        if (dt == .iq4_xs) return !envSet("TP_NO_MMQ_IQ4");
        if (dt == .q6_k) return !envSet("TP_NO_MMQ6");
        return dt == .q4_k or dt == .q1_0;
    }

    /// Quantize the activation `opMatmulQuantMmqPipePrepped` reads, once.
    ///
    /// Split out of `opMatmulQuantMmqPipe` for callers running several weights against
    /// one `x` (a DiT block's q/k/v/gate share an input, and at diffusion sequence
    /// lengths re-quantizing 25M activations four times is a whole kernel's worth of
    /// work). Unlike the int8-convrot prep this does NOT consume `x`: the q8 form lands
    /// in the backend's own scratch, so the f32 activation is still there afterwards.
    ///
    /// Nothing else may touch the q8 scratch between this and the GEMMs that read it.
    pub fn opMatmulQuantMmqPipePrep(self: *Backend, x: DeviceBuffer, m: usize, cols: usize) Error!void {
        const npad = std.mem.alignForward(usize, m, mmq_pipe_tile);
        // The kernel reads whole token tiles, so the activation must be laid
        // out for npad tokens even though only m are real.
        try self.opMatmulQuantMmqPipePrepPad(x, m, cols, npad);
    }

    /// `opMatmulQuantMmqPipePrep` for a caller that chose the token padding `npad`
    /// (see `mmqPipeNpad`) shared across a group of linears. Writes the legacy
    /// d/qs/s layout plus the interleaved (d,s) pairs the pipelined q4_k kernel
    /// copies with cp.async.
    pub fn opMatmulQuantMmqPipePrepPad(self: *Backend, x: DeviceBuffer, m: usize, cols: usize, npad: usize) Error!void {
        std.debug.assert(npad >= m and npad % 32 == 0);
        const real = m * cols;
        const pad = npad * cols;
        std.debug.assert(real % 32 == 0 and pad % 32 == 0);
        const nblk_real = real / 32;
        const nblk_pad = pad / 32;
        const bytes = nblk_pad * 48;
        self.ptic();
        defer self.ptoc(.elt);
        try self.ensureDeviceBuffer(&self.q8_act, bytes);
        self.ctx.memsetD8Async(.{ .ptr = self.q8_act.ptr(), .bytes = @intCast(bytes) }, 0, bytes) catch return error.CudaError;
        const f = try self.eltFn(elt.quantize_q8_1_mmq_ptx, "quantize_q8_1_mmq");
        try self.rowLaunch(f, x, self.q8_act, null, null, .{ @intCast(nblk_pad), 0, 0, 0, 0, 0 }, .{ 0, 0 }, (nblk_real + 7) / 8);
    }

    /// Pipe-tiled MMQ (128x{128,96} tile, 4x2 warps, MT=2/NT={8,6}). Same contract as
    /// `opMatmulQuantMmq` but requires rows % 128 == 0; `n` is padded internally.
    pub fn opMatmulQuantMmqPipe(self: *Backend, dt: dtypes.DType, y: DeviceBuffer, x: DeviceBuffer, m: usize, w_bytes: []const u8, rows: usize, cols: usize) Error!void {
        const npad = mmqPipeNpad(m, mmqPipeTile96Supported(dt));
        try self.opMatmulQuantMmqPipePrepPad(x, m, cols, npad);
        return self.opMatmulQuantMmqPipePreppedAt(dt, y, m, npad, w_bytes, rows, cols);
    }

    /// `opMatmulQuantMmqPipe` against an activation already quantized by
    /// `opMatmulQuantMmqPipePrep` with the same `m` and `cols`.
    pub fn opMatmulQuantMmqPipePrepped(self: *Backend, dt: dtypes.DType, y: DeviceBuffer, m: usize, w_bytes: []const u8, rows: usize, cols: usize) Error!void {
        return self.opMatmulQuantMmqPipePreppedAt(dt, y, m, std.mem.alignForward(usize, m, mmq_pipe_tile), w_bytes, rows, cols);
    }

    /// Sum the `splits` split-K partial planes `partial` holds into `y` (both f32).
    fn opMmqSplitSum(self: *Backend, y: DeviceBuffer, partial: DeviceBuffer, n: usize, splits: usize) Error!void {
        const f = try self.eltFn(elt.split_sum_ptx, "split_sum");
        try self.rowLaunch(f, y, partial, null, null, .{ @intCast(n), @intCast(splits), 0, 0, 0, 0 }, .{ 0, 0 }, (n + 255) / 256);
    }

    /// `opMatmulQuantMmqPipePrepped` for an activation laid out for `npad` tokens
    /// (the same padding its prep used; multiple of the chosen token tile).
    pub fn opMatmulQuantMmqPipePreppedAt(self: *Backend, dt: dtypes.DType, y: DeviceBuffer, m: usize, npad: usize, w_bytes: []const u8, rows: usize, cols: usize) Error!void {
        std.debug.assert(mmqPipeSupported(dt, rows, cols));
        const narrow = rows <= 512 and (dt == .q4_k or dt == .q5_k) and !envSet("TP_MMQ_NOTILE16");
        const q6_bm: usize = if (dt == .q6_k) 64 else 128;
        const q4_bm: usize = if (dt == .q4_k and narrow) 64 else 128;
        const q5_bm: usize = if (dt == .q5_k and narrow) 64 else 128;
        const base_tile: usize = if (narrow) 16 else if (npad % mmq_pipe_tile == 0) mmq_pipe_tile else mmq_pipe_tile96;
        // Choose a smaller 64-token tile when it fills the SM wave better: a
        // block's work scales with the token width, so compare the ceiling of
        // blocks-per-SM times the tile width. Ties keep the wider tile (less
        // staging for the same work).
        var tile: usize = base_tile;
        if (!narrow and rows > 512 and npad % 64 == 0 and (dt == .q4_k or dt == .q5_k)) {
            const bm: usize = switch (dt) {
                .q4_k => q4_bm,
                .q5_k => q5_bm,
                .q6_k => q6_bm,
                else => unreachable,
            };
            const sms: usize = @intCast(self.ctx.sm_count);
            const cost_base = ((npad / base_tile) * (rows / bm) + sms - 1) / sms * base_tile;
            const cost64 = ((npad / 64) * (rows / bm) + sms - 1) / sms * 64;
            if (cost64 < cost_base) tile = 64;
        }
        if (std.c.getenv("TP_MMQ_DEBUG") != null) std.debug.print("[mmq] dt={t} m={d} npad={d} tile={d}\n", .{ dt, m, npad, tile });
        std.debug.assert(npad % tile == 0 and rows % mmq_pipe_tile == 0);
        if (tile == mmq_pipe_tile96) std.debug.assert(mmqPipeTile96Supported(dt));
        std.debug.assert(self.q8_act.size >= npad * cols / 32 * 8 + npad * cols);
        self.ptic();
        defer self.ptoc(.matmul);
        const w_db = try self.cachedWeight(w_bytes);
        const q6_w8 = false;
        const f = switch (dt) {
            .q5_k => try self.mmqPipeFnTile(.q5_k, tile, q5_bm),
            .iq4_xs => try self.mmqPipeFnTile(.iq4_xs, tile, 128),
            .q4_k => try self.mmqPipeFnTile(.q4_k, tile, q4_bm),
            .q6_k => try self.mmqPipe6Fn(tile, q6_bm, q6_w8),
            .q1_0 => try self.mmqPipe1Fn(),
            .q8_0 => try self.mmqPipe8Fn(),
            .q2_0_g64, .q2_0_g128 => try self.mmqPipe2Fn(dt),
            else => unreachable,
        };
        var pw = w_db.ptr();
        var px = self.q8_act.ptr();
        var py = y.ptr();
        var prows: u32 = @intCast(rows);
        var pcols: u32 = @intCast(cols);
        var pn: u32 = @intCast(npad);
        var pscale: f32 = 1.0;
        var pnsig: f32 = self.weight_noise.sigma();
        var pnseq: u32 = self.noiseKey(w_bytes);
        var params = [_]?*anyopaque{
            @ptrCast(&pw),     @ptrCast(&px),    @ptrCast(&py),
            @ptrCast(&prows),  @ptrCast(&pcols), @ptrCast(&pn),
            @ptrCast(&pscale), @ptrCast(&pnsig), @ptrCast(&pnseq),
        };
        const block_threads: u32 = if (dt == .q6_k and q6_w8) 256 else 128;
        const kquant = dt == .q4_k or dt == .q5_k or dt == .iq4_xs;
        const split_capable = kquant or dt == .q6_k;
        const pipe_q4 = dt == .q4_k and (tile == mmq_pipe_tile96 or tile == 16 or tile == 64) and std.c.getenv("TP_MMQ_SYNC") == null;
        const kq_bm: usize = if (dt == .q4_k) q4_bm else if (dt == .q5_k) q5_bm else 128;
        const row_tile: usize = if (kquant and kq_bm == 64) 64 else if (kquant) mmq_pipe_rows else if (dt == .q6_k) q6_bm else mmq_pipe_tile;
        const sh_bytes: u32 = if (pipe_q4) @intCast(kernels.mmqPipeQ4KPipeShared(tile, q4_bm)) else 0;
        if (split_capable) {
            const nslab = cols / mmqPipeKstep(dt);
            const blocks = (npad / tile) * (rows / row_tile);
            var splits: usize = 1;
            if (std.c.getenv("TP_MMQ_NO_SPLIT") == null) {
                if (dt == .q6_k) {
                    // Spread the blocks evenly over the SMs when the grid is small:
                    // pick the split count minimizing ceil(blocks*splits/sm_count)/splits.
                    // Splitting K costs an extra output plane per split, so large grids
                    // cap the candidate count.
                    const sms: usize = @intCast(self.ctx.sm_count);
                    const max_splits = if (blocks * 2 <= sms)
                        @min(nslab, @max(2, sms / blocks))
                    else
                        @min(nslab, 4);
                    if (rows > 512) {
                        splits = 1;
                    } else {
                        var best_score: f64 = @as(f64, @floatFromInt((blocks + sms - 1) / sms));
                        var sp: usize = 2;
                        while (sp <= max_splits) : (sp += 1) {
                            const bps = (blocks * sp + sms - 1) / sms;
                            const score = @as(f64, @floatFromInt(bps)) / @as(f64, @floatFromInt(sp));
                            if (score < best_score - 1e-9) {
                                best_score = score;
                                splits = sp;
                            }
                        }
                        if (splits < 2) splits = 1;
                    }
                } else if (std.c.getenv("TP_MMQ_SPLIT") != null and blocks < @as(usize, @intCast(self.ctx.sm_count)) * 2) {
                    const want = @as(usize, @intCast(self.ctx.sm_count)) * 2 / blocks;
                    splits = @min(want, nslab);
                    if (splits < 2) splits = 1;
                }
            }
            var py_target = py;
            if (splits > 1) {
                try self.ensureDeviceBuffer(&self.mmq_partial, splits * npad * rows * 4);
                py_target = self.mmq_partial.ptr();
            }
            var psplits: u32 = @intCast(splits);
            var params10 = [_]?*anyopaque{
                @ptrCast(&pw),     @ptrCast(&px),    @ptrCast(&py_target),
                @ptrCast(&prows),  @ptrCast(&pcols), @ptrCast(&pn),
                @ptrCast(&pscale), @ptrCast(&pnsig), @ptrCast(&pnseq),
                @ptrCast(&psplits),
            };
            self.ctx.launch(f, .{ @intCast(npad / tile), @intCast(rows / row_tile), @intCast(splits) }, .{ block_threads, 1, 1 }, sh_bytes, &params10) catch return error.CudaError;
            if (splits > 1) try self.opMmqSplitSum(y, self.mmq_partial, npad * rows, splits);
        } else {
            self.ctx.launch(f, .{ @intCast(npad / tile), @intCast(rows / row_tile), 1 }, .{ block_threads, 1, 1 }, 0, &params) catch return error.CudaError;
        }
    }

    pub fn opMmqQ6Experts(self: *Backend, y: DeviceBuffer, x: DeviceBuffer, first: []const u8, expert_count: usize, groups_d: DeviceBuffer, rows: usize, cols: usize, packed_rows: usize, groups: usize) Error!void {
        const all = first.ptr[0 .. first.len * expert_count];
        const w_db = try self.cachedWeight(all);
        try self.opMmqQ6ExpertsDev(y, x, w_db, groups_d, rows, cols, packed_rows, groups);
    }

    /// `opMmqQ6Experts` on an already-resident expert group (e.g. a staging buffer).
    pub fn opMmqQ6ExpertsDev(self: *Backend, y: DeviceBuffer, x: DeviceBuffer, w_db: DeviceBuffer, groups_d: DeviceBuffer, rows: usize, cols: usize, packed_rows: usize, groups: usize) Error!void {
        std.debug.assert(rows % 128 == 0 and cols % 256 == 0 and packed_rows == groups * 32);
        try self.opGemvQuantizeX(x, packed_rows * cols);
        self.ptic();
        defer self.ptoc(.matmul);
        const f = try self.mmqPipe6ExpertFn();
        var pw = w_db.ptr();
        var px = self.q8_act.ptr();
        var py = y.ptr();
        var pg = groups_d.ptr();
        var prows: u32 = @intCast(rows);
        var pcols: u32 = @intCast(cols);
        var pn: u32 = @intCast(packed_rows);
        var pscale: f32 = 1.0;
        var pnsig: f32 = 0;
        var pnseq: u32 = 0;
        var params = [_]?*anyopaque{
            @ptrCast(&pw),    @ptrCast(&px),    @ptrCast(&py), @ptrCast(&pg),
            @ptrCast(&prows), @ptrCast(&pcols), @ptrCast(&pn), @ptrCast(&pscale),
            @ptrCast(&pnsig), @ptrCast(&pnseq),
        };
        self.ctx.launch(f, .{ @intCast(groups), @intCast(rows / 128), 1 }, .{ 128, 1, 1 }, 0, &params) catch return error.CudaError;
    }

    /// Whether `opMatmulQuantMmq` has a kernel for this shape/dtype. The caller
    /// falls back to `opMatmulQuant` when false.
    pub fn mmqSupported(dt: dtypes.DType, rows: usize, cols: usize) bool {
        return dt == .q4_k and cols % 256 == 0 and rows % mmq_tile_rows == 0;
    }

    /// MMQ: y[m][rows] f32 = W(q4_k)[rows][cols] @ x[m][cols], computed on the s8
    /// tensor cores straight from the packed nibbles, no f16 weight expansion in
    /// global memory (see the MMQ block comment in kernels.zig). `x` is f32 and is
    /// quantized to q8_1 here; that quantize is per-activation, so a caller doing
    /// several weights against the same x can hoist it (this op re-quantizes).
    ///
    /// NOT bit-identical to `opMatmulQuant`: the activations go through int8, so
    /// results differ within q8_1's quantization error (the same tradeoff the
    /// decode-path dp4a GEMVs already make).
    pub fn opMatmulQuantMmq(self: *Backend, dt: dtypes.DType, y: DeviceBuffer, x: DeviceBuffer, m: usize, w_bytes: []const u8, rows: usize, cols: usize) Error!void {
        std.debug.assert(mmqSupported(dt, rows, cols));
        try self.opGemvQuantizeX(x, m * cols);
        self.ptic();
        defer self.ptoc(.matmul);
        const w_db = try self.cachedWeight(w_bytes);
        const f = try self.mmqQ4kFn();
        var pw = w_db.ptr();
        var px = self.q8_act.ptr();
        var py = y.ptr();
        var prows: u32 = @intCast(rows);
        var pcols: u32 = @intCast(cols);
        var pn: u32 = @intCast(m);
        var pscale: f32 = 1.0;
        var pnsig: f32 = self.weight_noise.sigma();
        var pnseq: u32 = self.noiseKey(w_bytes);
        var params = [_]?*anyopaque{
            @ptrCast(&pw),     @ptrCast(&px),    @ptrCast(&py),
            @ptrCast(&prows),  @ptrCast(&pcols), @ptrCast(&pn),
            @ptrCast(&pscale), @ptrCast(&pnsig), @ptrCast(&pnseq),
        };
        const gx: u32 = @intCast((m + mmq_tile_n - 1) / mmq_tile_n);
        const gy: u32 = @intCast(rows / mmq_tile_rows);
        self.ctx.launch(f, .{ gx, gy, 1 }, .{ 32 * mmq_warps, 1, 1 }, 0, &params) catch return error.CudaError;
    }

    /// Block-quant GEMM (prefill): dequant the weight to the shared f16 scratch,
    /// convert/pad the activations, run the f16 tensor-core GEMM. rows,cols must
    /// be multiples of 128,32.
    pub fn opMatmulQuant(self: *Backend, dt: dtypes.DType, y: DeviceBuffer, x: DeviceBuffer, m: usize, w_bytes: []const u8, rows: usize, cols: usize) Error!void {
        const w_db = try self.cachedWeight(w_bytes);
        try self.opMatmulQuantDev(dt, y, x, m, w_db, rows, cols);
    }

    /// `opMatmulQuant` on an already-resident weight (e.g. one expert of a
    /// staged group).
    pub fn opMatmulQuantDev(self: *Backend, dt: dtypes.DType, y: DeviceBuffer, x: DeviceBuffer, m: usize, w_db: DeviceBuffer, rows: usize, cols: usize) Error!void {
        const mpad = std.mem.alignForward(usize, m, 128);
        const w16 = try self.opDequantF16(dt, w_db, rows * cols);
        const a16 = try self.opActF16(x, m, mpad, cols);
        try self.opGemmF16Dev(y, w16, a16, rows, mpad, cols);
    }

    /// Dequantize `elems` block-quant weights (one matrix, or a contiguous group
    /// of them) into the shared f16 weight scratch and return it. An f16 weight
    /// is returned as is. The scratch is one buffer: the view is valid until the
    /// next dequant.
    pub fn opDequantF16(self: *Backend, dt: dtypes.DType, w_db: DeviceBuffer, elems: usize) Error!DeviceBuffer {
        if (dt == .f16) return w_db;
        self.ptic();
        defer self.ptoc(.dequant);
        try self.ensureDeviceBuffer(&self.fp8_w16, elems * 2);
        const u = [7]u32{ @intCast(elems), 0, 0, 0, 0, 0, 0 };
        const tbl = try self.iqTable(dt);
        switch (dt) {
            inline else => |t| if (comptime !t.isBlockQuant()) return error.UnsupportedDtype else try self.dualPairs("dequant_" ++ @tagName(t) ++ "_f16", w_db, self.fp8_w16, tbl, null, u, .{ 0, 0 }, elems),
        }
        return self.fp8_w16;
    }

    /// `opDequantF16`'s bf16 twin (`elt.bf16Twin`), same scratch and lifetime rule.
    pub fn opDequantBf16(self: *Backend, dt: dtypes.DType, w_db: DeviceBuffer, elems: usize) Error!DeviceBuffer {
        if (dt == .bf16) return w_db;
        self.ptic();
        defer self.ptoc(.dequant);
        try self.ensureDeviceBuffer(&self.fp8_w16, elems * 2);
        const u = [7]u32{ @intCast(elems), 0, 0, 0, 0, 0, 0 };
        const tbl = try self.iqTable(dt);
        switch (dt) {
            inline else => |t| if (comptime !t.isBlockQuant()) return error.UnsupportedDtype else try self.dualPairs("dequant_" ++ @tagName(t) ++ "_bf16", w_db, self.fp8_w16, tbl, null, u, .{ 0, 0 }, elems),
        }
        return self.fp8_w16;
    }

    /// `opMatmulQuant` with bf16 operands: the weight dequantizes to bf16, the activation
    /// converts to bf16, the bf16 tensor cores run. The diffusion trunks take this and
    /// not the f16 form because Z-Image's activations pass f16's 65504 ceiling, which
    /// renders solid white with no error; bf16 has f32's range. Same speed on Ampere.
    ///
    /// ⚠️ Writes exactly `m` rows of `y`, unlike `opMatmulQuant`, which writes
    /// `align(m, 128)` and so requires every caller to have padded. This is the route a
    /// block quant falls back to when nothing faster fits its shape, so it is the one
    /// that must place no shape requirement on the caller at all: Z-Image pads its
    /// sequence to 32, and the padded write ran off its workspace into
    /// `CUDA_ERROR_ILLEGAL_ADDRESS` and a solid white render.
    ///
    /// `bias` is a zero vector of at least `rows` entries from a STABLE full-width array
    /// the caller owns, used only by the hand-PTX arm's compaction. NOT `Backend.zeroBias`,
    /// which reallocates on growth: `cachedWeight` keys on the host pointer, so a moved
    /// one leaves a device buffer registered against a freed address (see `opMatmulNvfp4`).
    pub fn opMatmulQuantBf16(self: *Backend, dt: dtypes.DType, y: DeviceBuffer, x: DeviceBuffer, m: usize, w_bytes: []const u8, rows: usize, cols: usize, bias: []const f32) Error!void {
        const w_db = try self.cachedWeight(w_bytes);
        try self.gemmBf16X(y, x, m, try self.opDequantBf16(dt, w_db, rows * cols), rows, cols, bias);
    }

    /// Rows a staged bf16 activation carries: cuBLASLt takes `m` as is, the hand-PTX
    /// `hgemm` runs whole 128-row tiles.
    fn bf16Rows(self: *const Backend, m: usize) usize {
        return if (self.kernels == .libs) m else std.mem.alignForward(usize, m, 128);
    }

    /// `y[m][rows] f32 = x @ w16ᵀ` for an f32 `x` and a bf16 weight already on the
    /// device: `x` converts to bf16 in the shared activation scratch first. Writes
    /// exactly `m` rows of `y`; see `opMatmulQuantBf16` for `bias`.
    fn gemmBf16X(self: *Backend, y: DeviceBuffer, x: DeviceBuffer, m: usize, w16: DeviceBuffer, rows: usize, cols: usize, bias: []const f32) Error!void {
        std.debug.assert(bias.len >= rows);
        // cuBLASLt takes an arbitrary `m` and writes exactly `m` rows; the hand-PTX
        // `hgemm` dispatches `grid.y = mpad/128` and each block stores a whole 128x128 C
        // tile, so it stages into `conv_c` and compacts, exactly as `opMatmulNvfp4` does.
        const mrun = self.bf16Rows(m);
        {
            self.ptic();
            defer self.ptoc(.elt);
            try self.ensureDeviceBuffer(&self.fp8_a16, mrun * cols * 2);
            try self.pad2d("pad_bf16", x, self.fp8_a16, mrun * cols, cols, m, cols, 1.0);
        }
        if (self.kernels == .libs) {
            const b_db = try self.cachedWeight(std.mem.sliceAsBytes(bias));
            self.ptic();
            defer self.ptoc(.matmul);
            return self.ltMatmulBf16Bias(y, w16, self.fp8_a16, rows, m, cols, b_db.ptr());
        }
        const b_db = try self.cachedWeight(std.mem.sliceAsBytes(bias));
        if (rows % 128 != 0) {
            self.ptic();
            defer self.ptoc(.matmul);
            return self.hgemmPadN(try self.hgemmBf16Fn(), self.fp8_a16, w16, y, m, mrun, rows, cols, b_db);
        }
        try self.ensureDeviceBuffer(&self.conv_c, mrun * rows * 4);
        {
            self.ptic();
            defer self.ptoc(.matmul);
            const f_hg = try self.hgemmBf16Fn();
            try self.launchHgemm(f_hg, self.fp8_a16, w16, self.conv_c, mrun, rows, cols);
        }
        try self.dualElems("bias_compact", self.conv_c, b_db, null, y, .{ @intCast(m * rows), @intCast(rows), @intCast(rows), 0, 0, 0, 0 }, .{ 1.0, 0 }, m * rows);
    }

    // ---- weight-only integer convrot GEMM (int8, int4, W4A8 as bf16) ----------

    /// An integer convrot weight times its per-row scale, rotated BACK into the
    /// checkpoint's basis, as bf16 in the shared dequant scratch (`opDequantBf16`'s,
    /// same lifetime rule). `bits` is 8 for int8 and W4A8's int8 decode, 4 for int4.
    ///
    /// The rotation goes on the weight and not the activation, though both are exact:
    /// a rotated activation carries the outlier channel's magnitude into every value
    /// of its group, and bf16's relative rounding then costs every channel of it.
    fn intRowBf16(self: *Backend, w_db: DeviceBuffer, s_db: DeviceBuffer, rows: usize, cols: usize, comptime bits: u32, rotate: bool) Error!DeviceBuffer {
        return self.intRow16(w_db, s_db, rows, cols, bits, rotate, false);
    }

    /// `intRowBf16`, as f16 (`half`) or bf16.
    fn intRow16(self: *Backend, w_db: DeviceBuffer, s_db: DeviceBuffer, rows: usize, cols: usize, comptime bits: u32, rotate: bool, comptime half: bool) Error!DeviceBuffer {
        const w = if (half) "f16" else "bf16";
        self.ptic();
        defer self.ptoc(.dequant);
        try self.ensureDeviceBuffer(&self.fp8_w16, rows * cols * 2);
        if (!rotate) {
            std.debug.assert(bits == 8 and cols % 4 == 0);
            const n = rows * cols / 4;
            try self.dualElems("dequant_i8row_" ++ w, w_db, self.fp8_w16, s_db, null, .{ @intCast(n), @intCast(cols), 0, 0, 0, 0, 0 }, .{ 0, 0 }, n);
            return self.fp8_w16;
        }
        // Whole groups per lane set, which the kernel's shuffles rely on.
        std.debug.assert(cols % 256 == 0);
        const n = rows * cols / 16;
        try self.dualElems((if (bits == 8) "i8row_rot_" else "i4row_rot_") ++ w, w_db, self.fp8_w16, s_db, null, .{ @intCast(n), @intCast(cols), 0, 0, 0, 0, 0 }, .{ 0, 0 }, n);
        return self.fp8_w16;
    }

    /// An integer convrot weight times its per-row scale, rotation undone, as f32 in its
    /// own scratch: the W8A32 / W4A32 weight-only GEMM's operand.
    fn intRowF32(self: *Backend, w_db: DeviceBuffer, s_db: DeviceBuffer, rows: usize, cols: usize, comptime bits: u32, rotate: bool) Error!DeviceBuffer {
        self.ptic();
        defer self.ptoc(.dequant);
        try self.ensureDeviceBuffer(&self.wo_w32, rows * cols * 4);
        if (!rotate) {
            std.debug.assert(bits == 8 and cols % 4 == 0);
            const n = rows * cols / 4;
            try self.dualElems("dequant_i8row_f32", w_db, self.wo_w32, s_db, null, .{ @intCast(n), @intCast(cols), 0, 0, 0, 0, 0 }, .{ 0, 0 }, n);
            return self.wo_w32;
        }
        std.debug.assert(cols % 256 == 0);
        const n = rows * cols / 16;
        try self.dualElems(if (bits == 8) "i8row_rot_f32" else "i4row_rot_f32", w_db, self.wo_w32, s_db, null, .{ @intCast(n), @intCast(cols), 0, 0, 0, 0, 0 }, .{ 0, 0 }, n);
        return self.wo_w32;
    }

    /// `y[m][rows] = x[m][cols] @ w32ᵀ + bias` in true f32: cuBLASLt's FFMA GEMM where it
    /// runs, the f32 kernel otherwise.
    /// `y[m][rows] = x @ w32ᵀ` in true f32 over a device weight, on either arm.
    pub fn gemmF32Dev(self: *Backend, y: DeviceBuffer, x: DeviceBuffer, m: usize, w32: DeviceBuffer, rows: usize, cols: usize, bias: ?[]const f32) Error!void {
        self.opMatmulF32LtDev(y, x, m, w32, rows, cols, bias) catch |err| switch (err) {
            error.UnsupportedKernelArm => return self.opMatmulDev(y, 0, x, 0, m, w32, rows, cols, 1.0, bias),
            else => return err,
        };
    }

    /// int8 convrot linear, weight-only in f32 (W8A32).
    pub fn opI8GemmWoF32(self: *Backend, y: DeviceBuffer, x: DeviceBuffer, m: usize, w_bytes: []const u8, row_scale: []const f32, rows: usize, cols: usize, rotate: bool, bias: ?[]const f32) Error!void {
        const w_db = try self.cachedWeight(w_bytes);
        const s_db = try self.cachedWeight(std.mem.sliceAsBytes(row_scale));
        try self.gemmF32Dev(y, x, m, try self.intRowF32(w_db, s_db, rows, cols, 8, rotate), rows, cols, bias);
    }

    /// int4 convrot linear, weight-only in f32 (W4A32).
    pub fn opI4GemmWoF32(self: *Backend, y: DeviceBuffer, x: DeviceBuffer, m: usize, w_bytes: []const u8, row_scale: []const f32, rows: usize, cols: usize, bias: ?[]const f32) Error!void {
        const w_db = try self.cachedWeight(w_bytes);
        const s_db = try self.cachedWeight(std.mem.sliceAsBytes(row_scale));
        try self.gemmF32Dev(y, x, m, try self.intRowF32(w_db, s_db, rows, cols, 4, true), rows, cols, bias);
    }

    /// A packed W4A8 weight, weight-only in f32: its int8 decode, then the f32 expansion.
    pub fn opW4A8GemmWoF32(self: *Backend, y: DeviceBuffer, x: DeviceBuffer, m: usize, packed_bytes: []const u8, s_rel: []const u8, levels: []const u8, row_scale: []const f32, rows: usize, cols: usize, group_size: usize, rotate: bool, bias: ?[]const f32) Error!void {
        const q = try self.w4a8ToI8(packed_bytes, s_rel, levels, rows, cols, group_size);
        const s_db = try self.cachedWeight(std.mem.sliceAsBytes(row_scale));
        try self.gemmF32Dev(y, x, m, try self.intRowF32(q, s_db, rows, cols, 8, rotate), rows, cols, bias);
    }

    /// The W·A32 scratch for one `[rows][cols]` linear.
    pub fn reserveWo32(self: *Backend, rows: usize, cols: usize) Error!void {
        try self.ensureDeviceBuffer(&self.wo_w32, rows * cols * 4);
    }

    /// Grow the weight-only scratches for one `[rows][cols]` linear over `m` rows (0:
    /// the weight side only), so a caller presizing over its linears reaches the
    /// high-water mark up front.
    pub fn reserveWo(self: *Backend, rows: usize, cols: usize, m: usize) Error!void {
        try self.ensureDeviceBuffer(&self.fp8_w16, rows * cols * 2);
        if (m != 0) try self.ensureDeviceBuffer(&self.fp8_a16, self.bf16Rows(m) * cols * 2);
    }

    /// int8 convrot linear over ONE f32 activation row: the row rotated into the weight's
    /// basis, then a GEMV over the int8 rows as stored. Reads the weight once at int8
    /// width, where the weight-only GEMMs expand all of it to 16 or 32 bits per call.
    pub fn opI8Gemv(self: *Backend, y: DeviceBuffer, x: DeviceBuffer, w_bytes: []const u8, row_scale: []const f32, rows: usize, cols: usize, rotate: bool) Error!void {
        std.debug.assert(cols % @as(usize, if (rotate) 256 else 16) == 0);
        const w_db = try self.cachedWeight(w_bytes);
        const s_db = try self.cachedWeight(std.mem.sliceAsBytes(row_scale));
        var xa = x;
        if (rotate) {
            self.ptic();
            try self.ensureDeviceBuffer(&self.rot_act, cols * 4);
            const n = cols / 16;
            try self.dualElems("act_rot_f32", x, self.rot_act, null, null, .{ @intCast(n), 0, 0, 0, 0, 0, 0 }, .{ 0, 0 }, n);
            self.ptoc(.elt);
            xa = self.rot_act;
        }
        self.ptic();
        defer self.ptoc(.matmul);
        try self.dualRows("gemv_i8row", w_db, xa, y, s_db, .{ @intCast(rows), @intCast(cols), 0, 0, 0, 0, 0 }, .{ 0, 0 }, (rows + 1) / 2);
    }

    /// int8 convrot linear, weight-only: the weight expands to bf16 per GEMM and stays
    /// packed in the cache; `x` is the f32 activation, never quantized.
    pub fn opI8GemmWo(self: *Backend, y: DeviceBuffer, x: DeviceBuffer, m: usize, w_bytes: []const u8, row_scale: []const f32, rows: usize, cols: usize, rotate: bool, bias: []const f32) Error!void {
        const w_db = try self.cachedWeight(w_bytes);
        const s_db = try self.cachedWeight(std.mem.sliceAsBytes(row_scale));
        try self.gemmBf16X(y, x, m, try self.intRowBf16(w_db, s_db, rows, cols, 8, rotate), rows, cols, bias);
    }

    /// `opI8GemmWo` for a packed W4A8 weight: its int8 decode, then the same expansion.
    pub fn opW4A8GemmWo(self: *Backend, y: DeviceBuffer, x: DeviceBuffer, m: usize, packed_bytes: []const u8, s_rel: []const u8, levels: []const u8, row_scale: []const f32, rows: usize, cols: usize, group_size: usize, rotate: bool, bias: []const f32) Error!void {
        const q = try self.w4a8ToI8(packed_bytes, s_rel, levels, rows, cols, group_size);
        const s_db = try self.cachedWeight(std.mem.sliceAsBytes(row_scale));
        try self.gemmBf16X(y, x, m, try self.intRowBf16(q, s_db, rows, cols, 8, rotate), rows, cols, bias);
    }

    /// The f16 twins of the three weight-only GEMMs: the weight expands to f16 and runs
    /// the f16 GEMM against an f16 activation (`opConvF16W`), three more mantissa bits
    /// than bf16 for an activation that fits f16's range. What a one-shot tower wants.
    pub fn opI8GemmWoF16(self: *Backend, y: DeviceBuffer, x: DeviceBuffer, m: usize, w_bytes: []const u8, row_scale: []const f32, rows: usize, cols: usize, rotate: bool, bias: []const f32) Error!void {
        const w_db = try self.cachedWeight(w_bytes);
        const s_db = try self.cachedWeight(std.mem.sliceAsBytes(row_scale));
        try self.opConvF16W(y, 0, x, m, try self.intRow16(w_db, s_db, rows, cols, 8, rotate, true), rows, cols, bias, 1.0);
    }

    pub fn opW4A8GemmWoF16(self: *Backend, y: DeviceBuffer, x: DeviceBuffer, m: usize, packed_bytes: []const u8, s_rel: []const u8, levels: []const u8, row_scale: []const f32, rows: usize, cols: usize, group_size: usize, rotate: bool, bias: []const f32) Error!void {
        const q = try self.w4a8ToI8(packed_bytes, s_rel, levels, rows, cols, group_size);
        const s_db = try self.cachedWeight(std.mem.sliceAsBytes(row_scale));
        try self.opConvF16W(y, 0, x, m, try self.intRow16(q, s_db, rows, cols, 8, rotate, true), rows, cols, bias, 1.0);
    }

    pub fn opI4GemmWoF16(self: *Backend, y: DeviceBuffer, x: DeviceBuffer, m: usize, w_bytes: []const u8, row_scale: []const f32, rows: usize, cols: usize, bias: []const f32) Error!void {
        const w_db = try self.cachedWeight(w_bytes);
        const s_db = try self.cachedWeight(std.mem.sliceAsBytes(row_scale));
        try self.opConvF16W(y, 0, x, m, try self.intRow16(w_db, s_db, rows, cols, 4, true, true), rows, cols, bias, 1.0);
    }

    /// `opI8GemmWo` for an int4 convrot weight, nibble-packed `[rows][cols/2]`.
    pub fn opI4GemmWo(self: *Backend, y: DeviceBuffer, x: DeviceBuffer, m: usize, w_bytes: []const u8, row_scale: []const f32, rows: usize, cols: usize, bias: []const f32) Error!void {
        const w_db = try self.cachedWeight(w_bytes);
        const s_db = try self.cachedWeight(std.mem.sliceAsBytes(row_scale));
        try self.gemmBf16X(y, x, m, try self.intRowBf16(w_db, s_db, rows, cols, 4, true), rows, cols, bias);
    }

    /// Convert `m` rows of f32 activations to f16 in the shared activation
    /// scratch, zero-filling rows m..mpad, and return it. Same lifetime rule as
    /// `opDequantF16`.
    pub fn opActF16(self: *Backend, x: DeviceBuffer, m: usize, mpad: usize, cols: usize) Error!DeviceBuffer {
        std.debug.assert(mpad >= m);
        self.ptic();
        defer self.ptoc(.elt);
        try self.ensureDeviceBuffer(&self.fp8_a16, mpad * cols * 2);
        try self.cvtF32ToH16(x, self.fp8_a16, mpad * cols, m * cols);
        return self.fp8_a16;
    }

    /// y[mpad][rows] f32 = W16[rows][cols] @ A16[mpad][cols]; `mpad` must be a
    /// multiple of 128 and both operands resident f16.
    pub fn opGemmF16Dev(self: *Backend, y: DeviceBuffer, w16: DeviceBuffer, a16: DeviceBuffer, rows: usize, mpad: usize, cols: usize) Error!void {
        self.hold(w16);
        defer self.unhold();
        std.debug.assert(mpad % 128 == 0);
        self.ptic();
        defer self.ptoc(.matmul);
        if (self.kernels == .libs) {
            try self.ltMatmulF16(y, w16, a16, rows, mpad, cols);
        } else {
            const f_hg = try self.hgemmFn();
            if (rows % 128 != 0) return self.hgemmPadN(f_hg, a16, w16, y, mpad, mpad, rows, cols, null);
            try self.launchHgemm(f_hg, a16, w16, y, mpad, rows, cols);
        }
    }

    /// Grow the shared dequant scratches up front so the expert cache is planned
    /// around them rather than evicted by their first growth.
    pub fn reserveDequantScratch(self: *Backend, w16_bytes: u64, a16_bytes: u64) Error!void {
        try self.ensureDeviceBuffer(&self.fp8_w16, w16_bytes);
        try self.ensureDeviceBuffer(&self.fp8_a16, a16_bytes);
    }

    /// bf16 GEMV (tied LM head): y[rows] f32 = scale * (W bf16 [rows][cols] @ x).
    pub fn opGemvBf16(self: *Backend, y: DeviceBuffer, x: DeviceBuffer, w_bytes: []const u8, scale: f32, rows: usize, cols: usize) Error!void {
        self.ptic();
        defer self.ptoc(.matmul);
        std.debug.assert(cols % 2 == 0);
        const w_db = try self.cachedWeight(w_bytes);
        const f = try self.eltFn(elt.gemv_bf16_ptx, "gemv_bf16");
        try self.rowLaunch(f, w_db, x, y, null, .{ @intCast(rows), @intCast(cols), 0, 0, 0, 0 }, .{ scale, 0 }, rows);
    }

    /// f16 GEMV (small high-precision weights some GGUF quants keep at f16,
    /// e.g. Unsloth ssm_alpha/ssm_beta). Same call shape as `opGemvBf16`; the
    /// only difference is the kernel's per-lane f16->f32 decode.
    pub fn opGemvF16(self: *Backend, y: DeviceBuffer, x: DeviceBuffer, w_bytes: []const u8, scale: f32, rows: usize, cols: usize) Error!void {
        self.ptic();
        defer self.ptoc(.matmul);
        std.debug.assert(cols % 2 == 0);
        const w_db = try self.cachedWeight(w_bytes);
        const f = try self.eltFn(elt.gemv_f16_ptx, "gemv_f16");
        try self.rowLaunch(f, w_db, x, y, null, .{ @intCast(rows), @intCast(cols), 0, 0, 0, 0 }, .{ scale, 0 }, rows);
    }

    /// Multi-input bf16 GEMV (speculative-decode LM head): y[i][rows] f32 =
    /// scale * (W @ x_i) for i < n (n <= 4), reading W once for all inputs.
    /// x must have 4 rows of backing store; rows beyond n may be garbage
    /// (their outputs are predicated off).
    pub fn opGemvBf16N(self: *Backend, y: DeviceBuffer, x: DeviceBuffer, w_bytes: []const u8, scale: f32, rows: usize, cols: usize, n: usize) Error!void {
        self.ptic();
        defer self.ptoc(.matmul);
        std.debug.assert(cols % 2 == 0 and rows % 8 == 0 and n >= 1 and n <= 4);
        const w_db = try self.cachedWeight(w_bytes);
        const f = try self.eltFn(elt.gemv_bf16n_ptx, "gemv_bf16n");
        try self.rowLaunch(f, w_db, x, y, null, .{ @intCast(rows), @intCast(cols), @intCast(n), 0, 0, 0 }, .{ scale, 0 }, rows / 8);
    }

    /// Flash-decoding attention for seq_q consecutive causal queries against
    /// the KV cache (seq_q == 1 is plain decode; > 1 is the speculative
    /// verify batch): a warp per (query, head, KV chunk) in the split pass,
    /// then a merge pass over seq_q*heads rows. Query t sees kv_len0 + t
    /// keys. scratch holds seq_q*heads*nsplit*(hd+4) f32. hd is 128 (4 dims
    /// per lane) or 256 (8 dims per lane, qwen35).
    /// Flash-decode attention. `window` (0 = full causal) enables a sliding
    /// window: query at absolute position p attends only keys in
    /// (p - window, p], Gemma 3 local layers, and any future SWA arch. The
    /// bound is applied per query (kv_len0 + t), so it works for both a single
    /// decode row and a batched prefill.
    /// `ring` (> 0) enables sliding-window ring addressing:
    /// KV storage row = pos % ring (gemma3/gemma4/muse-glimmer LOCAL layers, whose
    /// caches hold only `ring` rows). 0 = linear addressing. The hd=128 kernels
    /// carry the ring modulus in the high half of u5.
    pub fn opAttnDecode(self: *Backend, q: DeviceBuffer, k: DeviceBuffer, v: DeviceBuffer, out: DeviceBuffer, scratch: DeviceBuffer, kv_len0: usize, seq_q: usize, n_heads: usize, kv_heads: usize, hd: usize, nsplit: usize, scale: f32, window: usize, ring: usize, bidir: bool, kv_fmt: KvFmt) Error!void {
        self.ptic();
        defer self.ptoc(.attn);
        std.debug.assert((hd == 128 or hd == 256 or hd == 512) and seq_q >= 1);
        // Bidirectional image-block prefill (kv_end extended to the whole batch)
        // is only wired into the h256/h512 gemma kernels; text decode never sets
        // it, and the h128 (qwen) kernel is never a gemma image path.
        std.debug.assert(!bidir or hd == 256 or hd == 512);
        const bidir_u: u32 = @intFromBool(bidir);
        const total = seq_q * n_heads * nsplit * 32;
        if (attnSplitGroupOk(hd, kv_fmt, window, ring, bidir, seq_q, n_heads, kv_heads)) {
            // Prefill: share the KV fragment across the query-head group, which cuts
            // L2->SM traffic by `group`. That traffic, not arithmetic, is what bounds
            // prefill attention, see `kernels.buildAttnSplitGroup`. Checked FIRST
            // because the model this matters for (qwen3.5) has hd=256.
            const group = n_heads / kv_heads;
            const f_split = try self.attnGroupFn(hd, group, kv_fmt);
            const seq_ring: u32 = @as(u32, @intCast(seq_q)) | (@as(u32, @intCast(ring)) << 16);
            try self.eltLaunch(f_split, q, k, v, scratch, .{ @intCast(kv_len0), @intCast(n_heads), @intCast(kv_heads), @intCast(hd), @intCast(nsplit), seq_ring }, .{ scale, @floatFromInt(window) }, seq_q * kv_heads * nsplit * 32);
        } else if (hd == 256 or hd == 512) {
            // h256 (local, ring) and h512 (gemma4 global, ring=0) share one
            // generated kernel + param layout (u6=ring, u7=bidir), so both take
            // the same bespoke 14-param launch (eltLaunch only passes 6 u32 + 2 f32).
            const f_split = if (hd == 256) try self.eltFn(
                switch (kv_fmt) {
                    .f32 => elt.attn_split_h256_ptx,
                    .f16 => elt.attn_split_h256_f16_ptx,
                    .q8_0 => elt.attn_split_h256_q8_ptx,
                },
                switch (kv_fmt) {
                    .f32 => "attn_split_h256",
                    .f16 => "attn_split_h256_f16",
                    .q8_0 => "attn_split_h256_q8",
                },
            ) else try self.eltFn(
                switch (kv_fmt) {
                    .f32 => elt.attn_split_h512_ptx,
                    .f16 => elt.attn_split_h512_f16_ptx,
                    .q8_0 => elt.attn_split_h512_q8_ptx,
                },
                switch (kv_fmt) {
                    .f32 => "attn_split_h512",
                    .f16 => "attn_split_h512_f16",
                    .q8_0 => "attn_split_h512_q8",
                },
            );
            var p0 = q.ptr();
            var p1 = k.ptr();
            var p2 = v.ptr();
            var p3 = scratch.ptr();
            var uu = [_]u32{ @intCast(kv_len0), @intCast(n_heads), @intCast(kv_heads), @intCast(hd), @intCast(nsplit), @intCast(seq_q), @intCast(ring), bidir_u };
            var ff = [_]f32{ scale, @floatFromInt(window) };
            var params = [_]?*anyopaque{
                @ptrCast(&p0),    @ptrCast(&p1),    @ptrCast(&p2),    @ptrCast(&p3),
                @ptrCast(&uu[0]), @ptrCast(&uu[1]), @ptrCast(&uu[2]), @ptrCast(&uu[3]),
                @ptrCast(&uu[4]), @ptrCast(&uu[5]), @ptrCast(&uu[6]), @ptrCast(&uu[7]),
                @ptrCast(&ff[0]), @ptrCast(&ff[1]),
            };
            const grid: u32 = @intCast((total + 255) / 256);
            self.ctx.launch(f_split, .{ grid, 1, 1 }, .{ 256, 1, 1 }, 0, &params) catch return error.CudaError;
        } else {
            // hd=128 (qwen prefill/decode and Muse Glimmer's local layers): the
            // ring modulus rides in the high half of u5; 0 = linear addressing.
            std.debug.assert(ring < (1 << 16) and seq_q < (1 << 16));
            const f_split = try self.eltFn(
                switch (kv_fmt) {
                    .f32 => elt.attn_split_ptx,
                    .f16 => elt.attn_split_f16_ptx,
                    .q8_0 => elt.attn_split_q8_ptx,
                },
                switch (kv_fmt) {
                    .f32 => "attn_split",
                    .f16 => "attn_split_f16",
                    .q8_0 => "attn_split_q8",
                },
            );
            try self.eltLaunch(f_split, q, k, v, scratch, .{ @intCast(kv_len0), @intCast(n_heads), @intCast(kv_heads), @intCast(hd), @intCast(nsplit), @as(u32, @intCast(seq_q)) | (@as(u32, @intCast(ring)) << 16) }, .{ scale, @floatFromInt(window) }, total);
        }
        const f_merge = try self.eltFn(elt.attn_merge_ptx, "attn_merge");
        try self.eltLaunch(f_merge, scratch, out, null, null, .{ @intCast(seq_q * n_heads), @intCast(hd), @intCast(nsplit), 0, 0, 0 }, .{ 0, 0 }, seq_q * n_heads * hd);
    }

    /// Convert-copy `n` f32 elements from `src` (+`src_off` elements) into the
    /// f16 KV cache at `dst` (+`dst_off` elements): the f16-cache analogue of
    /// `tensorCopy`, converting f32 K/V projections to f16 on store. Offsets are
    /// ELEMENT counts (f16 dst = *2 bytes, f32 src = *4 bytes).
    pub fn opStoreKvF16(self: *Backend, dst: DeviceBuffer, dst_off: usize, src: DeviceBuffer, src_off: usize, n: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        // The shared f32_to_f16 kernel converts idx < u1 and zero-fills the
        // rest; u0 is the thread-guard count. All n elements are valid here.
        const srcb = dbOffset(src, src_off * 4);
        const dstb = dbOffset(dst, dst_off * 2);
        try self.cvtF32ToH16(srcb, dstb, n, n);
    }

    /// Quantize-copy `n` f32 elements (a whole number of 32-element blocks)
    /// from `src` (+`src_off` elements) into the q8_0 KV cache at `dst`
    /// (+`dst_off` elements, block-aligned): the q8_0 analogue of opStoreKvF16.
    /// The kernel runs one thread per block and quantizes with the exact
    /// rounding of the host packQ80 (see elt.f32_to_q8_0_ptx).
    pub fn opStoreKvQ8(self: *Backend, dst: DeviceBuffer, dst_off: usize, src: DeviceBuffer, src_off: usize, n: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        std.debug.assert(n % 32 == 0 and dst_off % 32 == 0 and src_off % 32 == 0);
        const f = try self.eltFn(elt.f32_to_q8_0_ptx, "f32_to_q8_0");
        const srcb = dbOffset(src, src_off * 4);
        const dstb = dbOffset(dst, (dst_off / 32) * 34);
        const blocks = n / 32;
        try self.eltLaunch(f, srcb, dstb, null, null, .{ @intCast(blocks), 0, 0, 0, 0, 0 }, .{ 0, 0 }, blocks);
    }

    /// Partial rotate-half RoPE: rotate the first 2*half dims of
    /// head_dim-wide heads (qwen35: 64 of 256), rows at positions pos0+row.
    pub fn opRopeHalfPart(self: *Backend, qk: DeviceBuffer, freqs: DeviceBuffer, seq: usize, n_heads: usize, half: usize, sin_off: usize, pos0: usize, head_dim: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        const total = seq * n_heads * half;
        try self.dualElems("rope_half_part", qk, null, freqs, null, .{ @intCast(total), @intCast(half), @intCast(sin_off), @intCast(n_heads), @intCast(pos0), @intCast(head_dim), 0 }, .{ 0, 0 }, total);
    }

    /// Interleaved M-RoPE for one row (qwen35 decode with images): the
    /// position per pair comes from the device pos3 buffer (t, h, w) via
    /// ggml's imrope round-robin; equal positions reproduce opRopeHalfPart.
    pub fn opRopeImrope(self: *Backend, qk: DeviceBuffer, pos3: DeviceBuffer, freqs: DeviceBuffer, n_heads: usize, half: usize, sin_off: usize, sections: [3]u32, head_dim: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        const packed_sections = sections[0] | (sections[1] << 8) | (sections[2] << 16);
        const total = n_heads * half;
        try self.dualElems("rope_imrope", qk, pos3, freqs, null, .{ @intCast(total), @intCast(half), @intCast(sin_off), @intCast(n_heads), packed_sections, @intCast(head_dim), 0 }, .{ 0, 0 }, total);
    }

    /// rope_imrope over a batch of rows with per-row position triples
    /// (pos3s: [rows][3] u32 on device).
    pub fn opRopeImropePos(self: *Backend, qk: DeviceBuffer, pos3s: DeviceBuffer, freqs: DeviceBuffer, rows: usize, n_heads: usize, half: usize, sin_off: usize, sections: [3]u32, head_dim: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        const packed_sections = sections[0] | (sections[1] << 8) | (sections[2] << 16);
        const total = rows * n_heads * half;
        try self.dualElems("rope_imrope_pos", qk, pos3s, freqs, null, .{ @intCast(total), @intCast(half), @intCast(sin_off), @intCast(n_heads), packed_sections, @intCast(head_dim), 0 }, .{ 0, 0 }, total);
    }

    /// Classic LayerNorm with weight and bias (ViT ln1/ln2/post_ln):
    /// out = (x - mean)/sqrt(var + eps) * w + b, one block per row, the reduction f32.
    /// w/b are host f32 slices cached device-side by pointer. `x` and `out` at one
    /// dtype, or `x` f32 and `out` 16-bit.
    pub fn opLayerNorm(self: *Backend, x: DeviceBuffer, out: DeviceBuffer, w: []const f32, b: []const f32, rows: usize, dim: usize, eps: f32) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        const w_db = try self.cachedWeight(std.mem.sliceAsBytes(w));
        const b_db = try self.cachedWeight(std.mem.sliceAsBytes(b));
        const u = [7]u32{ @intCast(rows), @intCast(dim), 0, 0, 0, 0, 0 };
        if (out.dt == x.dt) return self.dualRowsAt("layernorm", x.dt, x, out, w_db, b_db, u, .{ eps, 0 }, rows);
        std.debug.assert(x.dt == .f32);
        switch (out.dt) {
            .f32 => unreachable,
            inline else => |d| try self.dualRows("layernorm_f32_" ++ @tagName(d), x, out, w_db, b_db, u, .{ eps, 0 }, rows),
        }
    }

    /// 2-D vision rope over [rows][n_heads][head_dim] q/k: rotation pairs
    /// (p, p+2*half) for p < 2*half, first `half` pairs keyed by the token's
    /// patch row (pos2[t][0]), the rest by its column (pos2[t][1]). Dims
    /// beyond 4*half (head padding) pass through.
    pub fn opRopeVision(self: *Backend, qk: DeviceBuffer, pos2: DeviceBuffer, freqs: DeviceBuffer, rows: usize, n_heads: usize, half: usize, sin_off: usize, head_dim: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        std.debug.assert(4 * half <= head_dim);
        const total = rows * n_heads * 2 * half;
        try self.dualElems("rope_vision", qk, pos2, freqs, null, .{ @intCast(total), @intCast(half), @intCast(sin_off), @intCast(n_heads), @intCast(head_dim), 0, 0 }, .{ 0, 0 }, total);
    }

    /// gemma4v vision 2-D RoPE (neox, per-head-half x/y split). `half` is the
    /// per-span rotation count (head_dim/4); `pos2` is u32[rows*2] (x, y grid
    /// coords per token); `freqs` holds cos then sin at `sin_off`. See the
    /// rope_vision_gemma4 PTX; matches CPU rope.applyRotateHalfPosSpan x2.
    pub fn opRopeVisionGemma4(self: *Backend, qk: DeviceBuffer, pos2: DeviceBuffer, freqs: DeviceBuffer, rows: usize, n_heads: usize, half: usize, sin_off: usize, head_dim: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        std.debug.assert(4 * half <= head_dim);
        const total = rows * n_heads * 2 * half;
        try self.dualElems("rope_vision_gemma4", qk, pos2, freqs, null, .{ @intCast(total), @intCast(half), @intCast(sin_off), @intCast(n_heads), @intCast(head_dim), 0, 0 }, .{ 0, 0 }, total);
    }

    /// Rotate-half RoPE over the span `[off, off + 2*half)` of each head, with one
    /// absolute position per row. Matches CPU `rope.applyRotateHalfPosSpan`.
    pub fn opRopeHalfSpanPos(self: *Backend, qk: DeviceBuffer, positions: DeviceBuffer, freqs: DeviceBuffer, rows: usize, n_heads: usize, half: usize, sin_off: usize, head_dim: usize, off: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        std.debug.assert(off + 2 * half <= head_dim);
        const total = rows * n_heads * half;
        try self.dualElems("rope_half_span_pos", qk, positions, freqs, null, .{ @intCast(total), @intCast(half), @intCast(sin_off), @intCast(n_heads), @intCast(head_dim), @intCast(off), 0 }, .{ 0, 0 }, total);
    }

    /// Interleaved-pair RoPE over the span `[off, off + 2*half)` of each row, with
    /// one position per row. Matches CPU `rope.applyInterleavedPosSpan`.
    pub fn opRopeInterSpanPos(self: *Backend, x: DeviceBuffer, positions: DeviceBuffer, freqs: DeviceBuffer, rows: usize, row_dim: usize, half: usize, sin_off: usize, off: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        std.debug.assert(off + 2 * half <= row_dim);
        const total = rows * half;
        try self.dualElems("rope_inter_span_pos", x, positions, freqs, null, .{ @intCast(total), @intCast(half), @intCast(sin_off), @intCast(row_dim), @intCast(off), 0, 0 }, .{ 0, 0 }, total);
    }

    /// `nn.PixelShuffle(r)` on a channel-last plane: `[h][w][co*r*r] -> [h*r][w*r][co]`.
    pub fn opPixelShuffle(self: *Backend, dst: DeviceBuffer, src: DeviceBuffer, h: usize, w: usize, co: usize, r: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        const total = h * w * co * r * r;
        try self.dualElems("pixel_shuffle", src, dst, null, null, .{ @intCast(total), @intCast(co), @intCast(r), @intCast(w), 0, 0, 0 }, .{ 0, 0 }, total);
    }

    /// Patch matrix of a non-overlapping k x k stride-k convolution over
    /// channel-last `[h][w][ci]`, i.e. a pure gather: no padding is reachable.
    pub fn opIm2colStride(self: *Backend, patch: DeviceBuffer, src: DeviceBuffer, h: usize, w: usize, ci: usize, kk: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        std.debug.assert(h % kk == 0 and w % kk == 0);
        const total = (h / kk) * (w / kk) * kk * kk * ci;
        try self.dualElems("im2col_stride", src, patch, null, null, .{ @intCast(total), @intCast(ci), @intCast(kk), @intCast(w), 0, 0, 0 }, .{ 0, 0 }, total);
    }

    /// Restride per-head slices between packed layouts (ViT: pad 72-dim
    /// heads to 128 for the tensor-core attention, and compact them back).
    /// out[t][h][d < out_hd] = d < in_hd ? in[t*in_stride + in_off + h*in_hd + d] : 0.
    pub fn opHeadPad(self: *Backend, out: DeviceBuffer, in: DeviceBuffer, rows: usize, heads: usize, out_hd: usize, in_hd: usize, in_stride: usize, in_off: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        const total = rows * heads * out_hd;
        try self.dualElems("head_pad", in, out, null, null, .{ @intCast(total), @intCast(out_hd), @intCast(in_hd), @intCast(in_stride), @intCast(in_off), @intCast(heads), 0 }, .{ 0, 0 }, total);
    }

    /// Deinterleave the qwen35 attention q projection into query and gate
    /// ([q(hd) gate(hd)] per 2*hd-wide head slot).
    /// Split a PER-HEAD fused qkv (`[h0 q|h0 k|h0 v|h1 q|...]` per token) into
    /// three planar `[tokens][heads][hd]` buffers. `total` is `tokens*heads*hd`.
    pub fn opDeinterleave3(self: *Backend, src: DeviceBuffer, q: DeviceBuffer, k: DeviceBuffer, v: DeviceBuffer, total: usize, hd: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        try self.dualElems("deinterleave3", src, q, k, v, .{ @intCast(total), @intCast(hd), 0, 0, 0, 0, 0 }, .{ 0, 0 }, total);
    }

    pub fn opDeinterleave2(self: *Backend, qg: DeviceBuffer, q: DeviceBuffer, gate: DeviceBuffer, total: usize, hd: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        try self.dualElems("deinterleave2", qg, null, q, gate, .{ @intCast(total), @intCast(hd), 0, 0, 0, 0, 0 }, .{ 0, 0 }, total);
    }

    /// a[i] *= sigmoid(b[i]), the qwen35 attention output gate.
    pub fn opMulSigmoid(self: *Backend, a: DeviceBuffer, b: DeviceBuffer, total: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        try self.dualElems("sigmoid_mul", a, b, null, null, .{ @intCast(total), 0, 0, 0, 0, 0, 0 }, .{ 0, 0 }, total);
    }

    /// Row-wise L2 normalization in place, x_row /= max(|x_row|, eps)
    /// (ggml_l2_norm; rows of dim <= 256).
    pub fn opL2NormRows(self: *Backend, x: DeviceBuffer, rows: usize, dim: usize, eps: f32) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        try self.dualRows("l2norm_rows", x, null, null, null, .{ @intCast(rows), @intCast(dim), 0, 0, 0, 0, 0 }, .{ eps, 0 }, rows);
    }

    /// `opL2NormRows` over rows that come in GROUPS strided by `group_stride`
    /// elements, normalizing `rows_per_group` consecutive `dim`-wide rows at the
    /// start of each group. For qwen35's batched GDN this normalizes each token's
    /// q/k slice, which is not contiguous across tokens because the v slice sits
    /// between them. `rows` is the total across all groups.
    pub fn opL2NormRowsGrouped(self: *Backend, x: DeviceBuffer, rows: usize, dim: usize, rows_per_group: usize, group_stride: usize, eps: f32) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        std.debug.assert(dim <= 256 and rows_per_group > 0 and rows % rows_per_group == 0);
        try self.dualRows("l2norm_rows_g", x, null, null, null, .{ @intCast(rows), @intCast(dim), @intCast(rows_per_group), @intCast(group_stride), 0, 0, 0 }, .{ eps, 0 }, rows);
    }

    /// One qwen35 causal-conv step (kernel 4, SiLU) over all channels; the
    /// 3-column per-channel state rolls forward.
    pub fn opGdnConvStep(self: *Backend, conv_state: DeviceBuffer, x: DeviceBuffer, conv_w: DeviceBuffer, out: DeviceBuffer, channels: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        try self.dualElems("gdn_conv_step", conv_state, x, conv_w, out, .{ @intCast(channels), 4, 0, 0, 0, 0, 0 }, .{ 0, 0 }, channels);
    }

    /// Batched causal conv + SiLU over a whole prefill chunk: `n` tokens in two
    /// launches instead of `n` (see `dual/elt.zig` gdnConvBatch for why this is
    /// legal, it is a convolution, so tokens are independent given the carried
    /// state). The state roll is a separate launch because every token's threads
    /// read the same incoming state.
    pub fn opGdnConvBatch(self: *Backend, conv_state: DeviceBuffer, x: DeviceBuffer, conv_w: DeviceBuffer, out: DeviceBuffer, channels: usize, n: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        try self.dualElems("gdn_conv_batch", conv_state, x, conv_w, out, .{ @intCast(n * channels), @intCast(channels), @intCast(n), 0, 0, 0, 0 }, .{ 0, 0 }, n * channels);
        try self.dualElems("gdn_conv_state", conv_state, x, null, null, .{ @intCast(channels), @intCast(n), 0, 0, 0, 0, 0 }, .{ 0, 0 }, channels);
    }

    /// Batched delta-net gates: `n` tokens in one launch. `out` is per token
    /// `[decay(heads) | beta(heads)]`, the layout `opGdnDeltaStep` reads.
    ///
    /// `stride` is the row pitch of `alpha` and `beta` in f32 elements, 0 meaning
    /// `heads` (two tight [n][heads] buffers from two GEMVs). A caller that gets
    /// both out of ONE row-padded GEMM passes that GEMM's row width and two views
    /// into its output.
    pub fn opGdnGatesBatch(self: *Backend, alpha: DeviceBuffer, beta: DeviceBuffer, a_dt: DeviceBuffer, out: DeviceBuffer, heads: usize, n: usize, stride: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        try self.dualElems("gdn_gates_batch", alpha, beta, a_dt, out, .{ @intCast(n * heads), @intCast(heads), @intCast(stride), 0, 0, 0, 0 }, .{ 0, 0 }, n * heads);
    }

    fn gdnChunkFn(self: *Backend, d: usize) Error!cu.CUfunction {
        if (self.gdn_chunk_mod != null and self.gdn_chunk_d == d) return self.gdn_chunk_fn;
        if (self.gdn_chunk_mod) |m| m.unload(self.ctx); // a different `d` is a different kernel
        self.gdn_chunk_mod = null;
        const ptx_src = kernels.buildGdnDeltaChunk(self.gpa, d) catch return error.OutOfMemory;
        defer self.gpa.free(ptx_src);
        var mod = self.ctx.loadModule(ptx_src) catch return error.CudaError;
        self.gdn_chunk_fn = mod.getFunction(self.ctx, "gdn_delta_chunk") catch return error.CudaError;
        self.gdn_chunk_mod = mod;
        self.gdn_chunk_d = d;
        return self.gdn_chunk_fn;
    }

    /// Whether the group-shared prefill attention kernel covers this call. Narrow
    /// on purpose: it only implements hd=128 / f32 KV / full causal, and only pays
    /// off when there are several queries AND several heads per kv head. Everything
    /// else keeps the general `attn_split`, which is the honest default, the two
    /// are bit-identical per head, so this predicate is a pure performance choice.
    pub fn attnSplitGroupOk(hd: usize, kv_fmt: KvFmt, window: usize, ring: usize, bidir: bool, seq_q: usize, n_heads: usize, kv_heads: usize) bool {
        _ = kv_fmt; // all three KV formats have a variant now
        _ = window;
        return (hd == 128 or hd == 256) and !bidir and
            seq_q > 1 and seq_q < (1 << 16) and ring < (1 << 16) and kv_heads > 0 and n_heads > kv_heads and n_heads % kv_heads == 0 and
            n_heads / kv_heads <= 16;
    }

    fn attnGroupFn(self: *Backend, hd: usize, group: usize, kv_fmt: KvFmt) Error!cu.CUfunction {
        const key = (hd * 32 + group) * 4 + @backingInt(kv_fmt);
        if (self.attn_g_mod != null and self.attn_g_group == key) return self.attn_g_fn;
        if (self.attn_g_mod) |m| m.unload(self.ctx); // a different group is a different kernel
        self.attn_g_mod = null;
        const ptx_src = kernels.buildAttnSplitGroup(self.gpa, hd, group, kv_fmt) catch return error.OutOfMemory;
        defer self.gpa.free(ptx_src);
        var mod = self.ctx.loadModule(ptx_src) catch return error.CudaError;
        self.attn_g_fn = mod.getFunction(self.ctx, switch (kv_fmt) {
            .f32 => "attn_split_g",
            .f16 => "attn_split_g_f16",
            .q8_0 => "attn_split_g_q8",
        }) catch return error.CudaError;
        self.attn_g_mod = mod;
        self.attn_g_group = key;
        return self.attn_g_fn;
    }

    /// Whole-chunk gated-delta-net recurrence with the state resident in registers
    /// one launch per layer per chunk instead of one per token, and the
    /// `[heads][d][d]` state read/written once instead of `n` times. Bit-identical
    /// to `opGdnDeltaStep`; see `kernels.buildGdnDeltaChunk` for why that matters
    /// and what it constrains.
    ///
    /// `conv_out` is [n][channels] and `gates` [n][2*heads], the batched layouts,
    /// and `o` is [n][heads*d].
    pub fn opGdnDeltaChunk(self: *Backend, state: DeviceBuffer, conv_out: DeviceBuffer, gates: DeviceBuffer, o: DeviceBuffer, heads: usize, d: usize, k_heads: usize, group: usize, n: usize, channels: usize, scale: f32) Error!void {
        self.ptic();
        defer self.ptoc(.attn);
        std.debug.assert(d % 32 == 0 and d <= 256 and n >= 1);
        const f = try self.gdnChunkFn(d);
        var ps = state.ptr();
        var pcv = conv_out.ptr();
        var pg = gates.ptr();
        var po = o.ptr();
        var pheads: u32 = @intCast(heads);
        var pkh: u32 = @intCast(k_heads);
        var pn: u32 = @intCast(n);
        var pch: u32 = @intCast(channels);
        var pgrp: u32 = @intCast(group);
        var pscale = scale;
        var params = [_]?*anyopaque{
            @ptrCast(&ps),     @ptrCast(&pcv), @ptrCast(&pg),   @ptrCast(&po),
            @ptrCast(&pheads), @ptrCast(&pkh), @ptrCast(&pn),   @ptrCast(&pch),
            @ptrCast(&pgrp),   @ptrCast(&pscale),
        };
        self.ctx.launch(f, .{ @intCast(heads), 1, 1 }, .{ @intCast(d), 1, 1 }, 0, &params) catch return error.CudaError;
    }

    /// `opGdnDeltaChunk` through the dual kernel Vulkan runs (`dual/attn.zig`), the same
    /// arithmetic in the same order; for a head dim it was instantiated at (64, 128).
    pub fn opGdnDeltaChunkDual(self: *Backend, state: DeviceBuffer, conv_out: DeviceBuffer, gates: DeviceBuffer, o: DeviceBuffer, heads: usize, d: usize, k_heads: usize, group: usize, n: usize, channels: usize, scale: f32) Error!void {
        self.ptic();
        defer self.ptoc(.attn);
        const u = [7]u32{ @intCast(heads), @intCast(d), @intCast(k_heads), @intCast(n), @intCast(channels), @intCast(group), 0 };
        switch (d) {
            64 => try self.dualElems("gdn_delta_chunk_d64", state, conv_out, gates, o, u, .{ scale, 0 }, heads * d),
            128 => try self.dualElems("gdn_delta_chunk_d128", state, conv_out, gates, o, u, .{ scale, 0 }, heads * d),
            else => unreachable,
        }
    }

    /// `opAttnDecode` (no window, ring or bidirectional block) through the dual kernels
    /// Vulkan runs: `seq_q` queries, query t seeing `kv_len0 + t` keys. `scratch` holds
    /// seq_q * n_heads * nsplit * (hd + 2) f32.
    pub fn opAttnRowsDual(self: *Backend, q: DeviceBuffer, k: DeviceBuffer, v: DeviceBuffer, out: DeviceBuffer, scratch: DeviceBuffer, kv_len0: usize, seq_q: usize, n_heads: usize, kv_heads: usize, hd: usize, nsplit: usize, scale: f32, kv_fmt: KvFmt) Error!void {
        self.ptic();
        defer self.ptoc(.attn);
        // The grouped kernel under the Vulkan arm's rule (`Context.opAttnRows`): one pass
        // of 8 dims a lane, a batch or an f32 decode step.
        const group = n_heads / kv_heads;
        const grouped = n_heads % kv_heads == 0 and hd <= 8 * 32 and (seq_q > 1 or kv_fmt == .f32) and (group == 2 or group == 4 or group == 8);
        const rows = seq_q * (if (grouped) kv_heads else n_heads) * nsplit;
        const u = [7]u32{ @intCast(rows), @intCast(n_heads), @intCast(kv_heads), @intCast(hd), @intCast(nsplit), @intCast(kv_len0), 0 };
        if (grouped) switch (group) {
            inline 2, 4, 8 => |g| switch (kv_fmt) {
                inline else => |f| try self.dualRows(std.fmt.comptimePrint("attn_rows_g{d}_{s}", .{ g, if (f == .q8_0) "q8" else @tagName(f) }), q, k, v, scratch, u, .{ scale, 0 }, rows),
            },
            else => unreachable,
        } else switch (kv_fmt) {
            .f32 => try self.dualRows("attn_rows_f32", q, k, v, scratch, u, .{ scale, 0 }, rows),
            .f16 => try self.dualRows("attn_rows_f16", q, k, v, scratch, u, .{ scale, 0 }, rows),
            .q8_0 => try self.dualRows("attn_rows_q8", q, k, v, scratch, u, .{ scale, 0 }, rows),
        }
        const total = seq_q * n_heads * hd;
        try self.dualElems("attn_merge", scratch, null, null, out, .{ @intCast(total), @intCast(hd), @intCast(nsplit), 0, 0, 0, 0 }, .{ 0, 0 }, total);
    }

    /// `Context.opAttnBounded` on CUDA: the same dual kernel and scratch layout.
    pub fn opAttnBounded(self: *Backend, q: DeviceBuffer, k: DeviceBuffer, v: DeviceBuffer, out: DeviceBuffer, scratch: DeviceBuffer, bounds_off: usize, rows: usize, n_heads: usize, kv_heads: usize, hd: usize, nsplit: usize, scale: f32) Error!void {
        self.ptic();
        defer self.ptoc(.attn);
        const n = rows * n_heads * nsplit;
        try self.dualRows("attn_bounded", q, k, v, scratch, .{ @intCast(n), @intCast(n_heads), @intCast(kv_heads), @intCast(hd), @intCast(nsplit), @intCast(bounds_off), @intCast(rows) }, .{ scale, 0 }, n);
        const total = rows * n_heads * hd;
        try self.dualElems("attn_merge", scratch, null, null, out, .{ @intCast(total), @intCast(hd), @intCast(nsplit), 0, 0, 0, 0 }, .{ 0, 0 }, total);
    }

    /// Per-head delta-net gates: decay = exp(a*softplus(alpha+dt)),
    /// beta = sigmoid(beta_in).
    pub fn opGdnGates(self: *Backend, alpha_beta: DeviceBuffer, a_dt: DeviceBuffer, out: DeviceBuffer, heads: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        try self.dualElems("gdn_gates", alpha_beta, a_dt, null, out, .{ @intCast(heads), 0, 0, 0, 0, 0, 0 }, .{ 0, 0 }, heads);
    }

    /// One decode step of the gated-delta-net recurrence: one 256-thread
    /// block per v-head over its [d][d] state (d <= 128 so the staging
    /// threads fit the block).
    pub fn opGdnDeltaStep(self: *Backend, state: DeviceBuffer, conv_out: DeviceBuffer, gates: DeviceBuffer, o: DeviceBuffer, heads: usize, d: usize, k_heads: usize, group: usize, scale: f32) Error!void {
        std.debug.assert(d % 4 == 0); // the state walks are x4 unrolled
        self.ptic();
        defer self.ptoc(.attn);
        std.debug.assert(d <= 128);
        const f = try self.eltFn(elt.gdn_delta_step_ptx, "gdn_delta_step");
        try self.rowLaunch(f, state, conv_out, gates, o, .{ @intCast(heads), @intCast(d), @intCast(k_heads), @intCast(group), 0, 0 }, .{ scale, 0 }, heads);
    }

    /// Tree-verify flash-decoding attention: seq_q tree
    /// nodes, node t attending kv rows [0, prefix_len) of the linear cache
    /// plus its ancestor chain stored at rows tree_base+idx of the SAME k/v
    /// buffers. Per-query kv lengths and ancestor row lists live in a meta
    /// table at the scratch tail (see elt.attn_split_tree_ptx; the caller
    /// uploads it before the batch). Chunking matches the decode kernel at
    /// the same kv_len, merged outputs are bitwise-identical to plain
    /// decode. hd must be 128.
    pub fn opAttnDecodeTree(self: *Backend, q: DeviceBuffer, k: DeviceBuffer, v: DeviceBuffer, out: DeviceBuffer, scratch: DeviceBuffer, prefix_len: usize, tree_base: usize, seq_q: usize, n_heads: usize, kv_heads: usize, hd: usize, nsplit: usize, scale: f32) Error!void {
        self.ptic();
        defer self.ptoc(.attn);
        std.debug.assert(hd == 128 and seq_q >= 1);
        const f_split = try self.eltFn(elt.attn_split_tree_ptx, "attn_split_tree");
        try self.eltLaunch(f_split, q, k, v, scratch, .{ @intCast(prefix_len), @intCast(n_heads), @intCast(kv_heads), @intCast(tree_base), @intCast(nsplit), @intCast(seq_q) }, .{ scale, 0 }, seq_q * n_heads * nsplit * 32);
        const f_merge = try self.eltFn(elt.attn_merge_ptx, "attn_merge");
        try self.eltLaunch(f_merge, scratch, out, null, null, .{ @intCast(seq_q * n_heads), @intCast(hd), @intCast(nsplit), 0, 0, 0 }, .{ 0, 0 }, seq_q * n_heads * hd);
    }

    /// rotate-half RoPE with an explicit absolute u32 position per row
    /// (tree-verify batches: node positions are depth-based).
    pub fn opRopeHalfPos(self: *Backend, qk: DeviceBuffer, positions: DeviceBuffer, freqs: DeviceBuffer, rows: usize, n_heads: usize, half: usize, sin_off: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        const total = rows * n_heads * half;
        try self.dualElems("rope_half_pos", qk, positions, freqs, null, .{ @intCast(total), @intCast(half), @intCast(sin_off), @intCast(n_heads), 0, 0, 0 }, .{ 0, 0 }, total);
    }

    /// eltLaunch variant with one 256-thread block per row (`grid_rows` blocks).
    fn rowLaunch(self: *Backend, f: cu.CUfunction, b0: ?DeviceBuffer, b1: ?DeviceBuffer, b2: ?DeviceBuffer, b3: ?DeviceBuffer, u: [6]u32, fp: [2]f32, grid_rows: usize) Error!void {
        var p0: cu.CUdeviceptr = if (b0) |b| b.ptr() else 0;
        var p1: cu.CUdeviceptr = if (b1) |b| b.ptr() else 0;
        var p2: cu.CUdeviceptr = if (b2) |b| b.ptr() else 0;
        var p3: cu.CUdeviceptr = if (b3) |b| b.ptr() else 0;
        var uu = u;
        var ff = fp;
        var params = [_]?*anyopaque{
            @ptrCast(&p0),    @ptrCast(&p1),    @ptrCast(&p2),    @ptrCast(&p3),
            @ptrCast(&uu[0]), @ptrCast(&uu[1]), @ptrCast(&uu[2]), @ptrCast(&uu[3]),
            @ptrCast(&uu[4]), @ptrCast(&uu[5]), @ptrCast(&ff[0]), @ptrCast(&ff[1]),
        };
        self.ctx.launch(f, .{ @intCast(grid_rows), 1, 1 }, .{ 256, 1, 1 }, 0, &params) catch return error.CudaError;
    }

    /// `rowLaunch` with a second grid dimension, used by the batched decode
    /// GEMVs, where grid.y is the TOKEN so one launch covers a whole chunk.
    fn rowLaunch2(self: *Backend, f: cu.CUfunction, b0: ?DeviceBuffer, b1: ?DeviceBuffer, b2: ?DeviceBuffer, b3: ?DeviceBuffer, u: [6]u32, fp: [2]f32, grid_rows: usize, grid_y: usize) Error!void {
        var p0: cu.CUdeviceptr = if (b0) |b| b.ptr() else 0;
        var p1: cu.CUdeviceptr = if (b1) |b| b.ptr() else 0;
        var p2: cu.CUdeviceptr = if (b2) |b| b.ptr() else 0;
        var p3: cu.CUdeviceptr = if (b3) |b| b.ptr() else 0;
        var uu = u;
        var ff = fp;
        var params = [_]?*anyopaque{
            @ptrCast(&p0),    @ptrCast(&p1),    @ptrCast(&p2),    @ptrCast(&p3),
            @ptrCast(&uu[0]), @ptrCast(&uu[1]), @ptrCast(&uu[2]), @ptrCast(&uu[3]),
            @ptrCast(&uu[4]), @ptrCast(&uu[5]), @ptrCast(&ff[0]), @ptrCast(&ff[1]),
        };
        self.ctx.launch(f, .{ @intCast(grid_rows), @intCast(grid_y), 1 }, .{ 256, 1, 1 }, 0, &params) catch return error.CudaError;
    }

    /// f16 tensor-core conv/GEMM for the VAE: y[m][co] f32 = x[m][k] f32 @ Wᵀ + bias,
    /// W f32 [co][k]. Weight and activation convert to f16 zero-padded to the coop
    /// tile (co->128-mult, k->32-mult, m->128), the validated buildHgemm produces a
    /// padded f32 tile, and bias_compact strips the pad + adds bias into `dst` at
    /// `dst_off_elems`. Much faster than the f32 GEMM for the large (co≥96) convs.
    pub fn opConvF16(self: *Backend, dst: DeviceBuffer, dst_off_elems: usize, src: DeviceBuffer, m: usize, w_bytes: []const u8, co: usize, k: usize, bias: []const f32) Error!void {
        return self.opConvF16Scaled(dst, dst_off_elems, src, m, w_bytes, co, k, bias, 1.0);
    }

    /// `opConvF16` with the activation divided by `act_div` before the f16 cast and
    /// the GEMM result multiplied back afterwards. `act_div = 1.0` is exactly
    /// `opConvF16`.
    ///
    /// This exists because f16's 65504 ceiling is a real limit on real
    /// checkpoints, not a theoretical one: an SDXL VAE decoder's residual stream
    /// reaches ~4.2e5 (measured at a 64² latent, the upsample conv's f32 output is
    /// 1.26e5 and the next block's 1x1 shortcut reads it), so casting the activation
    /// to f16 produced `inf`, the following GroupNorm turned `inf` into NaN through
    /// its mean, and every SDXL render at 512² or larger came out solid white with
    /// no error anywhere. SD1.5's VAE peaks two orders lower, which is why the
    /// same code was correct for years on that family.
    ///
    /// The correction is exact when `act_div` is a power of two, it only shifts the
    /// exponent, and f16 keeps all 11 mantissa bits, and it is free, because both
    /// halves fold into kernels that already read every element (`f32_to_f16_pad2d`
    /// and `bias_compact`). Values below `6e-8 * act_div` do underflow to zero,
    /// which is why the caller picks the smallest divisor that clears its measured
    /// range rather than a blanket huge one.
    ///
    /// The bias is NOT scaled: `bias_compact` adds it after undoing the scale.
    pub fn opConvF16Scaled(self: *Backend, dst: DeviceBuffer, dst_off_elems: usize, src: DeviceBuffer, m: usize, w_bytes: []const u8, co: usize, k: usize, bias: []const f32, act_div: f32) Error!void {
        const op = operand16(src, dst);
        return self.opGemm16(dst, dst_off_elems, src, m, try self.weight16(w_bytes, .f32, false, co, k, 1, 1, op), co, k, bias, act_div, op);
    }

    /// `opGemm16` at f16 operands, for a weight from `weightF16`.
    pub fn opConvF16W(self: *Backend, dst: DeviceBuffer, dst_off_elems: usize, src: DeviceBuffer, m: usize, w16: DeviceBuffer, co: usize, k: usize, bias: []const f32, act_div: f32) Error!void {
        self.hold(w16);
        defer self.unhold();
        return self.opGemm16(dst, dst_off_elems, src, m, w16.as(.f16), co, k, bias, act_div, .f16);
    }

    /// The 16-bit GEMM operand width for a linear from `src` to `dst`: bf16 when either
    /// side is bf16, since a bf16 chain carries values an f16 operand cannot hold.
    pub fn operand16(src: DeviceBuffer, dst: DeviceBuffer) Dt {
        return if (src.dt == .bf16 or dst.dt == .bf16) .bf16 else .f16;
    }

    /// `dst[m][co]` (from element `dst_off_elems`) = `src[m][k]` @ `w16`ᵀ + bias on the
    /// 16-bit tensor cores at operand width `op`, f32 accumulate, `w16` `[co][k]` at
    /// `op` (`weight16`) and `src` / `dst` at their own dtypes. `src` is divided by
    /// `act_div` on the way in and the result multiplied back (exact at a power of
    /// two); an f16 `src` cannot carry it, since a value that needed it could not be
    /// in it. The bias is not scaled.
    pub fn opGemm16(self: *Backend, dst: DeviceBuffer, dst_off_elems: usize, src: DeviceBuffer, m: usize, w16: DeviceBuffer, co: usize, k: usize, bias: []const f32, act_div: f32, op: Dt) Error!void {
        self.hold(w16);
        defer self.unhold();
        self.ptic();
        defer self.ptoc(.matmul);
        std.debug.assert(op != .f32 and w16.dt == op);
        std.debug.assert(src.dt != .f16 or act_div == 1.0);
        std.debug.assert(op == .bf16 or dst.dt != .bf16);
        // Unpadded, bias in the GEMM epilogue, and D in the destination's own width.
        if (self.ltHalfOk(k, op, dst.dt)) {
            const a16 = try self.halfActivation(src, m, k, op, 1.0 / act_div);
            return self.ltGemmHalfBias(dst, dst_off_elems, a16, w16, bias, m, co, k, act_div, op);
        }
        const co_pad = std.mem.alignForward(usize, co, 128);
        const k_pad = std.mem.alignForward(usize, k, 32);
        const m_pad = std.mem.alignForward(usize, m, 128);
        try self.ensureDeviceBuffer(&self.conv_a16, m_pad * k_pad * 2);
        try self.pad2dTo(op, src, self.conv_a16, m_pad * k_pad, k_pad, m, k, 0, 1.0 / act_div);
        // The WEIGHT is never scaled: it is the activation that overflows. One already
        // on the tile is read in place.
        const wt = if (co_pad == co and k_pad == k) w16 else blk: {
            try self.ensureDeviceBuffer(&self.conv_w16, co_pad * k_pad * 2);
            try self.pad2dTo(op, w16, self.conv_w16, co_pad * k_pad, k_pad, co, k, 0, 1.0);
            break :blk self.conv_w16;
        };
        if (self.kernels != .libs) return self.hgemmInto(dst, dst_off_elems, self.conv_a16, wt, m, m_pad, co, co_pad, k_pad, bias, act_div, op);
        try self.ensureDeviceBuffer(&self.conv_c, m_pad * co_pad * 4);
        if (op == .bf16) {
            try self.ltMatmulBf16(self.conv_c, wt, self.conv_a16, co_pad, m_pad, k_pad);
        } else {
            try self.ltMatmulF16(self.conv_c, wt, self.conv_a16, co_pad, m_pad, k_pad);
        }
        const b_db = try self.cachedWeight(std.mem.sliceAsBytes(bias));
        const u_bc = [7]u32{ @intCast(m * co), @intCast(co), @intCast(co_pad), @intCast(dst_off_elems), 0, 0, 0 };
        try self.dualElemsAt("bias_compact", dst.dt, self.conv_c, b_db, null, dst, u_bc, .{ act_div, 0 }, m * co);
    }

    /// `opGemm16` for a band of `m` output positions of a 3x3 convolution, its patch
    /// gathered from `src` straight into the GEMM's 16-bit operand rather than through
    /// an f32 patch and a convert. Callers check `taps.fits` at `gatherKPad(9 * ci)`.
    pub fn opConvGemm16(self: *Backend, dst: DeviceBuffer, dst_off_elems: usize, src: DeviceBuffer, m: usize, w16: DeviceBuffer, co: usize, taps: dual_table.ConvTaps, bias: []const f32, act_div: f32, op: Dt) Error!void {
        self.hold(w16);
        defer self.unhold();
        self.ptic();
        defer self.ptoc(.matmul);
        std.debug.assert(op != .f32 and w16.dt == op);
        std.debug.assert(src.dt != .f16 or act_div == 1.0);
        std.debug.assert(op == .bf16 or dst.dt != .bf16);
        const k = 9 * taps.ci;
        const lt = self.ltHalfOk(k, op, dst.dt);
        const k_pad = if (lt) k else std.mem.alignForward(usize, k, 32);
        const m_pad = if (lt) m else std.mem.alignForward(usize, m, 128);
        try self.ensureDeviceBuffer(&self.conv_a16, m_pad * k_pad * 2);
        const u = taps.push(m_pad, k_pad, m);
        const fp = [2]f32{ @floatFromInt(taps.mode), 1.0 / act_div };
        if (op == .bf16) {
            try self.dualElemsAt("im2col_bf16", src.dt, src, null, null, self.conv_a16, u, fp, u[0]);
        } else {
            try self.dualElemsAt("im2col_h16", src.dt, src, null, null, self.conv_a16, u, fp, u[0]);
        }
        if (lt) return self.ltGemmHalfBias(dst, dst_off_elems, self.conv_a16.as(op), w16, bias, m, co, k, act_div, op);
        const co_pad = std.mem.alignForward(usize, co, 128);
        const wt = if (co_pad == co and k_pad == k) w16 else blk: {
            try self.ensureDeviceBuffer(&self.conv_w16, co_pad * k_pad * 2);
            try self.pad2dTo(op, w16, self.conv_w16, co_pad * k_pad, k_pad, co, k, 0, 1.0);
            break :blk self.conv_w16;
        };
        try self.hgemmInto(dst, dst_off_elems, self.conv_a16, wt, m, m_pad, co, co_pad, k_pad, bias, act_div, op);
    }

    /// The tile `opConvPipe` runs: a 64-wide `co` tile, so the narrow decoders' 64-channel
    /// convolutions waste none of it.
    pub const conv_pipe_tile: kernels.IgemmTile = .{ .bm = 128, .bn = 64, .stages = 3 };

    /// Whether `opConvPipe` takes a 3x3 convolution: a 16-bit source at the operand width,
    /// whole 32-channel slabs, and whole `co` tiles.
    pub fn convPipeFits(src: DeviceBuffer, op: Dt, ci: usize, co: usize) bool {
        return src.dt == op and ci % 32 == 0 and co % conv_pipe_tile.bn == 0;
    }

    fn convPipeFn(self: *Backend, op: Dt, out: Dt) Error!cu.CUfunction {
        const key = @as(usize, @intFromEnum(op)) * 8 + @intFromEnum(out);
        if (self.conv_pipe_fns.get(key)) |f| return f;
        const kind: kernels.IgemmKind = if (op == .bf16) .bf16 else .f16;
        const ptx = kernels.buildConvPipe(self.gpa, kind, out, conv_pipe_tile) catch return error.OutOfMemory;
        defer self.gpa.free(ptx);
        var mod = self.ctx.loadModule(ptx) catch return error.CudaError;
        const f = mod.getFunction(self.ctx, kind.entry(true, true)) catch return error.CudaError;
        self.prep_owned.append(self.gpa, mod) catch return error.OutOfMemory;
        self.conv_pipe_fns.put(self.gpa, key, f) catch return error.OutOfMemory;
        self.logOccupancy(kind.entry(true, true), f, conv_pipe_tile.threads());
        return f;
    }

    fn gemm16PipeFn(self: *Backend, op: Dt, out: Dt, t: kernels.IgemmTile) Error!cu.CUfunction {
        const key = (((@as(usize, @intFromEnum(op)) * 8 + @intFromEnum(out)) * 8 + t.bm / 64) * 8 + t.bn / 64) * 8 + t.stages;
        if (self.gemm16_pipe_fns.get(key)) |f| return f;
        const kind: kernels.IgemmKind = if (op == .bf16) .bf16 else .f16;
        const ptx = kernels.buildIgemmPipeTiled(self.gpa, 64, true, kind, true, out, t) catch return error.OutOfMemory;
        defer self.gpa.free(ptx);
        var mod = self.ctx.loadModule(ptx) catch return error.CudaError;
        const f = mod.getFunction(self.ctx, kind.entry(true, false)) catch return error.CudaError;
        self.prep_owned.append(self.gpa, mod) catch return error.OutOfMemory;
        if (t.dynamicShared(64)) self.ctx.setMaxDynamicShared(f, t.sharedBytes(64)) catch return error.CudaError;
        self.gemm16_pipe_fns.put(self.gpa, key, f) catch return error.OutOfMemory;
        self.logOccupancy(kind.entry(true, false), f, t.threads());
        return f;
    }

    /// The pipe tile for `m` rows by `co` outputs: 64x128 when the 128x128 grid fills
    /// at most one wave of the device's CTA slots (twice the CTAs, each half the work),
    /// else 128x128, whose larger tile wins once there are waves to fill.
    fn gemm16Tile(self: *Backend, op: Dt, out: Dt, m: usize, co: usize) Error!kernels.IgemmTile {
        if (gemm16_tile) |t| return t;
        const big: kernels.IgemmTile = .{};
        if (self.gemm16_slots == 0) {
            const f = try self.gemm16PipeFn(op, out, big);
            const occ = self.ctx.kernelOccupancy(f, big.threads()) catch return error.CudaError;
            self.gemm16_slots = @max(1, occ.blocks_per_sm) * @as(usize, @intCast(self.ctx.sm_count));
        }
        const ctas = (m + big.bm - 1) / big.bm * (co / big.bn);
        return if (ctas <= self.gemm16_slots) .{ .bm = 64, .bn = 128 } else big;
    }

    /// `dst[m][co]` = `a16[m][k]` @ `w16[co][k]`ᵀ + bias on the pipelined tensor-core
    /// GEMM at tile `t`, the store fused and bounded to `m` rows. `a16` needs whole
    /// `t.bm` tiles of readable rows; `co % t.bn == 0`, `k % 32 == 0`.
    fn launchGemm16Pipe(self: *Backend, dst: DeviceBuffer, a16: DeviceBuffer, m: usize, w16: DeviceBuffer, co: usize, k: usize, bias_ptr: u64, t: kernels.IgemmTile) Error!void {
        std.debug.assert(a16.dt == w16.dt and co % t.bn == 0 and k % 32 == 0);
        const tiles_m = (m + t.bm - 1) / t.bm;
        std.debug.assert(tiles_m <= 65535);
        const f = try self.gemm16PipeFn(w16.dt, dst.dt, t);
        var pa = a16.ptr();
        var pb = w16.ptr();
        var pc = dst.ptr();
        var pn: u32 = @intCast(co);
        var pk: u32 = @intCast(k);
        var pnull: u64 = 0;
        var pbias = bias_ptr;
        var pm: u32 = @intCast(m);
        var pwsc: f32 = 1.0;
        var pg = [_]?*anyopaque{
            @ptrCast(&pa),    @ptrCast(&pb),    @ptrCast(&pc),    @ptrCast(&pn), @ptrCast(&pk),
            @ptrCast(&pnull), @ptrCast(&pnull), @ptrCast(&pbias), @ptrCast(&pm), @ptrCast(&pwsc),
            @ptrCast(&pc),    @ptrCast(&pc),    @ptrCast(&pn),
        };
        const shared: u32 = if (t.dynamicShared(64)) @intCast(t.sharedBytes(64)) else 0;
        self.ctx.launch(f, .{ @intCast(co / t.bn), @intCast(tiles_m), 1 }, .{ @intCast(t.threads()), 1, 1 }, shared, &pg) catch return error.CudaError;
    }

    /// `m` output positions of a 3x3 convolution from `taps.first`, as an implicit GEMM
    /// (`kernels.buildConvPipe`): `dst[p][co]` (from element `dst_off_elems`) =
    /// conv(src) + bias, plus `res` at the same offset when set, then relu when `relu`. `w16` is the `[co][3][3][ci]` weight at `op`. Callers check
    /// `convPipeFits`; `m` must stay under the grid's 65535 row tiles.
    pub fn opConvPipe(self: *Backend, dst: DeviceBuffer, dst_off_elems: usize, src: DeviceBuffer, m: usize, w16: DeviceBuffer, co: usize, taps: dual_table.ConvTaps, bias: []const f32, op: Dt, res: ?DeviceBuffer, relu: bool) Error!void {
        std.debug.assert(convPipeFits(src, op, taps.ci, co) and w16.dt == op);
        std.debug.assert(res == null or res.?.dt == dst.dt);
        const t = conv_pipe_tile;
        const tiles_m = (m + t.bm - 1) / t.bm;
        std.debug.assert(tiles_m <= 65535);
        self.hold(w16);
        defer self.unhold();
        self.ptic();
        defer self.ptoc(.matmul);
        const f = try self.convPipeFn(op, dst.dt);
        const b_db = try self.cachedWeight(std.mem.sliceAsBytes(bias));
        const off = dst_off_elems * dst.dt.bytes();
        const up = taps.mode == 1;
        var pa = src.ptr();
        var pb = w16.ptr();
        var pc = dst.viewBytes(off).ptr();
        var pn: u32 = @intCast(co);
        var pk: u32 = @intCast(9 * taps.ci);
        var pnull: u64 = 0;
        var pbias = b_db.ptr();
        var pm: u32 = @intCast(m);
        var pwsc: f32 = 1.0;
        var pfirst: u32 = @intCast(taps.first);
        var poutw: u32 = @intCast(taps.out_w);
        var pstride: u32 = if (taps.mode == 2) 2 else 1;
        var pup: u32 = @intFromBool(up);
        var pgh: u32 = @intCast(taps.extent_h);
        var pgw: u32 = @intCast(if (up) taps.out_w else taps.src_w);
        var psrcw: u32 = @intCast(taps.src_w);
        var pci: u32 = @intCast(taps.ci);
        var pres: u64 = if (res) |r| r.viewBytes(off).ptr() else 0;
        var prelu: u32 = @intFromBool(relu);
        var pg = [_]?*anyopaque{
            @ptrCast(&pa),     @ptrCast(&pb),      @ptrCast(&pc),    @ptrCast(&pn),   @ptrCast(&pk),
            @ptrCast(&pnull),  @ptrCast(&pnull),   @ptrCast(&pbias), @ptrCast(&pm),   @ptrCast(&pwsc),
            @ptrCast(&pc),     @ptrCast(&pc),      @ptrCast(&pn),    @ptrCast(&pfirst), @ptrCast(&poutw),
            @ptrCast(&pstride), @ptrCast(&pup),    @ptrCast(&pgh),   @ptrCast(&pgw),  @ptrCast(&psrcw),
            @ptrCast(&pci),    @ptrCast(&pres),    @ptrCast(&prelu),
        };
        self.ctx.launch(f, .{ @intCast(co / t.bn), @intCast(tiles_m), 1 }, .{ @intCast(t.threads()), 1, 1 }, 0, &pg) catch return error.CudaError;
    }

    /// `m` output positions of a 3x3 convolution from `taps.first` with at most
    /// `dual_table.conv3_narrow_max_co` outputs, one thread per position
    /// (`conv3_narrow`). `w` is the f32 `[co][3][3][ci]` weight.
    pub fn opConv3Narrow(self: *Backend, dst: DeviceBuffer, src: DeviceBuffer, m: usize, w: DeviceBuffer, bias: []const f32, co: usize, taps: dual_table.ConvTaps) Error!void {
        std.debug.assert(co <= dual_table.conv3_narrow_max_co and taps.fits(8));
        self.hold(w);
        defer self.unhold();
        self.ptic();
        defer self.ptoc(.matmul);
        const b_db = try self.cachedWeight(std.mem.sliceAsBytes(bias));
        const u = [7]u32{ @intCast(m), @intCast(co), @intCast(taps.ci), @intCast(taps.src_w | taps.extent_h << 16), @intCast(taps.out_w), @intCast(taps.first), 0 };
        switch (src.dt) {
            inline else => |i| switch (dst.dt) {
                inline else => |o| try self.dualElems(comptime dual_table.conv3NarrowName(i, o), src, w, b_db, dst, u, .{ @floatFromInt(taps.mode), 0 }, m),
            },
        }
    }

    /// The operand width `opConvGemm16` gathers a `k`-wide patch into for a `dst`.
    pub fn gatherKPad(self: *const Backend, k: usize, op: Dt, dst: Dt) usize {
        return if (self.ltHalfOk(k, op, dst)) k else std.mem.alignForward(usize, k, 32);
    }

    /// Whether a 16-bit GEMM can take `ltGemmHalfBias`: cuBLASLt loads k 8 at a time,
    /// and has no bf16 GEMM writing f16 (that pair takes the padded path, whose
    /// `bias_compact` writes any width). It reads a 16-bit destination's bias at that
    /// width.
    pub fn ltHalfOk(self: *const Backend, k: usize, op: Dt, dst: Dt) bool {
        return self.kernels == .libs and k % 8 == 0 and !(op == .bf16 and dst == .f16);
    }

    /// Native bf16 GEMM: dst[m][co] f32 = src[m][k] f32 @ Wᵀ + bias, W bf16
    /// [co][k]. The weight is fed to the bf16 tensor cores DIRECTLY from the
    /// cached raw checkpoint bytes, no f16 conversion, so a streamed weight is
    /// touched exactly once (DMA in, read by the MMA). Requires co%32==0 and
    /// k%32==0. At co%128==0 (every DiT block linear) the raw [co][k] layout is
    /// already the hand-PTX GEMM's B operand; a narrower co (a LoRA rank) is
    /// zero-padded to the tile per call on that arm, which cuBLASLt does not need.
    /// Only the small activation converts (f32->bf16) per call. Ampere+ only.
    ///
    /// `bias` is OPTIONAL, and passing `null` is not just tidier, under
    /// `.libs` it removes a whole streaming pass. With no bias to add and
    /// cuBLASLt free of the hand-PTX kernel's `m % 128` tiling rule, the GEMM can
    /// write its f32 result straight into `dst`: no `m` padding, no `conv_c`
    /// staging buffer, and no `bias_compact` re-read of the entire output. That
    /// pass moves `m*co` f32 in and out again for what is otherwise a copy,
    /// measured at 70 GB per Z-Image step. Callers with a real bias (`dit_cuda`)
    /// keep the staged path unchanged.
    pub fn opGemmBf16(self: *Backend, dst: DeviceBuffer, src: DeviceBuffer, m: usize, w_bytes: []const u8, co: usize, k: usize, bias: ?[]const f32) Error!void {
        return self.opGemmBf16Ld(dst, src, k, m, w_bytes, co, k, bias);
    }

    /// `opGemmBf16` whose source rows are `src_ld` elements apart (`src_ld >= k`),
    /// read at the source's dtype.
    pub fn opGemmBf16Ld(self: *Backend, dst: DeviceBuffer, src: DeviceBuffer, src_ld: usize, m: usize, w_bytes: []const u8, co: usize, k: usize, bias: ?[]const f32) Error!void {
        std.debug.assert(w_bytes.len == co * k * 2);
        return self.opGemm16LdDev(dst, src, src_ld, m, (try self.cachedWeight(w_bytes)).as(.bf16), co, k, bias);
    }

    /// `opGemmBf16Ld` against an f16 or bf16 `[co][k]` weight already on the device,
    /// whose dtype is the operand width. `dst` is f32.
    pub fn opGemm16LdDev(self: *Backend, dst: DeviceBuffer, src: DeviceBuffer, src_ld: usize, m: usize, w: DeviceBuffer, co: usize, k: usize, bias: ?[]const f32) Error!void {
        self.hold(w);
        defer self.unhold();
        self.ptic();
        defer self.ptoc(.matmul);
        const op = w.dt;
        std.debug.assert(src_ld >= k and op != .f32 and dst.dt == .f32);
        // cuBLASLt writes straight into `dst`, bias in the epilogue. The
        // alternative below stages an m-padded f32 plane and re-reads it to add
        // the bias, which at Mage-Flow's widths is ~10 GB a forward of traffic
        // for an add cuBLASLt does for free.
        if (self.kernels == .libs) {
            std.debug.assert(co % 32 == 0 and k % 32 == 0);
            try self.ensureDeviceBuffer(&self.conv_a16, m * k * 2);
            if (!bench_gemm_only) {
                try self.pad2dTo(op, src, self.conv_a16, m * k, k, m, k, src_ld, 1.0);
            }
            var bias_ptr: u64 = 0;
            if (bias) |bv| {
                std.debug.assert(bv.len >= co);
                bias_ptr = (try self.cachedWeight(std.mem.sliceAsBytes(bv))).ptr();
            }
            const plan = try self.ltPlan(if (op == .bf16) .bf16 else .f16, co, m, k, bias_ptr, .f32);
            var alpha: f32 = 1;
            var beta: f32 = 0;
            try self.ltRun(plan, dst, w, self.conv_a16, @ptrCast(&alpha), @ptrCast(&beta), bias_ptr);
            return;
        }
        if (gemm16_path == .pipe and self.ctx.cc_major >= 8 and co % 128 == 0) {
            const t = try self.gemm16Tile(op, dst.dt, m, co);
            const m_pad = std.mem.alignForward(usize, m, t.bm);
            try self.ensureDeviceBuffer(&self.conv_a16, m_pad * k * 2);
            if (!bench_gemm_only) try self.pad2dTo(op, src, self.conv_a16, m_pad * k, k, m, k, src_ld, 1.0);
            var bias_ptr: u64 = 0;
            if (bias) |bv| bias_ptr = (try self.cachedWeight(std.mem.sliceAsBytes(bv[0..co]))).ptr();
            return self.launchGemm16Pipe(dst, self.conv_a16.as(op), m, w, co, k, bias_ptr, t);
        }
        // `bias.len >= co`, not `== co`: `sd_unet_cuda.gemm` passes its whole
        // `sess.zeros` for a null bias, and the kernels read only `co` entries.
        const bias_s = bias orelse try self.zeroBias(co);
        std.debug.assert(bias_s.len >= co);
        std.debug.assert(co % 32 == 0 and k % 32 == 0);
        const m_pad = std.mem.alignForward(usize, m, 128);
        const co_pad = std.mem.alignForward(usize, co, 128);
        var w_db = w;
        const b_db = try self.cachedWeight(std.mem.sliceAsBytes(bias_s));
        if (co_pad != co) {
            // The GEMM's B tiles are 128 weight rows. The pad rows are left as they
            // are: they only reach output columns `bias_compact` drops.
            try self.ensureDeviceBuffer(&self.conv_w16, co_pad * k * 2);
            try self.opCopyOff(self.conv_w16.as(op), 0, w_db, 0, co * k);
            w_db = self.conv_w16.as(op);
        }
        try self.ensureDeviceBuffer(&self.conv_a16, m_pad * k * 2);
        try self.ensureDeviceBuffer(&self.conv_c, m_pad * co_pad * 4);
        if (!bench_gemm_only) {
            try self.pad2dTo(op, src, self.conv_a16, m_pad * k, k, m, k, src_ld, 1.0);
        }
        if (gemm16_path != .hgemm) return self.hgemmInto(dst, 0, self.conv_a16.as(op), w_db, m, m_pad, co, co_pad, k, bias_s, 1.0, op);
        try self.launchHgemm(if (op == .bf16) try self.hgemmBf16Fn() else try self.hgemmFn(), self.conv_a16, w_db, self.conv_c, m_pad, co_pad, k);
        if (bench_gemm_only) return;
        try self.dualElems("bias_compact", self.conv_c, b_db, null, dst, .{ @intCast(m * co), @intCast(co), @intCast(co_pad), 0, 0, 0, 0 }, .{ 1.0, 0 }, m * co);
    }

    /// DIAGNOSTIC: the accumulating GEMMs overwrite `dst` (beta 0) instead, which is
    /// wrong output and removes exactly their read of it (`lora-sidecar-bench`).
    pub var bench_acc_overwrite: bool = false;

    /// `dst[m][co] += scale * (src[m][k] @ Wᵀ)`, W bf16 `[co][k]` straight from
    /// the mapping, accumulating into `dst` rather than overwriting it.
    ///
    /// This exists because the obvious spelling is much more expensive than it
    /// looks: `opGemmBf16` into a scratch plane followed by `opAddScaled` adds
    /// three more passes over an f32 `[m][co]` plane (write the scratch, read it,
    /// read-modify-write dst) on top of the GEMM's own output write. Measured on
    /// the H3 LoRA sidecar at 512x512, the separate accumulate cost ~2x the two
    /// GEMMs it served: 0.83 -> 0.89 s/step for the GEMMs, 0.89 -> 1.00 for the
    /// accumulate. Folding it into the epilogue removes all three passes.
    ///
    /// `libs` only. cuBLASLt's beta is what makes it free; the hand-PTX `hgemm`
    /// writes its C tiles unconditionally, so a caller on that arm keeps the
    /// scratch-plus-add route. Returns `error.Unsupported` there rather than
    /// silently overwriting, which would drop the base GEMM's output.
    ///
    /// `src` rows are `src_ld` f32 apart (`src_ld >= k`), and W is a `[co][k]` device
    /// weight whose width (f16 or bf16) is the operand width.
    pub fn opGemm16Acc(self: *Backend, dst: DeviceBuffer, src: DeviceBuffer, src_ld: usize, m: usize, w: DeviceBuffer, co: usize, k: usize, scale: f32) Error!void {
        if (self.kernels != .libs) return error.UnsupportedKernelArm;
        self.hold(w);
        defer self.unhold();
        self.ptic();
        defer self.ptoc(.matmul);
        std.debug.assert(co % 32 == 0 and k % 32 == 0 and src_ld >= k and w.dt != .f32 and dst.dt == .f32);
        try self.ensureDeviceBuffer(&self.conv_a16, m * k * 2);
        try self.pad2dTo(w.dt, src, self.conv_a16, m * k, k, m, k, src_ld, 1.0);
        const plan = try self.ltPlan(if (w.dt == .bf16) .bf16 else .f16, co, m, k, 0, .f32);
        var alpha = scale;
        var beta: f32 = if (bench_acc_overwrite) 0 else 1;
        try self.ltRun(plan, dst, w, self.conv_a16, @ptrCast(&alpha), @ptrCast(&beta), 0);
    }

    /// `dst[m][co] = alpha * (src[m][k] @ Wᵀ) + beta * dst` in true f32 (COMPUTE_32F),
    /// `dst`, `src` and W `[co][k]` all f32 on the device. `libs` only.
    pub fn opGemmF32Acc(self: *Backend, dst: DeviceBuffer, src: DeviceBuffer, m: usize, w: DeviceBuffer, co: usize, k: usize, alpha_v: f32, beta_v: f32) Error!void {
        if (self.kernels != .libs) return error.UnsupportedKernelArm;
        self.hold(w);
        defer self.unhold();
        self.ptic();
        defer self.ptoc(.matmul);
        std.debug.assert(dst.dt == .f32 and src.dt == .f32 and w.dt == .f32);
        const plan = try self.ltPlan(.f32, co, m, k, 0, .f32);
        var alpha = alpha_v;
        var beta = if (bench_acc_overwrite) 0.0 else beta_v;
        try self.ltRun(plan, dst, w, src, @ptrCast(&alpha), @ptrCast(&beta), 0);
    }

    /// `dst[m][co]` f32 = `src[m][k]` @ Wᵀ on f16 operands, W an f16 `[co][k]` device
    /// weight (`weight16`): a sidecar's A GEMM. An f16 `src` is read in place, any
    /// other is converted, which an f32 one can overflow. `libs` only.
    pub fn opGemmHalfIn(self: *Backend, dst: DeviceBuffer, src: DeviceBuffer, m: usize, w16: DeviceBuffer, co: usize, k: usize) Error!void {
        if (self.kernels != .libs) return error.UnsupportedKernelArm;
        self.hold(w16);
        defer self.unhold();
        self.ptic();
        defer self.ptoc(.matmul);
        std.debug.assert(k % 8 == 0 and w16.dt == .f16);
        const a16 = if (src.dt == .f16) src else blk: {
            try self.ensureDeviceBuffer(&self.conv_a16, m * k * 2);
            try self.pad2dTo(.f16, src, self.conv_a16, m * k, k, m, k, k, 1.0);
            break :blk self.conv_a16.as(.f16);
        };
        const plan = try self.ltPlan(.f16, co, m, k, 0, .f32);
        var alpha: f32 = 1;
        var beta: f32 = 0;
        try self.ltRun(plan, dst, w16, a16, @ptrCast(&alpha), @ptrCast(&beta), 0);
    }

    /// `opGemm16Acc` onto a 16-bit `dst`: `dst[m][co] += scale * src[m][..k] @ Wᵀ`,
    /// `src` with rows `src_ld` apart, W a `[co][k]` device weight at `dst.dt`
    /// (`weight16`), and the add done by the GEMM (beta 1) so `dst` is rounded once.
    /// `libs` only.
    pub fn opGemmHalfAcc(self: *Backend, dst: DeviceBuffer, src: DeviceBuffer, src_ld: usize, m: usize, w16: DeviceBuffer, co: usize, k: usize, scale: f32) Error!void {
        if (self.kernels != .libs) return error.UnsupportedKernelArm;
        self.hold(w16);
        defer self.unhold();
        self.ptic();
        defer self.ptoc(.matmul);
        const op = dst.dt;
        std.debug.assert(k % 8 == 0 and src_ld >= k and op != .f32 and w16.dt == op);
        try self.ensureDeviceBuffer(&self.conv_a16, m * k * 2);
        try self.pad2dTo(op, src, self.conv_a16, m * k, k, m, k, src_ld, 1.0);
        const plan = try self.ltPlan(if (op == .bf16) .bf16 else .f16, co, m, k, 0, op);
        var alpha = scale;
        var beta: f32 = if (bench_acc_overwrite) 0 else 1;
        try self.ltRun(plan, dst, w16, self.conv_a16, @ptrCast(&alpha), @ptrCast(&beta), 0);
    }

    /// The dense-16 GEMM over a bf16 weight `[co][k]` straight from the mapping:
    /// `dst[m][co] = src @ Wᵀ + bias`, `src` and `dst` at their own dtypes, the operand
    /// width from `operand16`. Any co/k (the ViT's ffn 4304).
    pub fn opMatmulBf16(self: *Backend, dst: DeviceBuffer, src: DeviceBuffer, m: usize, w_bytes: []const u8, co: usize, k: usize, bias: ?[]const f32) Error!void {
        return self.opMatmulHalfW(dst, src, m, w_bytes, .bf16, co, k, bias);
    }

    /// `opMatmulBf16` over an f16 weight (some GGUF mmproj towers ship f16).
    pub fn opMatmulF16(self: *Backend, dst: DeviceBuffer, src: DeviceBuffer, m: usize, w_bytes: []const u8, co: usize, k: usize, bias: ?[]const f32) Error!void {
        return self.opMatmulHalfW(dst, src, m, w_bytes, .f16, co, k, bias);
    }

    /// The dense-16 GEMM over an f32, f16 or bf16 `[co][k]` weight, converted to the
    /// operand width once by `weight16`.
    pub fn opMatmulHalfW(self: *Backend, dst: DeviceBuffer, src: DeviceBuffer, m: usize, w_bytes: []const u8, wdt: dtypes.DType, co: usize, k: usize, bias: ?[]const f32) Error!void {
        // `bias.len >= co`, not `== co`: a caller may pass its whole zero array for a
        // null bias (a bias is cached by pointer and sized from the first call's
        // length, so a narrow layer seen first would leave every wider one reading
        // past the end), and the kernels read only `co` entries.
        const bias_s = bias orelse try self.zeroBias(co);
        std.debug.assert(w_bytes.len == wdt.storageBytes(co * k) and bias_s.len >= co);
        const op = operand16(src, dst);
        return self.opGemm16(dst, 0, src, m, try self.weight16(w_bytes, wdt, false, co, k, 1, 1, op), co, k, bias_s, 1.0, op);
    }

    /// Free the shared GEMM conversion scratch (conv_w16/a16/c and hg_wpad, the
    /// padded f16 weight/activation planes and the padded f32 C). The GPU ViT calls
    /// this after encoding so image-sized scratch doesn't stay resident
    /// through the LLM session. Syncs first (recorded ops may still read it).
    pub fn freeConvScratch(self: *Backend) void {
        _ = self.ctx.api.cuStreamSynchronize(self.ctx.stream);
        self.tensorDestroy(&self.conv_w16);
        self.tensorDestroy(&self.conv_a16);
        self.tensorDestroy(&self.conv_c);
        self.tensorDestroy(&self.hg_wpad);
        self.tensorDestroy(&self.hg_zero);
        self.tensorDestroy(&self.conv_stage);
        self.tensorDestroy(&self.conv_wk);
    }

    fn convW16(self: *Backend, out: Dt, src: DeviceBuffer, dst: DeviceBuffer, u: [7]u32, pairs: usize) Error!void {
        if (out == .bf16) return self.dualElems("conv_w_bf16", src, null, null, dst, u, .{ 0, 0 }, pairs);
        try self.dualElems("conv_w_h16", src, null, null, dst, u, .{ 0, 0 }, pairs);
    }

    /// `weight16` at f16.
    pub fn weightF16(self: *Backend, bytes: []const u8, dt: dtypes.DType, torch_order: bool, co: usize, ci: usize, kk: usize, kt: usize) Error!DeviceBuffer {
        return self.weight16(bytes, dt, torch_order, co, ci, kk, kt, .f16);
    }

    /// The `out` (f16 or bf16) `[co][kk][ci]` device weight every 16-bit conv and dense
    /// GEMM kernel reads, from `bytes` of `dt` stored in patch order or (`torch_order`)
    /// as `[co][ci][kt][kk]`, read at temporal slice `kt - 1`. A linear is `kk = kt = 1`,
    /// `ci = cols`.
    ///
    /// A dense weight is converted once and cached beside its bytes under
    /// `derivedKey`, so a GEMM reading the original still finds it and
    /// `evictWeightRange` frees both; no device copy of the source is kept. A block
    /// quant stays packed in the cache and is decoded into a scratch per call, which the
    /// caller must consume before the next call.
    pub fn weight16(self: *Backend, bytes: []const u8, dt: dtypes.DType, torch_order: bool, co: usize, ci: usize, kk: usize, kt: usize, out: Dt) Error!DeviceBuffer {
        std.debug.assert(kt >= 1 and (kt == 1 or torch_order) and out != .f32);
        const n = co * ci * kk;
        const pairs = (n + 1) / 2;
        const src_kind: u32 = switch (dt) {
            .f32 => 0,
            .f16 => 1,
            .bf16 => 2,
            else => {
                if (!dt.isBlockQuant()) return error.UnsupportedDtype;
                const flat = try self.opDequantF16(dt, try self.cachedWeight(bytes), n * kt);
                try self.ensureDeviceBuffer(&self.conv_wk, pairs * 4);
                const u = [7]u32{ @intCast(pairs), @intCast(ci), @intCast(kk), 1, @intFromBool(torch_order), @intCast(n), @intCast(kt) };
                try self.convW16(out, flat, self.conv_wk, u, pairs);
                return self.conv_wk.as(out);
            },
        };
        // Any alignment: safetensors promises none, and the bytes only go to an upload.
        std.debug.assert(bytes.len == dt.storageBytes(n * kt));
        if (!torch_order and ((dt == .f16 and out == .f16) or (dt == .bf16 and out == .bf16))) return (try self.cachedWeight(bytes)).as(out);
        const key = derivedKey(bytes, out);
        self.use_counter += 1;
        if (self.derivedHit(key, bytes, pairs * 4)) |db| return db.as(out);
        try self.ensureDeviceBuffer(&self.conv_stage, bytes.len);
        {
            const cb = ctxmod.Buffer{ .ptr = self.conv_stage.ptr(), .bytes = @intCast(bytes.len) };
            self.ctx.uploadWeight(cb, bytes) catch return error.CudaError;
        }
        const Fill = struct {
            out: Dt,
            u: [7]u32,
            pairs: usize,
            fn run(f: @This(), be: *Backend, db: DeviceBuffer) Error!void {
                try be.convW16(f.out, be.conv_stage, db, f.u, f.pairs);
            }
        };
        const u = [7]u32{ @intCast(pairs), @intCast(ci), @intCast(kk), src_kind, @intFromBool(torch_order), @intCast(n), @intCast(kt) };
        return self.derivedWeight(key, bytes, pairs * 4, out, Fill{ .out = out, .u = u, .pairs = pairs });
    }

    /// The f32 `[co][k]` device copy of a dense f32, f16 or bf16 weight, for a true-f32
    /// GEMM: an f32 weight is its own cached bytes, a 16-bit one is widened once and
    /// cached beside them under `derivedKey`, as `weight16` does.
    pub fn weight32(self: *Backend, bytes: []const u8, dt: dtypes.DType, co: usize, k: usize) Error!DeviceBuffer {
        const n = co * k;
        std.debug.assert(bytes.len == dt.storageBytes(n));
        const src: Dt = switch (dt) {
            .f32 => return (try self.cachedWeight(bytes)).as(.f32),
            .f16 => .f16,
            .bf16 => .bf16,
            else => return error.UnsupportedDtype,
        };
        const key = derivedKey(bytes, .f32);
        self.use_counter += 1;
        if (self.derivedHit(key, bytes, n * 4)) |db| return db.as(.f32);
        try self.ensureDeviceBuffer(&self.conv_stage, bytes.len);
        {
            const cb = ctxmod.Buffer{ .ptr = self.conv_stage.ptr(), .bytes = @intCast(bytes.len) };
            self.ctx.uploadWeight(cb, bytes) catch return error.CudaError;
        }
        const Fill = struct {
            src: Dt,
            n: usize,
            fn run(f: @This(), be: *Backend, db: DeviceBuffer) Error!void {
                try be.opCast(be.conv_stage.as(f.src), db.as(.f32), f.n, 0);
            }
        };
        return self.derivedWeight(key, bytes, n * 4, .f32, Fill{ .src = src, .n = n });
    }

    /// The converted copy of `bytes` under `key` when one at least `size` bytes is cached.
    /// A smaller one is the same address converted earlier as a shorter view (a LoRA B
    /// row range, an SVDQuant up-projection row view): it is dropped for a rebuild.
    fn derivedHit(self: *Backend, key: usize, bytes: []const u8, size: usize) ?DeviceBuffer {
        const e = self.weights.get(key, bytes, "cuda converted-weight cache") orelse return null;
        if (e.db.size < size) {
            self.evictWeightKey(key);
            return null;
        }
        self.touch(e);
        return e.db;
    }

    /// A `size`-byte cache buffer for a weight converted from its checkpoint bytes,
    /// charged to the pin budget like any weight, filled by `fill.run(self, db)` and
    /// cached under `key` at dtype `out`. A fill that launches anything must not fail
    /// after its launch: the buffer is freed with no sync.
    fn derivedWeight(self: *Backend, key: usize, bytes: []const u8, size: usize, out: Dt, fill: anytype) Error!DeviceBuffer {
        self.reserveForWeights(size);
        const pin = self.pinNew(size);
        errdefer if (pin) {
            self.pinned_bytes -|= size;
        };
        var db = try self.weightBufAcquire(size, pin);
        errdefer {
            if (!pin) self.streamed_bytes -|= db.size;
            var d = db;
            self.tensorDestroy(&d);
        }
        try self.weights.ensureUnusedCapacity(self.gpa, 1); // before the fill launches into `db`
        try fill.run(self, db);
        db.dt = out;
        self.weights.putAssumeCapacity(key, bytes, .{ .db = db, .last_use = self.use_counter, .fetch_seq = self.ctx.launch_seq, .pinned = pin, .scoped = self.weight_scope, .noise_id = self.nextNoiseId() });
        return db;
    }

    /// cuDNN fused 3×3 NHWC convolution (.libs mode), the VAE's big convs.
    /// dst[dst_off_elems..][n][co] f32 = conv3x3(src[n][ci] f32, W[co][3][3][ci]
    /// f32) + bias. src/weight convert to f16 (tensor cores, f32 accumulate),
    /// cuDNN writes f16, then `bias_add` adds the per-channel bias into the
    /// f32 dst. No im2col materialization (IMPLICIT_PRECOMP_GEMM). Same numeric
    /// regime as `opConvF16` (f16 conv), validated vs the CPU VAE.
    pub fn opConvCudnn(self: *Backend, dst: DeviceBuffer, dst_off_elems: usize, src: DeviceBuffer, h: usize, w: usize, w_bytes: []const u8, co: usize, ci: usize, bias: []const f32) Error!void {
        const w16 = try self.weightF16(w_bytes, .f32, false, co, ci, 9, 1);
        return self.opConvCudnnW16(dst, dst_off_elems, src, h, w, w16, co, ci, bias);
    }

    /// `opConvCudnn` against a device f16 `[co][3][3][ci]` weight (`weightF16`).
    pub fn opConvCudnnW16(self: *Backend, dst: DeviceBuffer, dst_off_elems: usize, src: DeviceBuffer, h: usize, w: usize, w16: DeviceBuffer, co: usize, ci: usize, bias: []const f32) Error!void {
        self.hold(w16);
        defer self.unhold();
        self.ptic();
        defer self.ptoc(.matmul);
        const n = h * w;
        // The weight's width is the operand width (`weight16`), and X, W and Y share it.
        const op = w16.dt;
        std.debug.assert(op != .f32);
        const b_db = try self.cachedWeight(std.mem.sliceAsBytes(bias));
        try self.ensureDeviceBuffer(&self.conv_c, n * co * 2);
        const x16 = if (src.dt == op) src else if (src.dt == .f32 and op == .f16) blk: {
            try self.ensureDeviceBuffer(&self.conv_a16, n * ci * 2);
            try self.cvtF32ToH16(src, self.conv_a16, n * ci, n * ci);
            break :blk self.conv_a16;
        } else try self.halfActivation(src, n, ci, op, 1.0);
        const L = &self.libs.?;
        const ckey: ConvKey = .{ .h = h, .w = w, .ci = ci, .co = co, .bf16 = op == .bf16 };
        const plan = self.conv_plans.get(ckey) orelse blk: {
            const p = cudnn.ConvPlan.build(&L.dnn, try self.dnnHandle(), h, w, ci, co, op == .bf16) catch return error.CudaError;
            self.conv_plans.put(self.gpa, ckey, p) catch return error.OutOfMemory;
            break :blk p;
        };
        if (plan.workspace_bytes > 0) try self.ensureDeviceBuffer(&self.cudnn_ws, plan.workspace_bytes);
        plan.execute(&L.dnn, try self.dnnHandle(), x16.ptr(), w16.ptr(), self.conv_c.ptr(), self.cudnn_ws.ptr()) catch return error.CudaError;
        const u_b = [7]u32{ @intCast(n * co), @intCast(co), @intCast(dst_off_elems), 0, 0, 0, 0 };
        const yc = self.conv_c;
        switch (op) {
            .f16 => try self.dualElemsAt("bias_add", dst.dt, yc, b_db, dst, null, u_b, .{ 0, 0 }, n * co),
            else => switch (dst.dt) {
                .bf16 => try self.dualElems("bias_add_bf16", yc, b_db, dst, null, u_b, .{ 0, 0 }, n * co),
                .f16 => try self.dualElems("bias_add_bf16_f16", yc, b_db, dst, null, u_b, .{ 0, 0 }, n * co),
                .f32 => try self.dualElems("bias_add_bf16_f32", yc, b_db, dst, null, u_b, .{ 0, 0 }, n * co),
            },
        }
    }

    // ---- cuBLASLt int8 GEMM (.libs mode) ------------------------------------

    fn ltCheck(self: *Backend, s: cublaslt.Status, comptime what: []const u8) Error!void {
        _ = self;
        if (s == cublaslt.SUCCESS) return;
        std.debug.print("cuBLASLt {s} failed: {s} ({d})\n", .{ what, cublaslt.statusName(s), s });
        return error.CudaError;
    }

    fn irescaleFn(self: *Backend, out: Dt) Error!cu.CUfunction {
        const slot = @backingInt(out);
        if (self.irescale_mods[slot] != null) return self.irescale_fns[slot];
        const src = switch (out) {
            inline else => |d| comptime kernels.irescalePtx(d),
        };
        var mod = self.ctx.loadModule(src) catch return error.CudaError;
        self.irescale_fns[slot] = mod.getFunction(self.ctx, "irescale") catch return error.CudaError;
        self.irescale_mods[slot] = mod;
        return self.irescale_fns[slot];
    }

    fn ltType(d: Dt) c_int {
        return switch (d) {
            .f32 => cublaslt.R_32F,
            .f16 => cublaslt.R_16F,
            .bf16 => cublaslt.R_16BF,
        };
    }

    /// Build (or fetch cached) the cuBLASLt plan for a TN GEMM of shape
    /// D[n,m] = op(W)ᵀ @ op(A) at these (kind,n,m,k). Layouts describe the STORED
    /// (pre-op) col-major matrices: W is row-major [n][k] == col-major [k][n],
    /// A is row-major [m][k] == col-major [k][m], D is col-major [n][m] ==
    /// row-major [m][n] (what `irescale` / the f16 consumers expect). The
    /// heuristic runs once per shape; the returned plan carries no data pointer.
    /// `bias_ptr` non-null builds the plan with the BIAS epilogue, so the per-output
    /// -channel add happens in the GEMM's own store instead of a second pass over D.
    /// The pointer is not read here, only its alignment; `ltRun` supplies the live one.
    /// The result points into the cache: hand it to `ltRun` before the next `ltPlan`.
    fn ltPlan(self: *Backend, kind: LtKind, n: usize, m: usize, k: usize, bias_ptr: u64, d: Dt) Error!*LtPlan {
        // cuBLASLt has no plan for an f32 bias over an f16 D: the heuristic rejects
        // the combination outright (INVALID_VALUE). The bias type follows D, and
        // `cachedBias16` supplies the matching vector.
        std.debug.assert(d == .f32 or kind == .f16 or kind == .bf16);
        const pick: Lt16Pick = if (d == .f32) .heuristic else lt16_pick;
        const key: LtKey = .{ .kind = kind, .n = n, .m = m, .k = k, .bias = bias_ptr != 0, .d = d, .pick = pick };
        if (self.lt_plans.getPtr(key)) |p| return p;

        const ab_type: c_int = switch (kind) {
            .i8 => cublaslt.R_8I,
            .f16 => cublaslt.R_16F,
            .bf16 => cublaslt.R_16BF,
            .f32 => cublaslt.R_32F,
        };
        const d_type: c_int = switch (kind) {
            .i8 => cublaslt.R_32I,
            // A 16-bit D halves the GEMM's output traffic and lands straight in a
            // 16-bit activation buffer; the accumulator is f32 either way (COMPUTE_32F).
            .f16, .bf16 => ltType(d),
            .f32 => cublaslt.R_32F,
        };
        const compute: c_int = switch (kind) {
            .i8 => cublaslt.COMPUTE_32I,
            // Plain COMPUTE_32F, NOT the _FAST_TF32 variant. TF32 keeps only 10
            // mantissa bits, i.e. the same precision as the f16 path this exists
            // to avoid; the whole point of an f32 arm is the other 13.
            .f16, .bf16, .f32 => cublaslt.COMPUTE_32F,
        };
        const scale: c_int = switch (kind) {
            .i8 => cublaslt.R_32I,
            .f16, .bf16, .f32 => cublaslt.R_32F,
        };

        const L = &self.libs.?;
        const lt = &L.lt;
        const desc = try self.ltDesc(compute, scale, bias_ptr, d);
        errdefer _ = lt.cublasLtMatmulDescDestroy(desc);

        var adesc: cublaslt.MatrixLayout = null; // W: [k,n] col-major, ld=k
        try self.ltCheck(lt.cublasLtMatrixLayoutCreate(&adesc, ab_type, @intCast(k), @intCast(n), @intCast(k)), "A layout");
        errdefer _ = lt.cublasLtMatrixLayoutDestroy(adesc);
        var bdesc: cublaslt.MatrixLayout = null; // A: [k,m] col-major, ld=k
        try self.ltCheck(lt.cublasLtMatrixLayoutCreate(&bdesc, ab_type, @intCast(k), @intCast(m), @intCast(k)), "B layout");
        errdefer _ = lt.cublasLtMatrixLayoutDestroy(bdesc);
        var ddesc: cublaslt.MatrixLayout = null; // D: [n,m] col-major, ld=n
        try self.ltCheck(lt.cublasLtMatrixLayoutCreate(&ddesc, d_type, @intCast(n), @intCast(m), @intCast(n)), "D layout");
        errdefer _ = lt.cublasLtMatrixLayoutDestroy(ddesc);

        var plan: LtPlan = .{ .key = key, .desc = desc, .adesc = adesc, .bdesc = bdesc, .ddesc = ddesc, .algo = .{} };
        self.lt_heur_count += 1;
        var top: [1]cublaslt.HeuristicResult = .{.{}};
        if (try self.ltHeuristic(&plan, desc, if (pick == .output_reduce) .any else ltAccurate(key), &top) < 1) {
            std.debug.print("cuBLASLt: no {s} algo for n={d} m={d} k={d}\n", .{ @tagName(kind), n, m, k });
            return error.CudaError;
        }
        plan.algo = top[0].algo;
        // Where accuracy did not change the top pick, it is the algorithm this shape
        // always had, and there is no speed to win back.
        if (pick == .timed) {
            var loose: [1]cublaslt.HeuristicResult = .{.{}};
            plan.untimed = try self.ltHeuristic(&plan, desc, .any, &loose) == 1 and
                !std.mem.eql(u64, &loose[0].algo.data, &plan.algo.data);
            if (plan.untimed and key.bias and d != .f32) plan.plain = try self.ltDesc(compute, scale, 0, d);
        }
        errdefer if (plan.plain != null) {
            _ = lt.cublasLtMatmulDescDestroy(plan.plain);
        };
        self.lt_plans.put(self.gpa, key, plan) catch return error.OutOfMemory;
        return self.lt_plans.getPtr(key).?;
    }

    /// A TN matmul descriptor, with the bias epilogue when `bias_ptr` is non-zero.
    fn ltDesc(self: *Backend, compute: c_int, scale: c_int, bias_ptr: u64, d: Dt) Error!cublaslt.MatmulDesc {
        const lt = &self.libs.?.lt;
        var desc: cublaslt.MatmulDesc = null;
        try self.ltCheck(lt.cublasLtMatmulDescCreate(&desc, compute, scale), "MatmulDescCreate");
        errdefer _ = lt.cublasLtMatmulDescDestroy(desc);
        var op_t: c_int = cublaslt.OP_T;
        var op_n: c_int = cublaslt.OP_N;
        try self.ltCheck(lt.cublasLtMatmulDescSetAttribute(desc, cublaslt.DESC_TRANSA, @ptrCast(&op_t), @sizeOf(c_int)), "SetTransA");
        try self.ltCheck(lt.cublasLtMatmulDescSetAttribute(desc, cublaslt.DESC_TRANSB, @ptrCast(&op_n), @sizeOf(c_int)), "SetTransB");
        if (bias_ptr != 0) {
            var epi: u32 = cublaslt.EPILOGUE_BIAS;
            var bp: u64 = bias_ptr;
            try self.ltCheck(lt.cublasLtMatmulDescSetAttribute(desc, cublaslt.DESC_EPILOGUE, @ptrCast(&epi), @sizeOf(u32)), "SetEpilogue");
            try self.ltCheck(lt.cublasLtMatmulDescSetAttribute(desc, cublaslt.DESC_BIAS_POINTER, @ptrCast(&bp), @sizeOf(u64)), "SetBiasPointer");
            // Explicit rather than defaulted: an f32 D silently defaults to an f16
            // bias type, which reads our f32 vectors as garbage.
            var bt: c_int = ltType(d);
            try self.ltCheck(lt.cublasLtMatmulDescSetAttribute(desc, cublaslt.DESC_BIAS_DATA_TYPE, @ptrCast(&bt), @sizeOf(c_int)), "SetBiasDataType");
        }
        return desc;
    }

    /// The reductions an accurate algorithm for `key` may use on its own descriptor. A
    /// split-K adding its partial sums at a 16-bit D's width loses f32 accumulation where
    /// the GEMM is shortest (64 bf16 ulps on a 24-row conv, `lin-cuda-test libs`), and
    /// one with a bias epilogue rounds to D both before and after the bias.
    fn ltAccurate(key: LtKey) LtReduce {
        if (key.d == .f32) return .any;
        return if (key.bias) .none else .f32_partials;
    }

    /// The heuristic's best few algorithms for `plan`'s layouts under `desc` that fit
    /// the workspace, best first.
    fn ltHeuristic(self: *Backend, plan: *const LtPlan, desc: cublaslt.MatmulDesc, reduce: LtReduce, out: []cublaslt.HeuristicResult) Error!usize {
        const L = &self.libs.?;
        const lt = &L.lt;
        var pref: cublaslt.MatmulPreference = null;
        try self.ltCheck(lt.cublasLtMatmulPreferenceCreate(&pref), "PreferenceCreate");
        defer _ = lt.cublasLtMatmulPreferenceDestroy(pref);
        var ws_bytes: usize = L.workspace.bytes;
        try self.ltCheck(lt.cublasLtMatmulPreferenceSetAttribute(pref, cublaslt.PREF_MAX_WORKSPACE_BYTES, @ptrCast(&ws_bytes), @sizeOf(usize)), "PrefWorkspace");
        if (reduce != .any) {
            var schemes: u32 = if (reduce == .none) 0 else cublaslt.REDUCTION_SCHEME_COMPUTE_TYPE;
            try self.ltCheck(lt.cublasLtMatmulPreferenceSetAttribute(pref, cublaslt.PREF_REDUCTION_SCHEME_MASK, @ptrCast(&schemes), @sizeOf(u32)), "PrefReduction");
        }
        var count: c_int = 0;
        const t0 = ctxmod.monoNs();
        defer self.lt_heur_ns += ctxmod.monoNs() -% t0;
        try self.ltCheck(lt.cublasLtMatmulAlgoGetHeuristic(L.lt_handle, desc, plan.adesc, plan.bdesc, plan.ddesc, plan.ddesc, pref, @intCast(out.len), out.ptr, &count), "AlgoGetHeuristic");
        return @intCast(count);
    }

    fn ltSplitK(self: *Backend, algo: *const cublaslt.MatmulAlgo) Error!i32 {
        var n: i32 = 1;
        try self.ltCheck(self.libs.?.lt.cublasLtMatmulAlgoConfigGetAttribute(algo, cublaslt.ALGO_CONFIG_SPLITK_NUM, @ptrCast(&n), @sizeOf(i32), null), "AlgoConfigGetAttribute");
        return n;
    }

    /// `bias` at `dt` (f16 or bf16), the vector a 16-bit-D cuBLASLt epilogue reads. Cached
    /// by host pointer like the weight itself; a bias is `co` floats, so the second copy
    /// is negligible where a second copy of a WEIGHT would not be.
    fn cachedBias16(self: *Backend, bias: []const f32, dt: Dt) Error!DeviceBuffer {
        std.debug.assert(dt != .f32);
        const key = derivedKey(std.mem.sliceAsBytes(bias), dt);
        // Same trap as `cachedWeight`: one host pointer handed out at several
        // lengths (the shared zero-bias array) must not be served from an entry
        // sized by the first, narrowest call.
        if (self.bias16.get(key, std.mem.sliceAsBytes(bias), "cuda bias16")) |b| {
            if (b.db.size >= bias.len * 2) return b.db;
            _ = self.ctx.api.cuStreamSynchronize(self.ctx.stream);
            _ = self.bias16.remove(self, key);
        }
        const src = try self.cachedWeight(std.mem.sliceAsBytes(bias));
        var db: DeviceBuffer = .{};
        errdefer self.tensorDestroy(&db);
        const n2 = std.mem.alignForward(usize, bias.len, 2);
        try self.ensureDeviceBuffer(&db, n2 * 2);
        // Nothing may fail after the launch below: the errdefer frees `db` with no sync.
        try self.bias16.ensureUnusedCapacity(self.gpa, 1);
        try self.pad2dTo(dt, src, db, n2, n2, 1, bias.len, 0, 1.0);
        self.bias16.putAssumeCapacity(key, std.mem.sliceAsBytes(bias), .{ .db = db });
        return db;
    }

    /// The GEMM's A operand as tight `[m][k]` at `op`, times `scale`. An unscaled
    /// activation already at `op` IS that operand, so the conversion disappears.
    fn halfActivation(self: *Backend, src: DeviceBuffer, m: usize, k: usize, op: Dt, scale: f32) Error!DeviceBuffer {
        if (src.dt == op and scale == 1.0) return src;
        try self.ensureDeviceBuffer(&self.conv_a16, m * k * 2);
        try self.pad2dTo(op, src, self.conv_a16, m * k, k, m, k, 0, scale);
        return self.conv_a16.as(op);
    }

    /// 16-bit tensor-core linear on cuBLASLt with nothing padded and the bias added in
    /// the GEMM's own epilogue or reduction: `dst[m][co]` = alpha * (`a16[m][k]` @
    /// `w16[co][k]`ᵀ) + bias, both operands tight at `op`, D at `dst.dt` (an f16 operand
    /// never writes bf16).
    ///
    /// The padded callers below exist for the hand-PTX GEMM, whose tile wants m and
    /// co on 128 and k on 32. cuBLASLt wants none of that, and the padding is not
    /// free: it converts the activation into an [m_pad][k_pad] plane, accumulates
    /// into an [m_pad][co_pad] f32 plane, then reads that whole plane back to compact
    /// it and add the bias. On an SDXL step those passes cost about as much as all
    /// of the attention.
    ///
    /// cuBLASLt's 16-bit kernels load 8 elements at a time along k, so `k % 8 == 0`;
    /// callers check before routing here. m and co are unconstrained.
    fn ltGemmHalfBias(
        self: *Backend,
        dst: DeviceBuffer,
        dst_off_elems: usize,
        a16: DeviceBuffer,
        w16: DeviceBuffer,
        bias: []const f32,
        m: usize,
        co: usize,
        k: usize,
        alpha: f32,
        op: Dt,
    ) Error!void {
        std.debug.assert(op == .bf16 or dst.dt != .bf16);
        const b_db = if (dst.dt == .f32) try self.cachedWeight(std.mem.sliceAsBytes(bias)) else try self.cachedBias16(bias, dst.dt);
        const plan = try self.ltPlan(if (op == .bf16) .bf16 else .f16, co, m, k, b_db.ptr(), dst.dt);
        if (plan.prefill or plan.untimed) plan.fill_bias = try self.cachedWeight(std.mem.sliceAsBytes(bias));
        var al = alpha;
        var beta: f32 = 0;
        try self.ltRun(plan, dst.viewBytes(dst_off_elems * dst.dt.bytes()), w16, a16, @ptrCast(&al), @ptrCast(&beta), b_db.ptr());
    }

    /// Issue a cuBLASLt matmul for a prepared plan against device pointers.
    /// `alpha`/`beta` point to the scale values in the plan's scale type (i32 for
    /// .i8, f32 for .f16). D and C are the same buffer (beta=0). `bias_ptr` must be
    /// non-zero exactly when the plan was built with the BIAS epilogue.
    fn ltRun(self: *Backend, plan: *LtPlan, d: DeviceBuffer, w: DeviceBuffer, a: DeviceBuffer, alpha: *const anyopaque, beta: *const anyopaque, bias_ptr: u64) Error!void {
        const L = &self.libs.?;
        // Per call, not per plan: one shape's plan is shared by every layer of that
        // shape, and each has its own bias.
        if (bias_ptr != 0) {
            var bp: u64 = bias_ptr;
            try self.ltCheck(L.lt.cublasLtMatmulDescSetAttribute(plan.desc, cublaslt.DESC_BIAS_POINTER, @ptrCast(&bp), @sizeOf(u64)), "SetBiasPointer");
        }
        if (plan.untimed) try self.ltTime(plan, d, w, a, alpha, beta);
        try self.ltCheck(try self.ltLaunch(plan, &plan.algo, plan.prefill, d, w, a, alpha, beta), "Matmul");
    }

    /// One GEMM with `algo`; a `prefill` one writes the bias into every row of `d` first
    /// and accumulates onto it (`LtPlan.prefill`), so the caller's beta must be 0.
    fn ltLaunch(self: *Backend, plan: *const LtPlan, algo: *const cublaslt.MatmulAlgo, prefill: bool, d: DeviceBuffer, w: DeviceBuffer, a: DeviceBuffer, alpha: *const anyopaque, beta: *const anyopaque) Error!cublaslt.Status {
        const L = &self.libs.?;
        const one: f32 = 1;
        if (prefill) {
            std.debug.assert(@as(*const f32, @ptrCast(@alignCast(beta))).* == 0);
            // `bias_compact` at a zero scale and a zero row stride is a row broadcast.
            const total = plan.key.n * plan.key.m;
            const u = [7]u32{ @intCast(total), @intCast(plan.key.n), 0, 0, 0, 0, 0 };
            try self.dualElemsAt("bias_compact", plan.key.d, plan.fill_bias, plan.fill_bias, null, d, u, .{ 0, 0 }, total);
        }
        const dp: *anyopaque = @ptrFromInt(d.ptr());
        return L.lt.cublasLtMatmul(
            L.lt_handle,
            if (prefill) plan.plain else plan.desc,
            alpha,
            @ptrFromInt(w.ptr()),
            plan.adesc,
            @ptrFromInt(a.ptr()),
            plan.bdesc,
            if (prefill) @ptrCast(&one) else beta,
            dp,
            plan.ddesc,
            dp,
            plan.ddesc,
            algo,
            @ptrFromInt(L.workspace.ptr),
            L.workspace.bytes,
            self.ctx.stream,
        );
    }

    /// Races the top `lt16_candidates` accurate algorithms on this GEMM's own operands,
    /// and on a plan with `plain`, as many split-K ones over a prefilled D (their fill
    /// timed with them), and keeps the fastest in `plan`. It runs once per shape in the
    /// Backend's life, so a render never changes algorithm partway, but two Backends (two
    /// processes, or a session reloaded) can pick differently, and their outputs then
    /// differ by summation order.
    ///
    /// With beta 0 the candidates write the caller's D, which its own GEMM then
    /// overwrites; otherwise D is also an input, and they write a zeroed scratch D.
    /// Where that cannot be allocated, or under graph capture, the top pick stays.
    fn ltTime(self: *Backend, plan: *LtPlan, d: DeviceBuffer, w: DeviceBuffer, a: DeviceBuffer, alpha: *const anyopaque, beta: *const anyopaque) Error!void {
        plan.untimed = false;
        if (self.capturing) return;
        const t0 = ctxmod.monoNs();
        defer self.lt_time_ns += ctxmod.monoNs() -% t0;
        self.lt_time_count += 1;
        const api = self.ctx.api;
        const max_cand = 2 * lt16_max_candidates;

        // The plan's own descriptor first, so candidate 0 is the top pick.
        var algos: [max_cand]cublaslt.MatmulAlgo = undefined;
        var prefill: [max_cand]bool = undefined;
        var n_cand: usize = 0;
        var res: [lt16_max_candidates]cublaslt.HeuristicResult = @splat(.{});
        const n_top = @min(lt16_candidates, lt16_max_candidates);
        for (res[0..try self.ltHeuristic(plan, plan.desc, ltAccurate(plan.key), res[0..n_top])]) |r| {
            if (r.state != cublaslt.SUCCESS) continue;
            algos[n_cand], prefill[n_cand] = .{ r.algo, false };
            n_cand += 1;
        }
        if (plan.plain != null) {
            for (res[0..try self.ltHeuristic(plan, plan.plain, .f32_partials, res[0..n_top])]) |r| {
                // One with no split-K is the epilogue's own, without the fill.
                if (r.state != cublaslt.SUCCESS or try self.ltSplitK(&r.algo) < 2) continue;
                algos[n_cand], prefill[n_cand] = .{ r.algo, true };
                n_cand += 1;
            }
        }

        // beta is f32: only a 16-bit D is ever timed
        const beta_zero = @as(*const f32, @ptrCast(@alignCast(beta))).* == 0;
        var scratch: DeviceBuffer = .{};
        defer if (scratch.buf != .null_handle) {
            _ = api.cuStreamSynchronize(self.ctx.stream); // the candidates may still be writing it
            self.tensorDestroy(&scratch);
        };
        if (!beta_zero) {
            scratch = self.tensorCreate(plan.key.n * plan.key.m * plan.key.d.bytes()) catch return;
            self.ctx.check(api.cuMemsetD8Async(scratch.ptr(), 0, scratch.size, self.ctx.stream), "cuMemsetD8Async") catch return error.CudaError;
        }
        const dst = if (beta_zero) d else scratch.as(plan.key.d);

        // A warm-up launch each, which also drops any the library refuses.
        var live: [max_cand]usize = undefined;
        var n_live: usize = 0;
        for (0..n_cand) |i| {
            if (try self.ltLaunch(plan, &algos[i], prefill[i], dst, w, a, alpha, beta) != cublaslt.SUCCESS) continue;
            live[n_live] = i;
            n_live += 1;
        }
        if (n_live < 2) {
            if (n_live == 1) plan.algo, plan.prefill = .{ algos[live[0]], prefill[live[0]] };
            return;
        }

        // Rounds alternate direction so clock drift and cache state fall on every
        // candidate alike, and each keeps its fastest round.
        const rounds = 5;
        var events: [max_cand * rounds + 1]cu.CUevent = @splat(null);
        const n_ev = n_live * rounds + 1;
        defer for (events[0..n_ev]) |e| {
            if (e != null) _ = api.cuEventDestroy(e);
        };
        for (events[0..n_ev]) |*e| self.ctx.check(api.cuEventCreate(e, 0), "cuEventCreate") catch return error.CudaError;
        var order: [max_cand * rounds]usize = undefined;
        self.ctx.check(api.cuEventRecord(events[0], self.ctx.stream), "cuEventRecord") catch return error.CudaError;
        for (0..rounds) |r| for (0..n_live) |j| {
            const slot = r * n_live + j;
            const c = live[if (r % 2 == 0) j else n_live - 1 - j];
            order[slot] = c;
            try self.ltCheck(try self.ltLaunch(plan, &algos[c], prefill[c], dst, w, a, alpha, beta), "Matmul");
            self.ctx.check(api.cuEventRecord(events[slot + 1], self.ctx.stream), "cuEventRecord") catch return error.CudaError;
        };
        self.ctx.check(api.cuEventSynchronize(events[n_ev - 1]), "cuEventSynchronize") catch return error.CudaError;
        var best: [max_cand]f32 = @splat(std.math.inf(f32));
        for (order[0 .. n_ev - 1], 0..) |c, slot| {
            var ms: f32 = 0;
            self.ctx.check(api.cuEventElapsedTime(&ms, events[slot], events[slot + 1]), "cuEventElapsedTime") catch return error.CudaError;
            best[c] = @min(best[c], ms);
        }
        var win: usize = live[0];
        for (live[0..n_live]) |c| {
            if (best[c] < best[win]) win = c;
        }
        // The heuristic's own pick stands unless another is clearly faster, so two
        // processes agree wherever the race is within the shared GPU's noise.
        if (best[live[0]] <= best[win] * lt16_min_gain) win = live[0];
        plan.algo, plan.prefill = .{ algos[win], prefill[win] };
        if (envSet("TP_LT_TIME_LOG")) {
            const race_ms = @as(f64, @floatFromInt(ctxmod.monoNs() -% t0)) / 1e6;
            const k = plan.key;
            std.debug.print("[lt-time] {t} d={t} n={d} m={d} k={d}: #{d}{s} of {d}, {d:.1} us vs top {d:.1} us, race {d:.1} ms;", .{ k.kind, k.d, k.n, k.m, k.k, win, if (prefill[win]) " (prefill)" else "", n_live, best[win] * 1e3, best[live[0]] * 1e3, race_ms });
            for (best[0..n_cand]) |b| std.debug.print(" {d:.1}", .{b * 1e3});
            std.debug.print("\n", .{});
        }
    }

    /// s32 = Wᵀ @ A on int8 tensor cores via cuBLASLt. `w` is the weight W[n][k]
    /// row-major; `a` the prepped activation A[m][k] row-major; `d` the s32
    /// accumulator (row-major [m][n]). cuBLASLt does ONLY the GEMM, the
    /// per-row×per-col rescale is a separate `irescale` pass.
    pub fn ltMatmulI8(self: *Backend, d: DeviceBuffer, w: DeviceBuffer, a: DeviceBuffer, n: usize, m: usize, k: usize) Error!void {
        const plan = try self.ltPlan(.i8, n, m, k, 0, .f32);
        var alpha: i32 = 1;
        var beta: i32 = 0;
        try self.ltRun(plan, d, w, a, @ptrCast(&alpha), @ptrCast(&beta), 0);
    }

    /// f32 D[m][n] = A[m][k](f16) @ W[n][k](f16)ᵀ on the f16 tensor cores (HMMA,
    /// f32 accumulate) via cuBLASLt, the drop-in for the hand-PTX `buildHgemm`
    /// used by the fp8 encoder GEMMs and the VAE convs.
    pub fn ltMatmulF16(self: *Backend, d: DeviceBuffer, w: DeviceBuffer, a: DeviceBuffer, n: usize, m: usize, k: usize) Error!void {
        const plan = try self.ltPlan(.f16, n, m, k, 0, .f32);
        var alpha: f32 = 1;
        var beta: f32 = 0;
        try self.ltRun(plan, d, w, a, @ptrCast(&alpha), @ptrCast(&beta), 0);
    }

    /// bf16 twin of ltMatmulF16 (native bf16 GEMM, f32 accumulate): W and A are
    /// raw bf16, D is f32.
    pub fn ltMatmulBf16(self: *Backend, d: DeviceBuffer, w: DeviceBuffer, a: DeviceBuffer, n: usize, m: usize, k: usize) Error!void {
        try self.ltMatmulBf16Scaled(d, w, a, n, m, k, 1, 0);
    }

    /// `ltMatmulBf16` with a per-column bias added in the GEMM epilogue.
    /// `bias_ptr` 0 means none, which is the plain call.
    pub fn ltMatmulBf16Bias(self: *Backend, d: DeviceBuffer, w: DeviceBuffer, a: DeviceBuffer, n: usize, m: usize, k: usize, bias_ptr: u64) Error!void {
        const plan = try self.ltPlan(.bf16, n, m, k, bias_ptr, .f32);
        var alpha: f32 = 1;
        var beta: f32 = 0;
        try self.ltRun(plan, d, w, a, @ptrCast(&alpha), @ptrCast(&beta), bias_ptr);
    }

    /// `dst[m][co] f32 = src[m][k] f32 @ Wᵀ + bias`, W f32 `[co][k]`, on cuBLASLt
    /// in TRUE f32 (FFMA, not TF32 and not tensor cores).
    ///
    /// For callers the f16 tensor-core path is not accurate enough for. Measured on
    /// the H3 BigVGAN vocoder against its f32 CPU reference: the f16 route is 2.4e-3
    /// relative with a 8.3e-3 worst sample, about -42 dB, which for a VOCODER is an
    /// audible noise floor; f32 is 9.5e-6 / 2.8e-5, under 16-bit PCM's own quantum.
    /// The hand-PTX arm's f32 GEMM is the tiled `sgemm` (`kernels.buildSgemm`).
    ///
    /// `libs` only, and the caller must have a fallback: `error.UnsupportedKernelArm`
    /// on the hand-PTX arm, which has no tiled f32 GEMM.
    pub fn opMatmulF32Lt(self: *Backend, dst: DeviceBuffer, src: DeviceBuffer, m: usize, w_bytes: []const u8, co: usize, k: usize, bias: ?[]const f32) Error!void {
        if (self.kernels != .libs) return error.UnsupportedKernelArm;
        self.ptic();
        defer self.ptoc(.matmul);
        std.debug.assert(w_bytes.len == co * k * 4);
        return self.opMatmulF32LtDev(dst, src, m, try self.cachedWeight(w_bytes), co, k, bias);
    }

    /// `opMatmulF32Lt` against an f32 weight already on the device.
    pub fn opMatmulF32LtDev(self: *Backend, dst: DeviceBuffer, src: DeviceBuffer, m: usize, w_db: DeviceBuffer, co: usize, k: usize, bias: ?[]const f32) Error!void {
        self.hold(w_db);
        defer self.unhold();
        if (self.kernels != .libs) return error.UnsupportedKernelArm;
        const plan = try self.ltPlan(.f32, co, m, k, 0, .f32);
        var alpha: f32 = 1;
        var beta: f32 = 0;
        try self.ltRun(plan, dst, w_db, src, @ptrCast(&alpha), @ptrCast(&beta), 0);
        if (bias) |bb| {
            const b_db = try self.cachedWeight(std.mem.sliceAsBytes(bb));
            try self.opAddBiasRows(dst, b_db, m, co, 0);
        }
    }

    /// `d = alpha * (Wᵀ @ A) + beta * d`. `beta != 0` accumulates IN PLACE, which
    /// is free here because `ltRun` already hands cuBLASLt the same buffer and
    /// layout for C and D; the plan cache is keyed on shape, not on beta.
    pub fn ltMatmulBf16Scaled(self: *Backend, d: DeviceBuffer, w: DeviceBuffer, a: DeviceBuffer, n: usize, m: usize, k: usize, alpha_v: f32, beta_v: f32) Error!void {
        const plan = try self.ltPlan(.bf16, n, m, k, 0, .f32);
        var alpha = alpha_v;
        var beta = beta_v;
        try self.ltRun(plan, d, w, a, @ptrCast(&alpha), @ptrCast(&beta), 0);
    }

    /// Fetch/build the cached cuDNN fused int8-GEMM+dequant plan for this shape.
    fn mdqPlan(self: *Backend, m: usize, n: usize, k: usize, d: Dt) Error!cudnn.MatmulDequantPlan {
        const key: u64 = (@as(u64, m) << 43) | (@as(u64, n) << 23) | (@as(u64, k) << 2) | @backingInt(d);
        if (self.mdq_plans.get(key)) |p| return p;
        const L = &self.libs.?;
        const p = cudnn.MatmulDequantPlan.build(&L.dnn, try self.dnnHandle(), m, n, k, d) catch return error.CudaError;
        self.mdq_plans.put(self.gpa, key, p) catch return error.OutOfMemory;
        return p;
    }

    /// The `.libs` int8 linear, on the engine `i8Route` picks for its shape.
    fn opI8GemmLibs(self: *Backend, y: DeviceBuffer, w_db: DeviceBuffer, ws_db: DeviceBuffer, rows: usize, bias_ptr: u64) Error!void {
        switch (try self.i8Route(y, w_db, ws_db, rows, bias_ptr)) {
            .hand => return self.launchFused(.s8, y, w_db, ws_db, 1.0, rows, bias_ptr),
            .lt => return self.opI8GemmLt(y, w_db, ws_db, rows, bias_ptr),
        }
    }

    /// The engine for this W8A8 shape: neither wins everywhere (on a 3090 the hand
    /// kernel is ahead at 1-4k rows, cuBLASLt plus `irescale` below and above), so the
    /// first GEMM of each shape times both and keeps the faster. It leaves `y` as the
    /// winner wrote it.
    fn i8Route(self: *Backend, y: DeviceBuffer, w_db: DeviceBuffer, ws_db: DeviceBuffer, rows: usize, bias_ptr: u64) Error!I8Route {
        const k = self.i8_cols;
        // the hand kernel's tiles: 128 output columns, 64-deep K slabs
        if (rows % 128 != 0 or k % 64 != 0 or self.use_fused_i8) return .lt;
        if (i8_route_force) |r| return r;
        const key: I8Shape = .{ .m = @intCast(self.i8_mpad), .n = @intCast(rows), .k = @intCast(k) };
        if (self.i8_routes.get(key)) |r| return r;
        if (self.capturing) return .lt;

        const timer = try self.ctx.timerCreate();
        defer self.ctx.timerDestroy(timer);
        var best: [2]f32 = @splat(std.math.inf(f32));
        for (0..3) |rep| {
            for ([_]I8Route{ .lt, .hand }) |r| {
                try self.ctx.timerBegin(timer);
                switch (r) {
                    .hand => try self.launchFused(.s8, y, w_db, ws_db, 1.0, rows, bias_ptr),
                    .lt => try self.opI8GemmLt(y, w_db, ws_db, rows, bias_ptr),
                }
                const ms = try self.ctx.timerEndMs(timer);
                // the first rep builds cuBLASLt's plan and loads the module
                if (rep > 0) best[@intFromEnum(r)] = @min(best[@intFromEnum(r)], ms);
            }
        }
        const pick: I8Route = if (best[@intFromEnum(I8Route.hand)] < best[@intFromEnum(I8Route.lt)]) .hand else .lt;
        self.i8_routes.put(self.gpa, key, pick) catch return error.OutOfMemory;
        if (pick == .lt) try self.opI8GemmLt(y, w_db, ws_db, rows, bias_ptr);
        return pick;
    }

    /// cuBLASLt into the s32 scratch, then `irescale` to `y`; with `use_fused_i8`, the
    /// cuDNN GEMM+dequant graph instead.
    fn opI8GemmLt(self: *Backend, y: DeviceBuffer, w_db: DeviceBuffer, ws_db: DeviceBuffer, rows: usize, bias_ptr: u64) Error!void {
        const m = self.i8_mpad;
        const k = self.i8_cols;
        // The cuDNN graph has no bias node, so a biased linear takes cuBLASLt + irescale.
        if (self.use_fused_i8 and bias_ptr == 0) {
            const plan = try self.mdqPlan(m, rows, k, y.dt);
            if (plan.workspace_bytes > 0) try self.ensureDeviceBuffer(&self.cudnn_ws, plan.workspace_bytes);
            const L = &self.libs.?;
            plan.execute(&L.dnn, try self.dnnHandle(), self.i8_x.ptr(), w_db.ptr(), self.i8_scale.ptr(), ws_db.ptr(), y.ptr(), self.cudnn_ws.ptr()) catch return error.CudaError;
            return;
        }
        try self.ensureDeviceBuffer(&self.i8_acc, m * rows * 4);
        try self.ltMatmulI8(self.i8_acc, w_db, self.i8_x, rows, m, k);
        if (bench_skip_rescale) return; // DIAGNOSTIC: measure irescale's batched cost
        const f = try self.irescaleFn(y.dt);
        // The GEMM runs the padded rows; `y` takes only the real ones.
        const total = self.i8_m * rows;
        var pacc = self.i8_acc.ptr();
        var py = y.ptr();
        var pas = self.i8_scale.ptr();
        var pws = ws_db.ptr();
        var prows: u32 = @intCast(rows);
        var ptot: u32 = @intCast(total);
        var pb = bias_ptr;
        var pr = [_]?*anyopaque{ @ptrCast(&pacc), @ptrCast(&py), @ptrCast(&pas), @ptrCast(&pws), @ptrCast(&prows), @ptrCast(&ptot), @ptrCast(&pb) };
        self.ctx.launch(f, .{ @intCast((total + 255) / 256), 1, 1 }, .{ 256, 1, 1 }, 0, &pr) catch return error.CudaError;
    }

    /// Rotate + per-row dynamic quantize x[m][cols] -> internal i8_x (s8) +
    /// i8_scale (per-row f32), padding m up to 128. Consumed by opI8Gemm.
    pub fn opI8Prep(self: *Backend, x: DeviceBuffer, m: usize, cols: usize) Error!void {
        return self.opI8PrepR(x, m, cols, true);
    }

    /// `opI8Prep` with the convrot rotation selectable. False belongs with an unrotated
    /// weight and only with one: a ComfyUI `int8_tensorwise` checkpoint that carries one
    /// scale per tensor, or a block-quant decode that skipped the rotation. See
    /// `buildPrep`'s `rotate`.
    /// The widest reduction `opI8Prep` can stage in SHARED memory on this device.
    ///
    /// Past it the prep switches to a global-memory row buffer (see `buildPrep`'s
    /// `stage_global`), so this is no longer a support ceiling -- it is the point
    /// where the prep gets slower. Kept public because it is the one number that
    /// explains why: on sm_86 the opt-in shared limit is 101376 bytes, i.e. 25024
    /// columns after the 1280-byte reduction scratch, and MiniMax H3's 25600-wide
    /// `down_proj` misses by exactly one 256-wide convrot group.
    pub fn i8PrepMaxSharedCols(self: *const Backend) usize {
        const limit: usize = @intCast(@max(self.ctx.shared_optin_max, 0));
        const fixed = kernels.prepSharedBytes(0, false);
        if (limit <= fixed) return 0;
        return (limit - fixed) / 4;
    }

    /// DIAGNOSTIC: stage every int8 prep row in global memory, whatever its width.
    ///
    /// The isolation for the global path: at a width that FITS in shared, the two
    /// stagings run the same arithmetic in the same order and must agree to the last
    /// bit. Anything else means the address rewrite is wrong, and a tolerance-based
    /// device-vs-CPU check cannot see it (int8 over 50 layers has a ~1e-4 floor).
    pub var force_global_prep: bool = false;

    /// Loads a prep's activation one element a thread, the A/B for `vecPrep`.
    pub var force_scalar_prep: bool = false;

    /// Whether a prep may load `x` 16 bytes a thread.
    fn vecPrep(x: DeviceBuffer) bool {
        return !force_scalar_prep and x.ptr() % 16 == 0;
    }

    /// Reads `x` at its own dtype.
    pub fn opI8PrepR(self: *Backend, x: DeviceBuffer, m: usize, cols: usize, rotate: bool) Error!void {
        return self.prepRows(x, null, m, cols, .s8, rotate);
    }

    /// `opI8PrepR` of `silu(gate) * up` without storing the product: the bytes the
    /// prep would read after `siluMul`, both at one dtype.
    pub fn opI8PrepSiluMul(self: *Backend, gate: DeviceBuffer, up: DeviceBuffer, m: usize, cols: usize, rotate: bool) Error!void {
        std.debug.assert(gate.dt == up.dt);
        return self.prepRows(gate, up, m, cols, .s8, rotate);
    }

    /// `opI8Prep` to e4m3 at one scale per row, unrotated, for `opF8Gemm`. Needs
    /// `hasFp8Mma`.
    pub fn opF8Prep(self: *Backend, x: DeviceBuffer, m: usize, cols: usize) Error!void {
        std.debug.assert(self.hasFp8Mma());
        return self.prepRows(x, null, m, cols, .e4m3, false);
    }

    /// NVFP4 W4A4: quantize `x[m][cols]` to NVFP4 for `opF4Gemm`, the codes into `i8_x`,
    /// the per-row scales into `i8_scale` and the block scales into `f4_sa`. Needs
    /// `hasFp4Mma` and cols % 128 == 0. The pad rows' codes and scales are left as they
    /// were: the GEMM computes those rows and stores none of them.
    pub fn opF4Prep(self: *Backend, x: DeviceBuffer, m: usize, cols: usize) Error!void {
        std.debug.assert(self.hasFp4Mma() and cols % 128 == 0);
        self.ptic();
        defer self.ptoc(.prep);
        const mpad = std.mem.alignForward(usize, m, 128);
        try self.ensureDeviceBuffer(&self.i8_x, mpad * cols / 2);
        try self.ensureDeviceBuffer(&self.i8_scale, mpad * 4);
        try self.ensureDeviceBuffer(&self.f4_sa, kernels.nvf4ScaleBytes(mpad, cols));
        const f = try self.f4PrepFn(x.dt);
        var px = x.ptr();
        var pq = self.i8_x.ptr();
        var psc = self.f4_sa.ptr();
        var ps = self.i8_scale.ptr();
        var pcols: u32 = @intCast(cols);
        var pmpad: u32 = @intCast(mpad);
        var pp = [_]?*anyopaque{ @ptrCast(&px), @ptrCast(&pq), @ptrCast(&psc), @ptrCast(&ps), @ptrCast(&pcols), @ptrCast(&pmpad) };
        self.ctx.launch(f, .{ @intCast(m), 1, 1 }, .{ 256, 1, 1 }, 0, &pp) catch return error.CudaError;
        self.i8_m = m;
        self.i8_mpad = mpad;
        self.i8_cols = cols;
    }

    fn f4PrepFn(self: *Backend, dt: Dt) Error!cu.CUfunction {
        if (self.f4prep_mods.get(dt) != null) return self.f4prep_fns.get(dt);
        const src = kernels.buildNvf4Prep(self.gpa, dt) catch return error.OutOfMemory;
        defer self.gpa.free(src);
        var mod = self.ctx.loadModule(src) catch return error.CudaError;
        const f = mod.getFunction(self.ctx, "f4prep") catch return error.CudaError;
        self.f4prep_mods.set(dt, mod);
        self.f4prep_fns.set(dt, f);
        return f;
    }

    /// NVFP4 W4A4 GEMM against the last `opF4Prep`, on the block-scaled fp4 mma:
    /// `y = sum_blocks(scale_a * scale_w * codes_a . codes_w) * act_scale[row] * global
    /// (+ bias)`. `scales` are the unswizzled `[rows][cols/16]` bytes.
    pub fn opF4Gemm(self: *Backend, y: DeviceBuffer, w_bytes: []const u8, scales: []const u8, global: f32, rows: usize, bias: ?[]const f32) Error!void {
        const cols = self.i8_cols;
        std.debug.assert(w_bytes.len == rows * cols / 2 and scales.len == rows * cols / 16);
        const w_db = try self.cachedWeight(w_bytes);
        self.hold(w_db);
        defer self.unhold();
        {
            self.ptic();
            defer self.ptoc(.prep);
            const s_db = try self.cachedWeight(scales);
            try self.ensureDeviceBuffer(&self.f4_sb, kernels.nvf4ScaleBytes(rows, cols));
            const words = rows * cols / kernels.nvf4_word_k;
            try self.dualElems("nvfp4_scale_words", s_db, self.f4_sb, null, null, .{ @intCast(words), @intCast(rows), @intCast(cols / kernels.nvf4_word_k), 0, 0, 0, 0 }, .{ 0, 0 }, words);
        }
        const bias_ptr = try self.epilogueBias(bias, rows);
        self.ptic();
        defer self.ptoc(.matmul);
        return self.launchFused(.nvf4, y, w_db, null, global, rows, bias_ptr);
    }

    /// NVFP4 W4A8: the weight decoded to e4m3 (`ops.nvfp4.Levels.e4m3v`, `table`) this
    /// call, then the fp8 GEMM against the last `opF8Prep` at `scale`, which is
    /// `Levels.e4m3_unit * global`.
    pub fn opF8GemmNvfp4(self: *Backend, y: DeviceBuffer, w_bytes: []const u8, scales: []const u8, table: []const u8, scale: f32, rows: usize, cols: usize, bias: ?[]const f32) Error!void {
        std.debug.assert(w_bytes.len == rows * cols / 2 and scales.len == rows * cols / 16 and table.len == 256 * 16);
        {
            self.ptic();
            defer self.ptoc(.prep);
            const w_db = try self.cachedWeight(w_bytes);
            const s_db = try self.cachedWeight(scales);
            const t_db = try self.cachedWeight(table);
            try self.ensureDeviceBuffer(&self.w4a8_i8, rows * cols);
            const threads = rows * cols / 8;
            try self.dualElems("nvfp4_e4m3", w_db, self.w4a8_i8, s_db, t_db, .{ @intCast(threads), 0, 0, 0, 0, 0, 0 }, .{ 0, 0 }, threads);
        }
        const bias_ptr = try self.epilogueBias(bias, rows);
        self.ptic();
        defer self.ptoc(.matmul);
        return self.launchFused(.e4m3, y, self.w4a8_i8, null, scale, rows, bias_ptr);
    }

    /// Whether this device has the block-scaled fp4 mma (`kernels.fp4_need`).
    pub fn hasFp4Mma(self: *const Backend) bool {
        return self.ctx.cc_major == 12;
    }

    /// Whether this device has the fp8 tensor cores (`kernels.fp8_need`).
    pub fn hasFp8Mma(self: *const Backend) bool {
        return @as(u32, @intCast(self.ctx.cc_major * 10 + self.ctx.cc_minor)) >= kernels.fp8_need.sm;
    }

    fn prepRows(self: *Backend, x: DeviceBuffer, up: ?DeviceBuffer, m: usize, cols: usize, q: kernels.PrepOut, rotate: bool) Error!void {
        self.ptic();
        defer self.ptoc(.prep);
        const mpad = std.mem.alignForward(usize, m, 128);
        try self.ensureDeviceBuffer(&self.i8_x, mpad * cols);
        try self.ensureDeviceBuffer(&self.i8_scale, mpad * 4);
        // The prep kernel (grid = {m,1,1}) fully overwrites rows 0..m-1, every
        // column (cols % 1024 == 0, see buildPrep) plus i8_scale[row], so only
        // the pad rows [m..mpad) need zeroing (GEMM pad rows -> 0 acc, scale 0).
        // When m is already 128-aligned there is no pad, so skip the memset
        // entirely. Async on the compute stream: stays ordered within the batch
        // (no null-stream sync bubble) and is legal inside a graph capture.
        if (mpad > m) {
            const pad = mpad - m;
            self.ctx.memsetD8Async(.{ .ptr = self.i8_x.ptr() + @as(u64, @intCast(m * cols)), .bytes = @intCast(pad * cols) }, 0, pad * cols) catch return error.CudaError;
            self.ctx.memsetD32Async(.{ .ptr = self.i8_scale.ptr() + @as(u64, @intCast(m * 4)), .bytes = @intCast(pad * 4) }, 0, pad) catch return error.CudaError;
        }
        // Shared where it fits, global where it does not. `i8_rot` is only ever
        // allocated on the global path, so a render that never reaches a wide
        // reduction pays nothing for its existence.
        const stage_global = force_global_prep or
            kernels.prepNeedsGlobalStage(cols, @intCast(@max(self.ctx.shared_optin_max, 0)));
        if (stage_global) try self.ensureDeviceBuffer(&self.i8_rot, mpad * cols * 4);
        const load: kernels.PrepLoad = .{ .vec = vecPrep(x) and (up == null or vecPrep(up.?)), .silu_mul = up != null };
        const f = try self.prepFn(cols, x.dt, q, rotate, stage_global, load);
        var px = x.ptr();
        var pq = self.i8_x.ptr();
        var pas = self.i8_scale.ptr();
        var prot = if (stage_global) self.i8_rot.ptr() else 0;
        var pup = if (up) |u| u.ptr() else 0;
        var pp: [5]?*anyopaque = .{ @ptrCast(&px), @ptrCast(&pq), @ptrCast(&pas), undefined, undefined };
        var np: usize = 3;
        if (stage_global) {
            pp[np] = @ptrCast(&prot);
            np += 1;
        }
        if (up != null) {
            pp[np] = @ptrCast(&pup);
            np += 1;
        }
        self.ctx.launch(f, .{ @intCast(m), 1, 1 }, .{ 256, 1, 1 }, @intCast(kernels.prepSharedBytes(cols, stage_global)), pp[0..np]) catch return error.CudaError;
        self.i8_m = m;
        self.i8_mpad = mpad;
        self.i8_cols = cols;
    }

    /// A block-quant weight format the convrot decode covers, or null. Routing asks
    /// this (`lin_cuda.Caps.blockQDecode`), so a format is routed here only once the
    /// kernel builds for it.
    pub fn blockQFormat(dt: dtypes.DType) ?kernels.PrepBlock {
        return switch (dt) {
            .q2_k => .q2_k,
            .q4_k => .q4_k,
            .q8_0 => .q8_0,
            else => null,
        };
    }

    /// Module cache key: the width, the format and whether the FWHT ran. All three
    /// change the emitted PTX, so all three have to be in the key.
    fn bqKey(cols: usize, block: kernels.PrepBlock, rotate: bool, bits: usize) usize {
        return cols | (if (rotate) @as(usize, 0) else @as(usize, 1) << 41) |
            (@as(usize, @backingInt(block)) << 42) | (if (bits == 4) @as(usize, 1) << 46 else 0);
    }

    fn bqPrepFn(self: *Backend, cols: usize, block: kernels.PrepBlock, rotate: bool, bits: usize) Error!cu.CUfunction {
        const ck = bqKey(cols, block, rotate, bits);
        if (self.bq_prep_mods.get(ck)) |f| return f;
        const ptx = kernels.buildPrep(self.gpa, cols, if (bits == 4) .s4 else .s8, .f32, block, 0, rotate, false, .{}) catch |e| switch (e) {
            error.UnsupportedWidth => {
                std.log.err("block-quant prep: {d}-wide reduction is narrower than one convrot group per thread", .{cols});
                return error.UnsupportedWidth;
            },
            else => return error.OutOfMemory,
        };
        defer self.gpa.free(ptx);
        var mod = self.ctx.loadModule(ptx) catch return error.CudaError;
        const nm = if (bits == 4)
            (if (rotate) "bqprep4" else "bqprep4_nr")
        else if (rotate) "bqprep" else "bqprep_nr";
        const f = mod.getFunction(self.ctx, nm) catch return error.CudaError;
        self.ctx.setMaxDynamicShared(f, kernels.prepSharedBytes(cols, false)) catch return error.CudaError;
        self.bq_mods_owned.append(self.gpa, mod) catch return error.OutOfMemory;
        self.bq_prep_mods.put(self.gpa, ck, f) catch return error.OutOfMemory;
        return f;
    }

    /// Columns one block of the chunked decode covers, per width.
    ///
    /// It MUST divide `cols`. The kernel derives its chunk count as `cols / chunk`,
    /// so a chunk that does not divide truncates the count and silently leaves the tail
    /// of every row undecoded: 4096 against krea2's 6144 covers two thirds of the
    /// weight and still renders. The builder asserts it, and asserts are off in the
    /// builds this runs in. 1024 is the convrot FWHT's one-group-per-thread floor.
    fn bqChunk(cols: usize) usize {
        return if (cols % 2048 == 0) 2048 else 1024;
    }

    fn bqDecFn(self: *Backend, cols: usize, block: kernels.PrepBlock, rotate: bool, bits: usize) Error!cu.CUfunction {
        const ck = bqKey(cols, block, rotate, bits);
        if (self.bq_dec_mods.get(ck)) |f| return f;
        const ptx = kernels.buildPrep(self.gpa, cols, if (bits == 4) .s4 else .s8, .f32, block, bqChunk(cols), rotate, false, .{}) catch return error.OutOfMemory;
        defer self.gpa.free(ptx);
        var mod = self.ctx.loadModule(ptx) catch return error.CudaError;
        const nm = if (bits == 4)
            (if (rotate) "bqdec4" else "bqdec4_nr")
        else if (rotate) "bqdec" else "bqdec_nr";
        const f = mod.getFunction(self.ctx, nm) catch return error.CudaError;
        self.ctx.setMaxDynamicShared(f, kernels.prepSharedBytes(bqChunk(cols), false)) catch return error.CudaError;
        self.bq_mods_owned.append(self.gpa, mod) catch return error.OutOfMemory;
        self.bq_dec_mods.put(self.gpa, ck, f) catch return error.OutOfMemory;
        return f;
    }

    /// This weight's per-row scales, computed once. The full-row prep is run for its
    /// scale output only; its int8 lands in the shared scratch and is thrown away,
    /// which is free because the caller decodes into that scratch straight after.
    fn bqScaleBuf(self: *Backend, w_db: DeviceBuffer, w_bytes: []const u8, rows: usize, cols: usize, block: kernels.PrepBlock, rotate: bool, bits: usize) Error!DeviceBuffer {
        const key: BqScaleKey = .{ .ptr = @intFromPtr(w_bytes.ptr), .bits = @intCast(bits), .rotate = rotate };
        if (self.bq_scales.get(key, w_bytes, "cuda block-quant scales")) |s| {
            if (s.rows >= rows) return s.db;
            _ = self.ctx.api.cuStreamSynchronize(self.ctx.stream);
            _ = self.bq_scales.remove(self, key);
        }
        var bfr = try self.tensorCreate(rows * 4);
        errdefer self.tensorDestroy(&bfr);
        const f = try self.bqPrepFn(cols, block, rotate, bits);
        // Nothing may fail after the launch below: the errdefer frees `bfr` with no sync.
        try self.bq_scales.ensureUnusedCapacity(self.gpa, 1);
        var px = w_db.ptr();
        var pq = self.bq_i8.ptr();
        var pas = bfr.ptr();
        var pp = [_]?*anyopaque{ @ptrCast(&px), @ptrCast(&pq), @ptrCast(&pas) };
        self.ctx.launch(f, .{ @intCast(rows), 1, 1 }, .{ 256, 1, 1 }, @intCast(kernels.prepSharedBytes(cols, false)), &pp) catch return error.CudaError;
        self.bq_scales.putAssumeCapacity(key, w_bytes, .{ .db = bfr, .rows = rows });
        return bfr;
    }

    /// Scratch bytes one decoded block-quant weight needs, so a caller can pre-size to
    /// the model's widest linear and never grow mid-forward (see `w4a8ScratchBytes`).
    pub fn blockQScratchBytes(rows: usize, cols: usize) usize {
        return rows * cols;
    }

    /// int8-convrot GEMM straight off a PACKED ggml block-quant weight (`blockQFormat`).
    ///
    /// Decodes into the shared scratch (dequantize, rotate, per-row absmax, quantize) and
    /// runs the ordinary int8 GEMM. The packed form stays resident, so a q4_k krea2 costs
    /// 6.8 GB against 12.2 GB decoded, which is the whole reason to carry the format. The
    /// decode re-quantizes, so the result is int8-convrot fidelity whatever the source
    /// carried: a block quant buys size here, not accuracy.
    ///
    /// The scales are computed rather than read, because they are the absmax of the
    /// ROTATED weight and nothing in the file knows them, and the rotation is not
    /// optional: `opI8Prep` always rotates the activation, so the weight must match.
    ///
    /// One scratch serves every linear, so a decode must not be reordered past the GEMM
    /// consuming the previous one. Both are issued on `ctx.stream` and CUDA serializes a
    /// stream; do NOT move either onto a concurrent stream without its own scratch.
    pub fn opI8GemmBlockQ(self: *Backend, y: DeviceBuffer, dt: dtypes.DType, w_bytes: []const u8, rows: usize, cols: usize, rotate: bool, bias: ?[]const f32) Error!void {
        const block = blockQFormat(dt) orelse return error.UnsupportedDtype;
        const w_db = try self.cachedWeight(w_bytes);
        try self.ensureDeviceBuffer(&self.bq_i8, blockQScratchBytes(rows, cols));
        const ws = try self.bqScaleBuf(w_db, w_bytes, rows, cols, block, rotate, 8);
        {
            self.ptic();
            defer self.ptoc(.prep);
            const f = try self.bqDecFn(cols, block, rotate, 8);
            var px = w_db.ptr();
            var pq = self.bq_i8.ptr();
            var pas = ws.ptr();
            var pp = [_]?*anyopaque{ @ptrCast(&px), @ptrCast(&pq), @ptrCast(&pas) };
            const nblk: u32 = @intCast(rows * (cols / bqChunk(cols)));
            self.ctx.launch(f, .{ nblk, 1, 1 }, .{ 256, 1, 1 }, @intCast(kernels.prepSharedBytes(bqChunk(cols), false)), &pp) catch return error.CudaError;
        }
        return self.opI8GemmDevWs(y, self.bq_i8, ws, rows, bias);
    }

    /// Bytes of int4 scratch a decoded block-quant weight of this shape needs.
    pub fn blockQScratchBytesI4(rows: usize, cols: usize) usize {
        return rows * cols / 2;
    }

    /// `opI8GemmBlockQ` with the decode's output width dropped to 4 bits and the s4
    /// tensor-core GEMM on the end. The activation must have come through `opI4Prep`,
    /// not `opI8Prep`: this reads the s4 activation scratch.
    pub fn opI4GemmBlockQ(self: *Backend, y: DeviceBuffer, dt: dtypes.DType, w_bytes: []const u8, rows: usize, cols: usize, rotate: bool, bias: ?[]const f32) Error!void {
        const block = blockQFormat(dt) orelse return error.UnsupportedDtype;
        const w_db = try self.cachedWeight(w_bytes);
        try self.ensureDeviceBuffer(&self.bq_i8, blockQScratchBytesI4(rows, cols));
        const ws = try self.bqScaleBuf(w_db, w_bytes, rows, cols, block, rotate, 4);
        {
            self.ptic();
            defer self.ptoc(.prep);
            const f = try self.bqDecFn(cols, block, rotate, 4);
            var px = w_db.ptr();
            var pq = self.bq_i8.ptr();
            var pas = ws.ptr();
            var pp = [_]?*anyopaque{ @ptrCast(&px), @ptrCast(&pq), @ptrCast(&pas) };
            const nblk: u32 = @intCast(rows * (cols / bqChunk(cols)));
            self.ctx.launch(f, .{ nblk, 1, 1 }, .{ 256, 1, 1 }, @intCast(kernels.prepSharedBytes(bqChunk(cols), false)), &pp) catch return error.CudaError;
        }
        return self.opI4GemmDevWs(y, self.bq_i8, ws, rows, bias);
    }

    /// int8 GEMM + fused rescale against the last opI8Prep:
    /// y[m][rows] = prepped @ Wᵀ * act_scale[row] * weight_scale[col] (+ bias[col]).
    pub fn opI8Gemm(self: *Backend, y: DeviceBuffer, w_bytes: []const u8, weight_scale: []const f32, rows: usize, bias: ?[]const f32) Error!void {
        const w_db = try self.cachedWeight(w_bytes);
        return self.opI8GemmDev(y, w_db, weight_scale, rows, bias);
    }

    /// Whether `opI8GemmPlanes` takes planes `split` outputs wide over `cols` inputs: a
    /// plane is whole 128-column tiles of the hand kernel.
    pub fn i8PlanesSupported(split: usize, cols: usize, count: usize) bool {
        return split % 128 == 0 and cols % 64 == 0 and count >= 1 and count <= 3;
    }

    /// The int8 GEMM against the last `opI8Prep` over planes `first .. first +
    /// ys.len` of a weight fused from `split`-row parts (a qkv, a gate/up): plane
    /// `first + i` lands in `ys[i]`, `split` wide. The fused weight is uploaded once
    /// whichever planes a call takes, where a row view per plane would be a second
    /// copy. Runs on the hand fused kernel on both arms, which on every fused shape
    /// measured is ahead of cuBLASLt plus `irescale`. `bias` covers the planes taken.
    pub fn opI8GemmPlanes(self: *Backend, ys: []const DeviceBuffer, w_bytes: []const u8, weight_scale: []const f32, split: usize, first: usize, bias: ?[]const f32) Error!void {
        const k = self.i8_cols;
        if (!i8PlanesSupported(split, k, ys.len)) return error.UnsupportedKernelArm;
        for (ys[1..]) |y| std.debug.assert(y.dt == ys[0].dt);
        const rows = split * ys.len;
        const w_db = try self.cachedWeight(w_bytes);
        self.hold(w_db);
        defer self.unhold();
        const ws_db = try self.cachedWeight(std.mem.sliceAsBytes(weight_scale));
        self.hold(ws_db);
        defer self.unhold();
        const bias_ptr = try self.epilogueBias(bias, rows);
        self.ptic();
        defer self.ptoc(.matmul);
        const f = try self.fusedFn(.s8, ys[0].dt);
        var pa = self.i8_x.ptr();
        var pb = w_db.viewBytes(first * split * k).ptr();
        var pc = ys[0].ptr();
        var pn: u32 = @intCast(rows);
        var pk: u32 = @intCast(k);
        var pas = self.i8_scale.ptr();
        var pws = ws_db.viewBytes(first * split * 4).ptr();
        var pbias = bias_ptr;
        var pm: u32 = @intCast(self.i8_m);
        var pwsc: f32 = 1.0;
        var pc1 = ys[@min(1, ys.len - 1)].ptr();
        var pc2 = ys[ys.len - 1].ptr();
        var psplit: u32 = @intCast(split);
        var pg = [_]?*anyopaque{ @ptrCast(&pa), @ptrCast(&pb), @ptrCast(&pc), @ptrCast(&pn), @ptrCast(&pk), @ptrCast(&pas), @ptrCast(&pws), @ptrCast(&pbias), @ptrCast(&pm), @ptrCast(&pwsc), @ptrCast(&pc1), @ptrCast(&pc2), @ptrCast(&psplit) };
        self.ctx.launch(f, .{ @intCast(rows / 128), @intCast(self.i8_mpad / 128), 1 }, .{ 128, 1, 1 }, 0, &pg) catch return error.CudaError;
    }

    /// Decode a packed ComfyUI `asym_w4a8_int8` weight into a reusable device scratch
    /// and run the ordinary int8 GEMM on it.
    ///
    /// The point of the scratch is that the 4-bit form stays resident: a decoded
    /// krea2 is 12.2 GB of int8 against 6.1 GB packed, and materializing at load costs
    /// exactly the memory the format exists to save. This is also what ComfyUI's own
    /// Triton and CUDA backends do (`_dequant_int4_grouped_to_int8` into a per-call
    /// buffer, then `int8_linear`). The extra traffic is one 1.5x pass over the weight
    /// per GEMM, ~1% of a krea2 step.
    ///
    /// One scratch serves every GEMM, so a decode must not be reordered past the
    /// GEMM that consumes the previous one. That holds here because both are issued on
    /// `ctx.stream` and CUDA kernels on one stream serialize; do NOT move either into a
    /// concurrent stream without giving each its own scratch.
    pub fn opI8GemmW4A8(
        self: *Backend,
        y: DeviceBuffer,
        packed_bytes: []const u8,
        s_rel: []const u8,
        levels: []const u8,
        weight_scale: []const f32,
        rows: usize,
        cols: usize,
        group_size: usize,
        bias: ?[]const f32,
    ) Error!void {
        const w_db = try self.w4a8ToI8(packed_bytes, s_rel, levels, rows, cols, group_size);
        return self.opI8GemmDev(y, w_db, weight_scale, rows, bias);
    }

    /// An SVDQuant weight expanded exactly to row-major `dt` in the weight-only scratch
    /// of that width (`wo_w32` or `fp8_w16`).
    fn svdqRow(self: *Backend, codes: []const u8, scales: []const u8, inv_smooth: []const f32, fp4: bool, rows: usize, cols: usize, comptime dt: Dt) Error!DeviceBuffer {
        self.ptic();
        defer self.ptoc(.dequant);
        const out = if (dt == .f32) &self.wo_w32 else &self.fp8_w16;
        try self.ensureDeviceBuffer(out, rows * cols * dt.bytes());
        const c_db = try self.cachedWeight(codes);
        const s_db = try self.cachedWeight(scales);
        const i_db = try self.cachedWeight(std.mem.sliceAsBytes(inv_smooth));
        const n = rows * cols / 8;
        try self.dualElemsAt("svdq_unpack", dt, c_db, out.*, s_db, i_db, .{ @intCast(n), @intCast(cols), 0, @intFromBool(fp4), 0, 0, 0 }, .{ 0, 0 }, n);
        return out.*;
    }

    /// SVDQuant weight-only, the weight expanded to bf16 against the unquantized `x`.
    /// fp4's `row_mul` is the caller's to apply to `y`.
    pub fn opSvdqGemmWo(self: *Backend, y: DeviceBuffer, x: DeviceBuffer, m: usize, codes: []const u8, scales: []const u8, inv_smooth: []const f32, fp4: bool, rows: usize, cols: usize, bias: []const f32) Error!void {
        try self.gemmBf16X(y, x, m, try self.svdqRow(codes, scales, inv_smooth, fp4, rows, cols, .bf16), rows, cols, bias);
    }

    pub fn opSvdqGemmWoF16(self: *Backend, y: DeviceBuffer, x: DeviceBuffer, m: usize, codes: []const u8, scales: []const u8, inv_smooth: []const f32, fp4: bool, rows: usize, cols: usize, bias: []const f32) Error!void {
        try self.opConvF16W(y, 0, x, m, try self.svdqRow(codes, scales, inv_smooth, fp4, rows, cols, .f16), rows, cols, bias, 1.0);
    }

    pub fn opSvdqGemmWoF32(self: *Backend, y: DeviceBuffer, x: DeviceBuffer, m: usize, codes: []const u8, scales: []const u8, inv_smooth: []const f32, fp4: bool, rows: usize, cols: usize, bias: ?[]const f32) Error!void {
        try self.gemmF32Dev(y, x, m, try self.svdqRow(codes, scales, inv_smooth, fp4, rows, cols, .f32), rows, cols, bias);
    }

    /// The int8 GEMM over a Nunchaku SVDQuant weight decoded into `w4a8_i8` this call
    /// (`ops/svdq.zig`): `codes` and the packed `scales` as the checkpoint stores them,
    /// `i8_mul` what the decode multiplies by and `row_scale` the GEMM's.
    pub fn opI8GemmSvdq(
        self: *Backend,
        y: DeviceBuffer,
        codes: []const u8,
        scales: []const u8,
        i8_mul: []const f32,
        fp4: bool,
        row_scale: []const f32,
        rows: usize,
        cols: usize,
        bias: ?[]const f32,
    ) Error!void {
        {
            self.ptic();
            defer self.ptoc(.prep);
            std.debug.assert(codes.len == rows * cols / 2 and rows % 128 == 0 and cols % 128 == 0);
            const c_db = try self.cachedWeight(codes);
            const s_db = try self.cachedWeight(scales);
            const i_db = try self.cachedWeight(std.mem.sliceAsBytes(i8_mul));
            try self.ensureDeviceBuffer(&self.w4a8_i8, rows * cols);
            const threads = rows * cols / 8;
            try self.dualElems("svdq_decode", c_db, self.w4a8_i8, s_db, i_db, .{ @intCast(threads), @intCast(cols), 0, @intFromBool(fp4), 0, 0, 0 }, .{ 0, 0 }, threads);
        }
        return self.opI8GemmDev(y, self.w4a8_i8, row_scale, rows, bias);
    }

    /// The int8 GEMM over an int4 convrot weight decoded into `w4a8_i8` this call: W4A8
    /// arithmetic for a device whose s4 `mma` is slower than its s8 one, the packed form
    /// still the resident one.
    pub fn opI8GemmI4(self: *Backend, y: DeviceBuffer, w_bytes: []const u8, row_scale: []const f32, rows: usize, cols: usize, bias: ?[]const f32) Error!void {
        {
            self.ptic();
            defer self.ptoc(.prep);
            std.debug.assert(w_bytes.len == rows * cols / 2 and cols % 8 == 0);
            const w_db = try self.cachedWeight(w_bytes);
            try self.ensureDeviceBuffer(&self.w4a8_i8, rows * cols);
            const threads = rows * cols / 8;
            try self.dualElems("i4_decode", w_db, self.w4a8_i8, null, null, .{ @intCast(threads), 0, 0, 0, 0, 0, 0 }, .{ 0, 0 }, threads);
        }
        return self.opI8GemmDev(y, self.w4a8_i8, row_scale, rows, bias);
    }

    /// Whether this device's s4 tensor-core `mma` beats its s8 one: Ampere and Ada run it
    /// at twice the rate; sm_120 emulates it at an eighth (`cuda-i4-test` prints both).
    pub fn hasFastS4Mma(self: *const Backend) bool {
        return force_s4_mma or self.ctx.cc_major == 8;
    }

    /// Bytes of int8 scratch a W4A8 weight of this shape decodes into here, the raw
    /// `[rows][cols]` the hand-PTX and cuBLASLt int8 GEMMs both read directly. (Vulkan's
    /// rule differs: its GEMM wants a row-padded k-major copy.)
    pub fn w4a8ScratchBytes(rows: usize, cols: usize) usize {
        return rows * cols;
    }

    /// Decode packed W4A8 or W6A8 -> int8 into `self.w4a8_i8` and return it. `levels`
    /// is `[256][16]` or `[256][64]` int8 (`ops.w4a8.Meta.levelBytes`), which says which.
    ///
    /// The packed weight, its fp8 group scales and its 4 KiB level table all go through
    /// the ordinary weight cache, so they stream and evict like any other weight, the
    /// resident cost is `rows*cols/2 + rows*cols/group_size + 4096` instead of
    /// `rows*cols`.
    pub fn w4a8ToI8(
        self: *Backend,
        packed_bytes: []const u8,
        s_rel: []const u8,
        levels: []const u8,
        rows: usize,
        cols: usize,
        group_size: usize,
    ) Error!DeviceBuffer {
        self.ptic();
        defer self.ptoc(.prep);
        if (levels.len == 256 * 64) {
            std.debug.assert(packed_bytes.len == rows * cols * 3 / 4 and cols % 32 == 0 and group_size % 16 == 0);
            const p_db = try self.cachedWeight(packed_bytes);
            const s_db = try self.cachedWeight(s_rel);
            const l_db = try self.cachedWeight(levels);
            try self.ensureDeviceBuffer(&self.w4a8_i8, rows * cols);
            const threads = rows * cols / 4;
            try self.dualElems("w6a8_decode", p_db, self.w4a8_i8, s_db, l_db, .{ @intCast(threads), @intCast(cols), @intCast(group_size), 0, 0, 0, 0 }, .{ 0, 0 }, threads);
            return self.w4a8_i8;
        }
        std.debug.assert(levels.len == 256 * 16);
        std.debug.assert(packed_bytes.len == rows * cols / 2);
        std.debug.assert(s_rel.len == rows * cols / group_size);
        // The kernel reads FOUR packed bytes per thread and so loads one group scale per
        // thread; that is only valid when a u32 of packed bytes (8 columns, 8-aligned)
        // lies inside one group. `dit_cuda` gates on the same predicate.
        std.debug.assert(group_size % 8 == 0);
        const p_db = try self.cachedWeight(packed_bytes);
        const s_db = try self.cachedWeight(s_rel);
        const l_db = try self.cachedWeight(levels);
        // Sized here rather than grown mid-forward where possible; growth syncs the
        // stream (see ensureDeviceBuffer), so it is safe either way, just not free.
        try self.ensureDeviceBuffer(&self.w4a8_i8, rows * cols);
        const f = try self.eltFn(elt.w4a8_decode_ptx, "w4a8_decode");
        const threads = rows * cols / 8; // 8 elements (4 packed bytes) per thread
        try self.eltLaunch(f, p_db, s_db, l_db, self.w4a8_i8, .{
            @intCast(threads), @intCast(group_size / 8), 0, 0, 0, 0,
        }, .{ 0, 0 }, threads);
        return self.w4a8_i8;
    }

    fn opI8GemmDev(self: *Backend, y: DeviceBuffer, w_db: DeviceBuffer, weight_scale: []const f32, rows: usize, bias: ?[]const f32) Error!void {
        const ws_db = try self.cachedWeight(std.mem.sliceAsBytes(weight_scale));
        return self.opI8GemmDevWs(y, w_db, ws_db, rows, bias);
    }

    /// `opI8GemmDev` when the per-output-row weight scale is ALREADY on the device
    /// rather than a host slice to be uploaded and cached. That is the case when the
    /// weight was decoded on the GPU this call, so its scale was computed there too.
    fn opI8GemmDevWs(self: *Backend, y: DeviceBuffer, w_db: DeviceBuffer, ws_db: DeviceBuffer, rows: usize, bias: ?[]const f32) Error!void {
        const bias_ptr = try self.epilogueBias(bias, rows);
        self.ptic();
        defer self.ptoc(.matmul);
        if (self.kernels == .libs) return self.opI8GemmLibs(y, w_db, ws_db, rows, bias_ptr);
        return self.launchFused(.s8, y, w_db, ws_db, 1.0, rows, bias_ptr);
    }

    /// fp8 e4m3 GEMM against the last `opF8Prep`: y = prepped @ Wᵀ * act_scale[row] *
    /// `scale` (+ bias), the weight read as stored. Both arms run the hand kernel.
    pub fn opF8Gemm(self: *Backend, y: DeviceBuffer, w_bytes: []const u8, scale: f32, rows: usize, bias: ?[]const f32) Error!void {
        const w_db = try self.cachedWeight(w_bytes);
        self.hold(w_db);
        defer self.unhold();
        const bias_ptr = try self.epilogueBias(bias, rows);
        self.ptic();
        defer self.ptoc(.matmul);
        return self.launchFused(.e4m3, y, w_db, null, scale, rows, bias_ptr);
    }

    // ---- int4 (W4A4) GEMM pair ----------------------------------------------

    fn i4prepFn(self: *Backend, cols: usize, vec: bool) Error!cu.CUfunction {
        const key = cols | (if (vec) @as(usize, 1) << 50 else 0);
        if (self.i4_prep_mods.get(key)) |f| return f;
        // Distinguish the two failures: `UnsupportedWidth` means the FWHT would give
        // each thread zero butterflies (cols < 1024), which is a silent non-rotation the
        // generator now refuses, reporting it as OutOfMemory would send a reader after
        // memory. No live linear is that narrow (the narrowest here is 1024).
        const ptx = kernels.buildPrep(self.gpa, cols, .s4, .f32, .none, 0, true, false, .{ .vec = vec }) catch |e| switch (e) {
            error.UnsupportedWidth => {
                std.log.err("prep: {d}-wide reduction is narrower than one convrot group per thread", .{cols});
                return error.UnsupportedWidth;
            },
            else => return error.OutOfMemory,
        };
        defer self.gpa.free(ptx);
        var mod = self.ctx.loadModule(ptx) catch return error.CudaError;
        const f = mod.getFunction(self.ctx, "i4prep") catch return error.CudaError;
        self.ctx.setMaxDynamicShared(f, kernels.prepSharedBytes(cols, false)) catch return error.CudaError;
        self.i4_prep_owned.append(self.gpa, mod) catch return error.OutOfMemory;
        self.i4_prep_mods.put(self.gpa, key, f) catch return error.OutOfMemory;
        return f;
    }

    /// int4 (W4A4) analogue of opI8Prep: rotate + per-row dynamic quantize
    /// x[m][cols] to s4 [-8,7], nibble-packed 2/byte -> i8_x (reused as the
    /// packed-s4 activation scratch) + i8_scale (per-row f32), padding m up to
    /// 128. Consumed by opI4Gemm. (The i8_* state is a homogeneous checkpoint's
    /// single "prepped activation" slot, a run is all-i8 or all-i4.)
    pub fn opI4Prep(self: *Backend, x: DeviceBuffer, m: usize, cols: usize) Error!void {
        self.ptic();
        defer self.ptoc(.prep);
        const mpad = std.mem.alignForward(usize, m, 128);
        const qbytes = cols / 2; // packed s4 bytes per row
        try self.ensureDeviceBuffer(&self.i8_x, mpad * qbytes);
        try self.ensureDeviceBuffer(&self.i8_scale, mpad * 4);
        if (mpad > m) {
            const pad = mpad - m;
            self.ctx.memsetD8Async(.{ .ptr = self.i8_x.ptr() + @as(u64, @intCast(m * qbytes)), .bytes = @intCast(pad * qbytes) }, 0, pad * qbytes) catch return error.CudaError;
            self.ctx.memsetD32Async(.{ .ptr = self.i8_scale.ptr() + @as(u64, @intCast(m * 4)), .bytes = @intCast(pad * 4) }, 0, pad) catch return error.CudaError;
        }
        const f = try self.i4prepFn(cols, vecPrep(x));
        var px = x.ptr();
        var pq = self.i8_x.ptr();
        var pas = self.i8_scale.ptr();
        var pp = [_]?*anyopaque{ @ptrCast(&px), @ptrCast(&pq), @ptrCast(&pas) };
        self.ctx.launch(f, .{ @intCast(m), 1, 1 }, .{ 256, 1, 1 }, @intCast(kernels.prepSharedBytes(cols, false)), &pp) catch return error.CudaError;
        self.i8_m = m;
        self.i8_mpad = mpad;
        self.i8_cols = cols;
    }

    /// int4 GEMM + fused rescale against the last opI4Prep. `w_bytes` are the
    /// packed-s4 weight [rows][cols/2]; layout/params match opI8Gemm exactly
    /// (the m16n8k64.s4 kernel derives the k/2 byte stride from the element k).
    pub fn opI4Gemm(self: *Backend, y: DeviceBuffer, w_bytes: []const u8, weight_scale: []const f32, rows: usize, bias: ?[]const f32) Error!void {
        const w_db = try self.cachedWeight(w_bytes);
        const ws_db = try self.cachedWeight(std.mem.sliceAsBytes(weight_scale));
        return self.opI4GemmDevWs(y, w_db, ws_db, rows, bias);
    }

    /// The device address of an int GEMM epilogue's bias, 0 for none. Cached by host
    /// pointer like a weight, and uploaded whole: an array shared by two widths would
    /// otherwise be served at whichever width came first.
    fn epilogueBias(self: *Backend, bias: ?[]const f32, rows: usize) Error!u64 {
        const b = bias orelse return 0;
        std.debug.assert(b.len >= rows);
        return (try self.cachedWeight(std.mem.sliceAsBytes(b))).ptr();
    }

    /// `opI4Gemm` when the packed weight and its per-row scale are ALREADY on the
    /// device, which is the case when both were produced there this call.
    fn opI4GemmDevWs(self: *Backend, y: DeviceBuffer, w_db: DeviceBuffer, ws_db: DeviceBuffer, rows: usize, bias: ?[]const f32) Error!void {
        const bias_ptr = try self.epilogueBias(bias, rows);
        self.ptic();
        defer self.ptoc(.matmul);
        return self.launchFused(.s4, y, w_db, ws_db, 1.0, rows, bias_ptr);
    }

    // ---- eltwise / attention (correctness-first f32 kernels) ----------------

    // --- decode-graph support (CUDA graphs) ----------------

    /// Lazy-load the decode-state module (one g_state global shared by the
    /// graph-mode kernel entries) and resolve its pieces.
    fn stateSetup(self: *Backend) Error!void {
        if (self.state_ptr != 0) return;
        var mod = self.ctx.loadModule(elt.decode_state_ptx) catch return error.CudaError;
        self.elt_mods.append(self.gpa, mod) catch return error.OutOfMemory;
        var sz: usize = 0;
        self.ctx.check(self.ctx.api.cuModuleGetGlobal(&self.state_ptr, &sz, mod.mod, "g_state"), "cuModuleGetGlobal") catch return error.CudaError;
        std.debug.assert(sz == 8);
        self.f_kv_append_s = mod.getFunction(self.ctx, "kv_append_s") catch return error.CudaError;
        self.f_kv_append_s_f16 = mod.getFunction(self.ctx, "kv_append_s_f16") catch return error.CudaError;
        self.f_kv_append_s_q8 = mod.getFunction(self.ctx, "kv_append_s_q8") catch return error.CudaError;
        self.f_rope_half_s = mod.getFunction(self.ctx, "rope_half_s") catch return error.CudaError;
        self.f_attn_split_s = mod.getFunction(self.ctx, "attn_split_s") catch return error.CudaError;
        self.f_attn_split_s_f16 = mod.getFunction(self.ctx, "attn_split_s_f16") catch return error.CudaError;
        self.f_attn_split_s_q8 = mod.getFunction(self.ctx, "attn_split_s_q8") catch return error.CudaError;
        self.f_attn_split_h256_s = mod.getFunction(self.ctx, "attn_split_h256_s") catch return error.CudaError;
        self.f_attn_split_h256_s_f16 = mod.getFunction(self.ctx, "attn_split_h256_s_f16") catch return error.CudaError;
        self.f_attn_split_h256_s_q8 = mod.getFunction(self.ctx, "attn_split_h256_s_q8") catch return error.CudaError;
    }

    /// Write the per-token dynamic state ({token id, cache position}) the
    /// graph-mode kernels read. Synchronous 8-byte upload; the legacy null
    /// stream orders it before the following graph launch.
    pub fn setDecodeState(self: *Backend, token: u32, pos0: u32) Error!void {
        try self.stateSetup();
        const state = [2]u32{ token, pos0 };
        self.ctx.check(self.ctx.api.cuMemcpyHtoD(self.state_ptr, &state, 8), "cuMemcpyHtoD state") catch return error.CudaError;
    }

    /// Capture everything launched between begin and end on the compute
    /// stream into an executable graph.
    pub fn graphCaptureBegin(self: *Backend) Error!void {
        self.ctx.check(self.ctx.api.cuStreamBeginCapture(self.ctx.stream, 0), "cuStreamBeginCapture") catch return error.CudaError;
        self.capturing = true;
    }

    pub fn graphCaptureEnd(self: *Backend) Error!cu.CUgraphExec {
        self.capturing = false;
        var graph: cu.CUgraph = null;
        self.ctx.check(self.ctx.api.cuStreamEndCapture(self.ctx.stream, &graph), "cuStreamEndCapture") catch return error.CudaError;
        defer _ = self.ctx.api.cuGraphDestroy(graph);
        var exec: cu.CUgraphExec = null;
        self.ctx.check(self.ctx.api.cuGraphInstantiateWithFlags(&exec, graph, 0), "cuGraphInstantiate") catch return error.CudaError;
        return exec;
    }

    pub fn graphLaunch(self: *Backend, exec: cu.CUgraphExec) Error!void {
        self.ctx.check(self.ctx.api.cuGraphLaunch(exec, self.ctx.stream), "cuGraphLaunch") catch return error.CudaError;
    }

    pub fn graphDestroy(self: *Backend, exec: cu.CUgraphExec) void {
        _ = self.ctx.api.cuGraphExecDestroy(exec);
    }

    /// Whether `opEmbedGather` reads an embedding table stored at `dt`.
    pub fn embedGatherSupported(dt: dtypes.DType) bool {
        return dt.isBlockQuant() or dt == .f32 or dt == .f16 or dt == .bf16;
    }

    /// x[r][i] = scale * embed[ids[r]][i], f32, for the `rows` u32 ids in `ids`; the
    /// table is `cols` wide and keeps its storage dtype on the device.
    pub fn opEmbedGather(self: *Backend, dt: dtypes.DType, x: DeviceBuffer, embed_bytes: []const u8, cols: usize, ids: DeviceBuffer, rows: usize, scale: f32) Error!void {
        // The kernels address the table in u32 bytes (block quants) or elements (dense).
        const span = if (dt.isBlockQuant()) embed_bytes.len else embed_bytes.len / dt.storageBytes(1);
        if (span > std.math.maxInt(u32)) return error.UnsupportedWidth;
        const w_db = try self.cachedWeight(embed_bytes);
        const tbl = try self.iqTable(dt);
        const n = rows * cols;
        const u = [7]u32{ @intCast(n), @intCast(cols), 0, 0, 0, 0, 0 };
        switch (dt) {
            // f1 = 0: no weight noise on a lookup.
            inline else => |t| if (comptime !embedGatherSupported(t)) return error.UnsupportedDtype else try self.dualElems("embed_gather_" ++ @tagName(t), w_db, x, tbl, ids, u, .{ scale, 0 }, n),
        }
    }

    /// Graph-mode ops: parameter-identical to their twins except the dynamic
    /// value comes from g_state (see elt.decode_state_ptx).
    /// `opEmbedGather` of the one row g_state[0] names.
    pub fn opEmbedGatherState(self: *Backend, dt: dtypes.DType, x: DeviceBuffer, embed_bytes: []const u8, cols: usize) Error!void {
        try self.stateSetup();
        try self.opEmbedGather(dt, x, embed_bytes, cols, .{ .buf = @fromBackingInt(self.state_ptr), .size = 4 }, 1, 1.0);
    }

    /// dst[base + pos0*stride + i] = src[i], pos0 from g_state (graph-safe
    /// KV appends and tap-row snapshots). q8_0 quantizes on append: one thread
    /// per 32-element block (count/stride/base stay element counts).
    pub fn opKvAppendS(self: *Backend, dst: DeviceBuffer, src: DeviceBuffer, count: usize, stride: usize, base: usize, kv_fmt: KvFmt) Error!void {
        if (kv_fmt == .q8_0) {
            std.debug.assert(count % 32 == 0 and stride % 32 == 0 and base % 32 == 0);
            const blocks = count / 32;
            try self.eltLaunch(self.f_kv_append_s_q8, src, dst, null, null, .{ @intCast(blocks), @intCast(stride), @intCast(base), 0, 0, 0 }, .{ 0, 0 }, blocks);
            return;
        }
        const f = if (kv_fmt == .f16) self.f_kv_append_s_f16 else self.f_kv_append_s;
        try self.eltLaunch(f, src, dst, null, null, .{ @intCast(count), @intCast(stride), @intCast(base), 0, 0, 0 }, .{ 0, 0 }, count);
    }

    /// im2col for a stride-1 dilated 1-D conv over channel-last `[in_len][ci]`:
    /// `patch[out_len][k*ci]`, column order `(tap, in_ch)`. See `dual/elt.zig` im2col1d
    /// for why that order and not the weight's own.
    ///
    /// Stride 1 only. Every ungrouped conv in the BigVGAN decoder is stride 1; the
    /// strided ones are the transposed convs and the per-channel kaiser filters,
    /// which have their own kernels.
    /// Channel-last 1-D im2col: `patch[t][tap][ci]` from `src[len][ci]`, zero
    /// outside. `stride` and `t0` ride in the f32 slots because all six u32 slots
    /// are taken; stride is 1 for every length-preserving conv and `2 * stride == k`
    /// for the audio encoder's downsampling ones.
    ///
    /// `t0` is the first OUTPUT row this call fills, so a caller can band the patch
    /// matrix. Banding cannot be done by shifting `src` instead: the left padding is
    /// an index clamp against the real input start, and a shifted pointer would
    /// zero-pad in the middle of the signal.
    pub fn opIm2col1d(self: *Backend, src: DeviceBuffer, patch: DeviceBuffer, t0: usize, out_len: usize, k: usize, ci: usize, in_len: usize, dilation: usize, padding: usize, stride: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        std.debug.assert(stride >= 1);
        const plen = k * ci;
        const total = out_len * plen;
        try self.dualElems("im2col1d", src, patch, null, null, .{ @intCast(total), @intCast(plen), @intCast(ci), @intCast(in_len), @intCast(dilation), @intCast(padding), 0 }, .{ @floatFromInt(stride), @floatFromInt(t0) }, total);
    }

    /// Channel-last 3-D im2col with reflect spatial and causal temporal padding.
    /// `params` is a device u32[15] of the volume's shape, the same for every band;
    /// `t0` is the band's first output row. See `dual/elt.zig` `im2col3d`.
    pub fn opIm2col3d(self: *Backend, src: DeviceBuffer, patch: DeviceBuffer, params: DeviceBuffer, t0: usize, rows: usize, cols: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        const total = rows * cols;
        try self.dualElems("im2col3d", src, patch, params, null, .{ @intCast(total), 0, 0, 0, 0, 0, 0 }, .{ @floatFromInt(t0), 0 }, total);
    }

    /// The audio ENCODER's `Snake1d`, channel-last and in place: `x += sin(a*x)^2 /
    /// (a + 1e-9)` with alpha doing double duty as beta. Distinct from
    /// `opAaUpSnake`'s `SnakeBeta`, whose parameters are log-scale and separate.
    pub fn opSnake1dCa(self: *Backend, x: DeviceBuffer, alpha: DeviceBuffer, len: usize, ch: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        const total = len * ch;
        try self.dualElems("snake1d_ca", x, alpha, null, null, .{ @intCast(total), @intCast(ch), 0, 0, 0, 0, 0 }, .{ 0, 0 }, total);
    }

    /// Mean over attention heads, then `adaptive_avg_pool1d` along the FEATURE axis
    /// to `out_dim`. `src` is `[rows][heads * hd]`, `out` is `[rows][out_dim]`.
    pub fn opMeanHeadsPool(self: *Backend, src: DeviceBuffer, out: DeviceBuffer, rows: usize, heads: usize, hd: usize, out_dim: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        std.debug.assert(out_dim > 0 and hd >= out_dim);
        const total = rows * out_dim;
        try self.dualElems("mean_heads_pool", src, out, null, null, .{ @intCast(total), @intCast(out_dim), @intCast(heads), @intCast(hd), 0, 0, 0 }, .{ 0, 0 }, total);
    }

    /// BigVGAN's anti-aliased activation, first half: replicate-pad + kaiser-sinc
    /// upsample x2 + SnakeBeta, fused, channel-last. `snake` is
    /// `(exp(alpha), 1/(exp(beta)+1e-9))` interleaved per channel — already
    /// exponentiated, since the checkpoint stores log scale.
    pub fn opAaUpSnake(self: *Backend, src: DeviceBuffer, out: DeviceBuffer, filter: DeviceBuffer, snake: DeviceBuffer, len: usize, ch: usize, k: usize, pad: usize, pad_left: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        const total = 2 * len * ch;
        try self.dualElems("aa_up_snake", src, out, filter, snake, .{ @intCast(total), @intCast(ch), @intCast(len), @intCast(k), @intCast(pad), @intCast(pad_left), 0 }, .{ 0, 0 }, total);
    }

    /// Second half: replicate-pad + kaiser-sinc downsample x2, channel-last.
    /// `pad_left` is the ASYMMETRIC left constant (`k/2 - 1` for an even kernel).
    pub fn opAaDown(self: *Backend, up: DeviceBuffer, out: DeviceBuffer, filter: DeviceBuffer, out_len: usize, up_len: usize, ch: usize, k: usize, pad_left: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        const total = out_len * ch;
        try self.dualElems("aa_down", up, out, filter, null, .{ @intCast(total), @intCast(ch), @intCast(up_len), @intCast(k), @intCast(pad_left), 0, 0 }, .{ 0, 0 }, total);
    }

    /// Ungrouped 1-D transposed convolution, channel-last. `w` is permuted to
    /// `[k][in_ch][out_ch]` (PyTorch stores `[in_ch][out_ch][k]`).
    pub fn opConvT1dCa(self: *Backend, x: DeviceBuffer, out: DeviceBuffer, w: DeviceBuffer, bias: DeviceBuffer, out_len: usize, out_ch: usize, in_ch: usize, in_len: usize, k: usize, stride: usize, padding: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        const total = out_len * out_ch;
        try self.dualElems("convt1d_ca", x, out, w, bias, .{ @intCast(total), @intCast(out_ch), @intCast(in_ch), @intCast(in_len), @intCast(k), @intCast(stride), 0 }, .{ @floatFromInt(padding), 0 }, total);
    }

    /// dst[dst_off + i] = src[src_off + i] as a kernel, usable inside
    /// recorded batches and graph captures (unlike the null-stream memcpy).
    /// Elements of `dst`'s width; `src` must share it.
    pub fn opCopyOff(self: *Backend, dst: DeviceBuffer, dst_off_elems: usize, src: DeviceBuffer, src_off_elems: usize, count: usize) Error!void {
        std.debug.assert(src.dt.bytes() == dst.dt.bytes());
        const h16 = dst.dt != .f32;
        // A 16-bit copy moves whole words: offsets and count must be even.
        if (h16) std.debug.assert(count % 2 == 0 and dst_off_elems % 2 == 0 and src_off_elems % 2 == 0);
        const sh: u1 = @intFromBool(h16);
        try self.dualElems("copy", src, dst, null, null, .{ @intCast(count >> sh), 0, @intCast(dst_off_elems >> sh), @intCast(src_off_elems >> sh), 0, 0, 0 }, .{ 0, 0 }, count >> sh);
    }

    pub fn opRopeHalfS(self: *Backend, qk: DeviceBuffer, freqs: DeviceBuffer, n_heads: usize, half: usize, sin_off: usize) Error!void {
        const total = n_heads * half;
        try self.eltLaunch(self.f_rope_half_s, qk, null, freqs, null, .{ @intCast(total), @intCast(half), @intCast(sin_off), @intCast(n_heads), 0, 0 }, .{ 0, 0 }, total);
    }

    pub fn opAttnDecodeSGraph(self: *Backend, q: DeviceBuffer, k: DeviceBuffer, v: DeviceBuffer, out: DeviceBuffer, scratch: DeviceBuffer, n_heads: usize, kv_heads: usize, hd: usize, nsplit: usize, scale: f32, kv_fmt: KvFmt) Error!void {
        std.debug.assert(hd == 128 or hd == 256);
        const f_split = if (hd == 128) switch (kv_fmt) {
            .f32 => self.f_attn_split_s,
            .f16 => self.f_attn_split_s_f16,
            .q8_0 => self.f_attn_split_s_q8,
        } else switch (kv_fmt) {
            .f32 => self.f_attn_split_h256_s,
            .f16 => self.f_attn_split_h256_s_f16,
            .q8_0 => self.f_attn_split_h256_s_q8,
        };
        try self.eltLaunch(f_split, q, k, v, scratch, .{ 0, @intCast(n_heads), @intCast(kv_heads), @intCast(hd), @intCast(nsplit), 1 }, .{ scale, 0 }, n_heads * nsplit * 32);
        const f_merge = try self.eltFn(elt.attn_merge_ptx, "attn_merge");
        try self.eltLaunch(f_merge, scratch, out, null, null, .{ @intCast(n_heads), @intCast(hd), @intCast(nsplit), 0, 0, 0 }, .{ 0, 0 }, n_heads * hd);
    }

    fn eltFn(self: *Backend, ptx: [:0]const u8, entry: [:0]const u8) Error!cu.CUfunction {
        const key = @intFromPtr(ptx.ptr);
        if (self.elt_fns.get(key)) |f| return f;
        var mod = self.ctx.loadModule(ptx) catch return error.CudaError;
        const f = mod.getFunction(self.ctx, entry) catch return error.CudaError;
        self.elt_mods.append(self.gpa, mod) catch return error.OutOfMemory;
        self.elt_fns.put(self.gpa, key, f) catch return error.OutOfMemory;
        return f;
    }

    /// One entry of the dual-target module, JIT'd once per process on first use.
    fn dualFn(self: *Backend, entry: [:0]const u8) Error!cu.CUfunction {
        if (self.dual_fns.get(entry)) |f| return f;
        if (self.dual_mod == null) self.dual_mod = self.ctx.loadModule(dual_ptx) catch return error.CudaError;
        const f = self.dual_mod.?.getFunction(self.ctx, entry) catch return error.CudaError;
        self.dual_fns.put(self.gpa, entry, f) catch return error.OutOfMemory;
        return f;
    }

    /// Launch one dual-target entry over `groups` workgroups of its table width.
    fn dualLaunch(self: *Backend, comptime entry: [:0]const u8, b0: ?DeviceBuffer, b1: ?DeviceBuffer, b2: ?DeviceBuffer, b3: ?DeviceBuffer, u: [7]u32, fp: [2]f32, groups: usize) Error!void {
        const f = try self.dualFn(entry);
        var p0: cu.CUdeviceptr = if (b0) |bb| bb.ptr() else 0;
        var p1: cu.CUdeviceptr = if (b1) |bb| bb.ptr() else 0;
        var p2: cu.CUdeviceptr = if (b2) |bb| bb.ptr() else 0;
        var p3: cu.CUdeviceptr = if (b3) |bb| bb.ptr() else 0;
        var uu = u;
        var ff = fp;
        var params = [_]?*anyopaque{
            @ptrCast(&p0),    @ptrCast(&p1),    @ptrCast(&p2),    @ptrCast(&p3),
            @ptrCast(&uu[0]), @ptrCast(&uu[1]), @ptrCast(&uu[2]), @ptrCast(&uu[3]),
            @ptrCast(&uu[4]), @ptrCast(&uu[5]), @ptrCast(&uu[6]), @ptrCast(&ff[0]),
            @ptrCast(&ff[1]),
        };
        const wg = comptime dual_table.wgOf(entry);
        self.ctx.launch(f, .{ @intCast(groups), 1, 1 }, .{ wg, 1, 1 }, 0, &params) catch return error.CudaError;
    }

    /// `dualLaunch` for an element kernel: one thread per element.
    fn dualElems(self: *Backend, comptime entry: [:0]const u8, b0: ?DeviceBuffer, b1: ?DeviceBuffer, b2: ?DeviceBuffer, b3: ?DeviceBuffer, u: [7]u32, fp: [2]f32, total: usize) Error!void {
        const wg = comptime dual_table.wgOf(entry);
        try self.dualLaunch(entry, b0, b1, b2, b3, u, fp, (total + wg - 1) / wg);
    }

    /// dst[dst_off + i] = src[i] for `n` elements, each side at its own dtype (one of
    /// them f32 when they differ), one element per thread.
    pub fn opCast(self: *Backend, src: DeviceBuffer, dst: DeviceBuffer, n: usize, dst_off: usize) Error!void {
        std.debug.assert(src.dt == dst.dt or src.dt == .f32 or dst.dt == .f32);
        switch (src.dt) {
            inline else => |i| switch (dst.dt) {
                inline else => |o| if (i != o and i != .f32 and o != .f32) unreachable else try self.dualElems(comptime dual_table.copyName(i, o), src, dst, null, null, .{ @intCast(n), 0, @intCast(dst_off), 0, 0, 0, 0 }, .{ 0, 0 }, n),
            },
        }
    }

    /// `dualElems` on the instance of a dtype-generic body at `dt`.
    fn dualElemsAt(self: *Backend, comptime base: []const u8, dt: Dt, b0: ?DeviceBuffer, b1: ?DeviceBuffer, b2: ?DeviceBuffer, b3: ?DeviceBuffer, u: [7]u32, fp: [2]f32, total: usize) Error!void {
        switch (dt) {
            inline else => |d| try self.dualElems(comptime dual_table.typedName(base, d), b0, b1, b2, b3, u, fp, total),
        }
    }

    fn dualRowsAt(self: *Backend, comptime base: []const u8, dt: Dt, b0: ?DeviceBuffer, b1: ?DeviceBuffer, b2: ?DeviceBuffer, b3: ?DeviceBuffer, u: [7]u32, fp: [2]f32, rows: usize) Error!void {
        switch (dt) {
            inline else => |d| try self.dualRows(comptime dual_table.typedName(base, d), b0, b1, b2, b3, u, fp, rows),
        }
    }

    /// `dualLaunch` for a kernel writing f16 pairs: one thread per two elements.
    fn dualPairs(self: *Backend, comptime entry: [:0]const u8, b0: ?DeviceBuffer, b1: ?DeviceBuffer, b2: ?DeviceBuffer, b3: ?DeviceBuffer, u: [7]u32, fp: [2]f32, elems: usize) Error!void {
        try self.dualElems(entry, b0, b1, b2, b3, u, fp, (elems + 1) / 2);
    }

    /// f32 -> f16 over `guard` elements, the first `real` converted and the rest
    /// zero; `guard` must be even (f16 pairs).
    fn cvtF32ToH16(self: *Backend, src: DeviceBuffer, dst: DeviceBuffer, guard: usize, real: usize) Error!void {
        std.debug.assert(guard % 2 == 0);
        try self.dualElems("f32_to_h16", src, null, null, dst, .{ @intCast(guard / 2), @intCast(real), 0, 0, 0, 0, 0 }, .{ 1.0, 0 }, guard / 2);
    }

    /// f32 -> bf16 over `n` elements. bf16 carries f32's exponent range, so this
    /// cannot overflow the way the f16 cast can; it drops mantissa bits instead.
    pub fn cvtF32ToBf16(self: *Backend, src: DeviceBuffer, dst: DeviceBuffer, n: usize) Error!void {
        std.debug.assert(n % 2 == 0);
        try self.pad2d("pad_bf16", src, dst, n, n, 1, n, 1.0);
    }

    /// bf16 -> f32 over `n` elements, widening back to an f32 activation stream.
    pub fn cvtBf16ToF32(self: *Backend, src: DeviceBuffer, dst: DeviceBuffer, n: usize) Error!void {
        try self.dualElems("bf16_to_f32", src, dst, null, null, .{ @intCast(n), @intCast(n), 0, 0, 0, 0, 0 }, .{ 0, 0 }, n);
    }

    /// Tight [rows][cols] -> [*][cols_pad] 16-bit rows over `total` elements, zero in
    /// the pads, scaled by `scale`. `entry` picks the source and destination widths
    /// (`pad_h16`, `pad_bf16`, each over an f32, f16 or bf16 source); `cols_pad`
    /// must be even.
    fn pad2d(self: *Backend, comptime entry: [:0]const u8, src: DeviceBuffer, dst: DeviceBuffer, total: usize, cols_pad: usize, rows: usize, cols: usize, scale: f32) Error!void {
        try self.pad2dLd(entry, src, dst, total, cols_pad, rows, cols, 0, scale);
    }

    /// `pad2d` from source rows `src_ld` elements apart; 0 means `cols`.
    fn pad2dLd(self: *Backend, comptime entry: [:0]const u8, src: DeviceBuffer, dst: DeviceBuffer, total: usize, cols_pad: usize, rows: usize, cols: usize, src_ld: usize, scale: f32) Error!void {
        std.debug.assert(cols_pad % 2 == 0 and total % 2 == 0);
        std.debug.assert(src_ld == 0 or src_ld >= cols);
        try self.dualElems(entry, src, null, null, dst, .{ @intCast(total / 2), @intCast(cols), @intCast(cols_pad), @intCast(rows), @intCast(src_ld), 0, 0 }, .{ scale, 0 }, total / 2);
    }

    /// `pad2dLd` from `src` at its own dtype, `base` naming the output width.
    fn pad2dAt(self: *Backend, comptime base: []const u8, src: DeviceBuffer, dst: DeviceBuffer, total: usize, cols_pad: usize, rows: usize, cols: usize, src_ld: usize, scale: f32) Error!void {
        switch (src.dt) {
            inline else => |d| try self.pad2dLd(comptime dual_table.typedName(base, d), src, dst, total, cols_pad, rows, cols, src_ld, scale),
        }
    }

    /// `pad2dAt` to a 16-bit operand `op` (f16 or bf16).
    fn pad2dTo(self: *Backend, op: Dt, src: DeviceBuffer, dst: DeviceBuffer, total: usize, cols_pad: usize, rows: usize, cols: usize, src_ld: usize, scale: f32) Error!void {
        if (op == .bf16) return self.pad2dAt("pad_bf16", src, dst, total, cols_pad, rows, cols, src_ld, scale);
        std.debug.assert(op == .f16);
        try self.pad2dAt("pad_h16", src, dst, total, cols_pad, rows, cols, src_ld, scale);
    }

    /// `dualLaunch` for a row kernel: one subgroup per row, striding.
    /// Move each row of `x` along a unit direction (`dit.ActSteer`). `dir_off` is
    /// where this block's direction starts in `dirs`.
    pub fn actSteer(
        self: *Backend,
        x: DeviceBuffer,
        dirs: DeviceBuffer,
        rows: usize,
        dim: usize,
        dir_off: usize,
        row_off: usize,
        add_op: bool,
        keep_norm: bool,
        scale: f32,
    ) Error!void {
        try self.dualRowsAt("act_steer", x.dt, x, null, dirs, null, .{
            @intCast(rows),
            @intCast(dim),
            @intFromBool(add_op),
            @intFromBool(keep_norm),
            @intCast(dir_off),
            @intCast(row_off),
            0,
        }, .{ scale, 0 }, rows);
    }

    fn dualRows(self: *Backend, comptime entry: [:0]const u8, b0: ?DeviceBuffer, b1: ?DeviceBuffer, b2: ?DeviceBuffer, b3: ?DeviceBuffer, u: [7]u32, fp: [2]f32, rows: usize) Error!void {
        try self.dualLaunch(entry, b0, b1, b2, b3, u, fp, dual_table.rowGroups(rows));
    }

    fn eltLaunch(self: *Backend, f: cu.CUfunction, b0: ?DeviceBuffer, b1: ?DeviceBuffer, b2: ?DeviceBuffer, b3: ?DeviceBuffer, u: [6]u32, fp: [2]f32, total: usize) Error!void {
        var p0: cu.CUdeviceptr = if (b0) |b| b.ptr() else 0;
        var p1: cu.CUdeviceptr = if (b1) |b| b.ptr() else 0;
        var p2: cu.CUdeviceptr = if (b2) |b| b.ptr() else 0;
        var p3: cu.CUdeviceptr = if (b3) |b| b.ptr() else 0;
        var uu = u;
        var ff = fp;
        var params = [_]?*anyopaque{
            @ptrCast(&p0),    @ptrCast(&p1),    @ptrCast(&p2),    @ptrCast(&p3),
            @ptrCast(&uu[0]), @ptrCast(&uu[1]), @ptrCast(&uu[2]), @ptrCast(&uu[3]),
            @ptrCast(&uu[4]), @ptrCast(&uu[5]), @ptrCast(&ff[0]), @ptrCast(&ff[1]),
        };
        const grid: u32 = @intCast((total + 255) / 256);
        self.ctx.launch(f, .{ grid, 1, 1 }, .{ 256, 1, 1 }, 0, &params) catch return error.CudaError;
    }

    /// out = x*inv*mod[premul+c] + mod[shift+c], inv=1/sqrt(mean(x^2)+eps). Fused
    /// rmsnorm + AdaLN modulation, one thread per row.
    pub fn rmsMod(self: *Backend, x: DeviceBuffer, out: DeviceBuffer, mod: DeviceBuffer, rows: usize, dim: usize, premul_off: usize, shift_off: usize, eps: f32) Error!void {
        return self.rmsModRows(x, out, mod, rows, dim, premul_off, shift_off, eps, null, 0);
    }

    /// `rmsMod` with a PER-ROW modulation row: `idx` is `rows` u32 label indices and
    /// each row's offsets become `off + idx[row] * idx_stride`. This is what a
    /// denoise mask needs -- it relabels rows inside one segment, so a scalar
    /// offset per launch would mean one launch per run of equal labels, which for a
    /// spatial mask is thousands of launches of a few rows each.
    ///
    /// `idx == null` is the ordinary uniform-segment path and costs one predicated
    /// branch per block.
    pub fn rmsModRows(self: *Backend, x: DeviceBuffer, out: DeviceBuffer, mod: DeviceBuffer, rows: usize, dim: usize, premul_off: usize, shift_off: usize, eps: f32, idx: ?DeviceBuffer, idx_stride: usize) Error!void {
        return self.rmsModRowsAt(x, 0, out, 0, mod, rows, dim, premul_off, shift_off, eps, idx, 0, idx_stride);
    }

    /// `rmsModRows` over a row RANGE: `x_row`/`out_row`/`idx_row` are row offsets
    /// into their buffers. A CUDA caller could offset the pointer instead, but a
    /// Vulkan `DeviceBuffer` is a handle with nowhere to put one, so the offsets are
    /// kernel arguments and both backends drive the same launch.
    pub fn rmsModRowsAt(self: *Backend, x: DeviceBuffer, x_row: usize, out: DeviceBuffer, out_row: usize, mod: DeviceBuffer, rows: usize, dim: usize, premul_off: usize, shift_off: usize, eps: f32, idx: ?DeviceBuffer, idx_row: usize, idx_stride: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        // The kernel reads `idx` exactly when the stride is non-zero, so the two
        // must agree here: a stride with no buffer dereferences a null pointer on
        // the device, which is an illegal access and not a wrong number.
        const stride: u32 = if (idx == null) 0 else @intCast(idx_stride);
        std.debug.assert(x.dt == out.dt);
        try self.dualRowsAt("rms_mod", x.dt, x, out, mod, idx, .{ @intCast(rows), @intCast(dim), @intCast(premul_off), @intCast(shift_off), stride, @intCast(x_row), @intCast(out_row) }, .{ eps, @floatFromInt(idx_row) }, rows);
    }

    /// out = (x - mean)*inv*mod[premul+c] + mod[shift+c], inv = 1/sqrt(var+eps).
    /// Fused weightless LayerNorm + AdaLN modulation, `anima.modulatedNorm`,
    /// one 256-thread block per row with a two-pass (deviation-based) variance.
    ///
    /// `premul` must already carry the `(1 + scale)` fold, as `rmsMod`'s does, so
    /// one host-built table serves this and Vulkan's `opLnModSg`.
    pub fn lnMod(self: *Backend, x: DeviceBuffer, out: DeviceBuffer, mod: DeviceBuffer, rows: usize, dim: usize, premul_off: usize, shift_off: usize, eps: f32) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        std.debug.assert(x.dt == out.dt);
        try self.dualRowsAt("ln_mod", x.dt, x, out, mod, null, .{ @intCast(rows), @intCast(dim), @intCast(premul_off), @intCast(shift_off), 0, 0, 0 }, .{ eps, 0 }, rows);
    }

    /// per-head RMS norm * weight, one thread per row (rows = seq*n_heads).
    /// MiniMax H3's modulation table (`dual/elt.zig` `adalnTable`) into `out`, one
    /// element a thread: `blocks` blocks of `labels` labels, `k`-wide time embeddings.
    pub fn opAdalnTable(self: *Backend, out: DeviceBuffer, w: DeviceBuffer, aux: DeviceBuffer, t_emb: DeviceBuffer, blocks: usize, labels: usize, h: usize, k: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        const total = blocks * labels * 18 * h;
        try self.dualElemsAt("adaln_table", w.dt, out, w, aux, t_emb, .{ @intCast(total), @intCast(h), @intCast(labels), @intCast(k), 0, 0, 0 }, .{ 0, 0 }, total);
    }

    /// Per-head RMSNorm then RoPE from `x` into `out` (the same buffer for in place),
    /// one pass; an f32 `x` may land in a 16-bit `out`.
    pub fn normRope(self: *Backend, x: DeviceBuffer, out: DeviceBuffer, w: DeviceBuffer, freqs: DeviceBuffer, a: dual_table.NormRope) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        std.debug.assert(x.dt == out.dt or x.dt == .f32);
        switch (x.dt) {
            inline else => |i| switch (out.dt) {
                inline else => |o| if (i != o and i != .f32) unreachable else try self.dualRows(comptime dual_table.normRopeName(i, o), x, w, freqs, out, a.u(), a.f(), a.rows),
            },
        }
    }

    pub fn qkNorm(self: *Backend, x: DeviceBuffer, out: DeviceBuffer, weight: DeviceBuffer, rows: usize, hd: usize, eps: f32) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        // A few wide rows (an LLM decode hidden norm, 1 x 2560..5376) are latency-bound
        // for one subgroup per row; the hand kernel puts a whole block on each row and
        // measures ~1.6x faster there. Everywhere else the shared kernel wins.
        std.debug.assert(x.dt == out.dt);
        if (x.dt == .f32 and (hd >= 1024 or !rms_dual)) {
            const vec_ok = hd % 4 == 0 and x.ptr() % 16 == 0 and out.ptr() % 16 == 0 and weight.ptr() % 16 == 0;
            if (vec_ok) {
                const f = try self.eltFn(elt.qk_rmsnorm_par_vec_ptx, "qk_rmsnorm_par_vec");
                return self.rowLaunch(f, x, out, weight, null, .{ @intCast(rows), @intCast(hd), 0, 0, 0, 0 }, .{ eps, 0 }, rows);
            }
            const f = try self.eltFn(elt.qk_rmsnorm_par_ptx, "qk_rmsnorm_par");
            return self.rowLaunch(f, x, out, weight, null, .{ @intCast(rows), @intCast(hd), 0, 0, 0, 0 }, .{ eps, 0 }, rows);
        }
        try self.dualRowsAt("rmsnorm", x.dt, x, out, weight, null, .{ @intCast(rows), @intCast(hd), 0, 0, 0, 0, 0 }, .{ eps, 0 }, rows);
    }

    /// `out += rmsnorm(x) * weight` in one pass, bit-identical to `qkNorm`
    /// followed by an elementwise add. `x` and `out` must be distinct f32 buffers.
    pub fn qkNormAdd(self: *Backend, x: DeviceBuffer, out: DeviceBuffer, weight: DeviceBuffer, rows: usize, hd: usize, eps: f32) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        std.debug.assert(x.dt == .f32 and out.dt == .f32 and x.ptr() != out.ptr());
        const vec_ok = hd % 4 == 0 and x.ptr() % 16 == 0 and out.ptr() % 16 == 0 and weight.ptr() % 16 == 0;
        if (vec_ok) {
            const f = try self.eltFn(elt.qk_rmsnorm_par_vec_add_ptx, "qk_rmsnorm_par_vec_add");
            return self.rowLaunch(f, x, out, weight, null, .{ @intCast(rows), @intCast(hd), 0, 0, 0, 0 }, .{ eps, 0 }, rows);
        }
        const f = try self.eltFn(elt.qk_rmsnorm_par_add_ptx, "qk_rmsnorm_par_add");
        return self.rowLaunch(f, x, out, weight, null, .{ @intCast(rows), @intCast(hd), 0, 0, 0, 0 }, .{ eps, 0 }, rows);
    }

    pub fn groupRmsNorm(self: *Backend, x: DeviceBuffer, out: DeviceBuffer, weight: DeviceBuffer, rows: usize, dim: usize, groups: usize, eps: f32) Error!void {
        std.debug.assert(groups > 0 and dim % groups == 0);
        // One group is a plain norm, which `qkNorm` gives a whole block a row when the rows
        // are few and wide (a decode's hidden norm); one subgroup there is latency-bound.
        if (groups == 1 and x.dt == out.dt) return self.qkNorm(x, out, weight, rows, dim, eps);
        self.ptic();
        defer self.ptoc(.elt);
        const group = dim / groups;
        try self.dualRows("group_rmsnorm", x, out, weight, null, .{ @intCast(rows * groups), @intCast(group), @intCast(groups), 0, 0, 0, 0 }, .{ eps, 0 }, rows * groups);
    }

    /// interleaved RoPE in place. total = rows*n_heads*half.
    pub fn rope(self: *Backend, qk: DeviceBuffer, freqs: DeviceBuffer, rows: usize, n_heads: usize, half: usize, sin_off: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        const total = rows * n_heads * half;
        try self.dualElemsAt("rope_inter", qk.dt, qk, null, freqs, null, .{ @intCast(total), @intCast(half), @intCast(sin_off), @intCast(n_heads), 0, 0, 0 }, .{ 0, 0 }, total);
    }

    /// naive GQA attention, online softmax, f32. out[q][h][c]. `causal`
    /// treats the seq_q queries as the last positions of the seq_kv keys
    /// (square when equal, text encoder; seq_q 1, KV-cached LLM decode);
    /// the DiT passes false. Heads up to 512 wide: the kernel's accumulator is a
    /// fixed local array, which a wider head overruns.
    pub fn attn(self: *Backend, q: DeviceBuffer, k: DeviceBuffer, v: DeviceBuffer, out: DeviceBuffer, seq_q: usize, seq_kv: usize, n_heads: usize, kv_heads: usize, hd: usize, scale: f32, causal: bool) Error!void {
        self.ptic();
        defer self.ptoc(.attn);
        // Causal rows line up with the LAST `seq_q` keys; a non-causal call reads all of them.
        std.debug.assert(!causal or seq_q <= seq_kv);
        if (hd > 512) return error.UnsupportedWidth;
        const f = try self.eltFn(elt.attn_ptx, "attn");
        try self.eltLaunch(f, q, k, v, out, .{ @intCast(seq_q), @intCast(n_heads), @intCast(kv_heads), @intCast(hd), @intFromBool(causal), @intCast(seq_kv) }, .{ scale, 0 }, seq_q * n_heads);
    }

    /// Block-diagonal BATCHED non-causal attention over B ragged items packed
    /// into one [total, heads*hd] (q/out) / [total, kv*hd] (k/v) activation.
    /// `bounds` is a device u32[2*total]: bounds[q]=item-start row,
    /// bounds[total+q]=item-end (exclusive) for each query row q, so query q
    /// attends only its own item's keys. One launch over all total*heads
    /// (query,head) threads (vs a per-item loop of B tiny launches) -> the
    /// parallelism short-sequence encoder attention needs to fill the GPU.
    pub fn opAttnBatched(self: *Backend, q: DeviceBuffer, k: DeviceBuffer, v: DeviceBuffer, out: DeviceBuffer, bounds: DeviceBuffer, total: usize, n_heads: usize, kv_heads: usize, hd: usize, scale: f32) Error!void {
        self.ptic();
        defer self.ptoc(.attn);
        // The accumulator is a 2 KB local array.
        if (hd > 512) return error.UnsupportedWidth;
        const f = try self.eltFn(elt.attn_batched_ptx, "attn_batched");
        var p0 = q.ptr();
        var p1 = k.ptr();
        var p2 = v.ptr();
        var p3 = out.ptr();
        var p4 = bounds.ptr();
        var uu = [6]u32{ @intCast(total), @intCast(n_heads), @intCast(kv_heads), @intCast(hd), 0, 0 };
        var ff = [2]f32{ scale, 0 };
        var params = [_]?*anyopaque{
            @ptrCast(&p0),    @ptrCast(&p1),    @ptrCast(&p2),    @ptrCast(&p3),    @ptrCast(&p4),
            @ptrCast(&uu[0]), @ptrCast(&uu[1]), @ptrCast(&uu[2]), @ptrCast(&uu[3]), @ptrCast(&uu[4]),
            @ptrCast(&uu[5]), @ptrCast(&ff[0]), @ptrCast(&ff[1]),
        };
        const grid: u32 = @intCast((total * n_heads + 255) / 256);
        self.ctx.launch(f, .{ grid, 1, 1 }, .{ 256, 1, 1 }, 0, &params) catch return error.CudaError;
    }

    /// rotate-half RoPE in place. total = rows*n_heads*half. `pos0` offsets
    /// the freqs row (rows hold absolute positions pos0.., KV-cached decode).
    pub fn ropeHalf(self: *Backend, qk: DeviceBuffer, freqs: DeviceBuffer, rows: usize, n_heads: usize, half: usize, sin_off: usize, pos0: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        const total = rows * n_heads * half;
        try self.dualElems("rope_half", qk, null, freqs, null, .{ @intCast(total), @intCast(half), @intCast(sin_off), @intCast(n_heads), @intCast(pos0), 0, 0 }, .{ 0, 0 }, total);
    }

    /// a += b in place, both at `a`'s dtype, summed in f32.
    pub fn opAdd(self: *Backend, a: DeviceBuffer, b: DeviceBuffer, total: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        std.debug.assert(a.dt == b.dt);
        try self.dualElemsAt("add", a.dt, a, b, null, null, .{ @intCast(total), 0, 0, 0, 0, 0, 0 }, .{ 0, 0 }, total);
    }

    /// a += scale * b, in place, `a` at its own dtype and `b` f32. The LoRA sidecar's
    /// accumulate, where `scale` is a runtime dial that must not be baked into a weight.
    pub fn opAddScaled(self: *Backend, a: DeviceBuffer, b: DeviceBuffer, total: usize, scale: f32) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        std.debug.assert(b.dt == .f32);
        try self.dualElemsAt("add_scaled", a.dt, a, b, null, null, .{ @intCast(total), 0, 0, 0, 0, 0, 0 }, .{ scale, 0 }, total);
    }

    /// In-place scalar multiply: a[i] *= scalar (Gemma 4 per-layer out_scale).
    pub fn opScale(self: *Backend, a: DeviceBuffer, scalar: f32, total: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        try self.dualElems("scale_f32", a, a, null, null, .{ @intCast(total), 0, 0, 0, 0, 0, 0 }, .{ scalar, 0 }, total);
    }

    pub fn opGatherRows(self: *Backend, dst: DeviceBuffer, src: DeviceBuffer, ids: DeviceBuffer, rows: usize, width: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        const total = rows * width;
        try self.dualElems("gather_rows", src, dst, ids, null, .{ @intCast(total), @intCast(width), 0, 0, 0, 0, 0 }, .{ 0, 0 }, total);
    }

    pub fn opScatterAddRows(self: *Backend, dst: DeviceBuffer, src: DeviceBuffer, ids: DeviceBuffer, scales: DeviceBuffer, rows: usize, width: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        const total = rows * width;
        try self.dualElems("scatter_add_rows", dst, src, ids, scales, .{ @intCast(total), @intCast(width), 0, 0, 0, 0, 0 }, .{ 0, 0 }, total);
    }

    /// dst[t] = sum over the token's `used` route rows of scales[r] * src[r];
    /// `slot_rows[t*used+k]` names the row. Deterministic (see `dual/elt.zig` moeCombine).
    pub fn opMoeCombine(self: *Backend, dst: DeviceBuffer, src: DeviceBuffer, slot_rows: DeviceBuffer, scales: DeviceBuffer, tokens: usize, used: usize, width: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        const total = tokens * width;
        try self.dualElems("moe_combine", dst, src, slot_rows, scales, .{ @intCast(total), @intCast(width), @intCast(used), 0, 0, 0, 0 }, .{ 0, 0 }, total);
    }

    /// Route `seq` rows of `logits` (`n_experts` wide) to their `used` best experts by
    /// sigmoid gate plus `bias`, on the device: ids as u32 words at `out[ids_off + t *
    /// used ..]`, weights at `out[w_off + t * used ..]`, normalized to their sum when
    /// `normalize`, times `scale`. The selection is `moe.route`'s.
    pub fn opMoeRoute(self: *Backend, logits: DeviceBuffer, bias: DeviceBuffer, out: DeviceBuffer, seq: usize, n_experts: usize, used: usize, normalize: bool, scale: f32, ids_off: usize, w_off: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        try self.dualRows("moe_route", logits, bias, out, null, .{ @intCast(seq), @intCast(n_experts), @intCast(used), 0, @intCast(ids_off), @intCast(w_off), @intFromBool(normalize) }, .{ scale, 0 }, seq);
    }

    /// `rows` rows of f32 `x`, `cols` wide, as the q8_1 segments the `_sdot` GEMVs read
    /// (`quant.quantizeQ81`): `cols / 32 * 10` words a row in `out`.
    pub fn opQuantizeQ81Rows(self: *Backend, x: DeviceBuffer, out: DeviceBuffer, rows: usize, cols: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        std.debug.assert(cols % 32 == 0 and out.size >= rows * (cols / 32) * 40);
        const blocks = rows * (cols / 32);
        try self.dualElems("quantize_q8_1", x, out, null, null, .{ @intCast(blocks), @intCast(cols / 32), 0, 0, 0, 0, 0 }, .{ 0, 0 }, blocks);
    }

    /// Routed experts, one activation row per slot: `y[y_off + s * rows + row] = scale *
    /// dot(W_e[row], x[s / x_div])` for each slot s < `slots`, e the u32 at word s of `y`
    /// (where `opMoeRoute` wrote it, ids_off 0), `w_bytes` every expert's weights back to
    /// back, x the q8_1 rows `opQuantizeQ81Rows` staged when `q8`, else f32 rows.
    pub fn opGemvExperts(self: *Backend, dt: dtypes.DType, y: DeviceBuffer, y_off: usize, x: DeviceBuffer, q8: bool, w_bytes: []const u8, scale: f32, rows: usize, cols: usize, slots: usize, x_div: usize) Error!void {
        self.ptic();
        defer self.ptoc(.matmul);
        std.debug.assert(cols % dt.blockElems() == 0 and slots >= 1 and x_div >= 1);
        const w_db = try self.cachedWeight(w_bytes);
        const tbl = try self.iqTable(dt);
        const per = dual_table.rowGroups(rows);
        switch (dt) {
            inline else => |t| if (comptime !t.isBlockQuant()) return error.UnsupportedDtype else {
                const u: [7]u32 = .{ @intCast(rows), @intCast(cols), @intCast(y_off), @intCast(slots), @intCast(per), @intCast(x_div), 0 };
                if (q8)
                    try self.dualLaunch("gemvx_dual_" ++ @tagName(t) ++ "_sdot", w_db, x, y, tbl, u, .{ scale, 0 }, slots * per)
                else
                    try self.dualLaunch("gemvx_dual_" ++ @tagName(t), w_db, x, y, tbl, u, .{ scale, 0 }, slots * per);
            },
        }
    }

    /// `y[t * rows + row] = scale * dot(W[row], x[t])` for `m` rows of x, W f32 row-major,
    /// one subgroup a weight row (`dual_lin.f32RowsTakes`).
    pub fn opGemvRowsF32(self: *Backend, y: DeviceBuffer, x: DeviceBuffer, w_bytes: []const u8, rows: usize, cols: usize, m: usize, scale: f32) Error!void {
        self.ptic();
        defer self.ptoc(.matmul);
        std.debug.assert(cols % 4 == 0 and w_bytes.len == rows * cols * 4);
        const w_db = try self.cachedWeight(w_bytes);
        try self.dualRows("gemv_rows_f32", w_db, x, y, null, .{ @intCast(rows), @intCast(cols), 0, @intCast(m), @intCast(rows), 0, 0 }, .{ scale, 0 }, rows);
    }

    /// a = tanh(a).
    pub fn opTanh(self: *Backend, a: DeviceBuffer, total: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        try self.dualElems("tanh", a, null, null, null, .{ @intCast(total), 0, 0, 0, 0, 0, 0 }, .{ 0, 0 }, total);
    }

    /// `x[r][j] += s[r * stride] * y[r][j]` over `rows` rows of `width`.
    pub fn opAddRowScaled(self: *Backend, x: DeviceBuffer, y: DeviceBuffer, s: DeviceBuffer, rows: usize, width: usize, stride: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        const total = rows * width;
        try self.dualElems("add_row_scaled", x, y, s, null, .{ @intCast(total), @intCast(width), @intCast(stride), 0, 0, 0, 0 }, .{ 0, 0 }, total);
    }

    /// a = relu(a)^2.
    pub fn opRelu2(self: *Backend, a: DeviceBuffer, total: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        try self.dualElems("relu2", a, null, null, null, .{ @intCast(total), 0, 0, 0, 0, 0, 0 }, .{ 0, 0 }, total);
    }

    /// One token of Mamba2's conv (`dual/elt.zig` mamba2ConvStep): `proj`'s x B C from
    /// word `x_off`, `wb` = [w [ch][taps] | bias [ch]], `state` rolled in place.
    pub fn opMamba2ConvStep(self: *Backend, state: DeviceBuffer, proj: DeviceBuffer, x_off: usize, wb: DeviceBuffer, out: DeviceBuffer, channels: usize, taps: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        try self.dualElems("mamba2_conv_step", state, proj, wb, out, .{ @intCast(channels), @intCast(taps), @intCast(x_off), 0, 0, 0, 0 }, .{ 0, 0 }, channels);
    }

    /// One token of the Mamba2 update (`dual/rows.zig` mamba2Step): `conv`'s x becomes y,
    /// `params` = [dt_bias | a | D].
    pub fn opMamba2Step(self: *Backend, state: DeviceBuffer, conv: DeviceBuffer, proj: DeviceBuffer, dt_off: usize, params: DeviceBuffer, inner: usize, head_dim: usize, n_state: usize, heads_per_group: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        try self.dualRows("mamba2_step", state, conv, proj, params, .{ @intCast(inner), @intCast(head_dim), @intCast(n_state), @intCast(heads_per_group), @intCast(dt_off), 0, 0 }, .{ 0, 0 }, inner);
    }

    pub fn opSilu(self: *Backend, a: DeviceBuffer, total: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        try self.dualElemsAt("silu", a.dt, a, null, null, null, .{ @intCast(total), 0, 0, 0, 0, 0, 0 }, .{ 0, 0 }, total);
    }

    pub fn opSoftplusGate(self: *Backend, a: DeviceBuffer, gate: DeviceBuffer, total: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        try self.dualElems("softplus_gate", a, gate, null, null, .{ @intCast(total), 0, 0, 0, 0, 0, 0 }, .{ 0, 0 }, total);
    }

    /// `dst` = the f32 [0,1] `src` as RGB8 bytes, `n` of them (`rgb8_pack`).
    pub fn opRgb8Pack(self: *Backend, src: DeviceBuffer, dst: DeviceBuffer, n: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        const words = (n + 3) / 4;
        try self.dualElems("rgb8_pack", src, null, null, dst, .{ @intCast(words), @intCast(n), 0, 0, 0, 0, 0 }, .{ 0, 0 }, words);
    }

    /// a = max(0, a) in place, at `a`'s dtype.
    pub fn opRelu(self: *Backend, a: DeviceBuffer, total: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        try self.dualElemsAt("relu", a.dt, a, null, null, null, .{ @intCast(total), 0, 0, 0, 0, 0, 0 }, .{ 0, 0 }, total);
    }

    /// a = max(0, a + b) in place, both at `a`'s dtype.
    pub fn opAddRelu(self: *Backend, a: DeviceBuffer, b: DeviceBuffer, total: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        std.debug.assert(a.dt == b.dt);
        try self.dualElemsAt("add_relu", a.dt, a, b, null, null, .{ @intCast(total), 0, 0, 0, 0, 0, 0 }, .{ 0, 0 }, total);
    }

    /// Top-k candidate selection over `logits` (device [vocab] f32): `topk_lanes`
    /// lanes each keep their `topk_m` highest (value,index). Caller downloads the
    /// returned count of (val,idx) pairs and does exact top-k on the CPU. Caller
    /// owns out_val/out_idx (>= count f32 each). Mirrors context.opTopK.
    /// Apply the sampling penalties (sample.zig penalizeLogit) to the
    /// resident logits before an on-device argmax/top-k: uploads the tiny
    /// (id, subtract) wire and scatters one thread per unique recent token.
    /// Bit-identical to the CPU applyPenalties over the same logits. No-op on
    /// an empty entry list.
    pub fn opPenalize(self: *Backend, logits: DeviceBuffer, entries: []const sample.PenaltyEntry, sp: sample.Params) Error!void {
        if (entries.len == 0) return;
        self.ptic();
        defer self.ptoc(.elt);
        var wire: [2 * sample.max_penalty_window]f32 = undefined;
        const w = sample.packPenaltyWireF32(entries, sp, &wire);
        try self.ensureDeviceBuffer(&self.pen_wire, w.len * 4);
        try self.tensorUpload(self.pen_wire, std.mem.sliceAsBytes(w));
        try self.dualElems("penalize", logits, self.pen_wire, null, null, .{ @intCast(entries.len), 0, 0, 0, 0, 0, 0 }, .{ sp.repeat_penalty, 0 }, entries.len);
    }

    pub fn opTopK(self: *Backend, logits: DeviceBuffer, vocab: usize, out_val: *DeviceBuffer, out_idx: *DeviceBuffer) Error!usize {
        self.ptic();
        defer self.ptoc(.elt);
        const lanes: usize = @min(@as(usize, topk_lanes), vocab);
        const count = lanes * topk_m;
        try self.ensureDeviceBuffer(out_val, count * 4);
        try self.ensureDeviceBuffer(out_idx, count * 4);
        try self.dualElems("topk_reduce", logits, null, out_val.*, out_idx.*, .{ @intCast(lanes), @intCast(vocab), 0, 0, 0, 0, 0 }, .{ 0, 0 }, lanes);
        return count;
    }

    /// Argmax over `logits` (device [vocab] f32) -> token id written as an exact
    /// f32 into out_id[0] (download 4 bytes, not the ~608 KB vocab). Two passes:
    /// `lanes` stride-scanners find local maxima, then one thread reduces them,
    /// tie-breaking to the lowest index (matches sample.argmax). Caller owns the
    /// two working buffers (>= lanes f32 each).
    pub fn opArgmax(
        self: *Backend,
        logits: DeviceBuffer,
        vocab: usize,
        out_id: DeviceBuffer,
        scratch_v: *DeviceBuffer,
        scratch_i: *DeviceBuffer,
    ) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        // Explicit usize: `@min(4096, vocab)` narrows to a ~u13 type, so
        // `lanes * 4` would overflow (#14039).
        const lanes: usize = @min(@as(usize, 4096), vocab);
        try self.ensureDeviceBuffer(scratch_v, lanes * 4);
        try self.ensureDeviceBuffer(scratch_i, lanes * 4);
        try self.dualElems("argmax_reduce", logits, null, scratch_v.*, scratch_i.*, .{ @intCast(lanes), @intCast(vocab), 0, 0, 0, 0, 0 }, .{ 0, 0 }, lanes);
        try self.dualRows("argmax_final", scratch_v.*, scratch_i.*, null, out_id, .{ @intCast(lanes), 0, 0, 0, 0, 0, 0 }, .{ 0, 0 }, 1);
    }

    /// The Wan VAE's per-position channel norm (+ optional fused silu), at `x.dt`. x/out
    /// [n][c] channel-last, gamma [c] f32.
    pub fn opVaeNorm(self: *Backend, x: DeviceBuffer, out: DeviceBuffer, gamma: DeviceBuffer, n: usize, c: usize, silu: bool) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        try self.dualRowsAt("vae_norm", x.dt, x, out, gamma, null, .{ @intCast(n), @intCast(c), @intFromBool(silu), 0, 0, 0, 0 }, .{ 1e-12, 0 }, n);
    }

    // --- SD family (UNet / AutoencoderKL) --------------------------------

    /// GroupNorm (+ the SiLU that follows it everywhere but a SpatialTransformer's
    /// input norm): chunk statistics, merge per group, apply per element. `gstat`
    /// must hold `groups * chunks * 3` f32 and `gmi` `2 * groups`.
    ///
    /// `cat` is the checkpoint's weight ++ bias concatenated: `gn_apply` reads both
    /// out of one buffer because x, out and the statistics take the other three.
    pub fn opGroupNorm(
        self: *Backend,
        x: DeviceBuffer,
        out: DeviceBuffer,
        cat: DeviceBuffer,
        gstat: DeviceBuffer,
        gmi: DeviceBuffer,
        n: usize,
        ch: usize,
        groups: usize,
        chunks: usize,
        eps: f32,
        silu: bool,
    ) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        std.debug.assert(out.dt == x.dt);
        const per_group = ch / groups;
        const u_st = [7]u32{ @intCast(groups * chunks), @intCast(ch), @intCast(chunks), @intCast(per_group), @intCast(n), 0, 0 };
        try self.dualRowsAt("gn_stats", x.dt, x, null, null, gstat, u_st, .{ 0, 0 }, groups * chunks);
        try self.dualElems("gn_combine", gstat, null, null, gmi, .{ @intCast(groups), 0, @intCast(chunks), 0, 0, 0, 0 }, .{ eps, 0 }, groups);
        const u_ap = [7]u32{ @intCast(n * ch), @intCast(ch), @intCast(per_group), @intCast(groups), @intCast(ch), @intFromBool(silu), 0 };
        try self.dualElemsAt("gn_apply", x.dt, x, out, cat, gmi, u_ap, .{ 0, 0 }, n * ch);
    }

    /// Per-ROW AdaLN: `x[r][j] = x[r][j] * (1 + mod[r][D+j]) + mod[r][j]`, with
    /// `mod` `[rows][3 * D]` as shift, scale, gate. Both at one dtype.
    pub fn opModulatePerRow(self: *Backend, x: DeviceBuffer, mod: DeviceBuffer, rows: usize, dim: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        std.debug.assert(x.dt == mod.dt);
        const total = rows * dim;
        try self.dualElemsAt("modulate_pr", x.dt, x, null, mod, null, .{ @intCast(total), @intCast(dim), 0, 0, 0, 0, 0 }, .{ 0, 0 }, total);
    }

    /// `x[r][j] += mod[r][2D+j] * delta[r][j]`, the gated half of the above: `x` f32,
    /// `delta` and `mod` at one dtype.
    pub fn opGatedAddPerRow(self: *Backend, x: DeviceBuffer, delta: DeviceBuffer, mod: DeviceBuffer, rows: usize, dim: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        std.debug.assert(x.dt == .f32 and delta.dt == mod.dt);
        const total = rows * dim;
        try self.dualElemsAt("gated_add_pr", delta.dt, x, delta, mod, null, .{ @intCast(total), @intCast(dim), 0, 0, 0, 0, 0 }, .{ 0, 0 }, total);
    }

    /// Depthwise 3x3, stride 1, pad 1, over a channel-last `[h][w][ch]`
    /// activation. `weight` is `[ch][3][3]` in torch order and `bias` `[ch]`.
    pub fn opDepthwise3(self: *Backend, dst: DeviceBuffer, src: DeviceBuffer, weight: DeviceBuffer, bias: DeviceBuffer, h: usize, w: usize, ch: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        const total = h * w * ch;
        std.debug.assert(dst.dt == src.dt);
        try self.dualElemsAt("dw_conv3", src.dt, dst, src, weight, bias, .{ @intCast(total), @intCast(h), @intCast(w), @intCast(ch), 0, 0, 0 }, .{ 0, 0 }, total);
    }

    /// Column means of a `[rows][dim]` activation into f32, through `part`, which holds
    /// `ceil(rows / dual_table.col_mean_chunk) * dim` f32.
    pub fn opColMean(self: *Backend, dst: DeviceBuffer, src: DeviceBuffer, part: DeviceBuffer, rows: usize, dim: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        std.debug.assert(dst.dt == .f32 and part.dt == .f32);
        const chunk = dual_table.col_mean_chunk;
        const chunks = std.math.divCeil(usize, rows, chunk) catch unreachable;
        const inv = 1.0 / @as(f32, @floatFromInt(rows));
        if (chunks == 1) return self.dualElemsAt("col_mean", src.dt, dst, src, null, null, .{ @intCast(dim), @intCast(rows), @intCast(chunk), @intCast(dim), 0, 0, 0 }, .{ inv, 0 }, dim);
        try self.dualElemsAt("col_mean", src.dt, part, src, null, null, .{ @intCast(chunks * dim), @intCast(rows), @intCast(chunk), @intCast(dim), 0, 0, 0 }, .{ inv, 0 }, chunks * dim);
        try self.dualElems("col_mean", dst, part, null, null, .{ @intCast(dim), @intCast(chunks), @intCast(chunks), @intCast(dim), 0, 0, 0 }, .{ 1, 0 }, dim);
    }

    /// `x[i] *= sigmoid(gate[i % dim])`: a per-column f32 gate broadcast over rows.
    pub fn opMulColsSigmoid(self: *Backend, x: DeviceBuffer, gate: DeviceBuffer, rows: usize, dim: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        std.debug.assert(gate.dt == .f32);
        const total = rows * dim;
        try self.dualElemsAt("mul_cols_sigmoid", x.dt, x, gate, null, null, .{ @intCast(total), @intCast(dim), 0, 0, 0, 0, 0 }, .{ 0, 0 }, total);
    }

    /// Mage-VAE's per-pixel MLP input: zero pixel, the patch's own channels for
    /// that pixel, then the fixed cosine position table.
    pub fn opNerfFeat(self: *Backend, dst: DeviceBuffer, y: DeviceBuffer, dct: DeviceBuffer, tiles: usize, patch_area: usize, hidden_x: usize, dct_dim: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        const wide = 3 + hidden_x + dct_dim;
        const total = tiles * patch_area * wide;
        std.debug.assert(dst.dt == y.dt);
        try self.dualElemsAt("nerf_feat", y.dt, dst, y, dct, null, .{ @intCast(total), @intCast(wide), @intCast(patch_area), @intCast(hidden_x), @intCast(dct_dim), 0, 0 }, .{ 0, 0 }, total);
    }

    /// LoKr's cross-group mix onto `y` (at its dtype): `y[p][out_off + i*ok + q] += g *
    /// sum_j w1[i][j] * h[p * h_row + j * h_group + q]`, `h` and `w1` f32 (`dual/elt.zig`
    /// `kronMix`). `ol = im = 1` with `w1 = [1]` is a strided scaled add.
    pub fn opKronMix(self: *Backend, y: DeviceBuffer, h: DeviceBuffer, w1: DeviceBuffer, rows: usize, ol: usize, ok: usize, im: usize, y_stride: usize, out_off: usize, h_row: usize, h_group: usize, g: f32) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        std.debug.assert(h.dt == .f32);
        const total = rows * ol * ok;
        try self.dualElemsAt("kron_mix", y.dt, y, h, w1, null, .{ @intCast(total), @intCast(ol), @intCast(ok), @intCast(im), @intCast(y_stride), @intCast(out_off), @intCast(h_group) }, .{ g, @bitCast(@as(u32, @intCast(h_row))) }, total);
    }

    /// Groups `[j0, j0 + im)` of `src` (`[h][w][ci]`, groups of `in_n` channels) stacked
    /// as images `[im][h + 1][w][in_n]` with a zero row closing each, at `src`'s dtype.
    pub fn opKronStack(self: *Backend, dst: DeviceBuffer, src: DeviceBuffer, im: usize, h: usize, w: usize, in_n: usize, ci: usize, j0: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        std.debug.assert(dst.dt == src.dt);
        const total = im * (h + 1) * w * in_n;
        try self.dualElemsAt("kron_stack", src.dt, dst, src, null, null, .{ @intCast(total), @intCast(w), @intCast(h), @intCast(in_n), @intCast(ci), @intCast(im), @intCast(j0) }, .{ 0, 0 }, total);
    }

    /// An output-axis DoRA's rescale of the base product in `y` (at its dtype), `bias`
    /// what the base added there.
    pub fn opDoraRows(self: *Backend, y: DeviceBuffer, ratio: DeviceBuffer, bias: ?DeviceBuffer, rows: usize, width: usize, s: f32) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        const total = rows * width;
        try self.dualElemsAt("dora_rows", y.dt, y, ratio, bias orelse ratio, null, .{ @intCast(total), @intCast(width), @intFromBool(bias != null), 0, 0, 0, 0 }, .{ s, 0 }, total);
    }

    /// `dst[p][j] = scale[j] * src[p][j]` into f32, `src` at its dtype, `scale` a host
    /// vector cached by pointer like a weight.
    pub fn opMulCols(self: *Backend, dst: DeviceBuffer, src: DeviceBuffer, scale: []const f32, rows: usize, width: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        std.debug.assert(dst.dt == .f32 and scale.len == width);
        const s_db = try self.cachedWeight(std.mem.sliceAsBytes(scale));
        const total = rows * width;
        try self.dualElemsAt("mul_cols", src.dt, dst, src, s_db, null, .{ @intCast(total), @intCast(width), 0, 0, 0, 0, 0 }, .{ 0, 0 }, total);
    }

    /// `dst[p][j] = (d[j] - 1) * src[p][j]` into f32, `src` at its dtype.
    pub fn opDoraCols(self: *Backend, dst: DeviceBuffer, src: DeviceBuffer, d: DeviceBuffer, rows: usize, width: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        std.debug.assert(dst.dt == .f32);
        const total = rows * width;
        try self.dualElemsAt("dora_cols", src.dt, dst, src, d, null, .{ @intCast(total), @intCast(width), 0, 0, 0, 0, 0 }, .{ 0, 0 }, total);
    }

    /// Scatter per-patch pixels back into a `[h][w][3]` image.
    pub fn opPatchScatter(self: *Backend, rgb: DeviceBuffer, pix: DeviceBuffer, tiles: usize, lat_w: usize, side: usize, first_tile: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        const total = tiles * side * side * 3;
        try self.dualElems("patch_scatter", rgb, pix, null, null, .{ @intCast(total), @intCast(lat_w), @intCast(side), @intCast(first_tile), 0, 0, 0 }, .{ 0, 0 }, total);
    }

    /// Gather a `[h][w][ch]` activation into `side x side` windows laid out as
    /// `[win_area][n_win][ch]`, the window acting as an attention head.
    /// Out-of-range samples REPLICATE the edge.
    pub fn opWinGather(self: *Backend, dst: DeviceBuffer, src: DeviceBuffer, h: usize, w: usize, ch: usize, npw: usize, side: usize, n_win: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        const total = side * side * n_win * ch;
        try self.dualElems("win_gather", dst, src, null, null, .{ @intCast(total), @intCast(h), @intCast(w), @intCast(ch), @intCast(npw), @intCast(side), @intCast(n_win) }, .{ 0, 0 }, total);
    }

    /// The inverse, dropping the replicated pad.
    pub fn opWinScatter(self: *Backend, dst: DeviceBuffer, src: DeviceBuffer, h: usize, w: usize, ch: usize, npw: usize, side: usize, n_win: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        const total = side * side * n_win * ch;
        try self.dualElems("win_scatter", dst, src, null, null, .{ @intCast(total), @intCast(h), @intCast(w), @intCast(ch), @intCast(npw), @intCast(side), @intCast(n_win) }, .{ 0, 0 }, total);
    }

    pub fn opAddBiasRows(self: *Backend, dst: DeviceBuffer, bias: DeviceBuffer, n: usize, ch: usize, off: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        const u = [7]u32{ @intCast(n * ch), @intCast(ch), 0, @intCast(off), 0, 0, 0 };
        try self.dualElemsAt("add_bias_rows", dst.dt, dst, bias, null, null, u, .{ 0, 0 }, n * ch);
    }

    /// GEGLU: dst[p][j] = src[p][j] * geluErf(src[p][inner+j]).
    pub fn opGeglu(self: *Backend, src: DeviceBuffer, dst: DeviceBuffer, n: usize, inner: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        std.debug.assert(dst.dt == src.dt);
        const u = [7]u32{ @intCast(n * inner), @intCast(inner), 0, 0, 0, 0, 0 };
        try self.dualElemsAt("geglu", src.dt, src, dst, null, null, u, .{ 0, 0 }, n * inner);
    }

    /// Channel-axis concatenation: dst[p][off + j] = src[p][j].
    pub fn opConcatCh(self: *Backend, src: DeviceBuffer, dst: DeviceBuffer, n: usize, src_ch: usize, dst_ch: usize, off: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        std.debug.assert(src.dt.bytes() == dst.dt.bytes());
        // A 16-bit concatenation moves whole words: every channel count is even.
        const h16 = dst.dt != .f32;
        if (h16) std.debug.assert(src_ch % 2 == 0 and dst_ch % 2 == 0 and off % 2 == 0);
        const sh: u1 = @intFromBool(h16);
        try self.dualElems("concat_ch", src, dst, null, null, .{
            @intCast((n * src_ch) >> sh), @intCast(src_ch >> sh), @intCast(dst_ch >> sh), @intCast(off >> sh), 0, 0, 0,
        }, .{ 0, 0 }, (n * src_ch) >> sh);
    }

    /// Cross-attention: non-causal, with `seq_kv` independent of `seq_q` (the
    /// UNet attending onto its 77-row text conditioning). `opAttnTC` folds both
    /// into one length, and padding K/V up to `seq_q` to reuse it would build an
    /// n x n scores plane where an n x 77 one is wanted.
    ///
    /// One thread per (query, head), each streaming the whole of K and V through a
    /// per-thread local-memory accumulator. Scalar, no tensor cores, and every PV
    /// step round-trips `hd` floats through local memory, so the cost scales with
    /// `seq_q * heads * seq_kv * hd` at about a hundredth of the card's math rate.
    /// Kept as the reference the tensor-core paths are validated against; callers
    /// wanting the fast one call `opAttnCross`.
    pub fn opAttnCrossNaive(
        self: *Backend,
        q: DeviceBuffer,
        k: DeviceBuffer,
        v: DeviceBuffer,
        out: DeviceBuffer,
        seq_q: usize,
        seq_kv: usize,
        heads: usize,
        hd: usize,
        scale: f32,
    ) Error!void {
        self.ptic();
        defer self.ptoc(.attn);
        std.debug.assert(hd <= 256); // the kernel's local accumulator
        const f = try self.eltFn(elt.attn_cross_ptx, "attn_cross");
        try self.eltLaunch(f, q, k, v, out, .{
            @intCast(seq_q), @intCast(heads), @intCast(hd), @intCast(seq_kv), 0, 0,
        }, .{ scale, 0 }, seq_q * heads);
    }

    /// Cross-attention, on tensor cores: cuDNN's fused SDPA at a rectangular shape
    /// under `.libs`, the hand-PTX rectangular pipeline otherwise. The rectangular
    /// analogue of `opAttnTC`, and the entry point a model should call.
    ///
    /// A head width neither cuDNN nor `flash_attn` takes is zero-padded to `attnWidth`.
    pub fn opAttnCross(
        self: *Backend,
        q: DeviceBuffer,
        k: DeviceBuffer,
        v: DeviceBuffer,
        out: DeviceBuffer,
        seq_q: usize,
        seq_kv: usize,
        heads: usize,
        hd: usize,
        scale: f32,
    ) Error!void {
        return self.opAttnCrossGqa(q, k, v, out, seq_q, seq_kv, heads, heads, hd, scale);
    }

    /// `opAttnCross` with `kv_heads` K/V heads, each shared by `heads / kv_heads` queries.
    pub fn opAttnCrossGqa(
        self: *Backend,
        q: DeviceBuffer,
        k: DeviceBuffer,
        v: DeviceBuffer,
        out: DeviceBuffer,
        seq_q: usize,
        seq_kv: usize,
        heads: usize,
        kv_heads: usize,
        hd: usize,
        scale: f32,
    ) Error!void {
        std.debug.assert(heads % kv_heads == 0);
        if (self.kernels == .libs) {
            self.ptic();
            defer self.ptoc(.attn);
            return self.opAttnCudnn(q, k, v, out, seq_q, seq_kv, heads, kv_heads, hd, scale);
        }
        const hp = self.attnWidth(hd);
        if (hp == hd) return self.opAttnTCRect(q, k, v, out, seq_q, seq_kv, heads, kv_heads, hd, scale);

        try self.ensureDeviceBuffer(&self.xattn_qp, seq_q * heads * hp * 4);
        try self.ensureDeviceBuffer(&self.xattn_kp, seq_kv * kv_heads * hp * 4);
        try self.ensureDeviceBuffer(&self.xattn_vp, seq_kv * kv_heads * hp * 4);
        try self.ensureDeviceBuffer(&self.xattn_op, seq_q * heads * hp * 4);
        try self.opHeadPad(self.xattn_qp, q, seq_q, heads, hp, hd, heads * hd, 0);
        try self.opHeadPad(self.xattn_kp, k, seq_kv, kv_heads, hp, hd, kv_heads * hd, 0);
        try self.opHeadPad(self.xattn_vp, v, seq_kv, kv_heads, hp, hd, kv_heads * hd, 0);
        try self.opAttnTCRect(self.xattn_qp, self.xattn_kp, self.xattn_vp, self.xattn_op, seq_q, seq_kv, heads, kv_heads, hp, scale);
        try self.opHeadUnpad(self.xattn_op, out, seq_q, heads, hd, hp);
    }

    /// ComfyUI's int8 attention, the kernels of `sage.zig`: Q [lq][heads*128] and K,
    /// V [lk][heads*128] (each f32, f16 or bf16, by their `dt`) into `out` [lq][heads*128]
    /// (f32, or the 16-bit type it is rounded to), every value rounded as comfy-kitchen
    /// stores it: f16 for f16 operands, bf16 otherwise. Only shapes
    /// `ops.sage_attn.supported` takes.
    pub fn opSageAttn(self: *Backend, q: DeviceBuffer, k: DeviceBuffer, v: DeviceBuffer, out: DeviceBuffer, lq: usize, lk: usize, heads: usize, scale: f32) Error!void {
        if (lk <= 1024) return error.UnsupportedKernelArm;
        self.ptic();
        defer self.ptoc(.attn);
        const qrows = sage.qRows(lq);
        const krows = sage.kRows(lk);
        try self.ensureDeviceBuffer(&self.sage_q8, heads * qrows * sage.hd);
        try self.ensureDeviceBuffer(&self.sage_k8, heads * krows * sage.hd);
        try self.ensureDeviceBuffer(&self.sage_v8, heads * sage.hd * krows);
        try self.ensureDeviceBuffer(&self.sage_qs, heads * sage.qScales(lq) * 4);
        try self.ensureDeviceBuffer(&self.sage_ks, heads * sage.kScales(lk) * 4);
        try self.ensureDeviceBuffer(&self.sage_vs, heads * sage.hd * 4);
        try self.ensureDeviceBuffer(&self.sage_vmax, heads * sage.hd * 4);
        try self.ensureDeviceBuffer(&self.sage_anchor, heads * 4);

        var pk = k.ptr();
        var pq = q.ptr();
        var pv = v.ptr();
        var lq32: u32 = @intCast(lq);
        var lk32: u32 = @intCast(lk);
        var heads32: u32 = @intCast(heads);
        var stride: u32 = @intCast(heads * sage.hd);
        var pan = self.sage_anchor.ptr();
        var pq8 = self.sage_q8.ptr();
        var pqs = self.sage_qs.ptr();
        var pk8 = self.sage_k8.ptr();
        var pks = self.sage_ks.ptr();
        var pv8 = self.sage_v8.ptr();
        var pvs = self.sage_vs.ptr();
        var pvm = self.sage_vmax.ptr();
        const ntiles: u32 = @intCast(krows / sage.key_tile);

        const f_an = try self.sageFn(.anchor, k.dt, .f32);
        var pa = [_]?*anyopaque{ @ptrCast(&pk), @ptrCast(&lk32), @ptrCast(&stride), @ptrCast(&pan) };
        self.ctx.launch(f_an, .{ @intCast(heads), 1, 1 }, .{ 128, 1, 1 }, 0, &pa) catch return error.CudaError;

        // Q and K share a kernel and a dtype; a mixed pair goes through K's.
        if (q.dt != k.dt) return error.UnsupportedKernelArm;
        const f_qk = try self.sageFn(.quant_qk, k.dt, .f32);
        var pqk = [_]?*anyopaque{ @ptrCast(&pq), @ptrCast(&pk), @ptrCast(&lq32), @ptrCast(&lk32), @ptrCast(&heads32), @ptrCast(&stride), @ptrCast(&pan), @ptrCast(&pq8), @ptrCast(&pqs), @ptrCast(&pk8), @ptrCast(&pks) };
        const warps = heads * (sage.qScales(lq) + sage.kScales(lk));
        self.ctx.launch(f_qk, .{ @intCast((warps + 3) / 4), 1, 1 }, .{ 128, 1, 1 }, 0, &pqk) catch return error.CudaError;

        self.ctx.memsetD32Async(.{ .ptr = pvm, .bytes = heads * sage.hd * 4 }, 0, heads * sage.hd) catch return error.CudaError;
        const f_vm = try self.sageFn(.vmax, v.dt, .f32);
        var pvmx = [_]?*anyopaque{ @ptrCast(&pv), @ptrCast(&lk32), @ptrCast(&stride), @ptrCast(&pvm) };
        self.ctx.launch(f_vm, .{ @intCast(heads), ntiles, 1 }, .{ 128, 1, 1 }, 0, &pvmx) catch return error.CudaError;
        const f_qv = try self.sageFn(.quant_v, v.dt, .f32);
        var pqv = [_]?*anyopaque{ @ptrCast(&pv), @ptrCast(&lk32), @ptrCast(&stride), @ptrCast(&pvm), @ptrCast(&pv8), @ptrCast(&pvs) };
        self.ctx.launch(f_qv, .{ @intCast(heads), ntiles, 1 }, .{ 128, 1, 1 }, 0, &pqv) catch return error.CudaError;

        const f_at = try self.sageFn(.attn, q.dt, out.dt);
        var po = out.ptr();
        var qrows32: u32 = @intCast(qrows);
        var krows32: u32 = @intCast(krows);
        var sm2: f32 = scale * @as(f32, 1.44269504088896340736);
        var pat = [_]?*anyopaque{ @ptrCast(&pq8), @ptrCast(&pk8), @ptrCast(&pv8), @ptrCast(&pqs), @ptrCast(&pks), @ptrCast(&pvs), @ptrCast(&po), @ptrCast(&lq32), @ptrCast(&lk32), @ptrCast(&qrows32), @ptrCast(&krows32), @ptrCast(&stride), @ptrCast(&sm2) };
        self.ctx.launch(f_at, .{ @intCast((lq + sage.q_tile - 1) / sage.q_tile), @intCast(heads), 1 }, .{ 128, 1, 1 }, 0, &pat) catch return error.CudaError;
    }

    const SageKernel = enum(u8) { anchor, quant_qk, vmax, quant_v, attn };

    fn sageFn(self: *Backend, kind: SageKernel, in_dt: Dt, out_dt: Dt) Error!cu.CUfunction {
        if (in_dt != .f32 and in_dt != .bf16 and in_dt != .f16) return error.UnsupportedKernelArm;
        if (kind == .attn and out_dt != .f32 and out_dt != (if (in_dt == .f16) Dt.f16 else Dt.bf16)) return error.UnsupportedKernelArm;
        const key: u32 = @as(u32, @intFromEnum(kind)) | @as(u32, @backingInt(in_dt)) << 8 | @as(u32, @backingInt(out_dt)) << 16;
        if (self.sage_fns.get(key)) |f| return f;
        const src = switch (kind) {
            .anchor => sage.buildAnchor(self.gpa, in_dt),
            .quant_qk => sage.buildQuantQK(self.gpa, in_dt),
            .vmax => sage.buildVMax(self.gpa, in_dt),
            .quant_v => sage.buildQuantV(self.gpa, in_dt),
            .attn => sage.buildAttn(self.gpa, in_dt, out_dt),
        } catch return error.OutOfMemory;
        defer self.gpa.free(src);
        var mod = self.ctx.loadModule(src) catch return error.CudaError;
        const name = switch (kind) {
            .anchor => "sage_anchor",
            .quant_qk => "sage_quant_qk",
            .vmax => "sage_vmax",
            .quant_v => "sage_quant_v",
            .attn => "sage_attn",
        };
        const f = mod.getFunction(self.ctx, name) catch return error.CudaError;
        self.elt_mods.append(self.gpa, mod) catch return error.OutOfMemory;
        self.sage_fns.put(self.gpa, key, f) catch return error.OutOfMemory;
        if (kind == .attn) self.logOccupancy(name, f, 128);
        return f;
    }

    /// im2col for an SD 3x3 convolution band. `mode` is the source sampling:
    /// 0 = stride 1, 1 = fused nearest-2x upsample, 2 = stride 2 (LDM's
    /// Downsample, whose output width is ceil(w/2) and so is passed explicitly).
    pub fn opIm2colSd(
        self: *Backend,
        src: DeviceBuffer,
        patch: DeviceBuffer,
        bn: usize,
        patch_len: usize,
        ci: usize,
        w: usize,
        /// Tap EXTENT height, which is the output grid when upsampling and the source
        /// grid otherwise. It decides where the convolution pads, and an upsample to
        /// `2 * src - 1` rows pads one row earlier than the doubled grid would.
        h: usize,
        p0: usize,
        out_w: usize,
        mode: u2,
    ) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        std.debug.assert(patch.dt == .f32);
        const total = bn * patch_len;
        const u = [7]u32{ @intCast(total), @intCast(patch_len), @intCast(ci), @intCast(w), @intCast(h), @intCast(p0), @intCast(out_w) };
        try self.dualElemsAt("im2col_sd", src.dt, src, null, null, patch, u, .{ @floatFromInt(mode), 0 }, total);
    }

    /// f32 [seq][heads*hd_src] -> f16 [seq_pad][heads*hd_out], each head
    /// zero-extended and rows past `seq` zeroed, with `scale` folded in.
    pub fn opHeadPadH16(
        self: *Backend,
        src: DeviceBuffer,
        dst: DeviceBuffer,
        seq: usize,
        seq_pad: usize,
        heads: usize,
        hd_src: usize,
        hd_out: usize,
        scale: f32,
    ) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        std.debug.assert(hd_out % 2 == 0);
        const words = seq_pad * heads * hd_out / 2;
        try self.dualElems("head_pad_h16", src, null, null, dst, .{ @intCast(words), @intCast(hd_src), @intCast(hd_out), @intCast(seq), @intCast(heads), 0, 0 }, .{ scale, 0 }, words);
    }

    /// The f32 inverse: [seq_pad][heads*hd_out] -> tight [seq][heads*hd_src].
    pub fn opHeadUnpad(
        self: *Backend,
        src: DeviceBuffer,
        dst: DeviceBuffer,
        seq: usize,
        heads: usize,
        hd_src: usize,
        hd_out: usize,
    ) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        const total = seq * heads * hd_src;
        try self.dualElems("head_unpad", src, dst, null, null, .{ @intCast(total), @intCast(hd_src), @intCast(hd_out), 0, @intCast(heads), 0, 0 }, .{ 0, 0 }, total);
    }

    /// im2col for a 3x3 conv band: patch[bn][9*ci] from src[h*w][ci], zero-padded;
    /// `up` reads a fused nearest-exact 2x upsample (coords halve). p0 = first
    /// output position of the band. One thread per output f32 (bn*9*ci total).
    pub fn opIm2col(self: *Backend, src: DeviceBuffer, patch: DeviceBuffer, bn: usize, patch_len: usize, ci: usize, w: usize, h: usize, p0: usize, up: bool) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        const total = bn * patch_len;
        try self.dualElems("im2col", src, null, null, patch, .{ @intCast(total), @intCast(patch_len), @intCast(ci), @intCast(w), @intCast(h), @intCast(p0), 0 }, .{ if (up) 1.0 else 0.0, 0 }, total);
    }

    /// Tensor-core GQA attention: out[q][h][hd] = softmax(scale*Q*Kᵀ)*V over the
    /// interleaved [seq][*][hd] tensors from rope; Q head h reads KV head h/group.
    /// cuDNN's SDPA under `.libs`; otherwise the fused `flash_attn` wherever
    /// `flashTakes` (head width 64 or 128), else the three-pass pipeline: heads
    /// gathered to padded f16, hgemm -> softmax -> hgemm, scattered back. That pipeline
    /// reads and writes f32 only, whatever the buffers' dtype tag says.
    pub fn opAttnTC(self: *Backend, q: DeviceBuffer, k: DeviceBuffer, v: DeviceBuffer, out: DeviceBuffer, seq: usize, n_heads: usize, kv_heads: usize, hd: usize, scale: f32) Error!void {
        if (self.kernels == .libs) {
            self.ptic();
            defer self.ptoc(.attn);
            return self.opAttnCudnn(q, k, v, out, seq, seq, n_heads, kv_heads, hd, scale);
        }
        if (flashTakes(q, k, v, out, hd, n_heads, kv_heads)) {
            self.ptic();
            defer self.ptoc(.attn);
            return self.attnFlash(q, k, v, out, seq, seq, n_heads, kv_heads, hd, scale, no_causal);
        }
        try threePassTakes(q, k, v, out);
        // Single-head goes to the flash path at EVERY size, not just when the
        // plane is large. That was the old gate, and it is the wrong axis: the
        // batched path stores the scores in f16, and the one caller with a
        // single head is the VAE mid-block, whose logits reach 9.95e6, so a SMALL
        // latent took the f16 path and produced non-finite output while a large one
        // was fine. Size was never what decided correctness; the score magnitude
        // was, and the flash path (f32 scores, query-banded) is safe at both ends.
        // It also degenerates to a single band when the plane already fits, so
        // routing everything through it costs nothing.
        if (n_heads == 1 and kv_heads == 1) {
            self.ptic();
            defer self.ptoc(.attn);
            return self.opAttnTCFlash(q, k, v, out, seq, 1, hd, scale);
        }
        if (self.attn_batched) {
            // sub-timed internally (attn_scores/softmax/pv + gather/scatter in .attn)
            try self.opAttnTCBatched(q, k, v, out, seq, n_heads, kv_heads, hd, scale);
        } else {
            self.ptic();
            defer self.ptoc(.attn);
            try self.opAttnTCLoop(q, k, v, out, seq, n_heads, kv_heads, hd, scale);
        }
    }

    /// One cuDNN SDPA plan is valid for exactly one of these shapes.
    pub const SdpaKey = struct { seq_q: usize, seq_kv: usize, n_heads: usize, kv_heads: usize, hd: usize, bf16: bool };

    /// Build (or fetch cached) a cuDNN fused-SDPA plan for this GQA shape.
    fn sdpaPlan(self: *Backend, n_heads: usize, kv_heads: usize, seq_q: usize, seq_kv: usize, hd: usize, bf16: bool) Error!cudnn.SdpaPlan {
        const key: SdpaKey = .{ .seq_q = seq_q, .seq_kv = seq_kv, .n_heads = n_heads, .kv_heads = kv_heads, .hd = hd, .bf16 = bf16 };
        if (self.sdpa_plans.get(key)) |p| return p;
        const L = &self.libs.?;
        const sdpa_t0 = ctxmod.monoNs();
        const io_dt: c_int = if (bf16) cudnn.b.DATA_BFLOAT16 else cudnn.b.DATA_HALF;
        const p = cudnn.SdpaPlan.build(&L.dnn, try self.dnnHandle(), 1, n_heads, kv_heads, seq_q, seq_kv, hd, io_dt) catch return error.CudaError;
        self.sdpa_ns += ctxmod.monoNs() -% sdpa_t0;
        self.sdpa_count += 1;
        self.sdpa_plans.put(self.gpa, key, p) catch return error.OutOfMemory;
        return p;
    }

    /// Build the cuDNN SDPA plan for a shape the caller already knows and reserve
    /// what `opAttnCudnn` would otherwise allocate on first use.
    ///
    /// Those allocations are lazy, so on a long sequence over a gigabyte appears
    /// AFTER a residency pass has measured free VRAM and pinned weights against
    /// it, and the pin is the one thing eviction cannot undo. Reserving here puts
    /// the bytes on the card while everything is still evictable. The plan is
    /// cached and `ensureDeviceBuffer` is idempotent, so the forward reuses
    /// exactly these rather than allocating again.
    ///
    /// A no-op off the library backend, which does not use cuDNN attention.
    pub fn reserveAttnCudnn(self: *Backend, seq_q: usize, seq_kv: usize, n_heads: usize, kv_heads: usize, hd: usize, io: Dt) Error!void {
        if (self.kernels != .libs) return;
        // Same sense as `opAttnCudnn`: 16-bit operands are the op's own tensors, so
        // the staging exists only for f32 ones.
        if (io == .f32) {
            const qn = seq_q * n_heads * hd;
            const kn = seq_kv * kv_heads * hd;
            try self.ensureDeviceBuffer(&self.cudnn_q16, qn * 2);
            try self.ensureDeviceBuffer(&self.cudnn_k16, kn * 2);
            try self.ensureDeviceBuffer(&self.cudnn_v16, kn * 2);
            try self.ensureDeviceBuffer(&self.cudnn_o16, qn * 2);
        }
        const plan = try self.sdpaPlan(n_heads, kv_heads, seq_q, seq_kv, hd, io == .bf16);
        if (plan.workspace_bytes > 0) try self.ensureDeviceBuffer(&self.cudnn_ws, plan.workspace_bytes);
    }

    /// cuDNN fused flash attention (.libs mode): O = softmax(scale*Q*Kᵀ)*V in one
    /// fused kernel, no per-head gather/scatter, no S materialization, no seq
    /// padding, native GQA. Q/K/V/O are the DiT's f32 [seq][heads][hd] buffers;
    /// they convert to f16 for the op and O converts back to f32. Replaces the
    /// whole hand-PTX scores/softmax/pv pipeline (~80× faster on the GEMMs).
    ///
    /// `seq_kv` differs from `seq_q` for cross-attention; K and V carry `seq_kv`
    /// rows, Q and the output `seq_q`.
    /// Q/K/V/O at one dtype. 16-bit operands are the op's own tensors (a bf16 plan for
    /// bf16, which carries f32's range and so an unnormed V); f32 ones are staged
    /// through f16 and converted back.
    fn opAttnCudnn(self: *Backend, q: DeviceBuffer, k: DeviceBuffer, v: DeviceBuffer, out: DeviceBuffer, seq_q: usize, seq_kv: usize, n_heads: usize, kv_heads: usize, hd: usize, scale: f32) Error!void {
        const io = q.dt;
        std.debug.assert(k.dt == io and v.dt == io and out.dt == io);
        const qn = seq_q * n_heads * hd;
        const kn = seq_kv * kv_heads * hd;
        var q16 = q;
        var k16 = k;
        var v16 = v;
        var o16 = out;
        if (io == .f32) {
            try self.ensureDeviceBuffer(&self.cudnn_q16, qn * 2);
            try self.ensureDeviceBuffer(&self.cudnn_k16, kn * 2);
            try self.ensureDeviceBuffer(&self.cudnn_v16, kn * 2);
            try self.ensureDeviceBuffer(&self.cudnn_o16, qn * 2);
            q16 = self.cudnn_q16;
            k16 = self.cudnn_k16;
            v16 = self.cudnn_v16;
            o16 = self.cudnn_o16;
            try self.cvtF32ToH16(q, q16, qn, qn);
            try self.cvtF32ToH16(k, k16, kn, kn);
            try self.cvtF32ToH16(v, v16, kn, kn);
        }
        const plan = try self.sdpaPlan(n_heads, kv_heads, seq_q, seq_kv, hd, io == .bf16);
        if (plan.workspace_bytes > 0) try self.ensureDeviceBuffer(&self.cudnn_ws, plan.workspace_bytes);
        var sc = scale;
        const L = &self.libs.?;
        plan.execute(&L.dnn, try self.dnnHandle(), q16.ptr(), k16.ptr(), v16.ptr(), o16.ptr(), &sc, self.cudnn_ws.ptr()) catch return error.CudaError;
        if (io != .f32) return;
        try self.dualElems("f16_to_f32", o16, out, null, null, .{ @intCast(qn), @intCast(qn), 0, 0, 0, 0, 0 }, .{ 0, 0 }, qn);
    }

    /// Head-batched attention: process `G` heads per launch (grid.z=G) so the PV
    /// GEMM (n=hd=128 -> grid.x=1) and the whole pipeline fill the SMs, and the
    /// per-head launch count collapses to ~7*(n_heads/G). G is capped so the
    /// scores+probs scratch fits `attn_scratch_budget`.
    fn opAttnTCBatched(self: *Backend, q: DeviceBuffer, k: DeviceBuffer, v: DeviceBuffer, out: DeviceBuffer, seq: usize, n_heads: usize, kv_heads: usize, hd: usize, scale: f32) Error!void {
        std.debug.assert(hd % 128 == 0); // see `attnWidth`
        const mpad = std.mem.alignForward(usize, seq, 128);
        const group = n_heads / kv_heads;
        const fused = self.attn_fused;
        // scratch/head: S (f16) always; fused adds a tiny MD table, the materialized
        // path adds a full P (f16), so the fused path fits ~2× the heads per launch.
        const per_head = if (fused) mpad * mpad * 2 + mpad * 8 else mpad * mpad * 4;
        // A --vram-budget shrinks the scores scratch (more head-batches), the
        // single biggest activation buffer at high resolution.
        const cap = weight_pin.scratchCap(self.attn_scratch_budget, self.budget_override);
        var g = cap / per_head;
        if (g < 1) g = 1;
        if (g > n_heads) g = n_heads;

        // scores S are f16 (halves the S write + softmax reads, the memory-bound
        // cost at large seq); O keeps f32. Fused: MD={max,1/sum} f32 pairs replaces
        // the materialized P; non-fused: P is a full f16 [gs*mpad][mpad] tile.
        try self.ensureDeviceBuffer(&self.attn_qh, g * mpad * hd * 2);
        try self.ensureDeviceBuffer(&self.attn_kh, g * mpad * hd * 2);
        try self.ensureDeviceBuffer(&self.attn_vth, g * hd * mpad * 2);
        try self.ensureDeviceBuffer(&self.attn_s, g * mpad * mpad * 2);
        if (fused)
            try self.ensureDeviceBuffer(&self.attn_md, g * mpad * 8)
        else
            try self.ensureDeviceBuffer(&self.attn_p, g * mpad * mpad * 2);
        try self.ensureDeviceBuffer(&self.attn_oh, g * mpad * hd * 4);

        const f_scores = try self.hgemmBatchedC16Fn(); // f16-C scores GEMM
        const f_pv = if (fused) try self.hgemmAttnOutFn() else try self.hgemmBatchedFn();
        const f_sm = if (fused)
            try self.eltFn(kernels.softmax_md_f16_ptx, "softmax_md_f16")
        else
            try self.eltFn(kernels.softmax_row_f16_ptx, "softmax_row_f16");

        // per-head strides (elements): scores A=Q,B=K stride s_qk, C=S stride s_s;
        // PV A=P/S stride s_s, B=Vt stride s_vt, C=O stride s_o.
        const s_qk: u32 = @intCast(mpad * hd);
        const s_vt: u32 = @intCast(hd * mpad);
        const s_s: u32 = @intCast(mpad * mpad);
        const s_o: u32 = @intCast(mpad * hd);
        const seq32: u32 = @intCast(seq);
        const hd32: u32 = @intCast(hd);
        const nh32: u32 = @intCast(n_heads);
        const kvh32: u32 = @intCast(kv_heads);
        const mpad32: u32 = @intCast(mpad);
        const grp32: u32 = @intCast(group);

        var base: usize = 0;
        while (base < n_heads) : (base += g) {
            const gs = @min(g, n_heads - base);
            const gs32: u32 = @intCast(gs);
            const bh: u32 = @intCast(base);
            // gather Q (group_div=1), K (group_div=group), Vt for gs heads
            self.ptic();
            try self.dualPairs("gather_head_b", q, self.attn_qh, null, null, .{ seq32, nh32, bh, 1, hd32, mpad32, gs32 * mpad32 * hd32 }, .{ 0, 0 }, gs * mpad * hd);
            try self.dualPairs("gather_head_b", k, self.attn_kh, null, null, .{ seq32, kvh32, bh, grp32, hd32, mpad32, gs32 * mpad32 * hd32 }, .{ 0, 0 }, gs * mpad * hd);
            try self.dualPairs("gather_vt_b", v, self.attn_vth, null, null, .{ seq32, kvh32, bh, grp32, hd32, mpad32, gs32 * hd32 * mpad32 }, .{ 0, 0 }, gs * hd * mpad);
            self.ptoc(.attn);
            // scores S[gs][mpad][mpad] f16 = scale*(Q @ Kᵀ)  (scale prefolded in
            // the C-store so f16 S can't overflow; softmax then uses scale=1)
            self.ptic();
            try self.launchHgemmB(f_scores, self.attn_qh, self.attn_kh, self.attn_s, mpad, mpad, hd, gs, s_qk, s_qk, s_s, scale);
            self.ptoc(.attn_scores);
            if (fused) {
                // MD[gs*mpad][2] f32 = {max, 1/sum} per row (one S read, no P write)
                self.ptic();
                try self.launchSoftmaxMd(f_sm, self.attn_s, self.attn_md, gs * mpad, mpad, seq, mpad, no_causal);
                self.ptoc(.attn_softmax);
                // O[gs][mpad][hd] f32 = (softmax S) @ Vtᵀ, P recomputed in-GEMM
                self.ptic();
                try self.launchAttnOut(f_pv, self.attn_s, self.attn_vth, self.attn_oh, self.attn_md, mpad, hd, mpad, gs, s_s, s_vt, s_o, seq32, mpad32, no_causal);
                self.ptoc(.attn_pv);
            } else {
                // P[gs*mpad][mpad] f16 = softmax(S), flat over all gs heads' rows
                self.ptic();
                try self.launchSoftmax(f_sm, self.attn_s, self.attn_p, gs * mpad, mpad, seq, 1.0);
                self.ptoc(.attn_softmax);
                // O[gs][mpad][hd] f32 = P @ Vtᵀ  (m=mpad, n=hd, k=mpad)
                self.ptic();
                try self.launchHgemmB(f_pv, self.attn_p, self.attn_vth, self.attn_oh, mpad, hd, mpad, gs, s_s, s_vt, s_o, 1.0);
                self.ptoc(.attn_pv);
            }
            // scatter O rows 0..seq into out[q][base+z][hd]
            self.ptic();
            try self.dualElems("scatter_head_b", self.attn_oh, out, null, null, .{ seq32, nh32, bh, hd32, mpad32, gs32 * seq32 * hd32, 0 }, .{ 0, 0 }, gs * seq * hd);
            self.ptoc(.attn);
        }
    }

    /// Rectangular tensor-core attention: `seq_q` queries against `seq_kv` keys,
    /// f32 in / f32 out, non-causal, GQA-aware. `opAttnTCBatched` with the two
    /// sequence lengths pulled apart.
    ///
    /// This exists for cross-attention, Anima's denoiser attends `seq` image
    /// tokens onto a fixed 512-row context, and it is a requirement rather than an
    /// optimization: at 1056x1584 the naive `opAttnCross` (one thread per (query,
    /// head), streaming K/V per thread) would spend an estimated ~0.6 s/step on what
    /// is only ~8% of the step's FLOPs. Nothing about the pipeline was square to begin
    /// with; `launchHgemmB` takes m/n/k with independent per-head strides and
    /// `launchAttnOut` already documented that its `k` "== m only for square
    /// (whole-seq) attention".
    ///
    /// Always the hand-PTX path, in both `kernels` modes, so a caller that wants the
    /// same kernels on both arms calls it directly (Anima does). `opAttnCross` is the
    /// dispatching entry point, and it sends `--backend cuda` to cuDNN's SDPA at a
    /// rectangular shape instead.
    pub fn opAttnTCRect(self: *Backend, q: DeviceBuffer, k: DeviceBuffer, v: DeviceBuffer, out: DeviceBuffer, seq_q: usize, seq_kv: usize, n_heads: usize, kv_heads: usize, hd: usize, scale: f32) Error!void {
        return self.attnTCRect(q, k, v, out, seq_q, seq_kv, n_heads, kv_heads, hd, scale, no_causal);
    }

    /// Causal `opAttnTCRect` for a KV-cached prefill batch: query row r sits at
    /// position `pos0 + r` and sees keys `0..pos0 + r`; `seq_kv` is the cache
    /// length the last row sees (`pos0 + seq_q`), `k`/`v` the f32 caches
    /// `[seq_kv][kv_heads][hd]`.
    pub fn opAttnTCCausal(self: *Backend, q: DeviceBuffer, k: DeviceBuffer, v: DeviceBuffer, out: DeviceBuffer, seq_q: usize, seq_kv: usize, n_heads: usize, kv_heads: usize, hd: usize, scale: f32, pos0: usize) Error!void {
        std.debug.assert(seq_kv >= pos0 + seq_q);
        return self.attnTCRect(q, k, v, out, seq_q, seq_kv, n_heads, kv_heads, hd, scale, @intCast(pos0 + 1));
    }

    fn attnTCRect(
        self: *Backend,
        q: DeviceBuffer,
        k: DeviceBuffer,
        v: DeviceBuffer,
        out: DeviceBuffer,
        seq_q: usize,
        seq_kv: usize,
        n_heads: usize,
        kv_heads: usize,
        hd: usize,
        scale: f32,
        cbase: u32,
    ) Error!void {
        if (flashTakes(q, k, v, out, hd, n_heads, kv_heads)) {
            self.ptic();
            defer self.ptoc(.attn);
            return self.attnFlash(q, k, v, out, seq_q, seq_kv, n_heads, kv_heads, hd, scale, cbase);
        }
        try threePassTakes(q, k, v, out);
        std.debug.assert(hd % 128 == 0); // see `attnWidth`
        const qpad = std.mem.alignForward(usize, seq_q, 128);
        const kpad = std.mem.alignForward(usize, seq_kv, 128);
        const group = n_heads / kv_heads;

        // Scratch per head in the batch: Q/K tiles, Vᵀ, the S plane and the MD table.
        // S dominates and is what caps the batch, exactly as in the square path.
        const per_head = qpad * hd * 2 + kpad * hd * 2 + hd * kpad * 2 + qpad * kpad * 2 + qpad * 8 + qpad * hd * 4;
        const cap = weight_pin.scratchCap(self.attn_scratch_budget, self.budget_override);
        var g = cap / per_head;
        if (g < 1) g = 1;
        if (g > n_heads) g = n_heads;

        try self.ensureDeviceBuffer(&self.attn_qh, g * qpad * hd * 2);
        try self.ensureDeviceBuffer(&self.attn_kh, g * kpad * hd * 2);
        try self.ensureDeviceBuffer(&self.attn_vth, g * hd * kpad * 2);
        try self.ensureDeviceBuffer(&self.attn_s, g * qpad * kpad * 2);
        try self.ensureDeviceBuffer(&self.attn_md, g * qpad * 8);
        try self.ensureDeviceBuffer(&self.attn_oh, g * qpad * hd * 4);

        const f_scores = try self.hgemmBatchedC16Fn();
        const f_pv = try self.hgemmAttnOutFn();
        const f_sm = try self.eltFn(kernels.softmax_md_f16_ptx, "softmax_md_f16");

        const s_q: u32 = @intCast(qpad * hd);
        const s_k: u32 = @intCast(kpad * hd);
        const s_vt: u32 = @intCast(hd * kpad);
        const s_s: u32 = @intCast(qpad * kpad);
        const s_o: u32 = @intCast(qpad * hd);
        const hd32: u32 = @intCast(hd);
        const nh32: u32 = @intCast(n_heads);
        const kvh32: u32 = @intCast(kv_heads);
        const qs32: u32 = @intCast(seq_q);
        const ks32: u32 = @intCast(seq_kv);
        const qp32: u32 = @intCast(qpad);
        const kp32: u32 = @intCast(kpad);
        const grp32: u32 = @intCast(group);

        var base: usize = 0;
        while (base < n_heads) : (base += g) {
            const gs = @min(g, n_heads - base);
            const gs32: u32 = @intCast(gs);
            const bh: u32 = @intCast(base);
            // Q/scatter carry the QUERY length and pad; K/Vᵀ the KEY length and pad.
            self.ptic();
            try self.dualPairs("gather_head_b", q, self.attn_qh, null, null, .{ qs32, nh32, bh, 1, hd32, qp32, gs32 * qp32 * hd32 }, .{ 0, 0 }, gs * qpad * hd);
            try self.dualPairs("gather_head_b", k, self.attn_kh, null, null, .{ ks32, kvh32, bh, grp32, hd32, kp32, gs32 * kp32 * hd32 }, .{ 0, 0 }, gs * kpad * hd);
            try self.dualPairs("gather_vt_b", v, self.attn_vth, null, null, .{ ks32, kvh32, bh, grp32, hd32, kp32, gs32 * hd32 * kp32 }, .{ 0, 0 }, gs * hd * kpad);
            self.ptoc(.attn);
            self.ptic();
            try self.launchHgemmB(f_scores, self.attn_qh, self.attn_kh, self.attn_s, qpad, kpad, hd, gs, s_q, s_k, s_s, scale);
            self.ptoc(.attn_scores);
            self.ptic();
            try self.launchSoftmaxMd(f_sm, self.attn_s, self.attn_md, gs * qpad, kpad, seq_kv, qpad, cbase);
            self.ptoc(.attn_softmax);
            self.ptic();
            try self.launchAttnOut(f_pv, self.attn_s, self.attn_vth, self.attn_oh, self.attn_md, qpad, hd, kpad, gs, s_s, s_vt, s_o, ks32, qp32, cbase);
            self.ptoc(.attn_pv);
            self.ptic();
            try self.dualElems("scatter_head_b", self.attn_oh, out, null, null, .{ qs32, nh32, bh, hd32, qp32, gs32 * qs32 * hd32, 0 }, .{ 0, 0 }, gs * seq_q * hd);
            self.ptoc(.attn);
        }
    }

    /// Single-head attention with the QUERY dimension tiled (hand-PTX flash
    /// attention). The full seq×seq scores plane never materializes: Q/K/V and O
    /// stay resident ([mpad][hd], cheap), but scores are computed one query block
    /// at a time (S[qb][mpad] f16 + an online-softmax {max, 1/sum} table), so the
    /// scratch is bounded by `attn_scratch_budget` regardless of seq. Used for the
    /// VAE mid-block attention over every latent position (seq² is tens of GB at
    /// high resolution). Reuses the fused scores/softmax-md/attn-out kernels.
    /// Tensor-core attention with an f32 scores band, one head at a time over interleaved
    /// `[seq][n_heads][hd]` f32 (no GQA). For attention whose logits f16 cannot hold.
    pub fn opAttnTCFlash(self: *Backend, q: DeviceBuffer, k: DeviceBuffer, v: DeviceBuffer, out: DeviceBuffer, seq: usize, n_heads: usize, hd: usize, scale: f32) Error!void {
        const mpad = std.mem.alignForward(usize, seq, 128);

        // Resident single-head tiles + full O; only S/MD are query-tiled.
        try self.ensureDeviceBuffer(&self.attn_qh, mpad * hd * 2);
        try self.ensureDeviceBuffer(&self.attn_kh, mpad * hd * 2);
        try self.ensureDeviceBuffer(&self.attn_vth, hd * mpad * 2);
        try self.ensureDeviceBuffer(&self.attn_oh, mpad * hd * 4);

        // The scores band is f32, not f16, and that is not a precision nicety.
        // This path exists for the VAE mid-block, whose attention *logits* reach
        // 9.95e6, 152x past f16's 65504 ceiling, and even inside the range f16's
        // quantum up there is ~8000 against a softmax whose differences are O(1).
        // Prescaling cannot rescue it either: 11 mantissa bits leave ~4900 of
        // absolute error on such a logit however it is scaled. In f16 this rendered
        // solid white, which is why `sd_vae_cuda` used the naive per-query kernel
        // instead, at 11.4 s for one decode against this path's 34 ms.
        // P itself stays f16 (a probability in [0,1]), so only S widens.
        const sbytes: usize = 4;
        var qb: usize = (self.attn_scratch_budget / (mpad * sbytes)) & ~@as(usize, 127);
        if (qb < 128) qb = 128;
        if (qb > mpad) qb = mpad;
        try self.ensureDeviceBuffer(&self.attn_s, qb * mpad * sbytes);
        try self.ensureDeviceBuffer(&self.attn_md, qb * 8);

        const f_scores = try self.hgemmBatchedFn(); // f32-C scores GEMM
        const f_pv = try self.hgemmAttnOutA32Fn();
        const f_sm = try self.eltFn(kernels.softmax_md_f32_ptx, "softmax_md_f32");

        const mpad32: u32 = @intCast(mpad);
        const seq32: u32 = @intCast(seq);
        const hd32: u32 = @intCast(hd);
        const s_qk: u32 = @intCast(mpad * hd);
        const s_vt: u32 = @intCast(hd * mpad);
        const s_o: u32 = @intCast(mpad * hd);
        const s_s: u32 = @intCast(mpad * mpad); // per-head stride; unused at gs=1

        const nh32: u32 = @intCast(n_heads);
        for (0..n_heads) |h| {
            const h32: u32 = @intCast(h);
            // Gather one head, padding rows seq..mpad.
            try self.dualPairs("gather_head", q, self.attn_qh, null, null, .{ seq32, nh32, h32, hd32, mpad32 * hd32, 0, 0 }, .{ 0, 0 }, mpad * hd);
            try self.dualPairs("gather_head", k, self.attn_kh, null, null, .{ seq32, nh32, h32, hd32, mpad32 * hd32, 0, 0 }, .{ 0, 0 }, mpad * hd);
            try self.dualPairs("gather_vt", v, self.attn_vth, null, null, .{ seq32, nh32, h32, hd32, mpad32, hd32 * mpad32, 0 }, .{ 0, 0 }, hd * mpad);

            var q0: usize = 0;
            while (q0 < mpad) : (q0 += qb) {
                const m = @min(qb, mpad - q0); // 128-multiple (mpad, qb both are)
                const m32: u32 = @intCast(m);
                const qblk = dbFromPtr(self.attn_qh.ptr() + @as(u64, q0) * hd * 2, m * hd * 2);
                const oblk = dbFromPtr(self.attn_oh.ptr() + @as(u64, q0) * hd * 4, m * hd * 4);
                // S[m][mpad] f32 = scale*(Qblk @ Kᵀ)  (scale prefolded in the C-store)
                try self.launchHgemmB(f_scores, qblk, self.attn_kh, self.attn_s, m, mpad, hd, 1, s_qk, s_qk, s_s, scale);
                // MD[m][2] f32 = {max, 1/sum} per row over valid cols 0..seq
                try self.launchSoftmaxMd(f_sm, self.attn_s, self.attn_md, m, mpad, seq, mpad, no_causal);
                // O[m][hd] f32 = softmax(S) @ Vt  (k = mpad keys)
                try self.launchAttnOut(f_pv, self.attn_s, self.attn_vth, oblk, self.attn_md, m, hd, mpad, 1, s_s, s_vt, s_o, seq32, m32, no_causal);
            }
            try self.dualElems("scatter_head", self.attn_oh, out, null, null, .{ seq32, nh32, h32, hd32, seq32 * hd32, 0, 0 }, .{ 0, 0 }, seq * hd);
        }
    }

    /// The head width to hand `opAttnTC` / `opAttnCross` for a true width `hd`: `hd`
    /// where cuDNN or `flash_attn` attends at it, else the next multiple of the
    /// three-pass pipeline's 128-wide P@V tile, zero-padded by the caller
    /// (`opHeadPad`; exact, the extra columns add nothing).
    pub fn attnWidth(self: *const Backend, hd: usize) usize {
        if (self.kernels == .libs or kernels.flashAttnHd(hd)) return hd;
        return std.mem.alignForward(usize, hd, 128);
    }

    /// Whether `opAttnTC` / `opAttnCross` read 16-bit Q/K/V/O at this shape in place,
    /// which is what lets a caller store them 16-bit. 16-byte aligned, at one dtype.
    pub fn attnReads16(self: *const Backend, hd: usize, n_heads: usize, kv_heads: usize) bool {
        return self.kernels == .libs or (!force_attn_f32_operands and kernels.flashAttnHd(hd) and n_heads % kv_heads == 0);
    }

    /// Whether `attnFlash` takes this call. 16-bit operands are read in place by
    /// 16-byte cp.async, f32 ones are staged into buffers that are aligned anyway.
    fn flashTakes(q: DeviceBuffer, k: DeviceBuffer, v: DeviceBuffer, out: DeviceBuffer, hd: usize, n_heads: usize, kv_heads: usize) bool {
        if (!kernels.flashAttnHd(hd) or n_heads % kv_heads != 0) return false;
        if (q.dt != k.dt or k.dt != v.dt) return false;
        if (q.dt == .f32 and force_tc_attn and hd % 128 == 0) return false;
        if (q.dt != .f32) for ([_]DeviceBuffer{ q, k, v }) |x| if (x.ptr() % 16 != 0) return false;
        return out.ptr() % 8 == 0;
    }

    /// The three-pass pipeline reads and writes f32 whatever the dtype tag says.
    fn threePassTakes(q: DeviceBuffer, k: DeviceBuffer, v: DeviceBuffer, out: DeviceBuffer) Error!void {
        for ([_]DeviceBuffer{ q, k, v, out }) |x| if (x.dt != .f32) return error.UnsupportedDtype;
    }

    /// `flash_attn` over interleaved `[seq][heads][hd]` Q/K/V into `out` at its own
    /// dtype. f32 operands are staged to f16 first, as every tensor-core path here does.
    fn attnFlash(self: *Backend, q: DeviceBuffer, k: DeviceBuffer, v: DeviceBuffer, out: DeviceBuffer, seq_q: usize, seq_kv: usize, n_heads: usize, kv_heads: usize, hd: usize, scale: f32, cbase: u32) Error!void {
        var q16 = q;
        var k16 = k;
        var v16 = v;
        if (q.dt == .f32) {
            const qn = seq_q * n_heads * hd;
            const kn = seq_kv * kv_heads * hd;
            try self.ensureDeviceBuffer(&self.fa_q16, qn * 2);
            try self.ensureDeviceBuffer(&self.fa_k16, kn * 2);
            try self.ensureDeviceBuffer(&self.fa_v16, kn * 2);
            q16 = self.fa_q16.as(.f16);
            k16 = self.fa_k16.as(.f16);
            v16 = self.fa_v16.as(.f16);
            try self.cvtF32ToH16(q, q16, qn, qn);
            try self.cvtF32ToH16(k, k16, kn, kn);
            try self.cvtF32ToH16(v, v16, kn, kn);
        }
        const f = try self.flashFn(hd, q16.dt, out.dt);
        var pq = q16.ptr();
        var pk = k16.ptr();
        var pv = v16.ptr();
        var po = out.ptr();
        var psq: u32 = @intCast(seq_q);
        var pskv: u32 = @intCast(seq_kv);
        var pqs: u32 = @intCast(n_heads * hd);
        var pkvs: u32 = @intCast(kv_heads * hd);
        var pgrp: u32 = @intCast(n_heads / kv_heads);
        var psl2: f32 = scale * std.math.log2e;
        var pcb = cbase;
        var params = [_]?*anyopaque{
            @ptrCast(&pq),   @ptrCast(&pk),   @ptrCast(&pv),  @ptrCast(&po),
            @ptrCast(&psq),  @ptrCast(&pskv), @ptrCast(&pqs), @ptrCast(&pkvs),
            @ptrCast(&pgrp), @ptrCast(&psl2), @ptrCast(&pcb),
        };
        const blocks = (seq_q + kernels.flash_bm - 1) / kernels.flash_bm;
        self.ctx.launch(f, .{ @intCast(blocks), @intCast(n_heads), 1 }, .{ 128, 1, 1 }, 0, &params) catch return error.CudaError;
    }

    fn flashFn(self: *Backend, hd: usize, in_dt: Dt, out_dt: Dt) Error!cu.CUfunction {
        const key: u32 = @as(u32, @intCast(hd)) | @as(u32, @backingInt(in_dt)) << 16 | @as(u32, @backingInt(out_dt)) << 20;
        if (self.fa_fns.get(key)) |f| return f;
        const ptx = kernels.buildFlashAttn(self.gpa, hd, in_dt, out_dt) catch return error.OutOfMemory;
        defer self.gpa.free(ptx);
        var mod = self.ctx.loadModule(ptx) catch return error.CudaError;
        const f = mod.getFunction(self.ctx, "flash_attn") catch return error.CudaError;
        self.elt_mods.append(self.gpa, mod) catch return error.OutOfMemory;
        self.fa_fns.put(self.gpa, key, f) catch return error.OutOfMemory;
        return f;
    }

    /// Per-head attention reference (A/B against the batched path). Scratch reused
    /// across heads, so VRAM is capped at one head's scores.
    fn opAttnTCLoop(self: *Backend, q: DeviceBuffer, k: DeviceBuffer, v: DeviceBuffer, out: DeviceBuffer, seq: usize, n_heads: usize, kv_heads: usize, hd: usize, scale: f32) Error!void {
        const mpad = std.mem.alignForward(usize, seq, 128);
        const group = n_heads / kv_heads;
        try self.ensureDeviceBuffer(&self.attn_qh, mpad * hd * 2);
        try self.ensureDeviceBuffer(&self.attn_kh, mpad * hd * 2);
        try self.ensureDeviceBuffer(&self.attn_vth, hd * mpad * 2);
        try self.ensureDeviceBuffer(&self.attn_s, mpad * mpad * 4);
        try self.ensureDeviceBuffer(&self.attn_p, mpad * mpad * 2);
        try self.ensureDeviceBuffer(&self.attn_oh, mpad * hd * 4);

        const f_hg = try self.hgemmFn();
        const f_sm = try self.eltFn(kernels.softmax_row_ptx, "softmax_row");

        const mpad32: u32 = @intCast(mpad);
        const seq32: u32 = @intCast(seq);
        const hd32: u32 = @intCast(hd);
        const nh32: u32 = @intCast(n_heads);
        const kvh32: u32 = @intCast(kv_heads);

        for (0..n_heads) |h| {
            const kvh: u32 = @intCast(h / group);
            const head32: u32 = @intCast(h);
            try self.dualPairs("gather_head", q, self.attn_qh, null, null, .{ seq32, nh32, head32, hd32, mpad32 * hd32, 0, 0 }, .{ 0, 0 }, mpad * hd);
            try self.dualPairs("gather_head", k, self.attn_kh, null, null, .{ seq32, kvh32, kvh, hd32, mpad32 * hd32, 0, 0 }, .{ 0, 0 }, mpad * hd);
            try self.dualPairs("gather_vt", v, self.attn_vth, null, null, .{ seq32, kvh32, kvh, hd32, mpad32, hd32 * mpad32, 0 }, .{ 0, 0 }, hd * mpad);
            try self.launchHgemm(f_hg, self.attn_qh, self.attn_kh, self.attn_s, mpad, mpad, hd);
            try self.launchSoftmax(f_sm, self.attn_s, self.attn_p, mpad, mpad, seq, scale);
            try self.launchHgemm(f_hg, self.attn_p, self.attn_vth, self.attn_oh, mpad, hd, mpad);
            try self.dualElems("scatter_head", self.attn_oh, out, null, null, .{ seq32, nh32, head32, hd32, seq32 * hd32, 0, 0 }, .{ 0, 0 }, seq * hd);
        }
    }

    /// A weight GEMM `y[m][rows] (+ bias) = A[mpad][cols] @ W[rows][cols]ᵀ` on the hand
    /// kernel for a `rows` that is not a multiple of 128. The kernel runs whole 128-wide
    /// N tiles, so `w16` is read through a copy long enough for the last one; its pad
    /// rows reach only the output columns the compaction drops, so they are never zeroed.
    fn hgemmPadN(self: *Backend, f: cu.CUfunction, a: DeviceBuffer, w16: DeviceBuffer, y: DeviceBuffer, m: usize, mpad: usize, rows: usize, cols: usize, bias: ?DeviceBuffer) Error!void {
        const npad = std.mem.alignForward(usize, rows, 128);
        var b = w16;
        if (w16.size < npad * cols * 2) {
            try self.ensureDeviceBuffer(&self.hg_wpad, npad * cols * 2);
            try self.opCopyOff(self.hg_wpad.as(.f16), 0, w16.as(.f16), 0, rows * cols);
            b = self.hg_wpad;
        }
        try self.ensureDeviceBuffer(&self.conv_c, mpad * npad * 4);
        try self.launchHgemm(f, a, b, self.conv_c, mpad, npad, cols);
        if (self.hg_zero.size < rows * 4) {
            try self.ensureDeviceBuffer(&self.hg_zero, rows * 4);
            try self.tensorZero(self.hg_zero, self.hg_zero.size);
        }
        try self.dualElems("bias_compact", self.conv_c, bias orelse self.hg_zero, null, y, .{ @intCast(m * rows), @intCast(rows), @intCast(npad), 0, 0, 0, 0 }, .{ 1.0, 0 }, m * rows);
    }

    /// hgemm: C[m][n] f32 = A[m][k] f16 @ B[n][k] f16ᵀ. m,n multiples of 128.
    fn launchHgemm(self: *Backend, f: cu.CUfunction, a: DeviceBuffer, b: DeviceBuffer, c: DeviceBuffer, m: usize, n: usize, kk: usize) Error!void {
        var pa = a.ptr();
        var pb = b.ptr();
        var pc = c.ptr();
        var pn: u32 = @intCast(n);
        var pk: u32 = @intCast(kk);
        var params = [_]?*anyopaque{ @ptrCast(&pa), @ptrCast(&pb), @ptrCast(&pc), @ptrCast(&pn), @ptrCast(&pk) };
        self.ctx.launch(f, .{ @intCast(n / 128), @intCast(m / 128), 1 }, .{ 128, 1, 1 }, 0, &params) catch return error.CudaError;
    }

    /// batched hgemm: gs independent C[m][n] GEMMs (grid.z=gs), per-head element
    /// strides sa/sb/sc. Same 128×128 tiling as hgemm.
    fn launchHgemmB(self: *Backend, f: cu.CUfunction, a: DeviceBuffer, b: DeviceBuffer, c: DeviceBuffer, m: usize, n: usize, kk: usize, gs: usize, sa: u32, sb: u32, sc: u32, scale: f32) Error!void {
        var pa = a.ptr();
        var pb = b.ptr();
        var pc = c.ptr();
        var pn: u32 = @intCast(n);
        var pk: u32 = @intCast(kk);
        var psa = sa;
        var psb = sb;
        var psc = sc;
        var pscale = scale;
        var params = [_]?*anyopaque{
            @ptrCast(&pa),     @ptrCast(&pb),  @ptrCast(&pc),  @ptrCast(&pn),
            @ptrCast(&pk),     @ptrCast(&psa), @ptrCast(&psb), @ptrCast(&psc),
            @ptrCast(&pscale),
        };
        self.ctx.launch(f, .{ @intCast(n / 128), @intCast(m / 128), @intCast(gs) }, .{ 128, 1, 1 }, 0, &params) catch return error.CudaError;
    }

    /// Fused attention-output GEMM: O[gs][m][n] f32 = softmax(S)[gs][m][k] @ Vt[gs][n][k]ᵀ,
    /// where P = exp(S-max)/sum is recomputed per element from S (f16, A operand,
    /// stride sa) + the MD table (per-row {max,1/sum}, per-head row stride mds=mpad)
    /// during A-staging. m=mpad, n=hd, k=mpad. p_scale is 1 (P is already normalized).
    /// Causal base for the attention kernels' per-row key limit `min(seq, cbase +
    /// row)`: past any sequence, so it never binds.
    const no_causal: u32 = 0x7fff_0000;

    fn launchAttnOut(self: *Backend, f: cu.CUfunction, s: DeviceBuffer, vt: DeviceBuffer, o: DeviceBuffer, md: DeviceBuffer, m: usize, n: usize, kk: usize, gs: usize, sa: u32, sb: u32, sc: u32, seq: u32, mds: u32, cbase: u32) Error!void {
        var pa = s.ptr();
        var pb = vt.ptr();
        var pc = o.ptr();
        var pn: u32 = @intCast(n);
        var pk: u32 = @intCast(kk); // keys (mpad); == m only for square (whole-seq) attention
        var psa = sa;
        var psb = sb;
        var psc = sc;
        var pscale: f32 = 1.0;
        var pmd = md.ptr();
        var pseq = seq;
        var pmds = mds;
        var pcb = cbase;
        var params = [_]?*anyopaque{
            @ptrCast(&pa),     @ptrCast(&pb),  @ptrCast(&pc),   @ptrCast(&pn),
            @ptrCast(&pk),     @ptrCast(&psa), @ptrCast(&psb),  @ptrCast(&psc),
            @ptrCast(&pscale), @ptrCast(&pmd), @ptrCast(&pseq), @ptrCast(&pmds),
            @ptrCast(&pcb),
        };
        self.ctx.launch(f, .{ @intCast(n / 128), @intCast(m / 128), @intCast(gs) }, .{ 128, 1, 1 }, 0, &params) catch return error.CudaError;
    }

    /// softmax_md_f16: MD[rows][2] f32 = {max, 1/sum} per row of S[rows][pn] f16
    /// (valid cols 0..seq). One block (256) per row; static 2 KiB shared.
    fn launchSoftmaxMd(self: *Backend, f: cu.CUfunction, s: DeviceBuffer, md: DeviceBuffer, rows: usize, pn: usize, seq: usize, qpad: usize, cbase: u32) Error!void {
        var ps = s.ptr();
        var pmd = md.ptr();
        var pnn: u32 = @intCast(pn);
        var pseq: u32 = @intCast(seq);
        var pqp: u32 = @intCast(qpad);
        var pcb = cbase;
        var params = [_]?*anyopaque{ @ptrCast(&ps), @ptrCast(&pmd), @ptrCast(&pnn), @ptrCast(&pseq), @ptrCast(&pqp), @ptrCast(&pcb) };
        self.ctx.launch(f, .{ @intCast(rows), 1, 1 }, .{ 256, 1, 1 }, 0, &params) catch return error.CudaError;
    }

    /// softmax_row: P[rows][pn] f16 = softmax(scale*S[rows][pn]) over valid cols
    /// 0..seq, pad cols -> 0. One block (256) per row; 1 KiB shared for the reduction.
    /// `rows` may span several batched heads (S contiguous [gs*mpad][pn]).
    fn launchSoftmax(self: *Backend, f: cu.CUfunction, s: DeviceBuffer, p: DeviceBuffer, rows: usize, pn: usize, seq: usize, scale: f32) Error!void {
        var ps = s.ptr();
        var pp = p.ptr();
        var pnn: u32 = @intCast(pn); // padded width = mpad
        var pseq: u32 = @intCast(seq);
        var psc: f32 = scale;
        var params = [_]?*anyopaque{ @ptrCast(&ps), @ptrCast(&pp), @ptrCast(&pnn), @ptrCast(&pseq), @ptrCast(&psc) };
        self.ctx.launch(f, .{ @intCast(rows), 1, 1 }, .{ 256, 1, 1 }, 256 * 4, &params) catch return error.CudaError;
    }

    /// a *= sigmoid(b), in place.
    pub fn sigmoidMul(self: *Backend, a: DeviceBuffer, b: DeviceBuffer, total: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        std.debug.assert(a.dt == b.dt);
        try self.dualElemsAt("sigmoid_mul", a.dt, a, b, null, null, .{ @intCast(total), 0, 0, 0, 0, 0, 0 }, .{ 0, 0 }, total);
    }

    /// a = silu(a)*b, in place (a=gate, b=up).
    /// f16 SwiGLU gate (c16 chain): a = silu(a)*b, all f16.
    pub fn siluMul16(self: *Backend, a: DeviceBuffer, b: DeviceBuffer, total: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        std.debug.assert(total % 2 == 0);
        try self.dualElems("silu_mul16", a, b, null, a, .{ @intCast(total / 2), 0, 0, 0, 0, 0, 0 }, .{ 1.0, 0 }, total / 2);
    }

    pub fn siluMul(self: *Backend, a: DeviceBuffer, b: DeviceBuffer, total: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        std.debug.assert(a.dt == b.dt);
        try self.dualElemsAt("silu_mul", a.dt, a, b, null, null, .{ @intCast(total), 0, 0, 0, 0, 0, 0 }, .{ 0, 0 }, total);
    }

    /// `siluMul` times `scale` before the store (`elt.siluMulScaled`).
    pub fn siluMulScaled(self: *Backend, a: DeviceBuffer, b: DeviceBuffer, total: usize, scale: f32) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        if (a.dt != b.dt) return error.UnsupportedDtype;
        try self.dualElemsAt("silu_mul_scaled", a.dt, a, b, null, null, .{ @intCast(total), 0, 0, 0, 0, 0, 0 }, .{ scale, 0 }, total);
    }

    /// `dst` (any dtype) = `src` (f32) * `scale` (`elt.scaleTo`).
    pub fn opScaleTo(self: *Backend, src: DeviceBuffer, dst: DeviceBuffer, total: usize, scale: f32) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        if (src.dt != .f32) return error.UnsupportedDtype;
        try self.dualElemsAt("scale_to", dst.dt, src, dst, null, null, .{ @intCast(total), 0, 0, 0, 0, 0, 0 }, .{ scale, 0 }, total);
    }

    /// x ([2h][2w][co]) += `DupUp3D(s)`, `s` the [h][w][ci] stage input, both at `x`'s
    /// dtype (`wan_vae.dupUpAdd`).
    pub fn dupUpAdd(self: *Backend, x: DeviceBuffer, s: DeviceBuffer, h: usize, w: usize, ci: usize, co: usize, ft: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        std.debug.assert(x.dt == s.dt);
        const total = 4 * h * w * co;
        try self.dualElemsAt("dup_up_add", x.dt, x, s, null, null, .{ @intCast(total), @intCast(co), @intCast(ci), @intCast(w), @intCast(ft), 0, 0 }, .{ 0, 0 }, total);
    }

    /// a = situ(hidden = a, gate = b), in place (MOSS-Image's FFN), both at `a`'s dtype.
    pub fn situ(self: *Backend, a: DeviceBuffer, b: DeviceBuffer, total: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        std.debug.assert(a.dt == b.dt);
        try self.dualElemsAt("situ", a.dt, a, b, null, null, .{ @intCast(total), 0, 0, 0, 0, 0, 0 }, .{ 0, 0 }, total);
    }

    /// GeGLU gate: a = geluTanh(a) * b, in place (Gemma FFN). total = elements.
    pub fn geluMul(self: *Backend, a: DeviceBuffer, b: DeviceBuffer, total: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        try self.dualElems("gelu_mul", a, b, null, null, .{ @intCast(total), 0, 0, 0, 0, 0, 0 }, .{ 0, 0 }, total);
    }

    /// a = gelu_quick(a) * b, in place (gemma4v vision FFN: gelu_quick(gate)*up).
    pub fn geluQuickMul(self: *Backend, a: DeviceBuffer, b: DeviceBuffer, total: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        try self.dualElems("gelu_quick_mul", a, b, null, null, .{ @intCast(total), 0, 0, 0, 0, 0, 0 }, .{ 0, 0 }, total);
    }

    /// a = geluTanh(a), in place. total = element count.
    pub fn gelu(self: *Backend, a: DeviceBuffer, total: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        try self.dualElemsAt("gelu", a.dt, a, null, null, null, .{ @intCast(total), 0, 0, 0, 0, 0, 0 }, .{ 0, 0 }, total);
    }

    /// a = x*sigmoid(1.702x), in place, CLIP-L's FFN activation. total = element count.
    pub fn geluQuick(self: *Backend, a: DeviceBuffer, total: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        try self.dualElems("gelu_quick", a, null, null, null, .{ @intCast(total), 0, 0, 0, 0, 0, 0 }, .{ 0, 0 }, total);
    }

    /// a = 0.5x(1 + erf(x/sqrt2)), in place, CLIP-G's FFN activation. NOT
    /// interchangeable with `gelu` (tanh) or `geluQuick`. total = element count.
    pub fn geluErf(self: *Backend, a: DeviceBuffer, total: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        try self.dualElemsAt("gelu_erf", a.dt, a, null, null, null, .{ @intCast(total), 0, 0, 0, 0, 0, 0 }, .{ 0, 0 }, total);
    }

    /// a += mod[gate_off + col] * b, in place (residual with gate). total=rows*dim.
    pub fn gatedAdd(self: *Backend, a: DeviceBuffer, b: DeviceBuffer, mod: DeviceBuffer, total: usize, dim: usize, gate_off: usize) Error!void {
        return self.gatedAddRows(a, b, mod, total, dim, gate_off, null, 0);
    }

    /// `gatedAdd` with a per-ROW modulation row; see `rmsModRows`. `idx` is one u32
    /// per row, i.e. `total / dim` entries.
    pub fn gatedAddRows(self: *Backend, a: DeviceBuffer, b: DeviceBuffer, mod: DeviceBuffer, total: usize, dim: usize, gate_off: usize, idx: ?DeviceBuffer, idx_stride: usize) Error!void {
        return self.gatedAddRowsAt(a, 0, b, 0, mod, total, dim, gate_off, idx, 0, idx_stride);
    }

    /// `gatedAddRows` over a row RANGE; see `rmsModRowsAt` for why the offsets are
    /// kernel arguments. `a_row`/`b_row` are ROW offsets, converted here.
    pub fn gatedAddRowsAt(self: *Backend, a: DeviceBuffer, a_row: usize, b: DeviceBuffer, b_row: usize, mod: DeviceBuffer, total: usize, dim: usize, gate_off: usize, idx: ?DeviceBuffer, idx_row: usize, idx_stride: usize) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        // Same pairing as `rmsModRows`: no index buffer means no index stride.
        const stride: u32 = if (idx == null) 0 else @intCast(idx_stride);
        std.debug.assert(a.dt == b.dt);
        try self.dualElemsAt("gated_add", a.dt, a, b, mod, idx, .{ @intCast(total), @intCast(dim), @intCast(gate_off), stride, @intCast(a_row * dim), @intCast(b_row * dim), @intCast(idx_row) }, .{ 0, 0 }, total);
    }

    /// `gatedAddRowsAt` into `a` at its own dtype from an f32 `b`, times `scale`.
    pub fn gatedAddScaledRowsAt(self: *Backend, a: DeviceBuffer, a_row: usize, b: DeviceBuffer, b_row: usize, mod: DeviceBuffer, total: usize, dim: usize, gate_off: usize, idx: ?DeviceBuffer, idx_row: usize, idx_stride: usize, scale: f32) Error!void {
        self.ptic();
        defer self.ptoc(.elt);
        const stride: u32 = if (idx == null) 0 else @intCast(idx_stride);
        std.debug.assert(b.dt == .f32);
        try self.dualElemsAt("gated_add_scaled", a.dt, a, b, mod, idx, .{ @intCast(total), @intCast(dim), @intCast(gate_off), stride, @intCast(a_row * dim), @intCast(b_row * dim), @intCast(idx_row) }, .{ scale, 0 }, total);
    }
};

test {
    _ = Backend;
}

/// Random ggml block-quant weight bytes with every block's f16 scale fields
/// pinned to small finite values (random u16 bit patterns include NaN/inf).
fn testQuantWeightBytes(gpa: std.mem.Allocator, dt: dtypes.DType, rows: usize, cols: usize, seed: u64) ![]u8 {
    var prng = std.Random.DefaultPrng.init(seed);
    const rand = prng.random();
    const wbytes = try gpa.alloc(u8, dt.storageBytes(rows * cols));
    rand.bytes(wbytes);
    @import("tp_core").quants.pinScales(dt, wbytes, 0x2A66, 0x251F); // 0.05, 0.02
    return wbytes;
}

// Gated on a CUDA device: every block quant's dual kernel (kernels/dual/quant.zig)
// against ggml. Both entry points are checked,
// because they read `value` through different paths: the dequantizer walks the
// tensor as one stream from byte 0, the GEMV points it at a row base, and a
// row-base slip is invisible on a one-row weight.
//
// The four IQ formats decode through a table with nothing in the block to check
// it against, so a table that failed to upload, or landed at the wrong offset,
// yields plausible small numbers rather than a fault. ggml is the only reference
// that catches it.
test "every block quant's dual device decode matches ggml" {
    const quants = @import("tp_core").quants;
    const gpa = std.testing.allocator;
    const be = try test_device.cudaBackend(gpa);
    defer be.deinit();

    const rows = 8;
    const cols = 512; // two super-blocks per row
    // Not just the formats whose only decode this is: the rest also have a
    // hand-written kernel, and comparing the two (`TP_DUAL_DECODE`, `vk-gemv-bench`)
    // is meaningless unless both compute the same thing.
    const dts = dtypes.DType.block_quants;

    // ⚠️ Every weight stays alive to the end: the device weight cache keys on the
    // HOST POINTER, so a freed one's address serves the next dtype's upload.
    var ws: [dts.len][]u8 = undefined;
    inline for (dts, 0..) |dt, i| ws[i] = try testQuantWeightBytes(gpa, dt, rows, cols, 11 + i * 13);
    defer for (ws) |w| gpa.free(w);

    var prng = std.Random.DefaultPrng.init(9001);
    const x = try gpa.alloc(f32, cols);
    defer gpa.free(x);
    for (x) |*v| v.* = prng.random().float(f32) * 2.0 - 1.0;

    // The q8_1 activation the int8 kernels see: x̂ = d * rni(x * 127/amax) per
    // 32-block, the same rounding `quantize_q8_1` does.
    const xq = try gpa.alloc(f32, cols);
    defer gpa.free(xq);
    {
        var blk: usize = 0;
        while (blk < cols / 32) : (blk += 1) {
            var amax: f32 = 0;
            for (x[blk * 32 ..][0..32]) |xi| amax = @max(amax, @abs(xi));
            const d: f32 = amax / 127.0;
            const inv: f32 = if (amax == 0) 0 else 127.0 / amax;
            for (0..32) |j| xq[blk * 32 + j] = d * @round(x[blk * 32 + j] * inv);
        }
    }

    const x_d = try be.tensorCreate(cols * 4);
    const y_d = try be.tensorCreate(rows * 4);
    const w16_host = try gpa.alloc(u16, rows * cols);
    defer gpa.free(w16_host);
    const y = try gpa.alloc(f32, rows);
    defer gpa.free(y);
    const want = try gpa.alloc(f32, rows * cols);
    defer gpa.free(want);
    defer {
        var xd = x_d;
        var yd = y_d;
        be.tensorDestroy(&xd);
        be.tensorDestroy(&yd);
    }
    try be.tensorUpload(x_d, std.mem.sliceAsBytes(x));

    inline for (dts, 0..) |dt, i| {
        const w = ws[i];
        quants.dequantSlice(dt, w, 0, rows * cols, want);

        const w_db = try be.cachedWeight(w);
        const w16 = try be.opDequantF16(dt, w_db, rows * cols);
        try be.tensorDownload(w16, std.mem.sliceAsBytes(w16_host));
        for (want, w16_host, 0..) |ref, got16, e| {
            const got: f32 = @floatCast(@as(f16, @bitCast(got16)));
            errdefer std.debug.print("{s} dequant element {d}: got {d}, want {d}\n", .{ @tagName(dt), e, got, ref });
            // f16 storage: the tolerance is the output width, not the decode.
            try std.testing.expectApproxEqAbs(ref, got, @max(1e-4, @abs(ref) * 1e-3));
        }

        // The f32 dual GEMV. `opGemvQuant` reaches it for the six; q4_k needs the
        // explicit form, since for q4_k `opGemvQuant` means the hand kernel.
        try be.opGemvQuantDualF32(dt, y_d, x_d, w, 1.0, rows, cols);
        try be.tensorDownload(y_d, std.mem.sliceAsBytes(y));
        for (0..rows) |r| {
            var acc: f64 = 0;
            for (want[r * cols ..][0..cols], x) |wv, xv| acc += @as(f64, wv) * xv;
            errdefer std.debug.print("{s} gemv row {d}: got {d}, want {d}\n", .{ @tagName(dt), r, y[r], acc });
            try std.testing.expectApproxEqAbs(@as(f32, @floatCast(acc)), y[r], 2e-3);
        }

        // The int8 twin, against the SAME activation quantized as the kernel sees
        // it, so the only difference left is the weight decode.
        try be.opGemvQuantizeX(x_d, cols);
        try be.opGemvQuantDualQ8(dt, y_d, w, 1.0, rows, cols);
        try be.tensorDownload(y_d, std.mem.sliceAsBytes(y));
        for (0..rows) |r| {
            var acc: f64 = 0;
            for (want[r * cols ..][0..cols], xq) |wv, xv| acc += @as(f64, wv) * xv;
            errdefer std.debug.print("{s} q8 gemv row {d}: got {d}, want {d}\n", .{ @tagName(dt), r, y[r], acc });
            try std.testing.expectApproxEqAbs(@as(f32, @floatCast(acc)), y[r], 3e-3);
        }
    }
}

// Gated on a CUDA device: under a budget, a pin cap set before the working set existed
// leaves room that streamed weights only churn through, and `pinMeasured` turns it into
// pins, so only what cannot fit re-uploads each pass.
test "pinMeasured pins the room a guessed reserve left to streaming" {
    const gpa = std.testing.allocator;
    const be = try test_device.cudaBackend(gpa);
    defer be.deinit();
    const n = 24;
    const size = 8 << 20;
    var hosts: [n][]u8 = undefined;
    for (&hosts, 0..) |*h, i| {
        h.* = try gpa.alloc(u8, size);
        @memset(h.*, @intCast(i));
    }
    defer for (hosts) |h| gpa.free(h);
    // The cache keys on these host buffers, so it lets go of them before they are freed.
    defer be.evictWeights();

    var ws = try be.tensorCreate(64 << 20);
    defer be.tensorDestroy(&ws);
    const working_set = be.deviceUsed();
    be.budget_override = working_set + 16 * size;
    be.pin_budget = 4 * size;

    const Scan = struct {
        fn run(b: *Backend, hs: []const []u8) !u64 {
            const before = b.weightUploadBytes();
            for (hs) |h| {
                _ = try b.cachedWeight(h);
                b.ctx.launch_seq += 1; // the op that read it
            }
            return b.weightUploadBytes() - before;
        }
    };
    for (0..2) |_| _ = try Scan.run(be, &hosts);
    const guessed = try Scan.run(be, &hosts);

    const margin = size;
    const cap = be.pinMeasured(working_set, margin, null) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(16 * size - weight_pin.stream_window_weights * size, cap);
    for (0..2) |_| _ = try Scan.run(be, &hosts);
    const measured = try Scan.run(be, &hosts);

    errdefer std.debug.print("uploads per pass: guessed {d} MiB, measured {d} MiB; pinned {d} MiB\n", .{ guessed >> 20, measured >> 20, be.pinnedWeightBytes() >> 20 });
    try std.testing.expectEqual(@as(u64, cap), be.pinnedWeightBytes());
    // Every weight past the pins re-uploads each pass, and nothing pinned does.
    try std.testing.expectEqual(@as(u64, n * size - 4 * size), guessed);
    try std.testing.expectEqual(@as(u64, n * size - cap), measured);
    try std.testing.expect(be.deviceUsed() <= be.budget_override);
    // Nothing left to raise.
    try std.testing.expectEqual(@as(?u64, null), be.pinMeasured(working_set, margin, null));
}

// Gated on a CUDA device: a forward frees its largest activation before it ends, so what
// it holds afterwards understates what it needed. Armed from that, the next forward
// demotes pins when the activation comes back; armed from the working-set high-water, it
// demotes none. Weights, pinned or streamed, never move the high-water.
test "a pin cap armed from the working-set peak demotes nothing where the after-step set does" {
    const gpa = std.testing.allocator;
    const be = try test_device.cudaBackend(gpa);
    defer be.deinit();
    const n = 24;
    const size = 8 << 20;
    var hosts: [n][]u8 = undefined;
    for (&hosts, 0..) |*h, i| {
        h.* = try gpa.alloc(u8, size);
        @memset(h.*, @intCast(i));
    }
    defer for (hosts) |h| gpa.free(h);
    defer be.evictWeights();
    be.budget_override = be.deviceUsed() + 20 * size;

    const Forward = struct {
        fn run(b: *Backend, hs: []const []u8, reserve: u64) !struct { demoted: u64, after: u64, peak: u64 } {
            b.evictWeights();
            b.pin_budget = b.budget_override -| reserve;
            b.pin_floor = reserve;
            b.resetWorkingSetPeak();
            const d0 = b.demotions;
            var held = try b.tensorCreate(size);
            defer b.tensorDestroy(&held);
            const before_walk = b.workingSetPeak();
            for (hs) |h| {
                _ = try b.cachedWeight(h);
                b.ctx.launch_seq += 1; // the op that read it
            }
            try std.testing.expectEqual(before_walk, b.workingSetPeak());
            var spike = try b.tensorCreate(6 * size);
            b.tensorDestroy(&spike);
            try std.testing.expect(b.deviceUsed() <= b.budget_override);
            return .{ .demoted = b.demotions - d0, .after = b.nonWeightBytes(), .peak = b.workingSetPeak() };
        }
    };

    const probe = try Forward.run(be, &hosts, 12 * size);
    try std.testing.expectEqual(@as(u64, 0), probe.demoted);
    try std.testing.expectEqual(probe.after + 6 * size, probe.peak);
    const reserveFor = struct {
        fn f(b: *Backend, ws: u64) u64 {
            return weight_pin.reserve(b, weight_pin.expectedWorkingSet(.{ .bytes = ws, .scratch_cap = 0 }, 0), weight_pin.pinMargin(b, size));
        }
    }.f;
    const after = try Forward.run(be, &hosts, reserveFor(be, probe.after));
    const peak = try Forward.run(be, &hosts, reserveFor(be, probe.peak));
    errdefer std.debug.print("demoted: after-step arm {d}, peak arm {d}; working set {d} MiB after, {d} MiB peak\n", .{ after.demoted, peak.demoted, probe.after >> 20, probe.peak >> 20 });
    try std.testing.expect(after.demoted > 0);
    try std.testing.expectEqual(@as(u64, 0), peak.demoted);
    try std.testing.expectEqual(probe.peak, peak.peak);
}

// Gated on a CUDA device: a weight dropped while its prefetch is still queued must not
// be freed before the prefetch thread has issued it, or the thread later reads the
// caller's freed host bytes and DMAs into a freed or recycled device buffer.
test "every way of dropping a weight waits out a prefetch still queued for it" {
    const gpa = std.testing.allocator;
    const be = try test_device.cudaBackend(gpa);
    defer be.deinit();
    be.enableAsyncStreaming(std.testing.io);
    if (!be.async_uploads) return error.SkipZigTest;
    const host = try gpa.alloc(u8, 1 << 20);
    defer gpa.free(host);
    @memset(host, 0x5a);
    const key = @intFromPtr(host.ptr);
    // With no launch yet, every entry counts as fetched since the last one (`opHolds`).
    be.ctx.launch_seq = 1;

    const Drop = enum { range, scope_end, unpinned, trim, all };
    for (std.enums.values(Drop)) |drop| {
        errdefer std.debug.print("drop path: {t}\n", .{drop});
        if (drop == .scope_end) be.weightScopeBegin();
        be.pf_test.waited.store(false, .release);
        be.pf_test.hold.store(true, .release);
        errdefer be.pf_test.hold.store(false, .release);
        be.prefetchWeight(host);
        const gen = (be.weights.map.get(key) orelse return error.TestUnexpectedResult).pf_gen;
        try std.testing.expect(gen != 0 and be.pf_completed.load(.acquire) < gen);

        // Opens the gate once the drop blocks on the request, or has returned without.
        var returned: std.atomic.Value(bool) = .init(false);
        const opener = try std.Thread.spawn(.{}, struct {
            fn run(b: *Backend, r: *std.atomic.Value(bool)) void {
                while (!b.pf_test.waited.load(.acquire) and !r.load(.acquire)) std.Thread.yield() catch {};
                b.pf_test.hold.store(false, .release);
            }
        }.run, .{ be, &returned });
        switch (drop) {
            .range => be.evictWeightRange(host),
            .scope_end => be.weightScopeEnd(),
            .unpinned => _ = be.evictUnpinned(),
            .trim => _ = be.trimUnpinned(0),
            .all => be.evictWeights(),
        }
        const issued = be.pf_completed.load(.acquire) >= gen;
        returned.store(true, .release);
        opener.join();
        try std.testing.expect(issued);
        try std.testing.expect(!be.weights.map.contains(key));
    }
}

// Gated on a CUDA device: a prefetch whose cache entry cannot be recorded must not reach
// the ring, or its buffer and event are left with no owner while the thread DMAs into it.
test "a prefetch that cannot get a cache slot is not queued and gives back its buffer" {
    const gpa = std.testing.allocator;
    const be = try test_device.cudaBackend(gpa);
    defer be.deinit();
    be.enableAsyncStreaming(std.testing.io);
    if (!be.async_uploads) return error.SkipZigTest;
    const host = try gpa.alloc(u8, 1 << 20);
    defer gpa.free(host);
    @memset(host, 0x5a);
    const key = @intFromPtr(host.ptr);

    const head0 = be.pf_head.load(.acquire);
    const used0 = be.ctx.device_used;
    const pinned0 = be.pinned_bytes;
    const streamed0 = be.streamed_bytes;
    var failing = std.testing.FailingAllocator.init(gpa, .{ .fail_index = 0 });
    be.gpa = failing.allocator();
    be.prefetchWeight(host);
    be.gpa = gpa;
    errdefer std.debug.print("head {d}->{d} device_used {d}->{d} pinned {d}->{d} streamed {d}->{d}\n", .{
        head0, be.pf_head.load(.acquire), used0, be.ctx.device_used, pinned0, be.pinned_bytes, streamed0, be.streamed_bytes,
    });
    try std.testing.expect(failing.has_induced_failure);
    try std.testing.expectEqual(head0, be.pf_head.load(.acquire));
    try std.testing.expect(!be.weights.map.contains(key));
    try std.testing.expectEqual(used0, be.ctx.device_used);
    try std.testing.expectEqual(pinned0, be.pinned_bytes);
    try std.testing.expectEqual(streamed0, be.streamed_bytes);

    // With the allocator back, the same weight queues and is cached.
    be.prefetchWeight(host);
    try std.testing.expectEqual(head0 + 1, be.pf_head.load(.acquire));
    try std.testing.expect(be.weights.map.contains(key));
    be.evictWeights();
}

// Gated on a CUDA device with VMM support: a growable tensor keeps its base
// pointer and earlier contents across in-place growth (the property dynamic
// KV caches, and the decode graphs holding their pointers, rely on).
test "growable tensor grows in place" {
    const gpa = std.testing.allocator;
    const be = try test_device.cudaBackend(gpa);
    defer be.deinit();
    if (!be.ctx.vmmAvailable()) return error.SkipZigTest;

    const initial: u64 = 1 << 20;
    const max: u64 = 16 << 20;
    var gt = try be.growableCreate(initial, max);
    defer be.growableDestroy(&gt);
    try std.testing.expect(gt.va_size >= max);
    try std.testing.expect(gt.buf.size >= initial and gt.buf.size < max);
    const base = gt.buf.ptr();

    // Fill the initial commit, grow twice, then read the whole range back.
    const n0: usize = @intCast(initial / 4);
    const host = try gpa.alloc(f32, n0);
    defer gpa.free(host);
    for (host, 0..) |*v, i| v.* = @floatFromInt(i % 251);
    try be.tensorUpload(gt.buf, std.mem.sliceAsBytes(host));

    try be.growableEnsure(&gt, 5 << 20);
    try std.testing.expectEqual(base, gt.buf.ptr());
    try std.testing.expect(gt.buf.size >= 5 << 20);
    const mid = gt.buf.size;
    try be.growableEnsure(&gt, max);
    try std.testing.expectEqual(base, gt.buf.ptr());
    try std.testing.expect(gt.buf.size >= max and gt.buf.size > mid);

    // The pre-growth contents survive, and the grown tail is writable.
    const back = try gpa.alloc(f32, n0);
    defer gpa.free(back);
    try be.tensorDownload(dbFromPtr(base, initial), std.mem.sliceAsBytes(back));
    try std.testing.expectEqualSlices(f32, host, back);
    try be.tensorUpload(dbFromPtr(base + max - 4096, 4096), std.mem.sliceAsBytes(host[0..1024]));

    // Past the reservation is a hard error, not silent growth.
    try std.testing.expectError(error.DeviceOutOfMemory, be.growableEnsure(&gt, max + (32 << 20)));
}

// Gated on a CUDA device: the MoE combine gather (`moe_combine`) against a host
// reference. What it is really pinning is the SLOT MAPPING — every token reads its
// own `used` rows, through a permutation, and scales each by that ROW's weight —
// because a wrong row or a wrong scale is an O(1) error, while the arithmetic
// itself is an 8-term f32 dot whose last bit depends on whether the multiply-add
// contracts. So the reference is f64 and the bound is a rounding bound; demanding
// bit-equality against a host `@mulAdd` chain fails on the last ulp for reasons
// that say nothing about the kernel.
test "moe_combine matches a host combine" {
    const gpa = std.testing.allocator;
    const be = try test_device.cudaBackend(gpa);
    defer be.deinit();
    var prng = std.Random.DefaultPrng.init(0xC0DE);
    const rand = prng.random();
    const tokens = 37;
    const used = 8;
    const width = 96;
    const rows = tokens * used + 13; // a few padding rows nobody references
    const src = try gpa.alloc(f32, rows * width);
    defer gpa.free(src);
    const scales = try gpa.alloc(f32, rows);
    defer gpa.free(scales);
    const slot_rows = try gpa.alloc(u32, tokens * used);
    defer gpa.free(slot_rows);
    for (src) |*v| v.* = rand.floatNorm(f32);
    for (scales) |*v| v.* = rand.float(f32);
    // a random permutation of the referenced rows
    for (slot_rows, 0..) |*r, i| r.* = @intCast(i);
    rand.shuffle(u32, slot_rows);
    const ref = try gpa.alloc(f64, tokens * width);
    defer gpa.free(ref);
    for (0..tokens) |t| for (0..width) |j| {
        var acc: f64 = 0;
        for (0..used) |k| {
            const r = slot_rows[t * used + k];
            acc += @as(f64, src[r * width + j]) * scales[r];
        }
        ref[t * width + j] = acc;
    };
    var d_src = try be.tensorCreate(src.len * 4);
    var d_scales = try be.tensorCreate(scales.len * 4);
    var d_slots = try be.tensorCreate(slot_rows.len * 4);
    var d_dst = try be.tensorCreate(ref.len * 4);
    defer {
        be.tensorDestroy(&d_src);
        be.tensorDestroy(&d_scales);
        be.tensorDestroy(&d_slots);
        be.tensorDestroy(&d_dst);
    }
    try be.tensorUpload(d_src, std.mem.sliceAsBytes(src));
    try be.tensorUpload(d_scales, std.mem.sliceAsBytes(scales));
    try be.tensorUpload(d_slots, std.mem.sliceAsBytes(slot_rows));
    try be.opMoeCombine(d_dst, d_src, d_slots, d_scales, tokens, used, width);
    const got = try gpa.alloc(f32, ref.len);
    defer gpa.free(got);
    try be.tensorDownload(d_dst, std.mem.sliceAsBytes(got));
    for (ref, got, 0..) |want, have, i| {
        const tol = 1e-6 * @max(1.0, @abs(want));
        errdefer std.debug.print("moe_combine [{d}] (token {d}, col {d}): gpu {d} vs f64 {d}\n", .{ i, i / width, i % width, have, want });
        try std.testing.expect(@abs(@as(f64, have) - want) <= tol);
    }
}

test "device q6_k dequant matches the CPU decode" {
    const gpa = std.testing.allocator;
    const be = try test_device.cudaBackend(gpa);
    defer be.deinit();
    var prng = std.Random.DefaultPrng.init(0x66);
    const rand = prng.random();
    const blocks = 3 * 100 + 1; // odd count: half the super-blocks sit at 2-byte alignment
    const elems = blocks * 256;
    const raw = try gpa.alloc(u8, blocks * 210);
    defer gpa.free(raw);
    rand.bytes(raw);
    for (0..blocks) |b| {
        const d: f16 = @floatCast(rand.float(f32) * 0.01);
        @memcpy(raw[b * 210 + 208 ..][0..2], std.mem.asBytes(&d));
    }
    const ref = try gpa.alloc(f32, elems);
    defer gpa.free(ref);
    const quants = @import("tp_core").quants;
    quants.raw.dequantRow(14, raw, elems, ref) catch return error.SkipZigTest; // GGML_TYPE_Q6_K
    var d_in = try be.tensorCreate(raw.len);
    defer be.tensorDestroy(&d_in);
    try be.tensorUpload(d_in, raw);
    const out = try be.opDequantF16(.q6_k, d_in, elems);
    const got = try gpa.alloc(u16, elems);
    defer gpa.free(got);
    try be.tensorDownload(out, std.mem.sliceAsBytes(got));
    // The CPU decode is f32; the device rounds once to f16, so compare at f16.
    for (ref, got, 0..) |r, g, idx| {
        const want: u16 = @bitCast(@as(f16, @floatCast(r)));
        errdefer std.debug.print("q6_k dequant mismatch at {d}: cpu {x} device {x}\n", .{ idx, want, g });
        try std.testing.expectEqual(want, g);
    }
}

test "causal tensor-core attention matches the flash-split kernel" {
    const gpa = std.testing.allocator;
    const be = try test_device.cudaBackend(gpa);
    defer be.deinit();
    var prng = std.Random.DefaultPrng.init(0xA77);
    const rand = prng.random();
    const n_heads = 32;
    const kv_heads = 8;
    const hd = 128;
    const pos0 = 301;
    const seq_q = 203;
    const seq_kv = pos0 + seq_q;
    const q = try gpa.alloc(f32, seq_q * n_heads * hd);
    defer gpa.free(q);
    const k = try gpa.alloc(f32, seq_kv * kv_heads * hd);
    defer gpa.free(k);
    const v = try gpa.alloc(f32, seq_kv * kv_heads * hd);
    defer gpa.free(v);
    for (q) |*x| x.* = rand.floatNorm(f32);
    for (k) |*x| x.* = rand.floatNorm(f32);
    for (v) |*x| x.* = rand.floatNorm(f32);
    var d_q = try be.tensorCreate(q.len * 4);
    var d_k = try be.tensorCreate(k.len * 4);
    var d_v = try be.tensorCreate(v.len * 4);
    var d_ref = try be.tensorCreate(seq_q * n_heads * hd * 4);
    var d_got = try be.tensorCreate(seq_q * n_heads * hd * 4);
    var d_scr = try be.tensorCreate(seq_q * n_heads * (hd + 4) * 4);
    defer {
        be.tensorDestroy(&d_q);
        be.tensorDestroy(&d_k);
        be.tensorDestroy(&d_v);
        be.tensorDestroy(&d_ref);
        be.tensorDestroy(&d_got);
        be.tensorDestroy(&d_scr);
    }
    try be.tensorUpload(d_q, std.mem.sliceAsBytes(q));
    try be.tensorUpload(d_k, std.mem.sliceAsBytes(k));
    try be.tensorUpload(d_v, std.mem.sliceAsBytes(v));
    const scale: f32 = 1.0 / @sqrt(@as(f32, hd));
    try be.opAttnDecode(d_q, d_k, d_v, d_ref, d_scr, pos0 + 1, seq_q, n_heads, kv_heads, hd, 1, scale, 0, 0, false, .f32);
    try be.opAttnTCCausal(d_q, d_k, d_v, d_got, seq_q, seq_kv, n_heads, kv_heads, hd, scale, pos0);
    const ref = try gpa.alloc(f32, seq_q * n_heads * hd);
    defer gpa.free(ref);
    const got = try gpa.alloc(f32, seq_q * n_heads * hd);
    defer gpa.free(got);
    try be.tensorDownload(d_ref, std.mem.sliceAsBytes(ref));
    try be.tensorDownload(d_got, std.mem.sliceAsBytes(got));
    var max_err: f32 = 0;
    var max_ref: f32 = 0;
    for (ref, got) |r, g| {
        max_err = @max(max_err, @abs(r - g));
        max_ref = @max(max_ref, @abs(r));
    }
    errdefer std.debug.print("causal tc attn: max|err|={e} max|ref|={e}\n", .{ max_err, max_ref });
    try std.testing.expect(max_err < 2e-2 * @max(1.0, max_ref));
}

test "hgemm_experts matches a host GEMM per expert" {
    const gpa = std.testing.allocator;
    const be = try test_device.cudaBackend(gpa);
    defer be.deinit();
    var prng = std.Random.DefaultPrng.init(0xE7);
    const rand = prng.random();
    const n_experts = 5;
    const rows = 256;
    const cols = 320;
    // ragged counts incl. one over 128 (two tiles), one empty
    const counts = [n_experts]usize{ 130, 0, 7, 128, 1 };
    var total: usize = 0;
    for (counts) |c| total += c;
    const a_rows = std.mem.alignForward(usize, total, 128) + 128;
    const w = try gpa.alloc(f16, n_experts * rows * cols);
    defer gpa.free(w);
    const a = try gpa.alloc(f16, a_rows * cols);
    defer gpa.free(a);
    for (w) |*v| v.* = @floatCast(rand.floatNorm(f32) * 0.25);
    for (a) |*v| v.* = @floatCast(rand.floatNorm(f32) * 0.25);
    var groups: [8]u32 = undefined;
    var tiles: usize = 0;
    var off: usize = 0;
    for (counts, 0..) |c, e| {
        var at: usize = 0;
        while (at < c) : (at += 128) {
            groups[tiles] = kernels.hgemmGroup(e, @min(128, c - at), off + at);
            tiles += 1;
        }
        off += c;
    }
    // reference in f32 over the exact f16 inputs
    const ref = try gpa.alloc(f32, total * rows);
    defer gpa.free(ref);
    off = 0;
    for (counts, 0..) |c, e| {
        for (0..c) |i| for (0..rows) |r| {
            var acc: f32 = 0;
            for (0..cols) |k| acc += @as(f32, @floatCast(a[(off + i) * cols + k])) * @as(f32, @floatCast(w[(e * rows + r) * cols + k]));
            ref[(off + i) * rows + r] = acc;
        };
        off += c;
    }
    var d_w = try be.tensorCreate(w.len * 2);
    var d_a = try be.tensorCreate(a.len * 2);
    var d_g = try be.tensorCreate(groups.len * 4);
    var d_y = try be.tensorCreate((total + 128) * rows * 4);
    defer {
        be.tensorDestroy(&d_w);
        be.tensorDestroy(&d_a);
        be.tensorDestroy(&d_g);
        be.tensorDestroy(&d_y);
    }
    try be.tensorUpload(d_w, std.mem.sliceAsBytes(w));
    try be.tensorUpload(d_a, std.mem.sliceAsBytes(a));
    try be.tensorUpload(d_g, std.mem.sliceAsBytes(groups[0..tiles]));
    // poison y: rows past a tile's count must stay untouched
    try be.ctx.memsetD32(.{ .ptr = d_y.ptr(), .bytes = @intCast(d_y.size) }, 0x7fc00000, (total + 128) * rows);
    try be.opGemmF16Experts(d_y, d_w, d_a, d_g, tiles, rows, cols);
    const got = try gpa.alloc(f32, (total + 128) * rows);
    defer gpa.free(got);
    try be.tensorDownload(d_y, std.mem.sliceAsBytes(got));
    var max_err: f32 = 0;
    for (ref, got[0 .. total * rows]) |r, g| max_err = @max(max_err, @abs(r - g));
    errdefer std.debug.print("hgemm_experts max|err|={e}\n", .{max_err});
    try std.testing.expect(max_err < 2e-2);
    for (got[total * rows ..]) |g| try std.testing.expect(std.math.isNan(g));
}

test "cuBLASLt f32 GEMM matches the naive f32 kernel" {
    const gpa = std.testing.allocator;
    const be = try test_device.cudaLibsBackend(gpa);
    defer be.deinit();
    var prng = std.Random.DefaultPrng.init(0x5EED);
    const rand = prng.random();
    // K2 Horizon's MoE router (100 x 2560) at decode and small-batch widths, and
    // a wider shape.
    const shapes = [_][3]usize{ .{ 100, 2560, 1 }, .{ 100, 2560, 13 }, .{ 64, 2560, 256 }, .{ 512, 1024, 96 } };
    // Each shape's weight is freed only after the LAST shape has run: the device
    // weight cache keys on the host pointer, so a freed buffer whose address the
    // next allocation reuses would be served the previous shape's upload.
    var kept: [shapes.len][]f32 = undefined;
    var n_kept: usize = 0;
    defer for (kept[0..n_kept]) |b| gpa.free(b);
    for (shapes) |sh| {
        const n = sh[0];
        const k = sh[1];
        const m = sh[2];
        const w = try gpa.alloc(f32, n * k);
        kept[n_kept] = w;
        n_kept += 1;
        const x = try gpa.alloc(f32, m * k);
        defer gpa.free(x);
        for (w) |*v| v.* = rand.floatNorm(f32);
        for (x) |*v| v.* = rand.floatNorm(f32);
        var xd = try be.tensorCreate(x.len * 4);
        var y_lt = try be.tensorCreate(m * n * 4);
        var y_ref = try be.tensorCreate(m * n * 4);
        defer {
            be.tensorDestroy(&xd);
            be.tensorDestroy(&y_lt);
            be.tensorDestroy(&y_ref);
        }
        try be.tensorUpload(xd, std.mem.sliceAsBytes(x));
        try be.opMatmulF32Lt(y_lt, xd, m, std.mem.sliceAsBytes(w), n, k, null);
        try be.opMatmul(y_ref, 0, xd, 0, m, std.mem.sliceAsBytes(w), false, n, k, 1.0, null);
        const got = try gpa.alloc(f32, m * n);
        defer gpa.free(got);
        const ref = try gpa.alloc(f32, m * n);
        defer gpa.free(ref);
        try be.tensorDownload(y_lt, std.mem.sliceAsBytes(got));
        try be.tensorDownload(y_ref, std.mem.sliceAsBytes(ref));
        var max_err: f32 = 0;
        for (got, ref) |g, r| max_err = @max(max_err, @abs(g - r));
        errdefer std.debug.print("n={d} k={d} m={d}: max|lt-ref|={e} got[0]={e} ref[0]={e}\n", .{ n, k, m, max_err, got[0], ref[0] });
        try std.testing.expect(max_err < 1e-2);
    }
}

test "cuda argmax matches cpu argmax (incl. tie -> lowest index)" {
    const gpa = std.testing.allocator;
    const be = try test_device.cudaBackend(gpa);
    defer be.deinit();

    var prng = std.Random.DefaultPrng.init(0xBEEF);
    const rand = prng.random();
    const vocabs = [_]usize{ 1, 7, 4096, 151936, 99991 };
    for (vocabs) |vocab| {
        const logits = try gpa.alloc(f32, vocab);
        defer gpa.free(logits);
        for (logits) |*v| v.* = rand.floatNorm(f32) * 5.0;
        if (vocab > 10) {
            logits[vocab / 3] = 1000.0;
            logits[vocab / 3 + 5] = 1000.0; // exact tie -> lowest index wins
        }

        var lg = try be.tensorCreate(vocab * 4);
        var out = try be.tensorCreate(4);
        var sv: DeviceBuffer = .{};
        var si: DeviceBuffer = .{};
        defer {
            be.tensorDestroy(&lg);
            be.tensorDestroy(&out);
            be.tensorDestroy(&sv);
            be.tensorDestroy(&si);
        }
        try be.tensorUpload(lg, std.mem.sliceAsBytes(logits));
        try be.opArgmax(lg, vocab, out, &sv, &si);

        var got_f: [1]f32 = undefined;
        try be.tensorDownload(out, std.mem.sliceAsBytes(&got_f));
        try std.testing.expectEqual(sample.argmax(logits), @as(u32, @intFromFloat(got_f[0])));
    }
}

test "cuda topk selects the true top-k set" {
    const gpa = std.testing.allocator;
    const be = try test_device.cudaBackend(gpa);
    defer be.deinit();

    var prng = std.Random.DefaultPrng.init(0x70FC);
    const rand = prng.random();
    const vocabs = [_]usize{ 5, 4096, 151936 };
    for (vocabs) |vocab| {
        const logits = try gpa.alloc(f32, vocab);
        defer gpa.free(logits);
        for (logits) |*v| v.* = rand.floatNorm(f32) * 6.0;

        var lg = try be.tensorCreate(vocab * 4);
        var ov: DeviceBuffer = .{};
        var oi: DeviceBuffer = .{};
        defer {
            be.tensorDestroy(&lg);
            be.tensorDestroy(&ov);
            be.tensorDestroy(&oi);
        }
        try be.tensorUpload(lg, std.mem.sliceAsBytes(logits));
        const count = try be.opTopK(lg, vocab, &ov, &oi);

        const vals = try gpa.alloc(f32, count);
        defer gpa.free(vals);
        const idxs = try gpa.alloc(f32, count);
        defer gpa.free(idxs);
        try be.tensorDownload(ov, std.mem.sliceAsBytes(vals));
        try be.tensorDownload(oi, std.mem.sliceAsBytes(idxs));

        const cands = try gpa.alloc(sample.Candidate, count);
        defer gpa.free(cands);
        for (cands, vals, idxs) |*c, v, id| c.* = .{ .id = @intFromFloat(id), .logit = v };
        std.mem.sort(sample.Candidate, cands, {}, sample.candDesc);
        const refc = try gpa.alloc(sample.Candidate, vocab);
        defer gpa.free(refc);
        for (refc, logits, 0..) |*c, v, i| c.* = .{ .id = @intCast(i), .logit = v };
        std.mem.sort(sample.Candidate, refc, {}, sample.candDesc);
        for ([_]usize{ 1, 20, 512 }) |k_want| {
            const k = @min(k_want, vocab);
            for (0..k) |r| try std.testing.expectEqual(refc[r].id, cands[r].id);
        }
    }
}

// The device penalize kernel must reproduce the CPU applyPenalties BIT-exactly
// (div.rn/mul.rn/sub.rn are IEEE round-nearest, like Zig f32 math), so the GPU
// sampling paths emit the same token the CPU path would for the same logits.
test "cuda penalize matches cpu applyPenalties bit-exactly" {
    const gpa = std.testing.allocator;
    const be = try test_device.cudaBackend(gpa);
    defer be.deinit();

    var prng = std.Random.DefaultPrng.init(0x9E4A17);
    const rand = prng.random();
    const p: sample.Params = .{ .repeat_penalty = 1.3, .presence_penalty = 0.4, .frequency_penalty = 0.17, .repeat_last_n = 64 };
    const vocabs = [_]usize{ 128, 151936 };
    for (vocabs) |vocab| {
        const logits = try gpa.alloc(f32, vocab);
        defer gpa.free(logits);
        for (logits) |*v| v.* = rand.floatNorm(f32) * 5.0; // mixed signs: both penalty branches

        // A recent window with repeats (counts > 1) and out-of-order ids.
        var recent: [40]u32 = undefined;
        for (&recent) |*t| t.* = rand.uintLessThan(u32, @intCast(vocab));
        recent[7] = recent[3]; // guaranteed duplicates
        recent[21] = recent[3];

        const want = try gpa.dupe(f32, logits);
        defer gpa.free(want);
        sample.applyPenalties(want, &recent, p);

        var lg = try be.tensorCreate(vocab * 4);
        defer be.tensorDestroy(&lg);
        try be.tensorUpload(lg, std.mem.sliceAsBytes(logits));
        var scratch: [sample.max_penalty_window]sample.PenaltyEntry = undefined;
        try be.opPenalize(lg, sample.collectPenalties(&recent, p, &scratch), p);

        const got = try gpa.alloc(f32, vocab);
        defer gpa.free(got);
        try be.tensorDownload(lg, std.mem.sliceAsBytes(got));
        try std.testing.expectEqualSlices(f32, want, got);

        // Composition sanity: argmax over the penalized device logits equals
        // the CPU argmax over the CPU-penalized logits (the greedy path).
        var out = try be.tensorCreate(4);
        var sv: DeviceBuffer = .{};
        var si: DeviceBuffer = .{};
        defer {
            be.tensorDestroy(&out);
            be.tensorDestroy(&sv);
            be.tensorDestroy(&si);
        }
        try be.opArgmax(lg, vocab, out, &sv, &si);
        var got_f: [1]f32 = undefined;
        try be.tensorDownload(out, std.mem.sliceAsBytes(&got_f));
        try std.testing.expectEqual(sample.argmax(want), @as(u32, @intFromFloat(got_f[0])));
    }
}

test "gemv quant kernels match CPU reference" {
    const quants = @import("tp_core").quants;
    const gpa = std.testing.allocator;
    const be = try test_device.cudaBackend(gpa);
    defer be.deinit();

    const rows = 16;
    const cols = 512; // two super-blocks: exercises the shared scale table
    var prng = std.Random.DefaultPrng.init(4242);
    const rand = prng.random();

    const x = try gpa.alloc(f32, cols);
    defer gpa.free(x);
    for (x) |*xi| xi.* = rand.float(f32) * 2.0 - 1.0;
    const x_d = try be.tensorCreate(cols * 4);
    const y_d = try be.tensorCreate(rows * 4);
    defer {
        var xd = x_d;
        var yd = y_d;
        be.tensorDestroy(&xd);
        be.tensorDestroy(&yd);
    }
    try be.tensorUpload(x_d, std.mem.sliceAsBytes(x));

    const row_f32 = try gpa.alloc(f32, cols);
    defer gpa.free(row_f32);
    const y = try gpa.alloc(f32, rows);
    defer gpa.free(y);

    // All four weight buffers stay alive for the whole test: the device
    // weight cache is keyed by host pointer, so free-then-realloc at the
    // same address would alias a stale upload.
    const dts = [_]dtypes.DType{ .q8_0, .q4_k, .q5_k, .q6_k, .iq4_xs };
    var ws: [dts.len][]u8 = undefined;
    inline for (dts, 0..) |dt, i| ws[i] = try testQuantWeightBytes(gpa, dt, rows, cols, 100 + i);
    defer for (ws) |w| gpa.free(w);

    inline for (dts, 0..) |dt, i| {
        const w = ws[i];
        try be.opGemvQuant(dt, y_d, x_d, w, 1.0, rows, cols);
        try be.tensorDownload(y_d, std.mem.sliceAsBytes(y));
        const row_bytes = dt.storageBytes(cols);
        for (0..rows) |r| {
            quants.dequantSlice(dt, w[r * row_bytes ..][0..row_bytes], 0, cols, row_f32);
            var acc: f64 = 0;
            for (row_f32, x) |wv, xv| acc += @as(f64, wv) * xv;
            try std.testing.expectApproxEqAbs(@as(f32, @floatCast(acc)), y[r], 2e-2);
        }
    }
}

// Gated on a CUDA device: the dp4a GEMV path (opGemvQuantizeX +
// opGemvQuantQ8) against a CPU reference that emulates the same q8
// activation quantization (d = amax/127 per 32-elem block); the GPU then
// differs only by accumulation order and rni tie-rounding.
test "dp4a gemv quant kernels match CPU reference" {
    const quants = @import("tp_core").quants;
    const gpa = std.testing.allocator;
    const be = try test_device.cudaBackend(gpa);
    defer be.deinit();

    const rows = 16;
    const cols = 512;
    var prng = std.Random.DefaultPrng.init(1337);
    const rand = prng.random();

    const x = try gpa.alloc(f32, cols);
    defer gpa.free(x);
    for (x) |*xi| xi.* = rand.float(f32) * 2.0 - 1.0;
    const x_d = try be.tensorCreate(cols * 4);
    const y_d = try be.tensorCreate(rows * 4);
    defer {
        var xd = x_d;
        var yd = y_d;
        be.tensorDestroy(&xd);
        be.tensorDestroy(&yd);
    }
    try be.tensorUpload(x_d, std.mem.sliceAsBytes(x));
    try be.opGemvQuantizeX(x_d, cols);

    // CPU emulation of quantize_q8_1: x̂ = d * rni(x * 127/amax) per block.
    const xq = try gpa.alloc(f32, cols);
    defer gpa.free(xq);
    var blk: usize = 0;
    while (blk < cols / 32) : (blk += 1) {
        var amax: f32 = 0;
        for (x[blk * 32 ..][0..32]) |xi| amax = @max(amax, @abs(xi));
        const d: f32 = amax / 127.0;
        const inv: f32 = if (amax == 0) 0 else 127.0 / amax;
        for (0..32) |i| xq[blk * 32 + i] = d * @round(x[blk * 32 + i] * inv);
    }

    const row_f32 = try gpa.alloc(f32, cols);
    defer gpa.free(row_f32);
    const y = try gpa.alloc(f32, rows);
    defer gpa.free(y);

    const dts = [_]dtypes.DType{ .q5_k, .q6_k };
    var ws: [dts.len][]u8 = undefined;
    inline for (dts, 0..) |dt, i| ws[i] = try testQuantWeightBytes(gpa, dt, rows, cols, 300 + i);
    defer for (ws) |w| gpa.free(w);

    inline for (dts, 0..) |dt, i| {
        const w = ws[i];
        try be.opGemvQuantQ8(dt, y_d, w, 1.0, rows, cols);
        try be.tensorDownload(y_d, std.mem.sliceAsBytes(y));
        const row_bytes = dt.storageBytes(cols);
        for (0..rows) |r| {
            quants.dequantSlice(dt, w[r * row_bytes ..][0..row_bytes], 0, cols, row_f32);
            var acc: f64 = 0;
            for (row_f32, xq) |wv, xv| acc += @as(f64, wv) * xv;
            try std.testing.expectApproxEqAbs(@as(f32, @floatCast(acc)), y[r], 2e-2);
        }
    }

    // Grouped variant (small-batch prefill): 3 activation rows quantized as
    // one vector, each output row must match the same CPU reference.
    const n = 3;
    const xn = try gpa.alloc(f32, n * cols);
    defer gpa.free(xn);
    for (xn) |*xi| xi.* = rand.float(f32) * 2.0 - 1.0;
    const xn_d = try be.tensorCreate(n * cols * 4);
    const yn_d = try be.tensorCreate(n * rows * 4);
    defer {
        var xd = xn_d;
        var yd = yn_d;
        be.tensorDestroy(&xd);
        be.tensorDestroy(&yd);
    }
    try be.tensorUpload(xn_d, std.mem.sliceAsBytes(xn));
    try be.opGemvQuantizeX(xn_d, n * cols);

    const xnq = try gpa.alloc(f32, n * cols);
    defer gpa.free(xnq);
    blk = 0;
    while (blk < n * cols / 32) : (blk += 1) {
        var amax: f32 = 0;
        for (xn[blk * 32 ..][0..32]) |xi| amax = @max(amax, @abs(xi));
        const d: f32 = amax / 127.0;
        const inv: f32 = if (amax == 0) 0 else 127.0 / amax;
        for (0..32) |j| xnq[blk * 32 + j] = d * @round(xn[blk * 32 + j] * inv);
    }

    const yn = try gpa.alloc(f32, n * rows);
    defer gpa.free(yn);
    inline for (dts, 0..) |dt, i| {
        const w = ws[i];
        try be.opGemvQuantQ8N(dt, yn_d, w, 1.0, rows, cols, n, 0, n);
        try be.tensorDownload(yn_d, std.mem.sliceAsBytes(yn));
        const row_bytes = dt.storageBytes(cols);
        for (0..n) |t| {
            for (0..rows) |r| {
                quants.dequantSlice(dt, w[r * row_bytes ..][0..row_bytes], 0, cols, row_f32);
                var acc: f64 = 0;
                for (row_f32, xnq[t * cols ..][0..cols]) |wv, xv| acc += @as(f64, wv) * xv;
                try std.testing.expectApproxEqAbs(@as(f32, @floatCast(acc)), yn[t * rows + r], 2e-2);
            }
        }
    }
}

// Gated on a CUDA device: the q4_k, q8_0, iq4_xs and q4_0 grouped dp4a GEMVs
// (opGemvQuantQ8N) vs a CPU dequant-dot reference. None has an m=1 dp4a kernel, so
// all are covered only via the grouped path (here ng=5, one partial group); the
// CPU side emulates the same q8_1 activation quantization, so it differs only by
// rounding order. q8_0 and iq4_xs exercise the signed-weight dp4a.s32.s32 path,
// iq4_xs the prmt codebook lookup.
test "q4_k/q8_0/iq4_xs/q4_0 grouped dp4a gemv matches CPU reference" {
    const quants = @import("tp_core").quants;
    const gpa = std.testing.allocator;
    const be = try test_device.cudaBackend(gpa);
    defer be.deinit();

    const rows = 24; // % 8
    const cols = 512; // % 256
    const n = 5; // ng=5 partial group
    var prng = std.Random.DefaultPrng.init(4242);
    const rand = prng.random();

    const xn = try gpa.alloc(f32, n * cols);
    defer gpa.free(xn);
    for (xn) |*v| v.* = rand.float(f32) * 2.0 - 1.0;
    const xn_d = try be.tensorCreate(n * cols * 4);
    const yn_d = try be.tensorCreate(n * rows * 4);
    defer {
        var xd = xn_d;
        var yd = yn_d;
        be.tensorDestroy(&xd);
        be.tensorDestroy(&yd);
    }
    try be.tensorUpload(xn_d, std.mem.sliceAsBytes(xn));
    try be.opGemvQuantizeX(xn_d, n * cols);

    // CPU emulation of quantize_q8_1: x̂ = d * rni(x * 127/amax) per 32-block.
    const xq = try gpa.alloc(f32, n * cols);
    defer gpa.free(xq);
    var blk: usize = 0;
    while (blk < n * cols / 32) : (blk += 1) {
        var amax: f32 = 0;
        for (xn[blk * 32 ..][0..32]) |xi| amax = @max(amax, @abs(xi));
        const d: f32 = amax / 127.0;
        const inv: f32 = if (amax == 0) 0 else 127.0 / amax;
        for (0..32) |j| xq[blk * 32 + j] = d * @round(xn[blk * 32 + j] * inv);
    }

    const yn = try gpa.alloc(f32, n * rows);
    defer gpa.free(yn);
    const row_f32 = try gpa.alloc(f32, cols);
    defer gpa.free(row_f32);

    // ⚠️ Every weight stays alive to the end of the test. The device weight cache
    // keys on the HOST POINTER, so freeing one and allocating the next can land at
    // the same address and serve the previous dtype's upload — which is a wrong
    // answer that depends on allocator luck, so it passes alone and fails in the
    // full binary.
    const dts = [_]dtypes.DType{ .q4_k, .q8_0, .iq4_xs, .q4_0 };
    var ws: [dts.len][]u8 = undefined;
    inline for (dts, .{ 314, 271, 555, 777 }, 0..) |dt, seed, i| ws[i] = try testQuantWeightBytes(gpa, dt, rows, cols, seed);
    defer for (ws) |w| gpa.free(w);

    inline for (dts, 0..) |dt, i| {
        const w = ws[i];
        try be.opGemvQuantQ8N(dt, yn_d, w, 1.0, rows, cols, n, 0, n);
        try be.tensorDownload(yn_d, std.mem.sliceAsBytes(yn));
        const row_bytes = dt.storageBytes(cols);
        for (0..n) |t| {
            for (0..rows) |r| {
                quants.dequantSlice(dt, w[r * row_bytes ..][0..row_bytes], 0, cols, row_f32);
                var acc: f64 = 0;
                for (row_f32, xq[t * cols ..][0..cols]) |wv, xv| acc += @as(f64, wv) * xv;
                errdefer std.debug.print("{t} token {d} row {d}\n", .{ dt, t, r });
                try std.testing.expectApproxEqAbs(@as(f32, @floatCast(acc)), yn[t * rows + r], 2e-2);
            }
        }
    }
}

// Gated on a CUDA device: the bf16-weight f16 tensor-core GEMM (ViT blocks)
// against a CPU f32 reference over the identical bf16-truncated weight.
test "bf16 matmul op matches CPU reference" {
    const gpa = std.testing.allocator;
    const be = try test_device.cudaBackend(gpa);
    defer be.deinit();
    var prng = std.Random.DefaultPrng.init(99);
    const rand = prng.random();

    const m = 3;
    const co = 40; // deliberately not 128-aligned
    const k = 48; // deliberately not 32-aligned
    const w16 = try gpa.alloc(u16, co * k);
    defer gpa.free(w16);
    for (w16) |*v| {
        const f: f32 = rand.floatNorm(f32) * 0.5;
        v.* = @intCast(@as(u32, @bitCast(f)) >> 16); // truncate to bf16
    }
    const bias = try gpa.alloc(f32, co);
    defer gpa.free(bias);
    for (bias) |*v| v.* = rand.floatNorm(f32);
    const x = try gpa.alloc(f32, m * k);
    defer gpa.free(x);
    for (x) |*v| v.* = rand.floatNorm(f32);

    const x_d = try be.tensorCreate(m * k * 4);
    const y_d = try be.tensorCreate(m * co * 4);
    defer {
        var xd = x_d;
        var yd = y_d;
        be.tensorDestroy(&xd);
        be.tensorDestroy(&yd);
    }
    try be.tensorUpload(x_d, std.mem.sliceAsBytes(x));
    try be.opMatmulBf16(y_d, x_d, m, std.mem.sliceAsBytes(w16), co, k, bias);
    const got = try gpa.alloc(f32, m * co);
    defer gpa.free(got);
    try be.tensorDownload(y_d, std.mem.sliceAsBytes(got));

    for (0..m) |t| {
        for (0..co) |r| {
            var acc: f64 = bias[r];
            for (0..k) |c| {
                const wv: f32 = @bitCast(@as(u32, w16[r * k + c]) << 16);
                acc += @as(f64, wv) * x[t * k + c];
            }
            try std.testing.expectApproxEqAbs(@as(f32, @floatCast(acc)), got[t * co + r], 2e-2);
        }
    }
}

// Gated on a CUDA device: the dequant-to-f16 + tensor-core GEMM prefill path
// against the CPU reference (f16 weight rounding bounds the tolerance).
test "opMatmulQuant matches CPU reference" {
    const quants = @import("tp_core").quants;
    const gpa = std.testing.allocator;
    const be = try test_device.cudaBackend(gpa);
    defer be.deinit();

    const m = 3;
    const mpad = 128;
    const rows = 128;
    const cols = 512;
    var prng = std.Random.DefaultPrng.init(777);
    const rand = prng.random();

    const x = try gpa.alloc(f32, m * cols);
    defer gpa.free(x);
    for (x) |*xi| xi.* = rand.float(f32) * 2.0 - 1.0;
    const x_d = try be.tensorCreate(m * cols * 4);
    const y_d = try be.tensorCreate(mpad * rows * 4);
    defer {
        var xd = x_d;
        var yd = y_d;
        be.tensorDestroy(&xd);
        be.tensorDestroy(&yd);
    }
    try be.tensorUpload(x_d, std.mem.sliceAsBytes(x));

    const y = try gpa.alloc(f32, mpad * rows);
    defer gpa.free(y);
    const row_f32 = try gpa.alloc(f32, cols);
    defer gpa.free(row_f32);

    // Every weight buffer stays alive for the whole test: the device weight
    // cache is keyed by host pointer, so free-then-realloc at the same address
    // would alias a stale upload.
    const dts = [_]dtypes.DType{ .q4_k, .iq4_xs, .q4_1, .q5_0, .q5_1 };
    var ws: [dts.len][]u8 = undefined;
    inline for (dts, 0..) |dt, i| ws[i] = try testQuantWeightBytes(gpa, dt, rows, cols, 55 + i);
    defer for (ws) |w| gpa.free(w);

    inline for (dts, 0..) |dt, i| {
        errdefer std.debug.print("dtype {t}\n", .{dt});
        const w = ws[i];
        try be.opMatmulQuant(dt, y_d, x_d, m, w, rows, cols);
        try be.tensorDownload(y_d, std.mem.sliceAsBytes(y));

        const row_bytes = dt.storageBytes(cols);
        for (0..m) |t| {
            for (0..rows) |r| {
                quants.dequantSlice(dt, w[r * row_bytes ..][0..row_bytes], 0, cols, row_f32);
                var acc: f64 = 0;
                for (row_f32, 0..) |wv, c| {
                    // The GEMM rounds both operands to f16; emulate it so the
                    // reference differs only by accumulation order.
                    const wf: f32 = @floatCast(@as(f16, @floatCast(wv)));
                    const xf: f32 = @floatCast(@as(f16, @floatCast(x[t * cols + c])));
                    acc += @as(f64, wf) * xf;
                }
                const e: f32 = @floatCast(acc);
                try std.testing.expectApproxEqAbs(e, y[t * rows + r], 0.02 + 1e-3 * @abs(e));
            }
        }
    }
}

// Gated on a CUDA device: the q8_0 pipe MMQ against an exact host reference.
//
// The activation is built so its q8_1 quantization is EXACT: every 32-block holds integers
// with an abs-max of exactly 127, so `d = amax/127 = 1` and `q = x`. That removes the
// activation quantizer from the comparison, which is the point, because the thing under
// test is whether the kernel folds the right weight scale into the right accumulator. A
// per-block scale wired to the wrong substep, row or column still produces plausible
// magnitudes, so this checks VALUES against an f64 dot product rather than a norm.
//
// Each block gets its own `d`, spread over a wide range: one scale per row would pass even
// if the kernel read block 0's scale for the whole slab.
test "the q8_0 pipe MMQ matches an exact f64 reference" {
    const gpa = std.testing.allocator;
    const be = try test_device.cudaBackend(gpa);
    defer be.deinit();

    const rows = 128; // % mmq_pipe_tile
    const cols = 256; // % 256, so 8 blocks per row and 4 slabs
    const m = 8;
    const nblk = cols / 32;
    const npad = std.mem.alignForward(usize, m, 128);

    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const alloc = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x8B0);
    const rnd = prng.random();

    // Weight: f16 d + 32 s8 per block, a different d per block.
    const wbytes = try alloc.alloc(u8, rows * nblk * 34);
    const dw = try alloc.alloc(f32, rows * nblk);
    const qw = try alloc.alloc(i8, rows * cols);
    for (0..rows * nblk) |blk| {
        dw[blk] = @as(f32, @floatFromInt(@as(i32, @intCast(blk % 13)) + 1)) * 0.00125;
        const h: f16 = @floatCast(dw[blk]);
        dw[blk] = @floatCast(h); // the value the kernel will actually see
        std.mem.writeInt(u16, wbytes[blk * 34 ..][0..2], @bitCast(h), .little);
        for (0..32) |e| {
            const q: i8 = @intCast(rnd.intRangeAtMost(i32, -127, 127));
            qw[(blk / nblk) * cols + (blk % nblk) * 32 + e] = q;
            wbytes[blk * 34 + 2 + e] = @bitCast(q);
        }
    }

    // Activation: integers, abs-max exactly 127 in every 32-block.
    const x = try alloc.alloc(f32, npad * cols);
    @memset(x, 0);
    for (0..m) |i| {
        for (0..nblk) |kb| {
            for (0..32) |e| {
                const v: i32 = if (e == 0) 127 else rnd.intRangeAtMost(i32, -126, 126);
                x[i * cols + kb * 32 + e] = @floatFromInt(v);
            }
        }
    }

    const x_d = try be.tensorCreate(x.len * 4);
    try be.tensorUpload(x_d, std.mem.sliceAsBytes(x));
    const y_d = try be.tensorCreate(npad * rows * 4);
    try be.opMatmulQuantMmqPipe(.q8_0, y_d, x_d, m, wbytes, rows, cols);
    const y = try alloc.alloc(f32, npad * rows);
    try be.tensorDownload(y_d, std.mem.sliceAsBytes(y));

    for (0..m) |i| {
        for (0..rows) |j| {
            var want: f64 = 0;
            for (0..nblk) |kb| {
                var dot: i64 = 0;
                for (0..32) |e| {
                    const c = kb * 32 + e;
                    dot += @as(i64, qw[j * cols + c]) * @as(i64, @intFromFloat(x[i * cols + c]));
                }
                want += @as(f64, dw[j * nblk + kb]) * @as(f64, @floatFromInt(dot));
            }
            const got = y[i * rows + j];
            // f32 accumulation order differs from the f64 sum; the tolerance is relative
            // to the summed magnitude, not to `want`, which can cancel to near zero.
            const tol: f32 = 1e-4 * @abs(@as(f32, @floatCast(want))) + 0.05;
            std.testing.expect(@abs(got - @as(f32, @floatCast(want))) <= tol) catch |e| {
                std.debug.print("q8_0 mmq mismatch at token {d} row {d}: got {d}, want {d}\n", .{ i, j, got, want });
                return e;
            };
        }
    }
}

// Gated on a CUDA device: the q5_k pipe MMQ against `quants.dequantSlice` (ggml, itself
// golden-tested) as the weight reference. What it pins is the part q5_k does NOT share
// with q4_k: the 176-byte block stride, qs at +48, and the 32-byte `qh` plane whose bit
// 2*grp+ks supplies element (grp,ks)'s fifth bit. Every one of those is a silent wrong
// answer, not a crash: read the plane at the wrong offset and the values are still
// 0..31, still in range, still plausible.
//
// The activation is integers with abs-max exactly 127 per 32-block, so the kernel's
// internal q8_1 quantize is exact and the only difference from the f64 sum is the
// summation order.
test "the q5_k pipe MMQ matches a ggml-dequantized weight" {
    const quants = @import("tp_core").quants;
    const gpa = std.testing.allocator;
    const be = try test_device.cudaBackend(gpa);
    defer be.deinit();

    const rows = 128; // % mmq_pipe_tile
    const cols = 512; // % 256, two super-blocks per row so the block stride is exercised
    const m = 8;
    const nsb = cols / 256;
    const npad = std.mem.alignForward(usize, m, 128);

    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const alloc = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x5CAFE);
    const rnd = prng.random();

    // Random q5_k super-blocks: d, dmin, 12 packed 6-bit scale/min pairs, 32 qh, 128 qs.
    const wbytes = try alloc.alloc(u8, rows * nsb * 176);
    for (0..rows * nsb) |sb| {
        const blk = wbytes[sb * 176 ..][0..176];
        const d: f16 = @floatCast(0.002 + 0.0005 * @as(f32, @floatFromInt(sb % 7)));
        const dmin: f16 = @floatCast(0.001 + 0.0003 * @as(f32, @floatFromInt(sb % 5)));
        std.mem.writeInt(u16, blk[0..2], @bitCast(d), .little);
        std.mem.writeInt(u16, blk[2..4], @bitCast(dmin), .little);
        for (blk[4..]) |*byte| byte.* = rnd.int(u8);
    }

    const wdeq = try alloc.alloc(f32, rows * cols);
    for (0..rows) |r|
        quants.dequantSlice(.q5_k, wbytes[r * nsb * 176 ..][0 .. nsb * 176], 0, cols, wdeq[r * cols ..][0..cols]);

    const x = try alloc.alloc(f32, npad * cols);
    @memset(x, 0);
    for (0..m) |i| for (0..cols / 32) |kb| for (0..32) |e| {
        const v: i32 = if (e == 0) 127 else rnd.intRangeAtMost(i32, -126, 126);
        x[i * cols + kb * 32 + e] = @floatFromInt(v);
    };

    const x_d = try be.tensorCreate(x.len * 4);
    try be.tensorUpload(x_d, std.mem.sliceAsBytes(x));
    const y_d = try be.tensorCreate(npad * rows * 4);
    try be.opMatmulQuantMmqPipe(.q5_k, y_d, x_d, m, wbytes, rows, cols);
    const y = try alloc.alloc(f32, npad * rows);
    try be.tensorDownload(y_d, std.mem.sliceAsBytes(y));

    // The route MMQ replaces, on the same inputs. Enabling MMQ for q5_k changes a
    // model's tokens, so which of the two is nearer the truth is a fact worth
    // holding: MMQ dots exact s8 in s32, the fallback rounds every weight to f16.
    const yf_d = try be.tensorCreate(npad * rows * 4);
    try be.opMatmulQuant(.q5_k, yf_d, x_d, m, wbytes, rows, cols);
    const yf = try alloc.alloc(f32, npad * rows);
    try be.tensorDownload(yf_d, std.mem.sliceAsBytes(yf));
    var mmq_err: f64 = 0;
    var f16_err: f64 = 0;

    for (0..m) |i| {
        for (0..rows) |j| {
            var want: f64 = 0;
            var mag: f64 = 0;
            for (0..cols) |c| {
                const term = @as(f64, wdeq[j * cols + c]) * @as(f64, x[i * cols + c]);
                want += term;
                mag += @abs(term);
            }
            const got = y[i * rows + j];
            mmq_err = @max(mmq_err, @abs(@as(f64, got) - want) / mag);
            f16_err = @max(f16_err, @abs(@as(f64, yf[i * rows + j]) - want) / mag);
            // Relative to the summed magnitude: `want` itself cancels to near zero.
            const tol: f32 = @floatCast(1e-5 * mag + 0.01);
            std.testing.expect(@abs(got - @as(f32, @floatCast(want))) <= tol) catch |e| {
                std.debug.print("q5_k mmq mismatch at token {d} row {d}: got {d}, want {d} (tol {d})\n", .{ i, j, got, want, tol });
                return e;
            };
        }
    }
    errdefer std.debug.print("q5_k rel err: mmq {d}, dequant+f16 {d}\n", .{ mmq_err, f16_err });
    try std.testing.expect(mmq_err < f16_err);
}

// The same, for iq4_xs. What it pins here is the codebook: a nibble is an INDEX into
// `kvalues_iq4nl`, mapped four at a time by a `prmt` pair whose selector must have bit 3
// cleared (prmt reads that bit as "replicate sign", not "byte 8"). Also the 6-bit scale
// split across scales_l/scales_h and biased -32, and the fact that low nibbles are
// elements 0..15 of a SUB-BLOCK where q4_k's are a whole sub-block of their own.
test "the iq4_xs pipe MMQ matches a ggml-dequantized weight" {
    const quants = @import("tp_core").quants;
    const gpa = std.testing.allocator;
    const be = try test_device.cudaBackend(gpa);
    defer be.deinit();

    const rows = 128; // % mmq_pipe_tile
    const cols = 512; // % 256, two super-blocks per row so the block stride is exercised
    const m = 8;
    const nsb = cols / 256;
    const npad = std.mem.alignForward(usize, m, 128);

    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const alloc = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x14F5);
    const rnd = prng.random();

    // Random iq4_xs super-blocks: d, then scales_h/scales_l/qs all random bytes.
    const wbytes = try alloc.alloc(u8, rows * nsb * 136);
    for (0..rows * nsb) |sb| {
        const blk = wbytes[sb * 136 ..][0..136];
        const d: f16 = @floatCast(0.002 + 0.0005 * @as(f32, @floatFromInt(sb % 7)));
        std.mem.writeInt(u16, blk[0..2], @bitCast(d), .little);
        for (blk[2..]) |*byte| byte.* = rnd.int(u8);
    }

    const wdeq = try alloc.alloc(f32, rows * cols);
    for (0..rows) |r|
        quants.dequantSlice(.iq4_xs, wbytes[r * nsb * 136 ..][0 .. nsb * 136], 0, cols, wdeq[r * cols ..][0..cols]);

    const x = try alloc.alloc(f32, npad * cols);
    @memset(x, 0);
    for (0..m) |i| for (0..cols / 32) |kb| for (0..32) |e| {
        const v: i32 = if (e == 0) 127 else rnd.intRangeAtMost(i32, -126, 126);
        x[i * cols + kb * 32 + e] = @floatFromInt(v);
    };

    const x_d = try be.tensorCreate(x.len * 4);
    try be.tensorUpload(x_d, std.mem.sliceAsBytes(x));
    const y_d = try be.tensorCreate(npad * rows * 4);
    try be.opMatmulQuantMmqPipe(.iq4_xs, y_d, x_d, m, wbytes, rows, cols);
    const y = try alloc.alloc(f32, npad * rows);
    try be.tensorDownload(y_d, std.mem.sliceAsBytes(y));

    // The route MMQ replaces, on the same inputs. Enabling MMQ for q5_k changes a
    // model's tokens, so which of the two is nearer the truth is a fact worth
    // holding: MMQ dots exact s8 in s32, the fallback rounds every weight to f16.
    const yf_d = try be.tensorCreate(npad * rows * 4);
    try be.opMatmulQuant(.iq4_xs, yf_d, x_d, m, wbytes, rows, cols);
    const yf = try alloc.alloc(f32, npad * rows);
    try be.tensorDownload(yf_d, std.mem.sliceAsBytes(yf));
    var mmq_err: f64 = 0;
    var f16_err: f64 = 0;

    for (0..m) |i| {
        for (0..rows) |j| {
            var want: f64 = 0;
            var mag: f64 = 0;
            for (0..cols) |c| {
                const term = @as(f64, wdeq[j * cols + c]) * @as(f64, x[i * cols + c]);
                want += term;
                mag += @abs(term);
            }
            const got = y[i * rows + j];
            mmq_err = @max(mmq_err, @abs(@as(f64, got) - want) / mag);
            f16_err = @max(f16_err, @abs(@as(f64, yf[i * rows + j]) - want) / mag);
            // Relative to the summed magnitude: `want` itself cancels to near zero.
            const tol: f32 = @floatCast(1e-5 * mag + 0.01);
            std.testing.expect(@abs(got - @as(f32, @floatCast(want))) <= tol) catch |e| {
                std.debug.print("iq4_xs mmq mismatch at token {d} row {d}: got {d}, want {d} (tol {d})\n", .{ i, j, got, want, tol });
                return e;
            };
        }
    }
    errdefer std.debug.print("iq4_xs rel err: mmq {d}, dequant+f16 {d}\n", .{ mmq_err, f16_err });
    try std.testing.expect(mmq_err < f16_err);
}

// Gated on a CUDA device: two skinny weights STACKED into one row-padded weight and
// run through the pipe MMQ give, per token, exactly what running each through the
// grouped GEMV gives. This is what qwen35's `ab_cat` does to turn n/8 launches of a
// six-block grid into one GEMM, and every part of it is a silent wrong answer: rows
// landing at the wrong offset, the zero pad rows contributing, or the reader taking
// the padded row pitch for the head count.
test "stacked skinny weights through the pipe MMQ match per-weight grouped GEMVs" {
    const gpa = std.testing.allocator;
    const be = try test_device.cudaBackend(gpa);
    defer be.deinit();

    const heads = 48; // qwen35's lin_v_heads: below one GEMM tile, hence the stacking
    const tile = Backend.mmq_pipe_tile;
    const cols = 5120;
    const m = 96; // not a multiple of the tile, so the pad rows are live
    const nsb = cols / 256;
    const npad = std.mem.alignForward(usize, m, tile);

    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const alloc = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0xAB0);
    const rnd = prng.random();

    // Two independent q4_k weights, and the stacked form the model builds.
    const wa = try alloc.alloc(u8, heads * nsb * 144);
    const wb = try alloc.alloc(u8, heads * nsb * 144);
    for ([_][]u8{ wa, wb }) |w| for (0..w.len / 144) |sb| {
        const blk = w[sb * 144 ..][0..144];
        const d: f16 = @floatCast(0.003 + 0.0007 * @as(f32, @floatFromInt(sb % 6)));
        const dmin: f16 = @floatCast(0.001 + 0.0002 * @as(f32, @floatFromInt(sb % 4)));
        std.mem.writeInt(u16, blk[0..2], @bitCast(d), .little);
        std.mem.writeInt(u16, blk[2..4], @bitCast(dmin), .little);
        for (blk[4..]) |*byte| byte.* = rnd.int(u8);
    };
    const cat = try alloc.alloc(u8, tile * nsb * 144);
    @memset(cat, 0); // pad rows are all-zero blocks, which dequantize to 0
    @memcpy(cat[0..wa.len], wa);
    @memcpy(cat[wa.len..][0..wb.len], wb);

    const x = try alloc.alloc(f32, npad * cols);
    @memset(x, 0);
    for (0..m * cols) |i| x[i] = @floatFromInt(rnd.intRangeAtMost(i32, -100, 100));
    const x_d = try be.tensorCreate(x.len * 4);
    try be.tensorUpload(x_d, std.mem.sliceAsBytes(x));

    // Stacked: ONE GEMM, output [token][tile] with a at column 0 and b at `heads`.
    const ys_d = try be.tensorCreate(npad * tile * 4);
    try be.opMatmulQuantMmqPipe(.q4_k, ys_d, x_d, m, cat, tile, cols);
    const ys = try alloc.alloc(f32, npad * tile);
    try be.tensorDownload(ys_d, std.mem.sliceAsBytes(ys));

    // Per weight: the grouped GEMV, 8 tokens per launch, output [token][heads].
    const yg_d = try be.tensorCreate(m * heads * 4);
    const yg = try alloc.alloc(f32, m * heads);
    try be.opGemvQuantizeX(x_d, m * cols);
    for ([_][]const u8{ wa, wb }, 0..) |w, wi| {
        var off: usize = 0;
        while (off < m) : (off += 8) {
            const ng: usize = @min(8, m - off);
            try be.opGemvQuantQ8N(.q4_k, yg_d.slice(off * heads * 4, ng * heads * 4), w, 1.0, heads, cols, ng, off, m);
        }
        try be.tensorDownload(yg_d, std.mem.sliceAsBytes(yg));
        for (0..m) |t| for (0..heads) |h| {
            const want = yg[t * heads + h];
            const got = ys[t * tile + wi * heads + h];
            // Different summation orders over 5120 terms; scale the tolerance to
            // the magnitude, which for random weights is far from the sum.
            const tol = 2e-3 * @abs(want) + 0.5;
            std.testing.expect(@abs(got - want) <= tol) catch |e| {
                std.debug.print("stacked mismatch w{d} token {d} head {d}: got {d}, want {d}\n", .{ wi, t, h, got, want });
                return e;
            };
        };
    }
    // The pad rows must contribute nothing of their own.
    for (0..m) |t| for (2 * heads..tile) |r| try std.testing.expectEqual(@as(f32, 0), ys[t * tile + r]);
}

fn testBqScales(be: *Backend, alloc: std.mem.Allocator, w: []const u8, rows: usize, cols: usize) ![]f32 {
    const db = try be.bqScaleBuf(try be.cachedWeight(w), w, rows, cols, Backend.blockQFormat(.q8_0).?, true, 8);
    try std.testing.expect(db.size >= rows * 4);
    const out = try alloc.alloc(f32, rows);
    try be.tensorDownload(db, std.mem.sliceAsBytes(out));
    return out;
}

// Gated on a CUDA device. Each case leaves the cache holding something keyed on the
// weight's address and then hands that address different bytes, or more of them, as a
// recycled address would.
test "every device copy derived from a weight goes with it" {
    const Held = @import("../held.zig").Held;
    const gpa = std.testing.allocator;
    const be = try test_device.cudaBackend(gpa);
    defer be.deinit();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const alloc = arena.allocator();
    const rows = 256;
    const cols = 2048;
    const row_bytes = dtypes.DType.q8_0.storageBytes(cols);
    try be.ensureDeviceBuffer(&be.bq_i8, Backend.blockQScratchBytes(rows, cols));
    const w = try testQuantWeightBytes(alloc, .q8_0, rows, cols, 0x51);
    const other = try testQuantWeightBytes(alloc, .q8_0, rows, cols, 0x52);

    // A row view's scales are not served to the whole weight at its address.
    _ = try testBqScales(be, alloc, w[0 .. rows / 2 * row_bytes], rows / 2, cols);
    const whole = try testBqScales(be, alloc, w, rows, cols);
    be.evictWeights();
    try std.testing.expectEqualSlices(f32, try testBqScales(be, alloc, w, rows, cols), whole);

    // A scope's end drops its weights' scales with them.
    be.evictWeights();
    be.weightScopeBegin();
    _ = try testBqScales(be, alloc, w, rows, cols);
    be.weightScopeEnd();
    const kept = try alloc.dupe(u8, w);
    @memcpy(w, other);
    const after_scope = try testBqScales(be, alloc, w, rows, cols);
    be.evictWeights();
    try std.testing.expectEqualSlices(f32, try testBqScales(be, alloc, w, rows, cols), after_scope);
    @memcpy(w, kept);

    // Evicting a weight frees its scales and its converted copies, and evicting a group
    // its members' views.
    be.evictWeights();
    const dense = try alloc.alloc(f32, 64 * 128);
    for (dense, 0..) |*v, i| v.* = @floatFromInt(i % 7);
    try be.ensureDeviceBuffer(&be.conv_stage, dense.len * 4);
    const before = Held.ofCuda(be);
    _ = try testBqScales(be, alloc, w, rows, cols);
    _ = try be.weight16(std.mem.sliceAsBytes(dense), .f32, false, 64, 128, 1, 1, .f16);
    be.warmWeightGroup(w[0 .. 4 * row_bytes], rows / 4);
    try std.testing.expect(be.weight_aliases.map.count() != 0);
    be.evictWeightBytes(w);
    be.evictWeightBytes(std.mem.sliceAsBytes(dense));
    errdefer std.debug.print("held {d} B; {d} weights, {d} scales, {d} group views left\n", .{
        before.heldBytes(Held.ofCuda(be)), be.weights.map.count(), be.bq_scales.map.count(), be.weight_aliases.map.count(),
    });
    try std.testing.expectEqual(0, before.heldBytes(Held.ofCuda(be)));
    try std.testing.expectEqual(0, be.weight_aliases.map.count());
}

// Gated on a CUDA device: a cache insert that cannot grow its map fails before anything
// is copied or launched into the buffer it then frees, since that free does not sync.
test "a cache fill whose map cannot grow queues nothing into the buffer it frees" {
    const gpa = std.testing.allocator;
    const be = try test_device.cudaBackend(gpa);
    defer be.deinit();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const alloc = arena.allocator();
    const rows = 256;
    const cols = 2048;
    try be.ensureDeviceBuffer(&be.bq_i8, Backend.blockQScratchBytes(rows, cols));
    const w = try testQuantWeightBytes(alloc, .q8_0, rows, cols, 0x61);
    const w2 = try testQuantWeightBytes(alloc, .q8_0, rows, cols, 0x62);
    const bias = try alloc.alloc(f32, 96);
    const bias2 = try alloc.alloc(f32, 96);
    const dense = try alloc.alloc(f16, 64 * 128);
    for (bias, bias2, 0..) |*a, *b, i| {
        a.* = @floatFromInt(i);
        b.* = -@as(f32, @floatFromInt(i));
    }
    for (dense, 0..) |*v, i| v.* = @floatFromInt(i % 5);
    const dense_bytes = std.mem.sliceAsBytes(dense);

    // Compile every kernel the fills launch, so the only allocation left in each is
    // the map's own growth.
    _ = try testBqScales(be, alloc, w2, rows, cols);
    _ = try be.cachedBias16(bias2, .f16);
    _ = try be.weight32(dense_bytes, .f16, 64, 128);

    const Site = enum { weight, derived, bias16, bq_scales };
    for (std.enums.values(Site)) |site| {
        be.evictWeights();
        be.weights.map.clearAndFree(be.gpa);
        be.bias16.map.clearAndFree(be.gpa);
        be.bq_scales.map.clearAndFree(be.gpa);
        // The inputs a fill reads come from the weight cache; only its own map is left empty.
        const w_db = if (site == .bq_scales) try be.cachedWeight(w) else DeviceBuffer{};
        if (site == .bias16) _ = try be.cachedWeight(std.mem.sliceAsBytes(bias));
        const map_count = be.weights.map.count();
        const seq0 = be.ctx.launch_seq;
        const htod0 = be.ctx.htod_bytes;
        const used0 = be.ctx.device_used;
        var failing = std.testing.FailingAllocator.init(gpa, .{ .fail_index = 0 });
        be.gpa = failing.allocator();
        const r = switch (site) {
            .weight => be.cachedWeight(w),
            .derived => be.weight32(dense_bytes, .f16, 64, 128),
            .bias16 => be.cachedBias16(bias, .f16),
            .bq_scales => be.bqScaleBuf(w_db, w, rows, cols, Backend.blockQFormat(.q8_0).?, true, 8),
        };
        be.gpa = gpa;
        errdefer std.debug.print("{t}: launches {d}->{d} htod {d}->{d} device_used {d}->{d}\n", .{
            site, seq0, be.ctx.launch_seq, htod0, be.ctx.htod_bytes, used0, be.ctx.device_used,
        });
        try std.testing.expectError(error.OutOfMemory, r);
        try std.testing.expect(failing.has_induced_failure);
        try std.testing.expectEqual(seq0, be.ctx.launch_seq);
        // The derived fill stages its source in scratch first; only the weight's own
        // upload goes into the buffer that is freed.
        if (site == .weight) try std.testing.expectEqual(htod0, be.ctx.htod_bytes);
        try std.testing.expectEqual(used0, be.ctx.device_used);
        try std.testing.expectEqual(map_count, be.weights.map.count());
        try std.testing.expectEqual(0, be.bias16.map.count());
        try std.testing.expectEqual(0, be.bq_scales.map.count());
    }

    // With the allocator back, each fill caches.
    be.evictWeights();
    _ = try be.cachedWeight(w);
    _ = try be.weight32(dense_bytes, .f16, 64, 128);
    _ = try be.cachedBias16(bias, .f16);
    _ = try testBqScales(be, alloc, w, rows, cols);
    try std.testing.expectEqual(1, be.bias16.map.count());
    try std.testing.expectEqual(1, be.bq_scales.map.count());
    be.evictWeights();
}

// Gated on a CUDA device: the block-quant convrot decode (`opI8GemmBlockQ`) against the
// same GEMM fed a CPU-decoded weight. Synthetic weights, so no checkpoint is needed.
//
// Compares the two GEMMs rather than the decoded int8, which the decode leaves in an
// internal scratch. An EQUALITY holds because both sides run one vendor kernel over one
// prepped activation, and every step of the decode is exactly reproducible on the host:
// the radix-4 FWHT sums the same four values in the same order, the /16 and the *16 the
// chunked path folds back are both powers of two, and round-half-away is specified.
//
// The formats share everything after the load, so what each one pins is the block walk:
// block stride, where the scale sits, and which element of a block a thread reads.
test "block-quant convrot decode matches a CPU-decoded weight" {
    const quants = @import("tp_core").quants;
    const convrot = @import("tp_ops").convrot;
    const gpa = std.testing.allocator;
    const be = try test_device.cudaBackend(gpa);
    defer be.deinit();

    const rows = 256;
    const cols = 2048; // % 1024 for the FWHT floor, % 2048 so bqChunk picks 2048
    const m = 8;

    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const alloc = arena.allocator();

    // One activation for both formats and both GEMMs: `opI8Prep` leaves its result in
    // backend state, so preparing it once is also what makes the comparison exact.
    const x = try alloc.alloc(f32, m * cols);
    var prng = std.Random.DefaultPrng.init(0x8D0);
    for (x) |*v| v.* = (prng.random().float(f32) - 0.5) * 3.0;
    const x_d = try be.tensorCreate(x.len * 4);
    try be.tensorUpload(x_d, std.mem.sliceAsBytes(x));
    try be.opI8Prep(x_d, m, cols);

    const y_ref_d = try be.tensorCreate(m * rows * 4);
    const y_got_d = try be.tensorCreate(m * rows * 4);
    const y_ref = try alloc.alloc(f32, m * rows);
    const y_got = try alloc.alloc(f32, m * rows);

    // The weight arrays stay alive for the whole test: `cachedWeight` keys on the host
    // pointer, so freeing one case's arrays and letting the allocator hand the same
    // address to the next scores a stale hit and the GEMM reads the previous weight.
    inline for (.{ dtypes.DType.q4_k, dtypes.DType.q8_0 }, .{ 0x4C, 0x80 }) |dt, seed| {
        const wbytes = try testQuantWeightBytes(alloc, dt, rows, cols, seed);
        const row_bytes = dt.storageBytes(cols);

        // CPU decode: dequant, rotate (which includes the FWHT's 1/16), then per-row
        // absmax -> scale -> round-half-away int8, the same tail the kernel runs.
        const cpu_i8 = try alloc.alloc(i8, rows * cols);
        const cpu_scale = try alloc.alloc(f32, rows);
        const row_f32 = try alloc.alloc(f32, cols);
        for (0..rows) |r| {
            quants.dequantSlice(dt, wbytes[r * row_bytes ..][0..row_bytes], 0, cols, row_f32);
            convrot.rotate(row_f32);
            var amax: f32 = 0;
            for (row_f32) |v| amax = @max(amax, @abs(v));
            const s = @max(amax / 127.0, 1e-12);
            cpu_scale[r] = s;
            for (row_f32, 0..) |v, c| {
                const q = v / s;
                const rounded: i32 = @intFromFloat(@trunc(q + std.math.copysign(@as(f32, 0.5), q)));
                cpu_i8[r * cols + c] = @intCast(std.math.clamp(rounded, -128, 127));
            }
        }

        try be.opI8Gemm(y_ref_d, std.mem.sliceAsBytes(cpu_i8), cpu_scale, rows, null);
        try be.tensorDownload(y_ref_d, std.mem.sliceAsBytes(y_ref));
        try be.opI8GemmBlockQ(y_got_d, dt, wbytes, rows, cols, true, null);
        try be.tensorDownload(y_got_d, std.mem.sliceAsBytes(y_got));

        for (y_ref, y_got, 0..) |rv, gv, i| {
            std.testing.expectEqual(rv, gv) catch |e| {
                std.debug.print("{t}: element {d} (token {d}, row {d}) got {d}, want {d}\n", .{
                    dt, i, i / rows, i % rows, gv, rv,
                });
                return e;
            };
        }
    }
}

// Gated on a CUDA device: the embedding gather at every table dtype against the
// host gather's own decode (`safetensors.convertToF32`), several ids per launch and
// the graph's g_state row.
test "embed gather matches the host decode at every table dtype" {
    const tp_core = @import("tp_core");
    const gpa = std.testing.allocator;
    const be = try test_device.cudaBackend(gpa);
    defer be.deinit();

    const vocab = 8;
    const h = 256;
    const ids = [_]u32{ 5, 0, 7, 5 };
    const scale: f32 = 0.75;
    var x_d = try be.tensorCreate(ids.len * h * 4);
    defer be.tensorDestroy(&x_d);
    var ids_d = try be.tensorCreate(ids.len * 4);
    defer be.tensorDestroy(&ids_d);
    try be.tensorUpload(ids_d, std.mem.sliceAsBytes(&ids));
    try be.setDecodeState(ids[0], 0);
    var x: [ids.len * h]f32 = undefined;
    var want: [h]f32 = undefined;

    const dts = [_]dtypes.DType{ .f32, .f16, .bf16 } ++ dtypes.DType.block_quants[0..dtypes.DType.block_quants.len].*;
    // Every table outlives the loop: the device weight cache keys on the host pointer.
    var ws: [dts.len][]u8 = undefined;
    for (dts, 0..) |dt, i| ws[i] = try testEmbedTable(gpa, dt, vocab, h, 900 + i);
    defer for (ws) |w| gpa.free(w);

    var covered: usize = 0;
    for (dts, ws) |dt, w| {
        errdefer std.debug.print("embed gather {t}\n", .{dt});
        const row_bytes = dt.storageBytes(h);
        try be.opEmbedGather(dt, x_d, w, h, ids_d, ids.len, scale);
        try be.tensorDownload(x_d, std.mem.sliceAsBytes(&x));
        for (ids, 0..) |id, r| {
            try tp_core.safetensors.convertToF32(dt, w[id * row_bytes ..][0..row_bytes], &want);
            for (want, x[r * h ..][0..h], 0..) |e, a, i| {
                errdefer std.debug.print("row {d} id {d} element {d}: got {d}, want {d}\n", .{ r, id, i, a, e * scale });
                try std.testing.expectEqual(e * scale, a);
            }
        }
        try be.opEmbedGatherState(dt, x_d, w, h);
        try be.tensorDownload(x_d, std.mem.sliceAsBytes(x[0..h]));
        try tp_core.safetensors.convertToF32(dt, w[ids[0] * row_bytes ..][0..row_bytes], &want);
        try std.testing.expectEqualSlices(f32, &want, x[0..h]);
        covered += 1;
    }
    try std.testing.expectEqual(dtypes.DType.block_quants.len + 3, covered);
}

/// A random `rows` x `cols` table at `dt`: finite floats, or block-quant bytes with
/// their scales pinned.
fn testEmbedTable(gpa: std.mem.Allocator, dt: dtypes.DType, rows: usize, cols: usize, seed: u64) ![]u8 {
    if (dt.isBlockQuant()) return testQuantWeightBytes(gpa, dt, rows, cols, seed);
    var prng = std.Random.DefaultPrng.init(seed);
    const rand = prng.random();
    const n = rows * cols;
    const out = try gpa.alloc(u8, dt.storageBytes(n));
    for (0..n) |i| {
        const v = rand.floatNorm(f32);
        switch (dt) {
            .f32 => std.mem.writeInt(u32, out[i * 4 ..][0..4], @bitCast(v), .little),
            .f16 => std.mem.writeInt(u16, out[i * 2 ..][0..2], @bitCast(@as(f16, @floatCast(v))), .little),
            .bf16 => std.mem.writeInt(u16, out[i * 2 ..][0..2], @truncate(@as(u32, @bitCast(v)) >> 16), .little),
            else => unreachable,
        }
    }
    return out;
}

// Gated on a CUDA device: the qwen35 gated-delta-net op chain (gates,
// conv step, l2norm, delta step) against naive CPU reference math.
test "gdn ops match CPU reference" {
    const gpa = std.testing.allocator;
    const be = try test_device.cudaBackend(gpa);
    defer be.deinit();

    const heads = 4;
    const k_heads = 2;
    const d = 32;
    const channels = 2 * k_heads * d + heads * d; // q|k|v = 256
    const eps: f32 = 1e-6;
    const scale = 1.0 / @sqrt(@as(f32, d));
    var prng = std.Random.DefaultPrng.init(2024);
    const rand = prng.random();

    // Host inputs.
    var qkv: [channels]f32 = undefined;
    var conv_st: [channels * 3]f32 = undefined;
    var conv_w: [channels * 4]f32 = undefined;
    var ab: [2 * heads]f32 = undefined;
    var a_dt: [2 * heads]f32 = undefined;
    var state: [heads * d * d]f32 = undefined;
    for (&qkv) |*x| x.* = rand.floatNorm(f32);
    for (&conv_st) |*x| x.* = rand.floatNorm(f32);
    for (&conv_w) |*x| x.* = rand.floatNorm(f32) * 0.3;
    for (&ab) |*x| x.* = rand.floatNorm(f32);
    for (&state) |*x| x.* = rand.floatNorm(f32) * 0.1;
    for (a_dt[0..heads]) |*x| x.* = -rand.float(f32) - 0.1; // a = -exp(A_log) < 0
    for (a_dt[heads..]) |*x| x.* = rand.floatNorm(f32);

    // --- CPU reference ---
    var ref_conv_st = conv_st;
    var ref_conv: [channels]f32 = undefined;
    for (0..channels) |c| {
        const st = ref_conv_st[c * 3 ..][0..3];
        const w = conv_w[c * 4 ..][0..4];
        var acc: f32 = w[3] * qkv[c];
        for (0..3) |k| acc += w[k] * st[k];
        st[0] = st[1];
        st[1] = st[2];
        st[2] = qkv[c];
        ref_conv[c] = acc / (1.0 + @exp(-acc));
    }
    var ref_gates: [2 * heads]f32 = undefined;
    for (0..heads) |h| {
        const x = ab[h] + a_dt[heads + h];
        const sp = if (x > 20.0) x else @log(1.0 + @exp(x));
        ref_gates[h] = @exp(a_dt[h] * sp);
        ref_gates[heads + h] = 1.0 / (1.0 + @exp(-ab[heads + h]));
    }
    // l2norm the q|k head rows.
    for (0..2 * k_heads) |r| {
        const row = ref_conv[r * d ..][0..d];
        var ss: f32 = 0;
        for (row) |x| ss += x * x;
        const sc = 1.0 / @max(@sqrt(ss), eps);
        for (row) |*x| x.* *= sc;
    }
    var ref_state = state;
    var ref_o: [heads * d]f32 = undefined;
    for (0..heads) |h| {
        const qh = ref_conv[(h % k_heads) * d ..][0..d];
        const kh = ref_conv[k_heads * d + (h % k_heads) * d ..][0..d];
        const vh = ref_conv[2 * k_heads * d + h * d ..][0..d];
        const S = ref_state[h * d * d ..][0 .. d * d];
        var m: [d]f32 = @splat(0);
        for (0..d) |i| {
            const row = S[i * d ..][0..d];
            for (row, &m) |*sij, *mj| {
                sij.* *= ref_gates[h];
                mj.* += sij.* * kh[i];
            }
        }
        var dl: [d]f32 = undefined;
        for (0..d) |j| dl[j] = (vh[j] - m[j]) * ref_gates[heads + h];
        const oh = ref_o[h * d ..][0..d];
        @memset(oh, 0);
        for (0..d) |i| {
            const row = S[i * d ..][0..d];
            const qi = qh[i] * scale;
            for (row, dl, oh) |*sij, dj, *oj| {
                sij.* += kh[i] * dj;
                oj.* += sij.* * qi;
            }
        }
    }

    // --- Device ---
    const st_d = try be.tensorCreate(conv_st.len * 4);
    const qkv_d = try be.tensorCreate(channels * 4);
    const cw_d = try be.tensorCreate(conv_w.len * 4);
    const conv_d = try be.tensorCreate(channels * 4);
    const ab_d = try be.tensorCreate(ab.len * 4);
    const adt_d = try be.tensorCreate(a_dt.len * 4);
    const gates_d = try be.tensorCreate(ab.len * 4);
    const state_d = try be.tensorCreate(state.len * 4);
    const o_d = try be.tensorCreate(heads * d * 4);
    defer {
        inline for (.{ st_d, qkv_d, cw_d, conv_d, ab_d, adt_d, gates_d, state_d, o_d }) |b| {
            var bb = b;
            be.tensorDestroy(&bb);
        }
    }
    try be.tensorUpload(st_d, std.mem.sliceAsBytes(&conv_st));
    try be.tensorUpload(qkv_d, std.mem.sliceAsBytes(&qkv));
    try be.tensorUpload(cw_d, std.mem.sliceAsBytes(&conv_w));
    try be.tensorUpload(ab_d, std.mem.sliceAsBytes(&ab));
    try be.tensorUpload(adt_d, std.mem.sliceAsBytes(&a_dt));
    try be.tensorUpload(state_d, std.mem.sliceAsBytes(&state));

    try be.opGdnGates(ab_d, adt_d, gates_d, heads);
    try be.opGdnConvStep(st_d, qkv_d, cw_d, conv_d, channels);
    try be.opL2NormRows(conv_d.slice(0, 2 * k_heads * d * 4), 2 * k_heads, d, eps);
    try be.opGdnDeltaStep(state_d, conv_d, gates_d, o_d, heads, d, k_heads, 1, scale);

    var got_o: [heads * d]f32 = undefined;
    var got_state: [heads * d * d]f32 = undefined;
    var got_st: [channels * 3]f32 = undefined;
    try be.tensorDownload(o_d, std.mem.sliceAsBytes(&got_o));
    try be.tensorDownload(state_d, std.mem.sliceAsBytes(&got_state));
    try be.tensorDownload(st_d, std.mem.sliceAsBytes(&got_st));

    for (ref_o, got_o) |e, a| try std.testing.expectApproxEqAbs(e, a, 5e-3);
    for (ref_state, got_state) |e, a| try std.testing.expectApproxEqAbs(e, a, 5e-3);
    for (ref_conv_st, got_st) |e, a| try std.testing.expectApproxEqAbs(e, a, 1e-6);
}

// Gated on a CUDA device: hd=256 flash-decoding split + deinterleave +
// sigmoid gate + partial rope against CPU references.
test "qwen35 attention ops match CPU reference" {
    const rope = @import("tp_ops").rope;
    const gpa = std.testing.allocator;
    const be = try test_device.cudaBackend(gpa);
    defer be.deinit();

    const heads = 3;
    const kv_heads = 1;
    const hd = 256;
    const kv_len = 7;
    var prng = std.Random.DefaultPrng.init(77);
    const rand = prng.random();

    var q: [heads * hd]f32 = undefined;
    var k: [kv_len * kv_heads * hd]f32 = undefined;
    var v: [kv_len * kv_heads * hd]f32 = undefined;
    for (&q) |*x| x.* = rand.floatNorm(f32);
    for (&k) |*x| x.* = rand.floatNorm(f32);
    for (&v) |*x| x.* = rand.floatNorm(f32);
    const scale = 1.0 / @sqrt(@as(f32, hd));

    // CPU reference attention (seq_q = 1).
    var ref: [heads * hd]f32 = undefined;
    for (0..heads) |h| {
        var scores: [kv_len]f32 = undefined;
        var mx: f32 = -std.math.inf(f32);
        for (0..kv_len) |j| {
            var s: f32 = 0;
            for (0..hd) |c| s += q[h * hd + c] * k[(j * kv_heads) * hd + c];
            scores[j] = s * scale;
            mx = @max(mx, scores[j]);
        }
        var den: f32 = 0;
        for (&scores) |*s| {
            s.* = @exp(s.* - mx);
            den += s.*;
        }
        for (0..hd) |c| {
            var acc: f32 = 0;
            for (0..kv_len) |j| acc += scores[j] * v[(j * kv_heads) * hd + c];
            ref[h * hd + c] = acc / den;
        }
    }

    const q_d = try be.tensorCreate(q.len * 4);
    const k_d = try be.tensorCreate(k.len * 4);
    const v_d = try be.tensorCreate(v.len * 4);
    const out_d = try be.tensorCreate(q.len * 4);
    const scratch_d = try be.tensorCreate(heads * 8 * (hd + 4) * 4);
    defer {
        inline for (.{ q_d, k_d, v_d, out_d, scratch_d }) |b| {
            var bb = b;
            be.tensorDestroy(&bb);
        }
    }
    try be.tensorUpload(q_d, std.mem.sliceAsBytes(&q));
    try be.tensorUpload(k_d, std.mem.sliceAsBytes(&k));
    try be.tensorUpload(v_d, std.mem.sliceAsBytes(&v));
    try be.opAttnDecode(q_d, k_d, v_d, out_d, scratch_d, kv_len, 1, heads, kv_heads, hd, 8, scale, 0, 0, false, .f32);
    var got: [heads * hd]f32 = undefined;
    try be.tensorDownload(out_d, std.mem.sliceAsBytes(&got));
    for (ref, got) |e, a| try std.testing.expectApproxEqAbs(e, a, 2e-3);

    // deinterleave2 + mul_sigmoid.
    var qg: [2 * heads * hd]f32 = undefined;
    for (&qg) |*x| x.* = rand.floatNorm(f32);
    const qg_d = try be.tensorCreate(qg.len * 4);
    const q2_d = try be.tensorCreate(heads * hd * 4);
    const g2_d = try be.tensorCreate(heads * hd * 4);
    defer {
        inline for (.{ qg_d, q2_d, g2_d }) |b| {
            var bb = b;
            be.tensorDestroy(&bb);
        }
    }
    try be.tensorUpload(qg_d, std.mem.sliceAsBytes(&qg));
    try be.opDeinterleave2(qg_d, q2_d, g2_d, heads * hd, hd);
    try be.opMulSigmoid(q2_d, g2_d, heads * hd);
    var got_q: [heads * hd]f32 = undefined;
    try be.tensorDownload(q2_d, std.mem.sliceAsBytes(&got_q));
    for (0..heads) |h| {
        for (0..hd) |c| {
            const qv = qg[h * 2 * hd + c];
            const gv = qg[h * 2 * hd + hd + c];
            const e = qv * (1.0 / (1.0 + @exp(-gv)));
            try std.testing.expectApproxEqAbs(e, got_q[h * hd + c], 2e-4 + 1e-3 * @abs(e));
        }
    }

    // Partial rope vs the CPU op (rot 64 of 256 at position 5).
    const rot = 64;
    var freqs = try rope.rotateHalfFreqs(gpa, 8, rot, 1e7);
    defer freqs.deinit(gpa);
    var fp: [8 * rot]f32 = undefined; // [cos | sin] for 8 positions
    @memcpy(fp[0 .. 8 * rot / 2], freqs.cos);
    @memcpy(fp[8 * rot / 2 ..], freqs.sin);
    var xr: [heads * hd]f32 = undefined;
    for (&xr) |*x| x.* = rand.floatNorm(f32);
    var xr_ref = xr;
    rope.applyRotateHalfPartialAt(&xr_ref, freqs, 5, 1, heads, hd, rot);
    const fr_d = try be.tensorCreate(fp.len * 4);
    const xr_d = try be.tensorCreate(xr.len * 4);
    defer {
        inline for (.{ fr_d, xr_d }) |b| {
            var bb = b;
            be.tensorDestroy(&bb);
        }
    }
    try be.tensorUpload(fr_d, std.mem.sliceAsBytes(&fp));
    try be.tensorUpload(xr_d, std.mem.sliceAsBytes(&xr));
    try be.opRopeHalfPart(xr_d, fr_d, 1, heads, rot / 2, 8 * rot / 2, 5, hd);
    var got_x: [heads * hd]f32 = undefined;
    try be.tensorDownload(xr_d, std.mem.sliceAsBytes(&got_x));
    for (xr_ref, got_x) |e, a| try std.testing.expectApproxEqAbs(e, a, 1e-5);
}

test "the dual attention and delta-chunk kernels match the CUDA ones" {
    const gpa = std.testing.allocator;
    const be = try test_device.cudaBackend(gpa);
    defer be.deinit();
    var prng = std.Random.DefaultPrng.init(4242);
    const rand = prng.random();

    // The recurrence: dual chunk, PTX chunk and PTX per-token, bit for bit, with the
    // v-heads tiled over the k-heads (a GGUF) and grouped (an HF checkpoint).
    for ([_]usize{ 1, 2 }) |grp| {
        const heads = 4;
        const kh = 2;
        const d = 128;
        const n = 9;
        const channels = 2 * kh * d + heads * d;
        const scale = 1.0 / @sqrt(@as(f32, d));
        const st = try gpa.alloc(f32, heads * d * d);
        defer gpa.free(st);
        for (st) |*x| x.* = rand.floatNorm(f32) * 0.1;
        const conv = try gpa.alloc(f32, n * channels);
        defer gpa.free(conv);
        for (conv) |*x| x.* = rand.floatNorm(f32) * 0.3;
        var gates: [n * 2 * heads]f32 = undefined;
        for (&gates) |*x| x.* = 0.05 + 0.9 * rand.float(f32);
        var bufs: [3][2]DeviceBuffer = undefined;
        for (&bufs) |*b| {
            b[0] = try be.tensorCreate(st.len * 4);
            b[1] = try be.tensorCreate(n * heads * d * 4);
            try be.tensorUpload(b[0], std.mem.sliceAsBytes(st));
        }
        defer for (&bufs) |*b| {
            be.tensorDestroy(&b[0]);
            be.tensorDestroy(&b[1]);
        };
        var conv_d = try be.tensorCreate(conv.len * 4);
        defer be.tensorDestroy(&conv_d);
        var gates_d = try be.tensorCreate(gates.len * 4);
        defer be.tensorDestroy(&gates_d);
        try be.tensorUpload(conv_d, std.mem.sliceAsBytes(conv));
        try be.tensorUpload(gates_d, std.mem.sliceAsBytes(&gates));
        try be.opGdnDeltaChunk(bufs[0][0], conv_d, gates_d, bufs[0][1], heads, d, kh, grp, n, channels, scale);
        try be.opGdnDeltaChunkDual(bufs[1][0], conv_d, gates_d, bufs[1][1], heads, d, kh, grp, n, channels, scale);
        for (0..n) |t| try be.opGdnDeltaStep(
            bufs[2][0],
            conv_d.slice(t * channels * 4, channels * 4),
            gates_d.slice(t * 2 * heads * 4, 2 * heads * 4),
            bufs[2][1].slice(t * heads * d * 4, heads * d * 4),
            heads,
            d,
            kh,
            grp,
            scale,
        );
        var got: [3][2][]f32 = undefined;
        for (&got, bufs) |*g, b| {
            g[0] = try gpa.alloc(f32, st.len);
            g[1] = try gpa.alloc(f32, n * heads * d);
            try be.tensorDownload(b[0], std.mem.sliceAsBytes(g[0]));
            try be.tensorDownload(b[1], std.mem.sliceAsBytes(g[1]));
        }
        defer for (got) |g| {
            gpa.free(g[0]);
            gpa.free(g[1]);
        };
        for (1..3) |w| for (0..2) |part| {
            var diff: usize = 0;
            var worst: f32 = 0;
            for (got[0][part], got[w][part]) |x, y| if (@as(u32, @bitCast(x)) != @as(u32, @bitCast(y))) {
                diff += 1;
                worst = @max(worst, @abs(x - y));
            };
            errdefer std.debug.print("delta (group {d}): arm {d} {s}: {d} of {d} differ from the PTX chunk, worst {e}\n", .{ grp, w, if (part == 0) "state" else "output", diff, got[0][part].len, worst });
            try std.testing.expectEqual(@as(usize, 0), diff);
        };
    }

    // Attention: several queries at once, a GQA group, every KV format, against the
    // CUDA kernel reading the same cache, and f32 also against the CPU.
    for ([_]usize{ 128, 256 }) |hd| {
        const heads = 4;
        const kvh = 2;
        const seq_q = 3;
        const kv_len0 = 5;
        const kv_total = kv_len0 + seq_q - 1;
        const nsplit = 8;
        const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
        const q = try gpa.alloc(f32, seq_q * heads * hd);
        defer gpa.free(q);
        const kf = try gpa.alloc(f32, kv_total * kvh * hd);
        defer gpa.free(kf);
        const vf = try gpa.alloc(f32, kv_total * kvh * hd);
        defer gpa.free(vf);
        for (q) |*x| x.* = rand.floatNorm(f32);
        for (kf) |*x| x.* = rand.floatNorm(f32);
        for (vf) |*x| x.* = rand.floatNorm(f32);
        const ref = try gpa.alloc(f32, q.len);
        defer gpa.free(ref);
        for (0..seq_q) |t| for (0..heads) |h| {
            const g = h / (heads / kvh);
            const len = kv_len0 + t;
            var sc: [kv_total]f32 = undefined;
            var mx: f32 = -std.math.inf(f32);
            for (0..len) |j| {
                var dot: f32 = 0;
                for (0..hd) |c| dot += q[(t * heads + h) * hd + c] * kf[(j * kvh + g) * hd + c];
                sc[j] = dot * scale;
                mx = @max(mx, sc[j]);
            }
            var den: f32 = 0;
            for (sc[0..len]) |*x| {
                x.* = @exp(x.* - mx);
                den += x.*;
            }
            for (0..hd) |c| {
                var acc: f32 = 0;
                for (0..len) |j| acc += sc[j] * vf[(j * kvh + g) * hd + c];
                ref[(t * heads + h) * hd + c] = acc / den;
            }
        };
        var q_d = try be.tensorCreate(q.len * 4);
        defer be.tensorDestroy(&q_d);
        var kf_d = try be.tensorCreate(kf.len * 4);
        defer be.tensorDestroy(&kf_d);
        var vf_d = try be.tensorCreate(vf.len * 4);
        defer be.tensorDestroy(&vf_d);
        var k_d = try be.tensorCreate(kf.len * 4);
        defer be.tensorDestroy(&k_d);
        var v_d = try be.tensorCreate(vf.len * 4);
        defer be.tensorDestroy(&v_d);
        var out_d = try be.tensorCreate(q.len * 4);
        defer be.tensorDestroy(&out_d);
        var scratch_d = try be.tensorCreate(seq_q * heads * nsplit * (hd + 4) * 4);
        defer be.tensorDestroy(&scratch_d);
        try be.tensorUpload(q_d, std.mem.sliceAsBytes(q));
        try be.tensorUpload(kf_d, std.mem.sliceAsBytes(kf));
        try be.tensorUpload(vf_d, std.mem.sliceAsBytes(vf));
        const want = try gpa.alloc(f32, q.len);
        defer gpa.free(want);
        const got = try gpa.alloc(f32, q.len);
        defer gpa.free(got);
        for ([_]KvFmt{ .f32, .f16, .q8_0 }) |fmt| {
            const n = kf.len;
            switch (fmt) {
                .f32 => {
                    try be.tensorCopy(k_d, 0, kf_d, 0, n * 4);
                    try be.tensorCopy(v_d, 0, vf_d, 0, n * 4);
                },
                .f16 => {
                    try be.opStoreKvF16(k_d, 0, kf_d, 0, n);
                    try be.opStoreKvF16(v_d, 0, vf_d, 0, n);
                },
                .q8_0 => {
                    try be.opStoreKvQ8(k_d, 0, kf_d, 0, n);
                    try be.opStoreKvQ8(v_d, 0, vf_d, 0, n);
                },
            }
            try be.opAttnDecode(q_d, k_d, v_d, out_d, scratch_d, kv_len0, seq_q, heads, kvh, hd, nsplit, scale, 0, 0, false, fmt);
            try be.tensorDownload(out_d, std.mem.sliceAsBytes(want));
            try be.opAttnRowsDual(q_d, k_d, v_d, out_d, scratch_d, kv_len0, seq_q, heads, kvh, hd, nsplit, scale, fmt);
            try be.tensorDownload(out_d, std.mem.sliceAsBytes(got));
            for (want, got, 0..) |w, g, i| {
                errdefer std.debug.print("attention hd {d} {t}: element {d} cuda {d} dual {d}\n", .{ hd, fmt, i, w, g });
                try std.testing.expectApproxEqAbs(w, g, 1e-4);
            }
            if (fmt == .f32) for (ref, got, 0..) |r, g, i| {
                errdefer std.debug.print("attention hd {d}: element {d} cpu {d} dual {d}\n", .{ hd, i, r, g });
                try std.testing.expectApproxEqAbs(r, g, 2e-3);
            };
        }
    }
}

// Query-tiled attention (opAttnTCFlash, the VAE path) over interleaved heads vs a full
// CPU softmax reference. A tiny scratch budget forces several query blocks, so the
// block-boundary handling is actually exercised, and three heads exercise the offsets.
test "flash (query-tiled) attention matches CPU reference" {
    const gpa = std.testing.allocator;
    const be = try test_device.cudaBackend(gpa);
    defer be.deinit();

    const seq = 384; // 3 query blocks at qb=128
    const hd = 128; // this kernel family tiles n=hd by 128 (VAE uses hd=384)
    const nh = 3;
    const row = nh * hd;
    var prng = std.Random.DefaultPrng.init(4242);
    const rand = prng.random();

    const q = try gpa.alloc(f32, seq * row);
    const k = try gpa.alloc(f32, seq * row);
    const v = try gpa.alloc(f32, seq * row);
    defer gpa.free(q);
    defer gpa.free(k);
    defer gpa.free(v);
    for (q) |*x| x.* = rand.floatNorm(f32);
    for (k) |*x| x.* = rand.floatNorm(f32);
    for (v) |*x| x.* = rand.floatNorm(f32);
    const scale = 1.0 / @sqrt(@as(f32, hd));

    // CPU reference: full (non-causal) attention per head.
    const ref = try gpa.alloc(f32, seq * row);
    defer gpa.free(ref);
    const scores = try gpa.alloc(f32, seq);
    defer gpa.free(scores);
    for (0..nh) |h| {
        for (0..seq) |i| {
            var mx: f32 = -std.math.inf(f32);
            for (0..seq) |j| {
                var s: f32 = 0;
                for (0..hd) |c| s += q[i * row + h * hd + c] * k[j * row + h * hd + c];
                scores[j] = s * scale;
                mx = @max(mx, scores[j]);
            }
            var den: f32 = 0;
            for (scores) |*s| {
                s.* = @exp(s.* - mx);
                den += s.*;
            }
            for (0..hd) |c| {
                var acc: f32 = 0;
                for (0..seq) |j| acc += scores[j] * v[j * row + h * hd + c];
                ref[i * row + h * hd + c] = acc / den;
            }
        }
    }

    const q_d = try be.tensorCreate(q.len * 4);
    const k_d = try be.tensorCreate(k.len * 4);
    const v_d = try be.tensorCreate(v.len * 4);
    const out_d = try be.tensorCreate(q.len * 4);
    defer {
        inline for (.{ q_d, k_d, v_d, out_d }) |b| {
            var bb = b;
            be.tensorDestroy(&bb);
        }
    }
    try be.tensorUpload(q_d, std.mem.sliceAsBytes(q));
    try be.tensorUpload(k_d, std.mem.sliceAsBytes(k));
    try be.tensorUpload(v_d, std.mem.sliceAsBytes(v));

    const saved_budget = be.attn_scratch_budget;
    be.attn_scratch_budget = 128 * (std.mem.alignForward(usize, seq, 128)) * 2; // force qb=128
    defer be.attn_scratch_budget = saved_budget;
    try be.opAttnTCFlash(q_d, k_d, v_d, out_d, seq, nh, hd, scale);

    const got = try gpa.alloc(f32, seq * row);
    defer gpa.free(got);
    try be.tensorDownload(out_d, std.mem.sliceAsBytes(got));
    for (ref, got) |e, a| try std.testing.expectApproxEqAbs(e, a, 2e-2);
}

// Gated on a CUDA device: batched flash-decode (seq_q >> 1) at hd=256
// against a CPU causal reference, the qwen35 batched-prefill regime.
test "qkNorm PAR batch rows matches CPU reference" {
    const gpa = std.testing.allocator;
    const be = try test_device.cudaBackend(gpa);
    defer be.deinit();

    const rows = 56;
    const hd = 5120;
    const eps: f32 = 1e-6;
    var prng = std.Random.DefaultPrng.init(7);
    const rand = prng.random();

    const x = try gpa.alloc(f32, rows * hd);
    defer gpa.free(x);
    for (x) |*v| v.* = rand.floatNorm(f32);
    const w = try gpa.alloc(f32, hd);
    defer gpa.free(w);
    for (w) |*v| v.* = 1.0 + 0.1 * rand.floatNorm(f32);

    // Mirror the model: 128-row buffers, partial upload, smallBuffer weight.
    var xd = try be.tensorCreate(128 * hd * 4);
    defer be.tensorDestroy(&xd);
    var od = try be.tensorCreate(128 * hd * 4);
    defer be.tensorDestroy(&od);
    try be.tensorUpload(xd, std.mem.sliceAsBytes(x));
    const wd: DeviceBuffer = .{ .buf = try be.smallBuffer(std.mem.sliceAsBytes(w)), .mem = .null_handle, .size = 0 };

    try be.beginBatch();
    try be.qkNorm(xd, od, wd, rows, hd, eps);
    const got = try gpa.alloc(f32, rows * hd);
    defer gpa.free(got);
    try be.tensorDownload(od, std.mem.sliceAsBytes(got));
    try be.endBatch();

    for (0..rows) |r| {
        var ss: f64 = 0;
        for (x[r * hd ..][0..hd]) |v| ss += @as(f64, v) * v;
        const inv: f32 = @floatCast(1.0 / @sqrt(ss / hd + eps));
        for (0..hd) |c| {
            const want = x[r * hd + c] * inv * w[c];
            if (@abs(want - got[r * hd + c]) > 2e-3) {
                std.debug.print("row {d} col {d}: want {d} got {d}\n", .{ r, c, want, got[r * hd + c] });
                return error.TestUnexpectedResult;
            }
        }
    }
}

test "attn decode seq_q batch matches CPU reference" {
    const gpa = std.testing.allocator;
    const be = try test_device.cudaBackend(gpa);
    defer be.deinit();

    const heads = 4;
    const kv_heads = 2;
    const hd = 256;
    const seq_q = 96;
    const kv_len0 = 0; // empty cache (first prefill chunk); query t sees t+1 keys
    const kv_total = kv_len0 + seq_q;
    const nsp = 8;
    var prng = std.Random.DefaultPrng.init(11);
    const rand = prng.random();

    const q = try gpa.alloc(f32, seq_q * heads * hd);
    defer gpa.free(q);
    const k = try gpa.alloc(f32, kv_total * kv_heads * hd);
    defer gpa.free(k);
    const v = try gpa.alloc(f32, kv_total * kv_heads * hd);
    defer gpa.free(v);
    for (q) |*x| x.* = rand.floatNorm(f32) * 0.3;
    for (k) |*x| x.* = rand.floatNorm(f32) * 0.3;
    for (v) |*x| x.* = rand.floatNorm(f32);
    const scale = 1.0 / @sqrt(@as(f32, hd));

    // CPU causal reference.
    const ref = try gpa.alloc(f32, seq_q * heads * hd);
    defer gpa.free(ref);
    const scores = try gpa.alloc(f32, kv_total);
    defer gpa.free(scores);
    for (0..seq_q) |t| {
        const klen = kv_len0 + t + 1;
        for (0..heads) |h| {
            const kvh = h / (heads / kv_heads);
            var mx: f32 = -std.math.inf(f32);
            for (0..klen) |j| {
                var sacc: f32 = 0;
                for (0..hd) |c| sacc += q[(t * heads + h) * hd + c] * k[(j * kv_heads + kvh) * hd + c];
                scores[j] = sacc * scale;
                mx = @max(mx, scores[j]);
            }
            var den: f32 = 0;
            for (scores[0..klen]) |*sc| {
                sc.* = @exp(sc.* - mx);
                den += sc.*;
            }
            for (0..hd) |c| {
                var acc: f32 = 0;
                for (0..klen) |j| acc += scores[j] * v[(j * kv_heads + kvh) * hd + c];
                ref[(t * heads + h) * hd + c] = acc / den;
            }
        }
    }

    const q_d = try be.tensorCreate(q.len * 4);
    const k_d = try be.tensorCreate(k.len * 4);
    const v_d = try be.tensorCreate(v.len * 4);
    const o_d = try be.tensorCreate(q.len * 4);
    const s_d = try be.tensorCreate(seq_q * heads * nsp * (hd + 4) * 4);
    defer {
        inline for (.{ q_d, k_d, v_d, o_d, s_d }) |b| {
            var bb = b;
            be.tensorDestroy(&bb);
        }
    }
    try be.tensorUpload(q_d, std.mem.sliceAsBytes(q));
    try be.tensorUpload(k_d, std.mem.sliceAsBytes(k));
    try be.tensorUpload(v_d, std.mem.sliceAsBytes(v));
    try be.opAttnDecode(q_d, k_d, v_d, o_d, s_d, kv_len0 + 1, seq_q, heads, kv_heads, hd, nsp, scale, 0, 0, false, .f32);
    const got = try gpa.alloc(f32, q.len);
    defer gpa.free(got);
    try be.tensorDownload(o_d, std.mem.sliceAsBytes(got));
    var worst: f32 = 0;
    var worst_i: usize = 0;
    for (ref, got, 0..) |e, a, i| {
        const diff = @abs(e - a);
        if (diff > worst) {
            worst = diff;
            worst_i = i;
        }
    }
    if (worst > 2e-3) {
        std.debug.print("worst {d} at elem {d} (t={d} h={d} c={d}): want {d} got {d}\n", .{ worst, worst_i, worst_i / (heads * hd), (worst_i / hd) % heads, worst_i % hd, ref[worst_i], got[worst_i] });
        return error.TestExpectedApproxEqAbs;
    }
}

test "attn decode with f16 KV cache matches the f32 reference" {
    // f16 KV: K/V stored as half precision (attn_split_h256_f16 /
    // attn_split_h512_f16). Not bit-exact vs f32, checked within an f16
    // tolerance. Covers gemma4's two decode kernels (local hd=256, global 512).
    const gpa = std.testing.allocator;
    const be = try test_device.cudaBackend(gpa);
    defer be.deinit();

    const heads = 4;
    const kv_heads = 2;
    const nsp = 8;
    inline for (.{ 256, 512 }) |hd| {
        const seq_q = 40;
        const kv_len0 = 7; // non-empty prefix
        const kv_total = kv_len0 + seq_q;
        var prng = std.Random.DefaultPrng.init(23 + hd);
        const rand = prng.random();

        const q = try gpa.alloc(f32, seq_q * heads * hd);
        defer gpa.free(q);
        const k = try gpa.alloc(f32, kv_total * kv_heads * hd);
        defer gpa.free(k);
        const v = try gpa.alloc(f32, kv_total * kv_heads * hd);
        defer gpa.free(v);
        for (q) |*x| x.* = rand.floatNorm(f32) * 0.3;
        // Round K/V through f16 so the CPU reference sees the SAME values the
        // kernel loads, isolating the test to the kernel math, not the f16
        // rounding of the inputs.
        for (k) |*x| x.* = @floatCast(@as(f16, @floatCast(rand.floatNorm(f32) * 0.3)));
        for (v) |*x| x.* = @floatCast(@as(f16, @floatCast(rand.floatNorm(f32))));
        const scale = 1.0 / @sqrt(@as(f32, hd));

        const ref = try gpa.alloc(f32, seq_q * heads * hd);
        defer gpa.free(ref);
        const scores = try gpa.alloc(f32, kv_total);
        defer gpa.free(scores);
        for (0..seq_q) |t| {
            const klen = kv_len0 + t + 1;
            for (0..heads) |h| {
                const kvh = h / (heads / kv_heads);
                var mx: f32 = -std.math.inf(f32);
                for (0..klen) |j| {
                    var sacc: f32 = 0;
                    for (0..hd) |c| sacc += q[(t * heads + h) * hd + c] * k[(j * kv_heads + kvh) * hd + c];
                    scores[j] = sacc * scale;
                    mx = @max(mx, scores[j]);
                }
                var den: f32 = 0;
                for (scores[0..klen]) |*sc| {
                    sc.* = @exp(sc.* - mx);
                    den += sc.*;
                }
                for (0..hd) |c| {
                    var acc: f32 = 0;
                    for (0..klen) |j| acc += scores[j] * v[(j * kv_heads + kvh) * hd + c];
                    ref[(t * heads + h) * hd + c] = acc / den;
                }
            }
        }

        // K/V uploaded as f16 (u16 bit patterns); q/out/scratch stay f32.
        const k16 = try gpa.alloc(u16, k.len);
        defer gpa.free(k16);
        const v16 = try gpa.alloc(u16, v.len);
        defer gpa.free(v16);
        for (k, k16) |x, *o| o.* = @bitCast(@as(f16, @floatCast(x)));
        for (v, v16) |x, *o| o.* = @bitCast(@as(f16, @floatCast(x)));

        const q_d = try be.tensorCreate(q.len * 4);
        const k_d = try be.tensorCreate(k.len * 2);
        const v_d = try be.tensorCreate(v.len * 2);
        const o_d = try be.tensorCreate(q.len * 4);
        const s_d = try be.tensorCreate(seq_q * heads * nsp * (hd + 4) * 4);
        defer {
            inline for (.{ q_d, k_d, v_d, o_d, s_d }) |b| {
                var bb = b;
                be.tensorDestroy(&bb);
            }
        }
        try be.tensorUpload(q_d, std.mem.sliceAsBytes(q));
        try be.tensorUpload(k_d, std.mem.sliceAsBytes(k16));
        try be.tensorUpload(v_d, std.mem.sliceAsBytes(v16));
        try be.opAttnDecode(q_d, k_d, v_d, o_d, s_d, kv_len0 + 1, seq_q, heads, kv_heads, hd, nsp, scale, 0, 0, false, .f16);
        const got = try gpa.alloc(f32, q.len);
        defer gpa.free(got);
        try be.tensorDownload(o_d, std.mem.sliceAsBytes(got));
        var worst: f32 = 0;
        for (ref, got) |e, a| worst = @max(worst, @abs(e - a));
        if (worst > 5e-3) {
            std.debug.print("f16 KV hd={d}: worst abs err {d}\n", .{ hd, worst });
            return error.TestExpectedApproxEqAbs;
        }
    }
}

test "attn decode with q8_0 KV cache matches the f32 reference" {
    // q8_0 KV: K/V stored as ggml 34-byte blocks (attn_split_q8 /
    // attn_split_h256_q8 / attn_split_h512_q8). The host cache quantizes and
    // the reference reads its dequantized view, so, like the f16 test, the
    // comparison isolates the kernel math from the quantization loss.
    // Covers all three head dims (qwen3 128, gemma local 256, gemma4 global 512).
    const gpa = std.testing.allocator;
    const be = try test_device.cudaBackend(gpa);
    defer be.deinit();
    const kvmod = @import("tp_core").kv_cache;

    const heads = 4;
    const kv_heads = 2;
    const nsp = 8;
    inline for (.{ 128, 256, 512 }) |hd| {
        const seq_q = 40;
        const kv_len0 = 7; // non-empty prefix
        const kv_total = kv_len0 + seq_q;
        const kv_dim = kv_heads * hd;
        var prng = std.Random.DefaultPrng.init(31 + hd);
        const rand = prng.random();

        const q = try gpa.alloc(f32, seq_q * heads * hd);
        defer gpa.free(q);
        const k_raw = try gpa.alloc(f32, kv_total * kv_dim);
        defer gpa.free(k_raw);
        const v_raw = try gpa.alloc(f32, kv_total * kv_dim);
        defer gpa.free(v_raw);
        for (q) |*x| x.* = rand.floatNorm(f32) * 0.3;
        for (k_raw) |*x| x.* = rand.floatNorm(f32) * 0.3;
        for (v_raw) |*x| x.* = rand.floatNorm(f32);
        const scale = 1.0 / @sqrt(@as(f32, hd));

        // Host q8_0 cache: quantizes on write; kView is the dequantized truth
        // the kernel should reproduce, kRowBytes the device byte layout.
        var cache = try kvmod.KvCache.init(gpa, 1, kv_total, kv_dim, .q8_0);
        defer cache.deinit(gpa);
        cache.write(0, k_raw, v_raw);
        cache.commit(kv_total);
        const k = cache.kView(0, 0);
        const ref = try gpa.alloc(f32, seq_q * heads * hd);
        defer gpa.free(ref);
        const scores = try gpa.alloc(f32, kv_total);
        defer gpa.free(scores);
        for (0..seq_q) |t| {
            const klen = kv_len0 + t + 1;
            for (0..heads) |h| {
                const kvh = h / (heads / kv_heads);
                var mx: f32 = -std.math.inf(f32);
                for (0..klen) |j| {
                    var sacc: f32 = 0;
                    for (0..hd) |c| sacc += q[(t * heads + h) * hd + c] * k[j * kv_dim + kvh * hd + c];
                    scores[j] = sacc * scale;
                    mx = @max(mx, scores[j]);
                }
                var den: f32 = 0;
                for (scores[0..klen]) |*sc| {
                    sc.* = @exp(sc.* - mx);
                    den += sc.*;
                }
                const v = cache.vView(0, 0);
                for (0..hd) |c| {
                    var acc: f32 = 0;
                    for (0..klen) |j| acc += scores[j] * v[j * kv_dim + kvh * hd + c];
                    ref[(t * heads + h) * hd + c] = acc / den;
                }
            }
        }

        const kv_bytes = cache.kRowBytes(0, 0, kv_total);
        const q_d = try be.tensorCreate(q.len * 4);
        const k_d = try be.tensorCreate(kv_bytes.len);
        const v_d = try be.tensorCreate(kv_bytes.len);
        const o_d = try be.tensorCreate(q.len * 4);
        const s_d = try be.tensorCreate(seq_q * heads * nsp * (hd + 4) * 4);
        defer {
            inline for (.{ q_d, k_d, v_d, o_d, s_d }) |b| {
                var bb = b;
                be.tensorDestroy(&bb);
            }
        }
        try be.tensorUpload(q_d, std.mem.sliceAsBytes(q));
        try be.tensorUpload(k_d, cache.kRowBytes(0, 0, kv_total));
        try be.tensorUpload(v_d, cache.vRowBytes(0, 0, kv_total));
        try be.opAttnDecode(q_d, k_d, v_d, o_d, s_d, kv_len0 + 1, seq_q, heads, kv_heads, hd, nsp, scale, 0, 0, false, .q8_0);
        const got = try gpa.alloc(f32, q.len);
        defer gpa.free(got);
        try be.tensorDownload(o_d, std.mem.sliceAsBytes(got));
        var worst: f32 = 0;
        for (ref, got) |e, a| worst = @max(worst, @abs(e - a));
        if (worst > 5e-3) {
            std.debug.print("q8_0 KV hd={d}: worst abs err {d}\n", .{ hd, worst });
            return error.TestExpectedApproxEqAbs;
        }
    }
}

test "opStoreKvQ8 and kv_append_s_q8 quantize bit-identically to the host cache" {
    // The store kernels use div.rn + cvt.rni (ties to even) to match the host
    // packQ80 exactly: a row quantized on the device must equal the same row
    // quantized by the host KvCache byte for byte (the offload-split /
    // migrate-promote rule).
    const gpa = std.testing.allocator;
    const be = try test_device.cudaBackend(gpa);
    defer be.deinit();
    const kvmod = @import("tp_core").kv_cache;

    const kv_dim = 256;
    const rows = 9;
    var prng = std.Random.DefaultPrng.init(99);
    const rand = prng.random();
    const src = try gpa.alloc(f32, rows * kv_dim);
    defer gpa.free(src);
    for (src) |*x| x.* = rand.floatNorm(f32) * 4.0;
    // Include an all-zero block (d == 0 path) and a denormal-ish tiny block.
    @memset(src[32..64], 0);
    for (src[64..96]) |*x| x.* = rand.floatNorm(f32) * 1e-6;

    var cache = try kvmod.KvCache.init(gpa, 1, rows, kv_dim, .q8_0);
    defer cache.deinit(gpa);
    cache.write(0, src, src);
    cache.commit(rows);
    const expect_bytes = cache.kRowBytes(0, 0, rows);

    const src_d = try be.tensorCreate(src.len * 4);
    const dst_d = try be.tensorCreate(expect_bytes.len);
    defer {
        inline for (.{ src_d, dst_d }) |b| {
            var bb = b;
            be.tensorDestroy(&bb);
        }
    }
    try be.tensorUpload(src_d, std.mem.sliceAsBytes(src));

    // Whole-chunk store (prefill path).
    try be.opStoreKvQ8(dst_d, 0, src_d, 0, rows * kv_dim);
    const got = try gpa.alloc(u8, expect_bytes.len);
    defer gpa.free(got);
    try be.tensorDownload(dst_d, got);
    try std.testing.expectEqualSlices(u8, expect_bytes, got);

    // Graph append (decode path): re-quantize row 5 in place via g_state pos0.
    try be.tensorUpload(dst_d, got); // rewind not needed; row 5 overwritten below
    try be.setDecodeState(0, 5);
    const row_d = dbOffset(src_d, 5 * kv_dim * 4);
    try be.opKvAppendS(dst_d, row_d, kv_dim, kv_dim, 0, .q8_0);
    try be.tensorDownload(dst_d, got);
    try std.testing.expectEqualSlices(u8, expect_bytes, got);
}

// Gated on a CUDA device: the sliding-window path of attn_split_h256
// (Gemma 3 local layers). Exercises kv_start > 0, query t attends only the
// last `window` keys, which short generations (context < window) never hit.
test "attn decode sliding window matches CPU reference" {
    const gpa = std.testing.allocator;
    const be = try test_device.cudaBackend(gpa);
    defer be.deinit();

    const heads = 4;
    const kv_heads = 2;
    const hd = 256;
    const seq_q = 40;
    const kv_len0 = 60; // committed prefix; query t sees absolute position kv_len0+t
    const window = 24;
    const kv_total = kv_len0 + seq_q;
    const nsp = 8;
    var prng = std.Random.DefaultPrng.init(7);
    const rand = prng.random();

    const q = try gpa.alloc(f32, seq_q * heads * hd);
    defer gpa.free(q);
    const k = try gpa.alloc(f32, kv_total * kv_heads * hd);
    defer gpa.free(k);
    const v = try gpa.alloc(f32, kv_total * kv_heads * hd);
    defer gpa.free(v);
    for (q) |*x| x.* = rand.floatNorm(f32) * 0.3;
    for (k) |*x| x.* = rand.floatNorm(f32) * 0.3;
    for (v) |*x| x.* = rand.floatNorm(f32);
    const scale = 1.0 / @sqrt(@as(f32, hd));

    // CPU sliding-window causal reference: query t attends [kv_start, klen),
    // kv_start = max(0, klen - window).
    const ref = try gpa.alloc(f32, seq_q * heads * hd);
    defer gpa.free(ref);
    const scores = try gpa.alloc(f32, kv_total);
    defer gpa.free(scores);
    for (0..seq_q) |t| {
        const klen = kv_len0 + t + 1;
        const kv_start = if (klen > window) klen - window else 0;
        for (0..heads) |h| {
            const kvh = h / (heads / kv_heads);
            var mx: f32 = -std.math.inf(f32);
            for (kv_start..klen) |j| {
                var sacc: f32 = 0;
                for (0..hd) |c| sacc += q[(t * heads + h) * hd + c] * k[(j * kv_heads + kvh) * hd + c];
                scores[j] = sacc * scale;
                mx = @max(mx, scores[j]);
            }
            var den: f32 = 0;
            for (kv_start..klen) |j| {
                scores[j] = @exp(scores[j] - mx);
                den += scores[j];
            }
            for (0..hd) |c| {
                var acc: f32 = 0;
                for (kv_start..klen) |j| acc += scores[j] * v[(j * kv_heads + kvh) * hd + c];
                ref[(t * heads + h) * hd + c] = acc / den;
            }
        }
    }

    const q_d = try be.tensorCreate(q.len * 4);
    const k_d = try be.tensorCreate(k.len * 4);
    const v_d = try be.tensorCreate(v.len * 4);
    const o_d = try be.tensorCreate(q.len * 4);
    const s_d = try be.tensorCreate(seq_q * heads * nsp * (hd + 4) * 4);
    defer {
        inline for (.{ q_d, k_d, v_d, o_d, s_d }) |b| {
            var bb = b;
            be.tensorDestroy(&bb);
        }
    }
    try be.tensorUpload(q_d, std.mem.sliceAsBytes(q));
    try be.tensorUpload(k_d, std.mem.sliceAsBytes(k));
    try be.tensorUpload(v_d, std.mem.sliceAsBytes(v));
    try be.opAttnDecode(q_d, k_d, v_d, o_d, s_d, kv_len0 + 1, seq_q, heads, kv_heads, hd, nsp, scale, window, 0, false, .f32);
    const got = try gpa.alloc(f32, q.len);
    defer gpa.free(got);
    try be.tensorDownload(o_d, std.mem.sliceAsBytes(got));
    var worst: f32 = 0;
    for (ref, got) |e, a| worst = @max(worst, @abs(e - a));
    try std.testing.expect(worst <= 2e-3);

    // Ring-buffer path: store key/value for absolute position j at row j%ring
    // (gemma local layers). ring = window + seq_q guarantees no needed key is
    // aliased across the seq_q queries, so the output must match the same ref.
    const ring = window + seq_q;
    const k_ring = try gpa.alloc(f32, ring * kv_heads * hd);
    defer gpa.free(k_ring);
    const v_ring = try gpa.alloc(f32, ring * kv_heads * hd);
    defer gpa.free(v_ring);
    for (0..kv_total) |j| {
        const src = (j * kv_heads) * hd;
        const dst = ((j % ring) * kv_heads) * hd;
        @memcpy(k_ring[dst..][0 .. kv_heads * hd], k[src..][0 .. kv_heads * hd]);
        @memcpy(v_ring[dst..][0 .. kv_heads * hd], v[src..][0 .. kv_heads * hd]);
    }
    const kr_d = try be.tensorCreate(k_ring.len * 4);
    const vr_d = try be.tensorCreate(v_ring.len * 4);
    defer {
        inline for (.{ kr_d, vr_d }) |b| {
            var bb = b;
            be.tensorDestroy(&bb);
        }
    }
    try be.tensorUpload(kr_d, std.mem.sliceAsBytes(k_ring));
    try be.tensorUpload(vr_d, std.mem.sliceAsBytes(v_ring));
    try be.opAttnDecode(q_d, kr_d, vr_d, o_d, s_d, kv_len0 + 1, seq_q, heads, kv_heads, hd, nsp, scale, window, ring, false, .f32);
    try be.tensorDownload(o_d, std.mem.sliceAsBytes(got));
    var worst_ring: f32 = 0;
    for (ref, got) |e, a| worst_ring = @max(worst_ring, @abs(e - a));
    try std.testing.expect(worst_ring <= 2e-3);
}

// Gated on a CUDA device: hd=128 ring addressing (Muse Glimmer local layers
// and qwen-style sliding-window caches) across every KV format. The ring
// modulus rides in the high half of u5; this exercises it when keys wrap.
test "attn decode hd128 ring matches linear reference" {
    const gpa = std.testing.allocator;
    const be = try test_device.cudaBackend(gpa);
    defer be.deinit();
    const kvmod = @import("tp_core").kv_cache;

    const heads = 4;
    const kv_heads = 2;
    const hd = 128;
    const seq_q = 40;
    const kv_len0 = 60; // committed prefix; query t sees absolute position kv_len0+t
    const window = 24;
    const ring = window + seq_q;
    const kv_total = kv_len0 + seq_q;
    const kv_dim = kv_heads * hd;
    const nsp = 8;
    const scale = 1.0 / @sqrt(@as(f32, hd));
    var prng = std.Random.DefaultPrng.init(41);
    const rand = prng.random();

    const q = try gpa.alloc(f32, seq_q * heads * hd);
    defer gpa.free(q);
    const k_raw = try gpa.alloc(f32, kv_total * kv_dim);
    defer gpa.free(k_raw);
    const v_raw = try gpa.alloc(f32, kv_total * kv_dim);
    defer gpa.free(v_raw);
    for (q) |*x| x.* = rand.floatNorm(f32) * 0.3;
    for (k_raw) |*x| x.* = rand.floatNorm(f32) * 0.3;
    for (v_raw) |*x| x.* = rand.floatNorm(f32);

    inline for (.{ .f32, .f16, .q8_0 }) |fmt| {
        var cache = try kvmod.KvCache.init(gpa, 1, kv_total, kv_dim, fmt);
        defer cache.deinit(gpa);
        cache.write(0, k_raw, v_raw);
        cache.commit(kv_total);
        const k = cache.kView(0, 0);
        const v = cache.vView(0, 0);

        // CPU sliding-window causal reference over the cache's dequantized rows.
        const ref = try gpa.alloc(f32, seq_q * heads * hd);
        defer gpa.free(ref);
        const scores = try gpa.alloc(f32, kv_total);
        defer gpa.free(scores);
        for (0..seq_q) |t| {
            const klen = kv_len0 + t + 1;
            const kv_start = if (klen > window) klen - window else 0;
            for (0..heads) |h| {
                const kvh = h / (heads / kv_heads);
                var mx: f32 = -std.math.inf(f32);
                for (kv_start..klen) |j| {
                    var sacc: f32 = 0;
                    for (0..hd) |c| sacc += q[(t * heads + h) * hd + c] * k[j * kv_dim + kvh * hd + c];
                    scores[j] = sacc * scale;
                    mx = @max(mx, scores[j]);
                }
                var den: f32 = 0;
                for (kv_start..klen) |j| {
                    scores[j] = @exp(scores[j] - mx);
                    den += scores[j];
                }
                for (0..hd) |c| {
                    var acc: f32 = 0;
                    for (kv_start..klen) |j| acc += scores[j] * v[j * kv_dim + kvh * hd + c];
                    ref[(t * heads + h) * hd + c] = acc / den;
                }
            }
        }

        // Ring layout: absolute position j at slot j % ring, same bytes the
        // device cache stores.
        const row_bytes = cache.kRowBytes(0, 0, 1).len;
        const k_ring = try gpa.alloc(u8, ring * row_bytes);
        defer gpa.free(k_ring);
        const v_ring = try gpa.alloc(u8, ring * row_bytes);
        defer gpa.free(v_ring);
        for (0..kv_total) |j| {
            const dst = (j % ring) * row_bytes;
            @memcpy(k_ring[dst..][0..row_bytes], cache.kRowBytes(0, j, 1));
            @memcpy(v_ring[dst..][0..row_bytes], cache.vRowBytes(0, j, 1));
        }

        const q_d = try be.tensorCreate(q.len * 4);
        const k_d = try be.tensorCreate(k_ring.len);
        const v_d = try be.tensorCreate(v_ring.len);
        const o_d = try be.tensorCreate(q.len * 4);
        const s_d = try be.tensorCreate(seq_q * heads * nsp * (hd + 4) * 4);
        defer {
            inline for (.{ q_d, k_d, v_d, o_d, s_d }) |b| {
                var bb = b;
                be.tensorDestroy(&bb);
            }
        }
        try be.tensorUpload(q_d, std.mem.sliceAsBytes(q));
        try be.tensorUpload(k_d, k_ring);
        try be.tensorUpload(v_d, v_ring);
        try be.opAttnDecode(q_d, k_d, v_d, o_d, s_d, kv_len0 + 1, seq_q, heads, kv_heads, hd, nsp, scale, window, ring, false, fmt);
        const got = try gpa.alloc(f32, q.len);
        defer gpa.free(got);
        try be.tensorDownload(o_d, std.mem.sliceAsBytes(got));
        var worst: f32 = 0;
        for (ref, got) |e, a| worst = @max(worst, @abs(e - a));
        if (worst > 5e-3) {
            std.debug.print("hd128 ring {t}: worst abs err {d}\n", .{ fmt, worst });
            return error.TestExpectedApproxEqAbs;
        }
    }
}

// Gated on a CUDA device: the bidirectional image-block path of the batched
// attn_split kernels (bidir=1). Every query attends the WHOLE batch forward
// (kv_end = kv_total) while the sliding-window lower bound still tracks each
// query's own position, the mask Gemma image tokens use. Covers hd=256 (local,
// window + ring) and hd=512 (global, window 0).
test "attn decode bidirectional image block matches CPU reference" {
    const gpa = std.testing.allocator;
    const be = try test_device.cudaBackend(gpa);
    defer be.deinit();

    const heads = 4;
    const kv_heads = 2;
    const nsp = 8;
    inline for (.{ 256, 512 }) |hd| {
        // hd=256 mimics a Gemma LOCAL layer (windowed + ring); hd=512 a GLOBAL
        // layer (window 0, no ring). The image block is the whole seq_q batch.
        const window: usize = if (hd == 256) 24 else 0;
        const seq_q = 40;
        const kv_len0 = 60; // committed text prefix; the block starts here
        const kv_total = kv_len0 + seq_q;
        var prng = std.Random.DefaultPrng.init(101 + hd);
        const rand = prng.random();

        const q = try gpa.alloc(f32, seq_q * heads * hd);
        defer gpa.free(q);
        const k = try gpa.alloc(f32, kv_total * kv_heads * hd);
        defer gpa.free(k);
        const v = try gpa.alloc(f32, kv_total * kv_heads * hd);
        defer gpa.free(v);
        for (q) |*x| x.* = rand.floatNorm(f32) * 0.3;
        for (k) |*x| x.* = rand.floatNorm(f32) * 0.3;
        for (v) |*x| x.* = rand.floatNorm(f32);
        const scale = 1.0 / @sqrt(@as(f32, hd));

        // Bidirectional reference: query t attends [kv_start, kv_total), the
        // whole sequence FORWARD, with kv_start windowed off its OWN causal
        // position (max(0, klen - window)), not the extended end.
        const ref = try gpa.alloc(f32, seq_q * heads * hd);
        defer gpa.free(ref);
        const scores = try gpa.alloc(f32, kv_total);
        defer gpa.free(scores);
        for (0..seq_q) |t| {
            const klen = kv_len0 + t + 1; // this query's causal position + 1
            const kv_start = if (window != 0 and klen > window) klen - window else 0;
            for (0..heads) |h| {
                const kvh = h / (heads / kv_heads);
                var mx: f32 = -std.math.inf(f32);
                for (kv_start..kv_total) |j| {
                    var sacc: f32 = 0;
                    for (0..hd) |c| sacc += q[(t * heads + h) * hd + c] * k[(j * kv_heads + kvh) * hd + c];
                    scores[j] = sacc * scale;
                    mx = @max(mx, scores[j]);
                }
                var den: f32 = 0;
                for (kv_start..kv_total) |j| {
                    scores[j] = @exp(scores[j] - mx);
                    den += scores[j];
                }
                for (0..hd) |c| {
                    var acc: f32 = 0;
                    for (kv_start..kv_total) |j| acc += scores[j] * v[(j * kv_heads + kvh) * hd + c];
                    ref[(t * heads + h) * hd + c] = acc / den;
                }
            }
        }

        const q_d = try be.tensorCreate(q.len * 4);
        const k_d = try be.tensorCreate(k.len * 4);
        const v_d = try be.tensorCreate(v.len * 4);
        const o_d = try be.tensorCreate(q.len * 4);
        const s_d = try be.tensorCreate(seq_q * heads * nsp * (hd + 4) * 4);
        defer {
            inline for (.{ q_d, k_d, v_d, o_d, s_d }) |b| {
                var bb = b;
                be.tensorDestroy(&bb);
            }
        }
        try be.tensorUpload(q_d, std.mem.sliceAsBytes(q));
        try be.tensorUpload(k_d, std.mem.sliceAsBytes(k));
        try be.tensorUpload(v_d, std.mem.sliceAsBytes(v));
        // bidir=true, linear KV (ring=0): the image block is one un-chunked pass.
        try be.opAttnDecode(q_d, k_d, v_d, o_d, s_d, kv_len0 + 1, seq_q, heads, kv_heads, hd, nsp, scale, window, 0, true, .f32);
        const got = try gpa.alloc(f32, q.len);
        defer gpa.free(got);
        try be.tensorDownload(o_d, std.mem.sliceAsBytes(got));
        var worst: f32 = 0;
        for (ref, got) |e, a| worst = @max(worst, @abs(e - a));
        if (worst > 2e-3) {
            std.debug.print("bidir hd={d}: worst abs err {d}\n", .{ hd, worst });
            return error.TestExpectedApproxEqAbs;
        }
    }
}

// Gated on a CUDA device: rope_imrope_pos with DIFFERING (t, h, w)
// positions per row against a CPU port of ggml's imrope rule.
test "rope_imrope_pos matches CPU reference" {
    const gpa = std.testing.allocator;
    const be = try test_device.cudaBackend(gpa);
    defer be.deinit();

    const rows = 3;
    const heads = 2;
    const hd = 256;
    const half = 32; // rope_dim 64
    const sections = [3]u32{ 11, 11, 10 };
    const cap = 64;
    var prng = std.Random.DefaultPrng.init(4);
    const rand = prng.random();

    // freqs table [cap][half] cos | sin, theta base 1e7.
    var fp: [2 * cap * half]f32 = undefined;
    for (0..cap) |pp| {
        for (0..half) |i| {
            const theta = @as(f64, @floatFromInt(pp)) * std.math.pow(f64, 1e7, -2.0 * @as(f64, @floatFromInt(i)) / 64.0);
            fp[pp * half + i] = @floatCast(@cos(theta));
            fp[cap * half + pp * half + i] = @floatCast(@sin(theta));
        }
    }
    const pos3s = [rows * 3]u32{ 5, 5, 5, 5, 6, 9, 5, 7, 5 };
    var x: [rows * heads * hd]f32 = undefined;
    for (&x) |*v| v.* = rand.floatNorm(f32);

    // CPU reference.
    var ref = x;
    for (0..rows) |r| {
        for (0..heads) |h| {
            const base = (r * heads + h) * hd;
            for (0..half) |pair| {
                var ch: usize = 0;
                if (pair % 3 == 1 and pair < 3 * sections[1]) {
                    ch = 1;
                } else if (pair % 3 == 2 and pair < 3 * sections[2]) {
                    ch = 2;
                }
                const pp = pos3s[r * 3 + ch];
                const c = fp[pp * half + pair];
                const sn = fp[cap * half + pp * half + pair];
                const lo = ref[base + pair];
                const hi = ref[base + half + pair];
                ref[base + pair] = lo * c - hi * sn;
                ref[base + half + pair] = hi * c + lo * sn;
            }
        }
    }

    const x_d = try be.tensorCreate(x.len * 4);
    const p_d = try be.tensorCreate(pos3s.len * 4);
    const f_d = try be.tensorCreate(fp.len * 4);
    defer {
        inline for (.{ x_d, p_d, f_d }) |b| {
            var bb = b;
            be.tensorDestroy(&bb);
        }
    }
    try be.tensorUpload(x_d, std.mem.sliceAsBytes(&x));
    try be.tensorUpload(p_d, std.mem.sliceAsBytes(&pos3s));
    try be.tensorUpload(f_d, std.mem.sliceAsBytes(&fp));
    try be.opRopeImropePos(x_d, p_d, f_d, rows, heads, half, cap * half, sections, hd);
    var got: [rows * heads * hd]f32 = undefined;
    try be.tensorDownload(x_d, std.mem.sliceAsBytes(&got));
    for (ref, got, 0..) |e, a, i| {
        std.testing.expectApproxEqAbs(e, a, 1e-5) catch |err| {
            std.debug.print("elem {d} (row {d} head {d} dim {d}): want {d} got {d}\n", .{ i, i / (heads * hd), (i / hd) % heads, i % hd, e, a });
            return err;
        };
    }
}

// Gated on a CUDA device: gemv_fp8n against a CPU LUT reference, including
// the n < 4 predicated-store tail.
test "gemv_fp8n matches CPU reference" {
    const gpa = std.testing.allocator;
    const be = try test_device.cudaBackend(gpa);
    defer be.deinit();

    const rows = 48;
    const cols = 256; // multiple of 8
    const n = 3;
    var prng = std.Random.DefaultPrng.init(999);
    const rand = prng.random();

    const w = try gpa.alloc(u8, rows * cols);
    defer gpa.free(w);
    rand.bytes(w);
    for (w) |*wb| {
        if (wb.* & 0x7F == 0x7F) wb.* = 0; // e4m3 NaN encodings
    }
    const x = try gpa.alloc(f32, 4 * cols);
    defer gpa.free(x);
    for (x) |*xi| xi.* = rand.float(f32) * 2.0 - 1.0;

    const x_d = try be.tensorCreate(4 * cols * 4);
    const y_d = try be.tensorCreate(4 * rows * 4);
    defer {
        var xd = x_d;
        var yd = y_d;
        be.tensorDestroy(&xd);
        be.tensorDestroy(&yd);
    }
    try be.tensorUpload(x_d, std.mem.sliceAsBytes(x));
    const y = try gpa.alloc(f32, 4 * rows);
    defer gpa.free(y);
    @memset(y, -777.0);
    try be.tensorUpload(y_d, std.mem.sliceAsBytes(y));

    const scale: f32 = 0.25;
    try be.opGemvFp8N(y_d, x_d, w, scale, rows, cols, n);
    try be.tensorDownload(y_d, std.mem.sliceAsBytes(y));

    for (0..n) |i| {
        for (0..rows) |r| {
            var acc: f32 = 0;
            for (0..cols) |c| acc += dtypes.f8_e4m3_to_f32_table[w[r * cols + c]] * x[i * cols + c];
            try std.testing.expectApproxEqAbs(acc * scale, y[i * rows + r], 1e-2);
        }
    }
    for (0..rows) |r| try std.testing.expectEqual(@as(f32, -777.0), y[3 * rows + r]);
}

// Gated on a CUDA device: gemv_bf16n against a CPU reference, including the
// n < 4 predicated-store tail (untouched output rows must stay untouched).
test "gemv_bf16n matches CPU reference" {
    const gpa = std.testing.allocator;
    const be = try test_device.cudaBackend(gpa);
    defer be.deinit();

    const rows = 64;
    const cols = 128;
    const n = 3;
    var prng = std.Random.DefaultPrng.init(12345);
    const rand = prng.random();

    // bf16 weights with exactly-representable values via f32 truncation.
    const w = try gpa.alloc(u16, rows * cols);
    defer gpa.free(w);
    const w_f32 = try gpa.alloc(f32, rows * cols);
    defer gpa.free(w_f32);
    for (w, w_f32) |*wi, *wf| {
        const v = rand.float(f32) * 2.0 - 1.0;
        wi.* = @truncate(@as(u32, @bitCast(v)) >> 16);
        wf.* = @bitCast(@as(u32, wi.*) << 16);
    }
    const x = try gpa.alloc(f32, 4 * cols); // 4 rows of backing store, n=3 live
    defer gpa.free(x);
    for (x) |*xi| xi.* = rand.float(f32) * 2.0 - 1.0;

    const x_d = try be.tensorCreate(4 * cols * 4);
    const y_d = try be.tensorCreate(4 * rows * 4);
    defer {
        var xd = x_d;
        var yd = y_d;
        be.tensorDestroy(&xd);
        be.tensorDestroy(&yd);
    }
    try be.tensorUpload(x_d, std.mem.sliceAsBytes(x));
    // Poison y so the predicated-off 4th row is provably untouched.
    const y = try gpa.alloc(f32, 4 * rows);
    defer gpa.free(y);
    @memset(y, -777.0);
    try be.tensorUpload(y_d, std.mem.sliceAsBytes(y));

    const scale: f32 = 0.5;
    try be.opGemvBf16N(y_d, x_d, std.mem.sliceAsBytes(w), scale, rows, cols, n);
    try be.tensorDownload(y_d, std.mem.sliceAsBytes(y));

    for (0..n) |i| {
        for (0..rows) |r| {
            var acc: f32 = 0;
            for (0..cols) |c| acc += w_f32[r * cols + c] * x[i * cols + c];
            try std.testing.expectApproxEqAbs(acc * scale, y[i * rows + r], 1e-3);
        }
    }
    for (0..rows) |r| try std.testing.expectEqual(@as(f32, -777.0), y[3 * rows + r]);
}

// Gated on a CUDA device: rope_half_pos against the CPU per-row-position
// reference (out-of-order, repeated positions).
test "rope_half_pos matches CPU reference" {
    const gpa = std.testing.allocator;
    const ops = @import("tp_ops");
    const be = try test_device.cudaBackend(gpa);
    defer be.deinit();

    const n_heads = 2;
    const half = 8;
    const head_dim = 2 * half;
    const positions = [_]usize{ 5, 0, 9, 5 };
    const rows = positions.len;

    var prng = std.Random.DefaultPrng.init(77);
    const rand = prng.random();
    const x = try gpa.alloc(f32, rows * n_heads * head_dim);
    defer gpa.free(x);
    for (x) |*xi| xi.* = rand.float(f32) * 2.0 - 1.0;
    const expected = try gpa.alloc(f32, x.len);
    defer gpa.free(expected);
    @memcpy(expected, x);

    var freqs = try ops.rope.rotateHalfFreqs(gpa, 10, head_dim, 5e6);
    defer freqs.deinit(gpa);
    ops.rope.applyRotateHalfPos(expected, freqs, &positions, n_heads, head_dim);

    const fp = try gpa.alloc(f32, 2 * 10 * half);
    defer gpa.free(fp);
    @memcpy(fp[0 .. 10 * half], freqs.cos);
    @memcpy(fp[10 * half ..], freqs.sin);
    var pos32: [rows]u32 = undefined;
    for (positions, 0..) |p, i| pos32[i] = @intCast(p);

    var x_d = try be.tensorCreate(x.len * 4);
    defer be.tensorDestroy(&x_d);
    var pos_d = try be.tensorCreate(rows * 4);
    defer be.tensorDestroy(&pos_d);
    var f_d = try be.tensorCreate(fp.len * 4);
    defer be.tensorDestroy(&f_d);
    try be.tensorUpload(x_d, std.mem.sliceAsBytes(x));
    try be.tensorUpload(pos_d, std.mem.sliceAsBytes(&pos32));
    try be.tensorUpload(f_d, std.mem.sliceAsBytes(fp));

    try be.opRopeHalfPos(x_d, pos_d, f_d, rows, n_heads, half, 10 * half);
    try be.tensorDownload(x_d, std.mem.sliceAsBytes(x));
    for (expected, x) |e, a| try std.testing.expectApproxEqAbs(e, a, 1e-5);
}

// Gated on a CUDA device: attn_split_tree + attn_merge against the CPU
// tree-attention reference, branching tree, GQA, prefix + ancestor rows in
// one K/V buffer with the batch rows at tree_base.
test "tree flash-decode attention matches CPU reference" {
    const gpa = std.testing.allocator;
    const ops = @import("tp_ops");
    const be = try test_device.cudaBackend(gpa);
    defer be.deinit();

    const n_heads = 4;
    const kv_heads = 2;
    const hd = 128;
    const kv_dim = kv_heads * hd;
    const q_dim = n_heads * hd;
    const prefix_len = 10;
    const tree_base = 16;
    const parents = [_]u32{ 0, 0, 1, 1, 0 }; // root, two children, two grandchildren under node 1
    const n = parents.len;
    const nsplit = 4;
    const scale: f32 = 1.0 / 8.0;

    var prng = std.Random.DefaultPrng.init(4242);
    const rand = prng.random();
    const q = try gpa.alloc(f32, n * q_dim);
    defer gpa.free(q);
    const k = try gpa.alloc(f32, (tree_base + n) * kv_dim);
    defer gpa.free(k);
    const v = try gpa.alloc(f32, (tree_base + n) * kv_dim);
    defer gpa.free(v);
    for (q) |*e| e.* = rand.float(f32) * 2.0 - 1.0;
    for (k) |*e| e.* = rand.float(f32) * 2.0 - 1.0;
    for (v) |*e| e.* = rand.float(f32) * 2.0 - 1.0;

    const expected = try gpa.alloc(f32, n * q_dim);
    defer gpa.free(expected);
    try ops.attention.attentionTree(
        gpa,
        expected,
        q,
        k[0 .. prefix_len * kv_dim],
        v[0 .. prefix_len * kv_dim],
        k[tree_base * kv_dim ..],
        v[tree_base * kv_dim ..],
        &parents,
        .{ .n_heads = n_heads, .n_kv_heads = kv_heads, .head_dim = hd, .scale = scale },
    );

    // Meta table: [kv_len, anc_0..] per query, stride n+1, at the scratch tail.
    const meta_off = n * n_heads * nsplit * (hd + 4);
    var meta: [n * (n + 1)]u32 = @splat(0);
    var depth: [n]usize = undefined;
    depth[0] = 0;
    for (parents[1..], 1..) |p, i| depth[i] = depth[p] + 1;
    for (0..n) |i| {
        meta[i * (n + 1)] = @intCast(prefix_len + depth[i] + 1);
        var j: u32 = @intCast(i);
        var d = depth[i];
        while (true) {
            meta[i * (n + 1) + 1 + d] = j;
            if (j == 0) break;
            j = parents[j];
            d -= 1;
        }
    }

    var q_d = try be.tensorCreate(q.len * 4);
    defer be.tensorDestroy(&q_d);
    var k_d = try be.tensorCreate(k.len * 4);
    defer be.tensorDestroy(&k_d);
    var v_d = try be.tensorCreate(v.len * 4);
    defer be.tensorDestroy(&v_d);
    var out_d = try be.tensorCreate(n * q_dim * 4);
    defer be.tensorDestroy(&out_d);
    var scratch_d = try be.tensorCreate((meta_off + meta.len) * 4);
    defer be.tensorDestroy(&scratch_d);
    try be.tensorUpload(q_d, std.mem.sliceAsBytes(q));
    try be.tensorUpload(k_d, std.mem.sliceAsBytes(k));
    try be.tensorUpload(v_d, std.mem.sliceAsBytes(v));
    const meta_dst: DeviceBuffer = .{
        .buf = @fromBackingInt(@intCast(@backingInt(scratch_d.buf) + meta_off * 4)),
        .mem = scratch_d.mem,
        .size = meta.len * 4,
    };
    try be.tensorUpload(meta_dst, std.mem.sliceAsBytes(&meta));

    try be.opAttnDecodeTree(q_d, k_d, v_d, out_d, scratch_d, prefix_len, tree_base, n, n_heads, kv_heads, hd, nsplit, scale);
    const out = try gpa.alloc(f32, n * q_dim);
    defer gpa.free(out);
    try be.tensorDownload(out_d, std.mem.sliceAsBytes(out));
    for (expected, out) |e, a| try std.testing.expectApproxEqAbs(e, a, 2e-4);
}

test "two backends share one device copy of a checkpoint weight, which outlives its uploader" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const filemap = @import("tp_core").filemap;
    const a = try test_device.cudaBackend(gpa);
    var a_live = true;
    defer if (a_live) a.deinit();
    const b = try test_device.cudaBackend(gpa);
    defer b.deinit();
    const g = a.ctx.vmm_granularity;
    if (g == 0) return error.SkipZigTest;
    // Only a weight that pins is published; an LLM backend pins everything.
    a.pinAllWeights();
    b.pinAllWeights();

    // Two engines' images of one checkpoint, as two readers would map it.
    const body = try gpa.alloc(u8, 3 * g + 4096);
    defer gpa.free(body);
    for (body, 0..) |*v, i| v.* = @truncate(i *% 2654435761 >> 7);
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "w.safetensors", .data = body });
    var maps: [2]filemap.Mapping = undefined;
    for (&maps) |*m| {
        const f = try tmp.dir.openFile(io, "w.safetensors", .{});
        defer f.close(io);
        m.* = try filemap.map(f.handle, body.len);
        file_origin.registerFile(m.*, f, io);
    }
    defer for (maps) |m| {
        file_origin.unregister(m);
        filemap.unmap(m);
    };
    const w_a = maps[0][4096..];
    const w_b = maps[1][4096..];

    const twice0 = shared_weights.doubleCounted();
    const entries0 = shared_weights.table.entries.items.len;
    a.bindThread();
    const used_a = a.ctx.device_used;
    const da = try a.cachedWeight(w_a);
    try std.testing.expectEqual(used_a + w_a.len, a.ctx.device_used);
    b.bindThread();
    const used_b = b.ctx.device_used;
    const db = try b.cachedWeight(w_b);
    errdefer std.debug.print("a {x} b {x} twice {d}->{d}\n", .{ da.ptr(), db.ptr(), twice0, shared_weights.doubleCounted() });
    try std.testing.expectEqual(da.ptr(), db.ptr());
    try std.testing.expectEqual(used_b + w_b.len, b.ctx.device_used);
    try std.testing.expectEqual(twice0 + w_a.len, shared_weights.doubleCounted());

    // Destroying the uploader's context must leave the buffer readable from b.
    a.bindThread();
    a.deinit();
    a_live = false;
    b.bindThread();
    try std.testing.expectEqual(twice0, shared_weights.doubleCounted());
    const got = try gpa.alloc(u8, w_b.len);
    defer gpa.free(got);
    try b.tensorDownload(db, got);
    try std.testing.expect(std.mem.eql(u8, got, w_b));

    // The last holder frees it.
    b.evictWeights();
    try std.testing.expectEqual(used_b, b.ctx.device_used);
    try std.testing.expectEqual(entries0, shared_weights.table.entries.items.len);
}
