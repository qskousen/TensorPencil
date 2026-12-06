//! Autoregressive generation loop: one full-sequence prefill into the KV
//! cache, then seq-1 decode steps.

const std = @import("std");
const build_options = @import("build_options");
const qwen3 = @import("../models/qwen3.zig");
const test_gate = @import("../test_gate.zig");
const tokenizer_mod = @import("tp_core").tokenizer;
const ops = @import("tp_ops");
const chat = @import("chat.zig");

/// Debug-only environment reads, for diagnosing a divergence between two
/// callers of this loop. POSIX-only by design; on Windows they read as unset
/// so the diagnostic simply does not arm.
fn debugEnvUint(name: [*:0]const u8) usize {
    const v = std.c.getenv(name) orelse return 0;
    return std.fmt.parseInt(usize, std.mem.span(v), 10) catch 0;
}

/// TP_DUMP_LOGITS=N: print the top-8 raw logits (pre-penalty, pre-sampler) for
/// the first N decode steps. Two callers that build the same prompt must reach
/// the same logits here; when they do not, this is where it shows.
fn dumpTopLogits(step: usize, logits: []const f32, tok: *const Tokenizer, gpa: std.mem.Allocator) void {
    var top: [8]sample.Candidate = undefined;
    const sel = sample.topK(logits, &top);
    std.debug.print("[logits] step {d}:", .{step});
    for (sel) |c| {
        const piece = tok.decodeAlloc(gpa, &.{c.id}) catch "";
        defer if (piece.len > 0) gpa.free(piece);
        std.debug.print(" {d}({s})={d:.4}", .{ c.id, piece, c.logit });
    }
    std.debug.print("\n", .{});
}
const sample = @import("tp_core").sample;
const spec = @import("spec.zig");
const kv_cache_mod = @import("tp_core").kv_cache;
const bnd = @import("tp_runtime").boundary;

const Tokenizer = tokenizer_mod.Tokenizer;
const KvCache = kv_cache_mod.KvCache;

pub const Capacity = kv_cache_mod.Capacity;

pub const Options = struct {
    max_new_tokens: usize = 256,
    /// Context-window ceiling. The KV cache's growth limit is
    /// min(max_context, prompt + max_new_tokens) for one-shot prompts and
    /// max_context for chat sessions; only a small initial slice is
    /// committed up front (see capacityPlanFor / kv_cache.Capacity).
    max_context: usize = 4096,
    sampling: sample.Params = .{},
    /// RNG seed for sampling THIS generate call (irrelevant when temperature
    /// = 0). The sampler is constructed fresh per call, so a multi-turn
    /// driver must supply a fresh seed each turn (see sample.SeedSeq) or
    /// every turn replays the same RNG stream, a repeated prompt would then
    /// reproduce the identical "random" response.
    seed: u64 = 0,
    /// Speculative decoding: max drafted tokens per verify forward
    /// (0 = off). Requires a backend stepper with stepAll + truncate.
    spec_k: usize = 0,
    /// Tree drafting: total tree size per verify forward,
    /// the root (pending token) plus up to tree_nodes-1 drafted branch nodes
    /// (0 = chain drafting). Greedy-only in v1; requires a drafter exposing
    /// proposeTree and a stepper exposing stepAllTree + commitTreePath
    /// (error.TreeUnsupported otherwise).
    tree_nodes: usize = 0,
    /// When set, speculative decoding accumulates draft/accept counts here.
    spec_stats: ?*spec.Stats = null,
    /// Cooperative cancellation: checked before each decode step; when it
    /// reads true, generation stops and returns the tokens produced so far
    /// (a clean stop, not an error). Lets a UI interrupt a long reply.
    cancel: ?*std.atomic.Value(bool) = null,
    /// Optional pause gate, consulted before each decode step (the same boundary
    /// as `cancel`). While paused the loop parks here, holding the KV cache and
    /// resident weights, until unpaused. See `ops/pause.zig`.
    pause: ?*ops.pause.Gate = null,
    /// Set true (when non-null) if the loop stops because the pause gate returned
    /// `.unload`, i.e. an unload-while-paused suspend, distinct from a cancel or
    /// a natural stop. Lets the caller keep the assistant turn OPEN (no
    /// closeAssistant) so a later reload can reprefill `ids` and continue. (Tier 3.)
    suspended_out: ?*bool = null,
    /// KV-cache element storage type (f32 default; f16 halves the footprint,
    /// lossy). Copied onto the Capacity that reaches every model init.
    kv_dtype: kv_cache_mod.KvDtype = .f32,
    /// Optional per-token residency hook. A cross-thread VRAM arbiter (the GUI,
    /// when a diffusion model contends for VRAM) publishes a new device-residency
    /// ceiling to this session's `vram.ControlPoint` from another thread; the
    /// decode loop invokes this at each token boundary so the target is enacted
    /// on the worker's OWN (context-bound) thread instead of raced from the
    /// arbiter thread. null on the CLI / studio (no coordinator).
    residency_poll: ?ResidencyPoll = null,
    /// When set, `generate` records its prefill-vs-decode wall-clock split here.
    timing: ?*Timing = null,
    /// When set, `generate` publishes the SAME split as it accrues, for a UI
    /// that shows a turn's rates while it is still streaming. `timing` is the
    /// final word (written once, on return); this is the running one, read by
    /// another thread. See `Progress`.
    progress: ?*Progress = null,
};

/// Wall-clock split of one `generate` call. A caller that times the whole call
/// and divides by the token count conflates prompt processing with token
/// generation: `generate` prefills the uncached prompt prefix ITSELF, so that
/// forward pass (plus any first-touch device work it triggers, kernel JIT,
/// cuDNN/cuBLASLt plan construction, clock ramp) lands inside the measurement
/// and drags the reported rate down, badly so on a short run. Keep the two
/// apart to report llama.cpp-comparable `pp` (prompt) and `tg` (generation)
/// throughputs.
///
/// `decode_tokens` counts the decode-loop forwards, which is one fewer than the
/// tokens returned by `generate`: the last prefill chunk's logits produce the
/// first token. Left all-zero by the speculative-decoding path, which has no
/// one-forward-per-token loop to attribute.
pub const Timing = struct {
    prefill_tokens: usize = 0,
    prefill_ns: u64 = 0,
    decode_tokens: usize = 0,
    decode_ns: u64 = 0,

    /// Tokens/second over the prompt forward, or null if nothing was prefilled.
    pub fn ppRate(self: Timing) ?f64 {
        if (self.prefill_tokens == 0 or self.prefill_ns == 0) return null;
        return @as(f64, @floatFromInt(self.prefill_tokens)) / (@as(f64, @floatFromInt(self.prefill_ns)) / 1e9);
    }

    /// Tokens/second over the decode loop, or null if it never ran.
    pub fn tgRate(self: Timing) ?f64 {
        if (self.decode_tokens == 0 or self.decode_ns == 0) return null;
        return @as(f64, @floatFromInt(self.decode_tokens)) / (@as(f64, @floatFromInt(self.decode_ns)) / 1e9);
    }

    /// Accumulate another call's split (multi-turn sessions sum their turns).
    pub fn add(self: *Timing, other: Timing) void {
        self.prefill_tokens += other.prefill_tokens;
        self.prefill_ns += other.prefill_ns;
        self.decode_tokens += other.decode_tokens;
        self.decode_ns += other.decode_ns;
    }
};

/// A `Timing` published WHILE the call runs, plus the token count produced so
/// far. `Timing` alone can only be read after `generate` returns, which is
/// exactly when a UI no longer needs it: a chat client wants "24.3 tok/s, 512
/// tokens" as the reply streams. The fields are atomic because the reader is a
/// different thread (the GUI's UI thread) from the writer (its generation
/// worker); they are published independently, so a reader can observe a
/// token count one step ahead of the elapsed time it is divided by, a sub-frame
/// skew on a live counter, not a correctness question.
///
/// `emitted` is the tokens appended to `ids` (what a UI shows as the reply's
/// length); `decode_tokens` stays the decode-loop FORWARD count `Timing`
/// documents, which is one fewer. Left untouched by the speculative-decoding
/// path, for the reason `Timing` gives, so a UI on that path shows a reply's
/// text without a rate rather than a wrong one.
pub const Progress = struct {
    prefill_tokens: std.atomic.Value(usize) = .init(0),
    prefill_ns: std.atomic.Value(u64) = .init(0),
    decode_tokens: std.atomic.Value(usize) = .init(0),
    decode_ns: std.atomic.Value(u64) = .init(0),
    emitted: std.atomic.Value(usize) = .init(0),

    /// Zero every counter. A driver calls this at a turn boundary so a new
    /// turn's live numbers never start from the previous turn's totals.
    pub fn reset(self: *Progress) void {
        self.publish(.{}, 0);
    }

    pub fn publish(self: *Progress, t: Timing, emitted: usize) void {
        self.prefill_tokens.store(t.prefill_tokens, .monotonic);
        self.prefill_ns.store(t.prefill_ns, .monotonic);
        self.decode_tokens.store(t.decode_tokens, .monotonic);
        self.decode_ns.store(t.decode_ns, .monotonic);
        self.emitted.store(emitted, .monotonic);
    }

    /// The split as it stands, plus the tokens produced so far.
    pub fn snapshot(self: *const Progress) struct { timing: Timing, emitted: usize } {
        return .{
            .timing = .{
                .prefill_tokens = self.prefill_tokens.load(.monotonic),
                .prefill_ns = self.prefill_ns.load(.monotonic),
                .decode_tokens = self.decode_tokens.load(.monotonic),
                .decode_ns = self.decode_ns.load(.monotonic),
            },
            .emitted = self.emitted.load(.monotonic),
        };
    }
};

/// Publish the running prefill split, called per prefill batch, so a long
/// prompt's rate climbs into view instead of appearing only once it is done.
fn progPrefill(opts: Options, io: std.Io, tokens: usize, t_pre: i96) void {
    const p = opts.progress orelse return;
    p.publish(.{ .prefill_tokens = tokens, .prefill_ns = @intCast(nowNs(io) - t_pre) }, 0);
}

/// Publish the running decode split, called per emitted token. `steps` is the
/// forward count (one behind `emitted` by construction; see `Timing`).
fn progDecode(opts: Options, io: std.Io, prefill_tokens: usize, prefill_ns: u64, steps: usize, emitted: usize, t_dec: i96) void {
    const p = opts.progress orelse return;
    p.publish(.{
        .prefill_tokens = prefill_tokens,
        .prefill_ns = prefill_ns,
        .decode_tokens = steps,
        .decode_ns = @intCast(nowNs(io) - t_dec),
    }, emitted);
}

/// Monotonic-ish wall clock in nanoseconds, for the Timing split.
fn nowNs(io: std.Io) i96 {
    return std.Io.Clock.real.now(io).nanoseconds;
}

/// A `residency_poll`: `apply(ctx)` enacts any pending residency target on the
/// calling (worker) thread. Typically `ctx` is a session and `apply` is a thunk
/// over `vram.Participant.pollAndApply`.
pub const ResidencyPoll = struct {
    ctx: *anyopaque,
    apply: *const fn (ctx: *anyopaque) void,
};

/// How many prompt tokens to prefill between pause/cancel checkpoints. Prefill
/// was one un-interruptible `model.step` over the whole uncached prefix, so a
/// long prompt couldn't be paused or canceled until the first token decoded.
/// Chunking it lets the gate land mid-prefill. Incremental chunked stepping is
/// token-identical (attention is causal -> a later chunk only reads earlier
/// chunks' committed KV; see gemma3.forwardCached), and the steppers already run
/// the LM head per internal chunk, so per-chunk output here costs nothing beyond
/// what `step` does anyway. 256 bounds cancel latency to a fraction of a second
/// at any realistic prefill throughput.
pub const prefill_gate_chunk: usize = 256;

/// How many prompt tokens to hand a stepper per prefill forward.
///
/// This is the STEPPER's choice, not the engine's. A prefill loop that forces
/// `prefill_gate_chunk` on every arch silently caps each model's own internal chunk:
/// a stepper asking for 512 never sees more than 255 ids, so its knob looks like it
/// "prefers" 256 when it is simply disconnected, and raising that knob alone costs 31%
/// on the matmul bucket (bigger buffers, same work). A stepper that knows what its
/// kernels want declares `prefill_batch`
/// (qwen35_cuda ties it to its own `prefill_chunk` so the two cannot drift); everyone
/// else keeps the old constant and the old behaviour.
pub fn prefillBatchOf(model: anytype) usize {
    return prefillBatchOfType(switch (@typeInfo(@TypeOf(model))) {
        .pointer => |p| p.child,
        else => @TypeOf(model),
    });
}

/// `prefillBatchOf` on the type alone, for tests that need to size a prompt to span
/// several chunks of whatever batch the stepper under test will actually use.
pub fn prefillBatchOfType(comptime M: type) usize {
    return if (comptime @hasDecl(M, "prefill_batch")) M.prefill_batch else prefill_gate_chunk;
}

/// Publishes the engine's cancel flag to `ops.cancel`'s threadlocal token for the
/// duration of prefill, so a stepper can poll it BETWEEN LAYERS and unwind
/// immediately instead of waiting out a whole forward.
///
/// Pause and cancel are deliberately polled at DIFFERENT granularities. Pause
/// parks only at batch boundaries (`checkpoint` in the loops below): `ops/pause.zig`
/// is explicit that parking mid-kernel would strand half-computed state and held
/// locks, so a paused worker waits at most one forward, the accepted cost of a
/// larger batch. Cancel discards its work by definition, so unwinding mid-forward is
/// safe where parking is not, and at a 512-token batch a boundary-only cancel would
/// mean sitting on it for ~0.5 s. A stepper that ignores the token behaves as before.
pub const CancelScope = struct {
    prev: ops.cancel.Token,
    pub fn end(self: CancelScope) void {
        ops.cancel.token = self.prev;
    }
};
pub fn publishCancel(opts: Options) CancelScope {
    const prev = ops.cancel.token;
    ops.cancel.token = opts.cancel;
    return .{ .prev = prev };
}

/// Whether `err` is a stepper's mid-forward cancel unwind. Matched by NAME because
/// only steppers that poll the token can produce `error.Canceled`, and an explicit
/// `switch` arm would fail to typecheck against the error sets of those that cannot.
/// Such an unwind commits nothing, so `model.cached()` still reflects whole batches.
pub fn isCancelUnwind(err: anyerror) bool {
    return std.mem.eql(u8, @errorName(err), "Canceled");
}

pub const StepAction = enum { proceed, stop };

/// A pause/cancel/residency checkpoint shared by the decode loop and the chunked
/// prefill. Poll it at clean boundaries, between decoded tokens and between
/// prefill chunks. Returns `.stop` when generation should end: a cancel, a
/// cancel delivered to a parked (paused) worker, or an unload-while-paused
/// suspend, the last also sets `suspended_out` so the caller keeps the turn
/// OPEN for a reprefill-resume on reload (Tier 3). `.proceed` otherwise (the
/// fast path when neither paused nor canceled). A paused worker BLOCKS here.
pub fn checkpoint(io: std.Io, opts: Options) StepAction {
    if (opts.residency_poll) |rp| rp.apply(rp.ctx); // enact any arbiter-published VRAM target on this thread
    if (opts.cancel) |c| if (c.load(.acquire)) return .stop;
    if (opts.pause) |g| switch (g.checkpoint(io, opts.cancel)) {
        .proceed => {},
        .canceled => return .stop,
        .unload => {
            if (opts.suspended_out) |so| so.* = true;
            return .stop;
        },
    };
    return .proceed;
}

/// KV-cache capacity ceiling for a given prompt; errors when the prompt
/// alone overflows the window.
pub fn capacityFor(opts: Options, prompt_len: usize) !usize {
    if (prompt_len >= opts.max_context) return error.PromptTooLong;
    return @min(opts.max_context, prompt_len + opts.max_new_tokens);
}

/// Dynamic sizing plan for a one-shot prompt: commit only enough rows for
/// the prompt (or the kv_cache.initial_context floor) and grow toward the
/// capacityFor ceiling as generation actually uses it. Backends without
/// growth support treat `.max` as the (old, fixed) capacity.
pub fn capacityPlanFor(opts: Options, prompt_len: usize) !Capacity {
    const max = try capacityFor(opts, prompt_len);
    return .{
        .initial = @min(max, @max(prompt_len + 1, kv_cache_mod.initial_context)),
        .max = max,
        .kv_dtype = opts.kv_dtype,
    };
}

/// Make room for `need` more rows, growing dynamic-capacity models (steppers
/// exposing ensureCapacity). error.ContextFull when the window, or the
/// memory backing its growth, can't cover the rows.
fn ensureRoom(model: anytype, need: usize) !void {
    if (need <= model.remaining()) return;
    const M = switch (@typeInfo(@TypeOf(model))) {
        .pointer => |p| p.child,
        else => @TypeOf(model),
    };
    if (comptime !@hasDecl(M, "ensureCapacity")) return error.ContextFull;
    const before = model.cached() + model.remaining(); // window before growth
    try model.ensureCapacity(model.cached() + need);
    const after = model.cached() + model.remaining();
    if (after != before)
        std.log.info("[ctx] KV window grew {d} -> {d} rows ({d} tokens committed)", .{ before, after, model.cached() });
}

/// Extend `ids` in place until a stop token, the token budget, or a full
/// context window. Decoded bytes stream to `out` (flushed per token, held
/// back until UTF-8-complete) when non-null; the stop token is not appended.
/// Returns the number of tokens generated.
///
/// `model` is a pointer to any backend stepper exposing
///   step(io, ids_new: []const u32, logits: []f32), forward the new tokens
///     at the next cache positions and write last-position vocab logits,
///   cached() usize, committed cache length, and
///   remaining() usize, cache room left.
/// Speculative decoding (opts.spec_k > 0) additionally requires
///   stepAll(io, ids_new, logits), one vocab row per new token, and
///   truncate(new_len), roll the cache back to `new_len` tokens;
/// backends without them return error.SpecUnsupported.
/// Tree drafting (opts.tree_nodes > 0, spec.generateTree) requires
///   stepAllTree(io, tokens, parents, logits), tree-verify forward, and
///   commitTreePath(path), append the accepted root path to the cache;
/// plus a drafter exposing proposeTree (error.TreeUnsupported otherwise).
/// The first step call carries the not-yet-cached prompt suffix (prefill,
/// the whole prompt on turn one, only the new turn's tokens on later turns
/// of a multi-turn session); each later call carries the single sampled
/// token (decode).
pub fn generate(
    model: anytype,
    tok: *const Tokenizer,
    io: std.Io,
    gpa: std.mem.Allocator,
    ids: *std.ArrayList(u32),
    opts: Options,
    out: ?*std.Io.Writer,
) !usize {
    // TP_DUMP_ENTRY: what each caller actually hands the loop. tp-llm matches
    // llama.cpp on gemma4 and the tp-gui session does not, so the difference has
    // to be visible in exactly one of: the ids, the options, or how much KV the
    // caller already committed before getting here.
    if (std.c.getenv("TP_DUMP_ENTRY") != null) {
        var idh: u64 = 0xcbf29ce484222325;
        for (ids.items) |t| idh = (idh ^ t) *% 0x100000001b3;
        const sp = opts.sampling;
        const MH = switch (@typeInfo(@TypeOf(model))) {
            .pointer => |p| p.child,
            else => @TypeOf(model),
        };
        const hostl: usize = if (comptime @hasDecl(MH, "hostLayers")) model.hostLayers() else 0;
        std.debug.print("[entry] host_layers={d}\n", .{hostl});
        // Broad backend-state diff: two callers that reach this loop with the
        // same ids and the same KV count should also have the same device state.
        if (comptime @hasField(MH, "be")) {
            const be = model.be;
            std.debug.print("[entry] be pinned={d} evictable={d} weights={d} dev_used={d} remaining={d}\n", .{
                be.pinnedWeightBytes(), be.evictableWeightBytes(), be.weights.map.count(), be.deviceUsed(), model.remaining(),
            });
            if (comptime @hasField(@TypeOf(be.*), "async_uploads")) std.debug.print("[entry] be async_up={}\n", .{be.async_uploads});
        }
        std.debug.print(
            "[entry] ids={d} idhash=0x{x} cached={d} first={any}\n" ++
                "[entry] opts max_new={d} max_ctx={d} seed={d} spec_k={d} temp={d:.3} top_k={d} top_p={d:.4} min_p={d:.3} rp={d:.3} rln={d} pres={d:.3} freq={d:.3}\n",
            .{
                ids.items.len,   idh,        model.cached(),      ids.items[0..@min(24, ids.items.len)],
                opts.max_new_tokens, opts.max_context, opts.seed, opts.spec_k,
                sp.temperature,  sp.top_k,   sp.top_p,            sp.min_p,
                sp.repeat_penalty, sp.repeat_last_n, sp.presence_penalty, sp.frequency_penalty,
            },
        );
    }
    if (opts.spec_k > 0) {
        const M = switch (@typeInfo(@TypeOf(model))) {
            .pointer => |p| p.child,
            else => @TypeOf(model),
        };
        if (comptime !@hasDecl(M, "stepAll")) return error.SpecUnsupported;
        var drafter: spec.NgramDrafter = .{};
        return spec.generate(model, &drafter, tok, io, gpa, ids, opts, out);
    }
    // Greedy on a GPU backend that exposes stepArgmax: pick the token on-device
    // and download just the id, skipping the full ~vocab logit transfer + host
    // argmax each step.
    {
        const M = switch (@typeInfo(@TypeOf(model))) {
            .pointer => |p| p.child,
            else => @TypeOf(model),
        };
        // Recent-window penalties (repetition/presence/frequency) modify the
        // full logits. Steppers exposing the *Pen variants scatter them
        // on-device (opPenalize) so the GPU sampling paths survive a penalty;
        // anything else falls through to the download + CPU-sample path while
        // one is active. min-p and top-p never need a fallback: they are
        // prefix cuts inside the shared distFromSorted tail.
        const pen_on = opts.sampling.penaltiesActive();
        // TP_NO_GPU_SAMPLE forces the download + host-sample path, so the
        // logits are observable and the fast paths' token-identity is testable.
        const force_host = std.c.getenv("TP_NO_GPU_SAMPLE") != null;
        if (force_host) {
            // fall through to the generic loop below
        } else if (opts.sampling.temperature <= 0) {
            if (comptime @hasDecl(M, "stepArgmax")) {
                if (!pen_on or comptime @hasDecl(M, "stepArgmaxPen"))
                    return generateGreedyArgmax(model, tok, io, gpa, ids, opts, out);
            }
        } else if (comptime @hasDecl(M, "stepSelect")) {
            if (!pen_on or comptime @hasDecl(M, "stepSelectPen"))
                return generateGpuSample(model, tok, io, gpa, ids, opts, out);
        }
    }

    const logits = try gpa.alloc(f32, model.vocab());
    defer gpa.free(logits);

    var sampler = sample.Sampler.init(opts.sampling, opts.seed);
    var stream: Utf8Stream = .{};

    const new = ids.items[model.cached()..];
    if (new.len == 0) return error.ContextFull;
    try ensureRoom(model, new.len);
    // Chunked prefill. Only the final chunk's logits feed the first sample.
    //
    // The batch size is the STEPPER's choice, not the engine's. Forcing
    // `prefill_gate_chunk` on every arch silently caps each model's own
    // `prefill_chunk`: a stepper asking for 512 never sees more than 255 ids, so its
    // knob looks like it "prefers" 256 when it is simply
    // disconnected. A stepper that knows what its kernels want
    // declares `prefill_batch`; everyone else keeps the old constant.
    //
    // PAUSE and CANCEL are deliberately polled at DIFFERENT granularities:
    //   - pause parks here, at batch boundaries only. `ops/pause.zig` is explicit
    //     that parking mid-kernel would strand half-computed state and held locks, so
    //     a paused worker waits at most one forward before parking. That is the
    //     accepted cost of a larger batch.
    //   - cancel is published to `ops.cancel`'s threadlocal token so the stepper
    //     can poll it BETWEEN LAYERS and unwind immediately. Cancel discards its work
    //     by definition, so unwinding mid-forward is safe where parking is not, and
    //     at a 512-token batch a boundary-only cancel would mean waiting ~0.5 s.
    // A stepper that never polls the token simply behaves as before.
    const t_pre = nowNs(io);
    {
        const batch = prefillBatchOf(model);
        const cs = publishCancel(opts);
        defer cs.end();
        var off: usize = 0;
        while (off < new.len) {
            if (checkpoint(io, opts) == .stop) return 0;
            const c = @min(batch, new.len - off);
            model.step(io, new[off..][0..c], logits) catch |err| {
                if (isCancelUnwind(err)) return 0;
                return err;
            };
            off += c;
            progPrefill(opts, io, off, t_pre);
        }
    }
    const t_dec = nowNs(io);
    var steps: usize = 0;
    defer if (opts.timing) |t| {
        t.* = .{
            .prefill_tokens = new.len,
            .prefill_ns = @intCast(t_dec - t_pre),
            .decode_tokens = steps,
            .decode_ns = @intCast(nowNs(io) - t_dec),
        };
    };
    var n: usize = 0;
    const dump_steps = debugEnvUint("TP_DUMP_LOGITS");
    while (n < opts.max_new_tokens) {
        if (checkpoint(io, opts) == .stop) break;
        if (n < dump_steps) dumpTopLogits(n, logits, tok, gpa);
        const next = sampler.next(logits, ids.items);
        if (chat.isStop(next)) break;
        try ids.append(gpa, next);
        n += 1;
        progDecode(opts, io, new.len, @intCast(t_dec - t_pre), steps, n, t_dec);
        if (out) |w| {
            const bytes = try tok.decodeAlloc(gpa, &.{next});
            defer gpa.free(bytes);
            try stream.write(w, bytes);
            try w.flush();
        }
        if (n == opts.max_new_tokens) break; // budget spent: skip the forward whose logits nobody reads
        if (model.remaining() == 0) {
            // Dynamic capacity: commit more rows (possibly evicting weights
            // into the streaming path) before declaring the window full.
            // (Runtime comparison, not a switch: models whose ensureCapacity
            // can only fail with ContextFull would make an else unreachable.)
            ensureRoom(model, 1) catch |err| {
                if (err == error.ContextFull) break;
                return err;
            };
        }
        try model.step(io, &.{next}, logits);
        steps += 1;
    }
    return n;
}

/// Dispatch to the model's penalized stepper variant when it has one (the
/// penalties are scattered onto the device logits before the argmax); with an
/// empty entry list the two variants are identical. generate()'s dispatch only
/// routes active penalties to models exposing the Pen variants, so the plain
/// fallback here never drops a penalty.
fn stepArgmaxOf(model: anytype, io: std.Io, new: []const u32, pen: []const sample.PenaltyEntry, sp: sample.Params) !u32 {
    const M = switch (@typeInfo(@TypeOf(model))) {
        .pointer => |p| p.child,
        else => @TypeOf(model),
    };
    if (comptime @hasDecl(M, "stepArgmaxPen")) return model.stepArgmaxPen(io, new, pen, sp);
    std.debug.assert(pen.len == 0);
    return model.stepArgmax(io, new);
}

/// stepSelect twin of `stepArgmaxOf`.
fn stepSelectOf(model: anytype, io: std.Io, new: []const u32, pen: []const sample.PenaltyEntry, sp: sample.Params, out_id: []u32, out_logit: []f32) !usize {
    const M = switch (@typeInfo(@TypeOf(model))) {
        .pointer => |p| p.child,
        else => @TypeOf(model),
    };
    if (comptime @hasDecl(M, "stepSelectPen")) return model.stepSelectPen(io, new, pen, sp, out_id, out_logit);
    std.debug.assert(pen.len == 0);
    return model.stepSelect(io, new, out_id, out_logit);
}

/// Greedy generation via on-device argmax (`model.stepArgmax`): no host logits
/// buffer, no per-step vocab download, just the sampled id comes back. Emits
/// identical tokens to the full-vocab greedy path (both are argmax, lowest
/// index on ties). Active penalties ride along as a per-token entry upload to
/// the device penalize kernel (same window the CPU path scans: `ids` so far).
fn generateGreedyArgmax(
    model: anytype,
    tok: *const Tokenizer,
    io: std.Io,
    gpa: std.mem.Allocator,
    ids: *std.ArrayList(u32),
    opts: Options,
    out: ?*std.Io.Writer,
) !usize {
    var stream: Utf8Stream = .{};
    var pen_buf: [sample.max_penalty_window]sample.PenaltyEntry = undefined;
    const new = ids.items[model.cached()..];
    if (new.len == 0) return error.ContextFull;
    try ensureRoom(model, new.len);
    // Gate-checked chunked prefill; the final chunk yields the first token.
    // Penalties are over the fixed prompt `ids`, so collect them once.
    const pen = sample.collectPenalties(ids.items, opts.sampling, &pen_buf);
    var next: u32 = undefined;
    const t_pre = nowNs(io);
    {
        const batch = prefillBatchOf(model);
        const cs = publishCancel(opts);
        defer cs.end();
        var off: usize = 0;
        while (off < new.len) {
            if (checkpoint(io, opts) == .stop) return 0;
            const c = @min(batch, new.len - off);
            next = stepArgmaxOf(model, io, new[off..][0..c], pen, opts.sampling) catch |err| {
                if (isCancelUnwind(err)) return 0;
                return err;
            };
            off += c;
            progPrefill(opts, io, off, t_pre);
        }
    }
    const t_dec = nowNs(io);
    var steps: usize = 0;
    defer if (opts.timing) |t| {
        t.* = .{
            .prefill_tokens = new.len,
            .prefill_ns = @intCast(t_dec - t_pre),
            .decode_tokens = steps,
            .decode_ns = @intCast(nowNs(io) - t_dec),
        };
    };
    var n: usize = 0;
    while (n < opts.max_new_tokens) {
        if (checkpoint(io, opts) == .stop) break;
        if (chat.isStop(next)) break;
        try ids.append(gpa, next);
        n += 1;
        progDecode(opts, io, new.len, @intCast(t_dec - t_pre), steps, n, t_dec);
        if (out) |w| {
            const bytes = try tok.decodeAlloc(gpa, &.{next});
            defer gpa.free(bytes);
            try stream.write(w, bytes);
            try w.flush();
        }
        if (n == opts.max_new_tokens) break;
        if (model.remaining() == 0) {
            ensureRoom(model, 1) catch |err| {
                if (err == error.ContextFull) break;
                return err;
            };
        }
        next = try stepArgmaxOf(model, io, &.{next}, sample.collectPenalties(ids.items, opts.sampling, &pen_buf), opts.sampling);
        steps += 1;
    }
    return n;
}

/// Stochastic generation via on-device top-k (`model.stepSelect`): the device
/// selects the top-k candidates and returns just those (id,logit) pairs; the
/// CPU Sampler runs the identical softmax/min-p/top-p/RNG tail over them
/// (bit-identical to the full-vocab path for the same logits + seed). No
/// per-step vocab download. Active penalties are scattered onto the device
/// logits BEFORE the top-k (stepSelectPen), so the candidates are the true
/// post-penalty top set and the CPU tail never re-applies them.
fn generateGpuSample(
    model: anytype,
    tok: *const Tokenizer,
    io: std.Io,
    gpa: std.mem.Allocator,
    ids: *std.ArrayList(u32),
    opts: Options,
    out: ?*std.Io.Writer,
) !usize {
    const cap = model.maxSelect();
    const out_id = try gpa.alloc(u32, cap);
    defer gpa.free(out_id);
    const out_logit = try gpa.alloc(f32, cap);
    defer gpa.free(out_logit);
    const cands = try gpa.alloc(sample.Candidate, cap);
    defer gpa.free(cands);

    var sampler = sample.Sampler.init(opts.sampling, opts.seed);
    var stream: Utf8Stream = .{};
    var pen_buf: [sample.max_penalty_window]sample.PenaltyEntry = undefined;
    const new = ids.items[model.cached()..];
    if (new.len == 0) return error.ContextFull;
    try ensureRoom(model, new.len);
    // Gate-checked chunked prefill; the final chunk's candidates feed the first
    // sample. Penalties are over the fixed prompt `ids`, so collect them once.
    const pen = sample.collectPenalties(ids.items, opts.sampling, &pen_buf);
    var count: usize = undefined;
    const t_pre = nowNs(io);
    {
        const batch = prefillBatchOf(model);
        const cs = publishCancel(opts);
        defer cs.end();
        var off: usize = 0;
        while (off < new.len) {
            if (checkpoint(io, opts) == .stop) return 0;
            const c = @min(batch, new.len - off);
            count = stepSelectOf(model, io, new[off..][0..c], pen, opts.sampling, out_id, out_logit) catch |err| {
                if (isCancelUnwind(err)) return 0;
                return err;
            };
            off += c;
            progPrefill(opts, io, off, t_pre);
        }
    }
    const t_dec = nowNs(io);
    var steps: usize = 0;
    defer if (opts.timing) |t| {
        t.* = .{
            .prefill_tokens = new.len,
            .prefill_ns = @intCast(t_dec - t_pre),
            .decode_tokens = steps,
            .decode_ns = @intCast(nowNs(io) - t_dec),
        };
    };
    var n: usize = 0;
    while (n < opts.max_new_tokens) {
        if (checkpoint(io, opts) == .stop) break;
        for (cands[0..count], out_id[0..count], out_logit[0..count]) |*c, id, lg| c.* = .{ .id = id, .logit = lg };
        const next = sampler.nextFromCandidates(cands[0..count]);
        if (chat.isStop(next)) break;
        try ids.append(gpa, next);
        n += 1;
        progDecode(opts, io, new.len, @intCast(t_dec - t_pre), steps, n, t_dec);
        if (out) |w| {
            const bytes = try tok.decodeAlloc(gpa, &.{next});
            defer gpa.free(bytes);
            try stream.write(w, bytes);
            try w.flush();
        }
        if (n == opts.max_new_tokens) break;
        if (model.remaining() == 0) {
            ensureRoom(model, 1) catch |err| {
                if (err == error.ContextFull) break;
                return err;
            };
        }
        count = try stepSelectOf(model, io, &.{next}, sample.collectPenalties(ids.items, opts.sampling, &pen_buf), opts.sampling, out_id, out_logit);
        steps += 1;
    }
    return n;
}

/// CPU backend stepper: qwen3.CausalLM + host KvCache; the LM head is the
/// tied bf16 embedding GEMV.
pub const CpuModel = struct {
    lm: *const qwen3.CausalLM,
    gpa: std.mem.Allocator,
    cache: KvCache,
    rope: ops.rope.RopeTables(1),
    last_hidden: []f32,
    /// Growth ceiling (rows); the cache starts at cap.initial and grows here.
    max_capacity: usize,
    /// Retained per-layer batch K/V of the last tree verify
    /// ([n_layers][tree_n][kv_dim]); lazily allocated to
    /// n_layers * spec.max_tree_nodes rows on first stepAllTree.
    tree_k: ?[]f32 = null,
    tree_v: ?[]f32 = null,
    tree_n: usize = 0,
    io: std.Io,
    boundary: ?bnd.Hook = null,

    pub fn init(gpa: std.mem.Allocator, io: std.Io, lm: *const qwen3.CausalLM, cap: Capacity) !CpuModel {
        var cache = try KvCache.init(gpa, lm.cfg.n_layers, cap.initial, lm.cfg.kvDim(), cap.kv_dtype);
        errdefer cache.deinit(gpa);
        var rope = try ops.rope.RopeTables(1).init(gpa, .{
            .{ .head_dim = qwen3.head_dim, .theta = lm.cfg.rope_theta },
        }, cap.initial);
        errdefer rope.deinit(gpa);
        const last_hidden = try gpa.alloc(f32, lm.cfg.hidden);
        return .{ .lm = lm, .gpa = gpa, .io = io, .cache = cache, .rope = rope, .last_hidden = last_hidden, .max_capacity = cap.max };
    }

    pub fn capacityMax(self: *const CpuModel) usize {
        return self.max_capacity;
    }

    /// Grow the cache (and the RoPE table) to hold at least `min_rows`.
    /// error.ContextFull past the window or when host memory runs out.
    pub fn ensureCapacity(self: *CpuModel, min_rows: usize) !void {
        const target = (try kv_cache_mod.growPlan(self.cache.capacity, self.max_capacity, min_rows)) orelse return;
        self.cache.grow(self.gpa, target) catch return error.ContextFull;
        self.rope.regrow(self.gpa, target) catch return error.ContextFull;
    }

    pub fn deinit(self: *CpuModel) void {
        self.cache.deinit(self.gpa);
        self.rope.deinit(self.gpa);
        self.gpa.free(self.last_hidden);
        if (self.tree_k) |t| self.gpa.free(t);
        if (self.tree_v) |t| self.gpa.free(t);
        self.* = undefined;
    }

    pub fn cached(self: *const CpuModel) usize {
        return self.cache.len;
    }

    pub fn remaining(self: *const CpuModel) usize {
        return self.cache.remaining();
    }

    pub fn vocab(self: *const CpuModel) usize {
        return self.lm.cfg.vocab;
    }

    pub fn step(self: *CpuModel, io: std.Io, ids_new: []const u32, logits: []f32) !void {
        try self.lm.forwardCached(io, self.gpa, ids_new, &self.cache, self.rope.get(0), self.last_hidden);
        try ops.matmul.matmul(io, self.gpa, logits, self.last_hidden, 1, self.lm.lmHead(), null);
    }

    /// Forward `ids` into the cache without the head.
    pub fn prefill(self: *CpuModel, ids: []const u32) !void {
        try kv_cache_mod.checkRoom(self.remaining(), ids.len);
        var it = bnd.chunks(ids.len, qwen3.cpu_prefill_chunk);
        while (try it.next(self)) |c| {
            try self.lm.forwardCached(self.io, self.gpa, ids[c.start..][0..c.len], &self.cache, self.rope.get(0), null);
        }
    }

    /// step, but with vocab logits for every new token ([ids_new.len, vocab]
    /// row-major), the speculative-decode verify forward.
    pub fn stepAll(self: *CpuModel, io: std.Io, ids_new: []const u32, logits: []f32) !void {
        const n = ids_new.len;
        std.debug.assert(logits.len == n * self.lm.cfg.vocab);
        const hid = try self.gpa.alloc(f32, n * self.lm.cfg.hidden);
        defer self.gpa.free(hid);
        try self.lm.forwardCached(io, self.gpa, ids_new, &self.cache, self.rope.get(0), hid);
        try ops.matmul.matmul(io, self.gpa, logits, hid, n, self.lm.lmHead(), null);
    }

    pub fn truncate(self: *CpuModel, new_len: usize) void {
        self.cache.truncate(new_len);
    }

    /// Tree-verify forward (spec.generateTree): vocab logits for every tree
    /// node; the batch K/V rows are retained (NOT committed to the cache)
    /// until commitTreePath copies the accepted path in.
    pub fn stepAllTree(self: *CpuModel, io: std.Io, tokens: []const u32, parents: []const u32, logits: []f32) !void {
        const cfg = self.lm.cfg;
        const n = tokens.len;
        std.debug.assert(n >= 1 and n <= spec.max_tree_nodes);
        std.debug.assert(logits.len == n * self.lm.cfg.vocab);
        if (self.tree_k == null) {
            self.tree_k = try self.gpa.alloc(f32, cfg.n_layers * spec.max_tree_nodes * cfg.kvDim());
            self.tree_v = try self.gpa.alloc(f32, cfg.n_layers * spec.max_tree_nodes * cfg.kvDim());
        }
        const hid = try self.gpa.alloc(f32, n * cfg.hidden);
        defer self.gpa.free(hid);
        try self.lm.forwardTree(io, self.gpa, tokens, parents, &self.cache, self.rope.get(0), self.tree_k.?, self.tree_v.?, hid);
        try ops.matmul.matmul(io, self.gpa, logits, hid, n, self.lm.lmHead(), null);
        self.tree_n = n;
    }

    /// Copy the accepted root path's K/V rows from the retained tree batch
    /// into the cache (path[0] == 0; strictly ascending node indices).
    pub fn commitTreePath(self: *CpuModel, path: []const usize) !void {
        const kvd = self.lm.cfg.kvDim();
        for (path) |idx| {
            std.debug.assert(idx < self.tree_n);
            for (0..self.lm.cfg.n_layers) |l| {
                const row = (l * self.tree_n + idx) * kvd;
                self.cache.write(l, self.tree_k.?[row..][0..kvd], self.tree_v.?[row..][0..kvd]);
            }
            self.cache.commit(1);
        }
    }
};

/// Byte-level BPE tokens can split multi-byte UTF-8 sequences; hold back an
/// incomplete trailing sequence until the token that completes it.
pub const Utf8Stream = struct {
    pending: [3]u8 = undefined,
    pending_len: usize = 0,

    pub fn write(self: *Utf8Stream, w: *std.Io.Writer, bytes: []const u8) !void {
        var buf: [3 + 128]u8 = undefined; // decoded token bytes are <= 128
        std.debug.assert(bytes.len <= 128);
        @memcpy(buf[0..self.pending_len], self.pending[0..self.pending_len]);
        @memcpy(buf[self.pending_len..][0..bytes.len], bytes);
        const all = buf[0 .. self.pending_len + bytes.len];

        const complete = completeUtf8Prefix(all);
        try w.writeAll(all[0..complete]);
        self.pending_len = all.len - complete;
        @memcpy(self.pending[0..self.pending_len], all[complete..]);
    }
};

/// Length of the longest prefix that does not end mid-codepoint. Invalid
/// bytes are passed through rather than held forever.
fn completeUtf8Prefix(bytes: []const u8) usize {
    var back: usize = 0;
    var i = bytes.len;
    while (i > 0 and back < 4) {
        i -= 1;
        back += 1;
        const b = bytes[i];
        if (b & 0x80 == 0) return i + 1; // ASCII tail: complete
        if (b & 0xC0 == 0xC0) { // leading byte of a multi-byte sequence
            const need = std.unicode.utf8ByteSequenceLength(b) catch return bytes.len;
            return if (bytes.len - i >= need) bytes.len else i;
        }
        // 0b10xxxxxx continuation: keep scanning backwards.
    }
    return bytes.len; // >= 4 trailing continuations: invalid, flush as-is
}

// --- tests -----------------------------------------------------------------

test "utf8 stream holds back split codepoints" {
    var buf: [64]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    var stream: Utf8Stream = .{};

    // "é" (0xC3 0xA9) split across two writes; "😀" (4 bytes) split 1+3.
    try stream.write(&w, "a\xC3");
    try std.testing.expectEqualStrings("a", w.buffered());
    try stream.write(&w, "\xA9b");
    try std.testing.expectEqualStrings("a\xC3\xA9b", w.buffered());
    try stream.write(&w, "\xF0");
    try std.testing.expectEqualStrings("a\xC3\xA9b", w.buffered());
    try stream.write(&w, "\x9F\x98\x80!");
    try std.testing.expectEqualStrings("a\xC3\xA9b\xF0\x9F\x98\x80!", w.buffered());
}

test "utf8 prefix scanner" {
    try std.testing.expectEqual(@as(usize, 3), completeUtf8Prefix("abc"));
    try std.testing.expectEqual(@as(usize, 1), completeUtf8Prefix("a\xC3"));
    try std.testing.expectEqual(@as(usize, 4), completeUtf8Prefix("ab\xC3\xA9"));
    try std.testing.expectEqual(@as(usize, 1), completeUtf8Prefix("a\xF0\x9F\x98"));
    try std.testing.expectEqual(@as(usize, 0), completeUtf8Prefix("\xF0\x9F"));
}

const tiny_cfg: qwen3.Config = .{
    .n_layers = 2,
    .hidden = 32,
    .n_heads = 2,
    .n_kv_heads = 1,
    .intermediate = 48,
    .rope_theta = 1e4,
    .prefix = "",
    .vocab = 24,
};

fn tinyPrompt(buf: []u32, seed: u64) []u32 {
    var prng = std.Random.DefaultPrng.init(seed);
    for (buf) |*t| t.* = prng.random().uintLessThan(u32, tiny_cfg.vocab);
    return buf;
}

test "cpu prefill in chunks gives the logits of one whole forward" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var lm = try qwen3.CausalLM.synthetic(gpa, tiny_cfg, 7);
    defer lm.deinit();
    // Three chunks, the last one short.
    var buf: [2 * qwen3.cpu_prefill_chunk + 37]u32 = undefined;
    const ids = tinyPrompt(&buf, 11);
    const n = ids.len;
    var want: [tiny_cfg.vocab]f32 = undefined;
    var got: [tiny_cfg.vocab]f32 = undefined;
    {
        var whole = try CpuModel.init(gpa, io, &lm, .fixed(n));
        defer whole.deinit();
        try whole.step(io, ids[0 .. n - 1], &want);
        try whole.step(io, ids[n - 1 ..], &want);
    }
    var m = try CpuModel.init(gpa, io, &lm, .fixed(n));
    defer m.deinit();
    try m.prefill(ids[0 .. n - 1]);
    try std.testing.expectEqual(n - 1, m.cached());
    try m.step(io, ids[n - 1 ..], &got);
    for (want, got, 0..) |w, g, i| {
        errdefer std.debug.print("logit {d}: whole {d} chunked {d}\n", .{ i, w, g });
        try std.testing.expectEqual(w, g);
    }
}

test "a cpu prefill stopped at its boundary keeps whole chunks and resumes" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var lm = try qwen3.CausalLM.synthetic(gpa, tiny_cfg, 7);
    defer lm.deinit();
    var buf: [2 * qwen3.cpu_prefill_chunk + 37]u32 = undefined;
    const ids = tinyPrompt(&buf, 12);
    const n = ids.len;
    const Stop = struct {
        proceeds: usize,
        seen: usize = 0,
        fn at(ctx: *anyopaque) bnd.Outcome {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            defer self.seen += 1;
            return if (self.seen >= self.proceeds) .stop else .proceed;
        }
    };
    var want: [tiny_cfg.vocab]f32 = undefined;
    var got: [tiny_cfg.vocab]f32 = undefined;
    {
        var whole = try CpuModel.init(gpa, io, &lm, .fixed(n));
        defer whole.deinit();
        try whole.step(io, ids[0 .. n - 1], &want);
        try whole.step(io, ids[n - 1 ..], &want);
    }
    var m = try CpuModel.init(gpa, io, &lm, .fixed(n));
    defer m.deinit();
    var stop: Stop = .{ .proceeds = 1 };
    m.boundary = .{ .ctx = &stop, .at = Stop.at };
    try std.testing.expectError(error.Stopped, m.prefill(ids[0 .. n - 1]));
    try std.testing.expectEqual(qwen3.cpu_prefill_chunk, m.cached());
    // Resuming from `cached()` reaches the same state as never stopping.
    m.boundary = null;
    try m.prefill(ids[m.cached() .. n - 1]);
    try m.step(io, ids[n - 1 ..], &got);
    for (want, got, 0..) |w, g, i| {
        errdefer std.debug.print("logit {d}: whole {d} resumed {d}\n", .{ i, w, g });
        try std.testing.expectEqual(w, g);
    }
}

// Multi-turn cache continuation: a second generate() on the same model must
// prefill only the new turn's tokens (kept tiny, gated on the model).
test "multi-turn generation continues the cache" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const safetensors = @import("tp_core").safetensors;
    const te_path = build_options.model_root ++ "/text_encoders/qwen3VLInstruct4bHeretic_v10.safetensors";
    try test_gate.requireModelFile(io, te_path);

    var st = try safetensors.SafeTensors.open(gpa, io, te_path);
    defer st.deinit();
    var lm = try qwen3.CausalLM.load(gpa, .{ .safetensors = &st });
    defer lm.deinit();
    var tok = try Tokenizer.init(gpa);
    defer tok.deinit();

    const opts: Options = .{ .max_new_tokens = 1, .sampling = .{ .temperature = 0 } };
    var model = try CpuModel.init(gpa, io, &lm, .fixed(128));
    defer model.deinit();

    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(gpa);
    try chat.appendUser(&tok, gpa, "Say hi.", &ids);
    try chat.openAssistant(&tok, gpa, &ids);
    _ = try generate(&model, &tok, io, gpa, &ids, opts, null);
    // A max-tokens-truncated turn leaves exactly the last sampled token
    // uncached (it is prefilled with the next turn instead).
    try std.testing.expectEqual(ids.items.len - 1, model.cached());

    // Second turn: only the new tokens are prefilled, on top of the cache.
    try chat.closeAssistant(gpa, &ids);
    try chat.appendUser(&tok, gpa, "Again.", &ids);
    try chat.openAssistant(&tok, gpa, &ids);
    const before = model.cached();
    _ = try generate(&model, &tok, io, gpa, &ids, opts, null);
    try std.testing.expect(model.cached() > before);
    try std.testing.expectEqual(ids.items.len - 1, model.cached());
}

test "Progress publishes what Timing finally reports" {
    // The live counters a UI renders and the final split a log line prints must
    // describe the same turn, otherwise a reply's footer changes the moment it
    // stops streaming. Cheap to fold into a real generate; 4 tokens is enough to
    // exercise the decode loop's publication (1 would leave decode_tokens 0).
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const safetensors = @import("tp_core").safetensors;
    const te_path = build_options.model_root ++ "/text_encoders/qwen3VLInstruct4bHeretic_v10.safetensors";
    try test_gate.requireModelFile(io, te_path);

    var st = try safetensors.SafeTensors.open(gpa, io, te_path);
    defer st.deinit();
    var lm = try qwen3.CausalLM.load(gpa, .{ .safetensors = &st });
    defer lm.deinit();
    var tok = try Tokenizer.init(gpa);
    defer tok.deinit();

    var model = try CpuModel.init(gpa, io, &lm, .fixed(128));
    defer model.deinit();
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(gpa);
    try chat.appendUser(&tok, gpa, "Say hi.", &ids);
    try chat.openAssistant(&tok, gpa, &ids);
    const prompt_len = ids.items.len;

    var timing: Timing = .{};
    var progress: Progress = .{};
    const opts: Options = .{
        .max_new_tokens = 4,
        .sampling = .{ .temperature = 0 },
        .timing = &timing,
        .progress = &progress,
    };
    const n = try generate(&model, &tok, io, gpa, &ids, opts, null);
    const live = progress.snapshot();
    errdefer std.debug.print("n={d} live={any} timing={any}\n", .{ n, live, timing });
    try std.testing.expectEqual(n, live.emitted);
    try std.testing.expectEqual(timing.decode_tokens, live.timing.decode_tokens);
    try std.testing.expectEqual(timing.prefill_tokens, live.timing.prefill_tokens);
    // `generate` prefills the whole uncached prompt (here: all of it, cache
    // empty) and the last chunk's logits yield the first token, hence one
    // fewer decode forward than tokens returned.
    try std.testing.expectEqual(prompt_len, live.timing.prefill_tokens);
    try std.testing.expectEqual(n - 1, live.timing.decode_tokens);
    try std.testing.expect(live.timing.decode_ns > 0);
}

test "Progress.reset clears a previous turn's counters" {
    var p: Progress = .{};
    p.publish(.{ .prefill_tokens = 7, .prefill_ns = 8, .decode_tokens = 9, .decode_ns = 10 }, 11);
    const before = p.snapshot();
    try std.testing.expectEqual(@as(usize, 11), before.emitted);
    try std.testing.expectEqual(@as(usize, 9), before.timing.decode_tokens);
    // Without this, a new turn's footer would open on the previous turn's
    // totals until its own first token landed.
    p.reset();
    const after = p.snapshot();
    try std.testing.expectEqual(@as(usize, 0), after.emitted);
    try std.testing.expectEqual(Timing{}, after.timing);
}

// Dynamic-capacity growth is transparent: a cache that starts far too small
// for the prompt (growing during prefill) must produce the same greedy token
// as a full-size cache. Gated on the checkpoint; kept to 1 token.
test "generation with a growing cache matches fixed capacity" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const safetensors = @import("tp_core").safetensors;
    const te_path = build_options.model_root ++ "/text_encoders/qwen3VLInstruct4bHeretic_v10.safetensors";
    try test_gate.requireModelFile(io, te_path);

    var st = try safetensors.SafeTensors.open(gpa, io, te_path);
    defer st.deinit();
    var lm = try qwen3.CausalLM.load(gpa, .{ .safetensors = &st });
    defer lm.deinit();
    var tok = try Tokenizer.init(gpa);
    defer tok.deinit();

    var prompt: std.ArrayList(u32) = .empty;
    defer prompt.deinit(gpa);
    try chat.appendUser(&tok, gpa, "Say hi.", &prompt);
    try chat.openAssistant(&tok, gpa, &prompt);

    const opts: Options = .{ .max_new_tokens = 1, .sampling = .{ .temperature = 0 } };
    var out_fixed: u32 = undefined;
    var out_grown: u32 = undefined;
    for ([2]Capacity{ .fixed(128), .{ .initial = 4, .max = 128 } }, [2]*u32{ &out_fixed, &out_grown }) |cap, out| {
        var model = try CpuModel.init(gpa, io, &lm, cap);
        defer model.deinit();
        var ids: std.ArrayList(u32) = .empty;
        defer ids.deinit(gpa);
        try ids.appendSlice(gpa, prompt.items);
        const n = try generate(&model, &tok, io, gpa, &ids, opts, null);
        try std.testing.expectEqual(@as(usize, 1), n);
        out.* = ids.items[ids.items.len - 1];
    }
    try std.testing.expectEqual(out_fixed, out_grown);
}

// End-to-end mechanics (forward -> lm_head -> argmax -> append) against the
// real checkpoint; skipped when the model is absent. Kept to 2 tokens, each
// costs a full 36-layer forward.
test "greedy generation produces valid tokens" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const safetensors = @import("tp_core").safetensors;
    const te_path = build_options.model_root ++ "/text_encoders/qwen3VLInstruct4bHeretic_v10.safetensors";
    try test_gate.requireModelFile(io, te_path);

    var st = try safetensors.SafeTensors.open(gpa, io, te_path);
    defer st.deinit();
    var lm = try qwen3.CausalLM.load(gpa, .{ .safetensors = &st });
    defer lm.deinit();
    var tok = try Tokenizer.init(gpa);
    defer tok.deinit();

    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(gpa);
    try chat.appendUser(&tok, gpa, "Say hi.", &ids);
    try chat.openAssistant(&tok, gpa, &ids);
    const prompt_len = ids.items.len;

    const opts: Options = .{ .max_new_tokens = 2, .sampling = .{ .temperature = 0 } };
    var model = try CpuModel.init(gpa, io, &lm, try capacityPlanFor(opts, prompt_len));
    defer model.deinit();
    const n = try generate(&model, &tok, io, gpa, &ids, opts, null);
    try std.testing.expectEqual(prompt_len + n, ids.items.len);
    try std.testing.expect(n > 0); // "Say hi." should not stop on token one
    for (ids.items[prompt_len..]) |id| try std.testing.expect(id < qwen3.vocab_size);
}

// Beers' language model through the chat route (its template, tokenizer and the CPU
// stepper) against the reference's own greedy text chat, fp32 on the CPU.
test "Beers chats greedily as the reference does" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const tp_core = @import("tp_core");
    const model_file = @import("model_file.zig");
    const beers = @import("../models/beers.zig").testing;
    const path = build_options.model_root ++ "/checkpoints/beers/beers_sft_bf16.safetensors";
    try test_gate.requireModelFile(io, path);

    var c = try tp_core.container.Container.open(gpa, io, path);
    defer c.deinit();
    var lm = try qwen3.CausalLM.load(gpa, c.store());
    defer lm.deinit();
    var tok = try model_file.tokenizer(gpa, &c);
    defer tok.deinit();
    var ct = (try model_file.template(gpa, &c)).?;
    defer ct.deinit();
    var fx = try tp_core.safetensors.SafeTensors.initFromSlice(gpa, beers.chat_fixture);
    defer fx.deinit();

    const logits = try gpa.alloc(f32, lm.cfg.vocab);
    defer gpa.free(logits);
    var name: [64]u8 = undefined;
    for (beers.chat_cases) |case| {
        errdefer std.debug.print("case {s}\n", .{case.name});
        var ids: std.ArrayList(u32) = .empty;
        defer ids.deinit(gpa);
        const msgs = [_]@import("chat_template.zig").Message{.{ .role = .user, .content = case.prompt }};
        try ct.renderIds(&tok, gpa, .{ .messages = &msgs, .enable_thinking = case.think }, &ids);
        const prompt_len = ids.items.len;

        // The first step's logits, at the reference's top 8.
        {
            var m = try CpuModel.init(gpa, io, &lm, .fixed(prompt_len));
            defer m.deinit();
            try m.step(io, ids.items, logits);
            const top_ids = try beers.u32s(gpa, &fx, try std.fmt.bufPrint(&name, "{s}.top_ids", .{case.name}));
            defer gpa.free(top_ids);
            const top = try beers.f32s(gpa, &fx, try std.fmt.bufPrint(&name, "{s}.top_logits", .{case.name}));
            defer gpa.free(top);
            for (top_ids, top) |id, want| {
                errdefer std.debug.print("token {d}: reference logit {d}, ours {d}\n", .{ id, want, logits[id] });
                try std.testing.expectApproxEqAbs(want, logits[id], 2e-2);
            }
        }

        const want = try beers.u32s(gpa, &fx, try std.fmt.bufPrint(&name, "{s}.greedy_ids", .{case.name}));
        defer gpa.free(want);
        const stopped = want.len < case.new_tokens;
        const text_ids = if (stopped) want[0 .. want.len - 1] else want;
        const opts: Options = .{ .max_new_tokens = case.new_tokens, .sampling = .{ .temperature = 0 } };
        var m = try CpuModel.init(gpa, io, &lm, try capacityPlanFor(opts, prompt_len));
        defer m.deinit();
        const n = try generate(&m, &tok, io, gpa, &ids, opts, null);
        try std.testing.expectEqualSlices(u32, text_ids, ids.items[prompt_len..][0..@min(n, text_ids.len)]);
        try std.testing.expectEqual(text_ids.len, n);
    }
}

test "prefillBatchOf honours a stepper's declared batch, else the gate constant" {
    // The bug this pins: a prefill loop that hardcodes `prefill_gate_chunk` silently
    // caps a stepper's own `prefill_chunk`, so raising that only inflates buffers
    // (measured -31% on the matmul bucket). Five call sites share this, so it is worth
    // a test rather than five careful readings.
    const Declared = struct {
        pub const prefill_batch: usize = 512;
    };
    const Plain = struct {};
    var d: Declared = .{};
    var p: Plain = .{};
    try std.testing.expectEqual(@as(usize, 512), prefillBatchOf(&d));
    try std.testing.expectEqual(prefill_gate_chunk, prefillBatchOf(&p));
    // Taken by value as well as by pointer (the loops pass whatever they hold).
    try std.testing.expectEqual(@as(usize, 512), prefillBatchOf(d));
    try std.testing.expectEqual(prefill_gate_chunk, prefillBatchOf(p));
}

test "publishCancel exposes the engine's flag to ops.cancel and restores it" {
    // Steppers poll `ops.cancel.token` BETWEEN LAYERS; the engine owns the flag, so
    // the token must be published for exactly the prefill's duration and restored
    // after, a leaked token would let one worker's cancel unwind another's forward.
    var flag = std.atomic.Value(bool).init(false);
    const outer = ops.cancel.token;
    {
        const cs = publishCancel(.{ .cancel = &flag });
        defer cs.end();
        try std.testing.expectEqual(@as(ops.cancel.Token, &flag), ops.cancel.token);
        try std.testing.expect(!ops.cancel.canceled(ops.cancel.token));
        flag.store(true, .release);
        try std.testing.expect(ops.cancel.canceled(ops.cancel.token));
    }
    try std.testing.expectEqual(outer, ops.cancel.token);
    // No flag wired (the CLI case): the token is null, so a stepper's poll is free.
    {
        const cs = publishCancel(.{});
        defer cs.end();
        try std.testing.expectEqual(@as(ops.cancel.Token, null), ops.cancel.token);
        try std.testing.expect(!ops.cancel.canceled(ops.cancel.token));
    }
}

test "isCancelUnwind recognizes only a cancel unwind" {
    try std.testing.expect(isCancelUnwind(error.Canceled));
    try std.testing.expect(!isCancelUnwind(error.OutOfMemory));
    try std.testing.expect(!isCancelUnwind(error.CudaError));
    try std.testing.expect(!isCancelUnwind(error.ContextFull));
}
