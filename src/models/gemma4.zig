//! Gemma 4 (GGUF arch "gemma4") and Muse Glimmer (GGUF arch "muse-glimmer")
//! dense language models, text-only path. Ported from llama.cpp
//! (src/models/gemma4.cpp, src/models/muse-glimmer.cpp and the hparams in
//! llama-model.cpp).
//!
//! Both share Gemma 3's "sandwich" norms (input / post-attention / pre-ffw /
//! post-ffw RMSNorm), per-head QK RMS-norm, and the local/global
//! sliding-window layer split. What is NEW in Gemma 4 (this is the dense 12B
//! variant, no MoE, no per-layer input embeddings):
//!
//!   - Per-layer attention geometry. LOCAL (sliding-window) layers use
//!     head_dim 256 with 8 KV heads (2048-wide KV); GLOBAL layers use head_dim
//!     512 with a single KV head (MQA, 512-wide KV). Query heads are always 16,
//!     so q/o widths also differ per layer. The KV cache therefore has a
//!     per-layer stride (see PerLayerKvCache).
//!   - Attention score scale is 1.0 (NOT 1/sqrt(head_dim)), llama.cpp
//!     f_attention_scale; the scale is folded into training via the QK norms.
//!   - V is RMS-normalized per head_dim WITHOUT a learned weight (Q/K keep
//!     their weighted norms); V is not rotated.
//!   - RoPE: LOCAL layers theta 1e4 over head_dim 256; GLOBAL layers theta 1e6
//!     over head_dim 512 with per-dimension frequency factors (rope_freqs.weight
//!     "proportional"/long-context RoPE), replacing Gemma 3's scalar 1/8.
//!   - A per-layer scalar `out_scale` multiplies the whole layer output.
//!   - Final logits are tanh-softcapped at 30, and `suppress_tokens` are forced
//!     to -inf (the checkpoint's <image>/<audio> placeholder ids).
//!
//! Muse Glimmer is a Gemma 2 derivative: same sandwich norms but with a
//! separate post-norm epsilon, weightless input-embedding RMSNorm instead of
//! the sqrt scale, a shared weightless QK norm folded into GGUF q/k-norm
//! weights, SiLU FFN, an attention output gate, NoPE full-attention layers
//! (every fourth counted backward, period 4), attention scale 1/sqrt(head_dim),
//! and an output multiplier before the tanh softcap.
//!
//! Weights stay in checkpoint dtype (GGUF block quants; the 12B QAT is Q4_0)
//! and dequantize inside the GEMM; the Gguf mapping must outlive the model.

const std = @import("std");
const gguf_mod = @import("tp_core").gguf;
const weights_mod = @import("tp_core").weights;
const qwen3 = @import("qwen3.zig");
const ops = @import("tp_ops");
const loader = @import("loader.zig");
const lin = @import("lin.zig");
const transformer = @import("transformer.zig");
const kv_cache_mod = @import("tp_core").kv_cache;
const bnd = @import("tp_runtime").boundary;
const sample = @import("tp_core").sample;

const Gguf = gguf_mod.Gguf;
const WeightStore = weights_mod.WeightStore;
const Weight = ops.matmul.Weight;
const PerLayerKvCache = kv_cache_mod.PerLayerKvCache;

pub const Variant = enum { gemma4, muse_glimmer };

pub const Config = struct {
    n_layers: usize,
    hidden: usize,
    n_heads: usize,
    intermediate: usize,
    vocab: usize,
    rms_eps: f32,
    variant: Variant = .gemma4,
    /// Epsilon of the post-attention / post-FFN sandwich norms.
    post_norm_eps: f32 = 0,
    /// Weightless RMSNorm on input embeddings instead of sqrt(hidden) scale.
    embed_norm: bool = false,
    /// Attention score scale (Gemma 4 folds it into QK norms: 1.0).
    attn_scale: f32 = 1.0,
    /// Gate the attention output with sigmoid(gate_proj(normed)).
    attn_gate: bool = false,
    /// Full-attention layers carry no RoPE (Muse Glimmer's NoPE layers).
    nope_global: bool = false,
    /// Multiplier on raw logits before the final tanh softcap.
    output_multiplier: f32 = 1.0,
    /// GLOBAL (full-attention) layer geometry.
    head_dim_global: usize,
    n_kv_global: usize,
    /// LOCAL (sliding-window) layer geometry.
    head_dim_local: usize,
    n_kv_local: usize,
    /// Global-layer RoPE base; local-layer RoPE base.
    rope_theta: f64,
    rope_theta_local: f64,
    /// Sliding-window size (local layers); every `swa_pattern`-th layer is
    /// global (full attention).
    sliding_window: usize,
    swa_pattern: usize,
    /// tanh logit softcapping (0 = disabled).
    final_logit_softcap: f32,
    /// Largest single bidirectional image block, in soft-image tokens, sizes the
    /// prefill activation scratch and the LOCAL KV ring slack (a whole image
    /// block is prefilled in ONE pass). Set from the gemma4v vision token budget
    /// at load (`gemma4v_vit.Budget`); `detect` defaults it to `high` (280).
    /// Bigger budgets grow these buffers (more VRAM); must be fixed for a session
    /// (KV rings depend on it).
    ///
    /// A CEILING, not an allocation. The activation buffers start at the text
    /// prefill chunk and grow to this only when an image block actually arrives
    /// (`gemma4_cuda.ensureBufRows`), so a conversation with no images pays
    /// nothing for it. The LOCAL KV ring does reserve its slack from this up
    /// front, because the ring modulus is baked into position addressing
    /// (`p % ring`) and cannot be resized once positions are stored.
    image_budget: usize = 280,

    /// Largest single prefill batch: a text chunk (`prefill_chunk`) or a whole
    /// bidirectional image block (`image_budget`), whichever is larger. Sizes the
    /// activation scratch and the LOCAL ring slack.
    pub fn maxBatch(self: Config) usize {
        return @max(prefill_chunk, self.image_budget);
    }

    /// Global (full-attention) layer? The rest are local sliding-window.
    pub fn isGlobal(self: Config, l: usize) bool {
        return (l % self.swa_pattern) == self.swa_pattern - 1;
    }
    pub fn headDim(self: Config, l: usize) usize {
        return if (self.isGlobal(l)) self.head_dim_global else self.head_dim_local;
    }
    pub fn nKv(self: Config, l: usize) usize {
        return if (self.isGlobal(l)) self.n_kv_global else self.n_kv_local;
    }
    pub fn qDim(self: Config, l: usize) usize {
        return self.n_heads * self.headDim(l);
    }
    pub fn kvDim(self: Config, l: usize) usize {
        return self.nKv(l) * self.headDim(l);
    }
    /// Largest per-layer q/o and kv widths, for sizing shared scratch.
    pub fn maxQDim(self: Config) usize {
        return self.n_heads * @max(self.head_dim_global, self.head_dim_local);
    }
    pub fn maxKvDim(self: Config) usize {
        return @max(self.n_kv_global * self.head_dim_global, self.n_kv_local * self.head_dim_local);
    }
    /// Input-embedding normalizer (llama.cpp: sqrtf(n_embd), f32).
    pub fn embedScale(self: Config) f32 {
        return @sqrt(@as(f32, @floatFromInt(self.hidden)));
    }
    /// Per-layer KV dims, for building the KV cache (caller owns the slice).
    pub fn kvDims(self: Config, alloc: std.mem.Allocator) ![]usize {
        const dims = try alloc.alloc(usize, self.n_layers);
        for (dims, 0..) |*d, l| d.* = self.kvDim(l);
        return dims;
    }

    pub fn detect(g: *const Gguf) !Config {
        const arch = g.getStr("general.architecture") orelse return error.UnknownModelConfig;
        const muse = std.mem.eql(u8, arch, "muse-glimmer");
        if (!muse and !std.mem.eql(u8, arch, "gemma4")) return error.UnknownModelConfig;

        const key = struct {
            fn u(gg: *const Gguf, a: []const u8, name: []const u8) !usize {
                var buf: [96]u8 = undefined;
                const k = std.mem.print(&buf, "{s}.{s}", .{ a, name }) catch unreachable;
                return @intCast(gg.getUint(k) orelse return error.UnknownModelConfig);
            }
            fn flt(gg: *const Gguf, a: []const u8, name: []const u8) ?f64 {
                var buf: [96]u8 = undefined;
                const k = std.mem.print(&buf, "{s}.{s}", .{ a, name }) catch unreachable;
                return gg.getFloat(k);
            }
            fn uopt(gg: *const Gguf, a: []const u8, name: []const u8) ?usize {
                var buf: [96]u8 = undefined;
                const k = std.mem.print(&buf, "{s}.{s}", .{ a, name }) catch unreachable;
                return if (gg.getUint(k)) |v| @intCast(v) else null;
            }
        };

        const n_layers = try key.u(g, arch, "block_count");
        const head_dim_global = try key.u(g, arch, "attention.key_length");
        const head_dim_local = key.uopt(g, arch, "attention.key_length_swa") orelse head_dim_global;
        if ((key.uopt(g, arch, "attention.value_length") orelse head_dim_global) != head_dim_global)
            return error.UnknownModelConfig;

        const embed = g.get("embed_tokens.weight") orelse return error.UnknownModelConfig;
        const eshape = embed.info.shape.slice();
        if (eshape.len != 2) return error.UnknownModelConfig;

        // Per-layer KV-head counts (an array in Gemma 4, a scalar in Muse) and
        // the sliding-window mask array; derive the period and the two counts.
        var kv_buf: [max_layers]usize = undefined;
        var swa_buf: [max_layers]usize = undefined;
        if (n_layers > max_layers) return error.UnknownModelConfig;
        var kv_key_buf: [96]u8 = undefined;
        const kv_key = std.mem.print(&kv_key_buf, "{s}.attention.head_count_kv", .{arch}) catch unreachable;
        const kv_counts = if (g.getArr(kv_key)) |_|
            try readUintArray(g, kv_key, kv_buf[0..n_layers])
        else blk: {
            const v = key.uopt(g, arch, "attention.head_count_kv") orelse return error.UnknownModelConfig;
            @memset(kv_buf[0..n_layers], v);
            break :blk kv_buf[0..n_layers];
        };
        var swa_key_buf: [96]u8 = undefined;
        const swa_key = std.mem.print(&swa_key_buf, "{s}.attention.sliding_window_pattern", .{arch}) catch unreachable;
        const swa_mask = try readUintArray(g, swa_key, swa_buf[0..n_layers]);
        var swa_pattern: usize = 0;
        for (0..n_layers) |l| {
            if (swa_mask[l] == 0) { // first GLOBAL layer -> period = l + 1
                swa_pattern = l + 1;
                break;
            }
        }
        if (swa_pattern == 0) return error.UnknownModelConfig; // no global layer found
        var n_kv_global: usize = 0;
        var n_kv_local: usize = 0;
        for (0..n_layers) |l| {
            const is_global = (l % swa_pattern) == swa_pattern - 1;
            // is_global must correspond to sliding_window_pattern == 0.
            if (is_global != (swa_mask[l] == 0)) return error.UnknownModelConfig;
            if (is_global) {
                if (n_kv_global == 0) n_kv_global = kv_counts[l] else if (kv_counts[l] != n_kv_global) return error.UnknownModelConfig;
            } else {
                if (n_kv_local == 0) n_kv_local = kv_counts[l] else if (kv_counts[l] != n_kv_local) return error.UnknownModelConfig;
            }
        }

        const rms_eps: f32 = @floatCast(key.flt(g, arch, "attention.layer_norm_rms_epsilon") orelse 1e-6);
        const rope_theta: f64 = key.flt(g, arch, "rope.freq_base") orelse @as(f64, if (muse) 500000.0 else 1e6);
        const rope_theta_local: f64 = key.flt(g, arch, "rope.freq_base_swa") orelse @as(f64, if (muse) rope_theta else 10000.0);
        const hd: f32 = @floatFromInt(head_dim_global);
        return .{
            .n_layers = n_layers,
            .hidden = @intCast(eshape[1]),
            .n_heads = try key.u(g, arch, "attention.head_count"),
            .intermediate = try key.u(g, arch, "feed_forward_length"),
            .vocab = @intCast(eshape[0]),
            .rms_eps = rms_eps,
            .variant = if (muse) .muse_glimmer else .gemma4,
            .post_norm_eps = if (muse) 1e-8 else rms_eps,
            .embed_norm = muse,
            .attn_scale = if (muse) 1.0 / @sqrt(hd) else 1.0,
            .attn_gate = muse,
            .nope_global = muse,
            .output_multiplier = if (muse) @floatCast(key.flt(g, arch, "logit_scale") orelse 0.19611613513818404) else 1.0,
            .head_dim_global = head_dim_global,
            .n_kv_global = n_kv_global,
            .head_dim_local = head_dim_local,
            .n_kv_local = n_kv_local,
            .rope_theta = rope_theta,
            .rope_theta_local = rope_theta_local,
            .sliding_window = key.uopt(g, arch, "attention.sliding_window") orelse 0,
            .swa_pattern = swa_pattern,
            .final_logit_softcap = @floatCast(key.flt(g, arch, "final_logit_softcapping") orelse 0),
            .image_budget = if (muse) prefill_chunk else 280,
        };
    }
};

/// Upper bound on layer count for the stack-allocated per-layer arrays read in
/// Config.detect (Gemma 4 tops out at 60 layers for the 31B).
const max_layers = 128;

/// CPU prefill batch size. Bounds the per-forward `seq` so LOCAL layers' KV
/// ring (`sliding_window + prefill_chunk` rows) can't alias a still-needed key
/// within one batch (TODO lever 1). Also caps the activation scratch height.
// Rows per prefill batch. 256, not 128: the m>1 linear path expands the whole
// weight matrix to f16 per call, so the expansion cost is amortized over the
// chunk. Measured on gemma4 31B Q4_K_M / 3090 over a 3394-token prompt:
// 128 -> 208 tok/s, 256 -> 265, 512 -> 267. 256 captures nearly all of it
// without the larger activation buffers and KV ring 512 would pin.
const prefill_chunk = 256;

// The largest single prefill batch (a text chunk or a whole bidirectional image
// block) is `Config.maxBatch()`, runtime, sized from the vision token budget
// (`Config.image_budget`), so a bigger budget grows the scratch + LOCAL ring
// without inflating the default/text-only case.

/// Kill-switch for the LOCAL-layer sliding-window ring cache (A/B validation).
const enable_local_ring = true;

/// Per-layer KV ring rows: LOCAL (sliding-window) layers get a fixed ring;
/// GLOBAL layers get 0 (full context). Caller owns the slice.
fn kvRings(cfg: Config, alloc: std.mem.Allocator) ![]usize {
    const rings = try alloc.alloc(usize, cfg.n_layers);
    for (rings, 0..) |*r, l| {
        r.* = if (enable_local_ring and !cfg.isGlobal(l)) cfg.sliding_window + cfg.maxBatch() else 0;
    }
    return rings;
}

/// Read a fixed-length uint/bool array KV into the caller's `out` buffer.
fn readUintArray(g: *const Gguf, key: []const u8, out: []usize) ![]usize {
    const arr = g.getArr(key) orelse return error.UnknownModelConfig;
    if (arr.len != out.len) return error.UnknownModelConfig;
    var it = arr.iterate();
    var i: usize = 0;
    while (it.next()) |v| : (i += 1) {
        out[i] = switch (v) {
            .uint => |u| @intCast(u),
            .int => |s| @intCast(s),
            .boolean => |b| @intFromBool(b),
            else => return error.UnknownModelConfig,
        };
    }
    return out;
}

const Layer = struct {
    input_norm: []const f32,
    q: Weight,
    k: Weight,
    /// V projection. Absent on GLOBAL layers (llama.cpp: reuse the raw K
    /// projection output as V, see layerForward).
    v: ?Weight,
    o: Weight,
    q_norm: []const f32, // [head_dim]
    k_norm: []const f32,
    post_attn_norm: []const f32,
    pre_ffn_norm: []const f32,
    post_ffn_norm: []const f32,
    gate: Weight,
    up: Weight,
    down: Weight,
    /// Per-layer output scalar (llama.cpp layer_output_scale; Gemma 4 only).
    out_scale: f32,
    /// Attention output gate projection (Muse Glimmer; hidden -> q_dim).
    attn_gate: ?Weight = null,
};

pub const Model = struct {
    arena: std.heap.ArenaAllocator,
    cfg: Config,
    embed: Weight,
    /// LM head: tied to `embed` (Gemma ships no output.weight).
    head: Weight,
    layers: []Layer,
    final_norm: []const f32,
    /// Global-layer RoPE frequency factors (rope_freqs.weight), head_dim_global/2.
    rope_freqs: []const f32,
    /// Token ids forced to -inf in the final logits (checkpoint placeholders).
    suppress_tokens: []const u32,

    pub fn load(gpa: std.mem.Allocator, g: *const Gguf) !Model {
        const cfg = try Config.detect(g);
        const store: WeightStore = .{ .gguf = g };
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const alloc = arena.allocator();

        const embed = try loader.matrix(store, "embed_tokens.weight", cfg.vocab, cfg.hidden);
        const head = if (store.get("lm_head.weight")) |_|
            try loader.matrix(store, "lm_head.weight", cfg.vocab, cfg.hidden)
        else
            embed;
        const final_norm = try loader.vector(alloc, store, "norm.weight", cfg.hidden);
        const rope_freqs = if (cfg.variant == .gemma4)
            try loader.vector(alloc, store, "rope_freqs.weight", cfg.head_dim_global / 2)
        else
            &.{};

        const layers = try alloc.alloc(Layer, cfg.n_layers);
        for (layers, 0..) |*layer, l| {
            const hd = cfg.headDim(l);
            layer.* = .{
                .input_norm = try loader.indexedVector(alloc, store, "layers.", l, "input_layernorm.weight", cfg.hidden),
                .q = try loader.indexedMatrix(store, "layers.", l, "self_attn.q_proj.weight", cfg.qDim(l), cfg.hidden),
                .k = try loader.indexedMatrix(store, "layers.", l, "self_attn.k_proj.weight", cfg.kvDim(l), cfg.hidden),
                .v = loader.indexedMatrix(store, "layers.", l, "self_attn.v_proj.weight", cfg.kvDim(l), cfg.hidden) catch |e| switch (e) {
                    error.MissingTensor => null, // global layers reuse K as V
                    else => return e,
                },
                .o = try loader.indexedMatrix(store, "layers.", l, "self_attn.o_proj.weight", cfg.hidden, cfg.qDim(l)),
                .q_norm = try loader.indexedVector(alloc, store, "layers.", l, "self_attn.q_norm.weight", hd),
                .k_norm = try loader.indexedVector(alloc, store, "layers.", l, "self_attn.k_norm.weight", hd),
                .post_attn_norm = try loader.indexedVector(alloc, store, "layers.", l, "post_attention_layernorm.weight", cfg.hidden),
                .pre_ffn_norm = try loader.indexedVector(alloc, store, "layers.", l, "pre_feedforward_layernorm.weight", cfg.hidden),
                .post_ffn_norm = try loader.indexedVector(alloc, store, "layers.", l, "post_feedforward_layernorm.weight", cfg.hidden),
                .gate = try loader.indexedMatrix(store, "layers.", l, "mlp.gate_proj.weight", cfg.intermediate, cfg.hidden),
                .up = try loader.indexedMatrix(store, "layers.", l, "mlp.up_proj.weight", cfg.intermediate, cfg.hidden),
                .down = try loader.indexedMatrix(store, "layers.", l, "mlp.down_proj.weight", cfg.hidden, cfg.intermediate),
                .out_scale = if (cfg.variant == .gemma4)
                    (try loader.indexedVector(alloc, store, "layers.", l, "out_scale.weight", 1))[0]
                else
                    1.0,
                .attn_gate = if (cfg.attn_gate)
                    try loader.indexedMatrix(store, "layers.", l, "self_attn.gate_proj.weight", cfg.qDim(l), cfg.hidden)
                else
                    null,
            };
        }

        const suppress = try loadSuppressTokens(alloc, g);

        return .{
            .arena = arena,
            .cfg = cfg,
            .embed = embed,
            .head = head,
            .layers = layers,
            .final_norm = final_norm,
            .rope_freqs = rope_freqs,
            .suppress_tokens = suppress,
        };
    }

    /// Every linear the device forwards run, tagged by layer and field, for a backend's
    /// route check at load.
    pub fn deviceLins(self: *const Model, alloc: std.mem.Allocator) ![]Weight {
        var head = self.head;
        head.tag = "lm_head";
        return lin.collect(alloc, "layers", self.layers, &.{ "q", "k", "v", "o", "gate", "up", "down", "attn_gate" }, &.{head});
    }

    pub fn deinit(self: *Model) void {
        self.arena.deinit();
        self.* = undefined;
    }

    /// Forward `ids` at positions [cache.len, cache.len + ids.len). When `out`
    /// ([n * hidden], n <= ids.len) is set it receives the final-normed hidden
    /// states of the last n positions (LM-head ready).
    pub fn forwardCached(
        self: *const Model,
        io: std.Io,
        gpa: std.mem.Allocator,
        ids: []const u32,
        cache: *PerLayerKvCache,
        freqs_global: ops.rope.Freqs,
        freqs_local: ops.rope.Freqs,
        out: ?[]f32,
    ) !void {
        const cfg = self.cfg;
        const seq = ids.len;
        std.debug.assert(seq > 0 and seq <= cache.remaining());

        const x = try gpa.alloc(f32, seq * cfg.hidden);
        defer gpa.free(x);
        try qwen3.embedTokens(self.embed, ids, x);
        if (cfg.embed_norm) {
            ops.norm.rmsNormUnit(x, x, cfg.hidden, cfg.rms_eps);
        } else {
            const scale = cfg.embedScale();
            for (x) |*v| v.* *= scale;
        }
        try self.forwardHidden(io, gpa, x, cache, freqs_global, freqs_local, out, false);
    }

    /// forwardCached over PRE-EMBEDDED input hidden states `x` ([seq*hidden],
    /// mutated in place). Reserved for future image-token rows (injected
    /// unscaled). `out` semantics match forwardCached.
    pub fn forwardHidden(
        self: *const Model,
        io: std.Io,
        gpa: std.mem.Allocator,
        x: []f32,
        cache: *PerLayerKvCache,
        freqs_global: ops.rope.Freqs,
        freqs_local: ops.rope.Freqs,
        out: ?[]f32,
        // Bidirectional: the whole `x` is one image-token block that must attend
        // itself in full, so it is prefilled in a SINGLE un-chunked pass (a
        // Gemma image block, <= image_budget, always fits the local ring).
        bidirectional: bool,
    ) !void {
        const cfg = self.cfg;
        const seq = x.len / cfg.hidden;
        std.debug.assert(seq > 0 and seq <= cache.remaining());
        std.debug.assert(!bidirectional or seq <= cfg.image_budget);
        // CPU inference prefills through ggml's tiled quantized mul_mat, matching
        // llama.cpp's prefill arithmetic; exact_activations callers still take the
        // exact packed path.
        const prev_fast = ops.matmul.fast_ggml_prefill;
        ops.matmul.fast_ggml_prefill = true;
        defer ops.matmul.fast_ggml_prefill = prev_fast;

        // Prefill in prefill_chunk-sized batches so a LOCAL layer's ring never
        // has to hold more than `window + prefill_chunk` live positions at once
        // (chunked prefill is token-identical to a single pass, attention is
        // causal, so a later chunk only reads earlier chunks' committed KV). A
        // bidirectional image block runs as one chunk of the whole `seq`.
        const chunk = if (bidirectional) seq else prefill_chunk;
        var s = try Scratch.init(gpa, @min(seq, chunk), cfg);
        defer s.deinit(gpa);
        var off: usize = 0;
        while (off < seq) {
            try bnd.check(self);
            const n = @min(chunk, seq - off);
            const xc = x[off * cfg.hidden ..][0 .. n * cfg.hidden];
            for (self.layers, 0..) |*layer, l| {
                try layerForward(io, gpa, cfg, layer, xc, n, freqs_global, freqs_local, cache, l, bidirectional, &s);
            }
            cache.commit(n);
            off += n;
        }

        if (out) |o| {
            std.debug.assert(o.len % cfg.hidden == 0);
            const n = o.len / cfg.hidden;
            std.debug.assert(n >= 1 and n <= seq);
            ops.norm.rmsNorm(o, x[(seq - n) * cfg.hidden ..][0 .. n * cfg.hidden], self.final_norm, cfg.rms_eps);
        }
    }

    /// Apply tanh logit softcapping and suppress-token masking to a row of
    /// vocab logits (llama.cpp gemma4 result_output tail).
    pub fn finalizeLogits(self: *const Model, logits: []f32) void {
        if (self.cfg.output_multiplier != 1.0) {
            const m = self.cfg.output_multiplier;
            for (logits) |*v| v.* *= m;
        }
        if (self.cfg.final_logit_softcap != 0) {
            const c = self.cfg.final_logit_softcap;
            for (logits) |*v| v.* = c * std.math.tanh(v.* / c);
        }
        for (self.suppress_tokens) |id| {
            if (id < logits.len) logits[id] = -std.math.inf(f32);
        }
    }

    /// Finalize candidates a DEVICE top-k selected over the RAW (pre-softcap)
    /// logits (gemma4_cuda.stepSelectPen): the exact host softcap (the same
    /// tanh as finalizeLogits, so values are bit-identical to the CPU path),
    /// the suppress mask, then the sampling penalties. This works because the
    /// softcap is strictly monotonic, the raw-logit top-k IS the capped
    /// top-k, and penalties only push seen tokens DOWN, so the post-penalty
    /// top-k stays within the (much larger) downloaded candidate superset,
    /// the same lane guarantee the plain top-k already relies on.
    pub fn finalizeCandidates(self: *const Model, ids: []const u32, logits: []f32, pen: []const sample.PenaltyEntry, sp: sample.Params) void {
        finalizeCandidatesRaw(self.cfg.output_multiplier, self.cfg.final_logit_softcap, self.suppress_tokens, ids, logits, pen, sp);
    }
};

/// `Model.finalizeCandidates` on explicit inputs (testable without a loaded
/// model). Both id lists are sorted ascending: `suppress_sorted` by
/// loadSuppressTokens, `pen` by sample.collectPenalties. Order matches the CPU
/// path exactly: multiplier, softcap, suppress to -inf, THEN penalties
/// (penalizing -inf keeps it -inf, as applyPenalties over finalized logits does).
pub fn finalizeCandidatesRaw(multiplier: f32, softcap: f32, suppress_sorted: []const u32, ids: []const u32, logits: []f32, pen: []const sample.PenaltyEntry, sp: sample.Params) void {
    for (ids, logits) |id, *l| {
        if (multiplier != 1.0) l.* *= multiplier;
        if (softcap != 0) l.* = softcap * std.math.tanh(l.* / softcap);
        if (containsSorted(suppress_sorted, id)) l.* = -std.math.inf(f32);
        if (penaltyCount(pen, id)) |count| l.* = sample.penalizeLogit(l.*, count, sp);
    }
}

fn containsSorted(sorted: []const u32, id: u32) bool {
    var lo: usize = 0;
    var hi: usize = sorted.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        if (sorted[mid] < id) lo = mid + 1 else hi = mid;
    }
    return lo < sorted.len and sorted[lo] == id;
}

/// The occurrence count for `id` in the (id-sorted) penalty entries, if any.
fn penaltyCount(pen: []const sample.PenaltyEntry, id: u32) ?f32 {
    var lo: usize = 0;
    var hi: usize = pen.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        if (pen[mid].id < id) lo = mid + 1 else hi = mid;
    }
    return if (lo < pen.len and pen[lo].id == id) pen[lo].count else null;
}

/// One Gemma 4 layer over `x` [seq, hidden], residuals added in place. `x`
/// holds only the `seq` new tokens (at absolute positions cache.len..). The
/// per-layer q/k/v/attn widths are sliced out of the max-sized `Scratch`.
pub fn layerForward(
    io: std.Io,
    gpa: std.mem.Allocator,
    cfg: Config,
    layer: *const Layer,
    x: []f32,
    seq: usize,
    freqs_global: ops.rope.Freqs,
    freqs_local: ops.rope.Freqs,
    cache: *PerLayerKvCache,
    l: usize,
    bidirectional: bool,
    s: *Scratch,
) !void {
    const global = cfg.isGlobal(l);
    const dims: transformer.Dims = .{
        .hidden = cfg.hidden,
        .n_heads = cfg.n_heads,
        .n_kv = cfg.nKv(l),
        .head_dim = cfg.headDim(l),
        .q_dim = cfg.qDim(l),
        .kv_dim = cfg.kvDim(l),
        .intermediate = cfg.intermediate,
        .sliding_window = if (global) 0 else cfg.sliding_window,
        .post_eps = cfg.post_norm_eps,
        .no_rope = cfg.nope_global and global,
        .rope_interleaved = cfg.variant == .muse_glimmer,
    };
    const freqs = if (global) freqs_global else freqs_local;
    if (cfg.attn_gate) {
        try transformer.layerForward(transformer.muse_glimmer_spec, .cached, io, gpa, layer, x, seq, dims, freqs, cfg.rms_eps, cache, l, cache.len, bidirectional, s);
    } else {
        try transformer.layerForward(transformer.gemma4_spec, .cached, io, gpa, layer, x, seq, dims, freqs, cfg.rms_eps, cache, l, cache.len, bidirectional, s);
    }
}

/// Per-forward activation buffers, sized for the LARGEST per-layer widths so
/// one allocation serves every layer (q/o global; kv local). `layerForward`
/// slices down to each layer's exact widths.
pub const Scratch = struct {
    normed: []f32,
    tmp: []f32,
    q: []f32,
    k: []f32,
    v: []f32,
    attn_out: []f32,
    gate: []f32,
    up: []f32,

    pub fn init(gpa: std.mem.Allocator, seq: usize, cfg: Config) !Scratch {
        var s: Scratch = undefined;
        var done: usize = 0;
        errdefer inline for (@typeInfo(Scratch).@"struct".field_names, 0..) |name, i| {
            if (i < done) gpa.free(@field(s, name));
        };
        const sizes = [_]usize{
            seq * cfg.hidden, // normed
            seq * cfg.hidden, // tmp
            seq * cfg.maxQDim(), // q
            seq * cfg.maxKvDim(), // k
            seq * cfg.maxKvDim(), // v
            seq * cfg.maxQDim(), // attn_out
            seq * cfg.intermediate, // gate
            seq * cfg.intermediate, // up
        };
        inline for (@typeInfo(Scratch).@"struct".field_names, 0..) |name, i| {
            @field(s, name) = try gpa.alloc(f32, sizes[i]);
            done = i + 1;
        }
        return s;
    }

    pub fn deinit(self: *Scratch, gpa: std.mem.Allocator) void {
        inline for (@typeInfo(Scratch).@"struct".field_names) |name| gpa.free(@field(self, name));
        self.* = undefined;
    }
};

/// Read tokenizer.ggml.suppress_tokens ([INT32]) into an owned u32 slice,
/// sorted ascending (finalizeCandidates binary-searches it; the masking loop
/// in finalizeLogits is order-independent).
fn loadSuppressTokens(alloc: std.mem.Allocator, g: *const Gguf) ![]const u32 {
    const arr = g.getArr("tokenizer.ggml.suppress_tokens") orelse return &.{};
    const out = try alloc.alloc(u32, arr.len);
    var it = arr.iterate();
    var i: usize = 0;
    while (it.next()) |val| : (i += 1) {
        out[i] = switch (val) {
            .uint => |u| @intCast(u),
            .int => |s| @intCast(@max(@as(i64, 0), s)),
            else => 0,
        };
    }
    std.mem.sort(u32, out, {}, std.sort.asc(u32));
    return out;
}

/// CPU stepper for the engine loop (mirrors engine.CpuModel). Speculative
/// decoding is unsupported (recurrent-free but the per-layer KV cache has no
/// batch-region layout yet).
pub const CpuModel = struct {
    lm: *const Model,
    gpa: std.mem.Allocator,
    cache: PerLayerKvCache,
    /// Global-layer (index 0; theta 1e6 + proportional `rope_freqs` factors) and
    /// local-layer (index 1; theta 1e4) RoPE tables, rebuilt together on growth.
    rope: ops.rope.RopeTables(2),
    last_hidden: []f32,
    max_capacity: usize,
    io: std.Io,
    boundary: ?bnd.Hook = null,

    pub fn init(gpa: std.mem.Allocator, io: std.Io, lm: *const Model, cap: kv_cache_mod.Capacity) !CpuModel {
        const cfg = lm.cfg;
        const dims = try cfg.kvDims(gpa);
        defer gpa.free(dims);
        const rings = try kvRings(cfg, gpa);
        defer gpa.free(rings);
        var cache = try PerLayerKvCache.init(gpa, cap.initial, dims, rings, cap.kv_dtype);
        errdefer cache.deinit(gpa);
        var rope = try ops.rope.RopeTables(2).init(gpa, .{
            .{ .head_dim = cfg.head_dim_global, .theta = cfg.rope_theta, .freq_factors = lm.rope_freqs },
            .{ .head_dim = cfg.head_dim_local, .theta = cfg.rope_theta_local },
        }, cap.initial);
        errdefer rope.deinit(gpa);
        const last_hidden = try gpa.alloc(f32, cfg.hidden);
        if (!ops.matmul.exact_activations) {
            const lins = try lm.deviceLins(gpa);
            defer gpa.free(lins);
            ops.matmul.prepareGgmlPrefill(lins) catch {};
        }
        return .{ .lm = lm, .gpa = gpa, .io = io, .cache = cache, .rope = rope, .last_hidden = last_hidden, .max_capacity = cap.max };
    }

    pub fn capacityMax(self: *const CpuModel) usize {
        return self.max_capacity;
    }

    pub fn ensureCapacity(self: *CpuModel, min_rows: usize) !void {
        const target = (try kv_cache_mod.growPlan(self.cache.capacity, self.max_capacity, min_rows)) orelse return;
        self.cache.grow(self.gpa, target) catch return error.ContextFull;
        self.rope.regrow(self.gpa, target) catch return error.ContextFull;
    }

    pub fn deinit(self: *CpuModel) void {
        self.cache.deinit(self.gpa);
        self.rope.deinit(self.gpa);
        self.gpa.free(self.last_hidden);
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
        try self.lm.forwardCached(io, self.gpa, ids_new, &self.cache, self.rope.get(0), self.rope.get(1), self.last_hidden);
        try ops.matmul.matmul(io, self.gpa, logits, self.last_hidden, 1, self.lm.head, null);
        self.lm.finalizeLogits(logits);
    }

    /// Prefill text tokens (no logits), for interleaving with prefillImage.
    /// Chunked at `prefill_chunk`, the partition `forwardHidden` makes anyway.
    pub fn prefill(self: *CpuModel, ids: []const u32) !void {
        try kv_cache_mod.checkRoom(self.remaining(), ids.len);
        var it = bnd.chunks(ids.len, prefill_chunk);
        while (try it.next(self)) |c| {
            try self.lm.forwardCached(self.io, self.gpa, ids[c.start..][0..c.len], &self.cache, self.rope.get(0), self.rope.get(1), null);
        }
    }

    /// Prefill one image's projected embeddings ([grid_w*grid_h][hidden],
    /// injected UNSCALED, Gemma multiplies only text embeddings by
    /// sqrt(hidden)) at the next sequential positions. grid dims are carried
    /// for interface parity (gemma4 grids are variable, W/48 x H/48).
    pub fn prefillImage(self: *CpuModel, embeds: []const f32, grid_w: usize, grid_h: usize) !void {
        _ = grid_w;
        _ = grid_h;
        try kv_cache_mod.checkRoom(self.remaining(), embeds.len / self.lm.cfg.hidden);
        try bnd.check(self);
        const x = try self.gpa.dupe(f32, embeds);
        defer self.gpa.free(x);
        // Gemma 4 image tokens attend bidirectionally within the block (llama.cpp
        // marks the image span non-causal); Muse Glimmer's are ordinary causal rows.
        try self.lm.forwardHidden(self.io, self.gpa, x, &self.cache, self.rope.get(0), self.rope.get(1), null, self.lm.cfg.variant == .gemma4);
    }
};

// --- tests -----------------------------------------------------------------

// Config + weight wiring against the real Gemma 4 12B checkpoint; skipped when
// absent. Load-only, generation is validated end-to-end via tp-llm against
// llama.cpp (a Debug 12B forward is too slow for the suite).
test "gemma4 loads from real gemma4-12b gguf" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const path = "/home/qt/genai/lmstudio/models/gemma-4-12b-it-qat-q4_0.gguf";
    std.Io.Dir.cwd().access(io, path, .{}) catch return error.SkipZigTest;

    var g = try Gguf.open(gpa, io, path);
    defer g.deinit();
    var lm = try Model.load(gpa, &g);
    defer lm.deinit();

    const cfg = lm.cfg;
    try std.testing.expectEqual(@as(usize, 48), cfg.n_layers);
    try std.testing.expectEqual(@as(usize, 3840), cfg.hidden);
    try std.testing.expectEqual(@as(usize, 16), cfg.n_heads);
    try std.testing.expectEqual(@as(usize, 15360), cfg.intermediate);
    try std.testing.expectEqual(@as(usize, 262144), cfg.vocab);
    try std.testing.expectEqual(@as(usize, 512), cfg.head_dim_global);
    try std.testing.expectEqual(@as(usize, 1), cfg.n_kv_global);
    try std.testing.expectEqual(@as(usize, 256), cfg.head_dim_local);
    try std.testing.expectEqual(@as(usize, 8), cfg.n_kv_local);
    try std.testing.expectEqual(@as(usize, 6), cfg.swa_pattern);
    try std.testing.expectEqual(@as(usize, 1024), cfg.sliding_window);
    try std.testing.expectEqual(@as(f64, 1e6), cfg.rope_theta);
    try std.testing.expectEqual(@as(f64, 10000.0), cfg.rope_theta_local);
    try std.testing.expectEqual(@as(f32, 30.0), cfg.final_logit_softcap);
    // Layers 5, 11, ... global; the rest local.
    try std.testing.expect(!cfg.isGlobal(0) and cfg.isGlobal(5) and !cfg.isGlobal(6) and cfg.isGlobal(47));
    // Per-layer widths.
    try std.testing.expectEqual(@as(usize, 4096), cfg.qDim(0)); // local: 16*256
    try std.testing.expectEqual(@as(usize, 2048), cfg.kvDim(0)); // local: 8*256
    try std.testing.expectEqual(@as(usize, 8192), cfg.qDim(5)); // global: 16*512
    try std.testing.expectEqual(@as(usize, 512), cfg.kvDim(5)); // global: 1*512
    // Tied head; rope freq factors present; suppress tokens loaded.
    try std.testing.expectEqual(lm.embed.bytes.ptr, lm.head.bytes.ptr);
    try std.testing.expectEqual(@as(usize, 256), lm.rope_freqs.len); // 512/2
    try std.testing.expect(lm.suppress_tokens.len >= 1);
    try std.testing.expectEqual(@as(usize, 256), lm.layers[0].q_norm.len);
    try std.testing.expectEqual(@as(usize, 512), lm.layers[5].q_norm.len);
}

// The gemma4_cuda GPU sampling path selects top-k over RAW device logits and
// finalizes only the downloaded candidates on the host. Every finalized
// candidate value must be BIT-identical to the full-vocab CPU path
// (finalizeLogits + sample.applyPenalties), same tanh, same formula order.
test "finalizeCandidatesRaw matches the full-vocab finalize + penalties path" {
    const gpa = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0xF1A4);
    const rand = prng.random();
    const vocab = 4096;
    const softcap: f32 = 30.0;
    const suppress = [_]u32{ 5, 100, 2000 }; // sorted, incl. one also-penalized id
    const sp: sample.Params = .{ .repeat_penalty = 1.3, .presence_penalty = 0.4, .frequency_penalty = 0.17 };
    const recent = [_]u32{ 9, 40, 9, 2000, 7, 9 }; // repeats (count 3) + a suppressed id

    const raw = try gpa.alloc(f32, vocab);
    defer gpa.free(raw);
    for (raw) |*v| v.* = rand.floatNorm(f32) * 8.0;

    // Full-vocab CPU reference: finalizeLogits math, then applyPenalties.
    const ref = try gpa.dupe(f32, raw);
    defer gpa.free(ref);
    for (ref) |*v| v.* = softcap * std.math.tanh(v.* / softcap);
    for (suppress) |id| ref[id] = -std.math.inf(f32);
    sample.applyPenalties(ref, &recent, sp);

    // Candidate path over a full-vocab "superset", every value bit-identical.
    const ids = try gpa.alloc(u32, vocab);
    defer gpa.free(ids);
    for (ids, 0..) |*d, i| d.* = @intCast(i);
    const got = try gpa.dupe(f32, raw);
    defer gpa.free(got);
    var scratch: [sample.max_penalty_window]sample.PenaltyEntry = undefined;
    finalizeCandidatesRaw(1.0, softcap, &suppress, ids, got, sample.collectPenalties(&recent, sp, &scratch), sp);
    try std.testing.expectEqualSlices(f32, ref, got);
}

// Config + weight wiring against the real Muse Glimmer 30B GGUF; skipped when
// absent. Load-only: generation is validated through tp-llm against llama.cpp.
test "muse glimmer loads from real muse-glimmer gguf" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const path = "/mnt/watch/models/llm/TheDrummer/Amuse-Glummer-30B-v1-GGUF/TheDrummer_Amuse-Glummer-30B-v1-Q4_K_M.gguf";
    try @import("../test_gate.zig").requireModelFile(io, path);

    var g = try Gguf.open(gpa, io, path);
    defer g.deinit();
    var lm = try Model.load(gpa, &g);
    defer lm.deinit();

    const cfg = lm.cfg;
    try std.testing.expectEqual(Variant.muse_glimmer, cfg.variant);
    try std.testing.expectEqual(@as(usize, 52), cfg.n_layers);
    try std.testing.expectEqual(@as(usize, 6656), cfg.hidden);
    try std.testing.expectEqual(@as(usize, 32), cfg.n_heads);
    try std.testing.expectEqual(@as(usize, 2), cfg.n_kv_local);
    try std.testing.expectEqual(@as(usize, 2), cfg.n_kv_global);
    try std.testing.expectEqual(@as(usize, 128), cfg.head_dim_local);
    try std.testing.expectEqual(@as(usize, 128), cfg.head_dim_global);
    try std.testing.expectEqual(@as(usize, 19968), cfg.intermediate);
    try std.testing.expectEqual(@as(usize, 202048), cfg.vocab);
    try std.testing.expectEqual(@as(usize, 4), cfg.swa_pattern);
    try std.testing.expectEqual(@as(usize, 2048), cfg.sliding_window);
    try std.testing.expectEqual(@as(f64, 500000.0), cfg.rope_theta);
    try std.testing.expectEqual(@as(f32, 20.0), cfg.final_logit_softcap);
    try std.testing.expectApproxEqAbs(@as(f32, 0.19611613), cfg.output_multiplier, 1e-6);
    try std.testing.expect(cfg.embed_norm and cfg.attn_gate and cfg.nope_global);
    try std.testing.expectApproxEqAbs(@as(f32, 1e-8), cfg.post_norm_eps, 1e-12);
    try std.testing.expect(!cfg.isGlobal(0) and cfg.isGlobal(3) and !cfg.isGlobal(4) and cfg.isGlobal(51));
    try std.testing.expectEqual(@as(usize, 0), lm.rope_freqs.len);
    try std.testing.expect(lm.layers[0].attn_gate != null);
    try std.testing.expectApproxEqAbs(@as(f32, 3.87), lm.layers[0].q_norm[0], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), lm.layers[0].k_norm[0], 1e-6);
    try std.testing.expectEqual(@as(f32, 1.0), lm.layers[0].out_scale);
    try std.testing.expectEqual(@as(usize, 128), lm.layers[0].q_norm.len);
}

test "maxBatch: the image budget only ever raises the batch, never lowers it" {
    // maxBatch is the CEILING an image block may reach. What a text-only session
    // actually allocates is `textBufRows` in the stepper; this pins the other
    // half, that a budget below the text chunk cannot shrink the batch under it.
    var cfg: Config = undefined;
    cfg.image_budget = 0;
    try std.testing.expectEqual(prefill_chunk, cfg.maxBatch());

    // A tower's budget wins only when it exceeds the text chunk; a small one
    // must not SHRINK the batch below what text prefill already needs.
    cfg.image_budget = 70;
    try std.testing.expectEqual(prefill_chunk, cfg.maxBatch());
    cfg.image_budget = 1120;
    try std.testing.expectEqual(@as(usize, 1120), cfg.maxBatch());
}
