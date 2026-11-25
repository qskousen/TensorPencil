//! Nemotron-H MoE (GGUF arch "nemotron_h_moe"): a stack of pre-RMSNorm residual blocks,
//! each one of Mamba2, causal attention or a routed MoE FFN. Ported from transformers'
//! modeling_nemotron_h.py; llama.cpp's nemotron-h.cpp is the reference for the GGUF side.
//! Nemotron-Labs-Image is this trunk writing images as codebook tokens (`nemotron_image.zig`).
//!
//! Conventions that are silent wrong answers:
//! - A block's kind comes from the per-block arrays: head_count_kv > 0 is attention,
//!   feed_forward_length > 0 is MoE, both zero is Mamba2.
//! - Attention has no positional encoding, though the GGUF carries rope keys.
//! - ssm_in's rows are [z | x B C | dt]; the conv runs over x, B and C only.
//! - B and C are per group: head h reads group h / (heads / groups).
//! - The gated norm multiplies by silu(z) BEFORE the RMS norm, which is per group of
//!   inner / groups channels.
//! - The GGUF's ssm_a is already -exp(A_log).
//! - Experts are up -> relu^2 -> down with no gate, routed by sigmoid plus the correction
//!   bias, the top-k weights normalized and then scaled (2.5); a shared expert of the same
//!   form is added to every token.

const std = @import("std");
const tp_core = @import("tp_core");
const ops = @import("tp_ops");
const moe = @import("moe.zig");
const ssm = @import("ssm.zig");
const qwen3 = @import("qwen3.zig");
const kv_cache_mod = tp_core.kv_cache;
const bnd = @import("tp_runtime").boundary;

const Gguf = tp_core.gguf.Gguf;
const Weight = ops.matmul.Weight;
const KvCache = kv_cache_mod.KvCache;

pub const arch_name = "nemotron_h_moe";

pub const Kind = enum { mamba, attn, moe };

pub const max_layers = 256;

pub const Config = struct {
    n_layers: usize,
    hidden: usize,
    vocab: usize,
    rms_eps: f32,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    conv_kernel: usize,
    mamba: ssm.Mamba2,
    n_experts: usize,
    n_experts_used: usize,
    expert_ff: usize,
    shared_ff: usize,
    routing: moe.Routing,
    kinds: [max_layers]Kind,
    /// A block's index among the blocks of its kind: its KV slot or recurrent state.
    slots: [max_layers]u16,

    pub fn kind(self: *const Config, l: usize) Kind {
        return self.kinds[l];
    }

    pub fn count(self: *const Config, k: Kind) usize {
        var n: usize = 0;
        for (self.kinds[0..self.n_layers]) |x| n += @intFromBool(x == k);
        return n;
    }

    pub fn qDim(self: *const Config) usize {
        return self.n_heads * self.head_dim;
    }

    pub fn kvDim(self: *const Config) usize {
        return self.n_kv_heads * self.head_dim;
    }

    /// x, B and C: what the conv runs over.
    pub fn convChannels(self: *const Config) usize {
        return self.mamba.inner() + 2 * self.mamba.groups * self.mamba.state;
    }

    pub fn inProjRows(self: *const Config) usize {
        return self.mamba.inner() + self.convChannels() + self.mamba.heads;
    }

    pub fn convStateLen(self: *const Config) usize {
        return self.convChannels() * (self.conv_kernel - 1);
    }

    pub fn detect(g: *const Gguf) !Config {
        const arch = g.getStr("general.architecture") orelse return error.UnknownModelConfig;
        if (!std.mem.eql(u8, arch, arch_name)) return error.UnknownModelConfig;
        const key = struct {
            fn f(gg: *const Gguf, comptime name: []const u8) !usize {
                return @intCast(gg.getUint(arch_name ++ "." ++ name) orelse return error.UnknownModelConfig);
            }
        }.f;
        const n_layers = try key(g, "block_count");
        if (n_layers == 0 or n_layers > max_layers) return error.UnsupportedModelConfig;
        if ((g.getUint(arch_name ++ ".nextn_predict_layers") orelse 0) != 0) return error.UnsupportedModelConfig;
        const embed = g.get("embed_tokens.weight") orelse return error.MissingTensor;
        const eshape = embed.info.shape.slice();
        if (eshape.len != 2) return error.ShapeMismatch;

        var kv_heads: [max_layers]usize = undefined;
        var ff: [max_layers]usize = undefined;
        try perLayer(g, arch_name ++ ".attention.head_count_kv", kv_heads[0..n_layers]);
        try perLayer(g, arch_name ++ ".feed_forward_length", ff[0..n_layers]);

        var cfg: Config = .{
            .n_layers = n_layers,
            .hidden = try key(g, "embedding_length"),
            .vocab = eshape[0],
            .rms_eps = @floatCast(g.getFloat(arch_name ++ ".attention.layer_norm_rms_epsilon") orelse return error.UnknownModelConfig),
            .n_heads = try key(g, "attention.head_count"),
            .n_kv_heads = 0,
            .head_dim = try key(g, "attention.key_length"),
            .conv_kernel = try key(g, "ssm.conv_kernel"),
            .mamba = .{
                .heads = try key(g, "ssm.time_step_rank"),
                .head_dim = 0,
                .groups = try key(g, "ssm.group_count"),
                .state = try key(g, "ssm.state_size"),
            },
            .n_experts = try key(g, "expert_count"),
            .n_experts_used = try key(g, "expert_used_count"),
            .expert_ff = try key(g, "expert_feed_forward_length"),
            .shared_ff = try key(g, "expert_shared_feed_forward_length"),
            .routing = .{
                .gating = .sigmoid,
                .normalize = g.getBool(arch_name ++ ".expert_weights_norm") orelse false,
                .scale = @floatCast(g.getFloat(arch_name ++ ".expert_weights_scale") orelse 1),
            },
            .kinds = undefined,
            .slots = undefined,
        };
        if (try key(g, "attention.value_length") != cfg.head_dim) return error.UnsupportedModelConfig;
        const inner = try key(g, "ssm.inner_size");
        const m = cfg.mamba;
        if (m.heads == 0 or m.groups == 0 or inner % m.heads != 0 or m.heads % m.groups != 0) return error.UnsupportedModelConfig;
        cfg.mamba.head_dim = inner / m.heads;
        if (cfg.conv_kernel < 2) return error.UnsupportedModelConfig;
        if ((g.getUint(arch_name ++ ".expert_group_count") orelse 1) != 1) return error.UnsupportedModelConfig;
        if ((g.getUint(arch_name ++ ".expert_shared_count") orelse 1) != 1) return error.UnsupportedModelConfig;

        var seen: [3]u16 = .{ 0, 0, 0 };
        for (0..n_layers) |l| {
            const k: Kind = if (kv_heads[l] > 0) .attn else if (ff[l] > 0) .moe else .mamba;
            if (k == .attn) {
                if (cfg.n_kv_heads != 0 and cfg.n_kv_heads != kv_heads[l]) return error.UnsupportedModelConfig;
                cfg.n_kv_heads = kv_heads[l];
            }
            if (k == .moe and ff[l] != cfg.expert_ff) return error.UnsupportedModelConfig;
            cfg.kinds[l] = k;
            cfg.slots[l] = seen[@backingInt(k)];
            seen[@backingInt(k)] += 1;
        }
        if (cfg.n_kv_heads == 0 or cfg.n_heads % cfg.n_kv_heads != 0) return error.UnsupportedModelConfig;
        if (seen[@backingInt(Kind.moe)] > 0 and (cfg.n_experts == 0 or cfg.n_experts_used == 0 or cfg.n_experts_used > cfg.n_experts))
            return error.UnsupportedModelConfig;
        return cfg;
    }

    /// A per-block key: an array, or one value for every block.
    fn perLayer(g: *const Gguf, name: []const u8, out: []usize) !void {
        if (g.getUint(name)) |v| {
            @memset(out, @intCast(v));
            return;
        }
        const arr = g.getArr(name) orelse return error.UnknownModelConfig;
        if (arr.len != out.len) return error.UnknownModelConfig;
        var it = arr.iterate();
        for (out) |*o| {
            const v = it.next() orelse return error.UnknownModelConfig;
            o.* = switch (v) {
                .uint => |u| @intCast(u),
                .int => |i| if (i < 0) return error.UnknownModelConfig else @intCast(i),
                else => return error.UnknownModelConfig,
            };
        }
    }
};

pub const Mamba = struct {
    norm: []const f32,
    in: Weight,
    /// [channels][kernel], w[0] on the oldest token.
    conv_w: []const f32,
    conv_b: []const f32,
    dt_bias: []const f32,
    a: []const f32,
    d: []const f32,
    /// [inner], applied per group.
    ssm_norm: []const f32,
    out: Weight,
};

pub const Attn = struct {
    norm: []const f32,
    q: Weight,
    k: Weight,
    v: Weight,
    o: Weight,
};

pub const Moe = struct {
    norm: []const f32,
    router: Weight,
    bias: []const f32,
    up: []Weight,
    down: []Weight,
    shared_up: Weight,
    shared_down: Weight,

    pub fn bank(self: Moe) moe.Bank {
        return .{ .act = .relu2, .up = self.up, .down = self.down };
    }
};

pub const Layer = union(Kind) {
    mamba: Mamba,
    attn: Attn,
    moe: Moe,
};

pub const Model = struct {
    arena: std.heap.ArenaAllocator,
    cfg: Config,
    embed: Weight,
    head: Weight,
    final_norm: []const f32,
    layers: []Layer,

    /// The weights are views into `g`'s mapping, which must outlive the model.
    pub fn load(gpa: std.mem.Allocator, g: *const Gguf) !Model {
        const cfg = try Config.detect(g);
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const a = arena.allocator();
        const embed = try matrix(g, "embed_tokens.weight", cfg.vocab, cfg.hidden);
        const head = try matrix(g, "lm_head.weight", cfg.vocab, cfg.hidden);
        const final_norm = try vector(a, g, "norm.weight", cfg.hidden);
        const layers = try a.alloc(Layer, cfg.n_layers);
        const m = cfg.mamba;
        var buf: [96]u8 = undefined;
        for (layers, 0..) |*layer, l| {
            const n = struct {
                fn f(b: []u8, i: usize, suffix: []const u8) ![]const u8 {
                    return std.mem.print(b, "layers.{d}.{s}", .{ i, suffix });
                }
            }.f;
            const norm = try vector(a, g, try n(&buf, l, "input_layernorm.weight"), cfg.hidden);
            layer.* = switch (cfg.kind(l)) {
                .mamba => .{ .mamba = .{
                    .norm = norm,
                    .in = try matrix(g, try n(&buf, l, "ssm_in.weight"), cfg.inProjRows(), cfg.hidden),
                    .conv_w = try vector(a, g, try n(&buf, l, "ssm_conv1d.weight"), cfg.convChannels() * cfg.conv_kernel),
                    .conv_b = try vector(a, g, try n(&buf, l, "ssm_conv1d.bias"), cfg.convChannels()),
                    .dt_bias = try vector(a, g, try n(&buf, l, "ssm_dt.bias"), m.heads),
                    .a = try vector(a, g, try n(&buf, l, "ssm_a"), m.heads),
                    .d = try vector(a, g, try n(&buf, l, "ssm_d"), m.heads),
                    .ssm_norm = try vector(a, g, try n(&buf, l, "ssm_norm.weight"), m.inner()),
                    .out = try matrix(g, try n(&buf, l, "ssm_out.weight"), cfg.hidden, m.inner()),
                } },
                .attn => .{ .attn = .{
                    .norm = norm,
                    .q = try matrix(g, try n(&buf, l, "self_attn.q_proj.weight"), cfg.qDim(), cfg.hidden),
                    .k = try matrix(g, try n(&buf, l, "self_attn.k_proj.weight"), cfg.kvDim(), cfg.hidden),
                    .v = try matrix(g, try n(&buf, l, "self_attn.v_proj.weight"), cfg.kvDim(), cfg.hidden),
                    .o = try matrix(g, try n(&buf, l, "self_attn.o_proj.weight"), cfg.hidden, cfg.qDim()),
                } },
                .moe => .{ .moe = .{
                    .norm = norm,
                    .router = try moe.loadRouter(a, g, try n(&buf, l, "ffn_gate_inp.weight"), cfg.n_experts, cfg.hidden),
                    .bias = try vector(a, g, try n(&buf, l, "exp_probs_b.bias"), cfg.n_experts),
                    .up = try moe.loadExperts(a, g, try n(&buf, l, "ffn_up_exps.weight"), cfg.n_experts, cfg.expert_ff, cfg.hidden),
                    .down = try moe.loadExperts(a, g, try n(&buf, l, "ffn_down_exps.weight"), cfg.n_experts, cfg.hidden, cfg.expert_ff),
                    .shared_up = try matrix(g, try n(&buf, l, "ffn_up_shexp.weight"), cfg.shared_ff, cfg.hidden),
                    .shared_down = try matrix(g, try n(&buf, l, "ffn_down_shexp.weight"), cfg.hidden, cfg.shared_ff),
                } },
            };
        }
        return .{ .arena = arena, .cfg = cfg, .embed = embed, .head = head, .final_norm = final_norm, .layers = layers };
    }

    /// Every linear a device forward runs through the linear dispatcher, tagged for its
    /// route check. The routed experts are not among them: they run as one routed GEMV.
    pub fn deviceLins(self: *const Model, alloc: std.mem.Allocator) ![]Weight {
        var lins: std.ArrayList(Weight) = .empty;
        const T = struct {
            fn add(list: *std.ArrayList(Weight), a: std.mem.Allocator, w: Weight, comptime fmt: []const u8, args: anytype) !void {
                var t = w;
                t.tag = try a.print(fmt, args);
                try list.append(a, t);
            }
        };
        for (self.layers, 0..) |layer, l| switch (layer) {
            .mamba => |m| {
                try T.add(&lins, alloc, m.in, "layers.{d}.ssm_in", .{l});
                try T.add(&lins, alloc, m.out, "layers.{d}.ssm_out", .{l});
            },
            .attn => |a| {
                try T.add(&lins, alloc, a.q, "layers.{d}.q", .{l});
                try T.add(&lins, alloc, a.k, "layers.{d}.k", .{l});
                try T.add(&lins, alloc, a.v, "layers.{d}.v", .{l});
                try T.add(&lins, alloc, a.o, "layers.{d}.o", .{l});
            },
            .moe => |e| {
                try T.add(&lins, alloc, e.router, "layers.{d}.router", .{l});
                try T.add(&lins, alloc, e.shared_up, "layers.{d}.shared_up", .{l});
                try T.add(&lins, alloc, e.shared_down, "layers.{d}.shared_down", .{l});
            },
        };
        try T.add(&lins, alloc, self.head, "lm_head", .{});
        return lins.toOwnedSlice(alloc);
    }

    pub fn deinit(self: *Model) void {
        self.arena.deinit();
        self.* = undefined;
    }

    /// Run `ids` through every block at positions [state.len, state.len + ids.len), and
    /// leave the final-normed last `out.len / hidden` rows in `out`.
    pub fn forwardCached(self: *const Model, io: std.Io, gpa: std.mem.Allocator, ids: []const u32, state: *State, out: ?[]f32) !void {
        const cfg = &self.cfg;
        const seq = ids.len;
        if (seq == 0 or seq > state.kv.remaining()) return error.ContextFull;
        const x = try gpa.alloc(f32, seq * cfg.hidden);
        defer gpa.free(x);
        try qwen3.embedTokens(self.embed, ids, x);
        var s = try Scratch.init(gpa, cfg, seq);
        defer s.deinit(gpa);
        for (self.layers, 0..) |*layer, l| try self.layerForward(io, gpa, layer, l, x, seq, state, &s);
        state.kv.commit(seq);
        if (out) |o| {
            const n = o.len / cfg.hidden;
            std.debug.assert(n >= 1 and n <= seq and o.len == n * cfg.hidden);
            ops.norm.rmsNorm(o, x[(seq - n) * cfg.hidden ..][0 .. n * cfg.hidden], self.final_norm, cfg.rms_eps);
        }
    }

    fn layerForward(self: *const Model, io: std.Io, gpa: std.mem.Allocator, layer: *const Layer, l: usize, x: []f32, seq: usize, state: *State, s: *Scratch) !void {
        const cfg = &self.cfg;
        const normed = s.normed[0 .. seq * cfg.hidden];
        const y = s.y[0 .. seq * cfg.hidden];
        const slot = cfg.slots[l];
        switch (layer.*) {
            .mamba => |*ml| {
                ops.norm.rmsNorm(normed, x, ml.norm, cfg.rms_eps);
                try mambaForward(io, gpa, cfg, ml, normed, seq, state.convState(cfg, slot), state.ssmState(cfg, slot), s, y);
            },
            .attn => |*al| {
                ops.norm.rmsNorm(normed, x, al.norm, cfg.rms_eps);
                const q = s.q[0 .. seq * cfg.qDim()];
                const k = s.k[0 .. seq * cfg.kvDim()];
                const v = s.v[0 .. seq * cfg.kvDim()];
                try ops.matmul.matmul(io, gpa, q, normed, seq, al.q, null);
                try ops.matmul.matmul(io, gpa, k, normed, seq, al.k, null);
                try ops.matmul.matmul(io, gpa, v, normed, seq, al.v, null);
                const pos0 = state.kv.len;
                state.kv.write(slot, k, v);
                const attn = s.attn[0 .. seq * cfg.qDim()];
                try ops.attention.attention(io, gpa, attn, q, state.kv.kView(slot, seq), state.kv.vView(slot, seq), .{
                    .seq_q = seq,
                    .seq_kv = pos0 + seq,
                    .n_heads = cfg.n_heads,
                    .n_kv_heads = cfg.n_kv_heads,
                    .head_dim = cfg.head_dim,
                    .causal = true,
                });
                try ops.matmul.matmul(io, gpa, y, attn, seq, al.o, null);
            },
            .moe => |*el| {
                ops.norm.rmsNorm(normed, x, el.norm, cfg.rms_eps);
                try moeForward(io, gpa, cfg, el, normed, seq, s, y);
            },
        }
        for (x, y) |*dst, add| dst.* += add;
    }
};

fn matrix(g: *const Gguf, name: []const u8, rows: usize, cols: usize) !Weight {
    const view = g.get(name) orelse return error.MissingTensor;
    const shape = view.info.shape.slice();
    if (shape.len != 2 or shape[0] != rows or shape[1] != cols) return error.ShapeMismatch;
    return Weight.init(view.bytes, view.info.dtype, rows, cols);
}

fn vector(a: std.mem.Allocator, g: *const Gguf, name: []const u8, len: usize) ![]const f32 {
    const view = g.get(name) orelse return error.MissingTensor;
    if (view.info.elemCount() != len) return error.ShapeMismatch;
    return try view.toF32Alloc(a);
}

fn mambaForward(io: std.Io, gpa: std.mem.Allocator, cfg: *const Config, ml: *const Mamba, normed: []const f32, seq: usize, conv_state: []f32, ssm_state: []f32, s: *Scratch, out: []f32) !void {
    const m = cfg.mamba;
    const inner = m.inner();
    const channels = cfg.convChannels();
    const rows = cfg.inProjRows();
    const proj = s.proj[0 .. seq * rows];
    try ops.matmul.matmul(io, gpa, proj, normed, seq, ml.in, null);
    const y = s.ssm_y[0 .. seq * inner];
    const gs = inner / m.groups;
    for (0..seq) |t| {
        const p = proj[t * rows ..][0..rows];
        const z = p[0..inner];
        const xbc = p[inner..][0..channels];
        const dt_raw = p[inner + channels ..][0..m.heads];
        const conv = s.conv[0..channels];
        ssm.convStep(conv_state, ml.conv_w, ml.conv_b, xbc, conv, channels, cfg.conv_kernel);
        const xs = conv[0..inner];
        const b = conv[inner..][0 .. m.groups * m.state];
        const c = conv[inner + m.groups * m.state ..][0 .. m.groups * m.state];
        const yt = y[t * inner ..][0..inner];
        ssm.mamba2Step(m, ssm_state, xs, b, c, dt_raw, ml.dt_bias, ml.a, ml.d, yt);
        for (yt, z) |*v, zv| v.* *= zv / (1 + @exp(-zv));
        for (0..m.groups) |g| {
            const seg = yt[g * gs ..][0..gs];
            ops.norm.rmsNorm(seg, seg, ml.ssm_norm[g * gs ..][0..gs], cfg.rms_eps);
        }
    }
    try ops.matmul.matmul(io, gpa, out, y, seq, ml.out, null);
}

fn moeForward(io: std.Io, gpa: std.mem.Allocator, cfg: *const Config, el: *const Moe, normed: []const f32, seq: usize, s: *Scratch, out: []f32) !void {
    const used = cfg.n_experts_used;
    const logits = s.route_logits[0 .. seq * cfg.n_experts];
    try ops.matmul.matmul(io, gpa, logits, normed, seq, el.router, null);
    const selected = s.selected[0 .. seq * used];
    const weights = s.selected_weights[0 .. seq * used];
    moe.route(cfg.routing, logits, el.bias, seq, cfg.n_experts, used, selected, weights);
    try moe.forward(io, gpa, el.bank(), normed, seq, used, selected, weights, out, &s.moe);
    const a = s.shared[0 .. seq * cfg.shared_ff];
    try ops.matmul.matmul(io, gpa, a, normed, seq, el.shared_up, null);
    ops.act.relu2(a);
    const sh = s.shared_out[0 .. seq * cfg.hidden];
    try ops.matmul.matmul(io, gpa, sh, a, seq, el.shared_down, null);
    for (out, sh) |*dst, add| dst.* += add;
}

pub const Scratch = struct {
    normed: []f32,
    y: []f32,
    q: []f32,
    k: []f32,
    v: []f32,
    attn: []f32,
    proj: []f32,
    conv: []f32,
    ssm_y: []f32,
    route_logits: []f32,
    selected: []usize,
    selected_weights: []f32,
    shared: []f32,
    shared_out: []f32,
    moe: moe.Scratch,

    const fields = .{ "normed", "y", "q", "k", "v", "attn", "proj", "conv", "ssm_y", "route_logits", "selected", "selected_weights", "shared", "shared_out" };

    pub fn init(gpa: std.mem.Allocator, cfg: *const Config, seq: usize) !Scratch {
        var s: Scratch = undefined;
        inline for (fields) |f| @field(s, f) = &.{};
        s.moe = try moe.Scratch.init(gpa, .{
            .seq = seq,
            .used = @max(cfg.n_experts_used, 1),
            .experts = @max(cfg.n_experts, 1),
            .hidden = cfg.hidden,
            .inner = cfg.expert_ff,
            .out = cfg.hidden,
        });
        errdefer s.deinit(gpa);
        s.normed = try gpa.alloc(f32, seq * cfg.hidden);
        s.y = try gpa.alloc(f32, seq * cfg.hidden);
        s.q = try gpa.alloc(f32, seq * cfg.qDim());
        s.k = try gpa.alloc(f32, seq * cfg.kvDim());
        s.v = try gpa.alloc(f32, seq * cfg.kvDim());
        s.attn = try gpa.alloc(f32, seq * cfg.qDim());
        s.proj = try gpa.alloc(f32, seq * cfg.inProjRows());
        s.conv = try gpa.alloc(f32, cfg.convChannels());
        s.ssm_y = try gpa.alloc(f32, seq * cfg.mamba.inner());
        s.route_logits = try gpa.alloc(f32, seq * cfg.n_experts);
        s.selected = try gpa.alloc(usize, seq * cfg.n_experts_used);
        s.selected_weights = try gpa.alloc(f32, seq * cfg.n_experts_used);
        s.shared = try gpa.alloc(f32, seq * cfg.shared_ff);
        s.shared_out = try gpa.alloc(f32, seq * cfg.hidden);
        return s;
    }

    pub fn deinit(self: *Scratch, gpa: std.mem.Allocator) void {
        inline for (fields) |f| gpa.free(@field(self, f));
        self.moe.deinit(gpa);
        self.* = undefined;
    }
};

/// Everything a sequence carries between forwards: K/V rows for the attention blocks,
/// and each Mamba block's conv tail and SSM state.
pub const State = struct {
    kv: KvCache,
    /// [mamba blocks][channels][kernel - 1]
    conv: []f32,
    /// [mamba blocks][heads][head_dim][state]
    ssm: []f32,

    pub fn init(gpa: std.mem.Allocator, cfg: *const Config, capacity: usize, kv_dtype: kv_cache_mod.KvDtype) !State {
        const n_mamba = cfg.count(.mamba);
        var kv = try KvCache.init(gpa, cfg.count(.attn), capacity, cfg.kvDim(), kv_dtype);
        errdefer kv.deinit(gpa);
        const conv = try gpa.alloc(f32, n_mamba * cfg.convStateLen());
        errdefer gpa.free(conv);
        const ssm_state = try gpa.alloc(f32, n_mamba * cfg.mamba.stateLen());
        var st: State = .{ .kv = kv, .conv = conv, .ssm = ssm_state };
        st.reset();
        return st;
    }

    pub fn deinit(self: *State, gpa: std.mem.Allocator) void {
        self.kv.deinit(gpa);
        gpa.free(self.conv);
        gpa.free(self.ssm);
        self.* = undefined;
    }

    pub fn reset(self: *State) void {
        self.kv.truncate(0);
        @memset(self.conv, 0);
        @memset(self.ssm, 0);
    }

    fn convState(self: *State, cfg: *const Config, slot: usize) []f32 {
        const n = cfg.convStateLen();
        return self.conv[slot * n ..][0..n];
    }

    fn ssmState(self: *State, cfg: *const Config, slot: usize) []f32 {
        const n = cfg.mamba.stateLen();
        return self.ssm[slot * n ..][0..n];
    }
};

/// The CPU stepper: the forward plus the head, over one `State`.
pub const CpuModel = struct {
    lm: *const Model,
    gpa: std.mem.Allocator,
    io: std.Io,
    state: State,
    last_hidden: []f32,
    max_capacity: usize,

    pub fn init(gpa: std.mem.Allocator, io: std.Io, lm: *const Model, cap: kv_cache_mod.Capacity) !CpuModel {
        var state = try State.init(gpa, &lm.cfg, cap.initial, cap.kv_dtype);
        errdefer state.deinit(gpa);
        return .{
            .lm = lm,
            .gpa = gpa,
            .io = io,
            .state = state,
            .last_hidden = try gpa.alloc(f32, lm.cfg.hidden),
            .max_capacity = cap.max,
        };
    }

    pub fn deinit(self: *CpuModel) void {
        self.state.deinit(self.gpa);
        self.gpa.free(self.last_hidden);
        self.* = undefined;
    }

    pub fn cached(self: *const CpuModel) usize {
        return self.state.kv.len;
    }
    pub fn remaining(self: *const CpuModel) usize {
        return self.max_capacity - self.state.kv.len;
    }
    pub fn capacityMax(self: *const CpuModel) usize {
        return self.max_capacity;
    }
    pub fn vocab(self: *const CpuModel) usize {
        return self.lm.cfg.vocab;
    }

    pub fn resetCache(self: *CpuModel) void {
        self.state.reset();
    }

    pub fn ensureCapacity(self: *CpuModel, min_rows: usize) !void {
        const target = (try kv_cache_mod.growPlan(self.state.kv.capacity, self.max_capacity, min_rows)) orelse return;
        self.state.kv.grow(self.gpa, target) catch return error.ContextFull;
    }

    /// Forward `ids` and write the logits of the last one.
    pub fn step(self: *CpuModel, io: std.Io, ids: []const u32, logits: []f32) !void {
        try self.ensureCapacity(self.cached() + ids.len);
        try self.lm.forwardCached(io, self.gpa, ids, &self.state, self.last_hidden);
        try ops.matmul.matmul(io, self.gpa, logits, self.last_hidden, 1, self.lm.head, null);
    }

    /// `step` writing only the logits of vocabulary rows [row0, row0 + logits.len).
    pub fn stepRows(self: *CpuModel, io: std.Io, ids: []const u32, logits: []f32, row0: usize) !void {
        const h = self.lm.head;
        const rb = h.dtype.storageBytes(h.cols);
        try self.ensureCapacity(self.cached() + ids.len);
        try self.lm.forwardCached(io, self.gpa, ids, &self.state, self.last_hidden);
        var rows = h;
        rows.bytes = h.bytes[row0 * rb ..][0 .. logits.len * rb];
        rows.rows = logits.len;
        try ops.matmul.matmul(io, self.gpa, logits, self.last_hidden, 1, rows, null);
    }

    /// Forward `ids` without the head.
    pub fn prefill(self: *CpuModel, ids: []const u32) !void {
        try kv_cache_mod.checkRoom(self.remaining(), ids.len);
        try self.ensureCapacity(self.cached() + ids.len);
        var it = bnd.chunks(ids.len, qwen3.cpu_prefill_chunk);
        while (try it.next(self)) |c| {
            try self.lm.forwardCached(self.io, self.gpa, ids[c.start..][0..c.len], &self.state, null);
        }
    }
};

// Aligned so the f32 tensors inside can be read in place.
const ref_gguf_bytes align(64) = @embedFile("assets/nemotron_h_micro.gguf").*;
const ref_logits_bytes align(64) = @embedFile("assets/nemotron_h_ref.safetensors").*;
const ref_gguf: []const u8 = &ref_gguf_bytes;
const ref_logits: []const u8 = &ref_logits_bytes;

test "Nemotron-H matches transformers' forward, prefilled and then decoded token by token" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var g = try Gguf.initFromSlice(gpa, ref_gguf);
    defer g.deinit();
    var lm = try Model.load(gpa, &g);
    defer lm.deinit();
    try std.testing.expectEqual(@as(usize, 5), lm.cfg.n_layers);
    try std.testing.expectEqualSlices(Kind, &.{ .mamba, .moe, .mamba, .attn, .moe }, lm.cfg.kinds[0..5]);

    var st = try tp_core.safetensors.SafeTensors.initFromSlice(gpa, ref_logits);
    defer st.deinit();
    const ids_view = st.get("ids") orelse return error.MissingTensor;
    const ids: []const i32 = @alignCast(std.mem.bytesAsSlice(i32, ids_view.bytes));
    const want_view = st.get("logits") orelse return error.MissingTensor;
    const want = try want_view.toF32Alloc(gpa);
    defer gpa.free(want);
    const vocab = lm.cfg.vocab;
    try std.testing.expectEqual(ids.len * vocab, want.len);

    var u: [32]u32 = undefined;
    for (ids, 0..) |id, i| u[i] = @intCast(id);
    const n = ids.len;
    const split = 6;

    var model = try CpuModel.init(gpa, io, &lm, .fixed(64));
    defer model.deinit();
    const logits = try gpa.alloc(f32, vocab);
    defer gpa.free(logits);
    // Prefill all but one of the first `split` tokens, then step one at a time, so the
    // batched path hands its state to the decode path.
    try model.prefill(u[0 .. split - 1]);
    for (split - 1..n) |t| {
        try model.step(io, u[t .. t + 1], logits);
        for (logits, want[t * vocab ..][0..vocab]) |got, w| {
            errdefer std.debug.print("position {d}: got {d} want {d}\n", .{ t, got, w });
            try std.testing.expectApproxEqAbs(w, got, 2e-5);
        }
    }

    // And the whole sequence as one batch.
    model.resetCache();
    try model.step(io, u[0..n], logits);
    for (logits, want[(n - 1) * vocab ..][0..vocab]) |got, w| {
        errdefer std.debug.print("one batch: got {d} want {d}\n", .{ got, w });
        try std.testing.expectApproxEqAbs(w, got, 2e-5);
    }
}
