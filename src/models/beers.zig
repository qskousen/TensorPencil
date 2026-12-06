//! Beers (HF `cheers_v2`): Qwen3-VL-4B retrained to denoise pixels, so one model
//! both chats and draws. The checkpoint's `modeling_cheers_v2.py` is the reference;
//! fixtures come from tools/gen_beers_fixtures.py.
//!
//! The state is the image itself, one 768-wide row per 16x16 RGB cell. Each step
//! runs it through the vision tower as a still, splices the merged tokens into the
//! language model after a time token, and turns the image rows' final hidden states
//! into an x0 prediction: the low head at the merged grid, unmerged to cells, gated
//! against the tower's patch embedding, the high head at the cell grid, then the
//! post stack at the 768 pixel channels. There is no VAE and no separate encoder.
//!
//! Text chat is not here: the LM is a plain Qwen3-VL-4B, so it chats through the Qwen3
//! LLM stack on Beers' own template (`llm/model_file.zig`, `jinja.beers_template`).
//!
//! ## Conventions that are silent wrong answers
//!
//! - **The model's t is sigma * 1000.** Clean context images use t = 0.
//! - **The tower sees the raw state** (no normalization), both temporal slots the
//!   same frame, and its deepstack features are never used.
//! - **The gate reads the patch embedding BEFORE the position embedding**, unmerged
//!   to raster order. Its LayerNorms are eps 1e-5; every RMSNorm is 1e-6.
//! - **The low head's output row is channel-major**: index `c * p * p + ph * p + pw`
//!   for the cell `(2 hc + ph, 2 wc + pw)`.
//! - **A head's 2-D RoPE rotates only the first half of the head dim**, split-half,
//!   the first quarter by row and the second by column, at theta 1e4.
//! - **Image rows attend each other in full and the prefix causally**; the time
//!   token before them is causal and does not see them.
//! - **The head predicts x0**, and a step is Euler on `(x - x0) / sigma`.

const std = @import("std");
const tp_core = @import("tp_core");
const ops = @import("tp_ops");
const qwen3 = @import("qwen3.zig");
const h3vit = @import("minimax_h3_vit.zig");
const lin = @import("lin.zig");

const weights_mod = tp_core.weights;
const safetensors = tp_core.safetensors;
const tokenizer_mod = tp_core.tokenizer;
const KvCache = tp_core.kv_cache.KvCache;
const WeightStore = weights_mod.WeightStore;
const Weight = ops.matmul.Weight;
const Freqs = ops.rope.Freqs;

/// Pixels per cell side, and the width of one cell's row (3 * 16 * 16).
pub const cell_px = 16;
pub const cell_dim = 3 * cell_px * cell_px;

pub const rms_eps: f32 = 1e-6;
pub const ln_eps: f32 = 1e-5;
/// The output width `Gate.fc2_rows` pads the one-row gate projection to.
pub const gate_rows = 64;
const head_rope_theta: f32 = 10000.0;

pub const Ids = struct {
    img_pad: u32,
    boi: u32,
    eoi: u32,
    time: u32,
    im_start: u32,
    im_end: u32,
};

pub const HeadConfig = struct {
    dim: usize,
    n_heads: usize,
    n_kv: usize,
    n_layers: usize,
    /// Width of the final projection, 0 for a stack with none (the post stack).
    out: usize,
    /// Prepends a time token, stripped before the projection.
    time_token: bool,

    pub fn headDim(self: HeadConfig) usize {
        return self.dim / self.n_heads;
    }
    pub fn mlp(self: HeadConfig) usize {
        return 4 * self.dim;
    }
    /// Rope frequencies per axis: `arange(0, head_dim / 4, 2)`.
    pub fn ropeFreqs(self: HeadConfig) usize {
        return (self.headDim() / 4 + 1) / 2;
    }
};

pub const Config = struct {
    lm: qwen3.Config,
    vit: h3vit.Config,
    /// Sinusoid width into the two head time embedders, and their output width.
    freq: usize,
    /// Sinusoid width into the time token's embedder.
    time_token_freq: usize,
    low: HeadConfig,
    high: HeadConfig,
    post: HeadConfig,
    /// The low head's unmerge factor: one merged token covers `p x p` cells.
    low_patch: usize = 2,
    gate_bottleneck: usize = 64,
    ids: Ids,

    pub const sft: Config = .{
        .lm = qwen3.Config.vl_4b,
        .vit = h3vit.Config.qwen3vl_4b,
        .freq = 1024,
        .time_token_freq = 256,
        .low = .{ .dim = 2560, .n_heads = 32, .n_kv = 8, .n_layers = 4, .out = 4 * 1024, .time_token = true },
        .high = .{ .dim = 1024, .n_heads = 16, .n_kv = 16, .n_layers = 6, .out = cell_dim, .time_token = true },
        .post = .{ .dim = cell_dim, .n_heads = 16, .n_kv = 16, .n_layers = 3, .out = 0, .time_token = false },
        .ids = real_ids,
    };
};

/// The tensor pair that says "this is Beers": the gate between its low and high heads,
/// and the high head itself.
pub const gate_probe = "cheers_hi_gate.gate_fc1.weight";
pub const head_probe = "diffusion_head_high.diffusion_head_a.0.attn.qkv_proj.weight";

pub fn isCheckpoint(store: WeightStore) bool {
    return store.get(gate_probe) != null and store.get(head_probe) != null;
}

pub fn timeRowsLen(cfg: Config) usize {
    return cfg.lm.hidden + cfg.low.dim + cfg.high.dim;
}

pub const real_ids: Ids = .{
    .img_pad = 151655,
    .boi = 151652,
    .eoi = 151653,
    .time = 151661,
    .im_start = 151644,
    .im_end = 151645,
};

pub const default_steps = 75;
pub const default_shift: f32 = 3.0;
pub const default_cfg: f32 = 4.0;
pub const default_kappa: f32 = 0.35;

/// The prefixes the model was trained under, `GEN_INSTRUCTION_PROMPTS`. The
/// reference draws one at random per render.
pub const instructions = [_][]const u8{
    "请根据以下描述生成一张图片：",
    "根据下面的描述生成图片：",
    "生成图片：",
    "请画一张图：",
    "帮我生成一张图片：",
    "根据描述创建图像：",
    "请根据文字描述绘制图片：",
    "按照以下内容生成图片：",
    "生成一张符合描述的图片：",
    "请为以下内容创作一张图片：",
    "根据提示生成图像：",
    "图片生成：",
    "Generate an image based on the following description: ",
    "Create an image: ",
    "Please generate an image: ",
    "Draw an image based on: ",
    "Create a picture: ",
    "Generate: ",
    "Please draw: ",
    "Create an image from the description: ",
    "Generate a picture: ",
    "Please create an image based on: ",
};

// --- schedule and sampling -------------------------------------------------

const sigma_min: f64 = 0.003 / 1.002;

/// `sigma_schedule.sigmas` plus the trailing 0 the scheduler steps to: `steps + 1`
/// entries descending from 1. `kappa` densifies both ends.
pub fn sigmaSchedule(gpa: std.mem.Allocator, steps: usize, shift: f32, kappa: f32) ![]f32 {
    if (!(kappa >= 0 and kappa < 1)) return error.BadKappa;
    const out = try gpa.alloc(f32, steps + 1);
    const n: f64 = @floatFromInt(steps);
    const k: f64 = kappa;
    const s: f64 = shift;
    for (out[0..steps], 0..) |*o, i| {
        const u = @as(f64, @floatFromInt(i)) / n;
        const x = 1 - (u - k * @sin(2 * std.math.pi * u) / (2 * std.math.pi)) * (1 - sigma_min);
        o.* = @floatCast(s * x / (1 + (s - 1) * x));
    }
    out[steps] = 0;
    return out;
}

/// The initial noise's standard deviation over a `gh x gw` cell grid.
pub fn noiseScale(gh: usize, gw: usize) f32 {
    const n: f64 = @floatFromInt(gh * gw);
    return @floatCast(@min(@sqrt(n / 256.0), 4.0));
}

/// The model's time input for a sigma, rounded as the reference's f32 tensor is.
pub fn timeOf(sigma: f32) f32 {
    return sigma * 1000.0;
}

/// The velocity whose Euler step is the reference's x0 step.
pub fn velocityFromX0(v: []f32, x: []const f32, x0: []const f32, sigma: f32) void {
    for (v, x, x0) |*o, xv, p| o.* = (xv - p) / sigma;
}

/// The guided x0 into `cond` from the conditional, image-only and unconditional
/// predictions. With history images the reference guides text against `img` (its
/// chat skips `uncond` at `image_cfg` 1); without, against `uncond` alone.
pub fn guide(cond: []f32, img: ?[]const f32, uncond: ?[]const f32, cfg: f32, image_cfg: f32) void {
    const i = img orelse {
        for (cond, uncond.?) |*c, u| c.* = u + cfg * (c.* - u);
        return;
    };
    if (image_cfg == 1) {
        for (cond, i) |*c, iv| c.* = iv + cfg * (c.* - iv);
        return;
    }
    for (cond, i, uncond.?) |*c, iv, u| c.* = u + image_cfg * (iv - u) + cfg * (c.* - iv);
}

// --- prompt ----------------------------------------------------------------

/// `_build_gen_prompt_ids`: the user turn holding `instruction ++ prompt`, then the
/// open assistant turn. The image block follows it.
pub fn promptIds(
    gpa: std.mem.Allocator,
    tok: *const tokenizer_mod.Tokenizer,
    ids: Ids,
    prompt: []const u8,
    instruction: []const u8,
) ![]u32 {
    var out: std.ArrayList(u32) = .empty;
    errdefer out.deinit(gpa);
    const text = try std.mem.concat(gpa, u8, &.{ instruction, prompt });
    defer gpa.free(text);
    try out.append(gpa, ids.im_start);
    try tok.encode(gpa, "user\n", &out);
    try tok.encode(gpa, text, &out);
    try out.append(gpa, ids.im_end);
    try tok.encode(gpa, "\n", &out);
    try out.append(gpa, ids.im_start);
    try tok.encode(gpa, "assistant\n", &out);
    return out.toOwnedSlice(gpa);
}

/// The instruction a render uses: the reference draws one at random, here the seed
/// draws it, so a render's parameters reproduce it.
pub fn instructionFor(seed: u64) []const u8 {
    return instructions[seed % instructions.len];
}

/// The tokens before an image's pixels, ending with its `boi`. A null prompt is the
/// reference's unconditional branch, the bare block with no chat turn.
pub fn imagePrefix(gpa: std.mem.Allocator, tok: *const tokenizer_mod.Tokenizer, ids: Ids, prompt: ?[]const u8, instruction: []const u8) ![]u32 {
    const head: []u32 = if (prompt) |p| try promptIds(gpa, tok, ids, p, instruction) else &.{};
    defer gpa.free(head);
    const out = try gpa.alloc(u32, head.len + 1);
    @memcpy(out[0..head.len], head);
    out[head.len] = ids.boi;
    return out;
}

// --- sampler layout --------------------------------------------------------

/// A sampler's planar `[cell_dim][cells]` latent to the model's `[cells][cell_dim]`.
pub fn cellsFromPlanar(out: []f32, z: []const f32, cells: usize) void {
    std.debug.assert(out.len == cells * cell_dim and z.len == out.len);
    for (0..cells) |c| for (0..cell_dim) |k| {
        out[c * cell_dim + k] = z[k * cells + c];
    };
}

/// The inverse of `cellsFromPlanar`.
pub fn planarFromCells(out: []f32, x: []const f32, cells: usize) void {
    std.debug.assert(out.len == cells * cell_dim and x.len == out.len);
    for (0..cells) |c| for (0..cell_dim) |k| {
        out[k * cells + c] = x[c * cell_dim + k];
    };
}

/// One RGB8 pixel per cell, its mean, from a planar sampler latent.
pub fn latentPreviewInto(rgb_out: []u8, z: []const f32, gh: usize, gw: usize) void {
    const cells = gh * gw;
    const px = cell_px * cell_px;
    std.debug.assert(rgb_out.len >= cells * 3 and z.len == cells * cell_dim);
    for (0..cells) |c| for (0..3) |ch| {
        var sum: f32 = 0;
        for (0..px) |k| sum += z[(ch * px + k) * cells + c];
        const u = std.math.clamp(sum / px * 0.5 + 0.5, 0, 1);
        rgb_out[c * 3 + ch] = @intFromFloat(@round(u * 255));
    };
}

// --- weights ---------------------------------------------------------------

const Mlp = struct {
    fc1: Weight,
    fc1_b: []f32,
    fc2: Weight,
    fc2_b: []f32,
    freq: usize,

    /// `fc2(gelu(fc1(sinusoid(t))))`, erf gelu.
    pub fn forward(self: Mlp, io: std.Io, gpa: std.mem.Allocator, t: f32, out: []f32) !void {
        const emb = try gpa.alloc(f32, self.freq);
        defer gpa.free(emb);
        sinusoid(emb, t);
        const mid = try gpa.alloc(f32, self.fc1.rows);
        defer gpa.free(mid);
        try ops.matmul.matmul(io, gpa, mid, emb, 1, self.fc1, self.fc1_b);
        ops.act.geluErf(mid);
        try ops.matmul.matmul(io, gpa, out, mid, 1, self.fc2, self.fc2_b);
    }
};

/// `timestep_embedding`: cos over the first half, sin over the second, at max
/// period 1e4, computed in f32 in the reference's order.
pub fn sinusoid(out: []f32, t: f32) void {
    const half = out.len / 2;
    const half_f: f32 = @floatFromInt(half);
    const neg_log: f32 = @floatCast(-@log(@as(f64, 10000.0)));
    for (0..half) |j| {
        const f = @exp(neg_log * @as(f32, @floatFromInt(j)) / half_f);
        const a = t * f;
        out[j] = @cos(a);
        out[half + j] = @sin(a);
    }
}

pub const Block = struct {
    in_norm: []f32,
    post_norm: []f32,
    qkv: Weight,
    o: Weight,
    q_norm: []f32,
    k_norm: []f32,
    gate_up: Weight,
    down: Weight,
    /// Row views of `qkv` and `gate_up`, for a device forward that runs them apart.
    q: Weight,
    k: Weight,
    v: Weight,
    gate: Weight,
    up: Weight,
};

pub const Head = struct {
    cfg: HeadConfig,
    time_proj: ?Weight,
    time_proj_b: []f32,
    blocks: []Block,
    final_norm: []f32,
    final: ?Weight,
    final_b: []f32,
};

pub const Gate = struct {
    fc1: Weight,
    fc1_b: []f32,
    fc2: Weight,
    fc2_b: []f32,
    /// `fc2` as a `[gate_rows][d]` f32 weight, row 0 its own and the rest zero, so a
    /// device GEMM sees a width it tiles; the gate is column 0 of its output.
    fc2_rows: Weight,
    fc2_rows_b: []f32,
    patch_norm_w: []f32,
    patch_norm_b: []f32,
    ad1: Weight,
    ad1_b: []f32,
    ad2: Weight,
    ad2_b: []f32,
    hi_norm_w: []f32,
    hi_norm_b: []f32,
    out_norm_w: []f32,
    out_norm_b: []f32,
};

const Loader = struct {
    alloc: std.mem.Allocator,
    store: WeightStore,

    fn view(s: Loader, comptime fmt: []const u8, args: anytype) !weights_mod.TensorView {
        var buf: [192]u8 = undefined;
        const nm = try std.mem.print(&buf, fmt, args);
        return s.store.get(nm) orelse {
            std.log.err("beers: missing tensor {s}", .{nm});
            return error.MissingTensor;
        };
    }

    fn vec(s: Loader, comptime fmt: []const u8, args: anytype, len: usize) ![]f32 {
        const v = try s.view(fmt, args);
        if (v.info.elemCount() != len) return error.ShapeMismatch;
        return v.toF32Alloc(s.alloc);
    }

    fn mat(s: Loader, comptime fmt: []const u8, args: anytype, rows: usize, cols: usize) !Weight {
        const v = try s.view(fmt, args);
        if (v.info.elemCount() != rows * cols) return error.ShapeMismatch;
        return Weight.init(v.bytes, v.info.dtype, rows, cols);
    }

    fn mlp(s: Loader, comptime fc1: []const u8, comptime fc2: []const u8, freq: usize, width: usize) !Mlp {
        return .{
            .fc1 = try s.mat(fc1 ++ ".weight", .{}, width, freq),
            .fc1_b = try s.vec(fc1 ++ ".bias", .{}, width),
            .fc2 = try s.mat(fc2 ++ ".weight", .{}, width, width),
            .fc2_b = try s.vec(fc2 ++ ".bias", .{}, width),
            .freq = freq,
        };
    }

    fn head(s: Loader, comptime base: []const u8, comptime blocks: []const u8, c: HeadConfig, adaln: usize) !Head {
        const hd = c.headDim();
        const qkv_rows = (c.n_heads + 2 * c.n_kv) * hd;
        const bs = try s.alloc.alloc(Block, c.n_layers);
        for (bs, 0..) |*b, i| {
            const p = base ++ "." ++ blocks ++ ".{d}.";
            const qkv = try s.mat(p ++ "attn.qkv_proj.weight", .{i}, qkv_rows, c.dim);
            const gate_up = try s.mat(p ++ "mlp.gate_up_proj.weight", .{i}, 2 * c.mlp(), c.dim);
            b.* = .{
                .in_norm = try s.vec(p ++ "input_layernorm.weight", .{i}, c.dim),
                .post_norm = try s.vec(p ++ "post_attention_layernorm.weight", .{i}, c.dim),
                .qkv = qkv,
                .o = try s.mat(p ++ "attn.o_proj.weight", .{i}, c.dim, c.n_heads * hd),
                .q_norm = try s.vec(p ++ "attn.q_norm.weight", .{i}, hd),
                .k_norm = try s.vec(p ++ "attn.k_norm.weight", .{i}, hd),
                .gate_up = gate_up,
                .down = try s.mat(p ++ "mlp.down_proj.weight", .{i}, c.dim, c.mlp()),
                .q = try lin.rowSlice(s.alloc, qkv, 0, c.n_heads * hd),
                .k = try lin.rowSlice(s.alloc, qkv, c.n_heads * hd, c.n_kv * hd),
                .v = try lin.rowSlice(s.alloc, qkv, (c.n_heads + c.n_kv) * hd, c.n_kv * hd),
                .gate = try lin.rowSlice(s.alloc, gate_up, 0, c.mlp()),
                .up = try lin.rowSlice(s.alloc, gate_up, c.mlp(), c.mlp()),
            };
        }
        var h: Head = .{ .cfg = c, .time_proj = null, .time_proj_b = &.{}, .blocks = bs, .final_norm = &.{}, .final = null, .final_b = &.{} };
        if (c.time_token) {
            h.time_proj = try s.mat(base ++ ".time_proj.weight", .{}, c.dim, adaln);
            h.time_proj_b = try s.vec(base ++ ".time_proj.bias", .{}, c.dim);
        }
        if (c.out > 0) {
            h.final_norm = try s.vec(base ++ ".diffusion_head_b.norm_final.weight", .{}, c.dim);
            h.final = try s.mat(base ++ ".diffusion_head_b.linear.weight", .{}, c.out, c.dim);
            h.final_b = try s.vec(base ++ ".diffusion_head_b.linear.bias", .{}, c.out);
        }
        return h;
    }

    fn gate(s: Loader, d: usize, bottleneck: usize) !Gate {
        const p = "cheers_hi_gate.";
        const fc2 = try s.mat(p ++ "gate_fc2.weight", .{}, 1, d);
        const fc2_b = try s.vec(p ++ "gate_fc2.bias", .{}, 1);
        const rows = try s.alloc.alloc(f32, gate_rows * d);
        @memset(rows, 0);
        @memcpy(rows[0..d], try s.vec(p ++ "gate_fc2.weight", .{}, d));
        const rows_b = try s.alloc.alloc(f32, gate_rows);
        @memset(rows_b, 0);
        rows_b[0] = fc2_b[0];
        return .{
            .fc1 = try s.mat(p ++ "gate_fc1.weight", .{}, d, d),
            .fc1_b = try s.vec(p ++ "gate_fc1.bias", .{}, d),
            .fc2 = fc2,
            .fc2_b = fc2_b,
            .fc2_rows = Weight.fromF32(rows, gate_rows, d),
            .fc2_rows_b = rows_b,
            .patch_norm_w = try s.vec(p ++ "patch_info_norm.weight", .{}, d),
            .patch_norm_b = try s.vec(p ++ "patch_info_norm.bias", .{}, d),
            .ad1 = try s.mat(p ++ "hi_adapter_fc1.weight", .{}, bottleneck, d),
            .ad1_b = try s.vec(p ++ "hi_adapter_fc1.bias", .{}, bottleneck),
            .ad2 = try s.mat(p ++ "hi_adapter_fc2.weight", .{}, d, bottleneck),
            .ad2_b = try s.vec(p ++ "hi_adapter_fc2.bias", .{}, d),
            .hi_norm_w = try s.vec(p ++ "hi_info_norm.weight", .{}, d),
            .hi_norm_b = try s.vec(p ++ "hi_info_norm.bias", .{}, d),
            .out_norm_w = try s.vec(p ++ "layer_norm.weight", .{}, d),
            .out_norm_b = try s.vec(p ++ "layer_norm.bias", .{}, d),
        };
    }
};

// --- model -----------------------------------------------------------------

/// Buffers a `predictX0` call copies its stages into, each optional.
pub const Trace = struct {
    /// `[cells][patchDim]`, the tower's input in merged block order.
    patches: ?[]f32 = null,
    /// `[merged][lm.hidden]`.
    vit_merged: ?[]f32 = null,
    /// `[cells][vit.dim]`, merged block order.
    vit_patch: ?[]f32 = null,
    /// `[merged][lm.hidden]`, the final-normed image rows.
    lm_img: ?[]f32 = null,
    /// `[merged][low.out]`.
    low: ?[]f32 = null,
    /// `[cells][high.dim]`, the gate's two inputs (raster) and its output.
    gate_low: ?[]f32 = null,
    gate_patch: ?[]f32 = null,
    gated: ?[]f32 = null,
    /// `[cells][cell_dim]`, before the post stack.
    high: ?[]f32 = null,
};

pub const Model = struct {
    arena: std.heap.ArenaAllocator,
    cfg: Config,
    lm: qwen3.CausalLM,
    vit: h3vit.Vit,
    time_low: Mlp,
    time_high: Mlp,
    time_token: Mlp,
    low: Head,
    high: Head,
    post: Head,
    gate: Gate,

    pub fn load(gpa: std.mem.Allocator, store: WeightStore, cfg: Config) !Model {
        if (cfg.low.out != cfg.low_patch * cfg.low_patch * cfg.high.dim) return error.ShapeMismatch;
        if (cfg.high.out != cfg.post.dim or cfg.post.dim != cell_dim) return error.ShapeMismatch;
        if (cfg.low.dim != cfg.lm.hidden or cfg.vit.dim != cfg.high.dim) return error.ShapeMismatch;

        var lm = try qwen3.CausalLM.loadConfig(gpa, store, cfg.lm);
        errdefer lm.deinit();
        var vit = blk: {
            var vstore = try weights_mod.Prefixed.init(gpa, store, "model.visual.");
            defer vstore.deinit(gpa);
            break :blk try h3vit.Vit.load(gpa, vstore.store(), cfg.vit);
        };
        errdefer vit.deinit();

        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const l: Loader = .{ .alloc = arena.allocator(), .store = store };
        const time_low = try l.mlp("cheers_time_embeddings.low_fc1", "cheers_time_embeddings.low_fc2", cfg.freq, cfg.freq);
        const time_high = try l.mlp("cheers_time_embeddings.high_fc1", "cheers_time_embeddings.high_fc2", cfg.freq, cfg.freq);
        const time_token = try l.mlp("time_token.fc1", "time_token.fc2", cfg.time_token_freq, cfg.lm.hidden);
        const low = try l.head("diffusion_head_low", "diffusion_head_a", cfg.low, cfg.freq);
        const high = try l.head("diffusion_head_high", "diffusion_head_a", cfg.high, cfg.freq);
        const post = try l.head("diffusion_head_high_post", "layers", cfg.post, cfg.freq);
        const gate = try l.gate(cfg.high.dim, cfg.gate_bottleneck);
        return .{
            .arena = arena,
            .cfg = cfg,
            .lm = lm,
            .vit = vit,
            .time_low = time_low,
            .time_high = time_high,
            .time_token = time_token,
            .low = low,
            .high = high,
            .post = post,
            .gate = gate,
        };
    }

    pub fn deinit(self: *Model) void {
        self.vit.deinit();
        self.lm.deinit();
        self.arena.deinit();
        self.* = undefined;
    }

    /// The three rows a step's time `t` contributes, `[lm.hidden | low.dim | high.dim]`:
    /// the LM's time token and the two heads' projected time tokens. A device forward
    /// takes them from here, as they are three one-row MLPs.
    pub fn timeRows(self: *const Model, io: std.Io, gpa: std.mem.Allocator, t: f32, out: []f32) !void {
        const cfg = self.cfg;
        std.debug.assert(out.len == timeRowsLen(cfg));
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const a = arena.allocator();
        const t_low = try a.alloc(f32, cfg.freq);
        const t_high = try a.alloc(f32, cfg.freq);
        try self.time_token.forward(io, a, t, out[0..cfg.lm.hidden]);
        try self.time_low.forward(io, a, t, t_low);
        try self.time_high.forward(io, a, t, t_high);
        const lo = out[cfg.lm.hidden..][0..cfg.low.dim];
        const hi = out[cfg.lm.hidden + cfg.low.dim ..][0..cfg.high.dim];
        try ops.matmul.matmul(io, a, lo, t_low, 1, self.low.time_proj.?, self.low.time_proj_b);
        try ops.matmul.matmul(io, a, hi, t_high, 1, self.high.time_proj.?, self.high.time_proj_b);
    }

    /// One x0 prediction for the state `x` (`[gh * gw][cell_dim]`) at model time `t`
    /// under `cond`, into `out` (same shape).
    pub fn predictX0(
        self: *const Model,
        io: std.Io,
        gpa: std.mem.Allocator,
        cond: *Cond,
        x: []const f32,
        t: f32,
        out: []f32,
        trace: ?*const Trace,
    ) !void {
        const cfg = self.cfg;
        const gh = cond.gh;
        const gw = cond.gw;
        const cells = gh * gw;
        const p = cfg.low_patch;
        const merged = cells / (p * p);
        std.debug.assert(x.len == cells * cell_dim and out.len == x.len);
        const tr: Trace = if (trace) |t_| t_.* else .{};

        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const a = arena.allocator();

        const t_low = try a.alloc(f32, cfg.freq);
        const t_high = try a.alloc(f32, cfg.freq);
        const t_tok = try a.alloc(f32, cfg.lm.hidden);
        try self.time_low.forward(io, a, t, t_low);
        try self.time_high.forward(io, a, t, t_high);
        try self.time_token.forward(io, a, t, t_tok);

        // The tower.
        const patches = try a.alloc(f32, cells * cfg.vit.patchDim());
        try statePatches(a, cfg.vit, x, gh, gw, patches);
        if (tr.patches) |d| @memcpy(d, patches);
        const pe = try a.alloc(f32, cells * cfg.vit.dim);
        var enc = try h3vit.encodeWith(&self.vit, io, a, patches, gh, gw, .{ .deepstack = false, .patch_embed = pe });
        defer enc.deinit(a);
        std.debug.assert(enc.tokens == merged);
        if (tr.vit_merged) |d| @memcpy(d, enc.merged);
        if (tr.vit_patch) |d| @memcpy(d, pe);

        // The language model: the time token alone, then the image block over it.
        const hidden = try a.alloc(f32, merged * cfg.lm.hidden);
        try cond.forward(io, a, &self.lm, t_tok, enc.merged, hidden);
        if (tr.lm_img) |d| @memcpy(d, hidden);

        const low = try a.alloc(f32, merged * cfg.low.out);
        try headForward(&self.low, io, a, hidden, merged, t_low, gw / p, low);
        if (tr.low) |d| @memcpy(d, low);

        const gd = cfg.high.dim;
        const unmerged = try a.alloc(f32, cells * gd);
        unmergeLow(unmerged, low, gh, gw, p, gd);
        const raster = try a.alloc(f32, cells * gd);
        h3vitUnmerge(raster, pe, gh, gw, cfg.vit.merge, gd);
        if (tr.gate_low) |d| @memcpy(d, unmerged);
        if (tr.gate_patch) |d| @memcpy(d, raster);
        const gated = try a.alloc(f32, cells * gd);
        try gateForward(&self.gate, io, a, unmerged, raster, cells, gated);
        if (tr.gated) |d| @memcpy(d, gated);

        const high = try a.alloc(f32, cells * cell_dim);
        try headForward(&self.high, io, a, gated, cells, t_high, gw, high);
        if (tr.high) |d| @memcpy(d, high);
        try headForward(&self.post, io, a, high, cells, null, gw, out);
    }
};

/// A clean image in a chat sequence: its tower rows `[merged][lm.hidden]` (`encodeImage`)
/// and its grid in cells.
pub const BlockImage = struct { rows: []const f32, gh: usize, gw: usize };

/// The image blocks of `ids`, one per run of `img_pad`, each opened by `boi, time` and
/// closed by `eoi`, holding `images` in order.
pub fn imageSpans(gpa: std.mem.Allocator, ids: []const u32, tok: Ids, images: []const BlockImage) ![]h3vit.ImageSpan {
    var spans: std.ArrayList(h3vit.ImageSpan) = .empty;
    errdefer spans.deinit(gpa);
    var i: usize = 0;
    while (i < ids.len) : (i += 1) {
        if (ids[i] != tok.img_pad) continue;
        var j = i;
        while (j < ids.len and ids[j] == tok.img_pad) j += 1;
        if (spans.items.len == images.len) return error.ImageCountMismatch;
        const img = images[spans.items.len];
        if (i < 2 or ids[i - 2] != tok.boi or ids[i - 1] != tok.time or j == ids.len or ids[j] != tok.eoi) return error.BadImageBlock;
        if (img.gh % 2 != 0 or img.gw % 2 != 0 or j - i != (img.gh / 2) * (img.gw / 2)) return error.BadImageBlock;
        try spans.append(gpa, .{ .index = i, .size = j - i, .grid_h = img.gh, .grid_w = img.gw });
        i = j;
    }
    if (spans.items.len != images.len) return error.ImageCountMismatch;
    return spans.toOwnedSlice(gpa);
}

/// M-RoPE positions `[3][n]` for a sequence holding `spans`, and the position the row
/// after it takes: text counts on after a block from its start plus its span, so the
/// two drift apart from the row index.
fn chatPositions(gpa: std.mem.Allocator, n: usize, spans: []const h3vit.ImageSpan) !struct { pos: []f32, next: usize } {
    const all = try gpa.alloc(f32, 3 * (n + 1));
    defer gpa.free(all);
    try h3vit.mropePositions(all, n + 1, spans);
    const pos = try gpa.alloc(f32, 3 * n);
    for (0..3) |ax| @memcpy(pos[ax * n ..][0..n], all[ax * (n + 1) ..][0..n]);
    return .{ .pos = pos, .next = @intFromFloat(all[n]) };
}

/// Positions `[3][seq]` for an image block after an `n_prefix`-row prefix, `seq =
/// n_prefix + 1 + merged`: the time token at `time_pos`, the block after it. The prefix
/// rows are left at their row index; their K/V arrive already rotated.
pub fn blockPositions(gpa: std.mem.Allocator, out: []f32, n_prefix: usize, time_pos: usize, gh: usize, gw: usize) !void {
    const merged = (gh / 2) * (gw / 2);
    const seq = n_prefix + 1 + merged;
    std.debug.assert(out.len == 3 * seq);
    const vseq = time_pos + 1 + merged;
    const v = try gpa.alloc(f32, 3 * vseq);
    defer gpa.free(v);
    try h3vit.mropePositions(v, vseq, &.{.{ .index = time_pos + 1, .size = merged, .grid_h = gh, .grid_w = gw }});
    for (0..3) |ax| {
        for (0..n_prefix) |r| out[ax * seq + r] = @floatFromInt(r);
        @memcpy(out[ax * seq + n_prefix ..][0 .. 1 + merged], v[ax * vseq + time_pos ..][0 .. 1 + merged]);
    }
}

/// A chat sequence's K/V as `[layer][k, v][seq][kv_dim]`, the form a pipeline `Cond`
/// carries: every `time` token a clean time row (t = 0), every `img_pad` run the next
/// image's rows seeing each other in full, positions across the blocks as the reference
/// lays them out. Returns the K/V and the position the next row takes.
pub fn prefillChat(model: *const Model, io: std.Io, gpa: std.mem.Allocator, ids: []const u32, images: []const BlockImage) !struct { kv: []f32, next_pos: usize } {
    var cache = try KvCache.init(gpa, model.cfg.lm.n_layers, ids.len, model.cfg.lm.kvDim(), .f32);
    defer cache.deinit(gpa);
    const next_pos = try forwardChat(model, io, gpa, &cache, ids, images, null);
    const lm = model.cfg.lm;
    const n = ids.len;
    const kvd = lm.kvDim();
    const out = try gpa.alloc(f32, lm.n_layers * 2 * n * kvd);
    for (0..lm.n_layers) |l| {
        @memcpy(out[(2 * l) * n * kvd ..][0 .. n * kvd], cache.k[l * n * kvd ..][0 .. n * kvd]);
        @memcpy(out[(2 * l + 1) * n * kvd ..][0 .. n * kvd], cache.v[l * n * kvd ..][0 .. n * kvd]);
    }
    return .{ .kv = out, .next_pos = next_pos };
}

/// `prefillChat` for a prefix with no images; its next position is its length.
pub fn prefill(model: *const Model, io: std.Io, gpa: std.mem.Allocator, prefix: []const u32) ![]f32 {
    return (try prefillChat(model, io, gpa, prefix, &.{})).kv;
}

/// `ids` through the LM into an empty `cache` sized to hold them, the last row's
/// final-normed hidden state into `last` if given. Returns the next position.
pub fn forwardChat(model: *const Model, io: std.Io, gpa: std.mem.Allocator, cache: *KvCache, ids: []const u32, images: []const BlockImage, last: ?[]f32) !usize {
    const lm = model.cfg.lm;
    const n = ids.len;
    std.debug.assert(cache.len == 0 and n > 0);
    const spans = try imageSpans(gpa, ids, model.cfg.ids, images);
    defer gpa.free(spans);
    const p = try chatPositions(gpa, n, spans);
    defer gpa.free(p.pos);
    var freqs = try ops.rope.mropeInterleavedFreqs(gpa, p.pos, n, qwen3.head_dim, lm.rope_dims, lm.rope_theta);
    defer freqs.deinit(gpa);

    const x = try gpa.alloc(f32, n * lm.hidden);
    defer gpa.free(x);
    try qwen3.embedTokens(model.lm.embed, ids, x);
    if (std.mem.findScalar(u32, ids, model.cfg.ids.time) != null) {
        const t0 = try gpa.alloc(f32, lm.hidden);
        defer gpa.free(t0);
        try model.time_token.forward(io, gpa, 0, t0);
        for (ids, 0..) |id, r| if (id == model.cfg.ids.time) @memcpy(x[r * lm.hidden ..][0..lm.hidden], t0);
    }
    for (spans, images) |sp, img| {
        if (img.rows.len != sp.size * lm.hidden) return error.ShapeMismatch;
        @memcpy(x[sp.index * lm.hidden ..][0..img.rows.len], img.rows);
    }

    // Causal runs between the blocks, each block one bidirectional batch.
    var at: usize = 0;
    for (spans) |sp| {
        if (sp.index > at) try model.lm.forwardEmbedsCached(io, gpa, x[at * lm.hidden .. sp.index * lm.hidden], cache, freqs, false, null);
        const end = sp.index + sp.size;
        const o = if (last != null and end == n) last else null;
        try model.lm.forwardEmbedsCached(io, gpa, x[sp.index * lm.hidden .. end * lm.hidden], cache, freqs, true, o);
        at = end;
    }
    if (at < n) try model.lm.forwardEmbedsCached(io, gpa, x[at * lm.hidden ..], cache, freqs, false, last);
    return p.next;
}

/// A clean image `[3][gh * 16][gw * 16]` in [-1, 1] (the processor's mean and std of
/// 0.5) through the tower to its block rows `[merged][lm.hidden]`.
pub fn encodeImage(model: *const Model, io: std.Io, gpa: std.mem.Allocator, img: []const f32, gh: usize, gw: usize) ![]f32 {
    const cfg = model.cfg;
    const h = gh * cell_px;
    const w = gw * cell_px;
    std.debug.assert(img.len == 3 * h * w);
    const patches = try gpa.alloc(f32, gh * gw * cfg.vit.patchDim());
    defer gpa.free(patches);
    h3vit.flattenPatches(patches, img, img, cfg.vit, h, w);
    var enc = try h3vit.encodeWith(&model.vit, io, gpa, patches, gh, gw, .{ .deepstack = false });
    defer enc.deinit(gpa);
    return gpa.dupe(f32, enc.merged);
}

/// The text before an image block, prefilled: its K/V, and the rope table for the
/// whole sequence through the block. Rows past the prefix are written and dropped
/// by every step.
pub const Cond = struct {
    cache: KvCache,
    freqs: Freqs,
    n_prefix: usize,
    gh: usize,
    gw: usize,

    /// `prefix` ends with the block's opening `boi`; the image is `gh x gw` cells.
    pub fn init(model: *const Model, io: std.Io, gpa: std.mem.Allocator, prefix: []const u32, images: []const BlockImage, gh: usize, gw: usize) !Cond {
        const pre = try prefillChat(model, io, gpa, prefix, images);
        defer gpa.free(pre.kv);
        return fromPrefill(model, gpa, pre.kv, prefix.len, pre.next_pos, gh, gw);
    }

    /// From `prefillChat`'s output for an `n_prefix`-token prefix whose next position
    /// is `time_pos`.
    pub fn fromPrefill(model: *const Model, gpa: std.mem.Allocator, kv: []const f32, n_prefix: usize, time_pos: usize, gh: usize, gw: usize) !Cond {
        const cfg = model.cfg;
        const p = cfg.low_patch;
        if (gh % p != 0 or gw % p != 0 or n_prefix == 0) return error.UnsupportedShape;
        const kvd = cfg.lm.kvDim();
        if (kv.len != cfg.lm.n_layers * 2 * n_prefix * kvd) return error.ShapeMismatch;
        const merged = (gh / p) * (gw / p);
        const seq = n_prefix + 1 + merged;

        const pos = try gpa.alloc(f32, 3 * seq);
        defer gpa.free(pos);
        try blockPositions(gpa, pos, n_prefix, time_pos, gh, gw);
        var freqs = try ops.rope.mropeInterleavedFreqs(gpa, pos, seq, qwen3.head_dim, cfg.lm.rope_dims, cfg.lm.rope_theta);
        errdefer freqs.deinit(gpa);

        var cache = try KvCache.init(gpa, cfg.lm.n_layers, seq, kvd, .f32);
        for (0..cfg.lm.n_layers) |l| {
            @memcpy(cache.k[l * seq * kvd ..][0 .. n_prefix * kvd], kv[(2 * l) * n_prefix * kvd ..][0 .. n_prefix * kvd]);
            @memcpy(cache.v[l * seq * kvd ..][0 .. n_prefix * kvd], kv[(2 * l + 1) * n_prefix * kvd ..][0 .. n_prefix * kvd]);
        }
        cache.len = n_prefix;
        return .{ .cache = cache, .freqs = freqs, .n_prefix = n_prefix, .gh = gh, .gw = gw };
    }

    pub fn deinit(self: *Cond, gpa: std.mem.Allocator) void {
        self.cache.deinit(gpa);
        self.freqs.deinit(gpa);
        self.* = undefined;
    }

    fn forward(self: *Cond, io: std.Io, gpa: std.mem.Allocator, lm: *const qwen3.CausalLM, t_tok: []const f32, img: []const f32, out: []f32) !void {
        self.cache.len = self.n_prefix;
        defer self.cache.len = self.n_prefix;
        const row = try gpa.dupe(f32, t_tok);
        defer gpa.free(row);
        try lm.forwardEmbedsCached(io, gpa, row, &self.cache, self.freqs, false, null);
        const x = try gpa.dupe(f32, img);
        defer gpa.free(x);
        try lm.forwardEmbedsCached(io, gpa, x, &self.cache, self.freqs, true, out);
    }
};

// --- layout ----------------------------------------------------------------

/// The state as the tower's patch matrix: each cell a still repeated over both
/// temporal slots, rows in merged block order.
pub fn statePatches(gpa: std.mem.Allocator, vcfg: h3vit.Config, x: []const f32, gh: usize, gw: usize, out: []f32) !void {
    const h = gh * cell_px;
    const w = gw * cell_px;
    const img = try gpa.alloc(f32, 3 * h * w);
    defer gpa.free(img);
    statePlanar(img, x, gh, gw);
    h3vit.flattenPatches(out, img, img, vcfg, h, w);
}

/// `[gh * gw][3][16][16]` cells to a planar `[3][gh * 16][gw * 16]` image.
pub fn statePlanar(out: []f32, x: []const f32, gh: usize, gw: usize) void {
    const h = gh * cell_px;
    const w = gw * cell_px;
    std.debug.assert(out.len == 3 * h * w and x.len == gh * gw * cell_dim);
    for (0..gh) |cy| for (0..gw) |cx| {
        const cell = x[(cy * gw + cx) * cell_dim ..][0..cell_dim];
        for (0..3) |c| for (0..cell_px) |ky| for (0..cell_px) |kx| {
            out[c * h * w + (cy * cell_px + ky) * w + cx * cell_px + kx] = cell[(c * cell_px + ky) * cell_px + kx];
        };
    };
}

/// The low head's merged rows to cells: row `m`'s element `c * p * p + ph * p + pw`
/// belongs to cell `(p * hc + ph, p * wc + pw)`, channel `c`.
fn unmergeLow(out: []f32, low: []const f32, gh: usize, gw: usize, p: usize, ch: usize) void {
    const mw = gw / p;
    for (0..gh / p) |hc| for (0..mw) |wc| {
        const row = low[(hc * mw + wc) * ch * p * p ..][0 .. ch * p * p];
        for (0..p) |ph| for (0..p) |pw| {
            const cell = (hc * p + ph) * gw + wc * p + pw;
            for (0..ch) |c| out[cell * ch + c] = row[c * p * p + ph * p + pw];
        };
    };
}

/// Merged block order to raster, `_un_merge_block_all`.
fn h3vitUnmerge(out: []f32, x: []const f32, gh: usize, gw: usize, m: usize, d: usize) void {
    const bw = gw / m;
    var r: usize = 0;
    for (0..gh / m) |br| for (0..bw) |bc| for (0..m) |ir| for (0..m) |ic| {
        const cell = (br * m + ir) * gw + bc * m + ic;
        @memcpy(out[cell * d ..][0..d], x[r * d ..][0..d]);
        r += 1;
    };
}

/// A planar `[3][h][w]` image in [0, 1] from the state, clamped as the reference does.
pub fn stateToImage(out: []f32, x: []const f32, gh: usize, gw: usize) void {
    statePlanar(out, x, gh, gw);
    for (out) |*v| v.* = std.math.clamp(v.*, -1, 1) * 0.5 + 0.5;
}

// --- heads -----------------------------------------------------------------

/// The cos and sin of a head's `2 * ropeFreqs` rope angles at cell `(row, col)`: the
/// first half from the row, the second from the column.
pub fn headAngles(c: HeadConfig, row: usize, col: usize, cos: []f32, sin: []f32) void {
    const nf = c.ropeFreqs();
    std.debug.assert(cos.len == 2 * nf and sin.len == 2 * nf);
    const q: f32 = @floatFromInt(c.headDim() / 4);
    const hp: f32 = @floatFromInt(row);
    const wp: f32 = @floatFromInt(col);
    for (0..nf) |j| {
        const inv = 1.0 / std.math.pow(f32, head_rope_theta, @as(f32, @floatFromInt(2 * j)) / q);
        const ah = hp * inv;
        const aw = wp * inv;
        cos[j] = @cos(ah);
        sin[j] = @sin(ah);
        cos[nf + j] = @cos(aw);
        sin[nf + j] = @sin(aw);
    }
}

/// A head's rope table, `[rows][rot]`: row 0 is the unrotated time token when the
/// head has one, then the image rows in raster order over a grid `gw` wide.
fn headRope(gpa: std.mem.Allocator, c: HeadConfig, n: usize, gw: usize) !struct { cos: []f32, sin: []f32, rot: usize } {
    const nf = c.ropeFreqs();
    const rot = 4 * nf;
    const lead: usize = if (c.time_token) 1 else 0;
    const rows = n + lead;
    const cos = try gpa.alloc(f32, rows * rot);
    errdefer gpa.free(cos);
    const sin = try gpa.alloc(f32, rows * rot);
    for (0..rows) |r| {
        const cr = cos[r * rot ..][0..rot];
        const sr = sin[r * rot ..][0..rot];
        if (r < lead) {
            @memset(cr, 1);
            @memset(sr, 0);
            continue;
        }
        const k = r - lead;
        headAngles(c, k / gw, k % gw, cr[0 .. 2 * nf], sr[0 .. 2 * nf]);
        @memcpy(cr[2 * nf ..], cr[0 .. 2 * nf]);
        @memcpy(sr[2 * nf ..], sr[0 .. 2 * nf]);
    }
    return .{ .cos = cos, .sin = sin, .rot = rot };
}

/// Rotate-half over the first `rot` dims of each `hd`-wide head.
fn applyHeadRope(x: []f32, rows: usize, heads: usize, hd: usize, cos: []const f32, sin: []const f32, rot: usize) void {
    const half = rot / 2;
    for (0..rows) |r| {
        const cr = cos[r * rot ..][0..rot];
        const sr = sin[r * rot ..][0..rot];
        for (0..heads) |h| {
            const v = x[(r * heads + h) * hd ..][0..hd];
            for (0..half) |i| {
                const x1 = v[i];
                const x2 = v[i + half];
                v[i] = x1 * cr[i] - x2 * sr[i];
                v[i + half] = x2 * cr[i + half] + x1 * sr[i + half];
            }
        }
    }
}

/// A head stack over `n` rows of `x`, into `out` (`[n][out]`, or `[n][dim]` for a
/// stack with no projection). `time` is the head's time embedding, null for none.
fn headForward(h: *const Head, io: std.Io, gpa: std.mem.Allocator, x: []const f32, n: usize, time: ?[]const f32, gw: usize, out: []f32) !void {
    const c = h.cfg;
    const d = c.dim;
    const hd = c.headDim();
    const lead: usize = if (c.time_token) 1 else 0;
    const seq = n + lead;
    std.debug.assert(x.len == n * d);

    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();

    const hs = try a.alloc(f32, seq * d);
    if (c.time_token) try ops.matmul.matmul(io, a, hs[0..d], time.?, 1, h.time_proj.?, h.time_proj_b);
    @memcpy(hs[lead * d ..], x);
    const rope = try headRope(a, c, n, gw);

    const qd = c.n_heads * hd;
    const kd = c.n_kv * hd;
    const normed = try a.alloc(f32, seq * d);
    const qkv = try a.alloc(f32, seq * (qd + 2 * kd));
    const q = try a.alloc(f32, seq * qd);
    const k = try a.alloc(f32, seq * kd);
    const v = try a.alloc(f32, seq * kd);
    const att = try a.alloc(f32, seq * qd);
    const proj = try a.alloc(f32, seq * d);
    const gu = try a.alloc(f32, seq * 2 * c.mlp());
    const gate = try a.alloc(f32, seq * c.mlp());
    const up = try a.alloc(f32, seq * c.mlp());

    for (h.blocks) |*b| {
        ops.norm.rmsNorm(normed, hs, b.in_norm, rms_eps);
        try ops.matmul.matmul(io, a, qkv, normed, seq, b.qkv, null);
        for (0..seq) |r| {
            const src = qkv[r * (qd + 2 * kd) ..];
            @memcpy(q[r * qd ..][0..qd], src[0..qd]);
            @memcpy(k[r * kd ..][0..kd], src[qd..][0..kd]);
            @memcpy(v[r * kd ..][0..kd], src[qd + kd ..][0..kd]);
        }
        ops.norm.rmsNorm(q, q, b.q_norm, rms_eps);
        ops.norm.rmsNorm(k, k, b.k_norm, rms_eps);
        applyHeadRope(q, seq, c.n_heads, hd, rope.cos, rope.sin, rope.rot);
        applyHeadRope(k, seq, c.n_kv, hd, rope.cos, rope.sin, rope.rot);
        try ops.attention.attention(io, a, att, q, k, v, .{
            .seq_q = seq,
            .seq_kv = seq,
            .n_heads = c.n_heads,
            .n_kv_heads = c.n_kv,
            .head_dim = hd,
        });
        try ops.matmul.matmul(io, a, proj, att, seq, b.o, null);
        for (hs, proj) |*o, pv| o.* += pv;

        ops.norm.rmsNorm(normed, hs, b.post_norm, rms_eps);
        try ops.matmul.matmul(io, a, gu, normed, seq, b.gate_up, null);
        const m = c.mlp();
        for (0..seq) |r| {
            @memcpy(gate[r * m ..][0..m], gu[r * 2 * m ..][0..m]);
            @memcpy(up[r * m ..][0..m], gu[r * 2 * m + m ..][0..m]);
        }
        ops.act.siluMul(gate, up);
        try ops.matmul.matmul(io, a, proj, gate, seq, b.down, null);
        for (hs, proj) |*o, pv| o.* += pv;
    }

    const body = hs[lead * d ..];
    if (h.final) |f| {
        const nb = normed[0 .. n * d];
        ops.norm.rmsNorm(nb, body, h.final_norm, rms_eps);
        try ops.matmul.matmul(io, a, out, nb, n, f, h.final_b);
    } else {
        @memcpy(out, body);
    }
}

/// `HiGate`: `LN(low + gate(low) * LN(adapter(LN(patch))))`.
fn gateForward(g: *const Gate, io: std.Io, gpa: std.mem.Allocator, low: []const f32, patch: []const f32, n: usize, out: []f32) !void {
    const d = g.fc1.cols;
    const bn = g.ad1.rows;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();

    const g1 = try a.alloc(f32, n * d);
    try ops.matmul.matmul(io, a, g1, low, n, g.fc1, g.fc1_b);
    ops.act.silu(g1);
    const gv = try a.alloc(f32, n);
    try ops.matmul.matmul(io, a, gv, g1, n, g.fc2, g.fc2_b);

    const pn = try a.alloc(f32, n * d);
    ops.norm.layerNorm(pn, patch, g.patch_norm_w, g.patch_norm_b, ln_eps);
    const ad = try a.alloc(f32, n * bn);
    try ops.matmul.matmul(io, a, ad, pn, n, g.ad1, g.ad1_b);
    ops.act.silu(ad);
    const hi = try a.alloc(f32, n * d);
    try ops.matmul.matmul(io, a, hi, ad, n, g.ad2, g.ad2_b);
    ops.norm.layerNorm(hi, hi, g.hi_norm_w, g.hi_norm_b, ln_eps);

    for (0..n) |r| {
        const s = gv[r];
        for (g1[r * d ..][0..d], low[r * d ..][0..d], hi[r * d ..][0..d]) |*o, lv, hv| o.* = lv + s * hv;
    }
    ops.norm.layerNorm(out, g1, g.out_norm_w, g.out_norm_b, ln_eps);
}

// --- tests -----------------------------------------------------------------

const test_gate = @import("../test_gate.zig");
const build_options = @import("build_options");
const tiny_fixture = @embedFile("assets/beers_tiny.safetensors");
const SafeTensors = safetensors.SafeTensors;

/// Must match tools/gen_beers_fixtures.py's `fill`.
const fill_seed: u64 = 0xBEE25EED;

fn splitmix(x0: u64) u64 {
    var x = x0;
    x = (x ^ (x >> 30)) *% 0xBF58476D1CE4E5B9;
    x = (x ^ (x >> 27)) *% 0x94D049BB133111EB;
    return x ^ (x >> 31);
}

fn fillValues(out: []f32, index: usize, name: []const u8, shape: []const usize) void {
    const key = splitmix(fill_seed +% @as(u64, index));
    var fan_in: usize = 1;
    for (shape[1..]) |s| fan_in *= s;
    const scale: f32 = @floatCast(3.4 / @sqrt(@as(f64, @floatFromInt(fan_in))));
    for (out, 0..) |*o, i| {
        const ctr = key +% (@as(u64, i) + 1) *% 0x9E3779B97F4A7C15;
        const u = @as(f32, @floatFromInt(splitmix(ctr) >> 40)) * 0x1p-24 - 0.5;
        o.* = if (std.mem.endsWith(u8, name, ".bias"))
            u * 0.1
        else if (shape.len == 1)
            u * 0.2 + 1.0
        else
            u * scale;
    }
}

const tiny_ids: Ids = .{ .img_pad = 500, .boi = 501, .eoi = 502, .time = 503, .im_start = 504, .im_end = 505 };

const tiny_cfg: Config = .{
    .lm = .{
        .n_layers = 2,
        .hidden = 256,
        .n_heads = 2,
        .n_kv_heads = 1,
        .intermediate = 512,
        .rope_theta = 5000000.0,
        .prefix = "model.language_model.",
        .vocab = 512,
    },
    .vit = .{
        .dim = 128,
        .n_heads = 2,
        .ffn = 256,
        .n_blocks = 2,
        .patch = 16,
        .temporal_patch = 2,
        .merge = 2,
        .in_channels = 3,
        .pos_grid = 48,
        .out_dim = 256,
        .n_deepstack = 2,
        .deepstack_indexes = .{ 0, 1, 0, 0 },
    },
    .freq = 64,
    .time_token_freq = 32,
    .low = .{ .dim = 256, .n_heads = 2, .n_kv = 1, .n_layers = 1, .out = 4 * 128, .time_token = true },
    .high = .{ .dim = 128, .n_heads = 2, .n_kv = 2, .n_layers = 2, .out = cell_dim, .time_token = true },
    // The reference builds the post stack with the high head's head counts.
    .post = .{ .dim = cell_dim, .n_heads = 2, .n_kv = 2, .n_layers = 1, .out = 0, .time_token = false },
    .ids = tiny_ids,
};

/// The width-reduced model the fixture was generated against, its weights rebuilt
/// from the manifest by `fillValues`.
const TinyModel = struct {
    bytes: []u8,
    st: SafeTensors,
    model: Model,

    pub fn init(gpa: std.mem.Allocator, fx: *const SafeTensors) !*TinyModel {
        const manifest = fx.metadata.?.get("manifest").?.string;
        const parsed = try std.json.parseFromSlice([]const struct { []const u8, []const usize }, gpa, manifest, .{});
        defer parsed.deinit();
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const a = arena.allocator();
        const entries = try a.alloc(safetensors.F32Entry, parsed.value.len);
        for (parsed.value, entries, 0..) |m, *e, i| {
            var n: usize = 1;
            for (m[1]) |s| n *= s;
            const data = try a.alloc(f32, n);
            fillValues(data, i, m[0], m[1]);
            e.* = .{ .name = m[0], .shape = m[1], .data = data };
        }
        const self = try gpa.create(TinyModel);
        errdefer gpa.destroy(self);
        self.bytes = try safetensors.encodeF32(gpa, entries);
        errdefer gpa.free(self.bytes);
        self.st = try SafeTensors.initFromSlice(gpa, self.bytes);
        errdefer self.st.deinit();
        self.model = try Model.load(gpa, .{ .safetensors = &self.st }, tiny_cfg);
        return self;
    }

    pub fn deinit(self: *TinyModel, gpa: std.mem.Allocator) void {
        self.model.deinit();
        self.st.deinit();
        gpa.free(self.bytes);
        gpa.destroy(self);
    }
};

fn fixF32(gpa: std.mem.Allocator, st: *const SafeTensors, name: []const u8) ![]f32 {
    const v = st.get(name) orelse {
        std.log.err("beers fixture: missing {s}", .{name});
        return error.MissingTensor;
    };
    return v.toF32Alloc(gpa);
}

fn fixU32(gpa: std.mem.Allocator, st: *const SafeTensors, name: []const u8) ![]u32 {
    const v = st.get(name) orelse return error.MissingTensor;
    if (v.info.dtype != .i32) return error.UnsupportedDType;
    const out = try gpa.alloc(u32, v.info.elemCount());
    for (out, 0..) |*o, i| o.* = @intCast(std.mem.readInt(i32, v.bytes[i * 4 ..][0..4], .little));
    return out;
}

fn relL2(want: []const f32, got: []const f32) f64 {
    std.debug.assert(want.len == got.len);
    var num: f64 = 0;
    var den: f64 = 0;
    for (want, got) |w, g| {
        const d: f64 = @as(f64, g) - @as(f64, w);
        num += d * d;
        den += @as(f64, w) * @as(f64, w);
    }
    return @sqrt(num / @max(den, 1e-30));
}

fn expectClose(what: []const u8, want: []const f32, got: []const f32, tol: f64) !void {
    const e = relL2(want, got);
    errdefer std.debug.print("beers: {s} rel L2 {e} (tol {e})\n", .{ what, e, tol });
    try std.testing.expect(e <= tol);
}

/// One stage-traced prediction against the fixture's `{prefix}.*` tensors.
fn checkStages(gpa: std.mem.Allocator, io: std.Io, model: *const Model, fx: *const SafeTensors, comptime prefix: []const u8, gh: usize, gw: usize, tol: f64) !void {
    const cfg = model.cfg;
    const cells = gh * gw;
    const merged = cells / 4;
    const ids = try fixU32(gpa, fx, prefix ++ ".ids");
    defer gpa.free(ids);
    const boi = std.mem.findScalar(u32, ids, cfg.ids.boi).?;
    try std.testing.expectEqual(cfg.ids.time, ids[boi + 1]);

    var cond = try Cond.init(model, io, gpa, ids[0 .. boi + 1], &.{}, gh, gw);
    defer cond.deinit(gpa);

    // The rope positions the sequence was run at, through the image block.
    const want_pos = try fixU32(gpa, fx, prefix ++ ".pos");
    defer gpa.free(want_pos);
    const seq = ids.len;
    const ours = boi + 2 + merged;
    const pos = try gpa.alloc(f32, 3 * ours);
    defer gpa.free(pos);
    try h3vit.mropePositions(pos, ours, &.{.{ .index = boi + 2, .size = merged, .grid_h = gh, .grid_w = gw }});
    for (0..3) |ax| for (0..ours) |i| {
        try std.testing.expectEqual(@as(f32, @floatFromInt(want_pos[ax * seq + i])), pos[ax * ours + i]);
    };

    const x = try fixF32(gpa, fx, "in.latents");
    defer gpa.free(x);
    const t = (try fx.get("in.t").?.toF32Alloc(gpa));
    defer gpa.free(t);

    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const tr: Trace = .{
        .patches = try a.alloc(f32, cells * cfg.vit.patchDim()),
        .vit_merged = try a.alloc(f32, merged * cfg.lm.hidden),
        .vit_patch = try a.alloc(f32, cells * cfg.vit.dim),
        .lm_img = try a.alloc(f32, merged * cfg.lm.hidden),
        .low = try a.alloc(f32, merged * cfg.low.out),
        .gate_low = try a.alloc(f32, cells * cfg.high.dim),
        .gate_patch = try a.alloc(f32, cells * cfg.high.dim),
        .gated = try a.alloc(f32, cells * cfg.high.dim),
        .high = try a.alloc(f32, cells * cell_dim),
    };
    const x0 = try a.alloc(f32, cells * cell_dim);
    try model.predictX0(io, gpa, &cond, x, t[0], x0, &tr);

    const stages = .{
        .{ "vision_data", tr.patches.? },
        .{ "vit_merged", tr.vit_merged.? },
        .{ "vit_patch", tr.vit_patch.? },
        .{ "lm_img", tr.lm_img.? },
        .{ "low", tr.low.? },
        .{ "gate_low", tr.gate_low.? },
        .{ "gate_patch", tr.gate_patch.? },
        .{ "gated", tr.gated.? },
        .{ "high", tr.high.? },
        .{ "x0", x0 },
    };
    inline for (stages) |s| {
        // The real-checkpoint fixture leaves out the stages that are only layout.
        const required = comptime std.mem.eql(u8, s[0], "lm_img") or std.mem.eql(u8, s[0], "x0");
        if (required or fx.get(prefix ++ "." ++ s[0]) != null) {
            const want = try fixF32(a, fx, prefix ++ "." ++ s[0]);
            try expectClose(prefix ++ "." ++ s[0], want, s[1], tol);
        }
    }
}

/// The tiny model and its fixture, for the device forward's tests.
pub const testing = struct {
    pub const fixture = tiny_fixture;
    pub const Tiny = TinyModel;
    pub const f32s = fixF32;
    pub const u32s = fixU32;
    pub const rel = relL2;

    /// tools/gen_beers_fixtures.py --chat: the reference's greedy text chat on the real
    /// checkpoint, per case `{name}.prompt_ids`, `.greedy_ids` (ending in the stop
    /// token when it stopped), `.top_ids` and `.top_logits` (the first step's top 8),
    /// and `history.prompt_ids` for `chat_history`.
    pub const chat_fixture = @embedFile("assets/beers_chat.safetensors");
    pub const ChatCase = struct { name: []const u8, prompt: []const u8, think: bool, new_tokens: usize };
    pub const chat_cases = [_]ChatCase{
        .{ .name = "capital", .prompt = "What is the capital of Australia? Answer in one sentence.", .think = false, .new_tokens = 24 },
        .{ .name = "zh", .prompt = "用一句话介绍一下长城。", .think = false, .new_tokens = 24 },
        .{ .name = "think", .prompt = "How many letters r are in the word strawberry?", .think = true, .new_tokens = 32 },
    };
    pub const ChatTurn = struct { role: enum { system, user, assistant }, content: []const u8 };
    pub const chat_history = [_]ChatTurn{
        .{ .role = .system, .content = "You are a helpful assistant." },
        .{ .role = .user, .content = "Hi there." },
        .{ .role = .assistant, .content = "Hello! How can I help you today?" },
        .{ .role = .user, .content = "Tell me a short joke." },
    };
};

test "the head rope rotates half the head dim, rows then columns, at real widths" {
    const gpa = std.testing.allocator;
    var fx = try SafeTensors.initFromSlice(gpa, tiny_fixture);
    defer fx.deinit();
    inline for (.{ .{ "80", Config.sft.low }, .{ "64", Config.sft.high }, .{ "48", Config.sft.post } }) |c| {
        var hc = c[1];
        hc.time_token = false;
        const r = try headRope(gpa, hc, 15, 5);
        defer gpa.free(r.cos);
        defer gpa.free(r.sin);
        const want_cos = try fixF32(gpa, &fx, "rope" ++ c[0] ++ ".cos");
        defer gpa.free(want_cos);
        const want_sin = try fixF32(gpa, &fx, "rope" ++ c[0] ++ ".sin");
        defer gpa.free(want_sin);
        try std.testing.expectEqual(want_cos.len, r.cos.len);
        try expectClose("rope cos", want_cos, r.cos, 1e-6);
        try expectClose("rope sin", want_sin, r.sin, 1e-6);
    }
}

test "the timestep embeddings are cos then sin at max period 1e4" {
    const gpa = std.testing.allocator;
    var fx = try SafeTensors.initFromSlice(gpa, tiny_fixture);
    defer fx.deinit();
    const ts = [_]f32{ 0.0, 3.0, 412.5, 1000.0 };
    inline for (.{ .{ "temb1024", 1024 }, .{ "temb256", 256 } }) |c| {
        const want = try fixF32(gpa, &fx, c[0]);
        defer gpa.free(want);
        var got: [ts.len * c[1]]f32 = undefined;
        for (ts, 0..) |t, i| sinusoid(got[i * c[1] ..][0..c[1]], t);
        // At t = 1000 an argument is ~1000 rad, where torch's vector exp and cos
        // and ours land an ulp apart.
        try expectClose(c[0], want, &got, 1e-5);
    }
}

test "the kappa schedule densifies both ends and ends at zero" {
    const gpa = std.testing.allocator;
    var fx = try SafeTensors.initFromSlice(gpa, tiny_fixture);
    defer fx.deinit();
    inline for (.{ .{ "sigmas.75.3", 75, 3.0, 0.35 }, .{ "sigmas.24.3", 24, 3.0, 0.35 }, .{ "sigmas.30.6", 30, 6.0, 0.35 }, .{ "sigmas.7.1", 7, 1.0, 0.35 }, .{ "sigmas.10.3.k0", 10, 3.0, 0.0 } }) |c| {
        const want = try fixF32(gpa, &fx, c[0]);
        defer gpa.free(want);
        const got = try sigmaSchedule(gpa, c[1], c[2], c[3]);
        defer gpa.free(got);
        try std.testing.expectEqual(want.len + 1, got.len);
        // Python's f64 sin and ours differ in the last bit, which rounds to f32
        // differently now and then.
        for (want, got[0..want.len]) |w, g| try std.testing.expectApproxEqRel(w, g, 2e-7);
        try std.testing.expectEqual(@as(f32, 0), got[want.len]);
    }
    try std.testing.expectError(error.BadKappa, sigmaSchedule(gpa, 4, 3.0, 1.0));
    try std.testing.expectEqual(@as(f32, 4.0), noiseScale(128, 128));
    try std.testing.expectEqual(@as(f32, 2.0), noiseScale(32, 32));
}

test "the prompt tokenizes as the reference's and the instruction list is the reference's" {
    const gpa = std.testing.allocator;
    var fx = try SafeTensors.initFromSlice(gpa, tiny_fixture);
    defer fx.deinit();
    const meta = fx.metadata.?;
    const want_instr = try std.json.parseFromSlice([]const []const u8, gpa, meta.get("instructions").?.string, .{});
    defer want_instr.deinit();
    try std.testing.expectEqual(want_instr.value.len, instructions.len);
    for (want_instr.value, instructions) |w, g| try std.testing.expectEqualStrings(w, g);

    const cases = try std.json.parseFromSlice([]const [2][]const u8, gpa, meta.get("tok_cases").?.string, .{});
    defer cases.deinit();
    var tok = try tokenizer_mod.Tokenizer.init(gpa);
    defer tok.deinit();
    for (cases.value, 0..) |c, i| {
        var buf: [16]u8 = undefined;
        const want = try fixU32(gpa, &fx, try std.mem.print(&buf, "tok.{d}", .{i}));
        defer gpa.free(want);
        const got = try promptIds(gpa, &tok, real_ids, c[0], c[1]);
        defer gpa.free(got);
        try std.testing.expectEqualSlices(u32, want, got);
    }
}

test "an image prefix ends at boi, and the unconditional one is boi alone" {
    const gpa = std.testing.allocator;
    var tok = try tokenizer_mod.Tokenizer.init(gpa);
    defer tok.deinit();
    const turn = try promptIds(gpa, &tok, real_ids, "a fox", instructionFor(12));
    defer gpa.free(turn);
    const got = try imagePrefix(gpa, &tok, real_ids, "a fox", instructionFor(12));
    defer gpa.free(got);
    try std.testing.expectEqualSlices(u32, turn, got[0..turn.len]);
    try std.testing.expectEqualSlices(u32, &.{real_ids.boi}, got[turn.len..]);
    const bare = try imagePrefix(gpa, &tok, real_ids, null, instructionFor(12));
    defer gpa.free(bare);
    try std.testing.expectEqualSlices(u32, &.{real_ids.boi}, bare);
    try std.testing.expectEqualStrings(instructions[3], instructionFor(3 + 2 * instructions.len));
}

test "the sampler's planar latent is the cells transposed, and the preview is each cell's mean" {
    const gpa = std.testing.allocator;
    const gh = 2;
    const gw = 3;
    const cells = gh * gw;
    const z = try gpa.alloc(f32, cells * cell_dim);
    defer gpa.free(z);
    for (z, 0..) |*v, i| v.* = @floatFromInt(i);
    const x = try gpa.alloc(f32, z.len);
    defer gpa.free(x);
    cellsFromPlanar(x, z, cells);
    // Cell 4, channel 1 (green), pixel (2, 5): planar plane `1 * 256 + 2 * 16 + 5`.
    const k = cell_px * cell_px + 2 * cell_px + 5;
    try std.testing.expectEqual(z[k * cells + 4], x[4 * cell_dim + k]);
    const back = try gpa.alloc(f32, z.len);
    defer gpa.free(back);
    planarFromCells(back, x, cells);
    try std.testing.expectEqualSlices(f32, z, back);

    // Red at 1, green at -1, blue at 0 in cell 5 only.
    for (0..cells) |c| for (0..cell_dim) |i| {
        z[i * cells + c] = if (c != 5) 0 else switch (i / (cell_px * cell_px)) {
            0 => 1,
            1 => -1,
            else => 0,
        };
    };
    var rgb: [cells * 3]u8 = undefined;
    latentPreviewInto(&rgb, z, gh, gw);
    try std.testing.expectEqualSlices(u8, &.{ 255, 0, 128 }, rgb[15..18]);
    try std.testing.expectEqualSlices(u8, &.{ 128, 128, 128 }, rgb[0..3]);
}

test "every stage matches the reference at reduced width" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var fx = try SafeTensors.initFromSlice(gpa, tiny_fixture);
    defer fx.deinit();
    const tm = try TinyModel.init(gpa, &fx);
    defer tm.deinit(gpa);
    try checkStages(gpa, io, &tm.model, &fx, "cond", 4, 6, 2e-5);
    try checkStages(gpa, io, &tm.model, &fx, "uncond", 4, 6, 2e-5);
}

test "three CFG steps match the reference's denoising loop" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var fx = try SafeTensors.initFromSlice(gpa, tiny_fixture);
    defer fx.deinit();
    const tm = try TinyModel.init(gpa, &fx);
    defer tm.deinit(gpa);
    const model = &tm.model;
    const gh = 4;
    const gw = 6;
    const n = gh * gw * cell_dim;

    const cond_ids = try fixU32(gpa, &fx, "cond.ids");
    defer gpa.free(cond_ids);
    const uncond_ids = try fixU32(gpa, &fx, "uncond.ids");
    defer gpa.free(uncond_ids);
    var cond = try Cond.init(model, io, gpa, cond_ids[0 .. std.mem.findScalar(u32, cond_ids, tiny_ids.boi).? + 1], &.{}, gh, gw);
    defer cond.deinit(gpa);
    var uncond = try Cond.init(model, io, gpa, uncond_ids[0..1], &.{}, gh, gw);
    defer uncond.deinit(gpa);

    const sigmas = try sigmaSchedule(gpa, 3, 3.0, 0.35);
    defer gpa.free(sigmas);
    const want_sigmas = try fixF32(gpa, &fx, "loop.sigmas");
    defer gpa.free(want_sigmas);
    for (want_sigmas, sigmas[0..3]) |w, g| try std.testing.expectApproxEqRel(w, g, 2e-7);

    const x = try fixF32(gpa, &fx, "loop.x_init");
    defer gpa.free(x);
    const c = try gpa.alloc(f32, n);
    defer gpa.free(c);
    const u = try gpa.alloc(f32, n);
    defer gpa.free(u);
    const v = try gpa.alloc(f32, n);
    defer gpa.free(v);
    for (0..3) |i| {
        const t = timeOf(sigmas[i]);
        try model.predictX0(io, gpa, &cond, x, t, c, null);
        try model.predictX0(io, gpa, &uncond, x, t, u, null);
        guide(c, null, u, default_cfg, 1);
        velocityFromX0(v, x, c, sigmas[i]);
        for (x, v) |*xv, vv| xv.* += vv * (sigmas[i + 1] - sigmas[i]);
    }
    const img = try gpa.alloc(f32, n);
    defer gpa.free(img);
    stateToImage(img, x, gh, gw);
    const want = try fixF32(gpa, &fx, "loop.image");
    defer gpa.free(want);
    try expectClose("loop image", want, img, 1e-4);
}

test "every stage matches the reference on the real checkpoint" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const ckpt = build_options.model_root ++ "/checkpoints/beers/beers_sft_bf16.safetensors";
    const fixture_path = "src/models/assets/beers_real.safetensors";
    try test_gate.requireModelFile(io, ckpt);
    try test_gate.requireModelFile(io, fixture_path);

    var fx = try SafeTensors.open(gpa, io, fixture_path);
    defer fx.deinit();
    var st = try SafeTensors.open(gpa, io, ckpt);
    defer st.deinit();
    var model = try Model.load(gpa, .{ .safetensors = &st }, Config.sft);
    defer model.deinit();
    const grid = try std.json.parseFromSlice([2]usize, gpa, fx.metadata.?.get("grid").?.string, .{});
    defer grid.deinit();
    const gh, const gw = grid.value;
    // The reference runs fp32 over the same bf16 weights, so only summation order
    // separates us: every stage lands near 6e-6.
    try checkStages(gpa, io, &model, &fx, "cond", gh, gw, 5e-5);
    try checkStages(gpa, io, &model, &fx, "uncond", gh, gw, 5e-5);
}

test "chat with images matches the reference's chat on the real checkpoint" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const ckpt = build_options.model_root ++ "/checkpoints/beers/beers_sft_bf16.safetensors";
    const fixture_path = "src/models/assets/beers_chat_image.safetensors";
    try test_gate.requireModelFile(io, ckpt);
    try test_gate.requireModelFile(io, fixture_path);

    var fx = try SafeTensors.open(gpa, io, fixture_path);
    defer fx.deinit();
    var st = try SafeTensors.open(gpa, io, ckpt);
    defer st.deinit();
    var model = try Model.load(gpa, .{ .safetensors = &st }, Config.sft);
    defer model.deinit();
    const ids = model.cfg.ids;
    const hidden = model.cfg.lm.hidden;

    // The processor's rescale and normalize; a 256 px image needs no resize.
    const rgb = fx.get("image.rgb").?.bytes;
    const side = 256;
    const planar = try gpa.alloc(f32, 3 * side * side);
    defer gpa.free(planar);
    for (0..3) |ch| for (0..side * side) |p| {
        planar[ch * side * side + p] = (@as(f32, @floatFromInt(rgb[p * 3 + ch])) * (1.0 / 255.0) - 0.5) / 0.5;
    };
    const rows = try encodeImage(&model, io, gpa, planar, side / cell_px, side / cell_px);
    defer gpa.free(rows);
    const want_vision = try fixF32(gpa, &fx, "understand.vision");
    defer gpa.free(want_vision);
    try expectClose("history image rows", want_vision, rows, 5e-5);
    const history = [_]BlockImage{.{ .rows = rows, .gh = side / cell_px, .gw = side / cell_px }};

    // Understanding: the prompt's positions, where text resumes, and the first token.
    {
        const prompt = try fixU32(gpa, &fx, "understand.prompt_ids");
        defer gpa.free(prompt);
        const want_pos = try fixU32(gpa, &fx, "understand.prompt_pos");
        defer gpa.free(want_pos);
        const spans = try imageSpans(gpa, prompt, ids, &history);
        defer gpa.free(spans);
        const p = try chatPositions(gpa, prompt.len, spans);
        defer gpa.free(p.pos);
        for (want_pos, p.pos) |w, g| try std.testing.expectEqual(@as(f32, @floatFromInt(w)), g);
        try std.testing.expectEqual(@as(usize, want_pos[prompt.len - 1] + 1), p.next);

        var cache = try KvCache.init(gpa, model.cfg.lm.n_layers, prompt.len, model.cfg.lm.kvDim(), .f32);
        defer cache.deinit(gpa);
        const last = try gpa.alloc(f32, hidden);
        defer gpa.free(last);
        _ = try forwardChat(&model, io, gpa, &cache, prompt, &history, last);
        const logits = try gpa.alloc(f32, model.lm.lmHead().rows);
        defer gpa.free(logits);
        try ops.matmul.matmul(io, gpa, logits, last, 1, model.lm.lmHead(), null);
        const top_ids = try fixU32(gpa, &fx, "understand.top_ids");
        defer gpa.free(top_ids);
        const top_logits = try fixF32(gpa, &fx, "understand.top_logits");
        defer gpa.free(top_logits);
        for (top_ids, top_logits) |id, w| {
            errdefer std.debug.print("beers chat: logit {d} want {d} got {d}\n", .{ id, w, logits[id] });
            try std.testing.expect(@abs(logits[id] - w) < 2e-2);
        }
        const greedy = try fixU32(gpa, &fx, "understand.greedy_ids");
        defer gpa.free(greedy);
        try std.testing.expectEqual(greedy[0], @as(u32, @intCast(std.sort.argMax(f32, logits, {}, std.sort.asc(f32)).?)));
    }

    try chatRender(gpa, io, &model, &fx, "draw", &.{});
    try chatRender(gpa, io, &model, &fx, "redraw", &history);
}

/// One of the fixture's `chat(force_image=True)` renders: its prefix with the block's
/// `boi`, three steps from the reference's noise at cfg 4, image cfg 1.
fn chatRender(gpa: std.mem.Allocator, io: std.Io, model: *const Model, fx: *const SafeTensors, comptime name: []const u8, history: []const BlockImage) !void {
    const gh = 8;
    const gw = 8;
    const n = gh * gw * cell_dim;
    const tok = model.cfg.ids;

    const gen_prefix = try fixU32(gpa, fx, name ++ ".gen_prefix_ids");
    defer gpa.free(gen_prefix);
    const want_pos = try fixU32(gpa, fx, name ++ ".gen_prefix_pos");
    defer gpa.free(want_pos);
    const prefix = try std.mem.concat(gpa, u32, &.{ gen_prefix, &.{tok.boi} });
    defer gpa.free(prefix);
    var cond = try Cond.init(model, io, gpa, prefix, history, gh, gw);
    defer cond.deinit(gpa);
    // The prefix's own positions, and the block's start one past its last.
    {
        const spans = try imageSpans(gpa, gen_prefix, tok, history);
        defer gpa.free(spans);
        const p = try chatPositions(gpa, gen_prefix.len, spans);
        defer gpa.free(p.pos);
        for (want_pos, p.pos) |w, g| try std.testing.expectEqual(@as(f32, @floatFromInt(w)), g);
    }

    // With history the image-only branch keeps the clean blocks and drops the text;
    // without, the unconditional branch is the bare `boi`.
    var other = if (history.len > 0) blk: {
        const seq = try fixU32(gpa, fx, name ++ ".img_only_ids");
        defer gpa.free(seq);
        const gen_boi = std.mem.findScalarPos(u32, seq, 1, tok.boi).?;
        break :blk try Cond.init(model, io, gpa, seq[0 .. gen_boi + 1], history, gh, gw);
    } else try Cond.init(model, io, gpa, &.{tok.boi}, &.{}, gh, gw);
    defer other.deinit(gpa);

    const sigmas = try sigmaSchedule(gpa, 3, default_shift, default_kappa);
    defer gpa.free(sigmas);
    const want_sigmas = try fixF32(gpa, fx, name ++ ".sigmas");
    defer gpa.free(want_sigmas);
    for (want_sigmas, sigmas[0..3]) |w, g| try std.testing.expectApproxEqRel(w, g, 2e-7);

    const x = try fixF32(gpa, fx, name ++ ".noise");
    defer gpa.free(x);
    const c = try gpa.alloc(f32, n);
    defer gpa.free(c);
    const o = try gpa.alloc(f32, n);
    defer gpa.free(o);
    const v = try gpa.alloc(f32, n);
    defer gpa.free(v);
    for (0..3) |i| {
        const t = timeOf(sigmas[i]);
        try model.predictX0(io, gpa, &cond, x, t, c, null);
        try model.predictX0(io, gpa, &other, x, t, o, null);
        if (history.len > 0) guide(c, o, null, default_cfg, 1) else guide(c, null, o, default_cfg, 1);
        velocityFromX0(v, x, c, sigmas[i]);
        for (x, v) |*xv, vv| xv.* += vv * (sigmas[i + 1] - sigmas[i]);
    }
    const img = try gpa.alloc(f32, n);
    defer gpa.free(img);
    stateToImage(img, x, gh, gw);
    const want = try fixF32(gpa, fx, name ++ ".image");
    defer gpa.free(want);
    try expectClose(name ++ " image", want, img, 1e-4);
}
