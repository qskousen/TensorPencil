//! Muse Glimmer vision tower (mmproj GGUF, projectors "muse-glimmer" and
//! "muse-glimmer-1.5"). Ported from llama.cpp tools/mtmd (models/muse-glimmer.cpp
//! and mtmd-image.cpp) and the transformers MuseGlimmerVisionModel reference.
//!
//! Pipeline: smart-resize (aspect-preserving, stretched, patches in units of
//! patch*merge=28, at most 4096 merged tokens) with Pillow-compatible Lanczos
//! resampling -> patch embed (two temporal slabs summed, linear, no bias) +
//! bilinearly interpolated learned 32x32 positions -> 50 pre-LN blocks (separate
//! q/k/v/o with biases, axial 2-D rope over adjacent pairs on half-width spans,
//! non-causal attention with 32x32-patch windows except every 4th and the last
//! layer full, exact-erf GELU FFN) -> post-LN -> 2x2 pixel shuffle -> three-layer
//! MLP (6144->4096->4096->6656, exact GELU) -> weightless perception RMSNorm.
//!
//! Tokens are kept in window order through the blocks; window layers attend the
//! contiguous window segment each token belongs to.

const std = @import("std");
const gguf_mod = @import("tp_core").gguf;
const weights_mod = @import("tp_core").weights;
const ops = @import("tp_ops");
const loader = @import("loader.zig");
const test_gate = @import("../test_gate.zig");

const Gguf = gguf_mod.Gguf;
const WeightStore = weights_mod.WeightStore;
const Weight = ops.matmul.Weight;

pub const Config = struct {
    n_blocks: usize,
    dim: usize,
    n_heads: usize,
    ffn: usize,
    patch: usize,
    merge: usize,
    pos_side: usize,
    proj_hidden: usize,
    proj_dim: usize,
    eps: f32,
    perception_eps: f32,
    rope_theta: f64,
    max_tokens: usize = 4096,
    image_mean: [3]f32,
    image_std: [3]f32,
    /// Legacy projector (`projector_type "muse-glimmer"`) swaps the
    /// position grid's output W/H (llama.cpp `swap_pos_wh`), unlike 1.5's ij order.
    xy_order: bool = false,

    pub fn headDim(self: Config) usize {
        return self.dim / self.n_heads;
    }
    pub fn ropeHalf(self: Config) usize {
        return self.headDim() / 4;
    }
    pub fn kdim(self: Config) usize {
        return 3 * self.patch * self.patch;
    }
    /// Global (full-attention) block? Every 4th block and the last.
    pub fn isGlobal(self: Config, l: usize) bool {
        return ((l + 1) % 4 == 0) or l + 1 == self.n_blocks;
    }

    pub fn detect(g: *const Gguf) !Config {
        const arch = g.getStr("general.architecture") orelse return error.UnknownModelConfig;
        if (!std.mem.eql(u8, arch, "clip")) return error.UnknownModelConfig;
        const proj = g.getStr("clip.vision.projector_type") orelse g.getStr("clip.projector_type") orelse return error.UnknownModelConfig;
        const old = std.mem.eql(u8, proj, "muse-glimmer");
        if (!old and !std.mem.eql(u8, proj, "muse-glimmer-1.5")) return error.UnknownModelConfig;

        const key = struct {
            fn u(gg: *const Gguf, comptime name: []const u8) !usize {
                return @intCast(gg.getUint("clip.vision." ++ name) orelse return error.UnknownModelConfig);
            }
        }.u;
        const merge = try key(g, "spatial_merge_size");
        if (merge != 2) return error.UnknownModelConfig;
        const dim = try key(g, "embedding_length");
        const n_heads = try key(g, "attention.head_count");

        var mean: [3]f32 = @splat(0.5);
        var stdv: [3]f32 = @splat(0.5);
        inline for (.{ "image_mean", "image_std" }, .{ &mean, &stdv }) |name, dst| {
            if (g.getArr("clip.vision." ++ name)) |arr| {
                var it = arr.iterate();
                for (dst) |*v| {
                    const val = it.next() orelse return error.UnknownModelConfig;
                    v.* = switch (val) {
                        .float => |f| @floatCast(f),
                        .int => |i| @floatFromInt(i),
                        else => return error.UnknownModelConfig,
                    };
                }
            }
        }

        const mm0 = g.get("mm.0.weight") orelse return error.UnknownModelConfig;
        const mm0_shape = mm0.info.shape.slice();
        if (mm0_shape.len != 2 or mm0_shape[1] != 4 * dim) return error.UnknownModelConfig;
        const proj_hidden = mm0_shape[0];
        const pos_v = g.get("v.position_embd.weight") orelse return error.UnknownModelConfig;
        const pos_count = pos_v.info.elemCount() / dim;
        const pos_side = std.math.sqrt(pos_count);
        if (pos_side * pos_side != pos_count) return error.UnknownModelConfig;

        return .{
            .n_blocks = try key(g, "block_count"),
            .dim = dim,
            .n_heads = n_heads,
            .ffn = try key(g, "feed_forward_length"),
            .patch = try key(g, "patch_size"),
            .merge = merge,
            .pos_side = pos_side,
            .proj_hidden = proj_hidden,
            .proj_dim = @intCast(g.getUint("clip.vision.projection_dim") orelse return error.UnknownModelConfig),
            .eps = @floatCast(g.getFloat("clip.vision.attention.layer_norm_epsilon") orelse 1e-5),
            .perception_eps = @floatCast(g.getFloat("clip.vision.rms_norm_eps") orelse
                g.getFloat("clip.vision.perception_eps") orelse 1e-5),
            .rope_theta = g.getFloat("clip.vision.rope_theta") orelse
                g.getFloat("clip.vision.rope.freq_base") orelse 10000.0,
            .image_mean = mean,
            .image_std = stdv,
            .xy_order = old,
        };
    }
};

pub const Block = struct {
    ln1_w: []const f32,
    ln1_b: []const f32,
    q: Weight,
    q_b: []const f32,
    k: Weight,
    k_b: []const f32,
    v: Weight,
    v_b: []const f32,
    out: Weight,
    out_b: []const f32,
    ln2_w: []const f32,
    ln2_b: []const f32,
    up: Weight,
    up_b: []const f32,
    down: Weight,
    down_b: []const f32,
};

pub const Vit = struct {
    arena: std.heap.ArenaAllocator,
    cfg: Config,
    /// Summed temporal slabs of the patch embedding: [dim][3*patch*patch].
    patch_w: []const f32,
    /// Learned positions: [pos_side*pos_side][dim], ij order (y*side+x).
    pos_embd: []const f32,
    pre_ln_w: []const f32,
    pre_ln_b: []const f32,
    blocks: []Block,
    post_ln_w: []const f32,
    post_ln_b: []const f32,
    mm0: Weight,
    mm1: Weight,
    mm2: Weight,

    pub fn load(gpa: std.mem.Allocator, g: *const Gguf) !Vit {
        const cfg = try Config.detect(g);
        const store: WeightStore = .{ .gguf = g };
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const alloc = arena.allocator();

        const kdim = cfg.kdim();
        const w0 = try loader.vector(alloc, store, "v.patch_embd.weight", cfg.dim * kdim);
        const patch_w = if (g.get("v.patch_embd.weight.1") != null) blk: {
            const w1 = try loader.vector(alloc, store, "v.patch_embd.weight.1", cfg.dim * kdim);
            const sum = try alloc.alloc(f32, cfg.dim * kdim);
            for (sum, w0, w1) |*o, a, b| o.* = a + b;
            break :blk sum;
        } else w0;

        const pos_embd = try loader.vector(alloc, store, "v.position_embd.weight", cfg.pos_side * cfg.pos_side * cfg.dim);
        const pre_ln_w = try loader.vector(alloc, store, "v.pre_ln.weight", cfg.dim);
        const pre_ln_b = try loader.vector(alloc, store, "v.pre_ln.bias", cfg.dim);
        const post_ln_w = try loader.vector(alloc, store, "v.post_ln.weight", cfg.dim);
        const post_ln_b = try loader.vector(alloc, store, "v.post_ln.bias", cfg.dim);

        const blocks = try alloc.alloc(Block, cfg.n_blocks);
        for (blocks, 0..) |*blk, i| {
            blk.* = .{
                .ln1_w = try loader.indexedVector(alloc, store, "v.blk.", i, "ln1.weight", cfg.dim),
                .ln1_b = try loader.indexedVector(alloc, store, "v.blk.", i, "ln1.bias", cfg.dim),
                .q = try loader.indexedMatrix(store, "v.blk.", i, "attn_q.weight", cfg.dim, cfg.dim),
                .q_b = try loader.indexedVector(alloc, store, "v.blk.", i, "attn_q.bias", cfg.dim),
                .k = try loader.indexedMatrix(store, "v.blk.", i, "attn_k.weight", cfg.dim, cfg.dim),
                .k_b = try loader.indexedVector(alloc, store, "v.blk.", i, "attn_k.bias", cfg.dim),
                .v = try loader.indexedMatrix(store, "v.blk.", i, "attn_v.weight", cfg.dim, cfg.dim),
                .v_b = try loader.indexedVector(alloc, store, "v.blk.", i, "attn_v.bias", cfg.dim),
                .out = try loader.indexedMatrix(store, "v.blk.", i, "attn_out.weight", cfg.dim, cfg.dim),
                .out_b = try loader.indexedVector(alloc, store, "v.blk.", i, "attn_out.bias", cfg.dim),
                .ln2_w = try loader.indexedVector(alloc, store, "v.blk.", i, "ln2.weight", cfg.dim),
                .ln2_b = try loader.indexedVector(alloc, store, "v.blk.", i, "ln2.bias", cfg.dim),
                .up = try loader.indexedMatrix(store, "v.blk.", i, "ffn_up.weight", cfg.ffn, cfg.dim),
                .up_b = try loader.indexedVector(alloc, store, "v.blk.", i, "ffn_up.bias", cfg.ffn),
                .down = try loader.indexedMatrix(store, "v.blk.", i, "ffn_down.weight", cfg.dim, cfg.ffn),
                .down_b = try loader.indexedVector(alloc, store, "v.blk.", i, "ffn_down.bias", cfg.dim),
            };
        }

        var out: Vit = .{
            .arena = undefined,
            .cfg = cfg,
            .patch_w = patch_w,
            .pos_embd = pos_embd,
            .pre_ln_w = pre_ln_w,
            .pre_ln_b = pre_ln_b,
            .blocks = blocks,
            .post_ln_w = post_ln_w,
            .post_ln_b = post_ln_b,
            .mm0 = try loader.matrix(store, "mm.0.weight", cfg.proj_hidden, 4 * cfg.dim),
            .mm1 = try loader.matrix(store, "mm.1.weight", cfg.proj_hidden, cfg.proj_hidden),
            .mm2 = try loader.matrix(store, "mm.2.weight", cfg.proj_dim, cfg.proj_hidden),
        };
        // Last: a copy taken before the fields above allocate misses their chunks.
        out.arena = arena;
        return out;
    }

    pub fn deinit(self: *Vit) void {
        self.arena.deinit();
        self.* = undefined;
    }

    pub const Encoded = struct {
        embeds: []f32,
        grid_w: usize,
        grid_h: usize,

        pub fn deinit(self: *Encoded, gpa: std.mem.Allocator) void {
            gpa.free(self.embeds);
            self.* = undefined;
        }
    };

    pub const Prepared = struct {
        pw: usize,
        ph: usize,
        grid_w: usize,
        grid_h: usize,
        /// [np][3*patch*patch] patches in window order.
        patches: []f32,
        /// [np][dim] interpolated positions in window order.
        pos: []f32,
        /// [np] original raster patch coordinates in window order.
        px: []u32,
        py: []u32,
        /// [np] raster order -> window-order index.
        inv_perm: []u32,
        /// Window token ranges in window order, length nwin+1.
        win_offsets: []usize,
        /// Per-token rope lookup tables, positions 0..max(pw,ph).
        rope_cos: []f32,
        rope_sin: []f32,
        sin_off: usize,
        half: usize,

        pub fn np(self: *const Prepared) usize {
            return self.pw * self.ph;
        }

        pub fn deinit(self: *Prepared, gpa: std.mem.Allocator) void {
            gpa.free(self.patches);
            gpa.free(self.pos);
            gpa.free(self.px);
            gpa.free(self.py);
            gpa.free(self.inv_perm);
            gpa.free(self.win_offsets);
            gpa.free(self.rope_cos);
            gpa.free(self.rope_sin);
            self.* = undefined;
        }
    };

    pub fn prepare(self: *const Vit, gpa: std.mem.Allocator, rgb: []const u8, width: usize, height: usize) !Prepared {
        const cfg = self.cfg;
        const patch_hw = cfg.patch * cfg.merge;
        const target = gridSize(width, height, patch_hw, cfg.max_tokens);
        const resized = try resizeLanczos(gpa, rgb, width, height, target.w, target.h);
        defer gpa.free(resized);

        const pw = target.w / cfg.patch;
        const ph = target.h / cfg.patch;
        const np = pw * ph;
        const kdim = cfg.kdim();

        const win = cfg.pos_side;
        const nwin_h = std.math.divCeil(usize, ph, win) catch unreachable;
        const nwin_w = std.math.divCeil(usize, pw, win) catch unreachable;
        var perm: std.ArrayList(u32) = .empty;
        defer perm.deinit(gpa);
        var win_offsets: std.ArrayList(usize) = .empty;
        defer win_offsets.deinit(gpa);
        try win_offsets.append(gpa, 0);
        for (0..nwin_h) |wy| for (0..nwin_w) |wx| {
            for (0..win) |hh| for (0..win) |ww| {
                const gy = wy * win + hh;
                const gx = wx * win + ww;
                if (gy < ph and gx < pw) try perm.append(gpa, @intCast(gy * pw + gx));
            };
            try win_offsets.append(gpa, perm.items.len);
        };

        const patches = try gpa.alloc(f32, np * kdim);
        errdefer gpa.free(patches);
        const pos = try gpa.alloc(f32, np * cfg.dim);
        errdefer gpa.free(pos);
        const px = try gpa.alloc(u32, np);
        errdefer gpa.free(px);
        const py = try gpa.alloc(u32, np);
        errdefer gpa.free(py);
        const inv_perm = try gpa.alloc(u32, np);
        errdefer gpa.free(inv_perm);

        for (0..np) |t| {
            const orig = perm.items[t];
            const gy = orig / pw;
            const gx = orig % pw;
            px[t] = @intCast(gx);
            py[t] = @intCast(gy);
            inv_perm[orig] = @intCast(t);
            const row = patches[t * kdim ..][0..kdim];
            for (0..3) |c| {
                const mean = cfg.image_mean[c];
                const stdv = cfg.image_std[c];
                for (0..cfg.patch) |ky| {
                    const sy = gy * cfg.patch + ky;
                    for (0..cfg.patch) |kx| {
                        const sx = gx * cfg.patch + kx;
                        const p: f32 = @floatFromInt(resized[(sy * target.w + sx) * 3 + c]);
                        row[(c * cfg.patch + ky) * cfg.patch + kx] = (p / 255.0 - mean) / stdv;
                    }
                }
            }
        }

        // Interpolated learned positions in window order. The learned grid is
        // row-major [y][x] for both layouts; the legacy `muse-glimmer` projector
        // swapped the output grid's W/H (llama.cpp `swap_pos_wh`), so its flat
        // token order reads the raster index through a ph-wide grid. `1.5` uses
        // the normal pw-wide ij order.
        const side = cfg.pos_side;
        const out_w = if (cfg.xy_order) ph else pw;
        const out_h = if (cfg.xy_order) pw else ph;
        for (0..np) |t| {
            const gx = px[t];
            const gy = py[t];
            const raster = gx + pw * gy;
            const ox = raster % out_w;
            const oy = raster / out_w;
            const sx = (@as(f64, @floatFromInt(ox)) + 0.5) * @as(f64, @floatFromInt(side)) / @as(f64, @floatFromInt(out_w)) - 0.5;
            const sy = (@as(f64, @floatFromInt(oy)) + 0.5) * @as(f64, @floatFromInt(side)) / @as(f64, @floatFromInt(out_h)) - 0.5;
            // HF samples this table with `grid_sample(align_corners=False,
            // padding_mode="zeros")`: out-of-range taps contribute zero (the
            // weights then do not sum to 1 at the border), unlike ggml's
            // interpolate which clamps.
            const x0: i64 = @intFromFloat(@floor(sx));
            const y0: i64 = @intFromFloat(@floor(sy));
            const ax = sx - @as(f64, @floatFromInt(x0));
            const ay = sy - @as(f64, @floatFromInt(y0));
            const dst = pos[t * cfg.dim ..][0..cfg.dim];
            @memset(dst, 0);
            const xi = [2]i64{ x0, x0 + 1 };
            const yi = [2]i64{ y0, y0 + 1 };
            const wx = [2]f32{ @floatCast(1.0 - ax), @floatCast(ax) };
            const wy = [2]f32{ @floatCast(1.0 - ay), @floatCast(ay) };
            for (0..2) |iy| for (0..2) |ix| {
                const tx = xi[ix];
                const ty = yi[iy];
                if (tx < 0 or tx >= side or ty < 0 or ty >= side) continue;
                const idx: usize = @as(usize, @intCast(ty)) * side + @as(usize, @intCast(tx));
                const w = wx[ix] * wy[iy];
                const src = self.pos_embd[idx * cfg.dim ..][0..cfg.dim];
                for (dst, src) |*d, sv| d.* += sv * w;
            };
        }

        const half = cfg.ropeHalf();
        const max_pos = @max(pw, ph) + 1;
        var freqs = try ops.rope.rotateHalfFreqs(gpa, max_pos, 2 * half, cfg.rope_theta);
        defer freqs.deinit(gpa);
        const rope_cos = try gpa.alloc(f32, max_pos * half);
        errdefer gpa.free(rope_cos);
        const rope_sin = try gpa.alloc(f32, max_pos * half);
        errdefer gpa.free(rope_sin);
        @memcpy(rope_cos, freqs.cos);
        @memcpy(rope_sin, freqs.sin);

        return .{
            .pw = pw,
            .ph = ph,
            .grid_w = pw / cfg.merge,
            .grid_h = ph / cfg.merge,
            .patches = patches,
            .pos = pos,
            .px = px,
            .py = py,
            .inv_perm = inv_perm,
            .win_offsets = try win_offsets.toOwnedSlice(gpa),
            .rope_cos = rope_cos,
            .rope_sin = rope_sin,
            .sin_off = max_pos * half,
            .half = half,
        };
    }

    pub fn encode(self: *const Vit, io: std.Io, gpa: std.mem.Allocator, rgb: []const u8, width: usize, height: usize) !Encoded {
        const cfg = self.cfg;
        const hd = cfg.headDim();
        const half = cfg.ropeHalf();
        var prep = try self.prepare(gpa, rgb, width, height);
        defer prep.deinit(gpa);
        const pw = prep.pw;
        const ph = prep.ph;
        const np = prep.np();
        const grid_w = pw / 2;
        const grid_h = ph / 2;

        var s = try Scratch.init(gpa, np, cfg);
        defer s.deinit(gpa);

        try ops.matmul.matmul(io, gpa, s.x, prep.patches, np, Weight.fromF32(self.patch_w, cfg.dim, cfg.kdim()), null);
        for (s.x, prep.pos) |*xv, pv| xv.* += pv;
        ops.norm.layerNorm(s.x, s.x, self.pre_ln_w, self.pre_ln_b, cfg.eps);

        for (self.blocks, 0..) |*blk, l| {
            ops.norm.layerNorm(s.normed, s.x, blk.ln1_w, blk.ln1_b, cfg.eps);
            try ops.matmul.matmul(io, gpa, s.q, s.normed, np, blk.q, blk.q_b);
            try ops.matmul.matmul(io, gpa, s.k, s.normed, np, blk.k, blk.k_b);
            try ops.matmul.matmul(io, gpa, s.v, s.normed, np, blk.v, blk.v_b);
            applyVisionRope(s.q, np, cfg.n_heads, hd, prep.px, prep.py, prep.rope_cos, prep.rope_sin, prep.sin_off, half);
            applyVisionRope(s.k, np, cfg.n_heads, hd, prep.px, prep.py, prep.rope_cos, prep.rope_sin, prep.sin_off, half);

            if (cfg.isGlobal(l)) {
                try ops.attention.attention(io, gpa, s.attn, s.q, s.k, s.v, .{
                    .seq_q = np,
                    .seq_kv = np,
                    .n_heads = cfg.n_heads,
                    .n_kv_heads = cfg.n_heads,
                    .head_dim = hd,
                    .causal = false,
                });
            } else {
                for (0..prep.win_offsets.len - 1) |wi| {
                    const start = prep.win_offsets[wi];
                    const len = prep.win_offsets[wi + 1] - start;
                    const o = start * cfg.dim;
                    try ops.attention.attention(io, gpa, s.attn[o..][0 .. len * cfg.dim], s.q[o..][0 .. len * cfg.dim], s.k[o..][0 .. len * cfg.dim], s.v[o..][0 .. len * cfg.dim], .{
                        .seq_q = len,
                        .seq_kv = len,
                        .n_heads = cfg.n_heads,
                        .n_kv_heads = cfg.n_heads,
                        .head_dim = hd,
                        .causal = false,
                    });
                }
            }
            try ops.matmul.matmul(io, gpa, s.tmp, s.attn, np, blk.out, blk.out_b);
            for (s.x, s.tmp) |*xv, tv| xv.* += tv;

            ops.norm.layerNorm(s.normed, s.x, blk.ln2_w, blk.ln2_b, cfg.eps);
            try ops.matmul.matmul(io, gpa, s.ffn, s.normed, np, blk.up, blk.up_b);
            ops.act.geluErf(s.ffn);
            try ops.matmul.matmul(io, gpa, s.tmp, s.ffn, np, blk.down, blk.down_b);
            for (s.x, s.tmp) |*xv, tv| xv.* += tv;
        }
        ops.norm.layerNorm(s.x, s.x, self.post_ln_w, self.post_ln_b, cfg.eps);

        // Unpermute to raster order and 2x2 pixel shuffle: merged [o][c*4+s].
        const nm = np / 4;
        const merged_dim = 4 * cfg.dim;
        const h0 = try gpa.alloc(f32, nm * merged_dim);
        defer gpa.free(h0);
        for (0..grid_h) |by| for (0..grid_w) |bx| {
            const o = by * grid_w + bx;
            for (0..2) |dy| for (0..2) |dx| {
                const s_i = dy * 2 + dx;
                const raster = (2 * by + dy) * pw + (2 * bx + dx);
                const t = prep.inv_perm[raster];
                const tok = s.x[t * cfg.dim ..][0..cfg.dim];
                for (0..cfg.dim) |c| h0[o * merged_dim + c * 4 + s_i] = tok[c];
            };
        };

        const h1 = try gpa.alloc(f32, nm * cfg.proj_hidden);
        defer gpa.free(h1);
        try ops.matmul.matmul(io, gpa, h1, h0, nm, self.mm0, null);
        ops.act.geluErf(h1);
        const h2 = try gpa.alloc(f32, nm * cfg.proj_hidden);
        defer gpa.free(h2);
        try ops.matmul.matmul(io, gpa, h2, h1, nm, self.mm1, null);
        ops.act.geluErf(h2);
        const embeds = try gpa.alloc(f32, nm * cfg.proj_dim);
        errdefer gpa.free(embeds);
        try ops.matmul.matmul(io, gpa, embeds, h2, nm, self.mm2, null);
        ops.norm.rmsNormUnit(embeds, embeds, cfg.proj_dim, cfg.perception_eps);

        return .{ .embeds = embeds, .grid_w = grid_w, .grid_h = grid_h };
    }
};

/// Axial 2-D rope on adjacent pairs: dims [0, 2*half) use width position,
/// dims [2*half, 4*half) use height position, same per-pair frequencies.
pub fn applyVisionRope(qk: []f32, np: usize, n_heads: usize, hd: usize, px: []const u32, py: []const u32, cos: []const f32, sin: []const f32, sin_off: usize, half: usize) void {
    _ = sin_off;
    const span = 2 * half;
    std.debug.assert(4 * half <= hd);
    for (0..np) |t| {
        const wpos = px[t] + 1;
        const hpos = py[t] + 1;
        for (0..n_heads) |h| {
            const base = (t * n_heads + h) * hd;
            for (0..half) |p| {
                const cw = cos[wpos * half + p];
                const sw = sin[wpos * half + p];
                const a = qk[base + 2 * p];
                const b = qk[base + 2 * p + 1];
                qk[base + 2 * p] = a * cw - b * sw;
                qk[base + 2 * p + 1] = a * sw + b * cw;
                const ch = cos[hpos * half + p];
                const sh = sin[hpos * half + p];
                const c = qk[base + span + 2 * p];
                const d = qk[base + span + 2 * p + 1];
                qk[base + span + 2 * p] = c * ch - d * sh;
                qk[base + span + 2 * p + 1] = c * sh + d * ch;
            }
        }
    }
}

/// Per-flattened-row rope positions for the GPU adapters: one u32 per
/// (token, head) row, width then height.
pub const RopePositions = struct { w: []u32, h: []u32 };

pub fn ropePositions(gpa: std.mem.Allocator, prep: *const Vit.Prepared, n_heads: usize) !RopePositions {
    const np = prep.np();
    const rows = np * n_heads;
    const w = try gpa.alloc(u32, rows);
    errdefer gpa.free(w);
    const h = try gpa.alloc(u32, rows);
    errdefer gpa.free(h);
    for (0..np) |t| {
        const pw = prep.px[t] + 1;
        const ph = prep.py[t] + 1;
        for (0..n_heads) |hh| {
            w[t * n_heads + hh] = pw;
            h[t * n_heads + hh] = ph;
        }
    }
    return .{ .w = w, .h = h };
}

pub const TargetSize = struct { w: usize, h: usize };

/// Muse smart_resize: the grid in patch*merge units closest to the image aspect
/// ratio under the merged-token cap, no padding.
pub fn gridSize(width: usize, height: usize, patch_hw: usize, max_tokens: usize) TargetSize {
    var nph = @as(f64, @floatFromInt(height)) / @as(f64, @floatFromInt(patch_hw));
    var npw = @as(f64, @floatFromInt(width)) / @as(f64, @floatFromInt(patch_hw));
    const ratio = if (nph > 0) npw / nph else 1.0;
    if (nph * npw > @as(f64, @floatFromInt(max_tokens))) {
        nph = @sqrt(@as(f64, @floatFromInt(max_tokens)) / ratio);
        npw = nph * ratio;
    }
    const hs = [2]i64{ @intFromFloat(@floor(nph)), @intFromFloat(@ceil(nph)) };
    const ws = [2]i64{ @intFromFloat(@floor(npw)), @intFromFloat(@ceil(npw)) };
    const target_ar = @as(f64, @floatFromInt(height)) / @as(f64, @floatFromInt(width));
    var best_nph: i64 = -1;
    var best_npw: i64 = -1;
    var best_d: f64 = 0;
    for (hs) |h| for (ws) |w| {
        if (h < 1 or w < 1 or h * w > @as(i64, @intCast(max_tokens))) continue;
        const d = @abs(@as(f64, @floatFromInt(h)) / @as(f64, @floatFromInt(w)) - target_ar);
        if (best_nph < 0 or d < best_d or (d == best_d and h * w > best_nph * best_npw)) {
            best_nph = h;
            best_npw = w;
            best_d = d;
        }
    };
    if (best_nph < 0) {
        best_nph = @max(1, @as(i64, @intFromFloat(@round(nph))));
        best_npw = @max(1, @as(i64, @intFromFloat(@round(npw))));
    }
    return .{
        .w = @as(usize, @intCast(best_npw)) * patch_hw,
        .h = @as(usize, @intCast(best_nph)) * patch_hw,
    };
}

fn lanczos(x: f64) f64 {
    if (x < -3.0 or x >= 3.0) return 0.0;
    if (x == 0.0) return 1.0;
    const pi_x = x * std.math.pi;
    const sinc = @sin(pi_x) / pi_x;
    const y = x / 3.0;
    const pi_y = y * std.math.pi;
    return sinc * (@sin(pi_y) / pi_y);
}

const Weights = struct {
    bounds: []usize, // [out][2]: xmin, count
    weights: []i32, // [out][ksize]
    ksize: usize,
};

fn precomputeWeights(gpa: std.mem.Allocator, in_size: usize, out_size: usize) !Weights {
    const scale: f64 = @as(f64, @floatFromInt(in_size)) / @as(f64, @floatFromInt(out_size));
    var filterscale: f64 = scale;
    if (filterscale < 1.0) filterscale = 1.0;
    const support = 3.0 * filterscale;
    const ksize: usize = @as(usize, @intFromFloat(@ceil(support))) * 2 + 1;
    const bounds = try gpa.alloc(usize, out_size * 2);
    errdefer gpa.free(bounds);
    const weights = try gpa.alloc(i32, out_size * ksize);
    errdefer gpa.free(weights);
    const pre = try gpa.alloc(f64, out_size * ksize);
    defer gpa.free(pre);
    const ss = 1.0 / filterscale;
    const fxp_scale: f64 = 4194304.0;
    for (0..out_size) |xx| {
        const center = (@as(f64, @floatFromInt(xx)) + 0.5) * scale;
        var ww: f64 = 0;
        const xmin_f = center - support + 0.5;
        var xmin: usize = @intFromFloat(@max(0.0, @floor(xmin_f)));
        const xmax_f = center + support + 0.5;
        var xmax_i: i64 = @intFromFloat(@min(@as(f64, @floatFromInt(in_size)), xmax_f));
        if (xmax_i < @as(i64, @intCast(xmin))) xmax_i = @intCast(xmin);
        const xmax: usize = @intCast(xmax_i);
        if (xmin > in_size) xmin = in_size;
        const cnt = if (xmax > xmin) xmax - xmin else 0;
        for (0..cnt) |x| {
            const d = (@as(f64, @floatFromInt(x + xmin)) - center + 0.5) * ss;
            const w = lanczos(d);
            pre[xx * ksize + x] = w;
            ww += w;
        }
        for (0..cnt) |x| if (ww != 0) {
            pre[xx * ksize + x] /= ww;
        };
        for (cnt..ksize) |x| pre[xx * ksize + x] = 0;
        bounds[xx * 2] = xmin;
        bounds[xx * 2 + 1] = cnt;
        for (0..ksize) |x| {
            const wv = pre[xx * ksize + x];
            const bias: f64 = if (wv < 0) @as(f64, -0.5) else @as(f64, 0.5);
            const rounded = wv * fxp_scale + bias;
            if (!std.math.isFinite(rounded) or rounded > 2147483647.0 or rounded < -2147483648.0)
                return error.BadWeight;
            weights[xx * ksize + x] = @intFromFloat(@trunc(rounded));
        }
    }
    return .{ .bounds = bounds, .weights = weights, .ksize = ksize };
}

fn resizeLanczos(gpa: std.mem.Allocator, src: []const u8, sw: usize, sh: usize, tw: usize, th: usize) ![]u8 {
    var cur_w = sw;
    var cur_h = sh;
    var buf = try gpa.dupe(u8, src);
    errdefer gpa.free(buf);
    if (tw != cur_w) {
        const wts = try precomputeWeights(gpa, cur_w, tw);
        defer {
            gpa.free(wts.bounds);
            gpa.free(wts.weights);
        }
        const out = try gpa.alloc(u8, tw * cur_h * 3);
        errdefer gpa.free(out);
        const half_scale: i64 = 2097152;
        const full_scale: i64 = 4194304;
        for (0..cur_h) |yy| {
            const row_in = buf[yy * cur_w * 3 ..][0 .. cur_w * 3];
            const row_out = out[yy * tw * 3 ..][0 .. tw * 3];
            for (0..tw) |xx| {
                const xmin = wts.bounds[xx * 2];
                const cnt = wts.bounds[xx * 2 + 1];
                const k = wts.weights[xx * wts.ksize ..][0..wts.ksize];
                var acc: [3]i64 = .{ half_scale, half_scale, half_scale };
                for (0..cnt) |x| {
                    const wv: i64 = k[x];
                    const p = row_in[(xmin + x) * 3 ..][0..3];
                    for (0..3) |c| acc[c] += @as(i64, p[c]) * wv;
                }
                for (0..3) |c| {
                    const v = @divFloor(acc[c], full_scale);
                    row_out[xx * 3 + c] = @intCast(std.math.clamp(v, 0, 255));
                }
            }
        }
        gpa.free(buf);
        buf = out;
        cur_w = tw;
    }
    if (th != cur_h) {
        const wts = try precomputeWeights(gpa, cur_h, th);
        defer {
            gpa.free(wts.bounds);
            gpa.free(wts.weights);
        }
        const out = try gpa.alloc(u8, cur_w * th * 3);
        errdefer gpa.free(out);
        const half_scale: i64 = 2097152;
        const full_scale: i64 = 4194304;
        const row_elems = cur_w * 3;
        for (0..th) |yy| {
            const ymin = wts.bounds[yy * 2];
            const cnt = wts.bounds[yy * 2 + 1];
            const k = wts.weights[yy * wts.ksize ..][0..wts.ksize];
            const dst_row = out[yy * row_elems ..][0..row_elems];
            for (0..row_elems) |i| {
                var acc: i64 = half_scale;
                for (0..cnt) |y| acc += @as(i64, buf[(ymin + y) * row_elems + i]) * @as(i64, k[y]);
                const v = @divFloor(acc, full_scale);
                dst_row[i] = @intCast(std.math.clamp(v, 0, 255));
            }
        }
        gpa.free(buf);
        buf = out;
        cur_h = th;
    }
    return buf;
}

const Scratch = struct {
    x: []f32,
    normed: []f32,
    tmp: []f32,
    q: []f32,
    k: []f32,
    v: []f32,
    attn: []f32,
    ffn: []f32,

    fn init(gpa: std.mem.Allocator, np: usize, cfg: Config) !Scratch {
        var s: Scratch = undefined;
        var done: usize = 0;
        errdefer inline for (@typeInfo(Scratch).@"struct".field_names, 0..) |name, i| {
            if (i < done) gpa.free(@field(s, name));
        };
        const sizes = [_]usize{
            np * cfg.dim, // x
            np * cfg.dim, // normed
            np * cfg.dim, // tmp
            np * cfg.dim, // q
            np * cfg.dim, // k
            np * cfg.dim, // v
            np * cfg.dim, // attn
            np * cfg.ffn, // ffn
        };
        inline for (@typeInfo(Scratch).@"struct".field_names, 0..) |name, i| {
            @field(s, name) = try gpa.alloc(f32, sizes[i]);
            done = i + 1;
        }
        return s;
    }

    fn deinit(self: *Scratch, gpa: std.mem.Allocator) void {
        inline for (@typeInfo(Scratch).@"struct".field_names) |name| gpa.free(@field(self, name));
        self.* = undefined;
    }
};

test "resize lanczos handles a small image" {
    const gpa = std.testing.allocator;
    var src: [64 * 64 * 3]u8 = undefined;
    for (&src, 0..) |*v, i| v.* = @intCast(i % 256);
    const out = try resizeLanczos(gpa, &src, 64, 64, 56, 56);
    defer gpa.free(out);
    try std.testing.expectEqual(@as(usize, 56 * 56 * 3), out.len);
}

test "muse grid size matches the reference rules" {
    // 896x896 is exactly 32x32 merged patches (1024 merged tokens, inside the
    // 4096-token cap); the grid is patch-size-aligned, not capped per side.
    try std.testing.expectEqual(TargetSize{ .w = 896, .h = 896 }, gridSize(896, 896, 28, 4096));
    // Small images are not upscaled; the nearest patch*merge grid is chosen.
    const small = gridSize(64, 64, 28, 4096);
    try std.testing.expect(small.w % 28 == 0 and small.h % 28 == 0);
    // Huge images scale down under the merged-token cap.
    const big = gridSize(4000, 3000, 28, 4096);
    try std.testing.expect(big.w % 28 == 0 and big.h % 28 == 0);
    try std.testing.expect((big.w / 28) * (big.h / 28) <= 4096);
}

// Config + wiring against the real Amuse Glummer mmproj; skipped when absent.
test "muse glimmer vision loads from real mmproj" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const path = "/mnt/watch/models/llm/TheDrummer/Amuse-Glummer-30B-v1-GGUF/mmproj-TheDrummer_Amuse-Glummer-30B-v1-f16.gguf";
    try test_gate.requireModelFile(io, path);

    var g = try Gguf.open(gpa, io, path);
    defer g.deinit();
    var vit = try Vit.load(gpa, &g);
    defer vit.deinit();

    try std.testing.expectEqual(@as(usize, 50), vit.cfg.n_blocks);
    try std.testing.expectEqual(@as(usize, 1536), vit.cfg.dim);
    try std.testing.expectEqual(@as(usize, 16), vit.cfg.n_heads);
    try std.testing.expectEqual(@as(usize, 96), vit.cfg.headDim());
    try std.testing.expectEqual(@as(usize, 4096), vit.cfg.proj_hidden);
    try std.testing.expectEqual(@as(usize, 6656), vit.cfg.proj_dim);
    try std.testing.expect(!vit.cfg.xy_order);

    var pixels: [64 * 64 * 3]u8 = undefined;
    for (0..64) |y| for (0..64) |x| {
        const i = (y * 64 + x) * 3;
        pixels[i] = @intCast(x * 4);
        pixels[i + 1] = @intCast(y * 4);
        pixels[i + 2] = 128;
    };
    var enc = try vit.encode(io, gpa, &pixels, 64, 64);
    defer enc.deinit(gpa);
    try std.testing.expect(enc.grid_w >= 1 and enc.grid_h >= 1);
    try std.testing.expectEqual(enc.grid_w * enc.grid_h * vit.cfg.proj_dim, enc.embeds.len);
    for (enc.embeds) |e| try std.testing.expect(std.math.isFinite(e));

    // A non-square image wider than one 32-patch window: two horizontal
    // windows, a 64x4 patch grid, 64 merged tokens. Exercises the window
    // permutation/edge partial window that the square 64x64 case cannot.
    const w = 896;
    const h = 56;
    const wide = try gpa.alloc(u8, w * h * 3);
    defer gpa.free(wide);
    for (0..h) |y| for (0..w) |x| {
        const i = (y * w + x) * 3;
        wide[i] = @intCast((x * 4) % 256);
        wide[i + 1] = @intCast((y * 2) % 256);
        wide[i + 2] = 128;
    };
    var prep = try vit.prepare(gpa, wide, w, h);
    defer prep.deinit(gpa);
    // pw=64, ph=4 with a 32-patch window: nwin_w=2, nwin_h=1, offsets [0,128,256].
    try std.testing.expectEqual(@as(usize, 3), prep.win_offsets.len);
    try std.testing.expectEqual(@as(usize, 128), prep.win_offsets[1]);
    try std.testing.expectEqual(@as(usize, 256), prep.win_offsets[2]);
    var wide_enc = try vit.encode(io, gpa, wide, w, h);
    defer wide_enc.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 32), wide_enc.grid_w);
    try std.testing.expectEqual(@as(usize, 2), wide_enc.grid_h);
    try std.testing.expectEqual(@as(usize, 64 * vit.cfg.proj_dim), wide_enc.embeds.len);
    for (wide_enc.embeds) |e| try std.testing.expect(std.math.isFinite(e));
}

// The legacy `muse-glimmer` projector stores its learned position grid in
// transposed (xy) order and uses no `1.5` video compression. Reference
// embeddings were produced by llama.cpp's mtmd on the old mmproj with the same
// 56x112 gradient image (hand-built RGB, no resize outside the tower).
test "muse glimmer old projector matches llama.cpp on a non-square image" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const path = "/mnt/watch/models/llm/stuff/Muse-Glimmer-30b/mmproj-Muse-Glimmer-30B-f16.gguf";
    try test_gate.requireModelFile(io, path);
    const ref_path = "testdata/muse_glimmer_vit_old_56x112_ref.f32";
    try test_gate.requireModelFile(io, ref_path);

    var g = try Gguf.open(gpa, io, path);
    defer g.deinit();
    var vit = try Vit.load(gpa, &g);
    defer vit.deinit();
    try std.testing.expect(vit.cfg.xy_order);

    const w = 56;
    const h = 112;
    const pixels = try gpa.alloc(u8, w * h * 3);
    defer gpa.free(pixels);
    for (0..h) |y| for (0..w) |x| {
        const i = (y * w + x) * 3;
        pixels[i] = @intCast((x * 4) % 256);
        pixels[i + 1] = @intCast((y * 2) % 256);
        pixels[i + 2] = 128;
    };
    const ref_bytes = try std.Io.Dir.cwd().readFileAlloc(io, ref_path, gpa, .limited(1024 * 1024));
    defer gpa.free(ref_bytes);
    try std.testing.expectEqual(@as(usize, 0), ref_bytes.len % 4);
    const ref = std.mem.bytesAsSlice(f32, ref_bytes);
    try std.testing.expectEqual(@as(usize, 8 * vit.cfg.proj_dim), ref.len);

    var enc = try vit.encode(io, gpa, pixels, w, h);
    defer enc.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 2), enc.grid_w);
    try std.testing.expectEqual(@as(usize, 4), enc.grid_h);
    try std.testing.expectEqual(ref.len, enc.embeds.len);
    const pd = vit.cfg.proj_dim;
    var num: f64 = 0;
    var den: f64 = 0;
    var min_cos: f64 = 1;
    var t: usize = 0;
    while (t * pd < ref.len) : (t += 1) {
        // llama.cpp's graph leaves the host-side perception RMSNorm out of the
        // mmproj output, while `Vit.encode` applies it: compare directions, and
        // the residuals against a reference normalized to the same RMS (1).
        var raw_na: f64 = 0;
        for (ref[t * pd ..][0..pd]) |a| raw_na += @as(f64, a) * a;
        const scale = @sqrt(@as(f64, @floatFromInt(pd)) / raw_na);
        var dot: f64 = 0;
        var na: f64 = 0;
        var nb: f64 = 0;
        for (ref[t * pd ..][0..pd], enc.embeds[t * pd ..][0..pd]) |a, b| {
            const an = @as(f64, a) * scale;
            dot += an * b;
            na += an * an;
            nb += @as(f64, b) * b;
            num += (an - b) * (an - b);
            den += an * an;
        }
        min_cos = @min(min_cos, dot / (@sqrt(na) * @sqrt(nb)));
    }
    errdefer std.debug.print("old muse vit parity: min cos {d:.6}, rel RMSE {d:.6}\n", .{ min_cos, @sqrt(num / den) });
    try std.testing.expect(min_cos > 0.999);
    try std.testing.expect(@sqrt(num / den) < 0.03);
}
