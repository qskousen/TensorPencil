//! Vulkan compute context: loads libvulkan at runtime (core.dynlib, no C
//! linkage), owns one compute queue on the best available GPU, and executes
//! the embedded SPIR-V matmul kernels.
//!
//! v1 execution model is synchronous: activations travel over mapped
//! host-visible buffers each call, weights are uploaded once into
//! device-local memory and cached by their host pointer. Good enough to
//! offload DiT-sized GEMMs; keeping activations resident on the GPU across a
//! whole forward pass is the planned next step.

const std = @import("std");
const test_device = @import("test_device.zig");
const pipe_cache_file = @import("pipe_cache.zig");
const builtin = @import("builtin");
const dynlib = @import("tp_core").dynlib;
const tp_core = @import("tp_core");
const static_data = tp_core.static_data;
const build_options = @import("build_options");
pub const vk = @import("vk.zig");
const spv = @import("spv.zig");
const hazard = @import("hazard.zig");
const host_stamp = @import("host_stamp.zig");
const host_keyed = @import("host_keyed.zig");
const weight_pin = @import("weight_pin.zig");
pub const coopmat = @import("coopmat.zig");

/// Output rows the int8 cooperative GEMM stores per tile; a weight's rows must be a
/// multiple of it.
pub const i8_row_tile: usize = 16 * coopmat.i8_nt;
const convrot = @import("tp_ops").convrot;
const ops = @import("tp_ops");
const mem_tag = @import("mem_tag.zig");
const sample = @import("tp_core").sample;
pub const MemTag = mem_tag.MemTag;

const matmul_f8_spv = @embedFile("matmul_f8_spv");
const matmul_f32_spv = @embedFile("matmul_f32_spv");
const transpose_spv = @embedFile("transpose_spv");
const eltwise_spv = @embedFile("eltwise_spv");
const attn_batched_spv = @embedFile("attn_batched_spv");
const dual_spv = @embedFile("dual_spv");
const dual_table = @import("kernels/dual_table.zig");
pub const Dt = dual_table.Dt;
const iq_grid = @import("kernels/iq_grid.zig");

/// Push constants for the standalone `attn_batched` kernel (matches the Push
/// struct in kernels/attn_batched.zig: u0=total, u1=n_heads, u2=n_kv, u3=hd,
/// f0=scale, u4=bounds offset). Distinct layout from EltPush (f0 at offset 16, not 24).
const AttnBatchedPush = extern struct {
    u0: u32 = 0,
    u1: u32 = 0,
    u2: u32 = 0,
    u3: u32 = 0,
    f0: f32 = 0,
    u4: u32 = 0,
};

/// Probe hook: when true, `Context.init` logs every cooperative-matrix config
/// the device advertises (component types + M/N/K + scope). Used by
/// `TensorPencil gpu-test` to survey int8 tensor-core availability.
pub var dump_coop_configs: bool = false;

/// std.posix.getenv is gone and we link libc (same as pipeline.zig).
extern fn getenv(name: [*:0]const u8) ?[*:0]const u8;

/// Whether `Context.init` may screen the coop warp tiles on a device it has no measurement
/// for. Library consumers who cannot accept a sub-second first-run cost, or a write under
/// the user's cache dir, set this false; `TP_COOP_AUTOTUNE=0` does the same from outside.
/// An already-cached device never screens either way.
pub var autotune_tiles: bool = true;

/// Whether the pipeline cache is read from and written to the user's cache dir
/// (`pipe_cache.zig`). Off (or `TP_VK_PIPELINE_CACHE=0`), every run compiles every kernel
/// it binds.
pub var persist_pipeline_cache: bool = true;

/// Overrides where the measured-tile cache lives, for an embedder that keeps its own state
/// directory rather than using `TP_COOP_TILE_CACHE` or the XDG location.
pub var tile_cache_path: ?[]const u8 = null;

/// Warp count of the f16-weight coop GEMM (`buildGemmShared` with warps8 = false),
/// in a 2 x (n/2) grid. Named because the tile arithmetic below and the shader must
/// agree on it.
const coop_f16w_warps: u32 = 4;

/// Whether the f16 coop GEMM can be BUILT at this warp tile on this device. Checks
/// only what is queryable: the fragments must tile the warp, the A and B staging must
/// divide evenly over the workgroup's threads, and the workgroup storage must fit.
/// It deliberately says nothing about which legal tile is FAST — that depends on the
/// register budget per lane, which Vulkan does not expose, so it is measured
/// (`tune-coop`) rather than derived.
pub fn coopTileFits(wm: u32, wn: u32, coop_m: u32, coop_n: u32, max_shared: u32, max_invocations: u32) bool {
    if (wm == 0 or wn == 0 or coop_m == 0 or coop_n == 0) return false;
    if (wm % coop_m != 0 or wn % coop_n != 0) return false;
    // acc_phi / ma are sized [8][8] in the emitter.
    if (wm / coop_m > 8 or wn / coop_n > 8) return false;
    const threads = coop_f16w_warps * coopmat.subgroup_lanes;
    if (threads > max_invocations) return false;
    const a_rows = 2 * wm;
    const wg_n = (coop_f16w_warps / 2) * wn;
    // A stages 8 f16 per uvec4, B stages 16 f16 per thread per pass; both must cover
    // the sub-slab in a whole number of passes, at most 4 (the staging arrays' size).
    const a_quads = a_rows * 32 / 8;
    const b_chunks = 32 * wg_n / 16;
    if (a_quads % threads != 0 or b_chunks % threads != 0) return false;
    if (a_quads / threads > 4 or b_chunks / threads > 4) return false;
    if (coopmat.gemmSharedBytes(wm, wn, coop_f16w_warps, false) > max_shared) return false;
    return true;
}

/// Whether the shared-staged int8 coop GEMM can be BUILT at this warp tile. Same
/// intent as `coopTileFits` but the int8 kernel's staging differs: int8 packs 4 per
/// u32, the k step is 64, and the fused-scale variant stages a fragment per warp
/// through extra workgroup scratch.
pub fn coopI8TileFits(wm: u32, wn: u32, fm: u32, fnn: u32, nwarps: u32, max_shared: u32, max_invocations: u32) bool {
    if (wm == 0 or wn == 0 or fm == 0 or fnn == 0) return false;
    if (wm % fm != 0 or wn % fnn != 0) return false;
    if (wm / fm > 8 or wn / fnn > 8) return false;
    const threads = nwarps * coopmat.subgroup_lanes;
    if (threads > max_invocations) return false;
    const k_step: u32 = 64;
    const wgn = (nwarps / 2) * wn;
    if (wgn % 4 != 0) return false;
    const a_u32 = (2 * wm) * (k_step / 4);
    const b_u32 = k_step * (wgn / 4);
    if (a_u32 % threads != 0 or b_u32 % threads != 0) return false;
    // Slabs plus the fused-scale scratch (one fragment per warp), all s32/u32.
    const shared_bytes = (a_u32 + b_u32) * 4 + nwarps * fm * fnn * 4;
    if (shared_bytes > max_shared) return false;
    return true;
}

// The measured-tile cache, read at init so the pipelines are built at the chosen tile the
// first time rather than re-tiled afterwards. `tune-coop` writes it.
/// Where the tile cache lives. `TP_COOP_TILE_CACHE` names the file outright; otherwise it
/// is `coop_tile` in the cache dir (`pipe_cache.path`). Null when there is none, which just
/// means "no cache", not an error.
pub fn coopTileCachePath(buf: []u8) ?[:0]const u8 {
    if (tile_cache_path) |v| {
        if (v.len + 1 > buf.len) return null;
        @memcpy(buf[0..v.len], v);
        buf[v.len] = 0;
        return buf[0..v.len :0];
    }
    if (getenv("TP_COOP_TILE_CACHE")) |p| {
        const v = std.mem.sliceTo(p, 0);
        if (v.len + 1 > buf.len) return null;
        @memcpy(buf[0..v.len], v);
        buf[v.len] = 0;
        return buf[0..v.len :0];
    }
    const p = pipe_cache_file.path(buf[0 .. buf.len - 1], "coop_tile") orelse return null;
    buf[p.len] = 0;
    return buf[0..p.len :0];
}

/// Key identifying a device+driver in the cache. Includes the driver version so a driver
/// update re-measures rather than trusting a number produced by different codegen.
pub fn coopTileCacheKey(buf: []u8, props: vk.PhysicalDeviceProperties) ?[]const u8 {
    return std.mem.print(buf, "{x}:{x}:{x}", .{ props.vendor_id, props.device_id, props.driver_version }) catch null;
}

pub const CachedTiles = struct { f16w: ?[2]u32 = null, i8: ?[2]u32 = null };

/// Read this device's measured tiles. A missing, unreadable or unparsable file yields
/// nulls: not measured yet is the normal case, never a failure.
pub fn readCoopTileCacheText(io: std.Io, buf: []u8) ?[]const u8 {
    var pbuf: [512]u8 = undefined;
    const path = coopTileCachePath(&pbuf) orelse return null;
    const f = std.Io.Dir.openFileAbsolute(io, path, .{ .mode = .read_only }) catch return null;
    defer f.close(io);
    const len = f.length(io) catch return null;
    const want = @min(buf.len, @as(usize, @intCast(len)));
    if (want == 0) return null;
    const n = f.readPositionalAll(io, buf[0..want], 0) catch return null;
    return if (n == 0) null else buf[0..n];
}

pub fn readCoopTileCache(io: std.Io, props: vk.PhysicalDeviceProperties) CachedTiles {
    var text_buf: [8192]u8 = undefined;
    const text = readCoopTileCacheText(io, &text_buf) orelse return .{};
    const n = text.len;
    var kbuf: [64]u8 = undefined;
    const key = coopTileCacheKey(&kbuf, props) orelse return .{};

    var out: CachedTiles = .{};
    var lines = std.mem.splitScalar(u8, text[0..n], '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (line.len == 0 or line[0] == '#') continue;
        var fields = std.mem.tokenizeAny(u8, line, " \t");
        const lk = fields.next() orelse continue;
        if (!std.mem.eql(u8, lk, key)) continue;
        while (fields.next()) |fld| {
            const eq = std.mem.findScalar(u8, fld, '=') orelse continue;
            const name = fld[0..eq];
            var mn = std.mem.splitScalar(u8, fld[eq + 1 ..], 'x');
            const a_s = mn.next() orelse continue;
            const b_s = mn.next() orelse continue;
            const wm = std.fmt.parseInt(u32, a_s, 10) catch continue;
            const wn = std.fmt.parseInt(u32, b_s, 10) catch continue;
            if (std.mem.eql(u8, name, "f16")) out.f16w = .{ wm, wn };
            if (std.mem.eql(u8, name, "i8")) out.i8 = .{ wm, wn };
        }
    }
    return out;
}

/// Write this device's measured tiles, preserving every other device's line so one cache
/// serves a multi-GPU box. Best effort: a failure costs persistence, not the result.
/// Shared by `tune-coop` and the init-time screen so the format has one implementation.
pub fn writeCoopTileCache(io: std.Io, key: []const u8, f16w: [2]u32, i8t: [2]u32) void {
    if (key.len == 0) return;
    var pbuf: [512]u8 = undefined;
    const path = coopTileCachePath(&pbuf) orelse return;

    var out: [8192]u8 = undefined;
    const hdr = "# TensorPencil measured coop warp tiles: <vendor>:<device>:<driver> f16=MxN i8=MxN\n";
    @memcpy(out[0..hdr.len], hdr);
    var n: usize = hdr.len;
    var tbuf: [8192]u8 = undefined;
    if (readCoopTileCacheText(io, &tbuf)) |text| {
        var lines = std.mem.splitScalar(u8, text, '\n');
        while (lines.next()) |raw| {
            const line = std.mem.trim(u8, raw, " \t\r");
            if (line.len == 0 or line[0] == '#') continue;
            var f = std.mem.tokenizeAny(u8, line, " \t");
            const lk = f.next() orelse continue;
            if (std.mem.eql(u8, lk, key)) continue;
            if (n + line.len + 1 > out.len) break;
            @memcpy(out[n .. n + line.len], line);
            n += line.len;
            out[n] = '\n';
            n += 1;
        }
    }
    const mine = std.mem.print(out[n..], "{s} f16={d}x{d} i8={d}x{d}\n", .{ key, f16w[0], f16w[1], i8t[0], i8t[1] }) catch return;
    n += mine.len;

    pipe_cache_file.write(io, path, out[0..n]) catch return;
}

/// Pick a screened tile: the fastest candidate that beats the 64x64 default by `win` in
/// EVERY pass. Anything less agreed-upon keeps the default, so a noisy screen cannot
/// commit to a wrong tile -- it can only decline to change one.
fn pickScreened(cands: []const [2]u32, passes: *const [2][9]f64, win: f64) [2]u32 {
    var base: [2]f64 = .{ std.math.inf(f64), std.math.inf(f64) };
    for (cands, 0..) |c, ci| if (c[0] == 64 and c[1] == 64) {
        for (passes, 0..) |pp, pi| base[pi] = pp[ci];
    };
    if (!std.math.isFinite(base[0]) or !std.math.isFinite(base[1])) {
        // No 64x64 reference (the device cannot express it): take the pass-wise best.
        var best: [2]u32 = cands[0];
        var best_ms = std.math.inf(f64);
        for (cands, 0..) |c, ci| {
            const worst = @max(passes[0][ci], passes[1][ci]);
            if (worst < best_ms) {
                best_ms = worst;
                best = c;
            }
        }
        return best;
    }
    var best: [2]u32 = .{ 64, 64 };
    var best_ms = @min(base[0], base[1]);
    for (cands, 0..) |c, ci| {
        if (c[0] == 64 and c[1] == 64) continue;
        if (passes[0][ci] > base[0] * win or passes[1][ci] > base[1] * win) continue;
        const worst = @max(passes[0][ci], passes[1][ci]);
        if (worst < best_ms) {
            best_ms = worst;
            best = c;
        }
    }
    return best;
}

/// int8 twin of `coopTileCandidates`.
pub fn coopI8TileCandidates(fm: u32, fnn: u32, nwarps: u32, max_shared: u32, max_invocations: u32, out: *[9][2]u32) []const [2]u32 {
    const sides = [_]u32{ 64, 32, 16 };
    var n: usize = 0;
    for (sides) |wm| for (sides) |wn| {
        if (coopI8TileFits(wm, wn, fm, fnn, nwarps, max_shared, max_invocations)) {
            out[n] = .{ wm, wn };
            n += 1;
        }
    };
    return out[0..n];
}

/// Every warp tile worth measuring on this device, widest first. Powers of two from
/// 64 down: 64 is what a ~255-register-per-thread device wants, 32 suits a lane with
/// far less, and 16 is included so a very small register file has somewhere to go
/// (it is usually rejected by the staging divisibility check).
pub fn coopTileCandidates(coop_m: u32, coop_n: u32, max_shared: u32, max_invocations: u32, out: *[9][2]u32) []const [2]u32 {
    const sides = [_]u32{ 64, 32, 16 };
    var n: usize = 0;
    for (sides) |wm| for (sides) |wn| {
        if (coopTileFits(wm, wn, coop_m, coop_n, max_shared, max_invocations)) {
            out[n] = .{ wm, wn };
            n += 1;
        }
    };
    return out[0..n];
}

/// Short name for a coopmat component type; panic-safe for values outside the
/// known set (drivers may advertise types this build doesn't enumerate).
fn componentName(t: vk.ComponentTypeKHR) []const u8 {
    return switch (t) {
        .float16 => "f16",
        .float32 => "f32",
        .float64 => "f64",
        .sint8 => "s8",
        .sint16 => "s16",
        .sint32 => "s32",
        .sint64 => "s64",
        .uint8 => "u8",
        .uint16 => "u16",
        .uint32 => "u32",
        .uint64 => "u64",
        .bfloat16 => "bf16",
        else => "?",
    };
}

const wg_x = 16; // threads per workgroup, column direction
const wg_y = 16; // threads per workgroup, token direction
// Transpose kernel workgroup shape (dispatch math in weightBuffer).
const tr_wg_x = 64;
const tr_wg_y = 4;
// Per-thread register tile; must match src/gpu/kernels/common.zig (tm/tn).
const tile_m = 8;
const tile_n = 8;

/// Dense-GEMV weight storage dtype. The integer values are the `u4` dtype flag
/// the gemv_partial / gemv_partial4 kernels branch on; `esize()` is the
/// per-element byte count weightBuffer transposes with (and picks the matching
/// transpose pipeline: 1->f8, 2->bf16, 4->f32).
pub const WCode = enum(u32) {
    f32 = 0,
    f8 = 1,
    bf16 = 2,
    /// int8 convrot rows, scaled per row by the combine (`opI8Gemv`).
    i8 = 3,

    pub fn esize(self: WCode) u64 {
        return switch (self) {
            .f8, .i8 => 1,
            .bf16 => 2,
            .f32 => 4,
        };
    }
};

const Push = extern struct {
    m: u32,
    rows: u32,
    cols: u32,
    w_stride: u32,
    has_bias: u32,
    scale: f32,
};

/// GPU top-k selection (opTopK): `topk_lanes` lanes each keep their `topk_m`
/// highest candidates, so the host does exact top-k over topk_lanes*topk_m
/// downloaded pairs. `topk_m` MUST match kernels/eltwise.zig. Exact in practice
/// for the sampler's k (<= 512): far more slots than any lane can plausibly own.
pub const topk_m = 8;
pub const topk_lanes = 1024;

/// Eltwise/attention kernels and their workgroup shapes (kernels/eltwise.zig).
/// KV storage format of the LLM decode-attention / KV store ops (mirrors
/// llm.kv_cache.KvDtype). q8_0 is the ggml 34-byte block (f16 scale + 32 i8).
pub const KvFmt = enum { f32, f16, q8_0 };

/// DIAGNOSTIC: the stages `opMatmulCoopQuant` leaves out (wrong output), so
/// `vk-bq-bench` can time the rest: `.pack` drops the k-major transpose, `.expand` the
/// dequant too.
pub var bench_bq_skip: enum { none, pack, expand } = .none;

/// Run the int8 prep as the 3-pass chain at every width, for an A/B against the fused
/// kernel (`diffusion-profile --ab prep3`).
pub var force_i8_prep_3pass: bool = false;

/// Every e4m3 code as f32, the table `dequant_fp8_*` decodes through.
const fp8_table: [256]f32 = blk: {
    @setEvalBranchQuota(100000);
    var t: [256]f32 = undefined;
    for (&t, 0..) |*v, i| v.* = tp_core.dtype.f8e4m3ToF32(@intCast(i));
    break :blk t;
};

/// Which pass of the two-pass flash attention (`coopmat.buildFlashAttn`). Named rather than
/// inline so a caller can pass it through `@call`.
pub const FlashPass = enum { md, out };

pub const Elt = enum(usize) { act_steer, rmsnorm, rms_apply_w, rms_partial, rms_combine, modulate, gated_add, add, silu_mul, sigmoid_mul, silu_mul_h16, sigmoid_mul_h16, rope_inter, gather_kmajor, gather_kmajor_h16, attn_scores, softmax_partial, softmax_combine, attn_out, f32_to_h16, pad_h16, vae_norm, im2col, bias_compact, gather_kmajor16, silu_mul16, sigmoid_mul_g16, gated_add16, rope_half, copy, rotate_fwht, rowmax_i8, rowscale_i8, quantize_i8, w4a8_decode_t, i4_decode_t, nvfp4_decode_t, scale_i32, scale_concat, gemv_partial, gemv_combine, gemv_partial4, gemv_combine4, l2norm_rows, deinterleave2, gdn_gates, gdn_conv_step, gdn_delta_step, gelu_mul, gelu, layernorm, attn_full, pad_bf16, relu, add_relu, argmax_reduce, argmax_final, topk_reduce, kv_store_f16, penalize, kv_store_q8_0, transpose_kmajor16, gn_stats, gn_combine, gn_apply, silu, geglu, concat_ch, attn_cross, head_pad_h16, head_unpad, im2col_sd, attn_causal_batched, gelu_quick, gelu_erf, scale_f32, add_scaled, gelu_quick_mul, softplus_gate, rope_half_pos, rope_half_part, deinterleave3, gdn_gates_batch, gdn_conv_batch, gdn_conv_state, head_pad, gather_head, gather_vt, scatter_head, gather_head_b, gather_vt_b, scatter_head_b, f16_to_f32, bias_add, add_bias_rows, gather_rows, scatter_add_rows, moe_combine, moe_route, gemv_rows_f32, rope_imrope, rope_imrope_pos, rope_vision, rope_vision_gemma4, im2col1d, im2col3d, aa_up_snake, aa_down, convt1d_ca, snake1d_ca, mean_heads_pool, dequant_fp8_f16, dequant_fp8_bf16, dequant_q8_0_f16, dequant_q8_0_bf16, dequant_q4_0_f16, dequant_q4_0_bf16, dequant_q4_1_f16, dequant_q4_1_bf16, dequant_q5_0_f16, dequant_q5_0_bf16, dequant_q5_1_f16, dequant_q5_1_bf16, dequant_q1_0_f16, dequant_q1_0_bf16, dequant_q2_0_g64_f16, dequant_q2_0_g64_bf16, dequant_q2_0_g128_f16, dequant_q2_0_g128_bf16, dequant_iq4_nl_f16, dequant_iq4_nl_bf16, dequant_iq4_xs_f16, dequant_iq4_xs_bf16, dequant_q4_k_f16, dequant_q4_k_bf16, dequant_q5_k_f16, dequant_q5_k_bf16, dequant_q6_k_f16, dequant_q6_k_bf16, group_rmsnorm, rms_mod, rms_mod_h16, ln_mod, l2norm_rows_g, rope_half_span_pos, rope_inter_span_pos, pixel_shuffle, im2col_stride, dw_conv3, col_mean, mul_cols_sigmoid, nerf_feat, patch_scatter, win_gather, win_scatter, modulate_pr, gated_add_pr, dequant_q2_k_f16, dequant_q2_k_bf16, dequant_q3_k_f16, dequant_q3_k_bf16, dequant_iq2_xxs_f16, dequant_iq2_xxs_bf16, dequant_iq2_xs_f16, dequant_iq2_xs_bf16, dequant_iq3_xxs_f16, dequant_iq3_xxs_bf16, dequant_iq3_s_f16, dequant_iq3_s_bf16, gemv_dual_q2_k, gemv_dual_q2_k_q8, gemv_dual_q2_k_sdot, gemv_dual_q3_k, gemv_dual_q3_k_q8, gemv_dual_q3_k_sdot, gemv_dual_q4_k, gemv_dual_q4_k_q8, gemv_dual_q4_k_sdot, gemv_dual_q8_0, gemv_dual_q8_0_q8, gemv_dual_q8_0_sdot, gemv_dual_q4_0, gemv_dual_q4_0_q8, gemv_dual_q4_0_sdot, gemv_dual_q4_1, gemv_dual_q4_1_q8, gemv_dual_q4_1_sdot, gemv_dual_q5_0, gemv_dual_q5_0_q8, gemv_dual_q5_0_sdot, gemv_dual_q5_1, gemv_dual_q5_1_q8, gemv_dual_q5_1_sdot, gemv_dual_iq4_nl, gemv_dual_iq4_nl_q8, gemv_dual_iq4_nl_sdot, gemv_dual_iq4_xs, gemv_dual_iq4_xs_q8, gemv_dual_iq4_xs_sdot, gemv_dual_q5_k, gemv_dual_q5_k_q8, gemv_dual_q5_k_sdot, gemv_dual_q6_k, gemv_dual_q6_k_q8, gemv_dual_q6_k_sdot, gemv_dual_q1_0, gemv_dual_q1_0_q8, gemv_dual_q1_0_sdot, gemv_dual_q2_0_g64, gemv_dual_q2_0_g64_q8, gemv_dual_q2_0_g64_sdot, gemv_dual_q2_0_g128, gemv_dual_q2_0_g128_q8, gemv_dual_q2_0_g128_sdot, gemv_dual_iq2_xxs, gemv_dual_iq2_xxs_q8, gemv_dual_iq2_xxs_sdot, gemv_dual_iq2_xs, gemv_dual_iq2_xs_q8, gemv_dual_iq2_xs_sdot, gemv_dual_iq3_xxs, gemv_dual_iq3_xxs_q8, gemv_dual_iq3_xxs_sdot, gemv_dual_iq3_s, gemv_dual_iq3_s_q8, gemv_dual_iq3_s_sdot, compact_acc, attn_rows_f32, attn_rows_f16, attn_rows_q8, attn_merge, gdn_delta_chunk_d64, gdn_delta_chunk_d128, quantize_q8_1, gemv4_dual_q2_k, gemv4_dual_q2_k_sdot, gemv4_dual_q3_k, gemv4_dual_q3_k_sdot, gemv4_dual_q4_k, gemv4_dual_q4_k_sdot, gemv4_dual_q8_0, gemv4_dual_q8_0_sdot, gemv4_dual_q4_0, gemv4_dual_q4_0_sdot, gemv4_dual_q4_1, gemv4_dual_q4_1_sdot, gemv4_dual_q5_0, gemv4_dual_q5_0_sdot, gemv4_dual_q5_1, gemv4_dual_q5_1_sdot, gemv4_dual_iq4_nl, gemv4_dual_iq4_nl_sdot, gemv4_dual_iq4_xs, gemv4_dual_iq4_xs_sdot, gemv4_dual_q5_k, gemv4_dual_q5_k_sdot, gemv4_dual_q6_k, gemv4_dual_q6_k_sdot, gemv4_dual_q1_0, gemv4_dual_q1_0_sdot, gemv4_dual_q2_0_g64, gemv4_dual_q2_0_g64_sdot, gemv4_dual_q2_0_g128, gemv4_dual_q2_0_g128_sdot, gemv4_dual_iq2_xxs, gemv4_dual_iq2_xxs_sdot, gemv4_dual_iq2_xs, gemv4_dual_iq2_xs_sdot, gemv4_dual_iq3_xxs, gemv4_dual_iq3_xxs_sdot, gemv4_dual_iq3_s, gemv4_dual_iq3_s_sdot, gemvx_dual_q2_k, gemvx_dual_q2_k_sdot, gemvx_dual_q3_k, gemvx_dual_q3_k_sdot, gemvx_dual_q4_k, gemvx_dual_q4_k_sdot, gemvx_dual_q8_0, gemvx_dual_q8_0_sdot, gemvx_dual_q4_0, gemvx_dual_q4_0_sdot, gemvx_dual_q4_1, gemvx_dual_q4_1_sdot, gemvx_dual_q5_0, gemvx_dual_q5_0_sdot, gemvx_dual_q5_1, gemvx_dual_q5_1_sdot, gemvx_dual_iq4_nl, gemvx_dual_iq4_nl_sdot, gemvx_dual_iq4_xs, gemvx_dual_iq4_xs_sdot, gemvx_dual_q5_k, gemvx_dual_q5_k_sdot, gemvx_dual_q6_k, gemvx_dual_q6_k_sdot, gemvx_dual_q1_0, gemvx_dual_q1_0_sdot, gemvx_dual_q2_0_g64, gemvx_dual_q2_0_g64_sdot, gemvx_dual_q2_0_g128, gemvx_dual_q2_0_g128_sdot, gemvx_dual_iq2_xxs, gemvx_dual_iq2_xxs_sdot, gemvx_dual_iq2_xs, gemvx_dual_iq2_xs_sdot, gemvx_dual_iq3_xxs, gemvx_dual_iq3_xxs_sdot, gemvx_dual_iq3_s, gemvx_dual_iq3_s_sdot, attn_rows_g2_f32, attn_rows_g2_f16, attn_rows_g2_q8, attn_rows_g4_f32, attn_rows_g4_f16, attn_rows_g4_q8, attn_rows_g8_f32, attn_rows_g8_f16, attn_rows_g8_q8, norm_rope, norm_rope_f16, norm_rope_bf16, norm_rope_f32_f16, norm_rope_f32_bf16, add_f16, add_bf16, geglu_f16, geglu_bf16, bias_compact_f16, bias_compact_bf16, add_bias_rows_f16, add_bias_rows_bf16, gn_apply_f16, gn_apply_bf16, im2col_sd_f16, im2col_sd_bf16, layernorm_f16, layernorm_bf16, gn_stats_f16, gn_stats_bf16, pad_h16_f16, pad_h16_bf16, pad_bf16_f16, pad_bf16_bf16, bias_add_f16, bias_add_bf16, scale_i32_f16, scale_i32_bf16, copy_f16, copy_bf16, copy_f32_f16, copy_f32_bf16, copy_f16_f32, copy_bf16_f32, concat_ch_f16, concat_ch_bf16, compact_acc_f16, compact_acc_bf16, silu_mul_f16, silu_mul_bf16, sigmoid_mul_f16, sigmoid_mul_bf16, gated_add_f16, gated_add_bf16, rope_inter_f16, rope_inter_bf16, act_steer_f16, act_steer_bf16, rmsnorm_f16, rmsnorm_bf16, rms_mod_f16, rms_mod_bf16, rms_mod_h16_f16, rms_mod_h16_bf16, modulate_f16, modulate_bf16, gelu_erf_f16, gelu_erf_bf16, ln_mod_f16, ln_mod_bf16, gelu_f16, gelu_bf16, flag_nonfinite, flag_nonfinite_f16, flag_nonfinite_bf16, add_scaled_f16, add_scaled_bf16, gated_add_scaled, gated_add_scaled_f16, gated_add_scaled_bf16, wo_unpack_f32, transpose_pad_f32, vae_norm_f16, vae_norm_bf16, im2col_h16, im2col_h16_f16, im2col_h16_bf16, im2col_bf16, im2col_bf16_f16, im2col_bf16_bf16, silu_f16, silu_bf16, modulate_pr_f16, modulate_pr_bf16, gated_add_pr_f16, gated_add_pr_bf16, dw_conv3_f16, dw_conv3_bf16, col_mean_f16, col_mean_bf16, mul_cols_sigmoid_f16, mul_cols_sigmoid_bf16, nerf_feat_f16, nerf_feat_bf16, layernorm_f32_f16, layernorm_f32_bf16, kron_mix, kron_mix_f16, kron_mix_bf16, kron_stack, kron_stack_f16, kron_stack_bf16, dora_rows, dora_rows_f16, dora_rows_bf16, dora_cols, dora_cols_f16, dora_cols_bf16, situ, situ_f16, situ_bf16, dup_up_add, dup_up_add_f16, dup_up_add_bf16, w6a8_decode, w6a8_decode_t, attn_bounded, mul_cols, mul_cols_f16, mul_cols_bf16, svdq_decode, svdq_decode_t, svdq_unpack, svdq_unpack_f16, svdq_unpack_bf16, act_rot_direct, adaln_table, adaln_table_f16, adaln_table_bf16, silu_mul_scaled, silu_mul_scaled_f16, silu_mul_scaled_bf16, scale_to, scale_to_f16, scale_to_bf16, relu_f16, relu_bf16, add_relu_f16, add_relu_bf16, rgb8_pack, softmax_partial_f32, attn_p16, conv3_narrow_f32_f32, conv3_narrow_f32_f16, conv3_narrow_f32_bf16, conv3_narrow_f16_f32, conv3_narrow_f16_f16, conv3_narrow_f16_bf16, conv3_narrow_bf16_f32, conv3_narrow_bf16_f16, conv3_narrow_bf16_bf16, embed_gather_f32, embed_gather_f16, embed_gather_bf16, embed_gather_q4_0, embed_gather_q4_1, embed_gather_q5_0, embed_gather_q5_1, embed_gather_q8_0, embed_gather_q2_k, embed_gather_q3_k, embed_gather_q4_k, embed_gather_q5_k, embed_gather_q6_k, embed_gather_iq4_nl, embed_gather_iq4_xs, embed_gather_iq2_xxs, embed_gather_iq2_xs, embed_gather_iq3_xxs, embed_gather_iq3_s, embed_gather_q1_0, embed_gather_q2_0_g64, embed_gather_q2_0_g128, relu2, mamba2_conv_step, mamba2_step, tanh, add_row_scaled };
const elt_entry_sizes = [_]EntrySize{
    dualEntry("act_steer"),
    dualEntry("rmsnorm"),
    dualEntry("rms_apply_w"),
    dualEntry("rms_partial"),
    dualEntry("rms_combine"),
    dualEntry("modulate"),
    dualEntry("gated_add"),
    dualEntry("add"),
    dualEntry("silu_mul"),
    dualEntry("sigmoid_mul"),
    dualEntry("silu_mul_h16"),
    dualEntry("sigmoid_mul_h16"),
    dualEntry("rope_inter"),
    dualEntry("gather_kmajor"),
    dualEntry("gather_kmajor_h16"),
    .{ .name = "attn_scores", .x = 16, .y = 16 },
    dualEntry("softmax_partial"),
    dualEntry("softmax_combine"),
    .{ .name = "attn_out", .x = 16, .y = 16 },
    dualEntry("f32_to_h16"),
    dualEntry("pad_h16"),
    dualEntry("vae_norm"),
    dualEntry("im2col"),
    dualEntry("bias_compact"),
    dualEntry("gather_kmajor16"),
    dualEntry("silu_mul16"),
    dualEntry("sigmoid_mul_g16"),
    dualEntry("gated_add16"),
    dualEntry("rope_half"),
    dualEntry("copy"),
    .{ .name = "rotate_fwht", .x = 64, .y = 1 },
    dualEntry("rowmax_i8"),
    dualEntry("rowscale_i8"),
    dualEntry("quantize_i8"),
    .{ .name = "w4a8_decode_t", .x = 256, .y = 1 },
    .{ .name = "i4_decode_t", .x = 256, .y = 1 },
    .{ .name = "nvfp4_decode_t", .x = 256, .y = 1 },
    dualEntry("scale_i32"),
    dualEntry("scale_concat"),
    .{ .name = "gemv_partial", .x = 256, .y = 1 },
    dualEntry("gemv_combine"),
    .{ .name = "gemv_partial4", .x = 256, .y = 1 },
    dualEntry("gemv_combine4"),
    dualEntry("l2norm_rows"),
    dualEntry("deinterleave2"),
    dualEntry("gdn_gates"),
    dualEntry("gdn_conv_step"),
    .{ .name = "gdn_delta_step", .x = 16, .y = 1 },
    dualEntry("gelu_mul"),
    dualEntry("gelu"),
    dualEntry("layernorm"),
    .{ .name = "attn_full", .x = 64, .y = 1 },
    dualEntry("pad_bf16"),
    dualEntry("relu"),
    dualEntry("add_relu"),
    dualEntry("argmax_reduce"),
    dualEntry("argmax_final"),
    dualEntry("topk_reduce"),
    dualEntry("kv_store_f16"),
    dualEntry("penalize"),
    .{ .name = "kv_store_q8_0", .x = 256, .y = 1 },
    dualEntry("transpose_kmajor16"),
    dualEntry("gn_stats"),
    dualEntry("gn_combine"),
    dualEntry("gn_apply"),
    dualEntry("silu"),
    dualEntry("geglu"),
    dualEntry("concat_ch"),
    .{ .name = "attn_cross", .x = 64, .y = 1 },
    dualEntry("head_pad_h16"),
    dualEntry("head_unpad"),
    dualEntry("im2col_sd"),
    .{ .name = "attn_causal_batched", .x = 64, .y = 1 },
    dualEntry("gelu_quick"),
    dualEntry("gelu_erf"),
    dualEntry("scale_f32"),
    dualEntry("add_scaled"),
    dualEntry("gelu_quick_mul"),
    dualEntry("softplus_gate"),
    dualEntry("rope_half_pos"),
    dualEntry("rope_half_part"),
    dualEntry("deinterleave3"),
    dualEntry("gdn_gates_batch"),
    dualEntry("gdn_conv_batch"),
    dualEntry("gdn_conv_state"),
    dualEntry("head_pad"),
    dualEntry("gather_head"),
    dualEntry("gather_vt"),
    dualEntry("scatter_head"),
    dualEntry("gather_head_b"),
    dualEntry("gather_vt_b"),
    dualEntry("scatter_head_b"),
    dualEntry("f16_to_f32"),
    dualEntry("bias_add"),
    dualEntry("add_bias_rows"),
    dualEntry("gather_rows"),
    dualEntry("scatter_add_rows"),
    dualEntry("moe_combine"),
    dualEntry("moe_route"),
    dualEntry("gemv_rows_f32"),
    dualEntry("rope_imrope"),
    dualEntry("rope_imrope_pos"),
    dualEntry("rope_vision"),
    dualEntry("rope_vision_gemma4"),
    dualEntry("im2col1d"),
    dualEntry("im2col3d"),
    dualEntry("aa_up_snake"),
    dualEntry("aa_down"),
    dualEntry("convt1d_ca"),
    dualEntry("snake1d_ca"),
    dualEntry("mean_heads_pool"),
    dualEntry("dequant_fp8_f16"),
    dualEntry("dequant_fp8_bf16"),
    dualEntry("dequant_q8_0_f16"),
    dualEntry("dequant_q8_0_bf16"),
    dualEntry("dequant_q4_0_f16"),
    dualEntry("dequant_q4_0_bf16"),
    dualEntry("dequant_q4_1_f16"),
    dualEntry("dequant_q4_1_bf16"),
    dualEntry("dequant_q5_0_f16"),
    dualEntry("dequant_q5_0_bf16"),
    dualEntry("dequant_q5_1_f16"),
    dualEntry("dequant_q5_1_bf16"),
    dualEntry("dequant_q1_0_f16"),
    dualEntry("dequant_q1_0_bf16"),
    dualEntry("dequant_q2_0_g64_f16"),
    dualEntry("dequant_q2_0_g64_bf16"),
    dualEntry("dequant_q2_0_g128_f16"),
    dualEntry("dequant_q2_0_g128_bf16"),
    dualEntry("dequant_iq4_nl_f16"),
    dualEntry("dequant_iq4_nl_bf16"),
    dualEntry("dequant_iq4_xs_f16"),
    dualEntry("dequant_iq4_xs_bf16"),
    dualEntry("dequant_q4_k_f16"),
    dualEntry("dequant_q4_k_bf16"),
    dualEntry("dequant_q5_k_f16"),
    dualEntry("dequant_q5_k_bf16"),
    dualEntry("dequant_q6_k_f16"),
    dualEntry("dequant_q6_k_bf16"),
    dualEntry("group_rmsnorm"),
    dualEntry("rms_mod"),
    dualEntry("rms_mod_h16"),
    dualEntry("ln_mod"),
    dualEntry("l2norm_rows_g"),
    dualEntry("rope_half_span_pos"),
    dualEntry("rope_inter_span_pos"),
    dualEntry("pixel_shuffle"),
    dualEntry("im2col_stride"),
    // Mage-VAE's own kernels. Written in `dual/` rather than per backend, so the
    // CUDA arm and this one launch the same bodies.
    dualEntry("dw_conv3"),
    dualEntry("col_mean"),
    dualEntry("mul_cols_sigmoid"),
    dualEntry("nerf_feat"),
    dualEntry("patch_scatter"),
    dualEntry("win_gather"),
    dualEntry("win_scatter"),
    dualEntry("modulate_pr"),
    dualEntry("gated_add_pr"),
    dualEntry("dequant_q2_k_f16"),
    dualEntry("dequant_q2_k_bf16"),
    dualEntry("dequant_q3_k_f16"),
    dualEntry("dequant_q3_k_bf16"),
    dualEntry("dequant_iq2_xxs_f16"),
    dualEntry("dequant_iq2_xxs_bf16"),
    dualEntry("dequant_iq2_xs_f16"),
    dualEntry("dequant_iq2_xs_bf16"),
    dualEntry("dequant_iq3_xxs_f16"),
    dualEntry("dequant_iq3_xxs_bf16"),
    dualEntry("dequant_iq3_s_f16"),
    dualEntry("dequant_iq3_s_bf16"),
    dualEntry("gemv_dual_q2_k"),
    dualEntry("gemv_dual_q2_k_q8"),
    dualEntry("gemv_dual_q2_k_sdot"),
    dualEntry("gemv_dual_q3_k"),
    dualEntry("gemv_dual_q3_k_q8"),
    dualEntry("gemv_dual_q3_k_sdot"),
    dualEntry("gemv_dual_q4_k"),
    dualEntry("gemv_dual_q4_k_q8"),
    dualEntry("gemv_dual_q4_k_sdot"),
    dualEntry("gemv_dual_q8_0"),
    dualEntry("gemv_dual_q8_0_q8"),
    dualEntry("gemv_dual_q8_0_sdot"),
    dualEntry("gemv_dual_q4_0"),
    dualEntry("gemv_dual_q4_0_q8"),
    dualEntry("gemv_dual_q4_0_sdot"),
    dualEntry("gemv_dual_q4_1"),
    dualEntry("gemv_dual_q4_1_q8"),
    dualEntry("gemv_dual_q4_1_sdot"),
    dualEntry("gemv_dual_q5_0"),
    dualEntry("gemv_dual_q5_0_q8"),
    dualEntry("gemv_dual_q5_0_sdot"),
    dualEntry("gemv_dual_q5_1"),
    dualEntry("gemv_dual_q5_1_q8"),
    dualEntry("gemv_dual_q5_1_sdot"),
    dualEntry("gemv_dual_iq4_nl"),
    dualEntry("gemv_dual_iq4_nl_q8"),
    dualEntry("gemv_dual_iq4_nl_sdot"),
    dualEntry("gemv_dual_iq4_xs"),
    dualEntry("gemv_dual_iq4_xs_q8"),
    dualEntry("gemv_dual_iq4_xs_sdot"),
    dualEntry("gemv_dual_q5_k"),
    dualEntry("gemv_dual_q5_k_q8"),
    dualEntry("gemv_dual_q5_k_sdot"),
    dualEntry("gemv_dual_q6_k"),
    dualEntry("gemv_dual_q6_k_q8"),
    dualEntry("gemv_dual_q6_k_sdot"),
    dualEntry("gemv_dual_q1_0"),
    dualEntry("gemv_dual_q1_0_q8"),
    dualEntry("gemv_dual_q1_0_sdot"),
    dualEntry("gemv_dual_q2_0_g64"),
    dualEntry("gemv_dual_q2_0_g64_q8"),
    dualEntry("gemv_dual_q2_0_g64_sdot"),
    dualEntry("gemv_dual_q2_0_g128"),
    dualEntry("gemv_dual_q2_0_g128_q8"),
    dualEntry("gemv_dual_q2_0_g128_sdot"),
    dualEntry("gemv_dual_iq2_xxs"),
    dualEntry("gemv_dual_iq2_xxs_q8"),
    dualEntry("gemv_dual_iq2_xxs_sdot"),
    dualEntry("gemv_dual_iq2_xs"),
    dualEntry("gemv_dual_iq2_xs_q8"),
    dualEntry("gemv_dual_iq2_xs_sdot"),
    dualEntry("gemv_dual_iq3_xxs"),
    dualEntry("gemv_dual_iq3_xxs_q8"),
    dualEntry("gemv_dual_iq3_xxs_sdot"),
    dualEntry("gemv_dual_iq3_s"),
    dualEntry("gemv_dual_iq3_s_q8"),
    dualEntry("gemv_dual_iq3_s_sdot"),
    dualEntry("compact_acc"),
    dualEntry("attn_rows_f32"),
    dualEntry("attn_rows_f16"),
    dualEntry("attn_rows_q8"),
    dualEntry("attn_merge"),
    dualEntry("gdn_delta_chunk_d64"),
    dualEntry("gdn_delta_chunk_d128"),
    dualEntry("quantize_q8_1"),
    dualEntry("gemv4_dual_q2_k"),
    dualEntry("gemv4_dual_q2_k_sdot"),
    dualEntry("gemv4_dual_q3_k"),
    dualEntry("gemv4_dual_q3_k_sdot"),
    dualEntry("gemv4_dual_q4_k"),
    dualEntry("gemv4_dual_q4_k_sdot"),
    dualEntry("gemv4_dual_q8_0"),
    dualEntry("gemv4_dual_q8_0_sdot"),
    dualEntry("gemv4_dual_q4_0"),
    dualEntry("gemv4_dual_q4_0_sdot"),
    dualEntry("gemv4_dual_q4_1"),
    dualEntry("gemv4_dual_q4_1_sdot"),
    dualEntry("gemv4_dual_q5_0"),
    dualEntry("gemv4_dual_q5_0_sdot"),
    dualEntry("gemv4_dual_q5_1"),
    dualEntry("gemv4_dual_q5_1_sdot"),
    dualEntry("gemv4_dual_iq4_nl"),
    dualEntry("gemv4_dual_iq4_nl_sdot"),
    dualEntry("gemv4_dual_iq4_xs"),
    dualEntry("gemv4_dual_iq4_xs_sdot"),
    dualEntry("gemv4_dual_q5_k"),
    dualEntry("gemv4_dual_q5_k_sdot"),
    dualEntry("gemv4_dual_q6_k"),
    dualEntry("gemv4_dual_q6_k_sdot"),
    dualEntry("gemv4_dual_q1_0"),
    dualEntry("gemv4_dual_q1_0_sdot"),
    dualEntry("gemv4_dual_q2_0_g64"),
    dualEntry("gemv4_dual_q2_0_g64_sdot"),
    dualEntry("gemv4_dual_q2_0_g128"),
    dualEntry("gemv4_dual_q2_0_g128_sdot"),
    dualEntry("gemv4_dual_iq2_xxs"),
    dualEntry("gemv4_dual_iq2_xxs_sdot"),
    dualEntry("gemv4_dual_iq2_xs"),
    dualEntry("gemv4_dual_iq2_xs_sdot"),
    dualEntry("gemv4_dual_iq3_xxs"),
    dualEntry("gemv4_dual_iq3_xxs_sdot"),
    dualEntry("gemv4_dual_iq3_s"),
    dualEntry("gemv4_dual_iq3_s_sdot"),
    dualEntry("gemvx_dual_q2_k"),
    dualEntry("gemvx_dual_q2_k_sdot"),
    dualEntry("gemvx_dual_q3_k"),
    dualEntry("gemvx_dual_q3_k_sdot"),
    dualEntry("gemvx_dual_q4_k"),
    dualEntry("gemvx_dual_q4_k_sdot"),
    dualEntry("gemvx_dual_q8_0"),
    dualEntry("gemvx_dual_q8_0_sdot"),
    dualEntry("gemvx_dual_q4_0"),
    dualEntry("gemvx_dual_q4_0_sdot"),
    dualEntry("gemvx_dual_q4_1"),
    dualEntry("gemvx_dual_q4_1_sdot"),
    dualEntry("gemvx_dual_q5_0"),
    dualEntry("gemvx_dual_q5_0_sdot"),
    dualEntry("gemvx_dual_q5_1"),
    dualEntry("gemvx_dual_q5_1_sdot"),
    dualEntry("gemvx_dual_iq4_nl"),
    dualEntry("gemvx_dual_iq4_nl_sdot"),
    dualEntry("gemvx_dual_iq4_xs"),
    dualEntry("gemvx_dual_iq4_xs_sdot"),
    dualEntry("gemvx_dual_q5_k"),
    dualEntry("gemvx_dual_q5_k_sdot"),
    dualEntry("gemvx_dual_q6_k"),
    dualEntry("gemvx_dual_q6_k_sdot"),
    dualEntry("gemvx_dual_q1_0"),
    dualEntry("gemvx_dual_q1_0_sdot"),
    dualEntry("gemvx_dual_q2_0_g64"),
    dualEntry("gemvx_dual_q2_0_g64_sdot"),
    dualEntry("gemvx_dual_q2_0_g128"),
    dualEntry("gemvx_dual_q2_0_g128_sdot"),
    dualEntry("gemvx_dual_iq2_xxs"),
    dualEntry("gemvx_dual_iq2_xxs_sdot"),
    dualEntry("gemvx_dual_iq2_xs"),
    dualEntry("gemvx_dual_iq2_xs_sdot"),
    dualEntry("gemvx_dual_iq3_xxs"),
    dualEntry("gemvx_dual_iq3_xxs_sdot"),
    dualEntry("gemvx_dual_iq3_s"),
    dualEntry("gemvx_dual_iq3_s_sdot"),
    dualEntry("attn_rows_g2_f32"),
    dualEntry("attn_rows_g2_f16"),
    dualEntry("attn_rows_g2_q8"),
    dualEntry("attn_rows_g4_f32"),
    dualEntry("attn_rows_g4_f16"),
    dualEntry("attn_rows_g4_q8"),
    dualEntry("attn_rows_g8_f32"),
    dualEntry("attn_rows_g8_f16"),
    dualEntry("attn_rows_g8_q8"),
    dualEntry("norm_rope"),
    dualEntry("norm_rope_f16"),
    dualEntry("norm_rope_bf16"),
    dualEntry("norm_rope_f32_f16"),
    dualEntry("norm_rope_f32_bf16"),
    dualEntry("add_f16"),
    dualEntry("add_bf16"),
    dualEntry("geglu_f16"),
    dualEntry("geglu_bf16"),
    dualEntry("bias_compact_f16"),
    dualEntry("bias_compact_bf16"),
    dualEntry("add_bias_rows_f16"),
    dualEntry("add_bias_rows_bf16"),
    dualEntry("gn_apply_f16"),
    dualEntry("gn_apply_bf16"),
    dualEntry("im2col_sd_f16"),
    dualEntry("im2col_sd_bf16"),
    dualEntry("layernorm_f16"),
    dualEntry("layernorm_bf16"),
    dualEntry("gn_stats_f16"),
    dualEntry("gn_stats_bf16"),
    dualEntry("pad_h16_f16"),
    dualEntry("pad_h16_bf16"),
    dualEntry("pad_bf16_f16"),
    dualEntry("pad_bf16_bf16"),
    dualEntry("bias_add_f16"),
    dualEntry("bias_add_bf16"),
    dualEntry("scale_i32_f16"),
    dualEntry("scale_i32_bf16"),
    dualEntry("copy_f16"),
    dualEntry("copy_bf16"),
    dualEntry("copy_f32_f16"),
    dualEntry("copy_f32_bf16"),
    dualEntry("copy_f16_f32"),
    dualEntry("copy_bf16_f32"),
    dualEntry("concat_ch_f16"),
    dualEntry("concat_ch_bf16"),
    dualEntry("compact_acc_f16"),
    dualEntry("compact_acc_bf16"),
    dualEntry("silu_mul_f16"),
    dualEntry("silu_mul_bf16"),
    dualEntry("sigmoid_mul_f16"),
    dualEntry("sigmoid_mul_bf16"),
    dualEntry("gated_add_f16"),
    dualEntry("gated_add_bf16"),
    dualEntry("rope_inter_f16"),
    dualEntry("rope_inter_bf16"),
    dualEntry("act_steer_f16"),
    dualEntry("act_steer_bf16"),
    dualEntry("rmsnorm_f16"),
    dualEntry("rmsnorm_bf16"),
    dualEntry("rms_mod_f16"),
    dualEntry("rms_mod_bf16"),
    dualEntry("rms_mod_h16_f16"),
    dualEntry("rms_mod_h16_bf16"),
    dualEntry("modulate_f16"),
    dualEntry("modulate_bf16"),
    dualEntry("gelu_erf_f16"),
    dualEntry("gelu_erf_bf16"),
    dualEntry("ln_mod_f16"),
    dualEntry("ln_mod_bf16"),
    dualEntry("gelu_f16"),
    dualEntry("gelu_bf16"),
    dualEntry("flag_nonfinite"),
    dualEntry("flag_nonfinite_f16"),
    dualEntry("flag_nonfinite_bf16"),
    dualEntry("add_scaled_f16"),
    dualEntry("add_scaled_bf16"),
    dualEntry("gated_add_scaled"),
    dualEntry("gated_add_scaled_f16"),
    dualEntry("gated_add_scaled_bf16"),
    dualEntry("wo_unpack_f32"),
    dualEntry("transpose_pad_f32"),
    dualEntry("vae_norm_f16"),
    dualEntry("vae_norm_bf16"),
    dualEntry("im2col_h16"),
    dualEntry("im2col_h16_f16"),
    dualEntry("im2col_h16_bf16"),
    dualEntry("im2col_bf16"),
    dualEntry("im2col_bf16_f16"),
    dualEntry("im2col_bf16_bf16"),
    dualEntry("silu_f16"),
    dualEntry("silu_bf16"),
    dualEntry("modulate_pr_f16"),
    dualEntry("modulate_pr_bf16"),
    dualEntry("gated_add_pr_f16"),
    dualEntry("gated_add_pr_bf16"),
    dualEntry("dw_conv3_f16"),
    dualEntry("dw_conv3_bf16"),
    dualEntry("col_mean_f16"),
    dualEntry("col_mean_bf16"),
    dualEntry("mul_cols_sigmoid_f16"),
    dualEntry("mul_cols_sigmoid_bf16"),
    dualEntry("nerf_feat_f16"),
    dualEntry("nerf_feat_bf16"),
    dualEntry("layernorm_f32_f16"),
    dualEntry("layernorm_f32_bf16"),
    dualEntry("kron_mix"),
    dualEntry("kron_mix_f16"),
    dualEntry("kron_mix_bf16"),
    dualEntry("kron_stack"),
    dualEntry("kron_stack_f16"),
    dualEntry("kron_stack_bf16"),
    dualEntry("dora_rows"),
    dualEntry("dora_rows_f16"),
    dualEntry("dora_rows_bf16"),
    dualEntry("dora_cols"),
    dualEntry("dora_cols_f16"),
    dualEntry("dora_cols_bf16"),
    dualEntry("situ"),
    dualEntry("situ_f16"),
    dualEntry("situ_bf16"),
    dualEntry("dup_up_add"),
    dualEntry("dup_up_add_f16"),
    dualEntry("dup_up_add_bf16"),
    dualEntry("w6a8_decode"),
    dualEntry("w6a8_decode_t"),
    dualEntry("attn_bounded"),
    dualEntry("mul_cols"),
    dualEntry("mul_cols_f16"),
    dualEntry("mul_cols_bf16"),
    dualEntry("svdq_decode"),
    dualEntry("svdq_decode_t"),
    dualEntry("svdq_unpack"),
    dualEntry("svdq_unpack_f16"),
    dualEntry("svdq_unpack_bf16"),
    dualEntry("act_rot_direct"),
    dualEntry("adaln_table"),
    dualEntry("adaln_table_f16"),
    dualEntry("adaln_table_bf16"),
    dualEntry("silu_mul_scaled"),
    dualEntry("silu_mul_scaled_f16"),
    dualEntry("silu_mul_scaled_bf16"),
    dualEntry("scale_to"),
    dualEntry("scale_to_f16"),
    dualEntry("scale_to_bf16"),
    dualEntry("relu_f16"),
    dualEntry("relu_bf16"),
    dualEntry("add_relu_f16"),
    dualEntry("add_relu_bf16"),
    dualEntry("rgb8_pack"),
    dualEntry("softmax_partial_f32"),
    dualEntry("attn_p16"),
    dualEntry("conv3_narrow_f32_f32"),
    dualEntry("conv3_narrow_f32_f16"),
    dualEntry("conv3_narrow_f32_bf16"),
    dualEntry("conv3_narrow_f16_f32"),
    dualEntry("conv3_narrow_f16_f16"),
    dualEntry("conv3_narrow_f16_bf16"),
    dualEntry("conv3_narrow_bf16_f32"),
    dualEntry("conv3_narrow_bf16_f16"),
    dualEntry("conv3_narrow_bf16_bf16"),
    dualEntry("embed_gather_f32"),
    dualEntry("embed_gather_f16"),
    dualEntry("embed_gather_bf16"),
    dualEntry("embed_gather_q4_0"),
    dualEntry("embed_gather_q4_1"),
    dualEntry("embed_gather_q5_0"),
    dualEntry("embed_gather_q5_1"),
    dualEntry("embed_gather_q8_0"),
    dualEntry("embed_gather_q2_k"),
    dualEntry("embed_gather_q3_k"),
    dualEntry("embed_gather_q4_k"),
    dualEntry("embed_gather_q5_k"),
    dualEntry("embed_gather_q6_k"),
    dualEntry("embed_gather_iq4_nl"),
    dualEntry("embed_gather_iq4_xs"),
    dualEntry("embed_gather_iq2_xxs"),
    dualEntry("embed_gather_iq2_xs"),
    dualEntry("embed_gather_iq3_xxs"),
    dualEntry("embed_gather_iq3_s"),
    dualEntry("embed_gather_q1_0"),
    dualEntry("embed_gather_q2_0_g64"),
    dualEntry("embed_gather_q2_0_g128"),
    dualEntry("relu2"),
    dualEntry("mamba2_conv_step"),
    dualEntry("mamba2_step"),
    dualEntry("tanh"),
    dualEntry("add_row_scaled"),
};

// A pipeline is found by `Elt` ordinal, so a slot out of order launches another kernel.
comptime {
    @setEvalBranchQuota(200_000);
    for (@typeInfo(Elt).@"enum".field_names, elt_entry_sizes) |name, es| {
        if (!std.mem.eql(u8, name, es.name)) @compileError("Elt." ++ name ++ " sits at the table slot of " ++ es.name);
    }
}

/// The `Elt` of a dual body that takes an element type (`dual_table.typedName`).
pub fn eltAt(comptime base: []const u8, dt: Dt) Elt {
    return switch (dt) {
        inline else => |d| @field(Elt, dual_table.typedName(base, d)),
    };
}

/// The `conv3_narrow` instance from an `in` source to an `out` result.
pub fn eltConv3Narrow(in: Dt, out: Dt) Elt {
    return switch (in) {
        inline else => |i| switch (out) {
            inline else => |o| @field(Elt, dual_table.conv3NarrowName(i, o)),
        },
    };
}

/// The `copy` from `in` to `out` (u0 = n, u2 = dst offset, u3 = src offset). Only one
/// side may be 16-bit when they differ.
pub fn eltCopy(in: Dt, out: Dt) Elt {
    std.debug.assert(in == out or in == .f32 or out == .f32);
    return switch (in) {
        inline else => |i| switch (out) {
            inline else => |o| if (i != o and i != .f32 and o != .f32) unreachable else @field(Elt, dual_table.copyName(i, o)),
        },
    };
}

/// Push block shared by all eltwise entries; meaning per entry (see kernels).
pub const NormRope = dual_table.NormRope;

pub const EltPush = extern struct {
    u0: u32 = 0,
    u1: u32 = 0,
    u2: u32 = 0,
    u3: u32 = 0,
    u4: u32 = 0,
    u5: u32 = 0,
    f0: f32 = 0,
    f1: f32 = 0,
    // Appended after f0/f1 so existing kernels' field offsets are unchanged.
    u6: u32 = 0,
};

const TransposePush = extern struct {
    rows: u32,
    cols: u32,
    stride: u32,
    k_pad: u32 = 0, // bf16_to_f16_coopw only
};

/// DIAGNOSTIC (`TP_VK_PROFILE`): GPU time per pipeline over every batch, printed at
/// `deinit`. Ops are separated by barriers, so a timestamp after each one gives its
/// span; a shim on `CmdBindPipeline` says which pipeline the op ran. One context.
const Prof = struct {
    pool: vk.QueryPool,
    n: u32 = 0,
    pipes: [cap]vk.Pipeline = undefined,
    period_ns: f64,
    totals: std.AutoHashMapUnmanaged(vk.Pipeline, Total) = .empty,

    const cap = 4096;
    const Total = struct { ns: f64 = 0, count: u64 = 0 };
};
var prof: ?*Prof = null;
var prof_last: vk.Pipeline = .null_handle;
var prof_real_bind: vk.PfnCmdBindPipeline = undefined;

fn profBind(cb: vk.CommandBuffer, bp: vk.PipelineBindPoint, p: vk.Pipeline) callconv(.c) void {
    prof_last = p;
    prof_real_bind(cb, bp, p);
}

fn profStart(self: *Context, period: f32) void {
    var pool: vk.QueryPool = .null_handle;
    if (self.d.CreateQueryPool(self.device, &.{ .query_count = Prof.cap }, null, &pool) != .success) return;
    const pf = self.gpa.create(Prof) catch return;
    pf.* = .{ .pool = pool, .period_ns = period };
    prof = pf;
    prof_real_bind = self.d.CmdBindPipeline;
    self.d.CmdBindPipeline = profBind;
}

/// Host buffers that live only within one call (a weight's conversion before upload).
/// Not `Context.gpa`: a caller may hand the context an arena, whose `free` keeps
/// everything until the process ends.
const transient = std.heap.smp_allocator;

pub const Error = error{
    VulkanUnavailable,
    NoSuitableDevice,
    VulkanFailed,
    /// Device allocation failed even after evicting every cached weight
    /// buffer, the working set genuinely doesn't fit.
    DeviceOutOfMemory,
    OutOfMemory,
    /// A GGUF block-quant dtype without a Vulkan GEMV kernel yet.
    UnsupportedDType,
    /// A buffer view whose offset the device cannot bind (`Context.view`).
    UnalignedView,
    /// A kernel the backend cannot do without needs more of the device than it has.
    KernelExceedsDevice,
    /// A dispatch whose pipeline this device never got (`createModule` refused it, or
    /// its feature is absent): the caller falls back as for any kernel it lacks.
    KernelUnavailable,
    /// A head wider than a kernel's fixed per-thread accumulator.
    UnsupportedWidth,
} || spv.Error;

/// Which compiled module holds an `Elt` entry: eltwise.zig, or the dual-target
/// dual.zig that the CUDA backend launches from the same source.
const EltSrc = enum { eltwise, dual };
const EntrySize = struct { name: []const u8, x: u32, y: u32, src: EltSrc = .eltwise, rows: bool = false };

/// Entries whose float math must round as the source states it, so the driver may not
/// fuse a multiply into an add: a quantized GEMV row must round alike in every kernel
/// that computes it (a decode, a speculative verify, a routed expert), and H3's
/// modulation table must be the host's (`minimax_h3.buildModTable`).
fn noContraction(name: []const u8) bool {
    return (std.mem.startsWith(u8, name, "gemv") and std.mem.indexOf(u8, name, "_dual_") != null) or
        std.mem.startsWith(u8, name, "adaln_table");
}

fn dualEntry(comptime name: [:0]const u8) EntrySize {
    const t = dual_table.get(name);
    return .{ .name = name, .x = t.wg, .y = 1, .src = .dual, .rows = t.kind == .rows };
}

/// The module-wide patches `createKernelModule` applies, without the per-entry workgroup
/// sizes: what `EltMaker` cuts each kernel's module from.
fn patchKernelModule(gpa: std.mem.Allocator, code: []const u8, caps: []const u32, ext: ?[]const u8) Error![]align(4) u8 {
    var current = try gpa.alignedAlloc(u8, .of(u32), code.len);
    @memcpy(current, code);
    if (caps.len > 0) {
        const capped = try spv.withCapabilities(gpa, current, caps, ext);
        gpa.free(current);
        current = capped;
    }
    defer gpa.free(current);
    const logical = try spv.withLogicalAddressing(gpa, current);
    defer gpa.free(logical);
    const structs = try spv.dropUnusedRuntimeArrayStructs(gpa, logical);
    defer gpa.free(structs);
    return spv.stripWorkgroupStrides(gpa, structs);
}

/// What a device demands of every shader module, read once at init.
const ModuleRules = struct {
    /// The float controls every module asks for, from what the device reports: f16
    /// rounding to nearest even, and f16 gradual underflow, which an fp8 GEMM's folded
    /// weight scale depends on and some drivers only give when asked.
    float: spv.FloatModes = .{},
    /// `maxComputeSharedMemorySize`.
    max_shared: u64 = std.math.maxInt(u64),
};

/// Under `denormBehaviorIndependence` NONE every width must carry the same denorm mode,
/// so f16 preservation is asked for only together with f32's.
fn floatModes(fc: vk.PhysicalDeviceFloatControlsProperties) spv.FloatModes {
    const none: u32 = 2;
    const d16 = fc.shader_denorm_preserve_float16 == vk.TRUE;
    const d32 = fc.shader_denorm_preserve_float32 == vk.TRUE;
    const tied = fc.denorm_behavior_independence == none;
    return .{
        .rte16 = fc.shader_rounding_mode_rte_float16 == vk.TRUE,
        .denorm16 = d16 and (!tied or d32),
        .denorm32 = tied and d16 and d32,
    };
}

/// Every shader module the backend creates goes through here, so a device's rules
/// apply in one place. Null for a module this device cannot run as written (more
/// workgroup memory than it has, or an array too large for a 32-bit size); the
/// caller treats that as a kernel it lacks.
fn createModule(gpa: std.mem.Allocator, d: *const Dispatch, device: vk.Device, rules: ModuleRules, name: []const u8, code: []align(4) const u8) Error!?vk.ShaderModule {
    const array = try spv.largestArrayBytes(gpa, code);
    if (array >= 1 << 32) {
        std.log.err("vulkan: {s} declares a {d} B array, which wraps a 32-bit size; declare a buffer's array runtime-sized. It is not built", .{ name, array });
        return null;
    }
    const shared = try spv.workgroupBytes(gpa, code);
    if (shared > rules.max_shared) {
        std.log.warn("vulkan: {s} needs {d} B of shared memory and this device has {d}; it is not built", .{ name, shared, rules.max_shared });
        return null;
    }
    const patched = try spv.withFloatModes(gpa, code, rules.float);
    defer gpa.free(patched);
    const final = patched;
    var module: vk.ShaderModule = .null_handle;
    try check(d.CreateShaderModule(device, &.{ .code_size = final.len, .p_code = @ptrCast(final.ptr) }, null, &module));
    const acc = try hazard.bindingAccess(gpa, final);
    hazard.registry.put(.{ .device = @backingInt(device), .handle = @backingInt(module), .kind = .module }, acc);
    if (Context.hazlog) std.log.info("vulkan hazard: {s} used {b:0>4} written {b:0>4}{s}", .{ name, acc.used, acc.written, if (acc.untracked) " UNTRACKED" else "" });
    return module;
}

/// Patch a Zig-emitted kernel into strict-Vulkan shape (LocalSize per entry,
/// logical addressing, no dead Block-less buffer structs, no workgroup ArrayStrides,
/// see spv.zig)
/// and create the module. All listed entry points get the same workgroup size.
fn createKernelModule(gpa: std.mem.Allocator, d: *const Dispatch, device: vk.Device, rules: ModuleRules, code: []const u8, entries: []const EntrySize, caps: []const u32, ext: ?[]const u8, out: *vk.ShaderModule) Error!void {
    var current = try gpa.alignedAlloc(u8, .of(u32), code.len);
    @memcpy(current, code);
    if (caps.len > 0) {
        const capped = try spv.withCapabilities(gpa, current, caps, ext);
        gpa.free(current);
        current = capped;
    }
    for (entries) |entry| {
        const sized = try spv.withLocalSize(gpa, current, entry.name, entry.x, entry.y, 1);
        gpa.free(current);
        current = sized;
    }
    defer gpa.free(current);
    const logical = try spv.withLogicalAddressing(gpa, current);
    defer gpa.free(logical);
    const structs = try spv.dropUnusedRuntimeArrayStructs(gpa, logical);
    defer gpa.free(structs);
    const patched = try spv.stripWorkgroupStrides(gpa, structs);
    defer gpa.free(patched);
    out.* = try createModule(gpa, d, device, rules, entries[0].name, patched) orelse return error.KernelExceedsDevice;
}

/// The Vulkan loader names, per platform. One list, so `loaderPresent` and the
/// real open cannot disagree about what counts as installed.
const vulkan_names: []const []const u8 = switch (builtin.target.os.tag) {
    .windows => &.{"vulkan-1.dll"},
    // MoltenVK ships as the loader itself in the LunarG SDK layout, and as a
    // bare framework when an app bundles it.
    .macos => &.{ "libvulkan.1.dylib", "libvulkan.dylib", "libMoltenVK.dylib" },
    else => &.{
        "libvulkan.so.1",
        "/usr/lib/x86_64-linux-gnu/libvulkan.so.1",
        "/usr/lib64/libvulkan.so.1",
        "/usr/lib/libvulkan.so.1",
    },
};

fn openVulkanLib() ?dynlib.Lib {
    return dynlib.openFirst(vulkan_names);
}

/// Whether a Vulkan loader is installed. Cheap, and not a claim that a device
/// exists behind it: `Context.init` is the real answer.
pub fn loaderPresent() bool {
    var lib = dynlib.openFirst(vulkan_names) orelse return false;
    lib.close();
    return true;
}

/// The device-local heap of the card a `Context` WOULD pick, without creating
/// one: instance, enumerate, read, tear down. Null when there is no loader or
/// no GPU with a compute queue; a CPU exposed as a device (llvmpipe, SwiftShader)
/// is not one.
///
/// Exists because a host reports its card in telemetry long before anything
/// loads a model, and the meter has to draw something. Reading it from a live
/// `Context` would mean opening a device on an idle host; inventing a size
/// means a 4 GB card draws as though it had 24, which is what this fixes.
pub fn probeHeapBytes(gpa: std.mem.Allocator) ?u64 {
    var lib = dynlib.openFirst(vulkan_names) orelse return null;
    defer lib.close();
    const gipa = lib.lookup(vk.PfnGetInstanceProcAddr, "vkGetInstanceProcAddr") orelse return null;
    const create: vk.PfnCreateInstance = @ptrCast(gipa(.null_handle, "vkCreateInstance") orelse return null);
    const app_info: vk.ApplicationInfo = .{
        .p_application_name = "TensorPencil",
        .application_version = 0,
        .p_engine_name = "TensorPencil",
        .engine_version = 0,
        .api_version = vk.API_VERSION_1_2,
    };
    var instance: vk.Instance = .null_handle;
    if (create(&.{ .p_application_info = &app_info }, null, &instance) != .success) return null;

    const destroy: vk.PfnDestroyInstance = @ptrCast(gipa(instance, "vkDestroyInstance") orelse return null);
    defer destroy(instance, null);
    const enumerate: vk.PfnEnumeratePhysicalDevices = @ptrCast(gipa(instance, "vkEnumeratePhysicalDevices") orelse return null);
    const dev_props: vk.PfnGetPhysicalDeviceProperties = @ptrCast(gipa(instance, "vkGetPhysicalDeviceProperties") orelse return null);
    const queue_props: vk.PfnGetPhysicalDeviceQueueFamilyProperties = @ptrCast(gipa(instance, "vkGetPhysicalDeviceQueueFamilyProperties") orelse return null);
    const mem_props_fn: vk.PfnGetPhysicalDeviceMemoryProperties = @ptrCast(gipa(instance, "vkGetPhysicalDeviceMemoryProperties") orelse return null);

    var count: u32 = 0;
    if (enumerate(instance, &count, null) != .success or count == 0) return null;
    const devices = gpa.alloc(vk.PhysicalDevice, count) catch return null;
    defer gpa.free(devices);
    if (enumerate(instance, &count, devices.ptr) != .success) return null;

    // The same rule `init` uses, so the number describes the card that would
    // run the work: a compute queue, discrete preferred.
    var best_score: i32 = -1;
    var best: u64 = 0;
    for (devices[0..count]) |dev| {
        var p: vk.PhysicalDeviceProperties = undefined;
        dev_props(dev, &p);
        var qcount: u32 = 0;
        queue_props(dev, &qcount, null);
        var qprops: [16]vk.QueueFamilyProperties = undefined;
        qcount = @min(qcount, 16);
        queue_props(dev, &qcount, &qprops);
        const has_compute = for (qprops[0..qcount]) |qp| {
            if (qp.queue_flags & vk.QueueFlagBits.compute != 0) break true;
        } else false;
        if (!has_compute or p.device_type == .cpu) continue;
        const score: i32 = if (p.device_type == .discrete_gpu) 2 else 1;
        if (score <= best_score) continue;
        var mp: vk.PhysicalDeviceMemoryProperties = undefined;
        mem_props_fn(dev, &mp);
        var heap: u64 = 0;
        for (mp.memory_heaps[0..mp.memory_heap_count]) |h| {
            if (h.flags & vk.MemoryHeapFlagBits.device_local != 0 and h.size > heap) heap = h.size;
        }
        if (heap == 0) continue;
        best_score = score;
        best = heap;
    }
    return if (best > 0) best else null;
}

/// Coordinator hook for freeing VRAM another device context on the same card holds.
/// Returns the bytes freed; 0 ends the ladder. The CUDA backend's hook is this type.
pub const ForeignReclaim = struct {
    ctx: *anyopaque,
    call: *const fn (ctx: *anyopaque, needed: u64) u64,
};

/// A source of weight bytes that bypasses the checkpoint mapping (a positional file
/// read). `read` returns false for bytes it does not own or could not read, and the
/// caller copies from the mapping instead. The CUDA context's readers are this type.
pub const WeightReader = struct {
    ctx: *anyopaque,
    read: *const fn (ctx: *anyopaque, dst: []u8, src: []const u8) bool,
};

/// Set by the first `VK_ERROR_DEVICE_LOST` any call returns, and never cleared: a lost
/// device stays lost. Process-wide because `check` sees no context; two devices in
/// one process would share it.
var device_lost: std.atomic.Value(bool) = .init(false);

fn check(r: vk.Result) Error!void {
    if (r != .success) {
        if (r == .error_device_lost) device_lost.store(true, .release);
        std.log.err("vulkan call failed: {t}", .{r});
        return error.VulkanFailed;
    }
}

/// Create a compute pipeline for a cooperative-matrix kernel, pinning the
/// subgroup size when the device needs it. The coopmat SPIR-V assumes
/// warp == subgroup == 32 lanes (every coop kernel declares `LocalSize 32,
/// NWARPS, 1`). On a device whose native subgroup size isn't 32, AMD RADV
/// runs wave64, the cooperative-matrix operands span the wrong lanes and the
/// GEMM silently produces all zeros. `coop_sg` is 32 there (and the pipeline
/// gets a RequiredSubgroupSize create-info via VK_EXT_subgroup_size_control,
/// core 1.3); it is null on wave32 devices (e.g. NVIDIA), leaving the created
/// pipeline byte-identical to the un-pinned path.
/// Create one compute pipeline through `cache` and say whether it COMPILED (missed the
/// cache): from the driver's creation feedback where the device has it, else from how
/// long it took, which misreads a slow hit (each one still hashes the whole module).
/// A pipeline does to its bindings what its module does.
fn notePipelines(device: vk.Device, infos: []const vk.ComputePipelineCreateInfo, pipes: []const vk.Pipeline) void {
    for (infos, pipes) |info, pipe| {
        const acc = hazard.registry.get(.{ .device = @backingInt(device), .handle = @backingInt(info.stage.module), .kind = .module });
        hazard.registry.put(.{ .device = @backingInt(device), .handle = @backingInt(pipe), .kind = .pipeline }, acc);
    }
}

fn createPipe(io: std.Io, d: *const Dispatch, device: vk.Device, cache: vk.PipelineCache, feedback: bool, info_in: vk.ComputePipelineCreateInfo, out: *vk.Pipeline) Error!bool {
    var info = info_in;
    var fb: vk.PipelineCreationFeedback = .{};
    var fbi: vk.PipelineCreationFeedbackCreateInfo = .{ .p_next = info.p_next, .p_pipeline_creation_feedback = &fb };
    if (feedback) info.p_next = &fbi;
    const t0 = std.Io.Clock.awake.now(io).nanoseconds;
    try check(d.CreateComputePipelines(device, cache, 1, @ptrCast(&info), null, @ptrCast(out)));
    notePipelines(device, &.{info}, @as(*const [1]vk.Pipeline, out));
    if (fb.flags & vk.pipeline_creation_feedback_valid != 0) return fb.flags & vk.pipeline_creation_feedback_cache_hit == 0;
    return std.Io.Clock.awake.now(io).nanoseconds - t0 > compile_ns;
}

/// One cooperative-matrix (or plain `main`) pipeline, at `coop_sg` lanes when given.
/// Returns whether it compiled.
fn createCoopPipe(
    io: std.Io,
    d: *const Dispatch,
    device: vk.Device,
    cache: vk.PipelineCache,
    feedback: bool,
    module: vk.ShaderModule,
    layout: vk.PipelineLayout,
    coop_sg: ?u32,
    out: *vk.Pipeline,
) Error!bool {
    var sgs: vk.PipelineShaderStageRequiredSubgroupSizeCreateInfo =
        .{ .required_subgroup_size = coop_sg orelse 0 };
    const info: vk.ComputePipelineCreateInfo = .{
        .stage = .{
            // A coop kernel's warps are its subgroups, so a pinned width must also be full.
            .flags = if (coop_sg != null) vk.PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT else 0,
            .module = module,
            .p_name = "main",
            .p_next = if (coop_sg != null) &sgs else null,
        },
        .layout = layout,
    };
    return createPipe(io, d, device, cache, feedback, info, out);
}

/// The pipelines `Context.init` builds outside the eltwise table, created together on
/// every core (`run`). Nothing in init reads one before the batch runs, only the module
/// it comes from, which is what lets them wait. Each has a cache file of its own, keyed
/// on its SPIR-V (`pipe_cache.zig`), so an edit to another kernel leaves it cached.
const PipeBatch = struct {
    const Job = struct { module: vk.ShaderModule, layout: vk.PipelineLayout, sg: ?u32, out: *vk.Pipeline, name: []const u8, key: u64 };
    /// What names and keys the pipeline of a module `module` made.
    const Made = struct { module: vk.ShaderModule, name: []const u8, key: u64 };
    jobs: [32]Job = undefined,
    n: usize = 0,
    made: [32]Made = undefined,
    n_made: usize = 0,

    /// Bump when a batch pipeline's creation changes in a way its SPIR-V does not show.
    const key_format = 1;

    /// `createModule`, remembering the module's name and its code's hash.
    fn module(b: *PipeBatch, gpa: std.mem.Allocator, d: *const Dispatch, device: vk.Device, rules: ModuleRules, name: []const u8, code: []align(4) const u8) Error!?vk.ShaderModule {
        const m = try createModule(gpa, d, device, rules, name, code) orelse return null;
        b.made[b.n_made] = .{ .module = m, .name = name, .key = std.hash.Wyhash.hash(key_format, code) };
        b.n_made += 1;
        return m;
    }

    /// A module the device refused (`createModule`) leaves its pipeline null, which
    /// every route reads as a kernel it lacks. The key leaves the layout out: the
    /// driver's own key covers it, so a changed layout is a miss, never a stale pipeline.
    fn add(b: *PipeBatch, m: vk.ShaderModule, layout: vk.PipelineLayout, sg: ?u32, out: *vk.Pipeline) void {
        if (m == .null_handle) return;
        const made = for (b.made[0..b.n_made]) |e| {
            if (e.module == m) break e;
        } else unreachable;
        const lanes: u32 = sg orelse 0;
        b.jobs[b.n] = .{ .module = m, .layout = layout, .sg = sg, .out = out, .name = made.name, .key = std.hash.Wyhash.hash(made.key, std.mem.asBytes(&lanes)) };
        b.n += 1;
    }

    /// Where the per-pipeline files live, and the device they are for.
    const Store = struct { dir: []const u8, uuid: [16]u8 };

    /// Create every queued pipeline; returns how many compiled (missed the cache).
    /// Without a `store` they go through the shared `cache`.
    fn run(b: *PipeBatch, io: std.Io, gpa: std.mem.Allocator, d: *const Dispatch, device: vk.Device, cache: vk.PipelineCache, feedback: bool, store: ?Store) Error!usize {
        if (b.n == 0) return 0;
        const Run = struct {
            b: *PipeBatch,
            io: std.Io,
            d: *const Dispatch,
            device: vk.Device,
            cache: vk.PipelineCache,
            feedback: bool,
            store: ?Store,
            compiled: std.atomic.Value(usize) = .init(0),
            failed: std.atomic.Value(bool) = .init(false),

            fn work(r: *@This(), first: usize, step: usize) void {
                var k = first;
                while (k < r.b.n) : (k += step) {
                    if (r.one(r.b.jobs[k]) catch {
                        r.failed.store(true, .monotonic);
                        continue;
                    }) _ = r.compiled.fetchAdd(1, .monotonic);
                }
            }

            /// One pipeline through its own cache file, written back when it compiled.
            fn one(r: *@This(), j: Job) Error!bool {
                // Off the caller's allocator: these run on many threads at once.
                const fa = std.heap.page_allocator;
                var path_buf: [1024]u8 = undefined;
                var name_buf: [96]u8 = undefined;
                const path: ?[]const u8 = if (r.store) |s|
                    std.mem.print(&path_buf, "{s}" ++ std.Io.Dir.path.sep_str ++ "{s}", .{ s.dir, pipe_cache_file.pipeFileName(&name_buf, s.uuid, j.key) }) catch null
                else
                    null;
                var own: vk.PipelineCache = .null_handle;
                if (path) |p| {
                    const initial = pipe_cache_file.read(fa, r.io, p);
                    defer if (initial) |bytes| fa.free(bytes);
                    const data: []const u8 = initial orelse &.{};
                    // Data the driver rejects (a corrupt file) is dropped, not fatal.
                    if (r.d.CreatePipelineCache(r.device, &.{ .initial_data_size = data.len, .p_initial_data = data.ptr }, null, &own) != .success)
                        try check(r.d.CreatePipelineCache(r.device, &.{}, null, &own));
                }
                defer if (own != .null_handle) r.d.DestroyPipelineCache(r.device, own, null);
                const t0 = std.Io.Clock.awake.now(r.io).nanoseconds;
                const compiled = try createCoopPipe(r.io, r.d, r.device, if (own != .null_handle) own else r.cache, r.feedback, j.module, j.layout, j.sg, j.out);
                if (!compiled) return false;
                const secs = @as(f64, @floatFromInt(std.Io.Clock.awake.now(r.io).nanoseconds - t0)) / 1e9;
                std.log.info("vulkan: compiled the {s} pipeline in {d:.1} s", .{ j.name, secs });
                const p = path orelse return true;
                var size: usize = 0;
                if (r.d.GetPipelineCacheData(r.device, own, &size, null) != .success or size == 0) return true;
                const bytes = fa.alloc(u8, size) catch return true;
                defer fa.free(bytes);
                if (r.d.GetPipelineCacheData(r.device, own, &size, bytes.ptr) != .success) return true;
                pipe_cache_file.write(r.io, p, bytes[0..size]) catch |err| std.log.warn("vulkan: could not save the pipeline cache to {s}: {t}", .{ p, err });
                return true;
            }
        };
        var r: Run = .{ .b = b, .io = io, .d = d, .device = device, .cache = cache, .feedback = feedback, .store = store };
        const max_threads = 32;
        const threads = @min(b.n, max_threads, std.Thread.getCpuCount() catch 1);
        const t0 = std.Io.Clock.awake.now(io).nanoseconds;
        var pool: [max_threads]?std.Thread = @splat(null);
        for (1..threads) |t| pool[t] = std.Thread.spawn(.{}, Run.work, .{ &r, t, threads }) catch null;
        r.work(0, threads);
        for (pool[1..threads]) |th| if (th) |t| t.join();
        // A thread that never started left its share undone; do it here.
        for (1..threads) |t| if (pool[t] == null) r.work(t, threads);
        if (r.failed.load(.monotonic)) return error.VulkanFailed;
        const compiled = r.compiled.load(.monotonic);
        if (compiled > 0) {
            const secs = @as(f64, @floatFromInt(std.Io.Clock.awake.now(io).nanoseconds - t0)) / 1e9;
            std.log.info("vulkan: compiled {d} GEMM and attention pipelines in {d:.1} s on {d} threads (new kernels or driver; cached from now on)", .{ compiled, secs, threads });
            if (store) |s| pipe_cache_file.prune(gpa, io, s.dir, pipe_cache_file.pipe_prefix, keep_pipe_files);
        }
        return compiled;
    }
};

/// Per-pipeline cache files kept on disk: about seven generations of every batch
/// pipeline changing.
const keep_pipe_files = 128;

const EltSet = std.bit_set.Static(elt_entry_sizes.len);

/// What creating an eltwise pipeline needs, outside a `Context`.
const EltMaker = struct {
    d: *const Dispatch,
    device: vk.Device,
    cache: vk.PipelineCache,
    layout: vk.PipelineLayout,
    cuts_e: *const spv.Cuts,
    cuts_dual: *const spv.Cuts,
    io: std.Io,
    feedback: bool,
    rules: ModuleRules,
    /// The device has `OpSDot`, which only an `_sdot` kernel's cut module declares.
    int_dot: bool,

    /// Whether it compiled (missed the cache). The driver is handed a module holding
    /// only this kernel: given the whole module it processes all of it per pipeline.
    /// Thread-safe, so the scratch comes from `smp_allocator`, not the Context's.
    fn create(m: *const EltMaker, i: usize, out: *vk.Pipeline) Error!bool {
        const gpa = std.heap.smp_allocator;
        const es = elt_entry_sizes[i];
        const one = try (if (es.src == .dual) m.cuts_dual else m.cuts_e).cut(gpa, es.name);
        defer gpa.free(one);
        const sized = try spv.withLocalSize(gpa, one, es.name, es.x, es.y, 1);
        defer gpa.free(sized);
        const sdot = std.mem.endsWith(u8, es.name, "_sdot");
        if (sdot and !m.int_dot) return error.KernelExceedsDevice;
        const capped = if (sdot) try spv.withCapabilities(gpa, sized, &.{ spv.cap_dot_product, spv.cap_dot_product_input_4x8_packed }, "SPV_KHR_integer_dot_product") else sized;
        defer if (sdot) gpa.free(capped);
        const exact = noContraction(es.name);
        const code = if (exact) try spv.withNoContraction(gpa, capped) else capped;
        defer if (exact) gpa.free(code);
        const module = try createModule(gpa, m.d, m.device, m.rules, es.name, code) orelse return error.KernelExceedsDevice;
        defer m.d.DestroyShaderModule(m.device, module, null);
        var name: [64:0]u8 = @splat(0);
        @memcpy(name[0..es.name.len], es.name);
        const info: vk.ComputePipelineCreateInfo = .{
            .stage = .{ .module = module, .p_name = &name },
            .layout = m.layout,
        };
        return createPipe(m.io, m.d, m.device, m.cache, m.feedback, info, out);
    }
};

/// Builds whose pipeline caches stay on disk; older ones are deleted on save.
const keep_pipeline_caches = 4;

/// Names this build's pipeline cache: a build with different kernels gets its own file.
fn moduleHash() u64 {
    // Bump when how a kernel's module is built changes: an old file's entries then
    // stay with the old name and are pruned.
    const module_format = 4;
    var h = std.hash.Wyhash.init(module_format);
    h.update(eltwise_spv);
    h.update(dual_spv);
    return h.final();
}

/// A pipeline taking longer than this to create was compiled, not read from the cache.
const compile_ns: i96 = 30 * std.time.ns_per_ms;

/// Create the eltwise pipelines in `want` across every core; a driver compiles one call's
/// pipelines in turn, but separate threads' calls in parallel. Returns how many compiled
/// (missed the cache). A failure leaves its slot null for `eltPipe` to retry and report.
fn warmElt(io: std.Io, m: *const EltMaker, want: EltSet, out: *[elt_entry_sizes.len]vk.Pipeline) usize {
    var idx: [elt_entry_sizes.len]u16 = undefined;
    var n: usize = 0;
    var it = want.iterator(.{});
    while (it.next()) |i| : (n += 1) idx[n] = @intCast(i);
    if (n == 0) return 0;
    const Job = struct {
        m: *const EltMaker,
        io: std.Io,
        idx: []const u16,
        out: *[elt_entry_sizes.len]vk.Pipeline,
        compiled: std.atomic.Value(usize) = .init(0),

        fn run(job: *@This(), first: usize, step: usize) void {
            var k = first;
            while (k < job.idx.len) : (k += step) {
                const i = job.idx[k];
                if (job.m.create(i, &job.out[i]) catch continue) _ = job.compiled.fetchAdd(1, .monotonic);
            }
        }
    };
    var job: Job = .{ .m = m, .io = io, .idx = idx[0..n], .out = out };
    const max_threads = 32;
    const threads = @min(n, max_threads, std.Thread.getCpuCount() catch 1);
    const t0 = std.Io.Clock.awake.now(io).nanoseconds;
    var pool: [max_threads]?std.Thread = @splat(null);
    // A thread that fails to start leaves its share to `eltPipe`.
    for (1..threads) |t| pool[t] = std.Thread.spawn(.{}, Job.run, .{ &job, t, threads }) catch null;
    job.run(0, threads);
    for (pool[1..threads]) |th| if (th) |t| t.join();
    const compiled = job.compiled.load(.monotonic);
    if (compiled > 0) {
        const secs = @as(f64, @floatFromInt(std.Io.Clock.awake.now(io).nanoseconds - t0)) / 1e9;
        std.log.info("vulkan: compiled {d} of {d} GPU kernels earlier runs used in {d:.1} s on {d} threads (new build or driver; cached from now on)", .{ compiled, n, secs, threads });
    }
    return compiled;
}

/// Mark the eltwise kernels `pipe_cache.used_list` names.
fn readUsedKernels(gpa: std.mem.Allocator, io: std.Io, set: *EltSet) void {
    var buf: [1024]u8 = undefined;
    const p = pipe_cache_file.path(&buf, pipe_cache_file.used_list) orelse return;
    const text = pipe_cache_file.read(gpa, io, p) orelse return;
    defer gpa.free(text);
    var lines = std.mem.tokenizeAny(u8, text, "\r\n");
    while (lines.next()) |name| if (std.meta.stringToEnum(Elt, name)) |e| set.set(@backingInt(e));
}

/// Function table. Field names match the command names minus the `vk` prefix;
/// loading resolves "vk" ++ field name through vkGetInstanceProcAddr.
const Dispatch = struct {
    DestroyInstance: vk.PfnDestroyInstance,
    EnumeratePhysicalDevices: vk.PfnEnumeratePhysicalDevices,
    GetPhysicalDeviceProperties: vk.PfnGetPhysicalDeviceProperties,
    GetPhysicalDeviceQueueFamilyProperties: vk.PfnGetPhysicalDeviceQueueFamilyProperties,
    GetPhysicalDeviceMemoryProperties: vk.PfnGetPhysicalDeviceMemoryProperties,
    GetPhysicalDeviceMemoryProperties2: vk.PfnGetPhysicalDeviceMemoryProperties2,
    EnumerateDeviceExtensionProperties: vk.PfnEnumerateDeviceExtensionProperties,
    CreateDevice: vk.PfnCreateDevice,
    DestroyDevice: vk.PfnDestroyDevice,
    GetDeviceQueue: vk.PfnGetDeviceQueue,
    CreateBuffer: vk.PfnCreateBuffer,
    DestroyBuffer: vk.PfnDestroyBuffer,
    GetBufferMemoryRequirements: vk.PfnGetBufferMemoryRequirements,
    AllocateMemory: vk.PfnAllocateMemory,
    FreeMemory: vk.PfnFreeMemory,
    BindBufferMemory: vk.PfnBindBufferMemory,
    MapMemory: vk.PfnMapMemory,
    UnmapMemory: vk.PfnUnmapMemory,
    CreateShaderModule: vk.PfnCreateShaderModule,
    DestroyShaderModule: vk.PfnDestroyShaderModule,
    CreateDescriptorSetLayout: vk.PfnCreateDescriptorSetLayout,
    DestroyDescriptorSetLayout: vk.PfnDestroyDescriptorSetLayout,
    CreatePipelineLayout: vk.PfnCreatePipelineLayout,
    DestroyPipelineLayout: vk.PfnDestroyPipelineLayout,
    CreateComputePipelines: vk.PfnCreateComputePipelines,
    CreatePipelineCache: vk.PfnCreatePipelineCache,
    DestroyPipelineCache: vk.PfnDestroyPipelineCache,
    GetPipelineCacheData: vk.PfnGetPipelineCacheData,
    DestroyPipeline: vk.PfnDestroyPipeline,
    CreateDescriptorPool: vk.PfnCreateDescriptorPool,
    DestroyDescriptorPool: vk.PfnDestroyDescriptorPool,
    AllocateDescriptorSets: vk.PfnAllocateDescriptorSets,
    UpdateDescriptorSets: vk.PfnUpdateDescriptorSets,
    CreateCommandPool: vk.PfnCreateCommandPool,
    DestroyCommandPool: vk.PfnDestroyCommandPool,
    AllocateCommandBuffers: vk.PfnAllocateCommandBuffers,
    BeginCommandBuffer: vk.PfnBeginCommandBuffer,
    EndCommandBuffer: vk.PfnEndCommandBuffer,
    ResetCommandBuffer: vk.PfnResetCommandBuffer,
    CmdBindPipeline: vk.PfnCmdBindPipeline,
    CreateQueryPool: vk.PfnCreateQueryPool,
    DestroyQueryPool: vk.PfnDestroyQueryPool,
    CmdResetQueryPool: vk.PfnCmdResetQueryPool,
    CmdWriteTimestamp: vk.PfnCmdWriteTimestamp,
    GetQueryPoolResults: vk.PfnGetQueryPoolResults,
    CmdBindDescriptorSets: vk.PfnCmdBindDescriptorSets,
    CmdDispatch: vk.PfnCmdDispatch,
    CmdPipelineBarrier: vk.PfnCmdPipelineBarrier,
    CmdCopyBuffer: vk.PfnCmdCopyBuffer,
    CmdPushConstants: vk.PfnCmdPushConstants,
    QueueSubmit: vk.PfnQueueSubmit,
    QueueWaitIdle: vk.PfnQueueWaitIdle,
    DeviceWaitIdle: vk.PfnDeviceWaitIdle,
    CreateFence: vk.PfnCreateFence,
    DestroyFence: vk.PfnDestroyFence,
    WaitForFences: vk.PfnWaitForFences,
    ResetFences: vk.PfnResetFences,
};

const HostBuffer = struct {
    buf: vk.Buffer = .null_handle,
    mem: vk.DeviceMemory = .null_handle,
    size: u64 = 0,
    mapped: ?[*]u8 = null,
};

pub const DeviceBuffer = struct {
    buf: vk.Buffer,
    mem: vk.DeviceMemory,
    size: u64,
    /// Byte offset into `buf` where this buffer starts: nonzero only for a view
    /// (`Context.view`), which every binding and copy honours. A view owns no memory
    /// (`mem` null), so it must never be destroyed or grown.
    off: u64 = 0,
    /// Component attribution for the VRAM meter (set from the context's current
    /// tag at createBuffer; read at freeDeviceBuffer). `.other` unless tagging is
    /// active (diffusion backend only).
    tag: MemTag = .other,
    /// The element type of an activation this buffer holds, which picks the instance
    /// of a dtype-generic kernel (`eltAt`). Views keep it, and so does a regrow.
    dt: Dt = .f32,
    /// Made by `createWeightBuffer`: counted in `Context.weight_bytes` until freed.
    weight: bool = false,

    /// No buffer, what `tensorDestroy` leaves; destroying it again is a no-op.
    pub const none: DeviceBuffer = .{ .buf = .null_handle, .mem = .null_handle, .size = 0 };

    /// The same memory read as `dt`.
    pub fn as(self: DeviceBuffer, dt: Dt) DeviceBuffer {
        var v = self;
        v.dt = dt;
        return v;
    }
};

/// Cached device weight buffer + LRU stamp. Since the DiT walks its blocks
/// in the same order every step, LRU eviction under memory pressure turns
/// the cache into sequential block streaming (evicted weights re-upload on
/// next use).
const WeightEntry = struct {
    db: DeviceBuffer,
    last_use: u64,
    /// Pinned entries (first-touch, up to pin_budget) are immune to eviction.
    pinned: bool = false,
    /// First-touch order, the weight's identity in the weight-noise key.
    noise_id: u32 = 0,
    /// The host bytes the key names, as uploaded (`Context.hitWeight`).
    stamp: host_stamp.Stamp = .{},
};

/// A `smallBuffer` upload and the host bytes it came from.
const SmallEntry = struct { db: DeviceBuffer, stamp: host_stamp.Stamp = .{} };

const WeightCache = host_keyed.HostKeyed(Context, Context.WeightKey, WeightEntry, .{ .addr = Context.WeightKey.addr, .release = Context.releaseWeight });
const SmallCache = host_keyed.HostKeyed(Context, usize, SmallEntry, .{ .addr = plainAddr, .release = releaseSmall });

fn plainAddr(key: usize) usize {
    return key;
}

fn releaseSmall(ctx: *Context, _: usize, e: *SmallEntry) void {
    ctx.freeDeviceBuffer(e.db);
}
const ConstEntry = struct { key: usize, db: DeviceBuffer };

/// One storage binding of a recorded descriptor set.
const Bind = struct { buf: vk.Buffer = .null_handle, off: u64 = 0 };

pub const Context = struct {
    gpa: std.mem.Allocator,
    lib: dynlib.Lib,
    d: Dispatch,
    instance: vk.Instance,
    device: vk.Device,
    queue: vk.Queue,
    queue_family: u32,
    mem_props: vk.PhysicalDeviceMemoryProperties,
    /// Kept for live memory-budget queries (VK_EXT_memory_budget).
    phys: vk.PhysicalDevice,
    has_memory_budget: bool = false,
    /// Device-local heap index backing our allocations.
    device_heap: u32 = 0,
    /// Bytes we hold in buffers created through createBuffer.
    device_used: u64 = 0,
    /// High-water of `device_used` since `resetUsedPeak`, what one stage really reached.
    device_used_peak: u64 = 0,
    /// Per-component device-byte attribution (MEASURED, for the GUI VRAM meter);
    /// only maintained when `track_tags` is set (diffusion backend). `mem_tag` is
    /// applied to new device buffers; the pipeline sets it around each phase.
    track_tags: bool = false,
    mem_tag: MemTag = .other,
    mem_tag_used: [MemTag.count]u64 = @splat(0),
    /// Monotonic stamp for the weight cache's LRU order.
    use_counter: u64 = 0,
    /// `use_counter` at the last recorded dispatch. A weight used after it belongs to
    /// an op that has not dispatched yet and holds only its buffer handle, so eviction
    /// for room passes it over: freeing it would bind a freed buffer.
    dispatch_use: u64 = 0,
    /// Test hook: when nonzero, caps the budget headroom calculation so
    /// weight streaming can be forced without exhausting real VRAM.
    budget_override: u64 = 0,
    /// The largest single allocation asked of `createBuffer`, which the residency
    /// planner keeps free so a promote cannot starve the next forward's buffers.
    max_alloc_bytes: u64 = 0,
    /// The out-of-memory ladder's last rung, after this context's own cached weights.
    foreign_reclaim: ?ForeignReclaim = null,
    /// Set by `enableLlmMemTags`: the tag a cached weight is attributed to.
    weight_tag: ?MemTag = null,
    /// Where weight uploads read checkpoint bytes from first; see `WeightReader`.
    weight_readers: [4]?WeightReader = @splat(null),
    /// Pipelines compiled rather than loaded from the cache, and the time they took.
    jit_count: u64 = 0,
    jit_ns: u64 = 0,
    /// The last `WeightEntry.noise_id` handed out.
    noise_id_next: u32 = 0,
    /// Weight noise for an LLM's block-quant kernels (`weight_noise.zig`).
    weight_noise: @import("weight_noise.zig").WeightNoise = .{},
    /// `--vram-budget min`: keep no weight resident past the in-flight set.
    /// Independent of `budget_override`, which is a byte ceiling.
    min_weights: bool = false,
    /// First-touch weight pinning (`weight_pin`): newly cached weights are pinned
    /// until their total reaches this cap; later weights stream. 0 = off, which the
    /// diffusion pipeline holds through the encode so the single-use text encoder
    /// does not take the denoiser's pins. `maxInt` (an LLM) is never demoted.
    pin_budget: u64 = 0,
    /// Bytes currently claimed against pin_budget (device sizes, padded).
    pinned_bytes: u64 = 0,
    /// Live free VRAM a new pin must leave (`weight_pin.claim`); 0 = unchecked.
    pin_floor: u64 = 0,
    /// Largest weight buffer the cache has held, the unit of `pinMeasured`'s window.
    max_weight_bytes: u64 = 0,
    /// Pins demoted to make room, each costing a DeviceWaitIdle; a count for logs and tests.
    demotions: u64 = 0,
    /// Device bytes of weight buffers, cached or still being filled (`createWeightBuffer`).
    weight_bytes: u64 = 0,
    /// High-water of `nonWeightBytes` since `resetWorkingSetPeak` (`weight_pin.noteWorkingSet`).
    ws_peak: u64 = 0,
    device_name: [64]u8,
    device_name_len: usize,
    /// Native subgroup (wave) size the device reported (0 = not queried).
    subgroup_size: u32 = 0,
    /// Subgroup size pinned on the coop pipelines (0 = none needed/applied).
    coop_pinned_subgroup: u32 = 0,
    /// Coop was advertised but disabled because the kernels' subgroup width
    /// couldn't be pinned on this device (fell back to register/f32).
    coop_disabled_by_subgroup: bool = false,
    /// f16*f16->f32 subgroup cooperative-matrix shape (0 = unsupported).
    coop_m: u32 = 0,
    coop_n: u32 = 0,
    coop_k: u32 = 0,
    /// Workgroup output tile of the f16 coop GEMM, in elements. Derived from the
    /// per-warp tile chosen at init, and the padding and dispatch grid in
    /// `coopF16WDispatch` must use these rather than assuming 128: a device that wants
    /// a smaller warp tile also wants a smaller wg tile, and a grid computed from the
    /// wrong one silently covers a fraction of the output.
    coop_wg_m: u32 = 128,
    coop_wg_n: u32 = 128,
    /// Workgroup output tile of the shared int8 coop GEMM. The dispatch grid AND the
    /// divisibility guard that decides whether a shape may take this path both derive
    /// from these; a shape that does not divide them falls back instead of being
    /// half-computed. A smaller tile makes MORE shapes eligible, not fewer.
    coop_i8_wg_m: u32 = 128,
    coop_i8_wg_n: u32 = 128,
    /// The two queried limits `coopTileFits` needs, kept because the tile can change
    /// after init (the tuner measures candidates on the live device) and every one
    /// still has to be checked against what the device actually allows.
    max_shared_bytes: u32 = 0,
    module_rules: ModuleRules = .{},
    /// Dispatches per batched submission, adapted to this device (`adaptBatchCap`).
    batch_cap: u32 = 64,
    /// A GEMM pipeline this device built answered `verifyGemms` wrong and was dropped.
    gemm_check_failed: bool = false,
    /// The fp8 coop GEMM's wg tile N width, which a weight's rows must be a multiple of.
    coop_wgn: u32 = coopmat.coopWgn(coopmat.coop_warps8),
    /// `minStorageBufferOffsetAlignment`: what a view's offset must be a multiple of.
    storage_align: u64 = 256,
    max_wg_invocations: u32 = 0,
    /// Kept so anything the context does later that needs file or clock access has one
    /// (std puts both behind Io). The measured-tile cache read at init uses it.
    io: std.Io,
    /// This device+driver's key in the measured-tile cache, so a tuner can write the
    /// entry back without re-querying properties.
    cache_key: [64]u8 = @splat(0),
    cache_key_len: usize = 0,
    /// What the init-time screen picked, null when it did not run.
    screen_f16: ?[2]u32 = null,
    screen_i8: ?[2]u32 = null,
    /// sint8*sint8->sint32 subgroup cooperative-matrix shape (0 = unsupported).
    /// Probed for the int8 (convrot) tensor-core GEMM path.
    coop_i8_m: u32 = 0,
    coop_i8_n: u32 = 0,
    coop_i8_k: u32 = 0,

    cmd_pool: vk.CommandPool,
    cmd: vk.CommandBuffer,
    /// Second command buffer for immediate work (weight upload/transpose,
    /// transfers) issued while a batch is being recorded on `cmd`.
    cmd_now: vk.CommandBuffer,
    fence: vk.Fence,

    /// Batch recording: while active, op* dispatches are recorded into `cmd`
    /// one descriptor set per op from the preallocated ring, a compute barrier
    /// before each dispatch that touches what an earlier one wrote (`hazards`),
    /// and submitted once at endBatch, so the queue stays fed and per-op fence
    /// waits disappear.
    batch_pool: vk.DescriptorPool,
    batch_sets: []vk.DescriptorSet,
    batching: bool = false,
    batch_n: usize = 0,
    /// Countdown for `independent`: while > 1, opEnd skips the inter-dispatch
    /// barrier so the group's dispatches may overlap on the device. Only read
    /// with `full_barriers` on.
    indep_remaining: usize = 0,
    hazards: hazard.Tracker = .{},
    bound_pipe: vk.Pipeline = .null_handle,
    bound_set: vk.DescriptorSet = .null_handle,
    /// What each ring set was last written with, by its slot in `batch_sets`.
    batch_binds: [][4]Bind,
    set_slot: std.AutoHashMapUnmanaged(vk.DescriptorSet, u32),
    ab_binds: [5]Bind = @splat(.{}),
    /// DIAGNOSTIC (`TP_VK_NOBAR`): record no compute barrier at all. WRONG
    /// ANSWERS, valid timing: the ceiling on what barriers cost.
    no_barriers: bool = false,

    dsl: vk.DescriptorSetLayout,
    pipeline_layout: vk.PipelineLayout,
    shader_f8: vk.ShaderModule,
    shader_f32: vk.ShaderModule,
    pipe_f8: vk.Pipeline,
    pipe_f32: vk.Pipeline,
    dsl_tr: vk.DescriptorSetLayout,
    pipeline_layout_tr: vk.PipelineLayout,
    shader_tr: vk.ShaderModule,
    pipe_tr_f8: vk.Pipeline,
    pipe_tr_f32: vk.Pipeline,
    pipe_tr_bf16: vk.Pipeline, // bf16 weight -> bf16 k-major dense-GEMV layout (2 cols/u32)
    pipe_tr_bf16w: vk.Pipeline, // bf16 weight -> f16 k-major coop layout (GPU convert, fallback)
    pipe_tr_bf16raw: vk.Pipeline, // bf16 weight -> bf16 k-major coop layout (native, no convert)
    pipe_repack_q8_0: vk.Pipeline, // raw q8_0 -> int8-interleaved dp4a layout
    pipe_repack_iq4_nl: vk.Pipeline, // raw iq4_nl -> int8-interleaved dp4a layout (LUT pre-applied)
    pipeline_layout_e: vk.PipelineLayout,
    /// The eltwise modules, patched, and parsed once for `EltMaker` to cut one kernel's
    /// module from. Each `Cuts` borrows its module.
    spv_e: []align(4) u8,
    spv_dual: []align(4) u8,
    cuts_e: spv.Cuts,
    cuts_dual: spv.Cuts,
    /// Created on first use (`eltPipe`); null until then.
    pipes_e: [elt_entry_sizes.len]vk.Pipeline,
    /// Every pipeline compiles through it; `pipe_cache_path` is where it persists, null
    /// when it does not.
    pipe_cache: vk.PipelineCache,
    pipe_cache_path: ?[]u8,
    /// A kernel compiled this run, so the file is stale.
    pipe_cache_dirty: bool,
    /// VK_EXT_pipeline_creation_feedback: `createPipe` can tell a cache hit from a compile.
    has_feedback: bool,
    /// Eltwise kernels this run bound, plus those earlier runs listed.
    elt_used: EltSet,
    elt_used_loaded: EltSet,
    /// The device advertises `VK_KHR_shader_integer_dot_product`, so the `_sdot` decode
    /// GEMVs (`OpSDot`) build here.
    has_int_dot: bool = false,
    // Standalone block-diagonal batched-attention kernel (its own module +
    // 5-buffer set: a=q,b=k,c=v,d=out,e=bounds). Separate from the eltwise
    // module, which is at the SPIR-V backend's per-module entry-point limit.
    shader_ab: vk.ShaderModule,
    dsl_ab: vk.DescriptorSetLayout,
    pipeline_layout_ab: vk.PipelineLayout,
    pipe_ab: vk.Pipeline,
    pool_ab: vk.DescriptorPool,
    desc_set_ab: vk.DescriptorSet,
    shader_coop: vk.ShaderModule = .null_handle,
    pipe_coop: vk.Pipeline = .null_handle,
    /// fp8 runs as f16 weights through the f16-weight coop GEMM (`opMatmulFp8Wide`):
    /// set where the coop multiply flushes f16 subnormals (`verifyGemms`), which the
    /// scale `pipe_coop` folds into its activation puts much of a real checkpoint in.
    fp8_wide: bool = false,
    /// fp8 coop GEMM with an f16 C store (exact under f16 accumulators;
    /// present iff pipe_coop is and coop_acc_h16 is on).
    shader_coop_c16: vk.ShaderModule = .null_handle,
    pipe_coop_c16: vk.Pipeline = .null_handle,
    /// f16-weight coop GEMM (VAE convs; present iff pipe_coop is).
    shader_coop_f16w: vk.ShaderModule = .null_handle,
    pipe_coop_f16w: vk.Pipeline = .null_handle,
    shader_coop_bf16w: vk.ShaderModule = .null_handle,
    pipe_coop_bf16w: vk.Pipeline = .null_handle, // native bf16 A/B coop GEMM (null = use f16 fallback)
    /// Quantized-B coop GEMMs (q4_k/q5_k/q6_k read row-major and dequantized inline),
    /// present when the f16 warp tile has one B column per thread (`wn == 64` on a
    /// 32-lane subgroup). Each null falls back to dequant+transpose+coop.
    shader_coop_q: [3]vk.ShaderModule = .{ .null_handle, .null_handle, .null_handle },
    pipe_coop_q: [3]vk.Pipeline = .{ .null_handle, .null_handle, .null_handle },
    /// `coopmat.ConvGemm` per bf16 operands, f32 output and column tile
    /// (`convCoopSlot`), built at first use at the live warp tile; a re-tile drops them.
    conv_coop_pipes: [32]vk.Pipeline = @splat(.null_handle),
    conv_coop_shaders: [32]vk.ShaderModule = @splat(.null_handle),
    /// int8 tensor-core GEMM s8*s8->s32 (present iff coop_i8_m != 0).
    shader_coop_i8: vk.ShaderModule = .null_handle,
    pipe_coop_i8: vk.Pipeline = .null_handle,
    /// Shared-memory-staged int8 GEMM (coopmat.buildGemmSharedI8): faster for
    /// large 128-multiple shapes; the register-tiled pipe stays the fallback.
    shader_coop_i8_sh: vk.ShaderModule = .null_handle,
    pipe_coop_i8_sh: vk.Pipeline = .null_handle,
    /// Stage A: shared int8 GEMM with the act*weight rescale fused into the
    /// C-store (outputs f32 directly, kills the s32 acc buffer + scale_i32 pass).
    /// Binding 3 = scale buffer [act(m_pad) | weight(rows)] f32.
    shader_coop_i8_fs: vk.ShaderModule = .null_handle,
    pipe_coop_i8_fs: vk.Pipeline = .null_handle,
    /// f16-C variant of the fused GEMM (stores f16 directly) so int8 attention
    /// GEMM outputs feed the fused f16 eltwise chain (att16/mlp16), no convert.
    shader_coop_i8_fs16: vk.ShaderModule = .null_handle,
    pipe_coop_i8_fs16: vk.Pipeline = .null_handle,
    /// The fused int8 prep (`coopmat.buildFusedPrepI8`), one build per reduction width,
    /// made on first use (`i8PrepPipe`). A width it cannot build takes the 3-pass chain.
    i8_prep: std.AutoHashMapUnmanaged(u32, struct { shader: vk.ShaderModule, pipe: vk.Pipeline }) = .empty,
    /// Whether this device runs the fused prep at all.
    i8_prep_ok: bool = false,
    /// `coopmat.buildIntWoPack`, indexed by `woPackIndex`.
    shader_wo_pack: [4]vk.ShaderModule = @splat(.null_handle),
    /// Rows per `pipe_wo_pack` workgroup, from `coopmat.woPackRows`.
    wo_pack_rows: u32 = 32,
    pipe_wo_pack: [4]vk.Pipeline = @splat(.null_handle),
    /// `coopmat.buildAddRms` on the eltwise layout: residual add + hidden RMSNorm.
    shader_add_rms: vk.ShaderModule = .null_handle,
    pipe_add_rms: vk.Pipeline = .null_handle,
    /// Tensor-core attention GEMMs (present iff pipe_coop is).
    shader_scores: vk.ShaderModule = .null_handle,
    pipe_scores: vk.Pipeline = .null_handle,
    shader_scores_vae: vk.ShaderModule = .null_handle,
    pipe_scores_vae: vk.Pipeline = .null_handle,
    shader_attn_out: vk.ShaderModule = .null_handle,
    pipe_attn_out: vk.Pipeline = .null_handle,
    shader_flash_md: vk.ShaderModule = .null_handle,
    pipe_flash_md: vk.Pipeline = .null_handle,
    shader_flash_out: vk.ShaderModule = .null_handle,
    pipe_flash_out: vk.Pipeline = .null_handle,
    desc_pool: vk.DescriptorPool,
    desc_set: vk.DescriptorSet,
    desc_set_tr: vk.DescriptorSet,

    /// Host-visible staging: activations in/out, bias, weight upload.
    x_buf: HostBuffer = .{},
    y_buf: HostBuffer = .{},
    bias_buf: HostBuffer = .{},
    staging: HostBuffer = .{},
    /// `tensorDownloadAt`'s landing area, host-cached (`ensureReadBuffer`).
    readback: HostBuffer = .{},
    /// `uploadRecorded`'s ring, written from `batch_up_off` and free again once a
    /// submission has waited; `downloadMany`'s landing area.
    batch_up: HostBuffer = .{},
    batch_up_off: u64 = 0,
    batch_down: HostBuffer = .{},
    /// Device-local activation buffers (the shader never reads across PCIe).
    x_dev: DeviceBuffer = .{ .buf = .null_handle, .mem = .null_handle, .size = 0 },
    y_dev: DeviceBuffer = .{ .buf = .null_handle, .mem = .null_handle, .size = 0 },
    /// f16 activation scratch for the cooperative-matrix path.
    x_h16: DeviceBuffer = .{ .buf = .null_handle, .mem = .null_handle, .size = 0 },
    /// f32 staging around the f32 GEMM where it stands in for the 16-bit one: an
    /// activation widened to it, an output narrowed from it (`conv_gpu`).
    stage_in32: DeviceBuffer = .{ .buf = .null_handle, .mem = .null_handle, .size = 0 },
    stage_out32: DeviceBuffer = .{ .buf = .null_handle, .mem = .null_handle, .size = 0 },
    /// Column-padded f32 output scratch for the f16-weight coop path.
    y_pad: DeviceBuffer = .{ .buf = .null_handle, .mem = .null_handle, .size = 0 },
    /// Device-local scratch for raw (untransposed) weight uploads.
    raw_dev: DeviceBuffer = .{ .buf = .null_handle, .mem = .null_handle, .size = 0 },
    /// `allFinite`'s flag word.
    finite_flag: DeviceBuffer = .{ .buf = .null_handle, .mem = .null_handle, .size = 0 },
    /// Block-quant prefill GEMM scratch: one weight dequanted to f32 row-major,
    /// then repacked to f16 k-major (both reused, barrier-ordered per weight).
    deq_rows: DeviceBuffer = .{ .buf = .null_handle, .mem = .null_handle, .size = 0 },
    /// The decode activation as q8_1 blocks (`opGemvQuantizeX`): d[nblk] f32, the
    /// int8 values, s[nblk] f32.
    q8_act: DeviceBuffer = .{ .buf = .null_handle, .mem = .null_handle, .size = 0 },
    deq_f16k: DeviceBuffer = .{ .buf = .null_handle, .mem = .null_handle, .size = 0 },
    /// Cached k-major f16 dequantizations (q6_k fallback weights), keyed by the
    /// host weight pointer. Bounded by available VRAM; a miss falls back to the
    /// per-forward dequant+transpose scratch above.
    deq_cache: std.AutoHashMapUnmanaged(usize, DeviceBuffer) = .{},
    deq_cache_bytes: u64 = 0,
    /// dp4a decode scratch: the activation quantized to int8 (packed, 4/u32)
    /// and its per-32-block f32 scales.
    /// int8-path scratch: rotated f32 activations, per-row act scale, packed
    /// int8 activations, s32 GEMM accumulator, and the resident Hadamard.
    i8_xr: DeviceBuffer = .{ .buf = .null_handle, .mem = .null_handle, .size = 0 },
    i8_scale: DeviceBuffer = .{ .buf = .null_handle, .mem = .null_handle, .size = 0 },
    i8_x: DeviceBuffer = .{ .buf = .null_handle, .mem = .null_handle, .size = 0 },
    i8_acc: DeviceBuffer = .{ .buf = .null_handle, .mem = .null_handle, .size = 0 },
    // Extra s32 accumulators so a group of int8 GEMMs sharing one prepped
    // activation (qkv/gate, mlp gate/up) can run overlapped instead of
    // serializing on a single acc buffer.
    i8_acc1: DeviceBuffer = .{ .buf = .null_handle, .mem = .null_handle, .size = 0 },
    i8_acc2: DeviceBuffer = .{ .buf = .null_handle, .mem = .null_handle, .size = 0 },
    i8_acc3: DeviceBuffer = .{ .buf = .null_handle, .mem = .null_handle, .size = 0 },
    i8_hadamard: DeviceBuffer = .{ .buf = .null_handle, .mem = .null_handle, .size = 0 },
    i8_partials: DeviceBuffer = .{ .buf = .null_handle, .mem = .null_handle, .size = 0 },
    /// The W·A32 weight-only GEMM's scratch (`opMatmulIntWoF32`): the f32 weight in the
    /// f32 GEMM's layout, its row-major form, and the rotation's (unread) partials.
    wo32_t: DeviceBuffer = .{ .buf = .null_handle, .mem = .null_handle, .size = 0 },
    wo32_r: DeviceBuffer = .{ .buf = .null_handle, .mem = .null_handle, .size = 0 },
    wo32_p: DeviceBuffer = .{ .buf = .null_handle, .mem = .null_handle, .size = 0 },
    /// Stage A: assembled [act(m_pad) | weight(rows)] scale buffer for the
    /// fused-rescale GEMM (rebuilt per GEMM by scale_concat; batch-safe).
    i8_scalecat: DeviceBuffer = .{ .buf = .null_handle, .mem = .null_handle, .size = 0 },
    /// Transient k-major int8 form of a packed W4A8 weight (`w4a8Decode`): one buffer
    /// at the model's widest weight, reused by every GEMM. Transient on purpose, a
    /// resident int8 copy of krea2 is 12.2 GB against 6.1 GB packed.
    w4a8_t: DeviceBuffer = .{ .buf = .null_handle, .mem = .null_handle, .size = 0 },
    /// Transient k-major int8 form of a nibble-packed int4-convrot weight (`i4Decode`).
    /// Separate from `w4a8_t` only so a model mixing the two formats cannot have one
    /// decode's output overwritten by the other's; both are a few MB.
    i4_t: DeviceBuffer = .{ .buf = .null_handle, .mem = .null_handle, .size = 0 },
    /// Transient bf16 form of a packed NVFP4 weight (`nvfp4Decode`), in the coop GEMM's
    /// padded k-major layout. Transient because NVFP4's whole point here is that the
    /// 4-bit weight is what stays resident.
    nvfp4_w16: DeviceBuffer = .{ .buf = .null_handle, .mem = .null_handle, .size = 0 },
    /// Zeros, the bias `coopFusedRun` hands its padded columns (`padZeros`).
    pad_zeros: DeviceBuffer = .{ .buf = .null_handle, .mem = .null_handle, .size = 0 },
    /// Shape of the activation last prepped by opI8Prep (consumed by opI8Gemm).
    i8_m: usize = 0,
    i8_cols: usize = 0,
    i8_mpad: usize = 0,
    /// Tiny valid buffer bound to unused descriptor slots.
    dummy: DeviceBuffer = .{ .buf = .null_handle, .mem = .null_handle, .size = 0 },
    /// Per-step penalty-entry wire for opPenalize (id + subtract f32 pairs).
    pen_wire: DeviceBuffer = .{ .buf = .null_handle, .mem = .null_handle, .size = 0 },
    /// Small cached device uploads (biases, norm weights), keyed by host ptr.
    small_bufs: SmallCache = .{},
    /// `constBuffer`'s uploads, in upload order, so a mark is a count.
    consts: std.ArrayList(ConstEntry) = .empty,
    /// The bias `verifyGemms` hands its GEMMs: a field, not a static, since the weight
    /// caches refuse static data, and the checks' `evictWeights` drops its copy.
    check_bias: [gemm_check.rows]f32 = @splat(0),
    /// Device-local transposed weight buffers, keyed by host weight pointer,
    /// LRU-evicted when the device memory budget runs out.
    weights: WeightCache = .{},
    /// Bytes the weight and `smallBuffer` caches have uploaded so far, re-uploads included.
    weight_upload_bytes: u64 = 0,
    /// Contiguous weight groups (a MoE layer's experts, one GGUF tensor), sorted by
    /// address: a weight inside one binds as a view of the group's single buffer,
    /// which keeps a model with thousands of experts under the driver's allocation
    /// limit (often 4096).
    weight_groups: std.ArrayList(WeightGroup) = .empty,

    pub fn init(gpa: std.mem.Allocator, io: std.Io) Error!*Context {
        if (getenv("TP_VK_FULLBAR") != null) full_barriers = true;
        if (getenv("TP_VK_FP8_WIDE") != null) force_fp8_wide = true;
        if (getenv("TP_VK_FP8_F32") != null) force_fp8_f32 = true;
        if (getenv("TP_VK_NO_SDOT") != null) sdot_off = true;
        if (getenv("TP_VK_HAZLOG") != null) hazlog = true;
        // A test build without `-Dintegration` has no device, however a test reaches init.
        // `VulkanUnavailable` and `NoSuitableDevice` say the machine lacks one; any
        // other error is a fault on a device that exists (`test_device` tells them apart).
        if (builtin.is_test and !build_options.integration) return error.VulkanUnavailable;
        var lib = openVulkanLib() orelse return error.VulkanUnavailable;
        errdefer lib.close();
        const gipa = lib.lookup(vk.PfnGetInstanceProcAddr, "vkGetInstanceProcAddr") orelse
            return error.VulkanUnavailable;

        // Instance.
        var instance: vk.Instance = .null_handle;
        {
            const create: vk.PfnCreateInstance = @ptrCast(gipa(.null_handle, "vkCreateInstance") orelse
                return error.VulkanUnavailable);
            const app_info: vk.ApplicationInfo = .{
                .p_application_name = "TensorPencil",
                .application_version = 0,
                .p_engine_name = "TensorPencil",
                .engine_version = 0,
                .api_version = vk.API_VERSION_1_2,
            };
            switch (create(&.{ .p_application_info = &app_info }, null, &instance)) {
                .success => {},
                // A loader with no driver behind it.
                .error_incompatible_driver => return error.VulkanUnavailable,
                else => |r| try check(r),
            }
        }

        var d: Dispatch = undefined;
        inline for (@typeInfo(Dispatch).@"struct".field_names) |name| {
            const pfn = gipa(instance, "vk" ++ name) orelse return error.VulkanUnavailable;
            @field(d, name) = @ptrCast(pfn);
        }
        errdefer d.DestroyInstance(instance, null);

        // Pick a physical device: prefer discrete, require a compute queue.
        var phys: vk.PhysicalDevice = .null_handle;
        var queue_family: u32 = 0;
        var props: vk.PhysicalDeviceProperties = undefined;
        {
            var count: u32 = 0;
            try check(d.EnumeratePhysicalDevices(instance, &count, null));
            if (count == 0) return error.NoSuitableDevice;
            const devices = try gpa.alloc(vk.PhysicalDevice, count);
            defer gpa.free(devices);
            try check(d.EnumeratePhysicalDevices(instance, &count, devices.ptr));

            var best_score: i32 = -1;
            for (devices[0..count]) |dev| {
                var p: vk.PhysicalDeviceProperties = undefined;
                d.GetPhysicalDeviceProperties(dev, &p);
                var qcount: u32 = 0;
                d.GetPhysicalDeviceQueueFamilyProperties(dev, &qcount, null);
                var qprops: [16]vk.QueueFamilyProperties = undefined;
                qcount = @min(qcount, 16);
                d.GetPhysicalDeviceQueueFamilyProperties(dev, &qcount, &qprops);
                const family: ?u32 = for (qprops[0..qcount], 0..) |qp, i| {
                    if (qp.queue_flags & vk.QueueFlagBits.compute != 0) break @intCast(i);
                } else null;
                if (family == null) continue;
                const score: i32 = if (p.device_type == .discrete_gpu) 2 else 1;
                if (score > best_score) {
                    best_score = score;
                    phys = dev;
                    queue_family = family.?;
                    props = p;
                }
            }
            if (phys == .null_handle) return error.NoSuitableDevice;
        }

        // What every shader module must be shaped to on this device (`createModule`).
        const rules: ModuleRules = blk: {
            var fc: vk.PhysicalDeviceFloatControlsProperties = .{};
            if (gipa(instance, "vkGetPhysicalDeviceProperties2")) |p| {
                const getp: vk.PfnGetPhysicalDeviceProperties2 = @ptrCast(p);
                var props2: vk.PhysicalDeviceProperties2 = .{ .p_next = &fc };
                getp(phys, &props2);
            }
            break :blk .{
                .float = floatModes(fc),
                .max_shared = props.limits.max_compute_shared_memory_size,
            };
        };

        // Cooperative matrix support: pick an f16xf16->f32 subgroup config for
        // the current fp8/f16 GEMM path, and separately record an
        // sint8xsint8->sint32 subgroup config for the int8 (convrot) path.
        var coop_m: u32 = 0;
        var coop_n: u32 = 0;
        var coop_k: u32 = 0;
        var coop_i8_m: u32 = 0;
        var coop_i8_n: u32 = 0;
        var coop_i8_k: u32 = 0;
        // Native bf16 A/B -> f32 config (SPV_KHR_bfloat16), at the same tile as
        // f16: lets the dense bf16 DiT compute in bf16 with no f16 round trip.
        var coop_bf16 = false;
        // Whether the device offers an f16 ACCUMULATOR at the chosen tile, which is
        // what the acc_h16 / c_h16 variants need and is not implied by f32 accumulate.
        var coop_acc_f16 = false;
        if (gipa(instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR")) |pfn| {
            const get_props: vk.PfnGetPhysicalDeviceCooperativeMatrixPropertiesKHR = @ptrCast(pfn);
            var count: u32 = 0;
            if (get_props(phys, &count, null) == .success and count > 0) {
                const props_buf = gpa.alloc(vk.CooperativeMatrixPropertiesKHR, count) catch null;
                if (props_buf) |pb| {
                    defer gpa.free(pb);
                    for (pb) |*cp| cp.* = .{};
                    if (get_props(phys, &count, pb.ptr) == .success) {
                        for (pb[0..count]) |cp| {
                            if (dump_coop_configs) {
                                std.log.info("coopmat cfg: {d}x{d}x{d} A={s} B={s} C={s} R={s} scope={d} sat={d}", .{
                                    cp.m_size,                     cp.n_size,                cp.k_size,
                                    componentName(cp.a_type),      componentName(cp.b_type), componentName(cp.c_type),
                                    componentName(cp.result_type), @backingInt(cp.scope),   @intFromBool(cp.saturating_accumulation == vk.TRUE),
                                });
                            }
                            // The f16 GEMM expresses any 8-or-16 M/N at K=16, so take the
                            // widest such config the device offers rather than the first:
                            // a bigger fragment is fewer MulAdds for the same warp tile.
                            const usable_mn = (cp.m_size == 16 or cp.m_size == 8) and
                                (cp.n_size == 16 or cp.n_size == 8) and cp.k_size == 16;
                            if (usable_mn and cp.scope == .subgroup and cp.a_type == .float16 and cp.b_type == .float16 and
                                cp.c_type == .float32 and cp.result_type == .float32 and
                                cp.m_size * cp.n_size > coop_m * coop_n)
                            {
                                coop_m = cp.m_size;
                                coop_n = cp.n_size;
                                coop_k = cp.k_size;
                            }
                            // The int8 GEMM takes 8 or 16 for M and N and 16 or 32 for K;
                            // the deepest K wins, then the widest fragment.
                            const i8_usable = (cp.m_size == 16 or cp.m_size == 8) and
                                (cp.n_size == 16 or cp.n_size == 8) and (cp.k_size == 16 or cp.k_size == 32);
                            const i8_better = cp.k_size > coop_i8_k or
                                (cp.k_size == coop_i8_k and cp.m_size * cp.n_size > coop_i8_m * coop_i8_n);
                            if (i8_usable and i8_better and cp.scope == .subgroup and cp.a_type == .sint8 and cp.b_type == .sint8 and
                                cp.c_type == .sint32 and cp.result_type == .sint32)
                            {
                                coop_i8_m = cp.m_size;
                                coop_i8_n = cp.n_size;
                                coop_i8_k = cp.k_size;
                            }
                        }
                        // The f16-accumulate and native-bf16 shaders are built at the
                        // shape chosen above, so probe for them AT that shape: neither is
                        // implied by the f32-accumulate config existing. Alchemist offers
                        // f32/s32 accumulate only, and advertises no f16 C at all.
                        if (coop_m != 0) {
                            for (pb[0..count]) |cp| {
                                if (cp.scope != .subgroup or cp.m_size != coop_m or
                                    cp.n_size != coop_n or cp.k_size != coop_k) continue;
                                if (cp.a_type == .float16 and cp.b_type == .float16 and
                                    cp.c_type == .float16 and cp.result_type == .float16) coop_acc_f16 = true;
                                if (cp.a_type == .bfloat16 and cp.b_type == .bfloat16 and
                                    cp.c_type == .float32 and cp.result_type == .float32) coop_bf16 = true;
                            }
                        }
                    }
                }
            }
        }
        // DIAGNOSTIC (`TP_VK_COOP=0`): no coop GEMMs, the path a device without them takes.
        if (getenv("TP_VK_COOP")) |v| if (std.mem.eql(u8, std.mem.sliceTo(v, 0), "0")) {
            coop_m = 0;
            coop_n = 0;
            coop_k = 0;
            coop_i8_m = 0;
            coop_i8_n = 0;
            coop_i8_k = 0;
        };
        if (dump_coop_configs) {
            std.log.info("selected f16 coop: {d}x{d}x{d}; int8 coop: {d}x{d}x{d}", .{
                coop_m, coop_n, coop_k, coop_i8_m, coop_i8_n, coop_i8_k,
            });
        }

        // The coop kernels are authored for a fixed subgroup width
        // (coopmat.subgroup_lanes = 32; see there). We query the device's
        // *native* subgroup size at runtime and adapt, nothing is hardcoded
        // per GPU; the only constant is the kernels' own width, and every
        // decision is driven by the queried native size and the device's
        // advertised [min,max] pinnable range:
        //   - native size already matches  -> coop runs as-is (NVIDIA wave32);
        //   - native differs but the width is pinnable -> pin it via
        //     VK_EXT_subgroup_size_control (AMD RADV wave64 -> pin 32);
        //   - native differs and the width is NOT pinnable -> disable coop
        //     (coop_m/coop_i8_m = 0) so the model falls back to the correct
        //     register-tiled / f32 path instead of feeding coopmat the wrong
        //     lanes (which returns zeros).
        const want_lanes = coopmat.subgroup_lanes;
        var coop_sg: ?u32 = null;
        var native_subgroup: u32 = 0;
        var coop_disabled_by_subgroup = false;
        if (coop_m != 0 or coop_i8_m != 0) {
            const getp2: ?vk.PfnGetPhysicalDeviceProperties2 =
                if (gipa(instance, "vkGetPhysicalDeviceProperties2")) |p|
                    @ptrCast(p)
                else if (gipa(instance, "vkGetPhysicalDeviceProperties2KHR")) |p|
                    @ptrCast(p)
                else
                    null;
            if (getp2) |getp| {
                var sg: vk.PhysicalDeviceSubgroupProperties = .{};
                var sgc: vk.PhysicalDeviceSubgroupSizeControlProperties = .{ .p_next = &sg };
                var props2: vk.PhysicalDeviceProperties2 = .{ .p_next = &sgc };
                getp(phys, &props2);
                native_subgroup = sg.subgroup_size;
                if (sg.subgroup_size != want_lanes) {
                    const pinnable = sgc.min_subgroup_size <= want_lanes and
                        sgc.max_subgroup_size >= want_lanes and
                        (sgc.required_subgroup_size_stages & vk.ShaderStage.compute) != 0;
                    if (pinnable) {
                        coop_sg = want_lanes;
                    } else {
                        // Can't make coopmat correct on this device; fall back.
                        coop_m = 0;
                        coop_n = 0;
                        coop_k = 0;
                        coop_i8_m = 0;
                        coop_i8_n = 0;
                        coop_i8_k = 0;
                        coop_disabled_by_subgroup = true;
                    }
                }
            }
            if (dump_coop_configs) {
                std.log.info("coopmat: native subgroup {d}, kernels want {d}; {s}", .{
                    native_subgroup,
                    want_lanes,
                    if (coop_disabled_by_subgroup)
                        "not pinnable -> coop disabled, register/f32 fallback"
                    else if (coop_sg != null)
                        "pinned to kernel width"
                    else
                        "native matches, no pin needed",
                });
            }
        }

        // VK_EXT_memory_budget: proactive VRAM budgeting for weight
        // streaming (accounts for other processes; heap-size fallback
        // otherwise).
        var has_memory_budget = false;
        // VK_KHR_shader_integer_dot_product: the dp4a decode GEMV path (int8
        // OpSDot). Core in Vulkan 1.3; absent on older stacks, where the block-
        // quant decode falls back to the scalar-f32 GEMV.
        var has_int_dot = false;
        // Says whether each pipeline came from the cache (`createPipe`).
        var has_feedback = false;
        {
            var count: u32 = 0;
            if (d.EnumerateDeviceExtensionProperties(phys, null, &count, null) == .success and count > 0) {
                if (gpa.alloc(vk.ExtensionProperties, count)) |exts| {
                    defer gpa.free(exts);
                    if (d.EnumerateDeviceExtensionProperties(phys, null, &count, exts.ptr) == .success) {
                        for (exts[0..count]) |e| {
                            const name = std.mem.sliceTo(&e.extension_name, 0);
                            if (std.mem.eql(u8, name, "VK_EXT_memory_budget")) has_memory_budget = true;
                            if (std.mem.eql(u8, name, "VK_KHR_shader_integer_dot_product")) has_int_dot = true;
                            if (std.mem.eql(u8, name, "VK_EXT_pipeline_creation_feedback")) has_feedback = true;
                        }
                    }
                } else |_| {}
            }
        }

        // storageBuffer16BitAccess: the dual module's f16 and bf16 activations are
        // real 16-bit loads and stores (`dual.zig` `ldT` / `stT`), so the module cannot
        // build without it. Every desktop driver has it; a device that lacks it is
        // refused here rather than failing pipeline creation later.
        var has_16bit = false;
        {
            const getf2: ?vk.PfnGetPhysicalDeviceFeatures2 =
                if (gipa(instance, "vkGetPhysicalDeviceFeatures2")) |p|
                    @ptrCast(p)
                else if (gipa(instance, "vkGetPhysicalDeviceFeatures2KHR")) |p|
                    @ptrCast(p)
                else
                    null;
            if (getf2) |getf| {
                var s16: vk.PhysicalDevice16BitStorageFeatures = .{};
                var f2: vk.PhysicalDeviceFeatures2 = .{ .p_next = &s16 };
                getf(phys, &f2);
                has_16bit = s16.storage_buffer_16bit_access == vk.TRUE;
            }
        }
        if (!has_16bit) {
            std.log.err("vulkan: this device has no storageBuffer16BitAccess, which the kernels need", .{});
            return error.NoSuitableDevice;
        }

        // Logical device with the features the Zig SPIR-V backend requires.
        var device: vk.Device = .null_handle;
        {
            var coop_features: vk.PhysicalDeviceCooperativeMatrixFeaturesKHR = .{
                .cooperative_matrix = vk.TRUE,
            };
            // Enable subgroup-size control so the coop pipelines can pin size 32
            // (chained after coop_features, which is always present when
            // coop_sg is set). Left disabled on wave32 devices.
            var sgc_features: vk.PhysicalDeviceSubgroupSizeControlFeatures =
                .{ .subgroup_size_control = vk.TRUE, .compute_full_subgroups = vk.TRUE };
            if (coop_sg != null) coop_features.p_next = &sgc_features;
            // Native bf16 cooperative matrix: chain the bf16 feature after the
            // subgroup-size one (or coop_features if no sg control) when the
            // device advertised a bf16 coop config.
            var bf16_features: vk.PhysicalDeviceShaderBfloat16FeaturesKHR = .{
                .shader_bfloat16_type = vk.TRUE,
                .shader_bfloat16_cooperative_matrix = vk.TRUE,
            };
            if (coop_bf16) {
                if (coop_sg != null) sgc_features.p_next = &bf16_features else coop_features.p_next = &bf16_features;
            }
            // Integer dot product feature, chained ahead of the coop features
            // (or as the head) when the extension is present.
            var int_dot_features: vk.PhysicalDeviceShaderIntegerDotProductFeatures =
                .{ .shader_integer_dot_product = vk.TRUE };
            const coop_head: ?*anyopaque = if (coop_m != 0) @ptrCast(&coop_features) else null;
            if (has_int_dot) int_dot_features.p_next = coop_head;
            // 16-bit storage (aligned-u16 dp4a reads), chained ahead of int_dot
            // when supported; else the chain head stays int_dot/coop.
            var s16_features: vk.PhysicalDevice16BitStorageFeatures =
                .{ .storage_buffer_16bit_access = vk.TRUE };
            const int_dot_head: ?*anyopaque = if (has_int_dot) @ptrCast(&int_dot_features) else coop_head;
            if (has_16bit) s16_features.p_next = int_dot_head;
            var features12: vk.PhysicalDeviceVulkan12Features = .{
                .shader_int8 = vk.TRUE,
                .storage_buffer_8bit_access = vk.TRUE,
                .buffer_device_address = vk.TRUE,
                .shader_float16 = vk.TRUE,
                .vulkan_memory_model = vk.TRUE,
                .p_next = if (has_16bit) @ptrCast(&s16_features) else int_dot_head,
            };
            var features: vk.PhysicalDeviceFeatures = .{};
            features.shader_int64 = vk.TRUE;
            features.shader_int16 = vk.TRUE;
            const priority: f32 = 1.0;
            const queue_info: vk.DeviceQueueCreateInfo = .{
                .queue_family_index = queue_family,
                .queue_count = 1,
                .p_queue_priorities = @ptrCast(&priority),
            };
            var exts: [6][*:0]const u8 = undefined;
            var ext_n: u32 = 0;
            if (coop_m != 0) {
                exts[ext_n] = "VK_KHR_cooperative_matrix";
                ext_n += 1;
            }
            // Not core at the 1.2 the instance asks for: without it the pin is
            // invalid and a driver may run the coop kernels at their native width.
            if (coop_sg != null) {
                exts[ext_n] = "VK_EXT_subgroup_size_control";
                ext_n += 1;
            }
            if (has_memory_budget) {
                exts[ext_n] = "VK_EXT_memory_budget";
                ext_n += 1;
            }
            if (coop_bf16) {
                exts[ext_n] = "VK_KHR_shader_bfloat16";
                ext_n += 1;
            }
            if (has_int_dot) {
                exts[ext_n] = "VK_KHR_shader_integer_dot_product";
                ext_n += 1;
            }
            if (has_feedback) {
                exts[ext_n] = "VK_EXT_pipeline_creation_feedback";
                ext_n += 1;
            }
            try check(d.CreateDevice(phys, &.{
                .p_next = &features12,
                .queue_create_info_count = 1,
                .p_queue_create_infos = @ptrCast(&queue_info),
                .enabled_extension_count = ext_n,
                .pp_enabled_extension_names = if (ext_n != 0) &exts else null,
                .p_enabled_features = &features,
            }, null, &device));
        }
        errdefer d.DestroyDevice(device, null);

        var queue: vk.Queue = .null_handle;
        d.GetDeviceQueue(device, queue_family, 0, &queue);

        var mem_props: vk.PhysicalDeviceMemoryProperties = undefined;
        d.GetPhysicalDeviceMemoryProperties(phys, &mem_props);
        var device_heap: u32 = 0;
        for (0..mem_props.memory_heap_count) |i| {
            if (mem_props.memory_heaps[i].flags & vk.MemoryHeapFlagBits.device_local != 0) {
                device_heap = @intCast(i);
                break;
            }
        }

        // Command pool + primary buffer + fence.
        var cmd_pool: vk.CommandPool = .null_handle;
        try check(d.CreateCommandPool(device, &.{
            .flags = vk.CommandPoolCreate.reset_command_buffer,
            .queue_family_index = queue_family,
        }, null, &cmd_pool));
        errdefer d.DestroyCommandPool(device, cmd_pool, null);
        var cmds: [2]vk.CommandBuffer = .{ .null_handle, .null_handle };
        try check(d.AllocateCommandBuffers(device, &.{
            .command_pool = cmd_pool,
            .level = .primary,
            .command_buffer_count = 2,
        }, &cmds));
        const cmd = cmds[0];
        const cmd_now = cmds[1];
        var fence: vk.Fence = .null_handle;
        try check(d.CreateFence(device, &.{}, null, &fence));
        errdefer d.DestroyFence(device, fence, null);

        // Shader modules (with LocalSize patched in).
        var shader_f8: vk.ShaderModule = .null_handle;
        try createKernelModule(gpa, &d, device, rules, matmul_f8_spv, &.{.{ .name = "matmul_f8", .x = wg_x, .y = wg_y }}, &.{}, null, &shader_f8);
        errdefer d.DestroyShaderModule(device, shader_f8, null);
        var shader_f32: vk.ShaderModule = .null_handle;
        try createKernelModule(gpa, &d, device, rules, matmul_f32_spv, &.{.{ .name = "matmul_f32", .x = wg_x, .y = wg_y }}, &.{}, null, &shader_f32);
        errdefer d.DestroyShaderModule(device, shader_f32, null);
        var shader_tr: vk.ShaderModule = .null_handle;
        try createKernelModule(gpa, &d, device, rules, transpose_spv, &.{
            .{ .name = "transpose_f8", .x = tr_wg_x, .y = tr_wg_y },
            .{ .name = "transpose_f32", .x = tr_wg_x, .y = tr_wg_y },
            .{ .name = "transpose_bf16", .x = tr_wg_x, .y = tr_wg_y },
            .{ .name = "bf16_to_f16_coopw", .x = tr_wg_x, .y = tr_wg_y },
            .{ .name = "bf16_coopw", .x = tr_wg_x, .y = tr_wg_y },
            .{ .name = "transpose_grp32", .x = 256, .y = 1 },
            .{ .name = "repack_q8_0", .x = 256, .y = 1 },
            .{ .name = "repack_iq4_nl", .x = 256, .y = 1 },
        }, &.{}, null, &shader_tr);
        // The eltwise modules are patched once and kept: each kernel's pipeline is built
        // from a module cut down to that kernel (`EltMaker`).
        const spv_e = try patchKernelModule(gpa, eltwise_spv, &.{}, null);
        errdefer gpa.free(spv_e);
        // Subgroup reductions (`sgSum`/`sgMax`) are inline asm; the caps are core 1.1.
        // The 16-bit aliases `ldT` / `stT` use need StorageBuffer16BitAccess.
        const dual_caps = [_]u32{ spv.cap_group_nonuniform, spv.cap_group_nonuniform_arithmetic, spv.cap_storage_buffer_16bit };
        const spv_dual = try patchKernelModule(gpa, dual_spv, &dual_caps, null);
        errdefer gpa.free(spv_dual);
        var cuts_e: spv.Cuts = try .init(gpa, spv_e);
        errdefer cuts_e.deinit(gpa);
        var cuts_dual: spv.Cuts = try .init(gpa, spv_dual);
        errdefer cuts_dual.deinit(gpa);
        errdefer d.DestroyShaderModule(device, shader_tr, null);

        // Every pipeline compiles through this cache (`pipe_cache.zig`).
        const persist = persist_pipeline_cache and
            !(if (getenv("TP_VK_PIPELINE_CACHE")) |v| std.mem.eql(u8, std.mem.sliceTo(v, 0), "0") else false);
        var cache_path_buf: [1024]u8 = undefined;
        var cache_name_buf: [96]u8 = undefined;
        const cache_path: ?[]const u8 = if (persist)
            pipe_cache_file.path(&cache_path_buf, pipe_cache_file.fileName(&cache_name_buf, props.pipeline_cache_uuid, moduleHash()))
        else
            null;
        var pipe_cache: vk.PipelineCache = .null_handle;
        {
            const initial: ?[]u8 = if (cache_path) |p| pipe_cache_file.read(gpa, io, p) else null;
            defer if (initial) |b| gpa.free(b);
            const data: []const u8 = initial orelse &.{};
            // Data the driver rejects (a corrupt file) is dropped, not fatal.
            if (d.CreatePipelineCache(device, &.{ .initial_data_size = data.len, .p_initial_data = data.ptr }, null, &pipe_cache) != .success)
                try check(d.CreatePipelineCache(device, &.{}, null, &pipe_cache));
            if (cache_path) |p| {
                if (initial) |b|
                    std.log.info("vulkan: pipeline cache {s} ({d} MB)", .{ p, b.len >> 20 })
                else
                    std.log.info("vulkan: no pipeline cache at {s} yet: each GPU kernel compiles the first time it runs and is saved there", .{p});
            }
        }
        errdefer d.DestroyPipelineCache(device, pipe_cache, null);
        const pipe_cache_path: ?[]u8 = if (cache_path) |p| try gpa.dupe(u8, p) else null;
        errdefer if (pipe_cache_path) |p| gpa.free(p);

        var batch: PipeBatch = .{};

        var dsl: vk.DescriptorSetLayout = .null_handle;
        {
            var bindings: [4]vk.DescriptorSetLayoutBinding = undefined;
            for (&bindings, 0..) |*b, i| {
                b.* = .{
                    .binding = @intCast(i),
                    .descriptor_type = .storage_buffer,
                    .descriptor_count = 1,
                    .stage_flags = vk.ShaderStage.compute,
                    .p_immutable_samplers = null,
                };
            }
            try check(d.CreateDescriptorSetLayout(device, &.{
                .binding_count = bindings.len,
                .p_bindings = &bindings,
            }, null, &dsl));
        }
        errdefer d.DestroyDescriptorSetLayout(device, dsl, null);

        var pipeline_layout: vk.PipelineLayout = .null_handle;
        {
            const push_range: vk.PushConstantRange = .{
                .stage_flags = vk.ShaderStage.compute,
                .offset = 0,
                .size = @sizeOf(Push),
            };
            try check(d.CreatePipelineLayout(device, &.{
                .set_layout_count = 1,
                .p_set_layouts = @ptrCast(&dsl),
                .push_constant_range_count = 1,
                .p_push_constant_ranges = @ptrCast(&push_range),
            }, null, &pipeline_layout));
        }
        errdefer d.DestroyPipelineLayout(device, pipeline_layout, null);

        var pipes: [2]vk.Pipeline = .{ .null_handle, .null_handle };
        {
            const infos = [2]vk.ComputePipelineCreateInfo{
                .{ .stage = .{ .module = shader_f8, .p_name = "matmul_f8" }, .layout = pipeline_layout },
                .{ .stage = .{ .module = shader_f32, .p_name = "matmul_f32" }, .layout = pipeline_layout },
            };
            try check(d.CreateComputePipelines(device, pipe_cache, infos.len, &infos, null, &pipes));
            notePipelines(device, &infos, pipes[0..infos.len]);
        }
        errdefer for (pipes) |p| d.DestroyPipeline(device, p, null);

        // Transpose pipeline: 2 buffers + small push range.
        var dsl_tr: vk.DescriptorSetLayout = .null_handle;
        {
            var bindings: [2]vk.DescriptorSetLayoutBinding = undefined;
            for (&bindings, 0..) |*bd, i| {
                bd.* = .{
                    .binding = @intCast(i),
                    .descriptor_type = .storage_buffer,
                    .descriptor_count = 1,
                    .stage_flags = vk.ShaderStage.compute,
                    .p_immutable_samplers = null,
                };
            }
            try check(d.CreateDescriptorSetLayout(device, &.{
                .binding_count = bindings.len,
                .p_bindings = &bindings,
            }, null, &dsl_tr));
        }
        errdefer d.DestroyDescriptorSetLayout(device, dsl_tr, null);
        var pipeline_layout_tr: vk.PipelineLayout = .null_handle;
        {
            const push_range: vk.PushConstantRange = .{
                .stage_flags = vk.ShaderStage.compute,
                .offset = 0,
                .size = @sizeOf(TransposePush),
            };
            try check(d.CreatePipelineLayout(device, &.{
                .set_layout_count = 1,
                .p_set_layouts = @ptrCast(&dsl_tr),
                .push_constant_range_count = 1,
                .p_push_constant_ranges = @ptrCast(&push_range),
            }, null, &pipeline_layout_tr));
        }
        errdefer d.DestroyPipelineLayout(device, pipeline_layout_tr, null);
        var pipes_tr: [8]vk.Pipeline = @splat(.null_handle);
        {
            const infos = [8]vk.ComputePipelineCreateInfo{
                .{ .stage = .{ .module = shader_tr, .p_name = "transpose_f8" }, .layout = pipeline_layout_tr },
                .{ .stage = .{ .module = shader_tr, .p_name = "transpose_f32" }, .layout = pipeline_layout_tr },
                .{ .stage = .{ .module = shader_tr, .p_name = "transpose_bf16" }, .layout = pipeline_layout_tr },
                .{ .stage = .{ .module = shader_tr, .p_name = "bf16_to_f16_coopw" }, .layout = pipeline_layout_tr },
                .{ .stage = .{ .module = shader_tr, .p_name = "bf16_coopw" }, .layout = pipeline_layout_tr },
                .{ .stage = .{ .module = shader_tr, .p_name = "transpose_grp32" }, .layout = pipeline_layout_tr },
                .{ .stage = .{ .module = shader_tr, .p_name = "repack_q8_0" }, .layout = pipeline_layout_tr },
                .{ .stage = .{ .module = shader_tr, .p_name = "repack_iq4_nl" }, .layout = pipeline_layout_tr },
            };
            try check(d.CreateComputePipelines(device, pipe_cache, infos.len, &infos, null, &pipes_tr));
            notePipelines(device, &infos, pipes_tr[0..infos.len]);
        }
        errdefer for (pipes_tr) |pp| d.DestroyPipeline(device, pp, null);

        // Eltwise pipelines share the 4-buffer matmul set layout with a
        // wider push range.
        var pipeline_layout_e: vk.PipelineLayout = .null_handle;
        {
            const push_range: vk.PushConstantRange = .{
                .stage_flags = vk.ShaderStage.compute,
                .offset = 0,
                .size = @sizeOf(EltPush),
            };
            try check(d.CreatePipelineLayout(device, &.{
                .set_layout_count = 1,
                .p_set_layouts = @ptrCast(&dsl),
                .push_constant_range_count = 1,
                .p_push_constant_ranges = @ptrCast(&push_range),
            }, null, &pipeline_layout_e));
        }
        errdefer d.DestroyPipelineLayout(device, pipeline_layout_e, null);
        // The eltwise kernels are created on first use (`eltPipe`): a driver compiles each
        // from the whole module, ~0.4 s apiece, and a run binds a few dozen of ~400. The
        // ones earlier runs bound compile now, on every core.
        var pipes_e: [elt_entry_sizes.len]vk.Pipeline = @splat(vk.Pipeline.null_handle);
        var elt_used: EltSet = .empty;
        if (persist) readUsedKernels(gpa, io, &elt_used);
        const t_warm = std.Io.Clock.awake.now(io).nanoseconds;
        const warm_compiled = warmElt(io, &.{ .d = &d, .device = device, .cache = pipe_cache, .layout = pipeline_layout_e, .cuts_e = &cuts_e, .cuts_dual = &cuts_dual, .io = io, .feedback = has_feedback, .rules = rules, .int_dot = has_int_dot }, elt_used, &pipes_e);
        errdefer for (pipes_e) |pp| d.DestroyPipeline(device, pp, null);



        // Standalone batched-attention kernel: own shader module, 5-buffer set
        // (a=q,b=k,c=v,d=out,e=bounds), and one persistent descriptor set (the
        // 5 buffers are stable within a forward, so no ring is needed).
        var shader_ab: vk.ShaderModule = .null_handle;
        try createKernelModule(gpa, &d, device, rules, attn_batched_spv, &.{.{ .name = "attn_batched", .x = 64, .y = 1 }}, &.{}, null, &shader_ab);
        errdefer d.DestroyShaderModule(device, shader_ab, null);
        var dsl_ab: vk.DescriptorSetLayout = .null_handle;
        {
            var bindings: [5]vk.DescriptorSetLayoutBinding = undefined;
            for (&bindings, 0..) |*bd, i| bd.* = .{
                .binding = @intCast(i),
                .descriptor_type = .storage_buffer,
                .descriptor_count = 1,
                .stage_flags = vk.ShaderStage.compute,
                .p_immutable_samplers = null,
            };
            try check(d.CreateDescriptorSetLayout(device, &.{ .binding_count = bindings.len, .p_bindings = &bindings }, null, &dsl_ab));
        }
        errdefer d.DestroyDescriptorSetLayout(device, dsl_ab, null);
        var pipeline_layout_ab: vk.PipelineLayout = .null_handle;
        {
            const push_range: vk.PushConstantRange = .{ .stage_flags = vk.ShaderStage.compute, .offset = 0, .size = @sizeOf(AttnBatchedPush) };
            try check(d.CreatePipelineLayout(device, &.{
                .set_layout_count = 1,
                .p_set_layouts = @ptrCast(&dsl_ab),
                .push_constant_range_count = 1,
                .p_push_constant_ranges = @ptrCast(&push_range),
            }, null, &pipeline_layout_ab));
        }
        errdefer d.DestroyPipelineLayout(device, pipeline_layout_ab, null);
        var pipe_ab: vk.Pipeline = .null_handle;
        {
            const info = [1]vk.ComputePipelineCreateInfo{.{ .stage = .{ .module = shader_ab, .p_name = "attn_batched" }, .layout = pipeline_layout_ab }};
            try check(d.CreateComputePipelines(device, pipe_cache, 1, &info, null, @ptrCast(&pipe_ab)));
            notePipelines(device, &info, @as(*const [1]vk.Pipeline, &pipe_ab));
        }
        errdefer d.DestroyPipeline(device, pipe_ab, null);
        var pool_ab: vk.DescriptorPool = .null_handle;
        {
            const pool_size: vk.DescriptorPoolSize = .{ .type = .storage_buffer, .descriptor_count = 5 };
            try check(d.CreateDescriptorPool(device, &.{ .max_sets = 1, .pool_size_count = 1, .p_pool_sizes = @ptrCast(&pool_size) }, null, &pool_ab));
        }
        errdefer d.DestroyDescriptorPool(device, pool_ab, null);
        var desc_set_ab: vk.DescriptorSet = .null_handle;
        try check(d.AllocateDescriptorSets(device, &.{ .descriptor_pool = pool_ab, .descriptor_set_count = 1, .p_set_layouts = @ptrCast(&dsl_ab) }, @ptrCast(&desc_set_ab)));

        // Cooperative-matrix GEMM pipeline (hand-assembled SPIR-V), when the
        // device supports 16x16x16 f16->f32 subgroup matrices.
        var shader_coop: vk.ShaderModule = .null_handle;
        var pipe_coop: vk.Pipeline = .null_handle;
        var shader_coop_c16: vk.ShaderModule = .null_handle;
        var pipe_coop_c16: vk.Pipeline = .null_handle;
        var shader_coop_f16w: vk.ShaderModule = .null_handle;
        var pipe_coop_f16w: vk.Pipeline = .null_handle;
        var shader_coop_bf16w: vk.ShaderModule = .null_handle;
        var pipe_coop_bf16w: vk.Pipeline = .null_handle;
        var shader_coop_q: [3]vk.ShaderModule = .{ .null_handle, .null_handle, .null_handle };
        var pipe_coop_q: [3]vk.Pipeline = .{ .null_handle, .null_handle, .null_handle };
        // The f16 GEMM is authored against the device's own fragment M/N (16 on NVIDIA
        // and AMD, 8 on Intel Alchemist); only K is fixed, at the 16 that lets the
        // 32-deep staging stay two k sub-steps. A shape outside this leaves the coop
        // pipelines null and the caller falls back, rather than compiling a shader the
        // driver never advertised.
        const coop_shape_ok = coop_k == 16 and
            (coop_m == 16 or coop_m == 8) and (coop_n == 16 or coop_n == 8);

        // Per-warp output tile side. This trades accumulator registers against work
        // per warp: at 64 a lane carries 128 f32 accumulators, at 32 it carries 32.
        // Which one wins is a function of the register budget per lane, and Vulkan
        // exposes no query for that, so it cannot be derived from limits the way the
        // fragment shape can — it has to be measured per device. Until the autotune
        // lands, 64 keeps the geometry every existing device was tuned at, the env var
        // is how a device gets bisected by hand, and the checks below reject a tile
        // the queried limits or the fragment shape cannot express.
        // M and N are resolved TOGETHER and validated as a pair. Checking M against
        // itself would test the square tile, and a legal rectangle whose square form is
        // illegal (16x32 is expressible where 16x16 is not) would then be silently
        // demoted to the default on one axis only — which reads as a measurement of the
        // tile you asked for and is really a measurement of a different one.
        // Precedence: env override, then the measured cache, then the default. An
        // explicit request beats a measurement, and a measurement beats a guess.
        const cached_tiles = readCoopTileCache(io, props);
        var want_m: u32 = if (cached_tiles.f16w) |t| t[0] else 64;
        var want_n: u32 = if (cached_tiles.f16w) |t| t[1] else 64;
        if (getenv("TP_COOP_WARP_TILE")) |v| {
            want_m = std.fmt.parseInt(u32, std.mem.sliceTo(v, 0), 10) catch 64;
            want_n = want_m;
        }
        if (getenv("TP_COOP_WARP_TILE_N")) |v| {
            want_n = std.fmt.parseInt(u32, std.mem.sliceTo(v, 0), 10) catch want_m;
        }
        // 48x64 pads a 161-token Muse prefill to 192 rows instead of 256 with the
        // same B width, and keeps one B column per thread for the inline-quant kernel.
        // Prefer it over the historical 64x64 default when both are expressible.
        if (getenv("TP_COOP_WARP_TILE") == null and getenv("TP_COOP_WARP_TILE_N") == null and
            coop_shape_ok and want_m == 64 and want_n == 64 and
            coopTileFits(48, 64, coop_m, coop_n, props.limits.max_compute_shared_memory_size, props.limits.max_compute_work_group_invocations))
        {
            want_m = 48;
            want_n = 64;
        }
        if (coop_shape_ok and !coopTileFits(want_m, want_n, coop_m, coop_n, props.limits.max_compute_shared_memory_size, props.limits.max_compute_work_group_invocations)) {
            std.log.warn("coop warp tile {d}x{d} is not expressible on this device (frag {d}x{d}); using 64x64", .{ want_m, want_n, coop_m, coop_n });
            want_m = 64;
            want_n = 64;
        }
        const coop_warp_tile = want_m;
        const coop_warp_tile_n = want_n;
        // The fp8 GEMM's preferred 8 warps when this device holds their shared memory.
        const fp8_warps8 = coop_shape_ok and coopmat.coop_warps8 and fits: {
            const probe = try coopmat.buildGemmShared(gpa, false, true, coopmat.coop_acc_h16, false, false, coop_m, coop_n, 64, 64, rules.max_shared, null);
            defer gpa.free(probe);
            break :fits try spv.workgroupBytes(gpa, probe) <= rules.max_shared;
        };
        if (coop_shape_ok) {
            inline for (.{
                .{ false, fp8_warps8, coopmat.coop_acc_h16, false, &shader_coop, "coop GEMM, fp8" },
                .{ true, false, false, false, &shader_coop_f16w, "coop GEMM, f16 weights" },
            }) |v| {
                // v[0] is b_f16: only the f16-weight variant goes through
                // coopF16WDispatch, which is the dispatch that derives its grid from the
                // tile. The fp8 variant has its own 8-warp geometry and its own dispatch,
                // so it stays at 64 until that one is parameterized too.
                const code = try coopmat.buildGemmShared(gpa, v[0], v[1], v[2], v[3], false, coop_m, coop_n, if (v[0]) coop_warp_tile else 64, if (v[0]) coop_warp_tile_n else 64, rules.max_shared, null);
                defer gpa.free(code);
                v[4].* = try batch.module(gpa, &d, device, rules, v[5], code) orelse .null_handle;
            }
            // f16 C store rides the fp8 pipe's toggles; it only exists (and
            // is only exact) with f16 accumulators, which is a device property:
            // Intel Alchemist advertises f32/s32 accumulate only, so asking for an
            // f16 accumulator there requests a config the driver never offered.
            if (coopmat.coop_acc_h16 and coop_acc_f16) {
                const code = try coopmat.buildGemmShared(gpa, false, fp8_warps8, true, true, false, coop_m, coop_n, 64, 64, rules.max_shared, null);
                defer gpa.free(code);
                shader_coop_c16 = try batch.module(gpa, &d, device, rules, "coop GEMM, f16 C", code) orelse .null_handle;
            }
            // Native bf16 f16-weight-style GEMM (f16-weight path with bf16 A/B).
            if (coop_bf16) {
                const code = try coopmat.buildGemmShared(gpa, true, false, false, false, true, coop_m, coop_n, coop_warp_tile, coop_warp_tile_n, rules.max_shared, null);
                defer gpa.free(code);
                shader_coop_bf16w = try batch.module(gpa, &d, device, rules, "coop GEMM, bf16", code) orelse .null_handle;
            }
            // Inline-dequant block-quant B: one B column per thread needs WGN == THREADS,
            // which on a 4-warp, 32-lane subgroup grid is warp_tile_n == 64.
            if (coop_warp_tile_n == 64) {
                inline for ([_]coopmat.QuantKind{ .q4_k, .q5_k, .q6_k }, 0..) |qk, qi| {
                    const code = try coopmat.buildGemmSharedQuant(gpa, qk, coop_m, coop_n, coop_warp_tile, coop_warp_tile_n, rules.max_shared);
                    defer gpa.free(code);
                    const qname = switch (qk) {
                        .q4_k => "coop GEMM, q4_k inline",
                        .q5_k => "coop GEMM, q5_k inline",
                        .q6_k => "coop GEMM, q6_k inline",
                    };
                    shader_coop_q[qi] = try batch.module(gpa, &d, device, rules, qname, code) orelse .null_handle;
                }
            }
        }
        errdefer if (shader_coop != .null_handle) d.DestroyShaderModule(device, shader_coop, null);
        errdefer if (shader_coop_c16 != .null_handle) d.DestroyShaderModule(device, shader_coop_c16, null);
        errdefer if (shader_coop_f16w != .null_handle) d.DestroyShaderModule(device, shader_coop_f16w, null);
        errdefer if (shader_coop_bf16w != .null_handle) d.DestroyShaderModule(device, shader_coop_bf16w, null);
        for (shader_coop_q) |sq| if (sq != .null_handle) {
            errdefer d.DestroyShaderModule(device, sq, null);
        };
        if (shader_coop != .null_handle) {
            inline for (.{ .{ shader_coop, &pipe_coop }, .{ shader_coop_f16w, &pipe_coop_f16w } }) |v| {
                batch.add(v[0], pipeline_layout, coop_sg, v[1]);
            }
            if (shader_coop_c16 != .null_handle) {
                batch.add(shader_coop_c16, pipeline_layout, coop_sg, &pipe_coop_c16);
            }
            if (shader_coop_bf16w != .null_handle) {
                batch.add(shader_coop_bf16w, pipeline_layout, coop_sg, &pipe_coop_bf16w);
            }
            for (shader_coop_q, 0..) |sq, qi| {
                if (sq != .null_handle) batch.add(sq, pipeline_layout, coop_sg, &pipe_coop_q[qi]);
            }
        }
        errdefer if (pipe_coop != .null_handle) d.DestroyPipeline(device, pipe_coop, null);
        errdefer if (pipe_coop_c16 != .null_handle) d.DestroyPipeline(device, pipe_coop_c16, null);
        errdefer if (pipe_coop_f16w != .null_handle) d.DestroyPipeline(device, pipe_coop_f16w, null);
        for (pipe_coop_q) |pq| if (pq != .null_handle) {
            errdefer d.DestroyPipeline(device, pq, null);
        };

        // int8 warp tile, resolved as a validated PAIR exactly like the f16 one. The
        // accumulator count per lane is warp_m * warp_n / subgroup_size here too, so an
        // 8x8-fragment device covering a 64x64 warp needs 64 fragments and spills just
        // as badly as the f16 path did.
        const i8_nwarps: u32 = if (coopmat.coop_i8_warps8) 8 else 4;
        var i8_want_m: u32 = if (cached_tiles.i8) |t| t[0] else 64;
        var i8_want_n: u32 = if (cached_tiles.i8) |t| t[1] else 64;
        if (getenv("TP_COOP_I8_TILE")) |v| {
            i8_want_m = std.fmt.parseInt(u32, std.mem.sliceTo(v, 0), 10) catch 64;
            i8_want_n = i8_want_m;
        }
        if (getenv("TP_COOP_I8_TILE_N")) |v| {
            i8_want_n = std.fmt.parseInt(u32, std.mem.sliceTo(v, 0), 10) catch i8_want_m;
        }
        const i8_shape_ok = (coop_i8_k == 32 or coop_i8_k == 16) and (coop_i8_m == 16 or coop_i8_m == 8) and
            (coop_i8_n == 16 or coop_i8_n == 8);
        if (i8_shape_ok and !coopI8TileFits(i8_want_m, i8_want_n, coop_i8_m, coop_i8_n, i8_nwarps, props.limits.max_compute_shared_memory_size, props.limits.max_compute_work_group_invocations)) {
            std.log.warn("coop int8 warp tile {d}x{d} is not expressible on this device (frag {d}x{d}); using 64x64", .{ i8_want_m, i8_want_n, coop_i8_m, coop_i8_n });
            i8_want_m = 64;
            i8_want_n = 64;
        }

        // int8 tensor-core GEMM (s8*s8->s32), independent of the f16 coop
        // support: gated on the probed sint8 cooperative-matrix config.
        var shader_coop_i8: vk.ShaderModule = .null_handle;
        var pipe_coop_i8: vk.Pipeline = .null_handle;
        // buildGemmI8 (the non-shared fallback) still hardcodes 16-row fragments, so it
        // needs the exact shape. `i8_shared` is on, so the shared path below is what runs.
        if (coop_i8_m == 16 and coop_i8_n == 16 and coop_i8_k == 32) {
            const code = try coopmat.buildGemmI8(gpa, coopmat.i8_mt, coopmat.i8_nt);
            defer gpa.free(code);
            shader_coop_i8 = try batch.module(gpa, &d, device, rules, "coop int8 GEMM", code) orelse .null_handle;
            batch.add(shader_coop_i8, pipeline_layout, coop_sg, &pipe_coop_i8);
        }
        errdefer if (shader_coop_i8 != .null_handle) d.DestroyShaderModule(device, shader_coop_i8, null);
        errdefer if (pipe_coop_i8 != .null_handle) d.DestroyPipeline(device, pipe_coop_i8, null);

        // Shared-memory-staged int8 GEMM (Fork #2): the fast path for large
        // 128-multiple shapes.
        var shader_coop_i8_sh: vk.ShaderModule = .null_handle;
        var pipe_coop_i8_sh: vk.Pipeline = .null_handle;
        var shader_coop_i8_fs: vk.ShaderModule = .null_handle;
        var pipe_coop_i8_fs: vk.Pipeline = .null_handle;
        var shader_coop_i8_fs16: vk.ShaderModule = .null_handle;
        var pipe_coop_i8_fs16: vk.Pipeline = .null_handle;
        if (i8_shape_ok and coopmat.i8_shared) {
            // (fuse_scale, c_h16, shader*, pipe*, name): raw-s32, fused-f32, fused-f16.
            inline for (.{
                .{ false, false, &shader_coop_i8_sh, &pipe_coop_i8_sh, "coop int8 GEMM, s32 out" },
                .{ true, false, &shader_coop_i8_fs, &pipe_coop_i8_fs, "coop int8 GEMM, f32 out" },
                .{ true, true, &shader_coop_i8_fs16, &pipe_coop_i8_fs16, "coop int8 GEMM, f16 out" },
            }) |cfg| {
                const code = try coopmat.buildGemmSharedI8(gpa, coopmat.coop_i8_warps8, cfg[0], coopmat.coop_i8_double_buf, cfg[1], coop_i8_m, coop_i8_n, coop_i8_k, i8_want_m, i8_want_n);
                defer gpa.free(code);
                cfg[2].* = try batch.module(gpa, &d, device, rules, cfg[4], code) orelse .null_handle;
                batch.add(cfg[2].*, pipeline_layout, coop_sg, cfg[3]);
            }
        }
        errdefer if (shader_coop_i8_fs16 != .null_handle) d.DestroyShaderModule(device, shader_coop_i8_fs16, null);
        errdefer if (pipe_coop_i8_fs16 != .null_handle) d.DestroyPipeline(device, pipe_coop_i8_fs16, null);
        errdefer if (shader_coop_i8_sh != .null_handle) d.DestroyShaderModule(device, shader_coop_i8_sh, null);
        errdefer if (pipe_coop_i8_sh != .null_handle) d.DestroyPipeline(device, pipe_coop_i8_sh, null);
        errdefer if (shader_coop_i8_fs != .null_handle) d.DestroyShaderModule(device, shader_coop_i8_fs, null);
        errdefer if (pipe_coop_i8_fs != .null_handle) d.DestroyPipeline(device, pipe_coop_i8_fs, null);


        var shader_wo_pack: [4]vk.ShaderModule = @splat(.null_handle);
        var pipe_wo_pack: [4]vk.Pipeline = @splat(.null_handle);
        errdefer for (shader_wo_pack) |sh| if (sh != .null_handle) d.DestroyShaderModule(device, sh, null);
        errdefer for (pipe_wo_pack) |pp| if (pp != .null_handle) d.DestroyPipeline(device, pp, null);
        const wo_pack_rows = coopmat.woPackRows(rules.max_shared);
        if (shader_coop_f16w != .null_handle) if (wo_pack_rows) |wr| {
            for (0..4) |i| {
                const code = try coopmat.buildIntWoPack(gpa, wr, i & 2 != 0, i & 1 != 0);
                defer gpa.free(code);
                shader_wo_pack[i] = try batch.module(gpa, &d, device, rules, "weight-only pack", code) orelse .null_handle;
                batch.add(shader_wo_pack[i], pipeline_layout, null, &pipe_wo_pack[i]);
            }
        };

        var shader_add_rms: vk.ShaderModule = .null_handle;
        var pipe_add_rms: vk.Pipeline = .null_handle;
        {
            const wg = @min(1024, props.limits.max_compute_work_group_invocations, props.limits.max_compute_work_group_size[0]);
            const code = try coopmat.buildAddRms(gpa, wg);
            defer gpa.free(code);
            shader_add_rms = try batch.module(gpa, &d, device, rules, "add+rmsnorm", code) orelse .null_handle;
            errdefer d.DestroyShaderModule(device, shader_add_rms, null);
            batch.add(shader_add_rms, pipeline_layout_e, null, &pipe_add_rms);
        }
        errdefer d.DestroyShaderModule(device, shader_add_rms, null);
        errdefer d.DestroyPipeline(device, pipe_add_rms, null);

        // Attention-scores GEMM on the same cooperative-matrix support; uses
        // the eltwise pipeline layout (same 4-buffer set, EltPush-sized push).
        // Two head_dim variants: 128 (DiT) and 384 (the Wan VAE's mid-block).
        var shader_scores: vk.ShaderModule = .null_handle;
        var pipe_scores: vk.Pipeline = .null_handle;
        var shader_scores_vae: vk.ShaderModule = .null_handle;
        var pipe_scores_vae: vk.Pipeline = .null_handle;
        // buildGemmScores, buildFlashAttn and buildGemmAttnOut still hardcode 16-row
        // fragments, so they need the exact 16x16x16 shape, not merely "the f16 GEMM
        // built". Keying these off shader_coop would compile a 16x16 shader on a device
        // whose f16 GEMM resolved to 8x8. The SD UNet does not use them (its attention
        // is the attn_batched shader), so they stay off on such a device.
        const coop_shape_16 = coop_m == 16 and coop_n == 16 and coop_k == 16;
        if (coop_shape_16) {
            inline for (.{ .{ 128, &shader_scores }, .{ 384, &shader_scores_vae } }) |v| {
                const code = try coopmat.buildGemmScores(gpa, v[0], coopmat.scores_stage_k);
                defer gpa.free(code);
                v[1].* = try batch.module(gpa, &d, device, rules, std.fmt.comptimePrint("attention scores, head {d}", .{v[0]}), code) orelse .null_handle;
            }
        }
        errdefer if (shader_scores != .null_handle) d.DestroyShaderModule(device, shader_scores, null);
        errdefer if (shader_scores_vae != .null_handle) d.DestroyShaderModule(device, shader_scores_vae, null);
        if (shader_scores != .null_handle) {
            inline for (.{
                .{ shader_scores, &pipe_scores },
                .{ shader_scores_vae, &pipe_scores_vae },
            }) |v| {
                batch.add(v[0], pipeline_layout_e, coop_sg, v[1]);
            }
        }
        errdefer if (pipe_scores != .null_handle) d.DestroyPipeline(device, pipe_scores, null);
        errdefer if (pipe_scores_vae != .null_handle) d.DestroyPipeline(device, pipe_scores_vae, null);

        var shader_attn_out: vk.ShaderModule = .null_handle;
        var pipe_attn_out: vk.Pipeline = .null_handle;
        if (coop_shape_16) {
            const code = try coopmat.buildGemmAttnOut(gpa);
            defer gpa.free(code);
            shader_attn_out = try batch.module(gpa, &d, device, rules, "attention out", code) orelse .null_handle;
        }
        errdefer if (shader_attn_out != .null_handle) d.DestroyShaderModule(device, shader_attn_out, null);
        if (shader_attn_out != .null_handle) {
            batch.add(shader_attn_out, pipeline_layout_e, coop_sg, &pipe_attn_out);
        }
        errdefer if (pipe_attn_out != .null_handle) d.DestroyPipeline(device, pipe_attn_out, null);

        // Flash attention (head_dim 128): the scores matrix never touches
        // global memory (see coopmat.buildFlashAttn).
        var shader_flash_md: vk.ShaderModule = .null_handle;
        var pipe_flash_md: vk.Pipeline = .null_handle;
        var shader_flash_out: vk.ShaderModule = .null_handle;
        var pipe_flash_out: vk.Pipeline = .null_handle;
        if (coop_shape_16) {
            inline for (.{
                .{ coopmat.buildFlashMd, &shader_flash_md, &pipe_flash_md, "flash attention, max and sum" },
                .{ coopmat.buildFlashOut, &shader_flash_out, &pipe_flash_out, "flash attention, out" },
            }) |v| {
                const code = try v[0](gpa);
                defer gpa.free(code);
                v[1].* = try batch.module(gpa, &d, device, rules, v[3], code) orelse .null_handle;
                batch.add(v[1].*, pipeline_layout_e, coop_sg, v[2]);
            }
        }
        errdefer if (shader_flash_md != .null_handle) d.DestroyShaderModule(device, shader_flash_md, null);
        errdefer if (pipe_flash_md != .null_handle) d.DestroyPipeline(device, pipe_flash_md, null);
        errdefer if (shader_flash_out != .null_handle) d.DestroyShaderModule(device, shader_flash_out, null);
        errdefer if (pipe_flash_out != .null_handle) d.DestroyPipeline(device, pipe_flash_out, null);

        var desc_pool: vk.DescriptorPool = .null_handle;
        {
            const pool_size: vk.DescriptorPoolSize = .{ .type = .storage_buffer, .descriptor_count = 6 };
            try check(d.CreateDescriptorPool(device, &.{
                .max_sets = 2,
                .pool_size_count = 1,
                .p_pool_sizes = @ptrCast(&pool_size),
            }, null, &desc_pool));
        }
        errdefer d.DestroyDescriptorPool(device, desc_pool, null);
        var desc_set: vk.DescriptorSet = .null_handle;
        try check(d.AllocateDescriptorSets(device, &.{
            .descriptor_pool = desc_pool,
            .descriptor_set_count = 1,
            .p_set_layouts = @ptrCast(&dsl),
        }, @ptrCast(&desc_set)));
        var desc_set_tr: vk.DescriptorSet = .null_handle;
        try check(d.AllocateDescriptorSets(device, &.{
            .descriptor_pool = desc_pool,
            .descriptor_set_count = 1,
            .p_set_layouts = @ptrCast(&dsl_tr),
        }, @ptrCast(&desc_set_tr)));

        // Descriptor-set ring for batched recording (one set per recorded
        // op; a DiT step at 1024px is ~800 dispatches).
        const batch_ring = 1024;
        var batch_pool: vk.DescriptorPool = .null_handle;
        {
            const pool_size: vk.DescriptorPoolSize = .{ .type = .storage_buffer, .descriptor_count = batch_ring * 4 };
            try check(d.CreateDescriptorPool(device, &.{
                .max_sets = batch_ring,
                .pool_size_count = 1,
                .p_pool_sizes = @ptrCast(&pool_size),
            }, null, &batch_pool));
        }
        errdefer d.DestroyDescriptorPool(device, batch_pool, null);
        const batch_sets = try gpa.alloc(vk.DescriptorSet, batch_ring);
        errdefer gpa.free(batch_sets);
        {
            const layouts = try gpa.alloc(vk.DescriptorSetLayout, batch_ring);
            defer gpa.free(layouts);
            @memset(layouts, dsl);
            try check(d.AllocateDescriptorSets(device, &.{
                .descriptor_pool = batch_pool,
                .descriptor_set_count = batch_ring,
                .p_set_layouts = layouts.ptr,
            }, batch_sets.ptr));
        }
        const batch_binds = try gpa.alloc([4]Bind, batch_ring);
        errdefer gpa.free(batch_binds);
        @memset(batch_binds, @splat(.{}));
        var set_slot: std.AutoHashMapUnmanaged(vk.DescriptorSet, u32) = .empty;
        errdefer set_slot.deinit(gpa);
        for (batch_sets, 0..) |set, k| try set_slot.put(gpa, set, @intCast(k));

        const warm_ns: u64 = if (warm_compiled > 0) @intCast(std.Io.Clock.awake.now(io).nanoseconds - t_warm) else 0;
        const t_batch = std.Io.Clock.awake.now(io).nanoseconds;
        const batch_store: ?PipeBatch.Store = if (cache_path) |p| if (std.Io.Dir.path.dirname(p)) |dir| .{ .dir = dir, .uuid = props.pipeline_cache_uuid } else null else null;
        const batch_compiled = try batch.run(io, gpa, &d, device, pipe_cache, has_feedback, batch_store);
        const batch_ns: u64 = if (batch_compiled > 0) @intCast(std.Io.Clock.awake.now(io).nanoseconds - t_batch) else 0;

        const self = try gpa.create(Context);
        self.* = .{
            .gpa = gpa,
            .lib = lib,
            .d = d,
            .instance = instance,
            .device = device,
            .queue = queue,
            .queue_family = queue_family,
            .mem_props = mem_props,
            .phys = phys,
            .has_memory_budget = has_memory_budget,
            .device_heap = device_heap,
            .device_name = undefined,
            .device_name_len = 0,
            // The f16-weight variant is built with warps8 = false, so 4 warps in a
            // 2 x 2 grid: both wg dimensions are 2 warp tiles.
            .io = io,
            .max_shared_bytes = props.limits.max_compute_shared_memory_size,
            .module_rules = rules,
            .coop_wgn = coopmat.coopWgn(fp8_warps8),
            .storage_align = props.limits.min_storage_buffer_offset_alignment,
            .max_wg_invocations = props.limits.max_compute_work_group_invocations,
            .coop_i8_wg_m = 2 * i8_want_m,
            .coop_i8_wg_n = (i8_nwarps / 2) * i8_want_n,
            .coop_wg_m = 2 * coop_warp_tile,
            .coop_wg_n = 2 * coop_warp_tile_n,
            .coop_m = coop_m,
            .coop_n = coop_n,
            .coop_k = coop_k,
            .coop_i8_m = coop_i8_m,
            .coop_i8_n = coop_i8_n,
            .coop_i8_k = coop_i8_k,
            .cmd_pool = cmd_pool,
            .cmd = cmd,
            .cmd_now = cmd_now,
            .fence = fence,
            .batch_pool = batch_pool,
            .batch_sets = batch_sets,
            .batch_binds = batch_binds,
            .set_slot = set_slot,
            .no_barriers = getenv("TP_VK_NOBAR") != null,
            .dsl = dsl,
            .pipeline_layout = pipeline_layout,
            .shader_f8 = shader_f8,
            .shader_f32 = shader_f32,
            .pipe_f8 = pipes[0],
            .pipe_f32 = pipes[1],
            .dsl_tr = dsl_tr,
            .pipeline_layout_tr = pipeline_layout_tr,
            .shader_tr = shader_tr,
            .pipe_tr_f8 = pipes_tr[0],
            .pipe_tr_f32 = pipes_tr[1],
            .pipe_tr_bf16 = pipes_tr[2],
            .pipe_tr_bf16w = pipes_tr[3],
            .pipe_tr_bf16raw = pipes_tr[4],
            .pipe_repack_q8_0 = pipes_tr[6],
            .pipe_repack_iq4_nl = pipes_tr[7],
            .pipeline_layout_e = pipeline_layout_e,
            .spv_e = spv_e,
            .spv_dual = spv_dual,
            .cuts_e = cuts_e,
            .cuts_dual = cuts_dual,
            .pipes_e = pipes_e,
            .pipe_cache = pipe_cache,
            .pipe_cache_path = pipe_cache_path,
            .pipe_cache_dirty = warm_compiled > 0 or batch_compiled > 0,
            .jit_count = warm_compiled + batch_compiled,
            .jit_ns = warm_ns + batch_ns,
            .has_feedback = has_feedback,
            .elt_used = elt_used,
            .elt_used_loaded = elt_used,
            .has_int_dot = has_int_dot,
            .shader_ab = shader_ab,
            .dsl_ab = dsl_ab,
            .pipeline_layout_ab = pipeline_layout_ab,
            .pipe_ab = pipe_ab,
            .pool_ab = pool_ab,
            .desc_set_ab = desc_set_ab,
            .shader_coop = shader_coop,
            .pipe_coop = pipe_coop,
            .shader_coop_i8 = shader_coop_i8,
            .pipe_coop_i8 = pipe_coop_i8,
            .shader_coop_i8_sh = shader_coop_i8_sh,
            .pipe_coop_i8_sh = pipe_coop_i8_sh,
            .shader_coop_i8_fs = shader_coop_i8_fs,
            .pipe_coop_i8_fs = pipe_coop_i8_fs,
            .shader_coop_i8_fs16 = shader_coop_i8_fs16,
            .pipe_coop_i8_fs16 = pipe_coop_i8_fs16,
            .i8_prep_ok = i8_shape_ok and coopmat.i8_shared,
            .shader_wo_pack = shader_wo_pack,
            .pipe_wo_pack = pipe_wo_pack,
            .wo_pack_rows = wo_pack_rows orelse 32,
            .shader_add_rms = shader_add_rms,
            .pipe_add_rms = pipe_add_rms,
            .shader_coop_c16 = shader_coop_c16,
            .pipe_coop_c16 = pipe_coop_c16,
            .shader_coop_f16w = shader_coop_f16w,
            .pipe_coop_f16w = pipe_coop_f16w,
            .shader_coop_bf16w = shader_coop_bf16w,
            .pipe_coop_bf16w = pipe_coop_bf16w,
            .shader_coop_q = shader_coop_q,
            .pipe_coop_q = pipe_coop_q,
            .shader_scores = shader_scores,
            .pipe_scores = pipe_scores,
            .shader_scores_vae = shader_scores_vae,
            .pipe_scores_vae = pipe_scores_vae,
            .shader_attn_out = shader_attn_out,
            .pipe_attn_out = pipe_attn_out,
            .shader_flash_md = shader_flash_md,
            .pipe_flash_md = pipe_flash_md,
            .shader_flash_out = shader_flash_out,
            .pipe_flash_out = pipe_flash_out,
            .desc_pool = desc_pool,
            .desc_set = desc_set,
            .desc_set_tr = desc_set_tr,
        };
        const name_z = std.mem.sliceTo(&props.device_name, 0);
        self.device_name_len = @min(name_z.len, self.device_name.len);
        @memcpy(self.device_name[0..self.device_name_len], name_z[0..self.device_name_len]);
        if (coopTileCacheKey(&self.cache_key, props)) |k| self.cache_key_len = k.len;
        self.subgroup_size = native_subgroup;
        self.coop_pinned_subgroup = coop_sg orelse 0;
        self.coop_disabled_by_subgroup = coop_disabled_by_subgroup;

        // Screen the warp tiles the first time this device is seen. Skipped when the cache
        // already answers, when an env override has decided, in test builds (which create
        // contexts constantly), and on TP_COOP_AUTOTUNE=0 for anyone who would rather pay
        // the untuned cost than a one-off startup delay. Note the screen picks the tile,
        // then the RESULT is cached, so only the very first run on a machine pays it.
        const screened_before = cached_tiles.f16w != null or cached_tiles.i8 != null;
        const env_decided = getenv("TP_COOP_WARP_TILE") != null or getenv("TP_COOP_WARP_TILE_N") != null or
            getenv("TP_COOP_I8_TILE") != null or getenv("TP_COOP_I8_TILE_N") != null;
        const opted_out = !autotune_tiles or
            if (getenv("TP_COOP_AUTOTUNE")) |v| std.mem.eql(u8, std.mem.sliceTo(v, 0), "0") else false;
        if (!@import("builtin").is_test and !screened_before and !env_decided and !opted_out and
            (self.pipe_coop_f16w != .null_handle or self.pipe_coop_i8_sh != .null_handle))
        {
            self.screenCoopTiles(gpa);
        }
        self.verifyGemms();
        if (getenv("TP_VK_PROFILE") != null) profStart(self, props.limits.timestamp_period);
        return self;
    }

    pub fn deinit(self: *Context) void {
        _ = self.d.DeviceWaitIdle(self.device);
        if (prof) |pf| {
            self.profReport(pf);
            pf.totals.deinit(self.gpa);
            self.d.DestroyQueryPool(self.device, pf.pool, null);
            self.gpa.destroy(pf);
            prof = null;
        }
        {
            var it = self.deq_cache.iterator();
            while (it.next()) |e| self.freeDeviceBuffer(e.value_ptr.*);
            self.deq_cache.deinit(self.gpa);
        }
        inline for (host_keyed_fields) |f| @field(self, f).deinit(self, self.gpa);
        self.weight_groups.deinit(self.gpa);
        for (self.consts.items) |c| self.freeDeviceBuffer(c.db);
        self.consts.deinit(self.gpa);
        inline for (scratch_fields) |f| {
            const db = &@field(self, f);
            if (db.buf != .null_handle) self.freeDeviceBuffer(db.*);
        }
        inline for (host_scratch_fields) |f| self.destroyHostBuffer(&@field(self, f));
        self.d.DestroyDescriptorPool(self.device, self.batch_pool, null);
        self.gpa.free(self.batch_sets);
        self.gpa.free(self.batch_binds);
        self.set_slot.deinit(self.gpa);
        self.d.DestroyDescriptorPool(self.device, self.desc_pool, null);
        self.d.DestroyPipeline(self.device, self.pipe_f8, null);
        self.d.DestroyPipeline(self.device, self.pipe_f32, null);
        self.d.DestroyPipeline(self.device, self.pipe_tr_bf16, null);
        self.d.DestroyPipeline(self.device, self.pipe_tr_bf16w, null);
        self.d.DestroyPipeline(self.device, self.pipe_tr_bf16raw, null);
        self.d.DestroyPipeline(self.device, self.pipe_repack_q8_0, null);
        self.d.DestroyPipeline(self.device, self.pipe_repack_iq4_nl, null);
        self.d.DestroyPipeline(self.device, self.pipe_tr_f8, null);
        self.d.DestroyPipeline(self.device, self.pipe_tr_f32, null);
        self.savePipelineCache();
        for (self.pipes_e) |pp| self.d.DestroyPipeline(self.device, pp, null);
        self.d.DestroyPipelineCache(self.device, self.pipe_cache, null);
        if (self.pipe_cache_path) |p| self.gpa.free(p);
        if (self.pipe_coop != .null_handle) self.d.DestroyPipeline(self.device, self.pipe_coop, null);
        if (self.shader_coop != .null_handle) self.d.DestroyShaderModule(self.device, self.shader_coop, null);
        if (self.pipe_coop_i8 != .null_handle) self.d.DestroyPipeline(self.device, self.pipe_coop_i8, null);
        if (self.shader_coop_i8 != .null_handle) self.d.DestroyShaderModule(self.device, self.shader_coop_i8, null);
        if (self.pipe_coop_i8_sh != .null_handle) self.d.DestroyPipeline(self.device, self.pipe_coop_i8_sh, null);
        if (self.shader_coop_i8_sh != .null_handle) self.d.DestroyShaderModule(self.device, self.shader_coop_i8_sh, null);
        if (self.pipe_coop_i8_fs != .null_handle) self.d.DestroyPipeline(self.device, self.pipe_coop_i8_fs, null);
        if (self.shader_coop_i8_fs != .null_handle) self.d.DestroyShaderModule(self.device, self.shader_coop_i8_fs, null);
        if (self.pipe_coop_i8_fs16 != .null_handle) self.d.DestroyPipeline(self.device, self.pipe_coop_i8_fs16, null);
        if (self.shader_coop_i8_fs16 != .null_handle) self.d.DestroyShaderModule(self.device, self.shader_coop_i8_fs16, null);
        {
            var pit = self.i8_prep.valueIterator();
            while (pit.next()) |p| {
                self.d.DestroyPipeline(self.device, p.pipe, null);
                self.d.DestroyShaderModule(self.device, p.shader, null);
            }
            self.i8_prep.deinit(self.gpa);
        }
        for (self.pipe_wo_pack) |pp| if (pp != .null_handle) self.d.DestroyPipeline(self.device, pp, null);
        self.d.DestroyPipeline(self.device, self.pipe_add_rms, null);
        self.d.DestroyShaderModule(self.device, self.shader_add_rms, null);
        for (self.shader_wo_pack) |sh| if (sh != .null_handle) self.d.DestroyShaderModule(self.device, sh, null);
        if (self.pipe_coop_c16 != .null_handle) self.d.DestroyPipeline(self.device, self.pipe_coop_c16, null);
        if (self.shader_coop_c16 != .null_handle) self.d.DestroyShaderModule(self.device, self.shader_coop_c16, null);
        if (self.pipe_coop_f16w != .null_handle) self.d.DestroyPipeline(self.device, self.pipe_coop_f16w, null);
        if (self.shader_coop_f16w != .null_handle) self.d.DestroyShaderModule(self.device, self.shader_coop_f16w, null);
        if (self.pipe_coop_bf16w != .null_handle) self.d.DestroyPipeline(self.device, self.pipe_coop_bf16w, null);
        if (self.shader_coop_bf16w != .null_handle) self.d.DestroyShaderModule(self.device, self.shader_coop_bf16w, null);
        for (self.pipe_coop_q) |pq| if (pq != .null_handle) self.d.DestroyPipeline(self.device, pq, null);
        for (self.shader_coop_q) |sq| if (sq != .null_handle) self.d.DestroyShaderModule(self.device, sq, null);
        self.dropConvCoop();
        if (self.pipe_scores != .null_handle) self.d.DestroyPipeline(self.device, self.pipe_scores, null);
        if (self.shader_scores != .null_handle) self.d.DestroyShaderModule(self.device, self.shader_scores, null);
        if (self.pipe_scores_vae != .null_handle) self.d.DestroyPipeline(self.device, self.pipe_scores_vae, null);
        if (self.shader_scores_vae != .null_handle) self.d.DestroyShaderModule(self.device, self.shader_scores_vae, null);
        if (self.pipe_attn_out != .null_handle) self.d.DestroyPipeline(self.device, self.pipe_attn_out, null);
        if (self.shader_attn_out != .null_handle) self.d.DestroyShaderModule(self.device, self.shader_attn_out, null);
        if (self.pipe_flash_md != .null_handle) self.d.DestroyPipeline(self.device, self.pipe_flash_md, null);
        if (self.shader_flash_md != .null_handle) self.d.DestroyShaderModule(self.device, self.shader_flash_md, null);
        if (self.pipe_flash_out != .null_handle) self.d.DestroyPipeline(self.device, self.pipe_flash_out, null);
        if (self.shader_flash_out != .null_handle) self.d.DestroyShaderModule(self.device, self.shader_flash_out, null);
        self.d.DestroyPipelineLayout(self.device, self.pipeline_layout, null);
        self.d.DestroyPipelineLayout(self.device, self.pipeline_layout_tr, null);
        self.d.DestroyPipelineLayout(self.device, self.pipeline_layout_e, null);
        self.d.DestroyShaderModule(self.device, self.shader_f8, null);
        self.d.DestroyShaderModule(self.device, self.shader_f32, null);
        self.d.DestroyShaderModule(self.device, self.shader_tr, null);
        self.cuts_e.deinit(self.gpa);
        self.cuts_dual.deinit(self.gpa);
        self.gpa.free(self.spv_e);
        self.gpa.free(self.spv_dual);
        self.d.DestroyPipeline(self.device, self.pipe_ab, null);
        self.d.DestroyPipelineLayout(self.device, self.pipeline_layout_ab, null);
        self.d.DestroyShaderModule(self.device, self.shader_ab, null);
        self.d.DestroyDescriptorPool(self.device, self.pool_ab, null);
        self.d.DestroyDescriptorSetLayout(self.device, self.dsl_ab, null);
        self.d.DestroyDescriptorSetLayout(self.device, self.dsl, null);
        self.d.DestroyDescriptorSetLayout(self.device, self.dsl_tr, null);
        self.d.DestroyFence(self.device, self.fence, null);
        self.d.DestroyCommandPool(self.device, self.cmd_pool, null);
        self.d.DestroyDevice(self.device, null);
        self.d.DestroyInstance(self.instance, null);
        self.lib.close();
        const gpa = self.gpa;
        gpa.destroy(self);
    }

    pub fn deviceName(self: *const Context) []const u8 {
        return self.device_name[0..self.device_name_len];
    }

    /// Write a one-line summary of the cooperative-matrix (tensor-core) setup:
    /// whether coop GEMMs are active, and how the device's subgroup width was
    /// reconciled with the kernels'. Purely informational.
    pub fn writeCoopStatus(self: *const Context, w: *std.Io.Writer) !void {
        const coop_on = self.pipe_coop != .null_handle or self.pipe_coop_f16w != .null_handle or self.hasI8Gemm();
        if (coop_on and self.coop_pinned_subgroup != 0) {
            try w.print("coopmat: on (subgroup pinned to {d}, device native {d})\n", .{
                self.coop_pinned_subgroup, self.subgroup_size,
            });
        } else if (coop_on) {
            try w.print("coopmat: on (native subgroup {d})\n", .{self.subgroup_size});
        } else if (self.gemm_check_failed) {
            try w.print("coopmat: off (its GEMMs failed their known-answer checks on this device); register/f32 path\n", .{});
        } else if (self.coop_disabled_by_subgroup) {
            try w.print("coopmat: off (device subgroup {d} not pinnable to {d}); register/f32 fallback\n", .{
                self.subgroup_size, coopmat.subgroup_lanes,
            });
        } else {
            try w.print("coopmat: off (not supported by device); register/f32 path\n", .{});
        }
        try w.print("f16: rounding {s}, subnormals {s}\n", .{
            if (self.module_rules.float.rte16) "rte" else "driver default",
            if (self.module_rules.float.denorm16) "preserved" else "driver default",
        });
    }

    fn findMemoryType(self: *const Context, type_bits: u32, flags: u32) Error!u32 {
        for (0..self.mem_props.memory_type_count) |i| {
            const bit = @as(u32, 1) << @intCast(i);
            if (type_bits & bit != 0 and self.mem_props.memory_types[i].property_flags & flags == flags) {
                return @intCast(i);
            }
        }
        return error.NoSuitableDevice;
    }

    pub const CoopProbe = struct {
        /// The 16x16x16 product came back exact.
        correct: bool,
        /// The `SubgroupSize` the shader saw.
        lanes: u32,
    };

    /// Runs `coopmat.buildCoopProbe`: `subgroups` subgroups of `lanes` invocations,
    /// the width pinned through the pipeline or left to the driver, each multiplying a
    /// known A and B, from storage or through workgroup memory.
    /// Asks the device what a coop config's properties only claim. Needs a 16x16x16
    /// f16 config.
    pub fn coopProbe(self: *Context, lanes: u32, pin: bool, subgroups: u32, via_shared: bool, a_stride: u32, iters: u32, a_offset: u32, bitcast: bool) Error!CoopProbe {
        const gpa = self.gpa;
        var a: [256]f16 = undefined;
        var b: [256]f16 = undefined;
        for (0..16) |i| for (0..16) |k| {
            a[i * 16 + k] = @floatFromInt(@as(i32, @intCast((i + 2 * k) % 5)) - 2);
            b[i * 16 + k] = @floatFromInt(@as(i32, @intCast((3 * i + k) % 7)) - 3);
        };
        var bufs: [4]DeviceBuffer = undefined;
        var made: usize = 0;
        defer for (bufs[0..made]) |*db| self.tensorDestroy(db);
        for ([_]u64{ 512, 512, 1024 * subgroups, 1024 }, 0..) |size, i| {
            bufs[i] = try self.tensorCreate(size);
            made += 1;
        }
        try self.tensorUpload(bufs[0], std.mem.sliceAsBytes(&a));
        try self.tensorUpload(bufs[1], std.mem.sliceAsBytes(&b));

        const code = coopmat.buildCoopProbe(gpa, lanes, subgroups, via_shared, a_stride, iters, a_offset, bitcast) catch return error.OutOfMemory;
        defer gpa.free(code);
        const module = try createModule(gpa, &self.d, self.device, self.module_rules, "coop probe", code) orelse return error.KernelExceedsDevice;
        defer self.d.DestroyShaderModule(self.device, module, null);
        var pipe: vk.Pipeline = .null_handle;
        _ = try createCoopPipe(self.io, &self.d, self.device, .null_handle, false, module, self.pipeline_layout, if (pin) lanes else null, &pipe);
        defer self.d.DestroyPipeline(self.device, pipe, null);

        try self.opBegin();
        const set = self.bindViews(bufs);
        try self.bind(self.cmd, pipe);
        self.bindSet(self.pipeline_layout, set);
        self.dispatch(1, 1, 1);
        try self.opEnd();

        const c = try gpa.alloc(f32, 256 * subgroups);
        defer gpa.free(c);
        try self.tensorDownload(bufs[2], std.mem.sliceAsBytes(c));
        var d: [1]f32 = undefined;
        try self.tensorDownload(bufs[3], std.mem.sliceAsBytes(&d));
        var correct = true;
        for (0..subgroups) |sg| for (0..16) |i| for (0..16) |j| {
            var want: f32 = 0;
            for (0..16) |k| want += @as(f32, a[i * 16 + k]) * @as(f32, b[k * 16 + j]);
            if (c[sg * 256 + i * 16 + j] != want * @as(f32, @floatFromInt(iters))) correct = false;
        };
        return .{ .correct = correct, .lanes = @intFromFloat(d[0]) };
    }

    /// Every dispatch binds through here, so a pipeline the device lacks is an error,
    /// never a dispatch with nothing bound.
    fn bind(self: *Context, cb: vk.CommandBuffer, pipe: vk.Pipeline) Error!void {
        if (pipe == .null_handle) return error.KernelUnavailable;
        self.d.CmdBindPipeline(cb, .compute, pipe);
        if (cb == self.cmd) self.bound_pipe = pipe;
    }

    /// Bind `set` on `cmd`, remembering it for the next `dispatch`.
    fn bindSet(self: *Context, layout: vk.PipelineLayout, set: vk.DescriptorSet) void {
        var s = set;
        self.d.CmdBindDescriptorSets(self.cmd, .compute, layout, 0, 1, @ptrCast(&s), 0, null);
        self.bound_set = set;
    }

    /// Every dispatch on `cmd` goes through here: inside a batch it first records the
    /// barrier, if any, that what it touches needs.
    fn dispatch(self: *Context, x: u32, y: u32, z: u32) void {
        if (self.batching and !full_barriers and !self.no_barriers) self.orderDispatch();
        self.d.CmdDispatch(self.cmd, x, y, z);
        self.dispatch_use = self.use_counter;
    }

    fn bindsOf(self: *const Context, set: vk.DescriptorSet) ?[]const Bind {
        if (set == .null_handle) return null;
        if (set == self.desc_set_ab) return &self.ab_binds;
        const k = self.set_slot.get(set) orelse return null;
        return &self.batch_binds[k];
    }

    fn orderDispatch(self: *Context) void {
        const acc = hazard.registry.get(.{ .device = @backingInt(self.device), .handle = @backingInt(self.bound_pipe), .kind = .pipeline });
        const binds = self.bindsOf(self.bound_set);
        if (acc.untracked or binds == null) {
            // Unknown accesses: wait for everything before, and make the next wait.
            if (self.hazards.pending()) self.computeBarrier();
            self.hazards.poisoned = true;
            return;
        }
        var uses: [hazard.max_bindings]hazard.Use = undefined;
        var n: usize = 0;
        for (binds.?, 0..) |b, i| {
            const bit = @as(u8, 1) << @intCast(i);
            if (acc.used & bit == 0) continue;
            uses[n] = .{ .range = .{ .buf = @backingInt(b.buf), .lo = b.off }, .write = acc.written & bit != 0 };
            n += 1;
        }
        if (self.hazards.conflicts(uses[0..n])) {
            if (hazlog) self.logConflict(uses[0..n]);
            self.computeBarrier();
        }
        self.hazards.record(uses[0..n]);
    }

    /// DIAGNOSTIC (`TP_VK_HAZLOG`): count each conflict as one on the same offset of a
    /// buffer (a likely real dependency) or on another offset of it (possibly only
    /// the unknown extent).
    pub var hazlog = false;
    pub var stat_conflict_same: u64 = 0;
    pub var stat_conflict_other: u64 = 0;
    pub var stat_conflict_poison: u64 = 0;
    pub var stat_conflict_raw: u64 = 0;
    pub var stat_conflict_war: u64 = 0;
    pub var stat_conflict_waw: u64 = 0;

    fn logConflict(self: *const Context, uses: []const hazard.Use) void {
        const t = &self.hazards;
        if (t.poisoned) {
            stat_conflict_poison += 1;
            return;
        }
        // Read-after-write first: it is the one a reuse of scratch cannot remove.
        for (uses) |u| if (!u.write) for (t.writes[0..t.n_writes]) |r| if (r.buf == u.range.buf) {
            if (r.lo == u.range.lo) stat_conflict_same += 1 else stat_conflict_other += 1;
            stat_conflict_raw += 1;
            return;
        };
        for (uses) |u| {
            const lists = [2][]const hazard.Range{ t.writes[0..t.n_writes], if (u.write) t.reads[0..t.n_reads] else &.{} };
            for (lists, 0..) |l, k| for (l) |r| {
                if (r.buf != u.range.buf) continue;
                if (r.lo == u.range.lo) stat_conflict_same += 1 else stat_conflict_other += 1;
                if (k == 0) stat_conflict_waw += 1 else stat_conflict_war += 1;
                return;
            };
        }
    }

    /// Order every earlier dispatch's writes before every later dispatch.
    fn computeBarrier(self: *Context) void {
        const bar: vk.MemoryBarrier = .{
            .src_access_mask = vk.Access.shader_write,
            .dst_access_mask = vk.Access.shader_read | vk.Access.shader_write,
        };
        self.d.CmdPipelineBarrier(self.cmd, vk.PipelineStage.compute_shader, vk.PipelineStage.compute_shader, 0, 1, @ptrCast(&bar), 0, null, 0, null);
        self.hazards.clear();
        stat_barriers += 1;
    }

    /// Before a batch is submitted: what it wrote is ordered before anything a later
    /// submission records, compute or copy.
    fn closeHazards(self: *Context) void {
        if (full_barriers or self.no_barriers or !self.hazards.pending()) return;
        const bar: vk.MemoryBarrier = .{
            .src_access_mask = vk.Access.shader_write,
            .dst_access_mask = vk.Access.shader_read | vk.Access.shader_write | vk.Access.transfer_read | vk.Access.transfer_write,
        };
        self.d.CmdPipelineBarrier(self.cmd, vk.PipelineStage.compute_shader, vk.PipelineStage.compute_shader | vk.PipelineStage.transfer, 0, 1, @ptrCast(&bar), 0, null, 0, null);
        self.hazards.clear();
        stat_barriers += 1;
    }

    fn createBuffer(self: *Context, size: u64, usage: u32, mem_flags: u32) Error!DeviceBuffer {
        return self.createBufferAs(size, usage, mem_flags, false);
    }

    /// A device-local buffer for a weight upload, counted in `weight_bytes` from here
    /// on, so the staging and scratch its fill allocates read as working set and it
    /// does not.
    fn createWeightBuffer(self: *Context, size: u64) Error!DeviceBuffer {
        return self.createBufferAs(size, vk.BufferUsage.storage_buffer | vk.BufferUsage.transfer_dst, vk.MemoryProperty.device_local, true);
    }

    fn createBufferAs(self: *Context, size: u64, usage: u32, mem_flags: u32, weight: bool) Error!DeviceBuffer {
        while (true) {
            // An explicit --vram-budget is a CEILING, not a hint: refuse to go past
            // it and shed cached weights instead, the same degradation a physical
            // OOM gets below. Inert when no budget is set.
            if (self.budgetOvershoot(size) != 0) {
                if (self.reclaimRung(size, true)) continue;
                // The card is not full; the budget is what said no. Only weights
                // stream, so a budget under the activation working set cannot be
                // met at any streaming level.
                std.log.err(
                    "[vram] --vram-budget {d}MB refused a {d}MB allocation with {d}MB already held. " ++
                        "Activations cannot stream, so raise the budget or render smaller.",
                    .{ self.budget_override >> 20, size >> 20, self.device_used >> 20 },
                );
                return error.DeviceOutOfMemory;
            }
            if (self.createBufferRaw(size, usage, mem_flags)) |db_raw| {
                var db = db_raw;
                db.tag = self.mem_tag;
                db.weight = weight;
                self.device_used += size;
                self.device_used_peak = @max(self.device_used_peak, self.device_used);
                self.max_alloc_bytes = @max(self.max_alloc_bytes, size);
                if (self.track_tags) self.mem_tag_used[@backingInt(self.mem_tag)] += size;
                if (weight) self.weight_bytes += size;
                weight_pin.noteWorkingSet(self);
                return db;
            } else |err| {
                if (err != error.DeviceOutOfMemory) return err;
                if (!self.reclaimRung(size, false)) return err;
            }
        }
    }

    /// One rung of the reclaim ladder, cheapest first; true when it freed something
    /// and the caller should retry. Both refusals degrade to streaming the unpinned
    /// weights first. Past those, another context freeing memory cannot raise our
    /// budget, so a budget refusal demotes pins; a physical OOM asks the other
    /// context first and demotes only when that came up empty.
    fn reclaimRung(self: *Context, size: u64, budget_bound: bool) bool {
        if (self.evictOneWeight(false)) return true;
        if (!budget_bound and self.requestForeignRoom(size) != 0) return true;
        return self.evictOneWeight(true);
    }

    fn createBufferRaw(self: *Context, size: u64, usage: u32, mem_flags: u32) Error!DeviceBuffer {
        var buf: vk.Buffer = .null_handle;
        try check(self.d.CreateBuffer(self.device, &.{ .size = size, .usage = usage }, null, &buf));
        errdefer self.d.DestroyBuffer(self.device, buf, null);
        var reqs: vk.MemoryRequirements = undefined;
        self.d.GetBufferMemoryRequirements(self.device, buf, &reqs);
        var mem: vk.DeviceMemory = .null_handle;
        const r = self.d.AllocateMemory(self.device, &.{
            .allocation_size = reqs.size,
            .memory_type_index = try self.findMemoryType(reqs.memory_type_bits, mem_flags),
        }, null, &mem);
        if (r == .error_out_of_device_memory) return error.DeviceOutOfMemory;
        try check(r);
        errdefer self.d.FreeMemory(self.device, mem, null);
        try check(self.d.BindBufferMemory(self.device, buf, mem, 0));
        return .{ .buf = buf, .mem = mem, .size = size };
    }

    /// Wait until the device has finished everything submitted, so a buffer it may
    /// still be reading can be destroyed.
    pub fn waitIdle(self: *Context) void {
        _ = self.d.DeviceWaitIdle(self.device);
    }

    /// Central device-buffer free, keeps `device_used` honest. All
    /// DeviceBuffer teardown must route through here.
    fn freeDeviceBuffer(self: *Context, db: DeviceBuffer) void {
        self.d.DestroyBuffer(self.device, db.buf, null);
        self.d.FreeMemory(self.device, db.mem, null);
        self.device_used -|= db.size;
        if (db.weight) self.weight_bytes -|= db.size;
        if (self.track_tags) self.mem_tag_used[@backingInt(db.tag)] -|= db.size;
    }

    /// Enable MEASURED per-component device-memory attribution (VRAM meter).
    pub fn enableMemTags(self: *Context) void {
        self.track_tags = true;
    }

    /// Attribution for an LLM, as the CUDA backend's: the standing tag is `lm_act`,
    /// and the weight cache, the KV and the dequant staging name themselves. What the
    /// context already holds is seeded into `other`, since a free decrements a tag
    /// whether tagging was on at the allocation or not. Before the model allocates.
    pub fn enableLlmMemTags(self: *Context) void {
        self.track_tags = true;
        self.weight_tag = .lm_weights;
        self.mem_tag_used[@backingInt(MemTag.other)] = self.device_used;
        self.mem_tag = .lm_act;
    }

    /// Switch the standing tag to `tag` on an LLM context, returning the one to
    /// restore with `setMemTag`; a no-op on any other context.
    pub fn llmTag(self: *Context, tag: MemTag) MemTag {
        const prev = self.mem_tag;
        if (self.weight_tag != null) self.mem_tag = tag;
        return prev;
    }

    fn retag(self: *Context, db: *DeviceBuffer, tag: MemTag) void {
        if (self.track_tags) {
            self.mem_tag_used[@backingInt(db.tag)] -|= db.size;
            self.mem_tag_used[@backingInt(tag)] += db.size;
        }
        db.tag = tag;
    }

    fn cacheWeight(self: *Context, key: WeightKey, uploaded: DeviceBuffer, pin_bytes: u64) Error!void {
        var db = uploaded;
        if (self.weight_tag) |t| self.retag(&db, t);
        self.noise_id_next +%= 1;
        self.weight_upload_bytes += db.size;
        self.max_weight_bytes = @max(self.max_weight_bytes, db.size);
        try self.weights.put(self.gpa, key, key.bytes(), .{ .db = db, .last_use = self.use_counter, .pinned = weight_pin.claim(self, pin_bytes), .noise_id = self.noise_id_next });
    }

    /// `ensureDeviceBuffer` for a dequant staging buffer, attributed as one on an LLM.
    fn ensureStaging(self: *Context, db: *DeviceBuffer, size: u64) Error!void {
        try self.ensureDeviceBuffer(db, size);
        if (self.weight_tag != null and db.tag != .lm_dequant) self.retag(db, .lm_dequant);
    }

    /// Free resident weights so the footprint fits `budget` (GUI VRAM limit
    /// lowered while idle). Coarse: if over budget, drop the whole weight cache;
    /// the next generation re-uploads what fits. Caller ensures no work is in
    /// flight (DeviceWaitIdle inside evictWeights).
    pub fn trimToBudget(self: *Context, budget: u64) void {
        if (self.device_used <= budget) return;
        self.evictWeights();
    }
    /// Set the tag applied to subsequent device allocations (pipeline brackets
    /// each phase). Only meaningful when `track_tags` is on.
    pub fn setMemTag(self: *Context, tag: MemTag) void {
        self.mem_tag = tag;
    }
    /// Live device bytes attributed to `tag` (0 unless tagging is active).
    pub fn memTagUsed(self: *const Context, tag: MemTag) u64 {
        return self.mem_tag_used[@backingInt(tag)];
    }

    fn destroyHostBuffer(self: *Context, hb: *HostBuffer) void {
        if (hb.buf == .null_handle) return;
        if (hb.mapped != null) self.d.UnmapMemory(self.device, hb.mem);
        self.d.DestroyBuffer(self.device, hb.buf, null);
        self.d.FreeMemory(self.device, hb.mem, null);
        self.device_used -|= hb.size;
        hb.* = .{};
    }

    /// Grow-on-demand mapped host-visible storage buffer.
    fn ensureHostBuffer(self: *Context, hb: *HostBuffer, size: u64) Error![*]u8 {
        return self.ensureHostBufferAs(hb, size, false);
    }

    /// `ensureHostBuffer` for a buffer the host READS: host-cached memory where the
    /// device has it. The uncached kind every write goes through reads at a fraction
    /// of a GB/s on the CPU side (a 12.6 MB download took 23 ms on NVIDIA).
    fn ensureReadBuffer(self: *Context, hb: *HostBuffer, size: u64) Error![*]u8 {
        return self.ensureHostBufferAs(hb, size, true);
    }

    fn ensureHostBufferAs(self: *Context, hb: *HostBuffer, size: u64, cached: bool) Error![*]u8 {
        if (hb.size >= size) return hb.mapped.?;
        self.destroyHostBuffer(hb);
        const alloc_size = std.math.ceilPowerOfTwo(u64, @max(size, 1 << 16)) catch return error.OutOfMemory;
        const usage = vk.BufferUsage.storage_buffer | vk.BufferUsage.transfer_src | vk.BufferUsage.transfer_dst;
        const coherent = vk.MemoryProperty.host_visible | vk.MemoryProperty.host_coherent;
        const db = (if (cached) self.createBuffer(alloc_size, usage, coherent | vk.MemoryProperty.host_cached) catch |err| switch (err) {
            error.NoSuitableDevice => null,
            else => return err,
        } else null) orelse try self.createBuffer(alloc_size, usage, coherent);
        var mapped: ?*anyopaque = null;
        try check(self.d.MapMemory(self.device, db.mem, 0, vk.WHOLE_SIZE, 0, &mapped));
        hb.* = .{ .buf = db.buf, .mem = db.mem, .size = alloc_size, .mapped = @ptrCast(mapped.?) };
        return hb.mapped.?;
    }

    /// How a cached weight is laid out. One tensor may be cached in several, because two
    /// routes may read it differently (an LLM weight decodes through the GEMV layout and
    /// prefills through the coop one), so the layout is part of the key; a pointer alone
    /// would serve one route the other's copy.
    const WeightLayout = enum(u8) { kmajor, raw, f16_from_f32, bf16_coop, f16_from_bf16, bf16_from_f32, f16_from_conv, bf16_from_conv, f32_from_16, f32_from_conv, f16_from_dense, bf16_from_dense };

    /// The length is part of it: a row slice starts at its whole weight's address.
    /// `src` is the format a decode read, for a key whose layout does not imply it: the
    /// same address freed and refilled with another format must not hit.
    const WeightKey = struct {
        ptr: usize,
        len: usize,
        layout: WeightLayout,
        src: u8 = 0,

        /// The host bytes the key was made from.
        fn bytes(k: WeightKey) []const u8 {
            return @as([*]const u8, @ptrFromInt(k.ptr))[0..k.len];
        }

        fn addr(k: WeightKey) usize {
            return k.ptr;
        }
    };

    /// The cached entry under `key`, its host bytes checked against the upload.
    fn hitWeight(self: *Context, key: WeightKey) ?*WeightEntry {
        return self.weights.get(key, key.bytes(), "vulkan weight cache");
    }

    fn releaseWeight(self: *Context, _: WeightKey, e: *WeightEntry) void {
        if (e.pinned) self.pinned_bytes -|= e.db.size;
        self.freeDeviceBuffer(e.db);
    }

    const WeightGroup = struct { ptr: usize, len: usize };

    /// Record `group` as one weight group (`weight_groups`); its buffer uploads on first
    /// use like any weight, and comes back the same way if the cache evicts it.
    pub fn registerWeightGroup(self: *Context, group: []const u8) Error!void {
        const g: WeightGroup = .{ .ptr = @intFromPtr(group.ptr), .len = group.len };
        var at: usize = 0;
        while (at < self.weight_groups.items.len and self.weight_groups.items[at].ptr < g.ptr) at += 1;
        if (at < self.weight_groups.items.len and self.weight_groups.items[at].ptr == g.ptr) {
            self.weight_groups.items[at].len = @max(self.weight_groups.items[at].len, g.len);
            return;
        }
        self.weight_groups.insert(self.gpa, at, g) catch return error.OutOfMemory;
    }

    /// Upload a registered group now.
    pub fn warmWeightGroup(self: *Context, group: []const u8) Error!void {
        _ = try self.weightBufferRaw(group);
    }

    fn groupOf(self: *const Context, bytes: []const u8) ?WeightGroup {
        const p = @intFromPtr(bytes.ptr);
        var lo: usize = 0;
        var hi: usize = self.weight_groups.items.len;
        while (lo < hi) {
            const mid = (lo + hi) / 2;
            if (self.weight_groups.items[mid].ptr <= p) lo = mid + 1 else hi = mid;
        }
        if (lo == 0) return null;
        const g = self.weight_groups.items[lo - 1];
        return if (p + bytes.len <= g.ptr + g.len) g else null;
    }

    /// The raw-layout device copy of `bytes`: a view of its group's buffer where it lies
    /// in a registered group at a bindable offset, else its own buffer.
    fn weightRaw(self: *Context, bytes: []const u8) Error!DeviceBuffer {
        if (self.groupOf(bytes)) |g| {
            const off = @intFromPtr(bytes.ptr) - g.ptr;
            if (off % self.storage_align == 0) {
                const whole = @as([*]const u8, @ptrFromInt(g.ptr))[0..g.len];
                return .{ .buf = try self.weightBufferRaw(whole), .mem = .null_handle, .size = bytes.len, .off = off };
            }
        }
        return .{ .buf = try self.weightBufferRaw(bytes), .mem = .null_handle, .size = 0 };
    }

    fn weightKey(bytes: anytype, layout: WeightLayout) WeightKey {
        return .{ .ptr = @intFromPtr(bytes.ptr), .len = std.mem.sliceAsBytes(bytes).len, .layout = layout };
    }

    /// Device-local weight buffer in the transposed k-major layout
    /// (element (k, col) at k * w_stride + col, w_stride = align(rows, tile_n)),
    /// uploaded once and cached by host pointer. The raw bytes are DMA'd as-is
    /// and transposed on the GPU (kernels/transpose.zig), no CPU-side work
    /// beyond the staging memcpy.
    fn weightBuffer(self: *Context, bytes: []const u8, esize: u64, rows: usize, cols: usize) Error!vk.Buffer {
        return self.weightBufferAs(weightKey(bytes, .kmajor), bytes, esize, rows, cols);
    }

    /// A 16-bit (f16 or bf16) weight widened to f32 on the host once, in `weightBuffer`'s
    /// layout for the f32 GEMM, cached under the source weight's own address: what a
    /// device with no 16-bit GEMM runs one on.
    fn weightBufferWidened(self: *Context, bytes: []const u8, dt: tp_core.dtype.DType, rows: usize, cols: usize) Error!vk.Buffer {
        var key = weightKey(bytes, .f32_from_16);
        key.src = @backingInt(dt);
        if (self.hitWeight(key)) |e| {
            self.use_counter += 1;
            e.last_use = self.use_counter;
            return e.db.buf;
        }
        const wide = transient.alloc(f32, rows * cols) catch return error.OutOfMemory;
        defer transient.free(wide);
        switch (dt) {
            .f16 => tp_core.dtype.f16ToF32Row(bytes[0 .. wide.len * 2], wide, 1.0),
            .bf16 => tp_core.dtype.bf16ToF32Row(bytes[0 .. wide.len * 2], wide, 1.0),
            else => return error.UnsupportedDType,
        }
        return self.weightBufferAs(key, std.mem.sliceAsBytes(wide), 4, rows, cols);
    }

    /// `weightBuffer` under a key the caller chose, for a weight uploaded from a copy.
    fn weightBufferAs(self: *Context, key: WeightKey, bytes: []const u8, esize: u64, rows: usize, cols: usize) Error!vk.Buffer {
        self.use_counter += 1;
        if (self.hitWeight(key)) |e| {
            e.last_use = self.use_counter;
            return e.db.buf;
        }

        const stride = std.mem.alignForward(u64, rows, tile_n);
        const total = stride * cols * esize;
        self.reserveForWeights(total);
        const db = try self.createWeightBuffer(total);
        errdefer self.freeDeviceBuffer(db);

        // Raw upload (chunked through staging), then transpose device-side.
        // Runs on the immediate command buffer: a batch recording on `cmd`
        // (which submits later) never touches this brand-new buffer.
        const cb = self.nowCmd();
        const raw_size = std.mem.alignForward(u64, bytes.len, 4);
        try self.ensureDeviceBuffer(&self.raw_dev, raw_size);
        const chunk: u64 = 256 << 20;
        const mapped = try self.ensureHostBuffer(&self.staging, @min(raw_size, chunk));
        var off: u64 = 0;
        while (off < bytes.len) {
            const n: u64 = @min(chunk, bytes.len - off);
            self.copyWeight(mapped[0..@intCast(n)], bytes[@intCast(off)..][0..@intCast(n)]);
            try self.beginCmdBuf(cb);
            const region: vk.BufferCopy = .{ .src_offset = 0, .dst_offset = off, .size = n };
            self.d.CmdCopyBuffer(cb, self.staging.buf, self.raw_dev.buf, 1, @ptrCast(&region));
            try self.submitAndWaitBuf(cb);
            off += n;
        }

        // Transpose dispatch: raw_dev -> db.
        {
            const buf_infos = [2]vk.DescriptorBufferInfo{
                .{ .buffer = self.raw_dev.buf },
                .{ .buffer = db.buf },
            };
            var writes: [2]vk.WriteDescriptorSet = undefined;
            for (&writes, 0..) |*wr, i| {
                wr.* = .{
                    .dst_set = self.desc_set_tr,
                    .dst_binding = @intCast(i),
                    .dst_array_element = 0,
                    .descriptor_count = 1,
                    .descriptor_type = .storage_buffer,
                    .p_image_info = null,
                    .p_buffer_info = @ptrCast(&buf_infos[i]),
                    .p_texel_buffer_view = null,
                };
            }
            self.d.UpdateDescriptorSets(self.device, writes.len, &writes, 0, null);

            const push: TransposePush = .{
                .rows = @intCast(rows),
                .cols = @intCast(cols),
                .stride = @intCast(stride),
            };
            // f8: one u32 (4 cols) per invocation in x; bf16: 2 cols; f32: 1.
            const x_items: u64 = switch (esize) {
                1 => stride / 4,
                2 => stride / 2,
                else => stride,
            };
            const tr_pipe = switch (esize) {
                1 => self.pipe_tr_f8,
                2 => self.pipe_tr_bf16,
                else => self.pipe_tr_f32,
            };
            try self.beginCmdBuf(cb);
            try self.bind(cb, tr_pipe);
            self.d.CmdBindDescriptorSets(cb, .compute, self.pipeline_layout_tr, 0, 1, @ptrCast(&self.desc_set_tr), 0, null);
            self.d.CmdPushConstants(cb, self.pipeline_layout_tr, vk.ShaderStage.compute, 0, @sizeOf(TransposePush), &push);
            self.d.CmdDispatch(
                cb,
                @intCast(std.math.divCeil(u64, x_items, tr_wg_x) catch unreachable),
                @intCast(std.math.divCeil(usize, cols, tr_wg_y) catch unreachable),
                1,
            );
            const to_shader: vk.BufferMemoryBarrier = .{
                .src_access_mask = vk.Access.shader_write,
                .dst_access_mask = vk.Access.shader_read,
                .buffer = db.buf,
                .offset = 0,
                .size = vk.WHOLE_SIZE,
            };
            self.d.CmdPipelineBarrier(cb, vk.PipelineStage.compute_shader, vk.PipelineStage.compute_shader, 0, 0, null, 1, @ptrCast(&to_shader), 0, null);
            try self.submitAndWaitBuf(cb);
        }

        try self.cacheWeight(key, db, total);
        return db.buf;
    }

    /// Like weightBuffer, but uploads the bytes VERBATIM (no k-major transpose)
    /// for GGUF block-quant weights whose row-major block layout the quant
    /// GEMV kernels read directly. Cached by host pointer, same residency.
    fn weightBufferRaw(self: *Context, bytes: []const u8) Error!vk.Buffer {
        const key = weightKey(bytes, .raw);
        self.use_counter += 1;
        if (self.hitWeight(key)) |e| {
            e.last_use = self.use_counter;
            return e.db.buf;
        }
        const total = std.mem.alignForward(u64, bytes.len, 4);
        self.reserveForWeights(total);
        const db = try self.createWeightBuffer(total);
        errdefer self.freeDeviceBuffer(db);
        const cb = self.nowCmd();
        const chunk: u64 = 256 << 20;
        const mapped = try self.ensureHostBuffer(&self.staging, @min(total, chunk));
        var off: u64 = 0;
        while (off < bytes.len) {
            const n: u64 = @min(chunk, bytes.len - off);
            self.copyWeight(mapped[0..@intCast(n)], bytes[@intCast(off)..][0..@intCast(n)]);
            try self.beginCmdBuf(cb);
            const region: vk.BufferCopy = .{ .src_offset = 0, .dst_offset = off, .size = n };
            self.d.CmdCopyBuffer(cb, self.staging.buf, db.buf, 1, @ptrCast(&region));
            try self.submitAndWaitBuf(cb);
            off += n;
        }
        try self.cacheWeight(key, db, total);
        return db.buf;
    }

    /// Bytes one repacked (int8-interleaved dp4a) weight occupies: per 32-row
    /// group, `nblk` blocks × (8 quad-u32 + 32 f32 scales) = nblk*288 u32.
    fn repackedBytes(rows: usize, cols: usize) usize {
        const ngrp = (rows + 31) / 32;
        const nblk = cols / 32;
        return ngrp * nblk * 288 * 4;
    }

    /// Grow-on-demand device-local storage buffer.
    pub fn ensureDeviceBuffer(self: *Context, db: *DeviceBuffer, size: u64) Error!void {
        std.debug.assert(db.off == 0);
        if (db.size >= size) return;
        const dt = db.dt;
        defer db.dt = dt;
        if (db.buf != .null_handle) {
            // Recorded-but-unsubmitted dispatches may still reference the
            // old buffer; submit them before destroying it.
            if (self.batching) try self.flushBatch();
            self.freeDeviceBuffer(db.*);
            db.* = .none;
        }
        // Grow with slack to avoid realloc churn, but don't power-of-two
        // round large buffers: a 722 MB activation plane would jump to
        // 1 GiB, wasting ~40% of VRAM per buffer, invisible on an empty
        // card, fatal when another process holds most of it. Pow2 stays for
        // small buffers (cheap, avoids churn); large ones round to 8 MiB.
        const min_sz = @max(size, 1 << 16);
        const alloc_size = if (min_sz <= (8 << 20))
            std.math.ceilPowerOfTwo(u64, min_sz) catch return error.OutOfMemory
        else
            std.mem.alignForward(u64, min_sz, 8 << 20);
        db.* = try self.createBuffer(
            alloc_size,
            vk.BufferUsage.storage_buffer | vk.BufferUsage.transfer_src | vk.BufferUsage.transfer_dst,
            vk.MemoryProperty.device_local,
        );
    }

    // --- device-resident API (GPU-resident DiT forward) ---------------------

    pub fn tensorCreate(self: *Context, size: u64) Error!DeviceBuffer {
        return self.createBuffer(
            size,
            vk.BufferUsage.storage_buffer | vk.BufferUsage.transfer_src | vk.BufferUsage.transfer_dst,
            vk.MemoryProperty.device_local,
        );
    }

    pub fn tensorDestroy(self: *Context, db: *DeviceBuffer) void {
        if (db.buf == .null_handle) return;
        std.debug.assert(db.off == 0 and db.mem != .null_handle);
        self.freeDeviceBuffer(db.*);
        db.* = .none;
    }

    pub fn tensorUpload(self: *Context, db: DeviceBuffer, bytes: []const u8) Error!void {
        return self.tensorUploadAt(db, 0, bytes);
    }

    pub fn tensorUploadAt(self: *Context, db: DeviceBuffer, dst_off: u64, bytes: []const u8) Error!void {
        // The target may be written by already-recorded ops; order them first.
        if (self.batching) try self.flushBatch();
        const cb = self.nowCmd();
        const chunk: u64 = 256 << 20;
        const mapped = try self.ensureHostBuffer(&self.staging, @min(@as(u64, bytes.len), chunk));
        var off: u64 = 0;
        while (off < bytes.len) {
            const n: u64 = @min(chunk, bytes.len - off);
            @memcpy(mapped[0..@intCast(n)], bytes[@intCast(off)..][0..@intCast(n)]);
            try self.beginCmdBuf(cb);
            const region: vk.BufferCopy = .{ .src_offset = 0, .dst_offset = db.off + dst_off + off, .size = n };
            self.d.CmdCopyBuffer(cb, self.staging.buf, db.buf, 1, @ptrCast(&region));
            try self.submitAndWaitBuf(cb);
            off += n;
        }
    }

    /// `tensorUploadAt` that waits for nothing inside a batch: `bytes` go to a host ring
    /// and the copy is recorded in the batch between full barriers, so every op before it
    /// is done with `db` and every op after it reads the new bytes.
    pub fn uploadRecorded(self: *Context, db: DeviceBuffer, dst_off: u64, bytes: []const u8) Error!void {
        if (!self.batching) return self.tensorUploadAt(db, dst_off, bytes);
        const n: u64 = bytes.len;
        var at = std.mem.alignForward(u64, self.batch_up_off, 16);
        if (at + n > self.batch_up.size) {
            // Growing frees a buffer the recording may still copy from.
            if (self.batch_up_off != 0) try self.flushBatch();
            _ = try self.ensureHostBuffer(&self.batch_up, n);
            at = 0;
        }
        @memcpy(self.batch_up.mapped.?[@intCast(at)..][0..@intCast(n)], bytes);
        self.batch_up_off = at + n;
        const before: vk.MemoryBarrier = .{
            .src_access_mask = vk.Access.shader_write,
            .dst_access_mask = vk.Access.shader_read | vk.Access.shader_write | vk.Access.transfer_write,
        };
        self.d.CmdPipelineBarrier(self.cmd, vk.PipelineStage.compute_shader, vk.PipelineStage.compute_shader | vk.PipelineStage.transfer, 0, 1, @ptrCast(&before), 0, null, 0, null);
        const region: vk.BufferCopy = .{ .src_offset = at, .dst_offset = db.off + dst_off, .size = n };
        self.d.CmdCopyBuffer(self.cmd, self.batch_up.buf, db.buf, 1, @ptrCast(&region));
        const after: vk.MemoryBarrier = .{
            .src_access_mask = vk.Access.transfer_write,
            .dst_access_mask = vk.Access.shader_read | vk.Access.shader_write,
        };
        self.d.CmdPipelineBarrier(self.cmd, vk.PipelineStage.transfer, vk.PipelineStage.compute_shader, 0, 1, @ptrCast(&after), 0, null, 0, null);
        self.hazards.clear();
        stat_barriers += 2;
    }

    pub const Download = struct { db: DeviceBuffer, off: u64 = 0, out: []u8 };

    /// Several downloads for one wait: inside a batch the copies are recorded after its
    /// work, so the one submission runs both.
    pub fn downloadMany(self: *Context, parts: []const Download) Error!void {
        if (!self.batching) {
            for (parts) |p| try self.tensorDownloadAt(p.db, p.off, p.out);
            return;
        }
        var total: u64 = 0;
        for (parts) |p| total += std.mem.alignForward(u64, p.out.len, 16);
        const mapped = try self.ensureReadBuffer(&self.batch_down, total);
        const before: vk.MemoryBarrier = .{ .src_access_mask = vk.Access.shader_write, .dst_access_mask = vk.Access.transfer_read };
        self.d.CmdPipelineBarrier(self.cmd, vk.PipelineStage.compute_shader, vk.PipelineStage.transfer, 0, 1, @ptrCast(&before), 0, null, 0, null);
        var at: u64 = 0;
        for (parts) |p| {
            const region: vk.BufferCopy = .{ .src_offset = p.db.off + p.off, .dst_offset = at, .size = p.out.len };
            self.d.CmdCopyBuffer(self.cmd, p.db.buf, self.batch_down.buf, 1, @ptrCast(&region));
            at += std.mem.alignForward(u64, p.out.len, 16);
        }
        const to_host: vk.MemoryBarrier = .{ .src_access_mask = vk.Access.transfer_write, .dst_access_mask = vk.Access.host_read };
        self.d.CmdPipelineBarrier(self.cmd, vk.PipelineStage.transfer, vk.PipelineStage.host, 0, 1, @ptrCast(&to_host), 0, null, 0, null);
        stat_barriers += 2;
        try self.flushBatch();
        at = 0;
        for (parts) |p| {
            @memcpy(p.out, mapped[@intCast(at)..][0..p.out.len]);
            at += std.mem.alignForward(u64, p.out.len, 16);
        }
    }

    /// Whether the first `n` elements of `db` are all finite, at its `dt`: one pass and a
    /// 4-byte download. A 16-bit activation stream overflows to inf; a row the output
    /// never reads (a text token in a joint stream) can hold one while the output looks
    /// fine, so a forward on one checks its residual too.
    pub fn allFinite(self: *Context, db: DeviceBuffer, n: usize) Error!bool {
        try self.ensureDeviceBuffer(&self.finite_flag, 4);
        const zero: u32 = 0;
        try self.tensorUpload(self.finite_flag, std.mem.asBytes(&zero));
        try self.opElt(eltAt("flag_nonfinite", db.dt), db, null, null, self.finite_flag, .{ .u0 = @intCast(n) }, n, 1, 1);
        var flag: u32 = 0;
        try self.tensorDownloadAt(self.finite_flag, 0, std.mem.asBytes(&flag));
        return flag == 0;
    }

    /// `host.len` elements of `db` from element `elem_off`, widened to f32 from its `dt`.
    pub fn downloadF32At(self: *Context, db: DeviceBuffer, elem_off: usize, host: []f32) Error!void {
        const gpa = self.gpa;
        if (db.dt == .f32) return self.tensorDownloadAt(db, elem_off * 4, std.mem.sliceAsBytes(host));
        const bits = gpa.alloc(u16, host.len) catch return error.OutOfMemory;
        defer gpa.free(bits);
        try self.tensorDownloadAt(db, elem_off * 2, std.mem.sliceAsBytes(bits));
        for (host, bits) |*h, r| h.* = switch (db.dt) {
            .f16 => @as(f16, @bitCast(r)),
            .bf16 => @bitCast(@as(u32, r) << 16),
            .f32 => unreachable,
        };
    }

    pub fn tensorDownload(self: *Context, db: DeviceBuffer, out: []u8) Error!void {
        return self.tensorDownloadAt(db, 0, out);
    }

    /// Synchronous device-to-device copy (used to reseed per-step buffers
    /// from cached uploads without a host round trip). Runs on the immediate
    /// command buffer; call before beginBatch or after a flush.
    pub fn tensorCopy(self: *Context, dst: DeviceBuffer, dst_off: u64, src: DeviceBuffer, src_off: u64, size: u64) Error!void {
        if (self.batching) try self.flushBatch();
        const cb = self.nowCmd();
        try self.beginCmdBuf(cb);
        const region: vk.BufferCopy = .{ .src_offset = src.off + src_off, .dst_offset = dst.off + dst_off, .size = size };
        self.d.CmdCopyBuffer(cb, src.buf, dst.buf, 1, @ptrCast(&region));
        try self.submitAndWaitBuf(cb);
    }

    pub fn tensorDownloadAt(self: *Context, db: DeviceBuffer, src_off: u64, out: []u8) Error!void {
        // Recorded-but-unsubmitted ops may produce the data being read.
        if (self.batching) try self.flushBatch();
        const cb = self.nowCmd();
        const chunk: u64 = 256 << 20;
        const mapped = try self.ensureReadBuffer(&self.readback, @min(@as(u64, out.len), chunk));
        var off: u64 = 0;
        while (off < out.len) {
            const n: u64 = @min(chunk, out.len - off);
            try self.beginCmdBuf(cb);
            const region: vk.BufferCopy = .{ .src_offset = db.off + src_off + off, .dst_offset = 0, .size = n };
            self.d.CmdCopyBuffer(cb, db.buf, self.readback.buf, 1, @ptrCast(&region));
            const to_host: vk.BufferMemoryBarrier = .{
                .src_access_mask = vk.Access.transfer_write,
                .dst_access_mask = vk.Access.host_read,
                .buffer = self.readback.buf,
                .offset = 0,
                .size = vk.WHOLE_SIZE,
            };
            self.d.CmdPipelineBarrier(cb, vk.PipelineStage.transfer, vk.PipelineStage.host, 0, 0, null, 1, @ptrCast(&to_host), 0, null);
            try self.submitAndWaitBuf(cb);
            @memcpy(out[@intCast(off)..][0..@intCast(n)], mapped[0..@intCast(n)]);
            off += n;
        }
    }

    /// Small cached device upload (biases, norm weights, modulation vectors
    /// that are stable per model), keyed by host pointer. The bytes must live, unchanged,
    /// until the cache drops them: an owner that frees them calls `evictWeightRange` first.
    pub fn smallBuffer(self: *Context, bytes: []const u8) Error!vk.Buffer {
        const key = @intFromPtr(bytes.ptr);
        if (self.small_bufs.get(key, bytes, "vulkan smallBuffer")) |e| {
            if (e.db.size >= bytes.len) return e.db.buf;
            // The same pointer cached first at a shorter length (a row range of a
            // scale vector): re-upload at this one rather than serve a short buffer.
            self.idleForFree();
            _ = self.small_bufs.remove(self, key);
        }
        const db = try self.tensorCreate(std.mem.alignForward(u64, bytes.len, 4));
        errdefer {
            var mut = db;
            self.tensorDestroy(&mut);
        }
        try self.tensorUpload(db, bytes);
        try self.small_bufs.put(self.gpa, key, bytes, .{ .db = db });
        self.weight_upload_bytes += db.size;
        return db.buf;
    }

    /// The device copy of `bytes`, a table in the binary's static data (comptime or a
    /// global), which no model owns and the weight caches refuse. Uploaded on first use
    /// and counted with the scratch, so `releaseScratchGrown` frees one a forward made.
    pub fn constBuffer(self: *Context, bytes: []const u8) Error!vk.Buffer {
        const key = @intFromPtr(bytes.ptr);
        for (self.consts.items) |c| if (c.key == key and c.db.size >= bytes.len) return c.db.buf;
        if (std.debug.runtime_safety and static_data.supported) std.debug.assert(static_data.contains(bytes));
        try self.consts.ensureUnusedCapacity(self.gpa, 1);
        const db = try self.tensorCreate(std.mem.alignForward(u64, bytes.len, 4));
        errdefer {
            var mut = db;
            self.tensorDestroy(&mut);
        }
        try self.tensorUpload(db, bytes);
        self.consts.appendAssumeCapacity(.{ .key = key, .db = db });
        return db.buf;
    }

    fn dummyBuf(self: *Context) Error!vk.Buffer {
        if (self.dummy.buf == .null_handle) {
            self.dummy = try self.tensorCreate(16);
        }
        return self.dummy.buf;
    }

    /// Write the op's four buffers into a descriptor set and return it: the
    /// shared set outside a batch, the next ring set inside one (callers
    /// must opBegin() first, which guarantees ring capacity).
    /// `bytes` of `db` from byte `off`, as a buffer of its own: what a forward written
    /// for pointer-addressed buffers slices with. The descriptor offset must meet the
    /// device's storage alignment.
    pub fn view(self: *const Context, db: DeviceBuffer, off: u64, bytes: u64) Error!DeviceBuffer {
        std.debug.assert(db.size == 0 or off + bytes <= db.size);
        const at = db.off + off;
        if (at % self.storage_align != 0) return error.UnalignedView;
        return .{ .buf = db.buf, .mem = .null_handle, .size = bytes, .off = at, .tag = db.tag, .dt = db.dt };
    }

    /// A cached or scratch handle as a binding, at offset 0.
    fn raw(buf: vk.Buffer) DeviceBuffer {
        return .{ .buf = buf, .mem = .null_handle, .size = 0 };
    }

    /// The four storage bindings, each at its buffer's offset. Every descriptor a
    /// dispatch reads is written here, so a view cannot lose its offset on the way.
    fn bindViews(self: *Context, bufs: [4]DeviceBuffer) vk.DescriptorSet {
        var raw_bufs: [4]vk.Buffer = undefined;
        var offs: [4]u64 = undefined;
        for (bufs, &raw_bufs, &offs) |b, *rb, *o| {
            rb.* = b.buf;
            o.* = b.off;
        }
        return self.bind4Off(raw_bufs, offs);
    }

    fn bind4Off(self: *Context, bufs: [4]vk.Buffer, offs: [4]u64) vk.DescriptorSet {
        const set = if (self.batching) blk: {
            const s = self.batch_sets[self.batch_n];
            for (&self.batch_binds[self.batch_n], bufs, offs) |*b, buf, off| b.* = .{ .buf = buf, .off = off };
            self.batch_n += 1;
            break :blk s;
        } else self.desc_set;
        var buf_infos: [4]vk.DescriptorBufferInfo = undefined;
        var writes: [4]vk.WriteDescriptorSet = undefined;
        for (&buf_infos, &writes, bufs, 0..) |*bi, *wr, buf, i| {
            bi.* = .{ .buffer = buf, .offset = offs[i] };
            wr.* = .{
                .dst_set = set,
                .dst_binding = @intCast(i),
                .dst_array_element = 0,
                .descriptor_count = 1,
                .descriptor_type = .storage_buffer,
                .p_image_info = null,
                .p_buffer_info = @ptrCast(bi),
                .p_texel_buffer_view = null,
            };
        }
        self.d.UpdateDescriptorSets(self.device, writes.len, &writes, 0, null);
        return set;
    }

    /// GEMM between device-resident tensors (weights cached/transposed as in
    /// `matmul`); x_off/y_off are byte offsets of the first row.
    pub fn opMatmul(
        self: *Context,
        y: DeviceBuffer,
        y_off: u64,
        x: DeviceBuffer,
        x_off: u64,
        m: usize,
        w_bytes: []const u8,
        dtype_f8: bool,
        rows: usize,
        cols: usize,
        scale: f32,
        bias: ?[]const f32,
    ) Error!void {
        const bias_buf = if (bias) |bv| try self.smallBuffer(std.mem.sliceAsBytes(bv)) else null;
        return self.opMatmulB(y, y_off, x, x_off, m, w_bytes, dtype_f8, rows, cols, scale, bias_buf);
    }

    /// `opMatmul` for an f16 or bf16 weight on the f32 GEMM, for a device that has no
    /// 16-bit one: the weight is widened once (`weightBufferWidened`).
    pub fn opMatmulWide(
        self: *Context,
        y: DeviceBuffer,
        y_off: u64,
        x: DeviceBuffer,
        x_off: u64,
        m: usize,
        w_bytes: []const u8,
        dt: tp_core.dtype.DType,
        rows: usize,
        cols: usize,
        scale: f32,
        bias: ?[]const f32,
    ) Error!void {
        const bias_buf = if (bias) |bv| try self.smallBuffer(std.mem.sliceAsBytes(bv)) else null;
        return self.opMatmulW(y, y_off, x, x_off, m, try self.weightBufferWidened(w_bytes, dt, rows, cols), false, rows, cols, scale, bias_buf);
    }

    fn opMatmulB(
        self: *Context,
        y: DeviceBuffer,
        y_off: u64,
        x: DeviceBuffer,
        x_off: u64,
        m: usize,
        w_bytes: []const u8,
        dtype_f8: bool,
        rows: usize,
        cols: usize,
        scale: f32,
        bias: ?vk.Buffer,
    ) Error!void {
        return self.opMatmulW(y, y_off, x, x_off, m, try self.weightBuffer(w_bytes, if (dtype_f8) 1 else 4, rows, cols), dtype_f8, rows, cols, scale, bias);
    }

    /// `opMatmulB` against a weight already on the device in `weightBuffer`'s transposed,
    /// row-padded layout.
    fn opMatmulW(
        self: *Context,
        y: DeviceBuffer,
        y_off: u64,
        x: DeviceBuffer,
        x_off: u64,
        m: usize,
        w_buf: vk.Buffer,
        dtype_f8: bool,
        rows: usize,
        cols: usize,
        scale: f32,
        bias: ?vk.Buffer,
    ) Error!void {
        const bias_buf = bias orelse try self.dummyBuf();

        const push: Push = .{
            .m = @intCast(m),
            .rows = @intCast(rows),
            .cols = @intCast(cols),
            .w_stride = @intCast(std.mem.alignForward(usize, rows, tile_n)),
            .has_bias = @intFromBool(bias != null),
            .scale = scale,
        };
        try self.opBegin();
        const set = self.bind4Off(.{ w_buf, x.buf, y.buf, bias_buf }, .{ 0, x.off + x_off, y.off + y_off, 0 });
        try self.bind(self.cmd, if (dtype_f8) self.pipe_f8 else self.pipe_f32);
        self.bindSet(self.pipeline_layout, set);
        self.d.CmdPushConstants(self.cmd, self.pipeline_layout, vk.ShaderStage.compute, 0, @sizeOf(Push), &push);
        self.dispatch(
            @intCast(std.math.divCeil(usize, rows, wg_x * tile_n) catch unreachable),
            @intCast(std.math.divCeil(usize, m, wg_y * tile_m) catch unreachable),
            1,
        );
        try self.opEnd();
    }

    /// m=1 GEMV over the same cached transposed weights as opMatmul, split
    /// over `nchunk` interleaved k chunks (gemv_partial + gemv_combine) so
    /// the GPU sees rows*nchunk threads instead of the tiled GEMM's rows/8.
    /// `partials` must hold rows*nchunk f32; `y_off_elems` offsets the
    /// destination (the chunked LM head).
    pub fn opGemv(
        self: *Context,
        y: DeviceBuffer,
        y_off_elems: usize,
        x: DeviceBuffer,
        partials: DeviceBuffer,
        w_bytes: []const u8,
        wcode: WCode,
        rows: usize,
        cols: usize,
        scale: f32,
        nchunk: usize,
    ) Error!void {
        try self.opGemvPartial(x, partials, w_bytes, wcode, rows, cols, nchunk);
        try self.opGemvCombine(y, y_off_elems, partials, rows, scale, nchunk);
    }

    /// The two opGemv halves, exposed separately so callers can batch several
    /// GEMVs' partial passes (distinct partials buffers) into one
    /// `independent` group, then their combines into another.
    pub fn opGemvPartial(
        self: *Context,
        x: DeviceBuffer,
        partials: DeviceBuffer,
        w_bytes: []const u8,
        wcode: WCode,
        rows: usize,
        cols: usize,
        nchunk: usize,
    ) Error!void {
        std.debug.assert(rows % 4 == 0);
        const w_buf = try self.weightBuffer(w_bytes, wcode.esize(), rows, cols);
        const w_db: DeviceBuffer = .{ .buf = w_buf, .mem = .null_handle, .size = 0 };
        try self.opElt(.gemv_partial, w_db, x, null, partials, .{
            .u0 = @intCast((rows / 4) * nchunk),
            .u1 = @intCast(cols),
            .u2 = @intCast(nchunk),
            .u3 = @intCast(std.mem.alignForward(usize, rows, tile_n)),
            .u4 = @backingInt(wcode),
            .u5 = @intCast(rows),
        }, (rows / 4) * nchunk, 1, 1);
    }

    // --- qwen35 hybrid (gated DeltaNet) ops ---
    pub fn opL2NormRows(self: *Context, x: DeviceBuffer, rows: usize, dim: usize, eps: f32) Error!void {
        try self.opElt(.l2norm_rows, x, null, null, null, .{ .u0 = @intCast(rows), .u1 = @intCast(dim), .f0 = eps }, rows, 1, 1);
    }
    pub fn opDeinterleave2(self: *Context, qg: DeviceBuffer, q: DeviceBuffer, gate: DeviceBuffer, total: usize, hd: usize) Error!void {
        try self.opElt(.deinterleave2, qg, null, q, gate, .{ .u0 = @intCast(total), .u1 = @intCast(hd) }, total, 1, 1);
    }
    pub fn opGdnGates(self: *Context, alpha_beta: DeviceBuffer, a_dt: DeviceBuffer, out: DeviceBuffer, heads: usize) Error!void {
        try self.opElt(.gdn_gates, alpha_beta, a_dt, null, out, .{ .u0 = @intCast(heads) }, heads, 1, 1);
    }
    pub fn opGdnConvStep(self: *Context, conv_state: DeviceBuffer, x: DeviceBuffer, conv_w: DeviceBuffer, out: DeviceBuffer, channels: usize, taps: usize) Error!void {
        try self.opElt(.gdn_conv_step, conv_state, x, conv_w, out, .{ .u0 = @intCast(channels), .u1 = @intCast(taps) }, channels, 1, 1);
    }
    pub fn opGdnDeltaStep(self: *Context, state: DeviceBuffer, conv_out: DeviceBuffer, gates: DeviceBuffer, o: DeviceBuffer, heads: usize, d: usize, k_heads: usize, group: usize, scale: f32) Error!void {
        try self.opElt(.gdn_delta_step, state, conv_out, gates, o, .{ .u0 = @intCast(heads), .u1 = @intCast(d), .u2 = @intCast(k_heads), .u3 = @intCast(group), .f0 = scale }, heads, 1, 1);
    }
    /// Partial rotate-half RoPE over the first rope_dim head dims (text-only
    /// decode). qk in place; freqs = cos then sin at sin_off. half = rope_dim/2.
    /// Which keys `opAttnRows` reads beyond the causal prefix, and where a key sits.
    pub const AttnSpan = struct {
        /// Only the last `window` keys of each query's prefix (0: all).
        window: usize = 0,
        /// The cache is a ring of this many rows, key j at row j % ring (0: linear).
        ring: usize = 0,
        /// Every query sees the keys up to this position: a bidirectional block (0: causal).
        bidir_end: usize = 0,
    };

    /// GQA attention for `seq_q` queries against the KV cache, query t seeing
    /// `kv_len0 + t` keys as `sp` shapes them (`dual/attn.zig`): flash-split across
    /// `nsplit` chunks, then merged. `scratch` holds seq_q * n_heads * nsplit *
    /// (head_dim + 2) f32.
    pub fn opAttnRows(self: *Context, q: DeviceBuffer, k_cache: DeviceBuffer, v_cache: DeviceBuffer, out: DeviceBuffer, scratch: DeviceBuffer, kv_len0: usize, seq_q: usize, n_heads: usize, n_kv: usize, head_dim: usize, nsplit: usize, scale: f32, kv_fmt: KvFmt, sp: AttnSpan) Error!void {
        // Packed in one push word (see `dual/attn.zig` `span`).
        std.debug.assert(sp.window < 1 << 16 and sp.ring < 1 << 16);
        // The grouped kernel holds a head in one pass of 8 dims a lane. A decode step
        // has `group` times fewer subgroups in it, which measured 4% slower on q8_0 and a
        // wash on f16 (Qwen3-4B, 1.3k context), and 16% faster on f32.
        const group = n_heads / n_kv;
        const grouped = attn_rows_grouped and (seq_q > 1 or kv_fmt == .f32) and n_heads % n_kv == 0 and
            head_dim <= 8 * self.subgroup_size and (group == 2 or group == 4 or group == 8);
        const rows = seq_q * (if (grouped) n_kv else n_heads) * nsplit;
        const entry: Elt = if (grouped) switch (group) {
            inline 2, 4, 8 => |g| switch (kv_fmt) {
                inline else => |f| @field(Elt, std.fmt.comptimePrint("attn_rows_g{d}_{s}", .{ g, if (f == .q8_0) "q8" else @tagName(f) })),
            },
            else => unreachable,
        } else switch (kv_fmt) {
            .f32 => .attn_rows_f32,
            .f16 => .attn_rows_f16,
            .q8_0 => .attn_rows_q8,
        };
        try self.opElt(entry, q, k_cache, v_cache, scratch, .{
            .u0 = @intCast(rows),
            .u1 = @intCast(n_heads),
            .u2 = @intCast(n_kv),
            .u3 = @intCast(head_dim),
            .u4 = @intCast(nsplit),
            .u5 = @intCast(kv_len0),
            .u6 = @intCast(sp.window | sp.ring << 16),
            .f0 = scale,
            .f1 = @bitCast(@as(u32, @intCast(sp.bidir_end))),
        }, rows, 1, 1);
        const total = seq_q * n_heads * head_dim;
        try self.opElt(.attn_merge, scratch, null, null, out, .{ .u0 = @intCast(total), .u1 = @intCast(head_dim), .u2 = @intCast(nsplit) }, total, 1, 1);
    }

    /// Encoder attention for `rows` packed rows, row r attending keys `[bounds[r],
    /// bounds[rows + r])` (`dual/attn.zig` `attnBounded`), split `nsplit` ways and merged.
    /// `scratch` is the partials, `rows * n_heads * nsplit * (head_dim + 2)` f32, followed
    /// by the u32 bounds table `bounds_off` words in, which the caller writes.
    pub fn opAttnBounded(self: *Context, q: DeviceBuffer, k: DeviceBuffer, v: DeviceBuffer, out: DeviceBuffer, scratch: DeviceBuffer, bounds_off: usize, rows: usize, n_heads: usize, n_kv: usize, head_dim: usize, nsplit: usize, scale: f32) Error!void {
        const n = rows * n_heads * nsplit;
        try self.opElt(.attn_bounded, q, k, v, scratch, .{
            .u0 = @intCast(n),
            .u1 = @intCast(n_heads),
            .u2 = @intCast(n_kv),
            .u3 = @intCast(head_dim),
            .u4 = @intCast(nsplit),
            .u5 = @intCast(bounds_off),
            .u6 = @intCast(rows),
            .f0 = scale,
        }, n, 1, 1);
        const total = rows * n_heads * head_dim;
        try self.opElt(.attn_merge, scratch, null, null, out, .{ .u0 = @intCast(total), .u1 = @intCast(head_dim), .u2 = @intCast(nsplit) }, total, 1, 1);
    }

    /// Decode block-quant GEMVs on the f32 GEMV even where the device has `OpSDot`
    /// (`lin_gpu.Caps.dualQ8`): the A/B arm.
    pub var sdot_off = false;

    /// DIAGNOSTIC: `opAttnRows` may take the grouped kernel. The two are bit-identical,
    /// which this is how to check.
    pub var attn_rows_grouped = true;

    /// M-RoPE (qwen3.5's interleaved sections) on `n_heads` heads of one row at the
    /// (t, h, w) triple in `pos3`.
    pub fn opRopeImrope(self: *Context, qk: DeviceBuffer, pos3: DeviceBuffer, freqs: DeviceBuffer, n_heads: usize, half: usize, sin_off: usize, sections: [3]u32, head_dim: usize) Error!void {
        const total = n_heads * half;
        try self.opElt(.rope_imrope, qk, pos3, freqs, null, .{ .u0 = @intCast(total), .u1 = @intCast(half), .u2 = @intCast(sin_off), .u3 = @intCast(n_heads), .u4 = packSections(sections), .u5 = @intCast(head_dim) }, total, 1, 1);
    }

    /// `opRopeImrope` over `rows` rows, row r at the triple `pos3s[r]`.
    pub fn opRopeImropePos(self: *Context, qk: DeviceBuffer, pos3s: DeviceBuffer, freqs: DeviceBuffer, rows: usize, n_heads: usize, half: usize, sin_off: usize, sections: [3]u32, head_dim: usize) Error!void {
        const total = rows * n_heads * half;
        try self.opElt(.rope_imrope_pos, qk, pos3s, freqs, null, .{ .u0 = @intCast(total), .u1 = @intCast(half), .u2 = @intCast(sin_off), .u3 = @intCast(n_heads), .u4 = packSections(sections), .u5 = @intCast(head_dim) }, total, 1, 1);
    }

    fn packSections(sections: [3]u32) u32 {
        return sections[0] | (sections[1] << 8) | (sections[2] << 16);
    }

    /// L2 norm over `rows` rows of `dim` that sit `rows_per_group` to a group, groups
    /// `group_stride` apart (the q/k slice of a batched GDN conv output).
    pub fn opL2NormRowsGrouped(self: *Context, x: DeviceBuffer, rows: usize, dim: usize, rows_per_group: usize, group_stride: usize, eps: f32) Error!void {
        std.debug.assert(dim <= 256 and rows_per_group > 0 and rows % rows_per_group == 0);
        try self.opElt(.l2norm_rows_g, x, null, null, null, .{ .u0 = @intCast(rows), .u1 = @intCast(dim), .u2 = @intCast(rows_per_group), .u3 = @intCast(group_stride), .f0 = eps }, rows, 1, 1);
    }

    /// The GDN causal conv over `n` tokens, then the rolling state advanced past them.
    pub fn opGdnConvBatch(self: *Context, conv_state: DeviceBuffer, x: DeviceBuffer, conv_w: DeviceBuffer, out: DeviceBuffer, channels: usize, n: usize) Error!void {
        try self.opElt(.gdn_conv_batch, conv_state, x, conv_w, out, .{ .u0 = @intCast(n * channels), .u1 = @intCast(channels), .u2 = @intCast(n) }, n * channels, 1, 1);
        try self.opElt(.gdn_conv_state, conv_state, x, null, null, .{ .u0 = @intCast(channels), .u1 = @intCast(n) }, channels, 1, 1);
    }

    /// The GDN gates for `n` tokens: alpha and beta `stride` floats a token.
    pub fn opGdnGatesBatch(self: *Context, alpha: DeviceBuffer, beta: DeviceBuffer, a_dt: DeviceBuffer, out: DeviceBuffer, heads: usize, n: usize, stride: usize) Error!void {
        try self.opElt(.gdn_gates_batch, alpha, beta, a_dt, out, .{ .u0 = @intCast(n * heads), .u1 = @intCast(heads), .u2 = @intCast(stride) }, n * heads, 1, 1);
    }

    /// Gated-delta recurrence over `n` tokens, the state in registers for the chunk
    /// (`dual/attn.zig`); a decode step is `n` = 1. Head dims 64 and 128.
    pub fn opGdnDeltaChunk(self: *Context, state: DeviceBuffer, conv_out: DeviceBuffer, gates: DeviceBuffer, o: DeviceBuffer, heads: usize, d: usize, k_heads: usize, group: usize, n: usize, channels: usize, scale: f32) Error!void {
        const which: Elt = switch (d) {
            64 => .gdn_delta_chunk_d64,
            128 => .gdn_delta_chunk_d128,
            else => return error.UnsupportedDType,
        };
        try self.opElt(which, state, conv_out, gates, o, .{
            .u0 = @intCast(heads),
            .u1 = @intCast(d),
            .u2 = @intCast(k_heads),
            .u3 = @intCast(n),
            .u4 = @intCast(channels),
            .u5 = @intCast(group),
            .f0 = scale,
        }, heads * d, 1, 1);
    }

    /// Convert-store `n` f32 K/V elements from `src` (+`src_off` elems) into the
    /// f16-packed cache `dst` at element offset `dst_off` (the f16-cache analogue
    /// of `opElt(.copy, ...)`). `n`, `dst_off`, and `src_off` are element counts;
    /// `n` and `dst_off` must be even (whole KV rows are) so each packed slot is
    /// written by exactly one thread. See kv_store_f16 in eltwise.zig.
    pub fn opStoreKvF16(self: *Context, dst: DeviceBuffer, dst_off: usize, src: DeviceBuffer, src_off: usize, n: usize) Error!void {
        try self.opElt(.kv_store_f16, src, dst, null, null, .{
            .u0 = @intCast(n / 2),
            .u2 = @intCast(dst_off / 2),
            .u3 = @intCast(src_off),
        }, n / 2, 1, 1);
    }

    /// Quantize-store `n` f32 K/V elements from `src` (+`src_off` elems) into
    /// the q8_0 block cache `dst` at element offset `dst_off`: one thread per
    /// PAIR of 32-element blocks (a lone 34-byte block ends mid-word, see
    /// kv_store_q8_0 in eltwise.zig). `n` and `dst_off` must be multiples of
    /// 64 (kv_dim always is).
    pub fn opStoreKvQ8(self: *Context, dst: DeviceBuffer, dst_off: usize, src: DeviceBuffer, src_off: usize, n: usize) Error!void {
        std.debug.assert(n % 64 == 0 and dst_off % 64 == 0);
        try self.opElt(.kv_store_q8_0, src, dst, null, null, .{
            .u0 = @intCast(n / 64),
            .u2 = @intCast(dst_off),
            .u3 = @intCast(src_off),
        }, n / 64, 1, 1);
    }

    pub fn opGemvCombine(
        self: *Context,
        y: DeviceBuffer,
        y_off_elems: usize,
        partials: DeviceBuffer,
        rows: usize,
        scale: f32,
        nchunk: usize,
    ) Error!void {
        try self.opElt(.gemv_combine, partials, null, null, y, .{
            .u0 = @intCast(rows),
            .u1 = @intCast(nchunk),
            .u2 = @intCast(y_off_elems),
            .f0 = scale,
        }, rows, 1, 1);
    }

    /// opGemvPartial for four input vectors at once (speculative-decode
    /// verify): each weight word is read once for all four inputs; results
    /// are bitwise equal to four single-input GEMVs. `x` must have 4 rows of
    /// backing store past `x_off_elems`; `partials` must hold 4*rows*nchunk
    /// f32. rows % 8 == 0.
    pub fn opGemvPartial4(
        self: *Context,
        x: DeviceBuffer,
        x_off_elems: usize,
        partials: DeviceBuffer,
        w_bytes: []const u8,
        wcode: WCode,
        rows: usize,
        cols: usize,
        nchunk: usize,
    ) Error!void {
        std.debug.assert(rows % 8 == 0);
        const w_buf = try self.weightBuffer(w_bytes, wcode.esize(), rows, cols);
        const w_db: DeviceBuffer = .{ .buf = w_buf, .mem = .null_handle, .size = 0 };
        try self.opElt(.gemv_partial4, w_db, x, null, partials, .{
            .u0 = @intCast((rows / 8) * nchunk),
            .u1 = @intCast(cols),
            .u2 = @intCast(nchunk),
            .u3 = @intCast(std.mem.alignForward(usize, rows, tile_n)),
            .u4 = @backingInt(wcode),
            .u5 = @intCast(rows),
            .f1 = @bitCast(@as(u32, @intCast(x_off_elems))),
        }, (rows / 8) * nchunk, 1, 1);
    }

    /// Reduce gemv_partial4 partials into `n` (1..4) live outputs, each at
    /// y_off + i*y_stride elements.
    pub fn opGemvCombine4(
        self: *Context,
        y: DeviceBuffer,
        y_off_elems: usize,
        y_stride_elems: usize,
        partials: DeviceBuffer,
        rows: usize,
        scale: f32,
        nchunk: usize,
        n: usize,
    ) Error!void {
        std.debug.assert(n >= 1 and n <= 4);
        try self.opElt(.gemv_combine4, partials, null, null, y, .{
            .u0 = @intCast(rows),
            .u1 = @intCast(nchunk),
            .u2 = @intCast(y_off_elems),
            .u3 = @intCast(y_stride_elems),
            .u4 = @intCast(n),
            .f0 = scale,
        }, n * rows, 1, 1);
    }

    /// Tensor-core GEMM: the kernel reads the cached raw fp8 k-major weights
    /// directly and decodes e4m3 -> f16 in its staging loop; the dequant
    /// scale is folded into the f32 -> f16 activation conversion. `m_pad`
    /// (multiple of 128) rows are computed; `y` must hold m_pad rows. rows
    /// must be a multiple of 128 (n tile), cols of 64 (k slab), stride == rows.
    pub fn opMatmulCoop(
        self: *Context,
        y: DeviceBuffer,
        x: DeviceBuffer,
        m: usize,
        m_pad: usize,
        w_bytes: []const u8,
        rows: usize,
        cols: usize,
        scale: f32,
    ) Error!void {
        std.debug.assert(m_pad % 128 == 0);
        // Two dependent recorded ops, must not sit inside an `independent`
        // group, which would elide the barrier between them.
        std.debug.assert(self.indep_remaining == 0);
        try self.ensureStaging(&self.x_h16, m_pad * cols * 2);

        // x f32 -> f16 with the weight scale folded in (zero pad rows).
        try self.opElt(.f32_to_h16, x, null, null, self.x_h16, .{
            .u0 = @intCast(m_pad * cols / 2),
            .u1 = @intCast(m * cols),
            .f0 = scale,
        }, m_pad * cols / 2, 1, 1);
        try self.opMatmulCoopH16(y, self.x_h16, m_pad, w_bytes, rows, cols, false);
    }

    /// Tensor-core GEMM whose f16 activations were already produced (the
    /// fused gate kernels fold the weight scale in themselves): just the
    /// coop dispatch on the cached raw fp8 weights. With `c16` the C tile
    /// stores half-precision (y is an f16 buffer), exact under f16
    /// accumulators; callers must check pipe_coop_c16 exists.
    pub fn opMatmulCoopH16(
        self: *Context,
        y: DeviceBuffer,
        x16: DeviceBuffer,
        m_pad: usize,
        w_bytes: []const u8,
        rows: usize,
        cols: usize,
        c16: bool,
    ) Error!void {
        std.debug.assert(if (c16) self.pipe_coop_c16 != .null_handle else self.pipe_coop != .null_handle);
        std.debug.assert(rows % self.coop_wgn == 0 and cols % 64 == 0 and m_pad % 128 == 0);
        const w_buf = try self.weightBuffer(w_bytes, 1, rows, cols);
        const push: [4]u32 = .{ @intCast(m_pad), @intCast(rows), @intCast(cols), @intCast(rows) };
        try self.opBegin();
        // The kernel stages both operands through workgroup memory via
        // uvec4 views: binding 0 = activations, binding 3 = raw fp8
        // weights (binding 1 is unused; the layout still needs a buffer).
        const set = self.bindViews(.{ x16, x16, y, raw(w_buf) });
        try self.bind(self.cmd, if (c16) self.pipe_coop_c16 else self.pipe_coop);
        self.bindSet(self.pipeline_layout, set);
        self.d.CmdPushConstants(self.cmd, self.pipeline_layout, vk.ShaderStage.compute, 0, 16, &push);
        self.dispatch(@intCast(rows / self.coop_wgn), @intCast(m_pad / 128), 1);
        try self.opEnd();
    }

    /// Raw int8 tensor-core GEMM: `y(s32)[m_pad][rows] = x(s8)[m_pad][cols] @ W^T`,
    /// where `w_bytes` is the raw int8 weight [rows][cols] (transposed to k-major
    /// on upload, cached by pointer, same 1-byte path as fp8). No dequant scale
    /// here; the caller scales the s32 result by act/weight per-row scales.
    /// `x_i8` is row-major s8 [m_pad][cols]; `y` holds m_pad*rows s32.
    /// m_pad/rows multiples of 16, cols a multiple of 32.
    pub fn opMatmulCoopI8(
        self: *Context,
        y: DeviceBuffer,
        x_i8: DeviceBuffer,
        m_pad: usize,
        w_buf_in: ?vk.Buffer,
        w_bytes: []const u8,
        rows: usize,
        cols: usize,
    ) Error!void {
        const mtile = 16 * coopmat.i8_mt;
        const ntile = 16 * coopmat.i8_nt;
        // Either kernel is enough. The register-tiled one still hardcodes 16-row
        // fragments, so a device with only 8x8 (Alchemist) has the shared one alone and
        // must not be required to have both.
        std.debug.assert(self.hasI8Gemm());
        const w_buf = w_buf_in orelse try self.weightBuffer(w_bytes, 1, rows, cols);
        const w_stride: u32 = @intCast(std.mem.alignForward(usize, rows, tile_n));
        const push: [4]u32 = .{ @intCast(m_pad), @intCast(rows), @intCast(cols), w_stride };
        // Prefer the shared-memory kernel when the shape fits its 128x128 wg
        // tile / 64-deep k step (all DiT-block shapes qualify); else the
        // register-tiled kernel (small shapes, the standalone check cases).
        const use_sh = self.pipe_coop_i8_sh != .null_handle and
            m_pad % self.coop_i8_wg_m == 0 and rows % self.coop_i8_wg_n == 0 and cols % 64 == 0 and w_stride % 4 == 0;
        // The register-tiled fallback has its own tile requirement. A device with only
        // the shared kernel (Alchemist, whose 8x8 fragments the register-tiled one cannot
        // express) simply cannot serve a shape that misses the shared tile, so report it
        // rather than assert: the caller can fall back to a non-coop path.
        if (!use_sh and (self.pipe_coop_i8 == .null_handle or
            m_pad % mtile != 0 or rows % ntile != 0 or cols % 32 != 0)) return error.UnsupportedDType;
        try self.opBegin();
        const set = self.bindViews(.{ raw(w_buf), x_i8, y, raw(try self.dummyBuf()) });
        if (use_sh) {
            try self.bind(self.cmd, self.pipe_coop_i8_sh);
            self.bindSet(self.pipeline_layout, set);
            self.d.CmdPushConstants(self.cmd, self.pipeline_layout, vk.ShaderStage.compute, 0, 16, &push);
            self.dispatch(@intCast(rows / self.coop_i8_wg_n), @intCast(m_pad / self.coop_i8_wg_m), 1);
        } else {
            try self.bind(self.cmd, self.pipe_coop_i8);
            self.bindSet(self.pipeline_layout, set);
            self.d.CmdPushConstants(self.cmd, self.pipeline_layout, vk.ShaderStage.compute, 0, 16, &push);
            self.dispatch(@intCast(rows / ntile), @intCast(m_pad / mtile), 1);
        }
        try self.opEnd();
    }

    /// Stage A: shared int8 GEMM with fused rescale, `y(f32)[m_pad][rows] =
    /// (x @ W^T) * act_scale[row] * weight_scale[col]` in one kernel (no s32 acc
    /// buffer, no scale_i32 pass). `scale_buf` holds [act(m_pad) | weight(rows)]
    /// f32 (act at index 0, weight at index m_pad). Shape must fit the shared
    /// kernel (m_pad/rows %128, cols %64). Returns false if unavailable/unfit so
    /// the caller can fall back to the s32 GEMM + scale_i32 path.
    pub fn opMatmulCoopI8Fused(
        self: *Context,
        y: DeviceBuffer,
        x_i8: DeviceBuffer,
        m_pad: usize,
        w_buf_in: ?vk.Buffer,
        w_bytes: []const u8,
        rows: usize,
        cols: usize,
        scale_buf: vk.Buffer,
        c_h16: bool,
    ) Error!bool {
        const pipe = if (c_h16) self.pipe_coop_i8_fs16 else self.pipe_coop_i8_fs;
        const w_stride: u32 = @intCast(std.mem.alignForward(usize, rows, tile_n));
        if (pipe == .null_handle or
            m_pad % self.coop_i8_wg_m != 0 or rows % self.coop_i8_wg_n != 0 or cols % 64 != 0 or w_stride % 4 != 0)
            return false;
        // `w_buf_in` is an ALREADY k-major device buffer (the W4A8 decode writes one
        // per GEMM); otherwise upload+transpose the host bytes through the weight cache.
        const w_buf = w_buf_in orelse try self.weightBuffer(w_bytes, 1, rows, cols);
        const push: [4]u32 = .{ @intCast(m_pad), @intCast(rows), @intCast(cols), w_stride };
        try self.opBegin();
        const set = self.bindViews(.{ raw(w_buf), x_i8, y, raw(scale_buf) });
        try self.bind(self.cmd, pipe);
        self.bindSet(self.pipeline_layout, set);
        self.d.CmdPushConstants(self.cmd, self.pipeline_layout, vk.ShaderStage.compute, 0, 16, &push);
        self.dispatch(@intCast(rows / self.coop_i8_wg_n), @intCast(m_pad / self.coop_i8_wg_m), 1);
        try self.opEnd();
        return true;
    }

    /// Upload the resident group-Hadamard (256x256 f32) once for the int8 path.
    fn ensureHadamard(self: *Context) Error!void {
        if (self.i8_hadamard.buf != .null_handle) return;
        const bytes = std.mem.asBytes(&convrot.H);
        try self.ensureDeviceBuffer(&self.i8_hadamard, bytes.len);
        try self.tensorUpload(self.i8_hadamard, bytes);
    }

    /// Full int8 (convrot) linear: `y[m][rows] = x[m][cols] @ W^T`, where
    /// `w_bytes` is the raw int8 weight [rows][cols] (pre-rotated `W_rot`) and
    /// `weight_scale` its per-output-row scale [rows]. Rotates x by the group
    /// Hadamard, dynamically quantizes it per row to int8, runs the tensor-core
    /// s8*s8->s32 GEMM, then rescales by act_scale*weight_scale. `cols` a
    /// multiple of 256 (rotation group), `rows` a multiple of 16.
    /// int8 activation prep: rotate x by the group Hadamard, dynamically
    /// quantize per row to int8, leaving the packed int8 activation (i8_x) and
    /// per-row scale (i8_scale) on the device for one or more opI8Gemm calls
    /// (the DiT shares one prepped activation across wq/wk/wv/gate and mlp
    /// gate/up). `cols` a multiple of 256.
    pub fn opI8Prep(self: *Context, x: DeviceBuffer, m: usize, cols: usize) Error!void {
        return self.opI8PrepR(x, m, cols, true);
    }

    /// `opI8Prep` with the group rotation selectable, matching the weight it will feed:
    /// ComfyUI's `int8_tensorwise` ships rotated (a scale per output row) and unrotated
    /// (one scale per tensor), and the rotation cancels across the GEMM only when both
    /// sides apply it. `cols` a multiple of 256 when rotating, of 4 otherwise (the
    /// quantize kernel packs four int8 per word).
    ///
    /// The unrotated path reads `x` straight through `rowmax_i8` + `quantize_i8`: no
    /// FWHT, and no `i8_xr` round trip either, since there is no rotated copy to stage.
    pub fn opI8PrepR(self: *Context, x: DeviceBuffer, m: usize, cols: usize, rotate: bool) Error!void {
        const align_cols: usize = if (rotate) convrot.group_size else 4;
        std.debug.assert(cols % align_cols == 0);
        const ng = cols / convrot.group_size;
        // Pad to 128 rows when the shared-mem GEMM is enabled (its wg tile is
        // 128x128); still a multiple of the register kernel's 64-row tile.
        const m_align: usize = if (coopmat.i8_shared) 128 else 16 * coopmat.i8_mt;
        const m_pad = std.mem.alignForward(usize, m, m_align);
        self.i8_m = m;
        self.i8_cols = cols;
        self.i8_mpad = m_pad;
        try self.ensureDeviceBuffer(&self.i8_scale, m * 4);
        try self.ensureDeviceBuffer(&self.i8_x, m_pad * cols); // 1 byte/elem

        if (!rotate) {
            try self.opElt(.rowmax_i8, x, self.i8_scale, null, null, .{
                .u0 = @intCast(m),
                .u1 = @intCast(cols),
            }, m, 1, 1);
            try self.opElt(.quantize_i8, x, self.i8_x, null, self.i8_scale, .{
                .u0 = @intCast(m_pad * cols / 4),
                .u1 = @intCast(cols),
                .u2 = @intCast(m * cols),
            }, m_pad * cols / 4, 1, 1);
            return;
        }

        // One fused kernel (`coopmat.buildFusedPrepI8`) at the widths it is built for,
        // else the 3-pass chain and its round trip through `i8_xr`.
        const prep_pipe = try self.i8PrepPipe(cols);
        if (prep_pipe != .null_handle) {
            try self.opBegin();
            const set = self.bindViews(.{ x, self.i8_x, self.i8_scale, raw(try self.dummyBuf()) });
            try self.bind(self.cmd, prep_pipe);
            self.bindSet(self.pipeline_layout, set);
            self.dispatch(@intCast(m), 1, 1);
            try self.opEnd();
            return;
        }

        try self.ensureDeviceBuffer(&self.i8_xr, m * cols * 4);
        try self.ensureDeviceBuffer(&self.i8_partials, m * ng * 4);
        try self.opElt(.rotate_fwht, x, self.i8_xr, null, self.i8_partials, .{
            .u0 = @intCast(m * ng),
        }, m * ng, 1, 1);
        try self.opElt(.rowscale_i8, self.i8_partials, self.i8_scale, null, null, .{
            .u0 = @intCast(m),
            .u1 = @intCast(ng),
        }, m, 1, 1);
        try self.opElt(.quantize_i8, self.i8_xr, self.i8_x, null, self.i8_scale, .{
            .u0 = @intCast(m_pad * cols / 4),
            .u1 = @intCast(cols),
            .u2 = @intCast(m * cols),
        }, m_pad * cols / 4, 1, 1);
    }

    /// int8 GEMM + rescale against the last opI8Prep activation: `y[m][rows] =
    /// x_prepped @ W^T`, `w_bytes` the raw int8 [rows][cols], `weight_scale`
    /// its per-row scale. `rows` a multiple of 16*i8_nt.
    /// `c_h16` stores y half-precision (feeds the fused f16 attention chain);
    /// only honored on the fused shared path (falls back to f32 s32+scale_i32).
    pub fn opI8Gemm(self: *Context, y: DeviceBuffer, w_bytes: []const u8, weight_scale: []const f32, rows: usize) Error!void {
        return self.opI8GemmBuf(y, null, w_bytes, weight_scale, rows);
    }

    /// int8 GEMM against a PACKED ComfyUI `asym_w4a8_int8` weight: decode it into the
    /// GEMM's own k-major layout in a reusable scratch (one recorded dispatch), then run
    /// the ordinary int8 GEMM on that.
    ///
    /// Keeping the packed form resident is the point, a decoded krea2 is 12.2 GB
    /// of int8 against 6.1 GB packed, which is the whole difference between this format
    /// and int8, so the int8 form is transient and re-decoded per GEMM. ComfyUI's own
    /// Triton and CUDA backends do the same.
    ///
    /// ONE scratch serves every GEMM, so the decode must stay ordered with respect to
    /// the GEMM consuming the previous one. Both are recorded through `opElt`/`opBegin`,
    /// which insert the batch's write->read barrier, so a plain sequence is safe, but do
    /// NOT put a group of these inside `ctx.independent(...)`.
    pub fn opI8GemmW4A8(
        self: *Context,
        y: DeviceBuffer,
        packed_bytes: []const u8,
        s_rel: []const u8,
        levels: []const u8,
        weight_scale: []const f32,
        rows: usize,
        cols: usize,
        group_size: usize,
    ) Error!void {
        const w_buf = try self.w4a8Decode(packed_bytes, s_rel, levels, rows, cols, group_size);
        return self.opI8GemmBuf(y, w_buf, &.{}, weight_scale, rows);
    }

    /// Whether this context can decode a packed W4A8 weight at all. The decode is an
    /// eltwise entry, so it needs that pipeline plus the int8 coop GEMM it feeds; a
    /// device without either must be REFUSED rather than fall through to the fp8 arm,
    /// which would read the packed nibbles as e4m3 and render a blank image.
    pub fn hasW4A8Decode(self: *const Context) bool {
        return self.hasI8Gemm();
    }

    /// Either int8 coop GEMM: `opI8GemmBuf` and `opMatmulCoopI8` take whichever exists
    /// (a device whose s8 config is 16 deep, or 8x8, has the shared one alone).
    pub fn hasI8Gemm(self: *const Context) bool {
        return self.pipe_coop_i8 != .null_handle or self.pipe_coop_i8_sh != .null_handle;
    }

    /// Bytes of k-major int8 scratch a W4A8 weight of this shape decodes into.
    /// `dit_gpu` pre-sizes with the max over the model so `ensureDeviceBuffer` never has
    /// to flush a recording batch mid-forward.
    pub fn w4a8ScratchBytes(rows: usize, cols: usize) usize {
        return std.mem.alignForward(usize, rows, tile_n) * cols;
    }

    /// Decode a packed W4A8 weight into `self.w4a8_t` (k-major int8) and return it.
    ///
    /// Both inputs go through `weightBuffer`, i.e. they are BYTE-TRANSPOSED once at
    /// load and cached, exactly like a dense weight. That is a performance requirement,
    /// not tidiness: decoding straight from the row-major storage means transposing per
    /// GEMM, and the strided side of that measured 1757 ms/step against a ~20 ms
    /// bandwidth roof (a warp's 32 lanes land in 32 separate sectors per load).
    /// Pre-transposing costs the same one-time pass every other weight already pays and
    /// leaves every stream in the per-GEMM decode coalesced.
    ///
    /// The transposed shapes are `[cols/2][stride]` packed and `[cols/group_size][stride]`
    /// fp8, with the SAME `stride = align(rows, tile_n)` as the GEMM's own weight layout,
    /// which is what lets one thread index all three by the same row-quad offset.
    pub fn w4a8Decode(
        self: *Context,
        packed_bytes: []const u8,
        s_rel: []const u8,
        levels: []const u8,
        rows: usize,
        cols: usize,
        group_size: usize,
    ) Error!vk.Buffer {
        if (levels.len == 256 * 64) return self.w6a8Decode(packed_bytes, s_rel, levels, rows, cols, group_size);
        std.debug.assert(levels.len == 256 * 16);
        std.debug.assert(packed_bytes.len == rows * cols / 2);
        std.debug.assert(s_rel.len == rows * cols / group_size);
        std.debug.assert(group_size % 2 == 0);
        const stride = std.mem.alignForward(usize, rows, tile_n);
        std.debug.assert(stride % 4 == 0);
        try self.ensureDeviceBuffer(&self.w4a8_t, w4a8ScratchBytes(rows, cols));
        const p: DeviceBuffer = .{ .buf = try self.weightBuffer(packed_bytes, 1, rows, cols / 2), .mem = .null_handle, .size = 0 };
        const sc: DeviceBuffer = .{ .buf = try self.weightBuffer(s_rel, 1, rows, cols / group_size), .mem = .null_handle, .size = 0 };
        const lv: DeviceBuffer = .{ .buf = try self.smallBuffer(levels), .mem = .null_handle, .size = 0 };
        const quads = stride / 4;
        const total = (cols / 2) * quads;
        try self.opElt(.w4a8_decode_t, p, self.w4a8_t, sc, lv, .{
            .u0 = @intCast(total),
            .u1 = @intCast(group_size / 2),
            .u2 = @intCast(quads),
            .u3 = 0,
            .u4 = 0,
            .u5 = 0,
            .u6 = 0,
        }, total, 1, 1);
        return self.w4a8_t.buf;
    }

    /// `w4a8Decode` for a 6-bit weight (`levels` the `[256][64]` table): the same
    /// transposed inputs, the packed rows `3 * cols / 4` bytes wide.
    fn w6a8Decode(
        self: *Context,
        packed_bytes: []const u8,
        s_rel: []const u8,
        levels: []const u8,
        rows: usize,
        cols: usize,
        group_size: usize,
    ) Error!vk.Buffer {
        std.debug.assert(packed_bytes.len == rows * cols * 3 / 4 and cols % 32 == 0 and group_size % 16 == 0);
        std.debug.assert(s_rel.len == rows * cols / group_size);
        const stride = std.mem.alignForward(usize, rows, tile_n);
        try self.ensureDeviceBuffer(&self.w4a8_t, w4a8ScratchBytes(rows, cols));
        const p: DeviceBuffer = .{ .buf = try self.weightBuffer(packed_bytes, 1, rows, cols * 3 / 4), .mem = .null_handle, .size = 0 };
        const sc: DeviceBuffer = .{ .buf = try self.weightBuffer(s_rel, 1, rows, cols / group_size), .mem = .null_handle, .size = 0 };
        const lv: DeviceBuffer = .{ .buf = try self.smallBuffer(levels), .mem = .null_handle, .size = 0 };
        const quads = stride / 4;
        const total = (cols / 2) * quads;
        try self.opElt(.w6a8_decode_t, p, self.w4a8_t, sc, lv, .{
            .u0 = @intCast(total),
            .u1 = @intCast(group_size / 2),
            .u2 = @intCast(quads),
            .u3 = @intCast(cols / 2),
        }, total, 1, 1);
        return self.w4a8_t.buf;
    }

    /// A Nunchaku SVDQuant weight (`ops/svdq.zig`) decoded to the k-major int8 the int8
    /// GEMM reads, into `w4a8_t`. The codes and scales are read as the checkpoint packs
    /// them, so they upload verbatim.
    pub fn svdqDecode(self: *Context, codes: []const u8, scales: []const u8, i8_mul: []const f32, fp4: bool, rows: usize, cols: usize) Error!vk.Buffer {
        std.debug.assert(rows % 128 == 0 and cols % 128 == 0 and std.mem.alignForward(usize, rows, tile_n) == rows);
        try self.ensureDeviceBuffer(&self.w4a8_t, w4a8ScratchBytes(rows, cols));
        const iv: DeviceBuffer = .{ .buf = try self.smallBuffer(std.mem.sliceAsBytes(i8_mul)), .mem = .null_handle, .size = 0 };
        const quads = rows / 4;
        const total = quads * (cols / 8);
        try self.opElt(.svdq_decode_t, try self.weightRaw(codes), self.w4a8_t, try self.weightRaw(scales), iv, .{
            .u0 = @intCast(total),
            .u1 = @intCast(cols),
            .u2 = @intCast(quads),
            .u3 = @intFromBool(fp4),
        }, total, 1, 1);
        return self.w4a8_t.buf;
    }

    /// `y = x @ Wᵀ + bias` for an SVDQuant weight expanded exactly to 16 bits, in the coop
    /// GEMM's k-major operand, against the unquantized activation; fp4's `row_mul` is the
    /// caller's to apply to `y`. `y_off` in elements.
    pub fn opMatmulCoopSvdq(self: *Context, y: DeviceBuffer, y_off: usize, x: DeviceBuffer, m: usize, codes: []const u8, scales: []const u8, inv_smooth: []const f32, fp4: bool, rows: usize, cols: usize, bias: []const f32, comptime bf16: bool) Error!void {
        std.debug.assert((if (bf16) self.pipe_coop_bf16w else self.pipe_coop_f16w) != .null_handle);
        try self.ensureStaging(&self.deq_f16k, self.kmajor16Bytes(rows, cols));
        try self.ensureStaging(&self.deq_rows, rows * cols * 2);
        const is: DeviceBuffer = .{ .buf = try self.smallBuffer(std.mem.sliceAsBytes(inv_smooth)), .mem = .null_handle, .size = 0 };
        const n = rows * cols / 8;
        try self.opElt(if (bf16) .svdq_unpack_bf16 else .svdq_unpack_f16, try self.weightRaw(codes), self.deq_rows, try self.weightRaw(scales), is, .{ .u0 = @intCast(n), .u1 = @intCast(cols), .u3 = @intFromBool(fp4) }, n, 1, 1);
        const pairs = self.coopNPad(rows) / 2;
        const chunks = std.mem.alignForward(usize, cols, 64) / 16;
        try self.opElt(.transpose_kmajor16, self.deq_rows, null, null, self.deq_f16k, .{
            .u0 = @intCast(pairs * chunks),
            .u1 = @intCast(rows),
            .u2 = @intCast(cols),
            .u3 = @intCast(pairs),
        }, pairs * chunks, 1, 1);
        return self.coopF16WDispatch(y, y_off, x, m, self.deq_f16k.buf, rows, cols, try self.smallBuffer(std.mem.sliceAsBytes(bias)), 0, bf16, 1.0);
    }

    /// `opMatmulCoopSvdq` in true f32: the exact f32 rows transposed into the f32 GEMM's
    /// layout, as `opMatmulIntWoF32` does. `y_off` in elements.
    pub fn opMatmulSvdqF32(self: *Context, y: DeviceBuffer, y_off: usize, x: DeviceBuffer, m: usize, codes: []const u8, scales: []const u8, inv_smooth: []const f32, fp4: bool, rows: usize, cols: usize, bias: ?[]const f32) Error!void {
        const stride = std.mem.alignForward(usize, rows, tile_n);
        try self.reserveWo32(rows, cols);
        const is: DeviceBuffer = .{ .buf = try self.smallBuffer(std.mem.sliceAsBytes(inv_smooth)), .mem = .null_handle, .size = 0 };
        const n = rows * cols / 8;
        try self.opElt(.svdq_unpack, try self.weightRaw(codes), self.wo32_r, try self.weightRaw(scales), is, .{ .u0 = @intCast(n), .u1 = @intCast(cols), .u3 = @intFromBool(fp4) }, n, 1, 1);
        const nt = cols * stride;
        try self.opElt(.transpose_pad_f32, self.wo32_r, self.wo32_t, null, null, .{ .u0 = @intCast(nt), .u1 = @intCast(cols), .u2 = @intCast(stride), .u3 = @intCast(rows) }, nt, 1, 1);
        const bias_buf = if (bias) |bv| try self.smallBuffer(std.mem.sliceAsBytes(bv)) else null;
        return self.opMatmulW(y, y_off * 4, x, 0, m, self.wo32_t.buf, false, rows, cols, 1.0, bias_buf);
    }

    /// Whether a nibble-packed int4-convrot weight can be decoded on the device instead of
    /// being widened to int8 at load. Needs the int8 coop GEMM the decode feeds.
    pub fn hasI4Decode(self: *const Context) bool {
        return self.hasI8Gemm();
    }

    /// Bytes of k-major int8 scratch an int4 weight of this shape decodes into. Identical
    /// to `w4a8ScratchBytes`, the decoded form is the same int8 either format produces.
    pub fn i4ScratchBytes(rows: usize, cols: usize) usize {
        return std.mem.alignForward(usize, rows, tile_n) * cols;
    }

    /// Unpack a nibble-packed int4-convrot weight into `self.i4_t` (k-major int8) and return
    /// it, for `opI8GemmBuf` to consume with the weight's per-row scale.
    ///
    /// The packed form stays resident, which is the whole point: widening at load keeps
    /// a full int8 copy in VRAM for weights that are 4-bit on disk, measured at 1778 MB
    /// against this path's ~1050 on a 2B trunk. Same trade `w4a8Decode` makes, and the
    /// two share the pre-transposed `weightBuffer` input path.
    pub fn i4Decode(self: *Context, packed_bytes: []const u8, rows: usize, cols: usize) Error!vk.Buffer {
        std.debug.assert(packed_bytes.len == rows * cols / 2);
        const stride = std.mem.alignForward(usize, rows, tile_n);
        std.debug.assert(stride % 4 == 0);
        try self.ensureDeviceBuffer(&self.i4_t, i4ScratchBytes(rows, cols));
        const p: DeviceBuffer = .{ .buf = try self.weightBuffer(packed_bytes, 1, rows, cols / 2), .mem = .null_handle, .size = 0 };
        const quads = stride / 4;
        const total = (cols / 2) * quads;
        try self.opElt(.i4_decode_t, p, self.i4_t, null, null, .{
            .u0 = @intCast(total),
            .u1 = @intCast(quads),
            .u2 = 0,
            .u3 = 0,
            .u4 = 0,
            .u5 = 0,
            .u6 = 0,
        }, total, 1, 1);
        return self.i4_t.buf;
    }

    /// Writes `y` at its own dtype.
    pub fn opI8GemmBuf(self: *Context, y: DeviceBuffer, w_buf_in: ?vk.Buffer, w_bytes: []const u8, weight_scale: []const f32, rows: usize) Error!void {
        // Either kernel suffices; the register-tiled one is 16-fragment-only, so a device
        // with just the shared kernel (8x8 fragments) must not be required to have both.
        std.debug.assert(self.hasI8Gemm());
        std.debug.assert(rows % (16 * coopmat.i8_nt) == 0);
        const m = self.i8_m;
        const ws_buf: DeviceBuffer = .{
            .buf = try self.smallBuffer(std.mem.sliceAsBytes(weight_scale)),
            .mem = .null_handle,
            .size = 0,
        };
        // Stage A: fused rescale, assemble [act(m_pad) | weight(rows)] into one
        // scale buffer (batch-barrier-safe scale_concat dispatch) and run the
        // GEMM that stores y directly (f32 or f16; it has no bf16 store), no s32 acc
        // / scale_i32 pass.
        if (y.dt != .bf16 and self.pipe_coop_i8_fs != .null_handle and
            self.i8_mpad % 128 == 0 and rows % 128 == 0 and self.i8_cols % 64 == 0)
        {
            const total = self.i8_mpad + rows;
            try self.ensureDeviceBuffer(&self.i8_scalecat, total * 4);
            try self.opElt(.scale_concat, self.i8_scale, self.i8_scalecat, ws_buf, null, .{
                .u0 = @intCast(total),
                .u1 = @intCast(m),
                .u2 = @intCast(self.i8_mpad),
            }, total, 1, 1);
            if (try self.opMatmulCoopI8Fused(y, self.i8_x, self.i8_mpad, w_buf_in, w_bytes, rows, self.i8_cols, self.i8_scalecat.buf, y.dt == .f16))
                return;
        }
        // Fallback: s32 GEMM + separate scale_i32 pass.
        try self.ensureDeviceBuffer(&self.i8_acc, self.i8_mpad * rows * 4);
        try self.opMatmulCoopI8(self.i8_acc, self.i8_x, self.i8_mpad, w_buf_in, w_bytes, rows, self.i8_cols);
        try self.opElt(eltAt("scale_i32", y.dt), self.i8_acc, y, ws_buf, self.i8_scale, .{
            .u0 = @intCast(m * rows),
            .u1 = @intCast(rows),
        }, m * rows, 1, 1);
    }

    /// One of the 4 int8 accumulator buffers (round-robin), so a group of
    /// GEMMs sharing the prepped activation can use distinct accs and overlap.
    pub fn i8AccPool(self: *Context, i: usize) *DeviceBuffer {
        return switch (i & 3) {
            0 => &self.i8_acc,
            1 => &self.i8_acc1,
            2 => &self.i8_acc2,
            else => &self.i8_acc3,
        };
    }

    /// int8 GEMM into a caller-chosen accumulator (records a single dispatch,
    /// so a set of these can run inside one `independent` group). Pairs with
    /// opI8Scale, which reads the same acc after the group's barrier.
    pub fn opI8GemmRaw(self: *Context, acc: *DeviceBuffer, w_bytes: []const u8, rows: usize) Error!void {
        std.debug.assert(rows % (16 * coopmat.i8_nt) == 0);
        try self.ensureDeviceBuffer(acc, self.i8_mpad * rows * 4);
        try self.opMatmulCoopI8(acc.*, self.i8_x, self.i8_mpad, null, w_bytes, rows, self.i8_cols);
    }

    /// Rescale an int8 GEMM accumulator: y = acc * act_scale * weight_scale.
    pub fn opI8Scale(self: *Context, y: DeviceBuffer, acc: DeviceBuffer, weight_scale: []const f32, rows: usize) Error!void {
        const ws_buf: DeviceBuffer = .{
            .buf = try self.smallBuffer(std.mem.sliceAsBytes(weight_scale)),
            .mem = .null_handle,
            .size = 0,
        };
        try self.opElt(eltAt("scale_i32", y.dt), acc, y, ws_buf, self.i8_scale, .{
            .u0 = @intCast(self.i8_m * rows),
            .u1 = @intCast(rows),
        }, self.i8_m * rows, 1, 1);
    }

    /// Full int8 (convrot) linear (prep + one GEMM); the standalone/bench path.
    pub fn opMatmulI8(
        self: *Context,
        y: DeviceBuffer,
        x: DeviceBuffer,
        m: usize,
        w_bytes: []const u8,
        weight_scale: []const f32,
        rows: usize,
        cols: usize,
    ) Error!void {
        std.debug.assert(self.indep_remaining == 0);
        try self.opI8Prep(x, m, cols);
        try self.opI8Gemm(y, w_bytes, weight_scale, rows);
    }

    /// Device f16 k-major weight buffer converted from tight f32
    /// [rows][cols] on the CPU (element (k, col) at k * n_pad + col; zeros
    /// in both pads so the GEMM's padded tiles contribute nothing).
    /// Uploaded once and cached by host pointer; VAE conv weights are a few
    /// MB each so the CPU pass is trivial next to the decode.
    fn weightBufferF16From32(self: *Context, w: []const f32, rows: usize, cols: usize) Error!vk.Buffer {
        return self.weightBuffer16From32(w, rows, cols, false);
    }

    /// An f32 weight as the coop GEMM's 16-bit k-major `[k_pad][n_pad]` operand, f16 or
    /// (`bf`) bf16, converted on the host once and cached.
    fn weightBuffer16From32(self: *Context, w: []const f32, rows: usize, cols: usize, bf: bool) Error!vk.Buffer {
        const key = weightKey(w, if (bf) .bf16_from_f32 else .f16_from_f32);
        self.use_counter += 1;
        if (self.hitWeight(key)) |e| {
            e.last_use = self.use_counter;
            return e.db.buf;
        }
        return self.upload16(key, w, rows, cols, bf);
    }

    /// A conv's coop weight, 16-bit k-major padded, from either form: a repacked `krsc`
    /// one as `weightBuffer16From32`, a checkpoint-order one (any dtype the CPU conv
    /// reads) decoded into a transient f32 copy and cached under the checkpoint bytes'
    /// own address, so nothing stays on the host.
    pub fn convWeight16(self: *Context, cv: ops.conv.Conv2d, bf: bool) Error!vk.Buffer {
        const t = switch (cv.w) {
            .krsc => |s| return self.weightBuffer16From32(s, cv.co, cv.patchLen(), bf),
            .torch => |t| t,
        };
        var key = weightKey(t.w.bytes, if (bf) .bf16_from_conv else .f16_from_conv);
        key.src = @backingInt(t.w.dtype);
        self.use_counter += 1;
        if (self.hitWeight(key)) |e| {
            e.last_use = self.use_counter;
            return e.db.buf;
        }
        const krsc = cv.materialize(transient) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.UnsupportedDType,
        };
        defer transient.free(krsc);
        return self.upload16(key, krsc, cv.co, cv.patchLen(), bf);
    }

    /// A conv's weight for the f32 GEMM, in `weightBuffer`'s layout, from either form: a
    /// repacked `krsc` one as is, a checkpoint-order one decoded once and cached under
    /// the checkpoint bytes' own address, so no f32 copy stays on the host.
    pub fn convWeight32(self: *Context, cv: ops.conv.Conv2d) Error!vk.Buffer {
        const t = switch (cv.w) {
            .krsc => |s| return self.weightBuffer(std.mem.sliceAsBytes(s), 4, cv.co, cv.patchLen()),
            .torch => |t| t,
        };
        var key = weightKey(t.w.bytes, .f32_from_conv);
        key.src = @backingInt(t.w.dtype);
        if (self.hitWeight(key)) |e| {
            self.use_counter += 1;
            e.last_use = self.use_counter;
            return e.db.buf;
        }
        const krsc = cv.materialize(transient) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.UnsupportedDType,
        };
        defer transient.free(krsc);
        return self.weightBufferAs(key, std.mem.sliceAsBytes(krsc), 4, cv.co, cv.patchLen());
    }

    /// `opMatmul` against a weight already in `weightBuffer`'s layout on the device.
    pub fn opMatmulBuf(self: *Context, y: DeviceBuffer, y_off: u64, x: DeviceBuffer, x_off: u64, m: usize, w_buf: vk.Buffer, rows: usize, cols: usize, bias: ?[]const f32) Error!void {
        const bias_buf = if (bias) |bv| try self.smallBuffer(std.mem.sliceAsBytes(bv)) else null;
        return self.opMatmulW(y, y_off, x, x_off, m, w_buf, false, rows, cols, 1.0, bias_buf);
    }

    /// `w` `[rows][cols]` f32 to the coop GEMM's 16-bit k-major padded layout on the
    /// device, cached under `key`.
    fn upload16(self: *Context, key: WeightKey, w: []const f32, rows: usize, cols: usize, bf: bool) Error!vk.Buffer {
        const n_pad = self.coopNPad(rows);
        const k_pad = std.mem.alignForward(usize, cols, 64);
        const half = transient.alloc(u16, k_pad * n_pad) catch return error.OutOfMemory;
        defer transient.free(half);
        @memset(half, 0);
        for (0..rows) |r| {
            for (0..cols) |k| {
                const v = w[r * cols + k];
                half[k * n_pad + r] = if (bf) tp_core.dtype.f32ToBf16(v) else @bitCast(@as(f16, @floatCast(v)));
            }
        }
        const bytes = std.mem.sliceAsBytes(half);

        self.reserveForWeights(bytes.len);
        const db = try self.createWeightBuffer(bytes.len);
        errdefer self.freeDeviceBuffer(db);
        // Chunked staging upload + visibility barrier (same recipe as
        // weightBuffer, minus the transpose, the layout is built on the CPU).
        const cb = self.nowCmd();
        const chunk: u64 = 256 << 20;
        const mapped = try self.ensureHostBuffer(&self.staging, @min(bytes.len, chunk));
        var off: u64 = 0;
        while (off < bytes.len) {
            const n: u64 = @min(chunk, bytes.len - off);
            @memcpy(mapped[0..@intCast(n)], bytes[@intCast(off)..][0..@intCast(n)]);
            try self.beginCmdBuf(cb);
            const region: vk.BufferCopy = .{ .src_offset = 0, .dst_offset = off, .size = n };
            self.d.CmdCopyBuffer(cb, self.staging.buf, db.buf, 1, @ptrCast(&region));
            const to_shader: vk.BufferMemoryBarrier = .{
                .src_access_mask = vk.Access.transfer_write,
                .dst_access_mask = vk.Access.shader_read,
                .buffer = db.buf,
                .offset = 0,
                .size = vk.WHOLE_SIZE,
            };
            self.d.CmdPipelineBarrier(cb, vk.PipelineStage.transfer, vk.PipelineStage.compute_shader, 0, 0, null, 1, @ptrCast(&to_shader), 0, null);
            try self.submitAndWaitBuf(cb);
            off += n;
        }

        try self.cacheWeight(key, db, bytes.len);
        return db.buf;
    }

    /// Like weightBufferF16From32, but the source is raw bf16 bytes (a dense
    /// bf16 DiT checkpoint) and the bf16 -> f16 conversion + k-major transpose
    /// runs ON THE GPU (bf16_to_f16_coopw): raw bf16 streams to the device once,
    /// then one compute dispatch produces the [k_pad][n_pad] f16 layout the
    /// f16-weight coop GEMM reads, no single-threaded CPU conversion loop (the
    /// bottleneck when a >VRAM model re-streams weights every step). f16 keeps
    /// more mantissa bits than bf16, so the round trip is near-lossless for the
    /// < 1 weight range. Cached by host pointer, same residency accounting.
    fn weightBufferF16FromBf16(self: *Context, w_bytes: []const u8, rows: usize, cols: usize, native: bool) Error!vk.Buffer {
        const key = weightKey(w_bytes, if (native) .bf16_coop else .f16_from_bf16);
        self.use_counter += 1;
        if (self.hitWeight(key)) |e| {
            e.last_use = self.use_counter;
            return e.db.buf;
        }
        std.debug.assert(w_bytes.len == rows * cols * 2);
        // native: keep the weight bf16 (pipe_tr_bf16raw) for the bf16 coop GEMM;
        // else convert to f16 (pipe_tr_bf16w) for the f16 fallback. Both emit a
        // 16-bit k-major [k_pad][n_pad] buffer, so only the pipeline differs.
        const tr_pipe = if (native) self.pipe_tr_bf16raw else self.pipe_tr_bf16w;

        const n_pad = self.coopNPad(rows);
        const k_pad = std.mem.alignForward(usize, cols, 64);
        const total: u64 = @as(u64, k_pad) * n_pad * 2; // f16 out
        self.reserveForWeights(total);
        const db = try self.createWeightBuffer(total);
        errdefer self.freeDeviceBuffer(db);

        // Raw bf16 -> device scratch (chunked through staging), then the
        // convert+transpose dispatch builds the coop f16 layout device-side.
        const cb = self.nowCmd();
        const raw_size = std.mem.alignForward(u64, w_bytes.len, 4);
        try self.ensureDeviceBuffer(&self.raw_dev, raw_size);
        const chunk: u64 = 256 << 20;
        const mapped = try self.ensureHostBuffer(&self.staging, @min(raw_size, chunk));
        var off: u64 = 0;
        while (off < w_bytes.len) {
            const n: u64 = @min(chunk, w_bytes.len - off);
            self.copyWeight(mapped[0..@intCast(n)], w_bytes[@intCast(off)..][0..@intCast(n)]);
            try self.beginCmdBuf(cb);
            const region: vk.BufferCopy = .{ .src_offset = 0, .dst_offset = off, .size = n };
            self.d.CmdCopyBuffer(cb, self.staging.buf, self.raw_dev.buf, 1, @ptrCast(&region));
            try self.submitAndWaitBuf(cb);
            off += n;
        }

        {
            const buf_infos = [2]vk.DescriptorBufferInfo{
                .{ .buffer = self.raw_dev.buf },
                .{ .buffer = db.buf },
            };
            var writes: [2]vk.WriteDescriptorSet = undefined;
            for (&writes, 0..) |*wr, i| {
                wr.* = .{
                    .dst_set = self.desc_set_tr,
                    .dst_binding = @intCast(i),
                    .dst_array_element = 0,
                    .descriptor_count = 1,
                    .descriptor_type = .storage_buffer,
                    .p_image_info = null,
                    .p_buffer_info = @ptrCast(&buf_infos[i]),
                    .p_texel_buffer_view = null,
                };
            }
            self.d.UpdateDescriptorSets(self.device, writes.len, &writes, 0, null);

            const push: TransposePush = .{
                .rows = @intCast(rows),
                .cols = @intCast(cols),
                .stride = @intCast(n_pad),
                .k_pad = @intCast(k_pad),
            };
            try self.beginCmdBuf(cb);
            try self.bind(cb, tr_pipe);
            self.d.CmdBindDescriptorSets(cb, .compute, self.pipeline_layout_tr, 0, 1, @ptrCast(&self.desc_set_tr), 0, null);
            self.d.CmdPushConstants(cb, self.pipeline_layout_tr, vk.ShaderStage.compute, 0, @sizeOf(TransposePush), &push);
            self.d.CmdDispatch(
                cb,
                @intCast(std.math.divCeil(usize, n_pad / 2, tr_wg_x) catch unreachable),
                @intCast(std.math.divCeil(usize, k_pad, tr_wg_y) catch unreachable),
                1,
            );
            const to_shader: vk.BufferMemoryBarrier = .{
                .src_access_mask = vk.Access.shader_write,
                .dst_access_mask = vk.Access.shader_read,
                .buffer = db.buf,
                .offset = 0,
                .size = vk.WHOLE_SIZE,
            };
            self.d.CmdPipelineBarrier(cb, vk.PipelineStage.compute_shader, vk.PipelineStage.compute_shader, 0, 0, null, 1, @ptrCast(&to_shader), 0, null);
            try self.submitAndWaitBuf(cb);
        }

        try self.cacheWeight(key, db, total);
        return db.buf;
    }

    /// Tensor-core GEMM for f32 weights (the VAE convs): B converts once to
    /// zero-padded k-major f16 (cached), the f32 activations convert per
    /// call with the k tail padded (`pad_h16`, since 9*ci is rarely a
    /// multiple of 64), C lands in the column-padded y_pad scratch, and
    /// bias_compact strips the pad and adds the conv bias into `y` at
    /// element offset `y_off`.
    pub fn opMatmulCoopF16W(
        self: *Context,
        y: DeviceBuffer,
        y_off: usize,
        x: DeviceBuffer,
        m: usize,
        w: []const f32,
        rows: usize,
        cols: usize,
        bias: []const f32,
    ) Error!void {
        return self.opMatmulCoopF16WScaled(y, y_off, x, m, w, rows, cols, bias, 1.0);
    }

    /// `opMatmulCoopF16W` with the activation divided by `act_div` before the f16
    /// cast and the GEMM result multiplied back afterwards (the bias is added after
    /// the unscale, so it is passed unscaled). `act_div = 1.0` is `opMatmulCoopF16W`.
    ///
    /// f16's 65504 ceiling is reachable on real checkpoints: an SDXL VAE
    /// decoder's residual stream measures ~4.2e5, so the cast alone produced `inf`,
    /// the next GroupNorm turned that into NaN through its mean, and every SDXL
    /// render at 512² or larger came out solid white with no error. A power-of-two
    /// divisor makes the correction exact (it shifts the exponent only, and f16
    /// keeps all 11 mantissa bits) and free, both halves ride in kernels that
    /// already touch every element. See `sd_vae_gpu`'s `residual_act_div`.
    pub fn opMatmulCoopF16WScaled(
        self: *Context,
        y: DeviceBuffer,
        y_off: usize,
        x: DeviceBuffer,
        m: usize,
        w: []const f32,
        rows: usize,
        cols: usize,
        bias: []const f32,
        act_div: f32,
    ) Error!void {
        return self.opMatmulCoopF16WPrec(y, y_off, x, m, w, rows, cols, bias, act_div);
    }

    /// `opMatmulCoopF16WScaled`, x and y read and written at their own `dt`.
    pub fn opMatmulCoopF16WPrec(
        self: *Context,
        y: DeviceBuffer,
        y_off: usize,
        x: DeviceBuffer,
        m: usize,
        w: []const f32,
        rows: usize,
        cols: usize,
        bias: []const f32,
        act_div: f32,
    ) Error!void {
        const bf = try self.coopOperandBf16(x, y);
        const w_buf = try self.weightBuffer16From32(w, rows, cols, bf);
        return self.coopF16WDispatch(y, y_off, x, m, w_buf, rows, cols, try self.smallBuffer(std.mem.sliceAsBytes(bias)), 0, bf, act_div);
    }

    /// A conv's GEMM on the coop path: `y[m][co]` = `x[m][patchLen]` @ Wᵀ + the `co` f32
    /// at `bias_off` in `bias_buf`, W from `convWeight16`. The operand type follows `from`
    /// rather than `x`: an f32 conv patch gathered from a bf16 chain carries its values.
    pub fn opMatmulCoopConv(
        self: *Context,
        y: DeviceBuffer,
        y_off: usize,
        x: DeviceBuffer,
        from: Dt,
        m: usize,
        cv: ops.conv.Conv2d,
        bias_buf: vk.Buffer,
        bias_off: usize,
        act_div: f32,
    ) Error!void {
        const bf = try self.coopOperandBf16(x.as(from), y);
        const w_buf = try self.convWeight16(cv, bf);
        return self.coopF16WDispatch(y, y_off, x, m, w_buf, cv.co, cv.patchLen(), bias_buf, bias_off, bf, act_div);
    }

    /// Whether a coop GEMM from `x` to `y` runs bf16 operands: when either side is bf16,
    /// since a bf16 chain carries values an f16 operand cannot hold.
    pub fn coopOperandBf16(self: *const Context, x: DeviceBuffer, y: DeviceBuffer) Error!bool {
        const bf = x.dt == .bf16 or y.dt == .bf16;
        if (bf and self.pipe_coop_bf16w == .null_handle) return error.UnsupportedDType;
        std.debug.assert(bf or self.pipe_coop_f16w != .null_handle);
        return bf;
    }


    /// Same f16-weight tensor-core GEMM as opMatmulCoopF16W, but the weight is a
    /// raw bf16 tensor (a dense bf16 DiT block linear). bf16 -> f16 conversion
    /// happens once at upload (weightBufferF16FromBf16, cached); everything else
    /// f16 activations, coop dispatch, bias-compact, is identical, so the
    /// f32 output matches opMatmulCoop's contract and the bf16 DiT can reuse the
    /// backend's f32-operand attention/mlp path unchanged.
    pub fn opMatmulCoopF16Wb(
        self: *Context,
        y: DeviceBuffer,
        y_off: usize,
        x: DeviceBuffer,
        m: usize,
        w_bytes: []const u8,
        rows: usize,
        cols: usize,
        bias: []const f32,
    ) Error!void {
        std.debug.assert(self.pipe_coop_f16w != .null_handle);
        const w_buf = try self.weightBufferF16FromBf16(w_bytes, rows, cols, false);
        return self.coopF16WDispatch(y, y_off, x, m, w_buf, rows, cols, try self.smallBuffer(std.mem.sliceAsBytes(bias)), 0, false, 1.0);
    }

    /// Same f16-weight tensor-core GEMM again, but the weight is a raw f16
    /// tensor, the dtype most SD-family checkpoints ship their UNet linears in
    /// (`sd_unet`'s loader keeps every weight in its checkpoint dtype so a
    /// quantized UNet still runs and `ops.matmul.probe` can attribute the GEMM).
    ///
    /// It reuses the *bf16* transpose pipeline deliberately: `transpose.bf16_coopw`
    /// copies the 16-bit lanes VERBATIM into the k-major coop layout, so it is a
    /// pure permutation and carries f16 bits just as faithfully as bf16 ones. What
    /// makes this the f16 arm rather than the bf16 one is the dispatch flag,
    /// `bf16_ab = false` converts the activation to f16, so both operands are f16.
    pub fn opMatmulCoopF16Wh(
        self: *Context,
        y: DeviceBuffer,
        y_off: usize,
        x: DeviceBuffer,
        m: usize,
        w_bytes: []const u8,
        rows: usize,
        cols: usize,
        bias: []const f32,
    ) Error!void {
        std.debug.assert(self.pipe_coop_f16w != .null_handle);
        const w_buf = try self.weightBufferF16FromBf16(w_bytes, rows, cols, true);
        return self.coopF16WDispatch(y, y_off, x, m, w_buf, rows, cols, try self.smallBuffer(std.mem.sliceAsBytes(bias)), 0, false, 1.0);
    }

    /// Native bf16 twin of opMatmulCoopF16Wb: the raw bf16 weight is kept bf16
    /// (k-major transpose only) and the activation converts f32 -> bf16, so the
    /// bf16 tensor cores consume both operands directly, no f16 round trip.
    /// Requires a bf16 cooperative-matrix config (pipe_coop_bf16w).
    pub fn opMatmulCoopBf16(
        self: *Context,
        y: DeviceBuffer,
        y_off: usize,
        x: DeviceBuffer,
        m: usize,
        w_bytes: []const u8,
        rows: usize,
        cols: usize,
        bias: []const f32,
    ) Error!void {
        std.debug.assert(self.pipe_coop_bf16w != .null_handle);
        const w_buf = try self.weightBufferF16FromBf16(w_bytes, rows, cols, true);
        return self.coopF16WDispatch(y, y_off, x, m, w_buf, rows, cols, try self.smallBuffer(std.mem.sliceAsBytes(bias)), 0, true, 1.0);
    }

    /// Whether the coop GEMM runs bf16 operands on this device, f16 otherwise.
    pub fn coopBf16(self: *const Context) bool {
        return self.pipe_coop_bf16w != .null_handle;
    }

    /// A dense f32, f16 or bf16 `[rows][cols]` weight as the coop GEMM's 16-bit operand,
    /// bf16 when `bf16` and f16 otherwise, cached under the source bytes. A weight
    /// already at the operand width is only transposed; any other pairing is converted
    /// on the host once.
    pub fn weightBufferCoop16(self: *Context, bytes: []const u8, dt: tp_core.dtype.DType, rows: usize, cols: usize, bf16: bool) Error!vk.Buffer {
        switch (dt) {
            // `native` copies the 16-bit lanes verbatim, so it carries f16 bits too.
            .bf16 => return self.weightBufferF16FromBf16(bytes, rows, cols, bf16),
            .f16 => if (!bf16) return self.weightBufferF16FromBf16(bytes, rows, cols, true),
            .f32 => {},
            else => return error.UnsupportedDType,
        }
        var key = weightKey(bytes, if (bf16) .bf16_from_dense else .f16_from_dense);
        key.src = @backingInt(dt);
        self.use_counter += 1;
        if (self.hitWeight(key)) |e| {
            e.last_use = self.use_counter;
            return e.db.buf;
        }
        const wide = transient.alloc(f32, rows * cols) catch return error.OutOfMemory;
        defer transient.free(wide);
        tp_core.safetensors.convertToF32(dt, bytes, wide) catch return error.UnsupportedDType;
        return self.upload16(key, wide, rows, cols, bf16);
    }

    /// The coop GEMM over a prebuilt operand: `y[m][rows] = x @ Wᵀ + bias`, `x` and `y`
    /// at their own dtypes.
    pub fn opMatmulCoopW(self: *Context, y: DeviceBuffer, x: DeviceBuffer, m: usize, w_buf: vk.Buffer, rows: usize, cols: usize, bias: []const f32, bf16: bool) Error!void {
        return self.coopF16WDispatch(y, 0, x, m, w_buf, rows, cols, try self.smallBuffer(std.mem.sliceAsBytes(bias)), 0, bf16, 1.0);
    }

    /// The f32 GEMM over a dense f32, f16 or bf16 `[rows][cols]` weight: `y[m][rows] =
    /// x @ Wᵀ`, `x` and `y` f32. A 16-bit weight is widened once (`weightBufferWidened`).
    pub fn opMatmulF32Dense(self: *Context, y: DeviceBuffer, x: DeviceBuffer, m: usize, bytes: []const u8, dt: tp_core.dtype.DType, rows: usize, cols: usize) Error!void {
        std.debug.assert(x.dt == .f32 and y.dt == .f32);
        const w_buf = if (dt == .f32) try self.weightBuffer(bytes, 4, rows, cols) else try self.weightBufferWidened(bytes, dt, rows, cols);
        return self.opMatmulW(y, 0, x, 0, m, w_buf, false, rows, cols, 1.0, null);
    }

    /// Shared body of the f16/bf16-weight coop GEMM: the weight is already
    /// uploaded as k-major padded 16-bit (`w_buf`); convert x to f16 (or bf16
    /// when `bf16_ab`), run the coop dispatch into the padded scratch, then strip
    /// the pad and add `bias` into `y`.
    ///
    /// `bias_buf` is a device buffer of `rows` f32 rather than a host slice,
    /// because a caller may need a bias that CHANGES between calls: `smallBuffer`
    /// caches by pointer and never re-uploads, so a per-forward vector written
    /// back into the same host array would silently keep the first forward's
    /// values. The SD UNet folds each ResBlock's time-embedding projection into
    /// its convolution bias, which is exactly that case.
    /// NVFP4 GEMM: `y[m][rows] f32 = x[m][cols] f32 @ Wᵀ`, W a packed NVFP4 weight.
    ///
    /// Decodes the 4-bit weight to f16 in the GEMM's own `[k_pad][n_pad]` k-major layout
    /// (one recorded dispatch) and runs the existing f16-weight coop GEMM on it. The
    /// 4-bit form stays resident, which is what NVFP4 is below Blackwell and what
    /// ComfyUI does there too.
    ///
    /// Both inputs go through `weightBuffer`, byte-transposed once at load and cached,
    /// exactly like a dense weight. Not tidiness: the alternative is transposing inside
    /// the per-GEMM decode, whose strided side cost the W4A8 kernel 1757 ms/step before
    /// the same fix. `scales` are already unswizzled by the loader.
    ///
    /// ONE scratch serves every GEMM, so a decode must stay ordered against the GEMM
    /// consuming the previous one. Both are recorded through `opElt`/`opBegin`, which
    /// insert the batch's write->read barrier, but do NOT put a group of these inside
    /// `independent(...)`.
    pub fn opMatmulNvfp4(
        self: *Context,
        y: DeviceBuffer,
        x: DeviceBuffer,
        m: usize,
        packed_bytes: []const u8,
        scales: []const u8,
        levels: []const u8,
        rows: usize,
        cols: usize,
        bias: []const f32,
    ) Error!void {
        std.debug.assert(packed_bytes.len == rows * cols / 2);
        std.debug.assert(scales.len == rows * cols / 16);
        const w_buf = try self.nvfp4Decode(packed_bytes, scales, levels, rows, cols);
        // `bf16_ab = true`: the decode emits bf16 and this converts the ACTIVATION to
        // match. f16 would clip Z-Image's trunk activations at 65504 and render white,
        // see `ops/nvfp4.zig`.
        return self.coopF16WDispatch(y, 0, x, m, w_buf, rows, cols, try self.smallBuffer(std.mem.sliceAsBytes(bias)), 0, true, 1.0);
    }

    /// Bytes of the padded 16-bit k-major layout `coopF16WDispatch` reads, what an NVFP4
    /// or block-quant weight of this shape expands into.
    pub fn kmajor16Bytes(self: *const Context, rows: usize, cols: usize) usize {
        return std.mem.alignForward(usize, cols, 64) * self.coopNPad(rows) * 2;
    }

    /// Decode a packed NVFP4 weight to bf16 in `self.nvfp4_w16` and return it. Public so a
    /// gated device test can check the kernel against `ops.nvfp4.decode` directly.
    pub fn nvfp4Decode(
        self: *Context,
        packed_bytes: []const u8,
        scales: []const u8,
        levels: []const u8,
        rows: usize,
        cols: usize,
    ) Error!vk.Buffer {
        const nblk = cols / 16;
        const n_pad = self.coopNPad(rows);
        const k_pad = std.mem.alignForward(usize, cols, 64);
        try self.ensureDeviceBuffer(&self.nvfp4_w16, self.kmajor16Bytes(rows, cols));
        const p: DeviceBuffer = .{ .buf = try self.weightBuffer(packed_bytes, 1, rows, cols / 2), .mem = .null_handle, .size = 0 };
        const sc: DeviceBuffer = .{ .buf = try self.weightBuffer(scales, 1, rows, nblk), .mem = .null_handle, .size = 0 };
        const lv: DeviceBuffer = .{ .buf = try self.smallBuffer(levels), .mem = .null_handle, .size = 0 };
        // The two inputs share `weightBuffer`'s row stride; the output has its own.
        const sin = std.mem.alignForward(usize, rows, tile_n);
        std.debug.assert(sin % 4 == 0);
        // The dispatch covers the OUTPUT's row quads (n_pad), not the inputs' (sin):
        // the two paddings differ (128 vs tile_n), and sizing by the input leaves the
        // output's row padding unwritten for the GEMM to read as stale.
        const in_quads = sin / 4;
        const out_quads = n_pad / 4;
        const total = (k_pad / 2) * out_quads;
        try self.opElt(.nvfp4_decode_t, p, self.nvfp4_w16, sc, lv, .{
            .u0 = @intCast(total),
            .u1 = @intCast(out_quads),
            .u2 = @intCast(n_pad),
            .u3 = @intCast(rows),
            .u4 = @intCast(cols),
            .u5 = @intCast(in_quads),
            .u6 = 0,
        }, total, 1, 1);
        return self.nvfp4_w16.buf;
    }

    /// Whether this context can decode a packed NVFP4 weight. Needs the decode entry and
    /// the f16-weight coop GEMM it feeds; without both a caller must REFUSE rather than
    /// fall through to the fp8 arm, which would read the packed nibbles as e4m3 and render
    /// a blank image with no error.
    /// The decode emits bf16 and `opMatmulNvfp4` runs the bf16 coop GEMM on it.
    pub fn hasNvfp4Decode(self: *const Context) bool {
        return self.pipe_coop_bf16w != .null_handle;
    }

    /// Padded N (output-column) extent of the f16 coop GEMM. EVERY producer of a
    /// k-major weight the GEMM reads must use this, not a literal: the shader is told
    /// this value as its row stride, so a producer that pads to a different multiple
    /// lays the weight out at offsets the GEMM does not read. That divergence is not a
    /// crash, it is a wrong image, and it only appears once the wg tile stops being 128.
    fn coopNPad(self: *const Context, rows: usize) usize {
        return std.mem.alignForward(usize, rows, self.coop_wg_n);
    }

    /// Rebuild the f16-weight coop GEMM at a different warp tile, replacing the live
    /// pipeline (and the native-bf16 twin, which shares the geometry). Exists because
    /// the fast tile cannot be derived from any Vulkan query — there is none for the
    /// register budget per lane, which is what decides it — so it is measured on the
    /// device, and measuring means running each candidate. `tune-coop` drives this.
    ///
    /// Rejects a tile the device cannot express rather than building a broken kernel.
    /// On failure the previous pipeline is still the live one.
    pub fn setCoopWarpTile(self: *Context, gpa: std.mem.Allocator, wm: u32, wn: u32) Error!void {
        if (self.pipe_coop_f16w == .null_handle) return error.NoSuitableDevice;
        if (!coopTileFits(wm, wn, self.coop_m, self.coop_n, self.max_shared_bytes, self.max_wg_invocations))
            return error.UnsupportedDType;

        // Build both replacements before destroying anything, so a failure part-way
        // leaves the context on its previous, working tile.
        var new_f16w: vk.ShaderModule = .null_handle;
        var new_f16w_pipe: vk.Pipeline = .null_handle;
        var new_bf16w: vk.ShaderModule = .null_handle;
        var new_bf16w_pipe: vk.Pipeline = .null_handle;
        var new_q_sh: [2]vk.ShaderModule = .{ .null_handle, .null_handle };
        var new_q_pipe: [2]vk.Pipeline = .{ .null_handle, .null_handle };
        errdefer {
            if (new_f16w_pipe != .null_handle) self.d.DestroyPipeline(self.device, new_f16w_pipe, null);
            if (new_f16w != .null_handle) self.d.DestroyShaderModule(self.device, new_f16w, null);
            if (new_bf16w_pipe != .null_handle) self.d.DestroyPipeline(self.device, new_bf16w_pipe, null);
            if (new_bf16w != .null_handle) self.d.DestroyShaderModule(self.device, new_bf16w, null);
            for (new_q_pipe) |pq| if (pq != .null_handle) self.d.DestroyPipeline(self.device, pq, null);
            for (new_q_sh) |sq| if (sq != .null_handle) self.d.DestroyShaderModule(self.device, sq, null);
        }
        const sg: ?u32 = if (self.coop_pinned_subgroup != 0) self.coop_pinned_subgroup else null;
        {
            const code = try coopmat.buildGemmShared(gpa, true, false, false, false, false, self.coop_m, self.coop_n, wm, wn, self.max_shared_bytes, null);
            defer gpa.free(code);
            new_f16w = try createModule(gpa, &self.d, self.device, self.module_rules, "coop GEMM, f16 weights", code) orelse return error.KernelExceedsDevice;
            _ = try createCoopPipe(self.io, &self.d, self.device, self.pipe_cache, self.has_feedback, new_f16w, self.pipeline_layout, sg, &new_f16w_pipe);
        }
        if (self.pipe_coop_bf16w != .null_handle) {
            const code = try coopmat.buildGemmShared(gpa, true, false, false, false, true, self.coop_m, self.coop_n, wm, wn, self.max_shared_bytes, null);
            defer gpa.free(code);
            new_bf16w = try createModule(gpa, &self.d, self.device, self.module_rules, "coop GEMM, bf16", code) orelse return error.KernelExceedsDevice;
            _ = try createCoopPipe(self.io, &self.d, self.device, self.pipe_cache, self.has_feedback, new_bf16w, self.pipeline_layout, sg, &new_bf16w_pipe);
        }
        // Inline-quant GEMMs: one B column per thread needs WGN == THREADS (wn == 64
        // on the 4-warp grid).
        if (wn == 64) {
            inline for ([_]coopmat.QuantKind{ .q4_k, .q5_k }, 0..) |qk, qi| {
                const qname = switch (qk) {
                    .q4_k => "coop GEMM, q4_k inline",
                    .q5_k => "coop GEMM, q5_k inline",
                    .q6_k => "coop GEMM, q6_k inline",
                };
                const code = try coopmat.buildGemmSharedQuant(gpa, qk, self.coop_m, self.coop_n, wm, wn, self.max_shared_bytes);
                defer gpa.free(code);
                new_q_sh[qi] = try createModule(gpa, &self.d, self.device, self.module_rules, qname, code) orelse return error.KernelExceedsDevice;
                _ = try createCoopPipe(self.io, &self.d, self.device, self.pipe_cache, self.has_feedback, new_q_sh[qi], self.pipeline_layout, sg, &new_q_pipe[qi]);
            }
        }

        self.d.DestroyPipeline(self.device, self.pipe_coop_f16w, null);
        self.d.DestroyShaderModule(self.device, self.shader_coop_f16w, null);
        self.pipe_coop_f16w = new_f16w_pipe;
        self.shader_coop_f16w = new_f16w;
        if (new_bf16w_pipe != .null_handle) {
            self.d.DestroyPipeline(self.device, self.pipe_coop_bf16w, null);
            self.d.DestroyShaderModule(self.device, self.shader_coop_bf16w, null);
            self.pipe_coop_bf16w = new_bf16w_pipe;
            self.shader_coop_bf16w = new_bf16w;
        }
        for (self.pipe_coop_q[0..2], 0..) |pq, qi| {
            if (pq != .null_handle) self.d.DestroyPipeline(self.device, pq, null);
            if (self.shader_coop_q[qi] != .null_handle) self.d.DestroyShaderModule(self.device, self.shader_coop_q[qi], null);
            self.pipe_coop_q[qi] = new_q_pipe[qi];
            self.shader_coop_q[qi] = new_q_sh[qi];
        }
        self.dropConvCoop();
        // The padded extents move with the tile, and every k-major weight already
        // cached was laid out for the OLD coopNPad. Drop the cache so each is rebuilt.
        self.coop_wg_m = 2 * wm;
        self.coop_wg_n = 2 * wn;
        // Also empties the weight cache.
        self.verifyGemms();
    }

    pub fn coopCacheKey(self: *const Context) []const u8 {
        return self.cache_key[0..self.cache_key_len];
    }

    /// Known-answer checks of the GEMM pipelines this device built: a small product of
    /// integers through each, against the host. One that answers wrong is destroyed, with
    /// every pipeline built the same way, so the routes read it as missing and fall back
    /// rather than render garbage on a driver nobody here has run. Runs after init and
    /// after a re-tile, and leaves nothing cached, so no later weight can be served the
    /// test's upload from a recycled address.
    pub fn verifyGemms(self: *Context) void {
        defer self.evictWeights();
        const Check = struct { name: []const u8, pipes: []const *vk.Pipeline, run: *const fn (*Context) Error!bool, flush: bool = false };
        const checks = [_]Check{
            .{ .name = "coop GEMM, f16 weights", .pipes = &.{&self.pipe_coop_f16w}, .run = gemmCheckF16W },
            .{ .name = "coop GEMM, bf16", .pipes = &.{&self.pipe_coop_bf16w}, .run = gemmCheckBf16W },
            .{ .name = "coop GEMM, fp8", .pipes = &.{ &self.pipe_coop, &self.pipe_coop_c16 }, .run = gemmCheckFp8 },
            .{ .name = "coop GEMM, fp8 at a checkpoint's weight scale", .pipes = &.{ &self.pipe_coop, &self.pipe_coop_c16 }, .run = gemmCheckFp8Subnormal, .flush = true },
            .{ .name = "coop GEMM, f16 C", .pipes = &.{&self.pipe_coop_c16}, .run = gemmCheckC16 },
            .{ .name = "coop int8 GEMM", .pipes = &.{&self.pipe_coop_i8}, .run = gemmCheckI8Reg },
            .{ .name = "coop int8 shared GEMM", .pipes = &.{ &self.pipe_coop_i8_sh, &self.pipe_coop_i8_fs, &self.pipe_coop_i8_fs16 }, .run = gemmCheckI8Shared },
        };
        var flushes = false;
        for (checks) |c| {
            if (c.pipes[0].* == .null_handle) continue;
            // The forced arms drop the folded fp8 GEMM as a flushing device would.
            const ok = !(c.flush and (force_fp8_wide or force_fp8_f32)) and (c.run(self) catch false);
            if (ok) continue;
            if (c.flush) {
                // The plain fp8 check passed, so the multiply works and only the folded
                // scale's subnormals were lost: what `opMatmulFp8Wide` avoids.
                flushes = !force_fp8_f32;
            } else {
                std.log.warn("vulkan: {s} failed its known-answer check on this device; it is not used", .{c.name});
                self.gemm_check_failed = true;
            }
            _ = self.d.DeviceWaitIdle(self.device);
            for (c.pipes) |p| {
                if (p.* != .null_handle) self.d.DestroyPipeline(self.device, p.*, null);
                p.* = .null_handle;
            }
        }
        if (flushes and self.pipe_coop_f16w != .null_handle) {
            self.fp8_wide = true;
            if ((gemmCheckFp8(self) catch false) and (gemmCheckFp8Subnormal(self) catch false)) {
                std.log.info("vulkan: this device's coop multiply flushes f16 subnormals; fp8 runs as f16 weights on the f16-weight GEMM", .{});
            } else {
                std.log.warn("vulkan: coop GEMM, fp8 as f16 weights failed its known-answer check on this device; it is not used", .{});
                self.gemm_check_failed = true;
                self.fp8_wide = false;
            }
        }
    }

    /// DIAGNOSTIC (`TP_VK_FP8_WIDE`): treat the device as flushing f16 subnormals, so a
    /// card that keeps them can run and time `opMatmulFp8Wide`.
    pub var force_fp8_wide = false;
    /// DIAGNOSTIC (`TP_VK_FP8_F32`): no fp8 coop GEMM at all, so fp8 takes the f32 GEMM,
    /// as a flushing device did before `fp8_wide`: the arm that one is timed against.
    pub var force_fp8_f32 = false;

    /// The product the checks hold a GEMM to: integers small enough that every
    /// operand format holds them exactly and an f32 sum is exact.
    const gemm_check = struct {
        const m = 32;
        const m_pad = 128;
        const cols = 64;
        const rows = 256; // a multiple of every fp8 workgroup width
        fn x(t: usize, k: usize) f32 {
            return @floatFromInt(@as(i32, @intCast((t * 7 + k * 3) % 9)) - 4);
        }
        fn w(r: usize, k: usize) f32 {
            return @floatFromInt(@as(i32, @intCast((r * 5 + k) % 7)) - 3);
        }
        fn want(t: usize, r: usize) f32 {
            var sum: f32 = 0;
            for (0..cols) |k| sum += x(t, k) * w(r, k);
            return sum;
        }
        fn weights(gpa: std.mem.Allocator) ![]f32 {
            const ws = try gpa.alloc(f32, rows * cols);
            for (0..rows) |r| for (0..cols) |k| {
                ws[r * cols + k] = w(r, k);
            };
            return ws;
        }
        fn acts(gpa: std.mem.Allocator) ![]f32 {
            const xs = try gpa.alloc(f32, m * cols);
            for (0..m) |t| for (0..cols) |k| {
                xs[t * cols + k] = x(t, k);
            };
            return xs;
        }
        /// `y` is `[m or more][rows]` f32.
        fn matches(y: []const f32) bool {
            for (0..m) |t| for (0..rows) |r| {
                if (y[t * rows + r] != want(t, r)) return false;
            };
            return true;
        }
        /// The e4m3 byte holding `v` exactly.
        fn e4m3(v: f32) u8 {
            for (0..256) |b| if (tp_core.dtype.f8e4m3ToF32(@intCast(b)) == v) return @intCast(b);
            unreachable;
        }
    };

    /// Runs `gemm` (which writes f32 `[m][rows]` into the buffer it is handed) on the
    /// check's activations and compares.
    fn gemmCheckF32Out(self: *Context, gemm: *const fn (*Context, DeviceBuffer, DeviceBuffer, []const f32) Error!void) Error!bool {
        const G = gemm_check;
        const xs = G.acts(self.gpa) catch return error.OutOfMemory;
        defer self.gpa.free(xs);
        const ws = G.weights(self.gpa) catch return error.OutOfMemory;
        defer self.gpa.free(ws);
        var x_d = try self.tensorCreate(xs.len * 4);
        defer self.tensorDestroy(&x_d);
        try self.tensorUpload(x_d, std.mem.sliceAsBytes(xs));
        var y_d = try self.tensorCreate(G.m_pad * G.rows * 4);
        defer self.tensorDestroy(&y_d);
        try gemm(self, y_d, x_d, ws);
        const y = self.gpa.alloc(f32, G.m_pad * G.rows) catch return error.OutOfMemory;
        defer self.gpa.free(y);
        try self.tensorDownload(y_d, std.mem.sliceAsBytes(y));
        return G.matches(y);
    }

    fn gemmCheckF16W(self: *Context) Error!bool {
        return self.gemmCheckF32Out(struct {
            fn run(c: *Context, y: DeviceBuffer, x: DeviceBuffer, ws: []const f32) Error!void {
                try c.opMatmulCoopF16W(y, 0, x, gemm_check.m, ws, gemm_check.rows, gemm_check.cols, &c.check_bias);
            }
        }.run);
    }

    fn gemmCheckBf16W(self: *Context) Error!bool {
        return self.gemmCheckF32Out(struct {
            fn run(c: *Context, y: DeviceBuffer, x: DeviceBuffer, ws: []const f32) Error!void {
                const wb = c.gpa.alloc(u8, ws.len * 2) catch return error.OutOfMemory;
                defer c.gpa.free(wb);
                tp_core.dtype.f32ToBf16Row(ws, wb);
                try c.opMatmulCoopBf16(y, 0, x, gemm_check.m, wb, gemm_check.rows, gemm_check.cols, &c.check_bias);
            }
        }.run);
    }

    /// Static, because a bias reaches the device by host pointer (`smallBuffer`).
    /// The fp8 GEMM the checks hold to the known answer: whichever build this device runs.
    fn fp8CheckGemm(self: *Context, y: DeviceBuffer, x: DeviceBuffer, wb: []const u8, scale: f32) Error!void {
        const G = gemm_check;
        if (self.fp8_wide) return self.opMatmulFp8Wide(y, 0, x, G.m, wb, G.rows, G.cols, scale, &self.check_bias);
        return self.opMatmulCoop(y, x, G.m, G.m_pad, wb, G.rows, G.cols, scale);
    }

    fn gemmCheckFp8(self: *Context) Error!bool {
        return self.gemmCheckF32Out(struct {
            fn run(c: *Context, y: DeviceBuffer, x: DeviceBuffer, ws: []const f32) Error!void {
                const wb = c.gpa.alloc(u8, ws.len) catch return error.OutOfMemory;
                defer c.gpa.free(wb);
                for (ws, wb) |v, *b| b.* = gemm_check.e4m3(v);
                try c.fp8CheckGemm(y, x, wb, 1.0);
            }
        }.run);
    }

    /// A weight scale of 2^-17 folds the activations into f16 subnormals, where a real
    /// checkpoint's 1e-3 scale puts many of them; every product and partial sum stays
    /// exact, so the result is exact only where the device keeps subnormals.
    fn gemmCheckFp8Subnormal(self: *Context) Error!bool {
        const G = gemm_check;
        const scale = std.math.ldexp(@as(f32, 1), -17);
        const xs = G.acts(self.gpa) catch return error.OutOfMemory;
        defer self.gpa.free(xs);
        const ws = G.weights(self.gpa) catch return error.OutOfMemory;
        defer self.gpa.free(ws);
        const wb = self.gpa.alloc(u8, ws.len) catch return error.OutOfMemory;
        defer self.gpa.free(wb);
        for (ws, wb) |v, *b| b.* = G.e4m3(v);
        var x_d = try self.tensorCreate(xs.len * 4);
        defer self.tensorDestroy(&x_d);
        try self.tensorUpload(x_d, std.mem.sliceAsBytes(xs));
        var y_d = try self.tensorCreate(G.m_pad * G.rows * 4);
        defer self.tensorDestroy(&y_d);
        try self.fp8CheckGemm(y_d, x_d, wb, scale);
        const y = self.gpa.alloc(f32, G.m_pad * G.rows) catch return error.OutOfMemory;
        defer self.gpa.free(y);
        try self.tensorDownload(y_d, std.mem.sliceAsBytes(y));
        for (0..G.m) |t| for (0..G.rows) |r| {
            if (y[t * G.rows + r] == G.want(t, r) * scale) continue;
            // The wide route stages nothing in `x_h16` to inspect.
            if (self.fp8_wide) return false;
            // Which half lost them: the f32 to f16 conversion or the multiply.
            const h = self.gpa.alloc(f16, G.m * G.cols) catch return false;
            defer self.gpa.free(h);
            try self.tensorDownload(try self.view(self.x_h16, 0, h.len * 2), std.mem.sliceAsBytes(h));
            var kept = true;
            for (xs, h) |v, got| kept = kept and got == @as(f16, @floatCast(v * scale));
            std.log.warn("vulkan: f16 subnormals are lost in the {s}", .{if (kept) "fp8 coop multiply" else "f32 to f16 conversion"});
            return false;
        };
        return true;
    }

    /// The fp8 GEMM storing f16, on activations already in f16.
    fn gemmCheckC16(self: *Context) Error!bool {
        const G = gemm_check;
        const x16 = self.gpa.alloc(f16, G.m_pad * G.cols) catch return error.OutOfMemory;
        defer self.gpa.free(x16);
        @memset(x16, 0);
        for (0..G.m) |t| for (0..G.cols) |k| {
            x16[t * G.cols + k] = @floatCast(G.x(t, k));
        };
        const wb = self.gpa.alloc(u8, G.rows * G.cols) catch return error.OutOfMemory;
        defer self.gpa.free(wb);
        for (0..G.rows) |r| for (0..G.cols) |k| {
            wb[r * G.cols + k] = G.e4m3(G.w(r, k));
        };
        var x_d = try self.tensorCreate(x16.len * 2);
        defer self.tensorDestroy(&x_d);
        try self.tensorUpload(x_d, std.mem.sliceAsBytes(x16));
        var y_d = try self.tensorCreate(G.m_pad * G.rows * 2);
        defer self.tensorDestroy(&y_d);
        try self.opMatmulCoopH16(y_d, x_d, G.m_pad, wb, G.rows, G.cols, true);
        const y16 = self.gpa.alloc(f16, G.m_pad * G.rows) catch return error.OutOfMemory;
        defer self.gpa.free(y16);
        try self.tensorDownload(y_d, std.mem.sliceAsBytes(y16));
        for (0..G.m) |t| for (0..G.rows) |r| {
            if (@as(f32, y16[t * G.rows + r]) != @as(f32, @as(f16, @floatCast(G.want(t, r))))) return false;
        };
        return true;
    }

    /// The raw int8 GEMM at a shape `opMatmulCoopI8` gives to the kernel under test:
    /// `m` 64 takes the register-tiled one, 128 the shared-memory one.
    fn gemmCheckI8(self: *Context, m: usize) Error!bool {
        const G = gemm_check;
        const n: usize = if (m == 64) 64 else 128;
        const xb = self.gpa.alloc(i8, m * G.cols) catch return error.OutOfMemory;
        defer self.gpa.free(xb);
        for (0..m) |t| for (0..G.cols) |k| {
            xb[t * G.cols + k] = @intFromFloat(G.x(t, k));
        };
        const wb = self.gpa.alloc(i8, n * G.cols) catch return error.OutOfMemory;
        defer self.gpa.free(wb);
        for (0..n) |r| for (0..G.cols) |k| {
            wb[r * G.cols + k] = @intFromFloat(G.w(r, k));
        };
        var x_d = try self.tensorCreate(xb.len);
        defer self.tensorDestroy(&x_d);
        try self.tensorUpload(x_d, std.mem.sliceAsBytes(xb));
        var y_d = try self.tensorCreate(m * n * 4);
        defer self.tensorDestroy(&y_d);
        try self.opMatmulCoopI8(y_d, x_d, m, null, std.mem.sliceAsBytes(wb), n, G.cols);
        const y = self.gpa.alloc(i32, m * n) catch return error.OutOfMemory;
        defer self.gpa.free(y);
        try self.tensorDownload(y_d, std.mem.sliceAsBytes(y));
        for (0..m) |t| for (0..n) |r| {
            var want: i32 = 0;
            for (0..G.cols) |k| want += @as(i32, xb[t * G.cols + k]) * wb[r * G.cols + k];
            if (y[t * n + r] != want) return false;
        };
        return true;
    }

    fn gemmCheckI8Reg(self: *Context) Error!bool {
        return self.gemmCheckI8(64);
    }

    fn gemmCheckI8Shared(self: *Context) Error!bool {
        return self.gemmCheckI8(128);
    }

    /// One-off screen for the coop warp tiles on a device that has never been measured.
    /// Deliberately a SCREEN, not `tune-coop`: small shapes and few iterations, because
    /// this runs inside init and the full sweep takes minutes on a slow device. It reliably
    /// finds the large effect (an untuned Alchemist is ~15-18x off) and leaves the last
    /// ~1.5x, which needs careful multi-shape timing, to the explicit command.
    ///
    /// Best effort throughout: any failure leaves the tile that was already resolved.
    fn screenCoopTiles(self: *Context, gpa: std.mem.Allocator) void {
        const t_start = std.Io.Clock.real.now(self.io);
        // How much better than the 64x64 default a tile must measure before this coarse
        // screen will switch to it. Deliberately far from 1.0: the screen exists to catch
        // the large effect (an untuned Alchemist is 15-18x off), and it cannot resolve small
        // differences from one tiny shape -- measured on a 3090 it ranks int8 64x32 ahead of
        // 64x64, which the full sweep shows is 14% WORSE. A shave the screen cannot see is
        // `tune-coop`'s job; picking the wrong tile here would be a silent regression.
        const screen_win: f64 = 0.6;
        // f16: no divisibility requirement, the dispatch pads. One narrow-m and one wide-m
        // shape, since the tile that suits a 512-row GEMM is not always the one that suits
        // a 4096-row one.
        const F = struct { m: usize, rows: usize, cols: usize };
        const fshapes = [_]F{ .{ .m = 512, .rows = 1280, .cols = 1280 }, .{ .m = 4096, .rows = 640, .cols = 1152 } };
        if (self.pipe_coop_f16w != .null_handle) blk: {
            var cbuf: [9][2]u32 = undefined;
            const cands = coopTileCandidates(self.coop_m, self.coop_n, self.max_shared_bytes, self.max_wg_invocations, &cbuf);
            if (cands.len < 2) break :blk;
            var max_x: usize = 0;
            var max_y: usize = 0;
            for (fshapes) |sh| {
                max_x = @max(max_x, sh.m * sh.cols);
                max_y = @max(max_y, sh.m * sh.rows);
            }
            var x_d = self.tensorCreate(max_x * 4) catch break :blk;
            defer self.tensorDestroy(&x_d);
            var y_d = self.tensorCreate(max_y * 4) catch break :blk;
            defer self.tensorDestroy(&y_d);
            var w_of: [fshapes.len][]u16 = undefined;
            var made: usize = 0;
            defer for (w_of[0..made]) |w| gpa.free(w);
            for (fshapes, 0..) |sh, i| {
                w_of[i] = gpa.alloc(u16, sh.rows * sh.cols) catch break :blk;
                made = i + 1;
                @memset(w_of[i], 0x3000); // ~0.125 in f16; the values do not matter, the timing does
            }
            const bias = gpa.alloc(f32, 1280) catch break :blk;
            defer gpa.free(bias);
            @memset(bias, 0);

            // Warm up BEFORE timing anything. A GPU that idles its clocks otherwise makes
            // whichever candidate is measured first look slow, and the first candidate is
            // the 64x64 default, so a cold screen actively picks the wrong tile.
            for (0..8) |_| {
                self.beginBatch() catch break;
                for (fshapes, 0..) |sh, i| self.opMatmulCoopF16Wh(y_d, 0, x_d, sh.m, std.mem.sliceAsBytes(w_of[i]), sh.rows, sh.cols, bias[0..sh.rows]) catch {};
                self.endBatch() catch break;
            }
            // Two independent passes. A single pass here is not stable enough to rank at
            // all -- back-to-back runs of an earlier version disagreed about which tile won
            // -- so a candidate has to beat the default by the margin in BOTH passes before
            // it is taken. An unstable measurement then degrades to the default instead of
            // committing to a guess.
            var pass: [2][9]f64 = @splat(@splat(std.math.inf(f64)));
            for (0..2) |pi| for (cands, 0..) |c, ci| {
                self.setCoopWarpTile(gpa, c[0], c[1]) catch continue;
                for (0..5) |it| {
                    const t0 = std.Io.Clock.real.now(self.io);
                    self.beginBatch() catch break;
                    for (fshapes, 0..) |sh, i| self.opMatmulCoopF16Wh(y_d, 0, x_d, sh.m, std.mem.sliceAsBytes(w_of[i]), sh.rows, sh.cols, bias[0..sh.rows]) catch {};
                    self.endBatch() catch break;
                    const el = @as(f64, @floatFromInt(std.Io.Clock.real.now(self.io).nanoseconds - t0.nanoseconds)) / 1e6;
                    if (it >= 2) pass[pi][ci] = @min(pass[pi][ci], el); // early passes upload/transpose
                }
            };
            var best = pickScreened(cands, &pass, screen_win);
            if (best[0] == 64 and best[1] == 64 and coopTileFits(48, 64, self.coop_m, self.coop_n, self.max_shared_bytes, self.max_wg_invocations))
                best = .{ 48, 64 };
            self.setCoopWarpTile(gpa, best[0], best[1]) catch {};
            self.screen_f16 = best;
        }

        // int8: m and rows must divide the wg tile and cols the k step, so use multiples
        // of 128 and 64 that every candidate can express.
        if (self.pipe_coop_i8_sh != .null_handle) blk: {
            const nwarps = self.coopI8Warps();
            var cbuf: [9][2]u32 = undefined;
            const cands = coopI8TileCandidates(self.coop_i8_m, self.coop_i8_n, nwarps, self.max_shared_bytes, self.max_wg_invocations, &cbuf);
            if (cands.len < 2) break :blk;
            const m: usize = 512;
            const rows: usize = 1280;
            const cols: usize = 1280;
            var x_d = self.tensorCreate(m * cols) catch break :blk;
            defer self.tensorDestroy(&x_d);
            var y_d = self.tensorCreate(m * rows * 4) catch break :blk;
            defer self.tensorDestroy(&y_d);
            const wb = gpa.alloc(u8, rows * cols) catch break :blk;
            defer gpa.free(wb);
            @memset(wb, 3);

            for (0..8) |_| {
                self.beginBatch() catch break;
                self.opMatmulCoopI8(y_d, x_d, m, null, wb, rows, cols) catch {};
                self.endBatch() catch break;
            }
            var pass: [2][9]f64 = @splat(@splat(std.math.inf(f64)));
            for (0..2) |pi| for (cands, 0..) |c, ci| {
                self.setCoopI8WarpTile(gpa, c[0], c[1]) catch continue;
                for (0..5) |it| {
                    const t0 = std.Io.Clock.real.now(self.io);
                    self.beginBatch() catch break;
                    self.opMatmulCoopI8(y_d, x_d, m, null, wb, rows, cols) catch {};
                    self.endBatch() catch break;
                    const el = @as(f64, @floatFromInt(std.Io.Clock.real.now(self.io).nanoseconds - t0.nanoseconds)) / 1e6;
                    if (it >= 2) pass[pi][ci] = @min(pass[pi][ci], el);
                }
            };
            const best = pickScreened(cands, &pass, screen_win);
            self.setCoopI8WarpTile(gpa, best[0], best[1]) catch {};
            self.screen_i8 = best;
        }

        const took = @as(f64, @floatFromInt(std.Io.Clock.real.now(self.io).nanoseconds - t_start.nanoseconds)) / 1e9;
        const f16w = self.screen_f16 orelse [2]u32{ 64, 64 };
        const i8t = self.screen_i8 orelse [2]u32{ 64, 64 };
        std.log.info("coop tiles screened in {d:.1}s: f16 {d}x{d}, int8 {d}x{d} (run `tune-coop` to refine)", .{ took, f16w[0], f16w[1], i8t[0], i8t[1] });
        writeCoopTileCache(self.io, self.coopCacheKey(), f16w, i8t);
    }

    /// Warps per workgroup in the shared int8 GEMM. A compile-time choice in coopmat,
    /// surfaced here so a tuner can derive the wg tile without importing that module.
    pub fn coopI8Warps(_: *const Context) u32 {
        return if (coopmat.coop_i8_warps8) 8 else 4;
    }

    /// int8 twin of `setCoopWarpTile`: rebuild the three shared int8 variants (raw s32,
    /// fused f32, fused f16) at a different warp tile. Same reasoning — the tile is not
    /// derivable from any Vulkan query, so `tune-coop` measures it.
    pub fn setCoopI8WarpTile(self: *Context, gpa: std.mem.Allocator, wm: u32, wn: u32) Error!void {
        if (self.pipe_coop_i8_sh == .null_handle) return error.NoSuitableDevice;
        const nwarps: u32 = if (coopmat.coop_i8_warps8) 8 else 4;
        if (!coopI8TileFits(wm, wn, self.coop_i8_m, self.coop_i8_n, nwarps, self.max_shared_bytes, self.max_wg_invocations))
            return error.UnsupportedDType;

        // Build all three before destroying any, so a mid-way failure leaves the context
        // on its previous working tile.
        var mods: [3]vk.ShaderModule = @splat(.null_handle);
        var pipes: [3]vk.Pipeline = @splat(.null_handle);
        errdefer for (pipes, mods) |pp, mm| {
            if (pp != .null_handle) self.d.DestroyPipeline(self.device, pp, null);
            if (mm != .null_handle) self.d.DestroyShaderModule(self.device, mm, null);
        };
        const sg: ?u32 = if (self.coop_pinned_subgroup != 0) self.coop_pinned_subgroup else null;
        inline for (.{ .{ false, false }, .{ true, false }, .{ true, true } }, 0..) |cfg, i| {
            const code = try coopmat.buildGemmSharedI8(gpa, coopmat.coop_i8_warps8, cfg[0], coopmat.coop_i8_double_buf, cfg[1], self.coop_i8_m, self.coop_i8_n, self.coop_i8_k, wm, wn);
            defer gpa.free(code);
            mods[i] = try createModule(gpa, &self.d, self.device, self.module_rules, "coop int8 shared GEMM", code) orelse return error.KernelExceedsDevice;
            _ = try createCoopPipe(self.io, &self.d, self.device, self.pipe_cache, self.has_feedback, mods[i], self.pipeline_layout, sg, &pipes[i]);
        }

        const old_pipes = [_]vk.Pipeline{ self.pipe_coop_i8_sh, self.pipe_coop_i8_fs, self.pipe_coop_i8_fs16 };
        const old_mods = [_]vk.ShaderModule{ self.shader_coop_i8_sh, self.shader_coop_i8_fs, self.shader_coop_i8_fs16 };
        for (old_pipes, old_mods) |pp, mm| {
            if (pp != .null_handle) self.d.DestroyPipeline(self.device, pp, null);
            if (mm != .null_handle) self.d.DestroyShaderModule(self.device, mm, null);
        }
        self.pipe_coop_i8_sh = pipes[0];
        self.pipe_coop_i8_fs = pipes[1];
        self.pipe_coop_i8_fs16 = pipes[2];
        self.shader_coop_i8_sh = mods[0];
        self.shader_coop_i8_fs = mods[1];
        self.shader_coop_i8_fs16 = mods[2];
        self.coop_i8_wg_m = 2 * wm;
        self.coop_i8_wg_n = (nwarps / 2) * wn;
        // Cached k-major int8 weights were transposed for the previous tile's stride;
        // this also empties the cache.
        self.verifyGemms();
    }

    fn coopF16WDispatch(
        self: *Context,
        y: DeviceBuffer,
        y_off: usize,
        x: DeviceBuffer,
        m: usize,
        w_buf: vk.Buffer,
        rows: usize,
        cols: usize,
        bias_buf: vk.Buffer,
        bias_off: usize,
        bf16_ab: bool,
        /// A divisor across the operand cast, undone in the epilogue, for an activation
        /// too large for f16 (see `opMatmulCoopF16WScaled`); an f16 `x` could not have
        /// held one, so it takes 1.
        act_div: f32,
    ) Error!void {
        return self.coopF16WDispatchOut(y, y_off, x, m, w_buf, rows, cols, bias_buf, bias_off, bf16_ab, act_div, 1.0);
    }

    /// `coopF16WDispatch` with the product multiplied by `out_scale` before the bias.
    fn coopF16WDispatchOut(
        self: *Context,
        y: DeviceBuffer,
        y_off: usize,
        x: DeviceBuffer,
        m: usize,
        w_buf: vk.Buffer,
        rows: usize,
        cols: usize,
        bias_buf: vk.Buffer,
        bias_off: usize,
        bf16_ab: bool,
        act_div: f32,
        out_scale: f32,
    ) Error!void {
        // x and y are read and written at their own `dt`; the GEMM between is f16 (or
        // bf16) operands into an f32 accumulator whatever they are.
        std.debug.assert(x.dt != .f16 or act_div == 1.0);
        // The implicit-GEMM conv's dense variant fuses the bias and the store.
        if (bias_off == 0 and !disable_dense_fused and
            try self.denseCoopFused(y, y_off, x, m, w_buf, rows, cols, bias_buf, bf16_ab, act_div, out_scale)) return;
        return self.coopF16WDispatchRows(y, y_off, x, m, w_buf, rows, cols, bias_buf, bias_off, bf16_ab, act_div, out_scale);
    }

    /// Sends every GEMM `denseCoopFused` would take down the pad + GEMM + compact path,
    /// for A/B measurement and isolation.
    pub var disable_dense_fused = false;

    fn coopF16WDispatchRows(
        self: *Context,
        y: DeviceBuffer,
        y_off: usize,
        x: DeviceBuffer,
        m: usize,
        w_buf: vk.Buffer,
        rows: usize,
        cols: usize,
        bias_buf: vk.Buffer,
        bias_off: usize,
        bf16_ab: bool,
        act_div: f32,
        out_scale: f32,
    ) Error!void {
        const n_pad = try self.coopGemmPad(x, m, w_buf, rows, cols, bf16_ab, act_div);
        const bias_db: DeviceBuffer = .{ .buf = bias_buf, .mem = .null_handle, .size = 0 };
        try self.opElt(eltAt("bias_compact", y.dt), self.y_pad, bias_db, null, y, .{
            .u0 = @intCast(m * rows),
            .u1 = @intCast(rows),
            .u2 = @intCast(n_pad),
            .u3 = @intCast(y_off),
            .u4 = @intCast(bias_off),
            .f0 = act_div * out_scale,
        }, m * rows, 1, 1);
    }

    /// `coopF16WDispatch` accumulating into `dst` rather than storing: `dst[m][rows] +=
    /// scale * x @ Wᵀ`, W a raw bf16 `[rows][cols]`. The LoRA sidecar's B half, which
    /// otherwise stores a delta plane only to read it back for the add.
    pub fn opMatmulCoopAcc(self: *Context, dst: DeviceBuffer, x: DeviceBuffer, m: usize, w_bytes: []const u8, rows: usize, cols: usize, scale: f32) Error!void {
        const bf = self.coopBf16();
        return self.opMatmulCoopAccW(dst, x, m, try self.weightBufferF16FromBf16(w_bytes, rows, cols, bf), rows, cols, bf, scale);
    }

    /// `opMatmulCoopAcc` over a coop operand already built (`weightBufferCoop16`), its
    /// width `bf16` or f16.
    pub fn opMatmulCoopAccW(self: *Context, dst: DeviceBuffer, x: DeviceBuffer, m: usize, w_buf: vk.Buffer, rows: usize, cols: usize, bf16: bool, scale: f32) Error!void {
        const n_pad = try self.coopGemmPad(x, m, w_buf, rows, cols, bf16, 1.0);
        try self.opElt(eltAt("compact_acc", dst.dt), self.y_pad, null, null, dst, .{
            .u0 = @intCast(m * rows),
            .u1 = @intCast(rows),
            .u2 = @intCast(n_pad),
            .f0 = scale,
        }, m * rows, 1, 1);
    }

    /// The padded shape of a coop GEMM, its operand `x_h16` and output `y_pad` grown to it.
    const CoopShape = struct { m_pad: usize, n_pad: usize, k_pad: usize };

    fn coopShape(self: *Context, m: usize, rows: usize, cols: usize) Error!CoopShape {
        const sh: CoopShape = .{
            .m_pad = std.mem.alignForward(usize, m, self.coop_wg_m),
            .n_pad = self.coopNPad(rows),
            .k_pad = std.mem.alignForward(usize, cols, 64),
        };
        try self.ensureStaging(&self.x_h16, sh.m_pad * sh.k_pad * 2);
        try self.ensureDeviceBuffer(&self.y_pad, sh.m_pad * sh.n_pad * 4);
        return sh;
    }

    /// The convert and the GEMM of `coopF16WDispatch`, into `self.y_pad` `[m_pad][n_pad]`;
    /// returns `n_pad`.
    fn coopGemmPad(self: *Context, x: DeviceBuffer, m: usize, w_buf: vk.Buffer, rows: usize, cols: usize, bf16_ab: bool, act_div: f32) Error!usize {
        const sh = try self.coopShape(m, rows, cols);

        // x [m][cols] at `x.dt` -> f16/bf16 [m_pad][k_pad], zeros in both pads. The
        // `act_div` division rides along here and is undone in `bias_compact`; see
        // `opMatmulCoopF16WScaled`.
        try self.padOperand(x, m, cols, sh.m_pad, sh.k_pad, bf16_ab, act_div);
        try self.coopGemmRun(sh, w_buf, bf16_ab);
        return sh.n_pad;
    }

    /// x `[m][cols]` at `x.dt` -> f16/bf16 `[m_pad][k_pad]` in `x_h16`, zeros in both
    /// pads, divided by `act_div`.
    fn padOperand(self: *Context, x: DeviceBuffer, m: usize, cols: usize, m_pad: usize, k_pad: usize, bf16: bool, act_div: f32) Error!void {
        const kind: Elt = if (bf16) eltAt("pad_bf16", x.dt) else eltAt("pad_h16", x.dt);
        try self.opElt(kind, x, null, null, self.x_h16, .{
            .u0 = @intCast(m_pad * k_pad / 2),
            .u1 = @intCast(cols),
            .u2 = @intCast(k_pad),
            .u3 = @intCast(m),
            .f0 = 1.0 / act_div,
        }, m_pad * k_pad / 2, 1, 1);
    }

    /// The coop GEMM over an operand already in `x_h16`, into `y_pad`.
    /// `c[m][n]` (f32) = `a[m][k]` @ `b[k][n]` (f16, both row-major) on the f16-weight
    /// coop GEMM, on the caller's own buffers: m a whole number of `coop_wg_m` tiles, n of
    /// `coop_wg_n`, k of 64. False where the device has no such GEMM.
    pub fn opCoopGemmF16(self: *Context, c: DeviceBuffer, a: DeviceBuffer, b: DeviceBuffer, m: usize, n: usize, k: usize) Error!bool {
        if (self.pipe_coop_f16w == .null_handle) return false;
        std.debug.assert(m % self.coop_wg_m == 0 and n % self.coop_wg_n == 0 and k % 64 == 0);
        const push: [4]u32 = .{ @intCast(m), @intCast(n), @intCast(k), @intCast(n) };
        try self.opBegin();
        const set = self.bindViews(.{ a, a, c, b });
        try self.bind(self.cmd, self.pipe_coop_f16w);
        self.bindSet(self.pipeline_layout, set);
        self.d.CmdPushConstants(self.cmd, self.pipeline_layout, vk.ShaderStage.compute, 0, 16, &push);
        self.dispatch(@intCast(n / self.coop_wg_n), @intCast(m / self.coop_wg_m), 1);
        try self.opEnd();
        return true;
    }

    fn coopGemmRun(self: *Context, sh: CoopShape, w_buf: vk.Buffer, bf16_ab: bool) Error!void {
        const m_pad = sh.m_pad;
        const n_pad = sh.n_pad;
        const k_pad = sh.k_pad;
        const push: [4]u32 = .{ @intCast(m_pad), @intCast(n_pad), @intCast(k_pad), @intCast(n_pad) };
        try self.opBegin();
        const set = self.bindViews(.{ self.x_h16, self.x_h16, self.y_pad, raw(w_buf) });
        try self.bind(self.cmd, if (bf16_ab) self.pipe_coop_bf16w else self.pipe_coop_f16w);
        self.bindSet(self.pipeline_layout, set);
        self.d.CmdPushConstants(self.cmd, self.pipeline_layout, vk.ShaderStage.compute, 0, 16, &push);
        self.dispatch(@intCast(n_pad / self.coop_wg_n), @intCast(m_pad / self.coop_wg_m), 1);
        try self.opEnd();
    }

    /// `coopGemmRun` against a raw row-major block-quant weight (inline dequant B).
    fn coopGemmRunQuant(self: *Context, sh: CoopShape, w_db: DeviceBuffer, kind: coopmat.QuantKind, rows: usize) Error!void {
        const m_pad = sh.m_pad;
        const n_pad = sh.n_pad;
        const k_pad = sh.k_pad;
        const push: [4]u32 = .{ @intCast(m_pad), @intCast(n_pad), @intCast(k_pad), @intCast(rows) };
        try self.opBegin();
        const set = self.bindViews(.{ self.x_h16, self.x_h16, self.y_pad, w_db });
        try self.bind(self.cmd, self.pipe_coop_q[@intFromEnum(kind)]);
        self.bindSet(self.pipeline_layout, set);
        self.d.CmdPushConstants(self.cmd, self.pipeline_layout, vk.ShaderStage.compute, 0, 16, &push);
        self.dispatch(@intCast(n_pad / self.coop_wg_n), @intCast(m_pad / self.coop_wg_m), 1);
        try self.opEnd();
    }

    fn dropConvCoop(self: *Context) void {
        for (&self.conv_coop_pipes, &self.conv_coop_shaders) |*p, *s| {
            if (p.* != .null_handle) self.d.DestroyPipeline(self.device, p.*, null);
            if (s.* != .null_handle) self.d.DestroyShaderModule(self.device, s.*, null);
            p.* = .null_handle;
            s.* = .null_handle;
        }
    }

    /// The narrowest column tile `opConvCoopFused` runs; a conv's `co` must be a whole
    /// number of them.
    pub const conv_coop_wgn_min: u32 = 64;

    /// The column tile a conv `co` wide runs at: 128 where it divides, which reuses each
    /// gathered A slab across twice the columns, else `conv_coop_wgn_min`.
    fn convCoopWgn(co: usize) u32 {
        return if (co % 128 == 0) 128 else conv_coop_wgn_min;
    }

    fn convCoopSlot(bf: bool, out_f32: bool, wgn: u32, src_f32: bool, dense: bool) usize {
        return @as(usize, @intFromBool(dense)) * 16 + @as(usize, @intFromBool(src_f32)) * 8 + @as(usize, @intFromBool(bf)) * 4 + @as(usize, @intFromBool(out_f32)) * 2 + @intFromBool(wgn != conv_coop_wgn_min);
    }

    /// The implicit-GEMM conv pipeline (`coopmat.ConvGemm`) at column tile `wgn`, or null
    /// where the device has no coop GEMM for these operands or cannot build it.
    fn convCoopPipe(self: *Context, bf: bool, out_f32: bool, wgn: u32, src_f32: bool, dense: bool) Error!?vk.Pipeline {
        const base = if (bf) self.pipe_coop_bf16w else self.pipe_coop_f16w;
        if (base == .null_handle) return null;
        const at = convCoopSlot(bf, out_f32, wgn, src_f32, dense);
        const slot = &self.conv_coop_pipes[at];
        if (slot.* != .null_handle) return slot.*;
        const wm = self.coop_wg_m / 2;
        const wn = wgn / 2;
        if (!coopTileFits(wm, wn, self.coop_m, self.coop_n, self.max_shared_bytes, self.max_wg_invocations)) return null;
        const gpa = transient;
        const code = try coopmat.buildGemmShared(gpa, true, false, false, false, bf, self.coop_m, self.coop_n, wm, wn, self.max_shared_bytes, .{ .out_f32 = out_f32, .src_f32 = src_f32, .dense = dense });
        defer gpa.free(code);
        const sh = &self.conv_coop_shaders[at];
        sh.* = try createModule(gpa, &self.d, self.device, self.module_rules, "coop implicit-GEMM conv", code) orelse return null;
        const sg: ?u32 = if (self.coop_pinned_subgroup != 0) self.coop_pinned_subgroup else null;
        // Built after init, so nothing else marks the cache for saving.
        if (try createCoopPipe(self.io, &self.d, self.device, self.pipe_cache, self.has_feedback, sh.*, self.pipeline_layout_e, sg, slot)) self.pipe_cache_dirty = true;
        return slot.*;
    }

    /// The first `m` output positions of a 3x3 convolution from `taps.first` (a whole
    /// number of `coop_wg_m` tiles) as an implicit GEMM (`coopmat.ConvGemm`): `y[p][co]`
    /// = conv(src) + bias, then relu when `relu`. `src` is at the coop operand type or
    /// f32 (cast on load, divided by `act_div` and multiplied back), `y` at the operand
    /// type or f32. False when the device has no pipeline for it; nothing ran then.
    pub fn opConvCoopFused(self: *Context, y: DeviceBuffer, src: DeviceBuffer, m: usize, cv: ops.conv.Conv2d, taps: dual_table.ConvTaps, bias_buf: vk.Buffer, relu: bool, act_div: f32) Error!bool {
        const bf = try self.coopOperandBf16(src, y);
        std.debug.assert(cv.ci % 8 == 0);
        const up = taps.mode == 1;
        const C = coopmat.ConvGemm;
        const push: EltPush = .{
            .u2 = @intCast(cv.ci | taps.src_w << 16),
            .u3 = @intCast(taps.extent_h | (if (up) taps.out_w else taps.src_w) << 16),
            .u4 = @intCast(taps.out_w),
            .u5 = @intCast(taps.first),
            .u6 = (if (up) C.flag_up else 0) | (if (taps.mode == 2) C.flag_stride2 else 0) | (if (relu) C.flag_relu else 0),
        };
        return self.coopFusedRun(y, 0, src, m, try self.convWeight16(cv, bf), cv.co, 9 * cv.ci, push, bias_buf, relu, act_div, bf);
    }

    /// `y[y_off..][m][rows]` = `x[m][cols]` @ Wᵀ * `act_div * out_scale` + bias on the
    /// implicit-GEMM conv's dense variant, for `coopF16WDispatchOut`: `w_buf` its k-major
    /// coop weight, `y` at the operand type or f32. `x` goes in as it is when it already
    /// is a 16-bit operand of whole tiles, and is otherwise cast into `x_h16` the way
    /// `coopGemmPad` casts it. False when it takes none; nothing ran then.
    fn denseCoopFused(self: *Context, y: DeviceBuffer, y_off: usize, x: DeviceBuffer, m: usize, w_buf: vk.Buffer, rows: usize, cols: usize, bias_buf: vk.Buffer, bf: bool, act_div: f32, out_scale: f32) Error!bool {
        const op: Dt = if (bf) .bf16 else .f16;
        if (!(y.dt == op or y.dt == .f32)) return false;
        const m_pad = std.mem.alignForward(usize, m, self.coop_wg_m);
        const k_pad = std.mem.alignForward(usize, cols, 64);
        if (k_pad > 0xffff or self.coopNPad(rows) > 0xffff) return false;
        var src = x;
        if (!(x.dt == op and act_div == 1.0 and cols == k_pad and m == m_pad)) {
            try self.ensureStaging(&self.x_h16, m_pad * k_pad * 2);
            try self.padOperand(x, m, cols, m_pad, k_pad, bf, act_div);
            src = self.x_h16;
            src.dt = op;
        }
        const push: EltPush = .{ .u3 = @intCast(m), .u4 = 1, .u6 = coopmat.ConvGemm.flag_dense };
        return self.coopFusedRun(y, y_off, src, m, w_buf, rows, cols, push, bias_buf, false, act_div * out_scale, bf);
    }

    /// The implicit-GEMM conv over `m` rows (whole `coop_wg_m` tiles unless dense) of K
    /// `k`, into `y` from element `y_off`: `push` carries the spatial words and flags. A `co`
    /// that is not whole column tiles runs over the weight's zero-padded width into
    /// `y_pad`, in bands, and `bias_compact` adds the bias and compacts it. False when
    /// the device has no pipeline for it, or `y_off` is not a bindable offset; nothing
    /// ran then.
    fn coopFusedRun(self: *Context, y: DeviceBuffer, y_off: usize, src: DeviceBuffer, m: usize, w_buf: vk.Buffer, co: usize, k: usize, push_in: EltPush, bias_buf: vk.Buffer, relu: bool, act_div: f32, bf: bool) Error!bool {
        const op: Dt = if (bf) .bf16 else .f16;
        const src32 = src.dt == .f32;
        std.debug.assert((src.dt == op or src32) and (y.dt == op or y.dt == .f32));
        const dense = push_in.u6 & coopmat.ConvGemm.flag_dense != 0;
        std.debug.assert(src32 or dense or act_div == 1.0);
        std.debug.assert(dense or m % self.coop_wg_m == 0);
        std.debug.assert(!(dense and relu));
        const n_pad = self.coopNPad(co);
        // A bf16 result goes through `bias_compact` too: `OpFConvert`'s rounding is the
        // driver's choice, and NVIDIA's f32 to bf16 is not round-to-nearest-even.
        const padded = co % conv_coop_wgn_min != 0 or y.dt == .bf16;
        std.debug.assert(!(padded and relu));
        const width = if (padded) n_pad else co;
        const wgn = convCoopWgn(width);
        const yv = if (padded or y_off == 0) y else self.view(y, y_off * y.dt.bytes(), m * co * y.dt.bytes()) catch |err| switch (err) {
            error.UnalignedView => return false,
            else => return err,
        };
        const pipe = (try self.convCoopPipe(bf, padded or y.dt == .f32, wgn, src32, dense)) orelse return false;
        var push = push_in;
        push.u0 = @intCast(width | n_pad << 16);
        push.u1 = @intCast(std.mem.alignForward(usize, k, 64));
        push.f0 = act_div;
        const tiles_m = std.math.divCeil(usize, m, self.coop_wg_m) catch unreachable;
        if (!padded) {
            try self.convCoopDispatch(pipe, src, raw(bias_buf), yv, w_buf, push, width / wgn, tiles_m);
            return true;
        }
        const zeros = try self.padZeros(n_pad);
        const band = @min(m, @max(self.coop_wg_m, (conv_pad_band_bytes / (n_pad * 4)) / self.coop_wg_m * self.coop_wg_m));
        try self.ensureDeviceBuffer(&self.y_pad, band * n_pad * 4);
        var r0: usize = 0;
        while (r0 < m) : (r0 += band) {
            const rows = @min(band, m - r0);
            push.u5 = push_in.u5 + @as(u32, @intCast(r0));
            if (dense) push.u3 = @intCast(rows);
            try self.convCoopDispatch(pipe, src, raw(zeros), self.y_pad, w_buf, push, width / wgn, std.math.divCeil(usize, rows, self.coop_wg_m) catch unreachable);
            try self.opElt(eltAt("bias_compact", y.dt), self.y_pad, raw(bias_buf), null, y, .{
                .u0 = @intCast(rows * co),
                .u1 = @intCast(co),
                .u2 = @intCast(n_pad),
                .u3 = @intCast(y_off + r0 * co),
                .u4 = 0,
                .f0 = 1.0,
            }, rows * co, 1, 1);
        }
        return true;
    }

    /// `pad_zeros` holding at least `n` f32 zeros. Fresh device memory is not zeroed, so
    /// each allocation is cleared from the host; that happens only when it grows.
    fn padZeros(self: *Context, n: usize) Error!vk.Buffer {
        if (self.pad_zeros.size < n * 4) {
            try self.ensureDeviceBuffer(&self.pad_zeros, n * 4);
            const host = self.gpa.alloc(u8, self.pad_zeros.size) catch return error.OutOfMemory;
            defer self.gpa.free(host);
            @memset(host, 0);
            try self.tensorUpload(self.pad_zeros, host);
        }
        return self.pad_zeros.buf;
    }

    /// `y_pad`'s cap per band of `opConvCoopFused`'s padded columns.
    const conv_pad_band_bytes: usize = 256 << 20;

    fn convCoopDispatch(self: *Context, pipe: vk.Pipeline, src: DeviceBuffer, bias: DeviceBuffer, y: DeviceBuffer, w_buf: vk.Buffer, push: EltPush, gx: usize, gy: usize) Error!void {
        try self.opBegin();
        const set = self.bindViews(.{ src, bias, y, raw(w_buf) });
        try self.bind(self.cmd, pipe);
        self.bindSet(self.pipeline_layout_e, set);
        self.d.CmdPushConstants(self.cmd, self.pipeline_layout_e, vk.ShaderStage.compute, 0, @sizeOf(EltPush), &push);
        self.dispatch(@intCast(gx), @intCast(gy), 1);
        try self.opEnd();
    }

    /// A band of `m` output positions of a 3x3 convolution on the f16 (or bf16) coop
    /// GEMM, its patch gathered straight into the GEMM operand rather than through an
    /// f32 patch and a pad pass. `w` is the repacked `[co][3][3][ci]` weight, `bias_buf`
    /// `co` f32 at `bias_off`; `src` and `y` at their own dtypes, `act_div` as in
    /// `opMatmulCoopF16WScaled`.
    pub fn opConvCoop(
        self: *Context,
        y: DeviceBuffer,
        y_off: usize,
        src: DeviceBuffer,
        m: usize,
        cv: ops.conv.Conv2d,
        taps: dual_table.ConvTaps,
        bias_buf: vk.Buffer,
        bias_off: usize,
        act_div: f32,
    ) Error!void {
        std.debug.assert(src.dt != .f16 or act_div == 1.0);
        std.debug.assert(cv.k == 3 and taps.ci == cv.ci);
        const co = cv.co;
        const cols = 9 * taps.ci;
        const bf = try self.coopOperandBf16(src, y);
        const w_buf = try self.convWeight16(cv, bf);
        const sh = try self.coopShape(m, co, cols);
        const kind: Elt = if (bf) eltAt("im2col_bf16", src.dt) else eltAt("im2col_h16", src.dt);
        const u = taps.push(sh.m_pad, sh.k_pad, m);
        try self.opElt(kind, src, null, null, self.x_h16, .{
            .u0 = u[0],
            .u1 = u[1],
            .u2 = u[2],
            .u3 = u[3],
            .u4 = u[4],
            .u5 = u[5],
            .u6 = u[6],
            .f0 = @floatFromInt(taps.mode),
            .f1 = 1.0 / act_div,
        }, u[0], 1, 1);
        try self.coopGemmRun(sh, w_buf, bf);
        try self.opElt(eltAt("bias_compact", y.dt), self.y_pad, .{ .buf = bias_buf, .mem = .null_handle, .size = 0 }, null, y, .{
            .u0 = @intCast(m * co),
            .u1 = @intCast(co),
            .u2 = @intCast(sh.n_pad),
            .u3 = @intCast(y_off),
            .u4 = @intCast(bias_off),
            .f0 = act_div,
        }, m * co, 1, 1);
    }

    /// Whether the block-quant prefill tensor-core GEMM path is available on
    /// this device (needs the f16-weight coopmat pipeline). When false, callers
    /// fall back to the per-row dequant GEMV for prefill too.
    pub fn hasQuantPrefillGemm(self: *const Context) bool {
        return self.pipe_coop_f16w != .null_handle;
    }

    /// Bytes per weight row for a block-quant dtype at `cols` elements (the
    /// row stride the 32-row-group transpose / dequant kernels assume).
    /// Block-quant formats with no Vulkan decode GEMV: they run through
    /// `opMatmulCoopQuant` at every row count, dequantized per call. Slow, but the
    /// checkpoint loads.
    pub fn dequantOnly(dt: @import("tp_core").dtype.DType) bool {
        return dt.isBlockQuant();
    }

    /// Whether a DUAL row GEMV (kernels/dual/quant.zig) exists for this format,
    /// the body the CUDA arm runs too. Every block quant has one.
    ///
    /// On this backend it is also the FASTEST decode for every one of them, by
    /// 1.06x to 2.88x over whichever hand-written kernel the format otherwise
    /// takes (`TensorPencil vk-gemv-bench`, and BACKEND.md carries the table).
    /// That is the opposite of the CUDA arm, where the hand kernels win by
    /// 1.24x to 1.75x, because these were written against the older
    /// thread-per-row design and its 32-row-group transpose.
    pub fn dualGemv(dt: @import("tp_core").dtype.DType) bool {
        return dt.isBlockQuant();
    }

    /// Whether this dtype's kernels honour `weight_noise`: every block quant, whose
    /// decode is the dual GEMV and whose batched route the dequant expansion, and both
    /// draw it. The CUDA backend's answer is its own.
    pub fn weightNoiseSupported(dt: @import("tp_core").dtype.DType) bool {
        return dualGemv(dt);
    }

    /// The codebook blob the four IQ formats decode through. Null for every format
    /// whose decode is arithmetic, whose kernels leave the table slot unread.
    fn iqTable(self: *Context, dt: @import("tp_core").dtype.DType) Error!?DeviceBuffer {
        switch (dt) {
            // The four grid formats, plus the two that index the 16-value
            // iq4_nl codebook out of the same blob.
            .iq2_xxs, .iq2_xs, .iq3_xxs, .iq3_s, .iq4_nl, .iq4_xs => {},
            else => return null,
        }
        return .{ .buf = try self.constBuffer(&iq_grid.blob), .mem = .null_handle, .size = 0 };
    }

    /// Whether `opEmbedGather` reads an embedding table stored at `dt`.
    pub fn embedGatherSupported(dt: @import("tp_core").dtype.DType) bool {
        return dt.isBlockQuant() or dt == .f32 or dt == .f16 or dt == .bf16;
    }

    /// x[r][i] = scale * embed[ids[r]][i], f32, for the `rows` u32 ids in `ids`; the
    /// table is `cols` wide and keeps its storage dtype on the device, as the raw copy
    /// the dual GEMVs read. The LLM steppers gather on the host instead: this gather
    /// was no faster there, and an untied table would take VRAM.
    pub fn opEmbedGather(self: *Context, dt: @import("tp_core").dtype.DType, x: DeviceBuffer, embed_bytes: []const u8, cols: usize, ids: DeviceBuffer, rows: usize, scale: f32) Error!void {
        // The kernels address the table in u32 bytes (block quants) or elements (dense).
        const span = if (dt.isBlockQuant()) embed_bytes.len else embed_bytes.len / dt.storageBytes(1);
        if (span > std.math.maxInt(u32)) return error.UnsupportedWidth;
        const entry: Elt = switch (dt) {
            inline else => |t| if (comptime !embedGatherSupported(t)) return error.UnsupportedDType else @field(Elt, "embed_gather_" ++ @tagName(t)),
        };
        const tbl = try self.iqTable(dt);
        const w_db = try self.weightRaw(embed_bytes);
        const n = rows * cols;
        // f1 = 0: no weight noise on a lookup.
        try self.opElt(entry, w_db, x, tbl, ids, .{ .u0 = @intCast(n), .u1 = @intCast(cols), .f0 = scale }, n, 1, 1);
    }

    /// The dual decode GEMV: `y[y_off + row] = scale * (dequant(W) @ x)`, one
    /// subgroup per row over the RAW row-major weight, which is the same resident
    /// copy the prefill GEMM dequantizes from.
    /// One f32 activation row rotated into an int8 convrot weight's basis, into the
    /// prep's own rotation scratch (`i8_xr`), for `opI8Gemv`: rotated once, it serves
    /// every linear reading that row and every row slice of one.
    pub fn opRotateRow(self: *Context, x: DeviceBuffer, cols: usize) Error!DeviceBuffer {
        std.debug.assert(cols % convrot.group_size == 0);
        try self.ensureDeviceBuffer(&self.i8_xr, cols * 4);
        try self.opElt(.act_rot_direct, x, self.i8_xr, null, null, .{ .u0 = @intCast(cols) }, cols, 1, 1);
        return self.i8_xr;
    }

    /// int8 convrot linear over ONE f32 activation row, already rotated when the weight
    /// is (`opRotateRow`): the k-split GEMV over the weight in the k-major layout the
    /// weight-only GEMM uploads, so decode and prefill share one copy, scaled per row
    /// in the combine. `rows` a multiple of 4.
    pub fn opI8Gemv(self: *Context, y: DeviceBuffer, y_off: usize, x: DeviceBuffer, partials: DeviceBuffer, w_bytes: []const u8, row_scale: []const f32, rows: usize, cols: usize, nchunk: usize) Error!void {
        try self.opGemvPartial(x, partials, w_bytes, .i8, rows, cols, nchunk);
        try self.opI8Combine(y, y_off, partials, row_scale, rows, nchunk);
    }

    /// `opI8Gemv`'s second half, for a caller batching several partial passes.
    pub fn opI8Combine(self: *Context, y: DeviceBuffer, y_off: usize, partials: DeviceBuffer, row_scale: []const f32, rows: usize, nchunk: usize) Error!void {
        const s_db: DeviceBuffer = .{ .buf = try self.smallBuffer(std.mem.sliceAsBytes(row_scale)), .mem = .null_handle, .size = 0 };
        try self.opElt(.gemv_combine, partials, s_db, null, y, .{
            .u0 = @intCast(rows),
            .u1 = @intCast(nchunk),
            .u2 = @intCast(y_off),
            .u3 = 1,
            .f0 = 1,
        }, rows, 1, 1);
    }

    pub fn opGemvQuantDual(
        self: *Context,
        dt: @import("tp_core").dtype.DType,
        y: DeviceBuffer,
        y_off: usize,
        x: DeviceBuffer,
        w_bytes: []const u8,
        scale: f32,
        rows: usize,
        cols: usize,
    ) Error!void {
        std.debug.assert(cols % dt.blockElems() == 0);
        const entry: Elt = switch (dt) {
            inline else => |t| if (comptime !t.isBlockQuant()) return error.UnsupportedDType else @field(Elt, "gemv_dual_" ++ @tagName(t)),
        };
        const tbl = try self.iqTable(dt);
        const w_db = try self.weightRaw(w_bytes);
        try self.opElt(entry, w_db, x, y, tbl, .{
            .u0 = @intCast(rows),
            .u1 = @intCast(cols),
            .u2 = @intCast(y_off),
            .f0 = scale,
            .u6 = self.noiseKey(w_bytes),
            .f1 = self.weight_noise.sigma(),
        }, (rows + 1) / 2, 1, 1); // two rows a subgroup (`quant.gemvQ2`)
    }

    /// `opGemvQuantDual` over `n <= 4` activation rows `cols` apart, writing output row t
    /// at `y_off + t * y_pitch`; each row bit-identical to a one-row call.
    pub fn opGemvQuantDualN(self: *Context, dt: @import("tp_core").dtype.DType, y: DeviceBuffer, y_off: usize, y_pitch: usize, x: DeviceBuffer, w_bytes: []const u8, scale: f32, rows: usize, cols: usize, n: usize) Error!void {
        std.debug.assert(cols % dt.blockElems() == 0 and n >= 1 and n <= 4);
        const entry: Elt = switch (dt) {
            inline else => |t| if (comptime !t.isBlockQuant()) return error.UnsupportedDType else @field(Elt, "gemv4_dual_" ++ @tagName(t)),
        };
        const tbl = try self.iqTable(dt);
        const w_db = try self.weightRaw(w_bytes);
        try self.opElt(entry, w_db, x, y, tbl, .{
            .u0 = @intCast(rows),
            .u1 = @intCast(cols),
            .u2 = @intCast(y_off),
            .u3 = @intCast(n),
            .u4 = @intCast(y_pitch),
            .f0 = scale,
            .u6 = self.noiseKey(w_bytes),
            .f1 = self.weight_noise.sigma(),
        }, rows, 1, 1);
    }

    /// Stage a decode activation `x` (f32[cols]) as q8_1 blocks in `q8_act`, for any
    /// number of `opGemvQuantDualQ8` against it.
    pub fn opGemvQuantizeX(self: *Context, x: DeviceBuffer, cols: usize) Error!void {
        return self.opGemvQuantizeXRows(x, 1, cols);
    }

    /// `opGemvQuantizeX` for `m` rows of `x`, each in its own segment of `q8_act` (the
    /// one-row layout), for `opGemvQuantDualQ8N`.
    pub fn opGemvQuantizeXRows(self: *Context, x: DeviceBuffer, m: usize, cols: usize) Error!void {
        std.debug.assert(cols % 32 == 0);
        const nblk = cols / 32;
        try self.ensureDeviceBuffer(&self.q8_act, m * (nblk * 8 + cols));
        try self.opElt(.quantize_q8_1, x, self.q8_act, null, null, .{ .u0 = @intCast(m * nblk), .u1 = @intCast(nblk) }, m * nblk, 1, 1);
    }

    /// `opGemvQuantDualQ8` over `n` <= 4 staged rows from `first`, each bit-identical to a
    /// one-row launch: `y[y_off + t * y_pitch + row]`. Needs `OpSDot` (`has_int_dot`).
    pub fn opGemvQuantDualQ8N(self: *Context, dt: @import("tp_core").dtype.DType, y: DeviceBuffer, y_off: usize, y_pitch: usize, w_bytes: []const u8, scale: f32, rows: usize, cols: usize, first: usize, n: usize) Error!void {
        std.debug.assert(self.has_int_dot and cols % dt.blockElems() == 0 and n >= 1 and n <= 4);
        std.debug.assert(self.q8_act.size >= (first + n) * (cols / 32 * 8 + cols));
        const entry: Elt = switch (dt) {
            inline else => |t| if (comptime !t.isBlockQuant()) return error.UnsupportedDType else @field(Elt, "gemv4_dual_" ++ @tagName(t) ++ "_sdot"),
        };
        const tbl = try self.iqTable(dt);
        const w_db = try self.weightRaw(w_bytes);
        try self.opElt(entry, w_db, self.q8_act, y, tbl, .{
            .u0 = @intCast(rows),
            .u1 = @intCast(cols),
            .u2 = @intCast(y_off),
            .u3 = @intCast(n),
            .u4 = @intCast(y_pitch),
            .u5 = @intCast(first),
            .f0 = scale,
            .u6 = self.noiseKey(w_bytes),
            .f1 = self.weight_noise.sigma(),
        }, rows, 1, 1);
    }

    /// Routed experts, one activation row per slot: `y[y_off + s * rows + row] = scale *
    /// dot(W_e[row], x[s / x_div])` for each slot s < `slots`, e the u32 at word s of `y`'s
    /// buffer (where `opMoeRoute` wrote it) and `w_bytes` every expert's weights back to
    /// back. `x` null reads the q8_1 rows `opGemvQuantizeXRows` staged (needs `OpSDot`),
    /// otherwise the f32 rows of `x`. Each row is bit-identical to the one-row launch on
    /// that expert's weights. Runs without weight noise.
    pub fn opGemvExperts(self: *Context, dt: @import("tp_core").dtype.DType, y: DeviceBuffer, y_off: usize, x: ?DeviceBuffer, w_bytes: []const u8, scale: f32, rows: usize, cols: usize, slots: usize, x_div: usize) Error!void {
        std.debug.assert(cols % dt.blockElems() == 0 and slots >= 1 and x_div >= 1);
        std.debug.assert(!self.weight_noise.on());
        if (x == null) std.debug.assert(self.has_int_dot and self.q8_act.size >= (slots - 1) / x_div * (cols / 32 * 10 * 4) + cols / 32 * 10 * 4);
        const entry: Elt = switch (dt) {
            inline else => |t| if (comptime !t.isBlockQuant()) return error.UnsupportedDType else if (x == null)
                @field(Elt, "gemvx_dual_" ++ @tagName(t) ++ "_sdot")
            else
                @field(Elt, "gemvx_dual_" ++ @tagName(t)),
        };
        const tbl = try self.iqTable(dt);
        const w_db = try self.weightRaw(w_bytes);
        const per = dual_table.rowGroups(rows);
        try self.opElt(entry, w_db, x orelse self.q8_act, y, tbl, .{
            .u0 = @intCast(rows),
            .u1 = @intCast(cols),
            .u2 = @intCast(y_off),
            .u3 = @intCast(slots),
            .u4 = @intCast(per),
            .u5 = @intCast(x_div),
            .f0 = scale,
        }, slots * per * dual_table.row_wg / dual_table.host_sg, 1, 1);
    }

    /// `y[y_off + t * rows + row] = scale * dot(W[row], x[t])` for `m` rows of x, W f32
    /// row-major, one subgroup a weight row (`Caps.f32Rows`).
    pub fn opGemvRowsF32(self: *Context, y: DeviceBuffer, y_off: usize, x: DeviceBuffer, w_bytes: []const u8, rows: usize, cols: usize, m: usize, scale: f32) Error!void {
        std.debug.assert(cols % 4 == 0 and w_bytes.len == rows * cols * 4);
        try self.opElt(.gemv_rows_f32, try self.weightRaw(w_bytes), x, y, null, .{
            .u0 = @intCast(rows),
            .u1 = @intCast(cols),
            .u2 = @intCast(y_off),
            .u3 = @intCast(m),
            .u4 = @intCast(rows),
            .f0 = scale,
        }, rows, 1, 1);
    }

    pub const MoeGating = enum(u32) { sigmoid = 0, softmax = 1 };

    /// Route `seq` rows of `logits` (`n_experts` wide) to their `used` best experts by gate
    /// plus `bias`, on the device: ids as u32 words at `out[ids_off + t * used ..]`, weights
    /// at `out[w_off + t * used ..]`, normalized to their sum when `normalize`, times
    /// `scale`. The selection is `k2_horizon.route`'s.
    pub fn opMoeRoute(self: *Context, logits: DeviceBuffer, bias: DeviceBuffer, out: DeviceBuffer, seq: usize, n_experts: usize, used: usize, gating: MoeGating, normalize: bool, scale: f32, ids_off: usize, w_off: usize) Error!void {
        try self.opElt(.moe_route, logits, bias, out, null, .{
            .u0 = @intCast(seq),
            .u1 = @intCast(n_experts),
            .u2 = @intCast(used),
            .u3 = @backingInt(gating),
            .u4 = @intCast(ids_off),
            .u5 = @intCast(w_off),
            .u6 = @intFromBool(normalize),
            .f0 = scale,
        }, seq, 1, 1);
    }

    /// `opGemvQuantDual` against the q8_1 activation `opGemvQuantizeX` staged: four
    /// int8 products per dot instead of a float multiply each.
    pub fn opGemvQuantDualQ8(self: *Context, dt: @import("tp_core").dtype.DType, y: DeviceBuffer, y_off: usize, w_bytes: []const u8, scale: f32, rows: usize, cols: usize) Error!void {
        std.debug.assert(cols % dt.blockElems() == 0 and self.q8_act.size >= cols / 32 * 4 + cols);
        const entry: Elt = switch (dt) {
            // `OpSDot` where the device has it, bit-identical to `opGemvQuantDualQ8N`'s rows
            // (both `NoContraction`); the `_q8` twin's dot is four scalar products.
            inline else => |t| if (comptime !t.isBlockQuant()) return error.UnsupportedDType else if (self.has_int_dot)
                @field(Elt, "gemv_dual_" ++ @tagName(t) ++ "_sdot")
            else
                @field(Elt, "gemv_dual_" ++ @tagName(t) ++ "_q8"),
        };
        const tbl = try self.iqTable(dt);
        const w_db = try self.weightRaw(w_bytes);
        try self.opElt(entry, w_db, self.q8_act, y, tbl, .{
            .u0 = @intCast(rows),
            .u1 = @intCast(cols),
            .u2 = @intCast(y_off),
            .f0 = scale,
            .u6 = self.noiseKey(w_bytes),
            .f1 = self.weight_noise.sigma(),
        }, rows, 1, 1);
    }

    /// Dequant a block-quant weight into the k-major padded 16-bit layout the coop
    /// GEMM consumes, f16 or bf16, returning its device buffer (`self.deq_f16k`). Reads
    /// the RAW row-major weight the decode GEMV reads, so there is no second copy;
    /// dequants it to 16-bit rows (`self.deq_rows`), then transposes those k-major.
    /// Both scratches are reused across a batched prefill, ordered by the per-op
    /// barriers.
    fn quantWeight16K(self: *Context, dt: @import("tp_core").dtype.DType, w_bytes: []const u8, rows: usize, cols: usize, scale: f32, comptime bf16: bool) Error!vk.Buffer {
        std.debug.assert(cols % 32 == 0);
        try self.ensureStaging(&self.deq_f16k, self.kmajor16Bytes(rows, cols));
        if (bench_bq_skip == .expand) return self.deq_f16k.buf;
        // GGUF weights carry no per-tensor scale, and the dequantizers take none.
        std.debug.assert(scale == 1.0);
        const cacheable = !bf16 and dt == .q6_k and !self.weight_noise.on() and !@import("builtin").is_test;
        const cache_key = @intFromPtr(w_bytes.ptr);
        if (cacheable) if (self.deq_cache.get(cache_key)) |db| return db.buf;
        try self.ensureStaging(&self.deq_rows, rows * cols * 2);
        const w_db = try self.weightRaw(w_bytes);
        const entry: Elt = switch (dt) {
            .f8_e4m3 => if (bf16) .dequant_fp8_bf16 else .dequant_fp8_f16,
            inline else => |t| if (comptime !t.isBlockQuant())
                return error.UnsupportedDType
            else
                @field(Elt, "dequant_" ++ @tagName(t) ++ (if (bf16) "_bf16" else "_f16")),
        };
        const elems = rows * cols;
        // fp8 decodes through its e4m3 table, unscaled (`f0`): every e4m3 value is exact
        // at 16 bits, and the per-tensor scale is the caller's to apply after the GEMM.
        const tbl: ?DeviceBuffer = if (dt == .f8_e4m3) .{ .buf = try self.constBuffer(std.mem.sliceAsBytes(&fp8_table)), .mem = .null_handle, .size = 0 } else try self.iqTable(dt);
        try self.opElt(entry, w_db, self.deq_rows, tbl, null, .{ .u0 = @intCast(elems), .u6 = self.noiseKey(w_bytes), .f0 = 1.0, .f1 = self.weight_noise.sigma() }, elems / 2, 1, 1);
        if (bench_bq_skip == .pack) return self.deq_f16k.buf;

        const pairs = self.coopNPad(rows) / 2;
        const chunks = std.mem.alignForward(usize, cols, 64) / 16;
        const bytes = self.kmajor16Bytes(rows, cols);
        var target = self.deq_f16k;
        var cache_db: ?DeviceBuffer = null;
        if (cacheable) {
            const base = self.budgetHeadroom() +| self.deq_cache_bytes;
            const reserve: u64 = 1 << 30;
            const cap: u64 = @min(@as(u64, 4) << 30, base -| reserve);
            if (self.deq_cache_bytes +| bytes <= cap) {
                if (self.tensorCreate(bytes)) |db| {
                    cache_db = db;
                    target = db;
                } else |_| {}
            }
        }
        try self.opElt(.transpose_kmajor16, self.deq_rows, null, null, target, .{
            .u0 = @intCast(pairs * chunks),
            .u1 = @intCast(rows),
            .u2 = @intCast(cols),
            .u3 = @intCast(pairs),
        }, pairs * chunks, 1, 1);
        if (cache_db) |db| {
            if (self.deq_cache.put(self.gpa, cache_key, db)) |_| {
                self.deq_cache_bytes += db.size;
                return db.buf;
            } else |_| {
                self.idleForFree();
                self.freeDeviceBuffer(db);
            }
        }
        return self.deq_f16k.buf;
    }

    /// fp8 GEMM for a device whose coop multiply flushes f16 subnormals (`fp8_wide`):
    /// `y[m][rows] = scale * (x @ Wᵀ) + bias`, the e4m3 weight expanded per call to f16
    /// (exact, unscaled) and run on the f16-weight coop GEMM, whose tile the device
    /// chose. The activation is staged unscaled, so nothing lands in a subnormal that
    /// the folded `pipe_coop` would have put there. `y_off` in elements.
    pub fn opMatmulFp8Wide(self: *Context, y: DeviceBuffer, y_off: usize, x: DeviceBuffer, m: usize, w_bytes: []const u8, rows: usize, cols: usize, scale: f32, bias: []const f32) Error!void {
        std.debug.assert(self.fp8_wide and self.pipe_coop_f16w != .null_handle);
        const w_buf = try self.quantWeight16K(.f8_e4m3, w_bytes, rows, cols, 1.0, false);
        return self.coopF16WDispatchOut(y, y_off, x, m, w_buf, rows, cols, try self.smallBuffer(std.mem.sliceAsBytes(bias)), 0, false, 1.0, scale);
    }

    /// Block-quant tensor-core GEMM: `y[m][rows] = dequant(W) @ x`, the weight
    /// expanded per call (its 16-bit form is 4x the block-quant size). `bf16`
    /// expands to bf16 and stages the activation in bf16 too, for a family whose
    /// activations overflow f16; it needs the bf16 coop GEMM.
    pub fn opMatmulCoopQuant(self: *Context, dt: @import("tp_core").dtype.DType, y: DeviceBuffer, y_off: usize, x: DeviceBuffer, m: usize, w_bytes: []const u8, rows: usize, cols: usize, scale: f32, bias: []const f32, comptime bf16: bool) Error!void {
        std.debug.assert((if (bf16) self.pipe_coop_bf16w else self.pipe_coop_f16w) != .null_handle);
        if (!bf16 and !self.weight_noise.on() and scale == 1.0 and cols % 256 == 0 and getenv("TP_VK_NO_QINLINE") == null) {
            // q6_k's 210-byte blocks are only 2-aligned, so its inline staging is
            // slower than the dequant+transpose path and stays on that fallback.
            const kind: ?coopmat.QuantKind = switch (dt) {
                .q4_k => .q4_k,
                .q5_k => .q5_k,
                else => null,
            };
            if (kind) |k| if (self.pipe_coop_q[@intFromEnum(k)] != .null_handle) {
                // Same padded activation and tiled output as `coopF16WDispatchRows`,
                // but B is the raw row-major weight dequantized inline, so no
                // dequant/transpose planes are materialized between calls.
                const sh = try self.coopShape(m, rows, cols);
                try self.padOperand(x, m, cols, sh.m_pad, sh.k_pad, false, 1.0);
                try self.coopGemmRunQuant(sh, try self.weightRaw(w_bytes), k, rows);
                const bias_db: DeviceBuffer = .{ .buf = try self.smallBuffer(std.mem.sliceAsBytes(bias)), .mem = .null_handle, .size = 0 };
                try self.opElt(eltAt("bias_compact", y.dt), self.y_pad, bias_db, null, y, .{
                    .u0 = @intCast(m * rows),
                    .u1 = @intCast(rows),
                    .u2 = @intCast(sh.n_pad),
                    .u3 = @intCast(y_off),
                    .u4 = 0,
                    .f0 = 1.0,
                }, m * rows, 1, 1);
                return;
            };
        }
        const w_buf = try self.quantWeight16K(dt, w_bytes, rows, cols, scale, bf16);
        return self.coopF16WDispatch(y, y_off, x, m, w_buf, rows, cols, try self.smallBuffer(std.mem.sliceAsBytes(bias)), 0, bf16, 1.0);
    }

    /// What an integer weight is stored as, for `opMatmulCoopIntWo`.
    pub const IntWeight = union(enum) {
        i8: []const u8,
        i4: []const u8,
        w4a8: struct { packed_bytes: []const u8, s_rel: []const u8, levels: []const u8, group_size: usize },
    };

    /// An integer convrot linear weight-only in true f32 (W8A32; int4 and W4A8 through
    /// their int8 decode): the weight times its row scale as f32 rows, the rotation undone,
    /// transposed into the f32 GEMM's layout, then that GEMM on the f32 activation.
    /// `y_off` in elements.
    pub fn opMatmulIntWoF32(self: *Context, y: DeviceBuffer, y_off: usize, x: DeviceBuffer, m: usize, w: IntWeight, row_scale: []const f32, rows: usize, cols: usize, rotate: bool, bias: ?[]const f32) Error!void {
        std.debug.assert(!rotate or cols % 256 == 0);
        const wbuf = switch (w) {
            .i8 => |b| try self.weightBuffer(b, 1, rows, cols),
            .i4 => |b| try self.i4Decode(b, rows, cols),
            .w4a8 => |q| try self.w4a8Decode(q.packed_bytes, q.s_rel, q.levels, rows, cols, q.group_size),
        };
        const stride = std.mem.alignForward(usize, rows, tile_n);
        try self.reserveWo32(rows, cols);
        const sc = try self.smallBuffer(std.mem.sliceAsBytes(row_scale));
        const n = rows * cols;
        // Unrotated, the rows land straight in `wo32_r`; rotated, in `wo32_t` (at least
        // as large), and the rotation writes them to `wo32_r`.
        const rows_at = if (rotate) self.wo32_t else self.wo32_r;
        try self.opElt(.wo_unpack_f32, raw(wbuf), rows_at, raw(sc), null, .{ .u0 = @intCast(n), .u1 = @intCast(cols), .u2 = @intCast(stride) }, n, 1, 1);
        if (rotate) try self.opElt(.rotate_fwht, self.wo32_t, self.wo32_r, null, self.wo32_p, .{ .u0 = @intCast(n / 256) }, n / 256, 1, 1);
        const nt = cols * stride;
        try self.opElt(.transpose_pad_f32, self.wo32_r, self.wo32_t, null, null, .{ .u0 = @intCast(nt), .u1 = @intCast(cols), .u2 = @intCast(stride), .u3 = @intCast(rows) }, nt, 1, 1);
        const bias_buf = if (bias) |bv| try self.smallBuffer(std.mem.sliceAsBytes(bv)) else null;
        return self.opMatmulW(y, y_off * 4, x, 0, m, self.wo32_t.buf, false, rows, cols, 1.0, bias_buf);
    }

    /// The W·A32 scratch for one `[rows][cols]` linear.
    pub fn reserveWo32(self: *Context, rows: usize, cols: usize) Error!void {
        const stride = std.mem.alignForward(usize, rows, tile_n);
        try self.ensureDeviceBuffer(&self.wo32_t, cols * stride * 4);
        try self.ensureDeviceBuffer(&self.wo32_r, rows * cols * 4);
        try self.ensureDeviceBuffer(&self.wo32_p, @max(4, rows * (cols / 256) * 4));
    }

    /// An int8, int4 or W4A8 weight expanded per call to 16-bit k-major for the coop GEMM,
    /// against the unquantized activation. The rotation comes off the WEIGHT, in f32:
    /// rotating the activation instead would round it to 16 bits after the rotation has
    /// smeared an outlier channel over its group. The int8 reaches the pack in the
    /// k-major layout the int8 GEMM reads: cached at load, or the 4-bit decode's.
    pub fn opMatmulCoopIntWo(self: *Context, y: DeviceBuffer, y_off: usize, x: DeviceBuffer, m: usize, w: IntWeight, row_scale: []const f32, rows: usize, cols: usize, rotate: bool, bias: []const f32, comptime bf16: bool) Error!void {
        const pipe = self.pipe_wo_pack[@as(usize, @intFromBool(rotate)) * 2 + @intFromBool(bf16)];
        std.debug.assert(pipe != .null_handle and (if (bf16) self.pipe_coop_bf16w else self.pipe_coop_f16w) != .null_handle);
        std.debug.assert(!rotate or cols % 256 == 0);
        const wbuf = switch (w) {
            .i8 => |b| try self.weightBuffer(b, 1, rows, cols),
            .i4 => |b| try self.i4Decode(b, rows, cols),
            .w4a8 => |q| try self.w4a8Decode(q.packed_bytes, q.s_rel, q.levels, rows, cols, q.group_size),
        };
        const n_pad = self.coopNPad(rows);
        try self.ensureStaging(&self.deq_f16k, self.kmajor16Bytes(rows, cols));
        const sc = try self.smallBuffer(std.mem.sliceAsBytes(row_scale));
        const push: [4]u32 = .{ @intCast(std.mem.alignForward(usize, rows, tile_n) / 4), @intCast(rows), @intCast(n_pad), @intCast(cols) };
        try self.opBegin();
        const set = self.bindViews(.{ raw(wbuf), self.deq_f16k, raw(sc), raw(try self.dummyBuf()) });
        try self.bind(self.cmd, pipe);
        self.bindSet(self.pipeline_layout, set);
        self.d.CmdPushConstants(self.cmd, self.pipeline_layout, vk.ShaderStage.compute, 0, 16, &push);
        self.dispatch(@intCast(std.math.divCeil(usize, rows, self.wo_pack_rows) catch unreachable), @intCast((cols + 255) / 256), 1);
        try self.opEnd();
        return self.coopF16WDispatch(y, y_off, x, m, self.deq_f16k.buf, rows, cols, try self.smallBuffer(std.mem.sliceAsBytes(bias)), 0, bf16, 1.0);
    }

    /// `x += t` when `t` is given, then `out = rmsnorm(x) * w` over `rows` rows of `dim`,
    /// in one dispatch: a layer's residual add and hidden-size norm (`coopmat.buildAddRms`).
    pub fn opAddRmsNorm(self: *Context, x: DeviceBuffer, t: ?DeviceBuffer, w: DeviceBuffer, out: DeviceBuffer, rows: usize, dim: usize, eps: f32) Error!void {
        try self.opBegin();
        const set = self.bindViews(.{ x, t orelse x, w, out });
        const push: EltPush = .{ .u1 = @intCast(dim), .u2 = @intFromBool(t != null), .f0 = eps };
        try self.bind(self.cmd, self.pipe_add_rms);
        self.bindSet(self.pipeline_layout_e, set);
        self.d.CmdPushConstants(self.cmd, self.pipeline_layout_e, vk.ShaderStage.compute, 0, @sizeOf(EltPush), &push);
        self.dispatch(@intCast(rows), 1, 1);
        try self.opEnd();
    }

    /// Per-head RMSNorm then RoPE from `x` into `out` (the same buffer for in place),
    /// one pass; an f32 `x` may land in a 16-bit `out`.
    pub fn opNormRope(self: *Context, x: DeviceBuffer, out: DeviceBuffer, w: DeviceBuffer, freqs: DeviceBuffer, a: dual_table.NormRope) Error!void {
        std.debug.assert(x.dt == out.dt or x.dt == .f32);
        const which: Elt = switch (x.dt) {
            inline else => |i| switch (out.dt) {
                inline else => |o| if (i != o and i != .f32) unreachable else @field(Elt, dual_table.normRopeName(i, o)),
            },
        };
        const u = a.u();
        const f = a.f();
        try self.opElt(which, x, w, freqs, out, .{ .u0 = u[0], .u1 = u[1], .u2 = u[2], .u3 = u[3], .u4 = u[4], .u5 = u[5], .u6 = u[6], .f0 = f[0], .f1 = f[1] }, a.rows, 1, 1);
    }

    /// Move each row of `x` along a unit direction (`dit.ActSteer`). a = rows,
    /// c = directions; `dir_off` is where this block's direction starts.
    pub fn opActSteer(
        self: *Context,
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
        try self.opElt(eltAt("act_steer", x.dt), x, null, dirs, null, .{
            .u0 = @intCast(rows),
            .u1 = @intCast(dim),
            .u2 = @intFromBool(add_op),
            .u3 = @intFromBool(keep_norm),
            .u4 = @intCast(dir_off),
            .u5 = @intCast(row_off),
            .f0 = scale,
        }, rows, 1, 1);
    }

    /// `out = x * rsqrt(mean(x^2) + eps) * weight` over `rows` rows of `dim`, at x's
    /// dtype, one subgroup per row.
    pub fn opRmsNorm(self: *Context, x: DeviceBuffer, out: DeviceBuffer, weight: DeviceBuffer, rows: usize, dim: usize, eps: f32) Error!void {
        std.debug.assert(x.dt == out.dt);
        try self.opElt(eltAt("rmsnorm", x.dt), x, out, weight, null, .{ .u0 = @intCast(rows), .u1 = @intCast(dim), .f0 = eps }, rows, 1, 1);
    }

    /// Whether this reduction width has a FUSED int8 prep kernel, rather than falling back to
    /// the 3-pass `rotate_fwht` -> `rowscale_i8` -> `quantize_i8` chain (which round-trips a
    /// full f32 copy of the activation through global memory). Exposed so a bench can state
    /// which path it measured instead of inferring it from the timing.
    pub fn hasFusedI8Prep(self: *const Context, cols: usize) bool {
        if (self.i8_prep.get(@intCast(cols))) |p| if (p.pipe == .null_handle) return false;
        return self.i8_prep_ok and coopmat.fusedPrepPlan(cols, self.module_rules.max_shared) != null;
    }

    /// The fused int8 prep for `cols`, built on first use; `.null_handle` where it has no
    /// build (`hasFusedI8Prep`) or the device refused it, which takes the 3-pass chain.
    fn i8PrepPipe(self: *Context, cols: usize) Error!vk.Pipeline {
        if (force_i8_prep_3pass or !self.hasFusedI8Prep(cols)) return .null_handle;
        const key: u32 = @intCast(cols);
        if (self.i8_prep.get(key)) |p| return p.pipe;
        const code = coopmat.buildFusedPrepI8(self.gpa, key, self.module_rules.max_shared) catch return error.OutOfMemory;
        defer self.gpa.free(code);
        const shader = try createModule(self.gpa, &self.d, self.device, self.module_rules, "fused int8 prep", code) orelse {
            // Remembered, so the width is not rebuilt and refused on every call.
            self.i8_prep.put(self.gpa, key, .{ .shader = .null_handle, .pipe = .null_handle }) catch return error.OutOfMemory;
            return .null_handle;
        };
        errdefer self.d.DestroyShaderModule(self.device, shader, null);
        var pipe: vk.Pipeline = .null_handle;
        const t0 = std.Io.Clock.awake.now(self.io).nanoseconds;
        if (try createCoopPipe(self.io, &self.d, self.device, self.pipe_cache, self.has_feedback, shader, self.pipeline_layout, null, &pipe)) {
            self.pipe_cache_dirty = true;
            std.log.info("vulkan: compiled the int8 prep for {d} columns in {d} ms (first use with this build and driver; cached from now on)", .{ cols, @divTrunc(std.Io.Clock.awake.now(self.io).nanoseconds - t0, std.time.ns_per_ms) });
        }
        errdefer self.d.DestroyPipeline(self.device, pipe, null);
        self.i8_prep.put(self.gpa, key, .{ .shader = shader, .pipe = pipe }) catch return error.OutOfMemory;
        return pipe;
    }

    /// The fused LayerNorm + AdaLN modulation is a dual-target row kernel, present
    /// on every device.
    pub fn hasLnModSg(self: *const Context) bool {
        _ = self;
        return true;
    }

    /// Fused weightless LayerNorm + AdaLN modulation over `[rows][dim]`:
    /// `out = (x - mean) * inv * mod[premul_off + c] + mod[shift_off + c]`. One
    /// subgroup per row, two deviation-based passes (see `ln_mod_sg`).
    ///
    /// `premul` must already carry the `(1 + scale)` fold, the same convention
    /// `Backend.rmsMod` takes on the CUDA side, so one host-built table serves both
    /// backends. Requires `hasLnModSg()`.
    pub fn opLnModSg(self: *Context, x: DeviceBuffer, out: DeviceBuffer, mod: DeviceBuffer, rows: usize, dim: usize, premul_off: usize, shift_off: usize, eps: f32) Error!void {
        std.debug.assert(x.dt == out.dt);
        try self.opElt(eltAt("ln_mod", x.dt), x, out, mod, null, .{ .u0 = @intCast(rows), .u1 = @intCast(dim), .u2 = @intCast(premul_off), .u3 = @intCast(shift_off), .f0 = eps }, rows, 1, 1);
    }

    /// Fused rmsnorm + AdaLN modulation over `[rows][dim]`, one subgroup per row:
    /// `out = x * rsqrt(mean(x^2) + eps) * mod[premul_off + c] + mod[shift_off + c]`.
    /// One launch where the partial/combine/apply chain was three, and no per-chunk
    /// partials in global memory. `premul` carries the pre-norm weight folded in,
    /// the same convention `Backend.rmsMod` takes.
    pub fn opRmsModSg(self: *Context, x: DeviceBuffer, out: DeviceBuffer, mod: DeviceBuffer, rows: usize, dim: usize, premul_off: usize, shift_off: usize, eps: f32) Error!void {
        std.debug.assert(x.dt == out.dt);
        try self.opElt(eltAt("rms_mod", x.dt), x, out, mod, null, .{ .u0 = @intCast(rows), .u1 = @intCast(dim), .u2 = @intCast(premul_off), .u3 = @intCast(shift_off), .f0 = eps }, rows, 1, 1);
    }

    /// `opRmsModSg` writing f16 pairs scaled by `scale`, for the half-precision
    /// GEMMs. `rows` covers the GEMM's padded batch and the first `real_rows` are
    /// normalized; the rest are zeroed, since their input is uninitialized.
    pub fn opRmsModSgH16(self: *Context, x: DeviceBuffer, out: DeviceBuffer, mod: DeviceBuffer, rows: usize, real_rows: usize, dim: usize, premul_off: usize, shift_off: usize, eps: f32, scale: f32) Error!void {
        std.debug.assert(dim % 2 == 0);
        try self.opElt(eltAt("rms_mod_h16", x.dt), x, out, mod, null, .{
            .u0 = @intCast(rows),
            .u1 = @intCast(dim),
            .u2 = @intCast(premul_off),
            .u3 = @intCast(shift_off),
            .u5 = @intCast(real_rows),
            .f0 = eps,
            .f1 = scale,
        }, rows, 1, 1);
    }

    /// Attention-scores tensor-core GEMM (coopmat.buildGemmScores): grid is
    /// (j_tiles, q_tiles, heads_in_batch); push carries the strides/head
    /// offsets (see the kernel doc). Requires head_dim == 128.
    pub fn opAttnScores(
        self: *Context,
        s: DeviceBuffer,
        q16: DeviceBuffer,
        k16: DeviceBuffer,
        push: EltPush,
        gx: usize,
        gy: usize,
        gz: usize,
    ) Error!void {
        return self.opAttnScoresPipe(self.pipe_scores, s, q16, k16, push, gx, gy, gz);
    }

    /// head_dim-384 variant (Wan VAE mid-block attention).
    pub fn opAttnScoresVae(
        self: *Context,
        s: DeviceBuffer,
        q16: DeviceBuffer,
        k16: DeviceBuffer,
        push: EltPush,
        gx: usize,
        gy: usize,
        gz: usize,
    ) Error!void {
        return self.opAttnScoresPipe(self.pipe_scores_vae, s, q16, k16, push, gx, gy, gz);
    }

    fn opAttnScoresPipe(
        self: *Context,
        pipe: vk.Pipeline,
        s: DeviceBuffer,
        q16: DeviceBuffer,
        k16: DeviceBuffer,
        push: EltPush,
        gx: usize,
        gy: usize,
        gz: usize,
    ) Error!void {
        std.debug.assert(pipe != .null_handle);
        try self.opBegin();
        // Binding 3 is the same S buffer viewed as u32 (coalesced copy-out).
        const set = self.bindViews(.{ k16, q16, s, s });
        try self.bind(self.cmd, pipe);
        self.bindSet(self.pipeline_layout_e, set);
        self.d.CmdPushConstants(self.cmd, self.pipeline_layout_e, vk.ShaderStage.compute, 0, @sizeOf(EltPush), &push);
        self.dispatch(@intCast(gx), @intCast(gy), @intCast(gz));
        try self.opEnd();
    }

    /// Flash-attention pass (coopmat.buildFlashAttn): grid is
    /// (1, q_tiles, heads). `out` carries both the f32 attention output and
    /// the MD table at the push u5 offset; `v16` is unused by the md pass
    /// (any valid buffer).
    pub fn opFlash(
        self: *Context,
        which: FlashPass,
        q16: DeviceBuffer,
        k16: DeviceBuffer,
        v16: DeviceBuffer,
        out: DeviceBuffer,
        push: EltPush,
        gy: usize,
        gz: usize,
    ) Error!void {
        const pipe = switch (which) {
            .md => self.pipe_flash_md,
            .out => self.pipe_flash_out,
        };
        std.debug.assert(pipe != .null_handle);
        try self.opBegin();
        const set = self.bindViews(.{ k16, q16, out, v16 });
        try self.bind(self.cmd, pipe);
        self.bindSet(self.pipeline_layout_e, set);
        self.d.CmdPushConstants(self.cmd, self.pipeline_layout_e, vk.ShaderStage.compute, 0, @sizeOf(EltPush), &push);
        self.dispatch(1, @intCast(gy), @intCast(gz));
        try self.opEnd();
    }

    /// Attention P@V tensor-core GEMM (coopmat.buildGemmAttnOut): grid is
    /// (1, q_tiles, heads_in_batch); P is computed from raw scores + the
    /// two-pass softmax {m, 1/d} buffer during staging.
    pub fn opAttnOut(
        self: *Context,
        s: DeviceBuffer,
        v16: DeviceBuffer,
        out: DeviceBuffer,
        md: DeviceBuffer,
        push: EltPush,
        gy: usize,
        gz: usize,
    ) Error!void {
        std.debug.assert(self.pipe_attn_out != .null_handle);
        try self.opBegin();
        const set = self.bindViews(.{ s, v16, out, md });
        try self.bind(self.cmd, self.pipe_attn_out);
        self.bindSet(self.pipeline_layout_e, set);
        self.d.CmdPushConstants(self.cmd, self.pipeline_layout_e, vk.ShaderStage.compute, 0, @sizeOf(EltPush), &push);
        self.dispatch(1, @intCast(gy), @intCast(gz));
        try self.opEnd();
    }

    /// Dispatch one eltwise/attention kernel over device tensors. Buffers
    /// map to bindings a..d; pass null for unused slots.
    /// The pipeline for `which`, created on its first use: from the cache in milliseconds,
    /// or compiled (~0.4 s) when a new build or driver left the cache without it.
    fn eltPipe(self: *Context, which: Elt) Error!vk.Pipeline {
        const i = @backingInt(which);
        if (self.pipes_e[i] == .null_handle) {
            const m: EltMaker = .{ .d = &self.d, .device = self.device, .cache = self.pipe_cache, .layout = self.pipeline_layout_e, .cuts_e = &self.cuts_e, .cuts_dual = &self.cuts_dual, .io = self.io, .feedback = self.has_feedback, .rules = self.module_rules, .int_dot = self.has_int_dot };
            const t0 = std.Io.Clock.awake.now(self.io).nanoseconds;
            const compiled = try m.create(i, &self.pipes_e[i]);
            const dt = std.Io.Clock.awake.now(self.io).nanoseconds - t0;
            if (compiled) {
                self.pipe_cache_dirty = true;
                self.jit_count += 1;
                self.jit_ns += @intCast(dt);
                std.log.info("vulkan: compiled GPU kernel {t} in {d} ms (first use with this build and driver; cached from now on)", .{ which, @divTrunc(dt, std.time.ns_per_ms) });
            }
        }
        self.elt_used.set(i);
        return self.pipes_e[i];
    }

    /// Write the pipeline cache if a kernel compiled this run, and the used-kernel list if
    /// it grew. A failure costs the next run its compile time, so it only warns.
    fn savePipelineCache(self: *Context) void {
        const p = self.pipe_cache_path orelse return;
        if (self.pipe_cache_dirty) save: {
            var size: usize = 0;
            if (self.d.GetPipelineCacheData(self.device, self.pipe_cache, &size, null) != .success or size == 0) break :save;
            const buf = self.gpa.alloc(u8, size) catch break :save;
            defer self.gpa.free(buf);
            if (self.d.GetPipelineCacheData(self.device, self.pipe_cache, &size, buf.ptr) != .success) break :save;
            pipe_cache_file.write(self.io, p, buf[0..size]) catch |err| {
                std.log.warn("vulkan: could not save the pipeline cache to {s}: {t}", .{ p, err });
                break :save;
            };
            std.log.info("vulkan: saved pipeline cache ({d} MB) to {s}", .{ size >> 20, p });
            if (std.Io.Dir.path.dirname(p)) |dir| pipe_cache_file.prune(self.gpa, self.io, dir, pipe_cache_file.build_prefix, keep_pipeline_caches);
        }
        if (self.elt_used.eql(self.elt_used_loaded)) return;
        var text: std.ArrayList(u8) = .empty;
        defer text.deinit(self.gpa);
        var it = self.elt_used.iterator(.{});
        while (it.next()) |i| {
            text.appendSlice(self.gpa, @tagName(@as(Elt, @fromBackingInt(@intCast(i))))) catch return;
            text.append(self.gpa, '\n') catch return;
        }
        var buf: [1024]u8 = undefined;
        const lp = pipe_cache_file.path(&buf, pipe_cache_file.used_list) orelse return;
        pipe_cache_file.write(self.io, lp, text.items) catch |err| std.log.warn("vulkan: could not save {s}: {t}", .{ lp, err });
    }

    pub fn opElt(
        self: *Context,
        which: Elt,
        a: ?DeviceBuffer,
        b: ?DeviceBuffer,
        c: ?DeviceBuffer,
        dd: ?DeviceBuffer,
        push: EltPush,
        total_x: usize,
        total_y: usize,
        total_z: usize,
    ) Error!void {
        const pipe = try self.eltPipe(which);
        const dummy = try self.dummyBuf();
        const es = elt_entry_sizes[@backingInt(which)];
        try self.opBegin();
        const set = self.bindViews(.{
            a orelse raw(dummy),
            b orelse raw(dummy),
            c orelse raw(dummy),
            dd orelse raw(dummy),
        });
        try self.bind(self.cmd, pipe);
        self.bindSet(self.pipeline_layout_e, set);
        self.d.CmdPushConstants(self.cmd, self.pipeline_layout_e, vk.ShaderStage.compute, 0, @sizeOf(EltPush), &push);
        // A row kernel takes its ROW count in total_x, one subgroup per row.
        const gx = if (es.rows) dual_table.rowGroups(total_x) else std.math.divCeil(usize, total_x, es.x) catch unreachable;
        self.dispatch(
            @intCast(gx),
            @intCast(std.math.divCeil(usize, @max(total_y, 1), es.y) catch unreachable),
            @intCast(@max(total_z, 1)),
        );
        try self.opEnd();
    }

    /// Bind the 5 buffers (q,k,v,out,bounds) for `attnBatchedDispatch`. Call
    /// ONCE before `beginBatch`, the buffers are stable across a forward's
    /// layers, so one persistent descriptor set (no ring) suffices, and updating
    /// it before the batch avoids touching a set referenced by recorded commands.
    /// `bounds` is a device u32[2*total]: bounds[q]=item-start, bounds[total+q]=
    /// item-end (exclusive) for query row q.
    pub fn attnBatchedBind(self: *Context, q: DeviceBuffer, k: DeviceBuffer, v: DeviceBuffer, out: DeviceBuffer, bounds: DeviceBuffer) void {
        const bufs = [5]DeviceBuffer{ q, k, v, out, bounds };
        var bi: [5]vk.DescriptorBufferInfo = undefined;
        var wr: [5]vk.WriteDescriptorSet = undefined;
        for (&bi, &wr, bufs, &self.ab_binds, 0..) |*b_, *w_, buf, *ab, i| {
            b_.* = .{ .buffer = buf.buf, .offset = buf.off };
            ab.* = .{ .buf = buf.buf, .off = buf.off };
            w_.* = .{
                .dst_set = self.desc_set_ab,
                .dst_binding = @intCast(i),
                .dst_array_element = 0,
                .descriptor_count = 1,
                .descriptor_type = .storage_buffer,
                .p_image_info = null,
                .p_buffer_info = @ptrCast(b_),
                .p_texel_buffer_view = null,
            };
        }
        self.d.UpdateDescriptorSets(self.device, wr.len, &wr, 0, null);
    }

    /// Block-diagonal batched non-causal attention over the buffers last bound by
    /// `attnBatchedBind`: one launch over all total*n_heads (query,head) threads,
    /// each query attending only its own item's key range (from the bounds
    /// buffer). B× the parallelism of a per-item attention loop, the lever that
    /// fills the GPU for short-sequence encoders. The table starts `bounds_off`
    /// words into the bound buffer.
    pub fn attnBatchedDispatch(self: *Context, total: usize, n_heads: usize, kv_heads: usize, hd: usize, scale: f32, bounds_off: usize) Error!void {
        if (hd > 512) return error.UnsupportedWidth;
        try self.opBegin();
        try self.bind(self.cmd, self.pipe_ab);
        self.bindSet(self.pipeline_layout_ab, self.desc_set_ab);
        const push: AttnBatchedPush = .{ .u0 = @intCast(total), .u1 = @intCast(n_heads), .u2 = @intCast(kv_heads), .u3 = @intCast(hd), .f0 = scale, .u4 = @intCast(bounds_off) };
        self.d.CmdPushConstants(self.cmd, self.pipeline_layout_ab, vk.ShaderStage.compute, 0, @sizeOf(AttnBatchedPush), &push);
        self.dispatch(@intCast((total * n_heads + 63) / 64), 1, 1);
        try self.opEnd();
    }

    /// Argmax over `logits` (device [vocab] f32) -> token id written as an exact
    /// f32 into out_id[0] (download 4 bytes, not the ~608 KB vocab). Two passes:
    /// `lanes` stride-scanners each find a local max, then one thread reduces
    /// them, tie-breaking to the lowest index (matches sample.argmax). Caller
    /// owns the two working buffers (>= lanes f32 each). No workgroup memory.
    pub fn opArgmax(
        self: *Context,
        logits: DeviceBuffer,
        vocab: usize,
        out_id: DeviceBuffer,
        scratch_v: *DeviceBuffer,
        scratch_i: *DeviceBuffer,
    ) Error!void {
        // Explicit usize: `@min(4096, vocab)` would otherwise narrow to a type
        // bounded by 4096 (~u13), so `lanes * 4` overflows (#14039).
        const lanes: usize = @min(@as(usize, 4096), vocab);
        try self.ensureDeviceBuffer(scratch_v, lanes * 4);
        try self.ensureDeviceBuffer(scratch_i, lanes * 4);
        try self.opElt(.argmax_reduce, logits, null, scratch_v.*, scratch_i.*, .{
            .u0 = @intCast(lanes),
            .u1 = @intCast(vocab),
        }, lanes, 1, 1);
        try self.opElt(.argmax_final, scratch_v.*, scratch_i.*, null, out_id, .{
            .u0 = @intCast(lanes),
        }, 1, 1, 1);
    }

    /// Top-k candidate selection over `logits` (device [vocab] f32). `topk_lanes`
    /// lanes each keep their `topk_m` highest (value,index); the caller downloads
    /// the `topk_lanes * topk_m` candidates and does exact top-k on the CPU (a
    /// few KB vs the ~608 KB vocab). Caller owns out_val/out_idx (>= that many
    /// f32 each). Returns the candidate count written. No download here.
    /// Apply the sampling penalties (sample.zig penalizeLogit) to the
    /// resident logits before an on-device argmax/top-k: uploads the tiny
    /// (id, subtract) f32 wire and scatters one thread per unique recent
    /// token. Same formula as the CPU applyPenalties (division is subject to
    /// Vulkan's FP32 ULP tolerance). No-op on an empty entry list.
    pub fn opPenalize(self: *Context, logits: DeviceBuffer, entries: []const sample.PenaltyEntry, sp: sample.Params) Error!void {
        if (entries.len == 0) return;
        var wire: [2 * sample.max_penalty_window]f32 = undefined;
        const w = sample.packPenaltyWireF32(entries, sp, &wire);
        try self.ensureDeviceBuffer(&self.pen_wire, w.len * 4);
        try self.tensorUpload(self.pen_wire, std.mem.sliceAsBytes(w));
        try self.opElt(.penalize, logits, self.pen_wire, null, null, .{
            .u0 = @intCast(entries.len),
            .f0 = sp.repeat_penalty,
        }, entries.len, 1, 1);
    }

    pub fn opTopK(self: *Context, logits: DeviceBuffer, vocab: usize, out_val: *DeviceBuffer, out_idx: *DeviceBuffer) Error!usize {
        const lanes: usize = @min(@as(usize, topk_lanes), vocab);
        const count = lanes * topk_m;
        try self.ensureDeviceBuffer(out_val, count * 4);
        try self.ensureDeviceBuffer(out_idx, count * 4);
        try self.opElt(.topk_reduce, logits, null, out_val.*, out_idx.*, .{
            .u0 = @intCast(lanes),
            .u1 = @intCast(vocab),
        }, lanes, 1, 1);
        return count;
    }

    /// The map and list fields keyed by a host address, which every eviction below walks,
    /// and those that are not: `consts` keys on static data, never freed, and
    /// `weight_groups`, a sorted list of registrations rather than a cache, is dropped by
    /// hand in `evictWeightRange`.
    const host_keyed_fields = host_keyed.fieldsOf(Context, &.{ "set_slot", "i8_prep", "consts", "weight_groups", "deq_cache" });

    /// Drop every cached weight and `smallBuffer` vector. The weight groups stay
    /// registered: their bytes are still the model's.
    pub fn evictWeights(self: *Context) void {
        self.idleForFree();
        inline for (host_keyed_fields) |f| @field(self, f).evictAll(self);
        self.pinned_bytes = 0;
    }

    /// `evictWeightBytes`, and forget the weight groups overlapping `bytes`: the caller is
    /// about to free them, and a group left registered there would bind a later weight
    /// as a view of an upload of the freed group's whole span.
    pub fn evictWeightRange(self: *Context, bytes: []const u8) void {
        const lo = @intFromPtr(bytes.ptr);
        const hi = lo + bytes.len;
        var i: usize = 0;
        while (i < self.weight_groups.items.len) {
            const g = self.weight_groups.items[i];
            if (g.ptr < hi and lo < g.ptr + g.len) _ = self.weight_groups.orderedRemove(i) else i += 1;
        }
        self.evictWeightBytes(bytes);
    }

    /// Free the device copy of every weight and `smallBuffer` vector uploaded from
    /// anywhere inside `bytes`, in every layout. A weight group there stays registered,
    /// for an offloaded layer that comes back. A LoRA's B factor is uploaded by row
    /// ranges, each keyed on its inner pointer, so evicting `bytes.ptr` alone would leave
    /// those to be served to whatever the allocator next hands the address to.
    pub fn evictWeightBytes(self: *Context, bytes: []const u8) void {
        const lo = @intFromPtr(bytes.ptr);
        const hi = lo + bytes.len;
        const any = blk: {
            inline for (host_keyed_fields) |f| if (@field(self, f).anyIn(lo, hi)) break :blk true;
            break :blk false;
        };
        if (!any) return;
        self.idleForFree();
        inline for (host_keyed_fields) |f| @field(self, f).evictRange(self, lo, hi);
    }

    /// Submit a recorded batch and wait for the device, so a buffer it reads can be freed.
    fn idleForFree(self: *Context) void {
        if (self.batching) self.flushBatch() catch {};
        _ = self.d.DeviceWaitIdle(self.device);
    }

    /// Every `HostBuffer` field (host-visible staging, allocated like device memory and
    /// counted with it), then every `DeviceBuffer` field: scratch grown on demand or a
    /// table made on first use, each recreated when null, so any may be freed between
    /// calls. A buffer that must survive that cannot be a plain field here.
    const host_scratch_fields = fieldsOf(HostBuffer);
    const scratch_fields = fieldsOf(DeviceBuffer);

    fn fieldsOf(comptime T: type) []const []const u8 {
        const info = @typeInfo(Context).@"struct";
        var names: []const []const u8 = &.{};
        for (info.field_names, info.field_types) |name, F| {
            if (F == T) names = names ++ &[_][]const u8{name};
        }
        return names;
    }

    /// The scratch fields' sizes, then how many `constBuffer` tables there were.
    pub const ScratchMark = [host_scratch_fields.len + scratch_fields.len + 1]u64;

    /// The scratch sizes now, for `releaseScratchGrown`.
    pub fn scratchMark(self: *const Context) ScratchMark {
        var m: ScratchMark = undefined;
        inline for (host_scratch_fields ++ scratch_fields, 0..) |f, i| m[i] = @field(self, f).size;
        m[m.len - 1] = self.consts.items.len;
        return m;
    }

    /// The bytes every scratch buffer and constant table holds, the part of
    /// `device_used` that `releaseScratchGrown` may free.
    pub fn scratchBytes(self: *const Context) u64 {
        var n: u64 = 0;
        inline for (host_scratch_fields ++ scratch_fields) |f| n += @field(self, f).size;
        for (self.consts.items) |c| n += c.db.size;
        return n;
    }

    /// Free every scratch buffer that grew since `mark`: what a one-off forward (a
    /// vision tower) sized must not stay resident under the model that runs next, which
    /// regrows what it needs. Not inside a batch.
    pub fn releaseScratchGrown(self: *Context, mark: ScratchMark) void {
        std.debug.assert(!self.batching);
        var waited = false;
        inline for (host_scratch_fields, 0..) |f, i| {
            const hb = &@field(self, f);
            if (hb.size > mark[i]) {
                if (!waited) {
                    _ = self.d.DeviceWaitIdle(self.device);
                    waited = true;
                }
                self.destroyHostBuffer(hb);
            }
        }
        inline for (scratch_fields, host_scratch_fields.len..) |f, i| {
            const db = &@field(self, f);
            if (db.size > mark[i]) {
                if (!waited) {
                    _ = self.d.DeviceWaitIdle(self.device);
                    waited = true;
                }
                const dt = db.dt;
                self.freeDeviceBuffer(db.*);
                db.* = .{ .buf = .null_handle, .mem = .null_handle, .size = 0 };
                db.dt = dt;
            }
        }
        const keep: usize = @intCast(mark[mark.len - 1]);
        if (self.consts.items.len > keep) {
            if (!waited) _ = self.d.DeviceWaitIdle(self.device);
            for (self.consts.items[keep..]) |c| self.freeDeviceBuffer(c.db);
            self.consts.shrinkRetainingCapacity(keep);
        }
    }

    /// Evict cached weights LRU-first, INCLUDING pinned ones (under VAE-decode
    /// memory pressure the resident DiT pin must yield), until at least `want`
    /// bytes are freed or nothing more is evictable; return the bytes freed.
    /// Used on a VAE-decode OOM, so the untouched weights stay cached.
    pub fn evictToFree(self: *Context, want: u64) u64 {
        if (want == 0) return 0;
        if (self.batching) self.flushBatch() catch {};
        _ = self.d.DeviceWaitIdle(self.device);
        var freed: u64 = 0;
        while (freed < want) {
            var lru_key: WeightKey = undefined;
            var lru_use: u64 = std.math.maxInt(u64);
            var it = self.weights.map.iterator();
            while (it.next()) |e| {
                if (e.value_ptr.last_use < lru_use) {
                    lru_use = e.value_ptr.last_use;
                    lru_key = e.key_ptr.*;
                }
            }
            if (lru_use == std.math.maxInt(u64)) break; // cache empty
            const e = self.weights.map.fetchRemove(lru_key).?;
            if (e.value.pinned) self.pinned_bytes -|= e.value.db.size;
            freed += e.value.db.size;
            self.freeDeviceBuffer(e.value.db);
        }
        return freed;
    }

    /// Free device memory available to us right now (live driver view;
    /// VK_EXT_memory_budget sees other processes). Used at setup to default
    /// the weight-pin budget so a model that fits stays fully resident.
    pub fn liveVram(self: *Context) u64 {
        return self.liveHeadroom();
    }

    // The accounting the residency planner reads, with the CUDA backend's meaning.

    /// Room for another allocation, under an explicit budget if one is set.
    pub fn headroom(self: *Context) u64 {
        return self.budgetHeadroom();
    }

    /// High-water of `deviceUsed` since `resetUsedPeak`.
    pub fn usedPeak(self: *const Context) u64 {
        return self.device_used_peak;
    }
    pub fn resetUsedPeak(self: *Context) void {
        self.device_used_peak = self.device_used;
    }
    pub fn deviceUsed(self: *const Context) u64 {
        return self.device_used;
    }

    /// Device bytes held outside the weight cache: activations, scratch, staging.
    pub fn nonWeightBytes(self: *const Context) u64 {
        return self.device_used -| self.weight_bytes;
    }

    /// The most `nonWeightBytes` reached since `resetWorkingSetPeak`.
    pub fn workingSetPeak(self: *const Context) u64 {
        return self.ws_peak;
    }
    pub fn resetWorkingSetPeak(self: *Context) void {
        weight_pin.resetWorkingSetPeak(self);
    }

    /// Bytes held by pinned cached weights (the resident model).
    pub fn pinnedWeightBytes(self: *const Context) u64 {
        return self.pinned_bytes;
    }

    /// Bytes held by unpinned cached weights, which free themselves under pressure.
    pub fn evictableWeightBytes(self: *const Context) u64 {
        var n: u64 = 0;
        var it = self.weights.map.valueIterator();
        while (it.next()) |w| if (!w.pinned) {
            n += w.db.size;
        };
        return n;
    }

    pub fn largestAllocation(self: *const Context) u64 {
        return self.max_alloc_bytes;
    }

    /// Bytes the dequant GEMMs' staging holds, sized to the widest weight expanded.
    pub fn dequantScratchBytes(self: *const Context) u64 {
        return self.deq_f16k.size + self.deq_rows.size + self.x_h16.size;
    }

    pub fn freeMiB(self: *Context) u64 {
        const mi = self.memGetInfo() orelse return 0;
        return mi.free >> 20;
    }

    /// A Vulkan device is not bound to a thread; this matches the CUDA backend's call.
    pub fn bindThread(self: *Context) void {
        _ = self;
    }

    pub fn isLost(self: *const Context) bool {
        _ = self;
        return device_lost.load(.acquire);
    }

    /// Ask the coordinator to free `needed` bytes another context holds; the bytes
    /// it freed. Reachable without a failed allocation, for the residency planner.
    pub fn requestForeignRoom(self: *Context, needed: u64) u64 {
        const fr = self.foreign_reclaim orelse return 0;
        const got = fr.call(fr.ctx, needed);
        if (got != 0) std.log.info("[vram] cross-context reclaim: needed {d} MiB, another context freed {d} MiB ({d} MiB now free)", .{
            needed >> 20, got >> 20, self.freeMiB(),
        });
        return got;
    }

    /// Register a source of weight bytes. Ignored once the slots are full: the copy
    /// from the mapping is always correct, so running out costs speed only.
    pub fn addWeightReader(self: *Context, wr: WeightReader) void {
        for (&self.weight_readers) |*slot| if (slot.* == null) {
            slot.* = wr;
            return;
        };
    }

    fn copyWeight(self: *const Context, dst: []u8, src: []const u8) void {
        for (self.weight_readers) |maybe| if (maybe) |wr| {
            if (wr.read(wr.ctx, dst, src)) return;
        };
        @memcpy(dst, src);
    }

    /// The weight-noise key of the raw weight `w_bytes` for the coming launch, 0 when the
    /// noise is off. The decode GEMVs and the dequant read the same raw entry, so a
    /// forward's decode and prefill see one perturbed model.
    fn noiseKey(self: *const Context, w_bytes: []const u8) u32 {
        if (!self.weight_noise.on()) return 0;
        const e = self.weights.map.get(weightKey(w_bytes, .raw)) orelse return 0;
        return self.weight_noise.key(e.noise_id);
    }

    /// How many more bytes we may allocate before hitting the device
    /// memory budget. VK_EXT_memory_budget sees other processes' usage
    /// live; the fallback assumes 90% of the device-local heap is ours.
    fn budgetHeadroom(self: *Context) u64 {
        // An explicit --vram-budget is a CEILING on our own footprint, but it
        // must still yield to what's physically free: another process holding
        // most of the card can leave less than the budget available. Take the
        // min of the two so the budget never over-promises under external
        // pressure. Ignoring the live query makes the same budget behave fine on an
        // empty card and OOM when ~17 GB is held elsewhere.
        const live = self.liveHeadroom();
        if (self.budget_override != 0) {
            return @min(self.budget_override -| self.device_used, live);
        }
        return live;
    }

    /// Bytes our own footprint would be past an explicit `--vram-budget` once an
    /// `incoming`-byte allocation lands (pass 0 to ask about what we hold now).
    /// Always 0 when no budget is set, which is the driver-managed default.
    fn budgetOvershoot(self: *Context, incoming: u64) u64 {
        if (self.budget_override == 0) return 0;
        return (self.device_used + incoming) -| self.budget_override;
    }

    /// Same shape as the CUDA context's, so a caller can ask either backend
    /// what the card holds without knowing which it has.
    pub const MemInfo = struct {
        free: usize,
        total: usize,
        /// What THIS process holds, which is what `VK_EXT_memory_budget`
        /// reports directly; without the extension it is our own accounting.
        proc: usize,
    };

    /// The device-local heap as the driver sees it. With
    /// `VK_EXT_memory_budget` this accounts for other processes, the way
    /// `cuMemGetInfo` does; without it, the heap size minus our own usage is
    /// the best available and still names the right card. Null only when the
    /// device reports no heap at all, which is not a zero: every consumer of a
    /// free figure sheds something when it reads low.
    pub fn memGetInfo(self: *Context) ?MemInfo {
        const total = self.mem_props.memory_heaps[self.device_heap].size;
        if (total == 0) return null;
        if (self.has_memory_budget) {
            var budget: vk.PhysicalDeviceMemoryBudgetPropertiesEXT = .{
                .heap_budget = @splat(0),
                .heap_usage = @splat(0),
            };
            var props2: vk.PhysicalDeviceMemoryProperties2 = .{
                .p_next = &budget,
                .memory_properties = undefined,
            };
            self.d.GetPhysicalDeviceMemoryProperties2(self.phys, &props2);
            const cap = budget.heap_budget[self.device_heap];
            const ours = budget.heap_usage[self.device_heap];
            // `heap_budget` is what we may still reach in total, ours included,
            // so the headroom is that minus what we already hold.
            if (cap > 0) return .{ .free = cap -| ours, .total = total, .proc = ours };
        }
        return .{ .free = total -| self.device_used, .total = total, .proc = self.device_used };
    }

    /// Headroom from the driver's live view (VK_EXT_memory_budget sees other
    /// processes; heap-size * 0.9 minus our own usage is the fallback).
    fn liveHeadroom(self: *Context) u64 {
        if (self.has_memory_budget) {
            var budget: vk.PhysicalDeviceMemoryBudgetPropertiesEXT = .{
                .heap_budget = @splat(0),
                .heap_usage = @splat(0),
            };
            var props2: vk.PhysicalDeviceMemoryProperties2 = .{
                .p_next = &budget,
                .memory_properties = undefined,
            };
            self.d.GetPhysicalDeviceMemoryProperties2(self.phys, &props2);
            const cap = budget.heap_budget[self.device_heap];
            if (cap > 0) return (cap * 95 / 100) -| budget.heap_usage[self.device_heap];
        }
        return (self.mem_props.memory_heaps[self.device_heap].size * 9 / 10) -| self.device_used;
    }

    /// Evict the least-recently-used unpinned weight buffer, or with `pins` the
    /// least-recently-used pinned one, demoting it (`weight_pin.demote`); false when
    /// there is none to take. Never one an undispatched op holds (`dispatch_use`). Any
    /// recorded-but-unsubmitted dispatches may still reference it, so the pending batch
    /// is flushed first.
    fn evictOneWeight(self: *Context, pins: bool) bool {
        if (pins and !weight_pin.demotable(self)) return false;
        var lru_key: WeightKey = undefined;
        var lru_use: u64 = std.math.maxInt(u64);
        var it = self.weights.map.iterator();
        while (it.next()) |e| {
            if (e.value_ptr.pinned != pins or e.value_ptr.last_use > self.dispatch_use) continue;
            if (e.value_ptr.last_use < lru_use) {
                lru_use = e.value_ptr.last_use;
                lru_key = e.key_ptr.*;
            }
        }
        if (lru_use == std.math.maxInt(u64)) return false;
        if (self.batching) self.flushBatch() catch return false;
        _ = self.d.DeviceWaitIdle(self.device);
        const e = self.weights.map.fetchRemove(lru_key).?;
        if (pins) weight_pin.demote(self, e.value.db.size);
        self.freeDeviceBuffer(e.value.db);
        return true;
    }

    /// Free every unpinned cached weight, returning the bytes freed: after an encode,
    /// that is the text encoder, while a denoiser pinned by an earlier image stays.
    pub fn evictUnpinned(self: *Context) u64 {
        var doomed: std.ArrayList(WeightKey) = .empty;
        defer doomed.deinit(self.gpa);
        var it = self.weights.map.iterator();
        while (it.next()) |e| {
            if (!e.value_ptr.pinned) doomed.append(self.gpa, e.key_ptr.*) catch return 0;
        }
        if (doomed.items.len == 0) return 0;
        self.idleForFree();
        var freed: u64 = 0;
        for (doomed.items) |key| {
            freed += self.weights.map.get(key).?.db.size;
            _ = self.weights.remove(self, key);
        }
        return freed;
    }

    /// `weight_pin.pinMeasured`, demoting the pins above a lowered cap.
    pub fn pinMeasured(self: *Context, working_set: u64, margin: u64, lockstep_block: ?u64) ?u64 {
        const cap = weight_pin.pinMeasured(self, working_set, margin, lockstep_block) orelse return null;
        while (self.pinned_bytes > cap and self.evictOneWeight(true)) {}
        return cap;
    }

    /// Make room for a `need`-byte weight upload: evict LRU weights while
    /// the budget lacks headroom. Exhaustion thereby degrades to per-step
    /// weight re-uploads (streaming) instead of an allocation failure; if
    /// this still can't free enough, createBuffer's OOM retry is the
    /// reactive backstop.
    fn reserveForWeights(self: *Context, need: u64) void {
        // `--vram-budget min`: hold nothing but the set this forward is using.
        // `evictOneWeight` keeps the pinned prefix, so shedding everything it
        // will give up leaves exactly the in-flight weights, at any resolution
        // and without a byte figure to get wrong.
        if (self.min_weights) {
            while (self.evictOneWeight(false)) {}
            return;
        }
        while (self.budgetHeadroom() < need) {
            if (!self.evictOneWeight(false)) return;
        }
    }

    fn beginCmdBuf(self: *Context, cb: vk.CommandBuffer) Error!void {
        try check(self.d.ResetCommandBuffer(cb, 0));
        try check(self.d.BeginCommandBuffer(cb, &.{
            .flags = vk.CommandBufferUsage.one_time_submit,
        }));
        if (prof) |pf| if (cb == self.cmd) {
            self.d.CmdResetQueryPool(cb, pf.pool, 0, Prof.cap);
            self.d.CmdWriteTimestamp(cb, vk.PipelineStage.bottom_of_pipe, pf.pool, 0);
            pf.n = 1;
        };
    }

    /// DIAGNOSTIC (`TP_VK_STATS`): dispatches recorded, submissions made, and
    /// nanoseconds spent inside submit+fence-wait. Total wall time minus the
    /// submit time is CPU RECORDING, which is what says whether this backend is
    /// bound by the GPU, by the driver, or by the fence.
    pub var stat_ops: u64 = 0;
    /// Record a compute barrier after every batched dispatch instead of only where
    /// `hazards` finds a conflict (`TP_VK_FULLBAR`): the A/B arm, and the fallback
    /// if tracking is ever in doubt.
    pub var full_barriers: bool = false;
    /// Compute barriers recorded: without `full_barriers`, the conflicts found.
    pub var stat_barriers: u64 = 0;
    pub var stat_submits: u64 = 0;
    pub var stat_submit_ns: u64 = 0;

    fn submitAndWaitBuf(self: *Context, cb: vk.CommandBuffer) Error!void {
        const t0 = std.Io.Clock.real.now(self.io);
        defer {
            stat_submit_ns +%= @intCast(std.Io.Clock.real.now(self.io).nanoseconds - t0.nanoseconds);
            stat_submits += 1;
        }
        try check(self.d.EndCommandBuffer(cb));
        var cb_mut = cb;
        const submit: vk.SubmitInfo = .{
            .command_buffer_count = 1,
            .p_command_buffers = @ptrCast(&cb_mut),
        };
        try check(self.d.QueueSubmit(self.queue, 1, @ptrCast(&submit), self.fence));
        try check(self.d.WaitForFences(self.device, 1, @ptrCast(&self.fence), vk.TRUE, std.math.maxInt(u64)));
        try check(self.d.ResetFences(self.device, 1, @ptrCast(&self.fence)));
        if (prof) |pf| if (cb == self.cmd) self.profHarvest(pf);
    }

    fn beginCmd(self: *Context) Error!void {
        return self.beginCmdBuf(self.cmd);
    }

    fn submitAndWait(self: *Context) Error!void {
        return self.submitAndWaitBuf(self.cmd);
    }

    /// Command buffer for immediate (non-batched) work: transfers and weight
    /// preparation use `cmd_now` while a batch is being recorded on `cmd`.
    fn nowCmd(self: *Context) vk.CommandBuffer {
        return if (self.batching) self.cmd_now else self.cmd;
    }

    // --- batched submission -------------------------------------------------

    /// Start recording op* dispatches into one command buffer. Weight/bias
    /// cache misses keep working (they run on `cmd_now` and complete before
    /// the batch is submitted); uploads/downloads of batch-visible tensors
    /// flush the pending recording first.
    pub fn beginBatch(self: *Context) Error!void {
        std.debug.assert(!self.batching);
        try self.beginCmd();
        self.batching = true;
        self.batch_n = 0;
        self.hazards.clear();
    }

    /// Submit everything recorded since beginBatch and wait for completion.
    pub fn endBatch(self: *Context) Error!void {
        std.debug.assert(self.batching);
        std.debug.assert(self.indep_remaining == 0); // group left open
        self.closeHazards();
        self.batching = false;
        try self.submitAndWait();
        self.batch_up_off = 0;
    }

    /// Abandon an in-progress batch (error paths): the recorded commands are
    /// dropped; the command buffer is reset on next use.
    pub fn abortBatch(self: *Context) void {
        self.batching = false;
        self.batch_up_off = 0;
        self.indep_remaining = 0;
        self.hazards.clear();
    }

    /// Submit the recording so far, wait, and resume with a fresh command
    /// buffer and descriptor ring.
    fn flushBatch(self: *Context) Error!void {
        std.debug.assert(self.batching);
        const t0 = std.Io.Clock.awake.now(self.io).nanoseconds;
        self.closeHazards();
        try self.submitAndWait();
        self.batch_up_off = 0;
        self.adaptBatchCap(@intCast(std.Io.Clock.awake.now(self.io).nanoseconds - t0));
        try self.beginCmd();
        self.batch_n = 0;
    }

    /// Keeps a submission near `batch_target_ns` on whatever device this is: a watchdog
    /// resets the GPU when one runs for seconds (Windows TDR at 2 s, NVIDIA's
    /// preemption timeout), and how many dispatches that is varies by orders of
    /// magnitude between cards. Shrinks in proportion when a submission ran long,
    /// doubles while they run short.
    fn adaptBatchCap(self: *Context, took_ns: u64) void {
        if (took_ns > batch_target_ns) {
            const scaled = @as(u64, self.batch_cap) * batch_target_ns / took_ns;
            self.batch_cap = @intCast(@max(batch_cap_min, scaled));
        } else if (took_ns < batch_target_ns / 2 and self.batch_n >= self.batch_cap) {
            self.batch_cap = @min(batch_flush_limit, self.batch_cap * 2);
        }
    }

    /// Per-op prologue: outside a batch, start the one-shot command buffer;
    /// inside one, make room in the descriptor ring.
    fn opBegin(self: *Context) Error!void {
        if (self.batching) {
            if (self.batch_n == self.batch_sets.len) try self.flushBatch();
        } else {
            try self.beginCmd();
        }
    }

    /// Most dispatches per submission, which a fast GPU reaches within a few
    /// submissions (`adaptBatchCap`); it still elides ~98% of the fence waits.
    const batch_flush_limit = 512;
    const batch_cap_min = 4;
    /// What a submission is held to: far under any watchdog.
    const batch_target_ns: u64 = 250 * std.time.ns_per_ms;

    /// Declare that the next `n` recorded ops are pairwise independent (no
    /// op reads or writes a buffer another op in the group writes): no
    /// barrier is recorded between them, so their dispatches may overlap on
    /// the device, the tail waves of one fill with the next. One barrier is
    /// still recorded after the group's last op. Read only under
    /// `full_barriers`: otherwise `hazards` decides from the bindings, which
    /// cannot be told a wrong count. Sync (non-batched) mode ignores grouping.
    pub fn independent(self: *Context, n: usize) void {
        std.debug.assert(self.indep_remaining == 0);
        self.indep_remaining = n;
    }

    /// Per-op epilogue: outside a batch, submit-and-wait; inside one, order
    /// this dispatch's writes before every later dispatch's reads/writes
    /// (unless the op is inside an `independent` group).
    fn opEnd(self: *Context) Error!void {
        stat_ops += 1;
        const in_group = self.indep_remaining > 1;
        if (self.indep_remaining > 0) self.indep_remaining -= 1;
        if (self.batching) {
            // With hazard tracking on, `dispatch` already recorded what this needs.
            if (full_barriers and !in_group and !self.no_barriers) {
                const bar: vk.MemoryBarrier = if (getenv("TP_VK_BAR0") != null) .{
                    .src_access_mask = 0,
                    .dst_access_mask = 0,
                } else .{
                    .src_access_mask = vk.Access.shader_write,
                    .dst_access_mask = vk.Access.shader_read | vk.Access.shader_write,
                };
                self.d.CmdPipelineBarrier(self.cmd, vk.PipelineStage.compute_shader, vk.PipelineStage.compute_shader, 0, 1, @ptrCast(&bar), 0, null, 0, null);
                stat_barriers += 1;
            }
            self.profStamp();
            if (self.batch_n >= self.batch_cap) try self.flushBatch();
        } else {
            self.profStamp();
            try self.submitAndWait();
        }
    }

    fn profStamp(self: *Context) void {
        const pf = prof orelse return;
        if (pf.n >= Prof.cap) return;
        self.d.CmdWriteTimestamp(self.cmd, vk.PipelineStage.bottom_of_pipe, pf.pool, pf.n);
        pf.pipes[pf.n] = prof_last;
        pf.n += 1;
    }

    fn profHarvest(self: *Context, pf: *Prof) void {
        defer pf.n = 0;
        if (pf.n < 2) return;
        var ticks: [Prof.cap]u64 = undefined;
        if (self.d.GetQueryPoolResults(self.device, pf.pool, 0, pf.n, pf.n * 8, &ticks, 8, vk.query_result_64_wait) != .success) return;
        for (1..pf.n) |i| {
            const gop = pf.totals.getOrPut(self.gpa, pf.pipes[i]) catch return;
            if (!gop.found_existing) gop.value_ptr.* = .{};
            gop.value_ptr.ns += @as(f64, @floatFromInt(ticks[i] -% ticks[i - 1])) * pf.period_ns;
            gop.value_ptr.count += 1;
        }
    }

    /// The name of a pipeline: its `Elt` entry, or the `Context` field holding it.
    fn pipeName(self: *const Context, p: vk.Pipeline, buf: []u8) []const u8 {
        for (self.pipes_e, 0..) |e, i| if (e == p) return @tagName(@as(Elt, @fromBackingInt(@intCast(i))));
        inline for (@typeInfo(Context).@"struct".field_names, @typeInfo(Context).@"struct".field_types) |name, FieldType| {
            if (FieldType == vk.Pipeline) {
                if (@field(self, name) == p) return name;
            } else if (@typeInfo(FieldType) == .array and @typeInfo(FieldType).array.child == vk.Pipeline) {
                for (@field(self, name), 0..) |e, i| if (e == p) return std.mem.print(buf, "{s}[{d}]", .{ name, i }) catch name;
            }
        }
        return "?";
    }

    fn profReport(self: *Context, pf: *Prof) void {
        const Row = struct { p: vk.Pipeline, ns: f64, count: u64 };
        var rows: std.ArrayList(Row) = .empty;
        defer rows.deinit(self.gpa);
        var total: f64 = 0;
        var it = pf.totals.iterator();
        while (it.next()) |e| {
            rows.append(self.gpa, .{ .p = e.key_ptr.*, .ns = e.value_ptr.ns, .count = e.value_ptr.count }) catch return;
            total += e.value_ptr.ns;
        }
        std.mem.sort(Row, rows.items, {}, struct {
            fn lt(_: void, a: Row, b: Row) bool {
                return a.ns > b.ns;
            }
        }.lt);
        std.debug.print("TP_VK_PROFILE: {d:.1} ms of GPU time over the ops of every batch\n", .{total / 1e6});
        for (rows.items) |r| {
            var buf: [64]u8 = undefined;
            std.debug.print("  {s:<28} {d:9.2} ms {d:5.1}%  {d:7} ops  {d:7.2} us/op\n", .{ self.pipeName(r.p, &buf), r.ns / 1e6, 100 * r.ns / total, r.count, r.ns / 1e3 / @as(f64, @floatFromInt(r.count)) });
        }
    }

    /// y[m, rows] = x[m, cols] @ W^T (+ bias). `dtype_f8` selects the fp8
    /// kernel; otherwise W bytes are f32 words. One synchronous submission:
    /// stage x -> copy to device -> dispatch -> copy y back -> read.
    pub fn matmul(
        self: *Context,
        y: []f32,
        x: []const f32,
        m: usize,
        w_bytes: []const u8,
        dtype_f8: bool,
        rows: usize,
        cols: usize,
        scale: f32,
        bias: ?[]const f32,
    ) Error!void {
        std.debug.assert(!self.batching); // host-visible path is sync-only
        const w_buf = try self.weightBuffer(w_bytes, if (dtype_f8) 1 else 4, rows, cols);
        const x_size = x.len * 4;
        const y_size = y.len * 4;
        const x_mapped = try self.ensureHostBuffer(&self.x_buf, x_size);
        _ = try self.ensureHostBuffer(&self.y_buf, y_size);
        const bias_mapped = try self.ensureHostBuffer(&self.bias_buf, if (bias) |b| b.len * 4 else 16);
        try self.ensureDeviceBuffer(&self.x_dev, x_size);
        try self.ensureDeviceBuffer(&self.y_dev, y_size);
        @memcpy(x_mapped[0..x_size], std.mem.sliceAsBytes(x));
        if (bias) |b| @memcpy(bias_mapped[0 .. b.len * 4], std.mem.sliceAsBytes(b));

        // Bind current buffers.
        const buf_infos = [4]vk.DescriptorBufferInfo{
            .{ .buffer = w_buf },
            .{ .buffer = self.x_dev.buf },
            .{ .buffer = self.y_dev.buf },
            .{ .buffer = self.bias_buf.buf },
        };
        var writes: [4]vk.WriteDescriptorSet = undefined;
        for (&writes, 0..) |*wr, i| {
            wr.* = .{
                .dst_set = self.desc_set,
                .dst_binding = @intCast(i),
                .dst_array_element = 0,
                .descriptor_count = 1,
                .descriptor_type = .storage_buffer,
                .p_image_info = null,
                .p_buffer_info = @ptrCast(&buf_infos[i]),
                .p_texel_buffer_view = null,
            };
        }
        self.d.UpdateDescriptorSets(self.device, writes.len, &writes, 0, null);

        const push: Push = .{
            .m = @intCast(m),
            .rows = @intCast(rows),
            .cols = @intCast(cols),
            .w_stride = @intCast(std.mem.alignForward(usize, rows, tile_n)),
            .has_bias = @intFromBool(bias != null),
            .scale = scale,
        };

        try self.beginCmd();
        {
            const region: vk.BufferCopy = .{ .src_offset = 0, .dst_offset = 0, .size = x_size };
            self.d.CmdCopyBuffer(self.cmd, self.x_buf.buf, self.x_dev.buf, 1, @ptrCast(&region));
            const to_shader: vk.BufferMemoryBarrier = .{
                .src_access_mask = vk.Access.transfer_write,
                .dst_access_mask = vk.Access.shader_read,
                .buffer = self.x_dev.buf,
                .offset = 0,
                .size = vk.WHOLE_SIZE,
            };
            self.d.CmdPipelineBarrier(self.cmd, vk.PipelineStage.transfer, vk.PipelineStage.compute_shader, 0, 0, null, 1, @ptrCast(&to_shader), 0, null);
        }
        try self.bind(self.cmd, if (dtype_f8) self.pipe_f8 else self.pipe_f32);
        self.bindSet(self.pipeline_layout, self.desc_set);
        self.d.CmdPushConstants(self.cmd, self.pipeline_layout, vk.ShaderStage.compute, 0, @sizeOf(Push), &push);
        self.dispatch(
            @intCast(std.math.divCeil(usize, rows, wg_x * tile_n) catch unreachable),
            @intCast(std.math.divCeil(usize, m, wg_y * tile_m) catch unreachable),
            1,
        );
        {
            const to_copy: vk.BufferMemoryBarrier = .{
                .src_access_mask = vk.Access.shader_write,
                .dst_access_mask = vk.Access.transfer_read,
                .buffer = self.y_dev.buf,
                .offset = 0,
                .size = vk.WHOLE_SIZE,
            };
            self.d.CmdPipelineBarrier(self.cmd, vk.PipelineStage.compute_shader, vk.PipelineStage.transfer, 0, 0, null, 1, @ptrCast(&to_copy), 0, null);
            const region: vk.BufferCopy = .{ .src_offset = 0, .dst_offset = 0, .size = y_size };
            self.d.CmdCopyBuffer(self.cmd, self.y_dev.buf, self.y_buf.buf, 1, @ptrCast(&region));
            const to_host: vk.BufferMemoryBarrier = .{
                .src_access_mask = vk.Access.transfer_write,
                .dst_access_mask = vk.Access.host_read,
                .buffer = self.y_buf.buf,
                .offset = 0,
                .size = vk.WHOLE_SIZE,
            };
            self.d.CmdPipelineBarrier(self.cmd, vk.PipelineStage.transfer, vk.PipelineStage.host, 0, 0, null, 1, @ptrCast(&to_host), 0, null);
        }
        try self.submitAndWait();

        @memcpy(std.mem.sliceAsBytes(y), self.y_buf.mapped.?[0..y_size]);
    }
};

// Inside one batch: a copy reads what the first recorded upload wrote, the second upload
// waits for that read, and one download returns both buffers.
test "recorded uploads order against the batch's dispatches, and downloadMany waits once" {
    const gpa = std.testing.allocator;
    var ctx = try test_device.vulkanContext(gpa, std.testing.io);
    defer ctx.deinit();
    const n = 4096;
    var a = try ctx.tensorCreate(n * 4);
    defer ctx.tensorDestroy(&a);
    var b = try ctx.tensorCreate(n * 4);
    defer ctx.tensorDestroy(&b);
    var ones: [n]f32 = undefined;
    var twos: [n]f32 = undefined;
    for (&ones, &twos, 0..) |*o, *t, i| {
        o.* = @floatFromInt(i);
        t.* = -@as(f32, @floatFromInt(i));
    }
    try ctx.tensorUpload(a, std.mem.sliceAsBytes(&twos));
    const submits = Context.stat_submits;
    try ctx.beginBatch();
    try ctx.opElt(.copy, b, a, null, null, .{ .u0 = n }, n, 1, 1);
    try ctx.uploadRecorded(a, 0, std.mem.sliceAsBytes(&ones));
    try ctx.opElt(.copy, a, b, null, null, .{ .u0 = n }, n, 1, 1);
    try ctx.uploadRecorded(a, 0, std.mem.sliceAsBytes(&twos));
    var got_a: [n]f32 = undefined;
    var got_b: [n]f32 = undefined;
    try ctx.downloadMany(&.{ .{ .db = a, .out = std.mem.sliceAsBytes(&got_a) }, .{ .db = b, .out = std.mem.sliceAsBytes(&got_b) } });
    try ctx.endBatch();
    try std.testing.expectEqualSlices(f32, &ones, &got_b);
    try std.testing.expectEqualSlices(f32, &twos, &got_a);
    // The download's submission and the empty one that ends the batch.
    try std.testing.expectEqual(submits + 2, Context.stat_submits);
}

// Slots read their activation rows in pairs (x_div 2) and their experts out of order;
// every row must be byte-identical to the one-row launch decode runs on that expert.
test "a routed-expert GEMV row is the one-row GEMV on its expert, every format, f32 and q8" {
    const gpa = std.testing.allocator;
    var ctx = try test_device.vulkanContext(gpa, std.testing.io);
    defer ctx.deinit();
    const DType = tp_core.dtype.DType;
    const rows = 64;
    const cols = 512;
    const experts = 3;
    const ids = [_]u32{ 2, 0, 1, 2 };
    const slots = ids.len;
    const ids_words = 64;
    var prng = std.Random.DefaultPrng.init(5);
    const rnd = prng.random();
    const wf = try gpa.alloc(f32, experts * rows * cols);
    defer gpa.free(wf);
    for (wf) |*v| v.* = rnd.floatNorm(f32) * 0.05;
    const xs = try gpa.alloc(f32, 2 * cols);
    defer gpa.free(xs);
    for (xs) |*v| v.* = rnd.floatNorm(f32);
    var x = try ctx.tensorCreate(xs.len * 4);
    defer ctx.tensorDestroy(&x);
    try ctx.tensorUpload(x, std.mem.sliceAsBytes(xs));
    var y = try ctx.tensorCreate((ids_words + slots * rows) * 4);
    defer ctx.tensorDestroy(&y);
    try ctx.tensorUpload(y, std.mem.sliceAsBytes(&ids));
    var ref = try ctx.tensorCreate(slots * rows * 4);
    defer ctx.tensorDestroy(&ref);
    const got = try gpa.alloc(f32, slots * rows);
    defer gpa.free(got);
    const want = try gpa.alloc(f32, slots * rows);
    defer gpa.free(want);
    // Each format's group lives to the end: the weight cache keys on the host pointer.
    var groups: std.ArrayList([]align(8) u8) = .empty;
    defer {
        for (groups.items) |g| gpa.free(g);
        groups.deinit(gpa);
    }
    var covered: usize = 0;
    for (DType.block_quants) |dt| {
        const per = dt.storageBytes(rows * cols);
        const group = try gpa.alignedAlloc(u8, .of(u64), per * experts);
        try groups.append(gpa, group);
        _ = tp_core.quants.quantizeChunk(dt, wf, group, experts * rows, cols, null) catch continue;
        covered += 1;
        try ctx.registerWeightGroup(group);
        for ([_]bool{ false, true }) |q8| {
            if (q8 and !ctx.has_int_dot) continue;
            errdefer std.debug.print("{t} {s}\n", .{ dt, if (q8) "q8" else "f32" });
            if (q8) try ctx.opGemvQuantizeXRows(x, 2, cols);
            try ctx.opGemvExperts(dt, y, ids_words, if (q8) null else x, group, 1.0, rows, cols, slots, 2);
            try ctx.tensorDownload(try ctx.view(y, ids_words * 4, slots * rows * 4), std.mem.sliceAsBytes(got));
            for (ids, 0..) |e, sl| {
                const xr = try ctx.view(x, sl / 2 * cols * 4, cols * 4);
                const w = group[e * per ..][0..per];
                if (q8) {
                    try ctx.opGemvQuantizeX(xr, cols);
                    try ctx.opGemvQuantDualQ8(dt, ref, sl * rows, w, 1.0, rows, cols);
                } else try ctx.opGemvQuantDual(dt, ref, sl * rows, xr, w, 1.0, rows, cols);
            }
            try ctx.tensorDownload(ref, std.mem.sliceAsBytes(want));
            try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(got));
        }
    }
    // ggml quantizes everything here but the two codebook formats that need an imatrix.
    try std.testing.expect(covered >= 12);
}

test "a weight inside a registered group binds as a view, bit-identical to its own buffer" {
    const gpa = std.testing.allocator;
    var ctx = try test_device.vulkanContext(gpa, std.testing.io);
    defer ctx.deinit();
    const dt: tp_core.dtype.DType = .q4_0;
    const rows = 256;
    const cols = 1024;
    const experts = 4;
    const per = dt.storageBytes(rows * cols);
    const group = try gpa.alignedAlloc(u8, .of(u64), per * experts);
    defer gpa.free(group);
    var prng = std.Random.DefaultPrng.init(3);
    prng.random().bytes(group);
    var off: usize = 0;
    while (off < group.len) : (off += dt.blockBytes()) std.mem.writeInt(u16, group[off..][0..2], 0x2A66, .little);
    // The same expert's bytes, copied, as a weight of its own.
    const alone = try gpa.dupe(u8, group[2 * per ..][0..per]);
    defer gpa.free(alone);
    const xs = try gpa.alloc(f32, cols);
    defer gpa.free(xs);
    for (xs, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 13)) - 6;
    var x = try ctx.tensorCreate(cols * 4);
    defer ctx.tensorDestroy(&x);
    try ctx.tensorUpload(x, std.mem.sliceAsBytes(xs));
    var y = try ctx.tensorCreate(2 * rows * 4);
    defer ctx.tensorDestroy(&y);
    try ctx.registerWeightGroup(group);
    const before = ctx.weights.map.count();
    try ctx.opGemvQuantDual(dt, y, 0, x, group[2 * per ..][0..per], 1.0, rows, cols);
    try ctx.opGemvQuantDual(dt, y, 0, x, group[3 * per ..][0..per], 1.0, rows, cols);
    // Two experts, one upload: the group's.
    try std.testing.expectEqual(before + 1, ctx.weights.map.count());
    try ctx.opGemvQuantDual(dt, y, 0, x, group[2 * per ..][0..per], 1.0, rows, cols);
    try ctx.opGemvQuantDual(dt, y, rows, x, alone, 1.0, rows, cols);
    const got = try gpa.alloc(f32, 2 * rows);
    defer gpa.free(got);
    try ctx.tensorDownload(y, std.mem.sliceAsBytes(got));
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(got[rows..]), std.mem.sliceAsBytes(got[0..rows]));
}

/// `n` distinct host weights of `size` bytes, for the pinning tests.
const PinScan = struct {
    hosts: [24][]u8 = undefined,
    const size = 8 << 20;

    fn init(gpa: std.mem.Allocator) !PinScan {
        var ps: PinScan = .{};
        for (&ps.hosts, 0..) |*h, i| {
            h.* = try gpa.alloc(u8, size);
            @memset(h.*, @intCast(i));
        }
        return ps;
    }

    fn deinit(ps: *PinScan, gpa: std.mem.Allocator) void {
        for (ps.hosts) |h| gpa.free(h);
    }

    /// One forward's fixed walk over the weights; the bytes it uploaded.
    fn run(ps: *const PinScan, ctx: *Context, n: usize) !u64 {
        return ps.walk(ctx, 0, n);
    }

    /// The walk over weights `from..to`; the bytes it uploaded.
    fn walk(ps: *const PinScan, ctx: *Context, from: usize, to: usize) !u64 {
        const before = ctx.weight_upload_bytes;
        for (ps.hosts[from..to]) |h| {
            _ = try ctx.weightBufferRaw(h);
            ctx.dispatch_use = ctx.use_counter; // the op that read it
        }
        return ctx.weight_upload_bytes - before;
    }

    /// A working set beside the weights, with the upload staging already grown, so
    /// `device_used` past it is weights alone.
    fn workingSet(ctx: *Context) !DeviceBuffer {
        _ = try ctx.ensureHostBuffer(&ctx.staging, size);
        return ctx.tensorCreate(64 << 20);
    }
};

// Gated on a Vulkan device: under a budget, a pin cap set before the working set existed
// leaves room that streamed weights only churn through, and `pinMeasured` turns it into
// pins, so only what cannot fit re-uploads each pass.
test "vulkan pinMeasured pins the room a guessed reserve left to streaming" {
    const gpa = std.testing.allocator;
    var ctx = try test_device.vulkanContext(gpa, std.testing.io);
    defer ctx.deinit();
    var ps = try PinScan.init(gpa);
    defer ps.deinit(gpa);
    // The cache keys on these host buffers, so it lets go of them before they are freed.
    defer ctx.evictWeights();
    const size = PinScan.size;
    const n = ps.hosts.len;

    var ws = try PinScan.workingSet(ctx);
    defer ctx.tensorDestroy(&ws);
    const working_set = ctx.device_used;
    ctx.budget_override = working_set + 16 * size;
    ctx.pin_budget = 4 * size;

    for (0..2) |_| _ = try ps.run(ctx, n);
    const guessed = try ps.run(ctx, n);

    const margin = size;
    const cap = ctx.pinMeasured(working_set, margin, null) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(16 * size - weight_pin.stream_window_weights * size, cap);
    for (0..2) |_| _ = try ps.run(ctx, n);
    const measured = try ps.run(ctx, n);

    errdefer std.debug.print("uploads per pass: guessed {d} MiB, measured {d} MiB; pinned {d} MiB\n", .{ guessed >> 20, measured >> 20, ctx.pinned_bytes >> 20 });
    try std.testing.expectEqual(cap, ctx.pinned_bytes);
    // Every weight past the pins re-uploads each pass, and nothing pinned does.
    try std.testing.expectEqual(@as(u64, n * size - 4 * size), guessed);
    try std.testing.expectEqual(@as(u64, n * size - cap), measured);
    try std.testing.expect(ctx.device_used <= ctx.budget_override);
    try std.testing.expectEqual(@as(?u64, null), ctx.pinMeasured(working_set, margin, null));
}

// Gated on a Vulkan device: an allocation the budget refuses with every cached weight
// pinned demotes pins instead of failing the render, and the cap drops with them so the
// demoted weights stream rather than pin again.
test "vulkan budget refusal demotes pinned weights" {
    const gpa = std.testing.allocator;
    var ctx = try test_device.vulkanContext(gpa, std.testing.io);
    defer ctx.deinit();
    var ps = try PinScan.init(gpa);
    defer ps.deinit(gpa);
    defer ctx.evictWeights();
    const size = PinScan.size;
    const n = 16;

    var ws = try PinScan.workingSet(ctx);
    defer ctx.tensorDestroy(&ws);
    ctx.budget_override = ctx.device_used + n * size;
    ctx.pin_budget = n * size;
    _ = try ps.run(ctx, n);
    try std.testing.expectEqual(@as(u64, n * size), ctx.pinned_bytes);

    var act = try ctx.tensorCreate(3 * size);
    defer ctx.tensorDestroy(&act);
    errdefer std.debug.print("pinned {d} MiB, cap {d} MiB, used {d} of {d} MiB\n", .{ ctx.pinned_bytes >> 20, ctx.pin_budget >> 20, ctx.device_used >> 20, ctx.budget_override >> 20 });
    try std.testing.expectEqual(@as(u64, (n - 3) * size), ctx.pinned_bytes);
    try std.testing.expectEqual(ctx.pinned_bytes, ctx.pin_budget);
    try std.testing.expect(ctx.device_used <= ctx.budget_override);
    // The walk still completes, streaming what was demoted.
    _ = try ps.run(ctx, n);
    try std.testing.expect(ctx.pinned_bytes <= (n - 3) * size);
    try std.testing.expect(ctx.device_used <= ctx.budget_override);
}

// Gated on a Vulkan device: a forward allocates its activations after its first weights
// pinned. Armed with only a margin for them, the activations take room the pins hold and
// the budget refusal demotes pins one at a time, each behind a DeviceWaitIdle; armed from
// the working set an earlier forward measured, nothing demotes.
test "vulkan a pin cap armed from the measured working set demotes nothing" {
    const gpa = std.testing.allocator;
    var ctx = try test_device.vulkanContext(gpa, std.testing.io);
    defer ctx.deinit();
    var ps = try PinScan.init(gpa);
    defer ps.deinit(gpa);
    defer ctx.evictWeights();
    const size = PinScan.size;
    const n = ps.hosts.len;
    const margin = size;

    _ = try ctx.ensureHostBuffer(&ctx.staging, size);
    ctx.budget_override = ctx.device_used + 20 * size;

    const Forward = struct {
        /// From an empty cache, armed with `reserve`: the pins demoted and the working
        /// set it ends holding.
        fn run(c: *Context, p: *const PinScan, reserve: u64) !struct { demoted: u64, ws: u64 } {
            c.evictWeights();
            c.pin_budget = c.budget_override -| reserve;
            c.pin_floor = reserve;
            const d0 = c.demotions;
            _ = try p.walk(c, 0, 4);
            var act = try c.tensorCreate(6 * size);
            defer c.tensorDestroy(&act);
            _ = try p.walk(c, 4, n);
            const ws = c.nonWeightBytes();
            try std.testing.expectEqual(c.device_used - c.pinnedWeightBytes() - c.evictableWeightBytes(), ws);
            try std.testing.expect(c.device_used <= c.budget_override);
            return .{ .demoted = c.demotions - d0, .ws = ws };
        }
    };

    const guessed = try Forward.run(ctx, &ps, margin);
    const measured_reserve = weight_pin.reserve(ctx, weight_pin.expectedWorkingSet(.{ .bytes = guessed.ws, .scratch_cap = 0 }, 0), weight_pin.pinMargin(ctx, margin));
    const measured = try Forward.run(ctx, &ps, measured_reserve);
    errdefer std.debug.print("demoted: guessed {d}, measured {d}; working set {d} MiB, reserve {d} MiB\n", .{ guessed.demoted, measured.demoted, guessed.ws >> 20, measured_reserve >> 20 });
    try std.testing.expect(guessed.demoted > 0);
    try std.testing.expectEqual(@as(u64, 0), measured.demoted);
}

// Gated on a Vulkan device: a forward frees its largest activation before it ends, so
// what it holds afterwards understates what it needed. Armed from that, the next forward
// demotes pins when the activation comes back; armed from the working-set high-water, it
// demotes none.
test "vulkan a pin cap armed from the working-set peak demotes nothing where the after-step set does" {
    const gpa = std.testing.allocator;
    var ctx = try test_device.vulkanContext(gpa, std.testing.io);
    defer ctx.deinit();
    var ps = try PinScan.init(gpa);
    defer ps.deinit(gpa);
    defer ctx.evictWeights();
    const size = PinScan.size;
    const n = ps.hosts.len;

    _ = try ctx.ensureHostBuffer(&ctx.staging, size);
    ctx.budget_override = ctx.device_used + 20 * size;

    const Forward = struct {
        fn run(c: *Context, p: *const PinScan, reserve: u64) !struct { demoted: u64, after: u64, peak: u64 } {
            c.evictWeights();
            c.pin_budget = c.budget_override -| reserve;
            c.pin_floor = reserve;
            c.resetWorkingSetPeak();
            const d0 = c.demotions;
            var held = try c.tensorCreate(size);
            defer c.tensorDestroy(&held);
            _ = try p.walk(c, 0, n);
            var spike = try c.tensorCreate(6 * size);
            c.tensorDestroy(&spike);
            try std.testing.expect(c.device_used <= c.budget_override);
            return .{ .demoted = c.demotions - d0, .after = c.nonWeightBytes(), .peak = c.workingSetPeak() };
        }
    };

    const probe = try Forward.run(ctx, &ps, 12 * size);
    try std.testing.expectEqual(@as(u64, 0), probe.demoted);
    try std.testing.expectEqual(probe.after + 6 * size, probe.peak);
    const reserveFor = struct {
        fn f(c: *Context, ws: u64) u64 {
            return weight_pin.reserve(c, weight_pin.expectedWorkingSet(.{ .bytes = ws, .scratch_cap = 0 }, 0), weight_pin.pinMargin(c, size));
        }
    }.f;
    const after = try Forward.run(ctx, &ps, reserveFor(ctx, probe.after));
    const peak = try Forward.run(ctx, &ps, reserveFor(ctx, probe.peak));
    errdefer std.debug.print("demoted: after-step arm {d}, peak arm {d}; working set {d} MiB after, {d} MiB peak\n", .{ after.demoted, peak.demoted, probe.after >> 20, probe.peak >> 20 });
    try std.testing.expect(after.demoted > 0);
    try std.testing.expectEqual(@as(u64, 0), peak.demoted);
    try std.testing.expectEqual(probe.peak, peak.peak);
}

// Gated on a Vulkan device: an op fetches its weights, then may grow a scratch before it
// dispatches. When that allocation needs room, the weight it already fetched (here the
// only unpinned one) must stay, or the dispatch binds a freed buffer.
test "vulkan eviction for room passes over a weight its op has not dispatched" {
    const gpa = std.testing.allocator;
    var ctx = try test_device.vulkanContext(gpa, std.testing.io);
    defer ctx.deinit();
    var ps = try PinScan.init(gpa);
    defer ps.deinit(gpa);
    defer ctx.evictWeights();
    const size = PinScan.size;

    var ws = try PinScan.workingSet(ctx);
    defer ctx.tensorDestroy(&ws);
    ctx.budget_override = ctx.device_used + 4 * size;
    ctx.pin_budget = 3 * size;
    _ = try ps.run(ctx, 3);
    const fetched = ps.hosts[3];
    _ = try ctx.weightBufferRaw(fetched);

    var scratch = try ctx.tensorCreate(size);
    defer ctx.tensorDestroy(&scratch);
    errdefer std.debug.print("pinned {d} MiB, cached {d} weights\n", .{ ctx.pinned_bytes >> 20, ctx.weights.map.count() });
    try std.testing.expect(ctx.weights.map.contains(Context.weightKey(fetched, .raw)));
    try std.testing.expectEqual(@as(u64, 2 * size), ctx.pinned_bytes);
}

test "evicting a weight group's bytes keeps the group, and evicting its range forgets it" {
    const gpa = std.testing.allocator;
    var ctx = try test_device.vulkanContext(gpa, std.testing.io);
    defer ctx.deinit();
    const dt: tp_core.dtype.DType = .q4_0;
    const rows = 256;
    const cols = 1024;
    const per = dt.storageBytes(rows * cols);
    const group = try gpa.alignedAlloc(u8, .of(u64), per * 4);
    defer gpa.free(group);
    var prng = std.Random.DefaultPrng.init(5);
    prng.random().bytes(group);
    var off: usize = 0;
    while (off < group.len) : (off += dt.blockBytes()) std.mem.writeInt(u16, group[off..][0..2], 0x2A66, .little);
    var x = try ctx.tensorCreate(cols * 4);
    defer ctx.tensorDestroy(&x);
    const xs = try gpa.alloc(f32, cols);
    defer gpa.free(xs);
    @memset(xs, 1);
    try ctx.tensorUpload(x, std.mem.sliceAsBytes(xs));
    var y = try ctx.tensorCreate(rows * 4);
    defer ctx.tensorDestroy(&y);
    try ctx.registerWeightGroup(group);
    const Check = struct {
        fn cachedLen(c: *Context, want: usize) !void {
            try std.testing.expectEqual(1, c.weights.map.count());
            var it = c.weights.map.keyIterator();
            const k = it.next().?;
            errdefer std.debug.print("cached {d} bytes, want {d}\n", .{ k.len, want });
            try std.testing.expectEqual(want, k.len);
        }
    };
    try ctx.opGemvQuantDual(dt, y, 0, x, group[per..][0..per], 1.0, rows, cols);
    try Check.cachedLen(ctx, group.len);
    // An offloaded layer's group comes back as a group.
    ctx.evictWeightBytes(group);
    try std.testing.expectEqual(0, ctx.weights.map.count());
    try ctx.opGemvQuantDual(dt, y, 0, x, group[per..][0..per], 1.0, rows, cols);
    try Check.cachedLen(ctx, group.len);
    // A freed span handed out again holds weights of their own, not views of an upload
    // of the old group's whole span.
    ctx.evictWeightRange(group);
    try std.testing.expectEqual(0, ctx.weights.map.count());
    try ctx.opGemvQuantDual(dt, y, 0, x, group[per..][0..per], 1.0, rows, cols);
    try Check.cachedLen(ctx, per);
}

test "every kernel module, patched as at load, has well-typed access chains, divisions, stores and buffer structs" {
    const gpa = std.testing.allocator;
    const dual_caps = [_]u32{ spv.cap_group_nonuniform, spv.cap_group_nonuniform_arithmetic, spv.cap_storage_buffer_16bit };
    const modules = [_]struct { name: []const u8, code: []const u8, caps: []const u32 }{
        .{ .name = "eltwise", .code = eltwise_spv, .caps = &.{} },
        .{ .name = "dual", .code = dual_spv, .caps = &dual_caps },
        .{ .name = "matmul_f8", .code = matmul_f8_spv, .caps = &.{} },
        .{ .name = "matmul_f32", .code = matmul_f32_spv, .caps = &.{} },
        .{ .name = "transpose", .code = transpose_spv, .caps = &.{} },
        .{ .name = "attn_batched", .code = attn_batched_spv, .caps = &.{} },
    };
    for (modules) |m| {
        const patched = try patchKernelModule(gpa, m.code, m.caps, null);
        defer gpa.free(patched);
        const errs = try spv.typeErrors(gpa, patched);
        errdefer std.debug.print("{s}: {any}\n", .{ m.name, errs });
        try std.testing.expectEqual(spv.TypeErrors{}, errs);
    }
}

test "every eltwise and dual kernel's bindings are tracked, and it writes only what it binds" {
    const gpa = std.testing.allocator;
    const dual_caps = [_]u32{ spv.cap_group_nonuniform, spv.cap_group_nonuniform_arithmetic, spv.cap_storage_buffer_16bit };
    const spv_e = try patchKernelModule(gpa, eltwise_spv, &.{}, null);
    defer gpa.free(spv_e);
    const spv_dual = try patchKernelModule(gpa, dual_spv, &dual_caps, null);
    defer gpa.free(spv_dual);
    var cuts_e: spv.Cuts = try .init(gpa, spv_e);
    defer cuts_e.deinit(gpa);
    var cuts_dual: spv.Cuts = try .init(gpa, spv_dual);
    defer cuts_dual.deinit(gpa);
    for (elt_entry_sizes) |es| {
        const one = try (if (es.src == .dual) &cuts_dual else &cuts_e).cut(gpa, es.name);
        defer gpa.free(one);
        const acc = try hazard.bindingAccess(gpa, one);
        errdefer std.debug.print("{s}: used {b:0>4} written {b:0>4} untracked {}\n", .{ es.name, acc.used, acc.written, acc.untracked });
        try std.testing.expect(!acc.untracked);
        try std.testing.expect(acc.written != 0);
        try std.testing.expect(acc.written & ~acc.used == 0);
    }
}

// GPU tests run only when a Vulkan device is actually present, and only
// when opted in via the `testdata/gpu-tests` marker: the NVIDIA 580 driver
// faults on Zig-emitted workgroup-storage kernels (validator-clean; fine on
// RADV/llvmpipe), which would kill the test process.
test "gpu typed dual kernels agree with their f32 instance" {
    const gpa = std.testing.allocator;
    var ctx = try test_device.vulkanContext(gpa, std.testing.io);
    defer ctx.deinit();
    // Each kernel's 16-bit instance against its f32 one on inputs already rounded to
    // 16 bits: both compute in f32, so an output may differ by one rounding at most.
    const rows = 4;
    const dim = 6144;
    const n = rows * dim;
    const half = 64;
    const heads = dim / (2 * half);
    // A slot: element count, whether it is an activation (the instance's dtype),
    // whether it is compared, and whether it holds f16 words in both instances.
    const S = struct { len: usize, act: bool = false, out: bool = false, h16: bool = false };
    const C = struct { base: []const u8, s: [4]?S, push: EltPush, total: usize };
    const cases = [_]C{
        .{ .base = "add", .s = .{ .{ .len = n, .act = true, .out = true }, .{ .len = n, .act = true }, null, null }, .push = .{ .u0 = n }, .total = n },
        .{ .base = "gated_add", .s = .{ .{ .len = n, .act = true, .out = true }, .{ .len = n, .act = true }, .{ .len = 2 * dim }, null }, .push = .{ .u0 = n, .u1 = dim, .u2 = dim }, .total = n },
        .{ .base = "sigmoid_mul", .s = .{ .{ .len = n, .act = true, .out = true }, .{ .len = n, .act = true }, null, null }, .push = .{ .u0 = n }, .total = n },
        .{ .base = "silu_mul", .s = .{ .{ .len = n, .act = true, .out = true }, .{ .len = n, .act = true }, null, null }, .push = .{ .u0 = n }, .total = n },
        .{ .base = "situ", .s = .{ .{ .len = n, .act = true, .out = true }, .{ .len = n, .act = true }, null, null }, .push = .{ .u0 = n }, .total = n },
        .{ .base = "dup_up_add", .s = .{ .{ .len = n, .act = true, .out = true }, .{ .len = n / 2, .act = true }, null, null }, .push = .{ .u0 = n, .u1 = 96, .u2 = 192, .u3 = 8, .u4 = 2 }, .total = n },
        .{ .base = "add_scaled", .s = .{ .{ .len = n, .act = true, .out = true }, .{ .len = n }, null, null }, .push = .{ .u0 = n, .f0 = 0.0625 }, .total = n },
        .{ .base = "gated_add_scaled", .s = .{ .{ .len = n, .act = true, .out = true }, .{ .len = n }, .{ .len = 2 * dim }, null }, .push = .{ .u0 = n, .u1 = dim, .u2 = dim, .f0 = 0.0625 }, .total = n },
        .{ .base = "rope_inter", .s = .{ .{ .len = n, .act = true, .out = true }, null, .{ .len = 2 * rows * half }, null }, .push = .{ .u0 = n / 2, .u1 = half, .u2 = rows * half, .u3 = heads }, .total = n / 2 },
        .{ .base = "rmsnorm", .s = .{ .{ .len = n, .act = true }, .{ .len = n, .act = true, .out = true }, .{ .len = dim }, null }, .push = .{ .u0 = rows, .u1 = dim, .f0 = 1e-5 }, .total = rows },
        .{ .base = "rms_mod", .s = .{ .{ .len = n, .act = true }, .{ .len = n, .act = true, .out = true }, .{ .len = 2 * dim }, null }, .push = .{ .u0 = rows, .u1 = dim, .u3 = dim, .f0 = 1e-5 }, .total = rows },
        .{ .base = "rms_mod_h16", .s = .{ .{ .len = n, .act = true }, .{ .len = n, .out = true, .h16 = true }, .{ .len = 2 * dim }, null }, .push = .{ .u0 = rows, .u1 = dim, .u3 = dim, .u5 = rows, .f0 = 1e-5, .f1 = 0.5 }, .total = rows },
        .{ .base = "act_steer", .s = .{ .{ .len = n, .act = true, .out = true }, null, .{ .len = dim }, null }, .push = .{ .u0 = rows, .u1 = dim, .u2 = 1, .u3 = 1, .f0 = 0.1 }, .total = rows },
        .{ .base = "geglu", .s = .{ .{ .len = 2 * n, .act = true }, .{ .len = n, .act = true, .out = true }, null, null }, .push = .{ .u0 = n, .u1 = dim }, .total = n },
        .{ .base = "copy", .s = .{ .{ .len = n, .act = true }, .{ .len = n, .act = true, .out = true }, null, null }, .push = .{ .u0 = n }, .total = n },
        .{ .base = "concat_ch", .s = .{ .{ .len = n / 2, .act = true }, .{ .len = n, .act = true, .out = true }, null, null }, .push = .{ .u0 = n / 2, .u1 = dim / 2, .u2 = dim, .u3 = dim / 2 }, .total = n / 2 },
        .{ .base = "layernorm", .s = .{ .{ .len = n, .act = true }, .{ .len = n, .act = true, .out = true }, .{ .len = dim }, .{ .len = dim } }, .push = .{ .u0 = rows, .u1 = dim, .f0 = 1e-5 }, .total = rows },
        .{ .base = "add_bias_rows", .s = .{ .{ .len = n, .act = true, .out = true }, .{ .len = dim }, null, null }, .push = .{ .u0 = n, .u1 = dim }, .total = n },
        .{ .base = "bias_compact", .s = .{ .{ .len = rows * (dim + 64) }, .{ .len = dim }, null, .{ .len = n, .act = true, .out = true } }, .push = .{ .u0 = n, .u1 = dim, .u2 = dim + 64, .f0 = 1 }, .total = n },
        .{ .base = "modulate", .s = .{ .{ .len = n, .act = true, .out = true }, null, .{ .len = 2 * dim }, null }, .push = .{ .u0 = n, .u1 = dim, .u3 = dim }, .total = n },
        .{ .base = "ln_mod", .s = .{ .{ .len = n, .act = true }, .{ .len = n, .act = true, .out = true }, .{ .len = 2 * dim }, null }, .push = .{ .u0 = rows, .u1 = dim, .u3 = dim, .f0 = 1e-6 }, .total = rows },
        .{ .base = "gelu", .s = .{ .{ .len = n, .act = true, .out = true }, null, null, null }, .push = .{ .u0 = n }, .total = n },
        .{ .base = "gelu_erf", .s = .{ .{ .len = n, .act = true, .out = true }, null, null, null }, .push = .{ .u0 = n }, .total = n },
        .{ .base = "compact_acc", .s = .{ .{ .len = rows * (dim + 64) }, null, null, .{ .len = n, .act = true, .out = true } }, .push = .{ .u0 = n, .u1 = dim, .u2 = dim + 64, .f0 = 0.5 }, .total = n },
    };
    const round = struct {
        fn bits(dt: Dt, v: f32) u16 {
            return if (dt == .f16) @bitCast(@as(f16, @floatCast(v))) else @import("tp_core").dtype.f32ToBf16(v);
        }
        fn widen(dt: Dt, b: u16) f32 {
            return if (dt == .f16) @as(f16, @bitCast(b)) else @bitCast(@as(u32, b) << 16);
        }
    };
    var prng = std.Random.DefaultPrng.init(0x7e5);
    const rand = prng.random();
    inline for (cases) |c| {
        inline for (.{ Dt.f16, Dt.bf16 }) |dt| {
            var host: [4][]f32 = undefined;
            var made: usize = 0;
            defer for (host[0..made]) |h| gpa.free(h);
            for (c.s, 0..) |slot, i| {
                host[i] = try gpa.alloc(f32, if (slot) |sl| sl.len else 1);
                made += 1;
                for (host[i]) |*v| v.* = rand.floatNorm(f32) * 2;
                if (slot) |sl| if (sl.act) for (host[i]) |*v| {
                    v.* = round.widen(dt, round.bits(dt, v.*));
                };
            }
            var b32: [4]DeviceBuffer = undefined;
            var b16: [4]DeviceBuffer = undefined;
            for (0..4) |i| {
                const sl = c.s[i] orelse S{ .len = 1 };
                b32[i] = try ctx.tensorCreate(sl.len * 4);
                b16[i] = try ctx.tensorCreate(sl.len * 4);
                try ctx.tensorUpload(b32[i], std.mem.sliceAsBytes(host[i]));
                if (sl.act) {
                    const w = try gpa.alloc(u16, sl.len);
                    defer gpa.free(w);
                    for (w, host[i]) |*o, v| o.* = round.bits(dt, v);
                    try ctx.tensorUpload(b16[i], std.mem.sliceAsBytes(w));
                    b16[i].dt = dt;
                } else try ctx.tensorUpload(b16[i], std.mem.sliceAsBytes(host[i]));
            }
            defer for (0..4) |i| {
                ctx.tensorDestroy(&b32[i]);
                ctx.tensorDestroy(&b16[i]);
            };
            const opt = struct {
                fn f(s: ?S, b: DeviceBuffer) ?DeviceBuffer {
                    return if (s != null) b else null;
                }
            }.f;
            try ctx.opElt(eltAt(c.base, .f32), opt(c.s[0], b32[0]), opt(c.s[1], b32[1]), opt(c.s[2], b32[2]), opt(c.s[3], b32[3]), c.push, c.total, 1, 1);
            try ctx.opElt(eltAt(c.base, dt), opt(c.s[0], b16[0]), opt(c.s[1], b16[1]), opt(c.s[2], b16[2]), opt(c.s[3], b16[3]), c.push, c.total, 1, 1);
            for (c.s, 0..) |slot, i| {
                const sl = slot orelse continue;
                if (!sl.out) continue;
                const words = if (sl.h16) sl.len else sl.len;
                const want = try gpa.alloc(u16, words);
                defer gpa.free(want);
                const got = try gpa.alloc(u16, words);
                defer gpa.free(got);
                if (sl.h16) {
                    try ctx.tensorDownload(try ctx.view(b32[i], 0, words * 2), std.mem.sliceAsBytes(want));
                } else {
                    const w32 = try gpa.alloc(f32, sl.len);
                    defer gpa.free(w32);
                    try ctx.tensorDownload(b32[i], std.mem.sliceAsBytes(w32));
                    for (want, w32) |*o, v| o.* = round.bits(dt, v);
                }
                try ctx.tensorDownload(try ctx.view(b16[i], 0, words * 2), std.mem.sliceAsBytes(got));
                var bad: usize = 0;
                var first: usize = 0;
                for (want, got, 0..) |a, b, j| {
                    const d = @as(i32, a) - @as(i32, b);
                    if (d > 1 or d < -1) {
                        if (bad == 0) first = j;
                        bad += 1;
                    }
                }
                errdefer std.debug.print("{s} at {t}: {d} of {d} outputs off by more than one rounding (first [{d}]: {d} vs {d})\n", .{ c.base, dt, bad, words, first, round.widen(dt, want[first]), round.widen(dt, got[first]) });
                try std.testing.expectEqual(@as(usize, 0), bad);
            }
        }
    }
}

test "gpu allFinite catches one inf or nan at every width" {
    const gpa = std.testing.allocator;
    var ctx = try test_device.vulkanContext(gpa, std.testing.io);
    defer ctx.deinit();
    const n = 100_003;
    var db = try ctx.tensorCreate(n * 4);
    defer ctx.tensorDestroy(&db);
    for ([_]Dt{ .f32, .f16, .bf16 }) |dt| {
        for ([_]?f32{ null, std.math.inf(f32), std.math.nan(f32) }) |bad| {
            const host = try gpa.alloc(f32, n);
            defer gpa.free(host);
            for (host, 0..) |*v, i| v.* = @floatFromInt(i % 977);
            if (bad) |b| host[n - 2] = b;
            if (dt == .f32) {
                try ctx.tensorUpload(db, std.mem.sliceAsBytes(host));
            } else {
                const h16 = try gpa.alloc(u16, n);
                defer gpa.free(h16);
                for (h16, host) |*o, v| o.* = if (dt == .f16) @bitCast(@as(f16, @floatCast(v))) else @import("tp_core").dtype.f32ToBf16(v);
                try ctx.tensorUpload(db, std.mem.sliceAsBytes(h16));
            }
            errdefer std.debug.print("allFinite at {t} with {?d}\n", .{ dt, bad });
            try std.testing.expectEqual(bad == null, try ctx.allFinite(db.as(dt), n));
        }
    }
}

test "gpu f32 to 16-bit stores round to nearest even" {
    const gpa = std.testing.allocator;
    var ctx = try test_device.vulkanContext(gpa, std.testing.io);
    defer ctx.deinit();
    // Values just past and exactly at the midpoint between two neighbouring f16s, of
    // both signs: truncation rounds every one of them toward zero.
    const n = 4096;
    const src = try gpa.alloc(f32, n);
    defer gpa.free(src);
    var prng = std.Random.DefaultPrng.init(17);
    for (src, 0..) |*v, i| {
        const a: f16 = @floatCast(prng.random().floatNorm(f32) * 100);
        const b: f16 = @bitCast(@as(u16, @bitCast(a)) + 1);
        const mid = (@as(f32, a) + @as(f32, b)) / 2;
        const past = mid + @abs(@as(f32, b) - @as(f32, a)) / 8;
        v.* = if (i % 2 == 0) past else mid;
    }
    var sd = try ctx.tensorCreate(n * 4);
    defer ctx.tensorDestroy(&sd);
    try ctx.tensorUpload(sd, std.mem.sliceAsBytes(src));
    var dd = try ctx.tensorCreate(n * 2);
    defer ctx.tensorDestroy(&dd);
    const got = try gpa.alloc(u16, n);
    defer gpa.free(got);
    for ([_]Dt{ .f16, .bf16 }) |dt| {
        try ctx.opElt(eltCopy(.f32, dt), sd, dd.as(dt), null, null, .{ .u0 = n }, n, 1, 1);
        try ctx.tensorDownload(dd, std.mem.sliceAsBytes(got));
        var wrong: usize = 0;
        for (src, got) |v, g| {
            const want: u16 = if (dt == .f16) @bitCast(@as(f16, @floatCast(v))) else @import("tp_core").dtype.f32ToBf16(v);
            if (g != want) wrong += 1;
        }
        errdefer std.debug.print("{t}: {d} of {d} stores not round-to-nearest-even\n", .{ dt, wrong, n });
        try std.testing.expectEqual(@as(usize, 0), wrong);
    }
}

test "gpu gdn kernels match cpu reference" {
    const gpa = std.testing.allocator;
    var ctx = try test_device.vulkanContext(gpa, std.testing.io);
    defer ctx.deinit();
    var prng = std.Random.DefaultPrng.init(555);
    const rand = prng.random();
    const expect = std.testing.expectApproxEqAbs;

    // --- gdn_gates: decay = exp(a*softplus(alpha+dt)), beta = sigmoid(braw) ---
    {
        const heads = 16;
        const ab = try gpa.alloc(f32, 2 * heads); // [alpha | beta_raw]
        defer gpa.free(ab);
        const adt = try gpa.alloc(f32, 2 * heads); // [a | dt_bias]
        defer gpa.free(adt);
        for (ab) |*v| v.* = rand.floatNorm(f32);
        for (adt) |*v| v.* = rand.floatNorm(f32) * 0.5;
        var ab_d = try ctx.tensorCreate(2 * heads * 4);
        var adt_d = try ctx.tensorCreate(2 * heads * 4);
        var g_d = try ctx.tensorCreate(2 * heads * 4);
        defer {
            ctx.tensorDestroy(&ab_d);
            ctx.tensorDestroy(&adt_d);
            ctx.tensorDestroy(&g_d);
        }
        try ctx.tensorUpload(ab_d, std.mem.sliceAsBytes(ab));
        try ctx.tensorUpload(adt_d, std.mem.sliceAsBytes(adt));
        try ctx.opGdnGates(ab_d, adt_d, g_d, heads);
        const g = try gpa.alloc(f32, 2 * heads);
        defer gpa.free(g);
        try ctx.tensorDownload(g_d, std.mem.sliceAsBytes(g));
        for (0..heads) |h| {
            const s = ab[h] + adt[heads + h];
            const sp = if (s > 20.0) s else @log(1.0 + @exp(s));
            try expect(@exp(adt[h] * sp), g[h], 1e-4);
            try expect(1.0 / (1.0 + @exp(-ab[heads + h])), g[heads + h], 1e-4);
        }
    }

    // --- gdn_conv_step: depthwise causal conv (taps 4) + SiLU, rolling state ---
    {
        const ch = 96;
        const taps = 4;
        const st = try gpa.alloc(f32, ch * (taps - 1));
        defer gpa.free(st);
        const x = try gpa.alloc(f32, ch);
        defer gpa.free(x);
        const w = try gpa.alloc(f32, ch * taps);
        defer gpa.free(w);
        for (st) |*v| v.* = rand.floatNorm(f32);
        for (x) |*v| v.* = rand.floatNorm(f32);
        for (w) |*v| v.* = rand.floatNorm(f32);
        // CPU reference (mutates copies).
        const st_ref = try gpa.dupe(f32, st);
        defer gpa.free(st_ref);
        const out_ref = try gpa.alloc(f32, ch);
        defer gpa.free(out_ref);
        for (0..ch) |c| {
            const s = st_ref[c * (taps - 1) ..][0 .. taps - 1];
            const ww = w[c * taps ..][0..taps];
            var acc: f32 = ww[taps - 1] * x[c];
            for (0..taps - 1) |k| acc += ww[k] * s[k];
            for (0..taps - 2) |k| s[k] = s[k + 1];
            s[taps - 2] = x[c];
            out_ref[c] = acc / (1.0 + @exp(-acc));
        }
        var st_d = try ctx.tensorCreate(ch * (taps - 1) * 4);
        var x_d = try ctx.tensorCreate(ch * 4);
        var w_d = try ctx.tensorCreate(ch * taps * 4);
        var o_d = try ctx.tensorCreate(ch * 4);
        defer {
            ctx.tensorDestroy(&st_d);
            ctx.tensorDestroy(&x_d);
            ctx.tensorDestroy(&w_d);
            ctx.tensorDestroy(&o_d);
        }
        try ctx.tensorUpload(st_d, std.mem.sliceAsBytes(st));
        try ctx.tensorUpload(x_d, std.mem.sliceAsBytes(x));
        try ctx.tensorUpload(w_d, std.mem.sliceAsBytes(w));
        try ctx.opGdnConvStep(st_d, x_d, w_d, o_d, ch, taps);
        const o = try gpa.alloc(f32, ch);
        defer gpa.free(o);
        const st_out = try gpa.alloc(f32, ch * (taps - 1));
        defer gpa.free(st_out);
        try ctx.tensorDownload(o_d, std.mem.sliceAsBytes(o));
        try ctx.tensorDownload(st_d, std.mem.sliceAsBytes(st_out));
        for (o, out_ref) |gv, rv| try expect(rv, gv, 1e-4);
        for (st_out, st_ref) |gv, rv| try expect(rv, gv, 1e-4);
    }

    // --- gdn_delta_step: per-head delta rule over dd x dd state ---
    {
        const heads = 4;
        const dd = 16;
        const kheads = 2;
        const scale: f32 = 1.0 / @sqrt(@as(f32, dd));
        const qkdim = kheads * dd;
        const vdim = heads * dd;
        const co = try gpa.alloc(f32, 2 * qkdim + vdim); // q | k | v
        defer gpa.free(co);
        const gates = try gpa.alloc(f32, 2 * heads); // decay | beta
        defer gpa.free(gates);
        const state = try gpa.alloc(f32, heads * dd * dd);
        defer gpa.free(state);
        for (co) |*v| v.* = rand.floatNorm(f32) * 0.3;
        for (state) |*v| v.* = rand.floatNorm(f32) * 0.1;
        for (0..heads) |h| {
            gates[h] = 0.9 + rand.float(f32) * 0.09; // decay in (0.9,0.99)
            gates[heads + h] = rand.float(f32); // beta in (0,1)
        }
        // CPU reference.
        const st_ref = try gpa.dupe(f32, state);
        defer gpa.free(st_ref);
        const o_ref = try gpa.alloc(f32, vdim);
        defer gpa.free(o_ref);
        var m: [128]f32 = undefined;
        var dl: [128]f32 = undefined;
        for (0..heads) |h| {
            const decay = gates[h];
            const beta = gates[heads + h];
            const kh = co[qkdim + (h % kheads) * dd ..][0..dd];
            const qh = co[(h % kheads) * dd ..][0..dd];
            const vh = co[2 * qkdim + h * dd ..][0..dd];
            const S = st_ref[h * dd * dd ..][0 .. dd * dd];
            for (0..dd) |j| m[j] = 0;
            for (0..dd) |i| {
                for (0..dd) |j| {
                    S[i * dd + j] *= decay;
                    m[j] += S[i * dd + j] * kh[i];
                }
            }
            for (0..dd) |j| dl[j] = (vh[j] - m[j]) * beta;
            const oh = o_ref[h * dd ..][0..dd];
            for (0..dd) |j| oh[j] = 0;
            for (0..dd) |i| {
                const qi = qh[i] * scale;
                for (0..dd) |j| {
                    S[i * dd + j] += kh[i] * dl[j];
                    oh[j] += S[i * dd + j] * qi;
                }
            }
        }
        var co_d = try ctx.tensorCreate(co.len * 4);
        var g_d = try ctx.tensorCreate(gates.len * 4);
        var s_d = try ctx.tensorCreate(state.len * 4);
        var o_d = try ctx.tensorCreate(vdim * 4);
        defer {
            ctx.tensorDestroy(&co_d);
            ctx.tensorDestroy(&g_d);
            ctx.tensorDestroy(&s_d);
            ctx.tensorDestroy(&o_d);
        }
        try ctx.tensorUpload(co_d, std.mem.sliceAsBytes(co));
        try ctx.tensorUpload(g_d, std.mem.sliceAsBytes(gates));
        try ctx.tensorUpload(s_d, std.mem.sliceAsBytes(state));
        try ctx.opGdnDeltaStep(s_d, co_d, g_d, o_d, heads, dd, kheads, 1, scale);
        const o = try gpa.alloc(f32, vdim);
        defer gpa.free(o);
        const s_out = try gpa.alloc(f32, state.len);
        defer gpa.free(s_out);
        try ctx.tensorDownload(o_d, std.mem.sliceAsBytes(o));
        try ctx.tensorDownload(s_d, std.mem.sliceAsBytes(s_out));
        for (o, o_ref) |gv, rv| try expect(rv, gv, 1e-3);
        for (s_out, st_ref) |gv, rv| try expect(rv, gv, 1e-3);
    }
}

// The dual row GEMV (`opGemvQuantDual`), this arm of the body the CUDA backend
// also runs, over the six formats whose ONLY decode it is. Same reference as the
// cooperative test above, and needed separately from the CUDA one because the two
// targets compile the body through different compilers and bind its table to a
// different slot: an unbound or misaligned table decodes to plausible small
// numbers here and to the right ones there.
test "gpu dual gemv matches ggml on every block quant" {
    const gpa = std.testing.allocator;
    var ctx = try test_device.vulkanContext(gpa, std.testing.io);
    defer ctx.deinit();
    const dtypes = @import("tp_core").dtype;
    const quants = @import("tp_core").quants;

    const rows = 64;
    const cols = 512;
    var prng = std.Random.DefaultPrng.init(0xC0DE);
    const rand = prng.random();

    const x = try gpa.alloc(f32, cols);
    defer gpa.free(x);
    for (x) |*v| v.* = rand.floatNorm(f32) * 0.5;
    var x_d = try ctx.tensorCreate(cols * 4);
    var y_d = try ctx.tensorCreate(rows * 4);
    defer {
        ctx.tensorDestroy(&x_d);
        ctx.tensorDestroy(&y_d);
    }
    try ctx.tensorUpload(x_d, std.mem.sliceAsBytes(x));
    const y = try gpa.alloc(f32, rows);
    defer gpa.free(y);
    const row_f32 = try gpa.alloc(f32, cols);
    defer gpa.free(row_f32);

    const dts = dtypes.DType.block_quants;
    const d16: u16 = 0x2A66; // ~0.05
    const min16: u16 = 0x251F; // ~0.02
    // Every buffer stays alive to the end: the device weight cache keys on the
    // host pointer, so a free and a realloc at the same address would alias.
    var ws: [dts.len][]u8 = undefined;
    inline for (dts, 0..) |dt, i| {
        ws[i] = try gpa.alloc(u8, dt.storageBytes(rows * cols));
        rand.bytes(ws[i]);
        quants.pinScales(dt, ws[i], d16, min16);
    }
    defer for (ws) |w| gpa.free(w);

    inline for (dts, 0..) |dt, i| {
        try ctx.opGemvQuantDual(dt, y_d, 0, x_d, ws[i], 1.0, rows, cols);
        try ctx.tensorDownload(y_d, std.mem.sliceAsBytes(y));
        const row_bytes = dt.storageBytes(cols);
        for (0..rows) |r| {
            quants.dequantSlice(dt, ws[i][r * row_bytes ..][0..row_bytes], 0, cols, row_f32);
            var acc: f64 = 0;
            for (row_f32, x) |wv, xv| acc += @as(f64, wv) * xv;
            std.testing.expectApproxEqAbs(@as(f32, @floatCast(acc)), y[r], 2e-2) catch |e| {
                std.debug.print("dtype {s} (dual) row {d}: gpu {d} cpu {d}\n", .{ @tagName(dt), r, y[r], acc });
                return e;
            };
        }
    }
}

// The embedding gather at every table dtype against the host gather's own decode
// (`safetensors.convertToF32`), several ids per launch, one repeated.
test "gpu embed gather matches the host decode at every table dtype" {
    const gpa = std.testing.allocator;
    var ctx = try test_device.vulkanContext(gpa, std.testing.io);
    defer ctx.deinit();
    const DType = tp_core.dtype.DType;

    const vocab = 8;
    const h = 256;
    const ids = [_]u32{ 5, 0, 7, 5 };
    const scale: f32 = 0.75;
    var x_d = try ctx.tensorCreate(ids.len * h * 4);
    defer ctx.tensorDestroy(&x_d);
    var ids_d = try ctx.tensorCreate(ids.len * 4);
    defer ctx.tensorDestroy(&ids_d);
    try ctx.tensorUpload(ids_d, std.mem.sliceAsBytes(&ids));
    var x: [ids.len * h]f32 = undefined;
    var want: [h]f32 = undefined;
    var prng = std.Random.DefaultPrng.init(0xE11B);
    const rand = prng.random();

    const dts = [_]DType{ .f32, .f16, .bf16 } ++ DType.block_quants[0..DType.block_quants.len].*;
    // Every table outlives the loop: the device weight cache keys on the host pointer.
    var ws: [dts.len][]u8 = undefined;
    for (dts, 0..) |dt, i| {
        ws[i] = try gpa.alloc(u8, dt.storageBytes(vocab * h));
        if (dt.isBlockQuant()) {
            rand.bytes(ws[i]);
            tp_core.quants.pinScales(dt, ws[i], 0x2A66, 0x251F); // 0.05, 0.02
        } else for (0..vocab * h) |j| {
            const v = rand.floatNorm(f32);
            switch (dt) {
                .f32 => std.mem.writeInt(u32, ws[i][j * 4 ..][0..4], @bitCast(v), .little),
                .f16 => std.mem.writeInt(u16, ws[i][j * 2 ..][0..2], @bitCast(@as(f16, @floatCast(v))), .little),
                .bf16 => std.mem.writeInt(u16, ws[i][j * 2 ..][0..2], @truncate(@as(u32, @bitCast(v)) >> 16), .little),
                else => unreachable,
            }
        }
    }
    defer for (ws) |w| gpa.free(w);

    var covered: usize = 0;
    for (dts, ws) |dt, w| {
        errdefer std.debug.print("embed gather {t}\n", .{dt});
        const row_bytes = dt.storageBytes(h);
        try ctx.opEmbedGather(dt, x_d, w, h, ids_d, ids.len, scale);
        try ctx.tensorDownload(x_d, std.mem.sliceAsBytes(&x));
        for (ids, 0..) |id, r| {
            try tp_core.safetensors.convertToF32(dt, w[id * row_bytes ..][0..row_bytes], &want);
            for (want, x[r * h ..][0..h], 0..) |e, a, i| {
                errdefer std.debug.print("row {d} id {d} element {d}: got {d}, want {d}\n", .{ r, id, i, a, e * scale });
                try std.testing.expectEqual(e * scale, a);
            }
        }
        covered += 1;
    }
    try std.testing.expectEqual(DType.block_quants.len + 3, covered);
}

test "gpu dual attention rows and the delta chunk match the host" {
    const gpa = std.testing.allocator;
    var ctx = try test_device.vulkanContext(gpa, std.testing.io);
    defer ctx.deinit();
    var prng = std.Random.DefaultPrng.init(4242);
    const rand = prng.random();

    // The recurrence, against the same arithmetic in the same order on the host: every
    // op is correctly rounded (the adds fused), so the two agree bit for bit.
    {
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
        var st_d = try ctx.tensorCreate(st.len * 4);
        defer ctx.tensorDestroy(&st_d);
        var conv_d = try ctx.tensorCreate(conv.len * 4);
        defer ctx.tensorDestroy(&conv_d);
        var gates_d = try ctx.tensorCreate(gates.len * 4);
        defer ctx.tensorDestroy(&gates_d);
        var o_d = try ctx.tensorCreate(n * heads * d * 4);
        defer ctx.tensorDestroy(&o_d);
        try ctx.tensorUpload(st_d, std.mem.sliceAsBytes(st));
        try ctx.tensorUpload(conv_d, std.mem.sliceAsBytes(conv));
        try ctx.tensorUpload(gates_d, std.mem.sliceAsBytes(&gates));
        try ctx.opGdnDeltaChunk(st_d, conv_d, gates_d, o_d, heads, d, kh, 1, n, channels, scale);
        const o_want = try gpa.alloc(f32, n * heads * d);
        defer gpa.free(o_want);
        for (0..heads) |h| for (0..d) |j| {
            var col: [d]f32 = undefined;
            for (&col, 0..) |*x, i| x.* = st[h * d * d + i * d + j];
            for (0..n) |t| {
                const tb = t * channels;
                const decay = gates[t * 2 * heads + h];
                const beta = gates[t * 2 * heads + heads + h];
                var m: f32 = 0;
                for (&col, 0..) |*x, i| {
                    x.* = x.* * decay;
                    m = @mulAdd(f32, x.*, conv[tb + kh * d + (h % kh) * d + i], m);
                }
                const dl = (conv[tb + 2 * kh * d + h * d + j] - m) * beta;
                var o: f32 = 0;
                for (&col, 0..) |*x, i| {
                    const qi = conv[tb + (h % kh) * d + i] * scale;
                    x.* = @mulAdd(f32, conv[tb + kh * d + (h % kh) * d + i], dl, x.*);
                    o = @mulAdd(f32, x.*, qi, o);
                }
                o_want[t * heads * d + h * d + j] = o;
            }
            for (col, 0..) |x, i| st[h * d * d + i * d + j] = x;
        };
        const o_got = try gpa.alloc(f32, o_want.len);
        defer gpa.free(o_got);
        const st_got = try gpa.alloc(f32, st.len);
        defer gpa.free(st_got);
        try ctx.tensorDownload(o_d, std.mem.sliceAsBytes(o_got));
        try ctx.tensorDownload(st_d, std.mem.sliceAsBytes(st_got));
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(o_want), std.mem.sliceAsBytes(o_got));
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(st), std.mem.sliceAsBytes(st_got));
    }

    // Attention: several queries, a GQA group, against the CPU, plain and under each
    // span: a window, a ring the keys are laid out in, a bidirectional block end.
    const spans = [_]Context.AttnSpan{ .{}, .{ .window = 4 }, .{ .window = 4, .ring = 6 }, .{ .bidir_end = 7 }, .{ .window = 4, .ring = 6, .bidir_end = 7 } };
    for ([_]usize{ 128, 256 }) |hd| for (spans) |sp| {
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
            const lo = if (sp.window != 0 and len > sp.window) len - sp.window else 0;
            const hi = if (sp.bidir_end != 0) sp.bidir_end else len;
            var sc: [kv_total]f32 = undefined;
            var mx: f32 = -std.math.inf(f32);
            for (lo..hi) |j| {
                var dot: f32 = 0;
                for (0..hd) |c| dot += q[(t * heads + h) * hd + c] * kf[(j * kvh + g) * hd + c];
                sc[j] = dot * scale;
                mx = @max(mx, sc[j]);
            }
            var den: f32 = 0;
            for (sc[lo..hi]) |*x| {
                x.* = @exp(x.* - mx);
                den += x.*;
            }
            for (0..hd) |c| {
                var acc: f32 = 0;
                for (lo..hi) |j| acc += sc[j] * vf[(j * kvh + g) * hd + c];
                ref[(t * heads + h) * hd + c] = acc / den;
            }
        };
        // A ring holds key j at row j % ring; the later key wins a shared row.
        const rows = if (sp.ring != 0) sp.ring else kv_total;
        const kr = try gpa.alloc(f32, rows * kvh * hd);
        defer gpa.free(kr);
        const vr = try gpa.alloc(f32, rows * kvh * hd);
        defer gpa.free(vr);
        for (0..kv_total) |j| {
            const r = if (sp.ring != 0) j % sp.ring else j;
            @memcpy(kr[r * kvh * hd ..][0 .. kvh * hd], kf[j * kvh * hd ..][0 .. kvh * hd]);
            @memcpy(vr[r * kvh * hd ..][0 .. kvh * hd], vf[j * kvh * hd ..][0 .. kvh * hd]);
        }
        var q_d = try ctx.tensorCreate(q.len * 4);
        defer ctx.tensorDestroy(&q_d);
        var k_d = try ctx.tensorCreate(kr.len * 4);
        defer ctx.tensorDestroy(&k_d);
        var v_d = try ctx.tensorCreate(vr.len * 4);
        defer ctx.tensorDestroy(&v_d);
        var out_d = try ctx.tensorCreate(q.len * 4);
        defer ctx.tensorDestroy(&out_d);
        var scratch_d = try ctx.tensorCreate(seq_q * heads * nsplit * (hd + 2) * 4);
        defer ctx.tensorDestroy(&scratch_d);
        try ctx.tensorUpload(q_d, std.mem.sliceAsBytes(q));
        try ctx.tensorUpload(k_d, std.mem.sliceAsBytes(kr));
        try ctx.tensorUpload(v_d, std.mem.sliceAsBytes(vr));
        try ctx.opAttnRows(q_d, k_d, v_d, out_d, scratch_d, kv_len0, seq_q, heads, kvh, hd, nsplit, scale, .f32, sp);
        const got = try gpa.alloc(f32, q.len);
        defer gpa.free(got);
        try ctx.tensorDownload(out_d, std.mem.sliceAsBytes(got));
        for (ref, got, 0..) |r, g, i| {
            errdefer std.debug.print("attention hd {d} span {any}: element {d} cpu {d} vulkan {d}\n", .{ hd, sp, i, r, g });
            try std.testing.expectApproxEqAbs(r, g, 2e-3);
        }
    };
}

test "gpu a buffer view binds, uploads and downloads at its offset" {
    const gpa = std.testing.allocator;
    var ctx = try test_device.vulkanContext(gpa, std.testing.io);
    defer ctx.deinit();
    const n = 1024;
    const at = 256; // elements, a multiple of every storage alignment in use
    const len = 128;
    var host: [n]f32 = undefined;
    for (&host, 0..) |*v, i| v.* = @floatFromInt(i);
    var whole = try ctx.tensorCreate(n * 4);
    defer ctx.tensorDestroy(&whole);
    try ctx.tensorUpload(whole, std.mem.sliceAsBytes(&host));
    var ones: [len]f32 = @splat(1);
    var one_d = try ctx.tensorCreate(len * 4);
    defer ctx.tensorDestroy(&one_d);
    try ctx.tensorUpload(one_d, std.mem.sliceAsBytes(&ones));

    // A kernel through the view touches exactly its range.
    const v = try ctx.view(whole, at * 4, len * 4);
    try ctx.opElt(.add, v, one_d, null, null, .{ .u0 = len }, len, 1, 1);
    var got: [n]f32 = undefined;
    try ctx.tensorDownload(whole, std.mem.sliceAsBytes(&got));
    for (got, 0..) |g, i| {
        const want: f32 = @as(f32, @floatFromInt(i)) + @as(f32, if (i >= at and i < at + len) 1 else 0);
        errdefer std.debug.print("element {d}: got {d}, want {d}\n", .{ i, g, want });
        try std.testing.expectEqual(want, g);
    }
    // Copies honour it too.
    var part: [len]f32 = undefined;
    try ctx.tensorDownload(v, std.mem.sliceAsBytes(&part));
    try std.testing.expectEqual(@as(f32, at + 1), part[0]);
    try ctx.tensorUpload(v, std.mem.sliceAsBytes(&ones));
    try ctx.tensorDownload(whole, std.mem.sliceAsBytes(&got));
    try std.testing.expectEqual(@as(f32, at - 1), got[at - 1]);
    try std.testing.expectEqual(@as(f32, 1), got[at]);
    try std.testing.expectEqual(@as(f32, at + len), got[at + len]);
    // Misaligned for this device: half its own alignment, where it demands more than 4.
    if (ctx.storage_align > 4) try std.testing.expectError(error.UnalignedView, ctx.view(whole, ctx.storage_align / 2, 4));
}

test "gpu fused and 3-pass int8 prep hand the GEMM the same int8 activations" {
    const gpa = std.testing.allocator;
    var ctx = try test_device.vulkanContext(gpa, std.testing.io);
    defer ctx.deinit();
    const m = 37;
    const cols = 3072;
    if (!ctx.hasFusedI8Prep(cols)) return error.SkipZigTest;
    var prng = std.Random.DefaultPrng.init(5);
    const xs = try gpa.alloc(f32, m * cols);
    defer gpa.free(xs);
    for (xs) |*v| v.* = prng.random().floatNorm(f32) * 3;
    var x_d = try ctx.tensorCreate(xs.len * 4);
    defer ctx.tensorDestroy(&x_d);
    try ctx.tensorUpload(x_d, std.mem.sliceAsBytes(xs));
    var q: [2][]i8 = undefined;
    var sc: [2][]f32 = undefined;
    defer for (q, sc) |a, b| {
        gpa.free(a);
        gpa.free(b);
    };
    defer force_i8_prep_3pass = false;
    for (0..2) |path| {
        force_i8_prep_3pass = path == 1;
        try ctx.opI8PrepR(x_d, m, cols, true);
        q[path] = try gpa.alloc(i8, m * cols);
        sc[path] = try gpa.alloc(f32, m);
        try ctx.tensorDownload(ctx.i8_x, std.mem.sliceAsBytes(q[path]));
        try ctx.tensorDownload(ctx.i8_scale, std.mem.sliceAsBytes(sc[path]));
    }
    var differ: usize = 0;
    var worst: i32 = 0;
    for (q[0], q[1]) |a, b| if (a != b) {
        differ += 1;
        worst = @max(worst, @as(i32, @intCast(@abs(@as(i32, a) - b))));
    };
    // The two compute the rotation in different orders, so a row's maximum, and its
    // scale, can land an ulp apart; the int8 values may not differ at all.
    var worst_ulp: u32 = 0;
    for (sc[0], sc[1]) |a, b| worst_ulp = @max(worst_ulp, @abs(@as(i32, @bitCast(a)) - @as(i32, @bitCast(b))));
    errdefer std.debug.print("int8 prep: {d}/{d} values differ (worst by {d}); scales up to {d} ulp apart\n", .{ differ, m * cols, worst, worst_ulp });
    try std.testing.expectEqual(@as(usize, 0), differ);
    try std.testing.expect(worst_ulp <= 1);
}

// The block-quant prefill GEMM (opMatmulCoopQuant): each weight dequantized to
// 16-bit k-major on the device, then the coop GEMM over a batch, against a CPU
// dequant-matmul reference at f16-GEMM tolerance.
test "gpu block-quant prefill GEMM matches cpu reference" {
    const gpa = std.testing.allocator;
    var ctx = try test_device.vulkanContext(gpa, std.testing.io);
    defer ctx.deinit();
    if (!ctx.hasQuantPrefillGemm()) return error.SkipZigTest; // no f16 coopmat on this device
    const dtypes = @import("tp_core").dtype;
    const quants = @import("tp_core").quants;

    const m = 8; // prefill batch
    const rows = 128; // output dim (n_pad multiple)
    const cols = 512; // two 256-elem super-blocks
    var prng = std.Random.DefaultPrng.init(91);
    const rand = prng.random();

    const x = try gpa.alloc(f32, m * cols);
    defer gpa.free(x);
    for (x) |*v| v.* = rand.floatNorm(f32) * 2.0 - 1.0;
    var x_d = try ctx.tensorCreate(m * cols * 4);
    var y_d = try ctx.tensorCreate(m * rows * 4);
    defer {
        ctx.tensorDestroy(&x_d);
        ctx.tensorDestroy(&y_d);
    }
    try ctx.tensorUpload(x_d, std.mem.sliceAsBytes(x));

    const bias = try gpa.alloc(f32, rows);
    defer gpa.free(bias);
    @memset(bias, 0);
    const y = try gpa.alloc(f32, m * rows);
    defer gpa.free(y);
    const row_f32 = try gpa.alloc(f32, cols);
    defer gpa.free(row_f32);

    const dts = [_]dtypes.DType{ .q8_0, .q4_k, .q5_k, .q6_k, .iq4_nl, .q4_1, .q5_0, .q5_1 };
    const d16: u16 = 0x2A66; // ~0.05
    const min16: u16 = 0x251F; // ~0.02

    var ws: [dts.len][]u8 = undefined;
    inline for (dts, 0..) |dt, i| {
        ws[i] = try gpa.alloc(u8, dt.storageBytes(rows * cols));
        rand.bytes(ws[i]);
        quants.pinScales(dt, ws[i], d16, min16);
    }
    defer for (ws) |w| gpa.free(w);

    inline for (dts, 0..) |dt, i| {
        try ctx.opMatmulCoopQuant(dt, y_d, 0, x_d, m, ws[i], rows, cols, 1.0, bias, false);
        try ctx.tensorDownload(y_d, std.mem.sliceAsBytes(y));

        const row_bytes = dt.storageBytes(cols);
        for (0..rows) |r| {
            quants.dequantSlice(dt, ws[i][r * row_bytes ..][0..row_bytes], 0, cols, row_f32);
            for (0..m) |mi| {
                // Reference rounds BOTH operands to f16 (as the GPU does: the
                // pack kernel casts the dequanted weight to f16, `pad_h16`
                // casts x), so only the f32 accumulation ORDER differs, the
                // dequant math is then checked tightly. (Comparing against a
                // full-precision dot would fold in f16 input rounding, which on
                // these ±6 synthetic weights with heavy cancellation is several
                // %, a precision artifact, not a GEMM error.)
                var acc: f64 = 0;
                for (row_f32, x[mi * cols ..][0..cols]) |wv, xv| {
                    const w16: f32 = @floatCast(@as(f16, @floatCast(wv)));
                    const x16: f32 = @floatCast(@as(f16, @floatCast(xv)));
                    acc += @as(f64, w16) * x16;
                }
                const want: f32 = @floatCast(acc);
                const got = y[mi * rows + r];
                // abs floor + a magnitude term (the GPU accumulates in f32 vs
                // the reference's f64, and the synthetic scales push some rows
                // to ~1e4, where f32 accumulation drifts proportionally).
                const tol = 2e-2 + 2e-3 * @abs(want);
                std.testing.expect(@abs(got - want) <= tol) catch |e| {
                    std.debug.print("dtype {s} row {d} m {d}: gpu {d} cpu {d}\n", .{ @tagName(dt), r, mi, got, want });
                    return e;
                };
            }
        }
    }
}

test "gpu add + rmsnorm matches the cpu, with and without the add" {
    const gpa = std.testing.allocator;
    var ctx = try test_device.vulkanContext(gpa, std.testing.io);
    defer ctx.deinit();
    var prng = std.Random.DefaultPrng.init(11);
    const rand = prng.random();
    const eps: f32 = 1e-6;
    for ([_]usize{ 100, 2560, 4100 }) |dim| for ([_]usize{ 1, 3 }) |rows| for ([_]bool{ false, true }) |add| {
        const x = try gpa.alloc(f32, rows * dim);
        defer gpa.free(x);
        const t = try gpa.alloc(f32, rows * dim);
        defer gpa.free(t);
        const w = try gpa.alloc(f32, dim);
        defer gpa.free(w);
        for (x) |*v| v.* = rand.floatNorm(f32) * 3;
        for (t) |*v| v.* = rand.floatNorm(f32);
        for (w) |*v| v.* = 1 + rand.floatNorm(f32) * 0.1;
        const want_x = try gpa.alloc(f32, x.len);
        defer gpa.free(want_x);
        const want = try gpa.alloc(f32, x.len);
        defer gpa.free(want);
        for (want_x, x, t) |*o, a, b| o.* = if (add) a + b else a;
        for (0..rows) |r| {
            var ss: f64 = 0;
            for (want_x[r * dim ..][0..dim]) |v| ss += @as(f64, v) * v;
            const inv: f32 = @floatCast(1.0 / @sqrt(ss / @as(f64, @floatFromInt(dim)) + eps));
            for (0..dim) |i| want[r * dim + i] = want_x[r * dim + i] * inv * w[i];
        }
        var x_d = try ctx.tensorCreate(x.len * 4);
        defer ctx.tensorDestroy(&x_d);
        var t_d = try ctx.tensorCreate(t.len * 4);
        defer ctx.tensorDestroy(&t_d);
        var w_d = try ctx.tensorCreate(w.len * 4);
        defer ctx.tensorDestroy(&w_d);
        var o_d = try ctx.tensorCreate(x.len * 4);
        defer ctx.tensorDestroy(&o_d);
        try ctx.tensorUpload(x_d, std.mem.sliceAsBytes(x));
        try ctx.tensorUpload(t_d, std.mem.sliceAsBytes(t));
        try ctx.tensorUpload(w_d, std.mem.sliceAsBytes(w));
        try ctx.opAddRmsNorm(x_d, if (add) t_d else null, w_d, o_d, rows, dim, eps);
        const got_x = try gpa.alloc(f32, x.len);
        defer gpa.free(got_x);
        const got = try gpa.alloc(f32, x.len);
        defer gpa.free(got);
        try ctx.tensorDownload(x_d, std.mem.sliceAsBytes(got_x));
        try ctx.tensorDownload(o_d, std.mem.sliceAsBytes(got));
        errdefer std.debug.print("add_rms dim {d} rows {d} add {}\n", .{ dim, rows, add });
        try std.testing.expectEqualSlices(f32, want_x, got_x);
        for (want, got) |e, g| try std.testing.expectApproxEqRel(e, g, 1e-5);
    };
}

test "gpu subgroup rmsnorm matches cpu reference" {
    const gpa = std.testing.allocator;
    var ctx = try test_device.vulkanContext(gpa, std.testing.io);
    defer ctx.deinit();
    var prng = std.Random.DefaultPrng.init(0x5391);
    const rand = prng.random();
    const eps: f32 = 1e-6;
    // A couple of hidden sizes: 6144 (real qwen hidden, multiple of 32) and an
    // odd 6157 (exercises the strided tail where lanes stop at different i).
    // rows = 1 covers the decode path (the whole reason for the subgroup reduce).
    const cases = [_]struct { rows: usize, dim: usize }{
        .{ .rows = 1, .dim = 6144 },
        .{ .rows = 4, .dim = 6144 },
        .{ .rows = 3, .dim = 6157 },
    };
    for (cases) |cs| {
        const rows = cs.rows;
        const dim = cs.dim;
        const x = try gpa.alloc(f32, rows * dim);
        defer gpa.free(x);
        const w = try gpa.alloc(f32, dim);
        defer gpa.free(w);
        for (x) |*v| v.* = rand.floatNorm(f32) * 1.5;
        for (w) |*v| v.* = rand.floatNorm(f32) * 0.5 + 1.0;

        var x_d = try ctx.tensorCreate(rows * dim * 4);
        defer ctx.tensorDestroy(&x_d);
        var w_d = try ctx.tensorCreate(dim * 4);
        defer ctx.tensorDestroy(&w_d);
        var y_d = try ctx.tensorCreate(rows * dim * 4);
        defer ctx.tensorDestroy(&y_d);
        try ctx.tensorUpload(x_d, std.mem.sliceAsBytes(x));
        try ctx.tensorUpload(w_d, std.mem.sliceAsBytes(w));
        try ctx.opRmsNorm(x_d, y_d, w_d, rows, dim, eps);
        const y = try gpa.alloc(f32, rows * dim);
        defer gpa.free(y);
        try ctx.tensorDownload(y_d, std.mem.sliceAsBytes(y));

        for (0..rows) |r| {
            var sum: f64 = 0;
            for (x[r * dim ..][0..dim]) |v| sum += @as(f64, v) * v;
            const inv: f32 = @floatCast(1.0 / @sqrt(sum / @as(f64, @floatFromInt(dim)) + eps));
            for (0..dim) |i| {
                const want = x[r * dim + i] * inv * w[i];
                const got = y[r * dim + i];
                // Subgroup FAdd reduces in a different order than the serial
                // reference, so the shared inv differs by a small relative amount.
                const tol = 1e-4 + 1e-4 * @abs(want);
                std.testing.expect(@abs(got - want) <= tol) catch |e| {
                    std.debug.print("rows {d} dim {d} row {d} i {d}: gpu {d} cpu {d}\n", .{ rows, dim, r, i, got, want });
                    return e;
                };
            }
        }
    }
}

test "gpu fused rmsnorm+modulate matches an f64 reference, f32 and f16 output" {
    const gpa = std.testing.allocator;
    var ctx = try test_device.vulkanContext(gpa, std.testing.io);
    defer ctx.deinit();
    var prng = std.Random.DefaultPrng.init(0x2f11);
    const rand = prng.random();
    const eps: f32 = 1e-5;
    const scale: f32 = 0.75;
    // krea2's own width, a strided tail, and a padded batch: the f16 form is
    // launched over the GEMM's padded row count and must ZERO the rows past the
    // real ones rather than normalize their uninitialized input.
    const cases = [_]struct { rows: usize, real: usize, dim: usize }{
        .{ .rows = 5, .real = 5, .dim = 6144 },
        .{ .rows = 3, .real = 3, .dim = 6176 },
        .{ .rows = 8, .real = 5, .dim = 6144 },
    };
    for (cases) |cs| {
        const rows = cs.rows;
        const dim = cs.dim;
        const x = try gpa.alloc(f32, rows * dim);
        defer gpa.free(x);
        // `mod` holds [premul][shift] back to back, at the offsets pushed below.
        const mod = try gpa.alloc(f32, 2 * dim);
        defer gpa.free(mod);
        for (x) |*v| v.* = rand.floatNorm(f32) * 1.5;
        for (mod[0..dim]) |*v| v.* = 1.0 + rand.floatNorm(f32) * 0.3;
        for (mod[dim..]) |*v| v.* = rand.floatNorm(f32) * 0.2;

        var x_d = try ctx.tensorCreate(rows * dim * 4);
        defer ctx.tensorDestroy(&x_d);
        var m_d = try ctx.tensorCreate(mod.len * 4);
        defer ctx.tensorDestroy(&m_d);
        var y_d = try ctx.tensorCreate(rows * dim * 4);
        defer ctx.tensorDestroy(&y_d);
        var h_d = try ctx.tensorCreate(rows * dim * 2);
        defer ctx.tensorDestroy(&h_d);
        try ctx.tensorUpload(x_d, std.mem.sliceAsBytes(x));
        try ctx.tensorUpload(m_d, std.mem.sliceAsBytes(mod));
        try ctx.opRmsModSg(x_d, y_d, m_d, cs.real, dim, 0, dim, eps);
        try ctx.opRmsModSgH16(x_d, h_d, m_d, rows, cs.real, dim, 0, dim, eps, scale);
        const y = try gpa.alloc(f32, rows * dim);
        defer gpa.free(y);
        const h = try gpa.alloc(u16, rows * dim);
        defer gpa.free(h);
        try ctx.tensorDownload(y_d, std.mem.sliceAsBytes(y));
        try ctx.tensorDownload(h_d, std.mem.sliceAsBytes(h));

        var f32_err: f64 = 0;
        var f16_err: f64 = 0;
        var ref_sq: f64 = 0;
        for (0..rows) |r| {
            const xr = x[r * dim ..][0..dim];
            if (r >= cs.real) {
                // The padded rows exist only so the GEMM reads whole tiles.
                for (0..dim) |i| try std.testing.expectEqual(@as(u16, 0), h[r * dim + i]);
                continue;
            }
            var sum: f64 = 0;
            for (xr) |v| sum += @as(f64, v) * v;
            const inv = 1.0 / @sqrt(sum / @as(f64, @floatFromInt(dim)) + eps);
            for (0..dim) |i| {
                const want = @as(f64, xr[i]) * inv * mod[i] + mod[dim + i];
                ref_sq += want * want;
                const d32 = @as(f64, y[r * dim + i]) - want;
                f32_err += d32 * d32;
                const d16 = @as(f64, @as(f16, @bitCast(h[r * dim + i]))) - want * scale;
                f16_err += d16 * d16 / (scale * scale);
            }
        }
        const rel32 = @sqrt(f32_err / ref_sq);
        const rel16 = @sqrt(f16_err / ref_sq);
        errdefer std.debug.print(
            "rows {d}/{d} dim {d}: f32 rel L2 {e:.3}, f16 rel L2 {e:.3}\n",
            .{ cs.real, rows, dim, rel32, rel16 },
        );
        try std.testing.expect(rel32 < 1e-5);
        // f16 carries 11 mantissa bits, so its floor is ~1e-3 whatever the norm does.
        try std.testing.expect(rel16 < 3e-3);
    }
}

test "gpu fused LayerNorm+modulate matches ops.norm.layerNormUnit" {
    const gpa = std.testing.allocator;
    var ctx = try test_device.vulkanContext(gpa, std.testing.io);
    defer ctx.deinit();
    if (!ctx.hasLnModSg()) return error.SkipZigTest;

    var prng = std.Random.DefaultPrng.init(0x11e5);
    const rand = prng.random();
    const eps: f32 = 1e-6;
    // Anima's own width, a strided tail, and, the case that matters, a row whose
    // MEAN dwarfs its spread. That is where the shifted `E[x^2] - E[x]^2` variance
    // catastrophically cancels in f32, and the reason this kernel is two-pass; a
    // mean-0 test alone cannot tell the two forms apart.
    const cases = [_]struct { rows: usize, dim: usize, bias: f32 }{
        .{ .rows = 8, .dim = 2048, .bias = 0 },
        .{ .rows = 3, .dim = 2053, .bias = 0 },
        .{ .rows = 5, .dim = 2048, .bias = 400 },
    };
    for (cases) |cs| {
        const rows = cs.rows;
        const dim = cs.dim;
        const x = try gpa.alloc(f32, rows * dim);
        defer gpa.free(x);
        // `mod` holds [premul][shift] back to back, at the two offsets pushed below.
        const mod = try gpa.alloc(f32, 2 * dim);
        defer gpa.free(mod);
        for (x) |*v| v.* = rand.floatNorm(f32) * 1.5 + cs.bias;
        for (mod[0..dim]) |*v| v.* = 1.0 + rand.floatNorm(f32) * 0.3; // 1 + scale
        for (mod[dim..]) |*v| v.* = rand.floatNorm(f32) * 0.2; // shift

        var x_d = try ctx.tensorCreate(rows * dim * 4);
        defer ctx.tensorDestroy(&x_d);
        var m_d = try ctx.tensorCreate(mod.len * 4);
        defer ctx.tensorDestroy(&m_d);
        var y_d = try ctx.tensorCreate(rows * dim * 4);
        defer ctx.tensorDestroy(&y_d);
        try ctx.tensorUpload(x_d, std.mem.sliceAsBytes(x));
        try ctx.tensorUpload(m_d, std.mem.sliceAsBytes(mod));
        try ctx.opLnModSg(x_d, y_d, m_d, rows, dim, 0, dim, eps);
        const y = try gpa.alloc(f32, rows * dim);
        defer gpa.free(y);
        try ctx.tensorDownload(y_d, std.mem.sliceAsBytes(y));

        // The f32 CPU path, for comparison only.
        const cpu = try gpa.alloc(f32, rows * dim);
        defer gpa.free(cpu);
        ops.norm.layerNormUnit(cpu, x, dim, eps);

        // The reference is f64, and at `bias = 400` that is the whole point.
        // `layerNormUnit` sums 2048 values near 400 serially in f32, so its own mean
        // carries ~5e-4 of error, larger than the GPU's, whose per-lane partials then
        // tree-reduce. Comparing to it would fail the accurate implementation. So both
        // are scored against f64 and the device is required to be no worse than the
        // f32 host path: that is the claim that actually distinguishes this two-pass
        // kernel from the shifted `E[x^2]-E[x]^2` form, which cancels catastrophically
        // in exactly this regime and would lose by orders of magnitude.
        var gpu_err: f64 = 0;
        var cpu_err: f64 = 0;
        var ref_sq: f64 = 0;
        for (0..rows) |r| {
            const xr = x[r * dim ..][0..dim];
            var sum: f64 = 0;
            for (xr) |v| sum += v;
            const mean = sum / @as(f64, @floatFromInt(dim));
            var vs: f64 = 0;
            for (xr) |v| vs += (@as(f64, v) - mean) * (@as(f64, v) - mean);
            const inv = 1.0 / @sqrt(vs / @as(f64, @floatFromInt(dim)) + eps);
            for (0..dim) |i| {
                const want = (@as(f64, xr[i]) - mean) * inv * mod[i] + mod[dim + i];
                ref_sq += want * want;
                const dg = @as(f64, y[r * dim + i]) - want;
                gpu_err += dg * dg;
                const dc = @as(f64, cpu[r * dim + i]) * mod[i] + mod[dim + i] - want;
                cpu_err += dc * dc;
            }
        }
        const g_rel = @sqrt(gpu_err / ref_sq);
        const c_rel = @sqrt(cpu_err / ref_sq);
        errdefer std.debug.print(
            "rows {d} dim {d} bias {d}: gpu rel L2 {e:.3} vs f64, f32 host {e:.3}\n",
            .{ rows, dim, cs.bias, g_rel, c_rel },
        );
        try std.testing.expect(g_rel < 1e-3);
        try std.testing.expect(g_rel <= @max(c_rel, 1e-6) * 1.5);
    }
}

test "gpu matmul matches cpu reference" {
    const gpa = std.testing.allocator;
    var ctx = try test_device.vulkanContext(gpa, std.testing.io);
    defer ctx.deinit();
    errdefer std.debug.print("gpu device: {s}\n", .{ctx.deviceName()});

    const m = 33;
    const rows = 70;
    const cols = 129;
    var prng = std.Random.DefaultPrng.init(9);
    const rand = prng.random();

    // f32 weights.
    {
        const wdata = try gpa.alloc(f32, rows * cols);
        defer gpa.free(wdata);
        for (wdata) |*v| v.* = rand.floatNorm(f32);
        const x = try gpa.alloc(f32, m * cols);
        defer gpa.free(x);
        for (x) |*v| v.* = rand.floatNorm(f32);
        const bias = try gpa.alloc(f32, rows);
        defer gpa.free(bias);
        for (bias) |*v| v.* = rand.floatNorm(f32);

        const y = try gpa.alloc(f32, m * rows);
        defer gpa.free(y);
        try ctx.matmul(y, x, m, std.mem.sliceAsBytes(wdata), false, rows, cols, 1.0, bias);

        for (0..m) |t| {
            for (0..rows) |r| {
                var want: f64 = bias[r];
                for (0..cols) |k| want += @as(f64, x[t * cols + k]) * wdata[r * cols + k];
                try std.testing.expectApproxEqAbs(@as(f32, @floatCast(want)), y[t * rows + r], 2e-3);
            }
        }
    }

    // fp8 weights with scale, cooperative-matrix path (fused e4m3 decode).
    if (ctx.pipe_coop != .null_handle) {
        const dtypes = @import("tp_core").dtype;
        const cm = 100;
        const m_pad = 128;
        const crows = 256;
        const ccols = 192;
        const scale: f32 = 0.5;
        const wbytes = try gpa.alloc(u8, crows * ccols);
        defer gpa.free(wbytes);
        for (wbytes) |*bb| {
            bb.* = rand.int(u8);
            if (bb.* & 0x7F == 0x7F) bb.* &= 0xF0; // avoid e4m3fn NaN patterns
        }
        const x = try gpa.alloc(f32, cm * ccols);
        defer gpa.free(x);
        for (x) |*v| v.* = rand.floatNorm(f32);

        var x_d = try ctx.tensorCreate(m_pad * ccols * 4);
        defer ctx.tensorDestroy(&x_d);
        var y_d = try ctx.tensorCreate(m_pad * crows * 4);
        defer ctx.tensorDestroy(&y_d);
        try ctx.tensorUpload(x_d, std.mem.sliceAsBytes(x));
        try ctx.opMatmulCoop(y_d, x_d, cm, m_pad, wbytes, crows, ccols, scale);
        const y = try gpa.alloc(f32, cm * crows);
        defer gpa.free(y);
        try ctx.tensorDownload(y_d, std.mem.sliceAsBytes(y));

        // Reference with f16-rounded operands (the kernel's exact regime),
        // f64 accumulation. With f16 ACCUMULATORS (coop_acc_h16) each MMA
        // step rounds the running sum at ~2^-11 relative of its magnitude,
        // which is bounded by the row's absolute-product sum, this test's
        // random e4m3 bytes drive that into the thousands (measured
        // max_abs ~4 on sums bounded ~6700, i.e. a few f16 ulps), so the
        // gate scales with that bound. The exact rounding depends on the
        // hardware's MMA accumulation order: NVIDIA lands within ~4 ulps
        // (2^-9), AMD RADV (wave32-pinned coopmat) a touch wider (~want_abs/
        // 483), so the gate is want_abs/256 (~8 ulps) to cover both. This is
        // still tight enough to catch the wrong-subgroup-size all-zero failure
        // (100% off) and any gross regression. The model-level gate stays the
        // DiT parity fixture (0.169 with f16 accs).
        for (0..cm) |t| {
            for (0..crows) |r| {
                var want: f64 = 0;
                var want_abs: f64 = 0;
                for (0..ccols) |k| {
                    const xa: f16 = @floatCast(x[t * ccols + k] * scale);
                    const wa: f16 = @floatCast(dtypes.f8e4m3ToF32(wbytes[r * ccols + k]));
                    const prod = @as(f64, @floatCast(xa)) * @as(f64, @floatCast(wa));
                    want += prod;
                    want_abs += @abs(prod);
                }
                const wantf: f32 = @floatCast(want);
                const tol: f32 = if (coopmat.coop_acc_h16)
                    @max(5e-3, @as(f32, @floatCast(want_abs)) / 256.0)
                else
                    5e-3;
                try std.testing.expectApproxEqAbs(wantf, y[t * crows + r], tol);
            }
        }
    }

    // The head-384 scores kernel, whose k-depth is a loop where 128's is unrolled.
    if (ctx.pipe_scores_vae != .null_handle) {
        const seq = 200;
        const seq_pad = 256;
        const n_heads = 2;
        const hd = 384;
        const scale: f32 = 0.25;
        const q = try gpa.alloc(f32, seq * n_heads * hd);
        defer gpa.free(q);
        for (q) |*v| v.* = rand.floatNorm(f32);
        const k = try gpa.alloc(f32, seq * n_heads * hd);
        defer gpa.free(k);
        for (k) |*v| v.* = rand.floatNorm(f32);
        var q_d = try ctx.tensorCreate(seq_pad * n_heads * hd * 4);
        defer ctx.tensorDestroy(&q_d);
        var q16_d = try ctx.tensorCreate(seq_pad * n_heads * hd * 2);
        defer ctx.tensorDestroy(&q16_d);
        var k_d = try ctx.tensorCreate(seq * n_heads * hd * 4);
        defer ctx.tensorDestroy(&k_d);
        var k16_d = try ctx.tensorCreate(n_heads * hd * seq_pad * 2);
        defer ctx.tensorDestroy(&k16_d);
        var s_d = try ctx.tensorCreate(n_heads * seq_pad * seq_pad * 2);
        defer ctx.tensorDestroy(&s_d);
        try ctx.tensorUpload(q_d, std.mem.sliceAsBytes(q));
        try ctx.tensorUpload(k_d, std.mem.sliceAsBytes(k));
        try ctx.opElt(.f32_to_h16, q_d, null, null, q16_d, .{ .u0 = seq_pad * n_heads * hd / 2, .u1 = seq * n_heads * hd, .f0 = scale }, seq_pad * n_heads * hd / 2, 1, 1);
        try ctx.opElt(.gather_kmajor_h16, k_d, null, null, k16_d, .{ .u0 = n_heads * hd * seq_pad / 2, .u1 = hd, .u2 = seq_pad, .u3 = seq, .u4 = n_heads }, n_heads * hd * seq_pad / 2, 1, 1);
        try ctx.opAttnScoresVae(s_d, q16_d, k16_d, .{
            .u0 = n_heads * hd,
            .u1 = seq_pad,
            .u2 = 0,
            .u3 = 1,
            .u4 = hd * seq_pad,
            .u5 = seq_pad * seq_pad,
        }, seq_pad / 128, seq_pad / 128, n_heads);
        const s16 = try gpa.alloc(f16, n_heads * seq_pad * seq_pad);
        defer gpa.free(s16);
        try ctx.tensorDownload(s_d, std.mem.sliceAsBytes(s16));
        for (0..n_heads) |h| for (0..seq) |qi| for (0..seq) |ji| {
            var want: f64 = 0;
            for (0..hd) |kk| {
                const qa: f16 = @floatCast(q[(qi * n_heads + h) * hd + kk] * scale);
                const ka: f16 = @floatCast(k[(ji * n_heads + h) * hd + kk]);
                want += @as(f64, @floatCast(qa)) * @as(f64, @floatCast(ka));
            }
            const got: f32 = @floatCast(s16[(h * seq_pad + qi) * seq_pad + ji]);
            try std.testing.expectApproxEqAbs(@as(f32, @floatCast(want)), got, 3e-2);
        };
    }

    // Tensor-core attention scores vs an f16-rounded CPU reference.
    if (ctx.pipe_scores != .null_handle) {
        const seq = 200;
        const seq_pad = 256;
        const n_heads = 4;
        const n_kv = 2;
        const hd = 128;
        const scale: f32 = 0.25;
        const q = try gpa.alloc(f32, seq * n_heads * hd);
        defer gpa.free(q);
        for (q) |*v| v.* = rand.floatNorm(f32);
        const k = try gpa.alloc(f32, seq * n_kv * hd);
        defer gpa.free(k);
        for (k) |*v| v.* = rand.floatNorm(f32);

        var q_d = try ctx.tensorCreate(seq_pad * n_heads * hd * 4);
        defer ctx.tensorDestroy(&q_d);
        var q16_d = try ctx.tensorCreate(seq_pad * n_heads * hd * 2);
        defer ctx.tensorDestroy(&q16_d);
        var k_d = try ctx.tensorCreate(seq * n_kv * hd * 4);
        defer ctx.tensorDestroy(&k_d);
        var k16_d = try ctx.tensorCreate(n_kv * hd * seq_pad * 2);
        defer ctx.tensorDestroy(&k16_d);
        var s_d = try ctx.tensorCreate(n_heads * seq_pad * seq_pad * 2);
        defer ctx.tensorDestroy(&s_d);
        try ctx.tensorUpload(q_d, std.mem.sliceAsBytes(q));
        try ctx.tensorUpload(k_d, std.mem.sliceAsBytes(k));

        try ctx.opElt(.f32_to_h16, q_d, null, null, q16_d, .{
            .u0 = seq_pad * n_heads * hd / 2,
            .u1 = seq * n_heads * hd,
            .f0 = scale,
        }, seq_pad * n_heads * hd / 2, 1, 1);
        try ctx.opElt(.gather_kmajor_h16, k_d, null, null, k16_d, .{
            .u0 = n_kv * hd * seq_pad / 2,
            .u1 = hd,
            .u2 = seq_pad,
            .u3 = seq,
            .u4 = n_kv,
        }, n_kv * hd * seq_pad / 2, 1, 1);
        try ctx.opAttnScores(s_d, q16_d, k16_d, .{
            .u0 = n_heads * hd,
            .u1 = seq_pad,
            .u2 = 0,
            .u3 = n_heads / n_kv,
            .u4 = hd * seq_pad,
            .u5 = seq_pad * seq_pad,
        }, seq_pad / 128, seq_pad / 128, n_heads);

        const s16 = try gpa.alloc(f16, n_heads * seq_pad * seq_pad);
        defer gpa.free(s16);
        try ctx.tensorDownload(s_d, std.mem.sliceAsBytes(s16));
        const s = try gpa.alloc(f32, n_heads * seq_pad * seq_pad);
        defer gpa.free(s);
        for (s, s16) |*dst, src| dst.* = @floatCast(src);
        for (0..n_heads) |h| {
            const kvh = h / (n_heads / n_kv);
            for (0..seq) |qi| {
                for (0..seq) |ji| {
                    var want: f64 = 0;
                    for (0..hd) |kk| {
                        const qa: f16 = @floatCast(q[(qi * n_heads + h) * hd + kk] * scale);
                        const ka: f16 = @floatCast(k[(ji * n_kv + kvh) * hd + kk]);
                        want += @as(f64, @floatCast(qa)) * @as(f64, @floatCast(ka));
                    }
                    // S is stored f16 (|S| up to ~10 here -> ~5e-3 ulp).
                    const got = s[(h * seq_pad + qi) * seq_pad + ji];
                    try std.testing.expectApproxEqAbs(@as(f32, @floatCast(want)), got, 3e-2);
                }
            }
        }

        // Tensor-core P@V with the two-pass softmax, on the same scores.
        if (ctx.pipe_attn_out != .null_handle) {
            const vv = try gpa.alloc(f32, seq * n_kv * hd);
            defer gpa.free(vv);
            for (vv) |*x| x.* = rand.floatNorm(f32);
            var v_d = try ctx.tensorCreate(seq * n_kv * hd * 4);
            defer ctx.tensorDestroy(&v_d);
            var v16_d = try ctx.tensorCreate(seq_pad * n_kv * hd * 2);
            defer ctx.tensorDestroy(&v16_d);
            var part_d = try ctx.tensorCreate(n_heads * seq * 32 * 2 * 4);
            defer ctx.tensorDestroy(&part_d);
            var md_d = try ctx.tensorCreate(n_heads * seq_pad * 2 * 4);
            defer ctx.tensorDestroy(&md_d);
            var o_d = try ctx.tensorCreate(seq_pad * n_heads * hd * 4);
            defer ctx.tensorDestroy(&o_d);
            try ctx.tensorUpload(v_d, std.mem.sliceAsBytes(vv));
            try ctx.opElt(.f32_to_h16, v_d, null, null, v16_d, .{
                .u0 = seq_pad * n_kv * hd / 2,
                .u1 = seq * n_kv * hd,
                .f0 = 1.0,
            }, seq_pad * n_kv * hd / 2, 1, 1);
            try ctx.opElt(.softmax_partial, s_d, null, null, part_d, .{
                .u0 = n_heads * seq * 32,
                .u1 = 32,
                .u2 = seq,
                .u3 = seq_pad,
                .u5 = seq_pad * seq_pad,
            }, n_heads * seq * 32, 1, 1);
            try ctx.opElt(.softmax_combine, part_d, null, null, md_d, .{
                .u0 = n_heads * seq,
                .u1 = 32,
                .u2 = seq,
                .u3 = seq_pad,
            }, n_heads * seq, 1, 1);
            try ctx.opAttnOut(s_d, v16_d, o_d, md_d, .{
                .u0 = seq_pad,
                .u1 = seq_pad * seq_pad,
                .u2 = 0,
                .u3 = n_heads / n_kv,
                .u4 = n_kv * hd,
                .u5 = n_heads * hd,
                .f0 = @bitCast(@as(u32, seq)),
                .f1 = @bitCast(@as(u32, seq_pad)), // MD rows per head plane
            }, seq_pad / 128, n_heads);
            const o = try gpa.alloc(f32, seq * n_heads * hd);
            defer gpa.free(o);
            try ctx.tensorDownload(o_d, std.mem.sliceAsBytes(o));

            // Reference from the downloaded scores: exact softmax, f16 P/V.
            const p_row = try gpa.alloc(f64, seq);
            defer gpa.free(p_row);
            for (0..n_heads) |h| {
                const kvh = h / (n_heads / n_kv);
                for (0..seq) |qi| {
                    var rmax: f64 = -std.math.inf(f64);
                    for (0..seq) |ji| rmax = @max(rmax, s[(h * seq_pad + qi) * seq_pad + ji]);
                    var dsum: f64 = 0;
                    for (0..seq) |ji| {
                        p_row[ji] = @exp(s[(h * seq_pad + qi) * seq_pad + ji] - rmax);
                        dsum += p_row[ji];
                    }
                    for (0..hd) |cc| {
                        var want: f64 = 0;
                        for (0..seq) |ji| {
                            const pa: f16 = @floatCast(p_row[ji] / dsum);
                            const va: f16 = @floatCast(vv[(ji * n_kv + kvh) * hd + cc]);
                            want += @as(f64, @floatCast(pa)) * @as(f64, @floatCast(va));
                        }
                        const got = o[(qi * n_heads + h) * hd + cc];
                        try std.testing.expectApproxEqAbs(@as(f32, @floatCast(want)), got, 1e-2);
                    }
                }
            }
        }
    }

    // fp8 weights with scale.
    {
        const dtypes = @import("tp_core").dtype;
        const wbytes = try gpa.alloc(u8, rows * cols);
        defer gpa.free(wbytes);
        for (wbytes) |*b| b.* = rand.int(u8) & 0x7e;
        const x = try gpa.alloc(f32, m * cols);
        defer gpa.free(x);
        for (x) |*v| v.* = rand.floatNorm(f32);

        const y = try gpa.alloc(f32, m * rows);
        defer gpa.free(y);
        try ctx.matmul(y, x, m, wbytes, true, rows, cols, 0.125, null);

        for (0..m) |t| {
            for (0..rows) |r| {
                var want: f64 = 0;
                for (0..cols) |k| want += @as(f64, x[t * cols + k]) * dtypes.f8e4m3ToF32(wbytes[r * cols + k]) * 0.125;
                try std.testing.expectApproxEqAbs(@as(f32, @floatCast(want)), y[t * rows + r], 2e-3);
            }
        }
    }
}

// Flash attention (md + out passes) against a CPU reference computed in the
// kernels' exact regime: f16 Q/K/V, f16-rounded scores, f32 softmax, f16 P.
//
// Runs SQUARE and RECTANGULAR. The rectangular arm is what Anima's
// cross-attention needs (`seq x 512`), and it is the case that exercises the MD
// plane stride (push f1): with q_pad > kv_pad the old kernel indexed the MD table
// by the *key* padded length and every head past the first read another head's
// {max, 1/sum}. The square arm passes f1 = 0 and so also pins that 0 still means
// "= s_stride" for every pre-existing caller.
test "flash attention matches reference" {
    const gpa = std.testing.allocator;
    var ctx = try test_device.vulkanContext(gpa, std.testing.io);
    defer ctx.deinit();
    if (ctx.pipe_flash_md == .null_handle) return error.SkipZigTest;

    const cases = [_]struct { q: usize, kv: usize }{
        .{ .q = 200, .kv = 200 }, // square, f1 = 0
        .{ .q = 300, .kv = 128 }, // q_pad 384 > kv_pad 128, the MD-stride case
        .{ .q = 130, .kv = 500 }, // and the other way round
    };
    for (cases) |cs| {
        const seq_q = cs.q;
        const seq_kv = cs.kv;
        const q_pad = std.mem.alignForward(usize, seq_q, 128);
        const kv_pad = std.mem.alignForward(usize, seq_kv, 128);
        const n_heads = 4;
        const n_kv = 2;
        const hd = 128;
        const scale: f32 = 0.25;
        var prng = std.Random.DefaultPrng.init(77);
        const rand = prng.random();

        const q = try gpa.alloc(f32, seq_q * n_heads * hd);
        defer gpa.free(q);
        for (q) |*v| v.* = rand.floatNorm(f32);
        const k = try gpa.alloc(f32, seq_kv * n_kv * hd);
        defer gpa.free(k);
        for (k) |*v| v.* = rand.floatNorm(f32);
        const vv = try gpa.alloc(f32, seq_kv * n_kv * hd);
        defer gpa.free(vv);
        for (vv) |*v| v.* = rand.floatNorm(f32);

        var q_d = try ctx.tensorCreate(seq_q * n_heads * hd * 4);
        defer ctx.tensorDestroy(&q_d);
        var q16_d = try ctx.tensorCreate(q_pad * n_heads * hd * 2);
        defer ctx.tensorDestroy(&q16_d);
        var k_d = try ctx.tensorCreate(seq_kv * n_kv * hd * 4);
        defer ctx.tensorDestroy(&k_d);
        var k16_d = try ctx.tensorCreate(n_kv * hd * kv_pad * 2);
        defer ctx.tensorDestroy(&k16_d);
        var v_d = try ctx.tensorCreate(seq_kv * n_kv * hd * 4);
        defer ctx.tensorDestroy(&v_d);
        var v16_d = try ctx.tensorCreate(kv_pad * n_kv * hd * 2);
        defer ctx.tensorDestroy(&v16_d);
        // MD needs one {max, 1/sum} pair per QUERY row per head.
        const mdoff = q_pad * n_heads * hd;
        var o_d = try ctx.tensorCreate((mdoff + n_heads * q_pad * 2) * 4);
        defer ctx.tensorDestroy(&o_d);
        try ctx.tensorUpload(q_d, std.mem.sliceAsBytes(q));
        try ctx.tensorUpload(k_d, std.mem.sliceAsBytes(k));
        try ctx.tensorUpload(v_d, std.mem.sliceAsBytes(vv));

        try ctx.opElt(.f32_to_h16, q_d, null, null, q16_d, .{
            .u0 = @intCast(q_pad * n_heads * hd / 2),
            .u1 = @intCast(seq_q * n_heads * hd),
            .f0 = scale,
        }, q_pad * n_heads * hd / 2, 1, 1);
        try ctx.opElt(.gather_kmajor_h16, k_d, null, null, k16_d, .{
            .u0 = @intCast(n_kv * hd * kv_pad / 2),
            .u1 = hd,
            .u2 = @intCast(kv_pad),
            .u3 = @intCast(seq_kv),
            .u4 = n_kv,
        }, n_kv * hd * kv_pad / 2, 1, 1);
        try ctx.opElt(.f32_to_h16, v_d, null, null, v16_d, .{
            .u0 = @intCast(kv_pad * n_kv * hd / 2),
            .u1 = @intCast(seq_kv * n_kv * hd),
            .f0 = 1.0,
        }, kv_pad * n_kv * hd / 2, 1, 1);

        const push: EltPush = .{
            .u0 = n_heads * hd,
            .u1 = @intCast(kv_pad),
            .u2 = 0,
            .u3 = n_heads / n_kv,
            .u4 = n_kv * hd,
            .u5 = @intCast(mdoff),
            .f0 = @bitCast(@as(u32, @intCast(seq_kv))),
            // 0 where it coincides with s_stride, so the square case pins the default.
            .f1 = if (q_pad == kv_pad) 0 else @bitCast(@as(u32, @intCast(q_pad))),
        };
        try ctx.opFlash(.md, q16_d, k16_d, v16_d, o_d, push, q_pad / 128, n_heads);
        try ctx.opFlash(.out, q16_d, k16_d, v16_d, o_d, push, q_pad / 128, n_heads);

        const o = try gpa.alloc(f32, mdoff + n_heads * q_pad * 2);
        defer gpa.free(o);
        try ctx.tensorDownload(o_d, std.mem.sliceAsBytes(o));

        // Reference: f16 scores from f16 operands, exact softmax, f16 P/V.
        const s_row = try gpa.alloc(f64, seq_kv);
        defer gpa.free(s_row);
        for (0..n_heads) |h| {
            const kvh = h / (n_heads / n_kv);
            for (0..seq_q) |qi| {
                var rmax: f64 = -std.math.inf(f64);
                for (0..seq_kv) |ji| {
                    var dot: f64 = 0;
                    for (0..hd) |kk| {
                        const qa: f16 = @floatCast(q[(qi * n_heads + h) * hd + kk] * scale);
                        const ka: f16 = @floatCast(k[(ji * n_kv + kvh) * hd + kk]);
                        dot += @as(f64, @floatCast(qa)) * @as(f64, @floatCast(ka));
                    }
                    const s16: f16 = @floatCast(dot);
                    s_row[ji] = @floatCast(s16);
                    rmax = @max(rmax, s_row[ji]);
                }
                var dsum: f64 = 0;
                for (0..seq_kv) |ji| dsum += @exp(s_row[ji] - rmax);
                for (0..hd) |cc| {
                    var want: f64 = 0;
                    for (0..seq_kv) |ji| {
                        const pa: f16 = @floatCast(@exp(s_row[ji] - rmax) / dsum);
                        const va: f16 = @floatCast(vv[(ji * n_kv + kvh) * hd + cc]);
                        want += @as(f64, @floatCast(pa)) * @as(f64, @floatCast(va));
                    }
                    const got = o[(qi * n_heads + h) * hd + cc];
                    errdefer std.debug.print("q {d} kv {d} head {d} row {d} col {d}\n", .{ seq_q, seq_kv, h, qi, cc });
                    try std.testing.expectApproxEqAbs(@as(f32, @floatCast(want)), got, 1e-2);
                }
            }
        }
    }
}

test "vulkan q8_0 KV: kv_store_q8_0 matches host packing, attention matches reference" {
    const gpa = std.testing.allocator;
    var ctx = try test_device.vulkanContext(gpa, std.testing.io);
    defer ctx.deinit();
    const kvmod = @import("tp_core").kv_cache;

    const n_heads = 4;
    const n_kv = 2;
    const hd = 256; // gemma3/qwen35 head_dim
    const kv_dim = n_kv * hd;
    const kv_len = 61;
    const scale: f32 = 1.0 / @sqrt(@as(f32, hd));
    var prng = std.Random.DefaultPrng.init(203);
    const rand = prng.random();

    const q = try gpa.alloc(f32, n_heads * hd);
    defer gpa.free(q);
    const k_raw = try gpa.alloc(f32, kv_len * kv_dim);
    defer gpa.free(k_raw);
    const v_raw = try gpa.alloc(f32, kv_len * kv_dim);
    defer gpa.free(v_raw);
    for (q) |*x| x.* = rand.floatNorm(f32) * 0.3;
    for (k_raw) |*x| x.* = rand.floatNorm(f32) * 0.3;
    for (v_raw) |*x| x.* = rand.floatNorm(f32);
    @memset(k_raw[32..64], 0); // exercise the d == 0 block

    // Host truth: quantized bytes (device layout) + dequantized views.
    var cache = try kvmod.KvCache.init(gpa, 1, kv_len, kv_dim, .q8_0);
    defer cache.deinit(gpa);
    cache.write(0, k_raw, v_raw);
    cache.commit(kv_len);
    const expect_k = cache.kRowBytes(0, 0, kv_len);

    var kf_d = try ctx.tensorCreate(k_raw.len * 4);
    defer ctx.tensorDestroy(&kf_d);
    var vf_d = try ctx.tensorCreate(v_raw.len * 4);
    defer ctx.tensorDestroy(&vf_d);
    var k_d = try ctx.tensorCreate(expect_k.len);
    defer ctx.tensorDestroy(&k_d);
    var v_d = try ctx.tensorCreate(expect_k.len);
    defer ctx.tensorDestroy(&v_d);
    try ctx.tensorUpload(kf_d, std.mem.sliceAsBytes(k_raw));
    try ctx.tensorUpload(vf_d, std.mem.sliceAsBytes(v_raw));

    // Device-side quantize-store (row at a time, like appendKV).
    try ctx.beginBatch();
    errdefer if (ctx.batching) ctx.abortBatch();
    for (0..kv_len) |row| {
        try ctx.opStoreKvQ8(k_d, row * kv_dim, kf_d, row * kv_dim, kv_dim);
        try ctx.opStoreKvQ8(v_d, row * kv_dim, vf_d, row * kv_dim, kv_dim);
    }
    try ctx.endBatch();

    // Device quantization must match the host packQ80 byte for byte (RNE on
    // both sides; f32 add/mul are correctly rounded in Vulkan, and div-by-127
    // rounds correctly on every desktop driver we target).
    const got_bytes = try gpa.alloc(u8, expect_k.len);
    defer gpa.free(got_bytes);
    try ctx.tensorDownload(k_d, got_bytes);
    {
        var nbad: usize = 0;
        for (expect_k, got_bytes, 0..) |e, g, i| {
            if (e != g and nbad < 16) {
                std.debug.print("byte {d} (block {d} off {d}): want {x:0>2} got {x:0>2}\n", .{ i, i / 34, i % 34, e, g });
                nbad += 1;
            }
        }
    }
    try std.testing.expectEqualSlices(u8, expect_k, got_bytes);

    // Attention over the q8_0 cache vs the host-dequantized reference.
    const k = cache.kView(0, 0);
    const v = cache.vView(0, 0);
    const ref = try gpa.alloc(f32, n_heads * hd);
    defer gpa.free(ref);
    const scores = try gpa.alloc(f32, kv_len);
    defer gpa.free(scores);
    for (0..n_heads) |h| {
        const kvh = h / (n_heads / n_kv);
        var mx: f32 = -std.math.inf(f32);
        for (0..kv_len) |j| {
            var s: f32 = 0;
            for (0..hd) |c| s += q[h * hd + c] * k[j * kv_dim + kvh * hd + c];
            scores[j] = s * scale;
            mx = @max(mx, scores[j]);
        }
        var den: f32 = 0;
        for (0..kv_len) |j| {
            scores[j] = @exp(scores[j] - mx);
            den += scores[j];
        }
        for (0..hd) |c| {
            var acc: f32 = 0;
            for (0..kv_len) |j| acc += scores[j] * v[j * kv_dim + kvh * hd + c];
            ref[h * hd + c] = acc / den;
        }
    }

    var q_d = try ctx.tensorCreate(q.len * 4);
    defer ctx.tensorDestroy(&q_d);
    var o_d = try ctx.tensorCreate(q.len * 4);
    defer ctx.tensorDestroy(&o_d);
    const nsplit = 32;
    var s_d = try ctx.tensorCreate(n_heads * nsplit * (hd + 2) * 4);
    defer ctx.tensorDestroy(&s_d);
    try ctx.tensorUpload(q_d, std.mem.sliceAsBytes(q));
    try ctx.beginBatch();
    try ctx.opAttnRows(q_d, k_d, v_d, o_d, s_d, kv_len, 1, n_heads, n_kv, hd, nsplit, scale, .q8_0, .{});
    try ctx.endBatch();

    const got = try gpa.alloc(f32, q.len);
    defer gpa.free(got);
    try ctx.tensorDownload(o_d, std.mem.sliceAsBytes(got));
    var worst: f32 = 0;
    for (ref, got) |e, a| worst = @max(worst, @abs(e - a));
    try std.testing.expect(worst <= 5e-3);
}

test "gpu dual-target eltwise kernels match an f64 reference" {
    const gpa = std.testing.allocator;
    var ctx = try test_device.vulkanContext(gpa, std.testing.io);
    defer ctx.deinit();

    var prng = std.Random.DefaultPrng.init(0xd0a1);
    const rand = prng.random();
    // Not a multiple of the 256-wide workgroup, so the tail guard is exercised.
    const n: usize = 1000 * 257 + 13;
    const a = try gpa.alloc(f32, n);
    defer gpa.free(a);
    const b = try gpa.alloc(f32, n);
    defer gpa.free(b);
    const got = try gpa.alloc(f32, n);
    defer gpa.free(got);
    for (a) |*v| v.* = rand.floatNorm(f32) * 3.0;
    for (b) |*v| v.* = rand.floatNorm(f32) * 3.0;

    var da = try ctx.tensorCreate(n * 4);
    defer ctx.tensorDestroy(&da);
    var db = try ctx.tensorCreate(n * 4);
    defer ctx.tensorDestroy(&db);
    try ctx.tensorUpload(db, std.mem.sliceAsBytes(b));

    const elts = [_]Elt{ .add, .silu_mul, .sigmoid_mul, .gelu };
    for (elts) |op| {
        try ctx.tensorUpload(da, std.mem.sliceAsBytes(a));
        try ctx.opElt(op, da, db, null, null, .{ .u0 = @intCast(n) }, n, 1, 1);
        try ctx.tensorDownload(da, std.mem.sliceAsBytes(got));
        var worst: f64 = 0;
        for (a, b, got) |ai, bi, gi| {
            const x: f64 = ai;
            const y: f64 = bi;
            const ref: f64 = switch (op) {
                .add => ai + bi,
                .silu_mul => x / (1.0 + @exp(-x)) * y,
                .sigmoid_mul => x / (1.0 + @exp(-y)),
                .gelu => x / (1.0 + @exp(-(1.5957691216057308 * (x + 0.044715 * x * x * x)))),
                else => unreachable,
            };
            worst = @max(worst, @abs(@as(f64, gi) - ref) / (1.0 + @abs(ref)));
        }
        errdefer std.debug.print("{t}: max scaled err {e}\n", .{ op, worst });
        const tol: f64 = if (op == .add) 0 else 4e-6;
        try std.testing.expect(worst <= tol);
    }

    // Subgroup-per-row kernel, at a row count that is not a multiple of the
    // subgroups per launch and a dim that is not a multiple of the subgroup width.
    const dim: usize = 100;
    const rows: usize = n / dim;
    try ctx.tensorUpload(da, std.mem.sliceAsBytes(a));
    try ctx.opL2NormRows(da, rows, dim, 1e-6);
    try ctx.tensorDownload(da, std.mem.sliceAsBytes(got));
    var worst: f64 = 0;
    for (0..rows) |r| {
        var ss: f64 = 0;
        for (a[r * dim ..][0..dim]) |v| ss += @as(f64, v) * v;
        const scale = 1.0 / @max(@sqrt(ss), 1e-6);
        for (a[r * dim ..][0..dim], got[r * dim ..][0..dim]) |v, g| {
            const ref = v * scale;
            worst = @max(worst, @abs(@as(f64, g) - ref) / (1.0 + @abs(ref)));
        }
    }
    errdefer std.debug.print("l2norm_rows: max scaled err {e}\n", .{worst});
    try std.testing.expect(worst <= 4e-6);
}

test "gpu argmax matches cpu argmax (incl. tie -> lowest index)" {
    const gpa = std.testing.allocator;
    var ctx = try test_device.vulkanContext(gpa, std.testing.io);
    defer ctx.deinit();

    var prng = std.Random.DefaultPrng.init(0xA11CE);
    const rand = prng.random();
    // A spread of vocab sizes incl. non-multiples of the lane count and a tiny
    // one; plus a forced exact tie to check the lowest-index tie-break.
    const vocabs = [_]usize{ 1, 7, 4096, 151936, 99991 };
    for (vocabs) |vocab| {
        const logits = try gpa.alloc(f32, vocab);
        defer gpa.free(logits);
        for (logits) |*v| v.* = rand.floatNorm(f32) * 5.0;
        if (vocab > 10) {
            // Two exact-equal maxima: CPU + GPU must both pick the lower index.
            logits[vocab / 3] = 1000.0;
            logits[vocab / 3 + 5] = 1000.0;
        }

        var lg = try ctx.tensorCreate(vocab * 4);
        var out = try ctx.tensorCreate(4);
        var sv: DeviceBuffer = .{ .buf = .null_handle, .mem = .null_handle, .size = 0 };
        var si: DeviceBuffer = .{ .buf = .null_handle, .mem = .null_handle, .size = 0 };
        defer {
            ctx.tensorDestroy(&lg);
            ctx.tensorDestroy(&out);
            ctx.tensorDestroy(&sv);
            ctx.tensorDestroy(&si);
        }
        try ctx.tensorUpload(lg, std.mem.sliceAsBytes(logits));
        try ctx.opArgmax(lg, vocab, out, &sv, &si);

        var got_f: [1]f32 = undefined;
        try ctx.tensorDownload(out, std.mem.sliceAsBytes(&got_f));
        const got: u32 = @intFromFloat(got_f[0]);
        try std.testing.expectEqual(sample.argmax(logits), got);
    }
}

test "gpu topk selects the true top-k set" {
    const gpa = std.testing.allocator;
    var ctx = try test_device.vulkanContext(gpa, std.testing.io);
    defer ctx.deinit();

    var prng = std.Random.DefaultPrng.init(0x70FF);
    const rand = prng.random();
    const vocabs = [_]usize{ 5, 4096, 151936 };
    for (vocabs) |vocab| {
        const logits = try gpa.alloc(f32, vocab);
        defer gpa.free(logits);
        for (logits) |*v| v.* = rand.floatNorm(f32) * 6.0;

        var lg = try ctx.tensorCreate(vocab * 4);
        var ov: DeviceBuffer = .{ .buf = .null_handle, .mem = .null_handle, .size = 0 };
        var oi: DeviceBuffer = .{ .buf = .null_handle, .mem = .null_handle, .size = 0 };
        defer {
            ctx.tensorDestroy(&lg);
            ctx.tensorDestroy(&ov);
            ctx.tensorDestroy(&oi);
        }
        try ctx.tensorUpload(lg, std.mem.sliceAsBytes(logits));
        const count = try ctx.opTopK(lg, vocab, &ov, &oi);

        const vals = try gpa.alloc(f32, count);
        defer gpa.free(vals);
        const idxs = try gpa.alloc(f32, count);
        defer gpa.free(idxs);
        try ctx.tensorDownload(ov, std.mem.sliceAsBytes(vals));
        try ctx.tensorDownload(oi, std.mem.sliceAsBytes(idxs));

        // Build candidates and take exact top-k on the host, compare to the
        // reference top-k over the full logits. k spans small and large.
        for ([_]usize{ 1, 20, 512 }) |k_want| {
            const k = @min(k_want, vocab);
            const cands = try gpa.alloc(sample.Candidate, count);
            defer gpa.free(cands);
            for (cands, vals, idxs) |*c, v, id| c.* = .{ .id = @intFromFloat(id), .logit = v };
            std.mem.sort(sample.Candidate, cands, {}, sample.candDesc);
            // reference: sort a full candidate list
            const refc = try gpa.alloc(sample.Candidate, vocab);
            defer gpa.free(refc);
            for (refc, logits, 0..) |*c, v, i| c.* = .{ .id = @intCast(i), .logit = v };
            std.mem.sort(sample.Candidate, refc, {}, sample.candDesc);
            for (0..k) |r| try std.testing.expectEqual(refc[r].id, cands[r].id);
        }
    }
}

// The device penalize kernel mirrors the CPU applyPenalties formula. Vulkan
// guarantees correctly-rounded f32 mul/sub but allows ~2.5 ULP on division
// (the positive-logit repeat branch), so penalized elements compare with a
// tight tolerance while untouched elements must be bit-identical.
test "gpu penalize matches cpu applyPenalties" {
    const gpa = std.testing.allocator;
    var ctx = try test_device.vulkanContext(gpa, std.testing.io);
    defer ctx.deinit();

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

        var lg = try ctx.tensorCreate(vocab * 4);
        defer ctx.tensorDestroy(&lg);
        try ctx.tensorUpload(lg, std.mem.sliceAsBytes(logits));
        var scratch: [sample.max_penalty_window]sample.PenaltyEntry = undefined;
        const entries = sample.collectPenalties(&recent, p, &scratch);
        try ctx.opPenalize(lg, entries, p);

        const penalized = try gpa.alloc(bool, vocab);
        defer gpa.free(penalized);
        @memset(penalized, false);
        for (entries) |e| penalized[e.id] = true;

        const got = try gpa.alloc(f32, vocab);
        defer gpa.free(got);
        try ctx.tensorDownload(lg, std.mem.sliceAsBytes(got));
        for (want, got, penalized) |w, g, was_hit| {
            if (was_hit) {
                try std.testing.expect(@abs(g - w) <= @max(1e-5, 1e-6 * @abs(w)));
            } else {
                try std.testing.expectEqual(w, g); // untouched: bit-identical
            }
        }
    }
}

test "gpu Mage-VAE kernels match their CPU references" {
    // The codec's nine `dual/` bodies. One source serves both backends, but
    // compiling to SPIR-V is no evidence that it RUNS, which is what this checks.
    const gpa = std.testing.allocator;
    var ctx = try test_device.vulkanContext(gpa, std.testing.io);
    defer ctx.deinit();

    var prng = std.Random.DefaultPrng.init(0x9a3e);
    const rand = prng.random();

    const up = struct {
        fn f(c: *Context, v: []const f32) !DeviceBuffer {
            const b = try c.tensorCreate(v.len * 4);
            try c.tensorUpload(b, std.mem.sliceAsBytes(v));
            return b;
        }
    }.f;
    const close = struct {
        fn f(want: []const f32, got: []const f32, tol: f32, what: []const u8) !void {
            var worst: f32 = 0;
            for (want, got) |e, a| worst = @max(worst, @abs(e - a));
            errdefer std.debug.print("{s}: max abs {d}\n", .{ what, worst });
            try std.testing.expect(worst < tol);
        }
    }.f;

    // --- dw_conv3: a depthwise 3x3 against ops.conv.depthwiseConv2d -----------
    {
        const h = 5;
        const w = 7;
        const ch = 8;
        const src = try gpa.alloc(f32, h * w * ch);
        defer gpa.free(src);
        const wt = try gpa.alloc(f32, ch * 9);
        defer gpa.free(wt);
        const bias = try gpa.alloc(f32, ch);
        defer gpa.free(bias);
        for (src) |*v| v.* = rand.floatNorm(f32);
        for (wt) |*v| v.* = rand.floatNorm(f32) * 0.3;
        for (bias) |*v| v.* = rand.floatNorm(f32) * 0.1;

        var s_d = try up(ctx, src);
        defer ctx.tensorDestroy(&s_d);
        var w_d = try up(ctx, wt);
        defer ctx.tensorDestroy(&w_d);
        var b_d = try up(ctx, bias);
        defer ctx.tensorDestroy(&b_d);
        var o_d = try ctx.tensorCreate(src.len * 4);
        defer ctx.tensorDestroy(&o_d);
        try ctx.opElt(.dw_conv3, o_d, s_d, w_d, b_d, .{ .u0 = h * w * ch, .u1 = h, .u2 = w, .u3 = ch }, h * w * ch, 1, 1);

        const got = try gpa.alloc(f32, src.len);
        defer gpa.free(got);
        try ctx.tensorDownload(o_d, std.mem.sliceAsBytes(got));
        const want = try gpa.alloc(f32, src.len);
        defer gpa.free(want);
        ops.conv.depthwiseConv2d(want, src, h, w, ch, 3, 1, wt, bias);
        try close(want, got, 1e-5, "dw_conv3");
    }

    // --- col_mean + mul_cols_sigmoid: the channel-attention gate --------------
    {
        const rows = 37;
        const dim = 16;
        const src = try gpa.alloc(f32, rows * dim);
        defer gpa.free(src);
        for (src) |*v| v.* = rand.floatNorm(f32);

        var s_d = try up(ctx, src);
        defer ctx.tensorDestroy(&s_d);
        var m_d = try ctx.tensorCreate(dim * 4);
        defer ctx.tensorDestroy(&m_d);
        // Two stages, as `mage_vae_gpu` runs it: scaled partial sums per chunk of rows,
        // then their sum. A chunk below `rows` so both stages do something.
        const chunk = 8;
        const chunks = (rows + chunk - 1) / chunk;
        var p_d = try ctx.tensorCreate(chunks * dim * 4);
        defer ctx.tensorDestroy(&p_d);
        try ctx.opElt(.col_mean, p_d, s_d, null, null, .{ .u0 = chunks * dim, .u1 = rows, .u2 = chunk, .u3 = dim, .f0 = 1.0 / @as(f32, rows) }, chunks * dim, 1, 1);
        try ctx.opElt(.col_mean, m_d, p_d, null, null, .{ .u0 = dim, .u1 = chunks, .u2 = chunks, .u3 = dim, .f0 = 1 }, dim, 1, 1);
        const mean = try gpa.alloc(f32, dim);
        defer gpa.free(mean);
        try ctx.tensorDownload(m_d, std.mem.sliceAsBytes(mean));
        for (0..dim) |c| {
            var acc: f32 = 0;
            for (0..rows) |r| acc += src[r * dim + c];
            try std.testing.expectApproxEqAbs(acc / @as(f32, rows), mean[c], 1e-4);
        }

        try ctx.opElt(.mul_cols_sigmoid, s_d, m_d, null, null, .{ .u0 = rows * dim, .u1 = dim }, rows * dim, 1, 1);
        const got = try gpa.alloc(f32, src.len);
        defer gpa.free(got);
        try ctx.tensorDownload(s_d, std.mem.sliceAsBytes(got));
        for (0..rows) |r| {
            for (0..dim) |c| {
                const want = src[r * dim + c] * (1.0 / (1.0 + @exp(-mean[c])));
                try std.testing.expectApproxEqAbs(want, got[r * dim + c], 1e-5);
            }
        }
    }

    // --- win_gather / win_scatter: 32x32 windows with REPLICATE padding -------
    // A latent SMALLER than the window on one axis and larger on the other, so
    // both the pad-up and the split are exercised in one shape.
    {
        const h = 20;
        const w = 40;
        const ch = 4;
        const side = 32;
        const nph = (h + side - 1) / side;
        const npw = (w + side - 1) / side;
        const n_win = nph * npw;
        const src = try gpa.alloc(f32, h * w * ch);
        defer gpa.free(src);
        for (src, 0..) |*v, i| v.* = @floatFromInt(i % 251);

        var s_d = try up(ctx, src);
        defer ctx.tensorDestroy(&s_d);
        var g_d = try ctx.tensorCreate(side * side * n_win * ch * 4);
        defer ctx.tensorDestroy(&g_d);
        const push: EltPush = .{ .u0 = side * side * n_win * ch, .u1 = h, .u2 = w, .u3 = ch, .u4 = npw, .u5 = side, .u6 = n_win };
        try ctx.opElt(.win_gather, g_d, s_d, null, null, push, push.u0, 1, 1);
        const got = try gpa.alloc(f32, side * side * n_win * ch);
        defer gpa.free(got);
        try ctx.tensorDownload(g_d, std.mem.sliceAsBytes(got));
        for (0..side * side) |t| {
            for (0..n_win) |win| {
                // `: usize` is load-bearing: without it `@min` narrows `sy * w`
                // to u5 arithmetic.
                const sy: usize = @min((win / npw) * side + t / side, h - 1);
                const sx: usize = @min((win % npw) * side + t % side, w - 1);
                for (0..ch) |c| {
                    const want = src[(sy * w + sx) * ch + c];
                    try std.testing.expectEqual(want, got[(t * n_win + win) * ch + c]);
                }
            }
        }

        // The round trip drops the pad and restores the image exactly.
        var o_d = try ctx.tensorCreate(src.len * 4);
        defer ctx.tensorDestroy(&o_d);
        try ctx.opElt(.win_scatter, o_d, g_d, null, null, push, push.u0, 1, 1);
        const back = try gpa.alloc(f32, src.len);
        defer gpa.free(back);
        try ctx.tensorDownload(o_d, std.mem.sliceAsBytes(back));
        try std.testing.expectEqualSlices(f32, src, back);
    }

    // --- nerf_feat: zero pixel, the patch's channels, the position table ------
    {
        const tiles = 3;
        const pa = 4;
        const hx = 5;
        const dd = 6;
        const wide = 3 + hx + dd;
        const y = try gpa.alloc(f32, tiles * hx * pa);
        defer gpa.free(y);
        const dct = try gpa.alloc(f32, pa * dd);
        defer gpa.free(dct);
        for (y, 0..) |*v, i| v.* = @floatFromInt(i);
        for (dct, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i)) * -1.0;

        var y_d = try up(ctx, y);
        defer ctx.tensorDestroy(&y_d);
        var d_d = try up(ctx, dct);
        defer ctx.tensorDestroy(&d_d);
        var f_d = try ctx.tensorCreate(tiles * pa * wide * 4);
        defer ctx.tensorDestroy(&f_d);
        try ctx.opElt(.nerf_feat, f_d, y_d, d_d, null, .{ .u0 = tiles * pa * wide, .u1 = wide, .u2 = pa, .u3 = hx, .u4 = dd }, tiles * pa * wide, 1, 1);
        const got = try gpa.alloc(f32, tiles * pa * wide);
        defer gpa.free(got);
        try ctx.tensorDownload(f_d, std.mem.sliceAsBytes(got));
        for (0..tiles) |t| {
            for (0..pa) |p| {
                const row = got[(t * pa + p) * wide ..][0..wide];
                for (row[0..3]) |v| try std.testing.expectEqual(@as(f32, 0), v);
                for (0..hx) |j| try std.testing.expectEqual(y[t * hx * pa + j * pa + p], row[3 + j]);
                for (0..dd) |j| try std.testing.expectEqual(dct[p * dd + j], row[3 + hx + j]);
            }
        }
    }

    // --- patch_scatter: the fold back to the image ----------------------------
    {
        const lat_w = 3;
        const lat_h = 2;
        const side = 4;
        const tiles = lat_h * lat_w;
        const pix = try gpa.alloc(f32, tiles * side * side * 3);
        defer gpa.free(pix);
        for (pix, 0..) |*v, i| v.* = @floatFromInt(i);

        var p_d = try up(ctx, pix);
        defer ctx.tensorDestroy(&p_d);
        var r_d = try ctx.tensorCreate(lat_h * side * lat_w * side * 3 * 4);
        defer ctx.tensorDestroy(&r_d);
        try ctx.opElt(.patch_scatter, r_d, p_d, null, null, .{ .u0 = tiles * side * side * 3, .u1 = lat_w, .u2 = side, .u3 = 0 }, tiles * side * side * 3, 1, 1);
        const got = try gpa.alloc(f32, lat_h * side * lat_w * side * 3);
        defer gpa.free(got);
        try ctx.tensorDownload(r_d, std.mem.sliceAsBytes(got));
        const img_w = lat_w * side;
        for (0..tiles) |t| {
            for (0..side * side) |p| {
                const yy = (t / lat_w) * side + p / side;
                const xx = (t % lat_w) * side + p % side;
                for (0..3) |c| {
                    try std.testing.expectEqual(pix[(t * side * side + p) * 3 + c], got[(yy * img_w + xx) * 3 + c]);
                }
            }
        }
    }

    // --- modulate_pr / gated_add_pr: per-ROW AdaLN ----------------------------
    {
        const rows = 11;
        const dim = 8;
        const x = try gpa.alloc(f32, rows * dim);
        defer gpa.free(x);
        const mod = try gpa.alloc(f32, rows * 3 * dim);
        defer gpa.free(mod);
        const delta = try gpa.alloc(f32, rows * dim);
        defer gpa.free(delta);
        for (x) |*v| v.* = rand.floatNorm(f32);
        for (mod) |*v| v.* = rand.floatNorm(f32) * 0.5;
        for (delta) |*v| v.* = rand.floatNorm(f32);

        var x_d = try up(ctx, x);
        defer ctx.tensorDestroy(&x_d);
        var m_d = try up(ctx, mod);
        defer ctx.tensorDestroy(&m_d);
        var d_d = try up(ctx, delta);
        defer ctx.tensorDestroy(&d_d);
        try ctx.opElt(.modulate_pr, x_d, null, m_d, null, .{ .u0 = rows * dim, .u1 = dim }, rows * dim, 1, 1);
        try ctx.opElt(.gated_add_pr, x_d, d_d, m_d, null, .{ .u0 = rows * dim, .u1 = dim }, rows * dim, 1, 1);
        const got = try gpa.alloc(f32, rows * dim);
        defer gpa.free(got);
        try ctx.tensorDownload(x_d, std.mem.sliceAsBytes(got));
        const want = try gpa.alloc(f32, rows * dim);
        defer gpa.free(want);
        for (0..rows) |r| {
            for (0..dim) |j| {
                const m = mod[r * 3 * dim ..];
                const v = x[r * dim + j] * (1.0 + m[dim + j]) + m[j];
                want[r * dim + j] = v + m[2 * dim + j] * delta[r * dim + j];
            }
        }
        try close(want, got, 1e-5, "modulate_pr + gated_add_pr");
    }
}

