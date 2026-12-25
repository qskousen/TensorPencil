//! Block-quant weight decode: the per-element `value` every kernel here is built
//! from, the dequantizers, and the fused GEMV.
//!
//! The weight is the RAW row-major ggml layout read through the u32 view of slot a.
//! The dequantizers run one thread per output pair (16-bit outputs) or per element
//! (f32), write slot b, and take u0 = element count; output width is a comptime
//! choice so the three variants of each format stay one body. Blocks never straddle
//! a row (every consumer keeps cols a multiple of the block), and a pair never
//! straddles a block (block sizes are even), so a pair's two elements share one
//! block decode.
//!
//! `value` takes a byte `base` so the GEMV can point it at one row; the
//! dequantizers pass 0 and walk the tensor as one stream.
//!
//! `tbl` is the slot holding whatever fixed table the format reads: the 256-entry
//! f32 LUT for fp8, `iq_grid.blob` for the four codebook formats, unused by the
//! rest. It differs between the dequantizers (slot c) and the GEMV (slot d, since
//! c carries the output there), which is why it is a parameter and not a constant.

const k = @import("../dual.zig");
const grid = @import("../iq_grid.zig");
const rot = @import("convrot.zig");
const Env = k.Env;
const Slot = k.Slot;

pub const Out = enum { f16, bf16 };

/// The value of element `e` of the weight, per format.
pub const Fmt = enum {
    fp8,
    q8_0,
    q4_0,
    q4_1,
    q5_0,
    q5_1,
    q1_0,
    q2_0_g64,
    q2_0_g128,
    iq4_nl,
    iq4_xs,
    q2_k,
    q3_k,
    q4_k,
    q5_k,
    q6_k,
    iq2_xxs,
    iq2_xs,
    iq3_xxs,
    iq3_s,
};

/// Block bytes of a block-quant format, matching `DType.blockBytes`. `fp8` is not
/// block-quantized and never asks.
inline fn blockBytes(comptime fmt: Fmt) u32 {
    return switch (fmt) {
        .fp8 => unreachable,
        .q8_0 => 34,
        .q4_0, .iq4_nl => 18,
        .q4_1 => 20,
        .q5_0 => 22,
        .q5_1 => 24,
        .q1_0, .q2_0_g64 => 18,
        .q2_0_g128 => 34,
        .iq4_xs => 136,
        .q2_k => 84,
        .q3_k, .iq3_s => 110,
        .q4_k => 144,
        .q5_k => 176,
        .q6_k => 210,
        .iq2_xxs => 66,
        .iq2_xs => 74,
        .iq3_xxs => 98,
    };
}

inline fn blockElems(comptime fmt: Fmt) u32 {
    return switch (fmt) {
        .fp8 => unreachable,
        .q8_0, .q4_0, .q4_1, .q5_0, .q5_1, .iq4_nl => 32,
        .q1_0, .q2_0_g128 => 128,
        .q2_0_g64 => 64,
        else => 256,
    };
}

const kvalues_iq4nl = [16]i32{ -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };

inline fn iq4Code(nibble: u32) i32 {
    // A switch, since a lookup into a comptime array by a runtime index lands in
    // private memory on both targets.
    return switch (nibble) {
        inline 0...15 => |n| kvalues_iq4nl[n],
        else => unreachable,
    };
}

inline fn iq4Value(nibble: u32) f32 {
    return @floatFromInt(iq4Code(nibble));
}

/// The codebook value of each of four nibbles, one per byte of `nibs`, as packed
/// signed bytes, READ FROM THE TABLE rather than switched on.
///
/// Sixteen bytes is one cache line every lane of a subgroup hits, where the
/// switch `iq4Code` compiles to is eight branchy lookups per group: measured,
/// that was 2x on iq4_nl and iq4_xs, the difference between the dual GEMV losing
/// to the int8 repack and beating it.
inline fn iq4Codes(e: Env, comptime tbl: Slot, nibs: u32) u32 {
    var out: u32 = 0;
    inline for (0..4) |b| {
        const v = e.byte(tbl, grid.kvalues_iq4nl_off + ((nibs >> @intCast(b * 8)) & 15));
        out |= v << @intCast(b * 8);
    }
    return out;
}

/// ggml get_scale_min_k4: the 6-bit scale and min of sub-block `is` of a q4_k/q5_k
/// super-block whose 12 scale bytes start at byte offset `sb`.
inline fn scaleMinK4(e: Env, sb: u32, is: u32) [2]u32 {
    if (is < 4) {
        return .{ e.byte(.a, sb + is) & 63, e.byte(.a, sb + is + 4) & 63 };
    }
    const b8 = e.byte(.a, sb + is + 4);
    const b0 = e.byte(.a, sb + is - 4);
    const b4 = e.byte(.a, sb + is);
    return .{ (b8 & 15) | ((b0 >> 6) << 4), (b8 >> 4) | ((b4 >> 6) << 4) };
}

/// q3_k's 6-bit scale of sub-block `is` (0..15) from the 12 scale bytes at `sb`:
/// four low bits from one of the first eight, two high bits from the last four.
/// ggml shuffles all sixteen into a `uint32_t aux[4]` at once; this is the same
/// packing read one at a time, `is` selecting aux word `is >> 2`, byte `is & 3`.
inline fn scaleK3(e: Env, sb: u32, is: u32) u32 {
    const w = is >> 2;
    const bi = is & 3;
    const lo_byte = e.byte(.a, sb + (w & 1) * 4 + bi);
    const lo = if (w < 2) lo_byte & 15 else lo_byte >> 4;
    return lo | (((e.byte(.a, sb + 8 + bi) >> @intCast(2 * w)) & 3) << 4);
}

/// 32-bit word at a 2-aligned byte offset. The codebook formats pack their scales
/// and sign indices into u32s inside blocks whose stride is merely even, so these
/// reads are not 4-aligned and `Env` has no whole-word accessor for them.
inline fn u32At2(e: Env, off: u32) u32 {
    return e.u16At(.a, off) | (e.u16At(.a, off + 2) << 16);
}

/// Value `sub` (0..7) of codebook entry `gi`, negated per bit `sub` of the sign
/// byte `signs`. `off` is the table's base in `tbl` and `width` its entry size:
/// the iq2 grids hold eight values per entry, the iq3 grids four.
inline fn gridValue(e: Env, comptime tbl: Slot, comptime off: u32, comptime width: u32, gi: u32, sub: u32, signs: u32) f32 {
    const g: f32 = @floatFromInt(e.byte(tbl, off + gi * width + (sub & (width - 1))));
    return if ((signs >> @intCast(sub)) & 1 != 0) -g else g;
}

inline fn ksigns(e: Env, comptime tbl: Slot, idx: u32) u32 {
    return e.byte(tbl, grid.ksigns_iq2xs_off + idx);
}

/// Weight noise, `cuda/wnoise.zig`'s draw: the factor a super-block's scale takes, from
/// its byte offset `off` within the weight, the per-launch key in u6 and sigma in f1.
/// Exactly 1 at sigma 0, behind a branch uniform across the launch.
inline fn jitterSig(e: Env, off: u32, comptime salt: u32, sig: f32) f32 {
    var h = off ^ e.u(6) ^ salt;
    h *%= 0x9E3779B1;
    h ^= h >> 15;
    h *%= 0x85EBCA6B;
    h ^= h >> 13;
    h *%= 0xC2B2AE35;
    h ^= h >> 16;
    const unit_draw = @as(f32, @floatFromInt(@as(i32, @bitCast(h)))) * 0x1p-31;
    return @mulAdd(f32, unit_draw, sig, 1);
}

inline fn jitter(e: Env, off: u32, comptime salt: u32) f32 {
    const sig = e.f(1);
    if (sig == 0) return 1;
    return jitterSig(e, off, salt, sig);
}

/// The two draws a super-block's scales take, `d` and its min.
const salt_d: u32 = 0x00000000;
const salt_dmin: u32 = 0x9E3779B9;

/// Byte offset of the super-block holding element `idx` of the row at `base`.
inline fn superBlockOff(comptime fmt: Fmt, base: u32, idx: u32) u32 {
    return base + (idx / blockElems(fmt)) * blockBytes(fmt);
}

/// Element `idx` of the weight whose bytes start at `base` in slot a, its scale
/// perturbed by the weight noise. The formats with a min jitter it in `valueRaw`.
inline fn value(e: Env, comptime fmt: Fmt, comptime tbl: Slot, base: u32, idx: u32) f32 {
    if (comptime fmt == .fp8 or hasMin(fmt)) return valueRaw(e, fmt, tbl, base, idx);
    return valueRaw(e, fmt, tbl, base, idx) * jitter(e, superBlockOff(fmt, base, idx), salt_d);
}

inline fn valueRaw(e: Env, comptime fmt: Fmt, comptime tbl: Slot, base: u32, idx: u32) f32 {
    switch (fmt) {
        .fp8 => return e.ld(tbl, e.byte(.a, base + idx)) * e.f(0),
        .q8_0 => {
            const blk = base + (idx >> 5) * 34;
            const q: i32 = @as(i8, @bitCast(@as(u8, @truncate(e.byte(.a, blk + 2 + (idx & 31))))));
            return @as(f32, @floatFromInt(q)) * e.f16At(.a, blk);
        },
        .q4_0, .iq4_nl => {
            const blk = base + (idx >> 5) * 18;
            const j = idx & 31;
            const qs = e.byte(.a, blk + 2 + (j & 15));
            const nib = if (j < 16) qs & 15 else qs >> 4;
            const v: f32 = if (fmt == .q4_0) @floatFromInt(@as(i32, @intCast(nib)) - 8) else iq4Value(nib);
            return v * e.f16At(.a, blk);
        },
        // q4_0's nibble order with an added min (q4_1), a 5th bit per element, bit j of
        // qh (q5_0), or both (q5_1). The formats with a min jitter both draws here.
        .q4_1, .q5_0, .q5_1 => {
            const blk = base + (idx >> 5) * blockBytes(fmt);
            const j = idx & 31;
            const has_m = fmt != .q5_0;
            const qs_off: u32 = switch (fmt) {
                .q4_1 => 4,
                .q5_0 => 6,
                else => 8,
            };
            const qs = e.byte(.a, blk + qs_off + (j & 15));
            var q = if (j < 16) qs & 15 else qs >> 4;
            if (fmt != .q4_1) {
                const qh_off: u32 = if (has_m) 4 else 2;
                q |= ((e.byte(.a, blk + qh_off + (j >> 3)) >> @intCast(j & 7)) & 1) << 4;
            }
            if (!has_m) return @as(f32, @floatFromInt(@as(i32, @intCast(q)) - 16)) * e.f16At(.a, blk);
            const d = e.f16At(.a, blk) * jitter(e, blk, salt_d);
            const m = e.f16At(.a, blk + 2) * jitter(e, blk, salt_dmin);
            return @as(f32, @floatFromInt(q)) * d + m;
        },
        .q1_0 => {
            const blk = base + (idx >> 7) * 18;
            const j = idx & 127;
            const bit = (e.byte(.a, blk + 2 + (j >> 3)) >> @intCast(j & 7)) & 1;
            const d = e.f16At(.a, blk);
            return if (bit != 0) d else -d;
        },
        .q2_0_g64, .q2_0_g128 => {
            const qk: u32 = if (fmt == .q2_0_g64) 64 else 128;
            const blk = base + (idx / qk) * (2 + qk / 4);
            const j = idx % qk;
            const code = (e.byte(.a, blk + 2 + (j >> 2)) >> @intCast(2 * (j & 3))) & 3;
            return @as(f32, @floatFromInt(@as(i32, @intCast(code)) - 1)) * e.f16At(.a, blk);
        },
        .iq4_xs => {
            const blk = base + (idx >> 8) * 136;
            const j = idx & 255;
            const ib = j >> 5;
            const ls_l = (e.byte(.a, blk + 4 + (ib >> 1)) >> @intCast((ib & 1) * 4)) & 15;
            const ls_h = (e.u16At(.a, blk + 2) >> @intCast(2 * ib)) & 3;
            const dl = e.f16At(.a, blk) * @as(f32, @floatFromInt(@as(i32, @intCast(ls_l | (ls_h << 4))) - 32));
            const qs = e.byte(.a, blk + 8 + (ib << 4) + (j & 15));
            const nib = if (j & 16 == 0) qs & 15 else qs >> 4;
            return iq4Value(nib) * dl;
        },
        // 16 B of 4-bit scale/min pairs, 64 B of 2-bit quants, f16 d, f16 dmin.
        // Sixteen sub-blocks of 16, indexed exactly as q3_k's.
        .q2_k => {
            const blk = base + (idx >> 8) * 84;
            const j = idx & 255;
            const q = (e.byte(.a, blk + 16 + (j >> 7) * 32 + (j & 31)) >> @intCast(((j >> 5) & 3) * 2)) & 3;
            const sc = e.byte(.a, blk + (j >> 7) * 8 + ((j >> 5) & 3) * 2 + ((j & 31) >> 4));
            const dl = e.f16At(.a, blk + 80) * @as(f32, @floatFromInt(sc & 15)) * jitter(e, blk, salt_d);
            const ml = e.f16At(.a, blk + 82) * @as(f32, @floatFromInt(sc >> 4)) * jitter(e, blk, salt_dmin);
            return dl * @as(f32, @floatFromInt(q)) - ml;
        },
        // 32 B hmask, 64 B of 2-bit quants, 12 B scales, f16 d. Sixteen sub-blocks
        // of 16, and the high bit is INVERTED: a clear hmask bit subtracts 4.
        .q3_k => {
            const blk = base + (idx >> 8) * 110;
            const j = idx & 255;
            const half = j >> 7; // which 32-byte half of qs
            const sub = (j >> 5) & 3; // shift within the byte
            const l = j & 31;
            const q = (e.byte(.a, blk + 32 + half * 32 + l) >> @intCast(sub * 2)) & 3;
            // One hmask bit per element, indexed by l with the bit selecting the
            // (half, sub) pair, so it runs 0..7 across the super-block.
            const h = (e.byte(.a, blk + l) >> @intCast(half * 4 + sub)) & 1;
            const sc = scaleK3(e, blk + 96, half * 8 + sub * 2 + (l >> 4));
            const dl = e.f16At(.a, blk + 108) * @as(f32, @floatFromInt(@as(i32, @intCast(sc)) - 32));
            return dl * @as(f32, @floatFromInt(@as(i32, @intCast(q)) - @as(i32, if (h != 0) 0 else 4)));
        },
        // f16 d then eight u32 PAIRS, one pair per 32 elements: the first holds four
        // grid indices, the second four 7-bit sign indices and a 4-bit scale on top.
        .iq2_xxs => {
            const blk = base + (idx >> 8) * 66;
            const j = idx & 255;
            const qb = blk + 2 + (j >> 5) * 8;
            const aux = u32At2(e, qb + 4);
            const db = e.f16At(.a, blk) * (0.5 + @as(f32, @floatFromInt(aux >> 28))) * 0.25;
            const l = (j >> 3) & 3;
            const signs = ksigns(e, tbl, (aux >> @intCast(7 * l)) & 127);
            const gi = e.byte(.a, qb + l);
            return db * gridValue(e, tbl, grid.iq2xxs_grid_off, 8, gi, j & 7, signs);
        },
        // Each u16 carries a 9-bit grid index and a 7-bit sign index; the scales are
        // explicit, one NIBBLE per 16 elements, so a pair of groups shares one.
        .iq2_xs => {
            const blk = base + (idx >> 8) * 74;
            const j = idx & 255;
            const l = (j >> 3) & 3;
            const q = e.u16At(.a, blk + 2 + ((j >> 5) * 4 + l) * 2);
            const nib = (e.byte(.a, blk + 66 + (j >> 5)) >> @intCast((l >> 1) * 4)) & 15;
            const db = e.f16At(.a, blk) * (0.5 + @as(f32, @floatFromInt(nib))) * 0.25;
            return db * gridValue(e, tbl, grid.iq2xs_grid_off, 8, q & 511, j & 7, ksigns(e, tbl, q >> 9));
        },
        // 64 index bytes then 32 B of iq2_xxs-shaped scale/sign words. A grid entry
        // is four values, so a group of 8 takes two indices and one sign byte.
        .iq3_xxs => {
            const blk = base + (idx >> 8) * 98;
            const j = idx & 255;
            const aux = u32At2(e, blk + 66 + (j >> 5) * 4);
            const db = e.f16At(.a, blk) * (0.5 + @as(f32, @floatFromInt(aux >> 28))) * 0.5;
            const l = (j >> 3) & 3;
            const signs = ksigns(e, tbl, (aux >> @intCast(7 * l)) & 127);
            const gi = e.byte(.a, blk + 2 + (j >> 5) * 8 + 2 * l + ((j & 7) >> 2));
            return db * gridValue(e, tbl, grid.iq3xxs_grid_off, 4, gi, j & 7, signs);
        },
        // iq3_xxs's grid widened to 512 by a 9th index bit held in qh, with the
        // signs stored plainly and the scale an odd integer, not a half-step.
        .iq3_s => {
            const blk = base + (idx >> 8) * 110;
            const j = idx & 255;
            const h = j >> 5; // 32-element half-block, 0..7
            const l = (j >> 3) & 3;
            const qi = 2 * l + ((j & 7) >> 2);
            const nib = (e.byte(.a, blk + 106 + (h >> 1)) >> @intCast((h & 1) * 4)) & 15;
            const db = e.f16At(.a, blk) * @as(f32, @floatFromInt(1 + 2 * nib));
            const hi = (e.byte(.a, blk + 66 + h) >> @intCast(qi)) & 1;
            const gi = e.byte(.a, blk + 2 + h * 8 + qi) | (hi << 8);
            const signs = e.byte(.a, blk + 74 + h * 4 + l);
            return db * gridValue(e, tbl, grid.iq3s_grid_off, 4, gi, j & 7, signs);
        },
        .q4_k, .q5_k => {
            const bb: u32 = if (fmt == .q4_k) 144 else 176;
            const blk = base + (idx >> 8) * bb;
            const j = idx & 255;
            const is = j >> 5;
            const sm = scaleMinK4(e, blk + 4, is);
            const d = e.f16At(.a, blk) * @as(f32, @floatFromInt(sm[0])) * jitter(e, blk, salt_d);
            const m = e.f16At(.a, blk + 2) * @as(f32, @floatFromInt(sm[1])) * jitter(e, blk, salt_dmin);
            const qs_off: u32 = if (fmt == .q4_k) 16 else 48;
            const qs = e.byte(.a, blk + qs_off + ((j >> 6) << 5) + (j & 31));
            var q = (qs >> @intCast(((j >> 5) & 1) * 4)) & 15;
            if (fmt == .q5_k) {
                const qh = e.byte(.a, blk + 16 + (j & 31));
                q += ((qh >> @intCast((j >> 5) & 7)) & 1) << 4;
            }
            return @as(f32, @floatFromInt(q)) * d - m;
        },
        .q6_k => {
            const blk = base + (idx >> 8) * 210;
            const j = idx & 255;
            const sc: i32 = @as(i8, @bitCast(@as(u8, @truncate(e.byte(.a, blk + 192 + (j >> 4))))));
            const d = e.f16At(.a, blk + 208) * @as(f32, @floatFromInt(sc));
            const l = j & 31;
            const half = j >> 7;
            const ql = e.byte(.a, blk + half * 64 + ((j >> 5) & 1) * 32 + l);
            const qh = e.byte(.a, blk + 128 + half * 32 + l);
            const lo = (ql >> @intCast(((j >> 6) & 1) * 4)) & 15;
            const hi = (qh >> @intCast(((j >> 5) & 3) * 2)) & 3;
            return d * @as(f32, @floatFromInt(@as(i32, @intCast(lo | (hi << 4))) - 32));
        },
    }
}

inline fn dequant(e: Env, comptime fmt: Fmt, comptime out: Out) void {
    const w = e.gid();
    const e0 = w * 2;
    if (e0 >= e.u(0)) return;
    e.stW(.b, w, pack16(out, value(e, fmt, .c, 0, e0), value(e, fmt, .c, 0, e0 + 1)));
}
// ---- fused GEMV -------------------------------------------------------------
//
// `value` re-reads a block's scale, its high bits and the codebook for EVERY
// element, which costs a dequant nothing (it is one pass over the weight, and the
// re-reads hit L1) but costs a GEMV everything. So the GEMV decodes a GROUP at a
// time with those reads hoisted and takes the quants and codebook entries as
// WORDS.
//
// ⚠️ **The group is EIGHT elements, and wider is worse.** These kernels are bound
// by memory TRANSACTIONS, not by bandwidth and not by load instructions: at eight
// a whole 32-lane subgroup sits inside one 256-element super-block and a load
// touches one cache line, where at 32 it straddles four and each load costs four
// transactions. Measured: 32-element groups issue 1.4x FEWER loads and run 1.6x
// slower. Eight is also the natural unit of all four codebook formats, being one
// sign byte's reach.
//
// `group` is the ONE decoder, shared by the f32 and the int8 dot below, so a
// format is written once whichever activation a backend can stage. Its arithmetic
// is `value`'s, and the device tests score both against ggml, which is what keeps
// the two from drifting.

/// Elements one lane decodes in one go. See the transaction note above.
const group_elems: u32 = 8;

/// One group decoded: eight signed int8 codes packed four per word, plus the
/// affine scale they take. `value(i) == d * code(i) - m`. `m` is nonzero only for the
/// `hasMin` formats, and q4_1 / q5_1 ADD their min, so theirs is stored negated; for
/// every other format the code carries the sign.
const Group = struct {
    w: [2]u32,
    d: f32,
    m: f32,
};

/// Whether a format's value has a min term, so the dots have to carry the
/// activation's own sum. Skipped entirely for the rest.
inline fn hasMin(comptime fmt: Fmt) bool {
    return fmt == .q2_k or fmt == .q4_k or fmt == .q5_k or fmt == .q4_1 or fmt == .q5_1;
}

/// Word `half` of codebook entry `gi`. Every table is 4-aligned and its entries
/// are 4 or 8 bytes, so four values arrive in one load.
inline fn gridWord(e: Env, comptime tbl: Slot, comptime off: u32, comptime words: u32, gi: u32, half: u32) u32 {
    comptime {
        if (off % 4 != 0) @compileError("codebook table must be 4-aligned");
    }
    return e.ldW(tbl, (off >> 2) + gi * words + half);
}

/// Four codebook values with the sign bits `bits` applied, as packed signed bytes.
inline fn applySigns(g: u32, bits: u32) u32 {
    const mask = k.byteMask(bits);
    return k.subBytes(g ^ mask, mask);
}

/// A group's eight signed values: BOTH gathers issued before either one's sign
/// math, so the two scattered table reads overlap. They are the kernel's only
/// divergent loads and its longest latency, so letting the arithmetic sit between
/// them instead costs more than the arithmetic does.
inline fn signedPair(e: Env, comptime tbl: Slot, comptime off: u32, comptime words: u32, g0: u32, g1: u32, h0: u32, h1: u32, signs: u32) [2]u32 {
    const a0 = gridWord(e, tbl, off, words, g0, h0);
    const a1 = gridWord(e, tbl, off, words, g1, h1);
    return .{ applySigns(a0, signs & 15), applySigns(a1, signs >> 4) };
}

/// Group `g` (elements `g * 8 ..`) of the weight whose bytes start at `base`.
inline fn group(e: Env, comptime fmt: Fmt, comptime tbl: Slot, base: u32, g: u32) Group {
    var r: Group = .{ .w = .{ 0, 0 }, .d = 0, .m = 0 };
    // Block index and the group's first element within it. Every block size here
    // is a power of two multiple of the group, so both are shifts.
    const per_block = blockElems(fmt) / group_elems;
    const sb = g / per_block;
    const j = (g % per_block) * group_elems;
    switch (fmt) {
        // Sixteen sub-blocks of 16; a group sits inside one. The 84-byte stride is
        // 4-aligned, so its eight quant bytes are two whole words.
        .q2_k => {
            const blk = base + sb * 84;
            const half = j >> 7;
            const shift: u5 = @intCast(((j >> 5) & 3) * 2);
            const sc = e.byte(.a, blk + half * 8 + ((j >> 5) & 3) * 2 + ((j & 31) >> 4));
            r.d = e.f16At(.a, blk + 80) * @as(f32, @floatFromInt(sc & 15));
            r.m = e.f16At(.a, blk + 82) * @as(f32, @floatFromInt(sc >> 4));
            const qw = (blk + 16 + half * 32 + (j & 31)) >> 2;
            inline for (0..2) |i| r.w[i] = (e.ldW(.a, qw + @as(u32, @intCast(i))) >> shift) & 0x03030303;
        },
        // Eight sub-blocks of 32, each with a 6-bit scale and min packed across
        // twelve bytes. The 144-byte stride is 16-aligned, so a group's eight
        // nibble bytes are two whole words.
        //
        // This format already has a hand-written kernel on both backends; the dual
        // arm exists so the two approaches can be compared on ONE weight
        // (`TP_DUAL_DECODE`, and `vk-gemv-bench`). Nothing routes here by default.
        .q4_k => {
            const blk = base + sb * 144;
            const is = j >> 5;
            const sm = scaleMinK4(e, blk + 4, is);
            r.d = e.f16At(.a, blk) * @as(f32, @floatFromInt(sm[0]));
            r.m = e.f16At(.a, blk + 2) * @as(f32, @floatFromInt(sm[1]));
            const shift: u5 = @intCast((is & 1) * 4);
            const qw = (blk + 16 + ((j >> 6) << 5) + (j & 31)) >> 2;
            inline for (0..2) |i| r.w[i] = (e.ldW(.a, qw + @as(u32, @intCast(i))) >> shift) & 0x0F0F0F0F;
        },
        // Same mapping, but the code is 2 bits MINUS 4 unless the high-bit mask
        // says otherwise, which folds into a signed code and needs no `m`. The
        // 110-byte stride is only 2-aligned, so quants and mask come in pairs.
        .q3_k => {
            const blk = base + sb * 110;
            const half = j >> 7;
            const sub = (j >> 5) & 3;
            const shift: u5 = @intCast(sub * 2);
            const hshift: u5 = @intCast(half * 4 + sub);
            const lo = j & 31;
            const sc = scaleK3(e, blk + 96, half * 8 + sub * 2 + (lo >> 4));
            r.d = e.f16At(.a, blk + 108) * @as(f32, @floatFromInt(@as(i32, @intCast(sc)) - 32));
            inline for (0..2) |i_| {
                const i: u32 = @intCast(i_);
                const q = (u32At2(e, blk + 32 + half * 32 + lo + i * 4) >> shift) & 0x03030303;
                const h = (u32At2(e, blk + lo + i * 4) >> hshift) & 0x01010101;
                r.w[i_] = k.subBytes(q + (h << 2), 0x04040404);
            }
        },
        // One grid entry of eight values, one sign index and one scale out of the
        // u32 that four groups share.
        .iq2_xxs => {
            const blk = base + sb * 66;
            const qb = blk + 2 + (j >> 5) * 8;
            const aux = u32At2(e, qb + 4);
            const l = (j >> 3) & 3;
            r.d = e.f16At(.a, blk) * (0.5 + @as(f32, @floatFromInt(aux >> 28))) * 0.25;
            const gi = e.byte(.a, qb + l);
            const signs = ksigns(e, tbl, (aux >> @intCast(7 * l)) & 127);
            r.w = signedPair(e, tbl, grid.iq2xxs_grid_off, 2, gi, gi, 0, 1, signs);
        },
        // The scale is explicit here, one nibble per 16 elements, and the u16
        // carries a 9-bit grid index and a 7-bit sign index.
        .iq2_xs => {
            const blk = base + sb * 74;
            const l = (j >> 3) & 3;
            const q = e.u16At(.a, blk + 2 + ((j >> 5) * 4 + l) * 2);
            const nib = (e.byte(.a, blk + 66 + (j >> 5)) >> @intCast((l >> 1) * 4)) & 15;
            r.d = e.f16At(.a, blk) * (0.5 + @as(f32, @floatFromInt(nib))) * 0.25;
            const signs = ksigns(e, tbl, q >> 9);
            r.w = signedPair(e, tbl, grid.iq2xs_grid_off, 2, q & 511, q & 511, 0, 1, signs);
        },
        // An iq3 grid entry is FOUR values, so a group takes two indices, which
        // sit side by side and arrive as one u16.
        .iq3_xxs => {
            const blk = base + sb * 98;
            const l = (j >> 3) & 3;
            const aux = u32At2(e, blk + 66 + (j >> 5) * 4);
            r.d = e.f16At(.a, blk) * (0.5 + @as(f32, @floatFromInt(aux >> 28))) * 0.5;
            const gp = e.u16At(.a, blk + 2 + (j >> 5) * 8 + 2 * l);
            const signs = ksigns(e, tbl, (aux >> @intCast(7 * l)) & 127);
            r.w = signedPair(e, tbl, grid.iq3xxs_grid_off, 1, gp & 255, gp >> 8, 0, 0, signs);
        },
        // iq3_xxs's grid widened to 512 by a 9th bit out of qh, with the signs
        // stored plainly and the scale an odd integer rather than a half-step.
        .iq3_s => {
            const blk = base + sb * 110;
            const h = j >> 5;
            const l = (j >> 3) & 3;
            const nib = (e.byte(.a, blk + 106 + (h >> 1)) >> @intCast((h & 1) * 4)) & 15;
            r.d = e.f16At(.a, blk) * @as(f32, @floatFromInt(1 + 2 * nib));
            const qh = e.byte(.a, blk + 66 + h);
            const gp = e.u16At(.a, blk + 2 + h * 8 + 2 * l);
            const signs = e.byte(.a, blk + 74 + h * 4 + l);
            r.w = signedPair(
                e,
                tbl,
                grid.iq3s_grid_off,
                1,
                (gp & 255) | (((qh >> @intCast(2 * l)) & 1) << 8),
                (gp >> 8) | (((qh >> @intCast(2 * l + 1)) & 1) << 8),
                0,
                0,
                signs,
            );
        },
        // --- the formats that ALSO have a hand-written kernel ------------------
        //
        // These exist so the dual body can be compared against, and on Vulkan
        // replace, the per-backend kernels. `vk-gemv-bench` and `TP_DUAL_DECODE`
        // are how; BACKEND.md carries the verdicts.

        // 32 elements, already signed bytes: the only decode is the block scale.
        // The 34-byte stride is 2-aligned, so the codes come as u16 pairs.
        .q8_0 => {
            const blk = base + sb * 34;
            r.d = e.f16At(.a, blk);
            inline for (0..2) |i| r.w[i] = u32At2(e, blk + 2 + j + @as(u32, @intCast(i)) * 4);
        },
        // 32 elements as 16 nibble bytes, the LOW nibbles first: elements 0..15
        // are the low half of bytes 0..15 and 16..31 the high half, which is not
        // the layout q4_k uses. Code is the nibble less 8.
        .q4_0 => {
            const blk = base + sb * 18;
            r.d = e.f16At(.a, blk);
            const shift: u5 = if (j < 16) 0 else 4;
            inline for (0..2) |i| {
                const w = u32At2(e, blk + 2 + (j & 15) + @as(u32, @intCast(i)) * 4);
                r.w[i] = k.subBytes((w >> shift) & 0x0F0F0F0F, 0x08080808);
            }
        },
        // q4_0's nibbles with an added min (q4_1), a 5th bit out of qh (q5_0), or both
        // (q5_1). Element j's 5th bit is bit j of qh, so a group's eight are one byte.
        // Only q4_1's and q5_1's strides are 4-aligned, hence the u16 pairs throughout.
        .q4_1, .q5_0, .q5_1 => {
            const blk = base + sb * blockBytes(fmt);
            const has_m = fmt != .q5_0;
            const qs = blk + @as(u32, switch (fmt) {
                .q4_1 => 4,
                .q5_0 => 6,
                else => 8,
            });
            r.d = e.f16At(.a, blk);
            if (has_m) r.m = -e.f16At(.a, blk + 2);
            const shift: u5 = if (j < 16) 0 else 4;
            const hb = if (fmt == .q4_1) 0 else e.byte(.a, blk + @as(u32, if (has_m) 4 else 2) + (j >> 3));
            inline for (0..2) |i| {
                var c = (u32At2(e, qs + (j & 15) + @as(u32, @intCast(i)) * 4) >> shift) & 0x0F0F0F0F;
                if (fmt != .q4_1) c |= k.byteMask((hb >> @intCast(i * 4)) & 15) & 0x10101010;
                r.w[i] = if (has_m) c else k.subBytes(c, 0x10101010);
            }
        },
        // q4_0's layout over a non-linear codebook, so the nibble is an INDEX and
        // reading it as a signed value is finite, plausible and wrong.
        .iq4_nl => {
            const blk = base + sb * 18;
            r.d = e.f16At(.a, blk);
            const shift: u5 = if (j < 16) 0 else 4;
            inline for (0..2) |i| {
                const w = u32At2(e, blk + 2 + (j & 15) + @as(u32, @intCast(i)) * 4);
                r.w[i] = iq4Codes(e, tbl, (w >> shift) & 0x0F0F0F0F);
            }
        },
        // The same codebook over a k-quant super-block, with a 6-bit sub-block
        // scale split across scales_h and scales_l and biased by -32. Its
        // 136-byte stride IS 4-aligned, so the nibbles are whole words.
        .iq4_xs => {
            const blk = base + sb * 136;
            const ib = j >> 5;
            const ls_l = (e.byte(.a, blk + 4 + (ib >> 1)) >> @intCast((ib & 1) * 4)) & 15;
            const ls_h = (e.u16At(.a, blk + 2) >> @intCast(2 * ib)) & 3;
            r.d = e.f16At(.a, blk) * @as(f32, @floatFromInt(@as(i32, @intCast(ls_l | (ls_h << 4))) - 32));
            const shift: u5 = if (j & 16 == 0) 0 else 4;
            const qw = (blk + 8 + (ib << 4) + (j & 15)) >> 2;
            inline for (0..2) |i| r.w[i] = iq4Codes(e, tbl, (e.ldW(.a, qw + @as(u32, @intCast(i))) >> shift) & 0x0F0F0F0F);
        },
        // q4_k plus a 5th bit per element out of qh, so the code is 0..31.
        .q5_k => {
            const blk = base + sb * 176;
            const is = j >> 5;
            const sm = scaleMinK4(e, blk + 4, is);
            r.d = e.f16At(.a, blk) * @as(f32, @floatFromInt(sm[0]));
            r.m = e.f16At(.a, blk + 2) * @as(f32, @floatFromInt(sm[1]));
            const shift: u5 = @intCast((is & 1) * 4);
            const hbit: u5 = @intCast(is & 7);
            const qw = (blk + 48 + ((j >> 6) << 5) + (j & 31)) >> 2;
            const hw = (blk + 16 + (j & 31)) >> 2;
            inline for (0..2) |i| {
                const lo = (e.ldW(.a, qw + @as(u32, @intCast(i))) >> shift) & 0x0F0F0F0F;
                const hi = (e.ldW(.a, hw + @as(u32, @intCast(i))) >> hbit) & 0x01010101;
                r.w[i] = lo | (hi << 4);
            }
        },
        // Sixteen sub-blocks of 16 with a SIGNED 8-bit scale each; the code is a
        // 4-bit low half plus a 2-bit high half, biased by -32. The 210-byte
        // stride is 2-aligned, so both halves come as u16 pairs.
        .q6_k => {
            const blk = base + sb * 210;
            const sc = k.sext8(e.byte(.a, blk + 192 + (j >> 4)));
            r.d = e.f16At(.a, blk + 208) * @as(f32, @floatFromInt(sc));
            const half = j >> 7;
            const lshift: u5 = @intCast(((j >> 6) & 1) * 4);
            const hshift: u5 = @intCast(((j >> 5) & 3) * 2);
            const lbase = blk + half * 64 + ((j >> 5) & 1) * 32 + (j & 31);
            const hbase = blk + 128 + half * 32 + (j & 31);
            inline for (0..2) |i| {
                const o: u32 = @as(u32, @intCast(i)) * 4;
                const lo = (u32At2(e, lbase + o) >> lshift) & 0x0F0F0F0F;
                const hi = (u32At2(e, hbase + o) >> hshift) & 0x03030303;
                r.w[i] = k.subBytes(lo | (hi << 4), 0x20202020);
            }
        },
        // One bit per weight: the code is the SIGN, and a group's eight bits are
        // one byte. Two loads for eight elements, the cheapest decode here.
        .q1_0 => {
            const blk = base + sb * 18;
            r.d = e.f16At(.a, blk);
            const bits = e.byte(.a, blk + 2 + (j >> 3));
            inline for (0..2) |i| {
                const m = k.byteMask((bits >> @intCast(@as(u32, @intCast(i)) * 4)) & 15);
                r.w[i] = k.subBytes((m & 0x01010101) << 1, 0x01010101);
            }
        },
        // 2-bit codes, four per byte, LSB first; the set is {-1, 0, +1, +2} * d,
        // NOT centred on zero. A group is exactly two bytes, and the shifts lay
        // one byte's four codes into four byte lanes.
        .q2_0_g64, .q2_0_g128 => {
            const qk: u32 = if (fmt == .q2_0_g64) 64 else 128;
            const blk = base + sb * (2 + qk / 4);
            r.d = e.f16At(.a, blk);
            inline for (0..2) |i| {
                const b = e.byte(.a, blk + 2 + (j >> 2) + @as(u32, @intCast(i)));
                const codes = (b | (b << 6) | (b << 12) | (b << 18)) & 0x03030303;
                r.w[i] = k.subBytes(codes, 0x01010101);
            }
        },
        else => @compileError("no grouped decode for " ++ @tagName(fmt)),
    }
    const off = base + sb * blockBytes(fmt);
    r.d *= jitter(e, off, salt_d);
    if (comptime hasMin(fmt)) r.m *= jitter(e, off, salt_dmin);
    return r;
}

/// The same dot against the q8_1 activation in slot b, four products per
/// instruction. The layout is the one `quantize_q8_1` writes per row, from word `seg`:
/// `d[nblk]` f32, then one int8 per element, then a per-block sum this does not read
/// (it needs the sum over a GROUP, which the codes give directly).
///
/// Four groups share a q8_1 block, hence its scale.
inline fn dotQ8(e: Env, comptime fmt: Fmt, comptime dot: Dot, gr: Group, g: u32, nblk: u32, seg: u32) f32 {
    const x0 = seg + nblk + g * 2;
    const xa = e.ldW(.b, x0);
    const xb = e.ldW(.b, x0 + 1);
    const d4 = if (dot == .sdot) k.sdot4 else k.dp4a;
    var acc = d4(gr.w[1], xb, d4(gr.w[0], xa, 0));
    var r = gr.d * @as(f32, @floatFromInt(acc));
    if (comptime hasMin(fmt)) {
        acc = d4(0x01010101, xb, d4(0x01010101, xa, 0));
        r -= gr.m * @as(f32, @floatFromInt(acc));
    }
    return r * e.ld(.b, seg + (g >> 2));
}

/// `dotQ8` over a 16-element `unit` (q4_k, q5_k, q6_k), which sits inside one q8_1
/// block: its scales are decoded once for 16 elements instead of once for 8.
inline fn dotQ8UnitVals(comptime fmt: Fmt, comptime dot: Dot, un: Unit, xw: [4]u32, xscale: f32) f32 {
    const d4 = if (dot == .sdot) k.sdot4 else k.dp4a;
    var acc: i32 = 0;
    inline for (0..4) |i| acc = d4(un.w[i], xw[i], acc);
    var r = un.d * @as(f32, @floatFromInt(acc));
    if (comptime hasMin(fmt)) {
        var sx: i32 = 0;
        inline for (0..4) |i| sx = d4(0x01010101, xw[i], sx);
        r -= un.m * @as(f32, @floatFromInt(sx));
    }
    return r * xscale;
}

inline fn dotQ8Unit(e: Env, comptime fmt: Fmt, comptime dot: Dot, un: Unit, u: u32, nblk: u32, seg: u32) f32 {
    const x0 = seg + nblk + u * 4;
    // A k-quant row is a multiple of 256 wide, so `nblk` is a multiple of 8 and
    // `seg` a multiple of 8*10: x0 is 16-byte aligned and one vector load suffices.
    const xw = e.ld4W(.b, x0);
    return dotQ8UnitVals(fmt, dot, un, xw, e.ld(.b, seg + (u >> 1)));
}

/// The sdot k-quant one-row decode: one row per subgroup, lanes striding units.
/// A row's accumulation order is `gemvQ8N`'s one-row order, so it is bit-identical.
inline fn gemvQ8Solo(e: Env, comptime fmt: Fmt, comptime jit: bool) void {
    const rows = e.u(0);
    const cols = e.u(1);
    const units = cols / 16;
    const nblk = cols >> 5;
    const row_bytes = (cols / blockElems(fmt)) * blockBytes(fmt);
    const lane = e.sgLane();
    const lanes = e.sgSize();
    var row = k.sgGlobal(e);
    const step = k.sgTotal(e);
    while (row < rows) : (row += step) {
        const base = row * row_bytes;
        var acc: f32 = 0;
        var g = lane;
        while (g < units) : (g += lanes) {
            const xw = e.ld4W(.b, nblk + g * 4);
            const xs = e.ld(.b, g >> 1);
            acc += dotQ8UnitVals(fmt, .sdot, unit(e, fmt, base, g, jit), xw, xs);
        }
        const total = k.sgSum(acc);
        if (lane == 0) e.st(.c, e.u(2) + row, total * e.f(0));
    }
}

/// Whether a q8 GEMV walks 16-element units: the `OpSDot` k-quants. The `_q8` twins
/// keep 8-element groups, which is what CUDA's dual decode runs.
inline fn q8Units(comptime fmt: Fmt, comptime dot: Dot) bool {
    return dot == .sdot and unitElems(fmt) == 16;
}

/// A decode activation as the q8_1 blocks the q8 GEMVs read: x (f32, a) to `d[nblk]`
/// f32, then one int8 per element, then `s[nblk]` = Σq, in b, each row in its own such
/// segment of `nblk * 10` words. llama.cpp's quantize_q8_1: d = amax / 127, q =
/// round-half-even(x * 127 / amax). One thread per 32-element block; u0 = blocks in
/// all, u1 = blocks a row (0: one row).
pub inline fn quantizeQ81(e: Env) void {
    const all = k.elem(e) orelse return;
    const nblk = if (e.u(1) == 0) e.u(0) else e.u(1);
    const seg = (all / nblk) * nblk * 10;
    const blk = all % nblk;
    var v: [32]f32 = undefined;
    var amax: f32 = 0;
    inline for (0..8) |wi| {
        const q = e.ld4(.a, all * 32 + @as(u32, @intCast(wi * 4)));
        inline for (0..4) |j| {
            const x = q[j];
            v[wi * 4 + j] = x;
            amax = @max(amax, @abs(x));
        }
    }
    const id: f32 = if (amax != 0) 127.0 / amax else 0;
    var sum: i32 = 0;
    inline for (0..8) |w_| {
        var word: u32 = 0;
        inline for (0..4) |j_| {
            const q = roundHalfEven(v[w_ * 4 + j_] * id);
            sum += q;
            word |= (@as(u32, @bitCast(q)) & 0xFF) << @intCast(8 * j_);
        }
        e.stW(.b, seg + nblk + blk * 8 + @as(u32, @intCast(w_)), word);
    }
    e.st(.b, seg + blk, amax / 127.0);
    e.st(.b, seg + nblk * 9 + blk, @floatFromInt(sum));
}

/// Elements a lane decodes at once in the f32 GEMVs: a group, or for the k-quants two,
/// which share one scale decode and one load of `d` (their scales cover 16 or 32).
inline fn unitElems(comptime fmt: Fmt) u32 {
    return if (fmt == .q4_k or fmt == .q5_k or fmt == .q6_k) 16 else group_elems;
}

const Unit = struct { w: [4]u32, d: f32, m: f32 };

/// The low byte of `b` as a signed int8, as f32, through the exponent: 2^23 plus the
/// biased byte, less 2^23 + 128. Exact for every int8, so equal to the conversion, which
/// NVIDIA's SPIR-V compiler issues at a fraction of the FMA rate.
inline fn i8f(b: u32) f32 {
    return @as(f32, @bitCast(0x4B000000 | ((b & 0xFF) ^ 0x80))) - 8388736.0;
}

inline fn scaleMinK4W(w1: u32, w2: u32, w3: u32, is: u32) [2]u32 {
    const sh: u5 = @intCast((is & 3) * 8);
    const a = (w1 >> sh) & 0xFF;
    const b = (w2 >> sh) & 0xFF;
    const c = (w3 >> sh) & 0xFF;
    const m: u32 = 0 -% @as(u32, @intFromBool(is < 4));
    // Branchless: the lower and upper halves of a warp hold different `is`, so a
    // branch here would serialize them.
    const sc_lo = a & 63;
    const sc_hi = (c & 15) | ((a >> 6) << 4);
    const mn_lo = b & 63;
    const mn_hi = (c >> 4) | ((b >> 6) << 4);
    return .{ (sc_lo & m) | (sc_hi & ~m), (mn_lo & m) | (mn_hi & ~m) };
}

/// Sixteen bytes at an even byte address, as four little-endian u32 words. Reads the
/// five aligned words that span it and shifts for the 2-byte alignment (q6_k's
/// 210-byte blocks are only 2-aligned).
inline fn load16At2(e: Env, addr: u32) [4]u32 {
    const w0 = addr >> 2;
    const m: u32 = 0 -% @as(u32, @intFromBool((addr & 2) != 0));
    var a: [5]u32 = undefined;
    inline for (0..5) |i| a[i] = e.ldW(.a, w0 + @as(u32, @intCast(i)));
    var out: [4]u32 = undefined;
    inline for (0..4) |i| {
        const comb = (a[i] >> 16) | (a[i + 1] << 16);
        out[i] = (a[i] & ~m) | (comb & m);
    }
    return out;
}

/// Unit `u` of the weight whose bytes start at `base`. `jit` gates weight-noise
/// scaling at comptime so the no-noise decode carries no hash code at all.
inline fn unit(e: Env, comptime fmt: Fmt, base: u32, u: u32, comptime jit: bool) Unit {
    if (fmt == .q6_k) {
        const blk = base + (u >> 4) * 210;
        const j = (u & 15) * 16;
        var r: Unit = .{ .w = undefined, .d = 0, .m = 0 };
        r.d = e.f16At(.a, blk + 208) * @as(f32, @floatFromInt(k.sext8(e.byte(.a, blk + 192 + (j >> 4)))));
        if (comptime jit) r.d *= jitterSig(e, blk, salt_d, e.f(1));
        const half = j >> 7;
        const lshift: u5 = @intCast(((j >> 6) & 1) * 4);
        const hshift: u5 = @intCast(((j >> 5) & 3) * 2);
        const lbase = blk + half * 64 + ((j >> 5) & 1) * 32 + (j & 31);
        const hbase = blk + 128 + half * 32 + (j & 31);
        const ql = load16At2(e, lbase);
        const qh = load16At2(e, hbase);
        inline for (0..4) |i| {
            const lo = (ql[i] >> lshift) & 0x0F0F0F0F;
            const hi = (qh[i] >> hshift) & 0x03030303;
            r.w[i] = k.subBytes(lo | (hi << 4), 0x20202020);
        }
        return r;
    }
    if (fmt != .q4_k and fmt != .q5_k) {
        const g = group(e, fmt, .d, base, u);
        return .{ .w = .{ g.w[0], g.w[1], 0, 0 }, .d = g.d, .m = g.m };
    }
    // q4_k and q5_k: d and dmin share the block's first word, q5_k's fifth bits follow.
    const q5 = fmt == .q5_k;
    const blk = base + (u >> 4) * @as(u32, if (q5) 176 else 144);
    const j = (u & 15) * 16;
    const is = j >> 5;
    // Both block strides are multiples of 16, so the 16-byte header+scales and the
    // 16-byte qs run are 16-byte aligned: each is a single vector load.
    const hdr = e.ld4W(.a, blk >> 2);
    const sm = scaleMinK4W(hdr[1], hdr[2], hdr[3], is);
    const dm = hdr[0];
    var r: Unit = .{ .w = undefined, .d = 0, .m = 0 };
    r.d = @as(f32, @floatCast(@as(f16, @bitCast(@as(u16, @truncate(dm)))))) * @as(f32, @floatFromInt(sm[0]));
    r.m = @as(f32, @floatCast(@as(f16, @bitCast(@as(u16, @truncate(dm >> 16)))))) * @as(f32, @floatFromInt(sm[1]));
    if (comptime jit) {
        const sig = e.f(1);
        r.d *= jitterSig(e, blk, salt_d, sig);
        r.m *= jitterSig(e, blk, salt_dmin, sig);
    }
    const shift: u5 = @intCast((is & 1) * 4);
    const qw = (blk + @as(u32, if (q5) 48 else 16) + ((j >> 6) << 5) + (j & 31)) >> 2;
    const qs_w = e.ld4W(.a, qw);
    if (q5) {
        const hw = (blk + 16 + (j & 31)) >> 2;
        const qh_w = e.ld4W(.a, hw);
        inline for (0..4) |i| {
            const lo = (qs_w[i] >> shift) & 0x0F0F0F0F;
            r.w[i] = lo | (((qh_w[i] >> @intCast(is & 7)) & 0x01010101) << 4);
        }
    } else inline for (0..4) |i| {
        r.w[i] = (qs_w[i] >> shift) & 0x0F0F0F0F;
    }
    return r;
}

/// A unit's activation: `unitElems` floats from x0 in slot b.
inline fn unitX(e: Env, comptime fmt: Fmt, x0: u32) [unitElems(fmt) / 4][4]f32 {
    var xs: [unitElems(fmt) / 4][4]f32 = undefined;
    inline for (0..unitElems(fmt) / 4) |wi| xs[wi] = e.ld4(.b, x0 + @as(u32, @intCast(wi)) * 4);
    return xs;
}

/// `dot(unit, x)` against its loaded activation.
inline fn unitDotX(comptime fmt: Fmt, un: Unit, xs: [unitElems(fmt) / 4][4]f32) f32 {
    var acc: f32 = 0;
    var sx: f32 = 0;
    inline for (0..unitElems(fmt) / 4) |wi| {
        inline for (0..4) |bi| {
            acc += i8f(un.w[wi] >> @intCast(bi * 8)) * xs[wi][bi];
            if (comptime hasMin(fmt)) sx += xs[wi][bi];
        }
    }
    return if (comptime hasMin(fmt)) un.d * acc - un.m * sx else un.d * acc;
}

/// From exact primitives (floor and the fraction compare are exact at these
/// magnitudes): GPU compilers fold away the 2^23 magic-add form.
inline fn roundHalfEven(x: f32) i32 {
    const fl = @floor(x);
    const fr = x - fl;
    var q: i32 = @intFromFloat(fl);
    if (fr > 0.5) {
        q += 1;
    } else if (fr == 0.5) {
        q += q & 1;
    }
    return q;
}

/// Fused block-quant GEMV: `y[u2 + row] = f0 * dot(W[row], x)`, one subgroup per
/// row, lanes strided over the row's groups. Slot a is the packed weight, b the
/// activation, c the f32 output, d the codebook tables. u0 = rows, u1 = cols,
/// u2 = the output's row offset (a stepper packs several linears into one buffer).
///
/// `q8` picks the activation: the f32 one straight out of the stepper, or the
/// q8_1 one a prep pass staged. Every weight byte is read once from DRAM either
/// way; the shared reads a group repeats are served by L1.
///
/// `cols` must be a whole number of super-blocks, and `rows * rowBytes` must fit
/// u32.
/// How a q8 GEMV multiplies: `dp4a` (the instruction on PTX, the arithmetic on SPIR-V),
/// or `OpSDot` on SPIR-V.
const Dot = enum { dp4a, sdot };

inline fn gemvQ(e: Env, comptime fmt: Fmt, comptime q8: bool) void {
    return gemvQDot(e, fmt, q8, .dp4a);
}

inline fn gemvQDot(e: Env, comptime fmt: Fmt, comptime q8: bool, comptime dot: Dot) void {
    if (!q8) return gemvQ2(e, fmt);
    const rows = e.u(0);
    const cols = e.u(1);
    const units = cols / (if (comptime q8Units(fmt, dot)) 16 else group_elems);
    const nblk = cols >> 5;
    const row_bytes = (cols / blockElems(fmt)) * blockBytes(fmt);
    const lane = e.sgLane();
    const lanes = e.sgSize();
    var row = k.sgGlobal(e);
    const step = k.sgTotal(e);
    while (row < rows) : (row += step) {
        const base = row * row_bytes;
        var acc: f32 = 0;
        var g = lane;
        while (g < units) : (g += lanes) acc += if (comptime q8Units(fmt, dot))
            dotQ8Unit(e, fmt, dot, unit(e, fmt, base, g, true), g, nblk, 0)
        else
            dotQ8(e, fmt, dot, group(e, fmt, .d, base, g), g, nblk, 0);
        const total = k.sgSum(acc);
        if (lane == 0) e.st(.c, e.u(2) + row, total * e.f(0));
    }
}

/// `gemvQ` over the f32 activation, two rows a subgroup: each lane loads a unit's x
/// once for both, which halves the activation reads that bound it (every format ran at
/// the same element rate). A row's sum runs in the one-row order, unit by unit.
/// The host launches ceil(rows / 2) subgroups.
inline fn gemvQ2(e: Env, comptime fmt: Fmt) void {
    const rows = e.u(0);
    const cols = e.u(1);
    const ue = unitElems(fmt);
    const units = cols / ue;
    const row_bytes = (cols / blockElems(fmt)) * blockBytes(fmt);
    const lane = e.sgLane();
    const lanes = e.sgSize();
    var row = 2 * k.sgGlobal(e);
    const step = 2 * k.sgTotal(e);
    while (row < rows) : (row += step) {
        const pair = row + 1 < rows;
        const base0 = row * row_bytes;
        const base1 = base0 + row_bytes;
        var acc0: f32 = 0;
        var acc1: f32 = 0;
        var g = lane;
        while (g < units) : (g += lanes) {
            const xs = unitX(e, fmt, g * ue);
            acc0 += unitDotX(fmt, unit(e, fmt, base0, g, true), xs);
            if (pair) acc1 += unitDotX(fmt, unit(e, fmt, base1, g, true), xs);
        }
        const t0 = k.sgSum(acc0);
        if (lane == 0) e.st(.c, e.u(2) + row, t0 * e.f(0));
        if (pair) {
            const t1 = k.sgSum(acc1);
            if (lane == 0) e.st(.c, e.u(2) + row + 1, t1 * e.f(0));
        }
    }
}

/// `gemvQ` over up to four activation rows, each weight group decoded once:
/// `y[u2 + t * u4 + row] = f0 * dot(W[row], x[t])` for t < u3, the rows of x `cols`
/// apart. A row's sum runs in `gemvQ`'s order, so it is bit-identical to a one-row
/// launch, which is what lets a speculative verify match decode.
inline fn gemvQN(e: Env, comptime fmt: Fmt) void {
    const rows = e.u(0);
    const cols = e.u(1);
    const n = e.u(3);
    const ue = unitElems(fmt);
    const units = cols / ue;
    const row_bytes = (cols / blockElems(fmt)) * blockBytes(fmt);
    const lane = e.sgLane();
    const lanes = e.sgSize();
    var row = k.sgGlobal(e);
    const step = k.sgTotal(e);
    while (row < rows) : (row += step) {
        const base = row * row_bytes;
        var acc: [4]f32 = @splat(0);
        var g = lane;
        while (g < units) : (g += lanes) {
            const un = unit(e, fmt, base, g, true);
            inline for (0..4) |t| {
                if (t < n) acc[t] += unitDotX(fmt, un, unitX(e, fmt, @as(u32, t) * cols + g * ue));
            }
        }
        inline for (0..4) |t| {
            if (t < n) {
                const total = k.sgSum(acc[t]);
                if (lane == 0) e.st(.c, e.u(2) + @as(u32, t) * e.u(4) + row, total * e.f(0));
            }
        }
    }
}

/// The q8 GEMV over up to four q8_1 activation rows, rows `u5 ..` of the staging (each
/// its own segment): `y[u2 + t * u4 + row] = f0 * dot(W[row], x[u5 + t])` for t < u3.
/// A row's sum runs in the one-row kernel's order, so it is bit-identical to a one-row
/// launch, which is what lets a speculative verify match decode.
inline fn gemvQ8N(e: Env, comptime fmt: Fmt, comptime dot: Dot) void {
    const rows = e.u(0);
    const cols = e.u(1);
    const n = e.u(3);
    const units = cols / (if (comptime q8Units(fmt, dot)) 16 else group_elems);
    const nblk = cols >> 5;
    const seg0 = e.u(5) * nblk * 10;
    const row_bytes = (cols / blockElems(fmt)) * blockBytes(fmt);
    const lane = e.sgLane();
    const lanes = e.sgSize();
    var row = k.sgGlobal(e);
    const step = k.sgTotal(e);
    while (row < rows) : (row += step) {
        const base = row * row_bytes;
        var acc: [4]f32 = @splat(0);
        var g = lane;
        while (g < units) : (g += lanes) {
            if (comptime q8Units(fmt, dot)) {
                const un = unit(e, fmt, base, g, true);
                inline for (0..4) |t| {
                    if (t < n) acc[t] += dotQ8Unit(e, fmt, dot, un, g, nblk, seg0 + @as(u32, t) * nblk * 10);
                }
            } else {
                const gr = group(e, fmt, .d, base, g);
                inline for (0..4) |t| {
                    if (t < n) acc[t] += dotQ8(e, fmt, dot, gr, g, nblk, seg0 + @as(u32, t) * nblk * 10);
                }
            }
        }
        inline for (0..4) |t| {
            if (t < n) {
                const total = k.sgSum(acc[t]);
                if (lane == 0) e.st(.c, e.u(2) + @as(u32, t) * e.u(4) + row, total * e.f(0));
            }
        }
    }
}

/// The `gemv_dual_<fmt>_sdot` entry body, as `.run`: one row, summed in `gemvQ8N`'s
/// order, which `NoContraction` (`spv.withNoContraction`) keeps bit-identical to it.
pub fn GemvQ8Sdot(comptime fmt: Fmt) type {
    return struct {
        pub inline fn run(e: Env) void {
            if (comptime unitElems(fmt) == 16) {
                if (e.f(1) == 0) gemvQ8Solo(e, fmt, false) else gemvQ8Solo(e, fmt, true);
            } else {
                gemvQDot(e, fmt, true, .sdot);
            }
        }
    };
}

/// The `gemv4_dual_<fmt>_sdot` entry body, as `.run`.
pub fn GemvQ8N(comptime fmt: Fmt) type {
    return struct {
        pub inline fn run(e: Env) void {
            gemvQ8N(e, fmt, .sdot);
        }
    };
}

/// The `gemv_dual_<fmt>` (f32) and `gemv_dual_<fmt>_q8` (dp4a) entry bodies, as `.run`.
pub fn Gemv(comptime fmt: Fmt, comptime q8: bool) type {
    return struct {
        pub inline fn run(e: Env) void {
            gemvQ(e, fmt, q8);
        }
    };
}

/// The `dequant_<fmt>_f16` / `_bf16` entry bodies, as `.run`.
pub fn Dequant(comptime fmt: Fmt, comptime out: Out) type {
    return struct {
        pub inline fn run(e: Env) void {
            dequant(e, fmt, out);
        }
    };
}

/// The `embed_gather_<fmt>` entry body: `b[i] = f0 * W[d[i / u1]][i % u1]`, row ids as
/// u32 words in slot d, the codebook in c; u0 = rows * u1, u1 = cols. f1 is the weight
/// noise's sigma and must be 0. Row offsets are u32 bytes, so the table fits 4 GiB.
/// `elt.embedGather` is the dense twin.
pub fn EmbedGather(comptime fmt: Fmt) type {
    return struct {
        pub inline fn run(e: Env) void {
            const i = k.elem(e) orelse return;
            const cols = e.u(1);
            const r = i / cols;
            const row_bytes = cols / blockElems(fmt) * blockBytes(fmt);
            e.st(.b, i, value(e, fmt, .c, e.ldW(.d, r) * row_bytes, i - r * cols) * e.f(0));
        }
    };
}

/// The `gemv4_dual_<fmt>` entry body, as `.run`.
pub fn GemvN(comptime fmt: Fmt) type {
    return struct {
        pub inline fn run(e: Env) void {
            gemvQN(e, fmt);
        }
    };
}

/// Routed experts, one activation row per slot: `y[u2 + s * u0 + row] = f0 * dot(W_e[row],
/// x[s / u5])` for slot s < u3, its expert e the word at c[s], the experts' weights back to
/// back in slot a. `u4` workgroups take each slot. q8 reads the staged q8_1 segments,
/// otherwise the f32 rows in b. A row's sum runs in the one-row kernels' order, so it is
/// bit-identical to a launch per expert.
inline fn gemvX(e: Env, comptime fmt: Fmt, comptime q8: bool) void {
    const rows = e.u(0);
    const cols = e.u(1);
    const per = e.u(4);
    const s = e.wgid() / per;
    if (s >= e.u(3)) return;
    const expert = e.ldW(.c, s);
    const xr = s / e.u(5);
    const units_q8 = comptime q8Units(fmt, .sdot);
    const ue: u32 = if (!q8) unitElems(fmt) else if (units_q8) 16 else group_elems;
    const units = cols / ue;
    const nblk = cols >> 5;
    const seg = xr * nblk * 10;
    const row_bytes = (cols / blockElems(fmt)) * blockBytes(fmt);
    const lane = e.sgLane();
    const lanes = e.sgSize();
    const sgs = k.sgPerWg(e);
    var row = (e.wgid() % per) * sgs + e.sgId();
    const step = per * sgs;
    while (row < rows) : (row += step) {
        const base = (expert * rows + row) * row_bytes;
        var acc: f32 = 0;
        var g = lane;
        while (g < units) : (g += lanes) acc += if (comptime !q8)
            unitDotX(fmt, unit(e, fmt, base, g, true), unitX(e, fmt, xr * cols + g * ue))
        else if (comptime units_q8)
            dotQ8Unit(e, fmt, .sdot, unit(e, fmt, base, g, true), g, nblk, seg)
        else
            dotQ8(e, fmt, .sdot, group(e, fmt, .d, base, g), g, nblk, seg);
        const total = k.sgSum(acc);
        if (lane == 0) e.st(.c, e.u(2) + s * rows + row, total * e.f(0));
    }
}

/// The `gemvx_dual_<fmt>` (f32) and `gemvx_dual_<fmt>_sdot` (q8) entry bodies, as `.run`.
pub fn GemvX(comptime fmt: Fmt, comptime q8: bool) type {
    return struct {
        pub inline fn run(e: Env) void {
            gemvX(e, fmt, q8);
        }
    };
}

// ---- weight-only convrot (lin_cuda's `*_wo` routes) -------------------------
//
// An integer convrot weight expands to bf16 or f16 in the checkpoint's own basis: its
// rows times their scale, rotated back (convrot.zig's split). The 16-bit GEMM then
// multiplies the plain activation, as it would a dense weight.

/// Rows of an int8 (`bits` 8) or nibble-packed int4 weight in a, times their per-row
/// scale in c, rotated back, as 16-bit pairs in b. u0 = threads = elements / 16, u1 =
/// cols. One lane holds 16 contiguous values and 16 lanes a whole group, so every
/// lane of the launch must reach the shuffles; threads past u0 are whole groups and
/// only skip the store.
///
/// PTX only (`sgXor`): the SPIR-V build of these entries is empty, and no Vulkan
/// table names them.
inline fn pack16(comptime out: Out, lo: f32, hi: f32) u32 {
    return if (out == .f16) k.packH16(lo, hi) else @as(u32, k.bf16Bits(lo)) | (@as(u32, k.bf16Bits(hi)) << 16);
}

/// The widths an integer row decode writes: 16-bit pairs, or f32 for a W8A32 GEMM.
pub const RowOut = enum { f16, bf16, f32 };

inline fn intRowRot(e: Env, comptime bits: u32, comptime out: RowOut) void {
    if (k.is_ptx) {
        const t = e.gid();
        const live = t < e.u(0);
        const tt = if (live) t else 0;
        const s = e.ld(.c, (tt * 16) / e.u(1));
        var v: [16]f32 = undefined;
        const per = 32 / bits;
        inline for (0..16 / per) |wi| {
            const w = e.ldW(.a, tt * (16 / per) + @as(u32, wi));
            inline for (0..per) |j| {
                const q = if (bits == 8) rot.sext8(w >> (8 * j)) else rot.sext4(w >> (4 * j));
                v[wi * per + j] = @as(f32, @floatFromInt(q)) * s;
            }
        }
        rot.radix16(&v);
        inline for (.{ 1, 4 }) |m| {
            inline for (0..16) |j| {
                const x1 = k.sgXor(v[j], m);
                const x2 = k.sgXor(v[j], 2 * m);
                const x3 = k.sgXor(v[j], 3 * m);
                v[j] = rot.bfly4(v[j], x1, x2, x3);
            }
        }
        if (!live) return;
        if (out == .f32) {
            inline for (0..16) |j| e.stW(.b, t * 16 + @as(u32, j), @bitCast(v[j] * (1.0 / 16.0)));
        } else inline for (0..8) |j|
            e.stW(.b, t * 8 + @as(u32, j), pack16(if (out == .f16) .f16 else .bf16, v[2 * j] * (1.0 / 16.0), v[2 * j + 1] * (1.0 / 16.0)));
    }
}

/// f32 activation rows in a, rotated into an integer convrot weight's basis (groups
/// of 256) and written to b, so `gemvI8Row` can read the weight as stored. The
/// Hadamard is symmetric, so this is the weight-side rotation `intRowRot` applies to
/// a row. u0 = threads = elements / 16; same lane layout and PTX-only shuffles.
pub inline fn actRotF32(e: Env) void {
    if (k.is_ptx) {
        const t = e.gid();
        const live = t < e.u(0);
        const tt = if (live) t else 0;
        var v: [16]f32 = undefined;
        inline for (0..4) |wi| {
            const q = e.ld4(.a, tt * 16 + @as(u32, wi) * 4);
            inline for (0..4) |j| v[wi * 4 + j] = q[j];
        }
        rot.radix16(&v);
        inline for (.{ 1, 4 }) |m| {
            inline for (0..16) |j| {
                const x1 = k.sgXor(v[j], m);
                const x2 = k.sgXor(v[j], 2 * m);
                const x3 = k.sgXor(v[j], 3 * m);
                v[j] = rot.bfly4(v[j], x1, x2, x3);
            }
        }
        if (!live) return;
        inline for (0..16) |j| e.st(.b, t * 16 + @as(u32, j), v[j] * (1.0 / 16.0));
    }
}

/// `actRotF32` with no cross-lane exchange, so it runs on both backends: one thread an
/// output element, summing its whole group. `radix16`'s butterfly negates input j of
/// output i once for every base-4 digit where i ^ j is 3, so the sign is that count's
/// parity. Reads the group 256 times where the butterfly reads it once, which a
/// one-row decode can afford and `rotate_fwht`'s one thread a group cannot.
/// a = x, b = the rotated rows; u0 = elements, a multiple of 256.
pub inline fn actRotDirect(e: Env) void {
    const i = k.elem(e) orelse return;
    const base = i & ~@as(u32, 255);
    const r = i & 255;
    var acc: [4]f32 = @splat(0);
    var j: u32 = 0;
    while (j < 256) : (j += 4) {
        inline for (0..4) |tt| {
            const t: u32 = tt;
            const v = r ^ (j + t);
            const m = v & (v >> 1) & 0x55;
            const odd = (m ^ (m >> 2) ^ (m >> 4) ^ (m >> 6)) & 1;
            const x = e.ld(.a, base + j + t);
            acc[tt] += if (odd != 0) -x else x;
        }
    }
    e.st(.b, i, ((acc[0] + acc[1]) + (acc[2] + acc[3])) * (1.0 / 16.0));
}

/// An int8 convrot weight's GEMV: `y[u2 + row] = scale[row] * dot(Q[row], x)` with the
/// int8 rows in a, the activation in b (rotated by `actRotF32` when the weight is),
/// y in c and the per-row scales in d. u0 = rows, u1 = cols (a multiple of 16). Two
/// rows a subgroup, as `gemvQ2`, so each lane loads its slice of x once for both.
pub inline fn gemvI8Row(e: Env) void {
    const rows = e.u(0);
    const cols = e.u(1);
    const units = cols / 16;
    const row_words = cols / 4;
    const lane = e.sgLane();
    const lanes = e.sgSize();
    var row = 2 * k.sgGlobal(e);
    const step = 2 * k.sgTotal(e);
    while (row < rows) : (row += step) {
        const pair = row + 1 < rows;
        const base0 = row * row_words;
        const base1 = base0 + row_words;
        var acc0: f32 = 0;
        var acc1: f32 = 0;
        var g = lane;
        while (g < units) : (g += lanes) {
            var xs: [4][4]f32 = undefined;
            inline for (0..4) |wi| xs[wi] = e.ld4(.b, g * 16 + @as(u32, wi) * 4);
            inline for (0..4) |wi| {
                const w0 = e.ldW(.a, base0 + g * 4 + @as(u32, wi));
                inline for (0..4) |bi| acc0 += i8f(w0 >> @intCast(bi * 8)) * xs[wi][bi];
            }
            if (pair) inline for (0..4) |wi| {
                const w1 = e.ldW(.a, base1 + g * 4 + @as(u32, wi));
                inline for (0..4) |bi| acc1 += i8f(w1 >> @intCast(bi * 8)) * xs[wi][bi];
            };
        }
        const t0 = k.sgSum(acc0);
        if (lane == 0) e.st(.c, e.u(2) + row, t0 * e.ld(.d, row));
        if (pair) {
            const t1 = k.sgSum(acc1);
            if (lane == 0) e.st(.c, e.u(2) + row + 1, t1 * e.ld(.d, row + 1));
        }
    }
}

pub inline fn i8RowRotF32(e: Env) void {
    intRowRot(e, 8, .f32);
}

pub inline fn i4RowRotF32(e: Env) void {
    intRowRot(e, 4, .f32);
}

pub inline fn i8RowRotBf16(e: Env) void {
    intRowRot(e, 8, .bf16);
}

pub inline fn i4RowRotBf16(e: Env) void {
    intRowRot(e, 4, .bf16);
}

pub inline fn i8RowRotF16(e: Env) void {
    intRowRot(e, 8, .f16);
}

pub inline fn i4RowRotF16(e: Env) void {
    intRowRot(e, 4, .f16);
}

/// An UNROTATED int8 weight (`int8_tensorwise`): rows `[rows][u1]` in a, per-row f32
/// scale in c -> 16-bit pairs b. u0 = elements / 4.
inline fn i8Row(e: Env, comptime out: RowOut) void {
    const t = k.elem(e) orelse return;
    const q = rot.i8Quad(e.ldW(.a, t), e.ld(.c, (t * 4) / e.u(1)));
    if (out == .f32) {
        inline for (0..4) |j| e.stW(.b, t * 4 + @as(u32, j), @bitCast(q[j]));
        return;
    }
    const o16: Out = if (out == .f16) .f16 else .bf16;
    e.stW(.b, t * 2, pack16(o16, q[0], q[1]));
    e.stW(.b, t * 2 + 1, pack16(o16, q[2], q[3]));
}

pub inline fn i8RowF32(e: Env) void {
    i8Row(e, .f32);
}

/// A byte-transposed int8 weight (`weightBuffer`'s `[cols][u2]`) times its per-row
/// scale, as row-major f32 `[rows][u1]`: the W·A32 weight-only GEMM's operand before
/// its rotation is undone. a = int8 words, c = scale, b = out. u0 = rows * cols.
pub inline fn woUnpackF32(e: Env) void {
    const i = k.elem(e) orelse return;
    const cols = e.u(1);
    const r = i / cols;
    const j = (i % cols) * e.u(2) + r;
    const q = rot.sext8(e.ldW(.a, j / 4) >> @as(u5, @intCast((j % 4) * 8)));
    e.stW(.b, i, @bitCast(@as(f32, @floatFromInt(q)) * e.ld(.c, r)));
}

pub inline fn i8RowBf16(e: Env) void {
    i8Row(e, .bf16);
}

pub inline fn i8RowF16(e: Env) void {
    i8Row(e, .f16);
}

// One body per (format, width); the table names them dequant_<fmt>_<width>.
pub inline fn fp8F16(e: Env) void {
    dequant(e, .fp8, .f16);
}
pub inline fn fp8Bf16(e: Env) void {
    dequant(e, .fp8, .bf16);
}
pub inline fn q8_0F16(e: Env) void {
    dequant(e, .q8_0, .f16);
}
pub inline fn q8_0Bf16(e: Env) void {
    dequant(e, .q8_0, .bf16);
}
pub inline fn q4_0F16(e: Env) void {
    dequant(e, .q4_0, .f16);
}
pub inline fn q4_0Bf16(e: Env) void {
    dequant(e, .q4_0, .bf16);
}
pub inline fn q1_0F16(e: Env) void {
    dequant(e, .q1_0, .f16);
}
pub inline fn q1_0Bf16(e: Env) void {
    dequant(e, .q1_0, .bf16);
}
pub inline fn q2_0G64F16(e: Env) void {
    dequant(e, .q2_0_g64, .f16);
}
pub inline fn q2_0G64Bf16(e: Env) void {
    dequant(e, .q2_0_g64, .bf16);
}
pub inline fn q2_0G128F16(e: Env) void {
    dequant(e, .q2_0_g128, .f16);
}
pub inline fn q2_0G128Bf16(e: Env) void {
    dequant(e, .q2_0_g128, .bf16);
}
pub inline fn iq4NlF16(e: Env) void {
    dequant(e, .iq4_nl, .f16);
}
pub inline fn iq4NlBf16(e: Env) void {
    dequant(e, .iq4_nl, .bf16);
}
pub inline fn iq4XsF16(e: Env) void {
    dequant(e, .iq4_xs, .f16);
}
pub inline fn iq4XsBf16(e: Env) void {
    dequant(e, .iq4_xs, .bf16);
}
pub inline fn q4_kF16(e: Env) void {
    dequant(e, .q4_k, .f16);
}
pub inline fn q4_kBf16(e: Env) void {
    dequant(e, .q4_k, .bf16);
}
pub inline fn q5_kF16(e: Env) void {
    dequant(e, .q5_k, .f16);
}
pub inline fn q5_kBf16(e: Env) void {
    dequant(e, .q5_k, .bf16);
}
pub inline fn q6_kF16(e: Env) void {
    dequant(e, .q6_k, .f16);
}
pub inline fn q6_kBf16(e: Env) void {
    dequant(e, .q6_k, .bf16);
}
pub inline fn q2_kF16(e: Env) void {
    dequant(e, .q2_k, .f16);
}
pub inline fn q2_kBf16(e: Env) void {
    dequant(e, .q2_k, .bf16);
}
pub inline fn q3_kF16(e: Env) void {
    dequant(e, .q3_k, .f16);
}
pub inline fn q3_kBf16(e: Env) void {
    dequant(e, .q3_k, .bf16);
}
pub inline fn iq2XxsF16(e: Env) void {
    dequant(e, .iq2_xxs, .f16);
}
pub inline fn iq2XxsBf16(e: Env) void {
    dequant(e, .iq2_xxs, .bf16);
}
pub inline fn iq2XsF16(e: Env) void {
    dequant(e, .iq2_xs, .f16);
}
pub inline fn iq2XsBf16(e: Env) void {
    dequant(e, .iq2_xs, .bf16);
}
pub inline fn iq3XxsF16(e: Env) void {
    dequant(e, .iq3_xxs, .f16);
}
pub inline fn iq3XxsBf16(e: Env) void {
    dequant(e, .iq3_xxs, .bf16);
}
pub inline fn iq3SF16(e: Env) void {
    dequant(e, .iq3_s, .f16);
}
pub inline fn iq3SBf16(e: Env) void {
    dequant(e, .iq3_s, .bf16);
}

// The fused GEMVs, named gemv_<fmt> over the f32 activation and gemv_<fmt>_q8
// over the q8_1 one. Only the formats with no hand-written per-backend kernel are
// here; the rest reach decode through those.
pub inline fn gemvQ2_k(e: Env) void {
    gemvQ(e, .q2_k, false);
}
pub inline fn gemvQ2_kQ8(e: Env) void {
    gemvQ(e, .q2_k, true);
}
pub inline fn gemvQ8_0(e: Env) void {
    gemvQ(e, .q8_0, false);
}
pub inline fn gemvQ8_0Q8(e: Env) void {
    gemvQ(e, .q8_0, true);
}
pub inline fn gemvQ4_0(e: Env) void {
    gemvQ(e, .q4_0, false);
}
pub inline fn gemvQ4_0Q8(e: Env) void {
    gemvQ(e, .q4_0, true);
}
pub inline fn gemvIq4Nl(e: Env) void {
    gemvQ(e, .iq4_nl, false);
}
pub inline fn gemvIq4NlQ8(e: Env) void {
    gemvQ(e, .iq4_nl, true);
}
pub inline fn gemvIq4Xs(e: Env) void {
    gemvQ(e, .iq4_xs, false);
}
pub inline fn gemvIq4XsQ8(e: Env) void {
    gemvQ(e, .iq4_xs, true);
}
pub inline fn gemvQ5_k(e: Env) void {
    gemvQ(e, .q5_k, false);
}
pub inline fn gemvQ5_kQ8(e: Env) void {
    gemvQ(e, .q5_k, true);
}
pub inline fn gemvQ6_k(e: Env) void {
    gemvQ(e, .q6_k, false);
}
pub inline fn gemvQ6_kQ8(e: Env) void {
    gemvQ(e, .q6_k, true);
}
pub inline fn gemvQ1_0(e: Env) void {
    gemvQ(e, .q1_0, false);
}
pub inline fn gemvQ1_0Q8(e: Env) void {
    gemvQ(e, .q1_0, true);
}
pub inline fn gemvQ2_0G64(e: Env) void {
    gemvQ(e, .q2_0_g64, false);
}
pub inline fn gemvQ2_0G64Q8(e: Env) void {
    gemvQ(e, .q2_0_g64, true);
}
pub inline fn gemvQ2_0G128(e: Env) void {
    gemvQ(e, .q2_0_g128, false);
}
pub inline fn gemvQ2_0G128Q8(e: Env) void {
    gemvQ(e, .q2_0_g128, true);
}
pub inline fn gemvQ4_k(e: Env) void {
    gemvQ(e, .q4_k, false);
}
pub inline fn gemvQ4_kQ8(e: Env) void {
    gemvQ(e, .q4_k, true);
}
pub inline fn gemvQ3_k(e: Env) void {
    gemvQ(e, .q3_k, false);
}
pub inline fn gemvQ3_kQ8(e: Env) void {
    gemvQ(e, .q3_k, true);
}
pub inline fn gemvIq2Xxs(e: Env) void {
    gemvQ(e, .iq2_xxs, false);
}
pub inline fn gemvIq2XxsQ8(e: Env) void {
    gemvQ(e, .iq2_xxs, true);
}
pub inline fn gemvIq2Xs(e: Env) void {
    gemvQ(e, .iq2_xs, false);
}
pub inline fn gemvIq2XsQ8(e: Env) void {
    gemvQ(e, .iq2_xs, true);
}
pub inline fn gemvIq3Xxs(e: Env) void {
    gemvQ(e, .iq3_xxs, false);
}
pub inline fn gemvIq3XxsQ8(e: Env) void {
    gemvQ(e, .iq3_xxs, true);
}
pub inline fn gemvIq3S(e: Env) void {
    gemvQ(e, .iq3_s, false);
}
pub inline fn gemvIq3SQ8(e: Env) void {
    gemvQ(e, .iq3_s, true);
}
