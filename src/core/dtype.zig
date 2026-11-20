//! Element data types for model weights and activations, plus conversions to f32.
//!
//! The fp8 type used by the Krea 2 checkpoints is e4m3fn (torch.float8_e4m3fn):
//! 1 sign, 4 exponent (bias 7), 3 mantissa bits; no infinities, exponent 0xF
//! with mantissa 0x7 is NaN, everything else is a finite number (max ±448).

const std = @import("std");
const builtin = @import("builtin");

/// Element type as it appears in safetensors headers.
pub const DType = enum {
    f8_e4m3,
    f16,
    bf16,
    f32,
    f64,
    u8,
    i8,
    /// Signed 4-bit, two values packed per byte (element 2k in the low nibble,
    /// 2k+1 in the high nibble). Internal compute dtype only, int4 "convrot"
    /// weights are stored on disk as raw `U8` (shape [rows, cols/2]) and the
    /// DiT loader reinterprets them as `.i4` with the logical [rows, cols].
    /// Sub-byte, so `byteSize` is undefined; use `storageBytes` for lengths.
    i4,
    /// ComfyUI's `asym_w4a8_int8`: 4-bit UNSIGNED indices into a 16-entry
    /// codebook, two per byte (same nibble order as `.i4`), which decode to an
    /// int8-convrot weight via a per-group fp8 scale. Same 4 bits per element as
    /// `.i4` and deliberately a DISTINCT dtype: the levels are non-uniform, so
    /// reading these nibbles as signed int4 times a per-row scale is finite,
    /// plausible and wrong. The sidecars a decode needs (`s_rel`, the level
    /// table, the group size) hang off `ops.matmul.Weight.w4a8`; see
    /// `ops/w4a8.zig`. Sub-byte, so use `storageBytes` for lengths.
    w4a8,
    /// ComfyUI's NVFP4: 4-bit E2M1 floats with an fp8 per-16-element block scale and
    /// a per-tensor scale. A distinct dtype from `.i4`/`.w4a8` because all three of its
    /// conventions differ, element 2k is the HIGH nibble, the block scales arrive
    /// swizzled, and there is no ConvRot rotation or per-output-row scale. Sidecars hang
    /// off `ops.matmul.Weight.nvfp4`; see `ops/nvfp4.zig`. Sub-byte, so use
    /// `storageBytes` for lengths.
    nvfp4,
    /// Nunchaku's SVDQuant W4A4: signed int4 codes in Nunchaku's MMA tile order (not
    /// row-major), a bf16 scale per 64 inputs, a per-input smoothing divisor and a
    /// rank-r low-rank branch. Sidecars hang off `ops.matmul.Weight.svdq`; see
    /// `ops/svdq.zig`. Sub-byte, so use `storageBytes` for lengths.
    svdq4,
    u16,
    i16,
    u32,
    i32,
    u64,
    i64,
    bool,
    /// ggml/GGUF block-quantized formats: a block of elements shares packed
    /// scale metadata, so the per-element size is fractional, `byteSize` is
    /// undefined; use `storageBytes` (whole blocks only). Never appears in
    /// safetensors headers; produced by the GGUF loader. Layouts and
    /// dequantization live in quants.zig.
    q4_0, // 32 elems / 18 B: f16 d + 16 B nibbles; v = (nibble - 8) * d
    q4_1, // 32 elems / 20 B: f16 d + f16 m + 16 B nibbles; v = nibble * d + m
    q5_0, // 32 elems / 22 B: f16 d + u32 qh (bit e = element e's 5th bit) + 16 B nibbles; v = (q - 16) * d
    q5_1, // 32 elems / 24 B: f16 d + f16 m + u32 qh + 16 B nibbles; v = q * d + m
    q8_0, // 32 elems / 34 B: f16 scale + 32 x i8
    q2_k, // 256 elems / 84 B: 16 B 4-bit scales/mins + 64 B 2-bit quants + f16 d + f16 dmin
    q3_k, // 256 elems / 110 B: 32 B high bits + 64 B 2-bit quants + 12 B 6-bit scales + f16 d
    q4_k, // 256 elems / 144 B: f16 d + f16 dmin + 12 B 6-bit scales/mins + 128 B nibbles
    q5_k, // 256 elems / 176 B: q4_k + 32 B high bits
    q6_k, // 256 elems / 210 B: 128 B low nibbles + 64 B high 2-bits + 16 x i8 scales + f16 d
    iq4_nl, // 32 elems / 18 B: f16 d + 16 B nibbles; v = d * kvalues_iq4nl[nibble] (non-linear LUT)
    /// 256 elems / 136 B: f16 d + u16 scales_h + 4 B scales_l + 128 B nibbles.
    /// iq4_nl's codebook over a k-quant super-block: eight 32-element sub-blocks,
    /// each with a 6-bit scale split across scales_l (low 4) and scales_h (high 2),
    /// biased by -32. Within a sub-block the 16 bytes' LOW nibbles are elements
    /// 0..15 and their HIGH nibbles are 16..31, which is not the interleave q4_0
    /// and iq4_nl use.
    iq4_xs,
    /// The four CODEBOOK formats, where a stored index selects a whole GROUP of
    /// values from a fixed table rather than one value from a scale. All four are
    /// 256-element super-blocks of eight 32-element sub-blocks, and all four take
    /// their sign bits separately from their magnitudes, so the table entry is
    /// unsigned and a sign byte flips it. The tables are the ggml ones
    /// (`gpu/kernels/iq_grid.zig`); nothing about them is derivable, so a decoder
    /// that does not read them is wrong however plausible its output.
    ///
    /// 256 elems / 66 B: f16 d + 32 u16. Each group of 8 elements takes one grid
    /// byte-octet; every 4 groups share a u32 carrying their 7-bit sign indices and
    /// a 4-bit scale.
    iq2_xxs,
    /// 256 elems / 74 B: iq2_xxs with the scale moved into 8 explicit bytes (one
    /// nibble per sub-block) and the 9-bit grid index and 7-bit sign index packed
    /// into each u16, so its grid is 512 entries where iq2_xxs's is 256.
    iq2_xs,
    /// 256 elems / 98 B: f16 d + 64 index bytes + 32 B of packed scales and signs.
    /// A grid entry is FOUR values here, not eight, so a group of 8 elements takes
    /// two indices.
    iq3_xxs,
    /// 256 elems / 110 B: f16 d + 64 index bytes + 8 B of index high bits + 32 B of
    /// sign bytes + 4 B of scales. iq3_xxs's 4-value grid widened to 512 entries by
    /// a 9th index bit, with the signs stored plainly instead of through the sign
    /// codebook.
    iq3_s,
    /// 128 elems / 18 B: f16 d + 16 B of sign bits; v = bit ? d : -d. One bit per
    /// weight (1.125 bpw including the scale), the *sign* of the weight times the
    /// block's mean absolute value. Note the two ways this differs from every other
    /// block quant here: it cannot represent zero, and its 128-element block is
    /// neither 32 nor 256, so anything that hardcoded those two sizes is wrong for it.
    q1_0,
    /// GGUF type id 42 is AMBIGUOUS, which is why there are two arms here.
    /// Two shipped formats claim it with *identical* arithmetic
    /// (`v = (code - 1) * d`, 2-bit codes packed LSB-first, 4 per byte, so the
    /// set is {-1, 0, +1, +2} * d) and *different* block sizes:
    ///
    /// - `q2_0_g64`, upstream ggml `GGML_TYPE_Q2_0`, `QK2_0 = 64`:  64 elems / 18 B
    /// - `q2_0_g128`, PrismML llama.cpp fork (`prism` branch), `QK2_0 = 128`:
    ///   128 elems / 34 B. Every published Bonsai / "Ternary" GGUF is this one;
    ///   the model cards advertise it as "Q2_0 g128".
    ///
    /// Nothing inside a GGUF distinguishes them, not the type id, not the
    /// file_type KV, only the on-disk row byte size does, and they differ by
    /// just 17/18. `gguf.detectQ2_0Variant` resolves it from file geometry;
    /// never assume one from the type id alone. Decoding with the wrong arm is
    /// silent: it yields plausible-magnitude garbage, not an error.
    ///
    /// Note the ASYMMETRY in both: unlike q1_0 (and unlike ggml's *ternary*
    /// tq1_0/tq2_0, which these share no layout with) the representable set is
    /// not centred on zero, +2d is reachable and -2d is not.
    q2_0_g64,
    /// The 128-element variant of the above. 2.125 bpw including the scale.
    /// Decoded natively rather than by ggml, see `quants.dequantQ2_0G128`.
    q2_0_g128,
    /// ComfyUI's `w6a8_int8`: `.w4a8` at 6 bits, uniform codes and no codebook, a
    /// row being the nibble plane then a plane of each code's top two bits. Its own
    /// dtype because its storage is 3/4 of a byte per element; the sidecars are the
    /// same `ops.matmul.Weight.w4a8` (`ops/w4a8.zig`). Sub-byte: use `storageBytes`.
    w6a8,

    const name_table = .{
        .{ "F8_E4M3", DType.f8_e4m3 },
        .{ "F16", DType.f16 },
        .{ "BF16", DType.bf16 },
        .{ "F32", DType.f32 },
        .{ "F64", DType.f64 },
        .{ "U8", DType.u8 },
        .{ "I8", DType.i8 },
        .{ "U16", DType.u16 },
        .{ "I16", DType.i16 },
        .{ "U32", DType.u32 },
        .{ "I32", DType.i32 },
        .{ "U64", DType.u64 },
        .{ "I64", DType.i64 },
        .{ "BOOL", DType.bool },
    };

    /// Parse a safetensors header dtype string (e.g. "F8_E4M3", "BF16").
    pub fn fromString(s: []const u8) ?DType {
        inline for (name_table) |entry| {
            if (std.mem.eql(u8, s, entry[0])) return entry[1];
        }
        return null;
    }

    /// Per-dtype size facts, the single source of truth the size accessors
    /// below read from (one row per dtype in `info`, instead of the same set
    /// of dtypes re-listed across six parallel switches). Adding a dtype is one
    /// `info` arm.
    pub const Info = struct {
        /// Bytes per element for whole-byte scalar types; null for sub-byte
        /// (`.i4`) and block-quantized types (use `storageBytes`).
        byte_size: ?usize,
        /// Bits per element; null for block-quantized types (fractional).
        bit_size: ?usize,
        /// Elements per quantization block (1 for non-block types).
        block_elems: usize,
        /// Bytes per quantization block; null for non-block types.
        block_bytes: ?usize,
    };

    pub fn info(self: DType) Info {
        return switch (self) {
            .f8_e4m3, .u8, .i8, .bool => .{ .byte_size = 1, .bit_size = 8, .block_elems = 1, .block_bytes = null },
            .f16, .bf16, .u16, .i16 => .{ .byte_size = 2, .bit_size = 16, .block_elems = 1, .block_bytes = null },
            .f32, .u32, .i32 => .{ .byte_size = 4, .bit_size = 32, .block_elems = 1, .block_bytes = null },
            .f64, .u64, .i64 => .{ .byte_size = 8, .bit_size = 64, .block_elems = 1, .block_bytes = null },
            .i4, .w4a8, .nvfp4, .svdq4 => .{ .byte_size = null, .bit_size = 4, .block_elems = 1, .block_bytes = null },
            .w6a8 => .{ .byte_size = null, .bit_size = 6, .block_elems = 1, .block_bytes = null },
            .q4_0 => .{ .byte_size = null, .bit_size = null, .block_elems = 32, .block_bytes = 18 },
            .q4_1 => .{ .byte_size = null, .bit_size = null, .block_elems = 32, .block_bytes = 20 },
            .q5_0 => .{ .byte_size = null, .bit_size = null, .block_elems = 32, .block_bytes = 22 },
            .q5_1 => .{ .byte_size = null, .bit_size = null, .block_elems = 32, .block_bytes = 24 },
            .q8_0 => .{ .byte_size = null, .bit_size = null, .block_elems = 32, .block_bytes = 34 },
            .q2_k => .{ .byte_size = null, .bit_size = null, .block_elems = 256, .block_bytes = 84 },
            .q3_k => .{ .byte_size = null, .bit_size = null, .block_elems = 256, .block_bytes = 110 },
            .q4_k => .{ .byte_size = null, .bit_size = null, .block_elems = 256, .block_bytes = 144 },
            .q5_k => .{ .byte_size = null, .bit_size = null, .block_elems = 256, .block_bytes = 176 },
            .q6_k => .{ .byte_size = null, .bit_size = null, .block_elems = 256, .block_bytes = 210 },
            .iq4_nl => .{ .byte_size = null, .bit_size = null, .block_elems = 32, .block_bytes = 18 },
            .iq4_xs => .{ .byte_size = null, .bit_size = null, .block_elems = 256, .block_bytes = 136 },
            .iq2_xxs => .{ .byte_size = null, .bit_size = null, .block_elems = 256, .block_bytes = 66 },
            .iq2_xs => .{ .byte_size = null, .bit_size = null, .block_elems = 256, .block_bytes = 74 },
            .iq3_xxs => .{ .byte_size = null, .bit_size = null, .block_elems = 256, .block_bytes = 98 },
            .iq3_s => .{ .byte_size = null, .bit_size = null, .block_elems = 256, .block_bytes = 110 },
            .q1_0 => .{ .byte_size = null, .bit_size = null, .block_elems = 128, .block_bytes = 18 },
            .q2_0_g64 => .{ .byte_size = null, .bit_size = null, .block_elems = 64, .block_bytes = 18 },
            .q2_0_g128 => .{ .byte_size = null, .bit_size = null, .block_elems = 128, .block_bytes = 34 },
        };
    }

    /// Bytes per element. Undefined for sub-byte (`.i4`) and block-quantized
    /// types, those are unreachable here; use `storageBytes` for their
    /// packed on-disk length.
    pub fn byteSize(self: DType) usize {
        return self.info().byte_size orelse unreachable;
    }

    /// Bits per element (4 for `.i4`, else `byteSize * 8`). Undefined for
    /// block-quantized types (fractional).
    pub fn bitSize(self: DType) usize {
        return self.info().bit_size orelse unreachable;
    }

    /// True for the ggml block-quantized formats (GGUF weights).
    pub fn isBlockQuant(self: DType) bool {
        return self.info().block_bytes != null;
    }

    /// Every ggml block-quantized format, in declaration order.
    pub const block_quants: []const DType = blk: {
        var out: []const DType = &.{};
        for (std.enums.values(DType)) |dt| {
            if (dt.isBlockQuant()) out = out ++ [_]DType{dt};
        }
        break :blk out;
    };

    /// Elements per quantization block (1 for scalar dtypes).
    pub fn blockElems(self: DType) usize {
        return self.info().block_elems;
    }

    /// Bytes per quantization block. Undefined for scalar dtypes.
    pub fn blockBytes(self: DType) usize {
        return self.info().block_bytes orelse unreachable;
    }

    /// Packed storage size in bytes for `count` elements. Handles sub-byte
    /// types (`.i4`: two values per byte, rounding up) and block-quantized
    /// types (`count` must be a multiple of the block size, ggml rows are
    /// whole blocks). For whole-byte types this is just `count * byteSize()`.
    pub fn storageBytes(self: DType, count: usize) usize {
        const inf = self.info();
        if (inf.block_bytes) |bb| {
            std.debug.assert(count % inf.block_elems == 0);
            return (count / inf.block_elems) * bb;
        }
        // Scalar and sub-byte: pack `bit_size` bits per element, rounding up to
        // whole bytes (a whole-byte type reduces to count * byte_size).
        return (count * inf.bit_size.? + 7) / 8;
    }

    /// Decode the signed 4-bit value stored in nibble `idx` (0 = low, 1 = high)
    /// of `byte` to its integer value in [-8, 7].
    pub inline fn nibbleI4(byte: u8, idx: u1) i8 {
        const nib: u4 = @truncate(byte >> (@as(u3, idx) * 4));
        return @as(i8, @as(i4, @bitCast(nib)));
    }
};

/// 2^e, exact for the small exponents used by fp8 decoding. Works at comptime.
fn exp2i(e: i32) f32 {
    var r: f32 = 1.0;
    var i: i32 = 0;
    if (e >= 0) {
        while (i < e) : (i += 1) r *= 2.0;
    } else {
        while (i > e) : (i -= 1) r *= 0.5;
    }
    return r;
}

fn decodeE4m3(byte: u8) f32 {
    const exp: u4 = @truncate(byte >> 3);
    const man: u3 = @truncate(byte);
    const magnitude: f32 = if (exp == 0xF and man == 0x7)
        std.math.nan(f32)
    else if (exp == 0)
        @as(f32, @floatFromInt(man)) * 0x1p-9 // subnormal: (man/8) * 2^-6
    else
        (1.0 + @as(f32, @floatFromInt(man)) * 0.125) * exp2i(@as(i32, exp) - 7);
    return if (byte & 0x80 != 0) -magnitude else magnitude;
}

/// Lookup table mapping every fp8-e4m3fn byte to its f32 value.
pub const f8_e4m3_to_f32_table: [256]f32 = blk: {
    @setEvalBranchQuota(8000);
    var t: [256]f32 = undefined;
    for (&t, 0..) |*v, i| v.* = decodeE4m3(@intCast(i));
    break :blk t;
};

pub inline fn f8e4m3ToF32(byte: u8) f32 {
    return f8_e4m3_to_f32_table[byte];
}

/// f32 to fp8-e4m3fn, nearest with ties to the even code, saturating at +-448: the
/// rounding of PTX's `cvt.rn.satfinite.e4m3x2.f32`. NaN is not expected.
pub fn f32ToF8E4M3(v: f32) u8 {
    const a = @min(@abs(v), 448.0);
    // Positive codes 0x00..0x7e increase with their value: find the last at or below `a`.
    var lo: u8 = 0;
    var hi: u8 = 0x7e;
    while (lo < hi) {
        const mid = lo + (hi - lo + 1) / 2;
        if (f8_e4m3_to_f32_table[mid] <= a) lo = mid else hi = mid - 1;
    }
    var code = lo;
    if (code < 0x7e) {
        const below = a - f8_e4m3_to_f32_table[code];
        const above = f8_e4m3_to_f32_table[code + 1] - a;
        if (above < below or (above == below and code & 1 == 1)) code += 1;
    }
    return if (v < 0 and code != 0) code | 0x80 else code;
}

pub inline fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

/// Round-to-nearest-even conversion (matches hardware/torch behavior).
pub fn f32ToBf16(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    if (std.math.isNan(v)) return @truncate((bits >> 16) | 0x0040);
    const round: u32 = 0x7fff + ((bits >> 16) & 1);
    return @truncate((bits + round) >> 16);
}

pub inline fn f16ToF32(bits: u16) f32 {
    const h: f16 = @bitCast(bits);
    return @floatCast(h);
}

/// Vectorized f16 (little-endian bytes) -> f32 row, scaled. `@floatCast` on an
/// 8-wide f16 vector emits hardware vcvtph2ps (F16C), ~10x the per-element
/// scalar loop it replaces. `src` holds dst.len little-endian u16s.
pub fn f16ToF32Row(src: []const u8, dst: []f32, scale: f32) void {
    const V = 8;
    const sv: @Vector(V, f32) = @splat(scale);
    var i: usize = 0;
    while (i + V <= dst.len) : (i += V) {
        const bits: @Vector(V, u16) = @bitCast(src[i * 2 ..][0 .. V * 2].*);
        const h: @Vector(V, f16) = @bitCast(bits);
        dst[i..][0..V].* = @as(@Vector(V, f32), @floatCast(h)) * sv;
    }
    while (i < dst.len) : (i += 1) dst[i] = f16ToF32(std.mem.readInt(u16, src[i * 2 ..][0..2], .little)) * scale;
}

/// Vectorized bf16 (little-endian bytes) -> f32 row, scaled (bf16 is the high
/// 16 bits of f32, so this is a widening shift, no rounding).
pub fn bf16ToF32Row(src: []const u8, dst: []f32, scale: f32) void {
    const V = 8;
    const sv: @Vector(V, f32) = @splat(scale);
    var i: usize = 0;
    while (i + V <= dst.len) : (i += V) {
        const bits: @Vector(V, u16) = @bitCast(src[i * 2 ..][0 .. V * 2].*);
        const wide: @Vector(V, u32) = @as(@Vector(V, u32), bits) << @splat(16);
        dst[i..][0..V].* = @as(@Vector(V, f32), @bitCast(wide)) * sv;
    }
    while (i < dst.len) : (i += 1) dst[i] = bf16ToF32(std.mem.readInt(u16, src[i * 2 ..][0..2], .little)) * scale;
}

/// Round-to-nearest-even f32 -> f16 bits. `@floatCast` lowers to the hardware
/// convert (vcvtps2ph under F16C), which is the same RNE rounding ggml's
/// `GGML_COMPUTE_FP32_TO_FP16` uses, so the bits match ggml's.
pub inline fn f32ToF16(v: f32) u16 {
    return @bitCast(@as(f16, @floatCast(v)));
}

/// Vectorized f32 -> f16 row: `src.len` values into `dst.len == src.len * 2`
/// little-endian u16s. The inverse of `f16ToF32Row`; bit-identical to ggml's
/// `ggml_fp32_to_fp16_row` (both round to nearest even).
pub fn f32ToF16Row(src: []const f32, dst: []u8) void {
    std.debug.assert(dst.len == src.len * 2);
    const V = 8;
    var i: usize = 0;
    while (i + V <= src.len) : (i += V) {
        const f: @Vector(V, f32) = src[i..][0..V].*;
        const h: @Vector(V, f16) = @floatCast(f);
        dst[i * 2 ..][0 .. V * 2].* = @bitCast(h);
    }
    while (i < src.len) : (i += 1) std.mem.writeInt(u16, dst[i * 2 ..][0..2], f32ToF16(src[i]), .little);
}

/// Vectorized f32 -> bf16 row: `src.len` values into `dst.len == src.len * 2`
/// little-endian u16s. The inverse of `bf16ToF32Row`, round-to-nearest-even with
/// ggml's NaN handling, bit-identical to `ggml_compute_fp32_to_bf16` and to the
/// scalar `f32ToBf16` above.
///
/// Note this matches ggml's *scalar* path. `ggml_fp32_to_bf16_row` has an
/// `__AVX512BF16__` fast path that flushes subnormals to zero and therefore does
/// NOT agree with its own scalar reference; builds that undefine that macro (as
/// ours do) take the scalar path.
pub fn f32ToBf16Row(src: []const f32, dst: []u8) void {
    std.debug.assert(dst.len == src.len * 2);
    const V = 8;
    const one: @Vector(V, u32) = @splat(1);
    const half: @Vector(V, u32) = @splat(0x7fff);
    const qnan: @Vector(V, u32) = @splat(0x0040);
    const abs_mask: @Vector(V, u32) = @splat(0x7fffffff);
    const inf_bits: @Vector(V, u32) = @splat(0x7f800000);
    const shift: @Vector(V, u5) = @splat(16);
    var i: usize = 0;
    while (i + V <= src.len) : (i += V) {
        const f: @Vector(V, f32) = src[i..][0..V].*;
        const bits: @Vector(V, u32) = @bitCast(f);
        const hi = bits >> shift;
        // RNE: add 0x7fff + lsb(hi), then truncate. The add is wrapping because a
        // NaN lane can carry out of u32 (0xffffffff + 0x8000); every such lane is
        // replaced by the NaN result below, so the wrapped value is never used.
        const rounded = (bits +% (half + (hi & one))) >> shift;
        const is_nan = (bits & abs_mask) > inf_bits;
        const out: @Vector(V, u16) = @truncate(@select(u32, is_nan, hi | qnan, rounded));
        dst[i * 2 ..][0 .. V * 2].* = @bitCast(out);
    }
    while (i < src.len) : (i += 1) std.mem.writeInt(u16, dst[i * 2 ..][0..2], f32ToBf16(src[i]), .little);
}

/// Values that stress both narrowing converters: exact, tie-to-even, overflow,
/// subnormal, zero-sign, inf and NaN. Length 19 is deliberately not a multiple
/// of the vector width, so the scalar tail runs too.
const narrowing_test_values = [_]f32{
    0.0,                            -0.0,
    1.0,                            -1.0,
    0.5,                            65504.0, // max f16
    65536.0, // overflows f16 -> inf
    1e-8, // subnormal/zero in f16
    3.14159265,                     -2.718281828,
    @bitCast(@as(u32, 0x3f808000)), // bf16 tie -> rounds down (even)
    @bitCast(@as(u32, 0x3f818000)), // bf16 tie -> rounds up (even)
    @bitCast(@as(u32, 0x3f808001)), // just above a bf16 tie -> up
    std.math.inf(f32),              -std.math.inf(f32),
    std.math.nan(f32),              1.0e30,
    -1.0e-30,                       123456.789,
};

test "f32ToF16Row matches the scalar convert, including the tail" {
    const src = &narrowing_test_values;
    var dst: [src.len * 2]u8 = undefined;
    f32ToF16Row(src, &dst);
    for (src, 0..) |v, i| {
        const got = std.mem.readInt(u16, dst[i * 2 ..][0..2], .little);
        errdefer std.debug.print("f16 idx {d}: v={d} want {x:0>4} got {x:0>4}\n", .{ i, v, f32ToF16(v), got });
        try std.testing.expectEqual(f32ToF16(v), got);
    }
}

test "f32ToBf16Row matches the scalar convert, including the tail" {
    const src = &narrowing_test_values;
    var dst: [src.len * 2]u8 = undefined;
    f32ToBf16Row(src, &dst);
    for (src, 0..) |v, i| {
        const got = std.mem.readInt(u16, dst[i * 2 ..][0..2], .little);
        errdefer std.debug.print("bf16 idx {d}: v={d} want {x:0>4} got {x:0>4}\n", .{ i, v, f32ToBf16(v), got });
        try std.testing.expectEqual(f32ToBf16(v), got);
    }
}

test "narrowing row converters round-trip through the widening ones" {
    // bf16 keeps the f32 high half, so every bf16-representable value survives
    // f32 -> bf16 -> f32 exactly. Same for f16-representable values.
    const src = [_]f32{ 0.0, 1.0, -1.0, 0.5, -0.25, 2.0, 256.0, -1024.0, 3.5, 0.125, -7.0, 64.0, 0.75, -0.5, 16.0, 1.5, -3.0 };
    var packed_bf: [src.len * 2]u8 = undefined;
    var packed_f16: [src.len * 2]u8 = undefined;
    f32ToBf16Row(&src, &packed_bf);
    f32ToF16Row(&src, &packed_f16);

    var back_bf: [src.len]f32 = undefined;
    var back_f16: [src.len]f32 = undefined;
    bf16ToF32Row(&packed_bf, &back_bf, 1.0);
    f16ToF32Row(&packed_f16, &back_f16, 1.0);
    try std.testing.expectEqualSlices(f32, &src, &back_bf);
    try std.testing.expectEqualSlices(f32, &src, &back_f16);
}

test "dtype string round trip and sizes" {
    try std.testing.expectEqual(DType.f8_e4m3, DType.fromString("F8_E4M3").?);
    try std.testing.expectEqual(DType.bf16, DType.fromString("BF16").?);
    try std.testing.expectEqual(DType.f32, DType.fromString("F32").?);
    try std.testing.expectEqual(@as(?DType, null), DType.fromString("F8_E5M2X"));
    try std.testing.expectEqual(@as(usize, 1), DType.f8_e4m3.byteSize());
    try std.testing.expectEqual(@as(usize, 2), DType.bf16.byteSize());
    try std.testing.expectEqual(@as(usize, 8), DType.i64.byteSize());
}

test "block-quant descriptor: elems, block bytes, storage, isBlockQuant" {
    // ggml block layouts (see the enum doc): q4_0/q8_0 are 32-elem blocks,
    // q4_k/q5_k/q6_k are 256-elem. storageBytes = (count/elems) * block_bytes.
    try std.testing.expect(DType.q4_k.isBlockQuant());
    try std.testing.expect(!DType.f32.isBlockQuant());
    try std.testing.expect(!DType.i4.isBlockQuant());

    try std.testing.expectEqual(@as(usize, 32), DType.q8_0.blockElems());
    try std.testing.expectEqual(@as(usize, 256), DType.q6_k.blockElems());
    try std.testing.expectEqual(@as(usize, 34), DType.q8_0.blockBytes());
    try std.testing.expectEqual(@as(usize, 210), DType.q6_k.blockBytes());

    // One q6_k row of 256 elems = 210 bytes; two blocks of q4_0 = 36 bytes.
    try std.testing.expectEqual(@as(usize, 210), DType.q6_k.storageBytes(256));
    try std.testing.expectEqual(@as(usize, 36), DType.q4_0.storageBytes(64));
    // Whole-byte scalar path still reduces to count * byteSize.
    try std.testing.expectEqual(@as(usize, 12), DType.f32.storageBytes(3));
    try std.testing.expectEqual(@as(usize, 6), DType.f16.storageBytes(3));
}

test "i4 packing and nibble decode" {
    // .i4 is an internal compute dtype, never a safetensors header string.
    try std.testing.expectEqual(@as(?DType, null), DType.fromString("I4"));
    try std.testing.expectEqual(@as(usize, 4), DType.i4.bitSize());
    // Two values per byte, rounding up.
    try std.testing.expectEqual(@as(usize, 128), DType.i4.storageBytes(256));
    try std.testing.expectEqual(@as(usize, 1), DType.i4.storageBytes(1));
    try std.testing.expectEqual(@as(usize, 1), DType.i4.storageBytes(2));

    // Low nibble = element 0, high nibble = element 1; signed [-8, 7].
    // 0xF7: low = 0x7 = 7, high = 0xF = -1.
    try std.testing.expectEqual(@as(i8, 7), DType.nibbleI4(0xF7, 0));
    try std.testing.expectEqual(@as(i8, -1), DType.nibbleI4(0xF7, 1));
    // 0x80: low = 0, high = 0x8 = -8.
    try std.testing.expectEqual(@as(i8, 0), DType.nibbleI4(0x80, 0));
    try std.testing.expectEqual(@as(i8, -8), DType.nibbleI4(0x80, 1));
}

test "fp8 e4m3fn table matches torch.float8_e4m3fn" {
    // f32 bit patterns of torch.arange(256, dtype=uint8).view(float8_e4m3fn).float(),
    // generated with torch 2.6. Entries 0x7f and 0xff are NaN (torch uses a
    // non-canonical NaN payload, so those are compared with isNan instead of bits).
    const expected_bits = [256]u32{
        0x00000000, 0x3b000000, 0x3b800000, 0x3bc00000, 0x3c000000, 0x3c200000, 0x3c400000, 0x3c600000,
        0x3c800000, 0x3c900000, 0x3ca00000, 0x3cb00000, 0x3cc00000, 0x3cd00000, 0x3ce00000, 0x3cf00000,
        0x3d000000, 0x3d100000, 0x3d200000, 0x3d300000, 0x3d400000, 0x3d500000, 0x3d600000, 0x3d700000,
        0x3d800000, 0x3d900000, 0x3da00000, 0x3db00000, 0x3dc00000, 0x3dd00000, 0x3de00000, 0x3df00000,
        0x3e000000, 0x3e100000, 0x3e200000, 0x3e300000, 0x3e400000, 0x3e500000, 0x3e600000, 0x3e700000,
        0x3e800000, 0x3e900000, 0x3ea00000, 0x3eb00000, 0x3ec00000, 0x3ed00000, 0x3ee00000, 0x3ef00000,
        0x3f000000, 0x3f100000, 0x3f200000, 0x3f300000, 0x3f400000, 0x3f500000, 0x3f600000, 0x3f700000,
        0x3f800000, 0x3f900000, 0x3fa00000, 0x3fb00000, 0x3fc00000, 0x3fd00000, 0x3fe00000, 0x3ff00000,
        0x40000000, 0x40100000, 0x40200000, 0x40300000, 0x40400000, 0x40500000, 0x40600000, 0x40700000,
        0x40800000, 0x40900000, 0x40a00000, 0x40b00000, 0x40c00000, 0x40d00000, 0x40e00000, 0x40f00000,
        0x41000000, 0x41100000, 0x41200000, 0x41300000, 0x41400000, 0x41500000, 0x41600000, 0x41700000,
        0x41800000, 0x41900000, 0x41a00000, 0x41b00000, 0x41c00000, 0x41d00000, 0x41e00000, 0x41f00000,
        0x42000000, 0x42100000, 0x42200000, 0x42300000, 0x42400000, 0x42500000, 0x42600000, 0x42700000,
        0x42800000, 0x42900000, 0x42a00000, 0x42b00000, 0x42c00000, 0x42d00000, 0x42e00000, 0x42f00000,
        0x43000000, 0x43100000, 0x43200000, 0x43300000, 0x43400000, 0x43500000, 0x43600000, 0x43700000,
        0x43800000, 0x43900000, 0x43a00000, 0x43b00000, 0x43c00000, 0x43d00000, 0x43e00000, 0x7ff00000,
        0x80000000, 0xbb000000, 0xbb800000, 0xbbc00000, 0xbc000000, 0xbc200000, 0xbc400000, 0xbc600000,
        0xbc800000, 0xbc900000, 0xbca00000, 0xbcb00000, 0xbcc00000, 0xbcd00000, 0xbce00000, 0xbcf00000,
        0xbd000000, 0xbd100000, 0xbd200000, 0xbd300000, 0xbd400000, 0xbd500000, 0xbd600000, 0xbd700000,
        0xbd800000, 0xbd900000, 0xbda00000, 0xbdb00000, 0xbdc00000, 0xbdd00000, 0xbde00000, 0xbdf00000,
        0xbe000000, 0xbe100000, 0xbe200000, 0xbe300000, 0xbe400000, 0xbe500000, 0xbe600000, 0xbe700000,
        0xbe800000, 0xbe900000, 0xbea00000, 0xbeb00000, 0xbec00000, 0xbed00000, 0xbee00000, 0xbef00000,
        0xbf000000, 0xbf100000, 0xbf200000, 0xbf300000, 0xbf400000, 0xbf500000, 0xbf600000, 0xbf700000,
        0xbf800000, 0xbf900000, 0xbfa00000, 0xbfb00000, 0xbfc00000, 0xbfd00000, 0xbfe00000, 0xbff00000,
        0xc0000000, 0xc0100000, 0xc0200000, 0xc0300000, 0xc0400000, 0xc0500000, 0xc0600000, 0xc0700000,
        0xc0800000, 0xc0900000, 0xc0a00000, 0xc0b00000, 0xc0c00000, 0xc0d00000, 0xc0e00000, 0xc0f00000,
        0xc1000000, 0xc1100000, 0xc1200000, 0xc1300000, 0xc1400000, 0xc1500000, 0xc1600000, 0xc1700000,
        0xc1800000, 0xc1900000, 0xc1a00000, 0xc1b00000, 0xc1c00000, 0xc1d00000, 0xc1e00000, 0xc1f00000,
        0xc2000000, 0xc2100000, 0xc2200000, 0xc2300000, 0xc2400000, 0xc2500000, 0xc2600000, 0xc2700000,
        0xc2800000, 0xc2900000, 0xc2a00000, 0xc2b00000, 0xc2c00000, 0xc2d00000, 0xc2e00000, 0xc2f00000,
        0xc3000000, 0xc3100000, 0xc3200000, 0xc3300000, 0xc3400000, 0xc3500000, 0xc3600000, 0xc3700000,
        0xc3800000, 0xc3900000, 0xc3a00000, 0xc3b00000, 0xc3c00000, 0xc3d00000, 0xc3e00000, 0xfff00000,
    };
    for (expected_bits, 0..) |bits, i| {
        const expected: f32 = @bitCast(bits);
        const actual = f8e4m3ToF32(@intCast(i));
        if (std.math.isNan(expected)) {
            try std.testing.expect(std.math.isNan(actual));
        } else {
            try std.testing.expectEqual(bits & 0x7fffffff != bits, std.math.signbit(actual));
            try std.testing.expectEqual(expected, actual);
        }
    }
}

test "fp8 e4m3fn spot values" {
    try std.testing.expectEqual(@as(f32, 0.0), f8e4m3ToF32(0x00));
    try std.testing.expectEqual(@as(f32, 0.001953125), f8e4m3ToF32(0x01)); // smallest subnormal
    try std.testing.expectEqual(@as(f32, 1.0), f8e4m3ToF32(0x38));
    try std.testing.expectEqual(@as(f32, 448.0), f8e4m3ToF32(0x7e)); // max finite
    try std.testing.expectEqual(@as(f32, -4.0), f8e4m3ToF32(0xc8));
    try std.testing.expect(std.math.isNan(f8e4m3ToF32(0x7f)));
    try std.testing.expect(std.math.signbit(f8e4m3ToF32(0x80))); // -0.0
}

test "bf16 conversions" {
    try std.testing.expectEqual(@as(f32, 1.0), bf16ToF32(0x3f80));
    try std.testing.expectEqual(@as(f32, -2.0), bf16ToF32(0xc000));
    try std.testing.expectEqual(@as(u16, 0x3f80), f32ToBf16(1.0));
    // Round to nearest even: 1.0 + 2^-9 is exactly between bf16 values 1.0 and 1.0078125.
    try std.testing.expectEqual(@as(u16, 0x3f80), f32ToBf16(@bitCast(@as(u32, 0x3f808000))));
    try std.testing.expectEqual(@as(u16, 0x3f82), f32ToBf16(@bitCast(@as(u32, 0x3f818000))));
    // Values just above a tie round up.
    try std.testing.expectEqual(@as(u16, 0x3f81), f32ToBf16(@bitCast(@as(u32, 0x3f808001))));
    // Infinities survive.
    try std.testing.expectEqual(@as(u16, 0x7f80), f32ToBf16(std.math.inf(f32)));
    try std.testing.expectEqual(@as(u16, 0xff80), f32ToBf16(-std.math.inf(f32)));
    // NaN stays NaN.
    try std.testing.expect(std.math.isNan(bf16ToF32(f32ToBf16(std.math.nan(f32)))));
    // Round trip of exactly-representable values.
    var b: u32 = 0;
    while (b < 0x100) : (b += 1) {
        const bits: u16 = @intCast(0x3f00 + b);
        try std.testing.expectEqual(bits, f32ToBf16(bf16ToF32(bits)));
    }
}

test "f16 conversion" {
    try std.testing.expectEqual(@as(f32, 1.0), f16ToF32(0x3c00));
    try std.testing.expectEqual(@as(f32, -0.5), f16ToF32(0xb800));
    try std.testing.expectEqual(@as(f32, 65504.0), f16ToF32(0x7bff)); // max f16
}

test "f32ToF8E4M3 rounds to nearest even and saturates" {
    for (0..256) |i| {
        const c: u8 = @intCast(i);
        if (c & 0x7f == 0x7f or c == 0x80) continue; // NaN, and -0 encodes as +0
        try std.testing.expectEqual(c, f32ToF8E4M3(f8e4m3ToF32(c)));
    }
    // Halfway between codes 1 and 2 (the subnormals 2^-9 and 2^-8) goes to the even 2.
    try std.testing.expectEqual(@as(u8, 0x02), f32ToF8E4M3(1.5 * 0x1p-9));
    // Halfway between 2 and 3 goes to the even 2.
    try std.testing.expectEqual(@as(u8, 0x02), f32ToF8E4M3(2.5 * 0x1p-9));
    // 1.0625 sits halfway between 1.0 (0x38) and 1.125 (0x39): even is 0x38.
    try std.testing.expectEqual(@as(u8, 0x38), f32ToF8E4M3(1.0625));
    try std.testing.expectEqual(@as(u8, 0x39), f32ToF8E4M3(1.07));
    try std.testing.expectEqual(@as(u8, 0x7e), f32ToF8E4M3(1e6));
    try std.testing.expectEqual(@as(u8, 0xfe), f32ToF8E4M3(-1e6));
}
