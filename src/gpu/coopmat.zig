//! SPIR-V cooperative-matrix (tensor-core) GEMM and attention kernels.
//!
//! Zig's SPIR-V backend cannot express OpTypeCooperativeMatrixKHR, so these
//! kernels are authored as SPIR-V *assembly text* and turned into the binary
//! word stream at runtime by the small in-tree assembler in `spirv_asm.zig`
//! (no external tool). Each `build*` function emits the text for one kernel
//! variant and returns `sasm.assembleChecked(...)`.
//!
//! The GEMM kernels compute C = A @ B with the k-major (transposed) weight
//! layout used across the matmul backends, so B needs no rearranging; C is
//! stored directly. Dimensions are multiples of the fragment tile (callers
//! pad m; n/k already align). Bindings (set 0): 0 = B (weights), 1 = A (x),
//! 2 = C (y); push constants carry {m, n, k, stride}.

const std = @import("std");
const sasm = @import("spirv_asm.zig");
const spv_mod = @import("spv.zig");

/// Helper for authoring a kernel as SPIR-V assembly text (see spirv_asm.zig).
/// `id()` hands out fresh `%tN` names for anonymous SSA temporaries (mirroring
/// the old `Asm.id()` counter, so there are never naming collisions); fixed
/// types/constants/labels are referenced by readable names in the text.
const Emit = struct {
    w: *std.ArrayList(u8),
    gpa: std.mem.Allocator,
    idc: u32 = 0,

    fn id(self: *Emit) u32 {
        self.idc += 1;
        return self.idc;
    }

    fn line(self: *Emit, comptime fmt: []const u8, args: anytype) !void {
        try self.w.print(self.gpa, fmt, args);
        try self.w.append(self.gpa, '\n');
    }

    const Loop = struct { head: u32, cont: u32, merge: u32, iv: u32, inx: u32 };

    /// A phi-carried u32 counter loop from 0 while below `count`, entered from block
    /// `pred`; needs `%u32`, `%bool`, `%cu_0` and `%cu_1`. Emits the header, condition
    /// and body label; `closeLoop` emits the increment, back-edge and merge.
    fn openLoop(e: *Emit, count: []const u8, pred: []const u8) !Loop {
        return (try e.openLoopPhi(count, pred, null, "")).loop;
    }

    const PhiLoop = struct { loop: Loop, acc: u32, acc_next: u32 };

    /// `openLoop` that also carries one `ty` value, `init` on entry: the body defines
    /// `acc_next`, and `acc` holds the final value after `closeLoop`.
    fn openLoopPhi(e: *Emit, count: []const u8, pred: []const u8, ty: ?[]const u8, init: []const u8) !PhiLoop {
        const head = e.id();
        const cont = e.id();
        const merge = e.id();
        const iv = e.id();
        const inx = e.id();
        const cond = e.id();
        const body = e.id();
        const acc: u32 = if (ty != null) e.id() else 0;
        const acc_next: u32 = if (ty != null) e.id() else 0;
        try e.line("OpBranch %t{d}", .{head});
        try e.line("%t{d} = OpLabel", .{head});
        try e.line("%t{d} = OpPhi %u32 %cu_0 {s} %t{d} %t{d}", .{ iv, pred, inx, cont });
        if (ty) |t| try e.line("%t{d} = OpPhi {s} {s} {s} %t{d} %t{d}", .{ acc, t, init, pred, acc_next, cont });
        try e.line("OpLoopMerge %t{d} %t{d} None", .{ merge, cont });
        try e.line("OpBranch %t{d}", .{cond});
        try e.line("%t{d} = OpLabel", .{cond});
        const cmp = e.id();
        try e.line("%t{d} = OpULessThan %bool %t{d} {s}", .{ cmp, iv, count });
        try e.line("OpBranchConditional %t{d} %t{d} %t{d}", .{ cmp, body, merge });
        try e.line("%t{d} = OpLabel", .{body});
        return .{ .loop = .{ .head = head, .cont = cont, .merge = merge, .iv = iv, .inx = inx }, .acc = acc, .acc_next = acc_next };
    }

    fn closeLoop(e: *Emit, L: Loop) !void {
        try e.line("OpBranch %t{d}", .{L.cont});
        try e.line("%t{d} = OpLabel", .{L.cont});
        try e.line("%t{d} = OpIAdd %u32 %t{d} %cu_1", .{ L.inx, L.iv });
        try e.line("OpBranch %t{d}", .{L.head});
        try e.line("%t{d} = OpLabel", .{L.merge});
    }
};

/// A named SSA value emitted in the text kernels below: `id` is the SPIR-V id and
/// `name` the identifier without the leading `%` (for formatting).
const V = struct { id: u32, name: []const u8 };

/// Emit one result-bearing instruction, allocating its fresh `%tN` name and tracking
/// it for cleanup. `fmt` is the opcode and operand list with `%{s}` references.
fn qop(
    e: *Emit,
    gpa: std.mem.Allocator,
    names: *std.ArrayList([]u8),
    comptime fmt: []const u8,
    args: anytype,
) !V {
    const id = e.id();
    const name = try gpa.print("t{d}", .{id});
    try names.append(gpa, name);
    try e.line("%{s} = " ++ fmt, .{name} ++ args);
    return .{ .id = id, .name = name };
}

/// Reference an id or named value as a bare name (`%` is added by the format).
fn qref(name: []const u8) []const u8 {
    return name;
}

/// int8 tensor-core GEMM: `C(s32) = A(s8) @ B(s8)` with a 16x16x32 subgroup
/// cooperative matrix (sint8 in, sint32 accumulate). One subgroup (a 32-thread
/// workgroup) computes an `mt` x `nt` grid of 16x16 s32 output tiles, stepping
/// k by 32. Register-tiled: each k-step loads `mt` A fragments and `nt` B
/// fragments and issues `mt*nt` MMAs, so each A fragment is reused `nt` times
/// and each B fragment `mt` times, cutting the global traffic of the naive
/// (mt=nt=1) kernel without any workgroup memory (so no shared-memory driver
/// hazard). A is x row-major s8 [m][k]; B is the k-major s8 weight layout
/// [k][stride] (same transpose as fp8, both 1-byte); C is s32 [m][n]. Scaling
/// by per-row activation/weight scales is a separate pass. Dims: n a multiple
/// of 16*nt, m of 16*mt, k of 32. Bindings (set 0): 0 = B (s8), 1 = A (s8),
/// 2 = C (s32). Push: {m,n,k,stride}. `mt`,`nt` in 1..4.
pub fn buildGemmI8(gpa: std.mem.Allocator, mt: u32, nt: u32) ![]align(4) u8 {
    std.debug.assert(mt >= 1 and mt <= 8 and nt >= 1 and nt <= 8);

    var t: std.ArrayList(u8) = .empty;
    defer t.deinit(gpa);
    const w = &t;

    // u32 index-constant pool, deduped by value and emitted in a fixed order;
    // each value v is referenced as `%cu_<v>`, so the assembler interns it once.
    var pool: [40]u32 = undefined;
    var pn: usize = 0;
    const addC = struct {
        fn f(p: []u32, n: *usize, v: u32) void {
            for (p[0..n.*]) |ex| if (ex == v) return;
            p[n.*] = v;
            n.* += 1;
        }
    }.f;
    addC(&pool, &pn, 0);
    addC(&pool, &pn, 1);
    addC(&pool, &pn, 2);
    addC(&pool, &pn, 3);
    addC(&pool, &pn, 16);
    addC(&pool, &pn, 32);
    addC(&pool, &pn, 16 * mt);
    addC(&pool, &pn, 16 * nt);
    for (0..mt) |i| addC(&pool, &pn, @intCast(16 * i));
    for (0..nt) |j| addC(&pool, &pn, @intCast(16 * j));

    // --- header / decorations ------------------------------------------------
    try w.print(gpa,
        \\OpCapability Shader
        \\OpCapability Int8
        \\OpCapability StorageBuffer8BitAccess
        \\OpCapability VulkanMemoryModel
        \\OpCapability CooperativeMatrixKHR
        \\OpExtension "SPV_KHR_cooperative_matrix"
        \\OpExtension "SPV_KHR_vulkan_memory_model"
        \\OpExtension "SPV_KHR_8bit_storage"
        \\OpMemoryModel Logical Vulkan
        \\OpEntryPoint GLCompute %main "main" %gid %vb %va %vc %vpush
        \\OpExecutionMode %main LocalSize 32 1 1
        \\OpDecorate %gid BuiltIn WorkgroupId
        \\OpDecorate %arr_s8 ArrayStride 1
        \\OpDecorate %arr_s32 ArrayStride 4
        \\OpDecorate %sb Block
        \\OpMemberDecorate %sb 0 Offset 0
        \\OpDecorate %sa Block
        \\OpMemberDecorate %sa 0 Offset 0
        \\OpDecorate %sc Block
        \\OpMemberDecorate %sc 0 Offset 0
        \\OpDecorate %push Block
        \\OpMemberDecorate %push 0 Offset 0
        \\OpMemberDecorate %push 1 Offset 4
        \\OpMemberDecorate %push 2 Offset 8
        \\OpMemberDecorate %push 3 Offset 12
        \\OpDecorate %vb DescriptorSet 0
        \\OpDecorate %vb Binding 0
        \\OpDecorate %va DescriptorSet 0
        \\OpDecorate %va Binding 1
        \\OpDecorate %vc DescriptorSet 0
        \\OpDecorate %vc Binding 2
        \\
    , .{});

    // --- types --------------------------------------------------------------
    try w.print(gpa,
        \\%void = OpTypeVoid
        \\%fnvoid = OpTypeFunction %void
        \\%u32 = OpTypeInt 32 0
        \\%s8 = OpTypeInt 8 1
        \\%s32 = OpTypeInt 32 1
        \\%v3u = OpTypeVector %u32 3
        \\%ptr_in_v3 = OpTypePointer Input %v3u
        \\%gid = OpVariable %ptr_in_v3 Input
        \\%arr_s8 = OpTypeRuntimeArray %s8
        \\%arr_s32 = OpTypeRuntimeArray %s32
        \\%sb = OpTypeStruct %arr_s8
        \\%sa = OpTypeStruct %arr_s8
        \\%sc = OpTypeStruct %arr_s32
        \\%ptr_sb = OpTypePointer StorageBuffer %sb
        \\%ptr_sa = OpTypePointer StorageBuffer %sa
        \\%ptr_sc = OpTypePointer StorageBuffer %sc
        \\%vb = OpVariable %ptr_sb StorageBuffer
        \\%va = OpVariable %ptr_sa StorageBuffer
        \\%vc = OpVariable %ptr_sc StorageBuffer
        \\%push = OpTypeStruct %u32 %u32 %u32 %u32
        \\%ptr_push = OpTypePointer PushConstant %push
        \\%vpush = OpVariable %ptr_push PushConstant
        \\%ptr_pc_u32 = OpTypePointer PushConstant %u32
        \\%ptr_sb_s8 = OpTypePointer StorageBuffer %s8
        \\%ptr_sa_s8 = OpTypePointer StorageBuffer %s8
        \\%ptr_sc_s32 = OpTypePointer StorageBuffer %s32
        \\
    , .{});

    // Index-constant pool.
    for (pool[0..pn]) |v| try w.print(gpa, "%cu_{d} = OpConstant %u32 {d}\n", .{ v, v });

    // Cooperative-matrix types (scope Subgroup = %cu_3). A=16x32 use 0,
    // B=32x16 use 1, C=16x16 use 2. Accumulator initialised to zeros.
    try w.print(gpa,
        \\%bool = OpTypeBool
        \\%mat_a = OpTypeCooperativeMatrixKHR %s8 %cu_3 %cu_16 %cu_32 %cu_0
        \\%mat_b = OpTypeCooperativeMatrixKHR %s8 %cu_3 %cu_32 %cu_16 %cu_1
        \\%mat_c = OpTypeCooperativeMatrixKHR %s32 %cu_3 %cu_16 %cu_16 %cu_2
        \\%c_s32_0 = OpConstant %s32 0
        \\%c_acc0 = OpConstantComposite %mat_c %c_s32_0
        \\%ptr_fn_matc = OpTypePointer Function %mat_c
        \\%ptr_fn_u32 = OpTypePointer Function %u32
        \\
    , .{});

    // --- function -----------------------------------------------------------
    const nt_tiles = mt * nt;
    try w.print(gpa,
        \\%main = OpFunction %void None %fnvoid
        \\%entry = OpLabel
        \\
    , .{});
    // mt*nt accumulator vars + the k0 induction var (all in the entry block).
    for (0..nt_tiles) |i| try w.print(gpa, "%acc_{d} = OpVariable %ptr_fn_matc Function\n", .{i});
    try w.print(gpa,
        \\%k0_var = OpVariable %ptr_fn_u32 Function
        \\%gidv = OpLoad %v3u %gid
        \\%tile_c = OpCompositeExtract %u32 %gidv 0
        \\%tile_r = OpCompositeExtract %u32 %gidv 1
        \\
    , .{});
    try w.print(gpa, "%col0 = OpIMul %u32 %tile_c %cu_{d}\n", .{16 * nt});
    try w.print(gpa, "%row0 = OpIMul %u32 %tile_r %cu_{d}\n", .{16 * mt});

    // Push constants: {m, n, k, stride}. We use n (1), k (2), stride (3).
    for (0..4) |m| {
        try w.print(gpa, "%pptr_{d} = OpAccessChain %ptr_pc_u32 %vpush %cu_{d}\n", .{ m, m });
        try w.print(gpa, "%pval_{d} = OpLoad %u32 %pptr_{d}\n", .{ m, m });
    }

    // Per-tile constants. row = row0 + 16*mi; a_row_base = row*k;
    // c_row_n = row*n; col_n = col0 + 16*nj.
    for (0..mt) |mi| {
        try w.print(gpa, "%rowmi_{d} = OpIAdd %u32 %row0 %cu_{d}\n", .{ mi, 16 * mi });
        try w.print(gpa, "%arb_{d} = OpIMul %u32 %rowmi_{d} %pval_2\n", .{ mi, mi });
        try w.print(gpa, "%crn_{d} = OpIMul %u32 %rowmi_{d} %pval_1\n", .{ mi, mi });
    }
    for (0..nt) |nj| try w.print(gpa, "%coln_{d} = OpIAdd %u32 %col0 %cu_{d}\n", .{ nj, 16 * nj });

    for (0..nt_tiles) |i| try w.print(gpa, "OpStore %acc_{d} %c_acc0\n", .{i});
    try w.print(gpa,
        \\OpStore %k0_var %cu_0
        \\OpBranch %head
        \\%head = OpLabel
        \\OpLoopMerge %merge %cont None
        \\OpBranch %cond
        \\%cond = OpLabel
        \\%k0v = OpLoad %u32 %k0_var
        \\%cmp = OpULessThan %bool %k0v %pval_2
        \\OpBranchConditional %cmp %body %merge
        \\%body = OpLabel
        \\
    , .{});

    // Load mt A fragments and nt B fragments for this k-slab.
    for (0..mt) |mi| {
        try w.print(gpa, "%aoff_{d} = OpIAdd %u32 %arb_{d} %k0v\n", .{ mi, mi });
        try w.print(gpa, "%aptr_{d} = OpAccessChain %ptr_sa_s8 %va %cu_0 %aoff_{d}\n", .{ mi, mi });
        try w.print(gpa, "%ma_{d} = OpCooperativeMatrixLoadKHR %mat_a %aptr_{d} %cu_0 %pval_2\n", .{ mi, mi });
    }
    try w.print(gpa, "%b_rowmul = OpIMul %u32 %k0v %pval_3\n", .{});
    for (0..nt) |nj| {
        try w.print(gpa, "%boff_{d} = OpIAdd %u32 %b_rowmul %coln_{d}\n", .{ nj, nj });
        try w.print(gpa, "%bptr_{d} = OpAccessChain %ptr_sb_s8 %vb %cu_0 %boff_{d}\n", .{ nj, nj });
        try w.print(gpa, "%mb_{d} = OpCooperativeMatrixLoadKHR %mat_b %bptr_{d} %cu_0 %pval_3\n", .{ nj, nj });
    }
    // mt*nt MMAs, reusing the loaded fragments. Operands-mask 15 = A|B|C|Result
    // all signed.
    for (0..mt) |mi| {
        for (0..nt) |nj| {
            const ti = mi * nt + nj;
            try w.print(gpa, "%accin_{d} = OpLoad %mat_c %acc_{d}\n", .{ ti, ti });
            try w.print(gpa, "%accout_{d} = OpCooperativeMatrixMulAddKHR %mat_c %ma_{d} %mb_{d} %accin_{d} 15\n", .{ ti, mi, nj, ti });
            try w.print(gpa, "OpStore %acc_{d} %accout_{d}\n", .{ ti, ti });
        }
    }

    try w.print(gpa,
        \\OpBranch %cont
        \\%cont = OpLabel
        \\
    , .{});
    try w.print(gpa, "%k0n = OpIAdd %u32 %k0v %cu_32\n", .{}); // k0 += 32
    try w.print(gpa,
        \\OpStore %k0_var %k0n
        \\OpBranch %head
        \\%merge = OpLabel
        \\
    , .{});

    // Store each C tile.
    for (0..mt) |mi| {
        for (0..nt) |nj| {
            const ti = mi * nt + nj;
            try w.print(gpa, "%cbase_{d} = OpIAdd %u32 %crn_{d} %coln_{d}\n", .{ ti, mi, nj });
            try w.print(gpa, "%cptr_{d} = OpAccessChain %ptr_sc_s32 %vc %cu_0 %cbase_{d}\n", .{ ti, ti });
            try w.print(gpa, "%accfin_{d} = OpLoad %mat_c %acc_{d}\n", .{ ti, ti });
            try w.print(gpa, "OpCooperativeMatrixStoreKHR %cptr_{d} %accfin_{d} %cu_0 %pval_1\n", .{ ti, ti });
        }
    }
    try w.print(gpa,
        \\OpReturn
        \\OpFunctionEnd
        \\
    , .{});

    return sasm.assembleChecked(gpa, sasm.version_1_5, t.items);
}

/// Register tile (16x16 fragments per subgroup) for the int8 coop GEMM.
pub const i8_mt: u32 = 4;
pub const i8_nt: u32 = 4;

/// Route the DiT int8 GEMM through the shared-memory kernel below (vs the
/// register-tiled buildGemmI8). The shared kernel
/// stages s8 A/B through workgroup memory (no decode; half the bytes of the
/// fp8 f16 staging), so all fragment loads are ldmatrix-from-shared.
pub const i8_shared = true;

/// 8-warp (256-thread) variant of the shared int8 GEMM: 2x4 warp grid,
/// 8 accumulator fragments/warp = 64 s32/thread -> ~2 workgroups/SM (vs the
/// 4-warp config's 16 frags = 128 regs -> ~1 wg/SM). Occupancy lever for the
/// in-DiT matmul (int8 accumulators are forced s32 and can't shrink like fp8's
/// f16 accs, so more warps is the only way to raise occupancy).
pub const coop_i8_warps8 = false;

/// Double-buffer the shared int8 GEMM: issue the NEXT k-slab's global loads
/// (into registers) before the current slab's MMA section, so the ~400-cycle
/// global-load latency hides under tensor-core work. The int8 GEMM benches at
/// ~85 TF/s (~30% of the 3090's int8 tensor peak) single-buffered, the
/// single-buffer stall (barrier / stage / barrier / MMA, load latency exposed)
/// is the ceiling, not the MMA rate.
pub const coop_i8_double_buf = true;

/// Shared-memory staged int8 (s8*s8->s32) GEMM: `C(s32)[m][n] = A(s8)[m][k] @ B^T`
/// where B is the k-major s8 weight [k][stride] (same transposed layout as the
/// fp8/f16 paths). LocalSize (32,4) = 4 subgroups; each workgroup computes a
/// 128(m) x 128(n) tile of C. A 128x64 s8 tile of A and a 64x128 s8 tile of B
/// stage into ONE workgroup u32 array per k-step of 64 (single-buffered: barrier
/// / stage / barrier / MMA), then all cooperative fragment loads are
/// ldmatrix-from-shared. The shared array is u32-typed (staging is a plain u32
/// copy, no decode) and the s8 cooperative loads read it with u32-unit strides
/// (the standard int8-matrix-from-uint-buffer pattern). Each warp is a 2x2 grid
/// of 64x64 tiles (4 A-frags 16x32 x 4 B-frags 32x16 = 16 MMAs per 32-k, 2 ks
/// per step). s32 accumulators, phi-carried.
///
/// Bindings: 0 = B (weights, viewed u32), 1 = A (x, viewed u32), 2 = C (y, s32).
/// Push: {m, n, k, stride} u32. m/n multiples of 128, k a multiple of 64,
/// stride a multiple of 4.
pub fn buildGemmSharedI8(
    gpa: std.mem.Allocator,
    warps8: bool,
    fuse_scale: bool,
    double_buf: bool,
    c_h16: bool,
    /// s8 fragment shape from the device. K is 32 or 16: the 64-deep slab is then two
    /// or four k sub-steps, and the whole staging path is independent of the shape.
    frag_m: u32,
    frag_n: u32,
    frag_k: u32,
    /// Per-warp output tile. Same trade as the f16 GEMM: accumulators per lane are
    /// warp_m * warp_n / subgroup_size regardless of fragment size, so 64x64 is 128
    /// f32/lane — fine on a ~255-register thread, far past an Intel Xe lane at SIMD32.
    warp_tile_m: u32,
    warp_tile_n: u32,
) ![]align(4) u8 {
    std.debug.assert(!c_h16 or fuse_scale);
    std.debug.assert(frag_k == 16 or frag_k == 32);
    const K_STEP: u32 = 64;
    const KS: usize = K_STEP / frag_k; // k sub-steps per slab
    const NWARPS: u32 = if (warps8) 8 else 4;
    const THREADS: u32 = 32 * NWARPS;
    const WARP_N: u32 = NWARPS / 2; // warps along n
    const WARP_W: u32 = warp_tile_n; // n-cols per warp
    const WGN: u32 = WARP_N * WARP_W; // wg tile n width
    const A_ROWS: u32 = 2 * warp_tile_m; // wg tile m height (2 warp rows)
    const MT: u32 = warp_tile_m / frag_m;
    const NT: u32 = WARP_W / frag_n;
    // int8 packs 4 per u32, so a slab row of K_STEP is K_STEP/4 words.
    const A_ROW_U32: u32 = K_STEP / 4;
    const B_ROW_U32: u32 = WGN / 4;
    const A_U32: u32 = A_ROWS * A_ROW_U32; // B slab starts here (B_BASE)
    const SH_LEN: u32 = A_U32 + K_STEP * B_ROW_U32;
    const A_QUADS: u32 = A_U32 / THREADS; // u32/thread for A staging
    const B_QUADS: u32 = (K_STEP * B_ROW_U32) / THREADS; // for B staging
    // s32 values a lane holds per accumulator fragment, and the per-warp scratch the
    // fused-scale path stages a fragment through.
    const LANE_ELEMS: u32 = frag_m * frag_n / subgroup_lanes;
    const SCR_PER_WARP: u32 = frag_m * frag_n;
    std.debug.assert(warp_tile_m % frag_m == 0 and WARP_W % frag_n == 0);
    std.debug.assert(MT <= 8 and NT <= 8 and A_QUADS >= 1 and B_QUADS >= 1);

    const c_elem = if (c_h16) "f16" else if (fuse_scale) "f32" else "s32";

    var t: std.ArrayList(u8) = .empty;
    defer t.deinit(gpa);
    var em = Emit{ .w = &t, .gpa = gpa };

    // u32 index-constant pool, deduped by value and emitted in a fixed order;
    // referenced as `%cu_<v>`.
    var pool: [96]u32 = undefined;
    var pn: usize = 0;
    const addC = struct {
        fn f(p: []u32, n: *usize, v: u32) void {
            for (p[0..n.*]) |ex| if (ex == v) return;
            p[n.*] = v;
            n.* += 1;
        }
    }.f;
    for ([_]u32{ 0, 1, 2, 3, 4, 5, 8, 15, 16, 31, 32, 48, 64, 128, 256, 512, 768, 1024, 2048, 0x108 }) |v|
        addC(&pool, &pn, v);
    for (0..@max(A_QUADS, B_QUADS)) |tt| addC(&pool, &pn, @intCast(tt * THREADS));
    for (0..MT) |mi| addC(&pool, &pn, @intCast(mi * frag_m * A_ROW_U32));
    for (0..NT) |nj| addC(&pool, &pn, @intCast(nj * frag_n / 4));
    addC(&pool, &pn, WARP_W / 4);
    // Fragment shape, wg tile and slab strides, all referenced as %cu_<value>.
    for ([_]u32{ frag_m, frag_n, WGN, A_ROWS, A_ROW_U32, B_ROW_U32, SCR_PER_WARP, A_U32, warp_tile_m, warp_tile_m * A_ROW_U32 }) |v|
        addC(&pool, &pn, v);
    for (0..KS) |ks| {
        addC(&pool, &pn, @intCast(ks * frag_k * B_ROW_U32));
        addC(&pool, &pn, @intCast(ks * frag_k / 4));
    }
    addC(&pool, &pn, frag_k);
    addC(&pool, &pn, std.math.log2_int(u32, B_ROW_U32));
    addC(&pool, &pn, B_ROW_U32 - 1);
    addC(&pool, &pn, std.math.log2_int(u32, frag_n));
    addC(&pool, &pn, frag_n - 1);
    for (0..MT) |mi| addC(&pool, &pn, @intCast(mi * frag_m * A_ROW_U32));
    for (0..MT) |mi| addC(&pool, &pn, @intCast(mi * frag_m));
    for (0..NT) |nj| addC(&pool, &pn, @intCast(nj * frag_n));
    if (fuse_scale) {
        addC(&pool, &pn, NWARPS * SCR_PER_WARP);
        for (0..LANE_ELEMS) |i| addC(&pool, &pn, @intCast(i * subgroup_lanes));
    }

    // --- header ---
    try em.line("OpCapability Shader", .{});
    try em.line("OpCapability Int8", .{});
    if (c_h16) try em.line("OpCapability Float16", .{});
    try em.line("OpCapability VulkanMemoryModel", .{});
    try em.line("OpCapability CooperativeMatrixKHR", .{});
    try em.line("OpExtension \"SPV_KHR_cooperative_matrix\"", .{});
    try em.line("OpExtension \"SPV_KHR_vulkan_memory_model\"", .{});
    try em.line("OpMemoryModel Logical Vulkan", .{});
    if (fuse_scale)
        try em.line("OpEntryPoint GLCompute %main \"main\" %gid %lid %vb %va %vc %vpush %vsh %vscale %vscr", .{})
    else
        try em.line("OpEntryPoint GLCompute %main \"main\" %gid %lid %vb %va %vc %vpush %vsh", .{});
    try em.line("OpExecutionMode %main LocalSize 32 {d} 1", .{NWARPS});

    // --- decorations ---
    try em.line("OpDecorate %gid BuiltIn WorkgroupId", .{});
    try em.line("OpDecorate %lid BuiltIn LocalInvocationId", .{});
    try em.line("OpDecorate %arr_u32 ArrayStride 4", .{});
    try em.line("OpDecorate %arr_s32 ArrayStride {d}", .{@as(u32, if (c_h16) 2 else 4)});
    for ([_][]const u8{ "sb", "sa", "sc" }) |s| {
        try em.line("OpDecorate %{s} Block", .{s});
        try em.line("OpMemberDecorate %{s} 0 Offset 0", .{s});
    }
    try em.line("OpDecorate %push Block", .{});
    for (0..4) |m| try em.line("OpMemberDecorate %push {d} Offset {d}", .{ m, m * 4 });
    for ([_][]const u8{ "vb", "va", "vc" }, 0..) |v, b| {
        try em.line("OpDecorate %{s} DescriptorSet 0", .{v});
        try em.line("OpDecorate %{s} Binding {d}", .{ v, b });
    }
    if (fuse_scale) {
        try em.line("OpDecorate %arr_f32 ArrayStride 4", .{});
        try em.line("OpDecorate %scale Block", .{});
        try em.line("OpMemberDecorate %scale 0 Offset 0", .{});
        try em.line("OpDecorate %vscale DescriptorSet 0", .{});
        try em.line("OpDecorate %vscale Binding 3", .{});
    }

    // --- types / constants ---
    try em.line("%void = OpTypeVoid", .{});
    try em.line("%fnvoid = OpTypeFunction %void", .{});
    try em.line("%u32 = OpTypeInt 32 0", .{});
    try em.line("%s8 = OpTypeInt 8 1", .{});
    try em.line("%s32 = OpTypeInt 32 1", .{});
    try em.line("%bool = OpTypeBool", .{});
    try em.line("%v3u = OpTypeVector %u32 3", .{});
    try em.line("%ptr_in_v3 = OpTypePointer Input %v3u", .{});
    try em.line("%gid = OpVariable %ptr_in_v3 Input", .{});
    try em.line("%lid = OpVariable %ptr_in_v3 Input", .{});
    if (fuse_scale) try em.line("%f32 = OpTypeFloat 32", .{});
    if (c_h16) try em.line("%f16 = OpTypeFloat 16", .{});
    try em.line("%arr_u32 = OpTypeRuntimeArray %u32", .{});
    try em.line("%arr_s32 = OpTypeRuntimeArray %{s}", .{c_elem});
    try em.line("%sb = OpTypeStruct %arr_u32", .{});
    try em.line("%sa = OpTypeStruct %arr_u32", .{});
    try em.line("%sc = OpTypeStruct %arr_s32", .{});
    try em.line("%ptr_sb = OpTypePointer StorageBuffer %sb", .{});
    try em.line("%ptr_sa = OpTypePointer StorageBuffer %sa", .{});
    try em.line("%ptr_sc = OpTypePointer StorageBuffer %sc", .{});
    try em.line("%vb = OpVariable %ptr_sb StorageBuffer", .{});
    try em.line("%va = OpVariable %ptr_sa StorageBuffer", .{});
    try em.line("%vc = OpVariable %ptr_sc StorageBuffer", .{});
    try em.line("%ptr_sb_u32 = OpTypePointer StorageBuffer %u32", .{});
    try em.line("%ptr_sa_u32 = OpTypePointer StorageBuffer %u32", .{});
    try em.line("%ptr_sc_s32 = OpTypePointer StorageBuffer %{s}", .{c_elem});
    try em.line("%push = OpTypeStruct %u32 %u32 %u32 %u32", .{});
    try em.line("%ptr_push = OpTypePointer PushConstant %push", .{});
    try em.line("%vpush = OpVariable %ptr_push PushConstant", .{});
    try em.line("%ptr_pc_u32 = OpTypePointer PushConstant %u32", .{});
    if (fuse_scale) {
        try em.line("%arr_f32 = OpTypeRuntimeArray %f32", .{});
        try em.line("%scale = OpTypeStruct %arr_f32", .{});
        try em.line("%ptr_scale = OpTypePointer StorageBuffer %scale", .{});
        try em.line("%vscale = OpVariable %ptr_scale StorageBuffer", .{});
        try em.line("%ptr_scale_f32 = OpTypePointer StorageBuffer %f32", .{});
        try em.line("%c_scrlen = OpConstant %u32 {d}", .{NWARPS * SCR_PER_WARP});
        try em.line("%scr = OpTypeArray %s32 %c_scrlen", .{});
        try em.line("%ptr_wg_scr = OpTypePointer Workgroup %scr", .{});
        try em.line("%vscr = OpVariable %ptr_wg_scr Workgroup", .{});
        try em.line("%ptr_wg_s32 = OpTypePointer Workgroup %s32", .{});
    }
    try em.line("%c_shlen = OpConstant %u32 {d}", .{SH_LEN});
    try em.line("%sh = OpTypeArray %u32 %c_shlen", .{});
    try em.line("%ptr_wg_sh = OpTypePointer Workgroup %sh", .{});
    try em.line("%vsh = OpVariable %ptr_wg_sh Workgroup", .{});
    try em.line("%ptr_wg_u32 = OpTypePointer Workgroup %u32", .{});

    for (pool[0..pn]) |v| try em.line("%cu_{d} = OpConstant %u32 {d}", .{ v, v });

    try em.line("%mat_a = OpTypeCooperativeMatrixKHR %s8 %cu_3 %cu_{d} %cu_{d} %cu_0", .{ frag_m, frag_k });
    try em.line("%mat_b = OpTypeCooperativeMatrixKHR %s8 %cu_3 %cu_{d} %cu_{d} %cu_1", .{ frag_k, frag_n });
    try em.line("%mat_c = OpTypeCooperativeMatrixKHR %s32 %cu_3 %cu_{d} %cu_{d} %cu_2", .{ frag_m, frag_n });
    try em.line("%c_s32_0 = OpConstant %s32 0", .{});
    try em.line("%c_acc0 = OpConstantComposite %mat_c %c_s32_0", .{});

    // --- function ---
    try em.line("%main = OpFunction %void None %fnvoid", .{});
    try em.line("%entry = OpLabel", .{});

    const gidv = em.id();
    try em.line("%t{d} = OpLoad %v3u %gid", .{gidv});
    const tile_c = em.id();
    try em.line("%t{d} = OpCompositeExtract %u32 %t{d} 0", .{ tile_c, gidv });
    const tile_r = em.id();
    try em.line("%t{d} = OpCompositeExtract %u32 %t{d} 1", .{ tile_r, gidv });
    const col0 = em.id();
    try em.line("%t{d} = OpIMul %u32 %t{d} %cu_{d}", .{ col0, tile_c, WGN });
    const row0 = em.id();
    try em.line("%t{d} = OpIMul %u32 %t{d} %cu_{d}", .{ row0, tile_r, A_ROWS });

    const lidv = em.id();
    try em.line("%t{d} = OpLoad %v3u %lid", .{lidv});
    const lx = em.id();
    try em.line("%t{d} = OpCompositeExtract %u32 %t{d} 0", .{ lx, lidv });
    const ly = em.id();
    try em.line("%t{d} = OpCompositeExtract %u32 %t{d} 1", .{ ly, lidv });
    const lymul = em.id();
    try em.line("%t{d} = OpIMul %u32 %t{d} %cu_32", .{ lymul, ly });
    const flat = em.id();
    try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ flat, lymul, lx });

    // push values: {m, n, k, stride}.
    const pnames = [_][]const u8{ "pm", "pn", "pk", "pstride" };
    for (0..4) |m| {
        const pptr = em.id();
        try em.line("%t{d} = OpAccessChain %ptr_pc_u32 %vpush %cu_{d}", .{ pptr, m });
        try em.line("%{s} = OpLoad %u32 %t{d}", .{ pnames[m], pptr });
    }

    const warp_m = em.id();
    try em.line("%t{d} = OpBitwiseAnd %u32 %t{d} %cu_1", .{ warp_m, ly });
    const warp_n = em.id();
    try em.line("%t{d} = OpShiftRightLogical %u32 %t{d} %cu_1", .{ warp_n, ly });
    const a_warp = em.id();
    try em.line("%t{d} = OpIMul %u32 %t{d} %cu_{d}", .{ a_warp, warp_m, warp_tile_m * A_ROW_U32 });
    const b_warp = em.id();
    try em.line("%t{d} = OpIMul %u32 %t{d} %cu_{d}", .{ b_warp, warp_n, WARP_W / 4 });
    const wm64 = em.id();
    try em.line("%t{d} = OpIMul %u32 %t{d} %cu_{d}", .{ wm64, warp_m, warp_tile_m });
    const c_row0 = em.id();
    try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ c_row0, row0, wm64 });
    const wn64 = em.id();
    try em.line("%t{d} = OpIMul %u32 %t{d} %cu_{d}", .{ wn64, warp_n, WARP_W });
    const c_col0 = em.id();
    try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ c_col0, col0, wn64 });

    // A staging index precompute.
    var a_shidx: [16]u32 = undefined;
    var a_rowk: [16]u32 = undefined;
    var a_kq: [16]u32 = undefined;
    for (0..A_QUADS) |tt| {
        var q = flat;
        if (tt > 0) {
            const qn = em.id();
            try em.line("%t{d} = OpIAdd %u32 %t{d} %cu_{d}", .{ qn, flat, tt * THREADS });
            q = qn;
        }
        a_shidx[tt] = q;
        const row = em.id();
        try em.line("%t{d} = OpShiftRightLogical %u32 %t{d} %cu_4", .{ row, q });
        a_kq[tt] = em.id();
        try em.line("%t{d} = OpBitwiseAnd %u32 %t{d} %cu_15", .{ a_kq[tt], q });
        const grow = em.id();
        try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ grow, row0, row });
        a_rowk[tt] = em.id();
        try em.line("%t{d} = OpIMul %u32 %t{d} %pk", .{ a_rowk[tt], grow });
    }
    // B staging index precompute.
    var b_shidx: [16]u32 = undefined;
    var b_krow: [16]u32 = undefined;
    var b_cq: [16]u32 = undefined;
    for (0..B_QUADS) |tt| {
        var q = flat;
        if (tt > 0) {
            const qn = em.id();
            try em.line("%t{d} = OpIAdd %u32 %t{d} %cu_{d}", .{ qn, flat, tt * THREADS });
            q = qn;
        }
        b_shidx[tt] = q;
        // Split the flat staging index by the B slab's ROW WIDTH in u32 (WGN/4), which
        // shrinks with the wg tile. The A split above uses K_STEP/4, which does not.
        b_krow[tt] = em.id();
        try em.line("%t{d} = OpShiftRightLogical %u32 %t{d} %cu_{d}", .{ b_krow[tt], q, std.math.log2_int(u32, B_ROW_U32) });
        b_cq[tt] = em.id();
        try em.line("%t{d} = OpBitwiseAnd %u32 %t{d} %cu_{d}", .{ b_cq[tt], q, B_ROW_U32 - 1 });
    }

    const DB = struct {
        aq: usize,
        bq: usize,
        a_rowk: [16]u32,
        a_kq: [16]u32,
        a_shidx: [16]u32,
        b_krow: [16]u32,
        b_cq: [16]u32,
        b_shidx: [16]u32,
        /// Base of the B slab in the shared array (= A_U32), needed because the staging
        /// helper writes B after the whole A slab and that offset moves with the tile.
        a_u32: u32,
        col0: u32,
        fn load(st: @This(), e: *Emit, kb: []const u8) ![32]u32 {
            var regs: [32]u32 = undefined;
            for (0..st.aq) |tt| {
                const gs8 = e.id();
                try e.line("%t{d} = OpIAdd %u32 %t{d} {s}", .{ gs8, st.a_rowk[tt], kb });
                const gu = e.id();
                try e.line("%t{d} = OpShiftRightLogical %u32 %t{d} %cu_2", .{ gu, gs8 });
                const gidx = e.id();
                try e.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ gidx, gu, st.a_kq[tt] });
                const gptr = e.id();
                try e.line("%t{d} = OpAccessChain %ptr_sa_u32 %va %cu_0 %t{d}", .{ gptr, gidx });
                regs[tt] = e.id();
                try e.line("%t{d} = OpLoad %u32 %t{d}", .{ regs[tt], gptr });
            }
            for (0..st.bq) |tt| {
                const kk = e.id();
                try e.line("%t{d} = OpIAdd %u32 {s} %t{d}", .{ kk, kb, st.b_krow[tt] });
                const kmul = e.id();
                try e.line("%t{d} = OpIMul %u32 %t{d} %pstride", .{ kmul, kk });
                const gs8 = e.id();
                try e.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ gs8, kmul, st.col0 });
                const gu = e.id();
                try e.line("%t{d} = OpShiftRightLogical %u32 %t{d} %cu_2", .{ gu, gs8 });
                const gidx = e.id();
                try e.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ gidx, gu, st.b_cq[tt] });
                const gptr = e.id();
                try e.line("%t{d} = OpAccessChain %ptr_sb_u32 %vb %cu_0 %t{d}", .{ gptr, gidx });
                regs[16 + tt] = e.id();
                try e.line("%t{d} = OpLoad %u32 %t{d}", .{ regs[16 + tt], gptr });
            }
            return regs;
        }
        fn store(st: @This(), e: *Emit, regs: [32]u32) !void {
            for (0..st.aq) |tt| {
                const sptr = e.id();
                try e.line("%t{d} = OpAccessChain %ptr_wg_u32 %vsh %t{d}", .{ sptr, st.a_shidx[tt] });
                try e.line("OpStore %t{d} %t{d}", .{ sptr, regs[tt] });
            }
            for (0..st.bq) |tt| {
                const sidx = e.id();
                try e.line("%t{d} = OpIAdd %u32 %t{d} %cu_{d}", .{ sidx, st.b_shidx[tt], st.a_u32 });
                const sptr = e.id();
                try e.line("%t{d} = OpAccessChain %ptr_wg_u32 %vsh %t{d}", .{ sptr, sidx });
                try e.line("OpStore %t{d} %t{d}", .{ sptr, regs[16 + tt] });
            }
        }
    };
    const db: DB = .{
        .aq = A_QUADS,
        .bq = B_QUADS,
        .a_rowk = a_rowk,
        .a_kq = a_kq,
        .a_shidx = a_shidx,
        .b_krow = b_krow,
        .b_cq = b_cq,
        .b_shidx = b_shidx,
        .a_u32 = A_U32,
        .col0 = col0,
    };

    // Pre-allocate phi-carried ids (k0 induction + accumulators), referenced in
    // the head-block phis before their defining instructions.
    const k0n = em.id();
    var acc_next: [8][8]u32 = undefined;
    for (0..MT) |mi| for (0..NT) |nj| {
        acc_next[mi][nj] = em.id();
    };

    if (double_buf) {
        const regs0 = try db.load(&em, "%cu_0");
        try db.store(&em, regs0);
        try em.line("OpControlBarrier %cu_2 %cu_2 %cu_264", .{});
    }

    try em.line("OpBranch %head", .{});
    try em.line("%head = OpLabel", .{});
    const k0v = em.id();
    try em.line("%t{d} = OpPhi %u32 %cu_0 %entry %t{d} %cont", .{ k0v, k0n });
    var acc_phi: [8][8]u32 = undefined;
    for (0..MT) |mi| for (0..NT) |nj| {
        acc_phi[mi][nj] = em.id();
        try em.line("%t{d} = OpPhi %mat_c %c_acc0 %entry %t{d} %cont", .{ acc_phi[mi][nj], acc_next[mi][nj] });
    };
    try em.line("OpLoopMerge %merge %cont None", .{});
    try em.line("OpBranch %cond", .{});
    try em.line("%cond = OpLabel", .{});
    const cmp = em.id();
    try em.line("%t{d} = OpULessThan %bool %t{d} %pk", .{ cmp, k0v });
    try em.line("OpBranchConditional %t{d} %body %merge", .{cmp});
    try em.line("%body = OpLabel", .{});

    var regs_next: [32]u32 = undefined;
    if (!double_buf) {
        try em.line("OpControlBarrier %cu_2 %cu_2 %cu_264", .{});
        const k0v_name = try gpa.print("%t{d}", .{k0v});
        defer gpa.free(k0v_name);
        const regs = try db.load(&em, k0v_name);
        try db.store(&em, regs);
        try em.line("OpControlBarrier %cu_2 %cu_2 %cu_264", .{});
    } else {
        const kb = em.id();
        try em.line("%t{d} = OpIAdd %u32 %t{d} %cu_64", .{ kb, k0v });
        const ok = em.id();
        try em.line("%t{d} = OpULessThan %bool %t{d} %pk", .{ ok, kb });
        const kbc = em.id();
        try em.line("%t{d} = OpSelect %u32 %t{d} %t{d} %cu_0", .{ kbc, ok, kb });
        const kbc_name = try gpa.print("%t{d}", .{kbc});
        defer gpa.free(kbc_name);
        regs_next = try db.load(&em, kbc_name);
    }

    // MMA: KS sub-steps of frag_k each, reading the current shared slab.
    var acc_cur = acc_phi;
    for (0..KS) |ks| {
        var ma: [8]u32 = undefined;
        for (0..MT) |mi| {
            const off1 = em.id();
            try em.line("%t{d} = OpIAdd %u32 %t{d} %cu_{d}", .{ off1, a_warp, mi * frag_m * A_ROW_U32 });
            const off = em.id();
            try em.line("%t{d} = OpIAdd %u32 %t{d} %cu_{d}", .{ off, off1, ks * frag_k / 4 });
            const aptr = em.id();
            try em.line("%t{d} = OpAccessChain %ptr_wg_u32 %vsh %t{d}", .{ aptr, off });
            ma[mi] = em.id();
            try em.line("%t{d} = OpCooperativeMatrixLoadKHR %mat_a %t{d} %cu_0 %cu_{d}", .{ ma[mi], aptr, A_ROW_U32 });
        }
        for (0..NT) |nj| {
            const off1 = em.id();
            try em.line("%t{d} = OpIAdd %u32 %cu_{d} %cu_{d}", .{ off1, A_U32, ks * frag_k * B_ROW_U32 });
            const off2 = em.id();
            try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ off2, off1, b_warp });
            const off = em.id();
            try em.line("%t{d} = OpIAdd %u32 %t{d} %cu_{d}", .{ off, off2, nj * frag_n / 4 });
            const bptr = em.id();
            try em.line("%t{d} = OpAccessChain %ptr_wg_u32 %vsh %t{d}", .{ bptr, off });
            const mb = em.id();
            try em.line("%t{d} = OpCooperativeMatrixLoadKHR %mat_b %t{d} %cu_0 %cu_{d}", .{ mb, bptr, B_ROW_U32 });
            for (0..MT) |mi| {
                const acc_out = if (ks == KS - 1) acc_next[mi][nj] else em.id();
                try em.line("%t{d} = OpCooperativeMatrixMulAddKHR %mat_c %t{d} %t{d} %t{d} 15", .{ acc_out, ma[mi], mb, acc_cur[mi][nj] });
                acc_cur[mi][nj] = acc_out;
            }
        }
    }

    if (double_buf) {
        try em.line("OpControlBarrier %cu_2 %cu_2 %cu_264", .{});
        try db.store(&em, regs_next);
        try em.line("OpControlBarrier %cu_2 %cu_2 %cu_264", .{});
    }
    try em.line("OpBranch %cont", .{});
    try em.line("%cont = OpLabel", .{});
    try em.line("%t{d} = OpIAdd %u32 %t{d} %cu_64", .{ k0n, k0v });
    try em.line("OpBranch %head", .{});

    try em.line("%merge = OpLabel", .{});
    if (!fuse_scale) {
        for (0..MT) |mi| {
            const rowmi = em.id();
            try em.line("%t{d} = OpIAdd %u32 %t{d} %cu_{d}", .{ rowmi, c_row0, mi * frag_m });
            const rowmul = em.id();
            try em.line("%t{d} = OpIMul %u32 %t{d} %pn", .{ rowmul, rowmi });
            for (0..NT) |nj| {
                const ccol = em.id();
                try em.line("%t{d} = OpIAdd %u32 %t{d} %cu_{d}", .{ ccol, c_col0, nj * frag_n });
                const cbase = em.id();
                try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ cbase, rowmul, ccol });
                const cptr = em.id();
                try em.line("%t{d} = OpAccessChain %ptr_sc_s32 %vc %cu_0 %t{d}", .{ cptr, cbase });
                try em.line("OpCooperativeMatrixStoreKHR %t{d} %t{d} %cu_0 %pn", .{ cptr, acc_phi[mi][nj] });
            }
        }
    } else {
        const scr_base = em.id();
        try em.line("%t{d} = OpIMul %u32 %t{d} %cu_{d}", .{ scr_base, ly, SCR_PER_WARP });
        for (0..MT) |mi| {
            const rowmi = em.id();
            try em.line("%t{d} = OpIAdd %u32 %t{d} %cu_{d}", .{ rowmi, c_row0, mi * frag_m });
            const rowmul = em.id();
            try em.line("%t{d} = OpIMul %u32 %t{d} %pn", .{ rowmul, rowmi });
            for (0..NT) |nj| {
                const ccol = em.id();
                try em.line("%t{d} = OpIAdd %u32 %t{d} %cu_{d}", .{ ccol, c_col0, nj * frag_n });
                const scrptr = em.id();
                try em.line("%t{d} = OpAccessChain %ptr_wg_s32 %vscr %t{d}", .{ scrptr, scr_base });
                try em.line("OpCooperativeMatrixStoreKHR %t{d} %t{d} %cu_0 %cu_{d}", .{ scrptr, acc_phi[mi][nj], frag_n });
                try em.line("OpControlBarrier %cu_2 %cu_2 %cu_264", .{});
                for (0..LANE_ELEMS) |i| {
                    var elem = lx;
                    if (i > 0) {
                        const en = em.id();
                        try em.line("%t{d} = OpIAdd %u32 %t{d} %cu_{d}", .{ en, lx, i * 32 });
                        elem = en;
                    }
                    // The fragment sits in scratch row-major at width frag_n, so its
                    // index splits by frag_n -- this is what maps a value back to the
                    // row and column whose scales get applied.
                    const lrow = em.id();
                    try em.line("%t{d} = OpShiftRightLogical %u32 %t{d} %cu_{d}", .{ lrow, elem, std.math.log2_int(u32, frag_n) });
                    const lcol = em.id();
                    try em.line("%t{d} = OpBitwiseAnd %u32 %t{d} %cu_{d}", .{ lcol, elem, frag_n - 1 });
                    const grow = em.id();
                    try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ grow, rowmi, lrow });
                    const gcol = em.id();
                    try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ gcol, ccol, lcol });
                    const sidx = em.id();
                    try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ sidx, scr_base, elem });
                    const sptr = em.id();
                    try em.line("%t{d} = OpAccessChain %ptr_wg_s32 %vscr %t{d}", .{ sptr, sidx });
                    const s32v = em.id();
                    try em.line("%t{d} = OpLoad %s32 %t{d}", .{ s32v, sptr });
                    const fv = em.id();
                    try em.line("%t{d} = OpConvertSToF %f32 %t{d}", .{ fv, s32v });
                    const aptr = em.id();
                    try em.line("%t{d} = OpAccessChain %ptr_scale_f32 %vscale %cu_0 %t{d}", .{ aptr, grow });
                    const asv = em.id();
                    try em.line("%t{d} = OpLoad %f32 %t{d}", .{ asv, aptr });
                    const widx = em.id();
                    try em.line("%t{d} = OpIAdd %u32 %pm %t{d}", .{ widx, gcol });
                    const wptr = em.id();
                    try em.line("%t{d} = OpAccessChain %ptr_scale_f32 %vscale %cu_0 %t{d}", .{ wptr, widx });
                    const wsv = em.id();
                    try em.line("%t{d} = OpLoad %f32 %t{d}", .{ wsv, wptr });
                    const prod = em.id();
                    try em.line("%t{d} = OpFMul %f32 %t{d} %t{d}", .{ prod, asv, wsv });
                    const yv = em.id();
                    try em.line("%t{d} = OpFMul %f32 %t{d} %t{d}", .{ yv, fv, prod });
                    const lrowmul = em.id();
                    try em.line("%t{d} = OpIMul %u32 %t{d} %pn", .{ lrowmul, lrow });
                    const yb = em.id();
                    try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ yb, rowmul, lrowmul });
                    const yidx = em.id();
                    try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ yidx, yb, gcol });
                    const yptr = em.id();
                    try em.line("%t{d} = OpAccessChain %ptr_sc_s32 %vc %cu_0 %t{d}", .{ yptr, yidx });
                    if (c_h16) {
                        const yh = em.id();
                        try em.line("%t{d} = OpFConvert %f16 %t{d}", .{ yh, yv });
                        try em.line("OpStore %t{d} %t{d}", .{ yptr, yh });
                    } else {
                        try em.line("OpStore %t{d} %t{d}", .{ yptr, yv });
                    }
                }
                try em.line("OpControlBarrier %cu_2 %cu_2 %cu_264", .{});
            }
        }
    }
    try em.line("OpReturn", .{});
    try em.line("OpFunctionEnd", .{});

    return sasm.assembleChecked(gpa, sasm.version_1_5, t.items);
}

/// Groups per chunk for `buildFusedPrepI8` at `cols`: the largest divisor of the group
/// count whose f32 rows fit the device's `max_shared` bytes beside the per-lane maxes,
/// with at most four chunks (each is emitted twice) and at most eight output words a
/// lane (`PrepI8Emit.hold`). Null: no build, the 3-pass chain runs.
/// The tallest `buildIntWoPack` tile whose shared [rows][257] plus row scales fit.
pub fn woPackRows(max_shared: u64) ?u32 {
    var r: u32 = 32;
    while (r >= 8) : (r /= 2) if (@as(u64, r) * 258 * 4 <= max_shared) return r;
    return null;
}

pub fn fusedPrepChunk(cols: usize, max_shared: u64) ?u32 {
    if (cols == 0 or cols % 256 != 0) return null;
    const ng: u32 = @intCast(cols / 256);
    var ch: u32 = ng;
    while (ch > 0) : (ch -= 1) {
        if (ng % ch != 0) continue;
        if (@as(u64, ch * 257 + prepLanes(ch) + 1) * 4 > max_shared) continue;
        if (ch * 64 / prepLanes(ch) > 8) continue;
        return if (ng / ch <= 4) ch else null;
    }
    return null;
}

/// How `buildFusedPrepI8` splits a row: `nc` chunks of `ch` groups on `wg` lanes. Padded
/// when no chunk divides the row evenly (`fusedPrepChunk` is null): 256 lanes, chunks a
/// multiple of four groups, and the last one running past the row, whose loads read zero
/// and whose stores are skipped.
pub const PrepPlan = struct { ch: u32, nc: u32, wg: u32, padded: bool };

pub fn fusedPrepPlan(cols: usize, max_shared: u64) ?PrepPlan {
    if (cols == 0 or cols % 256 != 0) return null;
    const ng: u32 = @intCast(cols / 256);
    if (fusedPrepChunk(cols, max_shared)) |ch| return .{ .ch = ch, .nc = ng / ch, .wg = prepLanes(ch), .padded = false };
    var nc: u32 = 1;
    while (nc <= 4) : (nc += 1) {
        const ch = std.mem.alignForward(u32, std.math.divCeil(u32, ng, nc) catch unreachable, 4);
        // Eight output words a lane at most (`PrepI8Emit.hold`).
        if (ch > 32) continue;
        if (@as(u64, ch * 257 + 256 + 1) * 4 > max_shared) continue;
        return .{ .ch = ch, .nc = std.math.divCeil(u32, ng, ch) catch unreachable, .wg = 256, .padded = true };
    }
    return null;
}

/// Lanes per workgroup at `ch` groups a chunk: 64 times the largest d <= 4 dividing `ch`,
/// so every loop's trip count (`ch * 64` butterflies a stage, `ch * 64` output words)
/// divides evenly.
fn prepLanes(ch: u32) u32 {
    const d: u32 = if (ch % 4 == 0) 4 else if (ch % 3 == 0) 3 else if (ch % 2 == 0) 2 else 1;
    return 64 * d;
}

/// Stage B, fused int8 prep: rotate (radix-4 FWHT over each 256-wide group), per-row
/// abs-max and quantize in one workgroup per row, so the rotated row never reaches
/// DRAM. Hand-assembled because Zig-emitted workgroup kernels DEVICE_LOST on the NVIDIA
/// driver. Bindings: 0=x (f32 [m][cols]), 1=x_i8 (u32 [m][cols/4], 4 per word),
/// 2=scale (f32 out [m]). Dispatch m workgroups.
///
/// All f32, which is what keeps it equal to `ops.matmul.emulateActQuant`. Every lane
/// works every phase: each radix-4 stage spreads its butterflies over the workgroup with
/// a barrier between stages, the last one normalizes and keeps a running abs-max, and a
/// tree reduces the lanes' maxes. A row too wide for shared memory at f32 goes in chunks
/// of groups, twice: once for the abs-max, once to quantize.
pub fn buildFusedPrepI8(gpa: std.mem.Allocator, cols: u32, max_shared: u64) ![]align(4) u8 {
    const NG: u32 = cols / 256;
    const PAD: u32 = 257; // lane t hits bank (t*257)%32 = t
    const plan = fusedPrepPlan(cols, max_shared) orelse return error.Unsupported;
    const CH: u32 = plan.ch;
    const NC: u32 = plan.nc;
    const WG: u32 = plan.wg;
    const GMAX: u32 = CH * PAD; // [WG] per-lane abs-maxes
    const INV: u32 = GMAX + WG;
    const SH_LEN: u32 = INV + 1;
    const LOADS: u32 = CH * 256 / WG;
    const WORDS: u32 = CH * 64 / WG;
    const BF: u32 = CH * 64 / WG;

    var t: std.ArrayList(u8) = .empty;
    defer t.deinit(gpa);
    var em = Emit{ .w = &t, .gpa = gpa };

    var arena_inst = std.heap.ArenaAllocator.init(gpa);
    defer arena_inst.deinit();
    const ar = arena_inst.allocator();

    var pool: [96]u32 = undefined;
    var pn: usize = 0;
    const addC = struct {
        fn f(p: []u32, n: *usize, v: u32) void {
            for (p[0..n.*]) |ex| if (ex == v) return;
            p[n.*] = v;
            n.* += 1;
        }
    }.f;
    for ([_]u32{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 15, 16, 24, 32, 48, 63, 64, 128, 192, 255, 256, PAD, 264, CH, NG, GMAX, INV, WG, LOADS, WORDS, BF, cols, cols / 4 }) |v|
        addC(&pool, &pn, v);
    for ([_]u32{ 1, 2, 4, 8, 16, 32, 64, 128 }) |v| addC(&pool, &pn, v);
    for (0..NC) |c| {
        addC(&pool, &pn, @intCast(c * CH * 256));
        addC(&pool, &pn, @intCast(c * CH * 64));
    }

    // --- header ---
    try em.line("OpCapability Shader", .{});
    try em.line("OpCapability VulkanMemoryModel", .{});
    try em.line("OpExtension \"SPV_KHR_vulkan_memory_model\"", .{});
    try em.line("%ext = OpExtInstImport \"GLSL.std.450\"", .{});
    try em.line("OpMemoryModel Logical Vulkan", .{});
    try em.line("OpEntryPoint GLCompute %main \"main\" %gid %lid %vx %vq %vs %vsh", .{});
    try em.line("OpExecutionMode %main LocalSize {d} 1 1", .{WG});

    // --- decorations ---
    try em.line("OpDecorate %gid BuiltIn WorkgroupId", .{});
    try em.line("OpDecorate %lid BuiltIn LocalInvocationId", .{});
    try em.line("OpDecorate %arr_f32 ArrayStride 4", .{});
    try em.line("OpDecorate %arr_u32 ArrayStride 4", .{});
    for ([_][]const u8{ "sx", "sq", "ss" }) |s| {
        try em.line("OpDecorate %{s} Block", .{s});
        try em.line("OpMemberDecorate %{s} 0 Offset 0", .{s});
    }
    for ([_][]const u8{ "vx", "vq", "vs" }, 0..) |v, b| {
        try em.line("OpDecorate %{s} DescriptorSet 0", .{v});
        try em.line("OpDecorate %{s} Binding {d}", .{ v, b });
    }

    // --- types / constants ---
    try em.line("%void = OpTypeVoid", .{});
    try em.line("%fnvoid = OpTypeFunction %void", .{});
    try em.line("%u32 = OpTypeInt 32 0", .{});
    try em.line("%s32 = OpTypeInt 32 1", .{});
    try em.line("%f32 = OpTypeFloat 32", .{});
    try em.line("%bool = OpTypeBool", .{});
    try em.line("%v3u = OpTypeVector %u32 3", .{});
    try em.line("%ptr_in_v3 = OpTypePointer Input %v3u", .{});
    try em.line("%gid = OpVariable %ptr_in_v3 Input", .{});
    try em.line("%lid = OpVariable %ptr_in_v3 Input", .{});
    try em.line("%arr_f32 = OpTypeRuntimeArray %f32", .{});
    try em.line("%arr_u32 = OpTypeRuntimeArray %u32", .{});
    try em.line("%sx = OpTypeStruct %arr_f32", .{});
    try em.line("%sq = OpTypeStruct %arr_u32", .{});
    try em.line("%ss = OpTypeStruct %arr_f32", .{});
    try em.line("%ptr_sx = OpTypePointer StorageBuffer %sx", .{});
    try em.line("%ptr_sq = OpTypePointer StorageBuffer %sq", .{});
    try em.line("%ptr_ss = OpTypePointer StorageBuffer %ss", .{});
    try em.line("%vx = OpVariable %ptr_sx StorageBuffer", .{});
    try em.line("%vq = OpVariable %ptr_sq StorageBuffer", .{});
    try em.line("%vs = OpVariable %ptr_ss StorageBuffer", .{});
    try em.line("%ptr_sx_f32 = OpTypePointer StorageBuffer %f32", .{});
    try em.line("%ptr_sq_u32 = OpTypePointer StorageBuffer %u32", .{});
    try em.line("%ptr_ss_f32 = OpTypePointer StorageBuffer %f32", .{});
    try em.line("%c_shlen = OpConstant %u32 {d}", .{SH_LEN});
    try em.line("%sh = OpTypeArray %f32 %c_shlen", .{});
    try em.line("%ptr_wg_sh = OpTypePointer Workgroup %sh", .{});
    try em.line("%vsh = OpVariable %ptr_wg_sh Workgroup", .{});
    try em.line("%ptr_wg_f32 = OpTypePointer Workgroup %f32", .{});

    for (pool[0..pn]) |v| try em.line("%cu_{d} = OpConstant %u32 {d}", .{ v, v });
    try em.line("%cf_inv16 = OpConstant %f32 {d}", .{@as(u32, @bitCast(@as(f32, 1.0 / 16.0)))});
    try em.line("%cf_0 = OpConstant %f32 0", .{});
    try em.line("%cf_inv127 = OpConstant %f32 {d}", .{@as(u32, @bitCast(@as(f32, 1.0 / 127.0)))});
    try em.line("%cf_tiny = OpConstant %f32 {d}", .{@as(u32, @bitCast(@as(f32, 1e-12)))});
    try em.line("%cf_half = OpConstant %f32 {d}", .{@as(u32, @bitCast(@as(f32, 0.5)))});
    try em.line("%cf_1 = OpConstant %f32 {d}", .{@as(u32, @bitCast(@as(f32, 1.0)))});
    try em.line("%cs_127 = OpConstant %s32 127", .{});
    try em.line("%cs_m127 = OpConstant %s32 {d}", .{@as(u32, @bitCast(@as(i32, -127)))});

    // --- function ---
    try em.line("%main = OpFunction %void None %fnvoid", .{});
    try em.line("%entry = OpLabel", .{});
    const gidv = em.id();
    try em.line("%t{d} = OpLoad %v3u %gid", .{gidv});
    const row = em.id();
    try em.line("%t{d} = OpCompositeExtract %u32 %t{d} 0", .{ row, gidv });
    const lidv = em.id();
    try em.line("%t{d} = OpLoad %v3u %lid", .{lidv});
    const tid = em.id();
    try em.line("%t{d} = OpCompositeExtract %u32 %t{d} 0", .{ tid, lidv });
    const rowcols = em.id();
    try em.line("%t{d} = OpIMul %u32 %t{d} %cu_{d}", .{ rowcols, row, cols });

    const P = PrepI8Emit{ .em = &em, .ar = ar, .tid = tid, .row = row, .rowcols = rowcols, .CH = CH, .GMAX = GMAX, .INV = INV, .WG = WG, .LOADS = LOADS, .WORDS = WORDS, .BF = BF, .cols = cols, .padded = plan.padded };
    var cur: []const u8 = "%entry";
    var acc: []const u8 = "%cf_0";
    if (NC == 2) {
        // The first half's rotated values wait in registers, each lane holding the words
        // it will quantize, so the row is read once.
        cur = try P.load(cur, 0);
        try P.barrier();
        var r = try P.rotate(cur, acc);
        try P.barrier();
        const held = try P.hold();
        try P.barrier();
        cur = try P.load(r.label, 1);
        try P.barrier();
        r = try P.rotate(cur, r.acc);
        try P.barrier();
        cur = try P.reduce(r.label, r.acc);
        try P.barrier();
        cur = try P.quantize(cur, 1);
        try P.quantizeHeld(held, 0);
    } else {
        for (0..NC) |c| {
            cur = try P.load(cur, @intCast(c));
            try P.barrier();
            const r = try P.rotate(cur, acc);
            cur = r.label;
            acc = r.acc;
            try P.barrier();
        }
        cur = try P.reduce(cur, acc);
        try P.barrier();
        for (0..NC) |c| {
            if (NC > 1) {
                cur = try P.load(cur, @intCast(c));
                try P.barrier();
                cur = (try P.rotate(cur, null)).label;
                try P.barrier();
            }
            cur = try P.quantize(cur, @intCast(c));
            if (c + 1 < NC) try P.barrier();
        }
    }

    try em.line("OpReturn", .{});
    try em.line("OpFunctionEnd", .{});

    return sasm.assembleChecked(gpa, sasm.version_1_5, t.items);
}

/// The phases of `buildFusedPrepI8` over chunk `c` of `CH` groups, each returning the
/// label it leaves the function in. Every phase runs on every lane.
const PrepI8Emit = struct {
    em: *Emit,
    ar: std.mem.Allocator,
    tid: u32,
    row: u32,
    rowcols: u32,
    CH: u32,
    GMAX: u32,
    INV: u32,
    WG: u32,
    LOADS: u32,
    WORDS: u32,
    BF: u32,
    cols: u32,
    /// The last chunk runs past the row (`PrepPlan.padded`).
    padded: bool,

    fn tmp(p: PrepI8Emit, i: u32) ![]const u8 {
        return p.ar.print("%t{d}", .{i});
    }

    fn cst(p: PrepI8Emit, v: u32) ![]const u8 {
        return p.ar.print("%cu_{d}", .{v});
    }

    fn barrier(p: PrepI8Emit) !void {
        try p.em.line("OpControlBarrier %cu_2 %cu_2 %cu_264", .{});
    }

    /// Shared index of chunk element `j` (group-major, 256 per group).
    fn shIndex(p: PrepI8Emit, j: u32) !u32 {
        const em = p.em;
        const g = em.id();
        try em.line("%t{d} = OpShiftRightLogical %u32 %t{d} %cu_8", .{ g, j });
        const l = em.id();
        try em.line("%t{d} = OpBitwiseAnd %u32 %t{d} %cu_255", .{ l, j });
        const gp = em.id();
        try em.line("%t{d} = OpIMul %u32 %t{d} %cu_257", .{ gp, g });
        const i = em.id();
        try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ i, gp, l });
        return i;
    }

    /// Lane-strided index `iv * WG + tid`.
    fn strided(p: PrepI8Emit, iv: u32) !u32 {
        const em = p.em;
        const iw = em.id();
        try em.line("%t{d} = OpIMul %u32 %t{d} %cu_{d}", .{ iw, iv, p.WG });
        const j = em.id();
        try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ j, p.tid, iw });
        return j;
    }

    /// Coalesced load of chunk `c` into padded shared.
    fn load(p: PrepI8Emit, cur: []const u8, c: u32) ![]const u8 {
        const em = p.em;
        const L = try em.openLoop(try p.cst(p.LOADS), cur);
        const j = try p.strided(L.iv);
        const shi = try p.shIndex(j);
        const base = em.id();
        try em.line("%t{d} = OpIAdd %u32 %t{d} %cu_{d}", .{ base, p.rowcols, c * p.CH * 256 });
        var gi = em.id();
        try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ gi, base, j });
        // Past the row: read the row's first element, keep zero.
        var inside: u32 = 0;
        if (p.padded) {
            const rel = em.id();
            try em.line("%t{d} = OpIAdd %u32 %t{d} %cu_{d}", .{ rel, j, c * p.CH * 256 });
            inside = em.id();
            try em.line("%t{d} = OpULessThan %bool %t{d} %cu_{d}", .{ inside, rel, p.cols });
            const safe = em.id();
            try em.line("%t{d} = OpSelect %u32 %t{d} %t{d} %t{d}", .{ safe, inside, gi, p.rowcols });
            gi = safe;
        }
        const xp = em.id();
        try em.line("%t{d} = OpAccessChain %ptr_sx_f32 %vx %cu_0 %t{d}", .{ xp, gi });
        var v = em.id();
        try em.line("%t{d} = OpLoad %f32 %t{d}", .{ v, xp });
        if (p.padded) {
            const z = em.id();
            try em.line("%t{d} = OpSelect %f32 %t{d} %t{d} %cf_0", .{ z, inside, v });
            v = z;
        }
        const sp = em.id();
        try em.line("%t{d} = OpAccessChain %ptr_wg_f32 %vsh %t{d}", .{ sp, shi });
        try em.line("OpStore %t{d} %t{d}", .{ sp, v });
        try em.closeLoop(L);
        return p.tmp(L.merge);
    }

    /// The chunk's FWHT, `BF` butterflies a lane a stage with a barrier between stages;
    /// the last stage also takes the 1/16 normalization and, given `acc`, carries this
    /// lane's running abs-max on from it.
    fn rotate(p: PrepI8Emit, cur_in: []const u8, acc: ?[]const u8) !struct { label: []const u8, acc: []const u8 } {
        const em = p.em;
        var cur = cur_in;
        var acc_out: []const u8 = "%cf_0";
        inline for (.{ 1, 4, 16, 64 }, 0..) |s, si| {
            const last = si == 3;
            const want_max = last and acc != null;
            const PL = try em.openLoopPhi(try p.cst(p.BF), cur, if (want_max) "%f32" else null, if (want_max) acc.? else "");
            const L = PL.loop;
            const b = try p.strided(L.iv);
            const g = em.id();
            try em.line("%t{d} = OpShiftRightLogical %u32 %t{d} %cu_6", .{ g, b });
            const j = em.id();
            try em.line("%t{d} = OpBitwiseAnd %u32 %t{d} %cu_63", .{ j, b });
            var lo: []const u8 = "%cu_0";
            var hi: []const u8 = try p.tmp(j);
            if (s != 1) {
                const x = em.id();
                try em.line("%t{d} = OpBitwiseAnd %u32 %t{d} %cu_{d}", .{ x, j, s - 1 });
                lo = try p.tmp(x);
                const y = em.id();
                try em.line("%t{d} = OpISub %u32 %t{d} {s}", .{ y, j, lo });
                hi = try p.tmp(y);
            }
            const hi4 = em.id();
            try em.line("%t{d} = OpShiftLeftLogical %u32 {s} %cu_2", .{ hi4, hi });
            var p0: []const u8 = try p.tmp(hi4);
            if (s != 1) {
                const x = em.id();
                try em.line("%t{d} = OpIAdd %u32 %t{d} {s}", .{ x, hi4, lo });
                p0 = try p.tmp(x);
            }
            const g257 = em.id();
            try em.line("%t{d} = OpIMul %u32 %t{d} %cu_257", .{ g257, g });
            const base = em.id();
            try em.line("%t{d} = OpIAdd %u32 %t{d} {s}", .{ base, g257, p0 });
            var ptr: [4]u32 = undefined;
            var e: [4]u32 = undefined;
            for (0..4) |k| {
                var idx: []const u8 = try p.tmp(base);
                if (k != 0) {
                    const x = em.id();
                    try em.line("%t{d} = OpIAdd %u32 %t{d} %cu_{d}", .{ x, base, k * s });
                    idx = try p.tmp(x);
                }
                ptr[k] = em.id();
                try em.line("%t{d} = OpAccessChain %ptr_wg_f32 %vsh {s}", .{ ptr[k], idx });
                e[k] = em.id();
                try em.line("%t{d} = OpLoad %f32 %t{d}", .{ e[k], ptr[k] });
            }
            const pq = em.id();
            try em.line("%t{d} = OpFAdd %f32 %t{d} %t{d}", .{ pq, e[0], e[1] });
            const qd = em.id();
            try em.line("%t{d} = OpFSub %f32 %t{d} %t{d}", .{ qd, e[2], e[3] });
            const rd = em.id();
            try em.line("%t{d} = OpFSub %f32 %t{d} %t{d}", .{ rd, e[0], e[1] });
            const sd = em.id();
            try em.line("%t{d} = OpFAdd %f32 %t{d} %t{d}", .{ sd, e[2], e[3] });
            const opn = [4][]const u8{ "OpFAdd", "OpFSub", "OpFAdd", "OpFSub" };
            const lhs = [4]u32{ pq, pq, rd, sd };
            const rhs = [4]u32{ qd, qd, sd, rd };
            var m: []const u8 = if (want_max) try p.tmp(PL.acc) else "";
            for (0..4) |k| {
                var n = em.id();
                try em.line("%t{d} = {s} %f32 %t{d} %t{d}", .{ n, opn[k], lhs[k], rhs[k] });
                if (last) {
                    const nn = em.id();
                    try em.line("%t{d} = OpFMul %f32 %t{d} %cf_inv16", .{ nn, n });
                    n = nn;
                }
                if (want_max) {
                    const av = em.id();
                    try em.line("%t{d} = OpExtInst %f32 %ext 4 %t{d}", .{ av, n });
                    const mx = if (k == 3) PL.acc_next else em.id();
                    try em.line("%t{d} = OpExtInst %f32 %ext 40 {s} %t{d}", .{ mx, m, av });
                    m = try p.tmp(mx);
                }
                try em.line("OpStore %t{d} %t{d}", .{ ptr[k], n });
            }
            try em.closeLoop(L);
            cur = try p.tmp(L.merge);
            if (want_max) acc_out = try p.tmp(PL.acc);
            if (!last) try p.barrier();
        }
        return .{ .label = cur, .acc = acc_out };
    }

    /// The lanes' abs-maxes to the row's scale: folded onto the first 64 lanes, then a
    /// shared-memory tree; its inverse into shared for `quantize`.
    fn reduce(p: PrepI8Emit, cur_in: []const u8, acc: []const u8) ![]const u8 {
        const em = p.em;
        // No phi follows a selection here, so the entry label is not needed.
        _ = cur_in;
        const mi = em.id();
        try em.line("%t{d} = OpIAdd %u32 %cu_{d} %t{d}", .{ mi, p.GMAX, p.tid });
        const mp = em.id();
        try em.line("%t{d} = OpAccessChain %ptr_wg_f32 %vsh %t{d}", .{ mp, mi });
        try em.line("OpStore %t{d} {s}", .{ mp, acc });
        if (p.WG > 64) {
            try p.barrier();
            const sel = em.id();
            const do = em.id();
            const cmp = em.id();
            try em.line("%t{d} = OpULessThan %bool %t{d} %cu_64", .{ cmp, p.tid });
            try em.line("OpSelectionMerge %t{d} None", .{sel});
            try em.line("OpBranchConditional %t{d} %t{d} %t{d}", .{ cmp, do, sel });
            try em.line("%t{d} = OpLabel", .{do});
            var m = em.id();
            try em.line("%t{d} = OpLoad %f32 %t{d}", .{ m, mp });
            var k: u32 = 64;
            while (k < p.WG) : (k += 64) {
                const oi = em.id();
                try em.line("%t{d} = OpIAdd %u32 %t{d} %cu_{d}", .{ oi, mi, k });
                const op = em.id();
                try em.line("%t{d} = OpAccessChain %ptr_wg_f32 %vsh %t{d}", .{ op, oi });
                const b = em.id();
                try em.line("%t{d} = OpLoad %f32 %t{d}", .{ b, op });
                const mm = em.id();
                try em.line("%t{d} = OpExtInst %f32 %ext 40 %t{d} %t{d}", .{ mm, m, b });
                m = mm;
            }
            try em.line("OpStore %t{d} %t{d}", .{ mp, m });
            try em.line("OpBranch %t{d}", .{sel});
            try em.line("%t{d} = OpLabel", .{sel});
        }
        var stride: u32 = 32;
        while (stride > 0) : (stride /= 2) {
            try p.barrier();
            const sel = em.id();
            const do = em.id();
            const cmp = em.id();
            try em.line("%t{d} = OpULessThan %bool %t{d} %cu_{d}", .{ cmp, p.tid, stride });
            try em.line("OpSelectionMerge %t{d} None", .{sel});
            try em.line("OpBranchConditional %t{d} %t{d} %t{d}", .{ cmp, do, sel });
            try em.line("%t{d} = OpLabel", .{do});
            const a = em.id();
            try em.line("%t{d} = OpLoad %f32 %t{d}", .{ a, mp });
            const oi = em.id();
            try em.line("%t{d} = OpIAdd %u32 %t{d} %cu_{d}", .{ oi, mi, stride });
            const op = em.id();
            try em.line("%t{d} = OpAccessChain %ptr_wg_f32 %vsh %t{d}", .{ op, oi });
            const b = em.id();
            try em.line("%t{d} = OpLoad %f32 %t{d}", .{ b, op });
            const m = em.id();
            try em.line("%t{d} = OpExtInst %f32 %ext 40 %t{d} %t{d}", .{ m, a, b });
            try em.line("OpStore %t{d} %t{d}", .{ mp, m });
            try em.line("OpBranch %t{d}", .{sel});
            try em.line("%t{d} = OpLabel", .{sel});
        }
        try p.barrier();
        const sel = em.id();
        const do = em.id();
        const cmp = em.id();
        try em.line("%t{d} = OpIEqual %bool %t{d} %cu_0", .{ cmp, p.tid });
        try em.line("OpSelectionMerge %t{d} None", .{sel});
        try em.line("OpBranchConditional %t{d} %t{d} %t{d}", .{ cmp, do, sel });
        try em.line("%t{d} = OpLabel", .{do});
        const g0 = em.id();
        try em.line("%t{d} = OpAccessChain %ptr_wg_f32 %vsh %cu_{d}", .{ g0, p.GMAX });
        const mx = em.id();
        try em.line("%t{d} = OpLoad %f32 %t{d}", .{ mx, g0 });
        const sc0 = em.id();
        try em.line("%t{d} = OpFMul %f32 %t{d} %cf_inv127", .{ sc0, mx });
        const sc = em.id();
        try em.line("%t{d} = OpExtInst %f32 %ext 40 %t{d} %cf_tiny", .{ sc, sc0 });
        const scp = em.id();
        try em.line("%t{d} = OpAccessChain %ptr_ss_f32 %vs %cu_0 %t{d}", .{ scp, p.row });
        try em.line("OpStore %t{d} %t{d}", .{ scp, sc });
        const inv = em.id();
        try em.line("%t{d} = OpFDiv %f32 %cf_1 %t{d}", .{ inv, sc });
        const ip = em.id();
        try em.line("%t{d} = OpAccessChain %ptr_wg_f32 %vsh %cu_{d}", .{ ip, p.INV });
        try em.line("OpStore %t{d} %t{d}", .{ ip, inv });
        try em.line("OpBranch %t{d}", .{sel});
        try em.line("%t{d} = OpLabel", .{sel});
        return p.tmp(sel);
    }

    /// This lane's `WORDS` output words of the chunk in shared, four values each, as SSA
    /// ids: what `quantizeHeld` writes after shared has been reused.
    fn hold(p: PrepI8Emit) ![8][4]u32 {
        const em = p.em;
        std.debug.assert(p.WORDS <= 8);
        var out: [8][4]u32 = undefined;
        for (0..p.WORDS) |wi| {
            const word = try p.wordOf(@intCast(wi));
            const be = em.id();
            try em.line("%t{d} = OpShiftLeftLogical %u32 %t{d} %cu_2", .{ be, word });
            const base = try p.shIndex(be);
            for (0..4) |k| {
                var idx: []const u8 = try p.tmp(base);
                if (k != 0) {
                    const x = em.id();
                    try em.line("%t{d} = OpIAdd %u32 %t{d} %cu_{d}", .{ x, base, k });
                    idx = try p.tmp(x);
                }
                const pp = em.id();
                try em.line("%t{d} = OpAccessChain %ptr_wg_f32 %vsh {s}", .{ pp, idx });
                out[wi][k] = em.id();
                try em.line("%t{d} = OpLoad %f32 %t{d}", .{ out[wi][k], pp });
            }
        }
        return out;
    }

    /// Word `wi` of this lane, `wi * WG + tid`.
    fn wordOf(p: PrepI8Emit, wi: u32) !u32 {
        const em = p.em;
        const iw = em.id();
        try em.line("%t{d} = OpIMul %u32 %cu_{d} %cu_{d}", .{ iw, wi, p.WG });
        const w = em.id();
        try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ w, p.tid, iw });
        return w;
    }

    /// Four values to one packed int8 word, rounding half away.
    fn packWord(p: PrepI8Emit, inv: u32, vals: [4]u32) !u32 {
        const em = p.em;
        var out: []const u8 = "%cu_0";
        var last: u32 = 0;
        for (vals, 0..) |v, k| {
            const r = em.id();
            try em.line("%t{d} = OpFMul %f32 %t{d} %t{d}", .{ r, v, inv });
            const sgn = em.id();
            try em.line("%t{d} = OpExtInst %f32 %ext 6 %t{d}", .{ sgn, r });
            const hh = em.id();
            try em.line("%t{d} = OpFMul %f32 %t{d} %cf_half", .{ hh, sgn });
            const added = em.id();
            try em.line("%t{d} = OpFAdd %f32 %t{d} %t{d}", .{ added, r, hh });
            const qi = em.id();
            try em.line("%t{d} = OpConvertFToS %s32 %t{d}", .{ qi, added });
            const qc = em.id();
            try em.line("%t{d} = OpExtInst %s32 %ext 45 %t{d} %cs_m127 %cs_127", .{ qc, qi });
            const qub = em.id();
            try em.line("%t{d} = OpBitcast %u32 %t{d}", .{ qub, qc });
            const qb = em.id();
            try em.line("%t{d} = OpBitwiseAnd %u32 %t{d} %cu_255", .{ qb, qub });
            const shk = em.id();
            try em.line("%t{d} = OpShiftLeftLogical %u32 %t{d} %cu_{d}", .{ shk, qb, 8 * k });
            last = em.id();
            try em.line("%t{d} = OpBitwiseOr %u32 {s} %t{d}", .{ last, out, shk });
            out = try p.tmp(last);
        }
        return last;
    }

    /// The row's inverse scale from shared and chunk `c`'s first output word index.
    fn quantBase(p: PrepI8Emit, c: u32) !struct { inv: u32, roww: u32 } {
        const em = p.em;
        const ip = em.id();
        try em.line("%t{d} = OpAccessChain %ptr_wg_f32 %vsh %cu_{d}", .{ ip, p.INV });
        const inv = em.id();
        try em.line("%t{d} = OpLoad %f32 %t{d}", .{ inv, ip });
        const roww0 = em.id();
        try em.line("%t{d} = OpIMul %u32 %t{d} %cu_{d}", .{ roww0, p.row, p.cols / 4 });
        const roww = em.id();
        try em.line("%t{d} = OpIAdd %u32 %t{d} %cu_{d}", .{ roww, roww0, c * p.CH * 64 });
        return .{ .inv = inv, .roww = roww };
    }

    /// `c` is the chunk, which a padded plan needs to skip a word past the row.
    fn storeWord(p: PrepI8Emit, roww: u32, word: u32, packed_w: u32, c: u32) !void {
        const em = p.em;
        var skip: u32 = 0;
        if (p.padded) {
            const rel = em.id();
            try em.line("%t{d} = OpIAdd %u32 %t{d} %cu_{d}", .{ rel, word, c * p.CH * 64 });
            const inside = em.id();
            try em.line("%t{d} = OpULessThan %bool %t{d} %cu_{d}", .{ inside, rel, p.cols / 4 });
            skip = em.id();
            const do = em.id();
            try em.line("OpSelectionMerge %t{d} None", .{skip});
            try em.line("OpBranchConditional %t{d} %t{d} %t{d}", .{ inside, do, skip });
            try em.line("%t{d} = OpLabel", .{do});
        }
        const wi = em.id();
        try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ wi, roww, word });
        const qp = em.id();
        try em.line("%t{d} = OpAccessChain %ptr_sq_u32 %vq %cu_0 %t{d}", .{ qp, wi });
        try em.line("OpStore %t{d} %t{d}", .{ qp, packed_w });
        if (p.padded) {
            try em.line("OpBranch %t{d}", .{skip});
            try em.line("%t{d} = OpLabel", .{skip});
        }
    }

    /// Coalesced quantize of chunk `c`, shared to packed int8.
    fn quantize(p: PrepI8Emit, cur: []const u8, c: u32) ![]const u8 {
        const em = p.em;
        const qb = try p.quantBase(c);
        const L = try em.openLoop(try p.cst(p.WORDS), cur);
        const word = try p.strided(L.iv);
        const be = em.id();
        try em.line("%t{d} = OpShiftLeftLogical %u32 %t{d} %cu_2", .{ be, word });
        const base = try p.shIndex(be);
        var vals: [4]u32 = undefined;
        for (0..4) |k| {
            var idx: []const u8 = try p.tmp(base);
            if (k != 0) {
                const x = em.id();
                try em.line("%t{d} = OpIAdd %u32 %t{d} %cu_{d}", .{ x, base, k });
                idx = try p.tmp(x);
            }
            const pp = em.id();
            try em.line("%t{d} = OpAccessChain %ptr_wg_f32 %vsh {s}", .{ pp, idx });
            vals[k] = em.id();
            try em.line("%t{d} = OpLoad %f32 %t{d}", .{ vals[k], pp });
        }
        try p.storeWord(qb.roww, word, try p.packWord(qb.inv, vals), c);
        try em.closeLoop(L);
        return p.tmp(L.merge);
    }

    /// `quantize` of chunk `c` from the values `hold` kept, no shared read.
    fn quantizeHeld(p: PrepI8Emit, held: [8][4]u32, c: u32) !void {
        const qb = try p.quantBase(c);
        for (0..p.WORDS) |wi| try p.storeWord(qb.roww, try p.wordOf(@intCast(wi)), try p.packWord(qb.inv, held[wi]), c);
    }
};
/// `x += t` (when u2 != 0), then `out = x * inv * g` with `inv = 1 / sqrt(mean(x^2) +
/// eps)` over each row: an LLM layer's residual add and hidden-size RMSNorm in one
/// dispatch. One `wg`-thread workgroup per row, the sum of squares reduced per subgroup
/// and then across them through shared memory, which Zig-emitted SPIR-V cannot use on
/// NVIDIA. Bindings (the eltwise
/// layout): 0 = x [rows][dim], written when adding, 1 = t, 2 = g [dim], 3 = out. Push
/// (`EltPush`): u1 = dim, u2 = add, f0 = eps. Dispatch `rows` workgroups. A single row
/// is latency-bound: 256 threads over a 2560-wide row measured 12.1 us, 1024 threads 6.4.
pub fn buildAddRms(gpa: std.mem.Allocator, wg: u32) ![]align(4) u8 {
    const WG = wg;
    var t: std.ArrayList(u8) = .empty;
    defer t.deinit(gpa);
    var em = Emit{ .w = &t, .gpa = gpa };

    try em.line("OpCapability Shader", .{});
    try em.line("OpCapability VulkanMemoryModel", .{});
    try em.line("OpCapability GroupNonUniform", .{});
    try em.line("OpCapability GroupNonUniformArithmetic", .{});
    try em.line("OpExtension \"SPV_KHR_vulkan_memory_model\"", .{});
    try em.line("%ext = OpExtInstImport \"GLSL.std.450\"", .{});
    try em.line("OpMemoryModel Logical Vulkan", .{});
    try em.line("OpEntryPoint GLCompute %main \"main\" %gid %lid %sgid %nsg %sgl %va %vb %vc %vd %vpc %vsh", .{});
    try em.line("OpExecutionMode %main LocalSize {d} 1 1", .{WG});

    try em.line("OpDecorate %gid BuiltIn WorkgroupId", .{});
    try em.line("OpDecorate %lid BuiltIn LocalInvocationId", .{});
    try em.line("OpDecorate %sgid BuiltIn SubgroupId", .{});
    try em.line("OpDecorate %nsg BuiltIn NumSubgroups", .{});
    try em.line("OpDecorate %sgl BuiltIn SubgroupLocalInvocationId", .{});
    try em.line("OpDecorate %arr_f32 ArrayStride 4", .{});
    try em.line("OpDecorate %sbuf Block", .{});
    try em.line("OpMemberDecorate %sbuf 0 Offset 0", .{});
    for ([_][]const u8{ "va", "vb", "vc", "vd" }, 0..) |v, b| {
        try em.line("OpDecorate %{s} DescriptorSet 0", .{v});
        try em.line("OpDecorate %{s} Binding {d}", .{ v, b });
    }
    // `EltPush`: u0..u5, f0, f1, u6.
    try em.line("OpDecorate %pcs Block", .{});
    for (0..9) |m| try em.line("OpMemberDecorate %pcs {d} Offset {d}", .{ m, m * 4 });

    try em.line("%void = OpTypeVoid", .{});
    try em.line("%fnvoid = OpTypeFunction %void", .{});
    try em.line("%u32 = OpTypeInt 32 0", .{});
    try em.line("%f32 = OpTypeFloat 32", .{});
    try em.line("%bool = OpTypeBool", .{});
    try em.line("%v3u = OpTypeVector %u32 3", .{});
    try em.line("%ptr_in_v3 = OpTypePointer Input %v3u", .{});
    try em.line("%gid = OpVariable %ptr_in_v3 Input", .{});
    try em.line("%lid = OpVariable %ptr_in_v3 Input", .{});
    try em.line("%ptr_in_u32 = OpTypePointer Input %u32", .{});
    try em.line("%sgid = OpVariable %ptr_in_u32 Input", .{});
    try em.line("%nsg = OpVariable %ptr_in_u32 Input", .{});
    try em.line("%sgl = OpVariable %ptr_in_u32 Input", .{});
    try em.line("%arr_f32 = OpTypeRuntimeArray %f32", .{});
    try em.line("%sbuf = OpTypeStruct %arr_f32", .{});
    try em.line("%ptr_sbuf = OpTypePointer StorageBuffer %sbuf", .{});
    for ([_][]const u8{ "va", "vb", "vc", "vd" }) |v| try em.line("%{s} = OpVariable %ptr_sbuf StorageBuffer", .{v});
    try em.line("%ptr_sb_f32 = OpTypePointer StorageBuffer %f32", .{});
    try em.line("%pcs = OpTypeStruct %u32 %u32 %u32 %u32 %u32 %u32 %f32 %f32 %u32", .{});
    try em.line("%ptr_pc = OpTypePointer PushConstant %pcs", .{});
    try em.line("%vpc = OpVariable %ptr_pc PushConstant", .{});
    try em.line("%ptr_pc_u32 = OpTypePointer PushConstant %u32", .{});
    try em.line("%ptr_pc_f32 = OpTypePointer PushConstant %f32", .{});
    try em.line("%c_wg = OpConstant %u32 {d}", .{WG});
    try em.line("%sh = OpTypeArray %f32 %c_wg", .{});
    try em.line("%ptr_wg_sh = OpTypePointer Workgroup %sh", .{});
    try em.line("%vsh = OpVariable %ptr_wg_sh Workgroup", .{});
    try em.line("%ptr_wg_f32 = OpTypePointer Workgroup %f32", .{});
    for ([_]u32{ 0, 1, 2, 3, 6, 264 }) |v| try em.line("%cu_{d} = OpConstant %u32 {d}", .{ v, v });
    try em.line("%cf_0 = OpConstant %f32 0", .{});
    try em.line("%cf_1 = OpConstant %f32 {d}", .{@as(u32, @bitCast(@as(f32, 1.0)))});

    try em.line("%main = OpFunction %void None %fnvoid", .{});
    try em.line("%entry = OpLabel", .{});
    try em.line("%gidv = OpLoad %v3u %gid", .{});
    try em.line("%row = OpCompositeExtract %u32 %gidv 0", .{});
    try em.line("%lidv = OpLoad %v3u %lid", .{});
    try em.line("%tid = OpCompositeExtract %u32 %lidv 0", .{});
    try em.line("%p_dim = OpAccessChain %ptr_pc_u32 %vpc %cu_1", .{});
    try em.line("%dim = OpLoad %u32 %p_dim", .{});
    try em.line("%p_add = OpAccessChain %ptr_pc_u32 %vpc %cu_2", .{});
    try em.line("%addu = OpLoad %u32 %p_add", .{});
    try em.line("%addf = OpINotEqual %bool %addu %cu_0", .{});
    try em.line("%p_eps = OpAccessChain %ptr_pc_f32 %vpc %cu_6", .{});
    try em.line("%eps = OpLoad %f32 %p_eps", .{});
    try em.line("%base = OpIMul %u32 %row %dim", .{});

    // Pass 1: the add, and each thread's sum of squares over its strided elements.
    try em.line("OpBranch %h1", .{});
    try em.line("%h1 = OpLabel", .{});
    try em.line("%j1 = OpPhi %u32 %tid %entry %j1n %c1", .{});
    try em.line("%ss = OpPhi %f32 %cf_0 %entry %ssn %c1", .{});
    try em.line("OpLoopMerge %m1 %c1 None", .{});
    try em.line("OpBranch %k1", .{});
    try em.line("%k1 = OpLabel", .{});
    try em.line("%lt1 = OpULessThan %bool %j1 %dim", .{});
    try em.line("OpBranchConditional %lt1 %b1 %m1", .{});
    try em.line("%b1 = OpLabel", .{});
    try em.line("%i1 = OpIAdd %u32 %base %j1", .{});
    try em.line("%px1 = OpAccessChain %ptr_sb_f32 %va %cu_0 %i1", .{});
    try em.line("%x0 = OpLoad %f32 %px1", .{});
    try em.line("OpSelectionMerge %s1 None", .{});
    try em.line("OpBranchConditional %addf %d1 %s1", .{});
    try em.line("%d1 = OpLabel", .{});
    try em.line("%pt1 = OpAccessChain %ptr_sb_f32 %vb %cu_0 %i1", .{});
    try em.line("%tv = OpLoad %f32 %pt1", .{});
    try em.line("%x1 = OpFAdd %f32 %x0 %tv", .{});
    try em.line("OpStore %px1 %x1", .{});
    try em.line("OpBranch %s1", .{});
    try em.line("%s1 = OpLabel", .{});
    try em.line("%xv = OpPhi %f32 %x1 %d1 %x0 %b1", .{});
    try em.line("%sq = OpFMul %f32 %xv %xv", .{});
    try em.line("%ssn = OpFAdd %f32 %ss %sq", .{});
    try em.line("OpBranch %c1", .{});
    try em.line("%c1 = OpLabel", .{});
    try em.line("%j1n = OpIAdd %u32 %j1 %c_wg", .{});
    try em.line("OpBranch %h1", .{});
    try em.line("%m1 = OpLabel", .{});
    // Pass 2: each subgroup's sum, then every thread adds the subgroup sums in order.
    try em.line("%ssr = OpGroupNonUniformFAdd %f32 %cu_3 Reduce %ss", .{});
    try em.line("%sgi = OpLoad %u32 %sgid", .{});
    try em.line("%sgn = OpLoad %u32 %nsg", .{});
    try em.line("%sgla = OpLoad %u32 %sgl", .{});
    try em.line("%first = OpIEqual %bool %sgla %cu_0", .{});
    try em.line("OpSelectionMerge %wm None", .{});
    try em.line("OpBranchConditional %first %wd %wm", .{});
    try em.line("%wd = OpLabel", .{});
    try em.line("%psh = OpAccessChain %ptr_wg_f32 %vsh %sgi", .{});
    try em.line("OpStore %psh %ssr", .{});
    try em.line("OpBranch %wm", .{});
    try em.line("%wm = OpLabel", .{});
    try em.line("OpControlBarrier %cu_2 %cu_2 %cu_264", .{});
    try em.line("OpBranch %h3", .{});
    try em.line("%h3 = OpLabel", .{});
    try em.line("%j3 = OpPhi %u32 %cu_0 %wm %j3n %c3", .{});
    try em.line("%tot = OpPhi %f32 %cf_0 %wm %totn %c3", .{});
    try em.line("OpLoopMerge %m3 %c3 None", .{});
    try em.line("OpBranch %k3", .{});
    try em.line("%k3 = OpLabel", .{});
    try em.line("%lt3 = OpULessThan %bool %j3 %sgn", .{});
    try em.line("OpBranchConditional %lt3 %b3 %m3", .{});
    try em.line("%b3 = OpLabel", .{});
    try em.line("%pj = OpAccessChain %ptr_wg_f32 %vsh %j3", .{});
    try em.line("%vj = OpLoad %f32 %pj", .{});
    try em.line("%totn = OpFAdd %f32 %tot %vj", .{});
    try em.line("OpBranch %c3", .{});
    try em.line("%c3 = OpLabel", .{});
    try em.line("%j3n = OpIAdd %u32 %j3 %cu_1", .{});
    try em.line("OpBranch %h3", .{});
    try em.line("%m3 = OpLabel", .{});
    try em.line("%dimf = OpConvertUToF %f32 %dim", .{});
    try em.line("%mean = OpFDiv %f32 %tot %dimf", .{});
    try em.line("%me = OpFAdd %f32 %mean %eps", .{});
    try em.line("%rt = OpExtInst %f32 %ext 31 %me", .{});
    try em.line("%inv = OpFDiv %f32 %cf_1 %rt", .{});
    try em.line("OpBranch %h2", .{});

    // Pass 3: out = x * inv * g.
    try em.line("%h2 = OpLabel", .{});
    try em.line("%j2 = OpPhi %u32 %tid %m3 %j2n %c2", .{});
    try em.line("OpLoopMerge %m2 %c2 None", .{});
    try em.line("OpBranch %k2", .{});
    try em.line("%k2 = OpLabel", .{});
    try em.line("%lt2 = OpULessThan %bool %j2 %dim", .{});
    try em.line("OpBranchConditional %lt2 %b2 %m2", .{});
    try em.line("%b2 = OpLabel", .{});
    try em.line("%i2 = OpIAdd %u32 %base %j2", .{});
    try em.line("%px2 = OpAccessChain %ptr_sb_f32 %va %cu_0 %i2", .{});
    try em.line("%xr = OpLoad %f32 %px2", .{});
    try em.line("%pg = OpAccessChain %ptr_sb_f32 %vc %cu_0 %j2", .{});
    try em.line("%gv = OpLoad %f32 %pg", .{});
    try em.line("%xi = OpFMul %f32 %xr %inv", .{});
    try em.line("%o = OpFMul %f32 %xi %gv", .{});
    try em.line("%po = OpAccessChain %ptr_sb_f32 %vd %cu_0 %i2", .{});
    try em.line("OpStore %po %o", .{});
    try em.line("OpBranch %c2", .{});
    try em.line("%c2 = OpLabel", .{});
    try em.line("%j2n = OpIAdd %u32 %j2 %c_wg", .{});
    try em.line("OpBranch %h2", .{});
    try em.line("%m2 = OpLabel", .{});
    try em.line("OpReturn", .{});
    try em.line("OpFunctionEnd", .{});
    return sasm.assembleChecked(gpa, sasm.version_1_5, t.items);
}

/// A known-answer test of the cooperative matrix itself: each of `subgroups`
/// subgroups of `lanes` invocations (one per `LocalInvocationId.y`) multiplies a
/// 16x16 f16 A by a 16x16 f16 B into its own f32 C block (all row-major, stride 16),
/// loading the operands from the storage buffers or, with `via_shared`, from
/// workgroup memory the whole workgroup filled first, the way the GEMMs stage them,
/// A there at row stride `a_stride` from element `a_offset`, loaded through a pointer
/// computed at run time; with `bitcast` the copy reads 32-bit words and splits each
/// with `OpBitcast` to a 2-vector of f16, as the GEMMs' staging does. With `iters` above 1 the product accumulates in a
/// loop that carries C through an OpPhi and reloads both fragments each pass, as the
/// GEMMs' k loop does, so C is `iters` times the product. `d[0]` gets the
/// `SubgroupSize` the shader ran at. What `Context.coopProbe` runs.
pub fn buildCoopProbe(gpa: std.mem.Allocator, lanes: u32, subgroups: u32, via_shared: bool, a_stride: u32, iters: u32, a_offset: u32, bitcast: bool) ![]align(4) u8 {
    var t: std.ArrayList(u8) = .empty;
    defer t.deinit(gpa);
    var em = Emit{ .w = &t, .gpa = gpa };
    try em.line("OpCapability Shader", .{});
    try em.line("OpCapability Float16", .{});
    try em.line("OpCapability StorageBuffer16BitAccess", .{});
    try em.line("OpCapability VulkanMemoryModel", .{});
    try em.line("OpCapability CooperativeMatrixKHR", .{});
    try em.line("OpCapability GroupNonUniform", .{});
    try em.line("OpExtension \"SPV_KHR_cooperative_matrix\"", .{});
    try em.line("OpExtension \"SPV_KHR_vulkan_memory_model\"", .{});
    try em.line("OpExtension \"SPV_KHR_16bit_storage\"", .{});
    try em.line("OpMemoryModel Logical Vulkan", .{});
    try em.line("OpEntryPoint GLCompute %main \"main\" %sgs %lid %va %vb %vc %vd{s}{s}", .{ if (via_shared) " %sha %shb" else "", if (bitcast) " %vau %vbu" else "" });
    try em.line("OpExecutionMode %main LocalSize {d} {d} 1", .{ lanes, subgroups });
    try em.line("OpDecorate %sgs BuiltIn SubgroupSize", .{});
    try em.line("OpDecorate %lid BuiltIn LocalInvocationId", .{});
    try em.line("OpDecorate %arr_h ArrayStride 2", .{});
    try em.line("OpDecorate %arr_f ArrayStride 4", .{});
    try em.line("OpDecorate %sbuf_h Block", .{});
    try em.line("OpMemberDecorate %sbuf_h 0 Offset 0", .{});
    try em.line("OpDecorate %sbuf_f Block", .{});
    try em.line("OpMemberDecorate %sbuf_f 0 Offset 0", .{});
    for ([_][]const u8{ "va", "vb", "vc", "vd" }, 0..) |v, b| {
        try em.line("OpDecorate %{s} DescriptorSet 0", .{v});
        try em.line("OpDecorate %{s} Binding {d}", .{ v, b });
    }
    if (bitcast) {
        try em.line("OpDecorate %arr_u ArrayStride 4", .{});
        try em.line("OpDecorate %sbuf_u Block", .{});
        try em.line("OpMemberDecorate %sbuf_u 0 Offset 0", .{});
        for ([_][]const u8{ "vau", "vbu" }, 0..) |v, b| {
            try em.line("OpDecorate %{s} DescriptorSet 0", .{v});
            try em.line("OpDecorate %{s} Binding {d}", .{ v, b });
        }
    }
    try em.line("%void = OpTypeVoid", .{});
    try em.line("%fnvoid = OpTypeFunction %void", .{});
    try em.line("%u32 = OpTypeInt 32 0", .{});
    try em.line("%f32 = OpTypeFloat 32", .{});
    try em.line("%f16 = OpTypeFloat 16", .{});
    try em.line("%bool = OpTypeBool", .{});
    try em.line("%v3u = OpTypeVector %u32 3", .{});
    try em.line("%ptr_in_u32 = OpTypePointer Input %u32", .{});
    try em.line("%ptr_in_v3 = OpTypePointer Input %v3u", .{});
    try em.line("%sgs = OpVariable %ptr_in_u32 Input", .{});
    try em.line("%lid = OpVariable %ptr_in_v3 Input", .{});
    try em.line("%c_256 = OpConstant %u32 256", .{});
    try em.line("%c_cn = OpConstant %u32 {d}", .{256 * subgroups});
    try em.line("%arr_h = OpTypeArray %f16 %c_256", .{});
    try em.line("%arr_f = OpTypeArray %f32 %c_cn", .{});
    try em.line("%sbuf_h = OpTypeStruct %arr_h", .{});
    try em.line("%sbuf_f = OpTypeStruct %arr_f", .{});
    try em.line("%ptr_sbuf_h = OpTypePointer StorageBuffer %sbuf_h", .{});
    try em.line("%ptr_sbuf_f = OpTypePointer StorageBuffer %sbuf_f", .{});
    try em.line("%va = OpVariable %ptr_sbuf_h StorageBuffer", .{});
    try em.line("%vb = OpVariable %ptr_sbuf_h StorageBuffer", .{});
    try em.line("%vc = OpVariable %ptr_sbuf_f StorageBuffer", .{});
    try em.line("%vd = OpVariable %ptr_sbuf_f StorageBuffer", .{});
    try em.line("%ptr_sb_h = OpTypePointer StorageBuffer %f16", .{});
    try em.line("%v2f16 = OpTypeVector %f16 2", .{});
    try em.line("%ptr_sb_f = OpTypePointer StorageBuffer %f32", .{});
    if (bitcast) {
        try em.line("%c_128 = OpConstant %u32 128", .{});
        try em.line("%arr_u = OpTypeArray %u32 %c_128", .{});
        try em.line("%sbuf_u = OpTypeStruct %arr_u", .{});
        try em.line("%ptr_sbuf_u = OpTypePointer StorageBuffer %sbuf_u", .{});
        try em.line("%vau = OpVariable %ptr_sbuf_u StorageBuffer", .{});
        try em.line("%vbu = OpVariable %ptr_sbuf_u StorageBuffer", .{});
        try em.line("%ptr_sb_u = OpTypePointer StorageBuffer %u32", .{});
    }
    if (via_shared) {
        try em.line("%c_shalen = OpConstant %u32 {d}", .{a_offset + 16 * a_stride});
        try em.line("%c_aoff = OpConstant %u32 {d}", .{a_offset});
        try em.line("%sha_t = OpTypeArray %f16 %c_shalen", .{});
        try em.line("%ptr_wg_sha = OpTypePointer Workgroup %sha_t", .{});
        try em.line("%sha = OpVariable %ptr_wg_sha Workgroup", .{});
        try em.line("%sh_t = OpTypeArray %f16 %c_256", .{});
        try em.line("%ptr_wg_sh = OpTypePointer Workgroup %sh_t", .{});
        try em.line("%shb = OpVariable %ptr_wg_sh Workgroup", .{});
        try em.line("%ptr_wg_h = OpTypePointer Workgroup %f16", .{});
    }
    try em.line("%c_u0 = OpConstant %u32 0", .{});
    try em.line("%c_u1 = OpConstant %u32 1", .{});
    try em.line("%c_u2 = OpConstant %u32 2", .{});
    try em.line("%c_u3 = OpConstant %u32 3", .{});
    try em.line("%c_u4 = OpConstant %u32 4", .{});
    try em.line("%c_u15 = OpConstant %u32 15", .{});
    try em.line("%c_u16 = OpConstant %u32 16", .{});
    try em.line("%c_u264 = OpConstant %u32 264", .{});
    try em.line("%c_lanes = OpConstant %u32 {d}", .{lanes});
    try em.line("%c_astride = OpConstant %u32 {d}", .{if (via_shared) a_stride else 16});
    try em.line("%c_iters = OpConstant %u32 {d}", .{iters});
    const threads = lanes * subgroups;
    if (via_shared) {
        var it: u32 = 0;
        while (it * threads < 256) : (it += 1) try em.line("%cofs{d} = OpConstant %u32 {d}", .{ it, it * threads });
    }
    try em.line("%c_f0 = OpConstant %f32 0", .{});
    try em.line("%mat_a = OpTypeCooperativeMatrixKHR %f16 %c_u3 %c_u16 %c_u16 %c_u0", .{});
    try em.line("%mat_b = OpTypeCooperativeMatrixKHR %f16 %c_u3 %c_u16 %c_u16 %c_u1", .{});
    try em.line("%mat_c = OpTypeCooperativeMatrixKHR %f32 %c_u3 %c_u16 %c_u16 %c_u2", .{});
    try em.line("%c_acc0 = OpConstantComposite %mat_c %c_f0", .{});
    try em.line("%main = OpFunction %void None %fnvoid", .{});
    try em.line("%entry = OpLabel", .{});
    try em.line("%lidv = OpLoad %v3u %lid", .{});
    try em.line("%lx = OpCompositeExtract %u32 %lidv 0", .{});
    try em.line("%ly = OpCompositeExtract %u32 %lidv 1", .{});
    if (via_shared) {
        // Every invocation copies its share of A and B, then the workgroup syncs.
        try em.line("%ly_l = OpIMul %u32 %ly %c_lanes", .{});
        try em.line("%tid = OpIAdd %u32 %ly_l %lx", .{});
        var it: u32 = 0;
        while (it * threads < 256) : (it += 1) {
            try em.line("%i{d} = OpIAdd %u32 %tid %cofs{d}", .{ it, it });
            try em.line("%in{d} = OpULessThan %bool %i{d} %c_256", .{ it, it });
            try em.line("OpSelectionMerge %cm{d} None", .{it});
            try em.line("OpBranchConditional %in{d} %cb{d} %cm{d}", .{ it, it, it });
            try em.line("%cb{d} = OpLabel", .{it});
            // A element (r, c) goes to r * a_stride + c; B is dense.
            try em.line("%r{d} = OpShiftRightLogical %u32 %i{d} %c_u4", .{ it, it });
            try em.line("%c{d} = OpBitwiseAnd %u32 %i{d} %c_u15", .{ it, it });
            try em.line("%rs{d} = OpIMul %u32 %r{d} %c_astride", .{ it, it });
            try em.line("%ar{d} = OpIAdd %u32 %rs{d} %c{d}", .{ it, it, it });
            try em.line("%ai{d} = OpIAdd %u32 %ar{d} %c_aoff", .{ it, it });
            for ([_][3][]const u8{ .{ "va", "sha", "ai" }, .{ "vb", "shb", "i" } }) |pr| {
                if (bitcast) {
                    // Even elements carry their odd neighbour: one u32 word, split.
                    try em.line("%ev{s}{d} = OpBitwiseAnd %u32 %i{d} %c_u1", .{ pr[0], it, it });
                    try em.line("%iseven{s}{d} = OpIEqual %bool %ev{s}{d} %c_u0", .{ pr[0], it, pr[0], it });
                    try em.line("OpSelectionMerge %em{s}{d} None", .{ pr[0], it });
                    try em.line("OpBranchConditional %iseven{s}{d} %eb{s}{d} %em{s}{d}", .{ pr[0], it, pr[0], it, pr[0], it });
                    try em.line("%eb{s}{d} = OpLabel", .{ pr[0], it });
                    try em.line("%wi{s}{d} = OpShiftRightLogical %u32 %i{d} %c_u1", .{ pr[0], it, it });
                    try em.line("%su{s}{d} = OpAccessChain %ptr_sb_u %{s}u %c_u0 %wi{s}{d}", .{ pr[0], it, pr[0], pr[0], it });
                    try em.line("%wu{s}{d} = OpLoad %u32 %su{s}{d}", .{ pr[0], it, pr[0], it });
                    try em.line("%hv{s}{d} = OpBitcast %v2f16 %wu{s}{d}", .{ pr[0], it, pr[0], it });
                    for (0..2) |j| {
                        try em.line("%h{s}{d}_{d} = OpCompositeExtract %f16 %hv{s}{d} {d}", .{ pr[0], it, j, pr[0], it, j });
                        try em.line("%d{s}{d}_{d} = OpIAdd %u32 %{s}{d} %c_u{d}", .{ pr[0], it, j, pr[2], it, j });
                        try em.line("%p{s}{d}_{d} = OpAccessChain %ptr_wg_h %{s} %d{s}{d}_{d}", .{ pr[0], it, j, pr[1], pr[0], it, j });
                        try em.line("OpStore %p{s}{d}_{d} %h{s}{d}_{d}", .{ pr[0], it, j, pr[0], it, j });
                    }
                    try em.line("OpBranch %em{s}{d}", .{ pr[0], it });
                    try em.line("%em{s}{d} = OpLabel", .{ pr[0], it });
                    continue;
                }
                try em.line("%s{s}{d} = OpAccessChain %ptr_sb_h %{s} %c_u0 %i{d}", .{ pr[0], it, pr[0], it });
                try em.line("%x{s}{d} = OpLoad %f16 %s{s}{d}", .{ pr[0], it, pr[0], it });
                try em.line("%w{s}{d} = OpAccessChain %ptr_wg_h %{s} %{s}{d}", .{ pr[0], it, pr[1], pr[2], it });
                try em.line("OpStore %w{s}{d} %x{s}{d}", .{ pr[0], it, pr[0], it });
            }
            try em.line("OpBranch %cm{d}", .{it});
            try em.line("%cm{d} = OpLabel", .{it});
        }
        try em.line("OpControlBarrier %c_u2 %c_u2 %c_u264", .{});
        // A run-time index, as the GEMMs compute theirs: ly * 0 + a_offset.
        try em.line("%ly0 = OpIMul %u32 %ly %c_u0", .{});
        try em.line("%aidx = OpIAdd %u32 %ly0 %c_aoff", .{});
        try em.line("%pa = OpAccessChain %ptr_wg_h %sha %aidx", .{});
        try em.line("%pb = OpAccessChain %ptr_wg_h %shb %c_u0", .{});
    } else {
        try em.line("%pa = OpAccessChain %ptr_sb_h %va %c_u0 %c_u0", .{});
        try em.line("%pb = OpAccessChain %ptr_sb_h %vb %c_u0 %c_u0", .{});
    }
    try em.line("OpBranch %entry_end", .{});
    try em.line("%entry_end = OpLabel", .{});
    try em.line("%coff = OpIMul %u32 %ly %c_256", .{});
    try em.line("%pc = OpAccessChain %ptr_sb_f %vc %c_u0 %coff", .{});
    try em.line("OpBranch %head", .{});
    try em.line("%head = OpLabel", .{});
    try em.line("%iv = OpPhi %u32 %c_u0 %entry_end %inext %cont", .{});
    try em.line("%acc = OpPhi %mat_c %c_acc0 %entry_end %accn %cont", .{});
    try em.line("OpLoopMerge %merge %cont None", .{});
    try em.line("OpBranch %cond", .{});
    try em.line("%cond = OpLabel", .{});
    try em.line("%more = OpULessThan %bool %iv %c_iters", .{});
    try em.line("OpBranchConditional %more %body %merge", .{});
    try em.line("%body = OpLabel", .{});
    try em.line("%ma = OpCooperativeMatrixLoadKHR %mat_a %pa %c_u0 %c_astride", .{});
    try em.line("%mb = OpCooperativeMatrixLoadKHR %mat_b %pb %c_u0 %c_u16", .{});
    try em.line("%accn = OpCooperativeMatrixMulAddKHR %mat_c %ma %mb %acc", .{});
    try em.line("OpBranch %cont", .{});
    try em.line("%cont = OpLabel", .{});
    try em.line("%inext = OpIAdd %u32 %iv %c_u1", .{});
    try em.line("OpBranch %head", .{});
    try em.line("%merge = OpLabel", .{});
    try em.line("OpCooperativeMatrixStoreKHR %pc %acc %c_u0 %c_u16", .{});
    try em.line("%l0 = OpBitwiseOr %u32 %lx %ly", .{});
    try em.line("%first = OpIEqual %bool %l0 %c_u0", .{});
    try em.line("OpSelectionMerge %done None", .{});
    try em.line("OpBranchConditional %first %write %done", .{});
    try em.line("%write = OpLabel", .{});
    try em.line("%w = OpLoad %u32 %sgs", .{});
    try em.line("%wf = OpConvertUToF %f32 %w", .{});
    try em.line("%pd = OpAccessChain %ptr_sb_f %vd %c_u0 %c_u0", .{});
    try em.line("OpStore %pd %wf", .{});
    try em.line("OpBranch %done", .{});
    try em.line("%done = OpLabel", .{});
    try em.line("OpReturn", .{});
    try em.line("OpFunctionEnd", .{});
    return sasm.assembleChecked(gpa, sasm.version_1_5, t.items);
}

/// Weight-only expansion of an int8 weight in the k-major layout `weightBuffer` and the
/// 4-bit decodes write (byte (k, row) at k*stride + row) to the padded 16-bit k-major
/// layout the coop GEMM reads, the per-row scale applied and, when `rotate`, the convrot
/// rotation undone along k. Hand-assembled for the shared memory: the FWHT a thread
/// keeps in a private array spills, measured at 2.3 s of a 3.2 s prompt pass.
///
/// One workgroup of 256 threads per `rows` rows (`woPackRows`) by one 256-wide k group:
/// a coalesced load into f32 shared [rows][257], the radix-4 FWHT with each stage's butterflies spread
/// over every lane (consecutive lanes take consecutive rows, which the 257 pad puts in
/// distinct banks), then coalesced 16-bit pairs out. k past `cols`
/// up to its 64 pad is written as zero, which the GEMM multiplies against a zero
/// activation. Bindings: 0 = weight words, 1 = out words, 2 = row scale f32. Push:
/// stride/4, rows, n_pad, cols. Dispatch (ceil(rows/tile rows), ceil(cols/256)).
pub fn buildIntWoPack(gpa: std.mem.Allocator, rows_per_tile: u32, rotate: bool, bf16: bool) ![]align(4) u8 {
    const R = rows_per_tile;
    std.debug.assert(R >= 8 and R <= 32 and std.math.isPowerOfTwo(R));
    const lg = std.math.log2_int;
    const LANES: u32 = 256;
    const PAD: u32 = 257;
    const SC: u32 = R * PAD;
    const SH_LEN: u32 = SC + R;

    var t: std.ArrayList(u8) = .empty;
    defer t.deinit(gpa);
    var em = Emit{ .w = &t, .gpa = gpa };
    var arena_inst = std.heap.ArenaAllocator.init(gpa);
    defer arena_inst.deinit();
    const ar = arena_inst.allocator();
    const tmp = struct {
        fn f(a2: std.mem.Allocator, i: u32) ![]const u8 {
            return a2.print("%t{d}", .{i});
        }
    }.f;

    try em.line("OpCapability Shader", .{});
    try em.line("OpCapability Float16", .{});
    try em.line("OpCapability VulkanMemoryModel", .{});
    try em.line("OpExtension \"SPV_KHR_vulkan_memory_model\"", .{});
    try em.line("%ext = OpExtInstImport \"GLSL.std.450\"", .{});
    try em.line("OpMemoryModel Logical Vulkan", .{});
    try em.line("OpEntryPoint GLCompute %main \"main\" %gid %lid %vw %vo %vs %vpc %vsh", .{});
    try em.line("OpExecutionMode %main LocalSize {d} 1 1", .{LANES});
    try em.line("OpDecorate %gid BuiltIn WorkgroupId", .{});
    try em.line("OpDecorate %lid BuiltIn LocalInvocationId", .{});
    try em.line("OpDecorate %arr_f32 ArrayStride 4", .{});
    try em.line("OpDecorate %arr_u32 ArrayStride 4", .{});
    for ([_][]const u8{ "sw", "so", "ss" }) |n| {
        try em.line("OpDecorate %{s} Block", .{n});
        try em.line("OpMemberDecorate %{s} 0 Offset 0", .{n});
    }
    for ([_][]const u8{ "vw", "vo", "vs" }, 0..) |v, b| {
        try em.line("OpDecorate %{s} DescriptorSet 0", .{v});
        try em.line("OpDecorate %{s} Binding {d}", .{ v, b });
    }
    try em.line("OpDecorate %spc Block", .{});
    for (0..4) |i| try em.line("OpMemberDecorate %spc {d} Offset {d}", .{ i, 4 * i });

    try em.line("%void = OpTypeVoid", .{});
    try em.line("%fnvoid = OpTypeFunction %void", .{});
    try em.line("%u32 = OpTypeInt 32 0", .{});
    try em.line("%s32 = OpTypeInt 32 1", .{});
    try em.line("%f32 = OpTypeFloat 32", .{});
    try em.line("%f16 = OpTypeFloat 16", .{});
    try em.line("%v2f16 = OpTypeVector %f16 2", .{});
    try em.line("%bool = OpTypeBool", .{});
    try em.line("%v3u = OpTypeVector %u32 3", .{});
    try em.line("%ptr_in_v3 = OpTypePointer Input %v3u", .{});
    try em.line("%gid = OpVariable %ptr_in_v3 Input", .{});
    try em.line("%lid = OpVariable %ptr_in_v3 Input", .{});
    try em.line("%arr_f32 = OpTypeRuntimeArray %f32", .{});
    try em.line("%arr_u32 = OpTypeRuntimeArray %u32", .{});
    try em.line("%sw = OpTypeStruct %arr_u32", .{});
    try em.line("%so = OpTypeStruct %arr_u32", .{});
    try em.line("%ss = OpTypeStruct %arr_f32", .{});
    try em.line("%ptr_sw = OpTypePointer StorageBuffer %sw", .{});
    try em.line("%ptr_so = OpTypePointer StorageBuffer %so", .{});
    try em.line("%ptr_ss = OpTypePointer StorageBuffer %ss", .{});
    try em.line("%vw = OpVariable %ptr_sw StorageBuffer", .{});
    try em.line("%vo = OpVariable %ptr_so StorageBuffer", .{});
    try em.line("%vs = OpVariable %ptr_ss StorageBuffer", .{});
    try em.line("%ptr_sb_u32 = OpTypePointer StorageBuffer %u32", .{});
    try em.line("%ptr_sb_f32 = OpTypePointer StorageBuffer %f32", .{});
    try em.line("%spc = OpTypeStruct %u32 %u32 %u32 %u32", .{});
    try em.line("%ptr_pc = OpTypePointer PushConstant %spc", .{});
    try em.line("%vpc = OpVariable %ptr_pc PushConstant", .{});
    try em.line("%ptr_pc_u32 = OpTypePointer PushConstant %u32", .{});
    try em.line("%c_shlen = OpConstant %u32 {d}", .{SH_LEN});
    try em.line("%sh = OpTypeArray %f32 %c_shlen", .{});
    try em.line("%ptr_wg_sh = OpTypePointer Workgroup %sh", .{});
    try em.line("%vsh = OpVariable %ptr_wg_sh Workgroup", .{});
    try em.line("%ptr_wg_f32 = OpTypePointer Workgroup %f32", .{});
    for ([_]u32{ 0, 1, 2, 3, 4, 5, 7, 8, 12, 15, 16, 24, 31, 32, 48, 63, 64, 128, 192, 256, 264, PAD, SC, 0x7FFF }) |v|
        try em.line("%cu_{d} = OpConstant %u32 {d}", .{ v, v });
    try em.line("%cu_not63 = OpConstant %u32 {d}", .{~@as(u32, 63)});
    // Tile shape: R rows, R/4 row-quads per k on load, R/2 row-pairs per k on store.
    for ([_]struct { []const u8, u32 }{
        .{ "R", R },             .{ "Rm1", R - 1 },        .{ "lgR", lg(u32, R) },
        .{ "q", R / 4 },         .{ "qm1", R / 4 - 1 },    .{ "lgq", lg(u32, R / 4) },
        .{ "h", R / 2 },         .{ "hm1", R / 2 - 1 },    .{ "lgh", lg(u32, R / 2) },
    }) |c| try em.line("%c_{s} = OpConstant %u32 {d}", .{ c[0], c[1] });
    try em.line("%cf_0 = OpConstant %f32 0", .{});
    try em.line("%cf_scale = OpConstant %f32 {d}", .{@as(u32, @bitCast(@as(f32, if (rotate) 1.0 / 16.0 else 1.0)))});

    try em.line("%main = OpFunction %void None %fnvoid", .{});
    try em.line("%entry = OpLabel", .{});
    const gidv = em.id();
    try em.line("%t{d} = OpLoad %v3u %gid", .{gidv});
    const tile = em.id();
    try em.line("%t{d} = OpCompositeExtract %u32 %t{d} 0", .{ tile, gidv });
    const grp = em.id();
    try em.line("%t{d} = OpCompositeExtract %u32 %t{d} 1", .{ grp, gidv });
    const lidv = em.id();
    try em.line("%t{d} = OpLoad %v3u %lid", .{lidv});
    const tid = em.id();
    try em.line("%t{d} = OpCompositeExtract %u32 %t{d} 0", .{ tid, lidv });
    var pc: [4]u32 = undefined;
    for (&pc, 0..) |*v, i| {
        const pp = em.id();
        try em.line("%t{d} = OpAccessChain %ptr_pc_u32 %vpc %cu_{d}", .{ pp, i });
        v.* = em.id();
        try em.line("%t{d} = OpLoad %u32 %t{d}", .{ v.*, pp });
    }
    const sw, const rows, const npad, const cols = pc;
    const r0 = em.id();
    try em.line("%t{d} = OpIMul %u32 %t{d} %c_R", .{ r0, tile });
    const k0 = em.id();
    try em.line("%t{d} = OpIMul %u32 %t{d} %cu_256", .{ k0, grp });
    const rq0 = em.id();
    try em.line("%t{d} = OpShiftRightLogical %u32 %t{d} %cu_2", .{ rq0, r0 });
    const kp63 = em.id();
    try em.line("%t{d} = OpIAdd %u32 %t{d} %cu_63", .{ kp63, cols });
    const kpad = em.id();
    try em.line("%t{d} = OpBitwiseAnd %u32 %t{d} %cu_not63", .{ kpad, kp63 });
    var cur: []const u8 = "%entry";

    // Load: word w of the tile holds rows 4*(w%(R/4)).. +3 at k = k0 + w/(R/4).
    {
        const L = try em.openLoop("%c_q", cur);
        const w0 = em.id();
        try em.line("%t{d} = OpIMul %u32 %t{d} %cu_256", .{ w0, L.iv });
        const w = em.id();
        try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ w, w0, tid });
        const kk = em.id();
        try em.line("%t{d} = OpShiftRightLogical %u32 %t{d} %c_lgq", .{ kk, w });
        const rq = em.id();
        try em.line("%t{d} = OpBitwiseAnd %u32 %t{d} %c_qm1", .{ rq, w });
        const k = em.id();
        try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ k, k0, kk });
        const rowq = em.id();
        try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ rowq, rq0, rq });
        const okk = em.id();
        try em.line("%t{d} = OpULessThan %bool %t{d} %t{d}", .{ okk, k, cols });
        const okr = em.id();
        try em.line("%t{d} = OpULessThan %bool %t{d} %t{d}", .{ okr, rowq, sw });
        const ok = em.id();
        try em.line("%t{d} = OpLogicalAnd %bool %t{d} %t{d}", .{ ok, okk, okr });
        const ks = em.id();
        try em.line("%t{d} = OpIMul %u32 %t{d} %t{d}", .{ ks, k, sw });
        const gi0 = em.id();
        try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ gi0, ks, rowq });
        const gi = em.id();
        try em.line("%t{d} = OpSelect %u32 %t{d} %t{d} %cu_0", .{ gi, ok, gi0 });
        const wp = em.id();
        try em.line("%t{d} = OpAccessChain %ptr_sb_u32 %vw %cu_0 %t{d}", .{ wp, gi });
        const raw = em.id();
        try em.line("%t{d} = OpLoad %u32 %t{d}", .{ raw, wp });
        const word = em.id();
        try em.line("%t{d} = OpSelect %u32 %t{d} %t{d} %cu_0", .{ word, ok, raw });
        const ws = em.id();
        try em.line("%t{d} = OpBitcast %s32 %t{d}", .{ ws, word });
        const rq4 = em.id();
        try em.line("%t{d} = OpShiftLeftLogical %u32 %t{d} %cu_2", .{ rq4, rq });
        for (0..4) |j| {
            const q = em.id();
            try em.line("%t{d} = OpBitFieldSExtract %s32 %t{d} %cu_{d} %cu_8", .{ q, ws, 8 * j });
            const f = em.id();
            try em.line("%t{d} = OpConvertSToF %f32 %t{d}", .{ f, q });
            const r = em.id();
            try em.line("%t{d} = OpIAdd %u32 %t{d} %cu_{d}", .{ r, rq4, j });
            const rp = em.id();
            try em.line("%t{d} = OpIMul %u32 %t{d} %cu_{d}", .{ rp, r, PAD });
            const si = em.id();
            try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ si, rp, kk });
            const sp = em.id();
            try em.line("%t{d} = OpAccessChain %ptr_wg_f32 %vsh %t{d}", .{ sp, si });
            try em.line("OpStore %t{d} %t{d}", .{ sp, f });
        }
        try em.closeLoop(L);
        cur = try tmp(ar, L.merge);
    }

    // The tile's row scales, before the barrier the FWHT needs anyway.
    {
        const sel = em.id();
        const do = em.id();
        const lt = em.id();
        try em.line("%t{d} = OpULessThan %bool %t{d} %c_R", .{ lt, tid });
        try em.line("OpSelectionMerge %t{d} None", .{sel});
        try em.line("OpBranchConditional %t{d} %t{d} %t{d}", .{ lt, do, sel });
        try em.line("%t{d} = OpLabel", .{do});
        const row = em.id();
        try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ row, r0, tid });
        const ok = em.id();
        try em.line("%t{d} = OpULessThan %bool %t{d} %t{d}", .{ ok, row, rows });
        const ri = em.id();
        try em.line("%t{d} = OpSelect %u32 %t{d} %t{d} %cu_0", .{ ri, ok, row });
        const sp = em.id();
        try em.line("%t{d} = OpAccessChain %ptr_sb_f32 %vs %cu_0 %t{d}", .{ sp, ri });
        const sv = em.id();
        try em.line("%t{d} = OpLoad %f32 %t{d}", .{ sv, sp });
        const sm = em.id();
        try em.line("%t{d} = OpFMul %f32 %t{d} %cf_scale", .{ sm, sv });
        const sz = em.id();
        try em.line("%t{d} = OpSelect %f32 %t{d} %t{d} %cf_0", .{ sz, ok, sm });
        const si = em.id();
        try em.line("%t{d} = OpIAdd %u32 %cu_{d} %t{d}", .{ si, SC, tid });
        const shp = em.id();
        try em.line("%t{d} = OpAccessChain %ptr_wg_f32 %vsh %t{d}", .{ shp, si });
        try em.line("OpStore %t{d} %t{d}", .{ shp, sz });
        try em.line("OpBranch %t{d}", .{sel});
        try em.line("%t{d} = OpLabel", .{sel});
        cur = try tmp(ar, sel);
    }
    try em.line("OpControlBarrier %cu_2 %cu_2 %cu_264", .{});

    if (rotate) {
        inline for (.{ 1, 4, 16, 64 }, 0..) |st, si| {
            // Butterfly b = iv*256 + tid of the tile's R x 64: row b%R, slot b/R.
            const L = try em.openLoop("%c_q", cur);
            const b0 = em.id();
            try em.line("%t{d} = OpIMul %u32 %t{d} %cu_256", .{ b0, L.iv });
            const b = em.id();
            try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ b, b0, tid });
            const brow = em.id();
            try em.line("%t{d} = OpBitwiseAnd %u32 %t{d} %c_Rm1", .{ brow, b });
            const j = em.id();
            try em.line("%t{d} = OpShiftRightLogical %u32 %t{d} %c_lgR", .{ j, b });
            const tbase = em.id();
            try em.line("%t{d} = OpIMul %u32 %t{d} %cu_{d}", .{ tbase, brow, PAD });
            const lo = em.id();
            try em.line("%t{d} = OpBitwiseAnd %u32 %t{d} %cu_{d}", .{ lo, j, st - 1 });
            const hi = em.id();
            try em.line("%t{d} = OpISub %u32 %t{d} %t{d}", .{ hi, j, lo });
            const hi4 = em.id();
            try em.line("%t{d} = OpShiftLeftLogical %u32 %t{d} %cu_2", .{ hi4, hi });
            const p0 = em.id();
            try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ p0, hi4, lo });
            const base = em.id();
            try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ base, tbase, p0 });
            var ptr: [4]u32 = undefined;
            var e: [4]u32 = undefined;
            for (0..4) |i| {
                const idx = em.id();
                try em.line("%t{d} = OpIAdd %u32 %t{d} %cu_{d}", .{ idx, base, i * st });
                ptr[i] = em.id();
                try em.line("%t{d} = OpAccessChain %ptr_wg_f32 %vsh %t{d}", .{ ptr[i], idx });
                e[i] = em.id();
                try em.line("%t{d} = OpLoad %f32 %t{d}", .{ e[i], ptr[i] });
            }
            const pq = em.id();
            try em.line("%t{d} = OpFAdd %f32 %t{d} %t{d}", .{ pq, e[0], e[1] });
            const qd = em.id();
            try em.line("%t{d} = OpFSub %f32 %t{d} %t{d}", .{ qd, e[2], e[3] });
            const rd = em.id();
            try em.line("%t{d} = OpFSub %f32 %t{d} %t{d}", .{ rd, e[0], e[1] });
            const sd = em.id();
            try em.line("%t{d} = OpFAdd %f32 %t{d} %t{d}", .{ sd, e[2], e[3] });
            const outs = [4][3]u32{ .{ 0, pq, qd }, .{ 1, pq, qd }, .{ 0, rd, sd }, .{ 1, sd, rd } };
            for (outs, 0..) |o, i| {
                const v = em.id();
                try em.line("%t{d} = {s} %f32 %t{d} %t{d}", .{ v, if (o[0] == 0) "OpFAdd" else "OpFSub", o[1], o[2] });
                try em.line("OpStore %t{d} %t{d}", .{ ptr[i], v });
            }
            try em.closeLoop(L);
            cur = try tmp(ar, L.merge);
            if (si < 3) try em.line("OpControlBarrier %cu_2 %cu_2 %cu_264", .{});
        }
        try em.line("OpControlBarrier %cu_2 %cu_2 %cu_264", .{});
    }

    // Out: word w holds rows 2*(w%(R/2)), +1 at k = k0 + w/(R/2).
    {
        const half = em.id();
        try em.line("%t{d} = OpShiftRightLogical %u32 %t{d} %cu_1", .{ half, npad });
        const rp0 = em.id();
        try em.line("%t{d} = OpShiftRightLogical %u32 %t{d} %cu_1", .{ rp0, r0 });
        const L = try em.openLoop("%c_h", cur);
        const w0 = em.id();
        try em.line("%t{d} = OpIMul %u32 %t{d} %cu_256", .{ w0, L.iv });
        const w = em.id();
        try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ w, w0, tid });
        const kk = em.id();
        try em.line("%t{d} = OpShiftRightLogical %u32 %t{d} %c_lgh", .{ kk, w });
        const rp = em.id();
        try em.line("%t{d} = OpBitwiseAnd %u32 %t{d} %c_hm1", .{ rp, w });
        const k = em.id();
        try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ k, k0, kk });
        const orow = em.id();
        try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ orow, rp0, rp });
        const okk = em.id();
        try em.line("%t{d} = OpULessThan %bool %t{d} %t{d}", .{ okk, k, kpad });
        const okn = em.id();
        try em.line("%t{d} = OpULessThan %bool %t{d} %t{d}", .{ okn, orow, half });
        const ok = em.id();
        try em.line("%t{d} = OpLogicalAnd %bool %t{d} %t{d}", .{ ok, okk, okn });
        const sel = em.id();
        const do = em.id();
        try em.line("OpSelectionMerge %t{d} None", .{sel});
        try em.line("OpBranchConditional %t{d} %t{d} %t{d}", .{ ok, do, sel });
        try em.line("%t{d} = OpLabel", .{do});
        var bits: [2]u32 = undefined;
        var hv: [2]u32 = undefined;
        for (0..2) |j| {
            const r = em.id();
            try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ r, rp, rp });
            const rj = em.id();
            try em.line("%t{d} = OpIAdd %u32 %t{d} %cu_{d}", .{ rj, r, j });
            const rpad = em.id();
            try em.line("%t{d} = OpIMul %u32 %t{d} %cu_{d}", .{ rpad, rj, PAD });
            const si = em.id();
            try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ si, rpad, kk });
            const sp = em.id();
            try em.line("%t{d} = OpAccessChain %ptr_wg_f32 %vsh %t{d}", .{ sp, si });
            const v = em.id();
            try em.line("%t{d} = OpLoad %f32 %t{d}", .{ v, sp });
            const sci = em.id();
            try em.line("%t{d} = OpIAdd %u32 %cu_{d} %t{d}", .{ sci, SC, rj });
            const scp = em.id();
            try em.line("%t{d} = OpAccessChain %ptr_wg_f32 %vsh %t{d}", .{ scp, sci });
            const scv = em.id();
            try em.line("%t{d} = OpLoad %f32 %t{d}", .{ scv, scp });
            const x = em.id();
            try em.line("%t{d} = OpFMul %f32 %t{d} %t{d}", .{ x, v, scv });
            if (bf16) {
                // Round to nearest even on the top 16 bits.
                const b = em.id();
                try em.line("%t{d} = OpBitcast %u32 %t{d}", .{ b, x });
                const sh16 = em.id();
                try em.line("%t{d} = OpShiftRightLogical %u32 %t{d} %cu_16", .{ sh16, b });
                const odd = em.id();
                try em.line("%t{d} = OpBitwiseAnd %u32 %t{d} %cu_1", .{ odd, sh16 });
                const rne = em.id();
                try em.line("%t{d} = OpIAdd %u32 %t{d} %cu_{d}", .{ rne, odd, 0x7FFF });
                const sum = em.id();
                try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ sum, b, rne });
                bits[j] = em.id();
                try em.line("%t{d} = OpShiftRightLogical %u32 %t{d} %cu_16", .{ bits[j], sum });
            } else {
                hv[j] = em.id();
                try em.line("%t{d} = OpFConvert %f16 %t{d}", .{ hv[j], x });
            }
        }
        const packed_w = em.id();
        if (bf16) {
            const hi = em.id();
            try em.line("%t{d} = OpShiftLeftLogical %u32 %t{d} %cu_16", .{ hi, bits[1] });
            try em.line("%t{d} = OpBitwiseOr %u32 %t{d} %t{d}", .{ packed_w, bits[0], hi });
        } else {
            const vec = em.id();
            try em.line("%t{d} = OpCompositeConstruct %v2f16 %t{d} %t{d}", .{ vec, hv[0], hv[1] });
            try em.line("%t{d} = OpBitcast %u32 %t{d}", .{ packed_w, vec });
        }
        const kh = em.id();
        try em.line("%t{d} = OpIMul %u32 %t{d} %t{d}", .{ kh, k, half });
        const oi = em.id();
        try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ oi, kh, orow });
        const op = em.id();
        try em.line("%t{d} = OpAccessChain %ptr_sb_u32 %vo %cu_0 %t{d}", .{ op, oi });
        try em.line("OpStore %t{d} %t{d}", .{ op, packed_w });
        try em.line("OpBranch %t{d}", .{sel});
        try em.line("%t{d} = OpLabel", .{sel});
        try em.closeLoop(L);
    }

    try em.line("OpReturn", .{});
    try em.line("OpFunctionEnd", .{});
    return sasm.assembleChecked(gpa, sasm.version_1_5, t.items);
}

/// Shared-memory staged variant with fused fp8 decode and double-buffered
/// k sub-slabs: LocalSize (32,4) = 4 subgroups; each workgroup computes a
/// 128(m) x 128(n) tile of C, stepping k by 64 as two 32-deep sub-slabs.
/// BOTH operands stage through one workgroup f16 array: B decodes into
/// [0, 8192) (2 x 32x128), A copies into [8192, 16384) (2 x 128x32), 32 KB
/// total, still 3 workgroups/SM by shared. Each half-step, the 128 threads
/// first issue the uvec4 global loads for the *next* sub-slab (2 raw-e4m3
/// quads for B, 4 f16 quads for A), then run the MMAs against the current
/// one (all fragment loads ldmatrix from shared), then store the loaded
/// words into the other buffer, the global-load latency hides under
/// tensor-core work. 2 barriers per 64 k. The dequant scale is folded into
/// A by the caller (f32_to_h16). Bindings: 0 = A viewed as uvec4 (staging
/// loads), 2 = C (f32), 3 = B (raw fp8 viewed as uvec4).
/// Push: {m, n, k, stride_bytes} u32; n, stride multiples of 128, k a
/// multiple of 64, m of 128.
/// GEMM occupancy experiment (lever 1) toggles for the fp8 coop pipeline;
/// the f16-weight (VAE) pipeline always builds 4-warp/f32-acc since its
/// padded widths aren't 256-multiples. 8 warps is the preference; a device
/// whose shared memory cannot hold it gets 4 (`Context.coop_wgn`).
pub const coop_warps8 = true;
pub const coop_acc_h16 = true;

/// The fp8 GEMM's wg tile N width, which the dispatch divides rows by.
pub fn coopWgn(warps8: bool) u32 {
    return if (warps8) 256 else 128;
}

/// Lanes per subgroup that every coop kernel in this file is authored for:
/// each shader declares `LocalSize (subgroup_lanes, NWARPS, 1)` so one warp
/// (the X dimension) maps to exactly one subgroup, and the cooperative-matrix
/// fragments are distributed across those lanes. The value is a property of
/// how these kernels are written (a "warp" is 32 wide, the NVIDIA/PTX model),
/// NOT of any particular GPU. A device whose native subgroup size differs
/// (AMD RADV runs wave64) must have its coop pipelines pinned to this size via
/// VK_EXT_subgroup_size_control, or the fragments span the wrong lanes and the
/// GEMM returns zeros. Single source of truth for the pin in context.zig.
pub const subgroup_lanes: u32 = 32;

/// `buildGemmShared` as an implicit-GEMM 3x3 convolution: A is never materialized,
/// each 8-channel quad of a row's sub-slab is read from the one tap it lies in, from
/// the channel-last source (binding 0) at the row's output position, `im2col_sd`'s
/// tap math, zero in the padding and past the patch. B is the conv's k-major coop weight
/// (binding 3), binding 1 the f32 bias, binding 2 the `[m][co]` output. The epilogue
/// adds the bias, applies the relu when asked, and stores at the output's type with
/// no padding, which is why a launch covers whole wg tiles only.
///
/// Pushes `EltPush`: u0 = co | n_pad << 16 (the weight's row stride), u1 = k_pad,
/// u2 = ci | src w << 16, u3 = grid h | grid w << 16 (where the taps pad: the output
/// grid when upsampling), u4 = out w, u5 = first position, u6 = flags (1 fused
/// nearest-2x upsample, 2 stride 2, 4 relu, 8 dense: a plain `[m][ci]` GEMM, see
/// `flag_dense`). Requires ci % 8 == 0.
pub const ConvGemm = struct {
    /// The output is f32 rather than the operand's 16-bit type.
    out_f32: bool,
    /// The source is f32: divided by `act_div` (push f0) as it is cast to the f16
    /// operand, and the accumulators multiplied back before the bias, so a value past
    /// f16's range survives the cast.
    src_f32: bool = false,
    /// Built for `flag_dense` alone: A is a 16-bit `[rows][k]` operand with K a whole
    /// number of 64 (push word 1) and rows past the dispatch's zero, read as the plain
    /// GEMM reads it; the product is multiplied by push f0 before the bias, and rows
    /// from push word 3 on, counted from the dispatch's first, are not stored.
    dense: bool = false,

    pub const flag_up: u32 = 1;
    pub const flag_stride2: u32 = 2;
    pub const flag_relu: u32 = 4;
    /// A dense GEMM rather than a conv: row p reads `[p][ci]` of the source as it is,
    /// K is `ci`, and the spatial words go unread.
    pub const flag_dense: u32 = 8;
};

/// One output fragment of the conv epilogue: `acc` (times push f0 for an f32 source
/// or `dense`) plus the bias tile's columns at `wn + coln`, then unless `dense` floored at
/// `%pfloor` (0 for a relu, -inf otherwise) element by element through a Function
/// variable, since a fragment's element order is the driver's. Returns the fragment
/// to store, converted to the output's type.
fn convEpilogue(em: *Emit, kp: anytype, nm: anytype, acc_in: u32, wn: u32, coln: []const u8, wgn: u32, out_f32: bool, src_f32: bool, dense: bool, block: *[]const u8) !u32 {
    var acc = acc_in;
    if (src_f32 or dense) {
        acc = em.id();
        try em.line("%t{d} = OpMatrixTimesScalar %mat_c %t{d} %pdiv", .{ acc, acc_in });
    }
    const boff = em.id();
    try em.line("%t{d} = OpIAdd %u32 %t{d} %{s}", .{ boff, wn, coln });
    const bptr = em.id();
    try em.line("%t{d} = OpAccessChain %ptr_wg_f32 %vbiassh %t{d}", .{ bptr, boff });
    const bias = em.id();
    try em.line("%t{d} = OpCooperativeMatrixLoadKHR %mat_c %t{d} %c_u0 %{s}", .{ bias, bptr, try kp.get(wgn) });
    const sum = em.id();
    try em.line("%t{d} = OpFAdd %mat_c %t{d} %t{d}", .{ sum, acc, bias });
    if (dense) {
        if (out_f32) return sum;
        const o = em.id();
        try em.line("%t{d} = OpFConvert %mat_o %t{d}", .{ o, sum });
        return o;
    }
    try em.line("OpStore %vtile %t{d}", .{sum});
    const len = em.id();
    try em.line("%t{d} = OpCooperativeMatrixLengthKHR %u32 %mat_c", .{len});
    const L = try em.openLoop(try nm.f("%t{d}", .{len}), block.*);
    const ep = em.id();
    try em.line("%t{d} = OpAccessChain %ptr_fn_f32 %vtile %t{d}", .{ ep, L.iv });
    const v = em.id();
    try em.line("%t{d} = OpLoad %f32 %t{d}", .{ v, ep });
    const lt = em.id();
    try em.line("%t{d} = OpFOrdLessThan %bool %t{d} %pfloor", .{ lt, v });
    const nv = em.id();
    try em.line("%t{d} = OpSelect %f32 %t{d} %pfloor %t{d}", .{ nv, lt, v });
    try em.line("OpStore %t{d} %t{d}", .{ ep, nv });
    try em.closeLoop(L);
    block.* = try nm.f("%t{d}", .{L.merge});
    const res = em.id();
    try em.line("%t{d} = OpLoad %mat_c %vtile", .{res});
    if (out_f32) return res;
    const o = em.id();
    try em.line("%t{d} = OpFConvert %mat_o %t{d}", .{ o, res });
    return o;
}

/// `row_s + off`, the first row of a fragment.
fn fragRow(em: *Emit, row_s: u32, off: u32, kp: anytype) !u32 {
    if (off == 0) return row_s;
    const r = em.id();
    try em.line("%t{d} = OpIAdd %u32 %t{d} %{s}", .{ r, row_s, try kp.get(off) });
    return r;
}

const BoundedStore = struct {
    frag_m: u32,
    frag_n: u32,
    out_f32: bool,
    /// The output array's element type.
    elem: []const u8,
    /// The fragment's first row, counted from the dispatch's first.
    row: u32,
    /// Its first column.
    col: u32,
    /// The output at (row, col).
    ptr: u32,
    val: u32,
    /// This warp's scratch in `%vbsh`, in quads.
    scratch: u32,
    lane: u32,
};

/// Every constant `boundedStore` and the dense scratch ask for, requested ahead of the
/// function body.
fn boundedStoreConsts(kp: anytype, frag_m: u32, frag_n: u32, mt: usize, out_f32: bool) !void {
    _ = try kp.get(frag_m * frag_n / 4);
    for (1..mt) |r| _ = try kp.get(@as(u32, @intCast(r)) * frag_m);
    const epq: u32 = if (out_f32) 4 else 8;
    const qpr = frag_n / epq;
    const quads = frag_m * qpr;
    for ([_]u32{ frag_m, qpr, std.math.log2_int(u32, qpr), qpr - 1, epq, quads }) |v| _ = try kp.get(v);
    for (1..8) |v| _ = try kp.get(@intCast(v));
    var q0: u32 = subgroup_lanes;
    while (q0 < quads) : (q0 += subgroup_lanes) _ = try kp.get(q0);
}

/// The dense epilogue's store of one fragment: whole below `%pmrows` straight to the
/// output, nothing at or past it, and a fragment the bound cuts through staged in the
/// warp's scratch so each lane stores only rows below it. Every branch is on values
/// uniform across the subgroup.
fn boundedStore(em: *Emit, kp: anytype, b: BoundedStore) !void {
    const end = em.id();
    try em.line("%t{d} = OpIAdd %u32 %t{d} %{s}", .{ end, b.row, try kp.get(b.frag_m) });
    const whole = em.id();
    try em.line("%t{d} = OpULessThanEqual %bool %t{d} %pmrows", .{ whole, end });
    const l_whole = em.id();
    const l_part = em.id();
    const l_cut = em.id();
    const l_done = em.id();
    const l_join = em.id();
    try em.line("OpSelectionMerge %t{d} None", .{l_join});
    try em.line("OpBranchConditional %t{d} %t{d} %t{d}", .{ whole, l_whole, l_part });
    try em.line("%t{d} = OpLabel", .{l_whole});
    try em.line("OpCooperativeMatrixStoreKHR %t{d} %t{d} %c_u0 %pn", .{ b.ptr, b.val });
    try em.line("OpBranch %t{d}", .{l_join});

    try em.line("%t{d} = OpLabel", .{l_part});
    const any = em.id();
    try em.line("%t{d} = OpULessThan %bool %t{d} %pmrows", .{ any, b.row });
    try em.line("OpSelectionMerge %t{d} None", .{l_done});
    try em.line("OpBranchConditional %t{d} %t{d} %t{d}", .{ any, l_cut, l_done });
    try em.line("%t{d} = OpLabel", .{l_cut});
    // A quad holds 4 f32 or 8 16-bit elements; a fragment row is a whole number of
    // quads for every fragment width a device offers (8 or 16).
    const epq: u32 = if (b.out_f32) 4 else 8;
    const qpr = b.frag_n / epq;
    const quads = b.frag_m * qpr;
    std.debug.assert(qpr >= 1 and b.frag_n % epq == 0);
    const sp = em.id();
    try em.line("%t{d} = OpAccessChain %ptr_wg_q %vbsh %t{d}", .{ sp, b.scratch });
    try em.line("OpCooperativeMatrixStoreKHR %t{d} %t{d} %c_u0 %{s}", .{ sp, b.val, try kp.get(qpr) });
    try em.line("OpControlBarrier %c_scope_sub %c_scope_sub %c_u264", .{});
    var q0: u32 = 0;
    while (q0 < quads) : (q0 += subgroup_lanes) {
        var q = b.lane;
        if (q0 > 0) {
            q = em.id();
            try em.line("%t{d} = OpIAdd %u32 %t{d} %{s}", .{ q, b.lane, try kp.get(q0) });
        }
        const qrow = em.id();
        try em.line("%t{d} = OpShiftRightLogical %u32 %t{d} %{s}", .{ qrow, q, try kp.get(std.math.log2_int(u32, qpr)) });
        const orow = em.id();
        try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ orow, b.row, qrow });
        var ok = em.id();
        try em.line("%t{d} = OpULessThan %bool %t{d} %pmrows", .{ ok, orow });
        if (quads - q0 < subgroup_lanes) {
            const inq = em.id();
            try em.line("%t{d} = OpULessThan %bool %t{d} %{s}", .{ inq, q, try kp.get(quads) });
            const both = em.id();
            try em.line("%t{d} = OpLogicalAnd %bool %t{d} %t{d}", .{ both, ok, inq });
            ok = both;
        }
        const l_st = em.id();
        const l_skip = em.id();
        try em.line("OpSelectionMerge %t{d} None", .{l_skip});
        try em.line("OpBranchConditional %t{d} %t{d} %t{d}", .{ ok, l_st, l_skip });
        try em.line("%t{d} = OpLabel", .{l_st});
        const sq = em.id();
        try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ sq, b.scratch, q });
        const sqp = em.id();
        try em.line("%t{d} = OpAccessChain %ptr_wg_q %vbsh %t{d}", .{ sqp, sq });
        const quad = em.id();
        try em.line("%t{d} = OpLoad %v4u32 %t{d}", .{ quad, sqp });
        // Output element (orow, col + (q % qpr) * epq + e).
        const qc = em.id();
        try em.line("%t{d} = OpBitwiseAnd %u32 %t{d} %{s}", .{ qc, q, try kp.get(qpr - 1) });
        const qce = em.id();
        try em.line("%t{d} = OpIMul %u32 %t{d} %{s}", .{ qce, qc, try kp.get(epq) });
        const rmul = em.id();
        try em.line("%t{d} = OpIMul %u32 %t{d} %pn", .{ rmul, orow });
        const c0 = em.id();
        try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ c0, rmul, b.col });
        const base = em.id();
        try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ base, c0, qce });
        for (0..4) |w| {
            const word = em.id();
            try em.line("%t{d} = OpCompositeExtract %u32 %t{d} {d}", .{ word, quad, w });
            var vals: [2]u32 = undefined;
            const per: usize = if (b.out_f32) 1 else 2;
            if (b.out_f32) {
                vals[0] = em.id();
                try em.line("%t{d} = OpBitcast %f32 %t{d}", .{ vals[0], word });
            } else {
                const v2 = em.id();
                try em.line("%t{d} = OpBitcast %v2{s} %t{d}", .{ v2, b.elem, word });
                for (0..2) |h| {
                    vals[h] = em.id();
                    try em.line("%t{d} = OpCompositeExtract %{s} %t{d} {d}", .{ vals[h], b.elem, v2, h });
                }
            }
            for (0..per) |h| {
                const ei: u32 = @intCast(w * per + h);
                var idx = base;
                if (ei > 0) {
                    idx = em.id();
                    try em.line("%t{d} = OpIAdd %u32 %t{d} %{s}", .{ idx, base, try kp.get(ei) });
                }
                const op = em.id();
                try em.line("%t{d} = OpAccessChain %ptr_sc_f32 %vc %c_u0 %t{d}", .{ op, idx });
                try em.line("OpStore %t{d} %t{d}", .{ op, vals[h] });
            }
        }
        try em.line("OpBranch %t{d}", .{l_skip});
        try em.line("%t{d} = OpLabel", .{l_skip});
    }
    // The next fragment reuses the scratch.
    try em.line("OpControlBarrier %c_scope_sub %c_scope_sub %c_u264", .{});
    try em.line("OpBranch %t{d}", .{l_done});
    try em.line("%t{d} = OpLabel", .{l_done});
    try em.line("OpBranch %t{d}", .{l_join});
    try em.line("%t{d} = OpLabel", .{l_join});
}

/// Stores quad `v` at 16-bit element `base + 8 * qi` of `buildGemmShared`'s `%vbsh`.
fn storeQuad(e: *Emit, base: u32, qi: usize, v: u32) !void {
    const q = e.id();
    try e.line("%t{d} = OpShiftRightLogical %u32 %t{d} %c_u3", .{ q, base });
    var qn = q;
    if (qi > 0) {
        qn = e.id();
        try e.line("%t{d} = OpIAdd %u32 %t{d} %c_u{d}", .{ qn, q, qi });
    }
    const p = e.id();
    try e.line("%t{d} = OpAccessChain %ptr_wg_q %vbsh %t{d}", .{ p, qn });
    try e.line("OpStore %t{d} %t{d}", .{ p, v });
}

/// A row-major fragment of type `mat` from `%vbsh` at 16-bit element `off`, rows
/// `stride_q` quads apart.
fn loadFragLayout(e: *Emit, mat: []const u8, off: u32, stride_q: []const u8, layout: []const u8) !u32 {
    const q = e.id();
    try e.line("%t{d} = OpShiftRightLogical %u32 %t{d} %c_u3", .{ q, off });
    const p = e.id();
    try e.line("%t{d} = OpAccessChain %ptr_wg_q %vbsh %t{d}", .{ p, q });
    const m = e.id();
    try e.line("%t{d} = OpCooperativeMatrixLoadKHR %{s} %t{d} %{s} %{s}", .{ m, mat, p, layout, stride_q });
    return m;
}

fn loadFrag(e: *Emit, mat: []const u8, off: u32, stride_q: []const u8) !u32 {
    return loadFragLayout(e, mat, off, stride_q, "c_u0");
}

/// 48 KiB, the shared memory NVIDIA's Vulkan driver gives a workgroup: what the tests
/// and `dump-coop-spv` build at, standing in for a live device's limit.
pub const reference_shared: u64 = 48 * 1024;

/// Shared memory `buildGemmShared` declares: two 32-deep sub-slabs each of A
/// (`2 * wm` rows) and B (`nwarps / 2 * wn` columns), every row padded by 8 elements
/// when `padded`.
pub fn gemmSharedBytes(wm: u32, wn: u32, nwarps: u32, padded: bool) u32 {
    const a_rows = 2 * wm;
    const wg_n = (nwarps / 2) * wn;
    const pad: u32 = if (padded) 8 else 0;
    return 2 * (2 * a_rows * (32 + pad) + 2 * 32 * (wg_n + pad));
}

/// `b_f16 = false`: B is raw k-major e4m3 (the DiT weights), SWAR-decoded
/// to f16 in the staging loop. `b_f16 = true`: B is pre-converted k-major
/// f16 (the VAE conv weights, zero-padded to rows%128 / cols%64 on the
/// CPU) and staging is a plain uvec4 copy like the A slab. Everything else
/// (tiling, double buffering, MMA section, C store) is identical.
///
/// `warps8`: 2x4 warp grid over a 128x256 wg tile (LocalSize (32,8), B
/// slabs double to 32 KB -> 48 KB total shared, rows must be %256) instead
/// of the 2x2 grid over 128x128 (32 KB, 3 wgs/SM). At ~165 regs/thread the
/// wide tile is register-gated (occupancy experiment, lever 1); pair with
/// `acc_h16` (f16 accumulators, converted to f32 at the C store) to fit
/// 2 wgs/SM at <= 128 regs. acc_h16 changes accumulation NUMERICS, gate
/// any keep on the DiT parity fixture.
/// Block-quant weight format read directly by the cooperative GEMM's B staging
/// (row-major GGUF layout): dequantized to f16 into shared memory on the way in,
/// replacing the separate dequant + k-major transpose global passes.
pub const QuantKind = enum { q4_k, q5_k, q6_k };

/// Shared bytes of the quantized-B coop GEMM: B is column-major within a sub-slab
/// (`WGN` columns of `32 + pad` k elements) so each weight row arrives as one
/// contiguous per-thread dequant stream.
pub fn gemmSharedBytesQ(wm: u32, wn: u32, nwarps: u32, padded: bool) u32 {
    const a_rows = 2 * wm;
    const wg_n = (nwarps / 2) * wn;
    const pad: u32 = if (padded) 8 else 0;
    const b_slab = wg_n * (32 + pad);
    const a_slab = a_rows * (32 + pad);
    return 2 * (2 * b_slab + 2 * a_slab);
}

pub fn buildGemmShared(
    gpa: std.mem.Allocator,
    b_f16: bool,
    warps8: bool,
    acc_h16: bool,
    c_h16: bool,
    bf16: bool,
    frag_m: u32,
    frag_n: u32,
    /// Side of the square per-warp output tile, in elements. This is the knob that
    /// trades accumulator registers for work per warp: at 64 a lane holds 128 f32
    /// accumulators (fine where a thread has ~255 registers, as on NVIDIA), at 32 it
    /// holds 32 (which is about what an Intel Xe lane gets at SIMD32). Must be a
    /// multiple of both fragment dimensions.
    warp_tile: u32,
    /// N side of the warp tile. Separate from the M side because the two cost
    /// different things: M costs A fragments and rows of shared A, N costs B
    /// fragments and the width of the whole wg tile.
    warp_tile_n_in: u32,
    /// The device's shared memory per workgroup: the slab rows are padded when the
    /// padded slabs fit in it (`gemmSharedBytes`).
    max_shared: u64,
    /// Set for the implicit-GEMM 3x3 convolution (`ConvGemm`), whose output it names.
    conv: ?ConvGemm,
) ![]align(4) u8 {
    return buildGemmSharedImpl(gpa, b_f16, warps8, acc_h16, c_h16, bf16, frag_m, frag_n, warp_tile, warp_tile_n_in, max_shared, conv, null);
}

/// `buildGemmShared` for a quantized f16-weight GEMM: B is raw row-major block-quant
/// weights read and dequantized inline; A is the f16 activation plane as before.
pub fn buildGemmSharedQuant(
    gpa: std.mem.Allocator,
    kind: QuantKind,
    frag_m: u32,
    frag_n: u32,
    warp_tile: u32,
    warp_tile_n_in: u32,
    max_shared: u64,
) ![]align(4) u8 {
    return buildGemmSharedImpl(gpa, true, false, false, false, false, frag_m, frag_n, warp_tile, warp_tile_n_in, max_shared, null, kind);
}

fn buildGemmSharedImpl(
    gpa: std.mem.Allocator,
    b_f16: bool,
    warps8: bool,
    acc_h16: bool,
    c_h16: bool,
    bf16: bool,
    frag_m: u32,
    frag_n: u32,
    warp_tile: u32,
    warp_tile_n_in: u32,
    max_shared: u64,
    conv: ?ConvGemm,
    quant: ?QuantKind,
) ![]align(4) u8 {
    // Fragment M/N come from the device (NVIDIA and AMD offer 16x16, Intel Alchemist
    // only 8x8); K is 16 on every config we accept, which is what lets the 32-deep
    // staging stay two k sub-steps and the whole staging path stay shape-independent.
    // The warp tile is covered by MT x NT fragments instead of a fixed 4x4.
    const frag_k: u32 = 16;
    // Per-warp output tile, in elements: a 128-row wg tile over 2 warp rows, and WGN
    // columns over WGN/64 warp columns. It does not move when the fragment shape does,
    // so a smaller fragment means more fragments per warp, not a smaller warp, and the
    // staging and host-side dispatch geometry stay untouched.
    const warp_tile_m: u32 = warp_tile;
    const warp_tile_n: u32 = warp_tile_n_in;
    const MT: usize = warp_tile_m / frag_m;
    const NT: usize = warp_tile_n / frag_n;
    std.debug.assert(warp_tile_m % frag_m == 0 and warp_tile_n % frag_n == 0);
    std.debug.assert(MT <= 8 and NT <= 8);
    // bf16 mode: the A/B operands (activations + weights) are bfloat16 instead
    // of IEEE f16, same 16-bit storage, so the staging is a bitwise copy and
    // only the type annotations change. Requires b_f16 (weight already 16-bit,
    // no fp8 dequant) and f32 accumulate. `E` names the A/B element type.
    std.debug.assert(!bf16 or (b_f16 and !acc_h16 and !c_h16));
    const E = if (bf16) "bf16" else "f16";
    // c_h16 stores C half-precision (binding 2 becomes an f16 array). Only
    // meaningful with f16 accumulators, where it is exact: the f32 store it
    // replaces was just a widening of the f16 accumulator values.
    std.debug.assert(!c_h16 or acc_h16);
    std.debug.assert(conv == null or (b_f16 and !warps8 and !acc_h16 and !c_h16));
    const cv_f32 = if (conv) |c| c.out_f32 else false;
    const cv_src32 = if (conv) |c| c.src_f32 else false;
    std.debug.assert(!cv_src32 or !bf16);
    const cv_dense = if (conv) |c| c.dense else false;
    std.debug.assert(!cv_dense or !cv_src32);
    // Shared row strides, padded by 8 elements where that fits so the 8 rows of a
    // fragment load fall in distinct 16-byte bank groups; the pad keeps each row
    // 16-byte aligned.
    const is_quant = quant != null;
    const sh_bytes_padded = if (is_quant) gemmSharedBytesQ(warp_tile, warp_tile_n_in, if (warps8) 8 else 4, true) else gemmSharedBytes(warp_tile, warp_tile_n_in, if (warps8) 8 else 4, true);
    const pad: u32 = if (sh_bytes_padded <= max_shared) 8 else 0;
    const A_STRIDE: u32 = 32 + pad;
    // Workgroup geometry. The warp grid is always 2 rows x NWARPS/2 columns of
    // `warp_tile`-square warp tiles, so the wg tile follows the warp tile: shrinking
    // the warp tile is how a device with a smaller register budget per lane keeps its
    // accumulators resident instead of spilling. Everything below is derived, so no
    // staging or dispatch constant needs to know which tile was picked.
    const NWARPS: u32 = if (warps8) 8 else 4;
    const A_ROWS: u32 = 2 * warp_tile_m; // wg tile M height
    const WGN: u32 = (NWARPS / 2) * warp_tile_n; // wg tile N width
    const THREADS: u32 = NWARPS * subgroup_lanes;
    const A_SLAB: u32 = A_ROWS * A_STRIDE;
    // Row-major B is [32 k][WGN n]; quant B is column-major [WGN n][32 k] so a
    // weight row's 32 dequantized k values are contiguous. `B_STRIDE` in both is
    // the stride between the fragment's outer rows (k for row-major, n for col).
    const B_STRIDE: u32 = if (is_quant) 32 + pad else WGN + pad;
    const B_SLAB: u32 = if (is_quant) WGN * B_STRIDE else 32 * B_STRIDE; // one 32-deep k sub-slab
    const A_BASE: u32 = 2 * B_SLAB;
    std.debug.assert((A_BASE + 2 * A_SLAB) * 2 == (if (is_quant) gemmSharedBytesQ(warp_tile_m, warp_tile_n, NWARPS, pad != 0) else gemmSharedBytes(warp_tile_m, warp_tile_n, NWARPS, pad != 0)));
    if (is_quant) {
        // One thread per B column (weight row); the primary tile has WGN == THREADS.
        std.debug.assert(WGN == THREADS);
    }
    // A staging: one uvec4 carries 8 f16, so a sub-slab is A_ROWS * 32 / 8 quads.
    const AQ: usize = A_ROWS * 32 / 8 / THREADS;
    // B staging: `stage_chunk` f16 per thread per pass over a 32 x WGN sub-slab.
    const BQ: usize = 32 * WGN / 16 / THREADS;
    std.debug.assert(AQ >= 1 and AQ <= 4 and BQ >= 1 and BQ <= 4);

    var t: std.ArrayList(u8) = .empty;
    defer t.deinit(gpa);
    var em = Emit{ .w = &t, .gpa = gpa };

    // Derived constant/index names are formatted from indices; allocated ones
    // are tracked here and freed at the end.
    var names: std.ArrayList([]u8) = .empty;
    defer {
        for (names.items) |s| gpa.free(s);
        names.deinit(gpa);
    }
    const Nm = struct {
        nl: *std.ArrayList([]u8),
        g: std.mem.Allocator,
        fn f(self: @This(), comptime fmt: []const u8, args: anytype) ![]const u8 {
            const s = try self.g.print(fmt, args);
            try self.nl.append(self.g, s);
            return s;
        }
    };
    const nm = Nm{ .nl = &names, .g = gpa };

    // --- header ---
    try em.line("OpCapability Shader", .{});
    try em.line("OpCapability Float16", .{});
    try em.line("OpCapability VulkanMemoryModel", .{});
    try em.line("OpCapability CooperativeMatrixKHR", .{});
    if (bf16) {
        try em.line("OpCapability BFloat16TypeKHR", .{});
        try em.line("OpCapability BFloat16CooperativeMatrixKHR", .{});
    }
    try em.line("OpExtension \"SPV_KHR_cooperative_matrix\"", .{});
    try em.line("OpExtension \"SPV_KHR_vulkan_memory_model\"", .{});
    try em.line("OpExtension \"SPV_KHR_16bit_storage\"", .{});
    if (bf16) try em.line("OpExtension \"SPV_KHR_bfloat16\"", .{});
    try em.line("OpMemoryModel Logical Vulkan", .{});
    try em.line("OpEntryPoint GLCompute %main \"main\" %gid %lid %vc %vb4 %va4 %vpush %vbsh{s}", .{if (conv != null) " %vbias %vbiassh" else ""});
    try em.line("OpExecutionMode %main LocalSize 32 {d} 1", .{NWARPS});

    // --- decorations ---
    try em.line("OpDecorate %gid BuiltIn WorkgroupId", .{});
    try em.line("OpDecorate %lid BuiltIn LocalInvocationId", .{});
    try em.line("OpDecorate %arr_c ArrayStride {d}", .{@as(u32, if (c_h16 or (conv != null and !cv_f32)) 2 else 4)});
    try em.line("OpDecorate %sc Block", .{});
    try em.line("OpMemberDecorate %sc 0 Offset 0", .{});
    try em.line("OpDecorate %push Block", .{});
    // A conv pushes `EltPush`'s nine words (`ConvGemm`), the rest a GEMM's four.
    const push_words: usize = if (conv != null) 9 else 4;
    for (0..push_words) |m| try em.line("OpMemberDecorate %push {d} Offset {d}", .{ m, m * 4 });
    if (conv != null) {
        try em.line("OpDecorate %vbias DescriptorSet 0", .{});
        try em.line("OpDecorate %vbias Binding 1", .{});
        try em.line("OpDecorate %sbias Block", .{});
        try em.line("OpMemberDecorate %sbias 0 Offset 0", .{});
        try em.line("OpDecorate %arr_bias ArrayStride 4", .{});
    }
    try em.line("OpDecorate %vc DescriptorSet 0", .{});
    try em.line("OpDecorate %vc Binding 2", .{});
    try em.line("OpDecorate %vb4 DescriptorSet 0", .{});
    try em.line("OpDecorate %vb4 Binding 3", .{});
    try em.line("OpDecorate %va4 DescriptorSet 0", .{});
    try em.line("OpDecorate %va4 Binding 0", .{});
    try em.line("OpDecorate %arr_v4 ArrayStride 16", .{});
    for ([_][]const u8{ "sb4", "sa4" }) |s| {
        try em.line("OpDecorate %{s} Block", .{s});
        try em.line("OpMemberDecorate %{s} 0 Offset 0", .{s});
    }

    // --- types ---
    const c_elem = if (conv != null) (if (cv_f32) "f32" else E) else if (c_h16) "f16" else "f32";
    try em.line("%void = OpTypeVoid", .{});
    try em.line("%fnvoid = OpTypeFunction %void", .{});
    try em.line("%u32 = OpTypeInt 32 0", .{});
    try em.line("%f16 = OpTypeFloat 16", .{});
    try em.line("%f32 = OpTypeFloat 32", .{});
    // A conv's output array may be bf16, which must exist first.
    if (bf16 and conv != null) try em.line("%bf16 = OpTypeFloat 16 BFloat16KHR", .{});
    try em.line("%bool = OpTypeBool", .{});
    try em.line("%v3u = OpTypeVector %u32 3", .{});
    try em.line("%ptr_in_v3 = OpTypePointer Input %v3u", .{});
    try em.line("%gid = OpVariable %ptr_in_v3 Input", .{});
    try em.line("%lid = OpVariable %ptr_in_v3 Input", .{});
    try em.line("%arr_c = OpTypeRuntimeArray %{s}", .{c_elem});
    try em.line("%v4u32 = OpTypeVector %u32 4", .{});
    try em.line("%arr_v4 = OpTypeRuntimeArray %v4u32", .{});
    try em.line("%sb4 = OpTypeStruct %arr_v4", .{});
    try em.line("%ptr_sb4 = OpTypePointer StorageBuffer %sb4", .{});
    try em.line("%vb4 = OpVariable %ptr_sb4 StorageBuffer", .{});
    try em.line("%ptr_sb4_v4 = OpTypePointer StorageBuffer %v4u32", .{});
    if (is_quant) {
        try em.line("%ptr_sb_u32 = OpTypePointer StorageBuffer %u32", .{});
        try em.line("%u16 = OpTypeInt 16 0", .{});
    }
    try em.line("%sa4 = OpTypeStruct %arr_v4", .{});
    try em.line("%ptr_sa4 = OpTypePointer StorageBuffer %sa4", .{});
    try em.line("%va4 = OpVariable %ptr_sa4 StorageBuffer", .{});
    try em.line("%sc = OpTypeStruct %arr_c", .{});
    try em.line("%ptr_sc = OpTypePointer StorageBuffer %sc", .{});
    try em.line("%vc = OpVariable %ptr_sc StorageBuffer", .{});
    try em.line("%push = OpTypeStruct %u32 %u32 %u32 %u32{s}", .{if (conv != null) " %u32 %u32 %u32 %u32 %u32" else ""});
    try em.line("%ptr_push = OpTypePointer PushConstant %push", .{});
    try em.line("%vpush = OpVariable %ptr_push PushConstant", .{});
    try em.line("%ptr_pc_u32 = OpTypePointer PushConstant %u32", .{});
    try em.line("%ptr_sc_f32 = OpTypePointer StorageBuffer %{s}", .{c_elem});
    if (conv != null) {
        try em.line("%arr_bias = OpTypeRuntimeArray %f32", .{});
        try em.line("%sbias = OpTypeStruct %arr_bias", .{});
        try em.line("%ptr_sbias = OpTypePointer StorageBuffer %sbias", .{});
        try em.line("%vbias = OpVariable %ptr_sbias StorageBuffer", .{});
        // A pointer type is unique: an f32 output array already made this one.
        if (!cv_f32) try em.line("%ptr_bias_f32 = OpTypePointer StorageBuffer %f32", .{});
        try em.line("%ptr_wg_f32 = OpTypePointer Workgroup %f32", .{});
        try em.line("%ptr_fn_f32 = OpTypePointer Function %f32", .{});
    }

    // Workgroup slab (no layout decorations), in 16-bit elements: B 2 x [32][B_STRIDE]
    // at 0, A 2 x [A_ROWS][A_STRIDE] at A_BASE.
    if (bf16 and conv == null) try em.line("%bf16 = OpTypeFloat 16 BFloat16KHR", .{});
    // Held as 16-byte quads so a staging store is one 128-bit write; the fragment loads
    // read through the same quad pointer, offsets and strides in quads.
    try em.line("%c_bsh_len = OpConstant %u32 {d}", .{(A_BASE + 2 * A_SLAB) / 8});
    try em.line("%t_bsh = OpTypeArray %v4u32 %c_bsh_len", .{});
    try em.line("%ptr_wg_bsh = OpTypePointer Workgroup %t_bsh", .{});
    try em.line("%vbsh = OpVariable %ptr_wg_bsh Workgroup", .{});
    try em.line("%ptr_wg_q = OpTypePointer Workgroup %v4u32", .{});

    // Named u32 constant block (mirrors the original, note duplicate values
    // like c_u3 vs c_scope_sub are intentional and must be preserved).
    for ([_]struct { []const u8, u32 }{
        .{ "c_u0", 0 },   .{ "c_u1", 1 },   .{ "c_u2", 2 },     .{ "c_u3", 3 },
        .{ "c_u4", 4 },   .{ "c_u5", 5 },   .{ "c_u6", 6 },     .{ "c_u7", 7 },
        .{ "c_u8", 8 },   .{ "c_u12", 12 }, .{ "c_u31", 31 },   .{ "c_u16", 16 },
        .{ "c_u32c", 32 }, .{ "c_u64", 64 }, .{ "c_u128", 128 }, .{ "c_u4096", 4096 },
        .{ "c_mag_mask", 0x007F007F }, .{ "c_sgn_mask", 0x00800080 }, .{ "c_u264", 0x108 },
        .{ "c_scope_sub", 3 }, .{ "c_scope_wg", 2 },
    }) |cv| try em.line("%{s} = OpConstant %u32 {d}", .{ cv[0], cv[1] });

    // Every u32 constant below is requested by VALUE: the pool hands back the name
    // of an already-emitted constant with that value, or emits a new one. Two names
    // for one value are two distinct OpConstants with distinct ids, so the seeds are
    // the names the block above emitted first, and a value present there must reuse
    // that name rather than emit a second copy. This is also what keeps the emission
    // for 16x16 identical to the hand-written aliasing chain it replaces.
    var cpool: std.AutoHashMapUnmanaged(u32, []const u8) = .empty;
    defer cpool.deinit(gpa);
    for ([_]struct { u32, []const u8 }{
        .{ 0, "c_u0" },   .{ 1, "c_u1" },     .{ 2, "c_u2" },       .{ 3, "c_u3" },
        .{ 4, "c_u4" },   .{ 5, "c_u5" },     .{ 6, "c_u6" },       .{ 7, "c_u7" },
        .{ 8, "c_u8" },   .{ 12, "c_u12" },   .{ 31, "c_u31" },     .{ 16, "c_u16" },
        .{ 32, "c_u32c" }, .{ 64, "c_u64" }, .{ 128, "c_u128" }, .{ 4096, "c_u4096" },
        .{ 0x108, "c_u264" },
    }) |s| try cpool.put(gpa, s[0], s[1]);
    // Set once the function body begins, where a new OpConstant would be invalid.
    var in_body = false;
    const Kp = struct {
        m: *std.AutoHashMapUnmanaged(u32, []const u8),
        e: *Emit,
        g: std.mem.Allocator,
        nl: *std.ArrayList([]u8),
        frozen: *const bool,
        fn get(self: @This(), v: u32) ![]const u8 {
            if (self.m.get(v)) |n| return n;
            if (self.frozen.*) return error.InvalidSpirv;
            const name = try self.g.print("c_k{d}", .{v});
            try self.nl.append(self.g, name);
            try self.e.line("%{s} = OpConstant %u32 {d}", .{ name, v });
            try self.m.put(self.g, v, name);
            return name;
        }
    };
    const kp = Kp{ .m = &cpool, .e = &em, .g = gpa, .nl = &names, .frozen = &in_body };

    const c_fm = try kp.get(frag_m);
    const c_fn = try kp.get(frag_n);
    const c_fk = try kp.get(frag_k);
    const c_acc_elem = if (acc_h16) "f16" else "f32";
    try em.line("%mat_a = OpTypeCooperativeMatrixKHR %{s} %c_scope_sub %{s} %{s} %c_u0", .{ E, c_fm, c_fk });
    try em.line("%mat_b = OpTypeCooperativeMatrixKHR %{s} %c_scope_sub %{s} %{s} %c_u1", .{ E, c_fk, c_fn });
    try em.line("%mat_c = OpTypeCooperativeMatrixKHR %{s} %c_scope_sub %{s} %{s} %c_u2", .{ c_acc_elem, c_fm, c_fn });
    if (acc_h16 and !c_h16) try em.line("%mat_c32 = OpTypeCooperativeMatrixKHR %f32 %c_scope_sub %{s} %{s} %c_u2", .{ c_fm, c_fn });
    if (conv != null) {
        if (!cv_f32) try em.line("%mat_o = OpTypeCooperativeMatrixKHR %{s} %c_scope_sub %{s} %{s} %c_u2", .{ E, c_fm, c_fn });
        try em.line("%ptr_fn_matc = OpTypePointer Function %mat_c", .{});
        // The bias, one fragment's rows of the wg tile's columns.
        try em.line("%t_biassh = OpTypeArray %f32 %{s}", .{try kp.get(frag_m * WGN)});
        try em.line("%ptr_wg_biassh = OpTypePointer Workgroup %t_biassh", .{});
        try em.line("%vbiassh = OpVariable %ptr_wg_biassh Workgroup", .{});
        try em.line("%c_f32_ninf = OpConstant %f32 {d}", .{@as(u32, 0xff800000)});
        try em.line("%c_v4u_0 = OpConstantNull %v4u32", .{});
        if (cv_src32) {
            try em.line("%v4f32 = OpTypeVector %f32 4", .{});
            try em.line("%v4f16 = OpTypeVector %f16 4", .{});
            try em.line("%v2u32 = OpTypeVector %u32 2", .{});
            try em.line("%c_f32_1 = OpConstant %f32 {d}", .{@as(u32, 0x3f800000)});
        }
        // `Emit.openLoop`'s counter constants.
        try em.line("%cu_0 = OpConstant %u32 0", .{});
        try em.line("%cu_1 = OpConstant %u32 1", .{});
        // Every constant the body asks for, emitted here, ahead of the function.
        for ([_]u32{ 0xffff, 9, WGN - 1 }) |v| _ = try kp.get(v);
        for (0..frag_m * WGN / THREADS) |j| _ = try kp.get(@as(u32, @intCast(j)) * THREADS);
        if (cv_dense) try boundedStoreConsts(kp, frag_m, frag_n, MT, cv_f32);
    }
    try em.line("%v2f16 = OpTypeVector %f16 2", .{});
    if (bf16) try em.line("%v2bf16 = OpTypeVector %bf16 2", .{});
    try em.line("%c_f32_0 = OpConstant %f32 0", .{});
    if (acc_h16) try em.line("%c_f16_0 = OpConstant %f16 0", .{});
    try em.line("%c_h256 = OpConstant %f16 23552", .{}); // 0x5C00
    try em.line("%c_v2_256 = OpConstantComposite %v2f16 %c_h256 %c_h256", .{});
    try em.line("%c_acc0 = OpConstantComposite %mat_c %{s}", .{if (acc_h16) "c_f16_0" else "c_f32_0"});
    if (is_quant) {
        try em.line("%c_f32_32 = OpConstant %f32 1107296256", .{}); // 32.0f
        try em.line("%c_f32_256 = OpConstant %f32 1137704960", .{}); // 256.0f
        if (conv == null) try em.line("%c_v4u_0 = OpConstantNull %v4u32", .{});
        for ([_]u32{ 15, 24, 63, 144, 176, 192, 208, 210, 255, 0x0f0f0f0f, 0x01010101, 0x03030303 }) |v| _ = try kp.get(v);
    }

    // Body index constants, all requested by value through the pool. Requests stay
    // in the order the emitter needs them so the sequence of newly emitted constants
    // (and therefore the ids) is fixed by the geometry, not by hand-written aliases.
    const c_wgn = try kp.get(WGN);
    const c_bslab = try kp.get(B_SLAB);
    const c_bstride_q = try kp.get(B_STRIDE / 8);
    const c_bstride_e = if (is_quant) try kp.get(B_STRIDE) else "";
    // B staging split: each thread stages one `stage_chunk`-wide run (the `<< 4` at
    // the bcol16/sbase0 shifts below), so these divide the WGN-wide row into chunks
    // per THREAD. Staging geometry, not fragment geometry: it must NOT follow frag_n,
    // or B lands at the wrong shared-memory offsets. 16x16 cannot expose the
    // difference, since there WGN/frag_n and WGN/stage_chunk are the same number.
    const stage_chunk: u32 = 16;
    const c_bmask = try kp.get(WGN / stage_chunk - 1);
    const c_bshift = try kp.get(std.math.log2_int(u32, WGN / stage_chunk));
    var c_stage: [4][]const u8 = undefined; // t*THREADS
    for (0..4) |i| c_stage[i] = try kp.get(@as(u32, @intCast(i)) * THREADS);
    // Column offset of each N fragment inside the warp tile.
    var c_coln: [8][]const u8 = undefined;
    for (0..NT) |i| c_coln[i] = try kp.get(@as(u32, @intCast(i)) * frag_n);
    var c_bt: [2][2][8][]const u8 = undefined;
    for (0..2) |par| for (0..2) |ks| for (0..NT) |nt| {
        const off: u32 = if (is_quant)
            @intCast(par * B_SLAB + nt * frag_n * B_STRIDE + ks * frag_k)
        else
            @intCast(par * B_SLAB + ks * (frag_k * B_STRIDE) + nt * frag_n);
        c_bt[par][ks][nt] = try kp.get(off);
    };
    const c_astride = try kp.get(A_STRIDE);
    const c_astride_q = try kp.get(A_STRIDE / 8);
    const c_aslab = try kp.get(A_SLAB);
    const c_ash0 = try kp.get(A_BASE);
    var c_at: [2][2][8][]const u8 = undefined;
    for (0..2) |par| for (0..2) |ks| for (0..MT) |r| {
        c_at[par][ks][r] = try kp.get(@intCast(A_BASE + par * A_SLAB + r * frag_m * A_STRIDE + ks * frag_k));
    };

    // The warp tile and wg M height are used inside the body's address math; request
    // them by value here so non-power-of-two tiles (96-row wg) get constants too.
    _ = try kp.get(warp_tile_m);
    _ = try kp.get(warp_tile_n);
    _ = try kp.get(A_ROWS);

    // --- function ---
    in_body = true;
    try em.line("%main = OpFunction %void None %fnvoid", .{});
    try em.line("%entry = OpLabel", .{});
    if (conv != null) try em.line("%vtile = OpVariable %ptr_fn_matc Function", .{});

    const gidv = em.id();
    try em.line("%t{d} = OpLoad %v3u %gid", .{gidv});
    const tile_c = em.id();
    try em.line("%t{d} = OpCompositeExtract %u32 %t{d} 0", .{ tile_c, gidv });
    const tile_r = em.id();
    try em.line("%t{d} = OpCompositeExtract %u32 %t{d} 1", .{ tile_r, gidv });
    const col0 = em.id();
    try em.line("%t{d} = OpIMul %u32 %t{d} %{s}", .{ col0, tile_c, c_wgn });
    const row0 = em.id();
    try em.line("%t{d} = OpIMul %u32 %t{d} %{s}", .{ row0, tile_r, try kp.get(A_ROWS) });

    const lidv = em.id();
    try em.line("%t{d} = OpLoad %v3u %lid", .{lidv});
    const lx = em.id();
    try em.line("%t{d} = OpCompositeExtract %u32 %t{d} 0", .{ lx, lidv });
    const ly = em.id();
    try em.line("%t{d} = OpCompositeExtract %u32 %t{d} 1", .{ ly, lidv });
    const lymul = em.id();
    try em.line("%t{d} = OpIMul %u32 %t{d} %c_u32c", .{ lymul, ly });
    const flat = em.id();
    try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ flat, lymul, lx });

    // A conv's words (`ConvGemm`): `pn` and `pstride` share the first, and the tap
    // geometry the A gather needs follows.
    const pnames = if (conv != null)
        [_][]const u8{ "pw0", "pk", "pw2", "pw3", "poutw", "pfirst", "pw6", "pw7", "pflags" }
    else
        [_][]const u8{ "pm", "pn", "pk", "pstride", "", "", "", "", "" };
    for (0..push_words) |m| {
        const pptr = em.id();
        try em.line("%t{d} = OpAccessChain %ptr_pc_u32 %vpush %{s}", .{ pptr, try kp.get(@intCast(m)) });
        try em.line("%{s} = OpLoad %u32 %t{d}", .{ pnames[m], pptr });
    }
    if (conv != null) {
        const lo = try kp.get(0xffff);
        try em.line("%pn = OpBitwiseAnd %u32 %pw0 %{s}", .{lo});
        try em.line("%pstride = OpShiftRightLogical %u32 %pw0 %c_u16", .{});
        try em.line("%pci = OpBitwiseAnd %u32 %pw2 %{s}", .{lo});
        try em.line("%psrcw = OpShiftRightLogical %u32 %pw2 %c_u16", .{});
        try em.line("%pgh = OpBitwiseAnd %u32 %pw3 %{s}", .{lo});
        try em.line("%pgw = OpShiftRightLogical %u32 %pw3 %c_u16", .{});
        try em.line("%pup = OpBitwiseAnd %u32 %pflags %c_u1", .{});
        const st2 = em.id();
        try em.line("%t{d} = OpShiftRightLogical %u32 %pflags %c_u1", .{st2});
        const st2b = em.id();
        try em.line("%t{d} = OpBitwiseAnd %u32 %t{d} %c_u1", .{ st2b, st2 });
        try em.line("%pcstride = OpIAdd %u32 %t{d} %c_u1", .{st2b});
        const rl = em.id();
        try em.line("%t{d} = OpBitwiseAnd %u32 %pflags %c_u4", .{rl});
        const rlb = em.id();
        try em.line("%t{d} = OpINotEqual %bool %t{d} %c_u0", .{ rlb, rl });
        try em.line("%pfloor = OpSelect %f32 %t{d} %c_f32_0 %c_f32_ninf", .{rlb});
        try em.line("%pk9 = OpIMul %u32 %pci %{s}", .{try kp.get(9)});
        const dn = em.id();
        try em.line("%t{d} = OpBitwiseAnd %u32 %pflags %c_u8", .{dn});
        try em.line("%pdense = OpINotEqual %bool %t{d} %c_u0", .{dn});
        try em.line("%pkb = OpSelect %u32 %pdense %pci %pk9", .{});
        if (cv_src32 or cv_dense) try em.line("%pdiv = OpBitcast %f32 %pw6", .{});
        if (cv_dense) try em.line("%pmrows = OpCopyObject %u32 %pw3", .{});
        if (cv_src32) try em.line("%pinvdiv = OpFDiv %f32 %c_f32_1 %pdiv", .{});
    }

    const warp_m = em.id();
    try em.line("%t{d} = OpBitwiseAnd %u32 %t{d} %c_u1", .{ warp_m, ly });
    const warp_n = em.id();
    try em.line("%t{d} = OpShiftRightLogical %u32 %t{d} %c_u1", .{ warp_n, ly });
    const wm64 = em.id();
    try em.line("%t{d} = OpIMul %u32 %t{d} %{s}", .{ wm64, warp_m, try kp.get(warp_tile_m) });
    const row_s = em.id();
    try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ row_s, row0, wm64 });
    const wn64 = em.id();
    try em.line("%t{d} = OpIMul %u32 %t{d} %{s}", .{ wn64, warp_n, try kp.get(warp_tile_n) });
    const col_s = em.id();
    try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ col_s, col0, wn64 });
    const a_shbase = em.id();
    try em.line("%t{d} = OpIMul %u32 %t{d} %{s}", .{ a_shbase, wm64, c_astride });

    // B staging indices, constant across the loop.
    var brow_t: [4]u32 = undefined;
    var bco_t: [4]u32 = undefined;
    var sbase0_t: [4]u32 = undefined;
    var sbase1_t: [4]u32 = undefined;
    if (is_quant) {
        // Thread `flat` owns weight row `col0 + flat`; its sub-slab lands at
        // `flat * B_STRIDE` (column-major: one contiguous k run per row).
        sbase0_t[0] = em.id();
        try em.line("%t{d} = OpIMul %u32 %t{d} %{s}", .{ sbase0_t[0], flat, c_bstride_e });
        sbase1_t[0] = em.id();
        try em.line("%t{d} = OpIAdd %u32 %t{d} %{s}", .{ sbase1_t[0], sbase0_t[0], c_bslab });
    } else for (0..BQ) |i| {
        var v = flat;
        if (i > 0) {
            // Successive passes are one full workgroup of threads apart, which equals
            // WGN only while THREADS == WGN; that stops holding once the warp tile is
            // narrower than the wg N width.
            const vn = em.id();
            try em.line("%t{d} = OpIAdd %u32 %t{d} %{s}", .{ vn, flat, c_stage[i] });
            v = vn;
        }
        brow_t[i] = em.id();
        try em.line("%t{d} = OpShiftRightLogical %u32 %t{d} %{s}", .{ brow_t[i], v, c_bshift });
        const vmod = em.id();
        try em.line("%t{d} = OpBitwiseAnd %u32 %t{d} %{s}", .{ vmod, v, c_bmask });
        const bcol16 = em.id();
        try em.line("%t{d} = OpShiftLeftLogical %u32 %t{d} %c_u4", .{ bcol16, vmod });
        bco_t[i] = em.id();
        try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ bco_t[i], col0, bcol16 });
        // row * B_STRIDE + chunk * 16 = v * 16 + row * pad.
        sbase0_t[i] = em.id();
        try em.line("%t{d} = OpShiftLeftLogical %u32 %t{d} %c_u4", .{ sbase0_t[i], v });
        if (pad != 0) {
            const vs = sbase0_t[i];
            const rpad = em.id();
            try em.line("%t{d} = OpShiftLeftLogical %u32 %t{d} %c_u3", .{ rpad, brow_t[i] });
            sbase0_t[i] = em.id();
            try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ sbase0_t[i], vs, rpad });
        }
        sbase1_t[i] = em.id();
        try em.line("%t{d} = OpIAdd %u32 %t{d} %{s}", .{ sbase1_t[i], sbase0_t[i], c_bslab });
    }

    // A staging indices, constant across the loop. A conv's are each row's tap
    // origin (`oy * stride - 1`, `ox * stride - 1`, valid below the grid, unsigned)
    // and the quad's first channel, `im2col_sd`'s tap math.
    var a_inv_t: [4]u32 = undefined;
    var apos_t: [4]u32 = undefined;
    var ay1_t: [4]u32 = undefined;
    var ax1_t: [4]u32 = undefined;
    var asb0_t: [4]u32 = undefined;
    var asb1_t: [4]u32 = undefined;
    for (0..AQ) |i| {
        var q = flat;
        if (i > 0) {
            const qn = em.id();
            try em.line("%t{d} = OpIAdd %u32 %t{d} %{s}", .{ qn, flat, c_stage[i] });
            q = qn;
        }
        const arow = em.id();
        try em.line("%t{d} = OpShiftRightLogical %u32 %t{d} %c_u2", .{ arow, q });
        const aqc = em.id();
        try em.line("%t{d} = OpBitwiseAnd %u32 %t{d} %c_u3", .{ aqc, q });
        const grow = em.id();
        try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ grow, row0, arow });
        if (cv_dense) {
            const pos = em.id();
            try em.line("%t{d} = OpIAdd %u32 %t{d} %pfirst", .{ pos, grow });
            const gmul = em.id();
            try em.line("%t{d} = OpIMul %u32 %t{d} %pk", .{ gmul, pos });
            const gq = em.id();
            try em.line("%t{d} = OpShiftRightLogical %u32 %t{d} %c_u3", .{ gq, gmul });
            a_inv_t[i] = em.id();
            try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ a_inv_t[i], gq, aqc });
        } else if (conv != null) {
            const pos = em.id();
            try em.line("%t{d} = OpIAdd %u32 %t{d} %pfirst", .{ pos, grow });
            apos_t[i] = pos;
            const oy = em.id();
            try em.line("%t{d} = OpUDiv %u32 %t{d} %poutw", .{ oy, pos });
            const oyw = em.id();
            try em.line("%t{d} = OpIMul %u32 %t{d} %poutw", .{ oyw, oy });
            const ox = em.id();
            try em.line("%t{d} = OpISub %u32 %t{d} %t{d}", .{ ox, pos, oyw });
            const oys = em.id();
            try em.line("%t{d} = OpIMul %u32 %t{d} %pcstride", .{ oys, oy });
            ay1_t[i] = em.id();
            try em.line("%t{d} = OpISub %u32 %t{d} %c_u1", .{ ay1_t[i], oys });
            const oxs = em.id();
            try em.line("%t{d} = OpIMul %u32 %t{d} %pcstride", .{ oxs, ox });
            ax1_t[i] = em.id();
            try em.line("%t{d} = OpISub %u32 %t{d} %c_u1", .{ ax1_t[i], oxs });
            a_inv_t[i] = em.id();
            try em.line("%t{d} = OpShiftLeftLogical %u32 %t{d} %c_u3", .{ a_inv_t[i], aqc });
        } else {
            const gmul = em.id();
            try em.line("%t{d} = OpIMul %u32 %t{d} %pk", .{ gmul, grow });
            const gq = em.id();
            try em.line("%t{d} = OpShiftRightLogical %u32 %t{d} %c_u3", .{ gq, gmul });
            a_inv_t[i] = em.id();
            try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ a_inv_t[i], gq, aqc });
        }
        const srow = em.id();
        try em.line("%t{d} = OpIMul %u32 %t{d} %{s}", .{ srow, arow, c_astride });
        const scol = em.id();
        try em.line("%t{d} = OpShiftLeftLogical %u32 %t{d} %c_u3", .{ scol, aqc });
        const s0 = em.id();
        try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ s0, srow, scol });
        asb0_t[i] = em.id();
        try em.line("%t{d} = OpIAdd %u32 %t{d} %{s}", .{ asb0_t[i], s0, c_ash0 });
        asb1_t[i] = em.id();
        try em.line("%t{d} = OpIAdd %u32 %t{d} %{s}", .{ asb1_t[i], asb0_t[i], c_aslab });
    }

    // Staging emitters (loads separated from decode+store).
    const Stage = struct {
        em: *Emit,
        b_f16: bool,
        c_v2_256: []const u8,
        c_j: [4][]const u8,
        brow: [4]u32,
        bco: [4]u32,
        bq: usize,

        fn loads(st: @This(), kb: []const u8) ![4]u32 {
            const e = st.em;
            var quads: [4]u32 = undefined;
            for (0..st.bq) |i| {
                const bk = e.id();
                try e.line("%t{d} = OpIAdd %u32 %{s} %t{d}", .{ bk, kb, st.brow[i] });
                const bmul = e.id();
                try e.line("%t{d} = OpIMul %u32 %t{d} %pstride", .{ bmul, bk });
                const boff = e.id();
                try e.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ boff, bmul, st.bco[i] });
                if (st.b_f16) {
                    const qidx0 = e.id();
                    try e.line("%t{d} = OpShiftRightLogical %u32 %t{d} %{s}", .{ qidx0, boff, st.c_j[3] }); // /8
                    for (0..2) |qi| {
                        var qidx = qidx0;
                        if (qi > 0) {
                            const qn = e.id();
                            try e.line("%t{d} = OpIAdd %u32 %t{d} %{s}", .{ qn, qidx0, st.c_j[1] });
                            qidx = qn;
                        }
                        const qptr = e.id();
                        try e.line("%t{d} = OpAccessChain %ptr_sb4_v4 %vb4 %c_u0 %t{d}", .{ qptr, qidx });
                        quads[2 * i + qi] = e.id();
                        try e.line("%t{d} = OpLoad %v4u32 %t{d}", .{ quads[2 * i + qi], qptr });
                    }
                } else {
                    const qidx = e.id();
                    try e.line("%t{d} = OpShiftRightLogical %u32 %t{d} %c_u4", .{ qidx, boff }); // /16
                    const qptr = e.id();
                    try e.line("%t{d} = OpAccessChain %ptr_sb4_v4 %vb4 %c_u0 %t{d}", .{ qptr, qidx });
                    quads[i] = e.id();
                    try e.line("%t{d} = OpLoad %v4u32 %t{d}", .{ quads[i], qptr });
                }
            }
            return quads;
        }

        fn stores(st: @This(), quads: [4]u32, sbase: [4]u32) !void {
            const e = st.em;
            if (st.b_f16) {
                for (0..st.bq) |i| for (0..2) |qi| {
                    try storeQuad(e, sbase[i], qi, quads[2 * i + qi]);
                };
                return;
            }
            for (0..2) |tq| {
                var words: [8]u32 = undefined;
                for (0..4) |wi| {
                    const wv = e.id();
                    try e.line("%t{d} = OpCompositeExtract %u32 %t{d} {d}", .{ wv, quads[tq], wi });
                    var pair_vals: [2]u32 = undefined;
                    for (0..2) |half| {
                        var src = wv;
                        if (half == 1) {
                            const shd = e.id();
                            try e.line("%t{d} = OpShiftRightLogical %u32 %t{d} %c_u8", .{ shd, wv });
                            src = shd;
                        }
                        const magp = e.id();
                        try e.line("%t{d} = OpBitwiseAnd %u32 %t{d} %c_mag_mask", .{ magp, src });
                        const sgnp = e.id();
                        try e.line("%t{d} = OpBitwiseAnd %u32 %t{d} %c_sgn_mask", .{ sgnp, src });
                        const mag_sh = e.id();
                        try e.line("%t{d} = OpShiftLeftLogical %u32 %t{d} %c_u7", .{ mag_sh, magp });
                        const sgn_sh = e.id();
                        try e.line("%t{d} = OpShiftLeftLogical %u32 %t{d} %c_u8", .{ sgn_sh, sgnp });
                        const hbits = e.id();
                        try e.line("%t{d} = OpBitwiseOr %u32 %t{d} %t{d}", .{ hbits, mag_sh, sgn_sh });
                        const hv2 = e.id();
                        try e.line("%t{d} = OpBitcast %v2f16 %t{d}", .{ hv2, hbits });
                        pair_vals[half] = e.id();
                        try e.line("%t{d} = OpFMul %v2f16 %t{d} %{s}", .{ pair_vals[half], hv2, st.c_v2_256 });
                    }
                    // Byte j of the word went to pair j & 1, lane j >> 1.
                    for (0..2) |lo| {
                        const sh = e.id();
                        try e.line("%t{d} = OpVectorShuffle %v2f16 %t{d} %t{d} {d} {d}", .{ sh, pair_vals[0], pair_vals[1], lo, lo + 2 });
                        words[wi * 2 + lo] = e.id();
                        try e.line("%t{d} = OpBitcast %u32 %t{d}", .{ words[wi * 2 + lo], sh });
                    }
                }
                for (0..2) |qi| {
                    const q = e.id();
                    try e.line("%t{d} = OpCompositeConstruct %v4u32 %t{d} %t{d} %t{d} %t{d}", .{ q, words[4 * qi], words[4 * qi + 1], words[4 * qi + 2], words[4 * qi + 3] });
                    try storeQuad(e, sbase[tq], qi, q);
                }
            }
        }
    };
    const stage: Stage = .{
        .em = &em,
        .b_f16 = b_f16,
        .c_v2_256 = "c_v2_256",
        .c_j = .{ "c_u0", "c_u1", "c_u2", "c_u3" },
        .brow = brow_t,
        .bco = bco_t,
        .bq = BQ,
    };

    // A staging: a plain 16-bit copy into the shared A region.
    const AStage = struct {
        em: *Emit,
        aq: usize,
        a_inv: [4]u32,
        conv: bool,
        src_f32: bool,
        pos: [4]u32,
        y1: [4]u32,
        x1: [4]u32,

        fn loads(st: @This(), kb: []const u8) ![4]u32 {
            const e = st.em;
            if (st.conv) return st.gather(kb);
            const kbq = e.id();
            try e.line("%t{d} = OpShiftRightLogical %u32 %{s} %c_u3", .{ kbq, kb }); // kb/8
            var quads: [4]u32 = undefined;
            for (0..st.aq) |i| {
                const qidx = e.id();
                try e.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ qidx, st.a_inv[i], kbq });
                const qptr = e.id();
                try e.line("%t{d} = OpAccessChain %ptr_sb4_v4 %va4 %c_u0 %t{d}", .{ qptr, qidx });
                quads[i] = e.id();
                try e.line("%t{d} = OpLoad %v4u32 %t{d}", .{ quads[i], qptr });
            }
            return quads;
        }

        /// The conv's A sub-slab at k offset `kb`: 32 channels of the one tap they lie
        /// in, each row's from its source pixel, zero where the tap is in the padding
        /// or past the patch. The load index of a zero is 0, so it stays in bounds.
        fn gather(st: @This(), kb: []const u8) ![4]u32 {
            const e = st.em;
            var quads: [4]u32 = undefined;
            for (0..st.aq) |i| {
                // The quad's own tap: with ci a multiple of 8 a quad never straddles
                // one, where a whole 32-deep slab may.
                const kq = e.id();
                try e.line("%t{d} = OpIAdd %u32 %{s} %t{d}", .{ kq, kb, st.a_inv[i] });
                const tap = e.id();
                try e.line("%t{d} = OpUDiv %u32 %t{d} %pci", .{ tap, kq });
                const tci = e.id();
                try e.line("%t{d} = OpIMul %u32 %t{d} %pci", .{ tci, tap });
                const cq = e.id();
                try e.line("%t{d} = OpISub %u32 %t{d} %t{d}", .{ cq, kq, tci });
                const dy = e.id();
                try e.line("%t{d} = OpUDiv %u32 %t{d} %c_u3", .{ dy, tap });
                const dy3 = e.id();
                try e.line("%t{d} = OpIMul %u32 %t{d} %c_u3", .{ dy3, dy });
                const dx = e.id();
                try e.line("%t{d} = OpISub %u32 %t{d} %t{d}", .{ dx, tap, dy3 });
                const kin = e.id();
                try e.line("%t{d} = OpULessThan %bool %t{d} %pkb", .{ kin, kq });
                const ty = e.id();
                try e.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ ty, st.y1[i], dy });
                const tx = e.id();
                try e.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ tx, st.x1[i], dx });
                const vy = e.id();
                try e.line("%t{d} = OpULessThan %bool %t{d} %pgh", .{ vy, ty });
                const vx = e.id();
                try e.line("%t{d} = OpULessThan %bool %t{d} %pgw", .{ vx, tx });
                const vyx = e.id();
                try e.line("%t{d} = OpLogicalAnd %bool %t{d} %t{d}", .{ vyx, vy, vx });
                const ok_tap = e.id();
                try e.line("%t{d} = OpLogicalAnd %bool %t{d} %t{d}", .{ ok_tap, vyx, kin });
                const ok = e.id();
                try e.line("%t{d} = OpSelect %bool %pdense %t{d} %t{d}", .{ ok, kin, ok_tap });
                const sy = e.id();
                try e.line("%t{d} = OpShiftRightLogical %u32 %t{d} %pup", .{ sy, ty });
                const sx = e.id();
                try e.line("%t{d} = OpShiftRightLogical %u32 %t{d} %pup", .{ sx, tx });
                const row = e.id();
                try e.line("%t{d} = OpIMul %u32 %t{d} %psrcw", .{ row, sy });
                const pix_tap = e.id();
                try e.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ pix_tap, row, sx });
                const pix = e.id();
                try e.line("%t{d} = OpSelect %u32 %pdense %t{d} %t{d}", .{ pix, st.pos[i], pix_tap });
                const pc = e.id();
                try e.line("%t{d} = OpIMul %u32 %t{d} %pci", .{ pc, pix });
                const el = e.id();
                try e.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ el, pc, cq });
                if (st.src_f32) {
                    // Eight f32 in two loads, scaled and cast to the eight f16 a quad holds.
                    const q = e.id();
                    try e.line("%t{d} = OpShiftRightLogical %u32 %t{d} %c_u2", .{ q, el });
                    const qs = e.id();
                    try e.line("%t{d} = OpSelect %u32 %t{d} %t{d} %c_u0", .{ qs, ok, q });
                    var words: [4]u32 = undefined;
                    for (0..2) |half| {
                        var qi = qs;
                        if (half == 1) {
                            qi = e.id();
                            try e.line("%t{d} = OpIAdd %u32 %t{d} %c_u1", .{ qi, qs });
                        }
                        const qptr = e.id();
                        try e.line("%t{d} = OpAccessChain %ptr_sb4_v4 %va4 %c_u0 %t{d}", .{ qptr, qi });
                        const ld = e.id();
                        try e.line("%t{d} = OpLoad %v4u32 %t{d}", .{ ld, qptr });
                        const f = e.id();
                        try e.line("%t{d} = OpBitcast %v4f32 %t{d}", .{ f, ld });
                        const sc = e.id();
                        try e.line("%t{d} = OpVectorTimesScalar %v4f32 %t{d} %pinvdiv", .{ sc, f });
                        const hv = e.id();
                        try e.line("%t{d} = OpFConvert %v4f16 %t{d}", .{ hv, sc });
                        const pw = e.id();
                        try e.line("%t{d} = OpBitcast %v2u32 %t{d}", .{ pw, hv });
                        for (0..2) |c| {
                            words[half * 2 + c] = e.id();
                            try e.line("%t{d} = OpCompositeExtract %u32 %t{d} {d}", .{ words[half * 2 + c], pw, c });
                        }
                    }
                    const packed_q = e.id();
                    try e.line("%t{d} = OpCompositeConstruct %v4u32 %t{d} %t{d} %t{d} %t{d}", .{ packed_q, words[0], words[1], words[2], words[3] });
                    quads[i] = e.id();
                    try e.line("%t{d} = OpSelect %v4u32 %t{d} %t{d} %c_v4u_0", .{ quads[i], ok, packed_q });
                    continue;
                }
                const q = e.id();
                try e.line("%t{d} = OpShiftRightLogical %u32 %t{d} %c_u3", .{ q, el });
                const qs = e.id();
                try e.line("%t{d} = OpSelect %u32 %t{d} %t{d} %c_u0", .{ qs, ok, q });
                const qptr = e.id();
                try e.line("%t{d} = OpAccessChain %ptr_sb4_v4 %va4 %c_u0 %t{d}", .{ qptr, qs });
                const ld = e.id();
                try e.line("%t{d} = OpLoad %v4u32 %t{d}", .{ ld, qptr });
                quads[i] = e.id();
                try e.line("%t{d} = OpSelect %v4u32 %t{d} %t{d} %c_v4u_0", .{ quads[i], ok, ld });
            }
            return quads;
        }

        fn stores(st: @This(), quads: [4]u32, sbase: [4]u32) !void {
            for (0..st.aq) |i| try storeQuad(st.em, sbase[i], 0, quads[i]);
        }
    };
    const astage: AStage = .{
        .em = &em,
        .aq = AQ,
        .a_inv = a_inv_t,
        .conv = conv != null and !cv_dense,
        .src_f32 = cv_src32,
        .pos = apos_t,
        .y1 = ay1_t,
        .x1 = ax1_t,
    };


    // Quantized-B staging: one `loadRow` dequantizes 32 consecutive k of this
    // thread's weight row into shared column-major B. Each `storeRow` writes the
    // 32 f16 as four quads into `sbase` (buffer offset for this thread's row).
    const QStage = struct {
        em: *Emit,
        gpa: std.mem.Allocator,
        names: *std.ArrayList([]u8),
        kp: Kp,
        kind: QuantKind,
        row_base: V,
        valid: V,

        fn o(st: *@This(), comptime fmt: []const u8, args: anytype) !V {
            return qop(st.em, st.gpa, st.names, fmt, args);
        }
        fn c(st: *@This(), v: u32) ![]const u8 {
            return st.kp.get(v);
        }
        fn loadQuad(st: *@This(), quad_idx: []const u8) ![4]V {
            const ptr = try st.o("OpAccessChain %ptr_sb4_v4 %vb4 %c_u0 %{s}", .{quad_idx});
            const ld = try st.o("OpLoad %v4u32 %{s}", .{ptr.name});
            var w: [4]V = undefined;
            for (0..4) |ci| w[ci] = try st.o("OpCompositeExtract %u32 %{s} {d}", .{ ld.name, ci });
            return w;
        }
        /// Aligned u32 word at floor(byteoff/4).
        fn wordAt(st: *@This(), byteoff: []const u8) !V {
            const wi = try st.o("OpShiftRightLogical %u32 %{s} %c_u2", .{byteoff});
            const q = try st.o("OpShiftRightLogical %u32 %{s} %c_u2", .{wi.name});
            const comp = try st.o("OpBitwiseAnd %u32 %{s} %c_u3", .{wi.name});
            const ptr = try st.o("OpAccessChain %ptr_sb_u32 %vb4 %c_u0 %{s} %{s}", .{ q.name, comp.name });
            return try st.o("OpLoad %u32 %{s}", .{ptr.name});
        }
        /// 32 bytes starting at an even byte address, as 8 little-endian u32 words.
        /// Loads 9 aligned words and selects/combines for the 2-byte alignment.
        fn load32(st: *@This(), addr: []const u8) ![8]V {
            const word0 = try st.o("OpShiftRightLogical %u32 %{s} %c_u2", .{addr});
            const m2 = try st.o("OpBitwiseAnd %u32 %{s} %c_u2", .{addr});
            const mode = try st.o("OpINotEqual %bool %{s} %c_u0", .{m2.name});
            var ws: [9]V = undefined;
            for (0..9) |i| {
                const wi = if (i == 0) word0 else try st.o("OpIAdd %u32 %{s} %{s}", .{ word0.name, try st.c(@intCast(i)) });
                const q = try st.o("OpShiftRightLogical %u32 %{s} %c_u2", .{wi.name});
                const comp = try st.o("OpBitwiseAnd %u32 %{s} %c_u3", .{wi.name});
                const ptr = try st.o("OpAccessChain %ptr_sb_u32 %vb4 %c_u0 %{s} %{s}", .{ q.name, comp.name });
                ws[i] = try st.o("OpLoad %u32 %{s}", .{ptr.name});
            }
            var out: [8]V = undefined;
            for (0..8) |i| {
                const lo = try st.o("OpShiftRightLogical %u32 %{s} %c_u16", .{ws[i].name});
                const hi = try st.o("OpShiftLeftLogical %u32 %{s} %c_u16", .{ws[i + 1].name});
                const comb = try st.o("OpBitwiseOr %u32 %{s} %{s}", .{ lo.name, hi.name });
                out[i] = try st.o("OpSelect %u32 %{s} %{s} %{s}", .{ mode.name, comb.name, ws[i].name });
            }
            return out;
        }
        fn byteOf(st: *@This(), word: V, j: usize) !V {
            const m255 = try st.c(255);
            if (j == 0) return try st.o("OpBitwiseAnd %u32 %{s} %{s}", .{ word.name, m255 });
            const sh = try st.c(@intCast(j * 8));
            const sr = try st.o("OpShiftRightLogical %u32 %{s} %{s}", .{ word.name, sh });
            return try st.o("OpBitwiseAnd %u32 %{s} %{s}", .{ sr.name, m255 });
        }
        /// Byte `idx` (0..11) of the twelve packed q4_K/q5_K scale bytes held in
        /// header words w1..w3.
        fn scaleByte(st: *@This(), w1: V, w2: V, w3: V, idx: []const u8) !V {
            const lt4 = try st.o("OpULessThan %bool %{s} %c_u4", .{idx});
            const lt8 = try st.o("OpULessThan %bool %{s} %c_u8", .{idx});
            const whi = try st.o("OpSelect %u32 %{s} %{s} %{s}", .{ lt8.name, w2.name, w3.name });
            const wsel = try st.o("OpSelect %u32 %{s} %{s} %{s}", .{ lt4.name, w1.name, whi.name });
            const m3 = try st.o("OpBitwiseAnd %u32 %{s} %c_u3", .{idx});
            const sh = try st.o("OpShiftLeftLogical %u32 %{s} %c_u3", .{m3.name});
            const sr = try st.o("OpShiftRightLogical %u32 %{s} %{s}", .{ wsel.name, sh.name });
            return try st.o("OpBitwiseAnd %u32 %{s} %{s}", .{ sr.name, try st.c(255) });
        }
        fn f16LoToF32(st: *@This(), bits: V) !V {
            const u16v = try st.o("OpUConvert %u16 %{s}", .{bits.name});
            const f16v = try st.o("OpBitcast %f16 %{s}", .{u16v.name});
            return try st.o("OpFConvert %f32 %{s}", .{f16v.name});
        }
        fn scToF32(st: *@This(), sc: V) !V {
            const ge = try st.o("OpUGreaterThanEqual %bool %{s} %c_u128", .{sc.name});
            const f = try st.o("OpConvertUToF %f32 %{s}", .{sc.name});
            const fm = try st.o("OpFSub %f32 %{s} %c_f32_256", .{f.name});
            return try st.o("OpSelect %f32 %{s} %{s} %{s}", .{ ge.name, fm.name, f.name });
        }
        fn packPair(st: *@This(), lo: V, hi: V) !V {
            const fl = try st.o("OpFConvert %f16 %{s}", .{lo.name});
            const fh = try st.o("OpFConvert %f16 %{s}", .{hi.name});
            const v2 = try st.o("OpCompositeConstruct %v2f16 %{s} %{s}", .{ fl.name, fh.name });
            return try st.o("OpBitcast %u32 %{s}", .{v2.name});
        }
        fn valQ45(st: *@This(), qb: V, d: V, m: V) !V {
            const qf = try st.o("OpConvertUToF %f32 %{s}", .{qb.name});
            const qd = try st.o("OpFMul %f32 %{s} %{s}", .{ qf.name, d.name });
            return try st.o("OpFSub %f32 %{s} %{s}", .{ qd.name, m.name });
        }
        fn valQ6(st: *@This(), qb: V, d: V) !V {
            const qf = try st.o("OpConvertUToF %f32 %{s}", .{qb.name});
            const qv = try st.o("OpFSub %f32 %{s} %c_f32_32", .{qf.name});
            return try st.o("OpFMul %f32 %{s} %{s}", .{ qv.name, d.name });
        }
        fn fourQuads(st: *@This(), outw: [16]V) ![4]V {
            var quads: [4]V = undefined;
            for (0..4) |qi| {
                const qv = try st.o("OpCompositeConstruct %v4u32 %{s} %{s} %{s} %{s}", .{
                    outw[4 * qi].name, outw[4 * qi + 1].name, outw[4 * qi + 2].name, outw[4 * qi + 3].name,
                });
                quads[qi] = try st.o("OpSelect %v4u32 %{s} %{s} %c_v4u_0", .{ st.valid.name, qv.name });
            }
            return quads;
        }

        fn loadRow(st: *@This(), kb: []const u8) ![4]V {
            switch (st.kind) {
                .q4_k, .q5_k => {
                    const bb: u32 = if (st.kind == .q4_k) 144 else 176;
                    const kb8 = try st.o("OpShiftRightLogical %u32 %{s} %c_u8", .{kb});
                    const blkb = try st.o("OpIMul %u32 %{s} %{s}", .{ kb8.name, try st.c(bb) });
                    const blk = try st.o("OpIAdd %u32 %{s} %{s}", .{ st.row_base.name, blkb.name });
                    const qidx = try st.o("OpShiftRightLogical %u32 %{s} %c_u4", .{blk.name});
                    const h = try st.loadQuad(qidx.name);
                    // Header: f16 d, f16 dmin; scales bytes 4..15.
                    const dbase = try st.f16LoToF32(h[0]);
                    const dm_sh = try st.o("OpShiftRightLogical %u32 %{s} %c_u16", .{h[0].name});
                    const dmbase = try st.f16LoToF32(dm_sh);
                    const kb5 = try st.o("OpShiftRightLogical %u32 %{s} %c_u5", .{kb});
                    const is = try st.o("OpBitwiseAnd %u32 %{s} %c_u7", .{kb5.name});
                    const is_lt4 = try st.o("OpULessThan %bool %{s} %c_u4", .{is.name});
                    const is4 = try st.o("OpIAdd %u32 %{s} %c_u4", .{is.name});
                    const ism4r = try st.o("OpISub %u32 %{s} %c_u4", .{is.name});
                    const ism4 = try st.o("OpSelect %u32 %{s} %c_u0 %{s}", .{ is_lt4.name, ism4r.name });
                    const b_is = try st.scaleByte(h[1], h[2], h[3], is.name);
                    const b_is4 = try st.scaleByte(h[1], h[2], h[3], is4.name);
                    const b_ism4 = try st.scaleByte(h[1], h[2], h[3], ism4.name);
                    const c63 = try st.c(63);
                    const c15 = try st.c(15);
                    const sc_lo = try st.o("OpBitwiseAnd %u32 %{s} %{s}", .{ b_is.name, c63 });
                    const sm_hi = try st.o("OpShiftRightLogical %u32 %{s} %c_u6", .{b_ism4.name});
                    const sm_sh = try st.o("OpShiftLeftLogical %u32 %{s} %c_u4", .{sm_hi.name});
                    const sc_hi_m = try st.o("OpBitwiseAnd %u32 %{s} %{s}", .{ b_is4.name, c15 });
                    const sc_hi = try st.o("OpBitwiseOr %u32 %{s} %{s}", .{ sc_hi_m.name, sm_sh.name });
                    const sc_u = try st.o("OpSelect %u32 %{s} %{s} %{s}", .{ is_lt4.name, sc_lo.name, sc_hi.name });
                    const mn_lo = try st.o("OpBitwiseAnd %u32 %{s} %{s}", .{ b_is4.name, c63 });
                    const mn_hi_a = try st.o("OpShiftRightLogical %u32 %{s} %c_u4", .{b_is4.name});
                    const mn_hi_b = try st.o("OpShiftRightLogical %u32 %{s} %c_u6", .{b_is.name});
                    const mn_hi_c = try st.o("OpShiftLeftLogical %u32 %{s} %c_u4", .{mn_hi_b.name});
                    const mn_hi = try st.o("OpBitwiseOr %u32 %{s} %{s}", .{ mn_hi_a.name, mn_hi_c.name });
                    const mn_u = try st.o("OpSelect %u32 %{s} %{s} %{s}", .{ is_lt4.name, mn_lo.name, mn_hi.name });
                    const scf = try st.o("OpConvertUToF %f32 %{s}", .{sc_u.name});
                    const d = try st.o("OpFMul %f32 %{s} %{s}", .{ dbase.name, scf.name });
                    const mnf = try st.o("OpConvertUToF %f32 %{s}", .{mn_u.name});
                    const mnv = try st.o("OpFMul %f32 %{s} %{s}", .{ dmbase.name, mnf.name });

                    const is_sh1 = try st.o("OpShiftRightLogical %u32 %{s} %c_u1", .{is.name});
                    const is_x2 = try st.o("OpShiftLeftLogical %u32 %{s} %c_u1", .{is_sh1.name});
                    const qs_off: u32 = if (st.kind == .q4_k) 1 else 3;
                    const qs_b0 = try st.o("OpIAdd %u32 %{s} %{s}", .{ qidx.name, try st.c(qs_off) });
                    const qs_q0 = try st.o("OpIAdd %u32 %{s} %{s}", .{ qs_b0.name, is_x2.name });
                    const qs_q1 = try st.o("OpIAdd %u32 %{s} %c_u1", .{qs_q0.name});
                    const qs0 = try st.loadQuad(qs_q0.name);
                    const qs1 = try st.loadQuad(qs_q1.name);
                    var qs_w: [8]V = undefined;
                    for (0..4) |i| {
                        qs_w[i] = qs0[i];
                        qs_w[4 + i] = qs1[i];
                    }
                    var qh_w: [8]V = undefined;
                    if (st.kind == .q5_k) {
                        const qh_q0 = try st.o("OpIAdd %u32 %{s} %c_u1", .{qidx.name});
                        const qh_q1 = try st.o("OpIAdd %u32 %{s} %c_u1", .{qh_q0.name});
                        const qh0 = try st.loadQuad(qh_q0.name);
                        const qh1 = try st.loadQuad(qh_q1.name);
                        for (0..4) |i| {
                            qh_w[i] = qh0[i];
                            qh_w[4 + i] = qh1[i];
                        }
                    }
                    const mask4 = try st.c(0x0f0f0f0f);
                    const mask1 = try st.c(0x01010101);
                    const nib_m1 = try st.o("OpBitwiseAnd %u32 %{s} %c_u1", .{is.name});
                    const sh_nib = try st.o("OpShiftLeftLogical %u32 %{s} %c_u2", .{nib_m1.name});
                    var outw: [16]V = undefined;
                    for (0..8) |wi| {
                        const nib = try st.o("OpShiftRightLogical %u32 %{s} %{s}", .{ qs_w[wi].name, sh_nib.name });
                        const nibm = try st.o("OpBitwiseAnd %u32 %{s} %{s}", .{ nib.name, mask4 });
                        var qw = nibm;
                        if (st.kind == .q5_k) {
                            const hb = try st.o("OpShiftRightLogical %u32 %{s} %{s}", .{ qh_w[wi].name, is.name });
                            const hbm = try st.o("OpBitwiseAnd %u32 %{s} %{s}", .{ hb.name, mask1 });
                            const hb4 = try st.o("OpShiftLeftLogical %u32 %{s} %c_u4", .{hbm.name});
                            qw = try st.o("OpBitwiseOr %u32 %{s} %{s}", .{ nibm.name, hb4.name });
                        }
                        for (0..2) |p| {
                            const b0 = try st.byteOf(qw, p * 2);
                            const b1 = try st.byteOf(qw, p * 2 + 1);
                            const v0 = try st.valQ45(b0, d, mnv);
                            const v1 = try st.valQ45(b1, d, mnv);
                            outw[wi * 2 + p] = try st.packPair(v0, v1);
                        }
                    }
                    return try st.fourQuads(outw);
                },
                .q6_k => {
                    const kb8 = try st.o("OpShiftRightLogical %u32 %{s} %c_u8", .{kb});
                    const blkb = try st.o("OpIMul %u32 %{s} %{s}", .{ kb8.name, try st.c(210) });
                    const blk = try st.o("OpIAdd %u32 %{s} %{s}", .{ st.row_base.name, blkb.name });
                    const kb5 = try st.o("OpShiftRightLogical %u32 %{s} %c_u5", .{kb});
                    const is = try st.o("OpBitwiseAnd %u32 %{s} %c_u7", .{kb5.name});
                    const kb7 = try st.o("OpShiftRightLogical %u32 %{s} %c_u7", .{kb});
                    const half = try st.o("OpBitwiseAnd %u32 %{s} %c_u1", .{kb7.name});
                    const odd = try st.o("OpBitwiseAnd %u32 %{s} %c_u1", .{kb5.name});
                    const half64 = try st.o("OpShiftLeftLogical %u32 %{s} %c_u6", .{half.name});
                    const odd32 = try st.o("OpShiftLeftLogical %u32 %{s} %c_u5", .{odd.name});
                    const ql_d = try st.o("OpIAdd %u32 %{s} %{s}", .{ half64.name, odd32.name });
                    const ql_addr = try st.o("OpIAdd %u32 %{s} %{s}", .{ blk.name, ql_d.name });
                    const half32 = try st.o("OpShiftLeftLogical %u32 %{s} %c_u5", .{half.name});
                    const qh_d = try st.o("OpIAdd %u32 %{s} %{s}", .{ try st.c(128), half32.name });
                    const qh_addr = try st.o("OpIAdd %u32 %{s} %{s}", .{ blk.name, qh_d.name });
                    const ql_w = try st.load32(ql_addr.name);
                    const qh_w = try st.load32(qh_addr.name);

                    // Scales: two signed bytes at blk+192+((kb>>4)&15), and f16 d at blk+208.
                    const kb4 = try st.o("OpShiftRightLogical %u32 %{s} %c_u4", .{kb});
                    const sc_idx = try st.o("OpBitwiseAnd %u32 %{s} %{s}", .{ kb4.name, try st.c(15) });
                    const sc_b = try st.o("OpIAdd %u32 %{s} %{s}", .{ blk.name, try st.c(192) });
                    const sc_addr = try st.o("OpIAdd %u32 %{s} %{s}", .{ sc_b.name, sc_idx.name });
                    const scw = try st.wordAt(sc_addr.name);
                    const sc_m2 = try st.o("OpBitwiseAnd %u32 %{s} %c_u2", .{sc_addr.name});
                    const sc_sh = try st.o("OpShiftLeftLogical %u32 %{s} %c_u3", .{sc_m2.name});
                    const sc0_sh = try st.o("OpShiftRightLogical %u32 %{s} %{s}", .{ scw.name, sc_sh.name });
                    const sc0 = try st.o("OpBitwiseAnd %u32 %{s} %{s}", .{ sc0_sh.name, try st.c(255) });
                    const sc1_sh = try st.o("OpIAdd %u32 %{s} %c_u8", .{sc_sh.name});
                    const sc1_sr = try st.o("OpShiftRightLogical %u32 %{s} %{s}", .{ scw.name, sc1_sh.name });
                    const sc1 = try st.o("OpBitwiseAnd %u32 %{s} %{s}", .{ sc1_sr.name, try st.c(255) });
                    const sc0f = try st.scToF32(sc0);
                    const sc1f = try st.scToF32(sc1);

                    const dw_addr = try st.o("OpIAdd %u32 %{s} %{s}", .{ blk.name, try st.c(208) });
                    const dw = try st.wordAt(dw_addr.name);
                    const d_m2 = try st.o("OpBitwiseAnd %u32 %{s} %c_u2", .{dw_addr.name});
                    const d_sh = try st.o("OpShiftLeftLogical %u32 %{s} %c_u3", .{d_m2.name});
                    const dw_sr = try st.o("OpShiftRightLogical %u32 %{s} %{s}", .{ dw.name, d_sh.name });
                    const dbase = try st.f16LoToF32(dw_sr);
                    const d0 = try st.o("OpFMul %f32 %{s} %{s}", .{ dbase.name, sc0f.name });
                    const d1 = try st.o("OpFMul %f32 %{s} %{s}", .{ dbase.name, sc1f.name });

                    const kb6 = try st.o("OpShiftRightLogical %u32 %{s} %c_u6", .{kb});
                    const b6 = try st.o("OpBitwiseAnd %u32 %{s} %c_u1", .{kb6.name});
                    const sh_lo = try st.o("OpShiftLeftLogical %u32 %{s} %c_u2", .{b6.name});
                    const hi_m3 = try st.o("OpBitwiseAnd %u32 %{s} %c_u3", .{is.name});
                    const sh_hi = try st.o("OpShiftLeftLogical %u32 %{s} %c_u1", .{hi_m3.name});
                    const mask4 = try st.c(0x0f0f0f0f);
                    const mask3 = try st.c(0x03030303);
                    var outw: [16]V = undefined;
                    for (0..8) |wi| {
                        const lo = try st.o("OpShiftRightLogical %u32 %{s} %{s}", .{ ql_w[wi].name, sh_lo.name });
                        const lom = try st.o("OpBitwiseAnd %u32 %{s} %{s}", .{ lo.name, mask4 });
                        const hi = try st.o("OpShiftRightLogical %u32 %{s} %{s}", .{ qh_w[wi].name, sh_hi.name });
                        const him = try st.o("OpBitwiseAnd %u32 %{s} %{s}", .{ hi.name, mask3 });
                        const hi4 = try st.o("OpShiftLeftLogical %u32 %{s} %c_u4", .{him.name});
                        const qw = try st.o("OpBitwiseOr %u32 %{s} %{s}", .{ lom.name, hi4.name });
                        const duse = if (wi < 4) d0 else d1;
                        for (0..2) |p| {
                            const b0 = try st.byteOf(qw, p * 2);
                            const b1 = try st.byteOf(qw, p * 2 + 1);
                            const v0 = try st.valQ6(b0, duse);
                            const v1 = try st.valQ6(b1, duse);
                            outw[wi * 2 + p] = try st.packPair(v0, v1);
                        }
                    }
                    return try st.fourQuads(outw);
                },
            }
        }

        fn storeRow(st: *@This(), quads: [4]V, sbase: u32) !void {
            for (0..4) |qi| try storeQuad(st.em, sbase, qi, quads[qi].id);
        }
    };


    // Quantized-B per-thread weight row: one thread per shared B column.
    var qstage: ?QStage = null;
    if (quant) |kind| {
        const flat_n = try nm.f("t{d}", .{flat});
        const col0_n = try nm.f("t{d}", .{col0});
        const nrow = try qop(&em, gpa, &names, "OpIAdd %u32 %{s} %{s}", .{ col0_n, flat_n });
        const valid_v = try qop(&em, gpa, &names, "OpULessThan %bool %{s} %{s}", .{ nrow.name, "pstride" });
        const n_eff = try qop(&em, gpa, &names, "OpSelect %u32 %{s} %{s} %c_u0", .{ valid_v.name, nrow.name });
        const pk8 = try qop(&em, gpa, &names, "OpShiftRightLogical %u32 %{s} %c_u8", .{"pk"});
        const bb: u32 = switch (kind) {
            .q4_k => 144,
            .q5_k => 176,
            .q6_k => 210,
        };
        const rb = try qop(&em, gpa, &names, "OpIMul %u32 %{s} %{s}", .{ pk8.name, try kp.get(bb) });
        const row_base = try qop(&em, gpa, &names, "OpIMul %u32 %{s} %{s}", .{ n_eff.name, rb.name });
        qstage = .{
            .em = &em,
            .gpa = gpa,
            .names = &names,
            .kp = kp,
            .kind = kind,
            .row_base = row_base,
            .valid = valid_v,
        };
    }

    // A conv's bias, staged once into every row of a fragment-high shared tile so a
    // cooperative load gives each accumulator its column's bias. The loop's first
    // barrier makes it visible before the epilogue reads it.
    if (conv != null) {
        const per: u32 = frag_m * WGN / THREADS;
        for (0..per) |j| {
            const idx = em.id();
            try em.line("%t{d} = OpIAdd %u32 %t{d} %{s}", .{ idx, flat, try kp.get(@as(u32, @intCast(j)) * THREADS) });
            const col = em.id();
            try em.line("%t{d} = OpBitwiseAnd %u32 %t{d} %{s}", .{ col, idx, try kp.get(WGN - 1) });
            const gcol = em.id();
            try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ gcol, col0, col });
            const bp = em.id();
            try em.line("%t{d} = OpAccessChain %{s} %vbias %c_u0 %t{d}", .{ bp, if (cv_f32) "ptr_sc_f32" else "ptr_bias_f32", gcol });
            const bv = em.id();
            try em.line("%t{d} = OpLoad %f32 %t{d}", .{ bv, bp });
            const sp = em.id();
            try em.line("%t{d} = OpAccessChain %ptr_wg_f32 %vbiassh %t{d}", .{ sp, idx });
            try em.line("OpStore %t{d} %t{d}", .{ sp, bv });
        }
    }

    // Prologue: fill sub-slab 0 with the first 32 k-rows/columns.
    {
        if (qstage) |*qs| {
            const q0 = try qs.loadRow("c_u0");
            const x0 = try astage.loads("c_u0");
            try qs.storeRow(q0, sbase0_t[0]);
            try astage.stores(x0, asb0_t);
        } else {
            const w0 = try stage.loads("c_u0");
            const x0 = try astage.loads("c_u0");
            try stage.stores(w0, sbase0_t);
            try astage.stores(x0, asb0_t);
        }
    }

    // Pre-allocated ids for the loop-carried values (phi back-edges). MT x NT of
    // them: the warp tile is fixed, so a smaller fragment means more accumulators,
    // each holding proportionally fewer values per lane.
    const k0n = em.id();
    var acc_next: [8][8]u32 = undefined;
    for (acc_next[0..MT]) |*row| for (row[0..NT]) |*v| {
        v.* = em.id();
    };

    try em.line("OpBranch %head", .{});
    try em.line("%head = OpLabel", .{});
    const k0v = em.id();
    try em.line("%t{d} = OpPhi %u32 %c_u0 %entry %t{d} %cont", .{ k0v, k0n });
    var acc_phi: [8][8]u32 = undefined;
    for (acc_phi[0..MT], acc_next[0..MT]) |*prow, nrow| {
        for (prow[0..NT], nrow[0..NT]) |*ap, an| {
            ap.* = em.id();
            try em.line("%t{d} = OpPhi %mat_c %c_acc0 %entry %t{d} %cont", .{ ap.*, an });
        }
    }
    try em.line("OpLoopMerge %merge %cont None", .{});
    try em.line("OpBranch %cond", .{});
    try em.line("%cond = OpLabel", .{});
    const cmp = em.id();
    try em.line("%t{d} = OpULessThan %bool %t{d} %pk", .{ cmp, k0v });
    try em.line("OpBranchConditional %t{d} %body %merge", .{cmp});

    try em.line("%body = OpLabel", .{});
    var acc_cur = acc_phi;
    // Half-step 0: consume sub-slab 0, prefetch k0+32 into sub-slab 1.
    try em.line("OpControlBarrier %c_scope_wg %c_scope_wg %c_u264", .{});
    const kb1 = em.id();
    try em.line("%t{d} = OpIAdd %u32 %t{d} %c_u32c", .{ kb1, k0v });
    const kb1n = try nm.f("t{d}", .{kb1});
    const qw1: ?[4]V = if (qstage) |*qs| try qs.loadRow(kb1n) else null;
    const w1: ?[4]u32 = if (qstage == null) try stage.loads(kb1n) else null;
    const x1 = try astage.loads(kb1n);
    for (0..2) |ks| {
        var ma: [8]u32 = undefined;
        for (0..MT) |r| {
            const aoff = em.id();
            try em.line("%t{d} = OpIAdd %u32 %t{d} %{s}", .{ aoff, a_shbase, c_at[0][ks][r] });
            ma[r] = try loadFrag(&em, "mat_a", aoff, c_astride_q);
        }
        for (0..NT) |nt| {
            const boff = em.id();
            if (is_quant) {
                const wnmul = em.id();
                try em.line("%t{d} = OpIMul %u32 %t{d} %{s}", .{ wnmul, wn64, c_bstride_e });
                try em.line("%t{d} = OpIAdd %u32 %{s} %t{d}", .{ boff, c_bt[0][ks][nt], wnmul });
            } else {
                try em.line("%t{d} = OpIAdd %u32 %{s} %t{d}", .{ boff, c_bt[0][ks][nt], wn64 });
            }
            const mb = try loadFragLayout(&em, "mat_b", boff, c_bstride_q, if (is_quant) "c_u1" else "c_u0");
            for (0..MT) |r| {
                const acc_out = em.id();
                try em.line("%t{d} = OpCooperativeMatrixMulAddKHR %mat_c %t{d} %t{d} %t{d}", .{ acc_out, ma[r], mb, acc_cur[r][nt] });
                acc_cur[r][nt] = acc_out;
            }
        }
    }
    if (qstage) |*qs| try qs.storeRow(qw1.?, sbase1_t[0]) else try stage.stores(w1.?, sbase1_t);
    try astage.stores(x1, asb1_t);
    // Half-step 1: consume sub-slab 1, prefetch k0+64 (clamped) into sub-slab 0.
    try em.line("OpControlBarrier %c_scope_wg %c_scope_wg %c_u264", .{});
    const kb2 = em.id();
    try em.line("%t{d} = OpIAdd %u32 %t{d} %c_u64", .{ kb2, k0v });
    const kb2_ok = em.id();
    try em.line("%t{d} = OpULessThan %bool %t{d} %pk", .{ kb2_ok, kb2 });
    const kb2s = em.id();
    try em.line("%t{d} = OpSelect %u32 %t{d} %t{d} %c_u0", .{ kb2s, kb2_ok, kb2 });
    const kb2sn = try nm.f("t{d}", .{kb2s});
    const qw2: ?[4]V = if (qstage) |*qs| try qs.loadRow(kb2sn) else null;
    const w2: ?[4]u32 = if (qstage == null) try stage.loads(kb2sn) else null;
    const x2 = try astage.loads(kb2sn);
    for (0..2) |ks| {
        var ma: [8]u32 = undefined;
        for (0..MT) |r| {
            const aoff = em.id();
            try em.line("%t{d} = OpIAdd %u32 %t{d} %{s}", .{ aoff, a_shbase, c_at[1][ks][r] });
            ma[r] = try loadFrag(&em, "mat_a", aoff, c_astride_q);
        }
        for (0..NT) |nt| {
            const boff = em.id();
            if (is_quant) {
                const wnmul = em.id();
                try em.line("%t{d} = OpIMul %u32 %t{d} %{s}", .{ wnmul, wn64, c_bstride_e });
                try em.line("%t{d} = OpIAdd %u32 %{s} %t{d}", .{ boff, c_bt[1][ks][nt], wnmul });
            } else {
                try em.line("%t{d} = OpIAdd %u32 %{s} %t{d}", .{ boff, c_bt[1][ks][nt], wn64 });
            }
            const mb = try loadFragLayout(&em, "mat_b", boff, c_bstride_q, if (is_quant) "c_u1" else "c_u0");
            for (0..MT) |r| {
                const acc_out = if (ks == 1) acc_next[r][nt] else em.id();
                try em.line("%t{d} = OpCooperativeMatrixMulAddKHR %mat_c %t{d} %t{d} %t{d}", .{ acc_out, ma[r], mb, acc_cur[r][nt] });
                acc_cur[r][nt] = acc_out;
            }
        }
    }
    if (qstage) |*qs| try qs.storeRow(qw2.?, sbase0_t[0]) else try stage.stores(w2.?, sbase0_t);
    try astage.stores(x2, asb0_t);
    try em.line("OpBranch %cont", .{});

    try em.line("%cont = OpLabel", .{});
    try em.line("%t{d} = OpIAdd %u32 %t{d} %c_u64", .{ k0n, k0v });
    try em.line("OpBranch %head", .{});

    // merge: store the MT x NT C tiles at (row_s + r*frag_m, col_s + nt*frag_n)
    try em.line("%merge = OpLabel", .{});
    // A dense store past the row bound goes through the staging slabs, free once
    // every warp has left the loop: one fragment-sized scratch per warp.
    var scratch_q: u32 = 0;
    if (cv_dense) {
        try em.line("OpControlBarrier %c_scope_wg %c_scope_wg %c_u264", .{});
        scratch_q = em.id();
        try em.line("%t{d} = OpIMul %u32 %t{d} %{s}", .{ scratch_q, ly, try kp.get(frag_m * frag_n / 4) });
    }
    // The block the epilogue's loops branch from; each loop leaves its own merge.
    var epi_block: []const u8 = "%merge";
    const rn16 = em.id();
    try em.line("%t{d} = OpIMul %u32 %{s} %pn", .{ rn16, c_fm });
    var c_rowmul = em.id();
    try em.line("%t{d} = OpIMul %u32 %t{d} %pn", .{ c_rowmul, row_s });
    for (0..MT) |r| {
        if (r > 0) {
            const nx = em.id();
            try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ nx, c_rowmul, rn16 });
            c_rowmul = nx;
        }
        for (0..NT) |nt| {
            const ccol = em.id();
            try em.line("%t{d} = OpIAdd %u32 %t{d} %{s}", .{ ccol, col_s, c_coln[nt] });
            const cbase = em.id();
            try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ cbase, c_rowmul, ccol });
            const cptr = em.id();
            try em.line("%t{d} = OpAccessChain %ptr_sc_f32 %vc %c_u0 %t{d}", .{ cptr, cbase });
            var cval = acc_phi[r][nt];
            if (acc_h16 and !c_h16) {
                const cv = em.id();
                try em.line("%t{d} = OpFConvert %mat_c32 %t{d}", .{ cv, cval });
                cval = cv;
            }
            if (conv != null) {
                cval = try convEpilogue(&em, kp, nm, cval, wn64, c_coln[nt], WGN, cv_f32, cv_src32, cv_dense, &epi_block);
            }
            if (cv_dense) {
                try boundedStore(&em, kp, .{
                    .frag_m = frag_m,
                    .frag_n = frag_n,
                    .out_f32 = cv_f32,
                    .elem = c_elem,
                    .row = try fragRow(&em, row_s, @as(u32, @intCast(r)) * frag_m, kp),
                    .col = ccol,
                    .ptr = cptr,
                    .val = cval,
                    .scratch = scratch_q,
                    .lane = lx,
                });
            } else {
                try em.line("OpCooperativeMatrixStoreKHR %t{d} %t{d} %c_u0 %pn", .{ cptr, cval });
            }
        }
    }
    try em.line("OpReturn", .{});
    try em.line("OpFunctionEnd", .{});

    return sasm.assembleChecked(gpa, sasm.version_1_5, t.items);
}

/// K staging for buildGemmScores: measured NEUTRAL at DiT/VAE shapes
/// (scores ~700 ms/step at 1120x1680 both ways, back-to-back A/B), so the
/// direct global-load variant stays the default; the staged path is kept
/// for retest on other drivers. The global K fragment loads were NOT the
/// scores bottleneck.
pub const scores_stage_k = false;

/// Attention-scores GEMM on tensor cores: S[z][q][j] = Qh . Kh^T for one
/// batch of heads (gid.z = head-in-batch). Q/K are f16 in global memory and
/// cooperative-loadable directly; the f16 OUTPUT tile bounces through a
/// 32 KB workgroup slab so the global S writes are fully coalesced u32
/// stores (direct cooperative stores scatter 32 B tile rows across the
/// s_stride and measured ~184 GB/s, a 4x loss). LocalSize (32,4): 2x2
/// warps each computing a 64x64 quarter of the workgroup's 128(q) x 128(j)
/// tile.
///
/// Bindings: 0 = K (f16, per-head k-major [kv][hd][s_stride], zero-padded
/// cols), 1 = Q (f16, [seq][heads][hd], softmax scale prefolded), 2 = S
/// (f32, [z][m_pad][s_stride]). Push (EltPush words): u0 = q row stride
/// (heads*hd), u1 = s_stride, u2 = head_off, u3 = heads-per-kv group,
/// u4 = K head stride (hd*s_stride), u5 = S plane stride (m_pad*s_stride).
/// `hd` (multiple of 16) sets the k-depth, unrolled to 128 and a loop of four steps
/// past it; the DiT uses 128, the Wan VAE mid-block 384.
pub fn buildGemmScores(gpa: std.mem.Allocator, hd: u32, stage_k: bool) ![]align(4) u8 {
    std.debug.assert(hd % 16 == 0 and hd >= 64);
    std.debug.assert(!stage_k or hd % 64 == 0);
    // Past 128 the k-depth is a loop of four steps: unrolled whole, a head-384 kernel
    // took a driver that emulates the coop multiply (AMD RDNA2) 78 s to compile.
    const looped = !stage_k and hd > 128;
    std.debug.assert(!looped or hd % 64 == 0);

    var t: std.ArrayList(u8) = .empty;
    defer t.deinit(gpa);
    var em = Emit{ .w = &t, .gpa = gpa };

    var names: std.ArrayList([]u8) = .empty;
    defer {
        for (names.items) |s| gpa.free(s);
        names.deinit(gpa);
    }
    const Nm = struct {
        nl: *std.ArrayList([]u8),
        g: std.mem.Allocator,
        fn f(self: @This(), comptime fmt: []const u8, args: anytype) ![]const u8 {
            const s = try self.g.print(fmt, args);
            try self.nl.append(self.g, s);
            return s;
        }
    };
    const nm = Nm{ .nl = &names, .g = gpa };

    // --- header ---
    try em.line("OpCapability Shader", .{});
    try em.line("OpCapability Float16", .{});
    try em.line("OpCapability VulkanMemoryModel", .{});
    try em.line("OpCapability CooperativeMatrixKHR", .{});
    try em.line("OpExtension \"SPV_KHR_cooperative_matrix\"", .{});
    try em.line("OpExtension \"SPV_KHR_vulkan_memory_model\"", .{});
    try em.line("OpExtension \"SPV_KHR_16bit_storage\"", .{});
    try em.line("OpMemoryModel Logical Vulkan", .{});
    try em.line("OpEntryPoint GLCompute %main \"main\" %gid %lid %vk %vq %vs %vs4 %vpush %vssh", .{});
    try em.line("OpExecutionMode %main LocalSize 32 4 1", .{});

    // --- decorations ---
    try em.line("OpDecorate %gid BuiltIn WorkgroupId", .{});
    try em.line("OpDecorate %lid BuiltIn LocalInvocationId", .{});
    try em.line("OpDecorate %arr_f16 ArrayStride 2", .{});
    try em.line("OpDecorate %arr_f16s ArrayStride 2", .{});
    try em.line("OpDecorate %arr_u32s ArrayStride 4", .{});
    for ([_][]const u8{ "sk", "sq", "ss", "ss4" }) |s| {
        try em.line("OpDecorate %{s} Block", .{s});
        try em.line("OpMemberDecorate %{s} 0 Offset 0", .{s});
    }
    try em.line("OpDecorate %push Block", .{});
    for (0..8) |m| try em.line("OpMemberDecorate %push {d} Offset {d}", .{ m, m * 4 });
    for ([_][]const u8{ "vk", "vq", "vs" }, 0..) |v, b| {
        try em.line("OpDecorate %{s} DescriptorSet 0", .{v});
        try em.line("OpDecorate %{s} Binding {d}", .{ v, b });
    }
    try em.line("OpDecorate %vs4 DescriptorSet 0", .{});
    try em.line("OpDecorate %vs4 Binding 3", .{});

    // --- types ---
    try em.line("%void = OpTypeVoid", .{});
    try em.line("%fnvoid = OpTypeFunction %void", .{});
    try em.line("%u32 = OpTypeInt 32 0", .{});
    try em.line("%f16 = OpTypeFloat 16", .{});
    try em.line("%f32 = OpTypeFloat 32", .{});
    if (looped) try em.line("%bool = OpTypeBool", .{});
    try em.line("%v3u = OpTypeVector %u32 3", .{});
    try em.line("%ptr_in_v3 = OpTypePointer Input %v3u", .{});
    try em.line("%gid = OpVariable %ptr_in_v3 Input", .{});
    try em.line("%lid = OpVariable %ptr_in_v3 Input", .{});
    try em.line("%arr_f16 = OpTypeRuntimeArray %f16", .{});
    try em.line("%arr_f16s = OpTypeRuntimeArray %f16", .{});
    try em.line("%arr_u32s = OpTypeRuntimeArray %u32", .{});
    try em.line("%sk = OpTypeStruct %arr_f16", .{});
    try em.line("%sq = OpTypeStruct %arr_f16", .{});
    try em.line("%ss = OpTypeStruct %arr_f16s", .{});
    try em.line("%ss4 = OpTypeStruct %arr_u32s", .{});
    try em.line("%ptr_sk = OpTypePointer StorageBuffer %sk", .{});
    try em.line("%ptr_sq = OpTypePointer StorageBuffer %sq", .{});
    try em.line("%ptr_ss = OpTypePointer StorageBuffer %ss", .{});
    try em.line("%ptr_ss4 = OpTypePointer StorageBuffer %ss4", .{});
    try em.line("%vk = OpVariable %ptr_sk StorageBuffer", .{});
    try em.line("%vq = OpVariable %ptr_sq StorageBuffer", .{});
    try em.line("%vs = OpVariable %ptr_ss StorageBuffer", .{});
    try em.line("%vs4 = OpVariable %ptr_ss4 StorageBuffer", .{});
    try em.line("%v2f16 = OpTypeVector %f16 2", .{});
    try em.line("%push = OpTypeStruct %u32 %u32 %u32 %u32 %u32 %u32 %u32 %u32", .{});
    try em.line("%ptr_push = OpTypePointer PushConstant %push", .{});
    try em.line("%vpush = OpVariable %ptr_push PushConstant", .{});
    try em.line("%ptr_pc_u32 = OpTypePointer PushConstant %u32", .{});
    try em.line("%ptr_sk_f16 = OpTypePointer StorageBuffer %f16", .{});
    try em.line("%ptr_sq_f16 = OpTypePointer StorageBuffer %f16", .{});
    try em.line("%ptr_ss_f32 = OpTypePointer StorageBuffer %f16", .{});
    try em.line("%ptr_ss4_u32 = OpTypePointer StorageBuffer %u32", .{});

    // Workgroup bounce slab: [128][128] f16.
    try em.line("%c_ssh_len = OpConstant %u32 16384", .{});
    try em.line("%t_ssh = OpTypeArray %f16 %c_ssh_len", .{});
    try em.line("%ptr_wg_ssh = OpTypePointer Workgroup %t_ssh", .{});
    try em.line("%vssh = OpVariable %ptr_wg_ssh Workgroup", .{});
    try em.line("%ptr_wg_f16 = OpTypePointer Workgroup %f16", .{});

    for ([_]struct { []const u8, u32 }{
        .{ "c_u0", 0 },  .{ "c_u1", 1 },   .{ "c_u2", 2 },     .{ "c_u3", 3 },
        .{ "c_u4", 4 },  .{ "c_u5", 5 },   .{ "c_u6", 6 },     .{ "c_u63", 63 },
        .{ "c_u16", 16 }, .{ "c_u32c", 32 }, .{ "c_u64", 64 }, .{ "c_u128", 128 },
        .{ "c_u264", 0x108 }, .{ "c_scope_sub", 3 }, .{ "c_scope_wg", 2 },
    }) |cv| try em.line("%{s} = OpConstant %u32 {d}", .{ cv[0], cv[1] });

    try em.line("%mat_a = OpTypeCooperativeMatrixKHR %f16 %c_scope_sub %c_u16 %c_u16 %c_u0", .{});
    try em.line("%mat_b = OpTypeCooperativeMatrixKHR %f16 %c_scope_sub %c_u16 %c_u16 %c_u1", .{});
    try em.line("%mat_c = OpTypeCooperativeMatrixKHR %f32 %c_scope_sub %c_u16 %c_u16 %c_u2", .{});
    try em.line("%mat_h = OpTypeCooperativeMatrixKHR %f16 %c_scope_sub %c_u16 %c_u16 %c_u2", .{});
    try em.line("%c_f32_0 = OpConstant %f32 0", .{});
    try em.line("%c_acc0 = OpConstantComposite %mat_c %c_f32_0", .{});

    // ks*16 k-offsets up to hd (also reused as nt*16 column offsets).
    const klen = @max(hd / 16, 4);
    const c_k16 = try gpa.alloc([]const u8, klen);
    defer gpa.free(c_k16);
    c_k16[0] = "c_u0";
    c_k16[1] = "c_u16";
    c_k16[2] = "c_u32c";
    for (3..klen) |i| {
        if (i * 16 == 128) {
            c_k16[i] = "c_u128";
            continue;
        }
        try em.line("%c_k16_{d} = OpConstant %u32 {d}", .{ i, @as(u32, @intCast(i * 16)) });
        c_k16[i] = try nm.f("c_k16_{d}", .{i});
    }
    const c_hd = switch (hd) {
        128 => "c_u128",
        64 => "c_u64",
        else => blk: {
            try em.line("%c_hd = OpConstant %u32 {d}", .{hd});
            break :blk "c_hd";
        },
    };
    // s_sh tile offsets within the bounce slab: r*16*128 + nt*16.
    var c_st: [4][4][]const u8 = undefined;
    for (0..4) |r| for (0..4) |nt| {
        if (r == 0) {
            c_st[r][nt] = c_k16[nt];
        } else {
            try em.line("%c_st_{d}_{d} = OpConstant %u32 {d}", .{ r, nt, @as(u32, @intCast(r * 2048 + nt * 16)) });
            c_st[r][nt] = try nm.f("c_st_{d}_{d}", .{ r, nt });
        }
    };
    const c_u256 = if (klen > 16) c_k16[16] else blk: {
        try em.line("%c_u256 = OpConstant %u32 256", .{});
        break :blk "c_u256";
    };

    // --- function (straight-line) ---
    try em.line("%main = OpFunction %void None %fnvoid", .{});
    try em.line("%entry = OpLabel", .{});

    const gidv = em.id();
    try em.line("%t{d} = OpLoad %v3u %gid", .{gidv});
    const tile_c = em.id();
    try em.line("%t{d} = OpCompositeExtract %u32 %t{d} 0", .{ tile_c, gidv });
    const tile_r = em.id();
    try em.line("%t{d} = OpCompositeExtract %u32 %t{d} 1", .{ tile_r, gidv });
    const zidx = em.id();
    try em.line("%t{d} = OpCompositeExtract %u32 %t{d} 2", .{ zidx, gidv });
    const col0 = em.id();
    try em.line("%t{d} = OpIMul %u32 %t{d} %c_u128", .{ col0, tile_c });
    const row0 = em.id();
    try em.line("%t{d} = OpIMul %u32 %t{d} %c_u128", .{ row0, tile_r });

    const lidv = em.id();
    try em.line("%t{d} = OpLoad %v3u %lid", .{lidv});
    const lx = em.id();
    try em.line("%t{d} = OpCompositeExtract %u32 %t{d} 0", .{ lx, lidv });
    const ly = em.id();
    try em.line("%t{d} = OpCompositeExtract %u32 %t{d} 1", .{ ly, lidv });
    const lymul = em.id();
    try em.line("%t{d} = OpIMul %u32 %t{d} %c_u32c", .{ lymul, ly });
    const flat = em.id();
    try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ flat, lymul, lx });

    const pnames = [_][]const u8{ "pqstride", "psstride", "pheadoff", "pgroup", "pkhead", "psplane" };
    for (0..6) |m| {
        const pptr = em.id();
        try em.line("%t{d} = OpAccessChain %ptr_pc_u32 %vpush %c_u{d}", .{ pptr, m });
        try em.line("%{s} = OpLoad %u32 %t{d}", .{ pnames[m], pptr });
    }

    // head = head_off + z; kv = head / group.
    const head = em.id();
    try em.line("%t{d} = OpIAdd %u32 %pheadoff %t{d}", .{ head, zidx });
    const kvh = em.id();
    try em.line("%t{d} = OpUDiv %u32 %t{d} %pgroup", .{ kvh, head });

    // Warp tiling: 2x2 grid of 64x64 tiles.
    const warp_m = em.id();
    try em.line("%t{d} = OpBitwiseAnd %u32 %t{d} %c_u1", .{ warp_m, ly });
    const warp_n = em.id();
    try em.line("%t{d} = OpShiftRightLogical %u32 %t{d} %c_u1", .{ warp_n, ly });
    const wm64 = em.id();
    try em.line("%t{d} = OpIMul %u32 %t{d} %c_u64", .{ wm64, warp_m });
    const row_s = em.id();
    try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ row_s, row0, wm64 });
    const wn64 = em.id();
    try em.line("%t{d} = OpIMul %u32 %t{d} %c_u64", .{ wn64, warp_n });
    const col_w = em.id();
    try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ col_w, col0, wn64 });

    // A (Q) base: row_s*q_stride + head*hd; row stride q_stride.
    const a_rowmul = em.id();
    try em.line("%t{d} = OpIMul %u32 %t{d} %pqstride", .{ a_rowmul, row_s });
    const headmul = em.id();
    try em.line("%t{d} = OpIMul %u32 %t{d} %{s}", .{ headmul, head, c_hd });
    const a_base = em.id();
    try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ a_base, a_rowmul, headmul });
    const a_row16 = em.id();
    try em.line("%t{d} = OpIMul %u32 %c_u16 %pqstride", .{a_row16});

    // K block base: kv*k_head_stride.
    const kvmul = em.id();
    try em.line("%t{d} = OpIMul %u32 %t{d} %pkhead", .{ kvmul, kvh });

    // Copy-out constants.
    const zmul = em.id();
    try em.line("%t{d} = OpIMul %u32 %t{d} %psplane", .{ zmul, zidx });
    const srow0 = em.id();
    try em.line("%t{d} = OpShiftRightLogical %u32 %t{d} %c_u6", .{ srow0, flat }); // flat / 64
    const fmask = em.id();
    try em.line("%t{d} = OpBitwiseAnd %u32 %t{d} %c_u63", .{ fmask, flat });
    const scol2 = em.id();
    try em.line("%t{d} = OpShiftLeftLogical %u32 %t{d} %c_u1", .{ scol2, fmask }); // * 2
    const grow0 = em.id();
    try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ grow0, row0, srow0 });
    const growmul = em.id();
    try em.line("%t{d} = OpIMul %u32 %t{d} %psstride", .{ growmul, grow0 });
    const gsum0 = em.id();
    try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ gsum0, zmul, growmul });
    const gsum1 = em.id();
    try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ gsum1, gsum0, col0 });
    const gsum2 = em.id();
    try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ gsum2, gsum1, scol2 });
    const gword0 = em.id();
    try em.line("%t{d} = OpShiftRightLogical %u32 %t{d} %c_u1", .{ gword0, gsum2 });
    const erow = em.id();
    try em.line("%t{d} = OpIMul %u32 %t{d} %c_u128", .{ erow, srow0 });
    const e0 = em.id();
    try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ e0, erow, scol2 });

    // acc[r][nt] as reference names (init to the zero composite).
    var acc: [4][4][]const u8 = undefined;
    for (&acc) |*row| for (row) |*v| {
        v.* = "c_acc0";
    };
    if (stage_k) {
        const kbase0 = em.id();
        try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ kbase0, kvmul, col0 });
        const kbase = em.id();
        try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ kbase, kbase0, scol2 });
        const c2s = em.id();
        try em.line("%t{d} = OpIAdd %u32 %psstride %psstride", .{c2s}); // 2 rows/iter
        for (0..hd / 64) |s| {
            const krow = em.id();
            try em.line("%t{d} = OpIAdd %u32 %{s} %t{d}", .{ krow, c_k16[s * 4], srow0 });
            const krowmul = em.id();
            try em.line("%t{d} = OpIMul %u32 %t{d} %psstride", .{ krowmul, krow });
            var g = em.id();
            try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ g, kbase, krowmul });
            var e = e0;
            for (0..32) |i| {
                if (i > 0) {
                    const gn = em.id();
                    try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ gn, g, c2s });
                    g = gn;
                    const en = em.id();
                    try em.line("%t{d} = OpIAdd %u32 %t{d} %{s}", .{ en, e, c_u256 });
                    e = en;
                }
                const g1 = em.id();
                try em.line("%t{d} = OpIAdd %u32 %t{d} %c_u1", .{ g1, g });
                const e1 = em.id();
                try em.line("%t{d} = OpIAdd %u32 %t{d} %c_u1", .{ e1, e });
                const pairs = [2][2]u32{ .{ g, e }, .{ g1, e1 } };
                for (pairs) |pair| {
                    const kp = em.id();
                    try em.line("%t{d} = OpAccessChain %ptr_sk_f16 %vk %c_u0 %t{d}", .{ kp, pair[0] });
                    const kv = em.id();
                    try em.line("%t{d} = OpLoad %f16 %t{d}", .{ kv, kp });
                    const sp = em.id();
                    try em.line("%t{d} = OpAccessChain %ptr_wg_f16 %vssh %t{d}", .{ sp, pair[1] });
                    try em.line("OpStore %t{d} %t{d}", .{ sp, kv });
                }
            }
            try em.line("OpControlBarrier %c_scope_wg %c_scope_wg %c_u264", .{});
            for (0..4) |kk| {
                const ks = s * 4 + kk;
                var a_off = a_base;
                if (ks > 0) {
                    const ao = em.id();
                    try em.line("%t{d} = OpIAdd %u32 %t{d} %{s}", .{ ao, a_base, c_k16[ks] });
                    a_off = ao;
                }
                var ma: [4]u32 = undefined;
                var ao_cur = a_off;
                for (0..4) |r| {
                    if (r > 0) {
                        const a2 = em.id();
                        try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ a2, ao_cur, a_row16 });
                        ao_cur = a2;
                    }
                    const aptr = em.id();
                    try em.line("%t{d} = OpAccessChain %ptr_sq_f16 %vq %c_u0 %t{d}", .{ aptr, ao_cur });
                    ma[r] = em.id();
                    try em.line("%t{d} = OpCooperativeMatrixLoadKHR %mat_a %t{d} %c_u0 %pqstride", .{ ma[r], aptr });
                }
                for (0..4) |nt| {
                    const bidx = em.id();
                    try em.line("%t{d} = OpIAdd %u32 %{s} %t{d}", .{ bidx, c_st[kk][nt], wn64 });
                    const bptr = em.id();
                    try em.line("%t{d} = OpAccessChain %ptr_wg_f16 %vssh %t{d}", .{ bptr, bidx });
                    const mb = em.id();
                    try em.line("%t{d} = OpCooperativeMatrixLoadKHR %mat_b %t{d} %c_u0 %c_u128", .{ mb, bptr });
                    for (0..4) |r| {
                        const acc_out = em.id();
                        try em.line("%t{d} = OpCooperativeMatrixMulAddKHR %mat_c %t{d} %t{d} %{s}", .{ acc_out, ma[r], mb, acc[r][nt] });
                        acc[r][nt] = try nm.f("t{d}", .{acc_out});
                    }
                }
            }
            try em.line("OpControlBarrier %c_scope_wg %c_scope_wg %c_u264", .{});
        }
    } else if (looped) {
        const b_base = em.id();
        try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ b_base, kvmul, col_w });
        // The values each accumulator leaves an iteration with, named ahead for the phis.
        var acc_next: [4][4]u32 = undefined;
        for (&acc_next) |*row| for (row) |*v| {
            v.* = em.id();
        };
        const kofs = em.id();
        const kofs_next = em.id();
        try em.line("OpBranch %sc_head", .{});
        try em.line("%sc_head = OpLabel", .{});
        try em.line("%t{d} = OpPhi %u32 %c_u0 %entry %t{d} %sc_cont", .{ kofs, kofs_next });
        var acc_in: [4][4][]const u8 = undefined;
        for (0..4) |r| for (0..4) |nt| {
            const ph = em.id();
            try em.line("%t{d} = OpPhi %mat_c %c_acc0 %entry %t{d} %sc_cont", .{ ph, acc_next[r][nt] });
            acc_in[r][nt] = try nm.f("t{d}", .{ph});
        };
        try em.line("OpLoopMerge %sc_merge %sc_cont None", .{});
        try em.line("OpBranch %sc_body", .{});
        try em.line("%sc_body = OpLabel", .{});
        var cur = acc_in;
        for (0..4) |kk| {
            const koff = em.id();
            try em.line("%t{d} = OpIAdd %u32 %t{d} %{s}", .{ koff, kofs, c_k16[kk] });
            const a_off = em.id();
            try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ a_off, a_base, koff });
            var ma: [4]u32 = undefined;
            var ao_cur = a_off;
            for (0..4) |r| {
                if (r > 0) {
                    const a2 = em.id();
                    try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ a2, ao_cur, a_row16 });
                    ao_cur = a2;
                }
                const aptr = em.id();
                try em.line("%t{d} = OpAccessChain %ptr_sq_f16 %vq %c_u0 %t{d}", .{ aptr, ao_cur });
                ma[r] = em.id();
                try em.line("%t{d} = OpCooperativeMatrixLoadKHR %mat_a %t{d} %c_u0 %pqstride", .{ ma[r], aptr });
            }
            const krowmul = em.id();
            try em.line("%t{d} = OpIMul %u32 %t{d} %psstride", .{ krowmul, koff });
            const b_ks = em.id();
            try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ b_ks, b_base, krowmul });
            for (0..4) |nt| {
                var b_off = b_ks;
                if (nt > 0) {
                    const bo = em.id();
                    try em.line("%t{d} = OpIAdd %u32 %t{d} %{s}", .{ bo, b_ks, c_k16[nt] });
                    b_off = bo;
                }
                const bptr = em.id();
                try em.line("%t{d} = OpAccessChain %ptr_sk_f16 %vk %c_u0 %t{d}", .{ bptr, b_off });
                const mb = em.id();
                try em.line("%t{d} = OpCooperativeMatrixLoadKHR %mat_b %t{d} %c_u0 %psstride", .{ mb, bptr });
                for (0..4) |r| {
                    const acc_out = if (kk == 3) acc_next[r][nt] else em.id();
                    try em.line("%t{d} = OpCooperativeMatrixMulAddKHR %mat_c %t{d} %t{d} %{s}", .{ acc_out, ma[r], mb, cur[r][nt] });
                    cur[r][nt] = try nm.f("t{d}", .{acc_out});
                }
            }
        }
        try em.line("OpBranch %sc_cont", .{});
        try em.line("%sc_cont = OpLabel", .{});
        try em.line("%t{d} = OpIAdd %u32 %t{d} %c_u64", .{ kofs_next, kofs });
        const more = em.id();
        try em.line("%t{d} = OpULessThan %bool %t{d} %{s}", .{ more, kofs_next, c_hd });
        try em.line("OpBranchConditional %t{d} %sc_head %sc_merge", .{more});
        try em.line("%sc_merge = OpLabel", .{});
        acc = cur;
    } else {
        const b_base = em.id();
        try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ b_base, kvmul, col_w });
        for (0..hd / 16) |ks| {
            var a_off = a_base;
            if (ks > 0) {
                const ao = em.id();
                try em.line("%t{d} = OpIAdd %u32 %t{d} %{s}", .{ ao, a_base, c_k16[ks] });
                a_off = ao;
            }
            var ma: [4]u32 = undefined;
            var ao_cur = a_off;
            for (0..4) |r| {
                if (r > 0) {
                    const a2 = em.id();
                    try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ a2, ao_cur, a_row16 });
                    ao_cur = a2;
                }
                const aptr = em.id();
                try em.line("%t{d} = OpAccessChain %ptr_sq_f16 %vq %c_u0 %t{d}", .{ aptr, ao_cur });
                ma[r] = em.id();
                try em.line("%t{d} = OpCooperativeMatrixLoadKHR %mat_a %t{d} %c_u0 %pqstride", .{ ma[r], aptr });
            }
            const krowmul = em.id();
            try em.line("%t{d} = OpIMul %u32 %{s} %psstride", .{ krowmul, c_k16[ks] });
            const b_ks = em.id();
            try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ b_ks, b_base, krowmul });
            for (0..4) |nt| {
                var b_off = b_ks;
                if (nt > 0) {
                    const bo = em.id();
                    try em.line("%t{d} = OpIAdd %u32 %t{d} %{s}", .{ bo, b_ks, c_k16[nt] });
                    b_off = bo;
                }
                const bptr = em.id();
                try em.line("%t{d} = OpAccessChain %ptr_sk_f16 %vk %c_u0 %t{d}", .{ bptr, b_off });
                const mb = em.id();
                try em.line("%t{d} = OpCooperativeMatrixLoadKHR %mat_b %t{d} %c_u0 %psstride", .{ mb, bptr });
                for (0..4) |r| {
                    const acc_out = em.id();
                    try em.line("%t{d} = OpCooperativeMatrixMulAddKHR %mat_c %t{d} %t{d} %{s}", .{ acc_out, ma[r], mb, acc[r][nt] });
                    acc[r][nt] = try nm.f("t{d}", .{acc_out});
                }
            }
        }
    }

    // Stage the warp's 4x4 f16 tiles into the bounce slab, then copy out.
    const wbase0 = em.id();
    try em.line("%t{d} = OpIMul %u32 %t{d} %c_u128", .{ wbase0, wm64 });
    const wbase = em.id();
    try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ wbase, wbase0, wn64 });
    for (0..4) |r| {
        for (0..4) |nt| {
            const hacc = em.id();
            try em.line("%t{d} = OpFConvert %mat_h %{s}", .{ hacc, acc[r][nt] });
            const sidx = em.id();
            try em.line("%t{d} = OpIAdd %u32 %t{d} %{s}", .{ sidx, wbase, c_st[r][nt] });
            const sptr = em.id();
            try em.line("%t{d} = OpAccessChain %ptr_wg_f16 %vssh %t{d}", .{ sptr, sidx });
            try em.line("OpCooperativeMatrixStoreKHR %t{d} %t{d} %c_u0 %c_u128", .{ sptr, hacc });
        }
    }
    try em.line("OpControlBarrier %c_scope_wg %c_scope_wg %c_u264", .{});
    // 8192 words -> 64 per thread, 2 rows apart.
    var e = e0;
    var gw = gword0;
    for (0..64) |i| {
        if (i > 0) {
            const en = em.id();
            try em.line("%t{d} = OpIAdd %u32 %t{d} %{s}", .{ en, e, c_u256 });
            e = en;
            const gn = em.id();
            try em.line("%t{d} = OpIAdd %u32 %t{d} %psstride", .{ gn, gw });
            gw = gn;
        }
        const p0 = em.id();
        try em.line("%t{d} = OpAccessChain %ptr_wg_f16 %vssh %t{d}", .{ p0, e });
        const h0 = em.id();
        try em.line("%t{d} = OpLoad %f16 %t{d}", .{ h0, p0 });
        const e1 = em.id();
        try em.line("%t{d} = OpIAdd %u32 %t{d} %c_u1", .{ e1, e });
        const p1 = em.id();
        try em.line("%t{d} = OpAccessChain %ptr_wg_f16 %vssh %t{d}", .{ p1, e1 });
        const h1 = em.id();
        try em.line("%t{d} = OpLoad %f16 %t{d}", .{ h1, p1 });
        const pair = em.id();
        try em.line("%t{d} = OpCompositeConstruct %v2f16 %t{d} %t{d}", .{ pair, h0, h1 });
        const word = em.id();
        try em.line("%t{d} = OpBitcast %u32 %t{d}", .{ word, pair });
        const gptr = em.id();
        try em.line("%t{d} = OpAccessChain %ptr_ss4_u32 %vs4 %c_u0 %t{d}", .{ gptr, gw });
        try em.line("OpStore %t{d} %t{d}", .{ gptr, word });
    }
    try em.line("OpReturn", .{});
    try em.line("OpFunctionEnd", .{});

    return sasm.assembleChecked(gpa, sasm.version_1_5, t.items);
}

/// Flash attention on tensor cores (head_dim 128), two-pass recompute: the
/// scores matrix never exists in global memory. Each workgroup (LocalSize
/// (32,4), grid (1, seq_pad/128, heads)) owns 128 q rows of one head; Q
/// stages once into a 32 KB shared slab and is reused across the whole j
/// loop. Per 64-wide j block, S = Q@K^T is computed on cooperative matrices
/// and stored COLUMN-MAJOR into a 16 KB shared tile (s_sh[j][q], so the
/// per-row scalar passes read lane-consecutive addresses, conflict-free).
///
/// buildFlashMd (pass 1): each thread owns one q row and folds the shared S
/// block into a running online {max, sum-exp}; at the end writes
/// {m, 1/d} to the MD table. Replaces scores + softmax_partial/combine.
///
/// buildFlashOut (pass 2): recomputes each S block the same way, transforms
/// it in place to P = exp(S - m) * invd (padded j forced to zero, see the
/// f16 overflow note on buildGemmAttnOut), then accumulates P@V on
/// cooperative matrices (P loads are column-major from the shared tile).
/// Replaces buildGemmAttnOut. The MD table lives in the TAIL of the f32
/// output buffer (binding 2) at push offset u5, because K/Q/OUT/V exhaust
/// the four bindings.
///
/// Bindings: 0 = K (f16 per-head k-major [kv][128][s_stride], zero-padded
/// cols), 1 = Q (f16 [seq_pad][heads*128], softmax scale prefolded, zero
/// pad rows), 2 = OUT+MD (f32; out rows [seq_pad][heads*128] then MD
/// [z][md_plane] x {m, 1/d} at u5), 3 = V (f16 [kv_pad][kv*128], zero pad
/// rows; unused by pass 1). Push (EltPush words): u0 = q/out row stride
/// (heads*128), u1 = s_stride (the KEY padded length: K's row stride and the
/// j loop bound), u2 = head_off, u3 = heads-per-kv group, u4 = V row stride
/// (kv*128), u5 = MD offset in f32 elements, f0 = valid j count (u32 bits),
/// f1 = MD plane stride, 0 meaning "= s_stride".
///
/// q and kv lengths are INDEPENDENT: grid.y covers query tiles while `s_stride`/`pseq`
/// describe the keys, so this runs rectangular cross-attention as well as square
/// self-attention. The MD table is the one thing that does not follow `s_stride`, since
/// its plane stride has to cover the QUERY rows; that is f1, and 0 means "= s_stride" so
/// a square caller passing 0 gets the square behaviour exactly.
fn buildFlashAttn(gpa: std.mem.Allocator, out_phase: bool, stage_k: bool) ![]align(4) u8 {
    const STAGE_Q = false;
    const Q_SH: u32 = if (STAGE_Q) 16384 else 0; // s_sh region base
    const K_SH: u32 = Q_SH + 8192; // k_sh region base (stage_k)

    var t: std.ArrayList(u8) = .empty;
    defer t.deinit(gpa);
    var em = Emit{ .w = &t, .gpa = gpa };

    var names: std.ArrayList([]u8) = .empty;
    defer {
        for (names.items) |s| gpa.free(s);
        names.deinit(gpa);
    }
    const Nm = struct {
        nl: *std.ArrayList([]u8),
        g: std.mem.Allocator,
        fn f(self: @This(), comptime fmt: []const u8, args: anytype) ![]const u8 {
            const s = try self.g.print(fmt, args);
            try self.nl.append(self.g, s);
            return s;
        }
    };
    const nm = Nm{ .nl = &names, .g = gpa };

    // --- header ---
    try em.line("OpCapability Shader", .{});
    try em.line("OpCapability Float16", .{});
    try em.line("OpCapability VulkanMemoryModel", .{});
    try em.line("OpCapability CooperativeMatrixKHR", .{});
    try em.line("OpExtension \"SPV_KHR_cooperative_matrix\"", .{});
    try em.line("OpExtension \"SPV_KHR_vulkan_memory_model\"", .{});
    try em.line("OpExtension \"SPV_KHR_16bit_storage\"", .{});
    try em.line("%glsl = OpExtInstImport \"GLSL.std.450\"", .{});
    try em.line("OpMemoryModel Logical Vulkan", .{});
    try em.line("OpEntryPoint GLCompute %main \"main\" %gid %lid %vk %vq %vo %vv %vpush %vwsh", .{});
    try em.line("OpExecutionMode %main LocalSize 32 4 1", .{});

    // --- decorations ---
    try em.line("OpDecorate %gid BuiltIn WorkgroupId", .{});
    try em.line("OpDecorate %lid BuiltIn LocalInvocationId", .{});
    for ([_][]const u8{ "arr_f16k", "arr_f16q", "arr_f16v" }) |s| try em.line("OpDecorate %{s} ArrayStride 2", .{s});
    try em.line("OpDecorate %arr_f32o ArrayStride 4", .{});
    for ([_][]const u8{ "sk", "sq", "so", "sv" }) |s| {
        try em.line("OpDecorate %{s} Block", .{s});
        try em.line("OpMemberDecorate %{s} 0 Offset 0", .{s});
    }
    try em.line("OpDecorate %push Block", .{});
    for (0..8) |m| try em.line("OpMemberDecorate %push {d} Offset {d}", .{ m, m * 4 });
    for ([_][]const u8{ "vk", "vq", "vo", "vv" }, 0..) |v, b| {
        try em.line("OpDecorate %{s} DescriptorSet 0", .{v});
        try em.line("OpDecorate %{s} Binding {d}", .{ v, b });
    }

    // --- types ---
    try em.line("%void = OpTypeVoid", .{});
    try em.line("%fnvoid = OpTypeFunction %void", .{});
    try em.line("%u32 = OpTypeInt 32 0", .{});
    try em.line("%f16 = OpTypeFloat 16", .{});
    try em.line("%f32 = OpTypeFloat 32", .{});
    try em.line("%bool = OpTypeBool", .{});
    try em.line("%v3u = OpTypeVector %u32 3", .{});
    try em.line("%ptr_in_v3 = OpTypePointer Input %v3u", .{});
    try em.line("%gid = OpVariable %ptr_in_v3 Input", .{});
    try em.line("%lid = OpVariable %ptr_in_v3 Input", .{});
    try em.line("%arr_f16k = OpTypeRuntimeArray %f16", .{});
    try em.line("%arr_f16q = OpTypeRuntimeArray %f16", .{});
    try em.line("%arr_f32o = OpTypeRuntimeArray %f32", .{});
    try em.line("%arr_f16v = OpTypeRuntimeArray %f16", .{});
    try em.line("%sk = OpTypeStruct %arr_f16k", .{});
    try em.line("%sq = OpTypeStruct %arr_f16q", .{});
    try em.line("%so = OpTypeStruct %arr_f32o", .{});
    try em.line("%sv = OpTypeStruct %arr_f16v", .{});
    try em.line("%ptr_sk = OpTypePointer StorageBuffer %sk", .{});
    try em.line("%ptr_sq = OpTypePointer StorageBuffer %sq", .{});
    try em.line("%ptr_so = OpTypePointer StorageBuffer %so", .{});
    try em.line("%ptr_sv = OpTypePointer StorageBuffer %sv", .{});
    try em.line("%vk = OpVariable %ptr_sk StorageBuffer", .{});
    try em.line("%vq = OpVariable %ptr_sq StorageBuffer", .{});
    try em.line("%vo = OpVariable %ptr_so StorageBuffer", .{});
    try em.line("%vv = OpVariable %ptr_sv StorageBuffer", .{});
    try em.line("%push = OpTypeStruct %u32 %u32 %u32 %u32 %u32 %u32 %u32 %u32", .{});
    try em.line("%ptr_push = OpTypePointer PushConstant %push", .{});
    try em.line("%vpush = OpVariable %ptr_push PushConstant", .{});
    try em.line("%ptr_pc_u32 = OpTypePointer PushConstant %u32", .{});
    try em.line("%ptr_g_f16 = OpTypePointer StorageBuffer %f16", .{});
    try em.line("%ptr_o_f32 = OpTypePointer StorageBuffer %f32", .{});

    // Workgroup slab.
    try em.line("%c_wsh_len = OpConstant %u32 {d}", .{Q_SH + 8192 + @as(u32, if (stage_k) 8192 else 0)});
    try em.line("%t_wsh = OpTypeArray %f16 %c_wsh_len", .{});
    try em.line("%ptr_wg_wsh = OpTypePointer Workgroup %t_wsh", .{});
    try em.line("%vwsh = OpVariable %ptr_wg_wsh Workgroup", .{});
    try em.line("%ptr_wg_f16 = OpTypePointer Workgroup %f16", .{});

    for ([_]struct { []const u8, u32 }{
        .{ "c_u0", 0 },  .{ "c_u1", 1 },  .{ "c_u2", 2 },  .{ "c_u3", 3 },
        .{ "c_u4", 4 },  .{ "c_u5", 5 },  .{ "c_u6", 6 },  .{ "c_u7", 7 },
        .{ "c_u16", 16 }, .{ "c_u32c", 32 }, .{ "c_u64", 64 }, .{ "c_u128", 128 },
        .{ "c_u264", 0x108 }, .{ "c_scope_sub", 3 }, .{ "c_scope_wg", 2 },
    }) |cv| try em.line("%{s} = OpConstant %u32 {d}", .{ cv[0], cv[1] });

    try em.line("%mat_a = OpTypeCooperativeMatrixKHR %f16 %c_scope_sub %c_u16 %c_u16 %c_u0", .{});
    try em.line("%mat_b = OpTypeCooperativeMatrixKHR %f16 %c_scope_sub %c_u16 %c_u16 %c_u1", .{});
    try em.line("%mat_c = OpTypeCooperativeMatrixKHR %f32 %c_scope_sub %c_u16 %c_u16 %c_u2", .{});
    try em.line("%mat_h = OpTypeCooperativeMatrixKHR %f16 %c_scope_sub %c_u16 %c_u16 %c_u2", .{});
    try em.line("%c_f32_0 = OpConstant %f32 0", .{});
    try em.line("%c_f32_1 = OpConstant %f32 1065353216", .{}); // 0x3F800000
    try em.line("%c_f32_ninf = OpConstant %f32 {d}", .{@as(u32, @bitCast(@as(f32, -3.4e38)))});
    try em.line("%c_f32_minf = OpConstant %f32 4286578688", .{}); // 0xFF800000
    try em.line("%c_f16_0 = OpConstant %f16 0", .{});
    try em.line("%c_acc0 = OpConstantComposite %mat_c %c_f32_0", .{});

    // i*16 offsets.
    var c_k16: [8][]const u8 = undefined;
    c_k16[0] = "c_u0";
    c_k16[1] = "c_u16";
    c_k16[2] = "c_u32c";
    for (3..8) |i| {
        try em.line("%c_k16_{d} = OpConstant %u32 {d}", .{ i, i * 16 });
        c_k16[i] = try nm.f("c_k16_{d}", .{i});
    }
    // Per-column s_sh offsets col*128.
    var c_col: [64][]const u8 = undefined;
    c_col[0] = "c_u0";
    c_col[1] = "c_u128";
    for (2..64) |i| {
        try em.line("%c_col_{d} = OpConstant %u32 {d}", .{ i, i * 128 });
        c_col[i] = try nm.f("c_col_{d}", .{i});
    }
    // s_sh tile bases Q_SH + ct*16*128 (alias c_col when Q_SH == 0).
    const c_ssh0 = if (Q_SH == 0) "c_u0" else blk: {
        try em.line("%c_ssh0 = OpConstant %u32 {d}", .{Q_SH});
        break :blk "c_ssh0";
    };
    var c_sct: [4][]const u8 = undefined;
    c_sct[0] = c_ssh0;
    for (1..4) |ct| {
        const val: u32 = Q_SH + @as(u32, @intCast(ct)) * 16 * 128;
        if (Q_SH == 0) {
            c_sct[ct] = c_col[val / 128];
        } else {
            try em.line("%c_sct_{d} = OpConstant %u32 {d}", .{ ct, val });
            c_sct[ct] = try nm.f("c_sct_{d}", .{ct});
        }
    }
    var c_kst: [8][]const u8 = undefined;
    if (stage_k) {
        for (0..8) |ks| {
            try em.line("%c_kst_{d} = OpConstant %u32 {d}", .{ ks, K_SH + @as(u32, @intCast(ks)) * 1024 });
            c_kst[ks] = try nm.f("c_kst_{d}", .{ks});
        }
        try em.line("%c_u63 = OpConstant %u32 63", .{});
    }

    // --- function ---
    try em.line("%main = OpFunction %void None %fnvoid", .{});
    try em.line("%entry = OpLabel", .{});

    const gidv = em.id();
    try em.line("%t{d} = OpLoad %v3u %gid", .{gidv});
    const tile_r = em.id();
    try em.line("%t{d} = OpCompositeExtract %u32 %t{d} 1", .{ tile_r, gidv });
    const zidx = em.id();
    try em.line("%t{d} = OpCompositeExtract %u32 %t{d} 2", .{ zidx, gidv });
    const row0 = em.id();
    try em.line("%t{d} = OpIMul %u32 %t{d} %c_u128", .{ row0, tile_r });

    const lidv = em.id();
    try em.line("%t{d} = OpLoad %v3u %lid", .{lidv});
    const lx = em.id();
    try em.line("%t{d} = OpCompositeExtract %u32 %t{d} 0", .{ lx, lidv });
    const ly = em.id();
    try em.line("%t{d} = OpCompositeExtract %u32 %t{d} 1", .{ ly, lidv });
    const lymul = em.id();
    try em.line("%t{d} = OpIMul %u32 %t{d} %c_u32c", .{ lymul, ly });
    const flat = em.id();
    try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ flat, lymul, lx });

    const pnames = [_][]const u8{ "pqstride", "psstride", "pheadoff", "pgroup", "pvstride", "pmdoff", "pseq", "pmdplane_raw" };
    for (0..8) |m| {
        const pptr = em.id();
        try em.line("%t{d} = OpAccessChain %ptr_pc_u32 %vpush %c_u{d}", .{ pptr, m });
        try em.line("%{s} = OpLoad %u32 %t{d}", .{ pnames[m], pptr });
    }
    // MD plane stride. It is NOT `psstride` in general: this kernel runs
    // RECTANGULAR q x kv (Anima's cross-attention is `seq x 512`), where `psstride`
    // is the *key* padded length while the MD table needs one entry per *query*
    // row. Word 7 carries it, and 0 means "same as psstride" so every
    // pre-existing caller, all of which pass f1 = 0, is unchanged by
    // construction. `buildGemmAttnOut` already had a `pmdplane`; this is its
    // sibling catching up.
    const mdplane = "pmdplane";
    {
        const isz = em.id();
        try em.line("%t{d} = OpIEqual %bool %pmdplane_raw %c_u0", .{isz});
        try em.line("%{s} = OpSelect %u32 %t{d} %psstride %pmdplane_raw", .{ mdplane, isz });
    }

    const head = em.id();
    try em.line("%t{d} = OpIAdd %u32 %pheadoff %t{d}", .{ head, zidx });
    const kvh = em.id();
    try em.line("%t{d} = OpUDiv %u32 %t{d} %pgroup", .{ kvh, head });
    const headmul = em.id();
    try em.line("%t{d} = OpIMul %u32 %t{d} %c_u128", .{ headmul, head });
    const khead = em.id();
    try em.line("%t{d} = OpShiftLeftLogical %u32 %psstride %c_u7", .{khead});
    const kbase = em.id();
    try em.line("%t{d} = OpIMul %u32 %t{d} %t{d}", .{ kbase, kvh, khead });
    const kvmul_v = em.id();
    try em.line("%t{d} = OpIMul %u32 %t{d} %c_u128", .{ kvmul_v, kvh });

    // Per-warp Q row-block bases.
    const ly32 = em.id();
    try em.line("%t{d} = OpIMul %u32 %t{d} %c_u32c", .{ ly32, ly });
    const qrow_g0 = em.id();
    try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ qrow_g0, row0, ly32 });
    var qg_base: [2]u32 = undefined;
    for (0..2) |rw| {
        var grow = qrow_g0;
        if (rw != 0) {
            const g = em.id();
            try em.line("%t{d} = OpIAdd %u32 %t{d} %c_u16", .{ g, qrow_g0 });
            grow = g;
        }
        const gmul = em.id();
        try em.line("%t{d} = OpIMul %u32 %t{d} %pqstride", .{ gmul, grow });
        qg_base[rw] = em.id();
        try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ qg_base[rw], gmul, headmul });
    }
    if (STAGE_Q) {
        for (0..2) |rw| {
            const smul = em.id();
            try em.line("%t{d} = OpIAdd %u32 %t{d} %{s}", .{ smul, ly32, if (rw == 0) "c_u0" else "c_u16" });
            const sbase = em.id();
            try em.line("%t{d} = OpIMul %u32 %t{d} %c_u128", .{ sbase, smul });
            for (0..8) |kt| {
                const goff = em.id();
                try em.line("%t{d} = OpIAdd %u32 %t{d} %{s}", .{ goff, qg_base[rw], c_k16[kt] });
                const gptr = em.id();
                try em.line("%t{d} = OpAccessChain %ptr_g_f16 %vq %c_u0 %t{d}", .{ gptr, goff });
                const mq = em.id();
                try em.line("%t{d} = OpCooperativeMatrixLoadKHR %mat_a %t{d} %c_u0 %pqstride", .{ mq, gptr });
                const soff = em.id();
                try em.line("%t{d} = OpIAdd %u32 %t{d} %{s}", .{ soff, sbase, c_k16[kt] });
                const sptr = em.id();
                try em.line("%t{d} = OpAccessChain %ptr_wg_f16 %vwsh %t{d}", .{ sptr, soff });
                try em.line("OpCooperativeMatrixStoreKHR %t{d} %t{d} %c_u0 %c_u128", .{ sptr, mq });
            }
        }
    }

    // Per-thread row MD index.
    const mdrow = em.id();
    {
        const zr = em.id();
        try em.line("%t{d} = OpIMul %u32 %t{d} %pmdplane", .{ zr, zidx });
        const qr = em.id();
        try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ qr, zr, row0 });
        const qr2 = em.id();
        try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ qr2, qr, flat });
        const dbl = em.id();
        try em.line("%t{d} = OpShiftLeftLogical %u32 %t{d} %c_u1", .{ dbl, qr2 });
        try em.line("%t{d} = OpIAdd %u32 %t{d} %pmdoff", .{ mdrow, dbl });
    }
    var m_hoist: u32 = undefined;
    var invd_hoist: u32 = undefined;
    if (out_phase) {
        const mptr = em.id();
        try em.line("%t{d} = OpAccessChain %ptr_o_f32 %vo %c_u0 %t{d}", .{ mptr, mdrow });
        m_hoist = em.id();
        try em.line("%t{d} = OpLoad %f32 %t{d}", .{ m_hoist, mptr });
        const di = em.id();
        try em.line("%t{d} = OpIAdd %u32 %t{d} %c_u1", .{ di, mdrow });
        const dptr = em.id();
        try em.line("%t{d} = OpAccessChain %ptr_o_f32 %vo %c_u0 %t{d}", .{ dptr, di });
        invd_hoist = em.id();
        try em.line("%t{d} = OpLoad %f32 %t{d}", .{ invd_hoist, dptr });
    }
    const s_thread0 = em.id();
    try em.line("%t{d} = OpIAdd %u32 %{s} %t{d}", .{ s_thread0, c_ssh0, flat });

    var k_inv: u32 = undefined;
    var k_e0: u32 = undefined;
    var c2s: u32 = undefined;
    if (stage_k) {
        const kj = em.id();
        try em.line("%t{d} = OpBitwiseAnd %u32 %t{d} %c_u63", .{ kj, flat });
        const kr0 = em.id();
        try em.line("%t{d} = OpShiftRightLogical %u32 %t{d} %c_u6", .{ kr0, flat });
        const gj = em.id();
        try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ gj, kbase, kj });
        const gr = em.id();
        try em.line("%t{d} = OpIMul %u32 %t{d} %psstride", .{ gr, kr0 });
        k_inv = em.id();
        try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ k_inv, gj, gr });
        k_e0 = em.id();
        try em.line("%t{d} = OpIAdd %u32 %{s} %t{d}", .{ k_e0, c_kst[0], flat });
        c2s = em.id();
        try em.line("%t{d} = OpIAdd %u32 %psstride %psstride", .{c2s});
    }

    // Warp tiling.
    const warp_m = em.id();
    try em.line("%t{d} = OpBitwiseAnd %u32 %t{d} %c_u1", .{ warp_m, ly });
    const warp_n = em.id();
    try em.line("%t{d} = OpShiftRightLogical %u32 %t{d} %c_u1", .{ warp_n, ly });
    const wm64 = em.id();
    try em.line("%t{d} = OpIMul %u32 %t{d} %c_u64", .{ wm64, warp_m });
    const wn64 = em.id();
    try em.line("%t{d} = OpIMul %u32 %t{d} %c_u64", .{ wn64, warp_n });
    var wmr: [4]u32 = undefined;
    wmr[0] = wm64;
    for (1..4) |r| {
        wmr[r] = em.id();
        try em.line("%t{d} = OpIAdd %u32 %t{d} %{s}", .{ wmr[r], wm64, c_k16[r] });
    }
    const vcol_base = em.id();
    try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ vcol_base, kvmul_v, wn64 });

    // Loop-carried back-edge ids.
    const j0n = em.id();
    const mn_next = em.id();
    const dn_next = em.id();
    var acc_next: [4][4]u32 = undefined;
    for (&acc_next) |*row| for (row) |*v| {
        v.* = em.id();
    };

    try em.line("OpBranch %head", .{});
    try em.line("%head = OpLabel", .{});
    const j0v = em.id();
    try em.line("%t{d} = OpPhi %u32 %c_u0 %entry %t{d} %cont", .{ j0v, j0n });
    var m_phi: u32 = undefined;
    var d_phi: u32 = undefined;
    var acc_phi: [4][4]u32 = undefined;
    if (!out_phase) {
        m_phi = em.id();
        try em.line("%t{d} = OpPhi %f32 %c_f32_ninf %entry %t{d} %cont", .{ m_phi, mn_next });
        d_phi = em.id();
        try em.line("%t{d} = OpPhi %f32 %c_f32_0 %entry %t{d} %cont", .{ d_phi, dn_next });
    } else {
        for (&acc_phi, acc_next) |*prow, nrow| {
            for (prow, nrow) |*ap, an| {
                ap.* = em.id();
                try em.line("%t{d} = OpPhi %mat_c %c_acc0 %entry %t{d} %cont", .{ ap.*, an });
            }
        }
    }
    try em.line("OpLoopMerge %merge %cont None", .{});
    try em.line("OpBranch %cond", .{});
    try em.line("%cond = OpLabel", .{});
    const cmp = em.id();
    try em.line("%t{d} = OpULessThan %bool %t{d} %psstride", .{ cmp, j0v });
    try em.line("OpBranchConditional %t{d} %body %merge", .{cmp});

    try em.line("%body = OpLabel", .{});
    try em.line("OpControlBarrier %c_scope_wg %c_scope_wg %c_u264", .{});

    if (stage_k) {
        var g = em.id();
        try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ g, k_inv, j0v });
        var e = k_e0;
        for (0..64) |i| {
            if (i > 0) {
                const gn = em.id();
                try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ gn, g, c2s });
                g = gn;
                const en = em.id();
                try em.line("%t{d} = OpIAdd %u32 %t{d} %c_u128", .{ en, e });
                e = en;
            }
            const gp = em.id();
            try em.line("%t{d} = OpAccessChain %ptr_g_f16 %vk %c_u0 %t{d}", .{ gp, g });
            const hv = em.id();
            try em.line("%t{d} = OpLoad %f16 %t{d}", .{ hv, gp });
            const sp = em.id();
            try em.line("%t{d} = OpAccessChain %ptr_wg_f16 %vwsh %t{d}", .{ sp, e });
            try em.line("OpStore %t{d} %t{d}", .{ sp, hv });
        }
        try em.line("OpControlBarrier %c_scope_wg %c_scope_wg %c_u264", .{});
    }

    // S block.
    for (0..2) |rw| {
        const q_shbase = em.id();
        {
            const qr = em.id();
            try em.line("%t{d} = OpIAdd %u32 %t{d} %{s}", .{ qr, ly32, if (rw == 0) "c_u0" else "c_u16" });
            try em.line("%t{d} = OpIMul %u32 %t{d} %c_u128", .{ q_shbase, qr });
        }
        const s_qoff = em.id();
        try em.line("%t{d} = OpIAdd %u32 %t{d} %{s}", .{ s_qoff, ly32, if (rw == 0) "c_u0" else "c_u16" });
        for (0..4) |ct| {
            var acc: []const u8 = "c_acc0";
            const jg = em.id();
            try em.line("%t{d} = OpIAdd %u32 %t{d} %{s}", .{ jg, j0v, c_k16[ct] });
            for (0..8) |ks| {
                const qoff = em.id();
                if (STAGE_Q) {
                    try em.line("%t{d} = OpIAdd %u32 %t{d} %{s}", .{ qoff, q_shbase, c_k16[ks] });
                } else {
                    try em.line("%t{d} = OpIAdd %u32 %t{d} %{s}", .{ qoff, qg_base[rw], c_k16[ks] });
                }
                const qptr = em.id();
                if (STAGE_Q) {
                    try em.line("%t{d} = OpAccessChain %ptr_wg_f16 %vwsh %t{d}", .{ qptr, qoff });
                } else {
                    try em.line("%t{d} = OpAccessChain %ptr_g_f16 %vq %c_u0 %t{d}", .{ qptr, qoff });
                }
                const ma = em.id();
                if (STAGE_Q) {
                    try em.line("%t{d} = OpCooperativeMatrixLoadKHR %mat_a %t{d} %c_u0 %c_u128", .{ ma, qptr });
                } else {
                    try em.line("%t{d} = OpCooperativeMatrixLoadKHR %mat_a %t{d} %c_u0 %pqstride", .{ ma, qptr });
                }
                var mb: u32 = undefined;
                if (stage_k) {
                    const koff = em.id();
                    try em.line("%t{d} = OpIAdd %u32 %{s} %{s}", .{ koff, c_kst[ks], c_k16[ct] });
                    const kptr = em.id();
                    try em.line("%t{d} = OpAccessChain %ptr_wg_f16 %vwsh %t{d}", .{ kptr, koff });
                    mb = em.id();
                    try em.line("%t{d} = OpCooperativeMatrixLoadKHR %mat_b %t{d} %c_u0 %c_u64", .{ mb, kptr });
                } else {
                    const krow = em.id();
                    try em.line("%t{d} = OpIMul %u32 %{s} %psstride", .{ krow, c_k16[ks] });
                    const koff0 = em.id();
                    try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ koff0, kbase, krow });
                    const koff = em.id();
                    try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ koff, koff0, jg });
                    const kptr = em.id();
                    try em.line("%t{d} = OpAccessChain %ptr_g_f16 %vk %c_u0 %t{d}", .{ kptr, koff });
                    mb = em.id();
                    try em.line("%t{d} = OpCooperativeMatrixLoadKHR %mat_b %t{d} %c_u0 %psstride", .{ mb, kptr });
                }
                const acc_out = em.id();
                try em.line("%t{d} = OpCooperativeMatrixMulAddKHR %mat_c %t{d} %t{d} %{s}", .{ acc_out, ma, mb, acc });
                acc = try nm.f("t{d}", .{acc_out});
            }
            const hacc = em.id();
            try em.line("%t{d} = OpFConvert %mat_h %{s}", .{ hacc, acc });
            const soff = em.id();
            try em.line("%t{d} = OpIAdd %u32 %{s} %t{d}", .{ soff, c_sct[ct], s_qoff });
            const sptr = em.id();
            try em.line("%t{d} = OpAccessChain %ptr_wg_f16 %vwsh %t{d}", .{ sptr, soff });
            try em.line("OpCooperativeMatrixStoreKHR %t{d} %t{d} %c_u1 %c_u128", .{ sptr, hacc }); // ColumnMajor
        }
    }
    try em.line("OpControlBarrier %c_scope_wg %c_scope_wg %c_u264", .{});

    // Validity horizon.
    const over = em.id();
    try em.line("%t{d} = OpULessThan %bool %t{d} %pseq", .{ over, j0v });
    const rem = em.id();
    try em.line("%t{d} = OpISub %u32 %pseq %t{d}", .{ rem, j0v });
    const limit = em.id();
    try em.line("%t{d} = OpSelect %u32 %t{d} %t{d} %c_u0", .{ limit, over, rem });
    const limit128 = em.id();
    try em.line("%t{d} = OpShiftLeftLogical %u32 %t{d} %c_u7", .{ limit128, limit });

    if (!out_phase) {
        var m_cur = m_phi;
        var d_cur = d_phi;
        for (0..64) |col| {
            var eidx = s_thread0;
            if (col > 0) {
                const ei = em.id();
                try em.line("%t{d} = OpIAdd %u32 %t{d} %{s}", .{ ei, s_thread0, c_col[col] });
                eidx = ei;
            }
            const sptr = em.id();
            try em.line("%t{d} = OpAccessChain %ptr_wg_f16 %vwsh %t{d}", .{ sptr, eidx });
            const hval = em.id();
            try em.line("%t{d} = OpLoad %f16 %t{d}", .{ hval, sptr });
            const s32 = em.id();
            try em.line("%t{d} = OpFConvert %f32 %t{d}", .{ s32, hval });
            const valid = em.id();
            try em.line("%t{d} = OpULessThan %bool %{s} %t{d}", .{ valid, c_col[col], limit128 });
            const s_eff = em.id();
            try em.line("%t{d} = OpSelect %f32 %t{d} %t{d} %c_f32_minf", .{ s_eff, valid, s32 });
            const m_new = if (col == 63) mn_next else em.id();
            try em.line("%t{d} = OpExtInst %f32 %glsl 40 %t{d} %t{d}", .{ m_new, m_cur, s_eff }); // FMax
            const dm = em.id();
            try em.line("%t{d} = OpFSub %f32 %t{d} %t{d}", .{ dm, m_cur, m_new });
            const corr = em.id();
            try em.line("%t{d} = OpExtInst %f32 %glsl 27 %t{d}", .{ corr, dm }); // Exp
            const ds = em.id();
            try em.line("%t{d} = OpFSub %f32 %t{d} %t{d}", .{ ds, s_eff, m_new });
            const p = em.id();
            try em.line("%t{d} = OpExtInst %f32 %glsl 27 %t{d}", .{ p, ds });
            const dscaled = em.id();
            try em.line("%t{d} = OpFMul %f32 %t{d} %t{d}", .{ dscaled, d_cur, corr });
            const d_new = if (col == 63) dn_next else em.id();
            try em.line("%t{d} = OpFAdd %f32 %t{d} %t{d}", .{ d_new, dscaled, p });
            m_cur = m_new;
            d_cur = d_new;
        }
    } else {
        for (0..64) |col| {
            var eidx = s_thread0;
            if (col > 0) {
                const ei = em.id();
                try em.line("%t{d} = OpIAdd %u32 %t{d} %{s}", .{ ei, s_thread0, c_col[col] });
                eidx = ei;
            }
            const sptr = em.id();
            try em.line("%t{d} = OpAccessChain %ptr_wg_f16 %vwsh %t{d}", .{ sptr, eidx });
            const hval = em.id();
            try em.line("%t{d} = OpLoad %f16 %t{d}", .{ hval, sptr });
            const s32 = em.id();
            try em.line("%t{d} = OpFConvert %f32 %t{d}", .{ s32, hval });
            const ds = em.id();
            try em.line("%t{d} = OpFSub %f32 %t{d} %t{d}", .{ ds, s32, m_hoist });
            const e = em.id();
            try em.line("%t{d} = OpExtInst %f32 %glsl 27 %t{d}", .{ e, ds });
            const p = em.id();
            try em.line("%t{d} = OpFMul %f32 %t{d} %t{d}", .{ p, e, invd_hoist });
            const valid = em.id();
            try em.line("%t{d} = OpULessThan %bool %{s} %t{d}", .{ valid, c_col[col], limit128 });
            const pm = em.id();
            try em.line("%t{d} = OpSelect %f32 %t{d} %t{d} %c_f32_0", .{ pm, valid, p });
            const hp = em.id();
            try em.line("%t{d} = OpFConvert %f16 %t{d}", .{ hp, pm });
            try em.line("OpStore %t{d} %t{d}", .{ sptr, hp });
        }
        try em.line("OpControlBarrier %c_scope_wg %c_scope_wg %c_u264", .{});

        var acc_cur = acc_phi;
        for (0..4) |kk| {
            var ma: [4]u32 = undefined;
            for (0..4) |r| {
                const aoff = em.id();
                try em.line("%t{d} = OpIAdd %u32 %{s} %t{d}", .{ aoff, c_sct[kk], wmr[r] });
                const aptr = em.id();
                try em.line("%t{d} = OpAccessChain %ptr_wg_f16 %vwsh %t{d}", .{ aptr, aoff });
                ma[r] = em.id();
                try em.line("%t{d} = OpCooperativeMatrixLoadKHR %mat_a %t{d} %c_u1 %c_u128", .{ ma[r], aptr }); // ColMajor
            }
            const jg2 = em.id();
            try em.line("%t{d} = OpIAdd %u32 %t{d} %{s}", .{ jg2, j0v, c_k16[kk] });
            const vrow = em.id();
            try em.line("%t{d} = OpIMul %u32 %t{d} %pvstride", .{ vrow, jg2 });
            const vb0 = em.id();
            try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ vb0, vrow, vcol_base });
            for (0..4) |ct| {
                const voff = em.id();
                try em.line("%t{d} = OpIAdd %u32 %t{d} %{s}", .{ voff, vb0, c_k16[ct] });
                const vptr = em.id();
                try em.line("%t{d} = OpAccessChain %ptr_g_f16 %vv %c_u0 %t{d}", .{ vptr, voff });
                const mb = em.id();
                try em.line("%t{d} = OpCooperativeMatrixLoadKHR %mat_b %t{d} %c_u0 %pvstride", .{ mb, vptr });
                for (0..4) |r| {
                    const acc_out = if (kk == 3) acc_next[r][ct] else em.id();
                    try em.line("%t{d} = OpCooperativeMatrixMulAddKHR %mat_c %t{d} %t{d} %t{d}", .{ acc_out, ma[r], mb, acc_cur[r][ct] });
                    acc_cur[r][ct] = acc_out;
                }
            }
        }
    }
    try em.line("OpBranch %cont", .{});

    try em.line("%cont = OpLabel", .{});
    try em.line("%t{d} = OpIAdd %u32 %t{d} %c_u64", .{ j0n, j0v });
    try em.line("OpBranch %head", .{});

    try em.line("%merge = OpLabel", .{});
    if (!out_phase) {
        const invd = em.id();
        try em.line("%t{d} = OpFDiv %f32 %c_f32_1 %t{d}", .{ invd, d_phi });
        const mptr = em.id();
        try em.line("%t{d} = OpAccessChain %ptr_o_f32 %vo %c_u0 %t{d}", .{ mptr, mdrow });
        try em.line("OpStore %t{d} %t{d}", .{ mptr, m_phi });
        const di = em.id();
        try em.line("%t{d} = OpIAdd %u32 %t{d} %c_u1", .{ di, mdrow });
        const dptr = em.id();
        try em.line("%t{d} = OpAccessChain %ptr_o_f32 %vo %c_u0 %t{d}", .{ dptr, di });
        try em.line("OpStore %t{d} %t{d}", .{ dptr, invd });
    } else {
        for (0..4) |r| {
            const orow = em.id();
            try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ orow, row0, wmr[r] });
            const omul = em.id();
            try em.line("%t{d} = OpIMul %u32 %t{d} %pqstride", .{ omul, orow });
            const ob = em.id();
            try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ ob, omul, headmul });
            const ob2 = em.id();
            try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ ob2, ob, wn64 });
            for (0..4) |ct| {
                const ooff = em.id();
                try em.line("%t{d} = OpIAdd %u32 %t{d} %{s}", .{ ooff, ob2, c_k16[ct] });
                const optr = em.id();
                try em.line("%t{d} = OpAccessChain %ptr_o_f32 %vo %c_u0 %t{d}", .{ optr, ooff });
                try em.line("OpCooperativeMatrixStoreKHR %t{d} %t{d} %c_u0 %pqstride", .{ optr, acc_phi[r][ct] });
            }
        }
    }
    try em.line("OpReturn", .{});
    try em.line("OpFunctionEnd", .{});

    return sasm.assembleChecked(gpa, sasm.version_1_5, t.items);
}

/// Flash pass 1: online {m, 1/d} per q row (see buildFlashAttn).
/// Stage each j-block's K tile in shared for both flash passes (S 16 KB +
/// K 16 KB = 32 KB, 3 wgs/SM vs 6): the experiment that tests whether the
/// flash S-recompute is fragment-load-bound (all four warps consume
/// identical K fragments, so staging removes 4x-redundant global loads).
pub const flash_stage_k = false;

pub fn buildFlashMd(gpa: std.mem.Allocator) ![]align(4) u8 {
    return buildFlashAttn(gpa, false, flash_stage_k);
}

/// Flash pass 2: P@V with S recomputed per block (see buildFlashAttn).
pub fn buildFlashOut(gpa: std.mem.Allocator) ![]align(4) u8 {
    return buildFlashAttn(gpa, true, flash_stage_k);
}

/// Attention P@V GEMM on tensor cores: out[q][head][c] = sum_j P[q,j] *
/// V[j][kv][c] for one batch of heads (gid.z = head-in-batch), where
/// P = exp(S - m[q]) * invd[q] is computed from the raw f32 scores during
/// A staging (GLSL.std.450 Exp) using the per-row max / reciprocal
/// denominator from the two-pass softmax kernels. LocalSize (32,8): each
/// workgroup covers 128 q rows x the full head_dim (128) over 64-deep j
/// slabs staged as f16 in workgroup memory; V tiles are cooperative loads
/// straight from the f16 V buffer (zero-padded rows, so padded-j P values
/// contribute nothing).
///
/// Bindings: 0 = S (f32, [z][*][s_stride]), 1 = V (f16, [seq_pad][kv*128]),
/// 2 = OUT (f32, [q][out_stride]), 3 = MD (f32, [z][mdplane] x {m, 1/d}).
/// Push (EltPush words): u0 = S row stride == j count (seq_pad), u1 = S
/// plane stride, u2 = head_off, u3 = heads-per-kv group, u4 = V row stride
/// (kv_heads*128), u5 = OUT row stride (heads*128), f0 = valid j count
/// (u32 bits), f1 = MD plane stride in rows (u32 bits; the DiT passes
/// seq_pad, wider-head callers batching a head as several 128-column fake
/// heads pass 0 along with u1 = 0 so all fakes share plane 0).
pub fn buildGemmAttnOut(gpa: std.mem.Allocator) ![]align(4) u8 {
    var t: std.ArrayList(u8) = .empty;
    defer t.deinit(gpa);
    var em = Emit{ .w = &t, .gpa = gpa };

    // --- header ---
    try em.line("OpCapability Shader", .{});
    try em.line("OpCapability Float16", .{});
    try em.line("OpCapability VulkanMemoryModel", .{});
    try em.line("OpCapability CooperativeMatrixKHR", .{});
    try em.line("OpExtension \"SPV_KHR_cooperative_matrix\"", .{});
    try em.line("OpExtension \"SPV_KHR_vulkan_memory_model\"", .{});
    try em.line("OpExtension \"SPV_KHR_16bit_storage\"", .{});
    try em.line("%glsl = OpExtInstImport \"GLSL.std.450\"", .{});
    try em.line("OpMemoryModel Logical Vulkan", .{});
    try em.line("OpEntryPoint GLCompute %main \"main\" %gid %lid %vs %vv %vo %vmd %vpush %vpsh", .{});
    try em.line("OpExecutionMode %main LocalSize 32 4 1", .{});

    // --- decorations ---
    try em.line("OpDecorate %gid BuiltIn WorkgroupId", .{});
    try em.line("OpDecorate %lid BuiltIn LocalInvocationId", .{});
    try em.line("OpDecorate %arr_f16 ArrayStride 2", .{});
    try em.line("OpDecorate %arr_ss ArrayStride 4", .{});
    try em.line("OpDecorate %arr_o ArrayStride 4", .{});
    try em.line("OpDecorate %arr_md ArrayStride 4", .{});
    for ([_][]const u8{ "ss", "sv", "so", "smd" }) |s| {
        try em.line("OpDecorate %{s} Block", .{s});
        try em.line("OpMemberDecorate %{s} 0 Offset 0", .{s});
    }
    try em.line("OpDecorate %push Block", .{});
    for (0..8) |m| try em.line("OpMemberDecorate %push {d} Offset {d}", .{ m, m * 4 });
    for ([_][]const u8{ "vs", "vv", "vo", "vmd" }, 0..) |v, b| {
        try em.line("OpDecorate %{s} DescriptorSet 0", .{v});
        try em.line("OpDecorate %{s} Binding {d}", .{ v, b });
    }

    // --- types ---
    try em.line("%void = OpTypeVoid", .{});
    try em.line("%fnvoid = OpTypeFunction %void", .{});
    try em.line("%u32 = OpTypeInt 32 0", .{});
    try em.line("%f16 = OpTypeFloat 16", .{});
    try em.line("%f32 = OpTypeFloat 32", .{});
    try em.line("%bool = OpTypeBool", .{});
    try em.line("%v3u = OpTypeVector %u32 3", .{});
    try em.line("%ptr_in_v3 = OpTypePointer Input %v3u", .{});
    try em.line("%gid = OpVariable %ptr_in_v3 Input", .{});
    try em.line("%lid = OpVariable %ptr_in_v3 Input", .{});
    try em.line("%arr_f16 = OpTypeRuntimeArray %f16", .{});
    try em.line("%arr_ss = OpTypeRuntimeArray %u32", .{}); // S words (f16 pairs)
    try em.line("%arr_o = OpTypeRuntimeArray %f32", .{});
    try em.line("%arr_md = OpTypeRuntimeArray %f32", .{});
    try em.line("%v2f16 = OpTypeVector %f16 2", .{});
    try em.line("%ss = OpTypeStruct %arr_ss", .{});
    try em.line("%sv = OpTypeStruct %arr_f16", .{});
    try em.line("%so = OpTypeStruct %arr_o", .{});
    try em.line("%smd = OpTypeStruct %arr_md", .{});
    try em.line("%ptr_ss = OpTypePointer StorageBuffer %ss", .{});
    try em.line("%ptr_sv = OpTypePointer StorageBuffer %sv", .{});
    try em.line("%ptr_so = OpTypePointer StorageBuffer %so", .{});
    try em.line("%ptr_smd = OpTypePointer StorageBuffer %smd", .{});
    try em.line("%vs = OpVariable %ptr_ss StorageBuffer", .{});
    try em.line("%vv = OpVariable %ptr_sv StorageBuffer", .{});
    try em.line("%vo = OpVariable %ptr_so StorageBuffer", .{});
    try em.line("%vmd = OpVariable %ptr_smd StorageBuffer", .{});
    try em.line("%push = OpTypeStruct %u32 %u32 %u32 %u32 %u32 %u32 %u32 %u32", .{});
    try em.line("%ptr_push = OpTypePointer PushConstant %push", .{});
    try em.line("%vpush = OpVariable %ptr_push PushConstant", .{});
    try em.line("%ptr_pc_u32 = OpTypePointer PushConstant %u32", .{});
    try em.line("%ptr_ss_f32 = OpTypePointer StorageBuffer %u32", .{});
    try em.line("%ptr_sv_f16 = OpTypePointer StorageBuffer %f16", .{});
    try em.line("%ptr_so_f32 = OpTypePointer StorageBuffer %f32", .{});
    try em.line("%ptr_smd_f32 = OpTypePointer StorageBuffer %f32", .{});

    // Workgroup P slab: [128][64] f16.
    try em.line("%c_psh_len = OpConstant %u32 8192", .{});
    try em.line("%t_psh = OpTypeArray %f16 %c_psh_len", .{});
    try em.line("%ptr_wg_psh = OpTypePointer Workgroup %t_psh", .{});
    try em.line("%vpsh = OpVariable %ptr_wg_psh Workgroup", .{});
    try em.line("%ptr_wg_f16 = OpTypePointer Workgroup %f16", .{});

    for ([_]struct { []const u8, u32 }{
        .{ "c_u0", 0 },  .{ "c_u1", 1 },   .{ "c_u2", 2 },     .{ "c_u3", 3 },
        .{ "c_u4", 4 },  .{ "c_u5", 5 },   .{ "c_u6", 6 },     .{ "c_u7", 7 },
        .{ "c_u31", 31 }, .{ "c_u16", 16 }, .{ "c_u32c", 32 }, .{ "c_u63", 63 },
        .{ "c_u64", 64 }, .{ "c_u128", 128 }, .{ "c_u1024", 1024 }, .{ "c_u264", 0x108 },
        .{ "c_scope_sub", 3 }, .{ "c_scope_wg", 2 },
    }) |cv| try em.line("%{s} = OpConstant %u32 {d}", .{ cv[0], cv[1] });

    try em.line("%mat_a = OpTypeCooperativeMatrixKHR %f16 %c_scope_sub %c_u16 %c_u16 %c_u0", .{});
    try em.line("%mat_b = OpTypeCooperativeMatrixKHR %f16 %c_scope_sub %c_u16 %c_u16 %c_u1", .{});
    try em.line("%mat_c = OpTypeCooperativeMatrixKHR %f32 %c_scope_sub %c_u16 %c_u16 %c_u2", .{});
    try em.line("%c_f32_0 = OpConstant %f32 0", .{});
    try em.line("%c_acc0 = OpConstantComposite %mat_c %c_f32_0", .{});

    // c_k16[ks*16], c_col16[nt*16].
    const c_k16 = [_][]const u8{ "c_u0", "c_u16", "c_u32c", "c_k16_3" };
    try em.line("%c_k16_3 = OpConstant %u32 48", .{});
    var c_col16: [8][]const u8 = .{ "c_u0", "c_u16", "c_u32c", "c_k16_3", "c_u64", "", "", "" };
    for (5..8) |nt| {
        try em.line("%c_col16_{d} = OpConstant %u32 {d}", .{ nt, nt * 16 });
    }
    c_col16[5] = "c_col16_5";
    c_col16[6] = "c_col16_6";
    c_col16[7] = "c_col16_7";

    // --- function ---
    try em.line("%main = OpFunction %void None %fnvoid", .{});
    try em.line("%entry = OpLabel", .{});

    const gidv = em.id();
    try em.line("%t{d} = OpLoad %v3u %gid", .{gidv});
    const tile_r = em.id();
    try em.line("%t{d} = OpCompositeExtract %u32 %t{d} 1", .{ tile_r, gidv });
    const zidx = em.id();
    try em.line("%t{d} = OpCompositeExtract %u32 %t{d} 2", .{ zidx, gidv });
    const row0 = em.id();
    try em.line("%t{d} = OpIMul %u32 %t{d} %c_u128", .{ row0, tile_r });

    const lidv = em.id();
    try em.line("%t{d} = OpLoad %v3u %lid", .{lidv});
    const lx = em.id();
    try em.line("%t{d} = OpCompositeExtract %u32 %t{d} 0", .{ lx, lidv });
    const ly = em.id();
    try em.line("%t{d} = OpCompositeExtract %u32 %t{d} 1", .{ ly, lidv });
    const lymul = em.id();
    try em.line("%t{d} = OpIMul %u32 %t{d} %c_u32c", .{ lymul, ly });
    const flat = em.id();
    try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ flat, lymul, lx });

    const pnames = [_][]const u8{ "psstride", "psplane", "pheadoff", "pgroup", "pvstride", "postride", "pseq", "pmdplane" };
    for (0..8) |m| {
        const pptr = em.id();
        try em.line("%t{d} = OpAccessChain %ptr_pc_u32 %vpush %c_u{d}", .{ pptr, m });
        try em.line("%{s} = OpLoad %u32 %t{d}", .{ pnames[m], pptr });
    }

    const head = em.id();
    try em.line("%t{d} = OpIAdd %u32 %pheadoff %t{d}", .{ head, zidx });
    const kvh = em.id();
    try em.line("%t{d} = OpUDiv %u32 %t{d} %pgroup", .{ kvh, head });
    const headmul = em.id();
    try em.line("%t{d} = OpIMul %u32 %t{d} %c_u128", .{ headmul, head });
    const kvmul = em.id();
    try em.line("%t{d} = OpIMul %u32 %t{d} %c_u128", .{ kvmul, kvh });

    // Warp tiling: 2x2 grid of 64x64 tiles.
    const warp_m = em.id();
    try em.line("%t{d} = OpBitwiseAnd %u32 %t{d} %c_u1", .{ warp_m, ly });
    const warp_n = em.id();
    try em.line("%t{d} = OpShiftRightLogical %u32 %t{d} %c_u1", .{ warp_n, ly });
    const wm64 = em.id();
    try em.line("%t{d} = OpIMul %u32 %t{d} %c_u64", .{ wm64, warp_m });
    const row_s = em.id();
    try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ row_s, row0, wm64 });
    const wn64 = em.id();
    try em.line("%t{d} = OpIMul %u32 %t{d} %c_u64", .{ wn64, warp_n });

    // Staging indices, constant across the loop (32 f16-pair words per thread).
    const s_zbase = em.id();
    try em.line("%t{d} = OpIMul %u32 %t{d} %psplane", .{ s_zbase, zidx });
    const md_zrow = em.id();
    try em.line("%t{d} = OpIMul %u32 %t{d} %pmdplane", .{ md_zrow, zidx });
    var srow_t: [32]u32 = undefined;
    var mdi_t: [32]u32 = undefined;
    var jcol_t: [32]u32 = undefined;
    var e_t: [32]u32 = undefined;
    var v_prev: u32 = 0;
    for (0..32) |i| {
        var v = flat;
        if (i > 0) {
            const vn = em.id();
            try em.line("%t{d} = OpIAdd %u32 %t{d} %c_u128", .{ vn, v_prev });
            v = vn;
        }
        v_prev = v;
        e_t[i] = em.id();
        try em.line("%t{d} = OpShiftLeftLogical %u32 %t{d} %c_u1", .{ e_t[i], v });
        const erow = em.id();
        try em.line("%t{d} = OpShiftRightLogical %u32 %t{d} %c_u5", .{ erow, v }); // v / 32
        const vmod = em.id();
        try em.line("%t{d} = OpBitwiseAnd %u32 %t{d} %c_u31", .{ vmod, v });
        jcol_t[i] = em.id();
        try em.line("%t{d} = OpShiftLeftLogical %u32 %t{d} %c_u1", .{ jcol_t[i], vmod }); // * 2
        const qrow = em.id();
        try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ qrow, row0, erow });
        const qmul = em.id();
        try em.line("%t{d} = OpIMul %u32 %t{d} %psstride", .{ qmul, qrow });
        srow_t[i] = em.id();
        try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ srow_t[i], s_zbase, qmul });
        const mdrow = em.id();
        try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ mdrow, md_zrow, qrow });
        mdi_t[i] = em.id();
        try em.line("%t{d} = OpShiftLeftLogical %u32 %t{d} %c_u1", .{ mdi_t[i], mdrow }); // *2
    }

    // Pre-allocated ids for the loop-carried values (phi back-edges).
    const k0n = em.id();
    var acc_next: [4][4]u32 = undefined;
    for (&acc_next) |*row| for (row) |*v| {
        v.* = em.id();
    };

    try em.line("OpBranch %head", .{});
    try em.line("%head = OpLabel", .{});
    const k0v = em.id();
    try em.line("%t{d} = OpPhi %u32 %c_u0 %entry %t{d} %cont", .{ k0v, k0n });
    var acc_phi: [4][4]u32 = undefined;
    for (&acc_phi, acc_next) |*prow, nrow| {
        for (prow, nrow) |*ap, an| {
            ap.* = em.id();
            try em.line("%t{d} = OpPhi %mat_c %c_acc0 %entry %t{d} %cont", .{ ap.*, an });
        }
    }
    try em.line("OpLoopMerge %merge %cont None", .{});
    try em.line("OpBranch %cond", .{});
    try em.line("%cond = OpLabel", .{});
    const cmp = em.id();
    try em.line("%t{d} = OpULessThan %bool %t{d} %psstride", .{ cmp, k0v });
    try em.line("OpBranchConditional %t{d} %body %merge", .{cmp});

    try em.line("%body = OpLabel", .{});
    // Stage P = exp(S - m) * invd into the slab.
    for (0..32) |i| {
        const soff = em.id();
        try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ soff, srow_t[i], k0v });
        const soff2 = em.id();
        try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ soff2, soff, jcol_t[i] });
        const widx = em.id();
        try em.line("%t{d} = OpShiftRightLogical %u32 %t{d} %c_u1", .{ widx, soff2 }); // element -> word
        const sptr = em.id();
        try em.line("%t{d} = OpAccessChain %ptr_ss_f32 %vs %c_u0 %t{d}", .{ sptr, widx });
        const sword = em.id();
        try em.line("%t{d} = OpLoad %u32 %t{d}", .{ sword, sptr });
        const spair = em.id();
        try em.line("%t{d} = OpBitcast %v2f16 %t{d}", .{ spair, sword });
        const mptr = em.id();
        try em.line("%t{d} = OpAccessChain %ptr_smd_f32 %vmd %c_u0 %t{d}", .{ mptr, mdi_t[i] });
        const mval = em.id();
        try em.line("%t{d} = OpLoad %f32 %t{d}", .{ mval, mptr });
        const mdi1 = em.id();
        try em.line("%t{d} = OpIAdd %u32 %t{d} %c_u1", .{ mdi1, mdi_t[i] });
        const dptr = em.id();
        try em.line("%t{d} = OpAccessChain %ptr_smd_f32 %vmd %c_u0 %t{d}", .{ dptr, mdi1 });
        const dval = em.id();
        try em.line("%t{d} = OpLoad %f32 %t{d}", .{ dval, dptr });
        const jj0 = em.id();
        try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ jj0, k0v, jcol_t[i] });
        for (0..2) |half| {
            const hf = em.id();
            try em.line("%t{d} = OpCompositeExtract %f16 %t{d} {d}", .{ hf, spair, half });
            const sval = em.id();
            try em.line("%t{d} = OpFConvert %f32 %t{d}", .{ sval, hf });
            const shifted = em.id();
            try em.line("%t{d} = OpFSub %f32 %t{d} %t{d}", .{ shifted, sval, mval });
            const eval = em.id();
            try em.line("%t{d} = OpExtInst %f32 %glsl 27 %t{d}", .{ eval, shifted }); // Exp
            const pval = em.id();
            try em.line("%t{d} = OpFMul %f32 %t{d} %t{d}", .{ pval, eval, dval });
            var jj = jj0;
            if (half == 1) {
                const j1 = em.id();
                try em.line("%t{d} = OpIAdd %u32 %t{d} %c_u1", .{ j1, jj0 });
                jj = j1;
            }
            const j_ok = em.id();
            try em.line("%t{d} = OpULessThan %bool %t{d} %pseq", .{ j_ok, jj });
            const pclamp = em.id();
            try em.line("%t{d} = OpSelect %f32 %t{d} %t{d} %c_f32_0", .{ pclamp, j_ok, pval });
            const hval = em.id();
            try em.line("%t{d} = OpFConvert %f16 %t{d}", .{ hval, pclamp });
            var eidx = e_t[i];
            if (half == 1) {
                const e1 = em.id();
                try em.line("%t{d} = OpIAdd %u32 %t{d} %c_u1", .{ e1, e_t[i] });
                eidx = e1;
            }
            const pptr = em.id();
            try em.line("%t{d} = OpAccessChain %ptr_wg_f16 %vpsh %t{d}", .{ pptr, eidx });
            try em.line("OpStore %t{d} %t{d}", .{ pptr, hval });
        }
    }
    try em.line("OpControlBarrier %c_scope_wg %c_scope_wg %c_u264", .{});

    // 4 j sub-steps: P tiles from the slab, V tiles from global.
    var acc_cur = acc_phi;
    const a_shbase = em.id();
    try em.line("%t{d} = OpIMul %u32 %t{d} %c_u64", .{ a_shbase, wm64 });
    for (0..4) |ks| {
        var a_off = a_shbase;
        if (ks > 0) {
            const ao = em.id();
            try em.line("%t{d} = OpIAdd %u32 %t{d} %{s}", .{ ao, a_shbase, c_k16[ks] });
            a_off = ao;
        }
        var ma: [4]u32 = undefined;
        var ao_cur = a_off;
        for (0..4) |r| {
            if (r > 0) {
                const a2 = em.id();
                try em.line("%t{d} = OpIAdd %u32 %t{d} %c_u1024", .{ a2, ao_cur });
                ao_cur = a2;
            }
            const aptr = em.id();
            try em.line("%t{d} = OpAccessChain %ptr_wg_f16 %vpsh %t{d}", .{ aptr, ao_cur });
            ma[r] = em.id();
            try em.line("%t{d} = OpCooperativeMatrixLoadKHR %mat_a %t{d} %c_u0 %c_u64", .{ ma[r], aptr });
        }
        const jrow = em.id();
        try em.line("%t{d} = OpIAdd %u32 %t{d} %{s}", .{ jrow, k0v, c_k16[ks] });
        const jmul = em.id();
        try em.line("%t{d} = OpIMul %u32 %t{d} %pvstride", .{ jmul, jrow });
        const vb0 = em.id();
        try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ vb0, jmul, kvmul });
        const vbase = em.id();
        try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ vbase, vb0, wn64 });
        for (0..4) |nt| {
            var v_off = vbase;
            if (nt > 0) {
                const vo = em.id();
                try em.line("%t{d} = OpIAdd %u32 %t{d} %{s}", .{ vo, vbase, c_col16[nt] });
                v_off = vo;
            }
            const vptr = em.id();
            try em.line("%t{d} = OpAccessChain %ptr_sv_f16 %vv %c_u0 %t{d}", .{ vptr, v_off });
            const mb = em.id();
            try em.line("%t{d} = OpCooperativeMatrixLoadKHR %mat_b %t{d} %c_u0 %pvstride", .{ mb, vptr });
            for (0..4) |r| {
                const acc_out = if (ks == 3) acc_next[r][nt] else em.id();
                try em.line("%t{d} = OpCooperativeMatrixMulAddKHR %mat_c %t{d} %t{d} %t{d}", .{ acc_out, ma[r], mb, acc_cur[r][nt] });
                acc_cur[r][nt] = acc_out;
            }
        }
    }
    try em.line("OpControlBarrier %c_scope_wg %c_scope_wg %c_u264", .{});
    try em.line("OpBranch %cont", .{});

    try em.line("%cont = OpLabel", .{});
    try em.line("%t{d} = OpIAdd %u32 %t{d} %c_u64", .{ k0n, k0v });
    try em.line("OpBranch %head", .{});

    // merge: store 4x4 OUT tiles.
    try em.line("%merge = OpLabel", .{});
    const orn16 = em.id();
    try em.line("%t{d} = OpIMul %u32 %c_u16 %postride", .{orn16});
    var o_rowmul = em.id();
    try em.line("%t{d} = OpIMul %u32 %t{d} %postride", .{ o_rowmul, row_s });
    const o_head = em.id();
    try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ o_head, headmul, wn64 });
    for (0..4) |r| {
        if (r > 0) {
            const nx = em.id();
            try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ nx, o_rowmul, orn16 });
            o_rowmul = nx;
        }
        const o_base = em.id();
        try em.line("%t{d} = OpIAdd %u32 %t{d} %t{d}", .{ o_base, o_rowmul, o_head });
        for (0..4) |nt| {
            var ob = o_base;
            if (nt > 0) {
                const oc = em.id();
                try em.line("%t{d} = OpIAdd %u32 %t{d} %{s}", .{ oc, o_base, c_col16[nt] });
                ob = oc;
            }
            const optr = em.id();
            try em.line("%t{d} = OpAccessChain %ptr_so_f32 %vo %c_u0 %t{d}", .{ optr, ob });
            try em.line("OpCooperativeMatrixStoreKHR %t{d} %t{d} %c_u0 %postride", .{ optr, acc_phi[r][nt] });
        }
    }
    try em.line("OpReturn", .{});
    try em.line("OpFunctionEnd", .{});

    return sasm.assembleChecked(gpa, sasm.version_1_5, t.items);
}

// Pins the emitted SPIR-V of every variant `Context.init` builds. The fragment
// shape, tile geometry and staging offsets are threaded through these emitters by
// hand and share constants (a `16` can be a fragment dimension, a load stride or a
// shared-memory column offset), so a change intended to add a new shape can alter
// an existing one without any test noticing. These hashes are what notice.
//
// A hash changes only together with a reason to expect it: pair the update with the
// device-parity command for that kernel, never on its own.
test "coop shader emission is byte-stable" {
    const gpa = std.testing.allocator;
    const Case = struct { name: []const u8, code: []align(4) u8, want: []const u8 };
    var cases: std.ArrayList(Case) = .empty;
    defer {
        for (cases.items) |c| gpa.free(c.code);
        cases.deinit(gpa);
    }

    try cases.append(gpa, .{
        .name = "gemm_shared fp8",
        .code = try buildGemmShared(gpa, false, coop_warps8, coop_acc_h16, false, false, 16, 16, 64, 64, reference_shared, null),
        .want = "bf25971c7003c9d3eaa7894f779982f55bc55750b2a1e353f06809454ca479fa",
    });
    try cases.append(gpa, .{
        .name = "gemm_shared f16w",
        .code = try buildGemmShared(gpa, true, false, false, false, false, 16, 16, 64, 64, reference_shared, null),
        .want = "ae86506e9325941f62d56ddb5808ef8ec2fc538ae48d0117e09d7f752f2ac7b3",
    });
    try cases.append(gpa, .{
        .name = "gemm_shared c16",
        .code = try buildGemmShared(gpa, false, coop_warps8, true, true, false, 16, 16, 64, 64, reference_shared, null),
        .want = "3d97d862ce1defb1c3faa9b8d0d7b44f91a7425101d83f4871c4dc0c3e366ec6",
    });
    try cases.append(gpa, .{
        .name = "gemm_shared bf16w",
        .code = try buildGemmShared(gpa, true, false, false, false, true, 16, 16, 64, 64, reference_shared, null),
        .want = "69a986a00863d6b4ba8cd24d1233f1db87399a9847273863dd4b8079f871fe2d",
    });
    // The 8x8 fragment shape Intel Alchemist advertises. Same warp tile, so this is
    // the same GEMM expressed as 8x8 fragments instead of 4x4; pinned separately
    // because nothing on an NVIDIA or AMD box exercises it.
    try cases.append(gpa, .{
        .name = "gemm_shared f16w 8x8",
        .code = try buildGemmShared(gpa, true, false, false, false, false, 8, 8, 64, 64, reference_shared, null),
        .want = "b5e68d7e09dfb7048f89a1615a99fcf0ea8d79c3fe4fa48075ed001b0085f1e5",
    });
    try cases.append(gpa, .{
        .name = "gemm_shared fp8 8x8",
        .code = try buildGemmShared(gpa, false, coop_warps8, false, false, false, 8, 8, 64, 64, reference_shared, null),
        .want = "a3314b058569ce9e87aa7577c437cb73d5f1e4299fa7cea2675bc19ed4930524",
    });
    // The dense fused GEMM: f32 and 16-bit outputs, both fragment shapes.
    try cases.append(gpa, .{
        .name = "gemm_shared dense bf16",
        .code = try buildGemmShared(gpa, true, false, false, false, true, 16, 16, 64, 64, reference_shared, .{ .out_f32 = true, .dense = true }),
        .want = "1f9c8eb3fdb2df2a06492276ff4030a99cded545af7307fe488df05faf96a8df",
    });
    try cases.append(gpa, .{
        .name = "gemm_shared dense f16 out16 8x8",
        .code = try buildGemmShared(gpa, true, false, false, false, false, 8, 8, 64, 64, reference_shared, .{ .out_f32 = false, .dense = true }),
        .want = "be0736b2847a28c59731698eb9d6c2d2e301a17e3472b98628edc5defb985c21",
    });
    // The 8x8x32 s8 shape Intel Alchemist advertises, at the tiles it can express.
    for ([_]struct { u32, u32, []const u8 }{
        .{ 64, 64, "190f602ee2f52daf990b7573eeaf7bba885573c7253408dce7951ae7ee069a26" },
        .{ 32, 32, "923ca8a5b2639f2b2d78d52aedccd77720aedbfbf2c9610920226a890378ffb6" },
        .{ 16, 16, "136fc65f47b263e11f87d07fe70dd13bb0646d0cac6ddece4a28d339f54df087" },
    }) |wt| {
        try cases.append(gpa, .{
            .name = "gemm_shared_i8 8x8",
            .code = try buildGemmSharedI8(gpa, coop_i8_warps8, true, coop_i8_double_buf, false, 8, 8, 32, wt[0], wt[1]),
            .want = wt[2],
        });
    }
    try cases.append(gpa, .{
        .name = "gemm_i8",
        .code = try buildGemmI8(gpa, i8_mt, i8_nt),
        .want = "6601af7dbe80e69df1cfebf3237bb7f9edc78ee0f6757dd8e95c7b7c52cd5289",
    });
    for ([_]struct { bool, bool, []const u8, []const u8 }{
        .{ false, false, "gemm_shared_i8 raw", "08495ca4b06c5c03ec6c2c920f4e600f925664f908f7b881cadd50a6345aafd3" },
        .{ true, false, "gemm_shared_i8 fused f32", "1922138372063a5582a09245accf438e1830806a63104f325581c08a95da8ddb" },
        .{ true, true, "gemm_shared_i8 fused f16", "3e4f366a09ffdd52596a33a2576a4d7e5c967eed1bf2382f35fe05dc64d59cae" },
    }) |v| {
        try cases.append(gpa, .{
            .name = v[2],
            .code = try buildGemmSharedI8(gpa, coop_i8_warps8, v[0], coop_i8_double_buf, v[1], 16, 16, 32, 64, 64),
            .want = v[3],
        });
    }
    // The 16x16x16 s8 config AMD RDNA2's Windows driver advertises: four 16-deep
    // sub-steps per slab instead of two. Checked against the CPU by `gpu-i8-test` there.
    try cases.append(gpa, .{
        .name = "gemm_shared_i8 k16",
        .code = try buildGemmSharedI8(gpa, coop_i8_warps8, false, coop_i8_double_buf, false, 16, 16, 16, 64, 64),
        .want = "e8f53bfff8025cc450f6d8fdbbfac4eea68ef96ddf116a3b9d48fd952287ac9a",
    });
    for ([_]struct { u32, []const u8, []const u8 }{
        .{ 128, "gemm_scores 128", "758279393deaf4eb95de8069e9cb99864041b2d8015f1b6f46fdd036a9373dfe" },
        .{ 384, "gemm_scores 384", "a6efff371bf582449150b1c5f6f4240668e0e66d4440336c2fc4f07dd929590b" },
        .{ 512, "gemm_scores 512", "2695efd8803612c4e5b3bd94b40d2760a1126e9447ebdeba8188871350d76407" },
    }) |v| {
        try cases.append(gpa, .{
            .name = v[1],
            .code = try buildGemmScores(gpa, v[0], scores_stage_k),
            .want = v[2],
        });
    }
    for ([_]struct { u32, []const u8, []const u8 }{
        .{ 2048, "fused_prep_i8 2048", "35cbcd01d8c68eedf2b00b261e37003f9fc10a72195fd5af3e7ae9ebae42658d" },
        .{ 3072, "fused_prep_i8 3072", "9a8560757a97089620c8d9f9593b4eff079a90d4b84db7bc574dfe7440e164de" },
        .{ 5376, "fused_prep_i8 5376", "17ec2a63a4cea53f9436a2dee8d7a9c5bd4768cf3ba9a4b8afba738929b92b7b" },
        .{ 6144, "fused_prep_i8 6144", "7489da9d856ec7fe5aecc523bcd683d9f8c5673c1b7f4d4880cc6cf4c2bcaf6c" },
        .{ 8192, "fused_prep_i8 8192", "7745e2f172d5c8070d311ff21f5f10f5d6be8278eb2650a31c70ffb96d652f78" },
        .{ 12288, "fused_prep_i8 12288", "eee78cf6a39edc00d9b191c78882a5c1609b52682786d6ddad3b669419cc152b" },
        .{ 16384, "fused_prep_i8 16384", "347c31266473cb48fdc64abc6a0f80065eb4205201bded1c4d5b9361d1c2fccb" },
    }) |v| {
        try cases.append(gpa, .{
            .name = v[1],
            .code = try buildFusedPrepI8(gpa, v[0], 48 * 1024),
            .want = v[2],
        });
    }
    try cases.append(gpa, .{
        .name = "flash_md",
        .code = try buildFlashMd(gpa),
        .want = "e5fc94d24622f2e6ac0413cd8f4af097330d6b903c9f4b8cc39cfd5d784f2631",
    });
    try cases.append(gpa, .{
        .name = "flash_out",
        .code = try buildFlashOut(gpa),
        .want = "d3b1691eaa68ed399f7514094116254fcd2ae484045683f42756a87b8bf88ade",
    });
    try cases.append(gpa, .{
        .name = "gemm_attn_out",
        .code = try buildGemmAttnOut(gpa),
        .want = "2e9f641f1d248d3702d2571c693ee79661f24a17bdef954bcb72c2dd055e9616",
    });

    var changed: usize = 0;
    for (cases.items) |c| {
        var dig: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(c.code, &dig, .{});
        const got = std.fmt.bytesToHex(dig, .lower);
        if (!std.mem.eql(u8, c.want, &got)) {
            changed += 1;
            std.debug.print("coop emission changed: {s} ({d} bytes)\n  want {s}\n  got  {s}\n", .{ c.name, c.code.len, c.want, &got });
        }
    }
    try std.testing.expectEqual(@as(usize, 0), changed);
}

test "every plan fusedPrepPlan offers builds, fits, and covers the row" {
    const gpa = std.testing.allocator;
    for ([_]u64{ 16 * 1024, 32 * 1024, 48 * 1024, 64 * 1024 }) |max_shared| {
        for (1..129) |ng| {
            const cols: u32 = @intCast(ng * 256);
            const plan = fusedPrepPlan(cols, max_shared) orelse continue;
            errdefer std.debug.print("cols {d} max_shared {d}: {any}\n", .{ cols, max_shared, plan });
            try std.testing.expect(plan.ch * plan.nc >= ng);
            try std.testing.expect(plan.padded or plan.ch * plan.nc == ng);
            const code = try buildFusedPrepI8(gpa, cols, max_shared);
            defer gpa.free(code);
            try std.testing.expect(try spv_mod.workgroupBytes(gpa, code) <= max_shared);
        }
    }
    // The widths with no even split that real encoders use.
    for ([_]u32{ 2816, 9728, 25600 }) |cols| try std.testing.expect(fusedPrepPlan(cols, 32 * 1024).?.padded);
}

test "the implicit-GEMM conv assembles at every operand, output and fragment shape" {
    const ta = std.testing.allocator;
    for ([_]bool{ false, true }) |bf| for ([_]bool{ false, true }) |out_f32| for ([_][2]u32{ .{ 16, 16 }, .{ 8, 8 } }) |fr| {
        errdefer std.debug.print("conv coop bf16={} out_f32={} frag={any}\n", .{ bf, out_f32, fr });
        for ([_]u32{ 32, 64 }) |wn| for ([_]bool{ false, true }) |src32| {
            if (src32 and bf) continue;
            const code = try buildGemmShared(ta, true, false, false, false, bf, fr[0], fr[1], 64, wn, reference_shared, .{ .out_f32 = out_f32, .src_f32 = src32 });
            ta.free(code);
        };
    };
}
