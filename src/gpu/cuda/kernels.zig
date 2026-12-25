//! Hand-written / hand-emitted PTX kernels for the CUDA backend, plus the
//! bring-up smoke test. GEMM/prep/attention kernels are added here as Phase 1
//! progresses; each is authored as PTX (validated offline with
//! `ptxas -arch=<-Dcuda-sm>`) and JIT-compiled by the driver at load time.

const std = @import("std");
const cu = @import("cu.zig");
const ctxmod = @import("context.zig");
const elt = @import("elt.zig"); // KvFmt only (elt reaches no further than wnoise/ptx, so no cycle)
const Dt = @import("../kernels/dual_table.zig").Dt;
const Context = ctxmod.Context;

/// Whether an environment variable is set, for the kernel-shape A/B switches. Its own
/// copy rather than the backend's: `backend.zig` imports this file, not the reverse.
fn envSet(name: [*:0]const u8) bool {
    return std.c.getenv(name) != null;
}

/// An integer-valued kernel-shape knob from the environment, or null when unset.
fn envInt(name: [*:0]const u8) ?usize {
    const v = std.c.getenv(name) orelse return null;
    return std.fmt.parseInt(usize, std.mem.span(v), 10) catch null;
}

/// Trivial element-wise `c = a + b` over `n` f32. The toolchain smoke test:
/// validates bindings -> PTX JIT -> launch -> readback end to end. Assembles
/// cleanly under `ptxas`.
pub const vadd_ptx: [:0]const u8 = ptx.preamble ++
    \\
    \\.visible .entry vadd(
    \\    .param .u64 p_a,
    \\    .param .u64 p_b,
    \\    .param .u64 p_c,
    \\    .param .u32 p_n
    \\)
    \\{
    \\    .reg .pred  %p<2>;
    \\    .reg .b32   %r<8>;
    \\    .reg .f32   %f<4>;
    \\    .reg .b64   %rd<11>;
    \\
    \\    ld.param.u64    %rd1, [p_a];
    \\    ld.param.u64    %rd2, [p_b];
    \\    ld.param.u64    %rd3, [p_c];
    \\    ld.param.u32    %r1, [p_n];
    \\    mov.u32         %r2, %ctaid.x;
    \\    mov.u32         %r3, %ntid.x;
    \\    mov.u32         %r4, %tid.x;
    \\    mad.lo.s32      %r5, %r2, %r3, %r4;
    \\    setp.ge.s32     %p1, %r5, %r1;
    \\    @%p1 bra        DONE;
    \\    mul.wide.s32    %rd4, %r5, 4;
    \\    cvta.to.global.u64 %rd5, %rd1;
    \\    add.s64         %rd6, %rd5, %rd4;
    \\    cvta.to.global.u64 %rd7, %rd2;
    \\    add.s64         %rd8, %rd7, %rd4;
    \\    ld.global.f32   %f1, [%rd6];
    \\    ld.global.f32   %f2, [%rd8];
    \\    add.f32         %f3, %f1, %f2;
    \\    cvta.to.global.u64 %rd9, %rd3;
    \\    add.s64         %rd10, %rd9, %rd4;
    \\    st.global.f32   [%rd10], %f3;
    \\DONE:
    \\    ret;
    \\}
;

/// End-to-end bring-up: JIT the vadd PTX, run it on a small vector, and verify
/// the result against a host reference. Returns error.CudaError on any mismatch.
pub fn smokeTest(ctx: *Context) !void {
    var mod = try ctx.loadModule(vadd_ptx);
    defer mod.unload(ctx);
    const f = try mod.getFunction(ctx, "vadd");

    const n: u32 = 4096;
    const a = try std.heap.page_allocator.alloc(f32, n);
    defer std.heap.page_allocator.free(a);
    const b = try std.heap.page_allocator.alloc(f32, n);
    defer std.heap.page_allocator.free(b);
    const c = try std.heap.page_allocator.alloc(f32, n);
    defer std.heap.page_allocator.free(c);
    for (a, 0..) |*v, i| v.* = @floatFromInt(i);
    for (b, 0..) |*v, i| v.* = @floatFromInt(2 * i);

    var da = try ctx.alloc(n * 4);
    defer ctx.free(&da);
    var db = try ctx.alloc(n * 4);
    defer ctx.free(&db);
    var dc = try ctx.alloc(n * 4);
    defer ctx.free(&dc);

    try ctx.upload(da, std.mem.sliceAsBytes(a));
    try ctx.upload(db, std.mem.sliceAsBytes(b));

    var pa = da.ptr;
    var pb = db.ptr;
    var pc = dc.ptr;
    var pn = n;
    var params = [_]?*anyopaque{ @ptrCast(&pa), @ptrCast(&pb), @ptrCast(&pc), @ptrCast(&pn) };

    const block: u32 = 256;
    const grid: u32 = (n + block - 1) / block;
    try ctx.launch(f, .{ grid, 1, 1 }, .{ block, 1, 1 }, 0, &params);
    try ctx.download(dc, std.mem.sliceAsBytes(c));

    for (c, 0..) |v, i| {
        const want: f32 = @floatFromInt(3 * i);
        if (v != want) {
            std.debug.print("vadd mismatch at {d}: got {d} want {d}\n", .{ i, v, want });
            return error.CudaError;
        }
    }
}

// ---------------------------------------------------------------------------
// int8 IMMA GEMM.  C[m][n] (s32) = A(s8)[m][k] @ B(s8)[n][k]^T, i.e.
// C[i][j] = sum_k A[i][k]*B[j][k].  For `mma.row.col` the B operand must be
// col-major K x N, which is exactly the natural row-major weight W[n][k] (k
// contiguous), so NO k-major transpose is needed (unlike the Vulkan coopmat
// path). Both A and B fragments load 4-consecutive-k s8 as a u32 from global.
//
// m16n8k32 s8 fragment layout (verified): groupID = lane>>2, tid = lane&3.
//   A: a0=(row gid, k tid*4+0..3), a1=(row gid+8, same k), a2/a3 = +16 in k.
//   B: b0=(col gid, k tid*4+0..3), b1 = +16 in k.
//   C: c0=(row gid, col tid*2+0), c1=(gid,tid*2+1), c2=(gid+8..), c3=(gid+8..).
// ---------------------------------------------------------------------------

/// v0, correctness reference: one warp per 16x8 output tile, fragments loaded
/// straight from global, s32 accumulate over the full k. Obviously-correct,
/// slow (no reuse). Requires m%16==0, n%8==0, k%32==0. Grid (n/8, m/16), 32 thr.
pub const igemm_v0_ptx: [:0]const u8 = ptx.preamble ++
    \\
    \\.visible .entry igemm_v0(
    \\    .param .u64 p_a,
    \\    .param .u64 p_b,
    \\    .param .u64 p_c,
    \\    .param .u32 p_n,
    \\    .param .u32 p_k
    \\)
    \\{
    \\    .reg .pred %p<2>;
    \\    .reg .b32 %r<40>;
    \\    .reg .b64 %rd<20>;
    \\    .reg .b32 %c<4>;
    \\    ld.param.u64 %rd1, [p_a];
    \\    ld.param.u64 %rd2, [p_b];
    \\    ld.param.u64 %rd3, [p_c];
    \\    ld.param.u32 %r1, [p_n];
    \\    ld.param.u32 %r2, [p_k];
    \\    cvta.to.global.u64 %rd1, %rd1;
    \\    cvta.to.global.u64 %rd2, %rd2;
    \\    cvta.to.global.u64 %rd3, %rd3;
    \\    mov.u32 %r3, %tid.x;
    \\    and.b32 %r3, %r3, 31;
    \\    shr.u32 %r4, %r3, 2;
    \\    and.b32 %r5, %r3, 3;
    \\    mov.u32 %r6, %ctaid.y;
    \\    mov.u32 %r7, %ctaid.x;
    \\    shl.b32 %r8, %r6, 4;
    \\    shl.b32 %r9, %r7, 3;
    \\    add.u32 %r10, %r8, %r4;
    \\    add.u32 %r11, %r10, 8;
    \\    add.u32 %r12, %r9, %r4;
    \\    shl.b32 %r13, %r5, 2;
    \\    mul.wide.u32 %rd4, %r10, %r2;
    \\    add.s64 %rd4, %rd1, %rd4;
    \\    mul.wide.u32 %rd5, %r11, %r2;
    \\    add.s64 %rd5, %rd1, %rd5;
    \\    mul.wide.u32 %rd6, %r12, %r2;
    \\    add.s64 %rd6, %rd2, %rd6;
    \\    mov.u32 %c0, 0;
    \\    mov.u32 %c1, 0;
    \\    mov.u32 %c2, 0;
    \\    mov.u32 %c3, 0;
    \\    mov.u32 %r14, 0;
    \\LOOP:
    \\    setp.ge.u32 %p1, %r14, %r2;
    \\    @%p1 bra ENDLOOP;
    \\    add.u32 %r15, %r14, %r13;
    \\    cvt.u64.u32 %rd7, %r15;
    \\    add.s64 %rd8, %rd4, %rd7;
    \\    ld.global.u32 %r20, [%rd8];
    \\    ld.global.u32 %r22, [%rd8+16];
    \\    add.s64 %rd9, %rd5, %rd7;
    \\    ld.global.u32 %r21, [%rd9];
    \\    ld.global.u32 %r23, [%rd9+16];
    \\    add.s64 %rd10, %rd6, %rd7;
    \\    ld.global.u32 %r24, [%rd10];
    \\    ld.global.u32 %r25, [%rd10+16];
    \\    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32
    \\      {%c0,%c1,%c2,%c3},
    \\      {%r20,%r21,%r22,%r23},
    \\      {%r24,%r25},
    \\      {%c0,%c1,%c2,%c3};
    \\    add.u32 %r14, %r14, 32;
    \\    bra LOOP;
    \\ENDLOOP:
    \\    shl.b32 %r16, %r5, 1;
    \\    add.u32 %r17, %r9, %r16;
    \\    mad.lo.u32 %r18, %r10, %r1, %r17;
    \\    mul.wide.u32 %rd11, %r18, 4;
    \\    add.s64 %rd11, %rd3, %rd11;
    \\    st.global.u32 [%rd11], %c0;
    \\    st.global.u32 [%rd11+4], %c1;
    \\    mad.lo.u32 %r19, %r11, %r1, %r17;
    \\    mul.wide.u32 %rd12, %r19, 4;
    \\    add.s64 %rd12, %rd3, %rd12;
    \\    st.global.u32 [%rd12], %c2;
    \\    st.global.u32 [%rd12+4], %c3;
    \\    ret;
    \\}
;

// ---------------------------------------------------------------------------
// int4 IMMA GEMM (W4A4).  C[m][n] (s32) = A(s4)[m][k] @ B(s4)[n][k]^T.
//
// A and B are nibble-packed: two signed 4-bit values per byte, element 2j in
// the low nibble, 2j+1 in the high (the on-disk convrot weight layout, and the
// same layout opI4Prep writes for activations). k is contiguous, so 8
// consecutive-k s4 values are exactly one u32, loadable straight into an mma
// fragment register, no repack (mirrors the s8 path's 4-consecutive-k u32).
//
// m16n8k64 s4 fragment layout: groupID = lane>>2, tid = lane&3.
//   A: a0=(row gid, k tid*8+0..7), a1=(row gid+8, same k),
//      a2=(row gid, k tid*8+32..39), a3=(row gid+8, k+32).  (8 s4 = 1 u32)
//   B: b0=(col gid, k tid*8+0..7), b1=(col gid, k tid*8+32..39).
//   C: identical to the s8 m16n8k32 case (s32 16x8 tile).
// A/B byte addr of element (row,kk): row*(k/2) + kk/2 ; a u32 at
//   row*(k/2) + tid*4 + k0/2 covers k = k0+tid*8 .. +7. a2/b1 sit +16 bytes.
// ---------------------------------------------------------------------------

/// v0, correctness reference for the s4 tensor-core GEMM: one warp per 16x8
/// output tile, fragments loaded straight from global, s32 accumulate over the
/// full k. Slow (no reuse) but obviously correct. Requires m%16==0, n%8==0,
/// k%64==0. Grid (n/8, m/16), 32 threads.
pub const i4gemm_v0_ptx: [:0]const u8 = ptx.preamble ++
    \\
    \\.visible .entry i4gemm_v0(
    \\    .param .u64 p_a,
    \\    .param .u64 p_b,
    \\    .param .u64 p_c,
    \\    .param .u32 p_n,
    \\    .param .u32 p_k
    \\)
    \\{
    \\    .reg .pred %p<2>;
    \\    .reg .b32 %r<40>;
    \\    .reg .b64 %rd<20>;
    \\    .reg .b32 %c<4>;
    \\    ld.param.u64 %rd1, [p_a];
    \\    ld.param.u64 %rd2, [p_b];
    \\    ld.param.u64 %rd3, [p_c];
    \\    ld.param.u32 %r1, [p_n];
    \\    ld.param.u32 %r2, [p_k];
    \\    cvta.to.global.u64 %rd1, %rd1;
    \\    cvta.to.global.u64 %rd2, %rd2;
    \\    cvta.to.global.u64 %rd3, %rd3;
    \\    mov.u32 %r3, %tid.x;
    \\    and.b32 %r3, %r3, 31;
    \\    shr.u32 %r4, %r3, 2;          // gid = lane>>2
    \\    and.b32 %r5, %r3, 3;          // tid = lane&3
    \\    mov.u32 %r6, %ctaid.y;
    \\    mov.u32 %r7, %ctaid.x;
    \\    shl.b32 %r8, %r6, 4;          // row0 = ctaid.y*16
    \\    shl.b32 %r9, %r7, 3;          // col0 = ctaid.x*8
    \\    add.u32 %r10, %r8, %r4;       // rowA = row0 + gid
    \\    add.u32 %r11, %r10, 8;        // rowA8
    \\    add.u32 %r12, %r9, %r4;       // colB = col0 + gid
    \\    shr.u32 %r26, %r2, 1;         // khb = k/2 (row stride in bytes)
    \\    shl.b32 %r13, %r5, 2;         // tid*4 (byte offset within row)
    \\    // A row bases: rd4 = A + rowA*khb + tid*4 ; rd5 = A + rowA8*khb + tid*4
    \\    mul.wide.u32 %rd4, %r10, %r26;
    \\    add.s64 %rd4, %rd1, %rd4;
    \\    mul.wide.u32 %rd5, %r11, %r26;
    \\    add.s64 %rd5, %rd1, %rd5;
    \\    // B row base: rd6 = B + colB*khb + tid*4
    \\    mul.wide.u32 %rd6, %r12, %r26;
    \\    add.s64 %rd6, %rd2, %rd6;
    \\    cvt.u64.u32 %rd7, %r13;
    \\    add.s64 %rd4, %rd4, %rd7;
    \\    add.s64 %rd5, %rd5, %rd7;
    \\    add.s64 %rd6, %rd6, %rd7;
    \\    mov.u32 %c0, 0;
    \\    mov.u32 %c1, 0;
    \\    mov.u32 %c2, 0;
    \\    mov.u32 %c3, 0;
    \\    mov.u32 %r14, 0;              // koff (bytes), 0..khb step 32
    \\LOOP:
    \\    setp.ge.u32 %p1, %r14, %r26;
    \\    @%p1 bra ENDLOOP;
    \\    cvt.u64.u32 %rd8, %r14;
    \\    add.s64 %rd9, %rd4, %rd8;
    \\    ld.global.u32 %r20, [%rd9];       // a0 (rowA, k0..)
    \\    ld.global.u32 %r22, [%rd9+16];    // a2 (rowA, k0+32..)
    \\    add.s64 %rd10, %rd5, %rd8;
    \\    ld.global.u32 %r21, [%rd10];      // a1 (rowA8, k0..)
    \\    ld.global.u32 %r23, [%rd10+16];   // a3 (rowA8, k0+32..)
    \\    add.s64 %rd11, %rd6, %rd8;
    \\    ld.global.u32 %r24, [%rd11];      // b0 (colB, k0..)
    \\    ld.global.u32 %r25, [%rd11+16];   // b1 (colB, k0+32..)
    \\    mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32
    \\      {%c0,%c1,%c2,%c3},
    \\      {%r20,%r21,%r22,%r23},
    \\      {%r24,%r25},
    \\      {%c0,%c1,%c2,%c3};
    \\    add.u32 %r14, %r14, 32;
    \\    bra LOOP;
    \\ENDLOOP:
    \\    shl.b32 %r16, %r5, 1;         // tid*2
    \\    add.u32 %r17, %r9, %r16;      // col = col0 + tid*2
    \\    mad.lo.u32 %r18, %r10, %r1, %r17;
    \\    mul.wide.u32 %rd12, %r18, 4;
    \\    add.s64 %rd12, %rd3, %rd12;
    \\    st.global.u32 [%rd12], %c0;
    \\    st.global.u32 [%rd12+4], %c1;
    \\    mad.lo.u32 %r19, %r11, %r1, %r17;
    \\    mul.wide.u32 %rd13, %r19, 4;
    \\    add.s64 %rd13, %rd3, %rd13;
    \\    st.global.u32 [%rd13], %c2;
    \\    st.global.u32 [%rd13+4], %c3;
    \\    ret;
    \\}
;

const ptx = @import("ptx.zig");
const wnoise = @import("wnoise.zig");

/// The one parameter list every MMQ entry declares, so `opMatmulQuantMmq*` can
/// launch any of them with one param array. `p_nsig`/`p_nseq` are the weight-noise
/// sigma and stream index; only some kernels read them (see
/// `Backend.dtypeHonorsWeightNoise`), the rest declare them so the ABI stays one shape.
const mmq_params = "    .param .u64 p_w,\n    .param .u64 p_x,\n    .param .u64 p_y,\n    .param .u32 p_rows,\n    .param .u32 p_cols,\n    .param .u32 p_n,\n    .param .f32 p_scale,\n    .param .f32 p_nsig,\n    .param .u32 p_nseq";
/// The k-quant pipe kernels add a split-K count: grid.z is the K-slice index
/// and each block writes its partial into plane `ctaid.z` of `p_y`.
const mmq_params_split = mmq_params ++ ",\n    .param .u32 p_splits";
const mmq_expert_params = "    .param .u64 p_w,\n    .param .u64 p_x,\n    .param .u64 p_y,\n    .param .u64 p_groups,\n    .param .u32 p_rows,\n    .param .u32 p_cols,\n    .param .u32 p_n,\n    .param .f32 p_scale,\n    .param .f32 p_nsig,\n    .param .u32 p_nseq";

/// v1, shared-memory register-tiled IMMA GEMM. 128x128 block tile, 4 warps
/// (2x2 grid of 64x64 warp tiles), 128 s32 accumulators/thread, K_STEP=64.
/// A/B staged synchronously into 16 KB static shared, fragments loaded with
/// plain `ld.shared.b32`. Requires m%128==0, n%128==0, k%64==0. Grid (n/128,
/// m/128), 128 threads. (cp.async + dynamic shared come in v2.)
///
/// Generated with the PTX emitter, the 32 MMAs/k-step and their fragment loads
/// are unrolled here rather than hand-typed. Caller frees the returned bytes.
pub fn buildIgemmSmem(alloc: std.mem.Allocator) ![:0]u8 {
    const BM = 128;
    const KSTEP = 64;
    const MT = 4; // 16-row m-tiles per warp (WM=64)
    const NT = 8; // 8-col n-tiles per warp (WN=64)
    const KS = KSTEP / 32; // 2 k-substeps of 32
    const BS_BASE = BM * KSTEP; // 8192
    const SH_BYTES = 2 * BM * KSTEP; // 16384

    var b = ptx.Builder.init(alloc);
    defer b.deinit();

    // Accumulators: acc[(mi*NT+nj)*4 + e], all init 0.
    const acc = try b.regs(.b32, MT * NT * 4);
    const af = try b.regs(.b32, MT * 4); // A fragments for current ks
    const bf = try b.regs(.b32, NT * 2); // B fragments for current ks

    // ---- params ----
    const rd_a = try b.reg(.b64);
    const rd_b = try b.reg(.b64);
    const rd_c = try b.reg(.b64);
    const r_n = try b.reg(.b32);
    const r_k = try b.reg(.b32);
    try b.linef("ld.param.u64 {s}, [p_a];", .{rd_a});
    try b.linef("ld.param.u64 {s}, [p_b];", .{rd_b});
    try b.linef("ld.param.u64 {s}, [p_c];", .{rd_c});
    try b.linef("ld.param.u32 {s}, [p_n];", .{r_n});
    try b.linef("ld.param.u32 {s}, [p_k];", .{r_k});
    try b.linef("cvta.to.global.u64 {s}, {s};", .{ rd_a, rd_a });
    try b.linef("cvta.to.global.u64 {s}, {s};", .{ rd_b, rd_b });
    try b.linef("cvta.to.global.u64 {s}, {s};", .{ rd_c, rd_c });

    // ---- thread/warp/tile indices ----
    const r_t = try b.reg(.b32);
    const r_rowq = try b.reg(.b32);
    const r_kq = try b.reg(.b32);
    const r_lane = try b.reg(.b32);
    const r_warp = try b.reg(.b32);
    const r_wm = try b.reg(.b32);
    const r_wn = try b.reg(.b32);
    const r_gid = try b.reg(.b32);
    const r_tf = try b.reg(.b32);
    const r_row0 = try b.reg(.b32);
    const r_col0 = try b.reg(.b32);
    try b.linef("mov.u32 {s}, %tid.x;", .{r_t});
    try b.linef("shr.u32 {s}, {s}, 4;", .{ r_rowq, r_t }); // t>>4 (0..7)
    try b.linef("and.b32 {s}, {s}, 15;", .{ r_kq, r_t }); // t&15
    try b.linef("and.b32 {s}, {s}, 31;", .{ r_lane, r_t });
    try b.linef("shr.u32 {s}, {s}, 5;", .{ r_warp, r_t });
    try b.linef("and.b32 {s}, {s}, 1;", .{ r_wm, r_warp }); // warp_m
    try b.linef("shr.u32 {s}, {s}, 1;", .{ r_wn, r_warp }); // warp_n
    try b.linef("shr.u32 {s}, {s}, 2;", .{ r_gid, r_lane }); // gid
    try b.linef("and.b32 {s}, {s}, 3;", .{ r_tf, r_lane }); // tid_f
    try b.linef("mov.u32 {s}, %ctaid.y;", .{r_row0});
    try b.linef("mov.u32 {s}, %ctaid.x;", .{r_col0});
    try b.linef("shl.b32 {s}, {s}, 7;", .{ r_row0, r_row0 }); // *128
    try b.linef("shl.b32 {s}, {s}, 7;", .{ r_col0, r_col0 });

    // ---- staging base global byte pointers (k0 added in loop) ----
    // A: base_a + (row0 + rowq)*k + kq*4 ; advance +8*k per staging step.
    const r_arow = try b.reg(.b32);
    const rd_tmp = try b.reg(.b64);
    const rd_abase = try b.reg(.b64);
    const rd_bbase = try b.reg(.b64);
    const rd_8k = try b.reg(.b64);
    const r_kq4 = try b.reg(.b32);
    try b.linef("shl.b32 {s}, {s}, 2;", .{ r_kq4, r_kq }); // kq*4
    // rd_8k = 8*k
    try b.linef("mul.wide.u32 {s}, {s}, 8;", .{ rd_8k, r_k });
    // A base
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_arow, r_row0, r_rowq }); // row0+rowq
    try b.linef("mul.wide.u32 {s}, {s}, {s};", .{ rd_tmp, r_arow, r_k }); // (row0+rowq)*k
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd_abase, rd_a, rd_tmp });
    try b.linef("cvt.u64.u32 {s}, {s};", .{ rd_tmp, r_kq4 });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd_abase, rd_abase, rd_tmp }); // + kq*4
    // B base (col0+rowq)*k + kq*4
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_arow, r_col0, r_rowq });
    try b.linef("mul.wide.u32 {s}, {s}, {s};", .{ rd_tmp, r_arow, r_k });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd_bbase, rd_b, rd_tmp });
    try b.linef("cvt.u64.u32 {s}, {s};", .{ rd_tmp, r_kq4 });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd_bbase, rd_bbase, rd_tmp });

    // shared-window base of `smem` (all shared addresses are smem-relative).
    const r_smem = try b.reg(.b32);
    try b.linef("mov.u32 {s}, smem;", .{r_smem});

    // shared store base addresses: smem + As(0) + t*4 ; smem + Bs + t*4
    const r_shA = try b.reg(.b32);
    const r_shB = try b.reg(.b32);
    try b.linef("shl.b32 {s}, {s}, 2;", .{ r_shA, r_t }); // t*4  (As base 0)
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_shA, r_shA, r_smem });
    try b.linef("add.u32 {s}, {s}, {d};", .{ r_shB, r_shA, BS_BASE });

    // shared fragment-load base offsets (bytes):
    //   As_lane = ((warp_m*64 + gid)*16 + tf)*4
    //   Bs_lane = BS_BASE + ((warp_n*64 + gid)*16 + tf)*4
    const r_asl = try b.reg(.b32);
    const r_bsl = try b.reg(.b32);
    const r_tmp = try b.reg(.b32);
    try b.linef("shl.b32 {s}, {s}, 6;", .{ r_tmp, r_wm }); // warp_m*64
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_tmp, r_tmp, r_gid });
    try b.linef("shl.b32 {s}, {s}, 4;", .{ r_tmp, r_tmp }); // *16
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_tmp, r_tmp, r_tf });
    try b.linef("shl.b32 {s}, {s}, 2;", .{ r_asl, r_tmp }); // *4
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_asl, r_asl, r_smem });
    try b.linef("shl.b32 {s}, {s}, 6;", .{ r_tmp, r_wn }); // warp_n*64
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_tmp, r_tmp, r_gid });
    try b.linef("shl.b32 {s}, {s}, 4;", .{ r_tmp, r_tmp });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_tmp, r_tmp, r_tf });
    try b.linef("shl.b32 {s}, {s}, 2;", .{ r_bsl, r_tmp });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_bsl, r_bsl, r_smem });
    try b.linef("add.u32 {s}, {s}, {d};", .{ r_bsl, r_bsl, BS_BASE });

    // init accumulators
    for (acc) |r| try b.linef("mov.u32 {s}, 0;", .{r});

    // ---- k loop ----
    const r_k0 = try b.reg(.b32);
    const rd_ap = try b.reg(.b64);
    const rd_bp = try b.reg(.b64);
    const rd_k0 = try b.reg(.b64);
    const r_tA = try b.reg(.b32);
    const r_tB = try b.reg(.b32);
    const p0 = try b.reg(.pred);
    try b.linef("mov.u32 {s}, 0;", .{r_k0});
    try b.label("LOOP");
    try b.linef("cvt.u64.u32 {s}, {s};", .{ rd_k0, r_k0 });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd_ap, rd_abase, rd_k0 });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd_bp, rd_bbase, rd_k0 });
    // stage 16 quads/thread for A and B
    var i: usize = 0;
    while (i < (BM * KSTEP / 4) / 128) : (i += 1) {
        try b.linef("ld.global.u32 {s}, [{s}];", .{ r_tA, rd_ap });
        try b.linef("st.shared.u32 [{s}+{d}], {s};", .{ r_shA, i * 512, r_tA });
        try b.linef("ld.global.u32 {s}, [{s}];", .{ r_tB, rd_bp });
        try b.linef("st.shared.u32 [{s}+{d}], {s};", .{ r_shB, i * 512, r_tB });
        try b.linef("add.s64 {s}, {s}, {s};", .{ rd_ap, rd_ap, rd_8k });
        try b.linef("add.s64 {s}, {s}, {s};", .{ rd_bp, rd_bp, rd_8k });
    }
    try b.line("bar.sync 0;");
    // compute
    var ks: usize = 0;
    while (ks < KS) : (ks += 1) {
        var mi: usize = 0;
        while (mi < MT) : (mi += 1) {
            const o = (mi * 256 + ks * 8) * 4;
            try b.linef("ld.shared.u32 {s}, [{s}+{d}];", .{ af[mi * 4 + 0], r_asl, o });
            try b.linef("ld.shared.u32 {s}, [{s}+{d}];", .{ af[mi * 4 + 1], r_asl, o + 512 });
            try b.linef("ld.shared.u32 {s}, [{s}+{d}];", .{ af[mi * 4 + 2], r_asl, o + 16 });
            try b.linef("ld.shared.u32 {s}, [{s}+{d}];", .{ af[mi * 4 + 3], r_asl, o + 528 });
        }
        var nj: usize = 0;
        while (nj < NT) : (nj += 1) {
            const o = (nj * 128 + ks * 8) * 4;
            try b.linef("ld.shared.u32 {s}, [{s}+{d}];", .{ bf[nj * 2 + 0], r_bsl, o });
            try b.linef("ld.shared.u32 {s}, [{s}+{d}];", .{ bf[nj * 2 + 1], r_bsl, o + 16 });
        }
        mi = 0;
        while (mi < MT) : (mi += 1) {
            nj = 0;
            while (nj < NT) : (nj += 1) {
                const a = acc[(mi * NT + nj) * 4 ..][0..4];
                try b.linef("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{{s},{s},{s},{s}}}, {{{s},{s},{s},{s}}}, {{{s},{s}}}, {{{s},{s},{s},{s}}};", .{
                    a[0],           a[1],           a[2],           a[3],
                    af[mi * 4 + 0], af[mi * 4 + 1], af[mi * 4 + 2], af[mi * 4 + 3],
                    bf[nj * 2 + 0], bf[nj * 2 + 1], a[0],           a[1],
                    a[2],           a[3],
                });
            }
        }
    }
    try b.line("bar.sync 0;");
    try b.linef("add.u32 {s}, {s}, {d};", .{ r_k0, r_k0, KSTEP });
    try b.linef("setp.lt.u32 {s}, {s}, {s};", .{ p0, r_k0, r_k });
    try b.linef("@{s} bra LOOP;", .{p0});

    // ---- store ----
    // Crow = row0 + warp_m*64 + gid ; Ccol = col0 + warp_n*64 + tf*2
    const r_crow = try b.reg(.b32);
    const r_ccol = try b.reg(.b32);
    const rd_8n4 = try b.reg(.b64);
    try b.linef("shl.b32 {s}, {s}, 6;", .{ r_crow, r_wm });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_crow, r_crow, r_row0 });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_crow, r_crow, r_gid });
    try b.linef("shl.b32 {s}, {s}, 6;", .{ r_ccol, r_wn });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_ccol, r_ccol, r_col0 });
    try b.linef("shl.b32 {s}, {s}, 1;", .{ r_tmp, r_tf }); // tf*2
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_ccol, r_ccol, r_tmp });
    try b.linef("mul.wide.u32 {s}, {s}, 32;", .{ rd_8n4, r_n }); // 8*n*4
    const r_row_mi = try b.reg(.b32);
    const r_idx = try b.reg(.b32);
    const rd_cp = try b.reg(.b64);
    const rd_cp2 = try b.reg(.b64);
    var mi2: usize = 0;
    while (mi2 < MT) : (mi2 += 1) {
        try b.linef("add.u32 {s}, {s}, {d};", .{ r_row_mi, r_crow, mi2 * 16 });
        var nj: usize = 0;
        while (nj < NT) : (nj += 1) {
            const a = acc[(mi2 * NT + nj) * 4 ..][0..4];
            try b.linef("mad.lo.u32 {s}, {s}, {s}, {s};", .{ r_idx, r_row_mi, r_n, r_ccol });
            try b.linef("add.u32 {s}, {s}, {d};", .{ r_idx, r_idx, nj * 8 });
            try b.linef("mul.wide.u32 {s}, {s}, 4;", .{ rd_cp, r_idx });
            try b.linef("add.s64 {s}, {s}, {s};", .{ rd_cp, rd_c, rd_cp });
            try b.linef("st.global.u32 [{s}], {s};", .{ rd_cp, a[0] });
            try b.linef("st.global.u32 [{s}+4], {s};", .{ rd_cp, a[1] });
            try b.linef("add.s64 {s}, {s}, {s};", .{ rd_cp2, rd_cp, rd_8n4 });
            try b.linef("st.global.u32 [{s}], {s};", .{ rd_cp2, a[2] });
            try b.linef("st.global.u32 [{s}+4], {s};", .{ rd_cp2, a[3] });
        }
    }

    const shared_decl = try alloc.print(".shared .align 16 .b8 smem[{d}];", .{SH_BYTES});
    defer alloc.free(shared_decl);
    return b.build(
        "igemm_smem",
        "    .param .u64 p_a,\n    .param .u64 p_b,\n    .param .u64 p_c,\n    .param .u32 p_n,\n    .param .u32 p_k",
        shared_decl,
    );
}

/// One CTA tile of `buildIgemmPipeTiled`: `bm` activation rows by `bn` weight rows,
/// each 64x64 of it one warp's, staged through `stages` shared buffers. The default is
/// the fastest on sm_86 (`i8TileTest` times them all): two blocks per SM, and three
/// stages so a slab's copy lands behind a whole slab of MMAs.
pub const IgemmTile = struct {
    bm: usize = 128,
    bn: usize = 128,
    stages: usize = 3,

    pub fn warps(t: IgemmTile) usize {
        return (t.bm / 64) * (t.bn / 64);
    }

    pub fn threads(t: IgemmTile) usize {
        return 32 * t.warps();
    }

    pub fn sharedBytes(t: IgemmTile, kstep: usize) usize {
        return t.stages * (t.bm + t.bn) * kstep;
    }

    /// Past the 48 KB a kernel may declare statically, the launch passes the shared
    /// size and the function needs `setMaxDynamicShared`.
    pub fn dynamicShared(t: IgemmTile, kstep: usize) bool {
        return t.sharedBytes(kstep) > 48 * 1024;
    }
};

/// The registers `buildConvPipe` stages its A tile with: per staged row its tap
/// origin (`y1`, `x1`) and whether it is in the band (`ok`), and the tap the next slab
/// lies in (`r_dy`, `r_dx`, and `r_cb` bytes into its channels).
const ConvRegs = struct {
    y1: []const []const u8,
    x1: []const []const u8,
    ok: []const []const u8,
    r_m: []const u8,
    r_up: []const u8,
    r_gh: []const u8,
    r_gw: []const u8,
    r_srcw: []const u8,
    r_ci2: []const u8,
    r_cb: []const u8,
    r_dy: []const u8,
    r_dx: []const u8,
    rd_src: []const u8,
    rd_cpos: []const u8,
    r_ty: []const u8,
    r_tx: []const u8,
    r_sz: []const u8,
    rd_tap: []const u8,
    rd_p: []const u8,
    p_v: []const u8,

    fn init(b: *ptx.Builder, rows: usize) !ConvRegs {
        var c: ConvRegs = undefined;
        c.y1 = try b.regs(.b32, rows);
        c.x1 = try b.regs(.b32, rows);
        c.ok = try b.regs(.pred, rows);
        inline for (.{ "r_m", "r_up", "r_gh", "r_gw", "r_srcw", "r_ci2", "r_cb", "r_dy", "r_dx", "r_ty", "r_tx", "r_sz" }) |f| @field(c, f) = try b.reg(.b32);
        inline for (.{ "rd_src", "rd_cpos", "rd_tap", "rd_p" }) |f| @field(c, f) = try b.reg(.b64);
        c.p_v = try b.reg(.pred);
        return c;
    }

    /// One slab's A rows into shared at `r_dst`, then the tap of the slab after it. A
    /// row whose tap is in the padding, or past the band, copies 0 bytes of 16, which
    /// zero-fills, from a source address that is still in bounds.
    fn stageA(c: ConvRegs, b: *ptx.Builder, r_dst: []const u8, rows: usize, stage_stride: usize, kstep: usize) !void {
        try b.linef("cvt.u64.u32 {s}, {s};", .{ c.rd_tap, c.r_cb });
        try b.linef("add.s64 {s}, {s}, {s};", .{ c.rd_tap, c.rd_tap, c.rd_cpos });
        for (0..rows) |j| {
            try b.linef("add.u32 {s}, {s}, {s};", .{ c.r_ty, c.y1[j], c.r_dy });
            try b.linef("add.u32 {s}, {s}, {s};", .{ c.r_tx, c.x1[j], c.r_dx });
            try b.linef("setp.lt.u32 {s}, {s}, {s};", .{ c.p_v, c.r_ty, c.r_gh });
            try b.linef("setp.lt.and.u32 {s}, {s}, {s}, {s};", .{ c.p_v, c.r_tx, c.r_gw, c.p_v });
            try b.linef("and.pred {s}, {s}, {s};", .{ c.p_v, c.p_v, c.ok[j] });
            try b.linef("shr.u32 {s}, {s}, {s};", .{ c.r_ty, c.r_ty, c.r_up });
            try b.linef("shr.u32 {s}, {s}, {s};", .{ c.r_tx, c.r_tx, c.r_up });
            try b.linef("mad.lo.u32 {s}, {s}, {s}, {s};", .{ c.r_ty, c.r_ty, c.r_srcw, c.r_tx });
            try b.linef("mul.wide.u32 {s}, {s}, {s};", .{ c.rd_p, c.r_ty, c.r_ci2 });
            try b.linef("add.s64 {s}, {s}, {s};", .{ c.rd_p, c.rd_p, c.rd_tap });
            try b.linef("add.s64 {s}, {s}, {s};", .{ c.rd_p, c.rd_p, c.rd_src });
            try b.linef("selp.u32 {s}, 16, 0, {s};", .{ c.r_sz, c.p_v });
            try b.linef("@!{s} mov.b64 {s}, {s};", .{ c.p_v, c.rd_p, c.rd_src });
            try b.linef("cp.async.cg.shared.global [{s}+{d}], [{s}], 16, {s};", .{ r_dst, j * stage_stride, c.rd_p, c.r_sz });
        }
        try b.linef("add.u32 {s}, {s}, {d};", .{ c.r_cb, c.r_cb, kstep });
        try b.linef("setp.eq.u32 {s}, {s}, {s};", .{ c.p_v, c.r_cb, c.r_ci2 });
        try b.linef("@{s} mov.u32 {s}, 0;", .{ c.p_v, c.r_cb });
        try b.linef("@{s} add.u32 {s}, {s}, 1;", .{ c.p_v, c.r_dx, c.r_dx });
        try b.linef("setp.eq.u32 {s}, {s}, 3;", .{ c.p_v, c.r_dx });
        try b.linef("@{s} mov.u32 {s}, 0;", .{ c.p_v, c.r_dx });
        try b.linef("@{s} add.u32 {s}, {s}, 1;", .{ c.p_v, c.r_dy, c.r_dy });
    }
};

/// `buildIgemmPipeTiled` at the default tile.
pub fn buildIgemmPipe(alloc: std.mem.Allocator, kstep: usize, fuse: bool, kind: IgemmKind, use_ldmatrix: bool, out: Dt) ![:0]u8 {
    return buildIgemmPipeTiled(alloc, kstep, fuse, kind, use_ldmatrix, out, .{});
}

/// cp.async-pipelined IMMA GEMM: A [m][k] activations against B [n][k] weights, A and
/// B slabs `kstep` deep streamed global->shared through `tile.stages` buffers while
/// the tensor cores work on an earlier one. Launch with grid (n / bn, m / bm) and
/// `tile.threads()` threads, plus `tile.sharedBytes` of dynamic shared when
/// `tile.dynamicShared`. Requires m % bm == 0, n % bn == 0, k % kstep == 0. Entry
/// `igemm_pipe`. A fused build stores `out` for rows below `p_m` only, an unfused one
/// the raw s32 accumulators of every row. A 16-bit kind reads no `p_as`. Every tile sums in the same order, so every
/// tile stores the same bytes.
pub fn buildIgemmPipeTiled(alloc: std.mem.Allocator, kstep: usize, fuse: bool, kind: IgemmKind, use_ldmatrix: bool, out: Dt, tile: IgemmTile) ![:0]u8 {
    return buildPipe(alloc, kstep, fuse, kind, use_ldmatrix, out, tile, false);
}

/// The 16-bit `buildIgemmPipeTiled` as an implicit-GEMM 3x3 convolution: A is never
/// materialized. Row r of a band is output position `p_first + r`, and its k-slab is
/// 32 channels of the one tap the slab lies in, copied straight from the channel-last
/// `p_a` source by `cp.async` with a zero fill where the tap falls in the padding.
/// The tap math is `im2col_sd`'s (`p_stride` 1 or 2, `p_up` 1 for the fused nearest
/// 2x upsample, `p_gh` x `p_gw` the grid the taps pad in). B is the `[co][3][3][ci]`
/// weight. The epilogue is `acc * p_wsc + bias` (the conv passes 1), then `+ p_res[row][col]` when
/// `p_res` is set and `max(0, .)` when `p_relu` is, stored at `out` into rows below
/// `p_m`. Requires ci % 32 == 0 and co % tile.bn == 0; launch as
/// `buildIgemmPipeTiled` with grid (co / bn, ceil(m / bm)).
pub fn buildConvPipe(alloc: std.mem.Allocator, kind: IgemmKind, out: Dt, tile: IgemmTile) ![:0]u8 {
    std.debug.assert(kind == .f16 or kind == .bf16);
    return buildPipe(alloc, 64, true, kind, true, out, tile, true);
}

fn buildPipe(alloc: std.mem.Allocator, kstep: usize, fuse: bool, kind: IgemmKind, use_ldmatrix: bool, out: Dt, tile: IgemmTile, conv: bool) ![:0]u8 {
    std.debug.assert(out == .f32 or fuse);
    std.debug.assert(!kind.float() or fuse);
    std.debug.assert(!conv or kind.bits() == 16);
    const bits = kind.bits();
    const ob: usize = if (fuse) out.bytes() else 4;
    // s8: one m16n8k32 per 32-byte substep (32 k). s4: one m16n8k64 per 32-byte
    // substep (64 k). Staging/tile math is byte-based and identical; only the
    // mma opcode and the global row byte-stride (k vs k/2) differ.
    const mma_op = switch (kind) {
        .s8 => "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32",
        .s4 => "mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32",
        .e4m3 => "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32",
        .nvf4 => "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3",
        .f16 => "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32",
        .bf16 => "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32",
    };
    const scaled = kind == .nvf4;
    const MT = 4;
    const NT = 8;
    const WM = tile.bm / 64;
    const threads = tile.threads();
    const KS = kstep / 32; // k-substeps of 32
    const TA = tile.bm * kstep; // A tile bytes
    const TB = tile.bn * kstep;
    const STAGE = TA + TB;
    const SH_BYTES = tile.sharedBytes(kstep);
    const cpr = kstep / 16; // 16B chunks per row
    const rps = threads / cpr; // rows one staging step covers
    const cpt_a = tile.bm / rps; // 16B cp.async ops per thread per A tile
    const cpt_b = tile.bn / rps;
    const stage_stride = rps * kstep; // dst byte advance per staging step
    // The ldmatrix swizzle keys on row & 7 and must survive the staging advance.
    if (tile.bm % 64 != 0 or tile.bn % 64 != 0 or tile.bm > 256 or tile.bn > 256) return error.UnsupportedTile;
    if (!std.math.isPowerOfTwo(WM) or tile.bm % rps != 0 or tile.bn % rps != 0 or rps % 8 != 0) return error.UnsupportedTile;
    if (tile.stages < 2 or tile.stages > 4) return error.UnsupportedTile;
    if (KS < 2) return error.UnsupportedTile;

    var b = ptx.Builder.init(alloc);
    defer b.deinit();
    var tuning_buf: [32]u8 = undefined;
    b.tuning = try std.fmt.bufPrint(&tuning_buf, ".maxntid {d}, 1, 1", .{threads});

    const acc = try b.regs(.b32, MT * NT * 4);
    // Two fragment sets: k-group g+1 loads while g's MMAs run.
    const afs = [2][]const []const u8{ try b.regs(.b32, MT * 4), try b.regs(.b32, MT * 4) };
    const bfs = [2][]const []const u8{ try b.regs(.b32, NT * 2), try b.regs(.b32, NT * 2) };
    // nvf4's block scales, one word per fragment row, loaded with the fragments.
    const no_regs = &[_][]const u8{};
    const sfas = if (scaled) [2][]const []const u8{ try b.regs(.b32, MT), try b.regs(.b32, MT) } else .{ no_regs, no_regs };
    const sfbs = if (scaled) [2][]const []const u8{ try b.regs(.b32, NT), try b.regs(.b32, NT) } else .{ no_regs, no_regs };

    const rd_a = try b.reg(.b64);
    const rd_b = try b.reg(.b64);
    const rd_c = try b.reg(.b64);
    const r_n = try b.reg(.b32);
    const r_k = try b.reg(.b32);
    const rd_as = try b.reg(.b64);
    const rd_ws = try b.reg(.b64);
    const rd_bias = try b.reg(.b64);
    const p_bias = try b.reg(.pred);
    try b.linef("ld.param.u64 {s}, [p_a];", .{rd_a});
    try b.linef("ld.param.u64 {s}, [p_b];", .{rd_b});
    try b.linef("ld.param.u64 {s}, [p_c];", .{rd_c});
    try b.linef("ld.param.u32 {s}, [p_n];", .{r_n});
    try b.linef("ld.param.u32 {s}, [p_k];", .{r_k});
    // r_k is used only as the global row byte-stride and the slab count divisor.
    // s4 packs two elements per byte, so the byte stride is k/2; a 16-bit one is 2k.
    if (bits == 4) try b.linef("shr.u32 {s}, {s}, 1;", .{ r_k, r_k });
    if (bits == 16) try b.linef("shl.b32 {s}, {s}, 1;", .{ r_k, r_k });
    if (fuse) {
        try b.linef("ld.param.u64 {s}, [p_as];", .{rd_as});
        try b.linef("ld.param.u64 {s}, [p_ws];", .{rd_ws});
        try b.linef("cvta.to.global.u64 {s}, {s};", .{ rd_as, rd_as });
        try b.linef("cvta.to.global.u64 {s}, {s};", .{ rd_ws, rd_ws });
        // A null bias adds nothing; the adds are predicated so -0 stays -0.
        try b.linef("ld.param.u64 {s}, [p_bias];", .{rd_bias});
        try b.linef("setp.ne.u64 {s}, {s}, 0;", .{ p_bias, rd_bias });
        try b.linef("cvta.to.global.u64 {s}, {s};", .{ rd_bias, rd_bias });
    }
    try b.linef("cvta.to.global.u64 {s}, {s};", .{ rd_a, rd_a });
    try b.linef("cvta.to.global.u64 {s}, {s};", .{ rd_b, rd_b });
    try b.linef("cvta.to.global.u64 {s}, {s};", .{ rd_c, rd_c });

    const r_t = try b.reg(.b32);
    const r_srow = try b.reg(.b32);
    const r_cpos = try b.reg(.b32);
    const r_lane = try b.reg(.b32);
    const r_warp = try b.reg(.b32);
    const r_wm = try b.reg(.b32);
    const r_wn = try b.reg(.b32);
    const r_gid = try b.reg(.b32);
    const r_tf = try b.reg(.b32);
    const r_row0 = try b.reg(.b32);
    const r_col0 = try b.reg(.b32);
    try b.linef("mov.u32 {s}, %tid.x;", .{r_t});
    try b.linef("div.u32 {s}, {s}, {d};", .{ r_srow, r_t, cpr });
    try b.linef("rem.u32 {s}, {s}, {d};", .{ r_cpos, r_t, cpr });
    try b.linef("shl.b32 {s}, {s}, 4;", .{ r_cpos, r_cpos });
    try b.linef("and.b32 {s}, {s}, 31;", .{ r_lane, r_t });
    try b.linef("shr.u32 {s}, {s}, 5;", .{ r_warp, r_t });
    try b.linef("and.b32 {s}, {s}, {d};", .{ r_wm, r_warp, WM - 1 });
    try b.linef("shr.u32 {s}, {s}, {d};", .{ r_wn, r_warp, std.math.log2_int(usize, WM) });
    try b.linef("shr.u32 {s}, {s}, 2;", .{ r_gid, r_lane });
    try b.linef("and.b32 {s}, {s}, 3;", .{ r_tf, r_lane });
    try groupedTile(&b, r_row0, r_col0);
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_row0, r_row0, tile.bm });
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_col0, r_col0, tile.bn });

    // nvf4: this thread's first scale word on each side, and the stride of one k64 step.
    // A thread supplies row gid + 8*(tf&1) of an A fragment and column gid of a B one;
    // the other fragments' words sit at immediate offsets from these.
    const rd_sa = if (scaled) try b.reg(.b64) else "";
    const rd_sb = if (scaled) try b.reg(.b64) else "";
    const rd_sa_step = if (scaled) try b.reg(.b64) else "";
    const rd_sb_step = if (scaled) try b.reg(.b64) else "";
    if (scaled) {
        const t = try b.regs(.b32, 2);
        const rd_t = try b.reg(.b64);
        try b.linef("ld.param.u64 {s}, [p_sa];", .{rd_sa});
        try b.linef("ld.param.u64 {s}, [p_sb];", .{rd_sb});
        try b.linef("cvta.to.global.u64 {s}, {s};", .{ rd_sa, rd_sa });
        try b.linef("cvta.to.global.u64 {s}, {s};", .{ rd_sb, rd_sb });
        try b.linef("and.b32 {s}, {s}, 1;", .{ t[0], r_tf });
        try b.linef("shl.b32 {s}, {s}, 3;", .{ t[0], t[0] });
        try b.linef("add.u32 {s}, {s}, {s};", .{ t[0], t[0], r_gid });
        try b.linef("shl.b32 {s}, {s}, 6;", .{ t[1], r_wm });
        try b.linef("add.u32 {s}, {s}, {s};", .{ t[0], t[0], t[1] });
        try b.linef("add.u32 {s}, {s}, {s};", .{ t[0], t[0], r_row0 });
        try b.linef("mul.wide.u32 {s}, {s}, 4;", .{ rd_t, t[0] });
        try b.linef("add.s64 {s}, {s}, {s};", .{ rd_sa, rd_sa, rd_t });
        try b.linef("shl.b32 {s}, {s}, 6;", .{ t[0], r_wn });
        try b.linef("add.u32 {s}, {s}, {s};", .{ t[0], t[0], r_gid });
        try b.linef("add.u32 {s}, {s}, {s};", .{ t[0], t[0], r_col0 });
        try b.linef("mul.wide.u32 {s}, {s}, 4;", .{ rd_t, t[0] });
        try b.linef("add.s64 {s}, {s}, {s};", .{ rd_sb, rd_sb, rd_t });
        // A's word rows are the padded activation rows, the whole grid's M extent.
        try b.linef("mov.u32 {s}, %nctaid.y;", .{t[0]});
        try b.linef("mul.wide.u32 {s}, {s}, {d};", .{ rd_sa_step, t[0], tile.bm * 4 });
        try b.linef("mul.wide.u32 {s}, {s}, 4;", .{ rd_sb_step, r_n });
    }

    const r_smem = try b.reg(.b32);
    try b.linef("mov.u32 {s}, smem;", .{r_smem});

    // conv: each staged row's tap origin, `oy * stride - 1` and `ox * stride - 1` (a
    // tap at dy, dx is valid when origin + d is below the grid, unsigned), and whether
    // the row is in the band. The tap a slab lies in advances one slab at a time.
    const cv: ConvRegs = if (conv) try ConvRegs.init(&b, cpt_a) else undefined;
    if (conv) {
        const r_p = try b.reg(.b32);
        const r_oy = try b.reg(.b32);
        const r_first = try b.reg(.b32);
        const r_outw = try b.reg(.b32);
        const r_stride = try b.reg(.b32);
        try b.linef("ld.param.u32 {s}, [p_m];", .{cv.r_m});
        try b.linef("ld.param.u32 {s}, [p_first];", .{r_first});
        try b.linef("ld.param.u32 {s}, [p_outw];", .{r_outw});
        try b.linef("ld.param.u32 {s}, [p_stride];", .{r_stride});
        try b.linef("ld.param.u32 {s}, [p_up];", .{cv.r_up});
        try b.linef("ld.param.u32 {s}, [p_gh];", .{cv.r_gh});
        try b.linef("ld.param.u32 {s}, [p_gw];", .{cv.r_gw});
        try b.linef("ld.param.u32 {s}, [p_srcw];", .{cv.r_srcw});
        try b.linef("ld.param.u32 {s}, [p_ci];", .{cv.r_ci2});
        try b.linef("shl.b32 {s}, {s}, 1;", .{ cv.r_ci2, cv.r_ci2 });
        try b.linef("cvt.u64.u32 {s}, {s};", .{ cv.rd_cpos, r_cpos });
        try b.linef("mov.b64 {s}, {s};", .{ cv.rd_src, rd_a });
        for (0..cpt_a) |j| {
            try b.linef("add.u32 {s}, {s}, {s};", .{ r_p, r_row0, r_srow });
            try b.linef("add.u32 {s}, {s}, {d};", .{ r_p, r_p, j * rps });
            try b.linef("setp.lt.u32 {s}, {s}, {s};", .{ cv.ok[j], r_p, cv.r_m });
            try b.linef("add.u32 {s}, {s}, {s};", .{ r_p, r_p, r_first });
            try b.linef("div.u32 {s}, {s}, {s};", .{ r_oy, r_p, r_outw });
            try b.linef("mul.lo.u32 {s}, {s}, {s};", .{ cv.x1[j], r_oy, r_outw });
            try b.linef("sub.u32 {s}, {s}, {s};", .{ cv.x1[j], r_p, cv.x1[j] });
            try b.linef("mul.lo.u32 {s}, {s}, {s};", .{ cv.x1[j], cv.x1[j], r_stride });
            try b.linef("sub.u32 {s}, {s}, 1;", .{ cv.x1[j], cv.x1[j] });
            try b.linef("mul.lo.u32 {s}, {s}, {s};", .{ cv.y1[j], r_oy, r_stride });
            try b.linef("sub.u32 {s}, {s}, 1;", .{ cv.y1[j], cv.y1[j] });
        }
        try b.linef("mov.u32 {s}, 0;", .{cv.r_cb});
        try b.linef("mov.u32 {s}, 0;", .{cv.r_dy});
        try b.linef("mov.u32 {s}, 0;", .{cv.r_dx});
    }

    // Staging global base pointers (k0 added per slab):
    const r_tmp = try b.reg(.b32);
    const rd_tmp = try b.reg(.b64);
    const rd_astg = try b.reg(.b64);
    const rd_bstg = try b.reg(.b64);
    const rd_rowstep_k = try b.reg(.b64); // rps rows of k bytes per staging step
    try b.linef("mul.wide.u32 {s}, {s}, {d};", .{ rd_rowstep_k, r_k, rps });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_tmp, r_row0, r_srow });
    try b.linef("mul.wide.u32 {s}, {s}, {s};", .{ rd_tmp, r_tmp, r_k });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd_astg, rd_a, rd_tmp });
    try b.linef("cvt.u64.u32 {s}, {s};", .{ rd_tmp, r_cpos });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd_astg, rd_astg, rd_tmp });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_tmp, r_col0, r_srow });
    try b.linef("mul.wide.u32 {s}, {s}, {s};", .{ rd_tmp, r_tmp, r_k });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd_bstg, rd_b, rd_tmp });
    try b.linef("cvt.u64.u32 {s}, {s};", .{ rd_tmp, r_cpos });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd_bstg, rd_bstg, rd_tmp });

    // Staging shared dst offset within a stage's A region: srow*kstep + cpos.
    const r_stdst = try b.reg(.b32);
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_stdst, r_srow, kstep });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_stdst, r_stdst, r_cpos });

    // Fragment-load lane bases (relative to a stage): As lane / Bs lane.
    const r_asl0 = try b.reg(.b32);
    const r_bsl0 = try b.reg(.b32);
    // XOR-swizzle mask for the ldmatrix path (bits [4:6], keyed on row&7). Zero
    // when swizzling is off. Applied identically to the cp.async store offset and
    // the ldmatrix load offset -> pure permutation of shared, so bit-exact, but
    // it makes the 8 rows of each 8x8 tile hit 8 distinct 16B banks (conflict-
    // free) where the plain srow*kstep layout collides every 2 rows.
    const r_lmask = try b.reg(.b32);
    try b.linef("mov.u32 {s}, 0;", .{r_lmask});
    if (!use_ldmatrix) {
        try b.linef("shl.b32 {s}, {s}, 6;", .{ r_tmp, r_wm });
        try b.linef("add.u32 {s}, {s}, {s};", .{ r_tmp, r_tmp, r_gid });
        try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_asl0, r_tmp, kstep });
        try b.linef("shl.b32 {s}, {s}, 2;", .{ r_tmp, r_tf });
        try b.linef("add.u32 {s}, {s}, {s};", .{ r_asl0, r_asl0, r_tmp });
        try b.linef("shl.b32 {s}, {s}, 6;", .{ r_tmp, r_wn });
        try b.linef("add.u32 {s}, {s}, {s};", .{ r_tmp, r_tmp, r_gid });
        try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_bsl0, r_tmp, kstep });
        try b.linef("shl.b32 {s}, {s}, 2;", .{ r_tmp, r_tf });
        try b.linef("add.u32 {s}, {s}, {s};", .{ r_bsl0, r_bsl0, r_tmp });
        try b.linef("add.u32 {s}, {s}, {d};", .{ r_bsl0, r_bsl0, TA });
    } else {
        // ldmatrix.x4 lane bases: each lane supplies the 16B-aligned start of one
        // row of one 8x8 b16 tile. For the m16n8kK A fragment the 32 lanes map to
        // 4 tiles: matrix = lane>>3, row_in_tile = lane&7.
        //   A: row_within = (lane&7) + (matrix&1)*8 ; col_byte = (matrix&2)*8
        //   B (col-major [n][k], ldmatrix.x2): row = lane&7 ; col_byte = (lane&8)<<1
        const r_l8 = try b.reg(.b32);
        const r_mtx = try b.reg(.b32);
        const r_colb = try b.reg(.b32);
        try b.linef("and.b32 {s}, {s}, 7;", .{ r_l8, r_lane });
        try b.linef("shr.u32 {s}, {s}, 3;", .{ r_mtx, r_lane });
        try b.linef("and.b32 {s}, {s}, 1;", .{ r_asl0, r_mtx });
        try b.linef("shl.b32 {s}, {s}, 3;", .{ r_asl0, r_asl0 });
        try b.linef("add.u32 {s}, {s}, {s};", .{ r_asl0, r_asl0, r_l8 }); // row_within
        try b.linef("shl.b32 {s}, {s}, 6;", .{ r_tmp, r_wm }); // wm*64
        try b.linef("add.u32 {s}, {s}, {s};", .{ r_asl0, r_asl0, r_tmp });
        try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_asl0, r_asl0, kstep });
        try b.linef("and.b32 {s}, {s}, 2;", .{ r_colb, r_mtx });
        try b.linef("shl.b32 {s}, {s}, 3;", .{ r_colb, r_colb }); // (matrix&2)*8 -> 0 or 16
        try b.linef("add.u32 {s}, {s}, {s};", .{ r_asl0, r_asl0, r_colb });
        try b.linef("shl.b32 {s}, {s}, 6;", .{ r_tmp, r_wn }); // wn*64
        try b.linef("add.u32 {s}, {s}, {s};", .{ r_tmp, r_tmp, r_l8 });
        try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_bsl0, r_tmp, kstep });
        try b.linef("and.b32 {s}, {s}, 8;", .{ r_colb, r_lane });
        try b.linef("shl.b32 {s}, {s}, 1;", .{ r_colb, r_colb }); // 0 or 16
        try b.linef("add.u32 {s}, {s}, {s};", .{ r_bsl0, r_bsl0, r_colb });
        try b.linef("add.u32 {s}, {s}, {d};", .{ r_bsl0, r_bsl0, TA });
        // Read-side swizzle mask = (row&7)<<4. Every fragment offset is a multiple of
        // 8 rows plus a column below 64 bytes, so (off>>6)&7 == lane&7 and the mask
        // is lane-constant.
        try b.linef("shl.b32 {s}, {s}, 4;", .{ r_lmask, r_l8 });
        // Write-side swizzle: XOR (srow&7)<<4 into the cp.async store offset. The
        // staging advance is a multiple of 8 rows, so one XOR covers every chunk.
        try b.linef("and.b32 {s}, {s}, 7;", .{ r_tmp, r_srow });
        try b.linef("shl.b32 {s}, {s}, 4;", .{ r_tmp, r_tmp });
        try b.linef("xor.b32 {s}, {s}, {s};", .{ r_stdst, r_stdst, r_tmp });
    }

    for (acc) |r| try b.linef("mov.u32 {s}, 0;", .{r});

    const r_i = try b.reg(.b32);
    const r_ls = try b.reg(.b32); // slab index being staged
    const r_nslab = try b.reg(.b32);
    const rd_ap = try b.reg(.b64);
    const rd_bp = try b.reg(.b64);
    const rd_koff = try b.reg(.b64);
    const r_cb = try b.reg(.b32); // stage offset being computed
    const r_lb = try b.reg(.b32); // stage offset being staged
    const r_buf = try b.reg(.b32);
    const r_dst = try b.reg(.b32);
    const r_asl = try b.reg(.b32);
    const r_bsl = try b.reg(.b32);
    const r_lda = try b.reg(.b32); // swizzled ldmatrix address temp
    const p_more = try b.reg(.pred);
    const p_loop = try b.reg(.pred);
    const p_wrap = try b.reg(.pred);

    try b.linef("div.u32 {s}, {s}, {d};", .{ r_nslab, r_k, kstep });

    // Stage slab r_ls into the stage at offset `off` when it exists, then commit a
    // group either way: every iteration commits exactly one, so `wait_group
    // stages-2` always means "the slab about to be computed has landed".
    const Stager = struct {
        fn emit(bb: *ptx.Builder, off: []const u8, skip: []const u8, regs: anytype) !void {
            try bb.linef("setp.lt.u32 {s}, {s}, {s};", .{ regs.p_more, regs.r_ls, regs.r_nslab });
            try bb.linef("@!{s} bra {s};", .{ regs.p_more, skip });
            try bb.linef("mul.wide.u32 {s}, {s}, {d};", .{ regs.rd_koff, regs.r_ls, regs.kstep });
            try bb.linef("add.s64 {s}, {s}, {s};", .{ regs.rd_ap, regs.rd_astg, regs.rd_koff });
            try bb.linef("add.s64 {s}, {s}, {s};", .{ regs.rd_bp, regs.rd_bstg, regs.rd_koff });
            try bb.linef("add.u32 {s}, {s}, {s};", .{ regs.r_dst, regs.r_smem, off });
            try bb.linef("add.u32 {s}, {s}, {s};", .{ regs.r_dst, regs.r_dst, regs.r_stdst });
            if (regs.conv) {
                try regs.cv.stageA(bb, regs.r_dst, regs.cpt_a, regs.stage_stride, regs.kstep);
            } else for (0..regs.cpt_a) |j| {
                try bb.linef("cp.async.cg.shared.global [{s}+{d}], [{s}], 16;", .{ regs.r_dst, j * regs.stage_stride, regs.rd_ap });
                if (j + 1 < regs.cpt_a) try bb.linef("add.s64 {s}, {s}, {s};", .{ regs.rd_ap, regs.rd_ap, regs.rd_rowstep_k });
            }
            try bb.linef("add.u32 {s}, {s}, {d};", .{ regs.r_dst, regs.r_dst, regs.ta });
            for (0..regs.cpt_b) |j| {
                try bb.linef("cp.async.cg.shared.global [{s}+{d}], [{s}], 16;", .{ regs.r_dst, j * regs.stage_stride, regs.rd_bp });
                if (j + 1 < regs.cpt_b) try bb.linef("add.s64 {s}, {s}, {s};", .{ regs.rd_bp, regs.rd_bp, regs.rd_rowstep_k });
            }
            try bb.label(skip);
            try bb.line("cp.async.commit_group;");
        }
    };
    const sregs = .{
        .p_more = p_more,       .r_ls = r_ls,           .r_nslab = r_nslab,     .rd_koff = rd_koff,
        .kstep = kstep,         .rd_ap = rd_ap,         .rd_bp = rd_bp,         .rd_astg = rd_astg,
        .rd_bstg = rd_bstg,     .r_dst = r_dst,         .r_smem = r_smem,       .r_stdst = r_stdst,
        .cpt_a = cpt_a,         .cpt_b = cpt_b,         .stage_stride = stage_stride, .rd_rowstep_k = rd_rowstep_k,
        .ta = TA,
        .conv = conv,                   .cv = cv,
    };

    const Frag = struct {
        /// Load k-group `ks`'s A and B fragments of the stage at `r_base` into set `f`,
        /// and for nvf4 the next k-group's scale words, which is the same k-group since
        /// every call loads the one after the last.
        fn load(bb: *ptx.Builder, a_f: []const []const u8, b_f: []const []const u8, sa_f: []const []const u8, sb_f: []const []const u8, r_base: []const u8, ks: usize, regs: anytype) !void {
            try bb.linef("add.u32 {s}, {s}, {s};", .{ regs.r_asl, r_base, regs.r_asl0 });
            try bb.linef("add.u32 {s}, {s}, {s};", .{ regs.r_bsl, r_base, regs.r_bsl0 });
            for (0..MT) |mi| {
                const o = mi * 16 * regs.kstep + ks * 32;
                if (regs.ldm) {
                    // One warp-cooperative load pulls the whole 16x32 (s8) / 16x64 (s4)
                    // A fragment into the exact {a0,a1,a2,a3} MMA register layout.
                    try bb.linef("add.u32 {s}, {s}, {d};", .{ regs.r_lda, regs.r_asl, o });
                    try bb.linef("xor.b32 {s}, {s}, {s};", .{ regs.r_lda, regs.r_lda, regs.r_lmask });
                    try bb.linef("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{s}, {s}, {s}, {s}}}, [{s}];", .{
                        a_f[mi * 4 + 0], a_f[mi * 4 + 1], a_f[mi * 4 + 2], a_f[mi * 4 + 3], regs.r_lda,
                    });
                } else {
                    try bb.linef("ld.shared.u32 {s}, [{s}+{d}];", .{ a_f[mi * 4 + 0], regs.r_asl, o });
                    try bb.linef("ld.shared.u32 {s}, [{s}+{d}];", .{ a_f[mi * 4 + 1], regs.r_asl, o + 8 * regs.kstep });
                    try bb.linef("ld.shared.u32 {s}, [{s}+{d}];", .{ a_f[mi * 4 + 2], regs.r_asl, o + 16 });
                    try bb.linef("ld.shared.u32 {s}, [{s}+{d}];", .{ a_f[mi * 4 + 3], regs.r_asl, o + 8 * regs.kstep + 16 });
                }
            }
            for (0..NT) |nj| {
                const o = nj * 8 * regs.kstep + ks * 32;
                if (regs.ldm) {
                    try bb.linef("add.u32 {s}, {s}, {d};", .{ regs.r_lda, regs.r_bsl, o });
                    try bb.linef("xor.b32 {s}, {s}, {s};", .{ regs.r_lda, regs.r_lda, regs.r_lmask });
                    try bb.linef("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {{{s}, {s}}}, [{s}];", .{ b_f[nj * 2 + 0], b_f[nj * 2 + 1], regs.r_lda });
                } else {
                    try bb.linef("ld.shared.u32 {s}, [{s}+{d}];", .{ b_f[nj * 2 + 0], regs.r_bsl, o });
                    try bb.linef("ld.shared.u32 {s}, [{s}+{d}];", .{ b_f[nj * 2 + 1], regs.r_bsl, o + 16 });
                }
            }
            if (sa_f.len == 0) return;
            for (sa_f, 0..) |r, mi| try bb.linef("ld.global.u32 {s}, [{s}+{d}];", .{ r, regs.rd_sa, mi * 16 * 4 });
            for (sb_f, 0..) |r, nj| try bb.linef("ld.global.u32 {s}, [{s}+{d}];", .{ r, regs.rd_sb, nj * 8 * 4 });
            try bb.linef("add.s64 {s}, {s}, {s};", .{ regs.rd_sa, regs.rd_sa, regs.rd_sa_step });
            try bb.linef("add.s64 {s}, {s}, {s};", .{ regs.rd_sb, regs.rd_sb, regs.rd_sb_step });
        }

        fn mma(bb: *ptx.Builder, op: []const u8, accs: []const []const u8, a_f: []const []const u8, b_f: []const []const u8, sa_f: []const []const u8, sb_f: []const []const u8) !void {
            for (0..MT) |mi| for (0..NT) |nj| {
                const a = accs[(mi * NT + nj) * 4 ..][0..4];
                // The byte and thread selectors are 0: each word holds this k64 step's
                // four scales in k order, and the layout picks the supplying threads.
                var sbuf: [64]u8 = undefined;
                const scales = if (sa_f.len == 0) "" else try std.fmt.bufPrint(&sbuf, ", {{{s}}}, {{0, 0}}, {{{s}}}, {{0, 0}}", .{ sa_f[mi], sb_f[nj] });
                try bb.linef("{s} {{{s},{s},{s},{s}}}, {{{s},{s},{s},{s}}}, {{{s},{s}}}, {{{s},{s},{s},{s}}}{s};", .{
                    op,              a[0],            a[1],            a[2],            a[3],
                    a_f[mi * 4 + 0], a_f[mi * 4 + 1], a_f[mi * 4 + 2], a_f[mi * 4 + 3], b_f[nj * 2 + 0],
                    b_f[nj * 2 + 1], a[0],            a[1],            a[2],            a[3],
                    scales,
                });
            };
        }
    };
    const fregs = .{
        .r_asl = r_asl, .r_bsl = r_bsl, .r_asl0 = r_asl0, .r_bsl0 = r_bsl0, .r_lda = r_lda,
        .r_lmask = r_lmask, .kstep = kstep, .ldm = use_ldmatrix,
        .rd_sa = rd_sa, .rd_sb = rd_sb, .rd_sa_step = rd_sa_step, .rd_sb_step = rd_sb_step,
    };

    // ---- prologue: slabs 0 .. stages-2 into stages 0 .. stages-2 ----
    for (0..tile.stages - 1) |st| {
        var lbl: [16]u8 = undefined;
        try b.linef("mov.u32 {s}, {d};", .{ r_ls, st });
        try b.linef("mov.u32 {s}, {d};", .{ r_lb, st * STAGE });
        try Stager.emit(&b, r_lb, try std.fmt.bufPrint(&lbl, "PRO{d}", .{st}), sregs);
    }
    try b.linef("mov.u32 {s}, 0;", .{r_cb});
    try b.linef("mov.u32 {s}, {d};", .{ r_lb, (tile.stages - 1) * STAGE });
    try b.linef("mov.u32 {s}, 0;", .{r_i});
    // Slab 0 is in, and its first k-group is in registers before the loop.
    try b.linef("cp.async.wait_group {d};", .{tile.stages - 2});
    try b.line("bar.sync 0;");
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_buf, r_smem, r_cb });
    try Frag.load(&b, afs[0], bfs[0], sfas[0], sfbs[0], r_buf, 0, fregs);

    try b.label("LOOP");
    // Slab i computes from the stage at r_cb while slab i+stages-1 stages into r_lb,
    // the stage every warp finished reading before the last barrier. The barrier sits
    // ahead of the last k-group's MMAs, which cover the wait, and the next slab's first
    // k-group loads straight after it.
    try b.linef("add.u32 {s}, {s}, {d};", .{ r_ls, r_i, tile.stages - 1 });
    try Stager.emit(&b, r_lb, "STAGED", sregs);
    for (0..KS) |ks| {
        const cur = ks % 2;
        const nxt = 1 - cur;
        if (ks + 1 < KS) try Frag.load(&b, afs[nxt], bfs[nxt], sfas[nxt], sfbs[nxt], r_buf, ks + 1, fregs);
        if (ks + 1 == KS) {
            try b.linef("add.u32 {s}, {s}, {s};", .{ r_buf, r_smem, r_cb });
            try Frag.load(&b, afs[nxt], bfs[nxt], sfas[nxt], sfbs[nxt], r_buf, 0, fregs);
        }
        try Frag.mma(&b, mma_op, acc, afs[cur], bfs[cur], sfas[cur], sfbs[cur]);
        if (ks + 2 == KS) {
            // Slab i+1 is visible to every thread, and every warp holds all of slab
            // i's fragments, so the next staging may overwrite its stage.
            try b.linef("cp.async.wait_group {d};", .{tile.stages - 2});
            try b.line("bar.sync 0;");
            inline for (.{ r_cb, r_lb }) |r| {
                try b.linef("add.u32 {s}, {s}, {d};", .{ r, r, STAGE });
                try b.linef("setp.eq.u32 {s}, {s}, {d};", .{ p_wrap, r, SH_BYTES });
                try b.linef("selp.u32 {s}, 0, {s}, {s};", .{ r, r, p_wrap });
            }
        }
    }
    try b.linef("add.u32 {s}, {s}, 1;", .{ r_i, r_i });
    try b.linef("setp.lt.u32 {s}, {s}, {s};", .{ p_loop, r_i, r_nslab });
    try b.linef("@{s} bra LOOP;", .{p_loop});
    try b.line("cp.async.wait_group 0;");

    // ---- store ----
    // Each thread owns rows crow + mi*16 (+8) and column pairs ccol + nj*8.
    const r_crow = try b.reg(.b32);
    const r_ccol = try b.reg(.b32);
    try b.linef("shl.b32 {s}, {s}, 6;", .{ r_crow, r_wm });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_crow, r_crow, r_row0 });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_crow, r_crow, r_gid });
    try b.linef("shl.b32 {s}, {s}, 6;", .{ r_ccol, r_wn });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_ccol, r_ccol, r_col0 });
    try b.linef("shl.b32 {s}, {s}, 1;", .{ r_tmp, r_tf });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_ccol, r_ccol, r_tmp });
    const r_row_mi = try b.reg(.b32);
    const rd_rb = try b.reg(.b64); // row crow + mi*16, column ccol
    const rd_rb8 = try b.reg(.b64); // eight rows below
    // A fused build stores in planes: a tile writes plane col0 / p_split, through
    // p_c, p_c1 or p_c2, with rows p_split wide. The weight scale and bias keep the
    // fused column. A plain call passes p_split = n and one pointer three times.
    const r_ldc = try b.reg(.b32);
    const r_cin = try b.reg(.b32); // ccol within its plane
    if (fuse) {
        const r_plane = try b.reg(.b32);
        const rd_c1 = try b.reg(.b64);
        const p_pl = try b.reg(.pred);
        try b.linef("ld.param.u32 {s}, [p_split];", .{r_ldc});
        try b.linef("div.u32 {s}, {s}, {s};", .{ r_plane, r_col0, r_ldc });
        try b.linef("mul.lo.u32 {s}, {s}, {s};", .{ r_tmp, r_plane, r_ldc });
        try b.linef("sub.u32 {s}, {s}, {s};", .{ r_cin, r_ccol, r_tmp });
        inline for (.{ "p_c1", "p_c2" }, 1..) |name, pl| {
            try b.linef("ld.param.u64 {s}, [{s}];", .{ rd_c1, name });
            try b.linef("cvta.to.global.u64 {s}, {s};", .{ rd_c1, rd_c1 });
            try b.linef("setp.eq.u32 {s}, {s}, {d};", .{ p_pl, r_plane, pl });
            try b.linef("selp.b64 {s}, {s}, {s}, {s};", .{ rd_c, rd_c1, rd_c, p_pl });
        }
    } else {
        try b.linef("mov.u32 {s}, {s};", .{ r_ldc, r_n });
        try b.linef("mov.u32 {s}, {s};", .{ r_cin, r_ccol });
    }
    const rd_8n = try b.reg(.b64);
    try b.linef("mul.wide.u32 {s}, {s}, {d};", .{ rd_8n, r_ldc, 8 * ob });

    // The fused epilogue's per-column operands depend on nj only: load them once.
    const fw = try b.regs(.f32, NT * 2);
    const fb = try b.regs(.f32, NT * 2);
    const has_as = !conv and bits != 16;
    const f_as0 = try b.reg(.f32);
    const f_as8 = try b.reg(.f32);
    const f_y = try b.regs(.f32, 2);
    const r_pk = try b.reg(.b32);
    const r_m = try b.reg(.b32);
    const r_row8 = try b.reg(.b32);
    const p_row0 = try b.reg(.pred);
    const p_row8 = try b.reg(.pred);
    const rd_sc = try b.reg(.b64);
    if (fuse) {
        try b.linef("ld.param.u32 {s}, [p_m];", .{r_m});
        try b.linef("mul.wide.u32 {s}, {s}, 4;", .{ rd_sc, r_ccol });
        try b.linef("add.s64 {s}, {s}, {s};", .{ rd_tmp, rd_bias, rd_sc });
        try b.linef("add.s64 {s}, {s}, {s};", .{ rd_sc, rd_ws, rd_sc });
        // The float kinds take the scalar `p_wsc`, times `p_ws[col]` where that is set.
        const p_ws = try b.reg(.pred);
        const f_ws = try b.regs(.f32, 2);
        const f_wsc = try b.reg(.f32);
        if (kind.float()) {
            const rd_raw = try b.reg(.b64);
            try b.linef("ld.param.f32 {s}, [p_wsc];", .{f_wsc});
            try b.linef("ld.param.u64 {s}, [p_ws];", .{rd_raw});
            try b.linef("setp.ne.u64 {s}, {s}, 0;", .{ p_ws, rd_raw });
        }
        for (0..NT) |nj| {
            const w0, const w1, const b0, const b1 = .{ fw[nj * 2], fw[nj * 2 + 1], fb[nj * 2], fb[nj * 2 + 1] };
            if (kind.float()) {
                try b.linef("mov.f32 {s}, {s};", .{ w0, f_wsc });
                try b.linef("mov.f32 {s}, {s};", .{ w1, f_wsc });
                try b.linef("@{s} ld.global.v2.f32 {{{s}, {s}}}, [{s}+{d}];", .{ p_ws, f_ws[0], f_ws[1], rd_sc, nj * 32 });
                try b.linef("@{s} mul.f32 {s}, {s}, {s};", .{ p_ws, w0, w0, f_ws[0] });
                try b.linef("@{s} mul.f32 {s}, {s}, {s};", .{ p_ws, w1, w1, f_ws[1] });
            } else {
                try b.linef("ld.global.v2.f32 {{{s}, {s}}}, [{s}+{d}];", .{ w0, w1, rd_sc, nj * 32 });
            }
            try b.linef("@{s} ld.global.v2.f32 {{{s}, {s}}}, [{s}+{d}];", .{ p_bias, b0, b1, rd_tmp, nj * 32 });
        }
    }
    // conv: the residual at the store's offset from `p_res`, and the relu switch.
    const rd_res = if (conv) try b.reg(.b64) else "";
    const rd_qb = if (conv) try b.reg(.b64) else "";
    const rd_qb8 = if (conv) try b.reg(.b64) else "";
    const p_res = if (conv) try b.reg(.pred) else "";
    const p_relu = if (conv) try b.reg(.pred) else "";
    const p_q = if (conv) try b.reg(.pred) else "";
    const r_q = if (conv) try b.reg(.b32) else "";
    const f_q = if (conv) try b.regs(.f32, 2) else &[_][]const u8{};
    const h_q = if (conv) try b.regs(.b16, 2) else &[_][]const u8{};
    if (conv) {
        try b.linef("ld.param.u64 {s}, [p_res];", .{rd_res});
        try b.linef("setp.ne.u64 {s}, {s}, 0;", .{ p_res, rd_res });
        try b.linef("cvta.to.global.u64 {s}, {s};", .{ rd_res, rd_res });
        try b.linef("ld.param.u32 {s}, [p_relu];", .{r_q});
        try b.linef("setp.ne.u32 {s}, {s}, 0;", .{ p_relu, r_q });
    }
    for (0..MT) |mi2| {
        try b.linef("add.u32 {s}, {s}, {d};", .{ r_row_mi, r_crow, mi2 * 16 });
        try b.linef("mad.lo.u32 {s}, {s}, {s}, {s};", .{ r_tmp, r_row_mi, r_ldc, r_cin });
        try b.linef("mul.wide.u32 {s}, {s}, {d};", .{ rd_rb, r_tmp, ob });
        if (conv) {
            try b.linef("add.s64 {s}, {s}, {s};", .{ rd_qb, rd_res, rd_rb });
            try b.linef("add.s64 {s}, {s}, {s};", .{ rd_qb8, rd_qb, rd_8n });
        }
        try b.linef("add.s64 {s}, {s}, {s};", .{ rd_rb, rd_c, rd_rb });
        try b.linef("add.s64 {s}, {s}, {s};", .{ rd_rb8, rd_rb, rd_8n });
        if (fuse) {
            // act_scale[row_mi] and act_scale[row_mi+8]; a conv and a 16-bit GEMM have none.
            if (has_as) {
                try b.linef("mul.wide.u32 {s}, {s}, 4;", .{ rd_sc, r_row_mi });
                try b.linef("add.s64 {s}, {s}, {s};", .{ rd_sc, rd_as, rd_sc });
                try b.linef("ld.global.f32 {s}, [{s}];", .{ f_as0, rd_sc });
                try b.linef("ld.global.f32 {s}, [{s}+32];", .{ f_as8, rd_sc });
            }
            try b.linef("add.u32 {s}, {s}, 8;", .{ r_row8, r_row_mi });
            try b.linef("setp.lt.u32 {s}, {s}, {s};", .{ p_row0, r_row_mi, r_m });
            try b.linef("setp.lt.u32 {s}, {s}, {s};", .{ p_row8, r_row8, r_m });
        }
        for (0..NT) |nj| {
            const a = acc[(mi2 * NT + nj) * 4 ..][0..4];
            const off = nj * 8 * ob;
            if (!fuse) {
                try b.linef("st.global.v2.u32 [{s}+{d}], {{{s}, {s}}};", .{ rd_rb, off, a[0], a[1] });
                try b.linef("st.global.v2.u32 [{s}+{d}], {{{s}, {s}}};", .{ rd_rb8, off, a[2], a[3] });
                continue;
            }
            // y = f32(acc) * act_scale[row] * weight_scale[col] (+ bias), two columns a store
            const pairs = [2]struct { acc: [2][]const u8, as: []const u8, at: []const u8, res: []const u8, row: []const u8 }{
                .{ .acc = .{ a[0], a[1] }, .as = f_as0, .at = rd_rb, .res = rd_qb, .row = p_row0 },
                .{ .acc = .{ a[2], a[3] }, .as = f_as8, .at = rd_rb8, .res = rd_qb8, .row = p_row8 },
            };
            for (pairs) |pr| {
                for (0..2) |c| {
                    const fy = f_y[c];
                    if (kind.float())
                        try b.linef("mov.b32 {s}, {s};", .{ fy, pr.acc[c] })
                    else
                        try b.linef("cvt.rn.f32.s32 {s}, {s};", .{ fy, pr.acc[c] });
                    if (has_as) try b.linef("mul.f32 {s}, {s}, {s};", .{ fy, fy, pr.as });
                    try b.linef("mul.f32 {s}, {s}, {s};", .{ fy, fy, fw[nj * 2 + c] });
                    try b.linef("@{s} add.rn.f32 {s}, {s}, {s};", .{ p_bias, fy, fy, fb[nj * 2 + c] });
                }
                if (conv) {
                    try b.linef("and.pred {s}, {s}, {s};", .{ p_q, p_res, pr.row });
                    switch (out) {
                        .f32 => try b.linef("@{s} ld.global.v2.f32 {{{s}, {s}}}, [{s}+{d}];", .{ p_q, f_q[0], f_q[1], pr.res, off }),
                        .f16 => {
                            try b.linef("@{s} ld.global.b32 {s}, [{s}+{d}];", .{ p_q, r_q, pr.res, off });
                            try b.linef("mov.b32 {{{s}, {s}}}, {s};", .{ h_q[0], h_q[1], r_q });
                            for (0..2) |c| try b.linef("cvt.f32.f16 {s}, {s};", .{ f_q[c], h_q[c] });
                        },
                        .bf16 => {
                            try b.linef("@{s} ld.global.b32 {s}, [{s}+{d}];", .{ p_q, r_q, pr.res, off });
                            try b.linef("shl.b32 {s}, {s}, 16;", .{ f_q[0], r_q });
                            try b.linef("and.b32 {s}, {s}, 0xffff0000;", .{ f_q[1], r_q });
                        },
                    }
                    for (0..2) |c| {
                        try b.linef("@{s} add.rn.f32 {s}, {s}, {s};", .{ p_q, f_y[c], f_y[c], f_q[c] });
                        try b.linef("@{s} max.f32 {s}, {s}, 0f00000000;", .{ p_relu, f_y[c], f_y[c] });
                    }
                }
                if (out == .f32) {
                    try b.linef("@{s} st.global.v2.f32 [{s}+{d}], {{{s}, {s}}};", .{ pr.row, pr.at, off, f_y[0], f_y[1] });
                } else {
                    try b.linef("cvt.rn.{s}x2.f32 {s}, {s}, {s};", .{ if (out == .bf16) "bf16" else "f16", r_pk, f_y[1], f_y[0] });
                    try b.linef("@{s} st.global.b32 [{s}+{d}], {s};", .{ pr.row, pr.at, off, r_pk });
                }
            }
        }
    }

    const shared_decl = if (tile.dynamicShared(kstep))
        try alloc.dupe(u8, ".extern .shared .align 16 .b8 smem[];")
    else
        try alloc.print(".shared .align 16 .b8 smem[{d}];", .{SH_BYTES});
    defer alloc.free(shared_decl);
    const fused_params = "    .param .u64 p_a,\n    .param .u64 p_b,\n    .param .u64 p_c,\n    .param .u32 p_n,\n    .param .u32 p_k,\n    .param .u64 p_as,\n    .param .u64 p_ws,\n    .param .u64 p_bias,\n    .param .u32 p_m,\n    .param .f32 p_wsc,\n    .param .u64 p_c1,\n    .param .u64 p_c2,\n    .param .u32 p_split";
    const conv_params = ",\n    .param .u32 p_first,\n    .param .u32 p_outw,\n    .param .u32 p_stride,\n    .param .u32 p_up,\n    .param .u32 p_gh,\n    .param .u32 p_gw,\n    .param .u32 p_srcw,\n    .param .u32 p_ci,\n    .param .u64 p_res,\n    .param .u32 p_relu";
    const params = if (scaled)
        fused_params ++ ",\n    .param .u64 p_sa,\n    .param .u64 p_sb"
    else if (conv)
        fused_params ++ conv_params
    else if (fuse)
        fused_params
    else
        "    .param .u64 p_a,\n    .param .u64 p_b,\n    .param .u64 p_c,\n    .param .u32 p_n,\n    .param .u32 p_k";
    if (kind == .e4m3) b.requires(fp8_need);
    if (kind == .nvf4) b.requires(fp4_need);
    return b.build(kind.entry(fuse, conv), params, shared_decl);
}

/// The most M tiles a `groupedTile` group spans.
const tile_group_max = 8;

/// The (M, N) tile of this block for a grid launched as (N tiles, M tiles): blocks
/// are renumbered in dispatch order and walk a group of M tiles fastest, then N, so
/// the blocks resident at once share weight and activation tiles in L2. Taking the
/// tile straight from `ctaid` makes every M band re-read the whole weight. The
/// groups are as even as `tile_group_max` allows: 9 tiles split 5 + 4, where 8 + 1
/// streams the whole weight a second time for one tile's work.
fn groupedTile(b: anytype, r_m: []const u8, r_n: []const u8) !void {
    const t = try b.regs(.b32, 8);
    const bx, const by, const gx, const gy, const pid, const gw, const gsz, const g = .{ t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7] };
    try b.linef("mov.u32 {s}, %ctaid.x;", .{bx});
    try b.linef("mov.u32 {s}, %ctaid.y;", .{by});
    try b.linef("mov.u32 {s}, %nctaid.x;", .{gx});
    try b.linef("mov.u32 {s}, %nctaid.y;", .{gy});
    // g = ceil(gy / ceil(gy / max)), the even group size
    try b.linef("add.u32 {s}, {s}, {d};", .{ g, gy, tile_group_max - 1 });
    try b.linef("div.u32 {s}, {s}, {d};", .{ g, g, tile_group_max });
    try b.linef("add.u32 {s}, {s}, {s};", .{ gsz, gy, g });
    try b.linef("sub.u32 {s}, {s}, 1;", .{ gsz, gsz });
    try b.linef("div.u32 {s}, {s}, {s};", .{ g, gsz, g });
    try b.linef("mad.lo.u32 {s}, {s}, {s}, {s};", .{ pid, by, gx, bx });
    try b.linef("mul.lo.u32 {s}, {s}, {s};", .{ gw, gx, g });
    // by = group index, bx = position inside the group
    try b.linef("div.u32 {s}, {s}, {s};", .{ by, pid, gw });
    try b.linef("rem.u32 {s}, {s}, {s};", .{ bx, pid, gw });
    // first M tile of the group, and how many it really has
    try b.linef("mul.lo.u32 {s}, {s}, {s};", .{ by, by, g });
    try b.linef("sub.u32 {s}, {s}, {s};", .{ gsz, gy, by });
    try b.linef("min.u32 {s}, {s}, {s};", .{ gsz, gsz, g });
    try b.linef("rem.u32 {s}, {s}, {s};", .{ r_m, bx, gsz });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_m, r_m, by });
    try b.linef("div.u32 {s}, {s}, {s};", .{ r_n, bx, gsz });
}

/// How `buildPrep` reads an activation row.
pub const PrepLoad = struct {
    /// 16 bytes a thread, so the row must be 16-byte aligned.
    vec: bool = false,
    /// The row is `silu(x) * up`, `up` a second input (`p_up`) at x's dtype, rounded
    /// to that dtype as the `silu_mul` kernel stores it.
    silu_mul: bool = false,
};

/// `out = silu(g) * u` in the instructions `dual.siluMul` compiles to, rounded to `dt`
/// and widened back, so a prep reading the product gets the bytes it would have read.
fn emitSiluMul(b: *ptx.Builder, out: []const u8, g: []const u8, u: []const u8, dt: Dt, t: []const u8, tw: []const []const u8, th: []const u8) !void {
    try b.linef("mul.rn.f32 {s}, {s}, 0fBFB8AA3B;", .{ t, g });
    try b.linef("ex2.approx.f32 {s}, {s};", .{ t, t });
    try b.linef("add.rn.f32 {s}, {s}, 0f3F800000;", .{ t, t });
    try b.linef("rcp.rn.f32 {s}, {s};", .{ t, t });
    try b.linef("mul.rn.f32 {s}, {s}, {s};", .{ t, g, t });
    try b.linef("mul.rn.f32 {s}, {s}, {s};", .{ out, u, t });
    switch (dt) {
        .f32 => {},
        .f16 => {
            try b.linef("cvt.rn.f16.f32 {s}, {s};", .{ th, out });
            try b.linef("cvt.f32.f16 {s}, {s};", .{ out, th });
        },
        // `dual.bf16Bits`: round to nearest even by integer add, then widen.
        .bf16 => {
            try b.linef("mov.b32 {s}, {s};", .{ tw[0], out });
            try b.linef("shr.u32 {s}, {s}, 16;", .{ tw[1], tw[0] });
            try b.linef("and.b32 {s}, {s}, 1;", .{ tw[1], tw[1] });
            try b.linef("add.u32 {s}, {s}, 32767;", .{ tw[1], tw[1] });
            try b.linef("add.u32 {s}, {s}, {s};", .{ tw[0], tw[0], tw[1] });
            try b.linef("and.b32 {s}, {s}, 0xFFFF0000;", .{ out, tw[0] });
        },
    }
}

/// What `buildPrep` quantizes a row to.
pub const PrepOut = enum {
    s8,
    s4,
    e4m3,

    pub fn bits(q: PrepOut) usize {
        return if (q == .s4) 4 else 8;
    }
};

/// The operand both sides of `buildIgemmPipe`'s MMA take. The 8-bit kinds share one
/// fragment layout, so they differ only in the opcode and the accumulator's type.
pub const IgemmKind = enum {
    s8,
    s4,
    /// fp8 e4m3 against e4m3, f32 accumulators, a scalar weight scale (`p_wsc`) times
    /// the per-column `p_ws` when that is not null.
    e4m3,
    /// NVFP4 against NVFP4: e2m1 both sides with a ue4m3 scale per 16 elements, applied
    /// by the block-scaled mma (`fp4_need`). The scales come as `[k/64][rows]` u32 words
    /// (`p_sa` over the padded activation rows, `p_sb` over the weight rows), each word
    /// one row's four block scales for one k64 step, plus one more step of padding the
    /// last prefetch reads. Then `p_as` per row and `p_wsc`, as e4m3.
    nvf4,
    /// f16 or bf16 both sides, f32 accumulators: what `buildConvPipe` multiplies.
    f16,
    bf16,

    pub fn bits(k: IgemmKind) usize {
        return switch (k) {
            .s4, .nvf4 => 4,
            .s8, .e4m3 => 8,
            .f16, .bf16 => 16,
        };
    }

    /// Whether the accumulators are f32 rather than s32.
    fn float(k: IgemmKind) bool {
        return k != .s8 and k != .s4;
    }

    /// The entry a pipe kernel of this kind is built under.
    pub fn entry(k: IgemmKind, fuse: bool, conv: bool) [:0]const u8 {
        return switch (k) {
            .s8 => if (fuse) "igemm_pipe_fused" else "igemm_pipe",
            .s4 => if (fuse) "i4gemm_pipe_fused" else "i4gemm_pipe",
            .e4m3 => "f8gemm_pipe_fused",
            .nvf4 => "f4gemm_pipe_fused",
            .f16 => if (conv) "hconv_pipe" else "hgemm_pipe",
            .bf16 => if (conv) "bconv_pipe" else "bgemm_pipe",
        };
    }
};

/// What the fp8 MMA and conversions need: sm_89's tensor cores and the ISA that added
/// e4m3 to `mma`.
pub const fp8_need: ptx.Need = .{ .sm = 89, .isa = 84 };

/// What the block-scaled fp4 mma needs: the sm_120 family target, which covers sm_121.
pub const fp4_need: ptx.Need = .{ .sm = 120, .isa = 88, .variant = .family };

/// A packed weight format `buildPrep`'s load stage can decode, so the rotate +
/// per-row-quantize tail is shared with the activation prep. `none` is the activation
/// case, an f32 or f16 row.
///
/// Every format here must divide 256 elements per block, because the load walks the row
/// in strides of 256 columns and relies on a thread's position inside a block being the
/// same for every block it touches.
pub const PrepBlock = enum {
    none,
    q2_k,
    q4_k,
    q8_0,

    fn blockElems(self: PrepBlock) usize {
        return switch (self) {
            .none => 0,
            .q2_k, .q4_k => 256,
            .q8_0 => 32,
        };
    }

    fn blockBytes(self: PrepBlock) usize {
        return switch (self) {
            .none => 0,
            .q2_k => 84,
            .q4_k => 144,
            .q8_0 => 34,
        };
    }

    /// Storage bytes a run of `n` columns occupies. `n` must be a whole number of blocks.
    pub fn bytesFor(self: PrepBlock, n: usize) usize {
        std.debug.assert(self != .none); // an activation row's stride is its element width
        return n / self.blockElems() * self.blockBytes();
    }
};

/// FWHT butterfly iterations each of the 256 threads runs per pass, for a
/// `cols`-wide activation row.
///
/// Rounded UP. Truncating here does not fail, it silently leaves the tail of
/// every row in its UNROTATED basis, which is a wrong GEMM with no error and no
/// assert; see the note at the call site. Exposed so the property can be tested
/// without a device.
pub fn prepButterflyIters(cols: usize) usize {
    const nbut = (cols / 256) * 64;
    return (nbut + 255) / 256;
}

/// Fused activation prep, one block (256 threads) per row: load x[row] into
/// dynamic shared f32, radix-4 FWHT per 256-group (bit-identical to
/// convrot.rotate, each butterfly output is a fixed 4-input sum, so the
/// parallel order matches the serial CPU order exactly), /16 normalize +
/// per-row abs-max, dynamic scale = max(absmax/maxq, 1e-12), then round-half-away
/// quantize + pack. `q` selects the output: s8 (4 a u32, entry `iprep`, clamp
/// [-128,127]), s4 (8 a u32, entry `i4prep`, clamp [-8,7]) or e4m3 (4 a u32, entry
/// `f8prep`, scale absmax/448, round-to-nearest-even, unrotated only). Packed row is
/// [m][cols/(32/bits)] u32. Uses >48 KB dynamic shared for
/// cols=16384 (the Vulkan path was forced to f16 there by the 48 KB cap; here
/// f32 rotation is exact). Requires cols%256==0, (cols/256)%4==0 (FWHT) and
/// (cols/(32/bits))%256==0 (pack). block 256, grid (m,1,1).
/// `block` makes the input a packed ggml-quant WEIGHT rather than an f32/f16 activation
/// row, decoded in the load stage. Everything after the load is identical, which is the
/// point: rotate, absmax, quantize is the same operation on a token's activations and on
/// a weight's output row, and it is what lets a packed weight reach the vendor int8 GEMM
/// through one reusable scratch instead of expanding in VRAM. Every supported block
/// divides 256 and the load strides by 256 columns, so a thread's block index and offset
/// within the block are per-thread constants.
///
/// `chunk` (0 = whole row) splits the row into independent column chunks and takes the
/// per-row scale as an INPUT. The two go together: a chunk cannot compute the row's
/// absmax, and without that reduction nothing forces the row resident, so shared drops
/// from `cols*4` (64 KB at cols=16384, one block per SM) to `chunk*4`. Only weights use
/// it, since only a weight's scale is fixed enough to compute once.
///
/// `load` says how an activation row is read (`PrepLoad`).
///
/// `rotate` applies the convrot FWHT, which is what makes ONE scale per row viable.
/// Turning it off is only sound if BOTH sides skip it: the rotation is orthogonal and
/// cancels between weight and activation, so dropping it from both is exact arithmetic,
/// just a worse grid fit.
pub fn buildPrep(alloc: std.mem.Allocator, cols: usize, q: PrepOut, in_dt: Dt, block: PrepBlock, chunk: usize, rotate: bool, stage_global: bool, load: PrepLoad) ![:0]u8 {
    const bq = block != .none; // a packed weight input, whatever its format
    std.debug.assert(!bq or (!load.vec and !load.silu_mul));
    const bits = q.bits();
    const fp8 = q == .e4m3;
    std.debug.assert(!fp8 or (!bq and !rotate));
    std.debug.assert(!bq or in_dt == .f32);
    std.debug.assert(!bq or cols % 256 == 0);
    std.debug.assert(chunk == 0 or (bq and cols % chunk == 0 and chunk % 1024 == 0));
    // Everything below sizes off the per-block WORK, which is the chunk when chunked.
    const work = if (chunk != 0) chunk else cols;
    const nchunk = if (chunk != 0) cols / chunk else 1;
    const in_bytes: usize = in_dt.bytes();
    const row_bytes: usize = if (bq) block.bytesFor(cols) else cols * in_bytes;
    const per_word = 32 / bits; // s8: 4 elements/u32 ; s4: 8 elements/u32
    const per_word_log2 = std.math.log2_int(usize, per_word);
    const maxq: i32 = (@as(i32, 1) << @intCast(bits - 1)) - 1; // 127 / 7
    const minq: i32 = -(@as(i32, 1) << @intCast(bits - 1)); // -128 / -8
    const elt_mask: u32 = (@as(u32, 1) << @intCast(bits)) - 1; // 0xFF / 0xF
    const maxq_hex: u32 = if (fp8) 0x43E00000 else @bitCast(@as(f32, @floatFromInt(maxq))); // 448.0 / 127.0 / 7.0
    const ngroups = work / 256;
    // Butterflies per FWHT pass, and how many each of the 256 threads takes,
    // ROUNDED UP.
    //
    // This used to be `ngroups * 64 / 256`, which truncates whenever `ngroups`
    // is not a multiple of 4, i.e. whenever `cols % 1024 != 0`. The rotation
    // then covered only part of the row and the rest kept its unrotated basis:
    // no error, no assert, just a wrong GEMM. MiniMax H3's 5376-wide hidden is
    // 21 groups, which gave 5 butterflies where 5.25 were needed and a 22%
    // relative error on every linear reading that width. Every previously
    // working width has `nbut % 256 == 0`, so their kernels are unchanged
    // apart from one predicated branch.
    const nbut = ngroups * 64;
    const nbf = prepButterflyIters(work);
    const guard_bf = nbut % 256 != 0;
    const load_iters = work / 256;
    // Packed u32 output words for the whole row, and how many each of the 256 threads
    // takes. Writing it as `cols / (per_word * 256)` truncates to ZERO and silently
    // produces garbage: at `bits == 4` there are 8 elements per word, so a 1024-wide
    // reduction has only 128 words for 256 threads, the store loop is emitted zero
    // times, `p_q` is never written, and `opI4Gemm` multiplies the weight
    // against whatever the shared int8/int4 activation scratch held from the previous
    // call. No error, no assert, and the block's other linears are fine; it is visible
    // only as a render that degrades into static over depth. Anima's cross-attention
    // K/V are exactly `cols = 1024` and are the only linears here that reach it.
    const total_words = work / per_word;
    const word_iters = (total_words + 255) / 256;
    // Threads past the word count must not store. For every width where `total_words` is
    // a whole number of blocks (every int8 width, and every int4 width >= 2048, i.e.
    // every case that worked before) the guard is always true, so those kernels are
    // unchanged instruction-for-instruction apart from one predicated branch.
    const guard_words = total_words % 256 != 0;
    // A row with no whole rotation group cannot be rotated at all, and a wrong
    // basis is not something to guess at: refuse rather than emit a kernel that
    // silently does not rotate.
    if (nbf == 0) return error.UnsupportedWidth;
    // ⚠️ **Where the row is staged.** Normally in dynamic SHARED memory, which caps
    // the reduction width at the device's opt-in shared limit: `work * 4` bytes plus
    // 1280 for the scratch, i.e. 25024 columns on sm_86. MiniMax H3's conditioning
    // encoder has a 25600-wide `down_proj` and misses by exactly one 256-wide
    // convrot group, and no kernel can stage 25600 f32 in 101376 bytes.
    //
    // With `stage_global` the row lives in a caller-supplied GLOBAL buffer instead
    // and only the 1280-byte scratch stays in shared. Same algorithm, same
    // arithmetic, same instruction ORDER -- the only difference is the address space
    // of the row accesses and the width of the registers holding their addresses.
    // Slower (the FWHT's four passes go to L2 rather than shared), and that is fine:
    // the prep is a small fraction of a GEMM and this path only exists for widths
    // that otherwise cannot run at all.
    //
    // Chunking is block-quant-only and those widths are small, so the two never
    // combine; asserting it keeps the (row, chunk) split out of the global
    // addressing below.
    std.debug.assert(!(stage_global and chunk != 0));
    const SMAX_OFF = if (stage_global) 0 else work * 4; // smax[256] f32 region
    const SCALE_OFF = SMAX_OFF + 256 * 4; // scale broadcast slot
    // Row accesses: shared with 32-bit addresses, or global with 64-bit ones.
    const row_ld = if (stage_global) "ld.global.f32" else "ld.shared.f32";
    const row_st = if (stage_global) "st.global.f32" else "st.shared.f32";
    const row_rc: ptx.RegClass = if (stage_global) .b64 else .b32;

    var b = ptx.Builder.init(alloc);
    defer b.deinit();

    const rd_x = try b.reg(.b64);
    const rd_q = try b.reg(.b64);
    const rd_s = try b.reg(.b64);
    try b.linef("ld.param.u64 {s}, [p_x];", .{rd_x});
    try b.linef("ld.param.u64 {s}, [p_q];", .{rd_q});
    try b.linef("ld.param.u64 {s}, [p_s];", .{rd_s});
    try b.linef("cvta.to.global.u64 {s}, {s};", .{ rd_x, rd_x });
    try b.linef("cvta.to.global.u64 {s}, {s};", .{ rd_q, rd_q });
    try b.linef("cvta.to.global.u64 {s}, {s};", .{ rd_s, rd_s });
    const rd_rot = if (stage_global) try b.reg(.b64) else "";
    if (stage_global) {
        try b.linef("ld.param.u64 {s}, [p_rot];", .{rd_rot});
        try b.linef("cvta.to.global.u64 {s}, {s};", .{ rd_rot, rd_rot });
    }

    const r_t = try b.reg(.b32);
    const r_row = try b.reg(.b32);
    const r_smem = try b.reg(.b32);
    const rd_xrow = try b.reg(.b64); // p_x + row*cols*in_bytes
    const rd_tmp = try b.reg(.b64);
    const r_smx0 = try b.reg(.b32); // scratch for the (row, chunk) split
    try b.linef("mov.u32 {s}, %tid.x;", .{r_t});
    try b.linef("mov.u32 {s}, %ctaid.x;", .{r_row});
    try b.linef("mov.u32 {s}, smem;", .{r_smem});
    const r_ch = try b.reg(.b32);
    try b.linef("mov.u32 {s}, 0;", .{r_ch});
    if (chunk != 0) {
        // block -> (row, chunk). One div per block, against a whole chunk of work.
        try b.linef("div.u32 {s}, {s}, {d};", .{ r_ch, r_row, nchunk });
        try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_smx0, r_ch, nchunk });
        try b.linef("sub.u32 {s}, {s}, {s};", .{ r_smx0, r_row, r_smx0 }); // chunk index
        try b.linef("mov.u32 {s}, {s};", .{ r_row, r_ch });
        try b.linef("mov.u32 {s}, {s};", .{ r_ch, r_smx0 });
    }
    try b.linef("mul.wide.u32 {s}, {s}, {d};", .{ rd_xrow, r_row, row_bytes });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd_xrow, rd_x, rd_xrow });
    const rd_uprow = if (load.silu_mul) try b.reg(.b64) else "";
    if (load.silu_mul) {
        try b.linef("ld.param.u64 {s}, [p_up];", .{rd_uprow});
        try b.linef("cvta.to.global.u64 {s}, {s};", .{ rd_uprow, rd_uprow });
        try b.linef("mul.wide.u32 {s}, {s}, {d};", .{ rd_tmp, r_row, row_bytes });
        try b.linef("add.s64 {s}, {s}, {s};", .{ rd_uprow, rd_uprow, rd_tmp });
    }
    if (chunk != 0) {
        try b.linef("mul.wide.u32 {s}, {s}, {d};", .{ rd_tmp, r_ch, block.bytesFor(chunk) });
        try b.linef("add.s64 {s}, {s}, {s};", .{ rd_xrow, rd_xrow, rd_tmp });
    }

    // ---- load x[row] -> shared f32 (rotation runs in f32 regardless of input) ----
    // The row's per-thread base: `smem + t*4`, or `p_rot + row*work*4 + t*4`.
    const r_sh = try b.reg(row_rc);
    const rd_g = try b.reg(.b64);
    const r_ftmp = try b.reg(.f32);
    // The row's own base, which the FWHT and quantize bases below are relative to.
    // A register of its own rather than reusing `rd_g`, which the block-quant load
    // branches take for the packed input pointer.
    const rd_rowbase = if (stage_global) try b.reg(.b64) else "";
    if (stage_global) {
        try b.linef("mul.wide.u32 {s}, {s}, {d};", .{ rd_rowbase, r_row, work * 4 });
        try b.linef("add.s64 {s}, {s}, {s};", .{ rd_rowbase, rd_rot, rd_rowbase });
        try b.linef("mul.wide.u32 {s}, {s}, 4;", .{ r_sh, r_t });
        try b.linef("add.s64 {s}, {s}, {s};", .{ r_sh, rd_rowbase, r_sh });
    } else {
        try b.linef("shl.b32 {s}, {s}, 2;", .{ r_sh, r_t });
        try b.linef("add.u32 {s}, {s}, {s};", .{ r_sh, r_sh, r_smem });
    }
    if (block == .q8_0) {
        // A 256-column group is 8 blocks of 34 B. Thread `t` reads element `t` of every
        // group, so its block (t/32) and its element in that block (t%32) are constants:
        // one address per thread for the scales and one for the quants, both advancing
        // by 272 B per group. The 32 threads of a warp share a block, so the scale load
        // is a broadcast.
        const r_o = try b.reg(.b32);
        const rd_d = try b.reg(.b64);
        const h16 = try b.reg(.b16);
        const fd = try b.reg(.f32);
        const fq = try b.reg(.f32);
        const r_qv = try b.reg(.b32);
        try b.linef("shr.u32 {s}, {s}, 5;", .{ r_o, r_t }); // block within the group
        try b.linef("mul.lo.u32 {s}, {s}, 34;", .{ r_o, r_o });
        try b.linef("cvt.u64.u32 {s}, {s};", .{ rd_tmp, r_o });
        try b.linef("add.s64 {s}, {s}, {s};", .{ rd_d, rd_xrow, rd_tmp }); // its f16 d
        try b.linef("and.b32 {s}, {s}, 31;", .{ r_o, r_t }); // element in the block
        try b.linef("add.u32 {s}, {s}, 2;", .{ r_o, r_o }); // qs follows d
        try b.linef("cvt.u64.u32 {s}, {s};", .{ rd_tmp, r_o });
        try b.linef("add.s64 {s}, {s}, {s};", .{ rd_g, rd_d, rd_tmp });
        var i: usize = 0;
        while (i < load_iters) : (i += 1) {
            const bo = i * 8 * 34;
            try b.linef("ld.global.b16 {s}, [{s}+{d}];", .{ h16, rd_d, bo });
            try b.linef("ld.global.s8 {s}, [{s}+{d}];", .{ r_qv, rd_g, bo });
            try b.linef("cvt.f32.f16 {s}, {s};", .{ fd, h16 });
            try b.linef("cvt.rn.f32.s32 {s}, {s};", .{ fq, r_qv });
            try b.linef("mul.f32 {s}, {s}, {s};", .{ r_ftmp, fd, fq });
            try b.linef("st.shared.f32 [{s}+{d}], {s};", .{ r_sh, i * 256 * 4, r_ftmp });
        }
    } else if (block == .q2_k) {
        // Element t of a 256-block sits at a fixed place in the block for every block,
        // so all of this is a per-thread constant. Following ggml's
        // dequantize_row_q2_K walk: the 256 elements are two halves of 128, each half
        // four 32-element passes at shifts 0,2,4,6, each pass two 16-element sub-blocks.
        //   h = t>>7 (half), j = (t>>5)&3 (pass), sub = (t>>4)&1, u = t&31
        //   scale index = h*8 + j*2 + sub ; quant byte = 16 + h*32 + u ; shift = 2*j
        // value = d*(sc & 15) * ((q >> shift) & 3) - dmin*(sc >> 4)
        const r_is = try b.reg(.b32);
        const r_qoff = try b.reg(.b32);
        const r_shift = try b.reg(.b32);
        const r_o = try b.reg(.b32);
        const rd_sc = try b.reg(.b64);
        const r_sc = try b.reg(.b32);
        const r_qb = try b.reg(.b32);
        const r_dd = try b.reg(.b32);
        const h16 = try b.regs(.b16, 2);
        const fd = try b.reg(.f32);
        const fdm = try b.reg(.f32);
        const fsx = try b.reg(.f32);
        try b.linef("shr.u32 {s}, {s}, 7;", .{ r_is, r_t }); // h
        try b.linef("shl.b32 {s}, {s}, 3;", .{ r_is, r_is }); // h*8
        try b.linef("shr.u32 {s}, {s}, 5;", .{ r_o, r_t });
        try b.linef("and.b32 {s}, {s}, 3;", .{ r_o, r_o }); // j
        try b.linef("shl.b32 {s}, {s}, 1;", .{ r_shift, r_o }); // shift = 2j
        try b.linef("shl.b32 {s}, {s}, 1;", .{ r_o, r_o }); // j*2
        try b.linef("add.u32 {s}, {s}, {s};", .{ r_is, r_is, r_o });
        try b.linef("shr.u32 {s}, {s}, 4;", .{ r_o, r_t });
        try b.linef("and.b32 {s}, {s}, 1;", .{ r_o, r_o }); // sub
        try b.linef("add.u32 {s}, {s}, {s};", .{ r_is, r_is, r_o });
        try b.linef("shr.u32 {s}, {s}, 7;", .{ r_qoff, r_t }); // h
        try b.linef("shl.b32 {s}, {s}, 5;", .{ r_qoff, r_qoff }); // h*32
        try b.linef("and.b32 {s}, {s}, 31;", .{ r_o, r_t }); // u
        try b.linef("add.u32 {s}, {s}, {s};", .{ r_qoff, r_qoff, r_o });
        try b.linef("add.u32 {s}, {s}, 16;", .{ r_qoff, r_qoff }); // qs follows the scales
        try b.linef("cvt.u64.u32 {s}, {s};", .{ rd_tmp, r_is });
        try b.linef("add.s64 {s}, {s}, {s};", .{ rd_sc, rd_xrow, rd_tmp });
        try b.linef("cvt.u64.u32 {s}, {s};", .{ rd_tmp, r_qoff });
        try b.linef("add.s64 {s}, {s}, {s};", .{ rd_g, rd_xrow, rd_tmp });
        var i: usize = 0;
        while (i < load_iters) : (i += 1) {
            const bo = i * 84;
            // d and dmin are adjacent f16 at the block tail; 84 is a multiple of 4 and
            // so is the row stride, so the pair is one aligned u32.
            try b.linef("ld.global.u32 {s}, [{s}+{d}];", .{ r_dd, rd_xrow, bo + 80 });
            try b.linef("ld.global.u8 {s}, [{s}+{d}];", .{ r_sc, rd_sc, bo });
            try b.linef("ld.global.u8 {s}, [{s}+{d}];", .{ r_qb, rd_g, bo });
            try b.linef("mov.b32 {{{s}, {s}}}, {s};", .{ h16[0], h16[1], r_dd });
            try b.linef("cvt.f32.f16 {s}, {s};", .{ fd, h16[0] });
            try b.linef("cvt.f32.f16 {s}, {s};", .{ fdm, h16[1] });
            try b.linef("shr.u32 {s}, {s}, {s};", .{ r_qb, r_qb, r_shift });
            try b.linef("and.b32 {s}, {s}, 3;", .{ r_qb, r_qb });
            try b.linef("shr.u32 {s}, {s}, 4;", .{ r_o, r_sc }); // min index
            try b.linef("and.b32 {s}, {s}, 15;", .{ r_sc, r_sc }); // scale index
            try b.linef("cvt.rn.f32.u32 {s}, {s};", .{ fsx, r_sc });
            try b.linef("mul.f32 {s}, {s}, {s};", .{ fd, fd, fsx });
            try b.linef("cvt.rn.f32.u32 {s}, {s};", .{ fsx, r_qb });
            try b.linef("mul.f32 {s}, {s}, {s};", .{ r_ftmp, fd, fsx });
            try b.linef("cvt.rn.f32.u32 {s}, {s};", .{ fsx, r_o });
            try b.linef("mul.f32 {s}, {s}, {s};", .{ fdm, fdm, fsx });
            try b.linef("sub.f32 {s}, {s}, {s};", .{ r_ftmp, r_ftmp, fdm });
            try b.linef("st.shared.f32 [{s}+{d}], {s};", .{ r_sh, i * 256 * 4, r_ftmp });
        }
    } else if (block == .q4_k) {
        // Per-thread constants: within-block offset is `t` for every block, so
        // g = t/64, l = t%32, half = (t/32)&1, sub-block = 2g + half.
        const r_g = try b.reg(.b32);
        const r_half = try b.reg(.b32);
        const r_sb = try b.reg(.b32);
        const r_qoff = try b.reg(.b32);
        const r_shift = try b.reg(.b32);
        const r_is8 = try b.reg(.b32);
        const hq = try b.regs(.b32, 4);
        const r_sc = try b.reg(.b32);
        const r_mn = try b.reg(.b32);
        const r_qb = try b.reg(.b32);
        const h16 = try b.regs(.b16, 2);
        const fdq = try b.reg(.f32);
        const fdm = try b.reg(.f32);
        const fsx = try b.reg(.f32);
        const p_hi = try b.reg(.pred);
        try b.linef("shr.u32 {s}, {s}, 6;", .{ r_g, r_t });
        try b.linef("shr.u32 {s}, {s}, 5;", .{ r_half, r_t });
        try b.linef("and.b32 {s}, {s}, 1;", .{ r_half, r_half });
        try b.linef("shl.b32 {s}, {s}, 1;", .{ r_sb, r_g });
        try b.linef("add.u32 {s}, {s}, {s};", .{ r_sb, r_sb, r_half });
        try b.linef("shl.b32 {s}, {s}, 5;", .{ r_qoff, r_g }); // g*32
        try b.linef("and.b32 {s}, {s}, 31;", .{ r_shift, r_t }); // l = t & 31
        try b.linef("add.u32 {s}, {s}, {s};", .{ r_qoff, r_qoff, r_shift });
        try b.linef("add.u32 {s}, {s}, 16;", .{ r_qoff, r_qoff }); // qs follows the header
        try b.linef("shl.b32 {s}, {s}, 2;", .{ r_shift, r_half }); // nibble shift 0 or 4
        // Shift for get_scale_min_k4: is*8 on the low arm, (is-4)*8 on the high one.
        try b.linef("setp.ge.u32 {s}, {s}, 4;", .{ p_hi, r_sb });
        try b.linef("shl.b32 {s}, {s}, 3;", .{ r_is8, r_sb });
        try b.linef("@{s} add.u32 {s}, {s}, -32;", .{ p_hi, r_is8, r_is8 });
        try b.linef("cvt.u64.u32 {s}, {s};", .{ rd_tmp, r_qoff });
        try b.linef("add.s64 {s}, {s}, {s};", .{ rd_g, rd_xrow, rd_tmp });
        var i: usize = 0;
        while (i < load_iters) : (i += 1) {
            const bo = i * 144;
            // Fresh labels per unrolled block: one pair for the whole loop would be
            // defined `load_iters` times over.
            const l_hi = try b.newLabel("qhi");
            const l_done = try b.newLabel("qdone");
            try b.linef("ld.global.v4.u32 {{{s}, {s}, {s}, {s}}}, [{s}+{d}];", .{ hq[0], hq[1], hq[2], hq[3], rd_xrow, bo });
            try b.linef("ld.global.u8 {s}, [{s}+{d}];", .{ r_qb, rd_g, bo });
            try b.linef("@{s} bra {s};", .{ p_hi, l_hi });
            try b.linef("shr.u32 {s}, {s}, {s};", .{ r_sc, hq[1], r_is8 });
            try b.linef("and.b32 {s}, {s}, 63;", .{ r_sc, r_sc });
            try b.linef("shr.u32 {s}, {s}, {s};", .{ r_mn, hq[2], r_is8 });
            try b.linef("and.b32 {s}, {s}, 63;", .{ r_mn, r_mn });
            try b.linef("bra {s};", .{l_done});
            try b.label(l_hi);
            try b.linef("shr.u32 {s}, {s}, {s};", .{ r_sc, hq[3], r_is8 });
            // Shift THEN mask: masking to 15 first drops the high nibble that is the
            // min, and the render survives it looking merely wrong rather than broken.
            try b.linef("shr.u32 {s}, {s}, 4;", .{ r_mn, r_sc });
            try b.linef("and.b32 {s}, {s}, 15;", .{ r_mn, r_mn });
            try b.linef("and.b32 {s}, {s}, 15;", .{ r_sc, r_sc });
            try b.linef("shr.u32 {s}, {s}, {s};", .{ r_qb, hq[1], r_is8 });
            try b.linef("shr.u32 {s}, {s}, 6;", .{ r_qb, r_qb });
            try b.linef("and.b32 {s}, {s}, 3;", .{ r_qb, r_qb });
            try b.linef("shl.b32 {s}, {s}, 4;", .{ r_qb, r_qb });
            try b.linef("or.b32 {s}, {s}, {s};", .{ r_sc, r_sc, r_qb });
            try b.linef("shr.u32 {s}, {s}, {s};", .{ r_qb, hq[2], r_is8 });
            try b.linef("shr.u32 {s}, {s}, 6;", .{ r_qb, r_qb });
            try b.linef("and.b32 {s}, {s}, 3;", .{ r_qb, r_qb });
            try b.linef("shl.b32 {s}, {s}, 4;", .{ r_qb, r_qb });
            try b.linef("or.b32 {s}, {s}, {s};", .{ r_mn, r_mn, r_qb });
            try b.linef("ld.global.u8 {s}, [{s}+{d}];", .{ r_qb, rd_g, bo });
            try b.label(l_done);
            // value = d*sc*nib - dmin*m
            try b.linef("mov.b32 {{{s}, {s}}}, {s};", .{ h16[0], h16[1], hq[0] });
            try b.linef("cvt.f32.f16 {s}, {s};", .{ fdq, h16[0] });
            try b.linef("cvt.f32.f16 {s}, {s};", .{ fdm, h16[1] });
            try b.linef("shr.u32 {s}, {s}, {s};", .{ r_qb, r_qb, r_shift });
            try b.linef("and.b32 {s}, {s}, 15;", .{ r_qb, r_qb });
            try b.linef("cvt.rn.f32.u32 {s}, {s};", .{ fsx, r_sc });
            try b.linef("mul.f32 {s}, {s}, {s};", .{ fdq, fdq, fsx });
            try b.linef("cvt.rn.f32.u32 {s}, {s};", .{ fsx, r_qb });
            try b.linef("mul.f32 {s}, {s}, {s};", .{ r_ftmp, fdq, fsx });
            try b.linef("cvt.rn.f32.u32 {s}, {s};", .{ fsx, r_mn });
            try b.linef("mul.f32 {s}, {s}, {s};", .{ fdm, fdm, fsx });
            try b.linef("sub.f32 {s}, {s}, {s};", .{ r_ftmp, r_ftmp, fdm });
            try b.linef("st.shared.f32 [{s}+{d}], {s};", .{ r_sh, i * 256 * 4, r_ftmp });
        }
    } else {
        // With `load.vec`, whole 1024-column chunks load four elements a thread,
        // `batch` chunks ahead of their stores, and a remainder of 256-column groups
        // loads one a thread below. Which thread loads an element does not matter, only
        // where it lands in the staged row, so the two give the same row. With
        // `load.silu_mul` the row is `silu(x) * up`, made as `silu_mul` makes it.
        const silu = load.silu_mul;
        const inputs: []const []const u8 = if (silu) &.{ rd_xrow, rd_uprow } else &.{rd_xrow};
        const sx = try b.reg(.f32);
        const sw = if (silu and in_dt == .bf16) try b.regs(.b32, 2) else &[_][]const u8{};
        const sh = if (silu and in_dt == .f16) try b.reg(.b16) else "";
        const chunks = if (load.vec) load_iters / 4 else 0;
        if (chunks > 0) {
            const batch = 4;
            const r_v = try b.reg(row_rc);
            if (stage_global) {
                try b.linef("mul.wide.u32 {s}, {s}, 16;", .{ r_v, r_t });
                try b.linef("add.s64 {s}, {s}, {s};", .{ r_v, rd_rowbase, r_v });
            } else {
                try b.linef("shl.b32 {s}, {s}, 4;", .{ r_v, r_t });
                try b.linef("add.u32 {s}, {s}, {s};", .{ r_v, r_v, r_smem });
            }
            var rd_v: [2][]const u8 = undefined;
            var f: [2][]const []const u8 = undefined;
            var w: [2][]const []const u8 = undefined;
            for (inputs, 0..) |row, k| {
                rd_v[k] = try b.reg(.b64);
                try b.linef("cvt.u64.u32 {s}, {s};", .{ rd_tmp, r_t });
                try b.linef("shl.b64 {s}, {s}, {d};", .{ rd_tmp, rd_tmp, std.math.log2_int(usize, 4 * in_bytes) });
                try b.linef("add.s64 {s}, {s}, {s};", .{ rd_v[k], row, rd_tmp });
                f[k] = try b.regs(.f32, batch * 4);
                w[k] = try b.regs(.b32, batch * 2);
            }
            const h = if (in_dt == .f16) try b.regs(.b16, 4) else &[_][]const u8{};
            var c0: usize = 0;
            while (c0 < chunks) : (c0 += batch) {
                const n = @min(batch, chunks - c0);
                for (0..n) |j| for (0..inputs.len) |k| {
                    const c = c0 + j;
                    const v = f[k][j * 4 ..][0..4];
                    switch (in_dt) {
                        .f32 => try b.linef("ld.global.v4.f32 {{{s}, {s}, {s}, {s}}}, [{s}+{d}];", .{ v[0], v[1], v[2], v[3], rd_v[k], c * 1024 * 4 }),
                        .f16, .bf16 => try b.linef("ld.global.v2.b32 {{{s}, {s}}}, [{s}+{d}];", .{ w[k][j * 2], w[k][j * 2 + 1], rd_v[k], c * 1024 * 2 }),
                    }
                };
                for (0..n) |j| {
                    const c = c0 + j;
                    for (0..inputs.len) |k| {
                        const v = f[k][j * 4 ..][0..4];
                        switch (in_dt) {
                            .f32 => {},
                            // bf16 is the top half of an f32: the low element shifts up,
                            // the high one keeps its place with the low half cleared.
                            .bf16 => for (0..2) |e| {
                                try b.linef("shl.b32 {s}, {s}, 16;", .{ v[e * 2], w[k][j * 2 + e] });
                                try b.linef("and.b32 {s}, {s}, 0xFFFF0000;", .{ v[e * 2 + 1], w[k][j * 2 + e] });
                            },
                            .f16 => for (0..2) |e| {
                                try b.linef("mov.b32 {{{s}, {s}}}, {s};", .{ h[e * 2], h[e * 2 + 1], w[k][j * 2 + e] });
                                try b.linef("cvt.f32.f16 {s}, {s};", .{ v[e * 2], h[e * 2] });
                                try b.linef("cvt.f32.f16 {s}, {s};", .{ v[e * 2 + 1], h[e * 2 + 1] });
                            },
                        }
                    }
                    const v = f[0][j * 4 ..][0..4];
                    if (silu) for (0..4) |e| try emitSiluMul(&b, v[e], v[e], f[1][j * 4 + e], in_dt, sx, sw, sh);
                    try b.linef("{s} [{s}+{d}], {{{s}, {s}, {s}, {s}}};", .{ if (stage_global) "st.global.v4.f32" else "st.shared.v4.f32", r_v, c * 1024 * 4, v[0], v[1], v[2], v[3] });
                }
            }
        }
        {
            var rd_s1: [2][]const u8 = undefined;
            var val: [2][]const u8 = undefined;
            for (inputs, 0..) |row, k| {
                rd_s1[k] = if (k == 0) rd_g else try b.reg(.b64);
                val[k] = if (k == 0) r_ftmp else try b.reg(.f32);
                try b.linef("cvt.u64.u32 {s}, {s};", .{ rd_tmp, r_t });
                try b.linef("shl.b64 {s}, {s}, {d};", .{ rd_tmp, rd_tmp, std.math.log2_int(usize, in_bytes) });
                try b.linef("add.s64 {s}, {s}, {s};", .{ rd_s1[k], row, rd_tmp });
            }
            const r_h = if (in_dt == .f16) try b.reg(.b16) else "";
            const r_w = if (in_dt == .bf16) try b.reg(.b32) else "";
            var i: usize = chunks * 4;
            while (i < load_iters) : (i += 1) {
                for (0..inputs.len) |k| switch (in_dt) {
                    .f16 => {
                        try b.linef("ld.global.b16 {s}, [{s}+{d}];", .{ r_h, rd_s1[k], i * 256 * 2 });
                        try b.linef("cvt.f32.f16 {s}, {s};", .{ val[k], r_h });
                    },
                    // bf16 is the top half of an f32: widen by shifting, no cvt needed.
                    .bf16 => {
                        try b.linef("ld.global.u16 {s}, [{s}+{d}];", .{ r_w, rd_s1[k], i * 256 * 2 });
                        try b.linef("shl.b32 {s}, {s}, 16;", .{ r_w, r_w });
                        try b.linef("mov.b32 {s}, {s};", .{ val[k], r_w });
                    },
                    .f32 => try b.linef("ld.global.f32 {s}, [{s}+{d}];", .{ val[k], rd_s1[k], i * 256 * 4 }),
                };
                if (silu) try emitSiluMul(&b, r_ftmp, val[0], val[1], in_dt, sx, sw, sh);
                try b.linef("{s} [{s}+{d}], {s};", .{ row_st, r_sh, i * 256 * 4, r_ftmp });
            }
        }
    }
    try b.line("bar.sync 0;");

    // ---- FWHT: 4 passes over strides 1,4,16,64 ----
    // bidx = t + bi*256 ; group = bidx>>6 ; bwithin = bidx&63 ;
    // p = group*256 + (bwithin/s)*4s + (bwithin%s).
    const r_bidx = try b.reg(.b32);
    const r_grp = try b.reg(.b32);
    const r_bw = try b.reg(.b32);
    const r_p = try b.reg(.b32);
    const r_sha = try b.reg(row_rc); // the butterfly base: smem + p*4, or rowbase + p*4
    const fa = try b.reg(.f32);
    const fb = try b.reg(.f32);
    const fc = try b.reg(.f32);
    const fd = try b.reg(.f32);
    const fo = try b.reg(.f32);
    const strides = [_]usize{ 1, 4, 16, 64 };
    for (if (rotate) strides[0..] else strides[0..0]) |s| {
        const logs = std.math.log2_int(usize, s);
        var bi: usize = 0;
        while (bi < nbf) : (bi += 1) {
            try b.linef("add.u32 {s}, {s}, {d};", .{ r_bidx, r_t, bi * 256 });
            // Threads past the butterfly count must not touch shared memory:
            // their `p` would index another group's data and corrupt it.
            const lbl_bsk = if (guard_bf) try b.newLabel("bsk") else "";
            if (guard_bf) {
                const p_b = try b.reg(.pred);
                try b.linef("setp.ge.u32 {s}, {s}, {d};", .{ p_b, r_bidx, nbut });
                try b.linef("@{s} bra {s};", .{ p_b, lbl_bsk });
            }
            try b.linef("shr.u32 {s}, {s}, 6;", .{ r_grp, r_bidx }); // group
            try b.linef("and.b32 {s}, {s}, 63;", .{ r_bw, r_bidx }); // bwithin
            // p_in = (bw>>logs)<<(logs+2) + (bw & (s-1))
            if (s == 1) {
                try b.linef("shl.b32 {s}, {s}, 2;", .{ r_p, r_bw }); // bw*4
            } else {
                try b.linef("shr.u32 {s}, {s}, {d};", .{ r_p, r_bw, logs });
                try b.linef("shl.b32 {s}, {s}, {d};", .{ r_p, r_p, logs + 2 });
                try b.linef("and.b32 {s}, {s}, {d};", .{ r_bidx, r_bw, s - 1 }); // bw & (s-1) into r_bidx temp
                try b.linef("add.u32 {s}, {s}, {s};", .{ r_p, r_p, r_bidx });
            }
            // p += group*256
            try b.linef("shl.b32 {s}, {s}, 8;", .{ r_grp, r_grp });
            try b.linef("add.u32 {s}, {s}, {s};", .{ r_p, r_p, r_grp });
            // sha = smem + p*4, or rowbase + p*4
            if (stage_global) {
                try b.linef("mul.wide.u32 {s}, {s}, 4;", .{ r_sha, r_p });
                try b.linef("add.s64 {s}, {s}, {s};", .{ r_sha, rd_rowbase, r_sha });
            } else {
                try b.linef("shl.b32 {s}, {s}, 2;", .{ r_sha, r_p });
                try b.linef("add.u32 {s}, {s}, {s};", .{ r_sha, r_sha, r_smem });
            }
            // load a,b,c,d at sha, +s*4, +2s*4, +3s*4
            try b.linef("{s} {s}, [{s}];", .{ row_ld, fa, r_sha });
            try b.linef("{s} {s}, [{s}+{d}];", .{ row_ld, fb, r_sha, s * 4 });
            try b.linef("{s} {s}, [{s}+{d}];", .{ row_ld, fc, r_sha, s * 8 });
            try b.linef("{s} {s}, [{s}+{d}];", .{ row_ld, fd, r_sha, s * 12 });
            // out0 = a+b+c-d
            try b.linef("add.f32 {s}, {s}, {s};", .{ fo, fa, fb });
            try b.linef("add.f32 {s}, {s}, {s};", .{ fo, fo, fc });
            try b.linef("sub.f32 {s}, {s}, {s};", .{ fo, fo, fd });
            try b.linef("{s} [{s}], {s};", .{ row_st, r_sha, fo });
            // out1 = a+b-c+d
            try b.linef("add.f32 {s}, {s}, {s};", .{ fo, fa, fb });
            try b.linef("sub.f32 {s}, {s}, {s};", .{ fo, fo, fc });
            try b.linef("add.f32 {s}, {s}, {s};", .{ fo, fo, fd });
            try b.linef("{s} [{s}+{d}], {s};", .{ row_st, r_sha, s * 4, fo });
            // out2 = a-b+c+d
            try b.linef("sub.f32 {s}, {s}, {s};", .{ fo, fa, fb });
            try b.linef("add.f32 {s}, {s}, {s};", .{ fo, fo, fc });
            try b.linef("add.f32 {s}, {s}, {s};", .{ fo, fo, fd });
            try b.linef("{s} [{s}+{d}], {s};", .{ row_st, r_sha, s * 8, fo });
            // out3 = -a+b+c+d  = (b+c+d) - a
            try b.linef("add.f32 {s}, {s}, {s};", .{ fo, fb, fc });
            try b.linef("add.f32 {s}, {s}, {s};", .{ fo, fo, fd });
            try b.linef("sub.f32 {s}, {s}, {s};", .{ fo, fo, fa });
            try b.linef("{s} [{s}+{d}], {s};", .{ row_st, r_sha, s * 12, fo });
            // The skipped threads rejoin HERE, before the barrier: a `bar.sync`
            // that only some threads of a block reach is undefined.
            if (guard_bf) try b.label(lbl_bsk);
        }
        try b.line("bar.sync 0;");
    }

    const fsc = try b.reg(.f32); // the row's quantization scale, however it was obtained
    // With an external scale (chunked q4_k weights) there is no reduction at all: the
    // abs-max pass and its bar.syncs disappear along with the need to hold the row.
    if (chunk == 0) {
        // ---- /16 normalize + per-thread abs-max ----
        const famax = try b.reg(.f32);
        const fav = try b.reg(.f32);
        try b.linef("mov.f32 {s}, 0f00000000;", .{famax});
        {
            var i: usize = 0;
            while (i < load_iters) : (i += 1) {
                try b.linef("{s} {s}, [{s}+{d}];", .{ row_ld, fo, r_sh, i * 256 * 4 });
                // The 1/16 is the FWHT's gain, so it only applies when it ran.
                if (rotate) try b.linef("mul.f32 {s}, {s}, 0f3D800000;", .{ fo, fo });
                try b.linef("{s} [{s}+{d}], {s};", .{ row_st, r_sh, i * 256 * 4, fo });
                try b.linef("abs.f32 {s}, {s};", .{ fav, fo });
                try b.linef("max.f32 {s}, {s}, {s};", .{ famax, famax, fav });
            }
        }
        // write per-thread amax to smax[t], reduce 256->1
        const r_smx = try b.reg(.b32);
        try b.linef("shl.b32 {s}, {s}, 2;", .{ r_smx, r_t });
        try b.linef("add.u32 {s}, {s}, {s};", .{ r_smx, r_smx, r_smem });
        try b.linef("add.u32 {s}, {s}, {d};", .{ r_smx, r_smx, SMAX_OFF });
        try b.linef("st.shared.f32 [{s}], {s};", .{ r_smx, famax });
        try b.line("bar.sync 0;");
        const p_red = try b.reg(.pred);
        const foth = try b.reg(.f32);
        const steps = [_]usize{ 128, 64, 32, 16, 8, 4, 2, 1 };
        for (steps) |st| {
            const lbl = try b.newLabel("red");
            try b.linef("setp.ge.u32 {s}, {s}, {d};", .{ p_red, r_t, st });
            try b.linef("@{s} bra {s};", .{ p_red, lbl });
            try b.linef("ld.shared.f32 {s}, [{s}];", .{ fo, r_smx });
            try b.linef("ld.shared.f32 {s}, [{s}+{d}];", .{ foth, r_smx, st * 4 });
            try b.linef("max.f32 {s}, {s}, {s};", .{ fo, fo, foth });
            try b.linef("st.shared.f32 [{s}], {s};", .{ r_smx, fo });
            try b.label(lbl);
            try b.line("bar.sync 0;");
        }
        // thread 0: scale = max(absmax/127, 1e-12); write act_scale[row] + broadcast.
        const lbl_sk = try b.newLabel("sk");
        const r_scaleaddr = try b.reg(.b32);
        const rd_srow = try b.reg(.b64);
        try b.linef("setp.ne.u32 {s}, {s}, 0;", .{ p_red, r_t });
        try b.linef("@{s} bra {s};", .{ p_red, lbl_sk });
        try b.linef("ld.shared.f32 {s}, [{s}+{d}];", .{ fsc, r_smem, SMAX_OFF }); // smax[0] = absmax
        try b.linef("div.rn.f32 {s}, {s}, 0f{X:0>8};", .{ fsc, fsc, maxq_hex }); // /127.0 (s8) or /7.0 (s4)
        try b.linef("max.f32 {s}, {s}, 0f2B8CBCCC;", .{ fsc, fsc }); // 1e-12 zero-guard
        try b.linef("add.u32 {s}, {s}, {d};", .{ r_scaleaddr, r_smem, SCALE_OFF });
        try b.linef("st.shared.f32 [{s}], {s};", .{ r_scaleaddr, fsc });
        try b.linef("mul.wide.u32 {s}, {s}, 4;", .{ rd_srow, r_row });
        try b.linef("add.s64 {s}, {s}, {s};", .{ rd_srow, rd_s, rd_srow });
        try b.linef("st.global.f32 [{s}], {s};", .{ rd_srow, fsc });
        try b.label(lbl_sk);
        try b.line("bar.sync 0;");
    } else {
        const rd_sin = try b.reg(.b64);
        try b.linef("mul.wide.u32 {s}, {s}, 4;", .{ rd_sin, r_row });
        try b.linef("add.s64 {s}, {s}, {s};", .{ rd_sin, rd_s, rd_sin });
        try b.linef("ld.global.f32 {s}, [{s}];", .{ fsc, rd_sin });
        // The whole-row path normalizes shared by 1/16 (the radix-4 FWHT's gain) before
        // taking the absmax, so the stored scale is against NORMALIZED values while the
        // shared here still holds raw ones. Fold the 16 into the scale rather than
        // re-walking shared to divide: a per-row constant, so it is one multiply.
        if (rotate) try b.linef("mul.f32 {s}, {s}, 0f41800000;", .{ fsc, fsc }); // *16
        const r_sca = try b.reg(.b32);
        try b.linef("add.u32 {s}, {s}, {d};", .{ r_sca, r_smem, SCALE_OFF });
        try b.linef("st.shared.f32 [{s}], {s};", .{ r_sca, fsc });
        try b.line("bar.sync 0;");
    }
    // ---- quantize + pack (round half away, clamp [-127,127]) ----
    const r_word = try b.reg(.b32);
    const r_out = try b.reg(.b32);
    const r_q = try b.reg(.b32);
    const fv = try b.reg(.f32);
    const fr = try b.reg(.f32);
    const fh = try b.reg(.f32);
    const rd_qrow = try b.reg(.b64);
    const r_ecol = try b.reg(.b32);
    const r_esha = try b.reg(row_rc);
    // scale broadcast
    try b.linef("ld.shared.f32 {s}, [{s}+{d}];", .{ fsc, r_smem, SCALE_OFF });
    // q row base = p_q + row*(cols/per_word)*4 bytes  (= row*cols for s8, row*cols/2 for s4)
    try b.linef("mul.wide.u32 {s}, {s}, {d};", .{ rd_qrow, r_row, (cols / per_word) * 4 });
    if (chunk != 0) {
        // BYTES per chunk, not elements: at `bits == 4` a chunk is chunk/2 bytes wide,
        // and stepping by `chunk` would write every chunk but the first past its row.
        try b.linef("mul.wide.u32 {s}, {s}, {d};", .{ rd_tmp, r_ch, chunk / per_word * 4 });
        try b.linef("add.s64 {s}, {s}, {s};", .{ rd_qrow, rd_qrow, rd_tmp });
    }
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd_qrow, rd_q, rd_qrow });
    {
        var i: usize = 0;
        while (i < word_iters) : (i += 1) {
            try b.linef("add.u32 {s}, {s}, {d};", .{ r_word, r_t, i * 256 });
            const lbl_wsk = if (guard_words) try b.newLabel("wsk") else "";
            if (guard_words) {
                const p_w = try b.reg(.pred);
                try b.linef("setp.ge.u32 {s}, {s}, {d};", .{ p_w, r_word, total_words });
                try b.linef("@{s} bra {s};", .{ p_w, lbl_wsk });
            }
            try b.linef("mov.u32 {s}, 0;", .{r_out});
            // element base col = word*per_word ; shared byte = smem + col*4
            try b.linef("shl.b32 {s}, {s}, {d};", .{ r_ecol, r_word, per_word_log2 });
            if (stage_global) {
                try b.linef("mul.wide.u32 {s}, {s}, 4;", .{ r_esha, r_ecol }); // byte = col*4
                try b.linef("add.s64 {s}, {s}, {s};", .{ r_esha, rd_rowbase, r_esha });
            } else {
                try b.linef("shl.b32 {s}, {s}, 2;", .{ r_esha, r_ecol }); // byte = col*4
                try b.linef("add.u32 {s}, {s}, {s};", .{ r_esha, r_esha, r_smem });
            }
            if (fp8) {
                // Two e4m3 pairs: cvt puts its first source in the high byte.
                const f = try b.regs(.f32, 4);
                const h = try b.regs(.b16, 2);
                for (0..4) |e| {
                    try b.linef("{s} {s}, [{s}+{d}];", .{ row_ld, f[e], r_esha, e * 4 });
                    try b.linef("div.rn.f32 {s}, {s}, {s};", .{ f[e], f[e], fsc });
                }
                try b.linef("cvt.rn.satfinite.e4m3x2.f32 {s}, {s}, {s};", .{ h[0], f[1], f[0] });
                try b.linef("cvt.rn.satfinite.e4m3x2.f32 {s}, {s}, {s};", .{ h[1], f[3], f[2] });
                try b.linef("mov.b32 {s}, {{{s}, {s}}};", .{ r_out, h[0], h[1] });
            }
            var kk: usize = 0;
            while (kk < per_word and !fp8) : (kk += 1) {
                try b.linef("{s} {s}, [{s}+{d}];", .{ row_ld, fv, r_esha, kk * 4 });
                try b.linef("div.rn.f32 {s}, {s}, {s};", .{ fr, fv, fsc });
                try b.linef("copysign.f32 {s}, {s}, 0f3F000000;", .{ fh, fr }); // copysign(0.5, r)
                try b.linef("add.f32 {s}, {s}, {s};", .{ fr, fr, fh });
                try b.linef("cvt.rzi.s32.f32 {s}, {s};", .{ r_q, fr }); // round half away
                try b.linef("max.s32 {s}, {s}, {d};", .{ r_q, r_q, minq });
                try b.linef("min.s32 {s}, {s}, {d};", .{ r_q, r_q, maxq });
                try b.linef("and.b32 {s}, {s}, {d};", .{ r_q, r_q, elt_mask });
                if (kk == 0) {
                    try b.linef("mov.b32 {s}, {s};", .{ r_out, r_q });
                } else {
                    try b.linef("shl.b32 {s}, {s}, {d};", .{ r_q, r_q, kk * bits });
                    try b.linef("or.b32 {s}, {s}, {s};", .{ r_out, r_out, r_q });
                }
            }
            // store word: qrow + word*4
            try b.linef("mul.wide.u32 {s}, {s}, 4;", .{ rd_tmp, r_word });
            try b.linef("add.s64 {s}, {s}, {s};", .{ rd_g, rd_qrow, rd_tmp });
            try b.linef("st.global.u32 [{s}], {s};", .{ rd_g, r_out });
            if (guard_words) try b.label(lbl_wsk);
        }
    }

    if (fp8) b.requires(fp8_need);
    return b.build(
        if (bq and chunk != 0)
            (if (bits == 4) (if (rotate) "bqdec4" else "bqdec4_nr") else if (rotate) "bqdec" else "bqdec_nr")
        else if (bq)
            (if (bits == 4) (if (rotate) "bqprep4" else "bqprep4_nr") else if (rotate) "bqprep" else "bqprep_nr")
        else if (fp8) "f8prep" else if (bits == 8) (if (rotate) "iprep" else "iprep_nr") else "i4prep",
        switch (@as(u2, @intFromBool(stage_global)) | @as(u2, @intFromBool(load.silu_mul)) << 1) {
            0 => "    .param .u64 p_x,\n    .param .u64 p_q,\n    .param .u64 p_s",
            1 => "    .param .u64 p_x,\n    .param .u64 p_q,\n    .param .u64 p_s,\n    .param .u64 p_rot",
            2 => "    .param .u64 p_x,\n    .param .u64 p_q,\n    .param .u64 p_s,\n    .param .u64 p_up",
            3 => "    .param .u64 p_x,\n    .param .u64 p_q,\n    .param .u64 p_s,\n    .param .u64 p_rot,\n    .param .u64 p_up",
        },
        ".extern .shared .align 16 .b8 smem[];",
    );
}

/// Elements the NVFP4 activation prep covers per scale word, and so the k step the
/// `nvf4` GEMM's scale layout advances by.
pub const nvf4_word_k = 64;

/// Bytes of the `nvf4` GEMM's scale words for `rows` (padded) rows of width `cols`,
/// including the step of padding its last prefetch reads.
pub fn nvf4ScaleBytes(rows: usize, cols: usize) usize {
    return (cols / nvf4_word_k + 1) * rows * 4;
}

/// NVFP4 activation quantization, one block of 256 threads per row (grid `m`), entry
/// `f4prep`: `g = absmax / (6 * 448)` per row into `p_s`, then per 16-element block
/// `scale = e4m3(block_absmax / (g * 6))` and `code = e2m1(x / (scale * g))`, both
/// rounded to nearest even and saturated by the hardware conversions, which is what
/// `ops.nvfp4.quantizeActRow` computes. Codes go to `p_q` [row][cols/2] HIGH nibble
/// first, the weight file's order (`ops/nvfp4.zig`); the mma reads the low nibble first,
/// but with both operands swapped alike it sums the same pairs inside each block. Scales
/// go to `p_sc` as `nvf4` words over `p_mpad` rows. An all-zero row takes g = 1, so its
/// block scales are 0 and its codes 0. Needs cols % 64 == 0.
pub fn buildNvf4Prep(alloc: std.mem.Allocator, in_dt: Dt) ![:0]u8 {
    var b = ptx.Builder.init(alloc);
    defer b.deinit();
    b.requires(fp4_need);
    const ib = in_dt.bytes();

    const rd = try b.regs(.b64, 7);
    const rd_x, const rd_q, const rd_sc, const rd_s, const rd_row, const rd_t, const rd_u = .{ rd[0], rd[1], rd[2], rd[3], rd[4], rd[5], rd[6] };
    const r = try b.regs(.b32, 10);
    const r_t, const r_row, const r_cols, const r_mpad, const r_nblk, const r_blk, const r_lane, const r_tmp, const r_w0, const r_w1 = .{ r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9] };
    const fx = try b.regs(.f32, 16);
    const f = try b.regs(.f32, 8);
    const f_amax, const f_bmax, const f_g, const f_6g, const f_s, const f_sd, const f_den, const f_o = .{ f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7] };
    const p = try b.regs(.pred, 2);
    const hw = try b.regs(.b32, 8);
    const h16 = try b.regs(.b16, 3);
    const q8 = try b.regs(.b8, 8);

    for ([_][]const u8{ "p_x", "p_q", "p_sc", "p_s" }, [_][]const u8{ rd_x, rd_q, rd_sc, rd_s }) |name, reg| {
        try b.linef("ld.param.u64 {s}, [{s}];", .{ reg, name });
        try b.linef("cvta.to.global.u64 {s}, {s};", .{ reg, reg });
    }
    try b.linef("ld.param.u32 {s}, [p_cols];", .{r_cols});
    try b.linef("ld.param.u32 {s}, [p_mpad];", .{r_mpad});
    try b.linef("mov.u32 {s}, %tid.x;", .{r_t});
    try b.linef("mov.u32 {s}, %ctaid.x;", .{r_row});
    try b.linef("shr.u32 {s}, {s}, 4;", .{ r_nblk, r_cols });
    try b.linef("mul.wide.u32 {s}, {s}, {s};", .{ rd_row, r_row, r_cols });
    try b.linef("mul.lo.u64 {s}, {s}, {d};", .{ rd_row, rd_row, ib });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd_row, rd_row, rd_x });

    // The 16 values of block `r_blk` as f32 into `fx`.
    const Load = struct {
        fn emit(bb: *ptx.Builder, dt: Dt, regs: anytype) !void {
            try bb.linef("mul.wide.u32 {s}, {s}, {d};", .{ regs.rd_t, regs.r_blk, 16 * dt.bytes() });
            try bb.linef("add.s64 {s}, {s}, {s};", .{ regs.rd_t, regs.rd_t, regs.rd_row });
            switch (dt) {
                .f32 => for (0..4) |v| try bb.linef("ld.global.v4.f32 {{{s}, {s}, {s}, {s}}}, [{s}+{d}];", .{ regs.fx[4 * v], regs.fx[4 * v + 1], regs.fx[4 * v + 2], regs.fx[4 * v + 3], regs.rd_t, 16 * v }),
                .f16, .bf16 => {
                    for (0..2) |v| try bb.linef("ld.global.v4.b32 {{{s}, {s}, {s}, {s}}}, [{s}+{d}];", .{ regs.hw[4 * v], regs.hw[4 * v + 1], regs.hw[4 * v + 2], regs.hw[4 * v + 3], regs.rd_t, 16 * v });
                    for (0..8) |w| {
                        const lo, const hi = .{ regs.fx[2 * w], regs.fx[2 * w + 1] };
                        if (dt == .f16) {
                            try bb.linef("mov.b32 {{{s}, {s}}}, {s};", .{ regs.h16[0], regs.h16[1], regs.hw[w] });
                            try bb.linef("cvt.f32.f16 {s}, {s};", .{ lo, regs.h16[0] });
                            try bb.linef("cvt.f32.f16 {s}, {s};", .{ hi, regs.h16[1] });
                        } else {
                            try bb.linef("shl.b32 {s}, {s}, 16;", .{ regs.r_tmp, regs.hw[w] });
                            try bb.linef("mov.b32 {s}, {s};", .{ lo, regs.r_tmp });
                            try bb.linef("and.b32 {s}, {s}, 0xFFFF0000;", .{ regs.r_tmp, regs.hw[w] });
                            try bb.linef("mov.b32 {s}, {s};", .{ hi, regs.r_tmp });
                        }
                    }
                },
            }
            try bb.linef("abs.f32 {s}, {s};", .{ regs.f_bmax, regs.fx[0] });
            for (regs.fx[1..]) |v| {
                try bb.linef("abs.f32 {s}, {s};", .{ regs.f_o, v });
                try bb.linef("max.f32 {s}, {s}, {s};", .{ regs.f_bmax, regs.f_bmax, regs.f_o });
            }
        }
    };
    const lregs = .{ .rd_t = rd_t, .r_blk = r_blk, .rd_row = rd_row, .fx = fx, .hw = hw, .h16 = h16, .r_tmp = r_tmp, .f_bmax = f_bmax, .f_o = f_o };

    // ---- pass 1: the row's absmax ----
    try b.linef("mov.f32 {s}, 0f00000000;", .{f_amax});
    try b.linef("mov.u32 {s}, {s};", .{ r_blk, r_t });
    try b.label("AMAX");
    try b.linef("setp.ge.u32 {s}, {s}, {s};", .{ p[0], r_blk, r_nblk });
    try b.linef("@{s} bra AMAX_DONE;", .{p[0]});
    try Load.emit(&b, in_dt, lregs);
    try b.linef("max.f32 {s}, {s}, {s};", .{ f_amax, f_amax, f_bmax });
    try b.linef("add.u32 {s}, {s}, 256;", .{ r_blk, r_blk });
    try b.line("bra AMAX;");
    try b.label("AMAX_DONE");
    for ([_]u32{ 16, 8, 4, 2, 1 }) |sh| {
        try b.linef("shfl.sync.bfly.b32 {s}, {s}, {d}, 31, 0xffffffff;", .{ f_o, f_amax, sh });
        try b.linef("max.f32 {s}, {s}, {s};", .{ f_amax, f_amax, f_o });
    }
    try b.linef("and.b32 {s}, {s}, 31;", .{ r_lane, r_t });
    try b.linef("setp.eq.u32 {s}, {s}, 0;", .{ p[0], r_lane });
    try b.linef("shr.u32 {s}, {s}, 5;", .{ r_tmp, r_t });
    try b.linef("shl.b32 {s}, {s}, 2;", .{ r_tmp, r_tmp });
    try b.linef("mov.u32 {s}, red;", .{r_w0});
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_tmp, r_tmp, r_w0 });
    try b.linef("@{s} st.shared.f32 [{s}], {s};", .{ p[0], r_tmp, f_amax });
    try b.line("bar.sync 0;");
    try b.linef("ld.shared.f32 {s}, [red];", .{f_amax});
    for (1..8) |w| {
        try b.linef("ld.shared.f32 {s}, [red+{d}];", .{ f_o, 4 * w });
        try b.linef("max.f32 {s}, {s}, {s};", .{ f_amax, f_amax, f_o });
    }
    try b.linef("div.rn.f32 {s}, {s}, 0f45280000;", .{ f_g, f_amax }); // 2688 = 6 * 448
    try b.linef("setp.eq.f32 {s}, {s}, 0f00000000;", .{ p[0], f_g });
    try b.linef("@{s} mov.f32 {s}, 0f3F800000;", .{ p[0], f_g });
    try b.linef("setp.eq.u32 {s}, {s}, 0;", .{ p[0], r_t });
    try b.linef("mul.wide.u32 {s}, {s}, 4;", .{ rd_t, r_row });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd_t, rd_t, rd_s });
    try b.linef("@{s} st.global.f32 [{s}], {s};", .{ p[0], rd_t, f_g });
    try b.linef("mul.rn.f32 {s}, {s}, 0f40C00000;", .{ f_6g, f_g });

    // ---- pass 2: block scales and codes ----
    try b.linef("mov.u32 {s}, {s};", .{ r_blk, r_t });
    try b.label("QUANT");
    try b.linef("setp.ge.u32 {s}, {s}, {s};", .{ p[0], r_blk, r_nblk });
    try b.linef("@{s} bra QUANT_DONE;", .{p[0]});
    try Load.emit(&b, in_dt, lregs);
    try b.linef("div.rn.f32 {s}, {s}, {s};", .{ f_s, f_bmax, f_6g });
    // The scale is the low byte; the high one encodes 0, so the two decoded halves sum
    // to the scale whichever half holds it.
    try b.linef("cvt.rn.satfinite.e4m3x2.f32 {s}, 0f00000000, {s};", .{ h16[2], f_s });
    try b.linef("cvt.rn.f16x2.e4m3x2 {s}, {s};", .{ r_tmp, h16[2] });
    try b.linef("mov.b32 {{{s}, {s}}}, {s};", .{ h16[0], h16[1], r_tmp });
    try b.linef("cvt.f32.f16 {s}, {s};", .{ f_sd, h16[0] });
    try b.linef("cvt.f32.f16 {s}, {s};", .{ f_o, h16[1] });
    try b.linef("add.f32 {s}, {s}, {s};", .{ f_sd, f_sd, f_o });
    try b.linef("mul.rn.f32 {s}, {s}, {s};", .{ f_den, f_sd, f_g });
    try b.linef("setp.eq.f32 {s}, {s}, 0f00000000;", .{ p[1], f_den });
    try b.linef("@{s} mov.f32 {s}, 0f3F800000;", .{ p[1], f_den });
    for (0..8) |j| {
        try b.linef("div.rn.f32 {s}, {s}, {s};", .{ fx[2 * j], fx[2 * j], f_den });
        try b.linef("div.rn.f32 {s}, {s}, {s};", .{ fx[2 * j + 1], fx[2 * j + 1], f_den });
        // The first operand lands in the HIGH nibble.
        try b.linef("cvt.rn.satfinite.e2m1x2.f32 {s}, {s}, {s};", .{ q8[j], fx[2 * j], fx[2 * j + 1] });
    }
    for ([_][]const u8{ r_w0, r_w1 }, 0..) |w, half| {
        try b.linef("mov.u32 {s}, 0;", .{w});
        for (0..4) |j| {
            try b.linef("cvt.u32.u8 {s}, {s};", .{ r_tmp, q8[4 * half + j] });
            try b.linef("and.b32 {s}, {s}, 255;", .{ r_tmp, r_tmp });
            try b.linef("shl.b32 {s}, {s}, {d};", .{ r_tmp, r_tmp, 8 * j });
            try b.linef("or.b32 {s}, {s}, {s};", .{ w, w, r_tmp });
        }
        // A zero block scale leaves every code 0.
        try b.linef("@{s} mov.u32 {s}, 0;", .{ p[1], w });
    }
    // codes: p_q + row * cols/2 + blk * 8
    try b.linef("shr.u32 {s}, {s}, 1;", .{ r_tmp, r_cols });
    try b.linef("mul.wide.u32 {s}, {s}, {s};", .{ rd_t, r_row, r_tmp });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd_t, rd_t, rd_q });
    try b.linef("mul.wide.u32 {s}, {s}, 8;", .{ rd_u, r_blk });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd_t, rd_t, rd_u });
    try b.linef("st.global.v2.u32 [{s}], {{{s}, {s}}};", .{ rd_t, r_w0, r_w1 });
    // scale: p_sc + ((blk/4) * mpad + row) * 4 + blk%4
    try b.linef("shr.u32 {s}, {s}, 2;", .{ r_tmp, r_blk });
    try b.linef("mad.lo.u32 {s}, {s}, {s}, {s};", .{ r_tmp, r_tmp, r_mpad, r_row });
    try b.linef("shl.b32 {s}, {s}, 2;", .{ r_tmp, r_tmp });
    try b.linef("and.b32 {s}, {s}, 3;", .{ r_lane, r_blk });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_tmp, r_tmp, r_lane });
    try b.linef("cvt.u64.u32 {s}, {s};", .{ rd_t, r_tmp });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd_t, rd_t, rd_sc });
    try b.linef("st.global.u8 [{s}], {s};", .{ rd_t, h16[2] });
    try b.linef("add.u32 {s}, {s}, 256;", .{ r_blk, r_blk });
    try b.line("bra QUANT;");
    try b.label("QUANT_DONE");
    return b.build("f4prep", "    .param .u64 p_x,\n    .param .u64 p_q,\n    .param .u64 p_sc,\n    .param .u64 p_s,\n    .param .u32 p_cols,\n    .param .u32 p_mpad", ".shared .align 4 .b8 red[32];");
}

/// dynamic-shared byte requirement for a prep launch (bit-width-independent:
/// the FWHT runs on the f32 activations in shared regardless of output bits).
pub fn prepSharedBytes(cols: usize, stage_global: bool) usize {
    // With the row in global memory only the 256-float abs-max reduction and the
    // one-slot scale broadcast stay in shared, so the width stops mattering.
    return (if (stage_global) 0 else cols * 4) + 256 * 4 + 256;
}

/// Whether a `cols`-wide prep has to stage its row in global memory, given the
/// device's opt-in dynamic-shared limit.
pub fn prepNeedsGlobalStage(cols: usize, shared_limit: usize) bool {
    return prepSharedBytes(cols, false) > shared_limit;
}

/// int8 rescale: y[i][j] = f32(acc_s32[i][j]) * act_scale[i] * weight_scale[j] (+ bias[j]),
/// y stored at `out`, the bias added before the one rounding. acc is [m][rows] s32; a
/// null `p_bias` adds nothing. grid ceil(total/256), block 256. Entry `irescale`.
pub fn irescalePtx(comptime out: Dt) [:0]const u8 {
    const store = switch (out) {
        .f32 =>
        \\    add.s64 %rd11, %rd2, %rd5;
        \\    st.global.f32 [%rd11], %f4;
        ,
        .f16 =>
        \\    cvt.rn.f16.f32 %h0, %f4;
        \\    mul.wide.u32 %rd12, %r6, 2;
        \\    add.s64 %rd11, %rd2, %rd12;
        \\    st.global.b16 [%rd11], %h0;
        ,
        // Round to nearest even by integer add, as `dual.bf16Bits` does.
        .bf16 =>
        \\    mov.b32 %r10, %f4;
        \\    shr.u32 %r11, %r10, 16;
        \\    and.b32 %r11, %r11, 1;
        \\    add.u32 %r11, %r11, 32767;
        \\    add.u32 %r10, %r10, %r11;
        \\    mov.b32 {%h1, %h0}, %r10;
        \\    mul.wide.u32 %rd12, %r6, 2;
        \\    add.s64 %rd11, %rd2, %rd12;
        \\    st.global.b16 [%rd11], %h0;
        ,
    };
    return ptx.preamble ++
        \\.visible .entry irescale(
        \\    .param .u64 p_acc,
        \\    .param .u64 p_y,
        \\    .param .u64 p_as,
        \\    .param .u64 p_ws,
        \\    .param .u32 p_rows,
        \\    .param .u32 p_total,
        \\    .param .u64 p_bias
        \\)
        \\{
        \\    .reg .pred %p<2>;
        \\    .reg .b32 %r<12>;
        \\    .reg .f32 %f<5>;
        \\    .reg .b16 %h<2>;
        \\    .reg .b64 %rd<16>;
        \\    ld.param.u64 %rd1, [p_acc];
        \\    ld.param.u64 %rd2, [p_y];
        \\    ld.param.u64 %rd3, [p_as];
        \\    ld.param.u64 %rd4, [p_ws];
        \\    ld.param.u32 %r1, [p_rows];
        \\    ld.param.u32 %r2, [p_total];
        \\    mov.u32 %r3, %ctaid.x;
        \\    mov.u32 %r4, %ntid.x;
        \\    mov.u32 %r5, %tid.x;
        \\    mad.lo.s32 %r6, %r3, %r4, %r5;
        \\    setp.ge.u32 %p1, %r6, %r2;
        \\    @%p1 bra DONE;
        \\    div.u32 %r7, %r6, %r1;
        \\    rem.u32 %r8, %r6, %r1;
        \\    cvta.to.global.u64 %rd1, %rd1;
        \\    cvta.to.global.u64 %rd2, %rd2;
        \\    cvta.to.global.u64 %rd3, %rd3;
        \\    cvta.to.global.u64 %rd4, %rd4;
        \\    mul.wide.u32 %rd5, %r6, 4;
        \\    add.s64 %rd6, %rd1, %rd5;
        \\    ld.global.s32 %r9, [%rd6];
        \\    cvt.rn.f32.s32 %f1, %r9;
        \\    mul.wide.u32 %rd7, %r7, 4;
        \\    add.s64 %rd8, %rd3, %rd7;
        \\    ld.global.f32 %f2, [%rd8];
        \\    mul.wide.u32 %rd9, %r8, 4;
        \\    add.s64 %rd10, %rd4, %rd9;
        \\    ld.global.f32 %f3, [%rd10];
        \\    mul.f32 %f4, %f1, %f2;
        \\    mul.f32 %f4, %f4, %f3;
        \\    ld.param.u64 %rd13, [p_bias];
        \\    setp.eq.u64 %p0, %rd13, 0;
        \\    @%p0 bra SCALED;
        \\    cvta.to.global.u64 %rd13, %rd13;
        \\    add.s64 %rd14, %rd13, %rd9;
        \\    ld.global.f32 %f3, [%rd14];
        \\    add.rn.f32 %f4, %f4, %f3;
        \\SCALED:
        \\
    ++ store ++ "\n" ++
        \\DONE:
        \\    ret;
        \\}
        \\
    ;
}

/// f16 tensor-core GEMM: C[m][n] (f32) = A(f16)[m][k] @ B(f16)[n][k]^T. The
/// attention building block (scores = Q@K^T; P@V with V pre-transposed). Same
/// 128x128 tile / 2x2 warps / 128 accumulators as the int8 GEMM, but mma.m16n8k16
/// f16->f32, K_STEP=32 (2 substeps of 16), f16 static shared. Bit-comparable to
/// an f16-rounded CPU reference. Requires m%128==0, n%128==0, k%32==0. Entry
/// `hgemm`. block 128, grid (n/128, m/128).
/// f16 tensor-core GEMM C[m][n] = A[m][k] @ B[n][k]ᵀ (128×128 tile, 4×8 warp
/// register tile, k stepped 32 through shared). Three modes threaded via flags:
///   batched, gid.z selects an independent GEMM (per-head strides p_sa/sb/sc);
///     the C-store also folds a scalar p_scale into the accumulators (used by the
///     scores GEMM to prefold the softmax scale so f16 S can't overflow).
///   c_f16, store C as f16 (scores->softmax path; halves the S write).
///   attnout, the FUSED attention output: A operand is the raw scores S (f16),
///     and during A-staging each element is turned into a softmax probability
///     P[q][j] = exp2((S[q][j]-max[q])*log2e)*inv[q] (pad keys j≥seq -> 0), read
///     from the per-row MD={max,1/sum} table (`softmax_md_f16`). This eliminates
///     the P materialization entirely (no P write in softmax, no P read here),
///     the Vulkan-parity win. attnout implies batched; C is f32; p_scale is 1.
///   a_f32, (attnout only) the scores S are f32, not packed f16. Needed
///     because the Flux/Z-Image VAE's attention logits reach 9.95e6, 152x past
///     f16's ceiling, and even in range f16's quantum up there is ~8000 against a
///     softmax whose differences are O(1). P itself stays f16, it is a probability
///     in [0,1], so only the LOAD and A's pointer arithmetic change, and the MMA is
///     untouched. B keeps its f16 stride, hence the separate A registers below.
pub fn buildHgemm(alloc: std.mem.Allocator, batched: bool, c_f16: bool, attnout: bool, bf16: bool, use_ldmatrix: bool, a_f32: bool) ![:0]u8 {
    return buildHgemmMode(alloc, batched, c_f16, attnout, bf16, use_ldmatrix, a_f32, false, null);
}

/// `hgemm` with the epilogue a linear wants: `C[m][co] = acc * p_scale + p_bias[col]`
/// stored at `out` into a tight row stride `p_co`, rows below `p_m` and columns below
/// `p_co` only, so the caller's buffer needs no padding. The grid still covers
/// `[m_pad][n]` and A/B are still padded to the tile. Entry `hgemm_epi`.
pub fn buildHgemmEpi(alloc: std.mem.Allocator, bf16: bool, out: Dt) ![:0]u8 {
    return buildHgemmMode(alloc, false, false, false, bf16, true, false, false, out);
}

/// Grouped f16 GEMM for routed experts: grid.y indexes a table of 128-row
/// activation tiles, each `hgemmGroup`-packed as (expert, row count, row
/// offset). The tile's B operand is expert `e`'s [n][k] slice of one contiguous
/// f16 weight group, its A rows start at `offset` (rows past `count` are read
/// but never stored), and C rows are stored only below `count`. Entry
/// `hgemm_experts`; params are hgemm's plus `p_groups`.
pub fn buildHgemmExperts(alloc: std.mem.Allocator) ![:0]u8 {
    return buildHgemmMode(alloc, false, false, false, false, true, false, true, null);
}

/// Pack one `hgemm_experts` tile: expert < 256, 1 <= count <= 128, offset < 65536.
pub fn hgemmGroup(expert: usize, count: usize, offset: usize) u32 {
    std.debug.assert(expert < 256 and count >= 1 and count <= 128 and offset < (1 << 16));
    return @as(u32, @intCast(expert)) | (@as(u32, @intCast(count - 1)) << 8) | (@as(u32, @intCast(offset)) << 16);
}

fn buildHgemmMode(alloc: std.mem.Allocator, batched: bool, c_f16: bool, attnout: bool, bf16: bool, use_ldmatrix: bool, a_f32: bool, experts: bool, epi: ?Dt) ![:0]u8 {
    std.debug.assert(!a_f32 or attnout);
    std.debug.assert(!experts or (!batched and !attnout and !c_f16));
    std.debug.assert(epi == null or (!batched and !attnout and !c_f16 and !experts));
    const BM = 128;
    const KSTEP = 32;
    const MT = 4;
    const NT = 8;
    const KS = KSTEP / 16; // 2 substeps of k=16
    const BS_BASE = BM * KSTEP * 2; // bytes (f16): 128*32*2 = 8192
    const SH_BYTES = 2 * BM * KSTEP * 2; // 16384

    var b = ptx.Builder.init(alloc);
    defer b.deinit();

    const acc = try b.regs(.f32, MT * NT * 4);
    const af = try b.regs(.b32, MT * 4); // 2 f16 each
    const bf = try b.regs(.b32, NT * 2);

    const rd_a = try b.reg(.b64);
    const rd_b = try b.reg(.b64);
    const rd_c = try b.reg(.b64);
    const r_n = try b.reg(.b32);
    const r_k = try b.reg(.b32);
    const f_scale = if (batched) try b.reg(.f32) else "";
    try b.linef("ld.param.u64 {s}, [p_a];", .{rd_a});
    try b.linef("ld.param.u64 {s}, [p_b];", .{rd_b});
    try b.linef("ld.param.u64 {s}, [p_c];", .{rd_c});
    try b.linef("ld.param.u32 {s}, [p_n];", .{r_n});
    try b.linef("ld.param.u32 {s}, [p_k];", .{r_k});
    // scores prefold: the C accumulators are multiplied by p_scale before store,
    // so the f16-C path stores scale*(Q*K). The true score can exceed f16's 65504
    // max (large qk-norm weights -> Inf -> NaN in softmax); the f32 accumulator
    // holds the true value and the scaled store stays in range. PV passes 1.0.
    if (batched) try b.linef("ld.param.f32 {s}, [p_scale];", .{f_scale});
    try b.linef("cvta.to.global.u64 {s}, {s};", .{ rd_a, rd_a });
    try b.linef("cvta.to.global.u64 {s}, {s};", .{ rd_b, rd_b });
    try b.linef("cvta.to.global.u64 {s}, {s};", .{ rd_c, rd_c });

    // Batched variant: gid.z selects an independent GEMM; offset each base
    // pointer by gid.z * per-head stride (element strides passed as params;
    // 64-bit math so 48-head × mpad² offsets don't overflow). A/B are f16
    // (×2 bytes), C is f32 (×4 bytes).
    if (batched) {
        const r_z = try b.reg(.b32);
        const r_st = try b.reg(.b32);
        const rd_off = try b.reg(.b64);
        try b.linef("mov.u32 {s}, %ctaid.z;", .{r_z});
        try b.linef("ld.param.u32 {s}, [p_sa];", .{r_st});
        try b.linef("mul.wide.u32 {s}, {s}, {s};", .{ rd_off, r_z, r_st });
        try b.linef("shl.b64 {s}, {s}, {d};", .{ rd_off, rd_off, @as(usize, if (a_f32) 2 else 1) });
        try b.linef("add.s64 {s}, {s}, {s};", .{ rd_a, rd_a, rd_off });
        try b.linef("ld.param.u32 {s}, [p_sb];", .{r_st});
        try b.linef("mul.wide.u32 {s}, {s}, {s};", .{ rd_off, r_z, r_st });
        try b.linef("shl.b64 {s}, {s}, 1;", .{ rd_off, rd_off });
        try b.linef("add.s64 {s}, {s}, {s};", .{ rd_b, rd_b, rd_off });
        try b.linef("ld.param.u32 {s}, [p_sc];", .{r_st});
        try b.linef("mul.wide.u32 {s}, {s}, {s};", .{ rd_off, r_z, r_st });
        try b.linef("shl.b64 {s}, {s}, {d};", .{ rd_off, rd_off, @as(usize, if (c_f16) 1 else 2) });
        try b.linef("add.s64 {s}, {s}, {s};", .{ rd_c, rd_c, rd_off });
    }

    // attnout: read the MD (max/inv-sum) table + seq + per-head MD row stride,
    // and the log2e / 0 constants used by the per-element exp transform below.
    var rd_md: []const u8 = undefined;
    var r_seq: []const u8 = undefined;
    var r_mds: []const u8 = undefined;
    var r_mds1: []const u8 = undefined;
    var r_zz: []const u8 = undefined;
    var r_l2e: []const u8 = undefined;
    var f_zero: []const u8 = undefined;
    var r_qbase: []const u8 = undefined;
    var r_cbase: []const u8 = undefined;
    var r_lim: []const u8 = undefined;
    if (attnout) {
        rd_md = try b.reg(.b64);
        r_seq = try b.reg(.b32);
        r_mds = try b.reg(.b32);
        r_mds1 = try b.reg(.b32);
        r_zz = try b.reg(.b32);
        r_l2e = try b.reg(.f32);
        f_zero = try b.reg(.f32);
        r_qbase = try b.reg(.b32);
        r_cbase = try b.reg(.b32);
        r_lim = try b.reg(.b32);
        try b.linef("ld.param.u64 {s}, [p_md];", .{rd_md});
        try b.linef("cvta.to.global.u64 {s}, {s};", .{ rd_md, rd_md });
        try b.linef("ld.param.u32 {s}, [p_seq];", .{r_seq});
        try b.linef("ld.param.u32 {s}, [p_cbase];", .{r_cbase});
        try b.linef("ld.param.u32 {s}, [p_mds];", .{r_mds});
        try b.linef("sub.u32 {s}, {s}, 1;", .{ r_mds1, r_mds }); // mpad-1 (clamp)
        try b.linef("mov.u32 {s}, %ctaid.z;", .{r_zz}); // head index
        try b.linef("mov.f32 {s}, 0f3FB8AA3B;", .{r_l2e});
        try b.linef("mov.f32 {s}, 0f00000000;", .{f_zero});
    }

    const r_t = try b.reg(.b32);
    const r_rowq = try b.reg(.b32);
    const r_kq = try b.reg(.b32);
    const r_lane = try b.reg(.b32);
    const r_warp = try b.reg(.b32);
    const r_wm = try b.reg(.b32);
    const r_wn = try b.reg(.b32);
    const r_gid = try b.reg(.b32);
    const r_tf = try b.reg(.b32);
    const r_row0 = try b.reg(.b32);
    const r_col0 = try b.reg(.b32);
    try b.linef("mov.u32 {s}, %tid.x;", .{r_t});
    try b.linef("shr.u32 {s}, {s}, 4;", .{ r_rowq, r_t }); // t>>4 (16 u32/row)
    try b.linef("and.b32 {s}, {s}, 15;", .{ r_kq, r_t });
    try b.linef("and.b32 {s}, {s}, 31;", .{ r_lane, r_t });
    try b.linef("shr.u32 {s}, {s}, 5;", .{ r_warp, r_t });
    try b.linef("and.b32 {s}, {s}, 1;", .{ r_wm, r_warp });
    try b.linef("shr.u32 {s}, {s}, 1;", .{ r_wn, r_warp });
    try b.linef("shr.u32 {s}, {s}, 2;", .{ r_gid, r_lane });
    try b.linef("and.b32 {s}, {s}, 3;", .{ r_tf, r_lane });
    try b.linef("mov.u32 {s}, %ctaid.x;", .{r_col0});
    try b.linef("shl.b32 {s}, {s}, 7;", .{ r_col0, r_col0 });
    const r_cnt = if (experts) try b.reg(.b32) else "";
    if (experts) {
        const rd_g = try b.reg(.b64);
        const r_g = try b.reg(.b32);
        const rd_nk = try b.reg(.b64);
        try b.linef("ld.param.u64 {s}, [p_groups];", .{rd_g});
        try b.linef("cvta.to.global.u64 {s}, {s};", .{ rd_g, rd_g });
        try b.linef("mov.u32 {s}, %ctaid.y;", .{r_g});
        try b.linef("mul.wide.u32 {s}, {s}, 4;", .{ rd_nk, r_g });
        try b.linef("add.s64 {s}, {s}, {s};", .{ rd_g, rd_g, rd_nk });
        try b.linef("ld.global.u32 {s}, [{s}];", .{ r_g, rd_g });
        try b.linef("shr.u32 {s}, {s}, 16;", .{ r_row0, r_g });
        try b.linef("shr.u32 {s}, {s}, 8;", .{ r_cnt, r_g });
        try b.linef("and.b32 {s}, {s}, 0xff;", .{ r_cnt, r_cnt });
        try b.linef("add.u32 {s}, {s}, 1;", .{ r_cnt, r_cnt });
        try b.linef("and.b32 {s}, {s}, 0xff;", .{ r_g, r_g }); // expert
        try b.linef("mul.wide.u32 {s}, {s}, {s};", .{ rd_nk, r_n, r_k });
        try b.linef("cvt.u64.u32 {s}, {s};", .{ rd_g, r_g });
        try b.linef("mul.lo.u64 {s}, {s}, {s};", .{ rd_nk, rd_nk, rd_g });
        try b.linef("shl.b64 {s}, {s}, 1;", .{ rd_nk, rd_nk });
        try b.linef("add.s64 {s}, {s}, {s};", .{ rd_b, rd_b, rd_nk });
    } else {
        try b.linef("mov.u32 {s}, %ctaid.y;", .{r_row0});
        try b.linef("shl.b32 {s}, {s}, 7;", .{ r_row0, r_row0 });
    }
    // attnout: q of the first-staged A row (i=0) = row0 + rowq (rowq = t>>4).
    if (attnout) try b.linef("add.u32 {s}, {s}, {s};", .{ r_qbase, r_row0, r_rowq });

    // staging global byte pointers. row/col in f16; each u32 = 2 f16 = 4 bytes.
    // A base = rd_a + ((row0+rowq)*k + kq*2)*2 ; advance 8 rows = 16*k bytes.
    const r_arow = try b.reg(.b32);
    const r_kq2 = try b.reg(.b32);
    const rd_tmp = try b.reg(.b64);
    const rd_abase = try b.reg(.b64);
    const rd_bbase = try b.reg(.b64);
    const rd_8k = try b.reg(.b64);
    const rd_8k_a = if (a_f32) try b.reg(.b64) else rd_8k;
    try b.linef("shl.b32 {s}, {s}, 1;", .{ r_kq2, r_kq }); // kq*2 (f16 col)
    try b.linef("mul.wide.u32 {s}, {s}, 16;", .{ rd_8k, r_k }); // 8 rows * k f16 * 2 bytes
    // A's element size differs from B's under `a_f32`, so it needs its own row
    // step and k offset, B stays f16 either way.
    if (a_f32) try b.linef("mul.wide.u32 {s}, {s}, 32;", .{ rd_8k_a, r_k });
    // A
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_arow, r_row0, r_rowq });
    try b.linef("mul.wide.u32 {s}, {s}, {s};", .{ rd_tmp, r_arow, r_k });
    try b.linef("cvt.u64.u32 {s}, {s};", .{ rd_abase, r_kq2 });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd_tmp, rd_tmp, rd_abase }); // (row0+rowq)*k + kq2
    try b.linef("shl.b64 {s}, {s}, {d};", .{ rd_tmp, rd_tmp, @as(usize, if (a_f32) 2 else 1) });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd_abase, rd_a, rd_tmp });
    // B
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_arow, r_col0, r_rowq });
    try b.linef("mul.wide.u32 {s}, {s}, {s};", .{ rd_tmp, r_arow, r_k });
    try b.linef("cvt.u64.u32 {s}, {s};", .{ rd_bbase, r_kq2 });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd_tmp, rd_tmp, rd_bbase });
    try b.linef("shl.b64 {s}, {s}, 1;", .{ rd_tmp, rd_tmp });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd_bbase, rd_b, rd_tmp });

    const r_smem = try b.reg(.b32);
    const r_shA = try b.reg(.b32);
    const r_shB = try b.reg(.b32);
    try b.linef("mov.u32 {s}, smem;", .{r_smem});
    try b.linef("shl.b32 {s}, {s}, 2;", .{ r_shA, r_t }); // t*4 (u32 slot)
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_shA, r_shA, r_smem });
    try b.linef("add.u32 {s}, {s}, {d};", .{ r_shB, r_shA, BS_BASE });

    // fragment lane bases (bytes): row*64 (=32 f16*2) + tf*4.
    const r_asl = try b.reg(.b32);
    const r_bsl = try b.reg(.b32);
    const r_tmp = try b.reg(.b32);
    // XOR-swizzle mask for the ldmatrix path (bits [4:6], keyed on row&7); 0 when
    // off. Same permutation as buildIgemmPipe (rows are 64B apart here too:
    // KSTEP=32 f16 * 2B). Applied to the st.shared store offset and the ldmatrix
    // read offset -> pure permutation of shared, bit-exact, conflict-free reads.
    const r_lmask = try b.reg(.b32);
    try b.linef("mov.u32 {s}, 0;", .{r_lmask});
    if (!use_ldmatrix) {
        try b.linef("shl.b32 {s}, {s}, 6;", .{ r_tmp, r_wm });
        try b.linef("add.u32 {s}, {s}, {s};", .{ r_tmp, r_tmp, r_gid });
        try b.linef("mul.lo.u32 {s}, {s}, 64;", .{ r_asl, r_tmp }); // row*64 bytes
        try b.linef("shl.b32 {s}, {s}, 2;", .{ r_tmp, r_tf }); // tf*4
        try b.linef("add.u32 {s}, {s}, {s};", .{ r_asl, r_asl, r_tmp });
        try b.linef("add.u32 {s}, {s}, {s};", .{ r_asl, r_asl, r_smem });
        try b.linef("shl.b32 {s}, {s}, 6;", .{ r_tmp, r_wn });
        try b.linef("add.u32 {s}, {s}, {s};", .{ r_tmp, r_tmp, r_gid });
        try b.linef("mul.lo.u32 {s}, {s}, 64;", .{ r_bsl, r_tmp });
        try b.linef("shl.b32 {s}, {s}, 2;", .{ r_tmp, r_tf });
        try b.linef("add.u32 {s}, {s}, {s};", .{ r_bsl, r_bsl, r_tmp });
        try b.linef("add.u32 {s}, {s}, {s};", .{ r_bsl, r_bsl, r_smem });
        try b.linef("add.u32 {s}, {s}, {d};", .{ r_bsl, r_bsl, BS_BASE });
    } else {
        // ldmatrix.x4 (A) / .x2 (B) lane bases. matrix = lane>>3, row = lane&7.
        //   A: row_within = (lane&7) + (matrix&1)*8 ; col_byte = (matrix&2)*8
        //   B (col-major [n][k]): row = lane&7 ; col_byte = (lane&8)<<1
        const r_l8 = try b.reg(.b32);
        const r_mtx = try b.reg(.b32);
        const r_colb = try b.reg(.b32);
        try b.linef("and.b32 {s}, {s}, 7;", .{ r_l8, r_lane });
        try b.linef("shr.u32 {s}, {s}, 3;", .{ r_mtx, r_lane });
        // A row_within
        try b.linef("and.b32 {s}, {s}, 1;", .{ r_asl, r_mtx });
        try b.linef("shl.b32 {s}, {s}, 3;", .{ r_asl, r_asl });
        try b.linef("add.u32 {s}, {s}, {s};", .{ r_asl, r_asl, r_l8 });
        try b.linef("shl.b32 {s}, {s}, 6;", .{ r_tmp, r_wm }); // wm*64 rows
        try b.linef("add.u32 {s}, {s}, {s};", .{ r_asl, r_asl, r_tmp });
        try b.linef("mul.lo.u32 {s}, {s}, 64;", .{ r_asl, r_asl }); // *64 bytes/row
        try b.linef("and.b32 {s}, {s}, 2;", .{ r_colb, r_mtx });
        try b.linef("shl.b32 {s}, {s}, 3;", .{ r_colb, r_colb }); // 0 or 16
        try b.linef("add.u32 {s}, {s}, {s};", .{ r_asl, r_asl, r_colb });
        try b.linef("add.u32 {s}, {s}, {s};", .{ r_asl, r_asl, r_smem });
        // B
        try b.linef("shl.b32 {s}, {s}, 6;", .{ r_tmp, r_wn }); // wn*64 rows
        try b.linef("add.u32 {s}, {s}, {s};", .{ r_tmp, r_tmp, r_l8 });
        try b.linef("mul.lo.u32 {s}, {s}, 64;", .{ r_bsl, r_tmp });
        try b.linef("and.b32 {s}, {s}, 8;", .{ r_colb, r_lane });
        try b.linef("shl.b32 {s}, {s}, 1;", .{ r_colb, r_colb }); // 0 or 16
        try b.linef("add.u32 {s}, {s}, {s};", .{ r_bsl, r_bsl, r_colb });
        try b.linef("add.u32 {s}, {s}, {s};", .{ r_bsl, r_bsl, r_smem });
        try b.linef("add.u32 {s}, {s}, {d};", .{ r_bsl, r_bsl, BS_BASE });
        // read mask = (lane&7)<<4
        try b.linef("shl.b32 {s}, {s}, 4;", .{ r_lmask, r_l8 });
        // write swizzle: XOR (rowq&7)<<4 into both shared store bases (rowq=t>>4=
        // row&7 of the staged row; constant across the i*512 chunk advance).
        try b.linef("shl.b32 {s}, {s}, 4;", .{ r_colb, r_rowq }); // rowq<<4 (rowq is 0..7)
        try b.linef("xor.b32 {s}, {s}, {s};", .{ r_shA, r_shA, r_colb });
        try b.linef("xor.b32 {s}, {s}, {s};", .{ r_shB, r_shB, r_colb });
    }

    for (acc) |r| try b.linef("mov.f32 {s}, 0f00000000;", .{r});

    const r_k0 = try b.reg(.b32);
    const rd_ap = try b.reg(.b64);
    const rd_bp = try b.reg(.b64);
    const rd_k0 = try b.reg(.b64);
    const r_tA = try b.reg(.b32);
    const r_tB = try b.reg(.b32);
    const r_lda = try b.reg(.b32); // swizzled ldmatrix address temp
    const p0 = try b.reg(.pred);
    // attnout: per-element exp-transform temporaries (declared once, reused).
    var r_j0: []const u8 = undefined;
    var r_j1: []const u8 = undefined;
    var p_j0: []const u8 = undefined;
    var p_j1: []const u8 = undefined;
    var r_qi: []const u8 = undefined;
    var r_mdrow: []const u8 = undefined;
    var rd_mdp: []const u8 = undefined;
    var f_m: []const u8 = undefined;
    var f_inv: []const u8 = undefined;
    var rs_lo: []const u8 = undefined;
    var rs_hi: []const u8 = undefined;
    var f_x0: []const u8 = undefined;
    var f_x1: []const u8 = undefined;
    var f_p0: []const u8 = undefined;
    var f_p1: []const u8 = undefined;
    if (attnout) {
        r_j0 = try b.reg(.b32);
        r_j1 = try b.reg(.b32);
        p_j0 = try b.reg(.pred);
        p_j1 = try b.reg(.pred);
        r_qi = try b.reg(.b32);
        r_mdrow = try b.reg(.b32);
        rd_mdp = try b.reg(.b64);
        f_m = try b.reg(.f32);
        f_inv = try b.reg(.f32);
        rs_lo = try b.reg(.b16);
        rs_hi = try b.reg(.b16);
        f_x0 = try b.reg(.f32);
        f_x1 = try b.reg(.f32);
        f_p0 = try b.reg(.f32);
        f_p1 = try b.reg(.f32);
    }
    try b.linef("mov.u32 {s}, 0;", .{r_k0});
    try b.label("HLOOP");
    try b.linef("mul.wide.u32 {s}, {s}, 2;", .{ rd_k0, r_k0 }); // k0 f16 -> bytes
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd_ap, rd_abase, rd_k0 });
    // f32 A: the same element offset is twice the bytes.
    if (a_f32) try b.linef("add.s64 {s}, {s}, {s};", .{ rd_ap, rd_ap, rd_k0 });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd_bp, rd_bbase, rd_k0 });
    if (attnout) {
        // key columns of this k-slab's A pair: j0 = k0 + kq*2, j1 = j0+1 (constant
        // across the row-advancing i-loop); the per-row key limit below zeroes
        // pad keys j>=seq and, causally, keys past the row's position.
        try b.linef("add.u32 {s}, {s}, {s};", .{ r_j0, r_k0, r_kq2 });
        try b.linef("add.u32 {s}, {s}, 1;", .{ r_j1, r_j0 });
    }
    var i: usize = 0;
    while (i < 16) : (i += 1) {
        // f32 scores arrive as a PAIR of f32 (8 B; the base is 8-aligned because
        // `k` is a multiple of 128 and `kq2` is even), so the f16 unpack below is
        // skipped and `f_x0`/`f_x1` are loaded directly.
        if (a_f32) {
            try b.linef("ld.global.v2.f32 {{{s}, {s}}}, [{s}];", .{ f_x0, f_x1, rd_ap });
        } else {
            try b.linef("ld.global.u32 {s}, [{s}];", .{ r_tA, rd_ap });
        }
        if (attnout) {
            // this iteration's A row q = qbase + i*8 (clamp to mpad-1 so the MD read
            // for redundant/pad staging rows stays in-bounds); load {max, 1/sum}.
            try b.linef("add.u32 {s}, {s}, {d};", .{ r_qi, r_qbase, i * 8 });
            try b.linef("min.u32 {s}, {s}, {s};", .{ r_qi, r_qi, r_mds1 });
            // keys this row may see: min(seq, cbase + q); non-causal cbase is huge
            try b.linef("add.u32 {s}, {s}, {s};", .{ r_lim, r_qi, r_cbase });
            try b.linef("min.u32 {s}, {s}, {s};", .{ r_lim, r_lim, r_seq });
            try b.linef("setp.lt.u32 {s}, {s}, {s};", .{ p_j0, r_j0, r_lim });
            try b.linef("setp.lt.u32 {s}, {s}, {s};", .{ p_j1, r_j1, r_lim });
            try b.linef("mad.lo.u32 {s}, {s}, {s}, {s};", .{ r_mdrow, r_zz, r_mds, r_qi });
            try b.linef("mul.wide.u32 {s}, {s}, 8;", .{ rd_mdp, r_mdrow });
            try b.linef("add.s64 {s}, {s}, {s};", .{ rd_mdp, rd_md, rd_mdp });
            try b.linef("ld.global.f32 {s}, [{s}];", .{ f_m, rd_mdp });
            try b.linef("ld.global.f32 {s}, [{s}+4];", .{ f_inv, rd_mdp });
            // P = exp2((S-max)*log2e)*inv, then repack to f16 for the MMA, P is a
            // probability in [0,1], so f16 is exact there whatever S's range was.
            if (!a_f32) {
                try b.linef("mov.b32 {{{s}, {s}}}, {s};", .{ rs_lo, rs_hi, r_tA });
                try b.linef("cvt.f32.f16 {s}, {s};", .{ f_x0, rs_lo });
                try b.linef("cvt.f32.f16 {s}, {s};", .{ f_x1, rs_hi });
            }
            try b.linef("sub.f32 {s}, {s}, {s}; mul.f32 {s}, {s}, {s}; ex2.approx.f32 {s}, {s}; mul.f32 {s}, {s}, {s};", .{ f_p0, f_x0, f_m, f_p0, f_p0, r_l2e, f_p0, f_p0, f_p0, f_p0, f_inv });
            try b.linef("sub.f32 {s}, {s}, {s}; mul.f32 {s}, {s}, {s}; ex2.approx.f32 {s}, {s}; mul.f32 {s}, {s}, {s};", .{ f_p1, f_x1, f_m, f_p1, f_p1, r_l2e, f_p1, f_p1, f_p1, f_p1, f_inv });
            try b.linef("selp.f32 {s}, {s}, {s}, {s};", .{ f_p0, f_p0, f_zero, p_j0 });
            try b.linef("selp.f32 {s}, {s}, {s}, {s};", .{ f_p1, f_p1, f_zero, p_j1 });
            try b.linef("cvt.rn.f16.f32 {s}, {s};", .{ rs_lo, f_p0 });
            try b.linef("cvt.rn.f16.f32 {s}, {s};", .{ rs_hi, f_p1 });
            try b.linef("mov.b32 {s}, {{{s}, {s}}};", .{ r_tA, rs_lo, rs_hi });
        }
        try b.linef("st.shared.u32 [{s}+{d}], {s};", .{ r_shA, i * 512, r_tA });
        try b.linef("ld.global.u32 {s}, [{s}];", .{ r_tB, rd_bp });
        try b.linef("st.shared.u32 [{s}+{d}], {s};", .{ r_shB, i * 512, r_tB });
        try b.linef("add.s64 {s}, {s}, {s};", .{ rd_ap, rd_ap, rd_8k_a });
        try b.linef("add.s64 {s}, {s}, {s};", .{ rd_bp, rd_bp, rd_8k });
    }
    try b.line("bar.sync 0;");
    var ks: usize = 0;
    while (ks < KS) : (ks += 1) {
        var mi: usize = 0;
        while (mi < MT) : (mi += 1) {
            const o = mi * 1024 + ks * 32; // mi*16 rows*64B + ks*16 f16*2B
            if (use_ldmatrix) {
                // f16/bf16 are natively b16 -> ldmatrix.x4.b16 lands the exact
                // {a0,a1,a2,a3} m16n8k16 fragment. XOR-swizzle the address.
                try b.linef("add.u32 {s}, {s}, {d};", .{ r_lda, r_asl, o });
                try b.linef("xor.b32 {s}, {s}, {s};", .{ r_lda, r_lda, r_lmask });
                try b.linef("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{s}, {s}, {s}, {s}}}, [{s}];", .{
                    af[mi * 4 + 0], af[mi * 4 + 1], af[mi * 4 + 2], af[mi * 4 + 3], r_lda,
                });
            } else {
                try b.linef("ld.shared.b32 {s}, [{s}+{d}];", .{ af[mi * 4 + 0], r_asl, o });
                try b.linef("ld.shared.b32 {s}, [{s}+{d}];", .{ af[mi * 4 + 1], r_asl, o + 512 });
                try b.linef("ld.shared.b32 {s}, [{s}+{d}];", .{ af[mi * 4 + 2], r_asl, o + 16 });
                try b.linef("ld.shared.b32 {s}, [{s}+{d}];", .{ af[mi * 4 + 3], r_asl, o + 528 });
            }
        }
        var nj: usize = 0;
        while (nj < NT) : (nj += 1) {
            const o = nj * 512 + ks * 32;
            if (use_ldmatrix) {
                try b.linef("add.u32 {s}, {s}, {d};", .{ r_lda, r_bsl, o });
                try b.linef("xor.b32 {s}, {s}, {s};", .{ r_lda, r_lda, r_lmask });
                try b.linef("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {{{s}, {s}}}, [{s}];", .{
                    bf[nj * 2 + 0], bf[nj * 2 + 1], r_lda,
                });
            } else {
                try b.linef("ld.shared.b32 {s}, [{s}+{d}];", .{ bf[nj * 2 + 0], r_bsl, o });
                try b.linef("ld.shared.b32 {s}, [{s}+{d}];", .{ bf[nj * 2 + 1], r_bsl, o + 16 });
            }
        }
        mi = 0;
        while (mi < MT) : (mi += 1) {
            nj = 0;
            while (nj < NT) : (nj += 1) {
                const a = acc[(mi * NT + nj) * 4 ..][0..4];
                try b.linef("mma.sync.aligned.m16n8k16.row.col.f32.{s}.{s}.f32 {{{s},{s},{s},{s}}}, {{{s},{s},{s},{s}}}, {{{s},{s}}}, {{{s},{s},{s},{s}}};", .{
                    if (bf16) "bf16" else "f16", if (bf16) "bf16" else "f16",
                    a[0],                        a[1],
                    a[2],                        a[3],
                    af[mi * 4 + 0],              af[mi * 4 + 1],
                    af[mi * 4 + 2],              af[mi * 4 + 3],
                    bf[nj * 2 + 0],              bf[nj * 2 + 1],
                    a[0],                        a[1],
                    a[2],                        a[3],
                });
            }
        }
    }
    try b.line("bar.sync 0;");
    try b.linef("add.u32 {s}, {s}, {d};", .{ r_k0, r_k0, KSTEP });
    try b.linef("setp.lt.u32 {s}, {s}, {s};", .{ p0, r_k0, r_k });
    try b.linef("@{s} bra HLOOP;", .{p0});

    // store C [m][n]: f32 (4 B) or, for the scores->softmax path, f16 (2 B), the
    // accumulators are f32 and converted at store, halving the S write + softmax
    // read traffic (the memory-bound cost at large seq). elem = C element size.
    const elem: usize = if (c_f16) 2 else 4;
    const r_crow = try b.reg(.b32);
    const r_ccol = try b.reg(.b32);
    const rd_8n4 = try b.reg(.b64);
    const rh = try b.regs(.b16, 4);
    try b.linef("shl.b32 {s}, {s}, 6;", .{ r_crow, r_wm });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_crow, r_crow, r_row0 });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_crow, r_crow, r_gid });
    try b.linef("shl.b32 {s}, {s}, 6;", .{ r_ccol, r_wn });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_ccol, r_ccol, r_col0 });
    try b.linef("shl.b32 {s}, {s}, 1;", .{ r_tmp, r_tf });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_ccol, r_ccol, r_tmp });
    try b.linef("mul.wide.u32 {s}, {s}, {d};", .{ rd_8n4, r_n, 8 * elem }); // 8-row byte stride
    const r_row_mi = try b.reg(.b32);
    const r_idx = try b.reg(.b32);
    const rd_cp = try b.reg(.b64);
    const rd_cp2 = try b.reg(.b64);
    const p_lo = if (experts) try b.reg(.pred) else "";
    const p_hi = if (experts) try b.reg(.pred) else "";
    const r_loc = if (experts) try b.reg(.b32) else "";
    const g_lo = if (experts) try alloc.print("@{s} ", .{p_lo}) else "";
    defer if (experts) alloc.free(g_lo);
    const g_hi = if (experts) try alloc.print("@{s} ", .{p_hi}) else "";
    defer if (experts) alloc.free(g_hi);
    if (epi) |od| return hgemmEpiStore(alloc, &b, od, acc, r_crow, r_ccol, rd_c, SH_BYTES);
    var mi2: usize = 0;
    while (mi2 < MT) : (mi2 += 1) {
        try b.linef("add.u32 {s}, {s}, {d};", .{ r_row_mi, r_crow, mi2 * 16 });
        if (experts) {
            // tile-local row of this lane's two C rows vs the expert's count
            try b.linef("sub.u32 {s}, {s}, {s};", .{ r_loc, r_row_mi, r_row0 });
            try b.linef("setp.lt.u32 {s}, {s}, {s};", .{ p_lo, r_loc, r_cnt });
            try b.linef("add.u32 {s}, {s}, 8;", .{ r_loc, r_loc });
            try b.linef("setp.lt.u32 {s}, {s}, {s};", .{ p_hi, r_loc, r_cnt });
        }
        var nj: usize = 0;
        while (nj < NT) : (nj += 1) {
            const a = acc[(mi2 * NT + nj) * 4 ..][0..4];
            try b.linef("mad.lo.u32 {s}, {s}, {s}, {s};", .{ r_idx, r_row_mi, r_n, r_ccol });
            try b.linef("add.u32 {s}, {s}, {d};", .{ r_idx, r_idx, nj * 8 });
            try b.linef("mul.wide.u32 {s}, {s}, {d};", .{ rd_cp, r_idx, elem });
            try b.linef("add.s64 {s}, {s}, {s};", .{ rd_cp, rd_c, rd_cp });
            if (batched) {
                // fold the (scores) scale into the accumulator before store.
                for (a) |ai| try b.linef("mul.f32 {s}, {s}, {s};", .{ ai, ai, f_scale });
            }
            if (c_f16) {
                try b.linef("cvt.rn.f16.f32 {s}, {s};", .{ rh[0], a[0] });
                try b.linef("cvt.rn.f16.f32 {s}, {s};", .{ rh[1], a[1] });
                try b.linef("cvt.rn.f16.f32 {s}, {s};", .{ rh[2], a[2] });
                try b.linef("cvt.rn.f16.f32 {s}, {s};", .{ rh[3], a[3] });
                try b.linef("st.global.b16 [{s}], {s};", .{ rd_cp, rh[0] });
                try b.linef("st.global.b16 [{s}+2], {s};", .{ rd_cp, rh[1] });
                try b.linef("add.s64 {s}, {s}, {s};", .{ rd_cp2, rd_cp, rd_8n4 });
                try b.linef("st.global.b16 [{s}], {s};", .{ rd_cp2, rh[2] });
                try b.linef("st.global.b16 [{s}+2], {s};", .{ rd_cp2, rh[3] });
                continue;
            }
            try b.linef("{s}st.global.f32 [{s}], {s};", .{ g_lo, rd_cp, a[0] });
            try b.linef("{s}st.global.f32 [{s}+4], {s};", .{ g_lo, rd_cp, a[1] });
            try b.linef("add.s64 {s}, {s}, {s};", .{ rd_cp2, rd_cp, rd_8n4 });
            try b.linef("{s}st.global.f32 [{s}], {s};", .{ g_hi, rd_cp2, a[2] });
            try b.linef("{s}st.global.f32 [{s}+4], {s};", .{ g_hi, rd_cp2, a[3] });
        }
    }

    const shared_decl = try alloc.print(".shared .align 16 .b8 smem[{d}];", .{SH_BYTES});
    defer alloc.free(shared_decl);
    const name = if (experts) "hgemm_experts" else if (attnout and a_f32) "hgemm_attnout_a32" else if (attnout) "hgemm_attnout" else if (batched and c_f16) "hgemm_batched_c16" else if (batched) "hgemm_batched" else "hgemm";
    const batched_params = "    .param .u64 p_a,\n    .param .u64 p_b,\n    .param .u64 p_c,\n    .param .u32 p_n,\n    .param .u32 p_k,\n    .param .u32 p_sa,\n    .param .u32 p_sb,\n    .param .u32 p_sc,\n    .param .f32 p_scale";
    return b.build(
        name,
        if (attnout)
            batched_params ++ ",\n    .param .u64 p_md,\n    .param .u32 p_seq,\n    .param .u32 p_mds,\n    .param .u32 p_cbase"
        else if (batched)
            batched_params
        else if (experts)
            "    .param .u64 p_a,\n    .param .u64 p_b,\n    .param .u64 p_c,\n    .param .u32 p_n,\n    .param .u32 p_k,\n    .param .u64 p_groups"
        else
            "    .param .u64 p_a,\n    .param .u64 p_b,\n    .param .u64 p_c,\n    .param .u32 p_n,\n    .param .u32 p_k",
        shared_decl,
    );
}

/// `buildHgemmEpi`'s C store, from the warp's first C row and column on.
fn hgemmEpiStore(alloc: std.mem.Allocator, b: *ptx.Builder, out: Dt, acc: []const []const u8, r_crow: []const u8, r_ccol: []const u8, rd_c: []const u8, sh_bytes: usize) ![:0]u8 {
    const MT = 4;
    const NT = 8;
    const elem = out.bytes();
    const rd_bias = try b.reg(.b64);
    const r_m = try b.reg(.b32);
    const r_co = try b.reg(.b32);
    const f_mul = try b.reg(.f32);
    try b.linef("ld.param.u64 {s}, [p_bias];", .{rd_bias});
    try b.linef("cvta.to.global.u64 {s}, {s};", .{ rd_bias, rd_bias });
    try b.linef("ld.param.u32 {s}, [p_m];", .{r_m});
    try b.linef("ld.param.u32 {s}, [p_co];", .{r_co});
    try b.linef("ld.param.f32 {s}, [p_scale];", .{f_mul});
    const rd_8r = try b.reg(.b64);
    try b.linef("mul.wide.u32 {s}, {s}, {d};", .{ rd_8r, r_co, 8 * elem });
    const r_row = try b.reg(.b32);
    const r_row8 = try b.reg(.b32);
    const r_col = try b.reg(.b32);
    const r_col1 = try b.reg(.b32);
    const r_idx = try b.reg(.b32);
    const rd_cp = try b.reg(.b64);
    const rd_cp8 = try b.reg(.b64);
    const rd_bp = try b.reg(.b64);
    const p_r = try b.regs(.pred, 2);
    const p_c = try b.regs(.pred, 2);
    const p_st = try b.regs(.pred, 4);
    const f_b = try b.regs(.f32, 2);
    const f_v = try b.reg(.f32);
    const r_h = try b.reg(.b16);
    var mi2: usize = 0;
    while (mi2 < MT) : (mi2 += 1) {
        try b.linef("add.u32 {s}, {s}, {d};", .{ r_row, r_crow, mi2 * 16 });
        try b.linef("add.u32 {s}, {s}, 8;", .{ r_row8, r_row });
        try b.linef("setp.lt.u32 {s}, {s}, {s};", .{ p_r[0], r_row, r_m });
        try b.linef("setp.lt.u32 {s}, {s}, {s};", .{ p_r[1], r_row8, r_m });
        var nj: usize = 0;
        while (nj < NT) : (nj += 1) {
            const a = acc[(mi2 * NT + nj) * 4 ..][0..4];
            try b.linef("add.u32 {s}, {s}, {d};", .{ r_col, r_ccol, nj * 8 });
            try b.linef("add.u32 {s}, {s}, 1;", .{ r_col1, r_col });
            try b.linef("setp.lt.u32 {s}, {s}, {s};", .{ p_c[0], r_col, r_co });
            try b.linef("setp.lt.u32 {s}, {s}, {s};", .{ p_c[1], r_col1, r_co });
            for (0..2) |ri| for (0..2) |ci| try b.linef("and.pred {s}, {s}, {s};", .{ p_st[ri * 2 + ci], p_r[ri], p_c[ci] });
            try b.linef("mul.wide.u32 {s}, {s}, 4;", .{ rd_bp, r_col });
            try b.linef("add.s64 {s}, {s}, {s};", .{ rd_bp, rd_bias, rd_bp });
            try b.linef("mov.f32 {s}, 0f00000000;", .{f_b[0]});
            try b.linef("mov.f32 {s}, 0f00000000;", .{f_b[1]});
            try b.linef("@{s} ld.global.f32 {s}, [{s}];", .{ p_c[0], f_b[0], rd_bp });
            try b.linef("@{s} ld.global.f32 {s}, [{s}+4];", .{ p_c[1], f_b[1], rd_bp });
            try b.linef("mad.lo.u32 {s}, {s}, {s}, {s};", .{ r_idx, r_row, r_co, r_col });
            try b.linef("mul.wide.u32 {s}, {s}, {d};", .{ rd_cp, r_idx, elem });
            try b.linef("add.s64 {s}, {s}, {s};", .{ rd_cp, rd_c, rd_cp });
            try b.linef("add.s64 {s}, {s}, {s};", .{ rd_cp8, rd_cp, rd_8r });
            // acc[0..1] are row r, columns c and c+1; acc[2..3] are row r+8.
            for (0..4) |e| {
                const at = if (e < 2) rd_cp else rd_cp8;
                const off = (e % 2) * elem;
                // Two roundings, not an fma: `bias_compact`'s arithmetic, to the bit.
                try b.linef("mul.rn.f32 {s}, {s}, {s};", .{ f_v, a[e], f_mul });
                try b.linef("add.rn.f32 {s}, {s}, {s};", .{ f_v, f_v, f_b[e % 2] });
                switch (out) {
                    .f32 => try b.linef("@{s} st.global.f32 [{s}+{d}], {s};", .{ p_st[e], at, off, f_v }),
                    .f16, .bf16 => {
                        try b.linef("cvt.rn.{s}.f32 {s}, {s};", .{ if (out == .bf16) "bf16" else "f16", r_h, f_v });
                        try b.linef("@{s} st.global.b16 [{s}+{d}], {s};", .{ p_st[e], at, off, r_h });
                    },
                }
            }
        }
    }
    const shared_decl = try alloc.print(".shared .align 16 .b8 smem[{d}];", .{sh_bytes});
    defer alloc.free(shared_decl);
    return b.build("hgemm_epi", "    .param .u64 p_a,\n    .param .u64 p_b,\n    .param .u64 p_c,\n    .param .u32 p_n,\n    .param .u32 p_k,\n    .param .u64 p_bias,\n    .param .u32 p_m,\n    .param .u32 p_co,\n    .param .f32 p_scale", shared_decl);
}

/// Query rows per `flash_attn` block (grid.x = ceil(seq_q / flash_bm)).
pub const flash_bm = 64;

/// Head widths `buildFlashAttn` takes: the swizzle needs at least 8 16-byte chunks
/// per row, and past 128 the score, Q and O fragments no longer fit in registers.
pub fn flashAttnHd(hd: usize) bool {
    return hd == 64 or hd == 128;
}

/// Fused tensor-core attention, FA2-style. A block of 4 warps owns `flash_bm` query
/// rows of one head (16 per warp) and streams K/V through shared memory in 64-row
/// tiles; scores, the online-softmax max/sum and O stay in f32 registers, so nothing
/// the size of seq_q x seq_kv is ever written. Q/K/V are read in place from
/// `[seq][heads][hd]` at `in_dt` (f16 or bf16, also the MMA type) and O is written in
/// place at `out_dt`. Rows of key `j` for query `q` are kept when `j < min(seq_kv, q +
/// cbase)`; GQA head `h` reads KV head `h / group`.
///
/// Pipeline: K of tile j+1 loads (cp.async) during tile j's softmax and P@V, V of
/// tile j+1 during tile j+1's Q@K. Shared rows are 16-byte chunks XOR-swizzled by
/// `row & 7`, identically on the cp.async store and every ldmatrix read.
///
/// Entry `flash_attn`, grid (ceil(seq_q / flash_bm), n_heads), 128 threads. Params:
/// q, k, v, o pointers; seq_q, seq_kv; Q/O and K/V row strides in elements; group;
/// scale * log2(e); cbase.
pub fn buildFlashAttn(alloc: std.mem.Allocator, hd: usize, in_dt: Dt, out_dt: Dt) ![:0]u8 {
    std.debug.assert(flashAttnHd(hd) and in_dt != .f32);
    const BM = flash_bm;
    const BN = 64;
    const ROWB = hd * 2;
    const CH = hd / 8;
    const STEP = 128 / CH; // tile rows one pass of the block's cp.async covers
    const NIT = BM * CH / 128; // cp.async per thread per tile (BM == BN)
    const KT = hd / 16; // k-steps of Q@K^T
    const NS = BN / 8; // score n-tiles per warp
    const ND = hd / 8; // output n-tiles per warp
    const K_OFF = BM * ROWB;
    const V_OFF = K_OFF + BN * ROWB;
    const SH = V_OFF + BN * ROWB;
    const ty = if (in_dt == .bf16) "bf16" else "f16";
    const oel: usize = out_dt.bytes();

    var b = ptx.Builder.init(alloc);
    defer b.deinit();
    b.tuning = ".maxntid 128, 1, 1";

    const rd_q = try b.reg(.b64);
    const rd_k = try b.reg(.b64);
    const rd_v = try b.reg(.b64);
    const rd_o = try b.reg(.b64);
    const r_sq = try b.reg(.b32);
    const r_skv = try b.reg(.b32);
    const r_qs = try b.reg(.b32);
    const r_kvs = try b.reg(.b32);
    const r_grp = try b.reg(.b32);
    const f_sl2 = try b.reg(.f32);
    const r_cb = try b.reg(.b32);
    inline for (.{ .{ rd_q, "p_q" }, .{ rd_k, "p_k" }, .{ rd_v, "p_v" }, .{ rd_o, "p_o" } }) |p| {
        try b.linef("ld.param.u64 {s}, [{s}];", .{ p[0], p[1] });
        try b.linef("cvta.to.global.u64 {s}, {s};", .{ p[0], p[0] });
    }
    inline for (.{ .{ r_sq, "p_sq" }, .{ r_skv, "p_skv" }, .{ r_qs, "p_qs" }, .{ r_kvs, "p_kvs" }, .{ r_grp, "p_grp" }, .{ r_cb, "p_cb" } }) |p|
        try b.linef("ld.param.u32 {s}, [{s}];", .{ p[0], p[1] });
    try b.linef("ld.param.f32 {s}, [p_sl2];", .{f_sl2});

    const r_t = try b.reg(.b32);
    const r_lane = try b.reg(.b32);
    const r_warp = try b.reg(.b32);
    const r_gid = try b.reg(.b32);
    const r_tf = try b.reg(.b32);
    const r_h = try b.reg(.b32);
    const r_q0 = try b.reg(.b32);
    const r_tmp = try b.reg(.b32);
    const r_tmp2 = try b.reg(.b32);
    const rd_tmp = try b.reg(.b64);
    try b.linef("mov.u32 {s}, %tid.x;", .{r_t});
    try b.linef("and.b32 {s}, {s}, 31;", .{ r_lane, r_t });
    try b.linef("shr.u32 {s}, {s}, 5;", .{ r_warp, r_t });
    try b.linef("shr.u32 {s}, {s}, 2;", .{ r_gid, r_lane });
    try b.linef("and.b32 {s}, {s}, 3;", .{ r_tf, r_lane });
    try b.linef("mov.u32 {s}, %ctaid.y;", .{r_h});
    try b.linef("mov.u32 {s}, %ctaid.x;", .{r_q0});
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_q0, r_q0, BM });

    // Head bases: Q/O at head h, K/V at h / group.
    const rd_qh = try b.reg(.b64);
    const rd_kh = try b.reg(.b64);
    const rd_vh = try b.reg(.b64);
    const rd_oh = try b.reg(.b64);
    try b.linef("mul.wide.u32 {s}, {s}, {d};", .{ rd_tmp, r_h, hd * 2 });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd_qh, rd_q, rd_tmp });
    try b.linef("mul.wide.u32 {s}, {s}, {d};", .{ rd_tmp, r_h, hd * oel });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd_oh, rd_o, rd_tmp });
    try b.linef("div.u32 {s}, {s}, {s};", .{ r_tmp, r_h, r_grp });
    try b.linef("mul.wide.u32 {s}, {s}, {d};", .{ rd_tmp, r_tmp, hd * 2 });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd_kh, rd_k, rd_tmp });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd_vh, rd_v, rd_tmp });

    // Loader: thread t copies chunk t % CH of tile rows t / CH + i * STEP. STEP is a
    // multiple of 8, so the swizzle `chunk ^ (row & 7)` is the same for every i.
    const r_smem = try b.reg(.b32);
    const r_lr0 = try b.reg(.b32);
    const r_lc = try b.reg(.b32);
    const r_lsw = try b.reg(.b32);
    try b.linef("mov.u32 {s}, smem;", .{r_smem});
    try b.linef("shr.u32 {s}, {s}, {d};", .{ r_lr0, r_t, std.math.log2_int(usize, CH) });
    try b.linef("and.b32 {s}, {s}, {d};", .{ r_lc, r_t, CH - 1 });
    try b.linef("and.b32 {s}, {s}, 7;", .{ r_tmp, r_lr0 });
    try b.linef("xor.b32 {s}, {s}, {s};", .{ r_tmp, r_tmp, r_lc });
    try b.linef("shl.b32 {s}, {s}, 4;", .{ r_tmp, r_tmp });
    try b.linef("mad.lo.u32 {s}, {s}, {d}, {s};", .{ r_lsw, r_lr0, ROWB, r_tmp });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_lsw, r_lsw, r_smem });
    // Global byte offset of (row r0, chunk c) and of STEP rows, per stride.
    const rd_lq = try b.reg(.b64);
    const rd_lkv = try b.reg(.b64);
    const rd_stq = try b.reg(.b64);
    const rd_stkv = try b.reg(.b64);
    const rd_tkv = try b.reg(.b64);
    const rd_cc = try b.reg(.b64);
    try b.linef("mul.wide.u32 {s}, {s}, 16;", .{ rd_cc, r_lc });
    try b.linef("mul.wide.u32 {s}, {s}, {s};", .{ rd_lq, r_lr0, r_qs });
    try b.linef("shl.b64 {s}, {s}, 1;", .{ rd_lq, rd_lq });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd_lq, rd_lq, rd_cc });
    try b.linef("mul.wide.u32 {s}, {s}, {s};", .{ rd_lkv, r_lr0, r_kvs });
    try b.linef("shl.b64 {s}, {s}, 1;", .{ rd_lkv, rd_lkv });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd_lkv, rd_lkv, rd_cc });
    try b.linef("mul.wide.u32 {s}, {s}, {d};", .{ rd_stq, r_qs, STEP * 2 });
    try b.linef("mul.wide.u32 {s}, {s}, {d};", .{ rd_stkv, r_kvs, STEP * 2 });
    try b.linef("mul.wide.u32 {s}, {s}, {d};", .{ rd_tkv, r_kvs, BN * 2 });

    const Load = struct {
        bb: *ptx.Builder,
        rr: []const u8,
        sz: []const u8,
        cur: []const u8,
        src: []const u8,
        p: []const u8,
        nit: usize,
        rows: usize,
        rowb: usize,

        /// cp.async one tile: rows `row` + i * `rows` of `ptr` (+ i * `step`) into
        /// shared `dst`, zero-filling rows at or past `lim`, which read `safe` instead.
        fn emit(l: @This(), dst: []const u8, ptr: []const u8, row: []const u8, lim: []const u8, step: []const u8, safe: []const u8) !void {
            try l.bb.linef("mov.b64 {s}, {s};", .{ l.cur, ptr });
            for (0..l.nit) |i| {
                try l.bb.linef("add.u32 {s}, {s}, {d};", .{ l.rr, row, i * l.rows });
                try l.bb.linef("setp.lt.u32 {s}, {s}, {s};", .{ l.p, l.rr, lim });
                try l.bb.linef("selp.u32 {s}, 16, 0, {s};", .{ l.sz, l.p });
                try l.bb.linef("selp.b64 {s}, {s}, {s}, {s};", .{ l.src, l.cur, safe, l.p });
                try l.bb.linef("cp.async.cg.shared.global [{s}+{d}], [{s}], 16, {s};", .{ dst, i * l.rows * l.rowb, l.src, l.sz });
                if (i + 1 < l.nit) try l.bb.linef("add.s64 {s}, {s}, {s};", .{ l.cur, l.cur, step });
            }
        }
    };
    const ld: Load = .{
        .bb = &b,
        .rr = try b.reg(.b32),
        .sz = try b.reg(.b32),
        .cur = try b.reg(.b64),
        .src = try b.reg(.b64),
        .p = try b.reg(.pred),
        .nit = NIT,
        .rows = STEP,
        .rowb = ROWB,
    };

    // Q tile and K/V tile 0.
    const r_dq = try b.reg(.b32);
    const r_dk = try b.reg(.b32);
    const r_dv = try b.reg(.b32);
    const rd_kp = try b.reg(.b64);
    const rd_vp = try b.reg(.b64);
    const r_krow = try b.reg(.b32);
    try b.linef("add.u32 {s}, {s}, {d};", .{ r_dk, r_lsw, K_OFF });
    try b.linef("add.u32 {s}, {s}, {d};", .{ r_dv, r_lsw, V_OFF });
    try b.linef("mov.u32 {s}, {s};", .{ r_dq, r_lsw });
    try b.linef("mul.wide.u32 {s}, {s}, {s};", .{ rd_tmp, r_q0, r_qs });
    try b.linef("shl.b64 {s}, {s}, 1;", .{ rd_tmp, rd_tmp });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd_tmp, rd_tmp, rd_lq });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd_tmp, rd_tmp, rd_qh });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_tmp, r_q0, r_lr0 });
    try ld.emit(r_dq, rd_tmp, r_tmp, r_sq, rd_stq, rd_qh);
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd_kp, rd_kh, rd_lkv });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd_vp, rd_vh, rd_lkv });
    try b.linef("mov.u32 {s}, {s};", .{ r_krow, r_lr0 });
    try ld.emit(r_dk, rd_kp, r_krow, r_skv, rd_stkv, rd_kh);
    try b.line("cp.async.commit_group;");
    try ld.emit(r_dv, rd_vp, r_krow, r_skv, rd_stkv, rd_vh);
    try b.line("cp.async.commit_group;");

    // ldmatrix lane bases. Q (A, x4) and V (B, x4.trans) address row (lane&7) +
    // ((lane>>3)&1)*8 at chunk +(lane>>4); K (B, x4) row (lane&7) + ((lane>>4)&1)*8
    // at chunk +((lane>>3)&1). Every one of these rows has row&7 == lane&7.
    const r_l7 = try b.reg(.b32);
    const r_b3 = try b.reg(.b32);
    const r_b4 = try b.reg(.b32);
    const r_yq = try b.reg(.b32); // swizzled chunk byte offset for Q and V
    const r_yk = try b.reg(.b32); // ... for K
    const r_qa = try b.reg(.b32);
    const r_ka = try b.reg(.b32);
    const r_va = try b.reg(.b32);
    try b.linef("and.b32 {s}, {s}, 7;", .{ r_l7, r_lane });
    try b.linef("bfe.u32 {s}, {s}, 3, 1;", .{ r_b3, r_lane });
    try b.linef("bfe.u32 {s}, {s}, 4, 1;", .{ r_b4, r_lane });
    try b.linef("xor.b32 {s}, {s}, {s};", .{ r_yq, r_b4, r_l7 });
    try b.linef("shl.b32 {s}, {s}, 4;", .{ r_yq, r_yq });
    try b.linef("xor.b32 {s}, {s}, {s};", .{ r_yk, r_b3, r_l7 });
    try b.linef("shl.b32 {s}, {s}, 4;", .{ r_yk, r_yk });
    // Q/V row = l7 + b3*8; K row = l7 + b4*8.
    try b.linef("mad.lo.u32 {s}, {s}, 8, {s};", .{ r_tmp, r_b3, r_l7 });
    try b.linef("mad.lo.u32 {s}, {s}, {d}, {s};", .{ r_va, r_tmp, ROWB, r_smem });
    try b.linef("add.u32 {s}, {s}, {d};", .{ r_va, r_va, V_OFF });
    try b.linef("mad.lo.u32 {s}, {s}, 16, {s};", .{ r_tmp2, r_warp, r_tmp });
    try b.linef("mad.lo.u32 {s}, {s}, {d}, {s};", .{ r_qa, r_tmp2, ROWB, r_smem });
    try b.linef("mad.lo.u32 {s}, {s}, 8, {s};", .{ r_tmp, r_b4, r_l7 });
    try b.linef("mad.lo.u32 {s}, {s}, {d}, {s};", .{ r_ka, r_tmp, ROWB, r_smem });
    try b.linef("add.u32 {s}, {s}, {d};", .{ r_ka, r_ka, K_OFF });

    // Q fragments, once.
    const qa = try b.regs(.b32, KT * 4);
    try b.line("cp.async.wait_group 1;");
    try b.line("bar.sync 0;");
    for (0..KT) |kk| {
        try b.linef("xor.b32 {s}, {s}, {d};", .{ r_tmp, r_yq, kk * 32 });
        try b.linef("add.u32 {s}, {s}, {s};", .{ r_tmp, r_tmp, r_qa });
        try b.linef("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{s}, {s}, {s}, {s}}}, [{s}];", .{ qa[kk * 4], qa[kk * 4 + 1], qa[kk * 4 + 2], qa[kk * 4 + 3], r_tmp });
    }

    // Row state: rows A = q0 + warp*16 + gid and B = A + 8.
    const r_qA = try b.reg(.b32);
    const r_limA = try b.reg(.b32);
    const r_limB = try b.reg(.b32);
    const r_blim = try b.reg(.b32);
    const r_ntile = try b.reg(.b32);
    try b.linef("mad.lo.u32 {s}, {s}, 16, {s};", .{ r_qA, r_warp, r_gid });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_qA, r_qA, r_q0 });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_limA, r_qA, r_cb });
    try b.linef("min.u32 {s}, {s}, {s};", .{ r_limA, r_limA, r_skv });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_limB, r_qA, r_cb });
    try b.linef("add.u32 {s}, {s}, 8;", .{ r_limB, r_limB });
    try b.linef("min.u32 {s}, {s}, {s};", .{ r_limB, r_limB, r_skv });
    // The block's first row has the smallest limit, its last row the largest.
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_blim, r_q0, r_cb });
    try b.linef("min.u32 {s}, {s}, {s};", .{ r_blim, r_blim, r_skv });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_ntile, r_q0, r_cb });
    try b.linef("add.u32 {s}, {s}, {d};", .{ r_ntile, r_ntile, BM - 1 });
    try b.linef("min.u32 {s}, {s}, {s};", .{ r_ntile, r_ntile, r_skv });
    try b.linef("add.u32 {s}, {s}, {d};", .{ r_ntile, r_ntile, BN - 1 });
    try b.linef("shr.u32 {s}, {s}, {d};", .{ r_ntile, r_ntile, std.math.log2_int(usize, BN) });

    const sacc = try b.regs(.f32, NS * 4);
    const oacc = try b.regs(.f32, ND * 4);
    const pa = try b.regs(.b32, BN / 16 * 4);
    const kb = try b.regs(.b32, 4);
    const f_mA = try b.reg(.f32);
    const f_mB = try b.reg(.f32);
    const f_lA = try b.reg(.f32);
    const f_lB = try b.reg(.f32);
    const f_tA = try b.reg(.f32);
    const f_tB = try b.reg(.f32);
    const f_aA = try b.reg(.f32);
    const f_aB = try b.reg(.f32);
    const f_x = try b.reg(.f32);
    const f_nsl2 = try b.reg(.f32);
    const f_ninf = try b.reg(.f32);
    for (oacc) |r| try b.linef("mov.f32 {s}, 0f00000000;", .{r});
    try b.linef("mov.f32 {s}, 0fFF800000;", .{f_ninf});
    try b.linef("mov.f32 {s}, {s};", .{ f_mA, f_ninf });
    try b.linef("mov.f32 {s}, {s};", .{ f_mB, f_ninf });
    try b.linef("mov.f32 {s}, 0f00000000;", .{f_lA});
    try b.linef("mov.f32 {s}, 0f00000000;", .{f_lB});
    try b.linef("neg.f32 {s}, {s};", .{ f_nsl2, f_sl2 });

    const r_j = try b.reg(.b32);
    const r_kv0 = try b.reg(.b32);
    const r_dA = try b.reg(.b32);
    const r_dB = try b.reg(.b32);
    const p_more = try b.reg(.pred);
    const p_m = try b.reg(.pred);
    try b.linef("mov.u32 {s}, 0;", .{r_j});
    try b.linef("mov.u32 {s}, 0;", .{r_kv0});

    try b.label("FA_LOOP");
    try b.linef("add.u32 {s}, {s}, 1;", .{ r_tmp, r_j });
    try b.linef("setp.lt.u32 {s}, {s}, {s};", .{ p_more, r_tmp, r_ntile });
    try b.line("cp.async.wait_group 1;");
    try b.line("bar.sync 0;");

    // S = Q @ K^T for this warp's 16 rows x 64 keys.
    for (sacc) |r| try b.linef("mov.f32 {s}, 0f00000000;", .{r});
    for (0..KT) |kk| {
        try b.linef("xor.b32 {s}, {s}, {d};", .{ r_tmp, r_yk, kk * 32 });
        try b.linef("add.u32 {s}, {s}, {s};", .{ r_tmp, r_tmp, r_ka });
        for (0..BN / 16) |np| {
            try b.linef("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{s}, {s}, {s}, {s}}}, [{s}+{d}];", .{ kb[0], kb[1], kb[2], kb[3], r_tmp, np * 16 * ROWB });
            for (0..2) |half| {
                const a = sacc[(np * 2 + half) * 4 ..][0..4];
                try b.linef("mma.sync.aligned.m16n8k16.row.col.f32.{s}.{s}.f32 {{{s},{s},{s},{s}}}, {{{s},{s},{s},{s}}}, {{{s},{s}}}, {{{s},{s},{s},{s}}};", .{
                    ty,             ty,
                    a[0],           a[1],
                    a[2],           a[3],
                    qa[kk * 4],     qa[kk * 4 + 1],
                    qa[kk * 4 + 2], qa[kk * 4 + 3],
                    kb[half * 2],   kb[half * 2 + 1],
                    a[0],           a[1],
                    a[2],           a[3],
                });
            }
        }
    }
    // Every warp is done with K: load the next tile's into it.
    try b.line("bar.sync 0;");
    try b.linef("@!{s} bra FA_NOK;", .{p_more});
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd_kp, rd_kp, rd_tkv });
    try b.linef("add.u32 {s}, {s}, {d};", .{ r_krow, r_krow, BN });
    try ld.emit(r_dk, rd_kp, r_krow, r_skv, rd_stkv, rd_kh);
    try b.label("FA_NOK");
    try b.line("cp.async.commit_group;");

    // Mask keys past each row's limit, only on a tile that reaches one.
    try b.linef("add.u32 {s}, {s}, {d};", .{ r_tmp, r_kv0, BN });
    try b.linef("setp.le.u32 {s}, {s}, {s};", .{ p_m, r_tmp, r_blim });
    try b.linef("@{s} bra FA_NOMASK;", .{p_m});
    try b.linef("mad.lo.u32 {s}, {s}, 2, {s};", .{ r_tmp, r_tf, r_kv0 });
    try b.linef("sub.s32 {s}, {s}, {s};", .{ r_dA, r_limA, r_tmp });
    try b.linef("sub.s32 {s}, {s}, {s};", .{ r_dB, r_limB, r_tmp });
    for (0..NS) |nt| for (0..4) |e| {
        const col = nt * 8 + (e & 1);
        try b.linef("setp.gt.s32 {s}, {s}, {d};", .{ p_m, if (e < 2) r_dA else r_dB, col });
        try b.linef("selp.f32 {s}, {s}, {s}, {s};", .{ sacc[nt * 4 + e], sacc[nt * 4 + e], f_ninf, p_m });
    };
    try b.label("FA_NOMASK");

    // Online softmax on raw scores; exp2 folds in scale * log2(e).
    try b.linef("max.f32 {s}, {s}, {s};", .{ f_tA, sacc[0], sacc[1] });
    try b.linef("max.f32 {s}, {s}, {s};", .{ f_tB, sacc[2], sacc[3] });
    for (1..NS) |nt| {
        try b.linef("max.f32 {s}, {s}, {s}; max.f32 {s}, {s}, {s};", .{ f_tA, f_tA, sacc[nt * 4], f_tA, f_tA, sacc[nt * 4 + 1] });
        try b.linef("max.f32 {s}, {s}, {s}; max.f32 {s}, {s}, {s};", .{ f_tB, f_tB, sacc[nt * 4 + 2], f_tB, f_tB, sacc[nt * 4 + 3] });
    }
    for ([_]usize{ 1, 2 }) |d| for ([_][]const u8{ f_tA, f_tB }) |f| {
        try b.linef("mov.b32 {s}, {s}; shfl.sync.bfly.b32 {s}, {s}, {d}, 0x1f, 0xffffffff; mov.b32 {s}, {s}; max.f32 {s}, {s}, {s};", .{ r_tmp, f, r_tmp, r_tmp, d, f_x, r_tmp, f, f, f_x });
    };
    for ([_][3][]const u8{ .{ f_mA, f_tA, f_aA }, .{ f_mB, f_tB, f_aB } }) |s| {
        // t = new max; alpha = exp2((m_old - t) * sl2), 0 on the first tile.
        try b.linef("max.f32 {s}, {s}, {s};", .{ s[1], s[0], s[1] });
        try b.linef("sub.f32 {s}, {s}, {s};", .{ s[2], s[0], s[1] });
        try b.linef("mul.f32 {s}, {s}, {s};", .{ s[2], s[2], f_sl2 });
        try b.linef("ex2.approx.ftz.f32 {s}, {s};", .{ s[2], s[2] });
        try b.linef("mov.f32 {s}, {s};", .{ s[0], s[1] });
        // reuse t as -max * sl2
        try b.linef("mul.f32 {s}, {s}, {s};", .{ s[1], s[1], f_nsl2 });
    }
    try b.linef("mul.f32 {s}, {s}, {s};", .{ f_lA, f_lA, f_aA });
    try b.linef("mul.f32 {s}, {s}, {s};", .{ f_lB, f_lB, f_aB });
    for (0..NS) |nt| for (0..4) |e| {
        const s = sacc[nt * 4 + e];
        try b.linef("fma.rn.f32 {s}, {s}, {s}, {s};", .{ s, s, f_sl2, if (e < 2) f_tA else f_tB });
        try b.linef("ex2.approx.ftz.f32 {s}, {s};", .{ s, s });
        try b.linef("add.f32 {s}, {s}, {s};", .{ if (e < 2) f_lA else f_lB, if (e < 2) f_lA else f_lB, s });
    };
    for (0..ND) |dt| for (0..4) |e|
        try b.linef("mul.f32 {s}, {s}, {s};", .{ oacc[dt * 4 + e], oacc[dt * 4 + e], if (e < 2) f_aA else f_aB });
    // P as the A operand of P@V: the m16n8 C layout of two score tiles is the
    // m16n8k16 A layout of one 16-key step.
    for (0..BN / 16) |kk| for (0..4) |r| {
        const st = sacc[(kk * 2 + r / 2) * 4 + (r % 2) * 2 ..][0..2];
        try b.linef("cvt.rn.{s}x2.f32 {s}, {s}, {s};", .{ ty, pa[kk * 4 + r], st[1], st[0] });
    };

    // O += P @ V once V is in.
    try b.line("cp.async.wait_group 1;");
    try b.line("bar.sync 0;");
    for (0..hd / 16) |dp| {
        try b.linef("xor.b32 {s}, {s}, {d};", .{ r_tmp, r_yq, dp * 32 });
        try b.linef("add.u32 {s}, {s}, {s};", .{ r_tmp, r_tmp, r_va });
        for (0..BN / 16) |kk| {
            try b.linef("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{{s}, {s}, {s}, {s}}}, [{s}+{d}];", .{ kb[0], kb[1], kb[2], kb[3], r_tmp, kk * 16 * ROWB });
            for (0..2) |half| {
                const a = oacc[(dp * 2 + half) * 4 ..][0..4];
                try b.linef("mma.sync.aligned.m16n8k16.row.col.f32.{s}.{s}.f32 {{{s},{s},{s},{s}}}, {{{s},{s},{s},{s}}}, {{{s},{s}}}, {{{s},{s},{s},{s}}};", .{
                    ty,             ty,
                    a[0],           a[1],
                    a[2],           a[3],
                    pa[kk * 4],     pa[kk * 4 + 1],
                    pa[kk * 4 + 2], pa[kk * 4 + 3],
                    kb[half * 2],   kb[half * 2 + 1],
                    a[0],           a[1],
                    a[2],           a[3],
                });
            }
        }
    }
    try b.line("bar.sync 0;");
    try b.linef("@!{s} bra FA_NOV;", .{p_more});
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd_vp, rd_vp, rd_tkv });
    try ld.emit(r_dv, rd_vp, r_krow, r_skv, rd_stkv, rd_vh);
    try b.label("FA_NOV");
    try b.line("cp.async.commit_group;");
    try b.linef("add.u32 {s}, {s}, {d};", .{ r_kv0, r_kv0, BN });
    try b.linef("add.u32 {s}, {s}, 1;", .{ r_j, r_j });
    try b.linef("@{s} bra FA_LOOP;", .{p_more});

    // Normalize by the row sums and store the rows inside seq_q.
    for ([_][]const u8{ f_lA, f_lB }) |f| for ([_]usize{ 1, 2 }) |d| {
        try b.linef("mov.b32 {s}, {s}; shfl.sync.bfly.b32 {s}, {s}, {d}, 0x1f, 0xffffffff; mov.b32 {s}, {s}; add.f32 {s}, {s}, {s};", .{ r_tmp, f, r_tmp, r_tmp, d, f_x, r_tmp, f, f, f_x });
    };
    try b.linef("rcp.rn.f32 {s}, {s};", .{ f_lA, f_lA });
    try b.linef("rcp.rn.f32 {s}, {s};", .{ f_lB, f_lB });
    const rd_oA = try b.reg(.b64);
    const rd_oB = try b.reg(.b64);
    const p_A = try b.reg(.pred);
    const p_B = try b.reg(.pred);
    try b.linef("mad.lo.u32 {s}, {s}, {s}, 0;", .{ r_tmp, r_qA, r_qs });
    try b.linef("mad.lo.u32 {s}, {s}, 2, {s};", .{ r_tmp, r_tf, r_tmp });
    try b.linef("mul.wide.u32 {s}, {s}, {d};", .{ rd_tmp, r_tmp, oel });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd_oA, rd_oh, rd_tmp });
    try b.linef("mul.wide.u32 {s}, {s}, {d};", .{ rd_tmp, r_qs, 8 * oel });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd_oB, rd_oA, rd_tmp });
    try b.linef("setp.lt.u32 {s}, {s}, {s};", .{ p_A, r_qA, r_sq });
    try b.linef("add.u32 {s}, {s}, 8;", .{ r_tmp, r_qA });
    try b.linef("setp.lt.u32 {s}, {s}, {s};", .{ p_B, r_tmp, r_sq });
    for (0..ND) |dt| for (0..2) |row| {
        const o = oacc[dt * 4 + row * 2 ..][0..2];
        const inv = if (row == 0) f_lA else f_lB;
        const pr = if (row == 0) p_A else p_B;
        const base = if (row == 0) rd_oA else rd_oB;
        try b.linef("mul.f32 {s}, {s}, {s}; mul.f32 {s}, {s}, {s};", .{ o[0], o[0], inv, o[1], o[1], inv });
        if (out_dt == .f32) {
            try b.linef("@{s} st.global.v2.f32 [{s}+{d}], {{{s}, {s}}};", .{ pr, base, dt * 8 * 4, o[0], o[1] });
        } else {
            try b.linef("cvt.rn.{s}x2.f32 {s}, {s}, {s};", .{ if (out_dt == .bf16) "bf16" else "f16", r_tmp, o[1], o[0] });
            try b.linef("@{s} st.global.b32 [{s}+{d}], {s};", .{ pr, base, dt * 8 * 2, r_tmp });
        }
    };

    const shared_decl = try alloc.print(".shared .align 128 .b8 smem[{d}];", .{SH});
    defer alloc.free(shared_decl);
    return b.build(
        "flash_attn",
        "    .param .u64 p_q,\n    .param .u64 p_k,\n    .param .u64 p_v,\n    .param .u64 p_o,\n    .param .u32 p_sq,\n    .param .u32 p_skv,\n    .param .u32 p_qs,\n    .param .u32 p_kvs,\n    .param .u32 p_grp,\n    .param .f32 p_sl2,\n    .param .u32 p_cb",
        shared_decl,
    );
}

/// Row softmax with a prefolded scale, f32 in -> f16 out: for each of `m` rows of
/// width `n` (padded to seq_pad; valid cols 0..seq), P[q][j] = exp(scale*S[q][j] -
/// max) / sum, written f16. One block (256 threads) per row; dynamic shared for
/// the per-thread partials. Entry `softmax_row`. params: p_s(f32 in [m][n]),
/// p_p(f16 out [m][n]), p_n(u32 padded width), p_seq(u32 valid), p_scale(f32).
pub const softmax_row_ptx: [:0]const u8 = ptx.preamble ++
    \\.extern .shared .align 8 .b8 smem[];
    \\.visible .entry softmax_row(
    \\    .param .u64 p_s,
    \\    .param .u64 p_p,
    \\    .param .u32 p_n,
    \\    .param .u32 p_seq,
    \\    .param .f32 p_scale
    \\)
    \\{
    \\    .reg .pred %p<4>;
    \\    .reg .b32 %r<20>;
    \\    .reg .f32 %f<12>;
    \\    .reg .b16 %h<2>;
    \\    .reg .b64 %rd<12>;
    \\    ld.param.u64 %rd1, [p_s];
    \\    ld.param.u64 %rd2, [p_p];
    \\    ld.param.u32 %r1, [p_n];
    \\    ld.param.u32 %r2, [p_seq];
    \\    ld.param.f32 %f1, [p_scale];
    \\    cvta.to.global.u64 %rd1, %rd1;
    \\    cvta.to.global.u64 %rd2, %rd2;
    \\    mov.u32 %r3, %ctaid.x;        // row
    \\    mov.u32 %r4, %tid.x;          // 0..255
    \\    mov.u32 %r5, smem;            // shared base (256 f32 partials)
    \\    // row base byte offsets
    \\    mul.wide.u32 %rd3, %r3, %r1;
    \\    shl.b64 %rd3, %rd3, 2;        // *4 (f32) for S
    \\    add.s64 %rd4, %rd1, %rd3;     // S row
    \\    mul.wide.u32 %rd5, %r3, %r1;
    \\    shl.b64 %rd5, %rd5, 1;        // *2 (f16) for P
    \\    add.s64 %rd6, %rd2, %rd5;     // P row
    \\    // pass 1: thread-local max over j = r4, r4+256, ... < seq
    \\    mov.f32 %f2, 0fFF800000;      // -inf
    \\    mov.u32 %r6, %r4;
    \\MX:
    \\    setp.ge.u32 %p1, %r6, %r2;
    \\    @%p1 bra MXD;
    \\    mul.wide.u32 %rd7, %r6, 4;
    \\    add.s64 %rd8, %rd4, %rd7;
    \\    ld.global.f32 %f3, [%rd8];
    \\    mul.f32 %f3, %f3, %f1;        // scale
    \\    max.f32 %f2, %f2, %f3;
    \\    add.u32 %r6, %r6, 256;
    \\    bra MX;
    \\MXD:
    \\    // reduce max across 256 threads
    \\    shl.b32 %r7, %r4, 2;
    \\    add.u32 %r7, %r7, %r5;
    \\    st.shared.f32 [%r7], %f2;
    \\    bar.sync 0;
    \\    mov.u32 %r8, 128;
    \\RMX:
    \\    setp.eq.u32 %p2, %r8, 0;
    \\    @%p2 bra RMXD;
    \\    setp.ge.u32 %p1, %r4, %r8;
    \\    @%p1 bra RMXS;
    \\    ld.shared.f32 %f4, [%r7];
    \\    shl.b32 %r9, %r8, 2;
    \\    add.u32 %r9, %r7, %r9;
    \\    ld.shared.f32 %f5, [%r9];
    \\    max.f32 %f4, %f4, %f5;
    \\    st.shared.f32 [%r7], %f4;
    \\RMXS:
    \\    bar.sync 0;
    \\    shr.u32 %r8, %r8, 1;
    \\    bra RMX;
    \\RMXD:
    \\    ld.shared.f32 %f6, [%r5];     // row max (broadcast)
    \\    bar.sync 0;
    \\    // pass 2: thread-local sum of exp(scale*S - max)
    \\    mov.f32 %f7, 0f00000000;
    \\    mov.u32 %r6, %r4;
    \\SM:
    \\    setp.ge.u32 %p1, %r6, %r2;
    \\    @%p1 bra SMD;
    \\    mul.wide.u32 %rd7, %r6, 4;
    \\    add.s64 %rd8, %rd4, %rd7;
    \\    ld.global.f32 %f3, [%rd8];
    \\    mul.f32 %f3, %f3, %f1;
    \\    sub.f32 %f3, %f3, %f6;
    \\    mul.f32 %f3, %f3, 0f3FB8AA3B;    // * log2(e) for ex2
    \\    ex2.approx.f32 %f8, %f3;      // note: exp via ex2 needs *log2e; done below
    \\    add.f32 %f7, %f7, %f8;
    \\    add.u32 %r6, %r6, 256;
    \\    bra SM;
    \\SMD:
    \\    st.shared.f32 [%r7], %f7;
    \\    bar.sync 0;
    \\    mov.u32 %r8, 128;
    \\RSM:
    \\    setp.eq.u32 %p2, %r8, 0;
    \\    @%p2 bra RSMD;
    \\    setp.ge.u32 %p1, %r4, %r8;
    \\    @%p1 bra RSMS;
    \\    ld.shared.f32 %f4, [%r7];
    \\    shl.b32 %r9, %r8, 2;
    \\    add.u32 %r9, %r7, %r9;
    \\    ld.shared.f32 %f5, [%r9];
    \\    add.f32 %f4, %f4, %f5;
    \\    st.shared.f32 [%r7], %f4;
    \\RSMS:
    \\    bar.sync 0;
    \\    shr.u32 %r8, %r8, 1;
    \\    bra RSM;
    \\RSMD:
    \\    ld.shared.f32 %f9, [%r5];     // row sum
    \\    rcp.approx.f32 %f9, %f9;      // 1/sum
    \\    // pass 3: write P = exp(...)*inv (f16), pad cols -> 0
    \\    mov.u32 %r6, %r4;
    \\WR:
    \\    setp.ge.u32 %p1, %r6, %r1;
    \\    @%p1 bra WRD;
    \\    setp.ge.u32 %p3, %r6, %r2;    // j >= seq -> pad 0
    \\    mul.wide.u32 %rd9, %r6, 2;
    \\    add.s64 %rd10, %rd6, %rd9;
    \\    @%p3 bra ZERO;
    \\    mul.wide.u32 %rd7, %r6, 4;
    \\    add.s64 %rd8, %rd4, %rd7;
    \\    ld.global.f32 %f3, [%rd8];
    \\    mul.f32 %f3, %f3, %f1;
    \\    sub.f32 %f3, %f3, %f6;
    \\    mul.f32 %f3, %f3, 0f3FB8AA3B;    // * log2(e) for ex2
    \\    ex2.approx.f32 %f8, %f3;
    \\    mul.f32 %f8, %f8, %f9;
    \\    cvt.rn.f16.f32 %h0, %f8;
    \\    st.global.b16 [%rd10], %h0;
    \\    bra WRN;
    \\ZERO:
    \\    mov.b16 %h0, 0x0000;
    \\    st.global.b16 [%rd10], %h0;
    \\WRN:
    \\    add.u32 %r6, %r6, 256;
    \\    bra WR;
    \\WRD:
    \\    ret;
    \\}
;

/// f16-input row softmax (S is f16 from the hgemm_batched_c16 scores kernel):
/// identical to `softmax_row` but S is read as b16 + converted, and the S row
/// stride is *2. Halves the S write + all three S reads (the memory-bound cost
/// at large seq). Entry `softmax_row_f16`.
pub const softmax_row_f16_ptx: [:0]const u8 = ptx.preamble ++
    \\.extern .shared .align 8 .b8 smem[];
    \\.visible .entry softmax_row_f16(
    \\    .param .u64 p_s,
    \\    .param .u64 p_p,
    \\    .param .u32 p_n,
    \\    .param .u32 p_seq,
    \\    .param .f32 p_scale
    \\)
    \\{
    \\    .reg .pred %p<4>;
    \\    .reg .b32 %r<20>;
    \\    .reg .f32 %f<12>;
    \\    .reg .b16 %h<3>;
    \\    .reg .b64 %rd<12>;
    \\    ld.param.u64 %rd1, [p_s];
    \\    ld.param.u64 %rd2, [p_p];
    \\    ld.param.u32 %r1, [p_n];
    \\    ld.param.u32 %r2, [p_seq];
    \\    ld.param.f32 %f1, [p_scale];
    \\    cvta.to.global.u64 %rd1, %rd1;
    \\    cvta.to.global.u64 %rd2, %rd2;
    \\    mov.u32 %r3, %ctaid.x;
    \\    mov.u32 %r4, %tid.x;
    \\    mov.u32 %r5, smem;
    \\    mul.wide.u32 %rd3, %r3, %r1;
    \\    shl.b64 %rd3, %rd3, 1;        // *2 (f16) for S
    \\    add.s64 %rd4, %rd1, %rd3;
    \\    mul.wide.u32 %rd5, %r3, %r1;
    \\    shl.b64 %rd5, %rd5, 1;        // *2 (f16) for P
    \\    add.s64 %rd6, %rd2, %rd5;
    \\    mov.f32 %f2, 0fFF800000;
    \\    mov.u32 %r6, %r4;
    \\MX:
    \\    setp.ge.u32 %p1, %r6, %r2;
    \\    @%p1 bra MXD;
    \\    mul.wide.u32 %rd7, %r6, 2;
    \\    add.s64 %rd8, %rd4, %rd7;
    \\    ld.global.b16 %h1, [%rd8]; cvt.f32.f16 %f3, %h1;
    \\    mul.f32 %f3, %f3, %f1;
    \\    max.f32 %f2, %f2, %f3;
    \\    add.u32 %r6, %r6, 256;
    \\    bra MX;
    \\MXD:
    \\    shl.b32 %r7, %r4, 2;
    \\    add.u32 %r7, %r7, %r5;
    \\    st.shared.f32 [%r7], %f2;
    \\    bar.sync 0;
    \\    mov.u32 %r8, 128;
    \\RMX:
    \\    setp.eq.u32 %p2, %r8, 0;
    \\    @%p2 bra RMXD;
    \\    setp.ge.u32 %p1, %r4, %r8;
    \\    @%p1 bra RMXS;
    \\    ld.shared.f32 %f4, [%r7];
    \\    shl.b32 %r9, %r8, 2;
    \\    add.u32 %r9, %r7, %r9;
    \\    ld.shared.f32 %f5, [%r9];
    \\    max.f32 %f4, %f4, %f5;
    \\    st.shared.f32 [%r7], %f4;
    \\RMXS:
    \\    bar.sync 0;
    \\    shr.u32 %r8, %r8, 1;
    \\    bra RMX;
    \\RMXD:
    \\    ld.shared.f32 %f6, [%r5];
    \\    bar.sync 0;
    \\    mov.f32 %f7, 0f00000000;
    \\    mov.u32 %r6, %r4;
    \\SM:
    \\    setp.ge.u32 %p1, %r6, %r2;
    \\    @%p1 bra SMD;
    \\    mul.wide.u32 %rd7, %r6, 2;
    \\    add.s64 %rd8, %rd4, %rd7;
    \\    ld.global.b16 %h1, [%rd8]; cvt.f32.f16 %f3, %h1;
    \\    mul.f32 %f3, %f3, %f1;
    \\    sub.f32 %f3, %f3, %f6;
    \\    mul.f32 %f3, %f3, 0f3FB8AA3B;
    \\    ex2.approx.f32 %f8, %f3;
    \\    add.f32 %f7, %f7, %f8;
    \\    add.u32 %r6, %r6, 256;
    \\    bra SM;
    \\SMD:
    \\    st.shared.f32 [%r7], %f7;
    \\    bar.sync 0;
    \\    mov.u32 %r8, 128;
    \\RSM:
    \\    setp.eq.u32 %p2, %r8, 0;
    \\    @%p2 bra RSMD;
    \\    setp.ge.u32 %p1, %r4, %r8;
    \\    @%p1 bra RSMS;
    \\    ld.shared.f32 %f4, [%r7];
    \\    shl.b32 %r9, %r8, 2;
    \\    add.u32 %r9, %r7, %r9;
    \\    ld.shared.f32 %f5, [%r9];
    \\    add.f32 %f4, %f4, %f5;
    \\    st.shared.f32 [%r7], %f4;
    \\RSMS:
    \\    bar.sync 0;
    \\    shr.u32 %r8, %r8, 1;
    \\    bra RSM;
    \\RSMD:
    \\    ld.shared.f32 %f9, [%r5];
    \\    rcp.approx.f32 %f9, %f9;
    \\    mov.u32 %r6, %r4;
    \\WR:
    \\    setp.ge.u32 %p1, %r6, %r1;
    \\    @%p1 bra WRD;
    \\    setp.ge.u32 %p3, %r6, %r2;
    \\    mul.wide.u32 %rd9, %r6, 2;
    \\    add.s64 %rd10, %rd6, %rd9;
    \\    @%p3 bra ZERO;
    \\    mul.wide.u32 %rd7, %r6, 2;
    \\    add.s64 %rd8, %rd4, %rd7;
    \\    ld.global.b16 %h1, [%rd8]; cvt.f32.f16 %f3, %h1;
    \\    mul.f32 %f3, %f3, %f1;
    \\    sub.f32 %f3, %f3, %f6;
    \\    mul.f32 %f3, %f3, 0f3FB8AA3B;
    \\    ex2.approx.f32 %f8, %f3;
    \\    mul.f32 %f8, %f8, %f9;
    \\    cvt.rn.f16.f32 %h0, %f8;
    \\    st.global.b16 [%rd10], %h0;
    \\    bra WRN;
    \\ZERO:
    \\    mov.b16 %h0, 0x0000;
    \\    st.global.b16 [%rd10], %h0;
    \\WRN:
    \\    add.u32 %r6, %r6, 256;
    \\    bra WR;
    \\WRD:
    \\    ret;
    \\}
;

/// Single-pass "flash" softmax reduction: for each row of S (f16 [rows][pn],
/// scale already folded in by the scores GEMM), read S ONCE and emit per-row
/// MD[row] = {max, 1/sum} (f32 pair). No P materialization, the fused attn-out
/// GEMM (`hgemm_attnout`) recomputes P = exp(S-max)/sum from S + this MD during
/// its A-staging. One block (256) per row; the block-reduce combines running
/// (m, d) partials the FlashAttention way: M=max(mᵢ), D=Σ dᵢ*exp2((mᵢ-M)*log2e).
///
/// The running-max is initialised to -FLT_MAX (not -inf) so that combining two
/// empty partials gives m-M = 0 (finite) rather than -inf-(-inf) = NaN; every
/// real score is > -FLT_MAX so the max result is unchanged, and empty lanes
/// (d=0) contribute 0*anything = 0. (In practice attention seq ≥ 256 so every
/// lane has a valid column, but the sentinel keeps it robust for any seq ≥ 1.)
/// Entry `softmax_md_f16`. params: p_s(f16 [rows][pn]), p_md(f32 [rows][2]),
/// p_n(u32 pn=mpad), p_seq(u32 valid cols), p_qpad(rows per head), p_cbase (causal
/// base: row r of a head sees min(seq, cbase + r) keys; pass a huge value for
/// none). grid=(rows,1,1), block=256.
pub const softmax_md_f16_ptx: [:0]const u8 = ptx.preamble ++
    \\.visible .entry softmax_md_f16(
    \\    .param .u64 p_s,
    \\    .param .u64 p_md,
    \\    .param .u32 p_n,
    \\    .param .u32 p_seq,
    \\    .param .u32 p_qpad,
    \\    .param .u32 p_cbase
    \\)
    \\{
    \\    .reg .pred %p<5>;
    \\    .reg .b32 %r<16>;
    \\    .reg .f32 %f<24>;
    \\    .reg .b16 %h<2>;
    \\    .reg .b64 %rd<10>;
    \\    .shared .align 4 .b8 sm[2048];        // [0,1024) m partials, [1024,2048) d partials
    \\    ld.param.u64 %rd1, [p_s];
    \\    ld.param.u64 %rd2, [p_md];
    \\    ld.param.u32 %r1, [p_n];              // pn (mpad)
    \\    ld.param.u32 %r2, [p_seq];            // seq (valid cols)
    \\    cvta.to.global.u64 %rd1, %rd1;
    \\    cvta.to.global.u64 %rd2, %rd2;
    \\    mov.u32 %r3, %ctaid.x;                // row
    \\    mov.u32 %r4, %tid.x;                  // 0..255
    \\    // causal: keys valid for this row = min(seq, cbase + row-in-head); a
    \\    // non-causal caller passes a cbase past any seq.
    \\    ld.param.u32 %r12, [p_qpad]; ld.param.u32 %r13, [p_cbase];
    \\    rem.u32 %r14, %r3, %r12; add.u32 %r14, %r14, %r13; min.u32 %r2, %r2, %r14;
    \\    mov.f32 %f10, 0f3FB8AA3B;             // log2(e)
    \\    mul.wide.u32 %rd3, %r3, %r1;
    \\    shl.b64 %rd3, %rd3, 1;                // *2 (f16) S row byte offset
    \\    add.s64 %rd4, %rd1, %rd3;             // S row ptr
    \\    // per-thread online reduction over j = tid, tid+256, ... < seq (one S read)
    \\    mov.f32 %f1, 0fFF7FFFFF;              // ml = -FLT_MAX (finite sentinel)
    \\    mov.f32 %f2, 0f00000000;              // dl = 0
    \\    mov.u32 %r5, %r4;                     // j
    \\LP:
    \\    setp.ge.u32 %p1, %r5, %r2;
    \\    @%p1 bra LPD;
    \\    mul.wide.u32 %rd5, %r5, 2;
    \\    add.s64 %rd6, %rd4, %rd5;
    \\    ld.global.b16 %h0, [%rd6];
    \\    cvt.f32.f16 %f3, %h0;                 // x
    \\    max.f32 %f4, %f1, %f3;                // m2
    \\    sub.f32 %f5, %f1, %f4; mul.f32 %f5, %f5, %f10; ex2.approx.f32 %f5, %f5;  // exp2((ml-m2)*log2e)
    \\    sub.f32 %f6, %f3, %f4; mul.f32 %f6, %f6, %f10; ex2.approx.f32 %f6, %f6;  // exp2((x-m2)*log2e)
    \\    fma.rn.f32 %f2, %f2, %f5, %f6;        // dl = dl*c1 + c2
    \\    mov.f32 %f1, %f4;                     // ml = m2
    \\    add.u32 %r5, %r5, 256;
    \\    bra LP;
    \\LPD:
    \\    mov.u32 %r6, sm;
    \\    shl.b32 %r7, %r4, 2;                  // tid*4
    \\    add.u32 %r8, %r6, %r7;                // m slot = sm + tid*4
    \\    st.shared.f32 [%r8], %f1;
    \\    st.shared.f32 [%r8+1024], %f2;        // d slot
    \\    bar.sync 0;
    \\    mov.u32 %r9, 128;                     // reduction offset
    \\RED:
    \\    setp.eq.u32 %p2, %r9, 0;
    \\    @%p2 bra REDD;
    \\    setp.ge.u32 %p3, %r4, %r9;
    \\    @%p3 bra REDS;
    \\    ld.shared.f32 %f11, [%r8];            // m_a
    \\    ld.shared.f32 %f12, [%r8+1024];       // d_a
    \\    shl.b32 %r10, %r9, 2;
    \\    add.u32 %r11, %r8, %r10;              // partner slot
    \\    ld.shared.f32 %f13, [%r11];           // m_b
    \\    ld.shared.f32 %f14, [%r11+1024];      // d_b
    \\    max.f32 %f15, %f11, %f13;             // M
    \\    sub.f32 %f16, %f11, %f15; mul.f32 %f16, %f16, %f10; ex2.approx.f32 %f16, %f16;
    \\    sub.f32 %f17, %f13, %f15; mul.f32 %f17, %f17, %f10; ex2.approx.f32 %f17, %f17;
    \\    mul.f32 %f18, %f12, %f16;
    \\    fma.rn.f32 %f18, %f14, %f17, %f18;    // D = d_a*c_a + d_b*c_b
    \\    st.shared.f32 [%r8], %f15;
    \\    st.shared.f32 [%r8+1024], %f18;
    \\REDS:
    \\    bar.sync 0;
    \\    shr.u32 %r9, %r9, 1;
    \\    bra RED;
    \\REDD:
    \\    setp.ne.u32 %p4, %r4, 0;
    \\    @%p4 bra END;
    \\    ld.shared.f32 %f19, [%r6];            // M = sm[0]
    \\    ld.shared.f32 %f20, [%r6+1024];       // D
    \\    rcp.approx.f32 %f20, %f20;            // 1/sum
    \\    mul.wide.u32 %rd7, %r3, 8;            // MD[row] byte offset (2 f32)
    \\    add.s64 %rd8, %rd2, %rd7;
    \\    st.global.f32 [%rd8], %f19;
    \\    st.global.f32 [%rd8+4], %f20;
    \\END:
    \\    ret;
    \\}
;

/// Replace `from` with `to` exactly once, at comptime. Errors if the pattern is
/// absent OR appears twice, so a kernel derived this way cannot silently drift from
/// its source when the source is edited.
fn replaceOnce(comptime src: []const u8, comptime from: []const u8, comptime to: []const u8) []const u8 {
    const i = std.mem.find(u8, src, from) orelse @compileError("replaceOnce: pattern absent: " ++ from);
    if (std.mem.find(u8, src[i + from.len ..], from) != null) @compileError("replaceOnce: pattern not unique: " ++ from);
    return src[0..i] ++ to ++ src[i + from.len ..];
}

/// `softmax_md_f16` over f32 scores. Entry `softmax_md_f32`.
///
/// Exists because the flash attention path's f16 scores band is unusable for the
/// Flux/Z-Image VAE, whose attention *logits* reach 9.95e6, 152x past f16's
/// ceiling, and even in range f16's quantum up there is ~8000 against a softmax whose
/// differences are O(1). Scaling cannot rescue it: 11 mantissa bits leave ~4900 of
/// absolute error on such a logit however it is prescaled. f32 scores are the only
/// option, and the cost is one byte per score, not an algorithm.
///
/// Derived from the f16 source by three asserted substitutions rather than copied,
/// the only differences are the element size and the load.
pub const softmax_md_f32_ptx: [:0]const u8 = blk: {
    @setEvalBranchQuota(100000);
    const a = replaceOnce(softmax_md_f16_ptx, ".visible .entry softmax_md_f16(", ".visible .entry softmax_md_f32(");
    const b2 = replaceOnce(a, "shl.b64 %rd3, %rd3, 1;                // *2 (f16) S row byte offset", "shl.b64 %rd3, %rd3, 2;                // *4 (f32) S row byte offset");
    const c = replaceOnce(b2, "mul.wide.u32 %rd5, %r5, 2;", "mul.wide.u32 %rd5, %r5, 4;");
    const d = replaceOnce(c, "ld.global.b16 %h0, [%rd6];\n    cvt.f32.f16 %f3, %h0;                 // x", "ld.global.f32 %f3, [%rd6];\n    // (f32 scores: loaded directly, no unpack)");
    // Concatenation of comptime slices drops the sentinel; re-attach one for the
    // PTX loader, which needs a NUL-terminated string.
    break :blk (d ++ "\x00")[0..d.len :0];
};

const gpa = std.heap.page_allocator;

/// Which GEMM kernel a case exercises.
const Kernel = enum { v0, smem, pipe, pipe_lm };

/// int8 IMMA GEMM validation (exact integer match vs a CPU reference) + timing.
pub fn i8GemmTest(ctx: *Context, stdout: anytype) !void {
    var mod0 = try ctx.loadModule(igemm_v0_ptx);
    defer mod0.unload(ctx);
    const f_v0 = try mod0.getFunction(ctx, "igemm_v0");

    // Build + JIT the tiled shared-memory kernel.
    const smem_ptx = try buildIgemmSmem(gpa);
    defer gpa.free(smem_ptx);
    var mod1 = try ctx.loadModule(smem_ptx);
    defer mod1.unload(ctx);
    const f_smem = try mod1.getFunction(ctx, "igemm_smem");
    const pipe_ptx = try buildIgemmPipe(gpa, 64, false, .s8, false, .f32);
    defer gpa.free(pipe_ptx);
    var mod2 = try ctx.loadModule(pipe_ptx);
    defer mod2.unload(ctx);
    const f_pipe = try mod2.getFunction(ctx, "igemm_pipe");
    // ldmatrix fragment-load variant (warp-cooperative frag loads; must stay
    // bit-exact vs the plain ld.shared path, same math, different load path).
    const pipe_lm_ptx = try buildIgemmPipe(gpa, 64, false, .s8, true, .f32);
    defer gpa.free(pipe_lm_ptx);
    var mod_lm = try ctx.loadModule(pipe_lm_ptx);
    defer mod_lm.unload(ctx);
    const f_pipe_lm = try mod_lm.getFunction(ctx, "igemm_pipe");
    {
        var rs: c_int = 0;
        var rp: c_int = 0;
        var rl: c_int = 0;
        _ = ctx.api.cuFuncGetAttribute(&rs, cu.CU_FUNC_ATTRIBUTE_NUM_REGS, f_smem);
        _ = ctx.api.cuFuncGetAttribute(&rp, cu.CU_FUNC_ATTRIBUTE_NUM_REGS, f_pipe);
        _ = ctx.api.cuFuncGetAttribute(&rl, cu.CU_FUNC_ATTRIBUTE_NUM_REGS, f_pipe_lm);
        try stdout.print("regs/thread: smem={d} pipe={d} pipe_lm={d}\n", .{ rs, rp, rl });
    }

    const Case = struct { m: usize, n: usize, k: usize, check: bool, kern: Kernel };
    const cases = [_]Case{
        .{ .m = 16, .n = 8, .k = 32, .check = true, .kern = .v0 },
        .{ .m = 64, .n = 256, .k = 128, .check = true, .kern = .v0 },
        .{ .m = 128, .n = 128, .k = 64, .check = true, .kern = .smem },
        .{ .m = 256, .n = 384, .k = 320, .check = true, .kern = .smem },
        .{ .m = 128, .n = 256, .k = 6144, .check = true, .kern = .smem },
        .{ .m = 128, .n = 128, .k = 64, .check = true, .kern = .pipe },
        .{ .m = 256, .n = 384, .k = 320, .check = true, .kern = .pipe },
        .{ .m = 128, .n = 256, .k = 6144, .check = true, .kern = .pipe },
        .{ .m = 128, .n = 128, .k = 64, .check = true, .kern = .pipe_lm },
        .{ .m = 256, .n = 384, .k = 320, .check = true, .kern = .pipe_lm },
        .{ .m = 128, .n = 256, .k = 6144, .check = true, .kern = .pipe_lm },
        // past one `groupedTile` group: 9 and 17 M tiles leave a partial last group
        .{ .m = 1152, .n = 384, .k = 128, .check = true, .kern = .pipe },
        .{ .m = 2176, .n = 256, .k = 128, .check = true, .kern = .pipe_lm },
        .{ .m = 4224, .n = 6144, .k = 6144, .check = false, .kern = .smem },
        .{ .m = 4224, .n = 6144, .k = 6144, .check = false, .kern = .pipe },
        .{ .m = 4224, .n = 6144, .k = 6144, .check = false, .kern = .pipe_lm },
        .{ .m = 7680, .n = 6144, .k = 6144, .check = false, .kern = .smem }, // DiT qkv @1120x1680
        .{ .m = 7680, .n = 6144, .k = 6144, .check = false, .kern = .pipe },
        .{ .m = 7680, .n = 6144, .k = 6144, .check = false, .kern = .pipe_lm },
        .{ .m = 7680, .n = 16384, .k = 6144, .check = false, .kern = .pipe }, // mlp gate/up
        .{ .m = 7680, .n = 16384, .k = 6144, .check = false, .kern = .pipe_lm },
        .{ .m = 7680, .n = 6144, .k = 16384, .check = false, .kern = .pipe }, // mlp.down
        .{ .m = 7680, .n = 6144, .k = 16384, .check = false, .kern = .pipe_lm },
    };
    var prng = std.Random.DefaultPrng.init(7);
    const rand = prng.random();

    const timer = try ctx.timerCreate();
    defer ctx.timerDestroy(timer);

    for (cases) |c| {
        const m = c.m;
        const n = c.n;
        const k = c.k;
        const ab = try gpa.alloc(u8, m * k);
        defer gpa.free(ab);
        const bb = try gpa.alloc(u8, n * k);
        defer gpa.free(bb);
        for (ab) |*v| v.* = @bitCast(rand.int(i8));
        for (bb) |*v| v.* = @bitCast(rand.int(i8));

        var da = try ctx.alloc(m * k);
        defer ctx.free(&da);
        var db = try ctx.alloc(n * k);
        defer ctx.free(&db);
        var dc = try ctx.alloc(m * n * 4);
        defer ctx.free(&dc);
        try ctx.upload(da, ab);
        try ctx.upload(db, bb);

        var pa = da.ptr;
        var pb = db.ptr;
        var pc = dc.ptr;
        var pn: u32 = @intCast(n);
        var pk: u32 = @intCast(k);
        var params = [_]?*anyopaque{ @ptrCast(&pa), @ptrCast(&pb), @ptrCast(&pc), @ptrCast(&pn), @ptrCast(&pk) };

        const f = switch (c.kern) {
            .v0 => f_v0,
            .smem => f_smem,
            .pipe => f_pipe,
            .pipe_lm => f_pipe_lm,
        };
        const grid: [3]u32 = switch (c.kern) {
            .v0 => .{ @intCast(n / 8), @intCast(m / 16), 1 },
            .smem, .pipe, .pipe_lm => .{ @intCast(n / 128), @intCast(m / 128), 1 },
        };
        const block: [3]u32 = switch (c.kern) {
            .v0 => .{ 32, 1, 1 },
            .smem, .pipe, .pipe_lm => .{ 128, 1, 1 },
        };
        const tag = @tagName(c.kern);

        if (c.check) {
            try ctx.launch(f, grid, block, 0, &params);
            const cg = try gpa.alloc(u8, m * n * 4);
            defer gpa.free(cg);
            try ctx.download(dc, cg);
            const ci: []const i32 = @alignCast(std.mem.bytesAsSlice(i32, cg));
            var mism: usize = 0;
            for (0..m) |i| {
                for (0..n) |j| {
                    var acc: i32 = 0;
                    for (0..k) |kk| {
                        acc += @as(i32, @as(i8, @bitCast(ab[i * k + kk]))) * @as(i32, @as(i8, @bitCast(bb[j * k + kk])));
                    }
                    if (ci[i * n + j] != acc) {
                        if (mism < 5) try stdout.print("  MISMATCH [{d},{d}]: gpu={d} cpu={d}\n", .{ i, j, ci[i * n + j], acc });
                        mism += 1;
                    }
                }
            }
            try stdout.print("{s} {d}x{d}x{d}: {d}/{d} mismatches\n", .{ tag, m, n, k, mism, m * n });
            if (mism != 0) return error.CudaError;
        } else {
            try ctx.launch(f, grid, block, 0, &params);
            try ctx.synchronize();
            var best: f32 = std.math.floatMax(f32);
            for (0..12) |_| {
                try ctx.timerBegin(timer);
                try ctx.launch(f, grid, block, 0, &params);
                const ms = try ctx.timerEndMs(timer);
                best = @min(best, ms);
            }
            const flops: f64 = 2.0 * @as(f64, @floatFromInt(m * n * k));
            try stdout.print("{s} {d}x{d}x{d}: {d:.3} ms, {d:.1} GOP/s (min of 12)\n", .{ tag, m, n, k, best, flops / (best * 1e6) });
        }
    }
}

/// Every `IgemmTile` against exact CPU s32 sums, past one `groupedTile` group and both
/// longer and shorter in K than the pipeline is deep, then timed at the H3 DiT shapes.
pub fn i8TileTest(ctx: *Context, stdout: anytype) !void {
    const tiles = [_]IgemmTile{
        .{},
        .{ .stages = 2 },
        .{ .stages = 4 },
        .{ .bm = 128, .bn = 256 },
        .{ .bm = 128, .bn = 256, .stages = 4 },
    };
    var prng = std.Random.DefaultPrng.init(11);
    const rand = prng.random();
    const timer = try ctx.timerCreate();
    defer ctx.timerDestroy(timer);
    for (tiles) |t| {
        const src = try buildIgemmPipeTiled(gpa, 64, false, .s8, true, .f32, t);
        defer gpa.free(src);
        var mod = try ctx.loadModule(src);
        defer mod.unload(ctx);
        const f = try mod.getFunction(ctx, "igemm_pipe");
        const shb: u32 = if (t.dynamicShared(64)) @intCast(t.sharedBytes(64)) else 0;
        if (shb > 0) try ctx.setMaxDynamicShared(f, shb);
        const Shape = struct { m: usize, n: usize, k: usize, check: bool };
        const shapes = [_]Shape{
            .{ .m = 9 * t.bm, .n = 3 * t.bn, .k = 640, .check = true },
            .{ .m = 2 * t.bm, .n = t.bn, .k = 128, .check = true },
            .{ .m = 1152, .n = 21504, .k = 5376, .check = false },
            .{ .m = 1152, .n = 5376, .k = 7168, .check = false },
            .{ .m = 1152, .n = 28672, .k = 5376, .check = false },
            .{ .m = 1152, .n = 5376, .k = 14336, .check = false },
            .{ .m = 4096, .n = 6144, .k = 6144, .check = false },
        };
        var regs: c_int = 0;
        var local: c_int = 0;
        _ = ctx.api.cuFuncGetAttribute(&regs, cu.CU_FUNC_ATTRIBUTE_NUM_REGS, f);
        _ = ctx.api.cuFuncGetAttribute(&local, cu.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, f);
        try stdout.print("tile {d}x{d}, {d} stages, {d} KB shared, {d} regs, {d} B local:", .{ t.bm, t.bn, t.stages, t.sharedBytes(64) / 1024, regs, local });
        for (shapes) |s| {
            if (s.m % t.bm != 0 or s.n % t.bn != 0) {
                try stdout.print("  -", .{});
                continue;
            }
            const ab = try gpa.alloc(u8, s.m * s.k);
            defer gpa.free(ab);
            const bb = try gpa.alloc(u8, s.n * s.k);
            defer gpa.free(bb);
            for (ab) |*v| v.* = @bitCast(rand.int(i8));
            for (bb) |*v| v.* = @bitCast(rand.int(i8));
            var da = try ctx.alloc(ab.len);
            defer ctx.free(&da);
            var db = try ctx.alloc(bb.len);
            defer ctx.free(&db);
            var dc = try ctx.alloc(s.m * s.n * 4);
            defer ctx.free(&dc);
            try ctx.upload(da, ab);
            try ctx.upload(db, bb);
            var pa = da.ptr;
            var pb = db.ptr;
            var pc = dc.ptr;
            var pn: u32 = @intCast(s.n);
            var pk: u32 = @intCast(s.k);
            var params = [_]?*anyopaque{ @ptrCast(&pa), @ptrCast(&pb), @ptrCast(&pc), @ptrCast(&pn), @ptrCast(&pk) };
            const grid: [3]u32 = .{ @intCast(s.n / t.bn), @intCast(s.m / t.bm), 1 };
            const block: [3]u32 = .{ @intCast(t.threads()), 1, 1 };
            try ctx.launch(f, grid, block, shb, &params);
            if (s.check) {
                const cg = try gpa.alloc(u8, s.m * s.n * 4);
                defer gpa.free(cg);
                try ctx.download(dc, cg);
                const ci: []const i32 = @alignCast(std.mem.bytesAsSlice(i32, cg));
                var mism: usize = 0;
                for (0..s.m) |i| for (0..s.n) |j| {
                    var acc: i32 = 0;
                    for (0..s.k) |kk| acc += @as(i32, @as(i8, @bitCast(ab[i * s.k + kk]))) * @as(i32, @as(i8, @bitCast(bb[j * s.k + kk])));
                    if (ci[i * s.n + j] != acc) mism += 1;
                };
                try stdout.print("  {d}x{d}x{d} {d} off", .{ s.m, s.n, s.k, mism });
                if (mism != 0) {
                    try stdout.print("\n", .{});
                    return error.CudaError;
                }
            } else {
                // median after a second of the same launch: the clock a forward runs at
                try ctx.timerBegin(timer);
                for (0..500) |_| try ctx.launch(f, grid, block, shb, &params);
                _ = try ctx.timerEndMs(timer);
                var ts: [50]f32 = undefined;
                for (&ts) |*tm| {
                    try ctx.timerBegin(timer);
                    try ctx.launch(f, grid, block, shb, &params);
                    tm.* = try ctx.timerEndMs(timer);
                }
                std.mem.sortUnstable(f32, &ts, {}, std.sort.asc(f32));
                const med = ts[ts.len / 2];
                try stdout.print("  {d}x{d}: {d:.3} ms", .{ s.n, s.k, med });
            }
        }
        try stdout.print("\n", .{});
    }
}

/// Validate the raw int4 tensor-core GEMM (s4*s4->s32) against a CPU oracle.
/// Random s4 [-8,7] operands, nibble-packed 2/byte, checked exactly (integer
/// mma is bit-exact). This proves the m16n8k64.s4 fragment layout on this GPU.
pub fn i4GemmTest(ctx: *Context, io: anytype, stdout: anytype) !void {
    _ = io;
    var mod0 = try ctx.loadModule(i4gemm_v0_ptx);
    defer mod0.unload(ctx);
    const f_v0 = try mod0.getFunction(ctx, "i4gemm_v0");

    const Case = struct { m: usize, n: usize, k: usize };
    const cases = [_]Case{
        .{ .m = 16, .n = 8, .k = 64 },
        .{ .m = 64, .n = 256, .k = 128 },
        .{ .m = 128, .n = 128, .k = 256 },
        .{ .m = 48, .n = 72, .k = 320 },
    };
    var prng = std.Random.DefaultPrng.init(7);
    const rand = prng.random();

    for (cases) |c| {
        const m = c.m;
        const n = c.n;
        const k = c.k;
        // Unpacked s4 values (as i8 in [-8,7]) for the oracle, plus the packed
        // nibble buffers the kernel reads.
        const au = try gpa.alloc(i8, m * k);
        defer gpa.free(au);
        const bu = try gpa.alloc(i8, n * k);
        defer gpa.free(bu);
        for (au) |*v| v.* = rand.intRangeAtMost(i4, -8, 7);
        for (bu) |*v| v.* = rand.intRangeAtMost(i4, -8, 7);
        const ab = try gpa.alloc(u8, m * k / 2);
        defer gpa.free(ab);
        const bb = try gpa.alloc(u8, n * k / 2);
        defer gpa.free(bb);
        for (ab, 0..) |*p, i| p.* = @as(u8, @as(u4, @bitCast(@as(i4, @intCast(au[2 * i]))))) |
            (@as(u8, @as(u4, @bitCast(@as(i4, @intCast(au[2 * i + 1]))))) << 4);
        for (bb, 0..) |*p, i| p.* = @as(u8, @as(u4, @bitCast(@as(i4, @intCast(bu[2 * i]))))) |
            (@as(u8, @as(u4, @bitCast(@as(i4, @intCast(bu[2 * i + 1]))))) << 4);

        var da = try ctx.alloc(m * k / 2);
        defer ctx.free(&da);
        var db = try ctx.alloc(n * k / 2);
        defer ctx.free(&db);
        var dc = try ctx.alloc(m * n * 4);
        defer ctx.free(&dc);
        try ctx.upload(da, ab);
        try ctx.upload(db, bb);

        var pa = da.ptr;
        var pb = db.ptr;
        var pc = dc.ptr;
        var pn: u32 = @intCast(n);
        var pk: u32 = @intCast(k);
        var params = [_]?*anyopaque{ @ptrCast(&pa), @ptrCast(&pb), @ptrCast(&pc), @ptrCast(&pn), @ptrCast(&pk) };
        try ctx.launch(f_v0, .{ @intCast(n / 8), @intCast(m / 16), 1 }, .{ 32, 1, 1 }, 0, &params);

        const cg = try gpa.alloc(u8, m * n * 4);
        defer gpa.free(cg);
        try ctx.download(dc, cg);
        const ci: []const i32 = @alignCast(std.mem.bytesAsSlice(i32, cg));
        var mism: usize = 0;
        for (0..m) |i| {
            for (0..n) |j| {
                var acc: i32 = 0;
                for (0..k) |kk| acc += @as(i32, au[i * k + kk]) * @as(i32, bu[j * k + kk]);
                if (ci[i * n + j] != acc) {
                    if (mism < 5) try stdout.print("  MISMATCH [{d},{d}]: gpu={d} cpu={d}\n", .{ i, j, ci[i * n + j], acc });
                    mism += 1;
                }
            }
        }
        try stdout.print("i4 v0 {d}x{d}x{d}: {d}/{d} mismatches\n", .{ m, n, k, mism, m * n });
        if (mism != 0) return error.CudaError;
    }
}

/// Full int4 (W4A4) convrot linear validation: i4prep (rotate + per-row
/// quantize x to s4 [-8,7], pack 2/byte) -> s4 tensor-core GEMM (v0) ->
/// irescale, checked against a CPU replica. rel-vs-cpu-sim = wiring exactness;
/// rel-vs-f32 = int4 accuracy (naturally coarser than int8).
pub fn i4LinearTest(ctx: *Context, io: anytype, stdout: anytype) !void {
    _ = io;
    const convrot = @import("tp_ops").convrot;

    // Performant fused s4 GEMM (rescale folded into the C-store), the path
    // dit_cuda's opI4Gemm uses. Requires m%128, rows%128, cols%128.
    const pipe_ptx = try buildIgemmPipe(gpa, 64, true, .s4, true, .f32);
    defer gpa.free(pipe_ptx);
    var gmod = try ctx.loadModule(pipe_ptx);
    defer gmod.unload(ctx);
    const f_gemm = try gmod.getFunction(ctx, "i4gemm_pipe_fused");

    const LCase = struct { m: usize, rows: usize, cols: usize };
    const lcases = [_]LCase{
        .{ .m = 128, .rows = 128, .cols = 2048 },
        .{ .m = 128, .rows = 256, .cols = 6144 },
        .{ .m = 128, .rows = 128, .cols = 16384 }, // mlp.down cols, >48KB shared in prep
    };
    var prng = std.Random.DefaultPrng.init(9);
    const rand = prng.random();

    for (lcases) |c| {
        const m = c.m;
        const rows = c.rows;
        const cols = c.cols;

        const prep_ptx = try buildPrep(gpa, cols, .s4, .f32, .none, 0, true, false, .{});
        defer gpa.free(prep_ptx);
        var pmod = try ctx.loadModule(prep_ptx);
        defer pmod.unload(ctx);
        const f_prep = try pmod.getFunction(ctx, "i4prep");
        const shb = prepSharedBytes(cols, false);
        try ctx.setMaxDynamicShared(f_prep, shb);

        const xf = try gpa.alloc(f32, m * cols);
        defer gpa.free(xf);
        for (xf) |*v| v.* = rand.floatNorm(f32);
        // Pre-rotated int4 weight, unpacked oracle + nibble-packed device bytes.
        const wu = try gpa.alloc(i8, rows * cols);
        defer gpa.free(wu);
        for (wu) |*v| v.* = rand.intRangeAtMost(i4, -8, 7);
        const wb = try gpa.alloc(u8, rows * cols / 2);
        defer gpa.free(wb);
        for (wb, 0..) |*p, i| p.* = @as(u8, @as(u4, @bitCast(@as(i4, @intCast(wu[2 * i]))))) |
            (@as(u8, @as(u4, @bitCast(@as(i4, @intCast(wu[2 * i + 1]))))) << 4);
        const wscale = try gpa.alloc(f32, rows);
        defer gpa.free(wscale);
        for (wscale) |*s| s.* = 0.001 + rand.float(f32) * 0.02;

        var x_d = try ctx.alloc(m * cols * 4);
        defer ctx.free(&x_d);
        var q_d = try ctx.alloc(m * cols / 2); // packed int4 activations
        defer ctx.free(&q_d);
        var as_d = try ctx.alloc(m * 4);
        defer ctx.free(&as_d);
        var w_d = try ctx.alloc(rows * cols / 2);
        defer ctx.free(&w_d);
        var ws_d = try ctx.alloc(rows * 4);
        defer ctx.free(&ws_d);
        var y_d = try ctx.alloc(m * rows * 4);
        defer ctx.free(&y_d);
        try ctx.upload(x_d, std.mem.sliceAsBytes(xf));
        try ctx.upload(w_d, wb);
        try ctx.upload(ws_d, std.mem.sliceAsBytes(wscale));

        // prep: x[m][cols] f32 -> q_d (packed s4) + as_d (per-row scale).
        var px = x_d.ptr;
        var pq = q_d.ptr;
        var pas = as_d.ptr;
        var pp = [_]?*anyopaque{ @ptrCast(&px), @ptrCast(&pq), @ptrCast(&pas) };
        try ctx.launch(f_prep, .{ @intCast(m), 1, 1 }, .{ 256, 1, 1 }, @intCast(shb), &pp);
        // fused gemm: A=q [m][cols], B=w [rows][cols] (packed s4) -> y [m][rows]
        // f32, rescale (act_scale[row]*weight_scale[col]) folded into the store.
        var pa = q_d.ptr;
        var pb = w_d.ptr;
        var pc = y_d.ptr;
        var pn: u32 = @intCast(rows);
        var pk: u32 = @intCast(cols);
        var pas2 = as_d.ptr;
        var pws2 = ws_d.ptr;
        var no_bias: u64 = 0;
        var pm: u32 = @intCast(m);
        var wsc_one: f32 = 1.0;
        var pg = [_]?*anyopaque{ @ptrCast(&pa), @ptrCast(&pb), @ptrCast(&pc), @ptrCast(&pn), @ptrCast(&pk), @ptrCast(&pas2), @ptrCast(&pws2), @ptrCast(&no_bias), @ptrCast(&pm), @ptrCast(&wsc_one), @ptrCast(&pc), @ptrCast(&pc), @ptrCast(&pn) };
        try ctx.launch(f_gemm, .{ @intCast(rows / 128), @intCast(m / 128), 1 }, .{ 128, 1, 1 }, 0, &pg);

        const yg = try gpa.alloc(u8, m * rows * 4);
        defer gpa.free(yg);
        try ctx.download(y_d, yg);
        const y_gpu: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, yg));

        // CPU replica of the same int4 pipeline.
        const xr = try gpa.dupe(f32, xf);
        defer gpa.free(xr);
        const xi4 = try gpa.alloc(i8, m * cols);
        defer gpa.free(xi4);
        const ascale = try gpa.alloc(f32, m);
        defer gpa.free(ascale);
        for (0..m) |i| {
            convrot.rotate(xr[i * cols ..][0..cols]);
            var amax: f32 = 0;
            for (xr[i * cols ..][0..cols]) |v| amax = @max(amax, @abs(v));
            const s = @max(amax / 7.0, 1e-12);
            ascale[i] = s;
            for (0..cols) |k| {
                var qi: i32 = @intFromFloat(@round(xr[i * cols + k] / s));
                qi = @max(@as(i32, -8), @min(@as(i32, 7), qi));
                xi4[i * cols + k] = @intCast(qi);
            }
        }
        var num_sim: f64 = 0;
        var num_truth: f64 = 0;
        var den: f64 = 0;
        for (0..m) |i| {
            for (0..rows) |j| {
                var acc: i32 = 0;
                var truth: f64 = 0;
                for (0..cols) |k| {
                    acc += @as(i32, xi4[i * cols + k]) * @as(i32, wu[j * cols + k]);
                    truth += @as(f64, xr[i * cols + k]) * (@as(f64, @floatFromInt(wu[j * cols + k])) * wscale[j]);
                }
                const sim: f64 = @as(f64, @floatFromInt(acc)) * ascale[i] * wscale[j];
                const g: f64 = y_gpu[i * rows + j];
                num_sim += (g - sim) * (g - sim);
                num_truth += (g - truth) * (g - truth);
                den += truth * truth;
            }
        }
        const rel_sim = @sqrt(num_sim / den);
        const rel_truth = @sqrt(num_truth / den);
        try stdout.print("i4 linear {d}x{d}x{d}: rel vs cpu-sim {d:.6} (wiring), rel vs f32 {d:.4} (int4 acc)\n", .{ m, rows, cols, rel_sim, rel_truth });
        try stdout.flush();
        if (rel_sim > 1e-3) return error.CudaError;
    }
    try fusedKindRates(ctx, stdout);
}

/// Times the fused GEMM per operand kind at one shape, interleaved, so the ratio is the
/// tensor-core rate of each kind's `mma` (Ampere runs s4 at twice s8).
fn fusedKindRates(ctx: *Context, stdout: anytype) !void {
    const m: usize = 7680;
    const rows: usize = 6144;
    const cols: usize = 6144;
    const sm = ctx.cc_major * 10 + ctx.cc_minor;
    var kinds: [4]IgemmKind = undefined;
    var n_kinds: usize = 0;
    for ([_]IgemmKind{ .s8, .s4, .e4m3, .nvf4 }) |kind| {
        const ok = switch (kind) {
            .e4m3 => sm >= fp8_need.sm,
            .nvf4 => ctx.cc_major == 12,
            else => true,
        };
        if (!ok) continue;
        kinds[n_kinds] = kind;
        n_kinds += 1;
    }
    var fns: [4]cu.CUfunction = undefined;
    var mods: [4]ctxmod.Module = undefined;
    for (kinds[0..n_kinds], 0..) |kind, i| {
        const ptx_src = try buildIgemmPipe(gpa, 64, true, kind, true, .f32);
        defer gpa.free(ptx_src);
        mods[i] = try ctx.loadModule(ptx_src);
        fns[i] = try mods[i].getFunction(ctx, kind.entry(true, false));
    }
    defer for (mods[0..n_kinds]) |*md| md.unload(ctx);

    // Operands sized for s8; the 4-bit kinds read half of each. Nonzero data, since a
    // power-capped card clocks higher on zeros, and no byte is an e4m3 NaN (0x7f or
    // 0xff). Every nvf4 block scale is 1.0 (0x38).
    var a_d = try ctx.alloc(m * cols);
    defer ctx.free(&a_d);
    var w_d = try ctx.alloc(rows * cols);
    defer ctx.free(&w_d);
    var as_d = try ctx.alloc(m * 4);
    defer ctx.free(&as_d);
    var ws_d = try ctx.alloc(rows * 4);
    defer ctx.free(&ws_d);
    var y_d = try ctx.alloc(m * rows * 4);
    defer ctx.free(&y_d);
    var sa_d = try ctx.alloc(nvf4ScaleBytes(m, cols));
    defer ctx.free(&sa_d);
    var sb_d = try ctx.alloc(nvf4ScaleBytes(rows, cols));
    defer ctx.free(&sb_d);
    try ctx.memsetD32(a_d, 0x352a1346, m * cols / 4);
    try ctx.memsetD32(w_d, 0x2b46135a, rows * cols / 4);
    try ctx.memsetD32(sa_d, 0x38383838, nvf4ScaleBytes(m, cols) / 4);
    try ctx.memsetD32(sb_d, 0x38383838, nvf4ScaleBytes(rows, cols) / 4);

    const timer = try ctx.timerCreate();
    defer ctx.timerDestroy(timer);
    var best: [4]f32 = @splat(std.math.floatMax(f32));
    for (0..12) |rep| for (0..n_kinds) |j| {
        const i = if (rep % 2 == 0) j else n_kinds - 1 - j;
        var pa = a_d.ptr;
        var pb = w_d.ptr;
        var pc = y_d.ptr;
        var pn: u32 = @intCast(rows);
        var pk: u32 = @intCast(cols);
        var pas = as_d.ptr;
        var pws: u64 = if (kinds[i] == .s8 or kinds[i] == .s4) ws_d.ptr else 0;
        var no_bias: u64 = 0;
        var pm: u32 = @intCast(m);
        var wsc: f32 = 1.0;
        var psa = sa_d.ptr;
        var psb = sb_d.ptr;
        var params = [_]?*anyopaque{ @ptrCast(&pa), @ptrCast(&pb), @ptrCast(&pc), @ptrCast(&pn), @ptrCast(&pk), @ptrCast(&pas), @ptrCast(&pws), @ptrCast(&no_bias), @ptrCast(&pm), @ptrCast(&wsc), @ptrCast(&pc), @ptrCast(&pc), @ptrCast(&pn), @ptrCast(&psa), @ptrCast(&psb) };
        const np: usize = if (kinds[i] == .nvf4) params.len else params.len - 2;
        try ctx.timerBegin(timer);
        try ctx.launch(fns[i], .{ @intCast(rows / 128), @intCast(m / 128), 1 }, .{ 128, 1, 1 }, 0, params[0..np]);
        best[i] = @min(best[i], try ctx.timerEndMs(timer));
    };
    const ops: f64 = 2.0 * @as(f64, @floatFromInt(m * rows * cols));
    for (kinds[0..n_kinds], best[0..n_kinds]) |kind, ms|
        try stdout.print("fused {t} {d}x{d}x{d}: {d:.3} ms, {d:.1} TOPS ({d:.2}x s8)\n", .{ kind, m, rows, cols, ms, ops / (ms * 1e9), best[0] / ms });
    try stdout.flush();
}

/// Full int8 convrot linear validation: prep (rotate+quantize) -> IMMA GEMM ->
/// rescale, checked against the same CPU replica as `gpu-i8-test`
/// (rel-vs-cpu-sim = wiring exactness; rel-vs-f32 = int8 accuracy). Exercises
/// >48 KB dynamic shared for cols=16384.
pub fn i8LinearTest(ctx: *Context, io: anytype, stdout: anytype) !void {
    const convrot = @import("tp_ops").convrot;

    const pipe_ptx = try buildIgemmPipe(gpa, 64, false, .s8, true, .f32);
    defer gpa.free(pipe_ptx);
    var gmod = try ctx.loadModule(pipe_ptx);
    defer gmod.unload(ctx);
    const f_gemm = try gmod.getFunction(ctx, "igemm_pipe");

    var rmod = try ctx.loadModule(irescalePtx(.f32));
    defer rmod.unload(ctx);
    const f_rescale = try rmod.getFunction(ctx, "irescale");

    // Stage-A fused GEMM: rescale folded into the C-store (no s32 acc buffer,
    // no separate rescale pass), output f32 y directly.
    const fused_ptx = try buildIgemmPipe(gpa, 64, true, .s8, true, .f32);
    defer gpa.free(fused_ptx);
    var fmod = try ctx.loadModule(fused_ptx);
    defer fmod.unload(ctx);
    const f_fused = try fmod.getFunction(ctx, "igemm_pipe_fused");

    const LCase = struct { m: usize, rows: usize, cols: usize };
    const lcases = [_]LCase{
        .{ .m = 128, .rows = 128, .cols = 1024 },
        .{ .m = 128, .rows = 256, .cols = 6144 },
        .{ .m = 128, .rows = 128, .cols = 16384 }, // mlp.down cols, f32 rotation in >48KB shared
        .{ .m = 256, .rows = 384, .cols = 6144 },
        .{ .m = 1152, .rows = 256, .cols = 1024 }, // 9 M tiles, a partial `groupedTile` group
    };
    var prng = std.Random.DefaultPrng.init(9);
    const rand = prng.random();

    for (lcases) |c| {
        const m = c.m;
        const rows = c.rows;
        const cols = c.cols;

        const prep_ptx = try buildPrep(gpa, cols, .s8, .f32, .none, 0, true, false, .{});
        defer gpa.free(prep_ptx);
        var pmod = try ctx.loadModule(prep_ptx);
        defer pmod.unload(ctx);
        const f_prep = try pmod.getFunction(ctx, "iprep");
        const shb = prepSharedBytes(cols, false);
        try ctx.setMaxDynamicShared(f_prep, shb);

        const xf = try gpa.alloc(f32, m * cols);
        defer gpa.free(xf);
        for (xf) |*v| v.* = rand.floatNorm(f32);
        const wb = try gpa.alloc(u8, rows * cols); // pre-rotated int8 weight
        defer gpa.free(wb);
        for (wb) |*v| v.* = @bitCast(rand.int(i8));
        const wscale = try gpa.alloc(f32, rows);
        defer gpa.free(wscale);
        for (wscale) |*s| s.* = 0.001 + rand.float(f32) * 0.02;

        var x_d = try ctx.alloc(m * cols * 4);
        defer ctx.free(&x_d);
        var q_d = try ctx.alloc(m * cols); // packed int8
        defer ctx.free(&q_d);
        var as_d = try ctx.alloc(m * 4); // act_scale
        defer ctx.free(&as_d);
        var w_d = try ctx.alloc(rows * cols);
        defer ctx.free(&w_d);
        var ws_d = try ctx.alloc(rows * 4);
        defer ctx.free(&ws_d);
        var acc_d = try ctx.alloc(m * rows * 4);
        defer ctx.free(&acc_d);
        var y_d = try ctx.alloc(m * rows * 4);
        defer ctx.free(&y_d);
        try ctx.upload(x_d, std.mem.sliceAsBytes(xf));
        try ctx.upload(w_d, wb);
        try ctx.upload(ws_d, std.mem.sliceAsBytes(wscale));

        // prep
        var px = x_d.ptr;
        var pq = q_d.ptr;
        var pas = as_d.ptr;
        var pp = [_]?*anyopaque{ @ptrCast(&px), @ptrCast(&pq), @ptrCast(&pas) };
        try ctx.launch(f_prep, .{ @intCast(m), 1, 1 }, .{ 256, 1, 1 }, @intCast(shb), &pp);
        // gemm: A=q [m][cols], B=w [rows][cols] -> acc [m][rows]
        var pa = q_d.ptr;
        var pb = w_d.ptr;
        var pc = acc_d.ptr;
        var pn: u32 = @intCast(rows);
        var pk: u32 = @intCast(cols);
        var pg = [_]?*anyopaque{ @ptrCast(&pa), @ptrCast(&pb), @ptrCast(&pc), @ptrCast(&pn), @ptrCast(&pk) };
        try ctx.launch(f_gemm, .{ @intCast(rows / 128), @intCast(m / 128), 1 }, .{ 128, 1, 1 }, 0, &pg);
        // rescale
        const total: u32 = @intCast(m * rows);
        var racc = acc_d.ptr;
        var ry = y_d.ptr;
        var ras = as_d.ptr;
        var rws = ws_d.ptr;
        var rrows: u32 = @intCast(rows);
        var rtot: u32 = total;
        var no_bias: u64 = 0;
        var pr = [_]?*anyopaque{ @ptrCast(&racc), @ptrCast(&ry), @ptrCast(&ras), @ptrCast(&rws), @ptrCast(&rrows), @ptrCast(&rtot), @ptrCast(&no_bias) };
        try ctx.launch(f_rescale, .{ (total + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, &pr);

        const yg = try gpa.alloc(u8, m * rows * 4);
        defer gpa.free(yg);
        try ctx.download(y_d, yg);
        const y_gpu: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, yg));

        // CPU replica of the same int8 pipeline (mirrors main.zig gpuI8Test).
        const xr = try gpa.dupe(f32, xf);
        defer gpa.free(xr);
        const xi8 = try gpa.alloc(i8, m * cols);
        defer gpa.free(xi8);
        const ascale = try gpa.alloc(f32, m);
        defer gpa.free(ascale);
        for (0..m) |i| {
            convrot.rotate(xr[i * cols ..][0..cols]);
            var amax: f32 = 0;
            for (xr[i * cols ..][0..cols]) |v| amax = @max(amax, @abs(v));
            const s = @max(amax / 127.0, 1e-12);
            ascale[i] = s;
            for (0..cols) |k| {
                var qi: i32 = @intFromFloat(@round(xr[i * cols + k] / s));
                qi = @max(@as(i32, -127), @min(@as(i32, 127), qi));
                xi8[i * cols + k] = @intCast(qi);
            }
        }
        const sim_arr = try gpa.alloc(f64, m * rows);
        defer gpa.free(sim_arr);
        var num_sim: f64 = 0;
        var num_truth: f64 = 0;
        var den: f64 = 0;
        for (0..m) |i| {
            for (0..rows) |j| {
                var acc: i32 = 0;
                var truth: f64 = 0;
                for (0..cols) |k| {
                    acc += @as(i32, xi8[i * cols + k]) * @as(i32, @as(i8, @bitCast(wb[j * cols + k])));
                    truth += @as(f64, xr[i * cols + k]) * (@as(f64, @floatFromInt(@as(i8, @bitCast(wb[j * cols + k])))) * wscale[j]);
                }
                const sim: f64 = @as(f64, @floatFromInt(acc)) * ascale[i] * wscale[j];
                sim_arr[i * rows + j] = sim;
                const g: f64 = y_gpu[i * rows + j];
                num_sim += (g - sim) * (g - sim);
                num_truth += (g - truth) * (g - truth);
                den += truth * truth;
            }
        }
        const rel_sim = @sqrt(num_sim / den);
        const rel_truth = @sqrt(num_truth / den);

        // Stage-A fused GEMM path: prep -> fused gemm (rescale in C-store) -> y.
        var fa2 = q_d.ptr;
        var fb2 = w_d.ptr;
        var fc2 = y_d.ptr;
        var fn2: u32 = @intCast(rows);
        var fk2: u32 = @intCast(cols);
        var fas = as_d.ptr;
        var fws = ws_d.ptr;
        var fm2: u32 = @intCast(m);
        var fwsc: f32 = 1.0;
        var pf = [_]?*anyopaque{ @ptrCast(&fa2), @ptrCast(&fb2), @ptrCast(&fc2), @ptrCast(&fn2), @ptrCast(&fk2), @ptrCast(&fas), @ptrCast(&fws), @ptrCast(&no_bias), @ptrCast(&fm2), @ptrCast(&fwsc), @ptrCast(&fc2), @ptrCast(&fc2), @ptrCast(&fn2) };
        try ctx.launch(f_fused, .{ @intCast(rows / 128), @intCast(m / 128), 1 }, .{ 128, 1, 1 }, 0, &pf);
        try ctx.download(y_d, yg);
        var num_fused: f64 = 0;
        for (0..m * rows) |ix| {
            const d = @as(f64, y_gpu[ix]) - sim_arr[ix];
            num_fused += d * d;
        }
        const rel_fused = @sqrt(num_fused / den);

        // Both epilogues again with a bias at the output's own RMS.
        const rms: f64 = @sqrt(den / @as(f64, @floatFromInt(m * rows)));
        const bias = try gpa.alloc(f32, rows);
        defer gpa.free(bias);
        for (bias, 0..) |*v, j| v.* = @floatCast(rms * @sin(@as(f64, @floatFromInt(j)) * 0.37));
        var bias_d = try ctx.alloc(rows * 4);
        defer ctx.free(&bias_d);
        try ctx.upload(bias_d, std.mem.sliceAsBytes(bias));
        var rel_bias = [2]f64{ 0, 0 };
        for (&rel_bias, 0..) |*rel, pass| {
            no_bias = bias_d.ptr;
            defer no_bias = 0;
            if (pass == 0)
                try ctx.launch(f_fused, .{ @intCast(rows / 128), @intCast(m / 128), 1 }, .{ 128, 1, 1 }, 0, &pf)
            else
                try ctx.launch(f_rescale, .{ (total + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, &pr);
            try ctx.download(y_d, yg);
            var num: f64 = 0;
            var den_b: f64 = 0;
            for (0..m) |i| for (0..rows) |j| {
                const want = sim_arr[i * rows + j] + bias[j];
                const d = @as(f64, y_gpu[i * rows + j]) - want;
                num += d * d;
                den_b += want * want;
            };
            rel.* = @sqrt(num / den_b);
        }
        try stdout.print("i8 linear {d}x{d}x{d}: rel vs cpu-sim {d:.6} (wiring), rel vs f32 {d:.4} (int8 acc), fused {d:.6}, +bias fused {d:.6} irescale {d:.6}\n", .{ m, rows, cols, rel_sim, rel_truth, rel_fused, rel_bias[0], rel_bias[1] });
        try stdout.flush();
        if (rel_sim > 1e-3 or rel_truth > 0.03 or rel_fused > 1e-3 or rel_bias[0] > 1e-3 or rel_bias[1] > 1e-3) return error.CudaError;
    }
    _ = io;

    // --- DiT-shape timing: decompose the full linear (prep|gemm|rescale). ---
    const timer = try ctx.timerCreate();
    defer ctx.timerDestroy(timer);
    const TCase = struct { m: usize, rows: usize, cols: usize };
    const tcases = [_]TCase{
        .{ .m = 7680, .rows = 6144, .cols = 6144 }, // qkv/gate @1120x1680
        .{ .m = 7680, .rows = 16384, .cols = 6144 }, // mlp gate/up
        .{ .m = 7680, .rows = 6144, .cols = 16384 }, // mlp.down
    };
    for (tcases) |c| {
        const m = c.m;
        const rows = c.rows;
        const cols = c.cols;
        const prep_ptx = try buildPrep(gpa, cols, .s8, .f32, .none, 0, true, false, .{});
        defer gpa.free(prep_ptx);
        var pmod = try ctx.loadModule(prep_ptx);
        defer pmod.unload(ctx);
        const f_prep = try pmod.getFunction(ctx, "iprep");
        const shb = prepSharedBytes(cols, false);
        try ctx.setMaxDynamicShared(f_prep, shb);

        var x_d = try ctx.alloc(m * cols * 4);
        defer ctx.free(&x_d);
        var q_d = try ctx.alloc(m * cols);
        defer ctx.free(&q_d);
        var as_d = try ctx.alloc(m * 4);
        defer ctx.free(&as_d);
        var w_d = try ctx.alloc(rows * cols);
        defer ctx.free(&w_d);
        var ws_d = try ctx.alloc(rows * 4);
        defer ctx.free(&ws_d);
        var acc_d = try ctx.alloc(m * rows * 4);
        defer ctx.free(&acc_d);
        var y_d = try ctx.alloc(m * rows * 4);
        defer ctx.free(&y_d);

        var px = x_d.ptr;
        var pq = q_d.ptr;
        var pas = as_d.ptr;
        var pp = [_]?*anyopaque{ @ptrCast(&px), @ptrCast(&pq), @ptrCast(&pas) };
        var pa = q_d.ptr;
        var pb = w_d.ptr;
        var pc = acc_d.ptr;
        var pn: u32 = @intCast(rows);
        var pk: u32 = @intCast(cols);
        var pg = [_]?*anyopaque{ @ptrCast(&pa), @ptrCast(&pb), @ptrCast(&pc), @ptrCast(&pn), @ptrCast(&pk) };
        const total: u32 = @intCast(m * rows);
        var racc = acc_d.ptr;
        var ry = y_d.ptr;
        var ras = as_d.ptr;
        var rws = ws_d.ptr;
        var rrows: u32 = @intCast(rows);
        var rtot: u32 = total;
        var no_bias: u64 = 0;
        var pr = [_]?*anyopaque{ @ptrCast(&racc), @ptrCast(&ry), @ptrCast(&ras), @ptrCast(&rws), @ptrCast(&rrows), @ptrCast(&rtot), @ptrCast(&no_bias) };

        // fused GEMM params (rescale in C-store; writes y_d directly)
        var fas = as_d.ptr;
        var fws = ws_d.ptr;
        var pmz: u32 = @intCast(m);
        var wscz: f32 = 1.0;
        var pfz = [_]?*anyopaque{ @ptrCast(&pa), @ptrCast(&pb), @ptrCast(&ry), @ptrCast(&pn), @ptrCast(&pk), @ptrCast(&fas), @ptrCast(&fws), @ptrCast(&no_bias), @ptrCast(&pmz), @ptrCast(&wscz), @ptrCast(&ry), @ptrCast(&ry), @ptrCast(&pn) };
        const gg = [3]u32{ @intCast(rows / 128), @intCast(m / 128), 1 };
        const gb = [3]u32{ 128, 1, 1 };

        var best_prep: f32 = std.math.floatMax(f32);
        var best_gemm: f32 = std.math.floatMax(f32);
        var best_resc: f32 = std.math.floatMax(f32);
        var best_full: f32 = std.math.floatMax(f32);
        var best_fused: f32 = std.math.floatMax(f32); // prep + fused gemm
        // warm
        try ctx.launch(f_prep, .{ @intCast(m), 1, 1 }, .{ 256, 1, 1 }, @intCast(shb), &pp);
        try ctx.launch(f_gemm, gg, gb, 0, &pg);
        try ctx.launch(f_rescale, .{ (total + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, &pr);
        try ctx.launch(f_fused, gg, gb, 0, &pfz);
        try ctx.synchronize();
        for (0..10) |_| {
            try ctx.timerBegin(timer);
            try ctx.launch(f_prep, .{ @intCast(m), 1, 1 }, .{ 256, 1, 1 }, @intCast(shb), &pp);
            best_prep = @min(best_prep, try ctx.timerEndMs(timer));
            try ctx.timerBegin(timer);
            try ctx.launch(f_gemm, gg, gb, 0, &pg);
            best_gemm = @min(best_gemm, try ctx.timerEndMs(timer));
            try ctx.timerBegin(timer);
            try ctx.launch(f_rescale, .{ (total + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, &pr);
            best_resc = @min(best_resc, try ctx.timerEndMs(timer));
            try ctx.timerBegin(timer);
            try ctx.launch(f_prep, .{ @intCast(m), 1, 1 }, .{ 256, 1, 1 }, @intCast(shb), &pp);
            try ctx.launch(f_gemm, gg, gb, 0, &pg);
            try ctx.launch(f_rescale, .{ (total + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, &pr);
            best_full = @min(best_full, try ctx.timerEndMs(timer));
            try ctx.timerBegin(timer);
            try ctx.launch(f_prep, .{ @intCast(m), 1, 1 }, .{ 256, 1, 1 }, @intCast(shb), &pp);
            try ctx.launch(f_fused, gg, gb, 0, &pfz);
            best_fused = @min(best_fused, try ctx.timerEndMs(timer));
        }
        try stdout.print("i8 linear {d}x{d}x{d}: unfused {d:.3} ms (prep {d:.3}+gemm {d:.3}+rescale {d:.3}) | FUSED {d:.3} ms (prep+gemm)\n", .{ m, rows, cols, best_full, best_prep, best_gemm, best_resc, best_fused });
        try stdout.flush();
    }

    try stdout.print("cuda int8 linear OK\n", .{});
}

fn f16bits(x: f32) u16 {
    return @bitCast(@as(f16, @floatCast(x)));
}
fn f16val(u: u16) f32 {
    return @floatCast(@as(f16, @bitCast(u)));
}

/// Validate the f16 tensor-core GEMM (hgemm) and full single-head attention
/// (scores = Q@K^T via hgemm -> softmax_row -> P@V via hgemm with V^T) against
/// CPU references. Attention primitives on the hand-PTX backend.
pub fn attnTest(ctx: *Context, io: anytype, stdout: anytype) !void {
    _ = io;
    const hg_ptx = try buildHgemm(gpa, false, false, false, false, true, false);
    defer gpa.free(hg_ptx);
    var hmod = try ctx.loadModule(hg_ptx);
    defer hmod.unload(ctx);
    const f_hg = try hmod.getFunction(ctx, "hgemm");

    var smod = try ctx.loadModule(softmax_row_ptx);
    defer smod.unload(ctx);
    const f_sm = try smod.getFunction(ctx, "softmax_row");

    // f16-C batched hgemm (used for scores in the DiT attention path).
    const hgc16_ptx = try buildHgemm(gpa, true, true, false, false, true, false);
    defer gpa.free(hgc16_ptx);
    var hc16mod = try ctx.loadModule(hgc16_ptx);
    defer hc16mod.unload(ctx);
    const f_hgc16 = try hc16mod.getFunction(ctx, "hgemm_batched_c16");

    var smf16mod = try ctx.loadModule(softmax_row_f16_ptx);
    defer smf16mod.unload(ctx);
    const f_smf16 = try smf16mod.getFunction(ctx, "softmax_row_f16");

    var prng = std.Random.DefaultPrng.init(21);
    const rand = prng.random();

    // ---- 1. hgemm correctness: C[m][n] = A(f16)[m][k] @ B(f16)[n][k]^T ----
    const HC = struct { m: usize, n: usize, k: usize };
    const hcases = [_]HC{ .{ .m = 128, .n = 128, .k = 128 }, .{ .m = 128, .n = 256, .k = 256 }, .{ .m = 256, .n = 128, .k = 512 } };
    for (hcases) |c| {
        const m = c.m;
        const n = c.n;
        const k = c.k;
        const a16 = try gpa.alloc(u16, m * k);
        defer gpa.free(a16);
        const b16 = try gpa.alloc(u16, n * k);
        defer gpa.free(b16);
        for (a16) |*v| v.* = f16bits(rand.floatNorm(f32) * 0.5);
        for (b16) |*v| v.* = f16bits(rand.floatNorm(f32) * 0.5);
        var a_d = try ctx.alloc(m * k * 2);
        defer ctx.free(&a_d);
        var b_d = try ctx.alloc(n * k * 2);
        defer ctx.free(&b_d);
        var c_d = try ctx.alloc(m * n * 4);
        defer ctx.free(&c_d);
        try ctx.upload(a_d, std.mem.sliceAsBytes(a16));
        try ctx.upload(b_d, std.mem.sliceAsBytes(b16));
        var pa = a_d.ptr;
        var pb = b_d.ptr;
        var pc = c_d.ptr;
        var pn: u32 = @intCast(n);
        var pk: u32 = @intCast(k);
        var pg = [_]?*anyopaque{ @ptrCast(&pa), @ptrCast(&pb), @ptrCast(&pc), @ptrCast(&pn), @ptrCast(&pk) };
        try ctx.launch(f_hg, .{ @intCast(n / 128), @intCast(m / 128), 1 }, .{ 128, 1, 1 }, 0, &pg);
        const cg = try gpa.alloc(u8, m * n * 4);
        defer gpa.free(cg);
        try ctx.download(c_d, cg);
        const cf: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, cg));
        var num: f64 = 0;
        var den: f64 = 0;
        for (0..m) |i| {
            for (0..n) |j| {
                var acc: f32 = 0;
                for (0..k) |kk| acc += f16val(a16[i * k + kk]) * f16val(b16[j * k + kk]);
                const d = @as(f64, cf[i * n + j]) - acc;
                num += d * d;
                den += @as(f64, acc) * acc;
            }
        }
        const rel = @sqrt(num / den);
        try stdout.print("hgemm {d}x{d}x{d}: rel vs f16-cpu {d:.5}\n", .{ m, n, k, rel });
        if (rel > 2e-2) return error.CudaError;

        // f16-C batched variant, gs=2 (two identical batches, exercises the
        // grid.z batch C offset with shl-1). Compare BOTH batches to cf.
        var a2_d = try ctx.alloc(2 * m * k * 2);
        defer ctx.free(&a2_d);
        var b2_d = try ctx.alloc(2 * n * k * 2);
        defer ctx.free(&b2_d);
        var c16_d = try ctx.alloc(2 * m * n * 2);
        defer ctx.free(&c16_d);
        try ctx.upload(.{ .ptr = a2_d.ptr, .bytes = m * k * 2 }, std.mem.sliceAsBytes(a16));
        try ctx.upload(.{ .ptr = a2_d.ptr + m * k * 2, .bytes = m * k * 2 }, std.mem.sliceAsBytes(a16));
        try ctx.upload(.{ .ptr = b2_d.ptr, .bytes = n * k * 2 }, std.mem.sliceAsBytes(b16));
        try ctx.upload(.{ .ptr = b2_d.ptr + n * k * 2, .bytes = n * k * 2 }, std.mem.sliceAsBytes(b16));
        var qa = a2_d.ptr;
        var qb = b2_d.ptr;
        var qc = c16_d.ptr;
        var qn: u32 = @intCast(n);
        var qk: u32 = @intCast(k);
        var sa: u32 = @intCast(m * k);
        var sb: u32 = @intCast(n * k);
        var sc: u32 = @intCast(m * n);
        var sc1: f32 = 1.0;
        var qg = [_]?*anyopaque{ @ptrCast(&qa), @ptrCast(&qb), @ptrCast(&qc), @ptrCast(&qn), @ptrCast(&qk), @ptrCast(&sa), @ptrCast(&sb), @ptrCast(&sc), @ptrCast(&sc1) };
        try ctx.launch(f_hgc16, .{ @intCast(n / 128), @intCast(m / 128), 2 }, .{ 128, 1, 1 }, 0, &qg);
        const c16g = try gpa.alloc(u8, 2 * m * n * 2);
        defer gpa.free(c16g);
        try ctx.download(c16_d, c16g);
        const c16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, c16g));
        for ([_]usize{ 0, 1 }) |z| {
            var n2: f64 = 0;
            var d2: f64 = 0;
            for (0..m * n) |i| {
                const dd = @as(f64, f16val(c16[z * m * n + i])) - cf[i];
                n2 += dd * dd;
                d2 += @as(f64, cf[i]) * cf[i];
            }
            const rel16 = @sqrt(n2 / d2);
            try stdout.print("hgemm_c16 {d}x{d}x{d} batch{d}: rel vs f32-C {d:.5}\n", .{ m, n, k, z, rel16 });
            if (rel16 > 3e-3) return error.CudaError; // f16 rounding of C only
        }
    }

    // ---- 2. single-head attention: seq x hd ----
    const seq = 256;
    const hd = 128;
    const scale: f32 = 1.0 / @sqrt(@as(f32, hd));
    const qf = try gpa.alloc(f32, seq * hd);
    defer gpa.free(qf);
    const kf = try gpa.alloc(f32, seq * hd);
    defer gpa.free(kf);
    const vf = try gpa.alloc(f32, seq * hd);
    defer gpa.free(vf);
    for (qf) |*v| v.* = rand.floatNorm(f32) * 0.3;
    for (kf) |*v| v.* = rand.floatNorm(f32) * 0.3;
    for (vf) |*v| v.* = rand.floatNorm(f32) * 0.3;
    // f16 device copies; Vt = V^T [hd][seq]
    const q16 = try gpa.alloc(u16, seq * hd);
    defer gpa.free(q16);
    const k16 = try gpa.alloc(u16, seq * hd);
    defer gpa.free(k16);
    const vt16 = try gpa.alloc(u16, hd * seq);
    defer gpa.free(vt16);
    for (0..seq * hd) |i| {
        q16[i] = f16bits(qf[i]);
        k16[i] = f16bits(kf[i]);
    }
    for (0..seq) |j| for (0..hd) |c| {
        vt16[c * seq + j] = f16bits(vf[j * hd + c]);
    };

    var q_d = try ctx.alloc(seq * hd * 2);
    defer ctx.free(&q_d);
    var k_d = try ctx.alloc(seq * hd * 2);
    defer ctx.free(&k_d);
    var vt_d = try ctx.alloc(hd * seq * 2);
    defer ctx.free(&vt_d);
    var s_d = try ctx.alloc(seq * seq * 4); // scores f32
    defer ctx.free(&s_d);
    var p_d = try ctx.alloc(seq * seq * 2); // P f16
    defer ctx.free(&p_d);
    var o_d = try ctx.alloc(seq * hd * 4); // out f32
    defer ctx.free(&o_d);
    try ctx.upload(q_d, std.mem.sliceAsBytes(q16));
    try ctx.upload(k_d, std.mem.sliceAsBytes(k16));
    try ctx.upload(vt_d, std.mem.sliceAsBytes(vt16));

    // scores = Q @ K^T  (m=seq, n=seq, k=hd)
    var sa = q_d.ptr;
    var sb = k_d.ptr;
    var sc = s_d.ptr;
    var sn: u32 = @intCast(seq);
    var sk: u32 = @intCast(hd);
    var sp = [_]?*anyopaque{ @ptrCast(&sa), @ptrCast(&sb), @ptrCast(&sc), @ptrCast(&sn), @ptrCast(&sk) };
    try ctx.launch(f_hg, .{ @intCast(seq / 128), @intCast(seq / 128), 1 }, .{ 128, 1, 1 }, 0, &sp);
    // softmax(scale*S) -> P f16
    var ms = s_d.ptr;
    var mp = p_d.ptr;
    var mn: u32 = @intCast(seq);
    var mseq: u32 = @intCast(seq);
    var msc: f32 = scale;
    var mpar = [_]?*anyopaque{ @ptrCast(&ms), @ptrCast(&mp), @ptrCast(&mn), @ptrCast(&mseq), @ptrCast(&msc) };
    try ctx.launch(f_sm, .{ @intCast(seq), 1, 1 }, .{ 256, 1, 1 }, @intCast(seq * 4), &mpar);
    // out = P @ Vt^T  (m=seq, n=hd, k=seq)
    var oa = p_d.ptr;
    var ob = vt_d.ptr;
    var oc = o_d.ptr;
    var on: u32 = @intCast(hd);
    var ok: u32 = @intCast(seq);
    var op = [_]?*anyopaque{ @ptrCast(&oa), @ptrCast(&ob), @ptrCast(&oc), @ptrCast(&on), @ptrCast(&ok) };
    try ctx.launch(f_hg, .{ @intCast(hd / 128), @intCast(seq / 128), 1 }, .{ 128, 1, 1 }, 0, &op);

    const og = try gpa.alloc(u8, seq * hd * 4);
    defer gpa.free(og);
    try ctx.download(o_d, og);
    const o_gpu: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, og));

    // CPU f32 attention reference
    const prow = try gpa.alloc(f32, seq);
    defer gpa.free(prow);
    var num: f64 = 0;
    var den: f64 = 0;
    for (0..seq) |q| {
        var mx: f32 = -std.math.inf(f32);
        for (0..seq) |j| {
            var dot: f32 = 0;
            for (0..hd) |c| dot += qf[q * hd + c] * kf[j * hd + c];
            prow[j] = dot * scale;
            mx = @max(mx, prow[j]);
        }
        var sum: f32 = 0;
        for (0..seq) |j| {
            prow[j] = @exp(prow[j] - mx);
            sum += prow[j];
        }
        for (0..seq) |j| prow[j] /= sum;
        for (0..hd) |c| {
            var acc: f32 = 0;
            for (0..seq) |j| acc += prow[j] * vf[j * hd + c];
            const d = @as(f64, o_gpu[q * hd + c]) - acc;
            num += d * d;
            den += @as(f64, acc) * acc;
        }
    }
    const rel = @sqrt(num / den);
    try stdout.print("attention seq={d} hd={d}: rel vs f32-cpu {d:.5}\n", .{ seq, hd, rel });
    if (rel > 5e-2) return error.CudaError;

    // ---- 3. f16-scores path (hgemm_batched_c16 -> softmax_row_f16 -> P@V) ----
    var s16_d = try ctx.alloc(seq * seq * 2); // scores f16
    defer ctx.free(&s16_d);
    var o2_d = try ctx.alloc(seq * hd * 4);
    defer ctx.free(&o2_d);
    // scores f16: gs=1, strides seq*hd / seq*hd / seq*seq
    var za = q_d.ptr;
    var zb = k_d.ptr;
    var zc = s16_d.ptr;
    var zn: u32 = @intCast(seq);
    var zk: u32 = @intCast(hd);
    var zsa: u32 = @intCast(seq * hd);
    var zsb: u32 = @intCast(seq * hd);
    var zsc: u32 = @intCast(seq * seq);
    var zscale: f32 = scale; // prefold the softmax scale into the f16 scores
    var zp = [_]?*anyopaque{ @ptrCast(&za), @ptrCast(&zb), @ptrCast(&zc), @ptrCast(&zn), @ptrCast(&zk), @ptrCast(&zsa), @ptrCast(&zsb), @ptrCast(&zsc), @ptrCast(&zscale) };
    try ctx.launch(f_hgc16, .{ @intCast(seq / 128), @intCast(seq / 128), 1 }, .{ 128, 1, 1 }, 0, &zp);
    // Zero P first so a broken softmax_f16 can't be masked by stale (correct) P.
    try ctx.memsetD8(.{ .ptr = p_d.ptr, .bytes = seq * seq * 2 }, 0, seq * seq * 2);
    // softmax_f16(S) -> P f16 (scale already folded into S, so scale=1)
    var ws = s16_d.ptr;
    var wp = p_d.ptr;
    var wn: u32 = @intCast(seq);
    var wseq: u32 = @intCast(seq);
    var wsc: f32 = 1.0;
    var wpar = [_]?*anyopaque{ @ptrCast(&ws), @ptrCast(&wp), @ptrCast(&wn), @ptrCast(&wseq), @ptrCast(&wsc) };
    try ctx.launch(f_smf16, .{ @intCast(seq), 1, 1 }, .{ 256, 1, 1 }, 256 * 4, &wpar);
    // P @ Vt^T
    var ya = p_d.ptr;
    var yb = vt_d.ptr;
    var yc = o2_d.ptr;
    var yn: u32 = @intCast(hd);
    var yk: u32 = @intCast(seq);
    var yp = [_]?*anyopaque{ @ptrCast(&ya), @ptrCast(&yb), @ptrCast(&yc), @ptrCast(&yn), @ptrCast(&yk) };
    try ctx.launch(f_hg, .{ @intCast(hd / 128), @intCast(seq / 128), 1 }, .{ 128, 1, 1 }, 0, &yp);
    const o2g = try gpa.alloc(u8, seq * hd * 4);
    defer gpa.free(o2g);
    try ctx.download(o2_d, o2g);
    const o2: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, o2g));
    var n3: f64 = 0;
    var d3: f64 = 0;
    for (0..seq) |q| {
        var mx: f32 = -std.math.inf(f32);
        for (0..seq) |j| {
            var dot: f32 = 0;
            for (0..hd) |c| dot += qf[q * hd + c] * kf[j * hd + c];
            prow[j] = dot * scale;
            mx = @max(mx, prow[j]);
        }
        var sum: f32 = 0;
        for (0..seq) |j| {
            prow[j] = @exp(prow[j] - mx);
            sum += prow[j];
        }
        for (0..seq) |j| prow[j] /= sum;
        for (0..hd) |c| {
            var acc: f32 = 0;
            for (0..seq) |j| acc += prow[j] * vf[j * hd + c];
            const d = @as(f64, o2[q * hd + c]) - acc;
            n3 += d * d;
            d3 += @as(f64, acc) * acc;
        }
    }
    const rel3 = @sqrt(n3 / d3);
    try stdout.print("attention (f16 scores) seq={d} hd={d}: rel vs f32-cpu {d:.5}\n", .{ seq, hd, rel3 });
    if (rel3 > 5e-2) return error.CudaError;
    try stdout.print("cuda attention OK\n", .{});
}

/// `y[yoff + r*n + c] = scale * (x[xoff + r*k ..] . w[c*k ..]) (+ bias[c])` in true f32:
/// a 16x16 block owns a 64x64 tile of y, each thread a 4x4 of it at rows `ty + 16i`,
/// columns `tx + 16j`, with x and w staged through shared memory 16 of k at a time
/// (`As[k][m]`, `Bs[k][n]`, so a k step is one broadcast and one conflict-free read a
/// thread). Grid (ceil(n/64), ceil(m/64)), block (16, 16).
pub fn buildSgemm(alloc: std.mem.Allocator) ![:0]u8 {
    var t: std.ArrayList(u8) = .empty;
    errdefer t.deinit(alloc);
    const w = struct {
        fn f(l: *std.ArrayList(u8), a: std.mem.Allocator, comptime fmt: []const u8, args: anytype) !void {
            try l.print(a, fmt ++ "\n", args);
        }
    }.f;
    try t.appendSlice(alloc, ptx.preamble);
    try w(&t, alloc,
        \\.visible .entry sgemm(.param .u64 p_y, .param .u64 p_x, .param .u64 p_w, .param .u64 p_bias,
        \\  .param .u32 p_m, .param .u32 p_n, .param .u32 p_k, .param .f32 p_scale,
        \\  .param .u32 p_yoff, .param .u32 p_xoff, .param .u32 p_hasbias)
        \\{{
        \\  .shared .align 16 .f32 As[1024];
        \\  .shared .align 16 .f32 Bs[1024];
        \\  .reg .pred %p<8>;
        \\  .reg .b32 %r<64>;
        \\  .reg .f32 %f<48>;
        \\  .reg .b64 %rd<16>;
        \\  ld.param.u64 %rd1, [p_y]; cvta.to.global.u64 %rd1, %rd1;
        \\  ld.param.u64 %rd2, [p_x]; cvta.to.global.u64 %rd2, %rd2;
        \\  ld.param.u64 %rd3, [p_w]; cvta.to.global.u64 %rd3, %rd3;
        \\  ld.param.u64 %rd4, [p_bias]; cvta.to.global.u64 %rd4, %rd4;
        \\  ld.param.u32 %r1, [p_m]; ld.param.u32 %r2, [p_n]; ld.param.u32 %r3, [p_k];
        \\  ld.param.f32 %f40, [p_scale];
        \\  ld.param.u32 %r4, [p_yoff]; ld.param.u32 %r5, [p_xoff]; ld.param.u32 %r6, [p_hasbias];
        \\  mov.u32 %r7, %tid.x; mov.u32 %r8, %tid.y;
        \\  mov.u32 %r9, %ctaid.x; mov.u32 %r10, %ctaid.y;
        \\  shl.b32 %r11, %r10, 6;
        \\  shl.b32 %r12, %r9, 6;
        \\  shl.b32 %r13, %r8, 4; add.u32 %r13, %r13, %r7;
        \\  mov.u32 %r15, As; mov.u32 %r16, Bs;
        \\  shl.b32 %r17, %r8, 2; add.u32 %r17, %r17, %r15;
        \\  shl.b32 %r18, %r7, 2; add.u32 %r18, %r18, %r16;
        \\  mov.u32 %r14, 0;
    , .{});
    for (0..16) |a| try w(&t, alloc, "  mov.f32 %f{d}, 0f00000000;", .{a});
    try w(&t, alloc, "KLOOP:\n  setp.ge.u32 %p1, %r14, %r3; @%p1 bra KEND;", .{});
    // Each thread stages 4 of the 1024 elements of each tile: e = t + 256q, row e/16,
    // k e%16, zero past the matrix.
    for (0..4) |q| {
        try w(&t, alloc,
            \\  add.u32 %r20, %r13, {d};
            \\  shr.u32 %r21, %r20, 4; and.b32 %r22, %r20, 15;
            \\  add.u32 %r23, %r14, %r22; setp.lt.u32 %p2, %r23, %r3;
            \\  shl.b32 %r24, %r22, 6; add.u32 %r24, %r24, %r21; shl.b32 %r24, %r24, 2;
            \\  add.u32 %r25, %r11, %r21; setp.lt.u32 %p3, %r25, %r1; and.pred %p3, %p3, %p2;
            \\  mov.f32 %f41, 0f00000000;
            \\  mad.lo.u32 %r26, %r25, %r3, %r23; add.u32 %r26, %r26, %r5;
            \\  mul.wide.u32 %rd5, %r26, 4; add.s64 %rd6, %rd2, %rd5;
            \\  @%p3 ld.global.f32 %f41, [%rd6];
            \\  add.u32 %r27, %r15, %r24; st.shared.f32 [%r27], %f41;
            \\  add.u32 %r28, %r12, %r21; setp.lt.u32 %p4, %r28, %r2; and.pred %p4, %p4, %p2;
            \\  mov.f32 %f42, 0f00000000;
            \\  mad.lo.u32 %r29, %r28, %r3, %r23;
            \\  mul.wide.u32 %rd7, %r29, 4; add.s64 %rd8, %rd3, %rd7;
            \\  @%p4 ld.global.f32 %f42, [%rd8];
            \\  add.u32 %r30, %r16, %r24; st.shared.f32 [%r30], %f42;
        , .{256 * q});
    }
    try w(&t, alloc, "  bar.sync 0;", .{});
    for (0..16) |kk| {
        for (0..4) |i| try w(&t, alloc, "  ld.shared.f32 %f{d}, [%r17+{d}];", .{ 16 + i, (kk * 64 + 16 * i) * 4 });
        for (0..4) |j| try w(&t, alloc, "  ld.shared.f32 %f{d}, [%r18+{d}];", .{ 20 + j, (kk * 64 + 16 * j) * 4 });
        for (0..4) |i| for (0..4) |j| try w(&t, alloc, "  fma.rn.f32 %f{d}, %f{d}, %f{d}, %f{d};", .{ i * 4 + j, 16 + i, 20 + j, i * 4 + j });
    }
    try w(&t, alloc, "  bar.sync 0;\n  add.u32 %r14, %r14, 16;\n  bra KLOOP;\nKEND:", .{});
    for (0..4) |i| for (0..4) |j| {
        try w(&t, alloc,
            \\  add.u32 %r31, %r11, %r8; add.u32 %r31, %r31, {d};
            \\  add.u32 %r32, %r12, %r7; add.u32 %r32, %r32, {d};
            \\  setp.lt.u32 %p5, %r31, %r1; setp.lt.u32 %p6, %r32, %r2; and.pred %p5, %p5, %p6;
            \\  @!%p5 bra SKIP{d};
            \\  mul.f32 %f43, %f{d}, %f40;
            \\  setp.ne.u32 %p7, %r6, 0;
            \\  mul.wide.u32 %rd9, %r32, 4; add.s64 %rd10, %rd4, %rd9;
            \\  @%p7 ld.global.f32 %f44, [%rd10];
            \\  @%p7 add.f32 %f43, %f43, %f44;
            \\  mad.lo.u32 %r33, %r31, %r2, %r32; add.u32 %r33, %r33, %r4;
            \\  mul.wide.u32 %rd11, %r33, 4; add.s64 %rd12, %rd1, %rd11;
            \\  st.global.f32 [%rd12], %f43;
            \\SKIP{d}:
        , .{ 16 * i, 16 * j, i * 4 + j, i * 4 + j, i * 4 + j });
    };
    try w(&t, alloc, "  ret;\n}}", .{});
    return t.toOwnedSliceSentinel(alloc, 0);
}

// ---------------------------------------------------------------------------
// MMQ, q4_k weight x q8_1 activation on the s8 tensor cores, with the
// dequantized weight NEVER materialized in global memory.
//
// The m>1 fallback (`opMatmulQuant`) expands the whole weight matrix to f16 in
// global memory and then runs an f16 GEMM, so a prefill that steps the model in
// chunks re-expands every weight once per chunk. Measured on gemma4 31B Q4_K_M:
// that expansion alone is ~23% of prefill wall time, and the GEMM it feeds then
// re-reads the result at 16 bits/elem instead of q4_k's 4.5.
//
// MMQ feeds `mma.m16n8k32.s8` straight from the packed nibbles. A k-quant's
// scale changes every 32 elements, so the integer accumulator can only run for
// ONE 32-elem sub-block before it must be folded into f32: the loop is one mma
// per sub-block followed by a scaled accumulate (the same shape as llama.cpp's
// mma mmq).
//
//   v = d*sc*q - dmin*m            (q4_k; sc/m per 32-elem sub-block)
//   Σ_k v_k*a_k = d*sc*da*Σ(q*qa) - dmin*m*da*Σ(qa)
//
// The first term is the mma's s32 output; the second needs Σ(qa) per activation
// block, which `quantize_q8_1` stores in its trailing `s` region.
//
// Tiling: one warp owns 16 rows x nt*8 tokens and holds nt*4 f32 accumulators.
// The weight fragments are loaded once per k-step and reused across all nt
// column tiles, so the weight is read once per row-tile per nt*8 tokens. nt*8
// must be >= 128 to beat the f16 path's traffic: at nt=16 a 256-token chunk
// reads the weight twice (~35 GB for this model) versus the f16 path's expand
// + re-read (~122 GB).
//
// Only the ACTIVATION scales go through shared memory. Reading them straight
// from global would cost 4 scalar loads per mma (they are indexed by both the
// column and the sub-block, so nothing hoists); staged per super-block by the
// whole block they cost 8 vector-ish loads per 8 mmas instead.
//
// Requires cols % 256 == 0 and rows % (16*warps) == 0. `n` is free, the column
// tiles are predicated. Entry `mmq_q4_k`.
// ---------------------------------------------------------------------------

/// Emit the q4_k sub-block scale/min decode for a COMPILE-TIME sub-block index
/// `is` (0..7), mirroring ggml's `get_scale_min_k4`. At comptime the reference
/// implementation's data-dependent branch and variable shifts fold into
/// immediates. `s1/s2/s3` hold header bytes 4..7, 8..11, 12..15; `t` is scratch.
fn q4kScaleMin(
    b: *ptx.Builder,
    is: usize,
    s1: []const u8,
    s2: []const u8,
    s3: []const u8,
    sc: []const u8,
    mn: []const u8,
    t: []const u8,
) !void {
    if (is < 4) {
        const sh = is * 8;
        try b.linef("shr.u32 {s}, {s}, {d};", .{ sc, s1, sh });
        try b.linef("and.b32 {s}, {s}, 63;", .{ sc, sc });
        try b.linef("shr.u32 {s}, {s}, {d};", .{ mn, s2, sh });
        try b.linef("and.b32 {s}, {s}, 63;", .{ mn, mn });
    } else {
        // sc = (scales[is+4] & 0xF) | ((scales[is-4] >> 6) << 4)
        // mn = (scales[is+4] >>  4) | ((scales[is]   >> 6) << 4)
        const sh = (is - 4) * 8;
        try b.linef("shr.u32 {s}, {s}, {d};", .{ t, s3, sh });
        try b.linef("and.b32 {s}, {s}, 15;", .{ sc, t });
        try b.linef("shr.u32 {s}, {s}, 4;", .{ mn, t });
        try b.linef("and.b32 {s}, {s}, 15;", .{ mn, mn });
        try b.linef("shr.u32 {s}, {s}, {d};", .{ t, s1, sh });
        try b.linef("shr.u32 {s}, {s}, 6;", .{ t, t });
        try b.linef("and.b32 {s}, {s}, 3;", .{ t, t });
        try b.linef("shl.b32 {s}, {s}, 4;", .{ t, t });
        try b.linef("or.b32 {s}, {s}, {s};", .{ sc, sc, t });
        try b.linef("shr.u32 {s}, {s}, {d};", .{ t, s2, sh });
        try b.linef("shr.u32 {s}, {s}, 6;", .{ t, t });
        try b.linef("and.b32 {s}, {s}, 3;", .{ t, t });
        try b.linef("shl.b32 {s}, {s}, 4;", .{ t, t });
        try b.linef("or.b32 {s}, {s}, {s};", .{ mn, mn, t });
    }
}

/// q4_k MMQ (see the block comment above). `nt` = 8-token column tiles per warp,
/// `warps` = warps per block (each owning its own 16 rows, all sharing columns).
/// Grid: x = ceil(n/(nt*8)), y = rows/(16*warps), block = 32*warps threads.
///   p_w      q4_k weight, row-major, row stride (cols/256)*144
///   p_x      quantize_q8_1 output: f32 d[n*cols/32] | i8 qs[n*cols] | f32 s[n*cols/32]
///   p_y      f32 [n][rows] (y[t*rows + r]), the layout both existing paths write
///   p_scale  multiplies the result
pub fn buildMmqQ4K(alloc: std.mem.Allocator, nt: usize, warps: usize) ![:0]u8 {
    std.debug.assert(nt >= 1 and warps >= 1);
    const nthreads = 32 * warps;
    const sd_bytes = nt * 8 * 8 * 4; // [nt*8 cols][8 sub-blocks] f32
    const sh_bytes = 2 * sd_bytes; // sd then ss

    var b = ptx.Builder.init(alloc);
    defer b.deinit();

    const acc = try b.regs(.f32, nt * 4);
    const cfr = try b.regs(.b32, 4);
    const afr = try b.regs(.b32, 4);
    const bfr = try b.regs(.b32, 2);
    const wq = try b.regs(.b32, 4); // wa0, wa16, wb0, wb16

    const rd_w = try b.reg(.b64);
    const rd_x = try b.reg(.b64);
    const rd_y = try b.reg(.b64);
    const r_rows = try b.reg(.b32);
    const r_cols = try b.reg(.b32);
    const r_n = try b.reg(.b32);
    const f_scale = try b.reg(.f32);
    try b.linef("ld.param.u64 {s}, [p_w];", .{rd_w});
    try b.linef("ld.param.u64 {s}, [p_x];", .{rd_x});
    try b.linef("ld.param.u64 {s}, [p_y];", .{rd_y});
    try b.linef("ld.param.u32 {s}, [p_rows];", .{r_rows});
    try b.linef("ld.param.u32 {s}, [p_cols];", .{r_cols});
    try b.linef("ld.param.u32 {s}, [p_n];", .{r_n});
    try b.linef("ld.param.f32 {s}, [p_scale];", .{f_scale});
    try b.linef("cvta.to.global.u64 {s}, {s};", .{ rd_w, rd_w });
    try b.linef("cvta.to.global.u64 {s}, {s};", .{ rd_x, rd_x });
    try b.linef("cvta.to.global.u64 {s}, {s};", .{ rd_y, rd_y });

    const r_t = try b.reg(.b32);
    const r_lane = try b.reg(.b32);
    const r_warp = try b.reg(.b32);
    const r_gid = try b.reg(.b32);
    const r_t4 = try b.reg(.b32);
    const r_rowa = try b.reg(.b32);
    const r_rowb = try b.reg(.b32);
    const r_col0 = try b.reg(.b32);
    const r_nsb = try b.reg(.b32);
    const r_rb = try b.reg(.b32);
    const r_bpt = try b.reg(.b32);
    const r_smem = try b.reg(.b32);
    const tm = try b.regs(.b32, 6);
    const rdt = try b.regs(.b64, 4);

    try b.linef("mov.u32 {s}, smem;", .{r_smem});
    try b.linef("mov.u32 {s}, %tid.x;", .{r_t});
    try b.linef("and.b32 {s}, {s}, 31;", .{ r_lane, r_t });
    try b.linef("shr.u32 {s}, {s}, 5;", .{ r_warp, r_t });
    try b.linef("shr.u32 {s}, {s}, 2;", .{ r_gid, r_lane });
    try b.linef("and.b32 {s}, {s}, 3;", .{ r_t4, r_lane });
    try b.linef("mov.u32 {s}, %ctaid.y;", .{tm[0]});
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ tm[0], tm[0], 16 * warps });
    try b.linef("shl.b32 {s}, {s}, 4;", .{ tm[1], r_warp });
    try b.linef("add.u32 {s}, {s}, {s};", .{ tm[0], tm[0], tm[1] });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_rowa, tm[0], r_gid });
    try b.linef("add.u32 {s}, {s}, 8;", .{ r_rowb, r_rowa });
    try b.linef("mov.u32 {s}, %ctaid.x;", .{r_col0});
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_col0, r_col0, nt * 8 });
    try b.linef("shr.u32 {s}, {s}, 8;", .{ r_nsb, r_cols });
    try b.linef("mul.lo.u32 {s}, {s}, 144;", .{ r_rb, r_nsb });
    try b.linef("shr.u32 {s}, {s}, 5;", .{ r_bpt, r_cols });

    const rd_wa = try b.reg(.b64);
    const rd_wb = try b.reg(.b64);
    try b.linef("mul.wide.u32 {s}, {s}, {s};", .{ rd_wa, r_rowa, r_rb });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd_wa, rd_w, rd_wa });
    try b.linef("mul.wide.u32 {s}, {s}, {s};", .{ rd_wb, r_rowb, r_rb });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd_wb, rd_w, rd_wb });

    // qs region at n*bpt*4; s region a further n*cols on.
    const rd_qs = try b.reg(.b64);
    const rd_sm = try b.reg(.b64);
    try b.linef("mul.lo.u32 {s}, {s}, {s};", .{ tm[0], r_n, r_bpt });
    try b.linef("mul.wide.u32 {s}, {s}, 4;", .{ rd_qs, tm[0] });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd_qs, rd_x, rd_qs });
    try b.linef("mul.lo.u32 {s}, {s}, {s};", .{ tm[1], r_n, r_cols });
    try b.linef("mul.wide.u32 {s}, {s}, 1;", .{ rdt[0], tm[1] });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd_sm, rd_qs, rdt[0] });

    for (acc) |a| try b.linef("mov.f32 {s}, 0f00000000;", .{a});

    // ---- super-block loop -------------------------------------------------
    const r_sb = try b.reg(.b32);
    const pr = try b.regs(.pred, 4);
    const lp = try b.newLabel("sb");
    const lp_end = try b.newLabel("sbend");
    try b.linef("mov.u32 {s}, 0;", .{r_sb});
    try b.label(lp);
    try b.linef("setp.ge.u32 {s}, {s}, {s};", .{ pr[0], r_sb, r_nsb });
    try b.linef("@{s} bra {s};", .{ pr[0], lp_end });

    // Stage this super-block's activation d/Σq for all nt*8 columns x 8 sub-blocks.
    // bar.sync BEFORE the fill too: the previous iteration's readers must be done.
    const r_fi = try b.reg(.b32);
    const fdv = try b.regs(.f32, 2);
    const lf = try b.newLabel("fill");
    const lf_end = try b.newLabel("fillend");
    const lf_oob = try b.newLabel("filloob");
    try b.line("bar.sync 0;");
    try b.linef("mov.u32 {s}, {s};", .{ r_fi, r_t });
    try b.label(lf);
    try b.linef("setp.ge.u32 {s}, {s}, {d};", .{ pr[1], r_fi, nt * 64 });
    try b.linef("@{s} bra {s};", .{ pr[1], lf_end });
    try b.linef("shr.u32 {s}, {s}, 3;", .{ tm[0], r_fi }); // column within tile-set
    try b.linef("and.b32 {s}, {s}, 7;", .{ tm[1], r_fi }); // sub-block
    try b.linef("add.u32 {s}, {s}, {s};", .{ tm[2], r_col0, tm[0] });
    try b.linef("mov.f32 {s}, 0f00000000;", .{fdv[0]});
    try b.linef("mov.f32 {s}, 0f00000000;", .{fdv[1]});
    try b.linef("setp.ge.u32 {s}, {s}, {s};", .{ pr[2], tm[2], r_n });
    try b.linef("@{s} bra {s};", .{ pr[2], lf_oob });
    try b.linef("shl.b32 {s}, {s}, 3;", .{ tm[3], r_sb });
    try b.linef("add.u32 {s}, {s}, {s};", .{ tm[3], tm[3], tm[1] });
    try b.linef("mad.lo.u32 {s}, {s}, {s}, {s};", .{ tm[4], tm[2], r_bpt, tm[3] });
    try b.linef("mul.wide.u32 {s}, {s}, 4;", .{ rdt[1], tm[4] });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rdt[2], rd_x, rdt[1] });
    try b.linef("ld.global.f32 {s}, [{s}];", .{ fdv[0], rdt[2] });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rdt[3], rd_sm, rdt[1] });
    try b.linef("ld.global.f32 {s}, [{s}];", .{ fdv[1], rdt[3] });
    try b.label(lf_oob);
    try b.linef("shl.b32 {s}, {s}, 2;", .{ tm[5], r_fi });
    try b.linef("add.u32 {s}, {s}, {s};", .{ tm[5], tm[5], r_smem });
    try b.linef("st.shared.f32 [{s}], {s};", .{ tm[5], fdv[0] });
    try b.linef("st.shared.f32 [{s}+{d}], {s};", .{ tm[5], sd_bytes, fdv[1] });
    try b.linef("add.u32 {s}, {s}, {d};", .{ r_fi, r_fi, nthreads });
    try b.linef("bra {s};", .{lf});
    try b.label(lf_end);
    try b.line("bar.sync 0;");

    // Super-block headers for the warp's two mma rows.
    const ha = try b.regs(.b32, 4);
    const hb = try b.regs(.b32, 4);
    const rd_sba = try b.reg(.b64);
    const rd_sbb = try b.reg(.b64);
    try b.linef("mul.lo.u32 {s}, {s}, 144;", .{ tm[0], r_sb });
    try b.linef("cvt.u64.u32 {s}, {s};", .{ rdt[0], tm[0] });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd_sba, rd_wa, rdt[0] });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd_sbb, rd_wb, rdt[0] });
    try b.linef("ld.global.v4.u32 {{{s}, {s}, {s}, {s}}}, [{s}];", .{ ha[0], ha[1], ha[2], ha[3], rd_sba });
    try b.linef("ld.global.v4.u32 {{{s}, {s}, {s}, {s}}}, [{s}];", .{ hb[0], hb[1], hb[2], hb[3], rd_sbb });
    const fda = try b.reg(.f32);
    const fmia = try b.reg(.f32);
    const fdb = try b.reg(.f32);
    const fmib = try b.reg(.f32);
    const h16 = try b.regs(.b16, 4);
    try b.linef("mov.b32 {{{s}, {s}}}, {s};", .{ h16[0], h16[1], ha[0] });
    try b.linef("cvt.f32.f16 {s}, {s};", .{ fda, h16[0] });
    try b.linef("cvt.f32.f16 {s}, {s};", .{ fmia, h16[1] });
    try b.linef("mov.b32 {{{s}, {s}}}, {s};", .{ h16[2], h16[3], hb[0] });
    try b.linef("cvt.f32.f16 {s}, {s};", .{ fdb, h16[2] });
    try b.linef("cvt.f32.f16 {s}, {s};", .{ fmib, h16[3] });

    // Byte offset of this lane's weight words inside a 64-elem group.
    const r_qoff = try b.reg(.b32);
    try b.linef("shl.b32 {s}, {s}, 2;", .{ r_qoff, r_t4 });

    const sc = try b.reg(.b32);
    const mn = try b.reg(.b32);
    const sc2 = try b.reg(.b32);
    const mn2 = try b.reg(.b32);
    const ft = try b.regs(.f32, 8);
    // Float scratch for the per-mma fold. These must be .f32 registers: the
    // builder's .b32 class is for integer/bit values, and ptxas types operands.
    const fx = try b.regs(.f32, 2);
    const rd_b = try b.reg(.b64);
    const r_kbase = try b.reg(.b32);

    var is: usize = 0;
    while (is < 8) : (is += 1) {
        const grp = is / 2;
        const half = is % 2;
        try b.comment("sub-block {d} (group {d}, {s} nibble)", .{ is, grp, if (half == 0) "low" else "high" });
        if (half == 0) {
            // One pair of loads per row serves both halves of this 64-elem group.
            try b.linef("add.u32 {s}, {s}, {d};", .{ tm[0], r_qoff, 16 + grp * 32 });
            try b.linef("cvt.u64.u32 {s}, {s};", .{ rdt[0], tm[0] });
            try b.linef("add.s64 {s}, {s}, {s};", .{ rdt[1], rd_sba, rdt[0] });
            try b.linef("ld.global.u32 {s}, [{s}];", .{ wq[0], rdt[1] });
            try b.linef("ld.global.u32 {s}, [{s}+16];", .{ wq[1], rdt[1] });
            try b.linef("add.s64 {s}, {s}, {s};", .{ rdt[2], rd_sbb, rdt[0] });
            try b.linef("ld.global.u32 {s}, [{s}];", .{ wq[2], rdt[2] });
            try b.linef("ld.global.u32 {s}, [{s}+16];", .{ wq[3], rdt[2] });
        }
        // A fragment order is {row_a k, row_b k, row_a k+16, row_b k+16}.
        const src = [_][]const u8{ wq[0], wq[2], wq[1], wq[3] };
        for (afr, src) |dst, s| {
            if (half == 0) {
                try b.linef("and.b32 {s}, {s}, 0x0f0f0f0f;", .{ dst, s });
            } else {
                try b.linef("shr.u32 {s}, {s}, 4;", .{ dst, s });
                try b.linef("and.b32 {s}, {s}, 0x0f0f0f0f;", .{ dst, dst });
            }
        }
        try q4kScaleMin(&b, is, ha[1], ha[2], ha[3], sc, mn, tm[0]);
        try q4kScaleMin(&b, is, hb[1], hb[2], hb[3], sc2, mn2, tm[0]);
        // ft0 = d_a*sc_a, ft1 = dmin_a*m_a, ft2/ft3 the same for row_b.
        try b.linef("cvt.rn.f32.u32 {s}, {s};", .{ ft[0], sc });
        try b.linef("mul.f32 {s}, {s}, {s};", .{ ft[0], ft[0], fda });
        try b.linef("cvt.rn.f32.u32 {s}, {s};", .{ ft[1], mn });
        try b.linef("mul.f32 {s}, {s}, {s};", .{ ft[1], ft[1], fmia });
        try b.linef("cvt.rn.f32.u32 {s}, {s};", .{ ft[2], sc2 });
        try b.linef("mul.f32 {s}, {s}, {s};", .{ ft[2], ft[2], fdb });
        try b.linef("cvt.rn.f32.u32 {s}, {s};", .{ ft[3], mn2 });
        try b.linef("mul.f32 {s}, {s}, {s};", .{ ft[3], ft[3], fmib });
        // k offset of this sub-block within the row: sb*256 + is*32 + t4*4
        try b.linef("shl.b32 {s}, {s}, 8;", .{ r_kbase, r_sb });
        try b.linef("add.u32 {s}, {s}, {d};", .{ r_kbase, r_kbase, is * 32 });
        try b.linef("add.u32 {s}, {s}, {s};", .{ r_kbase, r_kbase, r_qoff });

        var j: usize = 0;
        while (j < nt) : (j += 1) {
            const lb_oob = try b.newLabel("bz");
            const lb_st = try b.newLabel("bs");
            // B fragment: this lane supplies column (col0 + j*8 + gid).
            try b.linef("add.u32 {s}, {s}, {s};", .{ tm[1], r_col0, r_gid });
            try b.linef("add.u32 {s}, {s}, {d};", .{ tm[1], tm[1], j * 8 });
            try b.linef("mov.u32 {s}, 0;", .{bfr[0]});
            try b.linef("mov.u32 {s}, 0;", .{bfr[1]});
            try b.linef("setp.ge.u32 {s}, {s}, {s};", .{ pr[3], tm[1], r_n });
            try b.linef("@{s} bra {s};", .{ pr[3], lb_oob });
            try b.linef("mad.lo.u32 {s}, {s}, {s}, {s};", .{ tm[2], tm[1], r_cols, r_kbase });
            try b.linef("cvt.u64.u32 {s}, {s};", .{ rdt[0], tm[2] });
            try b.linef("add.s64 {s}, {s}, {s};", .{ rd_b, rd_qs, rdt[0] });
            try b.linef("ld.global.u32 {s}, [{s}];", .{ bfr[0], rd_b });
            try b.linef("ld.global.u32 {s}, [{s}+16];", .{ bfr[1], rd_b });
            try b.label(lb_oob);
            for (cfr) |c| try b.linef("mov.u32 {s}, 0;", .{c});
            try b.linef("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{{s},{s},{s},{s}}}, {{{s},{s},{s},{s}}}, {{{s},{s}}}, {{{s},{s},{s},{s}}};", .{
                cfr[0], cfr[1], cfr[2], cfr[3],
                afr[0], afr[1], afr[2], afr[3],
                bfr[0], bfr[1], cfr[0], cfr[1],
                cfr[2], cfr[3],
            });
            _ = lb_st;
            // Activation d/Σq for this lane's two C columns, from shared.
            // shared index = (j*8 + t4*2 + {0,1})*8 + is
            try b.linef("shl.b32 {s}, {s}, 1;", .{ tm[3], r_t4 });
            try b.linef("add.u32 {s}, {s}, {d};", .{ tm[3], tm[3], j * 8 });
            try b.linef("shl.b32 {s}, {s}, 3;", .{ tm[3], tm[3] });
            try b.linef("add.u32 {s}, {s}, {d};", .{ tm[3], tm[3], is });
            try b.linef("shl.b32 {s}, {s}, 2;", .{ tm[3], tm[3] });
            try b.linef("add.u32 {s}, {s}, {s};", .{ tm[3], tm[3], r_smem });
            try b.linef("ld.shared.f32 {s}, [{s}];", .{ ft[4], tm[3] }); // da0
            try b.linef("ld.shared.f32 {s}, [{s}+{d}];", .{ ft[5], tm[3], sd_bytes }); // sa0
            try b.linef("ld.shared.f32 {s}, [{s}+32];", .{ ft[6], tm[3] }); // da1
            try b.linef("ld.shared.f32 {s}, [{s}+{d}];", .{ ft[7], tm[3], sd_bytes + 32 }); // sa1
            // acc += d*sc*da*c  -  dmin*m*da*Σq
            const pairs = [_][3]usize{ .{ 0, 4, 5 }, .{ 1, 6, 7 }, .{ 2, 4, 5 }, .{ 3, 6, 7 } };
            for (pairs, 0..) |pp, ci| {
                const vscale = if (ci < 2) ft[0] else ft[2];
                const mscale = if (ci < 2) ft[1] else ft[3];
                const da = ft[pp[1]];
                const sa = ft[pp[2]];
                const a = acc[j * 4 + ci];
                try b.linef("cvt.rn.f32.s32 {s}, {s};", .{ fx[0], cfr[ci] });
                try b.linef("mul.f32 {s}, {s}, {s};", .{ fx[1], vscale, da });
                try b.linef("fma.rn.f32 {s}, {s}, {s}, {s};", .{ a, fx[1], fx[0], a });
                try b.linef("mul.f32 {s}, {s}, {s};", .{ fx[1], mscale, da });
                try b.linef("mul.f32 {s}, {s}, {s};", .{ fx[1], fx[1], sa });
                try b.linef("sub.f32 {s}, {s}, {s};", .{ a, a, fx[1] });
                _ = pp[0];
            }
        }
    }

    try b.linef("add.u32 {s}, {s}, 1;", .{ r_sb, r_sb });
    try b.linef("bra {s};", .{lp});
    try b.label(lp_end);

    // ---- epilogue: y[col*rows + row] --------------------------------------
    var j2: usize = 0;
    while (j2 < nt) : (j2 += 1) {
        const l_skip0 = try b.newLabel("st0");
        const l_skip1 = try b.newLabel("st1");
        try b.linef("shl.b32 {s}, {s}, 1;", .{ tm[0], r_t4 });
        try b.linef("add.u32 {s}, {s}, {s};", .{ tm[0], tm[0], r_col0 });
        try b.linef("add.u32 {s}, {s}, {d};", .{ tm[0], tm[0], j2 * 8 });
        // column c
        try b.linef("setp.ge.u32 {s}, {s}, {s};", .{ pr[0], tm[0], r_n });
        try b.linef("@{s} bra {s};", .{ pr[0], l_skip0 });
        try b.linef("mad.lo.u32 {s}, {s}, {s}, {s};", .{ tm[1], tm[0], r_rows, r_rowa });
        try b.linef("mul.wide.u32 {s}, {s}, 4;", .{ rdt[0], tm[1] });
        try b.linef("add.s64 {s}, {s}, {s};", .{ rdt[0], rd_y, rdt[0] });
        try b.linef("mul.f32 {s}, {s}, {s};", .{ ft[0], acc[j2 * 4 + 0], f_scale });
        try b.linef("st.global.f32 [{s}], {s};", .{ rdt[0], ft[0] });
        try b.linef("mad.lo.u32 {s}, {s}, {s}, {s};", .{ tm[1], tm[0], r_rows, r_rowb });
        try b.linef("mul.wide.u32 {s}, {s}, 4;", .{ rdt[1], tm[1] });
        try b.linef("add.s64 {s}, {s}, {s};", .{ rdt[1], rd_y, rdt[1] });
        try b.linef("mul.f32 {s}, {s}, {s};", .{ ft[1], acc[j2 * 4 + 2], f_scale });
        try b.linef("st.global.f32 [{s}], {s};", .{ rdt[1], ft[1] });
        try b.label(l_skip0);
        // column c+1
        try b.linef("add.u32 {s}, {s}, 1;", .{ tm[2], tm[0] });
        try b.linef("setp.ge.u32 {s}, {s}, {s};", .{ pr[1], tm[2], r_n });
        try b.linef("@{s} bra {s};", .{ pr[1], l_skip1 });
        try b.linef("mad.lo.u32 {s}, {s}, {s}, {s};", .{ tm[1], tm[2], r_rows, r_rowa });
        try b.linef("mul.wide.u32 {s}, {s}, 4;", .{ rdt[0], tm[1] });
        try b.linef("add.s64 {s}, {s}, {s};", .{ rdt[0], rd_y, rdt[0] });
        try b.linef("mul.f32 {s}, {s}, {s};", .{ ft[0], acc[j2 * 4 + 1], f_scale });
        try b.linef("st.global.f32 [{s}], {s};", .{ rdt[0], ft[0] });
        try b.linef("mad.lo.u32 {s}, {s}, {s}, {s};", .{ tm[1], tm[2], r_rows, r_rowb });
        try b.linef("mul.wide.u32 {s}, {s}, 4;", .{ rdt[1], tm[1] });
        try b.linef("add.s64 {s}, {s}, {s};", .{ rdt[1], rd_y, rdt[1] });
        try b.linef("mul.f32 {s}, {s}, {s};", .{ ft[1], acc[j2 * 4 + 3], f_scale });
        try b.linef("st.global.f32 [{s}], {s};", .{ rdt[1], ft[1] });
        try b.label(l_skip1);
    }

    const shared_decl = try alloc.print(".shared .align 16 .b8 smem[{d}];", .{sh_bytes});
    defer alloc.free(shared_decl);
    return b.build(
        "mmq_q4_k",
        mmq_params,
        shared_decl,
    );
}

/// q4_k MMQ on the igemm-pipe tiling, the v1 `buildMmqQ4K` above is correct but
/// loses to cuBLASLt at prefill batch sizes because its warp owns only 16 rows,
/// so every A+B fragment-load pair feeds exactly ONE mma. This version uses the
/// proven 128x128 / 2x2-warp / MT=4 / NT=8 shape from `buildIgemmPipe`: 32 mmas
/// per 24 fragment loads, with the weight tile decoded ONCE into shared memory
/// and reused by all four warps.
///
/// The pipe already issues one `mma.m16n8k32` per 32-k substep, which is exactly
/// a q4_k sub-block, so the per-sub-block scale fold drops straight in after
/// each substep. The mma writes a scratch s32 quad (C operand held at zero) and
/// the result is folded into f32 accumulators:
///     acc += (d*sc)*da*c - (dmin*m)*da*sum(qa)
/// Both scale pairs are staged into shared alongside the tiles, so the fold costs
/// 48 shared f32 loads per 32 mmas instead of 4 per mma.
///
/// Differences from `buildIgemmPipe`, and why:
///   - A staging decodes q4_k nibbles instead of `cp.async`-copying raw s8. One
///     thread per row: 32 qs bytes in, 64 int8 out, plus the row's two sub-block
///     scale pairs. cp.async can't be used for A because the bytes are
///     transformed on the way in.
///   - Single-buffered. Not for want of trying: see the stage-A note below.
///   - No ldmatrix (plain `ld.shared.u32` fragment loads, the pipe's
///     `use_ldmatrix=false` path). Bank conflicts are handled by padding the shared
///     row strides instead, see ASTRIDE/BSTRIDE.
///
/// It measures 369 ms/step on a 3090 against krea2's block linears, ~24% of the card's
/// 284 TOPS int8 peak, where cuBLASLt reaches ~72%. Nsight puts it at 1.93 active warps
/// per scheduler of a possible 12 and 4.13 cycles between issues: latency bound with
/// nothing to hide latency behind, and an L1TEX scoreboard stall worth ~1.5x if it were
/// eliminated entirely. The mmas alone floor it at 88 ms, the fold's 24 f32 ops per mma
/// at ~150.
///
/// Read this before optimizing it. Seven things that look like the problem and are NOT,
/// each measured on the real DiT (`cuda-dit-test <ckpt> 64 libs`):
///   - ALU. Deleting half the per-accumulator fold buys 4%.
///   - Spill. `kstep` 128 compiles with zero spill and runs 24% SLOWER.
///   - Occupancy. Forcing it is 10x WORSE, see `ctas_per_sm`. The 128 f32 accumulators
///     are the only registers big enough to give back and they live in the innermost
///     loop, and unlike `igemm_pipe_fused` this kernel cannot chain the mma's own s32 C
///     operand across k, because the q4_k scale changes every 32 elements.
///   - Staging latency. cp.async double buffering is 10% slower, see stage A.
///   - The s32->f32 `cvt`. The magic-number bitcast is slower too, see the fold.
///   - DRAM bandwidth. It is at 6%.
///   - L1/TEX op count. `ldmatrix`, the obvious answer to L1/TEX at 62.5%, is 50% SLOWER.
/// Only one axis has ever worked: shared-memory bank conflicts on the fragment loads
/// (the packed-A tile and the padded row strides, together 434 -> 369).
///
/// Requires cols % 256 == 0, rows % 128 == 0, and `n` padded to a multiple of 128
/// with the padding zero-filled (see `opMatmulQuantMmq`). Entry `mmq_pipe_q4_k`.
///
/// `kq` also builds the q5_k form, entry `mmq_pipe_q5_k`. q5_k IS q4_k plus a
/// 32-byte plane holding every element's 5th bit, with the same header, the same
/// 12-byte packed scales and the same `get_scale_min_k4` decode, so it is this
/// kernel with three changes: 176-byte blocks, qs at +48 instead of +16, and the
/// staged A row carrying `qh` beside the nibbles (see the stage-A note). Values
/// become 0..31, still s8.
pub const KQuant = enum {
    q4_k,
    q5_k,
    iq4_xs,

    /// Bytes per 256-element super-block, and where its quants start.
    fn blockBytes(kq: KQuant) usize {
        return switch (kq) {
            .q4_k => 144, // d,dmin,scales[12] | qs[128]
            .q5_k => 176, // d,dmin,scales[12] | qh[32] | qs[128]
            .iq4_xs => 136, // d,scales_h,scales_l[4] | qs[128]
        };
    }
    fn qsOffset(kq: KQuant) usize {
        return switch (kq) {
            .q4_k => 16,
            .q5_k => 48,
            .iq4_xs => 8,
        };
    }
    /// Whether the format carries a per-sub-block MIN alongside the scale, i.e.
    /// whether the fold needs its `-(dmin*m)*da*sum(qa)` half at all.
    fn hasMin(kq: KQuant) bool {
        return kq != .iq4_xs;
    }
    pub fn entry(kq: KQuant) [:0]const u8 {
        return switch (kq) {
            .q4_k => "mmq_pipe_q4_k",
            .q5_k => "mmq_pipe_q5_k",
            .iq4_xs => "mmq_pipe_iq4_xs",
        };
    }
};

/// `kvalues_iq4nl`, the 16-entry signed codebook iq4_xs nibbles index, as the four
/// words a `prmt` pair reads. Same table as `elt.gemv_iq4_nl_ptx` loads into shared.
const iq4nl_words = [4]u32{ 0xBFAD9881, 0xF6EADDCF, 0x26190D01, 0x71594535 };

pub fn buildMmqPipeQ4K(alloc: std.mem.Allocator, kq: KQuant, tile_j: usize, bm: usize) ![:0]u8 {
    std.debug.assert(tile_j >= 16 and tile_j <= 128 and tile_j % 16 == 0);
    std.debug.assert(bm == 64 or bm == 128);
    const five = kq == .q5_k;
    const iq4 = kq == .iq4_xs;
    // Both non-q4_k formats stage PLAIN s8 rather than raw nibbles: q5_k because a
    // 5-bit value has no word carrying both substeps, iq4_xs because its nibble is
    // an index into a codebook, not the value. Either way the fragment loads and
    // the inner loop are then identical to q8_0's, and the format only shows up in
    // stage A. `unpacked` is that shared property.
    const unpacked = five or iq4;
    const has_min = kq.hasMin();
    const BLK = kq.blockBytes();
    const QS_OFF = kq.qsOffset();
    const QH_OFF = 16; // q5_k only, immediately after the header
    // Opt-in for the rank-1 min-term fold, which is FEWER instructions and MEASURED
    // SLOWER. See the fold site. Kept switchable because "this kernel does not want
    // less arithmetic" is the sort of thing that gets re-litigated.
    const fold_min_rank1 = envSet("TP_MMQ_FOLD_RANK1");
    // 4 warps, 2 row-blocks x 2 col-blocks over a 128-row tile: each warp owns
    // 64 rows (MT=4) and tile_j/2 cols (NT = 6 or 8). The 96-wide token tile
    // carries 96 accumulators per thread (down from 128 on the 128 tile) and
    // avoids padding 167 upstream tokens to 256 (192 instead).
    const MW = 2;
    const NW = 2;
    const BM = bm;
    const BN = tile_j;
    // q4_k stages two 64-element groups per slab (128 k), amortizing the global
    // load latency and halving the barriers; q5_k's qh plane and iq4_xs's nibble
    // mapping still assume one group (64 k). TP_MMQ_K64 forces the old slab for
    // an interleaved A/B from one binary.
    const kstep: usize = if (iq4 or envSet("TP_MMQ_K64")) 64 else 128;
    const KS = kstep / 32; // 32-k substeps == q4_k sub-blocks per slab
    const MT = BM / (MW * 16);
    const NT = BN / (NW * 8);
    const ROWW = MT * 16; // rows per warp
    const COLW = NT * 8; // cols per warp
    const NTHREADS = MW * NW * 32;
    // A is staged as the RAW q4_k nibbles, two k per byte, and unpacked into the mma
    // fragments at load time. `kstep` is 64 = one q4_k 32-byte group, whose low nibbles
    // are sub-block 2*grp (substep 0) and high nibbles 2*grp+1 (substep 1), so both
    // substeps read the SAME 32 bytes and the tile is half the size.
    const APACK = kstep / 2; // staged nibble bytes per A row
    // q5_k stages the slab's 32 `qh` bytes after the nibbles, pre-shifted so the
    // two bits this slab needs sit at positions 0 and 1 of each byte. `kstep` 64
    // makes a slab exactly one 32-byte nibble group, which is what lets the whole
    // plane be one shift: substep `ks` wants bit `ks`.
    const AROW: usize = if (unpacked) APACK * 2 else APACK; // staged bytes per A row
    const GPS = 256 / kstep; // slabs per superblock (256 elements)
    const LG_GPS = std.math.log2_int(usize, GPS);
    // Shared rows are padded 16 bytes so the fragment loads are conflict-free, and this
    // is the single biggest thing in the kernel. The eight lanes of a `gid` group read
    // eight different rows at one column, so the bank each hits is
    // (row_stride_in_words * gid) mod 32: a power-of-two stride collapses them onto a
    // few banks (A 2-way, B 4-way), where 12 and 20 words spread the eight over distinct
    // multiples of 4 with the four `tf` lanes filling in between.
    //
    // 16 bytes rather than 4 keeps every row aligned for the `v4` staging stores. It
    // spends shared memory, which this kernel has spare (its 255 registers cap
    // occupancy), where the XOR-swizzle alternative would spend registers, which it
    // has none of.
    //
    // q4_k lands on 48 bytes (12 words) and q5_k on 80 (20), and 20 is the stride
    // stage B already uses: 20*gid mod 32 over gid 0..7 is 0,20,8,28,16,4,24,12,
    // eight distinct banks.
    const ASTRIDE = AROW + 16;
    const BSTRIDE = kstep + 16;
    const ATILE = BM * ASTRIDE;
    const BTILE = BN * BSTRIDE;
    // 0 = let ptxas choose, and that is the right answer. The profile says latency
    // bound at 1.93 warps per scheduler (see the header), so "raise occupancy" is the
    // obvious read, and `.minnctapersm` does force it: 3 blocks/SM at 168 registers
    // measures 4057 ms and 4 at 128 measures 6649, against 382. The only registers big
    // enough to give back are the 128 f32 accumulators, which every mma in the innermost
    // loop touches, so capping spills them per mma. Even `.minnctapersm 2`, which
    // changes no register count, measures 417. Knob kept for A/B only.
    const ctas_per_sm: usize = envInt("TP_MMQ_CTAS") orelse 0;
    // Opt-in, because it is MEASURED 50% SLOWER (558 vs 371 ms) even though it
    // produces bit-identical fragments. `ldmatrix.x4` replaces four `ld.shared.u32`
    // with one warp-cooperative load and looks like the obvious win when L1/TEX is the
    // busiest unit in the profile, but it moves the SAME 512 bytes per warp, so there
    // is no bandwidth to win, and it costs a `.sync` per use, an address `add` per
    // load, and 168 bytes of spill against 16. `igemm_pipe_fused` pairs ldmatrix with
    // an XOR swizzle; this kernel gets its conflict-freedom from padded row strides
    // instead, and the two do not appear to compose.
    const use_ldmatrix = envSet("TP_MMQ_LDMATRIX") and !unpacked; // only the packed A row
    const ASC = BM * KS * 2 * 4; // (d*sc, dmin*m) f32 pair per row per substep
    const BSC = BN * KS * 2 * 4; // (da, sum qa) f32 pair per col per substep
    const B_OFF = ATILE;
    const ASC_OFF = ATILE + BTILE;
    const BSC_OFF = ASC_OFF + ASC;
    const SH = BSC_OFF + BSC;

    var b = ptx.Builder.init(alloc);
    defer b.deinit();
    var tuning_buf: [64]u8 = undefined;
    if (ctas_per_sm != 0)
        b.tuning = std.mem.print(&tuning_buf, ".maxntid {d}, 1, 1\n.minnctapersm {d}", .{ NTHREADS, ctas_per_sm }) catch unreachable;

    const acc = try b.regs(.f32, MT * NT * 4);
    const af = try b.regs(.b32, MT * 4);
    const bf = try b.regs(.b32, NT * 2);
    const ct = try b.regs(.b32, 4); // mma destination (C operand is the zero quad)
    const zq = try b.regs(.b32, 4); // permanently zero (mma's C operand)
    const rsc = try b.regs(.f32, MT * 4); // per-mi: (dsc,dm) for rows gid and gid+8
    const csc = try b.regs(.f32, 4); // per-nj: (da,sa) for cols tf*2 and tf*2+1
    const r_lut = if (iq4) try b.regs(.b32, 4) else &[_][]const u8{}; // kvalues_iq4nl

    const rd_w = try b.reg(.b64);
    const rd_x = try b.reg(.b64);
    const rd_y = try b.reg(.b64);
    const r_rows = try b.reg(.b32);
    const r_cols = try b.reg(.b32);
    const r_n = try b.reg(.b32);
    const r_splits = try b.reg(.b32);
    const f_scale = try b.reg(.f32);
    try b.linef("ld.param.u64 {s}, [p_w];", .{rd_w});
    try b.linef("ld.param.u64 {s}, [p_x];", .{rd_x});
    try b.linef("ld.param.u64 {s}, [p_y];", .{rd_y});
    try b.linef("ld.param.u32 {s}, [p_rows];", .{r_rows});
    try b.linef("ld.param.u32 {s}, [p_cols];", .{r_cols});
    try b.linef("ld.param.u32 {s}, [p_n];", .{r_n});
    try b.linef("ld.param.u32 {s}, [p_splits];", .{r_splits});
    try b.linef("ld.param.f32 {s}, [p_scale];", .{f_scale});
    const nz = try wnoise.Scratch.init(&b, "p_nsig", "p_nseq");
    try b.linef("cvta.to.global.u64 {s}, {s};", .{ rd_w, rd_w });
    try b.linef("cvta.to.global.u64 {s}, {s};", .{ rd_x, rd_x });
    try b.linef("cvta.to.global.u64 {s}, {s};", .{ rd_y, rd_y });

    const r_t = try b.reg(.b32);
    const r_lane = try b.reg(.b32);
    const r_warp = try b.reg(.b32);
    const r_wm = try b.reg(.b32);
    const r_wn = try b.reg(.b32);
    const r_gid = try b.reg(.b32);
    const r_tf = try b.reg(.b32);
    const r_row0 = try b.reg(.b32);
    const r_col0 = try b.reg(.b32);
    const r_smem = try b.reg(.b32);
    const r_nsb = try b.reg(.b32);
    const r_rb = try b.reg(.b32);
    const r_bpt = try b.reg(.b32);
    const r_split = try b.reg(.b32);
    const r_end = try b.reg(.b32);
    const tm = try b.regs(.b32, 8);
    const rdt = try b.regs(.b64, 4);

    try b.linef("mov.u32 {s}, smem;", .{r_smem});
    try b.linef("mov.u32 {s}, %tid.x;", .{r_t});
    try b.linef("mov.u32 {s}, %ctaid.z;", .{r_split});
    try b.linef("and.b32 {s}, {s}, 31;", .{ r_lane, r_t });
    try b.linef("shr.u32 {s}, {s}, 5;", .{ r_warp, r_t });
    try b.linef("and.b32 {s}, {s}, {d};", .{ r_wm, r_warp, MW - 1 });
    try b.linef("shr.u32 {s}, {s}, {d};", .{ r_wn, r_warp, std.math.log2_int(usize, MW) });
    try b.linef("shr.u32 {s}, {s}, 2;", .{ r_gid, r_lane });
    try b.linef("and.b32 {s}, {s}, 3;", .{ r_tf, r_lane });
    try b.linef("mov.u32 {s}, %ctaid.y;", .{r_row0});
    try b.linef("shl.b32 {s}, {s}, {d};", .{ r_row0, r_row0, std.math.log2_int(usize, BM) });
    try b.linef("mov.u32 {s}, %ctaid.x;", .{r_col0});
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_col0, r_col0, BN });
    try b.linef("shr.u32 {s}, {s}, 8;", .{ r_nsb, r_cols });
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_rb, r_nsb, BLK });
    try b.linef("shr.u32 {s}, {s}, 5;", .{ r_bpt, r_cols });

    // Activation regions: qs at n*bpt*4, sums a further n*cols on.
    const rd_qs = try b.reg(.b64);
    const rd_sm = try b.reg(.b64);
    try b.linef("mul.lo.u32 {s}, {s}, {s};", .{ tm[0], r_n, r_bpt });
    try b.linef("mul.wide.u32 {s}, {s}, 4;", .{ rd_qs, tm[0] });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd_qs, rd_x, rd_qs });
    try b.linef("mul.lo.u32 {s}, {s}, {s};", .{ tm[1], r_n, r_cols });
    try b.linef("mul.wide.u32 {s}, {s}, 1;", .{ rdt[0], tm[1] });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd_sm, rd_qs, rdt[0] });

    // Split-K: each z-slice writes to its own [n][rows] plane.
    try b.linef("mul.lo.u32 {s}, {s}, {s};", .{ tm[0], r_split, r_n });
    try b.linef("mul.wide.u32 {s}, {s}, {s};", .{ rdt[0], tm[0], r_rows });
    try b.linef("shl.b64 {s}, {s}, 2;", .{ rdt[0], rdt[0] });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd_y, rd_y, rdt[0] });

    // Staging identities: thread t < BM stages A row t; thread t < BN stages
    // B column t. With BM=128 and BN=96/128, all threads stage A, and the first
    // BN stage B (32 idle on the 96 tile).
    const rd_wrow = try b.reg(.b64); // W + (row0+tid)*row_bytes
    const rd_bcol = try b.reg(.b64); // qs + (col0+tid)*cols
    const r_gcol = try b.reg(.b32); // col0 + tid (for the activation scale gather)
    try b.linef("add.u32 {s}, {s}, {s};", .{ tm[0], r_row0, r_t });
    try b.linef("mul.wide.u32 {s}, {s}, {s};", .{ rd_wrow, tm[0], r_rb });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd_wrow, rd_w, rd_wrow });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_gcol, r_col0, r_t });
    try b.linef("mul.wide.u32 {s}, {s}, {s};", .{ rd_bcol, r_gcol, r_cols });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd_bcol, rd_qs, rd_bcol });

    // Shared destinations for this thread's staged row/column.
    const r_adst = try b.reg(.b32);
    const r_bdst = try b.reg(.b32);
    const r_ascd = try b.reg(.b32);
    const r_bscd = try b.reg(.b32);
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_adst, r_t, ASTRIDE });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_adst, r_adst, r_smem });
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_bdst, r_t, BSTRIDE });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_bdst, r_bdst, r_smem });
    try b.linef("add.u32 {s}, {s}, {d};", .{ r_bdst, r_bdst, B_OFF });
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_ascd, r_t, KS * 8 });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_ascd, r_ascd, r_smem });
    try b.linef("add.u32 {s}, {s}, {d};", .{ r_ascd, r_ascd, ASC_OFF });
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_bscd, r_t, KS * 8 });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_bscd, r_bscd, r_smem });
    try b.linef("add.u32 {s}, {s}, {d};", .{ r_bscd, r_bscd, BSC_OFF });

    // Fragment-load bases. Two conventions: the scalar one indexes each lane's own
    // 4 bytes; the `ldmatrix` one has each lane supply the 16 B-aligned start of one
    // ROW of one 8x8 b16 tile (matrix = lane>>3, row = lane&7), which is why the two
    // address computations look nothing alike. Mapping per `buildIgemmPipe`.
    const r_asl = try b.reg(.b32);
    const r_bsl = try b.reg(.b32);
    const r_lda = if (use_ldmatrix) try b.reg(.b32) else ""; // ldmatrix address temp
    if (use_ldmatrix) {
        const r_l8 = try b.reg(.b32);
        const r_mtx = try b.reg(.b32);
        try b.linef("and.b32 {s}, {s}, 7;", .{ r_l8, r_lane });
        try b.linef("shr.u32 {s}, {s}, 3;", .{ r_mtx, r_lane });
        // A: row_within = (lane&7) + (matrix&1)*8, col_byte = (matrix&2)*8 -> 0 or 16,
        // which lands exactly on the two halves of the 32-byte packed row.
        try b.linef("and.b32 {s}, {s}, 1;", .{ r_asl, r_mtx });
        try b.linef("shl.b32 {s}, {s}, 3;", .{ r_asl, r_asl });
        try b.linef("add.u32 {s}, {s}, {s};", .{ r_asl, r_asl, r_l8 });
        try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ tm[0], r_wm, ROWW });
        try b.linef("add.u32 {s}, {s}, {s};", .{ r_asl, r_asl, tm[0] });
        try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_asl, r_asl, ASTRIDE });
        try b.linef("and.b32 {s}, {s}, 2;", .{ tm[1], r_mtx });
        try b.linef("shl.b32 {s}, {s}, 3;", .{ tm[1], tm[1] });
        try b.linef("add.u32 {s}, {s}, {s};", .{ r_asl, r_asl, tm[1] });
        try b.linef("add.u32 {s}, {s}, {s};", .{ r_asl, r_asl, r_smem });
        // B: row = lane&7, col_byte = (lane&8)<<1.
        try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ tm[0], r_wn, COLW });
        try b.linef("add.u32 {s}, {s}, {s};", .{ tm[0], tm[0], r_l8 });
        try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_bsl, tm[0], BSTRIDE });
        try b.linef("and.b32 {s}, {s}, 8;", .{ tm[1], r_lane });
        try b.linef("shl.b32 {s}, {s}, 1;", .{ tm[1], tm[1] });
        try b.linef("add.u32 {s}, {s}, {s};", .{ r_bsl, r_bsl, tm[1] });
        try b.linef("add.u32 {s}, {s}, {s};", .{ r_bsl, r_bsl, r_smem });
        try b.linef("add.u32 {s}, {s}, {d};", .{ r_bsl, r_bsl, B_OFF });
    } else {
        try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ tm[0], r_wm, ROWW });
        try b.linef("add.u32 {s}, {s}, {s};", .{ tm[0], tm[0], r_gid });
        try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_asl, tm[0], ASTRIDE });
        try b.linef("shl.b32 {s}, {s}, 2;", .{ tm[1], r_tf });
        try b.linef("add.u32 {s}, {s}, {s};", .{ r_asl, r_asl, tm[1] });
        try b.linef("add.u32 {s}, {s}, {s};", .{ r_asl, r_asl, r_smem });
        try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ tm[0], r_wn, COLW });
        try b.linef("add.u32 {s}, {s}, {s};", .{ tm[0], tm[0], r_gid });
        try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_bsl, tm[0], BSTRIDE });
        try b.linef("add.u32 {s}, {s}, {s};", .{ r_bsl, r_bsl, tm[1] });
        try b.linef("add.u32 {s}, {s}, {s};", .{ r_bsl, r_bsl, r_smem });
        try b.linef("add.u32 {s}, {s}, {d};", .{ r_bsl, r_bsl, B_OFF });
    }

    // Scale-read bases: row (wm*ROWW + mi*16 + gid) and col (wn*COLW + nj*8 + tf*2).
    const r_ascr = try b.reg(.b32);
    const r_bscr = try b.reg(.b32);
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ tm[0], r_wm, ROWW });
    try b.linef("add.u32 {s}, {s}, {s};", .{ tm[0], tm[0], r_gid });
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_ascr, tm[0], KS * 8 });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_ascr, r_ascr, r_smem });
    try b.linef("add.u32 {s}, {s}, {d};", .{ r_ascr, r_ascr, ASC_OFF });
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ tm[0], r_wn, COLW });
    try b.linef("shl.b32 {s}, {s}, 1;", .{ tm[1], r_tf });
    try b.linef("add.u32 {s}, {s}, {s};", .{ tm[0], tm[0], tm[1] });
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_bscr, tm[0], KS * 8 });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_bscr, r_bscr, r_smem });
    try b.linef("add.u32 {s}, {s}, {d};", .{ r_bscr, r_bscr, BSC_OFF });

    if (iq4) for (r_lut, iq4nl_words) |r, w| try b.linef("mov.u32 {s}, 0x{X:0>8};", .{ r, w });
    for (acc) |r| try b.linef("mov.f32 {s}, 0f00000000;", .{r});
    for (zq) |r| try b.linef("mov.u32 {s}, 0;", .{r});

    // ---- slab loop --------------------------------------------------------
    const r_i = try b.reg(.b32);
    const r_nslab = try b.reg(.b32);
    const pr = try b.regs(.pred, 4);
    const lp = try b.newLabel("slab");
    const hi_lbl = try b.newLabel("schi");
    const sd_lbl = try b.newLabel("scdone");
    const l_skip_a = try b.newLabel("skipa");
    const l_skip_b = try b.newLabel("skipb");
    try b.linef("shr.u32 {s}, {s}, {d};", .{ r_nslab, r_cols, std.math.log2_int(usize, kstep) });
    // Split-K slab range [split*nslab/splits, (split+1)*nslab/splits).
    try b.linef("mul.lo.u32 {s}, {s}, {s};", .{ tm[0], r_split, r_nslab });
    try b.linef("div.u32 {s}, {s}, {s};", .{ r_i, tm[0], r_splits });
    try b.linef("add.u32 {s}, {s}, 1;", .{ tm[1], r_split });
    try b.linef("mul.lo.u32 {s}, {s}, {s};", .{ tm[1], tm[1], r_nslab });
    try b.linef("div.u32 {s}, {s}, {s};", .{ r_end, tm[1], r_splits });
    try b.label(lp);
    try b.linef("setp.ge.u32 {s}, {s}, {d};", .{ pr[3], r_t, BM });
    try b.linef("@{s} bra {s};", .{ pr[3], l_skip_a });

    // -- stage A: copy this thread's row of PACKED q4_k nibbles into shared --
    //
    // Deliberately no decode here. Unpacking on the way in cost a second 32-byte
    // shared tile, eight `and`/`shr` pairs and eight staging registers per thread,
    // to save one mask per fragment word later.
    //
    // And deliberately NOT `cp.async`. Staging the raw bytes makes both tiles plain
    // global->shared copies, so the whole double-buffered `cp.async` pipeline that
    // `igemm_pipe_fused` uses does drop in here, and it is correct, but it
    // MEASURED 10% SLOWER (407 vs 369 ms). The reason is that at 2 blocks/SM the two
    // blocks already interleave: one stages while the other runs its mmas, so there was
    // little exposed latency left for an explicit pipeline to hide, and it costs a
    // second set of tiles, an extra loop pass and per-slab buffer arithmetic.
    const hh = try b.regs(.b32, 4);
    const qw = try b.regs(.b32, APACK / 4);
    // q5_k's fifth-bit plane, staged beside the nibbles. Its own array for the
    // reason `bstg` has one: sharing `qw` is how a load count outgrows its
    // declaration unnoticed.
    const qhw = if (unpacked) try b.regs(.b32, 8) else &[_][]const u8{};
    const qout = if (five and kstep == 128) try b.regs(.b32, 8) else &[_][]const u8{};
    const r_qhsh = if (five) try b.reg(.b32) else "";
    const r_ust = if (unpacked) try b.reg(.b32) else "";
    const r_ust2 = if (unpacked) try b.reg(.b32) else "";
    const r_ust3 = if (iq4) try b.reg(.b32) else "";
    // Stage B's activation staging, below: `kstep` int8 per thread, all held at once
    // so the loads issue before the first store. Interleaving load/store/load/store
    // makes the second pair wait on the first pair's registers, serializing two
    // ~500-cycle global latencies that should overlap; measured +7% on the whole
    // kernel. Its own array rather than a wider `qw`: these are virtual registers,
    // ptxas allocates them off the live ranges, and sharing one array is what let the
    // load count outgrow the declaration unnoticed.
    const bstg = try b.regs(.b32, kstep / 4);
    try b.linef("shr.u32 {s}, {s}, {d};", .{ tm[0], r_i, LG_GPS }); // sb = i/GPS
    try b.linef("and.b32 {s}, {s}, {d};", .{ tm[1], r_i, GPS - 1 }); // grp = i%GPS
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ tm[2], tm[0], BLK });
    try b.linef("cvt.u64.u32 {s}, {s};", .{ rdt[0], tm[2] });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rdt[1], rd_wrow, rdt[0] });
    // The jitter keys on the super-block address; `rdt` is shared scratch that
    // stage B overwrites, so pin it here rather than re-reading rdt[1] below.
    const rd_blk = try b.reg(.b64);
    try b.linef("mov.b64 {s}, {s};", .{ rd_blk, rdt[1] });
    if (iq4)
        // d | scales_h, then scales_l[0..3]; the whole header is 8 bytes.
        try b.linef("ld.global.v2.u32 {{{s}, {s}}}, [{s}];", .{ hh[0], hh[1], rdt[1] })
    else
        try b.linef("ld.global.v4.u32 {{{s}, {s}, {s}, {s}}}, [{s}];", .{ hh[0], hh[1], hh[2], hh[3], rdt[1] });
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ tm[3], tm[1], APACK }); // grp*APACK
    try b.linef("add.u32 {s}, {s}, {d};", .{ tm[3], tm[3], QS_OFF }); // qs follows the header (and q5_k's qh)
    try b.linef("cvt.u64.u32 {s}, {s};", .{ rdt[0], tm[3] });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rdt[2], rdt[1], rdt[0] });
    // Isolation, not a feature: drop the A tile's global loads, decode and shared
    // stores, leaving the mmas to read whatever is in shared. Output is garbage;
    // the gap to the real kernel is the staging's EXPOSED cost, which is the
    // measurement that justified `buildMmqPipeQ1_0`'s software pipeline.
    const nostage = envSet("TP_MMQ_NOSTAGE");
    if (!nostage) {
        // v2, not v4, for iq4_xs: its 136-byte block leaves every odd super-block only
        // 8-byte aligned, and a misaligned v4 is undefined rather than slow.
        if (iq4) {
            for (0..APACK / 8) |v| try b.linef("ld.global.v2.u32 {{{s}, {s}}}, [{s}+{d}];", .{ qw[v * 2], qw[v * 2 + 1], rdt[2], v * 8 });
        } else {
            for (0..APACK / 16) |v| try b.linef("ld.global.v4.u32 {{{s}, {s}, {s}, {s}}}, [{s}+{d}];", .{ qw[v * 4], qw[v * 4 + 1], qw[v * 4 + 2], qw[v * 4 + 3], rdt[2], v * 16 });
        }
        // qh is 32 bytes for the WHOLE super-block and every slab re-reads it, which is
        // 4x the loads of a per-slab plane but no extra DRAM (L1 holds it, and this
        // kernel runs at 6% of bandwidth). Shifting here rather than per fragment load
        // costs 8 ops once instead of 32 per mma group: byte j keeps bit 2*grp+ks at
        // position ks, so a substep is one mask.
        if (iq4) {
            // A nibble here is an INDEX into `kvalues_iq4nl`, so the unpack is a
            // 16-entry byte lookup. Four at a time via `prmt`: compact the four indices
            // into prmt's four selector nibbles, read both halves of the table, and pick
            // per byte on the index's bit 3. A shared table would be four `ld.shared.s8`
            // per word instead, and shared traffic is what this kernel is short of,
            // where the q4_k header measures ALU as slack.
            //
            // Within a sub-block iq4_xs splits its 16 qs bytes as low nibbles ->
            // elements 0..15 and high nibbles -> 16..31, so ONE substep needs both
            // planes of the same 16 bytes. Hence two passes of four words, pass p being
            // substep p, rather than eight words of one plane.
            for (0..2) |pass| {
                for (0..4) |w| {
                    const src = qw[pass * 4 + w];
                    for ([2]usize{ 0, 4 }) |half| {
                        const dst = qhw[w + half];
                        if (half == 0) {
                            try b.linef("and.b32 {s}, {s}, 0x0f0f0f0f;", .{ r_ust, src });
                        } else {
                            try b.linef("shr.u32 {s}, {s}, 4;", .{ r_ust, src });
                            try b.linef("and.b32 {s}, {s}, 0x0f0f0f0f;", .{ r_ust, r_ust });
                        }
                        // Four indices, one per byte -> four selector nibbles.
                        try b.linef("shr.u32 {s}, {s}, 4;", .{ r_ust2, r_ust });
                        try b.linef("or.b32 {s}, {s}, {s};", .{ r_ust2, r_ust, r_ust2 });
                        try b.linef("prmt.b32 {s}, {s}, {s}, 0x0020;", .{ r_ust2, r_ust2, r_ust2 });
                        // Bit 3 of a prmt selector nibble means "replicate this byte's
                        // sign", not "byte 8", so it must leave the selector and drive
                        // the choice of table half instead.
                        try b.linef("and.b32 {s}, {s}, 0x7777;", .{ r_ust2, r_ust2 });
                        try b.linef("prmt.b32 {s}, {s}, {s}, {s};", .{ r_ust3, r_lut[0], r_lut[1], r_ust2 });
                        try b.linef("prmt.b32 {s}, {s}, {s}, {s};", .{ r_ust2, r_lut[2], r_lut[3], r_ust2 });
                        try b.linef("shl.b32 {s}, {s}, 4;", .{ dst, r_ust });
                        try b.linef("prmt.b32 {s}, {s}, {s}, 0xBA98;", .{ dst, dst, dst });
                        // (high table & mask) | (low table & ~mask)
                        try b.linef("lop3.b32 {s}, {s}, {s}, {s}, 0xd8;", .{ dst, r_ust3, r_ust2, dst });
                    }
                }
                for (0..2) |v| try b.linef("st.shared.v4.u32 [{s}+{d}], {{{s}, {s}, {s}, {s}}};", .{ r_adst, pass * 32 + v * 16, qhw[v * 4], qhw[v * 4 + 1], qhw[v * 4 + 2], qhw[v * 4 + 3] });
            }
        } else if (five) {
            for (0..2) |v| try b.linef("ld.global.v4.u32 {{{s}, {s}, {s}, {s}}}, [{s}+{d}];", .{ qhw[v * 4], qhw[v * 4 + 1], qhw[v * 4 + 2], qhw[v * 4 + 3], rdt[1], QH_OFF + v * 16 });
            // Unpack HERE, to plain s8, unlike q4_k which stages raw nibbles and masks
            // per fragment load. q4_k can pack because one 4-byte word carries both
            // substeps, so re-reading it twice still moves the minimum. A 5-bit value
            // has no such word, and carrying the fifth bits beside the nibbles doubles
            // the A tile's shared traffic, which is what this kernel is bound by:
            // MEASURED 32 TOPS against q4_k's 72.5 at the same shape (`qgemv-bench`).
            // Unpacked, each byte is read once per substep and the traffic is q4_k's
            // exactly, at the price of ~70 staging ops per row per slab and a tile that
            // holds 64 bytes instead of 32. The inner loop then needs no unpack at all.
            if (kstep == 128) {
                // Two 32-byte qs groups per slab: qh bits 4*grp..4*grp+3 in every byte.
                try b.linef("shl.b32 {s}, {s}, 2;", .{ r_qhsh, tm[1] }); // 4*grp
                for (qhw) |r| try b.linef("shr.u32 {s}, {s}, {s};", .{ r, r, r_qhsh });
                // Substep s (0..3): low/high nibble of group s>>1, qh bit s.
                for (0..4) |sub| {
                    const src_base: usize = if (sub >= 2) 8 else 0;
                    const high: bool = (sub & 1) == 1;
                    for (0..8) |w| {
                        const src = qw[src_base + w];
                        const dst = qout[w];
                        if (high) {
                            try b.linef("shr.u32 {s}, {s}, 4;", .{ dst, src });
                            try b.linef("and.b32 {s}, {s}, 0x0f0f0f0f;", .{ dst, dst });
                        } else {
                            try b.linef("and.b32 {s}, {s}, 0x0f0f0f0f;", .{ dst, src });
                        }
                        try b.linef("shl.b32 {s}, {s}, {d};", .{ r_ust, qhw[w], 4 - sub });
                        try b.linef("and.b32 {s}, {s}, 0x10101010;", .{ r_ust, r_ust });
                        try b.linef("or.b32 {s}, {s}, {s};", .{ dst, dst, r_ust });
                    }
                    for (0..2) |v| try b.linef("st.shared.v4.u32 [{s}+{d}], {{{s}, {s}, {s}, {s}}};", .{ r_adst, sub * 32 + v * 16, qout[v * 4], qout[v * 4 + 1], qout[v * 4 + 2], qout[v * 4 + 3] });
                }
            } else {
                try b.linef("shl.b32 {s}, {s}, 1;", .{ r_qhsh, tm[1] }); // 2*grp
                for (qhw) |r| try b.linef("shr.u32 {s}, {s}, {s};", .{ r, r, r_qhsh });
                // qhw[w] becomes substep 0's bytes and qw[w] substep 1's, so the two v4
                // groups below are already in place with one temp between them.
                for (0..8) |w| {
                    try b.linef("and.b32 {s}, {s}, 0x0f0f0f0f;", .{ r_ust, qw[w] });
                    try b.linef("shl.b32 {s}, {s}, 4;", .{ r_ust2, qhw[w] });
                    try b.linef("and.b32 {s}, {s}, 0x10101010;", .{ r_ust2, r_ust2 });
                    try b.linef("or.b32 {s}, {s}, {s};", .{ r_ust, r_ust, r_ust2 });
                    try b.linef("shl.b32 {s}, {s}, 3;", .{ qhw[w], qhw[w] });
                    try b.linef("and.b32 {s}, {s}, 0x10101010;", .{ qhw[w], qhw[w] });
                    try b.linef("shr.u32 {s}, {s}, 4;", .{ qw[w], qw[w] });
                    try b.linef("and.b32 {s}, {s}, 0x0f0f0f0f;", .{ qw[w], qw[w] });
                    try b.linef("or.b32 {s}, {s}, {s};", .{ qw[w], qw[w], qhw[w] }); // substep 1
                    try b.linef("mov.b32 {s}, {s};", .{ qhw[w], r_ust }); // substep 0
                }
                for (0..2) |v| try b.linef("st.shared.v4.u32 [{s}+{d}], {{{s}, {s}, {s}, {s}}};", .{ r_adst, v * 16, qhw[v * 4], qhw[v * 4 + 1], qhw[v * 4 + 2], qhw[v * 4 + 3] });
                for (0..2) |v| try b.linef("st.shared.v4.u32 [{s}+{d}], {{{s}, {s}, {s}, {s}}};", .{ r_adst, 32 + v * 16, qw[v * 4], qw[v * 4 + 1], qw[v * 4 + 2], qw[v * 4 + 3] });
            }
        } else {
            for (0..APACK / 16) |v| try b.linef("st.shared.v4.u32 [{s}+{d}], {{{s}, {s}, {s}, {s}}};", .{ r_adst, v * 16, qw[v * 4], qw[v * 4 + 1], qw[v * 4 + 2], qw[v * 4 + 3] });
        }
    }

    // -- stage A scales: (d*sc, dmin*m) for sub-blocks grp*KS .. grp*KS+KS-1 --
    // Runtime `is` here (grp comes from the slab index), so this is ggml's
    // get_scale_min_k4 branch rather than the comptime form used elsewhere.
    // A slab's KS sub-blocks are `is0 .. is0+KS-1` with `is0 = grp*KS`, and KS divides
    // 4, so they all land on ONE side of get_scale_min_k4's is<4 split. That is what
    // lets the branch be taken once for the whole slab rather than per sub-block.
    const scr = try b.regs(.b32, KS);
    const mnr = try b.regs(.b32, KS);
    const h16 = try b.regs(.b16, 2);
    const fd = try b.reg(.f32);
    const fdm = try b.reg(.f32);
    const fs = try b.regs(.f32, if (KS * 2 > 4) KS * 2 else 4);
    if (iq4) {
        // ls = scales_l nibble (2 per byte, byte = ib/2) | high 2 bits from
        // scales_h (2 bits per ib), then biased by -32. A slab is ib = 2*grp and
        // 2*grp+1, so both nibbles are in scales_l byte `grp` and both bit pairs
        // in one nibble of scales_h: no branch, unlike get_scale_min_k4.
        try b.linef("shl.b32 {s}, {s}, 3;", .{ tm[5], tm[1] }); // grp*8
        try b.linef("shr.u32 {s}, {s}, 16;", .{ tm[6], hh[0] }); // scales_h
        try b.linef("shl.b32 {s}, {s}, 2;", .{ tm[7], tm[1] }); // grp*4
        try b.linef("mov.b32 {{{s}, {s}}}, {s};", .{ h16[0], h16[1], hh[0] });
        try b.linef("cvt.f32.f16 {s}, {s};", .{ fd, h16[0] });
        try wnoise.emitJitter(&b, nz, fd, rd_blk, rd_w, .d);
        for (0..KS) |j| {
            try b.linef("shr.u32 {s}, {s}, {s};", .{ scr[j], hh[1], tm[5] });
            if (j != 0) try b.linef("shr.u32 {s}, {s}, {d};", .{ scr[j], scr[j], j * 4 });
            try b.linef("and.b32 {s}, {s}, 15;", .{ scr[j], scr[j] });
            try b.linef("shr.u32 {s}, {s}, {s};", .{ mnr[j], tm[6], tm[7] });
            if (j != 0) try b.linef("shr.u32 {s}, {s}, {d};", .{ mnr[j], mnr[j], j * 2 });
            try b.linef("and.b32 {s}, {s}, 3;", .{ mnr[j], mnr[j] });
            try b.linef("shl.b32 {s}, {s}, 4;", .{ mnr[j], mnr[j] });
            try b.linef("or.b32 {s}, {s}, {s};", .{ scr[j], scr[j], mnr[j] });
            try b.linef("add.s32 {s}, {s}, -32;", .{ scr[j], scr[j] });
            try b.linef("cvt.rn.f32.s32 {s}, {s};", .{ fs[j * 2], scr[j] });
            try b.linef("mul.f32 {s}, {s}, {s};", .{ fs[j * 2], fs[j * 2], fd });
            // The min slot stays in the layout so the compute loop's v2 reads and
            // its scale addressing are shared with the k-quants; the fold drops it.
            try b.linef("mov.f32 {s}, 0f00000000;", .{fs[j * 2 + 1]});
        }
        for (0..KS / 2) |v| try b.linef("st.shared.v4.f32 [{s}+{d}], {{{s}, {s}, {s}, {s}}};", .{ r_ascd, v * 16, fs[v * 4], fs[v * 4 + 1], fs[v * 4 + 2], fs[v * 4 + 3] });
    } else {
        try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ tm[4], tm[1], KS }); // is0 = grp*KS
        try b.linef("shl.b32 {s}, {s}, 3;", .{ tm[5], tm[4] }); // is0*8
        try b.linef("setp.ge.u32 {s}, {s}, 4;", .{ pr[0], tm[4] });
        try b.linef("@{s} bra {s};", .{ pr[0], hi_lbl });
        try b.linef("mov.u32 {s}, {s};", .{ tm[6], tm[5] });
        for (0..KS) |j| {
            if (j != 0) try b.linef("add.u32 {s}, {s}, 8;", .{ tm[6], tm[6] });
            try b.linef("shr.u32 {s}, {s}, {s};", .{ scr[j], hh[1], tm[6] });
            try b.linef("and.b32 {s}, {s}, 63;", .{ scr[j], scr[j] });
            try b.linef("shr.u32 {s}, {s}, {s};", .{ mnr[j], hh[2], tm[6] });
            try b.linef("and.b32 {s}, {s}, 63;", .{ mnr[j], mnr[j] });
        }
        try b.linef("bra {s};", .{sd_lbl});
        try b.label(hi_lbl);
        try b.linef("add.u32 {s}, {s}, -32;", .{ tm[6], tm[5] }); // (is0-4)*8
        for (0..KS) |j| {
            const sc = scr[j];
            const mn = mnr[j];
            if (j != 0) try b.linef("add.u32 {s}, {s}, 8;", .{ tm[6], tm[6] });
            try b.linef("shr.u32 {s}, {s}, {s};", .{ tm[7], hh[3], tm[6] });
            try b.linef("and.b32 {s}, {s}, 15;", .{ sc, tm[7] });
            try b.linef("shr.u32 {s}, {s}, 4;", .{ mn, tm[7] });
            try b.linef("and.b32 {s}, {s}, 15;", .{ mn, mn });
            try b.linef("shr.u32 {s}, {s}, {s};", .{ tm[7], hh[1], tm[6] });
            try b.linef("shr.u32 {s}, {s}, 6;", .{ tm[7], tm[7] });
            try b.linef("and.b32 {s}, {s}, 3;", .{ tm[7], tm[7] });
            try b.linef("shl.b32 {s}, {s}, 4;", .{ tm[7], tm[7] });
            try b.linef("or.b32 {s}, {s}, {s};", .{ sc, sc, tm[7] });
            try b.linef("shr.u32 {s}, {s}, {s};", .{ tm[7], hh[2], tm[6] });
            try b.linef("shr.u32 {s}, {s}, 6;", .{ tm[7], tm[7] });
            try b.linef("and.b32 {s}, {s}, 3;", .{ tm[7], tm[7] });
            try b.linef("shl.b32 {s}, {s}, 4;", .{ tm[7], tm[7] });
            try b.linef("or.b32 {s}, {s}, {s};", .{ mn, mn, tm[7] });
        }
        try b.label(sd_lbl);
        try b.linef("mov.b32 {{{s}, {s}}}, {s};", .{ h16[0], h16[1], hh[0] });
        try b.linef("cvt.f32.f16 {s}, {s};", .{ fd, h16[0] });
        try b.linef("cvt.f32.f16 {s}, {s};", .{ fdm, h16[1] });
        try wnoise.emitJitter(&b, nz, fd, rd_blk, rd_w, .d);
        try wnoise.emitJitter(&b, nz, fdm, rd_blk, rd_w, .dmin);
        for (0..KS) |j| {
            try b.linef("cvt.rn.f32.u32 {s}, {s};", .{ fs[j * 2], scr[j] });
            try b.linef("mul.f32 {s}, {s}, {s};", .{ fs[j * 2], fs[j * 2], fd });
            try b.linef("cvt.rn.f32.u32 {s}, {s};", .{ fs[j * 2 + 1], mnr[j] });
            try b.linef("mul.f32 {s}, {s}, {s};", .{ fs[j * 2 + 1], fs[j * 2 + 1], fdm });
        }
        for (0..KS / 2) |v| try b.linef("st.shared.v4.f32 [{s}+{d}], {{{s}, {s}, {s}, {s}}};", .{ r_ascd, v * 16, fs[v * 4], fs[v * 4 + 1], fs[v * 4 + 2], fs[v * 4 + 3] });
    }

    try b.label(l_skip_a);
    // For tile_j=96, threads 96..127 have no B column.
    try b.linef("setp.ge.u32 {s}, {s}, {d};", .{ pr[2], r_t, BN });
    try b.linef("@{s} bra {s};", .{ pr[2], l_skip_b });

    // -- stage B: activation int8 (already in the right layout) + its scales --
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ tm[0], r_i, kstep });
    try b.linef("cvt.u64.u32 {s}, {s};", .{ rdt[0], tm[0] });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rdt[1], rd_bcol, rdt[0] });
    for (0..kstep / 16) |q4| try b.linef("ld.global.v4.u32 {{{s}, {s}, {s}, {s}}}, [{s}+{d}];", .{ bstg[q4 * 4], bstg[q4 * 4 + 1], bstg[q4 * 4 + 2], bstg[q4 * 4 + 3], rdt[1], q4 * 16 });
    for (0..kstep / 16) |q4| try b.linef("st.shared.v4.u32 [{s}+{d}], {{{s}, {s}, {s}, {s}}};", .{ r_bdst, q4 * 16, bstg[q4 * 4], bstg[q4 * 4 + 1], bstg[q4 * 4 + 2], bstg[q4 * 4 + 3] });
    // blk = i*KS + ks; d and sum live in separate regions, both indexed col*bpt+blk,
    // and are interleaved into (da,sa) pairs here so the compute loop reads one v2.
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ tm[0], r_i, KS });
    try b.linef("mad.lo.u32 {s}, {s}, {s}, {s};", .{ tm[1], r_gcol, r_bpt, tm[0] });
    try b.linef("mul.wide.u32 {s}, {s}, 4;", .{ rdt[0], tm[1] });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rdt[1], rd_x, rdt[0] });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rdt[2], rd_sm, rdt[0] });
    for (0..KS) |j| {
        try b.linef("ld.global.f32 {s}, [{s}+{d}];", .{ fs[j * 2], rdt[1], j * 4 });
        try b.linef("ld.global.f32 {s}, [{s}+{d}];", .{ fs[j * 2 + 1], rdt[2], j * 4 });
    }
    for (0..KS / 2) |v| try b.linef("st.shared.v4.f32 [{s}+{d}], {{{s}, {s}, {s}, {s}}};", .{ r_bscd, v * 16, fs[v * 4], fs[v * 4 + 1], fs[v * 4 + 2], fs[v * 4 + 3] });

    try b.label(l_skip_b);
    try b.line("bar.sync 0;");

    // ---- compute: KS substeps of MT x NT mmas, folding scales each substep --
    var ks: usize = 0;
    while (ks < KS) : (ks += 1) {
        var mi: usize = 0;
        while (mi < MT) : (mi += 1) {
            // Substep `ks` is q4_k sub-block `ks` of this slab, which lives in the
            // 32-byte group `ks/2` as its low nibbles when ks is even and its high
            // nibbles when odd. So consecutive substep PAIRS read the same words. The
            // nibbles are unsigned 0..15, already the s8 value the mma wants, so the
            // unpack is one mask (plus a shift for the high half) and no sign handling.
            // q4_k's two substeps share one packed word (hence ks/2); an unpacked
            // row's are 32 s8 apart.
            const o = mi * 16 * ASTRIDE + (if (unpacked) ks else ks / 2) * 32;
            if (use_ldmatrix) {
                // One warp-cooperative load pulls the whole 16x32 A fragment into the
                // exact {a0,a1,a2,a3} layout the mma wants, still packed two k per
                // byte; the unpack below is unchanged.
                try b.linef("add.u32 {s}, {s}, {d};", .{ r_lda, r_asl, o });
                try b.linef("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{s}, {s}, {s}, {s}}}, [{s}];", .{
                    af[mi * 4 + 0], af[mi * 4 + 1], af[mi * 4 + 2], af[mi * 4 + 3], r_lda,
                });
            } else {
                try b.linef("ld.shared.u32 {s}, [{s}+{d}];", .{ af[mi * 4 + 0], r_asl, o });
                try b.linef("ld.shared.u32 {s}, [{s}+{d}];", .{ af[mi * 4 + 1], r_asl, o + 8 * ASTRIDE });
                try b.linef("ld.shared.u32 {s}, [{s}+{d}];", .{ af[mi * 4 + 2], r_asl, o + 16 });
                try b.linef("ld.shared.u32 {s}, [{s}+{d}];", .{ af[mi * 4 + 3], r_asl, o + 8 * ASTRIDE + 16 });
            }
            // q5_k: the same four words of the staged qh plane, one per A word, and
            // the bit this substep wants is already at position `ks` (stage A did
            // the shift). Loading all four before the ORs keeps the shared loads
            // issued back to back.
            if (!unpacked) for (0..4) |j| {
                if (ks % 2 == 1) try b.linef("shr.u32 {s}, {s}, 4;", .{ af[mi * 4 + j], af[mi * 4 + j] });
                try b.linef("and.b32 {s}, {s}, 0x0f0f0f0f;", .{ af[mi * 4 + j], af[mi * 4 + j] });
            };
            // Row scale pairs for this mi: rows (mi*16+gid) and (mi*16+gid+8).
            // Scale traffic dominates this loop: 24 pair-loads per substep against
            // 8 A-word and 16 B-word loads, and shared bytes are what the kernel is
            // short of. A format with no min has nothing in the second half of each
            // pair, so it reads f32 instead of v2 and halves that.
            const so = mi * 16 * KS * 8 + ks * 8;
            if (has_min) {
                try b.linef("ld.shared.v2.f32 {{{s}, {s}}}, [{s}+{d}];", .{ rsc[mi * 4 + 0], rsc[mi * 4 + 1], r_ascr, so });
                try b.linef("ld.shared.v2.f32 {{{s}, {s}}}, [{s}+{d}];", .{ rsc[mi * 4 + 2], rsc[mi * 4 + 3], r_ascr, so + 8 * KS * 8 });
            } else {
                try b.linef("ld.shared.f32 {s}, [{s}+{d}];", .{ rsc[mi * 4 + 0], r_ascr, so });
                try b.linef("ld.shared.f32 {s}, [{s}+{d}];", .{ rsc[mi * 4 + 2], r_ascr, so + 8 * KS * 8 });
            }
        }
        var nj: usize = 0;
        while (nj < NT) : (nj += 1) {
            const o = nj * 8 * BSTRIDE + ks * 32;
            if (use_ldmatrix) {
                try b.linef("add.u32 {s}, {s}, {d};", .{ r_lda, r_bsl, o });
                try b.linef("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {{{s}, {s}}}, [{s}];", .{
                    bf[nj * 2 + 0], bf[nj * 2 + 1], r_lda,
                });
            } else {
                try b.linef("ld.shared.u32 {s}, [{s}+{d}];", .{ bf[nj * 2 + 0], r_bsl, o });
                try b.linef("ld.shared.u32 {s}, [{s}+{d}];", .{ bf[nj * 2 + 1], r_bsl, o + 16 });
            }
        }
        nj = 0;
        while (nj < NT) : (nj += 1) {
            // Column scale pairs for this nj: cols (nj*8+tf*2) and +1.
            const co = nj * 8 * KS * 8 + ks * 8;
            if (has_min) {
                try b.linef("ld.shared.v2.f32 {{{s}, {s}}}, [{s}+{d}];", .{ csc[0], csc[1], r_bscr, co });
                try b.linef("ld.shared.v2.f32 {{{s}, {s}}}, [{s}+{d}];", .{ csc[2], csc[3], r_bscr, co + KS * 8 });
            } else {
                try b.linef("ld.shared.f32 {s}, [{s}+{d}];", .{ csc[0], r_bscr, co });
                try b.linef("ld.shared.f32 {s}, [{s}+{d}];", .{ csc[2], r_bscr, co + KS * 8 });
            }
            // The min term `-(dmin*m)*da*Σq` never touches the mma result, so folding it
            // as a rank-1 update cuts the per-accumulator cost from three ops to one fma,
            // a third of the inner loop's f32 work. MEASURED SLOWER, 493 vs 434 ms: the
            // two extra live values take spill traffic from 8 to 80 bytes, and reusing
            // the dead `sa` slots does not help, since liveness costs, not names.
            //
            // Not register-bound either: deleting the min term outright, which removes
            // half the fold AND all the spill, buys 4% (369.7 -> 355.0). The f32 work is
            // not what this kernel waits on, see the ASTRIDE bank-conflict note.
            if (has_min and fold_min_rank1) for (0..2) |c| {
                try b.linef("mul.f32 {s}, {s}, {s};", .{ csc[c * 2 + 1], csc[c * 2], csc[c * 2 + 1] });
                try b.linef("neg.f32 {s}, {s};", .{ csc[c * 2 + 1], csc[c * 2 + 1] });
            };
            mi = 0;
            while (mi < MT) : (mi += 1) {
                try b.linef("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{{s},{s},{s},{s}}}, {{{s},{s},{s},{s}}}, {{{s},{s}}}, {{{s},{s},{s},{s}}};", .{
                    ct[0],          ct[1],          ct[2],          ct[3],
                    af[mi * 4 + 0], af[mi * 4 + 1], af[mi * 4 + 2], af[mi * 4 + 3],
                    bf[nj * 2 + 0], bf[nj * 2 + 1], zq[0],          zq[1],
                    zq[2],          zq[3],
                });
                // c0=(row gid,col tf*2) c1=(gid,tf*2+1) c2=(gid+8,tf*2) c3=(gid+8,+1)
                const a = acc[(mi * NT + nj) * 4 ..][0..4];
                const rows2 = [_]usize{ 0, 0, 2, 2 }; // index into rsc for row a/b
                const cols2 = [_]usize{ 0, 2, 0, 2 }; // index into csc for col 0/1
                for (0..4) |ci| {
                    const dsc = rsc[mi * 4 + rows2[ci]];
                    const dm = if (has_min) rsc[mi * 4 + rows2[ci] + 1] else "";
                    const da = csc[cols2[ci]];
                    // Not worth replacing with the magic-number bitcast (add
                    // 1.5*2^23, reinterpret, subtract), which is bit-exact here since
                    // |x| <= 32*15*127. That trades one `cvt` for three full-rate ops
                    // on the theory that int-to-float is the 16-per-SM-per-clock
                    // "other conversions" tier where FP32 fma is 128. MEASURED SLOWER
                    // (428 vs 417 ms), so on this part it is not eight-cycle.
                    try b.linef("cvt.rn.f32.s32 {s}, {s};", .{ fs[0], ct[ci] });
                    try b.linef("mul.f32 {s}, {s}, {s};", .{ fs[1], dsc, da });
                    try b.linef("fma.rn.f32 {s}, {s}, {s}, {s};", .{ a[ci], fs[1], fs[0], a[ci] });
                    if (!has_min) {
                        // iq4_xs has no per-sub-block min, so this whole half goes
                        // away; the q4_k header measures it at ~4% of the kernel.
                    } else if (fold_min_rank1) {
                        try b.linef("fma.rn.f32 {s}, {s}, {s}, {s};", .{ a[ci], dm, csc[cols2[ci] + 1], a[ci] });
                    } else {
                        try b.linef("mul.f32 {s}, {s}, {s};", .{ fs[1], dm, da });
                        try b.linef("mul.f32 {s}, {s}, {s};", .{ fs[1], fs[1], csc[cols2[ci] + 1] });
                        try b.linef("sub.f32 {s}, {s}, {s};", .{ a[ci], a[ci], fs[1] });
                    }
                }
            }
        }
    }
    try b.line("bar.sync 0;");
    try b.linef("add.u32 {s}, {s}, 1;", .{ r_i, r_i });
    try b.linef("setp.lt.u32 {s}, {s}, {s};", .{ pr[1], r_i, r_end });
    try b.linef("@{s} bra {s};", .{ pr[1], lp });

    // ---- store: y[col*rows + row] -----------------------------------------
    const r_crow = try b.reg(.b32);
    const r_ccol = try b.reg(.b32);
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_crow, r_wm, ROWW });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_crow, r_crow, r_row0 });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_crow, r_crow, r_gid });
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_ccol, r_wn, COLW });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_ccol, r_ccol, r_col0 });
    try b.linef("shl.b32 {s}, {s}, 1;", .{ tm[0], r_tf });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_ccol, r_ccol, tm[0] });
    var mi2: usize = 0;
    while (mi2 < MT) : (mi2 += 1) {
        var nj2: usize = 0;
        while (nj2 < NT) : (nj2 += 1) {
            const a = acc[(mi2 * NT + nj2) * 4 ..][0..4];
            const rowoff = [_]usize{ 0, 0, 8, 8 };
            const coloff = [_]usize{ 0, 1, 0, 1 };
            for (0..4) |ci| {
                try b.linef("add.u32 {s}, {s}, {d};", .{ tm[1], r_crow, mi2 * 16 + rowoff[ci] });
                try b.linef("add.u32 {s}, {s}, {d};", .{ tm[2], r_ccol, nj2 * 8 + coloff[ci] });
                try b.linef("mad.lo.u32 {s}, {s}, {s}, {s};", .{ tm[3], tm[2], r_rows, tm[1] });
                try b.linef("mul.wide.u32 {s}, {s}, 4;", .{ rdt[0], tm[3] });
                try b.linef("add.s64 {s}, {s}, {s};", .{ rdt[0], rd_y, rdt[0] });
                try b.linef("mul.f32 {s}, {s}, {s};", .{ fs[0], a[ci], f_scale });
                try b.linef("st.global.f32 [{s}], {s};", .{ rdt[0], fs[0] });
            }
        }
    }

    const shared_decl = try alloc.print(".shared .align 16 .b8 smem[{d}];", .{SH});
    defer alloc.free(shared_decl);
    return b.build(
        kq.entry(),
        mmq_params_split,
        shared_decl,
    );
}

/// Shared bytes of `buildMmqPipeQ4KPipe` for tile `tile_j` and `bm` rows.
pub fn mmqPipeQ4KPipeShared(tile_j: usize, bm: usize) usize {
    const ATILE = bm * 80;
    const ASC = bm * 4 * 8;
    const BUF = tile_j * (144 + 32);
    return ATILE + ASC + 2 * BUF;
}

/// q4_k MMQ with a software pipeline: kstep 128 (4 x 32-k substeps per slab),
/// A prefetched into registers and B (tile + scales) copied with cp.async into
/// the opposite shared buffer, so the global load latency of slab i+1 overlaps
/// the compute of slab i. Supports split-K along the slab range.
pub fn buildMmqPipeQ4KPipe(alloc: std.mem.Allocator, tile_j: usize, bm: usize) ![:0]u8 {
    std.debug.assert(tile_j >= 16 and tile_j <= 128 and tile_j % 16 == 0);
    std.debug.assert(bm == 64 or bm == 128);
    const MW = 2;
    const NW = 2;
    const BM = bm;
    const BN = tile_j;
    const KS = 4;
    const MT = BM / (MW * 16);
    const NT = BN / (NW * 8);
    const ROWW = MT * 16;
    const COLW = NT * 8; // 48 or 64
    const BLK = 144;
    const ASTRIDE = 80;
    const BSTRIDE = 144;
    const ATILE = BM * ASTRIDE;
    const ASC = BM * KS * 2 * 4;
    const BTILE = BN * BSTRIDE;
    const BSC_HALF = BN * KS * 8;
    const BUF = BTILE + BSC_HALF;
    const ASC_OFF = ATILE;
    const B_OFF = ATILE + ASC;
    const BSC_OFF = B_OFF + BTILE;
    std.debug.assert(B_OFF + 2 * BUF == mmqPipeQ4KPipeShared(tile_j, bm));

    var b = ptx.Builder.init(alloc);
    defer b.deinit();

    const acc = try b.regs(.f32, MT * NT * 4);
    const af = try b.regs(.b32, MT * 4);
    const bf = try b.regs(.b32, NT * 2);
    const ct = try b.regs(.b32, 4);
    const zq = try b.regs(.b32, 4);
    const rsc = try b.regs(.f32, MT * 4);
    const csc = try b.regs(.f32, 4);
    const ah = try b.regs(.b32, 4);
    const aq = try b.regs(.b32, 16);
    const tm = try b.regs(.b32, 8);
    const rdt = try b.regs(.b64, 4);
    const scr = try b.regs(.b32, KS);
    const mnr = try b.regs(.b32, KS);
    const h16 = try b.regs(.b16, 2);
    const fd = try b.reg(.f32);
    const fdm = try b.reg(.f32);
    const fs = try b.regs(.f32, 8);
    const pr = try b.regs(.pred, 8);

    const rd_w = try b.reg(.b64);
    const rd_x = try b.reg(.b64);
    const rd_y = try b.reg(.b64);
    const rd_blk = try b.reg(.b64);
    const r_rows = try b.reg(.b32);
    const r_cols = try b.reg(.b32);
    const r_n = try b.reg(.b32);
    const r_splits = try b.reg(.b32);
    const f_scale = try b.reg(.f32);
    try b.linef("ld.param.u64 {s}, [p_w];", .{rd_w});
    try b.linef("ld.param.u64 {s}, [p_x];", .{rd_x});
    try b.linef("ld.param.u64 {s}, [p_y];", .{rd_y});
    try b.linef("ld.param.u32 {s}, [p_rows];", .{r_rows});
    try b.linef("ld.param.u32 {s}, [p_cols];", .{r_cols});
    try b.linef("ld.param.u32 {s}, [p_n];", .{r_n});
    try b.linef("ld.param.u32 {s}, [p_splits];", .{r_splits});
    try b.linef("ld.param.f32 {s}, [p_scale];", .{f_scale});
    const nz = try wnoise.Scratch.init(&b, "p_nsig", "p_nseq");
    try b.linef("cvta.to.global.u64 {s}, {s};", .{ rd_w, rd_w });
    try b.linef("cvta.to.global.u64 {s}, {s};", .{ rd_x, rd_x });
    try b.linef("cvta.to.global.u64 {s}, {s};", .{ rd_y, rd_y });

    const r_t = try b.reg(.b32);
    const r_lane = try b.reg(.b32);
    const r_warp = try b.reg(.b32);
    const r_wm = try b.reg(.b32);
    const r_wn = try b.reg(.b32);
    const r_gid = try b.reg(.b32);
    const r_tf = try b.reg(.b32);
    const r_row0 = try b.reg(.b32);
    const r_col0 = try b.reg(.b32);
    const r_smem = try b.reg(.b32);
    const r_nsb = try b.reg(.b32);
    const r_rb = try b.reg(.b32);
    const r_bpt = try b.reg(.b32);
    const r_split = try b.reg(.b32);
    const r_i = try b.reg(.b32);
    const r_end = try b.reg(.b32);
    const r_pf = try b.reg(.b32);
    const r_par = try b.reg(.b32);

    try b.linef("mov.u32 {s}, smem;", .{r_smem});
    try b.linef("mov.u32 {s}, %tid.x;", .{r_t});
    try b.linef("mov.u32 {s}, %ctaid.z;", .{r_split});
    try b.linef("and.b32 {s}, {s}, 31;", .{ r_lane, r_t });
    try b.linef("shr.u32 {s}, {s}, 5;", .{ r_warp, r_t });
    try b.linef("and.b32 {s}, {s}, {d};", .{ r_wm, r_warp, MW - 1 });
    try b.linef("shr.u32 {s}, {s}, {d};", .{ r_wn, r_warp, std.math.log2_int(usize, MW) });
    try b.linef("shr.u32 {s}, {s}, 2;", .{ r_gid, r_lane });
    try b.linef("and.b32 {s}, {s}, 3;", .{ r_tf, r_lane });
    try b.linef("mov.u32 {s}, %ctaid.y;", .{r_row0});
    try b.linef("shl.b32 {s}, {s}, {d};", .{ r_row0, r_row0, std.math.log2_int(usize, BM) });
    try b.linef("mov.u32 {s}, %ctaid.x;", .{r_col0});
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_col0, r_col0, BN });
    try b.linef("shr.u32 {s}, {s}, 8;", .{ r_nsb, r_cols });
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_rb, r_nsb, BLK });
    try b.linef("shr.u32 {s}, {s}, 5;", .{ r_bpt, r_cols });

    // Activation layout: d/qs/s legacy regions + interleaved (d,s) pairs at
    // nblk*40 bytes; split planes on y.
    const rd_qs = try b.reg(.b64);
    const rd_sc = try b.reg(.b64);
    try b.linef("mul.lo.u32 {s}, {s}, {s};", .{ tm[0], r_n, r_bpt });
    try b.linef("mul.wide.u32 {s}, {s}, 4;", .{ rd_qs, tm[0] });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd_qs, rd_x, rd_qs });
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ tm[1], tm[0], 40 });
    try b.linef("cvt.u64.u32 {s}, {s};", .{ rdt[0], tm[1] });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd_sc, rd_x, rdt[0] });
    try b.linef("mul.lo.u32 {s}, {s}, {s};", .{ tm[0], r_split, r_n });
    try b.linef("mul.wide.u32 {s}, {s}, {s};", .{ rdt[0], tm[0], r_rows });
    try b.linef("shl.b64 {s}, {s}, 2;", .{ rdt[0], rdt[0] });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd_y, rd_y, rdt[0] });

    const rd_wrow = try b.reg(.b64);
    const rd_bcol = try b.reg(.b64);
    const r_gcol = try b.reg(.b32);
    try b.linef("add.u32 {s}, {s}, {s};", .{ tm[0], r_row0, r_t });
    try b.linef("mul.wide.u32 {s}, {s}, {s};", .{ rd_wrow, tm[0], r_rb });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd_wrow, rd_w, rd_wrow });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_gcol, r_col0, r_t });
    try b.linef("mul.wide.u32 {s}, {s}, {s};", .{ rd_bcol, r_gcol, r_cols });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd_bcol, rd_qs, rd_bcol });

    const r_adst = try b.reg(.b32);
    const r_bdst = try b.reg(.b32);
    const r_ascd = try b.reg(.b32);
    const r_bscd = try b.reg(.b32);
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_adst, r_t, ASTRIDE });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_adst, r_adst, r_smem });
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_bdst, r_t, BSTRIDE });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_bdst, r_bdst, r_smem });
    try b.linef("add.u32 {s}, {s}, {d};", .{ r_bdst, r_bdst, B_OFF });
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_ascd, r_t, KS * 8 });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_ascd, r_ascd, r_smem });
    try b.linef("add.u32 {s}, {s}, {d};", .{ r_ascd, r_ascd, ASC_OFF });
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_bscd, r_t, KS * 8 });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_bscd, r_bscd, r_smem });
    try b.linef("add.u32 {s}, {s}, {d};", .{ r_bscd, r_bscd, BSC_OFF });

    const r_asl = try b.reg(.b32);
    const r_bsl = try b.reg(.b32);
    const r_ascr = try b.reg(.b32);
    const r_bscr = try b.reg(.b32);
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ tm[0], r_wm, ROWW });
    try b.linef("add.u32 {s}, {s}, {s};", .{ tm[0], tm[0], r_gid });
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_asl, tm[0], ASTRIDE });
    try b.linef("shl.b32 {s}, {s}, 2;", .{ tm[1], r_tf });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_asl, r_asl, tm[1] });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_asl, r_asl, r_smem });
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ tm[0], r_wn, COLW });
    try b.linef("add.u32 {s}, {s}, {s};", .{ tm[0], tm[0], r_gid });
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_bsl, tm[0], BSTRIDE });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_bsl, r_bsl, tm[1] });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_bsl, r_bsl, r_smem });
    try b.linef("add.u32 {s}, {s}, {d};", .{ r_bsl, r_bsl, B_OFF });
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ tm[0], r_wm, ROWW });
    try b.linef("add.u32 {s}, {s}, {s};", .{ tm[0], tm[0], r_gid });
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_ascr, tm[0], KS * 8 });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_ascr, r_ascr, r_smem });
    try b.linef("add.u32 {s}, {s}, {d};", .{ r_ascr, r_ascr, ASC_OFF });
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ tm[0], r_wn, COLW });
    try b.linef("shl.b32 {s}, {s}, 1;", .{ tm[1], r_tf });
    try b.linef("add.u32 {s}, {s}, {s};", .{ tm[0], tm[0], tm[1] });
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_bscr, tm[0], KS * 8 });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_bscr, r_bscr, r_smem });
    try b.linef("add.u32 {s}, {s}, {d};", .{ r_bscr, r_bscr, BSC_OFF });

    for (acc) |r| try b.linef("mov.f32 {s}, 0f00000000;", .{r});
    for (zq) |r| try b.linef("mov.u32 {s}, 0;", .{r});

    const A = .{
        .BM = BM,
        .BN = BN,
        .KS = KS,
        .B_OFF = B_OFF,
        .BSC_OFF = BSC_OFF,
        .BUF = BUF,
        .ASTRIDE = ASTRIDE,
        .BSTRIDE = BSTRIDE,
        .MT = MT,
        .NT = NT,
        .ah = ah,
        .aq = aq,
        .tm = tm,
        .rdt = rdt,
        .acc = acc,
        .af = af,
        .bf = bf,
        .ct = ct,
        .zq = zq,
        .rsc = rsc,
        .csc = csc,
        .scr = scr,
        .mnr = mnr,
        .h16 = h16,
        .fd = fd,
        .fdm = fdm,
        .fs = fs,
        .pr = pr,
        .rd_w = rd_w,
        .rd_x = rd_x,
        .rd_sc = rd_sc,
        .rd_blk = rd_blk,
        .rd_wrow = rd_wrow,
        .rd_bcol = rd_bcol,
        .r_gcol = r_gcol,
        .r_adst = r_adst,
        .r_bdst = r_bdst,
        .r_ascd = r_ascd,
        .r_bscd = r_bscd,
        .r_asl = r_asl,
        .r_bsl = r_bsl,
        .r_ascr = r_ascr,
        .r_bscr = r_bscr,
        .r_n = r_n,
        .r_rows = r_rows,
        .r_cols = r_cols,
        .r_bpt = r_bpt,
        .r_i = r_i,
        .r_pf = r_pf,
        .r_par = r_par,
        .r_t = r_t,
        .r_gid = r_gid,
        .r_tf = r_tf,
        .r_wm = r_wm,
        .r_wn = r_wn,
        .nz = nz,
    };

    const Prefetch = struct {
        fn emit(bb: *ptx.Builder, a: anytype) !void {
            const l_pfb = try bb.newLabel("pf64b");
            if (a.BM == 64) {
                const pa = try bb.reg(.pred);
                try bb.linef("setp.ge.u32 {s}, {s}, {d};", .{ pa, a.r_t, a.BM });
                try bb.linef("@{s} bra {s};", .{ pa, l_pfb });
            }
            // A: header (16 B) + this slab's 64 nibble bytes into registers.
            try bb.linef("shr.u32 {s}, {s}, 1;", .{ a.tm[0], a.r_pf });
            try bb.linef("mul.lo.u32 {s}, {s}, 144;", .{ a.tm[1], a.tm[0] });
            try bb.linef("cvt.u64.u32 {s}, {s};", .{ a.rdt[0], a.tm[1] });
            try bb.linef("add.s64 {s}, {s}, {s};", .{ a.rdt[1], a.rd_wrow, a.rdt[0] });
            try bb.linef("ld.global.v4.u32 {{{s}, {s}, {s}, {s}}}, [{s}];", .{ a.ah[0], a.ah[1], a.ah[2], a.ah[3], a.rdt[1] });
            try bb.linef("and.b32 {s}, {s}, 1;", .{ a.tm[2], a.r_pf });
            try bb.linef("shl.b32 {s}, {s}, 6;", .{ a.tm[2], a.tm[2] });
            try bb.linef("add.u32 {s}, {s}, 16;", .{ a.tm[2], a.tm[2] });
            try bb.linef("cvt.u64.u32 {s}, {s};", .{ a.rdt[0], a.tm[2] });
            try bb.linef("add.s64 {s}, {s}, {s};", .{ a.rdt[2], a.rdt[1], a.rdt[0] });
            for (0..4) |v| try bb.linef("ld.global.v4.u32 {{{s}, {s}, {s}, {s}}}, [{s}+{d}];", .{ a.aq[v * 4], a.aq[v * 4 + 1], a.aq[v * 4 + 2], a.aq[v * 4 + 3], a.rdt[2], v * 16 });
            if (a.BM == 64) try bb.label(l_pfb);
            // B: qs + d/s scales for threads with a column.
            const l_skip = try bb.newLabel("pfskip");
            try bb.linef("setp.ge.u32 {s}, {s}, {d};", .{ a.pr[2], a.r_t, a.BN });
            try bb.linef("@{s} bra {s};", .{ a.pr[2], l_skip });
            try bb.linef("shl.b32 {s}, {s}, 7;", .{ a.tm[0], a.r_pf });
            try bb.linef("cvt.u64.u32 {s}, {s};", .{ a.rdt[0], a.tm[0] });
            try bb.linef("add.s64 {s}, {s}, {s};", .{ a.rdt[1], a.rd_bcol, a.rdt[0] });
            for (0..8) |q4| try bb.linef("cp.async.ca.shared.global [{s}+{d}], [{s}+{d}], 16;", .{ a.r_bdst, q4 * 16, a.rdt[1], q4 * 16 });
            try bb.linef("mul.lo.u32 {s}, {s}, {d};", .{ a.tm[0], a.r_pf, a.KS });
            try bb.linef("mad.lo.u32 {s}, {s}, {s}, {s};", .{ a.tm[1], a.r_gcol, a.r_bpt, a.tm[0] });
            try bb.linef("mul.wide.u32 {s}, {s}, 8;", .{ a.rdt[0], a.tm[1] });
            try bb.linef("add.s64 {s}, {s}, {s};", .{ a.rdt[1], a.rd_sc, a.rdt[0] });
            try bb.linef("cp.async.ca.shared.global [{s}], [{s}], 16;", .{ a.r_bscd, a.rdt[1] });
            try bb.linef("cp.async.ca.shared.global [{s}+16], [{s}+16], 16;", .{ a.r_bscd, a.rdt[1] });
            try bb.label(l_skip);
            try bb.line("cp.async.commit_group;");
        }
    }.emit;

    const CommitA = struct {
        fn emit(bb: *ptx.Builder, a: anytype) !void {
            const l_ca_end = try bb.newLabel("ca64end");
            if (a.BM == 64) {
                const pa = try bb.reg(.pred);
                try bb.linef("setp.ge.u32 {s}, {s}, {d};", .{ pa, a.r_t, a.BM });
                try bb.linef("@{s} bra {s};", .{ pa, l_ca_end });
            }
            for (0..4) |v| try bb.linef("st.shared.v4.u32 [{s}+{d}], {{{s}, {s}, {s}, {s}}};", .{ a.r_adst, v * 16, a.aq[v * 4], a.aq[v * 4 + 1], a.aq[v * 4 + 2], a.aq[v * 4 + 3] });
            const l_hi = try bb.newLabel("sc6hi");
            const l_sd = try bb.newLabel("sc6sd");
            try bb.linef("shr.u32 {s}, {s}, 1;", .{ a.tm[0], a.r_pf });
            try bb.linef("mul.lo.u32 {s}, {s}, 144;", .{ a.tm[1], a.tm[0] });
            try bb.linef("cvt.u64.u32 {s}, {s};", .{ a.rdt[0], a.tm[1] });
            try bb.linef("add.s64 {s}, {s}, {s};", .{ a.rd_blk, a.rd_wrow, a.rdt[0] });
            try bb.linef("and.b32 {s}, {s}, 1;", .{ a.tm[1], a.r_pf });
            try bb.linef("mul.lo.u32 {s}, {s}, {d};", .{ a.tm[4], a.tm[1], a.KS });
            try bb.linef("shl.b32 {s}, {s}, 3;", .{ a.tm[5], a.tm[4] });
            try bb.linef("setp.ge.u32 {s}, {s}, 4;", .{ a.pr[0], a.tm[4] });
            try bb.linef("@{s} bra {s};", .{ a.pr[0], l_hi });
            try bb.linef("mov.u32 {s}, {s};", .{ a.tm[6], a.tm[5] });
            var jj: usize = 0;
            while (jj < a.KS) : (jj += 1) {
                if (jj != 0) try bb.linef("add.u32 {s}, {s}, 8;", .{ a.tm[6], a.tm[6] });
                try bb.linef("shr.u32 {s}, {s}, {s};", .{ a.scr[jj], a.ah[1], a.tm[6] });
                try bb.linef("and.b32 {s}, {s}, 63;", .{ a.scr[jj], a.scr[jj] });
                try bb.linef("shr.u32 {s}, {s}, {s};", .{ a.mnr[jj], a.ah[2], a.tm[6] });
                try bb.linef("and.b32 {s}, {s}, 63;", .{ a.mnr[jj], a.mnr[jj] });
            }
            try bb.linef("bra {s};", .{l_sd});
            try bb.label(l_hi);
            try bb.linef("add.u32 {s}, {s}, -32;", .{ a.tm[6], a.tm[5] });
            jj = 0;
            while (jj < a.KS) : (jj += 1) {
                const sc = a.scr[jj];
                const mn = a.mnr[jj];
                if (jj != 0) try bb.linef("add.u32 {s}, {s}, 8;", .{ a.tm[6], a.tm[6] });
                try bb.linef("shr.u32 {s}, {s}, {s};", .{ a.tm[7], a.ah[3], a.tm[6] });
                try bb.linef("and.b32 {s}, {s}, 15;", .{ sc, a.tm[7] });
                try bb.linef("shr.u32 {s}, {s}, 4;", .{ mn, a.tm[7] });
                try bb.linef("and.b32 {s}, {s}, 15;", .{ mn, mn });
                try bb.linef("shr.u32 {s}, {s}, {s};", .{ a.tm[7], a.ah[1], a.tm[6] });
                try bb.linef("shr.u32 {s}, {s}, 6;", .{ a.tm[7], a.tm[7] });
                try bb.linef("and.b32 {s}, {s}, 3;", .{ a.tm[7], a.tm[7] });
                try bb.linef("shl.b32 {s}, {s}, 4;", .{ a.tm[7], a.tm[7] });
                try bb.linef("or.b32 {s}, {s}, {s};", .{ sc, sc, a.tm[7] });
                try bb.linef("shr.u32 {s}, {s}, {s};", .{ a.tm[7], a.ah[2], a.tm[6] });
                try bb.linef("shr.u32 {s}, {s}, 6;", .{ a.tm[7], a.tm[7] });
                try bb.linef("and.b32 {s}, {s}, 3;", .{ a.tm[7], a.tm[7] });
                try bb.linef("shl.b32 {s}, {s}, 4;", .{ a.tm[7], a.tm[7] });
                try bb.linef("or.b32 {s}, {s}, {s};", .{ mn, mn, a.tm[7] });
            }
            try bb.label(l_sd);
            try bb.linef("mov.b32 {{{s}, {s}}}, {s};", .{ a.h16[0], a.h16[1], a.ah[0] });
            try bb.linef("cvt.f32.f16 {s}, {s};", .{ a.fd, a.h16[0] });
            try bb.linef("cvt.f32.f16 {s}, {s};", .{ a.fdm, a.h16[1] });
            try wnoise.emitJitter(bb, a.nz, a.fd, a.rd_blk, a.rd_w, .d);
            try wnoise.emitJitter(bb, a.nz, a.fdm, a.rd_blk, a.rd_w, .dmin);
            jj = 0;
            while (jj < a.KS) : (jj += 1) {
                try bb.linef("cvt.rn.f32.u32 {s}, {s};", .{ a.fs[jj * 2], a.scr[jj] });
                try bb.linef("mul.f32 {s}, {s}, {s};", .{ a.fs[jj * 2], a.fs[jj * 2], a.fd });
                try bb.linef("cvt.rn.f32.u32 {s}, {s};", .{ a.fs[jj * 2 + 1], a.mnr[jj] });
                try bb.linef("mul.f32 {s}, {s}, {s};", .{ a.fs[jj * 2 + 1], a.fs[jj * 2 + 1], a.fdm });
            }
            try bb.linef("st.shared.v4.f32 [{s}], {{{s}, {s}, {s}, {s}}};", .{ a.r_ascd, a.fs[0], a.fs[1], a.fs[2], a.fs[3] });
            try bb.linef("st.shared.v4.f32 [{s}+16], {{{s}, {s}, {s}, {s}}};", .{ a.r_ascd, a.fs[4], a.fs[5], a.fs[6], a.fs[7] });
            if (a.BM == 64) try bb.label(l_ca_end);
        }
    }.emit;

    const Compute = struct {
        fn emit(bb: *ptx.Builder, a: anytype) !void {
            var ks: usize = 0;
            while (ks < a.KS) : (ks += 1) {
                var mi: usize = 0;
                while (mi < a.MT) : (mi += 1) {
                    const o = mi * 16 * a.ASTRIDE + (ks / 2) * 32;
                    try bb.linef("ld.shared.u32 {s}, [{s}+{d}];", .{ a.af[mi * 4 + 0], a.r_asl, o });
                    try bb.linef("ld.shared.u32 {s}, [{s}+{d}];", .{ a.af[mi * 4 + 1], a.r_asl, o + 8 * a.ASTRIDE });
                    try bb.linef("ld.shared.u32 {s}, [{s}+{d}];", .{ a.af[mi * 4 + 2], a.r_asl, o + 16 });
                    try bb.linef("ld.shared.u32 {s}, [{s}+{d}];", .{ a.af[mi * 4 + 3], a.r_asl, o + 8 * a.ASTRIDE + 16 });
                    for (0..4) |j| {
                        if (ks % 2 == 1) try bb.linef("shr.u32 {s}, {s}, 4;", .{ a.af[mi * 4 + j], a.af[mi * 4 + j] });
                        try bb.linef("and.b32 {s}, {s}, 0x0f0f0f0f;", .{ a.af[mi * 4 + j], a.af[mi * 4 + j] });
                    }
                    const so = mi * 16 * a.KS * 8 + ks * 8;
                    try bb.linef("ld.shared.v2.f32 {{{s}, {s}}}, [{s}+{d}];", .{ a.rsc[mi * 4 + 0], a.rsc[mi * 4 + 1], a.r_ascr, so });
                    try bb.linef("ld.shared.v2.f32 {{{s}, {s}}}, [{s}+{d}];", .{ a.rsc[mi * 4 + 2], a.rsc[mi * 4 + 3], a.r_ascr, so + 8 * a.KS * 8 });
                }
                var nj: usize = 0;
                while (nj < a.NT) : (nj += 1) {
                    const o = nj * 8 * a.BSTRIDE + ks * 32;
                    try bb.linef("ld.shared.u32 {s}, [{s}+{d}];", .{ a.bf[nj * 2 + 0], a.r_bsl, o });
                    try bb.linef("ld.shared.u32 {s}, [{s}+{d}];", .{ a.bf[nj * 2 + 1], a.r_bsl, o + 16 });
                }
                nj = 0;
                while (nj < a.NT) : (nj += 1) {
                    const co = nj * 8 * a.KS * 8 + ks * 8;
                    try bb.linef("ld.shared.v2.f32 {{{s}, {s}}}, [{s}+{d}];", .{ a.csc[0], a.csc[1], a.r_bscr, co });
                    try bb.linef("ld.shared.v2.f32 {{{s}, {s}}}, [{s}+{d}];", .{ a.csc[2], a.csc[3], a.r_bscr, co + a.KS * 8 });
                    mi = 0;
                    while (mi < a.MT) : (mi += 1) {
                        try bb.linef("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{{s},{s},{s},{s}}}, {{{s},{s},{s},{s}}}, {{{s},{s}}}, {{{s},{s},{s},{s}}};", .{
                            a.ct[0],          a.ct[1],          a.ct[2],          a.ct[3],
                            a.af[mi * 4 + 0], a.af[mi * 4 + 1], a.af[mi * 4 + 2], a.af[mi * 4 + 3],
                            a.bf[nj * 2 + 0], a.bf[nj * 2 + 1], a.zq[0],          a.zq[1],
                            a.zq[2],          a.zq[3],
                        });
                        const acc_a = a.acc[(mi * a.NT + nj) * 4 ..][0..4];
                        const rows2 = [_]usize{ 0, 0, 2, 2 };
                        const cols2 = [_]usize{ 0, 2, 0, 2 };
                        for (0..4) |ci| {
                            const dsc = a.rsc[mi * 4 + rows2[ci]];
                            const dm = a.rsc[mi * 4 + rows2[ci] + 1];
                            const da = a.csc[cols2[ci]];
                            try bb.linef("cvt.rn.f32.s32 {s}, {s};", .{ a.fs[0], a.ct[ci] });
                            try bb.linef("mul.f32 {s}, {s}, {s};", .{ a.fs[1], dsc, da });
                            try bb.linef("fma.rn.f32 {s}, {s}, {s}, {s};", .{ acc_a[ci], a.fs[1], a.fs[0], acc_a[ci] });
                            try bb.linef("mul.f32 {s}, {s}, {s};", .{ a.fs[1], dm, da });
                            try bb.linef("mul.f32 {s}, {s}, {s};", .{ a.fs[1], a.fs[1], a.csc[cols2[ci] + 1] });
                            try bb.linef("sub.f32 {s}, {s}, {s};", .{ acc_a[ci], acc_a[ci], a.fs[1] });
                        }
                    }
                }
            }
        }
    }.emit;

    // Split slab range.
    const r_nslab = try b.reg(.b32);
    try b.linef("shr.u32 {s}, {s}, 7;", .{ r_nslab, r_cols });
    try b.linef("mul.lo.u32 {s}, {s}, {s};", .{ tm[0], r_split, r_nslab });
    try b.linef("div.u32 {s}, {s}, {s};", .{ r_i, tm[0], r_splits });
    try b.linef("add.u32 {s}, {s}, 1;", .{ tm[1], r_split });
    try b.linef("mul.lo.u32 {s}, {s}, {s};", .{ tm[1], tm[1], r_nslab });
    try b.linef("div.u32 {s}, {s}, {s};", .{ r_end, tm[1], r_splits });

    // Prologue: slab r_i into buffer 0.
    try b.linef("mov.u32 {s}, {s};", .{ r_pf, r_i });
    try Prefetch(&b, A);
    try b.line("cp.async.wait_group 0;");
    try b.line("bar.sync 0;");
    try CommitA(&b, A);
    try b.line("bar.sync 0;");
    // Staging bases now point at buffer 1 for the next slab.
    try b.linef("add.u32 {s}, {s}, {d};", .{ r_bdst, r_bdst, BUF });
    try b.linef("add.u32 {s}, {s}, {d};", .{ r_bscd, r_bscd, BUF });
    try b.linef("mov.u32 {s}, 0;", .{r_par});

    const lp = try b.newLabel("slabp");
    try b.label(lp);
    try b.linef("add.u32 {s}, {s}, 1;", .{ tm[0], r_i });
    try b.linef("add.u32 {s}, {s}, -1;", .{ tm[1], r_end });
    try b.linef("min.u32 {s}, {s}, {s};", .{ r_pf, tm[0], tm[1] });
    try Prefetch(&b, A);
    try Compute(&b, A);
    try b.line("bar.sync 0;");
    try b.line("cp.async.wait_group 0;");
    try CommitA(&b, A);
    try b.line("bar.sync 0;");
    try b.linef("setp.eq.u32 {s}, {s}, 0;", .{ pr[4], r_par });
    // Compute bases move to the buffer just prefetched; staging bases swap back.
    const compute_bases = [_][]const u8{ r_bsl, r_bscr };
    for (compute_bases) |rb| {
        try b.linef("@{s} add.u32 {s}, {s}, {d};", .{ pr[4], rb, rb, BUF });
        try b.linef("@!{s} sub.u32 {s}, {s}, {d};", .{ pr[4], rb, rb, BUF });
    }
    const staging_bases = [_][]const u8{ r_bdst, r_bscd };
    for (staging_bases) |rb| {
        try b.linef("@{s} sub.u32 {s}, {s}, {d};", .{ pr[4], rb, rb, BUF });
        try b.linef("@!{s} add.u32 {s}, {s}, {d};", .{ pr[4], rb, rb, BUF });
    }
    try b.linef("xor.b32 {s}, {s}, 1;", .{ r_par, r_par });
    try b.linef("add.u32 {s}, {s}, 1;", .{ r_i, r_i });
    try b.linef("setp.lt.u32 {s}, {s}, {s};", .{ pr[1], r_i, r_end });
    try b.linef("@{s} bra {s};", .{ pr[1], lp });

    // Store.
    const r_crow = try b.reg(.b32);
    const r_ccol = try b.reg(.b32);
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_crow, r_wm, ROWW });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_crow, r_crow, r_row0 });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_crow, r_crow, r_gid });
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_ccol, r_wn, COLW });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_ccol, r_ccol, r_col0 });
    try b.linef("shl.b32 {s}, {s}, 1;", .{ tm[0], r_tf });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_ccol, r_ccol, tm[0] });
    var mi2: usize = 0;
    while (mi2 < MT) : (mi2 += 1) {
        var nj2: usize = 0;
        while (nj2 < NT) : (nj2 += 1) {
            const a = acc[(mi2 * NT + nj2) * 4 ..][0..4];
            const rowoff = [_]usize{ 0, 0, 8, 8 };
            const coloff = [_]usize{ 0, 1, 0, 1 };
            for (0..4) |ci| {
                try b.linef("add.u32 {s}, {s}, {d};", .{ tm[1], r_crow, mi2 * 16 + rowoff[ci] });
                try b.linef("add.u32 {s}, {s}, {d};", .{ tm[2], r_ccol, nj2 * 8 + coloff[ci] });
                try b.linef("mad.lo.u32 {s}, {s}, {s}, {s};", .{ tm[3], tm[2], r_rows, tm[1] });
                try b.linef("mul.wide.u32 {s}, {s}, 4;", .{ rdt[0], tm[3] });
                try b.linef("add.s64 {s}, {s}, {s};", .{ rdt[0], rd_y, rdt[0] });
                try b.linef("mul.f32 {s}, {s}, {s};", .{ fs[0], a[ci], f_scale });
                try b.linef("st.global.f32 [{s}], {s};", .{ rdt[0], fs[0] });
            }
        }
    }

    const shared_decl = ".extern .shared .align 16 .b8 smem[];";
    return b.build("mmq_pipe_q4_k_pipe", mmq_params_split, shared_decl);
}

/// shape. q8_0's stored values ARE the s8 the tensor cores want, so this is the only path
/// that reaches them without re-quantizing: `opI8GemmBlockQ` costs q8_0 84% more weight
/// error and `opMatmulQuant` spends the f16 tensor cores, 3.06x the int8 ones.
///
/// The one trap is alignment. A q8_0 block is 34 bytes, so a two-block slab starts at
/// `68*i`: the even block's qs land at +2 and the odd block's at +36, so the even one is
/// read as 9 u32 and funnelled two bytes with `prmt` and the odd one as 8 direct u32.
/// Both parities are compile-time constants, which is what keeps this branch-free.
///
/// It LOSES to the f16 route and is opt-in only (`--dit-gguf-gemm mmq`): on krea2's block
/// linears, 566 ms of GEMM per step against f16's 440 and cuBLASLt int8's 141. Staging is
/// 225 of that and cannot vectorize past u32, because the 34-byte block stride keeps the
/// qs off 16-byte boundaries; a one-time repack to planar qs plus a scale plane is the
/// only real lever. Even with staging free it is 342, because q4_k's nibble packing feeds
/// two substeps from one 32-byte A fragment where 8-bit weights need their own, doubling
/// the shared A-load traffic this kernel family is bound by. Kept for the repack lever,
/// and because a card with a worse f16:int8 ratio would flip the comparison.
///
/// Requires cols % 256 == 0, rows % 128 == 0, and `n` padded to a multiple of 128 with
/// the padding zero-filled (see `opMatmulQuantMmqPipe`). Entry `mmq_pipe_q8_0`.
pub fn buildMmqPipeQ8_0(alloc: std.mem.Allocator) ![:0]u8 {
    const BM = 128;
    const BN = 128;
    const kstep = 64;
    const KS = kstep / 32; // 32-k substeps == q8_0 blocks per slab
    const MT = 4;
    const NT = 8;
    const BLK = 34; // q8_0 block: f16 d + 32 s8
    const SLAB_B = KS * BLK; // weight bytes per row per slab
    // Rows padded 16 bytes, for the reason `buildMmqPipeQ4K`'s ASTRIDE is: the eight
    // lanes of a `gid` group read eight different rows at one column, so the bank each
    // hits is (row_words * gid) mod 32, and a power-of-two stride collapses them onto a
    // few banks. A is now the full `kstep` bytes (raw s8, not two k per byte), so both
    // strides are the same 20 words, where q4_k's A was 12.
    const ASTRIDE = kstep + 16;
    const BSTRIDE = kstep + 16;
    const ATILE = BM * ASTRIDE;
    const BTILE = BN * BSTRIDE;
    const ASC = BM * KS * 4; // one f32 d per row per substep (no min term)
    const BSC = BN * KS * 4; // one f32 da per col per substep (no sums)
    const B_OFF = ATILE;
    const ASC_OFF = ATILE + BTILE;
    const BSC_OFF = ASC_OFF + ASC;
    const SH = BSC_OFF + BSC;

    var b = ptx.Builder.init(alloc);
    defer b.deinit();

    const acc = try b.regs(.f32, MT * NT * 4);
    const af = try b.regs(.b32, MT * 4);
    const bf = try b.regs(.b32, NT * 2);
    const ct = try b.regs(.b32, 4); // mma destination (C operand is the zero quad)
    const zq = try b.regs(.b32, 4); // permanently zero
    const rsc = try b.regs(.f32, MT * 2); // per-mi: d for rows gid and gid+8
    const csc = try b.regs(.f32, 2); // per-nj: da for cols tf*2 and tf*2+1

    const rd_w = try b.reg(.b64);
    const rd_x = try b.reg(.b64);
    const rd_y = try b.reg(.b64);
    const r_rows = try b.reg(.b32);
    const r_cols = try b.reg(.b32);
    const r_n = try b.reg(.b32);
    const f_scale = try b.reg(.f32);
    try b.linef("ld.param.u64 {s}, [p_w];", .{rd_w});
    try b.linef("ld.param.u64 {s}, [p_x];", .{rd_x});
    try b.linef("ld.param.u64 {s}, [p_y];", .{rd_y});
    try b.linef("ld.param.u32 {s}, [p_rows];", .{r_rows});
    try b.linef("ld.param.u32 {s}, [p_cols];", .{r_cols});
    try b.linef("ld.param.u32 {s}, [p_n];", .{r_n});
    try b.linef("ld.param.f32 {s}, [p_scale];", .{f_scale});
    const nz = try wnoise.Scratch.init(&b, "p_nsig", "p_nseq");
    try b.linef("cvta.to.global.u64 {s}, {s};", .{ rd_w, rd_w });
    try b.linef("cvta.to.global.u64 {s}, {s};", .{ rd_x, rd_x });
    try b.linef("cvta.to.global.u64 {s}, {s};", .{ rd_y, rd_y });

    const r_t = try b.reg(.b32);
    const r_lane = try b.reg(.b32);
    const r_warp = try b.reg(.b32);
    const r_wm = try b.reg(.b32);
    const r_wn = try b.reg(.b32);
    const r_gid = try b.reg(.b32);
    const r_tf = try b.reg(.b32);
    const r_row0 = try b.reg(.b32);
    const r_col0 = try b.reg(.b32);
    const r_smem = try b.reg(.b32);
    const r_nblk = try b.reg(.b32);
    const r_rb = try b.reg(.b32);
    const r_bpt = try b.reg(.b32);
    const tm = try b.regs(.b32, 8);
    const rdt = try b.regs(.b64, 4);

    try b.linef("mov.u32 {s}, smem;", .{r_smem});
    try b.linef("mov.u32 {s}, %tid.x;", .{r_t});
    try b.linef("and.b32 {s}, {s}, 31;", .{ r_lane, r_t });
    try b.linef("shr.u32 {s}, {s}, 5;", .{ r_warp, r_t });
    try b.linef("and.b32 {s}, {s}, 1;", .{ r_wm, r_warp });
    try b.linef("shr.u32 {s}, {s}, 1;", .{ r_wn, r_warp });
    try b.linef("shr.u32 {s}, {s}, 2;", .{ r_gid, r_lane });
    try b.linef("and.b32 {s}, {s}, 3;", .{ r_tf, r_lane });
    try b.linef("mov.u32 {s}, %ctaid.y;", .{r_row0});
    try b.linef("shl.b32 {s}, {s}, 7;", .{ r_row0, r_row0 });
    try b.linef("mov.u32 {s}, %ctaid.x;", .{r_col0});
    try b.linef("shl.b32 {s}, {s}, 7;", .{ r_col0, r_col0 });
    try b.linef("shr.u32 {s}, {s}, 5;", .{ r_nblk, r_cols }); // q8_0 blocks per row
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_rb, r_nblk, BLK });
    try b.linef("mov.u32 {s}, {s};", .{ r_bpt, r_nblk }); // == q8_1 blocks per token

    // Activation qs region. No sums region: q8_0 needs no min term.
    const rd_qs = try b.reg(.b64);
    try b.linef("mul.lo.u32 {s}, {s}, {s};", .{ tm[0], r_n, r_bpt });
    try b.linef("mul.wide.u32 {s}, {s}, 4;", .{ rd_qs, tm[0] });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd_qs, rd_x, rd_qs });

    // Staging identities: one thread per A row and per B column (BM=BN=128=nthreads).
    const rd_wrow = try b.reg(.b64);
    const rd_bcol = try b.reg(.b64);
    const r_gcol = try b.reg(.b32);
    try b.linef("add.u32 {s}, {s}, {s};", .{ tm[0], r_row0, r_t });
    try b.linef("mul.wide.u32 {s}, {s}, {s};", .{ rd_wrow, tm[0], r_rb });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd_wrow, rd_w, rd_wrow });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_gcol, r_col0, r_t });
    try b.linef("mul.wide.u32 {s}, {s}, {s};", .{ rd_bcol, r_gcol, r_cols });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd_bcol, rd_qs, rd_bcol });

    // Shared destinations for this thread's staged row/column.
    const r_adst = try b.reg(.b32);
    const r_bdst = try b.reg(.b32);
    const r_ascd = try b.reg(.b32);
    const r_bscd = try b.reg(.b32);
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_adst, r_t, ASTRIDE });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_adst, r_adst, r_smem });
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_bdst, r_t, BSTRIDE });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_bdst, r_bdst, r_smem });
    try b.linef("add.u32 {s}, {s}, {d};", .{ r_bdst, r_bdst, B_OFF });
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_ascd, r_t, KS * 4 });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_ascd, r_ascd, r_smem });
    try b.linef("add.u32 {s}, {s}, {d};", .{ r_ascd, r_ascd, ASC_OFF });
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_bscd, r_t, KS * 4 });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_bscd, r_bscd, r_smem });
    try b.linef("add.u32 {s}, {s}, {d};", .{ r_bscd, r_bscd, BSC_OFF });

    // Fragment-load bases (the pipe's use_ldmatrix=false layout).
    const r_asl = try b.reg(.b32);
    const r_bsl = try b.reg(.b32);
    try b.linef("shl.b32 {s}, {s}, 6;", .{ tm[0], r_wm });
    try b.linef("add.u32 {s}, {s}, {s};", .{ tm[0], tm[0], r_gid });
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_asl, tm[0], ASTRIDE });
    try b.linef("shl.b32 {s}, {s}, 2;", .{ tm[1], r_tf });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_asl, r_asl, tm[1] });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_asl, r_asl, r_smem });
    try b.linef("shl.b32 {s}, {s}, 6;", .{ tm[0], r_wn });
    try b.linef("add.u32 {s}, {s}, {s};", .{ tm[0], tm[0], r_gid });
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_bsl, tm[0], BSTRIDE });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_bsl, r_bsl, tm[1] });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_bsl, r_bsl, r_smem });
    try b.linef("add.u32 {s}, {s}, {d};", .{ r_bsl, r_bsl, B_OFF });

    // Scale-read bases: row (wm*64 + mi*16 + gid), col (wn*64 + nj*8 + tf*2).
    const r_ascr = try b.reg(.b32);
    const r_bscr = try b.reg(.b32);
    try b.linef("shl.b32 {s}, {s}, 6;", .{ tm[0], r_wm });
    try b.linef("add.u32 {s}, {s}, {s};", .{ tm[0], tm[0], r_gid });
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_ascr, tm[0], KS * 4 });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_ascr, r_ascr, r_smem });
    try b.linef("add.u32 {s}, {s}, {d};", .{ r_ascr, r_ascr, ASC_OFF });
    try b.linef("shl.b32 {s}, {s}, 6;", .{ tm[0], r_wn });
    try b.linef("shl.b32 {s}, {s}, 1;", .{ tm[1], r_tf });
    try b.linef("add.u32 {s}, {s}, {s};", .{ tm[0], tm[0], tm[1] });
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_bscr, tm[0], KS * 4 });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_bscr, r_bscr, r_smem });
    try b.linef("add.u32 {s}, {s}, {d};", .{ r_bscr, r_bscr, BSC_OFF });

    for (acc) |r| try b.linef("mov.f32 {s}, 0f00000000;", .{r});
    for (zq) |r| try b.linef("mov.u32 {s}, 0;", .{r});

    // ---- slab loop --------------------------------------------------------
    const r_i = try b.reg(.b32);
    const r_nslab = try b.reg(.b32);
    const pr = try b.regs(.pred, 2);
    const lp = try b.newLabel("slab");
    try b.linef("shr.u32 {s}, {s}, {d};", .{ r_nslab, r_cols, std.math.log2_int(usize, kstep) });
    try b.linef("mov.u32 {s}, 0;", .{r_i});
    try b.label(lp);

    // -- stage A: this thread's row of raw s8, plus one f32 d per substep -----
    //
    // Not `cp.async`: the two blocks' qs are separated by the odd block's f16 d, so a
    // slab's 64 payload bytes are not a contiguous run, and the even block's qs are
    // 2 mod 4 anyway. See the alignment note in the block comment above.
    //
    // All 17 loads issue before the first shared store, for the reason
    // `buildMmqPipeQ4K`'s stage B holds its whole tile: interleaving load/store makes
    // the second load wait on the first store's register, serializing two ~500-cycle
    // global latencies that should overlap.
    // A/B isolation only: skip A's global->shared staging, leaving whatever the tile
    // held. Output is garbage; the point is to time the staging against the compute.
    const nostage = envSet("TP_MMQ8_NOSTAGE");
    const awr = try b.regs(.b32, 9); // even block: block start, 9 words = bytes 0..35
    const aqo = try b.regs(.b32, 8); // odd block: qs, already 4-byte aligned
    const bstg = try b.regs(.b32, kstep / 4);
    const h16 = try b.regs(.b16, 3);
    const fs = try b.regs(.f32, 4);
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ tm[0], r_i, SLAB_B });
    try b.linef("cvt.u64.u32 {s}, {s};", .{ rdt[0], tm[0] });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rdt[1], rd_wrow, rdt[0] });
    if (!nostage) for (0..9) |j| try b.linef("ld.global.u32 {s}, [{s}+{d}];", .{ awr[j], rdt[1], j * 4 });
    try b.linef("ld.global.u16 {s}, [{s}+{d}];", .{ h16[1], rdt[1], BLK });
    if (!nostage) for (0..8) |j| try b.linef("ld.global.u32 {s}, [{s}+{d}];", .{ aqo[j], rdt[1], BLK + 2 + j * 4 });
    // The even block's d is the low half of word 0; its 32 qs start two bytes in, so
    // each output word is a two-byte funnel of consecutive input words. Written back
    // over `awr` in ascending order, which is safe: out[j] consumes awr[j] and
    // awr[j+1], and awr[j+1] is not overwritten until the next step.
    try b.linef("mov.b32 {{{s}, {s}}}, {s};", .{ h16[0], h16[2], awr[0] });
    if (!nostage) for (0..8) |j| try b.linef("prmt.b32 {s}, {s}, {s}, 0x5432;", .{ awr[j], awr[j], awr[j + 1] });
    if (!nostage) for (0..2) |v| try b.linef("st.shared.v4.u32 [{s}+{d}], {{{s}, {s}, {s}, {s}}};", .{ r_adst, v * 16, awr[v * 4], awr[v * 4 + 1], awr[v * 4 + 2], awr[v * 4 + 3] });
    if (!nostage) for (0..2) |v| try b.linef("st.shared.v4.u32 [{s}+{d}], {{{s}, {s}, {s}, {s}}};", .{ r_adst, 32 + v * 16, aqo[v * 4], aqo[v * 4 + 1], aqo[v * 4 + 2], aqo[v * 4 + 3] });
    try b.linef("cvt.f32.f16 {s}, {s};", .{ fs[0], h16[0] });
    try b.linef("cvt.f32.f16 {s}, {s};", .{ fs[1], h16[1] });
    // A slab is TWO blocks, so the odd one's draw keys on its own base.
    try wnoise.emitJitter(&b, nz, fs[0], rdt[1], rd_w, .d);
    try b.linef("add.s64 {s}, {s}, {d};", .{ rdt[2], rdt[1], BLK });
    try wnoise.emitJitter(&b, nz, fs[1], rdt[2], rd_w, .d);
    try b.linef("st.shared.v2.f32 [{s}], {{{s}, {s}}};", .{ r_ascd, fs[0], fs[1] });

    // -- stage B: activation int8 (already in the right layout) + its scales --
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ tm[0], r_i, kstep });
    try b.linef("cvt.u64.u32 {s}, {s};", .{ rdt[0], tm[0] });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rdt[1], rd_bcol, rdt[0] });
    for (0..kstep / 16) |q4| try b.linef("ld.global.v4.u32 {{{s}, {s}, {s}, {s}}}, [{s}+{d}];", .{ bstg[q4 * 4], bstg[q4 * 4 + 1], bstg[q4 * 4 + 2], bstg[q4 * 4 + 3], rdt[1], q4 * 16 });
    for (0..kstep / 16) |q4| try b.linef("st.shared.v4.u32 [{s}+{d}], {{{s}, {s}, {s}, {s}}};", .{ r_bdst, q4 * 16, bstg[q4 * 4], bstg[q4 * 4 + 1], bstg[q4 * 4 + 2], bstg[q4 * 4 + 3] });
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ tm[0], r_i, KS });
    try b.linef("mad.lo.u32 {s}, {s}, {s}, {s};", .{ tm[1], r_gcol, r_bpt, tm[0] });
    try b.linef("mul.wide.u32 {s}, {s}, 4;", .{ rdt[0], tm[1] });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rdt[1], rd_x, rdt[0] });
    try b.linef("ld.global.v2.f32 {{{s}, {s}}}, [{s}];", .{ fs[2], fs[3], rdt[1] });
    try b.linef("st.shared.v2.f32 [{s}], {{{s}, {s}}};", .{ r_bscd, fs[2], fs[3] });

    try b.line("bar.sync 0;");

    // ---- compute: KS substeps of MT x NT mmas, folding scales each substep --
    var ks: usize = 0;
    while (ks < KS) : (ks += 1) {
        var mi: usize = 0;
        while (mi < MT) : (mi += 1) {
            // Raw s8: substep `ks` owns its own 32 bytes and the words go into the mma
            // untouched, where q4_k masks a nibble half out of a shared 32-byte group.
            const o = mi * 16 * ASTRIDE + ks * 32;
            try b.linef("ld.shared.u32 {s}, [{s}+{d}];", .{ af[mi * 4 + 0], r_asl, o });
            try b.linef("ld.shared.u32 {s}, [{s}+{d}];", .{ af[mi * 4 + 1], r_asl, o + 8 * ASTRIDE });
            try b.linef("ld.shared.u32 {s}, [{s}+{d}];", .{ af[mi * 4 + 2], r_asl, o + 16 });
            try b.linef("ld.shared.u32 {s}, [{s}+{d}];", .{ af[mi * 4 + 3], r_asl, o + 8 * ASTRIDE + 16 });
            const so = mi * 16 * KS * 4 + ks * 4;
            try b.linef("ld.shared.f32 {s}, [{s}+{d}];", .{ rsc[mi * 2 + 0], r_ascr, so });
            try b.linef("ld.shared.f32 {s}, [{s}+{d}];", .{ rsc[mi * 2 + 1], r_ascr, so + 8 * KS * 4 });
        }
        var nj: usize = 0;
        while (nj < NT) : (nj += 1) {
            const o = nj * 8 * BSTRIDE + ks * 32;
            try b.linef("ld.shared.u32 {s}, [{s}+{d}];", .{ bf[nj * 2 + 0], r_bsl, o });
            try b.linef("ld.shared.u32 {s}, [{s}+{d}];", .{ bf[nj * 2 + 1], r_bsl, o + 16 });
        }
        nj = 0;
        while (nj < NT) : (nj += 1) {
            const co = nj * 8 * KS * 4 + ks * 4;
            try b.linef("ld.shared.f32 {s}, [{s}+{d}];", .{ csc[0], r_bscr, co });
            try b.linef("ld.shared.f32 {s}, [{s}+{d}];", .{ csc[1], r_bscr, co + KS * 4 });
            mi = 0;
            while (mi < MT) : (mi += 1) {
                try b.linef("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{{s},{s},{s},{s}}}, {{{s},{s},{s},{s}}}, {{{s},{s}}}, {{{s},{s},{s},{s}}};", .{
                    ct[0],          ct[1],          ct[2],          ct[3],
                    af[mi * 4 + 0], af[mi * 4 + 1], af[mi * 4 + 2], af[mi * 4 + 3],
                    bf[nj * 2 + 0], bf[nj * 2 + 1], zq[0],          zq[1],
                    zq[2],          zq[3],
                });
                // c0=(row gid,col tf*2) c1=(gid,tf*2+1) c2=(gid+8,tf*2) c3=(gid+8,+1)
                const a = acc[(mi * NT + nj) * 4 ..][0..4];
                const rows2 = [_]usize{ 0, 0, 1, 1 };
                const cols2 = [_]usize{ 0, 1, 0, 1 };
                for (0..4) |ci| {
                    try b.linef("cvt.rn.f32.s32 {s}, {s};", .{ fs[0], ct[ci] });
                    try b.linef("mul.f32 {s}, {s}, {s};", .{ fs[1], rsc[mi * 2 + rows2[ci]], csc[cols2[ci]] });
                    try b.linef("fma.rn.f32 {s}, {s}, {s}, {s};", .{ a[ci], fs[1], fs[0], a[ci] });
                }
            }
        }
    }
    try b.line("bar.sync 0;");
    try b.linef("add.u32 {s}, {s}, 1;", .{ r_i, r_i });
    try b.linef("setp.lt.u32 {s}, {s}, {s};", .{ pr[0], r_i, r_nslab });
    try b.linef("@{s} bra {s};", .{ pr[0], lp });

    // ---- store: y[col*rows + row] -----------------------------------------
    const r_crow = try b.reg(.b32);
    const r_ccol = try b.reg(.b32);
    try b.linef("shl.b32 {s}, {s}, 6;", .{ r_crow, r_wm });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_crow, r_crow, r_row0 });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_crow, r_crow, r_gid });
    try b.linef("shl.b32 {s}, {s}, 6;", .{ r_ccol, r_wn });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_ccol, r_ccol, r_col0 });
    try b.linef("shl.b32 {s}, {s}, 1;", .{ tm[0], r_tf });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_ccol, r_ccol, tm[0] });
    var mi2: usize = 0;
    while (mi2 < MT) : (mi2 += 1) {
        var nj2: usize = 0;
        while (nj2 < NT) : (nj2 += 1) {
            const a = acc[(mi2 * NT + nj2) * 4 ..][0..4];
            const rowoff = [_]usize{ 0, 0, 8, 8 };
            const coloff = [_]usize{ 0, 1, 0, 1 };
            for (0..4) |ci| {
                try b.linef("add.u32 {s}, {s}, {d};", .{ tm[1], r_crow, mi2 * 16 + rowoff[ci] });
                try b.linef("add.u32 {s}, {s}, {d};", .{ tm[2], r_ccol, nj2 * 8 + coloff[ci] });
                try b.linef("mad.lo.u32 {s}, {s}, {s}, {s};", .{ tm[3], tm[2], r_rows, tm[1] });
                try b.linef("mul.wide.u32 {s}, {s}, 4;", .{ rdt[0], tm[3] });
                try b.linef("add.s64 {s}, {s}, {s};", .{ rdt[0], rd_y, rdt[0] });
                try b.linef("mul.f32 {s}, {s}, {s};", .{ fs[0], a[ci], f_scale });
                try b.linef("st.global.f32 [{s}], {s};", .{ rdt[0], fs[0] });
            }
        }
    }

    const shared_decl = try alloc.print(".shared .align 16 .b8 smem[{d}];", .{SH});
    defer alloc.free(shared_decl);
    return b.build(
        "mmq_pipe_q8_0",
        mmq_params,
        shared_decl,
    );
}

/// q6_k MMQ, the pipe-tiled twin of `buildMmqPipeQ4K`. Same 128x128 / 2x2-warp /
/// MT=4 / NT=8 shape and the same "decode the weight tile once into shared"
/// idea; three things differ, all forced by the format:
///
///   1. q6_k's scale changes every 16 elements, not 32, so the mma is
///      `m16n8k16` (one per sub-block) instead of `m16n8k32`. Same MACs per k,
///      twice the instructions, but no wasted lanes, which zero-padding a
///      k32 mma to cover one 16-element scale would cost.
///   2. `v = d*sc*(q-32)` has NO min term, so there is no sum(qa) to carry and
///      the fold is just `acc += d*sc*da*c`. The -32 is folded into the staged
///      weight instead (SWAR byte subtract, see below), which keeps the mma
///      operand a plain s8 in [-32,31].
///   3. The 210-byte block is only 2-BYTE aligned (210 = 2 mod 4, and the row
///      stride nsb*210 inherits that), so the weight bytes come in as u16 pairs
///      assembled into u32, the same dance `gemv_q6_k_q8n` does. q4_k's 144-byte
///      block is 16-aligned and could use v4.u32.
///
/// Element mapping, checked against ggml's `dequantize_row_q6_K`: for slab
/// `i_local` (0..3) of a super-block, with h = i_local>>1 and parity = i_local&1,
/// element e (0..63) of the slab reads ql[h*64 + e] (low nibble when parity==0,
/// high when 1), qh[h*32 + (e&31)] shifted right by 4*parity + 2*(e>>5), and uses
/// scale index i_local*4 + s for substep s = e>>4. The natural element order lines
/// up with the activation layout, so no k-permutation is needed.
///
/// Requires cols % 256 == 0 and rows % 128 == 0; `n` padded to 128 by the caller.
/// Entry `mmq_pipe_q6_k`.
pub fn buildMmqPipeQ6K(alloc: std.mem.Allocator, tile_j: usize, bm: usize) ![:0]u8 {
    std.debug.assert(tile_j == 96 or tile_j == 128);
    std.debug.assert(bm == 64 or bm == 128);
    return buildMmqPipeQ6KMode(alloc, false, tile_j, bm, false);
}

pub fn buildMmqPipeQ6KW8(alloc: std.mem.Allocator, tile_j: usize, bm: usize) ![:0]u8 {
    std.debug.assert(tile_j == 96 or tile_j == 128);
    std.debug.assert(bm == 64 or bm == 128);
    return buildMmqPipeQ6KMode(alloc, false, tile_j, bm, true);
}

pub fn buildMmqPipeQ6KExperts(alloc: std.mem.Allocator) ![:0]u8 {
    return buildMmqPipeQ6KMode(alloc, true, 128, 128, false);
}

fn buildMmqPipeQ6KMode(alloc: std.mem.Allocator, comptime experts: bool, tile_j: usize, bm: usize, comptime w8: bool) ![:0]u8 {
    const BM = bm;
    const MW = 2;
    const NW = if (experts) 2 else if (w8) 4 else 2;
    const BN = if (experts) 32 else tile_j;
    const kstep = 128;
    const KS = kstep / 16; // 8 substeps == q6_k sub-blocks per slab
    const MT = BM / (MW * 16);
    const NT = BN / (NW * 8);
    const COLW = NT * 8;
    const ROWW = MT * 16;
    // Row strides padded by 16 bytes: a 128-byte stride lands every row on
    // the same bank set, which makes the ldmatrix/fragment loads conflict.
    const ASTRIDE = kstep + 16;
    const BSTRIDE = kstep + 16;
    const ATILE = BM * ASTRIDE;
    const BTILE = BN * BSTRIDE;
    const ASC = BM * KS * 4; // d*sc f32 per row per substep
    const BSC = BN * KS * 4; // da f32 per col per substep
    const B_OFF = ATILE;
    const ASC_OFF = ATILE + BTILE;
    const BSC_OFF = ASC_OFF + ASC;
    const SH = BSC_OFF + BSC;

    var b = ptx.Builder.init(alloc);
    defer b.deinit();
    if (w8) b.tuning = ".maxntid 256, 1, 1\n.minnctapersm 2";

    const acc = try b.regs(.f32, MT * NT * 4);
    const af = try b.regs(.b32, MT * 2);
    const bfr = try b.regs(.b32, NT);
    const ct = try b.regs(.b32, 4);
    const zq = try b.regs(.b32, 4);
    const rsc = try b.regs(.f32, MT * 2);
    const csc = try b.regs(.f32, 2);

    const rd_w = try b.reg(.b64);
    const rd_x = try b.reg(.b64);
    const rd_y = try b.reg(.b64);
    const rd_groups = try b.reg(.b64);
    const r_rows = try b.reg(.b32);
    const r_cols = try b.reg(.b32);
    const r_n = try b.reg(.b32);
    const f_scale = try b.reg(.f32);
    try b.linef("ld.param.u64 {s}, [p_w];", .{rd_w});
    try b.linef("ld.param.u64 {s}, [p_x];", .{rd_x});
    try b.linef("ld.param.u64 {s}, [p_y];", .{rd_y});
    if (experts) try b.linef("ld.param.u64 {s}, [p_groups];", .{rd_groups});
    try b.linef("ld.param.u32 {s}, [p_rows];", .{r_rows});
    try b.linef("ld.param.u32 {s}, [p_cols];", .{r_cols});
    try b.linef("ld.param.u32 {s}, [p_n];", .{r_n});
    try b.linef("ld.param.f32 {s}, [p_scale];", .{f_scale});
    const nz = try wnoise.Scratch.init(&b, "p_nsig", "p_nseq");
    try b.linef("cvta.to.global.u64 {s}, {s};", .{ rd_w, rd_w });
    try b.linef("cvta.to.global.u64 {s}, {s};", .{ rd_x, rd_x });
    try b.linef("cvta.to.global.u64 {s}, {s};", .{ rd_y, rd_y });
    if (experts) try b.linef("cvta.to.global.u64 {s}, {s};", .{ rd_groups, rd_groups });

    const r_t = try b.reg(.b32);
    const r_lane = try b.reg(.b32);
    const r_warp = try b.reg(.b32);
    const r_wm = try b.reg(.b32);
    const r_wn = try b.reg(.b32);
    const r_gid = try b.reg(.b32);
    const r_tf = try b.reg(.b32);
    const r_row0 = try b.reg(.b32);
    const r_col0 = try b.reg(.b32);
    const r_smem = try b.reg(.b32);
    const r_nsb = try b.reg(.b32);
    const r_rb = try b.reg(.b32);
    const r_bpt = try b.reg(.b32);
    const tm = try b.regs(.b32, 8);
    const rdt = try b.regs(.b64, 4);

    try b.linef("mov.u32 {s}, smem;", .{r_smem});
    try b.linef("mov.u32 {s}, %tid.x;", .{r_t});
    try b.linef("and.b32 {s}, {s}, 31;", .{ r_lane, r_t });
    try b.linef("shr.u32 {s}, {s}, 5;", .{ r_warp, r_t });
    try b.linef("and.b32 {s}, {s}, {d};", .{ r_wm, r_warp, MW - 1 });
    try b.linef("shr.u32 {s}, {s}, {d};", .{ r_wn, r_warp, std.math.log2_int(usize, MW) });
    try b.linef("shr.u32 {s}, {s}, 2;", .{ r_gid, r_lane });
    try b.linef("and.b32 {s}, {s}, 3;", .{ r_tf, r_lane });
    try b.linef("mov.u32 {s}, %ctaid.y;", .{r_row0});
    try b.linef("shl.b32 {s}, {s}, {d};", .{ r_row0, r_row0, std.math.log2_int(usize, BM) });
    if (!experts) {
        try b.linef("mov.u32 {s}, %ctaid.x;", .{r_col0});
        try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_col0, r_col0, BN });
    }
    try b.linef("shr.u32 {s}, {s}, 8;", .{ r_nsb, r_cols });
    try b.linef("mul.lo.u32 {s}, {s}, 210;", .{ r_rb, r_nsb });
    if (experts) {
        try b.linef("mov.u32 {s}, %ctaid.x;", .{tm[0]});
        try b.linef("mul.wide.u32 {s}, {s}, 4;", .{ rdt[0], tm[0] });
        try b.linef("add.s64 {s}, {s}, {s};", .{ rdt[0], rd_groups, rdt[0] });
        try b.linef("ld.global.u32 {s}, [{s}];", .{ tm[0], rdt[0] });
        try b.linef("shr.u32 {s}, {s}, 12;", .{ r_col0, tm[0] });
        try b.linef("and.b32 {s}, {s}, 0xff;", .{ tm[0], tm[0] });
        try b.linef("mul.lo.u32 {s}, {s}, {s};", .{ tm[1], r_rows, r_rb });
        try b.linef("mul.wide.u32 {s}, {s}, {s};", .{ rdt[0], tm[0], tm[1] });
        try b.linef("add.s64 {s}, {s}, {s};", .{ rd_w, rd_w, rdt[0] });
    }
    try b.linef("shr.u32 {s}, {s}, 5;", .{ r_bpt, r_cols });

    const rd_qs = try b.reg(.b64);
    try b.linef("mul.lo.u32 {s}, {s}, {s};", .{ tm[0], r_n, r_bpt });
    try b.linef("mul.wide.u32 {s}, {s}, 4;", .{ rd_qs, tm[0] });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd_qs, rd_x, rd_qs });

    // Threads 64..127 own A rows 0..63 when BM=64; otherwise thread t owns row t.
    const r_arow = try b.reg(.b32);
    if (BM == 64) {
        try b.linef("and.b32 {s}, {s}, {d};", .{ r_arow, r_t, BM - 1 });
    } else {
        try b.linef("mov.u32 {s}, {s};", .{ r_arow, r_t });
    }

    const rd_wrow = try b.reg(.b64);
    const rd_bcol = try b.reg(.b64);
    const r_gcol = try b.reg(.b32);
    try b.linef("add.u32 {s}, {s}, {s};", .{ tm[0], r_row0, r_arow });
    try b.linef("mul.wide.u32 {s}, {s}, {s};", .{ rd_wrow, tm[0], r_rb });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd_wrow, rd_w, rd_wrow });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_gcol, r_col0, r_t });
    try b.linef("mul.wide.u32 {s}, {s}, {s};", .{ rd_bcol, r_gcol, r_cols });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd_bcol, rd_qs, rd_bcol });

    const r_adst = try b.reg(.b32);
    const r_bdst = try b.reg(.b32);
    const r_ascd = try b.reg(.b32);
    const r_bscd = try b.reg(.b32);
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_adst, r_arow, ASTRIDE });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_adst, r_adst, r_smem });
    if (BM == 64) {
        // B staging owns the first 64 threads, each loading 8-column-spaced
        // 16-byte chunks: col0 = t>>3, seg = t&7.
        try b.linef("shr.u32 {s}, {s}, 3;", .{ tm[0], r_t });
        try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_bdst, tm[0], BSTRIDE });
        try b.linef("add.u32 {s}, {s}, {s};", .{ r_bdst, r_bdst, r_smem });
        try b.linef("add.u32 {s}, {s}, {d};", .{ r_bdst, r_bdst, B_OFF });
        try b.linef("and.b32 {s}, {s}, 7;", .{ tm[1], r_t });
        try b.linef("shl.b32 {s}, {s}, 4;", .{ tm[1], tm[1] });
        try b.linef("add.u32 {s}, {s}, {s};", .{ r_bdst, r_bdst, tm[1] });
    } else {
        try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_bdst, r_t, BSTRIDE });
        try b.linef("add.u32 {s}, {s}, {s};", .{ r_bdst, r_bdst, r_smem });
        try b.linef("add.u32 {s}, {s}, {d};", .{ r_bdst, r_bdst, B_OFF });
    }
    // Pair layout for A scales: for lane (gid, mi, warp row group) the two
    // rows gid and gid+8 of a substep sit adjacent, so the compute loop reads
    // both scales with one v2 load.
    if (!experts) {
        try b.linef("shr.u32 {s}, {s}, {d};", .{ tm[0], r_arow, std.math.log2_int(usize, ROWW) }); // wm
        try b.linef("shr.u32 {s}, {s}, 4;", .{ tm[2], r_arow });
        try b.linef("and.b32 {s}, {s}, {d};", .{ tm[2], tm[2], MT - 1 }); // mi
        try b.linef("and.b32 {s}, {s}, 7;", .{ tm[3], r_arow }); // gid
        try b.linef("shr.u32 {s}, {s}, 3;", .{ tm[4], r_arow });
        try b.linef("and.b32 {s}, {s}, 1;", .{ tm[4], tm[4] }); // hi
        try b.linef("mad.lo.u32 {s}, {s}, {d}, {s};", .{ tm[0], tm[0], MT, tm[2] });
        try b.linef("mad.lo.u32 {s}, {s}, 8, {s};", .{ tm[0], tm[0], tm[3] });
        try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_ascd, tm[0], KS * 8 });
        try b.linef("add.u32 {s}, {s}, {s};", .{ r_ascd, r_ascd, r_smem });
        try b.linef("add.u32 {s}, {s}, {d};", .{ r_ascd, r_ascd, ASC_OFF });
        try b.linef("shl.b32 {s}, {s}, 2;", .{ tm[4], tm[4] });
        try b.linef("add.u32 {s}, {s}, {s};", .{ r_ascd, r_ascd, tm[4] });
    } else {
        try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_ascd, r_t, KS * 4 });
        try b.linef("add.u32 {s}, {s}, {s};", .{ r_ascd, r_ascd, r_smem });
        try b.linef("add.u32 {s}, {s}, {d};", .{ r_ascd, r_ascd, ASC_OFF });
    }
    try b.linef("mul.lo.u32 {s}, {s}, 4;", .{ r_bscd, r_t });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_bscd, r_bscd, r_smem });
    try b.linef("add.u32 {s}, {s}, {d};", .{ r_bscd, r_bscd, BSC_OFF });

    // ldmatrix lane bases: A (x2) row = wm*ROWW + (lane&15); B (x4) token
    // column = wn*COLW + lane, and the x2 remainder masks the lane to 15.
    const r_ld = try b.reg(.b32);
    const r_bst = try b.reg(.b32);
    const r_asl = try b.reg(.b32);
    const r_bsl = try b.reg(.b32);
    try b.linef("and.b32 {s}, {s}, 15;", .{ tm[1], r_lane });
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ tm[0], r_wm, ROWW });
    try b.linef("add.u32 {s}, {s}, {s};", .{ tm[0], tm[0], tm[1] });
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_asl, tm[0], ASTRIDE });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_asl, r_asl, r_smem });
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ tm[0], r_wn, COLW });
    try b.linef("add.u32 {s}, {s}, {s};", .{ tm[0], tm[0], r_lane });
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_bsl, tm[0], BSTRIDE });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_bsl, r_bsl, r_smem });
    try b.linef("add.u32 {s}, {s}, {d};", .{ r_bsl, r_bsl, B_OFF });
    const r_bsl2 = if (NT % 4 == 2) try b.reg(.b32) else "";
    if (NT % 4 == 2) {
        try b.linef("and.b32 {s}, {s}, 15;", .{ tm[1], r_lane });
        try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ tm[0], r_wn, COLW });
        try b.linef("add.u32 {s}, {s}, {s};", .{ tm[0], tm[0], tm[1] });
        try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_bsl2, tm[0], BSTRIDE });
        try b.linef("add.u32 {s}, {s}, {s};", .{ r_bsl2, r_bsl2, r_smem });
        try b.linef("add.u32 {s}, {s}, {d};", .{ r_bsl2, r_bsl2, B_OFF });
    }

    const r_ascr = try b.reg(.b32);
    const r_bscr = try b.reg(.b32);
    if (!experts) {
        try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ tm[0], r_wm, MT * 8 });
        try b.linef("add.u32 {s}, {s}, {s};", .{ tm[0], tm[0], r_gid });
        try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_ascr, tm[0], KS * 8 });
    } else {
        try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ tm[0], r_wm, ROWW });
        try b.linef("add.u32 {s}, {s}, {s};", .{ tm[0], tm[0], r_gid });
        try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_ascr, tm[0], KS * 4 });
    }
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_ascr, r_ascr, r_smem });
    try b.linef("add.u32 {s}, {s}, {d};", .{ r_ascr, r_ascr, ASC_OFF });
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ tm[0], r_wn, COLW });
    try b.linef("shl.b32 {s}, {s}, 1;", .{ tm[1], r_tf });
    try b.linef("add.u32 {s}, {s}, {s};", .{ tm[0], tm[0], tm[1] });
    try b.linef("mul.lo.u32 {s}, {s}, 4;", .{ r_bscr, tm[0] });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_bscr, r_bscr, r_smem });
    try b.linef("add.u32 {s}, {s}, {d};", .{ r_bscr, r_bscr, BSC_OFF });

    for (acc) |r| try b.linef("mov.f32 {s}, 0f00000000;", .{r});
    for (zq) |r| try b.linef("mov.u32 {s}, 0;", .{r});

    const r_i = try b.reg(.b32);
    const r_end = try b.reg(.b32);
    const r_nslab = try b.reg(.b32);
    const pr = try b.regs(.pred, 2);
    const lp = try b.newLabel("slab6");
    const lp_bdone = try b.newLabel("b6done");
    try b.linef("shr.u32 {s}, {s}, 7;", .{ r_nslab, r_cols });
    if (experts) {
        try b.linef("mov.u32 {s}, 0;", .{r_i});
        try b.linef("mov.u32 {s}, {s};", .{ r_end, r_nslab });
    } else {
        const r_splits = try b.reg(.b32);
        const r_split = try b.reg(.b32);
        try b.linef("ld.param.u32 {s}, [p_splits];", .{r_splits});
        try b.linef("mov.u32 {s}, %ctaid.z;", .{r_split});
        try b.linef("mul.lo.u32 {s}, {s}, {s};", .{ tm[0], r_split, r_nslab });
        try b.linef("div.u32 {s}, {s}, {s};", .{ r_i, tm[0], r_splits });
        try b.linef("add.u32 {s}, {s}, 1;", .{ tm[1], r_split });
        try b.linef("mul.lo.u32 {s}, {s}, {s};", .{ tm[1], tm[1], r_nslab });
        try b.linef("div.u32 {s}, {s}, {s};", .{ r_end, tm[1], r_splits });
        // Split plane base.
        try b.linef("mul.lo.u32 {s}, {s}, {s};", .{ tm[0], r_split, r_n });
        try b.linef("mul.wide.u32 {s}, {s}, {s};", .{ rdt[0], tm[0], r_rows });
        try b.linef("shl.b64 {s}, {s}, 2;", .{ rdt[0], rdt[0] });
        try b.linef("add.s64 {s}, {s}, {s};", .{ rd_y, rd_y, rdt[0] });
    }
    try b.label(lp);

    // -- stage A: decode this thread's row of q6_k into shared ---------------
    if (!experts) {
        const pa = try b.reg(.pred);
        if (BM == 64) {
            try b.linef("setp.lt.u32 {s}, {s}, {d};", .{ pa, r_t, BM });
        } else {
            try b.linef("setp.ge.u32 {s}, {s}, {d};", .{ pa, r_t, BM });
        }
        try b.linef("@{s} bra A6SKIP;", .{pa});
    }
    const rs = try b.regs(.b16, 2);
    const qh = try b.regs(.b32, 8); // 32-byte qh half of the block
    const gw = try b.regs(.b32, 4); // low-nibble 4-byte groups of one v4
    const gwh = try b.regs(.b32, 4); // high-nibble groups
    const rd_ql = try b.reg(.b64);
    const rd_qh = try b.reg(.b64);
    try b.linef("shr.u32 {s}, {s}, 1;", .{ tm[0], r_i }); // super-block
    try b.linef("and.b32 {s}, {s}, 1;", .{ tm[1], r_i }); // half within block
    try b.linef("mul.lo.u32 {s}, {s}, 210;", .{ tm[2], tm[0] });
    try b.linef("cvt.u64.u32 {s}, {s};", .{ rdt[0], tm[2] });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rdt[1], rd_wrow, rdt[0] }); // super-block base
    try b.linef("shl.b32 {s}, {s}, 6;", .{ tm[4], tm[1] }); // half*64
    try b.linef("cvt.u64.u32 {s}, {s};", .{ rdt[0], tm[4] });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd_ql, rdt[1], rdt[0] });
    try b.linef("shl.b32 {s}, {s}, 5;", .{ tm[4], tm[1] }); // half*32
    try b.linef("add.u32 {s}, {s}, 128;", .{ tm[4], tm[4] });
    try b.linef("cvt.u64.u32 {s}, {s};", .{ rdt[0], tm[4] });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd_qh, rdt[1], rdt[0] });
    // Round both pointers down to 4 bytes and recombine with a funnel shift of
    // (addr & 3) * 8, which is 0 or 16 (the base is always even).
    const r_shb = try b.reg(.b32);
    const rd_qla = try b.reg(.b64);
    const rd_qha = try b.reg(.b64);
    const wcar = try b.reg(.b32);
    const wcur = try b.reg(.b32);
    try b.linef("cvt.u32.u64 {s}, {s};", .{ tm[5], rd_ql });
    try b.linef("and.b32 {s}, {s}, 3;", .{ tm[5], tm[5] });
    try b.linef("shl.b32 {s}, {s}, 3;", .{ r_shb, tm[5] });
    try b.linef("and.b64 {s}, {s}, -4;", .{ rd_qla, rd_ql });
    try b.linef("and.b64 {s}, {s}, -4;", .{ rd_qha, rd_qh });
    // qh: 8 aligned u32 = 32 bytes (9 loads feed 8 funnels).
    try b.linef("ld.global.u32 {s}, [{s}];", .{ wcar, rd_qha });
    for (0..8) |g| {
        try b.linef("ld.global.u32 {s}, [{s}+{d}];", .{ wcur, rd_qha, g * 4 + 4 });
        try b.linef("shf.r.clamp.b32 {s}, {s}, {s}, {s};", .{ qh[g], wcar, wcur, r_shb });
        try b.linef("mov.b32 {s}, {s};", .{ wcar, wcur });
    }
    // 16 ql words (64 bytes = 128 nibbles): each yields 4 low-nibble values and
    // 4 high-nibble values. Store low values at 0..63 and high at 64..127 bytes.
    for (0..4) |gg| {
        for (0..4) |k| {
            const g = gg * 4 + k;
            if (g == 0) try b.linef("ld.global.u32 {s}, [{s}];", .{ wcar, rd_qla });
            try b.linef("ld.global.u32 {s}, [{s}+{d}];", .{ wcur, rd_qla, g * 4 + 4 });
            try b.linef("shf.r.clamp.b32 {s}, {s}, {s}, {s};", .{ gw[k], wcar, wcur, r_shb });
            try b.linef("mov.b32 {s}, {s};", .{ wcar, wcur });
            // hi nibble word parked in gwh[k] then split into lo/hi below.
            try b.linef("shr.u32 {s}, {s}, 4;", .{ gwh[k], gw[k] });
            try b.linef("and.b32 {s}, {s}, 0x0f0f0f0f;", .{ gwh[k], gwh[k] });
            try b.linef("and.b32 {s}, {s}, 0x0f0f0f0f;", .{ gw[k], gw[k] });
            const sh_lo = if (g >= 8) @as(usize, 2) else 0;
            // low-nibble high bits (parity 0)
            try b.linef("shr.u32 {s}, {s}, {d};", .{ tm[5], qh[g & 7], sh_lo });
            try b.linef("and.b32 {s}, {s}, 0x03030303;", .{ tm[5], tm[5] });
            try b.linef("shl.b32 {s}, {s}, 4;", .{ tm[5], tm[5] });
            try b.linef("or.b32 {s}, {s}, {s};", .{ gw[k], gw[k], tm[5] });
            // high-nibble high bits (parity 1)
            try b.linef("shr.u32 {s}, {s}, {d};", .{ tm[6], qh[g & 7], sh_lo + 4 });
            try b.linef("and.b32 {s}, {s}, 0x03030303;", .{ tm[6], tm[6] });
            try b.linef("shl.b32 {s}, {s}, 4;", .{ tm[6], tm[6] });
            try b.linef("or.b32 {s}, {s}, {s};", .{ gwh[k], gwh[k], tm[6] });
            // byte-wise -32, applied to both words.
            try b.linef("or.b32 {s}, {s}, 0x80808080;", .{ gw[k], gw[k] });
            try b.linef("sub.u32 {s}, {s}, 0x20202020;", .{ gw[k], gw[k] });
            try b.linef("xor.b32 {s}, {s}, 0x80808080;", .{ gw[k], gw[k] });
            try b.linef("or.b32 {s}, {s}, 0x80808080;", .{ gwh[k], gwh[k] });
            try b.linef("sub.u32 {s}, {s}, 0x20202020;", .{ gwh[k], gwh[k] });
            try b.linef("xor.b32 {s}, {s}, 0x80808080;", .{ gwh[k], gwh[k] });
        }
        try b.linef("st.shared.v4.u32 [{s}+{d}], {{{s}, {s}, {s}, {s}}};", .{ r_adst, gg * 16, gw[0], gw[1], gw[2], gw[3] });
        try b.linef("st.shared.v4.u32 [{s}+{d}], {{{s}, {s}, {s}, {s}}};", .{ r_adst, 64 + gg * 16, gwh[0], gwh[1], gwh[2], gwh[3] });
    }
    // -- stage A scales: d * (signed int8) sc[half*8 + s] for s = 0..7 --------
    const fd6 = try b.reg(.f32);
    const fsv = try b.regs(.f32, 8);
    try b.linef("ld.global.u16 {s}, [{s}+208];", .{ rs[0], rdt[1] });
    try b.linef("cvt.f32.f16 {s}, {s};", .{ fd6, rs[0] });
    try wnoise.emitJitter(&b, nz, fd6, rdt[1], rd_w, .d);
    try b.linef("shl.b32 {s}, {s}, 3;", .{ tm[5], tm[1] }); // half*8
    try b.linef("add.u32 {s}, {s}, 192;", .{ tm[5], tm[5] });
    try b.linef("cvt.u64.u32 {s}, {s};", .{ rdt[0], tm[5] });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rdt[2], rdt[1], rdt[0] });
    try b.linef("cvt.u32.u64 {s}, {s};", .{ tm[7], rdt[2] });
    try b.linef("and.b32 {s}, {s}, 3;", .{ tm[7], tm[7] });
    try b.linef("shl.b32 {s}, {s}, 3;", .{ tm[7], tm[7] });
    try b.linef("and.b64 {s}, {s}, -4;", .{ rdt[3], rdt[2] });
    try b.linef("ld.global.u32 {s}, [{s}];", .{ tm[6], rdt[3] });
    try b.linef("ld.global.u32 {s}, [{s}+4];", .{ wcar, rdt[3] });
    try b.linef("ld.global.u32 {s}, [{s}+8];", .{ wcur, rdt[3] });
    try b.linef("shf.r.clamp.b32 {s}, {s}, {s}, {s};", .{ tm[6], tm[6], wcar, tm[7] });
    try b.linef("shf.r.clamp.b32 {s}, {s}, {s}, {s};", .{ wcar, wcar, wcur, tm[7] });
    for (0..4) |s| {
        try b.linef("shl.b32 {s}, {s}, {d};", .{ tm[5], tm[6], 24 - 8 * s });
        try b.linef("shr.s32 {s}, {s}, 24;", .{ tm[5], tm[5] });
        try b.linef("cvt.rn.f32.s32 {s}, {s};", .{ fsv[s], tm[5] });
        try b.linef("mul.f32 {s}, {s}, {s};", .{ fsv[s], fsv[s], fd6 });
    }
    for (0..4) |s| {
        try b.linef("shl.b32 {s}, {s}, {d};", .{ tm[5], wcar, 24 - 8 * s });
        try b.linef("shr.s32 {s}, {s}, 24;", .{ tm[5], tm[5] });
        try b.linef("cvt.rn.f32.s32 {s}, {s};", .{ fsv[4 + s], tm[5] });
        try b.linef("mul.f32 {s}, {s}, {s};", .{ fsv[4 + s], fsv[4 + s], fd6 });
    }
    if (experts) {
        try b.linef("st.shared.v4.f32 [{s}], {{{s}, {s}, {s}, {s}}};", .{ r_ascd, fsv[0], fsv[1], fsv[2], fsv[3] });
        try b.linef("st.shared.v4.f32 [{s}+16], {{{s}, {s}, {s}, {s}}};", .{ r_ascd, fsv[4], fsv[5], fsv[6], fsv[7] });
    } else {
        for (0..8) |ss| try b.linef("st.shared.f32 [{s}+{d}], {s};", .{ r_ascd, ss * 8, fsv[ss] });
        try b.label("A6SKIP");
    }

    // -- stage B: activations (16-byte aligned) + their per-32-block scale ----
    if (BM == 64) {
        // Threads 0..63 load B: thread t owns segment t&7 of columns t>>3 + 8*i.
        const lp_bdata = try b.newLabel("bd6");
        try b.linef("setp.ge.u32 {s}, {s}, {d};", .{ pr[1], r_t, BM });
        try b.linef("@{s} bra {s};", .{ pr[1], lp_bdata });
        try b.linef("mov.u32 {s}, {s};", .{ r_bst, r_bdst });
        // Base for column t>>3, segment t&7, slab r_i.
        try b.linef("shr.u32 {s}, {s}, 3;", .{ tm[0], r_t });
        try b.linef("add.u32 {s}, {s}, {s};", .{ tm[0], tm[0], r_col0 });
        try b.linef("mul.wide.u32 {s}, {s}, {s};", .{ rdt[0], tm[0], r_cols });
        try b.linef("add.s64 {s}, {s}, {s};", .{ rdt[1], rd_qs, rdt[0] });
        try b.linef("shl.b32 {s}, {s}, 7;", .{ tm[1], r_i });
        try b.linef("cvt.u64.u32 {s}, {s};", .{ rdt[0], tm[1] });
        try b.linef("add.s64 {s}, {s}, {s};", .{ rdt[1], rdt[1], rdt[0] });
        try b.linef("and.b32 {s}, {s}, 7;", .{ tm[2], r_t });
        try b.linef("shl.b32 {s}, {s}, 4;", .{ tm[2], tm[2] });
        try b.linef("cvt.u64.u32 {s}, {s};", .{ rdt[0], tm[2] });
        try b.linef("add.s64 {s}, {s}, {s};", .{ rdt[1], rdt[1], rdt[0] });
        try b.linef("mul.wide.u32 {s}, {s}, 8;", .{ rdt[2], r_cols });
        const chunks = BN / 8;
        var i: usize = 0;
        while (i < chunks) : (i += 1) {
            try b.linef("ld.global.v4.u32 {{{s}, {s}, {s}, {s}}}, [{s}];", .{ qh[0], qh[1], qh[2], qh[3], rdt[1] });
            try b.linef("st.shared.v4.u32 [{s}], {{{s}, {s}, {s}, {s}}};", .{ r_bst, qh[0], qh[1], qh[2], qh[3] });
            try b.linef("add.s64 {s}, {s}, {s};", .{ rdt[1], rdt[1], rdt[2] });
            try b.linef("add.u32 {s}, {s}, {d};", .{ r_bst, r_bst, 8 * BSTRIDE });
        }
        try b.label(lp_bdata);
    } else {
        try b.linef("setp.ge.u32 {s}, {s}, {d};", .{ pr[1], r_t, BN });
        try b.linef("@{s} bra {s};", .{ pr[1], lp_bdone });
        try b.linef("shl.b32 {s}, {s}, 7;", .{ tm[0], r_i });
        try b.linef("cvt.u64.u32 {s}, {s};", .{ rdt[0], tm[0] });
        try b.linef("add.s64 {s}, {s}, {s};", .{ rdt[1], rd_bcol, rdt[0] });
        for (0..8) |q| {
            try b.linef("ld.global.v4.u32 {{{s}, {s}, {s}, {s}}}, [{s}+{d}];", .{ qh[0], qh[1], qh[2], qh[3], rdt[1], q * 16 });
            try b.linef("st.shared.v4.u32 [{s}+{d}], {{{s}, {s}, {s}, {s}}};", .{ r_bdst, q * 16, qh[0], qh[1], qh[2], qh[3] });
        }
    }
    // 4 q8_1 blocks of 32 k per 128-k slab; each da covers two 16-k substeps.
    try b.linef("setp.ge.u32 {s}, {s}, {d};", .{ pr[1], r_t, BN });
    try b.linef("@{s} bra {s};", .{ pr[1], lp_bdone });
    try b.linef("shl.b32 {s}, {s}, 2;", .{ tm[0], r_i });
    try b.linef("mad.lo.u32 {s}, {s}, {s}, {s};", .{ tm[1], r_gcol, r_bpt, tm[0] });
    try b.linef("mul.wide.u32 {s}, {s}, 4;", .{ rdt[0], tm[1] });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rdt[2], rd_x, rdt[0] });
    try b.linef("ld.global.f32 {s}, [{s}];", .{ fsv[0], rdt[2] });
    try b.linef("ld.global.f32 {s}, [{s}+4];", .{ fsv[1], rdt[2] });
    try b.linef("ld.global.f32 {s}, [{s}+8];", .{ fsv[2], rdt[2] });
    try b.linef("ld.global.f32 {s}, [{s}+12];", .{ fsv[3], rdt[2] });
    for (0..8) |ss| {
        try b.linef("st.shared.f32 [{s}+{d}], {s};", .{ r_bscd, ss * BN * 4, fsv[ss / 2] });
    }

    try b.label(lp_bdone);

    try b.line("bar.sync 0;");

    // ---- compute -----------------------------------------------------------
    var s: usize = 0;
    while (s < KS) : (s += 1) {
        var mi: usize = 0;
        while (mi < MT) : (mi += 1) {
            const o = mi * 16 * ASTRIDE + s * 16;
            try b.linef("add.u32 {s}, {s}, {d};", .{ r_ld, r_asl, o });
            try b.linef("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {{{s}, {s}}}, [{s}];", .{ af[mi * 2 + 0], af[mi * 2 + 1], r_ld });
            const so = if (experts) mi * 16 * KS * 4 + s * 4 else mi * 8 * KS * 8 + s * 8;
            if (experts) {
                try b.linef("ld.shared.f32 {s}, [{s}+{d}];", .{ rsc[mi * 2 + 0], r_ascr, so });
                try b.linef("ld.shared.f32 {s}, [{s}+{d}];", .{ rsc[mi * 2 + 1], r_ascr, so + 8 * KS * 4 });
            } else {
                try b.linef("ld.shared.v2.f32 {{{s}, {s}}}, [{s}+{d}];", .{ rsc[mi * 2 + 0], rsc[mi * 2 + 1], r_ascr, so });
            }
        }
        // B fragments: x4 covers four 8-token blocks (32 tokens), x2 two blocks.
        const n4 = NT / 4;
        var nb: usize = 0;
        while (nb < n4) : (nb += 1) {
            const o = nb * 32 * BSTRIDE + s * 16;
            try b.linef("add.u32 {s}, {s}, {d};", .{ r_ld, r_bsl, o });
            try b.linef("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{s}, {s}, {s}, {s}}}, [{s}];", .{
                bfr[nb * 4 + 0], bfr[nb * 4 + 1], bfr[nb * 4 + 2], bfr[nb * 4 + 3], r_ld,
            });
        }
        if (NT % 4 == 2) {
            const o = n4 * 32 * BSTRIDE + s * 16;
            try b.linef("add.u32 {s}, {s}, {d};", .{ r_ld, r_bsl2, o });
            try b.linef("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {{{s}, {s}}}, [{s}];", .{
                bfr[n4 * 4 + 0], bfr[n4 * 4 + 1], r_ld,
            });
        }
        var nj: usize = 0;
        while (nj < NT) : (nj += 1) {
            const co = s * BN * 4 + nj * 8 * 4;
            try b.linef("ld.shared.v2.f32 {{{s}, {s}}}, [{s}+{d}];", .{ csc[0], csc[1], r_bscr, co });
            mi = 0;
            while (mi < MT) : (mi += 1) {
                try b.linef("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {{{s},{s},{s},{s}}}, {{{s},{s}}}, {{{s}}}, {{{s},{s},{s},{s}}};", .{
                    ct[0],          ct[1],          ct[2],   ct[3],
                    af[mi * 2 + 0], af[mi * 2 + 1], bfr[nj], zq[0],
                    zq[1],          zq[2],          zq[3],
                });
                const a = acc[(mi * NT + nj) * 4 ..][0..4];
                const rows2 = [_]usize{ 0, 0, 1, 1 };
                const cols2 = [_]usize{ 0, 1, 0, 1 };
                for (0..4) |ci| {
                    try b.linef("cvt.rn.f32.s32 {s}, {s};", .{ fsv[0], ct[ci] });
                    try b.linef("mul.f32 {s}, {s}, {s};", .{ fsv[1], rsc[mi * 2 + rows2[ci]], csc[cols2[ci]] });
                    try b.linef("fma.rn.f32 {s}, {s}, {s}, {s};", .{ a[ci], fsv[1], fsv[0], a[ci] });
                }
            }
        }
    }
    try b.line("bar.sync 0;");
    try b.linef("add.u32 {s}, {s}, 1;", .{ r_i, r_i });
    try b.linef("setp.lt.u32 {s}, {s}, {s};", .{ pr[0], r_i, r_end });
    try b.linef("@{s} bra {s};", .{ pr[0], lp });

    // ---- store -------------------------------------------------------------
    const r_crow = try b.reg(.b32);
    const r_ccol = try b.reg(.b32);
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_crow, r_wm, ROWW });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_crow, r_crow, r_row0 });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_crow, r_crow, r_gid });
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_ccol, r_wn, COLW });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_ccol, r_ccol, r_col0 });
    try b.linef("shl.b32 {s}, {s}, 1;", .{ tm[0], r_tf });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_ccol, r_ccol, tm[0] });
    var mi2: usize = 0;
    while (mi2 < MT) : (mi2 += 1) {
        var nj2: usize = 0;
        while (nj2 < NT) : (nj2 += 1) {
            const a = acc[(mi2 * NT + nj2) * 4 ..][0..4];
            const rowoff = [_]usize{ 0, 0, 8, 8 };
            const coloff = [_]usize{ 0, 1, 0, 1 };
            for (0..4) |ci| {
                try b.linef("add.u32 {s}, {s}, {d};", .{ tm[1], r_crow, mi2 * 16 + rowoff[ci] });
                try b.linef("add.u32 {s}, {s}, {d};", .{ tm[2], r_ccol, nj2 * 8 + coloff[ci] });
                try b.linef("mad.lo.u32 {s}, {s}, {s}, {s};", .{ tm[3], tm[2], r_rows, tm[1] });
                try b.linef("mul.wide.u32 {s}, {s}, 4;", .{ rdt[0], tm[3] });
                try b.linef("add.s64 {s}, {s}, {s};", .{ rdt[0], rd_y, rdt[0] });
                try b.linef("mul.f32 {s}, {s}, {s};", .{ fsv[0], a[ci], f_scale });
                try b.linef("st.global.f32 [{s}], {s};", .{ rdt[0], fsv[0] });
            }
        }
    }

    const shared_decl = try alloc.print(".shared .align 16 .b8 smem[{d}];", .{SH});
    defer alloc.free(shared_decl);
    return b.build(
        if (experts) "mmq_pipe_q6_k_experts" else "mmq_pipe_q6_k",
        if (experts) mmq_expert_params else mmq_params_split,
        shared_decl,
    );
}

/// Decode one lane's `dims`-wide K or V fragment from `addr` into `dst`, for one of
/// the three KV cache formats. Mirrors `elt.emitKVLoad` instruction for
/// instruction, same load widths, same sign-extend shifts, same multiply order,
/// so `attn_split_g*` stays bit-identical to the `attn_split*` kernel it replaces.
/// A reassociation here would silently change the KV cache that decode reads.
///
/// `kt` are b32 scratch, `hs` b16 scratch (empty for f32), `f_kd` the q8_0 block
/// scale, `rd_t` a scratch address register, and `rd_qoff` the hoisted q8_0
/// quant offset `(lane*dims & 31) + 2`.
fn emitKvFrag(
    b: *ptx.Builder,
    kvf: elt.KvFmt,
    dims: usize,
    dst: []const []const u8,
    addr: []const u8,
    kt: []const []const u8,
    hs: []const []const u8,
    f_kd: []const u8,
    rd_t: []const u8,
    rd_qoff: []const u8,
) !void {
    switch (kvf) {
        .f32 => for (0..dims / 4) |L| try b.linef("ld.global.v4.f32 {{{s}, {s}, {s}, {s}}}, [{s}+{d}];", .{ dst[L * 4], dst[L * 4 + 1], dst[L * 4 + 2], dst[L * 4 + 3], addr, L * 16 }),
        .f16 => {
            // 4 halfs per u32; v4.u32 (8 halfs) when the fragment is wide enough.
            if (dims % 8 == 0) {
                for (0..dims / 8) |L| {
                    try b.linef("ld.global.v4.u32 {{{s}, {s}, {s}, {s}}}, [{s}+{d}];", .{ kt[0], kt[1], kt[2], kt[3], addr, L * 16 });
                    for (0..4) |w| {
                        const d0 = L * 8 + w * 2;
                        try b.linef("mov.b32 {{{s}, {s}}}, {s}; cvt.f32.f16 {s}, {s}; cvt.f32.f16 {s}, {s};", .{ hs[0], hs[1], kt[w], dst[d0], hs[0], dst[d0 + 1], hs[1] });
                    }
                }
            } else {
                for (0..dims / 4) |L| {
                    try b.linef("ld.global.v2.u32 {{{s}, {s}}}, [{s}+{d}];", .{ kt[0], kt[1], addr, L * 8 });
                    for (0..2) |w| {
                        const d0 = L * 4 + w * 2;
                        try b.linef("mov.b32 {{{s}, {s}}}, {s}; cvt.f32.f16 {s}, {s}; cvt.f32.f16 {s}, {s};", .{ hs[0], hs[1], kt[w], dst[d0], hs[0], dst[d0 + 1], hs[1] });
                    }
                }
            }
        },
        .q8_0 => {
            try b.linef("ld.global.b16 {s}, [{s}]; cvt.f32.f16 {s}, {s};", .{ hs[0], addr, f_kd, hs[0] });
            try b.linef("add.s64 {s}, {s}, {s};", .{ rd_t, addr, rd_qoff });
            for (0..dims / 2) |w| {
                try b.linef("ld.global.u16 {s}, [{s}+{d}];", .{ kt[0], rd_t, w * 2 });
                try b.linef("shl.b32 {s}, {s}, 24; shr.s32 {s}, {s}, 24; cvt.rn.f32.s32 {s}, {s}; mul.f32 {s}, {s}, {s};", .{ kt[1], kt[0], kt[1], kt[1], dst[w * 2], kt[1], dst[w * 2], dst[w * 2], f_kd });
                try b.linef("shl.b32 {s}, {s}, 16; shr.s32 {s}, {s}, 24; cvt.rn.f32.s32 {s}, {s}; mul.f32 {s}, {s}, {s};", .{ kt[1], kt[0], kt[1], kt[1], dst[w * 2 + 1], kt[1], dst[w * 2 + 1], dst[w * 2 + 1], f_kd });
            }
        },
    }
}

/// Flash-decoding pass 1 for PREFILL, with the KV fragment shared across the whole
/// query-head group: one warp per (query, kv head, split) instead of per
/// (query, head, split), looping the group's `group = heads/kv_heads` q heads
/// inside. Entry `attn_split_g`. Emits the same scratch layout as `attn_split`, so
/// `attn_merge` is unchanged.
///
/// The win is L2 traffic, not arithmetic, and `attn_split` is ALREADY exactly
/// causal, each warp there uses `kv_len = kv_len0 + t`, so no masked work is
/// computed and thrown away. What it does do is read the same KV head once per
/// *query head*: with 24 heads over 4 kv heads and 256 queries that is a 1536x
/// re-read of K and V. Measured on Bonsai prefill: 6.29 GB of L2->SM traffic per
/// attention call, 503 GB over a 1155-token prefill, ~252 ms at the 3090's ~2 TB/s
/// L2, against 217 ms measured for the whole `attn` bucket. Sharing the fragment
/// across the group divides that by `group`.
///
/// The instruction count per warp rises by ~`group` (each head still needs its own
/// butterfly reduction and softmax update) while the warp count falls by `group`, so
/// total instructions are unchanged, and they were ~27 ms against a 252 ms traffic
/// bound, i.e. 9x of headroom to spend.
///
/// Bit-identical to `attn_split` per head: same j order, same dot order, same
/// butterfly, same `ex2.approx` softmax sequence. Prefill attention feeds the KV
/// cache that decode then reads, and this model is validated token-identical, so a
/// reassociation here would be a behaviour change.
///
/// Narrow on purpose, hd ∈ {128, 256}, full causal (no sliding window, no ring, no
/// bidirectional). All three KV formats are supported; the per-format fragment decode
/// mirrors `elt.emitKVLoad` instruction for instruction, so each variant stays
/// bit-identical to the `attn_split*` kernel it replaces. Anything else keeps the
/// general kernel; see `Backend.attnSplitGroupOk`.
/// b0=q[seq_q][heads][hd], b1=k[seq_kv][kv_heads][hd], b2=v, b3=scratch.
/// u0=kv_len0, u1=heads, u2=kv_heads, u3=hd(=128), u4=nsplit, u5=seq_q, f0=scale.
pub fn buildAttnSplitGroup(alloc: std.mem.Allocator, hd: usize, group: usize, kvf: elt.KvFmt) ![:0]u8 {
    std.debug.assert(group >= 1 and group <= 16);
    std.debug.assert(hd == 128 or hd == 256);
    const dims = hd / 32; // head dims per lane
    const dshl = std.math.log2_int(usize, dims);
    var b = ptx.Builder.init(alloc);
    defer b.deinit();

    // Per-head state, unrolled over the group.
    const q4 = try b.regs(.f32, group * dims);
    const fm = try b.regs(.f32, group);
    const fd = try b.regs(.f32, group);
    const ac = try b.regs(.f32, group * dims);
    const k4 = try b.regs(.f32, dims);
    const v4 = try b.regs(.f32, dims);
    const ft = try b.regs(.f32, 6); // dot, shfl temp, m2, corr, p, scratch
    const f_scale = try b.reg(.f32);
    const f_win = try b.reg(.f32);
    // f16 widening / q8_0 dequant temporaries (unused for f32 KV).
    const kt = try b.regs(.b32, 4);
    const hs = if (kvf == .f32) &[_][]const u8{} else try b.regs(.b16, 2);
    const f_kd = try b.reg(.f32); // q8_0 block scale

    const r = try b.regs(.b32, 23);
    const rd = try b.regs(.b64, 12);
    const pr = try b.regs(.pred, 4);

    try b.linef("mov.u32 {s}, %ctaid.x; mov.u32 {s}, %ntid.x; mov.u32 {s}, %tid.x;", .{ r[0], r[1], r[2] });
    try b.linef("mad.lo.s32 {s}, {s}, {s}, {s};", .{ r[3], r[0], r[1], r[2] });
    try b.linef("shr.u32 {s}, {s}, 5;", .{ r[4], r[3] }); // global warp
    try b.linef("and.b32 {s}, {s}, 31;", .{ r[5], r[3] }); // lane
    try b.linef("ld.param.u32 {s}, [p_kvlen0];", .{r[6]});
    try b.linef("ld.param.u32 {s}, [p_heads];", .{r[7]});
    try b.linef("ld.param.u32 {s}, [p_kvheads];", .{r[8]});
    try b.linef("ld.param.u32 {s}, [p_nsplit];", .{r[9]});
    try b.linef("ld.param.u32 {s}, [p_seqq];", .{r[10]});
    try b.linef("shr.u32 {s}, {s}, 16;", .{ r[20], r[10] }); // ring
    try b.linef("and.b32 {s}, {s}, 0xffff;", .{ r[10], r[10] }); // seq_q
    try b.linef("ld.param.f32 {s}, [p_scale];", .{f_scale});
    try b.linef("mul.lo.s32 {s}, {s}, {s};", .{ r[11], r[8], r[9] }); // warps per query
    try b.linef("mul.lo.s32 {s}, {s}, {s};", .{ r[12], r[11], r[10] });
    try b.linef("setp.ge.u32 {s}, {s}, {s}; @{s} bra END;", .{ pr[0], r[4], r[12], pr[0] });
    try b.linef("ld.param.u64 {s}, [p_q];", .{rd[0]});
    try b.linef("ld.param.u64 {s}, [p_k];", .{rd[1]});
    try b.linef("ld.param.u64 {s}, [p_v];", .{rd[2]});
    try b.linef("ld.param.u64 {s}, [p_sc];", .{rd[3]});
    for (0..4) |i| try b.linef("cvta.to.global.u64 {s}, {s};", .{ rd[i], rd[i] });
    try b.linef("div.u32 {s}, {s}, {s};", .{ r[13], r[4], r[11] }); // t
    try b.linef("rem.u32 {s}, {s}, {s};", .{ r[14], r[4], r[11] });
    try b.linef("div.u32 {s}, {s}, {s};", .{ r[15], r[14], r[9] }); // kv head
    try b.linef("rem.u32 {s}, {s}, {s};", .{ r[16], r[14], r[9] }); // split
    try b.linef("add.u32 {s}, {s}, {s};", .{ r[6], r[6], r[13] }); // causal kv_len = kv_len0 + t
    // Sliding window (p_window, 0 = full causal): kv_start = max(0, kv_len - window).
    try b.linef("ld.param.f32 {s}, [p_window];", .{f_win});
    try b.linef("cvt.rzi.u32.f32 {s}, {s};", .{ r[10], f_win });
    try b.linef("mov.u32 {s}, 0;", .{r[12]});
    const win_nowin = try b.newLabel("wnw");
    try b.linef("setp.eq.u32 {s}, {s}, 0; @{s} bra {s};", .{ pr[0], r[10], pr[0], win_nowin });
    try b.linef("setp.le.u32 {s}, {s}, {s}; @{s} bra {s};", .{ pr[0], r[6], r[10], pr[0], win_nowin });
    try b.linef("sub.u32 {s}, {s}, {s};", .{ r[12], r[6], r[10] });
    try b.label(win_nowin);
    // span = kv_len - kv_start; chunk = ceil(span / nsplit); kv0 = kv_start + split*chunk.
    try b.linef("sub.u32 {s}, {s}, {s};", .{ r[17], r[6], r[12] });
    try b.linef("add.u32 {s}, {s}, {s}; add.u32 {s}, {s}, -1; div.u32 {s}, {s}, {s};", .{ r[17], r[17], r[9], r[17], r[17], r[17], r[17], r[9] });
    try b.linef("mad.lo.s32 {s}, {s}, {s}, {s};", .{ r[18], r[16], r[17], r[12] }); // kv0 = kv_start + split*chunk
    try b.linef("add.u32 {s}, {s}, {s}; min.u32 {s}, {s}, {s};", .{ r[19], r[18], r[17], r[19], r[19], r[6] }); // kv1
    try b.linef("shl.b32 {s}, {s}, {d};", .{ r[1], r[5], dshl }); // lane*dims (dim offset)
    if (kvf == .q8_0) {
        // Rows are block-aligned and the fragment is dims-aligned with dims | 32, so
        // a lane's fragment never straddles a 34-byte block: elem%32 == (lane*dims)%32,
        // and the quants start 2 bytes past the block's f16 scale.
        try b.linef("and.b32 {s}, {s}, 31; add.u32 {s}, {s}, 2; cvt.u64.u32 {s}, {s};", .{ kt[0], r[1], kt[0], kt[0], rd[8], kt[0] });
    }

    // q fragments: head h = kv_head*group + g, at (t*heads + h)*hd + lane*4.
    try b.linef("mul.lo.s32 {s}, {s}, {d};", .{ r[0], r[15], group });
    for (0..group) |g| {
        try b.linef("add.u32 {s}, {s}, {d};", .{ r[2], r[0], g }); // h
        try b.linef("mad.lo.s32 {s}, {s}, {s}, {s}; mul.lo.s32 {s}, {s}, {d}; add.u32 {s}, {s}, {s};", .{ r[3], r[13], r[7], r[2], r[3], r[3], hd, r[3], r[3], r[1] });
        try b.linef("mul.wide.u32 {s}, {s}, 4; add.s64 {s}, {s}, {s};", .{ rd[4], r[3], rd[5], rd[0], rd[4] });
        for (0..dims / 4) |L| try b.linef("ld.global.v4.f32 {{{s}, {s}, {s}, {s}}}, [{s}+{d}];", .{ q4[g * dims + L * 4], q4[g * dims + L * 4 + 1], q4[g * dims + L * 4 + 2], q4[g * dims + L * 4 + 3], rd[5], L * 16 });
        try b.linef("mov.f32 {s}, 0fFF800000; mov.f32 {s}, 0f00000000;", .{ fm[g], fd[g] });
        for (0..dims) |i| try b.linef("mov.f32 {s}, 0f00000000;", .{ac[g * dims + i]});
    }

    const lp = try b.newLabel("j");
    const done = try b.newLabel("jd");
    const rinit = try b.newLabel("ri");
    const rnext = try b.newLabel("rn");
    // Ring-buffer row index: row = j % ring when ring != 0.
    try b.linef("mov.u32 {s}, {s};", .{ r[21], r[18] });
    try b.linef("setp.eq.u32 {s}, {s}, 0; @{s} bra {s};", .{ pr[0], r[20], pr[0], rinit });
    try b.linef("rem.u32 {s}, {s}, {s};", .{ r[21], r[18], r[20] });
    try b.label(rinit);
    try b.label(lp);
    try b.linef("setp.ge.u32 {s}, {s}, {s}; @{s} bra {s};", .{ pr[1], r[18], r[19], pr[1], done });
    // The shared fragment: k and v at ((j*kv_heads + kvh)*hd + lane*4), read ONCE
    // for the whole group, this is the entire point of the kernel.
    try b.linef("mad.lo.s32 {s}, {s}, {s}, {s}; mul.lo.s32 {s}, {s}, {d}; add.u32 {s}, {s}, {s};", .{ r[2], r[21], r[8], r[15], r[2], r[2], hd, r[2], r[2], r[1] });
    // Byte offset of the lane's fragment, per KV format. q8_0 addresses the row's
    // 34-byte block; f16/f32 are a plain element stride.
    switch (kvf) {
        .f32 => try b.linef("mul.wide.u32 {s}, {s}, 4;", .{ rd[4], r[2] }),
        .f16 => try b.linef("mul.wide.u32 {s}, {s}, 2;", .{ rd[4], r[2] }),
        .q8_0 => try b.linef("shr.u32 {s}, {s}, 5; mul.wide.u32 {s}, {s}, 34;", .{ kt[1], r[2], rd[4], kt[1] }),
    }
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd[5], rd[1], rd[4] }); // K
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd[6], rd[2], rd[4] }); // V
    try emitKvFrag(&b, kvf, dims, k4, rd[5], kt, hs, f_kd, rd[9], rd[8]);
    try emitKvFrag(&b, kvf, dims, v4, rd[6], kt, hs, f_kd, rd[9], rd[8]);
    for (0..group) |g| {
        try b.linef("mul.f32 {s}, {s}, {s};", .{ ft[0], q4[g * dims], k4[0] });
        for (1..dims) |i| try b.linef("fma.rn.f32 {s}, {s}, {s}, {s};", .{ ft[0], q4[g * dims + i], k4[i], ft[0] });
        // Butterfly all-reduce, identical to attn_split's.
        for ([_]u32{ 16, 8, 4, 2, 1 }) |d| {
            try b.linef("mov.b32 {s}, {s}; shfl.sync.bfly.b32 {s}, {s}, {d}, 0x1f, 0xffffffff; mov.b32 {s}, {s}; add.f32 {s}, {s}, {s};", .{ r[3], ft[0], r[2], r[3], d, ft[1], r[2], ft[0], ft[0], ft[1] });
        }
        try b.linef("mul.f32 {s}, {s}, {s};", .{ ft[0], ft[0], f_scale });
        try b.linef("max.f32 {s}, {s}, {s};", .{ ft[2], fm[g], ft[0] });
        try b.linef("sub.f32 {s}, {s}, {s}; mul.f32 {s}, {s}, 0f3FB8AA3B; ex2.approx.f32 {s}, {s};", .{ ft[3], fm[g], ft[2], ft[3], ft[3], ft[3], ft[3] });
        try b.linef("sub.f32 {s}, {s}, {s}; mul.f32 {s}, {s}, 0f3FB8AA3B; ex2.approx.f32 {s}, {s};", .{ ft[4], ft[0], ft[2], ft[4], ft[4], ft[4], ft[4] });
        try b.linef("mul.f32 {s}, {s}, {s}; add.f32 {s}, {s}, {s};", .{ fd[g], fd[g], ft[3], fd[g], fd[g], ft[4] });
        try b.linef("mov.f32 {s}, {s};", .{ fm[g], ft[2] });
        for (0..dims) |i| try b.linef("mul.f32 {s}, {s}, {s}; fma.rn.f32 {s}, {s}, {s}, {s};", .{ ac[g * dims + i], ac[g * dims + i], ft[3], ac[g * dims + i], ft[4], v4[i], ac[g * dims + i] });
    }
    try b.linef("add.u32 {s}, {s}, 1;", .{ r[18], r[18] });
    try b.linef("add.u32 {s}, {s}, 1;", .{ r[21], r[21] });
    try b.linef("setp.eq.u32 {s}, {s}, 0; @{s} bra {s};", .{ pr[0], r[20], pr[0], rnext });
    try b.linef("setp.lt.u32 {s}, {s}, {s}; @{s} bra {s};", .{ pr[0], r[21], r[20], pr[0], rnext });
    try b.linef("mov.u32 {s}, 0;", .{r[21]});
    try b.label(rnext);
    try b.linef("bra {s};", .{lp});
    try b.label(done);

    // Scratch row ((t*heads + h)*nsplit + split)*(hd+4), attn_split's own layout.
    try b.linef("mul.lo.s32 {s}, {s}, {d};", .{ r[0], r[15], group });
    for (0..group) |g| {
        try b.linef("add.u32 {s}, {s}, {d};", .{ r[2], r[0], g });
        try b.linef("mad.lo.s32 {s}, {s}, {s}, {s}; mad.lo.s32 {s}, {s}, {s}, {s};", .{ r[3], r[13], r[7], r[2], r[3], r[3], r[9], r[16] });
        try b.linef("mul.lo.s32 {s}, {s}, {d};", .{ r[3], r[3], hd + 4 });
        try b.linef("mul.wide.u32 {s}, {s}, 4; add.s64 {s}, {s}, {s};", .{ rd[4], r[3], rd[5], rd[3], rd[4] });
        const sk = try b.newLabel("wracc");
        try b.linef("setp.ne.u32 {s}, {s}, 0; @{s} bra {s};", .{ pr[2], r[5], pr[2], sk });
        try b.linef("st.global.f32 [{s}], {s}; st.global.f32 [{s}+4], {s};", .{ rd[5], fm[g], rd[5], fd[g] });
        try b.label(sk);
        try b.linef("shl.b32 {s}, {s}, {d}; add.u32 {s}, {s}, 16;", .{ r[2], r[5], dshl + 2, r[2], r[2] });
        try b.linef("cvt.u64.u32 {s}, {s}; add.s64 {s}, {s}, {s};", .{ rd[6], r[2], rd[7], rd[5], rd[6] });
        for (0..dims / 4) |L| try b.linef("st.global.v4.f32 [{s}+{d}], {{{s}, {s}, {s}, {s}}};", .{ rd[7], L * 16, ac[g * dims + L * 4], ac[g * dims + L * 4 + 1], ac[g * dims + L * 4 + 2], ac[g * dims + L * 4 + 3] });
    }
    try b.label("END");
    _ = pr[3];

    return b.build(
        switch (kvf) {
            .f32 => "attn_split_g",
            .f16 => "attn_split_g_f16",
            .q8_0 => "attn_split_g_q8",
        },
        "    .param .u64 p_q,\n    .param .u64 p_k,\n    .param .u64 p_v,\n    .param .u64 p_sc,\n    .param .u32 p_kvlen0,\n    .param .u32 p_heads,\n    .param .u32 p_kvheads,\n    .param .u32 p_hd,\n    .param .u32 p_nsplit,\n    .param .u32 p_seqq,\n    .param .f32 p_scale,\n    .param .f32 p_window",
        "",
    );
}

/// Gated-delta-net recurrence over a WHOLE prefill chunk with the state held in
/// REGISTERS: one block per v-head, thread `j` owning column `j` of the `[d][d]`
/// state for the entire chunk. Entry `gdn_delta_chunk`.
///
/// `elt.gdn_delta_step_ptx`'s exact arithmetic in the exact same order, restructured so
/// the state is read and written ONCE per chunk instead of once per token. The per-token
/// kernel streams `[heads][d][d]` f32 in AND out every token, 3.1 MB each way per layer
/// per token and ~350 GB over a 1157-token prefill, which is load-latency bound and
/// measures ~33% of prefill. Registers hold `d` floats per thread (128 for qwen3.5), so
/// the state never leaves the SM between tokens and only the staged k/q vectors and the
/// small per-token gates/v/o touch memory.
///
/// Bit-identical to the per-token kernel, and that is a REQUIREMENT: the recurrence is
/// reassociation-sensitive, decode can only ever run the per-token form, and this model
/// is validated token-identical to llama.cpp, so a re-prefill (regenerate, variant
/// rollback, suspend/resume) must not diverge from the incremental path. Hence ascending
/// `i` in both passes, `mul` then `fma` in pass 1, `fma` then `fma` in pass 2, and
/// `(v - m) * beta` in that order. A chunked or parallel DeltaNet formulation would not
/// have this property, which is why this restructuring was chosen over one.
///
/// The `i` walk is FULLY unrolled because PTX cannot index a register file;
/// that is what forces this kernel to be generated rather than written. `d` is
/// baked in, so the caller must rebuild when it changes.
///
/// b0=S [heads][d][d], b1=conv_out [n][channels] (`[q | k | v]` per token),
/// b2=gates [n][2*heads] (`[decay | beta]` per token), b3=o [n][heads*d].
/// u0=heads, u1=d, u2=k_heads, u3=n, u4=channels. f0=readout scale.
/// Launch: grid=(heads), block=(d).
pub fn buildGdnDeltaChunk(alloc: std.mem.Allocator, d: usize) ![:0]u8 {
    std.debug.assert(d % 32 == 0 and d >= 32);
    var b = ptx.Builder.init(alloc);
    defer b.deinit();

    // The resident state column. Everything else is small working state.
    const s = try b.regs(.f32, d);
    const f_scale = try b.reg(.f32);
    const f_decay = try b.reg(.f32);
    const f_beta = try b.reg(.f32);
    const f_v = try b.reg(.f32);
    const f_m = try b.reg(.f32);
    const f_o = try b.reg(.f32);
    const f_dj = try b.reg(.f32);
    const f_t = try b.reg(.f32);

    const r_h = try b.reg(.b32);
    const r_j = try b.reg(.b32);
    const r_heads = try b.reg(.b32);
    const r_kheads = try b.reg(.b32);
    const r_n = try b.reg(.b32);
    const r_ch = try b.reg(.b32);
    const r_kh = try b.reg(.b32);
    const r_t = try b.regs(.b32, 6);
    const r_sk = try b.reg(.b32);
    const r_sq = try b.reg(.b32);
    const r_tok = try b.reg(.b32);

    const rd_s = try b.reg(.b64);
    const rd_cv = try b.reg(.b64);
    const rd_g = try b.reg(.b64);
    const rd_o = try b.reg(.b64);
    const rd_scol = try b.reg(.b64); // this thread's state column base
    const rd_t = try b.regs(.b64, 4);

    try b.linef("ld.param.u64 {s}, [p_s];", .{rd_s});
    try b.linef("ld.param.u64 {s}, [p_cv];", .{rd_cv});
    try b.linef("ld.param.u64 {s}, [p_g];", .{rd_g});
    try b.linef("ld.param.u64 {s}, [p_o];", .{rd_o});
    try b.linef("cvta.to.global.u64 {s}, {s};", .{ rd_s, rd_s });
    try b.linef("cvta.to.global.u64 {s}, {s};", .{ rd_cv, rd_cv });
    try b.linef("cvta.to.global.u64 {s}, {s};", .{ rd_g, rd_g });
    try b.linef("cvta.to.global.u64 {s}, {s};", .{ rd_o, rd_o });
    try b.linef("ld.param.u32 {s}, [p_heads];", .{r_heads});
    try b.linef("ld.param.u32 {s}, [p_kheads];", .{r_kheads});
    try b.linef("ld.param.u32 {s}, [p_n];", .{r_n});
    try b.linef("ld.param.u32 {s}, [p_ch];", .{r_ch});
    try b.linef("ld.param.f32 {s}, [p_scale];", .{f_scale});
    try b.linef("mov.u32 {s}, %ctaid.x;", .{r_h});
    try b.linef("mov.u32 {s}, %tid.x;", .{r_j});
    const r_grp = try b.reg(.b32);
    try b.linef("ld.param.u32 {s}, [p_group]; max.u32 {s}, {s}, 1;", .{ r_grp, r_grp, r_grp });
    try b.linef("div.u32 {s}, {s}, {s};", .{ r_kh, r_h, r_grp });
    try b.linef("rem.u32 {s}, {s}, {s};", .{ r_kh, r_kh, r_kheads }); // kh = (h / group) % k_heads
    try b.linef("mov.u32 {s}, sk;", .{r_sk});
    try b.linef("mov.u32 {s}, sq;", .{r_sq});

    // This thread's state column: S + (h*d*d + j)*4, row stride d*4.
    try b.linef("mad.lo.s32 {s}, {s}, {d}, {s};", .{ r_t[0], r_h, d * d, r_j });
    try b.linef("mul.wide.u32 {s}, {s}, 4; add.s64 {s}, {s}, {s};", .{ rd_t[0], r_t[0], rd_scol, rd_s, rd_t[0] });

    // Load the column once for the whole chunk.
    try b.comment("state column -> registers (once per chunk, not once per token)", .{});
    for (0..d) |i| try b.linef("ld.global.f32 {s}, [{s}+{d}];", .{ s[i], rd_scol, i * d * 4 });

    // qk_span = k_heads*d; k/q source offsets within a token's conv_out row.
    const r_qk = try b.reg(.b32);
    try b.linef("mul.lo.s32 {s}, {s}, {d};", .{ r_qk, r_kheads, d });
    try b.linef("mad.lo.s32 {s}, {s}, {d}, {s};", .{ r_t[1], r_kh, d, r_j }); // kh*d + j

    const lp = try b.newLabel("tok");
    const done = try b.newLabel("tokdone");
    const pr = try b.regs(.pred, 2);
    try b.linef("mov.u32 {s}, 0;", .{r_tok});
    try b.label(lp);
    try b.linef("setp.ge.u32 {s}, {s}, {s}; @{s} bra {s};", .{ pr[0], r_tok, r_n, pr[0], done });

    // -- stage k and q for this token (thread j takes element j) --------------
    try b.linef("mul.lo.s32 {s}, {s}, {s};", .{ r_t[2], r_tok, r_ch }); // token base in conv_out
    try b.linef("add.u32 {s}, {s}, {s}; add.u32 {s}, {s}, {s};", .{ r_t[3], r_t[2], r_qk, r_t[3], r_t[3], r_t[1] });
    try b.linef("mul.wide.u32 {s}, {s}, 4; add.s64 {s}, {s}, {s};", .{ rd_t[1], r_t[3], rd_t[1], rd_cv, rd_t[1] });
    try b.linef("ld.global.f32 {s}, [{s}];", .{ f_t, rd_t[1] }); // k
    try b.linef("shl.b32 {s}, {s}, 2; add.u32 {s}, {s}, {s};", .{ r_t[4], r_j, r_t[4], r_t[4], r_sk });
    try b.linef("st.shared.f32 [{s}], {s};", .{ r_t[4], f_t });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_t[3], r_t[2], r_t[1] });
    try b.linef("mul.wide.u32 {s}, {s}, 4; add.s64 {s}, {s}, {s};", .{ rd_t[1], r_t[3], rd_t[1], rd_cv, rd_t[1] });
    try b.linef("ld.global.f32 {s}, [{s}]; mul.f32 {s}, {s}, {s};", .{ f_t, rd_t[1], f_t, f_t, f_scale }); // q*scale
    try b.linef("shl.b32 {s}, {s}, 2; add.u32 {s}, {s}, {s};", .{ r_t[5], r_j, r_t[5], r_t[5], r_sq });
    try b.linef("st.shared.f32 [{s}], {s};", .{ r_t[5], f_t });
    try b.line("bar.sync 0;");

    // -- per-token scalars: decay, beta, v_j ---------------------------------
    try b.linef("shl.b32 {s}, {s}, 1; mul.lo.s32 {s}, {s}, {s};", .{ r_t[3], r_heads, r_t[3], r_t[3], r_tok });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_t[3], r_t[3], r_h });
    try b.linef("mul.wide.u32 {s}, {s}, 4; add.s64 {s}, {s}, {s};", .{ rd_t[2], r_t[3], rd_t[2], rd_g, rd_t[2] });
    try b.linef("ld.global.f32 {s}, [{s}];", .{ f_decay, rd_t[2] });
    try b.linef("mul.wide.u32 {s}, {s}, 4; add.s64 {s}, {s}, {s};", .{ rd_t[3], r_heads, rd_t[3], rd_t[2], rd_t[3] });
    try b.linef("ld.global.f32 {s}, [{s}];", .{ f_beta, rd_t[3] });
    // v_j at conv_out[token][2*qk_span + h*d + j]
    try b.linef("shl.b32 {s}, {s}, 1; add.u32 {s}, {s}, {s};", .{ r_t[3], r_qk, r_t[3], r_t[3], r_t[2] });
    try b.linef("mad.lo.s32 {s}, {s}, {d}, {s};", .{ r_t[4], r_h, d, r_j });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_t[3], r_t[3], r_t[4] });
    try b.linef("mul.wide.u32 {s}, {s}, 4; add.s64 {s}, {s}, {s};", .{ rd_t[1], r_t[3], rd_t[1], rd_cv, rd_t[1] });
    try b.linef("ld.global.f32 {s}, [{s}];", .{ f_v, rd_t[1] });

    // -- pass 1: decay the column, accumulate the memory readout m -----------
    // Ascending i, `mul` then `fma`, matching gdn_delta_step exactly.
    try b.linef("mov.f32 {s}, 0f00000000;", .{f_m});
    for (0..d) |i| {
        try b.linef("mul.f32 {s}, {s}, {s};", .{ s[i], s[i], f_decay });
        try b.linef("ld.shared.f32 {s}, [{s}+{d}]; fma.rn.f32 {s}, {s}, {s}, {s};", .{ f_t, r_sk, i * 4, f_m, s[i], f_t, f_m });
    }
    try b.linef("sub.f32 {s}, {s}, {s}; mul.f32 {s}, {s}, {s};", .{ f_dj, f_v, f_m, f_dj, f_dj, f_beta });

    // -- pass 2: rank-1 update, accumulate the output readout ---------------
    try b.linef("mov.f32 {s}, 0f00000000;", .{f_o});
    for (0..d) |i| {
        try b.linef("ld.shared.f32 {s}, [{s}+{d}]; fma.rn.f32 {s}, {s}, {s}, {s};", .{ f_t, r_sk, i * 4, s[i], f_t, f_dj, s[i] });
        try b.linef("ld.shared.f32 {s}, [{s}+{d}]; fma.rn.f32 {s}, {s}, {s}, {s};", .{ f_t, r_sq, i * 4, f_o, s[i], f_t, f_o });
    }

    // -- o[token][h*d + j] ---------------------------------------------------
    try b.linef("mul.lo.s32 {s}, {s}, {d};", .{ r_t[3], r_heads, d });
    try b.linef("mad.lo.s32 {s}, {s}, {s}, {s};", .{ r_t[3], r_tok, r_t[3], r_t[4] });
    try b.linef("mul.wide.u32 {s}, {s}, 4; add.s64 {s}, {s}, {s};", .{ rd_t[1], r_t[3], rd_t[1], rd_o, rd_t[1] });
    try b.linef("st.global.f32 [{s}], {s};", .{ rd_t[1], f_o });

    // The next token restages sk/sq, which every thread reads in full.
    try b.line("bar.sync 0;");
    try b.linef("add.u32 {s}, {s}, 1; bra {s};", .{ r_tok, r_tok, lp });
    try b.label(done);

    try b.comment("state column -> memory (once per chunk)", .{});
    for (0..d) |i| try b.linef("st.global.f32 [{s}+{d}], {s};", .{ rd_scol, i * d * 4, s[i] });

    const shared_decl = try alloc.print(".shared .align 4 .b8 sk[{d}];\n    .shared .align 4 .b8 sq[{d}];", .{ d * 4, d * 4 });
    defer alloc.free(shared_decl);
    return b.build(
        "gdn_delta_chunk",
        "    .param .u64 p_s,\n    .param .u64 p_cv,\n    .param .u64 p_g,\n    .param .u64 p_o,\n    .param .u32 p_heads,\n    .param .u32 p_kheads,\n    .param .u32 p_n,\n    .param .u32 p_ch,\n    .param .u32 p_group,\n    .param .f32 p_scale",
        shared_decl,
    );
}

/// Emit the sign-bit -> ±1-int8 unpack: 16 bits from the low half of `q` become
/// four u32 of four s8 each, in element order (v[0] = elements 0..3). Uses `l1`
/// = 0x11100100 and `l2` = 0x000001FF as `prmt` byte LUTs and `t` as a scratch.
///
/// This is `elt.zig`'s `q1Dp4aHalf` unpack without the dp4a, see there for what
/// the two LUTs do and, in particular, why the `0x33333333` mask on the selector
/// is load-bearing (`prmt` reads bit 3 of each nibble as a sign-replicate flag,
/// and every byte of `l1` has its msb clear).
fn emitQ1Unpack(
    b: *ptx.Builder,
    q: []const u8,
    l1: []const u8,
    l2: []const u8,
    t: []const u8,
    n: []const []const u8, // 2 scratch regs
    s: []const []const u8, // 4 scratch regs
    v: []const []const u8, // 4 outputs
) !void {
    try b.linef("and.b32 {s}, {s}, 0x33333333;", .{ t, q });
    try b.linef("prmt.b32 {s}, {s}, {s}, {s};", .{ n[0], l1, l1, t });
    try b.linef("shr.u32 {s}, {s}, 2;", .{ t, q });
    try b.linef("and.b32 {s}, {s}, 0x33333333;", .{ t, t });
    try b.linef("prmt.b32 {s}, {s}, {s}, {s};", .{ n[1], l1, l1, t });
    try b.linef("prmt.b32 {s}, {s}, {s}, {s};", .{ s[0], l2, l2, n[0] });
    try b.linef("prmt.b32 {s}, {s}, {s}, {s};", .{ s[1], l2, l2, n[1] });
    try b.linef("shr.u32 {s}, {s}, 16;", .{ t, n[0] });
    try b.linef("prmt.b32 {s}, {s}, {s}, {s};", .{ s[2], l2, l2, t });
    try b.linef("shr.u32 {s}, {s}, 16;", .{ t, n[1] });
    try b.linef("prmt.b32 {s}, {s}, {s}, {s};", .{ s[3], l2, l2, t });
    try b.linef("mov.u32 {s}, 0x5410;", .{t});
    try b.linef("prmt.b32 {s}, {s}, {s}, {s};", .{ v[0], s[0], s[1], t });
    try b.linef("prmt.b32 {s}, {s}, {s}, {s};", .{ v[2], s[2], s[3], t });
    try b.linef("mov.u32 {s}, 0x7632;", .{t});
    try b.linef("prmt.b32 {s}, {s}, {s}, {s};", .{ v[1], s[0], s[1], t });
    try b.linef("prmt.b32 {s}, {s}, {s}, {s};", .{ v[3], s[2], s[3], t });
}

/// Decode 16 q2_0 codes (a u32, packed 2 bits each) into 16 SIGNED bytes, as four
/// u32 in element order, the q2_0 twin of `emitQ1Unpack`.
///
/// `l2` holds the symbol table `{-1, 0, +1, +2}` as bytes (0x020100FF) and `l1` the
/// selector mask 0x33333333, so one `prmt` maps four codes straight to their
/// symbols. Per 8-code half:
///
///   sel_even = q & 0x33333333        -> nibbles c0 c2 c4 c6
///   sel_odd  = (q >> 2) & 0x33333333 -> nibbles c1 c3 c5 c7
///   qe/qo    = prmt(l2, l2, sel)     -> their symbol bytes
///   prmt(qe, qo, 0x5140 / 0x7362)    -> back to element order
///
/// `prmt` reads only the LOW 16 BITS of the selector, which is why a u32 of
/// 16 codes has to be split into two halves rather than masked in one go, the top
/// four nibbles would simply be ignored.
///
/// The 0x33333333 mask is load-bearing: bit 3 of a `prmt` selector nibble
/// means SIGN-REPLICATE, and an unmasked nibble carries the neighbouring code in
/// its high bits, so any code >= 2 would silently corrupt its neighbour's symbol.
/// Same trap `emitQ1Unpack` masks for. (CUDA's `__byte_perm` intrinsic ignores
/// bit 3, which is why llama.cpp's C++ needs no mask and this does.)
///
/// Symbols come out signed, so the caller needs no activation `sum(q)` min term,
/// the property that makes q2_0's MMQ as simple as q1_0's.
fn emitQ2Unpack(
    b: *ptx.Builder,
    q: []const u8,
    l1: []const u8, // 0x33333333
    l2: []const u8, // 0x020100FF
    t: []const u8,
    s: []const []const u8, // 4 scratch regs
    v: []const []const u8, // 4 outputs
) !void {
    for (0..2) |half| {
        // half 0 works on q[15:0], half 1 on q[31:16].
        if (half == 0) {
            try b.linef("and.b32 {s}, {s}, {s};", .{ s[0], q, l1 });
            try b.linef("shr.u32 {s}, {s}, 2;", .{ t, q });
        } else {
            try b.linef("shr.u32 {s}, {s}, 16;", .{ t, q });
            try b.linef("and.b32 {s}, {s}, {s};", .{ s[0], t, l1 });
            try b.linef("shr.u32 {s}, {s}, 2;", .{ t, t });
        }
        try b.linef("and.b32 {s}, {s}, {s};", .{ s[1], t, l1 });
        try b.linef("prmt.b32 {s}, {s}, {s}, {s};", .{ s[2], l2, l2, s[0] }); // even symbols
        try b.linef("prmt.b32 {s}, {s}, {s}, {s};", .{ s[3], l2, l2, s[1] }); // odd symbols
        try b.linef("mov.u32 {s}, 0x5140;", .{t});
        try b.linef("prmt.b32 {s}, {s}, {s}, {s};", .{ v[half * 2 + 0], s[2], s[3], t });
        try b.linef("mov.u32 {s}, 0x7362;", .{t});
        try b.linef("prmt.b32 {s}, {s}, {s}, {s};", .{ v[half * 2 + 1], s[2], s[3], t });
    }
}

/// q2_0 MMQ, the q1_0 kernel's twin, and deliberately a near-copy of it.
///
/// The two formats line up on exactly the two properties that make
/// `buildMmqPipeQ1_0` the simplest of the MMQ family, so the whole pipe
/// (128x128 / 2x2 warps / MT=4 / NT=8, cp.async double-buffering, the 80-byte
/// padded row stride that removes the 4-way fragment bank conflict) is reused
/// unchanged:
///
///   1. No min term. `emitQ2Unpack` emits SIGNED symbols straight out of a
///      `prmt` table, so like q1_0's `+-d` there is no zero point to cancel and
///      the B-side sums region and half the fold arithmetic never appear.
///   2. One scale per block, constant across a 64-k slab. g128's block is 128
///      elements (two slabs) and g64's is 64 (one), so `d` is loaded once per slab
///      either way, where q4_k reloads a pair every 32-k and q6_k every 16.
///
/// What actually differs from q1_0, and it is only addressing plus the unpack:
/// a slab needs 16 code bytes per row rather than 8, the block stride is
/// 34/18 rather than 18, and a block spans `SPB` slabs rather than always 2.
///
/// The 16 bytes are read as eight `u16` and OR'd into four u32 immediately.
/// They must stay u16 because `block + 2 + sub*16` is only 2-byte aligned (the
/// block stride is 2 mod 4, so its parity alternates), and they must be packed
/// rather than held because `mmq_pipe_q1_0` measures at 255 registers with zero
/// spill, there is no room for four more live values. The high halves reuse the
/// addressing temps, which are dead by then.
///
/// Requires cols % 256 == 0, rows % 128 == 0, and `n` padded to a multiple of 128
/// with the padding zero-filled. Entry `mmq_pipe_q2_0_{g64,g128}`.
pub fn buildMmqPipeQ2_0(alloc: std.mem.Allocator, g: elt.Q2Geom) ![:0]u8 {
    // Slabs (64 k-elements) spanned by one weight block: 2 for g128, 1 for g64.
    const SPB = g.qk / 64;
    const BB = 2 + g.qk / 4; // block bytes: 34 (g128) / 18 (g64)
    const QK_LOG = std.math.log2_int(u32, @intCast(g.qk));
    const BM = 128;
    const BN = 128;
    const kstep = 64;
    const KS = kstep / 32; // 32-k substeps (== q8_1 activation blocks) per slab
    const MT = 4;
    const NT = 8;
    // Shared rows are padded to 80 bytes, not the 64 they hold. The fragment
    // load has lane L read row `base + L/4` at word `ks*8 + L%4`, so with a
    // 64-byte (16-word) stride the 32 lanes touch only 8 of the 32 banks, a
    // 4-way bank conflict on every fragment load, and there are 32 of them per
    // substep. At a 20-word stride the row term is `20*gid mod 32` =
    // {0,20,8,28,16,4,24,12}, eight distinct multiples of 4, so adding `tf` 0..3
    // covers all 32 banks exactly once: conflict-free.
    //
    // This is the PADDING alternative to an XOR swizzle, and it is the right one
    // here: at kstep=64 a row is only 16 words, so the usual `(row&7)<<4` swizzle
    // would cross into the next row, and the `(row&3)<<4` mask that does fit still
    // leaves 2-way conflicts because gid 4..7 alias gid 0..3. It also beats
    // `ldmatrix`, which on sm_86 is `.b16` only (awkward for an int8 fragment) and
    // would save just ~4% of the instruction stream.
    const stride = 80;
    const ATILE = BM * stride;
    const BTILE = BN * stride;
    const ASC = BM * 4; // one f32 `d` per row (constant across the slab)
    const BSC = BN * KS * 4; // one f32 `da` per column per substep
    const B_OFF = ATILE;
    const ASC_OFF = ATILE + BTILE;
    const BSC_OFF = ASC_OFF + ASC;
    // One buffer's worth of shared. The pipeline holds TWO (see the slab loop).
    const SH_HALF = BSC_OFF + BSC;
    const SH = 2 * SH_HALF;

    var b = ptx.Builder.init(alloc);
    defer b.deinit();

    const acc = try b.regs(.f32, MT * NT * 4);
    const af = try b.regs(.b32, MT * 4);
    const bf = try b.regs(.b32, NT * 2);
    const ct = try b.regs(.b32, 4); // mma destination (C operand is the zero quad)
    const zq = try b.regs(.b32, 4); // permanently zero
    const rsc = try b.regs(.f32, MT * 2); // per-mi: `d` for rows gid and gid+8
    const csc = try b.regs(.f32, 2); // per-nj: `da` for cols tf*2 and tf*2+1

    const rd_w = try b.reg(.b64);
    const rd_x = try b.reg(.b64);
    const rd_y = try b.reg(.b64);
    const r_rows = try b.reg(.b32);
    const r_cols = try b.reg(.b32);
    const r_n = try b.reg(.b32);
    const f_scale = try b.reg(.f32);
    try b.linef("ld.param.u64 {s}, [p_w];", .{rd_w});
    try b.linef("ld.param.u64 {s}, [p_x];", .{rd_x});
    try b.linef("ld.param.u64 {s}, [p_y];", .{rd_y});
    try b.linef("ld.param.u32 {s}, [p_rows];", .{r_rows});
    try b.linef("ld.param.u32 {s}, [p_cols];", .{r_cols});
    try b.linef("ld.param.u32 {s}, [p_n];", .{r_n});
    try b.linef("ld.param.f32 {s}, [p_scale];", .{f_scale});
    const nz = try wnoise.Scratch.init(&b, "p_nsig", "p_nseq");
    try b.linef("cvta.to.global.u64 {s}, {s};", .{ rd_w, rd_w });
    try b.linef("cvta.to.global.u64 {s}, {s};", .{ rd_x, rd_x });
    try b.linef("cvta.to.global.u64 {s}, {s};", .{ rd_y, rd_y });

    const r_t = try b.reg(.b32);
    const r_lane = try b.reg(.b32);
    const r_warp = try b.reg(.b32);
    const r_wm = try b.reg(.b32);
    const r_wn = try b.reg(.b32);
    const r_gid = try b.reg(.b32);
    const r_tf = try b.reg(.b32);
    const r_row0 = try b.reg(.b32);
    const r_col0 = try b.reg(.b32);
    const r_smem = try b.reg(.b32);
    const r_nblk = try b.reg(.b32);
    const r_rb = try b.reg(.b32);
    const r_bpt = try b.reg(.b32);
    const r_l1 = try b.reg(.b32);
    const r_l2 = try b.reg(.b32);
    const tm = try b.regs(.b32, 8);
    const rdt = try b.regs(.b64, 4);

    try b.linef("mov.u32 {s}, smem;", .{r_smem});
    try b.linef("mov.u32 {s}, %tid.x;", .{r_t});
    try b.linef("and.b32 {s}, {s}, 31;", .{ r_lane, r_t });
    try b.linef("shr.u32 {s}, {s}, 5;", .{ r_warp, r_t });
    try b.linef("and.b32 {s}, {s}, 1;", .{ r_wm, r_warp });
    try b.linef("shr.u32 {s}, {s}, 1;", .{ r_wn, r_warp });
    try b.linef("shr.u32 {s}, {s}, 2;", .{ r_gid, r_lane });
    try b.linef("and.b32 {s}, {s}, 3;", .{ r_tf, r_lane });
    try b.linef("mov.u32 {s}, %ctaid.y;", .{r_row0});
    try b.linef("shl.b32 {s}, {s}, 7;", .{ r_row0, r_row0 });
    try b.linef("mov.u32 {s}, %ctaid.x;", .{r_col0});
    try b.linef("shl.b32 {s}, {s}, 7;", .{ r_col0, r_col0 });
    try b.linef("shr.u32 {s}, {s}, {d};", .{ r_nblk, r_cols, QK_LOG }); // q2_0 blocks per row
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_rb, r_nblk, BB }); // row bytes
    try b.linef("shr.u32 {s}, {s}, 5;", .{ r_bpt, r_cols }); // q8 blocks per token
    try b.linef("mov.u32 {s}, 0x33333333;", .{r_l1}); // prmt selector mask
    try b.linef("mov.u32 {s}, 0x020100FF;", .{r_l2}); // symbols {-1,0,1,2}

    // Activation qs region (no sums region: q1_0 needs no min term).
    const rd_qs = try b.reg(.b64);
    try b.linef("mul.lo.u32 {s}, {s}, {s};", .{ tm[0], r_n, r_bpt });
    try b.linef("mul.wide.u32 {s}, {s}, 4;", .{ rd_qs, tm[0] });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd_qs, rd_x, rd_qs });

    // Staging identities: one thread per A row and per B column (BM=BN=128=nthreads).
    const rd_wrow = try b.reg(.b64);
    const rd_bcol = try b.reg(.b64);
    const r_gcol = try b.reg(.b32);
    try b.linef("add.u32 {s}, {s}, {s};", .{ tm[0], r_row0, r_t });
    try b.linef("mul.wide.u32 {s}, {s}, {s};", .{ rd_wrow, tm[0], r_rb });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd_wrow, rd_w, rd_wrow });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_gcol, r_col0, r_t });
    try b.linef("mul.wide.u32 {s}, {s}, {s};", .{ rd_bcol, r_gcol, r_cols });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd_bcol, rd_qs, rd_bcol });

    // Shared destinations for this thread's staged row/column.
    const r_adst = try b.reg(.b32);
    const r_bdst = try b.reg(.b32);
    const r_ascd = try b.reg(.b32);
    const r_bscd = try b.reg(.b32);
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_adst, r_t, stride });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_adst, r_adst, r_smem });
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_bdst, r_t, stride });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_bdst, r_bdst, r_smem });
    try b.linef("add.u32 {s}, {s}, {d};", .{ r_bdst, r_bdst, B_OFF });
    try b.linef("shl.b32 {s}, {s}, 2;", .{ r_ascd, r_t });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_ascd, r_ascd, r_smem });
    try b.linef("add.u32 {s}, {s}, {d};", .{ r_ascd, r_ascd, ASC_OFF });
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_bscd, r_t, KS * 4 });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_bscd, r_bscd, r_smem });
    try b.linef("add.u32 {s}, {s}, {d};", .{ r_bscd, r_bscd, BSC_OFF });

    // Fragment-load bases (pipe's use_ldmatrix=false layout).
    const r_asl = try b.reg(.b32);
    const r_bsl = try b.reg(.b32);
    try b.linef("shl.b32 {s}, {s}, 6;", .{ tm[0], r_wm });
    try b.linef("add.u32 {s}, {s}, {s};", .{ tm[0], tm[0], r_gid });
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_asl, tm[0], stride });
    try b.linef("shl.b32 {s}, {s}, 2;", .{ tm[1], r_tf });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_asl, r_asl, tm[1] });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_asl, r_asl, r_smem });
    try b.linef("shl.b32 {s}, {s}, 6;", .{ tm[0], r_wn });
    try b.linef("add.u32 {s}, {s}, {s};", .{ tm[0], tm[0], r_gid });
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_bsl, tm[0], stride });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_bsl, r_bsl, tm[1] });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_bsl, r_bsl, r_smem });
    try b.linef("add.u32 {s}, {s}, {d};", .{ r_bsl, r_bsl, B_OFF });

    // Scale-read bases: row (wm*64 + mi*16 + gid), col (wn*64 + nj*8 + tf*2).
    const r_ascr = try b.reg(.b32);
    const r_bscr = try b.reg(.b32);
    try b.linef("shl.b32 {s}, {s}, 6;", .{ tm[0], r_wm });
    try b.linef("add.u32 {s}, {s}, {s};", .{ tm[0], tm[0], r_gid });
    try b.linef("shl.b32 {s}, {s}, 2;", .{ r_ascr, tm[0] });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_ascr, r_ascr, r_smem });
    try b.linef("add.u32 {s}, {s}, {d};", .{ r_ascr, r_ascr, ASC_OFF });
    try b.linef("shl.b32 {s}, {s}, 6;", .{ tm[0], r_wn });
    try b.linef("shl.b32 {s}, {s}, 1;", .{ tm[1], r_tf });
    try b.linef("add.u32 {s}, {s}, {s};", .{ tm[0], tm[0], tm[1] });
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_bscr, tm[0], KS * 4 });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_bscr, r_bscr, r_smem });
    try b.linef("add.u32 {s}, {s}, {d};", .{ r_bscr, r_bscr, BSC_OFF });

    for (acc) |r| try b.linef("mov.f32 {s}, 0f00000000;", .{r});
    for (zq) |r| try b.linef("mov.u32 {s}, 0;", .{r});

    // ---- slab loop: cp.async double-buffered software pipeline -------------
    //
    // The single-buffered version this replaces measured 19% of the kernel in
    // EXPOSED global-load latency: staging wrote shared, `bar.sync`d, computed,
    // `bar.sync`d again, so nothing overlapped the ~500-cycle loads. Removing the
    // staging entirely (garbage output, timing only) gave 80.4 TOPS against 65.0
    // with it, that measurement is what justified this rewrite, and the fold is
    // NOT the limiter (cutting it 4x was worth only +10%).
    //
    // Three things make it fit:
    //   - B goes global -> shared with `cp.async`, so its 16 staging registers
    //     disappear. At 254 registers there was no headroom for prefetch state
    //     otherwise; cp.async pays for itself before any latency is hidden.
    //   - A cannot use cp.async (its bytes are transformed by the prmt decode),
    //     so its raw u16s are prefetched into REGISTERS a slab ahead and decoded
    //     into shared after the compute that hides their latency.
    //   - The slab loop is unrolled 2x so the buffer parity is COMPILE-TIME, and
    //     every shared offset stays an immediate (`buf * SH_HALF`). `cols % 256 == 0`
    //     makes `cols/kstep` a multiple of 4, so nslab is always even.
    //
    // One `bar.sync` per slab instead of two, and the prefetch index is CLAMPED to
    // the last slab rather than branched on: the extra fetch is garbage that is
    // never consumed, and clamping keeps the address in bounds.
    const r_i = try b.reg(.b32);
    const r_nslab = try b.reg(.b32);
    const r_last = try b.reg(.b32);
    const r_pf = try b.reg(.b32); // clamped prefetch slab index
    const pr = try b.regs(.pred, 2);
    const ar = try b.regs(.b32, 4); // A's prefetched raw sign words
    const h16 = try b.regs(.b16, 2);
    const f_ad = try b.reg(.f32); // A's prefetched d
    const f_bd = try b.regs(.f32, 2); // B's prefetched scales
    const fs = try b.regs(.f32, 4);
    const us = try b.regs(.b32, 4);
    const uv = try b.regs(.b32, 4);

    try b.linef("shr.u32 {s}, {s}, 6;", .{ r_nslab, r_cols }); // cols/kstep
    try b.linef("add.u32 {s}, {s}, -1;", .{ r_last, r_nslab });

    // Issue the global side of slab `r_pf` into buffer `buf`: A's raw words into
    // registers, B straight into shared with cp.async.
    const prefetch = struct {
        fn emit(bb: *ptx.Builder, buf: usize, args: anytype) !void {
            const off = buf * args.sh_half;
            // A: block = slab/SPB, sub = slab%SPB; qs is only 2-byte aligned.
            if (args.spb == 2) {
                try bb.linef("shr.u32 {s}, {s}, 1;", .{ args.tm[0], args.r_pf });
                try bb.linef("and.b32 {s}, {s}, 1;", .{ args.tm[1], args.r_pf });
            } else {
                try bb.linef("mov.u32 {s}, {s};", .{ args.tm[0], args.r_pf });
                try bb.linef("mov.u32 {s}, 0;", .{args.tm[1]});
            }
            try bb.linef("mul.lo.u32 {s}, {s}, {d};", .{ args.tm[2], args.tm[0], args.bb });
            try bb.linef("cvt.u64.u32 {s}, {s};", .{ args.rdt[0], args.tm[2] });
            try bb.linef("add.s64 {s}, {s}, {s};", .{ args.rdt[1], args.rd_wrow, args.rdt[0] });
            try bb.linef("ld.global.b16 {s}, [{s}];", .{ args.h16[0], args.rdt[1] }); // d
            try bb.linef("shl.b32 {s}, {s}, 4; add.u32 {s}, {s}, 2;", .{ args.tm[3], args.tm[1], args.tm[3], args.tm[3] });
            try bb.linef("cvt.u64.u32 {s}, {s};", .{ args.rdt[0], args.tm[3] });
            try bb.linef("add.s64 {s}, {s}, {s};", .{ args.rdt[2], args.rdt[1], args.rdt[0] });
            // 16 code bytes per row per slab (q1_0 needs 8). They must stay u16,
            // a q2_0 block is 34/18 bytes, so `block + 2 + sub*16` is only 2-byte
            // aligned and its parity alternates with the block index.
            //
            // The pairs are OR'd into 4 u32 immediately rather than held as 8
            // live u16: `mmq_pipe_q1_0` measures at 255 registers with zero spill,
            // so there is no headroom for four more. The high halves land in the
            // addressing temps, which are dead by this point. A u32 of 16 codes is
            // also exactly what `emitQ2Unpack` consumes.
            for (0..4) |j| try bb.linef("ld.global.u16 {s}, [{s}+{d}];", .{ args.ar[j], args.rdt[2], j * 4 });
            for (0..4) |j| try bb.linef("ld.global.u16 {s}, [{s}+{d}];", .{ args.tm[4 + j], args.rdt[2], j * 4 + 2 });
            for (0..4) |j| try bb.linef("shl.b32 {s}, {s}, 16; or.b32 {s}, {s}, {s};", .{ args.tm[4 + j], args.tm[4 + j], args.ar[j], args.ar[j], args.tm[4 + j] });
            try bb.linef("cvt.f32.f16 {s}, {s};", .{ args.f_ad, args.h16[0] });
            // `rdt[1]` is still this block's base; B reuses it below.
            try wnoise.emitJitter(bb, args.nz, args.f_ad, args.rdt[1], args.rd_w, .d);
            // B: 64 bytes per column, global -> shared, no registers.
            try bb.linef("shl.b32 {s}, {s}, 6;", .{ args.tm[0], args.r_pf }); // slab*kstep
            try bb.linef("cvt.u64.u32 {s}, {s};", .{ args.rdt[0], args.tm[0] });
            try bb.linef("add.s64 {s}, {s}, {s};", .{ args.rdt[1], args.rd_bcol, args.rdt[0] });
            for (0..4) |q4| try bb.linef("cp.async.ca.shared.global [{s}+{d}], [{s}+{d}], 16;", .{ args.r_bdst, off + q4 * 16, args.rdt[1], q4 * 16 });
            try bb.line("cp.async.commit_group;");
            // B's per-substep scales (tiny; plain loads, stored at commit).
            try bb.linef("mul.lo.u32 {s}, {s}, {d};", .{ args.tm[0], args.r_pf, args.ks });
            try bb.linef("mad.lo.u32 {s}, {s}, {s}, {s};", .{ args.tm[1], args.r_gcol, args.r_bpt, args.tm[0] });
            try bb.linef("mul.wide.u32 {s}, {s}, 4; add.s64 {s}, {s}, {s};", .{ args.rdt[0], args.tm[1], args.rdt[1], args.rd_x, args.rdt[0] });
            try bb.linef("ld.global.f32 {s}, [{s}];", .{ args.f_bd[0], args.rdt[1] });
            try bb.linef("ld.global.f32 {s}, [{s}+4];", .{ args.f_bd[1], args.rdt[1] });
        }
    }.emit;

    // Land the prefetched slab in buffer `buf`: decode A into shared, store both
    // scale sets, then wait for this buffer's cp.async and sync.
    const commit = struct {
        fn emit(bb: *ptx.Builder, buf: usize, args: anytype) !void {
            const off = buf * args.sh_half;
            for (0..4) |j| {
                try emitQ2Unpack(bb, args.ar[j], args.r_l1, args.r_l2, args.tm[4], args.us, args.uv);
                try bb.linef("st.shared.v4.u32 [{s}+{d}], {{{s}, {s}, {s}, {s}}};", .{ args.r_adst, off + j * 16, args.uv[0], args.uv[1], args.uv[2], args.uv[3] });
            }
            try bb.linef("st.shared.f32 [{s}+{d}], {s};", .{ args.r_ascd, off, args.f_ad });
            try bb.linef("st.shared.v2.f32 [{s}+{d}], {{{s}, {s}}};", .{ args.r_bscd, off, args.f_bd[0], args.f_bd[1] });
            try bb.line("cp.async.wait_group 0;");
            try bb.line("bar.sync 0;");
        }
    }.emit;

    // MT x NT mmas over the buffer's KS substeps, folding d*da per substep.
    const compute = struct {
        fn emit(bb: *ptx.Builder, buf: usize, args: anytype) !void {
            const off = buf * args.sh_half;
            var mi0: usize = 0;
            while (mi0 < args.mt) : (mi0 += 1) {
                try bb.linef("ld.shared.f32 {s}, [{s}+{d}];", .{ args.rsc[mi0 * 2 + 0], args.r_ascr, off + mi0 * 16 * 4 });
                try bb.linef("ld.shared.f32 {s}, [{s}+{d}];", .{ args.rsc[mi0 * 2 + 1], args.r_ascr, off + mi0 * 16 * 4 + 8 * 4 });
            }
            var ks: usize = 0;
            while (ks < args.ks) : (ks += 1) {
                var mi: usize = 0;
                while (mi < args.mt) : (mi += 1) {
                    const o = off + mi * 16 * args.stride + ks * 32;
                    try bb.linef("ld.shared.u32 {s}, [{s}+{d}];", .{ args.af[mi * 4 + 0], args.r_asl, o });
                    try bb.linef("ld.shared.u32 {s}, [{s}+{d}];", .{ args.af[mi * 4 + 1], args.r_asl, o + 8 * args.stride });
                    try bb.linef("ld.shared.u32 {s}, [{s}+{d}];", .{ args.af[mi * 4 + 2], args.r_asl, o + 16 });
                    try bb.linef("ld.shared.u32 {s}, [{s}+{d}];", .{ args.af[mi * 4 + 3], args.r_asl, o + 8 * args.stride + 16 });
                }
                var nj: usize = 0;
                while (nj < args.nt) : (nj += 1) {
                    const o = off + nj * 8 * args.stride + ks * 32;
                    try bb.linef("ld.shared.u32 {s}, [{s}+{d}];", .{ args.bf[nj * 2 + 0], args.r_bsl, o });
                    try bb.linef("ld.shared.u32 {s}, [{s}+{d}];", .{ args.bf[nj * 2 + 1], args.r_bsl, o + 16 });
                }
                nj = 0;
                while (nj < args.nt) : (nj += 1) {
                    const co = off + nj * 8 * args.ks * 4 + ks * 4;
                    try bb.linef("ld.shared.f32 {s}, [{s}+{d}];", .{ args.csc[0], args.r_bscr, co });
                    try bb.linef("ld.shared.f32 {s}, [{s}+{d}];", .{ args.csc[1], args.r_bscr, co + args.ks * 4 });
                    mi = 0;
                    while (mi < args.mt) : (mi += 1) {
                        try bb.linef("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{{s},{s},{s},{s}}}, {{{s},{s},{s},{s}}}, {{{s},{s}}}, {{{s},{s},{s},{s}}};", .{
                            args.ct[0],          args.ct[1],          args.ct[2],          args.ct[3],
                            args.af[mi * 4 + 0], args.af[mi * 4 + 1], args.af[mi * 4 + 2], args.af[mi * 4 + 3],
                            args.bf[nj * 2 + 0], args.bf[nj * 2 + 1], args.zq[0],          args.zq[1],
                            args.zq[2],          args.zq[3],
                        });
                        const a = args.acc[(mi * args.nt + nj) * 4 ..][0..4];
                        const rows2 = [_]usize{ 0, 0, 1, 1 };
                        const cols2 = [_]usize{ 0, 1, 0, 1 };
                        for (0..4) |ci| {
                            try bb.linef("cvt.rn.f32.s32 {s}, {s};", .{ args.fs[0], args.ct[ci] });
                            try bb.linef("mul.f32 {s}, {s}, {s};", .{ args.fs[1], args.rsc[mi * 2 + rows2[ci]], args.csc[cols2[ci]] });
                            try bb.linef("fma.rn.f32 {s}, {s}, {s}, {s};", .{ a[ci], args.fs[1], args.fs[0], a[ci] });
                        }
                    }
                }
            }
        }
    }.emit;

    const A = .{
        .sh_half = SH_HALF,
        .ks = KS,
        .kstep = kstep,
        .stride = stride,
        .mt = MT,
        .nt = NT,
        .tm = tm,
        .rdt = rdt,
        .r_pf = r_pf,
        .nz = nz,
        .rd_w = rd_w,
        .rd_wrow = rd_wrow,
        .rd_bcol = rd_bcol,
        .h16 = h16,
        .ar = ar,
        .f_ad = f_ad,
        .f_bd = f_bd,
        .r_bdst = r_bdst,
        .r_adst = r_adst,
        .r_ascd = r_ascd,
        .r_bscd = r_bscd,
        .r_gcol = r_gcol,
        .r_bpt = r_bpt,
        .rd_x = rd_x,
        .r_l1 = r_l1,
        .r_l2 = r_l2,
        .spb = SPB,
        .bb = BB,
        .us = us,
        .uv = uv,
        .r_ascr = r_ascr,
        .r_asl = r_asl,
        .r_bsl = r_bsl,
        .r_bscr = r_bscr,
        .rsc = rsc,
        .csc = csc,
        .af = af,
        .bf = bf,
        .ct = ct,
        .zq = zq,
        .acc = acc,
        .fs = fs,
    };

    // prologue: slab 0 -> buffer 0, then start slab 1 into buffer 1.
    try b.linef("mov.u32 {s}, 0;", .{r_pf});
    try prefetch(&b, 0, A);
    try commit(&b, 0, A);
    try b.linef("mov.u32 {s}, 1; min.u32 {s}, {s}, {s};", .{ r_pf, r_pf, r_pf, r_last });
    try prefetch(&b, 1, A);

    const lp = try b.newLabel("slab");
    try b.linef("mov.u32 {s}, 0;", .{r_i});
    try b.label(lp);
    try compute(&b, 0, A);
    try commit(&b, 1, A);
    try b.linef("add.u32 {s}, {s}, 2; min.u32 {s}, {s}, {s};", .{ r_pf, r_i, r_pf, r_pf, r_last });
    try prefetch(&b, 0, A);
    try compute(&b, 1, A);
    try commit(&b, 0, A);
    try b.linef("add.u32 {s}, {s}, 3; min.u32 {s}, {s}, {s};", .{ r_pf, r_i, r_pf, r_pf, r_last });
    try prefetch(&b, 1, A);
    try b.linef("add.u32 {s}, {s}, 2;", .{ r_i, r_i });
    try b.linef("setp.lt.u32 {s}, {s}, {s};", .{ pr[1], r_i, r_nslab });
    try b.linef("@{s} bra {s};", .{ pr[1], lp });
    _ = pr[0];
    // ---- store: y[col*rows + row] -----------------------------------------
    const r_crow = try b.reg(.b32);
    const r_ccol = try b.reg(.b32);
    try b.linef("shl.b32 {s}, {s}, 6;", .{ r_crow, r_wm });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_crow, r_crow, r_row0 });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_crow, r_crow, r_gid });
    try b.linef("shl.b32 {s}, {s}, 6;", .{ r_ccol, r_wn });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_ccol, r_ccol, r_col0 });
    try b.linef("shl.b32 {s}, {s}, 1;", .{ tm[0], r_tf });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_ccol, r_ccol, tm[0] });
    var mi2: usize = 0;
    while (mi2 < MT) : (mi2 += 1) {
        var nj2: usize = 0;
        while (nj2 < NT) : (nj2 += 1) {
            const a = acc[(mi2 * NT + nj2) * 4 ..][0..4];
            const rowoff = [_]usize{ 0, 0, 8, 8 };
            const coloff = [_]usize{ 0, 1, 0, 1 };
            for (0..4) |ci| {
                try b.linef("add.u32 {s}, {s}, {d};", .{ tm[1], r_crow, mi2 * 16 + rowoff[ci] });
                try b.linef("add.u32 {s}, {s}, {d};", .{ tm[2], r_ccol, nj2 * 8 + coloff[ci] });
                try b.linef("mad.lo.u32 {s}, {s}, {s}, {s};", .{ tm[3], tm[2], r_rows, tm[1] });
                try b.linef("mul.wide.u32 {s}, {s}, 4;", .{ rdt[0], tm[3] });
                try b.linef("add.s64 {s}, {s}, {s};", .{ rdt[0], rd_y, rdt[0] });
                try b.linef("mul.f32 {s}, {s}, {s};", .{ fs[0], a[ci], f_scale });
                try b.linef("st.global.f32 [{s}], {s};", .{ rdt[0], fs[0] });
            }
        }
    }

    const entry_name = try alloc.print("mmq_pipe_q2_0_{s}", .{g.tag});
    defer alloc.free(entry_name);
    const shared_decl = try alloc.print(".shared .align 16 .b8 smem[{d}];", .{SH});
    defer alloc.free(shared_decl);
    return b.build(
        entry_name,
        mmq_params,
        shared_decl,
    );
}

/// q1_0 MMQ, the pipe-tiled sibling of `buildMmqPipeQ4K`/`Q6K`: same 128x128 /
/// 2x2-warp / MT=4 / NT=8 tiling, same "decode the weight tile once into shared
/// and let all four warps reuse it" idea.
///
/// This is the SIMPLEST of the three, because q1_0's format removes both of the
/// things that complicate the others:
///
///   1. No min term. q4_k reconstructs `d*sc*q - dmin*m`, so it needs the
///      activation's per-block quant SUM to cancel the offset, and stages a
///      (da, sum) pair per column. q1_0 is `v = ±d`, symmetric, no zero point,
///      so the whole B-side sums region and half the fold arithmetic disappear:
///      `acc += (d * da) * c`.
///   2. One scale per 128 elements. A 64-k slab is half a block, so `d` is
///      constant across the slab, the row scale is loaded ONCE per slab, outside
///      the substep loop, where q4_k reloads a pair per 32-k substep and q6_k per
///      16. Shared memory drops to 17.9 KB from q4_k's 20.5 KB.
///
/// The A staging decodes one row's 64 weights from 8 bytes of sign bits with
/// `emitQ1Unpack` (4 u16 loads -> 16 u32 of ±1). Those loads must stay u16:
/// a q1_0 block is 18 bytes, so `block + 2 + h*8` is only ever 2-byte aligned
/// (its alignment alternates with the block parity), and a u32 or v4 load there
/// is misaligned for half the blocks.
///
/// Requires cols % 256 == 0, rows % 128 == 0, and `n` padded to a multiple of 128
/// with the padding zero-filled (see `opMatmulQuantMmqPipe`). Entry `mmq_pipe_q1_0`.
pub fn buildMmqPipeQ1_0(alloc: std.mem.Allocator) ![:0]u8 {
    const BM = 128;
    const BN = 128;
    const kstep = 64;
    const KS = kstep / 32; // 32-k substeps (== q8_1 activation blocks) per slab
    const MT = 4;
    const NT = 8;
    // Shared rows are padded to 80 bytes, not the 64 they hold. The fragment
    // load has lane L read row `base + L/4` at word `ks*8 + L%4`, so with a
    // 64-byte (16-word) stride the 32 lanes touch only 8 of the 32 banks, a
    // 4-way bank conflict on every fragment load, and there are 32 of them per
    // substep. At a 20-word stride the row term is `20*gid mod 32` =
    // {0,20,8,28,16,4,24,12}, eight distinct multiples of 4, so adding `tf` 0..3
    // covers all 32 banks exactly once: conflict-free.
    //
    // This is the PADDING alternative to an XOR swizzle, and it is the right one
    // here: at kstep=64 a row is only 16 words, so the usual `(row&7)<<4` swizzle
    // would cross into the next row, and the `(row&3)<<4` mask that does fit still
    // leaves 2-way conflicts because gid 4..7 alias gid 0..3. It also beats
    // `ldmatrix`, which on sm_86 is `.b16` only (awkward for an int8 fragment) and
    // would save just ~4% of the instruction stream.
    const stride = 80;
    const ATILE = BM * stride;
    const BTILE = BN * stride;
    const ASC = BM * 4; // one f32 `d` per row (constant across the slab)
    const BSC = BN * KS * 4; // one f32 `da` per column per substep
    const B_OFF = ATILE;
    const ASC_OFF = ATILE + BTILE;
    const BSC_OFF = ASC_OFF + ASC;
    // One buffer's worth of shared. The pipeline holds TWO (see the slab loop).
    const SH_HALF = BSC_OFF + BSC;
    const SH = 2 * SH_HALF;

    var b = ptx.Builder.init(alloc);
    defer b.deinit();

    const acc = try b.regs(.f32, MT * NT * 4);
    const af = try b.regs(.b32, MT * 4);
    const bf = try b.regs(.b32, NT * 2);
    const ct = try b.regs(.b32, 4); // mma destination (C operand is the zero quad)
    const zq = try b.regs(.b32, 4); // permanently zero
    const rsc = try b.regs(.f32, MT * 2); // per-mi: `d` for rows gid and gid+8
    const csc = try b.regs(.f32, 2); // per-nj: `da` for cols tf*2 and tf*2+1

    const rd_w = try b.reg(.b64);
    const rd_x = try b.reg(.b64);
    const rd_y = try b.reg(.b64);
    const r_rows = try b.reg(.b32);
    const r_cols = try b.reg(.b32);
    const r_n = try b.reg(.b32);
    const f_scale = try b.reg(.f32);
    try b.linef("ld.param.u64 {s}, [p_w];", .{rd_w});
    try b.linef("ld.param.u64 {s}, [p_x];", .{rd_x});
    try b.linef("ld.param.u64 {s}, [p_y];", .{rd_y});
    try b.linef("ld.param.u32 {s}, [p_rows];", .{r_rows});
    try b.linef("ld.param.u32 {s}, [p_cols];", .{r_cols});
    try b.linef("ld.param.u32 {s}, [p_n];", .{r_n});
    try b.linef("ld.param.f32 {s}, [p_scale];", .{f_scale});
    const nz = try wnoise.Scratch.init(&b, "p_nsig", "p_nseq");
    try b.linef("cvta.to.global.u64 {s}, {s};", .{ rd_w, rd_w });
    try b.linef("cvta.to.global.u64 {s}, {s};", .{ rd_x, rd_x });
    try b.linef("cvta.to.global.u64 {s}, {s};", .{ rd_y, rd_y });

    const r_t = try b.reg(.b32);
    const r_lane = try b.reg(.b32);
    const r_warp = try b.reg(.b32);
    const r_wm = try b.reg(.b32);
    const r_wn = try b.reg(.b32);
    const r_gid = try b.reg(.b32);
    const r_tf = try b.reg(.b32);
    const r_row0 = try b.reg(.b32);
    const r_col0 = try b.reg(.b32);
    const r_smem = try b.reg(.b32);
    const r_nblk = try b.reg(.b32);
    const r_rb = try b.reg(.b32);
    const r_bpt = try b.reg(.b32);
    const r_l1 = try b.reg(.b32);
    const r_l2 = try b.reg(.b32);
    const tm = try b.regs(.b32, 8);
    const rdt = try b.regs(.b64, 4);

    try b.linef("mov.u32 {s}, smem;", .{r_smem});
    try b.linef("mov.u32 {s}, %tid.x;", .{r_t});
    try b.linef("and.b32 {s}, {s}, 31;", .{ r_lane, r_t });
    try b.linef("shr.u32 {s}, {s}, 5;", .{ r_warp, r_t });
    try b.linef("and.b32 {s}, {s}, 1;", .{ r_wm, r_warp });
    try b.linef("shr.u32 {s}, {s}, 1;", .{ r_wn, r_warp });
    try b.linef("shr.u32 {s}, {s}, 2;", .{ r_gid, r_lane });
    try b.linef("and.b32 {s}, {s}, 3;", .{ r_tf, r_lane });
    try b.linef("mov.u32 {s}, %ctaid.y;", .{r_row0});
    try b.linef("shl.b32 {s}, {s}, 7;", .{ r_row0, r_row0 });
    try b.linef("mov.u32 {s}, %ctaid.x;", .{r_col0});
    try b.linef("shl.b32 {s}, {s}, 7;", .{ r_col0, r_col0 });
    try b.linef("shr.u32 {s}, {s}, 7;", .{ r_nblk, r_cols }); // q1_0 blocks per row
    try b.linef("mul.lo.u32 {s}, {s}, 18;", .{ r_rb, r_nblk }); // row bytes
    try b.linef("shr.u32 {s}, {s}, 5;", .{ r_bpt, r_cols }); // q8 blocks per token
    try b.linef("mov.u32 {s}, 0x11100100;", .{r_l1});
    try b.linef("mov.u32 {s}, 0x000001FF;", .{r_l2});

    // Activation qs region (no sums region: q1_0 needs no min term).
    const rd_qs = try b.reg(.b64);
    try b.linef("mul.lo.u32 {s}, {s}, {s};", .{ tm[0], r_n, r_bpt });
    try b.linef("mul.wide.u32 {s}, {s}, 4;", .{ rd_qs, tm[0] });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd_qs, rd_x, rd_qs });

    // Staging identities: one thread per A row and per B column (BM=BN=128=nthreads).
    const rd_wrow = try b.reg(.b64);
    const rd_bcol = try b.reg(.b64);
    const r_gcol = try b.reg(.b32);
    try b.linef("add.u32 {s}, {s}, {s};", .{ tm[0], r_row0, r_t });
    try b.linef("mul.wide.u32 {s}, {s}, {s};", .{ rd_wrow, tm[0], r_rb });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd_wrow, rd_w, rd_wrow });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_gcol, r_col0, r_t });
    try b.linef("mul.wide.u32 {s}, {s}, {s};", .{ rd_bcol, r_gcol, r_cols });
    try b.linef("add.s64 {s}, {s}, {s};", .{ rd_bcol, rd_qs, rd_bcol });

    // Shared destinations for this thread's staged row/column.
    const r_adst = try b.reg(.b32);
    const r_bdst = try b.reg(.b32);
    const r_ascd = try b.reg(.b32);
    const r_bscd = try b.reg(.b32);
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_adst, r_t, stride });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_adst, r_adst, r_smem });
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_bdst, r_t, stride });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_bdst, r_bdst, r_smem });
    try b.linef("add.u32 {s}, {s}, {d};", .{ r_bdst, r_bdst, B_OFF });
    try b.linef("shl.b32 {s}, {s}, 2;", .{ r_ascd, r_t });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_ascd, r_ascd, r_smem });
    try b.linef("add.u32 {s}, {s}, {d};", .{ r_ascd, r_ascd, ASC_OFF });
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_bscd, r_t, KS * 4 });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_bscd, r_bscd, r_smem });
    try b.linef("add.u32 {s}, {s}, {d};", .{ r_bscd, r_bscd, BSC_OFF });

    // Fragment-load bases (pipe's use_ldmatrix=false layout).
    const r_asl = try b.reg(.b32);
    const r_bsl = try b.reg(.b32);
    try b.linef("shl.b32 {s}, {s}, 6;", .{ tm[0], r_wm });
    try b.linef("add.u32 {s}, {s}, {s};", .{ tm[0], tm[0], r_gid });
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_asl, tm[0], stride });
    try b.linef("shl.b32 {s}, {s}, 2;", .{ tm[1], r_tf });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_asl, r_asl, tm[1] });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_asl, r_asl, r_smem });
    try b.linef("shl.b32 {s}, {s}, 6;", .{ tm[0], r_wn });
    try b.linef("add.u32 {s}, {s}, {s};", .{ tm[0], tm[0], r_gid });
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_bsl, tm[0], stride });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_bsl, r_bsl, tm[1] });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_bsl, r_bsl, r_smem });
    try b.linef("add.u32 {s}, {s}, {d};", .{ r_bsl, r_bsl, B_OFF });

    // Scale-read bases: row (wm*64 + mi*16 + gid), col (wn*64 + nj*8 + tf*2).
    const r_ascr = try b.reg(.b32);
    const r_bscr = try b.reg(.b32);
    try b.linef("shl.b32 {s}, {s}, 6;", .{ tm[0], r_wm });
    try b.linef("add.u32 {s}, {s}, {s};", .{ tm[0], tm[0], r_gid });
    try b.linef("shl.b32 {s}, {s}, 2;", .{ r_ascr, tm[0] });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_ascr, r_ascr, r_smem });
    try b.linef("add.u32 {s}, {s}, {d};", .{ r_ascr, r_ascr, ASC_OFF });
    try b.linef("shl.b32 {s}, {s}, 6;", .{ tm[0], r_wn });
    try b.linef("shl.b32 {s}, {s}, 1;", .{ tm[1], r_tf });
    try b.linef("add.u32 {s}, {s}, {s};", .{ tm[0], tm[0], tm[1] });
    try b.linef("mul.lo.u32 {s}, {s}, {d};", .{ r_bscr, tm[0], KS * 4 });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_bscr, r_bscr, r_smem });
    try b.linef("add.u32 {s}, {s}, {d};", .{ r_bscr, r_bscr, BSC_OFF });

    for (acc) |r| try b.linef("mov.f32 {s}, 0f00000000;", .{r});
    for (zq) |r| try b.linef("mov.u32 {s}, 0;", .{r});

    // ---- slab loop: cp.async double-buffered software pipeline -------------
    //
    // The single-buffered version this replaces measured 19% of the kernel in
    // EXPOSED global-load latency: staging wrote shared, `bar.sync`d, computed,
    // `bar.sync`d again, so nothing overlapped the ~500-cycle loads. Removing the
    // staging entirely (garbage output, timing only) gave 80.4 TOPS against 65.0
    // with it, that measurement is what justified this rewrite, and the fold is
    // NOT the limiter (cutting it 4x was worth only +10%).
    //
    // Three things make it fit:
    //   - B goes global -> shared with `cp.async`, so its 16 staging registers
    //     disappear. At 254 registers there was no headroom for prefetch state
    //     otherwise; cp.async pays for itself before any latency is hidden.
    //   - A cannot use cp.async (its bytes are transformed by the prmt decode),
    //     so its raw u16s are prefetched into REGISTERS a slab ahead and decoded
    //     into shared after the compute that hides their latency.
    //   - The slab loop is unrolled 2x so the buffer parity is COMPILE-TIME, and
    //     every shared offset stays an immediate (`buf * SH_HALF`). `cols % 256 == 0`
    //     makes `cols/kstep` a multiple of 4, so nslab is always even.
    //
    // One `bar.sync` per slab instead of two, and the prefetch index is CLAMPED to
    // the last slab rather than branched on: the extra fetch is garbage that is
    // never consumed, and clamping keeps the address in bounds.
    const r_i = try b.reg(.b32);
    const r_nslab = try b.reg(.b32);
    const r_last = try b.reg(.b32);
    const r_pf = try b.reg(.b32); // clamped prefetch slab index
    const pr = try b.regs(.pred, 2);
    const ar = try b.regs(.b32, 4); // A's prefetched raw sign words
    const h16 = try b.regs(.b16, 2);
    const f_ad = try b.reg(.f32); // A's prefetched d
    const f_bd = try b.regs(.f32, 2); // B's prefetched scales
    const fs = try b.regs(.f32, 4);
    const un = try b.regs(.b32, 2);
    const us = try b.regs(.b32, 4);
    const uv = try b.regs(.b32, 4);

    try b.linef("shr.u32 {s}, {s}, 6;", .{ r_nslab, r_cols }); // cols/kstep
    try b.linef("add.u32 {s}, {s}, -1;", .{ r_last, r_nslab });

    // Issue the global side of slab `r_pf` into buffer `buf`: A's raw words into
    // registers, B straight into shared with cp.async.
    const prefetch = struct {
        fn emit(bb: *ptx.Builder, buf: usize, args: anytype) !void {
            const off = buf * args.sh_half;
            // A: block = slab/2, half = slab&1; qs is only 2-byte aligned.
            try bb.linef("shr.u32 {s}, {s}, 1;", .{ args.tm[0], args.r_pf });
            try bb.linef("and.b32 {s}, {s}, 1;", .{ args.tm[1], args.r_pf });
            try bb.linef("mul.lo.u32 {s}, {s}, 18;", .{ args.tm[2], args.tm[0] });
            try bb.linef("cvt.u64.u32 {s}, {s};", .{ args.rdt[0], args.tm[2] });
            try bb.linef("add.s64 {s}, {s}, {s};", .{ args.rdt[1], args.rd_wrow, args.rdt[0] });
            try bb.linef("ld.global.b16 {s}, [{s}];", .{ args.h16[0], args.rdt[1] }); // d
            try bb.linef("shl.b32 {s}, {s}, 3; add.u32 {s}, {s}, 2;", .{ args.tm[3], args.tm[1], args.tm[3], args.tm[3] });
            try bb.linef("cvt.u64.u32 {s}, {s};", .{ args.rdt[0], args.tm[3] });
            try bb.linef("add.s64 {s}, {s}, {s};", .{ args.rdt[2], args.rdt[1], args.rdt[0] });
            for (0..4) |j| try bb.linef("ld.global.u16 {s}, [{s}+{d}];", .{ args.ar[j], args.rdt[2], j * 2 });
            try bb.linef("cvt.f32.f16 {s}, {s};", .{ args.f_ad, args.h16[0] });
            // `rdt[1]` is still this block's base; B reuses it below.
            try wnoise.emitJitter(bb, args.nz, args.f_ad, args.rdt[1], args.rd_w, .d);
            // B: 64 bytes per column, global -> shared, no registers.
            try bb.linef("shl.b32 {s}, {s}, 6;", .{ args.tm[0], args.r_pf }); // slab*kstep
            try bb.linef("cvt.u64.u32 {s}, {s};", .{ args.rdt[0], args.tm[0] });
            try bb.linef("add.s64 {s}, {s}, {s};", .{ args.rdt[1], args.rd_bcol, args.rdt[0] });
            for (0..4) |q4| try bb.linef("cp.async.ca.shared.global [{s}+{d}], [{s}+{d}], 16;", .{ args.r_bdst, off + q4 * 16, args.rdt[1], q4 * 16 });
            try bb.line("cp.async.commit_group;");
            // B's per-substep scales (tiny; plain loads, stored at commit).
            try bb.linef("mul.lo.u32 {s}, {s}, {d};", .{ args.tm[0], args.r_pf, args.ks });
            try bb.linef("mad.lo.u32 {s}, {s}, {s}, {s};", .{ args.tm[1], args.r_gcol, args.r_bpt, args.tm[0] });
            try bb.linef("mul.wide.u32 {s}, {s}, 4; add.s64 {s}, {s}, {s};", .{ args.rdt[0], args.tm[1], args.rdt[1], args.rd_x, args.rdt[0] });
            try bb.linef("ld.global.f32 {s}, [{s}];", .{ args.f_bd[0], args.rdt[1] });
            try bb.linef("ld.global.f32 {s}, [{s}+4];", .{ args.f_bd[1], args.rdt[1] });
        }
    }.emit;

    // Land the prefetched slab in buffer `buf`: decode A into shared, store both
    // scale sets, then wait for this buffer's cp.async and sync.
    const commit = struct {
        fn emit(bb: *ptx.Builder, buf: usize, args: anytype) !void {
            const off = buf * args.sh_half;
            for (0..4) |j| {
                try emitQ1Unpack(bb, args.ar[j], args.r_l1, args.r_l2, args.tm[4], args.un, args.us, args.uv);
                try bb.linef("st.shared.v4.u32 [{s}+{d}], {{{s}, {s}, {s}, {s}}};", .{ args.r_adst, off + j * 16, args.uv[0], args.uv[1], args.uv[2], args.uv[3] });
            }
            try bb.linef("st.shared.f32 [{s}+{d}], {s};", .{ args.r_ascd, off, args.f_ad });
            try bb.linef("st.shared.v2.f32 [{s}+{d}], {{{s}, {s}}};", .{ args.r_bscd, off, args.f_bd[0], args.f_bd[1] });
            try bb.line("cp.async.wait_group 0;");
            try bb.line("bar.sync 0;");
        }
    }.emit;

    // MT x NT mmas over the buffer's KS substeps, folding d*da per substep.
    const compute = struct {
        fn emit(bb: *ptx.Builder, buf: usize, args: anytype) !void {
            const off = buf * args.sh_half;
            var mi0: usize = 0;
            while (mi0 < args.mt) : (mi0 += 1) {
                try bb.linef("ld.shared.f32 {s}, [{s}+{d}];", .{ args.rsc[mi0 * 2 + 0], args.r_ascr, off + mi0 * 16 * 4 });
                try bb.linef("ld.shared.f32 {s}, [{s}+{d}];", .{ args.rsc[mi0 * 2 + 1], args.r_ascr, off + mi0 * 16 * 4 + 8 * 4 });
            }
            var ks: usize = 0;
            while (ks < args.ks) : (ks += 1) {
                var mi: usize = 0;
                while (mi < args.mt) : (mi += 1) {
                    const o = off + mi * 16 * args.stride + ks * 32;
                    try bb.linef("ld.shared.u32 {s}, [{s}+{d}];", .{ args.af[mi * 4 + 0], args.r_asl, o });
                    try bb.linef("ld.shared.u32 {s}, [{s}+{d}];", .{ args.af[mi * 4 + 1], args.r_asl, o + 8 * args.stride });
                    try bb.linef("ld.shared.u32 {s}, [{s}+{d}];", .{ args.af[mi * 4 + 2], args.r_asl, o + 16 });
                    try bb.linef("ld.shared.u32 {s}, [{s}+{d}];", .{ args.af[mi * 4 + 3], args.r_asl, o + 8 * args.stride + 16 });
                }
                var nj: usize = 0;
                while (nj < args.nt) : (nj += 1) {
                    const o = off + nj * 8 * args.stride + ks * 32;
                    try bb.linef("ld.shared.u32 {s}, [{s}+{d}];", .{ args.bf[nj * 2 + 0], args.r_bsl, o });
                    try bb.linef("ld.shared.u32 {s}, [{s}+{d}];", .{ args.bf[nj * 2 + 1], args.r_bsl, o + 16 });
                }
                nj = 0;
                while (nj < args.nt) : (nj += 1) {
                    const co = off + nj * 8 * args.ks * 4 + ks * 4;
                    try bb.linef("ld.shared.f32 {s}, [{s}+{d}];", .{ args.csc[0], args.r_bscr, co });
                    try bb.linef("ld.shared.f32 {s}, [{s}+{d}];", .{ args.csc[1], args.r_bscr, co + args.ks * 4 });
                    mi = 0;
                    while (mi < args.mt) : (mi += 1) {
                        try bb.linef("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{{s},{s},{s},{s}}}, {{{s},{s},{s},{s}}}, {{{s},{s}}}, {{{s},{s},{s},{s}}};", .{
                            args.ct[0],          args.ct[1],          args.ct[2],          args.ct[3],
                            args.af[mi * 4 + 0], args.af[mi * 4 + 1], args.af[mi * 4 + 2], args.af[mi * 4 + 3],
                            args.bf[nj * 2 + 0], args.bf[nj * 2 + 1], args.zq[0],          args.zq[1],
                            args.zq[2],          args.zq[3],
                        });
                        const a = args.acc[(mi * args.nt + nj) * 4 ..][0..4];
                        const rows2 = [_]usize{ 0, 0, 1, 1 };
                        const cols2 = [_]usize{ 0, 1, 0, 1 };
                        for (0..4) |ci| {
                            try bb.linef("cvt.rn.f32.s32 {s}, {s};", .{ args.fs[0], args.ct[ci] });
                            try bb.linef("mul.f32 {s}, {s}, {s};", .{ args.fs[1], args.rsc[mi * 2 + rows2[ci]], args.csc[cols2[ci]] });
                            try bb.linef("fma.rn.f32 {s}, {s}, {s}, {s};", .{ a[ci], args.fs[1], args.fs[0], a[ci] });
                        }
                    }
                }
            }
        }
    }.emit;

    const A = .{
        .sh_half = SH_HALF,
        .ks = KS,
        .kstep = kstep,
        .stride = stride,
        .mt = MT,
        .nt = NT,
        .tm = tm,
        .rdt = rdt,
        .r_pf = r_pf,
        .nz = nz,
        .rd_w = rd_w,
        .rd_wrow = rd_wrow,
        .rd_bcol = rd_bcol,
        .h16 = h16,
        .ar = ar,
        .f_ad = f_ad,
        .f_bd = f_bd,
        .r_bdst = r_bdst,
        .r_adst = r_adst,
        .r_ascd = r_ascd,
        .r_bscd = r_bscd,
        .r_gcol = r_gcol,
        .r_bpt = r_bpt,
        .rd_x = rd_x,
        .r_l1 = r_l1,
        .r_l2 = r_l2,
        .un = un,
        .us = us,
        .uv = uv,
        .r_ascr = r_ascr,
        .r_asl = r_asl,
        .r_bsl = r_bsl,
        .r_bscr = r_bscr,
        .rsc = rsc,
        .csc = csc,
        .af = af,
        .bf = bf,
        .ct = ct,
        .zq = zq,
        .acc = acc,
        .fs = fs,
    };

    // prologue: slab 0 -> buffer 0, then start slab 1 into buffer 1.
    try b.linef("mov.u32 {s}, 0;", .{r_pf});
    try prefetch(&b, 0, A);
    try commit(&b, 0, A);
    try b.linef("mov.u32 {s}, 1; min.u32 {s}, {s}, {s};", .{ r_pf, r_pf, r_pf, r_last });
    try prefetch(&b, 1, A);

    const lp = try b.newLabel("slab");
    try b.linef("mov.u32 {s}, 0;", .{r_i});
    try b.label(lp);
    try compute(&b, 0, A);
    try commit(&b, 1, A);
    try b.linef("add.u32 {s}, {s}, 2; min.u32 {s}, {s}, {s};", .{ r_pf, r_i, r_pf, r_pf, r_last });
    try prefetch(&b, 0, A);
    try compute(&b, 1, A);
    try commit(&b, 0, A);
    try b.linef("add.u32 {s}, {s}, 3; min.u32 {s}, {s}, {s};", .{ r_pf, r_i, r_pf, r_pf, r_last });
    try prefetch(&b, 1, A);
    try b.linef("add.u32 {s}, {s}, 2;", .{ r_i, r_i });
    try b.linef("setp.lt.u32 {s}, {s}, {s};", .{ pr[1], r_i, r_nslab });
    try b.linef("@{s} bra {s};", .{ pr[1], lp });
    _ = pr[0];
    // ---- store: y[col*rows + row] -----------------------------------------
    const r_crow = try b.reg(.b32);
    const r_ccol = try b.reg(.b32);
    try b.linef("shl.b32 {s}, {s}, 6;", .{ r_crow, r_wm });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_crow, r_crow, r_row0 });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_crow, r_crow, r_gid });
    try b.linef("shl.b32 {s}, {s}, 6;", .{ r_ccol, r_wn });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_ccol, r_ccol, r_col0 });
    try b.linef("shl.b32 {s}, {s}, 1;", .{ tm[0], r_tf });
    try b.linef("add.u32 {s}, {s}, {s};", .{ r_ccol, r_ccol, tm[0] });
    var mi2: usize = 0;
    while (mi2 < MT) : (mi2 += 1) {
        var nj2: usize = 0;
        while (nj2 < NT) : (nj2 += 1) {
            const a = acc[(mi2 * NT + nj2) * 4 ..][0..4];
            const rowoff = [_]usize{ 0, 0, 8, 8 };
            const coloff = [_]usize{ 0, 1, 0, 1 };
            for (0..4) |ci| {
                try b.linef("add.u32 {s}, {s}, {d};", .{ tm[1], r_crow, mi2 * 16 + rowoff[ci] });
                try b.linef("add.u32 {s}, {s}, {d};", .{ tm[2], r_ccol, nj2 * 8 + coloff[ci] });
                try b.linef("mad.lo.u32 {s}, {s}, {s}, {s};", .{ tm[3], tm[2], r_rows, tm[1] });
                try b.linef("mul.wide.u32 {s}, {s}, 4;", .{ rdt[0], tm[3] });
                try b.linef("add.s64 {s}, {s}, {s};", .{ rdt[0], rd_y, rdt[0] });
                try b.linef("mul.f32 {s}, {s}, {s};", .{ fs[0], a[ci], f_scale });
                try b.linef("st.global.f32 [{s}], {s};", .{ rdt[0], fs[0] });
            }
        }
    }

    const shared_decl = try alloc.print(".shared .align 16 .b8 smem[{d}];", .{SH});
    defer alloc.free(shared_decl);
    return b.build(
        "mmq_pipe_q1_0",
        mmq_params,
        shared_decl,
    );
}

/// Validate the block-quant weight decode against the CPU pipeline it reproduces:
/// ggml dequant -> convrot rotate -> per-row absmax scale -> round-half-away quantize.
/// Runs the whole-row prep and the chunked decode as the GEMMs call them, since what a
/// chunked kernel gets wrong is their disagreement over the scale it takes as input.
pub fn blockQDecodeTest(ctx: *Context, io: anytype, stdout: anytype) !void {
    _ = io;
    const convrot = @import("tp_ops").convrot;
    const quants = @import("tp_core").quants;
    const DT = @import("tp_core").dtype.DType;
    if (!quants.have_ggml) {
        try stdout.print("built without ggml; no reference quantizer\n", .{});
        return;
    }
    quants.ensureGgmlInit();

    const Case = struct { dt: DT, blk: PrepBlock, bits: usize, rows: usize, cols: usize };
    const cases = [_]Case{
        .{ .dt = .q2_k, .blk = .q2_k, .bits = 8, .rows = 128, .cols = 6144 },
        .{ .dt = .q2_k, .blk = .q2_k, .bits = 4, .rows = 128, .cols = 6144 },
        .{ .dt = .q2_k, .blk = .q2_k, .bits = 4, .rows = 128, .cols = 16384 },
        // The two arms that were already live, as the control: a harness that
        // flags the new one has to pass these.
        .{ .dt = .q4_k, .blk = .q4_k, .bits = 8, .rows = 128, .cols = 6144 },
        .{ .dt = .q8_0, .blk = .q8_0, .bits = 8, .rows = 128, .cols = 6144 },
    };

    var prng = std.Random.DefaultPrng.init(31);
    const rand = prng.random();
    for (cases) |c| {
        const maxq: f32 = if (c.bits == 8) 127.0 else 7.0;
        const minc: i32 = if (c.bits == 8) -128 else -8;
        const maxc: i32 = if (c.bits == 8) 127 else 7;
        const per_word = 32 / c.bits;
        const chunk: usize = if (c.cols % 2048 == 0) 2048 else 1024;
        const gid: u32 = @intCast(quants.ggmlType(c.dt).?);
        const row_bytes = c.blk.bytesFor(c.cols);

        // A realistic weight: normal, with a scattered heavy tail, which is what
        // makes one scale per row a real question rather than a formality.
        const wf = try gpa.alloc(f32, c.rows * c.cols);
        defer gpa.free(wf);
        for (wf) |*v| v.* = rand.floatNorm(f32) * 0.02;
        for (0..c.rows * c.cols / 512) |_| wf[rand.uintLessThan(usize, wf.len)] *= 30;

        const packed_w = try gpa.alloc(u8, c.rows * row_bytes);
        defer gpa.free(packed_w);
        for (0..c.rows) |r| {
            _ = try quants.raw.quantizeChunk(gid, wf[r * c.cols ..][0..c.cols], packed_w[r * row_bytes ..][0..row_bytes], 1, c.cols, null);
        }

        var dw = try ctx.alloc(packed_w.len);
        defer ctx.free(&dw);
        try ctx.upload(dw, packed_w);
        var dq = try ctx.alloc(c.rows * c.cols / per_word * 4);
        defer ctx.free(&dq);
        var ds = try ctx.alloc(c.rows * 4);
        defer ctx.free(&ds);

        const shb = prepSharedBytes(c.cols, false);
        const prep_ptx = try buildPrep(gpa, c.cols, if (c.bits == 4) .s4 else .s8, .f32, c.blk, 0, true, false, .{});
        defer gpa.free(prep_ptx);
        var pmod = try ctx.loadModule(prep_ptx);
        defer pmod.unload(ctx);
        const f_prep = try pmod.getFunction(ctx, if (c.bits == 4) "bqprep4" else "bqprep");
        try ctx.setMaxDynamicShared(f_prep, shb);

        const dec_ptx = try buildPrep(gpa, c.cols, if (c.bits == 4) .s4 else .s8, .f32, c.blk, chunk, true, false, .{});
        defer gpa.free(dec_ptx);
        var dmod = try ctx.loadModule(dec_ptx);
        defer dmod.unload(ctx);
        const f_dec = try dmod.getFunction(ctx, if (c.bits == 4) "bqdec4" else "bqdec");
        try ctx.setMaxDynamicShared(f_dec, prepSharedBytes(chunk, false));

        var pw = dw.ptr;
        var pq = dq.ptr;
        var ps = ds.ptr;
        var params = [_]?*anyopaque{ @ptrCast(&pw), @ptrCast(&pq), @ptrCast(&ps) };
        try ctx.launch(f_prep, .{ @intCast(c.rows), 1, 1 }, .{ 256, 1, 1 }, @intCast(shb), &params);
        try ctx.launch(f_dec, .{ @intCast(c.rows * (c.cols / chunk)), 1, 1 }, .{ 256, 1, 1 }, @intCast(prepSharedBytes(chunk, false)), &params);

        const sg = try gpa.alloc(u8, c.rows * 4);
        defer gpa.free(sg);
        try ctx.download(ds, sg);
        const scale_gpu: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, sg));
        const qg = try gpa.alloc(u8, c.rows * c.cols / per_word * 4);
        defer gpa.free(qg);
        try ctx.download(dq, qg);

        const row = try gpa.alloc(f32, c.cols);
        defer gpa.free(row);
        var bad_scale: usize = 0;
        var off_by_one: usize = 0;
        var worse: usize = 0;
        for (0..c.rows) |r| {
            quants.dequantSlice(c.dt, packed_w[r * row_bytes ..][0..row_bytes], 0, c.cols, row);
            convrot.rotate(row);
            var amax: f32 = 0;
            for (row) |v| amax = @max(amax, @abs(v));
            const sc = @max(amax / maxq, 1e-12);
            if (@abs(sc - scale_gpu[r]) > 1e-6 * @max(sc, 1e-9)) {
                if (bad_scale < 3) try stdout.print("  scale[{d}]: gpu {d} cpu {d}\n", .{ r, scale_gpu[r], sc });
                bad_scale += 1;
            }
            for (0..c.cols) |k| {
                const fr = row[k] / sc;
                const q: i32 = @intFromFloat(std.math.clamp(@trunc(fr + std.math.copysign(@as(f32, 0.5), fr)), @as(f32, @floatFromInt(minc)), @as(f32, @floatFromInt(maxc))));
                const word = qg[(r * c.cols + k) / per_word * 4 ..][0..4];
                const w32 = std.mem.readInt(u32, word, .little);
                const shift: u5 = @intCast((k % per_word) * c.bits);
                const raw_code: u32 = (w32 >> shift) & (@as(u32, 1) << @intCast(c.bits)) - 1;
                const got: i32 = if (c.bits == 8) @as(i8, @bitCast(@as(u8, @truncate(raw_code)))) else @as(i4, @bitCast(@as(u4, @truncate(raw_code))));
                const d = @abs(got - q);
                if (d == 1) off_by_one += 1;
                if (d > 1) {
                    if (worse < 5) try stdout.print("  [{d},{d}]: gpu {d} cpu {d} (v {d}, sc {d})\n", .{ r, k, got, q, row[k], sc });
                    worse += 1;
                }
            }
        }
        const total = c.rows * c.cols;
        try stdout.print(
            "{t} -> int{d} {d}x{d}: {d} bad scales, {d} off-by-one ({d:.4}%), {d} worse\n",
            .{ c.dt, c.bits, c.rows, c.cols, bad_scale, off_by_one, 100.0 * @as(f64, @floatFromInt(off_by_one)) / @as(f64, @floatFromInt(total)), worse },
        );
        // An off-by-one is a tie landing either side of the f32 division; a
        // layout error is not off by one, it is off by the whole value.
        if (bad_scale != 0 or worse != 0 or off_by_one * 1000 > total) return error.CudaError;
    }
    try stdout.print("block-quant decode OK\n", .{});
}

test "the activation prep's rotation covers every group" {
    // The FWHT gives each of 256 threads `prepButterflyIters` butterflies per
    // pass, and there are `(cols / 256) * 64` to do. Rounding DOWN leaves part of
    // the row unrotated: no error, no assert, just a GEMM in the wrong basis.
    //
    // This was live: `ngroups * 64 / 256` truncates whenever `cols % 1024 != 0`.
    // Every width in the engine at the time happened to be a multiple of 1024, so
    // nothing caught it until MiniMax H3's 5376-wide hidden, where 21 groups
    // needed 5.25 iterations, got 5, and every linear reading that width was 22%
    // wrong.
    const widths = [_]usize{
        1024, 2048, 2560, 3072, 5120, 6144, 8192, 14336, 16384, 25600,
        5376, // MiniMax H3's hidden: 21 groups, the case that was broken
        7168, // its attention inner width
        28672,
    };
    for (widths) |cols| {
        const groups = cols / 256;
        const needed = groups * 64;
        const iters = prepButterflyIters(cols);
        errdefer std.debug.print("cols={d} groups={d} needed={d} iters={d}\n", .{ cols, groups, needed, iters });
        // Every butterfly must be reachable by some thread on some iteration.
        try std.testing.expect(iters * 256 >= needed);
        // ...and not wastefully many: one extra iteration at most.
        try std.testing.expect((iters - 1) * 256 < needed);
    }
    // The specific case, spelled out: truncation would have given 5.
    try std.testing.expectEqual(@as(usize, 6), prepButterflyIters(5376));
    try std.testing.expectEqual(@as(usize, 24 * 64 / 256), prepButterflyIters(6144));
}

test "the prep's global row staging is a drop-in for the shared one" {
    // Structural, because the two must differ in exactly one way: where the row
    // lives. The numeric equivalence is checked on the device by
    // `minimax-h3-cuda-test TP_H3_GLOBAL_PREP=1`, which runs a width that FITS in
    // shared both ways and requires the two to agree to the last bit.
    const ta = std.testing.allocator;

    // Only the fixed 1280-byte scratch stays in shared, whatever the width -- which
    // is the whole point: H3's 25600-wide `down_proj` needs 102400 bytes of row and
    // sm_86 allows 101376 in total.
    try std.testing.expectEqual(@as(usize, 1280), prepSharedBytes(25600, true));
    try std.testing.expectEqual(@as(usize, 25600 * 4 + 1280), prepSharedBytes(25600, false));
    try std.testing.expect(prepNeedsGlobalStage(25600, 101376));
    try std.testing.expect(!prepNeedsGlobalStage(25024, 101376));

    var fixed_shared: ?usize = null;
    var prev_shared: usize = 0;
    for ([_]usize{ 1024, 5120, 8192, 25600 }) |cols| {
        errdefer std.debug.print("cols {d}\n", .{cols});
        const shared = try buildPrep(ta, cols, .s8, .f32, .none, 0, true, false, .{});
        defer ta.free(shared);
        const global = try buildPrep(ta, cols, .s8, .f32, .none, 0, true, true, .{});
        defer ta.free(global);

        // The extra parameter exists on one and not the other.
        try std.testing.expect(std.mem.find(u8, global, "p_rot") != null);
        try std.testing.expect(std.mem.find(u8, shared, "p_rot") == null);

        // The claim that matters: the global variant's SHARED traffic does not grow
        // with the width, because the only thing left there is the fixed 256-float
        // abs-max reduction and the scale slot. The shared variant's does, since
        // every row access is one. Counting instructions rather than naming a number
        // states the property instead of a snapshot of it.
        const g_sh = std.mem.count(u8, global, "shared.f32");
        const s_sh = std.mem.count(u8, shared, "shared.f32");
        try std.testing.expect(g_sh < s_sh);
        if (fixed_shared) |n| {
            try std.testing.expectEqual(n, g_sh);
        } else fixed_shared = g_sh;
        try std.testing.expect(s_sh > prev_shared);
        prev_shared = s_sh;

        // ...and the row traffic the shared one did in shared, the global one does
        // in global: the difference in shared accesses shows up as global ones.
        const g_gl = std.mem.count(u8, global, "global.f32");
        const s_gl = std.mem.count(u8, shared, "global.f32");
        try std.testing.expectEqual(s_sh - g_sh, g_gl - s_gl);
    }
}

test "flash attention builds at every head width and dtype it accepts" {
    // The 128-wide kernel's three tiles must fit the 48 KiB of static shared a
    // launch gets without opting in, or the module would load and every launch fail.
    const ta = std.testing.allocator;
    for ([_]usize{ 64, 128 }) |hd| for ([_]Dt{ .f16, .bf16 }) |in_dt| for ([_]Dt{ .f32, .f16, .bf16 }) |out_dt| {
        errdefer std.debug.print("hd {d} in {t} out {t}\n", .{ hd, in_dt, out_dt });
        const s = try buildFlashAttn(ta, hd, in_dt, out_dt);
        defer ta.free(s);
        const decl = std.mem.find(u8, s, "smem[") orelse return error.TestUnexpectedResult;
        const end = std.mem.findScalarPos(u8, s, decl, ']') orelse return error.TestUnexpectedResult;
        try std.testing.expect(try std.fmt.parseInt(usize, s[decl + 5 .. end], 10) <= 48 * 1024);
        // Q@K and P@V: (hd/16 * 4 + 4 * hd/16) ldmatrix steps, two MMAs each.
        try std.testing.expectEqual(hd / 16 * 4 * 2 * 2, std.mem.count(u8, s, "mma.sync"));
    };
    try std.testing.expect(!flashAttnHd(80) and !flashAttnHd(256));
}

test "the nvf4 GEMM and its prep target the sm_120 family" {
    const a = std.testing.allocator;
    const g = try buildIgemmPipe(a, 64, true, .nvf4, true, .f32);
    defer a.free(g);
    try std.testing.expect(std.mem.startsWith(u8, g, ".version 8.8\n.target sm_120f\n"));
    try std.testing.expect(std.mem.find(u8, g, "kind::mxf4nvf4.block_scale.scale_vec::4X") != null);
    inline for (.{ .f32, .f16, .bf16 }) |dt| {
        const p = try buildNvf4Prep(a, dt);
        defer a.free(p);
        try std.testing.expect(std.mem.startsWith(u8, p, ".version 8.8\n.target sm_120f\n"));
    }
}
