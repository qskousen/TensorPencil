//! CUDA compute backend (pure Zig: runtime-loaded driver + hand-emitted PTX).
//!
//! The Vulkan path (`gpu/context.zig`) hits three NVIDIA-only structural
//! ceilings, a 48 KB shared-memory cap, no `cp.async`, and opaque coopmat
//! lowering. This backend goes through the CUDA Driver API and JITs
//! hand-written PTX, unlocking >48 KB dynamic shared (`cuFuncSetAttribute`),
//! `cp.async` global->shared overlap, and explicit `mma.sync` IMMA tiling.
//!
//! Phase 1 goal: a hand-PTX int8 GEMM that beats the Vulkan
//! ~85 TOPS baseline, validated bit-for-bit against the same CPU oracle as
//! `gpu-i8-test`. Kept behind its own CLI (`cuda-test` / `cuda-i8-test`); the
//! Vulkan path stays the portable default.

const std = @import("std");

pub const cu = @import("cuda/cu.zig");
pub const ptx = @import("cuda/ptx.zig");
pub const kernels = @import("cuda/kernels.zig");
pub const sage = @import("cuda/sage.zig");
pub const elt = @import("cuda/elt.zig");
pub const wnoise = @import("cuda/wnoise.zig");
pub const context = @import("cuda/context.zig");
pub const Context = context.Context;
pub const Buffer = context.Buffer;
pub const backend = @import("cuda/backend.zig");
pub const shared_weights = @import("cuda/shared_weights.zig");
pub const Backend = backend.Backend;
/// The weight-only int GEMM's rotation split and row decodes, the math its dual
/// kernels run, for host tests.
pub const wo_math = @import("kernels/dual/convrot.zig");

/// cuBLASLt / cuDNN bindings for the library-backed `--backend cuda` (Phase 2):
/// dlopen'd closed math libraries, same loading mechanism as the driver.
pub const cublaslt = @import("cuda/cublaslt.zig");
pub const cudnn = @import("cuda/cudnn.zig");

test {
    _ = cu;
    _ = ptx;
    _ = kernels;
    // `elt` and `wnoise` hold PURE tests (the PTX kernel strings and the noise
    // hash), and a file whose tests nothing references does not run at all.
    _ = elt;
    _ = wnoise;
    _ = context;
    _ = backend;
    _ = shared_weights;
    _ = cublaslt;
    _ = cudnn;
}
