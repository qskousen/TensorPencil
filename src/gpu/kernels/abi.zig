//! The entry-point calling convention and resource declarations every SPIR-V
//! kernel uses. The compiler emits each buffer's layout (Block, Offset,
//! ArrayStride) and binding from these; nothing is decorated by hand.

const std = @import("std");

/// The workgroup size is a placeholder: `spv.withLocalSize` overwrites it at load
/// with the size the Vulkan side picks for the device.
pub const kernel: std.lang.CallingConvention = .{ .spirv_kernel = .{ .x = 1, .y = 1, .z = 1 } };

/// A storage buffer's contents: one runtime-sized array, so no module declares an
/// element count (a fixed array of 4 GiB or more wraps a driver's 32-bit size).
pub fn Buffer(comptime T: type) type {
    return extern struct { data: @SpirvType(.{ .runtime_array = T }) };
}

/// The storage buffer of `T` elements at `binding` of descriptor set 0. Two
/// declarations may share a binding to view it at two element types.
pub fn buffer(comptime T: type, comptime name: []const u8, comptime binding: u32) *addrspace(.storage_buffer) Buffer(T) {
    return @extern(*addrspace(.storage_buffer) Buffer(T), .{ .name = name, .decoration = .{ .descriptor = .{ .set = 0, .binding = binding } } });
}

/// The module's push-constant block.
pub fn pushConstants(comptime T: type, comptime name: []const u8) *addrspace(.push_constant) T {
    return @extern(*addrspace(.push_constant) T, .{ .name = name });
}
