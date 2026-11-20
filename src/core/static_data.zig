//! Whether a host address lies in a loaded image's static data (a comptime table, an
//! `@embedFile`, a global): memory no allocator owns and nothing frees. The pointer-keyed
//! device caches refuse such bytes in safety-checked builds, since no model's eviction
//! covers them. ELF targets walk every loaded object's `PT_LOAD` segments, Windows reads
//! the executable's image extent, and anything else answers false ("unknown").
const std = @import("std");
const builtin = @import("builtin");

/// Whether this target can answer at all; `contains` is false everywhere when it cannot.
pub const supported = switch (builtin.object_format) {
    .elf => builtin.link_libc or builtin.os.tag == .linux,
    .coff => builtin.os.tag == .windows,
    else => false,
};

/// Whether `bytes` starts inside a loaded image (executable or shared object).
pub fn contains(bytes: []const u8) bool {
    if (bytes.len == 0) return false;
    const addr = @intFromPtr(bytes.ptr);
    if (comptime !supported) return false;
    return switch (builtin.object_format) {
        .elf => inElf(addr),
        .coff => inPe(addr),
        else => unreachable,
    };
}

fn inElf(addr: usize) bool {
    const Hit = error{Hit};
    std.posix.dl_iterate_phdr(addr, Hit, struct {
        fn visit(info: *std.posix.dl_phdr_info, _: usize, a: usize) Hit!void {
            for (info.phdr[0..info.phnum]) |ph| {
                if (ph.type != .LOAD) continue;
                const lo = info.addr + ph.vaddr;
                if (a >= lo and a < lo + ph.memsz) return error.Hit;
            }
        }
    }.visit) catch return true;
    return false;
}

/// The executable's own image only: the engine's statics live there, not in a DLL.
fn inPe(addr: usize) bool {
    const base: [*]const u8 = @ptrCast(std.os.windows.peb().ImageBaseAddress);
    const nt = std.mem.readInt(u32, base[0x3c..][0..4], .little);
    // SizeOfImage sits at the same offset in the PE32 and PE32+ optional headers.
    const size = std.mem.readInt(u32, base[nt + 0x50 ..][0..4], .little);
    const lo = @intFromPtr(base);
    return addr >= lo and addr < lo + size;
}

const rodata_table = [_]f32{ 1, 2, 3, 4 };
var data_global: [16]u8 = @splat(7);

test "static tables and globals are static data; heap and stack are not" {
    if (!supported) return error.SkipZigTest;
    try std.testing.expect(contains(std.mem.sliceAsBytes(&rodata_table)));
    try std.testing.expect(contains(&data_global));
    try std.testing.expect(contains(@embedFile("static_data.zig")));
    const local: [4]f32 = @splat(1);
    try std.testing.expect(contains(std.mem.sliceAsBytes(&local)));

    const heap = try std.testing.allocator.alloc(u8, 64);
    defer std.testing.allocator.free(heap);
    try std.testing.expect(!contains(heap));
    const big = try std.testing.allocator.alloc(u8, 8 << 20);
    defer std.testing.allocator.free(big);
    try std.testing.expect(!contains(big));
    var stack: [32]u8 = undefined;
    std.mem.doNotOptimizeAway(&stack);
    try std.testing.expect(!contains(&stack));
    try std.testing.expect(!contains(std.mem.sliceAsBytes(rodata_table[0..0])));
}
