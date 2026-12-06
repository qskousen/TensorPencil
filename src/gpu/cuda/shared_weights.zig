//! One device copy of a checkpoint weight for every CUDA backend in the process.
//!
//! The chat LLM and the image pipeline each run their own `Backend`, which is
//! its own CUDA context, so a model loaded as both (Beers chats and paints with
//! one trunk) would otherwise hold its weights on the card twice. A raw weight
//! upload is keyed by where its bytes sit in the checkpoint file
//! (`tp_core.file_origin`), and a backend that misses its own cache adopts the
//! buffer another backend already uploaded.
//!
//! A shared buffer is VMM memory (`cuMemCreate` + `cuMemMap`), not `cuMemAlloc`:
//! destroying a context frees every `cuMemAlloc` it made, even while another
//! context still reads it, while a VMM allocation lives until its last mapping
//! is released. The last holder frees it, whichever context made it. Both
//! allocators round to the same 2 MB pages, so a weight under one granule stays
//! on the plain allocator.
//!
//! Every holder charges the full bytes to its own `device_used`, so each backend's
//! budget, pinning and eviction arithmetic stays what it was. The sum across
//! backends then counts a shared weight once per holder; `doubleCounted` is the
//! excess, which whoever sums the backends against one card subtracts once.

const std = @import("std");
const cu = @import("cu.zig");
const FileId = @import("tp_core").file_origin.FileId;
const Context = @import("context.zig").Context;
const Error = @import("context.zig").Error;

pub const Key = struct {
    file: FileId,
    offset: u64,
    len: u64,
    dev: cu.CUdevice,
};

/// One VMM allocation: `va` bytes reserved and mapped at `ptr`.
pub const Alloc = struct {
    ptr: cu.CUdeviceptr,
    va: usize,
    handle: cu.CUmemGenericAllocationHandle,
};

/// Reserve and map `len` bytes, rounded up to the context's VMM granularity.
/// Charges nothing; the caller charges what it holds.
pub fn create(ctx: *Context, len: usize) Error!Alloc {
    const va = std.mem.alignForward(usize, len, ctx.vmm_granularity);
    const ptr = try ctx.vmmReserve(va);
    errdefer _ = ctx.api.cuMemAddressFree.?(ptr, va);
    const h = try ctx.vmmMap(ptr, 0, va);
    return .{ .ptr = ptr, .va = va, .handle = h };
}

/// No device work may still read `a`.
pub fn destroy(ctx: *Context, a: Alloc) void {
    ctx.vmmUnmap(a.ptr, a.va, a.va, &.{a.handle});
}

pub const Table = struct {
    const Entry = struct { key: Key, alloc: Alloc, refs: u32 };

    entries: std.ArrayList(Entry) = .empty,
    lock: std.atomic.Value(bool) = .init(false),

    fn acquire(self: *Table) void {
        while (self.lock.cmpxchgWeak(false, true, .acquire, .monotonic) != null) std.atomic.spinLoopHint();
    }

    fn release(self: *Table) void {
        self.lock.store(false, .release);
    }

    /// Take a reference to the buffer published under `key`, if there is one.
    pub fn adopt(self: *Table, key: Key) ?cu.CUdeviceptr {
        self.acquire();
        defer self.release();
        for (self.entries.items) |*e| if (std.meta.eql(e.key, key)) {
            e.refs += 1;
            return e.alloc.ptr;
        };
        return null;
    }

    /// Publish `a`, filled with `key`'s bytes, holding one reference. When another
    /// backend published the same key first, takes a reference to that one instead
    /// and returns it; the caller then destroys `a`. Null when bookkeeping cannot
    /// grow: `a` stays the caller's own, unshared.
    pub fn publish(self: *Table, key: Key, a: Alloc) ?cu.CUdeviceptr {
        self.acquire();
        defer self.release();
        for (self.entries.items) |*e| if (std.meta.eql(e.key, key)) {
            e.refs += 1;
            return e.alloc.ptr;
        };
        self.entries.append(std.heap.smp_allocator, .{ .key = key, .alloc = a, .refs = 1 }) catch return null;
        return a.ptr;
    }

    pub const Drop = union(enum) {
        /// Not a published buffer: the caller frees it as its own.
        not_shared,
        /// Another backend still holds it.
        held,
        /// That was the last reference: the caller destroys this.
        last: Alloc,
    };

    pub fn drop(self: *Table, ptr: cu.CUdeviceptr) Drop {
        self.acquire();
        defer self.release();
        for (self.entries.items, 0..) |*e, i| if (e.alloc.ptr == ptr) {
            e.refs -= 1;
            if (e.refs > 0) return .held;
            const a = e.alloc;
            _ = self.entries.swapRemove(i);
            return .{ .last = a };
        };
        return .not_shared;
    }

    /// Bytes counted more than once across the holders' `device_used`.
    pub fn doubleCounted(self: *Table) u64 {
        self.acquire();
        defer self.release();
        var n: u64 = 0;
        for (self.entries.items) |e| n += (e.refs - 1) * e.key.len;
        return n;
    }
};

/// The process's table, which every CUDA backend shares.
pub var table: Table = .{};

/// Bytes the CUDA backends' `deviceUsed()` sum counts more than once.
pub fn doubleCounted() u64 {
    return table.doubleCounted();
}

test "a second holder adopts, and the last one out gets the allocation back" {
    var t: Table = .{};
    defer t.entries.deinit(std.heap.smp_allocator);
    const k: Key = .{ .file = .{ .inode = 1, .size = 100, .mtime = 3 }, .offset = 8, .len = 4 << 20, .dev = 0 };
    const a: Alloc = .{ .ptr = 0x1000, .va = 4 << 20, .handle = 5 };
    try std.testing.expectEqual(@as(?cu.CUdeviceptr, null), t.adopt(k));
    try std.testing.expectEqual(@as(?cu.CUdeviceptr, 0x1000), t.publish(k, a));
    try std.testing.expectEqual(@as(u64, 0), t.doubleCounted());
    try std.testing.expectEqual(@as(?cu.CUdeviceptr, 0x1000), t.adopt(k));
    try std.testing.expectEqual(@as(u64, 4 << 20), t.doubleCounted());
    // Another offset, device or file is another weight.
    var other = k;
    other.dev = 1;
    try std.testing.expectEqual(@as(?cu.CUdeviceptr, null), t.adopt(other));
    try std.testing.expectEqual(Table.Drop.held, t.drop(0x1000));
    try std.testing.expectEqual(@as(u64, 0), t.doubleCounted());
    try std.testing.expectEqual(Table.Drop{ .last = a }, t.drop(0x1000));
    try std.testing.expectEqual(Table.Drop.not_shared, t.drop(0x1000));
    try std.testing.expectEqual(@as(?cu.CUdeviceptr, null), t.adopt(k));
}

test "publishing a key someone published first hands back theirs" {
    var t: Table = .{};
    defer t.entries.deinit(std.heap.smp_allocator);
    const k: Key = .{ .file = .{ .inode = 2, .size = 100, .mtime = 3 }, .offset = 0, .len = 2 << 20, .dev = 0 };
    _ = t.publish(k, .{ .ptr = 0x2000, .va = 2 << 20, .handle = 1 });
    try std.testing.expectEqual(@as(?cu.CUdeviceptr, 0x2000), t.publish(k, .{ .ptr = 0x3000, .va = 2 << 20, .handle = 2 }));
    try std.testing.expectEqual(Table.Drop.not_shared, t.drop(0x3000));
    try std.testing.expectEqual(Table.Drop.held, t.drop(0x2000));
}
