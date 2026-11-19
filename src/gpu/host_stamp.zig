//! A fingerprint of the host bytes a pointer-keyed device cache uploaded, checked on every
//! hit in safety-checked builds. Both backends' weight caches key on the host address, so
//! an entry whose owner freed or rewrote its bytes without evicting it serves the old
//! upload to whatever lands at that address next; this turns that into a panic at the hit.
//!
//! Only a bounded head and tail are hashed: a hit must not fault a whole mmapped weight in
//! (the CUDA `WeightReader` path exists to avoid exactly that), and a check costing a full
//! read of every weight per forward would make ReleaseSafe runs unusable.

const std = @import("std");

pub const enabled = @import("build_options").cache_check orelse std.debug.runtime_safety;

/// Bytes hashed from the start, and from the end when the lengths agree. A vector up to
/// `head + tail` bytes (a 5120-wide f32 norm) is covered whole.
const head = 16 << 10;
const tail = 4 << 10;

pub const Stamp = if (enabled) struct {
    len: usize = 0,
    head: u64 = 0,
    tail: u64 = 0,
} else struct {};

pub fn take(bytes: []const u8) Stamp {
    if (!enabled) return .{};
    return .{ .len = bytes.len, .head = hashHead(bytes, bytes.len), .tail = hashTail(bytes) };
}

/// Whether `bytes`, the slice a cache hit was asked for, still holds what `s` was taken
/// from. A hit may ask for a different length than was uploaded (a sub-slice sharing the
/// start, or a cache that serves a larger entry to a shorter request): then only the head
/// both cover is compared, and a short sub-slice of a short vector goes unchecked.
pub fn matches(s: Stamp, bytes: []const u8) bool {
    if (!enabled) return true;
    if (bytes.len == s.len) return hashHead(bytes, s.len) == s.head and hashTail(bytes) == s.tail;
    const n = @min(bytes.len, s.len);
    if (n < head) return true;
    return hashHead(bytes, n) == s.head;
}

/// Panic when a hit's host bytes no longer match the upload it would be served.
pub fn check(s: Stamp, bytes: []const u8, cache: []const u8) void {
    if (!enabled) return;
    if (matches(s, bytes)) return;
    std.debug.panic(
        "{s} hit at 0x{x} ({d} bytes, uploaded {d}): the host bytes changed since the upload. " ++
            "An owner freed or rewrote a buffer the cache keys on without evicting it, so the device " ++
            "copy is stale; evict it before the free, or give the data a device buffer of its own.",
        .{ cache, @intFromPtr(bytes.ptr), bytes.len, s.len },
    );
}

fn hashHead(bytes: []const u8, len: usize) u64 {
    return std.hash.Wyhash.hash(0, bytes[0..@min(len, head)]);
}

fn hashTail(bytes: []const u8) u64 {
    if (bytes.len <= head) return 0;
    return std.hash.Wyhash.hash(1, bytes[bytes.len - @min(bytes.len - head, tail) ..]);
}

test "a stamp matches its own bytes and catches a rewrite anywhere it covers" {
    if (!enabled) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    for ([_]usize{ 4, 1000, head, head + tail, 1 << 20 }) |n| {
        const buf = try gpa.alloc(u8, n);
        defer gpa.free(buf);
        for (buf, 0..) |*b, i| b.* = @truncate(i *% 31 +% 7);
        const s = take(buf);
        try std.testing.expect(matches(s, buf));
        // First byte, last byte, and the end of the head window.
        for ([_]usize{ 0, n - 1, @min(n, head) - 1 }) |at| {
            buf[at] +%= 1;
            errdefer std.debug.print("n={d} at={d}\n", .{ n, at });
            try std.testing.expect(!matches(s, buf));
            buf[at] -%= 1;
        }
    }
}

test "a hit of another length compares the head both cover" {
    if (!enabled) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const buf = try gpa.alloc(u8, 3 * head);
    defer gpa.free(buf);
    @memset(buf, 3);
    const s = take(buf);
    try std.testing.expect(matches(s, buf[0 .. 2 * head]));
    buf[10] = 4;
    try std.testing.expect(!matches(s, buf[0 .. 2 * head]));
    // A sub-slice shorter than the head cannot be compared against the whole one.
    try std.testing.expect(matches(s, buf[0..100]));
}
