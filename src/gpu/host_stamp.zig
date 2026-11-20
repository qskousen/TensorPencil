//! A fingerprint of the host bytes a pointer-keyed device cache uploaded, checked on every
//! hit in safety-checked builds. Both backends' weight caches key on the host address, so
//! an entry whose owner freed or rewrote its bytes without evicting it serves the old
//! upload to whatever lands at that address next; this turns that into a panic at the hit.
//!
//! Only a bounded head and tail are hashed: a hit must not fault a whole mmapped weight in
//! (the CUDA `WeightReader` path exists to avoid exactly that), and a check costing a full
//! read of every weight per forward would make ReleaseSafe runs unusable.
//!
//! A hit of another length is the common stale case, not an edge: a freed 768-wide bias
//! whose address goes to a 512-wide one. `prefix` holds a hash of every power-of-two
//! prefix up to `head`, so such a hit is compared over the longest prefix both cover.

const std = @import("std");
const static_data = @import("tp_core").static_data;

pub const enabled = @import("build_options").cache_check orelse std.debug.runtime_safety;

/// Bytes hashed from the start, and from the end when the lengths agree. A vector up to
/// `head + tail` bytes (a 5120-wide f32 norm) is covered whole.
const head = 16 << 10;
const tail = 4 << 10;

/// Prefix lengths 1, 2, 4, ... `head`.
const ladder = std.math.log2_int(usize, head) + 1;

pub const Stamp = if (enabled) struct {
    len: usize = 0,
    head: u64 = 0,
    tail: u64 = 0,
    /// `prefix[k]` hashes the first `2^k` bytes, for `2^k <= len`.
    prefix: [ladder]u64 = @splat(0),
} else struct {};

/// Taken as an entry is cached, so it also refuses bytes in the binary's static data: no
/// model's eviction covers those, so their device copy would outlive every model. A
/// constant table goes through `constBuffer` instead, and a fixture's weights get a heap
/// copy.
pub fn take(bytes: []const u8) Stamp {
    if (!enabled) return .{};
    if (static_data.contains(bytes)) std.debug.panic(
        "a pointer-keyed device cache was handed {d} bytes of static data at 0x{x}; " ++
            "upload a constant table with `constBuffer`, or give the data a heap copy",
        .{ bytes.len, @intFromPtr(bytes.ptr) },
    );
    var s: Stamp = .{ .len = bytes.len, .head = hashHead(bytes, bytes.len), .tail = hashTail(bytes) };
    for (&s.prefix, 0..) |*p, k| {
        const n = @as(usize, 1) << @intCast(k);
        if (n > bytes.len) break;
        p.* = hashPrefix(bytes[0..n]);
    }
    return s;
}

/// Whether `bytes`, the slice a cache hit was asked for, still holds what `s` was taken
/// from. A hit may ask for a different length than was uploaded (a sub-slice sharing the
/// start, or a cache that serves a larger entry to a shorter request): then the longest
/// power-of-two prefix both cover is compared.
pub fn matches(s: Stamp, bytes: []const u8) bool {
    if (!enabled) return true;
    if (bytes.len == s.len) return hashHead(bytes, s.len) == s.head and hashTail(bytes) == s.tail;
    const n: usize = @min(bytes.len, s.len, head);
    if (n == 0) return true;
    const k = std.math.log2_int(usize, n);
    return hashPrefix(bytes[0 .. @as(usize, 1) << k]) == s.prefix[k];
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

fn hashPrefix(bytes: []const u8) u64 {
    return std.hash.Wyhash.hash(2, bytes);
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
    try std.testing.expect(matches(s, buf[0..100]));
    buf[10] = 4;
    try std.testing.expect(!matches(s, buf[0 .. 2 * head]));
    try std.testing.expect(!matches(s, buf[0..100]));
}

test "a short entry served to a shorter request at a recycled address is caught" {
    if (!enabled) return error.SkipZigTest;
    // A 768-wide f32 bias freed with its model, then a 512-wide one at the same address:
    // the hit asks for 2048 of the 3072 bytes uploaded.
    var old: [768]f32 = undefined;
    for (&old, 0..) |*v, i| v.* = @floatFromInt(i);
    const s = take(std.mem.sliceAsBytes(&old));
    try std.testing.expect(matches(s, std.mem.sliceAsBytes(old[0..512])));
    for (old[0..512], 0..) |*v, i| v.* = -@as(f32, @floatFromInt(i)) - 1;
    try std.testing.expect(!matches(s, std.mem.sliceAsBytes(old[0..512])));
    try std.testing.expect(!matches(s, std.mem.sliceAsBytes(old[0..1])));
}
