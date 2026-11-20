//! A device cache keyed by a host address, the shape of both backends' weight caches and
//! every side map beside them. Inserting through `put` stamps the host bytes and a hit
//! through `get` checks them (`host_stamp`); a backend evicts a host range by walking
//! its fields of this type (`fieldsOf`), so a new map is evicted with the rest by
//! construction, and `fieldsOf` refuses to compile while a map or list field of the
//! backend is neither this type nor named as keyed on something else.

const std = @import("std");
const host_stamp = @import("host_stamp.zig");

/// `ops.addr` is the host address a key names, the one range eviction compares, and
/// `ops.release` frees what an entry holds on the device once it is out of the map.
/// `V` carries its own `stamp: host_stamp.Stamp` field.
pub fn HostKeyed(comptime Owner: type, comptime K: type, comptime V: type, comptime ops: struct {
    addr: fn (K) usize,
    release: fn (*Owner, K, *V) void,
}) type {
    if (!@hasField(V, "stamp")) @compileError(@typeName(V) ++ " needs a `stamp: host_stamp.Stamp` field");
    return struct {
        const Self = @This();
        pub const host_keyed = true;

        /// For walks (LRU, accounting) and removals that do their own release. Insert
        /// with `put` and serve a hit through `get`: they are what stamp and check.
        map: std.AutoHashMapUnmanaged(K, V) = .empty,

        /// The entry under `key`, its host bytes checked against the upload. `bytes` is
        /// what the caller is about to be served for.
        pub fn get(self: *Self, key: K, bytes: []const u8, what: []const u8) ?*V {
            const v = self.map.getPtr(key) orelse return null;
            host_stamp.check(v.stamp, bytes, what);
            return v;
        }

        /// Cache `v`, uploaded from `bytes`, under `key`.
        pub fn put(self: *Self, gpa: std.mem.Allocator, key: K, bytes: []const u8, v: V) error{OutOfMemory}!void {
            var e = v;
            e.stamp = host_stamp.take(bytes);
            try self.map.put(gpa, key, e);
        }

        /// Room for `n` more `putAssumeCapacity` calls, for a caller that must not fail
        /// once it has committed to inserting.
        pub fn ensureUnusedCapacity(self: *Self, gpa: std.mem.Allocator, n: u32) error{OutOfMemory}!void {
            try self.map.ensureUnusedCapacity(gpa, n);
        }

        /// `put` into room reserved by `ensureUnusedCapacity`.
        pub fn putAssumeCapacity(self: *Self, key: K, bytes: []const u8, v: V) void {
            var e = v;
            e.stamp = host_stamp.take(bytes);
            self.map.putAssumeCapacity(key, e);
        }

        /// Release and drop the entry under `key`; false when there is none.
        pub fn remove(self: *Self, owner: *Owner, key: K) bool {
            var kv = self.map.fetchRemove(key) orelse return false;
            ops.release(owner, kv.key, &kv.value);
            return true;
        }

        pub fn anyIn(self: *const Self, lo: usize, hi: usize) bool {
            var it = self.map.keyIterator();
            while (it.next()) |k| if (inRange(k.*, lo, hi)) return true;
            return false;
        }

        /// Release every entry keyed on an address in `[lo, hi)`. The owner makes the
        /// device idle first.
        pub fn evictRange(self: *Self, owner: *Owner, lo: usize, hi: usize) void {
            // Collected in batches: the map cannot be removed from while iterated.
            var batch: [64]K = undefined;
            while (true) {
                var n: usize = 0;
                var it = self.map.keyIterator();
                while (it.next()) |k| if (inRange(k.*, lo, hi)) {
                    batch[n] = k.*;
                    n += 1;
                    if (n == batch.len) break;
                };
                for (batch[0..n]) |k| _ = self.remove(owner, k);
                if (n < batch.len) return;
            }
        }

        pub fn evictAll(self: *Self, owner: *Owner) void {
            var it = self.map.iterator();
            while (it.next()) |e| ops.release(owner, e.key_ptr.*, e.value_ptr);
            self.map.clearRetainingCapacity();
        }

        pub fn deinit(self: *Self, owner: *Owner, gpa: std.mem.Allocator) void {
            self.evictAll(owner);
            self.map.deinit(gpa);
        }

        fn inRange(k: K, lo: usize, hi: usize) bool {
            const a = ops.addr(k);
            return a >= lo and a < hi;
        }
    };
}

fn isHostKeyed(comptime F: type) bool {
    return @typeInfo(F) == .@"struct" and @hasDecl(F, "host_keyed");
}

/// A std hash map or list: what could hold entries keyed on a host address.
fn isCollection(comptime F: type) bool {
    if (@typeInfo(F) != .@"struct") return false;
    return @hasDecl(F, "getOrPut") or (@hasField(F, "items") and @hasField(F, "capacity"));
}

/// The map and list fields of `T` that are neither a `HostKeyed` nor named in `exempt`.
pub fn unclassified(comptime T: type, comptime exempt: []const []const u8) []const []const u8 {
    @setEvalBranchQuota(100_000);
    const info = @typeInfo(T).@"struct";
    for (exempt) |x| {
        if (!@hasField(T, x)) @compileError("`" ++ x ++ "` is listed as not host-keyed but is no field of " ++ @typeName(T));
    }
    var out: []const []const u8 = &.{};
    for (info.field_names, info.field_types) |name, F| {
        if (isHostKeyed(F) or !isCollection(F)) continue;
        for (exempt) |x| {
            if (std.mem.eql(u8, x, name)) break;
        } else out = out ++ &[_][]const u8{name};
    }
    return out;
}

/// The `HostKeyed` fields of `T`, for its eviction walks. `exempt` names every other map
/// or list field of `T`, each keyed on something that is not a host address.
pub fn fieldsOf(comptime T: type, comptime exempt: []const []const u8) []const []const u8 {
    const missing = unclassified(T, exempt);
    if (missing.len != 0) @compileError("`" ++ missing[0] ++ "` in " ++ @typeName(T) ++
        " is a map or list that is not a HostKeyed: make it one, or name it as not host-keyed");
    @setEvalBranchQuota(100_000);
    const info = @typeInfo(T).@"struct";
    var out: []const []const u8 = &.{};
    for (info.field_names, info.field_types) |name, F| {
        if (isHostKeyed(F)) out = out ++ &[_][]const u8{name};
    }
    return out;
}

const TestOwner = struct {
    released: u32 = 0,
    cache: Cache = .{},
    shapes: std.AutoHashMapUnmanaged(u32, u32) = .empty,
    list: std.ArrayList(u8) = .empty,

    const Entry = struct { val: u32, stamp: host_stamp.Stamp = .{} };
    const Cache = HostKeyed(TestOwner, usize, Entry, .{ .addr = addrOf, .release = release });

    fn addrOf(k: usize) usize {
        return k;
    }

    fn release(o: *TestOwner, _: usize, _: *Entry) void {
        o.released += 1;
    }
};

test "a map or list field that is neither a HostKeyed nor exempt is reported" {
    const got = comptime unclassified(TestOwner, &.{"shapes"});
    try std.testing.expectEqual(1, got.len);
    try std.testing.expectEqualStrings("list", got[0]);
    try std.testing.expectEqual(0, comptime unclassified(TestOwner, &.{ "shapes", "list" }).len);
    const keyed = comptime fieldsOf(TestOwner, &.{ "shapes", "list" });
    try std.testing.expectEqual(1, keyed.len);
    try std.testing.expectEqualStrings("cache", keyed[0]);
}

test "range eviction releases every entry keyed inside the range, past one batch" {
    const gpa = std.testing.allocator;
    var o: TestOwner = .{};
    defer o.cache.deinit(&o, gpa);
    const host = try gpa.alloc(u8, 300);
    defer gpa.free(host);
    @memset(host, 1);
    const base = @intFromPtr(host.ptr);
    for (0..300) |i| try o.cache.put(gpa, base + i, host[i..][0..1], .{ .val = @intCast(i) });
    o.cache.evictRange(&o, base + 50, base + 250);
    try std.testing.expectEqual(200, o.released);
    try std.testing.expectEqual(100, o.cache.map.count());
    try std.testing.expect(!o.cache.anyIn(base + 50, base + 250));
    try std.testing.expect(o.cache.get(base + 49, host[49..][0..1], "test") != null);
    try std.testing.expect(o.cache.get(base + 50, host[50..][0..1], "test") == null);
}
