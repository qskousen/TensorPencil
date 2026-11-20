//! Classifier-free guidance's two forwards run block by block in lockstep: each block
//! runs for every conditioning (a lane) before the next block starts, so a weight a
//! squeezed cache streams is fetched once per step instead of once per forward.
//!
//! Only the state a forward carries from one block to the next is per lane, named by the
//! family workspace's `lane_fields`; a block's own scratch is shared. Lane 0's state lives
//! in the workspace and every other lane's in a spare workspace value holding only its
//! lane fields, and selecting a lane swaps the two sets of handles, so the adapters and
//! kernels never know lanes exist. Each lane runs the kernels it would run alone on the
//! shapes it would have alone, which keeps the output the two forwards' bit for bit and,
//! unlike a batch of two, needs no padding when the conditionings differ in length.
//!
//! A lane field may trade buffer handles with a shared field inside a block (`cur` and
//! `alt` ping-pong), so a family must size the two identically.

const std = @import("std");

/// The most conditionings one lockstep forward takes.
pub const max_lanes = 2;

/// Whether lockstep pays: it costs the spare lanes' bytes, which come out of what the
/// cache can pin and so stream once a step, and saves one forward's streamed weights.
pub fn worthIt(stream_per_forward: u64, lane_bytes: u64) bool {
    return stream_per_forward > lane_bytes;
}

/// The lanes of one forward: an adapter per lane, all over one workspace `ws`.
pub fn Lanes(comptime D: type, comptime Ws: type) type {
    return struct {
        ds: []const D,
        ws: *Ws,
        /// Lane `i`'s fields while it is not selected, at `i - 1`.
        spare: []Ws,
        active: usize = 0,

        const Self = @This();

        /// Put lane `i`'s state in `ws`.
        pub fn select(self: *Self, i: usize) void {
            if (i == self.active) return;
            if (self.active > 0) swap(Ws, self.ws, &self.spare[self.active - 1]);
            if (i > 0) swap(Ws, self.ws, &self.spare[i - 1]);
            self.active = i;
        }

        /// `f(d, args...)` for every lane in order.
        pub fn each(self: *Self, comptime f: anytype, args: anytype) !void {
            for (self.ds, 0..) |d, i| {
                self.select(i);
                try @call(.auto, f, .{d} ++ args);
            }
        }
    };
}

/// Exchange `Ws.lane_fields` between `a` and `b`.
pub fn swap(comptime Ws: type, a: *Ws, b: *Ws) void {
    inline for (Ws.lane_fields) |name| std.mem.swap(@FieldType(Ws, name), &@field(a, name), &@field(b, name));
}

test "lockstep lanes keep their own carried state and match running each lane alone" {
    // A toy forward: `acc` is carried between blocks, `tmp` is a block's own scratch, and
    // each block ping-pongs `acc` with `alt` the way the UNet does `cur` and `alt`.
    const Ws = struct {
        acc: i64 = 0,
        alt: i64 = 0,
        tmp: i64 = 0,
        pub const lane_fields = .{"acc"};
    };
    const D = struct {
        ws: *Ws,
        k: i64,
        fn block(d: @This(), step: i64) !void {
            d.ws.tmp = d.ws.acc * 3 + step * d.k;
            d.ws.alt = d.ws.tmp - d.k;
            std.mem.swap(i64, &d.ws.acc, &d.ws.alt);
        }
    };
    const blocks = 7;
    const ks = [_]i64{ 5, -2 };

    var alone: [2]i64 = undefined;
    for (ks, &alone) |k, *o| {
        var ws: Ws = .{ .acc = 1 };
        for (0..blocks) |s| try D.block(.{ .ws = &ws, .k = k }, @intCast(s));
        o.* = ws.acc;
    }

    var ws: Ws = .{ .acc = 1 };
    var spare = [_]Ws{.{ .acc = 1 }};
    const ds = [_]D{ .{ .ws = &ws, .k = ks[0] }, .{ .ws = &ws, .k = ks[1] } };
    var ls: Lanes(D, Ws) = .{ .ds = &ds, .ws = &ws, .spare = &spare };
    for (0..blocks) |s| try ls.each(D.block, .{@as(i64, @intCast(s))});
    var got: [2]i64 = undefined;
    for (&got, 0..) |*o, i| {
        ls.select(i);
        o.* = ws.acc;
    }
    ls.select(0);
    errdefer std.debug.print("alone {any}, lockstep {any}\n", .{ alone, got });
    try std.testing.expectEqualSlices(i64, &alone, &got);
    try std.testing.expectEqual(alone[1], spare[0].acc);
}

test "lockstep pays only while a forward streams more than the spare lanes take" {
    try std.testing.expect(!worthIt(0, 90 << 20));
    try std.testing.expect(!worthIt(90 << 20, 90 << 20));
    try std.testing.expect(worthIt(1 << 30, 90 << 20));
}
