//! What a one-off device forward (a tower, an encoder, a device check) must leave as it
//! found once its owner's host buffers are evicted: every device byte outside the scratch
//! buffers, exactly, and no scratch grown. Scratch is apart because one that grew is freed
//! whole, so the total alone can hide a held buffer behind a freed one. The backend's
//! constant tables (`constBuffer`) count as scratch: shared by every model, owned by none.

const std = @import("std");
const Context = @import("context.zig").Context;
const Backend = @import("cuda.zig").Backend;

pub const Held = struct {
    used: u64,
    scratch: u64,

    pub fn ofVk(ctx: *const Context) Held {
        return .{ .used = ctx.device_used, .scratch = ctx.scratchBytes() };
    }

    pub fn ofCuda(be: *Backend) Held {
        return .{ .used = be.deviceUsed(), .scratch = be.scratchBytes() };
    }

    /// Device bytes outside the scratch that `now` holds beyond `before`.
    pub fn heldBytes(before: Held, now: Held) i64 {
        return @as(i64, @intCast(now.used - now.scratch)) - @as(i64, @intCast(before.used - before.scratch));
    }

    pub fn ok(before: Held, now: Held) bool {
        return before.heldBytes(now) == 0 and now.scratch <= before.scratch;
    }

    pub fn report(before: Held, now: Held, out: *std.Io.Writer, name: []const u8, bad: *bool) !void {
        try out.print("{s:<9} held after {d} B, scratch {d} -> {d} B\n", .{ name, before.heldBytes(now), before.scratch, now.scratch });
        if (!before.ok(now)) bad.* = true;
    }

    /// For a test: fails, printing both sides, unless `ok`.
    pub fn expectOk(before: Held, now: Held) !void {
        errdefer std.debug.print("held after {d} B, scratch {d} -> {d} B\n", .{ before.heldBytes(now), before.scratch, now.scratch });
        try std.testing.expect(before.ok(now));
    }
};
