//! First-touch weight pinning, one policy over both backends' weight caches. A forward
//! walks its weights in the same order every time, which defeats plain LRU completely
//! (each weight is evicted just before it is read again), so under a budget the only
//! lever is pinning what fits and streaming the rest.
//!
//! A cache taking part has `pin_budget`, `pinned_bytes`, `pin_floor`, `min_weights`,
//! `budget_override` and `max_weight_bytes` fields, and `memGetInfo()` / `deviceUsed()`.
//! It drops a pin only through a demotion, which also lowers `pin_budget` to what stays
//! pinned so the next touch streams instead of re-pinning.

const std = @import("std");

/// Room `pinMeasured` leaves for streamed weights, in units of the largest weight: the
/// one in use, the next, and slack for the deferred frees.
pub const stream_window_weights = 4;

/// Claim a pin for a newly cached `size`-byte weight: true while the claims fit under
/// `pin_budget` and, with `pin_floor` set, live free VRAM stays above the floor after it.
/// The cap is set before the working set exists and is blind to other processes, so the
/// floor is the physical backstop; an unknown reading streams the weight, since a pin is
/// the thing eviction will not undo.
pub fn claim(c: anytype, size: u64) bool {
    if (c.pinned_bytes + size > c.pin_budget) return false;
    if (c.pin_floor != 0) {
        const mi = c.memGetInfo() orelse return false;
        if (mi.free < size + c.pin_floor) return false;
    }
    c.pinned_bytes += size;
    return true;
}

/// Raise the pin cap to what the budget holds beside a measured `working_set`, a
/// `margin` and a few weights of streaming room; the new cap, or null when it would
/// not rise. Room a cap set before the first forward over-reserved can only hold
/// streamed weights, which the fixed walk evicts before reaching them again, so it
/// saves no upload until a re-uploaded weight pins into it. Never lowered; an
/// over-commit is what the budget ceiling's demotion rung is for.
pub fn pinMeasured(c: anytype, working_set: u64, margin: u64) ?u64 {
    if (c.min_weights or c.pin_budget == std.math.maxInt(u64)) return null;
    const total = if (c.budget_override > 0)
        c.budget_override
    else if (c.memGetInfo()) |mi| mi.free + c.deviceUsed() else return null;
    const cap = total -| (working_set + margin + stream_window_weights * c.max_weight_bytes);
    if (cap <= c.pin_budget) return null;
    c.pin_budget = cap;
    // The floor stood in for a working set not yet allocated; it is now.
    c.pin_floor = @min(c.pin_floor, margin);
    return cap;
}

/// Account a pinned weight of `size` bytes leaving the cache to make room: it streams
/// from now on, and the cap drops with it.
pub fn demote(c: anytype, size: u64) void {
    c.pinned_bytes -|= size;
    c.pin_budget = @min(c.pin_budget, c.pinned_bytes);
}

/// Whether the cache may demote pins at all: an LLM pins every weight (`maxInt`) and
/// must never stream them.
pub fn demotable(c: anytype) bool {
    return c.pin_budget != std.math.maxInt(u64);
}

const Fake = struct {
    pin_budget: u64 = 0,
    pinned_bytes: u64 = 0,
    pin_floor: u64 = 0,
    min_weights: bool = false,
    budget_override: u64 = 0,
    max_weight_bytes: u64 = 0,
    free: ?u64 = null,
    used: u64 = 0,

    const MemInfo = struct { free: u64 };
    fn memGetInfo(f: *const Fake) ?MemInfo {
        return .{ .free = f.free orelse return null };
    }
    fn deviceUsed(f: *const Fake) u64 {
        return f.used;
    }
};

test "claim stops at the cap and at the live floor" {
    var f: Fake = .{ .pin_budget = 100 };
    try std.testing.expect(claim(&f, 60));
    try std.testing.expect(!claim(&f, 50));
    try std.testing.expect(claim(&f, 40));
    try std.testing.expectEqual(@as(u64, 100), f.pinned_bytes);

    f = .{ .pin_budget = 1000, .pin_floor = 30, .free = 100 };
    try std.testing.expect(claim(&f, 70));
    try std.testing.expect(!claim(&f, 71));
    f.free = null;
    try std.testing.expect(!claim(&f, 1));
}

test "pinMeasured raises the cap to the budget less the working set, margin and window" {
    var f: Fake = .{ .pin_budget = 100, .pin_floor = 500, .budget_override = 10_000, .max_weight_bytes = 50 };
    const cap = pinMeasured(&f, 3000, 200) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u64, 10_000 - 3000 - 200 - stream_window_weights * 50), cap);
    try std.testing.expectEqual(cap, f.pin_budget);
    try std.testing.expectEqual(@as(u64, 200), f.pin_floor);
    try std.testing.expectEqual(@as(?u64, null), pinMeasured(&f, 3000, 200));

    // No budget: the card's free VRAM plus what we already hold.
    f = .{ .free = 4000, .used = 1000 };
    try std.testing.expectEqual(@as(?u64, 4000 + 1000 - 2000 - 100), pinMeasured(&f, 2000, 100));

    f = .{ .pin_budget = std.math.maxInt(u64), .budget_override = 10_000 };
    try std.testing.expectEqual(@as(?u64, null), pinMeasured(&f, 0, 0));
    f = .{ .min_weights = true, .budget_override = 10_000 };
    try std.testing.expectEqual(@as(?u64, null), pinMeasured(&f, 0, 0));
}

test "demote lowers the cap to what stays pinned" {
    var f: Fake = .{ .pin_budget = 1000, .pinned_bytes = 800 };
    demote(&f, 300);
    try std.testing.expectEqual(@as(u64, 500), f.pinned_bytes);
    try std.testing.expectEqual(@as(u64, 500), f.pin_budget);
    try std.testing.expect(!claim(&f, 1));
}
