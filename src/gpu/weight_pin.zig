//! First-touch weight pinning, one policy over both backends' weight caches. A forward
//! walks its weights in the same order every time, which defeats plain LRU completely
//! (each weight is evicted just before it is read again), so under a budget the only
//! lever is pinning what fits and streaming the rest.
//!
//! A cache taking part has `pin_budget`, `pinned_bytes`, `pin_floor`, `min_weights`,
//! `budget_override`, `max_weight_bytes`, `demotions` and `ws_peak` fields, and
//! `memGetInfo()` / `deviceUsed()` / `nonWeightBytes()`. It drops a pin only through a
//! demotion, which also lowers `pin_budget` to what stays pinned so the next touch streams
//! instead of re-pinning.

const std = @import("std");

/// Room `pinMeasured` leaves for streamed weights, in units of the largest weight: the
/// one in use, the next, and slack for the deferred frees.
pub const stream_window_weights = 4;

/// The attention scores scratch a forward may hold on either backend: `cap`, shrunk
/// under a `budget` (attention then runs in more head batches) and floored so one
/// head's plane still fits.
pub fn scratchCap(cap: u64, budget: u64) u64 {
    if (budget == 0) return cap;
    return @min(cap, @max(64 << 20, budget / 4));
}

/// A working set an earlier forward of the same shape measured, and the scratch cap
/// (`scratchCap`) it ran under.
pub const Measured = struct { bytes: u64, scratch_cap: u64 };

/// The working set to keep room for before a forward has run: a measured one, grown by
/// any rise in the scratch cap since, or with none, the scratch cap itself standing in
/// for the scratch and the activations both. A cap lowered by `d` cuts at most `d` of
/// scratch, so a measurement under a budget never plans below the unbudgeted set.
pub fn expectedWorkingSet(measured: ?Measured, scratch_cap: u64) u64 {
    const m = measured orelse return scratch_cap;
    return m.bytes + (scratch_cap -| m.scratch_cap);
}

/// Raise `ws_peak` to the device bytes held outside the weight cache now. Called after
/// every allocation that is not a weight's, the only thing that raises it; an allocation
/// for a weight not yet counted as cached would read as working set.
pub fn noteWorkingSet(c: anytype) void {
    c.ws_peak = @max(c.ws_peak, c.nonWeightBytes());
}

/// Start a new `ws_peak` window from what is held outside the weight cache now.
pub fn resetWorkingSetPeak(c: anytype) void {
    c.ws_peak = c.nonWeightBytes();
}

/// Free VRAM to keep beside the pins: the working set, a `margin`, and room to stream a
/// few weights through.
pub fn reserve(c: anytype, working_set: u64, margin: u64) u64 {
    return working_set + margin + stream_window_weights * c.max_weight_bytes;
}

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

/// The margin to keep past a working set: none under a budget, where an allocation the
/// budget refuses demotes a pin (no slower a step for it, measured on SDXL 1024 at
/// 5 GiB), and `margin` where the card itself binds and a refusal is an OOM. A margin
/// under a budget only keeps room that a fixed weight walk cannot use, so every byte of
/// it streams each step.
pub fn pinMargin(c: anytype, margin: u64) u64 {
    return if (c.budget_override > 0) 0 else margin;
}

/// Set the pin cap to what the budget holds beside a measured `working_set`, its
/// `pinMargin` and a few weights of streaming room; the new cap, or null when it is
/// unchanged. Room a cap set before the first forward over-reserved can only hold
/// streamed weights, which the fixed walk evicts before reaching them again, so it
/// saves no upload until a re-uploaded weight pins into it. So the cap only rises,
/// unless `lockstep_block` is set: a lockstep forward (`cfg_lanes`) reads each streamed
/// weight of a block again for every lane, which only a window that holds the block's
/// weights (`lockstep_block` bytes) serves from the cache (`lockstepRoom`).
/// The caller demotes the pins above a lowered cap.
pub fn pinMeasured(c: anytype, working_set: u64, margin: u64, lockstep_block: ?u64) ?u64 {
    if (c.min_weights or c.pin_budget == std.math.maxInt(u64)) return null;
    const total = if (c.budget_override > 0)
        c.budget_override
    else if (c.memGetInfo()) |mi| mi.free + c.deviceUsed() else return null;
    const cap = total -| (reserve(c, working_set, pinMargin(c, margin)) + lockstepRoom(c, lockstep_block orelse 0));
    if (cap == c.pin_budget or (cap < c.pin_budget and lockstep_block == null)) return null;
    c.pin_budget = cap;
    // The floor stood in for a working set not yet allocated; it is now. It keeps the
    // whole margin: it guards the card, which no budget demotion protects.
    c.pin_floor = @min(c.pin_floor, margin);
    return cap;
}

/// Window past `reserve`'s few weights that a lockstep forward needs: its largest block
/// and the next weight. CUDA's block-ahead prefetch wants a little more, which its budget
/// rung takes by demoting pins in the step after; reserving a second block only costs pins.
pub fn lockstepRoom(c: anytype, block: u64) u64 {
    return (block + c.max_weight_bytes) -| stream_window_weights * c.max_weight_bytes;
}

/// Account a pinned weight of `size` bytes leaving the cache to make room: it streams
/// from now on, and the cap drops with it.
pub fn demote(c: anytype, size: u64) void {
    c.demotions += 1;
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
    demotions: u64 = 0,
    ws_peak: u64 = 0,
    free: ?u64 = null,
    used: u64 = 0,
    weights: u64 = 0,

    const MemInfo = struct { free: u64 };
    fn memGetInfo(f: *const Fake) ?MemInfo {
        return .{ .free = f.free orelse return null };
    }
    fn deviceUsed(f: *const Fake) u64 {
        return f.used;
    }
    fn nonWeightBytes(f: *const Fake) u64 {
        return f.used -| f.weights;
    }
};

test "the working-set peak keeps a transient the window freed, and a reset starts from what is held" {
    var f: Fake = .{ .used = 1000, .weights = 800 };
    resetWorkingSetPeak(&f);
    try std.testing.expectEqual(@as(u64, 200), f.ws_peak);
    // An activation allocated and freed inside the step.
    f.used += 500;
    noteWorkingSet(&f);
    f.used -= 500;
    noteWorkingSet(&f);
    try std.testing.expectEqual(@as(u64, 700), f.ws_peak);
    // Weights coming and going move nothing.
    f.used += 300;
    f.weights += 300;
    noteWorkingSet(&f);
    try std.testing.expectEqual(@as(u64, 700), f.ws_peak);
    resetWorkingSetPeak(&f);
    try std.testing.expectEqual(@as(u64, 200), f.ws_peak);
}

test "a working set measured under any cap plans at least what the unbudgeted forward takes, and no more than the cap it cut" {
    const cap: u64 = 2048;
    try std.testing.expectEqual(cap, expectedWorkingSet(null, cap));
    // A forward taking `acts` plus `min(cap, need)` of scratch, measured under each cap.
    for ([_]u64{ 0, 300, 1280, 2048, 5000 }) |need| {
        for ([_]u64{ 64, 512, 1280, cap }) |c| {
            const acts: u64 = 600;
            const unbudgeted = acts + @min(cap, need);
            const planned = expectedWorkingSet(.{ .bytes = acts + @min(c, need), .scratch_cap = c }, cap);
            errdefer std.debug.print("need {d} cap {d}: planned {d} vs unbudgeted {d}\n", .{ need, c, planned, unbudgeted });
            try std.testing.expect(planned >= unbudgeted);
            try std.testing.expect(planned <= unbudgeted + (cap - c));
        }
    }
    // Measured unbudgeted below the cap: planned as measured, not raised to the cap.
    try std.testing.expectEqual(@as(u64, 616), expectedWorkingSet(.{ .bytes = 616, .scratch_cap = cap }, cap));
}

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

test "pinMeasured raises the cap to the budget less the working set and window, the card's less the margin too" {
    var f: Fake = .{ .pin_budget = 100, .pin_floor = 500, .budget_override = 10_000, .max_weight_bytes = 50 };
    const cap = pinMeasured(&f, 3000, 200, null) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u64, 10_000 - 3000 - stream_window_weights * 50), cap);
    try std.testing.expectEqual(cap, f.pin_budget);
    try std.testing.expectEqual(@as(u64, 200), f.pin_floor);
    try std.testing.expectEqual(@as(?u64, null), pinMeasured(&f, 3000, 200, null));

    // No budget: the card's free VRAM plus what we already hold.
    f = .{ .free = 4000, .used = 1000 };
    try std.testing.expectEqual(@as(?u64, 4000 + 1000 - 2000 - 100), pinMeasured(&f, 2000, 100, null));

    f = .{ .pin_budget = std.math.maxInt(u64), .budget_override = 10_000 };
    try std.testing.expectEqual(@as(?u64, null), pinMeasured(&f, 0, 0, 0));
    f = .{ .min_weights = true, .budget_override = 10_000 };
    try std.testing.expectEqual(@as(?u64, null), pinMeasured(&f, 0, 0, 0));
}

test "pinMeasured lowers a cap that leaves no streaming window only under lockstep" {
    // Pins filled the budget beside the working set: the window is 50, one weight.
    var f: Fake = .{ .pin_budget = 10_000 - 3000 - 50, .budget_override = 10_000, .max_weight_bytes = 50 };
    try std.testing.expectEqual(@as(?u64, null), pinMeasured(&f, 3000, 0, null));
    try std.testing.expectEqual(@as(u64, 10_000 - 3000 - 50), f.pin_budget);
    const cap = pinMeasured(&f, 3000, 0, 0) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u64, 10_000 - 3000 - stream_window_weights * 50), cap);
    try std.testing.expectEqual(cap, f.pin_budget);
    try std.testing.expectEqual(@as(?u64, null), pinMeasured(&f, 3000, 0, 0));
}

test "under lockstep pinMeasured keeps a block and the next weight in the window" {
    var f: Fake = .{ .pin_budget = 10_000 - 3000 - stream_window_weights * 50, .budget_override = 10_000, .max_weight_bytes = 50 };
    const cap = pinMeasured(&f, 3000, 0, 700) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u64, 10_000 - 3000 - 700 - 50), cap);
    try std.testing.expectEqual(@as(?u64, null), pinMeasured(&f, 3000, 0, 700));

    // A block the few weights' window already holds takes nothing more.
    f = .{ .pin_budget = 10_000 - 3000 - stream_window_weights * 50, .budget_override = 10_000, .max_weight_bytes = 50 };
    try std.testing.expectEqual(@as(?u64, null), pinMeasured(&f, 3000, 0, 120));
}

test "demote lowers the cap to what stays pinned" {
    var f: Fake = .{ .pin_budget = 1000, .pinned_bytes = 800 };
    demote(&f, 300);
    try std.testing.expectEqual(@as(u64, 500), f.pinned_bytes);
    try std.testing.expectEqual(@as(u64, 500), f.pin_budget);
    try std.testing.expectEqual(@as(u64, 1), f.demotions);
    try std.testing.expect(!claim(&f, 1));
}

test "the expected working set is the measured one grown by the scratch cap's rise, else the cap" {
    try std.testing.expectEqual(@as(u64, 1280), expectedWorkingSet(null, 1280));
    try std.testing.expectEqual(@as(u64, 640), expectedWorkingSet(.{ .bytes = 640, .scratch_cap = 1280 }, 1280));
    // A smaller cap than measured under never shrinks the measurement.
    try std.testing.expectEqual(@as(u64, 640), expectedWorkingSet(.{ .bytes = 640, .scratch_cap = 1280 }, 512));
    try std.testing.expectEqual(@as(u64, 640 + 720), expectedWorkingSet(.{ .bytes = 640, .scratch_cap = 1280 }, 2000));

    try std.testing.expectEqual(@as(u64, 64 << 20), scratchCap(2 << 30, 100 << 20));
    try std.testing.expectEqual(@as(u64, 1280 << 20), scratchCap(2 << 30, 5 << 30));
    try std.testing.expectEqual(@as(u64, 2 << 30), scratchCap(2 << 30, 0));
}

test "a cap armed from a measured working set is the one pinMeasured would re-plan to" {
    var f: Fake = .{ .pin_budget = 0, .budget_override = 10_000, .max_weight_bytes = 50 };
    const ws = expectedWorkingSet(.{ .bytes = 3000, .scratch_cap = 2500 }, 2500);
    f.pin_budget = f.budget_override - reserve(&f, ws, pinMargin(&f, 200));
    try std.testing.expectEqual(@as(?u64, null), pinMeasured(&f, 3000, 200, 0));
}
