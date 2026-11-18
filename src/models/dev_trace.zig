//! DIAGNOSTIC: what a device forward's `trace` hook prints for one buffer, behind an
//! environment variable. Each call costs a sync and a download, so it is never on in a
//! render. The way to find where a 16-bit forward overflows: compare a trace at f32
//! against one at the narrower dtype, op by op.

const std = @import("std");

/// Whether `TP_<FAMILY>_TRACE` is set, read once per name.
pub fn on(comptime env: [:0]const u8) bool {
    const S = struct {
        var cached: ?bool = null;
    };
    if (S.cached == null) S.cached = std.c.getenv(env) != null;
    return S.cached.?;
}

/// One line for a downloaded buffer. The mean matters as much as the max: a buffer
/// written only halfway keeps its max and halves its mean.
pub fn report(tag: []const u8, what: []const u8, i: usize, host: []const f32) void {
    var mx: f32 = 0;
    var sum: f64 = 0;
    var bad: usize = 0;
    for (host) |v| {
        if (!std.math.isFinite(v)) {
            bad += 1;
            continue;
        }
        mx = @max(mx, @abs(v));
        sum += @abs(v);
    }
    const mean = sum / @as(f64, @floatFromInt(@max(host.len, 1)));
    std.debug.print("[{s}] {s} {d:>2}  max|x| {d:12.1}  mean|x| {d:10.5}  non-finite {d}/{d}\n", .{ tag, what, i, mx, mean, bad, host.len });
}
