//! The log every line of tp-serve's own code goes through: `serve/`,
//! `src/serve_main.zig` and `engine/host.zig` (privacy_test.zig refuses
//! `std.log` and stderr there). Use it like `std.log.scoped`.
//!
//! Under `-Dprivacy-audit` (default on) a call is a compile error if it formats
//! with `{any}` or `{}`, names an argument by position, or passes a byte string.
//! Text no user typed goes in as `log.safe(s)` with `{f}`; a `wire.Content`
//! prints only its length. What this cannot see: a `format` method that prints
//! user text, `log.safe` around user text, and the engine's other files, which
//! still call `std.log`.
//!
//! While a test has `taint.watch`ed its canaries, every line is scanned for them
//! before it is written; a line holding one is dropped and counted.
const std = @import("std");
const options = @import("serve_options");

pub fn scoped(comptime scope: @EnumLiteral()) type {
    return struct {
        pub const safe = @import("log.zig").safe;

        pub fn err(comptime fmt: []const u8, args: anytype) void {
            emit(.err, scope, fmt, args);
        }
        pub fn warn(comptime fmt: []const u8, args: anytype) void {
            emit(.warn, scope, fmt, args);
        }
        pub fn info(comptime fmt: []const u8, args: anytype) void {
            emit(.info, scope, fmt, args);
        }
        pub fn debug(comptime fmt: []const u8, args: anytype) void {
            emit(.debug, scope, fmt, args);
        }
    };
}

/// A string the caller vouches no user typed: a path, a file name, an error
/// reason. Formats with `{f}`.
pub const Safe = struct {
    bytes: []const u8,

    pub fn format(self: Safe, w: *std.Io.Writer) std.Io.Writer.Error!void {
        try w.writeAll(self.bytes);
    }
};

pub fn safe(bytes: []const u8) Safe {
    return .{ .bytes = bytes };
}

fn emit(comptime level: std.log.Level, comptime scope: @EnumLiteral(), comptime fmt: []const u8, args: anytype) void {
    comptime if (options.privacy_audit) audit(fmt, @TypeOf(args));
    // Before the level check, so a debug line a release build would print is
    // caught by a test build that does not.
    if (taint.dropped(fmt, args)) return;
    if (comptime !std.log.logEnabled(level, scope)) return;
    std.options.logFn(level, scope, fmt, args);
}

/// The compile-time half of `-Dprivacy-audit`.
pub fn audit(comptime fmt: []const u8, comptime Args: type) void {
    const arg_types = @typeInfo(Args).@"struct".field_types;
    var arg: usize = 0;
    var i: usize = 0;
    while (i < fmt.len) {
        if (fmt[i] == '}') {
            i += 2; // `}}`; std rejects a lone one
            continue;
        }
        if (fmt[i] != '{') {
            i += 1;
            continue;
        }
        if (i + 1 < fmt.len and fmt[i + 1] == '{') {
            i += 2;
            continue;
        }
        const close = std.mem.findScalarPos(u8, fmt, i, '}') orelse @compileError("serve log: unclosed placeholder in \"" ++ fmt ++ "\"");
        const inner = fmt[i + 1 .. close];
        const spec = inner[0 .. std.mem.findScalar(u8, inner, ':') orelse inner.len];
        if (spec.len > 0 and (spec[0] == '[' or std.ascii.isDigit(spec[0])))
            @compileError("serve log: positional placeholder in \"" ++ fmt ++ "\"; the audit pairs placeholders with arguments in order");
        if (spec.len == 0 or std.mem.eql(u8, spec, "any"))
            @compileError("serve log: \"" ++ fmt ++ "\" uses {" ++ spec ++ "}, which prints whatever a value holds; name the specifier");
        if (arg >= arg_types.len) @compileError("serve log: more placeholders than arguments in \"" ++ fmt ++ "\"");
        if (isText(arg_types[arg]))
            @compileError("serve log: \"" ++ fmt ++ "\" formats a " ++ @typeName(arg_types[arg]) ++
                " raw; pass log.safe(s) with {f} if no user typed it, or log its length");
        arg += 1;
        i = close + 1;
    }
}

fn isText(comptime T: type) bool {
    return switch (@typeInfo(T)) {
        .pointer => |p| p.child == u8 or isText(p.child),
        .array => |a| a.child == u8 or isText(a.child),
        .optional => |o| isText(o.child),
        else => false,
    };
}

/// The runtime check behind the canary suite: lines are scanned only while a
/// test has called `watch`.
pub const taint = struct {
    /// The longest canary `watch` takes; the scan carries this many bytes
    /// across the pieces a line is formatted in.
    pub const max_needle = 64;

    /// What the canary suites drive through the protocol as a prompt and as a
    /// reply: distinct enough that a hit is never a coincidence, and short
    /// enough to sit inside a prompt a model would answer.
    pub const canary = "CANARY-7f3a91-PROMPT";
    pub const reply_canary = "CANARY-7f3a91-REPLY";
    pub const canaries: []const []const u8 = &.{ canary, reply_canary };

    var watched: std.atomic.Value(?*const []const []const u8) = .init(null);
    var hit_count: std.atomic.Value(u32) = .init(0);

    /// `needles` must outlive the watch; a container-level constant does.
    pub fn watch(needles: *const []const []const u8) void {
        for (needles.*) |n| if (n.len == 0 or n.len > max_needle) @panic("taint.watch: a canary must be 1 to 64 bytes");
        hit_count.store(0, .release);
        watched.store(needles, .release);
    }

    pub fn unwatch() void {
        watched.store(null, .release);
    }

    /// Lines dropped since the last `watch`.
    pub fn hits() u32 {
        return hit_count.load(.acquire);
    }

    fn dropped(comptime fmt: []const u8, args: anytype) bool {
        const needles = watched.load(.acquire) orelse return false;
        var scan: Scan = .{ .needles = needles.* };
        scan.writer.print(fmt, args) catch {};
        if (!scan.hit) return false;
        _ = hit_count.fetchAdd(1, .acq_rel);
        return true;
    }
};

/// An unbuffered writer that only searches what it is handed, so a line of any
/// length is checked without holding it.
const Scan = struct {
    needles: []const []const u8,
    hit: bool = false,
    writer: std.Io.Writer = .{ .vtable = &.{ .drain = drain }, .buffer = &.{} },
    window: [piece + taint.max_needle]u8 = undefined,
    carried: usize = 0,

    const piece = 256;

    fn feed(self: *Scan, bytes: []const u8) void {
        var rest = bytes;
        while (rest.len > 0 and !self.hit) {
            const n = @min(rest.len, piece);
            @memcpy(self.window[self.carried..][0..n], rest[0..n]);
            const have = self.window[0 .. self.carried + n];
            for (self.needles) |needle| {
                if (std.mem.find(u8, have, needle) != null) self.hit = true;
            }
            self.carried = @min(have.len, taint.max_needle - 1);
            std.mem.copyForwards(u8, self.window[0..self.carried], have[have.len - self.carried ..]);
            rest = rest[n..];
        }
    }

    fn drain(w: *std.Io.Writer, data: []const []const u8, splat: usize) std.Io.Writer.Error!usize {
        const self: *Scan = @alignCast(@fieldParentPtr("writer", w));
        var written: usize = 0;
        for (data[0 .. data.len - 1]) |bytes| {
            self.feed(bytes);
            written += bytes.len;
        }
        const pattern = data[data.len - 1];
        for (0..splat) |_| self.feed(pattern);
        return written + pattern.len * splat;
    }
};

const testing = std.testing;

test "the audit lets a length, an error name and a vouched-for string through" {
    comptime audit("{d} bytes, {t}, {f}, {f}, {d:.1}s, {{literal}}", @TypeOf(.{ @as(usize, 3), error.Nope, safe("/m/x.safetensors"), @import("content.zig").Content.of("hi"), @as(f64, 1) }));
    comptime audit("nothing to format", @TypeOf(.{}));
}

test "the audit refuses every way a byte string can be formatted" {
    // `audit` refuses with a compile error, which no test can catch, so this
    // pins the classifier it rests on.
    try testing.expect(isText([]const u8));
    try testing.expect(isText([]u8));
    try testing.expect(isText(*const [5]u8));
    try testing.expect(isText([:0]const u8));
    try testing.expect(isText([*:0]const u8));
    try testing.expect(isText(?[]const u8));
    try testing.expect(isText([]const []const u8));
    try testing.expect(!isText(Safe));
    try testing.expect(!isText(@import("content.zig").Content));
    try testing.expect(!isText(usize));
    try testing.expect(!isText([]const u32));
}

test "a watched canary is found across the pieces a line is formatted in" {
    const needles: []const []const u8 = &.{"CANARY-log-scan"};
    // The canary straddles a 256-byte piece inside one write (split 0), the
    // boundary between two writes (split inside it), or neither.
    var buf: [700]u8 = undefined;
    for ([_]usize{ 0, 1, 245, 250, 255, 256, 400, 505, 600 }) |at| {
        for ([_]usize{ 0, at + 1, at + 7, 300 }) |split| {
            @memset(&buf, 'x');
            @memcpy(buf[at..][0..needles[0].len], needles[0]);
            var scan: Scan = .{ .needles = needles };
            scan.writer.writeAll(buf[0..split]) catch unreachable;
            scan.writer.writeAll(buf[split..]) catch unreachable;
            errdefer std.debug.print("missed at {d}, split at {d}\n", .{ at, split });
            try testing.expect(scan.hit);
        }
    }
    var clean: Scan = .{ .needles = needles };
    @memset(&buf, 'x');
    clean.writer.writeAll(&buf) catch unreachable;
    clean.writer.print("{d} {s}", .{ 7, "CANARY-log-sca" }) catch unreachable;
    try testing.expect(!clean.hit);
}
