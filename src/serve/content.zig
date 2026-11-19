//! `Content`: text a user typed or a model wrote for them (a prompt, a reply, a
//! system prompt), as it crosses the protocol. Formatting one prints only its
//! length, so a log line that names it cannot leak it. It holds a pointer and a
//! length rather than a slice because `{any}` prints a slice's bytes as numbers.
//! `reveal()` is the one way back to the bytes; grep for it to audit who reads
//! them.
const std = @import("std");

pub const Content = struct {
    ptr: [*]const u8 = "".ptr,
    len: usize = 0,

    pub fn of(s: []const u8) Content {
        return .{ .ptr = s.ptr, .len = s.len };
    }

    pub fn maybe(s: ?[]const u8) ?Content {
        return if (s) |t| .of(t) else null;
    }

    pub fn reveal(self: Content) []const u8 {
        return self.ptr[0..self.len];
    }

    pub fn format(self: Content, w: *std.Io.Writer) std.Io.Writer.Error!void {
        try w.print("<content {d} bytes>", .{self.len});
    }

    /// A plain JSON string, so the wire bytes are what a `[]const u8` gave.
    pub fn jsonStringify(self: Content, jws: anytype) !void {
        try jws.write(self.reveal());
    }

    pub fn jsonParse(allocator: std.mem.Allocator, source: anytype, options: std.json.ParseOptions) !Content {
        return .of(try std.json.innerParse([]const u8, allocator, source, options));
    }
};

const testing = std.testing;

test "formatting content prints its length and never its bytes" {
    const secret = "CANARY-content-fmt";
    const c: Content = .of(secret);
    var bufs: [4][256]u8 = undefined;
    for ([_][]const u8{
        try std.fmt.bufPrint(&bufs[0], "{f}", .{c}),
        try std.fmt.bufPrint(&bufs[1], "{any}", .{c}),
        try std.fmt.bufPrint(&bufs[2], "{any}", .{@as(?Content, c)}),
        try std.fmt.bufPrint(&bufs[3], "{any}", .{struct { text: Content }{ .text = c }}),
    }) |line| {
        errdefer std.debug.print("leaked: {s}\n", .{line});
        try testing.expect(std.mem.find(u8, line, secret) == null);
        // `{any}` would spell a slice as decimal bytes: 'C' is 67.
        try testing.expect(std.mem.find(u8, line, "67, 65") == null);
    }
    // The control: a plain slice field does leak under `{any}`.
    const plain = try std.fmt.bufPrint(&bufs[0], "{any}", .{struct { text: []const u8 }{ .text = secret }});
    try testing.expect(std.mem.find(u8, plain, "67, 65") != null);
    try testing.expectEqualStrings("<content 18 bytes>", try std.fmt.bufPrint(&bufs[0], "{f}", .{c}));
    try testing.expectEqualStrings(secret, c.reveal());
}

test "content travels as a plain JSON string" {
    const gpa = testing.allocator;
    const T = struct { text: Content = .{} };
    const json = try std.json.Stringify.valueAlloc(gpa, T{ .text = .of("a \"fox\" 日本") }, .{});
    defer gpa.free(json);
    try testing.expectEqualStrings("{\"text\":\"a \\\"fox\\\" 日本\"}", json);
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const back = try std.json.parseFromSliceLeaky(T, arena.allocator(), json, .{ .allocate = .alloc_always });
    try testing.expectEqualStrings("a \"fox\" 日本", back.text.reveal());
    const empty = try std.json.parseFromSliceLeaky(T, arena.allocator(), "{}", .{});
    try testing.expectEqual(@as(usize, 0), empty.text.reveal().len);
}
