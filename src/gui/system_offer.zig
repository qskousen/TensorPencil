//! The question asked after a settings edit to the system prompt: should the open
//! conversation, which keeps the prompt it ran under, take the new one too?
const std = @import("std");
const dvui = @import("dvui");
const style = @import("style.zig");
const fonts = @import("fonts.zig");
const bubbles = @import("bubbles.zig");

const C = style.C;
const F = style.F;

pub const Answer = enum { use, keep };

/// Longest excerpt of either prompt shown; the rest is cut at a UTF-8 boundary.
const max_shown = 400;

/// Draw the modal over the screen. Null while the user has not answered.
pub fn render(conversation: []const u8, offered: []const u8) ?Answer {
    var open = true;
    var answer: ?Answer = null;
    {
        var win = dvui.floatingWindow(@src(), .{ .modal = true, .open_flag = &open }, .{
            .min_size_content = .{ .w = 480 },
            .max_size_content = .width(640),
        });
        defer win.deinit();
        win.dragAreaSet(dvui.windowHeader("System prompt changed", "", &open));
        var body = dvui.box(@src(), .{ .dir = .vertical }, .{ .expand = .horizontal, .padding = .all(14) });
        defer body.deinit();

        dvui.labelNoFmt(@src(), "This conversation keeps the prompt it ran under. New conversations use the new one.", .{}, .{
            .font = F.ui,
            .color_text = .{ .color = C.text_dim },
            .padding = .{ .y = 4 },
        });
        var buf: [max_shown + 4]u8 = undefined;
        for ([_][]const u8{ "This conversation", "New" }, [_][]const u8{ conversation, offered }, 0..) |label, text, i| {
            dvui.labelNoFmt(@src(), label, .{}, .{ .id_extra = i, .font = F.ui, .padding = .{ .y = 6 } });
            fonts.richLabel(@src(), if (text.len == 0) "(none)" else excerpt(&buf, text), .{
                .id_extra = i,
                .expand = .horizontal,
                .color_text = .{ .color = C.text_dim },
            });
        }
        var row = dvui.box(@src(), .{ .dir = .horizontal }, .{ .expand = .horizontal, .margin = .{ .y = 10 } });
        defer row.deinit();
        if (bubbles.primaryButton(@src(), "Use it in this conversation", true)) answer = .use;
        if (bubbles.secondaryButton(@src(), 1, "Keep", true)) answer = .keep;
    }
    if (!open and answer == null) answer = .keep;
    return answer;
}

/// `text`, or its first `max_shown` bytes cut at a UTF-8 boundary with an ellipsis.
fn excerpt(buf: *[max_shown + 4]u8, text: []const u8) []const u8 {
    if (text.len <= max_shown) return text;
    var end: usize = max_shown;
    while (end > 0 and (text[end] & 0xC0) == 0x80) end -= 1;
    @memcpy(buf[0..end], text[0..end]);
    @memcpy(buf[end..][0..3], "\u{2026}");
    return buf[0 .. end + 3];
}

test "excerpt never cuts a character in half" {
    var buf: [max_shown + 4]u8 = undefined;
    var s: [max_shown + 2]u8 = @splat('a');
    s[max_shown - 1 ..][0..2].* = "\xc3\xa9".*; // e-acute straddles the cut
    const e = excerpt(&buf, &s);
    try std.testing.expectEqual(@as(usize, max_shown - 1 + 3), e.len);
    try std.testing.expect(std.unicode.utf8ValidateSlice(e));
    try std.testing.expectEqualStrings("short", excerpt(&buf, "short"));
}
