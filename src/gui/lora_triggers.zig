//! The line under a LoRA row naming its trigger words, each a chip that adds
//! the word to the prompt, and the button that asks Civitai when the header
//! knows nothing better.
//!
//! What the line says depends on how sure it is: a word the trainer wrote down,
//! a word inferred from the training captions, a word Civitai lists, "none
//! needed", or nothing known. A Civitai answer the user asked for wins over the
//! header's.
const std = @import("std");
const dvui = @import("dvui");
const tp = @import("TensorPencil");
const civitai = @import("client").civitai;
const style = @import("style.zig");
const fonts = @import("fonts.zig");
const hint = @import("hint.zig");

const lora_meta = tp.models.lora_meta;
const C = style.C;
const F = style.F;

pub const Action = enum { none, ask_civitai };

/// Draw the line for one LoRA. `prompt` is the null-terminated buffer a chip
/// adds its word to.
pub fn render(src: std.lang.SourceLocation, id: usize, header: lora_meta.Triggers, answer: ?*const civitai.Answer, status: civitai.Status, prompt: []u8) Action {
    const found = if (answer) |x| x.found else false;
    const t = if (found) answer.?.triggers() else header;

    var flex = dvui.flexbox(src, .{ .justify_content = .start }, .{ .id_extra = id, .expand = .horizontal });
    defer flex.deinit();

    caption(lead(t), 0);
    const text = std.mem.sliceTo(prompt, 0);
    for (t.words, 0..) |w, i| {
        const in = contains(text, w);
        if (style.chip(@src(), w, .{
            .id_extra = i,
            .rich = true,
            .font = F.ui_sm,
            .text = if (in) C.text_faint else C.text,
            .fill = if (in) C.sunken else C.chip,
            .margin_x = if (i == 0) 0 else 4,
        }) and !in) _ = append(prompt, w);
    }

    var act: Action = .none;
    switch (status) {
        .running => |p| caption(if (p == .hashing) "hashing for Civitai…" else "asking Civitai…", 1),
        .failed => |err| {
            var buf: [96]u8 = undefined;
            caption(std.mem.print(&buf, "Civitai: {s}", .{err}) catch "Civitai failed", 2);
            if (askButton("retry", 3)) act = .ask_civitai;
        },
        .idle => if (found) {
            var ub: [128]u8 = undefined;
            const url = answer.?.pageUrl(&ub);
            var wd: dvui.WidgetData = undefined;
            var bw: dvui.ButtonWidget = undefined;
            bw.init(@src(), .{}, .{ .id_extra = 4, .data_out = &wd, .background = false, .padding = dvui.Rect.all(3), .gravity_y = 0.5 });
            bw.processEvents();
            dvui.labelNoFmt(@src(), "page", .{}, .{ .font = F.ui_sm, .color_text = .{ .color = C.blue }, .padding = .{} });
            if (bw.clicked() and url.len > 0) _ = dvui.openURL(.{ .url = url });
            bw.deinit();
            hint.hover(@src(), &wd, url);
        } else {
            if (answer != null) caption("not on Civitai", 5);
            if (askButton(if (answer != null) "ask again" else "ask Civitai", 6)) act = .ask_civitai;
        },
    }
    return act;
}

fn lead(t: lora_meta.Triggers) []const u8 {
    if (t.words.len == 0) return switch (t.source) {
        .civitai => "Civitai lists no trigger word",
        .metadata => "no trigger word needed",
        else => "no trigger word recorded",
    };
    return switch (t.source) {
        .metadata, .class_tokens => "trigger",
        .captions => "on every training caption",
        .trainer_title => "probably",
        .civitai => "Civitai",
        .none => "",
    };
}

fn caption(text: []const u8, id: usize) void {
    if (text.len == 0) return;
    dvui.labelNoFmt(@src(), text, .{}, .{
        .id_extra = id,
        .font = F.ui_sm,
        .color_text = .{ .color = C.text_faint },
        .padding = .{ .x = 0, .y = 6, .w = 6, .h = 6 },
    });
}

fn askButton(label: []const u8, id: usize) bool {
    var wd: dvui.WidgetData = undefined;
    var bw: dvui.ButtonWidget = undefined;
    bw.init(@src(), .{}, .{ .id_extra = id, .data_out = &wd, .background = false, .padding = dvui.Rect.all(3), .gravity_y = 0.5 });
    bw.processEvents();
    dvui.labelNoFmt(@src(), label, .{}, .{ .font = F.ui_sm, .color_text = .{ .color = C.blue }, .padding = .{} });
    const clicked = bw.clicked();
    bw.deinit();
    hint.hover(@src(), &wd, "Sends this file's hash to civitai.com and shows the trigger words listed there.");
    return clicked;
}

/// `word` appears in `text` on its own, ignoring case: not inside a longer word.
pub fn contains(text: []const u8, word: []const u8) bool {
    if (word.len == 0 or word.len > text.len) return false;
    var at: usize = 0;
    while (at + word.len <= text.len) : (at += 1) {
        if (!std.ascii.eqlIgnoreCase(text[at..][0..word.len], word)) continue;
        const before_ok = at == 0 or !isWordByte(text[at - 1]);
        const end = at + word.len;
        const after_ok = end == text.len or !isWordByte(text[end]);
        if (before_ok and after_ok) return true;
    }
    return false;
}

fn isWordByte(b: u8) bool {
    return std.ascii.isAlphanumeric(b) or b == '_' or b >= 0x80;
}

/// Add `word` to the end of the null-terminated prompt in `buf`, after a comma
/// when the prompt has text. False, and `buf` unchanged, when it does not fit.
pub fn append(buf: []u8, word: []const u8) bool {
    const text = std.mem.sliceTo(buf, 0);
    const kept = std.mem.trimEnd(u8, text, " \t\r\n");
    const sep: []const u8 = if (kept.len == 0) "" else if (kept[kept.len - 1] == ',') " " else ", ";
    const total = kept.len + sep.len + word.len;
    if (total + 1 > buf.len) return false;
    @memcpy(buf[kept.len..][0..sep.len], sep);
    @memcpy(buf[kept.len + sep.len ..][0..word.len], word);
    buf[total] = 0;
    return true;
}

const testing = std.testing;

test "a word is found on its own, in any case, and not inside another word" {
    try testing.expect(contains("a photo, Sarashi, 1girl", "sarashi"));
    try testing.expect(contains("sarashi", "sarashi"));
    try testing.expect(contains("double exposure of a city", "double exposure"));
    try testing.expect(!contains("sarashis", "sarashi"));
    try testing.expect(!contains("my_sarashi", "sarashi"));
    try testing.expect(!contains("", "x"));
    try testing.expect(contains("土元素, sand", "土元素"));
}

test "appending puts one comma between, and refuses what does not fit" {
    var buf: [32]u8 = @splat(0);
    try testing.expect(append(&buf, "xibalba"));
    try testing.expectEqualStrings("xibalba", std.mem.sliceTo(&buf, 0));
    try testing.expect(append(&buf, "ink wash"));
    try testing.expectEqualStrings("xibalba, ink wash", std.mem.sliceTo(&buf, 0));

    var trailing: [32]u8 = @splat(0);
    _ = std.mem.printSentinel(&trailing, "a cat,  ", .{}, 0) catch unreachable;
    try testing.expect(append(&trailing, "myne"));
    try testing.expectEqualStrings("a cat, myne", std.mem.sliceTo(&trailing, 0));

    var small: [10]u8 = @splat(0);
    _ = std.mem.printSentinel(&small, "abc", .{}, 0) catch unreachable;
    try testing.expect(!append(&small, "toolong"));
    try testing.expectEqualStrings("abc", std.mem.sliceTo(&small, 0));
}
