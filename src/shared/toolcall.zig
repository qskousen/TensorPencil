//! Parsing of the `<image ...>...</image>` tool call that tp-gui's LLM emits to
//! request image generation.
//!
//! Pure string logic so it unit-tests cheaply and both consumers, the
//! generation scanner (chat.zig) and the display hider (app.zig), share one
//! definition of "what counts as a call". Keeping them in lockstep means a call
//! that fires a generation is exactly a call that's hidden from the reply.
//!
//! Two guards keep the model from *accidentally* triggering the tool:
//!  1. Callers scan only the answer, never the reasoning block (`answerText`):
//!     models routinely write out the `<image>` tag while *thinking about* what
//!     to generate.
//!  2. Only line-anchored tags count (`nextImageCall`), matching the tool
//!     prompt's "on its own line" contract: a casual inline mention of the tag
//!     (e.g. the model explaining how the tool works) stays ordinary text.
const std = @import("std");
const tool_call = @import("TensorPencil").llm.tool_call;

// The reasoning-block splitter lives in the library (`llm/tool_call.zig`) because
// BOTH scanners need "where does the answer start", and two definitions of it is the
// drift that lets one caller fire a tool the other hides. Re-exported so this module
// stays the one place the GUI reaches for tool-call string logic.
pub const Reasoning = tool_call.Reasoning;
pub const Split = tool_call.Split;
pub const splitThought = tool_call.splitThought;
pub const endsInsideThought = tool_call.endsInsideThought;
pub const answerText = tool_call.answerText;
pub const Call = tool_call.Call;
pub const MuseTurn = tool_call.MuseTurn;
pub const isMuseReasoning = tool_call.isMuseReasoning;
pub const splitMuse = tool_call.splitMuse;
pub const parseAll = tool_call.parseAll;

/// Result of scanning for the next `<image ...>...</image>` tool call.
///  - `.call`, a complete call: `text_before` (ordinary text to render),
///    the parsed `attrs`/`prompt`, and `after` (remaining text to keep scanning).
///  - `.partial`, a line-anchored `<image` whose open tag or body is still
///    streaming: everything from it onward is pending (display hides it; the
///    turn-complete scanner stops).
///  - `.none`, no line-anchored tool call remains; the whole buffer is text.
pub const ScanResult = union(enum) {
    none,
    partial: struct { text_before: []const u8 },
    /// `json`: `attrs` is the whole call object and `prompt` its raw JSON string
    /// contents, escapes and all (`chat.parseImageCalls` decodes them).
    /// `atem`: `attrs` is a Muse `atem:invoke` block body (params are tag pairs).
    call: struct { text_before: []const u8, attrs: []const u8, prompt: []const u8, after: []const u8, json: bool = false, atem: bool = false },
};

/// True if `idx` sits at the start of a line in `buf` (only whitespace precedes
/// it back to the previous newline or the buffer start).
fn atLineStart(buf: []const u8, idx: usize) bool {
    var i = idx;
    while (i > 0) {
        i -= 1;
        switch (buf[i]) {
            '\n' => return true,
            ' ', '\t', '\r' => {},
            else => return false,
        }
    }
    return true;
}

/// Find the next `<image ...>...</image>` tool call in `buf`. Only tags that
/// begin a line (after optional leading whitespace) count, an inline/casual
/// mention of the tag is left as ordinary text, so it neither fires a
/// generation nor gets hidden from the reply. Callers must strip the reasoning
/// block first (see `answerText`); this scans only text.
/// The tool name the GUI declares to models with a native tool format (K2
/// Horizon), see chat.zig `image_tool_decl`. Its `prompt` argument is the image
/// prompt; the rest are the same attributes the `<image>` tag takes.
pub const image_tool_name = "generate_image";

/// Find the next image tool call in `buf`: a line-anchored `<image ...>...</image>`
/// tag, or a native tool-call block naming `image_tool_name`, whichever comes
/// first. For the native form `attrs` is the block body (see `parseGenAttrs`).
pub fn nextImageCall(buf: []const u8) ScanResult {
    const bare = nextBareJsonCall(buf);
    if (bare != .none) return bare;
    const tag = nextImageTag(buf);
    const native = nextNativeImageCall(buf);
    return switch (native) {
        .none => tag,
        .partial => |np| switch (tag) {
            .none => native,
            .partial => |tp| if (tp.text_before.len <= np.text_before.len) tag else native,
            .call => |tc| if (tc.text_before.len < np.text_before.len) tag else native,
        },
        .call => |nc| switch (tag) {
            .none => native,
            .partial => |tp| if (tp.text_before.len <= nc.text_before.len) tag else native,
            .call => |tc| if (tc.text_before.len < nc.text_before.len) tag else native,
        },
    };
}

/// A native block (`tool_call.nextBlock`) calling the image tool. Blocks naming
/// another tool are skipped as text, exactly like a casual `<image` mention.
fn nextNativeImageCall(buf: []const u8) ScanResult {
    var rest = buf;
    while (true) {
        switch (tool_call.nextBlock(rest)) {
            .none => return .none,
            .partial => |p| return .{ .partial = .{ .text_before = buf[0 .. buf.len - rest.len + p.text_before.len] } },
            .block => |b| {
                if (b.atem) {
                    const name = tool_call.atemName(b.body) orelse "";
                    if (std.mem.eql(u8, name, image_tool_name)) {
                        var prompt: []const u8 = "";
                        var it = tool_call.atemArgs(b.body);
                        while (it.next()) |arg| if (std.mem.eql(u8, arg.key, "prompt")) {
                            prompt = std.mem.trim(u8, arg.value, " \n\r\t");
                        };
                        return .{ .call = .{
                            .text_before = buf[0 .. buf.len - rest.len + b.text_before.len],
                            .attrs = b.body,
                            .prompt = prompt,
                            .after = b.after,
                            .atem = true,
                        } };
                    }
                    rest = b.after;
                    continue;
                }
                if (!b.k2) {
                    const body = std.mem.trim(u8, b.body, " \t\r\n");
                    if (jsonImageCall(body)) |prompt| return .{ .call = .{
                        .text_before = buf[0 .. buf.len - rest.len + b.text_before.len],
                        .attrs = body,
                        .prompt = prompt,
                        .after = b.after,
                        .json = true,
                    } };
                    rest = b.after;
                    continue;
                }
                const name = tool_call.k2Name(b.body) orelse "";
                if (std.mem.eql(u8, name, image_tool_name)) {
                    var prompt: []const u8 = "";
                    var it = tool_call.k2Args(b.body);
                    while (it.next()) |arg| if (std.mem.eql(u8, arg.key, "prompt")) {
                        prompt = std.mem.trim(u8, arg.value, " \n\r\t");
                    };
                    return .{ .call = .{
                        .text_before = buf[0 .. buf.len - rest.len + b.text_before.len],
                        .attrs = b.body,
                        .prompt = prompt,
                        .after = b.after,
                    } };
                }
                rest = b.after;
            },
        }
    }
}

/// A reply whose answer opens with the call object itself, the Hermes body with
/// no `<tool_call>` around it, optionally in a ```json fence: Beers writes its
/// calls this way. Only at the start of `buf`, so JSON further into an answer
/// stays text. While the object streams it is pending only as long as its
/// opening still reads as an image call.
fn nextBareJsonCall(buf: []const u8) ScanResult {
    var t = std.mem.trimStart(u8, buf, " \t\r\n");
    // Slices of `buf`: `segments` measures a call's span by pointer.
    const before = buf[0 .. buf.len - t.len];
    const pending: ScanResult = .{ .partial = .{ .text_before = before } };
    const fenced = std.mem.startsWith(u8, t, "```");
    if (fenced) {
        const nl = std.mem.findScalar(u8, t, '\n') orelse
            return if (std.mem.startsWith(u8, "```json", t) or std.mem.startsWith(u8, t, "```json")) pending else .none;
        const lang = std.mem.trim(u8, t[3..nl], " \t\r");
        if (lang.len != 0 and !std.mem.eql(u8, lang, "json")) return .none;
        t = std.mem.trimStart(u8, t[nl + 1 ..], " \t\r\n");
        if (t.len == 0) return pending;
    }
    if (t.len == 0 or t[0] != '{') return .none;
    const end = jsonValueEnd(t, 0) orelse
        return if (opensImageCall(t)) pending else .none;
    const obj = t[0..end];
    const prompt = jsonImageCall(obj) orelse return .none;
    var after = t[end..];
    if (fenced) {
        const tail = std.mem.trimStart(u8, after, " \t\r\n");
        if (std.mem.startsWith(u8, tail, "```")) after = tail[3..];
    }
    return .{ .call = .{ .text_before = before, .attrs = obj, .prompt = prompt, .after = after, .json = true } };
}

/// Whether an unfinished object can still turn out to be an image call: no member
/// is complete yet, one names the image tool, or every complete member is its
/// arguments (models write those first too).
fn opensImageCall(t: []const u8) bool {
    var it: JsonMembers = .{ .s = t, .i = 1 };
    while (it.next()) |m| {
        if (namesImageTool(m.key, m.value)) return true;
        if (!isArgsKey(m.key)) return false;
    }
    return true;
}

/// Whether one member names the image tool. The key varies (`name`, `function`,
/// `function_name`, `action` are all measured from Beers), so any key but the
/// arguments' own fields counts.
fn namesImageTool(key: []const u8, value: []const u8) bool {
    if (std.mem.eql(u8, key, "prompt") or isArgsKey(key)) return false;
    const v = jsonString(value) orelse return false;
    return std.mem.eql(u8, v, image_tool_name);
}

fn isArgsKey(key: []const u8) bool {
    for ([_][]const u8{ "arguments", "parameters", "args", "input" }) |k| if (std.mem.eql(u8, key, k)) return true;
    return false;
}

/// The raw prompt of a complete call object naming the image tool
/// (`namesImageTool`): `prompt` in its arguments object, its arguments when they
/// are a string, or a top-level `prompt`. Null for any other object.
/// `jsonCallArgs` in chat.zig decodes the same three places.
fn jsonImageCall(obj: []const u8) ?[]const u8 {
    if (obj.len == 0 or obj[0] != '{') return null;
    var is_image = false;
    var prompt: ?[]const u8 = null;
    var top_prompt: ?[]const u8 = null;
    var it: JsonMembers = .{ .s = obj, .i = 1 };
    while (it.next()) |m| {
        if (namesImageTool(m.key, m.value)) {
            is_image = true;
        } else if (isArgsKey(m.key) and m.value.len > 0) {
            if (m.value[0] == '{') {
                var args: JsonMembers = .{ .s = m.value, .i = 1 };
                while (args.next()) |a| if (std.mem.eql(u8, a.key, "prompt")) {
                    if (jsonString(a.value)) |v| prompt = v;
                };
            } else if (jsonString(m.value)) |v| prompt = v;
        } else if (std.mem.eql(u8, m.key, "prompt")) {
            top_prompt = jsonString(m.value);
        }
    }
    if (!is_image) return null;
    return prompt orelse top_prompt orelse "";
}

/// A string value's raw contents, or null when `v` is not a string.
fn jsonString(v: []const u8) ?[]const u8 {
    if (v.len < 2 or v[0] != '"' or v[v.len - 1] != '"') return null;
    return v[1 .. v.len - 1];
}

/// The members of one object, keys raw (escapes kept) and values as their raw
/// spans. Stops at the first thing that is not well-formed.
const JsonMembers = struct {
    s: []const u8,
    i: usize,

    fn next(self: *JsonMembers) ?struct { key: []const u8, value: []const u8 } {
        self.skipWs();
        if (self.i < self.s.len and self.s[self.i] == ',') self.i += 1;
        self.skipWs();
        if (self.i >= self.s.len or self.s[self.i] != '"') return null;
        const key_end = jsonValueEnd(self.s, self.i) orelse return null;
        const key = self.s[self.i + 1 .. key_end - 1];
        self.i = key_end;
        self.skipWs();
        if (self.i >= self.s.len or self.s[self.i] != ':') return null;
        self.i += 1;
        self.skipWs();
        const v_end = jsonValueEnd(self.s, self.i) orelse return null;
        const value = std.mem.trimEnd(u8, self.s[self.i..v_end], " \t\r\n");
        self.i = v_end;
        return .{ .key = key, .value = value };
    }

    fn skipWs(self: *JsonMembers) void {
        while (self.i < self.s.len and std.mem.findScalar(u8, " \t\r\n", self.s[self.i]) != null) self.i += 1;
    }
};

/// One past the end of the JSON value starting at `s[at]`: a string, an object
/// or array (brackets matched outside strings), or a bare literal up to the next
/// delimiter. Null while it is unfinished.
fn jsonValueEnd(s: []const u8, at: usize) ?usize {
    if (at >= s.len) return null;
    switch (s[at]) {
        '"' => {
            var i = at + 1;
            while (i < s.len) : (i += 1) switch (s[i]) {
                '\\' => i += 1,
                '"' => return i + 1,
                else => {},
            };
            return null;
        },
        '{', '[' => {
            var depth: usize = 0;
            var i = at;
            while (i < s.len) : (i += 1) switch (s[i]) {
                '"' => i = (jsonValueEnd(s, i) orelse return null) - 1,
                '{', '[' => depth += 1,
                '}', ']' => {
                    depth -= 1;
                    if (depth == 0) return i + 1;
                },
                else => {},
            };
            return null;
        },
        else => {
            const e = std.mem.findAnyPos(u8, s, at, ",}] \t\r\n") orelse return null;
            return if (e == at) null else e;
        },
    }
}

fn nextImageTag(buf: []const u8) ScanResult {
    const close = "</image>";
    var from: usize = 0;
    while (std.mem.findPos(u8, buf, from, "<image")) |a| {
        if (!atLineStart(buf, a)) {
            // Casual mention, not a tool call: skip past it, keep it as text.
            from = a + "<image".len;
            continue;
        }
        const after_open = buf[a + "<image".len ..];
        const gt = std.mem.findScalar(u8, after_open, '>') orelse
            return .{ .partial = .{ .text_before = buf[0..a] } };
        const body = after_open[gt + 1 ..];
        const b = std.mem.find(u8, body, close) orelse
            return .{ .partial = .{ .text_before = buf[0..a] } };
        return .{ .call = .{
            .text_before = buf[0..a],
            .attrs = after_open[0..gt],
            .prompt = std.mem.trim(u8, body[0..b], " \n\r\t"),
            .after = body[b + close.len ..],
        } };
    }
    return .none;
}

const testing = std.testing;

test "nextImageCall: a line-anchored call is parsed with surrounding text" {
    const r = nextImageCall("Sure!\n<image>a red fox</image>\nDone.");
    try testing.expectEqualStrings("Sure!\n", r.call.text_before);
    try testing.expectEqualStrings("", r.call.attrs);
    try testing.expectEqualStrings("a red fox", r.call.prompt);
    try testing.expectEqualStrings("\nDone.", r.call.after);
}

test "nextImageCall: attributes are captured verbatim" {
    const r = nextImageCall("<image width=1024 height=1536 seed=42>tall tower</image>");
    try testing.expectEqualStrings(" width=1024 height=1536 seed=42", r.call.attrs);
    try testing.expectEqualStrings("tall tower", r.call.prompt);
}

test "nextImageCall: an inline/casual mention is NOT a call" {
    // The model explaining the tool, mid-sentence, must stay ordinary text.
    try testing.expectEqual(ScanResult.none, nextImageCall("Just write <image>…</image> on its own line."));
    // Backtick-wrapped mention is likewise not line-anchored.
    try testing.expectEqual(ScanResult.none, nextImageCall("Use the `<image>desc</image>` tag."));
}

test "nextImageCall: leading whitespace still counts as line-anchored" {
    const r = nextImageCall("  \t<image>indented but on its own line</image>");
    try testing.expectEqualStrings("indented but on its own line", r.call.prompt);
}

test "nextImageCall: incomplete open tag or body is partial" {
    switch (nextImageCall("here we go\n<image width=102")) {
        .partial => |p| try testing.expectEqualStrings("here we go\n", p.text_before),
        else => return error.TestUnexpectedResult,
    }
    switch (nextImageCall("\n<image>still streaming the promp")) {
        .partial => |p| try testing.expectEqualStrings("\n", p.text_before),
        else => return error.TestUnexpectedResult,
    }
}

test "nextImageCall: plain text yields none" {
    try testing.expectEqual(ScanResult.none, nextImageCall("no tool calls at all here"));
}

test "nextImageCall: multiple calls scanned in sequence via .after" {
    var rest: []const u8 = "<image>one</image>\n<image>two</image>";
    const a = nextImageCall(rest);
    try testing.expectEqualStrings("one", a.call.prompt);
    rest = a.call.after;
    const b = nextImageCall(rest);
    try testing.expectEqualStrings("two", b.call.prompt);
    try testing.expectEqual(ScanResult.none, nextImageCall(b.call.after));
}

/// One piece of a reply, in document order: either prose to render, or a run of
/// consecutive tool calls that should share a single card.
pub const Segment = union(enum) {
    prose: []const u8,
    calls: struct {
        /// Indices into the variant's image list, `[start, start+len)`. `len`
        /// can be FEWER than `n_calls`: a reopened conversation only rebuilt the
        /// renders whose files it could find, and images are only on disk at all
        /// when saving is on.
        start: usize,
        len: usize,
        /// How many calls this run actually contains.
        n_calls: usize,
        /// The literal span of the reply these calls occupy, markup and all.
        /// Carried rather than reconstructed so the section shows what the model
        /// wrote, and so it still shows when no image survived.
        text: []const u8,
    },
};

/// Split a reply into prose and call runs, in the order the model wrote them.
///
/// Consecutive calls (nothing but whitespace between) group into one run, which
/// is what makes a four-image request one 2x2 card rather than four stacked
/// cards. A call with an empty prompt produces no image (see chat.zig), so it
/// advances neither the index nor the run — otherwise every card after one
/// would show the wrong picture.
///
/// `out` is filled up to its length; returns the slice written.
pub fn segments(reply: []const u8, n_images: usize, out: []Segment) []Segment {
    const base = @intFromPtr(reply.ptr);
    var rest = reply;
    var n: usize = 0;
    var next_img: usize = 0;
    var run_start: usize = 0;
    var run_len: usize = 0;
    var run_calls: usize = 0;
    var run_from: usize = 0;
    var run_to: usize = 0;

    const push = struct {
        fn prose(o: []Segment, i: *usize, t: []const u8) void {
            if (std.mem.trim(u8, t, " \t\r\n").len == 0) return;
            if (i.* < o.len) {
                o[i.*] = .{ .prose = t };
                i.* += 1;
            }
        }
        fn run(o: []Segment, i: *usize, start: usize, len: usize, calls: usize, text: []const u8) void {
            if (calls == 0) return;
            if (i.* < o.len) {
                o[i.*] = .{ .calls = .{ .start = start, .len = len, .n_calls = calls, .text = text } };
                i.* += 1;
            }
        }
    };

    while (true) {
        switch (nextImageCall(rest)) {
            .call => |c| {
                if (std.mem.trim(u8, c.text_before, " \t\r\n").len > 0) {
                    push.run(out, &n, run_start, run_len, run_calls, reply[run_from..run_to]);
                    run_len = 0;
                    run_calls = 0;
                    push.prose(out, &n, c.text_before);
                }
                // The call's own span: from where `text_before` ends to where
                // `after` begins. All three are slices of `reply`, so this is
                // pointer arithmetic on one buffer, not a search.
                const from = @intFromPtr(c.text_before.ptr) + c.text_before.len - base;
                const to = @intFromPtr(c.after.ptr) - base;
                if (run_calls == 0) {
                    run_start = next_img;
                    run_from = from;
                }
                run_to = to;
                run_calls += 1;
                // chat.zig only creates an image for a call with a prompt, so
                // the index walk has to skip the same ones or every card after
                // an empty call shows the wrong picture.
                if (c.prompt.len > 0 and next_img < n_images) {
                    run_len += 1;
                    next_img += 1;
                }
                rest = c.after;
            },
            .partial => |pp| {
                push.run(out, &n, run_start, run_len, run_calls, reply[run_from..run_to]);
                push.prose(out, &n, pp.text_before);
                break;
            },
            .none => {
                push.run(out, &n, run_start, run_len, run_calls, reply[run_from..run_to]);
                push.prose(out, &n, rest);
                break;
            },
        }
    }
    return out[0..n];
}

test "a reply splits into prose and call runs in document order" {
    var buf: [8]Segment = undefined;

    // Four back-to-back calls are ONE run: that is the 2x2 card.
    const four =
        "Here you go.\n" ++
        "<image>a</image>\n<image>b</image>\n<image>c</image>\n<image>d</image>\n" ++
        "Enjoy.";
    const s1 = segments(four, 4, &buf);
    try std.testing.expectEqual(@as(usize, 3), s1.len);
    try std.testing.expectEqualStrings("Here you go.\n", s1[0].prose);
    try std.testing.expectEqual(@as(usize, 0), s1[1].calls.start);
    try std.testing.expectEqual(@as(usize, 4), s1[1].calls.len);
    try std.testing.expectEqual(@as(usize, 4), s1[1].calls.n_calls);
    // The span covers every call in the run and nothing else.
    try std.testing.expectEqualStrings(
        "<image>a</image>\n<image>b</image>\n<image>c</image>\n<image>d</image>",
        s1[1].calls.text,
    );
    // The slice keeps the newline that followed the last `</image>`: prose is
    // passed through verbatim rather than trimmed, so nothing is silently
    // dropped from a reply. The markdown parser skips leading blank lines.
    try std.testing.expectEqualStrings("\nEnjoy.", s1[2].prose);

    // Talking between generations splits the run, and the SECOND card must map
    // to the second image, not the first.
    const talked =
        "<image>a</image>\nNow a variation.\n<image>b</image>";
    const s2 = segments(talked, 2, &buf);
    try std.testing.expectEqual(@as(usize, 3), s2.len);
    try std.testing.expectEqual(@as(usize, 0), s2[0].calls.start);
    try std.testing.expectEqual(@as(usize, 1), s2[0].calls.len);
    try std.testing.expectEqualStrings("\nNow a variation.\n", s2[1].prose);
    try std.testing.expectEqual(@as(usize, 1), s2[2].calls.start);
    try std.testing.expectEqual(@as(usize, 1), s2[2].calls.len);
}

test "plain prose and a bare call are each a single segment" {
    var buf: [8]Segment = undefined;
    const only_prose = segments("just talking", 0, &buf);
    try std.testing.expectEqual(@as(usize, 1), only_prose.len);
    try std.testing.expectEqualStrings("just talking", only_prose[0].prose);

    const only_call = segments("<image>a</image>", 1, &buf);
    try std.testing.expectEqual(@as(usize, 1), only_call.len);
    try std.testing.expectEqual(@as(usize, 1), only_call[0].calls.len);
    try std.testing.expectEqualStrings("<image>a</image>", only_call[0].calls.text);

    // Nothing at all produces nothing, rather than an empty prose block that
    // would draw a stray gap in the transcript.
    try std.testing.expectEqual(@as(usize, 0), segments("", 0, &buf).len);
    try std.testing.expectEqual(@as(usize, 0), segments("   \n ", 0, &buf).len);
}

test "an empty-prompt call creates no image, so it must not shift the indices" {
    var buf: [8]Segment = undefined;
    // chat.zig skips a call with no prompt; a naive walk would still advance
    // and the following card would show the wrong picture.
    const s = segments("<image></image>\n<image>real</image>", 1, &buf);
    try std.testing.expectEqual(@as(usize, 1), s.len);
    try std.testing.expectEqual(@as(usize, 0), s[0].calls.start);
    try std.testing.expectEqual(@as(usize, 1), s[0].calls.len);
    // Both calls are in the run's span even though only one made an image.
    try std.testing.expectEqual(@as(usize, 2), s[0].calls.n_calls);
}

test "a half-streamed call renders the prose before it and stops" {
    var buf: [8]Segment = undefined;
    const s = segments("thinking out loud\n<image>half", 0, &buf);
    try std.testing.expectEqual(@as(usize, 1), s.len);
    try std.testing.expectEqualStrings("thinking out loud\n", s[0].prose);
}

test "a run still reports its calls when no image survived" {
    var buf: [8]Segment = undefined;
    // A reopened conversation whose PNGs were never saved: the call is still
    // part of the reply and must remain visible, with no images behind it.
    const s = segments("done\n<image>a</image>\n<image>b</image>", 0, &buf);
    try std.testing.expectEqual(@as(usize, 2), s.len);
    try std.testing.expectEqualStrings("done\n", s[0].prose);
    try std.testing.expectEqual(@as(usize, 0), s[1].calls.len);
    try std.testing.expectEqual(@as(usize, 2), s[1].calls.n_calls);
    try std.testing.expectEqualStrings("<image>a</image>\n<image>b</image>", s[1].calls.text);
}

test "nextImageCall: an answer that is a bare JSON image call is a call" {
    const r = nextImageCall("\n{\"name\": \"generate_image\", \"arguments\": {\"prompt\": \"a \\\"red\\\" fox\"}}");
    try testing.expect(r.call.json);
    try testing.expectEqualStrings("\n", r.call.text_before);
    try testing.expectEqualStrings("a \\\"red\\\" fox", r.call.prompt);
    try testing.expectEqualStrings("", r.call.after);

    const fenced = nextImageCall("```json\n{\n  \"name\": \"generate_image\",\n  \"arguments\": {\n    \"prompt\": \"雪山\"\n  }\n}\n```\nMore.");
    try testing.expectEqualStrings("雪山", fenced.call.prompt);
    try testing.expectEqualStrings("\nMore.", fenced.call.after);

    // `function` in place of `name`, and the prompt at the top level.
    try testing.expectEqualStrings("x", nextImageCall("{\"function\": \"generate_image\", \"prompt\": \"x\"}").call.prompt);
}

test "nextImageCall: other JSON is text, and JSON after prose is not a call" {
    try testing.expectEqual(ScanResult.none, nextImageCall("{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}"));
    try testing.expectEqual(ScanResult.none, nextImageCall("{\"answer\": 4}"));
    try testing.expectEqual(ScanResult.none, nextImageCall("Like this: {\"name\": \"generate_image\", \"arguments\": {\"prompt\": \"x\"}}"));
    try testing.expectEqual(ScanResult.none, nextImageCall("```python\nprint(1)\n```"));
}

test "nextImageCall: a JSON call is pending while it streams, other JSON is not" {
    for ([_][]const u8{ "{", "{\"na", "{\n  \"name\": \"generate_im", "```json\n{\"name\": \"generate_image\", \"arguments\": {\"prompt\": \"a fo", "```js" }) |t| {
        errdefer std.debug.print("pending? {s}\n", .{t});
        try testing.expect(nextImageCall(t) == .partial);
    }
    try testing.expectEqual(ScanResult.none, nextImageCall("{\"answer\": 4, \"more"));
    try testing.expectEqual(ScanResult.none, nextImageCall("{\"name\": \"get_weather\", \"argu"));
}

test "nextImageCall: the tool may be named under any key, its arguments a string" {
    const action = nextImageCall("{\n\"action\": \"generate_image\",\n\"arguments\": \"an apple\"\n}");
    try testing.expectEqualStrings("an apple", action.call.prompt);
    try testing.expectEqualStrings("a", nextImageCall("{\"function_name\": \"generate_image\", \"arguments\": {\"prompt\": \"a\"}}").call.prompt);
    try testing.expectEqualStrings("b", nextImageCall("{\"arguments\": {\"prompt\": \"b\"}, \"tool\": \"generate_image\"}").call.prompt);
    // The tool's name as a prompt is not a call.
    try testing.expectEqual(ScanResult.none, nextImageCall("{\"prompt\": \"generate_image\"}"));
    // Still pending while it streams, whichever key comes first.
    for ([_][]const u8{ "{\"function_name\": \"generate_im", "{\"action\": \"generate_image\", \"argu", "{\"arguments\": {\"prompt\": \"a fo", "{\"arguments\": \"x\", \"na" }) |t| {
        errdefer std.debug.print("pending? {s}\n", .{t});
        try testing.expect(nextImageCall(t) == .partial);
    }
}

test "nextImageCall: a Hermes <tool_call> JSON body naming the image tool is a call" {
    const r = nextImageCall("Sure.\n<tool_call>\n{\"name\": \"generate_image\", \"arguments\": {\"prompt\": \"a fox\"}}\n</tool_call>\nDone.");
    try testing.expect(r.call.json);
    try testing.expectEqualStrings("Sure.\n", r.call.text_before);
    try testing.expectEqualStrings("a fox", r.call.prompt);
    try testing.expectEqualStrings("\nDone.", r.call.after);
    try testing.expectEqual(ScanResult.none, nextImageCall("<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {}}\n</tool_call>"));
}

test "a bare JSON call is one call run" {
    var buf: [4]Segment = undefined;
    const reply = "{\"name\": \"generate_image\", \"arguments\": {\"prompt\": \"a\"}}";
    const s = segments(reply, 1, &buf);
    try testing.expectEqual(@as(usize, 1), s.len);
    try testing.expectEqual(@as(usize, 1), s[0].calls.len);
    try testing.expectEqualStrings(reply, s[0].calls.text);
}

test "nextImageCall: a native K2 generate_image block is a call, other tools are text" {
    const r = nextImageCall("Here:\n<ifm|tool_calls>\n<ifm|tool_call>generate_image\n<ifm|arg_key>prompt</ifm|arg_key>\n<ifm|arg_value>a red fox</ifm|arg_value>\n<ifm|arg_key>width</ifm|arg_key>\n<ifm|arg_value>1024</ifm|arg_value>\n</ifm|tool_call>\n</ifm|tool_calls>\nDone.");
    try testing.expectEqualStrings("Here:\n", r.call.text_before);
    try testing.expectEqualStrings("a red fox", r.call.prompt);
    try testing.expectEqualStrings("\nDone.", r.call.after);
    try testing.expect(std.mem.find(u8, r.call.attrs, "<ifm|arg_key>width</ifm|arg_key>") != null);
    try testing.expectEqual(ScanResult.none, nextImageCall("<ifm|tool_calls>\n<ifm|tool_call>get_weather\n</ifm|tool_call>\n</ifm|tool_calls>"));
    switch (nextImageCall("ok\n<ifm|tool_calls>\n<ifm|tool_call>generate_image\n<ifm|arg_key>pro")) {
        .partial => |p| try testing.expectEqualStrings("ok\n", p.text_before),
        else => return error.TestUnexpectedResult,
    }
}

test "nextImageCall: a native Muse ATEM generate_image block is a call, other tools are text" {
    const r = nextImageCall(
        "Here:\n<atem:function_calls>\n<atem:invoke name=\"generate_image\">\n" ++
            "<atem:parameter name=\"prompt\">a red fox</atem:parameter>\n" ++
            "<atem:parameter name=\"width\">1024</atem:parameter>\n" ++
            "</atem:invoke>\n</atem:function_calls>\nDone.",
    );
    try testing.expect(r.call.atem);
    try testing.expectEqualStrings("Here:\n", r.call.text_before);
    try testing.expectEqualStrings("a red fox", r.call.prompt);
    try testing.expectEqualStrings("\nDone.", r.call.after);
    try testing.expect(std.mem.find(u8, r.call.attrs, "<atem:parameter name=\"width\">") != null);
    try testing.expectEqual(ScanResult.none, nextImageCall(
        "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n</atem:invoke>\n</atem:function_calls>",
    ));
    switch (nextImageCall("ok\n<atem:function_calls>\n<atem:invoke name=\"generate_image\">\n<atem:parameter name=\"pro")) {
        .partial => |p| try testing.expectEqualStrings("ok\n", p.text_before),
        else => return error.TestUnexpectedResult,
    }
}
