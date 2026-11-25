//! The trigger words a LoRA's training left in its safetensors header: what a
//! prompt has to say for the LoRA to do anything.
//!
//! Sources, each read only when every one above it found no word:
//!
//! 1. `modelspec.trigger_phrase` and `trigger_words`, written by the trainer.
//!    Present but empty means the file needs no word, unless a source below
//!    finds one: an empty field is also what a metadata template leaves.
//! 2. kohya's DreamBooth `class_tokens` in `ss_datasets`.
//! 3. kohya's `ss_tag_frequency`: a tag on every caption of a dataset folder is
//!    a word the LoRA learned to expect. Generic tags qualify too (`1girl` on a
//!    character LoRA's every image), which is why this is a suggestion.
//! 4. `modelspec.title` of a run from Civitai's trainer, recognised by its
//!    `training_<job>` output name. That trainer stores the trigger word it was
//!    given there; seen on its files, documented nowhere.
//!
//! A file none of these speak for is `.none`, which says nothing about whether
//! it needs a word: a slider or a distillation LoRA is always on and records
//! that nowhere.
const std = @import("std");
const WeightStore = @import("tp_core").weights.WeightStore;

pub const Source = enum {
    none,
    metadata,
    class_tokens,
    captions,
    trainer_title,
    /// Civitai's `trainedWords`, fetched only on the user's request.
    civitai,
};

/// More than this is a caption corpus, not a trigger list.
pub const max_words = 16;

/// A dataset folder with fewer images shares every tag by accident.
const min_folder_images = 3;

pub const Triggers = struct {
    /// Each one is what goes into a prompt as written, so a phrase stays whole.
    words: []const []const u8 = &.{},
    source: Source = .none,

    /// Known to need no word, which is not the same as no word known.
    pub fn alwaysOn(self: Triggers) bool {
        return self.words.len == 0 and (self.source == .metadata or self.source == .civitai);
    }

    /// Inferred from how the file was trained rather than written down.
    pub fn inferred(self: Triggers) bool {
        return self.source == .captions or self.source == .trainer_title;
    }

    pub fn dupe(self: Triggers, a: std.mem.Allocator) !Triggers {
        const words = try a.alloc([]const u8, self.words.len);
        for (self.words, words) |w, *o| o.* = try a.dupe(u8, w);
        return .{ .words = words, .source = self.source };
    }
};

/// A list from elsewhere (Civitai's `trainedWords`) under the same rules as the
/// header's: trimmed, unique, capped. Each entry stays whole.
pub fn fromList(a: std.mem.Allocator, raw: []const []const u8, source: Source) !Triggers {
    var words: Words = .{};
    for (raw) |w| try words.add(w);
    return words.finish(a, source);
}

pub fn fromStore(a: std.mem.Allocator, store: WeightStore) !Triggers {
    return extract(a, StoreMeta{ .store = store });
}

const StoreMeta = struct {
    store: WeightStore,
    fn get(self: StoreMeta, key: []const u8) ?[]const u8 {
        return self.store.metaString(key);
    }
};

/// `meta.get(key)` answers a header string or null. Words are allocated in `a`.
/// A field that does not parse is skipped, never an error: the header was
/// written by whatever trained the file.
pub fn extract(a: std.mem.Allocator, meta: anytype) !Triggers {
    var scratch = std.heap.ArenaAllocator.init(a);
    defer scratch.deinit();
    const s = scratch.allocator();

    var words: Words = .{};
    const said_none = try explicit(s, meta, &words);
    if (words.n > 0) return words.finish(a, .metadata);
    try classTokens(s, meta, &words);
    if (words.n > 0) return words.finish(a, .class_tokens);
    try captions(s, meta, &words);
    if (words.n > 0) return words.finish(a, .captions);
    if (said_none) return .{ .source = .metadata };
    if (trainerTitle(meta)) |t| {
        try words.add(t);
        return words.finish(a, .trainer_title);
    }
    return .{};
}

/// Trimmed, case-insensitively unique, capped at `max_words`. Borrows its
/// strings until `finish` copies them out.
const Words = struct {
    items: [max_words][]const u8 = undefined,
    n: usize = 0,

    fn add(self: *Words, raw: []const u8) !void {
        const w = std.mem.trim(u8, raw, " \t\r\n");
        if (w.len == 0 or self.n == max_words) return;
        for (self.items[0..self.n]) |have| if (std.ascii.eqlIgnoreCase(have, w)) return;
        self.items[self.n] = w;
        self.n += 1;
    }

    fn finish(self: *const Words, a: std.mem.Allocator, source: Source) !Triggers {
        const t: Triggers = .{ .words = self.items[0..self.n], .source = source };
        return t.dupe(a);
    }
};

/// Returns whether a field was present, which with no words means "none needed".
fn explicit(s: std.mem.Allocator, meta: anytype, words: *Words) !bool {
    var present = false;
    if (meta.get("modelspec.trigger_phrase")) |phrase| {
        present = true;
        try words.add(phrase);
    }
    if (meta.get("trigger_words")) |text| {
        present = true;
        const t = std.mem.trim(u8, text, " \t\r\n");
        if (t.len > 0 and t[0] == '[') {
            const v = std.json.parseFromSliceLeaky(std.json.Value, s, t, .{}) catch return present;
            if (v == .array) for (v.array.items) |item| if (item == .string) try words.add(item.string);
        } else {
            var it = std.mem.splitScalar(u8, t, ',');
            while (it.next()) |w| try words.add(w);
        }
    }
    return present;
}

fn classTokens(s: std.mem.Allocator, meta: anytype, words: *Words) !void {
    const text = meta.get("ss_datasets") orelse return;
    const v = std.json.parseFromSliceLeaky(std.json.Value, s, text, .{}) catch return;
    if (v != .array) return;
    for (v.array.items) |ds| {
        const subsets = field(ds, "subsets") orelse continue;
        if (subsets != .array) continue;
        for (subsets.array.items) |sub| {
            const ct = field(sub, "class_tokens") orelse continue;
            if (ct == .string) try words.add(ct.string);
        }
    }
}

fn captions(s: std.mem.Allocator, meta: anytype, words: *Words) !void {
    const text = meta.get("ss_tag_frequency") orelse return;
    const tf = std.json.parseFromSliceLeaky(std.json.Value, s, text, .{}) catch return;
    if (tf != .object) return;
    const counts = try imageCounts(s, meta);

    // How many training images each tag is on every caption of, summed over the
    // folders where it is. Insertion order is the trainer's, which breaks ties.
    var cover: std.array_hash_map.String(u64) = .empty;
    for (tf.object.keys(), tf.object.values()) |dir, tags| {
        const n = counts.get(dir) orelse continue;
        if (n < min_folder_images or tags != .object) continue;
        for (tags.object.keys(), tags.object.values()) |tag, c| {
            if (c != .integer or c.integer < 0 or @as(u64, @intCast(c.integer)) < n) continue;
            const w = std.mem.trim(u8, tag, " \t\r\n");
            if (w.len == 0) continue;
            const gop = try cover.getOrPut(s, w);
            if (!gop.found_existing) gop.value_ptr.* = 0;
            gop.value_ptr.* += n;
        }
    }
    const Sort = struct {
        vals: []const u64,
        pub fn lessThan(ctx: @This(), x: usize, y: usize) bool {
            return ctx.vals[x] > ctx.vals[y];
        }
    };
    cover.sort(Sort{ .vals = cover.values() });
    for (cover.keys()) |w| try words.add(w);
}

/// Images per dataset folder, keyed as `ss_tag_frequency` keys them: from
/// `ss_dataset_dirs`, else from `ss_datasets`' subsets by the folder's base name.
fn imageCounts(s: std.mem.Allocator, meta: anytype) !std.StringHashMapUnmanaged(u64) {
    var out: std.StringHashMapUnmanaged(u64) = .empty;
    if (meta.get("ss_dataset_dirs")) |text| {
        if (std.json.parseFromSliceLeaky(std.json.Value, s, text, .{})) |v| {
            if (v == .object) for (v.object.keys(), v.object.values()) |dir, d| {
                if (count(d)) |n| try out.put(s, dir, n);
            };
        } else |_| {}
    }
    if (meta.get("ss_datasets")) |text| {
        if (std.json.parseFromSliceLeaky(std.json.Value, s, text, .{})) |v| {
            if (v == .array) for (v.array.items) |ds| {
                const subsets = field(ds, "subsets") orelse continue;
                if (subsets != .array) continue;
                for (subsets.array.items) |sub| {
                    const dir = field(sub, "image_dir") orelse continue;
                    if (dir != .string) continue;
                    const n = count(sub) orelse continue;
                    const gop = try out.getOrPut(s, baseName(dir.string));
                    if (!gop.found_existing) gop.value_ptr.* = n;
                }
            };
        } else |_| {}
    }
    return out;
}

fn count(v: std.json.Value) ?u64 {
    const c = field(v, "img_count") orelse return null;
    if (c != .integer or c.integer <= 0) return null;
    return @intCast(c.integer);
}

fn field(v: std.json.Value, name: []const u8) ?std.json.Value {
    if (v != .object) return null;
    return v.object.get(name);
}

/// The last path component under either separator: the trainer's OS, not ours,
/// wrote the path.
fn baseName(path: []const u8) []const u8 {
    const trimmed = std.mem.trimEnd(u8, path, "/\\");
    const last = std.mem.findLastAny(u8, trimmed, "/\\") orelse return trimmed;
    return trimmed[last + 1 ..];
}

fn trainerTitle(meta: anytype) ?[]const u8 {
    const output = meta.get("ss_output_name") orelse return null;
    if (!std.mem.startsWith(u8, output, "training_")) return null;
    const title = std.mem.trim(u8, meta.get("modelspec.title") orelse return null, " \t\r\n");
    return if (title.len == 0) null else title;
}

// ------------------------------------------------------------------- tests

const testing = std.testing;

const TestMeta = struct {
    kv: []const [2][]const u8,
    fn get(self: TestMeta, key: []const u8) ?[]const u8 {
        for (self.kv) |p| if (std.mem.eql(u8, p[0], key)) return p[1];
        return null;
    }
};

fn run(kv: []const [2][]const u8) !struct { arena: std.heap.ArenaAllocator, t: Triggers } {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    errdefer arena.deinit();
    const t = try extract(arena.allocator(), TestMeta{ .kv = kv });
    return .{ .arena = arena, .t = t };
}

fn expectWords(t: Triggers, want: []const []const u8) !void {
    errdefer {
        std.debug.print("got {d} words ({t}):", .{ t.words.len, t.source });
        for (t.words) |w| std.debug.print(" [{s}]", .{w});
        std.debug.print("\n", .{});
    }
    try testing.expectEqual(want.len, t.words.len);
    for (want, t.words) |w, g| try testing.expectEqualStrings(w, g);
}

test "a written trigger phrase wins and stays one phrase" {
    var r = try run(&.{
        .{ "modelspec.trigger_phrase", " harrowed text logo, dripping " },
        .{ "ss_tag_frequency", "{\"img\":{\"other\":5}}" },
        .{ "ss_dataset_dirs", "{\"img\":{\"n_repeats\":1,\"img_count\":5}}" },
    });
    defer r.arena.deinit();
    try testing.expectEqual(Source.metadata, r.t.source);
    try expectWords(r.t, &.{"harrowed text logo, dripping"});
}

test "trigger_words reads a JSON array or a comma list, deduplicated" {
    {
        var r = try run(&.{.{ "trigger_words", "[\"Neda\", \" neda \", \"ink wash\"]" }});
        defer r.arena.deinit();
        try expectWords(r.t, &.{ "Neda", "ink wash" });
    }
    {
        var r = try run(&.{.{ "trigger_words", "xibalba, carapace" }});
        defer r.arena.deinit();
        try expectWords(r.t, &.{ "xibalba", "carapace" });
    }
}

test "an empty written field means always on, unless the captions name a word" {
    {
        var r = try run(&.{.{ "trigger_words", "[]" }});
        defer r.arena.deinit();
        try testing.expect(r.t.alwaysOn());
    }
    {
        var r = try run(&.{.{ "modelspec.trigger_phrase", "" }});
        defer r.arena.deinit();
        try testing.expect(r.t.alwaysOn());
    }
    var r = try run(&.{
        .{ "modelspec.trigger_phrase", "" },
        .{ "ss_tag_frequency", "{\"img\":{\"sarashi\":4,\"smile\":2}}" },
        .{ "ss_dataset_dirs", "{\"img\":{\"n_repeats\":5,\"img_count\":4}}" },
    });
    defer r.arena.deinit();
    try testing.expect(!r.t.alwaysOn());
    try testing.expectEqual(Source.captions, r.t.source);
    try expectWords(r.t, &.{"sarashi"});
}

test "a caption tag counts only when it is on every image of its folder" {
    // Counts are per image, not per repeat: 43 images at 5 repeats count 43.
    var r = try run(&.{
        .{ "ss_tag_frequency", "{\"img\":{\"sarashi\":43,\"1girl\":43,\"solo\":42,\" \":43}}" },
        .{ "ss_dataset_dirs", "{\"img\":{\"n_repeats\":5,\"img_count\":43}}" },
    });
    defer r.arena.deinit();
    try testing.expectEqual(Source.captions, r.t.source);
    try testing.expect(r.t.inferred());
    try expectWords(r.t, &.{ "sarashi", "1girl" });
}

test "several folders give several words, the widest first" {
    var r = try run(&.{
        .{ "ss_tag_frequency", "{\"7_suit\":{\"suit\":15,\"inflatable\":15},\"5_dress\":{\"dress\":5,\"inflatable\":5},\"2_tiny\":{\"tiny\":2}}" },
        .{ "ss_dataset_dirs", "{\"7_suit\":{\"n_repeats\":7,\"img_count\":15},\"5_dress\":{\"n_repeats\":5,\"img_count\":5},\"2_tiny\":{\"n_repeats\":2,\"img_count\":2}}" },
    });
    defer r.arena.deinit();
    // `tiny`'s folder is too small to tell a trigger from a shared tag.
    try expectWords(r.t, &.{ "inflatable", "suit", "dress" });
}

test "image counts come from ss_datasets when the dirs field is missing" {
    var r = try run(&.{
        .{ "ss_tag_frequency", "{\"img\":{\"myne\":10,\"long hair\":9}}" },
        .{ "ss_datasets", "[{\"subsets\":[{\"image_dir\":\"C:\\\\train\\\\img\",\"img_count\":10,\"class_tokens\":null}]}]" },
    });
    defer r.arena.deinit();
    try expectWords(r.t, &.{"myne"});
}

test "a folder whose image count is unknown names nothing" {
    var r = try run(&.{.{ "ss_tag_frequency", "{\"img\":{\"myne\":10}}" }});
    defer r.arena.deinit();
    try testing.expectEqual(Source.none, r.t.source);
}

test "DreamBooth class tokens come before captions" {
    var r = try run(&.{
        .{ "ss_datasets", "[{\"subsets\":[{\"image_dir\":\"x\",\"img_count\":5,\"class_tokens\":\"sks dog\"}]}]" },
        .{ "ss_tag_frequency", "{\"x\":{\"sks dog\":5,\"grass\":5}}" },
    });
    defer r.arena.deinit();
    try testing.expectEqual(Source.class_tokens, r.t.source);
    try expectWords(r.t, &.{"sks dog"});
}

test "Civitai's trainer keeps the trigger as the title, and only its runs are read that way" {
    {
        var r = try run(&.{
            .{ "ss_output_name", "training_12100319-20260925225929461-0hjk" },
            .{ "modelspec.title", "XIBALBA" },
            .{ "ss_tag_frequency", "{\"1_\":{\"\":1}}" },
        });
        defer r.arena.deinit();
        try testing.expectEqual(Source.trainer_title, r.t.source);
        try expectWords(r.t, &.{"XIBALBA"});
    }
    {
        var r = try run(&.{
            .{ "ss_output_name", "training_8547008-20260710224208864" },
            .{ "modelspec.title", "" },
        });
        defer r.arena.deinit();
        try testing.expectEqual(Source.none, r.t.source);
    }
    var r = try run(&.{
        .{ "ss_output_name", "Sarashi" },
        .{ "modelspec.title", "Sarashi" },
    });
    defer r.arena.deinit();
    try testing.expectEqual(Source.none, r.t.source);
    try testing.expect(!r.t.alwaysOn());
}

test "malformed fields are skipped, not fatal" {
    var r = try run(&.{
        .{ "trigger_words", "[\"unterminated" },
        .{ "ss_tag_frequency", "{not json" },
        .{ "ss_dataset_dirs", "[]" },
        .{ "ss_datasets", "{\"subsets\":3}" },
    });
    defer r.arena.deinit();
    // The broken trigger_words was still present, so it reads as "none needed".
    try testing.expect(r.t.alwaysOn());
}

test "the word list is capped" {
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(testing.allocator);
    try buf.appendSlice(testing.allocator, "[");
    for (0..max_words + 5) |i| {
        if (i > 0) try buf.appendSlice(testing.allocator, ",");
        try buf.print(testing.allocator, "\"w{d}\"", .{i});
    }
    try buf.appendSlice(testing.allocator, "]");
    var r = try run(&.{.{ "trigger_words", buf.items }});
    defer r.arena.deinit();
    try testing.expectEqual(@as(usize, max_words), r.t.words.len);
}
