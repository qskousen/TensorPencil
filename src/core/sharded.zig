//! A safetensors checkpoint split across files, as diffusers and transformers save
//! one: `<stem>-00001-of-0000N.safetensors` beside `<stem>.safetensors.index.json`.
//! `Container` opens one from the folder, the index or any one shard, and tensors
//! are looked up by name across every shard.

const std = @import("std");
const safetensors = @import("safetensors.zig");
const TensorView = safetensors.TensorView;

pub const Sharded = struct {
    gpa: std.mem.Allocator,
    /// One per shard file, in index order. Each must stay at its address: views
    /// point into them.
    shards: []safetensors.SafeTensors,
    /// Tensor name -> shard. Keys are borrowed from the shards' own indexes.
    which: std.StringArrayHashMapUnmanaged(u32),
    payload_len: usize,

    pub fn open(gpa: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, set: ShardSet) !Sharded {
        return openWith(gpa, io, dir, set, false);
    }

    /// Headers only, what a folder scan uses.
    pub fn openHeader(gpa: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, set: ShardSet) !Sharded {
        return openWith(gpa, io, dir, set, true);
    }

    fn openWith(gpa: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, set: ShardSet, header_only: bool) !Sharded {
        const shards = try gpa.alloc(safetensors.SafeTensors, set.files.len);
        var opened: usize = 0;
        errdefer {
            for (shards[0..opened]) |*s| s.deinit();
            gpa.free(shards);
        }
        for (set.files, shards) |name, *s| {
            s.* = if (header_only)
                try safetensors.SafeTensors.openHeaderIn(gpa, io, dir, name)
            else
                try safetensors.SafeTensors.openIn(gpa, io, dir, name);
            opened += 1;
        }

        var which: std.StringArrayHashMapUnmanaged(u32) = .empty;
        errdefer which.deinit(gpa);
        var payload: usize = 0;
        for (shards, 0..) |*s, k| {
            payload += s.payload_len;
            for (s.names()) |n| {
                const gop = try which.getOrPut(gpa, n);
                if (gop.found_existing) {
                    std.log.err("tensor {s} is in both {s} and {s}", .{ n, set.files[gop.value_ptr.*], set.files[k] });
                    return error.DuplicateTensor;
                }
                gop.value_ptr.* = @intCast(k);
            }
        }
        return .{ .gpa = gpa, .shards = shards, .which = which, .payload_len = payload };
    }

    pub fn deinit(self: *Sharded) void {
        self.which.deinit(self.gpa);
        for (self.shards) |*s| s.deinit();
        self.gpa.free(self.shards);
        self.* = undefined;
    }

    pub fn get(self: *const Sharded, name: []const u8) ?TensorView {
        const k = self.which.get(name) orelse return null;
        return self.shards[k].get(name);
    }

    pub fn count(self: *const Sharded) usize {
        return self.which.count();
    }

    pub fn names(self: *const Sharded) []const []const u8 {
        return self.which.keys();
    }

    /// The first shard's `__metadata__`, where diffusers writes its format tag.
    pub fn metadata(self: *const Sharded) ?std.json.ObjectMap {
        return self.shards[0].metadata;
    }

    pub fn readTo(self: *const Sharded, dst: []u8, src: []const u8) bool {
        for (self.shards) |*s| if (s.readTo(dst, src)) return true;
        return false;
    }
};

/// The shard files of a split checkpoint, relative to the directory it was opened in.
pub const ShardSet = struct {
    files: []const []const u8,

    pub fn deinit(self: ShardSet, gpa: std.mem.Allocator) void {
        for (self.files) |f| gpa.free(f);
        gpa.free(self.files);
    }
};

const index_suffix = ".safetensors.index.json";

/// The shards `path` names, or null when it is not a split checkpoint: a folder holding
/// one `*.safetensors.index.json`, that index itself, or one shard (`-0000k-of-0000n`).
pub fn resolve(gpa: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, path: []const u8) !?ShardSet {
    const st = try dir.statFile(io, path, .{});
    if (st.kind == .directory) {
        var sub = try dir.openDir(io, path, .{ .iterate = true });
        defer sub.close(io);
        var found: ?[]u8 = null;
        defer if (found) |f| gpa.free(f);
        var it = sub.iterate();
        while (try it.next(io)) |e| {
            if (e.kind != .file or !std.mem.endsWith(u8, e.name, index_suffix)) continue;
            if (found != null) return error.SeveralIndexesInFolder;
            found = try gpa.dupe(u8, e.name);
        }
        const idx = found orelse return null;
        return try fromIndex(gpa, io, dir, path, idx);
    }
    const base = std.Io.Dir.path.basename(path);
    const parent = std.Io.Dir.path.dirname(path) orelse ".";
    if (std.mem.endsWith(u8, base, index_suffix)) return try fromIndex(gpa, io, dir, parent, base);
    const shard = parseShardName(base) orelse return null;
    // Prefer the index, which also says which shard holds each tensor; fall back to
    // the numbering when a folder was copied without it.
    var buf: [std.fs.max_name_bytes]u8 = undefined;
    const idx = std.fmt.bufPrint(&buf, "{s}{s}", .{ shard.stem, index_suffix }) catch return null;
    if (fileExists(io, dir, parent, idx)) return try fromIndex(gpa, io, dir, parent, idx);
    return try fromNumbering(gpa, parent, shard);
}

/// What a render's metadata calls the checkpoint at `path`: a file's stem, or for a
/// split checkpoint its folder's name, the parent's when the folder is a diffusers
/// component (`.../Fibo-1.5/transformer` is "Fibo-1.5"). Borrows from `path`.
pub fn displayName(io: std.Io, path: []const u8) []const u8 {
    const trimmed = std.mem.trimEnd(u8, path, "/");
    const base = std.Io.Dir.path.basename(trimmed);
    const is_dir = if (std.Io.Dir.cwd().statFile(io, trimmed, .{})) |st| st.kind == .directory else |_| false;
    const folder = if (is_dir)
        trimmed
    else if (std.mem.endsWith(u8, base, index_suffix) or parseShardName(base) != null)
        std.Io.Dir.path.dirname(trimmed) orelse return std.Io.Dir.path.stem(base)
    else
        return std.Io.Dir.path.stem(trimmed);
    const name = std.Io.Dir.path.basename(folder);
    for ([_][]const u8{ "transformer", "unet", "text_encoder", "text_encoder_2", "text_encoder_3", "vae" }) |c| {
        if (std.mem.eql(u8, name, c)) {
            const parent = std.Io.Dir.path.dirname(folder) orelse return name;
            return std.Io.Dir.path.basename(parent);
        }
    }
    return name;
}

/// For a folder that is not a split checkpoint, its one checkpoint file (`.safetensors`
/// or `.gguf`), as a diffusers component folder holds; caller frees. Null when `path`
/// is not a folder.
pub fn singleInFolder(gpa: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, path: []const u8) !?[]u8 {
    const st = dir.statFile(io, path, .{}) catch return null;
    if (st.kind != .directory) return null;
    var sub = try dir.openDir(io, path, .{ .iterate = true });
    defer sub.close(io);
    var found: ?[]u8 = null;
    errdefer if (found) |f| gpa.free(f);
    var it = sub.iterate();
    while (try it.next(io)) |e| {
        if (e.kind != .file) continue;
        if (!std.mem.endsWith(u8, e.name, ".safetensors") and !std.mem.endsWith(u8, e.name, ".gguf")) continue;
        if (found != null) return error.SeveralCheckpointsInFolder;
        found = try joinOwned(gpa, path, e.name);
    }
    return found orelse error.NoCheckpointInFolder;
}

/// Whether `name` is a shard after the first, which a folder scan skips: the first
/// one stands for the whole set.
pub fn isLaterShard(name: []const u8) bool {
    const sh = parseShardName(name) orelse return false;
    const core = name[0 .. name.len - ".safetensors".len];
    const of = std.mem.findLast(u8, core, "-of-").?;
    return (std.fmt.parseInt(u32, core[sh.stem.len + 1 .. of], 10) catch return false) != 1;
}

const ShardName = struct { stem: []const u8, total: u32, width: usize };

/// `<stem>-00001-of-00002.safetensors` -> stem and total, or null.
fn parseShardName(name: []const u8) ?ShardName {
    const ext = ".safetensors";
    if (!std.mem.endsWith(u8, name, ext)) return null;
    const core = name[0 .. name.len - ext.len];
    const of = std.mem.findLast(u8, core, "-of-") orelse return null;
    const total_s = core[of + 4 ..];
    const dash = std.mem.findScalarLast(u8, core[0..of], '-') orelse return null;
    const idx_s = core[dash + 1 .. of];
    if (idx_s.len == 0 or idx_s.len != total_s.len) return null;
    _ = std.fmt.parseInt(u32, idx_s, 10) catch return null;
    const total = std.fmt.parseInt(u32, total_s, 10) catch return null;
    if (total == 0) return null;
    return .{ .stem = core[0..dash], .total = total, .width = total_s.len };
}

fn fileExists(io: std.Io, dir: std.Io.Dir, parent: []const u8, name: []const u8) bool {
    var sub = dir.openDir(io, parent, .{}) catch return false;
    defer sub.close(io);
    sub.access(io, name, .{}) catch return false;
    return true;
}

fn joinOwned(gpa: std.mem.Allocator, parent: []const u8, name: []const u8) ![]u8 {
    return std.Io.Dir.path.join(gpa, &.{ parent, name });
}

/// The distinct files in the index's `weight_map`, in shard order.
fn fromIndex(gpa: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, parent: []const u8, index_name: []const u8) !ShardSet {
    const index_path = try joinOwned(gpa, parent, index_name);
    defer gpa.free(index_path);
    const text = try dir.readFileAlloc(io, index_path, gpa, .limited(64 << 20));
    defer gpa.free(text);
    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, text, .{});
    defer parsed.deinit();
    const map = switch (parsed.value) {
        .object => |o| o.get("weight_map") orelse return error.BadShardIndex,
        else => return error.BadShardIndex,
    };
    if (map != .object) return error.BadShardIndex;

    var seen: std.StringArrayHashMapUnmanaged(void) = .empty;
    defer seen.deinit(gpa);
    for (map.object.values()) |v| {
        if (v != .string) return error.BadShardIndex;
        try seen.put(gpa, v.string, {});
    }
    if (seen.count() == 0) return error.BadShardIndex;
    const sorted = try gpa.dupe([]const u8, seen.keys());
    defer gpa.free(sorted);
    std.mem.sort([]const u8, sorted, {}, struct {
        fn lt(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.order(u8, a, b) == .lt;
        }
    }.lt);

    const files = try gpa.alloc([]const u8, sorted.len);
    var made: usize = 0;
    errdefer {
        for (files[0..made]) |f| gpa.free(f);
        gpa.free(files);
    }
    for (sorted, files) |name, *f| {
        f.* = try joinOwned(gpa, parent, name);
        made += 1;
    }
    return .{ .files = files };
}

fn fromNumbering(gpa: std.mem.Allocator, parent: []const u8, shard: ShardName) !ShardSet {
    const files = try gpa.alloc([]const u8, shard.total);
    var made: usize = 0;
    errdefer {
        for (files[0..made]) |f| gpa.free(f);
        gpa.free(files);
    }
    for (files, 1..) |*f, k| {
        var buf: [std.fs.max_name_bytes]u8 = undefined;
        const name = try std.fmt.bufPrint(&buf, "{s}-{d:0>[3]}-of-{d:0>[3]}.safetensors", .{ shard.stem, k, shard.total, shard.width });
        f.* = try joinOwned(gpa, parent, name);
        made += 1;
    }
    return .{ .files = files };
}

fn writeShard(io: std.Io, dir: std.Io.Dir, name: []const u8, comptime header: []const u8, payload: []const u8) !void {
    var buf: [8 + header.len + 64]u8 = undefined;
    std.mem.writeInt(u64, buf[0..8], header.len, .little);
    @memcpy(buf[8..][0..header.len], header);
    @memcpy(buf[8 + header.len ..][0..payload.len], payload);
    try dir.writeFile(io, .{ .sub_path = name, .data = buf[0 .. 8 + header.len + payload.len] });
}

test "a split checkpoint opens from its folder, its index or one shard" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDir(io, "tr", .default_dir);
    const one = [_]u8{ 0, 0, 128, 63 }; // f32 1.0
    const two = [_]u8{ 0, 0, 0, 64 }; // f32 2.0
    try writeShard(io, tmp.dir, "tr/m-00001-of-00002.safetensors", "{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}", &one);
    try writeShard(io, tmp.dir, "tr/m-00002-of-00002.safetensors", "{\"b\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}", &two);

    // Without the index, the numbering finds both.
    {
        const set = (try resolve(gpa, io, tmp.dir, "tr/m-00002-of-00002.safetensors")).?;
        defer set.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 2), set.files.len);
    }
    try tmp.dir.writeFile(io, .{ .sub_path = "tr/m.safetensors.index.json", .data = "{\"metadata\":{},\"weight_map\":{\"b\":\"m-00002-of-00002.safetensors\",\"a\":\"m-00001-of-00002.safetensors\"}}" });
    for ([_][]const u8{ "tr", "tr/m.safetensors.index.json", "tr/m-00001-of-00002.safetensors" }) |p| {
        const set = (try resolve(gpa, io, tmp.dir, p)).?;
        defer set.deinit(gpa);
        var sh = try Sharded.open(gpa, io, tmp.dir, set);
        defer sh.deinit();
        try std.testing.expectEqual(@as(usize, 2), sh.count());
        try std.testing.expectEqual(@as(f32, 1.0), try sh.get("a").?.asScalarF32());
        try std.testing.expectEqual(@as(f32, 2.0), try sh.get("b").?.asScalarF32());
        try std.testing.expect(sh.get("c") == null);
    }
    // A plain file is not sharded, nor is a folder holding one, which opens that file.
    try writeShard(io, tmp.dir, "single.safetensors", "{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}", &one);
    try std.testing.expect((try resolve(gpa, io, tmp.dir, "single.safetensors")) == null);
    try std.testing.expect((try singleInFolder(gpa, io, tmp.dir, "single.safetensors")) == null);
    try tmp.dir.createDir(io, "vae", .default_dir);
    try writeShard(io, tmp.dir, "vae/model.safetensors", "{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}", &one);
    try tmp.dir.writeFile(io, .{ .sub_path = "vae/config.json", .data = "{}" });
    try std.testing.expect((try resolve(gpa, io, tmp.dir, "vae")) == null);
    const f = (try singleInFolder(gpa, io, tmp.dir, "vae")).?;
    defer gpa.free(f);
    try std.testing.expectEqualStrings("vae/model.safetensors", f);
}

test "displayName names a split checkpoint by its model folder" {
    const io = std.testing.io;
    try std.testing.expectEqualStrings("Fibo-1.5", displayName(io, "/nowhere/Fibo-1.5/transformer/diffusion_pytorch_model-00001-of-00002.safetensors"));
    try std.testing.expectEqualStrings("Fibo-1.5", displayName(io, "/nowhere/Fibo-1.5/text_encoder/model.safetensors.index.json"));
    try std.testing.expectEqualStrings("fibo15_bf16", displayName(io, "/nowhere/fibo15_bf16.safetensors"));
}

test "parseShardName" {
    const s = parseShardName("diffusion_pytorch_model-00001-of-00002.safetensors").?;
    try std.testing.expectEqualStrings("diffusion_pytorch_model", s.stem);
    try std.testing.expectEqual(@as(u32, 2), s.total);
    try std.testing.expect(parseShardName("model.safetensors") == null);
    try std.testing.expect(parseShardName("a-1-of-00002.safetensors") == null);
}
