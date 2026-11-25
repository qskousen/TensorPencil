//! A LoRA's trigger words from Civitai, asked only when the user presses the
//! button for that one file. Nothing here starts on its own, and the one thing
//! sent to civitai.com is the file's BLAKE3.
//!
//! The digest comes from the host that holds the file (`/v1/pull/<id>/manifest`
//! hashes it there), so a file on a remote machine is never moved to ask about
//! it. Answers, a 404 included, are kept in `civitai.json` beside the prompt
//! library and keyed by catalog id, so a file is asked about once.
//!
//! A lookup thread is detached, not joined: an HTTPS request has no timeout to
//! wait out at exit. The job is freed by whichever of the thread and its owner
//! lets go last.
const std = @import("std");
const Io = std.Io;
const tp = @import("TensorPencil");
const link = @import("serve").link;
const blob = @import("serve").blob;
const catalog = @import("shared").catalog;

const lora_meta = tp.models.lora_meta;
const log = std.log.scoped(.civitai);

pub const file_name = "civitai.json";
const store_version: u32 = 1;
const max_file_bytes: Io.Limit = @fromBackingInt(@intCast(4 << 20));
/// A model version's JSON is tens of KB; a body past this is not one.
const max_response_bytes: usize = 2 << 20;
const api_by_hash = "https://civitai.com/api/v1/model-versions/by-hash/";

/// What Civitai said about one file.
pub const Answer = struct {
    id: catalog.ModelId = 0,
    /// False for a 404: Civitai holds no published file with that hash.
    found: bool = false,
    words: []const []const u8 = &.{},
    model: []const u8 = "",
    version: []const u8 = "",
    base_model: []const u8 = "",
    model_id: u64 = 0,
    version_id: u64 = 0,

    pub fn triggers(self: *const Answer) lora_meta.Triggers {
        return .{ .words = self.words, .source = .civitai };
    }

    /// The model's page, empty when there is none to link.
    pub fn pageUrl(self: *const Answer, buf: []u8) []const u8 {
        if (!self.found or self.model_id == 0) return "";
        return std.mem.print(buf, "https://civitai.com/models/{d}?modelVersionId={d}", .{ self.model_id, self.version_id }) catch "";
    }

    fn dupe(self: Answer, a: std.mem.Allocator) !Answer {
        var out = self;
        const t = try lora_meta.fromList(a, self.words, .civitai);
        out.words = t.words;
        out.model = try a.dupe(u8, self.model);
        out.version = try a.dupe(u8, self.version);
        out.base_model = try a.dupe(u8, self.base_model);
        return out;
    }
};

/// The fields of Civitai's model-version JSON this reads. Any may be missing or
/// null.
const Version = struct {
    id: ?u64 = null,
    modelId: ?u64 = null,
    name: ?[]const u8 = null,
    baseModel: ?[]const u8 = null,
    trainedWords: ?[]const ?[]const u8 = null,
    model: ?struct { name: ?[]const u8 = null } = null,
};

/// A 200 body from `by-hash`, as an `Answer` in `a`.
pub fn parseVersion(a: std.mem.Allocator, id: catalog.ModelId, body: []const u8) !Answer {
    const v = try std.json.parseFromSliceLeaky(Version, a, body, .{ .ignore_unknown_fields = true, .allocate = .alloc_always });
    var raw: std.ArrayList([]const u8) = .empty;
    if (v.trainedWords) |ws| for (ws) |w| if (w) |s| try raw.append(a, s);
    const t = try lora_meta.fromList(a, raw.items, .civitai);
    return .{
        .id = id,
        .found = true,
        .words = t.words,
        .model = if (v.model) |m| m.name orelse "" else "",
        .version = v.name orelse "",
        .base_model = v.baseModel orelse "",
        .model_id = v.modelId orelse 0,
        .version_id = v.id orelse 0,
    };
}

/// The remembered answers. Arena-owned; a replaced answer's bytes stay in the
/// arena, which is a few hundred bytes per press.
pub const Store = struct {
    arena: std.heap.ArenaAllocator,
    answers: std.ArrayList(Answer) = .empty,
    path: ?[]const u8 = null,

    pub fn init(gpa: std.mem.Allocator) Store {
        return .{ .arena = std.heap.ArenaAllocator.init(gpa) };
    }

    pub fn deinit(self: *Store) void {
        self.arena.deinit();
    }

    pub fn get(self: *const Store, id: catalog.ModelId) ?*const Answer {
        for (self.answers.items) |*x| if (x.id == id) return x;
        return null;
    }

    pub fn put(self: *Store, ans: Answer) !void {
        const a = self.arena.allocator();
        const owned = try ans.dupe(a);
        for (self.answers.items) |*x| if (x.id == ans.id) {
            x.* = owned;
            return;
        };
        try self.answers.append(a, owned);
    }

    /// Read `dir/civitai.json`. A missing or unreadable file is an empty store
    /// and is left alone, so a bad parse never overwrites what it could not read.
    pub fn open(self: *Store, io: Io, dir: []const u8) void {
        const a = self.arena.allocator();
        self.path = std.Io.Dir.path.join(a, &.{ dir, file_name }) catch return;
        const bytes = std.Io.Dir.cwd().readFileAlloc(io, self.path.?, a, max_file_bytes) catch return;
        self.load(bytes) catch |err| log.warn("cannot read {s}: {t}", .{ self.path.?, err });
    }

    const Doc = struct {
        version: u32 = 0,
        answers: []const Answer = &.{},
    };

    fn load(self: *Store, bytes: []const u8) !void {
        const a = self.arena.allocator();
        const doc = try std.json.parseFromSliceLeaky(Doc, a, bytes, .{ .ignore_unknown_fields = true, .allocate = .alloc_always });
        if (doc.version != store_version) return;
        for (doc.answers) |x| try self.put(x);
    }

    pub fn toJsonAlloc(self: *const Store, gpa: std.mem.Allocator) ![]u8 {
        const doc: Doc = .{ .version = store_version, .answers = self.answers.items };
        return std.json.Stringify.valueAlloc(gpa, doc, .{ .whitespace = .indent_2 });
    }

    pub fn save(self: *const Store, gpa: std.mem.Allocator, io: Io) void {
        const p = self.path orelse return;
        const json = self.toJsonAlloc(gpa) catch return;
        defer gpa.free(json);
        std.Io.Dir.cwd().writeFile(io, .{ .sub_path = p, .data = json }) catch |err|
            log.warn("save failed: {t}", .{err});
    }
};

/// Ask Civitai about the file whose whole BLAKE3 is `hex`. The answer lives in
/// `a`. A network request: call it only on the user's say-so.
pub fn askHash(gpa: std.mem.Allocator, io: Io, environ: ?*const std.process.Environ.Map, a: std.mem.Allocator, id: catalog.ModelId, hex: *const [64]u8) !Answer {
    var client: std.http.Client = .{ .allocator = gpa, .io = io };
    defer client.deinit();
    if (environ) |env| client.initDefaultProxies(a, env) catch {};

    var url_buf: [api_by_hash.len + 64]u8 = undefined;
    const url = try std.mem.print(&url_buf, api_by_hash ++ "{s}", .{hex});
    const body = try gpa.alloc(u8, max_response_bytes);
    defer gpa.free(body);
    var w = Io.Writer.fixed(body);
    const res = client.fetch(.{
        .location = .{ .url = url },
        .response_writer = &w,
        .keep_alive = false,
        .headers = .{ .user_agent = .{ .override = "TensorPencil" } },
    }) catch |err| return switch (err) {
        error.WriteFailed => error.ResponseTooLarge,
        else => err,
    };
    return switch (res.status) {
        .ok => parseVersion(a, id, w.buffered()),
        .not_found => .{ .id = id, .found = false },
        .too_many_requests => error.CivitaiRateLimited,
        else => error.CivitaiRefused,
    };
}

pub const Phase = enum(u8) { hashing, asking, done, failed };

const Job = struct {
    gpa: std.mem.Allocator,
    io: Io,
    environ: ?*const std.process.Environ.Map,
    /// Asks the UI for a frame after the phase moves. Any thread.
    wake: ?*const fn () void,
    id: catalog.ModelId,
    /// The holding host's endpoint, secret included. Owned.
    endpoint: []u8,
    phase: std.atomic.Value(Phase) = .init(.hashing),
    /// Written before `phase` becomes `done`; in `arena`.
    answer: Answer = .{},
    arena: std.heap.ArenaAllocator,
    err_buf: [48]u8 = @splat(0),
    err_len: usize = 0,
    refs: std.atomic.Value(u8) = .init(2),

    fn run(self: *Job) void {
        defer self.release();
        defer if (self.wake) |w| w();
        self.lookup() catch |err| {
            const name = @errorName(err);
            const n = @min(name.len, self.err_buf.len);
            @memcpy(self.err_buf[0..n], name[0..n]);
            self.err_len = n;
            self.phase.store(.failed, .release);
            log.info("lookup failed: {t}", .{err});
            return;
        };
        self.phase.store(.done, .release);
    }

    fn lookup(self: *Job) !void {
        const hex = try self.digest();
        self.phase.store(.asking, .release);
        if (self.wake) |w| w();
        self.answer = try askHash(self.gpa, self.io, self.environ, self.arena.allocator(), self.id, &hex);
    }

    /// The file's whole BLAKE3, from the host that holds it.
    fn digest(self: *Job) ![64]u8 {
        const ep = link.Endpoint.parse(self.endpoint) orelse return error.BadEndpoint;
        const l = try link.connect(self.gpa, self.io, ep);
        defer l.close(self.gpa);
        var scratch = std.heap.ArenaAllocator.init(self.gpa);
        defer scratch.deinit();
        var id_buf: [catalog.id_text_len]u8 = undefined;
        const pulled = try blob.pullManifest(l, catalog.idText(self.id, &id_buf), scratch.allocator());
        var out: [64]u8 = undefined;
        @memcpy(&out, pulled.man.digest);
        return out;
    }

    fn release(self: *Job) void {
        if (self.refs.fetchSub(1, .acq_rel) != 1) return;
        self.arena.deinit();
        self.gpa.free(self.endpoint);
        self.gpa.destroy(self);
    }
};

/// What the row shows for one file.
pub const Status = union(enum) {
    idle,
    running: Phase,
    failed: []const u8,
};

/// The store plus the lookups in flight. UI thread only.
pub const Lookups = struct {
    gpa: std.mem.Allocator,
    io: Io,
    environ: ?*const std.process.Environ.Map,
    wake: ?*const fn () void,
    store: Store,
    jobs: std.ArrayList(*Job) = .empty,

    pub fn init(gpa: std.mem.Allocator, io: Io, environ: ?*const std.process.Environ.Map, wake: ?*const fn () void) Lookups {
        return .{ .gpa = gpa, .io = io, .environ = environ, .wake = wake, .store = Store.init(gpa) };
    }

    pub fn deinit(self: *Lookups) void {
        for (self.jobs.items) |j| j.release();
        self.jobs.deinit(self.gpa);
        self.store.deinit();
    }

    /// Ask about `id`, whose file the host at `endpoint` (its text form) holds.
    /// A lookup already running for it is left to finish.
    pub fn start(self: *Lookups, id: catalog.ModelId, endpoint: []const u8) !void {
        if (self.find(id)) |i| {
            if (self.jobs.items[i].phase.load(.acquire) != .failed) return;
            self.jobs.items[i].release();
            _ = self.jobs.swapRemove(i);
        }
        try self.jobs.ensureUnusedCapacity(self.gpa, 1);
        const j = try self.gpa.create(Job);
        errdefer self.gpa.destroy(j);
        const ep = try self.gpa.dupe(u8, endpoint);
        errdefer self.gpa.free(ep);
        j.* = .{ .gpa = self.gpa, .io = self.io, .environ = self.environ, .wake = self.wake, .id = id, .endpoint = ep, .arena = std.heap.ArenaAllocator.init(self.gpa) };
        const t = std.Thread.spawn(.{}, Job.run, .{j}) catch |err| {
            j.arena.deinit();
            return err;
        };
        t.detach();
        self.jobs.appendAssumeCapacity(j);
    }

    /// Take finished answers into the store. True when one landed.
    pub fn poll(self: *Lookups) bool {
        var landed = false;
        var i: usize = 0;
        while (i < self.jobs.items.len) {
            const j = self.jobs.items[i];
            if (j.phase.load(.acquire) != .done) {
                i += 1;
                continue;
            }
            self.store.put(j.answer) catch |err| log.warn("cannot keep an answer: {t}", .{err});
            landed = true;
            j.release();
            _ = self.jobs.swapRemove(i);
        }
        if (landed) self.store.save(self.gpa, self.io);
        return landed;
    }

    pub fn status(self: *const Lookups, id: catalog.ModelId) Status {
        const i = self.find(id) orelse return .idle;
        const j = self.jobs.items[i];
        return switch (j.phase.load(.acquire)) {
            .failed => .{ .failed = j.err_buf[0..j.err_len] },
            .done => .{ .running = .asking },
            else => |p| .{ .running = p },
        };
    }

    fn find(self: *const Lookups, id: catalog.ModelId) ?usize {
        for (self.jobs.items, 0..) |j, i| if (j.id == id) return i;
        return null;
    }
};

// ------------------------------------------------------------------- tests

const testing = std.testing;

test "a by-hash answer keeps each trained word whole and tolerates nulls" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const body =
        \\{"id":2514310,"modelId":827184,"name":"v16.0","baseModel":null,
        \\ "trainedWords":["xibalba, stone temple"," XIBALBA ",null,"","xibalba"],
        \\ "model":{"name":"CARAPACE777","type":"LORA","nsfw":false},
        \\ "files":[{"hashes":{"BLAKE3":"AB"}}]}
    ;
    const ans = try parseVersion(arena.allocator(), 7, body);
    try testing.expect(ans.found);
    try testing.expectEqual(@as(usize, 2), ans.words.len);
    try testing.expectEqualStrings("xibalba, stone temple", ans.words[0]);
    try testing.expectEqualStrings("XIBALBA", ans.words[1]);
    try testing.expectEqualStrings("CARAPACE777", ans.model);
    try testing.expectEqualStrings("", ans.base_model);
    var ub: [128]u8 = undefined;
    try testing.expectEqualStrings("https://civitai.com/models/827184?modelVersionId=2514310", ans.pageUrl(&ub));
}

test "an answer with no trained words reads as Civitai listing none" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const ans = try parseVersion(arena.allocator(), 1, "{\"trainedWords\":[]}");
    try testing.expect(ans.triggers().alwaysOn());
}

test "the store round-trips, a 404 included, and a second answer replaces the first" {
    const gpa = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try gpa.print(".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer gpa.free(dir);

    {
        var s = Store.init(gpa);
        defer s.deinit();
        s.open(io, dir);
        try s.put(.{ .id = 1, .found = true, .words = &.{"old"}, .model = "m" });
        try s.put(.{ .id = 1, .found = true, .words = &.{ "ink", "wash" }, .model = "m", .model_id = 5, .version_id = 6 });
        try s.put(.{ .id = 2, .found = false });
        s.save(gpa, io);
    }
    var s = Store.init(gpa);
    defer s.deinit();
    s.open(io, dir);
    try testing.expectEqual(@as(usize, 2), s.answers.items.len);
    const one = s.get(1).?;
    try testing.expectEqual(@as(usize, 2), one.words.len);
    try testing.expectEqualStrings("wash", one.words[1]);
    try testing.expectEqual(@as(u64, 6), one.version_id);
    try testing.expect(!s.get(2).?.found);
    try testing.expect(s.get(3) == null);
}

test "a store file from another version is ignored, not misread" {
    var s = Store.init(testing.allocator);
    defer s.deinit();
    try s.load("{\"version\":99,\"answers\":[{\"id\":1,\"found\":true}]}");
    try testing.expect(s.get(1) == null);
}
