//! The canary suite: the check behind "tp-serve keeps none of what you type".
//!
//! A string nobody else would produce is driven through the whole protocol as
//! a prompt, an image request and a reply, against a stub backend; then every
//! file the host could have written is searched for those bytes, and every
//! line logged through `log.zig` meanwhile was scanned for them. It runs in
//! the fast suite because the protocol layer is engine-free by construction,
//! so no GPU and no model are involved. `engine/host.zig` drives the same
//! canaries through the real request handler.
//!
//! Each check is given TEETH in the same test: a walk that visits nothing, or
//! a scan that sees nothing, passes exactly like a clean one. What this cannot
//! see, and the receipt in `src/serve_main.zig`'s module doc covers with a
//! real daemon instead: a write outside the directories the test hands the
//! host, anything the real pipeline does once a model is loaded, and a line
//! the engine logs through `std.log` rather than `log.zig`.
//!
//! The last test here holds tp-serve's own code to `log.zig`: it refuses
//! `std.log`, `std.options`, stderr and a `std.debug.print` with arguments
//! outside an `errdefer` in `serve/`, `src/serve_main.zig` and
//! `engine/host.zig`.
const std = @import("std");
const repeat = @import("tp_core").strings.repeat;
const Io = std.Io;
const server = @import("server.zig");
const link_mod = @import("link.zig");
const httpc = @import("httpc.zig");
const ws = @import("ws.zig");
const queue = @import("queue.zig");
const wire = @import("wire.zig");
const blob = @import("blob.zig");
const log = @import("log.zig");
const serve_options = @import("serve_options");

const testing = std.testing;

const canary = log.taint.canary;
const reply_canary = log.taint.reply_canary;

/// Every file under `dir`, recursively, searched for `needle`. Returns the
/// path that held it (caller frees) so a failure names the file.
fn treeHolds(gpa: std.mem.Allocator, io: Io, dir: Io.Dir, needle: []const u8) !?[]u8 {
    var walker = try dir.walk(gpa);
    defer walker.deinit();
    var files: usize = 0;
    while (try walker.next(io)) |ent| {
        if (ent.kind != .file) continue;
        files += 1;
        const bytes = ent.dir.readFileAlloc(io, ent.basename, gpa, .limited(8 << 20)) catch continue;
        defer gpa.free(bytes);
        if (std.mem.find(u8, bytes, needle) != null) return try gpa.dupe(u8, ent.path);
    }
    return null;
}

/// A host that holds the request in memory and answers with a reply, writing
/// nothing: what tp-serve's backend does with the engine behind it.
const Stub = struct {
    gpa: std.mem.Allocator,
    io: Io,
    out: queue.Queue = .{},
    out_gen: std.atomic.Value(u32) = .init(0),
    attached: std.atomic.Value(bool) = .init(false),
    /// The last request's bytes, held as an engine would hold a prompt.
    held: std.ArrayList(u8) = .empty,
    blobs: ?*blob.Store = null,

    fn backend(self: *Stub) server.Backend {
        return .{
            .ctx = self,
            .hello = hello,
            .request = request,
            .upload = upload,
            .outGen = outGen,
            .waitOut = waitOut,
            .wakeOut = wakeOut,
            .take = take,
            .eventsAttach = eventsAttach,
            .eventsDetach = eventsDetach,
            .blobs = self.blobs,
        };
    }
    fn hello(_: *anyopaque, gpa: std.mem.Allocator) anyerror![]u8 {
        return wire.encodeAlloc(gpa, wire.Event{ .hello = .{ .gen = 1 } });
    }
    fn request(ctx: *anyopaque, bytes: []u8) void {
        const self: *Stub = @ptrCast(@alignCast(ctx));
        defer self.gpa.free(bytes);
        self.held.clearRetainingCapacity();
        self.held.appendSlice(self.gpa, bytes) catch {};
        // Answer as a turn would: the reply is content too, and it leaves
        // through the socket and nowhere else.
        const ev = wire.encodeAlloc(self.gpa, wire.Event{
            .delta = .{ .msg = 1, .variant = 0, .text = .of(reply_canary) },
        }) catch return;
        self.push(.{ .text = ev }) catch self.gpa.free(ev);
    }
    fn upload(ctx: *anyopaque, _: wire.BinHeader, payload: []u8) void {
        const self: *Stub = @ptrCast(@alignCast(ctx));
        self.gpa.free(payload);
    }
    fn outGen(ctx: *anyopaque) u32 {
        const self: *Stub = @ptrCast(@alignCast(ctx));
        return self.out_gen.load(.acquire);
    }
    fn waitOut(ctx: *anyopaque, seen: u32, timeout_ns: u64) void {
        const self: *Stub = @ptrCast(@alignCast(ctx));
        self.io.futexWaitTimeout(u32, &self.out_gen.raw, seen, .{ .duration = .{ .raw = .{ .nanoseconds = timeout_ns }, .clock = .awake } }) catch {};
    }
    fn wakeOut(ctx: *anyopaque) void {
        const self: *Stub = @ptrCast(@alignCast(ctx));
        self.wakeAll();
    }
    fn take(ctx: *anyopaque, out: *std.ArrayList(queue.Frame)) void {
        const self: *Stub = @ptrCast(@alignCast(ctx));
        self.out.drain(self.io, self.gpa, out);
    }
    fn eventsAttach(ctx: *anyopaque) bool {
        const self: *Stub = @ptrCast(@alignCast(ctx));
        return self.attached.cmpxchgStrong(false, true, .acq_rel, .acquire) == null;
    }
    fn eventsDetach(ctx: *anyopaque) void {
        const self: *Stub = @ptrCast(@alignCast(ctx));
        self.attached.store(false, .release);
    }
    fn push(self: *Stub, f: queue.Frame) !void {
        try self.out.push(self.io, self.gpa, f);
        _ = self.out_gen.fetchAdd(1, .release);
        self.io.futexWake(u32, &self.out_gen.raw, std.math.maxInt(u32));
    }
    fn wakeAll(self: *Stub) void {
        _ = self.out_gen.fetchAdd(1, .release);
        self.io.futexWake(u32, &self.out_gen.raw, std.math.maxInt(u32));
    }
    fn deinit(self: *Stub) void {
        self.held.deinit(self.gpa);
        self.out.deinit(self.gpa);
    }
};

const Acceptor = struct {
    listener: *link_mod.Listener,
    gpa: std.mem.Allocator,
    be: server.Backend,
    stop: *std.atomic.Value(bool),
    threads: [4]?std.Thread = @splat(null),
    main: ?std.Thread = null,

    fn start(self: *Acceptor) !void {
        self.main = try std.Thread.spawn(.{}, run, .{self});
    }
    fn run(self: *Acceptor) void {
        for (&self.threads) |*slot| {
            const l = self.listener.accept(self.gpa) catch return;
            if (self.stop.load(.acquire)) {
                l.close(self.gpa);
                return;
            }
            slot.* = std.Thread.spawn(.{}, one, .{ self, l }) catch {
                l.close(self.gpa);
                return;
            };
        }
    }
    fn one(self: *Acceptor, l: *link_mod.Link) void {
        defer l.close(self.gpa);
        server.serve(self.gpa, l, self.be, self.stop, .{ .auth = self.listener.authHash() }) catch {};
    }
    fn finish(self: *Acceptor, io: Io) void {
        self.stop.store(true, .release);
        if (link_mod.connect(self.gpa, io, self.listener.endpoint)) |w| w.close(self.gpa) else |_| {}
        if (self.main) |m| m.join();
        for (&self.threads) |*t| if (t.*) |th| {
            th.join();
            t.* = null;
        };
    }
};

test "a whole job's text reaches no file the host wrote and no line it logged" {
    const io = testing.io;
    const gpa = testing.allocator;
    // `.iterate`: the walk below reads this directory, and a handle opened
    // without it fails the read with EBADF rather than a permission error.
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(root);

    // Everything this host may write lives under the temp tree: its incoming
    // model store, and whatever else a handler might decide to open.
    const store_dir = try std.Io.Dir.path.join(gpa, &.{ root, "models" });
    defer gpa.free(store_dir);
    var store = try blob.Store.init(gpa, io, store_dir);
    defer store.deinit();

    var stub: Stub = .{ .gpa = gpa, .io = io, .blobs = &store };
    defer stub.deinit();
    var stop: std.atomic.Value(bool) = .init(false);
    var listener = try link_mod.listenLoopback(io);
    defer listener.deinit(gpa);
    var acc: Acceptor = .{ .listener = &listener, .gpa = gpa, .be = stub.backend(), .stop = &stop };

    log.taint.watch(&log.taint.canaries);
    defer log.taint.unwatch();
    try acc.start();

    // A turn, a completion and a render, all carrying the canary, plus an
    // upload: every verb that takes something the user wrote.
    const control = try link_mod.connect(gpa, io, listener.endpoint);
    {
        const body = try wire.encodeAlloc(gpa, wire.Request{ .chat_submit = .{ .text = .of(canary ++ " draw me a fox") } });
        defer gpa.free(body);
        const r = try httpc.request(gpa, control, "POST", "/v1/req", "application/json", body, 1 << 16);
        defer gpa.free(r.body);
        try testing.expectEqual(@as(u16, 202), r.status);
    }
    {
        const body = try wire.encodeAlloc(gpa, wire.Request{ .img_enqueue = .{
            .prompt = .of(canary ++ " a fox in snow"),
            .negative = .of(canary ++ " blurry"),
        } });
        defer gpa.free(body);
        const r = try httpc.request(gpa, control, "POST", "/v1/req", "application/json", body, 1 << 16);
        defer gpa.free(r.body);
        try testing.expectEqual(@as(u16, 202), r.status);
    }
    {
        const body = try wire.encodeAlloc(gpa, wire.Request{ .llm_complete = .{
            .ref = 1,
            .system = .of(canary ++ " write prompts"),
            .user = .of(canary ++ " adventurer returning home"),
        } });
        defer gpa.free(body);
        const r = try httpc.request(gpa, control, "POST", "/v1/req", "application/json", body, 1 << 16);
        defer gpa.free(r.body);
        try testing.expectEqual(@as(u16, 202), r.status);
    }
    {
        // An attachment: pixels are content too.
        const hdr: wire.BinHeader = .{ .kind = .rgb_upload, .id = 0, .rev = 0, .w = 2, .h = 1, .len = 6 };
        var body: std.ArrayList(u8) = .empty;
        defer body.deinit(gpa);
        try body.appendSlice(gpa, &queue.binHeaderBytes(hdr));
        try body.appendSlice(gpa, "PIXELS");
        const r = try httpc.request(gpa, control, "PUT", "/v1/upload", "application/octet-stream", body.items, 1 << 16);
        defer gpa.free(r.body);
        try testing.expectEqual(@as(u16, 202), r.status);
    }
    // A refused blob, named with the canary: the failure path must not write
    // the name it refused either.
    {
        const manifest = "{\"name\":\"" ++ canary ++ ".safetensors\",\"size\":1,\"chunk_bytes\":1,\"digest\":\"\",\"chunks\":[]}";
        const r = try httpc.request(gpa, control, "POST", "/v1/blob/" ++ repeat("ab", 32) ++ "/manifest", "application/json", manifest, 1 << 16);
        defer gpa.free(r.body);
        try testing.expectEqual(@as(u16, 400), r.status);
    }
    // The reply comes back over the socket, which is where it belongs.
    const events = try link_mod.connect(gpa, io, listener.endpoint);
    try httpc.upgradeEvents(events, "/v1/events", &.{});
    stub.wakeAll();
    {
        const body = try wire.encodeAlloc(gpa, wire.Request{ .chat_submit = .{ .text = .of(canary ++ " again") } });
        defer gpa.free(body);
        const r = try httpc.request(gpa, control, "POST", "/v1/req", "application/json", body, 1 << 16);
        defer gpa.free(r.body);
        try testing.expectEqual(@as(u16, 202), r.status);
    }
    {
        const h = try ws.readHeader(events.reader());
        var got: Io.Writer.Allocating = .init(gpa);
        defer got.deinit();
        try ws.streamPayload(events.reader(), h, &got.writer);
        try testing.expect(std.mem.find(u8, got.written(), reply_canary) != null);
    }

    stop.store(true, .release);
    stub.wakeAll();
    control.close(gpa);
    events.close(gpa);
    acc.finish(io);

    // 1. Nothing under the tree it was given holds either canary, and no line
    // it logged did.
    for (log.taint.canaries) |needle| {
        const path = try treeHolds(gpa, io, tmp.dir, needle) orelse continue;
        defer gpa.free(path);
        errdefer std.debug.print("canary '{s}' found in {s}\n", .{ needle, path });
        return error.ContentWrittenToDisk;
    }
    try testing.expectEqual(@as(u32, 0), log.taint.hits());

    // 2. TEETH. A walk that visits nothing passes exactly like a clean one:
    // plant the canary, in a subdirectory so this also proves the walk
    // descends, and require the walk to find it.
    try tmp.dir.createDirPath(io, "leak");
    try tmp.dir.writeFile(io, .{ .sub_path = "leak/note.txt", .data = "a handler wrote " ++ canary });
    const found = try treeHolds(gpa, io, tmp.dir, canary);
    defer if (found) |p| gpa.free(p);
    try testing.expect(found != null);
    try tmp.dir.deleteTree(io, "leak");

    // 3. TEETH for the log scan: a line carrying the reply, vouched for as safe
    // by mistake, is caught and never written.
    log.scoped(.privacy_test).info("model said {f}", .{log.safe("..." ++ reply_canary ++ "...")});
    try testing.expectEqual(@as(u32, 1), log.taint.hits());
}

test "the request's own bytes are the only copy the protocol layer keeps" {
    // The server hands the body straight to the backend and keeps no copy of
    // its own: the stub's buffer is where the text is, and freeing it is the
    // backend's business. A regression that logged, buffered or cached the
    // body would show up in the canary walk above; this pins the ownership
    // that makes that true.
    const io = testing.io;
    const gpa = testing.allocator;
    var stub: Stub = .{ .gpa = gpa, .io = io };
    defer stub.deinit();
    var stop: std.atomic.Value(bool) = .init(false);
    var listener = try link_mod.listenLoopback(io);
    defer listener.deinit(gpa);
    var acc: Acceptor = .{ .listener = &listener, .gpa = gpa, .be = stub.backend(), .stop = &stop };
    try acc.start();

    const control = try link_mod.connect(gpa, io, listener.endpoint);
    const body = try wire.encodeAlloc(gpa, wire.Request{ .chat_submit = .{ .text = .of(canary) } });
    defer gpa.free(body);
    const r = try httpc.request(gpa, control, "POST", "/v1/req", "application/json", body, 1 << 16);
    defer gpa.free(r.body);
    try testing.expectEqual(@as(u16, 202), r.status);
    // The 202 is written before the handler runs, so wait for the echo.
    while (stub.out_gen.load(.acquire) == 0) std.Thread.yield() catch {};
    try testing.expect(std.mem.find(u8, stub.held.items, canary) != null);

    stop.store(true, .release);
    stub.wakeAll();
    control.close(gpa);
    acc.finish(io);
}

/// Where `src` logs or writes stderr other than through `log.zig`: the line
/// and what it used, or null. Tokenized, so a comment or a string that spells
/// `std.log` is not a hit.
fn logBypass(gpa: std.mem.Allocator, src: [:0]const u8) !?struct { line: usize, what: []const u8 } {
    const at = try bypassToken(gpa, src) orelse return null;
    return .{ .line = std.mem.countScalar(u8, src[0..at.start], '\n') + 1, .what = at.what };
}

fn bypassToken(gpa: std.mem.Allocator, src: [:0]const u8) !?struct { start: usize, what: []const u8 } {
    var toks: std.ArrayList(std.zig.Token) = .empty;
    defer toks.deinit(gpa);
    var tz: std.zig.Tokenizer = .init(src);
    while (true) {
        const t = tz.next();
        if (t.tag == .eof) break;
        try toks.append(gpa, t);
    }
    const ts = toks.items;
    const text = struct {
        fn of(s: [:0]const u8, t: std.zig.Token) []const u8 {
            return s[t.loc.start..t.loc.end];
        }
    }.of;
    const isIdent = struct {
        fn f(s: [:0]const u8, all: []const std.zig.Token, i: usize, name: []const u8) bool {
            return i < all.len and all[i].tag == .identifier and std.mem.eql(u8, text(s, all[i]), name);
        }
    }.f;
    for (ts, 0..) |t, i| {
        const start = t.loc.start;
        if (t.tag == .identifier and (std.mem.eql(u8, text(src, t), "stderr") or std.mem.eql(u8, text(src, t), "lockStderr")))
            return .{ .start = start, .what = "stderr" };
        // `std` or `@import("std")`, then `.`.
        const after: usize = if (isIdent(src, ts, i, "std"))
            i + 1
        else if (t.tag == .builtin and std.mem.eql(u8, text(src, t), "@import") and i + 3 < ts.len and
            ts[i + 2].tag == .string_literal and std.mem.eql(u8, text(src, ts[i + 2]), "\"std\""))
            i + 4
        else
            continue;
        if (after + 1 >= ts.len or ts[after].tag != .period) continue;
        if (isIdent(src, ts, after + 1, "log")) return .{ .start = start, .what = "std.log" };
        if (isIdent(src, ts, after + 1, "options")) return .{ .start = start, .what = "std.options" };
        if (!isIdent(src, ts, after + 1, "debug") or !isIdent(src, ts, after + 3, "print")) continue;
        // A test's failure note, or a print with nothing to format (a usage text).
        if (i > 0 and ts[i - 1].tag == .keyword_errdefer) continue;
        const open = after + 4;
        if (open < ts.len and ts[open].tag == .l_paren) {
            var depth: usize = 0;
            var k = open;
            while (k < ts.len) : (k += 1) {
                switch (ts[k].tag) {
                    .l_paren => depth += 1,
                    .r_paren => {
                        depth -= 1;
                        if (depth == 0) break;
                    },
                    else => {},
                }
            }
            if (k >= open + 5 and ts[k - 1].tag == .r_brace and ts[k - 2].tag == .l_brace and
                ts[k - 3].tag == .period and ts[k - 4].tag == .comma) continue;
        }
        return .{ .start = start, .what = "std.debug.print with arguments" };
    }
    return null;
}

test "the scan for a log bypass sees every way out and nothing else" {
    const gpa = testing.allocator;
    for ([_][:0]const u8{
        "fn f(x: []const u8) void { std.log.info(\"{s}\", .{x}); }",
        "const l = std.log.scoped(.x);",
        "fn f() void { @import(\"std\").log.err(\"x\", .{}); }",
        "fn f(x: []const u8) void { std.debug.print(\"{s}\\n\", .{x}); }",
        "const p = std.debug.print;",
        "fn f() void { std.options.logFn(.info, .x, \"x\", .{}); }",
        "fn f(io: Io) void { var w = std.Io.File.stderr().writer(io, &.{}); _ = &w; }",
    }) |src| {
        errdefer std.debug.print("missed: {s}\n", .{src});
        try testing.expect(try logBypass(gpa, src) != null);
    }
    for ([_][:0]const u8{
        "test { errdefer std.debug.print(\"{s}\\n\", .{x}); }",
        "fn usage() void { std.debug.print(\"usage: tp-serve\\n\", .{}); }",
        "// std.log.info(\"{s}\", .{x});\nconst s = \"std.log.info\";",
        "const log = @import(\"log.zig\").scoped(.serve); fn f() void { log.info(\"{d}\", .{1}); }",
    }) |src| {
        errdefer std.debug.print("false hit: {s}\n", .{src});
        try testing.expect(try logBypass(gpa, src) == null);
    }
}

test "tp-serve's own code logs only through log.zig" {
    const gpa = testing.allocator;
    const io = testing.io;
    var src_dir = try Io.Dir.cwd().openDir(io, serve_options.src_dir, .{});
    defer src_dir.close(io);
    var files: std.ArrayList([]const u8) = .empty;
    defer {
        for (files.items) |f| gpa.free(f);
        files.deinit(gpa);
    }
    {
        var serve_dir = try src_dir.openDir(io, "serve", .{ .iterate = true });
        defer serve_dir.close(io);
        var it = serve_dir.iterate();
        while (try it.next(io)) |ent| {
            if (ent.kind != .file or !std.mem.endsWith(u8, ent.name, ".zig")) continue;
            if (std.mem.eql(u8, ent.name, "log.zig")) continue;
            try files.append(gpa, try gpa.print("serve/{s}", .{ent.name}));
        }
    }
    try files.append(gpa, try gpa.dupe(u8, "serve_main.zig"));
    try files.append(gpa, try gpa.dupe(u8, "engine/host.zig"));
    // A scan that found no files passes like a clean one.
    try testing.expect(files.items.len >= 12);

    for (files.items) |path| {
        const src = try src_dir.readFileAllocOptions(io, path, gpa, .limited(4 << 20), .of(u8), 0);
        defer gpa.free(src);
        const hit = try logBypass(gpa, src) orelse continue;
        errdefer std.debug.print("{s}:{d}: {s}; tp-serve logs through serve/log.zig\n", .{ path, hit.line, hit.what });
        return error.LogBypass;
    }
}
