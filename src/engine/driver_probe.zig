//! `zig build driver-probe -- --config <file> [--message <text>] [--image <prompt>]
//! [--timeout <s>] [--concurrent]`: run the engine host on this thread, feed it
//! wire requests, and print every event it emits as one JSON line.
//! `--concurrent` has three threads hammer the inbox with harmless requests
//! (snapshots, meter moves, fetches of nothing) for the whole run, which is
//! what the engine-thread asserts and the queue locks are for. What a tp-serve client
//! would see, with no socket and no window; the way to look at the protocol's
//! behaviour and at the engine's, headlessly.
//!
//! `--system-scenario` walks the system prompt's rules through the real requests
//! and exits non-zero if one breaks: the first message pins the setting, a settings
//! edit leaves the conversation alone, `chat_set_system` changes it, a new chat
//! follows the setting, and a reopened transcript runs under its last recorded
//! prompt.
//!
//! `--no-share-weights` gives the chat model and the image model their own device
//! copies of a checkpoint both load, the A/B for `gpu/cuda/shared_weights.zig`.
//!
//! `--step m:<text>` and `--step i:<prompt>` (repeatable) run after any
//! `--message`/`--image`, one at a time in order, each posted only once the one
//! before it has finished: the chat-then-image handover tp-gui users drive by
//! hand. Each step prints a `{"probe":"step"}` line with its wall time.
//!
//! A message runs until its `turn_end`; an image until its `img` reports a
//! terminal status, after which its pixels are fetched once and the binary
//! frame's header is printed with a hash of the payload. Exits non-zero on an error event, a failed image,
//! or the timeout.
const std = @import("std");
const Io = std.Io;
const config = @import("shared").config;
const wire = @import("serve").wire;
const host_mod = @import("engine").host;

fn noop() void {}

/// Three of these post from three threads while the engine runs a turn.
const Hammer = struct {
    host: *host_mod.Host,
    io: Io,
    stop: std.atomic.Value(bool) = .init(false),
    posted: std.atomic.Value(u64) = .init(0),

    fn run(self: *Hammer) void {
        var n: u64 = 0;
        while (!self.stop.load(.acquire)) : (n += 1) {
            switch (n % 4) {
                0 => self.host.postRequest(.{ .meter = .{ .split = 0.5 + 0.1 * @as(f32, @floatFromInt(n % 3)), .limit = 0.95 } }),
                1 => self.host.postRequest(.{ .img_fetch = .{ .image = 0 } }),
                2 => self.host.postRequest(.{ .chat_select_variant = .{ .msg = 9999, .variant = 0 } }),
                else => if (n % 40 == 3) self.host.postRequest(.snapshot) else self.host.postRequest(.{ .img_cancel = .{ .image = 0 } }),
            }
            _ = self.posted.fetchAdd(1, .monotonic);
            Io.sleep(self.io, .{ .nanoseconds = std.time.ns_per_ms }, .real) catch {};
        }
    }
};

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    const io = init.io;
    const gpa = std.heap.smp_allocator;

    const args = try init.minimal.args.toSlice(arena);
    var cfg_path: ?[]const u8 = null;
    var message: ?[]const u8 = null;
    var image: ?[]const u8 = null;
    var timeout_s: u64 = 900;
    var concurrent = false;
    var system_scenario = false;
    var steps: std.ArrayList([]const u8) = .empty;
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--config") and i + 1 < args.len) {
            i += 1;
            cfg_path = args[i];
        } else if (std.mem.eql(u8, args[i], "--message") and i + 1 < args.len) {
            i += 1;
            message = args[i];
        } else if (std.mem.eql(u8, args[i], "--image") and i + 1 < args.len) {
            i += 1;
            image = args[i];
        } else if (std.mem.eql(u8, args[i], "--timeout") and i + 1 < args.len) {
            i += 1;
            timeout_s = try std.fmt.parseInt(u64, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--concurrent")) {
            concurrent = true;
        } else if (std.mem.eql(u8, args[i], "--system-scenario")) {
            system_scenario = true;
        } else if (std.mem.eql(u8, args[i], "--no-share-weights")) {
            @import("TensorPencil").gpu.cuda.backend.share_weights = false;
        } else if (std.mem.eql(u8, args[i], "--step") and i + 1 < args.len and
            (std.mem.startsWith(u8, args[i + 1], "m:") or std.mem.startsWith(u8, args[i + 1], "i:")))
        {
            i += 1;
            try steps.append(arena, args[i]);
        } else {
            std.debug.print("usage: driver-probe --config <file> [--message <text>] [--image <prompt>] [--step m:<text>|i:<prompt>]... [--timeout <s>] [--concurrent] [--no-share-weights]\n", .{});
            return error.BadArgs;
        }
    }
    const path = cfg_path orelse {
        std.debug.print("driver-probe: --config is required (never the real settings file)\n", .{});
        return error.BadArgs;
    };

    var out_buf: [64 * 1024]u8 = undefined;
    var stdout = Io.File.Writer.initStreaming(.stdout(), io, &out_buf);
    const out = &stdout.interface;

    var cfg = config.Config.load(io, gpa, init.environ_map, path);
    cfg.applyFraming();

    const host = try gpa.create(host_mod.Host);
    defer gpa.destroy(host);
    host.init(gpa, io, &cfg, .{}, noop);
    defer host.deinit();

    host.postRequest(.{ .hello = .{} });
    host.postRequest(.snapshot);
    if (system_scenario) return systemScenario(gpa, io, host, &cfg, out, timeout_s);
    if (message) |m| host.postRequest(.{ .chat_submit = .{ .text = .of(m) } });
    if (image) |p| postImage(host, &cfg, p, 1);

    var hammer: Hammer = .{ .host = host, .io = io };
    var hammer_threads: [3]?std.Thread = .{ null, null, null };
    if (concurrent) for (&hammer_threads) |*t| {
        t.* = try std.Thread.spawn(.{}, Hammer.run, .{&hammer});
    };
    defer {
        hammer.stop.store(true, .release);
        for (hammer_threads) |t| if (t) |th| th.join();
        if (concurrent) std.debug.print("{{\"probe\":\"concurrent\",\"posted\":{d}}}\n", .{hammer.posted.load(.acquire)});
    }

    var want_turn = message != null;
    var want_image = image != null;
    var image_ref: u64 = 1;
    var next_step: usize = 0;
    var step_t0: i96 = 0;
    var image_id: wire.ImageId = 0;
    var want_pixels = false;
    var failed = false;
    var frames: std.ArrayList(host_mod.Frame) = .empty;
    defer frames.deinit(gpa);
    const deadline = Io.Clock.real.now(io).nanoseconds + @as(i96, @intCast(timeout_s)) * std.time.ns_per_s;

    while (true) {
        const now = Io.Clock.real.now(io).nanoseconds;
        if (!(want_turn or want_image or want_pixels)) {
            if (next_step > 0) try out.print("{{\"probe\":\"step\",\"n\":{d},\"kind\":\"{c}\",\"ms\":{d}}}\n", .{
                next_step - 1, steps.items[next_step - 1][0], @divTrunc(now - step_t0, std.time.ns_per_ms),
            });
            if (next_step == steps.items.len) break;
            const st = steps.items[next_step];
            next_step += 1;
            step_t0 = now;
            if (st[0] == 'm') {
                host.postRequest(.{ .chat_submit = .{ .text = .of(st[2..]) } });
                want_turn = true;
            } else {
                image_ref = 1 + next_step;
                postImage(host, &cfg, st[2..], image_ref);
                want_image = true;
            }
        }
        if (now > deadline) {
            try out.writeAll("{\"probe\":\"timeout\"}\n");
            try out.flush();
            return error.Timeout;
        }
        host.runOnce();
        host.take(&frames);
        for (frames.items) |f| {
            defer f.deinit(gpa);
            switch (f) {
                .text => |t| {
                    try out.writeAll(t);
                    try out.writeByte('\n');
                    var ar = std.heap.ArenaAllocator.init(gpa);
                    defer ar.deinit();
                    const ev = wire.decode(wire.Event, ar.allocator(), t) catch continue;
                    switch (ev) {
                        .turn_end => want_turn = false,
                        .err => failed = true,
                        .img => |im| if (im.client_ref == image_ref) {
                            image_id = im.id;
                            switch (im.status) {
                                .done => if (want_image) {
                                    want_image = false;
                                    want_pixels = true;
                                    host.postRequest(.{ .img_fetch = .{ .image = im.id, .kind = .pixels } });
                                },
                                .failed, .canceled => {
                                    want_image = false;
                                    failed = true;
                                },
                                else => {},
                            }
                        },
                        else => {},
                    }
                },
                .bin => |b| {
                    try out.print("{{\"bin\":{{\"kind\":\"{t}\",\"id\":{d},\"rev\":{d},\"w\":{d},\"h\":{d},\"len\":{d},\"hash\":\"{x:0>16}\"}}}}\n", .{
                        b.hdr.kind, b.hdr.id, b.hdr.rev, b.hdr.w, b.hdr.h, b.payload.len, std.hash.Wyhash.hash(0, b.payload),
                    });
                    if (b.hdr.kind == .image_rgba and b.hdr.id == image_id) want_pixels = false;
                },
            }
        }
        try out.flush();
        Io.sleep(io, .{ .nanoseconds = 5 * std.time.ns_per_ms }, .real) catch {};
    }
    // One more pass so the final state lands in the log.
    host.runOnce();
    host.take(&frames);
    for (frames.items) |f| {
        defer f.deinit(gpa);
        if (f == .text) {
            try out.writeAll(f.text);
            try out.writeByte('\n');
        }
    }
    try out.flush();
    if (failed) return error.ProbeFailed;
}

fn postImage(host: *host_mod.Host, cfg: *const config.Config, prompt: []const u8, ref: u64) void {
    host.postRequest(.{ .img_enqueue = .{
        .client_ref = ref,
        .prompt = .of(prompt),
        .width = @intCast(cfg.width),
        .height = @intCast(cfg.height),
        .steps = @intCast(cfg.steps),
        .cfg = cfg.cfg_scale,
        .seed = 1234,
        .from_studio = true,
    } });
}

/// What the last `transcript` event said, owned.
const Seen = struct {
    arena: std.heap.ArenaAllocator,
    system: ?[]const u8 = null,
    msgs: []const wire.Message = &.{},
    turn_ended: bool = false,
    failed: bool = false,
};

/// Run the host until a `turn_end` (or, with `turn` false, one quiet pass after
/// the requests already posted), recording the last transcript.
fn pump(gpa: std.mem.Allocator, io: Io, host: *host_mod.Host, seen: *Seen, turn: bool, timeout_s: u64) !void {
    seen.turn_ended = false;
    var frames: std.ArrayList(host_mod.Frame) = .empty;
    defer frames.deinit(gpa);
    const deadline = Io.Clock.real.now(io).nanoseconds + @as(i96, @intCast(timeout_s)) * std.time.ns_per_s;
    var quiet: usize = 0;
    while (true) {
        if (Io.Clock.real.now(io).nanoseconds > deadline) return error.Timeout;
        host.runOnce();
        host.take(&frames);
        if (frames.items.len == 0) quiet += 1 else quiet = 0;
        for (frames.items) |f| {
            defer f.deinit(gpa);
            if (f != .text) continue;
            var ar = std.heap.ArenaAllocator.init(gpa);
            defer ar.deinit();
            const ev = wire.decode(wire.Event, ar.allocator(), f.text) catch continue;
            switch (ev) {
                .transcript => |t| {
                    _ = seen.arena.reset(.free_all);
                    const a = seen.arena.allocator();
                    seen.system = if (t.system) |sys| try a.dupe(u8, sys.reveal()) else null;
                    // Re-decode into the kept arena so the messages outlive this frame.
                    const keep = try wire.decode(wire.Event, a, f.text);
                    seen.msgs = keep.transcript.messages;
                },
                .turn_end => seen.turn_ended = true,
                .err => |e| {
                    std.debug.print("driver-probe: host error {any}\n", .{e});
                    seen.failed = true;
                },
                else => {},
            }
        }
        if (seen.failed) return error.ProbeFailed;
        if (turn and seen.turn_ended) {
            // Let the stamp's transcript resend land.
            for (0..20) |_| {
                host.runOnce();
                host.take(&frames);
                for (frames.items) |f| {
                    defer f.deinit(gpa);
                    if (f != .text) continue;
                    const a = seen.arena.allocator();
                    const ev = wire.decode(wire.Event, a, f.text) catch continue;
                    if (ev == .transcript) {
                        seen.system = if (ev.transcript.system) |c| c.reveal() else null;
                        seen.msgs = ev.transcript.messages;
                    }
                }
                Io.sleep(io, .{ .nanoseconds = 5 * std.time.ns_per_ms }, .real) catch {};
            }
            return;
        }
        if (!turn and quiet > 40) return;
        Io.sleep(io, .{ .nanoseconds = 5 * std.time.ns_per_ms }, .real) catch {};
    }
}

/// The recorded prompt of the last reply in `msgs`.
fn lastRecorded(msgs: []const wire.Message) ?[]const u8 {
    var i = msgs.len;
    while (i > 0) {
        i -= 1;
        if (msgs[i].role != .assistant) continue;
        const g = msgs[i].variants[msgs[i].cur].gen_system orelse return null;
        return g.reveal();
    }
    return null;
}

fn expectSystem(out: *Io.Writer, step: []const u8, what: []const u8, got: ?[]const u8, want: []const u8) !bool {
    const ok = got != null and std.mem.eql(u8, got.?, want);
    try out.print("[system] {s:<22} {s:<10} {s} (want \"{s}\", got {s}{s}{s})\n", .{
        step,                          what,                       if (ok) "ok  " else "FAIL",    want,
        if (got != null) "\"" else "", if (got) |g| g else "null", if (got != null) "\"" else "",
    });
    try out.flush();
    return ok;
}

fn postPrompt(gpa: std.mem.Allocator, host: *host_mod.Host, cfg: *config.Config, prompt: []const u8) !void {
    cfg.system_prompt.set(prompt);
    const json = try std.json.Stringify.valueAlloc(gpa, config.hostSettings(cfg), .{});
    defer gpa.free(json);
    host.postRequest(.{ .settings = .{ .json = json } });
}

fn systemScenario(gpa: std.mem.Allocator, io: Io, host: *host_mod.Host, cfg: *config.Config, out: *Io.Writer, timeout_s: u64) !void {
    var seen: Seen = .{ .arena = .init(gpa) };
    defer seen.arena.deinit();
    var ok = true;

    try postPrompt(gpa, host, cfg, "Prompt A.");
    try pump(gpa, io, host, &seen, false, timeout_s);
    ok = try expectSystem(out, "empty chat", "published", seen.system, "Prompt A.") and ok;

    host.postRequest(.{ .chat_submit = .{ .text = .of("Say hi.") } });
    try pump(gpa, io, host, &seen, true, timeout_s);
    ok = try expectSystem(out, "first message", "reply", lastRecorded(seen.msgs), "Prompt A.") and ok;

    try postPrompt(gpa, host, cfg, "Prompt B.");
    try pump(gpa, io, host, &seen, false, timeout_s);
    ok = try expectSystem(out, "settings edit", "published", seen.system, "Prompt A.") and ok;
    host.postRequest(.{ .chat_submit = .{ .text = .of("Again.") } });
    try pump(gpa, io, host, &seen, true, timeout_s);
    ok = try expectSystem(out, "settings edit", "reply", lastRecorded(seen.msgs), "Prompt A.") and ok;

    host.postRequest(.{ .chat_set_system = .{ .prompt = .of("Prompt C.") } });
    try pump(gpa, io, host, &seen, false, timeout_s);
    ok = try expectSystem(out, "chat_set_system", "published", seen.system, "Prompt C.") and ok;
    host.postRequest(.{ .chat_submit = .{ .text = .of("Once more.") } });
    try pump(gpa, io, host, &seen, true, timeout_s);
    ok = try expectSystem(out, "chat_set_system", "reply", lastRecorded(seen.msgs), "Prompt C.") and ok;

    // Keep the conversation to reopen it after a new chat.
    var keep = std.heap.ArenaAllocator.init(gpa);
    defer keep.deinit();
    const saved = try wire.decode([]const wire.Message, keep.allocator(), try wire.encodeAlloc(keep.allocator(), seen.msgs));

    host.postRequest(.chat_new);
    try pump(gpa, io, host, &seen, false, timeout_s);
    ok = try expectSystem(out, "new chat", "published", seen.system, "Prompt B.") and ok;
    host.postRequest(.{ .chat_submit = .{ .text = .of("Hello.") } });
    try pump(gpa, io, host, &seen, true, timeout_s);
    ok = try expectSystem(out, "new chat", "reply", lastRecorded(seen.msgs), "Prompt B.") and ok;

    host.postRequest(.{ .chat_adopt = .{ .messages = saved } });
    try pump(gpa, io, host, &seen, false, timeout_s);
    ok = try expectSystem(out, "reopen", "published", seen.system, "Prompt C.") and ok;
    host.postRequest(.{ .chat_submit = .{ .text = .of("Back again.") } });
    try pump(gpa, io, host, &seen, true, timeout_s);
    ok = try expectSystem(out, "reopen", "reply", lastRecorded(seen.msgs), "Prompt C.") and ok;

    try out.print("[system] {s}\n", .{if (ok) "PASS" else "FAIL"});
    try out.flush();
    if (!ok) return error.ProbeFailed;
}
