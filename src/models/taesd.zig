//! TAESD, the tiny approx VAE ComfyUI previews SD1.5 (`taesd_decoder`), SDXL
//! (`taesdxl_decoder`) and Flux-latent models such as Z-Image (`taef1_decoder`)
//! with. CPU reference and loader; `taesd_dev.zig` is the device forward.
//!
//! ComfyUI's `comfy/taesd/taesd.py` `Decoder`, an `nn.Sequential` whose indices
//! are the checkpoint's key prefixes:
//!   0 Clamp tanh(x/3)*3, 1 conv(latent->n), 2 ReLU, 3-5 Block,
//!   6 Upsample, 7 conv no bias, 8-10 Block, 11 Upsample, 12 conv no bias,
//!   13-15 Block, 16 Upsample, 17 conv no bias, 18 Block, 19 conv(n->3).
//! A Block is `relu(conv4(relu(conv2(relu(conv0(x))))) + x)`; every decoder Block
//! keeps its width, so the skip is the identity.
//!
//! The input is the sampler's latent as is: the model-space latent ComfyUI hands
//! its previewer, already scaled (SD1.5 x0.18215, Flux (x - 0.1159) x 0.3611).
//! The output is [0,1] RGB, truncated to RGB8 the way `preview_to_image` does.
//!
//! Widths are read from the checkpoint, so a narrow test decoder loads through the
//! same code. The Flux 2 variant (`taef2_decoder`: GroupNorm "pool" in the middle
//! blocks and a 128-channel packed latent) is refused: no device arm has that norm.

const std = @import("std");
const tp_core = @import("tp_core");
const ops = @import("tp_ops");
const wan_vae = @import("wan_vae.zig");

const WeightStore = tp_core.weights.WeightStore;
const Conv2d = wan_vae.Conv2d;

pub const spatial_scale = 8;

/// The tensor that marks a TAESD decoder, and whose shape names its latent width.
pub const probe = "1.weight";

pub const Block = struct { conv0: Conv2d, conv2: Conv2d, conv4: Conv2d };

/// The Sequential indices of the Blocks and of the three post-upsample convs.
const block_at = [_]usize{ 3, 4, 5, 8, 9, 10, 13, 14, 15, 18 };
const up_at = [_]usize{ 7, 12, 17 };
/// After which Block (by position in `block_at`) each upsample stage runs.
pub const up_after = [_]usize{ 2, 5, 8 };

/// The latent channels a TAESD decoder in `store` takes, or null when it is not
/// one this build decodes.
pub fn latentChannels(store: WeightStore) ?usize {
    const v = store.get(probe) orelse return null;
    const s = v.info.shape.slice();
    if (s.len != 4 or s[2] != 3 or s[3] != 3) return null;
    if (store.get("19.weight") == null or store.get("3.conv.0.weight") == null) return null;
    if (store.get("3.pool.0.weight") != null) return null; // Flux 2's GroupNorm variant
    return s[1];
}

pub const Decoder = struct {
    arena: std.heap.ArenaAllocator,
    latent_channels: usize,
    width: usize,
    conv_in: Conv2d,
    blocks: [block_at.len]Block,
    up: [up_at.len]Conv2d,
    head: Conv2d,

    pub fn load(gpa: std.mem.Allocator, store: WeightStore) !Decoder {
        const lc = latentChannels(store) orelse return error.NotTaesd;
        const n = store.get(probe).?.info.shape.slice()[0];
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const a = arena.allocator();
        const conv_in = try wan_vae.loadConv(a, store, "1", lc, n, 3);
        var blocks: [block_at.len]Block = undefined;
        for (&blocks, block_at) |*b, i| b.* = .{
            .conv0 = try wan_vae.loadConv(a, store, try a.print("{d}.conv.0", .{i}), n, n, 3),
            .conv2 = try wan_vae.loadConv(a, store, try a.print("{d}.conv.2", .{i}), n, n, 3),
            .conv4 = try wan_vae.loadConv(a, store, try a.print("{d}.conv.4", .{i}), n, n, 3),
        };
        var up: [up_at.len]Conv2d = undefined;
        for (&up, up_at) |*c, i| c.* = try wan_vae.loadConv(a, store, try a.print("{d}", .{i}), n, n, 3);
        const head = try wan_vae.loadConv(a, store, "19", n, 3, 3);
        var out: Decoder = .{
            .arena = undefined,
            .latent_channels = lc,
            .width = n,
            .conv_in = conv_in,
            .blocks = blocks,
            .up = up,
            .head = head,
        };
        // Last: a copy taken before the loads above allocate misses their chunks.
        out.arena = arena;
        return out;
    }

    pub fn deinit(self: *Decoder) void {
        self.arena.deinit();
        self.* = undefined;
    }

    /// Planar `[latent_channels][zh][zw]` to RGB8 `[8*zh][8*zw][3]`. Caller frees.
    pub fn decode(self: *const Decoder, io: std.Io, gpa: std.mem.Allocator, z: []const f32, zh: usize, zw: usize) ![]u8 {
        const x = try self.decodeF32(io, gpa, z, zh, zw);
        defer gpa.free(x);
        return toRgb8(gpa, x);
    }

    /// `decode` before the RGB8 cut: `[8*zh][8*zw][3]` in the decoder's own range.
    pub fn decodeF32(self: *const Decoder, io: std.Io, gpa: std.mem.Allocator, z: []const f32, zh: usize, zw: usize) ![]f32 {
        if (z.len != self.latent_channels * zh * zw) return error.LatentSizeMismatch;
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const a = arena.allocator();

        var x = try wan_vae.planarToRows(a, z, self.latent_channels, zh * zw);
        clampIn(x);
        var h = zh;
        var w = zw;
        x = try conv(io, a, x, h, w, self.conv_in);
        relu(x);
        var stage: usize = 0;
        for (self.blocks, 0..) |b, i| {
            x = try block(io, a, x, h, w, b);
            if (stage < up_after.len and i == up_after[stage]) {
                x = try wan_vae.nearest2x(a, x, h, w, self.width);
                h *= 2;
                w *= 2;
                x = try conv(io, a, x, h, w, self.up[stage]);
                stage += 1;
            }
        }
        x = try conv(io, a, x, h, w, self.head);
        return gpa.dupe(f32, x);
    }
};

/// The input Clamp, `tanh(x / 3) * 3`.
pub fn clampIn(x: []f32) void {
    for (x) |*v| v.* = std.math.tanh(v.* / 3.0) * 3.0;
}

/// `preview_to_image` on the decoder's [0,1] output: clamp, scale, truncate.
pub fn toRgb8(gpa: std.mem.Allocator, x: []const f32) ![]u8 {
    const rgb = try gpa.alloc(u8, x.len);
    for (rgb, x) |*o, v| o.* = @intFromFloat(std.math.clamp(v, 0.0, 1.0) * 255.0);
    return rgb;
}

fn relu(x: []f32) void {
    for (x) |*v| v.* = @max(0.0, v.*);
}

fn block(io: std.Io, a: std.mem.Allocator, x: []const f32, h: usize, w: usize, b: Block) ![]f32 {
    const t = try conv(io, a, x, h, w, b.conv0);
    relu(t);
    const u = try conv(io, a, t, h, w, b.conv2);
    relu(u);
    const y = try conv(io, a, u, h, w, b.conv4);
    for (y, x) |*o, s| o.* = @max(0.0, o.* + s);
    return y;
}

fn conv(io: std.Io, a: std.mem.Allocator, in: []const f32, h: usize, w: usize, cv: Conv2d) ![]f32 {
    const out = try a.alloc(f32, h * w * cv.co);
    try wan_vae.conv2d(io, a, out, in, h, w, cv);
    return out;
}

// -------------------------------------------------------------------- tests

const fixture_pth = @embedFile("assets/taesd_narrow.pth");
const fixture_io = @embedFile("assets/taesd_narrow.json");

test "taesd: a narrow decoder built from ComfyUI's own classes decodes as ComfyUI does" {
    const gpa = std.testing.allocator;
    var p = try tp_core.pth.Pth.initFromSlice(gpa, fixture_pth);
    defer p.deinit();
    var dec = try Decoder.load(gpa, .{ .pth = &p });
    defer dec.deinit();
    const parsed = try std.json.parseFromSlice(struct { zh: usize, zw: usize, latent: []const f32, out: []const f32 }, gpa, fixture_io, .{});
    defer parsed.deinit();
    const f = parsed.value;
    const got = try dec.decodeF32(std.testing.io, gpa, f.latent, f.zh, f.zw);
    defer gpa.free(got);
    try std.testing.expectEqual(f.out.len, got.len);
    var max_err: f32 = 0;
    for (f.out, got) |w, g| max_err = @max(max_err, @abs(w - g));
    errdefer std.debug.print("taesd narrow max_err={e}\n", .{max_err});
    try std.testing.expect(max_err < 1e-4);
}

test "taesd: the Flux 2 GroupNorm variant is not taken for one" {
    const gpa = std.testing.allocator;
    var p = try tp_core.pth.Pth.initFromSlice(gpa, @embedFile("assets/taesd_narrow_gn.pth"));
    defer p.deinit();
    try std.testing.expect(p.get("3.pool.0.weight") != null);
    try std.testing.expectEqual(@as(?usize, null), latentChannels(.{ .pth = &p }));
}

test "taesd: the real SD1.5, SDXL and Flux decoders match ComfyUI" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const dir = @import("build_options").model_root ++ "/vae_approx/";
    try @import("../test_gate.zig").requireModelFile(io, dir ++ "taesd_decoder.pth");
    const Case = struct { file: []const u8, sha256: []const u8, zh: usize, zw: usize, latent: []const f32, out: []const f32 };
    const parsed = try std.json.parseFromSlice([]const Case, gpa, @embedFile("assets/taesd_real.json"), .{});
    defer parsed.deinit();
    for (parsed.value) |c| {
        errdefer std.debug.print("taesd real: {s}\n", .{c.file});
        var path_buf: [512]u8 = undefined;
        const path = try std.mem.print(&path_buf, "{s}{s}", .{ dir, c.file });
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(64 << 20));
        defer gpa.free(bytes);
        var digest: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
        var hex: [64]u8 = undefined;
        _ = try std.mem.print(&hex, "{x}", .{&digest});
        // A different file is a different reference, not a failure of this code.
        if (!std.mem.eql(u8, &hex, c.sha256)) {
            std.debug.print("taesd real: {s} is not the file the fixture was made from\n", .{c.file});
            return error.FixtureFileMismatch;
        }
        var p = try tp_core.pth.Pth.initFromSlice(gpa, bytes);
        defer p.deinit();
        var dec = try Decoder.load(gpa, .{ .pth = &p });
        defer dec.deinit();
        const got = try dec.decodeF32(io, gpa, c.latent, c.zh, c.zw);
        defer gpa.free(got);
        try std.testing.expectEqual(c.out.len, got.len);
        var max_err: f32 = 0;
        for (c.out, got) |w, g| max_err = @max(max_err, @abs(w - g));
        errdefer std.debug.print("  max_err={e}\n", .{max_err});
        try std.testing.expect(max_err < 1e-3);
    }
}
