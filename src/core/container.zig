//! A checkpoint opened by content: a leading `GGUF` magic picks the GGUF reader, a
//! zip's the PyTorch one (`pth.zig`), anything else the safetensors one. Trusting the extension instead
//! turns a misnamed file into a baffling error from the other parser (a GGUF handed
//! to the safetensors reader reports `InvalidHeader`). A folder, a
//! `*.safetensors.index.json` or one `-0000k-of-0000n` shard opens the whole split
//! checkpoint (`sharded.zig`).

const std = @import("std");
const safetensors = @import("safetensors.zig");
const gguf_mod = @import("gguf.zig");
const weights_mod = @import("weights.zig");
const sharded = @import("sharded.zig");
const pth_mod = @import("pth.zig");

pub const Container = union(enum) {
    safetensors: safetensors.SafeTensors,
    gguf: gguf_mod.Gguf,
    pth: pth_mod.Pth,
    sharded: sharded.Sharded,

    pub fn open(gpa: std.mem.Allocator, io: std.Io, path: []const u8) !Container {
        return openIn(gpa, io, std.Io.Dir.cwd(), path);
    }

    pub fn openIn(gpa: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, path: []const u8) !Container {
        if (try sharded.resolve(gpa, io, dir, path)) |set| {
            defer set.deinit(gpa);
            return .{ .sharded = try .open(gpa, io, dir, set) };
        }
        if (try sharded.singleInFolder(gpa, io, dir, path)) |file| {
            defer gpa.free(file);
            return openIn(gpa, io, dir, file);
        }
        return switch (try magicIn(io, dir, path)) {
            .gguf => .{ .gguf = try gguf_mod.Gguf.openIn(gpa, io, dir, path) },
            .zip => .{ .pth = try pth_mod.Pth.openIn(gpa, io, dir, path) },
            .other => .{ .safetensors = try safetensors.SafeTensors.openIn(gpa, io, dir, path) },
        };
    }

    /// `open`, naming the file if it fails. A run opens several checkpoints, so a
    /// bare `error.FileNotFound` does not say which one the user got wrong. Used
    /// wherever the path came from the user; a speculative open of a defaulted
    /// path stays on `open`, where a miss is expected and not reported.
    pub fn openNamed(gpa: std.mem.Allocator, io: std.Io, path: []const u8) !Container {
        return open(gpa, io, path) catch |err| {
            std.log.err("cannot open {s}: {t}", .{ path, err });
            return err;
        };
    }

    /// `open`, but reading only the header: what a folder scan uses (see
    /// `SafeTensors.openHeader`). Tensors have shapes and dtypes and no bytes.
    pub fn openHeader(gpa: std.mem.Allocator, io: std.Io, path: []const u8) !Container {
        return openHeaderIn(gpa, io, std.Io.Dir.cwd(), path);
    }

    pub fn openHeaderIn(gpa: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, path: []const u8) !Container {
        if (try sharded.resolve(gpa, io, dir, path)) |set| {
            defer set.deinit(gpa);
            return .{ .sharded = try .openHeader(gpa, io, dir, set) };
        }
        if (try sharded.singleInFolder(gpa, io, dir, path)) |file| {
            defer gpa.free(file);
            return openHeaderIn(gpa, io, dir, file);
        }
        return switch (try magicIn(io, dir, path)) {
            .gguf => .{ .gguf = try gguf_mod.Gguf.openHeaderIn(gpa, io, dir, path) },
            .zip => .{ .pth = try pth_mod.Pth.openHeaderIn(gpa, io, dir, path) },
            .other => .{ .safetensors = try safetensors.SafeTensors.openHeaderIn(gpa, io, dir, path) },
        };
    }

    fn magicIn(io: std.Io, dir: std.Io.Dir, path: []const u8) !enum { gguf, zip, other } {
        var magic: [4]u8 = undefined;
        const f = try dir.openFile(io, path, .{ .mode = .read_only });
        defer f.close(io);
        const n = try f.readPositionalAll(io, &magic, 0);
        if (n < magic.len) return error.CheckpointTooSmall;
        if (std.mem.eql(u8, &magic, "GGUF")) return .gguf;
        if (std.mem.eql(u8, &magic, pth_mod.magic)) return .zip;
        return .other;
    }

    pub fn deinit(self: *Container) void {
        switch (self.*) {
            .safetensors => |*st| st.deinit(),
            .gguf => |*g| g.deinit(),
            .pth => |*p| p.deinit(),
            .sharded => |*sh| sh.deinit(),
        }
    }

    /// A store view. Takes a pointer because the containers hold interior
    /// pointers into their own mappings, so a `Container` must stay at a stable
    /// address while anything holds a view.
    pub fn store(self: *const Container) weights_mod.WeightStore {
        return switch (self.*) {
            .safetensors => |*st| .{ .safetensors = st },
            .gguf => |*g| .{ .gguf = g },
            .pth => |*p| .{ .pth = p },
            .sharded => |*sh| .{ .sharded = sh },
        };
    }

    /// Tensor-data bytes, what the VRAM pinning policy sizes itself against.
    /// Declared, not mapped, so it is right on a header-only open too.
    pub fn payloadLen(self: *const Container) usize {
        return switch (self.*) {
            .safetensors => |*st| st.payload_len,
            .gguf => |*g| g.payload_len,
            .pth => |*p| p.payload_len,
            .sharded => |*sh| sh.payload_len,
        };
    }

    /// Copy the bytes of `src`, a slice of this file's mapping, into `dst` with
    /// positional reads instead of faulting the mapping (see `SafeTensors.readTo`).
    /// False when the bytes cannot be served that way; the caller copies from
    /// the mapping instead.
    pub fn readTo(self: *const Container, dst: []u8, src: []const u8) bool {
        return switch (self.*) {
            .safetensors => |*st| st.readTo(dst, src),
            .gguf => |*g| g.readTo(dst, src),
            .pth => false,
            .sharded => |*sh| sh.readTo(dst, src),
        };
    }
};

test "open picks the reader by magic, whatever the extension says" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    // A minimal safetensors file named like a GGUF.
    const header = "{\"t\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}";
    var buf: [8 + header.len + 4]u8 = undefined;
    std.mem.writeInt(u64, buf[0..8], header.len, .little);
    @memcpy(buf[8..][0..header.len], header);
    @memset(buf[8 + header.len ..], 0);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.gguf", .data = &buf });

    var c = try Container.openIn(std.testing.allocator, io, tmp.dir, "model.gguf");
    defer c.deinit();
    try std.testing.expect(c == .safetensors);
    try std.testing.expect(c.store().get("t") != null);
}

test "a torch zip checkpoint opens as one, header-only too" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "decoder.safetensors", .data = @embedFile("assets/pth_fixture.pth") });
    var c = try Container.openIn(std.testing.allocator, io, tmp.dir, "decoder.safetensors");
    defer c.deinit();
    try std.testing.expect(c == .pth);
    try std.testing.expect(c.store().get("conv.weight").?.bytes.len > 0);
    var h = try Container.openHeaderIn(std.testing.allocator, io, tmp.dir, "decoder.safetensors");
    defer h.deinit();
    try std.testing.expect(h == .pth);
    try std.testing.expectEqual(c.payloadLen(), h.payloadLen());
}
