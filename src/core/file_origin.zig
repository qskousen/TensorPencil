//! Which checkpoint file, and where in it, a host weight slice comes from.
//!
//! Two engines in one process that open the same checkpoint each get their own
//! image of it (a mapping, or a heap copy under `ReadMode.buffered`), so equal
//! weights arrive at different host addresses. Each reader registers its image
//! here for as long as it holds it, and `locate` turns a slice of any registered
//! image into (file, offset): the key `gpu/cuda/shared_weights.zig` shares one
//! device copy of a weight under.
//!
//! A file is identified by (inode, size, mtime) from `stat`, which every platform
//! reports. An inode is only unique within one filesystem, so two files collide
//! only if they also agree on size and modification time to the nanosecond.

const std = @import("std");

pub const FileId = struct {
    inode: u64,
    size: u64,
    mtime: i96,
};

/// Null when the file cannot be stat'ed; the caller then registers nothing.
pub fn idOf(file: std.Io.File, io: std.Io) ?FileId {
    const st = file.stat(io) catch return null;
    return .{ .inode = @intCast(st.inode), .size = st.size, .mtime = st.mtime.nanoseconds };
}

pub const Located = struct { file: FileId, offset: u64 };

const Image = struct { base: usize, len: usize, file: FileId };

/// Open checkpoint images. A full table drops new registrations, which only costs
/// those files their sharing.
var images: [64]?Image = @splat(null);
var lock: std.atomic.Value(bool) = .init(false);

fn acquire() void {
    while (lock.cmpxchgWeak(false, true, .acquire, .monotonic) != null) std.atomic.spinLoopHint();
}

fn release() void {
    lock.store(false, .release);
}

/// `image` must stay valid until `unregister(image)`.
pub fn register(image: []const u8, file: FileId) void {
    acquire();
    defer release();
    for (&images) |*slot| if (slot.* == null) {
        slot.* = .{ .base = @intFromPtr(image.ptr), .len = image.len, .file = file };
        return;
    };
}

pub fn unregister(image: []const u8) void {
    acquire();
    defer release();
    for (&images) |*slot| if (slot.*) |im| if (im.base == @intFromPtr(image.ptr)) {
        slot.* = null;
        return;
    };
}

/// Null unless `bytes` lies wholly inside one registered image.
pub fn locate(bytes: []const u8) ?Located {
    const at = @intFromPtr(bytes.ptr);
    acquire();
    defer release();
    for (images) |slot| if (slot) |im| if (at >= im.base and at + bytes.len <= im.base + im.len)
        return .{ .file = im.file, .offset = at - im.base };
    return null;
}

/// Register a reader's image under `file`'s identity; a no-op when stat fails.
pub fn registerFile(image: []const u8, file: std.Io.File, io: std.Io) void {
    if (idOf(file, io)) |id| register(image, id);
}

test "two images of one file locate a weight at the same offset" {
    const id: FileId = .{ .inode = 7, .size = 64, .mtime = 1 };
    var a: [64]u8 = undefined;
    var b: [64]u8 = undefined;
    register(&a, id);
    defer unregister(&a);
    register(&b, id);
    defer unregister(&b);
    const la = locate(a[16..48]).?;
    const lb = locate(b[16..48]).?;
    try std.testing.expectEqual(la, lb);
    try std.testing.expectEqual(@as(u64, 16), la.offset);
    // A slice running past the image, or outside every image, is not located.
    try std.testing.expect(locate(a[60..]) != null);
    const past: [*]const u8 = &a;
    try std.testing.expect(locate(past[60..68]) == null);
    var c: [8]u8 = undefined;
    try std.testing.expect(locate(&c) == null);
}

test "an unregistered image is no longer located" {
    var a: [32]u8 = undefined;
    register(&a, .{ .inode = 9, .size = 32, .mtime = 2 });
    unregister(&a);
    try std.testing.expect(locate(a[0..4]) == null);
}

test "a real file gets an identity, and two opens of it agree" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "w.bin", .data = "weights" });
    const f1 = try tmp.dir.openFile(io, "w.bin", .{});
    defer f1.close(io);
    const f2 = try tmp.dir.openFile(io, "w.bin", .{});
    defer f2.close(io);
    try std.testing.expectEqual(idOf(f1, io).?, idOf(f2, io).?);
}
