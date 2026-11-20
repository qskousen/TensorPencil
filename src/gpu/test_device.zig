//! The one way a test gets a GPU device.
//!
//! A test skips when the suite is not `-Dintegration`, or when the machine has no
//! such device (no driver, no device, a device too old, no vendor libraries; for
//! Vulkan also no `testdata/gpu-tests` marker). Any other init failure is the
//! test's failure: a lost context or a driver fault on a device that exists must
//! not read as a green skip. The test at the bottom fails on a bare
//! `catch return error.SkipZigTest` after a device init anywhere under `src/`.

const std = @import("std");
const build_options = @import("build_options");
const Context = @import("context.zig").Context;
const cuda = @import("cuda.zig");

pub const marker = "testdata/gpu-tests";

pub fn cudaBackend(gpa: std.mem.Allocator) !*cuda.Backend {
    if (!build_options.integration) return error.SkipZigTest;
    return cuda.Backend.init(gpa) catch |e| return skipIfAbsent(e, "CUDA");
}

/// The backend with cuBLASLt and cuDNN (`--backend cuda`).
pub fn cudaLibsBackend(gpa: std.mem.Allocator) !*cuda.Backend {
    if (!build_options.integration) return error.SkipZigTest;
    return cuda.Backend.initLibs(gpa) catch |e| return skipIfAbsent(e, "CUDA (libs)");
}

pub fn vulkanContext(gpa: std.mem.Allocator, io: std.Io) !*Context {
    if (!build_options.integration) return error.SkipZigTest;
    std.Io.Dir.cwd().access(io, marker, .{}) catch return error.SkipZigTest;
    return Context.init(gpa, io) catch |e| return skipIfAbsent(e, "Vulkan");
}

fn absent(e: anyerror) bool {
    return switch (e) {
        error.NoSuitableDevice, error.VulkanUnavailable, error.LibraryUnavailable => true,
        else => false,
    };
}

fn SkipOr(comptime E: type) type {
    return E || error{SkipZigTest};
}

fn skipIfAbsent(e: anytype, comptime what: []const u8) SkipOr(@TypeOf(e)) {
    if (absent(e)) return error.SkipZigTest;
    std.debug.print(what ++ " init failed on a machine that has the device: {t}\n", .{e});
    const lost = cuda.context.first_lost.load(.acquire);
    if (lost != cuda.cu.CUDA_SUCCESS)
        std.debug.print("  a CUDA context was already lost in this process (CUresult {d}); the test that lost it failed with \"CUDA context lost\"\n", .{lost});
    return e;
}

test "only a missing device or library skips; every other init error fails the test" {
    for ([_]anyerror{ error.NoSuitableDevice, error.VulkanUnavailable, error.LibraryUnavailable }) |e| {
        errdefer std.debug.print("{t}\n", .{e});
        try std.testing.expect(absent(e));
    }
    for ([_]anyerror{ error.CudaError, error.VulkanFailed, error.OutOfMemory, error.DeviceOutOfMemory }) |e| {
        errdefer std.debug.print("{t}\n", .{e});
        try std.testing.expect(!absent(e));
    }
}

/// Whether `line` turns a failed device init into a skip.
fn swallowsInit(line: []const u8) bool {
    if (std.mem.find(u8, line, "error.SkipZigTest") == null) return false;
    if (std.mem.find(u8, line, "catch") == null) return false;
    return std.mem.find(u8, line, "Backend.init") != null or
        std.mem.find(u8, line, "Context.init(") != null;
}

test "swallowsInit flags the patterns it replaced and nothing else" {
    try std.testing.expect(swallowsInit("    const be = Backend.init(gpa) catch return error.SkipZigTest;"));
    try std.testing.expect(swallowsInit("    const be = cuda.Backend.initLibs(gpa) catch return error.SkipZigTest;"));
    try std.testing.expect(swallowsInit("    return gpu.Context.init(gpa, io) catch error.SkipZigTest;"));
    try std.testing.expect(!swallowsInit("    const be = try test_device.cudaBackend(gpa);"));
    try std.testing.expect(!swallowsInit("    std.Io.Dir.cwd().access(io, path, .{}) catch return error.SkipZigTest;"));
}

test "no test outside this file turns a failed device init into a skip" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var src = std.Io.Dir.cwd().openDir(io, "src", .{ .iterate = true }) catch return error.SkipZigTest;
    defer src.close(io);
    var walker = try src.walk(gpa);
    defer walker.deinit();
    var found: usize = 0;
    var scanned: usize = 0;
    while (try walker.next(io)) |entry| {
        if (entry.kind != .file or !std.mem.endsWith(u8, entry.basename, ".zig")) continue;
        if (std.mem.eql(u8, entry.basename, "test_device.zig")) continue;
        const text = try entry.dir.readFileAlloc(io, entry.basename, gpa, .limited(64 << 20));
        defer gpa.free(text);
        scanned += 1;
        var lines = std.mem.splitScalar(u8, text, '\n');
        var n: usize = 1;
        while (lines.next()) |line| : (n += 1) if (swallowsInit(line)) {
            std.debug.print("src/{s}:{d}: use test_device instead: {s}\n", .{ entry.path, n, std.mem.trim(u8, line, " ") });
            found += 1;
        };
    }
    try std.testing.expect(scanned > 100);
    try std.testing.expectEqual(0, found);
}
