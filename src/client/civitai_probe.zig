//! `zig build civitai-probe -- <file>...`: hash each file the way a host does
//! for a transfer and ask Civitai what it lists for that hash, printing the
//! answer and the trigger words the LoRA row would show. Every file named is one
//! request to civitai.com.
const std = @import("std");
const Io = std.Io;
const blob = @import("serve").blob;
const civitai = @import("client").civitai;

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    const io = init.io;
    const gpa = std.heap.smp_allocator;

    const args = try init.minimal.args.toSlice(arena);
    if (args.len < 2) {
        std.debug.print("usage: civitai-probe <file>...\n", .{});
        return error.NoFiles;
    }

    var buf: [4096]u8 = undefined;
    var fw = Io.File.Writer.initStreaming(.stdout(), io, &buf);
    const out = &fw.interface;
    var failed = false;
    for (args[1..]) |path| {
        const hex = try wholeDigest(gpa, io, path);
        try out.print("{s}\n    blake3 {s}\n", .{ path, &hex });
        try out.flush();
        var answers = std.heap.ArenaAllocator.init(gpa);
        defer answers.deinit();
        const ans = civitai.askHash(gpa, io, init.environ_map, answers.allocator(), 0, &hex) catch |err| {
            try out.print("    failed: {t}\n", .{err});
            failed = true;
            continue;
        };
        if (!ans.found) {
            try out.print("    not on Civitai\n", .{});
            continue;
        }
        var ub: [128]u8 = undefined;
        try out.print("    {s} / {s} ({s})\n    {s}\n", .{ ans.model, ans.version, ans.base_model, ans.pageUrl(&ub) });
        const t = ans.triggers();
        if (t.alwaysOn()) try out.print("    triggers: none listed\n", .{});
        for (t.words) |word| try out.print("    trigger [{s}]\n", .{word});
    }
    try out.flush();
    if (failed) return error.LookupFailed;
}

fn wholeDigest(gpa: std.mem.Allocator, io: Io, path: []const u8) ![64]u8 {
    const file = try Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    const size = (try file.stat(io)).size;
    const per = blob.default_chunk_bytes;
    const n: usize = @intCast(size / per + @intFromBool(size % per != 0));
    const chunks = try gpa.alloc(blob.Digest, n);
    defer gpa.free(chunks);
    const io_buf = try gpa.alloc(u8, 1 << 20);
    defer gpa.free(io_buf);
    return blob.digestHex(try blob.hashFile(io, file, size, per, chunks, io_buf, null, null));
}
