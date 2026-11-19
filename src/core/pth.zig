//! Read-only reader for PyTorch's zip checkpoints (`torch.save` since 1.6: `.pth`,
//! `.pt`, `.ckpt`). The archive holds `<dir>/data.pkl`, a pickled state dict
//! whose tensors name their bytes by storage key, and `<dir>/data/<key>`, each
//! storage stored uncompressed.
//!
//! The pickle is INTERPRETED, never executed: only the opcodes a state dict uses
//! are known, and a call is honoured only for `OrderedDict`, `_rebuild_tensor_v2`
//! and `_rebuild_parameter`; any other global becomes an opaque value. A file that
//! needs more than that fails with `UnsupportedPickle` rather than running code.
//!
//! A checkpoint whose top-level dict holds a `state_dict` dict (Lightning's) reads
//! that one, as `comfy.utils.load_torch_file` does. Tensors must be contiguous; a
//! strided view of a storage (which `torch.save` of a state dict never writes)
//! is refused rather than copied.

const std = @import("std");
const dtypes = @import("dtype.zig");
const filemap = @import("filemap.zig");
const tensors = @import("tensor.zig");
const safetensors = @import("safetensors.zig");

const DType = dtypes.DType;
const TensorInfo = tensors.TensorInfo;
const TensorView = safetensors.TensorView;

pub const Error = error{
    NotZip,
    BadZip,
    CompressedEntry,
    NoPickle,
    BigEndian,
    UnsupportedPickle,
    BadPickle,
    NotAStateDict,
    MissingStorage,
    NonContiguousTensor,
    TensorOutOfRange,
    DuplicateTensor,
    OutOfMemory,
};

pub const magic = "PK\x03\x04";

pub const Pth = struct {
    arena: std.heap.ArenaAllocator,
    index: std.array_hash_map.String(TensorInfo) = .empty,
    /// The whole file when tensors carry bytes; empty for a header-only open.
    bytes: []const u8 = &.{},
    mapping: ?filemap.Mapping = null,
    owned: ?[]u8 = null,
    gpa: std.mem.Allocator,
    /// Sum of the tensors' byte lengths.
    payload_len: usize = 0,

    /// Parse a checkpoint held in `bytes`, which the caller keeps alive.
    pub fn initFromSlice(gpa: std.mem.Allocator, bytes: []const u8) Error!Pth {
        var src: SliceSrc = .{ .b = bytes };
        var p = try parse(gpa, src.source(), false);
        p.bytes = bytes;
        return p;
    }

    pub fn openIn(gpa: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, path: []const u8) !Pth {
        const file = try dir.openFile(io, path, .{ .mode = .read_only });
        defer file.close(io);
        const len: usize = @intCast(try file.length(io));
        if (len < 22) return error.NotZip;
        const mapping = filemap.map(file.handle, len) catch {
            const buf = try gpa.alloc(u8, len);
            errdefer gpa.free(buf);
            if (try file.readPositionalAll(io, buf, 0) != len) return error.ShortRead;
            var p = try initFromSlice(gpa, buf);
            p.owned = buf;
            return p;
        };
        errdefer filemap.unmap(mapping);
        var p = try initFromSlice(gpa, mapping);
        p.mapping = mapping;
        return p;
    }

    /// Shapes and dtypes only, reading the zip directory and the pickle: what a
    /// folder scan uses, so a multi-GB `.ckpt` is not read to list it.
    pub fn openHeaderIn(gpa: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, path: []const u8) !Pth {
        const file = try dir.openFile(io, path, .{ .mode = .read_only });
        defer file.close(io);
        var scratch = std.heap.ArenaAllocator.init(gpa);
        defer scratch.deinit();
        var src: FileSrc = .{ .file = file, .io = io, .len = @intCast(try file.length(io)), .arena = scratch.allocator() };
        return parse(gpa, src.source(), true);
    }

    pub fn deinit(self: *Pth) void {
        if (self.mapping) |m| filemap.unmap(m);
        if (self.owned) |o| self.gpa.free(o);
        self.index.deinit(self.gpa);
        self.arena.deinit();
    }

    pub fn get(self: *const Pth, name: []const u8) ?TensorView {
        const info = self.index.get(name) orelse return null;
        return .{ .info = info, .bytes = if (self.bytes.len == 0) &.{} else self.bytes[info.start..info.end] };
    }

    pub fn names(self: *const Pth) []const []const u8 {
        return self.index.keys();
    }

    pub fn count(self: *const Pth) usize {
        return self.index.count();
    }
};

// ------------------------------------------------------------------ sources

/// Where the parser reads from: `read(off, len)` returns exactly `len` bytes.
const Source = struct {
    ctx: *anyopaque,
    len: usize,
    readFn: *const fn (*anyopaque, usize, usize) Error![]const u8,

    fn read(self: Source, off: usize, n: usize) Error![]const u8 {
        if (off > self.len or n > self.len - off) return error.BadZip;
        return self.readFn(self.ctx, off, n);
    }
};

const SliceSrc = struct {
    b: []const u8,

    fn source(self: *SliceSrc) Source {
        return .{ .ctx = self, .len = self.b.len, .readFn = read };
    }

    fn read(ctx: *anyopaque, off: usize, n: usize) Error![]const u8 {
        const self: *SliceSrc = @ptrCast(@alignCast(ctx));
        return self.b[off..][0..n];
    }
};

const FileSrc = struct {
    file: std.Io.File,
    io: std.Io,
    len: usize,
    arena: std.mem.Allocator,

    fn source(self: *FileSrc) Source {
        return .{ .ctx = self, .len = self.len, .readFn = read };
    }

    fn read(ctx: *anyopaque, off: usize, n: usize) Error![]const u8 {
        const self: *FileSrc = @ptrCast(@alignCast(ctx));
        const buf = try self.arena.alloc(u8, n);
        const got = self.file.readPositionalAll(self.io, buf, off) catch return error.BadZip;
        if (got != n) return error.BadZip;
        return buf;
    }
};

// ---------------------------------------------------------------------- zip

const Entry = struct {
    name: []const u8,
    method: u16,
    size: u64,
    local_off: u64,
};

fn rd(comptime T: type, b: []const u8, at: usize) T {
    return std.mem.readInt(T, b[at..][0..@sizeOf(T)], .little);
}

/// The central directory's entries. Names point into `cd`.
fn centralDirectory(a: std.mem.Allocator, src: Source) Error![]Entry {
    const tail_len = @min(src.len, 22 + 0xffff);
    const tail = try src.read(src.len - tail_len, tail_len);
    var e: usize = tail_len - 22;
    while (true) : (e -= 1) {
        if (rd(u32, tail, e) == 0x06054b50) break;
        if (e == 0) return error.NotZip;
    }
    var n_total: u64 = rd(u16, tail, e + 10);
    var cd_size: u64 = rd(u32, tail, e + 12);
    var cd_off: u64 = rd(u32, tail, e + 16);
    if (n_total == 0xffff or cd_size == 0xffffffff or cd_off == 0xffffffff) {
        // Zip64: the locator sits just before the end record.
        const eocd_at = src.len - tail_len + e;
        if (eocd_at < 20) return error.BadZip;
        const loc = try src.read(eocd_at - 20, 20);
        if (rd(u32, loc, 0) != 0x07064b50) return error.BadZip;
        const rec = try src.read(@intCast(rd(u64, loc, 8)), 56);
        if (rd(u32, rec, 0) != 0x06064b50) return error.BadZip;
        n_total = rd(u64, rec, 32);
        cd_size = rd(u64, rec, 40);
        cd_off = rd(u64, rec, 48);
    }
    const cd = try src.read(@intCast(cd_off), @intCast(cd_size));
    const out = try a.alloc(Entry, @intCast(n_total));
    var at: usize = 0;
    for (out) |*ent| {
        if (at + 46 > cd.len or rd(u32, cd, at) != 0x02014b50) return error.BadZip;
        const name_len = rd(u16, cd, at + 28);
        const extra_len = rd(u16, cd, at + 30);
        const comment_len = rd(u16, cd, at + 32);
        if (at + 46 + name_len + extra_len + comment_len > cd.len) return error.BadZip;
        ent.* = .{
            .name = cd[at + 46 ..][0..name_len],
            .method = rd(u16, cd, at + 10),
            .size = rd(u32, cd, at + 24),
            .local_off = rd(u32, cd, at + 42),
        };
        // Zip64 extra: the 8-byte values for whichever fields were saturated, in order.
        var x = cd[at + 46 + name_len ..][0..extra_len];
        while (x.len >= 4) {
            const id = rd(u16, x, 0);
            const sz = rd(u16, x, 2);
            if (4 + sz > x.len) return error.BadZip;
            if (id == 1) {
                var v = x[4..][0..sz];
                if (rd(u32, cd, at + 24) == 0xffffffff and v.len >= 8) {
                    ent.size = rd(u64, v, 0);
                    v = v[8..];
                }
                if (rd(u32, cd, at + 20) == 0xffffffff and v.len >= 8) v = v[8..];
                if (rd(u32, cd, at + 42) == 0xffffffff and v.len >= 8) ent.local_off = rd(u64, v, 0);
            }
            x = x[4 + sz ..];
        }
        at += 46 + name_len + extra_len + comment_len;
    }
    return out;
}

/// Where an entry's bytes start: past its local header, whose extra field can
/// differ from the central directory's (torch pads it to align the data).
fn dataStart(src: Source, ent: Entry) Error!usize {
    const h = try src.read(@intCast(ent.local_off), 30);
    if (rd(u32, h, 0) != 0x04034b50) return error.BadZip;
    return @as(usize, @intCast(ent.local_off)) + 30 + rd(u16, h, 26) + rd(u16, h, 28);
}

// ------------------------------------------------------------------- pickle

const Storage = struct { dtype: ?DType, key: []const u8 };

const Tensor = struct {
    storage: Storage,
    offset: usize,
    shape: []const usize,
    stride: []const usize,
};

const Global = enum { ordered_dict, rebuild_tensor, rebuild_parameter, storage_class, other };

const Pair = struct { k: Value, v: Value };

const Value = union(enum) {
    none,
    mark,
    boolean: bool,
    int: i64,
    float: f64,
    str: []const u8,
    tuple: []const Value,
    list: *std.ArrayList(Value),
    dict: *std.ArrayList(Pair),
    global: struct { kind: Global, dtype: ?DType = null },
    storage: Storage,
    tensor: Tensor,
    other,
};

fn storageDtype(name: []const u8) ?DType {
    const table = [_]struct { []const u8, DType }{
        .{ "FloatStorage", .f32 },  .{ "HalfStorage", .f16 }, .{ "BFloat16Storage", .bf16 },
        .{ "DoubleStorage", .f64 }, .{ "LongStorage", .i64 }, .{ "IntStorage", .i32 },
        .{ "ShortStorage", .i16 },  .{ "CharStorage", .i8 },  .{ "ByteStorage", .u8 },
        .{ "BoolStorage", .bool },
    };
    for (table) |t| if (std.mem.eql(u8, name, t[0])) return t[1];
    return null;
}

fn global(module: []const u8, name: []const u8) Value {
    const eql = std.mem.eql;
    if (eql(u8, module, "collections") and eql(u8, name, "OrderedDict")) return .{ .global = .{ .kind = .ordered_dict } };
    if (eql(u8, module, "torch._utils") and eql(u8, name, "_rebuild_tensor_v2")) return .{ .global = .{ .kind = .rebuild_tensor } };
    if (eql(u8, module, "torch._utils") and eql(u8, name, "_rebuild_parameter")) return .{ .global = .{ .kind = .rebuild_parameter } };
    if (eql(u8, module, "torch") and std.mem.endsWith(u8, name, "Storage"))
        return .{ .global = .{ .kind = .storage_class, .dtype = storageDtype(name) } };
    return .{ .global = .{ .kind = .other } };
}

fn ints(a: std.mem.Allocator, v: Value) Error![]const usize {
    if (v != .tuple) return error.BadPickle;
    const out = try a.alloc(usize, v.tuple.len);
    for (v.tuple, out) |x, *o| {
        if (x != .int or x.int < 0) return error.BadPickle;
        o.* = @intCast(x.int);
    }
    return out;
}

fn call(a: std.mem.Allocator, f: Value, args: Value) Error!Value {
    if (f != .global or args != .tuple) return .other;
    const xs = args.tuple;
    switch (f.global.kind) {
        .ordered_dict => {
            const d = try a.create(std.ArrayList(Pair));
            d.* = .empty;
            return .{ .dict = d };
        },
        .rebuild_tensor => {
            if (xs.len < 4 or xs[0] != .storage or xs[1] != .int or xs[1].int < 0) return error.BadPickle;
            return .{ .tensor = .{
                .storage = xs[0].storage,
                .offset = @intCast(xs[1].int),
                .shape = try ints(a, xs[2]),
                .stride = try ints(a, xs[3]),
            } };
        },
        .rebuild_parameter => return if (xs.len >= 1) xs[0] else error.BadPickle,
        .storage_class, .other => return .other,
    }
}

const Machine = struct {
    a: std.mem.Allocator,
    stack: std.ArrayList(Value) = .empty,
    memo: std.AutoHashMapUnmanaged(u32, Value) = .empty,

    fn push(self: *Machine, v: Value) Error!void {
        try self.stack.append(self.a, v);
    }

    fn pop(self: *Machine) Error!Value {
        return self.stack.pop() orelse error.BadPickle;
    }

    fn top(self: *Machine) Error!*Value {
        if (self.stack.items.len == 0) return error.BadPickle;
        return &self.stack.items[self.stack.items.len - 1];
    }

    /// Everything above the topmost mark, which is removed.
    fn popMark(self: *Machine) Error![]const Value {
        var i = self.stack.items.len;
        while (i > 0) {
            i -= 1;
            if (self.stack.items[i] == .mark) {
                const items = try self.a.dupe(Value, self.stack.items[i + 1 ..]);
                self.stack.shrinkRetainingCapacity(i);
                return items;
            }
        }
        return error.BadPickle;
    }

    fn setItems(self: *Machine, items: []const Value) Error!void {
        const d = (try self.top()).*;
        if (d != .dict or items.len % 2 != 0) return error.BadPickle;
        var i: usize = 0;
        while (i < items.len) : (i += 2) try d.dict.append(self.a, .{ .k = items[i], .v = items[i + 1] });
    }
};

fn run(a: std.mem.Allocator, p: []const u8) Error!Value {
    var m: Machine = .{ .a = a };
    var i: usize = 0;
    const take = struct {
        fn f(b: []const u8, at: *usize, n: usize) Error![]const u8 {
            if (at.* + n > b.len) return error.BadPickle;
            defer at.* += n;
            return b[at.*..][0..n];
        }
    }.f;
    while (true) {
        if (i >= p.len) return error.BadPickle;
        const op = p[i];
        i += 1;
        switch (op) {
            0x80 => _ = try take(p, &i, 1), // PROTO
            0x95 => _ = try take(p, &i, 8), // FRAME
            '.' => return m.pop(), // STOP
            '(' => try m.push(.mark),
            'N' => try m.push(.none),
            0x88 => try m.push(.{ .boolean = true }),
            0x89 => try m.push(.{ .boolean = false }),
            'J' => try m.push(.{ .int = rd(i32, try take(p, &i, 4), 0) }),
            'K' => try m.push(.{ .int = (try take(p, &i, 1))[0] }),
            'M' => try m.push(.{ .int = rd(u16, try take(p, &i, 2), 0) }),
            0x8a => { // LONG1
                const n = (try take(p, &i, 1))[0];
                const b = try take(p, &i, n);
                if (n > 8) return error.UnsupportedPickle;
                var v: i64 = 0;
                for (0..n) |k| v |= @as(i64, b[k]) << @intCast(8 * k);
                if (n > 0 and n < 8 and b[n - 1] & 0x80 != 0) v -= @as(i64, 1) << @intCast(8 * n);
                try m.push(.{ .int = v });
            },
            'G' => try m.push(.{ .float = @bitCast(std.mem.readInt(u64, (try take(p, &i, 8))[0..8], .big)) }),
            'X' => try m.push(.{ .str = try take(p, &i, rd(u32, try take(p, &i, 4), 0)) }),
            0x8c => try m.push(.{ .str = try take(p, &i, (try take(p, &i, 1))[0]) }),
            'c' => { // GLOBAL: "module\nname\n"
                const nl1 = std.mem.findScalarPos(u8, p, i, '\n') orelse return error.BadPickle;
                const nl2 = std.mem.findScalarPos(u8, p, nl1 + 1, '\n') orelse return error.BadPickle;
                try m.push(global(p[i..nl1], p[nl1 + 1 .. nl2]));
                i = nl2 + 1;
            },
            0x93 => { // STACK_GLOBAL
                const name = try m.pop();
                const module = try m.pop();
                if (name != .str or module != .str) return error.BadPickle;
                try m.push(global(module.str, name.str));
            },
            ')' => try m.push(.{ .tuple = &.{} }),
            't' => try m.push(.{ .tuple = try m.popMark() }),
            0x85, 0x86, 0x87 => {
                const n: usize = op - 0x84;
                if (m.stack.items.len < n) return error.BadPickle;
                const items = try a.dupe(Value, m.stack.items[m.stack.items.len - n ..]);
                m.stack.shrinkRetainingCapacity(m.stack.items.len - n);
                try m.push(.{ .tuple = items });
            },
            ']' => {
                const l = try a.create(std.ArrayList(Value));
                l.* = .empty;
                try m.push(.{ .list = l });
            },
            '}' => {
                const d = try a.create(std.ArrayList(Pair));
                d.* = .empty;
                try m.push(.{ .dict = d });
            },
            'a' => {
                const v = try m.pop();
                const l = try m.top();
                if (l.* != .list) return error.BadPickle;
                try l.list.append(a, v);
            },
            'e' => {
                const items = try m.popMark();
                const l = try m.top();
                if (l.* != .list) return error.BadPickle;
                try l.list.appendSlice(a, items);
            },
            's' => {
                const v = try m.pop();
                const k = try m.pop();
                try m.setItems(&.{ k, v });
            },
            'u' => {
                const items = try m.popMark();
                try m.setItems(items);
            },
            'q' => try m.memo.put(a, (try take(p, &i, 1))[0], (try m.top()).*),
            'r' => try m.memo.put(a, rd(u32, try take(p, &i, 4), 0), (try m.top()).*),
            0x94 => try m.memo.put(a, m.memo.count(), (try m.top()).*), // MEMOIZE
            'h' => try m.push(m.memo.get((try take(p, &i, 1))[0]) orelse return error.BadPickle),
            'j' => try m.push(m.memo.get(rd(u32, try take(p, &i, 4), 0)) orelse return error.BadPickle),
            'R' => { // REDUCE
                const args = try m.pop();
                const f = try m.pop();
                try m.push(try call(a, f, args));
            },
            0x81 => { // NEWOBJ
                _ = try m.pop();
                _ = try m.pop();
                try m.push(.other);
            },
            'b' => _ = try m.pop(), // BUILD: the state is not needed
            'Q' => { // BINPERSID: ('storage', class, key, location, numel)
                const pid = try m.pop();
                if (pid != .tuple or pid.tuple.len < 3 or pid.tuple[1] != .global or pid.tuple[2] != .str)
                    return error.BadPickle;
                try m.push(.{ .storage = .{ .dtype = pid.tuple[1].global.dtype, .key = pid.tuple[2].str } });
            },
            else => return error.UnsupportedPickle,
        }
    }
}

// -------------------------------------------------------------------- parse

fn parse(gpa: std.mem.Allocator, src: Source, header_only: bool) Error!Pth {
    var out: Pth = .{ .arena = .init(gpa), .gpa = gpa };
    errdefer {
        out.index.deinit(gpa);
        out.arena.deinit();
    }
    const a = out.arena.allocator();

    const entries = try centralDirectory(a, src);
    var pkl: ?Entry = null;
    for (entries) |e| {
        if (!std.mem.endsWith(u8, e.name, "data.pkl")) continue;
        // `<dir>/data.pkl`: one level down, so a pickle nested in data/ never wins.
        if (std.mem.countScalar(u8, e.name, '/') == 1) pkl = e;
    }
    const pe = pkl orelse return error.NoPickle;
    const prefix = pe.name[0 .. pe.name.len - "data.pkl".len];
    for (entries) |e| {
        if (std.mem.startsWith(u8, e.name, prefix) and std.mem.eql(u8, e.name[prefix.len..], "byteorder")) {
            const b = try src.read(try dataStart(src, e), @intCast(e.size));
            if (!std.mem.eql(u8, std.mem.trim(u8, b, " \n"), "little")) return error.BigEndian;
        }
    }
    if (pe.method != 0) return error.CompressedEntry;
    const root = try run(a, try src.read(try dataStart(src, pe), @intCast(pe.size)));
    var dict = root;
    if (dict != .dict) return error.NotAStateDict;
    for (dict.dict.items) |kv| if (kv.k == .str and std.mem.eql(u8, kv.k.str, "state_dict") and kv.v == .dict) {
        dict = kv.v;
    };

    var storages: std.StringHashMapUnmanaged(Entry) = .empty;
    const data_dir = try std.mem.concat(a, u8, &.{ prefix, "data/" });
    for (entries) |e| if (std.mem.startsWith(u8, e.name, data_dir)) try storages.put(a, e.name[data_dir.len..], e);

    for (dict.dict.items) |kv| {
        if (kv.k != .str or kv.v != .tensor) continue;
        const t = kv.v.tensor;
        const dt = t.storage.dtype orelse continue;
        if (t.shape.len != t.stride.len or t.shape.len > tensors.max_rank) return error.BadPickle;
        // Row-major contiguity; a size-1 dim's stride is free.
        var n: usize = 1;
        var k = t.shape.len;
        while (k > 0) {
            k -= 1;
            if (t.shape[k] != 1 and t.stride[k] != n) return error.NonContiguousTensor;
            n *= t.shape[k];
        }
        const ent = storages.get(t.storage.key) orelse return error.MissingStorage;
        if (ent.method != 0) return error.CompressedEntry;
        const es = dt.byteSize();
        const lo = t.offset * es;
        const hi = lo + n * es;
        if (hi > ent.size) return error.TensorOutOfRange;
        const base = if (header_only) 0 else try dataStart(src, ent);
        // The pickle may live in a read buffer that is gone after the open.
        const name = try a.dupe(u8, kv.k.str);
        const gop = try out.index.getOrPut(gpa, name);
        if (gop.found_existing) return error.DuplicateTensor;
        gop.value_ptr.* = .{
            .name = name,
            .dtype = dt,
            .shape = .init(t.shape),
            .start = if (header_only) 0 else base + lo,
            .end = if (header_only) n * es else base + hi,
        };
        out.payload_len += n * es;
    }
    return out;
}

// -------------------------------------------------------------------- tests

const fixture = @embedFile("assets/pth_fixture.pth");
const fixture_json = @embedFile("assets/pth_fixture.json");

test "pth: every tensor of a torch.save'd state dict reads back exactly" {
    const gpa = std.testing.allocator;
    var p = try Pth.initFromSlice(gpa, fixture);
    defer p.deinit();
    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, fixture_json, .{});
    defer parsed.deinit();
    const want = parsed.value.object;
    try std.testing.expectEqual(want.count(), p.count());
    var it = want.iterator();
    while (it.next()) |e| {
        errdefer std.debug.print("tensor {s}\n", .{e.key_ptr.*});
        const v = p.get(e.key_ptr.*) orelse return error.MissingTensor;
        const o = e.value_ptr.object;
        const shape = o.get("shape").?.array.items;
        try std.testing.expectEqual(shape.len, v.info.shape.rank);
        for (shape, v.info.shape.slice()) |d, h| try std.testing.expectEqual(@as(usize, @intCast(d.integer)), h);
        try std.testing.expectEqualStrings(o.get("dtype").?.string, @tagName(v.info.dtype));
        const vals = o.get("values").?.array.items;
        if (v.info.dtype == .i64) {
            try std.testing.expectEqual(vals.len * 8, v.bytes.len);
            for (vals, 0..) |x, k| try std.testing.expectEqual(x.integer, rd(i64, v.bytes, 8 * k));
            continue;
        }
        const got = try v.toF32Alloc(gpa);
        defer gpa.free(got);
        try std.testing.expectEqual(vals.len, got.len);
        for (vals, got) |x, g| try std.testing.expectEqual(@as(f32, @floatCast(x.float)), g);
    }
}

test "pth: a Lightning checkpoint reads its nested state_dict" {
    var p = try Pth.initFromSlice(std.testing.allocator, @embedFile("assets/pth_nested.pth"));
    defer p.deinit();
    try std.testing.expectEqual(@as(usize, 1), p.count());
    const w = p.get("w").?;
    try std.testing.expectEqualSlices(usize, &.{ 2, 3 }, w.info.shape.slice());
    var got: [6]f32 = undefined;
    try safetensors.convertToF32(w.info.dtype, w.bytes, &got);
    try std.testing.expectEqualSlices(f32, &.{ 0, 1, 2, 3, 4, 5 }, &got);
}

test "pth: a header-only read lists the same tensors without their bytes" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "m.pth", .data = fixture });
    var full = try Pth.openIn(gpa, io, tmp.dir, "m.pth");
    defer full.deinit();
    var head = try Pth.openHeaderIn(gpa, io, tmp.dir, "m.pth");
    defer head.deinit();
    try std.testing.expectEqual(full.count(), head.count());
    for (full.names()) |n| {
        const f = full.get(n).?;
        const h = head.get(n).?;
        try std.testing.expectEqual(f.info.dtype, h.info.dtype);
        try std.testing.expectEqualSlices(usize, f.info.shape.slice(), h.info.shape.slice());
        try std.testing.expectEqual(f.info.byteLen(), h.info.byteLen());
        try std.testing.expectEqual(@as(usize, 0), h.bytes.len);
    }
    try std.testing.expectEqual(full.payload_len, head.payload_len);
}

test "pth: a pickle that calls anything else is refused, not run" {
    // PROTO 2, GLOBAL os.system, string, TUPLE1, REDUCE, STOP: the classic payload.
    const evil = "\x80\x02cos\nsystem\nX\x02\x00\x00\x00ls\x85R.";
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    try std.testing.expect(try run(arena.allocator(), evil) == .other);
}
