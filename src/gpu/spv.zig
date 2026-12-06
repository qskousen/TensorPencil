//! SPIR-V binary post-processing: the Zig backend's output patched into the
//! shape a strict Vulkan driver accepts, and the workgroup size the device picks
//! set at load time.

const std = @import("std");

const magic: u32 = 0x0723_0203;
const op_extension: u16 = 10;
const op_memory_model: u16 = 14;
const op_entry_point: u16 = 15;
const op_execution_mode: u16 = 16;
const op_capability: u16 = 17;
const mode_local_size: u32 = 17;
const cap_physical_storage_buffer: u32 = 5347;
const addressing_physical64: u32 = 5348;
const addressing_logical: u32 = 0;

pub const Error = error{ InvalidSpirv, EntryPointNotFound, OutOfMemory };

const op_name: u16 = 5;
const op_member_name: u16 = 6;
const op_function: u16 = 54;
const op_function_end: u16 = 56;
const op_function_call: u16 = 57;
const op_execution_mode_id: u16 = 331;

/// A copy of `spv` holding one entry point: its function and every function it reaches,
/// all module-scope declarations, and no debug names. A driver processes the whole
/// module it is handed for each pipeline, so one kernel then costs that kernel.
/// Decorations on removed functions go with them; nothing else may target an id
/// inside a removed function (Zig emits no such decoration; `forEntry`'s test checks).
/// Cutting many entries from one module: parse it once with `Cuts`.
pub fn forEntry(gpa: std.mem.Allocator, spv: []align(4) const u8, entry_name: []const u8) Error![]align(4) u8 {
    var cuts: Cuts = try .init(gpa, spv);
    defer cuts.deinit(gpa);
    return cuts.cut(gpa, entry_name);
}

/// One module parsed for `forEntry` cuts: each cut then reads only the pieces it keeps.
/// Borrows `spv`, which must outlive it; `cut` is safe to call from several threads.
pub const Cuts = struct {
    words: []const u32,
    /// The module in order, names dropped, with what each piece's presence depends on.
    pieces: []Piece,
    /// Each function's callees, as function indices: `callees[call_start[f]..call_start[f + 1]]`.
    call_start: []u32,
    callees: []u32,
    entries: std.StringHashMapUnmanaged(Entry),

    const Piece = struct {
        start: u32,
        end: u32,
        /// `always`, the entry point id an OpEntryPoint or OpExecutionMode names, or
        /// (as `func`) the index of the function a body or decoration belongs to.
        when: When,
        arg: u32 = 0,

        fn kept(p: Piece, entry_id: u32, reached: *const std.bit_set.Dynamic) bool {
            return switch (p.when) {
                .always => true,
                .entry => p.arg == entry_id,
                .func => reached.isSet(p.arg),
            };
        }
    };
    const When = enum { always, entry, func };
    const Entry = struct { id: u32, func: ?u32 };

    pub fn init(gpa: std.mem.Allocator, spv: []align(4) const u8) Error!Cuts {
        if (spv.len % 4 != 0 or spv.len < 20) return error.InvalidSpirv;
        const w = std.mem.bytesAsSlice(u32, spv);
        if (w[0] != magic) return error.InvalidSpirv;
        if (w.len > std.math.maxInt(u32)) return error.InvalidSpirv;

        // Pass 1: functions by id, calls, entry points.
        var fn_index: std.AutoHashMapUnmanaged(u32, u32) = .empty;
        defer fn_index.deinit(gpa);
        var calls: std.ArrayList([2]u32) = .empty; // caller index, callee id
        defer calls.deinit(gpa);
        var entry_ids: std.StringHashMapUnmanaged(u32) = .empty;
        defer entry_ids.deinit(gpa);
        var cur: ?u32 = null;
        var i: usize = 5;
        while (i < w.len) {
            const wc: usize = w[i] >> 16;
            const op: u16 = @truncate(w[i]);
            if (wc == 0 or i + wc > w.len) return error.InvalidSpirv;
            switch (op) {
                op_entry_point => {
                    if (wc < 3) return error.InvalidSpirv;
                    if (wc >= 4) try entry_ids.put(gpa, wordString(w[i + 3 .. i + wc]), w[i + 2]);
                },
                op_execution_mode, op_execution_mode_id, op_decorate => if (wc < 2) return error.InvalidSpirv,
                op_function => {
                    if (cur != null or wc < 3) return error.InvalidSpirv;
                    const gop = try fn_index.getOrPut(gpa, w[i + 2]);
                    if (gop.found_existing) return error.InvalidSpirv;
                    gop.value_ptr.* = fn_index.count() - 1;
                    cur = gop.value_ptr.*;
                },
                op_function_call => {
                    if (wc < 4) return error.InvalidSpirv;
                    try calls.append(gpa, .{ cur orelse return error.InvalidSpirv, w[i + 3] });
                },
                op_function_end => {
                    if (cur == null) return error.InvalidSpirv;
                    cur = null;
                },
                else => {},
            }
            i += wc;
        }
        if (cur != null) return error.InvalidSpirv;

        // Callees grouped by caller; a call to an id that is no function reaches nothing.
        const n_fns = fn_index.count();
        const call_start = try gpa.alloc(u32, n_fns + 1);
        errdefer gpa.free(call_start);
        @memset(call_start, 0);
        var n_callees: u32 = 0;
        for (calls.items) |c| if (fn_index.contains(c[1])) {
            call_start[c[0] + 1] += 1;
            n_callees += 1;
        };
        for (1..n_fns + 1) |f| call_start[f] += call_start[f - 1];
        const callees = try gpa.alloc(u32, n_callees);
        errdefer gpa.free(callees);
        const fill = try gpa.dupe(u32, call_start[0..n_fns]);
        defer gpa.free(fill);
        for (calls.items) |c| if (fn_index.get(c[1])) |callee| {
            callees[fill[c[0]]] = callee;
            fill[c[0]] += 1;
        };

        // Pass 2: the pieces, runs of unconditional instructions merged.
        var pieces: std.ArrayList(Piece) = .empty;
        errdefer pieces.deinit(gpa);
        i = 5;
        while (i < w.len) {
            const wc: usize = w[i] >> 16;
            const op: u16 = @truncate(w[i]);
            var end = i + wc;
            const p: ?Piece = switch (op) {
                op_name, op_member_name => null,
                op_entry_point => .{ .start = @intCast(i), .end = @intCast(end), .when = .entry, .arg = w[i + 2] },
                op_execution_mode, op_execution_mode_id => .{ .start = @intCast(i), .end = @intCast(end), .when = .entry, .arg = w[i + 1] },
                op_decorate => if (fn_index.get(w[i + 1])) |f|
                    .{ .start = @intCast(i), .end = @intCast(end), .when = .func, .arg = f }
                else
                    .{ .start = @intCast(i), .end = @intCast(end), .when = .always },
                op_function => body: {
                    while (@as(u16, @truncate(w[end])) != op_function_end) end += w[end] >> 16;
                    end += w[end] >> 16;
                    break :body .{ .start = @intCast(i), .end = @intCast(end), .when = .func, .arg = fn_index.get(w[i + 2]).? };
                },
                else => .{ .start = @intCast(i), .end = @intCast(end), .when = .always },
            };
            if (p) |piece| {
                const last = if (pieces.items.len > 0) &pieces.items[pieces.items.len - 1] else null;
                if (piece.when == .always and last != null and last.?.when == .always and last.?.end == piece.start) {
                    last.?.end = piece.end;
                } else try pieces.append(gpa, piece);
            }
            i = end;
        }

        var entries: std.StringHashMapUnmanaged(Entry) = .empty;
        errdefer entries.deinit(gpa);
        try entries.ensureTotalCapacity(gpa, entry_ids.count());
        var it = entry_ids.iterator();
        while (it.next()) |e| entries.putAssumeCapacity(e.key_ptr.*, .{ .id = e.value_ptr.*, .func = fn_index.get(e.value_ptr.*) });

        return .{
            .words = w,
            .pieces = try pieces.toOwnedSlice(gpa),
            .call_start = call_start,
            .callees = callees,
            .entries = entries,
        };
    }

    pub fn deinit(c: *Cuts, gpa: std.mem.Allocator) void {
        gpa.free(c.pieces);
        gpa.free(c.call_start);
        gpa.free(c.callees);
        c.entries.deinit(gpa);
    }

    /// The module holding only `entry_name`, as `forEntry` describes.
    pub fn cut(c: *const Cuts, gpa: std.mem.Allocator, entry_name: []const u8) Error![]align(4) u8 {
        const entry = c.entries.get(entry_name) orelse return error.EntryPointNotFound;
        var keep: std.bit_set.Dynamic = try .initEmpty(gpa, c.call_start.len - 1);
        defer keep.deinit(gpa);
        if (entry.func) |root| {
            var stack: std.ArrayList(u32) = .empty;
            defer stack.deinit(gpa);
            try stack.append(gpa, root);
            while (stack.pop()) |f| {
                if (keep.isSet(f)) continue;
                keep.set(f);
                try stack.appendSlice(gpa, c.callees[c.call_start[f]..c.call_start[f + 1]]);
            }
        }
        var n: usize = 5;
        for (c.pieces) |p| if (p.kept(entry.id, &keep)) {
            n += p.end - p.start;
        };
        const out = try gpa.alignedAlloc(u32, null, n);
        @memcpy(out[0..5], c.words[0..5]);
        var at: usize = 5;
        for (c.pieces) |p| if (p.kept(entry.id, &keep)) {
            @memcpy(out[at..][0 .. p.end - p.start], c.words[p.start..p.end]);
            at += p.end - p.start;
        };
        return std.mem.sliceAsBytes(out);
    }
};

/// The per-call cut `Cuts` replaced, kept to check it against byte for byte.
fn forEntryReference(gpa: std.mem.Allocator, spv: []align(4) const u8, entry_name: []const u8) Error![]align(4) u8 {
    if (spv.len % 4 != 0 or spv.len < 20) return error.InvalidSpirv;
    const w = std.mem.bytesAsSlice(u32, spv);
    if (w[0] != magic) return error.InvalidSpirv;

    // Each function's word range and the functions it calls.
    const Fn = struct { start: usize, end: usize };
    var fns: std.AutoHashMapUnmanaged(u32, Fn) = .empty;
    defer fns.deinit(gpa);
    var calls: std.ArrayList([2]u32) = .empty; // caller, callee
    defer calls.deinit(gpa);
    var entry: ?u32 = null;
    var cur: ?u32 = null;
    var i: usize = 5;
    while (i < w.len) {
        const wc: usize = w[i] >> 16;
        const op: u16 = @truncate(w[i]);
        if (wc == 0 or i + wc > w.len) return error.InvalidSpirv;
        switch (op) {
            op_entry_point => if (wc >= 4 and std.mem.eql(u8, wordString(w[i + 3 .. i + wc]), entry_name)) {
                entry = w[i + 2];
            },
            op_function => {
                cur = w[i + 2];
                try fns.put(gpa, w[i + 2], .{ .start = i, .end = 0 });
            },
            op_function_call => try calls.append(gpa, .{ cur orelse return error.InvalidSpirv, w[i + 3] }),
            op_function_end => {
                fns.getPtr(cur orelse return error.InvalidSpirv).?.end = i + wc;
                cur = null;
            },
            else => {},
        }
        i += wc;
    }
    const root = entry orelse return error.EntryPointNotFound;

    var keep: std.AutoHashMapUnmanaged(u32, void) = .empty;
    defer keep.deinit(gpa);
    var stack: std.ArrayList(u32) = .empty;
    defer stack.deinit(gpa);
    try stack.append(gpa, root);
    while (stack.pop()) |f| {
        if ((try keep.getOrPut(gpa, f)).found_existing) continue;
        for (calls.items) |c| if (c[0] == f) try stack.append(gpa, c[1]);
    }

    var out: std.ArrayList(u32) = .empty;
    errdefer out.deinit(gpa);
    try out.appendSlice(gpa, w[0..5]);
    i = 5;
    while (i < w.len) {
        const wc: usize = w[i] >> 16;
        const op: u16 = @truncate(w[i]);
        const insn = w[i .. i + wc];
        const drop = switch (op) {
            op_name, op_member_name => true,
            op_entry_point => insn[2] != root,
            op_execution_mode, op_execution_mode_id => insn[1] != root,
            op_decorate => fns.contains(insn[1]) and !keep.contains(insn[1]),
            op_function => {
                const f = fns.get(insn[2]).?;
                if (!keep.contains(insn[2])) {
                    i = f.end;
                    continue;
                }
                try out.appendSlice(gpa, w[f.start..f.end]);
                i = f.end;
                continue;
            },
            else => false,
        };
        if (!drop) try out.appendSlice(gpa, insn);
        i += wc;
    }
    const words = try out.toOwnedSlice(gpa);
    return std.mem.sliceAsBytes(words);
}

/// A literal string operand: bytes up to the first NUL.
fn wordString(ws: []const u32) []const u8 {
    const bytes = std.mem.sliceAsBytes(ws);
    return bytes[0 .. std.mem.findScalar(u8, bytes, 0) orelse bytes.len];
}

/// Return a copy of `spv` whose entry point `entry_name` has workgroup size
/// x y z: its `OpExecutionMode LocalSize` overwritten (the Zig backend emits one
/// from the calling convention), or inserted after the OpEntryPoint if it has none.
pub fn withLocalSize(gpa: std.mem.Allocator, spv: []const u8, entry_name: []const u8, x: u32, y: u32, z: u32) Error![]align(4) u8 {
    if (spv.len % 4 != 0 or spv.len < 20) return error.InvalidSpirv;
    const n_words = spv.len / 4;
    const word_at = struct {
        fn get(bytes: []const u8, i: usize) u32 {
            return std.mem.readInt(u32, bytes[i * 4 ..][0..4], .little);
        }
    }.get;
    if (word_at(spv, 0) != magic) return error.InvalidSpirv;

    // Find the OpEntryPoint with the requested name; record its id and the
    // word offset just past the instruction.
    var entry_id: ?u32 = null;
    var insert_at: usize = 0;
    var i: usize = 5;
    while (i < n_words) {
        const first = word_at(spv, i);
        const opcode: u16 = @truncate(first & 0xFFFF);
        const wc: usize = first >> 16;
        if (wc == 0 or i + wc > n_words) return error.InvalidSpirv;
        if (opcode == op_entry_point and wc >= 4) {
            // words: [op] execution_model entry_id name... interface_ids...
            const name_bytes = spv[(i + 3) * 4 .. (i + wc) * 4];
            const name_end = std.mem.findScalar(u8, name_bytes, 0) orelse name_bytes.len;
            if (std.mem.eql(u8, name_bytes[0..name_end], entry_name)) {
                entry_id = word_at(spv, i + 2);
                insert_at = i + wc;
                break;
            }
        }
        i += wc;
    }
    const id = entry_id orelse return error.EntryPointNotFound;

    // OpExecutionMode follows every OpEntryPoint in the layout the spec requires.
    while (i < n_words) {
        const first = word_at(spv, i);
        const opcode: u16 = @truncate(first & 0xFFFF);
        const wc: usize = first >> 16;
        if (wc == 0 or i + wc > n_words) return error.InvalidSpirv;
        if (opcode != op_entry_point and opcode != op_execution_mode and opcode != op_execution_mode_id) break;
        if (opcode == op_execution_mode and wc == 6 and word_at(spv, i + 1) == id and word_at(spv, i + 2) == mode_local_size) {
            const out = try gpa.alignedAlloc(u8, .of(u32), spv.len);
            @memcpy(out, spv);
            const size = [3]u32{ x, y, z };
            @memcpy(out[(i + 3) * 4 ..][0..12], std.mem.sliceAsBytes(&size));
            return out;
        }
        i += wc;
    }

    // OpExecutionMode has 6 words: header, entry, LocalSize, x, y, z.
    const out = try gpa.alignedAlloc(u8, .of(u32), spv.len + 6 * 4);
    @memcpy(out[0 .. insert_at * 4], spv[0 .. insert_at * 4]);
    var insn: [6]u32 = .{ (6 << 16) | @as(u32, op_execution_mode), id, mode_local_size, x, y, z };
    @memcpy(out[insert_at * 4 ..][0 .. 6 * 4], std.mem.sliceAsBytes(&insn));
    @memcpy(out[(insert_at + 6) * 4 ..], spv[insert_at * 4 ..]);
    return out;
}

/// Downgrade PhysicalStorageBuffer64 modules that never use physical
/// pointers to plain Logical addressing: drops the capability and extension
/// and rewrites OpMemoryModel. The Zig backend declares physical addressing
/// unconditionally, which at least one driver (NVIDIA 580) mishandles in
/// combination with workgroup storage.
pub fn withLogicalAddressing(gpa: std.mem.Allocator, spv: []const u8) Error![]align(4) u8 {
    if (spv.len % 4 != 0 or spv.len < 20) return error.InvalidSpirv;
    const n_words = spv.len / 4;
    var out: std.ArrayList(u32) = .empty;
    defer out.deinit(gpa);
    try out.ensureTotalCapacity(gpa, n_words);
    const in_words: []align(1) const u32 = std.mem.bytesAsSlice(u32, spv);
    if (in_words[0] != magic) return error.InvalidSpirv;
    for (in_words[0..5]) |w| try out.append(gpa, w);

    var i: usize = 5;
    while (i < n_words) {
        const first = in_words[i];
        const opcode: u16 = @truncate(first & 0xFFFF);
        const wc: usize = first >> 16;
        if (wc == 0 or i + wc > n_words) return error.InvalidSpirv;
        skip: {
            if (opcode == op_capability and in_words[i + 1] == cap_physical_storage_buffer) break :skip;
            if (opcode == op_extension) {
                const name = std.mem.sliceAsBytes(in_words[i + 1 .. i + wc]);
                if (std.mem.startsWith(u8, name, "SPV_KHR_physical_storage_buffer")) break :skip;
            }
            const at = out.items.len;
            for (in_words[i .. i + wc]) |w| try out.append(gpa, w);
            if (opcode == op_memory_model and out.items[at + 1] == addressing_physical64) {
                out.items[at + 1] = addressing_logical;
            }
        }
        i += wc;
    }
    const bytes = try gpa.alignedAlloc(u8, .of(u32), out.items.len * 4);
    @memcpy(bytes, std.mem.sliceAsBytes(out.items));
    return bytes;
}

const op_decorate: u16 = 71;
const op_type_pointer: u16 = 32;
const decoration_array_stride: u32 = 6;
const storage_class_workgroup: u32 = 4;

/// Remove ArrayStride decorations from types pointed to by Workgroup-class
/// pointers. The Zig backend decorates every array type, but Vulkan forbids
/// explicit-layout decorations on workgroup memory (NVIDIA hangs on them;
/// Mesa ignores them). Assumes those types are not shared with
/// explicit-layout storage classes, which holds for our kernels where
/// workgroup tiles have unique array lengths.
pub fn stripWorkgroupStrides(gpa: std.mem.Allocator, spv: []const u8) Error![]align(4) u8 {
    if (spv.len % 4 != 0 or spv.len < 20) return error.InvalidSpirv;
    const n_words = spv.len / 4;
    const in_words: []align(1) const u32 = std.mem.bytesAsSlice(u32, spv);
    if (in_words[0] != magic) return error.InvalidSpirv;

    // Pass 1: collect pointee types of Workgroup pointers.
    var wg_types: std.AutoHashMapUnmanaged(u32, void) = .empty;
    defer wg_types.deinit(gpa);
    var i: usize = 5;
    while (i < n_words) {
        const first = in_words[i];
        const opcode: u16 = @truncate(first & 0xFFFF);
        const wc: usize = first >> 16;
        if (wc == 0 or i + wc > n_words) return error.InvalidSpirv;
        if (opcode == op_type_pointer and wc >= 4 and in_words[i + 2] == storage_class_workgroup) {
            try wg_types.put(gpa, in_words[i + 3], {});
        }
        i += wc;
    }

    // Pass 2: copy, dropping ArrayStride decorations on those types.
    var out: std.ArrayList(u32) = .empty;
    defer out.deinit(gpa);
    try out.ensureTotalCapacity(gpa, n_words);
    for (in_words[0..5]) |w| try out.append(gpa, w);
    i = 5;
    while (i < n_words) {
        const first = in_words[i];
        const opcode: u16 = @truncate(first & 0xFFFF);
        const wc: usize = first >> 16;
        const drop = opcode == op_decorate and wc == 4 and
            in_words[i + 2] == decoration_array_stride and wg_types.contains(in_words[i + 1]);
        if (!drop) {
            for (in_words[i .. i + wc]) |w| try out.append(gpa, w);
        }
        i += wc;
    }
    const bytes = try gpa.alignedAlloc(u8, .of(u32), out.items.len * 4);
    @memcpy(bytes, std.mem.sliceAsBytes(out.items));
    return bytes;
}

const op_type_matrix: u16 = 24;
const op_type_runtime_array: u16 = 29;
const op_function_parameter: u16 = 55;
const op_load: u16 = 61;
const op_store: u16 = 62;
const op_access_chain: u16 = 65;
const op_in_bounds_access_chain: u16 = 66;
const op_ptr_access_chain: u16 = 67;
const op_in_bounds_ptr_access_chain: u16 = 70;
const op_copy_object: u16 = 83;
const op_select: u16 = 169;
const op_phi: u16 = 245;

/// What an access-chain walk needs: every type's operands, the 32-bit constants a
/// struct index names, the type of every pointer-valued id, and the pointer type
/// for each (storage class, pointee).
const TypeTable = struct {
    /// Word offset of each type instruction, by result id; 0 for a non-type.
    type_at: []u32,
    /// The low word of each OpConstant, by result id.
    constant: []?u32,
    /// The result type of each id that can be an access chain's base.
    value_type: []u32,
    /// Pointer type id by (storage class, pointee), and back.
    pointers: std.AutoHashMapUnmanaged([2]u32, u32) = .empty,
    pointee: std.AutoHashMapUnmanaged(u32, [2]u32) = .empty,

    fn deinit(t: *TypeTable, gpa: std.mem.Allocator) void {
        gpa.free(t.type_at);
        gpa.free(t.constant);
        gpa.free(t.value_type);
        t.pointers.deinit(gpa);
        t.pointee.deinit(gpa);
    }

    fn addPointer(t: *TypeTable, gpa: std.mem.Allocator, key: [2]u32, id: u32) Error!void {
        try t.pointers.put(gpa, key, id);
        try t.pointee.put(gpa, id, key);
    }

    /// The type `chain`'s indices reach from its base pointer, as (storage class,
    /// pointee), or null when it cannot tell (a struct indexed by a non-constant).
    fn reached(t: *const TypeTable, w: []align(1) const u32, chain: []align(1) const u32) ?[2]u32 {
        const op: u16 = @truncate(chain[0] & 0xffff);
        if (chain[3] >= t.value_type.len) return null;
        const base = t.pointee.get(t.value_type[chain[3]]) orelse return null;
        var cur = base[1];
        // A Ptr chain's first index steps over elements of the base pointer itself.
        const first: usize = if (op == op_ptr_access_chain or op == op_in_bounds_ptr_access_chain) 5 else 4;
        for (chain[first..]) |index| {
            if (cur >= t.type_at.len or index >= t.constant.len) return null;
            const ti = w[t.type_at[cur]..];
            switch (@as(u16, @truncate(ti[0] & 0xffff))) {
                op_type_array, op_type_runtime_array, op_type_vector, op_type_matrix => cur = ti[2],
                op_type_struct => {
                    const member = t.constant[index] orelse return null;
                    if (member + 2 >= ti[0] >> 16) return null;
                    cur = ti[2 + member];
                },
                else => return null,
            }
        }
        return .{ base[0], cur };
    }
};

fn typeTable(gpa: std.mem.Allocator, w: []align(1) const u32) Error!TypeTable {
    const bound = w[3];
    var t: TypeTable = .{
        .type_at = try gpa.alloc(u32, bound),
        .constant = try gpa.alloc(?u32, bound),
        .value_type = try gpa.alloc(u32, bound),
    };
    errdefer t.deinit(gpa);
    @memset(t.type_at, 0);
    @memset(t.constant, null);
    @memset(t.value_type, 0);
    var i: usize = 5;
    while (i < w.len) {
        const op: u16 = @truncate(w[i] & 0xffff);
        const wc: usize = w[i] >> 16;
        if (wc == 0 or i + wc > w.len) return error.InvalidSpirv;
        switch (op) {
            op_type_int, op_type_float, op_type_vector, op_type_matrix, op_type_array, op_type_runtime_array, op_type_struct, op_type_pointer => {
                if (w[i + 1] >= bound) return error.InvalidSpirv;
                t.type_at[w[i + 1]] = @intCast(i);
                if (op == op_type_pointer) try t.addPointer(gpa, .{ w[i + 2], w[i + 3] }, w[i + 1]);
            },
            op_constant => if (wc >= 4 and w[i + 2] < bound) {
                t.constant[w[i + 2]] = w[i + 3];
            },
            op_variable, op_function_parameter, op_load, op_copy_object, op_select, op_phi, op_access_chain, op_in_bounds_access_chain, op_ptr_access_chain, op_in_bounds_ptr_access_chain => if (wc >= 3 and w[i + 2] < bound) {
                t.value_type[w[i + 2]] = w[i + 1];
            },
            else => {},
        }
        i += wc;
    }
    return t;
}

fn isAccessChain(op: u16) bool {
    return op == op_access_chain or op == op_in_bounds_access_chain or op == op_ptr_access_chain or op == op_in_bounds_ptr_access_chain;
}

const op_member_decorate: u16 = 72;
const decoration_block: u32 = 2;

/// The structs holding a runtime array, and whether each is decorated Block (or
/// BufferBlock), which Vulkan requires of every one.
fn runtimeArrayStructs(gpa: std.mem.Allocator, w: []align(1) const u32) Error!std.AutoArrayHashMapUnmanaged(u32, bool) {
    var arrays: std.AutoHashMapUnmanaged(u32, void) = .empty;
    defer arrays.deinit(gpa);
    var structs: std.AutoArrayHashMapUnmanaged(u32, bool) = .empty;
    errdefer structs.deinit(gpa);
    var i: usize = 5;
    while (i < w.len) {
        const op: u16 = @truncate(w[i] & 0xffff);
        const wc: usize = w[i] >> 16;
        if (wc == 0 or i + wc > w.len) return error.InvalidSpirv;
        const a = w[i .. i + wc];
        switch (op) {
            op_type_runtime_array => if (wc >= 3) try arrays.put(gpa, a[1], {}),
            op_type_struct => for (a[2..]) |m| {
                if (arrays.contains(m)) try structs.put(gpa, a[1], false);
            },
            else => {},
        }
        i += wc;
    }
    // Decorations come before the types, so a second walk marks them.
    i = 5;
    while (i < w.len) {
        const wc: usize = w[i] >> 16;
        // BufferBlock is 3.
        if (@as(u16, @truncate(w[i])) == op_decorate and wc == 3 and (w[i + 2] == decoration_block or w[i + 2] == 3)) {
            if (structs.getPtr(w[i + 1])) |blocked| blocked.* = true;
        }
        i += wc;
    }
    return structs;
}

/// Remove the struct types holding a runtime array that nothing uses and that lack
/// Block, with their unused pointer types. Zig 0.17's backend declares a buffer's
/// struct type several times and decorates Block only the one its variable points
/// to; Vulkan rejects a runtime array in any struct without it. A Block-less struct
/// something still uses is left for `typeErrors` to count.
pub fn dropUnusedRuntimeArrayStructs(gpa: std.mem.Allocator, spv: []const u8) Error![]align(4) u8 {
    if (spv.len % 4 != 0 or spv.len < 20) return error.InvalidSpirv;
    const w: []align(1) const u32 = std.mem.bytesAsSlice(u32, spv);
    if (w[0] != magic) return error.InvalidSpirv;
    var structs = try runtimeArrayStructs(gpa, w);
    defer structs.deinit(gpa);

    // Uses of each type, read only where an operand can name one, so no literal is
    // mistaken for an id: a type's operand types, and an instruction's result type.
    const uses = try gpa.alloc(u32, w[3]);
    defer gpa.free(uses);
    @memset(uses, 0);
    var pointee: std.AutoHashMapUnmanaged(u32, u32) = .empty; // pointer type -> struct
    defer pointee.deinit(gpa);
    var i: usize = 5;
    while (i < w.len) {
        const op: u16 = @truncate(w[i] & 0xffff);
        const wc: usize = w[i] >> 16;
        const a = w[i .. i + wc];
        const types: [2]usize = switch (op) {
            // Debug, annotation and mode-setting instructions, and the scalar and
            // opaque types, name no type.
            2...8, 10, 11, 14...22, 26, 31, op_decorate, op_member_decorate, 317, 330, op_execution_mode_id => .{ 0, 0 },
            op_type_vector, op_type_matrix, 25, 27, op_type_runtime_array => .{ 2, 3 }, // 25 Image, 27 SampledImage
            op_type_array => .{ 2, 3 }, // the length is a constant
            op_type_struct, 33 => .{ 2, wc }, // 33 Function
            op_type_pointer => .{ 3, 4 },
            op_function => blk: {
                if (wc >= 5 and a[4] < uses.len) uses[a[4]] += 1;
                break :blk .{ 1, 2 };
            },
            else => .{ 1, 2 },
        };
        for (a[@min(types[0], wc)..@min(types[1], wc)]) |id| if (id < uses.len) {
            uses[id] += 1;
        };
        if (op == op_type_pointer and wc == 4 and structs.contains(a[3])) try pointee.put(gpa, a[1], a[3]);
        i += wc;
    }

    var dead: std.AutoHashMapUnmanaged(u32, void) = .empty;
    defer dead.deinit(gpa);
    for (structs.keys(), structs.values()) |id, blocked| {
        if (blocked) continue;
        // Dead when its only uses are pointer types that are themselves unused.
        var pointers: u32 = 0;
        var unused = true;
        var it = pointee.iterator();
        while (it.next()) |e| if (e.value_ptr.* == id) {
            pointers += 1;
            if (uses[e.key_ptr.*] != 0) unused = false;
        };
        if (!unused or uses[id] != pointers) continue;
        try dead.put(gpa, id, {});
        it = pointee.iterator();
        while (it.next()) |e| if (e.value_ptr.* == id) try dead.put(gpa, e.key_ptr.*, {});
    }

    var out: std.ArrayList(u32) = .empty;
    defer out.deinit(gpa);
    try out.ensureTotalCapacity(gpa, w.len);
    for (w[0..5]) |x| out.appendAssumeCapacity(x);
    i = 5;
    while (i < w.len) {
        const op: u16 = @truncate(w[i] & 0xffff);
        const wc: usize = w[i] >> 16;
        const drop = switch (op) {
            op_name, op_member_name, op_decorate, op_member_decorate, op_type_struct, op_type_pointer => wc >= 2 and dead.contains(w[i + 1]),
            else => false,
        };
        if (!drop) for (w[i .. i + wc]) |x| out.appendAssumeCapacity(x);
        i += wc;
    }
    const bytes = try gpa.alignedAlloc(u8, .of(u32), out.items.len * 4);
    @memcpy(bytes, std.mem.sliceAsBytes(out.items));
    return bytes;
}

/// Access chains whose result type is not the pointer their indices reach (Zig
/// 0.17's backend emits a pointer to the ARRAY for a fixed array indexed by a
/// comptime-known value), integer divisions and stores whose operands are not of
/// the type they must be (signedness included, which SPIR-V requires of these and
/// of no add or multiply; the backend's signed-to-unsigned `@intCast` emits no
/// conversion), and structs holding a runtime array without Block.
pub const TypeErrors = struct { access_chains: usize = 0, divisions: usize = 0, stores: usize = 0, runtime_array_structs: usize = 0 };

pub fn typeErrors(gpa: std.mem.Allocator, spv: []align(4) const u8) Error!TypeErrors {
    const w: []const u32 = std.mem.bytesAsSlice(u32, spv);
    if (w.len < 5 or w[0] != magic) return error.InvalidSpirv;
    var t = try typeTable(gpa, w);
    defer t.deinit(gpa);
    // Every id's result type, for the division operands.
    const ty = try gpa.alloc(u32, w[3]);
    defer gpa.free(ty);
    @memset(ty, 0);
    var errs: TypeErrors = .{};
    var i: usize = 5;
    while (i < w.len) {
        const op: u16 = @truncate(w[i] & 0xffff);
        const wc: usize = w[i] >> 16;
        if (wc == 0 or i + wc > w.len) return error.InvalidSpirv;
        // Ops with a result type put it first and the result id second; these
        // are the ones an integer operand can come from.
        switch (op) {
            op_constant, op_load, 81, 83, 109...124, 126...200, op_phi, 333...366 => if (wc >= 3 and w[i + 2] < ty.len) {
                ty[w[i + 2]] = w[i + 1];
            },
            else => {},
        }
        if (isAccessChain(op) and wc >= 4) if (t.reached(w, w[i .. i + wc])) |want| {
            if (t.pointers.get(want) != w[i + 1]) errs.access_chains += 1;
        };
        switch (op) {
            134, 135, 137, 138, 139 => if (wc == 5) { // UDiv, SDiv, UMod, SRem, SMod
                for (w[i + 3 .. i + 5]) |operand| {
                    if (operand < ty.len and ty[operand] != 0 and ty[operand] != w[i + 1]) {
                        errs.divisions += 1;
                        break;
                    }
                }
            },
            op_store => if (wc >= 3 and w[i + 1] < ty.len and w[i + 2] < ty.len) {
                const object = ty[w[i + 2]];
                if (t.pointee.get(t.value_type[w[i + 1]])) |target| {
                    if (object != 0 and target[1] != object) errs.stores += 1;
                }
            },
            else => {},
        }
        i += wc;
    }
    var structs = try runtimeArrayStructs(gpa, w);
    defer structs.deinit(gpa);
    for (structs.values()) |blocked| errs.runtime_array_structs += @intFromBool(!blocked);
    return errs;
}

const decoration_no_contraction: u32 = 42;

/// Float arithmetic whose result a driver may otherwise contract into an FMA.
fn contractible(opcode: u16) bool {
    return switch (opcode) {
        127, 129, 131, 133, 136, 142 => true, // FNegate, FAdd, FSub, FMul, FDiv, VectorTimesScalar
        else => false,
    };
}

/// Every float add, subtract, multiply, divide and negate decorated `NoContraction`, so
/// the driver forms no FMA: two kernels summing in the same order then round the same,
/// whatever shape each compiles to. The decorations go before the first type.
pub fn withNoContraction(gpa: std.mem.Allocator, spv: []const u8) Error![]align(4) u8 {
    if (spv.len % 4 != 0 or spv.len < 20) return error.InvalidSpirv;
    const n_words = spv.len / 4;
    const in_words: []align(1) const u32 = std.mem.bytesAsSlice(u32, spv);
    if (in_words[0] != magic) return error.InvalidSpirv;

    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(gpa);
    var insert_at: ?usize = null;
    var i: usize = 5;
    while (i < n_words) {
        const first = in_words[i];
        const opcode: u16 = @truncate(first & 0xFFFF);
        const wc: usize = first >> 16;
        if (wc == 0 or i + wc > n_words) return error.InvalidSpirv;
        if (insert_at == null and !preamble(opcode)) insert_at = i;
        // Result type, then result id.
        if (contractible(opcode) and wc >= 3) try ids.append(gpa, in_words[i + 2]);
        i += wc;
    }
    const at = insert_at orelse return error.InvalidSpirv;

    var out: std.ArrayList(u32) = .empty;
    defer out.deinit(gpa);
    try out.ensureTotalCapacity(gpa, n_words + ids.items.len * 3);
    for (in_words[0..at]) |w| try out.append(gpa, w);
    for (ids.items) |id| try out.appendSlice(gpa, &.{ (3 << 16) | @as(u32, op_decorate), id, decoration_no_contraction });
    for (in_words[at..]) |w| try out.append(gpa, w);
    const bytes = try gpa.alignedAlloc(u8, .of(u32), out.items.len * 4);
    @memcpy(bytes, std.mem.sliceAsBytes(out.items));
    return bytes;
}

/// The module sections before the first type: capabilities, extensions, imports, the
/// memory model, entry points and execution modes, debug names and annotations.
fn preamble(opcode: u16) bool {
    return switch (opcode) {
        2...8, 10, 11, 14...17, 71...75, 330, 331, 332, 5632, 5633 => true,
        else => false,
    };
}

// SPIR-V capability numbers the Zig backend won't declare for raw inline-asm
// ops, injected here per-module.
pub const cap_dot_product: u32 = 6019; // DotProduct (OpSDot)
pub const cap_dot_product_input_4x8_packed: u32 = 6018; // DotProductInput4x8BitPacked
pub const cap_group_nonuniform: u32 = 61; // GroupNonUniform (subgroup ops base)
pub const cap_group_nonuniform_arithmetic: u32 = 63; // GroupNonUniformArithmetic (Reduce)
pub const cap_group_nonuniform_shuffle: u32 = 65; // GroupNonUniformShuffle (butterfly)
pub const cap_storage_buffer_16bit: u32 = 4433; // StorageBuffer16BitAccess (native u16 loads)

/// Inject `caps` (OpCapability) + optional `ext` (OpExtension) into a module so
/// it can use ops the Zig backend emits via inline asm but never declares
/// (OpSDot, OpGroupNonUniform*, ...). New capability words lead the capability
/// block; the extension follows it, the order SPIR-V requires (all
/// capabilities, then extensions, then the rest). Applied per-module so the
/// shared kernels stay valid on devices lacking the capability.
pub fn withCapabilities(gpa: std.mem.Allocator, spv: []const u8, caps: []const u32, ext: ?[]const u8) Error![]align(4) u8 {
    if (spv.len % 4 != 0 or spv.len < 20) return error.InvalidSpirv;
    const n_words = spv.len / 4;
    const in_words: []align(1) const u32 = std.mem.bytesAsSlice(u32, spv);
    if (in_words[0] != magic) return error.InvalidSpirv;

    var out: std.ArrayList(u32) = .empty;
    defer out.deinit(gpa);
    try out.ensureTotalCapacity(gpa, n_words + 2 * caps.len + 8);
    for (in_words[0..5]) |w| try out.append(gpa, w);

    // Leading OpCapability instructions (2 words each).
    for (caps) |cap| {
        try out.append(gpa, (2 << 16) | @as(u32, op_capability));
        try out.append(gpa, cap);
    }

    // Optional OpExtension, inserted once the capability block ends.
    var ext_words: [16]u32 = @splat(0);
    var ext_n: u32 = 0;
    if (ext) |e| {
        std.debug.assert(e.len < ext_words.len * 4);
        @memcpy(std.mem.sliceAsBytes(ext_words[0..])[0..e.len], e);
        ext_n = @intCast((e.len + 4) / 4); // + null terminator, rounded up to words
    }
    var i: usize = 5;
    var inserted_ext = ext == null;
    while (i < n_words) {
        const first = in_words[i];
        const opcode: u16 = @truncate(first & 0xFFFF);
        const wc: usize = first >> 16;
        if (wc == 0 or i + wc > n_words) return error.InvalidSpirv;
        if (!inserted_ext and opcode != op_capability) {
            try out.append(gpa, ((ext_n + 1) << 16) | @as(u32, op_extension));
            for (ext_words[0..ext_n]) |w| try out.append(gpa, w);
            inserted_ext = true;
        }
        for (in_words[i .. i + wc]) |w| try out.append(gpa, w);
        i += wc;
    }
    const bytes = try gpa.alignedAlloc(u8, .of(u32), out.items.len * 4);
    @memcpy(bytes, std.mem.sliceAsBytes(out.items));
    return bytes;
}

const op_type_int: u16 = 21;
const op_type_float: u16 = 22;
const op_type_vector: u16 = 23;
const op_type_array: u16 = 28;
const op_type_struct: u16 = 30;
const op_constant: u16 = 43;
const op_variable: u16 = 59;
const cap_float16: u32 = 9;
const cap_rounding_mode_rte: u32 = 4467;
const mode_rounding_mode_rte: u32 = 4462;
const cap_denorm_preserve: u32 = 4464;
const mode_denorm_preserve: u32 = 4459;

/// The float controls `withFloatModes` asks of every entry point.
pub const FloatModes = struct {
    /// `RoundingModeRTE 16`: SPIR-V leaves an undecorated f16 result's rounding to the
    /// driver, and some truncate.
    rte16: bool = false,
    /// `DenormPreserve 16`: gradual underflow, which some drivers only give when asked.
    denorm16: bool = false,
    /// `DenormPreserve 32`, for a device whose float controls cannot differ per width.
    denorm32: bool = false,

    fn any(m: FloatModes) bool {
        return m.rte16 or m.denorm16 or m.denorm32;
    }
};

/// A copy of `spv` with each mode in `modes` on every entry point, its capability and
/// SPV_KHR_float_controls declared. A module that declares no Float16 comes back
/// unchanged, as do `modes` the device does not report.
pub fn withFloatModes(gpa: std.mem.Allocator, spv: []const u8, modes: FloatModes) Error![]align(4) u8 {
    if (spv.len % 4 != 0 or spv.len < 20) return error.InvalidSpirv;
    const w: []align(1) const u32 = std.mem.bytesAsSlice(u32, spv);
    if (w[0] != magic) return error.InvalidSpirv;
    var has_f16 = false;
    var have = [2]bool{ false, false };
    var entries: std.ArrayList(u32) = .empty;
    defer entries.deinit(gpa);
    var after_entries: usize = 0;
    var i: usize = 5;
    while (i < w.len) {
        const wc: usize = w[i] >> 16;
        const op: u16 = @truncate(w[i]);
        if (wc == 0 or i + wc > w.len) return error.InvalidSpirv;
        if (op == op_capability and wc == 2) {
            if (w[i + 1] == cap_float16) has_f16 = true;
            if (w[i + 1] == cap_rounding_mode_rte) have[0] = true;
            if (w[i + 1] == cap_denorm_preserve) have[1] = true;
        }
        if (op == op_entry_point and wc >= 4) {
            try entries.append(gpa, w[i + 2]);
            after_entries = i + wc;
        }
        i += wc;
    }
    if (!has_f16 or entries.items.len == 0 or !modes.any()) {
        const copy = try gpa.alignedAlloc(u8, .of(u32), spv.len);
        @memcpy(copy, spv);
        return copy;
    }
    var insns: [3][2]u32 = undefined;
    var n_modes: usize = 0;
    var caps: [2]u32 = undefined;
    var n_caps: usize = 0;
    if (modes.rte16) {
        insns[n_modes] = .{ mode_rounding_mode_rte, 16 };
        n_modes += 1;
        if (!have[0]) {
            caps[n_caps] = cap_rounding_mode_rte;
            n_caps += 1;
        }
    }
    for ([2]bool{ modes.denorm16, modes.denorm32 }, [2]u32{ 16, 32 }) |on, width| if (on) {
        insns[n_modes] = .{ mode_denorm_preserve, width };
        n_modes += 1;
    };
    if ((modes.denorm16 or modes.denorm32) and !have[1]) {
        caps[n_caps] = cap_denorm_preserve;
        n_caps += 1;
    }
    // Execution modes follow the last entry point; the capabilities shift that offset.
    const capped = if (n_caps == 0) blk: {
        const copy = try gpa.alignedAlloc(u8, .of(u32), spv.len);
        @memcpy(copy, spv);
        break :blk copy;
    } else try withCapabilities(gpa, spv, caps[0..n_caps], "SPV_KHR_float_controls");
    defer gpa.free(capped);
    const shift = (capped.len - spv.len) / 4;
    const at = (after_entries + shift) * 4;
    const added = entries.items.len * n_modes * 16;
    const out = try gpa.alignedAlloc(u8, .of(u32), capped.len + added);
    @memcpy(out[0..at], capped[0..at]);
    var o = at;
    for (entries.items) |id| for (insns[0..n_modes]) |m| {
        const insn = [4]u32{ (4 << 16) | @as(u32, op_execution_mode), id, m[0], m[1] };
        @memcpy(out[o..][0..16], std.mem.sliceAsBytes(&insn));
        o += 16;
    };
    @memcpy(out[at + added ..], capped[at..]);
    return out;
}

/// The byte size of every sized type in a module, from one pass over its declarations.
/// Members are summed without padding, which is exact for the flat arrays kernels
/// declare.
const Types = struct {
    size: std.AutoHashMapUnmanaged(u32, u64) = .empty,
    constant: std.AutoHashMapUnmanaged(u32, u32) = .empty,
    /// The largest OpTypeArray, in bytes.
    largest_array: u64 = 0,

    fn deinit(t: *Types, gpa: std.mem.Allocator) void {
        t.size.deinit(gpa);
        t.constant.deinit(gpa);
    }

    /// Records instruction `a` if it declares a type or a constant.
    fn add(t: *Types, gpa: std.mem.Allocator, op: u16, a: []align(1) const u32) Error!void {
        switch (op) {
            op_type_int, op_type_float => if (a.len >= 3) try t.size.put(gpa, a[1], a[2] / 8),
            op_type_vector => if (a.len >= 4) try t.size.put(gpa, a[1], (t.size.get(a[2]) orelse 0) * a[3]),
            op_type_array => if (a.len >= 4) {
                const bytes = (t.size.get(a[2]) orelse 0) * (t.constant.get(a[3]) orelse 0);
                try t.size.put(gpa, a[1], bytes);
                t.largest_array = @max(t.largest_array, bytes);
            },
            op_type_struct => if (a.len >= 2) {
                var sum: u64 = 0;
                for (a[2..]) |m| sum += t.size.get(m) orelse 0;
                try t.size.put(gpa, a[1], sum);
            },
            op_constant => if (a.len >= 4) try t.constant.put(gpa, a[2], a[3]),
            else => {},
        }
    }
};

/// The largest fixed-size array `spv` declares, in bytes. One of 4 GiB or more wraps a
/// 32-bit size to zero, and at least one driver then reads every element as element
/// 0: an array over a whole buffer is declared runtime-sized instead.
pub fn largestArrayBytes(gpa: std.mem.Allocator, spv: []const u8) Error!u64 {
    if (spv.len % 4 != 0 or spv.len < 20) return error.InvalidSpirv;
    const w: []align(1) const u32 = std.mem.bytesAsSlice(u32, spv);
    if (w[0] != magic) return error.InvalidSpirv;
    var types: Types = .{};
    defer types.deinit(gpa);
    var i: usize = 5;
    while (i < w.len) {
        const wc: usize = w[i] >> 16;
        if (wc == 0 or i + wc > w.len) return error.InvalidSpirv;
        try types.add(gpa, @truncate(w[i]), w[i .. i + wc]);
        i += wc;
    }
    return types.largest_array;
}

/// The most workgroup (shared) memory any one entry point of `spv` declares, in
/// bytes, to hold against `maxComputeSharedMemorySize`. From SPIR-V 1.4 an entry
/// point lists every global it uses, so each is counted alone; before that the whole
/// module's workgroup variables are charged to every entry.
pub fn workgroupBytes(gpa: std.mem.Allocator, spv: []const u8) Error!u64 {
    if (spv.len % 4 != 0 or spv.len < 20) return error.InvalidSpirv;
    const w: []align(1) const u32 = std.mem.bytesAsSlice(u32, spv);
    if (w[0] != magic) return error.InvalidSpirv;
    const per_entry = w[1] >= 0x0001_0400;
    var types: Types = .{};
    defer types.deinit(gpa);
    var pointee: std.AutoHashMapUnmanaged(u32, u32) = .empty; // workgroup pointer -> type
    defer pointee.deinit(gpa);
    var var_bytes: std.AutoHashMapUnmanaged(u32, u64) = .empty; // workgroup variable -> bytes
    defer var_bytes.deinit(gpa);
    var interfaces: std.ArrayList([]align(1) const u32) = .empty;
    defer interfaces.deinit(gpa);
    var i: usize = 5;
    while (i < w.len) {
        const wc: usize = w[i] >> 16;
        const op: u16 = @truncate(w[i]);
        if (wc == 0 or i + wc > w.len) return error.InvalidSpirv;
        const a = w[i .. i + wc];
        try types.add(gpa, op, a);
        switch (op) {
            op_entry_point => if (wc >= 4) {
                var n: usize = 3;
                while (n < wc) : (n += 1) if (std.mem.findScalar(u8, std.mem.asBytes(&a[n]), 0) != null) break;
                try interfaces.append(gpa, a[@min(n + 1, wc)..]);
            },
            op_type_pointer => if (wc >= 4 and a[2] == storage_class_workgroup) try pointee.put(gpa, a[1], a[3]),
            op_variable => if (wc >= 4 and a[3] == storage_class_workgroup) {
                const t = pointee.get(a[1]) orelse return error.InvalidSpirv;
                try var_bytes.put(gpa, a[2], types.size.get(t) orelse 0);
            },
            else => {},
        }
        i += wc;
    }
    var all: u64 = 0;
    var it = var_bytes.valueIterator();
    while (it.next()) |b| all += b.*;
    if (!per_entry) return all;
    var worst: u64 = 0;
    for (interfaces.items) |ids| {
        var sum: u64 = 0;
        for (ids) |id| sum += var_bytes.get(id) orelse 0;
        worst = @max(worst, sum);
    }
    return worst;
}

test "patches local size after entry point" {
    const gpa = std.testing.allocator;
    // Minimal synthetic module: header + OpEntryPoint(GLCompute, id 7, "k").
    var module: std.ArrayList(u8) = .empty;
    defer module.deinit(gpa);
    const header = [_]u32{ magic, 0x10000, 0, 10, 0 };
    for (header) |w| try module.appendSlice(gpa, &std.mem.toBytes(w));
    // name "k\0\0\0" = 1 word; wc = 3 fixed + 1 name word = 4... entry point: [op|wc, model, id, name]
    const ep = [_]u32{ (4 << 16) | @as(u32, op_entry_point), 5, 7, std.mem.bytesToValue(u32, "k\x00\x00\x00") };
    for (ep) |w| try module.appendSlice(gpa, &std.mem.toBytes(w));

    const patched = try withLocalSize(gpa, module.items, "k", 64, 2, 1);
    defer gpa.free(patched);
    try std.testing.expectEqual(module.items.len + 24, patched.len);
    const words = std.mem.bytesAsSlice(u32, patched);
    try std.testing.expectEqual((6 << 16) | @as(u32, op_execution_mode), words[9]);
    try std.testing.expectEqual(@as(u32, 7), words[10]); // entry id
    try std.testing.expectEqual(mode_local_size, words[11]);
    try std.testing.expectEqual(@as(u32, 64), words[12]);
    try std.testing.expectEqual(@as(u32, 2), words[13]);

    try std.testing.expectError(error.EntryPointNotFound, withLocalSize(gpa, module.items, "other", 1, 1, 1));

    // A module that already declares a size has it overwritten, not duplicated.
    const resized = try withLocalSize(gpa, patched, "k", 32, 4, 1);
    defer gpa.free(resized);
    try std.testing.expectEqual(patched.len, resized.len);
    const rw = std.mem.bytesAsSlice(u32, resized);
    try std.testing.expectEqualSlices(u32, &.{ 32, 4, 1 }, rw[12..15]);
}

test "typeErrors counts a chain into an array element typed as the array" {
    const gpa = std.testing.allocator;
    const sb: u32 = 12; // StorageBuffer
    const words = [_]u32{
        magic,                               0x10400,                               0,                                     20,                                0,
        (3 << 16) | @as(u32, op_type_float), 1,                                     32,                                    (4 << 16) | @as(u32, op_type_int), 2,
        32,                                  0,                                     (4 << 16) | @as(u32, op_constant),     2,                                 3,
        4,                                   (4 << 16) | @as(u32, op_constant),     2,                                     4,                                 0,
        (4 << 16) | @as(u32, op_type_array), 5,                                     1,                                     3,                                 (3 << 16) | @as(u32, op_type_struct),
        6,                                   5,                                     (4 << 16) | @as(u32, op_type_pointer), 7,                                 sb,
        6,                                   (4 << 16) | @as(u32, op_type_pointer), 8,                                     sb,                                5,
        (4 << 16) | @as(u32, op_variable),   7,                                     9,                                     sb,
        (2 << 16) | 19, // OpTypeVoid
        10,
        (3 << 16) | 33, // OpTypeFunction
        11,
        10,
        (5 << 16) | @as(u32, op_function),
        10,
        12,
        0,
        11,
        (2 << 16) | 248, // OpLabel
        13,
        // The struct's array: right.
        (5 << 16) | @as(u32, op_in_bounds_access_chain),
        8,
        14,
        9,
        4,
        // Element 0 of it, typed as the array again: wrong.
        (5 << 16) | @as(u32, op_in_bounds_access_chain),
        8,
        15,
        14,
        4,
        (1 << 16) | 253, // OpReturn
        (1 << 16) | @as(u32, op_function_end),
    };
    const bytes = std.mem.sliceAsBytes(&words);
    try std.testing.expectEqual(TypeErrors{ .access_chains = 1 }, try typeErrors(gpa, @alignCast(bytes)));
}

test "dropUnusedRuntimeArrayStructs removes the Block-less copies nothing uses, and keeps a used one" {
    const gpa = std.testing.allocator;
    const sasm = @import("spirv_asm.zig");
    // What the backend emits for one buffer, plus a Block-less struct a variable uses.
    const code = try sasm.assemble(gpa, sasm.version_1_4,
        \\OpCapability Shader
        \\OpMemoryModel Logical GLSL450
        \\OpName %named "abi.Buffer(f32)"
        \\OpMemberName %named 0 "data"
        \\OpDecorate %arr ArrayStride 4
        \\OpMemberDecorate %offset 0 Offset 0
        \\OpDecorate %blk Block
        \\OpMemberDecorate %blk 0 Offset 0
        \\OpMemberDecorate %used 0 Offset 0
        \\%f32 = OpTypeFloat 32
        \\%arr = OpTypeRuntimeArray %f32
        \\%offset = OpTypeStruct %arr
        \\%p_offset = OpTypePointer StorageBuffer %offset
        \\%named = OpTypeStruct %arr
        \\%p_named = OpTypePointer StorageBuffer %named
        \\%used = OpTypeStruct %arr
        \\%p_used = OpTypePointer StorageBuffer %used
        \\%blk = OpTypeStruct %arr
        \\%p_blk = OpTypePointer StorageBuffer %blk
        \\%buf = OpVariable %p_blk StorageBuffer
        \\%other = OpVariable %p_used StorageBuffer
    );
    defer gpa.free(code);
    try std.testing.expectEqual(TypeErrors{ .runtime_array_structs = 3 }, try typeErrors(gpa, code));
    const out = try dropUnusedRuntimeArrayStructs(gpa, code);
    defer gpa.free(out);
    try std.testing.expectEqual(TypeErrors{ .runtime_array_structs = 1 }, try typeErrors(gpa, out));
    // Gone: two structs, their two pointers, the name, the member name and the Offset.
    var counts: [2]usize = .{ 0, 0 }; // OpName, OpMemberDecorate
    const w = std.mem.bytesAsSlice(u32, out);
    var i: usize = 5;
    while (i < w.len) : (i += w[i] >> 16) switch (@as(u16, @truncate(w[i]))) {
        op_name => counts[0] += 1,
        op_member_decorate => counts[1] += 1,
        else => {},
    };
    try std.testing.expectEqual([2]usize{ 0, 2 }, counts);
    const removed_words = 2 * (3 + 4) + 6 + 5 + 5; // two structs and pointers, the name, member name and Offset
    try std.testing.expectEqual(code.len - removed_words * 4, out.len);
}

test "forEntry cuts each dual entry point to a module that resolves" {
    const gpa = std.testing.allocator;
    const raw = @embedFile("dual_spv");
    const full = try gpa.alignedAlloc(u8, .of(u32), raw.len);
    defer gpa.free(full);
    @memcpy(full, raw);
    const fw = std.mem.bytesAsSlice(u32, full);
    var names: std.ArrayList([]const u8) = .empty;
    defer names.deinit(gpa);
    var i: usize = 5;
    while (i < fw.len) : (i += fw[i] >> 16) {
        if (@as(u16, @truncate(fw[i])) == op_entry_point) try names.append(gpa, wordString(fw[i + 3 .. i + (fw[i] >> 16)]));
    }
    try std.testing.expect(names.items.len > 100);
    var cuts: Cuts = try .init(gpa, full);
    defer cuts.deinit(gpa);
    for (names.items) |name| {
        const one = try cuts.cut(gpa, name);
        defer gpa.free(one);
        errdefer std.debug.print("forEntry({s})\n", .{name});
        try std.testing.expect(one.len < full.len);
        const w = std.mem.bytesAsSlice(u32, one);
        // Every id a call or a decoration names is still defined here.
        var defined: std.AutoHashMapUnmanaged(u32, void) = .empty;
        defer defined.deinit(gpa);
        var entries: usize = 0;
        i = 5;
        while (i < w.len) : (i += w[i] >> 16) {
            const op: u16 = @truncate(w[i]);
            const wc = w[i] >> 16;
            if (op == op_entry_point) entries += 1;
            // Result ids: a type's is word 1, a typed result's word 2.
            if (op >= 19 and op <= 39) try defined.put(gpa, w[i + 1], {});
            if ((op >= 41 and op <= 46) or op == 54 or op == 59 or op == 55) try defined.put(gpa, w[i + 2], {});
            _ = wc;
        }
        try std.testing.expectEqual(@as(usize, 1), entries);
        i = 5;
        while (i < w.len) : (i += w[i] >> 16) {
            const op: u16 = @truncate(w[i]);
            if (op == op_function_call) try std.testing.expect(defined.contains(w[i + 3]));
            if (op == op_decorate) try std.testing.expect(defined.contains(w[i + 1]));
        }
    }
    try std.testing.expectError(error.EntryPointNotFound, forEntry(gpa, full, "no_such_kernel"));
}

test "Cuts cuts every entry of every kernel module byte for byte as the per-call cut does" {
    const gpa = std.testing.allocator;
    const modules = [_][]const u8{ @embedFile("eltwise_spv"), @embedFile("dual_spv"), @embedFile("matmul_f8_spv"), @embedFile("matmul_f32_spv"), @embedFile("transpose_spv"), @embedFile("attn_batched_spv") };
    var total: usize = 0;
    for (modules) |raw| {
        const full = try gpa.alignedAlloc(u8, .of(u32), raw.len);
        defer gpa.free(full);
        @memcpy(full, raw);
        var cuts: Cuts = try .init(gpa, full);
        defer cuts.deinit(gpa);
        const fw = std.mem.bytesAsSlice(u32, full);
        var i: usize = 5;
        while (i < fw.len) : (i += fw[i] >> 16) {
            if (@as(u16, @truncate(fw[i])) != op_entry_point) continue;
            const name = wordString(fw[i + 3 .. i + (fw[i] >> 16)]);
            const want = try forEntryReference(gpa, full, name);
            defer gpa.free(want);
            const got = try cuts.cut(gpa, name);
            defer gpa.free(got);
            errdefer std.debug.print("{s}: {} bytes, the per-call cut {}\n", .{ name, got.len, want.len });
            try std.testing.expectEqualSlices(u8, want, got);
            total += 1;
        }
        try std.testing.expectError(error.EntryPointNotFound, cuts.cut(gpa, "no_such_kernel"));
    }
    try std.testing.expect(total > 450);
}

test "workgroupBytes matches what the validation layer counts, per entry point" {
    const gpa = std.testing.allocator;
    const coopmat = @import("coopmat.zig");
    // The Khronos validation layer reported 49152 B for this module on a 16x16 device.
    const coop = try coopmat.buildGemmShared(gpa, false, coopmat.coop_warps8, coopmat.coop_acc_h16, false, false, 16, 16, 64, 64, coopmat.reference_shared, null);
    defer gpa.free(coop);
    try std.testing.expectEqual(@as(u64, 49152), try workgroupBytes(gpa, coop));
    // A module of many kernels is charged its largest one, not their sum.
    const raw = @embedFile("dual_spv");
    const dual = try gpa.alignedAlloc(u8, .of(u32), raw.len);
    defer gpa.free(dual);
    @memcpy(dual, raw);
    const worst = try workgroupBytes(gpa, dual);
    const dw = std.mem.bytesAsSlice(u32, dual);
    var i: usize = 5;
    var name: []const u8 = "";
    while (i < dw.len) : (i += dw[i] >> 16) {
        if (@as(u16, @truncate(dw[i])) == op_entry_point) name = wordString(dw[i + 3 .. i + (dw[i] >> 16)]);
    }
    const one = try forEntry(gpa, dual, name);
    defer gpa.free(one);
    try std.testing.expect(try workgroupBytes(gpa, one) <= worst);
}

test "the weight-only pack tile woPackRows picks fits the shared memory it was picked for" {
    const gpa = std.testing.allocator;
    const coopmat = @import("coopmat.zig");
    try std.testing.expectEqual(@as(?u32, null), coopmat.woPackRows(8 * 1024));
    for ([_]u64{ 16 * 1024, 32 * 1024, 48 * 1024, 64 * 1024 }, [_]u32{ 8, 16, 32, 32 }) |max_shared, want| {
        const r = coopmat.woPackRows(max_shared).?;
        try std.testing.expectEqual(want, r);
        for (0..4) |i| {
            const code = try coopmat.buildIntWoPack(gpa, r, i & 2 != 0, i & 1 != 0);
            defer gpa.free(code);
            try std.testing.expect(try workgroupBytes(gpa, code) <= max_shared);
        }
    }
}

test "withFloatModes marks every entry point of an f16 module and leaves others alone" {
    const gpa = std.testing.allocator;
    const coopmat = @import("coopmat.zig");
    const coop = try coopmat.buildGemmShared(gpa, true, false, false, false, false, 16, 16, 32, 32, coopmat.reference_shared, null);
    defer gpa.free(coop);
    const rte = try withFloatModes(gpa, coop, .{ .rte16 = true, .denorm16 = true });
    defer gpa.free(rte);
    const w = std.mem.bytesAsSlice(u32, rte);
    var entries: usize = 0;
    var modes: usize = 0;
    var denorms: usize = 0;
    var cap = false;
    var cap_denorm = false;
    var last_entry: usize = 0;
    var first_mode: usize = 0;
    var i: usize = 5;
    while (i < w.len) : (i += w[i] >> 16) {
        const op: u16 = @truncate(w[i]);
        if (op == op_capability and w[i + 1] == cap_rounding_mode_rte) cap = true;
        if (op == op_capability and w[i + 1] == cap_denorm_preserve) cap_denorm = true;
        if (op == op_execution_mode and w[i + 2] == mode_denorm_preserve) {
            try std.testing.expectEqual(@as(u32, 16), w[i + 3]);
            denorms += 1;
        }
        if (op == op_entry_point) {
            entries += 1;
            last_entry = i;
        }
        if (op == op_execution_mode and w[i + 2] == mode_rounding_mode_rte) {
            try std.testing.expectEqual(@as(u32, 16), w[i + 3]);
            if (modes == 0) first_mode = i;
            modes += 1;
        }
    }
    try std.testing.expect(cap and cap_denorm);
    try std.testing.expect(entries > 0);
    try std.testing.expectEqual(entries, modes);
    try std.testing.expectEqual(entries, denorms);
    try std.testing.expect(first_mode > last_entry);
    // Workgroup accounting is unchanged by the patch.
    try std.testing.expectEqual(try workgroupBytes(gpa, coop), try workgroupBytes(gpa, rte));

    // No Float16 capability: returned as is.
    var plain: std.ArrayList(u8) = .empty;
    defer plain.deinit(gpa);
    for ([_]u32{ magic, 0x10400, 0, 10, 0, (4 << 16) | @as(u32, op_entry_point), 5, 7, std.mem.bytesToValue(u32, "k\x00\x00\x00") }) |x|
        try plain.appendSlice(gpa, &std.mem.toBytes(x));
    const same = try withFloatModes(gpa, plain.items, .{ .rte16 = true, .denorm16 = true });
    defer gpa.free(same);
    try std.testing.expectEqualSlices(u8, plain.items, same);
}

test "largestArrayBytes sees a 4 GiB buffer array that a runtime array avoids" {
    const gpa = std.testing.allocator;
    const coopmat = @import("coopmat.zig");
    // Every kernel declares its buffers runtime-sized (Zig ones through `abi.buffer`).
    const gemm = try coopmat.buildGemmShared(gpa, true, false, false, false, false, 16, 16, 32, 32, coopmat.reference_shared, null);
    defer gpa.free(gemm);
    try std.testing.expect(try largestArrayBytes(gpa, gemm) < 1 << 32);
    // The fixed form this replaced: 2^28 uvec4 is exactly 2^32 bytes.
    var m: std.ArrayList(u8) = .empty;
    defer m.deinit(gpa);
    for ([_]u32{
        magic,                             0x10500, 0,                                   10,                                0,
        (4 << 16) | @as(u32, op_type_int), 1,       32,                                  0,                                 (4 << 16) | @as(u32, op_type_vector),
        2,                                 1,       4,                                   (4 << 16) | @as(u32, op_constant), 1,
        3,                                 1 << 28, (4 << 16) | @as(u32, op_type_array), 4,                                 2,
        3,
    }) |x| try m.appendSlice(gpa, &std.mem.toBytes(x));
    try std.testing.expectEqual(@as(u64, 1 << 32), try largestArrayBytes(gpa, m.items));
}

test "withNoContraction decorates every float multiply and add, before the first type" {
    const gpa = std.testing.allocator;
    const sasm = @import("spirv_asm.zig");
    const code = try sasm.assemble(gpa, sasm.version_1_3,
        \\OpCapability Shader
        \\OpMemoryModel Logical GLSL450
        \\OpEntryPoint GLCompute %main "main"
        \\OpExecutionMode %main LocalSize 1 1 1
        \\OpName %main "main"
        \\%void = OpTypeVoid
        \\%fnty = OpTypeFunction %void
        \\%f32 = OpTypeFloat 32
        \\%one = OpConstant %f32 1065353216
        \\%main = OpFunction %void None %fnty
        \\%entry = OpLabel
        \\%m = OpFMul %f32 %one %one
        \\%a = OpFAdd %f32 %m %one
        \\OpReturn
        \\OpFunctionEnd
    );
    defer gpa.free(code);
    const out = try withNoContraction(gpa, code);
    defer gpa.free(out);
    const words = std.mem.bytesAsSlice(u32, out);
    var decorated: usize = 0;
    var seen_type = false;
    var i: usize = 5;
    while (i < words.len) {
        const op: u16 = @truncate(words[i] & 0xFFFF);
        const wc = words[i] >> 16;
        if (op == 19) seen_type = true;
        if (op == op_decorate and words[i + 2] == decoration_no_contraction) {
            try std.testing.expect(!seen_type);
            decorated += 1;
        }
        i += wc;
    }
    try std.testing.expectEqual(@as(usize, 2), decorated);
    try std.testing.expectEqual(code.len + 2 * 12, out.len);
}
