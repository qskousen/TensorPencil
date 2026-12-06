//! The model catalog: every checkpoint under the user's model folders, read from its
//! header alone and sorted into what it can be, so the chips and the settings screen
//! offer files by architecture instead of asking for paths.
//!
//! One file can be several things at once. A Qwen3-4B GGUF is a chat model AND
//! Z-Image's text encoder; a bundled SDXL checkpoint is a denoiser AND a VAE another
//! SDXL file can borrow. So an `Entry` carries every role independently rather than
//! one tag, and the queries below pick the role they need.
//!
//! What a file IS comes from the engine, never from its name or folder: an LLM from
//! its GGUF metadata (`chat.familyForArch` says whether this build runs it), a
//! diffusion checkpoint from `pipeline.detectFamily`, a side file from
//! `model_spec.storeFits`, which is the pipeline's own probe table plus the width
//! check that tells two encoders with the same tensor names apart. Nothing here
//! enumerates tensor names.
//!
//! Scanning opens headers only (`Container.openHeader`). A folder of forty 15 GB
//! files must not be mapped, let alone prefetched, to draw a menu. Results are kept
//! in a JSON index keyed on path, size and mtime, so a rescan re-reads only what
//! changed, and stamped with the fingerprint of the rules that classified it, so
//! a build that sorts files differently re-reads them all rather than serving an
//! older build's answers. `scan` is synchronous; the app runs it on a worker thread.
//!
//! A `ModelId` says two hosts hold a file with the same name, size and header; it
//! is not a proof of content, and a host receiving a sent file checks the bytes
//! against the SENDER's digests, so anyone holding the token can place a parseable
//! container under a name.
const std = @import("std");
const tp = @import("TensorPencil");
const lora_meta = tp.models.lora_meta;
const model_spec = @import("model_spec.zig");

const pipeline = tp.pipeline;
const chat = tp.llm.chat;

pub const Family = model_spec.Family;
pub const Component = model_spec.Component;

const family_count = @typeInfo(Family).@"enum".field_names.len;
const component_count = @typeInfo(Component).@"enum".field_names.len;

/// A chat model. `class` is the menu group it belongs to ("Gemma 4 31B"): the
/// architecture's display name plus the size, because that is how people name
/// models, while `width` is what a vision tower actually has to match.
pub const Llm = struct {
    arch: []const u8,
    size_label: []const u8,
    /// `<arch>.embedding_length`; a vision tower's projection must equal it.
    width: u64,
    blocks: u64,
    /// This build has a stepper for the architecture.
    supported: bool,
    /// The architecture takes a vision tower at all.
    vision: bool,
    class: []const u8,
};

/// A vision tower (mmproj). `arch` is the LLM architecture its projector serves,
/// null when no tower loader here accepts the projector type.
pub const Tower = struct {
    projector: []const u8,
    arch: ?[]const u8,
    /// `clip.vision.projection_dim`: the LLM width it projects into.
    width: u64,
};

/// A diffusion checkpoint: its architecture and which components it bundles.
pub const Ckpt = struct {
    family: Family,
    contents: model_spec.Contents,
};

/// Which (family, component) slots a file can fill as a SIDE file: it carries the
/// component and it is the right width for that family.
pub const Slots = struct {
    bits: [family_count][component_count]bool = @splat(@splat(false)),

    pub fn has(self: Slots, fam: Family, comp: Component) bool {
        return self.bits[@backingInt(fam)][@backingInt(comp)];
    }
    pub fn set(self: *Slots, fam: Family, comp: Component) void {
        self.bits[@backingInt(fam)][@backingInt(comp)] = true;
    }
    pub fn any(self: Slots) bool {
        for (self.bits) |row| for (row) |b| if (b) return true;
        return false;
    }
};

/// Which families a preview (approx-VAE) file can decode for.
pub const Preview = struct {
    fams: [family_count]bool = @splat(false),

    pub fn has(self: Preview, fam: Family) bool {
        return self.fams[@backingInt(fam)];
    }
    pub fn any(self: Preview) bool {
        for (self.fams) |b| if (b) return true;
        return false;
    }
};

/// A LoRA sidecar file: which families it can patch, plus what the menu row
/// shows about it. Cached, so the answer is in the menu without opening 40 files
/// every time it is drawn.
pub const Lora = struct {
    fams: [family_count]bool = @splat(false),
    /// Base linears it patches, its rank, and the depth it reaches.
    info: model_spec.LoraInfo = .{},
    /// What a prompt says to switch it on, as its header records it.
    triggers: lora_meta.Triggers = .{},

    pub fn has(self: Lora, fam: Family) bool {
        return self.fams[@backingInt(fam)];
    }
    pub fn any(self: Lora) bool {
        for (self.fams) |b| if (b) return true;
        return false;
    }
};

pub const Entry = struct {
    path: []const u8,
    size: u64,
    mtime_ns: i64,
    llm: ?Llm = null,
    tower: ?Tower = null,
    ckpt: ?Ckpt = null,
    side: Slots = .{},
    preview: Preview = .{},
    /// Set when the file is a LoRA at all, even if it fits no family here: the
    /// note then says so, which is what the user needs from a file they put in a
    /// LoRA folder on purpose.
    lora: ?Lora = null,
    /// Why the file is offered nowhere, empty when it has a role. Shown greyed so
    /// the user knows the file was seen and why it is not a choice.
    note: []const u8 = "",
    /// The stem, set when `path` is an id text rather than a path to derive it
    /// from (an entry a remote host sent).
    name: []const u8 = "",
    /// `headerHash` of the container header; 0 when the header did not parse.
    header_hash: u64 = 0,

    /// The file name without its extension, what a menu shows.
    pub fn stem(self: *const Entry) []const u8 {
        if (self.name.len > 0) return self.name;
        const base = std.Io.Dir.path.basename(self.path);
        return base[0 .. std.mem.findScalarLast(u8, base, '.') orelse base.len];
    }

    pub fn id(self: *const Entry) ModelId {
        return modelId(self.stem(), self.size, self.header_hash);
    }

    /// Nothing here can use this file.
    pub fn unused(self: *const Entry) bool {
        return self.llm == null and self.tower == null and self.ckpt == null and
            !self.side.any() and !self.preview.any() and
            (if (self.lora) |l| !l.any() else true);
    }

    /// Offered as a chat model: known architecture, so it will load.
    pub fn isChatModel(self: *const Entry) bool {
        return if (self.llm) |l| l.supported else false;
    }

    fn dupe(self: Entry, a: std.mem.Allocator) !Entry {
        var out = self;
        out.path = try a.dupe(u8, self.path);
        out.note = try a.dupe(u8, self.note);
        out.name = try a.dupe(u8, self.name);
        if (self.llm) |l| out.llm = .{
            .arch = try a.dupe(u8, l.arch),
            .size_label = try a.dupe(u8, l.size_label),
            .width = l.width,
            .blocks = l.blocks,
            .supported = l.supported,
            .vision = l.vision,
            .class = try a.dupe(u8, l.class),
        };
        if (self.lora) |l| out.lora.?.triggers = try l.triggers.dupe(a);
        if (self.tower) |t| out.tower = .{
            .projector = try a.dupe(u8, t.projector),
            .arch = if (t.arch) |x| try a.dupe(u8, x) else null,
            .width = t.width,
        };
        return out;
    }
};

/// Names a model with no path in it: a hash of the file's stem, size and
/// container header, so the same file on two machines has one id, and a host
/// resolves an id the client picked from another host's catalog when it holds
/// that file too. A settings field may hold the text form (`id:<16 hex>`) in
/// place of a path.
pub const ModelId = u64;
pub const id_prefix = "id:";
pub const id_text_len = id_prefix.len + 16;

pub fn modelId(stem: []const u8, size: u64, header_hash: u64) ModelId {
    var h = std.hash.Wyhash.init(0x6d6f64656c);
    h.update(stem);
    var le: [16]u8 = undefined;
    std.mem.writeInt(u64, le[0..8], size, .little);
    std.mem.writeInt(u64, le[8..16], header_hash, .little);
    h.update(&le);
    return h.final();
}

/// A hash of the header a header-only open holds (every shard's, in order), the
/// same for the same checkpoint on any machine.
pub fn headerHash(c: *const pipeline.Container) u64 {
    var h = std.hash.Wyhash.init(0x686472);
    switch (c.*) {
        .safetensors => |*st| h.update(st.owned orelse &.{}),
        .gguf => |*g| {
            const b = g.owned orelse &.{};
            h.update(b[0..@min(b.len, g.header_len)]);
        },
        .sharded => |*sh| for (sh.shards) |*st| h.update(st.owned orelse &.{}),
        // No raw header is kept; the index is the header's content.
        .pth => |*p| for (p.names()) |n| {
            const info = p.get(n).?.info;
            h.update(n);
            h.update(@tagName(info.dtype));
            h.update(std.mem.sliceAsBytes(info.shape.slice()));
        },
    }
    return h.final();
}

/// The id of a file on disk, as a scan would compute it.
pub fn fileId(gpa: std.mem.Allocator, io: std.Io, path: []const u8) !ModelId {
    const st = try std.Io.Dir.cwd().statFile(io, path, .{});
    var c = try pipeline.Container.openHeader(gpa, io, path);
    defer c.deinit();
    const base = std.Io.Dir.path.basename(path);
    const stem = base[0 .. std.mem.findScalarLast(u8, base, '.') orelse base.len];
    return modelId(stem, st.size, headerHash(&c));
}

pub fn idText(id: ModelId, buf: *[id_text_len]u8) []const u8 {
    return std.mem.print(buf, id_prefix ++ "{x:0>16}", .{id}) catch unreachable;
}

pub fn parseId(text: []const u8) ?ModelId {
    if (text.len != id_text_len or !std.mem.startsWith(u8, text, id_prefix)) return null;
    return std.fmt.parseInt(ModelId, text[id_prefix.len..], 16) catch null;
}

pub const ScanReport = struct {
    /// Model files seen under the folders.
    files: usize = 0,
    /// Taken from the previous catalog unchanged (same size and mtime).
    reused: usize = 0,
    /// Headers actually opened.
    probed: usize = 0,
    /// Folders that could not be opened or walked.
    bad_folders: usize = 0,
};

pub const Catalog = struct {
    arena: std.heap.ArenaAllocator,
    /// Sorted by path.
    entries: []Entry = &.{},

    pub fn init(gpa: std.mem.Allocator) Catalog {
        return .{ .arena = std.heap.ArenaAllocator.init(gpa) };
    }

    pub fn deinit(self: *Catalog) void {
        self.arena.deinit();
        self.* = undefined;
    }

    /// A catalog over ready-made entries (probes, tests): copies them into the
    /// catalog's own arena.
    pub fn fromEntries(gpa: std.mem.Allocator, entries: []const Entry) !Catalog {
        var cat = Catalog.init(gpa);
        errdefer cat.deinit();
        const a = cat.arena.allocator();
        const out = try a.alloc(Entry, entries.len);
        for (entries, out) |e, *o| o.* = try e.dupe(a);
        std.mem.sort(Entry, out, {}, pathLessThan);
        cat.entries = out;
        return cat;
    }

    /// Probe one more file and add it, keeping path order. A path already
    /// present is re-probed in place. For a file picked from outside the folders.
    pub fn append(self: *Catalog, gpa: std.mem.Allocator, io: std.Io, path: []const u8) !void {
        const a = self.arena.allocator();
        const st = std.Io.Dir.cwd().statFile(io, path, .{}) catch |err| return err;
        const e = try probe(a, gpa, io, try a.dupe(u8, path), st.size, clampNs(st.mtime.nanoseconds));
        if (self.indexOf(path)) |i| {
            self.entries[i] = e;
            return;
        }
        const out = try a.alloc(Entry, self.entries.len + 1);
        @memcpy(out[0..self.entries.len], self.entries);
        out[self.entries.len] = e;
        std.mem.sort(Entry, out, {}, pathLessThan);
        self.entries = out;
    }

    pub fn find(self: *const Catalog, path: []const u8) ?*const Entry {
        for (self.entries) |*e| if (std.mem.eql(u8, e.path, path)) return e;
        return null;
    }

    pub fn indexOf(self: *const Catalog, path: []const u8) ?usize {
        for (self.entries, 0..) |*e, i| if (std.mem.eql(u8, e.path, path)) return i;
        return null;
    }

    pub fn byId(self: *const Catalog, id: ModelId) ?*const Entry {
        for (self.entries) |*e| if (e.id() == id) return e;
        return null;
    }

    /// A settings value: a path of this catalog's, or an id text.
    ///
    /// An id that matches nothing still falls through to the path compare: a
    /// remote entry's `path` IS its id text, so the literal match is the last
    /// thing that can answer, and skipping it turns a model the catalog holds
    /// into one it says it has never seen.
    pub fn resolve(self: *const Catalog, ref: []const u8) ?*const Entry {
        if (parseId(ref)) |id| {
            if (self.byId(id)) |e| return e;
        }
        return self.find(ref);
    }

    /// What to CALL a settings value on screen. A reference is a path or an id
    /// text, and an id is not a name: deriving the label from the reference
    /// puts `id:7da8e81dfa8c1632` in front of the user wherever the file lives
    /// on another machine. Resolve first; fall back to the basename, which is
    /// right for a path the catalog does not know and is all there is.
    pub fn refName(self: *const Catalog, ref: []const u8) []const u8 {
        if (self.resolve(ref)) |e| return e.stem();
        if (parseId(ref) != null) return "a model no host has";
        const base = std.Io.Dir.path.basename(ref);
        return base[0 .. std.mem.findScalarLast(u8, base, '.') orelse base.len];
    }

    // ── Queries ─────────────────────────────────────────────────────────────

    /// One menu group of chat models. Supported classes first, then by label, so
    /// what cannot load sits greyed at the bottom rather than mixed in.
    pub const Class = struct {
        label: []const u8,
        arch: []const u8,
        width: u64,
        supported: bool,
        /// Indices into `entries`, in path order.
        members: []const usize,

        fn lessThan(_: void, a: Class, b: Class) bool {
            if (a.supported != b.supported) return a.supported;
            return std.mem.lessThan(u8, a.label, b.label);
        }
    };

    pub fn llmClasses(self: *const Catalog, gpa: std.mem.Allocator) ![]Class {
        var classes: std.ArrayList(Class) = .empty;
        errdefer freeClasses(gpa, classes.items);
        var members: std.ArrayList(std.ArrayList(usize)) = .empty;
        defer {
            for (members.items) |*m| m.deinit(gpa);
            members.deinit(gpa);
        }
        for (self.entries, 0..) |*e, i| {
            const l = e.llm orelse continue;
            const slot: usize = blk: {
                for (classes.items, 0..) |c, ci| {
                    if (std.mem.eql(u8, c.arch, l.arch) and std.mem.eql(u8, c.label, l.class) and c.width == l.width) break :blk ci;
                }
                try classes.append(gpa, .{ .label = l.class, .arch = l.arch, .width = l.width, .supported = l.supported, .members = &.{} });
                try members.append(gpa, .empty);
                break :blk classes.items.len - 1;
            };
            try members.items[slot].append(gpa, i);
        }
        for (classes.items, members.items) |*c, *m| c.members = try m.toOwnedSlice(gpa);
        std.mem.sort(Class, classes.items, {}, Class.lessThan);
        return classes.toOwnedSlice(gpa);
    }

    pub fn freeClasses(gpa: std.mem.Allocator, classes: []Class) void {
        for (classes) |c| gpa.free(c.members);
        gpa.free(classes);
    }

    /// Vision towers that fit chat model `llm_idx`: a projector for its architecture
    /// AND a projection of its width. The width is the part a name cannot tell you:
    /// a 12B Gemma 4 tower projects into 3840 and a 31B model reads 5376.
    pub fn towersFor(self: *const Catalog, gpa: std.mem.Allocator, llm_idx: usize) ![]usize {
        const l = self.entries[llm_idx].llm orelse return gpa.alloc(usize, 0);
        var out: std.ArrayList(usize) = .empty;
        errdefer out.deinit(gpa);
        if (!l.vision) return out.toOwnedSlice(gpa);
        for (self.entries, 0..) |*e, i| {
            const t = e.tower orelse continue;
            const arch = t.arch orelse continue;
            if (std.mem.eql(u8, arch, l.arch) and t.width == l.width) try out.append(gpa, i);
        }
        return out.toOwnedSlice(gpa);
    }

    /// Diffusion checkpoints of one family, in path order.
    pub fn checkpoints(self: *const Catalog, gpa: std.mem.Allocator, fam: Family) ![]usize {
        var out: std.ArrayList(usize) = .empty;
        errdefer out.deinit(gpa);
        for (self.entries, 0..) |*e, i| {
            const c = e.ckpt orelse continue;
            if (c.family == fam) try out.append(gpa, i);
        }
        return out.toOwnedSlice(gpa);
    }

    /// Files that can supply `comp` to a `fam` checkpoint: standalone side files
    /// first, then bundled checkpoints of the same family that carry it (ggufy's
    /// UNet-only GGUF takes its CLIP and VAE from the original checkpoint).
    pub fn sidesFor(self: *const Catalog, gpa: std.mem.Allocator, fam: Family, comp: Component) ![]usize {
        var out: std.ArrayList(usize) = .empty;
        errdefer out.deinit(gpa);
        for (self.entries, 0..) |*e, i| {
            if (e.ckpt == null and e.side.has(fam, comp)) try out.append(gpa, i);
        }
        for (self.entries, 0..) |*e, i| {
            const c = e.ckpt orelse continue;
            if (c.family == fam and c.contents.has(comp)) try out.append(gpa, i);
        }
        return out.toOwnedSlice(gpa);
    }

    /// The first entry `sidesFor` would list, without allocating: what a slot
    /// defaults to when nothing is remembered for the family.
    pub fn firstSide(self: *const Catalog, fam: Family, comp: Component) ?usize {
        for (self.entries, 0..) |*e, i| if (e.ckpt == null and e.side.has(fam, comp)) return i;
        for (self.entries, 0..) |*e, i| if (e.ckpt) |c| if (c.family == fam and c.contents.has(comp)) return i;
        return null;
    }

    pub fn firstCheckpoint(self: *const Catalog, fam: Family) ?usize {
        for (self.entries, 0..) |*e, i| if (e.ckpt) |c| if (c.family == fam) return i;
        return null;
    }

    /// Every LoRA that can patch `fam`, by index, in path order.
    pub fn lorasFor(self: *const Catalog, gpa: std.mem.Allocator, fam: Family) ![]usize {
        var out: std.ArrayList(usize) = .empty;
        errdefer out.deinit(gpa);
        for (self.entries, 0..) |*e, i| {
            if (e.lora) |l| if (l.has(fam)) try out.append(gpa, i);
        }
        return out.toOwnedSlice(gpa);
    }

    pub fn firstPreview(self: *const Catalog, fam: Family) ?usize {
        for (self.entries, 0..) |*e, i| if (e.preview.has(fam)) return i;
        return null;
    }

    /// The first entry `towersFor` would list.
    pub fn firstTower(self: *const Catalog, llm_idx: usize) ?usize {
        const l = self.entries[llm_idx].llm orelse return null;
        if (!l.vision) return null;
        for (self.entries, 0..) |*e, i| {
            const t = e.tower orelse continue;
            const arch = t.arch orelse continue;
            if (std.mem.eql(u8, arch, l.arch) and t.width == l.width) return i;
        }
        return null;
    }

    pub fn previewsFor(self: *const Catalog, gpa: std.mem.Allocator, fam: Family) ![]usize {
        var out: std.ArrayList(usize) = .empty;
        errdefer out.deinit(gpa);
        for (self.entries, 0..) |*e, i| if (e.preview.has(fam)) try out.append(gpa, i);
        return out.toOwnedSlice(gpa);
    }

    /// Families with at least one checkpoint, in enum order.
    pub fn families(self: *const Catalog) std.EnumSet(Family) {
        var set = std.EnumSet(Family).empty;
        for (self.entries) |*e| if (e.ckpt) |c| set.insert(c.family);
        return set;
    }

    // ── Index file ──────────────────────────────────────────────────────────

    /// What `Entry` means. Bump when a field is ADDED, not only when one changes
    /// meaning: `load` ignores unknown fields and `scan` reuses an entry whose
    /// size and mtime still match, so a new role would read as "this file can be
    /// nothing" on every cached entry and no rescan would fix it.
    const index_version: u32 = 4;

    /// What `load` demands of a cached entry beyond the format version: the
    /// fingerprint of the rules that produced it, so a new probe or a widened
    /// width check re-reads every file instead of leaving each one answering
    /// with the roles the previous build knew (`model_spec.rules_fingerprint`).
    ///
    /// Not checked on the wire: a host classified its own files with its own
    /// build, and there its answer is the one that counts.
    const rules_version: u32 = model_spec.rules_fingerprint;

    const Index = struct {
        version: u32 = 0,
        rules: u32 = 0,
        entries: []const Entry = &.{},
    };

    /// The index document as one JSON text: what `save` writes and what a host
    /// sends its client. gpa-owned.
    pub fn toJsonAlloc(self: *const Catalog, gpa: std.mem.Allocator) ![]u8 {
        const doc: Index = .{ .version = index_version, .rules = rules_version, .entries = self.entries };
        return std.json.Stringify.valueAlloc(gpa, doc, .{});
    }

    /// The document a host sends over a network: each entry's path replaced by
    /// its id text and the stem carried in `name`, so the host's disk layout
    /// never leaves it. With `hide_paths` false this is `toJsonAlloc`.
    pub fn toWireJsonAlloc(self: *const Catalog, gpa: std.mem.Allocator, hide_paths: bool) ![]u8 {
        if (!hide_paths) return self.toJsonAlloc(gpa);
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const a = arena.allocator();
        const out = try a.alloc(Entry, self.entries.len);
        for (self.entries, out) |*e, *o| {
            o.* = e.*;
            o.name = e.stem();
            const buf = try a.alloc(u8, id_text_len);
            o.path = idText(e.id(), buf[0..id_text_len]);
        }
        const doc: Index = .{ .version = index_version, .rules = rules_version, .entries = out };
        return std.json.Stringify.valueAlloc(gpa, doc, .{});
    }

    /// A catalog from `toJsonAlloc`'s text. A stale version is an empty catalog.
    pub fn fromJson(gpa: std.mem.Allocator, bytes: []const u8) !Catalog {
        return parseIndex(gpa, bytes, null);
    }

    fn parseIndex(gpa: std.mem.Allocator, bytes: []const u8, want_rules: ?u32) !Catalog {
        var cat = Catalog.init(gpa);
        errdefer cat.deinit();
        const a = cat.arena.allocator();
        // `alloc_always`: by default a string that needs no unescaping is a slice
        // of the input, which the caller may free.
        const doc = try std.json.parseFromSliceLeaky(Index, a, bytes, .{
            .ignore_unknown_fields = true,
            .allocate = .alloc_always,
        });
        if (doc.version != index_version) return cat;
        if (want_rules) |w| if (doc.rules != w) return cat;
        cat.entries = @constCast(doc.entries);
        return cat;
    }

    pub fn save(self: *const Catalog, io: std.Io, gpa: std.mem.Allocator, path: []const u8) !void {
        const doc: Index = .{ .version = index_version, .rules = rules_version, .entries = self.entries };
        const json = try std.json.Stringify.valueAlloc(gpa, doc, .{ .whitespace = .indent_2 });
        defer gpa.free(json);
        if (std.Io.Dir.path.dirname(path)) |dir| {
            std.Io.Dir.cwd().createDirPath(io, dir) catch |err| switch (err) {
                error.PathAlreadyExists => {},
                else => return err,
            };
        }
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = json });
    }

    /// A missing, unreadable or stale index is an empty catalog, not an error:
    /// the next scan rebuilds it. Stale is either the format version or the
    /// classification rules the entries were written with.
    pub fn load(gpa: std.mem.Allocator, io: std.Io, path: []const u8) Catalog {
        const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(64 << 20)) catch return Catalog.init(gpa);
        defer gpa.free(bytes);
        return parseIndex(gpa, bytes, rules_version) catch Catalog.init(gpa);
    }
};

// ── Scanning ────────────────────────────────────────────────────────────────

/// `.pth` and `.pt` are torch zips, which the approx VAEs ship as. `.ckpt`, the
/// same container, is left out: a whole SD checkpoint in it has never been rendered.
fn isModelFile(name: []const u8) bool {
    const ext = std.Io.Dir.path.extension(name);
    for ([_][]const u8{ ".gguf", ".safetensors", ".pth", ".pt" }) |e| if (std.ascii.eqlIgnoreCase(ext, e)) return true;
    return false;
}

fn clampNs(ns: i96) i64 {
    if (ns > std.math.maxInt(i64)) return std.math.maxInt(i64);
    if (ns < std.math.minInt(i64)) return std.math.minInt(i64);
    return @intCast(ns);
}

fn pathLessThan(_: void, a: Entry, b: Entry) bool {
    return std.mem.lessThan(u8, a.path, b.path);
}

/// Walk `folders` (recursively) and classify every model file, plus the single
/// `files` named outright (a file picked from outside the folders), taking an
/// entry from `prev` unchanged when its size and mtime still match. A file reached
/// twice, through a folder and its parent, is one entry. `gpa` is scratch for
/// the header parses; the result owns its own arena.
pub fn scan(
    gpa: std.mem.Allocator,
    io: std.Io,
    folders: []const []const u8,
    files: []const []const u8,
    prev: ?*const Catalog,
    report: ?*ScanReport,
) !Catalog {
    var cat = Catalog.init(gpa);
    errdefer cat.deinit();
    const a = cat.arena.allocator();
    var rep: ScanReport = .{};
    defer if (report) |r| {
        r.* = rep;
    };

    var seen: std.StringHashMapUnmanaged(void) = .empty;
    defer seen.deinit(gpa);
    var list: std.ArrayList(Entry) = .empty;
    for (files) |f| {
        const st = std.Io.Dir.cwd().statFile(io, f, .{}) catch continue;
        if (st.kind != .file) continue;
        const path = try a.dupe(u8, f);
        if ((try seen.getOrPut(gpa, path)).found_existing) continue;
        const stamp = (try fileStamp(gpa, io, path, st)) orelse continue;
        try classifyOrReuse(a, gpa, io, &list, prev, path, stamp, &rep);
    }
    for (folders) |folder| {
        // Through cwd so a relative folder works too (tests); an absolute one is
        // opened as itself.
        var dir = std.Io.Dir.cwd().openDir(io, folder, .{ .iterate = true }) catch {
            rep.bad_folders += 1;
            continue;
        };
        defer dir.close(io);
        var walker = try dir.walk(gpa);
        defer walker.deinit();
        while (walker.next(io) catch {
            rep.bad_folders += 1;
            break;
        }) |ent| {
            if (ent.kind != .file and ent.kind != .sym_link) continue;
            if (!isModelFile(ent.basename)) continue;
            const st = ent.dir.statFile(io, ent.basename, .{}) catch continue;
            if (st.kind != .file) continue;
            const path = try std.Io.Dir.path.join(a, &.{ folder, ent.path });
            if ((try seen.getOrPut(gpa, path)).found_existing) continue;
            const stamp = (try fileStamp(gpa, io, path, st)) orelse continue;
            try classifyOrReuse(a, gpa, io, &list, prev, path, stamp, &rep);
        }
    }
    std.mem.sort(Entry, list.items, {}, pathLessThan);
    cat.entries = list.items;
    return cat;
}

const Stamp = struct { size: u64, mtime_ns: i64 };

/// Size and mtime as the index keys an entry, null for a file not listed on its own:
/// a split checkpoint is listed once, at its first shard, with every shard's bytes
/// and the newest shard's mtime, so a change to any of them is a change to it.
fn fileStamp(gpa: std.mem.Allocator, io: std.Io, path: []const u8, st: std.Io.File.Stat) !?Stamp {
    const base = std.Io.Dir.path.basename(path);
    if (tp.sharded.isLaterShard(base)) return null;
    var stamp: Stamp = .{ .size = st.size, .mtime_ns = clampNs(st.mtime.nanoseconds) };
    const set = (tp.sharded.resolve(gpa, io, std.Io.Dir.cwd(), path) catch return stamp) orelse return stamp;
    defer set.deinit(gpa);
    stamp.size = 0;
    for (set.files) |f| {
        const s = std.Io.Dir.cwd().statFile(io, f, .{}) catch return stamp;
        stamp.size += s.size;
        stamp.mtime_ns = @max(stamp.mtime_ns, clampNs(s.mtime.nanoseconds));
    }
    return stamp;
}

fn classifyOrReuse(
    a: std.mem.Allocator,
    gpa: std.mem.Allocator,
    io: std.Io,
    list: *std.ArrayList(Entry),
    prev: ?*const Catalog,
    path: []const u8,
    stamp: Stamp,
    rep: *ScanReport,
) !void {
    rep.files += 1;
    const mtime = stamp.mtime_ns;
    if (prev) |p| if (p.find(path)) |old| if (old.size == stamp.size and old.mtime_ns == mtime) {
        var e = try old.dupe(a);
        e.path = path;
        try list.append(a, e);
        rep.reused += 1;
        return;
    };
    rep.probed += 1;
    try list.append(a, try probe(a, gpa, io, path, stamp.size, mtime));
}

/// Classify one file from its header. Never fails: a file that cannot be read
/// becomes an entry with a note, because "this was seen and refused" is what
/// the user needs to know about it.
pub fn probe(a: std.mem.Allocator, gpa: std.mem.Allocator, io: std.Io, path: []const u8, size: u64, mtime_ns: i64) !Entry {
    var e: Entry = .{ .path = path, .size = size, .mtime_ns = mtime_ns };
    var c = pipeline.Container.openHeader(gpa, io, path) catch |err| {
        e.note = try a.print("unreadable: {t}", .{err});
        return e;
    };
    defer c.deinit();
    e.header_hash = headerHash(&c);
    const store = c.store();
    // A shard's file name says nothing; the model folder does.
    if (c == .sharded) e.name = try a.dupe(u8, tp.sharded.displayName(io, path));

    var unsupported_arch: ?[]const u8 = null;
    var kbuf: [96]u8 = undefined;
    if (c == .gguf) {
        const g = &c.gguf;
        if (g.getStr("general.architecture")) |arch| {
            if (g.isVisionProjector()) {
                const proj = g.getStr("clip.vision.projector_type") orelse g.getStr("clip.projector_type") orelse "";
                e.tower = .{
                    .projector = try a.dupe(u8, proj),
                    .arch = if (chat.archForProjector(proj)) |x| try a.dupe(u8, x) else null,
                    .width = g.getUint("clip.vision.projection_dim") orelse g.getUint("clip.vision.embedding_length") orelse 0,
                };
            } else if (!std.mem.eql(u8, g.getStr("general.type") orelse "model", "model")) {
                // An adapter, a control vector: metadata says it is not a model.
            } else if (g.getUint(archKey(&kbuf, arch, "embedding_length")) != null) {
                // A language model has a width. A diffusion GGUF (wan, flux, a
                // krea2 DiT) carries an architecture string and nothing else, and
                // is classified by its tensors below.
                e.llm = try llmInfo(a, g, store, arch);
                if (!e.llm.?.supported) unsupported_arch = e.llm.?.arch;
            } else if (chat.archLabel(arch) == null) {
                unsupported_arch = try a.dupe(u8, arch);
            }
        }
    }

    // An HF export of a chat model (a ComfyUI text encoder that kept its head).
    // It is usually also a text encoder for some image family, found below.
    if (c == .safetensors) if (tp.llm.model_file.arch(&c)) |arch| {
        const d = tp.llm.model_file.hfDims(store).?;
        const label = tp.llm.model_file.sizeLabel(arch, d) orelse try paramLabel(a, store);
        e.llm = try llmEntry(a, arch, d.width, d.blocks, label);
        if (tp.llm.model_file.hfName(store)) |name| e.llm.?.class = try a.print("{s} {s}", .{ name, label });
    };

    if (pipeline.detectFamily(store)) |fam| {
        e.ckpt = .{ .family = fam, .contents = model_spec.scan(store, fam) };
        // A language model by architecture that renders images (Nemotron-Labs-Image)
        // is that checkpoint, not a greyed chat model the chat engine cannot run.
        if (e.llm) |l| if (!l.supported) {
            e.llm = null;
            unsupported_arch = null;
        };
    } else |_| {}

    inline for (@typeInfo(Family).@"enum".field_values) |value| {
        const fam: Family = @fromBackingInt(value);
        inline for ([_]Component{ .conditioner, .conditioner2, .decoder, .decoder2 }) |comp| {
            if (model_spec.storeFits(store, fam, comp) or try fitsUnderDiffusersNames(gpa, store, fam, comp)) e.side.set(fam, comp);
        }
        if (model_spec.previewFits(store, fam, std.Io.Dir.path.basename(path))) e.preview.fams[value] = true;
    }

    // A LoRA is not a checkpoint and shares no tensor with one, so this is its
    // own pass rather than another `Component`.
    if (model_spec.loraScan(store)) |info| {
        var l: Lora = .{ .info = info, .triggers = try lora_meta.fromStore(a, store) };
        inline for (@typeInfo(Family).@"enum".field_values) |value| {
            if (model_spec.loraFits(store, @fromBackingInt(value))) l.fams[value] = true;
        }
        e.lora = l;
    }

    if (e.unused()) {
        if (e.tower) |t| {
            if (t.arch == null) e.note = try a.print("vision projector '{s}' has no tower here", .{t.projector});
        } else if (e.lora) |l| {
            e.note = try a.print("lora ({d} weights, rank {d}) matches no architecture here", .{ l.info.targets, l.info.rank });
        } else if (unsupported_arch) |arch| {
            e.note = try a.print("architecture '{s}' is not supported", .{arch});
        } else {
            e.note = "not a model this build knows";
        }
    }
    // A tower is listed under its LLM, so on its own it is not "unused"; only an
    // unsupported projector leaves it with nowhere to go.
    if (e.tower) |t| if (t.arch == null and e.note.len == 0) {
        e.note = try a.print("vision projector '{s}' has no tower here", .{t.projector});
    };
    // Likewise an LLM this build cannot run keeps its class (so it is shown greyed
    // in its group) and gets the note.
    if (e.llm) |l| if (!l.supported and e.note.len == 0) {
        e.note = try a.print("architecture '{s}' is not supported", .{l.arch});
    };
    return e;
}

/// `storeFits` for a component saved under diffusers' names, through the same renamed
/// view the pipeline loads it with.
fn fitsUnderDiffusersNames(gpa: std.mem.Allocator, store: tp.weights.WeightStore, fam: Family, comp: Component) !bool {
    const spec = pipeline.componentSpec(fam, comp) catch return false;
    const d = spec.diffusers orelse return false;
    for (spec.prefixes) |pfx| {
        var buf: [256]u8 = undefined;
        if (pfx.len + d.probe.len > buf.len) continue;
        @memcpy(buf[0..pfx.len], pfx);
        @memcpy(buf[pfx.len..][0..d.probe.len], d.probe);
        if (store.get(buf[0 .. pfx.len + d.probe.len]) == null) continue;
        var view = try tp.weights.Prefixed.initRenamed(gpa, store, pfx, d.rename);
        defer view.deinit(gpa);
        return model_spec.storeFits(view.store(), fam, comp);
    }
    return false;
}

fn archKey(buf: []u8, arch: []const u8, key: []const u8) []const u8 {
    return std.mem.print(buf, "{s}.{s}", .{ arch, key }) catch "";
}

fn llmInfo(a: std.mem.Allocator, g: *const tp.gguf.Gguf, store: tp.weights.WeightStore, arch: []const u8) !Llm {
    var kbuf: [96]u8 = undefined;
    const width = g.getUint(archKey(&kbuf, arch, "embedding_length")) orelse 0;
    const blocks = g.getUint(archKey(&kbuf, arch, "block_count")) orelse 0;
    const size_label: []const u8 = if (g.getStr("general.size_label")) |s| try sizeLabel(a, s) else try paramLabel(a, store);
    return llmEntry(a, arch, width, blocks, size_label);
}

fn llmEntry(a: std.mem.Allocator, arch: []const u8, width: usize, blocks: usize, size_label: []const u8) !Llm {
    const label = chat.archLabel(arch);
    return .{
        .arch = try a.dupe(u8, arch),
        .size_label = size_label,
        .width = width,
        .blocks = blocks,
        .supported = label != null,
        .vision = chat.archHasVision(arch),
        .class = try a.print("{s} {s}", .{ label orelse arch, size_label }),
    };
}

/// Quantizers spell the same model "4B" and "4.0B"; the zero fraction is noise
/// that would split one class in two. Owned by `a`.
fn sizeLabel(a: std.mem.Allocator, s: []const u8) ![]const u8 {
    if (std.mem.find(u8, s, ".0")) |dot| if (dot + 3 == s.len and std.ascii.isUpper(s[dot + 2])) {
        return a.print("{s}{c}", .{ s[0..dot], s[dot + 2] });
    };
    return a.dupe(u8, s);
}

/// "31B" from the tensor shapes, for a GGUF whose converter wrote no size label.
fn paramLabel(a: std.mem.Allocator, store: tp.weights.WeightStore) ![]const u8 {
    var params: u64 = 0;
    for (store.names()) |n| {
        const v = store.get(n) orelse continue;
        params += v.info.shape.count();
    }
    if (params >= 1_000_000_000) return a.print("{d}B", .{(params + 500_000_000) / 1_000_000_000});
    return a.print("{d}M", .{(params + 500_000) / 1_000_000});
}

// ── Tests ──────────────────────────────────────────────────────────────────

const testing = std.testing;

/// A safetensors file whose tensors are all zero: header plus a payload of the
/// right length, which is all a header-only probe ever checks.
fn stFile(gpa: std.mem.Allocator, specs: []const struct { name: []const u8, dims: []const usize }) ![]u8 {
    var header: std.ArrayList(u8) = .empty;
    defer header.deinit(gpa);
    var off: usize = 0;
    try header.append(gpa, '{');
    for (specs, 0..) |sp, i| {
        var n: usize = 4;
        for (sp.dims) |d| n *= d;
        if (i > 0) try header.append(gpa, ',');
        try header.print(gpa, "\"{s}\":{{\"dtype\":\"F32\",\"shape\":[", .{sp.name});
        for (sp.dims, 0..) |d, j| try header.print(gpa, "{s}{d}", .{ if (j > 0) "," else "", d });
        try header.print(gpa, "],\"data_offsets\":[{d},{d}]}}", .{ off, off + n });
        off += n;
    }
    try header.append(gpa, '}');
    const out = try gpa.alloc(u8, 8 + header.items.len + off);
    std.mem.writeInt(u64, out[0..8], header.items.len, .little);
    @memcpy(out[8 .. 8 + header.items.len], header.items);
    @memset(out[8 + header.items.len ..], 0);
    return out;
}

const TensorSpec = struct { name: []const u8, ne: []const u64 };

/// A GGUF of f32 tensors with the given (ggml, reversed) dims and the kv
/// strings/uints given. `token_embd.weight` canonicalizes to `embed_tokens.weight`,
/// `blk.N.attn_norm.weight` to `layers.N.input_layernorm.weight`.
fn ggufFile(
    gpa: std.mem.Allocator,
    strs: []const [2][]const u8,
    uints: []const struct { []const u8, u32 },
    tensors: []const TensorSpec,
) ![]u8 {
    var b = try tp.gguf.TestBuilder.init(gpa, 3, tensors.len, strs.len + uints.len);
    defer b.deinit();
    for (strs) |kv| try b.kvStr(kv[0], kv[1]);
    for (uints) |kv| try b.kvUint(kv[0], kv[1]);
    var off: usize = 0;
    for (tensors) |t| {
        try b.tensor(t.name, t.ne, 0, off);
        var bytes: usize = 4;
        for (t.ne) |d| bytes *= @intCast(d);
        off = std.mem.alignForward(usize, off + bytes, 32);
    }
    const data = try gpa.alloc(u8, off);
    defer gpa.free(data);
    @memset(data, 0);
    return b.finish(data);
}

const Tree = struct {
    tmp: testing.TmpDir,
    /// cwd-relative path of the tmp dir, which `scan` opens through cwd.
    root: []u8,

    fn init(gpa: std.mem.Allocator) !Tree {
        var tmp = testing.tmpDir(.{});
        errdefer tmp.cleanup();
        const root = try gpa.print(".zig-cache/tmp/{s}", .{tmp.sub_path});
        return .{ .tmp = tmp, .root = root };
    }

    fn put(self: *Tree, io: std.Io, sub: []const u8, data: []const u8) !void {
        if (std.Io.Dir.path.dirname(sub)) |d| self.tmp.dir.createDirPath(io, d) catch {};
        try self.tmp.dir.writeFile(io, .{ .sub_path = sub, .data = data });
    }

    fn deinit(self: *Tree, gpa: std.mem.Allocator) void {
        gpa.free(self.root);
        self.tmp.cleanup();
    }
};

fn fixtureTree(gpa: std.mem.Allocator, io: std.Io) !Tree {
    var t = try Tree.init(gpa);
    errdefer t.deinit(gpa);

    // Qwen3-4B: a chat model AND Z-Image's / Krea2-class encoder by width 2560.
    const q4b = try ggufFile(gpa, &.{ .{ "general.architecture", "qwen3" }, .{ "general.size_label", "4.0B" } }, &.{ .{ "qwen3.embedding_length", 2560 }, .{ "qwen3.block_count", 36 } }, &.{
        .{ .name = "token_embd.weight", .ne = &.{ 2560, 8 } },
        .{ .name = "blk.35.attn_norm.weight", .ne = &.{2560} },
    });
    defer gpa.free(q4b);
    try t.put(io, "llm/sub/Qwen3-4B-Q4_K_M.gguf", q4b);

    // Qwen3-0.6B: Anima's encoder, not Z-Image's.
    const q06 = try ggufFile(gpa, &.{ .{ "general.architecture", "qwen3" }, .{ "general.size_label", "0.6B" } }, &.{ .{ "qwen3.embedding_length", 1024 }, .{ "qwen3.block_count", 28 } }, &.{
        .{ .name = "token_embd.weight", .ne = &.{ 1024, 8 } },
        .{ .name = "blk.27.attn_norm.weight", .ne = &.{1024} },
    });
    defer gpa.free(q06);
    try t.put(io, "te/qwen3_06b.gguf", q06);

    // Gemma 4 31B, no size label: computed from the one tensor (8 x 5376 = 43k -> "0M").
    const g31 = try ggufFile(gpa, &.{.{ "general.architecture", "gemma4" }}, &.{ .{ "gemma4.embedding_length", 5376 }, .{ "gemma4.block_count", 60 } }, &.{.{ .name = "token_embd.weight", .ne = &.{ 5376, 8 } }});
    defer gpa.free(g31);
    try t.put(io, "llm/Gemma-4-31B.gguf", g31);

    // A 5120-wide, 64-layer chat model: H3's encoder width, not its depth.
    const q33 = try ggufFile(gpa, &.{ .{ "general.architecture", "qwen3" }, .{ "general.size_label", "33B" } }, &.{ .{ "qwen3.embedding_length", 5120 }, .{ "qwen3.block_count", 64 } }, &.{
        .{ .name = "token_embd.weight", .ne = &.{ 5120, 8 } },
        .{ .name = "blk.49.attn_norm.weight", .ne = &.{5120} },
        .{ .name = "blk.50.attn_norm.weight", .ne = &.{5120} },
        .{ .name = "blk.63.attn_norm.weight", .ne = &.{5120} },
    });
    defer gpa.free(q33);
    try t.put(io, "llm/Qwen3-33B.gguf", q33);

    // A Krea2 GGUF denoiser: an architecture string and no LLM metadata.
    const kdit = try ggufFile(gpa, &.{.{ "general.architecture", "krea2" }}, &.{}, &.{.{ .name = "blocks.0.attn.wq.weight", .ne = &.{ 8, 8 } }});
    defer gpa.free(kdit);
    try t.put(io, "ckpt/krea2/krea2-q8_0.gguf", kdit);

    // Two towers: the 12B one (3840) and a 31B one (5376). Only the second fits.
    const t12 = try ggufFile(gpa, &.{ .{ "general.architecture", "clip" }, .{ "general.type", "mmproj" }, .{ "clip.vision.projector_type", "gemma4uv" } }, &.{.{ "clip.vision.projection_dim", 3840 }}, &.{});
    defer gpa.free(t12);
    try t.put(io, "llm/mmproj-gemma-4-12b.gguf", t12);
    const t31 = try ggufFile(gpa, &.{ .{ "general.architecture", "clip" }, .{ "general.type", "mmproj" }, .{ "clip.vision.projector_type", "gemma4v" } }, &.{.{ "clip.vision.projection_dim", 5376 }}, &.{});
    defer gpa.free(t31);
    try t.put(io, "llm/mmproj-gemma-4-31b.gguf", t31);

    // An architecture this build has no stepper for.
    const bert = try ggufFile(gpa, &.{ .{ "general.architecture", "bert" }, .{ "general.size_label", "137M" } }, &.{.{ "bert.embedding_length", 768 }}, &.{.{ .name = "token_embd.weight", .ne = &.{ 768, 4 } }});
    defer gpa.free(bert);
    try t.put(io, "llm/nomic-embed.gguf", bert);

    // A bundled SDXL checkpoint: UNet + CLIP-L + VAE, no CLIP-G.
    const sdxl = try stFile(gpa, &.{
        .{ .name = "model.diffusion_model.label_emb.0.0.weight", .dims = &.{ 4, 4 } },
        .{ .name = "model.diffusion_model.input_blocks.0.0.weight", .dims = &.{ 4, 4, 3, 3 } },
        .{ .name = "conditioner.embedders.0.transformer.text_model.final_layer_norm.weight", .dims = &.{768} },
        .{ .name = "first_stage_model.decoder.conv_in.weight", .dims = &.{ 8, 4, 3, 3 } },
    });
    defer gpa.free(sdxl);
    try t.put(io, "ckpt/sdxl/dreamshaperXL.safetensors", sdxl);

    // A standalone 4-channel KL VAE (SD family) and a 16-channel one (Z-Image).
    const vae4 = try stFile(gpa, &.{.{ .name = "decoder.conv_in.weight", .dims = &.{ 8, 4, 3, 3 } }});
    defer gpa.free(vae4);
    try t.put(io, "vae/sdxl.vae.safetensors", vae4);
    const vae16 = try stFile(gpa, &.{.{ .name = "decoder.conv_in.weight", .dims = &.{ 8, 16, 3, 3 } }});
    defer gpa.free(vae16);
    try t.put(io, "vae/ae.safetensors", vae16);

    // The Wan approx-VAE preview decoder.
    const taew = try stFile(gpa, &.{.{ .name = "decoder.1.weight", .dims = &.{ 4, 16, 3, 3 } }});
    defer gpa.free(taew);
    try t.put(io, "vae_approx/taew2_1.safetensors", taew);

    // Junk with the right extension, and a file the walker must skip.
    try t.put(io, "vae/broken.safetensors", "not a checkpoint at all");
    try t.put(io, "README.md", "hello");
    return t;
}

fn entryNamed(cat: *const Catalog, stem: []const u8) *const Entry {
    for (cat.entries) |*e| if (std.mem.eql(u8, e.stem(), stem)) return e;
    unreachable;
}

test "scan classifies every fixture by what the engine says it is" {
    const gpa = testing.allocator;
    const io = testing.io;
    var tree = try fixtureTree(gpa, io);
    defer tree.deinit(gpa);

    var rep: ScanReport = .{};
    var cat = try scan(gpa, io, &.{tree.root}, &.{}, null, &rep);
    defer cat.deinit();
    errdefer std.debug.print("report {any}\n", .{rep});
    try testing.expectEqual(@as(usize, 13), rep.files);
    try testing.expectEqual(@as(usize, 13), rep.probed);
    try testing.expectEqual(@as(usize, 0), rep.bad_folders);
    try testing.expectEqual(@as(usize, 13), cat.entries.len);

    const q4b = entryNamed(&cat, "Qwen3-4B-Q4_K_M");
    try testing.expect(q4b.isChatModel());
    try testing.expectEqualStrings("Qwen 3 4B", q4b.llm.?.class);
    try testing.expect(!q4b.llm.?.vision);
    // ...and it is Z-Image's encoder, Krea2's by width too, but never Anima's.
    try testing.expect(q4b.side.has(.zimage, .conditioner));
    try testing.expect(!q4b.side.has(.anima, .conditioner));
    try testing.expect(!q4b.side.has(.sd15, .conditioner));

    const q06 = entryNamed(&cat, "qwen3_06b");
    try testing.expect(q06.side.has(.anima, .conditioner));
    try testing.expect(!q06.side.has(.zimage, .conditioner));

    // Right width for H3, wrong depth: not its encoder. Still a chat model.
    const q33 = entryNamed(&cat, "Qwen3-33B");
    try testing.expect(q33.isChatModel());
    try testing.expect(!q33.side.has(.minimax_h3, .conditioner));
    try testing.expect(!q33.side.any());

    // A diffusion GGUF is a checkpoint, never an "unsupported LLM".
    const kdit = entryNamed(&cat, "krea2-q8_0");
    try testing.expect(kdit.llm == null);
    try testing.expectEqual(Family.krea2, kdit.ckpt.?.family);
    try testing.expectEqual(@as(usize, 0), kdit.note.len);

    const g31 = entryNamed(&cat, "Gemma-4-31B");
    try testing.expect(g31.isChatModel());
    try testing.expect(g31.llm.?.vision);
    try testing.expectEqual(@as(u64, 5376), g31.llm.?.width);
    try testing.expectEqualStrings("Gemma 4 0M", g31.llm.?.class); // 43k params in the fixture

    const bert = entryNamed(&cat, "nomic-embed");
    try testing.expect(!bert.isChatModel());
    try testing.expect(bert.llm != null and !bert.llm.?.supported);
    try testing.expect(std.mem.find(u8, bert.note, "bert") != null);

    const sdxl = entryNamed(&cat, "dreamshaperXL");
    try testing.expectEqual(Family.sdxl, sdxl.ckpt.?.family);
    try testing.expect(sdxl.ckpt.?.contents.conditioner and sdxl.ckpt.?.contents.decoder);
    try testing.expect(!sdxl.ckpt.?.contents.conditioner2);

    const vae4 = entryNamed(&cat, "sdxl.vae");
    try testing.expect(vae4.side.has(.sd15, .decoder) and vae4.side.has(.sdxl, .decoder));
    try testing.expect(!vae4.side.has(.zimage, .decoder));
    const vae16 = entryNamed(&cat, "ae");
    try testing.expect(vae16.side.has(.zimage, .decoder));
    try testing.expect(!vae16.side.has(.sdxl, .decoder));

    const taew = entryNamed(&cat, "taew2_1");
    try testing.expect(taew.preview.has(.krea2) and taew.preview.has(.anima));
    try testing.expect(!taew.preview.has(.zimage));

    const broken = entryNamed(&cat, "broken");
    try testing.expect(broken.unused());
    try testing.expect(std.mem.startsWith(u8, broken.note, "unreadable"));
}

test "queries: classes, towers by width, side donors, previews" {
    const gpa = testing.allocator;
    const io = testing.io;
    var tree = try fixtureTree(gpa, io);
    defer tree.deinit(gpa);
    var cat = try scan(gpa, io, &.{tree.root}, &.{}, null, null);
    defer cat.deinit();

    const classes = try cat.llmClasses(gpa);
    defer Catalog.freeClasses(gpa, classes);
    // Two supported classes sorted by label, the unsupported one last.
    try testing.expectEqual(@as(usize, 5), classes.len);
    try testing.expectEqualStrings("Gemma 4 0M", classes[0].label);
    try testing.expectEqualStrings("Qwen 3 0.6B", classes[1].label);
    try testing.expectEqualStrings("Qwen 3 33B", classes[2].label);
    try testing.expectEqualStrings("Qwen 3 4B", classes[3].label); // "4.0B" normalized
    try testing.expect(!classes[4].supported);
    try testing.expectEqual(@as(usize, 1), classes[3].members.len);

    // Only the 5376-wide tower fits the 31B, though both are gemma4 towers.
    const g31 = cat.indexOf(entryNamed(&cat, "Gemma-4-31B").path).?;
    const towers = try cat.towersFor(gpa, g31);
    defer gpa.free(towers);
    try testing.expectEqual(@as(usize, 1), towers.len);
    try testing.expectEqualStrings("mmproj-gemma-4-31b", cat.entries[towers[0]].stem());
    // A text-only model gets no towers at all.
    const q4b = cat.indexOf(entryNamed(&cat, "Qwen3-4B-Q4_K_M").path).?;
    const none = try cat.towersFor(gpa, q4b);
    defer gpa.free(none);
    try testing.expectEqual(@as(usize, 0), none.len);

    // SDXL VAE candidates: the standalone file first, then the bundled checkpoint.
    const vaes = try cat.sidesFor(gpa, .sdxl, .decoder);
    defer gpa.free(vaes);
    try testing.expectEqual(@as(usize, 2), vaes.len);
    try testing.expectEqualStrings("sdxl.vae", cat.entries[vaes[0]].stem());
    try testing.expectEqualStrings("dreamshaperXL", cat.entries[vaes[1]].stem());
    // Nobody has a CLIP-G, so the SDXL second tower has no candidates.
    const te2 = try cat.sidesFor(gpa, .sdxl, .conditioner2);
    defer gpa.free(te2);
    try testing.expectEqual(@as(usize, 0), te2.len);

    const ck = try cat.checkpoints(gpa, .sdxl);
    defer gpa.free(ck);
    try testing.expectEqual(@as(usize, 1), ck.len);
    try testing.expect(cat.families().contains(.sdxl));
    try testing.expect(cat.families().contains(.krea2));
    try testing.expect(!cat.families().contains(.anima));

    const pv = try cat.previewsFor(gpa, .anima);
    defer gpa.free(pv);
    try testing.expectEqual(@as(usize, 1), pv.len);
}

test "a split checkpoint is one entry named by its model folder, and a diffusers VAE fits" {
    const gpa = testing.allocator;
    const io = testing.io;
    var tree = try Tree.init(gpa);
    defer tree.deinit(gpa);
    const s1 = try stFile(gpa, &.{.{ .name = "a", .dims = &.{4} }});
    defer gpa.free(s1);
    const s2 = try stFile(gpa, &.{.{ .name = "b", .dims = &.{8} }});
    defer gpa.free(s2);
    try tree.put(io, "Foo-1.5/transformer/m-00001-of-00002.safetensors", s1);
    try tree.put(io, "Foo-1.5/transformer/m-00002-of-00002.safetensors", s2);
    // Fibo's Wan 2.2 decoder at its 48-channel latent, under diffusers' names.
    const vae = try stFile(gpa, &.{
        .{ .name = "decoder.up_blocks.0.upsampler.time_conv.weight", .dims = &.{1} },
        .{ .name = "decoder.up_blocks.0.resnets.0.norm1.gamma", .dims = &.{ 1024, 1, 1, 1 } },
        .{ .name = "decoder.conv_in.weight", .dims = &.{ 1024, tp.models.fibo.channels, 3, 3, 3 } },
    });
    defer gpa.free(vae);
    try tree.put(io, "Foo-1.5/vae/diffusion_pytorch_model.safetensors", vae);

    var cat = try scan(gpa, io, &.{tree.root}, &.{}, null, null);
    defer cat.deinit();
    try testing.expectEqual(@as(usize, 2), cat.entries.len);
    const split = cat.entries[0];
    try testing.expect(std.mem.endsWith(u8, split.path, "m-00001-of-00002.safetensors"));
    try testing.expectEqualStrings("Foo-1.5", split.stem());
    try testing.expectEqual(@as(u64, s1.len + s2.len), split.size);
    try testing.expect(cat.entries[1].side.has(.fibo, .decoder));
}

test "a folder inside another listed folder, or a named file, is one entry" {
    const gpa = testing.allocator;
    const io = testing.io;
    var tree = try fixtureTree(gpa, io);
    defer tree.deinit(gpa);
    const sub = try std.Io.Dir.path.join(gpa, &.{ tree.root, "llm" });
    defer gpa.free(sub);
    const one = try std.Io.Dir.path.join(gpa, &.{ tree.root, "vae", "ae.safetensors" });
    defer gpa.free(one);

    var rep: ScanReport = .{};
    var cat = try scan(gpa, io, &.{ tree.root, sub }, &.{one}, null, &rep);
    defer cat.deinit();
    try testing.expectEqual(@as(usize, 13), cat.entries.len);
    try testing.expectEqual(@as(usize, 13), rep.files);

    // Only the file: one entry, and `append` re-probes it in place.
    var solo = try scan(gpa, io, &.{}, &.{one}, null, null);
    defer solo.deinit();
    try testing.expectEqual(@as(usize, 1), solo.entries.len);
    try testing.expect(solo.entries[0].side.has(.zimage, .decoder));
    const two = try std.Io.Dir.path.join(gpa, &.{ tree.root, "vae", "sdxl.vae.safetensors" });
    defer gpa.free(two);
    try solo.append(gpa, io, two);
    try solo.append(gpa, io, one);
    try testing.expectEqual(@as(usize, 2), solo.entries.len);
    try testing.expect(solo.find(two).?.side.has(.sdxl, .decoder));
    try testing.expectError(error.FileNotFound, solo.append(gpa, io, "/nonexistent/x.safetensors"));
}

test "index round trip, and a rescan reuses unchanged files" {
    const gpa = testing.allocator;
    const io = testing.io;
    var tree = try fixtureTree(gpa, io);
    defer tree.deinit(gpa);
    var cat = try scan(gpa, io, &.{tree.root}, &.{}, null, null);
    defer cat.deinit();

    const idx = try std.Io.Dir.path.join(gpa, &.{ tree.root, "index", "catalog.json" });
    defer gpa.free(idx);
    try cat.save(io, gpa, idx);
    var loaded = Catalog.load(gpa, io, idx);
    defer loaded.deinit();
    try testing.expectEqual(cat.entries.len, loaded.entries.len);
    for (cat.entries, loaded.entries) |a, b| {
        try testing.expectEqualStrings(a.path, b.path);
        try testing.expectEqual(a.size, b.size);
        try testing.expectEqual(a.mtime_ns, b.mtime_ns);
        try testing.expectEqual(a.header_hash, b.header_hash);
        try testing.expectEqual(a.ckpt, b.ckpt);
        try testing.expectEqual(a.side, b.side);
        try testing.expectEqual(a.preview, b.preview);
        try testing.expectEqualStrings(a.note, b.note);
        try testing.expectEqual(a.llm != null, b.llm != null);
        if (a.llm) |l| try testing.expectEqualStrings(l.class, b.llm.?.class);
    }

    // Everything unchanged: nothing is re-opened. Touch one file and only it is.
    var rep: ScanReport = .{};
    var again = try scan(gpa, io, &.{tree.root}, &.{}, &loaded, &rep);
    defer again.deinit();
    try testing.expectEqual(rep.files, rep.reused);
    try testing.expectEqual(@as(usize, 0), rep.probed);

    try tree.put(io, "vae/broken.safetensors", "still not a checkpoint, but longer");
    var rep2: ScanReport = .{};
    var third = try scan(gpa, io, &.{tree.root}, &.{}, &again, &rep2);
    defer third.deinit();
    try testing.expectEqual(@as(usize, 1), rep2.probed);
    try testing.expectEqual(rep2.files - 1, rep2.reused);

    // A missing index loads as empty, a missing folder is counted, not fatal.
    var empty = Catalog.load(gpa, io, "/nonexistent/tp-gui-catalog.json");
    defer empty.deinit();
    try testing.expectEqual(@as(usize, 0), empty.entries.len);

    // An index from a build that knew fewer roles is DISCARDED, not read with
    // the new fields defaulted. Reading it would leave every cached file
    // answering "I can be nothing" for the new role, and no rescan would fix
    // that: size and mtime still match, so `scan` reuses the entry. Both the
    // pre-envelope bare array and a wrong version number take that path.
    try tree.put(io, "index/old.json", "[{\"path\":\"/x.safetensors\",\"size\":1,\"mtime_ns\":1}]");
    const old_idx = try std.Io.Dir.path.join(gpa, &.{ tree.root, "index", "old.json" });
    defer gpa.free(old_idx);
    var bare = Catalog.load(gpa, io, old_idx);
    defer bare.deinit();
    try testing.expectEqual(@as(usize, 0), bare.entries.len);

    try tree.put(io, "index/v0.json", "{\"version\":0,\"entries\":[{\"path\":\"/x.safetensors\",\"size\":1,\"mtime_ns\":1}]}");
    const v0_idx = try std.Io.Dir.path.join(gpa, &.{ tree.root, "index", "v0.json" });
    defer gpa.free(v0_idx);
    var v0 = Catalog.load(gpa, io, v0_idx);
    defer v0.deinit();
    try testing.expectEqual(@as(usize, 0), v0.entries.len);

    // An index written by a build whose classification rules differ is dropped
    // for the same reason, and that one no hand bump announces: the entries are
    // shaped right and every one of them answers with the roles that build knew.
    // The version is the live one, so this keeps testing the rules stamp after a
    // hand bump instead of quietly retesting the version check.
    const other_rules = try gpa.print(
        "{{\"version\":{d},\"rules\":{d},\"entries\":[{{\"path\":\"/x.safetensors\",\"size\":1,\"mtime_ns\":1}}]}}",
        .{ Catalog.index_version, Catalog.rules_version +% 1 },
    );
    defer gpa.free(other_rules);
    try tree.put(io, "index/rules.json", other_rules);
    const rules_idx = try std.Io.Dir.path.join(gpa, &.{ tree.root, "index", "rules.json" });
    defer gpa.free(rules_idx);
    var rules = Catalog.load(gpa, io, rules_idx);
    defer rules.deinit();
    try testing.expectEqual(@as(usize, 0), rules.entries.len);
    // The wire does not ask: a host classifies with its own build.
    var wired = try Catalog.fromJson(gpa, other_rules);
    defer wired.deinit();
    try testing.expectEqual(@as(usize, 1), wired.entries.len);

    // ...and the CURRENT version is of course read, or the check above would
    // pass by rejecting everything.
    var good = Catalog.load(gpa, io, idx);
    defer good.deinit();
    try testing.expect(good.entries.len > 0);
    var rep3: ScanReport = .{};
    var gone = try scan(gpa, io, &.{"/nonexistent/tp-gui-models"}, &.{}, null, &rep3);
    defer gone.deinit();
    try testing.expectEqual(@as(usize, 1), rep3.bad_folders);
}

test "a wire catalog with hidden paths names files by id and stem, and the ids resolve at home" {
    const gpa = testing.allocator;
    const io = testing.io;
    var tree = try fixtureTree(gpa, io);
    defer tree.deinit(gpa);
    var cat = try scan(gpa, io, &.{tree.root}, &.{}, null, null);
    defer cat.deinit();
    try testing.expect(cat.entries.len > 2);

    const json = try cat.toWireJsonAlloc(gpa, true);
    defer gpa.free(json);
    // Nothing of the disk layout crosses: the root's name appears nowhere.
    try testing.expect(std.mem.find(u8, json, tree.root) == null);
    var wire = try Catalog.fromJson(gpa, json);
    defer wire.deinit();
    try testing.expectEqual(cat.entries.len, wire.entries.len);
    for (wire.entries) |*w| {
        errdefer std.debug.print("wire entry {s} / {s}\n", .{ w.path, w.name });
        const id = parseId(w.path) orelse return error.TestUnexpectedResult;
        try testing.expect(std.mem.findAny(u8, w.path, "/\\") == null);
        try testing.expect(std.mem.findAny(u8, w.name, "/\\") == null);
        // The same file at home: same stem, same roles, and the id text a
        // client would put in its settings resolves to it.
        const home = cat.byId(id) orelse return error.TestUnexpectedResult;
        try testing.expectEqualStrings(home.stem(), w.stem());
        try testing.expectEqual(home.ckpt, w.ckpt);
        try testing.expectEqual(home.side, w.side);
        try testing.expectEqual(id, w.id());
        try testing.expectEqual(home, cat.resolve(w.path).?);
    }
    // A plain path still resolves, an unknown id does not.
    try testing.expectEqual(&cat.entries[0], cat.resolve(cat.entries[0].path).?);
    try testing.expect(cat.resolve("id:0000000000000000") == null);
    try testing.expect(parseId("id:xyz") == null);
    var buf: [id_text_len]u8 = undefined;
    try testing.expectEqualStrings("id:00000000000000ff", idText(0xff, &buf));
    // Same stem, size and header anywhere is one id; a different size or a
    // different header (a re-export under the old name) is not.
    try testing.expectEqual(modelId("a", 5, 9), modelId("a", 5, 9));
    try testing.expect(modelId("a", 5, 9) != modelId("a", 6, 9));
    try testing.expect(modelId("a", 5, 9) != modelId("a", 5, 10));
    // A scan hashes every header it parsed; a file it could not read hashes to 0,
    // and `fileId` computes what the scan did.
    for (cat.entries) |*e| {
        errdefer std.debug.print("entry {s}\n", .{e.path});
        try testing.expectEqual(e.note.len == 0 or !std.mem.startsWith(u8, e.note, "unreadable"), e.header_hash != 0);
        if (e.header_hash != 0) try testing.expectEqual(e.id(), try fileId(gpa, io, e.path));
        // The GGUF hash covers the table exactly, however the header was read.
        if (e.header_hash != 0 and std.ascii.endsWithIgnoreCase(e.path, ".gguf")) {
            var c: pipeline.Container = .{ .gguf = try tp.Gguf.openHeaderChunked(gpa, io, std.Io.Dir.cwd(), e.path, 24) };
            defer c.deinit();
            try testing.expectEqual(e.header_hash, headerHash(&c));
        }
    }
    const a_ent = entryNamed(&cat, "ae");
    const v_ent = entryNamed(&cat, "sdxl.vae");
    try testing.expect(a_ent.header_hash != v_ent.header_hash);
    // The plain form is the index document itself.
    const plain = try cat.toWireJsonAlloc(gpa, false);
    defer gpa.free(plain);
    try testing.expect(std.mem.find(u8, plain, tree.root) != null);
}

// A reference is a path or an id text, and an id is not a name. Every label in
// the app derives from `refName`, because the one that did not put a hex id in
// front of the user the moment a model lived only on another machine.
test "a reference is named from the catalog, never from its own text" {
    const gpa = testing.allocator;
    // What a remote host sends: an id for a path, and the stem beside it.
    var remote: Entry = .{ .path = "", .size = 900, .mtime_ns = 1, .name = "wan_2.1_vae" };
    var id_buf: [id_text_len]u8 = undefined;
    remote.path = idText(modelId("wan_2.1_vae", 900, 0), &id_buf);
    var cat = try Catalog.fromEntries(gpa, &.{
        .{ .path = "/models/vae/local_vae.safetensors", .size = 10, .mtime_ns = 1 },
        remote,
    });
    defer cat.deinit();

    try testing.expectEqualStrings("wan_2.1_vae", cat.refName(remote.path));
    try testing.expectEqualStrings("local_vae", cat.refName("/models/vae/local_vae.safetensors"));
    // A path nothing knows is still best named by its own basename.
    try testing.expectEqualStrings("mystery", cat.refName("/elsewhere/mystery.safetensors"));
    // An id nothing knows has no name to give, and the hex is not one.
    var gone: [id_text_len]u8 = undefined;
    try testing.expectEqualStrings("a model no host has", cat.refName(idText(modelId("gone", 1, 0), &gone)));
}

// The same file reached two ways is one file: after a pull the config holds the
// id it asked for while the catalog now has a real path for those bytes.
test "an id and the path it resolves to name the same file" {
    const gpa = testing.allocator;
    var cat = try Catalog.fromEntries(gpa, &.{
        .{ .path = "/models/loras/ink.safetensors", .size = 40, .mtime_ns = 1 },
    });
    defer cat.deinit();
    var id_buf: [id_text_len]u8 = undefined;
    const as_id = idText(modelId("ink", 40, 0), &id_buf);
    try testing.expect(cat.resolve(as_id) == cat.resolve("/models/loras/ink.safetensors"));
    try testing.expect(cat.resolve(as_id) != null);
}

// The menu reads a LoRA's triggers from a merged catalog (`fromEntries`) of
// catalogs that came over the wire, so both copies must keep them.
test "a LoRA's trigger words survive the copy and the wire" {
    const gpa = testing.allocator;
    var words = [_][]const u8{ "xibalba", "ink wash" };
    var src = try Catalog.fromEntries(gpa, &.{
        .{ .path = "/models/loras/ink.safetensors", .size = 40, .mtime_ns = 1, .lora = .{
            .triggers = .{ .words = &words, .source = .captions },
        } },
        .{ .path = "/models/loras/turbo.safetensors", .size = 41, .mtime_ns = 1, .lora = .{
            .triggers = .{ .source = .metadata },
        } },
    });
    defer src.deinit();
    words[0] = "overwritten";

    const json = try src.toWireJsonAlloc(gpa, true);
    defer gpa.free(json);
    var back = try Catalog.fromJson(gpa, json);
    defer back.deinit();
    const ink = back.entries[0].lora.?.triggers;
    try testing.expectEqual(lora_meta.Source.captions, ink.source);
    try testing.expectEqual(@as(usize, 2), ink.words.len);
    try testing.expectEqualStrings("xibalba", ink.words[0]);
    try testing.expectEqualStrings("ink wash", ink.words[1]);
    try testing.expect(back.entries[1].lora.?.triggers.alwaysOn());
}
