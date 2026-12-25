//! Chat session for tp-gui: owns the resident LLM (qwen3 / qwen35 / gemma3 /
//! gemma4 on the CUDA backends, see `Arch`) and runs generation on a
//! background thread, streaming decoded tokens back to the UI through a
//! mutex-guarded queue.
//!
//! Threading contract:
//!  - The engine thread (`Driver.engine_thread`, the host's loop) calls `submit`
//!    (starts a turn) and `poll` (drains streamed bytes into the live assistant
//!    message, joins a finished worker). It only touches `messages` and `ids`
//!    while no worker is running (`submit` refuses to start a second turn, so
//!    the two never race). Comments below that say "UI thread" mean this one.
//!  - The worker thread runs `engine.generate`, whose per-token writes land in
//!    `TokenSink.drain`, the only place `pending` is written. `drain` fires the
//!    SDL wakeup so the event-driven render loop repaints promptly.
//!  - `complete` runs a prompt outside the transcript on the same worker, one job
//!    at a time with turns, on a sequence of its own (`tp_runtime.seq`).
const std = @import("std");
const tp = @import("TensorPencil");
const build_options = @import("build_options");
extern fn getenv(name: [*:0]const u8) ?[*:0]const u8;

/// The two dumps below print the user's own prompt and reply. Under
/// `-Dprivacy` (the default) they are not compiled at all, so a host cannot be
/// talked into emitting either; `-Dprivacy=false` builds them back for
/// `chat-probe`, which is where template work happens.
const content_dumps = !build_options.privacy;
const config = @import("shared").config;
const toolcall = @import("shared").toolcall;
const pipeline_map = @import("shared").pipeline_map;
const diffuser = @import("diffuser.zig");
const turn_stats = @import("shared").turn_stats;

const qwen3 = tp.models.qwen3;
const qwen3_cuda = tp.models.qwen3_cuda;
const qwen3_gpu = tp.models.qwen3_gpu;
const qwen35_gpu = tp.models.qwen35_gpu;
const qwen35 = tp.models.qwen35;
const qwen35_cuda = tp.models.qwen35_cuda;
const k2 = tp.models.k2_horizon;
const k2_cuda = tp.models.k2_horizon_cuda;
const k2_gpu = tp.models.k2_horizon_gpu;
const vit35 = tp.models.vit35;
const vit35_cuda = tp.models.vit35_cuda;
const vit35_gpu = tp.models.vit35_gpu;
const gemma3 = tp.models.gemma3;
const gemma3_cuda = tp.models.gemma3_cuda;
const gemma3_gpu = tp.models.gemma3_gpu;
const gemma_vit = tp.models.gemma_vit;
const gemma_vit_cuda = tp.models.gemma_vit_cuda;
const gemma_vit_gpu = tp.models.gemma_vit_gpu;
const gemma4 = tp.models.gemma4;
const gemma4_cuda = tp.models.gemma4_cuda;
const gemma4_gpu = tp.models.gemma4_gpu;
const gemma4_vit = tp.models.gemma4_vit;
const gemma4_vit_cuda = tp.models.gemma4_vit_cuda;
const gemma4_vit_gpu = tp.models.gemma4_vit_gpu;
const gemma4v_vit = tp.models.gemma4v_vit;
const gemma4v_vit_cuda = tp.models.gemma4v_vit_cuda;
const gemma4v_vit_gpu = tp.models.gemma4v_vit_gpu;
const muse_glimmer_vit = tp.models.muse_glimmer_vit;
const muse_glimmer_vit_cuda = tp.models.muse_glimmer_vit_cuda;
const muse_glimmer_vit_gpu = tp.models.muse_glimmer_vit_gpu;

/// A model family's prompt, template, KV layout and vision conventions, which do
/// not depend on the backend its stepper runs on.
const Family = enum { qwen3, qwen35, k2_horizon, gemma3, gemma4, muse_glimmer };

/// The resident LLM, its stepper and its vision tower. `model` retains a
/// `*const lm`, so a bundle must live at a stable address (it does, inside the
/// heap-pinned Session).
fn Bundle(comptime fam: Family, comptime be: device.Kind, comptime Lm: type, comptime Model: type, comptime Vit: type) type {
    return struct {
        pub const family = fam;
        /// The device arm `model` and `vit` were built on.
        pub const backend: std.meta.Tag(device.Device) = switch (be) {
            .zig_cuda, .cuda => .cuda,
            .vulkan => .vulkan,
        };
        lm: Lm,
        model: Model,
        vit: ?Vit = null,
    };
}

/// `Stepper`, once it answers everything `Twin` (its family's CUDA stepper) does that
/// the chat session calls (`llm.stepper`); a compile error naming what it lacks
/// otherwise.
fn Contracted(comptime Twin: type, comptime Stepper: type) type {
    const gaps = tp.llm.stepper.missing(Twin, Stepper);
    if (gaps.len != 0) {
        var list: []const u8 = "";
        for (gaps) |g| list = list ++ " " ++ g;
        @compileError(@typeName(Stepper) ++ " lacks, against " ++ @typeName(Twin) ++ ":" ++ list);
    }
    return Stepper;
}

/// One arm per family and backend. Code that differs by family switches on
/// `@TypeOf(a.*).family`, never on the arm, so a backend's arm needs no branch of
/// its own. The tag is set once at init.
const Arch = union(enum) {
    qwen3: Bundle(.qwen3, .cuda, qwen3.CausalLM, qwen3_cuda.CudaLM, NoVit),
    qwen35: Bundle(.qwen35, .cuda, qwen35.Model, qwen35_cuda.CudaLM, vit35.Vit),
    k2_horizon: Bundle(.k2_horizon, .cuda, k2.Model, k2_cuda.CudaLM, NoVit),
    gemma3: Bundle(.gemma3, .cuda, gemma3.Model, gemma3_cuda.CudaLM, gemma_vit.Vit),
    gemma4: Bundle(.gemma4, .cuda, gemma4.Model, gemma4_cuda.CudaLM, Gemma4Vit),
    muse_glimmer: Bundle(.muse_glimmer, .cuda, gemma4.Model, gemma4_cuda.CudaLM, muse_glimmer_vit.Vit),
    qwen3_vk: Bundle(.qwen3, .vulkan, qwen3.CausalLM, Contracted(qwen3_cuda.CudaLM, qwen3_gpu.VulkanLM), NoVit),
    qwen35_vk: Bundle(.qwen35, .vulkan, qwen35.Model, Contracted(qwen35_cuda.CudaLM, qwen35_gpu.VulkanLM), vit35.Vit),
    gemma3_vk: Bundle(.gemma3, .vulkan, gemma3.Model, Contracted(gemma3_cuda.CudaLM, gemma3_gpu.VulkanLM), gemma_vit.Vit),
    gemma4_vk: Bundle(.gemma4, .vulkan, gemma4.Model, Contracted(gemma4_cuda.CudaLM, gemma4_gpu.VulkanLM), Gemma4Vit),
    muse_glimmer_vk: Bundle(.muse_glimmer, .vulkan, gemma4.Model, Contracted(gemma4_cuda.CudaLM, gemma4_gpu.VulkanLM), muse_glimmer_vit.Vit),
    k2_horizon_vk: Bundle(.k2_horizon, .vulkan, k2.Model, Contracted(k2_cuda.CudaLM, k2_gpu.VulkanLM), NoVit),

    fn family(self: *const Arch) Family {
        return switch (self.*) {
            inline else => |*a| @TypeOf(a.*).family,
        };
    }
};

/// Either gemma4 vision tower, chosen by the mmproj's projector_type: the
/// shallow "gemma4uv" unified embedder (12B; device-side on CUDA) or the full
/// "gemma4v" SigLIP tower (31B; CPU forward). Both expose {embeds, grid_w,
/// grid_h}, so one gemma4 bundle can carry whichever the mmproj provides.
const Gemma4Vit = union(enum) {
    uv: gemma4_vit.Vit,
    v: gemma4v_vit.Vit,
    pub fn deinit(self: *Gemma4Vit) void {
        switch (self.*) {
            inline else => |*t| t.deinit(),
        }
    }
};

/// Placeholder tower type for text-only architectures (plain qwen3): satisfies
/// the duck-typed `vit` field the arch bundles share; always null.
const NoVit = struct {
    pub fn deinit(self: *NoVit) void {
        _ = self;
    }
};
const device = tp.llm.device;
const engine = tp.llm.engine;
const pause_gate = tp.ops.pause;
const sample = tp.llm.sample;
const session = tp.llm.session;
const kv_cache = tp.llm.kv_cache;
const chat = tp.llm.chat;
const chat_template = tp.llm.chat_template;
const vram = tp.vram;
const residency = tp.models.residency;
const bnd = tp.models.boundary;
const pipeline = tp.pipeline;
const Tokenizer = tp.tokenizer.Tokenizer;
const Gguf = tp.Gguf;
const Container = tp.Container;
const model_file = tp.llm.model_file;

/// Qwen3.5 from any container: llama.cpp's names in a GGUF, HF's in safetensors.
fn loadQwen35(arena: std.mem.Allocator, file: *const Container) !qwen35.Model {
    return switch (file.*) {
        .gguf => |*g| qwen35.Model.load(arena, g),
        .safetensors, .sharded, .pth => qwen35.Model.loadHf(arena, file.store()),
    };
}

/// The GGUF behind an architecture that only loads from one. `model_file.arch`
/// names no other architecture for a safetensors file, so this is unreachable
/// from `Session.init`; it errors rather than asserts so a new arm cannot crash.
fn ggufOf(file: *const Container) !*const Gguf {
    return switch (file.*) {
        .gguf => |*g| g,
        .safetensors, .sharded, .pth => error.NotAChatModel,
    };
}

/// Upper bound on the auto-sized KV window when the caller passes no explicit
/// `max_context` (mirrors the tp-llm CLI). A model can advertise a very large
/// trained context; this keeps the ceiling sane while still far above the old
/// fixed 16384. Growth is lazy, so this only bounds the maximum, not up-front
/// VRAM.
const auto_context_cap: usize = 128 << 10;

/// Family fallback trained context when the GGUF omits `<arch>.context_length`.
const default_trained_context: usize = 32768;

/// Raw decoded image (packed RGB) awaiting vision encoding.
const RawImage = struct { rgb: []u8, width: usize, height: usize };

/// Diffusion helpers live in diffuser.zig; aliased so consumers keep their
/// `chat.*` references.
const parseGenAttrs = diffuser.parseGenAttrs;
const applyGenAttr = diffuser.applyGenAttr;
const rgbToRgba = tp.image.rgbToRgba;
const freeGenImage = diffuser.freeGenImage;

/// Tool-only description of the `<image>...</image>` image tool. This is NOT a
/// full system prompt, it carries no persona, and is appended to the user's
/// configured system prompt only when a diffusion model is available.
const image_tool_prompt =
    \\# Image generation tool
    \\You can generate images. When the user asks you to create, draw, generate, paint, or show an image, produce it by writing a tool call on its own line in EXACTLY this format:
    \\<image>a vivid, detailed description of the image</image>
    \\Only a tool call written on its own line generates an image. You may mention the tag inline while explaining, and you may reason about it in your thoughts, without triggering anything — a generation happens ONLY when you commit to it by writing the tag on its own line in your reply.
    \\You may call the tool multiple times in a single response if the user requests multiple images, there is no limit.
    \\Write a rich prompt covering subject, setting, style, lighting, mood, and composition. The image is generated and shown to the user automatically. When the user asks for a change, emit a new, updated tool call.
    \\Do not set a size unless the user asks for a specific size or aspect ratio: an omitted size uses the user's preset. Likewise leave steps and seed out unless the user wants more detail or a repeatable result:
    \\<image width=1024 height=1536 steps=12 seed=42>a tall portrait…</image>
    \\width/height are rounded to multiples of 16. Reuse a prior seed when asked to modify a previous generation, or change the seed when asked to generate variations.
;

/// The same tool for models with a native tool-call format (K2 Horizon): the
/// template renders this declaration and its own call syntax into the system
/// turn, and `toolcall.nextImageCall` maps the call back to an image request.
const image_tool_decl = [_]chat_template.Tool{.{
    .name = toolcall.image_tool_name,
    .description = "Generate an image and show it to the user. Call it when the user asks you to create, draw, generate, paint, or show an image; call it once per image requested, there is no limit. Write a rich prompt covering subject, setting, style, lighting, mood, and composition. Pass only the prompt unless the user asks for a specific size, aspect ratio, more detail, or a repeatable result: omitted settings use the user's preset. When the user asks for a change, call it again with an updated prompt; reuse a prior seed to modify a previous image, change it for variations.",
    .parameters_json =
    \\{"type":"object","properties":{"prompt":{"type":"string","description":"A vivid, detailed description of the image"},"width":{"type":"integer","description":"Pixels, rounded to a multiple of 16. Only when the user asks for a size or aspect ratio; omit to use the preset"},"height":{"type":"integer","description":"Pixels, rounded to a multiple of 16. Only when the user asks for a size or aspect ratio; omit to use the preset"},"steps":{"type":"integer","description":"Sampling steps. Only when the user asks for more detail; omit to use the preset"},"seed":{"type":"integer","description":"Only for a repeatable result or to modify a previous image"}},"required":["prompt"]}
    ,
}};

/// Whether the loaded model calls tools through its own template-rendered
/// format, so the image tool is declared (`imageTools`) instead of described:
/// K2 Horizon, Muse Glimmer, and Beers, which calls a declared tool far more
/// reliably than it writes the tag (it drops the `<tool_call>` tags;
/// `toolcall` reads it bare).
fn nativeImageTool() bool {
    return chat.family == .k2_horizon or chat.family == .muse_glimmer or native_tool_model;
}

/// Set on every load; see `nativeImageTool`.
var native_tool_model: bool = false;

fn imageTools(images_enabled: bool) ?[]const chat_template.Tool {
    return if (images_enabled and nativeImageTool()) &image_tool_decl else null;
}

/// Compose the effective system prompt: the configured base, with the
/// image-tool description appended when the image tool is available and the
/// family has no native tool format. Empty sends no system turn, which leaves a
/// template its own default (Magistral's turns its thinking on). Shared by session
/// init and the live `updateSettings` restage so both build it the same way. Caller
/// owns the returned slice.
fn composeSystemText(gpa: std.mem.Allocator, images_enabled: bool, base: []const u8) ![]u8 {
    if (images_enabled and !nativeImageTool()) {
        if (base.len == 0) return gpa.dupe(u8, image_tool_prompt);
        return gpa.print("{s}\n\n{s}", .{ base, image_tool_prompt });
    }
    return gpa.dupe(u8, base);
}

/// A system prompt as the user set it (`base`, what a reply records) and as the
/// model is sent it (`text`). gpa-owned, built and freed together.
const SystemPrompt = struct {
    base: []const u8 = "",
    text: []const u8 = "",

    fn init(gpa: std.mem.Allocator, images_enabled: bool, base: []const u8) !SystemPrompt {
        const text = try composeSystemText(gpa, images_enabled, base);
        errdefer gpa.free(text);
        return .{ .base = try gpa.dupe(u8, base), .text = text };
    }

    fn deinit(self: SystemPrompt, gpa: std.mem.Allocator) void {
        gpa.free(self.base);
        gpa.free(self.text);
    }

    fn eql(a: SystemPrompt, b: SystemPrompt) bool {
        return std.mem.eql(u8, a.base, b.base) and std.mem.eql(u8, a.text, b.text);
    }
};

pub const Role = enum { user, assistant };

/// Re-exported from the diffusion engine so consumers keep using `chat.*`.
pub const GenStatus = diffuser.GenStatus;
pub const GenImage = diffuser.GenImage;
pub const ImageId = diffuser.ImageId;

/// What a message's footer reports: how much of the turn was prompt, how much
/// was generation, and where the context stood afterwards. ONE struct for both
/// roles, a user message's variant carries the prompt half, an assistant
/// variant the generation half, because it is the same question ("what did
/// this turn cost") asked at two points in the same turn, and the two halves
/// are measured by the same worker pass.
///
/// Published by the generation worker and folded into the transcript by `poll`
/// on the UI thread, like `pending`: only the UI thread ever touches
/// `messages`. While a reply streams, the generation fields come from
/// `engine.Progress` and update every frame.
///
/// Defined in `turn_stats.zig` (pure std, unit-tested) with its formatting.
pub const TurnStats = turn_stats.TurnStats;

/// One take of a message: its streamed text plus the images that take
/// requested. Assistant messages accumulate variants as the user regenerates
/// (the ‹/› buttons); user messages always have exactly one.
pub const Variant = struct {
    /// UTF-8 text; grows as tokens stream in (assistant) or fixed (user).
    text: std.ArrayList(u8) = .empty,
    /// Images requested by this (assistant) variant, in emission order. Ids
    /// into the engine's list; one that no longer resolves renders as gone.
    images: std.ArrayList(ImageId) = .empty,
    /// Set once the completed variant has been scanned for image tool calls.
    images_scanned: bool = false,
    /// Set once the completed variant's raw text has been dumped (TP_DUMP_REPLY).
    reply_dumped: bool = false,
    /// Whether the prompt this variant was generated from already had the
    /// reasoning block OPEN (the render-driven template primes
    /// `...assistant\n<think>\n`), so the text starts inside the thought and only
    /// ever emits the CLOSE marker. Recorded per variant rather than per session
    /// because a session can render both ways over its lifetime, thinking can be
    /// toggled, and a vision turn falls back to the unprimed hand glue.
    /// Consumed by `toolcall.splitThought`; see there for why it matters.
    thought_primed: bool = false,
    /// The reasoning markers of the template that GENERATED this text, and the
    /// model it came from. gpa-owned; empty means "not recorded".
    ///
    /// Markers are a property of the model that produced the reply, NOT of
    /// whatever is loaded now. Splitting a stored turn with the live model's
    /// markers is wrong across a model swap and impossible with nothing loaded,
    /// which is how a reopened conversation ended up showing a bare `</think>`
    /// in its prose. The strings are stored rather than the family they came
    /// from, because a family is a key into a table we still edit, and a
    /// fine-tune can emit markers its base family does not.
    ///
    /// NOTE the markers we record are themselves only as good as
    /// `chat.reasoningFor`, which guesses per family.
    reason_open: []u8 = "",
    reason_close: []u8 = "",
    gen_model: []u8 = "",
    /// The system prompt this take was generated under, as the user set it
    /// ("" when none was sent). gpa-owned; null is not recorded.
    gen_system: ?[]u8 = null,
    /// This take's measurement, shown in the message footer (see `TurnStats`).
    /// Per VARIANT, not per message: each regenerate is its own turn, with its
    /// own rates and its own context length.
    stats: TurnStats = .{},

    /// The markers to split THIS variant with: the ones recorded when it was
    /// generated, else the live model's, else none.
    ///
    /// Falling back to the live model keeps turns from before this was recorded
    /// working whenever a compatible model is loaded. With nothing loaded we
    /// deliberately do NOT guess: a wrong split silently eats or invents part of
    /// a reply, which is worse than showing the markers.
    pub fn markersFor(v: *const Variant) ?toolcall.Reasoning {
        if (v.reason_open.len > 0 and v.reason_close.len > 0) {
            return .{ .open = v.reason_open, .close = v.reason_close };
        }
        const r = chat.reasoning() orelse return null;
        return .{ .open = r.open, .close = r.close };
    }

    /// What this reply hands a later render: its text as generated when the loaded
    /// model writes its markers (`owns`), so a model's own turns render
    /// byte-identically and keep their cached prefix; else the answer and the
    /// thought apart, so another model's markup never reaches the prompt as prose.
    pub fn replayParts(v: *const Variant, owns: *const fn (toolcall.Reasoning) bool) ReplayParts {
        const gen: toolcall.Reasoning = if (v.reason_open.len > 0 and v.reason_close.len > 0)
            .{ .open = v.reason_open, .close = v.reason_close }
        else
            return .{ .content = v.text.items };
        // Muse's raw text is recipient-protocol markup, never plain prose: even
        // for the model that wrote it, replaying the raw string through the
        // template's `content` escapes `<|` and duplicates headers. Parse it
        // into structured parts so its own turns re-render byte-identically.
        if (toolcall.isMuseReasoning(gen)) {
            const m = toolcall.splitMuse(v.text.items);
            return .{ .content = m.answer, .reasoning = m.think, .tool = m.tool };
        }
        if (owns(gen)) return .{ .content = v.text.items };
        const s = toolcall.splitThought(v.text.items, gen, v.thought_primed);
        return .{ .content = s.answer, .reasoning = s.think, .tool = s.tool };
    }

    pub fn deinit(self: *Variant, gpa: std.mem.Allocator) void {
        self.text.deinit(gpa);
        if (self.reason_open.len > 0) gpa.free(self.reason_open);
        if (self.reason_close.len > 0) gpa.free(self.reason_close);
        if (self.gen_model.len > 0) gpa.free(self.gen_model);
        if (self.gen_system) |g| gpa.free(g);
        self.images.deinit(gpa);
    }
};

/// The system prompt the conversation last ran under: its latest reply that
/// recorded one. Null when none did (a transcript saved before replies recorded it).
pub fn recordedSystem(msgs: []const Message) ?[]const u8 {
    var i = msgs.len;
    while (i > 0) {
        i -= 1;
        if (msgs[i].role != .assistant) continue;
        if (msgs[i].activeConst().gen_system) |g| return g;
    }
    return null;
}

fn liveOwns(r: toolcall.Reasoning) bool {
    return chat.ownsReasoning(.{ .open = r.open, .close = r.close });
}

pub const ReplayParts = struct { content: []const u8, reasoning: ?[]const u8 = null, tool: ?[]const u8 = null };

pub const Message = struct {
    role: Role,
    /// A note the APP wrote, not the user: an image tool outcome. Carried in a
    /// user turn because that is the only inbound role every chat template
    /// renders, but shown as a note rather than a bubble, and never treated as
    /// something the user typed.
    synthetic: bool = false,
    /// The message's takes, oldest first, always at least one (init/adopt
    /// guarantee it). `cur` selects the ACTIVE take: the one the UI displays
    /// and the one the model context contains. Regeneration appends a variant;
    /// ‹/› navigation moves `cur`.
    variants: std.ArrayList(Variant) = .empty,
    cur: usize = 0,
    /// Images the user attached to this (user) message, displayed inline and
    /// the re-encode source when the following response is regenerated.
    attachments: std.ArrayList(*GenImage) = .empty,
    /// ViT token grids of this (user) message's images, parallel to
    /// `attachments`, recorded when the turn is first built (render-driven
    /// vision). Lets later turns reproduce the same image pad-row block so the
    /// KV reconcile preserves past images instead of re-encoding them.
    image_grids: std.ArrayList(chat_template.Grid) = .empty,

    pub fn init(gpa: std.mem.Allocator, role: Role) !Message {
        var m: Message = .{ .role = role };
        try m.variants.append(gpa, .{});
        return m;
    }

    pub fn active(self: *Message) *Variant {
        return &self.variants.items[self.cur];
    }
    pub fn activeConst(self: *const Message) *const Variant {
        return &self.variants.items[self.cur];
    }

    pub fn deinit(self: *Message, gpa: std.mem.Allocator) void {
        for (self.variants.items) |*v| v.deinit(gpa);
        self.variants.deinit(gpa);
        // `attachments` (user images) are owned here.
        for (self.attachments.items) |gi| freeGenImage(gpa, gi);
        self.attachments.deinit(gpa);
        self.image_grids.deinit(gpa);
    }
};

/// A turn-boundary context checkpoint: the model's non-append-only state
/// (`snap`, from the arch's `checkpoint()`) taken at `q` committed tokens,
/// with `ids[0..ids_len)` being the boundary's prompt (everything prefilled
/// except the last token, which `engine.generate` forwards). Restoring it
/// rolls the whole context back to "user turn cached, nothing generated",
/// in O(snapshot) time, independent of context length.
pub const Checkpoint = struct { q: usize, ids_len: usize, snap: []u8 };

pub fn checkpointsBytes(list: []const Checkpoint) u64 {
    var total: u64 = 0;
    for (list) |cp| total += cp.snap.len;
    return total;
}

/// Bytes -> MiB for the `[ckpt]` log lines.
fn mib(bytes: u64) f64 {
    return @as(f64, @floatFromInt(bytes)) / (1 << 20);
}

/// Drop oldest-first until the snapshots fit `budget`, but ALWAYS keep the
/// newest one, even when it alone exceeds the budget (or the budget is 0):
/// the last turn must stay instantly regenerable; the budget only bounds how
/// many OLDER boundaries are kept around.
pub fn evictCheckpointsToBudget(gpa: std.mem.Allocator, list: *std.ArrayList(Checkpoint), budget: u64) void {
    while (list.items.len > 1 and checkpointsBytes(list.items) > budget) {
        gpa.free(list.orderedRemove(0).snap);
    }
}

/// Invalidate checkpoints past a rollback point: positions > `q` no longer
/// exist after a restore to `q`.
pub fn dropCheckpointsAfter(gpa: std.mem.Allocator, list: *std.ArrayList(Checkpoint), q: usize) void {
    while (list.items.len > 0 and list.items[list.items.len - 1].q > q) {
        gpa.free(list.pop().?.snap);
    }
}

pub fn clearCheckpoints(gpa: std.mem.Allocator, list: *std.ArrayList(Checkpoint)) void {
    for (list.items) |cp| gpa.free(cp.snap);
    list.clearRetainingCapacity();
}

pub const DiffConfig = diffuser.DiffConfig;

/// A `std.Io.Writer` sink that appends everything written to a session's
/// `pending` queue under its mutex and wakes the UI. `iface` must be first so
/// `@fieldParentPtr` recovers the sink from the interface pointer.
const TokenSink = struct {
    iface: std.Io.Writer,
    session: *Session,

    const vtable: std.Io.Writer.VTable = .{ .drain = drain };

    fn drain(w: *std.Io.Writer, data: []const []const u8, splat: usize) std.Io.Writer.Error!usize {
        const self: *TokenSink = @fieldParentPtr("iface", w);
        const s = self.session;
        s.mu.lockUncancelable(s.io);
        defer s.mu.unlock(s.io);
        // The interface buffer is logically consumed before `data`.
        if (w.end > 0) {
            s.pending.appendSlice(s.gpa, w.buffer[0..w.end]) catch return error.WriteFailed;
            w.end = 0;
        }
        var consumed: usize = 0;
        if (data.len > 0) {
            for (data[0 .. data.len - 1]) |bytes| {
                s.pending.appendSlice(s.gpa, bytes) catch return error.WriteFailed;
                consumed += bytes.len;
            }
            const last = data[data.len - 1];
            var k: usize = 0;
            while (k < splat) : (k += 1) {
                s.pending.appendSlice(s.gpa, last) catch return error.WriteFailed;
            }
            consumed += last.len * splat;
        }
        s.wake();
        return consumed;
    }
};

pub const Options = struct {
    model_path: []const u8,
    /// Base system prompt sent at the start of every conversation, or none when
    /// empty. The image tool description is appended to it when `images_enabled`
    /// is set.
    system_prompt: []const u8 = "",
    /// KV window ceiling; growth commits rows lazily up to this. `null` (the
    /// default) auto-sizes to the model's trained context length (capped at
    /// `auto_context_cap`), so a session isn't silently clipped to a fixed
    /// window, CUDA grows KV rows on demand, so a large ceiling costs VRAM
    /// only as the conversation fills.
    max_context: ?usize = null,
    /// Per-reply token ceiling. 0 means no explicit cap, generate until the
    /// model stops or the context window fills (see `resolveMaxNew`). Applied
    /// live: `updateSettings` stages it and the next turn boundary adopts it,
    /// exactly like `sampling`.
    max_new_tokens: usize = 2048,
    /// BASE sampling seed for the session (the app passes the clock). Every
    /// turn draws its own seed from a sample.SeedSeq over this at submit, so
    /// a new chat / repeated prompt / regenerated reply never replays the
    /// same RNG stream.
    seed: u64 = 0,
    /// Sampling controls (temperature/top-k/top-p/min-p/penalties). Snapshotted
    /// per turn: `updateSettings` stages changes, `submit` applies them, so a
    /// mid-generation edit only affects the NEXT turn.
    sampling: sample.Params = .{},
    /// Compute backend for the chat LLM. Only the CUDA variants are supported
    /// today; `.cpu`/`.vulkan` fail init with `error.UnsupportedLlmBackend`.
    backend: pipeline.Backend = .zig_cuda,
    /// Weight-noise curve at load ("" = off), a `noise_curve` expression in the
    /// normalized layer depth. Applied to the backend in `init` rather than by the
    /// app, so a headless driver gets it too. Changing it later goes straight to
    /// `dev.weightNoise()`, whose table the decode kernels re-read per launch, which
    /// is why there is no staged/pending twin here.
    weight_noise_curve: []const u8 = "",
    /// The shape's `a`: how much. Separate from the shape for the same reason the
    /// composer has a field for it, and carried HERE rather than only in the app
    /// because a headless driver builds its session from `sessionOptions` too —
    /// leaving it out left every non-app session running the shape at a = 1, which
    /// for `a*(1-t)^2` is a peak sigma of 1.0 and pure salad.
    weight_noise_amount: f32 = 1,
    /// Base of this session's weight-noise stream, so two sessions perturb
    /// differently while one stays reproducible from its seed.
    weight_noise_seed: u32 = 0,
    /// Whether the image tool is available (a diffusion model is configured, so
    /// the app-level engine can render `<image>` calls). Gates the tool prompt.
    images_enabled: bool = false,
    /// mmproj (vision tower) GGUF; enables dropping images to chat about them.
    /// Requires a CUDA backend (which this session always uses).
    mmproj_path: ?[]const u8 = null,
    /// VRAM meter policy, as fractions of the whole card (resolved to bytes
    /// against the live card total at load). `vram_limit_frac` is the ceiling,
    /// the LLM + image model never allocate past it. `vram_split` is the LLM's
    /// guaranteed share under contention: with the image model resident the LLM
    /// settles to this and diffusion gets the rest up to the ceiling; with
    /// diffusion idle/unloaded the LLM borrows all the way up to the ceiling.
    vram_split: f32 = 0.60,
    vram_limit_frac: f32 = 0.95,
    /// Whether the model reasons (emits a thought block) before answering, for
    /// families that support it. Flipped live by the toolbar toggle; no-op for
    /// non-reasoning models. See `chat.setThinking`.
    reasoning: bool = true,
    reasoning_effort: config.ReasoningEffort = .high,
    /// Whether `reasoning_effort` was named by the user (settings file/toggle)
    /// rather than defaulted; families with their own template default (Muse
    /// Glimmer) let the template supply it when untouched.
    reasoning_effort_explicit: bool = false,
    /// KV-cache element storage type (f32 default; f16 halves the KV footprint).
    kv_dtype: kv_cache.KvDtype = .f32,
    /// gemma4v vision token budget (nMax); 0 = tower default (280). Applied live
    /// per image encode; ignored by other archs.
    vision_budget_tokens: usize = 0,
    /// Host-RAM budget (MB) for turn-boundary context checkpoints (the fast
    /// regenerate/variant-switch path). Snapshot size is context-independent
    /// but per-arch (qwen35: tens of MB), so this bounds how many turn
    /// boundaries stay instantly rewindable. The newest turn's checkpoint is
    /// ALWAYS kept, whatever the budget, only older boundaries (future
    /// branch points) are evicted; a rollback past those re-prefills.
    regen_cache_mb: usize = 2048,
    /// Replace a Gemma 4 model's OWN embedded chat_template with Google's
    /// current upstream "canonical" one (chat_template.gemma4Canonical). Some
    /// finetunes ship an older/stripped template; this renders exactly what
    /// Google's `apply_chat_template` would. Ignored for non-gemma4 models.
    /// Load-time (which template the session parses); a toggle triggers a
    /// transcript-preserving reload.
    gemma4_canonical_template: bool = false,
    /// Replace a Qwen 3.5/3.6/3.8 model's OWN embedded chat_template with
    /// froggeric's fixed one (chat_template.qwen35Fixed). Ignored for every
    /// other arch, including plain qwen3, which is a different template.
    /// Load-time; a toggle triggers a transcript-preserving reload.
    qwen35_fixed_template: bool = true,
    /// Thought markers the user named for this model (`config.reasoningMarkers`).
    reasoning_markers: Markers = .{},
};

/// Thought markers the user named for one model; an empty half means none.
pub const Markers = struct {
    open: config.TextBuf(config.max_marker) = .{},
    close: config.TextBuf(config.max_marker) = .{},

    comptime {
        std.debug.assert(config.max_marker <= chat.max_marker);
    }

    pub fn of(cfg: *const config.Config) Markers {
        const e = cfg.reasoningMarkers(cfg.llm_model.slice()) orelse return .{};
        return .{ .open = e.open, .close = e.close };
    }

    fn reasoning(self: *const Markers) ?chat.Reasoning {
        return .{ .open = self.open.opt() orelse return null, .close = self.close.opt() orelse return null };
    }

    /// Make these the process's override. Call only between turns.
    fn adopt(self: *const Markers) void {
        chat.setReasoningOverride(self.reasoning()) catch unreachable;
    }
};

/// Resolve the configured per-reply token cap against the session's context
/// ceiling. 0 means "no explicit cap": the reply runs until the model emits a
/// stop token or the KV window fills, which `engine.generate` handles as a clean
/// break (`ensureRoom` -> `error.ContextFull` -> stop), not an error.
///
/// `max_context`, not a huge sentinel, is what expresses that. The engine
/// sizes a one-shot KV plan as `prompt_len + max_new_tokens`
/// (`engine.capacityPlanFor`), so `maxInt(usize)` there is an integer overflow,
/// and `max_context` is anyway the *exact* upper bound on how many tokens one
/// turn can produce. The engine's loop bound stays a plain `usize` either way.
fn resolveMaxNew(cfg_max_new: usize, max_context: usize) usize {
    return if (cfg_max_new == 0) max_context else cfg_max_new;
}

/// Map the GUI's KV-dtype enum onto the library's. Same field names, explicit so
/// adding a variant is a compile error until both sides agree.
pub fn toKvDtype(d: config.KvDtype) kv_cache.KvDtype {
    return switch (d) {
        .f32 => .f32,
        .f16 => .f16,
        .q8_0 => .q8_0,
    };
}

fn toReasoningEffort(e: config.ReasoningEffort) chat.ReasoningEffort {
    return switch (e) {
        .low => .low,
        .medium => .medium,
        .high => .high,
    };
}

/// The full `Options` a config implies. One builder, so the app and any
/// headless driver cannot drift apart on a field.
pub fn sessionOptions(arena: std.mem.Allocator, cfg: *const config.Config, seed: u64) !Options {
    return .{
        .model_path = try arena.dupe(u8, cfg.llm_model.opt() orelse return error.NoModelConfigured),
        .system_prompt = try arena.dupe(u8, cfg.system_prompt.slice()),
        .seed = seed,
        .sampling = samplingParams(cfg),
        .backend = pipeline_map.toPipelineBackend(cfg.llm_backend),
        .weight_noise_curve = if (cfg.weight_noise) try arena.dupe(u8, cfg.weight_noise_curve.slice()) else "",
        .weight_noise_amount = cfg.weight_noise_amount,
        .weight_noise_seed = @truncate(seed),
        .images_enabled = cfg.image_tool,
        .mmproj_path = if (cfg.vision_tower.opt()) |m| try arena.dupe(u8, m) else null,
        .vram_split = cfg.vram_split,
        .vram_limit_frac = cfg.vram_limit_frac,
        .reasoning = cfg.reasoning,
        .reasoning_effort = cfg.reasoning_effort,
        .reasoning_effort_explicit = cfg.reasoning_effort_explicit,
        .kv_dtype = toKvDtype(cfg.kv_dtype),
        .regen_cache_mb = cfg.regen_cache_mb,
        .max_new_tokens = cfg.max_new_tokens,
        .vision_budget_tokens = cfg.vision_budget.tokens(),
        .gemma4_canonical_template = cfg.gemma4_canonical_template,
        .qwen35_fixed_template = cfg.qwen35_fixed_template,
        .reasoning_markers = .of(cfg),
    };
}

/// Map the GUI's engine-free `config.Sampling` onto the library's
/// `sample.Params`, field for field, explicit so the two can't drift silently.
pub fn samplingParams(cfg: *const config.Config) sample.Params {
    const s = &cfg.sampling;
    return .{
        .temperature = s.temperature,
        .top_k = s.top_k,
        .top_p = s.top_p,
        .min_p = s.min_p,
        .repeat_penalty = s.repeat_penalty,
        .repeat_last_n = s.repeat_last_n,
        .presence_penalty = s.presence_penalty,
        .frequency_penalty = s.frequency_penalty,
    };
}

pub const Think = chat.Think;

/// One prompt run apart from the conversation (`Session.complete`): its own
/// system prompt, reasoning setting and seed, on a sequence of its own, so the
/// chat's transcript and KV are exactly as they were afterwards.
pub const Completion = struct {
    system: []const u8,
    user: []const u8,
    think: Think,
    seed: u64,
    /// Tokens the reply may take, its thought included.
    max_tokens: usize = 1024,

    pub const Result = struct {
        /// The answer with any thought removed, trimmed. gpa-owned.
        text: []u8 = "",
        /// Why there is no answer, when there is none: `error.Stopped` for a
        /// cancel, `error.ThoughtUnfinished` for a reply that spent its tokens
        /// thinking.
        err: ?anyerror = null,

        pub fn deinit(self: *Result, gpa: std.mem.Allocator) void {
            gpa.free(self.text);
            self.* = .{};
        }
    };
};

/// A `Completion` staged for the worker, its strings owned.
const SideJob = struct {
    system: []u8,
    user: []u8,
    think: chat.Think,
    seed: u64,
    max_tokens: usize,
    sampling: sample.Params,

    fn deinit(self: *SideJob, gpa: std.mem.Allocator) void {
        gpa.free(self.system);
        gpa.free(self.user);
    }
};

pub const Session = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    wake: *const fn () void,

    /// The loaded model's file stem, for stamping onto each turn it generates
    /// (see `Variant.gen_model`). Arena-backed like the rest of the load-once
    /// state, so anything that outlives the session dupes it.
    model_name: []const u8 = "",

    // Load-once state (backed by the caller's arena; must outlive the session).
    file: Container,
    arch: Arch,
    tok: Tokenizer,
    dev: device.Device,

    ids: std.ArrayList(u32) = .empty,
    /// The token prefix produced at init (optional BOS + system prompt, with the
    /// image-tool description when diffusion is enabled). `reset` restores `ids`
    /// to this so a "new chat" reuses the exact same prompt as a fresh session.
    initial_ids: std.ArrayList(u32) = .empty,
    /// Render-driven templating: the model's own embedded
    /// `chat_template`. When present AND the session is text-only (no vision
    /// tower), each turn's prompt is RENDERED from the transcript so prior-turn
    /// thoughts are stripped (`strip_thinking`) instead of accumulating. Null =>
    /// the model shipped no template, or a vision session, the hand glue runs.
    template: ?chat_template.ChatTemplate = null,
    /// The system prompt, the BOS string the template emits, and whether reasoning
    /// is on, the render inputs.
    system: SystemPrompt = .{},
    bos_str: []const u8 = "",
    eos_str: []const u8 = "",
    opts: engine.Options,
    /// Sampling params staged by `updateSettings` (UI thread) and copied into
    /// `opts.sampling` by `submit`, also UI-thread, and never while a worker
    /// runs (`submit` refuses when busy). Keeps live settings edits from racing
    /// the worker's read of `opts`, and gives "takes effect next turn" exactly.
    pending_sampling: sample.Params = .{},
    /// Per-reply token cap staged by `updateSettings` and adopted into
    /// `opts.max_new_tokens` at the next turn boundary, the same discipline as
    /// `pending_sampling`, and for the same reason: the worker reads `opts`
    /// throughout a turn, so a live edit must not land mid-generation. Already
    /// resolved (0 -> the context ceiling), so the boundary is a plain copy.
    pending_max_new_tokens: usize = 0,
    /// A changed system prompt staged by `updateSettings` (UI thread), adopted
    /// into `system` by `submit`/`regenerate` at the next turn boundary, same
    /// discipline as `pending_sampling` (the worker reads `system` mid-turn in
    /// `buildRenderedTurn`, so it must not be swapped under it). Only staged for render-driven (template) sessions, where the
    /// re-rendered system turn + reconcile apply it on the next message; the
    /// hand-glue path can't change it live (`Driver.applySettings` reloads
    /// there). Null when nothing is pending.
    pending_system: ?SystemPrompt = null,
    /// Thought markers staged by `updateSettings`, adopted at the next turn
    /// boundary: the worker reads `chat.reasoning()` while it splits a reply.
    pending_markers: Markers = .{},
    /// Per-turn sampling seeds, drawn at each turn boundary (`submit`, UI
    /// thread, same discipline as `pending_sampling`). Deliberately NOT
    /// reset by `reset`: a new chat must not replay the previous chat's
    /// seeds, and a future "regenerate reply" just draws again.
    seeds: sample.SeedSeq = .{ .state = 0 },
    messages: std.ArrayList(Message) = .empty,

    // Worker <-> UI marshalling.
    mu: std.Io.Mutex = std.Io.Mutex.init,
    pending: std.ArrayList(u8) = .empty,
    generating: std.atomic.Value(bool) = .init(false),
    cancel: std.atomic.Value(bool) = .init(false),
    /// Pause gate for the decode worker (see ops/pause.zig), driven by the LLM's
    /// own pause button (independent of diffusion's). Heap-pinned with the
    /// session, so `opts.pause` can point at it for the worker's lifetime.
    pause: pause_gate.Gate = .{},
    worker: ?std.Thread = null,
    gen_err: ?anyerror = null,
    sink_buf: [256]u8 = undefined,

    // Per-turn telemetry for the message footers (see `TurnStats`). Same
    // marshalling rule as `pending`: the worker publishes, `poll` folds it into
    // the transcript on the UI thread. `progress` is the engine's own per-token
    // counters (atomic, no lock); the two below are `mu`-guarded.
    progress: engine.Progress = .{},

    /// Token length of the template's generation-prompt suffix (the
    /// `...<|im_start|>assistant\n[<think>\n]` it appends when
    /// `add_generation_prompt` is set). Measured ONCE per session by rendering
    /// the same messages both ways, it is a property of the template and
    /// `enable_thinking`, not of the conversation, so it does not need
    /// re-measuring per turn (which would add a third full render to `build`).
    /// `gen_prompt_think` records which setting it was measured under so a
    /// mid-session thinking toggle re-measures.
    gen_prompt_tokens: ?usize = null,
    gen_prompt_think: bool = false,
    /// This turn's safe checkpoint boundary: the position just BEFORE the
    /// generation prompt. See `prepareTurn` for why the snapshot has to land
    /// there and not at `cached()`. Null = take the checkpoint the old way.
    turn_ckpt_q: ?usize = null,
    /// Set once a checkpoint has been taken for this turn, so the post-prepare
    /// call does not snapshot a second time (150 MiB a piece on a hybrid).
    turn_ckpt_done: bool = false,
    /// The in-flight turn's assistant-side stats: the prefill half plus the
    /// context base, published once the prompt is in; the generation half is
    /// overwritten with the authoritative numbers when the turn ends. While
    /// `busy()`, `poll` composes the live half from `progress` instead.
    turn_stats: TurnStats = .{},
    /// The prompt half, published once per FRESH user turn (never by a
    /// regenerate, which re-runs an already-measured prompt) and consumed by
    /// `poll` into the user message.
    user_stats: ?TurnStats = null,
    /// Whether this turn's prompt left the thought open, set by the worker once
    /// the template is rendered and stamped onto the variant by `poll`.
    primed_pub: ?bool = null,
    /// `poll` keeps folding `turn_stats` into the last assistant variant while
    /// this is set; it clears it after applying the final numbers of a finished
    /// turn, so a later frame can't overwrite a variant the user navigated away
    /// from.
    stats_live: bool = false,
    /// Whether this turn built a new user message (submit) rather than
    /// re-running an existing one (regenerate), see `user_stats`. UI thread.
    fresh_user_turn: bool = false,
    /// Prompt tokens the turn just built contributes (`TurnStats.prompt_tokens`),
    /// handed from `buildTurn` to `publishPromptStats`. Worker thread only.
    turn_prompt_tokens: usize = 0,

    /// Whether the image tool is available (a diffusion model is configured).
    /// Gates the image-tool system prompt and the post-turn scan; the session
    /// only REPORTS the calls it finds (`scanNewImages`), nothing renders here.
    images_enabled: bool = false,
    /// The LLM's dynamic-offload budget (bytes), the ceiling it keeps device
    /// usage under. Equals `vram_limit` (the meter's limit handle); the offload
    /// scheduler migrates layers to the CPU once weights + KV would exceed it.
    vram_budget: u64 = 0,
    /// The VRAM ceiling (bytes) from the meter's limit handle: LLM + image model
    /// together never allocate past it. Diffusion's resident-weight budget is
    /// `vram_limit − (LLM resident)`, so the two share the space below it.
    vram_limit: u64 = 0,
    /// The LLM's guaranteed share (bytes) from the meter's split handle. Under
    /// contention (image model resident) the LLM settles here, freeing the rest
    /// (up to `vram_limit`) for diffusion to borrow.
    vram_share: u64 = 0,
    /// True while LLM layers have been evicted to the CPU to make VRAM room for
    /// image generation (priority = image). Cleared once they've been promoted
    /// back (queue drained) or on a new chat.
    image_evicted: bool = false,
    /// Set when a regenerate / variant switch rebuilt `ids` for a transcript
    /// the device context no longer matches. The next turn's worker clears the
    /// context (KV + recurrent state) before prefilling, so the whole rebuilt
    /// `ids` replays. UI-thread writes, worker-thread read, never concurrent
    /// (both only happen while no worker runs / at worker start).
    ctx_dirty: bool = false,
    /// Turn-boundary checkpoints, oldest first (strictly increasing `q`).
    /// Appended by the worker at each turn's boundary (takeCheckpoint), read
    /// by the UI thread only while idle, the same non-overlap discipline as
    /// `messages`. Emptied whenever cache CONTENT is rebuilt (reset, dtype
    /// rebuild, full-reprefill fallback): a snapshot pairs with the exact KV
    /// rows it was taken over.
    checkpoints: std.ArrayList(Checkpoint) = .empty,
    /// Byte budget for `checkpoints` (Options.regen_cache_mb). Staged like
    /// sampling: updateSettings writes `pending_budget`, the next turn
    /// boundary adopts it.
    checkpoint_budget: u64 = 0,
    pending_budget: u64 = 0,
    /// `q` of the checkpoint covering the CURRENT last turn, or null when
    /// that boundary has none (arch unsupported, snapshot failed), then
    /// regenerate/variant-switch take the full-reprefill fallback. Written by
    /// the worker (takeCheckpoint) and the UI invalidation paths.
    cur_turn_q: ?usize = null,
    /// A fast rollback was requested: the next worker turn restores the
    /// checkpoint at this position (on its own context-bound thread) before
    /// anything else. Cleared together with `checkpoints` (invalidate), so it
    /// can never name a freed snapshot.
    pending_restore: ?usize = null,
    /// Whether a new turn's payload (turn_text/turn_images) is staged for the
    /// worker to build+prefill. False for a fast regenerate, which rolls back
    /// to an already-prefilled boundary instead.
    turn_staged: bool = false,
    /// Set by the worker when its decode stopped on an unload-while-paused
    /// suspend (the pause gate returned `.unload`): the assistant turn is left
    /// OPEN (no closeAssistant) so a reload can reprefill `ids` and continue.
    /// Read by the app (after `busy()` clears) to carry the raw `ids`. (Tier 3.)
    suspended_midturn: bool = false,
    /// The same signal from a boundary INSIDE a prefill (`prefillBoundaryThunk`),
    /// where `generate`'s stack local does not exist yet. Read by the worker to
    /// tell an unload-while-paused from a plain cancel; cleared per turn.
    turn_suspended: bool = false,
    /// Installed by the app: re-run the arbiter's plan mid-turn (see
    /// `residencyPollThunk`). Called from the WORKER thread, so the app's hook
    /// owns the locking that reaching the image model needs. null on a session
    /// with no coordinator.
    replan: ?*const fn () void = null,
    /// Cross-thread residency intent published by the app's `vram.Arbiter`. The
    /// worker enacts it at each token boundary (`engine.residency_poll`) on its
    /// own context-bound thread; the arbiter enacts it directly while idle. The
    /// single source of truth for this LLM's desired device-residency ceiling.
    control: vram.ControlPoint = .{},

    // Vision (dropped/attached images the model can see). Loaded once; the
    // tower itself lives in `arch` (per-architecture type).
    mmproj_gguf: ?Gguf = null,
    /// gemma4v vision token budget (nMax); 0 = tower default. Applied live per
    /// image encode; updated by `updateSettings`.
    vision_budget_tokens: usize = 0,
    // Images attached for the next message: `attach_view` are display copies
    // (RGBA, shown as a strip + moved into the sent message); `attach_rgb` are
    // the parallel raw RGB the worker encodes. On submit they move to the
    // message and `turn_images` respectively.
    attach_view: std.ArrayList(*GenImage) = .empty,
    attach_rgb: std.ArrayList(RawImage) = .empty,
    turn_text: []u8 = "",
    turn_images: std.ArrayList(RawImage) = .empty,

    /// Outcome notes waiting for a turn boundary (gpa-owned). An image can
    /// finish at any moment, including mid-generation; splicing a message into
    /// the transcript right then would race the worker and invalidate the KV
    /// it is decoding against. They are flushed in `submit`, so the model reads
    /// them just before the user's next message.
    pending_notes: std.ArrayList([]u8) = .empty,

    /// A `complete` staged for the worker. UI thread writes, worker takes.
    side_job: ?SideJob = null,
    /// The finished `complete`, published under `mu` before `generating`
    /// clears, for `takeCompletion`.
    side_result: ?Completion.Result = null,
    /// The options the running completion's prefill boundaries check, in place
    /// of the chat's. Worker thread only.
    side_opts: ?engine.Options = null,
    /// The worker last spawned runs a completion, not a turn. UI thread.
    side_active: bool = false,

    /// Loads the model on the zig-cuda backend. `arena` holds load-once data
    /// (weights are mmap views into the GGUF and must outlive the session);
    /// `gpa` is a thread-safe allocator for the churny generation buffers and
    /// the message/token queues. Returns a heap-stable pointer (the worker and
    /// the token sink capture `*Session`).
    pub fn init(
        arena: std.mem.Allocator,
        gpa: std.mem.Allocator,
        io: std.Io,
        wake: *const fn () void,
        cfg: Options,
    ) !*Session {
        // Built in place on the heap: `qwen35_cuda.CudaLM` retains a
        // `*const qwen35.Model`, so `self.lm` must live at a stable address for
        // the whole session (it is re-read when streamed weights re-upload).
        const self = try gpa.create(Session);
        errdefer gpa.destroy(self);
        // `create` applies no field defaults; 53 of the fields below have one.
        tp.init_defaults.applyTo(self);

        // The file stem, stamped onto every turn this session generates so a
        // mixed-model conversation stays legible after a swap or a reload.
        const base = std.Io.Dir.path.basename(cfg.model_path);
        self.model_name = try arena.dupe(u8, base[0 .. std.mem.findScalarLast(u8, base, '.') orelse base.len]);

        self.file = try Container.open(arena, io, cfg.model_path);
        errdefer self.file.deinit();
        const arch_str = model_file.arch(&self.file) orelse return error.NotAChatModel;

        self.tok = try model_file.tokenizer(arena, &self.file);
        errdefer self.tok.deinit();
        chat.applyTokenizer(&self.tok);

        // Non-CUDA selections error cleanly (the loader surfaces it) rather than
        // silently falling back.
        self.dev = try device.Device.init(arena, io, switch (cfg.backend) {
            .zig_cuda => .zig_cuda,
            .cuda => .cuda,
            .vulkan => .vulkan,
            .cpu => return error.UnsupportedLlmBackend,
        });
        errdefer self.dev.deinit();
        // Weight noise from the config, so a headless driver (chat-probe) perturbs
        // identically. Live changes go straight to this table from the engine
        // thread (`Driver.applySettings`).
        const noise = self.dev.weightNoise();
        noise.seed = cfg.weight_noise_seed;
        noise.amount = cfg.weight_noise_amount;
        noise.setCurve(cfg.weight_noise_curve);
        // Weights stay pinned (K2 pins its fixed path during warmup, then streams
        // only the routed experts), and every allocation is named by component.
        self.dev.prepareForLlm();

        self.mmproj_gguf = null;
        self.vision_budget_tokens = cfg.vision_budget_tokens;
        if (cfg.mmproj_path) |mp| {
            var mg = try Gguf.open(arena, io, mp);
            errdefer mg.deinit();
            // The vision-tower slot must point at a CLIP/vision projector
            // (mmproj-*.gguf), NOT an LLM. A wrong pick (e.g. a second model
            // file) otherwise dies deep in the tower loader with a cryptic
            // `UnknownModelConfig`; catch it here.
            if (!mg.isVisionProjector()) {
                std.log.err("vision tower (mmproj) '{s}' is not a CLIP vision projector — its architecture is '{s}'. Select an mmproj-*.gguf vision tower, not an LLM model (or clear the vision tower for a text-only model).", .{ mp, mg.getStr("general.architecture") orelse "?" });
                return error.MmprojNotVisionTower;
            }
            self.mmproj_gguf = mg;
        }

        // f16 KV is supported per-arch (gemma4 first); the concrete model init
        // (below) returns error.KvDtypeUnsupported for archs not yet wired, so
        // the loader surfaces a clean error rather than corrupting the cache.

        // Context ceiling: honor an explicit request, else auto-size to the
        // model's trained context length (capped) so the window follows the
        // model instead of a fixed 16384. CUDA grows KV lazily, so this bounds
        // the max without paying the VRAM up front.
        const max_context = cfg.max_context orelse
            @min(model_file.trainedContext(&self.file) orelse default_trained_context, auto_context_cap);

        // Interactive session: grow from a small floor toward the full window.
        // The floor is `kv_cache.initial_context`, NOT a literal: this used to
        // carry its own 4096, so tuning the shared constant moved tp-llm and left
        // the GUI, where the VRAM pressure actually is, on the old value.
        const cap: engine.Capacity = .{
            .initial = @min(max_context, kv_cache.initial_context),
            .max = max_context,
            .kv_dtype = cfg.kv_dtype,
        };

        // Reasoning toggle (process-global like the family). No-op for models
        // whose family can't reason; the toolbar toggle flips it live.
        chat.setThinking(cfg.reasoning);
        if (cfg.reasoning_effort_explicit)
            chat.setReasoningEffort(toReasoningEffort(cfg.reasoning_effort))
        else
            chat.setReasoningEffortDefault(toReasoningEffort(cfg.reasoning_effort));

        // Chat template family (process-global, keyed off the same architecture
        // string as the model dispatch below). `familyForArch` is the single
        // source of truth the GUI also uses to probe a configured-but-unloaded
        // model, so keep the mapping there, not duplicated per branch.
        chat.setFamily(chat.familyForArch(arch_str) orelse return error.UnsupportedArchitecture);
        native_tool_model = tp.models.beers.isCheckpoint(self.file.store());

        // Architecture dispatch: each variant bundles {lm, model, vit}. The
        // model retains a `*const lm` into the union, which is stable (self is
        // heap-pinned and the tag is set once). Vision towers are scoped
        // per-encode and never stay resident under the LLM.
        if (self.dev == .vulkan) {
            if (std.mem.eql(u8, arch_str, "qwen3") or std.mem.eql(u8, arch_str, "llama")) {
                self.arch = .{ .qwen3_vk = .{ .lm = try qwen3.CausalLM.load(arena, self.file.store()), .model = undefined } };
                const a = &self.arch.qwen3_vk;
                errdefer a.lm.deinit();
                if (self.mmproj_gguf != null)
                    std.log.warn("mmproj configured, but this text-only model has no vision — disabled", .{});
                a.model = try qwen3_gpu.VulkanLM.init(gpa, self.dev.vulkan, &a.lm, cap);
            } else if (std.mem.eql(u8, arch_str, "qwen35")) {
                self.arch = .{ .qwen35_vk = .{ .lm = try loadQwen35(arena, &self.file), .model = undefined } };
                const a = &self.arch.qwen35_vk;
                errdefer a.lm.deinit();
                if (self.mmproj_gguf) |*mg| a.vit = try vit35.Vit.load(arena, mg);
                errdefer if (a.vit) |*v| v.deinit();
                a.model = try qwen35_gpu.VulkanLM.init(gpa, self.dev.vulkan, &a.lm, cap);
            } else if (std.mem.eql(u8, arch_str, "gemma3")) {
                self.arch = .{ .gemma3_vk = .{ .lm = try gemma3.Model.load(arena, try ggufOf(&self.file)), .model = undefined } };
                const a = &self.arch.gemma3_vk;
                errdefer a.lm.deinit();
                if (self.mmproj_gguf) |*mg| a.vit = try gemma_vit.Vit.load(arena, mg);
                errdefer if (a.vit) |*v| v.deinit();
                a.model = try gemma3_gpu.VulkanLM.init(gpa, self.dev.vulkan, &a.lm, cap);
            } else if (std.mem.eql(u8, arch_str, "gemma4")) {
                self.arch = .{ .gemma4_vk = .{ .lm = try gemma4.Model.load(arena, try ggufOf(&self.file)), .model = undefined } };
                const a = &self.arch.gemma4_vk;
                errdefer a.lm.deinit();
                try self.loadGemma4Vision(arena, a);
                errdefer if (a.vit) |*v| v.deinit();
                a.model = try gemma4_gpu.VulkanLM.init(gpa, self.dev.vulkan, &a.lm, cap);
            } else if (std.mem.eql(u8, arch_str, "muse-glimmer")) {
                self.arch = .{ .muse_glimmer_vk = .{ .lm = try gemma4.Model.load(arena, try ggufOf(&self.file)), .model = undefined } };
                const a = &self.arch.muse_glimmer_vk;
                errdefer a.lm.deinit();
                if (self.mmproj_gguf) |*mg| a.vit = try muse_glimmer_vit.Vit.load(arena, mg);
                errdefer if (a.vit) |*v| v.deinit();
                a.model = try gemma4_gpu.VulkanLM.init(gpa, self.dev.vulkan, &a.lm, cap);
            } else if (std.mem.eql(u8, arch_str, "k2-horizon")) {
                self.arch = .{ .k2_horizon_vk = .{ .lm = try k2.Model.load(arena, try ggufOf(&self.file)), .model = undefined } };
                const a = &self.arch.k2_horizon_vk;
                errdefer a.lm.deinit();
                if (self.mmproj_gguf != null)
                    std.log.warn("mmproj configured, but K2 Horizon is text-only — disabled", .{});
                a.model = try k2_gpu.VulkanLM.init(gpa, self.dev.vulkan, &a.lm, cap);
            } else {
                std.log.err("chat on Vulkan runs qwen3, llama, qwen35, gemma3, gemma4, muse-glimmer and k2-horizon models; {s} is not one", .{arch_str});
                return error.UnsupportedLlmBackend;
            }
        } else if (std.mem.eql(u8, arch_str, "qwen3") or std.mem.eql(u8, arch_str, "llama")) {
            // The plain llama/Mistral family reuses the qwen3 stack (qwen3.zig
            // un-permutes q/k at load, skips QK-norm); qwen3_cuda runs both.
            self.arch = .{ .qwen3 = .{ .lm = try qwen3.CausalLM.load(arena, self.file.store()), .model = undefined } };
            const a = &self.arch.qwen3;
            errdefer a.lm.deinit();
            // qwen3 / llama here are text-only: no mmproj/vision tower.
            if (self.mmproj_gguf != null)
                std.log.warn("mmproj configured, but this text-only model has no vision — disabled", .{});
            a.model = try qwen3_cuda.CudaLM.init(gpa, self.dev.cuda, &a.lm, cap, @min(512, cap.max));
        } else if (std.mem.eql(u8, arch_str, "qwen35")) {
            self.arch = .{ .qwen35 = .{ .lm = try loadQwen35(arena, &self.file), .model = undefined } };
            const a = &self.arch.qwen35;
            errdefer a.lm.deinit();
            if (self.mmproj_gguf) |*mg| a.vit = try vit35.Vit.load(arena, mg);
            errdefer if (a.vit) |*v| v.deinit();
            a.model = try qwen35_cuda.CudaLM.init(gpa, self.dev.cuda, &a.lm, cap);
        } else if (std.mem.eql(u8, arch_str, "k2-horizon")) {
            self.arch = .{ .k2_horizon = .{ .lm = try k2.Model.load(arena, try ggufOf(&self.file)), .model = undefined } };
            const a = &self.arch.k2_horizon;
            errdefer a.lm.deinit();
            if (self.mmproj_gguf != null)
                std.log.warn("mmproj configured, but K2 Horizon is text-only — disabled", .{});
            a.model = try k2_cuda.CudaLM.init(gpa, self.dev.cuda, &a.lm, cap);
        } else if (std.mem.eql(u8, arch_str, "gemma3")) {
            self.arch = .{ .gemma3 = .{ .lm = try gemma3.Model.load(arena, try ggufOf(&self.file)), .model = undefined } };
            const a = &self.arch.gemma3;
            errdefer a.lm.deinit();
            if (self.mmproj_gguf) |*mg| a.vit = try gemma_vit.Vit.load(arena, mg);
            errdefer if (a.vit) |*v| v.deinit();
            a.model = try gemma3_cuda.CudaLM.init(gpa, self.dev.cuda, &a.lm, cap);
        } else if (std.mem.eql(u8, arch_str, "gemma4")) {
            self.arch = .{ .gemma4 = .{ .lm = try gemma4.Model.load(arena, try ggufOf(&self.file)), .model = undefined } };
            const a = &self.arch.gemma4;
            errdefer a.lm.deinit();
            // Size the LLM's image-prefill scratch + LOCAL KV ring for the vision
            // token budget (a bidirectional image block prefills in ONE pass, so
            // it, not the text chunk, sets the largest batch). Fixed at load, so
            // vision_budget is a reload-triggering setting.
            //
            // This is the CEILING an image block may reach, not what gets
            // allocated: the activation buffers start at the text chunk and grow
            // to it on the first image (`ensureBufRows`), so a conversation with
            // no images pays nothing for it however the budget is set. The LOCAL
            // KV ring still reserves its slack from this, since the ring modulus
            // is baked into position addressing and cannot be resized later.
            try self.loadGemma4Vision(arena, a);
            errdefer if (a.vit) |*v| v.deinit();
            a.model = try gemma4_cuda.CudaLM.init(gpa, self.dev.cuda, &a.lm, cap);
        } else if (std.mem.eql(u8, arch_str, "muse-glimmer")) {
            self.arch = .{ .muse_glimmer = .{ .lm = try gemma4.Model.load(arena, try ggufOf(&self.file)), .model = undefined } };
            const a = &self.arch.muse_glimmer;
            errdefer a.lm.deinit();
            if (self.mmproj_gguf) |*mg| a.vit = try muse_glimmer_vit.Vit.load(arena, mg);
            errdefer if (a.vit) |*v| v.deinit();
            a.model = try gemma4_cuda.CudaLM.init(gpa, self.dev.cuda, &a.lm, cap);
        } else unreachable; // familyForArch above is the single arch gate: any
        // arch reaching here already passed it, and this dispatch covers the
        // same set (adding an arch means adding it to both, in lockstep,
        // not a runtime case). A mismatch is a dev bug, caught loudly in Debug.

        // Read weight bytes from the checkpoint FILE rather than faulting the
        // mapping (no-op unless read_mode is .pread). Registered BEFORE
        // warmWeights below, which is what actually pulls them in.
        self.dev.useFileReads(tp.llm.session.containerReader(&self.file));
        if (self.mmproj_gguf) |*mg| self.dev.useFileReads(tp.llm.session.ggufReader(mg));

        // Upload the weights NOW, while the UI is still showing "Loading...".
        // `Backend.cachedWeight` is lazy, so without this the one-time
        // host->device copy of every weight happens inside the FIRST turn's
        // prefill, which both charges it to "Processing..." and makes the first
        // response feel far slower than later ones for no visible reason
        // (measured ~600 ms on Bonsai-27B). `session.run` does the same for the
        // CLI. Opt-in per stepper; an arch without the decl keeps the old
        // behaviour rather than failing to compile.
        switch (self.arch) {
            inline else => |*a| if (@hasDecl(@TypeOf(a.model), "warmWeights")) a.model.warmWeights(),
        }

        // A hybrid split's host matmuls need a valid Io BEFORE the first
        // step(): an over-budget model has CPU layers from init, and the
        // first turn's PREFILL (which takes no io) already runs them. Unseeded
        // it fails closed (error.SplitIoUnset) instead of faulting.
        switch (self.arch) {
            inline else => |*a| a.model.io = io,
        }

        self.opts = .{
            .max_new_tokens = resolveMaxNew(cfg.max_new_tokens, max_context),
            .max_context = max_context,
            .seed = cfg.seed,
            .sampling = cfg.sampling,
        };
        self.pending_sampling = cfg.sampling;
        // MUST be set explicitly, like every field here: the session is
        // `gpa.create`d, so the struct default never runs (see the
        // `pending_system` note below).
        self.pending_max_new_tokens = self.opts.max_new_tokens;
        self.seeds = sample.SeedSeq.init(cfg.seed);
        // Let the decode loop enact arbiter-published VRAM targets on the worker
        // thread (`self` is heap-pinned, so the captured pointer stays valid).
        self.opts.residency_poll = .{ .ctx = self, .apply = residencyPollThunk };
        // And the PREFILL chunk loop, which never reaches `engine.checkpoint`:
        // the same poll plus the pause gate and the cancel flag. Without it a
        // turn's slow half (all of a vision turn) ran with a stale residency
        // ceiling and ignored Stop until the first token decoded.
        switch (self.arch) {
            inline else => |*a| a.model.boundary = .{ .ctx = self, .at = prefillBoundaryThunk },
        }

        // EVERY field below is assigned explicitly, including ones that have a
        // default in the struct. The session is `gpa.create`d, and allocating
        // does NOT apply field defaults: an unassigned field holds whatever was
        // in that memory. A missed one is not a null or an empty list, it is
        // garbage that faults the first time it is touched, arbitrarily far from
        // here. Adding a field to `Session` means adding a line here too.
        self.gpa = gpa;
        self.io = io;
        self.wake = wake;
        self.ids = .empty;
        self.messages = .empty;
        self.mu = std.Io.Mutex.init;
        self.pending = .empty;
        self.generating = .init(false);
        self.cancel = .init(false);
        self.worker = null;
        self.gen_err = null;
        self.opts.cancel = &self.cancel; // stable heap address for the worker
        self.pause = .{};
        self.opts.pause = &self.pause; // stable heap address for the worker

        self.attach_view = .empty;
        self.attach_rgb = .empty;
        self.turn_text = "";
        self.turn_images = .empty;
        self.pending_notes = .empty;
        // Read as CONDITIONS before anything is guaranteed to have written
        // them (`gen_prompt_tokens == null`, `!turn_ckpt_done`), so leaving
        // them to the struct defaults is a garbage optional or a bool that is
        // neither true nor false. `sink_buf` is deliberately left undefined: it
        // is a scratch writer buffer, never read before it is written.
        self.gen_prompt_tokens = null;
        self.gen_prompt_think = false;
        self.turn_ckpt_q = null;
        self.turn_ckpt_done = false;
        self.image_evicted = false;
        self.ctx_dirty = false;
        self.checkpoints = .empty;
        self.checkpoint_budget = @as(u64, cfg.regen_cache_mb) << 20;
        self.pending_budget = self.checkpoint_budget;
        self.cur_turn_q = null;
        self.pending_restore = null;
        // MUST be nulled explicitly: the session is `gpa.create`d (undefined
        // memory), so the field's `= null` default does NOT apply. Left
        // undefined, `adoptPendingSystem` reads it as a live pointer at the
        // first turn, frees the real `system`, and swaps in garbage, the
        // rendered prompt then concatenates a wild-length slice (OOM / integer
        // overflow). Only surfaced once a template session actually renders the
        // system prompt (e.g. Mistral `[INST]`); the first buggy turn happens to
        // leave null behind, so a later session on the reused slot "works".
        self.pending_system = null;
        // Same `gpa.create` undefined-memory trap: these have `= default`
        // declarations that do NOT apply, and both are read (control by the VRAM
        // arbiter poll, suspended_midturn by the worker) before their first
        // write in some orderings, initialize them to their intended defaults.
        self.control = .{};
        self.suspended_midturn = false;
        self.turn_suspended = false;
        self.replan = null; // the app installs one once the session is published
        self.turn_staged = false;
        // Same trap for the footer telemetry: read every frame by `poll`.
        self.progress = .{};
        self.turn_stats = .{};
        self.user_stats = null;
        self.primed_pub = null;
        self.stats_live = false;
        self.fresh_user_turn = false;
        self.turn_prompt_tokens = 0;
        self.opts.progress = &self.progress; // stable heap address for the worker
        self.images_enabled = cfg.images_enabled;

        // Dynamic VRAM offload: always arm the dynamic split (free
        // when the model fits, 0 layers on CPU, per-op decode ties the graph;
        // measured 76 vs 77 tok/s on the 9B). Once context + weights outgrow the
        // budget it migrates layers to the CPU, the ONLY degradation path now
        // (weights are pinned; the old streaming fallback, ~2.5x slower at best
        // and a per-token full-model re-upload at worst, is gone). Vision sessions
        // arm it too: text turns run the fast offload path, and an IMAGE turn
        // promotes every layer back to the GPU first (buildAndPrefillTurn) because
        // the host layer path uses scalar RoPE (wrong for image-grid M-RoPE).
        // budget = the configured limit, or the live free VRAM when 0 (auto).
        {
            // Resolve the meter fractions against THIS card's total VRAM. The
            // ceiling (limit handle) is the LLM's offload budget: it loads fully
            // up to the ceiling, the split is not a hard reservation, it only
            // bites when the image model actually loads (imageVramEnter settles
            // the LLM to its share then). With diffusion idle the LLM keeps
            // everything up to the ceiling.
            // A failed query must not resolve the fractions against a zero card:
            // that is a zero ceiling, and it would offload the model being loaded.
            // The budget fields stay 0, which every planner reads as "no ceiling".
            if (self.dev.memInfo()) |mi| {
                const total: f32 = @floatFromInt(mi.total);
                self.vram_limit = @intFromFloat(cfg.vram_limit_frac * total);
                self.vram_share = @intFromFloat(cfg.vram_split * total);
                self.vram_budget = self.vram_limit;
                switch (self.arch) {
                    inline else => |*a| _ = a.model.autoOffload(self.vram_budget) catch |err|
                        std.log.warn("dynamic offload disabled ({t}); staying resident", .{err}),
                }
            } else {
                std.log.warn("[vram] card size unknown: no offload ceiling this session", .{});
            }
        }

        // Gemma prompts begin with a single BOS ({{ bos_token }}); ChatML has none.
        if (self.arch.family() == .gemma3 or self.arch.family() == .gemma4 or self.arch.family() == .muse_glimmer) {
            if (self.tok.specialId("<bos>")) |bos| try self.ids.append(gpa, bos);
        }

        // System prompt: the configured base prompt, with the image-tool
        // description appended when the image tool is available. Prefilled on
        // the first turn (the uncached prefix of `ids`); never shown in the UI.
        self.system = try .init(gpa, self.images_enabled, cfg.system_prompt);
        try chat.appendSystem(&self.tok, self.gpa, if (self.system.text.len > 0) self.system.text else null, &self.ids);

        // Render-driven templating: load the model's own chat_template. Drives
        // text AND vision turns (the render's image placeholders expand to the
        // real pad-row block, embeddings spliced in during prefill, see
        // `buildRenderedTurn`). A model without an embedded template keeps the
        // hand glue. The two overrides swap in a known-good template instead of
        // the model's own: Google's upstream one for gemma4 finetunes shipping
        // an older/stripped variant, froggeric's fixed one for qwen35.
        // K2's template carries its tool-call syntax and effort markers; the hand
        // glue below cannot declare tools, so a template that fails to load
        // leaves the model without the image tool.
        self.template = if (cfg.gemma4_canonical_template and self.arch.family() == .gemma4)
            (chat_template.ChatTemplate.gemma4Canonical(arena) catch null)
        else if (cfg.qwen35_fixed_template and self.arch.family() == .qwen35)
            (chat_template.ChatTemplate.qwen35Fixed(arena) catch null)
        else
            (model_file.template(arena, &self.file) catch |err| blk: {
                std.log.warn("chat template unusable ({t}); hand glue, no tool declarations", .{err});
                break :blk null;
            });
        // What the model's own template says its thought markers are, which outranks
        // the per-family guess (see `chat.reasoning`). Whichever template won above.
        chat.observeReasoning(gpa, if (self.template != null) &self.template.? else null);
        self.pending_markers = cfg.reasoning_markers;
        self.pending_markers.adopt();
        self.bos_str = if (self.tok.bos) |b| (self.tok.decodeAlloc(gpa, &.{b}) catch "") else "";
        self.eos_str = if (self.tok.eos) |e| (self.tok.decodeAlloc(gpa, &.{e}) catch "") else "";

        // Snapshot the prompt prefix so `reset` can restore it verbatim.
        self.initial_ids = .empty;
        try self.initial_ids.appendSlice(gpa, self.ids.items);
        return self;
    }

    /// Rewind the per-turn sampling seed stream to `seed`. `reset` deliberately
    /// leaves it running, so two chats never sample alike; a caller that needs
    /// the opposite (chat-probe's `--repeat`, comparing two runs of the same
    /// messages) has to ask for it.
    pub fn reseed(self: *Session, seed: u64) void {
        self.seeds = sample.SeedSeq.init(seed);
    }

    /// Start a fresh conversation (KV + transcript reset, LLM residency re-armed).
    /// CONTRACT: the caller must first stop the app-level diffusion engine (join
    /// its worker) so no diffusion thread is still touching a transcript GenImage
    /// as this frees the messages, the session no longer owns that engine.
    /// Returns false when a turn is generating: the reset is REFUSED then (it
    /// would free messages the worker renders the prompt from), so the
    /// conversation has NOT ended and a caller must not act as though it had.
    pub fn reset(self: *Session) bool {
        if (self.busy()) return false;

        for (self.messages.items) |*m| m.deinit(self.gpa);
        self.messages.clearRetainingCapacity();

        // Queued outcome notes describe the conversation being cleared, and they
        // flush on the next `submit` whenever that happens to be. Keeping them
        // across a boundary is how a brand new chat opened with
        // "[image tool] finished: ...", reporting a render the model it is
        // talking to has no tool call for.
        for (self.pending_notes.items) |n| self.gpa.free(n);
        self.pending_notes.clearRetainingCapacity();

        for (self.attach_view.items) |gi| freeGenImage(self.gpa, gi);
        self.attach_view.clearRetainingCapacity();
        for (self.attach_rgb.items) |im| self.gpa.free(im.rgb);
        self.attach_rgb.clearRetainingCapacity();

        self.mu.lockUncancelable(self.io);
        self.pending.clearRetainingCapacity();
        // The transcript those footer numbers described is gone.
        self.turn_stats = .{};
        self.user_stats = null;
        self.primed_pub = null;
        self.stats_live = false;
        self.mu.unlock(self.io);
        self.progress.reset();

        self.ids.clearRetainingCapacity();
        self.ids.appendSlice(self.gpa, self.initial_ids.items) catch |err|
            std.log.err("reset: restore prompt prefix failed: {t}", .{err});

        // resetResidency issues device work (shrinks the grown KV back to the
        // initial capacity, brings CPU-offloaded layers back onto the GPU, zeroes
        // recurrent state, and re-arms dynamic offload for the fresh small
        // context), so the LLM context must be current on this (UI) thread. All
        // GPU workers are joined above, so there's no concurrent device access.
        self.dev.bindThread();
        self.image_evicted = false; // a fresh chat starts from the armed baseline
        switch (self.arch) {
            inline else => |*a| a.model.resetResidency(self.vram_budget) catch |err|
                std.log.err("reset: residency reset failed: {t}", .{err}),
        }
        self.ctx_dirty = false; // context and (restored) ids agree again
        self.invalidateCheckpoints(); // they snapshot a context that no longer exists

        self.gen_err = null;
        self.wake();
        return true;
    }

    /// Drop every turn checkpoint (and any rollback request naming one). Called
    /// whenever the cache CONTENT is about to be rebuilt or destroyed, a
    /// snapshot is only meaningful over the exact rows it was taken with.
    fn invalidateCheckpoints(self: *Session) void {
        if (self.checkpoints.items.len > 0) {
            std.log.info("[ckpt] dropped {d} checkpoint(s) ({d:.1} MiB) — context invalidated", .{
                self.checkpoints.items.len, mib(checkpointsBytes(self.checkpoints.items)),
            });
        }
        clearCheckpoints(self.gpa, &self.checkpoints);
        self.cur_turn_q = null;
        self.pending_restore = null;
    }

    /// Rebuild the KV cache at a new element dtype (the config f32<->f16 toggle),
    /// keeping the model WEIGHTS resident, a "context reload", not a model
    /// reload. Frees + re-creates the K/V buffers at `dtype` and resets the
    /// committed length to 0; `ids` still hold the whole transcript, so the next
    /// turn re-prefills it. Runs on the UI thread like `updateSettings`; the
    /// caller must ensure no generation is in flight (returns error.Busy if so).
    /// Errors (error.KvDtypeUnsupported) if the active arch can't do `dtype`.
    pub fn rebuildContext(self: *Session, dtype: kv_cache.KvDtype) !void {
        if (self.busy()) return error.Busy;
        self.dev.bindThread();
        switch (self.arch) {
            inline else => |*a| try a.model.reinitCache(dtype),
        }
        self.invalidateCheckpoints(); // cache emptied; snapshots pair with old rows
        self.wake();
    }

    pub fn imagesEnabled(self: *const Session) bool {
        return self.images_enabled;
    }

    /// Ask the running generation to stop at the next token (no-op if idle).
    pub fn requestCancel(self: *Session) void {
        self.cancel.store(true, .release);
        // A worker parked at the pause gate would never observe the cancel; wake
        // it (without unpausing, the pause button stays in sync) so its
        // checkpoint re-reads `cancel` and returns `.canceled`.
        self.pause.wake(self.io);
    }

    /// Park the decode worker at the next token boundary (holding KV + weights),
    /// or release it. Engine thread; driven by the LLM's own pause verb. On resume,
    /// dispatch any turn that was queued while paused (staged by `submit` but
    /// never spawned, see the `turn_staged && !busy() && worker == null` state).
    pub fn setPaused(self: *Session, paused: bool) void {
        if (paused) {
            self.pause.pause(self.io);
            return;
        }
        self.pause.unpause(self.io);
        if (self.turn_staged and !self.busy() and self.worker == null) {
            self.spawnWorker() catch |err| {
                self.gen_err = err;
                std.log.err("resume dispatch failed: {t}", .{err});
            };
        }
    }

    /// Ask a paused, in-flight decode worker to suspend at its next token
    /// boundary: it stops with the assistant turn left OPEN and sets
    /// `suspended_midturn`. Async, poll `busy()`; when it clears, the raw `ids`
    /// (prompt + partial response) can be carried across an unload and resumed
    /// (reprefill + continue). No-op if not generating. (Tier 3.)
    pub fn requestSuspend(self: *Session) void {
        self.pause.requestUnload(self.io);
    }

    /// Resume a suspended mid-turn response after an unload+reload: `ids` already
    /// holds the open turn (adoptSuspended set it), so spawn the decode worker,
    /// prepareTurn reprefills all of `ids` (KV empty) and engine.generate
    /// continues that same response. No new turn is staged. (Tier 3.)
    pub fn continueOpenTurn(self: *Session) !void {
        // Resuming an existing turn: its user message was measured before the
        // unload, and this pass re-prefills the whole transcript, publishing
        // that as the message's cost would overwrite the real figure with the
        // reload's, and with no prompt size beside it (nothing is built here).
        self.fresh_user_turn = false;
        try self.spawnWorker();
    }

    pub fn isPaused(self: *Session) bool {
        return self.pause.isPaused(self.io);
    }

    /// Whether this session renders prompts from the model's embedded
    /// chat_template (vs the hand glue). A changed system prompt can be applied
    /// live only in this mode; `Driver.applySettings` reloads otherwise.
    pub fn templateActive(self: *const Session) bool {
        return self.template != null;
    }

    /// Stage `base` as the conversation's system prompt from the next message on
    /// (UI thread). The worker reads `system` mid-turn, so `submit`/`regenerate`
    /// adopt it at the boundary, and the re-rendered system turn plus `reconcile`
    /// apply it. Template sessions only: hand glue bakes the prompt into
    /// `initial_ids` (`setSystemNow`, or a reload).
    pub fn stageSystem(self: *Session, base: []const u8) void {
        const next = SystemPrompt.init(self.gpa, self.images_enabled, base) catch return;
        // Against the pending value when one is staged, so a repeat stages nothing.
        const current = self.pending_system orelse self.system;
        if (next.eql(current)) return next.deinit(self.gpa);
        if (self.pending_system) |old| old.deinit(self.gpa);
        self.pending_system = next;
    }

    /// The system prompt's base the next turn runs under.
    pub fn systemBase(self: *const Session) []const u8 {
        return (self.pending_system orelse self.system).base;
    }

    /// Make `base` the system prompt now, prompt prefix included, for any
    /// session. Only with an empty context: on a fresh session, or right after
    /// `reset` (a new chat, a reopened one).
    pub fn setSystemNow(self: *Session, base: []const u8) !void {
        std.debug.assert(!self.busy());
        const next = try SystemPrompt.init(self.gpa, self.images_enabled, base);
        if (self.pending_system) |p| p.deinit(self.gpa);
        self.pending_system = null;
        self.system.deinit(self.gpa);
        self.system = next;
        self.initial_ids.clearRetainingCapacity();
        if (self.arch.family() == .gemma3 or self.arch.family() == .gemma4 or self.arch.family() == .muse_glimmer) {
            if (self.tok.specialId("<bos>")) |bos| try self.initial_ids.append(self.gpa, bos);
        }
        try chat.appendSystem(&self.tok, self.gpa, if (next.text.len > 0) next.text else null, &self.initial_ids);
        self.ids.clearRetainingCapacity();
        try self.ids.appendSlice(self.gpa, self.initial_ids.items);
    }

    /// Adopt a system-prompt change staged by `stageSystem`, at a turn
    /// boundary (UI thread, no worker running, callers guard on `busy()`), so
    /// the worker never reads `system` while it is swapped.
    fn adoptPendingSystem(self: *Session) void {
        if (self.pending_system) |p| {
            self.system.deinit(self.gpa);
            self.system = p;
            self.pending_system = null;
        }
    }

    /// Apply the non-load-affecting settings live (no reload, so the chat is
    /// preserved): reasoning and the sampling controls. The VRAM meter policy
    /// (split/limit) is applied separately via `applyVramPolicy`; diffusion-
    /// facing settings go to the app-level engine.
    pub fn updateSettings(self: *Session, cfg: *const config.Config) void {
        // Reasoning is process-global (like the family) and only shapes the
        // *next* prompt built, so flipping it mid-conversation is safe without a
        // reload, the current turn already has its ids.
        chat.setThinking(cfg.reasoning);
        if (cfg.reasoning_effort_explicit)
            chat.setReasoningEffort(toReasoningEffort(cfg.reasoning_effort))
        else
            chat.setReasoningEffortDefault(toReasoningEffort(cfg.reasoning_effort));
        // Sampling is staged, not applied: `submit` copies it into `opts` at the
        // next turn boundary (a turn possibly generating right now keeps the
        // params it started with, no racing the worker's read of `opts`).
        self.pending_sampling = samplingParams(cfg);
        self.pending_markers = .of(cfg);
        // The per-reply token cap is staged the same way (the worker's decode
        // loop reads `opts.max_new_tokens` for the whole turn). Resolved against
        // the LIVE context ceiling, so "unlimited" tracks a context rebuild.
        self.pending_max_new_tokens = resolveMaxNew(cfg.max_new_tokens, self.opts.max_context);
        // Checkpoint budget likewise (the worker reads it in takeCheckpoint).
        self.pending_budget = @as(u64, cfg.regen_cache_mb) << 20;
        // Whether the model is told the image tool exists is the client's
        // answer about the whole fleet, and it moves while a session is
        // resident: a host that renders nothing itself gains the tool the
        // moment one that does comes up. Live here, because everything reading
        // it (the tools block, the system text, the reply scan) is per turn;
        // a session that bakes its system prompt in is reloaded instead.
        self.images_enabled = cfg.image_tool;
        // The prompt's base is the conversation's (`stageSystem`), not the
        // setting's; only the image-tool text it carries follows the setting.
        if (self.template != null) self.stageSystem((self.pending_system orelse self.system).base);
        // (vision_budget is reload-triggering, not live, it sizes the LLM's
        // image-prefill buffers at load; see `reloadEql` / the gemma4 load path.)
    }

    // --- vram.Participant adapter --------------------------------------------
    // Lets the app-level `vram.Arbiter` drive this LLM's device residency the
    // same way it (will) drive diffusion. Read thunks are thread-safe (plain
    // field/atomic reads). `applyBudget` mutates residency + binds the context,
    // so it runs ONLY on the worker (via `pollAndApply` at a token boundary) or
    // on the arbiter thread while the LLM is idle, never racing the worker.
    fn vpUsage(ctx: *anyopaque) u64 {
        return fromCtx(ctx).dev.deviceUsed();
    }
    /// Footprint with every offloaded layer promoted back, what the LLM would
    /// hold if nothing contended. Lets the arbiter tell "this LLM is small" from
    /// "this LLM is squeezed", so an idle image model yields only the deficit.
    fn vpDemand(ctx: *anyopaque) u64 {
        const self = fromCtx(ctx);
        return switch (self.arch) {
            inline else => |*a| residency.demand(&a.model),
        };
    }

    /// Free VRAM a forward needs ABOVE steady-state residency, so the ceiling the
    /// arbiter publishes is one the promote loop can actually fill. Same formula
    /// `residency.promoteBack` gates on, deliberately: when the two disagree the
    /// difference is layers stranded on the host, computing on the CPU, while the
    /// card's real budget goes unspent.
    fn vpHeadroom(ctx: *anyopaque) u64 {
        const self = fromCtx(ctx);
        return switch (self.arch) {
            inline else => |*a| residency.promoteReserve(&a.model),
        };
    }

    /// Itemized predicted vs actual residency. Reported rather than merely
    /// summed so a prediction that disagrees with reality is visible instead of
    /// silently becoming a too-low residency ceiling.
    pub fn residencyNeed(self: *Session) vram.Bytes {
        return switch (self.arch) {
            inline else => |*a| residency.need(&a.model),
        };
    }
    pub fn residencyHave(self: *Session) vram.Bytes {
        return switch (self.arch) {
            inline else => |*a| residency.measured(&a.model),
        };
    }

    /// MEASURED device memory by component, and what nothing claimed.
    ///
    /// `residency.measured` derives `scratch` by subtracting weights and K/V from
    /// the total, so every buffer nobody itemized lands in it and it can only ever
    /// be read as "the rest". These figures come from the allocator tagging each
    /// buffer as it makes it, so `unattributed` is a real number: bytes inside
    /// `deviceUsed` that no allocation path claimed, i.e. an accounting hole
    /// rather than a component.
    ///
    /// Separately reports the driver's per-process footprint minus ours, which is
    /// the VRAM we hold but never allocated through the backend at all (the CUDA
    /// context, JIT'd module cubins, library workspaces, the window's textures).
    /// That figure is what the budget gets wrong when it plans a ceiling.
    /// Format the tag breakdown into `buf` as "weights 16920 + kv 1995 + ...",
    /// returning it and the total it accounts for. Shared by the load-time log
    /// and the live TP_DUMP_VRAM sample so the two can never phrase it
    /// differently.
    pub fn memTagLine(self: *Session, buf: []u8) struct { text: []const u8, named: u64 } {
        const tags = self.dev.memTagBreakdown();
        var named: u64 = 0;
        var w = std.Io.Writer.fixed(buf);
        for (tags, 0..) |v, i| {
            if (v == 0) continue;
            named += v;
            const t: device.MemTag = @fromBackingInt(@intCast(i));
            w.print("{s} {d} + ", .{ t.name(), v >> 20 }) catch break;
        }
        return .{ .text = w.buffered(), .named = named };
    }

    pub fn logMemTags(self: *Session, proc_used: u64) void {
        const used = self.dev.deviceUsed();
        var buf: [320]u8 = undefined;
        const line = self.memTagLine(&buf);
        const jit = self.dev.jitStats();
        std.log.info("[vram] LLM tagged: {s}unattributed {d} = {d} MiB · {d} PTX modules JIT'd in {d} ms", .{
            line.text, (used -| line.named) >> 20, used >> 20, jit.count, jit.ns / 1_000_000,
        });
        if (proc_used > 0) std.log.info("[vram] LLM outside the allocator: process {d} MiB - tracked {d} = {d} MiB (CUDA context, module cubins, library workspaces, UI textures)", .{
            proc_used >> 20, used >> 20, (proc_used -| used) >> 20,
        });
    }
    /// What an image model can never take from this LLM: only the bytes that do
    /// not migrate (embeddings, LM head, scratch). See `residency.evictionFloor`.
    ///
    /// This used to report `ctxKvBytes()`, the committed context computed from the
    /// conversation length and every layer's dims. That is a floor which keeps
    /// reserving the K/V of layers already living on the host, so a working image
    /// model was squeezed by GiBs nobody held — and the squeeze grew with the
    /// conversation. Migration carries K/V to the host shadow, so the context is
    /// not what is at stake; speed is.
    fn vpFloor(ctx: *anyopaque) u64 {
        const self = fromCtx(ctx);
        return switch (self.arch) {
            inline else => |*a| residency.evictionFloor(&a.model),
        };
    }
    fn vpBusy(ctx: *anyopaque) bool {
        return fromCtx(ctx).busy();
    }
    fn vpApply(ctx: *anyopaque, target: u64) void {
        const self = fromCtx(ctx);
        self.dev.bindThread();
        switch (self.arch) {
            inline else => |*a| {
                // Snapshot residency around the settle so we can log exactly what
                // moved (settleTo is idempotent, an already-satisfied target
                // shifts nothing, so we stay quiet unless the split actually
                // changed, mirroring the per-turn tok/s summary).
                const before = residency.snapshot(&a.model);
                residency.settleTo(&a.model, target) catch |err| {
                    std.log.warn("[vram] LLM settle→{d}MB failed: {t}", .{ target >> 20, err });
                    return;
                };
                const after = residency.snapshot(&a.model);
                if (after.n_cpu != before.n_cpu) {
                    const dir = if (after.n_cpu > before.n_cpu) "offload→CPU" else "promote→GPU";
                    std.log.info("[vram] LLM {s} (target {d} MiB): {d}→{d}/{d} layers on host · device {d}→{d} MiB · {d} MiB free", .{
                        dir,               target >> 20,     before.n_cpu,   after.n_cpu, after.n_layers,
                        before.device_mib, after.device_mib, after.free_mib,
                    });
                    // A promote re-creates a layer's K/V and leaves its weights to the
                    // next forward, which then pays the upload, from the file's mapping
                    // through page faults, in the middle of the user's turn: 15 s on
                    // a 31B whose 50 layers an image had borrowed. Idle time is free,
                    // so pay it here, sequentially, right after the promote.
                    if (after.n_cpu < before.n_cpu and !self.busy()) {
                        const t0 = std.Io.Clock.real.now(self.io).nanoseconds;
                        a.model.warmWeights();
                        std.log.info("[vram] LLM warmed the promoted layers' weights in {d} ms", .{
                            @divTrunc(std.Io.Clock.real.now(self.io).nanoseconds - t0, std.time.ns_per_ms),
                        });
                    }
                    // An offload wave that STILL ends over target means the
                    // ceiling is below the un-evictable minimum (KV + embeddings
                    // + head + scratch), every layer was migrated chasing it.
                    // That target is garbage; say so instead of failing silently.
                    if (after.n_cpu > before.n_cpu and after.device_mib > (target >> 20))
                        std.log.warn("[vram] LLM residency target {d} MiB is unreachable: {d} MiB remain resident with {d}/{d} layers on host — suspect a bogus published budget", .{
                            target >> 20, after.device_mib, after.n_cpu, after.n_layers,
                        });
                }
            },
        }
    }
    fn fromCtx(ctx: *anyopaque) *Session {
        return @ptrCast(@alignCast(ctx));
    }
    const vp_vtable: vram.Participant.VTable = .{
        .usage = vpUsage,
        .demand = vpDemand,
        .headroom = vpHeadroom,
        .floor = vpFloor,
        .busy = vpBusy,
        .applyBudget = vpApply,
    };

    /// This LLM as a `vram.Participant` the app-level arbiter can drive.
    pub fn participant(self: *Session) vram.Participant {
        return .{ .ctx = self, .control = &self.control, .vtable = &vp_vtable };
    }

    /// `engine.residency_poll` thunk: at each token boundary, enact any target
    /// the arbiter published to `control`, on the worker's own bound thread.
    ///
    /// `replan` runs FIRST because `pollAndApply` only enacts the LAST published
    /// ceiling: the arbiter re-plans on external edges (a queue starting or
    /// draining, a meter drag, the turn's own idle->busy edge), so a turn that
    /// began squeezed stayed squeezed for its whole prefill however much VRAM the
    /// image model handed back meanwhile.
    fn residencyPollThunk(ctx: *anyopaque) void {
        const self = fromCtx(ctx);
        if (self.replan) |r| r();
        self.participant().pollAndApply();
    }

    /// `boundary.Hook` thunk: a stepper's prefill chunk boundary, which reaches
    /// none of `engine.generate`'s loops. Runs exactly what the decode loop runs
    /// between tokens, so residency, pause and cancel behave the same in both
    /// halves of a turn and the trio is defined in one place.
    ///
    /// `suspended_out` points at the session rather than at `generate`'s stack
    /// local: an unload-while-paused during PREFILL has to leave the turn open
    /// too, so a reload can reprefill `ids` and continue (Tier 3).
    fn prefillBoundaryThunk(ctx: *anyopaque) bnd.Outcome {
        const self = fromCtx(ctx);
        if (self.side_opts) |so| return if (engine.checkpoint(self.io, so) == .stop) .stop else .proceed;
        var o = self.opts;
        o.suspended_out = &self.turn_suspended;
        return if (engine.checkpoint(self.io, o) == .stop) .stop else .proceed;
    }

    /// pipeline reclaim hook: free LLM VRAM for a large VAE
    /// decode by migrating chat layers to the CPU, done even under chat priority,
    /// as the agreed last resort so a big image never just fails. Migrates JUST
    /// ENOUGH to free ~`needed` bytes (the decode's remaining deficit), leaving
    /// the rest of the LLM resident so it stays fast; `needed == 0` (or more than
    /// the LLM holds) migrates everything it can. Returns the device bytes freed.
    /// Runs on the DIFFUSION thread, so it binds the LLM context and is safe only
    /// when the LLM is idle (else it declines, returns 0, and the pipeline
    /// falls back to tiling / CPU). The `vram.Arbiter` promotes the layers back
    /// back when the image queue drains (`vcExit` -> the arbiter's rebalance).
    pub fn imageReclaim(self: *Session, needed: u64) u64 {
        if (self.busy()) {
            std.log.info("[reclaim] declined: LLM is generating (can't migrate mid-decode)", .{});
            return 0;
        }
        if (self.vram_budget == 0) {
            std.log.info("[reclaim] declined: no VRAM budget (auto)", .{});
            return 0;
        }
        self.dev.bindThread();
        const before = self.dev.deviceUsed();
        const t0 = std.Io.Clock.real.now(self.io).nanoseconds;
        switch (self.arch) {
            inline else => |*a| {
                if (a.model.split == null)
                    a.model.enableCpuSplit(.attn, self.vram_budget, true) catch |err| {
                        std.log.warn("[reclaim] enableCpuSplit failed: {t}", .{err});
                        return 0;
                    };
                if (needed == 0 or needed >= before)
                    a.model.offloadUntilFree(std.math.maxInt(u64)) catch {} // migrate all it can
                else
                    a.model.offloadToBudget(before - needed) catch {}; // just enough
            },
        }
        const freed = before -| self.dev.deviceUsed();
        const ms = @as(f64, @floatFromInt(std.Io.Clock.real.now(self.io).nanoseconds - t0)) / 1e6;
        std.log.info("[reclaim] needed={d}MB migrated LLM {d}MB→CPU in {d:.0}ms (LLM now {d}MB device)", .{
            needed >> 20, freed >> 20, ms, self.dev.deviceUsed() >> 20,
        });
        if (freed > 0) self.image_evicted = true;
        return freed;
    }

    /// Detach the conversation transcript so it survives a session teardown:
    /// returns `messages` and leaves the session with an empty list (so its
    /// `deinit` won't free the carried messages). Messages are gpa-owned, so they
    /// outlive the load-once arena. Caller must have joined all workers first.
    pub fn detachTranscript(self: *Session) std.ArrayList(Message) {
        const m = self.messages;
        self.messages = .empty;
        return m;
    }

    /// Adopt a transcript carried from a previous session and rebuild `ids` by
    /// replaying each turn's text into THIS model's tokenizer/chat template. KV
    /// stays empty (len 0), the next turn's prefill replays the whole context
    /// into the new model. `ids` must already hold the init prompt prefix
    /// (BOS + system), which a fresh session has. Image attachments are not
    /// re-encoded across a model swap (text is preserved; the model won't re-see
    /// past images). Takes ownership of `msgs`.
    pub fn adoptTranscript(self: *Session, msgs: std.ArrayList(Message)) !void {
        self.messages = msgs;
        try self.replayTranscript(self.messages.items);
        self.wake();
    }

    /// Adopt a transcript AND its exact `ids` token sequence carried from an
    /// unload-while-paused suspend (Tier 3). Unlike `adoptTranscript`, this does
    /// NOT replay/close the turns, it restores the raw `ids` verbatim (which may
    /// end inside an OPEN assistant turn: prompt + partial response, no turn-end),
    /// so a subsequent worker reprefills all of `ids` (KV is empty on this fresh
    /// session) and continues decoding that same response. Takes ownership of
    /// `msgs`; copies `ids` (caller frees its buffer).
    pub fn adoptSuspended(self: *Session, msgs: std.ArrayList(Message), ids: []const u32) !void {
        self.messages = msgs;
        self.ids.clearRetainingCapacity();
        try self.ids.appendSlice(self.gpa, ids);
        self.wake();
    }

    /// Rebuild `ids` from scratch: the init prompt prefix + each message's
    /// ACTIVE variant replayed through this model's tokenizer/chat template.
    /// The device context is NOT touched, callers either run on a fresh
    /// session (adopt: KV len 0, so the next prefill replays everything) or
    /// set `ctx_dirty` so the next turn's worker clears it first. Past image
    /// turns replay as their text only (embeddings are not re-encoded, the
    /// model won't re-see those images), the same accepted limitation as a
    /// model-swap adopt; the CURRENT turn's images are re-encoded for real on
    /// a regenerate (see `regenerate`).
    fn replayTranscript(self: *Session, msgs: []const Message) !void {
        self.ids.clearRetainingCapacity();
        try self.ids.appendSlice(self.gpa, self.initial_ids.items);
        for (msgs) |*m| switch (m.role) {
            .user => try chat.appendUser(&self.tok, self.gpa, m.activeConst().text.items, &self.ids),
            .assistant => {
                if (chat.family == .muse_glimmer) {
                    const mm = toolcall.splitMuse(m.activeConst().text.items);
                    if (mm.think) |t| {
                        try self.tok.encode(self.gpa, "<|start|>assistant to=self<|message|>", &self.ids);
                        try self.tok.encode(self.gpa, t, &self.ids);
                        try self.tok.encode(self.gpa, "<|eom|>", &self.ids);
                    }
                    try self.tok.encode(self.gpa, "<|start|>assistant to=user<|message|>", &self.ids);
                    try self.tok.encode(self.gpa, mm.answer, &self.ids);
                    try self.tok.encode(self.gpa, "<|eot|>", &self.ids);
                } else {
                    try chat.openAssistant(&self.tok, self.gpa, &self.ids);
                    // Hand glue has no slot for another model's thought, so it is dropped.
                    const t = m.activeConst().replayParts(liveOwns).content;
                    if (t.len > 0) try self.tok.encode(self.gpa, t, &self.ids);
                    try chat.closeAssistant(self.gpa, &self.ids);
                }
            },
        };
    }

    pub fn deinit(self: *Session) void {
        // A worker parked at the pause gate returns only for a cancel or a resume.
        self.requestCancel();
        if (self.worker) |t| t.join();
        // The Driver owns the diffusion engine and has stopped it before this, so
        // no diffusion worker still touches a transcript GenImage.
        for (self.attach_view.items) |gi| freeGenImage(self.gpa, gi);
        self.attach_view.deinit(self.gpa);
        for (self.attach_rgb.items) |im| self.gpa.free(im.rgb);
        self.attach_rgb.deinit(self.gpa);
        for (self.turn_images.items) |im| self.gpa.free(im.rgb);
        self.turn_images.deinit(self.gpa);
        for (self.pending_notes.items) |n| self.gpa.free(n);
        self.pending_notes.deinit(self.gpa);
        if (self.turn_text.len > 0) self.gpa.free(self.turn_text);
        if (self.side_result) |*r| r.deinit(self.gpa);
        switch (self.arch) {
            inline else => |*a| {
                a.model.deinit();
                if (a.vit) |*v| v.deinit();
            },
        }
        if (self.template) |*t| t.deinit();
        self.system.deinit(self.gpa);
        if (self.pending_system) |p| p.deinit(self.gpa);
        if (self.bos_str.len > 0) self.gpa.free(self.bos_str);
        if (self.eos_str.len > 0) self.gpa.free(self.eos_str);
        if (self.mmproj_gguf) |*g| g.deinit();
        for (self.messages.items) |*m| m.deinit(self.gpa);
        self.messages.deinit(self.gpa);
        clearCheckpoints(self.gpa, &self.checkpoints);
        self.checkpoints.deinit(self.gpa);
        self.pending.deinit(self.gpa);
        self.ids.deinit(self.gpa);
        self.initial_ids.deinit(self.gpa);
        self.dev.deinit();
        self.tok.deinit();
        switch (self.arch) {
            inline else => |*a| a.lm.deinit(),
        }
        self.file.deinit();
        const gpa = self.gpa;
        gpa.destroy(self);
    }

    /// Vision tower loaded for the active architecture?
    fn hasVit(self: *const Session) bool {
        return switch (self.arch) {
            inline else => |*a| a.vit != null,
        };
    }

    pub fn busy(self: *Session) bool {
        return self.generating.load(.acquire);
    }

    /// The worker is running a `complete`, not a turn.
    pub fn completing(self: *Session) bool {
        return self.side_active and self.busy();
    }

    /// A turn is staged but not running: `submit` accepted it and `spawnWorker`
    /// deferred it at the pause gate. Its empty assistant message is already in
    /// the transcript, so anything waiting for a reply must treat this as
    /// unfinished instead of reading that message.
    ///
    /// `turn_staged` is cleared on the worker thread (freeTurn), so only read it
    /// when `busy()` is false: then either no worker exists yet or the worker's
    /// release store to `generating` has published the clear.
    pub fn turnPending(self: *Session) bool {
        return !self.busy() and self.turn_staged;
    }

    pub fn visionEnabled(self: *const Session) bool {
        return self.hasVit();
    }

    /// Whether weight noise would do anything to the model that is actually loaded
    /// (see `llm.session.weightNoiseSupported`). The GUI asks rather than assuming:
    /// the controls otherwise light up for a Qwen, or for a QAT Gemma 4 whose q4_0
    /// linears have no noised kernels, and silently do nothing.
    pub fn weightNoiseSupported(self: *const Session) bool {
        return device.weightNoiseSupported(self.dev.backendKind(), &self.file);
    }

    /// Current context length in tokens (KV rows used).
    pub fn ctxTokens(self: *Session) usize {
        return switch (self.arch) {
            inline else => |*a| a.model.cached(),
        };
    }

    /// Total KV-cache bytes for the current context (all attention layers,
    /// logical footprint, K+V at the session's KV dtype), what the context
    /// "costs" in memory regardless of whether a given layer's KV lives on the
    /// GPU or the CPU.
    pub fn ctxKvBytes(self: *Session) u64 {
        return switch (self.arch) {
            inline else => |*a| switch (@TypeOf(a.*).family) {
                // qwen3 is uniform full attention: every layer holds the whole context.
                .qwen3, .k2_horizon => 2 * @as(u64, a.model.cfg.n_layers) * a.model.kv_dtype.sizeBytes(a.model.cached() * a.model.cfg.kvDim()),
                .qwen35 => 2 * @as(u64, a.model.cfg.nAttnLayers()) * a.model.kv_dtype.sizeBytes(a.model.cached() * a.model.cfg.kvDim()),
                // gemma3/gemma4 LOCAL (sliding-window) layers hold only a fixed ring
                // (window + one prefill chunk), so their footprint plateaus instead
                // of growing with the conversation; GLOBAL layers hold
                // the full context. gemma4's KV dim also varies per layer.
                .gemma3 => blk: {
                    const cfg = a.model.cfg;
                    const cached: u64 = a.model.cached();
                    const ring: u64 = if (cfg.sliding_window != 0) cfg.sliding_window + 128 else cached;
                    var rows: u64 = 0;
                    for (0..cfg.n_layers) |l| rows += if (cfg.isGlobal(l)) cached else @min(cached, ring);
                    break :blk 2 * @as(u64, a.model.kv_dtype.sizeBytes(rows * cfg.kvDim()));
                },
                .gemma4, .muse_glimmer => blk: {
                    const cfg = a.model.cfg;
                    const cached: u64 = a.model.cached();
                    // Local layers use a ring of window + one prefill batch (the
                    // stepper's localRingMax/localRingText; Muse's image budget
                    // is one text chunk, so both equal window + prefill_chunk).
                    const ring: u64 = if (cfg.sliding_window != 0) cfg.sliding_window + cfg.maxBatch() else cached;
                    var kv: u64 = 0;
                    for (0..cfg.n_layers) |l| {
                        const layer_rows = if (cfg.isGlobal(l)) cached else @min(cached, ring);
                        kv += layer_rows * cfg.kvDim(l);
                    }
                    break :blk 2 * @as(u64, a.model.kv_dtype.sizeBytes(kv));
                },
            },
        };
    }

    /// LLM layer residency: how many layers run on the GPU vs the CPU, and what
    /// the CPU-resident ones weigh. `cpu`/`host_bytes` are 0 when no split is
    /// armed (fully resident).
    pub const Residency = struct { gpu: usize, cpu: usize, host_bytes: u64 };
    pub fn llmResidency(self: *Session) Residency {
        return switch (self.arch) {
            inline else => |*a| blk: {
                const total = a.model.cfg.n_layers;
                const cpu = if (a.model.split) |sp| sp.n_cpu else 0;
                break :blk .{
                    .gpu = total - cpu,
                    .cpu = cpu,
                    .host_bytes = residency.hostWeightBytes(&a.model),
                };
            },
        };
    }

    /// Attach a decoded image (packed RGB) to the next message. Shown as a
    /// thumbnail strip now; encoded and interleaved into the turn on send.
    pub fn attachImage(self: *Session, rgb_src: []const u8, w: usize, h: usize) !void {
        if (!self.hasVit()) {
            std.log.warn("dropped image ignored: vision tower not loaded", .{});
            return;
        }
        const rgb = try self.gpa.dupe(u8, rgb_src);
        errdefer self.gpa.free(rgb);
        const gi = try self.gpa.create(GenImage);
        gi.* = .{ .id = diffuser.nextImageId(), .prompt = try self.gpa.dupe(u8, ""), .wake = self.wake, .io = self.io, .width = w, .height = h };
        gi.rgba = try rgbToRgba(self.gpa, rgb, w, h);
        gi.status = .init(@backingInt(GenStatus.done));
        try self.attach_view.append(self.gpa, gi);
        try self.attach_rgb.append(self.gpa, .{ .rgb = rgb, .width = w, .height = h });
        self.wake();
    }

    pub fn pendingAttachments(self: *const Session) []const *GenImage {
        return self.attach_view.items;
    }

    /// Drop a not-yet-sent attachment (and its parallel raw RGB) by index.
    pub fn removeAttachment(self: *Session, idx: usize) void {
        if (idx >= self.attach_view.items.len) return;
        freeGenImage(self.gpa, self.attach_view.orderedRemove(idx));
        self.gpa.free(self.attach_rgb.orderedRemove(idx).rgb);
        self.wake();
    }

    /// Queue a note for the model to read at the next turn boundary. Takes
    /// ownership of `text`.
    pub fn queueNote(self: *Session, text: []u8) void {
        self.pending_notes.append(self.gpa, text) catch self.gpa.free(text);
        self.wake();
    }

    /// Append a user turn and spawn the worker to stream the reply. No-op if a
    /// turn is already generating or there is nothing to send. Also refused while
    /// a turn is staged but not yet running (queued while paused, Tier 2): the
    /// LLM runs one turn at a time, so a second submit would clobber the staged
    /// turn's data. The queued turn must run (on resume) or be canceled first.
    pub fn submit(self: *Session, text: []const u8) !void {
        if (self.busy() or self.turn_staged) return;
        const trimmed = std.mem.trim(u8, text, " \t\r\n");
        if (trimmed.len == 0 and self.attach_view.items.len == 0) return;

        // Turn boundary: adopt any sampling/budget changes staged by
        // updateSettings, and draw this turn's sampling seed so no two turns
        // replay the same RNG stream. Safe here (UI thread, no worker yet).
        self.opts.sampling = self.pending_sampling;
        self.opts.max_new_tokens = self.pending_max_new_tokens;
        self.checkpoint_budget = self.pending_budget;
        self.adoptPendingSystem();
        self.pending_markers.adopt();
        self.opts.seed = self.seeds.next();

        // A new user message: this turn measures its prompt (a regenerate
        // re-runs one that was already measured, and leaves its numbers alone).
        self.fresh_user_turn = true;

        try flushNotes(self.gpa, &self.messages, &self.pending_notes);

        var um = try Message.init(self.gpa, .user);
        if (trimmed.len > 0) try um.active().text.appendSlice(self.gpa, trimmed);
        try um.attachments.appendSlice(self.gpa, self.attach_view.items);
        self.attach_view.clearRetainingCapacity();
        try self.messages.append(self.gpa, um);
        try self.messages.append(self.gpa, try Message.init(self.gpa, .assistant));

        // Stash the turn; the worker builds tokens after encoding any images
        // (encoding must run on the worker's CUDA thread).
        self.turn_text = if (trimmed.len > 0) try self.gpa.dupe(u8, trimmed) else "";
        try self.turn_images.appendSlice(self.gpa, self.attach_rgb.items);
        self.attach_rgb.clearRetainingCapacity();
        self.turn_staged = true;

        // spawnWorker defers if paused: the turn stays queued (shown in the
        // transcript with a pending assistant slot) and runs on resume (Tier 2).
        try self.spawnWorker();
    }

    /// Run `c` on the worker, apart from the conversation; `takeCompletion`
    /// has the answer once `busy()` clears. Refused like `submit` while a turn
    /// runs or waits. Uses the sampling settings staged for the next turn.
    pub fn complete(self: *Session, c: Completion) !void {
        if (self.busy() or self.turn_staged) return error.Busy;
        if (self.worker) |t| {
            t.join();
            self.worker = null;
        }
        const system = try self.gpa.dupe(u8, c.system);
        errdefer self.gpa.free(system);
        const user = try self.gpa.dupe(u8, c.user);
        errdefer self.gpa.free(user);
        if (self.side_result) |*r| r.deinit(self.gpa);
        self.side_result = null;
        self.side_job = .{
            .system = system,
            .user = user,
            .think = c.think,
            .seed = c.seed,
            .max_tokens = c.max_tokens,
            .sampling = self.pending_sampling,
        };
        self.cancel.store(false, .release);
        self.side_active = true;
        self.generating.store(true, .release);
        self.worker = std.Thread.spawn(.{}, completeMain, .{self}) catch |err| {
            self.generating.store(false, .release);
            self.side_job.?.deinit(self.gpa);
            self.side_job = null;
            return err;
        };
    }

    /// The finished `complete`, once. Null while it runs or when none ran.
    pub fn takeCompletion(self: *Session) ?Completion.Result {
        if (self.busy()) return null;
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        const r = self.side_result;
        self.side_result = null;
        return r;
    }

    fn completeMain(self: *Session) void {
        self.dev.bindThread();
        var job = self.side_job.?;
        self.side_job = null;
        defer job.deinit(self.gpa);
        var result: Completion.Result = .{};
        if (self.runCompletion(&job)) |text| {
            result.text = text;
        } else |err| {
            result.err = err;
            if (err != error.Stopped and err != error.ThoughtUnfinished) std.log.err("completion failed: {t}", .{err});
        }
        self.mu.lockUncancelable(self.io);
        self.side_result = result;
        self.mu.unlock(self.io);
        self.generating.store(false, .release);
        self.wake();
    }

    /// The worker half of `complete`. The chat's sequence is parked for the
    /// whole run and put back on every path out, and nothing here moves a
    /// layer: no residency poll runs, and the arbiter and `imageReclaim` leave
    /// a busy session alone.
    fn runCompletion(self: *Session, job: *const SideJob) ![]u8 {
        var ids: std.ArrayList(u32) = .empty;
        defer ids.deinit(self.gpa);
        try self.completionIds(job, &ids);
        const markers: ?toolcall.Reasoning = if (chat.reasoningAt(job.think.effort)) |r| .{ .open = r.open, .close = r.close } else null;
        const primed = primed: {
            const tail = try self.tok.decodeAlloc(self.gpa, ids.items[ids.items.len - @min(ids.items.len, 16) ..]);
            defer self.gpa.free(tail);
            break :primed toolcall.endsInsideThought(tail, markers);
        };

        var opts = self.opts;
        opts.sampling = job.sampling;
        opts.seed = job.seed;
        opts.max_new_tokens = job.max_tokens;
        opts.spec_k = 0;
        opts.tree_nodes = 0;
        opts.spec_stats = null;
        opts.pause = null;
        opts.suspended_out = null;
        opts.residency_poll = null;
        opts.timing = null;
        opts.progress = null;
        self.side_opts = opts;
        defer self.side_opts = null;
        const cs = engine.publishCancel(opts);
        defer cs.end();

        var out: std.Io.Writer.Allocating = .init(self.gpa);
        defer out.deinit();
        switch (self.arch) {
            inline else => |*a| {
                var side = try a.model.seqCreate(ids.items.len + job.max_tokens);
                a.model.seqSwap(&side);
                defer {
                    a.model.seqSwap(&side);
                    a.model.seqDestroy(&side);
                }
                _ = engine.generate(&a.model, &self.tok, self.io, self.gpa, &ids, opts, &out.writer) catch |err| {
                    if (engine.isCancelUnwind(err)) return error.Stopped;
                    return err;
                };
            },
        }
        if (self.cancel.load(.acquire)) return error.Stopped;
        const split = toolcall.splitThought(out.written(), markers, primed);
        if (split.open) return error.ThoughtUnfinished;
        return self.gpa.dupe(u8, std.mem.trim(u8, split.answer, " \t\r\n"));
    }

    /// `job`'s prompt as a fresh conversation: its system turn, its user turn,
    /// and an open assistant turn, through the model's own template when it has
    /// one. Never the chat's tools.
    fn completionIds(self: *Session, job: *const SideJob, ids: *std.ArrayList(u32)) !void {
        if (self.template) |*t| {
            const msgs = [_]chat_template.Message{
                .{ .role = .system, .content = job.system },
                .{ .role = .user, .content = job.user },
            };
            const current_date = try chat_template.currentDate(self.gpa, self.io);
            defer self.gpa.free(current_date);
            try t.renderIds(&self.tok, self.gpa, .{
                .messages = &msgs,
                .bos_token = self.bos_str,
                .eos_token = self.eos_str,
                .enable_thinking = job.think.on,
                .reasoning_effort = chat.templateReasoningEffortFor(chat.family, job.think.effort, chat.reasoning_effort_explicit),
                .current_date = current_date,
                .add_generation_prompt = true,
            }, ids);
            try chat.appendGenerationSuffixFor(&self.tok, self.gpa, job.think.on, ids);
            return;
        }
        if (self.arch.family() == .gemma3 or self.arch.family() == .gemma4 or self.arch.family() == .muse_glimmer) {
            if (self.tok.specialId("<bos>")) |bos| try ids.append(self.gpa, bos);
        }
        try chat.appendSystemFor(&self.tok, self.gpa, job.system, job.think, ids);
        try chat.appendUser(&self.tok, self.gpa, job.user, ids);
        try chat.openAssistantFor(&self.tok, self.gpa, job.think, ids);
    }

    /// The checkpoint covering the CURRENT last turn's boundary, when one
    /// exists, the fast-rollback target for regenerate/variant switch.
    fn turnCheckpoint(self: *Session) ?*const Checkpoint {
        const tq = self.cur_turn_q orelse return null;
        for (self.checkpoints.items) |*cp| {
            if (cp.q == tq) return cp;
        }
        return null;
    }

    /// Regenerate the LAST assistant response as a NEW variant (the › button
    /// on the newest variant). The displaced variant keeps its text AND its
    /// images, an in-flight generation for it just keeps going in the
    /// app-level engine's queue; nothing is canceled here. FAST path: roll
    /// the context back to this turn's checkpoint (O(snapshot), keeps all
    /// prior KV, image embeddings included). FALLBACK (no checkpoint: arch
    /// unsupported, disabled, or a swap-adopted transcript): re-stage the turn
    /// from the transcript and replay the whole context, re-encoding this
    /// turn's attachments through the real vision path. No-op while busy.
    pub fn regenerate(self: *Session) !void {
        if (self.busy()) return;
        const n = self.messages.items.len;
        if (n < 2) return;
        const target = &self.messages.items[n - 1];
        const um = &self.messages.items[n - 2];
        if (target.role != .assistant or um.role != .user) return;

        // Turn boundary, exactly like submit: adopt staged sampling/budget
        // changes and draw a fresh seed so the new variant never replays the
        // previous variant's RNG stream (SeedSeq is deliberately not reset).
        self.opts.sampling = self.pending_sampling;
        self.opts.max_new_tokens = self.pending_max_new_tokens;
        self.checkpoint_budget = self.pending_budget;
        self.adoptPendingSystem();
        self.pending_markers.adopt();
        self.opts.seed = self.seeds.next();

        // The prompt is unchanged (and already measured on the user message);
        // only the new take gets its own stats.
        self.fresh_user_turn = false;

        // The new (empty) variant becomes the active one and streams like a
        // normal turn.
        try target.variants.append(self.gpa, .{});
        target.cur = target.variants.items.len - 1;

        if (self.template != null) {
            // Render-driven: the empty new variant drops from the render, so the
            // next build re-renders the same prompt and reconcile rewinds to the
            // turn boundary, the fast rollback and the replay fallback collapse
            // into one path. Just stage the turn.
            self.turn_staged = true;
            self.mu.lockUncancelable(self.io);
            self.pending.clearRetainingCapacity();
            self.mu.unlock(self.io);
            try self.spawnWorker();
            return;
        }
        if (self.turnCheckpoint()) |cp| {
            // ids[0..ids_len) are byte-identical to what the boundary saw
            // (append-only within a turn; a variant switch re-derives the
            // same tokens), so truncating is enough, the worker restores the
            // snapshot on its own context-bound thread.
            std.log.info("[ckpt] regenerate (take {d}): fast rollback to boundary @tok {d}", .{
                target.variants.items.len, cp.q,
            });
            self.ids.shrinkRetainingCapacity(cp.ids_len);
            self.pending_restore = cp.q;
            self.turn_staged = false;
        } else {
            std.log.info("[ckpt] regenerate (take {d}): no checkpoint for this turn — full transcript replay", .{
                target.variants.items.len,
            });
            // Rebuild `ids` up to BEFORE this turn's user message; the worker
            // re-builds the user turn itself (buildAndPrefillTurn). The full
            // replay rewrites cache contents, so surviving snapshots (none
            // today, but branching-proof) would pair with stale rows.
            self.invalidateCheckpoints();
            try self.replayTranscript(self.messages.items[0 .. n - 2]);
            self.ctx_dirty = true;

            // Re-stage the turn payload from the transcript (what submit
            // stashed): the user text plus raw RGB derived from the attachment
            // display RGBA (a lossless round-trip of the attached pixels).
            const text = um.activeConst().text.items;
            self.turn_text = if (text.len > 0) try self.gpa.dupe(u8, text) else "";
            for (um.attachments.items) |gi| {
                const rgba = gi.rgba orelse continue;
                const px = gi.width * gi.height;
                const rgb = try self.gpa.alloc(u8, px * 3);
                errdefer self.gpa.free(rgb);
                for (0..px) |i| {
                    rgb[i * 3 + 0] = rgba[i * 4 + 0];
                    rgb[i * 3 + 1] = rgba[i * 4 + 1];
                    rgb[i * 3 + 2] = rgba[i * 4 + 2];
                }
                try self.turn_images.append(self.gpa, .{ .rgb = rgb, .width = gi.width, .height = gi.height });
            }
            self.turn_staged = true;
        }

        // Drop any stale streamed bytes so nothing bleeds into the new variant
        // (poll drains every frame while idle, so this is belt-and-suspenders).
        self.mu.lockUncancelable(self.io);
        self.pending.clearRetainingCapacity();
        self.mu.unlock(self.io);

        try self.spawnWorker();
    }

    /// Make variant `idx` of the LAST assistant message the active one (the
    /// ‹/› navigation) and re-derive `ids` to match, so the next turn
    /// continues from the DISPLAYED response. FAST path (checkpoint live):
    /// swap just this turn's assistant text in `ids` and request a rollback
    /// the next worker turn consumes, prior KV stays. FALLBACK: full
    /// transcript replay through a cleared context. No-op while generating,
    /// on a non-assistant tail, or for an out-of-range/unchanged index.
    pub fn selectVariant(self: *Session, idx: usize) void {
        if (self.busy()) return;
        if (self.messages.items.len == 0) return;
        const m = &self.messages.items[self.messages.items.len - 1];
        if (m.role != .assistant or idx >= m.variants.items.len or idx == m.cur) return;
        m.cur = idx;
        // Render-driven: nothing to splice, the next turn re-renders the
        // transcript with this variant active and reconcile rewinds to match.
        if (self.template != null) {
            self.wake();
            return;
        }
        fast: {
            const cp = self.turnCheckpoint() orelse break :fast;
            self.ids.shrinkRetainingCapacity(cp.ids_len);
            const q = cp.q; // cp points into `checkpoints`; don't hold it across appends
            const t = m.activeConst().text.items;
            if (t.len > 0) self.tok.encode(self.gpa, t, &self.ids) catch break :fast;
            chat.closeAssistant(self.gpa, &self.ids) catch break :fast;
            self.pending_restore = q;
            std.log.info("[ckpt] variant switch → take {d}/{d}: rollback to boundary @tok {d} queued for the next turn", .{
                idx + 1, m.variants.items.len, q,
            });
            self.wake();
            return;
        }
        // Fallback (no checkpoint, or the ids surgery failed mid-way): rebuild
        // ids wholesale and replay through a cleared context next turn.
        std.log.info("[ckpt] variant switch → take {d}/{d}: no checkpoint — full transcript replay next turn", .{
            idx + 1, m.variants.items.len,
        });
        self.invalidateCheckpoints();
        self.replayTranscript(self.messages.items) catch |err|
            std.log.err("variant switch: transcript replay failed: {t}", .{err});
        self.ctx_dirty = true;
        self.wake();
    }

    /// Shared tail of submit/regenerate: arm the cancel flag and start the
    /// generation worker for the already-staged turn.
    fn spawnWorker(self: *Session) !void {
        // Paused: leave the turn staged (the caller has already appended it) and
        // don't run, no prefill, no decode, until resumed. `setPaused(false)`
        // dispatches it then. This is the single gate covering every dispatch
        // site (submit, regenerate). The resume path calls spawnWorker only after
        // unpausing, so it isn't blocked here.
        if (self.pause.isPaused(self.io)) {
            self.wake(); // repaint so the queued turn shows
            return;
        }
        self.gen_err = null;
        self.suspended_midturn = false;
        // Start this turn's footer telemetry from zero, so a live reply never
        // shows the previous turn's totals before its own first token.
        self.progress.reset();
        self.mu.lockUncancelable(self.io);
        self.turn_stats = .{};
        self.primed_pub = null;
        self.stats_live = true;
        self.mu.unlock(self.io);
        self.cancel.store(false, .release);
        self.side_active = false;
        self.generating.store(true, .release);
        self.worker = std.Thread.spawn(.{}, workerMain, .{self}) catch |err| {
            self.generating.store(false, .release);
            return err;
        };
    }

    fn workerMain(self: *Session) void {
        // CUDA contexts are per-thread; the model was loaded on the main
        // thread, so bind the backend's context to this worker before any
        // device op (else cuMemcpyHtoD fails with INVALID_CONTEXT).
        self.dev.bindThread();

        const prep = self.prepareTurn() catch |err| {
            self.gen_err = err;
            std.log.err("turn setup failed: {t}", .{err});
            self.freeTurn();
            self.generating.store(false, .release);
            self.wake();
            return;
        };
        // Stopped inside the prefill (Stop, or a pause the user unloaded from):
        // there is no prompt to generate from, so end the turn exactly the way a
        // stop between decoded tokens does. A suspend keeps the turn OPEN for a
        // reload to reprefill and continue; a cancel closes it.
        if (prep != .ready) {
            if (self.turn_suspended) {
                self.suspended_midturn = true;
            } else if (prep == .stopped) {
                chat.closeAssistant(self.gpa, &self.ids) catch {};
            }
            self.freeTurn();
            self.generating.store(false, .release);
            self.wake();
            return;
        }
        // Snapshot this turn's boundary so it can be regenerated / switched
        // in O(snapshot) later. Non-fatal: without one, a later rollback just
        // takes the full-reprefill fallback. Skipped when `prepareTurn` already
        // snapshotted at the pre-generation-prompt boundary, a second one here
        // would cost another 150 MiB and be the unusable-by-next-turn position.
        if (!self.turn_ckpt_done) self.takeCheckpoint();

        var sink: TokenSink = .{
            .iface = .{ .vtable = &TokenSink.vtable, .buffer = &self.sink_buf },
            .session = self,
        };
        const t0 = std.Io.Clock.real.now(self.io).nanoseconds;
        // Detect an unload-while-paused suspend so we keep the turn OPEN below.
        var suspended = false;
        var timing: engine.Timing = .{};
        var run_opts = self.opts;
        run_opts.suspended_out = &suspended;
        run_opts.timing = &timing;
        switch (self.arch) {
            inline else => |*a| {
                const n = engine.generate(&a.model, &self.tok, self.io, self.gpa, &self.ids, run_opts, &sink.iface) catch |err| n: {
                    self.gen_err = err;
                    std.log.err("generation failed: {t}", .{err});
                    break :n 0;
                };
                // The footer's authoritative numbers for this take, replacing the
                // live `progress` counters `poll` has been showing.
                self.publishGenStats(n, timing);
                // End-of-response telemetry, mirroring the CLI's summary line,
                // routed through std.log so it lands on the same channel the GUI
                // already shows diffusion "gen:" progress on (dvui.App.logFn).
                const dt = @as(f64, @floatFromInt(std.Io.Clock.real.now(self.io).nanoseconds - t0)) / 1e9;
                const st = session.Stats.of(&a.model);
                // Residency snapshot too: layers migrated to the host grow with
                // the KV cache mid-turn (the ensureCapacity path, not the arbiter),
                // so folding it into the per-turn summary is how those gradual
                // offloads surface (context bound on this worker thread).
                const res = residency.snapshot(&a.model);
                var vbuf: [32]u8 = undefined;
                // The DECODE rate, not tokens/elapsed: the latter charges this
                // turn's forwarded prompt token and every first-touch device
                // cost to generation, and now disagrees with the rate the
                // message footer shows for the same turn.
                const tg = timing.tgRate() orelse (if (dt > 0) @as(f64, @floatFromInt(n)) / dt else 0);
                std.log.info("[llm] {d} tok, {d:.1} tok/s, ctx {d}/{d}{s}, {d}/{d} layers on host, {d} MiB free", .{
                    n,         tg,           st.tokens,    st.window, st.vramSuffix(&vbuf),
                    res.n_cpu, res.n_layers, res.free_mib,
                });
            },
        }
        if (suspended) {
            // Unload-while-paused: leave the assistant turn OPEN (no
            // closeAssistant) so the app can carry the raw `ids` and a reload can
            // reprefill + continue this exact response. freeTurn only drops the
            // staged payload (already consumed by buildTurn), not the open turn.
            self.suspended_midturn = true;
            self.freeTurn();
            self.generating.store(false, .release);
            self.wake();
            return;
        }
        // Close the assistant turn so the next turn's context is well-formed.
        chat.closeAssistant(self.gpa, &self.ids) catch {};
        self.freeTurn();
        self.generating.store(false, .release);
        self.wake();
    }

    /// Bring the device context in line with `ids`, build any staged turn, and
    /// prefill up to the turn boundary (everything but the last token, which
    /// `engine.generate` forwards). All device work on the worker's thread.
    fn prepareTurn(self: *Session) !Prep {
        // Fast rollback (regenerate / variant switch over a live checkpoint):
        // truncate + restore the boundary snapshot. The caller already
        // arranged `ids`; the checkpoint cannot have been freed since (every
        // invalidation also clears `pending_restore`), so a miss is a logic
        // error, surface it rather than limp into a corrupt context.
        if (self.pending_restore) |q| {
            self.pending_restore = null;
            const before_tok = self.ctxTokens();
            var found = false;
            var snap_bytes: usize = 0;
            for (self.checkpoints.items) |*cp| {
                if (cp.q != q) continue;
                switch (self.arch) {
                    // The @hasDecl gate only satisfies future archs without
                    // checkpoint support at comptime, takeCheckpoint never
                    // records a boundary for them, so this path can't be
                    // reached at runtime (falls to CheckpointMissing if it is).
                    inline else => |*a| if (comptime @hasDecl(@TypeOf(a.model), "restoreCheckpoint")) {
                        try a.model.restoreCheckpoint(cp.snap, cp.q);
                        snap_bytes = cp.snap.len;
                        found = true;
                    },
                }
                break;
            }
            if (!found) return error.CheckpointMissing;
            // Positions past q no longer exist (branching-proof; today q is
            // always the newest boundary, so this drops nothing).
            const n_before = self.checkpoints.items.len;
            dropCheckpointsAfter(self.gpa, &self.checkpoints, q);
            const dropped = n_before - self.checkpoints.items.len;
            std.log.info("[ckpt] rollback: ctx {d}→{d} tok ({d} discarded), restored {d:.1} MiB snapshot · {d} in cache{s}", .{
                before_tok,                 q,
                before_tok -| q,            mib(snap_bytes),
                self.checkpoints.items.len, if (dropped > 0) " (later boundaries dropped)" else "",
            });
        }
        // A fallback regenerate / variant switch rebuilt `ids` for a
        // transcript the device context no longer matches: clear the context
        // (KV, recurrent state, ring positions, resetResidency is the one
        // primitive that does this on every arch) so the prefill below
        // replays the whole rebuilt transcript.
        if (self.ctx_dirty) {
            switch (self.arch) {
                inline else => |*a| try a.model.resetResidency(self.vram_budget),
            }
            self.image_evicted = false; // offload re-armed from the baseline
            self.ctx_dirty = false;
            std.log.info("[ckpt] FULL REPLAY fallback: context cleared; this turn re-prefills the whole transcript (~{d} tok)", .{self.ids.items.len});
        }
        // Build the staged turn (image turns encode + inject inside) and
        // prefill everything but the last prompt token, so generation always
        // starts from a well-defined boundary, the position takeCheckpoint
        // records. (After a fast rollback there is nothing left to prefill.)
        // Timed as one unit so the "prefill done" line covers a turn's whole
        // prompt processing, vision encode included.
        const t0 = std.Io.Clock.real.now(self.io).nanoseconds;
        // Cleared per turn: only `buildRenderedTurn` sets it, so a turn that does
        // not rebuild (fast rollback, hand-glue path) cannot inherit the previous
        // turn's boundary and split its prefill at a stale position.
        self.turn_ckpt_q = null;
        // Prefill is where a turn spends its slow half, and on this path it is
        // ALL of it: `generate` only forwards the last token. Publishing the
        // cancel flag lets a host-resident layer's matmul unwind mid-forward
        // (`ops/cancel.zig`) instead of running the chunk out, which on a split
        // model is the difference between Stop landing now and landing in
        // seconds; `prefillBoundaryThunk` is the clean boundary underneath it.
        const cs = engine.publishCancel(self.opts);
        defer cs.end();
        self.turn_suspended = false;
        var stopped = false;
        var built = true;
        if (self.turn_staged) self.buildTurn() catch |err| {
            try self.noteStop(err); // rethrows anything that is not a stop
            stopped = true;
            built = false;
        };
        // Split the two halves: re-rendering the template and re-tokenizing the
        // whole transcript is CPU work that grows with the CONVERSATION, while
        // prefill scales with what is actually new. They look identical from the
        // UI (both sit under "Processing..."), so a turn that feels slow with a
        // short prompt is only diagnosable if they are timed apart.
        const t_built = std.Io.Clock.real.now(self.io).nanoseconds;
        // Counted from the model's cache across the prefill call, NOT as a
        // delta of `ctxTokens()` around the whole of prepareTurn. `buildTurn`'s
        // reconcile can REWIND (or clear) the context first, so the outer delta
        // saturates to 0 on exactly the turns that did the most work, which is
        // how a full 2090-token transcript replay logged as "prefill 0 tok".
        var prefilled: usize = 0;
        const total = self.ids.items.len;
        // Stage 1 (checkpoint-rewind archs only): prefill up to the boundary
        // BEFORE the generation prompt and snapshot there, so NEXT turn's
        // `reconcile` finds a checkpoint at or before its divergence point
        // instead of clearing the context. See `safeCheckpointQ`.
        self.turn_ckpt_done = false;
        if (!stopped) if (self.turn_ckpt_q) |q| {
            const c0 = self.ctxTokens();
            if (q > c0 and q + 1 < total) {
                switch (self.arch) {
                    inline else => |*a| {
                        if (total > a.model.cached() + a.model.remaining()) try a.model.ensureCapacity(total);
                        a.model.prefill(self.ids.items[c0..q]) catch |err| {
                            try self.noteStop(err);
                            stopped = true;
                        };
                        prefilled += a.model.cached() -| c0;
                    },
                }
                // Only a complete stage-1 prefill sits at `q`; a stopped one
                // would snapshot a boundary the next turn's `reconcile` cannot
                // use and would silently pay for it.
                if (!stopped) {
                    self.takeCheckpoint();
                    self.turn_ckpt_done = true;
                }
            }
        };
        // Stage 2: the rest, leaving the last token for `generate` to forward.
        if (!stopped) switch (self.arch) {
            inline else => |*a| {
                const cached = a.model.cached();
                if (total >= 2 and cached + 1 < total) {
                    if (total > cached + a.model.remaining()) try a.model.ensureCapacity(total);
                    a.model.prefill(self.ids.items[cached .. total - 1]) catch |err| {
                        try self.noteStop(err);
                        stopped = true;
                    };
                    prefilled += a.model.cached() -| cached;
                }
            },
        };
        const t_end = std.Io.Clock.real.now(self.io).nanoseconds;
        self.publishPromptStats(prefilled, @intCast(t_end - t0));
        const build_ms = @as(f64, @floatFromInt(t_built - t0)) / 1e6;
        const pre_s = @as(f64, @floatFromInt(t_end - t_built)) / 1e9;
        // Logged even when `prefilled == 0`. A cached-prefix turn still spends
        // real time here (render + tokenize), and reporting nothing is what made
        // that time look like an unexplained stall behind "Processing...".
        if (prefilled > 0 or t_end - t0 > 2 * std.time.ns_per_ms) {
            std.log.info("[llm] turn prep: build {d:.0} ms · prefill {d} tok in {d:.2}s ({d:.0} tok/s) · ctx now {d} tok{s}", .{
                build_ms,                                                         prefilled,        pre_s,
                if (pre_s > 0) @as(f64, @floatFromInt(prefilled)) / pre_s else 0, self.ctxTokens(),
                if (stopped) " · STOPPED" else "",
            });
        }
        if (!stopped) return .ready;
        return if (built) .stopped else .stopped_unbuilt;
    }

    /// What `prepareTurn` left behind.
    const Prep = enum {
        /// A prompt is in the KV, generation can start.
        ready,
        /// Stopped after the turn was built, so the assistant turn is open in
        /// `ids` and closes like any canceled reply.
        stopped,
        /// Stopped while BUILDING the turn — a canceled vision encode, which is
        /// the slowest thing a turn does before it prefills. The hand-glue path
        /// may not have opened the assistant yet, and there `ids` IS the
        /// transcript, so closing one that was never opened leaves a stray
        /// marker the model then reads.
        stopped_unbuilt,
    };

    /// Classify an error out of a prefill call. TWO stops, not one, and the
    /// difference is what the next turn pays:
    ///
    ///   `error.Stopped`   a boundary check (`prefillBoundaryThunk`) between
    ///                     chunks. Every committed token is whole, so the KV
    ///                     stands and `reconcile` resumes from `cached()`.
    ///   `error.Canceled`  `ops/cancel.zig` unwound a kernel MID-forward, which
    ///                     the published flag makes possible anywhere host
    ///                     layers compute. Half a layer's state moved and half
    ///                     did not; `cached()` cannot express that, so the
    ///                     context is discarded and the next turn replays.
    ///
    /// Anything else is a real failure and propagates.
    fn noteStop(self: *Session, err: anyerror) !void {
        if (err == error.Stopped) return;
        if (!engine.isCancelUnwind(err)) return err;
        self.ctx_dirty = true;
        self.invalidateCheckpoints();
        std.log.info("[llm] prefill canceled mid-forward: context dropped (the next turn re-prefills)", .{});
    }

    /// The context window as the footer reports it: how many rows the KV cache
    /// has COMMITTED (it starts at 4096 and grows lazily) and the session's
    /// ceiling. Two different numbers, and the gap is the point, a chat sitting
    /// at 3.9k/4k tokens is nowhere near its 128k limit, it is one token from
    /// the next growth step.
    fn ctxCaps(self: *Session) struct { cap: usize, max: usize } {
        return switch (self.arch) {
            inline else => |*a| .{
                .cap = a.model.cached() + a.model.remaining(),
                .max = if (comptime @hasDecl(@TypeOf(a.model), "capacityMax"))
                    a.model.capacityMax()
                else
                    self.opts.max_context,
            },
        };
    }

    /// Publish the turn's prompt half for the message footers (worker thread,
    /// end of `prepareTurn`). The assistant's copy carries the context BASE,
    /// `poll` adds the tokens generated since, and its generation half is
    /// overwritten with the authoritative numbers when the turn ends. The user
    /// message's copy is published only for a fresh turn (see `user_stats`).
    fn publishPromptStats(self: *Session, prefilled: usize, prefill_ns: u64) void {
        const caps = self.ctxCaps();
        const s: TurnStats = .{
            .prompt_tokens = self.turn_prompt_tokens,
            .prefill_tokens = prefilled,
            .prefill_ns = prefill_ns,
            .ctx_tokens = self.ctxTokens(),
            .ctx_cap = caps.cap,
            .ctx_max = caps.max,
        };
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        self.turn_stats = s;
        if (self.fresh_user_turn) self.user_stats = s;
        self.turn_prompt_tokens = 0;
        // Repaint now rather than at the first token: a long prompt's numbers
        // are exactly what a user staring at a stalled-looking bubble wants.
        self.wake();
    }

    /// Publish the turn's generation half once `generate` has returned (worker
    /// thread): the authoritative token count and split, replacing whatever the
    /// live `progress` counters last showed.
    fn publishGenStats(self: *Session, n: usize, t: engine.Timing) void {
        const caps = self.ctxCaps();
        const ctx = self.ctxTokens();
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        self.turn_stats.gen_tokens = n;
        self.turn_stats.decode_tokens = t.decode_tokens;
        self.turn_stats.decode_ns = t.decode_ns;
        // `t.prefill_*` is deliberately NOT folded in. `prepareTurn` prefills
        // everything but the last prompt token, so what `generate` prefills is
        // that ONE token, a decode-shaped forward, not prompt processing.
        // Folding it in would report "prefill 33 tok/s" for a regenerate whose
        // prompt was entirely cached, which describes nothing.
        self.turn_stats.ctx_tokens = ctx;
        self.turn_stats.ctx_cap = caps.cap;
        self.turn_stats.ctx_max = caps.max;
    }

    /// Longest common prefix length of two id sequences.
    fn lcpLen(a: []const u32, b: []const u32) usize {
        const n = @min(a.len, b.len);
        var i: usize = 0;
        while (i < n and a[i] == b[i]) i += 1;
        return i;
    }

    /// Render-driven turn (TODO #1): render the whole transcript through the
    /// model's chat_template (stripping prior-turn thoughts), then reconcile the
    /// committed KV with the render, rewind to the longest common prefix (which
    /// for a stripped thought is the previous turn's boundary) and leave `ids` =
    /// the rendered prompt for prepareTurn to prefill from `cached()`. Drops the
    /// trailing in-flight assistant slot (add_generation_prompt opens it).
    /// The active family's image-placeholder expansion (vocab-derived), or null
    /// for a text-only arch. Mirrors the CLI's `imageExpandFor`.
    fn imageExpand(self: *Session) ?chat_template.ImageExpand {
        return switch (self.arch.family()) {
            .qwen3, .k2_horizon => null,
            .qwen35 => chat_template.ImageExpand.chatml(&self.tok),
            .gemma3 => chat_template.ImageExpand.gemma3(&self.tok),
            .gemma4 => chat_template.ImageExpand.gemma4(&self.tok),
            .muse_glimmer => chat_template.ImageExpand.muse(&self.tok),
        };
    }

    /// One encoded image, arch-independent (embeds gpa-owned, freed by caller).
    const EncImg = struct { embeds: []f32, grid_w: usize, grid_h: usize };

    /// Encode this turn's raw images on the active vision tower (device-side),
    /// appending {embeds,grid} to `out`. embeds are duped so a per-arch Encoded
    /// can be released immediately.
    fn encodeCurrentImages(self: *Session, out: *std.ArrayList(EncImg)) !void {
        switch (self.arch) {
            inline else => |*a| for (self.turn_images.items) |im| try out.append(self.gpa, try self.encodeImage(a, im)),
        }
    }

    /// A gemma4 bundle's vision budget and its tower, which the mmproj's projector type
    /// names: "gemma4v" the full SigLIP tower (31B), else the shallow embedder (12B).
    /// The budget sizes the LLM's image block (its activation rows and local ring
    /// slack) and is fixed at load, which makes it a reload-triggering setting.
    fn loadGemma4Vision(self: *Session, arena: std.mem.Allocator, a: anytype) !void {
        if (self.vision_budget_tokens != 0) a.lm.cfg.image_budget = self.vision_budget_tokens;
        const mg = if (self.mmproj_gguf) |*m| m else return;
        const pt = mg.getStr("clip.vision.projector_type") orelse return error.UnknownModelConfig;
        if (std.mem.eql(u8, pt, "gemma4v")) {
            var v = try gemma4v_vit.Vit.load(arena, mg);
            if (self.vision_budget_tokens != 0) v.cfg.max_tokens = self.vision_budget_tokens;
            a.vit = .{ .v = v };
        } else {
            a.vit = .{ .uv = try gemma4_vit.Vit.load(arena, mg) };
        }
    }

    /// One image through the bundle's tower on the device it was built on.
    fn encodeImage(self: *Session, a: anytype, im: anytype) !EncImg {
        const B = @TypeOf(a.*);
        switch (comptime B.family) {
            .qwen3, .k2_horizon => unreachable, // text-only: hasVit() is always false
            .qwen35 => {
                var e = switch (comptime B.backend) {
                    .cuda => try vit35_cuda.encode(&a.vit.?, self.dev.cuda, self.gpa, im.rgb, im.width, im.height),
                    .vulkan => try vit35_gpu.encode(&a.vit.?, self.dev.vulkan, self.gpa, im.rgb, im.width, im.height),
                };
                defer e.deinit(self.gpa);
                return .{ .embeds = try self.gpa.dupe(f32, e.embeds), .grid_w = e.grid_w, .grid_h = e.grid_h };
            },
            .gemma3 => {
                var e = switch (comptime B.backend) {
                    .cuda => try gemma_vit_cuda.encode(&a.vit.?, self.dev.cuda, self.io, self.gpa, im.rgb, im.width, im.height),
                    .vulkan => blk: {
                        var dev = try gemma_vit_gpu.VitGpu.load(self.gpa, &a.vit.?);
                        defer dev.deinit();
                        break :blk try dev.encode(self.dev.vulkan, self.io, self.gpa, im.rgb, im.width, im.height);
                    },
                };
                defer e.deinit(self.gpa);
                return .{ .embeds = try self.gpa.dupe(f32, e.embeds), .grid_w = e.grid_w, .grid_h = e.grid_h };
            },
            // The gemma4 encoders return an owned embeds slice.
            .gemma4 => switch (a.vit.?) {
                .uv => |*uv| {
                    const r = switch (comptime B.backend) {
                        .cuda => try gemma4_vit_cuda.encode(uv, self.dev.cuda, self.io, self.gpa, im.rgb, im.width, im.height),
                        .vulkan => try gemma4_vit_gpu.encode(uv, self.dev.vulkan, self.io, self.gpa, im.rgb, im.width, im.height),
                    };
                    return .{ .embeds = r.embeds, .grid_w = r.grid_w, .grid_h = r.grid_h };
                },
                // The budget was applied to v.cfg.max_tokens at load (reload-gated).
                .v => |*v| {
                    const r = switch (comptime B.backend) {
                        .cuda => try gemma4v_vit_cuda.encode(v, self.dev.cuda, self.io, self.gpa, im.rgb, im.width, im.height),
                        .vulkan => try gemma4v_vit_gpu.encode(v, self.dev.vulkan, self.io, self.gpa, im.rgb, im.width, im.height),
                    };
                    return .{ .embeds = r.embeds, .grid_w = r.grid_w, .grid_h = r.grid_h };
                },
            },
            .muse_glimmer => {
                const r = switch (comptime B.backend) {
                    .cuda => try muse_glimmer_vit_cuda.encode(&a.vit.?, self.dev.cuda, self.gpa, im.rgb, im.width, im.height),
                    .vulkan => try muse_glimmer_vit_gpu.encode(&a.vit.?, self.dev.vulkan, self.gpa, im.rgb, im.width, im.height),
                };
                return .{ .embeds = r.embeds, .grid_w = r.grid_w, .grid_h = r.grid_h };
            },
        }
    }

    fn buildRenderedTurn(self: *Session) !void {
        // Encode this turn's attached images (fresh submit only; a regenerate
        // re-stages none, its image sits before the rollback boundary and is
        // preserved in the KV). Image turns must run on the GPU (M-RoPE), so
        // promote any CPU-offloaded layers back first.
        var cur_embeds: std.ArrayList(EncImg) = .empty;
        defer {
            for (cur_embeds.items) |e| self.gpa.free(e.embeds);
            cur_embeds.deinit(self.gpa);
        }
        const n = self.messages.items.len;
        const completed = if (n > 0 and self.messages.items[n - 1].role == .assistant) n - 1 else n;
        if (self.turn_images.items.len > 0 and self.hasVit()) {
            // A vision turn is the worst case for host-resident layers: the whole
            // image block goes through prefill, where a CPU layer costs a batched
            // forward rather than one row. `promoteLayers` reaches the arbiter
            // itself when the card is full (`residency.promoteBack`), so an idle
            // image model's cache is no longer an immovable reservation. Report
            // what is left on the host: a partial promote here is the difference
            // between seconds and minutes, and it used to be silent.
            switch (self.arch) {
                inline else => |*a| {
                    _ = a.model.promoteLayers(std.math.maxInt(u64)) catch |err|
                        std.log.warn("promote for image turn failed: {t}", .{err});
                    const s = residency.snapshot(&a.model);
                    if (s.n_cpu != 0)
                        std.log.warn("[vram] image turn starting with {d}/{d} layers on the HOST — prefill will run them on the CPU ({d} MiB free)", .{
                            s.n_cpu, s.n_layers, s.free_mib,
                        });
                },
            }
            try self.encodeCurrentImages(&cur_embeds);
            // Record the grids on the current user message so later turns
            // reproduce the same pad-row block (KV reconcile preserves it).
            if (completed > 0) {
                const cu = &self.messages.items[completed - 1];
                if (cu.role == .user) {
                    cu.image_grids.clearRetainingCapacity();
                    for (cur_embeds.items) |e| try cu.image_grids.append(self.gpa, .{ .grid_w = e.grid_w, .grid_h = e.grid_h });
                }
            }
        }

        // Build the message list (a scratch arena owns the multimodal parts).
        var scratch = std.heap.ArenaAllocator.init(self.gpa);
        defer scratch.deinit();
        const sa = scratch.allocator();
        var msgs: std.ArrayList(chat_template.Message) = .empty;
        if (self.system.text.len > 0) try msgs.append(sa, .{ .role = .system, .content = self.system.text });
        var grids: std.ArrayList(chat_template.Grid) = .empty;
        for (self.messages.items[0..completed]) |*m| {
            if (m.role == .user and m.image_grids.items.len > 0) {
                // Multimodal user turn: images first, then the text (matches the
                // old glue's segment order).
                var parts: std.ArrayList(chat_template.Part) = .empty;
                for (m.image_grids.items) |gr| {
                    try parts.append(sa, .{ .image = gr });
                    try grids.append(sa, gr);
                }
                if (m.activeConst().text.items.len > 0)
                    try parts.append(sa, .{ .text = m.activeConst().text.items });
                try msgs.append(sa, .{ .role = .user, .parts = parts.items });
            } else if (m.role == .user) {
                try msgs.append(sa, .{ .role = .user, .content = m.activeConst().text.items });
            } else {
                const p = m.activeConst().replayParts(liveOwns);
                var amsg: chat_template.Message = .{ .role = .assistant, .content = p.content, .reasoning_content = p.reasoning };
                if (p.tool) |tb| {
                    var calls: std.ArrayList(toolcall.Call) = .empty;
                    var bad: usize = 0;
                    toolcall.parseAll(sa, tb, &calls, &bad) catch {};
                    if (calls.items.len > 0) {
                        const arr = try sa.alloc(chat_template.ToolCall, calls.items.len);
                        for (calls.items, 0..) |c, i| arr[i] = .{ .name = c.name, .arguments_json = c.arguments_json };
                        amsg.tool_calls = arr;
                    }
                }
                try msgs.append(sa, amsg);
            }
        }

        var desired: std.ArrayList(u32) = .empty;
        defer desired.deinit(self.gpa);
        var image_rows: std.ArrayList(usize) = .empty;
        defer image_rows.deinit(self.gpa);
        const current_date = try chat_template.currentDate(self.gpa, self.io);
        defer self.gpa.free(current_date);
        const ropts: chat_template.RenderOpts = .{
            .messages = msgs.items,
            .bos_token = self.bos_str,
            .eos_token = self.eos_str,
            .enable_thinking = chat.enable_thinking,
            .reasoning_effort = chat.templateReasoningEffort(),
            .current_date = current_date,
            .add_generation_prompt = true,
            .tools = imageTools(self.images_enabled),
        };
        const exp = self.imageExpand();
        if (exp != null and grids.items.len > 0)
            try self.template.?.renderIdsMM(&self.tok, self.gpa, ropts, exp.?, grids.items, &desired, &image_rows)
        else
            try self.template.?.renderIds(&self.tok, self.gpa, ropts, &desired);
        try chat.appendGenerationSuffixFor(&self.tok, self.gpa, chat.enable_thinking, &desired);

        // Every image this turn needs a placeholder the expansion recognised, or its
        // embeds would have no rows to land in.
        if (image_rows.items.len < cur_embeds.items.len) {
            std.log.err("the chat template placed {d} image(s) for {d} attached; this model's image markers are not recognised", .{ image_rows.items.len, cur_embeds.items.len });
            return error.ImagePlaceholderMissing;
        }

        // What this turn's user message costs the prompt, for its footer.
        self.turn_prompt_tokens = self.measureTurnPrompt(ropts, msgs.items, exp, grids.items, desired.items.len);

        if (content_dumps and getenv("TP_DUMP_CTX") != null) {
            const dbg = self.tok.decodeAlloc(self.gpa, desired.items) catch "";
            defer if (dbg.len > 0) self.gpa.free(dbg);
            std.log.info("[tmpl] rendered prompt ({d} tok):\n{s}\n[tmpl] end", .{ desired.items.len, dbg });
        }
        // Does this render leave the reasoning block OPEN? A model's own template
        // primes `...assistant\n<think>\n` when thinking is on (and the CLOSED
        // `<think>\n\n</think>` when it is off), so the answer differs per template
        // AND per setting, hence measured from the render, never assumed. Only the
        // tail is scanned so an earlier turn quoting `</think>` cannot decide it.
        self.recordThoughtPrimed(desired.items);
        self.turn_ckpt_q = self.safeCheckpointQ(ropts, desired.items.len);
        switch (self.arch) {
            inline else => |*a| try self.reconcile(&a.model, desired.items),
        }
        self.ids.clearRetainingCapacity();
        try self.ids.appendSlice(self.gpa, desired.items);

        // With images this turn, do the injected prefill here (splice ViT embeds
        // at the current turn's rows) so prepareTurn's plain prefill no-ops;
        // text turns leave prefill to prepareTurn.
        if (cur_embeds.items.len > 0) {
            switch (self.arch) {
                inline else => |*a| {
                    // Only vision archs reach here (cur_embeds is empty for the
                    // text-only qwen3, whose stepper has no prefillImage).
                    if (comptime @hasDecl(@TypeOf(a.model), "prefillImage")) {
                        const total = self.ids.items.len;
                        if (total > a.model.cached() + a.model.remaining())
                            try a.model.ensureCapacity(total);
                        const to = total - 1;
                        const cached = a.model.cached();
                        if (to > cached) {
                            const cur_rows = image_rows.items[image_rows.items.len - cur_embeds.items.len ..];
                            try prefillTailGui(&a.model, self.ids.items, cached, to, cur_rows, cur_embeds.items);
                        }
                    } else unreachable;
                },
            }
        }
    }

    /// How many prompt tokens this turn's user message contributes: render the
    /// same transcript with that message EMPTIED (no text, no image parts) and
    /// diff against the full render's `full_len`. So it counts the message's own
    /// content, its text and its image pad rows, but not the per-turn wrapper
    /// the template pays for any message at all.
    ///
    /// A second render rather than arithmetic on the first, because the template
    /// is opaque: it owns the image-placeholder expansion and any
    /// content-dependent branch. Subtracting "the previous prompt's length"
    /// instead would be wrong by the previous reply's thought, which this turn's
    /// render strips.
    ///
    /// Emptied, not removed, and that is not a stylistic choice: a real
    /// chat template can REFUSE to render a transcript with the last user turn
    /// dropped. Qwen3.5's raises `No user query found in messages`, so on the
    /// first turn, where removing it leaves only the system message, the obvious
    /// version of this measurement fails on exactly the turn a user is most
    /// likely to be looking at. Emptying keeps the message list legal on every
    /// turn and keeps ONE definition for all of them.
    ///
    /// Cost is a render + tokenize with no forward pass, small next to the
    /// prefill it labels, and it is skipped for a regenerate, whose prompt is
    /// already measured. Returns 0 (the footer omits the figure) if anything
    /// fails: a measurement must never be able to kill the turn it measures.
    fn measureTurnPrompt(
        self: *Session,
        ropts: chat_template.RenderOpts,
        msgs: []const chat_template.Message,
        exp: ?chat_template.ImageExpand,
        grids: []const chat_template.Grid,
        full_len: usize,
    ) usize {
        if (!self.fresh_user_turn) return 0;
        if (msgs.len < 2 or msgs[msgs.len - 1].role != .user) return 0;
        // Grids are collected in message order, so this turn's are the tail,
        // and they leave with the message they belong to.
        const n = self.messages.items.len;
        const cur = if (n >= 2 and self.messages.items[n - 2].role == .user)
            self.messages.items[n - 2].image_grids.items.len
        else
            0;
        if (cur > grids.len) return 0;
        const base_grids = grids[0 .. grids.len - cur];

        const stripped = self.gpa.dupe(chat_template.Message, msgs) catch return 0;
        defer self.gpa.free(stripped);
        stripped[stripped.len - 1] = .{ .role = .user, .content = "" };

        var base: std.ArrayList(u32) = .empty;
        defer base.deinit(self.gpa);
        var rows: std.ArrayList(usize) = .empty;
        defer rows.deinit(self.gpa);
        var bopts = ropts;
        bopts.messages = stripped;
        if (exp != null and base_grids.len > 0)
            self.template.?.renderIdsMM(&self.tok, self.gpa, bopts, exp.?, base_grids, &base, &rows) catch |err| {
                std.log.warn("[stats] empty-turn render failed ({t}); this message's size is unavailable", .{err});
                return 0;
            }
        else
            self.template.?.renderIds(&self.tok, self.gpa, bopts, &base) catch |err| {
                std.log.warn("[stats] empty-turn render failed ({t}); this message's size is unavailable", .{err});
                return 0;
            };
        chat.appendGenerationSuffixFor(&self.tok, self.gpa, bopts.enable_thinking, &base) catch {};
        return full_len -| base.items.len;
    }

    /// Prefill `ids[from..to)`, splicing each current-turn image's embeds in at
    /// its row via `prefillImage` (mirrors the CLI's `prefillTail`). Rows not in
    /// `cur_rows` prefill as their plain pad tokens.
    fn prefillTailGui(model: anytype, ids: []const u32, from: usize, to: usize, cur_rows: []const usize, cur_embeds: []const EncImg) !void {
        var cur = from;
        for (cur_rows, cur_embeds) |row, e| {
            if (row < from or row >= to) continue;
            if (row > cur) try model.prefill(ids[cur..row]);
            try model.prefillImage(e.embeds, e.grid_w, e.grid_h);
            cur = row + e.grid_w * e.grid_h;
        }
        if (to > cur) try model.prefill(ids[cur..to]);
    }

    /// Rewind the model's committed KV so it holds only the longest prefix it
    /// shares with `desired`, so prepareTurn re-prefills exactly the tail that
    /// changed (a stripped thought -> just the prior answer + this turn). Uses
    /// `truncate` (append-only attention) for an exact rewind, else the nearest
    /// turn-boundary checkpoint ≤ d (SWA/recurrent), else a full reset.
    fn reconcile(self: *Session, model: anytype, desired: []const u32) !void {
        const M = @TypeOf(model.*);
        const cached = model.cached();
        // Compare against the COMMITTED prefix only (ids may hold uncommitted
        // trailing tokens from a prior closeAssistant). Clamp to desired.len-1 so
        // ≥1 prompt token stays uncommitted for generate to forward (the caller
        // prefills all-but-last), matters when `desired` is a prefix of what's
        // committed (regenerate: same prompt, drop the old reply).
        const lcp = lcpLen(self.ids.items[0..@min(cached, self.ids.items.len)], desired);
        const d = @min(lcp, desired.len -| 1);
        if (d == cached) return; // pure prefix-extension: nothing to rewind
        if (comptime @hasDecl(M, "truncate")) {
            model.truncate(d);
            dropCheckpointsAfter(self.gpa, &self.checkpoints, d);
            return;
        }
        var best_q: ?usize = null;
        var best_snap: []const u8 = &.{};
        for (self.checkpoints.items) |*cp| {
            if (cp.q <= d and (best_q == null or cp.q > best_q.?)) {
                best_q = cp.q;
                best_snap = cp.snap;
            }
        }
        if (best_q) |q| {
            if (comptime @hasDecl(M, "restoreCheckpoint")) {
                try model.restoreCheckpoint(best_snap, q);
                dropCheckpointsAfter(self.gpa, &self.checkpoints, q);
                return;
            }
        }
        // No usable checkpoint: clear the context; prepareTurn reprefills whole.
        try model.resetResidency(self.vram_budget);
        self.invalidateCheckpoints();
    }

    /// Where this turn's checkpoint must be taken: the position just BEFORE the
    /// template's generation prompt, or null to keep the old behaviour.
    ///
    /// The obvious boundary, `cached()` after prefill, is a few tokens TOO LATE and
    /// silently costs a full transcript replay on every turn of a hybrid model. Next
    /// turn re-renders the history with this turn's reply in place of the generation
    /// prompt (and, with reasoning on, the thought stripped), so `reconcile`'s
    /// divergence point `d` lands where the generation prompt began. A snapshot at
    /// `cached()` sits PAST that, fails `cp.q <= d`, and drops `reconcile` through to
    /// `resetResidency`: measured as 2090 then 2644 tokens re-prefilled on turns 2 and
    /// 3 of a 27B model, 4.6 s and 5.7 s.
    ///
    /// Only for archs that cannot `truncate` (recurrent/SWA: qwen35, gemma3,
    /// gemma4). qwen3 and any other append-only-attention arch is left
    /// completely alone, `reconcile` rewinds those exactly with `truncate`,
    /// needs no checkpoint to do it, and must not start paying for a split
    /// prefill or an extra render to fix a problem it does not have.
    ///
    /// Getting the estimate wrong degrades gracefully in BOTH directions: too
    /// small and the checkpoint is unusable (today's behaviour, a full replay),
    /// too large and we simply re-prefill a few more tokens than necessary.
    fn safeCheckpointQ(self: *Session, ropts: chat_template.RenderOpts, full_len: usize) ?usize {
        const needs = switch (self.arch) {
            inline else => |*a| !@hasDecl(@TypeOf(a.model), "truncate"),
        };
        if (!needs) return null;
        if (self.gen_prompt_tokens == null or self.gen_prompt_think != ropts.enable_thinking) {
            var hist: std.ArrayList(u32) = .empty;
            defer hist.deinit(self.gpa);
            var hopts = ropts;
            hopts.add_generation_prompt = false;
            self.template.?.renderIds(&self.tok, self.gpa, hopts, &hist) catch |err| {
                std.log.warn("[ckpt] generation-prompt measure failed ({t}); turn boundaries stay at cached()", .{err});
                return null;
            };
            if (hist.items.len >= full_len) return null; // no suffix to skip
            self.gen_prompt_tokens = full_len - hist.items.len;
            self.gen_prompt_think = ropts.enable_thinking;
            std.log.info("[ckpt] template generation prompt is {d} tok; turn boundaries land before it", .{self.gen_prompt_tokens.?});
        }
        const g = self.gen_prompt_tokens.?;
        if (g >= full_len) return null;
        return full_len - g;
    }

    /// Build this turn's tokens. Text-only turns just append (prepareTurn
    /// prefills); image turns encode each image (the arch's vision tower on
    /// CUDA), build the interleaved vision token layout, and inject the
    /// embeddings at their pad rows, mirroring `llm_main.imageTurn`.
    fn buildTurn(self: *Session) !void {
        if (self.template != null) {
            // Render-driven path, handles text AND image turns (encodes this
            // turn's images, expands the template's image placeholders to the
            // real pad-row block, and splices embeds in during prefill). It
            // measures its own prompt contribution (the render is wholesale).
            try self.buildRenderedTurn();
            return;
        }
        // Hand-glue paths APPEND this turn to `ids`, so the growth is exactly
        // what the user message contributed (wrapper and image rows included).
        const ids_before = self.ids.items.len;
        defer self.turn_prompt_tokens = self.ids.items.len -| ids_before;
        if (self.turn_images.items.len > 0 and self.hasVit()) {
            // Legacy hand-glue image path (no embedded template). Image tokens
            // must run on the GPU (host path uses scalar RoPE, wrong for M-RoPE);
            // promote CPU-offloaded layers back first.
            switch (self.arch) {
                inline else => |*a| _ = a.model.promoteLayers(std.math.maxInt(u64)) catch |err|
                    std.log.warn("promote for image turn failed: {t}", .{err}),
            }
            switch (self.arch) {
                inline else => |*a| try self.imageTurn(a),
            }
        } else {
            try chat.appendUser(&self.tok, self.gpa, self.turn_text, &self.ids);
            try chat.openAssistant(&self.tok, self.gpa, &self.ids);
            if (content_dumps and getenv("TP_DUMP_CTX") != null) {
                const dbg = self.tok.decodeAlloc(self.gpa, self.ids.items) catch "";
                defer if (dbg.len > 0) self.gpa.free(dbg);
                std.log.info("[chat] prompt ({d} tok):\n{s}\n[chat] end", .{ self.ids.items.len, dbg });
            }
            self.recordThoughtPrimed(self.ids.items);
        }
    }

    /// Encode this turn's images on the arch's vision tower, build the
    /// interleaved segment layout (family-aware), and inject each image's
    /// embeddings at its placeholder rows. `a` is the active arch bundle.
    fn imageTurn(self: *Session, a: anytype) !void {
        switch (comptime @TypeOf(a.*).family) {
            .qwen3, .k2_horizon => unreachable, // text-only: hasVit() is always false
            .qwen35, .gemma3, .gemma4, .muse_glimmer => {},
        }
        var encs: std.ArrayList(EncImg) = .empty;
        defer {
            for (encs.items) |e| self.gpa.free(e.embeds);
            encs.deinit(self.gpa);
        }
        var segs: std.ArrayList(chat.Segment) = .empty;
        defer segs.deinit(self.gpa);
        for (self.turn_images.items) |im| {
            const enc = try self.encodeImage(a, im);
            errdefer self.gpa.free(enc.embeds);
            try encs.append(self.gpa, enc);
            try segs.append(self.gpa, .{ .image = .{ .grid_w = enc.grid_w, .grid_h = enc.grid_h } });
        }
        if (self.turn_text.len > 0) try segs.append(self.gpa, .{ .text = self.turn_text });
        try session.prefillImageTurn(&a.model, &self.tok, self.gpa, &self.ids, segs.items, encs.items);
    }

    fn freeTurn(self: *Session) void {
        if (self.turn_text.len > 0) self.gpa.free(self.turn_text);
        self.turn_text = "";
        for (self.turn_images.items) |im| self.gpa.free(im.rgb);
        self.turn_images.clearRetainingCapacity();
        self.turn_staged = false;
    }

    /// Snapshot the current turn boundary (worker thread, right after
    /// prepareTurn) so this turn can be rolled back in O(snapshot) instead of
    /// a full re-prefill. All three GUI archs support checkpoints (qwen35:
    /// recurrent conv/ssm state; gemma3/gemma4: the SWA rings), the @hasDecl
    /// gate future-proofs new archs. Skipped when this boundary already has
    /// one (a fast regenerate lands on the same q). The NEWEST checkpoint is
    /// always kept whatever the budget, the last turn must stay instantly
    /// regenerable; the budget bounds how many OLDER boundaries survive as
    /// future branch points. `cur_turn_q` records whether the CURRENT turn is
    /// fast-rollback-capable.
    fn takeCheckpoint(self: *Session) void {
        switch (self.arch) {
            inline else => |*a| {
                if (comptime !@hasDecl(@TypeOf(a.model), "checkpoint")) {
                    std.log.debug("[ckpt] arch has no checkpoint support; a regenerate will re-prefill", .{});
                    self.cur_turn_q = null;
                    return;
                }
                const q = a.model.cached();
                if (self.findCheckpointQ(q)) {
                    self.cur_turn_q = q; // fast regenerate re-landed on this boundary
                    std.log.debug("[ckpt] boundary @tok {d} already checkpointed (regenerate)", .{q});
                    return;
                }
                self.cur_turn_q = null;
                const t_ck = std.Io.Clock.real.now(self.io).nanoseconds;
                const snap = self.gpa.alloc(u8, a.model.checkpointBytes()) catch return;
                a.model.checkpoint(snap) catch |err| {
                    std.log.warn("[ckpt] turn checkpoint failed ({t}); a rollback will re-prefill", .{err});
                    self.gpa.free(snap);
                    return;
                };
                self.checkpoints.append(self.gpa, .{ .q = q, .ids_len = self.ids.items.len, .snap = snap }) catch {
                    self.gpa.free(snap);
                    return;
                };
                // Eviction only ever drops OLDER boundaries (the newest, this
                // one, is always kept, whatever the budget), so the current
                // turn is now fast-rollback-capable unconditionally.
                const n_before = self.checkpoints.items.len;
                evictCheckpointsToBudget(self.gpa, &self.checkpoints, self.checkpoint_budget);
                const evicted = n_before - self.checkpoints.items.len;
                if (evicted > 0) {
                    std.log.info("[ckpt] evicted {d} oldest checkpoint(s) to fit the {d} MiB budget", .{
                        evicted, self.checkpoint_budget >> 20,
                    });
                }
                self.cur_turn_q = q;
                // Timed: this is a device->host copy of the whole recurrent
                // state (~157 MiB on Bonsai-27B, 48 DeltaNet layers x 3.1 MiB of
                // ssm state) plus a host allocation of the same size, and it runs
                // on EVERY turn between prefill and the first token. It is inside
                // the "Processing..." window but is not prefill, so without this
                // number it is invisible.
                std.log.info("[ckpt] saved turn boundary @tok {d} ({d:.1} MiB in {d:.0} ms) · {d} in cache, {d:.1}/{d} MiB used", .{
                    q,                                                                                mib(snap.len),
                    @as(f64, @floatFromInt(std.Io.Clock.real.now(self.io).nanoseconds - t_ck)) / 1e6, self.checkpoints.items.len,
                    mib(checkpointsBytes(self.checkpoints.items)),                                    self.checkpoint_budget >> 20,
                });
            },
        }
    }

    fn findCheckpointQ(self: *const Session, q: usize) bool {
        for (self.checkpoints.items) |*cp| {
            if (cp.q == q) return true;
        }
        return false;
    }

    /// UI-thread, once per frame: move streamed bytes into the live assistant
    /// message and reap a finished worker. Tool-call scanning and diffusion
    /// pumping are driven by the app (the engine is app-level).
    pub fn poll(self: *Session) void {
        self.mu.lockUncancelable(self.io);
        if (self.pending.items.len > 0 and self.messages.items.len > 0) {
            const last = &self.messages.items[self.messages.items.len - 1];
            last.active().text.appendSlice(self.gpa, self.pending.items) catch {};
            self.pending.clearRetainingCapacity();
        }
        // Take this frame's footer telemetry (see `TurnStats`). `busy` is read
        // under the same lock as the publication it pairs with: the worker's
        // final publish lands BEFORE it clears `generating`, so a frame that
        // sees the turn finished also sees its authoritative numbers.
        const live = self.stats_live;
        const base = self.turn_stats;
        const user = self.user_stats;
        self.user_stats = null;
        const primed = self.primed_pub;
        self.primed_pub = null;
        const generating = self.busy();
        if (live and !generating) self.stats_live = false;
        self.mu.unlock(self.io);

        if (primed) |p| self.stampVariant(p);
        if (user) |u| self.applyUserStats(u);
        if (live) self.applyTurnStats(base, generating);

        if (self.worker) |t| {
            if (!self.busy()) {
                t.join();
                self.worker = null;
            }
        }
    }

    /// Fold the prompt half into the user message this turn was built from,
    /// the one before the in-flight assistant slot. UI thread (`poll`), which
    /// is the only thread allowed to touch `messages`.
    fn applyUserStats(self: *Session, s: TurnStats) void {
        const n = self.messages.items.len;
        if (n < 2) return;
        const um = &self.messages.items[n - 2];
        if (um.role != .user) return;
        um.active().stats = s;
    }

    /// Fold the turn's stats into the streaming (or just-finished) assistant
    /// variant. While `generating`, the generation half comes from the engine's
    /// live counters instead of the published (still empty) one. UI thread.
    fn applyTurnStats(self: *Session, base: TurnStats, generating: bool) void {
        if (self.messages.items.len == 0) return;
        const last = &self.messages.items[self.messages.items.len - 1];
        if (last.role != .assistant) return;
        var s = base;
        if (generating) {
            const p = self.progress.snapshot();
            s.gen_tokens = p.emitted;
            s.decode_tokens = p.timing.decode_tokens;
            s.decode_ns = p.timing.decode_ns;
            // `base.ctx_tokens` is the context at generation start (the last
            // prompt token is still uncommitted, `generate` forwards it), so
            // this trails the truth by one token until the final publish.
            s.ctx_tokens = base.ctx_tokens + p.emitted;
        }
        // The committed capacity grows DURING a long reply (ensureCapacity), and
        // the value published at prefill time is the one before that growth,
        // clamp so the readout can never show more tokens than cap.
        s.ctx_cap = @max(s.ctx_cap, s.ctx_tokens);
        last.active().stats = s;
    }

    /// Once a turn completes, scan the last assistant message's ACTIVE variant
    /// (once) for `<image>` tool calls and append each to `out`. Nothing is
    /// queued here: the client places these like any other render, so one the
    /// model asked for can run on whichever host is free. Called by the host
    /// after `poll`.
    pub fn scanNewImages(self: *Session, gpa: std.mem.Allocator, defaults: CallDefaults, out: *std.ArrayList(ImageCall)) void {
        if (self.busy() or self.messages.items.len == 0) return;
        const mi = self.messages.items.len - 1;
        const last = &self.messages.items[mi];
        if (last.role != .assistant) return;
        const v = last.active();
        if (!v.reply_dumped) {
            v.reply_dumped = true;
            dumpReply(v);
        }
        if (!self.images_enabled or v.images_scanned) return;
        v.images_scanned = true;
        parseImageCalls(gpa, v, mi, last.cur, defaults, out) catch |err| std.log.err("scan image calls: {t}", .{err});
    }

    /// Parse the last reply's tool calls again, whether or not they were
    /// reported before. A client that was not listening the first time has to
    /// be told what it missed; placing one twice is prevented by the client,
    /// which knows which calls it has already taken.
    pub fn rescanImages(self: *Session, gpa: std.mem.Allocator, defaults: CallDefaults, out: *std.ArrayList(ImageCall)) void {
        if (self.busy() or !self.images_enabled or self.messages.items.len == 0) return;
        const mi = self.messages.items.len - 1;
        const last = &self.messages.items[mi];
        if (last.role != .assistant) return;
        parseImageCalls(gpa, last.active(), mi, last.cur, defaults, out) catch |err| {
            std.log.err("rescan image calls: {t}", .{err});
        };
    }

    /// TP_DUMP_REPLY: print a finished variant's RAW text once, markers and all,
    /// before the display splits the reasoning block out. The only way to tell a
    /// model that never opened a thought from one whose thought the split missed,
    /// since both render as a bare answer. Pairs with TP_DUMP_CTX, which shows
    /// the prompt the text was generated from.
    fn dumpReply(v: *const Variant) void {
        if (!content_dumps or getenv("TP_DUMP_REPLY") == null) return;
        std.log.info("[reply] {d} bytes, thought_len={d}, thought_primed={}, raw:\n{s}\n[reply] end", .{
            v.text.items.len, thoughtLen(v), v.thought_primed, v.text.items,
        });
    }

    /// Characters of reasoning in a finished variant. Goes through
    /// `toolcall.splitThought` so it honors `thought_primed`: on a primed render
    /// the text starts INSIDE the block and never emits the open marker, which a
    /// hand-rolled open/close scan reports as "no reasoning".
    pub fn thoughtLen(v: *const Variant) usize {
        const s2 = toolcall.splitThought(v.text.items, Variant.markersFor(v), v.thought_primed);
        return if (s2.think) |t| std.mem.trim(u8, t, " \t\r\n").len else 0;
    }

    /// Publish whether `prompt` ends inside an open reasoning block, so the
    /// display and the tool-call scanner know the generated text starts *inside*
    /// the thought (see `toolcall.splitThought`). Worker thread; `poll` stamps it.
    ///
    /// Only the last few tokens are decoded: the generation prompt's block marker
    /// sits at the very end, and scanning the whole transcript would let an earlier
    /// turn that quoted `</think>` flip the answer.
    fn recordThoughtPrimed(self: *Session, prompt: []const u32) void {
        const tail_n = @min(prompt.len, 16);
        const tail = self.tok.decodeAlloc(self.gpa, prompt[prompt.len - tail_n ..]) catch return;
        defer self.gpa.free(tail);
        const primed = toolcall.endsInsideThought(tail, liveReasoning());
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        self.primed_pub = primed;
    }

    fn liveReasoning() ?toolcall.Reasoning {
        const r = chat.reasoning() orelse return null;
        return .{ .open = r.open, .close = r.close };
    }

    /// Stamp what produced the in-flight assistant variant: whether its text
    /// starts inside the thought, the markers, the model and the system prompt.
    /// A stored turn has to be splittable without the model, and a reopened one
    /// says what it was asked under. UI thread.
    fn stampVariant(self: *Session, primed: bool) void {
        const n = self.messages.items.len;
        if (n == 0 or self.messages.items[n - 1].role != .assistant) return;
        const v = self.messages.items[n - 1].active();
        if (v.reason_open.len == 0) if (liveReasoning()) |r| {
            if (self.gpa.dupe(u8, r.open)) |o| {
                if (self.gpa.dupe(u8, r.close)) |c| {
                    v.reason_open = o;
                    v.reason_close = c;
                } else |_| self.gpa.free(o);
            } else |_| {}
        };
        if (v.gen_model.len == 0 and self.model_name.len > 0) {
            v.gen_model = self.gpa.dupe(u8, self.model_name) catch "";
        }
        if (v.gen_system == null) v.gen_system = self.gpa.dupe(u8, self.system.base) catch null;
        v.thought_primed = primed;
    }
};

/// Write each queued note into the transcript as its own synthetic user
/// message, ahead of the turn being submitted, so the model reads it as a note
/// instead of having it glued onto what the user typed. Frees each note; a
/// failure part way leaves the rest of them queued and intact.
fn flushNotes(gpa: std.mem.Allocator, msgs: *std.ArrayList(Message), notes: *std.ArrayList([]u8)) !void {
    while (notes.items.len > 0) {
        const n = notes.orderedRemove(0);
        defer gpa.free(n);
        var nm = try Message.init(gpa, .user);
        errdefer nm.deinit(gpa);
        nm.synthetic = true;
        try nm.active().text.appendSlice(gpa, n);
        try msgs.append(gpa, nm);
    }
}

/// The size a tool call renders at when its tag does not say. The host fills it
/// from the settings, because a chat host may hold no image engine at all and
/// must still report the call.
pub const CallDefaults = struct { width: usize = 1024, height: usize = 1024, steps: usize = 20 };

/// One image tool call a finished reply made. `prompt` borrows the variant's
/// text, which stands until that variant is regenerated or freed, unless
/// `owned` (a JSON call's decoded string): free a list with `freeCalls`.
pub const ImageCall = struct {
    msg: usize = 0,
    variant: usize = 0,
    prompt: []const u8 = "",
    owned: bool = false,
    width: usize = 1024,
    height: usize = 1024,
    steps: usize = 20,
    /// 0 unless the tag named one; whoever renders it draws a fresh seed.
    seed: u64 = 0,
};

/// Free the prompts `parseImageCalls` decoded, then the list.
pub fn freeCalls(gpa: std.mem.Allocator, calls: *std.ArrayList(ImageCall)) void {
    for (calls.items) |c| if (c.owned) gpa.free(c.prompt);
    calls.deinit(gpa);
}

/// Extract image tool calls from a finished assistant variant into `out`.
/// Optional attributes (width/height/steps/seed) override `defaults`. A free
/// function so the scan is testable with no session.
pub fn parseImageCalls(
    gpa: std.mem.Allocator,
    v: *const Variant,
    msg: usize,
    variant: usize,
    defaults: CallDefaults,
    out: *std.ArrayList(ImageCall),
) !void {
    // Scan only the answer, not the reasoning block, and only line-anchored
    // tags, see toolcall.answerText/nextImageCall for why (spurious fires
    // from the model merely *mentioning* the tag while thinking/explaining).
    var rest = toolcall.answerText(v.text.items, Variant.markersFor(v), v.thought_primed);
    while (true) {
        const c = switch (toolcall.nextImageCall(rest)) {
            .none, .partial => break,
            .call => |c| c,
        };
        if (c.prompt.len > 0) {
            // The attribute parsers write into a GenImage; that is the only
            // reason one exists here.
            var attrs: GenImage = .{
                .prompt = "",
                .wake = undefined,
                .io = undefined,
                .req_width = defaults.width,
                .req_height = defaults.height,
                .req_steps = defaults.steps,
                .req_seed = 0,
            };
            var prompt = c.prompt;
            var owned = false;
            if (c.json) {
                prompt = try jsonCallArgs(gpa, c.attrs, &attrs) orelse {
                    rest = c.after;
                    continue;
                };
                owned = true;
            } else parseGenAttrs(c.attrs, &attrs);
            errdefer if (owned) gpa.free(prompt);
            try out.append(gpa, .{
                .msg = msg,
                .variant = variant,
                .prompt = prompt,
                .owned = owned,
                .width = attrs.req_width,
                .height = attrs.req_height,
                .steps = attrs.req_steps,
                .seed = attrs.req_seed,
            });
        }
        rest = c.after;
    }
}

/// A JSON call object's decoded prompt (gpa-owned; null when empty or not
/// parseable) and its numeric arguments onto `gi`. Arguments are read from the
/// arguments member (`toolcall.jsonImageCall` names the keys), falling back to the
/// top level, where models also put them. String arguments are the prompt, or a
/// JSON object encoded in a string as OpenAI's format sends them.
fn jsonCallArgs(gpa: std.mem.Allocator, obj: []const u8, gi: *GenImage) !?[]u8 {
    const parsed = std.json.parseFromSlice(std.json.Value, gpa, obj, .{}) catch return null;
    defer parsed.deinit();
    if (parsed.value != .object) return null;
    const top = parsed.value.object;
    const raw_args = top.get("arguments") orelse top.get("parameters") orelse top.get("args") orelse top.get("input");
    var encoded: ?std.json.Parsed(std.json.Value) = null;
    defer if (encoded) |e| e.deinit();
    var args: ?std.json.ObjectMap = null;
    if (raw_args) |a| switch (a) {
        .object => |o| args = o,
        .string => |str| {
            const t = std.mem.trim(u8, str, " \t\r\n");
            if (t.len > 0 and t[0] == '{') {
                encoded = std.json.parseFromSlice(std.json.Value, gpa, t, .{}) catch null;
                if (encoded) |e| if (e.value == .object) {
                    args = e.value.object;
                };
            }
            if (args == null) {
                if (t.len == 0) return null;
                return try gpa.dupe(u8, t);
            }
        },
        else => {},
    };
    var num: [24]u8 = undefined;
    for ([_][]const u8{ "width", "height", "steps", "seed" }) |key| {
        const v = (if (args) |a| a.get(key) else null) orelse top.get(key) orelse continue;
        switch (v) {
            .integer => |n| if (n >= 0) applyGenAttr(key, std.fmt.bufPrint(&num, "{d}", .{n}) catch continue, gi),
            .string => |t| applyGenAttr(key, t, gi),
            else => {},
        }
    }
    const p = (if (args) |a| a.get("prompt") else null) orelse top.get("prompt") orelse return null;
    if (p != .string) return null;
    const text = std.mem.trim(u8, p.string, " \t\r\n");
    if (text.len == 0) return null;
    return try gpa.dupe(u8, text);
}

// ── Tests (pure, CPU-only; run via `zig build gui-test`) ─────────────────────

test "Markers: the chat model's own entry becomes the override, and none clears it" {
    const saved = chat.reasoning_override;
    defer chat.reasoning_override = saved;
    var cfg: config.Config = .{};
    cfg.llm_model.set("/lm/b.gguf");
    cfg.setReasoningMarkers("/lm/a.gguf", "<a>", "</a>");
    cfg.setReasoningMarkers("/lm/b.gguf", "<b>", "</b>");
    const m: Markers = .of(&cfg);
    m.adopt();
    try std.testing.expectEqualStrings("<b>", chat.reasoning_override.?.open);
    cfg.llm_model.set("/lm/c.gguf");
    const none: Markers = .of(&cfg);
    none.adopt();
    try std.testing.expect(chat.reasoning_override == null);
}

test "replayParts: a reply keeps its text for the model that writes its markers, and splits for another" {
    const gpa = std.testing.allocator;
    const Owns = struct {
        fn think(r: toolcall.Reasoning) bool {
            return std.mem.eql(u8, r.open, "<think>");
        }
    };
    var v: Variant = .{};
    defer v.text.deinit(gpa);
    try v.text.appendSlice(gpa, "<|channel>thought\nweighing it<channel|>The answer.");
    // No recorded markers: nothing to split by.
    try std.testing.expectEqualStrings(v.text.items, v.replayParts(Owns.think).content);

    var open_m = "<|channel>thought".*;
    var close_m = "<channel|>".*;
    v.reason_open = &open_m;
    v.reason_close = &close_m;
    const p = v.replayParts(Owns.think);
    try std.testing.expectEqualStrings("The answer.", p.content);
    try std.testing.expect(std.mem.find(u8, p.reasoning.?, "weighing it") != null);
    try std.testing.expect(std.mem.find(u8, p.reasoning.?, "<channel|>") == null);

    // A primed reply never wrote its open marker.
    v.text.clearRetainingCapacity();
    try v.text.appendSlice(gpa, "weighing it<channel|>The answer.");
    v.thought_primed = true;
    try std.testing.expectEqualStrings("The answer.", v.replayParts(Owns.think).content);

    // The model that wrote it gets its own text back byte for byte.
    var t_open = "<think>".*;
    var t_close = "</think>".*;
    v.reason_open = &t_open;
    v.reason_close = &t_close;
    v.text.clearRetainingCapacity();
    try v.text.appendSlice(gpa, "x</think>\n\ny");
    const same = v.replayParts(Owns.think);
    try std.testing.expectEqualStrings(v.text.items, same.content);
    try std.testing.expect(same.reasoning == null);

    // Muse Glimmer's recipient protocol is parsed even for the model that wrote
    // it: raw markup would be escaped into prose by the template on replay.
    var m_open = "to=self<|message|>".*;
    var m_close = "<|eom|><|start|>assistant to=user<|message|>".*;
    v.reason_open = &m_open;
    v.reason_close = &m_close;
    v.thought_primed = false;
    v.text.clearRetainingCapacity();
    try v.text.appendSlice(gpa,
        \\<|start|>assistant to=self<|message|>plan<|eom|><|start|>assistant to=get_weather<|message|><atem:function_calls>
        \\<atem:invoke name="get_weather">
        \\<atem:parameter name="city">Paris</atem:parameter>
        \\</atem:invoke>
        \\</atem:function_calls><|eot|>
    );
    const mp = v.replayParts(Owns.think);
    try std.testing.expectEqualStrings("", mp.content);
    try std.testing.expectEqualStrings("plan", mp.reasoning.?);
    try std.testing.expect(mp.tool != null);
    try std.testing.expect(std.mem.find(u8, mp.tool.?, "<atem:function_calls>") != null);
}

test "recordedSystem: the latest reply that recorded one, else null" {
    const gpa = std.testing.allocator;
    var msgs: [4]Message = undefined;
    for (&msgs, [_]Role{ .user, .assistant, .user, .assistant }) |*m, r| m.* = try .init(gpa, r);
    defer for (&msgs) |*m| m.deinit(gpa);
    try std.testing.expectEqual(@as(?[]const u8, null), recordedSystem(&msgs));
    msgs[1].active().gen_system = try gpa.dupe(u8, "old");
    try std.testing.expectEqualStrings("old", recordedSystem(&msgs).?);
    // A later reply that recorded "none sent" wins over an earlier prompt.
    msgs[3].active().gen_system = try gpa.dupe(u8, "");
    try std.testing.expectEqualStrings("", recordedSystem(&msgs).?);
}

test "composeSystemText: an empty base stays empty, or is the image-tool text alone" {
    const gpa = std.testing.allocator;
    const saved = chat.family;
    defer chat.setFamily(saved);
    chat.setFamily(.chatml);
    const none = try composeSystemText(gpa, false, "");
    defer gpa.free(none);
    try std.testing.expectEqualStrings("", none);
    const tool_only = try composeSystemText(gpa, true, "");
    defer gpa.free(tool_only);
    try std.testing.expectEqualStrings(image_tool_prompt, tool_only);
    const both = try composeSystemText(gpa, true, "be brief");
    defer gpa.free(both);
    try std.testing.expect(std.mem.startsWith(u8, both, "be brief\n\n"));
    // K2 and Beers declare the tool natively, so nothing is appended.
    chat.setFamily(.k2_horizon);
    const native = try composeSystemText(gpa, true, "");
    defer gpa.free(native);
    try std.testing.expectEqualStrings("", native);
    chat.setFamily(.chatml);
    native_tool_model = true;
    defer native_tool_model = false;
    const beers_native = try composeSystemText(gpa, true, "be brief");
    defer gpa.free(beers_native);
    try std.testing.expectEqualStrings("be brief", beers_native);
    try std.testing.expect(imageTools(true) != null);
}

test "resolveMaxNew: 0 means the context ceiling, any other value passes through" {
    // 0 = "no explicit cap" resolves to the context ceiling, the exact upper
    // bound on one turn's output, and never a sentinel that could overflow
    // engine.capacityPlanFor's `prompt_len + max_new_tokens`.
    try std.testing.expectEqual(@as(usize, 32768), resolveMaxNew(0, 32768));
    // A set cap is used verbatim, including one ABOVE the context (the engine
    // stops on ContextFull first, so this must not be silently clamped here,
    // clamping would make "unlimited" and "larger than context" differ).
    try std.testing.expectEqual(@as(usize, 2048), resolveMaxNew(2048, 32768));
    try std.testing.expectEqual(@as(usize, 99999), resolveMaxNew(99999, 4096));
    try std.testing.expectEqual(@as(usize, 1), resolveMaxNew(1, 4096));
}

test "checkpoint budget: oldest evicted first; an oversize newest is dropped too" {
    const gpa = std.testing.allocator;
    var list: std.ArrayList(Checkpoint) = .empty;
    defer {
        clearCheckpoints(gpa, &list);
        list.deinit(gpa);
    }
    for ([_]usize{ 10, 20, 30 }) |q| {
        try list.append(gpa, .{ .q = q, .ids_len = q + 1, .snap = try gpa.alloc(u8, 100) });
    }
    try std.testing.expectEqual(@as(u64, 300), checkpointsBytes(list.items));

    evictCheckpointsToBudget(gpa, &list, 300); // exactly at budget: keep all
    try std.testing.expectEqual(@as(usize, 3), list.items.len);
    evictCheckpointsToBudget(gpa, &list, 250); // oldest (q=10) goes
    try std.testing.expectEqual(@as(usize, 2), list.items.len);
    try std.testing.expectEqual(@as(usize, 20), list.items[0].q);
    // Below a single snapshot (even 0): the NEWEST is always kept, the last
    // turn must stay instantly regenerable; the budget bounds only the extras.
    evictCheckpointsToBudget(gpa, &list, 50);
    try std.testing.expectEqual(@as(usize, 1), list.items.len);
    try std.testing.expectEqual(@as(usize, 30), list.items[0].q);
    evictCheckpointsToBudget(gpa, &list, 0);
    try std.testing.expectEqual(@as(usize, 1), list.items.len);
}

test "checkpoint rollback invalidates later boundaries only" {
    const gpa = std.testing.allocator;
    var list: std.ArrayList(Checkpoint) = .empty;
    defer {
        clearCheckpoints(gpa, &list);
        list.deinit(gpa);
    }
    for ([_]usize{ 10, 20, 30 }) |q| {
        try list.append(gpa, .{ .q = q, .ids_len = q + 1, .snap = try gpa.alloc(u8, 8) });
    }
    dropCheckpointsAfter(gpa, &list, 20); // restored to q=20: q=30 is gone
    try std.testing.expectEqual(@as(usize, 2), list.items.len);
    try std.testing.expectEqual(@as(usize, 20), list.items[list.items.len - 1].q);
    dropCheckpointsAfter(gpa, &list, 20); // idempotent
    try std.testing.expectEqual(@as(usize, 2), list.items.len);
}

test "Message variants: regenerate bookkeeping keeps older takes" {
    const gpa = std.testing.allocator;
    var m = try Message.init(gpa, .assistant);
    defer m.deinit(gpa);
    try m.active().text.appendSlice(gpa, "first take");
    m.active().images_scanned = true;

    // Regenerate: a new empty variant becomes active; the old take is intact
    // (and would be rescanned for image calls only if it were active again).
    try m.variants.append(gpa, .{});
    m.cur = m.variants.items.len - 1;
    try std.testing.expectEqual(@as(usize, 2), m.variants.items.len);
    try std.testing.expectEqual(@as(usize, 0), m.active().text.items.len);
    try std.testing.expect(!m.active().images_scanned);
    try m.active().text.appendSlice(gpa, "second take");

    // Navigate back to the first take; its state is untouched.
    m.cur = 0;
    try std.testing.expectEqualStrings("first take", m.active().text.items);
    try std.testing.expect(m.active().images_scanned);
}

// A tool call is REPORTED, never rendered here: the client places it, so the
// picture can be drawn on whichever host is free. Anything queued or recorded
// on this side would pin it to the machine holding the chat.
test "a file with no chat model in it fails with the error the GUI explains" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    // A valid safetensors file holding one unrelated tensor.
    const header = "{\"t\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}";
    var bytes: [8 + header.len + 4]u8 = undefined;
    std.mem.writeInt(u64, bytes[0..8], header.len, .little);
    @memcpy(bytes[8..][0..header.len], header);
    @memset(bytes[8 + header.len ..], 0);
    try tmp.dir.writeFile(io, .{ .sub_path = "vae.safetensors", .data = &bytes });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(io, &buf);
    const path = try std.mem.print(buf[dir_len..], "/vae.safetensors", .{});
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const noWake = struct {
        fn f() void {}
    }.f;
    try std.testing.expectError(error.NotAChatModel, Session.init(arena.allocator(), std.testing.allocator, io, noWake, .{ .model_path = buf[0 .. dir_len + path.len] }));
}

test "a JSON image call is decoded, its numeric arguments read wherever the model put them" {
    const gpa = std.testing.allocator;
    var v: Variant = .{};
    defer v.deinit(gpa);
    v.reason_open = try gpa.dupe(u8, "<think>");
    v.reason_close = try gpa.dupe(u8, "</think>");
    // Beers' shape: the call is the whole answer, its size keys at the top level
    // and a steps value that is not a number.
    try v.text.appendSlice(gpa,
        \\<think>
        \\{"name": "generate_image", "arguments": {"prompt": "only considering"}}
        \\</think>
        \\{"name": "generate_image", "arguments": {"prompt": "a \"Bean There\" logo\nmuted"}, "width": 1280, "height": 720, "steps": "omit", "seed": 0}
    );
    var out: std.ArrayList(ImageCall) = .empty;
    defer freeCalls(gpa, &out);
    try parseImageCalls(gpa, &v, 2, 0, .{ .width = 1024, .height = 768, .steps = 20 }, &out);
    errdefer std.debug.print("{d} calls parsed\n", .{out.items.len});
    try std.testing.expectEqual(@as(usize, 1), out.items.len);
    try std.testing.expectEqualStrings("a \"Bean There\" logo\nmuted", out.items[0].prompt);
    try std.testing.expect(out.items[0].owned);
    try std.testing.expectEqual(@as(usize, 1280), out.items[0].width);
    try std.testing.expectEqual(@as(usize, 720), out.items[0].height);
    try std.testing.expectEqual(@as(usize, 20), out.items[0].steps);
    try std.testing.expectEqual(@as(u64, 0), out.items[0].seed);
}

test "every call shape Beers was measured writing reaches the image queue" {
    const gpa = std.testing.allocator;
    const Case = struct { answer: []const u8, prompt: []const u8, width: usize = 1024 };
    const cases = [_]Case{
        // From a tp-gui chat: the tool under `action`, the prompt as plain string arguments.
        .{ .answer = "{\n\"action\": \"generate_image\",\n\"arguments\": \"A red apple kicking a unicorn\"\n}", .prompt = "A red apple kicking a unicorn" },
        .{ .answer = "```json\n{\n  \"function_name\": \"generate_image\",\n  \"arguments\": {\n    \"prompt\": \"a fox\"\n  }\n}\n```", .prompt = "a fox" },
        .{ .answer = "{\"arguments\": {\"prompt\": \"args first\", \"width\": 512}, \"name\": \"generate_image\"}", .prompt = "args first", .width = 512 },
        .{ .answer = "{\"name\": \"generate_image\", \"arguments\": \"{\\\"prompt\\\": \\\"encoded\\\", \\\"width\\\": 640}\"}", .prompt = "encoded", .width = 640 },
    };
    for (cases) |c| {
        errdefer std.debug.print("answer: {s}\n", .{c.answer});
        var v: Variant = .{};
        defer v.deinit(gpa);
        try v.text.appendSlice(gpa, c.answer);
        var out: std.ArrayList(ImageCall) = .empty;
        defer freeCalls(gpa, &out);
        try parseImageCalls(gpa, &v, 2, 0, .{ .width = 1024, .height = 768, .steps = 20 }, &out);
        try std.testing.expectEqual(@as(usize, 1), out.items.len);
        try std.testing.expectEqualStrings(c.prompt, out.items[0].prompt);
        try std.testing.expectEqual(c.width, out.items[0].width);
    }
}

test "an image tool call is parsed and nothing is queued for it" {
    const gpa = std.testing.allocator;
    var v: Variant = .{};
    defer v.deinit(gpa);
    v.reason_open = try gpa.dupe(u8, "<think>");
    v.reason_close = try gpa.dupe(u8, "</think>");
    try v.text.appendSlice(gpa,
        \\<think>
        \\<image>a cat I am only considering</image>
        \\</think>
        \\Here you go, though an inline <image>mention</image> draws nothing.
        \\<image>a red fox in snow</image>
        \\<image width=1536 height=1024 steps=12 seed=42>a tall portrait</image>
    );
    var out: std.ArrayList(ImageCall) = .empty;
    defer out.deinit(gpa);
    try parseImageCalls(gpa, &v, 3, 1, .{ .width = 1024, .height = 768, .steps = 20 }, &out);

    errdefer std.debug.print("{d} calls parsed\n", .{out.items.len});
    try std.testing.expectEqual(@as(usize, 2), out.items.len);
    try std.testing.expectEqualStrings("a red fox in snow", out.items[0].prompt);
    try std.testing.expectEqual(ImageCall{
        .msg = 3,
        .variant = 1,
        .prompt = out.items[0].prompt,
        .width = 1024,
        .height = 768,
        .steps = 20,
        .seed = 0,
    }, out.items[0]);
    // The tag's attributes win over the defaults; the rest keep them.
    try std.testing.expectEqualStrings("a tall portrait", out.items[1].prompt);
    try std.testing.expectEqual(@as(usize, 1536), out.items[1].width);
    try std.testing.expectEqual(@as(usize, 1024), out.items[1].height);
    try std.testing.expectEqual(@as(usize, 12), out.items[1].steps);
    try std.testing.expectEqual(@as(u64, 42), out.items[1].seed);
    try std.testing.expectEqual(@as(usize, 0), v.images.items.len);
}

test "a queued note becomes its own synthetic message, in order, before the turn" {
    const gpa = std.testing.allocator;
    var msgs: std.ArrayList(Message) = .empty;
    var notes: std.ArrayList([]u8) = .empty;
    defer {
        for (msgs.items) |*m| m.deinit(gpa);
        msgs.deinit(gpa);
        for (notes.items) |n| gpa.free(n);
        notes.deinit(gpa);
    }
    try notes.append(gpa, try gpa.dupe(u8, "[image tool] finished: 1024x1024, seed 7"));
    try notes.append(gpa, try gpa.dupe(u8, "[image tool] failed: out of VRAM"));
    try flushNotes(gpa, &msgs, &notes);

    try std.testing.expectEqual(@as(usize, 0), notes.items.len);
    try std.testing.expectEqual(@as(usize, 2), msgs.items.len);
    for (msgs.items) |*m| {
        try std.testing.expectEqual(Role.user, m.role);
        try std.testing.expect(m.synthetic);
    }
    try std.testing.expectEqualStrings("[image tool] finished: 1024x1024, seed 7", msgs.items[0].active().text.items);
    try std.testing.expectEqualStrings("[image tool] failed: out of VRAM", msgs.items[1].active().text.items);
}

// The arch list in `llm/session.zig` and the steppers that actually publish a
// layer index are two halves of one fact, in different modules, and nothing but
// this connects them. `noiseAtLayer` is what `transformer_gpu.decoderLayer*` calls;
// a stepper without it leaves every sigma at slot 0, so listing its arch would make
// the GUI offer a knob that does nothing, and NOT listing a stepper that has it
// hides a working feature.
test "weight noise arch list matches the steppers that publish a layer index" {
    const cases = .{
        .{ "qwen3", qwen3_cuda.CudaLM },
        .{ "qwen35", qwen35_cuda.CudaLM },
        .{ "gemma3", gemma3_cuda.CudaLM },
        .{ "gemma4", gemma4_cuda.CudaLM },
        .{ "muse-glimmer", gemma4_cuda.CudaLM },
        .{ "qwen3", qwen3_gpu.VulkanLM },
        .{ "qwen35", qwen35_gpu.VulkanLM },
        .{ "gemma3", gemma3_gpu.VulkanLM },
        .{ "gemma4", gemma4_gpu.VulkanLM },
        .{ "muse-glimmer", gemma4_gpu.VulkanLM },
    };
    inline for (cases) |c| {
        const listed = session.archSupportsWeightNoise(c[0]);
        const publishes = @hasDecl(c[1], "noiseAtLayer");
        errdefer std.debug.print(
            "{s}: session.archSupportsWeightNoise says {}, but the stepper {s} noiseAtLayer\n",
            .{ c[0], listed, if (publishes) "HAS" else "does NOT have" },
        );
        try std.testing.expectEqual(publishes, listed);
    }
}

test "a Muse ATEM image call reaches the image queue with its parameters" {
    const gpa = std.testing.allocator;
    var v: Variant = .{};
    defer v.deinit(gpa);
    v.reason_open = try gpa.dupe(u8, "to=self<|message|>");
    v.reason_close = try gpa.dupe(u8, "<|eom|><|start|>assistant to=user<|message|>");
    try v.text.appendSlice(gpa,
        \\<|start|>assistant to=self<|message|><atem:function_calls>
        \\<atem:invoke name="generate_image">
        \\<atem:parameter name="prompt">not this one</atem:parameter>
        \\</atem:invoke>
        \\</atem:function_calls><|eom|><|start|>assistant to=generate_image<|message|><atem:function_calls>
        \\<atem:invoke name="generate_image">
        \\<atem:parameter name="prompt">a red fox</atem:parameter>
        \\<atem:parameter name="width">768</atem:parameter>
        \\<atem:parameter name="height">512</atem:parameter>
        \\<atem:parameter name="steps">8</atem:parameter>
        \\<atem:parameter name="seed">7</atem:parameter>
        \\</atem:invoke>
        \\</atem:function_calls><|eot|>
    );
    var out: std.ArrayList(ImageCall) = .empty;
    defer freeCalls(gpa, &out);
    try parseImageCalls(gpa, &v, 4, 0, .{ .width = 1024, .height = 768, .steps = 20 }, &out);
    errdefer std.debug.print("{d} calls parsed\n", .{out.items.len});
    try std.testing.expectEqual(@as(usize, 1), out.items.len);
    try std.testing.expectEqualStrings("a red fox", out.items[0].prompt);
    try std.testing.expectEqual(@as(usize, 768), out.items[0].width);
    try std.testing.expectEqual(@as(usize, 512), out.items[0].height);
    try std.testing.expectEqual(@as(usize, 8), out.items[0].steps);
    try std.testing.expectEqual(@as(u64, 7), out.items[0].seed);
}
