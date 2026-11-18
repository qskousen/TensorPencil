//! The settings screen (a full-window view, toggled from the chat input's gear
//! button). Kept separate from `app.zig` so the main loop stays lean, and from
//! `config.zig` so the persisted data model has no UI dependency.
//!
//! The view owns only the transient numeric edit buffers; every path field
//! binds a `textEntry` directly to the `config.Config`'s own `PathBuf` storage,
//! so there is no edit state to reconcile. `apply`/`cancel` are supplied by the
//! app (save + reload vs. discard).
const std = @import("std");
const dvui = @import("dvui");
const config = @import("shared").config;
const noise_curve = @import("TensorPencil").noise_curve;
const style = @import("style.zig");
const bubbles = @import("bubbles.zig");
const pipeline_map = @import("shared").pipeline_map;
const model_spec = @import("shared").model_spec;
const catalog = @import("shared").catalog;
const models = @import("client").models;
const selection = @import("client").selection;
const model_lib = @import("model_lib.zig");
const fonts = @import("fonts.zig");
const lora_schedule = @import("lora_schedule.zig");
const mirror = @import("client").mirror;
const SDLBackend = @import("backend");

// SDL owns file picking: SDL_ShowOpen*Dialog parents the native dialog to the
// main window (so it appears ON TOP, not behind it), unlike tinyfiledialogs,
// which spawns an unparented helper process. The dialogs are ASYNC: the callback
// fires on the main thread during SDL event pumping and writes the chosen path
// straight into the target PathBuf, then wakes a frame to show it.
var g_window: ?*SDLBackend.c.SDL_Window = null;
var g_wakeup: ?*const fn () void = null;
// Used only to check that a browse start directory exists before handing it to
// SDL (see `startDir`).
var g_io: ?std.Io = null;
// One dialog at a time: the SDL pickers are async (unlike the old blocking
// tinyfiledialogs call), so without this a second Browse click would stack a
// second dialog. Cleared in the callback.
var g_dialog_open: bool = false;

// Memoized checkpoint inspection for the three diffusion path rows (see
// `model_spec.Cache`, a probe opens and parses a checkpoint header, far too
// expensive for a per-frame render). Only live once `setEnv` has run.
var g_spec_ready: bool = false;
var g_primary_cache: model_spec.Cache = undefined;
var g_te_cache: model_spec.Cache = undefined;
var g_te2_cache: model_spec.Cache = undefined;
var g_vae_cache: model_spec.Cache = undefined;

/// Wire the SDL window + frame-wakeup (called once from app init). Until set,
/// the pickers no-op (the user can still type a path) and the checkpoint
/// inspection panel stays hidden.
pub fn setEnv(
    window: ?*SDLBackend.c.SDL_Window,
    wakeup: *const fn () void,
    gpa: std.mem.Allocator,
    io: std.Io,
) void {
    g_window = window;
    g_wakeup = wakeup;
    g_io = io;
    g_primary_cache = model_spec.Cache.init(gpa, io);
    g_te_cache = model_spec.Cache.init(gpa, io);
    g_te2_cache = model_spec.Cache.init(gpa, io);
    g_vae_cache = model_spec.Cache.init(gpa, io);
    g_spec_ready = true;
}

/// Release the inspection caches (app teardown).
pub fn deinit() void {
    if (!g_spec_ready) return;
    g_primary_cache.deinit();
    g_te_cache.deinit();
    g_te2_cache.deinit();
    g_vae_cache.deinit();
    g_spec_ready = false;
}

// Static filter sets, SDL keeps the pointer across the async call, so these
// MUST outlive the dialog (module-level const, never a stack local).
const gguf_sdl = [_]SDLBackend.c.SDL_DialogFileFilter{
    .{ .name = "GGUF models", .pattern = "gguf" },
    .{ .name = "All files", .pattern = "*" },
};
/// A chat model is a GGUF or a Qwen safetensors export (`llm/model_file.zig`).
const llm_sdl = [_]SDLBackend.c.SDL_DialogFileFilter{
    .{ .name = "Chat models", .pattern = "gguf;safetensors" },
    .{ .name = "All files", .pattern = "*" },
};
/// Any component that can arrive as its own file, the primary checkpoint, and the
/// text encoders. `pipeline.Container` opens all of them by MAGIC, not by extension,
/// so the picker must not hide GGUFs. A default filter that omits a format the
/// engine supports reads as "unsupported": an encoder row offering `safetensors` only
/// hides perfectly loadable GGUF encoders from the dialog.
const checkpoint_sdl = [_]SDLBackend.c.SDL_DialogFileFilter{
    .{ .name = "Checkpoints", .pattern = "safetensors;gguf" },
    .{ .name = "Safetensors", .pattern = "safetensors" },
    .{ .name = "GGUF", .pattern = "gguf" },
    .{ .name = "All files", .pattern = "*" },
};

/// SDL open-file / folder callback: `userdata` is the target *PathBuf. Writes
/// the first chosen path and wakes a frame. Cancel (files[0]==null) leaves it.
fn dialogCallback(userdata: ?*anyopaque, filelist: [*c]const [*c]const u8, _: c_int) callconv(.c) void {
    g_dialog_open = false;
    const pb: *config.PathBuf = @ptrCast(@alignCast(userdata orelse return));
    const files = filelist orelse return; // dialog error
    if (files[0] == null) return; // cancelled
    pb.set(std.mem.span(files[0]));
    if (g_wakeup) |w| w();
}

/// App-supplied actions for the two footer buttons.
pub const Callbacks = struct {
    /// Persist the (already-parsed) config and reload the session.
    apply: *const fn () void,
    /// Discard edits and return to chat.
    cancel: *const fn () void,
    /// Ask the host to scan the config's folders again.
    rescan: *const fn () void,
    /// A listed host's state, said in words, for its row.
    hostStatus: *const fn (name: []const u8, e: *const config.HostEntry) HostState,
    /// What a host row says about model files.
    hostSync: *const fn (name: []const u8) HostSync,
    /// Send that host the next model it lacks, or every one; each waits its
    /// turn behind what is already going there.
    sendModel: *const fn (name: []const u8, all: bool) void,
    /// The transfer of one library file with one host, waiting or running.
    /// `pull` asks for one coming FROM that host.
    transferOf: *const fn (host: []const u8, stem: []const u8, pull: bool) ?CellTransfer,
    /// Send that host one named file, picked from the library grid. The path
    /// is this machine's, so only a file the local host holds can be offered.
    sendPath: *const fn (name: []const u8, path: []const u8) void,
    /// Fetch one file FROM that host into a folder this machine scans. Named by
    /// the host's catalog id: this machine has no path for a file it lacks.
    pullPath: *const fn (name: []const u8, id: []const u8, stem: []const u8) void,
    /// Reach this host now, without applying anything: a pasted pairing string
    /// is worth nothing until something has answered with it.
    tryHost: *const fn (e: *const config.HostEntry) void,
    /// Reach a host that is already configured but down, dropping whatever
    /// backoff it is waiting out. A daemon restarted by hand comes back here.
    reconnectHost: *const fn (name: []const u8) void,
};

/// What a host row says about its connection, and how loudly. `pending` is
/// something for the user to do, not a fault, and must not wear the fault
/// colour: the row that says "reached it" is the good news.
pub const HostState = struct {
    text: []const u8 = "",
    tone: enum { ok, pending, bad } = .ok,
    /// This row's own connection is down, so the row offers to reach for it
    /// again. A row merely waiting on Apply is not offered one: there is no
    /// connection behind it yet to retry.
    offer_reconnect: bool = false,
};

/// A host row's model-file line: a transfer in flight or just finished, or a
/// model this machine has and that host does not.
pub const HostSync = struct {
    /// What is being sent, "" when nothing is.
    sending: []const u8 = "",
    /// How far, how fast and how long; then what it came to, or why it failed.
    status: []const u8 = "",
    /// The transfer is still going: the row draws a bar and keeps repainting.
    running: bool = false,
    /// It comes FROM that host rather than going to it.
    pull: bool = false,
    fraction: f32 = 0,
    /// Transfers with that host waiting behind this one.
    queued: usize = 0,
    /// A model this host lacks; the Send button appears when it is set.
    missing: []const u8 = "",
    /// How many files it is short of in total. `missing` names the next one to
    /// go, so without this a host short of three files looks short of one.
    missing_count: usize = 0,
};

pub const CellTransfer = struct {
    queued: bool,
    fraction: f32,
};

/// The mirror and callbacks of the frame being rendered, for the rows below.
var g_m: *const mirror.Mirror = undefined;
/// Every host's catalog as one list. The pickers read this, so a model only a
/// remote host holds is still a choice here (`client/models.zig`).
var g_u: *const models.Union = undefined;
var g_cb: Callbacks = undefined;

// Transient view state: numeric fields are edited as text, seeded from the
// config the first frame after `open()`.
var seeded: bool = false;

/// Drop the seeded form buffers so the next render re-reads the config.
///
/// The buffers are seeded ONCE, which means an edit made anywhere else (the
/// composer's framing chips) leaves this view holding the old numbers — and
/// Apply would write them straight back over the change.
pub fn reseed() void {
    seeded = false;
}
var steps_buf: [16]u8 = @splat(0);
var regen_buf: [16]u8 = @splat(0);
var noise_amt_buf: [16]u8 = @splat(0);
// Per-reply token cap. Sits in the sampling SECTION but is committed with the
// other plain integers (commitNumbers), not with commitSampling: it is not part
// of a preset, see config.Config.max_new_tokens.
var maxnew_buf: [16]u8 = @splat(0);
// LLM sampling controls (same text-buffer pattern; floats parse on commit).
var temp_buf: [16]u8 = @splat(0);
var topk_buf: [16]u8 = @splat(0);
var topp_buf: [16]u8 = @splat(0);
var minp_buf: [16]u8 = @splat(0);
var rpen_buf: [16]u8 = @splat(0);
var rlast_buf: [16]u8 = @splat(0);
var ppen_buf: [16]u8 = @splat(0);
var fpen_buf: [16]u8 = @splat(0);
// Preset name entry (save/load/delete target in the sampling section).
var preset_name_buf: [config.max_preset_name]u8 = @splat(0);
// System-prompt name entry (save/load/delete target in the system-prompt section).
var sys_prompt_name_buf: [config.max_sys_prompt_name]u8 = @splat(0);
// The expander being edited: loaded from the library, saved back by name.
var expander_name_buf: [config.max_preset_name]u8 = @splat(0);
var expander_text_buf: [config.max_expander_text]u8 = @splat(0);
var expander_style: config.PromptStyle = .prose;
// Thought markers for `markers_model`, the chat model they were seeded for.
var markers_model: config.PathBuf = .{};
var markers_open_buf: [config.max_marker]u8 = @splat(0);
var markers_close_buf: [config.max_marker]u8 = @splat(0);


/// Call when the view is (re)entered so numeric buffers reseed from the config.
pub fn open() void {
    seeded = false;
    // Re-read the checkpoints on every visit to Settings. The memo keys on the
    // path text, so it would otherwise never notice a file REPLACED under an
    // unchanged path, a once-per-open probe is the cheap way to stay honest.
    if (g_spec_ready) {
        g_primary_cache.invalidate();
        g_te_cache.invalidate();
        g_te2_cache.invalidate();
        g_vae_cache.invalidate();
    }
}

fn seed(cfg: *const config.Config) void {
    _ = std.mem.printSentinel(&steps_buf, "{d}", .{cfg.steps}, 0) catch {};
    _ = std.mem.printSentinel(&regen_buf, "{d}", .{cfg.regen_cache_mb}, 0) catch {};
    _ = std.mem.printSentinel(&noise_amt_buf, "{d}", .{cfg.weight_noise_amount}, 0) catch {};
    _ = std.mem.printSentinel(&maxnew_buf, "{d}", .{cfg.max_new_tokens}, 0) catch {};
    seedMarkers(cfg);
    seedSampling(cfg);
    seeded = true;
}

fn seedMarkers(cfg: *const config.Config) void {
    markers_model = cfg.llm_model;
    const e = cfg.reasoningMarkers(cfg.llm_model.slice());
    _ = std.mem.printSentinel(&markers_open_buf, "{s}", .{if (e) |m| m.open.slice() else ""}, 0) catch {};
    _ = std.mem.printSentinel(&markers_close_buf, "{s}", .{if (e) |m| m.close.slice() else ""}, 0) catch {};
}

/// Write the marker fields back under the model they were seeded for.
fn commitMarkers(cfg: *config.Config) void {
    const model = markers_model.opt() orelse return;
    const open_m = std.mem.trim(u8, std.mem.sliceTo(&markers_open_buf, 0), " \t\r\n");
    const close_m = std.mem.trim(u8, std.mem.sliceTo(&markers_close_buf, 0), " \t\r\n");
    cfg.setReasoningMarkers(model, open_m, close_m);
}

/// Reseed just the sampling buffers from the config, also used when a preset
/// is loaded (the studio numeric buffers keep their in-progress edits).
fn seedSampling(cfg: *const config.Config) void {
    const s = &cfg.sampling;
    _ = std.mem.printSentinel(&temp_buf, "{d}", .{s.temperature}, 0) catch {};
    _ = std.mem.printSentinel(&topk_buf, "{d}", .{s.top_k}, 0) catch {};
    _ = std.mem.printSentinel(&topp_buf, "{d}", .{s.top_p}, 0) catch {};
    _ = std.mem.printSentinel(&minp_buf, "{d}", .{s.min_p}, 0) catch {};
    _ = std.mem.printSentinel(&rpen_buf, "{d}", .{s.repeat_penalty}, 0) catch {};
    _ = std.mem.printSentinel(&rlast_buf, "{d}", .{s.repeat_last_n}, 0) catch {};
    _ = std.mem.printSentinel(&ppen_buf, "{d}", .{s.presence_penalty}, 0) catch {};
    _ = std.mem.printSentinel(&fpen_buf, "{d}", .{s.frequency_penalty}, 0) catch {};
}

fn parseNum(buf: []const u8, fallback: usize) usize {
    const s = std.mem.trim(u8, std.mem.sliceTo(buf, 0), " \t\r");
    return std.fmt.parseInt(usize, s, 10) catch fallback;
}

fn parseFloatBuf(buf: []const u8, fallback: f32) f32 {
    const s = std.mem.trim(u8, std.mem.sliceTo(buf, 0), " \t\r");
    return std.fmt.parseFloat(f32, s) catch fallback;
}

/// Round to a multiple of 16 within the pipeline's supported range.
fn clampDim(n: usize) usize {
    return std.math.clamp(n, 256, 2048) / 16 * 16;
}

/// Read the numeric edit buffers back into the config (with clamping). Called
/// on Apply, before the app persists + reloads.
fn commitNumbers(cfg: *config.Config) void {
    cfg.steps = std.math.clamp(parseNum(&steps_buf, cfg.steps), 1, 100);
    // Regen (checkpoint) cache: host RAM, capped at 64 GB to catch typos.
    cfg.regen_cache_mb = @min(parseNum(&regen_buf, cfg.regen_cache_mb), 64 << 10);
    // Weight-noise amount. Clamped to [0,1]: past ~0.8 a front-loaded shape only
    // produces fluent nonsense, and beyond 1 a scale multiplier stops meaning
    // anything, but seeing the top of the range is the point of exposing it.
    cfg.weight_noise_amount = std.math.clamp(parseFloatBuf(&noise_amt_buf, cfg.weight_noise_amount), 0, 1);
    // Max response: 0 keeps its "no explicit cap" meaning, so this only bounds
    // typos at the top end, the real limit is the context window either way.
    cfg.max_new_tokens = @min(parseNum(&maxnew_buf, cfg.max_new_tokens), 1 << 20);
    commitMarkers(cfg);
    commitSampling(cfg);
}

/// Read the sampling edit buffers back into the config, clamped to sane ranges
/// (the library additionally caps top_k at its candidate limit and the penalty
/// window at max_penalty_window). Also called when saving a preset, so the
/// preset stores what the controls will actually run with.
fn commitSampling(cfg: *config.Config) void {
    const s = &cfg.sampling;
    s.temperature = std.math.clamp(parseFloatBuf(&temp_buf, s.temperature), 0, 5);
    s.top_k = @min(parseNum(&topk_buf, s.top_k), 512);
    s.top_p = std.math.clamp(parseFloatBuf(&topp_buf, s.top_p), 0, 1);
    s.min_p = std.math.clamp(parseFloatBuf(&minp_buf, s.min_p), 0, 1);
    s.repeat_penalty = std.math.clamp(parseFloatBuf(&rpen_buf, s.repeat_penalty), 0.1, 8);
    s.repeat_last_n = @min(parseNum(&rlast_buf, s.repeat_last_n), 2048);
    s.presence_penalty = std.math.clamp(parseFloatBuf(&ppen_buf, s.presence_penalty), -10, 10);
    s.frequency_penalty = std.math.clamp(parseFloatBuf(&fpen_buf, s.frequency_penalty), -10, 10);
}

pub fn render(cfg: *config.Config, m: *const mirror.Mirror, u: *const models.Union, cb: Callbacks) void {
    g_m = m;
    g_u = u;
    g_cb = cb;
    if (!seeded) seed(cfg);

    // Settings takes the whole window (it is a mode, not a place in the
    // workspace), so unlike Studio it keeps a header of its own — it is the only
    // way back.
    {
        var header = dvui.box(@src(), .{ .dir = .horizontal }, .{
            .expand = .horizontal,
            .min_size_content = .{ .h = style.Layout.title_h },
            .max_size_content = .height(style.Layout.title_h),
            .background = true,
            .color_fill = .{ .color = style.C.chrome },
            .border = style.Edge.bottom,
            .color_border = .{ .color = style.hairline },
            .padding = .{ .x = 14, .w = 14 },
        });
        defer header.deinit();
        dvui.labelNoFmt(@src(), "Settings", .{}, .{
            .font = style.F.app,
            .color_text = .{ .color = style.C.text_hi },
            .gravity_y = 0.5,
            .padding = .{},
        });
        {
            var sp = dvui.box(@src(), .{}, .{ .expand = .horizontal });
            sp.deinit();
        }
        if (bubbles.secondaryButton(@src(), 0, "Cancel", true)) cb.cancel();
        if (bubbles.primaryButton(@src(), "Apply & Reload", true)) {
            commitNumbers(cfg);
            cb.apply();
        }
    }

    var scroll = dvui.scrollArea(@src(), .{}, .{ .expand = .both });
    defer scroll.deinit();
    var body = dvui.box(@src(), .{ .dir = .vertical }, .{ .expand = .horizontal, .padding = dvui.Rect.all(6) });
    defer body.deinit();

    consumePicks(cfg);
    section("Model folders");
    help("Folders searched, subfolders included, for chat models, image checkpoints, " ++
        "text encoders, VAEs, vision towers and preview decoders. What is found fills the " ++
        "menus below and the two chips in the title bar. Files the engine cannot use are " ++
        "listed greyed with the reason.");
    folderRows(cfg);

    section("Hosts");
    help("Engine hosts beyond the one TensorPencil starts for itself. On this machine, " ++
        "a socket path: started here means a second tp-serve at that socket, otherwise " ++
        "one somebody else listens with. On another machine, the pairing string its " ++
        "tp-serve printed (tp://…), which carries the certificate this side will trust " ++
        "and the token it presents; that host offers its own model files, by name only. " ++
        "The chat runs on one host; a new image goes to whichever host has the shortest queue.");
    hostRows(cfg);
    modelLibraryRows();

    section("Chat model");
    help("Pick an architecture, then a file. A vision tower (for chatting about images) " ++
        "is offered only for architectures that take one, and only towers that match " ++
        "the model's width, so a 12B tower cannot be paired with a 31B model.");
    llmRows(cfg);

    section("Image model");
    help("Pick an architecture, then a checkpoint. The text encoder and VAE it needs " ++
        "are filled in from what is compatible and remembered per architecture, so " ++
        "switching between two Krea 2 files keeps the encoder and VAE that worked. A " ++
        "checkpoint that bundles a piece uses its own copy unless you pick another.");
    imageRows(cfg);
    checkpointPanel(cfg);

    section("Image generation");
    help("Generated images (chat and the image studio) are saved here as PNGs " ++
        "with AUTOMATIC1111-style metadata embedded. Defaults to a TensorPencil " ++
        "folder in your Pictures directory; clear it to disable saving.");
    dirRow("Output folder", &cfg.output_dir);
    numRow("Default steps", &steps_buf);
    // No width/height here. Image size is the composer's framing chips (aspect
    // ratio + megapixels), which are the single source for it; a second pair of
    // fields would be two controls writing one value, and whichever was touched
    // last would silently win.

    {
        var row = dvui.box(@src(), .{ .dir = .horizontal }, .{ .expand = .horizontal, .padding = .{ .x = 4, .y = 4 } });
        defer row.deinit();
        dvui.label(@src(), "Sampler", .{}, .{ .gravity_y = 0.5, .min_size_content = .{ .w = 150 } });
        samplerDropdown(&cfg.sampler);
    }
    {
        var row = dvui.box(@src(), .{ .dir = .horizontal }, .{ .expand = .horizontal, .padding = .{ .x = 4, .y = 4 } });
        defer row.deinit();
        dvui.label(@src(), "Scheduler", .{}, .{ .gravity_y = 0.5, .min_size_content = .{ .w = 150 } });
        schedulerDropdown(&cfg.scheduler);
    }
    {
        var row = dvui.box(@src(), .{ .dir = .horizontal }, .{ .expand = .horizontal, .padding = .{ .x = 4, .y = 4 } });
        defer row.deinit();
        dvui.label(@src(), "Prompt syntax", .{}, .{ .gravity_y = 0.5, .min_size_content = .{ .w = 150 } });
        promptSyntaxDropdown(&cfg.prompt_syntax);
    }
    // Only meaningful under the A1111 dialect, so it is hidden otherwise rather than
    // shown greyed: a visible control that does nothing invites the reading that the
    // ComfyUI path has a weighting choice too, and it does not.
    if (cfg.prompt_syntax == .a1111) {
        var row = dvui.box(@src(), .{ .dir = .horizontal }, .{ .expand = .horizontal, .padding = .{ .x = 4, .y = 4 } });
        defer row.deinit();
        dvui.label(@src(), "Emphasis", .{}, .{ .gravity_y = 0.5, .min_size_content = .{ .w = 150 } });
        emphasisDropdown(&cfg.emphasis);
    }
    // Deliberately NOT hidden behind `prompt_syntax == .a1111`: the two axes are
    // independent, and a user reproducing an A1111 image needs to find this one even
    // when their prompt has no emphasis syntax in it at all.
    {
        var row = dvui.box(@src(), .{ .dir = .horizontal }, .{ .expand = .horizontal, .padding = .{ .x = 4, .y = 4 } });
        defer row.deinit();
        dvui.label(@src(), "Sampling compat", .{}, .{ .gravity_y = 0.5, .min_size_content = .{ .w = 150 } });
        compatDropdown(&cfg.compat);
    }
    {
        var row = dvui.box(@src(), .{ .dir = .horizontal }, .{ .expand = .horizontal, .padding = .{ .x = 4, .y = 4 } });
        defer row.deinit();
        dvui.label(@src(), "Live preview", .{}, .{ .gravity_y = 0.5, .min_size_content = .{ .w = 150 } });
        _ = dvui.dropdownEnum(@src(), config.Preview, .{ .choice = &cfg.preview }, .{}, .{ .gravity_y = 0.5, .min_size_content = .{ .w = 200 } });
    }
    if (cfg.preview == .taesd) {
        var row = dvui.box(@src(), .{ .dir = .horizontal }, .{ .expand = .horizontal, .padding = .{ .x = 4, .y = 4 } });
        defer row.deinit();
        dvui.label(@src(), "Preview size", .{}, .{ .gravity_y = 0.5, .min_size_content = .{ .w = 150 } });
        taesdSizeDropdown(&cfg.taesd_size);
    }
    {
        var row = dvui.box(@src(), .{ .dir = .horizontal }, .{ .expand = .horizontal, .padding = .{ .x = 4, .y = 4 } });
        defer row.deinit();
        dvui.label(@src(), "VAE decode", .{}, .{ .gravity_y = 0.5, .min_size_content = .{ .w = 150 } });
        _ = dvui.dropdownEnum(@src(), config.VaeDecode, .{ .choice = &cfg.vae_decode }, .{}, .{ .gravity_y = 0.5, .min_size_content = .{ .w = 200 } });
    }
    help("Activation precision per component. auto starts at the model's own and " ++
        "moves wider (f16, bf16, f32) if a render comes out invalid, remembering it " ++
        "until the model is unloaded. A fixed choice fails such a render instead.");
    {
        var row = dvui.box(@src(), .{ .dir = .horizontal }, .{ .expand = .horizontal, .padding = .{ .x = 4, .y = 4 } });
        defer row.deinit();
        dvui.label(@src(), "Text encoder precision", .{}, .{ .gravity_y = 0.5, .min_size_content = .{ .w = 150 } });
        _ = dvui.dropdownEnum(@src(), config.Precision, .{ .choice = &cfg.te_act }, .{}, .{ .gravity_y = 0.5, .min_size_content = .{ .w = 200 } });
    }
    {
        var row = dvui.box(@src(), .{ .dir = .horizontal }, .{ .expand = .horizontal, .padding = .{ .x = 4, .y = 4 } });
        defer row.deinit();
        dvui.label(@src(), "Denoiser precision", .{}, .{ .gravity_y = 0.5, .min_size_content = .{ .w = 150 } });
        _ = dvui.dropdownEnum(@src(), config.Precision, .{ .choice = &cfg.dit_act }, .{}, .{ .gravity_y = 0.5, .min_size_content = .{ .w = 200 } });
    }
    {
        var row = dvui.box(@src(), .{ .dir = .horizontal }, .{ .expand = .horizontal, .padding = .{ .x = 4, .y = 4 } });
        defer row.deinit();
        dvui.label(@src(), "VAE precision", .{}, .{ .gravity_y = 0.5, .min_size_content = .{ .w = 150 } });
        _ = dvui.dropdownEnum(@src(), config.Precision, .{ .choice = &cfg.vae_act }, .{}, .{ .gravity_y = 0.5, .min_size_content = .{ .w = 200 } });
    }

    section("Backends");
    help("Compute backend for each engine. The two are independent — e.g. the " ++
        "LLM on CUDA while diffusion runs on Vulkan. The chat LLM currently " ++
        "supports the CUDA backends only (zig_cuda / cuda); picking cpu or vulkan " ++
        "for it fails to load. Diffusion supports all four.");
    {
        var row = dvui.box(@src(), .{ .dir = .horizontal }, .{ .expand = .horizontal, .padding = .{ .x = 4, .y = 4 } });
        defer row.deinit();
        dvui.label(@src(), "LLM backend", .{}, .{ .gravity_y = 0.5, .min_size_content = .{ .w = 150 } });
        _ = dvui.dropdownEnum(@src(), config.Backend, .{ .choice = &cfg.llm_backend }, .{}, .{ .gravity_y = 0.5, .min_size_content = .{ .w = 200 } });
    }
    {
        var row = dvui.box(@src(), .{ .dir = .horizontal }, .{ .expand = .horizontal, .padding = .{ .x = 4, .y = 4 } });
        defer row.deinit();
        dvui.label(@src(), "KV cache dtype", .{}, .{ .gravity_y = 0.5, .min_size_content = .{ .w = 150 } });
        _ = dvui.dropdownEnum(@src(), config.KvDtype, .{ .choice = &cfg.kv_dtype }, .{}, .{ .gravity_y = 0.5, .min_size_content = .{ .w = 200 } });
    }
    help("KV cache precision. f16 halves the KV-cache VRAM and q8_0 roughly " ++
        "quarters it (longer chats fit), at a small precision cost — output " ++
        "differs slightly from f32. Changing it rebuilds the context; the " ++
        "model weights stay loaded.");
    {
        var row = dvui.box(@src(), .{ .dir = .horizontal }, .{ .expand = .horizontal, .padding = .{ .x = 4, .y = 4 } });
        defer row.deinit();
        dvui.label(@src(), "Checkpoint reads", .{}, .{ .gravity_y = 0.5, .min_size_content = .{ .w = 150 } });
        _ = dvui.dropdownEnum(@src(), config.WeightRead, .{ .choice = &cfg.weight_read }, .{}, .{ .gravity_y = 0.5, .min_size_content = .{ .w = 200 } });
    }
    help("How model files are read. pread (default) maps the file but fetches " ++
        "weight bytes with positional reads, so a cold multi-GB checkpoint does " ++
        "not depend on kernel readahead — which stalls badly when RAM is short. " ++
        "mmap reads straight from the mapping. buffered loads the whole file " ++
        "into RAM up front: use it for checkpoints on ZFS, where mmap faulting " ++
        "can deadlock. Applies to the next model load.");
    {
        var row = dvui.box(@src(), .{ .dir = .horizontal }, .{ .expand = .horizontal, .padding = .{ .x = 4, .y = 4 } });
        defer row.deinit();
        dvui.label(@src(), "Vision detail (Gemma 4)", .{}, .{ .gravity_y = 0.5, .min_size_content = .{ .w = 150 } });
        _ = dvui.dropdownEnum(@src(), config.VisionBudget, .{ .choice = &cfg.vision_budget }, .{}, .{ .gravity_y = 0.5, .min_size_content = .{ .w = 200 } });
    }
    help("Gemma 4 vision token budget: how many tokens (spatial detail) the " ++
        "image tower spends per image. low=70 … high=280 (default) … max=1120. " ++
        "Higher = sharper detail but much more VRAM (ultra/max may not fit " ++
        "alongside a large model). Reloads the model (chat preserved). Ignored " ++
        "by other models.");
    {
        var row = dvui.box(@src(), .{ .dir = .horizontal }, .{ .expand = .horizontal, .padding = .{ .x = 4, .y = 4 } });
        defer row.deinit();
        _ = dvui.checkbox(@src(), &cfg.gemma4_canonical_template, "Gemma 4 canonical chat template", .{ .gravity_y = 0.5 });
    }
    help("Use Google's current upstream Gemma 4 chat template instead of the " ++
        "one embedded in the model file. Some finetunes ship an older or altered " ++
        "template that can make multi-turn or reasoning chats misbehave; this " ++
        "renders exactly what Google's reference does. Reloads the model (chat " ++
        "preserved). Ignored by non-Gemma-4 models.");
    {
        var row = dvui.box(@src(), .{ .dir = .horizontal }, .{ .expand = .horizontal, .padding = .{ .x = 4, .y = 4 } });
        defer row.deinit();
        _ = dvui.checkbox(@src(), &cfg.qwen35_fixed_template, "Qwen 3.5/3.6/3.8 fixed chat template", .{ .gravity_y = 0.5 });
    }
    help("Use froggeric's fixed Qwen chat template instead of the one embedded " ++
        "in the model file (on by default). It keeps earlier turns' thinking, so " ++
        "each new turn reuses the cached prompt instead of re-reading the whole " ++
        "chat; it drops the empty thought block the official templates emit; and " ++
        "it lets you turn thinking off on Qwen 3.8, which the official template " ++
        "refuses. Some quantized files ship no template at all, and this is what " ++
        "they get. Reloads the model (chat preserved). Ignored by other models, " ++
        "including plain Qwen3.");
    markersRow(cfg);
    {
        var row = dvui.box(@src(), .{ .dir = .horizontal }, .{ .expand = .horizontal, .padding = .{ .x = 4, .y = 4 } });
        defer row.deinit();
        _ = dvui.checkbox(@src(), &cfg.image_tool_result, "Report image results to the model", .{ .gravity_y = 0.5 });
    }
    help("When an image the model asked for finishes or fails, put a short note " ++
        "in the conversation before your next message, so the model knows what " ++
        "happened and can react (offering a smaller retry after running out of " ++
        "VRAM, for instance). Off makes the image tool fire-and-forget: the " ++
        "model asks, and never learns the outcome.");
    {
        var row = dvui.box(@src(), .{ .dir = .horizontal }, .{ .expand = .horizontal, .padding = .{ .x = 4, .y = 4 } });
        defer row.deinit();
        dvui.label(@src(), "Diffusion backend", .{}, .{ .gravity_y = 0.5, .min_size_content = .{ .w = 150 } });
        _ = dvui.dropdownEnum(@src(), config.Backend, .{ .choice = &cfg.diff_backend }, .{}, .{ .gravity_y = 0.5, .min_size_content = .{ .w = 200 } });
    }

    section("LLM sampling");
    help("How the chat model picks each token. Changes apply on the NEXT reply " ++
        "(no reload). Temperature 0 is greedy; top-k / top-p / min-p trim the " ++
        "candidate pool. The penalties discourage tokens already in the recent " ++
        "window (llama.cpp semantics; while any penalty is active, GPU backends " ++
        "take a slower CPU-sampling path). Save the current values under a name " ++
        "to reuse them; presets persist with the settings on Apply.");
    numRow("Max response (0 = no limit)", &maxnew_buf);
    help("Longest single reply, in tokens. 0 lets a reply run until the model " ++
        "stops on its own or the context window fills. Not saved with presets " ++
        "below. Applies on the next reply.");
    presetRow(cfg);
    numRow("Temperature", &temp_buf);
    numRow("Top-k (0 = off)", &topk_buf);
    numRow("Top-p (1 = off)", &topp_buf);
    numRow("Min-p (0 = off)", &minp_buf);
    numRow("Repeat penalty (1 = off)", &rpen_buf);
    numRow("Penalty window (tokens)", &rlast_buf);
    numRow("Presence penalty (0 = off)", &ppen_buf);
    numRow("Frequency penalty (0 = off)", &fpen_buf);

    // Hidden outright for a checkpoint that cannot honor it, on the same
    // capability answer the composer uses (`app.noiseAvailable`, pushed here
    // because this view is handed a config, not a session). A greyed-out section
    // would still invite the question; an absent one does not.
    if (g_noise_supported) noiseSection(cfg);

    section("VRAM & performance");
    help("VRAM sharing between the chat model and image generation is controlled " ++
        "live from the meter in the status bar: drag the split handle to set each " ++
        "side's guaranteed share, and the limit handle to cap how much of the card " ++
        "is used at all. Both apply instantly — no reload — and persist here.");
    numRow("Regen cache (MB)", &regen_buf);
    help("Host RAM reserved for per-turn context checkpoints, which make " ++
        "\"regenerate response\" and variant switching instant at any context " ++
        "length. More MB keeps more past turns instantly rewindable; the newest " ++
        "turn's checkpoint is always kept, whatever the budget. Applies on the " ++
        "next reply.");

    section("System prompt");
    help("Sent to the model at the start of every conversation. Leave it empty to send " ++
        "none, which lets the model's own template use its default. When a diffusion " ++
        "model is configured, the image-tool instructions are appended automatically. " ++
        "Save named prompts and switch between them with the library row below.");
    sysPromptRow(cfg);
    {
        var row = dvui.box(@src(), .{ .dir = .vertical }, .{ .expand = .horizontal, .padding = .{ .x = 4, .y = 3 } });
        defer row.deinit();
        var te = dvui.textEntry(@src(), .{
            .text = .{ .buffer = &cfg.system_prompt.data },
            .multiline = true,
            .scroll_horizontal = false,
            .break_lines = true,
        }, .{ .expand = .horizontal, .min_size_content = .{ .h = 90 }, .max_size_content = .height(220) });
        te.deinit();
    }

    expanderSection(cfg);
}

/// Thought markers for the chosen chat model. Picking another model in this view
/// files the fields under the old one and loads the new one's.
fn markersRow(cfg: *config.Config) void {
    if (!std.mem.eql(u8, markers_model.slice(), cfg.llm_model.slice())) {
        commitMarkers(cfg);
        seedMarkers(cfg);
    }
    {
        var row = dvui.box(@src(), .{ .dir = .horizontal }, .{ .expand = .horizontal, .padding = .{ .x = 4, .y = 4 } });
        defer row.deinit();
        dvui.label(@src(), "Thought markers", .{}, .{ .gravity_y = 0.5, .min_size_content = .{ .w = 150 } });
        var open_te = dvui.textEntry(@src(), .{ .text = .{ .buffer = &markers_open_buf }, .placeholder = "open, e.g. <reason>" }, .{ .gravity_y = 0.5, .min_size_content = .{ .w = 140, .h = 20 } });
        open_te.deinit();
        var close_te = dvui.textEntry(@src(), .{ .text = .{ .buffer = &markers_close_buf }, .placeholder = "close, e.g. </reason>" }, .{ .gravity_y = 0.5, .margin = .{ .x = 4 }, .min_size_content = .{ .w = 140, .h = 20 } });
        close_te.deinit();
    }
    help("For a chat model that marks its thinking with tags of its own: the text " ++
        "that opens and closes a thought, so it folds away instead of showing in the " ++
        "answer. Leave both empty to use what the model's template or family says. " ++
        "Kept per model; takes effect from the next message.");
}

/// The studio's expander library: load one into the editor, change it, save it
/// back by name. Edits land on Apply like the rest of this screen.
fn expanderSection(cfg: *config.Config) void {
    section("Studio prompt expanders");
    help("What the studio's Expand mode tells the chat model when it turns a short " ++
        "idea into an image prompt. Tags expanders suit SD 1.5 and SDXL, which read " ++
        "comma-separated tags; prose ones suit the other models. The studio uses the " ++
        "one picked there, or the first that suits the loaded model.");
    {
        var row = dvui.box(@src(), .{ .dir = .horizontal }, .{ .expand = .horizontal, .padding = .{ .x = 4, .y = 3 } });
        defer row.deinit();
        dvui.label(@src(), "Expander", .{}, .{ .gravity_y = 0.5, .min_size_content = .{ .w = 150 } });
        {
            var dd: dvui.DropdownWidget = undefined;
            dd.init(@src(), .{ .label = if (cfg.expanders.count == 0) "none saved" else "Load…" }, .{ .gravity_y = 0.5, .min_size_content = .{ .w = 140 } });
            defer dd.deinit();
            if (dd.dropped()) {
                for (cfg.expanders.slice()) |*e| {
                    if (dd.addChoiceLabel(e.name.slice())) {
                        _ = std.mem.printSentinel(&expander_name_buf, "{s}", .{e.name.slice()}, 0) catch {};
                        _ = std.mem.printSentinel(&expander_text_buf, "{s}", .{e.text.slice()}, 0) catch {};
                        expander_style = e.style;
                    }
                }
            }
        }
        var te = dvui.textEntry(@src(), .{
            .text = .{ .buffer = &expander_name_buf },
            .placeholder = "expander name",
        }, .{ .expand = .horizontal, .gravity_y = 0.5, .margin = .{ .x = 4 } });
        te.deinit();
        if (style.segmented(@src(), &.{ "Tags", "Prose" }, @backingInt(expander_style))) |i| {
            expander_style = @fromBackingInt(@intCast(i));
        }
        if (dvui.button(@src(), "Save", .{}, .{ .gravity_y = 0.5, .margin = .{ .x = 4 } })) {
            _ = cfg.upsertExpander(std.mem.sliceTo(&expander_name_buf, 0), std.mem.sliceTo(&expander_text_buf, 0), expander_style);
        }
        if (dvui.button(@src(), "Delete", .{}, .{ .gravity_y = 0.5 })) {
            _ = cfg.removeExpanderNamed(std.mem.sliceTo(&expander_name_buf, 0));
        }
    }
    {
        var row = dvui.box(@src(), .{ .dir = .vertical }, .{ .expand = .horizontal, .padding = .{ .x = 4, .y = 3 } });
        defer row.deinit();
        var te = dvui.textEntry(@src(), .{
            .text = .{ .buffer = &expander_text_buf },
            .multiline = true,
            .scroll_horizontal = false,
            .break_lines = true,
            .placeholder = "Load an expander above, or write a new one and name it",
        }, .{ .expand = .horizontal, .min_size_content = .{ .h = 70 }, .max_size_content = .height(180) });
        te.deinit();
    }
    help("Restore built-ins puts the four shipped expanders back as they shipped; your own stay.");
    {
        var row = dvui.box(@src(), .{ .dir = .horizontal }, .{ .expand = .horizontal, .padding = .{ .x = 4, .y = 3 } });
        defer row.deinit();
        if (dvui.button(@src(), "Restore built-ins", .{}, .{ .gravity_y = 0.5 })) _ = cfg.restoreBuiltinExpanders();
    }
}

/// The system-prompt library row: a dropdown that loads a saved prompt into the
/// active editor, a name entry, and Save / Delete buttons operating on that
/// name. Mirrors `presetRow`. Saved prompts live in the Config (persisted on
/// Apply, discarded on Cancel), and "switching" is loading a different one as
/// the active `system_prompt` (which takes effect like any prompt edit).
fn sysPromptRow(cfg: *config.Config) void {
    var row = dvui.box(@src(), .{ .dir = .horizontal }, .{ .expand = .horizontal, .padding = .{ .x = 4, .y = 3 } });
    defer row.deinit();

    dvui.label(@src(), "Saved", .{}, .{ .gravity_y = 0.5, .min_size_content = .{ .w = 150 } });

    // Loading copies the saved text into the active editor (and its name into
    // the entry, so Save/Delete target it); it lands via Apply like any edit.
    {
        var dd: dvui.DropdownWidget = undefined;
        dd.init(@src(), .{ .label = if (cfg.sys_prompts.count == 0) "none saved" else "Load…" }, .{ .gravity_y = 0.5, .min_size_content = .{ .w = 140 } });
        defer dd.deinit();
        if (dd.dropped()) {
            for (cfg.sys_prompts.slice()) |*sp| {
                if (dd.addChoiceLabel(sp.name.slice())) {
                    cfg.system_prompt.set(sp.text.slice());
                    _ = std.mem.printSentinel(&sys_prompt_name_buf, "{s}", .{sp.name.slice()}, 0) catch {};
                }
            }
        }
    }

    var te = dvui.textEntry(@src(), .{
        .text = .{ .buffer = &sys_prompt_name_buf },
        .placeholder = "prompt name",
    }, .{ .expand = .horizontal, .gravity_y = 0.5, .margin = .{ .x = 4 } });
    te.deinit();

    if (dvui.button(@src(), "Save", .{}, .{ .gravity_y = 0.5, .margin = .{ .x = 4 } })) {
        _ = cfg.upsertSysPrompt(std.mem.sliceTo(&sys_prompt_name_buf, 0), cfg.system_prompt.slice());
    }
    if (dvui.button(@src(), "Delete", .{}, .{ .gravity_y = 0.5 })) {
        _ = cfg.removeSysPromptNamed(std.mem.sliceTo(&sys_prompt_name_buf, 0));
    }
}

/// The sampling-preset row: a dropdown that loads a saved preset into the
/// controls, a name entry, and Save / Delete buttons operating on that name.
/// Presets live in the Config (persisted on Apply, discarded on Cancel, like
/// every other edit on this screen).
fn presetRow(cfg: *config.Config) void {
    var row = dvui.box(@src(), .{ .dir = .horizontal }, .{ .expand = .horizontal, .padding = .{ .x = 4, .y = 3 } });
    defer row.deinit();

    dvui.label(@src(), "Preset", .{}, .{ .gravity_y = 0.5, .min_size_content = .{ .w = 150 } });

    // Loading a preset copies its values into the controls (and its name into
    // the entry, so Save/Delete target it); it still lands via Apply.
    {
        var dd: dvui.DropdownWidget = undefined;
        dd.init(@src(), .{ .label = if (cfg.presets.count == 0) "none saved" else "Load…" }, .{ .gravity_y = 0.5, .min_size_content = .{ .w = 140 } });
        defer dd.deinit();
        if (dd.dropped()) {
            for (cfg.presets.slice()) |*pr| {
                if (dd.addChoiceLabel(pr.name.slice())) {
                    cfg.sampling = pr.sampling;
                    _ = std.mem.printSentinel(&preset_name_buf, "{s}", .{pr.name.slice()}, 0) catch {};
                    seedSampling(cfg);
                }
            }
        }
    }

    var te = dvui.textEntry(@src(), .{
        .text = .{ .buffer = &preset_name_buf },
        .placeholder = "preset name",
    }, .{ .expand = .horizontal, .gravity_y = 0.5, .margin = .{ .x = 4 } });
    te.deinit();

    if (dvui.button(@src(), "Save", .{}, .{ .gravity_y = 0.5, .margin = .{ .x = 4 } })) {
        commitSampling(cfg);
        seedSampling(cfg); // reflect any clamping back into the controls
        _ = cfg.upsertPreset(std.mem.sliceTo(&preset_name_buf, 0), cfg.sampling);
    }
    if (dvui.button(@src(), "Delete", .{}, .{ .gravity_y = 0.5 })) {
        _ = cfg.removePresetNamed(std.mem.sliceTo(&preset_name_buf, 0));
    }
}

/// Whether the configured/loaded LLM honors weight noise. Set by the app each
/// frame before `render`; this view has no session to ask.
pub var g_noise_supported: bool = false;

/// The whole weight-noise section, hidden when nothing can honor it.
fn noiseSection(cfg: *config.Config) void {
    section("Weight noise");
    help("Perturbs the chat model's quantized weights WHILE it generates, so the " ++
        "model itself wobbles rather than the sampler: every 256-weight block's " ++
        "scale is scaled by 1 +- sigma, redrawn each forward pass. Temperature can " ++
        "only reweight the choices the weights already produced; this samples a " ++
        "nearby model, so the wording changes and stays grammatical. Off is exact. " ++
        "CUDA backends only, and today only Gemma 4 honors it.");
    help("Sigma is a CURVE over depth, written as an expression in t: 0 at the " ++
        "first layer, 1 at the LM head. WHERE the noise sits matters more than how " ++
        "much. The same amount late corrupts spelling; early it changes what the " ++
        "model is reasoning about and stays fluent, so a front-loaded curve takes " ++
        "roughly ten times the sigma a flat one survives. Push it far enough and " ++
        "the failure is structural, not lexical: clean sentences, broken plan. " ++
        "Available: t, l, n, abs sqrt exp log sin cos min max clamp pow, pi. There " ++
        "is no if; max() and clamp() gate instead. A bare number is a flat curve.");
    noiseCurveRow(cfg);
    curveField(cfg);
    numRow("Amount (the shape's a)", &noise_amt_buf);
    help("How much noise the shape carries, kept separate from the shape itself so " ++
        "the composer can adjust it without anyone editing an expression. 0.03 " ++
        "rephrases, 0.08 clearly rewords, 0.4 gives a different answer in clean " ++
        "prose, past ~0.8 a front-loaded shape breaks structurally. A shape written " ++
        "with a literal amplitude instead of `a` ignores this.");
    curvePreview(cfg);
}

var curve_name_buf: [config.max_preset_name]u8 = @splat(0);

/// The noise-curve library row: load a saved curve into the active one, and
/// save/delete under a name. Mirrors `presetRow`.
fn noiseCurveRow(cfg: *config.Config) void {
    var row = dvui.box(@src(), .{ .dir = .horizontal }, .{ .expand = .horizontal, .padding = .{ .x = 4, .y = 3 } });
    defer row.deinit();

    dvui.label(@src(), "Curve", .{}, .{ .gravity_y = 0.5, .min_size_content = .{ .w = 150 } });
    {
        var dd: dvui.DropdownWidget = undefined;
        dd.init(@src(), .{ .label = if (cfg.noise_curves.count == 0) "none saved" else "Load…" }, .{ .gravity_y = 0.5, .min_size_content = .{ .w = 140 } });
        defer dd.deinit();
        if (dd.dropped()) {
            for (cfg.noise_curves.slice()) |*c| {
                if (dd.addChoiceLabel(c.name.slice())) {
                    cfg.weight_noise_curve = c.curve;
                    _ = std.mem.printSentinel(&curve_name_buf, "{s}", .{c.name.slice()}, 0) catch {};
                }
            }
        }
    }

    var te = dvui.textEntry(@src(), .{
        .text = .{ .buffer = &curve_name_buf },
        .placeholder = "curve name",
    }, .{ .expand = .horizontal, .gravity_y = 0.5, .margin = .{ .x = 4 } });
    te.deinit();

    if (dvui.button(@src(), "Save", .{}, .{ .gravity_y = 0.5, .margin = .{ .x = 4 } }))
        _ = cfg.upsertNoiseCurve(std.mem.sliceTo(&curve_name_buf, 0), cfg.weight_noise_curve.slice());
    if (dvui.button(@src(), "Delete", .{}, .{ .gravity_y = 0.5 }))
        _ = cfg.removeNoiseCurveNamed(std.mem.sliceTo(&curve_name_buf, 0));
}

/// The expression itself, bound straight to the config's own buffer (like the
/// path rows), and the on/off switch beside it. Full width, because this is the
/// one place a curve is meant to be written.
fn curveField(cfg: *config.Config) void {
    var row = dvui.box(@src(), .{ .dir = .horizontal }, .{ .expand = .horizontal, .padding = .{ .x = 4, .y = 3 } });
    defer row.deinit();
    dvui.label(@src(), "Enabled", .{}, .{ .gravity_y = 0.5, .min_size_content = .{ .w = 150 } });
    _ = dvui.checkbox(@src(), &cfg.weight_noise, null, .{ .gravity_y = 0.5, .margin = .{ .w = 12 } });
    var te = dvui.textEntry(@src(), .{
        .text = .{ .buffer = &cfg.weight_noise_curve.data },
        .placeholder = "0.08*(1-t)^2",
    }, .{
        .expand = .horizontal,
        .gravity_y = 0.5,
        .font = style.F.mono,
        // Amber while it does not parse: an unparseable curve is noise OFF, and
        // nothing else on screen would say so.
        .color_text = .{ .color = if (noise_curve.validate(cfg.weight_noise_curve.slice())) style.C.text_hi else |_| style.C.amber },
    });
    te.deinit();
}

/// The curve, drawn first-layer-to-LM-head, with the numbers that decide whether
/// it is the shape you meant: the peak, what reaches the head, and where it dies.
fn curvePreview(cfg: *config.Config) void {
    var col = dvui.box(@src(), .{ .dir = .vertical }, .{ .expand = .horizontal, .padding = .{ .x = 4, .y = 2, .w = 4, .h = 8 } });
    defer col.deinit();

    const expr = cfg.weight_noise_curve.slice();
    const n = 48;
    var vals: [n]f32 = @splat(0);
    var peak: f32 = 0;
    var peak_at: usize = 0;
    var zero_from: ?usize = null;
    const ok = expr.len != 0 and blk: {
        noise_curve.validate(expr) catch break :blk false;
        break :blk true;
    };
    if (ok) for (&vals, 0..) |*v, i| {
        const t = @as(f32, @floatFromInt(i)) / @as(f32, n - 1);
        v.* = noise_curve.sanitize(noise_curve.eval(expr, .{ .t = t, .a = cfg.weight_noise_amount }) catch 0);
        if (v.* > peak) {
            peak = v.*;
            peak_at = i;
        }
        if (v.* == 0 and peak > 0 and zero_from == null) zero_from = i;
        if (v.* != 0) zero_from = null; // only a FINAL run of zeros counts
    };
    // A decaying curve reaching 0 exactly at the head is the ordinary case, and
    // "zero past 100%" says nothing; only a cutoff with real stack after it is
    // worth a line.
    if (zero_from) |z| if (z * 100 / (n - 1) > 95) {
        zero_from = null;
    };

    var norm = vals;
    if (peak > 0) for (&norm) |*v| {
        v.* /= peak;
    };
    // Bounded width, not full width: `sparkline` draws BARS, and 48 of them across
    // the whole form is a solid block you cannot read a shape off. At ~480px they
    // are thin enough to read as a curve.
    {
        var well = dvui.box(@src(), .{ .dir = .horizontal }, .{
            .min_size_content = .{ .w = 480 },
            .max_size_content = .width(480),
        });
        defer well.deinit();
        style.sparkline(@src(), &norm, if (!ok) style.C.amber else if (cfg.weight_noise) style.C.blue else style.C.text_ghost, 40);
    }
    {
        var axis = dvui.box(@src(), .{ .dir = .horizontal }, .{
            .min_size_content = .{ .w = 480 },
            .max_size_content = .width(480),
        });
        defer axis.deinit();
        dvui.labelNoFmt(@src(), "layer 0", .{}, .{ .font = style.F.mono_legend, .color_text = .{ .color = style.C.text_faint }, .padding = .{} });
        _ = dvui.spacer(@src(), .{ .expand = .horizontal });
        dvui.labelNoFmt(@src(), "LM head", .{}, .{ .font = style.F.mono_legend, .color_text = .{ .color = style.C.text_faint }, .padding = .{} });
    }

    var buf: [192]u8 = undefined;
    const pct = @as(usize, @intFromFloat(@round(@as(f32, @floatFromInt(peak_at)) / @as(f32, n - 1) * 100)));
    const txt = if (!ok)
        "does not parse, so noise is off"
    else if (peak == 0)
        "zero everywhere, so noise is off"
    else if (zero_from) |z| std.mem.print(&buf, "peak {d:.3} at {d}% of the stack, zero past {d}%, {d:.3} at the LM head", .{
        peak, pct, @as(usize, @intFromFloat(@round(@as(f32, @floatFromInt(z)) / @as(f32, n - 1) * 100))), vals[n - 1],
    }) catch ""
    else if (!noise_curve.respondsToAmount(expr))
        std.mem.print(&buf, "peak {d:.3} at {d}% of the stack, {d:.3} at the LM head (fixed: this shape ignores Amount)", .{ peak, pct, vals[n - 1] }) catch ""
    else
        std.mem.print(&buf, "peak {d:.3} at {d}% of the stack, {d:.3} at the LM head", .{ peak, pct, vals[n - 1] }) catch "";
    dvui.labelNoFmt(@src(), txt, .{}, .{
        .font = style.F.mono_legend,
        .color_text = .{ .color = if (!ok) style.C.amber else style.C.text_faint },
        .padding = .{ .y = 4 },
    });
}

/// Enum dropdown for the TAESD preview size. Unlike `dvui.dropdownEnum` (which
/// shows raw tag names), this renders each option's human-readable `label()`
/// (e.g. "1/6 latent") since the fractions can't be spelled as enum tags.
/// Hand-rolled rather than `dvui.dropdownEnum` for the same reason as
/// `taesdSizeDropdown`: the enum's tag names (`dpmpp_2m_sde_heun`) are the CLI
/// spelling, not something to show a user.
fn promptSyntaxDropdown(choice: *config.PromptSyntax) void {
    var dd: dvui.DropdownWidget = undefined;
    dd.init(@src(), .{
        .selected_index = @backingInt(choice.*),
        .label = choice.label(),
    }, .{ .gravity_y = 0.5, .min_size_content = .{ .w = 200 } });
    defer dd.deinit();
    if (dd.dropped()) {
        inline for (@typeInfo(config.PromptSyntax).@"enum".field_names) |name| {
            const opt: config.PromptSyntax = @field(config.PromptSyntax, name);
            if (dd.addChoiceLabel(opt.label())) choice.* = opt;
        }
    }
}

fn compatDropdown(choice: *config.Compat) void {
    var dd: dvui.DropdownWidget = undefined;
    dd.init(@src(), .{
        .selected_index = @backingInt(choice.*),
        .label = choice.label(),
    }, .{ .gravity_y = 0.5, .min_size_content = .{ .w = 260 } });
    defer dd.deinit();
    if (dd.dropped()) {
        inline for (@typeInfo(config.Compat).@"enum".field_names) |name| {
            const opt: config.Compat = @field(config.Compat, name);
            if (dd.addChoiceLabel(opt.label())) choice.* = opt;
        }
    }
}

fn emphasisDropdown(choice: *config.Emphasis) void {
    var dd: dvui.DropdownWidget = undefined;
    dd.init(@src(), .{
        .selected_index = @backingInt(choice.*),
        .label = choice.label(),
    }, .{ .gravity_y = 0.5, .min_size_content = .{ .w = 260 } });
    defer dd.deinit();
    if (dd.dropped()) {
        inline for (@typeInfo(config.Emphasis).@"enum".field_names) |name| {
            const opt: config.Emphasis = @field(config.Emphasis, name);
            if (dd.addChoiceLabel(opt.label())) choice.* = opt;
        }
    }
}

fn samplerDropdown(choice: *config.Sampler) void {
    var dd: dvui.DropdownWidget = undefined;
    dd.init(@src(), .{
        .selected_index = @backingInt(choice.*),
        .label = choice.label(),
    }, .{ .gravity_y = 0.5, .min_size_content = .{ .w = 200 } });
    defer dd.deinit();

    if (dd.dropped()) {
        inline for (@typeInfo(config.Sampler).@"enum".field_names) |name| {
            const opt: config.Sampler = @field(config.Sampler, name);
            if (dd.addChoiceLabel(opt.label())) choice.* = opt;
        }
    }
}

/// Wider than the others: two entries carry a "(step count may differ)" warning,
/// because `ddim_uniform` and `beta` genuinely return a different number of steps than
/// the Default-steps box asks for.
fn schedulerDropdown(choice: *config.Scheduler) void {
    var dd: dvui.DropdownWidget = undefined;
    dd.init(@src(), .{
        .selected_index = @backingInt(choice.*),
        .label = choice.label(),
    }, .{ .gravity_y = 0.5, .min_size_content = .{ .w = 260 } });
    defer dd.deinit();

    if (dd.dropped()) {
        inline for (@typeInfo(config.Scheduler).@"enum".field_names) |name| {
            const opt: config.Scheduler = @field(config.Scheduler, name);
            if (dd.addChoiceLabel(opt.label())) choice.* = opt;
        }
    }
}

fn taesdSizeDropdown(choice: *config.TaesdSize) void {
    var dd: dvui.DropdownWidget = undefined;
    dd.init(@src(), .{
        .selected_index = @backingInt(choice.*),
        .label = choice.label(),
    }, .{ .gravity_y = 0.5, .min_size_content = .{ .w = 200 } });
    defer dd.deinit();

    if (dd.dropped()) {
        inline for (@typeInfo(config.TaesdSize).@"enum".field_names) |name| {
            const opt: config.TaesdSize = @field(config.TaesdSize, name);
            if (dd.addChoiceLabel(opt.label())) choice.* = opt;
        }
    }
}

/// Widget id for a settings row, derived from its visible text. Every
/// section/help/row helper shares a single `@src()` across all its calls, so
/// `id_extra` is the only thing keeping them distinct, and the visible text
/// (section title, row label, help body) is already a unique natural key.
/// Hashing it beats hand-numbered ids (which collide silently on edit) and a
/// per-frame counter (whose ids shift when a row is reordered or becomes
/// conditional, detaching dvui's per-widget state).
fn idFor(text: []const u8) usize {
    return @truncate(std.hash.Wyhash.hash(0, text));
}

fn section(title: []const u8) void {
    dvui.label(@src(), "{s}", .{title}, .{ .id_extra = idFor(title), .font = .theme(.heading), .padding = .{ .x = 4, .y = 10, .h = 4 } });
}

fn help(text: []const u8) void {
    var tl = dvui.textLayout(@src(), .{}, .{ .id_extra = idFor(text), .expand = .horizontal, .padding = .{ .x = 4, .h = 6 } });
    defer tl.deinit();
    tl.addText(text, .{});
}

fn isDir(path: []const u8) bool {
    const io = g_io orelse return false;
    const st = std.Io.Dir.cwd().statFile(io, path, .{}) catch return false;
    return st.kind == .directory;
}

/// Where a Browse dialog should open: the folder holding the row's current
/// value, so re-picking a model starts where the last one came from. Null means
/// SDL's own default (last used / cwd), which is also what a value that is not
/// under an existing directory gets, since the field is freely typed and may be
/// half-written. Every backend takes `default_location` as a FOLDER for an open
/// dialog (the xdg portal passes it straight through as `current_folder`), so a
/// file path must be reduced to its parent here.
fn startDir(buf: []u8, pb: *const config.PathBuf) ?[*:0]const u8 {
    const p = pb.slice();
    if (p.len == 0) return null;
    const dir = if (isDir(p)) p else (std.Io.Dir.path.dirname(p) orelse return null);
    if (dir.len == 0 or dir.len >= buf.len) return null;
    if (!isDir(dir)) return null;
    @memcpy(buf[0..dir.len], dir);
    buf[dir.len] = 0;
    return @ptrCast(buf.ptr);
}

// ── Model rows ────────────────────────────────────────────────────────────────
// Every pick goes through `selection`, which writes the effective paths; these
// rows only build the choice lists from the catalog and show the current state.

/// Where an "Other file…" dialog's result goes once it lands.
const PickTarget = enum { llm, tower, ckpt, text_encoder, text_encoder_2, vae, taesd };
var g_pick_target: ?PickTarget = null;
var g_pick_buf: config.PathBuf = .{};
var g_dir_buf: config.PathBuf = .{};

/// Apply a finished dialog (the SDL callback wrote the buffer on an earlier
/// frame) before the rows read the config.
fn consumePicks(cfg: *config.Config) void {
    if (g_dir_buf.opt()) |d| {
        _ = cfg.addModelDir(d);
        g_dir_buf.set("");
        g_cb.rescan();
    }
    if (g_pick_target) |t| if (g_pick_buf.opt()) |p| {
        const cat = &g_u.cat;
        _ = cfg.addModelFile(p);
        g_cb.rescan();
        switch (t) {
            .llm => selection.selectLlm(cfg, cat, p),
            .tower => selection.chooseTower(cfg, cat, p),
            .ckpt => selection.selectCheckpoint(cfg, cat, p),
            .text_encoder => selection.chooseSide(cfg, cat, .text_encoder, p),
            .text_encoder_2 => selection.chooseSide(cfg, cat, .text_encoder_2, p),
            .vae => selection.chooseSide(cfg, cat, .vae, p),
            .taesd => selection.chooseSide(cfg, cat, .taesd, p),
        }
        g_pick_buf.set("");
        g_pick_target = null;
    };
}

fn openFileDialog(target: PickTarget, filters: []const SDLBackend.c.SDL_DialogFileFilter, near: *const config.PathBuf) void {
    if (g_dialog_open) return;
    g_dialog_open = true;
    g_pick_target = target;
    var dir_buf: [config.max_path]u8 = undefined;
    SDLBackend.c.SDL_ShowOpenFileDialog(dialogCallback, @ptrCast(&g_pick_buf), g_window, filters.ptr, @intCast(filters.len), startDir(&dir_buf, near), false);
}

fn folderRows(cfg: *config.Config) void {
    for (cfg.model_dirs.slice(), 0..) |*d, i| {
        var row = dvui.box(@src(), .{ .dir = .horizontal }, .{ .id_extra = i, .expand = .horizontal, .padding = .{ .x = 4, .y = 2 } });
        defer row.deinit();
        dvui.labelNoFmt(@src(), d.path.slice(), .{}, .{ .gravity_y = 0.5, .expand = .horizontal, .font = style.F.mono });
        if (dvui.button(@src(), "Remove", .{}, .{ .gravity_y = 0.5 })) {
            cfg.removeModelDir(i);
            g_cb.rescan();
            return; // the list shifted under this loop
        }
    }
    var row = dvui.box(@src(), .{ .dir = .horizontal }, .{ .expand = .horizontal, .padding = .{ .x = 4, .y = 3 } });
    defer row.deinit();
    if (dvui.button(@src(), "Add folder…", .{}, .{ .gravity_y = 0.5 }) and !g_dialog_open) {
        g_dialog_open = true;
        SDLBackend.c.SDL_ShowOpenFolderDialog(dialogCallback, @ptrCast(&g_dir_buf), g_window, null, false);
    }
    if (dvui.button(@src(), "Rescan", .{}, .{ .gravity_y = 0.5, .margin = .{ .x = 4 } })) g_cb.rescan();
    var buf: [128]u8 = undefined;
    dvui.labelNoFmt(@src(), model_lib.statusLine(g_m, g_u, &buf), .{}, .{ .gravity_y = 0.5, .margin = .{ .x = 10 }, .color_text = .{ .color = style.C.text_dim } });
}

// ── Model library ────────────────────────────────────────────────────────────

/// One column per host, wide enough for a short name.
const host_col_w: f32 = 92;
/// The file-name column. Fixed, so the dots sit beside the names they belong to
/// rather than a screen-width away.
const model_col_w: f32 = 340;
/// Every row the same height, whether or not its cells hold a button.
const model_row_h: f32 = 28;

/// What the library is split into, in the order the sections are drawn. A file
/// lands in the FIRST class it qualifies for, so nothing is listed twice: a
/// checkpoint that also carries a VAE is a checkpoint, not two rows.
const LibClass = enum {
    chat,
    tower,
    checkpoint,
    lora,
    text_encoder,
    vae,
    preview,
    unusable,

    fn title(self: LibClass) []const u8 {
        return switch (self) {
            .chat => "Chat models",
            .tower => "Vision towers",
            .checkpoint => "Image checkpoints",
            .lora => "LoRAs",
            .text_encoder => "Text encoders",
            .vae => "VAEs",
            .preview => "Preview decoders",
            .unusable => "Not usable here",
        };
    }

    fn holds(self: LibClass, e: *const catalog.Entry) bool {
        return switch (self) {
            .chat => e.llm != null,
            .tower => e.tower != null,
            .checkpoint => e.ckpt != null,
            .lora => if (e.lora) |l| l.any() else false,
            .text_encoder => sideAny(e, .conditioner) or sideAny(e, .conditioner2),
            .vae => sideAny(e, .decoder) or sideAny(e, .decoder2),
            .preview => e.preview.any(),
            .unusable => true, // whatever reached here fits nowhere above
        };
    }
};

fn sideAny(e: *const catalog.Entry, comp: catalog.Component) bool {
    inline for (@typeInfo(catalog.Family).@"enum".field_values) |value| {
        if (e.side.has(@fromBackingInt(value), comp)) return true;
    }
    return false;
}

/// The class a file belongs to: the first that claims it.
fn classOf(e: *const catalog.Entry) LibClass {
    inline for (@typeInfo(LibClass).@"enum".field_values) |value| {
        const c: LibClass = @fromBackingInt(value);
        if (c != .unusable and c.holds(e)) return c;
    }
    return .unusable;
}

/// Sections start closed: the library is long, and it is a reference, not
/// something to read on the way past. Public so `ui-probe` can draw an open one
/// beside the closed ones, which are two different pictures.
pub var g_lib_open: [@typeInfo(LibClass).@"enum".field_names.len]bool = @splat(false);

/// A cell's dot. Green and filled means that host could RUN the file; a smaller,
/// fainter green that it holds the file but is short something the file needs,
/// which for a checkpoint is a render that loads nothing.
fn presenceDot(size: f32, color: style.Color, id_extra: usize) void {
    var d = dvui.box(@src(), .{}, .{
        .id_extra = id_extra,
        .min_size_content = .{ .w = size, .h = size },
        .max_size_content = .{ .w = size, .h = size },
        .background = true,
        .color_fill = .{ .color = color },
        .corners = style.R.pill(size),
        .gravity_x = 0.5,
        .gravity_y = 0.5,
    });
    d.deinit();
}

/// Which machines hold which model files, by class. Drawn only with more than
/// one host: with one, every row would say the same thing.
fn modelLibraryRows() void {
    const u = g_u;
    const n = u.names.len;
    if (n <= 1) return;

    section("Model library");
    help("Every model file the hosts between them hold. A green dot means that host could " ++
        "run the file on its own; a smaller, fainter one that it has the file but not " ++
        "everything the file needs, which for a checkpoint means a render that loads " ++
        "nothing. Get brings a file here; Send puts one there.");

    inline for (@typeInfo(LibClass).@"enum".field_values) |value| {
        const class: LibClass = @fromBackingInt(value);
        var count: usize = 0;
        for (u.cat.entries) |*e| count += @intFromBool(classOf(e) == class);
        if (count > 0) librarySection(class, count, n);
    }
}

fn librarySection(class: LibClass, count: usize, n_hosts: usize) void {
    const idx = @backingInt(class);
    const expanded = g_lib_open[idx];
    {
        var b: dvui.ButtonWidget = undefined;
        b.init(@src(), .{}, .{
            .id_extra = idx,
            .expand = .horizontal,
            .background = false,
            .color_fill_hover = .{ .color = style.hover_wash },
            .color_fill_press = .{ .color = style.hover_wash },
            .corners = style.R.chip,
            .padding = .{ .x = 4, .y = 5, .w = 4, .h = 5 },
            .margin = .{ .y = 4 },
        });
        b.processEvents();
        b.drawBackground();
        {
            var row = dvui.box(@src(), .{ .dir = .horizontal }, .{ .expand = .horizontal });
            defer row.deinit();
            style.mark(@src(), if (expanded) .disclosure_open else .disclosure, 9, style.C.text_dim, .{ .margin = .{ .w = 6 } });
            dvui.labelNoFmt(@src(), class.title(), .{}, .{
                .font = style.F.ui,
                .color_text = .{ .color = style.C.text },
                .padding = .{},
                .gravity_y = 0.5,
            });
            dvui.label(@src(), "{d}", .{count}, .{
                .font = style.F.ui_sm,
                .color_text = .{ .color = style.C.text_faint },
                .padding = .{},
                .margin = .{ .x = 8 },
                .gravity_y = 0.5,
            });
        }
        const clicked = b.clicked();
        b.deinit();
        if (clicked) g_lib_open[idx] = !expanded;
    }
    if (!expanded) return;

    const u = g_u;
    // Header: the host names. A host that is down still gets a column, since
    // what it holds is why it is worth bringing back.
    {
        var row = dvui.box(@src(), .{ .dir = .horizontal }, .{ .id_extra = idx, .expand = .horizontal, .padding = .{ .x = 4, .y = 2 } });
        defer row.deinit();
        dvui.labelNoFmt(@src(), "", .{}, .{ .gravity_y = 0.5, .min_size_content = .{ .w = model_col_w } });
        for (0..n_hosts) |i| {
            // The name inside a fixed-width cell, exactly as a data row's dot
            // is: given the width itself, a centred label floats to the middle
            // of the whole row and the names print over each other.
            var cell = dvui.box(@src(), .{ .dir = .horizontal }, .{
                .id_extra = i,
                .min_size_content = .{ .w = host_col_w },
                .max_size_content = .width(host_col_w),
            });
            defer cell.deinit();
            fonts.richLabel(@src(), u.nameOf(i), .{
                .gravity_x = 0.5,
                .gravity_y = 0.5,
                .font = style.F.ui_sm,
                .color_text = .{ .color = if (models.has(u.up, i)) style.C.text_dim else style.C.text_ghost },
            });
        }
    }

    for (u.cat.entries, 0..) |*e, ei| {
        if (classOf(e) != class) continue;
        const r = u.row(ei);
        var row = dvui.box(@src(), .{ .dir = .horizontal }, .{
            .id_extra = ei,
            .expand = .horizontal,
            .min_size_content = .{ .h = model_row_h },
            .max_size_content = .height(model_row_h),
            .padding = .{ .x = 4 },
        });
        defer row.deinit();
        // The file's own name: through the run splitter, or a non-Latin stem
        // renders tofu.
        fonts.richLabel(@src(), e.stem(), .{
            .gravity_y = 0.5,
            .min_size_content = .{ .w = model_col_w },
            .max_size_content = .width(model_col_w),
            .font = style.F.mono,
            .color_text = .{ .color = if (models.count(r.render & u.up) > 0) style.C.text else style.C.text_dim },
        });
        for (0..n_hosts) |i| {
            var cell = dvui.box(@src(), .{ .dir = .horizontal }, .{
                .id_extra = i,
                .min_size_content = .{ .w = host_col_w },
                .max_size_content = .width(host_col_w),
                .gravity_y = 0.5,
            });
            defer cell.deinit();
            if (cellTransfer(e.stem(), i, n_hosts)) |t| {
                var pbuf: [8]u8 = undefined;
                const text = if (t.queued) "queued" else std.mem.print(&pbuf, "{d}%", .{@as(u32, @intFromFloat(t.fraction * 100))}) catch "";
                dvui.labelNoFmt(@src(), text, .{}, .{
                    .id_extra = i,
                    .gravity_x = 0.5,
                    .gravity_y = 0.5,
                    .font = style.F.ui_sm,
                    .color_text = .{ .color = style.C.text_dim },
                });
                if (!t.queued) dvui.timer(cell.data().id, 250_000);
            } else if (models.has(r.render, i)) {
                presenceDot(7, style.C.meter_gpu, i);
            } else if (models.has(r.on, i)) {
                presenceDot(5, style.C.meter_gpu.opacity(0.45), i);
            } else if (i == 0) {
                // Nothing here: offer to bring it from a host that is up and
                // has it. The id is what the host knows the file as, since this
                // machine has no path for a file it does not hold.
                if (models.first(r.on & u.up)) |from| {
                    if (dvui.button(@src(), "Get", .{}, .{ .id_extra = i, .gravity_x = 0.5, .gravity_y = 0.5, .font = style.F.ui_sm })) {
                        var id_buf: [catalog.id_text_len]u8 = undefined;
                        g_cb.pullPath(u.nameOf(from), catalog.idText(r.id, &id_buf), e.stem());
                    }
                }
            } else if (models.has(r.on, 0)) {
                // Only a file THIS machine holds can be sent, and only to
                // another host; `e.path` is a real path exactly then.
                if (dvui.button(@src(), "Send", .{}, .{ .id_extra = i, .gravity_x = 0.5, .gravity_y = 0.5, .font = style.F.ui_sm })) {
                    g_cb.sendPath(u.nameOf(i), e.path);
                }
            }
        }
    }
}

/// The transfer of `stem` that belongs in column `i`, where the button that
/// asked for it sits: a push under the host it goes to, a pull under this
/// machine.
fn cellTransfer(stem: []const u8, i: usize, n_hosts: usize) ?CellTransfer {
    if (i > 0) return g_cb.transferOf(g_u.nameOf(i), stem, false);
    for (1..n_hosts) |from| {
        if (g_cb.transferOf(g_u.nameOf(from), stem, true)) |t| return t;
    }
    return null;
}

/// The add-host form's fields, kept until Add is pressed.
var g_new_host_name: config.TextBuf(config.max_host_name) = .{};
/// A socket path, or a whole pairing string.
var g_new_host_sock: config.TextBuf(2048) = .{};
var g_new_host_spawn: bool = true;
/// What the last Add/Re-pair did, so a refusal says why instead of nothing.
pub var g_add_host: config.Config.AddHost = .added;

fn hostRows(cfg: *config.Config) void {
    for (cfg.hosts.slice(), 0..) |*h, i| {
        var row = dvui.box(@src(), .{ .dir = .horizontal }, .{ .id_extra = i, .expand = .horizontal, .padding = .{ .x = 4, .y = 2 } });
        defer row.deinit();
        var enabled = h.enabled;
        if (dvui.checkbox(@src(), &enabled, null, .{ .gravity_y = 0.5 })) cfg.hosts.items[i].enabled = enabled;
        // A host name and the path or pairing string beside it are the user's
        // own text: through the run splitter, or they render tofu.
        fonts.richLabel(@src(), h.name.slice(), .{ .gravity_y = 0.5, .min_size_content = .{ .w = 120 } });
        fonts.richLabel(@src(), h.socket.slice(), .{ .gravity_y = 0.5, .expand = .horizontal, .font = style.F.mono });
        const kind = if (h.remote()) "remote" else if (h.spawn) "started here" else "external";
        dvui.labelNoFmt(@src(), kind, .{}, .{ .gravity_y = 0.5, .margin = .{ .x = 8 }, .color_text = .{ .color = style.C.text_dim } });
        // The short name of the token this row holds, which is what the daemon
        // logs for the one it wants: a refusal is then two numbers to compare
        // instead of a word.
        if (h.tokenFingerprint()) |fp| {
            dvui.labelNoFmt(@src(), &fp, .{}, .{ .gravity_y = 0.5, .margin = .{ .x = 8 }, .font = style.F.mono, .color_text = .{ .color = style.C.text_ghost } });
        }
        const status = g_cb.hostStatus(h.name.slice(), h);
        if (status.text.len > 0) {
            dvui.labelNoFmt(@src(), status.text, .{}, .{ .gravity_y = 0.5, .margin = .{ .x = 8 }, .color_text = .{ .color = switch (status.tone) {
                .ok => style.C.text_dim,
                .pending => style.C.blue,
                .bad => style.C.amber,
            } }});
        }
        if (status.offer_reconnect and dvui.button(@src(), "Reconnect", .{}, .{ .gravity_y = 0.5, .margin = .{ .x = 4 } })) {
            g_cb.reconnectHost(h.name.slice());
        }
        if (dvui.button(@src(), "Remove", .{}, .{ .gravity_y = 0.5 })) {
            cfg.removeHost(i);
            return; // the list shifted under this loop
        }
    }
    hostSyncRows(cfg);
    {
        var row = dvui.box(@src(), .{ .dir = .horizontal }, .{ .expand = .horizontal, .padding = .{ .x = 4, .y = 3 } });
        defer row.deinit();
        // Height too, or dvui clamps a single-line entry flat (see numRow).
        var name = dvui.textEntry(@src(), .{ .text = .{ .buffer = &g_new_host_name.data }, .placeholder = "name" }, .{ .gravity_y = 0.5, .min_size_content = .{ .w = 120, .h = 20 } });
        name.deinit();
        var sock = dvui.textEntry(@src(), .{ .text = .{ .buffer = &g_new_host_sock.data }, .placeholder = "socket path, or a pairing string (tp://…)" }, .{ .expand = .horizontal, .gravity_y = 0.5, .margin = .{ .x = 4 } });
        sock.deinit();
        _ = dvui.checkbox(@src(), &g_new_host_spawn, "start it here", .{ .gravity_y = 0.5, .margin = .{ .x = 8 } });
        // A name already listed is re-pointed at what was pasted, which is what
        // re-pairing a host is; the button says so rather than looking like it
        // will add a second one.
        const known = cfg.hostEntry(g_new_host_name.slice()) != null;
        if (dvui.button(@src(), if (known) "Re-pair" else "Add host", .{}, .{ .gravity_y = 0.5, .margin = .{ .x = 4 } })) {
            g_add_host = cfg.addHost(g_new_host_name.slice(), g_new_host_sock.slice(), g_new_host_spawn);
            if (g_add_host.ok()) {
                if (cfg.hostEntry(g_new_host_name.slice())) |e| g_cb.tryHost(e);
                g_new_host_name.set("");
                g_new_host_sock.set("");
            }
        }
    }
    if (g_add_host.why().len > 0) {
        fonts.richLabel(@src(), g_add_host.why(), .{ .padding = .{ .x = 8, .y = 2 }, .color_text = .{ .color = style.C.danger } });
    }
    // The chat pin: local, or any listed host.
    var names: [config.max_hosts + 1][]const u8 = undefined;
    names[0] = "local";
    var n: usize = 1;
    for (cfg.hosts.slice()) |*h| {
        names[n] = h.name.slice();
        n += 1;
    }
    const cur = cfg.chat_host.opt() orelse "local";
    if (choiceRow("chat_host", "Chat host", cur, names[0..n], false)) |i| {
        cfg.chat_host.set(if (i == 0) "" else names[i]);
    }
}

/// One line per host with a model file in flight, or with a model this
/// machine has and it does not. Sending is the user's call: pushing several
/// gigabytes over somebody's uplink unasked is not a default.
fn hostSyncRows(cfg: *config.Config) void {
    for (cfg.hosts.slice(), 0..) |*h, i| {
        const s = g_cb.hostSync(h.name.slice());
        if (s.sending.len == 0 and s.missing.len == 0) continue;
        var col = dvui.box(@src(), .{ .dir = .vertical }, .{ .id_extra = i, .expand = .horizontal, .padding = .{ .x = 24, .y = 2 } });
        defer col.deinit();
        // A model stem is model-visible text: through the run splitter.
        var buf: [256]u8 = undefined;
        // Both, when both apply: a transfer that just finished must not hide
        // what is still to go, or a host short of three files takes one and
        // looks done.
        if (s.sending.len > 0) {
            var row = dvui.box(@src(), .{ .dir = .horizontal }, .{ .expand = .horizontal });
            defer row.deinit();
            const line = std.mem.print(&buf, "{s} {s} {s} {s}", .{
                if (s.pull) "fetching" else "sending",
                s.sending,
                if (s.pull) "from" else "to",
                h.name.slice(),
            }) catch "moving a model";
            fonts.richLabel(@src(), line, .{ .gravity_y = 0.5, .color_text = .{ .color = style.C.text_dim } });
            if (s.running) {
                dvui.progress(@src(), .{ .percent = s.fraction }, .{
                    .gravity_y = 0.5,
                    .margin = .{ .x = 8 },
                    .min_size_content = .{ .w = 120, .h = 6 },
                    .corners = .round(3),
                });
                // Nothing else wakes the UI for a transfer, and the rate is
                // sampled on the frames this draws.
                dvui.timer(row.data().id, 250_000);
            }
            dvui.labelNoFmt(@src(), s.status, .{}, .{ .gravity_y = 0.5, .margin = .{ .x = 8 }, .font = style.F.mono });
            if (s.queued > 0) {
                var qbuf: [32]u8 = undefined;
                const q = std.mem.print(&qbuf, "· {d} more queued", .{s.queued}) catch "";
                dvui.labelNoFmt(@src(), q, .{}, .{ .gravity_y = 0.5, .margin = .{ .x = 8 }, .color_text = .{ .color = style.C.text_dim } });
            }
        }
        if (s.missing.len > 0) {
            var row = dvui.box(@src(), .{ .dir = .horizontal }, .{ .expand = .horizontal });
            defer row.deinit();
            // Already leaves out whatever is queued or moving there.
            const line = if (s.missing_count > 1)
                std.mem.print(&buf, "{s} and {d} more are not on {s}", .{ s.missing, s.missing_count - 1, h.name.slice() }) catch "models are missing there"
            else
                std.mem.print(&buf, "{s} is not on {s}", .{ s.missing, h.name.slice() }) catch "a model is missing there";
            fonts.richLabel(@src(), line, .{ .gravity_y = 0.5, .color_text = .{ .color = style.C.text_dim } });
            const busy = s.running or s.queued > 0;
            if (dvui.button(@src(), if (busy) "Queue it" else "Send it", .{}, .{ .gravity_y = 0.5, .margin = .{ .x = 8 } })) g_cb.sendModel(h.name.slice(), false);
            if (s.missing_count > 1) {
                var abuf: [24]u8 = undefined;
                const label = std.mem.print(&abuf, "{s} all {d}", .{ if (busy) "Queue" else "Send", s.missing_count }) catch "Send all";
                if (dvui.button(@src(), label, .{}, .{ .gravity_y = 0.5, .margin = .{ .x = 4 } })) g_cb.sendModel(h.name.slice(), true);
            }
        }
    }
}

/// A labelled dropdown over runtime entries. Returns the index picked this frame.
fn choiceRow(key: []const u8, label: []const u8, current: []const u8, entries: []const []const u8, warn: bool) ?usize {
    return notedRow(key, label, current, entries, &.{}, warn);
}

/// `choiceRow` whose open list carries a second, dimmer column: where each
/// file is. `notes` runs parallel to `entries` and may be short or empty.
///
/// The open rows are built from `addChoice` rather than `addChoiceLabel` so the
/// name and the note can be two colours; the CLOSED row stays one, since dvui
/// draws that label inside `DropdownWidget.init` with no hook to colour part of
/// it. The note is joined into the closed text instead.
fn notedRow(key: []const u8, label: []const u8, current: []const u8, entries: []const []const u8, notes: []const []const u8, warn: bool) ?usize {
    var row = dvui.box(@src(), .{ .dir = .horizontal }, .{ .id_extra = idFor(key), .expand = .horizontal, .padding = .{ .x = 4, .y = 3 } });
    defer row.deinit();
    dvui.label(@src(), "{s}", .{label}, .{ .gravity_y = 0.5, .min_size_content = .{ .w = 150 } });
    var dd: dvui.DropdownWidget = undefined;
    var opts: dvui.Options = .{ .gravity_y = 0.5, .min_size_content = .{ .w = 420 }, .max_size_content = .width(640) };
    if (warn) opts.color_text = .{ .color = style.C.amber };
    dd.init(@src(), .{ .label = current }, opts);
    defer dd.deinit();
    var picked: ?usize = null;
    if (dd.dropped()) {
        for (entries, 0..) |e, i| {
            var mi = dd.addChoice();
            defer mi.deinit();
            const note = if (i < notes.len) notes[i] else "";
            fonts.richLineNote(@src(), e, note, style.C.text_faint, mi.data().options.strip().override(mi.style()));
            if (mi.activeRect() != null) {
                dd.close();
                picked = i;
            }
        }
    }
    return picked;
}


const other_file = "Other file…";


/// A dropdown label: the file's name, and which machines have it when that is
/// worth saying. The same rule the title-bar menus use, so a model does not
/// read one way in the menu and another in Settings. The closed row gets it
/// too: where the CHOSEN model runs is the part worth reading without opening
/// anything.
fn withWhere(arena: std.mem.Allocator, e: *const catalog.Entry) []const u8 {
    const note = whereNote(arena, e);
    if (note.len == 0) return e.stem();
    return arena.print("{s}  ·  {s}", .{ e.stem(), note }) catch e.stem();
}

/// Just the note: which machines have the file, "" when there is nothing to
/// say. The open dropdown rows draw this in their own colour.
fn whereNote(arena: std.mem.Allocator, e: *const catalog.Entry) []const u8 {
    const r = g_u.byId(e.id()) orelse return "";
    return model_lib.where(arena, g_u, r).note;
}

fn llmRows(cfg: *config.Config) void {
    const arena = dvui.currentWindow().arena();
    const cat = &g_u.cat;
    const classes = cat.llmClasses(arena) catch return;
    const cur = selection.llm(cfg, cat);

    // Architecture: the classes, the current one named. An unknown file shows as
    // itself so nothing pretends to know what it is.
    var labels = arena.alloc([]const u8, classes.len + 1) catch return;
    var cur_label: []const u8 = if (classes.len == 0) "none found: no chat model in your model folders" else "none";
    for (classes, 0..) |c, i| {
        labels[i] = if (c.supported) c.label else arena.print("{s} (unsupported)", .{c.label}) catch c.label;
        if (cur) |e| if (std.mem.eql(u8, e.llm.?.class, c.label)) {
            cur_label = labels[i];
        };
    }
    labels[classes.len] = "none";
    // The file row names the file; this row says only that nothing has read it.
    if (cur == null) if (cfg.llm_model.opt() != null) {
        cur_label = "unknown: the file is not in a model folder";
    };
    if (choiceRow("llm/arch", "Architecture", cur_label, labels, false)) |i| {
        if (i == classes.len) selection.clearLlm(cfg) else selection.selectLlm(cfg, cat, cat.entries[classes[i].members[0]].path);
    }

    // File: the class's members, then "other".
    var files: std.ArrayList([]const u8) = .empty;
    var notes: std.ArrayList([]const u8) = .empty;
    var file_paths: std.ArrayList([]const u8) = .empty;
    var file_label: []const u8 = "none";
    if (cur) |e| {
        for (classes) |c| if (std.mem.eql(u8, e.llm.?.class, c.label)) {
            for (c.members) |mi| {
                const m = &cat.entries[mi];
                files.append(arena, m.stem()) catch return;
                notes.append(arena, whereNote(arena, m)) catch return;
                file_paths.append(arena, m.path) catch return;
            }
        };
        file_label = withWhere(arena, e);
    } else if (cfg.llm_model.opt()) |p| file_label = cat.refName(p);
    files.append(arena, other_file) catch return;
    notes.append(arena, "") catch return;
    if (notedRow("llm/file", "Model file", file_label, files.items, notes.items, cur == null and cfg.llm_model.opt() != null)) |i| {
        if (i == file_paths.items.len) openFileDialog(.llm, &llm_sdl, &cfg.llm_model) else selection.selectLlm(cfg, cat, file_paths.items[i]);
    }

    // Vision tower, for an architecture that takes one.
    const e = cur orelse return;
    if (!e.llm.?.vision) return;
    const towers = cat.towersFor(arena, cat.indexOf(e.path).?) catch return;
    var tl: std.ArrayList([]const u8) = .empty;
    var tn: std.ArrayList([]const u8) = .empty;
    tl.append(arena, "none") catch return;
    tn.append(arena, "") catch return;
    var in_list = false;
    for (towers) |ti| {
        tl.append(arena, cat.entries[ti].stem()) catch return;
        tn.append(arena, whereNote(arena, &cat.entries[ti])) catch return;
        if (selection.sameRef(cat, cat.entries[ti].path, cfg.vision_tower.slice())) in_list = true;
    }
    tl.append(arena, other_file) catch return;
    tn.append(arena, "") catch return;
    var tower_label: []const u8 = "none";
    var tower_warn = false;
    if (cfg.vision_tower.opt()) |p| {
        tower_label = if (in_list) cat.refName(p) else arena.print("{s} (does not match this model)", .{cat.refName(p)}) catch cat.refName(p);
        tower_warn = !in_list;
    }
    if (notedRow("llm/tower", "Vision tower", tower_label, tl.items, tn.items, tower_warn)) |i| {
        if (i == 0) {
            selection.chooseTower(cfg, cat, config.choice_none);
        } else if (i == towers.len + 1) {
            openFileDialog(.tower, &gguf_sdl, &cfg.vision_tower);
        } else selection.chooseTower(cfg, cat, cat.entries[towers[i - 1]].path);
    }
}

fn imageRows(cfg: *config.Config) void {
    const arena = dvui.currentWindow().arena();
    const cat = &g_u.cat;
    const cur = selection.checkpoint(cfg, cat);
    const fams = cat.families();

    // Architecture: families with at least one checkpoint.
    var fam_list: std.ArrayList(catalog.Family) = .empty;
    var fam_labels: std.ArrayList([]const u8) = .empty;
    var fam_label: []const u8 = "none";
    inline for (@typeInfo(catalog.Family).@"enum".field_values) |value| {
        const fam: catalog.Family = @fromBackingInt(value);
        if (fams.contains(fam)) {
            fam_list.append(arena, fam) catch return;
            fam_labels.append(arena, model_spec.traits(fam).short) catch return;
        }
    }
    if (cur) |e| fam_label = model_spec.traits(e.ckpt.?.family).short;
    if (cur == null) if (cfg.diffusion_model.opt()) |p| {
        fam_label = arena.print("{s} (not in a model folder)", .{cat.refName(p)}) catch "other file";
    };
    fam_labels.append(arena, "none") catch return;
    if (choiceRow("image/arch", "Architecture", fam_label, fam_labels.items, false)) |i| {
        if (i == fam_list.items.len) {
            selection.clearCheckpoint(cfg);
        } else if (cat.firstCheckpoint(fam_list.items[i])) |ci| selection.selectCheckpoint(cfg, cat, cat.entries[ci].path);
    }

    // Checkpoint: the family's files, then "other".
    var files: std.ArrayList([]const u8) = .empty;
    var notes: std.ArrayList([]const u8) = .empty;
    var paths: std.ArrayList([]const u8) = .empty;
    var file_label: []const u8 = "none";
    if (cur) |e| {
        const idx = cat.checkpoints(arena, e.ckpt.?.family) catch return;
        for (idx) |ci| {
            files.append(arena, cat.entries[ci].stem()) catch return;
            notes.append(arena, whereNote(arena, &cat.entries[ci])) catch return;
            paths.append(arena, cat.entries[ci].path) catch return;
        }
        file_label = withWhere(arena, e);
    } else if (cfg.diffusion_model.opt()) |p| file_label = cat.refName(p);
    files.append(arena, other_file) catch return;
    notes.append(arena, "") catch return;
    if (notedRow("image/ckpt", "Checkpoint", file_label, files.items, notes.items, cur == null and cfg.diffusion_model.opt() != null)) |i| {
        if (i == paths.items.len) openFileDialog(.ckpt, &checkpoint_sdl, &cfg.diffusion_model) else selection.selectCheckpoint(cfg, cat, paths.items[i]);
    }

    const e = cur orelse return;
    const ck = e.ckpt.?;
    for (selection.Slot.all) |slot| {
        if (!slot.applies(ck.family)) continue;
        const cands = if (slot.component()) |c| (cat.sidesFor(arena, ck.family, c) catch return) else (cat.previewsFor(arena, ck.family) catch return);
        const bundled = if (slot.component()) |c| ck.contents.has(c) else false;
        // The preview row only when something can fill it or something is set:
        // most families have no approx decoder here yet, and an empty row is a
        // question with no answer.
        if (slot == .taesd and cands.len == 0 and cfg.taesd.opt() == null) continue;

        var labels: std.ArrayList([]const u8) = .empty;
        var side_notes: std.ArrayList([]const u8) = .empty;
        if (bundled) {
            labels.append(arena, "bundled (in the checkpoint)") catch return;
            side_notes.append(arena, "") catch return;
        }
        var in_list = false;
        for (cands) |ci| {
            labels.append(arena, cat.entries[ci].stem()) catch return;
            side_notes.append(arena, whereNote(arena, &cat.entries[ci])) catch return;
            if (selection.sameRef(cat, cat.entries[ci].path, slot.field(cfg).slice())) in_list = true;
        }
        labels.append(arena, "none") catch return;
        labels.append(arena, other_file) catch return;
        side_notes.append(arena, "") catch return;
        side_notes.append(arena, "") catch return;

        var label: []const u8 = "none";
        var warn = false;
        switch (selection.sideState(cfg, cat, slot)) {
            .bundled => label = "bundled (in the checkpoint)",
            .none => warn = slot.component() != null, // a required piece with nothing supplying it
            .file => |p| {
                label = if (in_list) cat.refName(p) else arena.print("{s} (not in a model folder)", .{cat.refName(p)}) catch cat.refName(p);
            },
        }
        const target: PickTarget = switch (slot) {
            .text_encoder => .text_encoder,
            .text_encoder_2 => .text_encoder_2,
            .vae => .vae,
            .taesd => .taesd,
        };
        if (notedRow(@tagName(slot), slot.label(), label, labels.items, side_notes.items, warn)) |i| {
            const first_cand: usize = if (bundled) 1 else 0;
            if (bundled and i == 0) {
                selection.chooseSide(cfg, cat, slot, config.choice_bundled);
            } else if (i == first_cand + cands.len) {
                selection.chooseSide(cfg, cat, slot, config.choice_none);
            } else if (i == first_cand + cands.len + 1) {
                openFileDialog(target, &checkpoint_sdl, slot.field(cfg));
            } else selection.chooseSide(cfg, cat, slot, cat.entries[cands[i - first_cand]].path);
        }
    }
    loraRows(cfg, ck.family);
}

/// The LoRA list: one row per sidecar that is on, plus an add dropdown.
///
/// Not a `Slot` row. A slot has one value and a right answer to adopt when the
/// user has picked nothing; LoRAs are a list whose correct default is empty, and
/// the dial is per file. The whole section is hidden when the family has no
/// sidecar path and nothing is configured for it, since an empty row is a
/// question with no answer.
/// The LoRA row whose schedule editor is open.
var g_lora_editing: ?usize = null;

fn loraRows(cfg: *config.Config, fam: selection.Family) void {
    const arena = dvui.currentWindow().arena();
    const cat = &g_u.cat;
    const cands = cat.lorasFor(arena, fam) catch return;
    const on = selection.lorasForFamily(cfg, fam);
    if (cands.len == 0 and on.len == 0) return;

    section("LoRAs");
    help("Low-rank sidecars, applied beside the model's own weights rather than " ++
        "merged into them, so strength stays a dial and nothing is rewritten. " ++
        "Several stack; their effects add, so the order does not matter. " ++
        "Changing a strength does not reload the model, adding or removing one does.");

    // Copy out first: the rows below mutate `cfg.loras`, which would leave the
    // filtered view mid-iteration pointing at shifted entries.
    var rows: std.ArrayList(config.FamilyLora) = .empty;
    for (on) |l| rows.append(arena, l) catch return;
    // The steps a render at these defaults takes, which the schedule chips name.
    const levels = lora_schedule.levelsFor(arena, fam, cfg.width, cfg.height, cfg.steps, pipeline_map.toPipelineScheduler(cfg.scheduler));

    for (rows.items, 0..) |l, ri| {
        const path = l.path.slice();
        // Ours, written by the studio or below; unreadable shows as every step.
        var sched = lora_schedule.Schedule.parse(l.schedule.slice()) catch .always;
        var item = dvui.box(@src(), .{ .dir = .vertical }, .{ .id_extra = ri, .expand = .horizontal });
        defer item.deinit();
        var row = dvui.box(@src(), .{ .dir = .horizontal }, .{ .expand = .horizontal, .padding = .{ .x = 4, .y = 3 } });

        var enabled = l.enabled;
        if (dvui.checkbox(@src(), &enabled, null, .{ .gravity_y = 0.5 })) {
            if (cfg.familyLoraMut(selection.familyKey(fam), path)) |m| m.enabled = enabled;
        }
        // The file name, not the path: it sits next to a slider in a fixed width.
        const known = cat.find(path) != null;
        dvui.label(@src(), "{s}", .{cat.refName(path)}, .{
            .gravity_y = 0.5,
            .min_size_content = .{ .w = 240 },
            .max_size_content = .width(240),
            .color_text = if (known) null else .{ .color = style.C.amber },
        });

        var strength = l.strength;
        if (dvui.sliderEntry(@src(), "{d:0.2}", .{ .value = &strength, .min = -1.0, .max = 2.0, .interval = 0.05 }, .{
            .gravity_y = 0.5,
            .min_size_content = .{ .w = 130 },
        })) {
            if (cfg.familyLoraMut(selection.familyKey(fam), path)) |m| m.strength = strength;
        }
        if (lora_schedule.chip(@src(), ri, sched, levels)) {
            g_lora_editing = if (g_lora_editing == ri) null else ri;
        }
        const removed = dvui.button(@src(), "Remove", .{}, .{ .gravity_y = 0.5, .margin = .{ .x = 6 } });
        row.deinit();
        if (removed) {
            cfg.removeFamilyLora(selection.familyKey(fam), path);
            g_lora_editing = null;
            continue;
        }
        if (g_lora_editing == ri and lora_schedule.editor(@src(), ri, &sched, levels)) {
            if (cfg.familyLoraMut(selection.familyKey(fam), path)) |m| {
                var tb: [config.max_lora_schedule]u8 = undefined;
                m.schedule.set(lora_schedule.text(&tb, sched));
            }
        }
    }

    // Only what is not already on, so the dropdown never offers a duplicate.
    var labels: std.ArrayList([]const u8) = .empty;
    var lora_notes: std.ArrayList([]const u8) = .empty;
    var paths: std.ArrayList([]const u8) = .empty;
    for (cands) |ci| {
        const e = &cat.entries[ci];
        if (selection.loraListed(cfg, cat, fam, e.path)) continue;
        const info = e.lora.?.info;
        labels.append(arena, arena.print("{s}  ({d} weights, rank {d})", .{ e.stem(), info.targets, info.rank }) catch e.stem()) catch return;
        lora_notes.append(arena, whereNote(arena, e)) catch return;
        paths.append(arena, e.path) catch return;
    }
    const full = selection.loraCount(cfg, fam) >= config.max_family_loras;
    if (labels.items.len == 0 and !full) return;
    if (full) {
        help("The LoRA table is full; remove one to add another.");
        return;
    }
    if (notedRow("image/lora-add", "Add LoRA", "choose…", labels.items, lora_notes.items, false)) |i| {
        _ = cfg.addFamilyLora(selection.familyKey(fam), paths.items[i]);
    }
}

/// A directory row: a typed path plus a native folder-select dialog.
fn dirRow(label: []const u8, pb: *config.PathBuf) void {
    var row = dvui.box(@src(), .{ .dir = .horizontal }, .{ .id_extra = idFor(label), .expand = .horizontal, .padding = .{ .x = 4, .y = 3 } });
    defer row.deinit();

    dvui.label(@src(), "{s}", .{label}, .{ .gravity_y = 0.5, .min_size_content = .{ .w = 150 } });

    var te = dvui.textEntry(@src(), .{
        .text = .{ .buffer = &pb.data },
        .placeholder = "saving disabled",
    }, .{ .expand = .horizontal, .gravity_y = 0.5 });
    te.deinit();

    if (dvui.button(@src(), "Browse…", .{}, .{ .gravity_y = 0.5, .margin = .{ .x = 4 } }) and !g_dialog_open) {
        g_dialog_open = true;
        var dir_buf: [config.max_path]u8 = undefined;
        SDLBackend.c.SDL_ShowOpenFolderDialog(
            dialogCallback,
            @ptrCast(pb),
            g_window,
            startDir(&dir_buf, pb),
            false, // single selection
        );
    }
    if (dvui.button(@src(), "Clear", .{}, .{ .gravity_y = 0.5 })) {
        pb.set("");
    }
}

// ── Checkpoint inspection panel ───────────────────────────────────────────────
// What the configured diffusion files actually are, shown under the path rows so
// the user finds out here rather than from a failed image. Purely informational:
// it never blocks Apply and never edits the config, `pipeline.Session.init` is
// the authority, and `model_spec` mirrors just enough of it to give a preview
// (see that module's advisory warning).

/// A `...` / `• ...` status line. Colored by severity so the two problem kinds
/// (something is missing, something will refuse to load) stand out from the
/// several ordinary "this is what you have" lines.
fn statusLine(text: []const u8, err: bool) void {
    const theme = dvui.themeGet();
    // `err.fill` is the theme's alarm color (what a dangerous button is painted
    // with); `err.text` is the text drawn ON it, so it would be invisible here.
    const color = if (err) (theme.err.fill orelse theme.text) else theme.text;
    var tl = dvui.textLayout(@src(), .{}, .{
        .id_extra = idFor(text),
        .expand = .horizontal,
        .padding = .{ .x = 12, .h = 2 },
        .color_text = .{ .color = color },
    });
    defer tl.deinit();
    tl.addText(text, .{});
}

/// Same, for a line that needs formatting. `buf` is the caller's scratch.
fn statusFmt(buf: []u8, comptime fmt: []const u8, args: anytype, err: bool) void {
    statusLine(std.mem.print(buf, fmt, args) catch fmt, err);
}

fn checkpointPanel(cfg: *config.Config) void {
    if (!g_spec_ready) return;
    const path = cfg.diffusion_model.opt() orelse return;

    var buf: [512]u8 = undefined;
    const probe = g_primary_cache.primary(path);
    const info = switch (probe) {
        .unset => return,
        .failed => |err| {
            statusFmt(&buf, "could not read this checkpoint: {t}", .{err}, true);
            if (err == error.UnknownArchitecture) statusLine(
                "  Its tensor names match no architecture this build knows " ++
                    "(supported: krea2 flow-matching DiT, SD1.5 and SDXL UNets).",
                true,
            );
            return;
        },
        .ok => |i| i,
    };

    const t = model_spec.traits(info.family);
    statusFmt(&buf, "• Architecture: {s}", .{t.label}, false);

    // What the primary file carries, and what the overrides add. An override is
    // reported even when the checkpoint has its own copy, that is the case where
    // knowing which one wins actually matters.
    const te_set = cfg.text_encoder.opt();
    const te2_set = cfg.text_encoder_2.opt();
    const vae_set = cfg.vae.opt();
    if (info.isComplete()) {
        statusLine("• This checkpoint bundles every piece it needs — no other files required.", false);
    } else {
        statusFmt(&buf, "• This checkpoint contains: denoiser{s}{s}{s}", .{
            if (info.contents.conditioner) " + text encoder" else "",
            if (t.dual_conditioner and info.contents.conditioner2) " + text encoder 2" else "",
            if (info.contents.decoder) " + VAE" else "",
        }, false);
    }
    if (te_set != null and info.contents.conditioner)
        statusLine("• Text encoder override set: it replaces the one in the checkpoint.", false);
    if (te2_set != null and t.dual_conditioner and info.contents.conditioner2)
        statusLine("• Text encoder 2 override set: it replaces the one in the checkpoint.", false);
    // A second-tower path set for an architecture that has no second tower is
    // silently unused by the pipeline; say so rather than let it look effective.
    if (te2_set != null and !t.dual_conditioner)
        statusFmt(&buf, "• Text encoder 2 is ignored: {s} has a single text encoder.", .{t.label}, false);
    if (vae_set != null and info.contents.decoder)
        statusLine("• VAE override set: it replaces the one in the checkpoint.", false);

    const miss = model_spec.missing(info, .{
        .conditioner = te_set != null,
        .conditioner2 = te2_set != null,
        .decoder = vae_set != null,
    });
    if (miss.conditioner) statusLine("No text encoder: this checkpoint has none, and no override is set.", true);
    if (miss.conditioner2) statusLine(
        "No second text encoder: SDXL needs both CLIP towers, this checkpoint " ++
            "carries only the first, and no override is set.",
        true,
    );
    if (miss.decoder) statusLine("No VAE: this checkpoint has none, and no override is set.", true);

    // An override that does not hold what it is being asked for. This is the trap
    // that catches an upgrade in particular: switch the primary checkpoint to a
    // bundled SD1.5 file and leave krea2's encoder path set, and the resolver
    // (rightly) prefers the explicit file, opens krea2's qwen3 encoder, hunts for
    // CLIP's tensors in it and reports `ComponentNotInCheckpoint`, an error that
    // names neither the file nor the reason. Say it here instead.
    //
    // Reported, never enforced: silently ignoring a path the user set would be a
    // worse failure than a loud one, and the probe names are only a mirror of the
    // pipeline's (see model_spec's advisory note).
    if (te_set) |p| switch (g_te_cache.side(p, info.family)) {
        .failed => |err| statusFmt(&buf, "the text encoder override could not be read: {t}", .{err}, true),
        .ok => |i| if (!i.contents.conditioner) statusFmt(
            &buf,
            "the text encoder override holds no {s} text encoder. Clear it, or the load will fail.",
            .{t.label},
            true,
        ),
        .unset => {},
    };
    if (te2_set) |p| if (t.dual_conditioner) switch (g_te2_cache.side(p, info.family)) {
        .failed => |err| statusFmt(&buf, "the second text encoder override could not be read: {t}", .{err}, true),
        .ok => |i| if (!i.contents.conditioner2) statusFmt(
            &buf,
            "the second text encoder override holds no {s} OpenCLIP tower. Clear it, or the load will fail.",
            .{t.label},
            true,
        ),
        .unset => {},
    };
    if (vae_set) |p| switch (g_vae_cache.side(p, info.family)) {
        .failed => |err| statusFmt(&buf, "the VAE override could not be read: {t}", .{err}, true),
        .ok => |i| if (!i.contents.decoder) statusFmt(
            &buf,
            "the VAE override holds no {s} decoder. Clear it, or the load will fail.",
            .{t.label},
            true,
        ),
        .unset => {},
    };

    // Backend compatibility. Every architecture runs on every backend today, so
    // this normally says nothing, it stays because "which backends" is a
    // per-family fact (it was cpu-only for the SD family until its device kernels
    // landed) and the next architecture will arrive CPU-first.
    if (pipeline_map.explicitBackend(cfg.diff_backend)) |want| if (!t.supports(want)) statusFmt(
        &buf,
        "{s} has no kernels for the {t} backend — pick another below, " ++
            "or generation will fail to load.",
        .{ t.label, cfg.diff_backend },
        true,
    );

    statusFmt(&buf, "• Suggested defaults for this architecture: {d}x{d}, {d} steps, CFG {d:.1}.", .{
        t.width, t.height, t.steps, t.cfg,
    }, false);
}

fn numRow(label: []const u8, buf: []u8) void {
    var row = dvui.box(@src(), .{ .dir = .horizontal }, .{ .id_extra = idFor(label), .expand = .horizontal, .padding = .{ .x = 4, .y = 3 } });
    defer row.deinit();
    dvui.label(@src(), "{s}", .{label}, .{ .gravity_y = 0.5, .min_size_content = .{ .w = 150 } });
    // A single-line textEntry with no max_size_content is clamped to its
    // min_size_content, so the height MUST be set here or the box collapses
    // flat (dvui forces max = min for single-line entries).
    var te = dvui.textEntry(@src(), .{ .text = .{ .buffer = buf } }, .{ .gravity_y = 0.5, .min_size_content = .{ .w = 120, .h = 20 } });
    te.deinit();
}

