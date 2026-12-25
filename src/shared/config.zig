//! Persistent tp-gui settings: model paths and image-generation defaults.
//!
//! Stored as a JSON document under the platform config dir
//! (`~/.config/tp-gui/config` on Linux), resolved via the `known-folders`
//! package. Serialization is derived directly from the `Config` struct by
//! `std.json`, there is no per-field marshalling to keep in sync; add a field
//! (with a default) and it round-trips automatically. Every setting has a sane
//! default, so a missing or partial file reads back cleanly (unknown keys are
//! ignored, missing keys fall back to the struct default), the GUI degrades
//! gracefully when a model is unset (see `PathBuf.opt`, which reports an empty
//! path as "not configured").
//!
//! Legacy migration: older builds wrote a flat `key = value` text file. `load`
//! tries JSON first and, if that fails, falls back to the old line parser
//! (`apply`) and immediately rewrites the file as JSON, so an existing config
//! upgrades in place on the first launch of a new build.
//!
//! Path fields double as dvui text-entry buffers: the fixed `PathBuf.data`
//! array is what the config view binds to, so there is no separate edit state
//! to keep in sync. Fixed-buffer types (`TextBuf`, `PresetList`) carry their
//! own `jsonStringify`/`jsonParse` so they (de)serialize as a plain string /
//! variable-length array rather than a raw byte/element array.
const std = @import("std");
const repeat = @import("TensorPencil").strings.repeat;
const builtin = @import("builtin");
const known_folders = @import("known-folders");
const link = @import("serve").link;
const framing = @import("framing.zig");

const Environ = std.process.Environ.Map;

pub const app_dir = "tp-gui";
pub const file_name = "config";

/// Max path length for a model file (also the text-entry buffer capacity).
pub const max_path = 1024;
/// Capacity for the editable system prompt.
pub const max_prompt = 8192;

/// A new settings file's system prompt. Clearing it sends none, so a template's
/// own default applies. Stays tool-agnostic: chat.zig appends the image-tool
/// instructions when a diffusion model is configured.
pub const default_system_prompt = "You are a helpful assistant.";

/// Which workload gets VRAM preference when chat and image generation compete
/// for the card. `chat` keeps the LLM resident and streams
/// diffusion in the leftover VRAM; `image` evicts LLM layers to the CPU (only as
/// many as needed) so the image model fits resident, then migrates them back
/// once the image queue drains.
/// Live-preview method for image generation.
pub const Preview = enum(u8) {
    none,
    latent2rgb,
    taesd,

    pub fn label(self: Preview) []const u8 {
        return switch (self) {
            .none => "None",
            .latent2rgb => "latent2rgb (fast)",
            .taesd => "TAESD (default)",
        };
    }

    fn fromStr(s: []const u8) ?Preview {
        inline for (@typeInfo(Preview).@"enum".field_names, @typeInfo(Preview).@"enum".field_values) |name, value| {
            if (std.mem.eql(u8, s, name)) return @fromBackingInt(value);
        }
        return null;
    }
};

/// Resolution of the live TAESD preview, as a fraction of the latent grid. A
/// smaller fraction decodes faster (fewer pixels through the approx-VAE) but is
/// blurrier; `full` decodes the whole latent for the sharpest preview. Maps to
/// `pipeline.Options.preview_ds` (the latent-resolution divisor).
pub const TaesdSize = enum(u8) {
    sixth,
    quarter,
    half,
    full,

    pub fn label(self: TaesdSize) []const u8 {
        return switch (self) {
            .sixth => "1/6 latent (fastest)",
            .quarter => "1/4 latent",
            .half => "1/2 latent",
            .full => "Full latent (sharpest)",
        };
    }

    /// Latent-resolution divisor fed to the preview decode.
    pub fn divisor(self: TaesdSize) usize {
        return switch (self) {
            .sixth => 6,
            .quarter => 4,
            .half => 2,
            .full => 1,
        };
    }

    fn fromStr(s: []const u8) ?TaesdSize {
        inline for (@typeInfo(TaesdSize).@"enum".field_names, @typeInfo(TaesdSize).@"enum".field_values) |name, value| {
            if (std.mem.eql(u8, s, name)) return @fromBackingInt(value);
        }
        return null;
    }
};

/// Which prompt dialect the prompt boxes are written in. Load-neutral: it changes how
/// the next image's prompt is parsed, not what is loaded.
///
/// Switching this changes the image for the SAME prompt text, `(x:1.2)` multiplies
/// under A1111 and replaces under ComfyUI, `[x]` de-emphasizes under one and is literal
/// text under the other. See `core/prompt_a1111.zig`.
pub const PromptSyntax = enum(u8) {
    comfy,
    a1111,

    pub fn label(self: PromptSyntax) []const u8 {
        return switch (self) {
            .comfy => "ComfyUI (default)",
            .a1111 => "AUTOMATIC1111",
        };
    }

    fn fromStr(s: []const u8) ?PromptSyntax {
        inline for (@typeInfo(PromptSyntax).@"enum".field_names, @typeInfo(PromptSyntax).@"enum".field_values) |name, value| {
            if (std.mem.eql(u8, s, name)) return @fromBackingInt(value);
        }
        return null;
    }
};

/// Whether a token's encoder taps each get their own noise draw or share one.
///
/// Decides whether the noise erodes the prompt or shifts it. krea2 collapses a
/// token's 12 taps with a signed weight, so independent per-tap draws destroy that
/// structure and the model falls back to its prior; one shared draw moves the
/// embedding coherently and the content survives.
pub const CondShape = enum(u8) {
    shared,
    independent,

    pub fn label(self: CondShape) []const u8 {
        return switch (self) {
            .shared => "Shared (shifts)",
            .independent => "Independent (erodes)",
        };
    }

    fn fromStr(s: []const u8) ?CondShape {
        inline for (@typeInfo(CondShape).@"enum".field_names, @typeInfo(CondShape).@"enum".field_values) |name, value| {
            if (std.mem.eql(u8, s, name)) return @fromBackingInt(value);
        }
        return null;
    }
};

/// How an A1111 attention weight reaches the hidden states. Meaningless under the
/// ComfyUI dialect, which has exactly one form.
pub const Emphasis = enum(u8) {
    original,
    no_norm,
    ignore,

    pub fn label(self: Emphasis) []const u8 {
        return switch (self) {
            .original => "Original (restore chunk mean)",
            .no_norm => "No norm (better for SDXL)",
            .ignore => "Ignore (strip weights)",
        };
    }

    fn fromStr(s: []const u8) ?Emphasis {
        inline for (@typeInfo(Emphasis).@"enum".field_names, @typeInfo(Emphasis).@"enum".field_values) |name, value| {
            if (std.mem.eql(u8, s, name)) return @fromBackingInt(value);
        }
        return null;
    }
};

/// Whose sampling conventions to reproduce, a separate axis from `PromptSyntax`,
/// which is about the prompt text. See `pipeline.Compat`.
///
/// Switching this changes the image for the same seed, and more drastically than any
/// other setting here: A1111 draws its noise from NVIDIA's Philox rather than torch's CPU
/// generator, so the seed does not merely shift the result, it starts somewhere else
/// entirely. The two sampling-convention differences that ride along with it (initial
/// noise scale, fractional vs trained timestep) are worth ~9 dB and ~25 dB.
pub const Compat = enum(u8) {
    comfy,
    a1111,

    pub fn label(self: Compat) []const u8 {
        return switch (self) {
            .comfy => "ComfyUI (default)",
            .a1111 => "AUTOMATIC1111 (Philox noise)",
        };
    }

    fn fromStr(s: []const u8) ?Compat {
        inline for (@typeInfo(Compat).@"enum".field_names, @typeInfo(Compat).@"enum".field_values) |name, value| {
            if (std.mem.eql(u8, s, name)) return @fromBackingInt(value);
        }
        return null;
    }
};

/// Sampler for image generation. Mirrors `sampler.Kind`; kept here (like `Backend`)
/// so the config data model stays free of an engine dependency, with `pipeline_map.zig`
/// mapping it across.
///
/// Each is ComfyUI's sampler of that name, reproduced rather than merely repeatable
/// here, so the same seed gives the same image only through the same one. Two axes the
/// label spells out because they cost the user something:
///
///  - the ancestral and SDE ones draw noise as they go, so `eta` / `s_noise` mean
///    something (left at ComfyUI's 1.0; the CLI's `--eta` / `--s-noise` can override);
///  - the ones marked 2 or 3 evals/step run the model that many times per step, so
///    the same step count is that multiple of the render time.
pub const Sampler = enum(u8) {
    euler,
    euler_ancestral,
    heun,
    dpm_2,
    dpm_2_ancestral,
    dpmpp_2s_ancestral,
    dpmpp_sde,
    dpmpp_2m,
    dpmpp_2m_sde,
    dpmpp_2m_sde_heun,
    dpmpp_3m_sde,
    ddim,
    lms,
    ipndm,
    ipndm_v,
    deis,
    heunpp2,
    res_multistep,
    res_multistep_ancestral,
    er_sde,
    uni_pc,
    uni_pc_bh2,
    exp_heun_2_x0,
    ddpm,
    lcm,
    gradient_estimation,
    seeds_2,
    seeds_3,
    sa_solver,

    pub fn label(self: Sampler) []const u8 {
        return switch (self) {
            .euler => "Euler (default)",
            .euler_ancestral => "Euler ancestral",
            .heun => "Heun (2 evals/step)",
            .dpm_2 => "DPM2 (2 evals/step)",
            .dpm_2_ancestral => "DPM2 ancestral (2 evals/step)",
            .dpmpp_2s_ancestral => "DPM++ 2S ancestral (2 evals/step)",
            .dpmpp_sde => "DPM++ SDE (2 evals/step)",
            .dpmpp_2m => "DPM++ 2M",
            .dpmpp_2m_sde => "DPM++ 2M SDE",
            .dpmpp_2m_sde_heun => "DPM++ 2M SDE Heun",
            .dpmpp_3m_sde => "DPM++ 3M SDE",
            .ddim => "DDIM (same as Euler)",
            .lms => "LMS",
            .ipndm => "iPNDM",
            .ipndm_v => "iPNDM-v",
            .deis => "DEIS",
            .heunpp2 => "Heun++ (3 evals/step)",
            .res_multistep => "RES multistep",
            .res_multistep_ancestral => "RES multistep ancestral",
            .er_sde => "ER-SDE",
            .uni_pc => "UniPC",
            .uni_pc_bh2 => "UniPC bh2",
            .exp_heun_2_x0 => "Exp Heun 2 x0 (2 evals/step)",
            .ddpm => "DDPM",
            .lcm => "LCM",
            .gradient_estimation => "Gradient estimation",
            .seeds_2 => "SEEDS-2 (2 evals/step)",
            .seeds_3 => "SEEDS-3 (3 evals/step)",
            .sa_solver => "SA-Solver",
        };
    }

    fn fromStr(s: []const u8) ?Sampler {
        inline for (@typeInfo(Sampler).@"enum".field_names, @typeInfo(Sampler).@"enum".field_values) |name, value| {
            if (std.mem.eql(u8, s, name)) return @fromBackingInt(value);
        }
        return null;
    }
};

/// How the studio expresses image size: the composer's aspect-ratio + megapixel
/// pair, or plain pixels. Two ways of naming ONE per-render value -- switching
/// converts rather than resetting, so the size never jumps when you toggle.
pub const StudioSizeMode = enum {
    framing,
    exact,

    pub fn label(self: StudioSizeMode) []const u8 {
        return switch (self) {
            .framing => "ratio + MP",
            .exact => "width × height",
        };
    }
};

/// Where the sampling steps go. Mirrors `schedule.Scheduler` plus a `default` member
/// the engine enum does not need: the default differs per architecture (`simple` for
/// krea2, `normal` for the SD family), so "leave it to the model" is a real choice a
/// user has to be able to express, and it is what every render used before this became
/// selectable.
pub const Scheduler = enum(u8) {
    default,
    normal,
    karras,
    exponential,
    sgm_uniform,
    simple,
    ddim_uniform,
    beta,
    linear_quadratic,
    kl_optimal,
    reference,
    turbo,

    pub fn label(self: Scheduler) []const u8 {
        return switch (self) {
            .default => "Model default",
            .normal => "Normal",
            .karras => "Karras",
            .exponential => "Exponential",
            .sgm_uniform => "SGM Uniform",
            .simple => "Simple",
            .ddim_uniform => "DDIM Uniform (step count may differ)",
            .beta => "Beta (step count may differ)",
            .linear_quadratic => "Linear Quadratic",
            .kl_optimal => "KL Optimal",
            .reference => "Reference pipeline",
            .turbo => "Turbo (fixed sigmas)",
        };
    }

    fn fromStr(s: []const u8) ?Scheduler {
        inline for (@typeInfo(Scheduler).@"enum".field_names, @typeInfo(Scheduler).@"enum".field_values) |name, value| {
            if (std.mem.eql(u8, s, name)) return @fromBackingInt(value);
        }
        return null;
    }
};

/// Compute backend. Mirrors `pipeline.Backend`, plus `auto`, which the machine
/// running the engine resolves from its own devices (`pipeline.detectBackend`);
/// kept here so the config data model stays free of an engine dependency
/// (`pipeline_map` maps it across). New values go last: the wire carries the number.
pub const Backend = enum(u8) {
    cpu,
    vulkan,
    zig_cuda,
    cuda,
    auto,

    fn fromStr(s: []const u8) ?Backend {
        inline for (@typeInfo(Backend).@"enum".field_names, @typeInfo(Backend).@"enum".field_values) |name, value| {
            if (std.mem.eql(u8, s, name)) return @fromBackingInt(value);
        }
        return null;
    }
};

pub const ReasoningEffort = enum(u8) {
    low,
    medium,
    high,

    fn fromStr(s: []const u8) ?ReasoningEffort {
        return std.meta.stringToEnum(ReasoningEffort, s);
    }
};

/// KV-cache element storage type for the chat LLM. `f32` is the default and
/// bit-exact; `f16` halves the KV footprint (VRAM) and `q8_0` (ggml 34-byte
/// blocks) roughly quarters it, each at a small precision cost (output is not
/// identical to f32). Mirrors `kv_cache.KvDtype` in the library; mapped to it
/// in `app.buildSession`. Changing it rebuilds the KV context (weights stay
/// resident), see `ctxReloadEql`.
/// How checkpoint bytes are read. Mirrors `core/safetensors.zig`'s `ReadMode`
/// (this module is deliberately std-only, so the enum is duplicated rather than
/// imported); `app` translates it to the global. Takes effect on the next model
/// load, it governs loading, so nothing resident changes.
pub const WeightRead = enum(u8) {
    pread,
    mmap,
    buffered,

    fn fromStr(s: []const u8) ?WeightRead {
        inline for (@typeInfo(WeightRead).@"enum".field_names, @typeInfo(WeightRead).@"enum".field_values) |name, value| {
            if (std.mem.eql(u8, s, name)) return @fromBackingInt(value);
        }
        return null;
    }
};

pub const KvDtype = enum(u8) {
    f32,
    f16,
    q8_0,

    fn fromStr(s: []const u8) ?KvDtype {
        inline for (@typeInfo(KvDtype).@"enum".field_names, @typeInfo(KvDtype).@"enum".field_values) |name, value| {
            if (std.mem.eql(u8, s, name)) return @fromBackingInt(value);
        }
        return null;
    }
};

/// Gemma-4 (gemma4v) vision token budget, Google's `gemma4_vision_token_budget`
/// ladder. The image is resized (aspect-preserving, no crop/pad) so its
/// post-merge token count targets this many; more tokens = more spatial detail
/// and more compute. Ignored by non-gemma4v mmprojs.
pub const VisionBudget = enum(u8) {
    low,
    medium,
    high,
    ultra,
    max,

    /// nMax token target; keep in sync with `models.gemma4v_vit.Budget`.
    pub fn tokens(self: VisionBudget) usize {
        return switch (self) {
            .low => 70,
            .medium => 140,
            .high => 280,
            .ultra => 560,
            .max => 1120,
        };
    }

    fn fromStr(s: []const u8) ?VisionBudget {
        inline for (@typeInfo(VisionBudget).@"enum".field_names, @typeInfo(VisionBudget).@"enum".field_values) |name, value| {
            if (std.mem.eql(u8, s, name)) return @fromBackingInt(value);
        }
        return null;
    }
};

/// VAE decode-path override for image generation. `auto` is the adaptive chain
/// (whole-image -> GPU-tiled -> CPU-tiled with OOM fallback); the others force the
/// starting strategy but still degrade gracefully on OOM (see pipeline.zig).
pub const VaeDecode = enum(u8) {
    auto,
    whole,
    gpu_tiled,
    cpu_tiled,

    fn fromStr(s: []const u8) ?VaeDecode {
        inline for (@typeInfo(VaeDecode).@"enum".field_names, @typeInfo(VaeDecode).@"enum".field_values) |name, value| {
            if (std.mem.eql(u8, s, name)) return @fromBackingInt(value);
        }
        return null;
    }
};

/// One component's activation-precision dial (`pipeline.precision`): `auto` starts at
/// the family's dtype and widens after a non-finite forward; a dtype is run as chosen,
/// and a non-finite forward then fails the render.
pub const Precision = enum(u8) {
    auto,
    f32,
    f16,
    bf16,

    fn fromStr(s: []const u8) ?Precision {
        return std.meta.stringToEnum(Precision, s);
    }
};

/// LLM sampling controls, mirroring the library's `llm.sample.Params` field
/// for field (kept engine-free here, `chat.samplingParams` maps it across).
/// Applied LIVE: a change (or a loaded preset) takes effect on the next chat
/// turn, never a reload.
pub const Sampling = struct {
    /// 0 = greedy; otherwise logits are divided by this.
    temperature: f32 = 0.7,
    /// Keep only the k highest logits (0 = no limit).
    top_k: usize = 20,
    /// Nucleus: smallest cumulative-probability prefix >= top_p (1 = off).
    top_p: f32 = 0.8,
    /// Drop candidates below min_p times the top candidate's probability (0 = off).
    min_p: f32 = 0.0,
    /// Divide a recently-seen token's positive logit by this (1 = off).
    repeat_penalty: f32 = 1.0,
    /// How many trailing context tokens the penalties look at (0 = off).
    repeat_last_n: usize = 64,
    /// Flat logit penalty for every token in the recent window (0 = off).
    presence_penalty: f32 = 0.0,
    /// Per-occurrence logit penalty (0 = off).
    frequency_penalty: f32 = 0.0,
};

/// Named sampling presets, stored inline in the config file (one `preset = ...`
/// line each, `name|temperature|top_k|top_p|min_p|repeat_penalty|repeat_last_n|
/// presence|frequency`). Fixed-capacity so the Config stays a plain value type.
pub const max_presets = 16;
/// Longest weight-noise curve expression. Matches `cuda.WeightNoise.max_expr`.
pub const max_noise_curve = 192;

pub const max_preset_name = 48;

pub const Preset = struct {
    name: TextBuf(max_preset_name) = .{},
    sampling: Sampling = .{},
};

/// Saved named system prompts (`sys_prompts.slice()`). The *active* prompt is
/// `Config.system_prompt`; these are just a library the user loads from /
/// saves to (see the "System prompt" section of the settings view).
pub const max_sys_prompts = 16;
pub const max_sys_prompt_name = 48;

pub const SysPrompt = struct {
    name: TextBuf(max_sys_prompt_name) = .{},
    text: TextBuf(max_prompt) = .{},
};

/// Saved named weight-noise curves (`noise_curves.slice()`). The *active* curve is
/// `Config.weight_noise_curve`; these are a library to flip between, exactly like
/// `presets` and `sys_prompts`. The composer's dropdown reads this list.
pub const max_noise_curves = 16;

pub const NoiseCurve = struct {
    name: TextBuf(max_preset_name) = .{},
    curve: TextBuf(max_noise_curve) = .{},
};

/// The SHAPES a fresh config ships with, so the dropdown is useful before anyone
/// has written an expression. All of them are written in `a` so the amount knob
/// governs them; the amplitude is not baked in, which is what collapses what used
/// to be "front" and "front-hard" into one shape at two amounts.
///
/// `late (corrupts)` is here on purpose: it is the counter-example that makes the
/// measured result legible: at a matched amount it corrupts tokens where the
/// front-loaded shapes stay fluent.
///
/// The same five strings are `noise_curve.documented_shapes` (which is where they
/// are checked to parse, this file having no evaluator) and appear in tp-llm's
/// `--weight-noise` help. Keep the three in step.
const builtin_curves = [_]struct { []const u8, []const u8 }{
    .{ "flat", "a" },
    .{ "front", "a*(1-t)^2" },
    .{ "front steep", "a*(1-t)^4" },
    .{ "first 40%", "max(0, a*(1-t/0.4))" },
    .{ "bell", "a*sin(pi*t)^2" },
    .{ "late (corrupts)", "a*t^2" },
};

fn defaultNoiseCurves() NoiseCurveList {
    var list: NoiseCurveList = .{};
    for (builtin_curves) |c| {
        list.items[list.count].name.set(c[0]);
        list.items[list.count].curve.set(c[1]);
        list.count += 1;
    }
    return list;
}

/// The prompt a text-to-image model reads best: comma-separated tags (CLIP
/// models trained on booru captions) or plain sentences (the LLM-encoded DiTs).
pub const PromptStyle = enum { tags, prose };

/// Saved expanders (`expanders.slice()`): the system prompts the studio's Expand
/// mode hands the LLM to turn an idea into an image prompt. Kept apart from
/// `sys_prompts`, which are the chat's. Edited in Settings; the studio picks one.
pub const max_expanders = 12;
/// Longest expander text. Smaller than `max_prompt` because the library is held
/// by value in `Config`, whose size the settings parse pays for per field.
pub const max_expander_text = 2048;

pub const Expander = struct {
    name: TextBuf(max_preset_name) = .{},
    text: TextBuf(max_expander_text) = .{},
    /// Which models it writes for; the studio's automatic pick matches this
    /// against the loaded model's `model_spec.Traits.prompt_style`.
    style: PromptStyle = .prose,
};

/// What a fresh config ships with: two of each style, a fuller and a shorter one.
/// None asks for quality words ("masterpiece", "8k"): those belong in the prefix
/// the user writes once, not in every expansion.
const builtin_expanders = [_]struct { []const u8, PromptStyle, []const u8 }{
    .{
        "Tags, detailed", .tags,
        "You write prompts for an image model that reads comma-separated tags. " ++
            "Turn the idea you are given into one line of 20 to 35 short, concrete tags, " ++
            "in this order: the subject, their pose and action, clothing and details, " ++
            "the setting, lighting, camera framing, mood, and art medium. No sentences, " ++
            "no quality words, no tags for things that are not in the picture. " ++
            "Reply with the tags only.",
    },
    .{
        "Tags, concise", .tags,
        "You write prompts for an image model that reads comma-separated tags. " ++
            "Turn the idea you are given into one line of 8 to 15 short, concrete tags " ++
            "covering the subject, the setting, the lighting and the mood. No sentences " ++
            "and no quality words. Reply with the tags only.",
    },
    .{
        "Prose, cinematic", .prose,
        "You write prompts for an image model that reads natural language. Turn the " ++
            "idea you are given into a vivid description of one single image in three " ++
            "to five sentences: the subject and what they are doing, the setting, the " ++
            "light and time of day, the camera angle and lens, the mood and colour " ++
            "palette. Describe only what can be seen. Reply with the description only, " ++
            "with no title and no preamble.",
    },
    .{
        "Prose, plain", .prose,
        "You write prompts for an image model that reads natural language. Turn the " ++
            "idea you are given into one or two plain sentences saying exactly what is in " ++
            "the picture: the subject, what they are doing, and where. No embellishment " ++
            "and no style words. Reply with the description only.",
    },
};

fn defaultExpanders() ExpanderList {
    var list: ExpanderList = .{};
    for (builtin_expanders) |e| {
        list.items[list.count].name.set(e[0]);
        list.items[list.count].style = e[1];
        list.items[list.count].text.set(e[2]);
        list.count += 1;
    }
    return list;
}

/// A fixed-capacity list (`items[0..count]`). Kept as a value type (no
/// allocation) so `Config` stays a plain copyable value, but (de)serializes as
/// a variable-length JSON array of the live entries, a raw `[cap]T` would
/// emit/require exactly `cap` elements.
pub fn FixedList(comptime T: type, comptime cap: usize) type {
    return struct {
        const Self = @This();
        items: [cap]T = @splat(.{}),
        count: usize = 0,

        /// The live entries.
        pub fn slice(self: *const Self) []const T {
            return self.items[0..self.count];
        }

        pub fn jsonStringify(self: Self, jws: anytype) !void {
            try jws.write(self.items[0..self.count]);
        }

        pub fn jsonParse(allocator: std.mem.Allocator, source: anytype, options: std.json.ParseOptions) !Self {
            var list: Self = .{};
            if (.array_begin != try source.next()) return error.UnexpectedToken;
            while (true) {
                switch (try source.peekNextTokenType()) {
                    .array_end => {
                        _ = try source.next();
                        break;
                    },
                    else => {},
                }
                // Parse every element for type-checking, but drop any past capacity.
                const item = try std.json.innerParse(T, allocator, source, options);
                if (list.count < cap) {
                    list.items[list.count] = item;
                    list.count += 1;
                }
            }
            return list;
        }
    };
}

pub const PresetList = FixedList(Preset, max_presets);
pub const SysPromptList = FixedList(SysPrompt, max_sys_prompts);
pub const NoiseCurveList = FixedList(NoiseCurve, max_noise_curves);
pub const ExpanderList = FixedList(Expander, max_expanders);

/// A fixed-capacity, nul-terminated text buffer. `data` is handed directly to
/// dvui's `textEntry` as its backing store, so the buffer is the single source
/// of truth for the edited value (no separate edit state).
pub fn TextBuf(comptime cap: usize) type {
    return struct {
        const Self = @This();
        data: [cap]u8 = @splat(0),

        /// Comptime constructor for a default value (asserts it fits).
        pub fn lit(comptime s: []const u8) Self {
            comptime std.debug.assert(s.len < cap);
            var b: Self = .{};
            @memcpy(b.data[0..s.len], s);
            return b;
        }

        /// The current text (up to the first nul).
        pub fn slice(self: *const Self) []const u8 {
            return std.mem.sliceTo(&self.data, 0);
        }

        /// The value, or null when empty ("not configured").
        pub fn opt(self: *const Self) ?[]const u8 {
            const s = self.slice();
            return if (s.len == 0) null else s;
        }

        /// Replace the contents (truncated to capacity, always nul-terminated).
        pub fn set(self: *Self, s: []const u8) void {
            @memset(&self.data, 0);
            const n = @min(s.len, self.data.len - 1);
            @memcpy(self.data[0..n], s[0..n]);
        }

        /// Like `set`, but decodes `\n` / `\\` escapes, used for the multi-line
        /// system prompt, which is stored escaped on a single config line.
        pub fn setUnescaped(self: *Self, s: []const u8) void {
            @memset(&self.data, 0);
            var i: usize = 0;
            var j: usize = 0;
            while (i < s.len and j + 1 < self.data.len) {
                if (s[i] == '\\' and i + 1 < s.len) {
                    switch (s[i + 1]) {
                        'n' => {
                            self.data[j] = '\n';
                            i += 2;
                            j += 1;
                            continue;
                        },
                        '\\' => {
                            self.data[j] = '\\';
                            i += 2;
                            j += 1;
                            continue;
                        },
                        else => {},
                    }
                }
                self.data[j] = s[i];
                i += 1;
                j += 1;
            }
        }

        /// Serialize as a plain JSON string (the current text), not as a raw
        /// array of `cap` bytes.
        pub fn jsonStringify(self: Self, jws: anytype) !void {
            try jws.write(self.slice());
        }

        /// Parse from a JSON string, copying (truncated to capacity) into the
        /// fixed buffer, so the parsed `Config` owns no arena memory and stays
        /// a plain value type.
        pub fn jsonParse(allocator: std.mem.Allocator, source: anytype, options: std.json.ParseOptions) !Self {
            const s = try std.json.innerParse([]const u8, allocator, source, options);
            var b: Self = .{};
            b.set(s);
            return b;
        }
    };
}

pub const PathBuf = TextBuf(max_path);

/// One conditioning-steering term. Sized to match `wire.SteerSpec`, which is what
/// actually crosses to the host.
pub const max_steers = 4;
pub const max_steer_text = 96;
/// What a steering term's direction is measured from. See `pipeline.CondNoise.Contrast`.
pub const SteerMode = enum(u8) {
    prompt,
    empty,
    orthogonal,
    concat,

    /// Named for what it DOES, not for the arithmetic: the chip is two words wide and
    /// the difference a user cares about is whether their subject survives.
    pub fn label(self: SteerMode) []const u8 {
        return switch (self) {
            .prompt => "toward",
            .empty => "trait",
            .orthogonal => "add",
            .concat => "append",
        };
    }
};
pub const CondSteer = struct {
    text: TextBuf(max_steer_text) = .{},
    scale: f32 = 0,
    mode: SteerMode = .prompt,
};
pub const CondSteerList = FixedList(CondSteer, max_steers);

/// How a residual-stream direction is applied. See `dit.ActSteer.Op`.
pub const ActOp = enum(u8) {
    add,
    gain,

    pub fn label(self: ActOp) []const u8 {
        return switch (self) {
            .add => "add",
            .gain => "gain",
        };
    }
};

/// Folders the model catalog scans (recursively). A struct wrapper so
/// `FixedList`'s `T = .{}` default applies.
pub const max_model_dirs = 16;
pub const ModelDir = struct { path: PathBuf = .{} };
pub const ModelDirList = FixedList(ModelDir, max_model_dirs);

/// What a remembered side-file slot may hold besides a path. Neither can be a
/// real path, so a stored value is never ambiguous.
pub const choice_bundled = "<bundled>";
pub const choice_none = "<none>";

/// The side files last used with one diffusion FAMILY, keyed by the
/// `pipeline.Family` tag name. Per family, not per checkpoint: switching between
/// two Krea2 files keeps the encoder and VAE that worked with the first.
pub const max_family_name = 24;
pub const FamilySides = struct {
    family: TextBuf(max_family_name) = .{},
    text_encoder: PathBuf = .{},
    text_encoder_2: PathBuf = .{},
    vae: PathBuf = .{},
    taesd: PathBuf = .{},
};
const Family = @import("TensorPencil").pipeline.Family;
pub const max_family_sides = @typeInfo(Family).@"enum".field_names.len;
pub const FamilySidesList = FixedList(FamilySides, max_family_sides);

/// What the studio last rendered with on one diffusion checkpoint, restored when that
/// file is picked again. Size is absent on purpose: it follows the user, not the model.
pub const ModelSettings = struct {
    model: PathBuf = .{},
    steps: usize = 20,
    cfg_scale: f32 = 1,
    sampler: Sampler = .euler,
    scheduler: Scheduler = .default,
};
pub const max_model_settings = 32;
pub const ModelSettingsList = FixedList(ModelSettings, max_model_settings);

/// One LoRA the user turned on for a diffusion FAMILY, and its dial.
///
/// Keyed by family like `FamilySides`, and FLAT rather than a list nested inside
/// each family's row: `Config` is already ~150 KB by value and `std.json`'s
/// recursive parse overflows the stack as it grows (hence `parseJsonBigStack`).
///
/// ⚠️ **Never auto-filled.** A side file has a right answer to adopt when the
/// user has not chosen one ("whatever the checkpoint carries"); a LoRA does not,
/// and adopting the first compatible file would silently change every render.
pub const FamilyLora = struct {
    family: TextBuf(max_family_name) = .{},
    path: PathBuf = .{},
    /// Multiplies the file's own `alpha / rank`. Load-neutral: the engine reads
    /// it at every apply, so moving it needs no reload.
    strength: f32 = 1.0,
    /// `lora.Schedule`'s text form; empty is every step. Load-neutral like the dial.
    schedule: TextBuf(max_lora_schedule) = .{},
    /// Off without forgetting the pick or the dial.
    enabled: bool = true,
};
pub const max_family_loras = 12;
/// Fits a full eight-point curve at three decimals.
pub const max_lora_schedule = 128;
pub const FamilyLoraList = FixedList(FamilyLora, max_family_loras);

/// The vision tower last used with one LLM class ("gemma4|5376": architecture
/// and width, which is what a tower has to match), or `choice_none`.
pub const max_class_key = 96;
pub const ClassTower = struct {
    class: TextBuf(max_class_key) = .{},
    vision_tower: PathBuf = .{},
};
pub const max_class_towers = 16;
pub const ClassTowerList = FixedList(ClassTower, max_class_towers);

/// The thought markers the user named for one chat model, for a fine-tune whose
/// template writes a pair this build does not know. Wins over the template and
/// the family guess (`chat.reasoning`).
pub const max_marker = 64;
pub const ModelMarkers = struct {
    model: PathBuf = .{},
    open: TextBuf(max_marker) = .{},
    close: TextBuf(max_marker) = .{},
};
pub const max_model_markers = 16;
pub const ModelMarkersList = FixedList(ModelMarkers, max_model_markers);

/// One engine host beyond the local one. On this machine it is a socket path:
/// with `spawn` the client starts a tp-serve of its own there, without it
/// connects to one somebody else runs. A remote host is `host:port` under TLS
/// with `cert` pinned and `token` presented, both from the pairing string its
/// daemon printed (`link.Endpoint`'s text form).
pub const max_host_name = 32;
pub const max_cert_b64 = 1400;
pub const HostEntry = struct {
    name: TextBuf(max_host_name) = .{},
    socket: PathBuf = .{},
    spawn: bool = true,
    enabled: bool = true,
    /// The one certificate the client trusts, DER in base64url; empty for a
    /// host on this machine.
    cert: TextBuf(max_cert_b64) = .{},
    /// The remote host's token, hex. Plaintext here, like every setting: the
    /// file is the user's own and 0600 is what protects it.
    token: TextBuf(65) = .{},
    /// This host's own meter handles. Each host has its own card, so each has
    /// its own split and reserve; the local host uses `Config`'s.
    vram_split: f32 = 0.60,
    vram_limit_frac: f32 = 0.95,

    pub fn remote(self: *const HostEntry) bool {
        return self.cert.opt() != null;
    }

    /// The same host, reachable the same way. Compares what identifies it and
    /// NOT what is merely set on it: moving a meter handle must not look like
    /// a different host and drop the connection.
    pub fn sameEndpoint(self: *const HostEntry, other: *const HostEntry) bool {
        return std.mem.eql(u8, self.socket.slice(), other.socket.slice()) and
            self.spawn == other.spawn and
            std.mem.eql(u8, self.cert.slice(), other.cert.slice()) and
            std.mem.eql(u8, self.token.slice(), other.token.slice());
    }

    /// The short name of the token held here, null when this host needs none.
    /// The daemon logs the same eight characters for the token it accepts.
    pub fn tokenFingerprint(self: *const HostEntry) ?[8]u8 {
        const token = link.parseSecretHex(self.token.slice()) orelse return null;
        return link.fingerprint(link.hashSecret(token));
    }

    /// Where to connect (a spawned host is the caller's to start at `socket`).
    /// Null when a remote entry's token does not parse.
    pub fn endpoint(self: *const HostEntry) ?link.Endpoint {
        if (!self.remote()) return .{ .unix = self.socket.slice() };
        const hp = link.splitHostPort(self.socket.slice()) orelse return null;
        const token = link.parseSecretHex(self.token.slice()) orelse return null;
        return .{ .tls = .{ .host = hp.host, .port = hp.port, .cert_b64 = self.cert.slice(), .token = token } };
    }
};
pub const max_hosts = 8;
pub const HostList = FixedList(HostEntry, max_hosts);

/// The settings fields naming a model file, plus each `loras[].path`. A host
/// resolves an id text in any of them (`catalog.parseId`) against its own
/// catalog before the engine sees it.
pub const model_ref_fields = chat_ref_fields ++ image_ref_fields;
/// What only the host carrying the chat reads.
pub const chat_ref_fields = [_][]const u8{ "llm_model", "vision_tower" };
/// What any host may read, since a render can be placed anywhere.
pub const image_ref_fields = [_][]const u8{ "diffusion_model", "text_encoder", "text_encoder_2", "vae", "taesd" };

/// Host fields that describe the machine, not the user's wishes: a remote
/// host keeps its own values when a client's settings arrive (the client's
/// name a card it does not have).
pub const machine_fields = [_][]const u8{ "llm_backend", "diff_backend", "weight_read" };

/// Sentinel for an unsaved window position: SDL places the window itself (the
/// WM's default / centered) instead of us restoring a stored coordinate.
pub const pos_unset: i32 = std.math.minInt(i32);

/// The settings file's schema. Additive changes need no bump (unknown keys
/// are ignored, missing ones default); a rename or a moved field does, with
/// its rewrite in `Config.migrate`. A file without the key is version 0.
pub const settings_version: u32 = 1;

pub const Config = struct {
    version: u32 = 0,
    llm_model: PathBuf = .{},
    vision_tower: PathBuf = .{},
    /// The PRIMARY diffusion checkpoint, the only path image generation actually
    /// requires. It may be a bundled "checkpoint-style" file carrying the text
    /// encoder and VAE too, or a denoiser-only file (a GGUF UNet, krea2's separate
    /// DiT); `pipeline.resolveComponent` works out which, and `text_encoder` / `vae`
    /// below fill in or override whatever it does not carry.
    diffusion_model: PathBuf = .{},
    /// OPTIONAL conditioner / decoder overrides. Empty means "whatever the primary
    /// checkpoint carries"; a set path is an *explicit* request that wins even over
    /// a bundled copy (the CLI's `--text-encoder` / `--vae` precedence, mapped onto
    /// `pipeline.Options.explicit_text_encoder` / `explicit_vae` in `diffuser`).
    ///
    /// Empty must stay distinguishable from "a path we happened to default to":
    /// treating a defaulted path as a request is what broke a joined SD1.5
    /// checkpoint in the CLI (the resolver opened krea2's qwen3 encoder, looked for
    /// CLIP's tensors in it, and reported `ComponentNotInCheckpoint`). The GUI never
    /// pre-fills these, so non-empty always means the user typed or browsed to it.
    text_encoder: PathBuf = .{},
    /// SDXL's SECOND text tower (OpenCLIP bigG), resolved independently of the
    /// first, `text_encoder` overrides embedder 0, this one embedder 1. Ignored
    /// by every single-tower architecture, so leaving it set while running SD1.5
    /// or krea2 costs nothing.
    text_encoder_2: PathBuf = .{},
    vae: PathBuf = .{},
    taesd: PathBuf = .{},
    /// Folders the model catalog scans. The catalog fills the EFFECTIVE paths
    /// above from picks made in the chips and Settings (see client/selection.zig),
    /// so every consumer of those paths is untouched by how they were chosen.
    model_dirs: ModelDirList = .{},
    /// Single files picked from outside the folders ("Other file…"), so they
    /// stay in the catalog across restarts.
    model_files: ModelDirList = .{},
    family_sides: FamilySidesList = .{},
    /// Per checkpoint, most recently rendered last (`rememberModelSettings`).
    model_settings: ModelSettingsList = .{},
    /// LoRA sidecars, per family. Load-BEARING (the stack is built at session
    /// init), unlike the strengths inside them.
    loras: FamilyLoraList = .{},
    class_towers: ClassTowerList = .{},
    /// Per chat model; live, adopted at the next turn.
    reasoning_markers: ModelMarkersList = .{},
    /// Directory generated images are written to (chat + image studio). Empty
    /// means "not resolved"; `load` fills it with `<Pictures>/TensorPencil`
    /// (`~/Pictures/TensorPencil` on Linux) when unset, so the settings view
    /// shows a concrete default the user can edit. Empty at save-time disables
    /// saving.
    output_dir: PathBuf = .{},
    steps: usize = 20,
    /// Image size, as the two things the user actually picks. These are the
    /// SOURCE; `width`/`height` are derived from them by `applyFraming`.
    framing_ratio: framing.Ratio = .square,
    framing_mp: f32 = 1.0,
    /// Derived pixel dimensions, persisted so every reader (the engine, the
    /// studio form) has concrete numbers without re-deriving. Never edited
    /// directly: the composer's framing chips own this, which is why Settings
    /// no longer has width/height rows.
    width: usize = 1024,
    height: usize = 1024,
    /// Classifier-free guidance scale for new renders. 0 means "whatever this
    /// architecture wants" (`model_spec.traits(fam).cfg`), which is the only
    /// honest default for a field one number cannot answer: krea2 renders at 1.0,
    /// which DISABLES guidance, and SD1.5 at 1.0 ignores the negative prompt
    /// entirely and comes out washed.
    cfg_scale: f32 = 0,
    /// Sampler for image generation. Load-neutral (it is per-render state, not part
    /// of the session), so a change applies to the next image with no reload.
    sampler: Sampler = .euler,
    /// Where the steps go. Load-neutral like `sampler`.
    scheduler: Scheduler = .default,
    /// Prompt dialect, and (A1111 only) how its weights are applied. Load-neutral.
    prompt_syntax: PromptSyntax = .comfy,
    emphasis: Emphasis = .original,
    /// Whose sampling conventions (RNG above all) to reproduce. Load-neutral, and
    /// independent of `prompt_syntax`: reproducing an A1111 render needs both.
    compat: Compat = .comfy,
    /// Conditioning noise: a seeded perturbation of the text conditioning, shaped by
    /// a `core/noise_curve.zig` curve. Per image like the three above: the studio
    /// sends its own on each request, and a render the chat model asks for takes
    /// these.
    cond_noise: bool = false,
    cond_noise_curve: TextBuf(max_noise_curve) = .lit("a"),
    cond_noise_amount: f32 = 0.3,
    cond_noise_shape: CondShape = .shared,
    /// Hold each perturbed vector's length, moving only its direction. Without it,
    /// noise at sigma s also makes the conditioning sqrt(1 + s^2) louder.
    cond_noise_keep_norm: bool = false,
    /// Scale on the CFG negative branch. 0 leaves it alone, which is the default
    /// because the branches are subtracted and one field on both partly cancels.
    cond_noise_negative: f32 = 0,
    /// Conditioning steering terms: each names a direction by text and how far to
    /// move along it (negative moves away). Independent and added, so "more
    /// tentacles" and "less anime" are two entries rather than one compromise.
    cond_steers: CondSteerList = .{},
    /// Residual-stream steering: a direction file on the host, how far to move along
    /// it, and where in the block stack. See `pipeline.ActSteerSpec`. Per image like
    /// cond noise; a remote host drops any `act_dirs` it did not derive itself.
    act_dirs: TextBuf(max_path) = .{},
    act_scale: f32 = 0,
    act_op: ActOp = .add,
    act_curve: TextBuf(max_noise_curve) = .{},
    act_keep_norm: bool = true,
    preview: Preview = .taesd,
    /// Resolution of the live TAESD preview as a fraction of the latent grid.
    /// Applied live (no reload) like the preview method itself.
    taesd_size: TaesdSize = .quarter,
    /// VRAM meter policy as fractions of the whole card (the two draggable
    /// handles; they replace the old max-VRAM cap + priority toggle). `vram_split`
    /// is the LLM|diffusion contention boundary (the LLM's guaranteed share);
    /// `vram_limit_frac` is the ceiling nothing allocates past. Applied LIVE (a
    /// drag reshuffles residency on the fly), never load-affecting.
    vram_split: f32 = 0.60,
    vram_limit_frac: f32 = 0.95,
    /// Compute backend for the chat LLM. Only the CUDA variants work today
    /// (non-CUDA errors cleanly at load). Changing it forces a reload.
    llm_backend: Backend = .auto,
    /// Compute backend for image generation. Independent of `llm_backend`, the
    /// two run as separate backend objects, so e.g. LLM on CUDA + diffusion on
    /// Vulkan is fine. Changing it rebuilds the diffusion session live.
    diff_backend: Backend = .auto,
    /// VAE decode-path override (see `VaeDecode`). Applied live like diff paths.
    vae_decode: VaeDecode = .auto,
    /// The precision dial of the text encoder, the denoiser and the VAE. Per render:
    /// a change reloads nothing.
    te_act: Precision = .auto,
    dit_act: Precision = .auto,
    vae_act: Precision = .auto,
    /// Compute a model's AutoV2 hash for the saved PNG when it has no
    /// `<path>.sha256` sidecar, writing one so it is paid once. Off omits the
    /// `Model hash` / `VAE hash` / `Hashes` fields; a sidecar that already exists
    /// is read either way.
    hash_models: bool = true,
    system_prompt: TextBuf(max_prompt) = TextBuf(max_prompt).lit(default_system_prompt),
    /// Saved named system prompts the user can load into `system_prompt` and
    /// switch between (see the settings view). Pure data, like `presets`; the
    /// *active* prompt is always `system_prompt`, this is just the library.
    sys_prompts: SysPromptList = .{},
    /// Whether the chat model reasons (emits a "thought" block) before its
    /// answer, for models that support it (see `chat.supportsThinking`). Applied
    /// live, the GUI toolbar toggle flips this without a reload; the block is
    /// rendered collapsed. No effect on non-reasoning models (e.g. Gemma 3).
    reasoning: bool = true,
    /// K2 Horizon reasoning mode. Other model families ignore it.
    reasoning_effort: ReasoningEffort = .high,
    /// True when `reasoning_effort` came from the settings file or the user
    /// control rather than the default; families whose own template has a
    /// different default (Muse Glimmer: medium) only receive the effort when
    /// this is set, so an unconfigured session uses the template default.
    reasoning_effort_explicit: bool = false,
    /// Tell the model when an image it asked for finishes or fails, as a note
    /// in the transcript before the user's next message. Off means the image
    /// tool stays fire-and-forget: the model asks, and never learns what
    /// happened, so it cannot offer a retry after a failure.
    image_tool_result: bool = true,
    /// Offer the image tool to the model. The CLIENT sets this per host: a host
    /// carrying the chat does not render, so its own checkpoint says nothing
    /// about whether a picture can be made at all. Never read from the saved
    /// file; it is rewritten on every push.
    image_tool: bool = false,
    /// Replace a Gemma 4 model's own embedded chat_template with Google's
    /// current upstream "canonical" one. Some finetunes (e.g. DarkIdol 31B) ship
    /// an older/stripped template; this renders exactly what Google's
    /// `apply_chat_template` produces. No effect on non-gemma4 models. Load-time
    /// (see `llmReloadEql`): a toggle triggers a transcript-preserving reload.
    gemma4_canonical_template: bool = false,
    /// Replace a Qwen 3.5/3.6/3.8 model's own embedded chat_template with
    /// froggeric's fixed one (see `chat_template.qwen35Fixed` for what it
    /// fixes). Default on: the official templates re-render prior turns in a
    /// way that invalidates the prefix KV cache, and some quantized builds ship
    /// no template at all. No effect on non-qwen35 models. Load-time (see
    /// `llmReloadEql`): a toggle triggers a transcript-preserving reload.
    qwen35_fixed_template: bool = true,
    /// Weight noise: perturb the quantized weights while generating, so the model
    /// itself wobbles instead of the sampler (see `cuda/wnoise.zig`). Live and
    /// load-neutral: it reaches the backend immediately. CUDA backends only; the
    /// CPU and Vulkan arms ignore it.
    weight_noise: bool = false,
    /// Weight-noise SHAPE: a `core/noise_curve.zig` expression in `t`, the
    /// normalized layer depth, 0 at the first decoder layer and 1 at the LM head.
    /// Front-loading it is what keeps a heavily perturbed model fluent: the same
    /// amount applied flat lands on token selection and comes out as gibberish.
    ///
    /// The shipped shapes are written in `a`, so this says WHERE the noise goes and
    /// `weight_noise_amount` says HOW MUCH — the composer needs a quick amount knob
    /// and nobody should have to edit an expression to turn one. A curve is free to
    /// use literal amplitudes instead and ignore the knob.
    weight_noise_curve: TextBuf(max_noise_curve) = TextBuf(max_noise_curve).lit("a*(1-t)^2"),
    /// Weight-noise amount, the `a` the shape reads. Measured on a 31B q4_k: 0.03
    /// rephrases, 0.08 clearly rewords, 0.4 gives a different answer in clean prose,
    /// and past ~0.8 a front-loaded curve breaks structurally (fluent, no plan).
    weight_noise_amount: f32 = 0.08,
    /// Saved curve library (`noise_curves.slice()`). Pure data the settings view
    /// and the composer dropdown read; the ACTIVE curve is `weight_noise_curve`.
    noise_curves: NoiseCurveList = defaultNoiseCurves(),
    /// Expand mode's system prompts (see `Expander`).
    expanders: ExpanderList = defaultExpanders(),
    /// KV-cache element storage type (f32 default; f16 halves the KV VRAM
    /// footprint, lossy). Changing it rebuilds the KV context, the weights stay
    /// resident (see `ctxReloadEql`), not a full model reload.
    kv_dtype: KvDtype = .f32,
    /// How checkpoint bytes are read (see `WeightRead`). Applies to every loader
    /// LLM and diffusion alike, and to the next load, not the resident model.
    weight_read: WeightRead = .pread,
    /// Gemma-4 (gemma4v) vision token budget. Applied live per image encode
    /// (no reload); ignored by other archs / non-gemma4v mmprojs.
    vision_budget: VisionBudget = .high,
    /// Host-RAM budget (MB) for turn-boundary context checkpoints, the fast
    /// "regenerate response / switch variant" rollback path. Bounds how many
    /// turn boundaries stay instantly rewindable (snapshot size is per-arch,
    /// context-independent). The newest turn's checkpoint is always kept
    /// regardless of the budget, so the last response stays instantly
    /// regenerable; the budget only bounds the older boundaries retained.
    /// Applied live at the next turn, never load- or context-affecting.
    regen_cache_mb: usize = 2048,
    /// Ceiling on how many tokens ONE reply may generate. 0 = no explicit cap
    /// (the reply runs until the model stops or the context window fills, a
    /// clean stop, not an error). Applied live at the next reply, never load- or
    /// context-affecting (not compared by any `*ReloadEql`).
    ///
    /// Deliberately NOT part of `Sampling`: that struct is what a preset stores,
    /// in a fixed 8-field `name|t|k|p|...` line (`parsePreset`), so adding a ninth
    /// would invalidate every preset already saved to disk.
    max_new_tokens: usize = 2048,
    /// LLM sampling controls (see `Sampling`). Applied live: pushed into the
    /// running session on Apply and picked up at the next turn, never load-
    /// or context-affecting (not compared by any `*ReloadEql`).
    sampling: Sampling = .{},
    /// Saved sampling presets (`presets.slice()`). Pure data the settings view
    /// loads/saves by name; persisted with everything else.
    presets: PresetList = .{},

    /// Persisted window geometry for the main window and the image viewer,
    /// restored on the next launch. Size/position track the *restored* (non-
    /// maximized) geometry, while a window is maximized these keep the last
    /// unmaximized values so un-maximizing (and the next launch) lands sensibly.
    /// `*_x`/`*_y` are `pos_unset` until a window has been moved. These are pure
    /// view state: never load- or reload-affecting (not compared by any
    /// `*ReloadEql`), and saved on change directly (see app.captureGeom).
    win_w: usize = 1100,
    win_h: usize = 820,
    win_x: i32 = pos_unset,
    win_y: i32 = pos_unset,
    win_max: bool = false,
    viewer_w: usize = 1000,
    viewer_h: usize = 760,
    viewer_x: i32 = pos_unset,
    viewer_y: i32 = pos_unset,
    viewer_max: bool = false,

    /// Studio VIEW state, and nothing else. Which of the two size controls is
    /// showing and which parameter sections are folded are properties of the
    /// screen, not of a render, which is why the studio is allowed to write
    /// these and no other config field: everything that changes an image rides
    /// on the request instead, and reaches config only through "Save as
    /// defaults".
    studio_size_mode: StudioSizeMode = .framing,
    /// The studio's composer writes the prompt itself, or has the chat model
    /// expand an idea into one (Expand mode).
    studio_expand: bool = false,
    /// Expand mode writes one prompt for a whole batch rather than one per image.
    studio_expand_shared: bool = false,
    /// Expand mode's expander, by name; empty picks one whose style matches the
    /// loaded model (`expanderFor`).
    studio_expander: TextBuf(max_preset_name) = .{},
    /// Expand mode's own reasoning toggle and effort, apart from the chat's:
    /// a quick prompt rarely wants the chat's long thought.
    studio_expand_reasoning: bool = false,
    studio_expand_effort: ReasoningEffort = .high,
    studio_open_size: bool = true,
    studio_open_sampling: bool = true,
    studio_open_loras: bool = false,
    studio_open_advanced: bool = false,

    /// Engine hosts beyond the local child, which always exists and is never
    /// listed. Client-only: a host knows nothing of its peers.
    hosts: HostList = .{},
    /// The host the chat is pinned to, by `HostEntry.name`; empty is the local one.
    chat_host: TextBuf(max_host_name) = .{},

    /// Find a listed host by name.
    pub fn hostEntry(self: *const Config, name: []const u8) ?*const HostEntry {
        for (self.hosts.slice()) |*h| if (std.mem.eql(u8, h.name.slice(), name)) return h;
        return null;
    }

    pub fn hostEntryMut(self: *Config, name: []const u8) ?*HostEntry {
        for (self.hosts.items[0..self.hosts.count]) |*h| if (std.mem.eql(u8, h.name.slice(), name)) return h;
        return null;
    }

    /// What `addHost` did, or why it did nothing. A refusal must reach the
    /// user: a silent one reads as "I pasted the new pairing string and it
    /// still says the token is refused".
    pub const AddHost = enum {
        added,
        /// A name already listed now points at what was pasted. Re-pairing a
        /// host whose daemon minted a new token is this, not an error.
        repaired,
        no_name,
        no_target,
        bad_pairing,
        list_full,

        pub fn ok(self: AddHost) bool {
            return self == .added or self == .repaired;
        }

        /// Why nothing happened, "" when something did.
        pub fn why(self: AddHost) []const u8 {
            return switch (self) {
                .added, .repaired => "",
                .no_name => "give this host a name",
                .no_target => "paste a socket path, or the pairing string its daemon printed",
                .bad_pairing => "that is not a whole pairing string (tp://host:port/certificate#token)",
                .list_full => "the host list is full",
            };
        }
    };

    /// List `where` under `name`: a socket path on this machine, or a whole
    /// pairing string (`tp://...`). A name already listed is re-pointed rather
    /// than refused, keeping what is set ON that host (its meter handles,
    /// whether it is enabled) and replacing only where and how to reach it.
    pub fn addHost(self: *Config, name: []const u8, where: []const u8, spawn: bool) AddHost {
        if (name.len == 0) return .no_name;
        if (where.len == 0) return .no_target;
        var h: HostEntry = .{ .spawn = spawn };
        h.name.set(name);
        if (std.mem.startsWith(u8, where, "tp://")) {
            const ep = link.Endpoint.parse(where) orelse return .bad_pairing;
            if (ep != .tls or ep.tls.cert_b64.len >= max_cert_b64) return .bad_pairing;
            var hp_buf: [max_path]u8 = undefined;
            h.socket.set(std.mem.print(&hp_buf, "{s}:{d}", .{ ep.tls.host, ep.tls.port }) catch return .bad_pairing);
            h.cert.set(ep.tls.cert_b64);
            h.token.set(&link.secretHex(ep.tls.token));
            h.spawn = false;
        } else {
            h.socket.set(where);
        }
        if (self.hostEntryMut(name)) |e| {
            h.enabled = e.enabled;
            h.vram_split = e.vram_split;
            h.vram_limit_frac = e.vram_limit_frac;
            e.* = h;
            return .repaired;
        }
        if (self.hosts.count >= max_hosts) return .list_full;
        self.hosts.items[self.hosts.count] = h;
        self.hosts.count += 1;
        return .added;
    }

    pub fn removeHost(self: *Config, i: usize) void {
        if (i >= self.hosts.count) return;
        @memmove(self.hosts.items[i .. self.hosts.count - 1], self.hosts.items[i + 1 .. self.hosts.count]);
        self.hosts.count -= 1;
        self.hosts.items[self.hosts.count] = .{};
    }

    /// The LLM side (model, vision tower, VRAM limit) matches. A change here
    /// needs a reload, but a transcript-preserving one: the chat is carried
    /// across and replayed into the new model, never wiped.
    pub fn llmReloadEql(a: *const Config, b: *const Config) bool {
        return pathEql(&a.llm_model, &b.llm_model) and
            pathEql(&a.vision_tower, &b.vision_tower) and
            a.llm_backend == b.llm_backend and
            // The vision budget sizes the LLM's image-prefill buffers + KV ring
            // at load, so a change needs a (transcript-preserving) reload.
            a.vision_budget == b.vision_budget and
            // Which chat_template the session parses is chosen at load, so a
            // toggle reloads (transcript preserved; weights re-pinned).
            a.gemma4_canonical_template == b.gemma4_canonical_template and
            a.qwen35_fixed_template == b.qwen35_fixed_template;
    }

    /// The LLM's KV-cache CONTEXT config matches. A change here (currently just
    /// `kv_dtype`) needs a context rebuild, the KV cache is re-allocated at the
    /// new dtype and the transcript re-prefilled, but the model WEIGHTS stay
    /// resident (no full `llmReloadEql` reload). Kept separate from
    /// `llmReloadEql` precisely so a dtype flip doesn't reload multi-GB weights.
    pub fn ctxReloadEql(a: *const Config, b: *const Config) bool {
        return a.kv_dtype == b.kv_dtype;
    }

    /// The diffusion model set (dit/text-encoder/vae/taesd) matches. A change
    /// while the image tool stays enabled applies live (deferred until the image
    /// queue drains); no LLM reload.
    pub fn diffPathsEql(a: *const Config, b: *const Config) bool {
        return pathEql(&a.diffusion_model, &b.diffusion_model) and
            pathEql(&a.text_encoder, &b.text_encoder) and
            pathEql(&a.text_encoder_2, &b.text_encoder_2) and
            pathEql(&a.vae, &b.vae) and
            pathEql(&a.taesd, &b.taesd);
    }

    /// The full diffusion config (paths + backend + decode path) matches. A
    /// change while the tool stays enabled rebuilds the diffusion session live
    /// (deferred until the image queue drains); no LLM reload.
    pub fn diffReloadEql(a: *const Config, b: *const Config) bool {
        return diffPathsEql(a, b) and
            a.diff_backend == b.diff_backend and
            a.vae_decode == b.vae_decode;
    }

    /// Find a saved preset by name (name is cleaned the same way `upsertPreset`
    /// cleans it, so lookups match what was stored).
    pub fn findPreset(self: *const Config, raw_name: []const u8) ?usize {
        var buf: [max_preset_name]u8 = undefined;
        const name = cleanName(raw_name, buf[0..]) orelse return null;
        for (self.presets.slice(), 0..) |*p, i| {
            if (std.mem.eql(u8, p.name.slice(), name)) return i;
        }
        return null;
    }

    /// Save `s` under `raw_name` (whitespace-trimmed; the reserved '|' and
    /// newlines are dropped), replacing an existing preset of the same name.
    /// Returns false when the name is empty after cleaning or the table is full.
    pub fn upsertPreset(self: *Config, raw_name: []const u8, s: Sampling) bool {
        var buf: [max_preset_name]u8 = undefined;
        const name = cleanName(raw_name, buf[0..]) orelse return false;
        if (self.findPreset(name)) |i| {
            self.presets.items[i].sampling = s;
            return true;
        }
        if (self.presets.count >= max_presets) return false;
        self.presets.items[self.presets.count] = .{ .sampling = s };
        self.presets.items[self.presets.count].name.set(name);
        self.presets.count += 1;
        return true;
    }

    /// Remove the preset named `raw_name` (cleaned like `upsertPreset`).
    /// Returns whether one was removed.
    pub fn removePresetNamed(self: *Config, raw_name: []const u8) bool {
        const i = self.findPreset(raw_name) orelse return false;
        @memmove(self.presets.items[i .. self.presets.count - 1], self.presets.items[i + 1 .. self.presets.count]);
        self.presets.count -= 1;
        self.presets.items[self.presets.count] = .{};
        return true;
    }

    /// Find a saved noise curve by name (cleaned like `upsertNoiseCurve`).
    pub fn findNoiseCurve(self: *const Config, raw_name: []const u8) ?usize {
        var buf: [max_preset_name]u8 = undefined;
        const name = cleanName(raw_name, buf[0..]) orelse return null;
        for (self.noise_curves.slice(), 0..) |*c, i| {
            if (std.mem.eql(u8, c.name.slice(), name)) return i;
        }
        return null;
    }

    /// The saved curve whose EXPRESSION matches `expr`, so the composer can show
    /// which library entry is live without storing a second, desyncable "active
    /// name" field. Null means the active curve was typed, not picked.
    pub fn noiseCurveMatching(self: *const Config, expr: []const u8) ?usize {
        for (self.noise_curves.slice(), 0..) |*c, i| {
            if (std.mem.eql(u8, c.curve.slice(), expr)) return i;
        }
        return null;
    }

    /// Save `expr` under `raw_name`, replacing an existing curve of that name.
    /// Returns false when the name is empty after cleaning or the table is full.
    pub fn upsertNoiseCurve(self: *Config, raw_name: []const u8, expr: []const u8) bool {
        var buf: [max_preset_name]u8 = undefined;
        const name = cleanName(raw_name, buf[0..]) orelse return false;
        if (self.findNoiseCurve(name)) |i| {
            self.noise_curves.items[i].curve.set(expr);
            return true;
        }
        if (self.noise_curves.count >= max_noise_curves) return false;
        self.noise_curves.items[self.noise_curves.count] = .{};
        self.noise_curves.items[self.noise_curves.count].name.set(name);
        self.noise_curves.items[self.noise_curves.count].curve.set(expr);
        self.noise_curves.count += 1;
        return true;
    }

    /// Remove the curve named `raw_name`. Returns whether one was removed.
    pub fn removeNoiseCurveNamed(self: *Config, raw_name: []const u8) bool {
        const i = self.findNoiseCurve(raw_name) orelse return false;
        @memmove(self.noise_curves.items[i .. self.noise_curves.count - 1], self.noise_curves.items[i + 1 .. self.noise_curves.count]);
        self.noise_curves.count -= 1;
        self.noise_curves.items[self.noise_curves.count] = .{};
        return true;
    }

    /// std.json's own struct parse writes every field from one `inline for`, and
    /// a Debug build gives each of its arms a slot in the one frame: a `Config`
    /// needed 62 MiB of stack and outgrew the parse thread (2.6 MiB this way). Here a key is looked
    /// up in a table of per-field setters, so no frame holds more than one field.
    /// Same rules as std's: unknown keys follow `ignore_unknown_fields`, a
    /// repeated key `duplicate_field_behavior`, and a missing one keeps its default.
    pub fn jsonParse(allocator: std.mem.Allocator, source: anytype, options: std.json.ParseOptions) !Config {
        const Source = @TypeOf(source);
        const names = @typeInfo(Config).@"struct".field_names;
        const setters = comptime fieldSetters(Source);
        const out = try allocator.create(Config);
        out.* = .{};
        var seen: [names.len]bool = @splat(false);
        if (.object_begin != try source.next()) return error.UnexpectedToken;
        while (true) {
            const token = try source.nextAllocMax(allocator, .alloc_if_needed, options.max_value_len.?);
            const key = switch (token) {
                inline .string, .allocated_string => |slice| slice,
                .object_end => break,
                else => return error.UnexpectedToken,
            };
            const i = for (names, 0..) |name, i| {
                if (std.mem.eql(u8, name, key)) break i;
            } else {
                if (!options.ignore_unknown_fields) return error.UnknownField;
                try source.skipValue();
                continue;
            };
            if (seen[i]) switch (options.duplicate_field_behavior) {
                .use_first => {
                    try source.skipValue();
                    continue;
                },
                .@"error" => return error.DuplicateField,
                .use_last => {},
            };
            try setters[i](out, allocator, source, options);
            seen[i] = true;
        }
        return out.*;
    }

    fn FieldSetter(comptime Source: type) type {
        return *const fn (*Config, std.mem.Allocator, Source, std.json.ParseOptions) std.json.ParseError(@typeInfo(Source).pointer.child)!void;
    }

    fn fieldSetters(comptime Source: type) [@typeInfo(Config).@"struct".field_names.len]FieldSetter(Source) {
        const names = @typeInfo(Config).@"struct".field_names;
        var table: [names.len]FieldSetter(Source) = undefined;
        for (names, &table) |name, *entry| entry.* = struct {
            fn set(out: *Config, allocator: std.mem.Allocator, source: Source, options: std.json.ParseOptions) std.json.ParseError(@typeInfo(Source).pointer.child)!void {
                @field(out, name) = try std.json.innerParse(@FieldType(Config, name), allocator, source, options);
            }
        }.set;
        return table;
    }

    /// Find an expander by name (cleaned like `upsertExpander`).
    pub fn findExpander(self: *const Config, raw_name: []const u8) ?usize {
        var buf: [max_preset_name]u8 = undefined;
        const name = cleanName(raw_name, buf[0..]) orelse return null;
        for (self.expanders.slice(), 0..) |*e, i| {
            if (std.mem.eql(u8, e.name.slice(), name)) return i;
        }
        return null;
    }

    /// Save an expander under `raw_name`, replacing one of that name. False when
    /// the name is empty after cleaning or the library is full.
    pub fn upsertExpander(self: *Config, raw_name: []const u8, text: []const u8, style: PromptStyle) bool {
        var buf: [max_preset_name]u8 = undefined;
        const name = cleanName(raw_name, buf[0..]) orelse return false;
        const i = self.findExpander(name) orelse i: {
            if (self.expanders.count >= max_expanders) return false;
            self.expanders.items[self.expanders.count] = .{};
            self.expanders.items[self.expanders.count].name.set(name);
            self.expanders.count += 1;
            break :i self.expanders.count - 1;
        };
        self.expanders.items[i].text.set(text);
        self.expanders.items[i].style = style;
        return true;
    }

    /// Remove the expander named `raw_name`. Returns whether one was removed.
    pub fn removeExpanderNamed(self: *Config, raw_name: []const u8) bool {
        const i = self.findExpander(raw_name) orelse return false;
        @memmove(self.expanders.items[i .. self.expanders.count - 1], self.expanders.items[i + 1 .. self.expanders.count]);
        self.expanders.count -= 1;
        self.expanders.items[self.expanders.count] = .{};
        return true;
    }

    /// Put the shipped expanders back as they shipped, replacing any of the same
    /// name and leaving the user's own alone. False when the library had no room
    /// for all of them.
    pub fn restoreBuiltinExpanders(self: *Config) bool {
        var all = true;
        for (builtin_expanders) |e| all = self.upsertExpander(e[0], e[2], e[1]) and all;
        return all;
    }

    /// The expander Expand mode uses for a model that reads `style`: the one the
    /// studio picked while it still exists, else the first of that style, else
    /// the first at all. Null only for an empty library.
    pub fn expanderFor(self: *const Config, style: PromptStyle) ?*const Expander {
        if (self.findExpander(self.studio_expander.slice())) |i| return &self.expanders.items[i];
        for (self.expanders.slice()) |*e| if (e.style == style) return e;
        return if (self.expanders.count > 0) &self.expanders.items[0] else null;
    }

    /// Find a saved system prompt by name (cleaned like `upsertSysPrompt`).
    pub fn findSysPrompt(self: *const Config, raw_name: []const u8) ?usize {
        var buf: [max_sys_prompt_name]u8 = undefined;
        const name = cleanName(raw_name, buf[0..]) orelse return null;
        for (self.sys_prompts.slice(), 0..) |*p, i| {
            if (std.mem.eql(u8, p.name.slice(), name)) return i;
        }
        return null;
    }

    /// Save `text` under `raw_name` (whitespace-trimmed; newlines dropped from
    /// the name), replacing an existing prompt of the same name. Returns false
    /// when the name is empty after cleaning or the table is full.
    pub fn upsertSysPrompt(self: *Config, raw_name: []const u8, text: []const u8) bool {
        var buf: [max_sys_prompt_name]u8 = undefined;
        const name = cleanName(raw_name, buf[0..]) orelse return false;
        if (self.findSysPrompt(name)) |i| {
            self.sys_prompts.items[i].text.set(text);
            return true;
        }
        if (self.sys_prompts.count >= max_sys_prompts) return false;
        const e = &self.sys_prompts.items[self.sys_prompts.count];
        e.* = .{};
        e.name.set(name);
        e.text.set(text);
        self.sys_prompts.count += 1;
        return true;
    }

    /// Remove the system prompt named `raw_name`. Returns whether one was removed.
    pub fn removeSysPromptNamed(self: *Config, raw_name: []const u8) bool {
        const i = self.findSysPrompt(raw_name) orelse return false;
        @memmove(self.sys_prompts.items[i .. self.sys_prompts.count - 1], self.sys_prompts.items[i + 1 .. self.sys_prompts.count]);
        self.sys_prompts.count -= 1;
        self.sys_prompts.items[self.sys_prompts.count] = .{};
        return true;
    }

    /// Whether the image-generation tool is enabled: the PRIMARY checkpoint is set
    /// (matches `app.hasDiffModel`). Toggling this needs a reload (the system
    /// prompt gains/loses the image-tool instructions).
    ///
    /// This deliberately does NOT require `text_encoder` / `vae`. Container style
    /// is a property of the file, not of the architecture: a bundled checkpoint
    /// carries all three components itself, and demanding two more paths made every
    /// such model unconfigurable here. Whether the pieces are actually reachable is
    /// `pipeline.resolveComponent`'s call, not a path count's,
    /// `gui/model_spec.missing` is the GUI's advisory preview of that answer.
    pub fn diffEnabled(self: *const Config) bool {
        return self.diffusion_model.opt() != null;
    }

    /// Add a model folder unless it is already listed. False when full.
    pub fn addModelDir(self: *Config, path: []const u8) bool {
        const p = std.mem.trimEnd(u8, path, "/");
        if (p.len == 0) return false;
        for (self.model_dirs.slice()) |*d| if (std.mem.eql(u8, d.path.slice(), p)) return true;
        if (self.model_dirs.count >= max_model_dirs) return false;
        self.model_dirs.items[self.model_dirs.count] = .{};
        self.model_dirs.items[self.model_dirs.count].path.set(p);
        self.model_dirs.count += 1;
        return true;
    }

    pub fn addModelFile(self: *Config, path: []const u8) bool {
        if (path.len == 0) return false;
        for (self.model_files.slice()) |*d| if (std.mem.eql(u8, d.path.slice(), path)) return true;
        if (self.model_files.count >= max_model_dirs) return false;
        self.model_files.items[self.model_files.count] = .{};
        self.model_files.items[self.model_files.count].path.set(path);
        self.model_files.count += 1;
        return true;
    }

    pub fn removeModelDir(self: *Config, i: usize) void {
        if (i >= self.model_dirs.count) return;
        @memmove(self.model_dirs.items[i .. self.model_dirs.count - 1], self.model_dirs.items[i + 1 .. self.model_dirs.count]);
        self.model_dirs.count -= 1;
        self.model_dirs.items[self.model_dirs.count] = .{};
    }

    /// Seed the folder list from the files already configured, for a config
    /// written before folders existed: their parent directories are where the
    /// user keeps models. Only when the list is empty.
    pub fn seedModelDirs(self: *Config) void {
        if (self.model_dirs.count > 0) return;
        for ([_]*const PathBuf{ &self.llm_model, &self.vision_tower, &self.diffusion_model, &self.text_encoder, &self.text_encoder_2, &self.vae, &self.taesd }) |pb| {
            const p = pb.opt() orelse continue;
            if (std.Io.Dir.path.dirname(p)) |d| _ = self.addModelDir(d);
        }
    }

    pub fn modelSettings(self: *const Config, model: []const u8) ?ModelSettings {
        for (self.model_settings.slice()) |s| if (std.mem.eql(u8, s.model.slice(), model)) return s;
        return null;
    }

    /// Record `s` for its model as the most recent; the least recent goes when full.
    pub fn rememberModelSettings(self: *Config, s: ModelSettings) void {
        const l = &self.model_settings;
        var n: usize = 0;
        for (l.items[0..l.count]) |e| {
            if (std.mem.eql(u8, e.model.slice(), s.model.slice())) continue;
            l.items[n] = e;
            n += 1;
        }
        if (n == max_model_settings) {
            @memmove(l.items[0 .. n - 1], l.items[1..n]);
            n -= 1;
        }
        l.items[n] = s;
        l.count = n + 1;
    }

    pub fn familySides(self: *const Config, family: []const u8) ?*const FamilySides {
        for (self.family_sides.slice()) |*f| if (std.mem.eql(u8, f.family.slice(), family)) return f;
        return null;
    }

    /// The memory slot for `family`, created empty on first use. A full table
    /// gives up a slot whose name is no longer a family (a config from another
    /// build), so null means `family` itself is not one.
    pub fn familySidesMut(self: *Config, family: []const u8) ?*FamilySides {
        const list = &self.family_sides;
        for (list.items[0..list.count]) |*f| if (std.mem.eql(u8, f.family.slice(), family)) return f;
        if (std.meta.stringToEnum(Family, family) == null) return null;
        const f = if (list.count < max_family_sides) blk: {
            list.count += 1;
            break :blk &list.items[list.count - 1];
        } else for (list.items[0..list.count]) |*f| {
            if (std.meta.stringToEnum(Family, f.family.slice()) == null) break f;
        } else return null;
        f.* = .{};
        f.family.set(family);
        return f;
    }

    /// The LoRA row for (`family`, `path`), or null.
    pub fn familyLoraMut(self: *Config, family: []const u8, path: []const u8) ?*FamilyLora {
        for (self.loras.items[0..self.loras.count]) |*l| {
            if (std.mem.eql(u8, l.family.slice(), family) and std.mem.eql(u8, l.path.slice(), path)) return l;
        }
        return null;
    }

    /// Add a LoRA for `family`, or return the row it already has. Null when the
    /// table is full, which the caller reports rather than silently dropping the
    /// pick.
    pub fn addFamilyLora(self: *Config, family: []const u8, path: []const u8) ?*FamilyLora {
        if (self.familyLoraMut(family, path)) |l| return l;
        if (self.loras.count >= max_family_loras) return null;
        const l = &self.loras.items[self.loras.count];
        l.* = .{};
        l.family.set(family);
        l.path.set(path);
        self.loras.count += 1;
        return l;
    }

    /// Drop the LoRA row for (`family`, `path`), keeping the rest in order.
    pub fn removeFamilyLora(self: *Config, family: []const u8, path: []const u8) void {
        var i: usize = 0;
        while (i < self.loras.count) : (i += 1) {
            const l = &self.loras.items[i];
            if (!std.mem.eql(u8, l.family.slice(), family) or !std.mem.eql(u8, l.path.slice(), path)) continue;
            // Order is what fixes the float sum across runs, so this shifts
            // rather than swapping the last entry in.
            var j = i;
            while (j + 1 < self.loras.count) : (j += 1) self.loras.items[j] = self.loras.items[j + 1];
            self.loras.items[self.loras.count - 1] = .{};
            self.loras.count -= 1;
            return;
        }
    }

    /// The markers named for `model`, or null unless both halves are set.
    pub fn reasoningMarkers(self: *const Config, model: []const u8) ?*const ModelMarkers {
        for (self.reasoning_markers.slice()) |*e| {
            if (!std.mem.eql(u8, e.model.slice(), model)) continue;
            return if (e.open.opt() != null and e.close.opt() != null) e else null;
        }
        return null;
    }

    /// Name `model`'s markers; two empty halves forget them. The oldest entry goes
    /// when the table is full.
    pub fn setReasoningMarkers(self: *Config, model: []const u8, open: []const u8, close: []const u8) void {
        const l = &self.reasoning_markers;
        const old = l.count;
        var n: usize = 0;
        for (l.items[0..l.count]) |e| {
            if (std.mem.eql(u8, e.model.slice(), model)) continue;
            l.items[n] = e;
            n += 1;
        }
        if (open.len > 0 or close.len > 0) {
            if (n == max_model_markers) {
                @memmove(l.items[0 .. n - 1], l.items[1..n]);
                n -= 1;
            }
            l.items[n] = .{};
            l.items[n].model.set(model);
            l.items[n].open.set(open);
            l.items[n].close.set(close);
            n += 1;
        }
        if (n < old) for (l.items[n..old]) |*e| {
            e.* = .{};
        };
        l.count = n;
    }

    pub fn classTower(self: *const Config, class: []const u8) ?[]const u8 {
        for (self.class_towers.slice()) |*c| if (std.mem.eql(u8, c.class.slice(), class)) return c.vision_tower.slice();
        return null;
    }

    /// Remember `choice` (a path or `choice_none`) for `class`. The oldest entry
    /// is dropped when the table is full.
    pub fn rememberClassTower(self: *Config, class: []const u8, choice: []const u8) void {
        for (self.class_towers.items[0..self.class_towers.count]) |*c| if (std.mem.eql(u8, c.class.slice(), class)) {
            c.vision_tower.set(choice);
            return;
        };
        if (self.class_towers.count >= max_class_towers) {
            @memmove(self.class_towers.items[0 .. max_class_towers - 1], self.class_towers.items[1..max_class_towers]);
            self.class_towers.count -= 1;
        }
        const c = &self.class_towers.items[self.class_towers.count];
        c.* = .{};
        c.class.set(class);
        c.vision_tower.set(choice);
        self.class_towers.count += 1;
    }

    /// Resolve the config directory (`<config>/tp-gui`); caller frees. Null if
    /// the platform has no known config location.
    /// Recompute `width`/`height` from the framing choice. Called after load and
    /// on every change, so the derived pair can never drift from its source.
    pub fn applyFraming(self: *Config) void {
        const d = framing.dimsMp(self.framing_ratio, self.framing_mp);
        self.width = d.w;
        self.height = d.h;
    }

    pub fn dirPath(io: std.Io, gpa: std.mem.Allocator, environ: *const Environ) !?[]u8 {
        const base = (try known_folders.getPath(io, gpa, environ, .local_configuration)) orelse return null;
        defer gpa.free(base);
        return try std.Io.Dir.path.join(gpa, &.{ base, app_dir });
    }

    /// Resolve the full config file path. An explicit `override` (e.g. from
    /// `--config`) is used verbatim; otherwise it's `<platform config>/tp-gui/
    /// config`. Null only when there's no override and no known config dir.
    /// Caller frees.
    fn filePath(io: std.Io, gpa: std.mem.Allocator, environ: *const Environ, override: ?[]const u8) !?[]u8 {
        if (override) |p| return try gpa.dupe(u8, p);
        const dir = (try dirPath(io, gpa, environ)) orelse return null;
        defer gpa.free(dir);
        return try std.Io.Dir.path.join(gpa, &.{ dir, file_name });
    }

    /// Whether a settings file already exists. The caller uses it to tell a first
    /// run from a run whose settings simply happen to equal the defaults, which
    /// is what makes machine-dependent defaults (the backend) safe to apply
    /// without overwriting a choice the user made.
    pub fn exists(io: std.Io, gpa: std.mem.Allocator, environ: *const Environ, override: ?[]const u8) bool {
        const path = (filePath(io, gpa, environ, override) catch return false) orelse return false;
        defer gpa.free(path);
        std.Io.Dir.cwd().access(io, path, .{}) catch return false;
        return true;
    }

    /// A file that lives beside the config: `<dir of the config>/<name>`. With a
    /// `--config` override that is the override's directory, so a test config
    /// keeps its index to itself. Caller frees; null when no config dir exists.
    pub fn siblingPath(io: std.Io, gpa: std.mem.Allocator, environ: *const Environ, override: ?[]const u8, name: []const u8) !?[]u8 {
        const cfg_path = (try filePath(io, gpa, environ, override)) orelse return null;
        defer gpa.free(cfg_path);
        const dir = std.Io.Dir.path.dirname(cfg_path) orelse ".";
        return try std.Io.Dir.path.join(gpa, &.{ dir, name });
    }

    /// The default image-output directory: `<Pictures>/TensorPencil`
    /// (`~/Pictures/TensorPencil` on Linux). Null if the platform has no known
    /// pictures location. Caller frees.
    fn defaultOutputDir(io: std.Io, gpa: std.mem.Allocator, environ: *const Environ) !?[]u8 {
        const base = (try known_folders.getPath(io, gpa, environ, .pictures)) orelse return null;
        defer gpa.free(base);
        return try std.Io.Dir.path.join(gpa, &.{ base, "TensorPencil" });
    }

    /// Fill an unset output dir with the platform default so the settings view
    /// shows a concrete, editable path (best-effort; left empty if the platform
    /// has no known pictures location, which disables image saving).
    fn fillOutputDir(self: *Config, io: std.Io, gpa: std.mem.Allocator, environ: *const Environ) void {
        if (self.output_dir.opt() != null) return;
        if (defaultOutputDir(io, gpa, environ) catch null) |dir| {
            defer gpa.free(dir);
            self.output_dir.set(dir);
        }
    }

    /// Load settings from disk. A missing file (or missing keys) yields
    /// defaults. The on-disk format is JSON (unknown keys ignored, missing keys
    /// default); a file that doesn't parse as JSON is treated as the legacy
    /// `key = value` format, parsed line-by-line (malformed lines skipped) and
    /// then rewritten as JSON in place, so old configs migrate on first load.
    /// `path_override` bypasses the well-known location (used by `--config`).
    /// Parse `bytes` as a JSON `Config` on a dedicated thread with a large stack,
    /// returning the value by copy (the parsed `Config` owns no arena memory,
    /// `TextBuf.jsonParse` copies strings into its fixed buffers, so the copy is
    /// self-contained after `parsed.deinit()`). Returns null on any parse error
    /// (caller falls back to the legacy key=value reader) or if the thread can't
    /// be spawned. Keeps the huge std.json parse frames off the caller's stack;
    /// see `load`.
    fn parseJsonBigStack(gpa: std.mem.Allocator, bytes: []const u8) ?Config {
        const Ctx = struct {
            gpa: std.mem.Allocator,
            bytes: []const u8,
            out: ?Config = null,
            fn run(c: *@This()) void {
                const parsed = std.json.parseFromSlice(Config, c.gpa, c.bytes, .{ .ignore_unknown_fields = true }) catch return;
                defer parsed.deinit();
                c.out = parsed.value;
            }
        };
        var ctx: Ctx = .{ .gpa = gpa, .bytes = bytes };
        // See `parse_stack_size`. A thread stack is reserved address space, so
        // the headroom costs nothing until touched.
        const t = std.Thread.spawn(.{ .stack_size = parse_stack_size }, Ctx.run, .{&ctx}) catch {
            // Spawn failed (very unlikely): parse in-line as a best effort.
            const parsed = std.json.parseFromSlice(Config, gpa, bytes, .{ .ignore_unknown_fields = true }) catch return null;
            defer parsed.deinit();
            return parsed.value;
        };
        t.join();
        return ctx.out;
    }

    pub fn load(io: std.Io, gpa: std.mem.Allocator, environ: *const Environ, path_override: ?[]const u8) Config {
        var cfg: Config = .{};
        const path = (filePath(io, gpa, environ, path_override) catch return cfg) orelse return cfg;
        defer gpa.free(path);
        const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(64 * 1024)) catch return cfg;
        defer gpa.free(bytes);

        // JSON is the current format. `Config` is a plain value type (all
        // fixed-capacity buffers, no slices/pointers into the parse arena), so
        // we can copy the parsed value out and free the arena immediately.
        // `Config` is ~264 KB and std.json builds it plus its nested per-field
        // temporaries on the stack; in a Debug build those frames, stacked on
        // top of `app.run`'s own frames, can overflow the 8 MB main-thread stack
        // (a nondeterministic SIGSEGV in a parse-frame prologue). Parse on a
        // dedicated thread with a generous stack so the footprint never depends
        // on the caller's remaining headroom (Release was fine; this hardens
        // Debug and any future growth).
        if (parseJsonBigStack(gpa, bytes)) |parsed_value| {
            cfg = parsed_value;
            cfg.migrate();
            cfg.fillOutputDir(io, gpa, environ);
            return cfg;
        }

        // JSON that does not parse (a hand edit, a truncated write, another version's
        // field) is set aside, never migrated: the legacy parser finds nothing in it,
        // and the save after it would write the defaults over every setting.
        if (looksLikeJson(bytes)) {
            setAside(io, gpa, path);
            return cfg;
        }

        // Legacy `key = value` fallback: parse, then rewrite as JSON in place.
        var lines = std.mem.tokenizeScalar(u8, bytes, '\n');
        while (lines.next()) |line| {
            const eq = std.mem.findScalar(u8, line, '=') orelse continue;
            const key = std.mem.trim(u8, line[0..eq], " \t\r");
            const val = std.mem.trim(u8, line[eq + 1 ..], " \t\r");
            cfg.apply(key, val);
        }
        cfg.migrate();
        cfg.fillOutputDir(io, gpa, environ);
        // Best-effort in-place upgrade to JSON; a failure just means we retry
        // the migration on the next load (the settings still loaded fine).
        cfg.save(io, gpa, environ, path_override) catch |err|
            std.log.warn("config: migrate to JSON failed: {t}", .{err});
        return cfg;
    }

    fn looksLikeJson(bytes: []const u8) bool {
        const t = std.mem.trimStart(u8, bytes, " \t\r\n");
        return t.len > 0 and t[0] == '{';
    }

    /// Move an unreadable settings file to `<path>.unparsed-<unix seconds>`.
    fn setAside(io: std.Io, gpa: std.mem.Allocator, path: []const u8) void {
        const secs = @divTrunc(std.Io.Clock.real.now(io).nanoseconds, std.time.ns_per_s);
        const dest = gpa.print("{s}.unparsed-{d}", .{ path, secs }) catch return;
        defer gpa.free(dest);
        const cwd = std.Io.Dir.cwd();
        if (cwd.rename(path, cwd, dest, io)) |_| {
            std.log.warn("config: {s} is not readable; kept as {s}, starting from defaults", .{ path, dest });
        } else |err| {
            std.log.warn("config: {s} is not readable and could not be moved aside ({t}); starting from defaults", .{ path, err });
        }
    }

    /// Bring a loaded file up to `settings_version`. Every version so far reads
    /// as the flat struct above, so there is nothing to rewrite yet; a future
    /// rename adds its arm here. A newer file is left as it is.
    pub fn migrate(self: *Config) void {
        if (self.version >= settings_version) return;
        self.version = settings_version;
    }

    /// Legacy `key = value` line applier, used only to read pre-JSON config
    /// files during migration (see `load`). New writes go through `save`'s JSON
    /// path; this can be retired once no old configs remain in the wild.
    fn apply(self: *Config, key: []const u8, val: []const u8) void {
        if (std.mem.eql(u8, key, "llm_model")) self.llm_model.set(val) //
        else if (std.mem.eql(u8, key, "vision_tower")) self.vision_tower.set(val) //
        else if (std.mem.eql(u8, key, "diffusion_model")) self.diffusion_model.set(val) //
        else if (std.mem.eql(u8, key, "text_encoder")) self.text_encoder.set(val) //
        else if (std.mem.eql(u8, key, "vae")) self.vae.set(val) //
        else if (std.mem.eql(u8, key, "taesd")) self.taesd.set(val) //
        else if (std.mem.eql(u8, key, "output_dir")) self.output_dir.set(val) //
        else if (std.mem.eql(u8, key, "system_prompt")) self.system_prompt.setUnescaped(val) //
        else if (std.mem.eql(u8, key, "steps")) {
            self.steps = std.fmt.parseInt(usize, val, 10) catch self.steps;
        } else if (std.mem.eql(u8, key, "width")) {
            self.width = std.fmt.parseInt(usize, val, 10) catch self.width;
        } else if (std.mem.eql(u8, key, "height")) {
            self.height = std.fmt.parseInt(usize, val, 10) catch self.height;
        } else if (std.mem.eql(u8, key, "sampler")) {
            if (Sampler.fromStr(val)) |s| self.sampler = s;
        } else if (std.mem.eql(u8, key, "prompt_syntax")) {
            if (PromptSyntax.fromStr(val)) |x| self.prompt_syntax = x;
        } else if (std.mem.eql(u8, key, "emphasis")) {
            if (Emphasis.fromStr(val)) |x| self.emphasis = x;
        } else if (std.mem.eql(u8, key, "compat")) {
            if (Compat.fromStr(val)) |x| self.compat = x;
        } else if (std.mem.eql(u8, key, "scheduler")) {
            if (Scheduler.fromStr(val)) |s| self.scheduler = s;
        } else if (std.mem.eql(u8, key, "preview")) {
            if (Preview.fromStr(val)) |p| self.preview = p;
        } else if (std.mem.eql(u8, key, "taesd_size")) {
            if (TaesdSize.fromStr(val)) |t| self.taesd_size = t;
        } else if (std.mem.eql(u8, key, "vram_split")) {
            self.vram_split = std.math.clamp(std.fmt.parseFloat(f32, val) catch self.vram_split, 0, 1);
        } else if (std.mem.eql(u8, key, "vram_limit_frac")) {
            self.vram_limit_frac = std.math.clamp(std.fmt.parseFloat(f32, val) catch self.vram_limit_frac, 0, 1);
        } else if (std.mem.eql(u8, key, "llm_backend")) {
            if (Backend.fromStr(val)) |b| self.llm_backend = b;
        } else if (std.mem.eql(u8, key, "diff_backend")) {
            if (Backend.fromStr(val)) |b| self.diff_backend = b;
        } else if (std.mem.eql(u8, key, "vae_decode")) {
            if (VaeDecode.fromStr(val)) |v| self.vae_decode = v;
        } else if (std.mem.eql(u8, key, "te_act")) {
            if (Precision.fromStr(val)) |v| self.te_act = v;
        } else if (std.mem.eql(u8, key, "dit_act")) {
            if (Precision.fromStr(val)) |v| self.dit_act = v;
        } else if (std.mem.eql(u8, key, "vae_act")) {
            if (Precision.fromStr(val)) |v| self.vae_act = v;
        } else if (std.mem.eql(u8, key, "reasoning")) {
            self.reasoning = std.mem.eql(u8, val, "true");
        } else if (std.mem.eql(u8, key, "reasoning_effort")) {
            if (ReasoningEffort.fromStr(val)) |e| {
                self.reasoning_effort = e;
                self.reasoning_effort_explicit = true;
            }
        } else if (std.mem.eql(u8, key, "gemma4_canonical_template")) {
            self.gemma4_canonical_template = std.mem.eql(u8, val, "true");
        } else if (std.mem.eql(u8, key, "qwen35_fixed_template")) {
            self.qwen35_fixed_template = std.mem.eql(u8, val, "true");
        } else if (std.mem.eql(u8, key, "vision_budget")) {
            if (VisionBudget.fromStr(val)) |b| self.vision_budget = b;
        } else if (std.mem.eql(u8, key, "kv_dtype")) {
            if (KvDtype.fromStr(val)) |d| self.kv_dtype = d;
        } else if (std.mem.eql(u8, key, "weight_read")) {
            if (WeightRead.fromStr(val)) |w| self.weight_read = w;
        } else if (std.mem.eql(u8, key, "temperature")) {
            self.sampling.temperature = std.fmt.parseFloat(f32, val) catch self.sampling.temperature;
        } else if (std.mem.eql(u8, key, "top_k")) {
            self.sampling.top_k = std.fmt.parseInt(usize, val, 10) catch self.sampling.top_k;
        } else if (std.mem.eql(u8, key, "top_p")) {
            self.sampling.top_p = std.fmt.parseFloat(f32, val) catch self.sampling.top_p;
        } else if (std.mem.eql(u8, key, "min_p")) {
            self.sampling.min_p = std.fmt.parseFloat(f32, val) catch self.sampling.min_p;
        } else if (std.mem.eql(u8, key, "repeat_penalty")) {
            self.sampling.repeat_penalty = std.fmt.parseFloat(f32, val) catch self.sampling.repeat_penalty;
        } else if (std.mem.eql(u8, key, "repeat_last_n")) {
            self.sampling.repeat_last_n = std.fmt.parseInt(usize, val, 10) catch self.sampling.repeat_last_n;
        } else if (std.mem.eql(u8, key, "presence_penalty")) {
            self.sampling.presence_penalty = std.fmt.parseFloat(f32, val) catch self.sampling.presence_penalty;
        } else if (std.mem.eql(u8, key, "frequency_penalty")) {
            self.sampling.frequency_penalty = std.fmt.parseFloat(f32, val) catch self.sampling.frequency_penalty;
        } else if (std.mem.eql(u8, key, "regen_cache_mb")) {
            self.regen_cache_mb = std.fmt.parseInt(usize, val, 10) catch self.regen_cache_mb;
        } else if (std.mem.eql(u8, key, "max_new_tokens")) {
            self.max_new_tokens = std.fmt.parseInt(usize, val, 10) catch self.max_new_tokens;
        } else if (std.mem.eql(u8, key, "preset")) {
            if (parsePreset(val)) |pr| {
                if (self.presets.count < max_presets) {
                    self.presets.items[self.presets.count] = pr;
                    self.presets.count += 1;
                }
            }
        } else if (std.mem.eql(u8, key, "win_w")) {
            self.win_w = std.fmt.parseInt(usize, val, 10) catch self.win_w;
        } else if (std.mem.eql(u8, key, "win_h")) {
            self.win_h = std.fmt.parseInt(usize, val, 10) catch self.win_h;
        } else if (std.mem.eql(u8, key, "win_x")) {
            self.win_x = std.fmt.parseInt(i32, val, 10) catch self.win_x;
        } else if (std.mem.eql(u8, key, "win_y")) {
            self.win_y = std.fmt.parseInt(i32, val, 10) catch self.win_y;
        } else if (std.mem.eql(u8, key, "win_max")) {
            self.win_max = std.mem.eql(u8, val, "true");
        } else if (std.mem.eql(u8, key, "viewer_w")) {
            self.viewer_w = std.fmt.parseInt(usize, val, 10) catch self.viewer_w;
        } else if (std.mem.eql(u8, key, "viewer_h")) {
            self.viewer_h = std.fmt.parseInt(usize, val, 10) catch self.viewer_h;
        } else if (std.mem.eql(u8, key, "viewer_x")) {
            self.viewer_x = std.fmt.parseInt(i32, val, 10) catch self.viewer_x;
        } else if (std.mem.eql(u8, key, "viewer_y")) {
            self.viewer_y = std.fmt.parseInt(i32, val, 10) catch self.viewer_y;
        } else if (std.mem.eql(u8, key, "viewer_max")) {
            self.viewer_max = std.mem.eql(u8, val, "true");
        }
    }

    fn pathEql(a: *const PathBuf, b: *const PathBuf) bool {
        return std.mem.eql(u8, a.slice(), b.slice());
    }

    /// Serialize settings to disk as JSON (creating the parent dir if needed).
    /// The document is derived straight from this struct by `std.json`, so it
    /// stays in sync with the fields automatically, no per-field template.
    /// `path_override` bypasses the well-known location (used by `--config`).
    pub fn save(self: *const Config, io: std.Io, gpa: std.mem.Allocator, environ: *const Environ, path_override: ?[]const u8) !void {
        const path = (try filePath(io, gpa, environ, path_override)) orelse return error.NoConfigDir;
        defer gpa.free(path);

        const json = try std.json.Stringify.valueAlloc(gpa, self.*, .{ .whitespace = .indent_2 });
        defer gpa.free(json);

        if (std.Io.Dir.path.dirname(path)) |dir| {
            std.Io.Dir.cwd().createDirPath(io, dir) catch |err| switch (err) {
                error.PathAlreadyExists => {},
                else => return err,
            };
        }
        // The file holds every remote host's token and pinned certificate, so
        // it is the user's alone. A create does not touch an existing file's
        // mode, which is why it is set either way.
        const perms: std.Io.Dir.Permissions = if (builtin.target.os.tag == .windows) .default_file else .fromMode(0o600);
        const f = try std.Io.Dir.cwd().createFile(io, path, .{ .permissions = perms });
        defer f.close(io);
        if (builtin.target.os.tag != .windows) f.setPermissions(io, perms) catch {};
        try f.writeStreamingAll(io, json);
    }
};

/// The `Config` fields the host reads: what a client pushes on the wire, and
/// all it pushes. Everything else is the client's (window geometry, saved
/// prompts and presets, folder memories, the output folder). Adding a field
/// the engine reads means adding its name here, or the engine never sees it.
pub const host_fields = [_][]const u8{
    "llm_model",                 "vision_tower",          "diffusion_model",
    "text_encoder",              "text_encoder_2",        "vae",
    "taesd",                     "loras",                 "steps",
    "width",                     "height",                "sampler",
    "scheduler",                 "prompt_syntax",         "emphasis",
    "compat",                    "preview",               "taesd_size",
    "vram_split",                "vram_limit_frac",       "llm_backend",
    "diff_backend",              "vae_decode",            "hash_models",
    "system_prompt",             "reasoning",             "reasoning_effort",
    "reasoning_effort_explicit", "image_tool_result",     "image_tool",
    "gemma4_canonical_template", "qwen35_fixed_template", "weight_noise",
    "weight_noise_curve",        "weight_noise_amount",   "kv_dtype",
    "weight_read",               "vision_budget",         "regen_cache_mb",
    "max_new_tokens",            "sampling",              "te_act",
    "dit_act",                   "vae_act",               "reasoning_markers",
    "cond_noise",                "cond_noise_curve",      "cond_noise_amount",
    "cond_noise_shape",          "cond_noise_keep_norm",  "cond_noise_negative",
    "cond_steers",               "act_dirs",              "act_scale",
    "act_op",                    "act_curve",             "act_keep_norm",
};

/// `Config` cut down to `host_fields`, each with the type and default it has
/// there: a struct built from the names, so nothing can be spelled twice.
pub const HostSettings = Subset(Config, &host_fields);

fn Subset(comptime T: type, comptime names: []const []const u8) type {
    @setEvalBranchQuota(20_000);
    const src = @typeInfo(T).@"struct";
    var types: [names.len]type = undefined;
    var attrs: [names.len]std.lang.Type.Struct.FieldAttributes = undefined;
    for (names, &types, &attrs) |name, *ty, *at| {
        const i = for (src.field_names, 0..) |n, i| {
            if (std.mem.eql(u8, n, name)) break i;
        } else @compileError("Config has no field named " ++ name);
        ty.* = src.field_types[i];
        at.* = src.field_attrs[i];
    }
    return @Struct(.auto, null, names, &types, &attrs);
}

pub fn hostSettings(cfg: *const Config) HostSettings {
    var h: HostSettings = undefined;
    inline for (host_fields) |name| @field(h, name) = @field(cfg, name);
    return h;
}

pub fn applyHost(cfg: *Config, h: *const HostSettings) void {
    inline for (host_fields) |name| @field(cfg, name) = @field(h, name);
}

/// Clean an entry name (preset or system prompt) for storage/lookup: trim
/// whitespace and drop the reserved '|' separator (and CR/LF). Returns a slice
/// into `buf`, or null when nothing printable is left. `buf` bounds the length
/// (leaving room for the trailing nul a `TextBuf` needs).
fn cleanName(raw: []const u8, buf: []u8) ?[]const u8 {
    var n: usize = 0;
    for (std.mem.trim(u8, raw, " \t\r\n")) |ch| {
        if (ch == '|' or ch == '\n' or ch == '\r') continue;
        if (n >= buf.len - 1) break; // TextBuf needs a trailing nul
        buf[n] = ch;
        n += 1;
    }
    return if (n == 0) null else buf[0..n];
}

/// Parse one `preset = name|t|k|p|minp|rp|rln|pp|fp` value. Null (line skipped)
/// on any malformed field, so a hand-edited config can't half-apply a preset.
fn parsePreset(val: []const u8) ?Preset {
    var it = std.mem.splitScalar(u8, val, '|');
    var buf: [max_preset_name]u8 = undefined;
    const name = cleanName(it.next() orelse return null, buf[0..]) orelse return null;
    var pr: Preset = .{};
    pr.name.set(name);
    const s = &pr.sampling;
    inline for (.{ "temperature", "top_k", "top_p", "min_p", "repeat_penalty", "repeat_last_n", "presence_penalty", "frequency_penalty" }) |field| {
        const raw = std.mem.trim(u8, it.next() orelse return null, " \t");
        const F = @TypeOf(@field(s, field));
        @field(s, field) = switch (@typeInfo(F)) {
            .float => std.fmt.parseFloat(F, raw) catch return null,
            else => std.fmt.parseInt(F, raw, 10) catch return null,
        };
    }
    return pr;
}

/// Test-only: a per-PROCESS unique config filename. These tests are compiled
/// into several gui test binaries (config.zig is imported by the diffuser and
/// chat test roots too), which `zig build gui-test` runs in PARALLEL from the
/// same cwd, a fixed filename races across binaries and flakes.
fn testFile(buf: []u8, comptime tag: []const u8) []const u8 {
    // `std.posix.system` has no getpid on Windows, where the pid is a DWORD.
    const pid: u32 = if (@import("builtin").target.os.tag == .windows)
        std.os.windows.GetCurrentProcessId()
    else
        @intCast(std.posix.system.getpid());
    return std.mem.print(buf, ".gui-config-{s}-test.{d}", .{ tag, pid }) catch unreachable;
}

test "PathBuf opt/set round-trips and reports empty as null" {
    var p: PathBuf = .{};
    try std.testing.expect(p.opt() == null);
    p.set("/models/foo.gguf");
    try std.testing.expectEqualStrings("/models/foo.gguf", p.opt().?);
    p.set("");
    try std.testing.expect(p.opt() == null);
}

test "Config.apply parses keys and tolerates junk" {
    var cfg: Config = .{};
    try std.testing.expect(!cfg.reasoning_effort_explicit);
    cfg.apply("reasoning_effort", "medium");
    try std.testing.expect(cfg.reasoning_effort_explicit);
    cfg.apply("llm_model", "/a/b.gguf");
    cfg.apply("steps", "30");
    cfg.apply("preview", "latent2rgb");
    cfg.apply("width", "not-a-number");
    cfg.apply("bogus", "ignored");
    try std.testing.expectEqualStrings("/a/b.gguf", cfg.llm_model.opt().?);
    try std.testing.expectEqual(@as(usize, 30), cfg.steps);
    try std.testing.expectEqual(Preview.latent2rgb, cfg.preview);
    try std.testing.expectEqual(@as(usize, 1024), cfg.width); // unchanged on junk
}

test "apply parses the sampler and leaves it alone on junk" {
    var cfg: Config = .{};
    try std.testing.expectEqual(Sampler.euler, cfg.sampler); // default
    cfg.apply("sampler", "dpmpp_2m_sde_heun");
    try std.testing.expectEqual(Sampler.dpmpp_2m_sde_heun, cfg.sampler);
    cfg.apply("sampler", "dpmpp_2m_sde");
    try std.testing.expectEqual(Sampler.dpmpp_2m_sde, cfg.sampler);
    // A stale/unknown name must not silently reset the sampler to Euler, that would
    // change what a saved config renders.
    // `dpm_adaptive` is a real ComfyUI sampler this engine does not have (it picks
    // its own step count, so it does not fit a fixed schedule), which keeps this an
    // honest stale-name case rather than a typo.
    cfg.apply("sampler", "dpm_adaptive");
    try std.testing.expectEqual(Sampler.dpmpp_2m_sde, cfg.sampler);
}

test "apply parses the scheduler, including the model-default sentinel" {
    var cfg: Config = .{};
    try std.testing.expectEqual(Scheduler.default, cfg.scheduler);
    cfg.apply("scheduler", "karras");
    try std.testing.expectEqual(Scheduler.karras, cfg.scheduler);
    cfg.apply("scheduler", "kl_optimal");
    try std.testing.expectEqual(Scheduler.kl_optimal, cfg.scheduler);
    // `default` must survive a round trip, it is not a stand-in for `normal`, it means
    // "whatever this architecture samples with", which differs per family.
    cfg.apply("scheduler", "default");
    try std.testing.expectEqual(Scheduler.default, cfg.scheduler);
    cfg.apply("scheduler", "karras_exponential"); // unknown: unchanged
    try std.testing.expectEqual(Scheduler.default, cfg.scheduler);
}

test "apply parses taesd_size and maps to a latent divisor" {
    var cfg: Config = .{};
    try std.testing.expectEqual(TaesdSize.quarter, cfg.taesd_size); // default
    try std.testing.expectEqual(@as(usize, 4), cfg.taesd_size.divisor());

    cfg.apply("taesd_size", "sixth");
    try std.testing.expectEqual(TaesdSize.sixth, cfg.taesd_size);
    try std.testing.expectEqual(@as(usize, 6), cfg.taesd_size.divisor());

    cfg.apply("taesd_size", "full");
    try std.testing.expectEqual(@as(usize, 1), cfg.taesd_size.divisor());

    cfg.apply("taesd_size", "garbage"); // unchanged on junk
    try std.testing.expectEqual(TaesdSize.full, cfg.taesd_size);
}

test "apply parses the reasoning flag (default on)" {
    var cfg: Config = .{};
    try std.testing.expect(cfg.reasoning); // on by default
    cfg.apply("reasoning", "false");
    try std.testing.expect(!cfg.reasoning);
    cfg.apply("reasoning", "true");
    try std.testing.expect(cfg.reasoning);
    try std.testing.expectEqual(ReasoningEffort.high, cfg.reasoning_effort);
    cfg.apply("reasoning_effort", "medium");
    try std.testing.expectEqual(ReasoningEffort.medium, cfg.reasoning_effort);
    cfg.apply("reasoning_effort", "garbage");
    try std.testing.expectEqual(ReasoningEffort.medium, cfg.reasoning_effort);
}

test "apply parses weight_read (default pread) and ignores junk" {
    var cfg: Config = .{};
    try std.testing.expectEqual(WeightRead.pread, cfg.weight_read);
    cfg.apply("weight_read", "buffered");
    try std.testing.expectEqual(WeightRead.buffered, cfg.weight_read);
    cfg.apply("weight_read", "mmap");
    try std.testing.expectEqual(WeightRead.mmap, cfg.weight_read);
    cfg.apply("weight_read", "garbage"); // unchanged on junk
    try std.testing.expectEqual(WeightRead.mmap, cfg.weight_read);
    // It governs LOADING only: neither reload predicate may notice it, or a
    // read-mode flip would needlessly reload multi-GB weights / rebuild the KV.
    var other: Config = cfg;
    other.weight_read = .pread;
    try std.testing.expect(cfg.llmReloadEql(&other));
    try std.testing.expect(cfg.ctxReloadEql(&other));
}

test "apply parses kv_dtype (default f32) and ctxReloadEql tracks it" {
    var cfg: Config = .{};
    try std.testing.expectEqual(KvDtype.f32, cfg.kv_dtype); // default
    cfg.apply("kv_dtype", "f16");
    try std.testing.expectEqual(KvDtype.f16, cfg.kv_dtype);
    cfg.apply("kv_dtype", "garbage"); // unchanged on junk
    try std.testing.expectEqual(KvDtype.f16, cfg.kv_dtype);

    // ctxReloadEql: false only when kv_dtype differs (weights stay resident).
    const base: Config = .{};
    try std.testing.expect(base.ctxReloadEql(&base));
    try std.testing.expect(!cfg.ctxReloadEql(&base));
    // A kv_dtype change must NOT trip llmReloadEql (that would reload weights).
    try std.testing.expect(cfg.llmReloadEql(&base));
}

test "regen_cache_mb: default, apply, junk tolerance, save/load, live-only" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var cfg: Config = .{};
    try std.testing.expectEqual(@as(usize, 2048), cfg.regen_cache_mb); // default 2 GB
    cfg.apply("regen_cache_mb", "512");
    try std.testing.expectEqual(@as(usize, 512), cfg.regen_cache_mb);
    cfg.apply("regen_cache_mb", "junk"); // unchanged on junk
    try std.testing.expectEqual(@as(usize, 512), cfg.regen_cache_mb);

    // Never load- or context-affecting: applied live at the next turn.
    const base: Config = .{};
    try std.testing.expect(cfg.llmReloadEql(&base));
    try std.testing.expect(cfg.ctxReloadEql(&base));

    // Round-trips through the config file (it lives in the appended section).
    var fbuf: [64]u8 = undefined;
    const file = testFile(&fbuf, "regen");
    defer std.Io.Dir.cwd().deleteFile(io, file) catch {};
    var environ: Environ = .init(gpa);
    defer environ.deinit();
    try cfg.save(io, gpa, &environ, file);
    const back = Config.load(io, gpa, &environ, file);
    try std.testing.expectEqual(@as(usize, 512), back.regen_cache_mb);
}

test "noise curve library: built-ins, upsert, delete, match-by-expression" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var cfg: Config = .{};
    // A fresh config ships a usable library, so the composer dropdown is not
    // empty before anyone has written an expression.
    try std.testing.expect(cfg.noise_curves.count >= 4);
    const front = cfg.findNoiseCurve("front") orelse return error.MissingBuiltin;
    try std.testing.expectEqualStrings("a*(1-t)^2", cfg.noise_curves.items[front].curve.slice());
    // That they PARSE is asserted in core, next to the evaluator: this file
    // deliberately imports nothing but std + known-folders (see build.zig), so it
    // cannot evaluate a curve. `noise_curve`'s "documented shapes" test covers the
    // same five strings.

    // The composer names the live curve by matching its EXPRESSION, so that a
    // curve edited in Settings stops claiming to be the preset it came from.
    try std.testing.expectEqual(cfg.noiseCurveMatching("a*(1-t)^2"), front);
    try std.testing.expectEqual(@as(?usize, null), cfg.noiseCurveMatching("0.123*t"));

    const n0 = cfg.noise_curves.count;
    try std.testing.expect(cfg.upsertNoiseCurve("  mine  ", "0.5*(1-t)^3"));
    try std.testing.expectEqual(n0 + 1, cfg.noise_curves.count);
    const mine = cfg.findNoiseCurve("mine") orelse return error.NotSaved;
    try std.testing.expectEqualStrings("mine", cfg.noise_curves.items[mine].name.slice()); // trimmed
    // Same name replaces rather than duplicating.
    try std.testing.expect(cfg.upsertNoiseCurve("mine", "0.9*(1-t)"));
    try std.testing.expectEqual(n0 + 1, cfg.noise_curves.count);
    try std.testing.expectEqualStrings("0.9*(1-t)", cfg.noise_curves.items[mine].curve.slice());
    // An unnameable entry is refused rather than saved blank.
    try std.testing.expect(!cfg.upsertNoiseCurve("   ", "0.1"));

    var fbuf: [64]u8 = undefined;
    const file = testFile(&fbuf, "ncurves");
    defer std.Io.Dir.cwd().deleteFile(io, file) catch {};
    var environ: Environ = .init(gpa);
    defer environ.deinit();
    try cfg.save(io, gpa, &environ, file);
    const back = Config.load(io, gpa, &environ, file);
    try std.testing.expectEqual(cfg.noise_curves.count, back.noise_curves.count);
    const mine_back = back.findNoiseCurve("mine") orelse return error.LostOnReload;
    try std.testing.expectEqualStrings("0.9*(1-t)", back.noise_curves.items[mine_back].curve.slice());

    // Delete removes exactly one and keeps the rest in order.
    var cfg2 = cfg;
    try std.testing.expect(cfg2.removeNoiseCurveNamed("mine"));
    try std.testing.expectEqual(n0, cfg2.noise_curves.count);
    try std.testing.expectEqual(@as(?usize, null), cfg2.findNoiseCurve("mine"));
    try std.testing.expect(cfg2.findNoiseCurve("front") != null);
    try std.testing.expect(!cfg2.removeNoiseCurveNamed("mine")); // already gone
}

test "Config's own parse skips unknown keys, keeps defaults for missing ones, refuses a repeat" {
    const gpa = std.testing.allocator;
    const got = Config.parseJsonBigStack(gpa,
        \\{"steps": 7, "no_such_key": {"steps": 99, "list": [1, 2]}, "width": 640,
        \\ "expanders": [{"name": "only", "text": "t", "style": "tags"}]}
    ) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(usize, 7), got.steps);
    try std.testing.expectEqual(@as(usize, 640), got.width);
    try std.testing.expectEqual(@as(Config, .{}).height, got.height);
    try std.testing.expectEqual(@as(usize, 1), got.expanders.count);
    try std.testing.expectEqual(PromptStyle.tags, got.expanders.items[0].style);
    // Unset here, so the built-in library a fresh config carries.
    try std.testing.expectEqual(@as(Config, .{}).noise_curves.count, got.noise_curves.count);
    try std.testing.expect(Config.parseJsonBigStack(gpa, "{\"steps\": 3, \"steps\": 4}") == null);
}

test "expander library: built-ins, the studio's pick, upsert, delete, round-trip" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var cfg: Config = .{};
    var per_style: [2]usize = .{ 0, 0 };
    for (cfg.expanders.slice()) |*e| {
        per_style[@backingInt(e.style)] += 1;
        // `TextBuf.set` truncates without a word: a built-in must fit whole.
        errdefer std.debug.print("built-in expander '{s}' is cut off\n", .{e.name.slice()});
        try std.testing.expect(e.text.slice().len + 1 < max_expander_text);
        try std.testing.expect(std.mem.find(u8, e.text.slice(), "Reply with") != null);
    }
    try std.testing.expectEqual([2]usize{ 2, 2 }, per_style);

    // No pick: the first of the model's style.
    try std.testing.expectEqual(PromptStyle.tags, cfg.expanderFor(.tags).?.style);
    try std.testing.expectEqual(PromptStyle.prose, cfg.expanderFor(.prose).?.style);
    // A pick wins over the style, until it no longer exists.
    cfg.studio_expander.set("Prose, plain");
    try std.testing.expectEqualStrings("Prose, plain", cfg.expanderFor(.tags).?.name.slice());
    try std.testing.expect(cfg.removeExpanderNamed("Prose, plain"));
    try std.testing.expectEqual(PromptStyle.tags, cfg.expanderFor(.tags).?.style);

    const n0 = cfg.expanders.count;
    try std.testing.expect(cfg.upsertExpander("  mine  ", "write tags", .tags));
    try std.testing.expectEqual(n0 + 1, cfg.expanders.count);
    try std.testing.expect(cfg.upsertExpander("mine", "write prose", .prose));
    try std.testing.expectEqual(n0 + 1, cfg.expanders.count);
    const mine = cfg.findExpander("mine") orelse return error.NotSaved;
    try std.testing.expectEqualStrings("write prose", cfg.expanders.items[mine].text.slice());
    try std.testing.expectEqual(PromptStyle.prose, cfg.expanders.items[mine].style);
    try std.testing.expect(!cfg.upsertExpander("   ", "x", .tags));
    cfg.studio_expander.set("mine");
    cfg.studio_expand_reasoning = true;
    cfg.studio_expand_effort = .low;

    var fbuf: [64]u8 = undefined;
    const file = testFile(&fbuf, "expanders");
    defer std.Io.Dir.cwd().deleteFile(io, file) catch {};
    var environ: Environ = .init(gpa);
    defer environ.deinit();
    try cfg.save(io, gpa, &environ, file);
    const back = Config.load(io, gpa, &environ, file);
    try std.testing.expectEqual(cfg.expanders.count, back.expanders.count);
    try std.testing.expectEqualStrings("write prose", back.expanderFor(.tags).?.text.slice());
    try std.testing.expect(back.studio_expand_reasoning);
    try std.testing.expectEqual(ReasoningEffort.low, back.studio_expand_effort);

    // Restoring brings the shipped four back as shipped and keeps the user's own.
    var restored = back;
    _ = restored.upsertExpander("Tags, concise", "edited", .prose);
    try std.testing.expect(restored.restoreBuiltinExpanders());
    try std.testing.expectEqual(@as(usize, 5), restored.expanders.count);
    try std.testing.expect(restored.findExpander("mine") != null);
    const concise = restored.findExpander("Tags, concise") orelse return error.NotRestored;
    try std.testing.expectEqual(PromptStyle.tags, restored.expanders.items[concise].style);
    try std.testing.expect(!std.mem.eql(u8, "edited", restored.expanders.items[concise].text.slice()));

    // An emptied library stays empty: the built-ins seed a missing key only.
    var empty = cfg;
    while (empty.expanders.count > 0) _ = empty.removeExpanderNamed(empty.expanders.items[0].name.slice());
    try std.testing.expect(empty.expanderFor(.prose) == null);
    try empty.save(io, gpa, &environ, file);
    const back_empty = Config.load(io, gpa, &environ, file);
    try std.testing.expectEqual(@as(usize, 0), back_empty.expanders.count);
}

test "weight_noise: defaults, save/load, live-only" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var cfg: Config = .{};
    try std.testing.expect(!cfg.weight_noise); // off unless asked for
    try std.testing.expectEqualStrings("a*(1-t)^2", cfg.weight_noise_curve.slice());
    try std.testing.expectEqual(@as(f32, 0.08), cfg.weight_noise_amount);

    cfg.weight_noise = true;
    cfg.weight_noise_curve.set("max(0, a*(1-t/0.5))");
    cfg.weight_noise_amount = 0.35;

    // Neither a load nor a context change: sigma is an atomic the decode kernels
    // re-read per launch, so the composer toggle takes effect without touching
    // the resident weights or the KV cache.
    const base: Config = .{};
    try std.testing.expect(cfg.llmReloadEql(&base));
    try std.testing.expect(cfg.ctxReloadEql(&base));

    var fbuf: [64]u8 = undefined;
    const file = testFile(&fbuf, "wnoise");
    defer std.Io.Dir.cwd().deleteFile(io, file) catch {};
    var environ: Environ = .init(gpa);
    defer environ.deinit();
    try cfg.save(io, gpa, &environ, file);
    const back = Config.load(io, gpa, &environ, file);
    try std.testing.expect(back.weight_noise);
    try std.testing.expectEqualStrings("max(0, a*(1-t/0.5))", back.weight_noise_curve.slice());
    try std.testing.expectEqual(@as(f32, 0.35), back.weight_noise_amount);
}

test "max_new_tokens: default, apply, junk tolerance, save/load, live-only" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var cfg: Config = .{};
    try std.testing.expectEqual(@as(usize, 2048), cfg.max_new_tokens); // default
    cfg.apply("max_new_tokens", "8192");
    try std.testing.expectEqual(@as(usize, 8192), cfg.max_new_tokens);
    cfg.apply("max_new_tokens", "junk"); // unchanged on junk
    try std.testing.expectEqual(@as(usize, 8192), cfg.max_new_tokens);
    cfg.apply("max_new_tokens", "0"); // 0 is a REAL value ("no explicit cap")
    try std.testing.expectEqual(@as(usize, 0), cfg.max_new_tokens);

    // Never load- or context-affecting: applied live at the next turn. This is
    // what keeps a change from reloading multi-GB weights or rebuilding the KV.
    const base: Config = .{};
    try std.testing.expect(cfg.llmReloadEql(&base));
    try std.testing.expect(cfg.ctxReloadEql(&base));

    // Round-trips through the config file, including the 0 sentinel.
    var fbuf: [64]u8 = undefined;
    const file = testFile(&fbuf, "maxnew");
    defer std.Io.Dir.cwd().deleteFile(io, file) catch {};
    var environ: Environ = .init(gpa);
    defer environ.deinit();
    try cfg.save(io, gpa, &environ, file);
    const back = Config.load(io, gpa, &environ, file);
    try std.testing.expectEqual(@as(usize, 0), back.max_new_tokens);
}

test "multi-line system prompt survives a JSON save/load round-trip" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var fbuf: [64]u8 = undefined;
    const file = testFile(&fbuf, "prompt");
    defer std.Io.Dir.cwd().deleteFile(io, file) catch {};

    var environ: Environ = .init(gpa);
    defer environ.deinit();

    // Newlines, backslashes and quotes are all handled natively by JSON, no
    // escaping helper needed the way the old key=value format required.
    var a: Config = .{};
    a.system_prompt.set("line one\nline two\\end \"quoted\"");
    try a.save(io, gpa, &environ, file);

    const b = Config.load(io, gpa, &environ, file);
    try std.testing.expectEqualStrings("line one\nline two\\end \"quoted\"", b.system_prompt.slice());
}

// A model_dirs list of plain strings, as a hand edit writes it: a load that once rewrote
// the whole file as defaults.
test "load sets an unreadable JSON file aside and writes nothing over it" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var fbuf: [64]u8 = undefined;
    const file = testFile(&fbuf, "unparsed");
    defer std.Io.Dir.cwd().deleteFile(io, file) catch {};
    var environ: Environ = .init(gpa);
    defer environ.deinit();

    std.testing.log_level = .err; // the set-aside warns on purpose
    const bad = "{\n  \"llm_model\": \"/m.gguf\",\n  \"model_dirs\": [\"/models\"]\n}\n";
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = file, .data = bad });
    const cfg = Config.load(io, gpa, &environ, file);
    try std.testing.expect(cfg.llm_model.opt() == null);

    // Nothing at the path, and the original bytes beside it.
    try std.testing.expectError(error.FileNotFound, std.Io.Dir.cwd().access(io, file, .{}));
    var dir = try std.Io.Dir.cwd().openDir(io, ".", .{ .iterate = true });
    defer dir.close(io);
    var it = dir.iterate();
    var found = false;
    while (try it.next(io)) |e| {
        if (!std.mem.startsWith(u8, e.name, file) or e.name.len == file.len) continue;
        const kept = try dir.readFileAlloc(io, e.name, gpa, .limited(64 * 1024));
        defer gpa.free(kept);
        dir.deleteFile(io, e.name) catch {};
        try std.testing.expectEqualStrings(bad, kept);
        try std.testing.expect(std.mem.find(u8, e.name, ".unparsed-") != null);
        found = true;
    }
    try std.testing.expect(found);
}

test "load migrates a legacy key=value file to JSON in place" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var fbuf: [64]u8 = undefined;
    const file = testFile(&fbuf, "legacy");
    defer std.Io.Dir.cwd().deleteFile(io, file) catch {};

    var environ: Environ = .init(gpa);
    defer environ.deinit();

    // Hand-write an old-format file (with an escaped multi-line prompt and a
    // pipe-delimited preset) and confirm load parses it...
    const legacy =
        "llm_model = /m.gguf\n" ++
        "steps = 30\n" ++
        "llm_backend = cuda\n" ++
        "temperature = 1.2\n" ++
        "system_prompt = hello\\nworld\n" ++
        "preset = creative|1.4|40|0.98|0|1|64|0|0\n";
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = file, .data = legacy });

    const a = Config.load(io, gpa, &environ, file);
    try std.testing.expectEqualStrings("/m.gguf", a.llm_model.opt().?);
    try std.testing.expectEqual(@as(usize, 30), a.steps);
    try std.testing.expectEqual(Backend.cuda, a.llm_backend);
    try std.testing.expectEqual(@as(f32, 1.2), a.sampling.temperature);
    try std.testing.expectEqualStrings("hello\nworld", a.system_prompt.slice());
    try std.testing.expectEqual(@as(usize, 1), a.presets.count);
    try std.testing.expectEqualStrings("creative", a.presets.items[0].name.slice());

    // ...and that the file on disk was rewritten as JSON (parses back cleanly
    // via the JSON path, i.e. a second load doesn't hit the legacy fallback).
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, file, gpa, .limited(64 * 1024));
    defer gpa.free(bytes);
    try std.testing.expect(bytes.len > 0 and bytes[0] == '{');
    // Through `parseJsonBigStack`, the same door `load` uses, not a bare
    // `parseFromSlice`: `Config` is ~264 KB by value and std.json's recursive
    // `innerParse` needs a stack that scales with the field count, so parsing it
    // on the test runner's own stack segfaults the moment someone adds a field.
    const parsed = Config.parseJsonBigStack(gpa, bytes) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualStrings("/m.gguf", parsed.llm_model.opt().?);
}

test "default system prompt is populated on a fresh Config" {
    const cfg: Config = .{};
    try std.testing.expectEqualStrings(default_system_prompt, cfg.system_prompt.slice());
}

test "apply parses vram meter fractions, clamps to [0,1], tolerates junk" {
    var cfg: Config = .{};
    cfg.apply("vram_split", "0.5");
    cfg.apply("vram_limit_frac", "0.8");
    try std.testing.expectEqual(@as(f32, 0.5), cfg.vram_split);
    try std.testing.expectEqual(@as(f32, 0.8), cfg.vram_limit_frac);
    cfg.apply("vram_limit_frac", "1.7"); // clamped to 1
    try std.testing.expectEqual(@as(f32, 1.0), cfg.vram_limit_frac);
    cfg.apply("vram_split", "junk"); // unchanged on junk
    try std.testing.expectEqual(@as(f32, 0.5), cfg.vram_split);
}

test "apply parses backends and vae_decode, tolerates junk" {
    var cfg: Config = .{};
    // Defaults: each host picks from its own devices.
    try std.testing.expectEqual(Backend.auto, cfg.llm_backend);
    try std.testing.expectEqual(Backend.auto, cfg.diff_backend);
    try std.testing.expectEqual(VaeDecode.auto, cfg.vae_decode);

    cfg.apply("llm_backend", "cuda");
    cfg.apply("diff_backend", "vulkan");
    cfg.apply("vae_decode", "cpu_tiled");
    try std.testing.expectEqual(Backend.cuda, cfg.llm_backend);
    try std.testing.expectEqual(Backend.vulkan, cfg.diff_backend);
    try std.testing.expectEqual(VaeDecode.cpu_tiled, cfg.vae_decode);

    cfg.apply("llm_backend", "auto");
    try std.testing.expectEqual(Backend.auto, cfg.llm_backend);

    // Unrecognized values leave the field unchanged.
    cfg.apply("diff_backend", "bogus");
    cfg.apply("vae_decode", "sideways");
    try std.testing.expectEqual(Backend.vulkan, cfg.diff_backend);
    try std.testing.expectEqual(VaeDecode.cpu_tiled, cfg.vae_decode);
}

test "save/load round-trips the new backend + decode fields" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    // `path_override` is used verbatim and bypasses the known-folders lookup, so
    // a plain relative file in cwd exercises the real save/load template path.
    var fbuf: [64]u8 = undefined;
    const file = testFile(&fbuf, "roundtrip");
    defer std.Io.Dir.cwd().deleteFile(io, file) catch {};

    var environ: Environ = .init(gpa); // unused with an override; just needs to exist
    defer environ.deinit();

    var a: Config = .{};
    a.llm_model.set("/m.gguf");
    a.llm_backend = .cuda;
    a.diff_backend = .vulkan;
    a.vae_decode = .gpu_tiled;
    a.reasoning_effort = .low;
    try a.save(io, gpa, &environ, file);

    const b = Config.load(io, gpa, &environ, file);
    try std.testing.expectEqual(Backend.cuda, b.llm_backend);
    try std.testing.expectEqual(Backend.vulkan, b.diff_backend);
    try std.testing.expectEqual(VaeDecode.gpu_tiled, b.vae_decode);
    try std.testing.expectEqual(ReasoningEffort.low, b.reasoning_effort);
    try std.testing.expectEqualStrings("/m.gguf", b.llm_model.opt().?);
}

test "window geometry round-trips (size, position, maximized)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var fbuf: [64]u8 = undefined;
    const file = testFile(&fbuf, "geom");
    defer std.Io.Dir.cwd().deleteFile(io, file) catch {};

    var environ: Environ = .init(gpa);
    defer environ.deinit();

    // Defaults: position unset, not maximized.
    var a: Config = .{};
    try std.testing.expectEqual(pos_unset, a.win_x);
    try std.testing.expect(!a.win_max);

    a.win_w = 1440;
    a.win_h = 900;
    a.win_x = -30; // negative coords are valid on multi-monitor setups
    a.win_y = 12;
    a.win_max = true;
    a.viewer_w = 800;
    a.viewer_h = 600;
    a.viewer_x = 100;
    a.viewer_y = 200;
    try a.save(io, gpa, &environ, file);

    const b = Config.load(io, gpa, &environ, file);
    try std.testing.expectEqual(@as(usize, 1440), b.win_w);
    try std.testing.expectEqual(@as(usize, 900), b.win_h);
    try std.testing.expectEqual(@as(i32, -30), b.win_x);
    try std.testing.expectEqual(@as(i32, 12), b.win_y);
    try std.testing.expect(b.win_max);
    try std.testing.expectEqual(@as(usize, 800), b.viewer_w);
    try std.testing.expectEqual(@as(usize, 600), b.viewer_h);
    try std.testing.expectEqual(@as(i32, 100), b.viewer_x);
    try std.testing.expectEqual(@as(i32, 200), b.viewer_y);
    try std.testing.expect(!b.viewer_max); // untouched -> default
}

test "output_dir round-trips and apply parses it" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var fbuf: [64]u8 = undefined;
    const file = testFile(&fbuf, "outdir");
    defer std.Io.Dir.cwd().deleteFile(io, file) catch {};

    var environ: Environ = .init(gpa);
    defer environ.deinit();

    var a: Config = .{};
    a.output_dir.set("/tmp/my images");
    try a.save(io, gpa, &environ, file);

    // With an explicit output_dir set, load leaves it as-is (no default fill).
    const b = Config.load(io, gpa, &environ, file);
    try std.testing.expectEqualStrings("/tmp/my images", b.output_dir.opt().?);

    var c: Config = .{};
    c.apply("output_dir", "/data/out");
    try std.testing.expectEqualStrings("/data/out", c.output_dir.opt().?);
}

test "llmReloadEql: LLM/vision force reload; diff + live fields (incl. VRAM meter) don't" {
    var a: Config = .{};
    var b: Config = .{};
    a.llm_model.set("/m.gguf");
    b.llm_model.set("/m.gguf");
    try std.testing.expect(a.llmReloadEql(&b));

    // Live-only + diffusion-path changes: LLM side still equal (no LLM reload).
    // The VRAM meter fractions apply live (offload/promote on the fly), so a
    // change to them must NOT force a reload.
    b.steps = 40;
    b.vram_split = 0.4;
    b.vram_limit_frac = 0.8;
    b.vae.set("/vae.safetensors");
    b.diffusion_model.set("/dit.safetensors");
    try std.testing.expect(a.llmReloadEql(&b));
    try std.testing.expect(!a.diffPathsEql(&b)); // but the diff set differs

    // Vision tower change: LLM reload required.
    b.vision_tower.set("/mmproj.gguf");
    try std.testing.expect(!a.llmReloadEql(&b));
    b.vision_tower.set("");
    try std.testing.expect(a.llmReloadEql(&b));

    // LLM backend change: LLM reload required.
    b.llm_backend = .cuda;
    try std.testing.expect(!a.llmReloadEql(&b));
}

test "diffReloadEql: diff paths, backend, and decode all trigger a diff rebuild" {
    var a: Config = .{};
    var b: Config = .{};
    try std.testing.expect(a.diffReloadEql(&b));

    // Diffusion-model path change.
    b.diffusion_model.set("/dit.safetensors");
    try std.testing.expect(!a.diffReloadEql(&b));
    b = a;

    // Diffusion backend change (but LLM side unaffected).
    b.diff_backend = .vulkan;
    try std.testing.expect(!a.diffReloadEql(&b));
    try std.testing.expect(a.llmReloadEql(&b));
    b = a;

    // VAE decode-path change.
    b.vae_decode = .cpu_tiled;
    try std.testing.expect(!a.diffReloadEql(&b));
    try std.testing.expect(a.llmReloadEql(&b));
}

test "apply parses sampling keys and tolerates junk" {
    var cfg: Config = .{};
    // Defaults mirror llm.sample.Params.
    try std.testing.expectEqual(@as(f32, 0.7), cfg.sampling.temperature);
    try std.testing.expectEqual(@as(usize, 20), cfg.sampling.top_k);
    try std.testing.expectEqual(@as(f32, 0.8), cfg.sampling.top_p);
    try std.testing.expectEqual(@as(f32, 0.0), cfg.sampling.min_p);
    try std.testing.expectEqual(@as(f32, 1.0), cfg.sampling.repeat_penalty);
    try std.testing.expectEqual(@as(usize, 64), cfg.sampling.repeat_last_n);

    cfg.apply("temperature", "1.2");
    cfg.apply("top_k", "40");
    cfg.apply("top_p", "0.95");
    cfg.apply("min_p", "0.05");
    cfg.apply("repeat_penalty", "1.1");
    cfg.apply("repeat_last_n", "128");
    cfg.apply("presence_penalty", "0.5");
    cfg.apply("frequency_penalty", "-0.25");
    try std.testing.expectEqual(@as(f32, 1.2), cfg.sampling.temperature);
    try std.testing.expectEqual(@as(usize, 40), cfg.sampling.top_k);
    try std.testing.expectEqual(@as(f32, 0.95), cfg.sampling.top_p);
    try std.testing.expectEqual(@as(f32, 0.05), cfg.sampling.min_p);
    try std.testing.expectEqual(@as(f32, 1.1), cfg.sampling.repeat_penalty);
    try std.testing.expectEqual(@as(usize, 128), cfg.sampling.repeat_last_n);
    try std.testing.expectEqual(@as(f32, 0.5), cfg.sampling.presence_penalty);
    try std.testing.expectEqual(@as(f32, -0.25), cfg.sampling.frequency_penalty);

    cfg.apply("temperature", "hot"); // unchanged on junk
    try std.testing.expectEqual(@as(f32, 1.2), cfg.sampling.temperature);

    // Sampling is a LIVE setting: neither a weight reload nor a KV rebuild.
    const base: Config = .{};
    try std.testing.expect(cfg.llmReloadEql(&base));
    try std.testing.expect(cfg.ctxReloadEql(&base));
}

test "preset lines parse, tolerate junk, and cap at max_presets" {
    var cfg: Config = .{};
    cfg.apply("preset", "creative|1.2|40|0.95|0.05|1.1|128|0.5|0.25");
    try std.testing.expectEqual(@as(usize, 1), cfg.presets.count);
    try std.testing.expectEqualStrings("creative", cfg.presets.items[0].name.slice());
    try std.testing.expectEqual(@as(f32, 1.2), cfg.presets.items[0].sampling.temperature);
    try std.testing.expectEqual(@as(usize, 128), cfg.presets.items[0].sampling.repeat_last_n);
    try std.testing.expectEqual(@as(f32, 0.25), cfg.presets.items[0].sampling.frequency_penalty);

    // Whitespace around fields tolerated (hand-edited config).
    cfg.apply("preset", " precise | 0 | 1 | 1 | 0 | 1 | 0 | 0 | 0 ");
    try std.testing.expectEqual(@as(usize, 2), cfg.presets.count);
    try std.testing.expectEqualStrings("precise", cfg.presets.items[1].name.slice());
    try std.testing.expectEqual(@as(f32, 0), cfg.presets.items[1].sampling.temperature);

    // Malformed lines are skipped whole (no half-applied preset).
    cfg.apply("preset", "broken|1.0|notanumber|1|0|1|64|0|0");
    cfg.apply("preset", "tooshort|1.0|20");
    cfg.apply("preset", "|1.0|20|1|0|1|64|0|0"); // empty name
    try std.testing.expectEqual(@as(usize, 2), cfg.presets.count);

    // The table caps at max_presets; extra lines are dropped.
    for (0..max_presets) |i| {
        var name_buf: [max_preset_name]u8 = undefined;
        const line = std.mem.print(&name_buf, "p{d}|1|20|1|0|1|64|0|0", .{i}) catch unreachable;
        cfg.apply("preset", line);
    }
    try std.testing.expectEqual(@as(usize, max_presets), cfg.presets.count);
}

test "upsertPreset adds, replaces by name, sanitizes; removePresetNamed removes" {
    var cfg: Config = .{};
    try std.testing.expect(cfg.upsertPreset("creative", .{ .temperature = 1.3 }));
    try std.testing.expect(cfg.upsertPreset(" pipe|name \n", .{ .temperature = 0.2 }));
    try std.testing.expectEqual(@as(usize, 2), cfg.presets.count);
    try std.testing.expectEqualStrings("pipename", cfg.presets.items[1].name.slice());

    // Same name replaces in place (no duplicate).
    try std.testing.expect(cfg.upsertPreset("creative", .{ .temperature = 1.5 }));
    try std.testing.expectEqual(@as(usize, 2), cfg.presets.count);
    try std.testing.expectEqual(@as(f32, 1.5), cfg.presets.items[0].sampling.temperature);

    // Empty / all-reserved names are rejected.
    try std.testing.expect(!cfg.upsertPreset("  ", .{}));
    try std.testing.expect(!cfg.upsertPreset("|||", .{}));

    try std.testing.expect(cfg.findPreset("creative") != null);
    try std.testing.expect(cfg.removePresetNamed("creative"));
    try std.testing.expect(!cfg.removePresetNamed("creative")); // already gone
    try std.testing.expectEqual(@as(usize, 1), cfg.presets.count);
    try std.testing.expectEqualStrings("pipename", cfg.presets.items[0].name.slice());
}

test "sampling + presets save/load round-trip" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var fbuf: [64]u8 = undefined;
    const file = testFile(&fbuf, "sampling");
    defer std.Io.Dir.cwd().deleteFile(io, file) catch {};

    var environ: Environ = .init(gpa);
    defer environ.deinit();

    var a: Config = .{};
    a.sampling = .{
        .temperature = 1.1,
        .top_k = 0,
        .top_p = 0.92,
        .min_p = 0.07,
        .repeat_penalty = 1.15,
        .repeat_last_n = 256,
        .presence_penalty = 0.4,
        .frequency_penalty = -0.1,
    };
    try std.testing.expect(a.upsertPreset("creative", .{ .temperature = 1.4, .top_p = 0.98 }));
    try std.testing.expect(a.upsertPreset("greedy", .{ .temperature = 0, .top_k = 1 }));
    try a.save(io, gpa, &environ, file);

    const b = Config.load(io, gpa, &environ, file);
    try std.testing.expectEqual(a.sampling, b.sampling);
    try std.testing.expectEqual(@as(usize, 2), b.presets.count);
    try std.testing.expectEqualStrings("creative", b.presets.items[0].name.slice());
    try std.testing.expectEqual(a.presets.items[0].sampling, b.presets.items[0].sampling);
    try std.testing.expectEqualStrings("greedy", b.presets.items[1].name.slice());
    try std.testing.expectEqual(a.presets.items[1].sampling, b.presets.items[1].sampling);
}

test "model folders: add dedupes and caps, remove shifts, seed reads parents" {
    var c: Config = .{};
    try std.testing.expect(c.addModelDir("/models/llm/"));
    try std.testing.expect(c.addModelDir("/models/llm")); // same folder, trailing slash
    try std.testing.expectEqual(@as(usize, 1), c.model_dirs.count);
    try std.testing.expect(!c.addModelDir(""));
    try std.testing.expect(c.addModelDir("/models/diffusion"));
    c.removeModelDir(0);
    try std.testing.expectEqual(@as(usize, 1), c.model_dirs.count);
    try std.testing.expectEqualStrings("/models/diffusion", c.model_dirs.items[0].path.slice());
    c.removeModelDir(7); // out of range: no-op
    try std.testing.expectEqual(@as(usize, 1), c.model_dirs.count);

    var i: usize = 0;
    while (c.model_dirs.count < max_model_dirs) : (i += 1) {
        var buf: [32]u8 = undefined;
        try std.testing.expect(c.addModelDir(try std.mem.print(&buf, "/d/{d}", .{i})));
    }
    try std.testing.expect(!c.addModelDir("/one/too/many"));

    // Seeding only fills an EMPTY list, from the configured files' folders.
    var fresh: Config = .{};
    fresh.llm_model.set("/lm/stuff/model.gguf");
    fresh.vision_tower.set("/lm/mmproj.gguf");
    fresh.diffusion_model.set("/comfy/diffusion_models/krea2/x.safetensors");
    fresh.vae.set("/comfy/vae/v.safetensors");
    fresh.seedModelDirs();
    try std.testing.expectEqual(@as(usize, 4), fresh.model_dirs.count);
    try std.testing.expectEqualStrings("/lm/stuff", fresh.model_dirs.items[0].path.slice());
    try std.testing.expectEqualStrings("/comfy/vae", fresh.model_dirs.items[3].path.slice());
    fresh.seedModelDirs();
    try std.testing.expectEqual(@as(usize, 4), fresh.model_dirs.count);
}

test "every family gets a side memory, taking a slot from a family that no longer exists" {
    var c: Config = .{};
    c.family_sides.count = max_family_sides;
    for (c.family_sides.items[1..], 1..) |*f, i| f.family.set(@typeInfo(Family).@"enum".field_names[i]);
    c.family_sides.items[0].family.set("retired_family");
    c.family_sides.items[0].vae.set("/vae/old.safetensors");

    const first = @typeInfo(Family).@"enum".field_names[0];
    const f = c.familySidesMut(first).?;
    try std.testing.expectEqual(&c.family_sides.items[0], f);
    try std.testing.expectEqualStrings("", f.vae.slice());
    try std.testing.expectEqual(max_family_sides, c.family_sides.count);
    inline for (@typeInfo(Family).@"enum".field_names) |name| _ = c.familySidesMut(name).?;
}

test "family sides and class towers: get-or-create, remember, round-trip" {
    var c: Config = .{};
    try std.testing.expect(c.familySides("krea2") == null);
    const k = c.familySidesMut("krea2").?;
    k.vae.set("/vae/wan.safetensors");
    k.text_encoder.set(choice_bundled);
    try std.testing.expectEqualStrings("/vae/wan.safetensors", c.familySides("krea2").?.vae.slice());
    try std.testing.expectEqual(@as(usize, 1), c.family_sides.count);
    _ = c.familySidesMut("krea2").?; // same slot, no growth
    try std.testing.expectEqual(@as(usize, 1), c.family_sides.count);
    try std.testing.expect(c.familySidesMut("not_a_family") == null);

    try std.testing.expect(c.classTower("gemma4|5376") == null);
    c.rememberClassTower("gemma4|5376", "/lm/mmproj-31b.gguf");
    c.rememberClassTower("gemma4|3840", choice_none);
    c.rememberClassTower("gemma4|5376", "/lm/other.gguf"); // replaces
    try std.testing.expectEqualStrings("/lm/other.gguf", c.classTower("gemma4|5376").?);
    try std.testing.expectEqualStrings(choice_none, c.classTower("gemma4|3840").?);
    try std.testing.expectEqual(@as(usize, 2), c.class_towers.count);
    // Overflow drops the oldest.
    var i: usize = 0;
    while (i < max_class_towers) : (i += 1) {
        var buf: [32]u8 = undefined;
        c.rememberClassTower(try std.mem.print(&buf, "arch{d}|1", .{i}), choice_none);
    }
    try std.testing.expectEqual(@as(usize, max_class_towers), c.class_towers.count);
    try std.testing.expect(c.classTower("gemma4|5376") == null);
    try std.testing.expect(c.classTower("gemma4|3840") == null);

    // JSON round trip through the real save/load.
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var pbuf: [256]u8 = undefined;
    const path = try std.mem.print(&pbuf, ".zig-cache/tmp/{s}/config", .{tmp.sub_path});
    var env: Environ = .init(gpa);
    defer env.deinit();
    _ = c.addModelDir("/models");
    try c.save(io, gpa, &env, path);
    const back = Config.load(io, gpa, &env, path);
    try std.testing.expectEqual(@as(usize, 1), back.model_dirs.count);
    try std.testing.expectEqualStrings("/models", back.model_dirs.items[0].path.slice());
    try std.testing.expectEqualStrings("/vae/wan.safetensors", back.familySides("krea2").?.vae.slice());
    try std.testing.expectEqualStrings(choice_bundled, back.familySides("krea2").?.text_encoder.slice());
    try std.testing.expectEqual(@as(usize, max_class_towers), back.class_towers.count);
}

test "model settings: remembered per file, most recent last, the least recent dropped, round-trip" {
    var c: Config = .{};
    try std.testing.expect(c.modelSettings("/m/turbo.safetensors") == null);
    var t: ModelSettings = .{ .steps = 8, .cfg_scale = 1, .sampler = .euler, .scheduler = .default };
    t.model.set("/m/turbo.safetensors");
    var b: ModelSettings = .{ .steps = 50, .cfg_scale = 4, .sampler = .dpmpp_2m, .scheduler = .karras };
    b.model.set("/m/base.safetensors");
    c.rememberModelSettings(t);
    c.rememberModelSettings(b);
    t.steps = 6;
    c.rememberModelSettings(t); // replaces, and moves to the end
    try std.testing.expectEqual(@as(usize, 2), c.model_settings.count);
    try std.testing.expectEqual(@as(usize, 6), c.modelSettings("/m/turbo.safetensors").?.steps);
    try std.testing.expectEqualStrings("/m/turbo.safetensors", c.model_settings.items[1].model.slice());

    // Full: the least recent goes, which is `base` once everything else is newer.
    var i: usize = 0;
    while (i < max_model_settings - 1) : (i += 1) {
        var buf: [32]u8 = undefined;
        var e: ModelSettings = .{};
        e.model.set(try std.mem.print(&buf, "/m/{d}.safetensors", .{i}));
        c.rememberModelSettings(e);
    }
    try std.testing.expectEqual(@as(usize, max_model_settings), c.model_settings.count);
    try std.testing.expect(c.modelSettings("/m/base.safetensors") == null);
    try std.testing.expect(c.modelSettings("/m/turbo.safetensors") != null);

    const io = std.testing.io;
    const gpa = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var pbuf: [256]u8 = undefined;
    const path = try std.mem.print(&pbuf, ".zig-cache/tmp/{s}/config", .{tmp.sub_path});
    var env: Environ = .init(gpa);
    defer env.deinit();
    try c.save(io, gpa, &env, path);
    const back = Config.load(io, gpa, &env, path);
    const got = back.modelSettings("/m/turbo.safetensors").?;
    try std.testing.expectEqual(@as(usize, 6), got.steps);
    try std.testing.expectEqual(Sampler.euler, got.sampler);
    try std.testing.expectEqual(@as(usize, max_model_settings), back.model_settings.count);
}

test "reasoning markers: per model, both halves or none, oldest dropped, round-trip" {
    var c: Config = .{};
    c.setReasoningMarkers("/lm/a.gguf", "<reason>", "</reason>");
    c.setReasoningMarkers("/lm/half.gguf", "<x>", "");
    try std.testing.expectEqualStrings("</reason>", c.reasoningMarkers("/lm/a.gguf").?.close.slice());
    // A half-named pair is kept for editing but never used.
    try std.testing.expect(c.reasoningMarkers("/lm/half.gguf") == null);
    try std.testing.expect(c.reasoningMarkers("/lm/other.gguf") == null);
    c.setReasoningMarkers("/lm/half.gguf", "", "");
    try std.testing.expectEqual(@as(usize, 1), c.reasoning_markers.count);

    var i: usize = 0;
    while (i < max_model_markers) : (i += 1) {
        var buf: [32]u8 = undefined;
        c.setReasoningMarkers(try std.mem.print(&buf, "/lm/{d}.gguf", .{i}), "<t>", "</t>");
    }
    try std.testing.expectEqual(@as(usize, max_model_markers), c.reasoning_markers.count);
    try std.testing.expect(c.reasoningMarkers("/lm/a.gguf") == null);
    c.setReasoningMarkers("/lm/a.gguf", "<reason>", "</reason>");

    const io = std.testing.io;
    const gpa = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var pbuf: [256]u8 = undefined;
    const path = try std.mem.print(&pbuf, ".zig-cache/tmp/{s}/config", .{tmp.sub_path});
    var env: Environ = .init(gpa);
    defer env.deinit();
    try c.save(io, gpa, &env, path);
    const back = Config.load(io, gpa, &env, path);
    try std.testing.expectEqualStrings("<reason>", back.reasoningMarkers("/lm/a.gguf").?.open.slice());
    try std.testing.expectEqual(@as(usize, max_model_markers), back.reasoning_markers.count);
    // The host reads them, so they ride the settings push.
    const h = hostSettings(&back);
    try std.testing.expectEqual(back.reasoning_markers.count, h.reasoning_markers.count);
}

test "family loras: add dedupes, remove keeps order, table caps" {
    var c: Config = .{};
    // Two families in ONE flat table, which is the point of the family key: a
    // lookup must not find the other family's row for the same file.
    const a = c.addFamilyLora("sensenova", "/l/turbo.safetensors").?;
    a.strength = 0.5;
    const b = c.addFamilyLora("sensenova", "/l/ink.safetensors").?;
    b.strength = 1.5;
    _ = c.addFamilyLora("krea2", "/l/turbo.safetensors").?;
    try std.testing.expectEqual(@as(usize, 3), c.loras.count);

    // Adding the same pair again returns the existing row rather than a second.
    const again = c.addFamilyLora("sensenova", "/l/turbo.safetensors").?;
    try std.testing.expectEqual(@as(f32, 0.5), again.strength);
    try std.testing.expectEqual(@as(usize, 3), c.loras.count);
    try std.testing.expect(c.familyLoraMut("zimage", "/l/turbo.safetensors") == null);

    // Removal SHIFTS: order is what fixes the float sum of the deltas across
    // runs, so swapping the last entry in would reorder a stack silently.
    c.removeFamilyLora("sensenova", "/l/turbo.safetensors");
    try std.testing.expectEqual(@as(usize, 2), c.loras.count);
    try std.testing.expectEqualStrings("/l/ink.safetensors", c.loras.items[0].path.slice());
    try std.testing.expectEqualStrings("sensenova", c.loras.items[0].family.slice());
    try std.testing.expectEqualStrings("krea2", c.loras.items[1].family.slice());
    // The other family's row for the same path is untouched.
    try std.testing.expect(c.familyLoraMut("krea2", "/l/turbo.safetensors") != null);

    // Full table refuses rather than dropping the oldest: a LoRA silently
    // falling out of a stack is a different render with no error.
    var full: Config = .{};
    var buf: [64]u8 = undefined;
    for (0..max_family_loras) |i| {
        const path = try std.mem.print(&buf, "/l/{d}.safetensors", .{i});
        try std.testing.expect(full.addFamilyLora("sensenova", path) != null);
    }
    try std.testing.expect(full.addFamilyLora("sensenova", "/l/one-too-many.safetensors") == null);
}

test "loras save/load round-trip, strengths and enabled flags included" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var c: Config = .{};
    c.addFamilyLora("sensenova", "/l/turbo.safetensors").?.strength = 0.85;
    const off = c.addFamilyLora("sensenova", "/l/ink.safetensors").?;
    off.strength = 0.25;
    off.enabled = false;

    var fbuf: [64]u8 = undefined;
    const file = testFile(&fbuf, "loras");
    defer std.Io.Dir.cwd().deleteFile(io, file) catch {};
    var environ: Environ = .init(gpa);
    defer environ.deinit();
    try c.save(io, gpa, &environ, file);

    const back = Config.load(io, gpa, &environ, file);
    try std.testing.expectEqual(@as(usize, 2), back.loras.count);
    try std.testing.expectEqualStrings("/l/turbo.safetensors", back.loras.items[0].path.slice());
    try std.testing.expectEqual(@as(f32, 0.85), back.loras.items[0].strength);
    try std.testing.expect(back.loras.items[0].enabled);
    // A disabled row SURVIVES: it is a pick the user turned off, not one they
    // removed, and the dial they set is part of it.
    try std.testing.expectEqual(@as(f32, 0.25), back.loras.items[1].strength);
    try std.testing.expect(!back.loras.items[1].enabled);
}

test "diffEnabled needs only the primary checkpoint" {
    var c: Config = .{};
    try std.testing.expect(!c.diffEnabled());
    // A bundled checkpoint is the whole pipeline: one path is enough. (The old
    // rule demanded three and made every joined checkpoint unconfigurable.)
    c.diffusion_model.set("/sd15.safetensors");
    try std.testing.expect(c.diffEnabled());
    // The overrides are additive, never a precondition.
    c.text_encoder.set("/te.safetensors");
    c.vae.set("/vae.safetensors");
    try std.testing.expect(c.diffEnabled());
    c.diffusion_model.set("");
    try std.testing.expect(!c.diffEnabled());
}

test "upsertSysPrompt adds, replaces by name, sanitizes; removeSysPromptNamed removes" {
    var cfg: Config = .{};
    try std.testing.expect(cfg.upsertSysPrompt("coder", "You write Zig.\nBe terse."));
    try std.testing.expect(cfg.upsertSysPrompt(" pipe|name \n", "another"));
    try std.testing.expectEqual(@as(usize, 2), cfg.sys_prompts.count);
    try std.testing.expectEqualStrings("pipename", cfg.sys_prompts.items[1].name.slice());
    // Multi-line text is stored verbatim (no escaping needed under JSON).
    try std.testing.expectEqualStrings("You write Zig.\nBe terse.", cfg.sys_prompts.items[0].text.slice());

    // Same name replaces the text in place (no duplicate).
    try std.testing.expect(cfg.upsertSysPrompt("coder", "You write Rust."));
    try std.testing.expectEqual(@as(usize, 2), cfg.sys_prompts.count);
    try std.testing.expectEqualStrings("You write Rust.", cfg.sys_prompts.items[0].text.slice());

    // Empty / all-reserved names rejected.
    try std.testing.expect(!cfg.upsertSysPrompt("  ", "x"));
    try std.testing.expect(!cfg.upsertSysPrompt("|||", "x"));

    try std.testing.expect(cfg.findSysPrompt("coder") != null);
    try std.testing.expect(cfg.removeSysPromptNamed("coder"));
    try std.testing.expect(!cfg.removeSysPromptNamed("coder")); // already gone
    try std.testing.expectEqual(@as(usize, 1), cfg.sys_prompts.count);
    try std.testing.expectEqualStrings("pipename", cfg.sys_prompts.items[0].name.slice());
}

test "upsertSysPrompt caps at max_sys_prompts" {
    var cfg: Config = .{};
    for (0..max_sys_prompts + 3) |i| {
        var name_buf: [16]u8 = undefined;
        const name = std.mem.print(&name_buf, "p{d}", .{i}) catch unreachable;
        // Returns false once the table is full.
        const ok = cfg.upsertSysPrompt(name, "text");
        try std.testing.expectEqual(i < max_sys_prompts, ok);
    }
    try std.testing.expectEqual(@as(usize, max_sys_prompts), cfg.sys_prompts.count);
}

test "sys_prompts save/load round-trip (JSON, multi-line text)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var fbuf: [64]u8 = undefined;
    const file = testFile(&fbuf, "sysprompt");
    defer std.Io.Dir.cwd().deleteFile(io, file) catch {};

    var environ: Environ = .init(gpa);
    defer environ.deinit();

    var a: Config = .{};
    try std.testing.expect(a.upsertSysPrompt("coder", "You write Zig.\nBe terse."));
    try std.testing.expect(a.upsertSysPrompt("pirate", "Arr, matey!"));
    // Saved prompts are pure data, never load- or context-affecting.
    const base: Config = .{};
    try std.testing.expect(a.llmReloadEql(&base));
    try std.testing.expect(a.ctxReloadEql(&base));
    try a.save(io, gpa, &environ, file);

    const b = Config.load(io, gpa, &environ, file);
    try std.testing.expectEqual(@as(usize, 2), b.sys_prompts.count);
    try std.testing.expectEqualStrings("coder", b.sys_prompts.items[0].name.slice());
    try std.testing.expectEqualStrings("You write Zig.\nBe terse.", b.sys_prompts.items[0].text.slice());
    try std.testing.expectEqualStrings("pirate", b.sys_prompts.items[1].name.slice());
}

/// Stack for any thread that parses a `Config` from JSON. `Config.jsonParse`
/// holds the Debug parse to a few MiB; std.json's generic struct parse took tens,
/// and a parse that outgrows its thread segfaults inside the parser with no
/// message.
pub const parse_stack_size: usize = 64 << 20;

test "the settings JSON parses on a spawned thread, as the engine host does" {
    const gpa = std.testing.allocator;
    var cfg: Config = .{};
    cfg.applyFraming();
    const json = try std.json.Stringify.valueAlloc(gpa, cfg, .{});
    defer gpa.free(json);
    const Worker = struct {
        fn run(bytes: []const u8, ok: *bool) void {
            var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
            defer arena.deinit();
            _ = std.json.parseFromSliceLeaky(Config, arena.allocator(), bytes, .{ .ignore_unknown_fields = true }) catch return;
            ok.* = true;
        }
    };
    var ok = false;
    const t = try std.Thread.spawn(.{ .stack_size = parse_stack_size }, Worker.run, .{ json, &ok });
    t.join();
    try std.testing.expect(ok);
}

test "HostSettings carries every host field and none of the client's" {
    const gpa = std.testing.allocator;
    // Set every host field off its default by hand, then check each landed;
    // no JSON in the loop, so a parser bug cannot pass a splitter bug.
    var cfg: Config = .{};
    cfg.llm_model.set("/h/llm.gguf");
    cfg.vision_tower.set("/h/tower.gguf");
    cfg.diffusion_model.set("/h/dit.safetensors");
    cfg.text_encoder.set("/h/te.safetensors");
    cfg.text_encoder_2.set("/h/te2.safetensors");
    cfg.vae.set("/h/vae.safetensors");
    cfg.taesd.set("/h/taesd.safetensors");
    if (cfg.addFamilyLora("krea2", "/h/lora.safetensors")) |l| l.strength = 0.5;
    cfg.steps = 7;
    cfg.width = 640;
    cfg.height = 384;
    cfg.sampler = .dpmpp_2m_sde;
    cfg.scheduler = .karras;
    cfg.prompt_syntax = .a1111;
    cfg.emphasis = .no_norm;
    cfg.compat = .a1111;
    cfg.preview = .none;
    cfg.taesd_size = .full;
    cfg.vram_split = 0.33;
    cfg.vram_limit_frac = 0.5;
    cfg.llm_backend = .cpu;
    cfg.diff_backend = .vulkan;
    cfg.vae_decode = .cpu_tiled;
    cfg.te_act = .f32;
    cfg.dit_act = .bf16;
    cfg.vae_act = .f16;
    cfg.hash_models = false;
    cfg.system_prompt.set("be brief");
    cfg.reasoning = false;
    cfg.reasoning_effort = .low;
    cfg.reasoning_effort_explicit = true;
    cfg.image_tool_result = false;
    cfg.image_tool = true;
    cfg.gemma4_canonical_template = true;
    cfg.qwen35_fixed_template = false;
    cfg.weight_noise = true;
    cfg.weight_noise_curve.set("a*t");
    cfg.weight_noise_amount = 0.25;
    cfg.cond_noise = true;
    cfg.cond_noise_curve.set("a*(1-t)");
    cfg.cond_noise_amount = 0.6;
    cfg.cond_noise_shape = .independent;
    cfg.cond_noise_keep_norm = true;
    cfg.cond_noise_negative = 0.5;
    cfg.cond_steers.items[0] = .{ .text = .lit("more tentacles"), .scale = -0.75, .mode = .concat };
    cfg.cond_steers.count = 1;
    cfg.act_dirs.set("/srv/models/moon.actd");
    cfg.act_scale = -0.25;
    cfg.act_op = .gain;
    cfg.act_curve.set("max(0, (t-0.6)/0.2)");
    cfg.act_keep_norm = false;
    cfg.kv_dtype = .f16;
    cfg.weight_read = .mmap;
    cfg.vision_budget = .low;
    cfg.regen_cache_mb = 99;
    cfg.setReasoningMarkers("/h/llm.gguf", "<r>", "</r>");
    cfg.max_new_tokens = 11;
    cfg.sampling.temperature = 1.5;
    // And the client's, which must stay behind.
    cfg.output_dir.set("/c/pictures");
    cfg.win_w = 333;
    _ = cfg.upsertSysPrompt("secret", "the user's saved prompt");
    _ = cfg.upsertPreset("mine", .{ .top_k = 3 });
    _ = cfg.addModelDir("/c/models");
    cfg.cfg_scale = 4.5;
    _ = cfg.addHost("beta", "/c/run/beta.sock", true);
    try std.testing.expectEqual(Config.AddHost.added, cfg.addHost("far", "tp://lydia:7777/AAAA#" ++ repeat("5e", 32), true));

    const h = hostSettings(&cfg);
    inline for (host_fields) |name| {
        errdefer std.debug.print("host field {s} did not land\n", .{name});
        try std.testing.expect(std.meta.eql(@field(h, name), @field(cfg, name)));
        // Every host field was moved off its default above, so a field left at
        // its default is one the list names and this test forgot.
        try std.testing.expect(!std.meta.eql(@field(h, name), @field(@as(Config, .{}), name)));
    }
    inline for (.{ "output_dir", "win_w", "win_h", "viewer_w", "sys_prompts", "presets", "noise_curves", "model_dirs", "model_files", "family_sides", "class_towers", "cfg_scale", "framing_ratio", "studio_size_mode", "studio_expander", "studio_expand_reasoning", "expanders", "hosts", "chat_host" }) |name| {
        try std.testing.expect(!@hasField(HostSettings, name));
    }

    // On the wire: the JSON names no client key, and read back onto a default
    // Config it restores exactly the host fields.
    const json = try std.json.Stringify.valueAlloc(gpa, h, .{});
    defer gpa.free(json);
    for ([_][]const u8{ "\"output_dir\"", "\"win_", "\"viewer_", "\"studio_", "\"sys_prompts\"", "\"presets\"", "\"noise_curves\"", "\"expanders\"", "\"model_dirs\"", "\"family_sides\"", "\"class_towers\"", "\"hosts\"", "/c/", "secret", "mine", "beta", "lydia", "5e5e5e" }) |needle| {
        errdefer std.debug.print("client data on the wire: {s}\n", .{needle});
        try std.testing.expect(std.mem.find(u8, json, needle) == null);
    }
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const back = try std.json.parseFromSliceLeaky(HostSettings, arena.allocator(), json, .{ .ignore_unknown_fields = true });
    var applied: Config = .{};
    applyHost(&applied, &back);
    try std.testing.expectEqualStrings("/h/llm.gguf", applied.llm_model.slice());
    try std.testing.expectEqualStrings("be brief", applied.system_prompt.slice());
    try std.testing.expectEqual(@as(f32, 0.5), applied.loras.slice()[0].strength);
    try std.testing.expectEqual(@as(f32, 1.5), applied.sampling.temperature);
    try std.testing.expectEqual(KvDtype.f16, applied.kv_dtype);
    try std.testing.expectEqualStrings("a*(1-t)", applied.cond_noise_curve.slice());
    try std.testing.expectEqualStrings("more tentacles", applied.cond_steers.slice()[0].text.slice());
    try std.testing.expectEqual(SteerMode.concat, applied.cond_steers.slice()[0].mode);
    try std.testing.expectEqualStrings("/srv/models/moon.actd", applied.act_dirs.slice());
    try std.testing.expectEqual(@as(f32, -0.25), applied.act_scale);
    try std.testing.expectEqual(ActOp.gain, applied.act_op);
    try std.testing.expectEqualStrings("max(0, (t-0.6)/0.2)", applied.act_curve.slice());
    try std.testing.expect(!applied.act_keep_norm);
    try std.testing.expect(applied.output_dir.opt() == null);
    try std.testing.expectEqual(@as(usize, 0), applied.sys_prompts.count);
    try std.testing.expectEqual(@as(usize, 0), applied.model_dirs.count);
    // An older client omitting a field leaves the host's default, not garbage.
    const sparse = try std.json.parseFromSliceLeaky(HostSettings, arena.allocator(), "{\"steps\":3}", .{ .ignore_unknown_fields = true });
    try std.testing.expectEqual(@as(usize, 3), sparse.steps);
    try std.testing.expectEqual(@as(usize, 2048), sparse.max_new_tokens);
}

test "a settings file from before the version key loads, keeps its values and is stamped" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var environ: Environ = .init(gpa);
    defer environ.deinit();
    var pbuf: [256]u8 = undefined;
    const file = try std.mem.print(&pbuf, ".zig-cache/tmp/{s}/settings.json", .{tmp.sub_path});
    // As the app wrote it before the key existed: a few of each side's fields.
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = file, .data =
        \\{"llm_model":"/m/llm.gguf","diffusion_model":"/m/dit.safetensors",
        \\ "steps":9,"kv_dtype":"f16","system_prompt":"hi",
        \\ "output_dir":"/p/out","win_w":800,"model_dirs":[{"path":"/m"}],
        \\ "presets":[{"name":"p1","sampling":{"temperature":0.3}}]}
    });
    const cfg = Config.load(io, gpa, &environ, file);
    try std.testing.expectEqual(settings_version, cfg.version);
    try std.testing.expectEqualStrings("/m/llm.gguf", cfg.llm_model.slice());
    try std.testing.expectEqual(@as(usize, 9), cfg.steps);
    try std.testing.expectEqual(KvDtype.f16, cfg.kv_dtype);
    try std.testing.expectEqualStrings("/p/out", cfg.output_dir.slice());
    try std.testing.expectEqual(@as(usize, 800), cfg.win_w);
    try std.testing.expectEqualStrings("/m", cfg.model_dirs.slice()[0].path.slice());
    try std.testing.expectEqual(@as(f32, 0.3), cfg.presets.slice()[0].sampling.temperature);
    // Saved, it carries the version; a newer file's version is left alone.
    try cfg.save(io, gpa, &environ, file);
    const again = Config.load(io, gpa, &environ, file);
    try std.testing.expectEqual(settings_version, again.version);
    var future: Config = .{ .version = settings_version + 5 };
    future.migrate();
    try std.testing.expectEqual(settings_version + 5, future.version);
}

test "a pairing string becomes a remote host entry whose endpoint carries the pin and token" {
    var cfg: Config = .{};
    const token_hex = repeat("0f", 32);
    try std.testing.expectEqual(Config.AddHost.added, cfg.addHost("far", "tp://[fd7a::8]:7777/MIIBcert_-#" ++ token_hex, true));
    const e = cfg.hostEntry("far").?;
    try std.testing.expect(e.remote());
    try std.testing.expect(!e.spawn);
    try std.testing.expectEqualStrings("fd7a::8:7777", e.socket.slice());
    try std.testing.expectEqualStrings("MIIBcert_-", e.cert.slice());
    try std.testing.expectEqualStrings(token_hex, e.token.slice());
    const ep = e.endpoint().?;
    try std.testing.expectEqualStrings("fd7a::8", ep.tls.host);
    try std.testing.expectEqual(@as(u16, 7777), ep.tls.port);
    try std.testing.expectEqual(@as(u8, 0x0f), ep.tls.token[31]);
    // A local entry is a unix socket; a broken pairing string adds nothing.
    try std.testing.expectEqual(Config.AddHost.added, cfg.addHost("near", "/run/near.sock", false));
    try std.testing.expectEqualStrings("/run/near.sock", cfg.hostEntry("near").?.endpoint().?.unix);
    try std.testing.expectEqual(Config.AddHost.bad_pairing, cfg.addHost("bad", "tp://x:1/AA#tooshort", true));
    try std.testing.expectEqual(@as(usize, 2), cfg.hosts.count);
    // The entry survives the settings file.
    const json = try std.json.Stringify.valueAlloc(std.testing.allocator, cfg, .{});
    defer std.testing.allocator.free(json);
    // Through the helper, not a bare parse: `Config` is ~264 KB by value and
    // std.json's `innerParse` needs a stack that scales with the field count, so a
    // bare parse segfaults once someone adds a field.
    const back = Config.parseJsonBigStack(std.testing.allocator, json) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualStrings(token_hex, back.hostEntry("far").?.token.slice());
    try std.testing.expect(back.hostEntry("far").?.endpoint().? == .tls);
}

test "re-pairing a host under the name it already has takes the new token" {
    var cfg: Config = .{};
    const old_hex = repeat("0f", 32);
    const new_hex = repeat("a3", 32);
    try std.testing.expectEqual(Config.AddHost.added, cfg.addHost("lydia", "tp://10.0.0.130:7777/MIIBold#" ++ old_hex, false));
    // What is set ON the host, as the meter rail leaves it.
    cfg.hostEntryMut("lydia").?.vram_split = 0.42;
    // The daemon minted another token: the same name, pasted again. Refusing
    // this is what leaves a stale token in the file and a host saying its
    // token was refused however often it is re-pasted.
    try std.testing.expectEqual(Config.AddHost.repaired, cfg.addHost("lydia", "tp://10.0.0.130:7777/MIIBnew#" ++ new_hex, false));
    try std.testing.expectEqual(@as(usize, 1), cfg.hosts.count);
    const e = cfg.hostEntry("lydia").?;
    try std.testing.expectEqualStrings(new_hex, e.token.slice());
    try std.testing.expectEqualStrings("MIIBnew", e.cert.slice());
    try std.testing.expectEqual(@as(f32, 0.42), e.vram_split);
    // The new token is a different endpoint, so the client drops and redials.
    var old: HostEntry = .{};
    old.name.set("lydia");
    old.socket.set("10.0.0.130:7777");
    old.cert.set("MIIBold");
    old.token.set(old_hex);
    try std.testing.expect(!e.sameEndpoint(&old));

    // Removed and added again under the same name, with nothing applied in
    // between: the settings form's own sequence, and the one that has to leave
    // the new token behind.
    var two: Config = .{};
    _ = two.addHost("lydia", "tp://10.0.0.130:7777/MIIBold#" ++ old_hex, false);
    two.removeHost(0);
    try std.testing.expectEqual(@as(usize, 0), two.hosts.count);
    try std.testing.expectEqual(Config.AddHost.added, two.addHost("lydia", "tp://10.0.0.130:7777/MIIBnew#" ++ new_hex, false));
    try std.testing.expectEqual(@as(usize, 1), two.hosts.count);
    try std.testing.expectEqualStrings(new_hex, two.hostEntry("lydia").?.token.slice());

    // Every other refusal says which one it is.
    try std.testing.expectEqual(Config.AddHost.no_name, cfg.addHost("", "/run/x.sock", true));
    try std.testing.expectEqual(Config.AddHost.no_target, cfg.addHost("x", "", true));
    for (0..max_hosts) |i| {
        var buf: [8]u8 = undefined;
        _ = cfg.addHost(try std.mem.print(&buf, "h{d}", .{i}), "/run/x.sock", true);
    }
    try std.testing.expectEqual(Config.AddHost.list_full, cfg.addHost("one-more", "/run/x.sock", true));
    inline for (.{ .added, .repaired, .no_name, .no_target, .bad_pairing, .list_full }) |r| {
        const res: Config.AddHost = r;
        try std.testing.expectEqual(res.ok(), res.why().len == 0);
    }
}

test "nothing parses a Config without a big stack under it" {
    // `Config` is ~264 KB by value and std.json's `innerParse` builds a frame that
    // scales with the field count, so a bare parse segfaults once someone adds a
    // field. Three occurrences are legitimate, all already on a 64 MB thread: two in
    // `parseJsonBigStack`, one in the round-trip test's worker. A fourth means a
    // parse on whatever stack the caller happened to be on -- route it through
    // `Config.parseJsonBigStack` rather than raising this number.
    const src = @embedFile("config.zig");
    var n: usize = 0;
    var i: usize = 0;
    while (std.mem.findPos(u8, src, i, "parseFromSlice")) |at| : (i = at + 1) {
        // Only the ones whose type argument is `Config`; other types are small.
        const tail = src[at..@min(at + 64, src.len)];
        if (std.mem.find(u8, tail, "(Config,") != null) n += 1;
    }
    errdefer std.debug.print("found {d} direct Config parses, expected 3\n", .{n});
    try std.testing.expectEqual(@as(usize, 3), n);
}
