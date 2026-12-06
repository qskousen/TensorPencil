//! End-to-end text-to-image pipeline: tokenize -> encode -> sample -> decode.
//!
//! Models load in stages and are freed as soon as their output is captured,
//! bounding peak memory to roughly the DiT mapping (~13 GiB) plus activations.

const std = @import("std");
const build_options = @import("build_options");
const gpu_mod = @import("tp_gpu");
const weight_pin = gpu_mod.weight_pin;
const mem_tag = @import("tp_gpu").mem_tag;
pub const MemTag = mem_tag.MemTag;

/// MEASURED per-component diffusion VRAM (bytes), for the GUI meter. `te`/`dit`/
/// `vae` are each stage's device allocations (weights + that stage's scratch);
/// `latent` is everything else (the latent buffer, workspace, init overhead).
/// Sums to the diffusion backend's `deviceUsed()`.
pub const VramBreakdown = struct {
    te: u64 = 0,
    dit: u64 = 0,
    vae: u64 = 0,
    latent: u64 = 0,

    pub fn total(self: VramBreakdown) u64 {
        return self.te + self.dit + self.vae + self.latent;
    }
};
const ops = @import("tp_ops");
const vram = @import("tp_runtime").vram;

/// Thunk wiring the Vulkan device GEMM into `ops.matmul`'s injected dispatch
/// hook, so the ops layer never imports the GPU backend. Registered as
/// `ops.matmul.gpu_dispatch.call` with the `*Context` handed back as `ctx`.
fn gpuMatmulThunk(
    ctx: *anyopaque,
    y: []f32,
    x: []const f32,
    m: usize,
    w_bytes: []const u8,
    dtype_f8: bool,
    rows: usize,
    cols: usize,
    scale: f32,
    bias: ?[]const f32,
) anyerror!void {
    const c: *gpu_mod.Context = @ptrCast(@alignCast(ctx));
    return c.matmul(y, x, m, w_bytes, dtype_f8, rows, cols, scale, bias);
}
const init_defaults = @import("tp_core").init_defaults;
const tokenizer_mod = @import("tp_core").tokenizer;
const t5_tokenizer = @import("tp_core").t5_tokenizer;
const noise_mod = @import("tp_core").noise;
const noise_curve = @import("tp_core").noise_curve;
const philox_rng = @import("tp_core").philox_rng;
const safetensors = @import("tp_core").safetensors;
const audio_file = @import("tp_core").audio;
const resample = @import("tp_core").resample;
const gguf_mod = @import("tp_core").gguf;
const weights_mod = @import("tp_core").weights;
const sampler = @import("tp_core").sampler;
const encode_cache = @import("encode_cache.zig");
const core_sharded = @import("tp_core").sharded;
const image = @import("tp_core").image;
const qwen3 = @import("tp_models").models.qwen3;
const qwen3_gpu = @import("tp_models").models.qwen3_gpu;
const krea2_text = @import("tp_models").models.krea2_text;
const dit_mod = @import("tp_models").models.dit;
const sensenova = @import("tp_models").models.sensenova;
const beers = @import("tp_models").models.beers;
const beers_cuda = @import("tp_models").models.beers_cuda;
const beers_gpu = @import("tp_models").models.beers_gpu;
const beers_dev = @import("tp_models").models.beers_dev;
const nemotron_h = @import("tp_models").models.nemotron_h;
const nemotron_h_cuda = @import("tp_models").models.nemotron_h_cuda;
const nemotron_image = @import("tp_models").models.nemotron_image;
const l24sq_vit = @import("tp_models").models.l24sq_vit;
const l24sq_vit_cuda = @import("tp_models").models.l24sq_vit_cuda;
const chat_template = @import("tp_models").llm.chat_template;
const sensenova_cuda = @import("tp_models").models.sensenova_cuda;
const lin_cuda = @import("tp_models").models.lin_cuda;
const lin_gpu = @import("tp_models").models.lin_gpu;
const models_lin = @import("tp_models").models.lin;
const sensenova_gpu = @import("tp_models").models.sensenova_gpu;
const zimage = @import("tp_models").models.zimage;
const zimage_text = @import("tp_models").models.zimage_text;
const zimage_gpu = @import("tp_models").models.zimage_gpu;
const zimage_cuda = @import("tp_models").models.zimage_cuda;
const zimage_dev = @import("tp_models").models.zimage_dev;
const dit_dev = @import("tp_models").models.dit_dev;
const sd_unet_dev = @import("tp_models").models.sd_unet_dev;
const sensenova_dev = @import("tp_models").models.sensenova_dev;
const minimax_h3_dev = @import("tp_models").models.minimax_h3_dev;
const anima_dev = @import("tp_models").models.anima_dev;
const mageflow_dev = @import("tp_models").models.mageflow_dev;
const mageflow = @import("tp_models").models.mageflow;
const moss_image = @import("tp_models").models.moss_image;
const moss_image_text = @import("tp_models").models.moss_image_text;
const fibo = @import("tp_models").models.fibo;
const fibo_text = @import("tp_models").models.fibo_text;
const fibo_dev = @import("tp_models").models.fibo_dev;
const fibo_cuda = @import("tp_models").models.fibo_cuda;
const fibo_gpu = @import("tp_models").models.fibo_gpu;
const fibo2 = @import("tp_models").models.fibo2;
const fibo2_text = @import("tp_models").models.fibo2_text;
const fibo2_dev = @import("tp_models").models.fibo2_dev;
const fibo2_cuda = @import("tp_models").models.fibo2_cuda;
const fibo2_gpu = @import("tp_models").models.fibo2_gpu;
const mageflow_text = @import("tp_models").models.mageflow_text;
const mage_vae = @import("tp_models").models.mage_vae;
const mageflow_cuda = @import("tp_models").models.mageflow_cuda;
const mageflow_gpu = @import("tp_models").models.mageflow_gpu;
const moss_image_cuda = @import("tp_models").models.moss_image_cuda;
const moss_image_dev = @import("tp_models").models.moss_image_dev;
const moss_image_gpu = @import("tp_models").models.moss_image_gpu;
const qwen_image21 = @import("tp_models").models.qwen_image21;
const qwen_image21_text = @import("tp_models").models.qwen_image21_text;
const qwen_image21_cuda = @import("tp_models").models.qwen_image21_cuda;
const qwen_image21_dev = @import("tp_models").models.qwen_image21_dev;
const qwen_image21_gpu = @import("tp_models").models.qwen_image21_gpu;
const qwen35_cuda = @import("tp_models").models.qwen35_cuda;
const qwen35_gpu = @import("tp_models").models.qwen35_gpu;
const mage_vae_dev = @import("tp_models").models.mage_vae_dev;
const mage_vae_cuda = @import("tp_models").models.mage_vae_cuda;
const mage_vae_gpu = @import("tp_models").models.mage_vae_gpu;
const anima_gpu = @import("tp_models").models.anima_gpu;
const anima_cuda = @import("tp_models").models.anima_cuda;
const anima = @import("tp_models").models.anima;
const minimax_h3 = @import("tp_models").models.minimax_h3;
const minimax_h3_vae = @import("tp_models").models.minimax_h3_vae;
const minimax_h3_audio = @import("tp_models").models.minimax_h3_audio;
const minimax_h3_audio_cuda = @import("tp_models").models.minimax_h3_audio_cuda;
const minimax_h3_present = @import("tp_models").models.minimax_h3_present;
const minimax_h3_vit = @import("tp_models").models.minimax_h3_vit;
const minimax_h3_vit_cuda = @import("tp_models").models.minimax_h3_vit_cuda;
const minimax_h3_vae_encode = @import("tp_models").models.minimax_h3_vae_encode;
const minimax_h3_vae_encode_cuda = @import("tp_models").models.minimax_h3_vae_encode_cuda;
const minimax_h3_audio_encode = @import("tp_models").models.minimax_h3_audio_encode;
const minimax_h3_audio_encode_cuda = @import("tp_models").models.minimax_h3_audio_encode_cuda;
const minimax_h3_cuda = @import("tp_models").models.minimax_h3_cuda;
const minimax_h3_gpu = @import("tp_models").models.minimax_h3_gpu;
const minimax_h3_vae_gpu = @import("tp_models").models.minimax_h3_vae_gpu;
const minimax_h3_audio_gpu = @import("tp_models").models.minimax_h3_audio_gpu;
const lora_mod = @import("tp_models").models.lora;
const lora_sd = @import("tp_models").models.lora_sd;
const minimax_h3_vae_cuda = @import("tp_models").models.minimax_h3_vae_cuda;
const dit_gpu = @import("tp_models").models.dit_gpu;
const attn_gpu = @import("tp_models").models.attn_gpu;
const dit_cuda = @import("tp_models").models.dit_cuda;
const qwen3_cuda = @import("tp_models").models.qwen3_cuda;
const cuda = @import("tp_gpu").cuda;
/// std.posix.getenv is gone and we link libc (see backend.zig).
extern fn getenv(name: [*:0]const u8) ?[*:0]const u8;
const wan_vae = @import("tp_models").models.wan_vae;
const clip_tok = @import("tp_core").clip_tokenizer;
const prompt_a1111 = @import("tp_core").prompt_a1111;
const clip_text = @import("tp_models").models.clip_text;
const clip_text_gpu = @import("tp_models").models.clip_text_gpu;
const clip_text_cuda = @import("tp_models").models.clip_text_cuda;
const sd_unet = @import("tp_models").models.sd_unet;
const sd_unet_gpu = @import("tp_models").models.sd_unet_gpu;
const sd_unet_cuda = @import("tp_models").models.sd_unet_cuda;
const cfg_lanes = @import("tp_models").models.cfg_lanes;
const sd_vae = @import("tp_models").models.sd_vae;
const sd_vae_gpu = @import("tp_models").models.sd_vae_gpu;
const conv_gpu = @import("tp_models").models.conv_gpu;
const sd_vae_cuda = @import("tp_models").models.sd_vae_cuda;
const taehv_mod = @import("tp_models").models.taehv;
const taehv_cuda_mod = @import("tp_models").models.taehv_cuda;
const taehv_gpu_mod = @import("tp_models").models.taehv_gpu;
const taesd_mod = @import("tp_models").models.taesd;
const vae_tiled = @import("tp_models").models.vae_tiled;

/// Compute backend for the diffusion model (and, for Vulkan, the encoder + VAE):
///  - cpu:      everything on CPU.
///  - vulkan:   encoder / DiT / VAE GEMMs offloaded to Vulkan (falls back to CPU
///              per-stage when the device is unavailable / out of VRAM).
///  - zig_cuda: whole pipeline on the hand-PTX CUDA backend (pure-Zig; int8
///              convrot checkpoint). `--backend zig-cuda`.
///  - cuda:     whole pipeline on the CUDA backend with NVIDIA's dlopen'd
///              cuBLASLt / cuDNN kernels (Phase 2). `--backend cuda`.
pub const Backend = enum {
    cpu,
    vulkan,
    zig_cuda,
    cuda,

    /// Parse a CLI value ("cpu" / "vulkan" / "zig-cuda" / "cuda"); null if
    /// unrecognized.
    pub fn fromStr(s: []const u8) ?Backend {
        if (std.mem.eql(u8, s, "cpu")) return .cpu;
        if (std.mem.eql(u8, s, "vulkan")) return .vulkan;
        if (std.mem.eql(u8, s, "zig-cuda")) return .zig_cuda;
        if (std.mem.eql(u8, s, "cuda")) return .cuda;
        return null;
    }

    /// True for the CUDA-backed variants (both drive `cuda.Backend`).
    pub fn isCuda(self: Backend) bool {
        return self == .zig_cuda or self == .cuda;
    }
};

/// The backend to use where none is named, from the devices this machine has:
/// `zig_cuda` with an NVIDIA device, else `vulkan` with a Vulkan GPU, else `cpu`.
/// A driver library alone proves nothing (a box keeps `nvcuda.dll` from a card it
/// no longer has). `cuda` is never chosen, since it also needs cuBLASLt and cuDNN
/// 9. Probed once a process.
pub fn detectBackend() Backend {
    const known = detected_backend.load(.acquire);
    if (known != 0) return @fromBackingInt(@intCast(known - 1));
    const b: Backend = if (cuda.cu.deviceCount() > 0)
        .zig_cuda
    else if (gpu_mod.context.probeHeapBytes(std.heap.page_allocator) != null)
        .vulkan
    else
        .cpu;
    detected_backend.store(@as(u8, @backingInt(b)) + 1, .release);
    return b;
}
var detected_backend: std.atomic.Value(u8) = .init(0);

/// An activation chain's element type (`Options.vae_act`).
pub const Act = gpu_mod.context.Dt;
pub const precision = @import("precision.zig");

/// VAE decode-path override (see `Options.vae_decode`). `auto` runs the adaptive
/// chain; the others force the *starting* strategy but still degrade gracefully
/// on OOM, so a forced path never hard-fails:
///   - `auto`, whole-image first, then GPU-tiled, then CPU-tiled.
///   - `whole`, same as `auto` (whole-image is already the first attempt).
///   - `gpu_tiled`, skip the whole-image attempt; tile on the GPU, CPU-tile on OOM.
///   - `cpu_tiled`, go straight to CPU tiling.
/// On a CPU-only backend the GPU options collapse to the CPU paths.
pub const VaeDecode = enum { auto, whole, gpu_tiled, cpu_tiled };

/// A cheap latent2rgb preview of the in-progress latent (RGB8, latent
/// resolution). Valid only for the duration of the `step` callback, copy it.
pub const Preview = struct { rgb: []const u8, width: usize, height: usize };

/// Live preview controls, read once per sampling step so a caller (the GUI) can
/// change the preview METHOD or RESOLUTION mid-generation and see it on the very
/// next completed step, no reload, no waiting for the image to finish. When
/// `Options.preview_live` points at one of these, it OVERRIDES the static
/// `preview`/`preview_ds` fields each step; the static fields are the fallback
/// for callers that don't need live control (the CLI).
pub const LivePreview = struct {
    /// 0 = none, 1 = latent2rgb, 2 = taesd (approx-VAE). Matches the GUI's
    /// `config.Preview` enum values. A `taesd` request falls back to latent2rgb
    /// when no taew decoder loaded. Read/written with acquire/release.
    method: std.atomic.Value(u8) = .init(0),
    /// Latent-resolution divisor for the taesd decode (0 = adaptive default);
    /// same meaning as `Options.preview_ds`. Applied only to the taesd path.
    ds: std.atomic.Value(u32) = .init(0),
};

/// Per-step progress hook. `step(ctx, done, total, preview)` is called once
/// after each sampling step, so a caller (e.g. a GUI) can show a live bar and
/// (when `Options.preview` is set) a live latent2rgb preview.
pub const Progress = struct {
    ctx: *anyopaque,
    step: *const fn (ctx: *anyopaque, done: usize, total: usize, preview: ?Preview) void,
};

/// A suspended generation's in-flight state: the sampler latent and the step it
/// was captured at (the loop checkpoint runs at the TOP of a step, before that
/// step's forward, so the latent is the input to `step`, and resuming re-runs
/// step `step`). Small (one latent, ~1 MB at 1024²). See `Options.suspend_out` /
/// `Options.resume_from`. (Tier 3 unload-while-paused.)
pub const Snapshot = struct {
    /// Host copy of the sampler latent (len == 16*(h/8)*(w/8)); gpa-owned.
    latent: []f32,
    /// Sampling step to resume at.
    step: usize,
    /// Multistep sampler state, gpa-owned, null for a single-step sampler.
    ///
    /// Null does not mean there is nothing to restore: `euler_ancestral` keeps no
    /// history but does have a position in its noise sequence, which `step` above
    /// is enough to rebuild (`Stepper.resumeFrom`).
    ///
    /// A latent alone is not enough to resume a multistep sampler bit-identically:
    /// the step after the resume reads earlier steps' estimates. Dropping them is not
    /// a crash, the resumed step silently degrades to lower order and the image
    /// differs from an uninterrupted render, which is exactly the promise
    /// `resume_from` makes. `Stepper.history` says what goes in each slot.
    hist: [sampler.Stepper.max_history]?[]f32 = @splat(null),
    /// The SDE stepper's step sizes, the other half of its state.
    hist_h: f64 = 0,
    hist_h2: f64 = 0,

    pub fn deinit(self: *Snapshot, gpa: std.mem.Allocator) void {
        gpa.free(self.latent);
        for (self.hist) |b| if (b) |o| gpa.free(o);
        self.* = undefined;
    }
};

/// One LoRA file and its dial. `strength` multiplies the file's own
/// `alpha / rank`; it is not folded into a factor, so a caller can move it on a
/// live session (`Session.setLoraStrength`) without reloading.
pub const LoraSpec = struct {
    path: []const u8,
    strength: f32 = 1.0,
    /// Which noise levels it applies at; also live (`Session.setLoraSchedule`).
    schedule: lora_mod.Schedule = .always,
};

/// How a cfg render runs its cond and uncond forwards: one after the other, or block by
/// block in lockstep so a streamed weight is fetched once per step (`cfg_lanes`). Both
/// give the same bits; `auto` takes lockstep when the pin plan streams more than the
/// second lane costs. SD, krea2, Z-Image, Anima, Mage-Flow, Fibo 2, Fibo 1.5 and
/// Qwen-Image 2.1 have a lockstep forward.
pub const CfgLockstep = enum { auto, on, off };

pub const Options = struct {
    prompt: []const u8,
    negative: []const u8 = "",
    /// SenseNova reference pictures for image editing, planar `[3][h][w]` in
    /// [0, 1], in request order. Empty is text-to-image. Ignored by every other
    /// family. See `EncodeOptions.sn_ref_images`.
    sn_ref_images: []const sensenova.RefImage = &.{},
    /// Mage-Flow-Edit reference pictures, planar `[3][h][w]` in [0, 1], in
    /// request order. Empty is text-to-image. Ignored by every other family.
    /// See `EncodeOptions.mf_ref_images`.
    mf_ref_images: []const Session.RefImage = &.{},
    /// MiniMax-H3-Image edit pictures, planar `[3][h][w]` in [0, 1], in request
    /// order (`Picture 1` first). Empty is text-to-image. Ignored by every other
    /// family. See `EncodeOptions.h3_ref_images`.
    h3_ref_images: []const Session.RefImage = &.{},
    /// Which prompt dialect `prompt`/`negative` are written in. See `PromptSyntax`,
    /// the two are not interchangeable spellings of the same thing.
    prompt_syntax: PromptSyntax = .comfy,
    /// How an A1111 attention weight reaches the hidden states. Ignored under `.comfy`.
    emphasis: Emphasis = .original,
    /// Whose sampling conventions to follow. Orthogonal to `prompt_syntax`: the same
    /// prompt text can be read either dialect's way under either ecosystem's sampler, and
    /// reproducing an A1111 render needs both set. See `Compat`.
    compat: Compat = .comfy,
    /// Per-knob overrides of `compat`, for an A1111 user who changed one of the three
    /// settings from its default (each is a checkbox there, so this is normal, not
    /// exotic). null = whatever `compat` says.
    rng: ?noise_mod.Source = null,
    sgm_noise_multiplier: ?bool = null,
    quantize_timestep: ?bool = null,
    width: usize = 1024,
    height: usize = 1024,
    steps: usize = 8,
    cfg: f32 = 1.0,
    /// An autoregressive family's sampling temperature (`Family.isAutoregressive`);
    /// the denoising families ignore it. 0 is greedy.
    temperature: f32 = 0.9,
    /// How a cfg render runs its two forwards (`CfgLockstep`).
    cfg_lockstep: CfgLockstep = .auto,
    seed: u64 = 0,
    /// Sigma-schedule shift. Its default is family-dependent, so leaving
    /// `explicit_shift` false is not the same as passing this value: krea2 wants
    /// 1.15, Z-Image 3.0, and the SD family ignores it entirely (its ladder comes
    /// from the training betas). `Session.resolvedShift` picks.
    shift: f32 = sampler.default_shift,
    /// True when the caller actually asked for `shift`. Same reasoning as
    /// `explicit_text_encoder`: a *defaulted* value is not a request, and treating
    /// one as such would silently render Z-Image on krea2's shift.
    explicit_shift: bool = false,
    /// Which sampler drives the loop. `euler` is the default and the only
    /// deterministic one; see `sampler.Kind`.
    sampler: sampler.Kind = .euler,
    /// Which scheduler places the steps. null = the family's default (`simple` for
    /// krea2, `normal` for the SD family), which is what every render used before
    /// this became selectable. See `sampler.Scheduler`.
    ///
    /// `ddim_uniform` and `beta` can return a different number of steps than
    /// `steps` asks for; `generate` reports and drives off the real count.
    scheduler: ?sampler.Scheduler = null,
    /// Compute a model's AutoV2 hash for the metadata block when it has no
    /// `<path>.sha256` sidecar, and save one. Off skips it: the `Model hash`,
    /// `VAE hash` and `Hashes` fields are then simply absent. A sidecar that
    /// already exists is always read, either way, because that costs nothing.
    hash_models: bool = true,
    /// Noise level (`eta`) and noise multiplier (`s_noise`) for a stochastic sampler,
    /// ignored by `euler`. ComfyUI's defaults; `eta = 0` makes an SDE sampler
    /// deterministic and equal to plain DPM++(2M), and makes `euler_ancestral`
    /// bit-identical to `euler` on the SD family.
    eta: f64 = 1.0,
    s_noise: f64 = 1.0,
    /// Seeded perturbation of the text conditioning (see `CondNoise`). Off by default;
    /// `cond_noise.curve` empty is the switch.
    cond_noise: CondNoise = .{},
    /// Residual-stream steering (see `dit.ActSteer`). Empty `dirs` is off. The caller
    /// owns the directions and they must outlive the render.
    act_steer: ActSteerSpec = .{},
    /// Compute backend for the sampling loop (and encoder/VAE where supported).
    backend: Backend = .cpu,
    /// VAE decode-path override (see `VaeDecode`). Default `auto` (adaptive).
    vae_decode: VaeDecode = .auto,
    /// The precision dial per component (`precision`): null is `auto`, the family's
    /// default widened after a non-finite forward; a dtype is run as asked, and a
    /// non-finite output then fails the render.
    te_act: ?Act = null,
    dit_act: ?Act = null,
    vae_act: ?Act = null,
    /// How the denoiser's fp8 weights multiply on a device with fp8 tensor cores
    /// (`--dit-fp8-gemm`). Elsewhere they always run weight-only.
    dit_fp8_gemm: lin_cuda.dual_lin.Fp8Gemm = .w8a8,
    /// How the denoiser's NVFP4 weights multiply (`--dit-fp4-gemm`), each mode falling
    /// back to the next where the device lacks it.
    dit_fp4_gemm: lin_cuda.dual_lin.Fp4Gemm = .w4a4,
    /// Cap on device memory (bytes; 0 = query the driver's live budget).
    /// Weights past the cap stream per step instead of staying resident.
    /// A hard ceiling: an allocation past it is refused, not merely discouraged.
    vram_budget: u64 = 0,
    /// `--vram-budget min`: keep no weight resident beyond the ones a forward is
    /// using right now, so the footprint is the activations plus that set and
    /// nothing else. Not a byte figure, because the smallest workable number is a
    /// property of the image size and the architecture, not something to type; the
    /// eviction policy already protects exactly the in-flight set, so this asks it
    /// to shed everything else. Streams every weight every step, so it is the slow
    /// end of the trade, and it composes with `vram_budget` rather than replacing
    /// it (a ceiling still applies if one is set).
    vram_min_weights: bool = false,
    /// Where the conditioner and decoder come from when they are not in the primary
    /// checkpoint. These defaults are krea2's separate files, and they are a
    /// *fallback*, not an override: `resolveComponent` prefers the primary checkpoint's
    /// own copy over a defaulted path, and prefers an explicitly supplied path over
    /// both (see `explicit_text_encoder` / `explicit_vae`).
    ///
    /// Treating a *defaulted* path as "the user specified this" broke a joined SD1.5
    /// checkpoint: the resolver dutifully opened krea2's qwen3 encoder, looked for
    /// CLIP's tensors in it and reported `ComponentNotInCheckpoint`.
    text_encoder_path: []const u8 = "models/text_encoders/qwen3VLInstruct4bHeretic_v10.safetensors",
    dit_path: []const u8 = "models/diffusion_model/krea2CenterSemiraw_v10Fp8.safetensors",
    vae_path: []const u8 = "models/vae/krea2RealVae_v10.safetensors",
    /// SDXL's second text encoder (OpenCLIP bigG), for the split-file case. Empty by
    /// default rather than pointing anywhere: unlike krea2's components there is no
    /// canonical standalone file for it, and a bundled SDXL checkpoint always carries it.
    text_encoder_2_path: []const u8 = "",
    /// True when the caller actually asked for those paths. A CLI sets this when the
    /// flag was present; a library caller that fills the field in means it.
    explicit_text_encoder: bool = false,
    explicit_text_encoder_2: bool = false,
    explicit_vae: bool = false,
    /// MiniMax H3's AUDIO VAE. A second decoder is not a variant of the first:
    /// they resolve independently, so this has its own path and its own flag.
    vae_2_path: []const u8 = "",
    explicit_vae_2: bool = false,
    /// Denoiser LoRAs, applied as runtime low-rank sidecars rather than merged
    /// (`models/lora.zig`). Empty means none. Their deltas add, so the order is
    /// only what fixes the float sum.
    ///
    /// Not resolvable `Component`s: a LoRA never ships inside the checkpoint it
    /// patches, so there is nothing for `resolveComponent` to prefer, and a
    /// defaulted path would silently apply a LoRA nobody asked for.
    loras: []const LoraSpec = &.{},
    /// Single-LoRA shorthand, folded into `loras` at `init`. `lora_path` empty
    /// means "use `loras`".
    lora_path: []const u8 = "",
    lora_strength: f32 = 1.0,
    /// Optional per-step progress hook (see `Progress`).
    on_step: ?Progress = null,
    /// Compute a latent2rgb preview each step and pass it to `on_step`.
    preview: bool = false,
    /// Optional taew2_1 approx-VAE (TAEHV) checkpoint for a higher-quality
    /// preview; falls back to latent2rgb when null or unloadable.
    taew_path: ?[]const u8 = null,
    /// Latent-resolution divisor for the TAESD preview decode: the preview is
    /// decoded at 1/`preview_ds` of the latent grid. 0 selects the adaptive
    /// default (targets ~256px). Larger = faster but blurrier.
    preview_ds: usize = 0,
    /// Optional live preview controls (see `LivePreview`). When set, the preview
    /// method + resolution are read from it each step (mid-generation switching);
    /// `preview`/`preview_ds` above are the static fallback. The taew decoder is
    /// still loaded up front (from `taew_path`) so switching TO taesd is instant.
    preview_live: ?*const LivePreview = null,
    /// Optional cancel flag, polled throughout generation, between encoder
    /// layers, between DiT blocks (mid-step, on every backend), and between
    /// VAE decode layers/tiles, so a stop lands within a fraction of a step
    /// even on the CPU backend. When it flips true, `generate` unwinds and
    /// returns `error.Canceled` (a caller-driven stop, not a failure).
    cancel: ?*std.atomic.Value(bool) = null,
    /// Optional pause gate, consulted between sampling steps (the same boundary
    /// as `cancel`). While paused the loop parks here, holding the in-flight
    /// latent and the resident DiT weights, until unpaused. See `ops/pause.zig`.
    pause: ?*ops.pause.Gate = null,
    /// Resume a suspended generation: skip noise init, load this latent, and
    /// start the sampling loop at `step` instead of 0. Conditioning + schedule
    /// are recomputed deterministically, so the result is bit-identical to an
    /// uninterrupted run. null = fresh generation. (Tier 3 unload-while-paused.)
    resume_from: ?Snapshot = null,
    /// On a paused unload (the pause gate returns `.unload`), `generate` writes a
    /// host copy of the in-flight latent + current step here (allocated with the
    /// session's gpa; the caller owns and frees it) and returns `error.Paused`,
    /// so the caller can free the model and later resume via `resume_from`. When
    /// null, a requested unload unwinds like a cancel (`error.Canceled`).
    suspend_out: ?*?Snapshot = null,
    /// Optional VRAM-reclaim hook. On a VAE-decode OOM (e.g. a very large image
    /// while the GUI chat model is resident), `generate` calls this to migrate
    /// device memory held by ANOTHER context in the process (the GUI's resident
    /// chat LLM) to the host, freeing room for the decode. `needed` is roughly
    /// how many more bytes the decode wants; the hook frees about that much
    /// (just enough, the LLM layers left resident stay fast) and returns the
    /// bytes actually freed. It may switch the calling thread's current CUDA
    /// context, so the pipeline re-binds its own after. Set by the GUI, null
    /// everywhere else.
    reclaim: ?Reclaim = null,

    /// `compat` with the per-knob overrides applied, the form the sampling code reads.
    pub fn compatConfig(self: *const Options) CompatConfig {
        var c: CompatConfig = .of(self.compat);
        if (self.rng) |v| c.noise_src = v;
        if (self.sgm_noise_multiplier) |v| c.sgm_noise_multiplier = v;
        if (self.quantize_timestep) |v| c.quantize_timestep = v;
        return c;
    }

    /// The `EncodeOptions` this render encodes with. One builder, so `generate` and
    /// anyone driving the stages by hand cannot drift apart on a field: a new
    /// `EncodeOptions` knob that changes the image has to reach both, and the gated
    /// stages-equal-generate test only proves that if both read it from here.
    ///
    /// `steps` is the schedule's REAL step count, which a scheduler may move off
    /// `self.steps` (`ddim_uniform`, `beta`), and an a1111 prompt schedule resolves
    /// against it.
    pub fn encodeOptions(self: *const Options, pt: PromptType, steps: usize) EncodeOptions {
        return .{
            .prompt_syntax = self.prompt_syntax,
            .emphasis = self.emphasis,
            .steps = steps,
            .cancel = self.cancel,
            .sn_ref_images = self.sn_ref_images,
            .mf_ref_images = self.mf_ref_images,
            .h3_ref_images = self.h3_ref_images,
            .prompt_type = pt,
            .cond_noise = self.cond_noise,
            .render_seed = self.seed,
        };
    }
};

/// Derive residual-stream directions: run two prompt sets and separate their mean
/// per-block activations. Caller owns the result.
///
/// `sess` must already hold the model. Each prompt contributes ONE mean, so a long
/// prompt's extra tokens do not outweigh a short one's.
///
/// A raw difference of means is nearly useless here, and both corrections below are
/// what make the result depend on the concept at all. The capture averages over image
/// tokens, so everything with spatial structure cancels and what is left is dominated
/// by the residual's overall level. Unrelated concepts came out ~0.9 cosine apart, all
/// of them a brightness knob:
///
///   - features are weighted by how RELIABLY they separate the sets (the difference
///     over the spread across prompts), not by raw magnitude, so a big noisy feature
///     stops drowning a small consistent one;
///   - the grand mean over every prompt is projected out, since that is the shared
///     axis itself.
pub const ActDerive = struct {
    /// Called with each prompt as it finishes, for a progress line.
    pub const Step = struct {
        ctx: *anyopaque,
        on: *const fn (ctx: *anyopaque, prompt: []const u8, done: usize, total: usize) void,
    };

    pub fn run(
        sess: *Session,
        gpa: std.mem.Allocator,
        opts: Options,
        set_a: []const []const u8,
        set_b: []const []const u8,
        prog: ?Step,
    ) ![]f32 {
        const shape = sess.actShape() orelse return error.FamilyNotImplemented;
        const n = shape.blocks * shape.features;
        const total = set_a.len + set_b.len;
        if (set_a.len == 0 or set_b.len == 0) return error.InvalidArgs;

        const means = try gpa.alloc(f64, 2 * n);
        defer gpa.free(means);
        @memset(means, 0);
        // Sum of squares of every prompt's mean, kept PER SET: the spread that matters
        // is the one within a set, since a feature that separates them cleanly has a
        // large spread across both and would weight itself down.
        const sq = try gpa.alloc(f64, 2 * n);
        defer gpa.free(sq);
        @memset(sq, 0);

        var done: usize = 0;
        for ([_][]const []const u8{ set_a, set_b }, 0..) |set, which| {
            const mean = means[which * n ..][0..n];
            const s2 = sq[which * n ..][0..n];
            for (set) |prompt| {
                var cap: dit_mod.ActSteer.Capture = .{ .sums = try gpa.alloc(f64, n) };
                defer gpa.free(cap.sums);
                @memset(cap.sums, 0);
                _ = sess.setActSteer(.{ .capture = &cap });
                defer _ = sess.setActSteer(null);
                try capture(sess, gpa, opts, prompt);
                const rows: f64 = @floatFromInt(@max(cap.rows, 1));
                for (mean, s2, cap.sums) |*m, *q, v| {
                    const pm = v / rows;
                    m.* += pm;
                    q.* += pm * pm;
                }
                done += 1;
                if (prog) |p| p.on(p.ctx, prompt, done, total);
            }
            for (mean, s2) |*m, *q| {
                m.* /= @floatFromInt(set.len);
                q.* /= @floatFromInt(set.len);
            }
        }

        return directionsFrom(gpa, shape.blocks, shape.features, means[0..n], means[n..], sq[0..n], sq[n..], set_a.len, set_b.len);
    }

    /// The direction math, split out so it can be checked without a model.
    /// `mean_a` / `mean_b` are the two sets' per-block means and `sq_a` / `sq_b` the
    /// mean of the SQUARES of each set's per-prompt means, so the within-set spread
    /// comes off them directly.
    pub fn directionsFrom(
        gpa: std.mem.Allocator,
        blocks: usize,
        features: usize,
        mean_a: []const f64,
        mean_b: []const f64,
        sq_a: []const f64,
        sq_b: []const f64,
        n_a: usize,
        n_b: usize,
    ) ![]f32 {
        const fa: f64 = @floatFromInt(n_a);
        const fb: f64 = @floatFromInt(n_b);
        const ft = fa + fb;
        const dirs = try gpa.alloc(f32, blocks * features);
        errdefer gpa.free(dirs);
        const scratch = try gpa.alloc(f64, 2 * features);
        defer gpa.free(scratch);
        for (0..blocks) |b| {
            const off = b * features;
            const d = dirs[off..][0..features];
            const w = scratch[0..features];
            const g = scratch[features..][0..features];

            // Spread WITHIN each set, pooled, and the block's average of it. Shrinking
            // toward that average stops a feature that barely moved from dividing its
            // way to dominance.
            var avg: f64 = 0;
            for (w, mean_a[off..][0..features], mean_b[off..][0..features], sq_a[off..][0..features], sq_b[off..][0..features]) |*sd, a, bb, qa, qb| {
                const va = @max(0, qa - a * a);
                const vb = @max(0, qb - bb * bb);
                sd.* = @sqrt((fa * va + fb * vb) / ft);
                avg += sd.*;
            }
            avg /= @floatFromInt(features);
            // Nothing varied within either set, so there is no reliability to weight
            // by; fall back to the raw difference rather than dividing by zero.
            const floor = if (avg > 0) 0.25 * avg else 1;

            for (w, g, mean_a[off..][0..features], mean_b[off..][0..features]) |*x, *gx, a, bb| {
                const inv = 1 / (x.* + floor);
                x.* = (a - bb) * inv;
                gx.* = ((fa * a + fb * bb) / ft) * inv;
            }

            // Drop the grand mean: that axis is shared by every concept, and left in
            // it swamps them all with one overall-level knob.
            var dot: f64 = 0;
            var gg: f64 = 0;
            for (w, g) |x, gx| {
                dot += x * gx;
                gg += gx * gx;
            }
            if (gg > 0) {
                const k = dot / gg;
                for (w, g) |*x, gx| x.* -= k * gx;
            }

            var sum: f64 = 0;
            for (w) |x| sum += x * x;
            const norm = @sqrt(sum);
            for (d, w) |*x, v| x.* = @floatCast(if (norm > 0) v / norm else 0);
        }
        return dirs;
    }

    /// One short sampling run, so the activations sit on a real trajectory rather
    /// than on pure noise.
    fn capture(sess: *Session, gpa: std.mem.Allocator, opts: Options, prompt: []const u8) !void {
        var cond = try sess.encode(gpa, prompt, opts.encodeOptions(.positive, opts.steps));
        defer cond.deinit(gpa);

        // After the encode and before the first forward, like every other sampling
        // entry point: without it nothing pins and the denoiser re-streams from the
        // checkpoint mapping on every step.
        sess.armDenoiserResidency(null, opts.width, opts.height);

        const sigmas = try sess.schedule(gpa, opts.steps, opts.shift);
        defer gpa.free(sigmas);

        const lat_h = opts.height / sess.spatialDownscale();
        const lat_w = opts.width / sess.spatialDownscale();
        const lat_len = sess.latentChannels() * lat_h * lat_w;

        const x = try gpa.alloc(f32, lat_len);
        defer gpa.free(x);
        sampler.fillNoiseFrom(x, 1234, opts.compatConfig().noise_src);

        const v = try gpa.alloc(f32, lat_len);
        defer gpa.free(v);

        var den = try sess.denoiser(gpa, cond, null, 1.0, lat_h, lat_w, sigmas);
        defer den.deinit(gpa);
        for (0..sigmas.len - 1) |st| {
            try den.predict(gpa, v, x, sigmas[st], null);
            sampler.eulerStep(x, v, sigmas[st], sigmas[st + 1]);
        }
    }

    /// `ACTD1` bytes for `dirs`, ready to write.
    pub fn encodeFile(gpa: std.mem.Allocator, blocks: usize, features: usize, dirs: []const f32) ![]u8 {
        var buf: std.ArrayList(u8) = .empty;
        errdefer buf.deinit(gpa);
        try buf.appendSlice(gpa, "ACTD1");
        try buf.appendSlice(gpa, std.mem.asBytes(&@as(u32, @intCast(blocks))));
        try buf.appendSlice(gpa, std.mem.asBytes(&@as(u32, @intCast(features))));
        try buf.appendSlice(gpa, std.mem.sliceAsBytes(dirs));
        return buf.toOwnedSlice(gpa);
    }
};

/// One synthetic concept for the direction tests: `vals[feature][prompt]`, the first
/// half of each row set A, the second set B. Fills the four arrays `directionsFrom`
/// takes.
fn fakeCapture(
    comptime feats: usize,
    comptime prompts: usize,
    vals: [feats][prompts]f64,
    mean_a: *[feats]f64,
    mean_b: *[feats]f64,
    sq_a: *[feats]f64,
    sq_b: *[feats]f64,
) void {
    const half = prompts / 2;
    const h: f64 = @floatFromInt(half);
    for (0..feats) |f| {
        var a: f64 = 0;
        var b: f64 = 0;
        var qa: f64 = 0;
        var qb: f64 = 0;
        for (vals[f], 0..) |v, p| {
            if (p < half) {
                a += v;
                qa += v * v;
            } else {
                b += v;
                qb += v * v;
            }
        }
        mean_a[f] = a / h;
        mean_b[f] = b / h;
        sq_a[f] = qa / h;
        sq_b[f] = qb / h;
    }
}

fn cosine(a: []const f32, b: []const f32) f64 {
    var dot: f64 = 0;
    var na: f64 = 0;
    var nb: f64 = 0;
    for (a, b) |x, y| {
        dot += @as(f64, x) * y;
        na += @as(f64, x) * x;
        nb += @as(f64, y) * y;
    }
    return dot / (@sqrt(na) * @sqrt(nb));
}

test "act directions: a shared axis does not swamp the concept" {
    const gpa = std.testing.allocator;
    const feats = 4;
    const prompts = 4;
    // Both concepts move feature 0 hard and identically -- the overall-level axis --
    // and each moves one small feature of its own. Raw, that shared move is nearly the
    // whole vector, which is what made every derived direction the same knob.
    var ma: [feats]f64 = undefined;
    var mb: [feats]f64 = undefined;
    var s1: [feats]f64 = undefined;
    var s2: [feats]f64 = undefined;

    const shared = [prompts]f64{ 125, 115, 105, 95 };
    const own = [prompts]f64{ 2.5, 1.5, 0.5, -0.5 };
    const off = [prompts]f64{ 0, 0, 0, 0 };

    fakeCapture(feats, prompts, .{ shared, own, off, off }, &ma, &mb, &s1, &s2);
    const d1 = try ActDerive.directionsFrom(gpa, 1, feats, &ma, &mb, &s1, &s2, prompts / 2, prompts / 2);
    defer gpa.free(d1);

    fakeCapture(feats, prompts, .{ shared, off, own, off }, &ma, &mb, &s1, &s2);
    const d2 = try ActDerive.directionsFrom(gpa, 1, feats, &ma, &mb, &s1, &s2, prompts / 2, prompts / 2);
    defer gpa.free(d2);

    // Raw, these two concepts are 99% the same vector.
    const raw1 = [feats]f32{ 20, 2, 0, 0 };
    const raw2 = [feats]f32{ 20, 0, 2, 0 };
    const raw_cos = cosine(&raw1, &raw2);
    errdefer std.debug.print("raw cos {d:.4}\n", .{raw_cos});
    try std.testing.expect(raw_cos > 0.98);

    const got = cosine(d1, d2);
    errdefer std.debug.print("derived cos {d:.4}  d1[0] {d:.4} d1[1] {d:.4}  d2[0] {d:.4} d2[2] {d:.4}\n", .{ got, d1[0], d1[1], d2[0], d2[2] });
    try std.testing.expect(@abs(got) < 0.1);
    // Each keeps its OWN feature as the largest one, rather than feature 0.
    try std.testing.expect(@abs(d1[1]) > @abs(d1[0]));
    try std.testing.expect(@abs(d2[2]) > @abs(d2[0]));
}

test "act directions: a reliable feature beats a bigger noisy one" {
    const gpa = std.testing.allocator;
    const feats = 5;
    const prompts = 4;
    var ma: [feats]f64 = undefined;
    var mb: [feats]f64 = undefined;
    var s1: [feats]f64 = undefined;
    var s2: [feats]f64 = undefined;

    fakeCapture(feats, prompts, .{
        .{ 100, 100, 100, 100 }, // the level axis: no difference at all
        .{ 60, -40, 50, -50 }, // difference 10, but it swings wildly per prompt
        .{ 2, 2, 0, 0 }, // difference 2, and the same every time
        .{ 0, 0, 0, 0 },
        .{ 0, 0, 0, 0 },
    }, &ma, &mb, &s1, &s2);

    const d = try ActDerive.directionsFrom(gpa, 1, feats, &ma, &mb, &s1, &s2, prompts / 2, prompts / 2);
    defer gpa.free(d);

    // Raw, the noisy feature is 5x the reliable one; weighted by spread it loses.
    errdefer std.debug.print("noisy {d:.4} reliable {d:.4}\n", .{ d[1], d[2] });
    try std.testing.expect(ma[1] - mb[1] > ma[2] - mb[2]);
    try std.testing.expect(@abs(d[2]) > @abs(d[1]));
}

test "act directions: effect size survives, so the spread must be the within-set one" {
    const gpa = std.testing.allocator;
    const feats = 4;
    const prompts = 4;
    var ma: [feats]f64 = undefined;
    var mb: [feats]f64 = undefined;
    var s1: [feats]f64 = undefined;
    var s2: [feats]f64 = undefined;

    // Two features separate the sets perfectly, one ten times harder than the other.
    // Measuring the spread across BOTH sets counts that separation as noise, which
    // scales with the difference itself and flattens the two to near parity.
    fakeCapture(feats, prompts, .{
        .{ 50, 50, -50, -50 }, // clean, big
        .{ 5, 5, -5, -5 }, // clean, small
        .{ 20, -20, 20, -20 }, // pure within-set noise, no difference at all
        .{ 0, 0, 0, 0 },
    }, &ma, &mb, &s1, &s2);

    const d = try ActDerive.directionsFrom(gpa, 1, feats, &ma, &mb, &s1, &s2, prompts / 2, prompts / 2);
    defer gpa.free(d);
    errdefer std.debug.print("big {d:.4} small {d:.4} ratio {d:.2}\n", .{ d[0], d[1], @abs(d[0] / d[1]) });
    try std.testing.expect(@abs(d[0]) > 5 * @abs(d[1]));
}

test "act directions: every block comes out unit length" {
    const gpa = std.testing.allocator;
    const feats = 4;
    const prompts = 4;
    const blocks = 3;
    var ma: [blocks * feats]f64 = undefined;
    var mb: [blocks * feats]f64 = undefined;
    var s1: [blocks * feats]f64 = undefined;
    var s2: [blocks * feats]f64 = undefined;
    for (0..blocks) |b| {
        var a: [feats]f64 = undefined;
        var bb: [feats]f64 = undefined;
        var x1: [feats]f64 = undefined;
        var x2: [feats]f64 = undefined;
        const k: f64 = @floatFromInt(b + 1);
        fakeCapture(feats, prompts, .{
            .{ 120 * k, 120 * k, 100 * k, 100 * k },
            .{ 3 * k, 1 * k, 0, 0 },
            .{ 0, 1 * k, 2 * k, 0 },
            .{ 0, 0, 0, 0 },
        }, &a, &bb, &x1, &x2);
        @memcpy(ma[b * feats ..][0..feats], &a);
        @memcpy(mb[b * feats ..][0..feats], &bb);
        @memcpy(s1[b * feats ..][0..feats], &x1);
        @memcpy(s2[b * feats ..][0..feats], &x2);
    }
    const d = try ActDerive.directionsFrom(gpa, blocks, feats, &ma, &mb, &s1, &s2, prompts / 2, prompts / 2);
    defer gpa.free(d);
    for (0..blocks) |b| {
        var sum: f64 = 0;
        for (d[b * feats ..][0..feats]) |v| sum += @as(f64, v) * v;
        errdefer std.debug.print("block {d} norm {d:.6}\n", .{ b, @sqrt(sum) });
        try std.testing.expectApproxEqAbs(@as(f64, 1), @sqrt(sum), 1e-5);
    }
}

/// The steering op, re-exported so `shared` can map to it without importing models.
pub const dit_act = dit_mod.ActSteer;

/// Read an `ACTD1` direction file: magic, block count, width, then
/// `[blocks][features]` f32. Caller owns the result.
pub fn loadActDirs(gpa: std.mem.Allocator, io: std.Io, path: []const u8) ![]f32 {
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(64 << 20));
    defer gpa.free(raw);
    if (raw.len < 13 or !std.mem.eql(u8, raw[0..5], "ACTD1")) return error.InvalidHeader;
    const blocks = std.mem.readInt(u32, raw[5..9], .little);
    const feats = std.mem.readInt(u32, raw[9..13], .little);
    const want = @as(usize, blocks) * feats * @sizeOf(f32);
    if (raw.len - 13 != want) return error.InvalidHeader;
    const out = try gpa.alloc(f32, @as(usize, blocks) * feats);
    @memcpy(std.mem.sliceAsBytes(out), raw[13..]);
    return out;
}

/// Directions for `dit.ActSteer`, as a render option.
pub const ActSteerSpec = struct {
    /// `[blocks][features]`, each a unit vector.
    dirs: []const f32 = &.{},
    scale: f32 = 0,
    op: dit_mod.ActSteer.Op = .gain,
    /// Per-block scale, `[blocks]`. Empty is flat.
    curve_at: []const f32 = &.{},
    keep_norm: bool = true,
};

/// A device-VRAM reclaim callback (see `Options.reclaim`); returns the number of
/// device bytes it actually freed.
pub const Reclaim = struct {
    ctx: *anyopaque,
    call: *const fn (ctx: *anyopaque, needed: u64) u64,
};

/// The scheduler a family samples with when the caller did not choose one. Mirrors
/// `schedule.Scheduler.defaultFor`, which takes a sigma table rather than a family.
pub fn defaultSchedulerFor(fam: Family) sampler.Scheduler {
    return switch (fam) {
        // Every flow-matching family; `simple` is what ComfyUI's own templates
        // select for each, including Anima's `image_anima_base_v1`, which pairs it
        // with 30 steps and cfg 4. H3 belongs here structurally rather than by
        // template: `schedule.Scheduler.defaultFor` keys on the sigma TABLE, and
        // H3's is `discrete_flow`, the same arm that already answers `simple`.
        // SenseNova joins them by table rather than by template: its schedule is
        // the same `discrete_flow` shift, and ComfyUI's own workflow leaves the
        // KSampler on `normal`, which over a flow table IS `simple`.
        // MiniMax-H3-Image's table is its PDD grid, and `simple` at the bank's step
        // count is its reference workflow.
        .krea2, .zimage, .anima, .minimax_h3, .minimax_h3_image, .sensenova, .mageflow, .moss_image, .fibo2 => .simple,
        // diffusers' schedule, which ComfyUI does not reproduce (see `DiffusersFlow`).
        .qwen_image21, .fibo => .reference,
        .sd15, .sdxl => .normal,
        // Not sampled on a schedule; an answer only because a UI asks every family.
        .nemotron_image => .simple,
        // Its own kappa schedule, which no ComfyUI scheduler reproduces.
        .beers => .reference,
    };
}

/// Build an AUTOMATIC1111-style `parameters` metadata string. Format:
///
///     <prompt>
///     Negative prompt: <negative>            (omitted when empty)
///     Steps: N, Sampler: Euler, Schedule type: S, CFG scale: C, Seed: S, Size: WxH, Model: <name>, Prompt syntax: X
///
/// `appendExtraParams` extends that tail with what a render USED rather than what
/// it was asked for: the encoders, the VAE, their hashes, the weight dtype, the
/// resolved shift and any LoRAs. Which encoder ran is not a detail, since a Qwen3-VL
/// and a plain Qwen3 load interchangeably here and render differently.
///
/// `model_name` is the diffusion checkpoint's file stem; `fam` names the schedule
/// (the "Schedule type" field is dropped when it is null). Caller frees.
///
/// A reader re-renders from this block, so every field it would need is in it.
/// `Prompt syntax` and `Compat` are here for that and nothing else: the same prompt
/// text is a DIFFERENT image in the two dialects (`(x:1.2)` multiplies in one and
/// replaces in the other, `[x]` is de-emphasis in one and literal in the other), and
/// compat selects whose sampling conventions ran, including which RNG drew the noise.
/// A1111's own format has neither field because A1111 has only one of each.
/// `Emphasis`, `RNG` and `SGM noise multiplier` ride along only when they were
/// overridden, and keep A1111's spellings so a reader recognizes them.
pub fn buildA1111Params(
    gpa: std.mem.Allocator,
    prompt: []const u8,
    negative: []const u8,
    steps: usize,
    cfg: f32,
    seed: u64,
    width: usize,
    height: usize,
    model_name: []const u8,
    fam: ?Family,
    samp: sampler.Kind,
    sched: ?sampler.Scheduler,
    syntax: PromptSyntax,
    emphasis: Emphasis,
    compat: Compat,
    /// The resolved form, compared against `compat`'s own defaults to decide which
    /// overrides need recording.
    cc: CompatConfig,
) ![]u8 {
    const neg_line = if (negative.len > 0)
        try gpa.print("Negative prompt: {s}\n", .{negative})
    else
        try gpa.dupe(u8, "");
    defer gpa.free(neg_line);
    // The scheduler actually used, not a guess from the architecture. Deriving it
    // from the family is right only while the scheduler is not selectable, and a
    // reader (including ComfyUI's own metadata importer) re-renders from this field.
    // An explicit choice wins; otherwise name the
    // family's default, and drop the field entirely when even that is unknown.
    const sched_line = if (sched) |sc|
        try gpa.print("Schedule type: {s}, ", .{sc.a1111Name()})
    else if (fam) |f|
        try gpa.print("Schedule type: {s}, ", .{defaultSchedulerFor(f).a1111Name()})
    else
        try gpa.dupe(u8, "");
    defer gpa.free(sched_line);
    const syntax_name: []const u8 = switch (syntax) {
        .comfy => "ComfyUI",
        .a1111 => "A1111",
    };
    // Only under `.a1111`, under `.comfy` there is exactly one weighting form, so the
    // field would imply a choice that does not exist.
    const emph_line = if (syntax == .a1111)
        try gpa.print(", Emphasis: {s}", .{switch (emphasis) {
            .original => "Original",
            .no_norm => "No norm",
            .ignore => "Ignore",
        }})
    else
        try gpa.dupe(u8, "");
    defer gpa.free(emph_line);

    const compat_line = if (compat == .comfy)
        try gpa.dupe(u8, "")
    else
        try gpa.dupe(u8, ", Compat: A1111");
    defer gpa.free(compat_line);

    // Only the knobs that were actually overridden, so the common block is unchanged.
    const base: CompatConfig = .of(compat);
    var extra: std.ArrayList(u8) = .empty;
    defer extra.deinit(gpa);
    if (cc.noise_src != base.noise_src) try extra.print(gpa, ", RNG: {s}", .{switch (cc.noise_src) {
        .torch_cpu => "CPU",
        .nv_philox => "NV",
    }});
    if (cc.sgm_noise_multiplier != base.sgm_noise_multiplier) {
        try extra.print(gpa, ", SGM noise multiplier: {s}", .{if (cc.sgm_noise_multiplier) "True" else "False"});
    }
    if (cc.quantize_timestep != base.quantize_timestep) {
        try extra.print(gpa, ", Quantize timesteps: {s}", .{if (cc.quantize_timestep) "True" else "False"});
    }

    return gpa.print("{s}\n{s}Steps: {d}, Sampler: {s}, {s}CFG scale: {d:.1}, Seed: {d}, Size: {d}x{d}, Model: {s}, Prompt syntax: {s}{s}{s}{s}",
        .{ prompt, neg_line, steps, samp.a1111Name(), sched_line, cfg, seed, width, height, model_name, syntax_name, emph_line, compat_line, extra.items },
    );
}

/// Append a clip's flow shifts to a `buildA1111Params` block, freeing `base`.
///
/// A separate function rather than two more parameters on the builder, which
/// already has fourteen and sixteen call sites. It is not a second copy of the
/// format: it lives beside the builder and extends the same trailing
/// comma-separated tail, so the image path's output stays byte-identical and a
/// reader parses one grammar.
///
/// These belong in the block for the reason every other field does: a reader
/// re-renders from it, and H3's two shifts change both the video schedule AND the
/// audio level. Recording only the video one, or neither, hands back a different
/// clip.
pub fn appendClipParams(gpa: std.mem.Allocator, base: []u8, shifts: minimax_h3.Shifts) ![]u8 {
    defer gpa.free(base);
    return gpa.print("{s}, Shift: {d:.4}, Audio shift: {d:.4}", .{ base, shifts.video, shifts.audio });
}

/// One LoRA as the metadata block records it.
pub const LoraRecord = struct {
    /// File stem, the name a reader matches against its own library.
    name: []const u8,
    /// AutoV2, or empty when it could not be computed.
    hash: []const u8 = "",
    strength: f32 = 1.0,
    /// `lora.Schedule`'s text form, empty for every step.
    schedule: []const u8 = "",
};

/// Everything a render used that the settings line does not already name.
///
/// Separate from `buildA1111Params`' parameters for `appendClipParams`' reason:
/// that builder already has sixteen. Every field is optional, and an empty one is
/// simply not written, so a family that has no VAE or no second encoder produces
/// the same block it always did.
pub const Extras = struct {
    /// Text encoder file stems. `Clip 1` / `Clip 2` are what A1111 and Civitai
    /// call them, so a reader that already knows those names finds them.
    clip1: []const u8 = "",
    clip2: []const u8 = "",
    vae: []const u8 = "",
    /// AutoV2 hashes: the first 10 hex of the file's sha256, which is what
    /// `Model hash` has meant since A1111.
    model_hash: []const u8 = "",
    vae_hash: []const u8 = "",
    /// How the denoiser's weights are stored (`Session.weightDtype`).
    weight_dtype: []const u8 = "",
    /// What each component's activations ran at (`precision.Acts`). Our own field:
    /// nothing standard records it.
    act_dtype: []const u8 = "",
    /// The flow shift actually used. Recorded because `--shift` is settable and
    /// a reader that falls back to the family default silently renders a
    /// different image.
    shift: ?f32 = null,
    /// img2img strength; null for a text-to-image render.
    denoise: ?f32 = null,
    /// A stochastic sampler's noise level and noise multiplier, under A1111's own
    /// spellings (`Eta`, `Sigma noise`). Null when they were left at the default,
    /// on the same rule `RNG` and `SGM noise multiplier` follow: an ordinary
    /// render's block is unchanged, and an overridden one re-renders.
    eta: ?f64 = null,
    s_noise: ?f64 = null,
    /// The conditioning-noise curve and its knobs, empty when it was off. Ours, not
    /// A1111's: nothing upstream has this, so there is no existing spelling to
    /// match. The curve is QUOTED because it may contain commas (`clamp(a,0,1)`),
    /// and the settings line splits on those.
    cond_noise: []const u8 = "",
    cond_noise_amount: ?f32 = null,
    cond_noise_seed: ?u64 = null,
    cond_noise_negative: ?f32 = null,
    /// Conditioning steering terms. Written as ONE quoted comma-separated list, the
    /// shape A1111 already uses for `Lora hashes`, because the count varies.
    cond_steers: []const CondNoise.Steer = &.{},
    loras: []const LoraRecord = &.{},
    /// The build that wrote the block, written as `Version: TensorPencil <version>`
    /// the way A1111 and Forge name themselves. Readers tell the generator apart by
    /// it. The library has no `version` module, so the executables fill this in.
    version: []const u8 = "",
};

/// Append `r` to a `buildA1111Params` block, freeing `base`.
///
/// The field names are A1111's and Civitai's rather than ours: `Clip 1`,
/// `VAE hash`, `Lora hashes`, `Hashes`. A reader that already parses those gets
/// them for free, and inventing a second vocabulary would mean nothing outside
/// this project could read the block.
///
/// `Hashes` is built here from the same values rather than passed in, so the
/// JSON and the flat fields cannot disagree.
pub fn appendExtraParams(gpa: std.mem.Allocator, base: []u8, r: Extras) ![]u8 {
    defer gpa.free(base);
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(gpa);
    try out.appendSlice(gpa, base);

    if (r.model_hash.len > 0) try out.print(gpa, ", Model hash: {s}", .{r.model_hash});
    if (r.clip1.len > 0) try out.print(gpa, ", Clip 1: {s}", .{r.clip1});
    if (r.clip2.len > 0) try out.print(gpa, ", Clip 2: {s}", .{r.clip2});
    if (r.vae.len > 0) try out.print(gpa, ", VAE: {s}", .{r.vae});
    if (r.vae_hash.len > 0) try out.print(gpa, ", VAE hash: {s}", .{r.vae_hash});
    if (r.weight_dtype.len > 0) try out.print(gpa, ", Weight dtype: {s}", .{r.weight_dtype});
    if (r.act_dtype.len > 0) try out.print(gpa, ", Activation dtype: \"{s}\"", .{r.act_dtype});
    if (r.shift) |v| try out.print(gpa, ", Shift: {d:.4}", .{v});
    if (r.denoise) |v| try out.print(gpa, ", Denoise: {d:.4}", .{v});
    if (r.eta) |v| try out.print(gpa, ", Eta: {d:.4}", .{v});
    if (r.s_noise) |v| try out.print(gpa, ", Sigma noise: {d:.4}", .{v});
    if (r.cond_noise.len > 0) {
        try out.print(gpa, ", Cond noise: \"{s}\"", .{r.cond_noise});
        if (r.cond_noise_amount) |v| try out.print(gpa, ", Cond noise amount: {d:.4}", .{v});
        if (r.cond_noise_seed) |v| try out.print(gpa, ", Cond noise seed: {d}", .{v});
        if (r.cond_noise_negative) |v| try out.print(gpa, ", Cond noise negative: {d:.4}", .{v});
    }
    if (r.cond_steers.len > 0) {
        try out.appendSlice(gpa, ", Cond steer: \"");
        var n: usize = 0;
        for (r.cond_steers) |t| {
            if (!t.on()) continue;
            if (n > 0) try out.appendSlice(gpa, ", ");
            try out.print(gpa, "{s}: {d:.2}", .{ t.text, t.scale });
            n += 1;
        }
        try out.appendSlice(gpa, "\"");
    }

    if (r.loras.len > 0) {
        // A1111 spells both of these as ONE quoted comma-separated list, which is
        // why they are not one field per LoRA.
        try out.appendSlice(gpa, ", Lora hashes: \"");
        for (r.loras, 0..) |l, i| {
            if (i > 0) try out.appendSlice(gpa, ", ");
            try out.print(gpa, "{s}: {s}", .{ l.name, l.hash });
        }
        try out.appendSlice(gpa, "\", Lora strengths: \"");
        for (r.loras, 0..) |l, i| {
            if (i > 0) try out.appendSlice(gpa, ", ");
            try out.print(gpa, "{s}: {d:.2}", .{ l.name, l.strength });
        }
        try out.appendSlice(gpa, "\"");
        // Ours: nothing upstream schedules a LoRA. Beside `Lora strengths` rather
        // than inside it, whose values every reader parses as a number, and only
        // when one is scheduled, so an ordinary block is unchanged.
        const scheduled = for (r.loras) |l| {
            if (l.schedule.len > 0) break true;
        } else false;
        if (scheduled) {
            try out.appendSlice(gpa, ", Lora schedules: \"");
            var first = true;
            for (r.loras) |l| {
                if (l.schedule.len == 0) continue;
                if (!first) try out.appendSlice(gpa, ", ");
                first = false;
                try out.print(gpa, "{s}: {s}", .{ l.name, l.schedule });
            }
            try out.appendSlice(gpa, "\"");
        }
    }

    if (r.version.len > 0) try out.print(gpa, ", Version: TensorPencil {s}", .{r.version});

    // Civitai's resource map, last as Civitai writes it. Keys are kind-prefixed
    // (`lora:<name>`); the model and VAE use their bare kind.
    var n: usize = 0;
    var j: std.ArrayList(u8) = .empty;
    defer j.deinit(gpa);
    if (r.model_hash.len > 0) {
        try j.print(gpa, "\"model\":\"{s}\"", .{r.model_hash});
        n += 1;
    }
    if (r.vae_hash.len > 0) {
        if (n > 0) try j.append(gpa, ',');
        try j.print(gpa, "\"vae\":\"{s}\"", .{r.vae_hash});
        n += 1;
    }
    for (r.loras) |l| {
        if (l.hash.len == 0) continue;
        if (n > 0) try j.append(gpa, ',');
        try j.print(gpa, "\"lora:{s}\":\"{s}\"", .{ l.name, l.hash });
        n += 1;
    }
    if (n > 0) try out.print(gpa, ", Hashes: {{{s}}}", .{j.items});

    return out.toOwnedSlice(gpa);
}

/// AutoV2 hashes for the files a render used, computed at most once each.
///
/// Owned by the caller rather than a global: the CLI makes one per run, a daemon
/// one per engine. Hashing a checkpoint is a read of the whole file, so doing it
/// per image would cost more than the render.
/// What `HashCache` reports while it works, so a UI can say a render is waiting
/// on a one-off file read. Logging happens regardless; this is only the extra
/// surface.
pub const HashNotice = struct {
    path: []const u8,
    /// Null while it is starting; set when it finished, with how long it took.
    took_ns: ?i128 = null,
};

/// AutoV2 hashes (`sha256(file)[:10]`) for the files a render used.
///
/// Reading a `<path>.sha256` sidecar is the fast path and the usual one: the
/// tools that publish these checkpoints write one, and 64 bytes beats 8 GB. When
/// none exists the file is read once, the digest is SAVED as a sidecar, and every
/// later render on this machine, from any front end, takes the fast path. That
/// saving is the whole point: hashing per render cost more than the render.
///
/// Owned by the caller (the CLI one per run, a daemon one per engine) so the
/// in-process map also holds within a run.
pub const HashCache = struct {
    map: std.StringHashMapUnmanaged([]const u8) = .empty,
    /// False: read a sidecar if there is one, otherwise report nothing. The
    /// escape hatch for anyone who does not want to pay even once.
    compute: bool = true,
    /// Called just before a file is read and again when it is done. Both carry
    /// the path; the second carries the elapsed time.
    notify: ?*const fn (ctx: ?*anyopaque, n: HashNotice) void = null,
    notify_ctx: ?*anyopaque = null,
    /// Polled while reading, so cancelling a render does not leave a minute of
    /// hashing behind it.
    cancel: ?*std.atomic.Value(bool) = null,

    pub fn deinit(self: *HashCache, gpa: std.mem.Allocator) void {
        var it = self.map.iterator();
        while (it.next()) |e| {
            gpa.free(e.key_ptr.*);
            gpa.free(e.value_ptr.*);
        }
        self.map.deinit(gpa);
        self.* = undefined;
    }

    /// The first 10 hex of `path`'s sha256, or "" when it cannot be had. The
    /// returned slice is owned by the cache and lives until `deinit`.
    pub fn autoV2(self: *HashCache, gpa: std.mem.Allocator, io: std.Io, path: []const u8) []const u8 {
        if (path.len == 0) return "";
        if (self.map.get(path)) |h| return h;
        const h = self.compute_(gpa, io, path) catch "";
        if (h.len == 0) return "";
        const key = gpa.dupe(u8, path) catch {
            gpa.free(h);
            return "";
        };
        self.map.put(gpa, key, h) catch {
            gpa.free(key);
            gpa.free(h);
            return "";
        };
        return h;
    }

    fn compute_(self: *HashCache, gpa: std.mem.Allocator, io: std.Io, path: []const u8) ![]const u8 {
        // AutoV2 is defined per file; a split checkpoint has none to record.
        if (core_sharded.resolve(gpa, io, std.Io.Dir.cwd(), path) catch null) |set| {
            set.deinit(gpa);
            return "";
        }
        // A folder holding one checkpoint is that file.
        if (core_sharded.singleInFolder(gpa, io, std.Io.Dir.cwd(), path) catch null) |file| {
            defer gpa.free(file);
            return self.compute_(gpa, io, file);
        }
        var name_buf: [512]u8 = undefined;
        const side = sidecarPath(&name_buf, path) catch return error.NameTooLong;
        const cwd = std.Io.Dir.cwd();

        if (cwd.readFileAlloc(io, side, gpa, .limited(4096))) |txt| {
            defer gpa.free(txt);
            // Lenient: a bare digest is what the files here hold, but a
            // `sha256sum` line puts the name after it.
            const hex = std.mem.trim(u8, txt, " \t\r\n");
            if (hex.len >= 10 and isHex(hex[0..10])) return gpa.dupe(u8, hex[0..10]);
        } else |_| {}

        if (!self.compute) return "";

        if (self.notify) |f| f(self.notify_ctx, .{ .path = path });
        std.log.info("hashing {s} once, to write its .sha256 sidecar", .{path});
        const t0 = std.Io.Clock.real.now(io).nanoseconds;

        const digest = try self.digestOf(io, path);
        const took = std.Io.Clock.real.now(io).nanoseconds - t0;
        var hex_buf: [64]u8 = undefined;
        const hex = std.mem.print(&hex_buf, "{x}", .{digest[0..]}) catch unreachable;

        writeSidecar(io, side, hex) catch |err| std.log.warn(
            "could not write {s} ({t}); this file will be hashed again next time",
            .{ side, err },
        );
        std.log.info("hashed {s} in {d:.1}s: {s}", .{ path, @as(f64, @floatFromInt(took)) / 1e9, hex[0..10] });
        if (self.notify) |f| f(self.notify_ctx, .{ .path = path, .took_ns = took });
        return gpa.dupe(u8, hex[0..10]);
    }

    fn digestOf(self: *HashCache, io: std.Io, path: []const u8) ![32]u8 {
        var f = try std.Io.Dir.cwd().openFile(io, path, .{});
        defer f.close(io);
        var sha = std.crypto.hash.sha2.Sha256.init(.{});
        // Two buffers, deliberately: `reader` takes the first as its OWN storage,
        // so reading into that same array aliases it and hashes leftovers.
        var rbuf: [64 << 10]u8 = undefined;
        var chunk: [64 << 10]u8 = undefined;
        var r = f.reader(io, &rbuf);
        while (true) {
            if (self.cancel) |c| if (c.load(.acquire)) return error.Canceled;
            // A read error must not end the digest early: it would be written to a
            // sidecar and trusted from then on.
            const n = r.interface.readSliceShort(&chunk) catch return error.ReadFailed;
            if (n == 0) break;
            sha.update(chunk[0..n]);
        }
        var digest: [32]u8 = undefined;
        sha.final(&digest);
        return digest;
    }
};

/// Where a model's digest sits: its extension REPLACED by `.sha256`, so
/// `foo/bar.safetensors` pairs with `foo/bar.sha256`.
///
/// ⚠️ Replaced, not appended. That is what the sidecars already beside these
/// checkpoints are called, and appending instead silently matches none of them,
/// which reads as "no sidecar anywhere" and hashes every file on every render.
/// The only symptom of getting it wrong is slowness.
///
/// A file with no extension just gains one. Two models in one directory whose
/// names differ only by extension would share a sidecar, which is a wrinkle in
/// the convention itself, not something to fix here.
fn sidecarPath(buf: []u8, path: []const u8) ![]const u8 {
    const dir = std.Io.Dir.path.dirname(path);
    const stem = std.Io.Dir.path.stem(path);
    return if (dir) |d|
        std.mem.print(buf, "{s}{c}{s}.sha256", .{ d, std.Io.Dir.path.sep, stem })
    else
        std.mem.print(buf, "{s}.sha256", .{stem});
}

/// Write `hex` to `path` through a temp file and a rename, so a reader never
/// sees a partial digest.
///
/// ⚠️ 64 bytes, bare lowercase hex, NO trailing newline: that is byte-for-byte
/// what the sidecars already beside these checkpoints hold, and other tools read
/// them.
fn writeSidecar(io: std.Io, path: []const u8, hex: []const u8) !void {
    std.debug.assert(hex.len == 64);
    var tmp_buf: [520]u8 = undefined;
    const tmp = try std.mem.print(&tmp_buf, "{s}.tmp", .{path});
    const cwd = std.Io.Dir.cwd();
    try cwd.writeFile(io, .{ .sub_path = tmp, .data = hex });
    errdefer cwd.deleteFile(io, tmp) catch {};
    try std.Io.Dir.rename(.cwd(), tmp, .cwd(), path, io);
}

fn isHex(s: []const u8) bool {
    for (s) |c| if (!std.ascii.isHex(c)) return false;
    return true;
}

pub const Image = struct {
    /// Interleaved RGB, [height][width][3].
    rgb: []u8,
    /// [height][width], from a decoder that has an alpha channel (Qwen-Image 2.1).
    alpha: ?[]u8 = null,
    width: usize,
    height: usize,
    /// The flow shift this render RESOLVED, for the metadata block. Not
    /// `Options.shift`: unless `explicit_shift` was set, the family's own default
    /// is what ran and the option still holds the struct default.
    shift: f32 = 0,
    /// `Session.weightDtype`, captured here because the session is gone by the
    /// time a caller writes the file. Static storage (`@tagName`).
    weight_dtype: []const u8 = "",
    /// The family that rendered it, for the metadata's default scheduler.
    family: ?Family = null,
    /// What each component ran at, after any fallback (`Session.acts`).
    acts: ?precision.Acts = null,
    /// `Session.sources`, for the same reason.
    sources: Sources = .initFill(.none),

    pub fn deinit(self: *Image, gpa: std.mem.Allocator) void {
        gpa.free(self.rgb);
        if (self.alpha) |a| gpa.free(a);
        self.* = undefined;
    }

    /// The PNG a saver writes: RGBA when some pixel is not fully opaque.
    pub fn encodePng(self: *const Image, gpa: std.mem.Allocator, out: *std.ArrayList(u8), texts: []const image.TextChunk) !void {
        const a = self.alpha orelse return image.encodePngRgbText(gpa, out, self.rgb, self.width, self.height, texts);
        if (std.mem.allEqual(u8, a, 255)) return image.encodePngRgbText(gpa, out, self.rgb, self.width, self.height, texts);
        const rgba = try image.interleaveRgba(gpa, self.rgb, a, self.width, self.height);
        defer gpa.free(rgba);
        return image.encodePngText(gpa, out, rgba, self.width, self.height, 4, texts);
    }
};

/// What a sampling run is shaped like: the latent's dims, and for the families
/// whose latent is a *pair* of streams, the second one too.
///
/// This replaced a `(lat_h, lat_w)` pair threaded through the stage API. The
/// still-image families are `t == 1, audio == null`, which is why they read the
/// same as before; a video family sets `t`, and MiniMax H3 additionally carries
/// an audio stream that is denoised in the same pass.
///
/// A flat latent buffer is the visual stream followed by the audio stream, which
/// is the layout ComfyUI packs too (its audio slice starts at `prod(visual)`).
/// `audioOffset` is that split.
pub const LatentShape = struct {
    /// The audio stream of an audio-video latent: `[channels][streams][t]`,
    /// stereo packed as two whole time axes rather than interleaved.
    pub const Audio = struct {
        channels: usize,
        /// Stereo is 2. Named `streams` rather than `channels` because
        /// `channels` above is the latent's feature count, not the speaker count.
        streams: usize,
        t: usize,

        pub fn elems(self: Audio) usize {
            return self.channels * self.streams * self.t;
        }
    };

    channels: usize,
    /// Latent frames. 1 for every still-image family.
    t: usize = 1,
    h: usize,
    w: usize,
    /// Null for every family whose latent is a single stream.
    audio: ?Audio = null,

    pub fn plane(self: LatentShape) usize {
        return self.h * self.w;
    }

    /// Elements in the visual stream: image or video, whichever this is.
    pub fn visualElems(self: LatentShape) usize {
        return self.channels * self.t * self.plane();
    }

    pub fn audioElems(self: LatentShape) usize {
        return if (self.audio) |a| a.elems() else 0;
    }

    /// Total elements of the packed flat latent.
    pub fn elems(self: LatentShape) usize {
        return self.visualElems() + self.audioElems();
    }

    /// Where the audio stream starts in a packed flat latent.
    pub fn audioOffset(self: LatentShape) usize {
        return self.visualElems();
    }

    /// Whether this is a moving picture rather than a still. Not the same
    /// question as whether the family CAN do video: a one-frame render of a
    /// video family is still a still.
    pub fn isVideo(self: LatentShape) bool {
        return self.t > 1;
    }

    pub fn eql(a: LatentShape, b: LatentShape) bool {
        if (a.channels != b.channels or a.t != b.t or a.h != b.h or a.w != b.w) return false;
        if ((a.audio == null) != (b.audio == null)) return false;
        if (a.audio) |aa| {
            const bb = b.audio.?;
            if (aa.channels != bb.channels or aa.streams != bb.streams or aa.t != bb.t) return false;
        }
        return true;
    }
};

/// A decoded clip: frames plus the soundtrack the same run produced.
///
/// Plain data on purpose. Muxing lives in the driver (`src/av.zig`, libav,
/// linked into the executables only) so the library tier stays pure Zig, the
/// same split the libvips image decode already uses.
pub const Clip = struct {
    /// Interleaved RGB for every frame back to back, [frames][height][width][3],
    /// one allocation.
    rgb: []u8,
    frames: usize,
    width: usize,
    height: usize,
    /// Frame rate as an exact rational, because a container needs one and 24/1
    /// is not the only rate a family might use.
    fps_num: u32,
    fps_den: u32 = 1,
    /// Interleaved samples in [-1, 1], [samples][audio_channels]. Empty when the
    /// family produces no audio.
    audio: []f32 = &.{},
    audio_channels: usize = 0,
    audio_sample_rate: u32 = 0,

    pub fn frameBytes(self: Clip) usize {
        return self.width * self.height * 3;
    }

    pub fn frame(self: Clip, i: usize) []u8 {
        const n = self.frameBytes();
        return self.rgb[i * n ..][0..n];
    }

    pub fn hasAudio(self: Clip) bool {
        return self.audio.len > 0;
    }

    /// Samples per audio channel.
    pub fn audioFrames(self: Clip) usize {
        return if (self.audio_channels == 0) 0 else self.audio.len / self.audio_channels;
    }

    pub fn deinit(self: *Clip, gpa: std.mem.Allocator) void {
        gpa.free(self.rgb);
        if (self.audio.len > 0) gpa.free(self.audio);
        self.* = undefined;
    }
};

/// A MiniMax H3 prompt's reference payload: the layout shapes, the DiT's
/// condition rows and the text region's VIDEO-tagged spans, all derived from the
/// same pass over the pictures.
pub const H3Refs = struct {
    /// Keyframe layout shapes. They come FIRST in the packed layout, before the
    /// references, so `cond_video` concatenates them in that order too.
    keyframes: []minimax_h3.Keyframe,
    /// Per-reference layout shapes, in request order.
    refs: []minimax_h3.Ref,
    /// Patchified condition rows for every reference, concatenated in layout
    /// order and already noised (`minimax_h3.packCondRows`).
    /// `[total_video_cond_rows][videoPatchDim]`.
    cond_video: []f32,
    /// The same for the AUDIO condition rows, concatenated in the same layout
    /// order. `[total_audio_cond_rows][audio_latent_channels]`, and empty when no
    /// reference carries a soundtrack.
    cond_audio: []f32,
    /// One per spliced vision block, widened by one on each side.
    tag_spans: []minimax_h3.VisionSpan,

    pub fn deinit(self: *H3Refs, gpa: std.mem.Allocator) void {
        gpa.free(self.keyframes);
        gpa.free(self.refs);
        gpa.free(self.cond_video);
        gpa.free(self.cond_audio);
        gpa.free(self.tag_spans);
        self.* = undefined;
    }
};

/// MiniMax-H3-Image's per-render denoiser state: the packed layout, the trunk's
/// workspace on whichever backend runs it, and the refined text rows of each
/// branch. Both branches share one layout, since the zeroed negative keeps the
/// positive's length, tags and references.
pub const H3Image = struct {
    layout: minimax_h3.PackedLayout,
    ws: ?minimax_h3.Workspace = null,
    cu: ?minimax_h3_cuda.Session = null,
    cu_ws: ?minimax_h3_cuda.Workspace = null,
    vk: ?minimax_h3_gpu.Session = null,
    vk_ws: ?minimax_h3_gpu.Workspace = null,
    /// `[text_len][hidden]`, through `condition_proj` and the token refiner.
    text_pos: []f32 = &.{},
    /// The same for zeros, empty without CFG.
    text_neg: []f32 = &.{},
    /// The references' rows, borrowed from the positive conditioning.
    cond_video: []const f32 = &.{},

    fn init(sess: *Session, gpa: std.mem.Allocator, cond: Cond, lat_h: usize, lat_w: usize, use_cfg: bool) !H3Image {
        const m = &sess.models.minimax_h3_image;
        const refs = cond.h3;
        // `Family.latentMustBeEven` keeps the 2x2 patch whole.
        if (lat_h % 2 != 0 or lat_w % 2 != 0) return error.LatentMustBeEven;
        var st: H3Image = .{ .layout = try minimax_h3.PackedLayout.build(gpa, .{
            .text_len = cond.seq,
            .latent_t = 1,
            .latent_h = lat_h,
            .latent_w = lat_w,
            .audio_t = 0,
        }, &.{}, if (refs) |r| r.refs else &.{}, if (refs) |r| r.tag_spans else &.{}) };
        errdefer st.deinit(sess, gpa);
        st.cond_video = if (refs) |r| r.cond_video else &.{};

        if (sess.cu_be) |b| {
            if (minimax_h3_cuda.supported(&m.dit)) {
                sess.setMemTag(.dit);
                st.cu = try minimax_h3_cuda.Session.init(b, gpa, &m.dit, &st.layout);
                st.cu_ws = try minimax_h3_cuda.Workspace.init(b, &m.dit, st.layout.seq_len, sess.actFor(.denoiser));
            } else std.log.warn("MiniMax H3 Image: this checkpoint's trunk weights have no CUDA path; the trunk runs on the CPU.", .{});
        } else if (sess.gpu_ctx) |gc| {
            if (minimax_h3_gpu.supported(gc, &m.dit)) {
                sess.setMemTag(.dit);
                st.vk = try minimax_h3_gpu.Session.init(gc, gpa, &m.dit, &st.layout);
                st.vk_ws = try minimax_h3_gpu.Workspace.init(gc, &m.dit, st.layout.seq_len, sess.actFor(.denoiser));
            } else std.log.warn("MiniMax H3 Image: this checkpoint's trunk weights have no Vulkan path; the trunk runs on the CPU.", .{});
        }
        if (st.cu == null and st.vk == null) st.ws = try minimax_h3.Workspace.init(gpa, m.dit.cfg, &st.layout);

        const hidden = m.dit.cfg.hidden;
        st.text_pos = try gpa.alloc(f32, cond.seq * hidden);
        try minimax_h3.refineText(&m.dit, sess.io, gpa, st.text_pos, cond.data, cond.seq);
        if (use_cfg) {
            const zeros = try gpa.alloc(f32, cond.data.len);
            defer gpa.free(zeros);
            @memset(zeros, 0);
            st.text_neg = try gpa.alloc(f32, cond.seq * hidden);
            try minimax_h3.refineText(&m.dit, sess.io, gpa, st.text_neg, zeros, cond.seq);
        }
        return st;
    }

    fn deinit(self: *H3Image, sess: *Session, gpa: std.mem.Allocator) void {
        if (sess.cu_be) |b| {
            if (self.cu_ws) |*w| w.deinit(b);
            if (self.cu) |*c| c.deinit(b);
        }
        if (sess.gpu_ctx) |gc| {
            if (self.vk_ws) |*w| w.deinit(gc);
            if (self.vk) |*c| c.deinit(gc);
        }
        if (self.ws) |*w| w.deinit(gpa);
        if (self.text_pos.len > 0) gpa.free(self.text_pos);
        if (self.text_neg.len > 0) gpa.free(self.text_neg);
        self.layout.deinit();
        self.* = undefined;
    }

    fn forward(self: *H3Image, sess: *Session, gpa: std.mem.Allocator, v_out: []f32, latent: []const f32, sigma: f32, sigmas: []const f32, text: []const f32, cancel: ?*std.atomic.Value(bool)) !void {
        const dit = &sess.models.minimax_h3_image.dit;
        const in: minimax_h3.Inputs = .{
            .video = latent,
            .audio = &.{},
            .text = text,
            .sigma = sigma,
            .sample_sigmas = sigmas,
            .cond_video = self.cond_video,
        };
        if (self.cu) |*cu| {
            try minimax_h3_cuda.forward(dit, sess.cu_be.?, cu, &self.cu_ws.?, sess.io, gpa, &self.layout, v_out, &.{}, in, cancel);
        } else if (self.vk) |*vk| {
            try minimax_h3_gpu.forward(dit, sess.gpu_ctx.?, vk, &self.vk_ws.?, sess.io, gpa, &self.layout, v_out, &.{}, in, cancel);
        } else {
            try minimax_h3.forward(dit, sess.io, gpa, &self.ws.?, &self.layout, v_out, &.{}, in);
        }
    }
};

/// Stripped conditioning: [seq][12][2560] plus its length. Produced by
/// `Session.encode`, consumed by `Session.denoiser` / `Session.predict`; the
/// caller owns `data`.
pub const Cond = struct {
    data: []f32,
    seq: usize,
    /// MiniMax H3 only: what the references contribute to the DIT, produced by
    /// `encode` because that is where the pictures were processed.
    ///
    /// It rides on the conditioning for the same reason SDXL's pooled vector does:
    /// the layout and the payload need it, and deriving it again from a
    /// re-tokenized prompt is how the two would drift apart.
    h3: ?H3Refs = null,
    /// SenseNova and Beers: the RoPE position the generated block starts at (SenseNova's
    /// t index, Beers' time token), null for `seq`.
    ///
    /// It rides on the conditioning because it is NOT derivable from `seq`: an image
    /// in the prefix takes fewer positions than tokens, so the position runs short of
    /// the token count. Reconstructing it as `seq` puts the canvas past where the
    /// prefix ended, and at theta 5e6 the fastest channel turns a radian per position,
    /// so the canvas attends against a prefix rotated out from under it and the render
    /// is structured noise.
    gen_pos: ?u32 = null,
    /// SDXL's pooled CLIP-G vector (1280). Null for the families that do not use one.
    ///
    /// It rides on the conditioning rather than being folded into it because the vector
    /// the UNet actually consumes (`y`) also carries the *image size*, which `encode` does
    /// not know, so the pooled half is produced here and combined in `Session.denoiser`,
    /// which does.
    pooled: ?[]f32 = null,
    /// Extra conditionings for a prompt whose text CHANGES DURING the render, A1111's
    /// `[a:b:0.5]` and `[a|b]`. Null for every static prompt, which is every prompt in
    /// the ComfyUI dialect.
    ///
    /// Entry 0 is this `Cond` itself (`data`/`seq`/`pooled`), so a caller that
    /// ignores `sched` reads the step-0 conditioning and behaves exactly as before. That
    /// is what keeps `Session.predict`, the composed-stages equality and ggufy's whole
    /// measurement ladder working unchanged.
    sched: ?Schedule = null,

    /// The step -> conditioning map for a scheduled prompt.
    pub const Schedule = struct {
        /// Entries 1.., each a complete conditioning with its own `seq` and `pooled`.
        /// Deduplicated by prompt text: `[a|b]` over 35 steps has 35 schedule *entries*
        /// but only 2 distinct texts, and building 35 conditionings for 2 prompts would
        /// cost 33 pointless tower forwards and 33 device sessions.
        extra: []Cond,
        /// Per-step index into `[this] ++ extra`, length = the render's step count.
        at: []u8,

        /// Which conditioning step `i` (0-based) uses. Steps past the end clamp to the
        /// last, so a schedule built for fewer steps than the render still resolves.
        pub fn indexAt(self: Schedule, i: usize) usize {
            if (self.at.len == 0) return 0;
            return self.at[@min(i, self.at.len - 1)];
        }
    };

    /// Total distinct conditionings, including entry 0.
    pub fn entryCount(self: *const Cond) usize {
        return 1 + if (self.sched) |s| s.extra.len else 0;
    }

    /// Conditioning `i`, where 0 is this one.
    pub fn entry(self: *const Cond, i: usize) *const Cond {
        if (i == 0) return self;
        return &self.sched.?.extra[i - 1];
    }

    pub fn deinit(self: *Cond, gpa: std.mem.Allocator) void {
        gpa.free(self.data);
        if (self.pooled) |p| gpa.free(p);
        if (self.h3) |*r| r.deinit(gpa);
        if (self.sched) |s| {
            // The extras are plain Conds with no schedule of their own, so this recurses
            // exactly one level.
            for (s.extra) |*e| e.deinit(gpa);
            gpa.free(s.extra);
            gpa.free(s.at);
        }
        self.* = undefined;
    }
};

/// Seeded perturbation of the text conditioning, shaped by a `core/noise_curve.zig`
/// expression. Where the noise goes matters more than how much of it there is.
///
/// The curve reads:
///   `t`    normalized depth over the conditioning's SEGMENT axis -- krea2's 12 encoder
///          taps, SDXL's CLIP-L then CLIP-G, SenseNova's layers. A family whose
///          conditioning is one segment (sd15, zimage, anima, mageflow, h3) evaluates
///          the curve at t = 0, so a curve written in `t` alone is flat there.
///   `l`/`n` token index and token count, so `a*(1-l/n)` fronts the prompt and `a*l/n`
///          backs it. A curve in `l/n` is a statement about where the REAL tokens sit,
///          which is not the same question per encoder: a short CLIP prompt occupies
///          the front of a 77-token window and the rest is padding, so backing the
///          curve spends the budget on pad rows and barely moves the image.
///   `a`    the amount knob (`amount` below), so a shape and its amplitude stay separate.
///
/// Applied during `Session.encode`, not after it: every device arm transforms and
/// uploads the conditioning once, inside `Session.denoiser`, so a perturbation applied
/// later would reach the CPU forward and nothing else.
pub const CondNoise = struct {
    /// Whether a token's taps get one draw or one each.
    ///
    /// krea2 collapses the 12 taps with a signed weight, so it amplifies noise that
    /// differs between them and passes noise they share. Falls back to `independent`
    /// where the segments are different encoders (SDXL's two CLIPs), not depths.
    pub const Shape = enum {
        /// An independent draw per tap. Destroys the layer contrast.
        independent,
        /// One draw per token, shared by every tap. Shifts the embedding.
        shared,
    };

    /// Curve expression, and the feature's switch: empty is off.
    curve: []const u8 = "",
    /// Whether a token's taps share one draw. See `Shape`.
    shape: Shape = .independent,
    /// Rescale each perturbed vector to the length it had. Noise otherwise lengthens
    /// it by `sqrt(1 + sigma^2)`, so the conditioning arrives louder as well as
    /// noisier -- two things changing at once.
    keep_norm: bool = false,
    /// The curve's `a`.
    amount: f32 = 1,
    /// null derives the field from the render seed. Set it to hold the field fixed
    /// while sweeping something else.
    seed: ?u64 = null,
    /// Multiplies `amount` on the CFG negative branch. 0 leaves it alone: the two
    /// branches are subtracted, so one field on both partly cancels.
    neg_scale: f32 = 0,
    /// Whether SDXL's pooled CLIP-G vector takes the noise too. Off leaves the UNet's
    /// `y` untouched, so SDXL looks far less sensitive than it is.
    pooled: bool = true,
    /// Steer the conditioning along the directions of OTHER prompts, instead of
    /// (or as well as) a random one. Empty is off.
    ///
    /// Independent terms, applied in order and simply added, so "more tentacles"
    /// and "less anime" are two entries with opposite signs rather than one
    /// compromise. Only the POSITIVE branch is steered: under CFG the guidance
    /// difference then amplifies the move instead of cancelling it.
    steers: []const Steer = &.{},

    /// What a steering term's direction is measured from.
    ///
    /// `empty` is `steer - encode("")`: what the phrase is relative to NOTHING. It
    /// carries a large component that every phrase shares -- "this conditioning says
    /// something" against "this one says nothing" -- so two unrelated terms overlap
    /// heavily and a term reads partly as "more prompt", not as its own meaning.
    ///
    /// `prompt` is `steer - <the conditioning being steered>`: the direction FROM
    /// where this render already is TOWARD the phrase. Both ends are real points, the
    /// shared component cancels, and it costs no extra encode because the contrast is
    /// the conditioning already in hand.
    /// `concat` is not a direction at all: it APPENDS the phrase's own token rows to
    /// the conditioning sequence, so the DiT can attend to them in one place instead
    /// of every existing token being nudged. That is the only mode that can add an
    /// object without trading away the prompt, and `scale` multiplies the appended
    /// rows rather than moving anything.
    ///
    /// `orthogonal` is `steer` with everything PARALLEL to the current conditioning
    /// projected out. Adding it cannot reduce the prompt's own component, because it
    /// has none: it contributes only what the prompt does not already say. That is
    /// the difference between putting a moon in your scene and trading your scene
    /// for a moon.
    ///
    /// Note it needs no separate "minus the prompt" step: `proj_perp(a - b, b)` and
    /// `proj_perp(a, b)` are the same vector, since `b` is entirely along `b`.
    pub const Mode = enum { prompt, empty, orthogonal, concat };

    /// Whether `concat` can run on a family. It grows `Cond.seq`, which Z-Image
    /// refuses across its two CFG branches (their PADDED lengths must match), and it
    /// reallocates `Cond.data`, which `predictAnima` reads as "this is a scheduled
    /// conditioning" and drops to the host forward for. SenseNova's `data` is a KV
    /// cache with its own rope index, not a token sequence to append to.
    pub fn concatSupported(f: Family) bool {
        return switch (f) {
            .krea2, .sd15, .sdxl, .mageflow, .moss_image, .minimax_h3, .minimax_h3_image, .qwen_image21 => true,
            .zimage, .anima, .sensenova, .fibo2, .fibo, .nemotron_image, .beers => false,
        };
    }

    /// One steering term: a direction named by text, and how far to go.
    pub const Steer = struct {
        /// The direction is this text's conditioning MINUS the empty prompt's, per
        /// tap, normalized. The subtraction is what makes it a DIRECTION rather than
        /// a second prompt: every short prompt's conditioning is dominated by what
        /// all prompts share (template tokens, the mean embedding), and adding that
        /// raw would shift every render the same way whatever word was typed.
        text: []const u8 = "",
        /// How far, in units of the conditioning's own RMS, so it reads on the same
        /// scale as `amount`. Negative moves AWAY from the text.
        scale: f32 = 0,
        /// How the term reaches the conditioning. See `Mode`.
        mode: Mode = .prompt,

        pub fn on(self: Steer) bool {
            return self.text.len > 0 and self.scale != 0;
        }
    };

    pub fn steering(self: CondNoise) bool {
        for (self.steers) |t| if (t.on()) return true;
        return false;
    }

    /// Whether the NOISE half is on. Steering is independent (`steering`).
    pub fn on(self: CondNoise) bool {
        return self.curve.len > 0;
    }

    /// The render seed this branch's field is drawn from. Hashed rather than used
    /// directly so the conditioning field cannot share values with the latent draw,
    /// which reads `opts.seed` itself: turning noise on must move no bit of the
    /// initial noise or of any sampler draw, or an amplitude sweep is not an
    /// isolation. Keyed on the prompt TEXT rather than a schedule index so that
    /// `[a|b]` and two separate renders of `a` and `b` agree, and so editing one
    /// branch of a scheduled prompt does not reshuffle the other's noise.
    pub fn seedFor(self: CondNoise, render_seed: u64, pt: PromptType, text: []const u8) u64 {
        var h = std.hash.Wyhash.init(0x436f_6e64_4e6f_6973); // "CondNois"
        const base = self.seed orelse render_seed;
        h.update(std.mem.asBytes(&base));
        h.update(&[_]u8{@backingInt(pt)});
        h.update(text);
        return h.final();
    }

    /// The amount this branch perturbs at.
    pub fn amountFor(self: CondNoise, pt: PromptType) f32 {
        return switch (pt) {
            .positive => self.amount,
            .negative => self.amount * self.neg_scale,
        };
    }
};

/// Per-call knobs for `Session.encode`. Defaults match `Options`, so
/// `encode(gpa, prompt, .{})` is what `generate` does.
pub const EncodeOptions = struct {
    /// Which prompt dialect to parse. See `PromptSyntax`.
    prompt_syntax: PromptSyntax = .comfy,
    /// How an attention weight reaches the hidden states. Only read for `.a1111`.
    emphasis: Emphasis = .original,
    /// Steps the render will take, needed only by `.a1111`, whose `[a:b:when]` and
    /// `[a|b]` resolve against the step count. Zero means "one entry", which is what a
    /// caller that is not rendering a schedule wants.
    steps: usize = 0,
    cancel: ?*std.atomic.Value(bool) = null,
    /// MiniMax H3 reference pictures, in REQUEST order. Empty is t2va (or t2i),
    /// which is exactly the tokenized prompt. Ignored by every other family; the
    /// image release reads them as edit pictures.
    ///
    /// Pixels rather than shapes: `encode` runs both towers itself, because the
    /// LLM's features and the DiT's condition rows have to describe the same
    /// resized image and only one place should decide that.
    h3_ref_images: []const Session.RefImage = &.{},
    /// Pixel-area cap for the reference resize (the reference's `ref_image_size`
    /// policy). 0 takes the `max` behaviour, a 2048 px short edge.
    h3_ref_area: usize = 0,
    /// MiniMax H3 reference VIDEOS, after the images: that is the reference's own
    /// presentation order, and the `<Video k>` ordinals count within it.
    h3_ref_videos: []const Session.RefVideo = &.{},
    /// Standalone MiniMax H3 reference SOUNDTRACKS, after the videos. A reference
    /// video's own soundtrack rides on the video instead, and is labelled where
    /// the video is.
    h3_ref_audios: []const Session.RefAudio = &.{},
    /// Target clip length in frames, which caps how much of a reference video is
    /// used. 0 means no cap.
    h3_target_frames: usize = 0,
    /// MiniMax H3 keyframes, anchored at a pixel frame. Resized to the canvas
    /// below, which a keyframe shares with the target unlike a reference.
    h3_keyframes: []const Session.KeyframeReq = &.{},
    h3_canvas_h: usize = 0,
    h3_canvas_w: usize = 0,
    /// SenseNova reference pictures for image editing, in REQUEST order, planar
    /// `[3][h][w]` in [0, 1]. Empty is text-to-image. Ignored by every other
    /// family.
    ///
    /// NOT resized here, because the reference is not resized upstream either:
    /// ComfyUI's node takes the picture as the workflow hands it over, and the
    /// token count follows its extent. A caller that wants a budget applies it.
    sn_ref_images: []const sensenova.RefImage = &.{},
    /// Mage-Flow-Edit reference pictures, in REQUEST order, planar `[3][h][w]`
    /// in [0, 1]. Empty is text-to-image. Ignored by every other family.
    ///
    /// These are the VL tower's copies. The DiT's copies of the same pictures
    /// are VAE-encoded separately, at the RENDER's resolution, by
    /// `Session.mageflowRefLatents` -- the two resizes differ on purpose, see
    /// `encodeMageFlow`.
    ///
    /// ComfyUI puts the SAME references on the negative conditioning too: only
    /// the instruction differs between the two branches.
    mf_ref_images: []const Session.RefImage = &.{},
    /// Which conditioning branch this is. SenseNova's negative branch under
    /// EDITING is not the unconditional text prompt: it presents the reference
    /// pictures with no prompt at all.
    prompt_type: PromptType = .positive,
    /// Perturb the conditioning this encode produces. See `CondNoise`.
    cond_noise: CondNoise = .{},
    /// The render's seed: `cond_noise` derives its field from it when it carries no
    /// seed of its own, and MiniMax-H3 seeds its reference rows' noise with it.
    render_seed: u64 = 0,
};

/// Identifies what `encodeTextRaw(text, o)` puts in `Cond.data`, for
/// `Session.side_encodes`. The encoder's own state is not in it: the session
/// empties that cache when it changes.
fn encodeKey(fam: Family, text: []const u8, o: EncodeOptions) u64 {
    // Each field is hashed below or listed here with why it cannot change `data`.
    // A new field fails this until it is sorted into one or the other.
    const not_hashed = .{
        "cancel",
        // `encodeText`'s perturbation; `encodeTextRaw` never reads it.
        "cond_noise",
    };
    const hashed = .{
        // Hashed for Beers only, whose instruction it picks. Elsewhere it seeds
        // H3's reference rows, outside `data`, and hashing it would miss every render.
        "render_seed",
        "prompt_syntax", "emphasis",        "steps",         "prompt_type",
        "h3_ref_images", "h3_ref_area",     "h3_ref_videos", "h3_ref_audios",
        "h3_target_frames", "h3_keyframes", "h3_canvas_h",   "h3_canvas_w",
        "sn_ref_images", "mf_ref_images",
    };
    comptime {
        for (@typeInfo(EncodeOptions).@"struct".field_names) |name| {
            var n = 0;
            for (not_hashed) |x| n += @intFromBool(std.mem.eql(u8, x, name));
            for (hashed) |x| n += @intFromBool(std.mem.eql(u8, x, name));
            if (n != 1) @compileError("encodeKey: sort EncodeOptions." ++ name ++ " into hashed or not_hashed");
        }
    }

    var h = std.hash.Wyhash.init(0);
    const H = struct {
        fn int(hh: *std.hash.Wyhash, v: u64) void {
            hh.update(std.mem.asBytes(&v));
        }
        fn floats(hh: *std.hash.Wyhash, v: []const f32) void {
            int(hh, v.len);
            hh.update(std.mem.sliceAsBytes(v));
        }
        fn img(hh: *std.hash.Wyhash, r: Session.RefImage) void {
            int(hh, r.width);
            int(hh, r.height);
            floats(hh, r.rgb);
        }
        fn audio(hh: *std.hash.Wyhash, a: Session.RefAudio) void {
            int(hh, a.channels);
            int(hh, a.sample_rate);
            floats(hh, a.samples);
        }
    };
    H.int(&h, text.len);
    h.update(text);
    H.int(&h, @intFromEnum(o.prompt_syntax));
    H.int(&h, @intFromEnum(o.emphasis));
    H.int(&h, o.steps);
    H.int(&h, @intFromEnum(o.prompt_type));
    H.int(&h, o.h3_ref_images.len);
    for (o.h3_ref_images) |r| H.img(&h, r);
    H.int(&h, o.h3_ref_area);
    H.int(&h, o.h3_ref_videos.len);
    for (o.h3_ref_videos) |v| {
        H.int(&h, v.frames.len);
        for (v.frames) |f| H.img(&h, f);
        H.int(&h, @intFromBool(v.soundtrack != null));
        if (v.soundtrack) |a| H.audio(&h, a);
    }
    H.int(&h, o.h3_ref_audios.len);
    for (o.h3_ref_audios) |a| H.audio(&h, a);
    H.int(&h, o.h3_target_frames);
    H.int(&h, o.h3_keyframes.len);
    for (o.h3_keyframes) |k| {
        H.img(&h, k.img);
        H.int(&h, k.frame_index);
        H.int(&h, @intFromBool(k.cover_crop));
    }
    H.int(&h, o.h3_canvas_h);
    H.int(&h, o.h3_canvas_w);
    H.int(&h, o.sn_ref_images.len);
    for (o.sn_ref_images) |r| {
        H.int(&h, r.h);
        H.int(&h, r.w);
        H.floats(&h, r.rgb);
    }
    H.int(&h, o.mf_ref_images.len);
    for (o.mf_ref_images) |r| H.img(&h, r);
    if (fam == .beers) H.int(&h, o.render_seed % beers.instructions.len);
    return h.final();
}

test {
    _ = encode_cache;
}

test "encodeKey separates every option that reaches the rows, and the seed only where it picks the prompt" {
    const base: EncodeOptions = .{};
    const k = encodeKey(.krea2, "moon", base);
    try std.testing.expectEqual(k, encodeKey(.krea2, "moon", .{ .render_seed = 7 }));
    const kb0 = encodeKey(.beers, "moon", base);
    try std.testing.expect(kb0 != encodeKey(.beers, "moon", .{ .render_seed = 7 }));
    try std.testing.expectEqual(kb0, encodeKey(.beers, "moon", .{ .render_seed = beers.instructions.len }));
    try std.testing.expect(k != encodeKey(.krea2, "mood", base));
    try std.testing.expect(k != encodeKey(.krea2, "moon", .{ .prompt_syntax = .a1111 }));
    try std.testing.expect(k != encodeKey(.krea2, "moon", .{ .prompt_type = .negative }));
    const px_a = [_]f32{ 0.1, 0.2, 0.3 };
    const px_b = [_]f32{ 0.1, 0.2, 0.4 };
    const ka = encodeKey(.krea2, "moon", .{ .mf_ref_images = &.{.{ .rgb = &px_a, .width = 1, .height = 1 }} });
    const kb = encodeKey(.krea2, "moon", .{ .mf_ref_images = &.{.{ .rgb = &px_b, .width = 1, .height = 1 }} });
    try std.testing.expect(ka != k);
    try std.testing.expect(ka != kb);
}

pub const PromptType = enum { positive, negative };

/// Which prompt dialect to parse. The two are NOT variations on a theme: see
/// `core/prompt_a1111.zig` for the five things that differ.
pub const PromptSyntax = enum {
    /// ComfyUI: `(x:w)` replaces the weight, `[x]` is literal text, `BREAK` is a word,
    /// and weights interpolate away from the empty prompt's hidden states.
    comfy,
    /// AUTOMATIC1111: `(x:w)` multiplies, `[x]` de-emphasizes, `BREAK` splits a chunk, a
    /// chunk boundary backtracks to the last comma, weights multiply the hidden states,
    /// and `[a:b:when]` / `[a|b]` schedule the prompt across steps.
    a1111,
};

/// How A1111 applies an attention weight to the hidden states
/// (`modules/sd_emphasis.py`). Ignored under `.comfy`, which has exactly one form.
pub const Emphasis = enum {
    /// `EmphasisOriginal`: multiply, then one global rescale restoring the chunk mean.
    original,
    /// `EmphasisOriginalNoNorm`: multiply only. Upstream documents this as working
    /// better for SDXL, and it is the form that leaves unweighted tokens untouched.
    no_norm,
    /// `EmphasisIgnore`: parse the syntax and strip it, but weight everything 1.0,
    /// useful for isolating how much of a difference the weighting itself makes.
    ignore,
};

/// Which ecosystem's sampling conventions to reproduce, a separate axis from
/// `PromptSyntax`, which is about the prompt *text*.
///
/// Three independent conventions, each a documented A1111 option whose default
/// disagrees with ComfyUI's behaviour, and this engine hardwired ComfyUI's choice for
/// all three. Reproducing an A1111 render needs all of them; getting one wrong is enough
/// to make the image a different image:
///
///     randn_source          A1111 GPU (NVIDIA Philox)  vs ComfyUI CPU MT19937,
///                           worth an unrelated image
///     sgm_noise_multiplier  A1111 False (x*sigma0)     vs ComfyUI x*sqrt(1+sigma0^2),
///                           worth ~9 dB
///     enable_quantization   A1111 False (fractional)   vs ComfyUI nearest trained
///                           index, worth ~25 dB
///
/// The first is categorically worse than the other two: they perturb a trajectory, it
/// replaces the starting point. Upstream's own note on the option is "changes seeds
/// drastically". The second and third are measured in `sampler.sdScaleInitialNoise` and
/// `sampler.sdModelTimestep`, whose doc comments already name diffusers as the other side
/// of the same disagreement, A1111 happens to sit on diffusers' side of both.
pub const Compat = enum {
    /// ComfyUI's conventions, which every render here used before this was selectable.
    comfy,
    /// AUTOMATIC1111's defaults. Not "A1111" in general: each of the three is a
    /// user-visible setting there, so an A1111 user who changed one needs the matching
    /// override below.
    a1111,
};

/// `Compat` resolved into the three switches the sampling code reads, after any
/// per-knob override. Built by `Options.compatConfig`.
pub const CompatConfig = struct {
    /// Which generator the initial latent, and every Brownian-tree node, draws from.
    noise_src: noise_mod.Source = .torch_cpu,
    /// `x*sqrt(1+σ₀²)` when true (ComfyUI / the official SGM implementation), a bare
    /// `x*σ₀` when false (A1111's default).
    sgm_noise_multiplier: bool = true,
    /// Snap the UNet's timestep to the nearest *trained* index (ComfyUI) rather than
    /// passing the fractional one (A1111's `enable_quantization = False`).
    quantize_timestep: bool = true,

    pub fn of(compat: Compat) CompatConfig {
        return switch (compat) {
            .comfy => .{},
            .a1111 => .{
                .noise_src = .nv_philox,
                .sgm_noise_multiplier = false,
                .quantize_timestep = false,
            },
        };
    }
};

/// Per-call knobs for `Session.decode`, mirroring the `Options` fields the VAE
/// stage reads.
pub const DecodeOptions = struct {
    vae_decode: VaeDecode = .auto,
    vae_act: ?Act = null,
    cancel: ?*std.atomic.Value(bool) = null,
    reclaim: ?Reclaim = null,
};

/// The flow-matching sigma schedule for `steps` steps (length `steps + 1`,
/// ending at 0). Re-exported here so a caller driving its own sampling loop over
/// `Session.predict` gets the same schedule `generate` uses without reaching into
/// `sampler`. Caller frees.
pub fn schedule(gpa: std.mem.Allocator, steps: usize, shift: f32) ![]f32 {
    return sampler.simpleSchedule(gpa, steps, shift);
}

// --- Tiled VAE decode adapters (see models/vae_tiled.zig) ------------------
// Each decodes a planar [16][th][tw] sub-latent to planar [3][8*th][8*tw]
// pixels on its backend; `vae_tiled.decode` drives the tiling and feather-blends
// the seams so decode VRAM stays bounded regardless of image size.

const CudaTile = struct {
    vae: *const wan_vae.Decoder,
    be: *cuda.Backend,
    cancel: ?*std.atomic.Value(bool) = null,
    act: Act,
    fn call(self: CudaTile, gpa: std.mem.Allocator, io: std.Io, sub: []const f32, th: usize, tw: usize) anyerror![]f32 {
        _ = io;
        return sd_vae_cuda.decodeWan(self.vae, self.be, gpa, sub, th, tw, self.cancel, self.act);
    }
};

const VkTile = struct {
    vae: *const wan_vae.Decoder,
    gc: *gpu_mod.Context,
    cancel: ?*std.atomic.Value(bool) = null,
    act: Act,
    fn call(self: VkTile, gpa: std.mem.Allocator, io: std.Io, sub: []const f32, th: usize, tw: usize) anyerror![]f32 {
        _ = io;
        return sd_vae_gpu.decodeWan(self.vae, self.gc, gpa, sub, th, tw, self.cancel, self.act);
    }
};

const CpuTile = struct {
    /// Repacked for this decode, so a tiled decode does not decode every
    /// checkpoint-order conv once per tile.
    rep: *wan_vae.Decoder.Repacked,
    cancel: ?*std.atomic.Value(bool) = null,
    fn deinit(self: CpuTile, gpa: std.mem.Allocator) void {
        self.rep.deinit(gpa);
    }
    fn call(self: CpuTile, gpa: std.mem.Allocator, io: std.Io, sub: []const f32, th: usize, tw: usize) anyerror![]f32 {
        return self.rep.dec.decode(io, gpa, sub, th, tw, self.cancel);
    }
};

/// The SD family's three tile adapters. Same contract as the krea2 ones above,
/// planar `[c][th][tw]` sub-latent in, planar `[3][8*th][8*tw]` pixels out, with
/// the channel-last transposition the SD decoders want folded in on either side,
/// so `vae_tiled` and `Session.decode` stay planar-only.
///
/// The transposition is the layout trap that produced a periodic streak
/// pattern when the UNet landed: it moves every value's position
/// and none of its magnitude, so getting it wrong is invisible to any norm check.
/// It lives here, once, for exactly that reason.
fn sdTile(
    gpa: std.mem.Allocator,
    sub: []const f32,
    th: usize,
    tw: usize,
    ctx: anytype,
    comptime inner: fn (@TypeOf(ctx), std.mem.Allocator, []const f32, usize, usize) anyerror![]f32,
) anyerror![]f32 {
    const n = th * tw;
    // DERIVED, not `sd_vae.latent_channels`. That constant is 4, and the same
    // decoder body also runs Z-Image's 16-channel Flux latent. Hardcoding it
    // transposed only the first quarter of the latent and left the rest reading
    // whatever followed, which rendered as a band of colour noise across the top of
    // an otherwise flat grey image, with the assert below compiled out in ReleaseFast.
    // `vae_tiled.decode` already derives its channel count the same way.
    std.debug.assert(n != 0 and sub.len % n == 0);
    const c = sub.len / n;
    const z = try gpa.alloc(f32, sub.len);
    defer gpa.free(z);
    for (0..n) |px| {
        for (0..c) |ch| z[px * c + ch] = sub[ch * n + px];
    }
    const rows = try inner(ctx, gpa, z, th, tw); // channel-last [ph*pw][3]
    defer gpa.free(rows);
    const pn = n * sd_vae.spatial_scale * sd_vae.spatial_scale;
    std.debug.assert(rows.len == pn * 3);
    const planar = try gpa.alloc(f32, rows.len);
    errdefer gpa.free(planar);
    for (0..pn) |px| {
        for (0..3) |ch| planar[ch * pn + px] = rows[px * 3 + ch];
    }
    return planar;
}

const SdCudaTile = struct {
    vae: *const sd_vae.Decoder,
    be: *cuda.Backend,
    cancel: ?*std.atomic.Value(bool) = null,
    act: ?Act = null,
    fn inner(self: SdCudaTile, gpa: std.mem.Allocator, z: []const f32, th: usize, tw: usize) anyerror![]f32 {
        return sd_vae_cuda.decode(self.vae, self.be, gpa, z, th, tw, self.cancel, self.act);
    }
    fn call(self: SdCudaTile, gpa: std.mem.Allocator, io: std.Io, sub: []const f32, th: usize, tw: usize) anyerror![]f32 {
        _ = io;
        return sdTile(gpa, sub, th, tw, self, inner);
    }
};

const SdVkTile = struct {
    vae: *const sd_vae.Decoder,
    gc: *gpu_mod.Context,
    cancel: ?*std.atomic.Value(bool) = null,
    act: ?Act = null,
    fn inner(self: SdVkTile, gpa: std.mem.Allocator, z: []const f32, th: usize, tw: usize) anyerror![]f32 {
        return sd_vae_gpu.decode(self.vae, self.gc, gpa, z, th, tw, self.cancel, self.act);
    }
    fn call(self: SdVkTile, gpa: std.mem.Allocator, io: std.Io, sub: []const f32, th: usize, tw: usize) anyerror![]f32 {
        _ = io;
        return sdTile(gpa, sub, th, tw, self, inner);
    }
};

const SdCpuTile = struct {
    /// Repacked for this decode, so a tiled decode does not decode every
    /// checkpoint-order conv once per tile.
    rep: *sd_vae.Decoder.Repacked,
    io: std.Io,
    cancel: ?*std.atomic.Value(bool) = null,
    fn deinit(self: SdCpuTile, gpa: std.mem.Allocator) void {
        self.rep.deinit(gpa);
    }
    fn inner(self: SdCpuTile, gpa: std.mem.Allocator, z: []const f32, th: usize, tw: usize) anyerror![]f32 {
        // The CPU decoder takes no cancel token (unlike wan_vae's), so a stop
        // lands at the next tile boundary rather than mid-tile.
        if (self.cancel) |c| if (c.load(.acquire)) return error.Canceled;
        return self.rep.dec.decode(self.io, gpa, z, th, tw);
    }
    fn call(self: SdCpuTile, gpa: std.mem.Allocator, io: std.Io, sub: []const f32, th: usize, tw: usize) anyerror![]f32 {
        _ = io;
        return sdTile(gpa, sub, th, tw, self, inner);
    }
};

/// The family-specific half of the VAE-decode ladder (`Session.decodePlanar`):
/// the per-backend tile context, the peak-VRAM estimate, and the tile geometry.
/// A whole-image decode is just a single tile covering the whole latent, so these
/// three contexts are all the ladder needs to be written once for both families.
const KreaVae = struct {
    vae: *wan_vae.Decoder,
    act: Act = .f32,
    /// ~1 MP tiles: 128² latent at 8x, 64² at Qwen-Image 2.1's 16x.
    fn tiling(self: KreaVae) vae_tiled.Params {
        const s = self.vae.scale();
        return if (s == 8) .{} else .{ .scale = s, .tile = 1024 / s, .overlap = 128 / s };
    }
    /// `scores_resident` means "the Vulkan arm", the only backend that
    /// materializes a band of the scores plane.
    fn estimate(self: KreaVae, zh: usize, zw: usize, scores_resident: bool) u64 {
        return self.vae.estimatePeakBytes(zh, zw, scores_resident, self.act != .f32);
    }
    fn cudaCtx(self: KreaVae, be: *cuda.Backend, cancel: ?*std.atomic.Value(bool)) CudaTile {
        return .{ .vae = self.vae, .be = be, .cancel = cancel, .act = self.act };
    }
    /// A repack, where the device needs one, is permanent: Vulkan keys weights on host
    /// addresses.
    fn vkCtx(self: KreaVae, gpa: std.mem.Allocator, gc: *gpu_mod.Context, cancel: ?*std.atomic.Value(bool)) !VkTile {
        if (conv_gpu.needsRepack(gc)) try self.vae.repackConvs(gpa);
        return .{ .vae = self.vae, .gc = gc, .cancel = cancel, .act = self.act };
    }
    fn cpuCtx(self: KreaVae, gpa: std.mem.Allocator, io: std.Io, cancel: ?*std.atomic.Value(bool)) !CpuTile {
        _ = io;
        return .{ .rep = try self.vae.repacked(gpa), .cancel = cancel };
    }
};

const SdVae = struct {
    vae: *sd_vae.Decoder,
    /// The chain's element type, null for the architecture's (`Options.vae_act`).
    act: ?Act = null,
    /// HALF krea2's tile, and that is the whole point of tiling here. The SD
    /// decoder's widest activation is 256 channels at FULL image resolution, so a
    /// 128² latent tile (1024² pixels) still needs 3 x 1 GiB, barely under a
    /// 1024x1536 whole-image decode, i.e. a tiling that saves nothing. 64² latent
    /// (512² pixels) costs 3 x 256 MiB and is also what ComfyUI's tiled SD decode
    /// defaults to; overlap 8 keeps its 25% seam ratio.
    fn tiling(_: SdVae) vae_tiled.Params {
        return .{ .tile = 64, .overlap = 8 };
    }
    /// `scores_resident` means "the Vulkan arm", the only backend that
    /// materializes a band of the scores plane.
    fn estimate(self: SdVae, zh: usize, zw: usize, scores_resident: bool) u64 {
        const act16 = if (self.act) |a| a != .f32 else self.vae.cfg.act_f16;
        return self.vae.estimatePeakBytes(zh, zw, scores_resident, act16);
    }
    fn cudaCtx(self: SdVae, be: *cuda.Backend, cancel: ?*std.atomic.Value(bool)) SdCudaTile {
        return .{ .vae = self.vae, .be = be, .cancel = cancel, .act = self.act };
    }
    /// A repack, where the device needs one, is permanent: Vulkan keys weights on host
    /// addresses.
    fn vkCtx(self: SdVae, gpa: std.mem.Allocator, gc: *gpu_mod.Context, cancel: ?*std.atomic.Value(bool)) !SdVkTile {
        if (conv_gpu.needsRepack(gc)) try self.vae.repackConvs(gpa);
        return .{ .vae = self.vae, .gc = gc, .cancel = cancel, .act = self.act };
    }
    fn cpuCtx(self: SdVae, gpa: std.mem.Allocator, io: std.Io, cancel: ?*std.atomic.Value(bool)) !SdCpuTile {
        return .{ .rep = try self.vae.repacked(gpa), .io = io, .cancel = cancel };
    }
};

/// Bytes of the whole-image mid-block attention scores plane (seq = zh*zw, one
/// head; `elem` = 2 for f16 GPU scores, 4 for f32 CPU). This term grows
/// quadratically with image area and is what forces tiling on large images.
fn attnPlaneBytes(zh: usize, zw: usize, elem: u64) u64 {
    const seq: u64 = @as(u64, zh) * @as(u64, zw);
    return seq * seq * elem;
}

/// VAE-decode OOM recovery: bytes to free on the first retry round. The decode's
/// exact deficit is unknown, so we free this much, retry, and double each round
/// (see `max_reclaim_rounds`), small enough to keep resident weights we didn't
/// need to drop, large enough that a multi-GB deficit converges in a few retries
/// (each retry re-runs the decode, so we don't want hundreds of tiny steps).
const reclaim_chunk: u64 = 1 << 30; // 1 GiB

/// Cap on VAE-decode reclaim retries before giving up on the whole-image decode
/// and dropping to tiling. With `reclaim_chunk` doubling each round this frees up
/// to ~1 TiB, far past any card, it's a stall backstop, not a real bound.
const max_reclaim_rounds: usize = 16;

/// What the decode ladder frees between attempts, over either backend: this
/// backend's own cache first (the denoiser, dead for the rest of the image), then
/// the peer. What the peer gives is credited to this image's budget: the cap that
/// refuses a decode's activation is our own `budget_override`, so physical room
/// the peer makes is unusable until that moves, and a ladder that kept asking for
/// room drained a 31B to the host across five rounds without one attempt fitting.
/// The peer is asked for at most `peer_cap` across one decode: an attempt that
/// still fails after the peer gave the estimate over again is one the estimate is
/// wrong about, and the next step is a tile, not more of the peer.
const DecodeReclaim = struct {
    reclaim: ?Reclaim,
    peer_cap: u64,
    peer_total: u64 = 0,

    fn init(reclaim: ?Reclaim, est: u64) DecodeReclaim {
        return .{ .reclaim = reclaim, .peer_cap = est *| 2 };
    }

    /// Free about `want` bytes for `why`; what was freed, 0 when nothing is left
    /// this decode may take. `be` is the CUDA backend or the Vulkan context.
    fn free(self: *DecodeReclaim, be: anytype, w: ?*std.Io.Writer, io: std.Io, want: u64, why: []const u8) !u64 {
        const binds = @hasDecl(@TypeOf(be.*), "bindThread");
        const t0 = std.Io.Clock.real.now(io).nanoseconds;
        if (binds) be.bindThread();
        const from_self = be.evictToFree(want);
        var from_peer: u64 = 0;
        var capped = false;
        if (from_self < want) if (self.reclaim) |r| {
            const ask = @min(want - from_self, self.peer_cap -| self.peer_total);
            capped = ask < want - from_self;
            if (ask > 0) {
                from_peer = r.call(r.ctx, ask);
                if (binds) be.bindThread(); // the peer's rung binds its own context
                self.peer_total += from_peer;
                if (be.budget_override != 0) be.budget_override += from_peer;
            }
        };
        const ms = @as(f64, @floatFromInt(std.Io.Clock.real.now(io).nanoseconds - t0)) / 1e6;
        try note(w, "vae decode: freed {d}MB (own {d}MB + llm {d}MB) of {d}MB wanted {s} in {d:.0}ms{s}\n", .{
            (from_self + from_peer) >> 20, from_self >> 20, from_peer >> 20, want >> 20, why, ms,
            if (capped) " (the peer has given this decode its cap)" else "",
        });
        return from_self + from_peer;
    }
};

test "DecodeReclaim: the peer's bytes raise the budget, own eviction asks it nothing, and the cap holds" {
    const Mock = struct {
        budget_override: u64,
        evictable: u64,
        fn evictToFree(self: *@This(), want: u64) u64 {
            const got = @min(want, self.evictable);
            self.evictable -= got;
            return got;
        }
    };
    const Peer = struct {
        asked: u64 = 0,
        calls: u32 = 0,
        fn call(ctx: *anyopaque, needed: u64) u64 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.asked += needed;
            self.calls += 1;
            return needed; // yields exactly what it is asked
        }
    };
    const io = std.testing.io;
    var peer: Peer = .{};
    var be: Mock = .{ .budget_override = 8000 << 20, .evictable = 1000 << 20 };
    var rec = DecodeReclaim.init(.{ .ctx = &peer, .call = Peer.call }, 4000 << 20);
    // Own cache covers a small want: nothing asked of the peer, budget untouched.
    try std.testing.expectEqual(@as(u64, 500 << 20), try rec.free(&be, null, io, 500 << 20, "t"));
    try std.testing.expectEqual(@as(u32, 0), peer.calls);
    try std.testing.expectEqual(@as(u64, 8000 << 20), be.budget_override);
    // Past the cache, the peer makes up the rest and the budget grows by that part only.
    try std.testing.expectEqual(@as(u64, 3000 << 20), try rec.free(&be, null, io, 3000 << 20, "t"));
    try std.testing.expectEqual(@as(u64, 2500 << 20), peer.asked);
    try std.testing.expectEqual(@as(u64, 10500 << 20), be.budget_override);
    // The cap is twice the estimate across the decode: 8000 total, 2500 given, so a
    // 9000 ask gets 5500 and no more, however many rounds follow.
    try std.testing.expectEqual(@as(u64, 5500 << 20), try rec.free(&be, null, io, 9000 << 20, "t"));
    try std.testing.expectEqual(@as(u64, 0), try rec.free(&be, null, io, 1 << 30, "t"));
    try std.testing.expectEqual(@as(u64, 8000 << 20), peer.asked);
    try std.testing.expectEqual(@as(u64, 16000 << 20), be.budget_override);
    // No budget (the CLI's auto): nothing to credit, the peer still answers.
    var auto: Mock = .{ .budget_override = 0, .evictable = 0 };
    var rec2 = DecodeReclaim.init(.{ .ctx = &peer, .call = Peer.call }, 1 << 30);
    try std.testing.expectEqual(@as(u64, 1 << 20), try rec2.free(&auto, null, io, 1 << 20, "t"));
    try std.testing.expectEqual(@as(u64, 0), auto.budget_override);
}

/// The GPU tiling to retry once nothing more can be freed: half the side, half of
/// that overlapping, since a small tile sees little context near its edges
/// (Qwen-Image 2.1 at 32² tiles: an overlap of 8 left 0.5% of pixels over 8 levels
/// off along the seams, 16 left 0.15%). Its 1 MP tile alone needs 4.4 GB, so
/// without this a resident chat model sends it to the CPU. Null below `min_tile_px`.
fn smallerTiles(p: vae_tiled.Params) ?vae_tiled.Params {
    const tile = p.tile / 2;
    if (tile * p.scale < min_tile_px) return null;
    return .{ .scale = p.scale, .tile = tile, .overlap = tile / 2 };
}
const min_tile_px = 256;

test "smallerTiles halves to a 256-pixel side, half of each tile overlapping" {
    const q = smallerTiles(.{ .scale = 16, .tile = 64, .overlap = 8 }).?;
    try std.testing.expectEqual(vae_tiled.Params{ .scale = 16, .tile = 32, .overlap = 16 }, q);
    const q2 = smallerTiles(q).?;
    try std.testing.expectEqual(@as(usize, 16), q2.tile);
    try std.testing.expect(smallerTiles(q2) == null);
    // An 8x decoder's default 128 steps twice, to 32 (256 pixels).
    try std.testing.expectEqual(@as(usize, 32), smallerTiles(smallerTiles(.{}).?).?.tile);
    try std.testing.expect(smallerTiles(smallerTiles(smallerTiles(.{}).?).?) == null);
}

/// Whether a GPU VAE-decode error is one we recover from by freeing VRAM and/or
/// stepping down the fallback ladder (whole-image -> reclaim+retry -> GPU tiling ->
/// CPU tiling), rather than failing the whole image. VRAM exhaustion surfaces as
/// `DeviceOutOfMemory`, but the cuBLASLt / cuDNN libraries report an
/// out-of-workspace as `CublasLtError` / `CudnnError`, and the hand-PTX path can
/// surface a post-OOM stream fault as `CudaError`. All of those must be recognized
/// here, or the decode hard-fails on the `else => return err` arm even though a CPU
/// tiled decode would have succeeded. `error.Canceled` and any structural error
/// propagate (we never want to mask those behind a silent CPU fallback).
fn recoverableDecodeErr(err: anyerror) bool {
    return switch (err) {
        error.DeviceOutOfMemory,
        error.OutOfMemory,
        error.CudaError,
        error.CublasLtError,
        error.CudnnError,
        error.GpuDecodeNonFinite,
        => true,
        else => false,
    };
}

/// A device decode's pixels, or `GpuDecodeNonFinite`: an overflow renders solid
/// white with no error, since `planarF32ToRgb8` clamps.
fn finiteDecode(gpa: std.mem.Allocator, r: anyerror![]f32) anyerror![]f32 {
    const p = try r;
    for (p) |v| if (!std.math.isFinite(v)) {
        gpa.free(p);
        return error.GpuDecodeNonFinite;
    };
    return p;
}

/// One image's denoiser: everything a DiT forward needs that is built once per
/// image rather than once per step, the text fusion, rope table and timestep
/// vectors uploaded to the device, the activation workspace, and (when CFG is on)
/// the second conditioning's session plus a scratch velocity.
///
/// This exists because `predict` cannot be a free function on the GPU backends
/// without rebuilding all of that per step, which would be both slow and a
/// behaviour change. A caller running a normal sampling loop makes one of these
/// and calls `predict` per step, exactly as `generate` does; a caller that wants a
/// single forward (level-2 style: one latent, one sigma, one conditioning) can use
/// `Session.predict`, which wraps init/predict/deinit.
///
/// Borrows its conditionings, they must outlive the `Denoiser`. Bound to one
/// resolution. `sigmas` is a cache, not a constraint: the Vulkan session
/// precomputes a timestep vector per entry, and `predict` at a sigma that is not
/// in the list recomputes one on the fly (correct, just slower), so pass the
/// schedule you intend to sample with, and an off-schedule probe still works.
/// One conditioning entry's device state for the SD family, per branch.
///
/// `adm` is SDXL's `y` vector, built here rather than in `encode` because it carries the
/// image SIZE, a property of this denoiser's resolution, not of the prompt. It is
/// per-entry because it embeds that entry's pooled CLIP-G vector, which a scheduled
/// prompt changes along with everything else.
pub const SdBranch = struct {
    cu: ?sd_unet_cuda.Session = null,
    vk: ?sd_unet_gpu.Session = null,
    adm: ?[]f32 = null,
};

/// Anima's trunk is on the host. The arm's `supported` already logged which linear and
/// dtype it could not run, so this only says what that means.
fn warnAnimaCpu() void {
    std.log.warn("Anima: this device cannot run the trunk's GEMMs; it runs on the " ++
        "CPU. Expect CPU sampling speed.", .{});
}

/// The prompt layout for one SenseNova conditioning: plain causal when there are
/// no reference pictures, block-causal with spliced image blocks when there are.
fn senseNovaLayout(
    gpa: std.mem.Allocator,
    model: *const sensenova.Model,
    ids: []const u32,
    refs: []const sensenova.RefImage,
    negative: bool,
) !sensenova.PromptLayout {
    if (refs.len == 0) return sensenova.plainLayout(gpa, ids);
    const grids = try gpa.alloc([2]usize, refs.len);
    defer gpa.free(grids);
    for (refs, grids) |r, *g| g.* = r.grid(model.cfg);
    return sensenova.editLayout(gpa, ids, grids, negative);
}

/// A `Cond` read back as the prefix KV cache `encode` put in it. The shape is not
/// stored on the `Cond`, because it is fully determined by the model's own
/// configuration and the token count.
fn senseNovaPrefix(model: *const sensenova.Model, cond: Cond) sensenova.Prefix {
    const kv_dim = model.cfg.kvDim();
    std.debug.assert(cond.data.len == model.cfg.n_layers * 2 * cond.seq * kv_dim);
    return .{
        .kv = cond.data,
        .seq = cond.seq,
        .kv_dim = kv_dim,
        .n_layers = model.cfg.n_layers,
        .time = cond.gen_pos orelse @intCast(cond.seq),
    };
}

/// One image's denoiser. `predict` cannot be a free function on the GPU backends: text
/// fusion, rope tables, timestep vectors and the activation workspace are built once per
/// image. Bound to one resolution; it borrows its conditionings, which must outlive it.
/// `Session.predict` is the one-shot form.
pub const Denoiser = struct {
    sess: *Session,
    lat_h: usize,
    lat_w: usize,
    /// 1.0 = no classifier-free guidance (single forward per step).
    cfg: f32,
    cond_pos: Cond,
    cond_neg: ?Cond,
    /// Velocity scratch for the negative pass; allocated only under CFG.
    v_neg: ?[]f32 = null,

    vk_pos: ?dit_gpu.Session = null,
    vk_neg: ?dit_gpu.Session = null,
    vk_ws: ?dit_gpu.Workspace = null,
    cu_pos: ?dit_cuda.Session = null,
    cu_neg: ?dit_cuda.Session = null,
    cu_ws: ?dit_cuda.Workspace = null,
    /// The negative session's lane when the two run in lockstep (`cfg_lanes`); null
    /// runs them one after the other.
    vk_lane: ?dit_gpu.Workspace = null,
    cu_lane: ?dit_cuda.Workspace = null,
    /// SD1.5's per-resolution UNet scratch, for the same reason the GPU sessions
    /// above exist: sized once per image rather than once per step.
    sd_ws: ?sd_unet.Workspace = null,
    /// The SD family's per-conditioning device state, one array element per distinct
    /// scheduled prompt (`Cond.entryCount`). Length 1 for every static prompt.
    ///
    /// One session per (entry, branch) rather than one per branch: a session carries that
    /// conditioning's context on the device plus its folded per-forward ResBlock biases,
    /// so a prompt that changes mid-render needs a session per variant. They are built
    /// eagerly in `denoiser`, deduplication at encode time keeps the count at the number
    /// of distinct prompt *texts* (2 for an `[a|b]`), not the number of steps.
    sd_pos: []SdBranch = &.{},
    sd_neg: []SdBranch = &.{},
    /// Shared across every entry and both branches, sized for the widest conditioning.
    sd_vk_ws: ?sd_unet_gpu.Workspace = null,
    sd_cu_ws: ?sd_unet_cuda.Workspace = null,
    /// The negative branch's lane when the two run in lockstep (`cfg_lanes`), with
    /// its own channel-last output; null runs them one after the other.
    sd_vk_lane: ?sd_unet_gpu.Workspace = null,
    sd_cu_lane: ?sd_unet_cuda.Workspace = null,
    sd_eps_neg: ?[]f32 = null,
    /// Input scratch for SD's `x / sqrt(sigma^2 + 1)` pre-scaling, which krea2 has
    /// no analogue of. Channel-last, since it is what the UNet reads.
    sd_scaled: ?[]f32 = null,
    /// Channel-last scratch for the UNet's output, transposed back to the sampler's
    /// planar layout by `channelLastToPlanar`.
    sd_eps: ?[]f32 = null,

    /// Z-Image's caption half, `cap_embedder` + pad + both `context_refiner`
    /// blocks, one per branch.
    ///
    /// Cached because it is genuinely constant across steps, and that is a
    /// property of the architecture rather than an optimization guess: the
    /// `context_refiner` blocks are built with `modulation=False`, so the text half
    /// never sees the timestep. Recomputing it per step would add two full attention
    /// blocks over the caption to every step for an identical result.
    /// Mage-Flow's reference latents (the edit path), borrowed from the caller
    /// and shared by both CFG branches: ComfyUI puts the same references on the
    /// negative conditioning too, so only the instruction differs between them.
    /// Empty for text-to-image.
    mf_refs: []const mageflow.Ref = &.{},
    zi_cap_pos: ?[]f32 = null,
    zi_cap_neg: ?[]f32 = null,
    /// Fibo 2.0's per-conditioning half (gist tokens, the injection blocks' K and V),
    /// one per branch: it depends on the text alone.
    /// Fibo 1.5's context and per-block encoder states, one per branch.
    fb15_pos: ?fibo_text.Context = null,
    fb15_neg: ?fibo_text.Context = null,
    fb15_text: [2]usize = .{ 0, 0 },
    fb15_cu: ?fibo_cuda.Session = null,
    fb15_cu_neg: ?fibo_cuda.Session = null,
    fb15_cu_ws: ?fibo_cuda.Workspace = null,
    fb15_vk: ?fibo_gpu.Session = null,
    fb15_vk_neg: ?fibo_gpu.Session = null,
    fb15_vk_ws: ?fibo_gpu.Workspace = null,
    /// The negative session's lane when the two run in lockstep (`cfg_lanes`).
    fb15_cu_lane: ?fibo_cuda.Workspace = null,
    fb15_vk_lane: ?fibo_gpu.Workspace = null,
    fb_pre: ?fibo2.Prefix = null,
    fb_pre_neg: ?fibo2.Prefix = null,
    /// MiniMax-H3-Image's per-render state.
    h3i: ?H3Image = null,
    /// Fibo 2.0's device sessions, which hold the same prefix on the device.
    fb_cu: ?fibo2_cuda.Session = null,
    fb_cu_neg: ?fibo2_cuda.Session = null,
    fb_cu_ws: ?fibo2_cuda.Workspace = null,
    fb_vk: ?fibo2_gpu.Session = null,
    fb_vk_neg: ?fibo2_gpu.Session = null,
    fb_vk_ws: ?fibo2_gpu.Workspace = null,
    /// The negative session's lane when the two run in lockstep (`cfg_lanes`).
    fb_cu_lane: ?fibo2_cuda.Workspace = null,
    fb_vk_lane: ?fibo2_gpu.Workspace = null,
    /// Padded caption length, i.e. how many rows of the joint sequence the text half
    /// occupies. The image half starts here.
    zi_cap_padded: usize = 0,
    /// Z-Image's Vulkan state, when the device can run its GEMMs. Null (with the CUDA
    /// state below null too) means the trunk runs on the CPU.
    zi_vk: ?zimage_gpu.Session = null,
    zi_vk_neg: ?zimage_gpu.Session = null,
    zi_vk_ws: ?zimage_gpu.Workspace = null,
    /// The negative session's lane when Z-Image's or Anima's two forwards run in
    /// lockstep (`cfg_lanes`); null runs them one after the other.
    zi_vk_lane: ?zimage_gpu.Workspace = null,
    zi_cu_lane: ?zimage_cuda.Workspace = null,
    an_vk_lane: ?anima_gpu.Workspace = null,
    an_cu_lane: ?anima_cuda.Workspace = null,
    /// Mage-Flow's device state, when the backend can run its GEMMs. Null means
    /// the trunk runs on the CPU.
    mf_cu: ?mageflow_cuda.Session = null,
    mf_cu_neg: ?mageflow_cuda.Session = null,
    mf_cu_ws: ?mageflow_cuda.Workspace = null,
    mf_vk: ?mageflow_gpu.Session = null,
    mf_vk_neg: ?mageflow_gpu.Session = null,
    mf_vk_ws: ?mageflow_gpu.Workspace = null,
    /// The negative session's lane when the two run in lockstep (`cfg_lanes`).
    mf_cu_lane: ?mageflow_cuda.Workspace = null,
    mf_vk_lane: ?mageflow_gpu.Workspace = null,
    /// The weight bytes the largest block of a lockstep forward reads (`lockstepBlock`),
    /// set by `Session.cfgLockstep`.
    lane_block: u64 = 0,
    qi_cu: ?qwen_image21_cuda.Session = null,
    qi_cu_neg: ?qwen_image21_cuda.Session = null,
    qi_cu_ws: ?qwen_image21_cuda.Workspace = null,
    qi_vk: ?qwen_image21_gpu.Session = null,
    qi_vk_neg: ?qwen_image21_gpu.Session = null,
    qi_vk_ws: ?qwen_image21_gpu.Workspace = null,
    /// The negative session's lane when the two run in lockstep (`cfg_lanes`).
    qi_cu_lane: ?qwen_image21_cuda.Workspace = null,
    qi_vk_lane: ?qwen_image21_gpu.Workspace = null,
    mi_cu: ?moss_image_cuda.Session = null,
    mi_cu_neg: ?moss_image_cuda.Session = null,
    mi_cu_ws: ?moss_image_cuda.Workspace = null,
    mi_vk: ?moss_image_gpu.Session = null,
    mi_vk_neg: ?moss_image_gpu.Session = null,
    mi_vk_ws: ?moss_image_gpu.Workspace = null,
    zi_cu: ?zimage_cuda.Session = null,
    zi_cu_neg: ?zimage_cuda.Session = null,
    zi_cu_ws: ?zimage_cuda.Workspace = null,
    /// Anima's device state, when the backend can run its GEMMs. Null means the trunk
    /// runs on the CPU.
    an_vk: ?anima_gpu.Session = null,
    an_vk_neg: ?anima_gpu.Session = null,
    an_vk_ws: ?anima_gpu.Workspace = null,
    an_cu: ?anima_cuda.Session = null,
    an_cu_neg: ?anima_cuda.Session = null,
    an_cu_ws: ?anima_cuda.Workspace = null,
    /// The folded modulation schedule both Anima device sessions borrow.
    an_mods: ?[]f32 = null,
    /// SenseNova's device state. One session per branch, because a session holds
    /// that branch's prefix KV cache on the device.
    sn_cu: ?sensenova_cuda.Session = null,
    sn_cu_neg: ?sensenova_cuda.Session = null,
    sn_cu_ws: ?sensenova_cuda.Workspace = null,
    sn_vk: ?sensenova_gpu.Session = null,
    sn_vk_neg: ?sensenova_gpu.Session = null,
    sn_vk_ws: ?sensenova_gpu.Workspace = null,
    /// Beers' conditioning per branch at this resolution: the prefix caches on the CPU,
    /// or the device sessions and their shared workspace.
    bz_pos: ?beers.Cond = null,
    bz_neg: ?beers.Cond = null,
    bz_cu: ?beers_cuda.Session = null,
    bz_cu_neg: ?beers_cuda.Session = null,
    bz_cu_ws: ?beers_cuda.Workspace = null,
    bz_vk: ?beers_gpu.Session = null,
    bz_vk_neg: ?beers_gpu.Session = null,
    bz_vk_ws: ?beers_gpu.Workspace = null,
    /// The schedule, owned: a LoRA rebuild needs it after the caller's copy is gone.
    sigmas: []f32 = &.{},
    /// The LoRA strengths everything above was built at. Each family caches the
    /// parts of its forward that are constant across steps (krea2's text tokens and
    /// timestep vectors, Z-Image's caption half, SenseNova's prefix KV), all through
    /// LoRA-patched linears, so a scheduled LoRA rebuilds them when this changes.
    lora_built: [lora_mod.max_files]f32 = @splat(0),

    pub fn deinit(self: *Denoiser, gpa: std.mem.Allocator) void {
        if (self.sess.denoiserLora()) |st| st.level = null;
        if (self.h3i) |*x| x.deinit(self.sess, gpa);
        if (self.bz_pos) |*c| c.deinit(gpa);
        if (self.bz_neg) |*c| c.deinit(gpa);
        inline for (.{ "bz_cu", "bz_cu_neg" }) |f| if (@field(self, f)) |*x| x.deinit(gpa, self.sess.cu_be.?);
        inline for (.{ "bz_vk", "bz_vk_neg" }) |f| if (@field(self, f)) |*x| x.deinit(gpa, self.sess.gpu_ctx.?);
        if (self.bz_cu_ws) |*x| x.deinit(self.sess.cu_be.?);
        if (self.bz_vk_ws) |*x| x.deinit(self.sess.gpu_ctx.?);
        gpa.free(self.sigmas);
        if (self.v_neg) |b| gpa.free(b);
        if (self.sd_ws) |*w| w.deinit();
        for ([_][]SdBranch{ self.sd_pos, self.sd_neg }) |arr| {
            for (arr) |*br| {
                if (br.vk) |*x| x.deinit(self.sess.gpu_ctx.?);
                if (br.cu) |*x| x.deinit(self.sess.cu_be.?);
                if (br.adm) |b| gpa.free(b);
            }
            gpa.free(arr);
        }
        if (self.sd_vk_ws) |*w| w.deinit(self.sess.gpu_ctx.?);
        if (self.sd_cu_ws) |*w| w.deinit(self.sess.cu_be.?);
        if (self.sd_vk_lane) |*w| w.deinit(self.sess.gpu_ctx.?);
        if (self.sd_cu_lane) |*w| w.deinit(self.sess.cu_be.?);
        if (self.sd_eps_neg) |b| gpa.free(b);
        if (self.sd_scaled) |b| gpa.free(b);
        if (self.sd_eps) |b| gpa.free(b);
        if (self.zi_cap_pos) |b| gpa.free(b);
        if (self.zi_cap_neg) |b| gpa.free(b);
        if (self.fb15_pos) |*c| c.deinit(gpa);
        if (self.fb15_neg) |*c| c.deinit(gpa);
        if (self.fb15_cu) |*x| x.deinit(gpa, self.sess.cu_be.?);
        if (self.fb15_cu_neg) |*x| x.deinit(gpa, self.sess.cu_be.?);
        if (self.fb15_cu_ws) |*w| w.deinit(self.sess.cu_be.?);
        if (self.fb15_vk) |*x| x.deinit(gpa, self.sess.gpu_ctx.?);
        if (self.fb15_vk_neg) |*x| x.deinit(gpa, self.sess.gpu_ctx.?);
        if (self.fb15_vk_ws) |*w| w.deinit(self.sess.gpu_ctx.?);
        if (self.fb15_cu_lane) |*w| w.deinit(self.sess.cu_be.?);
        if (self.fb15_vk_lane) |*w| w.deinit(self.sess.gpu_ctx.?);
        if (self.fb_pre) |*p| p.deinit(gpa);
        if (self.fb_pre_neg) |*p| p.deinit(gpa);
        if (self.fb_cu) |*x| x.deinit(gpa, self.sess.cu_be.?);
        if (self.fb_cu_neg) |*x| x.deinit(gpa, self.sess.cu_be.?);
        if (self.fb_cu_ws) |*w| w.deinit(self.sess.cu_be.?);
        if (self.fb_vk) |*x| x.deinit(gpa, self.sess.gpu_ctx.?);
        if (self.fb_vk_neg) |*x| x.deinit(gpa, self.sess.gpu_ctx.?);
        if (self.fb_vk_ws) |*w| w.deinit(self.sess.gpu_ctx.?);
        if (self.fb_cu_lane) |*w| w.deinit(self.sess.cu_be.?);
        if (self.fb_vk_lane) |*w| w.deinit(self.sess.gpu_ctx.?);
        if (self.zi_vk) |*x| x.deinit(gpa, self.sess.gpu_ctx.?);
        if (self.zi_vk_neg) |*x| x.deinit(gpa, self.sess.gpu_ctx.?);
        if (self.zi_vk_ws) |*w| w.deinit(self.sess.gpu_ctx.?);
        if (self.zi_vk_lane) |*w| w.deinit(self.sess.gpu_ctx.?);
        if (self.zi_cu_lane) |*w| w.deinit(self.sess.cu_be.?);
        if (self.an_vk_lane) |*w| w.deinit(self.sess.gpu_ctx.?);
        if (self.an_cu_lane) |*w| w.deinit(self.sess.cu_be.?);
        if (self.mf_cu) |*x| x.deinit(gpa, self.sess.cu_be.?);
        if (self.mf_cu_neg) |*x| x.deinit(gpa, self.sess.cu_be.?);
        if (self.mf_cu_ws) |*w| w.deinit(self.sess.cu_be.?);
        if (self.mf_vk) |*x| x.deinit(gpa, self.sess.gpu_ctx.?);
        if (self.mf_vk_neg) |*x| x.deinit(gpa, self.sess.gpu_ctx.?);
        if (self.mf_vk_ws) |*w| w.deinit(self.sess.gpu_ctx.?);
        if (self.mf_cu_lane) |*w| w.deinit(self.sess.cu_be.?);
        if (self.mf_vk_lane) |*w| w.deinit(self.sess.gpu_ctx.?);
        if (self.qi_cu) |*x| x.deinit(gpa, self.sess.cu_be.?);
        if (self.qi_cu_neg) |*x| x.deinit(gpa, self.sess.cu_be.?);
        if (self.qi_cu_ws) |*w| w.deinit(self.sess.cu_be.?);
        if (self.qi_vk) |*x| x.deinit(gpa, self.sess.gpu_ctx.?);
        if (self.qi_vk_neg) |*x| x.deinit(gpa, self.sess.gpu_ctx.?);
        if (self.qi_vk_ws) |*w| w.deinit(self.sess.gpu_ctx.?);
        if (self.qi_cu_lane) |*w| w.deinit(self.sess.cu_be.?);
        if (self.qi_vk_lane) |*w| w.deinit(self.sess.gpu_ctx.?);
        if (self.mi_cu) |*x| x.deinit(gpa, self.sess.cu_be.?);
        if (self.mi_cu_neg) |*x| x.deinit(gpa, self.sess.cu_be.?);
        if (self.mi_cu_ws) |*w| w.deinit(self.sess.cu_be.?);
        if (self.mi_vk) |*x| x.deinit(gpa, self.sess.gpu_ctx.?);
        if (self.mi_vk_neg) |*x| x.deinit(gpa, self.sess.gpu_ctx.?);
        if (self.mi_vk_ws) |*w| w.deinit(self.sess.gpu_ctx.?);
        if (self.zi_cu) |*x| x.deinit(gpa, self.sess.cu_be.?);
        if (self.zi_cu_neg) |*x| x.deinit(gpa, self.sess.cu_be.?);
        if (self.zi_cu_ws) |*w| w.deinit(self.sess.cu_be.?);
        if (self.an_vk) |*x| x.deinit(gpa, self.sess.gpu_ctx.?);
        if (self.an_vk_neg) |*x| x.deinit(gpa, self.sess.gpu_ctx.?);
        if (self.an_vk_ws) |*w| w.deinit(self.sess.gpu_ctx.?);
        if (self.an_cu) |*x| x.deinit(gpa, self.sess.cu_be.?);
        if (self.an_cu_neg) |*x| x.deinit(gpa, self.sess.cu_be.?);
        if (self.an_cu_ws) |*w| w.deinit(self.sess.cu_be.?);
        if (self.an_mods) |m| gpa.free(m);
        if (self.sn_cu) |*x| x.deinit(self.sess.cu_be.?);
        if (self.sn_cu_neg) |*x| x.deinit(self.sess.cu_be.?);
        if (self.sn_cu_ws) |*w| w.deinit(self.sess.cu_be.?);
        if (self.sn_vk) |*x| x.deinit(self.sess.gpu_ctx.?);
        if (self.sn_vk_neg) |*x| x.deinit(self.sess.gpu_ctx.?);
        if (self.sn_vk_ws) |*w| w.deinit(self.sess.gpu_ctx.?);
        if (self.vk_pos) |*s| s.deinit(gpa, self.sess.gpu_ctx.?);
        if (self.vk_neg) |*s| s.deinit(gpa, self.sess.gpu_ctx.?);
        if (self.vk_ws) |*w| w.deinit(self.sess.gpu_ctx.?);
        if (self.cu_pos) |*s| s.deinit(self.sess.cu_be.?);
        if (self.cu_neg) |*s| s.deinit(self.sess.cu_be.?);
        if (self.cu_ws) |*w| w.deinit(self.sess.cu_be.?);
        if (self.vk_lane) |*w| w.deinit(self.sess.gpu_ctx.?);
        if (self.cu_lane) |*w| w.deinit(self.sess.cu_be.?);
        self.* = undefined;
    }

    /// One denoiser forward at `sigma`, using the STEP-0 conditioning.
    ///
    /// Unchanged in signature and behaviour: for a static prompt, every prompt in the
    /// ComfyUI dialect, there is only one conditioning, so this is the whole story. A
    /// caller driving the stages itself (ggufy's measurement ladder, the composed-stages
    /// equality test) keeps working verbatim.
    pub fn predict(
        self: *Denoiser,
        gpa: std.mem.Allocator,
        v_out: []f32,
        latent: []const f32,
        sigma: f32,
        cancel: ?*std.atomic.Value(bool),
    ) !void {
        return self.predictAt(gpa, v_out, latent, sigma, 0, cancel);
    }

    /// One denoiser forward at `sigma` on the conditioning scheduled for `step` (0-based):
    /// `v_out = model(latent, sigma, cond[step])`, with classifier-free guidance folded in
    /// when `cfg != 1`. `v_out` and `latent` are both `channels*lat_h*lat_w` long.
    ///
    /// `step` selects among A1111's per-step prompt variants and is ignored for a static
    /// prompt. It is the *sampling* step index, not a sigma, the schedule is defined over
    /// step ordinals, so a teacher-forced off-schedule sigma still needs to say which step
    /// it stands for.
    /// One forward at `sigma`; `error.NonFiniteActivation` (`Session.last_failure`)
    /// when the prediction holds a NaN or an inf, which would otherwise render solid
    /// white with no error.
    pub fn predictAt(
        self: *Denoiser,
        gpa: std.mem.Allocator,
        v_out: []f32,
        latent: []const f32,
        sigma: f32,
        step: usize,
        cancel: ?*std.atomic.Value(bool),
    ) !void {
        // A forward on a 16-bit stream fails itself when its residual overflowed, which
        // can leave the output finite (`Context.allFinite`).
        self.predictRaw(gpa, v_out, latent, sigma, step, cancel) catch |err| {
            if (err == error.NonFiniteActivation) self.sess.last_failure = .{ .component = .denoiser, .act = self.sess.actFor(.denoiser), .step = step };
            return err;
        };
        try self.sess.checkFinite(.denoiser, v_out, step);
    }

    /// Point the LoRA schedule at `sigma`, rebuilding the cached state when that
    /// changes what any file applies.
    fn syncLora(self: *Denoiser, gpa: std.mem.Allocator, sigma: f32) !void {
        const st = self.sess.denoiserLora() orelse return;
        const level = self.sess.noiseLevel(sigma);
        st.level = level;
        const now = st.strengths();
        if (std.mem.eql(f32, &now, &self.lora_built)) return;
        const keep = self.*;
        const sigmas = try gpa.dupe(f32, keep.sigmas);
        defer gpa.free(sigmas);
        self.deinit(gpa);
        // A failed build leaves a denoiser that owns nothing, so the caller's
        // deinit stays safe.
        self.* = .{ .sess = keep.sess, .lat_h = keep.lat_h, .lat_w = keep.lat_w, .cfg = keep.cfg, .cond_pos = keep.cond_pos, .cond_neg = keep.cond_neg, .mf_refs = keep.mf_refs };
        self.* = try keep.sess.buildDenoiser(gpa, keep.cond_pos, keep.cond_neg, keep.cfg, keep.lat_h, keep.lat_w, sigmas, keep.mf_refs, level);
    }

    fn predictRaw(
        self: *Denoiser,
        gpa: std.mem.Allocator,
        v_out: []f32,
        latent: []const f32,
        sigma: f32,
        step: usize,
        cancel: ?*std.atomic.Value(bool),
    ) !void {
        try self.syncLora(gpa, sigma);
        const s = self.sess;
        const io = s.io;
        switch (s.family()) {
            .sd15, .sdxl => return self.predictSd(gpa, v_out, latent, sigma, step, cancel),
            .zimage => return self.predictZImage(gpa, v_out, latent, sigma, cancel),
            .anima => return self.predictAnima(gpa, v_out, latent, sigma, step, cancel),
            .sensenova => return self.predictSenseNova(gpa, v_out, latent, sigma, cancel),
            .mageflow => return self.predictMageFlow(gpa, v_out, latent, sigma, cancel),
            .moss_image => return self.predictMossImage(gpa, v_out, latent, sigma, cancel),
            .qwen_image21 => return self.predictQwenImage21(gpa, v_out, latent, sigma, cancel),
            .fibo2 => return self.predictFibo2(gpa, v_out, latent, sigma, cancel),
            .fibo => return self.predictFibo(gpa, v_out, latent, sigma, cancel),
            .minimax_h3_image => return self.predictH3Image(gpa, v_out, latent, sigma, cancel),
            .minimax_h3 => unreachable, // `denoiser` refuses H3; a clip runs `ClipDenoiser`.
            .nemotron_image => unreachable, // `denoiser` refuses it; it does not denoise.
            .beers => return self.predictBeers(gpa, v_out, latent, sigma, cancel),
            .krea2 => {},
        }
        const dit = &s.models.krea2.dit;
        std.debug.assert(v_out.len == wan_vae.latent_channels * self.lat_h * self.lat_w);
        std.debug.assert(latent.len == v_out.len);

        if (self.cu_lane) |*lane| {
            try dit_cuda.forwardLanes(dit, s.cu_be.?, &.{ &self.cu_pos.?, &self.cu_neg.? }, &self.cu_ws.?, lane[0..1], io, gpa, &.{ v_out, self.v_neg.? }, latent, sigma, cancel);
            return sampler.applyCfg(v_out, self.v_neg.?, self.cfg);
        }
        if (self.vk_lane) |*lane| {
            try dit_gpu.forwardLanes(dit, s.gpu_ctx.?, &.{ &self.vk_pos.?, &self.vk_neg.? }, &self.vk_ws.?, lane[0..1], io, gpa, &.{ v_out, self.v_neg.? }, latent, sigma, cancel);
            return sampler.applyCfg(v_out, self.v_neg.?, self.cfg);
        }
        if (s.cu_be) |b| {
            try dit_cuda.forward(dit, b, &self.cu_pos.?, &self.cu_ws.?, io, gpa, v_out, latent, sigma, cancel);
        } else if (self.vk_pos) |*vk| {
            try dit_gpu.forward(dit, s.gpu_ctx.?, vk, &self.vk_ws.?, io, gpa, v_out, latent, sigma, cancel);
        } else {
            try dit.forward(io, gpa, v_out, latent, self.lat_h, self.lat_w, sigma, self.cond_pos.data, self.cond_pos.seq, cancel);
        }
        if (self.cfg == 1.0) return;

        const v_neg = self.v_neg.?;
        if (s.cu_be) |b| {
            try dit_cuda.forward(dit, b, &self.cu_neg.?, &self.cu_ws.?, io, gpa, v_neg, latent, sigma, cancel);
        } else if (self.vk_neg) |*vk| {
            try dit_gpu.forward(dit, s.gpu_ctx.?, vk, &self.vk_ws.?, io, gpa, v_neg, latent, sigma, cancel);
        } else {
            try dit.forward(io, gpa, v_neg, latent, self.lat_h, self.lat_w, sigma, self.cond_neg.?.data, self.cond_neg.?.seq, cancel);
        }
        sampler.applyCfg(v_out, v_neg, self.cfg);
    }

    /// SenseNova's forward. The conditioning is a prefix KV cache rather than a
    /// hidden state, and the model's own timestep is `1 - sigma`, so neither the
    /// cache nor the timestep can be handed straight through.
    ///
    /// CFG mixes velocities exactly as it does for the other flow families: the
    /// model returns the trajectory derivative, even though its head predicts x0.
    fn predictSenseNova(
        self: *Denoiser,
        gpa: std.mem.Allocator,
        v_out: []f32,
        latent: []const f32,
        sigma: f32,
        cancel: ?*std.atomic.Value(bool),
    ) !void {
        const s = self.sess;
        const model = &s.models.sensenova.dit;
        std.debug.assert(v_out.len == sensenova.latent_channels * self.lat_h * self.lat_w);
        std.debug.assert(latent.len == v_out.len);
        const t = 1.0 - sigma;

        if (self.sn_cu) |*cu| {
            const b = s.cu_be.?;
            try sensenova_cuda.forward(model, b, cu, &self.sn_cu_ws.?, s.io, gpa, v_out, latent, t, cancel);
            if (self.cfg == 1.0) return;
            const v_neg = self.v_neg.?;
            try sensenova_cuda.forward(model, b, &self.sn_cu_neg.?, &self.sn_cu_ws.?, s.io, gpa, v_neg, latent, t, cancel);
            sampler.applyCfg(v_out, v_neg, self.cfg);
            return;
        }
        if (self.sn_vk) |*vk| {
            const gc = s.gpu_ctx.?;
            try sensenova_gpu.forward(model, gc, vk, &self.sn_vk_ws.?, s.io, gpa, v_out, latent, t, cancel);
            if (self.cfg == 1.0) return;
            const v_neg = self.v_neg.?;
            try sensenova_gpu.forward(model, gc, &self.sn_vk_neg.?, &self.sn_vk_ws.?, s.io, gpa, v_neg, latent, t, cancel);
            sampler.applyCfg(v_out, v_neg, self.cfg);
            return;
        }

        try model.predict(s.io, gpa, v_out, latent, self.lat_h, self.lat_w, senseNovaPrefix(model, self.cond_pos), t, cancel);
        if (self.cfg == 1.0) return;
        const v_neg = self.v_neg.?;
        try model.predict(s.io, gpa, v_neg, latent, self.lat_h, self.lat_w, senseNovaPrefix(model, self.cond_neg.?), t, cancel);
        sampler.applyCfg(v_out, v_neg, self.cfg);
    }

    /// Beers predicts x0. CFG on velocities is CFG on x0, since the velocity is linear in
    /// x0 at fixed x.
    fn predictBeers(
        self: *Denoiser,
        gpa: std.mem.Allocator,
        v_out: []f32,
        latent: []const f32,
        sigma: f32,
        cancel: ?*std.atomic.Value(bool),
    ) !void {
        std.debug.assert(v_out.len == beers.cell_dim * self.lat_h * self.lat_w and latent.len == v_out.len);
        const t = beers.timeOf(sigma);
        const x0 = try gpa.alloc(f32, v_out.len);
        defer gpa.free(x0);
        try self.beersX0(gpa, false, latent, t, x0, cancel);
        if (self.bz_neg != null or self.bz_cu_neg != null or self.bz_vk_neg != null) {
            if (cancel) |c| if (c.load(.acquire)) return error.Canceled;
            const x0n = try gpa.alloc(f32, v_out.len);
            defer gpa.free(x0n);
            try self.beersX0(gpa, true, latent, t, x0n, cancel);
            beers.guide(x0, null, x0n, self.cfg, 1);
        }
        beers.velocityFromX0(v_out, latent, x0, sigma);
    }

    /// One branch's x0 for the planar latent, planar too, wherever its conditioning is.
    fn beersX0(self: *Denoiser, gpa: std.mem.Allocator, neg: bool, latent: []const f32, t: f32, out: []f32, cancel: ?*std.atomic.Value(bool)) !void {
        const s = self.sess;
        const model = &s.models.beers.dit;
        if (self.bz_cu_ws) |*ws| return beers_cuda.forward(model, s.cu_be.?, if (neg) &self.bz_cu_neg.? else &self.bz_cu.?, ws, s.io, gpa, out, latent, t, null, cancel);
        if (self.bz_vk_ws) |*ws| return beers_gpu.forward(model, s.gpu_ctx.?, if (neg) &self.bz_vk_neg.? else &self.bz_vk.?, ws, s.io, gpa, out, latent, t, null, cancel);
        // The CPU forward reads cells.
        const cells = self.lat_h * self.lat_w;
        const x = try gpa.alloc(f32, out.len);
        defer gpa.free(x);
        const x0 = try gpa.alloc(f32, out.len);
        defer gpa.free(x0);
        beers.cellsFromPlanar(x, latent, cells);
        try model.predictX0(s.io, gpa, if (neg) &self.bz_neg.? else &self.bz_pos.?, x, t, x0, null);
        beers.planarFromCells(out, x0, cells);
    }

    /// Z-Image's forward: the timestep vector, then the image half and the joint
    /// trunk on top of the cached caption half.
    ///
    /// No input pre-scaling and no timestep inversion, it is flow matching, like
    /// krea2, so the sampler's sigma reaches the model directly (`NextDiT` turns it
    /// into `1 - sigma` itself). The output is the trajectory derivative, which is
    /// what makes CFG mixing valid here for the same reason it is for krea2.
    /// Mage-Flow's forward: the device arm for whichever backend is up when the
    /// checkpoint's weights have a GEMM there, the CPU otherwise.
    fn predictMageFlow(
        self: *Denoiser,
        gpa: std.mem.Allocator,
        v_out: []f32,
        latent: []const f32,
        sigma: f32,
        cancel: ?*std.atomic.Value(bool),
    ) !void {
        const s = self.sess;
        const dit = &s.models.mageflow.dit;
        std.debug.assert(v_out.len == mageflow.channels * self.lat_h * self.lat_w);
        std.debug.assert(latent.len == v_out.len);

        if (self.mf_cu_lane) |*lane| {
            try mageflow_cuda.forwardLanes(dit, s.cu_be.?, &.{ &self.mf_cu.?, &self.mf_cu_neg.? }, &self.mf_cu_ws.?, lane[0..1], s.io, gpa, &.{ v_out, self.v_neg.? }, latent, sigma, cancel);
            return sampler.applyCfg(v_out, self.v_neg.?, self.cfg);
        }
        if (self.mf_vk_lane) |*lane| {
            try mageflow_gpu.forwardLanes(dit, s.gpu_ctx.?, &.{ &self.mf_vk.?, &self.mf_vk_neg.? }, &self.mf_vk_ws.?, lane[0..1], s.io, gpa, &.{ v_out, self.v_neg.? }, latent, sigma, cancel);
            return sampler.applyCfg(v_out, self.v_neg.?, self.cfg);
        }
        if (self.mf_cu) |*cu| {
            const b = s.cu_be.?;
            try mageflow_cuda.forward(dit, b, cu, &self.mf_cu_ws.?, s.io, gpa, v_out, latent, sigma, cancel);
            if (self.cfg == 1.0) return;
            const v_neg_d = self.v_neg.?;
            try mageflow_cuda.forward(dit, b, &self.mf_cu_neg.?, &self.mf_cu_ws.?, s.io, gpa, v_neg_d, latent, sigma, cancel);
            sampler.applyCfg(v_out, v_neg_d, self.cfg);
            return;
        }
        if (self.mf_vk) |*vk| {
            const c = s.gpu_ctx.?;
            try mageflow_gpu.forward(dit, c, vk, &self.mf_vk_ws.?, s.io, gpa, v_out, latent, sigma, cancel);
            if (self.cfg == 1.0) return;
            const v_neg_d = self.v_neg.?;
            try mageflow_gpu.forward(dit, c, &self.mf_vk_neg.?, &self.mf_vk_ws.?, s.io, gpa, v_neg_d, latent, sigma, cancel);
            sampler.applyCfg(v_out, v_neg_d, self.cfg);
            return;
        }

        try dit.forward(s.io, gpa, v_out, latent, self.lat_h, self.lat_w, sigma, self.cond_pos.data, self.cond_pos.seq, self.mf_refs, cancel);
        if (self.cfg == 1.0) return;

        const v_neg = self.v_neg.?;
        try dit.forward(s.io, gpa, v_neg, latent, self.lat_h, self.lat_w, sigma, self.cond_neg.?.data, self.cond_neg.?.seq, self.mf_refs, cancel);
        sampler.applyCfg(v_out, v_neg, self.cfg);
    }

    fn predictQwenImage21(
        self: *Denoiser,
        gpa: std.mem.Allocator,
        v_out: []f32,
        latent: []const f32,
        sigma: f32,
        cancel: ?*std.atomic.Value(bool),
    ) !void {
        const s = self.sess;
        const dit = &s.models.qwen_image21.dit;
        std.debug.assert(v_out.len == dit.cfg.out_ch * self.lat_h * self.lat_w);
        std.debug.assert(latent.len == v_out.len);
        if (self.qi_cu_lane) |*lane| {
            try qwen_image21_cuda.forwardLanes(dit, s.cu_be.?, &.{ &self.qi_cu.?, &self.qi_cu_neg.? }, &self.qi_cu_ws.?, lane[0..1], s.io, gpa, &.{ v_out, self.v_neg.? }, latent, sigma, cancel);
            return sampler.applyCfg(v_out, self.v_neg.?, self.cfg);
        }
        if (self.qi_vk_lane) |*lane| {
            try qwen_image21_gpu.forwardLanes(dit, s.gpu_ctx.?, &.{ &self.qi_vk.?, &self.qi_vk_neg.? }, &self.qi_vk_ws.?, lane[0..1], s.io, gpa, &.{ v_out, self.v_neg.? }, latent, sigma, cancel);
            return sampler.applyCfg(v_out, self.v_neg.?, self.cfg);
        }
        if (self.qi_cu) |*cu| {
            const b = s.cu_be.?;
            try qwen_image21_cuda.forward(dit, b, cu, &self.qi_cu_ws.?, s.io, gpa, v_out, latent, sigma, cancel);
            if (self.cfg == 1.0) return;
            const v_neg_d = self.v_neg.?;
            try qwen_image21_cuda.forward(dit, b, &self.qi_cu_neg.?, &self.qi_cu_ws.?, s.io, gpa, v_neg_d, latent, sigma, cancel);
            sampler.applyCfg(v_out, v_neg_d, self.cfg);
            return;
        }
        if (self.qi_vk) |*vk| {
            const c = s.gpu_ctx.?;
            try qwen_image21_gpu.forward(dit, c, vk, &self.qi_vk_ws.?, s.io, gpa, v_out, latent, sigma, cancel);
            if (self.cfg == 1.0) return;
            const v_neg_d = self.v_neg.?;
            try qwen_image21_gpu.forward(dit, c, &self.qi_vk_neg.?, &self.qi_vk_ws.?, s.io, gpa, v_neg_d, latent, sigma, cancel);
            sampler.applyCfg(v_out, v_neg_d, self.cfg);
            return;
        }
        try dit.forward(s.io, gpa, v_out, latent, self.lat_h, self.lat_w, sigma, self.cond_pos.data, self.cond_pos.seq, &.{}, cancel);
        if (self.cfg == 1.0) return;
        const v_neg = self.v_neg.?;
        const cn = self.cond_neg.?;
        try dit.forward(s.io, gpa, v_neg, latent, self.lat_h, self.lat_w, sigma, cn.data, cn.seq, &.{}, cancel);
        sampler.applyCfg(v_out, v_neg, self.cfg);
    }

    fn predictFibo(
        self: *Denoiser,
        gpa: std.mem.Allocator,
        v_out: []f32,
        latent: []const f32,
        sigma: f32,
        cancel: ?*std.atomic.Value(bool),
    ) !void {
        const s = self.sess;
        const dit = &s.models.fibo.dit;
        std.debug.assert(v_out.len == dit.cfg.channels * self.lat_h * self.lat_w and latent.len == v_out.len);
        if (self.fb15_cu_lane) |*lane| {
            try fibo_cuda.forwardLanes(dit, s.cu_be.?, &.{ &self.fb15_cu.?, &self.fb15_cu_neg.? }, &self.fb15_cu_ws.?, lane[0..1], s.io, gpa, &.{ v_out, self.v_neg.? }, latent, sigma, cancel);
            return sampler.applyCfg(v_out, self.v_neg.?, self.cfg);
        }
        if (self.fb15_vk_lane) |*lane| {
            try fibo_gpu.forwardLanes(dit, s.gpu_ctx.?, &.{ &self.fb15_vk.?, &self.fb15_vk_neg.? }, &self.fb15_vk_ws.?, lane[0..1], s.io, gpa, &.{ v_out, self.v_neg.? }, latent, sigma, cancel);
            return sampler.applyCfg(v_out, self.v_neg.?, self.cfg);
        }
        if (self.fb15_cu) |*cu| {
            const b = s.cu_be.?;
            try fibo_cuda.forward(dit, b, cu, &self.fb15_cu_ws.?, s.io, gpa, v_out, latent, sigma, cancel);
            if (self.cfg == 1.0) return;
            const v_neg_d = self.v_neg.?;
            try fibo_cuda.forward(dit, b, &self.fb15_cu_neg.?, &self.fb15_cu_ws.?, s.io, gpa, v_neg_d, latent, sigma, cancel);
            sampler.applyCfg(v_out, v_neg_d, self.cfg);
            return;
        }
        if (self.fb15_vk) |*vk| {
            const c = s.gpu_ctx.?;
            try fibo_gpu.forward(dit, c, vk, &self.fb15_vk_ws.?, s.io, gpa, v_out, latent, sigma, cancel);
            if (self.cfg == 1.0) return;
            const v_neg_d = self.v_neg.?;
            try fibo_gpu.forward(dit, c, &self.fb15_vk_neg.?, &self.fb15_vk_ws.?, s.io, gpa, v_neg_d, latent, sigma, cancel);
            sampler.applyCfg(v_out, v_neg_d, self.cfg);
            return;
        }
        const p = self.fb15_pos.?;
        try dit.forward(s.io, gpa, v_out, latent, self.lat_h, self.lat_w, sigma, p.ehs, p.layers, self.fb15_text[0], cancel);
        if (self.cfg == 1.0) return;
        const v_neg = self.v_neg.?;
        const n = self.fb15_neg.?;
        try dit.forward(s.io, gpa, v_neg, latent, self.lat_h, self.lat_w, sigma, n.ehs, n.layers, self.fb15_text[1], cancel);
        sampler.applyCfg(v_out, v_neg, self.cfg);
    }

    /// MiniMax-H3-Image: the H3 trunk over `[text | refs | image]`, its PDD head
    /// picked from this step's place in the schedule. The negative branch is the
    /// positive conditioning ZEROED, references and tags kept, which is what the
    /// release workflow's `ConditioningZeroOut` hands the sampler.
    fn predictH3Image(self: *Denoiser, gpa: std.mem.Allocator, v_out: []f32, latent: []const f32, sigma: f32, cancel: ?*std.atomic.Value(bool)) !void {
        const st = &self.h3i.?;
        try st.forward(self.sess, gpa, v_out, latent, sigma, self.sigmas, st.text_pos, cancel);
        if (self.cfg == 1.0) return;
        const v_neg = self.v_neg.?;
        try st.forward(self.sess, gpa, v_neg, latent, sigma, self.sigmas, st.text_neg, cancel);
        sampler.applyCfg(v_out, v_neg, self.cfg);
    }

    fn predictFibo2(
        self: *Denoiser,
        gpa: std.mem.Allocator,
        v_out: []f32,
        latent: []const f32,
        sigma: f32,
        cancel: ?*std.atomic.Value(bool),
    ) !void {
        const s = self.sess;
        const dit = &s.models.fibo2.dit;
        std.debug.assert(v_out.len == dit.cfg.channels * self.lat_h * self.lat_w);
        std.debug.assert(latent.len == v_out.len);
        if (self.fb_cu_lane) |*lane| {
            try fibo2_cuda.forwardLanes(dit, s.cu_be.?, &.{ &self.fb_cu.?, &self.fb_cu_neg.? }, &self.fb_cu_ws.?, lane[0..1], s.io, gpa, &.{ v_out, self.v_neg.? }, latent, sigma, cancel);
            return sampler.applyCfg(v_out, self.v_neg.?, self.cfg);
        }
        if (self.fb_vk_lane) |*lane| {
            try fibo2_gpu.forwardLanes(dit, s.gpu_ctx.?, &.{ &self.fb_vk.?, &self.fb_vk_neg.? }, &self.fb_vk_ws.?, lane[0..1], s.io, gpa, &.{ v_out, self.v_neg.? }, latent, sigma, cancel);
            return sampler.applyCfg(v_out, self.v_neg.?, self.cfg);
        }
        if (self.fb_cu) |*cu| {
            const b = s.cu_be.?;
            try fibo2_cuda.forward(dit, b, cu, &self.fb_cu_ws.?, s.io, gpa, v_out, latent, sigma, cancel);
            if (self.cfg == 1.0) return;
            const v_neg_d = self.v_neg.?;
            try fibo2_cuda.forward(dit, b, &self.fb_cu_neg.?, &self.fb_cu_ws.?, s.io, gpa, v_neg_d, latent, sigma, cancel);
            sampler.applyCfg(v_out, v_neg_d, self.cfg);
            return;
        }
        if (self.fb_vk) |*vk| {
            const c = s.gpu_ctx.?;
            try fibo2_gpu.forward(dit, c, vk, &self.fb_vk_ws.?, s.io, gpa, v_out, latent, sigma, cancel);
            if (self.cfg == 1.0) return;
            const v_neg_d = self.v_neg.?;
            try fibo2_gpu.forward(dit, c, &self.fb_vk_neg.?, &self.fb_vk_ws.?, s.io, gpa, v_neg_d, latent, sigma, cancel);
            sampler.applyCfg(v_out, v_neg_d, self.cfg);
            return;
        }
        try dit.predict(s.io, gpa, v_out, latent, self.lat_h, self.lat_w, sigma, &self.fb_pre.?, cancel);
        if (self.cfg == 1.0) return;
        const v_neg = self.v_neg.?;
        try dit.predict(s.io, gpa, v_neg, latent, self.lat_h, self.lat_w, sigma, &self.fb_pre_neg.?, cancel);
        sampler.applyCfg(v_out, v_neg, self.cfg);
    }

    fn predictMossImage(
        self: *Denoiser,
        gpa: std.mem.Allocator,
        v_out: []f32,
        latent: []const f32,
        sigma: f32,
        cancel: ?*std.atomic.Value(bool),
    ) !void {
        const s = self.sess;
        const dit = &s.models.moss_image.dit;
        std.debug.assert(v_out.len == dit.cfg.channels * self.lat_h * self.lat_w);
        std.debug.assert(latent.len == v_out.len);

        if (self.mi_cu) |*cu| {
            const b = s.cu_be.?;
            try moss_image_cuda.forward(dit, b, cu, &self.mi_cu_ws.?, s.io, gpa, v_out, latent, sigma, cancel);
            if (self.cfg == 1.0) return;
            const v_neg_d = self.v_neg.?;
            try moss_image_cuda.forward(dit, b, &self.mi_cu_neg.?, &self.mi_cu_ws.?, s.io, gpa, v_neg_d, latent, sigma, cancel);
            sampler.applyCfg(v_out, v_neg_d, self.cfg);
            return;
        }
        if (self.mi_vk) |*vk| {
            const c = s.gpu_ctx.?;
            try moss_image_gpu.forward(dit, c, vk, &self.mi_vk_ws.?, s.io, gpa, v_out, latent, sigma, cancel);
            if (self.cfg == 1.0) return;
            const v_neg_d = self.v_neg.?;
            try moss_image_gpu.forward(dit, c, &self.mi_vk_neg.?, &self.mi_vk_ws.?, s.io, gpa, v_neg_d, latent, sigma, cancel);
            sampler.applyCfg(v_out, v_neg_d, self.cfg);
            return;
        }

        try dit.forward(s.io, gpa, v_out, latent, self.lat_h, self.lat_w, sigma, self.cond_pos.data, self.cond_pos.seq, cancel);
        if (self.cfg == 1.0) return;
        const v_neg = self.v_neg.?;
        try dit.forward(s.io, gpa, v_neg, latent, self.lat_h, self.lat_w, sigma, self.cond_neg.?.data, self.cond_neg.?.seq, cancel);
        sampler.applyCfg(v_out, v_neg, self.cfg);
    }

    fn predictZImage(
        self: *Denoiser,
        gpa: std.mem.Allocator,
        v_out: []f32,
        latent: []const f32,
        sigma: f32,
        cancel: ?*std.atomic.Value(bool),
    ) !void {
        const s = self.sess;
        const dit = &s.models.zimage.dit;
        std.debug.assert(v_out.len == zimage.latent_channels * self.lat_h * self.lat_w);
        std.debug.assert(latent.len == v_out.len);

        if (self.zi_cu_lane) |*lane| {
            try zimage_cuda.forwardLanes(dit, s.cu_be.?, &.{ &self.zi_cu.?, &self.zi_cu_neg.? }, &self.zi_cu_ws.?, lane[0..1], s.io, gpa, &.{ v_out, self.v_neg.? }, latent, sigma, cancel);
            return sampler.applyCfg(v_out, self.v_neg.?, self.cfg);
        }
        if (self.zi_vk_lane) |*lane| {
            try zimage_gpu.forwardLanes(dit, s.gpu_ctx.?, &.{ &self.zi_vk.?, &self.zi_vk_neg.? }, &self.zi_vk_ws.?, lane[0..1], s.io, gpa, &.{ v_out, self.v_neg.? }, latent, sigma, cancel);
            return sampler.applyCfg(v_out, self.v_neg.?, self.cfg);
        }
        if (self.zi_cu) |*cu| {
            const b = s.cu_be.?;
            try zimage_cuda.forward(dit, b, cu, &self.zi_cu_ws.?, s.io, gpa, v_out, latent, sigma, cancel);
            if (self.cfg == 1.0) return;
            const v_neg = self.v_neg.?;
            try zimage_cuda.forward(dit, b, &self.zi_cu_neg.?, &self.zi_cu_ws.?, s.io, gpa, v_neg, latent, sigma, cancel);
            sampler.applyCfg(v_out, v_neg, self.cfg);
            return;
        }
        if (self.zi_vk) |*vk| {
            const gc = s.gpu_ctx.?;
            try zimage_gpu.forward(dit, gc, vk, &self.zi_vk_ws.?, s.io, gpa, v_out, latent, sigma, cancel);
            if (self.cfg == 1.0) return;
            const v_neg = self.v_neg.?;
            try zimage_gpu.forward(dit, gc, &self.zi_vk_neg.?, &self.zi_vk_ws.?, s.io, gpa, v_neg, latent, sigma, cancel);
            sampler.applyCfg(v_out, v_neg, self.cfg);
            return;
        }

        const adaln = try dit.adalnInput(s.io, gpa, sigma);
        defer gpa.free(adaln);
        try dit.predict(s.io, gpa, v_out, latent, self.lat_h, self.lat_w, self.zi_cap_pos.?, self.zi_cap_padded, adaln, cancel);
        if (self.cfg == 1.0) return;

        const v_neg = self.v_neg.?;
        try dit.predict(s.io, gpa, v_neg, latent, self.lat_h, self.lat_w, self.zi_cap_neg.?, self.zi_cap_padded, adaln, cancel);
        sampler.applyCfg(v_out, v_neg, self.cfg);
    }

    /// Anima's forward, on whichever of `anima_cuda` / `anima_gpu` / the host DiT the
    /// backend and checkpoint support. When neither device arm was built, the warning
    /// naming why was already logged in `denoiser`, a GPU render that silently drops
    /// to the CPU looks like a hang.
    ///
    /// The sigma reaches the model unchanged. `Anima.sampling_settings` has
    /// `multiplier: 1.0`, so ComfyUI's `model_sampling.timestep(sigma)` is the sigma
    /// itself, where Z-Image, on a bit-identical sigma table, conditions on
    /// `(1 - sigma) * 1000`. Passing Z-Image's argument here is finite nonsense.
    ///
    /// The modulation table is rebuilt per step rather than cached per schedule entry
    /// (as the Vulkan Z-Image session does): it is 28 blocks x 3 rank-256
    /// factorizations, ~0.2 GFLOP, against a trunk that is three orders larger. A
    /// cache here would buy nothing and would have to be invalidated on an
    /// off-schedule sigma, which is exactly what a teacher-forced measurement passes.
    fn predictAnima(
        self: *Denoiser,
        gpa: std.mem.Allocator,
        v_out: []f32,
        latent: []const f32,
        sigma: f32,
        step: usize,
        cancel: ?*std.atomic.Value(bool),
    ) !void {
        const s = self.sess;
        const dit = &s.models.anima.dit;
        std.debug.assert(v_out.len == anima.latent_channels * self.lat_h * self.lat_w);
        std.debug.assert(latent.len == v_out.len);

        // A1111's `[a:b:0.5]` / `[a|b]` resolve here, as they do for the SD family,
        // and unlike krea2 and Z-Image, which read entry 0 unconditionally because a
        // scheduled prompt would need one DEVICE session per variant. Anima has no
        // per-entry state at all: the cross-attention context is a plain host slice, so
        // honouring the schedule is one index. (Anima is also the only Qwen3-conditioned
        // family whose encoder can carry weights, so an a1111 prompt is realistic here.)
        const cp = self.cond_pos.entry(if (self.cond_pos.sched) |sc| sc.indexAt(step) else 0);

        // The device arms serve entry 0 only. A device session caches
        // cross-attention's K/V for the conditioning it was built with, so a per-step
        // prompt schedule would need one session per variant, the same reason krea2's
        // and Z-Image's device paths read entry 0. Scheduling therefore falls back to
        // the host forward rather than silently rendering the wrong prompt.
        const scheduled = (self.cond_pos.sched != null and self.cond_pos.data.ptr != cp.data.ptr);
        if (!scheduled) {
            if (self.an_cu_lane) |*lane| {
                try anima_cuda.forwardLanes(dit, s.cu_be.?, &.{ &self.an_cu.?, &self.an_cu_neg.? }, &self.an_cu_ws.?, lane[0..1], s.io, gpa, &.{ v_out, self.v_neg.? }, latent, sigma, cancel);
                return sampler.applyCfg(v_out, self.v_neg.?, self.cfg);
            }
            if (self.an_vk_lane) |*lane| {
                try anima_gpu.forwardLanes(dit, s.gpu_ctx.?, &.{ &self.an_vk.?, &self.an_vk_neg.? }, &self.an_vk_ws.?, lane[0..1], s.io, gpa, &.{ v_out, self.v_neg.? }, latent, sigma, cancel);
                return sampler.applyCfg(v_out, self.v_neg.?, self.cfg);
            }
            if (self.an_cu) |*cu| {
                const b = s.cu_be.?;
                try anima_cuda.forward(dit, b, cu, &self.an_cu_ws.?, s.io, gpa, v_out, latent, sigma, cancel);
                if (self.cfg == 1.0) return;
                const v_neg = self.v_neg.?;
                try anima_cuda.forward(dit, b, &self.an_cu_neg.?, &self.an_cu_ws.?, s.io, gpa, v_neg, latent, sigma, cancel);
                sampler.applyCfg(v_out, v_neg, self.cfg);
                return;
            }
            if (self.an_vk) |*vk| {
                const gc = s.gpu_ctx.?;
                try anima_gpu.forward(dit, gc, vk, &self.an_vk_ws.?, s.io, gpa, v_out, latent, sigma, cancel);
                if (self.cfg == 1.0) return;
                const v_neg = self.v_neg.?;
                try anima_gpu.forward(dit, gc, &self.an_vk_neg.?, &self.an_vk_ws.?, s.io, gpa, v_neg, latent, sigma, cancel);
                sampler.applyCfg(v_out, v_neg, self.cfg);
                return;
            }
        }

        const mod = try dit.modulationTable(s.io, gpa, sigma);
        defer gpa.free(mod);
        try dit.predict(s.io, gpa, v_out, latent, self.lat_h, self.lat_w, cp.data, cp.seq, mod, cancel);
        if (self.cfg == 1.0) return;

        const v_neg = self.v_neg.?;
        const cn = self.cond_neg.?.entry(if (self.cond_neg.?.sched) |sc| sc.indexAt(step) else 0);
        try dit.predict(s.io, gpa, v_neg, latent, self.lat_h, self.lat_w, cn.data, cn.seq, mod, cancel);
        // The same argument that licenses krea2's and Z-Image's velocity CFG: for
        // flow matching the model output IS the trajectory derivative, so a convex
        // combination of two velocities is a velocity.
        sampler.applyCfg(v_out, v_neg, self.cfg);
    }

    /// SD1.5's forward: pre-scale the latent, invert sigma back to the timestep the
    /// UNet is conditioned on, run it, and mix the two branches under CFG.
    ///
    /// Both of the first two steps are silent if omitted. Feeding the raw
    /// latent runs the model off its training distribution (softer, washed images,
    /// no error), and conditioning on the wrong timestep runs the right model at the
    /// wrong noise level. Neither shows up as anything but "the sampler seems bad".
    fn predictSd(
        self: *Denoiser,
        gpa: std.mem.Allocator,
        v_out: []f32,
        latent: []const f32,
        sigma: f32,
        step: usize,
        cancel: ?*std.atomic.Value(bool),
    ) !void {
        const s = self.sess;
        const m = s.sd().?;
        const cfg_unet = m.unet.cfg;
        std.debug.assert(v_out.len == cfg_unet.channels * self.lat_h * self.lat_w);
        std.debug.assert(latent.len == v_out.len);

        // LAYOUT. The sampler's latent is planar `[c][h][w]`, krea2's DiT and
        // both VAEs use that, and `generate`/`decode` are written to it, while
        // `sd_unet.forward` works in channel-last `[h*w][c]`, the layout `ops.conv`
        // and the GEMMs want. So this transposes on the way in and back on the way out.
        //
        // Getting this wrong is *rms-preserving*: every value survives, only its
        // position changes, so the per-step magnitudes stay right to a fraction of a
        // percent while the image becomes a periodic streak pattern. It cost a long
        // bisection, and two things made it worse: the UNet parity tests transpose
        // explicitly before calling `forward`, so they never exercised the pipeline's
        // convention, and a dump-and-compare against the reference *interpreted the
        // dumped buffer the same wrong way*, so both sides scrambled identically and
        // agreed to 1e-5.
        const scaled = self.sd_scaled.?;
        const plane = self.lat_h * self.lat_w;
        const ch = cfg_unet.channels;
        for (0..plane) |px| {
            for (0..ch) |c| {
                scaled[px * ch + c] = latent[c * plane + px];
            }
        }
        sampler.sdScaleInput(scaled, scaled, sigma);
        // The nearest *trained* index, not the fractional one, see `sdModelTimestep`,
        // where the measured cost of the fractional form is 25 dB of render agreement.
        // A1111 is the one ecosystem that passes the fractional index by default
        // (`enable_quantization = False`), so `--compat a1111` takes the other branch.
        const t = if (self.sess.compat.quantize_timestep)
            sampler.sdModelTimestep(m.sigma_ladder, sigma)
        else
            sampler.sdTimestepForSigma(m.sigma_ladder, sigma);

        // Which scheduled prompt this step conditions on. Both branches are indexed
        // independently: A1111 schedules the negative prompt too, and the two need not
        // change at the same steps.
        const e_pos = if (self.cond_pos.sched) |sc| sc.indexAt(step) else 0;
        const cl = self.sd_eps.?; // channel-last scratch for the UNet's output
        if (self.cfg == 1.0) {
            try self.unetForward(gpa, cl, scaled, t, .positive, e_pos, cancel);
            channelLastToPlanar(v_out, cl, ch, plane);
            return;
        }

        const v_neg = self.v_neg.?;
        const e_neg = if (self.cond_neg.?.sched) |sc| sc.indexAt(step) else 0;
        if (self.sd_eps_neg) |cl_neg| {
            try self.unetLockstep(gpa, cl, cl_neg, scaled, t, e_pos, e_neg, cancel);
            channelLastToPlanar(v_out, cl, ch, plane);
            channelLastToPlanar(v_neg, cl_neg, ch, plane);
        } else {
            try self.unetForward(gpa, cl, scaled, t, .positive, e_pos, cancel);
            channelLastToPlanar(v_out, cl, ch, plane);
            try self.unetForward(gpa, cl, scaled, t, .negative, e_neg, cancel);
            channelLastToPlanar(v_neg, cl, ch, plane);
        }
        // Mixing eps is equivalent to mixing denoised predictions at fixed x, the
        // same argument that licenses krea2's velocity CFG.
        sampler.applyCfg(v_out, v_neg, self.cfg);
    }

    /// One SD UNet forward for one conditioning branch, dispatched by backend.
    /// Both arms take and return channel-last `[h*w][c]`.
    fn unetForward(
        self: *Denoiser,
        gpa: std.mem.Allocator,
        eps: []f32,
        scaled: []const f32,
        t: f32,
        branch: enum { positive, negative },
        entry: usize,
        cancel: ?*std.atomic.Value(bool),
    ) !void {
        const s = self.sess;
        const m = s.sd().?;
        const br = &(switch (branch) {
            .positive => self.sd_pos,
            .negative => self.sd_neg,
        })[entry];
        if (s.cu_be) |b| {
            return sd_unet_cuda.forward(&m.unet, b, &br.cu.?, &self.sd_cu_ws.?, s.io, gpa, eps, scaled, self.lat_h, self.lat_w, t, cancel);
        }
        if (s.sdVk()) |gc| {
            return sd_unet_gpu.forward(&m.unet, gc, &br.vk.?, &self.sd_vk_ws.?, s.io, gpa, eps, scaled, self.lat_h, self.lat_w, t, cancel);
        }
        // The CPU UNet's cancel hook rides on ops.cancel, like the DiT's.
        const cond = (switch (branch) {
            .positive => &self.cond_pos,
            .negative => &self.cond_neg.?,
        }).entry(entry);
        return sd_unet.forward(&m.unet, s.io, gpa, &self.sd_ws.?, eps, scaled, self.lat_h, self.lat_w, t, cond.data, cond.seq, br.adm);
    }

    /// Whether this denoiser runs its cond and uncond forwards in lockstep.
    pub fn lockstep(self: *const Denoiser) bool {
        return self.sd_eps_neg != null or self.cu_lane != null or self.vk_lane != null or
            self.zi_cu_lane != null or self.zi_vk_lane != null or self.an_cu_lane != null or self.an_vk_lane != null or
            self.mf_cu_lane != null or self.mf_vk_lane != null or self.fb_cu_lane != null or self.fb_vk_lane != null or
            self.fb15_cu_lane != null or self.fb15_vk_lane != null or self.qi_cu_lane != null or self.qi_vk_lane != null;
    }

    /// The window the pins leave a lockstep forward (`weight_pin.pinMeasured`), null when
    /// the two forwards run one after the other.
    pub fn lockstepBlock(self: *const Denoiser) ?u64 {
        return if (self.lockstep()) self.lane_block else null;
    }

    /// Both branches' UNet forwards in lockstep, on the device that built the lane.
    fn unetLockstep(
        self: *Denoiser,
        gpa: std.mem.Allocator,
        eps_pos: []f32,
        eps_neg: []f32,
        scaled: []const f32,
        t: f32,
        e_pos: usize,
        e_neg: usize,
        cancel: ?*std.atomic.Value(bool),
    ) !void {
        const s = self.sess;
        const m = s.sd().?;
        const pos = &self.sd_pos[e_pos];
        const neg = &self.sd_neg[e_neg];
        if (self.sd_cu_lane) |*lane| {
            return sd_unet_cuda.forwardLanes(&m.unet, s.cu_be.?, &.{ &pos.cu.?, &neg.cu.? }, &self.sd_cu_ws.?, lane[0..1], s.io, gpa, &.{ eps_pos, eps_neg }, scaled, self.lat_h, self.lat_w, t, cancel);
        }
        const lane = &self.sd_vk_lane.?;
        return sd_unet_gpu.forwardLanes(&m.unet, s.sdVk().?, &.{ &pos.vk.?, &neg.vk.? }, &self.sd_vk_ws.?, lane[0..1], s.io, gpa, &.{ eps_pos, eps_neg }, scaled, self.lat_h, self.lat_w, t, cancel);
    }
};

/// The distinct prompt texts a scheduled prompt passes through, plus the per-step index
/// into them. `texts` lives in `arena`; `at` is allocated from `gpa` because it outlives
/// the call as part of `Cond.Schedule`.
///
/// Split out from `encodeScheduled` so the deduplication is testable without a model,
/// it is the part with the interesting behaviour, and the part whose absence would cost
/// 33 tower forwards on a 35-step `[a|b]`.
pub const SchedulePlan = struct { texts: []const []const u8, at: []u8 };

pub fn planSchedule(
    arena: std.mem.Allocator,
    gpa: std.mem.Allocator,
    text: []const u8,
    steps: usize,
) !SchedulePlan {
    const entries = try prompt_a1111.schedule(arena, text, steps);
    var uniq: std.ArrayList([]const u8) = .empty;
    const at = try gpa.alloc(u8, steps);
    errdefer gpa.free(at);
    for (0..steps) |step| {
        // The first entry whose (1-based, inclusive) `until` covers this step.
        const et = for (entries) |e| {
            if (step + 1 <= e.until) break e.text;
        } else entries[entries.len - 1].text;
        const idx = for (uniq.items, 0..) |u, i| {
            if (std.mem.eql(u8, u, et)) break i;
        } else blk: {
            try uniq.append(arena, et);
            break :blk uniq.items.len - 1;
        };
        // 255 distinct prompts in one render is not a thing anyone means to do; refusing
        // beats silently truncating the index.
        if (idx > std.math.maxInt(u8)) return error.TooManyPromptVariants;
        at[step] = @intCast(idx);
    }
    return .{ .texts = uniq.items, .at = at };
}

/// The checkpoint file every component (denoiser, text encoder, VAE) is opened
/// as, either format.
pub const Container = @import("tp_core").container.Container;

/// A `Context.WeightReader` serving `c`'s tensor bytes from its file rather than
/// faulting the (multi-GB, read-once) mapping; see `SafeTensors.readTo` for why
/// that matters under host memory pressure.
fn weightReader(c: *const Container) cuda.Context.WeightReader {
    return .{
        .ctx = @constCast(c),
        .read = struct {
            fn read(ctx: *anyopaque, dst: []u8, src: []const u8) bool {
                const cc: *const Container = @ptrCast(@alignCast(ctx));
                return cc.readTo(dst, src);
            }
        }.read,
    };
}

/// `weightReader` over an optional side-file container.
fn storeReader(opt: *?Container) ?cuda.Context.WeightReader {
    return if (opt.*) |*c| weightReader(c) else null;
}

/// A reusable text-to-image pipeline. `init` creates the backend and loads the
/// text encoder, DiT, and VAE ONCE (their safetensors mappings stay open for the
/// session lifetime), so `generate` can produce many images without reloading,
/// the DiT stays resident in the backend's weight cache across a queue when the
/// VRAM budget allows. The GUI keeps one alive while its image queue is
/// non-empty; the one-shot `generate` free function below wraps init+generate+
/// deinit for the CLI / tests. NOT thread-safe: serialize `generate` calls.
/// Open `path` only when the caller actually gave one: an empty path means "not
/// specified", and the component is then expected in the primary checkpoint.
/// Open a side-file component if one was given. Goes through `Container`, so a
/// side file is opened by magic and may be a GGUF, a `.gguf` text encoder used
/// to die with `InvalidHeader` from the safetensors parser, an error that says
/// nothing about what happened (the same trap `Container.open` exists to avoid for
/// the denoiser).
fn openIfGiven(gpa: std.mem.Allocator, io: std.Io, path: []const u8, explicit: bool) !?Container {
    if (path.len == 0) return null;
    if (explicit) return try Container.openNamed(gpa, io, path);
    // A *defaulted* path may simply not exist (a box with only SD checkpoints has no
    // krea2 VAE), and that is not an error as long as the primary checkpoint carries
    // the component. An explicit path that cannot be opened still fails loudly.
    return Container.open(gpa, io, path) catch null;
}

fn storeOf(st: *?Container) ?weights_mod.WeightStore {
    if (st.*) |*s| return s.store();
    return null;
}

/// Channel-last `[h*w][c]` -> planar `[c][h][w]`, the sampler's layout. See the layout
/// note in `Denoiser.predictSd`.
fn channelLastToPlanar(dst: []f32, src: []const f32, ch: usize, plane: usize) void {
    std.debug.assert(dst.len == ch * plane and src.len == dst.len);
    for (0..plane) |px| {
        for (0..ch) |c| dst[c * plane + px] = src[px * ch + c];
    }
}

/// One of the three things a diffusion pipeline is made of. Each may live in the
/// primary checkpoint or in a file of its own, independently of the architecture.
/// `conditioner2` exists only for SDXL, which conditions on two text towers whose
/// outputs are concatenated. Asking any other family for it is a programming error
/// (`error.NoSuchComponent`), not a missing-weights condition.
/// `decoder2` exists only for MiniMax H3, whose latent is a pair of streams and
/// which therefore has a second VAE (the audio one). Asking any other family for
/// it is `error.NoSuchComponent`, the same as `conditioner2`.
pub const Component = enum { denoiser, conditioner, conditioner2, decoder, decoder2 };

/// Which file a component's weights came from: none (the family has no such
/// component), the primary checkpoint, or the side file the options named.
pub const Source = enum { none, primary, side };
pub const Sources = std.EnumArray(Component, Source);

/// The file a component was read from, for the metadata block: the checkpoint for a
/// bundled one, `side` for a side file, "" when the family has none.
pub fn usedPath(sources: Sources, comp: Component, primary: []const u8, side: []const u8) []const u8 {
    return switch (sources.get(comp)) {
        .none => "",
        .primary => primary,
        .side => side,
    };
}

/// Where a component's weights were found: a store in which it sits at the root
/// (wrapped in a `weights.Prefixed` view when it was nested), plus the file it came
/// from, for the load log.
const Resolved = struct {
    store: weights_mod.WeightStore,
    /// Non-null when a `Prefixed` view had to be created; owned by the Session and
    /// freed in `deinit`.
    view: ?*weights_mod.Prefixed = null,
    from_primary: bool,
};

/// Prefix spellings a component is found under, and tensors that prove it. Both lists
/// are ordered most-specific first, so a bundled checkpoint's nested spelling wins over
/// a bare one that could also match by accident.
///
/// `probes` is a LIST because a component's own tensor names are not the same in
/// every container. A GGUF text encoder is `embed_tokens.weight` where safetensors is
/// `model.embed_tokens.weight`, `canonicalName` strips llama.cpp's `blk.N.` spelling
/// but there is no `model.` to restore, and with one probe a `.gguf` encoder resolved
/// to nothing and reported `ComponentNotInCheckpoint`.
/// The one tensor that says "this is an Anima denoiser", used by BOTH `detectFamily`
/// and `componentSpec` so the two cannot disagree about what identifies this family.
///
/// It is in the LLM adapter, not the trunk. Anima IS Cosmos-Predict2's
/// `MiniTrainDIT`, so every trunk tensor name, `blocks.0.mlp.layer1.weight` included
/// is shared with stock Cosmos, and `model_detection` upgrades `"cosmos_predict2"`
/// to `"anima"` purely on this tensor's presence. A trunk probe would load a Cosmos
/// checkpoint as Anima and then fail on ~100 missing adapter weights.
pub const anima_probe = "llm_adapter.blocks.0.cross_attn.q_proj.weight";

/// The tensor PAIR that says "this is a MiniMax H3 denoiser", used by both
/// `detectFamily` and `componentSpec`, the same sharing the Anima probe exists for.
///
/// ComfyUI's own test is BOTH tensors, and both is what identifies it: a patch
/// projection for each of the two streams is exactly what makes H3 a joint
/// audio-video model rather than a video one. `componentSpec`'s probe list is
/// OR'd (any hit resolves the component), so the AND lives in `detectFamily`.
pub const minimax_h3_video_probe = "video_patch_proj.weight";
pub const minimax_h3_audio_probe = "audio_patch_proj.weight";
pub const minimax_h3_condition_probe = "condition_proj.weight";

/// The tensor PAIR that says "this is a SenseNova U1.5 checkpoint", ComfyUI's own
/// test in `model_detection.py`. The first says the generation vision tower is
/// present, the second that the layers carry their `_mot_gen` copy; a checkpoint
/// with only the understanding half would match neither pair member alone.
pub const sensenova_vision_probe = "fm_modules.vision_model_mot_gen.embeddings.patch_embedding.weight";
pub const sensenova_gen_probe = "language_model.model.layers.0.self_attn.q_proj_mot_gen.weight";

pub const ComponentSpec = struct {
    prefixes: []const []const u8,
    probes: []const []const u8,
    /// The same component saved under diffusers' names: a tensor that proves it, and
    /// the rename back to the names the loader reads.
    diffusers: ?struct { probe: []const u8, rename: weights_mod.Prefixed.Rename } = null,
};

/// A diffusers `AutoencoderKLWan` in the Wan 2.2 layout.
const wan22_diffusers: @FieldType(ComponentSpec, "diffusers") = .{
    .probe = "decoder.up_blocks.0.upsampler.time_conv.weight",
    .rename = wan_vae.wan22FromDiffusers,
};

pub fn componentSpec(fam: Family, comp: Component) error{NoSuchComponent}!ComponentSpec {
    return switch (fam) {
        .krea2 => switch (comp) {
            .denoiser => .{ .prefixes = &.{ "model.diffusion_model.", "" }, .probes = &.{"blocks.0.attn.wq.weight"} },
            // Qwen3-VL's language tower sits under `language_model.` or flat on
            // `model.`; `storeFits` tells it from plain Qwen3-4B by the tower.
            .conditioner => .{ .prefixes = &.{ "text_encoders.", "" }, .probes = &.{ "model.language_model.embed_tokens.weight", "model.embed_tokens.weight", "embed_tokens.weight" } },
            .decoder => .{ .prefixes = &.{ "first_stage_model.", "vae.", "" }, .probes = &.{"decoder.conv1.weight"} },
            .conditioner2, .decoder2 => error.NoSuchComponent,
        },
        .sd15 => switch (comp) {
            .denoiser => .{ .prefixes = &.{ "model.diffusion_model.", "" }, .probes = &.{"input_blocks.0.0.weight"} },
            .conditioner => .{
                // LDM bundle, then a bare HF text-encoder export.
                .prefixes = &.{ "cond_stage_model.transformer.text_model.", "text_model.", "" },
                .probes = &.{"final_layer_norm.weight"},
            },
            .decoder => .{ .prefixes = &.{ "first_stage_model.", "" }, .probes = &.{"decoder.conv_in.weight"} },
            .conditioner2, .decoder2 => error.NoSuchComponent,
        },
        // Z-Image ships as three separate files in the official layout, but the
        // resolver is the same: each component is looked for in the primary
        // checkpoint first and in a side file second.
        //
        // Z-Image's encoder is a plain Qwen3-4B at `model.`, krea2's a
        // Qwen3-VL-4B that may sit there too; they share vocab, width and depth
        // and differ in rope, so `model_spec.storeFits` separates them by the
        // vision tower only the VL one carries.
        .zimage => switch (comp) {
            .denoiser => .{ .prefixes = &.{ "model.diffusion_model.", "" }, .probes = &.{"cap_embedder.1.weight"} },
            .conditioner => .{ .prefixes = &.{ "text_encoders.", "" }, .probes = &.{ "model.embed_tokens.weight", "embed_tokens.weight" } },
            .decoder => .{ .prefixes = &.{ "first_stage_model.", "vae.", "" }, .probes = &.{"decoder.conv_in.weight"} },
            .conditioner2, .decoder2 => error.NoSuchComponent,
        },
        // Mage-Flow ships as three separate files. Its conditioner probe is
        // krea2's, since it IS krea2's Qwen3-VL-4B checkpoint; what separates
        // the two families is the denoiser, never the encoder. The decoder takes
        // TWO probes because two unrelated codecs read this latent (`MageFlowVae`):
        // the Mage-VAE's own encoder tensor, which is also ComfyUI's test for that
        // codec, and the Flux2 anchor's fold BatchNorm. Neither matches a Wan
        // export, and the BatchNorm matches no other `AutoencoderKL`.
        .mageflow => switch (comp) {
            .denoiser => .{ .prefixes = &.{ "model.diffusion_model.", "" }, .probes = &.{mageflow.probe} },
            .conditioner => .{ .prefixes = &.{ "text_encoders.", "" }, .probes = &.{ "model.language_model.embed_tokens.weight", "model.embed_tokens.weight", "embed_tokens.weight" } },
            .decoder => .{ .prefixes = &.{ "first_stage_model.", "vae.", "" }, .probes = &.{ mage_vae.probe, sd_vae.packed_latent_probe } },
            .conditioner2, .decoder2 => error.NoSuchComponent,
        },
        // MOSS-Image decodes Mage-Flow's latent, so it takes both of its codecs.
        // The conditioner probe is a DeltaNet tensor, which only a Qwen3.5 has.
        .moss_image => switch (comp) {
            .denoiser => .{ .prefixes = &.{ "model.diffusion_model.", "" }, .probes = &.{moss_image.probe} },
            .conditioner => .{ .prefixes = &.{ "text_encoders.", "" }, .probes = &.{qwen35_te_probe} },
            .decoder => .{ .prefixes = &.{ "first_stage_model.", "vae.", "" }, .probes = &.{ mage_vae.probe, sd_vae.packed_latent_probe } },
            .conditioner2, .decoder2 => error.NoSuchComponent,
        },
        // Fibo 1.5: SmolLM3 (a Llama-shaped file at `model.`, which the probe's GQA
        // width does not separate from other Llamas; `model_spec` checks the hidden size)
        // and the Wan 2.2 layout's VAE.
        .fibo => switch (comp) {
            .denoiser => .{ .prefixes = &.{ "model.diffusion_model.", "transformer.", "" }, .probes = &.{fibo.probes[0]} },
            .conditioner => .{ .prefixes = &.{ "text_encoders.", "" }, .probes = &.{"model.layers.0.self_attn.k_proj.weight"} },
            .decoder => .{ .prefixes = &.{ "first_stage_model.", "vae.", "" }, .probes = &.{qwen_image21.vae_probe}, .diffusers = wan22_diffusers },
            .conditioner2, .decoder2 => error.NoSuchComponent,
        },
        // Fibo 2.0 reads krea2's Qwen3-VL-4B file and either codec for Mage-Flow's latent.
        .fibo2 => switch (comp) {
            .denoiser => .{ .prefixes = &.{ "model.diffusion_model.", "" }, .probes = &.{fibo2.probe} },
            .conditioner => .{ .prefixes = &.{ "text_encoders.", "" }, .probes = &.{ "model.language_model.embed_tokens.weight", "model.embed_tokens.weight", "embed_tokens.weight" } },
            .decoder => .{ .prefixes = &.{ "first_stage_model.", "vae.", "" }, .probes = &.{ mage_vae.probe, sd_vae.packed_latent_probe } },
            .conditioner2, .decoder2 => error.NoSuchComponent,
        },
        // Qwen-Image 2.1's encoder is a Qwen3-VL like krea2's, at 8B, which width
        // and depth separate. The decoder probe is the Wan 2.2 layout's nested stage,
        // which no Wan 2.1 export has.
        .qwen_image21 => switch (comp) {
            .denoiser => .{ .prefixes = &.{ "model.diffusion_model.", "" }, .probes = &qwen_image21.probes },
            .conditioner => .{ .prefixes = &.{ "text_encoders.", "" }, .probes = &.{ "model.language_model.embed_tokens.weight", "model.embed_tokens.weight", "embed_tokens.weight" } },
            .decoder => .{ .prefixes = &.{ "first_stage_model.", "vae.", "" }, .probes = &.{qwen_image21.vae_probe}, .diffusers = wan22_diffusers },
            .conditioner2, .decoder2 => error.NoSuchComponent,
        },
        // Anima normally BUNDLES its VAE (a single-file checkpoint carrying
        // `first_stage_model.*` alongside `model.diffusion_model.*`) and ships its
        // encoder separately, the opposite split from Z-Image, and the reason
        // `resolveComponent` decides per component rather than per family.
        //
        // The conditioner probe is Z-Image's, not krea2's: Anima's encoder is a
        // plain Qwen3-0.6B, so its language model sits at `model.`, where krea2's
        // Qwen3-VL nests it under `model.language_model.`. The decoder probe is
        // krea2's `decoder.conv1.weight`, the Wan VAE's naming, NOT the
        // `AutoencoderKL` `decoder.conv_in.weight` the SD family and Z-Image use.
        // Those two probes are what stop a wrong side file from being loaded as if
        // it belonged here.
        .anima => switch (comp) {
            // `net.` is a real Anima spelling: base checkpoints store every tensor
            // under it. Omitting it makes `detectFamily` find no adapter and report
            // `error.UnknownArchitecture`, i.e. an error naming the architecture when
            // the problem is the prefix. It is ComfyUI's own third candidate in
            // `unet_prefix_from_state_dict`, tagged there as the cosmos spelling.
            .denoiser => .{ .prefixes = &.{ "model.diffusion_model.", "net.", "" }, .probes = &.{anima_probe} },
            .conditioner => .{ .prefixes = &.{ "text_encoders.", "" }, .probes = &.{ "model.embed_tokens.weight", "embed_tokens.weight" } },
            .decoder => .{ .prefixes = &.{ "first_stage_model.", "vae.", "" }, .probes = &.{"decoder.conv1.weight"} },
            .conditioner2, .decoder2 => error.NoSuchComponent,
        },
        // MiniMax H3 is the one family with two decoders, so it is the only one
        // that answers `decoder2` (its audio VAE). Both VAEs normally ship as
        // side files, and the DiT alone is 21 GB, so a bundled H3 is unlikely,
        // but the resolver decides per component and does not care.
        //
        // The conditioner probe is Z-Image's `model.embed_tokens.weight`, not
        // krea2's `model.language_model.embed_tokens.weight`: H3's Qwen3-VL-32B
        // export puts its language model at `model.` with the vision tower
        // beside it at `visual.`, where krea2's Qwen3-VL nests it a level deeper.
        //
        // The two decoders are told apart by their own tensor names, and neither
        // probe can match the other file: the video VAE is the 3D CNN encoder
        // plus a ViT3D decoder (`decoder.transformer_blocks.*`), the audio VAE a
        // DAC encoder plus BigVGAN (`decoder.conv_pre.weight`). Handing one to
        // the other's slot resolves to nothing and says so.
        .minimax_h3 => switch (comp) {
            .denoiser => .{
                .prefixes = &.{ "model.diffusion_model.", "" },
                .probes = &.{minimax_h3_video_probe},
            },
            .conditioner => .{
                .prefixes = &.{ "text_encoders.", "" },
                .probes = &.{ "model.embed_tokens.weight", "embed_tokens.weight" },
            },
            .decoder => .{
                .prefixes = &.{ "first_stage_model.", "vae.", "" },
                .probes = &.{"decoder.transformer_blocks.0.attn.to_qkv.weight"},
            },
            .decoder2 => .{
                .prefixes = &.{ "audio_vae.", "vae.", "" },
                .probes = &.{"decoder.conv_pre.weight"},
            },
            .conditioner2 => error.NoSuchComponent,
        },
        // The image release: the same encoder, and a VAE whose decoder is
        // single-frame (`model_spec.storeFits` tells it from the video one).
        .minimax_h3_image => switch (comp) {
            .denoiser => .{
                .prefixes = &.{ "model.diffusion_model.", "" },
                .probes = &.{minimax_h3_video_probe},
            },
            .conditioner => .{
                .prefixes = &.{ "text_encoders.", "" },
                .probes = &.{ "model.embed_tokens.weight", "embed_tokens.weight" },
            },
            .decoder => .{
                .prefixes = &.{ "first_stage_model.", "vae.", "" },
                .probes = &.{"decoder.transformer_blocks.0.attn.to_qkv.weight"},
            },
            .conditioner2, .decoder2 => error.NoSuchComponent,
        },
        // SDXL bundles its two towers under `conditioner.embedders.{0,1}`, and the two
        // are spelled differently *within one file*: embedder 0 is a `transformers`
        // CLIPTextModel, embedder 1 an OpenCLIP tower. Hence the different probes.
        .sdxl => switch (comp) {
            .denoiser => .{ .prefixes = &.{ "model.diffusion_model.", "" }, .probes = &.{"input_blocks.0.0.weight"} },
            .conditioner => .{
                .prefixes = &.{ "conditioner.embedders.0.transformer.text_model.", "text_model.", "" },
                .probes = &.{"final_layer_norm.weight"},
            },
            .conditioner2 => .{
                .prefixes = &.{ "conditioner.embedders.1.model.", "" },
                .probes = &.{"ln_final.weight"},
            },
            .decoder => .{ .prefixes = &.{ "first_stage_model.", "" }, .probes = &.{"decoder.conv_in.weight"} },
            .decoder2 => error.NoSuchComponent,
        },
        // SenseNova has no side components at all. The prompt is encoded by the
        // trunk's own understanding half, so the "conditioner" is the same file
        // resolved a second time, and the canvas is already RGB, so there is no
        // decoder to resolve. The `denoiser` prefix list is ComfyUI's
        // `unet_prefix_from_state_dict` answer for it: top level, no prefix, with
        // the LDM spelling kept for a repackaged checkpoint.
        .sensenova => switch (comp) {
            .denoiser => .{
                .prefixes = &.{ "model.diffusion_model.", "" },
                .probes = &.{sensenova_vision_probe},
            },
            .conditioner => .{
                .prefixes = &.{ "model.diffusion_model.", "" },
                .probes = &.{"language_model.model.embed_tokens.weight"},
            },
            .conditioner2, .decoder, .decoder2 => error.NoSuchComponent,
        },
        // Like SenseNova: the LM encodes the prompt and the canvas is RGB.
        .beers => switch (comp) {
            .denoiser => .{ .prefixes = &.{""}, .probes = &.{beers.gate_probe} },
            .conditioner => .{ .prefixes = &.{""}, .probes = &.{"model.language_model.embed_tokens.weight"} },
            .conditioner2, .decoder, .decoder2 => error.NoSuchComponent,
        },
        // The language model reads the prompt itself, so like SenseNova the
        // "conditioner" is the primary file again. The decoder is the L24SQ ViT's
        // safetensors, whose encoder half it never loads.
        .nemotron_image => switch (comp) {
            .denoiser => .{ .prefixes = &.{""}, .probes = &.{"layers.0.ssm_in.weight"} },
            // A tensor only a Nemotron-H has: every LLM has an embedding table.
            .conditioner => .{ .prefixes = &.{""}, .probes = &.{"layers.0.ssm_in.weight"} },
            .decoder => .{ .prefixes = &.{""}, .probes = &.{ "quantize.embedding.weight", "decoder.conv_out.weight" } },
            .conditioner2, .decoder2 => error.NoSuchComponent,
        },
    };
}

/// Resolve where a component's weights are, with the precedence the CLI promises:
///
/// 1. An explicitly given path wins. If the user passed `--text-encoder` or
///    `--vae`, that file is used even when the primary checkpoint also carries one,
///    overriding a bundled component is the whole reason to pass the flag.
/// 2. Otherwise the primary checkpoint's own copy, then a defaulted side file, else
///    `error.ComponentNotInCheckpoint`.
///
/// Either way the component may sit under a prefix, and either way the loader is
/// handed a store in which it sits at the root (see `weights.Prefixed`), so no loader
/// needs to know which spelling it came from.
fn resolveComponent(
    gpa: std.mem.Allocator,
    fam: Family,
    comp: Component,
    primary: weights_mod.WeightStore,
    side: ?weights_mod.WeightStore,
    side_is_explicit: bool,
) !Resolved {
    const spec = try componentSpec(fam, comp);

    // Order of preference: an explicitly requested file, then the primary checkpoint's
    // own copy, then a defaulted side file. So `--vae x` overrides a bundled VAE, a
    // bundled VAE beats the built-in default path, and nothing silently wins over an
    // explicit request.
    var candidates: [3]?weights_mod.WeightStore = .{ null, null, null };
    var n: usize = 0;
    if (side_is_explicit) {
        if (side) |st| {
            candidates[n] = st;
            n += 1;
        }
    }
    const primary_at = n;
    candidates[n] = primary;
    n += 1;
    if (!side_is_explicit) {
        if (side) |st| {
            candidates[n] = st;
            n += 1;
        }
    }

    for (candidates[0..n], 0..) |maybe, ci| {
        const store = maybe.?;
        const from_primary = ci == primary_at;
        for (spec.prefixes) |pfx| {
            var buf: [256]u8 = undefined;
            var hit = false;
            for (spec.probes) |probe| {
                if (pfx.len + probe.len > buf.len) continue;
                @memcpy(buf[0..pfx.len], pfx);
                @memcpy(buf[pfx.len..][0..probe.len], probe);
                if (store.get(buf[0 .. pfx.len + probe.len]) != null) {
                    hit = true;
                    break;
                }
            }
            if (!hit) continue;

            if (pfx.len == 0) return .{ .store = store, .from_primary = from_primary };
            const view = try gpa.create(weights_mod.Prefixed);
            errdefer gpa.destroy(view);
            view.* = try weights_mod.Prefixed.init(gpa, store, pfx);
            return .{ .store = view.store(), .view = view, .from_primary = from_primary };
        }
        const d = spec.diffusers orelse continue;
        for (spec.prefixes) |pfx| {
            var buf: [256]u8 = undefined;
            if (pfx.len + d.probe.len > buf.len) continue;
            @memcpy(buf[0..pfx.len], pfx);
            @memcpy(buf[pfx.len..][0..d.probe.len], d.probe);
            if (store.get(buf[0 .. pfx.len + d.probe.len]) == null) continue;
            const view = try gpa.create(weights_mod.Prefixed);
            errdefer gpa.destroy(view);
            view.* = try weights_mod.Prefixed.initRenamed(gpa, store, pfx, d.rename);
            return .{ .store = view.store(), .view = view, .from_primary = from_primary };
        }
    }
    // Silent: a resolver that both returns a typed error and logs makes every caller's
    // own diagnostic a duplicate, and makes a test of the error path noisy (this suite
    // treats stderr from a passing test as a failure). `reportResolve` is the reporting
    // wrapper the loading paths use.
    return error.ComponentNotInCheckpoint;
}

/// The denoiser's tensors at the root of the returned store, whatever prefix the file
/// nests them under (`componentSpec`'s list for the family).
///
/// For the CLI device checks, which load a model straight from a container and so would
/// otherwise see prefixed names and report `MissingTensor` on any checkpoint whose layout
/// is not the bare one. They must resolve the way a render does, from the SAME prefix
/// list: a second copy of it is what made a `net.`-prefixed Anima load in one path and
/// not the other. Allocations live in `gpa` and must outlive the store.
pub fn denoiserStoreIn(gpa: std.mem.Allocator, store: weights_mod.WeightStore) !weights_mod.WeightStore {
    const fam = try detectFamily(store);
    const r = try resolveComponent(gpa, fam, .denoiser, store, null, false);
    return r.store;
}

/// `resolveComponent` plus the diagnostic. The load paths use this; tests of the
/// resolution rules use the silent form.
fn reportResolve(
    gpa: std.mem.Allocator,
    fam: Family,
    comp: Component,
    primary: weights_mod.WeightStore,
    side: ?weights_mod.WeightStore,
    side_is_explicit: bool,
    side_path: []const u8,
) !Resolved {
    const r = resolveComponent(gpa, fam, comp, primary, side, side_is_explicit) catch |err| {
        if (err == error.ComponentNotInCheckpoint) std.log.err(
            "{t} not found: the checkpoint has no '{s}' under any known prefix, and '{s}' does not supply one either",
            .{ comp, (try componentSpec(fam, comp)).probes[0], side_path },
        );
        return err;
    };

    // Qwen3-VL-4B and plain Qwen3-4B share vocab, width, depth and head counts,
    // so no shape refuses the wrong one and the render comes back coherent and
    // prompt-WRONG. `Config.resolvePrefix` catches it on a safetensors file by
    // leaving the load to fail on `model.language_model.`, but a GGUF names its
    // tensors bare, so that guard cannot fire and the file simply loads.
    //
    // A warning rather than an error: an explicit `--text-encoder` is documented
    // to win, and the catalog already screens this out for anything picked from
    // a menu (`model_spec.storeFits`).
    if (comp == .conditioner) {
        if (encoderConfigFor(fam)) |cfg| {
            if (qwen3.runRopeTheta(r.store)) |got| {
                if (got != cfg.rope_theta) std.log.warn(
                    "text encoder runs at rope_theta {d} but {t} was trained against {d}: most " ++
                        "likely a plain Qwen3 where a Qwen3-VL is wanted, which loads cleanly " ++
                        "because they share width and depth. It still follows the prompt, in a " ++
                        "different style and needing more steps to converge.",
                    .{ got, fam, cfg.rope_theta },
                );
            }
        }
    }
    return r;
}

/// The Qwen3 configuration a family's conditioner should be, or null for the
/// families whose encoder is not a Qwen3.
fn encoderConfigFor(fam: Family) ?qwen3.Config {
    return switch (fam) {
        .krea2, .mageflow, .fibo2 => qwen3.Config.vl_4b,
        .fibo => qwen3.Config.smollm3_3b,
        .qwen_image21 => qwen3.Config.vl_8b,
        .zimage => qwen3.Config.qwen3_4b,
        .anima => qwen3.Config.qwen3_0_6b,
        .sd15, .sdxl, .sensenova, .minimax_h3, .minimax_h3_image, .moss_image, .nemotron_image, .beers => null,
    };
}

/// Which architecture a session is running.
///
/// The engine started as a krea2 pipeline and the stage API (`encode` -> `denoiser` ->
/// `predict` -> `decode`) turned out to be the right shape for both families, so the
/// generalization is a tagged union *inside* `Session` rather than a second pipeline:
/// callers, including ggufy's whole measurement ladder, are unchanged.
///
/// The two families differ in what a "step" means, and `sampler.zig` documents
/// it: krea2 predicts a velocity on a continuous flow-matching schedule, SD predicts
/// eps on a discrete ladder, is conditioned on a timestep *index*, and needs its input
/// pre-scaled. What makes one API cover both is that the Euler step consumes the same
/// quantity either way, for eps-prediction the trajectory derivative *is* eps.
pub const Family = enum {
    krea2,
    sd15,
    sdxl,
    /// Z-Image (`NextDiT`), the architecture "zit" checkpoints use. Flow matching
    /// like krea2, and it shares krea2's Qwen3-4B text encoder body, but a
    /// different tap, a different RoPE theta, a 16-channel `AutoencoderKL` rather
    /// than the Wan VAE, and its own 1000-rung sigma table. See `models/zimage.zig`.
    zimage,
    /// Anima, Cosmos-Predict2's `MiniTrainDIT` plus an `llm_adapter`. Flow matching
    /// like krea2 and Z-Image, and it uses krea2's Wan 2.1 VAE and latent
    /// statistics; what is new is a Qwen3-0.6B encoder whose states feed the
    /// adapter rather than the denoiser directly, and a second (T5) tokenization of
    /// the prompt that indexes the adapter's own embedding. Its sigma table is
    /// bit-identical to Z-Image's, but the timestep handed to the model is the sigma
    /// itself rather than `(1 - sigma) * 1000`. See `models/anima.zig`.
    anima,
    /// MiniMax H3, the first family that is not a still-image model: video and
    /// stereo audio denoised JOINTLY in one packed token sequence, on two
    /// different sigma schedules. Its latent is a pair of streams, its text
    /// encoder is a Qwen3-VL-32B truncated to 50 layers, and it has two decoders
    /// (a ViT3D video VAE and a BigVGAN audio VAE) rather than one. See
    /// `models/minimax_h3.zig`.
    minimax_h3,
    /// MiniMax-H3-Image: the H3 trunk with the audio stream removed, denoising one
    /// latent frame packed as `[text | reference images | image]`, with a PDD bank of
    /// output heads distilled on a sigma grid the checkpoint declares (which is also
    /// its sigma table). Same text encoder; its own VAE pairs H3's encoder with a
    /// single-frame ViT decoder. Shares `MiniMaxH3Models` with `minimax_h3`.
    minimax_h3_image,
    /// SenseNova U1.5, the first family with neither a VAE nor a separate text
    /// encoder. One Qwen3-shaped 8B trunk carries two weight copies per layer:
    /// the prompt runs the base copy and leaves a KV cache, and the canvas, in
    /// PIXEL space at 32 px per token, runs the `_mot_gen` copy against it. Flow
    /// matching like krea2, but the head predicts x0 and the initial noise is
    /// scaled by the token count. See `models/sensenova.zig`.
    sensenova,
    /// Mage-Flow, a 12-block DOUBLE-stream MMDiT: text and image tokens keep
    /// their own modulation and MLP and meet only inside the attention, which no
    /// other family here does. It shares krea2's Qwen3-VL-4B checkpoint and even
    /// its prompt template, but reads ONE normalized final hidden state where
    /// krea2 reads a 12-layer stack. Its VAE is neither of the two in this tree:
    /// a one-step diffusion codec at 128 channels and 16x, so a token is one
    /// latent pixel and the latent format is the identity. See
    /// `models/mageflow.zig` and `models/mage_vae.zig`.
    mageflow,
    /// MOSS-Image, a 42-block SINGLE-stream DiT over Mage-Flow's latent (Flux 2's
    /// 128 channels at 16x, either codec), patch 1, one modulation shared by
    /// every block. Its encoder is Qwen3.5-9B, the hybrid DeltaNet LLM, read as
    /// its final normed state over a template ending in an open think block.
    /// See `models/moss_image.zig`.
    moss_image,
    /// Qwen-Image 2.1, a 32-block single-stream BLOCK-CAUSAL DiT, patch 1 on a
    /// 64-channel latent at 16x: the prompt (with any reference latents spliced in)
    /// is a causal prefix modulated at t = 0 and the target attends to all of it.
    /// Its encoder is Qwen3-VL-8B's last state, unnormed; its VAE is the Wan 2.2
    /// layout at temporal kernel 1 and decodes RGBA. Sampled on diffusers' own
    /// schedule, not ComfyUI's, with the flux shift resolved per render from the
    /// target's token count. See `models/qwen_image21.zig`.
    qwen_image21,
    /// Fibo 2.0 (Bria), a 44-block single-stream DiT on Mage-Flow's latent (Flux 2's 128
    /// channels at 16x), patch 1. Krea2's Qwen3-VL-4B, read at fifteen layers, feeds a
    /// Perceiver whose gist tokens lead the sequence and five cross-attending injection
    /// blocks; a JSON caption is rewritten before encoding. See `models/fibo2.zig`.
    fibo2,
    /// Fibo 1.5 (Bria FIBO 1.x), a Flux-style MMDiT (8 double, 38 single blocks) on the
    /// Wan 2.2 TI2V VAE's 48-channel latent at 16x, patch 1, conditioned on every hidden
    /// state of SmolLM3-3B over the raw prompt. Sampled on diffusers' schedule (ComfyUI
    /// has no model for it). See `models/fibo.zig`.
    fibo,
    /// Nemotron-Labs-Image, the first family that does not denoise: a Nemotron-H
    /// language model (the GGUF) writes the image as rows of codebook tokens and the
    /// L24SQ ViT (the side file, in the VAE slot) decodes them. No steps, CFG, sampler
    /// or latent; its render is `Session.generateNemotronImage`, not the stage loop.
    /// See `models/nemotron_image.zig`.
    nemotron_image,
    /// Beers (ERNIE's Cheers v2), a Qwen3-VL-4B that both chats and paints. Pixel space
    /// at 16 px per cell: the canvas runs through the model's own vision tower into the
    /// LM behind a prefilled prompt, and three heads read the LM's image rows back out
    /// as an x0 prediction. Sampled on its own kappa schedule. See `models/beers.zig`.
    beers,

    /// Whether this family runs the `sd_unet` / `sd_vae` / CLIP stack, i.e. whether
    /// `Session.sd()` returns a model set. SD1.5 and SDXL differ only in configuration
    /// and in SDXL's second text tower, so nearly every stage is shared.
    pub fn isSd(self: Family) bool {
        return self == .sd15 or self == .sdxl;
    }

    /// Whether this architecture takes a LoRA sidecar in THIS build. A family
    /// without one refuses a LoRA at load rather than ignoring it, so a UI asks
    /// before drawing the control.
    pub fn supportsLora(self: Family) bool {
        return switch (self) {
            .minimax_h3, .minimax_h3_image, .sensenova, .krea2, .zimage, .anima, .mageflow, .moss_image, .qwen_image21, .fibo2, .fibo, .sd15, .sdxl => true,
            .nemotron_image, .beers => false,
        };
    }

    /// Whether the render is written token by token rather than denoised: no steps,
    /// CFG, sampler, schedule, latent or LoRA, and a temperature instead.
    pub fn isAutoregressive(self: Family) bool {
        return self == .nemotron_image;
    }

    /// The patch-2 denoisers (krea2, Z-Image, Anima, H3) fold 2x2 latent cells into
    /// one token, so their latent has to be even; the SD UNets take any latent size.
    pub fn latentMustBeEven(self: Family) bool {
        return switch (self) {
            // Qwen-Image 2.1 is patch 1, but diffusers rounds the image to 32 px.
            .krea2, .zimage, .anima, .minimax_h3, .minimax_h3_image, .qwen_image21 => true,
            // A cell is 16 px and the tower merges 2x2 cells into one LM row.
            .beers => true,
            // SenseNova's canvas is pixels, and it is padded to 32 px per axis by
            // the model itself, so "even" is not the constraint here; `latentShape`
            // rounds to `tokenPx` instead. Mage-Flow is patch 1: a token IS a
            // latent cell, so there is nothing to pack and no parity to keep.
            // MOSS-Image is patch 1 on the same latent.
            .sd15, .sdxl, .sensenova, .mageflow, .moss_image, .fibo2, .fibo, .nemotron_image => false,
        };
    }

    /// The pixel multiple a render size must be, given the pixels per latent
    /// cell: two cells where the patch folds 2x2 cells into one token.
    pub fn pixelMultiple(self: Family, px_per_lat: usize) usize {
        return if (self.latentMustBeEven()) @max(8, 2 * px_per_lat) else 8;
    }

    /// Image pixels per latent cell for the family's release checkpoints, for a
    /// caller with no session (`Session.spatialDownscale` reads the loaded VAE).
    pub fn spatialScale(self: Family) usize {
        return switch (self) {
            .krea2, .anima => wan_vae.spatial_scale,
            .zimage => zimage.spatial_scale,
            .sd15, .sdxl => sd_vae.spatial_scale,
            .minimax_h3, .minimax_h3_image => minimax_h3.spatial_downscale,
            .sensenova => sensenova.spatial_scale,
            .mageflow, .moss_image, .qwen_image21, .fibo2 => mage_vae.spatial_scale,
            .fibo => fibo.spatial_scale,
            .nemotron_image => nemotron_image.patch,
            .beers => beers.cell_px,
        };
    }

    /// Whether `encode` runs the denoiser's own weights, so swapping the denoiser
    /// store changes the conditioning too.
    pub fn conditionsFromDenoiser(self: Family) bool {
        return switch (self) {
            .sensenova, .nemotron_image, .beers => true,
            .krea2, .zimage, .anima, .sd15, .sdxl, .mageflow, .minimax_h3, .minimax_h3_image, .moss_image, .qwen_image21, .fibo2, .fibo => false,
        };
    }

    /// Whether a render is a clip rather than a single image, i.e. whether the
    /// caller gets a `Clip` out of `decode` instead of an `Image`.
    pub fn isVideo(self: Family) bool {
        return switch (self) {
            .minimax_h3 => true,
            .krea2, .zimage, .anima, .sd15, .sdxl, .sensenova, .mageflow, .minimax_h3_image, .moss_image, .qwen_image21, .fibo2, .fibo, .nemotron_image, .beers => false,
        };
    }

    /// Whether the latent carries an audio stream alongside the visual one, so
    /// the sampler steps both and `decode` produces a soundtrack.
    pub fn hasAudio(self: Family) bool {
        return switch (self) {
            .minimax_h3 => true,
            .krea2, .zimage, .anima, .sd15, .sdxl, .sensenova, .mageflow, .minimax_h3_image, .moss_image, .qwen_image21, .fibo2, .fibo, .nemotron_image, .beers => false,
        };
    }
};

/// krea2: three separate checkpoints (encoder, DiT, VAE).
pub const Krea2Models = struct {
    tok: tokenizer_mod.Tokenizer,
    /// Null when the conditioner came out of the primary checkpoint.
    enc_st: ?Container,
    enc: qwen3.TextEncoder,
    dit_st: Container,
    dit: dit_mod.DiT,
    /// Null when the decoder came out of the primary checkpoint.
    vae_st: ?Container,
    vae: wan_vae.Decoder,
    /// Prefix views, when a component was nested inside its container.
    enc_view: ?*weights_mod.Prefixed,
    vae_view: ?*weights_mod.Prefixed,
};

/// The SD family (SD1.5 and SDXL): one LDM single-file checkpoint normally holds every
/// model, but the denoiser may come from a *different* file than the conditioner and
/// decoder, which is the case that matters here: ggufy writes a GGUF containing only the
/// UNet (with the container prefix stripped), so a quantized arm is measured with CLIP
/// and the VAE loaded from the original checkpoint.
///
/// One struct for both architectures, because they differ only in `Config`s and in
/// SDXL's second text tower, so `denoiser`, `predict`, `decode` and teardown are shared
/// verbatim rather than duplicated per family.
pub const SdModels = struct {
    tok: clip_tok.Tokenizer,
    unet_st: Container,
    /// Null when that component came out of the primary checkpoint.
    enc_st: ?Container,
    enc2_st: ?Container,
    vae_st: ?Container,
    clip: clip_text.TextEncoder,
    /// SDXL's OpenCLIP bigG tower. Null for SD1.5.
    clip_g: ?clip_text.TextEncoder,
    unet: sd_unet.UNet,
    vae: sd_vae.Decoder,
    clip_view: ?*weights_mod.Prefixed,
    clip_g_view: ?*weights_mod.Prefixed,
    vae_view: ?*weights_mod.Prefixed,
    /// The full per-training-step sigma ladder, for the sigma -> timestep inverse a
    /// teacher-forced (off-schedule) sigma needs. Built once.
    sigma_ladder: []f32,
    /// `z_empty` for each tower, the empty prompt's hidden rows at the same capture
    /// layer the conditioning is taken from, which is the reference point attention
    /// weighting interpolates away from (`clip_text.applyWeights`).
    ///
    /// Cached because it depends only on the tower, while `encode` is called at least
    /// twice per image (positive and negative) and a render often reuses a prompt. Filled
    /// lazily, so an unweighted prompt never pays for it at all.
    empty_ref: ?[]f32 = null,
    empty_ref_g: ?[]f32 = null,
    /// Where each tower was resolved from at load, so a LoRA's key map reaches
    /// the same tensors: the primary checkpoint, or its own side file.
    clip_from_primary: bool = true,
    clip_g_from_primary: bool = true,
    /// The LoRA sidecars, or null. Heap-held: the models point into it.
    lora: ?*SdStacks = null,
};

/// The SD family's LoRA sidecars, one stack per component (UNet, CLIP-L, CLIP-G):
/// CLIP-L and an HF-named CLIP-G share every tensor name, so one index would
/// collide. A file sits at the same index in all three, with an empty sidecar where
/// it patches nothing, so one dial addresses it everywhere.
const SdStacks = struct {
    stacks: [3]lora_mod.Stack = .{ .{}, .{}, .{} },

    fn deinit(self: *SdStacks, gpa: std.mem.Allocator) void {
        for (&self.stacks) |*st| st.deinit(gpa);
    }

    fn bytes(self: *const SdStacks) usize {
        var n: usize = 0;
        for (&self.stacks) |*st| n += st.bytes();
        return n;
    }
};

/// A merged LoRA stack and the component views its overlays read, for
/// `SdMergeCheck`, the merge kept as a reference the sidecar is checked against.
const SdLora = struct {
    merged: lora_sd.Merged,
    views: [3]?*weights_mod.Prefixed = .{ null, null, null },

    fn deinit(self: *SdLora, gpa: std.mem.Allocator) void {
        self.merged.deinit(gpa);
        for (self.views) |v| if (v) |p| {
            p.deinit(gpa);
            gpa.destroy(p);
        };
        self.* = undefined;
    }
};

/// The SD merge straight off a bundled checkpoint, with no model loaded: what
/// `lora-merge-check` reports coverage and cost from. Every component is taken
/// from `ck` itself.
pub const SdMergeCheck = struct {
    family: Family,
    lora: SdLora,

    pub fn init(gpa: std.mem.Allocator, io: std.Io, ck: *const Container, files: []const lora_sd.File) !SdMergeCheck {
        const primary = ck.store();
        const fam = try detectFamily(primary);
        if (!fam.isSd()) return error.UnsupportedCheckpoint;
        var out: SdMergeCheck = .{ .family = fam, .lora = .{ .merged = undefined } };
        errdefer for (out.lora.views) |v| if (v) |p| {
            p.deinit(gpa);
            gpa.destroy(p);
        };
        var stores: [3]?weights_mod.WeightStore = .{ null, null, null };
        for ([_]Component{ .denoiser, .conditioner, .conditioner2 }, 0..) |comp, ci| {
            if (comp == .conditioner2 and fam != .sdxl) continue;
            const r = resolveComponent(gpa, fam, comp, primary, null, false) catch |err| switch (err) {
                error.ComponentNotInCheckpoint => continue,
                else => return err,
            };
            out.lora.views[ci] = r.view;
            stores[ci] = r.store;
        }
        out.lora.merged = try lora_sd.merge(gpa, io, .{
            .unet = stores[0] orelse return error.ComponentNotInCheckpoint,
            .unet_cfg = sdConfigs(fam).unet,
            .clip_l = stores[1],
            .clip_l_layers = clip_text.clip_l.layers,
            .clip_g = stores[2],
            .clip_g_layers = clip_text.clip_g.layers,
            .clip_g_hidden = clip_text.clip_g.hidden,
        }, files);
        return out;
    }

    pub fn deinit(self: *SdMergeCheck, gpa: std.mem.Allocator) void {
        self.lora.deinit(gpa);
    }
};

/// Z-Image: a denoiser-only checkpoint plus Qwen3-4B and the 16-channel Flux VAE,
/// each normally in a file of its own, the shape the official ComfyUI template
/// distributes it in. Structurally krea2's set with two of the three models swapped.
/// Either codec Mage-Flow's 128-channel 16x latent can be read by.
///
/// Mage-VAE was DISTILLED against the Flux 2 VAE's latent space, so the two are
/// interchangeable here: same space, unrelated architectures. Which one a file holds
/// is read off the file, and a workflow is as likely to name one as the other.
///
/// Only the distilled codec can ENCODE. `sd_vae` is a decoder, so reference images
/// (Mage-Flow-EDIT) need that arm; text-to-image works through either.
pub const MageFlowVae = union(enum) {
    /// `models/mage_vae.zig`: the one-step diffusion codec, natively 128ch at 16x.
    distilled: mage_vae.MageVae,
    /// Flux 2's `AutoencoderKL`, 32ch at 8x under `sd_vae.PackedLatent`'s 2x2 fold.
    anchor: sd_vae.Decoder,

    pub fn deinit(self: *MageFlowVae) void {
        switch (self.*) {
            inline else => |*v| v.deinit(),
        }
    }
};

/// Mage-Flow: three separate files, like Z-Image. The encoder is krea2's
/// Qwen3-VL-4B checkpoint read at a different tap, and the decoder is either
/// codec for its latent space (`MageFlowVae`).
pub const MageFlowModels = struct {
    tok: tokenizer_mod.Tokenizer,
    /// Null when that component came out of the primary checkpoint.
    enc_st: ?Container,
    enc: qwen3.TextEncoder,
    dit_st: Container,
    dit: mageflow.DiT,
    vae_st: ?Container,
    vae: MageFlowVae,
    /// Prefix views, when a component was nested inside its container.
    enc_view: ?*weights_mod.Prefixed,
    vae_view: ?*weights_mod.Prefixed,
    /// The Qwen3-VL-4B vision tower, loaded on first reference use (the edit
    /// path) and null for text-to-image. It sits inside the TEXT ENCODER's own
    /// file, beside the language model, so it costs nothing to skip.
    vit: ?minimax_h3_vit.Vit = null,
};

/// MOSS-Image: three separate files. The encoder is a Qwen3.5 on the host for
/// now, the decoder either codec for Mage-Flow's latent.
pub const MossImageModels = struct {
    enc_st: ?Container,
    enc: moss_image_text.Encoder,
    dit_st: Container,
    dit: moss_image.DiT,
    vae_st: ?Container,
    vae: MageFlowVae,
    enc_view: ?*weights_mod.Prefixed,
    vae_view: ?*weights_mod.Prefixed,
};

/// Fibo 2.0: three separate files. The encoder is krea2's Qwen3-VL-4B checkpoint at
/// Fibo's fifteen taps, the decoder either codec for Mage-Flow's latent.
pub const Fibo2Models = struct {
    tok: tokenizer_mod.Tokenizer,
    enc_st: ?Container,
    enc: qwen3.TextEncoder,
    dit_st: Container,
    dit: fibo2.DiT,
    vae_st: ?Container,
    vae: MageFlowVae,
    enc_view: ?*weights_mod.Prefixed,
    vae_view: ?*weights_mod.Prefixed,
};

/// Fibo 1.5: three files (DiT, SmolLM3-3B, the Wan 2.2 TI2V VAE).
pub const FiboModels = struct {
    tok: tokenizer_mod.Tokenizer,
    enc_st: ?Container,
    enc: qwen3.TextEncoder,
    dit_st: Container,
    dit: fibo.DiT,
    vae_st: ?Container,
    vae: wan_vae.Decoder,
    enc_view: ?*weights_mod.Prefixed,
    vae_view: ?*weights_mod.Prefixed,
};

/// Qwen-Image 2.1: three separate files (DiT, Qwen3-VL-8B, the RGBA Wan 2.2 VAE).
pub const QwenImage21Models = struct {
    tok: tokenizer_mod.Tokenizer,
    enc_st: ?Container,
    enc: qwen3.TextEncoder,
    dit_st: Container,
    dit: qwen_image21.DiT,
    vae_st: ?Container,
    vae: wan_vae.Decoder,
    enc_view: ?*weights_mod.Prefixed,
    vae_view: ?*weights_mod.Prefixed,
};

pub const ZImageModels = struct {
    tok: tokenizer_mod.Tokenizer,
    /// Null when that component came out of the primary checkpoint.
    enc_st: ?Container,
    enc: qwen3.TextEncoder,
    dit_st: Container,
    dit: zimage.DiT,
    vae_st: ?Container,
    vae: sd_vae.Decoder,
    /// Prefix views, when a component was nested inside its container.
    enc_view: ?*weights_mod.Prefixed,
    vae_view: ?*weights_mod.Prefixed,
};

/// Anima: a denoiser checkpoint that normally BUNDLES its VAE under
/// `first_stage_model.*` (byte-for-byte the stock Qwen-Image VAE) plus a side-file
/// Qwen3-0.6B encoder.
/// Two tokenizers, because the prompt is tokenized twice, see `models/anima.zig`.
pub const AnimaModels = struct {
    /// Qwen2 BPE, for the encoder branch. The same vocabulary krea2 and Z-Image use.
    tok: tokenizer_mod.Tokenizer,
    /// SentencePiece Unigram, for the `llm_adapter`'s own embedding.
    t5: t5_tokenizer.Tokenizer,
    /// Null when that component came out of the primary checkpoint.
    enc_st: ?Container,
    enc: qwen3.TextEncoder,
    dit_st: Container,
    dit: anima.DiT,
    vae_st: ?Container,
    /// krea2's decoder, verbatim: the Wan 2.1 VAE.
    vae: wan_vae.Decoder,
    /// Prefix views, when a component was nested inside its container.
    enc_view: ?*weights_mod.Prefixed,
    vae_view: ?*weights_mod.Prefixed,
};

/// MiniMax H3: a 21 GB int8 DiT, a Qwen3-VL-32B encoder truncated to 50 layers,
/// and TWO decoders, because the latent is a pair of streams.
///
/// Being built out. Today this carries only what the denoiser checkpoint states
/// about itself, which is what `Session.latentShape` needs to size a render. The
/// trunk, the encoder and the two VAEs land on top of it.
pub const MiniMaxH3Models = struct {
    /// Qwen2 BPE, the same vocabulary krea2 and Z-Image use. H3's presentation is
    /// NOT chat-templated: raw prompt text with vision blocks spliced in.
    tok: tokenizer_mod.Tokenizer,
    /// Null when that component came out of the primary checkpoint.
    enc_st: ?Container,
    enc: qwen3.TextEncoder,
    dit_st: Container,
    dit: minimax_h3.DiT,
    /// The two decoders. Both normally ship as side files; the DiT alone is
    /// 21 GB, so a bundled H3 is unlikely but the resolver does not care.
    vae_st: ?Container,
    vae: minimax_h3_vae.VideoDecoder,
    audio_st: ?Container,
    /// Null for MiniMax-H3-Image, which has no audio stream.
    audio: ?minimax_h3_audio.AudioDecoder,
    /// The BigVGAN's permuted device weights, built on first device decode. 135 MB
    /// of host memory, so a render that never reaches the audio stage skips it.
    audio_cu: ?minimax_h3_audio_cuda.Session = null,
    /// The Qwen3-VL vision tower, from the text encoder's own `visual.` prefix.
    /// Loaded only when a render actually references a picture: it is ~350 MB of
    /// the 27 GB encoder file and t2va never touches it.
    vit: ?minimax_h3_vit.Vit = null,
    /// The video VAE's ENCODE side, from the VAE store. Same reasoning: only a
    /// reference or a keyframe needs it.
    venc: ?minimax_h3_vae_encode.VideoEncoder = null,
    /// The audio VAE's ENCODE side, from the audio store. Only a reference
    /// soundtrack needs it, and it is loaded separately from `venc` because a
    /// silent reference video needs one and not the other.
    aenc: ?minimax_h3_audio_encode.AudioEncoder = null,
    /// The audio encoder's permuted device weights, built on first device encode.
    aenc_cu: ?minimax_h3_audio_encode_cuda.Session = null,
    /// The same for the video encoder.
    venc_cu: ?minimax_h3_vae_encode_cuda.Session = null,
    enc_view: ?*weights_mod.Prefixed,
    vae_view: ?*weights_mod.Prefixed,
    audio_view: ?*weights_mod.Prefixed,
};

/// SenseNova U1.5: one file, one model. There is no side encoder and no VAE, so
/// the set is a tokenizer and the trunk, and `enc_st` / `vae_st` have no analogue.
pub const SenseNovaModels = struct {
    /// Qwen2 BPE over the QWEN2.5 merge table, plus SenseNova's own image tokens.
    tok: tokenizer_mod.Tokenizer,
    dit_st: Container,
    dit: sensenova.Model,
};

/// Beers: one file holds the LM, the vision tower and the heads; the tokenizer is
/// Qwen3's own.
pub const BeersModels = struct {
    tok: tokenizer_mod.Tokenizer,
    dit_st: Container,
    dit: beers.Model,
};

/// Nemotron-Labs-Image: the GGUF language model with its tokenizer and template, and
/// the decoder from the side file. The device LM is built on the first render and kept.
pub const NemotronImageModels = struct {
    dit_st: Container,
    lm: nemotron_h.Model,
    tok: tokenizer_mod.Tokenizer,
    tmpl: chat_template.ChatTemplate,
    vocab: nemotron_image.Vocab,
    vae_st: ?Container,
    vae_view: ?*weights_mod.Prefixed,
    decoder: l24sq_vit.Model,
    /// The device LM, kept between renders with its weights resident.
    cuda_lm: ?nemotron_h_cuda.CudaLM = null,
    decode_need: l24sq_vit_cuda.Need = .{},
};

/// Live previews of a Nemotron render on CUDA: the finished rows decoded as a shorter
/// image, the rows still to come left black. Spaced so previews take at most a tenth of
/// the render: after one that took t, including putting back what the LM lent it, the
/// next waits for 9t of writing.
const NemotronPreview = struct {
    session: *Session,
    be: *cuda.Backend,
    width: usize,
    height: usize,
    canvas: []u8 = &.{},
    next_ns: i96 = 0,
    off: bool = false,

    fn deinit(self: *NemotronPreview) void {
        self.session.gpa.free(self.canvas);
    }

    /// The preview after `done` rows, or null when none is due or previews are off.
    fn take(self: *NemotronPreview, opts: *const Options, done: usize, codes: []const u32) ?Preview {
        if (self.off) return null;
        const method: u8 = if (opts.preview_live) |lp| lp.method.load(.acquire) else @intFromBool(opts.preview);
        if (method == 0) return null;
        const io = self.session.io;
        const t0 = std.Io.Clock.awake.now(io).nanoseconds;
        if (t0 < self.next_ns) return null;
        self.draw(done, codes) catch |err| {
            std.log.warn("nemotron_image: previews off for this render: {t}", .{err});
            self.off = true;
            return null;
        };
        const t1 = std.Io.Clock.awake.now(io).nanoseconds;
        self.next_ns = t1 + 9 * (t1 - t0);
        return .{ .rgb = self.canvas, .width = self.width, .height = self.height };
    }

    fn draw(self: *NemotronPreview, done: usize, codes: []const u32) !void {
        const s = self.session;
        if (self.canvas.len == 0) {
            self.canvas = try s.gpa.alloc(u8, 3 * self.width * self.height);
            @memset(self.canvas, 0);
        }
        const gw = self.width / nemotron_image.patch;
        _ = try s.decodeBesideLm(self.be, codes, done, gw, self.canvas[0 .. 3 * done * nemotron_image.patch * self.width]);
        try s.models.nemotron_image.cuda_lm.?.restore();
    }
};

/// The loaded model set, tagged by family. A named type rather than an anonymous
/// union in the field: an inline `union(Family)` there makes the compiler derive its
/// name from the first field's type and then report a dependency loop.
pub const Models = union(Family) {
    krea2: Krea2Models,
    sd15: SdModels,
    sdxl: SdModels,
    zimage: ZImageModels,
    anima: AnimaModels,
    minimax_h3: MiniMaxH3Models,
    minimax_h3_image: MiniMaxH3Models,
    sensenova: SenseNovaModels,
    mageflow: MageFlowModels,
    moss_image: MossImageModels,
    qwen_image21: QwenImage21Models,
    fibo2: Fibo2Models,
    fibo: FiboModels,
    nemotron_image: NemotronImageModels,
    beers: BeersModels,
};

/// Which family a denoiser checkpoint belongs to, from its tensor names alone.
///
/// Name-based, like ggufy's own `ImageArch` detection, because the alternative,
/// asking the caller, puts a mistypeable flag in front of a measurement whose whole
/// point is that the inputs are what they claim to be.
pub fn detectFamily(store: weights_mod.WeightStore) !Family {
    if (nemotron_image.isImageCheckpoint(store)) return .nemotron_image;
    if (beers.isCheckpoint(store)) return .beers;
    // SDXL must be tested before SD1.5, and by a tensor SD1.5 does not have. Both
    // are LDM UNets with the same `input_blocks.0.0` stem, so the stem cannot tell them
    // apart; `label_emb` (the micro-conditioning projection) exists only in SDXL. Reading
    // the stem first would load every SDXL checkpoint as SD1.5, which fails at the fourth
    // level's missing weights rather than saying what it actually is.
    if (store.get("model.diffusion_model.label_emb.0.0.weight") != null) return .sdxl;
    if (store.get("label_emb.0.0.weight") != null) return .sdxl;
    // SD's UNet stem, prefixed (a full single-file checkpoint) or bare (ggufy's
    // model-only GGUF, which strips the container prefix).
    if (store.get("model.diffusion_model.input_blocks.0.0.weight") != null) return .sd15;
    if (store.get("input_blocks.0.0.weight") != null) return .sd15;
    if (store.get("model.diffusion_model.blocks.0.attn.wq.weight") != null) return .krea2;
    if (store.get("blocks.0.attn.wq.weight") != null) return .krea2;
    // Z-Image. Both tensors, which is ComfyUI's own test
    // (`model_detection.py`): `cap_embedder.1.weight` alone is shared with stock
    // Lumina 2 and with OmniGen2, and the `noise_refiner` qk-norm is what says this
    // is the NextDiT shape rather than one of those. The width (3840) is then what
    // distinguishes Z-Image from Lumina 2, and `zimage.DiT.load` checks it.
    for ((componentSpec(.zimage, .denoiser) catch unreachable).prefixes) |pfx| {
        var b1: [96]u8 = undefined;
        var b2: [96]u8 = undefined;
        const cap = std.mem.print(&b1, "{s}cap_embedder.1.weight", .{pfx}) catch continue;
        const ref = std.mem.print(&b2, "{s}noise_refiner.0.attention.k_norm.weight", .{pfx}) catch continue;
        if (store.get(cap) != null and store.get(ref) != null) return .zimage;
    }
    // Anima. This is ComfyUI's own test, and it is the LLM ADAPTER, not anything
    // in the trunk: `model_detection` reaches the Cosmos-Predict2 arm on
    // `blocks.0.mlp.layer1.weight` and then upgrades `"cosmos_predict2"` to
    // `"anima"` purely because `llm_adapter.blocks.0.cross_attn.q_proj.weight`
    // exists. A stock Cosmos-Predict2 checkpoint shares every trunk tensor name with
    // Anima and would load here as Anima, then fail on the adapter's missing
    // weights, so the adapter is the only sound probe. (Cosmos itself is not
    // supported; `blocks.0.mlp.layer1.weight` without an adapter falls through to
    // `UnknownArchitecture`, which says so.)
    //
    // The prefix list comes from `componentSpec`, NOT a second literal here. Two
    // copies is exactly the drift that made `net.`-prefixed Anima report
    // `UnknownArchitecture` while the resolver would have opened it, a load gap in
    // the shape of a "this is not an Anima model" error.
    for ((componentSpec(.anima, .denoiser) catch unreachable).prefixes) |pfx| {
        var b1: [96]u8 = undefined;
        const ad = std.mem.print(&b1, "{s}" ++ anima_probe, .{pfx}) catch continue;
        if (store.get(ad) != null) return .anima;
    }
    // MiniMax H3, and this is ComfyUI's own test: BOTH patch projections. One
    // projection per stream is what makes it a joint audio-video model, and
    // either name alone is a weaker claim than the pair. `componentSpec`'s probe
    // list cannot express the AND (its probes are OR'd), which is why the pair
    // lives here and the prefix list is still shared with it.
    // MiniMax H3, by ComfyUI's own test: the video patch embedding and the
    // conditioning projection, with the audio stream telling the video release
    // from the image one.
    for ((componentSpec(.minimax_h3, .denoiser) catch unreachable).prefixes) |pfx| {
        var b1: [96]u8 = undefined;
        var b2: [96]u8 = undefined;
        var b3: [96]u8 = undefined;
        const vid = std.mem.print(&b1, "{s}" ++ minimax_h3_video_probe, .{pfx}) catch continue;
        const cnd = std.mem.print(&b2, "{s}" ++ minimax_h3_condition_probe, .{pfx}) catch continue;
        const aud = std.mem.print(&b3, "{s}" ++ minimax_h3_audio_probe, .{pfx}) catch continue;
        if (store.get(vid) != null and store.get(cnd) != null) {
            return if (store.get(aud) != null) .minimax_h3 else .minimax_h3_image;
        }
    }
    // SenseNova U1.5, and this is ComfyUI's own test: the generation vision
    // tower's patch embedding AND the generation stream's query projection. Both,
    // because the first alone would also match a checkpoint that carried the
    // understanding half only, and the second is what says the MoT copies are
    // present at all.
    for ((componentSpec(.sensenova, .denoiser) catch unreachable).prefixes) |pfx| {
        var b1: [128]u8 = undefined;
        var b2: [128]u8 = undefined;
        const vis = std.mem.print(&b1, "{s}" ++ sensenova_vision_probe, .{pfx}) catch continue;
        const gen = std.mem.print(&b2, "{s}" ++ sensenova_gen_probe, .{pfx}) catch continue;
        if (store.get(vis) != null and store.get(gen) != null) return .sensenova;
    }
    // Mage-Flow, and this is ComfyUI's own test, WIDTHS INCLUDED: `txt_norm` plus
    // `proj_out` is the Qwen-Image family, and only the pair of widths separates
    // Mage-Flow (2560 / 128) from Qwen-Image itself (3584 / 64). Probing the
    // names alone would load a Qwen-Image checkpoint as Mage-Flow, which is not
    // supported here, and report it as a missing tensor rather than as the
    // architecture it is.
    for ((componentSpec(.mageflow, .denoiser) catch unreachable).prefixes) |pfx| {
        var b1: [96]u8 = undefined;
        var b2: [96]u8 = undefined;
        const tn = std.mem.print(&b1, "{s}" ++ mageflow.probe, .{pfx}) catch continue;
        const po = std.mem.print(&b2, "{s}proj_out.weight", .{pfx}) catch continue;
        const tv = store.get(tn) orelse continue;
        const pv = store.get(po) orelse continue;
        const ts = tv.info.shape.slice();
        const ps = pv.info.shape.slice();
        if (ts.len >= 1 and ts[0] == mageflow.txt_dim and ps.len >= 1 and ps[0] == mageflow.channels) return .mageflow;
    }
    // MOSS-Image, ComfyUI's test: the shared block modulation and the fused FFN
    // projection, both of which only this architecture has.
    for ((componentSpec(.moss_image, .denoiser) catch unreachable).prefixes) |pfx| {
        var b1: [96]u8 = undefined;
        var b2: [96]u8 = undefined;
        const a = std.mem.print(&b1, "{s}" ++ moss_image.probe, .{pfx}) catch continue;
        const b = std.mem.print(&b2, "{s}" ++ moss_image.probe2, .{pfx}) catch continue;
        if (store.get(a) != null and store.get(b) != null) return .moss_image;
    }
    // Fibo 1.5, ggufy's test: three tensors only this architecture has.
    pfx: for ((componentSpec(.fibo, .denoiser) catch unreachable).prefixes) |pfx| {
        for (fibo.probes) |probe| {
            var b: [128]u8 = undefined;
            const name = std.mem.print(&b, "{s}{s}", .{ pfx, probe }) catch continue :pfx;
            if (store.get(name) == null) continue :pfx;
        }
        return .fibo;
    }
    // Fibo 2.0, ComfyUI's test less the spelling: the gist queries and the final linear.
    for ((componentSpec(.fibo2, .denoiser) catch unreachable).prefixes) |pfx| {
        var b1: [96]u8 = undefined;
        var b2: [96]u8 = undefined;
        const a = std.mem.print(&b1, "{s}" ++ fibo2.probe, .{pfx}) catch continue;
        const b = std.mem.print(&b2, "{s}final_layer.linear.weight", .{pfx}) catch continue;
        if (store.get(a) != null and store.get(b) != null) return .fibo2;
    }
    // Qwen-Image 2.1, ComfyUI's test: all five of its tensors.
    pfx: for ((componentSpec(.qwen_image21, .denoiser) catch unreachable).prefixes) |pfx| {
        for (qwen_image21.probes) |probe| {
            var b: [128]u8 = undefined;
            const name = std.mem.print(&b, "{s}{s}", .{ pfx, probe }) catch continue :pfx;
            if (store.get(name) == null) continue :pfx;
        }
        return .qwen_image21;
    }
    return error.UnknownArchitecture;
}

/// The `sd_unet` / `sd_vae` configuration pair a family runs.
fn sdConfigs(fam: Family) struct { unet: sd_unet.Config, vae: sd_vae.Config, clip: clip_text.Config } {
    return switch (fam) {
        .sd15 => .{ .unet = sd_unet.sd15, .vae = sd_vae.sd15, .clip = clip_text.clip_l },
        .sdxl => .{ .unet = sd_unet.sdxl, .vae = sd_vae.sdxl, .clip = clip_text.clip_l },
        .krea2, .zimage, .anima, .minimax_h3, .minimax_h3_image, .sensenova, .mageflow, .moss_image, .qwen_image21, .fibo2, .fibo, .nemotron_image, .beers => unreachable,
    };
}

/// Whether this family's text encoder can apply per-token prompt weights at all.
///
/// Read from `TextEncoder.supports_prompt_weights` on the encoder actually loaded, never
/// from a list of architectures, so it cannot disagree with the real capability and any
/// new encoder must state an answer or fail to compile. The three properties that decide
/// it are documented on `clip_text.TextEncoder`: a fixed token window, rows the denoiser
/// cross-attends to 1:1, and an empty-prompt encode of matching shape to interpolate
/// against.
///
/// An architecture allow-list is the alternative and it ages badly: SD.Next matches
/// substrings of pipeline class names, so `Flux` needs a `'Flux2' not in cls` guard and
/// Chroma and HiDream sit commented out of the list. Such a list has to be edited for
/// every new pipeline and gives the wrong answer silently until someone does.
/// Where a family's side components live when the caller did not name one.
///
/// `Options`' own `text_encoder_path` / `vae_path` defaults are krea2's. Handing them to
/// another architecture is the failure the `explicit_*` flags exist to prevent: the
/// resolver opens krea2's Qwen3-VL encoder, looks for another family's tensors in it, and
/// reports `ComponentNotInCheckpoint`. So a defaulted path is chosen per family here, and
/// only an EXPLICIT one overrides it.
///
/// Both Z-Image paths are what the official ComfyUI template names.
pub fn defaultComponentPath(fam: Family, comp: Component) []const u8 {
    return switch (fam) {
        .zimage => switch (comp) {
            .conditioner => "models/text_encoders/qwen_3_4b.safetensors",
            .decoder => "models/vae/ae.safetensors",
            else => "",
        },
        // No decoder default: Anima's VAE is normally BUNDLED in the denoiser
        // checkpoint, and a defaulted path that does not exist is not an error, the
        // resolver falls through to the checkpoint's own copy. Naming one here would
        // send it looking at a file that has nothing to do with this family.
        .anima => switch (comp) {
            .conditioner => "models/text_encoders/qwen_3_06b_base.safetensors",
            else => "",
        },
        // Mage-Flow's encoder is krea2's Qwen3-VL-4B file, and its decoder the
        // Mage-VAE, which nothing else here reads.
        .mageflow => switch (comp) {
            .conditioner => "models/text_encoders/qwen3vl_4b_bf16.safetensors",
            .decoder => "models/vae/mage_flow_vae_bf16.safetensors",
            else => "",
        },
        .moss_image => switch (comp) {
            .conditioner => "models/text_encoders/qwen3.5_9b.safetensors",
            .decoder => "models/vae/flux2-vae.safetensors",
            else => "",
        },
        .fibo => switch (comp) {
            .conditioner => "models/text_encoders/smollm3_3b_fibo15_bf16.safetensors",
            .decoder => "models/vae/wan2.2_vae.safetensors",
            else => "",
        },
        .fibo2 => switch (comp) {
            .conditioner => "models/text_encoders/qwen3vl_4b_bf16.safetensors",
            .decoder => "models/vae/flux2-vae.safetensors",
            else => "",
        },
        .qwen_image21 => switch (comp) {
            .conditioner => "models/text_encoders/qwen3vl_8b_fp8_scaled.safetensors",
            .decoder => "models/vae/qwen_image_2.1_vae_bf16.safetensors",
            else => "",
        },
        else => "",
    };
}

/// Mage-Flow's `sampling_settings.shift`, from ComfyUI's `MageFlow`.
pub const mageflow_shift: f32 = 6.0;
/// ComfyUI's `MOSSImage.sampling_settings.shift`.
pub const moss_image_shift: f32 = 5.0;
/// ComfyUI's `Fibo2.sampling_settings.shift`, a flux mu: a plain shift of e^1.15 = 3.16.
pub const fibo2_shift: f32 = 1.15;
/// A tensor only a Qwen3.5's DeltaNet layers carry.
const qwen35_te_probe = "model.language_model.layers.0.linear_attn.A_log";

/// Planar `[c][n]` -> channel-last `[n][c]`, the layout `mage_vae` works in.
/// The sampler is planar for every family; only this codec's grid is not.
fn planarToInterleaved(gpa: std.mem.Allocator, planar: []const f32, c: usize, n: usize) ![]f32 {
    std.debug.assert(planar.len == c * n);
    const out = try gpa.alloc(f32, planar.len);
    for (0..c) |ci| {
        const plane = planar[ci * n ..][0..n];
        for (plane, 0..) |v, i| out[i * c + ci] = v;
    }
    return out;
}

/// The inverse, for a latent coming back out of `mage_vae.encode`.
fn interleavedToPlanar(gpa: std.mem.Allocator, inter: []const f32, c: usize, n: usize) ![]f32 {
    std.debug.assert(inter.len == c * n);
    const out = try gpa.alloc(f32, inter.len);
    for (0..c) |ci| {
        const plane = out[ci * n ..][0..n];
        for (plane, 0..) |*v, i| v.* = inter[i * c + ci];
    }
    return out;
}

/// The sigma-schedule shift a family was trained with, for a caller that did not ask
/// for one. The SD arm's value is unused, its ladder comes from the betas, and is
/// returned only so this is total.
pub fn familySigmaTable(fam: Family, ladder: []const f32, shift: f32) sampler.SigmaTable {
    return switch (fam) {
        .krea2 => .{ .flux = shift },
        // A DIFFERENT flow table, not `.flux` with a converted shift: 1000
        // rungs against 10000, and the same formula rounded differently. See
        // `schedule.discreteFlowSigma`.
        .zimage => .{ .discrete_flow = shift },
        // The SAME table as Z-Image's, bit for bit: both are
        // `ModelSamplingDiscreteFlow` at multiplier 1.0. What differs is the
        // argument the DiT is then conditioned on, see `predictAnima`.
        .anima => .{ .discrete_flow = shift },
        // Also `ModelSamplingDiscreteFlow`, which is what `ModelSamplingAV`
        // extends. The audio stream does NOT get its own table: the sampler
        // carries the audio latent scaled onto this schedule and the model
        // converts, so there is one table for the pack.
        .minimax_h3 => .{ .discrete_flow = shift },
        // `MiniMaxH3ImageModelSampling`: the checkpoint's own PDD grid, passed
        // as the ladder; the release's before one is open. No shift.
        .minimax_h3_image => .{ .pdd_grid = if (ladder.len > 0) ladder else &minimax_h3.release_pdd_grid },
        // `ModelSamplingDiscreteFlow` at multiplier 1.0, like Z-Image's; only
        // the shift differs, and it is large (6.0).
        .mageflow => .{ .discrete_flow = shift },
        // `ModelSamplingDiscreteFlow` again, at shift 5.
        .moss_image => .{ .discrete_flow = shift },
        // `SenseNovaModelSampling` subclasses `ModelSamplingDiscreteFlow`, so
        // this is the same 1000-rung table again. Only the default shift
        // differs (3.0), and that is `defaultShift`'s answer, not this one's.
        .sensenova => .{ .discrete_flow = shift },
        // `ModelSamplingFlux`: the shift IS diffusers' mu, which `resolvedShift`
        // reads off the target's size, so every scheduler moves with resolution.
        .qwen_image21 => .{ .flux = shift },
        // `ModelSamplingFlux` too, at a fixed mu: ComfyUI does not resolve it per size.
        .fibo2 => .{ .flux = shift },
        // diffusers' exponential time shift, which is `ModelSamplingFlux`'s, mu from size.
        .fibo => .{ .flux = shift },
        .sd15, .sdxl => .{ .discrete = ladder },
        // Not sampled on a schedule; an answer only because a UI asks every family.
        .nemotron_image => .{ .flux = shift },
        // The same shift as its kappa schedule at kappa 0, over ComfyUI's 1000 rungs.
        .beers => .{ .discrete_flow = shift },
    };
}

/// `Session.scheduleAt` with the family and SD's ladder spelled out, so a caller
/// with no session builds the same list.
pub fn familySchedule(gpa: std.mem.Allocator, fam: Family, ladder: []const f32, steps: usize, shift: f32, sched: ?sampler.Scheduler, lat_h: usize, lat_w: usize) ![]f32 {
    const sm = sampler.schedule_mod;
    return switch (sched orelse defaultSchedulerFor(fam)) {
        // `shift` is the mu, resolved from the target by `resolvedShift`.
        .reference => switch (fam) {
            .qwen_image21 => (sm.DiffusersFlow{}).buildAt(gpa, steps, shift, lat_h * lat_w),
            .fibo => fibo.flow.buildAt(gpa, steps, shift, lat_h * lat_w),
            .beers => beers.sigmaSchedule(gpa, steps, shift, beers.default_kappa),
            else => error.SchedulerUnsupported,
        },
        // The release's own list: the step count is the list's.
        .turbo => switch (fam) {
            .qwen_image21 => sm.fixedSigmas(gpa, &sm.qwen_image21_turbo_sigmas),
            else => error.SchedulerUnsupported,
        },
        else => |kind| sm.build(gpa, familySigmaTable(fam, ladder, shift), kind, steps),
    };
}

/// `sigma` as a `lora.Schedule` reads it: the model's timestep on [0, 1], which is
/// sigma itself on the flow families and SD's fractional timestep over its ladder.
pub fn familyNoiseLevel(fam: Family, ladder: []const f32, sigma: f32) f32 {
    return switch (fam) {
        .sd15, .sdxl => sampler.sdTimestepForSigma(ladder, sigma) / @as(f32, @floatFromInt(ladder.len - 1)),
        else => sigma,
    };
}

/// The noise level of every step a render at these settings takes, with the
/// family's own shift, for a UI to show what a LoRA schedule does before anything
/// loads. Qwen-Image 2.1's latent scale comes from its VAE, which is not known
/// here; this takes its usual 16, which moves only its resolution-dependent shift.
pub fn stepLevels(gpa: std.mem.Allocator, fam: Family, width: usize, height: usize, steps: usize, sched: ?sampler.Scheduler) ![]f32 {
    const ladder: []f32 = switch (fam) {
        .sd15, .sdxl => try sampler.sdSigmasFull(gpa),
        else => &.{},
    };
    defer gpa.free(ladder);
    const ds = fam.spatialScale();
    const lat_h = height / ds;
    const lat_w = width / ds;
    const sigmas = try familySchedule(gpa, fam, ladder, steps, defaultShiftAt(fam, lat_h, lat_w), sched, lat_h, lat_w);
    defer gpa.free(sigmas);
    const out = try gpa.alloc(f32, sigmas.len - 1);
    for (out, sigmas[0 .. sigmas.len - 1]) |*l, sg| l.* = familyNoiseLevel(fam, ladder, sg);
    return out;
}

/// Whether `sched`, run at the step count the family's heads were distilled for,
/// puts a step between the sigmas they were distilled at. Only H3-Image has such a
/// grid; every other family answers false. Reads the release grid, which every
/// known checkpoint ships, since a UI asks before anything loads.
pub fn missesDistilledGrid(gpa: std.mem.Allocator, fam: Family, sched: ?sampler.Scheduler) !bool {
    const grid: []const f32 = switch (fam) {
        .minimax_h3_image => &minimax_h3.release_pdd_grid,
        else => return false,
    };
    const sigmas = familySchedule(gpa, fam, &.{}, grid.len - 1, defaultShift(fam), sched, 0, 0) catch |e| switch (e) {
        error.SchedulerUnsupported => return true,
        else => return e,
    };
    defer gpa.free(sigmas);
    return sampler.schedule_mod.offGrid(grid, sigmas);
}

test "missesDistilledGrid: H3-Image wants a scheduler that lands on its PDD grid" {
    const gpa = std.testing.allocator;
    try std.testing.expect(!try missesDistilledGrid(gpa, .minimax_h3_image, null));
    try std.testing.expect(!try missesDistilledGrid(gpa, .minimax_h3_image, .simple));
    try std.testing.expect(try missesDistilledGrid(gpa, .minimax_h3_image, .normal));
    try std.testing.expect(try missesDistilledGrid(gpa, .minimax_h3_image, .karras));
    try std.testing.expect(!try missesDistilledGrid(gpa, .minimax_h3_image, .sgm_uniform));
    try std.testing.expect(!try missesDistilledGrid(gpa, .krea2, .normal));
}

pub fn defaultShift(fam: Family) f32 {
    return switch (fam) {
        // No schedule, so no shift; 0 keeps it out of the PNG's parameters.
        .nemotron_image => 0,
        .beers => beers.default_shift,
        .krea2 => sampler.default_shift,
        .zimage => sampler.schedule_mod.z_image_shift,
        // Numerically the same 3.0 as Z-Image's, over a bit-identical table, but
        // read from `anima`'s own constant, because the two are the same value for
        // different reasons and a future retrain of either must be able to move
        // independently.
        .anima => anima.shift,
        // The VIDEO shift. H3 has two, and this one drives the sampler's sigma
        // schedule; the audio stream's is derived from it in closed form inside
        // the model (`minimax_h3.timeShiftSigma`), so it is not a schedule knob.
        .minimax_h3 => minimax_h3.shift_video,
        // Unused: the PDD grid table takes no shift.
        .minimax_h3_image => 1.0,
        .sensenova => sensenova.default_shift,
        // ComfyUI's `MageFlow.sampling_settings`, and far higher than any other
        // family's here.
        .mageflow => mageflow_shift,
        .moss_image => moss_image_shift,
        .fibo2 => fibo2_shift,
        .fibo => @floatCast(fibo.flow.mu(64 * 64)),
        // diffusers' mu at 1024x1024 (ComfyUI's fixed 0.69). A render resolves its
        // own from the target's size, see `defaultShiftAt`.
        .qwen_image21 => @floatCast((sampler.schedule_mod.DiffusersFlow{}).mu(64 * 64)),
        .sd15, .sdxl => sampler.default_shift,
    };
}

/// `defaultShift` at a resolution: Qwen-Image 2.1's mu is linear in the target's
/// latent token count (diffusers' `calculate_shift`); every other family's is fixed.
pub fn defaultShiftAt(fam: Family, lat_h: usize, lat_w: usize) f32 {
    return switch (fam) {
        .qwen_image21 => @floatCast((sampler.schedule_mod.DiffusersFlow{}).mu(lat_h * lat_w)),
        .fibo => @floatCast(fibo.flow.mu(lat_h * lat_w)),
        else => defaultShift(fam),
    };
}

pub fn supportsPromptWeights(fam: Family) bool {
    return switch (fam) {
        // Z-Image conditions on a Qwen3 hidden state exactly as krea2 does, so it
        // inherits the same answer from the same encoder type, and for the same
        // structural reason, not by analogy.
        // H3 is here for the same structural reason: it conditions on a Qwen3-VL
        // hidden state, so there is no fixed token window to interpolate a weight
        // in. Its presentation is not even chat-templated, it is raw prompt text
        // with vision blocks spliced in, so there is nothing to anchor against.
        .krea2, .zimage, .minimax_h3, .minimax_h3_image, .mageflow, .qwen_image21, .fibo2, .fibo => qwen3.TextEncoder.supports_prompt_weights,
        // True, where the other Qwen3-conditioned families are false, and the
        // difference is structural rather than a judgement call. krea2 and Z-Image
        // weight the *encoder's* tap states, which have no fixed token window to
        // interpolate in. Anima's weights apply to the `llm_adapter`'s output rows,
        // which are indexed 1:1 by the T5 tokenization, `AnimaTokenizer` keeps the
        // T5 weights and forces the Qwen3 ones to 1.0, so the emphasis has a
        // well-defined home. It is also NOT the CLIP interpolation form: it is a
        // plain per-row multiply (`out * t5xxl_weights`).
        .anima => true,
        // SenseNova conditions on its own trunk's KV cache. There is no encoder to
        // declare a capability, and no fixed token window to interpolate in.
        .sensenova => false,
        // A Qwen3.5 hidden state, so the same reason as krea2's.
        .moss_image => false,
        // The language model reads the prompt as text; there is no conditioning to weight.
        .nemotron_image => false,
        // A KV prefix, like SenseNova's.
        .beers => false,
        .sd15, .sdxl => clip_text.TextEncoder.supports_prompt_weights,
    };
}

/// The attention scores scratch a forward may take with no budget, on either backend
/// (`cuda.Backend.attn_scratch_budget`'s default, `attn_gpu.s_bytes_cap`).
const unbudgeted_scratch_cap: u64 = cuda.backend.default_attn_scratch_budget;

comptime {
    std.debug.assert(attn_gpu.s_bytes_cap == unbudgeted_scratch_cap);
}

/// Margin the pin keeps free past the working set where the card rather than a budget
/// binds (`weight_pin.pinMargin`): the per-step allocations the shape does not fix (a
/// preview decode, library workspaces).
const reserve_margin: u64 = 512 << 20;

/// The device bytes a render needs resident, in the arbiter's terms: the denoiser and
/// decoder payloads, and the `measured` working set at the backend's unbudgeted attention
/// scratch cap, plus a margin. At the unbudgeted cap rather than the budget's, so a need
/// granted under a squeeze does not shrink the next one.
pub fn residencyNeedFrom(dit_payload: u64, vae_payload: u64, measured: ?weight_pin.Measured, unbudgeted_cap: u64) vram.Bytes {
    return .{ .weights = dit_payload + vae_payload, .scratch = weight_pin.expectedWorkingSet(measured, unbudgeted_cap) + reserve_margin };
}

/// `Session.residencyNeed` for a pipeline that is not loaded: the same formula over
/// the files' headers, with no working set measured yet. A bundled checkpoint counts
/// its encoder too, since a header cannot say which tensors stay resident; that errs
/// toward evicting more of the peer, which one render corrects when it measures.
pub fn coldResidencyNeed(gpa: std.mem.Allocator, io: std.Io, dit_path: []const u8, vae_path: []const u8) !vram.Bytes {
    var dit = try Container.openHeader(gpa, io, dit_path);
    defer dit.deinit();
    const dit_payload: u64 = if (detectFamily(dit.store())) |fam| denoiserBytesIn(&dit, fam) else |_| dit.payloadLen();
    var vae_payload: u64 = 0;
    if (vae_path.len > 0) {
        var v = try Container.openHeader(gpa, io, vae_path);
        defer v.deinit();
        vae_payload = v.payloadLen();
    }
    return residencyNeedFrom(dit_payload, vae_payload, null, unbudgeted_scratch_cap);
}

/// The denoiser's tensor bytes in `st`: those under the first of the family's
/// denoiser prefixes whose probe answers, or the whole payload when none does.
fn denoiserBytesIn(st: *const Container, fam: Family) usize {
    const own = componentPayloadLen(st.store(), fam, .denoiser);
    return if (own == 0) st.payloadLen() else @intCast(own);
}

/// Tensor-data bytes of `comp` inside `store`, under the first of the family's
/// prefixes whose probe is present. 0 when no prefix answers.
fn componentPayloadLen(store: weights_mod.WeightStore, fam: Family, comp: Component) u64 {
    const spec = componentSpec(fam, comp) catch return 0;
    var buf: [256]u8 = undefined;
    const prefix: []const u8 = outer: for (spec.prefixes) |p| {
        for (spec.probes) |probe| {
            const full = std.mem.print(&buf, "{s}{s}", .{ p, probe }) catch continue;
            if (store.get(full) != null) break :outer p;
        }
    } else return 0;
    var total: u64 = 0;
    for (store.names()) |n| if (std.mem.startsWith(u8, n, prefix)) {
        if (store.get(n)) |v| {
            // An f32 weight lives on the device as its 16-bit GEMM operand copy;
            // counting the file's bytes read an f32 SD1.5 as half streamed.
            const bytes = v.info.end - v.info.start;
            total += if (v.info.dtype == .f32) bytes / 2 else bytes;
        }
    };
    return total;
}

test "componentPayloadLen counts the denoiser's tensors alone in a bundled checkpoint" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    // An LDM-style bundle: the UNet stem (SD1.5's probe) beside a VAE tensor.
    const header = "{\"model.diffusion_model.input_blocks.0.0.weight\":{\"dtype\":\"F32\",\"shape\":[3],\"data_offsets\":[0,12]}," ++
        "\"model.diffusion_model.out.2.weight\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[12,20]}," ++
        "\"first_stage_model.decoder.conv_in.weight\":{\"dtype\":\"F32\",\"shape\":[5],\"data_offsets\":[20,40]}}";
    var buf: [8 + header.len + 40]u8 = undefined;
    std.mem.writeInt(u64, buf[0..8], header.len, .little);
    @memcpy(buf[8..][0..header.len], header);
    @memset(buf[8 + header.len ..], 0);
    try tmp.dir.writeFile(io, .{ .sub_path = "bundle.safetensors", .data = &buf });
    var c = try Container.openHeaderIn(std.testing.allocator, io, tmp.dir, "bundle.safetensors");
    defer c.deinit();
    // f32 tensors count at their 16-bit device size: 20 file bytes read as 10.
    try std.testing.expectEqual(@as(u64, 10), componentPayloadLen(c.store(), .sd15, .denoiser));
    try std.testing.expectEqual(@as(u64, 10), componentPayloadLen(c.store(), .sd15, .decoder));
    try std.testing.expectEqual(@as(u64, 0), componentPayloadLen(c.store(), .krea2, .denoiser)); // no krea2 probe here
    try std.testing.expectEqual(@as(usize, 10), denoiserBytesIn(&c, .sd15));
    try std.testing.expectEqual(@as(usize, 40), denoiserBytesIn(&c, .krea2)); // the whole file when nothing answers
}

/// Payload bytes of a model set's side container named `field`, whatever type
/// the family keeps it in; 0 when the family has no such field.
fn sidePayloadLen(m: anytype, comptime field: []const u8) usize {
    const M = @typeInfo(@TypeOf(m)).pointer.child;
    if (!@hasField(M, field)) return 0;
    const v = &@field(m, field);
    return switch (@TypeOf(v.*)) {
        Container => v.payloadLen(),
        ?Container => if (v.*) |*c| c.payloadLen() else 0,
        safetensors.SafeTensors => v.payload_len,
        else => 0,
    };
}

test "residencyNeedFrom plans the unbudgeted scratch cap until a working set is measured, then that set" {
    const cap: u64 = 2 << 30;
    const unmeasured = residencyNeedFrom(4008 << 20, 644 << 20, null, cap);
    try std.testing.expectEqual(@as(u64, 4652 << 20), unmeasured.weights);
    try std.testing.expectEqual(cap + reserve_margin, unmeasured.scratch);
    // Below the cap, as measured: SDXL 1024 on CUDA takes 616 MB, and planning the cap
    // would evict ~1.4 GB more of a resident LLM per image.
    const small = residencyNeedFrom(4008 << 20, 644 << 20, .{ .bytes = 616 << 20, .scratch_cap = cap }, cap);
    try std.testing.expectEqual((616 << 20) + reserve_margin, small.scratch);
    const big = residencyNeedFrom(4008 << 20, 644 << 20, .{ .bytes = 4596 << 20, .scratch_cap = cap }, cap);
    try std.testing.expectEqual(@as(u64, (4596 + 512) << 20), big.scratch);
    try std.testing.expectEqual(@as(u64, (4652 + 4596 + 512) << 20), big.total());
}

test "the need does not ratchet down as each image's budget shrinks the scratch it measures under" {
    // A contended card grants each image half its need, the budget's scratch cap is a
    // quarter of the grant, and the working set measured under it is mostly that cap.
    const weights: u64 = 2 << 30;
    const acts: u64 = 256 << 20;
    const cap = unbudgeted_scratch_cap;
    var need = residencyNeedFrom(weights, 0, null, cap).total();
    for (0..4) |_| {
        const scratch = weight_pin.scratchCap(cap, need / 2);
        const next = residencyNeedFrom(weights, 0, .{ .bytes = acts + scratch, .scratch_cap = scratch }, cap).total();
        errdefer std.debug.print("need {d} MiB -> {d} MiB under a {d} MiB scratch cap\n", .{ need >> 20, next >> 20, scratch >> 20 });
        try std.testing.expect(next >= need);
        need = next;
    }
}

test "the arm reserves the measured working set, and plans pins in what the budget has left after its own" {
    const Fake = struct {
        budget_override: u64,
        min_weights: bool = false,
        pinned: u64 = 0,
        max_weight_bytes: u64 = 25 << 20,
        fn pinnedWeightBytes(f: *const @This()) u64 {
            return f.pinned;
        }
    };
    const window = weight_pin.stream_window_weights * (25 << 20);
    var f: Fake = .{ .budget_override = 5 << 30 };
    // Before any image at this size: the attention scratch the budget allows. Under a
    // budget no margin, and without one the margin too.
    try std.testing.expectEqual(@as(u64, (5 << 30) / 4 + window), Session.armReserve(&f, null));
    f.budget_override = 0;
    try std.testing.expectEqual(@as(u64, (2 << 30) + reserve_margin + window), Session.armReserve(&f, null));
    f.budget_override = 5 << 30;
    // A measured working set replaces the estimate.
    try std.testing.expectEqual(@as(u64, (616 << 20) + window), Session.armReserve(&f, .{ .bytes = 616 << 20, .scratch_cap = (5 << 30) / 4 }));

    const room: Session.PinRoom = .{ .free = 17 << 30, .evictable = 1 << 30, .total = 18 << 30 };
    try std.testing.expectEqual(@as(u64, 5 << 30), Session.pinHeadroom(&f, room));
    // A second image: the first one's pins already count against the budget.
    f.pinned = 3 << 30;
    try std.testing.expectEqual(@as(u64, 2 << 30), Session.pinHeadroom(&f, room));
    // No budget: the card binds, and the pins are not on it as free room.
    f.budget_override = 0;
    try std.testing.expectEqual(room.total, Session.pinHeadroom(&f, room));
    f.min_weights = true;
    try std.testing.expectEqual(@as(u64, 0), Session.pinHeadroom(&f, room));
}

test "coldResidencyNeed reads payloads from the headers and keeps a fresh backend's reserve" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    // Two minimal safetensors files: a 4-byte and a 12-byte payload.
    const files = [_]struct { name: []const u8, header: []const u8, payload: usize }{
        .{ .name = "dit.safetensors", .header = "{\"t\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}", .payload = 4 },
        .{ .name = "vae.safetensors", .header = "{\"t\":{\"dtype\":\"F32\",\"shape\":[3],\"data_offsets\":[0,12]}}", .payload = 12 },
    };
    var dir_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const dir_path = dir_buf[0..try tmp.dir.realPath(io, &dir_buf)];
    var paths: [2][]u8 = undefined;
    for (files, 0..) |f, i| {
        const buf = try std.testing.allocator.alloc(u8, 8 + f.header.len + f.payload);
        defer std.testing.allocator.free(buf);
        std.mem.writeInt(u64, buf[0..8], f.header.len, .little);
        @memcpy(buf[8..][0..f.header.len], f.header);
        @memset(buf[8 + f.header.len ..], 0);
        try tmp.dir.writeFile(io, .{ .sub_path = f.name, .data = buf });
        paths[i] = try std.Io.Dir.path.join(std.testing.allocator, &.{ dir_path, f.name });
    }
    defer for (paths) |q| std.testing.allocator.free(q);
    const need = try coldResidencyNeed(std.testing.allocator, io, paths[0], paths[1]);
    try std.testing.expectEqual(@as(u64, 16), need.weights);
    try std.testing.expectEqual(unbudgeted_scratch_cap + reserve_margin, need.scratch);
    // No decoder file: the primary's payload alone.
    const alone = try coldResidencyNeed(std.testing.allocator, io, paths[0], "");
    try std.testing.expectEqual(@as(u64, 4), alone.weights);
}

pub const Session = struct {
    models: Models,
    /// The precision dial per component and what `auto` has learned, for this
    /// session's life (`precision.State`).
    dials: std.EnumArray(precision.Component, precision.State) = .initFill(.{}),
    /// What the last `error.NonFiniteActivation` was about.
    last_failure: ?precision.Failure = null,
    /// The working set the last render's sampling reached, the high-water of device
    /// bytes outside the weight cache (`weight_pin.noteWorkingSet`), and the image size
    /// it was measured at (`wsKey`). The decode is left out on purpose, it sizes itself
    /// to whatever is free, so a measurement of it would only say what was free. `ws`
    /// packs the bytes and the attention scratch cap they ran under, in MiB, so a
    /// reader on another thread (`residencyNeed`) never pairs one render's bytes with
    /// another's cap.
    ws_key: std.atomic.Value(u64) = .init(0),
    ws: std.atomic.Value(u64) = .init(0),
    /// Weight bytes re-uploaded during the last sampling step after the first,
    /// what streaming costs each step. 0 before step 2.
    step_upload: std.atomic.Value(u64) = .init(0),
    /// Denoiser bytes the last `armDenoiserResidency` left to stream every forward.
    planned_stream: u64 = 0,
    cfg_lockstep: CfgLockstep = .auto,
    /// Where each component came from, recorded by `resolve` at load. A defaulted
    /// side path the checkpoint overrode is not what ran, so metadata asks this.
    sources: Sources = .initFill(.none),
    /// Which ecosystem's sampling conventions this session's forwards follow. Set from
    /// `Options` at `init` and refreshed at the top of `generate`, so a caller driving the
    /// public stages itself (ggufy's ladder, the GUI's per-image config) gets the same
    /// behaviour without threading it through four stage signatures.
    compat: CompatConfig = .{},
    /// `Options.dit_fp8_gemm` and `dit_fp4_gemm`, kept like `compat`.
    fp8_gemm: lin_cuda.dual_lin.Fp8Gemm = .w8a8,
    fp4_gemm: lin_cuda.dual_lin.Fp4Gemm = .w4a4,

    gpa: std.mem.Allocator,
    io: std.Io,
    backend: Backend,
    gpu_ctx: ?*gpu_mod.Context,
    cu_be: ?*cuda.Backend,
    // Models + their (kept-open) checkpoint mappings. Held at stable addresses
    // inside this heap-allocated struct so the models' pointers into the mmaps
    // stay valid for the whole session. The DiT's container may be safetensors or
    // GGUF (`Container`); the encoder and VAE are safetensors-only.
    tok: tokenizer_mod.Tokenizer,
    enc_st: safetensors.SafeTensors,
    enc: qwen3.TextEncoder,
    dit_st: Container,
    dit: dit_mod.DiT,
    vae_st: safetensors.SafeTensors,
    vae: wan_vae.Decoder,

    /// The LoRA files, one container each, read as sidecars: through `lora`, or on
    /// SD through `SdModels.lora`. Factors may be views into these mappings, and a
    /// stack must outlive whatever attached to it.
    lora_sts: []Container = &.{},
    /// Steering terms' and the empty prompt's encodes, reused across a batch.
    /// `encoderChanged` empties it.
    side_encodes: encode_cache.RowCache = .{},
    /// Whether the installed stack runs on the Vulkan UNet; asked once per stack,
    /// cleared by `detachLoras`.
    sd_vk_lora_ok: ?bool = null,
    lora: ?lora_mod.Stack = null,

    /// `reportResolve`, recording where the component came from.
    fn resolve(self: *Session, gpa: std.mem.Allocator, fam: Family, comp: Component, primary: weights_mod.WeightStore, side: ?weights_mod.WeightStore, side_is_explicit: bool, side_path: []const u8) !Resolved {
        const r = try reportResolve(gpa, fam, comp, primary, side, side_is_explicit, side_path);
        self.sources.set(comp, if (r.from_primary) .primary else .side);
        return r;
    }

    /// How the denoiser's block linears are stored, for the block's `Weight dtype`.
    ///
    /// "Most of them", not "all": quantization here is per WEIGHT, so one checkpoint
    /// can mix formats block by block. A reader wants one tag, and the
    /// majority is a truer summary than whichever weight happened to be first.
    pub fn weightDtype(self: *const Session) []const u8 {
        const lins: []const ops.matmul.Weight = switch (self.models) {
            .krea2 => |*m| m.dit.device_lins,
            .zimage => |*m| m.dit.device_lins,
            .anima => |*m| m.dit.device_lins,
            .mageflow => |*m| m.dit.device_lins,
            .moss_image => |*m| m.dit.device_lins,
            .qwen_image21 => |*m| m.dit.device_lins,
            .fibo2 => |*m| m.dit.device_lins,
            .fibo => |*m| m.dit.device_lins,
            .sensenova => |*m| m.dit.device_lins,
            .sd15, .sdxl => |*m| m.unet.device_lins,
            .minimax_h3, .minimax_h3_image => |*m| m.dit.device_lins,
            // The routed experts, nearly all of its bytes.
            .nemotron_image => |*m| for (m.lm.layers) |l| switch (l) {
                .moe => |e| return @tagName(e.up[0].dtype),
                else => {},
            } else return "",
            .beers => |*m| return @tagName(m.dit.lm.layers[0].up.dtype),
        };
        if (lins.len == 0) return "";
        var best = lins[0].dtype;
        var best_n: usize = 0;
        for (std.enums.values(@TypeOf(best))) |dt| {
            var n: usize = 0;
            for (lins) |w| {
                if (w.dtype == dt) n += 1;
            }
            if (n > best_n) {
                best_n = n;
                best = dt;
            }
        }
        return @tagName(best);
    }

    /// The loaded family. Shorthand for `@as(Family, self.models)`.
    pub fn family(self: *const Session) Family {
        return self.models;
    }

    /// The family's default for `comp`, what `auto` starts at.
    pub fn defaultAct(self: *const Session, comp: precision.Component) Act {
        return switch (comp) {
            .denoiser => switch (self.models) {
                .sd15, .sdxl => |*m| if (m.unet.cfg.act_f16) .f16 else .f32,
                // f16 over ComfyUI's bf16: one forward 1.4e-3 against f32 where bf16 is
                // 9.5e-3, at the same speed; `auto` widens on a non-finite step.
                .krea2 => .f16,
                // Finite at 1024², and as close to ComfyUI's own render as f32.
                .fibo2 => .f16,
                // f16 only where its range fits unaided: SenseNova, H3 and Anima run f16
                // only through a scaled residual (`streamDiv`), Z-Image through a scaled
                // SwiGLU product (`zimage_dev.ffnDiv`), so they stay f32 unless asked.
                else => .f32,
            },
            .vae => switch (self.models) {
                // Raw f16 fits: the residual stays under 120 and the mid-block logits
                // under 50 on krea2 and Anima renders (`wan-vae-test` holds every arm).
                .krea2, .anima => .f16,
                // Residual under 20 and the FFN product under 320 on two clips.
                .minimax_h3 => .f16,
                .sd15, .sdxl => |*m| if (m.vae.cfg.act_f16) .f16 else .f32,
                .zimage => |*m| if (m.vae.cfg.act_f16) .f16 else .f32,
                inline .mageflow, .moss_image, .fibo2 => |*m| switch (m.vae) {
                    .anchor => |*v| if (v.cfg.act_f16) .f16 else .f32,
                    // Every narrowed buffer stays under 210 on real renders; the
                    // per-pixel residual, which reaches 3e4, stays f32 at every width.
                    .distilled => .f16,
                },
                else => .f32,
            },
            .encoder => .f32,
        };
    }

    /// How `comp`'s integer convrot weights run: the format's own arithmetic (W8A8, W4A4,
    /// W4A8) under `auto`, weight-only at an explicit dtype: f16 and bf16 activations as
    /// W·A16, f32 as W·A32 through a true-f32 GEMM.
    pub fn intGemmFor(self: *const Session, comp: precision.Component) lin_cuda.IntGemm {
        return switch (self.dials.get(comp).dial orelse return .w8a8) {
            .f16 => .weight_only_f16,
            .bf16 => .weight_only,
            .f32 => .weight_only_f32,
        };
    }

    /// The integer convrot kind `comp` runs on a device arm, the one case its dial's
    /// integer policy reaches (`intGemmFor`), or null.
    fn integerKind(self: *const Session, comp: precision.Component) ?models_lin.Kind {
        if (self.cu_be == null and self.gpu_ctx == null) return null;
        return switch (comp) {
            .encoder => switch (self.models) {
                inline .krea2, .zimage, .anima, .mageflow, .minimax_h3, .minimax_h3_image, .qwen_image21, .fibo2, .fibo => |*m| m.enc.integerKind(),
                .moss_image => |*m| m.enc.integerKind(),
                .sd15, .sdxl => |*m| models_lin.integerKind(m.clip.device_lins) orelse if (m.clip_g) |*g| models_lin.integerKind(g.device_lins) else null,
                .sensenova => |*m| models_lin.integerKind(m.dit.prefix_lins),
                .nemotron_image, .beers => null,
            },
            .denoiser => switch (self.models) {
                inline .krea2, .zimage, .anima, .mageflow, .moss_image, .sensenova, .minimax_h3, .minimax_h3_image, .qwen_image21, .fibo2, .fibo => |*m| models_lin.integerKind(m.dit.device_lins),
                .sd15, .sdxl => |*m| models_lin.integerKind(m.unet.device_lins),
                .nemotron_image, .beers => null,
            },
            .vae => null,
        };
    }

    fn encoderIntWeights(self: *const Session) bool {
        return self.integerKind(.encoder) != null;
    }

    /// `comp`'s integer GEMM arithmetic as the PNG field names it, or null.
    fn intArith(self: *const Session, comp: precision.Component) ?precision.IntArith {
        const kind = self.integerKind(comp) orelse return null;
        return .{ .w_bits = if (kind == .i8) 8 else 4, .act = switch (self.intGemmFor(comp)) {
            // int4 meets an int4 activation only where the backend has int4 tensor cores.
            .w8a8 => if (kind == .i4 and self.cu_be != null) .int4 else .int8,
            .weight_only_f16 => .f16,
            .weight_only => .bf16,
            .weight_only_f32 => .f32,
        } };
    }

    /// The dtype `comp` runs when `want` is asked for, which is wider wherever its
    /// kernels on this backend do not take `want` (or would take it slowly).
    pub fn effectiveAct(self: *const Session, comp: precision.Component, want: Act) Act {
        switch (comp) {
            .denoiser => switch (self.models) {
                // The language model's forward is f32 on every backend.
                .nemotron_image => {},
                // f32 activations on every backend.
                .beers => {},
                .sd15, .sdxl => |*m| {
                    if (self.cu_be) |b| return sd_unet_cuda.streamDtFor(b, &m.unet, want);
                    // `sdVk`, which a const Session cannot cache.
                    if (self.gpu_ctx) |gc| if (m.unet.lora == null or (self.sd_vk_lora_ok orelse sd_unet_gpu.supported(gc, &m.unet)))
                        return sd_unet_gpu.streamDtFor(gc, want);
                },
                .krea2 => |*m| {
                    if (self.cu_be) |b| return dit_cuda.streamDtFor(b, &m.dit, want);
                    if (self.gpu_ctx) |gc| if (dit_gpu.supported(gc, &m.dit)) return dit_gpu.streamDtFor(want);
                },
                .zimage => |*m| {
                    if (self.cu_be != null and zimage_cuda.supported(&m.dit)) return zimage_dev.streamDtFor(want);
                    if (self.gpu_ctx) |gc| if (zimage_gpu.supported(gc, &m.dit)) return zimage_dev.streamDtFor(want);
                },
                .mageflow => |*m| {
                    if (self.cu_be != null and mageflow_cuda.supported(&m.dit)) return mageflow_dev.streamDtFor(want);
                    if (self.gpu_ctx) |gc| if (mageflow_gpu.supported(gc, &m.dit)) return mageflow_dev.streamDtFor(want);
                },
                .anima => |*m| {
                    if (self.cu_be != null and anima_cuda.supported(&m.dit)) return anima_dev.streamDtFor(want);
                    if (self.gpu_ctx) |gc| if (anima_gpu.supported(gc, &m.dit)) return anima_dev.streamDtFor(want);
                },
                .minimax_h3, .minimax_h3_image => |*m| {
                    if (self.cu_be != null and minimax_h3_cuda.supported(&m.dit)) return minimax_h3_dev.streamDtFor(want);
                    if (self.gpu_ctx) |gc| if (minimax_h3_gpu.supported(gc, &m.dit)) return minimax_h3_dev.streamDtFor(want);
                },
                .sensenova => |*m| {
                    if (self.cu_be != null and sensenova_cuda.supported(&m.dit)) return sensenova_dev.streamDtFor(want);
                    if (self.gpu_ctx) |gc| if (sensenova_gpu.supported(gc, &m.dit)) return sensenova_dev.streamDtFor(want);
                },
                .moss_image => |*m| {
                    if (self.cu_be != null and moss_image_cuda.supported(&m.dit)) return moss_image_dev.streamDtFor(want);
                    if (self.gpu_ctx) |gc| if (moss_image_gpu.supported(gc, &m.dit)) return moss_image_dev.streamDtFor(want);
                },
                .qwen_image21 => |*m| {
                    if (self.cu_be != null and qwen_image21_cuda.supported(self.gpa, &m.dit)) return qwen_image21_dev.streamDtFor(want);
                    if (self.gpu_ctx) |gc| if (qwen_image21_gpu.supported(gc, &m.dit)) return qwen_image21_dev.streamDtFor(want);
                },
                .fibo => |*m| {
                    if (self.cu_be != null and fibo_cuda.supported(self.gpa, &m.dit)) return fibo_dev.streamDtFor(want);
                    if (self.gpu_ctx) |gc| if (fibo_gpu.supported(gc, &m.dit)) return fibo_dev.streamDtFor(want);
                },
                .fibo2 => |*m| {
                    if (self.cu_be != null and fibo2_cuda.supported(self.gpa, &m.dit)) return fibo2_dev.streamDtFor(want);
                    if (self.gpu_ctx) |gc| if (fibo2_gpu.supported(gc, &m.dit)) return fibo2_dev.streamDtFor(want);
                },
            },
            .vae => switch (self.models) {
                .sd15, .sdxl, .zimage, .krea2, .anima => if (self.cu_be != null or self.gpu_ctx != null) return want,
                .minimax_h3, .minimax_h3_image => |*m| {
                    if (self.cu_be != null and minimax_h3_vae_cuda.supported(&m.vae)) return want;
                    if (self.gpu_ctx != null and minimax_h3_vae_gpu.supported(&m.vae)) return want;
                },
                inline .mageflow, .moss_image, .fibo2 => |*m| switch (m.vae) {
                    .anchor => if (self.cu_be != null or self.gpu_ctx != null) return want,
                    .distilled => |*v| {
                        if (self.cu_be != null and mage_vae_cuda.supported(v)) return want;
                        if (self.gpu_ctx) |gc| if (mage_vae_gpu.supported(gc, v)) return want;
                    },
                },
                // Qwen-Image 2.1's VAE stays f32: f16 overflows it.
                else => {},
            },
            .encoder => switch (self.models) {
                // The Qwen3 walk stores its residual, norms and FFN planes at any width
                // on both backends; the CPU encode is f32.
                inline .krea2, .zimage, .anima, .mageflow, .minimax_h3, .minimax_h3_image, .qwen_image21, .fibo2, .fibo => |*m| {
                    if (self.cu_be != null) {
                        if (qwen3_cuda.supportsWeights(&m.enc)) return want;
                    } else if (self.gpu_ctx) |gc| if (qwen3_gpu.supportsWeights(gc, &m.enc)) return want;
                },
                .sd15, .sdxl => |*m| {
                    if (self.cu_be != null) return want;
                    if (self.gpu_ctx) |gc| if (clip_text_gpu.supported(gc, &m.clip)) return want;
                },
                .sensenova => |*m| {
                    if (self.cu_be != null and sensenova_cuda.supported(&m.dit)) return sensenova_dev.streamDtFor(want);
                    if (self.gpu_ctx) |gc| if (sensenova_gpu.supported(gc, &m.dit)) return sensenova_dev.streamDtFor(want);
                    if (want != .f32 and self.encoderIntWeights()) return want;
                },
                .moss_image, .nemotron_image, .beers => {},
            },
        }
        return .f32;
    }

    /// What `comp` runs this render: its dial, else what `auto` learned, else the
    /// family default, as this backend runs it.
    pub fn actFor(self: *const Session, comp: precision.Component) Act {
        return self.effectiveAct(comp, self.dials.get(comp).current(self.defaultAct(comp)));
    }

    /// What each component runs now, for the metadata block.
    pub fn acts(self: *const Session) precision.Acts {
        return .{ .encoder = self.actFor(.encoder), .denoiser = self.actFor(.denoiser), .vae = self.actFor(.vae), .encoder_int = self.intArith(.encoder), .denoiser_int = self.intArith(.denoiser) };
    }

    /// Take a render's dials; one that changed drops what `auto` learned for it.
    pub fn setDials(self: *Session, te: ?Act, dit: ?Act, vae: ?Act) void {
        const before = self.acts();
        self.dials.getPtr(.encoder).setDial(te);
        self.dials.getPtr(.denoiser).setDial(dit);
        self.dials.getPtr(.vae).setDial(vae);
        const after = self.acts();
        if (before.encoder != after.encoder or !std.meta.eql(before.encoder_int, after.encoder_int)) self.encoderChanged();
    }

    /// Drop everything computed through the text encoder. Call on any change to
    /// what it produces: its LoRAs, their dials, its precision.
    fn encoderChanged(self: *Session) void {
        self.side_encodes.clear(self.gpa);
        if (self.sd()) |m| {
            if (m.empty_ref) |e| self.gpa.free(e);
            if (m.empty_ref_g) |e| self.gpa.free(e);
            m.empty_ref = null;
            m.empty_ref_g = null;
        }
    }

    /// After a non-finite output from `comp` at `ran`: the next wider dtype it runs as
    /// itself, now remembered, or null (explicit dial, or nothing wider).
    pub fn widen(self: *Session, comp: precision.Component, ran: Act) ?Act {
        const wider = self.dials.getPtr(comp).widen(ran, RunsCtx{ .s = self, .comp = comp }, RunsCtx.runs);
        if (wider != null and comp == .encoder) self.encoderChanged();
        return wider;
    }

    const RunsCtx = struct {
        s: *const Session,
        comp: precision.Component,
        fn runs(c: @This(), a: Act) bool {
            return c.s.effectiveAct(c.comp, a) == a;
        }
    };

    /// `decodePlanar` under the VAE dial, over an `AutoencoderKL` or the Wan decoder. A
    /// non-finite GPU decode reruns at the next wider dtype under `auto`, and reaches the
    /// CPU tier only once there is none; under an explicit dtype it is
    /// `error.NonFiniteActivation`.
    fn decodeDialed(self: *Session, vae: anytype, x: []const f32, lat_h: usize, lat_w: usize, o: DecodeOptions, progress: ?*std.Io.Writer) ![]f32 {
        self.dials.getPtr(.vae).setDial(o.vae_act);
        while (true) {
            const act = self.actFor(.vae);
            const st = self.dials.get(.vae);
            const cpu_last = st.dial == null and st.next(act, RunsCtx{ .s = self, .comp = .vae }, RunsCtx.runs) == null;
            const ctx = switch (@TypeOf(vae)) {
                *sd_vae.Decoder => SdVae{ .vae = vae, .act = act },
                *wan_vae.Decoder => KreaVae{ .vae = vae, .act = act },
                else => @compileError("decodeDialed: no VAE context for " ++ @typeName(@TypeOf(vae))),
            };
            const planar = self.decodePlanar(ctx, x, lat_h, lat_w, o, progress, cpu_last) catch |err| {
                if (err != error.GpuDecodeNonFinite) return err;
                self.last_failure = .{ .component = .vae, .act = act };
                const wider = self.widen(.vae, act) orelse return error.NonFiniteActivation;
                try note(progress, "{f}; rerunning the decode at {t}\n", .{ self.last_failure.?, wider });
                continue;
            };
            if (!precision.injected(.vae, act) or cpu_last) return planar;
            self.gpa.free(planar);
            self.last_failure = .{ .component = .vae, .act = act };
            const wider = self.widen(.vae, act) orelse return error.NonFiniteActivation;
            try note(progress, "{f}; rerunning the decode at {t}\n", .{ self.last_failure.?, wider });
        }
    }

    /// `error.NonFiniteActivation` when `xs`, `comp`'s output, holds a NaN or an inf.
    fn checkFinite(self: *Session, comp: precision.Component, xs: []const f32, step: ?usize) !void {
        const act = self.actFor(comp);
        if (precision.allFinite(xs) and !precision.injected(comp, act)) return;
        self.last_failure = .{ .component = comp, .act = act, .step = step };
        return error.NonFiniteActivation;
    }

    /// krea2's model set, asserting the family, every krea2-only path binds this
    /// once at the top and its body is then unchanged from before the split.
    fn k(self: *Session) *Krea2Models {
        return &self.models.krea2;
    }

    /// Z-Image's model set, asserting the family.
    fn zi(self: *Session) *ZImageModels {
        return &self.models.zimage;
    }

    /// The SD-family model set, or null for krea2. Both SD arms hold the same struct
    /// type, so every shared stage binds this once and needs no further family test.
    /// The Vulkan context the SD UNet runs on, or null to run it on the CPU: a UNet
    /// whose LoRA this arm cannot apply falls back rather than renders without it.
    fn sdVk(self: *Session) ?*gpu_mod.Context {
        const gc = self.gpu_ctx orelse return null;
        const m = self.sd() orelse return gc;
        if (m.unet.lora == null) return gc;
        if (self.sd_vk_lora_ok == null) self.sd_vk_lora_ok = sd_unet_gpu.supported(gc, &m.unet);
        return if (self.sd_vk_lora_ok.?) gc else null;
    }

    /// The decoder of a family that renders Mage-Flow's latent.
    fn mageVae(self: *Session) ?*MageFlowVae {
        return switch (self.models) {
            .mageflow => |*m| &m.vae,
            .moss_image => |*m| &m.vae,
            .fibo2 => |*m| &m.vae,
            else => null,
        };
    }

    pub fn sd(self: *Session) ?*SdModels {
        return switch (self.models) {
            .krea2, .zimage, .anima, .minimax_h3, .minimax_h3_image, .sensenova, .mageflow, .moss_image, .qwen_image21, .fibo2, .fibo, .nemotron_image, .beers => null,
            .sd15 => |*m| m,
            .sdxl => |*m| m,
        };
    }

    /// The store the *denoiser* was loaded from: what a caller overlays to
    /// substitute weights (ggufy's per-tensor attribution arm) without touching the
    /// conditioner or the decoder.
    pub fn denoiserStore(self: *const Session) weights_mod.WeightStore {
        return switch (self.models) {
            .krea2 => |*m| m.dit_st.store(),
            .zimage => |*m| m.dit_st.store(),
            .anima => |*m| m.dit_st.store(),
            .minimax_h3, .minimax_h3_image => |*m| m.dit_st.store(),
            .sensenova => |*m| m.dit_st.store(),
            .mageflow => |*m| m.dit_st.store(),
            .moss_image => |*m| m.dit_st.store(),
            .qwen_image21 => |*m| m.dit_st.store(),
            .fibo2 => |*m| m.dit_st.store(),
            .fibo => |*m| m.dit_st.store(),
            .nemotron_image => |*m| m.dit_st.store(),
            .beers => |*m| m.dit_st.store(),
            .sd15, .sdxl => |*m| m.unet_st.store(),
        };
    }

    /// Open every LoRA file, merge them into one stack and attach it.
    ///
    /// `lora_path` is the single-file shorthand and is applied on top of
    /// `loras`, so a caller may use either.
    fn loadLoras(self: *Session, io: std.Io, opts: Options, progress: ?*std.Io.Writer) !void {
        const extra: usize = if (opts.lora_path.len > 0) 1 else 0;
        const n = opts.loras.len + extra;
        if (n == 0) return;
        if (n > lora_mod.max_files) return error.TooManyLoras;

        var buf: [lora_mod.max_files]LoraSpec = undefined;
        for (0..n) |i| buf[i] = if (i < opts.loras.len)
            opts.loras[i]
        else
            .{ .path = opts.lora_path, .strength = opts.lora_strength };
        try self.installLoras(io, buf[0..n], progress);
    }

    /// Open `specs`, merge them into one stack and attach it. Assumes nothing is
    /// installed: `setLoras` calls `dropLoras` first.
    fn installLoras(self: *Session, io: std.Io, specs: []const LoraSpec, progress: ?*std.Io.Writer) !void {
        const gpa = self.gpa;
        if (specs.len == 0) return;
        if (specs.len > lora_mod.max_files) return error.TooManyLoras;
        if (self.sd() != null) return self.installSdLoras(io, specs, progress);

        try note(progress, "loading {d} lora(s)...\n", .{specs.len});
        const sts = try gpa.alloc(Container, specs.len);
        var opened: usize = 0;
        var stack: lora_mod.Stack = .{};
        // ONE teardown for every failure below, the failed attach included --
        // and that one happens after the stack is already on the session, so it
        // is the session's copy that has to be freed, never the local one as
        // well, or the same allocations go back twice.
        errdefer {
            // `attachLoras` publishes each pointer as it goes, so a failure part
            // way through leaves attached models pointing into the stack this is
            // about to free. Detaching first is what keeps that from being a
            // live session left holding dangling factors (`Session.setLoras`).
            self.detachLoras();
            if (self.lora) |*s| {
                self.evictLoraStack(s);
                s.deinit(gpa);
            } else stack.deinit(gpa);
            self.lora = null;
            self.lora_sts = &.{};
            for (sts[0..opened]) |*st| st.deinit();
            gpa.free(sts);
        }

        for (specs, 0..) |spec, i| {
            sts[i] = try Container.openNamed(gpa, io, spec.path);
            opened += 1;
            _ = try stack.add(gpa, sts[i].store(), spec.strength, spec.path, self.loraKeys());
            stack.files.items[i].schedule = spec.schedule;
        }

        // Install before attaching: the attach stores pointers into the stack,
        // so it must run against the copy that lives in the session.
        self.lora_sts = sts;
        self.lora = stack;
        const applied = try self.attachLoras();
        var total: usize = 0;
        for (self.lora.?.files.items) |f| total += f.side.keyCount();
        try note(progress, "  lora: {d} of {d} targets applied over {d} file(s), {d} MB\n", .{
            applied, total, specs.len, self.lora.?.bytes() >> 20,
        });
    }

    /// How this family's LoRAs name tensors its checkpoint names differently.
    fn loraKeys(self: *const Session) lora_mod.KeyMap {
        var keys: lora_mod.KeyMap = switch (self.models) {
            .zimage => .{ .renames = &zimage.lora_keys },
            .moss_image => |*m| .{ .renames = if (m.dit.cfg.fused_qkv) &moss_image.lora_keys_fused else &.{} },
            .qwen_image21 => |*m| qwen_image21.loraKeys(m.dit.cfg.fused_mlp),
            else => .{},
        };
        keys.names = self.denoiserStore().names();
        return keys;
    }

    /// Give back the pointers the models borrowed from the stack.
    fn detachLoras(self: *Session) void {
        self.sd_vk_lora_ok = null;
        switch (self.models) {
            .minimax_h3, .minimax_h3_image => |*m| m.dit.detachLora(),
            .sensenova => |*m| m.dit.lora = null,
            .krea2 => |*m| m.dit.lora = null,
            .zimage => |*m| m.dit.lora = null,
            .anima => |*m| m.dit.detachLora(),
            .mageflow => |*m| m.dit.lora = null,
            .moss_image => |*m| m.dit.lora = null,
            .qwen_image21 => |*m| m.dit.lora = null,
            .fibo2 => |*m| m.dit.lora = null,
            .fibo => |*m| m.dit.lora = null,
            .nemotron_image, .beers => {},
            .sd15, .sdxl => |*m| {
                m.unet.lora = null;
                m.clip.lora = null;
                if (m.clip_g) |*g| g.lora = null;
            },
        }
    }

    /// Detach and free the installed stack, if any.
    fn dropLoras(self: *Session) void {
        self.detachLoras();
        if (self.sd()) |m| if (m.lora) |sl| {
            for (&sl.stacks) |*st| self.evictLoraStack(st);
            sl.deinit(self.gpa);
            self.gpa.destroy(sl);
            m.lora = null;
        };
        if (self.lora) |*stack| {
            self.evictLoraStack(stack);
            stack.deinit(self.gpa);
            self.lora = null;
        }
        for (self.lora_sts) |*st| st.deinit();
        if (self.lora_sts.len > 0) self.gpa.free(self.lora_sts);
        self.lora_sts = &.{};
    }

    /// Drop every device copy of `stack`'s factors, before its bytes go back to the
    /// allocator: the device caches key on these host pointers, so a recycled address
    /// would serve the old factors to the next stack.
    fn evictLoraStack(self: *Session, stack: *lora_mod.Stack) void {
        if (self.cu_be) |be| stack.forEachFactorBytes(be, evictFactorBytes);
        if (self.gpu_ctx) |gc| stack.forEachFactorBytes(gc, evictFactorBytesVk);
    }

    fn evictFactorBytesVk(gc: *gpu_mod.Context, bytes: []const u8) void {
        gc.evictWeightRange(bytes);
    }

    fn evictFactorBytes(be: *cuda.Backend, bytes: []const u8) void {
        // By RANGE: a fused linear's apply uploads a sub-slice of the B factor,
        // and the cache keys on that inner pointer, not on `bytes.ptr`.
        be.evictWeightRange(bytes);
    }

    /// Swap the whole LoRA stack on a live session. Nothing about a sidecar
    /// reads the checkpoint, so this costs the LoRA files, not a model reload.
    ///
    /// ⚠️ Call it BETWEEN forwards, never beside one: the attach stores pointers
    /// into the stack, so a swap under a running denoise is a use-after-free.
    /// An empty `specs` just removes what is there, which works on every family;
    /// a non-empty one on a family with no sidecar arm reports
    /// `UnsupportedCheckpoint`, exactly as loading with it would have.
    pub fn setLoras(self: *Session, io: std.Io, specs: []const LoraSpec) !void {
        if (specs.len > lora_mod.max_files) return error.TooManyLoras;
        self.dropLoras();
        self.encoderChanged();
        try self.installLoras(io, specs, null);
    }

    /// Open the SD files and attach them as sidecars, one stack per component.
    fn installSdLoras(self: *Session, io: std.Io, specs: []const LoraSpec, progress: ?*std.Io.Writer) !void {
        const gpa = self.gpa;
        const m = self.sd().?;
        try note(progress, "loading {d} lora(s)...\n", .{specs.len});
        const sts = try gpa.alloc(Container, specs.len);
        var opened: usize = 0;
        errdefer {
            for (sts[0..opened]) |*st| st.deinit();
            gpa.free(sts);
        }
        const sl = try gpa.create(SdStacks);
        sl.* = .{};
        errdefer {
            sl.deinit(gpa);
            gpa.destroy(sl);
        }

        // Fresh resolutions from the containers at their final addresses; the
        // load's pointed into a local that has since been copied.
        var views: [3]?*weights_mod.Prefixed = .{ null, null, null };
        defer for (views) |v| if (v) |p| {
            p.deinit(gpa);
            gpa.destroy(p);
        };
        const model = try self.sdLoraModel(m, &views);

        var applied: usize = 0;
        for (specs, 0..) |spec, i| {
            sts[i] = try Container.openNamed(gpa, io, spec.path);
            opened += 1;
            var sides = try lora_sd.sidecars(gpa, model, sts[i].store(), spec.path);
            defer sides.deinit();
            applied += sides.applied;
            for (&sides.sides, &sl.stacks) |*side, *st| {
                const own = side.* orelse lora_mod.Sidecar{ .arena = .init(gpa), .index = .empty, .unclaimed = 0 };
                side.* = null;
                _ = try st.addSidecar(gpa, own, spec.strength, spec.path);
                st.files.items[st.files.items.len - 1].schedule = spec.schedule;
            }
        }

        // The int8 A each device linear's own staged activation can feed.
        if (self.cu_be != null) {
            try lin_cuda.quantizeLora(gpa, &sl.stacks[0], m.unet.device_lins, lin_cuda.blockq_gemm, .w8a8);
            try lin_cuda.quantizeLora(gpa, &sl.stacks[1], m.clip.device_lins, lin_cuda.encoder_gemm, lin_cuda.dual_lin.encoderInt8());
            if (m.clip_g) |*g| try lin_cuda.quantizeLora(gpa, &sl.stacks[2], g.device_lins, lin_cuda.encoder_gemm, lin_cuda.dual_lin.encoderInt8());
        }
        try note(progress, "  lora: {d} keys over {d} file(s), {d} MB\n", .{ applied, specs.len, sl.bytes() >> 20 });

        // Published last: a failure above frees `sl` and `sts` in the errdefers, so
        // the session must not point at them until nothing can fail.
        self.lora_sts = sts;
        m.lora = sl;
        m.unet.lora = if (sl.stacks[0].index.count() > 0) &sl.stacks[0] else null;
        m.clip.lora = if (sl.stacks[1].index.count() > 0) &sl.stacks[1] else null;
        if (m.clip_g) |*g| g.lora = if (sl.stacks[2].index.count() > 0) &sl.stacks[2] else null;
    }

    /// The component stores a LoRA's key map reads, resolved afresh; `views`
    /// receives what must be freed once the caller is done reading.
    fn sdLoraModel(self: *Session, m: *SdModels, views: *[3]?*weights_mod.Prefixed) !lora_sd.Model {
        const fam = self.family();
        var stores: [3]?weights_mod.WeightStore = .{ null, null, null };
        const comps = [_]Component{ .denoiser, .conditioner, .conditioner2 };
        for (comps, 0..) |comp, ci| {
            if (comp == .conditioner2 and m.clip_g == null) continue;
            const from_primary = switch (ci) {
                0 => true,
                1 => m.clip_from_primary,
                else => m.clip_g_from_primary,
            };
            const base = if (from_primary) m.unet_st.store() else storeOf(if (ci == 1) &m.enc_st else &m.enc2_st) orelse m.unet_st.store();
            const r = try resolveComponent(self.gpa, fam, comp, base, null, false);
            views[ci] = r.view;
            stores[ci] = r.store;
        }
        return .{
            .unet = stores[0].?,
            .unet_cfg = m.unet.cfg,
            .clip_l = stores[1],
            .clip_l_layers = m.clip.cfg.layers,
            .clip_g = stores[2],
            .clip_g_layers = if (m.clip_g) |g| g.cfg.layers else 0,
            .clip_g_hidden = if (m.clip_g) |g| g.cfg.hidden else 0,
        };
    }

    /// Resolve the installed stack against the family's linears, refusing a file
    /// that patches nothing or disagrees on a width.
    fn attachLoras(self: *Session) !usize {
        // `&self.lora.?` and not `orelse`: the latter would take the address of
        // a copy, and the attach stores pointers into whatever it is given.
        if (self.lora == null) return 0;
        const stack = &self.lora.?;
        switch (self.models) {
            // H3 resolves a hit list onto each `Lin` during its own walk.
            .minimax_h3, .minimax_h3_image => |*m| return m.dit.attachLora(self.gpa, stack),
            .nemotron_image, .beers => return error.LoraUnsupported,
            .sensenova => |*m| {
                m.dit.lora = stack;
                // Both copies: the turbo LoRAs patch only `_mot_gen`, but a file
                // that patched the base copy has to reach the prefix pass too,
                // and an unpatched weight costs one name lookup.
                stack.beginAttach();
                for (m.dit.device_lins) |w| _ = try stack.resolve(w);
                for (m.dit.prefix_lins) |w| _ = try stack.resolve(w);
                const n = try stack.finishAttach(self.gpa);
                if (self.cu_be != null) try sensenova_cuda.quantizeLora(self.gpa, &m.dit, stack);
                return n;
            },
            // Each walks every linear it runs; the int8 A is for the device trunk.
            inline .krea2, .zimage, .anima, .mageflow, .moss_image, .qwen_image21, .fibo2, .fibo => |*m| {
                const n = try m.dit.attachLora(self.gpa, stack);
                if (self.cu_be != null) try lin_cuda.quantizeLora(self.gpa, stack, m.dit.device_lins, lin_cuda.blockq_gemm, .w8a8);
                return n;
            },
            // Three stacks, attached by `installSdLoras`, which `installLoras` routes to.
            .sd15, .sdxl => unreachable,
        }
    }

    /// Whether a stack is installed; reads only the pointers, so it is safe to ask
    /// after a failed `setLoras`.
    pub fn hasLoras(self: *const Session) bool {
        switch (self.models) {
            .sd15, .sdxl => |*m| {
                const g = if (m.clip_g) |*c| c.lora != null else false;
                if (m.lora != null or m.unet.lora != null or m.clip.lora != null or g) return true;
            },
            else => {},
        }
        return self.lora != null or self.lora_sts.len > 0;
    }

    /// Resident factor bytes of the installed stack, 0 when there is none. What a
    /// restack has to hand back to the device.
    pub fn loraBytes(self: *const Session) usize {
        switch (self.models) {
            .sd15, .sdxl => |*m| return if (m.lora) |sl| sl.bytes() else 0,
            else => {},
        }
        const stack = self.lora orelse return 0;
        return stack.bytes();
    }

    /// Move one file's dial on a live session. Nothing is reloaded: the strength
    /// is read at every apply.
    pub fn setLoraStrength(self: *Session, file: usize, strength: f32) void {
        if (self.sd()) |m| {
            const sl = m.lora orelse return;
            var moved = false;
            for (&sl.stacks) |*st| if (file < st.files.items.len) {
                moved = moved or st.files.items[file].dial != strength;
                st.files.items[file].dial = strength;
            };
            if (moved) self.encoderChanged();
            return;
        }
        if (self.lora == null) return;
        const stack = &self.lora.?;
        if (file < stack.files.items.len and stack.files.items[file].dial != strength) {
            stack.files.items[file].dial = strength;
            self.encoderChanged();
        }
    }

    /// `setLoraStrength` for the schedule. The next denoiser forward picks it up.
    pub fn setLoraSchedule(self: *Session, file: usize, sched: lora_mod.Schedule) void {
        self.encoderChanged();
        if (self.sd()) |m| {
            const sl = m.lora orelse return;
            for (&sl.stacks) |*st| if (file < st.files.items.len) {
                st.files.items[file].schedule = sched;
            };
            return;
        }
        const stack = if (self.lora) |*st| st else return;
        if (file < stack.files.items.len) stack.files.items[file].schedule = sched;
    }

    /// Payload bytes of the denoiser's container, for the VRAM meter.
    /// The denoiser's own tensor bytes in its container: a bundled checkpoint
    /// carries the encoder and decoder beside it, and counting those pinned the
    /// whole file against the peer and read as streaming on the meter.
    fn denoiserPayloadLen(self: *const Session) usize {
        const st: *const Container = switch (self.models) {
            .sd15, .sdxl => |*m| &m.unet_st,
            inline else => |*m| &m.dit_st,
        };
        return denoiserBytesIn(st, self.family());
    }

    /// Tensor-data bytes of the decoder's own file; 0 when it came out of the
    /// primary checkpoint (inside `denoiserPayloadLen` already) or the family has
    /// no decoder.
    fn decoderPayloadLen(self: *const Session) usize {
        if (self.sources.get(.decoder) != .side) return 0;
        return switch (self.models) {
            inline else => |*m| sidePayloadLen(m, "vae_st"),
        };
    }

    /// Free VRAM the pin leaves beside the denoiser before its first forward
    /// (`weight_pin.reserve`): the working set `measured` at this size, or with none,
    /// the attention scratch cap that applies under the budget. Before any image
    /// has run that is a guess, which `replanDenoiserPin` corrects after step 2.
    fn armReserve(b: anytype, measured: ?weight_pin.Measured) u64 {
        return weight_pin.reserve(b, weight_pin.expectedWorkingSet(measured, attnScratchCap(b)), weight_pin.pinMargin(b, reserve_margin));
    }

    /// The attention scores scratch a forward may hold on `b` under its budget.
    fn attnScratchCap(b: anytype) u64 {
        return weight_pin.scratchCap(baseScratchCap(b), b.budget_override);
    }

    /// The attention scores scratch a forward may hold on `b` with no budget.
    fn baseScratchCap(b: anytype) u64 {
        return if (@TypeOf(b) == *cuda.Backend) b.attn_scratch_budget else attn_gpu.s_bytes_cap;
    }

    /// The working set the last render at `width` x `height` measured, with the
    /// scratch cap it ran under.
    fn measuredWorkingSet(self: *const Session, width: usize, height: usize) ?weight_pin.Measured {
        const key = wsKey(width, height);
        if (key == 0 or self.ws_key.load(.acquire) != key) return null;
        const ws = self.ws.load(.acquire);
        return .{ .bytes = (ws >> 32) << 20, .scratch_cap = (ws & 0xffff_ffff) << 20 };
    }

    /// What this pipeline needs resident to render a `width` x `height` image
    /// without streaming, itemized. Weights are the denoiser and decoder payloads
    /// (the encoder is transient by design and stays out); scratch is the working
    /// set `residencyNeedFrom` plans, the same rule before a measurement on either
    /// backend. Readable from any thread.
    pub fn residencyNeed(self: *const Session, width: usize, height: usize) vram.Bytes {
        return residencyNeedFrom(self.denoiserPayloadLen(), self.decoderPayloadLen(), self.measuredWorkingSet(width, height), self.unbudgetedScratchCap());
    }

    fn unbudgetedScratchCap(self: *const Session) u64 {
        return switch (self.pinCache() orelse return unbudgeted_scratch_cap) {
            inline else => |b| baseScratchCap(b),
        };
    }

    /// What it holds, in `residencyNeed`'s terms: the weights it keeps (pinned)
    /// and everything else but the opportunistic cache, which the need excludes
    /// by design and which stays only while nothing wants the room.
    pub fn residencyHave(self: *const Session) vram.Bytes {
        const pinned = if (self.cu_be) |b| b.pinnedWeightBytes() else if (self.gpu_ctx) |c| c.pinnedWeightBytes() else 0;
        return .{ .weights = pinned, .scratch = self.deviceUsed() -| self.cachedWeightBytes() };
    }

    /// Weight bytes the last sampling step re-uploaded, what streaming costs per
    /// step. Measured, not derived from the cache: a payload byte the cache does
    /// not hold may be one no step reads, and one of those read 1.5 GB of a
    /// krea2 as "streamed" while the steps ran at the free card's speed.
    pub fn streamedDenoiserBytes(self: *const Session) u64 {
        return self.step_upload.load(.acquire);
    }

    /// Pins the device cache has demoted to make room so far.
    fn pinDemotions(self: *const Session) u64 {
        return switch (self.pinCache() orelse return 0) {
            inline else => |b| b.demotions,
        };
    }

    /// Whether a VRAM budget, rather than the card, bounds the device cache.
    fn budgetBound(self: *const Session) bool {
        return switch (self.pinCache() orelse return false) {
            inline else => |b| b.budget_override > 0,
        };
    }

    /// Weight bytes the device caches have uploaded so far, on either backend.
    pub fn weightUploads(self: *const Session) u64 {
        if (self.cu_be) |b| return b.weightUploadBytes();
        if (self.gpu_ctx) |c| return c.weight_upload_bytes;
        return 0;
    }

    fn cachedWeightBytes(self: *const Session) u64 {
        if (self.cu_be) |b| return b.pinnedWeightBytes() + b.evictableWeightBytes();
        if (self.gpu_ctx) |c| return c.pinnedWeightBytes() + c.evictableWeightBytes();
        return 0;
    }

    const ScratchMark = union(enum) {
        cuda: cuda.Backend.ScratchMark,
        vulkan: gpu_mod.Context.ScratchMark,
    };

    fn scratchMark(self: *const Session) ?ScratchMark {
        return switch (self.pinCache() orelse return null) {
            .cuda => |b| .{ .cuda = b.scratchMark() },
            .vulkan => |c| .{ .vulkan = c.scratchMark() },
        };
    }

    /// Free the backend scratch that grew since `mark`; the next forward regrows what it needs.
    fn releaseScratchGrown(self: *Session, mark: ?ScratchMark) void {
        const m = mark orelse return;
        switch (self.pinCache().?) {
            .cuda => |b| b.releaseScratchGrown(m.cuda),
            .vulkan => |c| c.releaseScratchGrown(m.vulkan),
        }
    }

    /// The most device bytes held outside the weight cache since `resetWorkingSetPeak`.
    fn workingSetPeak(self: *const Session) u64 {
        return switch (self.pinCache() orelse return 0) {
            inline else => |b| b.workingSetPeak(),
        };
    }

    /// Start measuring a forward's working set from what is held now.
    fn resetWorkingSetPeak(self: *Session) void {
        switch (self.pinCache() orelse return) {
            inline else => |b| b.resetWorkingSetPeak(),
        }
    }

    fn recordWorkingSet(self: *Session, width: usize, height: usize, bytes: u64) void {
        const cap = switch (self.pinCache() orelse return) {
            inline else => |b| attnScratchCap(b),
        };
        // Bytes rounded up and the cap down: both err toward planning more.
        const mib: u64 = 1 << 20;
        self.ws.store(((bytes +| (mib - 1)) / mib) << 32 | (cap / mib), .release);
        // Key last: a reader that sees the new key sees the bytes it belongs to.
        self.ws_key.store(wsKey(width, height), .release);
    }

    fn wsKey(width: usize, height: usize) u64 {
        return (@as(u64, @intCast(width)) << 32) | @as(u64, @intCast(height));
    }

    /// Create the backend and load all three models once. Heap-allocated (returns
    /// `*Session`) so the models can hold stable pointers into their mappings.
    /// `opts` supplies the paths + backend + initial budget; per-image fields
    /// (prompt/seed/size/steps/cfg/on_step/cancel/reclaim) are ignored here.
    /// `progress` (may be null) receives the load-timing notes.
    pub fn init(io: std.Io, gpa: std.mem.Allocator, opts: Options, progress: ?*std.Io.Writer) !*Session {
        const self = try gpa.create(Session);
        errdefer gpa.destroy(self);
        // `create` applies no field defaults, so anything the init below does not
        // reach holds whatever the recycled allocation held. `loadLoras` returns
        // early with no file configured, which leaves `lora`/`lora_sts` to this.
        init_defaults.applyTo(self);
        self.gpa = gpa;
        self.io = io;
        self.compat = opts.compatConfig();
        self.fp8_gemm = opts.dit_fp8_gemm;
        self.fp4_gemm = opts.dit_fp4_gemm;
        self.backend = opts.backend;
        self.gpu_ctx = null;
        self.cu_be = null;
        // Vulkan context (--backend vulkan): encoder / DiT / VAE GEMMs on Vulkan.
        if (opts.backend == .vulkan) {
            if (gpu_mod.Context.init(gpa, io)) |ctx| {
                self.gpu_ctx = ctx;
                ctx.budget_override = opts.vram_budget;
                ctx.min_weights = opts.vram_min_weights;
                ops.matmul.gpu_dispatch = .{ .ctx = ctx, .call = gpuMatmulThunk };
                try note(progress, "gpu: {s}\n", .{ctx.deviceName()});
                if (progress) |w| try ctx.writeCoopStatus(w);
            } else |err| {
                // Never a quiet CPU fallback: a GPU-sized model on the CPU runs for hours.
                try note(progress, "vulkan unavailable ({t})\n", .{err});
                return error.BackendUnavailable;
            }
        }
        errdefer if (self.gpu_ctx) |ctx| {
            ops.matmul.gpu_dispatch = null;
            ctx.deinit();
        };

        // Hand-PTX / library CUDA backend (--backend zig-cuda / cuda): the whole
        // pipeline runs on the CUDA backend; all weights stream through its cache
        // (so a tight --vram-budget degrades to weight streaming).
        if (opts.backend.isCuda()) {
            const res = if (opts.backend == .cuda) cuda.Backend.initLibs(gpa) else cuda.Backend.init(gpa);
            if (res) |b| {
                self.cu_be = b;
                b.budget_override = opts.vram_budget;
                b.min_weights = opts.vram_min_weights;
                if (opts.backend == .cuda) {
                    const L = b.libs.?;
                    try note(progress, "cuda ({s}): cublasLt {d}, cuDNN {d}\n", .{ b.deviceName(), L.lt.cublasLtGetVersion(), L.dnn.cudnnGetVersion() });
                } else {
                    try note(progress, "cuda dit: {s}\n", .{b.deviceName()});
                }
            } else |err| {
                try note(progress, "cuda unavailable ({t})\n", .{err});
                return error.BackendUnavailable;
            }
        }
        errdefer if (self.cu_be) |b| b.deinit();

        // MEASURED per-component VRAM attribution for the GUI meter: tag device
        // allocations by pipeline phase (set in generate()). Diffusion-only, the
        // LLM backend leaves this off, so its allocator hot path is untouched.
        if (self.cu_be) |b| b.enableMemTags();
        if (self.gpu_ctx) |c| c.enableMemTags();

        // Load all three models once; keep every mapping OPEN so weight pointers
        // stay valid across images. NO proactive evictWeights anywhere, the
        // encoder/DiT/VAE coexist under the default full-card budget, and a tight
        // budget lets the backend's LRU cache stream the overflow reactively.
        // The denoiser's container decides the architecture, so it is opened first
        // and its names are what `detectFamily` reads.
        try note(progress, "loading diffusion model...\n", .{});
        const t0 = std.Io.Clock.real.now(io).nanoseconds;
        var den_st = try Container.openNamed(gpa, io, opts.dit_path);
        errdefer den_st.deinit();
        const fam = try detectFamily(den_st.store());

        var t1 = t0;
        var t2 = t0;
        switch (fam) {
            .krea2 => {
                var m: Krea2Models = .{
                    .tok = undefined,
                    .enc_st = null,
                    .enc = undefined,
                    .dit_st = den_st,
                    .dit = undefined,
                    .vae_st = null,
                    .vae = undefined,
                    .enc_view = null,
                    .vae_view = null,
                };
                const den = try self.resolve(gpa, fam, .denoiser, m.dit_st.store(), null, false, opts.dit_path);
                m.dit = try dit_mod.DiT.load(gpa, den.store);
                errdefer m.dit.deinit();
                // The DiT loader detects its own prefix, so the resolver's view is not
                // needed past this point.
                if (den.view) |v| {
                    v.deinit(gpa);
                    gpa.destroy(v);
                }
                t1 = std.Io.Clock.real.now(io).nanoseconds;

                try note(progress, "loading text encoder...\n", .{});
                m.tok = try tokenizer_mod.Tokenizer.init(gpa);
                errdefer m.tok.deinit();

                m.enc_st = try openIfGiven(gpa, io, opts.text_encoder_path, opts.explicit_text_encoder);
                errdefer if (m.enc_st) |*st| st.deinit();
                const enc_r = try self.resolve(gpa, fam, .conditioner, m.dit_st.store(), storeOf(&m.enc_st), opts.explicit_text_encoder, opts.text_encoder_path);
                m.enc_view = enc_r.view;
                m.enc = try qwen3.TextEncoder.load(gpa, enc_r.store);
                errdefer m.enc.deinit();

                m.vae_st = try openIfGiven(gpa, io, opts.vae_path, opts.explicit_vae);
                errdefer if (m.vae_st) |*st| st.deinit();
                const vae_r = try self.resolve(gpa, fam, .decoder, m.dit_st.store(), storeOf(&m.vae_st), opts.explicit_vae, opts.vae_path);
                m.vae_view = vae_r.view;
                m.vae = try wan_vae.Decoder.load(gpa, vae_r.store);
                t2 = std.Io.Clock.real.now(io).nanoseconds;
                self.models = .{ .krea2 = m };
            },
            .zimage => {
                var m: ZImageModels = .{
                    .tok = undefined,
                    .enc_st = null,
                    .enc = undefined,
                    .dit_st = den_st,
                    .dit = undefined,
                    .vae_st = null,
                    .vae = undefined,
                    .enc_view = null,
                    .vae_view = null,
                };
                const den = try self.resolve(gpa, fam, .denoiser, m.dit_st.store(), null, false, opts.dit_path);
                m.dit = try zimage.DiT.load(gpa, den.store, zimage.z_image);
                errdefer m.dit.deinit();
                // The DiT loader detects its own prefix, so the resolver's view is
                // not needed past this point.
                if (den.view) |v| {
                    v.deinit(gpa);
                    gpa.destroy(v);
                }
                t1 = std.Io.Clock.real.now(io).nanoseconds;

                try note(progress, "loading text encoder...\n", .{});
                // The same Qwen2 BPE vocabulary krea2 uses, Z-Image's ComfyUI
                // tokenizer is `Qwen2Tokenizer` over the qwen2.5 vocab.
                m.tok = try tokenizer_mod.Tokenizer.init(gpa);
                errdefer m.tok.deinit();

                const te_path = if (opts.explicit_text_encoder) opts.text_encoder_path else defaultComponentPath(fam, .conditioner);
                m.enc_st = try openIfGiven(gpa, io, te_path, opts.explicit_text_encoder);
                errdefer if (m.enc_st) |*st| st.deinit();
                const enc_r = try self.resolve(gpa, fam, .conditioner, m.dit_st.store(), storeOf(&m.enc_st), opts.explicit_text_encoder, te_path);
                m.enc_view = enc_r.view;
                m.enc = try qwen3.TextEncoder.loadVariant(gpa, enc_r.store, .zimage);
                errdefer m.enc.deinit();

                const vae_path = if (opts.explicit_vae) opts.vae_path else defaultComponentPath(fam, .decoder);
                m.vae_st = try openIfGiven(gpa, io, vae_path, opts.explicit_vae);
                errdefer if (m.vae_st) |*st| st.deinit();
                const vae_r = try self.resolve(gpa, fam, .decoder, m.dit_st.store(), storeOf(&m.vae_st), opts.explicit_vae, vae_path);
                m.vae_view = vae_r.view;
                m.vae = try sd_vae.Decoder.load(gpa, vae_r.store, sd_vae.flux, "");
                t2 = std.Io.Clock.real.now(io).nanoseconds;
                self.models = .{ .zimage = m };
            },
            .mageflow => {
                var m: MageFlowModels = .{
                    .tok = undefined,
                    .enc_st = null,
                    .enc = undefined,
                    .dit_st = den_st,
                    .dit = undefined,
                    .vae_st = null,
                    .vae = undefined,
                    .enc_view = null,
                    .vae_view = null,
                };
                const den = try self.resolve(gpa, fam, .denoiser, m.dit_st.store(), null, false, opts.dit_path);
                m.dit = try mageflow.DiT.load(gpa, den.store);
                errdefer m.dit.deinit();
                // The DiT loader detects its own prefix, so the resolver's view is
                // not needed past this point.
                if (den.view) |v| {
                    v.deinit(gpa);
                    gpa.destroy(v);
                }
                t1 = std.Io.Clock.real.now(io).nanoseconds;

                try note(progress, "loading text encoder...\n", .{});
                // The same Qwen2 BPE vocabulary krea2 and Z-Image use.
                m.tok = try tokenizer_mod.Tokenizer.init(gpa);
                errdefer m.tok.deinit();

                const te_path = if (opts.explicit_text_encoder) opts.text_encoder_path else defaultComponentPath(fam, .conditioner);
                m.enc_st = try openIfGiven(gpa, io, te_path, opts.explicit_text_encoder);
                errdefer if (m.enc_st) |*st| st.deinit();
                const enc_r = try self.resolve(gpa, fam, .conditioner, m.dit_st.store(), storeOf(&m.enc_st), opts.explicit_text_encoder, te_path);
                m.enc_view = enc_r.view;
                m.enc = try qwen3.TextEncoder.loadVariant(gpa, enc_r.store, .mageflow);
                errdefer m.enc.deinit();

                const vae_path = if (opts.explicit_vae) opts.vae_path else defaultComponentPath(fam, .decoder);
                m.vae_st = try openIfGiven(gpa, io, vae_path, opts.explicit_vae);
                errdefer if (m.vae_st) |*st| st.deinit();
                const vae_r = try self.resolve(gpa, fam, .decoder, m.dit_st.store(), storeOf(&m.vae_st), opts.explicit_vae, vae_path);
                m.vae_view = vae_r.view;
                // Which codec the file holds, not which one the family prefers.
                m.vae = if (vae_r.store.get(mage_vae.probe) != null)
                    .{ .distilled = try mage_vae.MageVae.load(gpa, vae_r.store, "") }
                else
                    .{ .anchor = try sd_vae.Decoder.load(gpa, vae_r.store, sd_vae.flux2, "") };
                t2 = std.Io.Clock.real.now(io).nanoseconds;
                self.models = .{ .mageflow = m };
            },
            .fibo2 => {
                var m: Fibo2Models = .{
                    .tok = undefined,
                    .enc_st = null,
                    .enc = undefined,
                    .dit_st = den_st,
                    .dit = undefined,
                    .vae_st = null,
                    .vae = undefined,
                    .enc_view = null,
                    .vae_view = null,
                };
                const den = try self.resolve(gpa, fam, .denoiser, m.dit_st.store(), null, false, opts.dit_path);
                m.dit = try fibo2.DiT.load(gpa, den.store);
                errdefer m.dit.deinit();
                if (den.view) |v| {
                    v.deinit(gpa);
                    gpa.destroy(v);
                }
                t1 = std.Io.Clock.real.now(io).nanoseconds;

                try note(progress, "loading text encoder...\n", .{});
                m.tok = try tokenizer_mod.Tokenizer.init(gpa);
                errdefer m.tok.deinit();
                const te_path = if (opts.explicit_text_encoder) opts.text_encoder_path else defaultComponentPath(fam, .conditioner);
                m.enc_st = try openIfGiven(gpa, io, te_path, opts.explicit_text_encoder);
                errdefer if (m.enc_st) |*st| st.deinit();
                const enc_r = try self.resolve(gpa, fam, .conditioner, m.dit_st.store(), storeOf(&m.enc_st), opts.explicit_text_encoder, te_path);
                m.enc_view = enc_r.view;
                m.enc = try qwen3.TextEncoder.loadVariant(gpa, enc_r.store, .fibo2);
                errdefer m.enc.deinit();
                if (m.enc.cfg.hidden * fibo2_text.bundle_layers[0].len != m.dit.cfg.cap_dim or m.dit.cfg.nInject() + 1 != fibo2_text.bundle_layers.len) {
                    std.log.err("fibo2: the text encoder makes {d} bundles of {d}, the DiT reads {d} of {d}", .{ fibo2_text.bundle_layers.len, m.enc.cfg.hidden * 3, m.dit.cfg.nInject() + 1, m.dit.cfg.cap_dim });
                    return error.ShapeMismatch;
                }

                const vae_path = if (opts.explicit_vae) opts.vae_path else defaultComponentPath(fam, .decoder);
                m.vae_st = try openIfGiven(gpa, io, vae_path, opts.explicit_vae);
                errdefer if (m.vae_st) |*st| st.deinit();
                const vae_r = try self.resolve(gpa, fam, .decoder, m.dit_st.store(), storeOf(&m.vae_st), opts.explicit_vae, vae_path);
                m.vae_view = vae_r.view;
                m.vae = if (vae_r.store.get(mage_vae.probe) != null)
                    .{ .distilled = try mage_vae.MageVae.load(gpa, vae_r.store, "") }
                else
                    .{ .anchor = try sd_vae.Decoder.load(gpa, vae_r.store, sd_vae.flux2, "") };
                t2 = std.Io.Clock.real.now(io).nanoseconds;
                self.models = .{ .fibo2 = m };
            },
            .moss_image => {
                var m: MossImageModels = .{
                    .enc_st = null,
                    .enc = undefined,
                    .dit_st = den_st,
                    .dit = undefined,
                    .vae_st = null,
                    .vae = undefined,
                    .enc_view = null,
                    .vae_view = null,
                };
                const den = try self.resolve(gpa, fam, .denoiser, m.dit_st.store(), null, false, opts.dit_path);
                m.dit = try moss_image.DiT.load(gpa, den.store);
                errdefer m.dit.deinit();
                if (den.view) |v| {
                    v.deinit(gpa);
                    gpa.destroy(v);
                }
                t1 = std.Io.Clock.real.now(io).nanoseconds;

                try note(progress, "loading text encoder...\n", .{});
                const te_path = if (opts.explicit_text_encoder) opts.text_encoder_path else defaultComponentPath(fam, .conditioner);
                m.enc_st = try openIfGiven(gpa, io, te_path, opts.explicit_text_encoder);
                errdefer if (m.enc_st) |*st| st.deinit();
                const enc_r = try self.resolve(gpa, fam, .conditioner, m.dit_st.store(), storeOf(&m.enc_st), opts.explicit_text_encoder, te_path);
                m.enc_view = enc_r.view;
                m.enc = try moss_image_text.Encoder.load(gpa, enc_r.store);
                errdefer m.enc.deinit();
                if (m.enc.hidden() != m.dit.cfg.txt_dim) {
                    std.log.err("moss-image: the text encoder is {d} wide, the DiT reads {d}", .{ m.enc.hidden(), m.dit.cfg.txt_dim });
                    return error.ShapeMismatch;
                }

                const vae_path = if (opts.explicit_vae) opts.vae_path else defaultComponentPath(fam, .decoder);
                m.vae_st = try openIfGiven(gpa, io, vae_path, opts.explicit_vae);
                errdefer if (m.vae_st) |*st| st.deinit();
                const vae_r = try self.resolve(gpa, fam, .decoder, m.dit_st.store(), storeOf(&m.vae_st), opts.explicit_vae, vae_path);
                m.vae_view = vae_r.view;
                m.vae = if (vae_r.store.get(mage_vae.probe) != null)
                    .{ .distilled = try mage_vae.MageVae.load(gpa, vae_r.store, "") }
                else
                    .{ .anchor = try sd_vae.Decoder.load(gpa, vae_r.store, sd_vae.flux2, "") };
                t2 = std.Io.Clock.real.now(io).nanoseconds;
                self.models = .{ .moss_image = m };
            },
            .fibo => {
                var m: FiboModels = .{
                    .tok = undefined,
                    .enc_st = null,
                    .enc = undefined,
                    .dit_st = den_st,
                    .dit = undefined,
                    .vae_st = null,
                    .vae = undefined,
                    .enc_view = null,
                    .vae_view = null,
                };
                const den = try self.resolve(gpa, fam, .denoiser, m.dit_st.store(), null, false, opts.dit_path);
                m.dit = try fibo.DiT.load(gpa, den.store);
                errdefer m.dit.deinit();
                if (den.view) |v| {
                    v.deinit(gpa);
                    gpa.destroy(v);
                }
                t1 = std.Io.Clock.real.now(io).nanoseconds;

                try note(progress, "loading text encoder...\n", .{});
                m.tok = try tokenizer_mod.Tokenizer.initLlama3(gpa);
                errdefer m.tok.deinit();
                const te_path = if (opts.explicit_text_encoder) opts.text_encoder_path else defaultComponentPath(fam, .conditioner);
                m.enc_st = try openIfGiven(gpa, io, te_path, opts.explicit_text_encoder);
                errdefer if (m.enc_st) |*st| st.deinit();
                const enc_r = try self.resolve(gpa, fam, .conditioner, m.dit_st.store(), storeOf(&m.enc_st), opts.explicit_text_encoder, te_path);
                m.enc_view = enc_r.view;
                m.enc = try qwen3.TextEncoder.loadVariant(gpa, enc_r.store, .fibo);
                errdefer m.enc.deinit();
                if (m.enc.cfg.hidden != m.dit.cfg.te_dim or 2 * m.enc.cfg.hidden != m.dit.cfg.joint_dim) {
                    std.log.err("fibo: the text encoder is {d} wide, the DiT reads {d} and {d}", .{ m.enc.cfg.hidden, m.dit.cfg.te_dim, m.dit.cfg.joint_dim });
                    return error.ShapeMismatch;
                }

                const vae_path = if (opts.explicit_vae) opts.vae_path else defaultComponentPath(fam, .decoder);
                m.vae_st = try openIfGiven(gpa, io, vae_path, opts.explicit_vae);
                errdefer if (m.vae_st) |*st| st.deinit();
                const vae_r = try self.resolve(gpa, fam, .decoder, m.dit_st.store(), storeOf(&m.vae_st), opts.explicit_vae, vae_path);
                m.vae_view = vae_r.view;
                m.vae = try wan_vae.Decoder.load(gpa, vae_r.store);
                if (m.vae.latentChannels() != m.dit.cfg.channels or m.vae.scale() != fibo.spatial_scale) {
                    m.vae.deinit();
                    std.log.err("fibo: the VAE takes {d} channels at {d}x, the DiT makes {d} at 16x", .{ m.vae.latentChannels(), m.vae.scale(), m.dit.cfg.channels });
                    return error.ShapeMismatch;
                }
                t2 = std.Io.Clock.real.now(io).nanoseconds;
                self.models = .{ .fibo = m };
            },
            .qwen_image21 => {
                var m: QwenImage21Models = .{
                    .tok = undefined,
                    .enc_st = null,
                    .enc = undefined,
                    .dit_st = den_st,
                    .dit = undefined,
                    .vae_st = null,
                    .vae = undefined,
                    .enc_view = null,
                    .vae_view = null,
                };
                const den = try self.resolve(gpa, fam, .denoiser, m.dit_st.store(), null, false, opts.dit_path);
                m.dit = try qwen_image21.DiT.load(gpa, den.store);
                errdefer m.dit.deinit();
                if (den.view) |v| {
                    v.deinit(gpa);
                    gpa.destroy(v);
                }
                t1 = std.Io.Clock.real.now(io).nanoseconds;

                try note(progress, "loading text encoder...\n", .{});
                m.tok = try tokenizer_mod.Tokenizer.init(gpa);
                errdefer m.tok.deinit();
                const te_path = if (opts.explicit_text_encoder) opts.text_encoder_path else defaultComponentPath(fam, .conditioner);
                m.enc_st = try openIfGiven(gpa, io, te_path, opts.explicit_text_encoder);
                errdefer if (m.enc_st) |*st| st.deinit();
                const enc_r = try self.resolve(gpa, fam, .conditioner, m.dit_st.store(), storeOf(&m.enc_st), opts.explicit_text_encoder, te_path);
                m.enc_view = enc_r.view;
                m.enc = try qwen3.TextEncoder.loadVariant(gpa, enc_r.store, .qwen_image21);
                errdefer m.enc.deinit();
                if (m.enc.cfg.hidden != m.dit.cfg.txt_dim) {
                    std.log.err("qwen-image 2.1: the text encoder is {d} wide, the DiT reads {d}", .{ m.enc.cfg.hidden, m.dit.cfg.txt_dim });
                    return error.ShapeMismatch;
                }

                const vae_path = if (opts.explicit_vae) opts.vae_path else defaultComponentPath(fam, .decoder);
                m.vae_st = try openIfGiven(gpa, io, vae_path, opts.explicit_vae);
                errdefer if (m.vae_st) |*st| st.deinit();
                const vae_r = try self.resolve(gpa, fam, .decoder, m.dit_st.store(), storeOf(&m.vae_st), opts.explicit_vae, vae_path);
                m.vae_view = vae_r.view;
                m.vae = try wan_vae.Decoder.load(gpa, vae_r.store);
                if (m.vae.latentChannels() != m.dit.cfg.out_ch) {
                    m.vae.deinit();
                    std.log.err("qwen-image 2.1: the VAE takes {d} channels, the DiT makes {d}", .{ m.vae.latentChannels(), m.dit.cfg.out_ch });
                    return error.ShapeMismatch;
                }
                t2 = std.Io.Clock.real.now(io).nanoseconds;
                self.models = .{ .qwen_image21 = m };
            },
            .anima => {
                var m: AnimaModels = .{
                    .tok = undefined,
                    .t5 = undefined,
                    .enc_st = null,
                    .enc = undefined,
                    .dit_st = den_st,
                    .dit = undefined,
                    .vae_st = null,
                    .vae = undefined,
                    .enc_view = null,
                    .vae_view = null,
                };
                const den = try self.resolve(gpa, fam, .denoiser, m.dit_st.store(), null, false, opts.dit_path);
                m.dit = try anima.DiT.load(gpa, den.store, try anima.detectConfig(den.store));
                errdefer m.dit.deinit();
                // The DiT loader detects its own prefix, so the resolver's view is
                // not needed past this point.
                if (den.view) |v| {
                    v.deinit(gpa);
                    gpa.destroy(v);
                }
                t1 = std.Io.Clock.real.now(io).nanoseconds;

                try note(progress, "loading text encoder...\n", .{});
                // TWO tokenizers, because Anima tokenizes every prompt twice: the
                // Qwen2 BPE for the encoder branch (the same vocabulary krea2 and
                // Z-Image use) and SentencePiece Unigram for the `llm_adapter`'s own
                // T5-vocabulary embedding. Neither is optional and they are not
                // interchangeable, see `models/anima.zig`.
                m.tok = try tokenizer_mod.Tokenizer.init(gpa);
                errdefer m.tok.deinit();
                m.t5 = try t5_tokenizer.Tokenizer.init(gpa);
                errdefer m.t5.deinit();

                const te_path = if (opts.explicit_text_encoder) opts.text_encoder_path else defaultComponentPath(fam, .conditioner);
                m.enc_st = try openIfGiven(gpa, io, te_path, opts.explicit_text_encoder);
                errdefer if (m.enc_st) |*st| st.deinit();
                const enc_r = try self.resolve(gpa, fam, .conditioner, m.dit_st.store(), storeOf(&m.enc_st), opts.explicit_text_encoder, te_path);
                m.enc_view = enc_r.view;
                m.enc = try qwen3.TextEncoder.loadVariant(gpa, enc_r.store, .anima);
                errdefer m.enc.deinit();

                // The VAE is normally BUNDLED in the primary checkpoint here, so a
                // defaulted side path that does not exist is not an error, the
                // resolver falls through to the checkpoint's own copy.
                const vae_path = if (opts.explicit_vae) opts.vae_path else defaultComponentPath(fam, .decoder);
                m.vae_st = try openIfGiven(gpa, io, vae_path, opts.explicit_vae);
                errdefer if (m.vae_st) |*st| st.deinit();
                const vae_r = try self.resolve(gpa, fam, .decoder, m.dit_st.store(), storeOf(&m.vae_st), opts.explicit_vae, vae_path);
                m.vae_view = vae_r.view;
                m.vae = try wan_vae.Decoder.load(gpa, vae_r.store);
                t2 = std.Io.Clock.real.now(io).nanoseconds;
                self.models = .{ .anima = m };
            },
            // H3 is four components: the trunk plus a text encoder, a ViT3D video
            // decoder and a BigVGAN audio decoder, resolved independently, rendered
            // through `generateClip`. The image release is the first three, the
            // decoder single-frame, rendered through `generate`.
            .minimax_h3, .minimax_h3_image => {
                var m: MiniMaxH3Models = .{
                    .tok = undefined,
                    .enc_st = null,
                    .enc = undefined,
                    .dit_st = den_st,
                    .dit = undefined,
                    .vae_st = null,
                    .vae = undefined,
                    .audio_st = null,
                    .audio = null,
                    .enc_view = null,
                    .vae_view = null,
                    .audio_view = null,
                };
                const den = try self.resolve(gpa, fam, .denoiser, m.dit_st.store(), null, false, opts.dit_path);
                m.dit = try minimax_h3.DiT.load(gpa, den.store);
                errdefer m.dit.deinit();
                // The image checkpoints have no audio stream and sample on their PDD
                // grid, which the reference requires them to declare.
                if (m.dit.cfg.audio != (fam == .minimax_h3) or (fam == .minimax_h3_image and m.dit.cfg.pdd_steps == 1)) {
                    std.log.err("minimax_h3: the denoiser has {s} audio stream and {d} output head(s), not a {t} checkpoint", .{ if (m.dit.cfg.audio) "an" else "no", m.dit.cfg.pdd_steps, fam });
                    return error.UnsupportedCheckpoint;
                }
                if (den.view) |v| {
                    v.deinit(gpa);
                    gpa.destroy(v);
                }
                t1 = std.Io.Clock.real.now(io).nanoseconds;

                try note(progress, "loading text encoder...\n", .{});
                m.tok = try tokenizer_mod.Tokenizer.init(gpa);
                errdefer m.tok.deinit();
                m.enc_st = try openIfGiven(gpa, io, opts.text_encoder_path, opts.explicit_text_encoder);
                errdefer if (m.enc_st) |*st| st.deinit();
                const enc_r = try self.resolve(gpa, fam, .conditioner, m.dit_st.store(), storeOf(&m.enc_st), opts.explicit_text_encoder, opts.text_encoder_path);
                m.enc_view = enc_r.view;
                m.enc = try qwen3.TextEncoder.loadVariant(gpa, enc_r.store, .minimax_h3);
                errdefer m.enc.deinit();

                // Two decoders, resolved independently: the video VAE is a ViT3D
                // and the audio one a BigVGAN, and neither probe can match the
                // other's file.
                m.vae_st = try openIfGiven(gpa, io, opts.vae_path, opts.explicit_vae);
                errdefer if (m.vae_st) |*st| st.deinit();
                const vae_r = try self.resolve(gpa, fam, .decoder, m.dit_st.store(), storeOf(&m.vae_st), opts.explicit_vae, opts.vae_path);
                m.vae_view = vae_r.view;
                m.vae = try minimax_h3_vae.VideoDecoder.load(gpa, vae_r.store);
                errdefer m.vae.deinit();
                if ((m.vae.cfg.patch_t == 1) != (fam == .minimax_h3_image)) {
                    std.log.err("minimax_h3: the VAE decodes {d} frame(s) per latent, which is the other release's", .{m.vae.cfg.patch_t});
                    return error.UnsupportedCheckpoint;
                }

                errdefer if (m.audio_st) |*st| st.deinit();
                errdefer if (m.audio) |*a| a.deinit();
                if (fam == .minimax_h3) {
                    m.audio_st = try openIfGiven(gpa, io, opts.vae_2_path, opts.explicit_vae_2);
                    const aud_r = try self.resolve(gpa, fam, .decoder2, m.dit_st.store(), storeOf(&m.audio_st), opts.explicit_vae_2, opts.vae_2_path);
                    m.audio_view = aud_r.view;
                    m.audio = try minimax_h3_audio.AudioDecoder.load(gpa, aud_r.store);
                }

                t2 = std.Io.Clock.real.now(io).nanoseconds;
                self.models = if (fam == .minimax_h3) .{ .minimax_h3 = m } else .{ .minimax_h3_image = m };
            },
            .sd15, .sdxl => {
                const cfgs = sdConfigs(fam);

                var m: SdModels = .{
                    .tok = undefined,
                    .unet_st = den_st,
                    .enc_st = null,
                    .enc2_st = null,
                    .vae_st = null,
                    .clip = undefined,
                    .clip_g = null,
                    .unet = undefined,
                    .vae = undefined,
                    .clip_view = null,
                    .clip_g_view = null,
                    .vae_view = null,
                    .sigma_ladder = &.{},
                };
                const den = try self.resolve(gpa, fam, .denoiser, m.unet_st.store(), null, false, opts.dit_path);
                m.unet = try sd_unet.UNet.load(gpa, den.store, cfgs.unet, "");
                errdefer m.unet.deinit();
                if (den.view) |v| {
                    v.deinit(gpa);
                    gpa.destroy(v);
                }
                t1 = std.Io.Clock.real.now(io).nanoseconds;

                try note(progress, "loading text encoder...\n", .{});
                m.tok = try clip_tok.Tokenizer.init(gpa);
                errdefer m.tok.deinit();

                m.enc_st = try openIfGiven(gpa, io, opts.text_encoder_path, opts.explicit_text_encoder);
                errdefer if (m.enc_st) |*st| st.deinit();
                const clip_r = try self.resolve(gpa, fam, .conditioner, m.unet_st.store(), storeOf(&m.enc_st), opts.explicit_text_encoder, opts.text_encoder_path);
                m.clip_view = clip_r.view;
                m.clip_from_primary = clip_r.from_primary;
                m.clip = try clip_text.TextEncoder.load(gpa, clip_r.store, cfgs.clip, "");
                errdefer m.clip.deinit();

                // SDXL's second tower. It resolves independently, `--text-encoder`
                // overrides the *first* one, and a checkpoint carrying only CLIP-L is a
                // real (if unusual) split, so this gets its own resolution rather than
                // assuming both towers live wherever the first was found.
                //
                // Both `errdefer`s sit at case scope, not inside the `if`: scoped to the
                // block they would stop protecting these on any *later* failure (the VAE
                // load below), which is a leak only the test allocator would ever see.
                if (fam == .sdxl) m.enc2_st = try openIfGiven(gpa, io, opts.text_encoder_2_path, opts.explicit_text_encoder_2);
                errdefer if (m.enc2_st) |*st| st.deinit();
                if (fam == .sdxl) {
                    const g_r = try self.resolve(gpa, fam, .conditioner2, m.unet_st.store(), storeOf(&m.enc2_st), opts.explicit_text_encoder_2, opts.text_encoder_2_path);
                    m.clip_g_view = g_r.view;
                    m.clip_g_from_primary = g_r.from_primary;
                    m.clip_g = try clip_text.TextEncoder.load(gpa, g_r.store, clip_text.clip_g, "");
                }
                errdefer if (m.clip_g) |*c| c.deinit();

                m.vae_st = try openIfGiven(gpa, io, opts.vae_path, opts.explicit_vae);
                errdefer if (m.vae_st) |*st| st.deinit();
                const vae_r = try self.resolve(gpa, fam, .decoder, m.unet_st.store(), storeOf(&m.vae_st), opts.explicit_vae, opts.vae_path);
                m.vae_view = vae_r.view;
                m.vae = try sd_vae.Decoder.load(gpa, vae_r.store, cfgs.vae, "");
                errdefer m.vae.deinit();
                // Both SD architectures were trained on the same beta ladder, so the
                // sampler is shared verbatim.
                m.sigma_ladder = try sampler.sdSigmasFull(gpa);
                t2 = std.Io.Clock.real.now(io).nanoseconds;
                self.models = switch (fam) {
                    .sd15 => .{ .sd15 = m },
                    .sdxl => .{ .sdxl = m },
                    .krea2, .zimage, .anima, .minimax_h3, .minimax_h3_image, .sensenova, .mageflow, .moss_image, .qwen_image21, .fibo2, .fibo, .nemotron_image, .beers => unreachable,
                };
            },
            // One file, one model: the prompt is encoded by the trunk's own
            // understanding half and the canvas is already RGB, so there is no
            // second or third component to resolve. `t1` and `t2` land together.
            .sensenova => {
                var m: SenseNovaModels = .{
                    .tok = undefined,
                    .dit_st = den_st,
                    .dit = undefined,
                };
                const den = try self.resolve(gpa, fam, .denoiser, m.dit_st.store(), null, false, opts.dit_path);
                m.dit = try sensenova.Model.load(gpa, den.store, sensenova.u15_8b);
                errdefer m.dit.deinit();
                if (den.view) |v| {
                    v.deinit(gpa);
                    gpa.destroy(v);
                }
                m.tok = try sensenova.initTokenizer(gpa);
                t1 = std.Io.Clock.real.now(io).nanoseconds;
                t2 = t1;
                self.models = .{ .sensenova = m };
            },
            // One file: the LM encodes the prompt and the canvas is RGB.
            .beers => {
                var m: BeersModels = .{ .tok = undefined, .dit_st = den_st, .dit = undefined };
                const den = try self.resolve(gpa, fam, .denoiser, m.dit_st.store(), null, false, opts.dit_path);
                defer if (den.view) |v| {
                    v.deinit(gpa);
                    gpa.destroy(v);
                };
                m.dit = try beers.Model.load(gpa, den.store, beers.Config.sft);
                errdefer m.dit.deinit();
                m.tok = try tokenizer_mod.Tokenizer.init(gpa);
                t1 = std.Io.Clock.real.now(io).nanoseconds;
                t2 = t1;
                self.models = .{ .beers = m };
            },
            .nemotron_image => {
                if (opts.backend == .vulkan) {
                    try note(progress, "Nemotron-Labs-Image has no Vulkan forward yet; render it on CUDA or the CPU\n", .{});
                    return error.UnsupportedBackend;
                }
                var m: NemotronImageModels = .{
                    .dit_st = den_st,
                    .lm = undefined,
                    .tok = undefined,
                    .tmpl = undefined,
                    .vocab = undefined,
                    .vae_st = null,
                    .vae_view = null,
                    .decoder = undefined,
                };
                const den = try self.resolve(gpa, fam, .denoiser, m.dit_st.store(), null, false, opts.dit_path);
                if (den.view) |v| {
                    v.deinit(gpa);
                    gpa.destroy(v);
                }
                const g = switch (m.dit_st) {
                    .gguf => |*g| g,
                    else => return error.UnknownArchitecture,
                };
                m.lm = try nemotron_h.Model.load(gpa, g);
                errdefer m.lm.deinit();
                m.tok = try tokenizer_mod.Tokenizer.initFromGguf(gpa, g);
                errdefer m.tok.deinit();
                m.tmpl = (try chat_template.ChatTemplate.fromGguf(gpa, g)) orelse return error.MissingChatTemplate;
                errdefer m.tmpl.deinit();
                t1 = std.Io.Clock.real.now(io).nanoseconds;

                try note(progress, "loading image decoder...\n", .{});
                const vae_path = if (opts.explicit_vae) opts.vae_path else defaultComponentPath(fam, .decoder);
                m.vae_st = try openIfGiven(gpa, io, vae_path, opts.explicit_vae);
                errdefer if (m.vae_st) |*st| st.deinit();
                const vae_r = try self.resolve(gpa, fam, .decoder, m.dit_st.store(), storeOf(&m.vae_st), opts.explicit_vae, vae_path);
                m.vae_view = vae_r.view;
                m.decoder = try l24sq_vit.Model.load(gpa, vae_r.store);
                errdefer m.decoder.deinit();
                m.vocab = try nemotron_image.Vocab.fromTokenizer(&m.tok, m.decoder.cfg.codebook);
                t2 = std.Io.Clock.real.now(io).nanoseconds;
                self.models = .{ .nemotron_image = m };
            },
        }

        // The LoRAs go on last, after every base weight exists, and through
        // `self.models`: the attach stores pointers into the stack and hits
        // keyed on the base weights' tags, so it has to see the models at their
        // final addresses. It also has to happen before any device workspace is
        // sized, since the sidecar scratch comes from what is attached; the
        // denoiser builds those per render, well after.
        try self.loadLoras(io, opts, progress);

        // Async weight streaming via a BOUNDED pinned staging ring (4×128 MB =
        // 512 MB), NOT registerHost, we deliberately do NOT page-lock the ~12 GB
        // checkpoints (that filled RAM and stalled the box). Weights are read from
        // the page-cache-backed mmap (cold->disk, warm->RAM, always reclaimable) and
        // DMA'd off the main thread, so dit_cuda's block-N+1-ahead prefetch
        // overlaps block-N compute instead of a synchronous pageable copy per
        // weight on first touch. Bounded by the existing pin_budget/eviction, so a
        // tight --vram-budget still streams within VRAM bounds. Isolated
        // (cuda-stream-test, DiT-only): cold-load 10.1s->2.4s (cold disk) /
        // 2.8s->2.2s (warm), bit-identical, MemAvailable dropped only ~2 GB.
        if (self.cu_be) |b| {
            b.enableAsyncStreaming(io);
            // Feed the staging ring from the checkpoint FILE rather than its
            // mapping. The DiT is the one that matters (~13 GB, read once per
            // image before it is pinned); see Container.weightReader.
            // Every checkpoint this session opened: each reader answers only for
            // its own mapping, so registering all of them just means whichever one
            // a weight came from serves it. Gated by `safetensors.read_mode` inside
            // `readTo`, so `--mmap mmap` turns the whole thing off.
            switch (self.models) {
                .krea2 => |*m| {
                    b.ctx.addWeightReader(weightReader(&m.dit_st));
                    if (storeReader(&m.enc_st)) |wr| b.ctx.addWeightReader(wr);
                    if (storeReader(&m.vae_st)) |wr| b.ctx.addWeightReader(wr);
                },
                .zimage => |*m| {
                    b.ctx.addWeightReader(weightReader(&m.dit_st));
                    if (storeReader(&m.enc_st)) |wr| b.ctx.addWeightReader(wr);
                    if (storeReader(&m.vae_st)) |wr| b.ctx.addWeightReader(wr);
                },
                else => {},
            }
        }
        // `t1` is taken AFTER the denoiser and `t2` after the encoder + VAE, in
        // every one of the five arms above, which all load the denoiser first. This
        // labels must match that order. Reading them the other way round reports a slow
        // denoiser load as a slow ENCODER load: a W4A8 arm's 2.0 s of read-and-decode
        // shows up as `encoder 2.0s, dit+vae 0.3s`. Same class of mistake as a
        // mislabelled profiler bucket, the numbers were right and the names were not.
        try note(progress, "models loaded (denoiser {d:.1}s, encoder+vae {d:.1}s)\n", .{
            @as(f64, @floatFromInt(t1 - t0)) / 1e9, @as(f64, @floatFromInt(t2 - t1)) / 1e9,
        });

        return self;
    }

    /// Swap the DiT for one loaded from `store`, keeping the tokenizer, text
    /// encoder, VAE and backend exactly as they are.
    ///
    /// For sweeps that vary only the diffusion weights, the level-2 per-tensor
    /// attribution arm this was added for substitutes ONE tensor via
    /// `weights.Overlay` and re-measures, once per layer. Reloading a whole
    /// `Session` per point would re-load the text encoder and VAE (tens of seconds
    /// each) and, worse, re-encode the conditioning, which puts a difference in the
    /// *inputs* of a measurement whose entire claim is that the inputs are
    /// identical.
    ///
    /// `store` may be an overlay over `denoiserStore()`: this call does not
    /// touch `dit_st`, so the base container stays open and mapped. The caller owns
    /// `store` and everything it points at, and both must outlive the DiT.
    ///
    /// The new DiT is loaded *before* the old one is freed, so a failed load leaves
    /// the session intact and usable.
    pub fn replaceDenoiser(self: *Session, store: weights_mod.WeightStore) !void {
        // Device weight caches are keyed by HOST POINTER, so they must be dropped
        // whatever the family: the outgoing denoiser's arena is about to be freed,
        // and a later allocation reusing one of those addresses for a different
        // tensor would score a stale cache hit and compute with the wrong weights.
        // Cheap next to a reload, and the next forward re-uploads what fits.
        //
        // This must run for EVERY family. Skipping it for one that has GPU paths makes
        // a per-tensor patch a silent no-op: the host UNet holds the patched weight
        // while the device serves the cached original, which reports as a velocity
        // identical to the reference (cos 1.0) rather than as an error.
        if (self.cu_be) |b| {
            b.bindThread();
            b.evictWeights();
        }
        if (self.gpu_ctx) |c| c.evictWeights();

        switch (self.models) {
            .sd15, .sdxl => |*m| {
                // The substituted store may be prefixed either way (an overlay over a
                // full checkpoint keeps the container prefix; over a ggufy GGUF it does
                // not), so it goes through the same resolver the initial load used.
                const r = try resolveComponent(self.gpa, self.family(), .denoiser, store, null, false);
                defer if (r.view) |v| {
                    v.deinit(self.gpa);
                    self.gpa.destroy(v);
                };
                const fresh = try sd_unet.UNet.load(self.gpa, r.store, m.unet.cfg, "");
                m.unet.deinit();
                m.unet = fresh;
            },
            .krea2 => |*m| swapDit(&m.dit, try dit_mod.DiT.load(self.gpa, store)),
            .zimage => |*m| swapDit(&m.dit, try zimage.DiT.load(self.gpa, store, zimage.z_image)),
            .anima => |*m| swapDit(&m.dit, try anima.DiT.load(self.gpa, store, try anima.detectConfig(store))),
            .minimax_h3, .minimax_h3_image => |*m| swapDit(&m.dit, try minimax_h3.DiT.load(self.gpa, store)),
            .sensenova => |*m| swapDit(&m.dit, try sensenova.Model.load(self.gpa, store, sensenova.u15_8b)),
            .nemotron_image => return error.AutoregressiveFamily,
            .beers => |*m| swapDit(&m.dit, try beers.Model.load(self.gpa, store, beers.Config.sft)),
            .mageflow => |*m| swapDit(&m.dit, try mageflow.DiT.load(self.gpa, store)),
            .moss_image => |*m| swapDit(&m.dit, try moss_image.DiT.load(self.gpa, store)),
            .fibo2 => |*m| swapDit(&m.dit, try fibo2.DiT.load(self.gpa, store)),
            .fibo => |*m| swapDit(&m.dit, try fibo.DiT.load(self.gpa, store)),
            .qwen_image21 => |*m| swapDit(&m.dit, try qwen_image21.DiT.load(self.gpa, store)),
        }
    }

    fn swapDit(slot: anytype, fresh: @TypeOf(slot.*)) void {
        slot.deinit();
        slot.* = fresh;
    }

    /// The prefix the denoiser's own weights sit under inside `denoiserStore()`,
    /// or `""` when the container holds nothing else (ggufy's model-only GGUF, and
    /// every krea2 DiT).
    ///
    /// A caller that enumerates `denoiserStore().names()` needs this: a bundled SD
    /// checkpoint's container also holds the CLIP and VAE tensors, and patching one
    /// of those through a *denoiser* overlay is a silent no-op that measures as
    /// zero damage rather than as an error.
    pub fn denoiserPrefix(self: *const Session) []const u8 {
        const store = self.denoiserStore();
        const spec = componentSpec(self.family(), .denoiser) catch return "";
        for (spec.prefixes) |pfx| {
            var buf: [256]u8 = undefined;
            for (spec.probes) |probe| {
                if (pfx.len + probe.len > buf.len) continue;
                @memcpy(buf[0..pfx.len], pfx);
                @memcpy(buf[pfx.len..][0..probe.len], probe);
                if (store.get(buf[0 .. pfx.len + probe.len]) != null) return pfx;
            }
        }
        return "";
    }

    /// Device bytes this diffusion session's backend currently holds (weights +
    /// activations). 0 for non-CUDA backends. Read by the GUI status bar.
    /// Bind this session's CUDA context to the calling thread.
    ///
    /// A CUDA context is per THREAD, so anything driving the model from a thread
    /// other than the one that loaded it gets `CUDA_ERROR_INVALID_CONTEXT` on the
    /// first allocation and silently falls back to the CPU.
    pub fn bindDevice(self: *Session) void {
        if (self.cu_be) |b| b.bindThread();
    }

    pub fn deviceUsed(self: *const Session) u64 {
        if (self.cu_be) |b| return b.deviceUsed();
        if (self.gpu_ctx) |c| return c.device_used;
        return 0;
    }

    /// What the card holds, whichever backend this session runs on: CUDA
    /// through `cuMemGetInfo`, Vulkan through `VK_EXT_memory_budget`. Null with
    /// no device, or when the query failed. Reads the current context, so the
    /// caller must be on a thread that bound this backend.
    pub const VramInfo = struct { free: u64, total: u64, proc: u64 };

    pub fn vramInfo(self: *const Session) ?VramInfo {
        if (self.cu_be) |b| {
            const mi = b.ctx.memGetInfo() orelse return null;
            return .{ .free = mi.free, .total = mi.total, .proc = b.deviceUsed() };
        }
        if (self.gpu_ctx) |c| {
            const mi = c.memGetInfo() orelse return null;
            return .{ .free = mi.free, .total = mi.total, .proc = mi.proc };
        }
        return null;
    }

    /// Free VRAM (bytes) on the card, for the GUI's offload telemetry. 0 with
    /// no device or no answer.
    pub fn freeVram(self: *const Session) u64 {
        return if (self.vramInfo()) |v| v.free else 0;
    }

    /// MEASURED per-component VRAM breakdown for the GUI meter. Reads the live
    /// per-tag counters the allocator maintains (both CUDA and Vulkan backends).
    /// `latent` is the measured per-image working set (GPU session, activation
    /// workspace, live-preview decode) plus the small untagged remainder (init
    /// overhead, pools), so the parts always sum to `deviceUsed`.
    pub fn vramBreakdown(self: *const Session) VramBreakdown {
        const total = self.deviceUsed();
        if (total == 0) return .{};
        var b: VramBreakdown = .{};
        if (self.cu_be) |be| {
            b = .{ .te = be.memTagUsed(.te), .dit = be.memTagUsed(.dit), .vae = be.memTagUsed(.vae), .latent = be.memTagUsed(.latent) };
        } else if (self.gpu_ctx) |c| {
            b = .{ .te = c.memTagUsed(.te), .dit = c.memTagUsed(.dit), .vae = c.memTagUsed(.vae), .latent = c.memTagUsed(.latent) };
        }
        return foldUntagged(b, total);
    }

    /// Fold the untagged remainder of `total` into `latent` so the breakdown's
    /// parts sum to `total` (the meter's segments must account for every byte
    /// of `deviceUsed`, or the difference would misrender as "system" VRAM).
    fn foldUntagged(b: VramBreakdown, total: u64) VramBreakdown {
        var out = b;
        out.latent += total -| b.te -| b.dit -| b.vae -| b.latent;
        return out;
    }

    /// Tag subsequent device allocations with the current pipeline phase (on
    /// whichever backend is active). See generate().
    fn setMemTag(self: *Session, tag: MemTag) void {
        if (self.cu_be) |b| b.setMemTag(tag);
        if (self.gpu_ctx) |c| c.setMemTag(tag);
    }

    /// Free resident weights to fit `budget` bytes (GUI VRAM limit lowered while
    /// the queue is idle). The next generate() re-uploads what fits its budget.
    /// Caller must ensure no diffusion worker is in flight.
    pub fn trimToBudget(self: *Session, budget: u64) void {
        if (self.cu_be) |b| {
            b.bindThread();
            b.trimToBudget(budget);
        } else if (self.gpu_ctx) |c| {
            c.trimToBudget(budget);
        }
    }

    /// Incrementally free resident weights down to `target` bytes (LRU), returning
    /// the bytes freed. Unlike `trimToBudget` (all-or-nothing, `evictWeights`
    /// drops the whole cache when over budget), this frees only the excess, so the
    /// rest stays resident and the next image reloads less. This is diffusion's
    /// live VRAM-yield lever, the analog of the LLM stepper's `offloadToBudget`
    /// so the cross-model `vram.Arbiter` can shrink an idle image model to make
    /// room for a growing LLM. Caller ensures no diffusion worker is in flight;
    /// no-op already under `target` or on a non-device backend.
    pub fn giveUpToBudget(self: *Session, target: u64) u64 {
        const used = self.deviceUsed();
        if (used <= target) return 0;
        const want = used - target;
        if (self.cu_be) |b| {
            b.bindThread();
            return b.evictToFree(want);
        }
        if (self.gpu_ctx) |c| return c.evictToFree(want);
        return 0;
    }

    pub fn deinit(self: *Session) void {
        const gpa = self.gpa;
        // The session may be torn down from a different thread than it was used
        // on (the GUI frees it on the UI thread when the image queue drains);
        // CUDA's "current context" is per-thread, so bind before freeing device
        // memory / destroying the context.
        if (self.cu_be) |b| b.bindThread();
        // The LoRA stack goes before the backend teardown for the same reason
        // the checkpoints go after it: the stack's factors are views into the
        // LoRA containers' mappings, and the device weight cache is keyed on
        // those host pointers.
        self.dropLoras();
        self.side_encodes.clear(gpa);
        if (self.models == .nemotron_image) if (self.models.nemotron_image.cuda_lm) |*lm| lm.deinit();
        // Tear the compute backend down FIRST, before unmapping the checkpoint
        // safetensors below. The CUDA backend's prefetch thread streams weights
        // straight from those mmaps and DRAINS its queued requests as it joins
        // (Backend.deinit's contract: "the caller munmaps after Backend.deinit").
        // The old order unmapped first, so when a forward aborted mid-stream
        // (e.g. an OOM under VRAM pressure left a block's prefetches queued) the
        // still-draining thread read the freed DiT mapping -> SIGSEGV during
        // teardown. Stopping the thread first keeps the mappings valid until no
        // one reads them.
        if (self.gpu_ctx) |ctx| {
            ops.matmul.gpu_dispatch = null;
            ctx.deinit();
        }
        if (self.cu_be) |b| b.deinit();
        switch (self.models) {
            .nemotron_image => |*m| {
                m.decoder.deinit();
                if (m.vae_view) |v| {
                    v.deinit(gpa);
                    gpa.destroy(v);
                }
                if (m.vae_st) |*st| st.deinit();
                m.tmpl.deinit();
                m.tok.deinit();
                m.lm.deinit();
                m.dit_st.deinit();
            },
            .krea2 => |*m| {
                m.vae.deinit();
                m.dit.deinit();
                m.enc.deinit();
                inline for (.{ &m.enc_view, &m.vae_view }) |slot| if (slot.*) |v| {
                    v.deinit(gpa);
                    gpa.destroy(v);
                };
                if (m.enc_st) |*st| st.deinit();
                if (m.vae_st) |*st| st.deinit();
                m.dit_st.deinit();
                m.tok.deinit();
            },
            .zimage => |*m| {
                m.vae.deinit();
                m.dit.deinit();
                m.enc.deinit();
                inline for (.{ &m.enc_view, &m.vae_view }) |slot| if (slot.*) |v| {
                    v.deinit(gpa);
                    gpa.destroy(v);
                };
                if (m.enc_st) |*st| st.deinit();
                if (m.vae_st) |*st| st.deinit();
                m.dit_st.deinit();
                m.tok.deinit();
            },
            .fibo => |*m| {
                m.vae.deinit();
                m.dit.deinit();
                m.enc.deinit();
                inline for (.{ &m.enc_view, &m.vae_view }) |slot| if (slot.*) |v| {
                    v.deinit(gpa);
                    gpa.destroy(v);
                };
                if (m.enc_st) |*st| st.deinit();
                if (m.vae_st) |*st| st.deinit();
                m.dit_st.deinit();
                m.tok.deinit();
            },
            .fibo2 => |*m| {
                m.vae.deinit();
                m.dit.deinit();
                m.enc.deinit();
                inline for (.{ &m.enc_view, &m.vae_view }) |slot| if (slot.*) |v| {
                    v.deinit(gpa);
                    gpa.destroy(v);
                };
                if (m.enc_st) |*st| st.deinit();
                if (m.vae_st) |*st| st.deinit();
                m.dit_st.deinit();
                m.tok.deinit();
            },
            .mageflow => |*m| {
                if (m.vit) |*v| v.deinit();
                m.vae.deinit();
                m.dit.deinit();
                m.enc.deinit();
                inline for (.{ &m.enc_view, &m.vae_view }) |slot| if (slot.*) |v| {
                    v.deinit(gpa);
                    gpa.destroy(v);
                };
                if (m.enc_st) |*st| st.deinit();
                if (m.vae_st) |*st| st.deinit();
                m.dit_st.deinit();
                m.tok.deinit();
            },
            .qwen_image21 => |*m| {
                m.vae.deinit();
                m.dit.deinit();
                m.enc.deinit();
                inline for (.{ &m.enc_view, &m.vae_view }) |slot| if (slot.*) |v| {
                    v.deinit(gpa);
                    gpa.destroy(v);
                };
                if (m.enc_st) |*st| st.deinit();
                if (m.vae_st) |*st| st.deinit();
                m.dit_st.deinit();
                m.tok.deinit();
            },
            .moss_image => |*m| {
                m.vae.deinit();
                m.dit.deinit();
                m.enc.deinit();
                inline for (.{ &m.enc_view, &m.vae_view }) |slot| if (slot.*) |v| {
                    v.deinit(gpa);
                    gpa.destroy(v);
                };
                if (m.enc_st) |*st| st.deinit();
                if (m.vae_st) |*st| st.deinit();
                m.dit_st.deinit();
            },
            .anima => |*m| {
                m.vae.deinit();
                m.dit.deinit();
                m.enc.deinit();
                inline for (.{ &m.enc_view, &m.vae_view }) |slot| if (slot.*) |v| {
                    v.deinit(gpa);
                    gpa.destroy(v);
                };
                if (m.enc_st) |*st| st.deinit();
                if (m.vae_st) |*st| st.deinit();
                m.dit_st.deinit();
                m.t5.deinit();
                m.tok.deinit();
            },
            .minimax_h3, .minimax_h3_image => |*m| {
                if (m.audio) |*a| a.deinit();
                m.vae.deinit();
                // The DiT points into the sidecar, which points into its
                // container, so they unwind in that order.
                m.dit.deinit();
                if (m.vit) |*v| v.deinit();
                if (m.venc) |*v| v.deinit();
                if (m.aenc) |*v| v.deinit();
                if (m.aenc_cu) |*v| v.deinit();
                if (m.venc_cu) |*v| v.deinit();
                if (m.audio_cu) |*s| s.deinit();
                m.enc.deinit();
                inline for (.{ &m.enc_view, &m.vae_view, &m.audio_view }) |slot| if (slot.*) |v| {
                    v.deinit(gpa);
                    gpa.destroy(v);
                };
                if (m.enc_st) |*st| st.deinit();
                if (m.vae_st) |*st| st.deinit();
                if (m.audio_st) |*st| st.deinit();
                m.dit_st.deinit();
                m.tok.deinit();
            },
            .sd15, .sdxl => |*m| {
                gpa.free(m.sigma_ladder);
                if (m.empty_ref) |e| gpa.free(e);
                if (m.empty_ref_g) |e| gpa.free(e);
                m.vae.deinit();
                m.clip.deinit();
                if (m.clip_g) |*c| c.deinit();
                m.unet.deinit();
                inline for (.{ &m.clip_view, &m.clip_g_view, &m.vae_view }) |slot| if (slot.*) |v| {
                    v.deinit(gpa);
                    gpa.destroy(v);
                };
                if (m.enc_st) |*st| st.deinit();
                if (m.enc2_st) |*st| st.deinit();
                if (m.vae_st) |*st| st.deinit();
                m.unet_st.deinit();
                m.tok.deinit();
            },
            .sensenova => |*m| {
                m.dit.deinit();
                m.dit_st.deinit();
                m.tok.deinit();
            },
            .beers => |*m| {
                m.dit.deinit();
                m.dit_st.deinit();
                m.tok.deinit();
            },
        }
        gpa.destroy(self);
    }

    /// Generate one image, reusing the loaded models. Rebuilds only the
    /// per-image state: conditioning, the DiT session/workspace (depend on the
    /// prompt AND resolution), the noise latent, and the schedule.
    /// This session's sigma table, `model_sampling.sigmas`, the thing a scheduler
    /// reads. krea2's is the shift-parameterized flux formula; the SD family's is the
    /// beta ladder it already caches, borrowed (so this allocates nothing, and the
    /// slice lives as long as the session).
    pub fn sigmaTable(self: *const Session, shift: f32) sampler.SigmaTable {
        return familySigmaTable(self.family(), self.sigmaLadder(), shift);
    }

    /// SD's sigma ladder, or MiniMax-H3-Image's PDD grid; empty for the other flow
    /// families, which have none.
    fn sigmaLadder(self: *const Session) []const f32 {
        return switch (self.models) {
            .sd15, .sdxl => |*m| m.sigma_ladder,
            .minimax_h3_image => |*m| m.dit.pdd_grid,
            else => &.{},
        };
    }

    /// The sigma schedule this session's family samples with, descending and ending at
    /// 0, using each family's default scheduler, which is the behaviour that
    /// predates schedulers being selectable (`simple` for krea2, `normal` for SD).
    /// krea2 reads `shift`; SD1.5 ignores it (its ladder comes from the training betas),
    /// which is why this is a method rather than the free `pipeline.schedule`, a caller
    /// that cannot see the family cannot pick.
    pub fn schedule(self: *const Session, gpa: std.mem.Allocator, steps: usize, shift: f32) ![]f32 {
        return self.scheduleWith(gpa, steps, shift, null);
    }

    /// `schedule` with an explicit scheduler; null means the family default.
    ///
    /// The result is not always `steps + 1` long. `ddim_uniform` strides the sigma
    /// table and `beta` de-duplicates repeated rungs, so 30 requested steps can come
    /// back as 31 or fewer. Drive a sampling loop off `sigmas.len - 1`, `generate`
    /// does, and hardcoding `opts.steps` instead would read one past the end.
    pub fn scheduleWith(
        self: *const Session,
        gpa: std.mem.Allocator,
        steps: usize,
        shift: f32,
        sched: ?sampler.Scheduler,
    ) ![]f32 {
        return self.scheduleAt(gpa, steps, shift, sched, 0, 0);
    }

    /// `scheduleWith` for a render of `lat_h` x `lat_w`, which lets Qwen-Image 2.1's
    /// `reference` schedule use the exact mu its f32 `shift` was rounded from.
    pub fn scheduleAt(
        self: *const Session,
        gpa: std.mem.Allocator,
        steps: usize,
        shift: f32,
        sched: ?sampler.Scheduler,
        lat_h: usize,
        lat_w: usize,
    ) ![]f32 {
        return familySchedule(gpa, self.family(), self.sigmaLadder(), steps, shift, sched, lat_h, lat_w);
    }

    /// The shift this session's sigma table should use, honouring an explicit
    /// request and otherwise taking the family's own trained value.
    ///
    /// Z-Image's is 3.0 (`supported_models.py::ZImage.sampling_settings`, and
    /// the official ComfyUI template sets it again explicitly through a
    /// `ModelSamplingAuraFlow` node). Rendering it on krea2's 1.15 is not an error,
    /// it is a valid schedule that puts the steps in the wrong places, which at 8
    /// steps is the difference between a finished image and a smeared one.
    pub fn resolvedShift(self: *const Session, opts: Options) f32 {
        if (opts.explicit_shift) return opts.shift;
        const shape = self.latentShape(opts.width, opts.height, 1) catch return defaultShift(self.family());
        return defaultShiftAt(self.family(), shape.h, shape.w);
    }

    /// The standard deviation of the noise this family was trained to remove at sigma 1,
    /// for a latent of `shape`: the initial latent and a stochastic sampler's injected
    /// noise are both drawn at it.
    pub fn noiseUnit(self: *const Session, shape: LatentShape) f32 {
        return switch (self.models) {
            .sensenova => sensenova.resolutionNoiseScale(sensenova.u15_8b, shape.h, shape.w),
            // In cells: 4 from 1024 px up.
            .beers => beers.noiseScale(shape.h, shape.w),
            else => 1,
        };
    }

    /// Scale a freshly drawn unit-normal latent to `sigmas[0]`, the way this family
    /// starts a trajectory. A method for the same reason `schedule` is one: the two
    /// parameterizations disagree and a caller that cannot see the family cannot pick.
    ///
    /// krea2 (flow matching) multiplies by `sigma0`, which is exactly 1.0, a
    /// bit-identical no-op. The SD family multiplies by `sqrt(1 + sigma0²)`; see
    /// `sampler.sdScaleInitialNoise` for why that is not the same as `sigma0` and what
    /// getting it wrong costs.
    ///
    /// `shape` is for `noiseUnit`.
    pub fn scaleInitialNoise(self: *const Session, x: []f32, sigma0: f32, shape: LatentShape) void {
        switch (self.models) {
            .nemotron_image => {},
            // All three flow-matching families: a multiply by `sigma0`, which for
            // each of them is exactly 1.0 at the top of the schedule (Z-Image's and
            // Anima's `time_snr_shift(3, 1)` is 3/3), so it is a bit-identical no-op.
            .krea2, .zimage, .anima, .minimax_h3, .minimax_h3_image, .mageflow, .moss_image, .qwen_image21, .fibo2, .fibo => sampler.scaleInitialNoise(x, sigma0),
            // Leaving `noiseUnit` out does not soften the image, it renders noise.
            .sensenova, .beers => sampler.scaleInitialNoise(x, sigma0 * self.noiseUnit(shape)),
            // Under `--compat a1111` this is the BARE sigma: A1111's
            // `sgm_noise_multiplier` defaults to False, and its own description of the
            // option ("match initial noise to official SDXL implementation - only useful
            // for reproducing images") is an admission that its default is the odd one
            // out. Both forms render; they render different images.
            .sd15, .sdxl => if (self.compat.sgm_noise_multiplier)
                sampler.sdScaleInitialNoise(x, sigma0)
            else
                sampler.scaleInitialNoise(x, sigma0),
        }
    }

    /// The half-logSNR parameterization this family's denoiser is trained in, what a
    /// higher-order sampler needs and Euler does not. A method for the same reason
    /// `schedule` is one, and the failure mode is worse: `flow` on an SD ladder is
    /// NaN from the first step, `eps` on a krea2 schedule silently integrates the
    /// wrong ODE. See `sampler.Parameterization`.
    pub fn parameterization(self: *const Session) sampler.Parameterization {
        return switch (self.models) {
            .krea2, .zimage, .anima, .minimax_h3, .minimax_h3_image, .sensenova, .mageflow, .moss_image, .qwen_image21, .fibo2, .fibo, .beers => .flow,
            .sd15, .sdxl => .eps,
            // Never sampled; an answer only so this is total.
            .nemotron_image => .flow,
        };
    }

    /// Residual-stream steering (`dit.ActSteer`), krea2 only. False when the family
    /// has no hook, so a caller can say so rather than steering nothing.
    pub fn setActSteer(self: *Session, st: ?dit_mod.ActSteer) bool {
        switch (self.models) {
            .krea2 => |*m| {
                m.dit.act_steer = st;
                return true;
            },
            else => return false,
        }
    }

    /// Blocks and width a direction set must cover, or null where there is no hook.
    pub fn actShape(self: *const Session) ?struct { blocks: usize, features: usize } {
        return switch (self.models) {
            .krea2 => |*m| .{ .blocks = m.dit.blocks.len, .features = dit_mod.features },
            else => null,
        };
    }

    /// Latent channel count for this family, 16 for krea2's Wan VAE, 4 for SD's
    /// AutoencoderKL. A caller sizing its own latent needs this.
    pub fn latentChannels(self: *const Session) usize {
        return switch (self.models) {
            .krea2 => wan_vae.latent_channels,
            .zimage => zimage.latent_channels,
            // Anima uses krea2's Wan VAE, so it is the same 16-channel latent in the
            // same normalization, see `latentPreviewInto` and `decodePlanar`.
            .anima => anima.latent_channels,
            // The VISUAL stream's channels. H3's audio stream has its own count
            // (32) and is not part of this answer; `LatentShape` carries both.
            .minimax_h3, .minimax_h3_image => minimax_h3.latent_channels,
            // Not a latent: SenseNova's canvas is the RGB image itself.
            .sensenova => sensenova.latent_channels,
            .mageflow => mageflow.channels,
            .moss_image => |*m| m.dit.cfg.channels,
            .qwen_image21 => |*m| m.dit.cfg.out_ch,
            .fibo2 => |*m| m.dit.cfg.channels,
            .fibo => |*m| m.dit.cfg.channels,
            .sd15, .sdxl => |*m| m.unet.cfg.channels,
            // No latent: the render is codebook tokens, decoded straight to pixels.
            .nemotron_image => 0,
            // One channel per pixel of a 16x16 RGB cell.
            .beers => beers.cell_dim,
        };
    }

    /// How this family's conditioning buffer is laid out, for anything that walks it
    /// without knowing the family. Nothing else answers this: the row widths are
    /// recomputed at each `encodeText` arm, and `Cond` carries only `seq`.
    ///
    /// `segs` is the DEPTH axis: krea2 stacks one hidden state per encoder tap,
    /// SDXL concatenates CLIP-L then CLIP-G, SenseNova holds a K and a V per trunk
    /// layer. A family with one segment has no depth to speak of, and says so with
    /// `segs = 1` rather than by being absent.
    pub const CondLayout = struct {
        /// Tokens, or anima's adapter rows.
        rows: usize,
        /// Depth segments per row.
        segs: usize,
        /// Elements per segment.
        w: usize,
        /// SDXL only: the second segment's width, since CLIP-L and CLIP-G differ.
        /// 0 means every segment is `w` wide.
        w2: usize = 0,
        /// SenseNova only: the buffer is `[seg][rows][w]`, depth outermost, where
        /// every other family is `[rows][seg][w]`. Walking it the other way writes a
        /// depth curve across the token axis and renders something plausible and
        /// wrong.
        segs_outer: bool = false,
        /// Consecutive segments sharing one depth: 2 for SenseNova, whose K and V
        /// belong to the same layer.
        t_period: usize = 1,

        pub fn segLen(self: CondLayout, s: usize) usize {
            return if (s == 1 and self.w2 != 0) self.w2 else self.w;
        }

        /// Element offset of segment `s` of row `r`.
        pub fn offset(self: CondLayout, s: usize, r: usize) usize {
            if (self.segs_outer) return (s * self.rows + r) * self.w;
            var base = r * self.rowWidth();
            for (0..s) |i| base += self.segLen(i);
            return base;
        }

        pub fn rowWidth(self: CondLayout) usize {
            var n: usize = 0;
            for (0..self.segs) |i| n += self.segLen(i);
            return n;
        }

        pub fn len(self: CondLayout) usize {
            return self.rows * self.rowWidth();
        }

        /// Normalized depth of segment `s`: 0 at the shallowest, exactly 1 at the
        /// deepest, and 0 when there is only one.
        pub fn depth(self: CondLayout, s: usize) f32 {
            const steps = self.segs / self.t_period;
            if (steps <= 1) return 0;
            const i: f32 = @floatFromInt(s / self.t_period);
            return i / @as(f32, @floatFromInt(steps - 1));
        }
    };

    /// The conditioning's own sigma ceiling, where `noise_curve.sanitize` caps at 1.
    ///
    /// That cap suits the LLM, whose sigma multiplies a quantization scale, so past 1
    /// the scale flips sign. Here sigma is additive and relative to the RMS, so 1.0 is
    /// just "noise as loud as the signal" and renders fine. 8 leaves the signal an
    /// eighth of the noise, which is as close to none as matters.
    pub const max_cond_sigma: f32 = 8;

    fn condSigma(v: f32) f32 {
        if (!std.math.isFinite(v) or v <= 0) return 0;
        return @min(v, max_cond_sigma);
    }

    /// Add a seeded, curve-shaped perturbation to a conditioning buffer.
    ///
    /// Two orderings matter. Scale by each segment's own RMS, or one `amount` means
    /// different things per family (krea2's late taps are unnormalized, anima's
    /// adapter output is not). And draw ONCE over the whole buffer before shaping, so
    /// an amplitude sweep is a ray rather than a fresh direction at every amount.
    ///
    /// `amount` 0 adds exactly zero, so off is bit-identical with no special case.
    pub fn perturbCondBuffer(
        gpa: std.mem.Allocator,
        data: []f32,
        lay: CondLayout,
        curve: []const u8,
        amount: f32,
        seed: u64,
        shape: CondNoise.Shape,
        keep_norm: bool,
    ) !void {
        if (curve.len == 0 or amount == 0 or data.len == 0) return;
        std.debug.assert(lay.len() == data.len);

        const g = try gpa.alloc(f32, data.len);
        defer gpa.free(g);
        philox_rng.randn(g, seed);

        const n: f32 = @floatFromInt(lay.rows);
        for (0..lay.segs) |s| {
            const t = lay.depth(s);
            const w = lay.segLen(s);

            // The segment's RMS over every row, so a curve cannot make one token's
            // noise depend on that token's own magnitude -- a near-zero pad row would
            // otherwise receive near-zero noise and the pad region would be exempt.
            var sum: f64 = 0;
            for (0..lay.rows) |r| {
                const off = lay.offset(s, r);
                for (data[off..][0..w]) |v| sum += @as(f64, v) * v;
            }
            const rms: f32 = @floatCast(@sqrt(sum / @as(f64, @floatFromInt(lay.rows * w))));
            if (rms == 0) continue;

            for (0..lay.rows) |r| {
                const sigma = condSigma(noise_curve.eval(curve, .{
                    .t = t,
                    .l = @floatFromInt(r),
                    .n = n,
                    .a = amount,
                }) catch 0);
                if (sigma == 0) continue;
                const off = lay.offset(s, r);
                // `.shared` reads the row's FIRST segment's draw for every segment, so
                // the 12 taps of a token move together instead of independently.
                // Unequal segment widths mean the segments are different ENCODERS
                // (SDXL's CLIP-L and CLIP-G), not depths of one stream, so there is
                // nothing for them to share and `.shared` falls back.
                const goff = if (shape == .shared and lay.w2 == 0) lay.offset(0, r) else off;
                const dst = data[off..][0..w];
                const src = g[goff..][0..w];

                var before: f64 = 0;
                if (keep_norm) for (dst) |v| {
                    before += @as(f64, v) * v;
                };

                const scale = sigma * rms;
                for (dst, src) |*v, z| v.* += scale * z;

                if (keep_norm and before > 0) {
                    var after: f64 = 0;
                    for (dst) |v| after += @as(f64, v) * v;
                    if (after > 0) {
                        const renorm: f32 = @floatCast(@sqrt(before / after));
                        for (dst) |*v| v.* *= renorm;
                    }
                }
            }
        }
    }

    /// One unit direction per segment: the mean of `text`'s conditioning over its
    /// tokens, minus the empty prompt's, normalized. Caller owns the result.
    ///
    /// Per SEGMENT rather than one direction shared across them, and that matters on
    /// krea2: its tap projector is a signed sum (mid taps positive, deep negative),
    /// so one direction added uniformly to all 12 taps is multiplied by `sum(w)` =
    /// -1.38 instead of `sum|w|` = 6.47 -- most of it cancels, and what survives is
    /// inverted. A direction per tap is combined the way the projector was trained to.
    /// Per-segment mean of a conditioning over its tokens: `[segs][lay.w]`.
    fn condMeans(gpa: std.mem.Allocator, c: *const Cond, lay: CondLayout, out_w: usize) ![]f32 {
        const out = try gpa.alloc(f32, lay.segs * out_w);
        @memset(out, 0);
        const n: f32 = @floatFromInt(@max(lay.rows, 1));
        for (0..lay.segs) |seg| {
            const w = lay.segLen(seg);
            const d = out[seg * out_w ..][0..w];
            for (0..lay.rows) |r| {
                const off = lay.offset(seg, r);
                for (d, c.data[off..][0..w]) |*x, v| x.* += v / n;
            }
        }
        return out;
    }

    /// `encodeTextRaw`'s rows for a steering term or the empty prompt, from the
    /// session's cache when this text was encoded under the same options. The rows
    /// stay valid until the next side encode.
    fn sideEncode(self: *Session, gpa: std.mem.Allocator, text: []const u8, o: EncodeOptions) !encode_cache.Rows {
        const key = encodeKey(self.family(), text, o);
        if (self.side_encodes.get(key, text)) |hit| return hit;
        var c = try self.encodeTextRaw(gpa, text, o);
        defer c.deinit(gpa);
        return self.side_encodes.put(self.gpa, key, text, c.data, c.seq);
    }

    fn steerDirection(
        self: *Session,
        gpa: std.mem.Allocator,
        text: []const u8,
        contrast: []const f32,
        mode: CondNoise.Mode,
        lay: CondLayout,
        o: EncodeOptions,
    ) ![]f32 {
        // Through `encodeTextRaw`, never `encode`: the perturbation hook lives in
        // `encodeText`, so encoding from inside it would recurse forever.
        var plain = o;
        plain.cond_noise = .{};
        plain.steps = 0;

        const rows = try self.sideEncode(gpa, text, plain);
        const want: Cond = .{ .data = rows.data, .seq = rows.seq };

        const want_lay = self.condLayout(&want) orelse return error.FamilyNotImplemented;
        // Token counts differ (they are different prompts); the SHAPE of a row must
        // not, or the two are not describing the same space.
        if (want_lay.segs != lay.segs or want_lay.rowWidth() != lay.rowWidth()) return error.CondLengthMismatch;

        const dir = try condMeans(gpa, &want, want_lay, lay.w);
        errdefer gpa.free(dir);

        for (0..lay.segs) |seg| {
            const w = lay.segLen(seg);
            const d = dir[seg * lay.w ..][0..w];
            const con = contrast[seg * lay.w ..][0..w];
            switch (mode) {
                // Never reaches here: concat appends rows instead of a direction.
                .concat => unreachable,
                .prompt, .empty => for (d, con) |*x, v| {
                    x.* -= v;
                },
                .orthogonal => {
                    var cc: f64 = 0;
                    for (con) |v| cc += @as(f64, v) * v;
                    if (cc > 0) {
                        var dc: f64 = 0;
                        for (d, con) |x, v| dc += @as(f64, x) * v;
                        const along: f32 = @floatCast(dc / cc);
                        for (d, con) |*x, v| x.* -= along * v;
                    }
                },
            }
            var sum: f64 = 0;
            for (d) |v| sum += @as(f64, v) * v;
            const norm: f32 = @floatCast(@sqrt(sum));
            if (norm > 0) for (d) |*x| {
                x.* /= norm;
            };
        }
        return dir;
    }

    /// Move `data` along `dir`, shaped by the curve exactly as the noise is.
    fn steerCondBuffer(data: []f32, lay: CondLayout, dir: []const f32, curve: []const u8, scale: f32) void {
        const n: f32 = @floatFromInt(lay.rows);
        for (0..lay.segs) |seg| {
            const w = lay.segLen(seg);
            const d = dir[seg * lay.w ..][0..w];

            var sum: f64 = 0;
            for (0..lay.rows) |r| {
                const off = lay.offset(seg, r);
                for (data[off..][0..w]) |v| sum += @as(f64, v) * v;
            }
            const rms: f32 = @floatCast(@sqrt(sum / @as(f64, @floatFromInt(lay.rows * w))));
            if (rms == 0) continue;
            // The ROW's norm, not its per-element RMS. `dir` is a unit vector over
            // the whole width, so scaling it by the RMS would move the row by
            // `scale/sqrt(w)` of itself -- at w = 2560 that is 2% per unit of scale,
            // and `--cond-steer-scale 2` lands where cond-noise sigma 0.04 does.
            // Against the row norm, scale 1 means "a move as big as the conditioning",
            // which is what the noise's `amount` already means.
            const row_norm = rms * @sqrt(@as(f32, @floatFromInt(w)));

            for (0..lay.rows) |r| {
                // The curve is a SHAPE, so it is evaluated at amount 1 and the signed
                // `scale` carries the amplitude: a curve is clamped positive, and a
                // negative amount would otherwise read as zero and steer nowhere.
                const g = condSigma(noise_curve.eval(curve, .{
                    .t = lay.depth(seg),
                    .l = @floatFromInt(r),
                    .n = n,
                    .a = 1,
                }) catch 0);
                if (g == 0) continue;
                const step = scale * g * row_norm;
                const off = lay.offset(seg, r);
                for (data[off..][0..w], d) |*v, dv| v.* += step * dv;
            }
        }
    }

    /// Append a phrase's own token rows to `c`, growing `Cond.seq`.
    ///
    /// Unlike the directional modes this adds TOKENS rather than biasing the ones
    /// already there, so the DiT can attend to the phrase in one place. `scale`
    /// multiplies the appended rows: 1 is the phrase as encoded, smaller is a quieter
    /// mention. It reallocates `c.data`, which is why `concatSupported` exists.
    fn concatCond(self: *Session, gpa: std.mem.Allocator, c: *Cond, term: CondNoise.Steer, plain: EncodeOptions) !void {
        const rows = try self.sideEncode(gpa, term.text, plain);
        const add: Cond = .{ .data = rows.data, .seq = rows.seq };

        const lay = self.condLayout(c) orelse return error.FamilyNotImplemented;
        const add_lay = self.condLayout(&add) orelse return error.FamilyNotImplemented;
        // Same row SHAPE or the two are not the same space; the row COUNT is what
        // this is here to change.
        if (add_lay.rowWidth() != lay.rowWidth() or add_lay.segs != lay.segs) return error.CondLengthMismatch;
        if (add_lay.rows == 0) return;
        if (lay.segs_outer) return error.ConcatNotSupported; // a KV cache, not a sequence

        const row = lay.rowWidth();
        const grown = try gpa.realloc(c.data, (lay.rows + add_lay.rows) * row);
        c.data = grown;
        @memcpy(grown[lay.rows * row ..], add.data[0 .. add_lay.rows * row]);
        if (term.scale != 1) {
            for (grown[lay.rows * row ..]) |*v| v.* *= term.scale;
        }
        c.seq += add_lay.rows;
    }

    /// Perturb a whole `Cond`, every scheduled entry and SDXL's pooled vector
    /// included. Called by `encodeText`, so no caller has to remember it.
    fn perturbCond(self: *Session, gpa: std.mem.Allocator, c: *Cond, text: []const u8, o: EncodeOptions) !void {
        const lay_opt = self.condLayout(c);
        // Positive branch only: see `CondNoise.steers`.
        if (o.prompt_type == .positive and o.cond_noise.steering()) if (lay_opt) |lay| {
            var plain = o;
            plain.cond_noise = .{};
            plain.steps = 0;

            // Both contrasts come from the conditioning as it was BEFORE any term
            // moved it, so terms compose rather than chaining off each other.
            const from_prompt = try condMeans(gpa, c, lay, lay.w);
            defer gpa.free(from_prompt);
            var from_empty: ?[]f32 = null;
            defer if (from_empty) |e| gpa.free(e);
            for (o.cond_noise.steers) |t| {
                if (t.on() and t.mode == .empty and from_empty == null) {
                    const rows = try self.sideEncode(gpa, "", plain);
                    const base: Cond = .{ .data = rows.data, .seq = rows.seq };
                    const base_lay = self.condLayout(&base) orelse return error.FamilyNotImplemented;
                    if (base_lay.segs != lay.segs or base_lay.rowWidth() != lay.rowWidth()) return error.CondLengthMismatch;
                    from_empty = try condMeans(gpa, &base, base_lay, lay.w);
                }
            }

            // A curve is optional for steering: with none, every tap moves equally.
            const shape = if (o.cond_noise.curve.len > 0) o.cond_noise.curve else "a";
            const before_steer = c.data.ptr;
            var prev: ?[]f32 = null;
            defer if (prev) |p| gpa.free(p);
            for (o.cond_noise.steers) |term| {
                if (!term.on() or term.mode == .concat) continue;
                const contrast = switch (term.mode) {
                    .prompt, .orthogonal => from_prompt,
                    .empty => from_empty.?,
                    .concat => unreachable,
                };
                const dir = try self.steerDirection(gpa, term.text, contrast, term.mode, lay, o);
                // Two steer phrases share more than the empty prompt removes (both are
                // short noun lists in the same template), so their directions overlap
                // and opposite signs CANCEL that overlap. Reported rather than
                // corrected: the cancellation is the honest differential, and someone
                // whose two dials do less than one expects to be told why.
                if (prev) |p| {
                    var dot: f64 = 0;
                    for (dir, p) |x, y| dot += @as(f64, x) * y;
                    // Unit per segment, so the mean over segments is the cosine.
                    const cos = dot / @as(f64, @floatFromInt(lay.segs));
                    if (@abs(cos) > 0.25) std.log.info(
                        "[cond-steer] '{s}' overlaps the previous term by {d:.2}; " ++
                            "opposite signs cancel that much of both",
                        .{ term.text, cos },
                    );
                    gpa.free(p);
                }
                prev = dir;
                // Added, not blended: terms are independent moves, so two of them
                // compose the way two of anything else would.
                steerCondBuffer(c.data, lay, dir, shape, term.scale);
            }
            std.debug.assert(c.data.ptr == before_steer);

            // Last, because it changes the row count that every step above walked.
            // Positive branch only, like the rest: the families this runs on forward
            // the two branches separately, so a longer positive is theirs alone.
            for (o.cond_noise.steers) |term| {
                if (!term.on() or term.mode != .concat) continue;
                if (!CondNoise.concatSupported(self.family())) return error.ConcatNotSupported;
                try self.concatCond(gpa, c, term, plain);
            }
        };

        const amount = o.cond_noise.amountFor(o.prompt_type);
        if (!o.cond_noise.on() or amount == 0) return;
        const lay = lay_opt orelse return;
        const seed = o.cond_noise.seedFor(o.render_seed, o.prompt_type, text);

        const before = c.data.ptr;
        try perturbCondBuffer(gpa, c.data, lay, o.cond_noise.curve, amount, seed, o.cond_noise.shape, o.cond_noise.keep_norm);
        // `predictAnima` tells a scheduled conditioning from the base one by
        // comparing this pointer, so reallocating here would silently force the host
        // forward on that family.
        std.debug.assert(c.data.ptr == before);

        if (o.cond_noise.pooled) if (c.pooled) |p| {
            // SDXL's pooled vector has neither depth nor position of its own: it is
            // CLIP-G's final state at the last token, projected. So it takes the
            // curve where that state sits, at the deep end of the last row -- a
            // curve that protects the head protects this too.
            const sigma = condSigma(noise_curve.eval(o.cond_noise.curve, .{
                .t = 1,
                .l = @floatFromInt(lay.rows -| 1),
                .n = @floatFromInt(lay.rows),
                .a = amount,
            }) catch 0);
            try perturbFlat(gpa, p, sigma, seed ^ 0x706f_6f6c, o.cond_noise.keep_norm);
        };
    }

    /// Add `sigma` times the buffer's own RMS times a unit gaussian, elementwise.
    fn perturbFlat(gpa: std.mem.Allocator, buf: []f32, sigma: f32, seed: u64, keep_norm: bool) !void {
        if (sigma == 0 or buf.len == 0) return;
        var sum: f64 = 0;
        for (buf) |v| sum += @as(f64, v) * v;
        const rms: f32 = @floatCast(@sqrt(sum / @as(f64, @floatFromInt(buf.len))));
        if (rms == 0) return;
        const g = try gpa.alloc(f32, buf.len);
        defer gpa.free(g);
        philox_rng.randn(g, seed);
        const scale = sigma * rms;
        for (buf, g) |*v, z| v.* += scale * z;
        if (!keep_norm) return;
        var after: f64 = 0;
        for (buf) |v| after += @as(f64, v) * v;
        if (after == 0) return;
        const renorm: f32 = @floatCast(@sqrt(sum / after));
        for (buf) |*v| v.* *= renorm;
    }

    /// `c`'s layout, or null when it has none to walk. H3's reference payload
    /// rides beside `data`, not in it.
    pub fn condLayout(self: *const Session, c: *const Cond) ?CondLayout {
        return switch (self.models) {
            // Widths off the loaded encoder, never the module constants: the same
            // reason `encodeTextRaw`'s krea2 arm reads `m.enc.taps.len`. krea2 taps
            // twelve encoder layers, the other three tap one.
            .krea2 => |*m| .{ .rows = c.seq, .segs = m.enc.taps.len, .w = m.enc.cfg.hidden },
            .mageflow => |*m| .{ .rows = c.seq, .segs = m.enc.taps.len, .w = m.enc.cfg.hidden },
            .moss_image => |*m| .{ .rows = c.seq, .segs = 1, .w = m.enc.hidden() },
            .qwen_image21 => |*m| .{ .rows = c.seq, .segs = m.enc.taps.len, .w = m.enc.cfg.hidden },
            // One segment per bundle slot: a tapped state can appear in two bundles.
            .fibo2 => |*m| .{ .rows = c.seq, .segs = fibo2_text.bundle_index.len, .w = m.enc.cfg.hidden },
            .fibo => |*m| .{ .rows = c.seq, .segs = m.enc.taps.len, .w = m.enc.cfg.hidden },
            .zimage => |*m| .{ .rows = c.seq, .segs = m.enc.taps.len, .w = m.enc.cfg.hidden },
            .minimax_h3, .minimax_h3_image => |*m| .{ .rows = c.seq, .segs = m.enc.taps.len, .w = m.enc.cfg.hidden },
            // The adapter's rows, pad rows included: they are attended to, so they
            // are conditioning like any other row.
            .anima => .{ .rows = c.seq, .segs = 1, .w = anima.anima_2b.context_dim },
            .sd15 => |*m| .{ .rows = c.seq, .segs = 1, .w = m.clip.cfg.hidden },
            // Interleaved per position, CLIP-L then CLIP-G, and the two have
            // genuinely different scales -- which is why they are two segments and
            // not one 2048-wide one.
            .sdxl => |*m| .{
                .rows = c.seq,
                .segs = 2,
                .w = m.clip.cfg.hidden,
                .w2 = (m.clip_g orelse return null).cfg.hidden,
            },
            .nemotron_image => null,
            .beers => |*m| .{
                .rows = c.seq,
                .segs = m.dit.cfg.lm.n_layers * 2,
                .w = m.dit.cfg.lm.kvDim(),
                .segs_outer = true,
                .t_period = 2,
            },
            // Not hidden states: `[layer][k|v][seq][kv_dim]`, depth outermost. K and
            // V share a layer, hence `t_period = 2`.
            .sensenova => |*m| .{
                .rows = c.seq,
                .segs = m.dit.cfg.n_layers * 2,
                .w = m.dit.cfg.kvDim(),
                .segs_outer = true,
                .t_period = 2,
            },
        };
    }

    /// Fill `rgb_out` (`[lat_h*lat_w][3]` RGB8) with the cheap linear latent2rgb
    /// preview of a planar sampler latent, using THIS family's factors. Each family
    /// has its own matrix over its own channel count (16 for krea2's Wan latent, 4 for
    /// SD's, with different factors for SD1.5 and SDXL); the wrong one is either an
    /// out-of-bounds read or a preview with plausible structure and wrong colours.
    /// Spatial downscale of this family's VAE: a latent dimension times this is
    /// the pixel dimension. 8 for every still-image family here, which is why
    /// `/ 8` used to be hardcoded at the call sites; H3's video VAE is 16.
    pub fn spatialDownscale(self: *const Session) usize {
        return switch (self.models) {
            .krea2, .anima => wan_vae.spatial_scale,
            .zimage => zimage.spatial_scale,
            .sd15, .sdxl => sd_vae.spatial_scale,
            .minimax_h3, .minimax_h3_image => minimax_h3.spatial_downscale,
            // 1: there is no VAE, so the sampler's canvas is the image. The model
            // pads it to 32 px per axis itself and crops the velocity back, so any
            // extent renders.
            .sensenova => sensenova.spatial_scale,
            // 16, and it is the VAE's patch: one latent cell is one 16x16 tile.
            .mageflow, .moss_image, .fibo2 => mage_vae.spatial_scale,
            .qwen_image21 => |*m| m.vae.scale(),
            .fibo => |*m| m.vae.scale(),
            // One codebook code per 16x16 patch.
            .nemotron_image => nemotron_image.patch,
            .beers => beers.cell_px,
        };
    }

    /// The latent shape a render of `width` x `height` pixels and `frames` pixel
    /// frames has, for this family.
    ///
    /// Frame counts SNAP: H3 only accepts `17k + 5` frames at 24 fps, so ask the
    /// returned shape (via `pixelFrames`) rather than assuming the requested
    /// count survived. Asking a still-image family for more than one frame is a
    /// programming error, not a silently-ignored argument.
    pub fn latentShape(self: *const Session, width: usize, height: usize, frames: usize) !LatentShape {
        const ds = self.spatialDownscale();
        if (width < ds or height < ds) return error.ResolutionTooSmall;
        const h = height / ds;
        const w = width / ds;
        switch (self.models) {
            .minimax_h3 => {
                const ts = minimax_h3.temporalShape(frames);
                return .{
                    .channels = minimax_h3.latent_channels,
                    .t = ts.latent_t,
                    .h = h,
                    .w = w,
                    .audio = .{
                        .channels = minimax_h3.audio_latent_channels,
                        .streams = minimax_h3.audio_channels,
                        .t = ts.audio_t,
                    },
                };
            },
            else => {
                if (frames > 1) return error.FamilyIsNotVideo;
                return .{ .channels = self.latentChannels(), .h = h, .w = w };
            },
        }
    }

    /// Pixel frames the visual stream of `shape` decodes to. 1 for the
    /// still-image families; for H3 the frame count is not `t` times anything,
    /// because its video tokens cover 1 or 4 frames depending on their position.
    pub fn pixelFrames(self: *const Session, shape: LatentShape) usize {
        return switch (self.models) {
            .minimax_h3 => minimax_h3.framesForLatentT(shape.t),
            else => 1,
        };
    }

    /// `frame` selects which latent frame to preview, and is ignored by the
    /// still-image families (whose `shape.t` is 1). It matters because a video
    /// latent's per-channel stride is `t * h * w`: previewing one with an image
    /// family's `h * w` stride shows channel 0 of several frames as if they were
    /// several channels of one.
    pub fn latentPreviewInto(self: *const Session, rgb_out: []u8, z: []const f32, shape: LatentShape, frame: usize) void {
        const h = shape.h;
        const w = shape.w;
        switch (self.models) {
            .krea2 => wan_vae.latentPreviewInto(rgb_out, z, h, w),
            // Also 16 channels, but the Flux matrix and a non-zero bias, a
            // different picture from krea2's Wan matrix, not a shared one.
            .zimage => zimage.latentPreviewInto(rgb_out, z, h, w),
            // krea2's Wan matrix, NOT Z-Image's Flux one, even though both are
            // 16-channel: Anima's `latent_format` is `Wan21`. The wrong matrix is not
            // a crash, just a preview with plausible structure and wrong colours.
            .anima => wan_vae.latentPreviewInto(rgb_out, z, h, w),
            // The only arm that reads `shape.t`, and the only one for which
            // `frame` is not ignored.
            .minimax_h3, .minimax_h3_image => minimax_h3.latentPreviewInto(rgb_out, z, shape.t, h, w, frame),
            // Not an approximation: the canvas IS the image, so the preview is the
            // decode.
            .sensenova => sensenova.canvasToRgb(rgb_out, z, h * w),
            .nemotron_image => {},
            .beers => beers.latentPreviewInto(rgb_out, z, h, w),
            .mageflow, .moss_image, .fibo2 => mage_vae.latentPreviewInto(rgb_out, z, h, w),
            .fibo => fibo.latentPreviewInto(rgb_out, z, h, w),
            .qwen_image21 => qwen_image21.latentPreviewInto(rgb_out, z, h, w),
            .sd15 => sd_vae.latentPreviewInto(rgb_out, z, h, w, &sd_vae.latent_rgb_factors_sd15, sd_vae.latent_rgb_bias_sd15),
            .sdxl => sd_vae.latentPreviewInto(rgb_out, z, h, w, &sd_vae.latent_rgb_factors_sdxl, sd_vae.latent_rgb_bias_sdxl),
        }
    }

    /// Stage 1, text -> conditioning, on the resident encoder. Caller frees the
    /// returned `Cond`. Device allocations are tagged `.te` for the VRAM meter.
    /// `error.NonFiniteActivation` (`last_failure`) when any of the conditioning is a
    /// NaN or an inf.
    pub fn encode(self: *Session, gpa: std.mem.Allocator, text: []const u8, o: EncodeOptions) !Cond {
        self.setMemTag(.te);
        lin_cuda.dual_lin.encoder_int8_dial = self.intGemmFor(.encoder);
        // A1111's `[a:b:when]` / `[a|b]` make the prompt a function of the step, so the
        // result is a schedule of conditionings rather than one. `steps == 0` means the
        // caller is not rendering a schedule (a single measurement forward), so the
        // step-0 prompt is all there is.
        var c = if (o.prompt_syntax == .a1111 and o.steps > 0) try self.encodeScheduled(gpa, text, o) else try self.encodeText(gpa, text, o);
        errdefer c.deinit(gpa);
        for (0..c.entryCount()) |i| {
            const e = c.entry(i);
            try self.checkFinite(.encoder, e.data, null);
            if (e.pooled) |p| try self.checkFinite(.encoder, p, null);
        }
        return c;
    }

    /// Resolve A1111 scheduling, deduplicate the resulting prompts by text, and encode
    /// each distinct one.
    ///
    /// Deduplication is load-bearing, not an optimization. `[a|b]` contributes an
    /// entry for EVERY step (upstream's `collect_steps` does), so a 35-step render yields
    /// 35 schedule entries over 2 distinct texts. Encoding per entry would mean 33
    /// redundant tower forwards and 33 redundant device sessions.
    fn encodeScheduled(self: *Session, gpa: std.mem.Allocator, text: []const u8, o: EncodeOptions) !Cond {
        var arena_state = std.heap.ArenaAllocator.init(gpa);
        defer arena_state.deinit();
        const arena = arena_state.allocator();

        const plan = try planSchedule(arena, gpa, text, o.steps);
        const uniq = plan.texts;
        const at = plan.at;
        errdefer gpa.free(at);

        var first = try self.encodeText(gpa, uniq[0], o);
        errdefer first.deinit(gpa);
        if (uniq.len == 1) {
            // Scheduling syntax that resolved to one prompt (or none at all): no schedule.
            gpa.free(at);
            return first;
        }

        const extra = try gpa.alloc(Cond, uniq.len - 1);
        errdefer gpa.free(extra);
        var built: usize = 0;
        errdefer for (extra[0..built]) |*e| e.deinit(gpa);
        for (uniq[1..], 0..) |t, i| {
            extra[i] = try self.encodeText(gpa, t, o);
            built += 1;
        }
        first.sched = .{ .extra = extra, .at = at };
        return first;
    }

    /// One conditioning for one concrete prompt text, with `CondNoise` applied.
    ///
    /// The perturbation lives here rather than at a call site because this is the one
    /// place every conditioning passes through -- `encode`'s single prompt and each
    /// deduped entry of a scheduled one -- so neither `generate` nor a caller driving
    /// the public stages by hand can end up with a conditioning that missed it. It is
    /// also the last point that still holds the resolved prompt text, which the seed
    /// is keyed on.
    fn encodeText(self: *Session, gpa: std.mem.Allocator, text: []const u8, o: EncodeOptions) !Cond {
        var c = try self.encodeTextRaw(gpa, text, o);
        errdefer c.deinit(gpa);
        try self.perturbCond(gpa, &c, text, o);
        return c;
    }

    /// The text encode itself, before any perturbation.
    fn encodeTextRaw(self: *Session, gpa: std.mem.Allocator, text: []const u8, o: EncodeOptions) !Cond {
        // Weights the loaded encoder cannot honour are WARNED about and the prompt encoded
        // verbatim, not refused, and not silently dropped. Generic rather than a branch in
        // the family switch below, because it is a property of the encoder (see
        // `supportsPromptWeights`) and every future family gets it for free. Per-step
        // scheduling is unaffected and works on all of them: `Cond.sched` is family-neutral
        // and this function runs once per resolved text, so krea2 gains something the
        // ComfyUI dialect cannot express, where `[...]` is literal text.
        if (o.prompt_syntax == .a1111 and !supportsPromptWeights(self.family())) {
            if (try weightsWouldBeDropped(gpa, text, o)) std.log.warn(
                "prompt weights are not applied by this model's text encoder: it has no " ++
                    "fixed token window to weight them in (emphasis is a CLIP-only feature " ++
                    "here and in every other implementation). Encoding the prompt verbatim; " ++
                    "--emphasis ignore strips the syntax instead.",
                .{},
            );
        }
        switch (self.models) {
            // Its whole render is `generateNemotronImage`; it has no stages.
            .nemotron_image => return error.AutoregressiveFamily,
            // H3's presentation is NOT chat-templated and takes no special
            // tokens: the ids are the raw prompt text. (fl2va / ref2va splice
            // vision blocks and `<Picture i>:` labels in, which needs the ViT and
            // is not wired yet; a text-only prompt is the whole presentation for
            // t2va.) The conditioning is the UNNORMALIZED state after layer 50,
            // which `Variant.minimax_h3` is what selects.
            .minimax_h3 => |*m| {
                // Every reference through both towers FIRST: the presentation
                // needs each one's patch grid to size its vision block, and the
                // grid is what the resize produced.
                // Keyframes FIRST, then references: that is the order the packed
                // layout puts their rows in, and `cond_video` is concatenated in
                // layout order. Presenting them the other way round would label
                // the wrong picture `<Picture 1>`.
                const n_kf = o.h3_keyframes.len;
                const refs = try gpa.alloc(EncodedRef, n_kf + o.h3_ref_images.len);
                var n_done: usize = 0;
                defer {
                    for (refs[0..n_done]) |*r| r.deinit(gpa);
                    gpa.free(refs);
                }
                for (o.h3_keyframes, refs[0..n_kf]) |kf, *out| {
                    out.* = try self.h3EncodeKeyframe(gpa, m, kf, o.h3_canvas_h, o.h3_canvas_w);
                    n_done += 1;
                }
                const area = if (o.h3_ref_area > 0) o.h3_ref_area else 2048 * 2048;
                for (o.h3_ref_images, refs[n_kf..]) |img, *out| {
                    out.* = try self.h3EncodeRef(gpa, m, img, area);
                    n_done += 1;
                }

                // Reference VIDEOS come after the images, which is the node's own
                // presentation order and what the `<Video k>` ordinals count in.
                // A video is SEVERAL vision blocks (one temporal pair each) against
                // ONE layout entry, so it cannot share the flat per-picture array.
                const vids = try gpa.alloc(EncodedVideo, o.h3_ref_videos.len);
                var v_done: usize = 0;
                defer {
                    for (vids[0..v_done]) |*v| v.deinit(gpa);
                    gpa.free(vids);
                }
                const tgt = if (o.h3_target_frames > 0) o.h3_target_frames else std.math.maxInt(usize);
                for (o.h3_ref_videos, vids) |rv, *out| {
                    out.* = try self.h3EncodeRefVideo(gpa, m, rv, tgt);
                    v_done += 1;
                }

                // Standalone reference AUDIO comes last, after the videos, which
                // is the node's order and what the `<Audio j>` ordinals count in
                // (a video's own soundtrack is labelled where the video is).
                const auds = try gpa.alloc(EncodedAudio, o.h3_ref_audios.len);
                var a_done: usize = 0;
                defer {
                    for (auds[0..a_done]) |*au| au.deinit(gpa);
                    gpa.free(auds);
                }
                for (o.h3_ref_audios, auds) |ra, *out| {
                    out.* = try self.h3EncodeRefAudio(gpa, m, ra);
                    a_done += 1;
                }

                var n_blocks: usize = refs.len;
                for (vids) |v| n_blocks += v.merged.len;

                // One item per picture, then per video, then per standalone
                // soundtrack. A reference video's OWN soundtrack is the video
                // item's `soundtrack` flag, not a separate item: the presentation
                // emits its `<Audio j>` label ahead of the `<Video k>` one, which
                // is the order the DiT packs their rows in.
                const items = try gpa.alloc(minimax_h3_present.Item, refs.len + vids.len + auds.len);
                defer gpa.free(items);
                for (refs, items[0..refs.len]) |r, *it| {
                    it.* = .{ .image = .{ .h = r.grid_h, .w = r.grid_w } };
                }
                for (vids, items[refs.len..][0..vids.len]) |v, *it| {
                    it.* = .{ .video = .{
                        .grid = .{ .h = v.grid_h, .w = v.grid_w },
                        .blocks = v.merged.len,
                        .timestamps = v.timestamps,
                        .soundtrack = v.audio != null,
                    } };
                }
                for (items[refs.len + vids.len ..]) |*it| it.* = .audio;

                // Through the presentation builder even with no references: it is
                // the one place the labels, the vision blocks and the three span
                // kinds are derived, and a t2va prompt is exactly the tokenized
                // text (plus the reference's one-pad-token rule for an empty one).
                var p = try minimax_h3_present.build(gpa, &m.tok, text, items);
                defer p.deinit();

                const data = try self.h3EncodeVision(gpa, m, &p, refs, vids, n_blocks, o);
                errdefer gpa.free(data);

                // What the DiT needs, assembled once.
                var h3: ?H3Refs = null;
                if (refs.len > 0 or vids.len > 0 or auds.len > 0) {
                    const kfs = try gpa.alloc(minimax_h3.Keyframe, n_kf);
                    errdefer gpa.free(kfs);
                    for (o.h3_keyframes, refs[0..n_kf], kfs) |req, r, *lk| {
                        _ = r;
                        lk.* = .{ .frame_index = req.frame_index, .latent_t = 1 };
                    }
                    const n_img = refs.len - n_kf;
                    const layout_refs = try gpa.alloc(minimax_h3.Ref, n_img + vids.len + auds.len);
                    errdefer gpa.free(layout_refs);
                    var cond_len: usize = 0;
                    var audio_len: usize = 0;
                    for (refs[0..n_kf]) |r| cond_len += r.cond_rows.len;
                    for (refs[n_kf..], layout_refs[0..n_img]) |r, *lr| {
                        lr.* = .{ .kind = .image, .latent_t = 1, .latent_h = r.lat_h, .latent_w = r.lat_w };
                        cond_len += r.cond_rows.len;
                    }
                    for (vids, layout_refs[n_img..][0..vids.len]) |v, *lr| {
                        lr.* = .{
                            .kind = .video,
                            .latent_t = v.latent_t,
                            .latent_h = v.lat_h,
                            .latent_w = v.lat_w,
                            .audio_t = if (v.audio) |au| au.audio_t else 0,
                        };
                        cond_len += v.cond_rows.len;
                        if (v.audio) |au| audio_len += au.rows.len;
                    }
                    for (auds, layout_refs[n_img + vids.len ..]) |au, *lr| {
                        lr.* = .{ .kind = .audio, .audio_t = au.audio_t };
                        audio_len += au.rows.len;
                    }
                    const cond = try gpa.alloc(f32, cond_len);
                    errdefer gpa.free(cond);
                    const pieces = try gpa.alloc([]const f32, refs.len + vids.len);
                    defer gpa.free(pieces);
                    for (refs, pieces[0..refs.len]) |r, *pc| pc.* = r.cond_rows;
                    for (vids, pieces[refs.len..]) |v, *pc| pc.* = v.cond_rows;
                    try minimax_h3.packCondRows(gpa, cond, pieces, o.render_seed);

                    // Audio rows in the SAME layout order: each reference video's
                    // soundtrack where the video sits, then the standalone ones.
                    // (Keyframe audio would come first; the caller cannot request
                    // it yet.)
                    const cond_au = try gpa.alloc(f32, audio_len);
                    errdefer gpa.free(cond_au);
                    var aat: usize = 0;
                    for (vids) |v| {
                        if (v.audio) |au| {
                            @memcpy(cond_au[aat..][0..au.rows.len], au.rows);
                            aat += au.rows.len;
                        }
                    }
                    for (auds) |au| {
                        @memcpy(cond_au[aat..][0..au.rows.len], au.rows);
                        aat += au.rows.len;
                    }
                    std.debug.assert(aat == audio_len);

                    h3 = .{
                        .keyframes = kfs,
                        .refs = layout_refs,
                        .cond_video = cond,
                        .cond_audio = cond_au,
                        .tag_spans = try p.tagSpans(gpa),
                    };
                }
                return .{ .data = data, .seq = p.ids.len, .h3 = h3 };
            },
            .minimax_h3_image => |*m| return self.encodeH3Image(gpa, m, text, o),
            .krea2 => |*m| {
                var ids: std.ArrayList(u32) = .empty;
                defer ids.deinit(gpa);
                try krea2_text.buildIds(&m.tok, gpa, text, &ids);
                // Through `runQwen3`, not a private copy of the dispatch. The
                // free `encodePrompt` this replaced called `qwen3_cuda.encode`
                // *unguarded*, and that arm's GEMM reads its weights as fp8, so a bf16
                // krea2 encoder would have been turned into noise rather than refused.
                // `runQwen3` asks `supportsWeights` first, which is the whole reason it
                // exists. It also hardcoded `qwen3.tap_count * qwen3.hidden`, the 4B
                // module constants, which the width generalization made wrong for any
                // other body.
                const full = try self.runQwen3(gpa, &m.enc, ids.items, o);
                defer gpa.free(full);
                const offset = krea2_text.stripOffset(ids.items);
                const seq = ids.items.len - offset;
                const row = m.enc.taps.len * m.enc.cfg.hidden;
                const data = try gpa.alloc(f32, seq * row);
                @memcpy(data, full[offset * row ..][0 .. seq * row]);
                return .{ .data = data, .seq = seq };
            },
            .mageflow => |*m| return self.encodeMageFlow(gpa, m, text, o),
            .fibo2 => |*m| return self.encodeFibo2(gpa, m, text, o),
            .fibo => |*m| {
                var ids: std.ArrayList(u32) = .empty;
                defer ids.deinit(gpa);
                try fibo_text.buildIds(&m.tok, gpa, text, &ids);
                return .{ .data = try self.runQwen3(gpa, &m.enc, ids.items, o), .seq = ids.items.len };
            },
            .qwen_image21 => |*m| {
                var ids: std.ArrayList(u32) = .empty;
                defer ids.deinit(gpa);
                try qwen_image21_text.buildIds(&m.tok, gpa, text, &ids);
                const full = try self.runQwen3(gpa, &m.enc, ids.items, o);
                defer gpa.free(full);
                const offset = qwen_image21_text.stripOffset(ids.items);
                const seq = ids.items.len - offset;
                const row = m.enc.taps.len * m.enc.cfg.hidden;
                const data = try gpa.alloc(f32, seq * row);
                @memcpy(data, full[offset * row ..][0 .. seq * row]);
                return .{ .data = data, .seq = seq };
            },
            .moss_image => |*m| {
                var ids: std.ArrayList(u32) = .empty;
                defer ids.deinit(gpa);
                try moss_image_text.buildIds(&m.enc.tok, gpa, text, &ids);
                return .{ .data = try self.runQwen35(gpa, &m.enc, ids.items), .seq = ids.items.len };
            },
            .sd15 => |*m| {
                var p = try self.tokenizePrompt(gpa, &m.tok, text, clip_tok.eos_id, o);
                defer p.deinit(gpa);
                const hidden = try gpa.alloc(f32, p.seq() * m.clip.cfg.hidden);
                errdefer gpa.free(hidden);
                try self.runClip(gpa, &m.clip, hidden, &p, .{
                    .mode = weightMode(o),
                    .empty_cache = &m.empty_ref,
                    .pad_id = clip_tok.eos_id,
                }, o);
                return .{ .data = hidden, .seq = p.seq() };
            },
            .sdxl => |*m| return self.encodeSdxl(gpa, m, o, text),
            .zimage => |*m| {
                var ids: std.ArrayList(u32) = .empty;
                defer ids.deinit(gpa);
                try zimage_text.buildIds(&m.tok, gpa, text, &ids);
                // No prefix strip, unlike krea2: Z-Image conditions on the WHOLE
                // token sequence, chat markers included. See `zimage_text`.
                const data = try self.runQwen3(gpa, &m.enc, ids.items, o);
                return .{ .data = data, .seq = ids.items.len };
            },
            // Anima's conditioning is the `llm_adapter`'s output, not the
            // encoder's. Three steps, and the middle one is what makes this family
            // different from every other one here: the prompt is tokenized TWICE, by
            // two unrelated tokenizers, and the adapter cross-attends a T5-indexed
            // embedding of it onto the Qwen3 states.
            .anima => |*m| {
                // The Qwen3 branch: ComfyUI's SDTokenizer segment semantics, weights
                // forced to 1.0, `min_length = 1` so an empty prompt is one token.
                const q_ids = try m.tok.encodeSegmented(gpa, text, 1, tokenizer_mod.pad_token);
                defer gpa.free(q_ids);
                const t_enc0 = std.Io.Clock.real.now(self.io);
                const src = try self.runQwen3(gpa, &m.enc, q_ids, o);
                defer gpa.free(src);
                const t_enc = std.Io.Clock.real.now(self.io);
                const n_src = q_ids.len;

                // The T5 branch, which is where the emphasis weights live.
                const t5w = try m.t5.encodeWeighted(gpa, text);
                defer gpa.free(t5w);
                const t5_ids = try gpa.alloc(u32, t5w.len);
                defer gpa.free(t5_ids);
                const weights = try gpa.alloc(f32, t5w.len);
                defer gpa.free(weights);
                for (t5w, t5_ids, weights) |w, *id, *wt| {
                    id.* = w.id;
                    wt.* = w.weight;
                }

                const t_ad0 = std.Io.Clock.real.now(self.io);
                const data = try m.dit.adapter.forward(self.io, gpa, src, n_src, t5_ids, weights, o.cancel);
                const t_ad = std.Io.Clock.real.now(self.io);
                // Where each half of "the encode" actually ran. Anima's conditioning is
                // TWO models: the Qwen3 encoder (device, when the backend supports its
                // weights) and the `llm_adapter` (host, always). Without this split the log
                // says "encoded prompt in 1.6s" and a device-resident encoder looks like it
                // is being ignored, which is exactly how it was reported.
                std.log.info("[encode] qwen3 {d} tok on {s} {d:.2}s · llm_adapter {d} rows on cpu {d:.2}s", .{
                    q_ids.len,
                    if (self.cu_be != null) "cuda" else if (self.gpu_ctx != null) "vulkan" else "cpu",
                    @as(f64, @floatFromInt(t_enc.nanoseconds - t_enc0.nanoseconds)) / 1e9,
                    @max(t5_ids.len, anima.anima_2b.adapter.min_rows),
                    @as(f64, @floatFromInt(t_ad.nanoseconds - t_ad0.nanoseconds)) / 1e9,
                });
                // `seq` is the ADAPTER's row count, which is `max(512, n_t)`, not
                // either token count. The pad rows are attended to (see
                // `Adapter.forward`), so trimming `seq` here would be a different
                // model rather than a saving.
                return .{ .data = data, .seq = data.len / anima.anima_2b.context_dim };
            },
            // SenseNova has no text encoder. The conditioning IS the trunk's own
            // prefix KV cache, produced by running the prompt through the BASE MoT
            // copy, so `Cond.data` holds `[n_layers][2][seq][kv_dim]` here rather
            // than `[seq][dim]` hidden states. `Cond.seq` is still the token count,
            // which is also the rope position every image token then takes.
            .sensenova => |*m| {
                const ids = try sensenova.tokenize(gpa, &m.tok, text);
                defer gpa.free(ids);
                const t0 = std.Io.Clock.real.now(self.io);
                const on_cuda = self.cu_be != null and sensenova_cuda.supported(&m.dit);
                const on_vk = !on_cuda and self.gpu_ctx != null and sensenova_gpu.supported(self.gpu_ctx.?, &m.dit);
                var layout = try senseNovaLayout(gpa, &m.dit, ids, o.sn_ref_images, o.prompt_type == .negative);
                defer layout.deinit(gpa);
                var pre = if (on_cuda)
                    try sensenova_cuda.prefixForward(&m.dit, self.cu_be.?, self.io, gpa, layout, o.sn_ref_images, self.actFor(.encoder), o.cancel)
                else if (on_vk) vk: {
                    if (conv_gpu.needsRepack(self.gpu_ctx.?)) try m.dit.repackConvs();
                    break :vk try sensenova_gpu.prefixForward(&m.dit, self.gpu_ctx.?, self.io, gpa, layout, o.sn_ref_images, self.actFor(.encoder), o.cancel);
                } else try m.dit.prefixForward(self.io, gpa, layout, o.sn_ref_images, o.cancel);
                errdefer pre.deinit(gpa);
                const t1 = std.Io.Clock.real.now(self.io);
                // Which stack ran, because the prefix is a SECOND full 8B of
                // weights: on a card that holds only the generation half, this is
                // the pass that streams, and it will not look like the DiT's cost.
                std.log.info("[encode] sensenova prefix {d} tok on {s} {d:.2}s", .{
                    layout.ids.len,
                    if (on_cuda) "cuda" else if (on_vk) "vulkan" else "cpu",
                    @as(f64, @floatFromInt(t1.nanoseconds - t0.nanoseconds)) / 1e9,
                });
                return .{ .data = pre.kv, .seq = pre.seq, .gen_pos = pre.time };
            },
            // Like SenseNova, the conditioning is the LM's K/V, here over the text
            // through the image block's `boi`. An empty negative is the reference's
            // unconditional branch, the block with no chat turn before it.
            .beers => |*m| {
                const uncond = o.prompt_type == .negative and text.len == 0;
                const ids = try beers.imagePrefix(gpa, &m.tok, beers.real_ids, if (uncond) null else text, beers.instructionFor(o.render_seed));
                defer gpa.free(ids);
                const text_only = std.mem.findScalar(u32, ids, m.dit.cfg.ids.time) == null;
                const on_cuda = text_only and self.cu_be != null and beers_cuda.supported(gpa, &m.dit);
                const on_vk = text_only and !on_cuda and self.gpu_ctx != null and beers_gpu.supported(gpa, self.gpu_ctx.?, &m.dit);
                // The trunk the prefill uploads is the denoiser's own.
                self.setMemTag(.dit);
                defer self.setMemTag(.te);
                const t0 = std.Io.Clock.real.now(self.io);
                const kv = if (on_cuda)
                    try beers_cuda.prefill(&m.dit, self.cu_be.?, gpa, ids, o.cancel)
                else if (on_vk)
                    try beers_gpu.prefill(&m.dit, self.gpu_ctx.?, gpa, ids, o.cancel)
                else
                    try beers.prefill(&m.dit, self.io, gpa, ids);
                const t1 = std.Io.Clock.real.now(self.io);
                std.log.info("[encode] beers prefix {d} tok on {s} {d:.2}s", .{
                    ids.len,
                    if (on_cuda) "cuda" else if (on_vk) "vulkan" else "cpu",
                    @as(f64, @floatFromInt(t1.nanoseconds - t0.nanoseconds)) / 1e9,
                });
                return .{ .data = kv, .seq = ids.len };
            },
        }
    }

    /// One Qwen3 encode, dispatched by backend with the CPU forward as the fallback.
    /// Shared by krea2's `encodePrompt` and Z-Image's arm above, the difference
    /// between the two families is the tap list and the template, both of which are
    /// already decided by the time this runs.
    /// `runQwen3` for a vision-conditioned encode.
    ///
    /// An empty payload takes the normal dispatch unchanged, so the text-only path
    /// keeps its CUDA/Vulkan arms. A non-empty one is CPU-ONLY and says so: the
    /// device encoders have neither the deepstack injection nor multimodal rope,
    /// and running them would silently produce a conditioning with no vision in it
    /// rather than a slow correct one.
    fn runQwen3Vision(
        self: *Session,
        gpa: std.mem.Allocator,
        enc: *const qwen3.TextEncoder,
        ids: []const u32,
        vision: qwen3.TextEncoder.Vision,
        o: EncodeOptions,
    ) ![]f32 {
        if (vision.blocks.len == 0 and vision.deepstack.len == 0 and vision.positions == null) {
            return self.runQwen3(gpa, enc, ids, o);
        }
        if (self.cu_be) |b| {
            // Only when the CUDA arm has a GEMM for every weight; otherwise the CPU
            // encode, never noise from a format read as another.
            if (qwen3_cuda.supportsWeights(enc)) {
                return qwen3_cuda.encodeVision(enc, b, self.io, gpa, ids, vision, self.actFor(.encoder), o.cancel) catch |err| {
                    if (err == error.Canceled) return err;
                    std.log.warn("cuda vision-conditioned encode failed ({t}); falling back to CPU (slow)", .{err});
                    return enc.encodeVision(self.io, gpa, ids, vision, o.cancel);
                };
            }
        }
        if (self.cu_be == null) if (self.gpu_ctx) |gc| {
            return qwen3_gpu.encodeVision(enc, gc, self.io, gpa, ids, vision, self.actFor(.encoder), o.cancel) catch |err| {
                if (err == error.Canceled) return err;
                std.log.warn("vulkan vision-conditioned encode failed ({t}); falling back to CPU (slow)", .{err});
                return enc.encodeVision(self.io, gpa, ids, vision, o.cancel);
            };
        };
        return enc.encodeVision(self.io, gpa, ids, vision, o.cancel);
    }

    fn runQwen3(self: *Session, gpa: std.mem.Allocator, enc: *const qwen3.TextEncoder, ids: []const u32, o: EncodeOptions) ![]f32 {
        if (self.cu_be) |b| {
            // Only when the CUDA arm has a GEMM for every weight; otherwise the CPU
            // encode, never noise from a format read as another.
            if (qwen3_cuda.supportsWeights(enc)) {
                return qwen3_cuda.encode(enc, b, self.io, gpa, ids, self.actFor(.encoder), o.cancel) catch |err| {
                    if (err == error.Canceled) return err;
                    std.log.warn("cuda text encode failed ({t}); falling back to CPU (slow)", .{err});
                    return enc.encode(self.io, gpa, ids, o.cancel);
                };
            }
        } else if (self.gpu_ctx) |gc| {
            return qwen3_gpu.encode(enc, gc, self.io, gpa, ids, self.actFor(.encoder), o.cancel) catch |err| {
                if (err == error.Canceled) return err;
                std.log.warn("vulkan text encode failed ({t}); falling back to CPU (slow)", .{err});
                return enc.encode(self.io, gpa, ids, o.cancel);
            };
        }
        return enc.encode(self.io, gpa, ids, o.cancel);
    }

    /// Tokenize one prompt text in the requested dialect. The A1111 path is two passes
    /// (`parseAttention` then `encodeParts`); ComfyUI's is one.
    fn tokenizePrompt(
        self: *Session,
        gpa: std.mem.Allocator,
        tok: *const clip_tok.Tokenizer,
        text: []const u8,
        pad_id: u32,
        o: EncodeOptions,
    ) !clip_tok.Prompt {
        _ = self;
        if (o.prompt_syntax == .comfy) return tok.encodeWeighted(gpa, text, pad_id);

        var arena_state = std.heap.ArenaAllocator.init(gpa);
        defer arena_state.deinit();
        const parts = try prompt_a1111.parseAttention(arena_state.allocator(), text);
        if (o.emphasis == .ignore) {
            // `EmphasisIgnore`: the syntax is still parsed and stripped, so `(a:1.5)`
            // conditions on `a`, not on the punctuation, but every weight becomes 1.0.
            for (parts) |*part| if (!part.isBreak()) {
                part.weight = 1.0;
            };
        }
        return tok.encodeParts(gpa, parts, pad_id);
    }

    /// Whether an A1111 prompt carries a weight that an emphasis-incapable encoder would
    /// leave unapplied. Returns a fact rather than logging or erroring, so the caller decides
    /// what to do with it, and so a test can assert it without printing to stderr on success
    /// (any output from a passing test makes the runner print a misleading failure line).
    ///
    /// This was `error.PromptSyntaxUnsupportedForFamily`, first blanket and then narrowed
    /// to weighted prompts, and both were wrong. The reasoning was the house rule that
    /// silently dropping weights a caller asked for is this area's recurring failure, but
    /// refusing is not the only alternative to silence, and it is not what the ecosystem does.
    /// Emphasis weighting is a CLIP-only feature everywhere it is implemented, checked
    /// against SD.Next (`dev`; A1111 itself never had to decide, having only ever had CLIP):
    ///
    /// - `processing_prompt.set_prompt` gates the emphasis parser behind an allow-list of
    ///   `StableDiffusion*` / `StableCascade` / `Flux`; everything else, Qwen-Image, Wan,
    ///   Lumina, Flux2, and krea2's shape, falls to `prompt_attention = 'fixed'`, i.e. the
    ///   raw string reaches the pipeline unparsed. Chroma and HiDream sit *commented out* of
    ///   that list: tried, then disabled.
    /// - SD3 settles it, having both kinds of encoder at once: the CLIP towers go through the
    ///   weighted provider while the T5 tower is `_get_t5_prompt_embeds(prompt=...)` on the raw
    ///   string, the two then concatenated. Flux is *on* the allow-list and still encodes via
    ///   `pipe.encode_prompt` unweighted ("clip is only used for the pooled embeds").
    ///
    /// So refusing made this engine stricter than any live tool, on a *persistent* setting: a
    /// global choice made for an SDXL render became a hard error on every later krea2 render.
    /// A warning satisfies the house rule (nothing is silent, SD.Next only `debug_log`s its
    /// own fallback) without failing a render nobody else fails.
    ///
    /// The prompt is then encoded verbatim rather than stripped, deliberately: it keeps
    /// `.comfy` and `.a1111` byte-identical on such a model, and `--emphasis ignore` is the
    /// explicit way to ask for the syntax to be parsed away instead.
    fn weightsWouldBeDropped(gpa: std.mem.Allocator, text: []const u8, o: EncodeOptions) !bool {
        if (o.emphasis == .ignore) return false; // already asked for the weights to be dropped
        var arena_state = std.heap.ArenaAllocator.init(gpa);
        defer arena_state.deinit();
        const parts = try prompt_a1111.parseAttention(arena_state.allocator(), text);
        for (parts) |part| {
            // A BREAK is a chunk boundary such a model has no concept of in EITHER dialect,
            // under `.comfy` the word tokenizes literally too, so it is not worth a word.
            if (part.isBreak()) continue;
            if (part.weight != 1.0) return true;
        }
        return false;
    }

    /// The weighting form the encoders should apply for these options.
    fn weightMode(o: EncodeOptions) clip_text.TextEncoder.WeightMode {
        if (o.prompt_syntax == .comfy) return .comfy;
        return switch (o.emphasis) {
            // `ignore` already flattened every weight to 1.0, so the form no longer
            // matters; the cheaper one is picked so no empty-prompt forward is run.
            .no_norm, .ignore => .a1111_no_norm,
            .original => .a1111_original,
        };
    }

    /// Run one CLIP tower on the best available backend, falling back to the CPU only
    /// for errors the CPU can actually recover from.
    ///
    /// The fallback is an ALLOW-LIST, not a catch-all:
    ///
    /// - `UnsupportedDType`: this tower's weights have no GPU GEMM (a block-quantized
    ///   text encoder). A real, expected condition, and the CPU is the right answer.
    /// - `OutOfMemory`: the device reclaim ladder came up short. The context is intact
    ///   and the CPU path needs no VRAM, so recovering is safe and useful.
    /// - everything else, `CudaError` above all: propagate.
    ///
    /// A device FAULT must NOT fall back. `CUDA_ERROR_ILLEGAL_ADDRESS`, and a Vulkan
    /// device loss, are STICKY: once a kernel faults every later call in that context
    /// fails too. Catching any error, warning, and re-running the encode on the CPU
    /// succeeds (it needs no device) and then dies at the denoiser's first conditioning
    /// upload, three stages downstream of the fault, with the real error demoted to a
    /// warning nobody reads. Never recover from a device fault by running the next stage.
    ///
    /// A cancel must propagate too, or cancelling a render silently restarts the encode
    /// on the CPU and takes longer than not cancelling.
    ///
    /// The three arms are not numerically equal and CUDA is the loosest: Vulkan computes
    /// the GEMMs in f32 by default (f16 only under `--encoder-f16`) and tracks the CPU
    /// forward to ~1e-6, while the CUDA arm has only a tensor-core entry point at these
    /// widths and lands ~1e-3. That is the regime `sd_unet_cuda` runs the denoiser in, so
    /// it is consistent rather than newly lossy, but a `cuda` render and a `cpu` render
    /// of one seed do differ slightly.
    fn runClip(
        self: *Session,
        gpa: std.mem.Allocator,
        tower: *const clip_text.TextEncoder,
        out: []f32,
        p: *const clip_tok.Prompt,
        r: clip_text.TextEncoder.PromptRun,
        o: EncodeOptions,
    ) !void {
        if (o.cancel) |c| if (c.load(.monotonic)) return error.Canceled;
        if (self.cu_be) |b| {
            return clip_text_cuda.encodePrompt(tower, b, self.io, gpa, out, p, r, self.actFor(.encoder)) catch |err| {
                if (!clipFallbackOk(err)) return err;
                std.log.warn("cuda clip encode: {t}; falling back to CPU (slow)", .{err});
                return tower.encodePrompt(self.io, gpa, out, p, r);
            };
        }
        // A tower whose LoRA this arm cannot apply encodes on the CPU rather than
        // without it.
        if (self.gpu_ctx) |gc| if (clip_text_gpu.supported(gc, tower)) {
            return clip_text_gpu.encodePrompt(tower, gc, self.io, gpa, out, p, r, self.actFor(.encoder)) catch |err| {
                if (!clipFallbackOk(err)) return err;
                std.log.warn("vulkan clip encode: {t}; falling back to CPU (slow)", .{err});
                return tower.encodePrompt(self.io, gpa, out, p, r);
            };
        };
        return tower.encodePrompt(self.io, gpa, out, p, r);
    }

    /// Whether a GPU text-encode error is one the CPU path can recover from. See
    /// `runClip` for why this is an allow-list and not `catch |_|`.
    fn clipFallbackOk(err: anyerror) bool {
        return switch (err) {
            error.UnsupportedDType, error.OutOfMemory => true,
            else => false,
        };
    }

    /// SDXL's conditioning: both towers, concatenated along the feature axis, plus
    /// CLIP-G's projected pooled row.
    ///
    /// Three conventions here are ecosystem choices rather than derivable facts, and each
    /// produces a plausible image if got wrong (see `clip_tokenizer.encodePadded` and
    /// `clip_text.Config.Naming`):
    ///
    /// 1. The penultimate hidden state, with the final LayerNorm SKIPPED. Both towers,
    ///    not just one. Using the final state instead is the "clip skip 1 vs 2" difference
    ///    and shifts style across the whole image.
    /// 2. CLIP-L is padded with EOS and CLIP-G with 0, so the prompt is tokenized
    ///    twice. The padded slots are conditioning too.
    /// 3. Pooled comes from CLIP-G only, from its *final-LayerNormed* last hidden state
    ///    at the first EOS, then through `text_projection`, a different tensor than
    ///    either half of the concatenated context.
    fn encodeSdxl(self: *Session, gpa: std.mem.Allocator, m: *SdModels, o: EncodeOptions, text: []const u8) !Cond {
        const g = &m.clip_g.?;
        const hl = m.clip.cfg.hidden;
        const hg = g.cfg.hidden;
        const clen = clip_tok.context_length;

        // Tokenized twice: same ids, different padding (convention 2 above). The chunk
        // split is length-driven and the two differ only in padding, so the counts always
        // agree, `min` is ComfyUI's own defensive form, not a case that arises here.
        var pl = try self.tokenizePrompt(gpa, &m.tok, text, clip_tok.eos_id, o);
        defer pl.deinit(gpa);
        var pg = try self.tokenizePrompt(gpa, &m.tok, text, 0, o);
        defer pg.deinit(gpa);
        const chunks = @min(pl.chunks, pg.chunks);
        const seq = chunks * clen;

        // `cap_*` take the penultimate state, which is what the UNet cross-attends to.
        // `final_g` takes CLIP-G's chunk-0 final output, the *only* thing pooled reads.
        const cap_l = try gpa.alloc(f32, pl.seq() * hl);
        defer gpa.free(cap_l);
        // `layers - 1` is "after encoder layer layers-2", i.e. the reference's
        // `hidden_states[-2]`, one short of the last block, before the final norm.
        try self.runClip(gpa, &m.clip, cap_l, &pl, .{
            .mode = weightMode(o),
            .empty_cache = &m.empty_ref,
            .pad_id = clip_tok.eos_id,
            .capture_layer = m.clip.cfg.layers - 1,
        }, o);

        const cap_g = try gpa.alloc(f32, pg.seq() * hg);
        defer gpa.free(cap_g);
        const final_g = try gpa.alloc(f32, clen * hg);
        defer gpa.free(final_g);
        try self.runClip(gpa, g, cap_g, &pg, .{
            .mode = weightMode(o),
            .empty_cache = &m.empty_ref_g,
            .pad_id = 0,
            .capture_layer = g.cfg.layers - 1,
            .final_chunk0 = final_g,
        }, o);

        const data = try gpa.alloc(f32, seq * (hl + hg));
        errdefer gpa.free(data);
        for (0..seq) |p| {
            @memcpy(data[p * (hl + hg) ..][0..hl], cap_l[p * hl ..][0..hl]);
            @memcpy(data[p * (hl + hg) + hl ..][0..hg], cap_g[p * hg ..][0..hg]);
        }

        // Pooled comes from CHUNK 0 only, and is never weighted. It is one vector for
        // the whole prompt, so there is nothing to concatenate; taking it from the last
        // chunk instead would condition `y` on the quality tags alone.
        const pooled = try gpa.alloc(f32, hg);
        errdefer gpa.free(pooled);
        var ids0: [clip_tok.context_length]u32 = undefined;
        pg.idsInto(&ids0, 0);
        const row = g.pooled(final_g, &ids0) orelse return error.NoEosInPrompt;
        g.projectPooled(pooled, row);

        return .{ .data = data, .seq = seq, .pooled = pooled };
    }

    /// Stage 2, build the per-image denoiser (see `Denoiser`). `cond_neg` and a
    /// `cfg` other than 1.0 go together: pass both for classifier-free guidance,
    /// neither for a single forward per step. `sigmas` is the whole schedule (the
    /// Vulkan backend precomputes a timestep vector per entry). Device allocations are
    /// tagged `.latent` and `.dit` for the VRAM meter.
    pub fn denoiser(
        self: *Session,
        gpa: std.mem.Allocator,
        cond_pos: Cond,
        cond_neg: ?Cond,
        cfg: f32,
        lat_h: usize,
        lat_w: usize,
        sigmas: []const f32,
    ) !Denoiser {
        return self.denoiserWithRefs(gpa, cond_pos, cond_neg, cfg, lat_h, lat_w, sigmas, &.{});
    }

    /// `denoiser` plus Mage-Flow-Edit's reference latents, which have to arrive
    /// HERE rather than being assigned afterwards: they set the image token
    /// count, so the RoPE table and every device buffer are sized from them.
    /// Every other family ignores them. `mageflowRefLatents` builds them and the
    /// caller owns them; they must outlive the denoiser.
    pub fn denoiserWithRefs(
        self: *Session,
        gpa: std.mem.Allocator,
        cond_pos: Cond,
        cond_neg: ?Cond,
        cfg: f32,
        lat_h: usize,
        lat_w: usize,
        sigmas: []const f32,
        mf_refs: []const mageflow.Ref,
    ) !Denoiser {
        return self.buildDenoiser(gpa, cond_pos, cond_neg, cfg, lat_h, lat_w, sigmas, mf_refs, null);
    }

    /// The scheduled-LoRA denoiser's denoiser stack, the one `Stack.level` drives:
    /// the UNet's on SD, the session's own elsewhere.
    pub fn denoiserLora(self: *Session) ?*lora_mod.Stack {
        if (self.sd()) |m| return if (m.lora) |sl| &sl.stacks[0] else null;
        return if (self.lora) |*st| st else null;
    }

    /// `sigma` as a `lora.Schedule` reads it (`familyNoiseLevel`).
    pub fn noiseLevel(self: *const Session, sigma: f32) f32 {
        return familyNoiseLevel(self.family(), self.sigmaLadder(), sigma);
    }

    /// `denoiserWithRefs` with every cached part built at the LoRA strengths of
    /// noise level `level`, or of the first step's when null.
    fn buildDenoiser(
        self: *Session,
        gpa: std.mem.Allocator,
        cond_pos: Cond,
        cond_neg: ?Cond,
        cfg: f32,
        lat_h: usize,
        lat_w: usize,
        sigmas: []const f32,
        mf_refs: []const mageflow.Ref,
        level: ?f32,
    ) !Denoiser {
        if (self.family().isAutoregressive()) return error.AutoregressiveFamily;
        lin_cuda.dual_lin.trunk_int8 = self.intGemmFor(.denoiser);
        lin_cuda.dual_lin.trunk_fp8 = self.fp8_gemm;
        lin_cuda.dual_lin.trunk_fp4 = self.fp4_gemm;
        const use_cfg = cfg != 1.0;
        if (use_cfg and cond_neg == null and self.family() != .minimax_h3_image) return error.CfgNeedsNegativeCond;
        // Not built yet: H3's sampler steps a TWO-STREAM latent
        // (video and audio together, on schedules related by the audio carry),
        // and nothing allocates or steps one. Refuse by name here, because the
        // arms below end in a krea2 fallthrough that would otherwise reach
        // `self.k()` and panic with "access of union field 'krea2'".
        if (self.family() == .minimax_h3) return error.FamilyNotImplemented;

        const owned_sigmas = try gpa.dupe(f32, sigmas);
        var d: Denoiser = .{
            .sess = self,
            .lat_h = lat_h,
            .lat_w = lat_w,
            .cfg = cfg,
            .cond_pos = cond_pos,
            .cond_neg = cond_neg,
            .mf_refs = mf_refs,
            .sigmas = owned_sigmas,
        };
        errdefer d.deinit(gpa);
        if (self.denoiserLora()) |st| {
            st.level = level orelse if (sigmas.len > 0) self.noiseLevel(sigmas[0]) else null;
            d.lora_built = st.strengths();
        }

        // The SD family needs the input-scaling scratch and a UNet workspace, both
        // per resolution, plus SDXL's `y`, which is per resolution too. On Vulkan
        // the workspace is device-side and there is one session per conditioning
        // branch; on the CPU it is the host `sd_unet.Workspace`.
        if (self.sd()) |m| {
            m.unet.act = switch (self.actFor(.denoiser)) {
                .f32 => .f32,
                .f16 => .f16,
                .bf16 => .bf16,
            };
            const n = m.unet.cfg.channels * lat_h * lat_w;
            if (use_cfg) d.v_neg = try gpa.alloc(f32, n);
            d.sd_scaled = try gpa.alloc(f32, n);
            d.sd_eps = try gpa.alloc(f32, n);
            // The cap is over EVERY scheduled entry, not just entry 0. A prompt
            // whose variants tokenize to different chunk counts (`[a:a very long tail
            // that spills past 77 tokens:0.5]`) would otherwise size the shared
            // workspace for the wrong one, and cross-attention writes `ctx_seq` rows
            // into it.
            var seq_cap_sd: usize = 0;
            for (0..cond_pos.entryCount()) |i| seq_cap_sd = @max(seq_cap_sd, cond_pos.entry(i).seq);
            if (cond_neg) |*cn| {
                for (0..cn.entryCount()) |i| seq_cap_sd = @max(seq_cap_sd, cn.entry(i).seq);
            }

            // One branch per distinct conditioning. Built eagerly: dedup at encode time
            // keeps this at the number of distinct prompt TEXTS, so an `[a|b]` over 35
            // steps builds 2, not 35.
            d.sd_pos = try gpa.alloc(SdBranch, cond_pos.entryCount());
            @memset(d.sd_pos, .{});
            d.sd_neg = try gpa.alloc(SdBranch, if (cond_neg) |*cn| cn.entryCount() else 0);
            @memset(d.sd_neg, .{});

            const mc = sd_unet.MicroCond.forSize(lat_h * 8, lat_w * 8);
            {
                self.setMemTag(.latent);
                defer self.setMemTag(.dit);
                for ([_]?*const Cond{ &cond_pos, if (cond_neg) |*cn| cn else null }, 0..) |maybe, side| {
                    const c = maybe orelse continue;
                    const arr = if (side == 0) d.sd_pos else d.sd_neg;
                    for (arr, 0..) |*br, i| {
                        const ce = c.entry(i);
                        // `y` first: a session folds the label embedding into its
                        // per-forward biases and therefore needs the micro-conditioning
                        // already built.
                        //
                        // The micro-conditioning is `original == target == this image, no
                        // crop`, what ComfyUI and diffusers both default to, and not a
                        // free choice: SDXL learned to associate small declared originals
                        // with low-quality training crops, so declaring anything smaller
                        // than the render asks the model for a worse image.
                        if (m.unet.cfg.adm_channels) |adm_len| {
                            br.adm = try gpa.alloc(f32, adm_len);
                            sd_unet.admVector(br.adm.?, ce.pooled orelse return error.MissingPooledCond, mc);
                        }
                        if (self.cu_be) |b| {
                            br.cu = try sd_unet_cuda.Session.init(gpa, b, &m.unet, ce.data, ce.seq, br.adm);
                        } else if (self.sdVk()) |gc| {
                            if (conv_gpu.needsRepack(gc)) try m.unet.repackConvs(gpa);
                            br.vk = try sd_unet_gpu.Session.init(gpa, gc, &m.unet, ce.data, ce.seq, br.adm);
                        }
                    }
                }
            }

            if (self.cu_be) |b| {
                self.setMemTag(.latent);
                defer self.setMemTag(.dit);
                d.sd_cu_ws = try sd_unet_cuda.Workspace.init(gpa, b, &m.unet, lat_h, lat_w, seq_cap_sd);
                if (use_cfg and self.cfgLockstep(&d, sd_unet_cuda.Workspace.laneBytes(b, &m.unet, lat_h, lat_w, seq_cap_sd), sd_unet_dev.blockWeightBytes(&m.unet))) {
                    d.sd_cu_lane = try sd_unet_cuda.Workspace.initLane(gpa, b, &m.unet, lat_h, lat_w, seq_cap_sd);
                    d.sd_eps_neg = try gpa.alloc(f32, n);
                }
            } else if (self.sdVk()) |gc| {
                self.setMemTag(.latent);
                defer self.setMemTag(.dit);
                d.sd_vk_ws = try sd_unet_gpu.Workspace.init(gpa, gc, &m.unet, lat_h, lat_w, seq_cap_sd);
                if (use_cfg and self.cfgLockstep(&d, sd_unet_gpu.Workspace.laneBytes(gc, &m.unet, lat_h, lat_w, seq_cap_sd), sd_unet_dev.blockWeightBytes(&m.unet))) {
                    d.sd_vk_lane = try sd_unet_gpu.Workspace.initLane(gpa, gc, &m.unet, lat_h, lat_w, seq_cap_sd);
                    d.sd_eps_neg = try gpa.alloc(f32, n);
                }
            } else {
                d.sd_ws = try sd_unet.Workspace.init(gpa, &m.unet, lat_h, lat_w, seq_cap_sd);
            }
            return d;
        }

        if (self.family() == .mageflow) {
            const m = &self.models.mageflow;
            if (use_cfg) d.v_neg = try gpa.alloc(f32, mageflow.channels * lat_h * lat_w);
            // The reference latents have to be in place before the sessions are
            // built: they set the token count, the RoPE table and every buffer
            // size. `generate` assigns them before this call for that reason; a
            // caller driving the stages does the same.
            if (self.cu_be) |b| {
                if (mageflow_cuda.supported(&m.dit)) {
                    self.setMemTag(.latent);
                    defer self.setMemTag(.dit);
                    var n_tok = lat_h * lat_w;
                    for (d.mf_refs) |r| n_tok += r.h * r.w;
                    d.mf_cu = try mageflow_cuda.Session.init(gpa, self.io, b, &m.dit, lat_h, lat_w, cond_pos.data, cond_pos.seq, d.mf_refs, sigmas);
                    if (cond_neg) |cn| {
                        // Both branches must present the same image tokens, or
                        // the two passes would attend over different sequences
                        // and the guidance would mix two geometries. ComfyUI
                        // puts the same references on both; only the
                        // instruction differs, so only `seq_txt` may.
                        d.mf_cu_neg = try mageflow_cuda.Session.init(gpa, self.io, b, &m.dit, lat_h, lat_w, cn.data, cn.seq, d.mf_refs, sigmas);
                    }
                    // Sized for the LONGER of the two text halves, since one
                    // workspace serves both branches.
                    const seq_txt_cap = @max(cond_pos.seq, if (cond_neg) |cn| cn.seq else 0);
                    const act = self.actFor(.denoiser);
                    d.mf_cu_ws = try mageflow_cuda.Workspace.init(b, &m.dit, seq_txt_cap, n_tok, act);
                    if (use_cfg and self.cfgLockstep(&d, mageflow_cuda.Workspace.laneBytes(&m.dit, seq_txt_cap, n_tok), mageflow_dev.blockWeightBytes(&m.dit)))
                        d.mf_cu_lane = try mageflow_cuda.Workspace.initLane(b, &m.dit, seq_txt_cap, n_tok, act);
                } else {
                    std.log.warn("Mage-Flow: this checkpoint's weight dtype has no CUDA GEMM path; " ++
                        "the trunk runs on the CPU. Expect CPU sampling speed.", .{});
                }
            } else if (self.gpu_ctx) |gc| {
                if (mageflow_gpu.supported(gc, &m.dit)) {
                    self.setMemTag(.latent);
                    defer self.setMemTag(.dit);
                    var n_tok = lat_h * lat_w;
                    for (d.mf_refs) |r| n_tok += r.h * r.w;
                    d.mf_vk = try mageflow_gpu.Session.init(gpa, self.io, gc, &m.dit, lat_h, lat_w, cond_pos.data, cond_pos.seq, d.mf_refs, sigmas);
                    if (cond_neg) |cn| {
                        d.mf_vk_neg = try mageflow_gpu.Session.init(gpa, self.io, gc, &m.dit, lat_h, lat_w, cn.data, cn.seq, d.mf_refs, sigmas);
                    }
                    const seq_txt_cap = @max(cond_pos.seq, if (cond_neg) |cn| cn.seq else 0);
                    const act = self.actFor(.denoiser);
                    d.mf_vk_ws = try mageflow_gpu.Workspace.init(gc, &m.dit, seq_txt_cap, n_tok, act);
                    if (use_cfg and self.cfgLockstep(&d, mageflow_gpu.Workspace.laneBytes(&m.dit, seq_txt_cap, n_tok), mageflow_dev.blockWeightBytes(&m.dit)))
                        d.mf_vk_lane = try mageflow_gpu.Workspace.initLane(gc, &m.dit, seq_txt_cap, n_tok, act);
                }
            }
            return d;
        }

        if (self.family() == .qwen_image21) {
            const m = &self.models.qwen_image21;
            if (use_cfg) d.v_neg = try gpa.alloc(f32, m.dit.cfg.out_ch * lat_h * lat_w);
            if (self.cu_be) |b| {
                if (qwen_image21_cuda.supported(gpa, &m.dit)) {
                    self.setMemTag(.latent);
                    defer self.setMemTag(.dit);
                    d.qi_cu = try qwen_image21_cuda.Session.init(gpa, self.io, b, &m.dit, lat_h, lat_w, cond_pos.data, cond_pos.seq, sigmas);
                    if (cond_neg) |cn| d.qi_cu_neg = try qwen_image21_cuda.Session.init(gpa, self.io, b, &m.dit, lat_h, lat_w, cn.data, cn.seq, sigmas);
                    const pre_cap = @max(d.qi_cu.?.pre, if (d.qi_cu_neg) |n| n.pre else 0);
                    const act = self.actFor(.denoiser);
                    d.qi_cu_ws = try qwen_image21_cuda.Workspace.init(b, &m.dit, lat_h * lat_w, pre_cap, act);
                    if (use_cfg and self.cfgLockstep(&d, qwen_image21_cuda.Workspace.laneBytes(&m.dit, lat_h * lat_w, pre_cap), qwen_image21_dev.blockWeightBytes(&m.dit)))
                        d.qi_cu_lane = try qwen_image21_cuda.Workspace.initLane(b, &m.dit, lat_h * lat_w, pre_cap, act);
                } else {
                    std.log.warn("Qwen-Image 2.1: this checkpoint's weight dtype has no CUDA GEMM path; the trunk runs on the CPU.", .{});
                }
            } else if (self.gpu_ctx) |gc| {
                if (qwen_image21_gpu.supported(gc, &m.dit)) {
                    self.setMemTag(.latent);
                    defer self.setMemTag(.dit);
                    d.qi_vk = try qwen_image21_gpu.Session.init(gpa, self.io, gc, &m.dit, lat_h, lat_w, cond_pos.data, cond_pos.seq, sigmas);
                    if (cond_neg) |cn| d.qi_vk_neg = try qwen_image21_gpu.Session.init(gpa, self.io, gc, &m.dit, lat_h, lat_w, cn.data, cn.seq, sigmas);
                    const pre_cap = @max(d.qi_vk.?.pre, if (d.qi_vk_neg) |n| n.pre else 0);
                    const act = self.actFor(.denoiser);
                    d.qi_vk_ws = try qwen_image21_gpu.Workspace.init(gc, &m.dit, lat_h * lat_w, pre_cap, act);
                    if (use_cfg and self.cfgLockstep(&d, qwen_image21_gpu.Workspace.laneBytes(&m.dit, lat_h * lat_w, pre_cap, act), qwen_image21_dev.blockWeightBytes(&m.dit)))
                        d.qi_vk_lane = try qwen_image21_gpu.Workspace.initLane(gc, &m.dit, lat_h * lat_w, pre_cap, act);
                } else {
                    std.log.warn("Qwen-Image 2.1: this device or weight dtype has no Vulkan path; the trunk runs on the CPU.", .{});
                }
            }
            return d;
        }

        if (self.family() == .moss_image) {
            const m = &self.models.moss_image;
            if (use_cfg) d.v_neg = try gpa.alloc(f32, m.dit.cfg.channels * lat_h * lat_w);
            if (self.cu_be) |b| {
                if (moss_image_cuda.supported(&m.dit)) {
                    self.setMemTag(.latent);
                    defer self.setMemTag(.dit);
                    d.mi_cu = try moss_image_cuda.Session.init(gpa, self.io, b, &m.dit, lat_h, lat_w, cond_pos.data, cond_pos.seq, sigmas);
                    if (cond_neg) |cn| d.mi_cu_neg = try moss_image_cuda.Session.init(gpa, self.io, b, &m.dit, lat_h, lat_w, cn.data, cn.seq, sigmas);
                    const seq_txt_cap = @max(cond_pos.seq, if (cond_neg) |cn| cn.seq else 0);
                    d.mi_cu_ws = try moss_image_cuda.Workspace.init(b, &m.dit, lat_h * lat_w, seq_txt_cap, self.actFor(.denoiser));
                } else {
                    std.log.warn("MOSS-Image: this checkpoint's weight dtype has no CUDA GEMM path; the trunk runs on the CPU.", .{});
                }
            } else if (self.gpu_ctx) |gc| {
                if (moss_image_gpu.supported(gc, &m.dit)) {
                    self.setMemTag(.latent);
                    defer self.setMemTag(.dit);
                    d.mi_vk = try moss_image_gpu.Session.init(gpa, self.io, gc, &m.dit, lat_h, lat_w, cond_pos.data, cond_pos.seq, sigmas);
                    if (cond_neg) |cn| d.mi_vk_neg = try moss_image_gpu.Session.init(gpa, self.io, gc, &m.dit, lat_h, lat_w, cn.data, cn.seq, sigmas);
                    const seq_txt_cap = @max(cond_pos.seq, if (cond_neg) |cn| cn.seq else 0);
                    d.mi_vk_ws = try moss_image_gpu.Workspace.init(gc, &m.dit, lat_h * lat_w, seq_txt_cap, self.actFor(.denoiser));
                } else {
                    std.log.warn("MOSS-Image: this checkpoint's weight dtype has no Vulkan GEMM path; the trunk runs on the CPU.", .{});
                }
            }
            return d;
        }

        if (self.family() == .fibo) {
            const m = &self.models.fibo;
            const blocks = m.dit.cfg.blocks();
            const states = m.enc.tapCount();
            // Cond and uncond run unpadded: padding the shorter text, as diffusers
            // batches them, only adds rows its own mask hides.
            d.fb15_pos = try fibo_text.Context.init(gpa, cond_pos.data, cond_pos.seq, states, m.enc.cfg.hidden, blocks);
            d.fb15_text[0] = cond_pos.seq;
            if (use_cfg) {
                d.v_neg = try gpa.alloc(f32, m.dit.cfg.channels * lat_h * lat_w);
                d.fb15_neg = try fibo_text.Context.init(gpa, cond_neg.?.data, cond_neg.?.seq, states, m.enc.cfg.hidden, blocks);
                d.fb15_text[1] = cond_neg.?.seq;
            }
            const text_cap = @max(d.fb15_text[0], d.fb15_text[1]);
            const act = self.actFor(.denoiser);
            if (self.cu_be) |b| {
                if (fibo_cuda.supported(gpa, &m.dit)) {
                    self.setMemTag(.latent);
                    defer self.setMemTag(.dit);
                    d.fb15_cu = try fibo_cuda.Session.init(gpa, self.io, b, &m.dit, lat_h, lat_w, d.fb15_pos.?, d.fb15_text[0], sigmas, act);
                    if (d.fb15_neg) |n| d.fb15_cu_neg = try fibo_cuda.Session.init(gpa, self.io, b, &m.dit, lat_h, lat_w, n, d.fb15_text[1], sigmas, act);
                    d.fb15_cu_ws = try fibo_cuda.Workspace.init(b, &m.dit, lat_h * lat_w, text_cap, act);
                    if (use_cfg and self.cfgLockstep(&d, fibo_cuda.Workspace.laneBytes(&m.dit, lat_h * lat_w, text_cap, act), fibo_dev.blockWeightBytes(&m.dit)))
                        d.fb15_cu_lane = try fibo_cuda.Workspace.initLane(b, &m.dit, lat_h * lat_w, text_cap, act);
                } else std.log.warn("Fibo 1.5: this checkpoint's weight dtype has no CUDA GEMM path; the trunk runs on the CPU.", .{});
            } else if (self.gpu_ctx) |gc| {
                if (fibo_gpu.supported(gc, &m.dit)) {
                    self.setMemTag(.latent);
                    defer self.setMemTag(.dit);
                    d.fb15_vk = try fibo_gpu.Session.init(gpa, self.io, gc, &m.dit, lat_h, lat_w, d.fb15_pos.?, d.fb15_text[0], sigmas, act);
                    if (d.fb15_neg) |n| d.fb15_vk_neg = try fibo_gpu.Session.init(gpa, self.io, gc, &m.dit, lat_h, lat_w, n, d.fb15_text[1], sigmas, act);
                    d.fb15_vk_ws = try fibo_gpu.Workspace.init(gc, &m.dit, lat_h * lat_w, text_cap, act);
                    if (use_cfg and self.cfgLockstep(&d, fibo_gpu.Workspace.laneBytes(&m.dit, lat_h * lat_w, text_cap, act), fibo_dev.blockWeightBytes(&m.dit)))
                        d.fb15_vk_lane = try fibo_gpu.Workspace.initLane(gc, &m.dit, lat_h * lat_w, text_cap, act);
                } else std.log.warn("Fibo 1.5: this checkpoint's weight dtype has no Vulkan path (or the device has no tensor cores); the trunk runs on the CPU.", .{});
            }
            return d;
        }

        if (self.family() == .minimax_h3_image) {
            if (use_cfg) d.v_neg = try gpa.alloc(f32, minimax_h3.latent_channels * lat_h * lat_w);
            d.h3i = try H3Image.init(self, gpa, cond_pos, lat_h, lat_w, use_cfg);
            return d;
        }

        if (self.family() == .fibo2) {
            const m = &self.models.fibo2;
            // Cond and uncond run separately: the gist count follows each text's own length.
            const neg: ?Cond = if (use_cfg) cond_neg.? else null;
            if (use_cfg) d.v_neg = try gpa.alloc(f32, m.dit.cfg.channels * lat_h * lat_w);
            const text_cap = @max(cond_pos.seq, if (neg) |cn| cn.seq else 0);
            if (self.cu_be) |b| {
                if (fibo2_cuda.supported(gpa, &m.dit)) {
                    self.setMemTag(.latent);
                    defer self.setMemTag(.dit);
                    d.fb_cu = try fibo2_cuda.Session.init(gpa, self.io, b, &m.dit, lat_h, lat_w, cond_pos.data, cond_pos.seq, sigmas, null);
                    if (neg) |cn| d.fb_cu_neg = try fibo2_cuda.Session.init(gpa, self.io, b, &m.dit, lat_h, lat_w, cn.data, cn.seq, sigmas, null);
                    const act = self.actFor(.denoiser);
                    d.fb_cu_ws = try fibo2_cuda.Workspace.init(b, &m.dit, lat_h * lat_w, act);
                    if (neg != null and self.cfgLockstep(&d, fibo2_cuda.Workspace.laneBytes(&m.dit, lat_h * lat_w), fibo2_dev.blockWeightBytes(&m.dit)))
                        d.fb_cu_lane = try fibo2_cuda.Workspace.initLane(b, &m.dit, lat_h * lat_w, act);
                    return d;
                }
                std.log.warn("Fibo 2.0: this checkpoint's weight dtype has no CUDA GEMM path; the trunk runs on the CPU.", .{});
            } else if (self.gpu_ctx) |gc| {
                if (fibo2_gpu.supported(gc, &m.dit)) {
                    self.setMemTag(.latent);
                    defer self.setMemTag(.dit);
                    d.fb_vk = try fibo2_gpu.Session.init(gpa, self.io, gc, &m.dit, lat_h, lat_w, cond_pos.data, cond_pos.seq, sigmas, null);
                    if (neg) |cn| d.fb_vk_neg = try fibo2_gpu.Session.init(gpa, self.io, gc, &m.dit, lat_h, lat_w, cn.data, cn.seq, sigmas, null);
                    const act = self.actFor(.denoiser);
                    d.fb_vk_ws = try fibo2_gpu.Workspace.init(gc, &m.dit, lat_h * lat_w, text_cap, act);
                    if (neg != null and self.cfgLockstep(&d, fibo2_gpu.Workspace.laneBytes(&m.dit, lat_h * lat_w, act), fibo2_dev.blockWeightBytes(&m.dit)))
                        d.fb_vk_lane = try fibo2_gpu.Workspace.initLane(gc, &m.dit, lat_h * lat_w, act);
                    return d;
                }
                std.log.warn("Fibo 2.0: this checkpoint's weight dtype has no Vulkan path (or the device has no tensor cores); the trunk runs on the CPU.", .{});
            }
            d.fb_pre = try m.dit.prefix(self.io, gpa, cond_pos.data, cond_pos.seq);
            if (neg) |cn| d.fb_pre_neg = try m.dit.prefix(self.io, gpa, cn.data, cn.seq);
            return d;
        }

        if (self.family() == .zimage) {
            const m = self.zi();
            if (use_cfg) d.v_neg = try gpa.alloc(f32, zimage.latent_channels * lat_h * lat_w);
            // Both branches must pad to the SAME caption length, or the image
            // half's RoPE positions (which start at `cap_padded + 1`) would differ
            // between the two CFG passes and the guidance would mix two different
            // geometries. The pad multiple makes that automatic only when the two
            // prompts land in the same bucket, so it is asserted rather than assumed.
            d.zi_cap_pos = try m.dit.capTokens(self.io, gpa, cond_pos.data, cond_pos.seq);
            d.zi_cap_padded = zimage.z_image.padded(cond_pos.seq);
            if (cond_neg) |cn| {
                if (zimage.z_image.padded(cn.seq) != d.zi_cap_padded) return error.CondLengthMismatch;
                d.zi_cap_neg = try m.dit.capTokens(self.io, gpa, cn.data, cn.seq);
            }

            // A device that cannot run the trunk says so rather than being quietly 100x
            // slow: a silent CPU trunk reads as a hang, not as a fallback.
            const act = self.actFor(.denoiser);
            if (self.gpu_ctx) |gc| {
                if (zimage_gpu.supported(gc, &m.dit)) {
                    self.setMemTag(.latent);
                    defer self.setMemTag(.dit);
                    d.zi_vk = try zimage_gpu.Session.init(gpa, self.io, gc, &m.dit, lat_h, lat_w, d.zi_cap_pos.?, d.zi_cap_padded, sigmas);
                    if (d.zi_cap_neg) |cn| {
                        d.zi_vk_neg = try zimage_gpu.Session.init(gpa, self.io, gc, &m.dit, lat_h, lat_w, cn, d.zi_cap_padded, sigmas);
                    }
                    d.zi_vk_ws = try zimage_gpu.Workspace.init(gc, &m.dit, lat_h, lat_w, d.zi_cap_padded, act);
                    if (use_cfg and self.cfgLockstep(&d, zimage_gpu.Workspace.laneBytes(&m.dit, lat_h, lat_w, d.zi_cap_padded, act), zimage_dev.blockWeightBytes(&m.dit)))
                        d.zi_vk_lane = try zimage_gpu.Workspace.initLane(gc, &m.dit, lat_h, lat_w, d.zi_cap_padded, act);
                } else {
                    std.log.warn("Z-Image: this device has no tensor-core pipeline for the DiT's " ++
                        "weights; the trunk runs on the CPU. Expect CPU sampling speed.", .{});
                }
            } else if (self.cu_be) |b| {
                if (zimage_cuda.supported(&m.dit)) {
                    self.setMemTag(.latent);
                    defer self.setMemTag(.dit);
                    d.zi_cu = try zimage_cuda.Session.init(gpa, self.io, b, &m.dit, lat_h, lat_w, d.zi_cap_pos.?, d.zi_cap_padded, sigmas);
                    if (d.zi_cap_neg) |cn| {
                        d.zi_cu_neg = try zimage_cuda.Session.init(gpa, self.io, b, &m.dit, lat_h, lat_w, cn, d.zi_cap_padded, sigmas);
                    }
                    d.zi_cu_ws = try zimage_cuda.Workspace.init(b, &m.dit, lat_h, lat_w, d.zi_cap_padded, act);
                    if (use_cfg and self.cfgLockstep(&d, zimage_cuda.Workspace.laneBytes(&m.dit, lat_h, lat_w, d.zi_cap_padded), zimage_dev.blockWeightBytes(&m.dit)))
                        d.zi_cu_lane = try zimage_cuda.Workspace.initLane(b, &m.dit, lat_h, lat_w, d.zi_cap_padded, act);
                } else {
                    std.log.warn("Z-Image: this checkpoint's weight dtype has no CUDA GEMM path; " ++
                        "the trunk runs on the CPU. Expect CPU sampling speed.", .{});
                }
            }
            return d;
        }

        if (use_cfg) d.v_neg = try gpa.alloc(f32, wan_vae.latent_channels * lat_h * lat_w);

        // The per-image device buffers (session + activation workspace) are the
        // meter's "latent / working" segment, tagged so it is MEASURED rather
        // than left as a remainder. Restored to `.dit` on the way out, since what
        // follows is the sampling loop's lazily streamed weights and attention
        // scratch.
        self.setMemTag(.latent);
        defer self.setMemTag(.dit);

        if (self.family() == .anima) {
            if (use_cfg) d.v_neg = try gpa.alloc(f32, anima.latent_channels * lat_h * lat_w);
            const dit = &self.models.anima.dit;
            // Both device arms precompute cross-attention's K and V for every block
            // here, from `cond`, they are per-IMAGE constants, so a session is bound to
            // one conditioning and CFG needs two of them, exactly as Z-Image's is.
            const t_sess0 = std.Io.Clock.real.now(self.io);
            defer {
                const dt = @as(f64, @floatFromInt(std.Io.Clock.real.now(self.io).nanoseconds - t_sess0.nanoseconds)) / 1e9;
                // This is the "slow to start" cost. Both device arms precompute
                // cross-attention's K/V for all 28 blocks on the HOST, per conditioning,
                // 28 x 2 GEMMs of [512, 2048] x [2048, 1024] = ~120 GFLOP each, doubled
                // under CFG. Cheap as a share of a STEP (0.56%) and expensive as a
                // one-off before the first step, which is a distinction the earlier
                // per-step framing hid.
                if (dt > 0.05) std.log.info("[anima] per-image device session built in {d:.2}s", .{dt});
            }
            // ONE folded modulation schedule, shared by both branches: it depends on the
            // sigma alone, so building it per session did the whole thing twice per image
            // (measured 0.51 s + 0.29 s of a 1.11 s setup).
            if (self.cu_be != null or self.gpu_ctx != null) {
                d.an_mods = try dit.modulationSchedule(self.io, gpa, sigmas);
            }
            if (self.cu_be) |b| {
                if (anima_cuda.supported(dit)) {
                    d.an_cu = try anima_cuda.Session.init(gpa, b, dit, lat_h, lat_w, cond_pos.data, cond_pos.seq, sigmas, d.an_mods.?);
                    if (use_cfg) {
                        const cn = cond_neg.?;
                        d.an_cu_neg = try anima_cuda.Session.init(gpa, b, dit, lat_h, lat_w, cn.data, cn.seq, sigmas, d.an_mods.?);
                    }
                    const act = self.actFor(.denoiser);
                    d.an_cu_ws = try anima_cuda.Workspace.init(b, dit, lat_h, lat_w, act);
                    if (use_cfg and self.cfgLockstep(&d, anima_cuda.Workspace.laneBytes(dit, lat_h, lat_w), anima_dev.blockWeightBytes(dit)))
                        d.an_cu_lane = try anima_cuda.Workspace.initLane(b, dit, lat_h, lat_w, act);
                } else {
                    warnAnimaCpu();
                }
            } else if (self.gpu_ctx) |gc| {
                if (anima_gpu.supported(gc, dit)) {
                    d.an_vk = try anima_gpu.Session.init(gpa, self.io, gc, dit, lat_h, lat_w, cond_pos.data, cond_pos.seq, sigmas, d.an_mods.?);
                    if (use_cfg) {
                        const cn = cond_neg.?;
                        d.an_vk_neg = try anima_gpu.Session.init(gpa, self.io, gc, dit, lat_h, lat_w, cn.data, cn.seq, sigmas, d.an_mods.?);
                    }
                    const act = self.actFor(.denoiser);
                    const tc = d.an_vk.?.tc;
                    d.an_vk_ws = try anima_gpu.Workspace.init(gc, dit, lat_h, lat_w, tc, act);
                    if (use_cfg and self.cfgLockstep(&d, anima_gpu.Workspace.laneBytes(dit, lat_h, lat_w, tc), anima_dev.blockWeightBytes(dit)))
                        d.an_vk_lane = try anima_gpu.Workspace.initLane(gc, dit, lat_h, lat_w, tc, act);
                } else {
                    warnAnimaCpu();
                }
            }
            return d;
        }

        // Beers' conditioning is the prefix's K/V: uploaded once per branch to a device
        // session, the two sharing a workspace sized for the longer prefix, with the
        // time token primed for every time on the schedule; or on the CPU moved into a
        // cache sized for this resolution.
        if (self.family() == .beers) {
            const model = &self.models.beers.dit;
            const g: beers_dev.Grid = .{ .gh = lat_h, .gw = lat_w };
            const cap = @max(cond_pos.seq, if (use_cfg) cond_neg.?.seq else 0);
            const ts = try gpa.alloc(f32, sigmas.len);
            defer gpa.free(ts);
            var n_ts: usize = 0;
            for (sigmas) |sg| if (sg > 0) {
                ts[n_ts] = beers.timeOf(sg);
                n_ts += 1;
            };
            const slots = beers_dev.timeSlots(n_ts);
            if (self.cu_be) |b| {
                if (beers_cuda.supported(gpa, model)) {
                    {
                        self.setMemTag(.latent);
                        defer self.setMemTag(.dit);
                        d.bz_cu = try beers_cuda.Session.init(gpa, b, model, cond_pos.data, cond_pos.seq, cond_pos.gen_pos orelse cond_pos.seq, lat_h, lat_w, slots);
                        if (use_cfg) d.bz_cu_neg = try beers_cuda.Session.init(gpa, b, model, cond_neg.?.data, cond_neg.?.seq, cond_neg.?.gen_pos orelse cond_neg.?.seq, lat_h, lat_w, slots);
                        d.bz_cu_ws = try beers_cuda.Workspace.init(b, model, cap, g);
                    }
                    // Priming is the first forward, and the weights it uploads are the trunk's.
                    inline for (.{ "bz_cu", "bz_cu_neg" }) |f| if (@field(d, f)) |*bs|
                        try beers_cuda.prime(model, b, bs, &d.bz_cu_ws.?, self.io, gpa, ts[0..n_ts]);
                    return d;
                }
                std.log.warn("Beers: this device cannot run its linears; it runs on the CPU. Expect CPU sampling speed.", .{});
            } else if (self.gpu_ctx) |gc| {
                if (beers_gpu.supported(gpa, gc, model)) {
                    {
                        self.setMemTag(.latent);
                        defer self.setMemTag(.dit);
                        d.bz_vk = try beers_gpu.Session.init(gpa, gc, model, cond_pos.data, cond_pos.seq, cond_pos.gen_pos orelse cond_pos.seq, lat_h, lat_w, slots);
                        if (use_cfg) d.bz_vk_neg = try beers_gpu.Session.init(gpa, gc, model, cond_neg.?.data, cond_neg.?.seq, cond_neg.?.gen_pos orelse cond_neg.?.seq, lat_h, lat_w, slots);
                        d.bz_vk_ws = try beers_gpu.Workspace.init(gc, model, cap, g);
                    }
                    inline for (.{ "bz_vk", "bz_vk_neg" }) |f| if (@field(d, f)) |*bs|
                        try beers_gpu.prime(model, gc, bs, &d.bz_vk_ws.?, self.io, gpa, ts[0..n_ts]);
                    return d;
                }
                std.log.warn("Beers: this device cannot run its linears; it runs on the CPU. Expect CPU sampling speed.", .{});
            }
            d.bz_pos = try beers.Cond.fromPrefill(model, gpa, cond_pos.data, cond_pos.seq, cond_pos.gen_pos orelse cond_pos.seq, lat_h, lat_w);
            if (use_cfg) d.bz_neg = try beers.Cond.fromPrefill(model, gpa, cond_neg.?.data, cond_neg.?.seq, cond_neg.?.gen_pos orelse cond_neg.?.seq, lat_h, lat_w);
            return d;
        }
        // One workspace, shared by both conditioning passes, sized to the longer
        // of the two sequences.
        // SenseNova takes its own arm because it has no text fusion to cache: the
        // conditioning is already the prefix KV cache and the canvas is the latent,
        // so its per-image state is the rope tables, that cache on the device and,
        // on the host, the negative branch's velocity.
        if (self.family() == .sensenova) {
            if (use_cfg) d.v_neg = try gpa.alloc(f32, sensenova.latent_channels * lat_h * lat_w);
            const m = &self.models.sensenova;
            if (self.cu_be) |b| {
                if (sensenova_cuda.supported(&m.dit)) {
                    self.setMemTag(.latent);
                    defer self.setMemTag(.dit);
                    d.sn_cu = try sensenova_cuda.Session.init(gpa, b, &m.dit, lat_h, lat_w, senseNovaPrefix(&m.dit, cond_pos));
                    if (cond_neg) |cn| d.sn_cu_neg = try sensenova_cuda.Session.init(gpa, b, &m.dit, lat_h, lat_w, senseNovaPrefix(&m.dit, cn));
                    const cap = @max(cond_pos.seq, if (cond_neg) |cn| cn.seq else 0);
                    d.sn_cu_ws = try sensenova_cuda.Workspace.init(b, &m.dit, &d.sn_cu.?, cap, self.actFor(.denoiser));
                } else {
                    std.log.warn("SenseNova: this device cannot run the trunk's GEMMs; it runs on the " ++
                        "CPU. Expect CPU sampling speed.", .{});
                }
            } else if (self.gpu_ctx) |gc| {
                if (sensenova_gpu.supported(gc, &m.dit)) {
                    if (conv_gpu.needsRepack(gc)) try m.dit.repackConvs();
                    self.setMemTag(.latent);
                    defer self.setMemTag(.dit);
                    d.sn_vk = try sensenova_gpu.Session.init(gpa, gc, &m.dit, lat_h, lat_w, senseNovaPrefix(&m.dit, cond_pos));
                    if (cond_neg) |cn| d.sn_vk_neg = try sensenova_gpu.Session.init(gpa, gc, &m.dit, lat_h, lat_w, senseNovaPrefix(&m.dit, cn));
                    const cap = @max(cond_pos.seq, if (cond_neg) |cn| cn.seq else 0);
                    d.sn_vk_ws = try sensenova_gpu.Workspace.init(gc, &m.dit, &d.sn_vk.?, cap, self.actFor(.denoiser));
                } else {
                    std.log.warn("SenseNova: this device cannot run the trunk's GEMMs; it runs on the " ++
                        "CPU. Expect CPU sampling speed.", .{});
                }
            }
            return d;
        }

        const seq_cap = @max(cond_pos.seq, if (cond_neg) |c| c.seq else 0);
        const dit = &self.k().dit;
        if (self.cu_be) |b| {
            d.cu_pos = try dit_cuda.Session.init(gpa, self.io, b, dit, lat_h, lat_w, cond_pos.data, cond_pos.seq);
            if (use_cfg) d.cu_neg = try dit_cuda.Session.init(gpa, self.io, b, dit, lat_h, lat_w, cond_neg.?.data, cond_neg.?.seq);
            const act = self.actFor(.denoiser);
            d.cu_ws = try dit_cuda.Workspace.init(b, lat_h, lat_w, seq_cap, act);
            if (use_cfg and self.cfgLockstep(&d, dit_cuda.Workspace.laneBytes(lat_h, lat_w, seq_cap, act), dit_dev.blockWeightBytes(dit)))
                d.cu_lane = try dit_cuda.Workspace.initLane(b, lat_h, lat_w, seq_cap, act);
        } else if (self.gpu_ctx) |gc| {
            if (dit_gpu.supported(gc, dit)) {
                d.vk_pos = try dit_gpu.Session.init(gpa, self.io, gc, dit, lat_h, lat_w, cond_pos.data, cond_pos.seq, sigmas);
                if (use_cfg) d.vk_neg = try dit_gpu.Session.init(gpa, self.io, gc, dit, lat_h, lat_w, cond_neg.?.data, cond_neg.?.seq, sigmas);
                const act = self.actFor(.denoiser);
                d.vk_ws = try dit_gpu.Workspace.init(gc, lat_h, lat_w, seq_cap, act);
                if (use_cfg and self.cfgLockstep(&d, dit_gpu.Workspace.laneBytes(gc, lat_h, lat_w, seq_cap), dit_dev.blockWeightBytes(dit)))
                    d.vk_lane = try dit_gpu.Workspace.initLane(gc, lat_h, lat_w, seq_cap, act);
            }
        }
        return d;
    }

    /// One denoiser forward, self-contained: `v_out = model(latent, sigma, cond)`.
    ///
    /// This is level 2's primitive (plan §7), a fixed latent, sigma and
    /// conditioning through the model once, with no sampler and therefore no
    /// trajectory to drift. It builds and tears down a `Denoiser` per call, which
    /// is free on CPU and wasteful on a GPU backend; for many forwards at one
    /// resolution, hold a `Denoiser` and call its `predict` instead.
    pub fn predict(
        self: *Session,
        gpa: std.mem.Allocator,
        v_out: []f32,
        latent: []const f32,
        lat_h: usize,
        lat_w: usize,
        sigma: f32,
        cond: Cond,
    ) !void {
        var d = try self.denoiser(gpa, cond, null, 1.0, lat_h, lat_w, &.{ sigma, 0 });
        defer d.deinit(gpa);
        try d.predict(gpa, v_out, latent, sigma, null);
    }

    /// Options for `generateClip`. A subset of `Options`: the knobs that do not
    /// apply to a clip (tiling modes, prompt weighting, CFG) are absent rather
    /// than accepted and ignored.
    pub const ClipOptions = struct {
        prompt: []const u8,
        /// The activation dials, as `Options` has them; null is `auto`.
        te_act: ?Act = null,
        dit_act: ?Act = null,
        vae_act: ?Act = null,
        width: usize = 1344,
        height: usize = 768,
        /// Pixel frames at 24 fps. SNAPS to the family's grid; read the result
        /// back from the returned clip rather than assuming this survived.
        length: usize = 124,
        steps: usize = 30,
        seed: u64 = 0,
        /// The VIDEO shift, which drives the sigma schedule. Null takes the
        /// family's own.
        shift: ?f32 = null,
        /// The AUDIO shift. Null takes the family's own.
        ///
        /// A separate knob because the reference has two independent parameters
        /// and only their RATIO sets the sampler's audio carry. Moving `shift`
        /// alone therefore rescales the audio stream as a side effect, which is
        /// how the same prompt renders silent at shift 12 and clipped at shift 1.
        shift_audio: ?f32 = null,
        /// Reference pictures, in REQUEST order: the `<Picture i>` ordinals count
        /// in the order they arrive.
        refs: []const RefImage = &.{},
        /// Pixel-area cap for the reference resize. 0 takes the reference's `max`
        /// policy (a 2048 px short edge); passing the render's own area is its
        /// `match` policy, which keeps a reference no more expensive than a frame.
        /// Reference tokens ride through EVERY sampling step.
        ref_area: usize = 0,
        /// Keyframes, anchored at a pixel frame of the target. `generateClip`
        /// resolves their indices against the SNAPPED frame count, not `length`.
        keyframes: []const KeyframeReq = &.{},
        /// Reference videos, after the images in the presentation.
        ref_videos: []const RefVideo = &.{},
        /// Standalone reference soundtracks, after the videos. A reference video's
        /// own soundtrack goes on the `RefVideo` instead.
        ref_audios: []const RefAudio = &.{},
        /// Continue a clip: hold the source's opening fixed and generate the rest.
        /// Not conditioning -- see `ContinueFrom`.
        continue_from: ?ContinueFrom = null,
        /// Seeded perturbation of the text conditioning (see `CondNoise`). H3 has no
        /// negative branch, so `neg_scale` is never read here.
        cond_noise: CondNoise = .{},
    };

    /// Whether a cfg render on the device runs its two forwards in lockstep
    /// (`cfg_lanes`): under `.auto`, when the pin plan streams more of the denoiser each
    /// forward than the second lane's `lane_bytes` and the window its largest `block` of
    /// weights needs (`weight_pin.lockstepRoom`), both of which come out of the pins. Never
    /// under `min`, which keeps no streaming window for the second lane to hit.
    fn cfgLockstep(self: *const Session, d: *Denoiser, lane_bytes: u64, block: u64) bool {
        const on = switch (self.cfg_lockstep) {
            .on => true,
            .off => false,
            .auto => switch (self.pinCache() orelse return false) {
                inline else => |b| !b.min_weights and cfg_lanes.worthIt(self.planned_stream, lane_bytes + weight_pin.lockstepRoom(b, block)),
            },
        };
        if (on) std.log.info("[diff-vram] cfg: cond and uncond run each block back to back: {d}MB of the denoiser streams per forward, the second lane takes {d}MB and its largest block {d}MB ({t})", .{
            self.planned_stream >> 20, lane_bytes >> 20, block >> 20, self.cfg_lockstep,
        });
        if (on) d.lane_block = block;
        return on;
    }

    /// Pin the denoiser for the sampling that follows. Called after the encode and
    /// before the first forward. Without it `pin_budget` stays 0, nothing pins, and
    /// the whole denoiser re-streams from the checkpoint mapping on EVERY step: a
    /// four-step clip whose weights are 21 GB read 61 GB off disk, and the page
    /// cache that churn builds is what takes the box down rather than anything in
    /// VRAM.
    ///
    /// Reads the effective budget off the backend rather than taking it as a
    /// parameter: a caller sets `budget_override` / `min_weights` there first, and
    /// those are the values that govern. `reclaim` is the coordinator's rung into
    /// the other model's VRAM, asked for the shortfall when the budget cannot hold
    /// the denoiser. Nothing allocates here, so no OOM ladder would ever reach that
    /// rung on its own, and a short budget meant streaming every step beside an
    /// idle peer that would have yielded for the asking.
    ///
    /// `width` x `height` finds the working set an earlier image at that size
    /// measured (`armReserve`); 0 x 0 for a forward whose working set is not recorded.
    pub fn armDenoiserResidency(self: *Session, reclaim: ?Reclaim, width: usize, height: usize) void {
        switch (self.pinCache() orelse return) {
            inline else => |b| self.armOn(b, reclaim, width, height),
        }
    }

    fn armOn(self: *Session, b: anytype, reclaim: ?Reclaim, width: usize, height: usize) void {
        // Two caps on the pin: the shared BUDGET (b.budget_override, 0 = no cap;
        // the GUI's plan for this image), and what is PHYSICALLY reachable right
        // now. The budget is blind to other processes on the card (desktop, a
        // running ComfyUI, ...); if we pin to it we OOM the moment physical VRAM
        // runs out, and pinned weights can't be evicted to recover. Physical room
        // = live free VRAM + our own unpinned weights (the text encoder), which
        // evict + re-stream as the DiT pins. The reserve keeps the live activation
        // scratch + a small margin on top.
        const measured = self.measuredWorkingSet(width, height);
        const pin_reserve = armReserve(b, measured);
        // Pinned bytes are denoiser bytes: the encoder and the VAE are left
        // UNPINNED by design (see pin_budget below). Clamped so a stray pin can
        // never make the requirement negative.
        const dit_bytes = self.denoiserPayloadLen();
        const dit_resident = @min(dit_bytes, b.pinnedWeightBytes());
        const dit_to_place = dit_bytes - dit_resident;
        var room = pinRoom(b);
        // `min` asks for no resident weights at all, and a pin is exactly the
        // thing eviction cannot undo, so it pins nothing however much room the
        // card has. Without this the DiT pins on a big card and `min` reports
        // the whole model resident.
        var budget = pinHeadroom(b, room);
        // What pinning the rest of the denoiser with the reserve under it takes.
        // Short of it, ask the peer for the difference and plan against what came
        // back; the next plan reads a raised override as this image's usage, so
        // the two agree.
        const want = dit_to_place + pin_reserve;
        if (!b.min_weights and budget < want) if (reclaim) |r| {
            const short = want - budget;
            const got = r.call(r.ctx, short);
            b.bindThread(); // the peer's rung binds its own context
            if (got > 0) {
                if (b.budget_override > 0) b.budget_override += got;
                room = pinRoom(b);
                budget = pinHeadroom(b, room);
                std.log.info("[diff-vram] {d}MB short of pinning the denoiser: the peer yielded {d}MB -> budget {d}MB", .{
                    short >> 20, got >> 20, budget >> 20,
                });
            }
        };
        // `pin_budget` is a TOTAL cap (`weight_pin.claim` tests `pinned_bytes + size >
        // pin_budget`) and `budget` is what pins may ADD, so the pins already held
        // go back on. Under a budget this is the budget less the reserve, the cap
        // `replanDenoiserPin` re-plans to once the reserve is measured.
        b.pin_budget = b.pinnedWeightBytes() + (budget -| pin_reserve);
        // Same reserve as a LIVE floor for first-touch pinning: `weight_pin.claim` keeps
        // this much VRAM free, so pinning never eats the room the (lazily
        // allocated, per-block) attention scratch + activation workspace need.
        // pin_budget above is blind to the working set not yet allocated at
        // pin time; the floor is the physical backstop that makes streaming
        // actually fit. It keeps the margin a budget drops: on the card a refusal
        // is an OOM, not a demotion.
        b.pin_floor = pin_reserve + (reserve_margin - weight_pin.pinMargin(b, reserve_margin));
        self.planned_stream = if (b.min_weights) dit_bytes else dit_bytes -| b.pin_budget;
        // `req` is what the caller ASKED for; `eff` is what physical room
        // allows and what actually governs. Printing only `req` next to a much
        // smaller `pin` reads as a bug ("16 GB budget, pinning 689 MB?") when
        // it is the `@min` above doing its job.
        std.log.info("[diff-vram] budget req={d}MB room={d}MB -> eff={d}MB · reserve={d}MB ({s}) pin={d}MB (free={d}MB + evictable={d}MB)", .{
            b.budget_override >> 20, room.total >> 20,                                        budget >> 20,
            pin_reserve >> 20,       if (measured != null) "measured" else "estimated", b.pin_budget >> 20,
            room.free >> 20,         room.evictable >> 20,
        });
        // Streaming by design (`min`) is not a squeeze. Anything else is, and it
        // is the one outcome worth shouting: a step that re-uploads part of the
        // denoiser is the slowdown nobody sees a cause for.
        if (!b.min_weights and b.pin_budget < dit_resident + dit_to_place)
            std.log.warn("[diff-vram] {d}MB of the {d}MB denoiser will stream every step (pin budget {d}MB, reserve {d}MB)  <-- SQUEEZED", .{
                (dit_resident + dit_to_place - b.pin_budget) >> 20, dit_bytes >> 20, b.pin_budget >> 20, pin_reserve >> 20,
            });

        // Proactively drop the transient text encoder when it can't stay
        // resident alongside the DiT's working set. It's evictable but nothing
        // forces it out until the DiT's own allocations reactively reclaim it
        // which happens DURING step 1, so step 1 pins little (streams around
        // the resident encoder) and runs slow; only once it's cleared do later
        // steps pin properly and speed up (the 11s->3s first-step cliff under a
        // resident LLM). Evicting up front lets step 1 pin from the start. The
        // encode (both CFG passes) is already done, so the encoder has no
        // further use THIS image; on a big card where it all fits we keep it
        // (the next queued image's encode reuses it).
        //
        // The test discounts the DiT already on the card: on a SUBSEQUENT image
        // the previous DiT is still pinned (evictUnpinned below deliberately
        // keeps it), which is *why* free VRAM is low, so counting the whole DiT
        // again double-counts it against a `free` that already excludes it.
        // Observed: dit=13477 + reserve=2560 > free=2628 "true" with the DiT
        // wholly resident, evicting an encoder that fit perfectly well.
        if (dit_to_place + pin_reserve > room.free) {
            // evictUnpinned (NOT evictWeights): keep a DiT pinned by a previous
            // queued image, drop only the (unpinned) encoder + any stray stream.
            const freed = b.evictUnpinned();
            // Says "unpinned weights", not "text encoder": on a subsequent
            // image the VAE is resident and unpinned too, so this drops that as
            // well (harmless, the decode is after sampling, by which point the
            // streaming DiT would have reclaimed it anyway).
            //
            // `free` is the figure that TRIGGERED the drop; print what free VRAM
            // is after it too, since that is what the pinning sees and the two
            // differ by exactly what was freed.
            if (freed > 0) std.log.info("[diff-vram] dropped {d}MB of unpinned weights (encoder, + VAE if resident) so step 1 pins from the start — DiT needs {d}MB of {d}MB ({d}MB already resident) + {d}MB reserve, free {d} -> {d}MB", .{
                freed >> 20,        dit_to_place >> 20, dit_bytes >> 20,
                dit_resident >> 20, pin_reserve >> 20,  room.free >> 20,
                b.freeMiB(),
            });
        }
    }

    /// After the second step the working set is measured and what step 2
    /// re-uploaded is known, and a budget sized before either existed can be
    /// short of keeping the whole denoiser cached: the physical pin floor refused
    /// the last first-touch pins once the activations took the reserve, and what
    /// it refused streams. Ask the peer once for the difference so the remaining
    /// steps run without re-uploads. The next image at this size plans with the
    /// measurement and needs no asking.
    fn topUpDenoiserResidency(self: *Session, reclaim: ?Reclaim, working_set: u64) void {
        switch (self.pinCache() orelse return) {
            inline else => |b| self.topUpOn(b, reclaim, working_set),
        }
    }

    fn topUpOn(self: *Session, b: anytype, reclaim: ?Reclaim, working_set: u64) void {
        if (b.min_weights or b.budget_override == 0) return;
        const r = reclaim orelse return;
        const want = self.denoiserPayloadLen() + working_set + reserve_margin;
        const streamed = self.streamedDenoiserBytes();
        const short = @max(want -| b.budget_override, if (streamed > 0) streamed + reserve_margin else 0);
        if (short == 0) return;
        const got = r.call(r.ctx, short);
        b.bindThread(); // the peer's rung binds its own context
        if (got == 0) return;
        b.budget_override += got;
        std.log.info("[diff-vram] after step 2: working set {d}MB, {d}MB re-uploaded in the step, {d}MB short of keeping the denoiser cached: the peer yielded {d}MB -> budget {d}MB", .{
            working_set >> 20, streamed >> 20, short >> 20, got >> 20, b.budget_override >> 20,
        });
    }

    /// Pin what the budget holds once the working set is measured, after the peer has
    /// had its chance to raise the budget; `armDenoiserResidency` could only guess it.
    /// `lockstep_block` lets the cap fall to leave a window a lockstep block's streamed
    /// weights fit in (`weight_pin.pinMeasured`).
    fn replanDenoiserPin(self: *Session, working_set: u64, lockstep_block: ?u64) void {
        switch (self.pinCache() orelse return) {
            inline else => |b| self.replanOn(b, working_set, lockstep_block),
        }
    }

    fn replanOn(self: *Session, b: anytype, working_set: u64, lockstep_block: ?u64) void {
        if (b.pinnedWeightBytes() >= self.denoiserPayloadLen()) return;
        const before = b.pin_budget;
        const pinned = b.pinnedWeightBytes();
        const cap = b.pinMeasured(working_set, reserve_margin, lockstep_block) orelse return;
        std.log.info("[diff-vram] after step 2: working set {d}MB, {d}MB re-uploaded in the step: pin cap {d} -> {d}MB, {d}MB of pins demoted", .{
            working_set >> 20, self.streamedDenoiserBytes() >> 20, before >> 20, cap >> 20, (pinned -| b.pinnedWeightBytes()) >> 20,
        });
    }

    /// The weight cache the denoiser pins into. Both backends' caches take the same
    /// fields and calls (`gpu/weight_pin.zig`), so the residency bodies above are
    /// written once over either.
    const PinCache = union(enum) {
        cuda: *cuda.Backend,
        vulkan: *gpu_mod.Context,

        /// Stop new weights pinning; what is pinned stays.
        fn stopPinning(pc: PinCache) void {
            switch (pc) {
                inline else => |b| b.pin_budget = 0,
            }
        }
    };

    fn pinCache(self: *const Session) ?PinCache {
        if (self.cu_be) |b| return .{ .cuda = b };
        if (self.gpu_ctx) |c| return .{ .vulkan = c };
        return null;
    }

    const PinRoom = struct { free: u64, evictable: u64, total: u64 };

    /// What pins may add: `room`, and under a budget no more than the budget less the
    /// pins it already holds. Without that subtraction a second image arms its pins
    /// on top of a budget the first image's pins already fill, and pays for it in
    /// demotions on its first step.
    fn pinHeadroom(b: anytype, room: PinRoom) u64 {
        if (b.min_weights) return 0;
        if (b.budget_override == 0) return room.total;
        return @min(b.budget_override -| b.pinnedWeightBytes(), room.total);
    }

    /// Room a pin can reach right now: live free VRAM plus our own evictable
    /// weights. Unknown free VRAM leaves only the evictable weights as provable
    /// room, which is a near-total loss of pinning: say so, a silent one reads
    /// as a mysterious slowdown on every image.
    fn pinRoom(b: anytype) PinRoom {
        const free_now = if (b.memGetInfo()) |mi| mi.free else blk: {
            std.log.warn("[vram] free VRAM unknown: pinning only what our own evictable weights cover", .{});
            break :blk 0;
        };
        const evictable = b.evictableWeightBytes();
        return .{ .free = free_now, .evictable = evictable, .total = free_now + evictable };
    }

    /// One clip, rerun one dtype wider on a non-finite output exactly as `generate` is.
    pub fn generateClip(self: *Session, gpa: std.mem.Allocator, o: ClipOptions, progress: ?*std.Io.Writer) !Clip {
        self.setDials(o.te_act, o.dit_act, o.vae_act);
        while (true) {
            return self.generateClipOnce(gpa, o, progress) catch |err| {
                if (err != error.NonFiniteActivation) return err;
                const f = self.last_failure.?;
                const wider = self.widen(f.component, f.act) orelse {
                    try note(progress, "{f}\n", .{f});
                    if (progress) |w| w.flush() catch {};
                    return err;
                };
                try note(progress, "{f}; rerunning the clip with the {s} at {t}\n", .{ f, f.component.label(), wider });
                continue;
            };
        }
    }

    fn generateClipOnce(self: *Session, gpa: std.mem.Allocator, o: ClipOptions, progress: ?*std.Io.Writer) !Clip {
        if (self.family() != .minimax_h3) return error.FamilyIsNotVideo;
        const shifts = self.clipShifts(o);

        // Same weight residency the still-image path uses, for the same reason: a
        // clip runs the text encoder once and the denoiser once per step, so the
        // encoder must stay evictable and the denoiser must PIN, or every step
        // re-uploads it from the mapping. CUDA's current context is per-thread, so
        // bind before anything reads free VRAM.
        if (self.cu_be) |b| b.bindThread();
        if (self.pinCache()) |pc| pc.stopPinning();

        const shape = try self.latentShape(o.width, o.height, o.length);
        var cond = try self.encode(gpa, o.prompt, .{
            .h3_ref_images = o.refs,
            .h3_ref_area = o.ref_area,
            .h3_keyframes = o.keyframes,
            // A keyframe shares the TARGET's grid, so it resizes to the latent
            // canvas the shape actually settled on, not to `o.width/height` --
            // those snap.
            .h3_canvas_h = shape.h * self.spatialDownscale(),
            .h3_canvas_w = shape.w * self.spatialDownscale(),
            .h3_ref_videos = o.ref_videos,
            .h3_ref_audios = o.ref_audios,
            // Against the SNAPPED count: a reference video is cropped to the
            // target clip's real length, not the requested one.
            .h3_target_frames = self.pixelFrames(shape),
            .cond_noise = o.cond_noise,
            .render_seed = o.seed,
        });
        defer cond.deinit(gpa);
        // The encode is done, so its attention/conv scratch and its weights have no
        // further use this clip, and what follows is an activation workspace sized
        // by the packed sequence: 17 GB at 15 seconds of 768x1152, against 1.8 GB
        // free if this is skipped. The still-image path gets away without it
        // because an image's workspace is a tenth the size; a clip cannot.
        if (self.cu_be) |b| {
            b.freeAttnScratch();
            b.freeConvScratch();
            _ = b.evictUnpinned();
        }

        const sigmas = try self.schedule(gpa, o.steps, shifts.video);
        defer gpa.free(sigmas);

        // A continuation is prepared BEFORE the denoiser, because its masks change
        // the layout's timestep labels and the denoiser reads them per step.
        var cont: ?Continuation = null;
        defer if (cont) |*c| c.deinit(gpa);
        if (o.continue_from) |cf| {
            cont = try self.h3EncodeContinuation(gpa, &self.models.minimax_h3, cf, shape, shifts);
            try note(progress, "continuing from {d} frames ({d}/{d} video latent frames, {d}/{d} audio)\n", .{
                cont.?.frames, cont.?.latent_t, shape.t, cont.?.audio_t, shape.audio.?.t,
            });
        }

        // Scoped, so the denoiser's workspace and its device weights are gone
        // before the VAE decode below: at 15 seconds that workspace is ~9 GB at
        // 512x768 and 20.7 GB at 768x1152, and holding it across the decode made
        // the VAE re-stream per temporal window (measured: decode 63s -> 197s,
        // 272 GB of reads). Nothing after sampling reads the denoiser.
        // The sampler's latent starts as pure noise. Its audio half lives in the
        // carried space from here until `processLatentOut` below. Declared outside
        // the sampling scope because the decode reads it after the denoiser is gone.
        const x = try gpa.alloc(f32, shape.elems());
        defer gpa.free(x);
        sampler.fillNoiseFrom(x, o.seed, self.compat.noise_src);

        // The initial noise is kept when continuing: a preserved row rides the
        // straight line `sigma * noise + (1 - sigma) * ref`, which is where the
        // reference's `scale_latent_inpaint` (flow noise-scaling) puts it, and that
        // needs the ORIGINAL draw at every step rather than the current `x`.
        var noise0: []f32 = &.{};
        defer if (noise0.len > 0) gpa.free(noise0);
        if (cont != null) noise0 = try gpa.dupe(f32, x);

        {
            const v = try gpa.alloc(f32, shape.elems());
            defer gpa.free(v);

            var den = try self.clipDenoiser(gpa, cond, shape, shifts);
            defer den.deinit(gpa);
            // AFTER the denoiser, not after the encode as the still-image path does,
            // because a clip's activation workspace is sized by the packed sequence and
            // dwarfs an image's. Arming here lets it be allocated while everything is
            // still evictable, and leaves `free` already net of it, so the pin shrinks
            // as the clip lengthens and a long one streams instead of failing on a pin
            // that eviction cannot undo.
            self.armDenoiserResidency(null, 0, 0);
            self.resetWorkingSetPeak();
            if (cont) |c| {
                den.video_mask = c.video_mask;
                den.audio_mask = c.audio_mask;
            }

            const n_steps = sigmas.len - 1;
            // Per-step and total sampling time, reported rather than inferred. A whole
            // render's wall clock here is dominated by paging in a 21 GB checkpoint,
            // and that floor moves by 3x between runs, so differencing two wall times
            // measures the page cache and not the change under test.
            const samp_start = std.Io.Clock.real.now(self.io);
            var step_start = samp_start;
            // Per-step scratch. The forward allocates and frees a few [seq][hidden]
            // f32 buffers every step: 2.8 GB a step at 15 seconds of 512x768. The
            // process arena never hands those back (28.7 GB peak by the end) and a
            // general allocator pays mmap/munmap for each (+14% sampling), so reset
            // an arena instead -- bounded at one step's peak, no syscall churn.
            var step_scratch = std.heap.ArenaAllocator.init(gpa);
            defer step_scratch.deinit();

            for (0..n_steps) |i| {
                // Preserved rows are placed ANALYTICALLY at this sigma rather than
                // stepped. The reference sets the velocity instead (`v = noise - ref`,
                // independent of sigma, which is the same straight line); placing `x`
                // reaches the same trajectory without having to express it in the
                // sampler's carried audio space, where the velocity picks up the
                // carry's own sigma dependence.
                if (cont) |c| placePreserved(x, noise0, c.ref, shape, c, sigmas[i]);
                _ = step_scratch.reset(.retain_capacity);
                den.predict(step_scratch.allocator(), v, x, sigmas[i]) catch |err| {
                    if (err == error.NonFiniteActivation) self.last_failure = .{ .component = .denoiser, .act = self.actFor(.denoiser), .step = i };
                    return err;
                };
                try self.checkFinite(.denoiser, v, i);
                if (i == 1) self.replanDenoiserPin(self.workingSetPeak(), den.lockstepBlock());
                // Euler for flow matching: the trajectory derivative IS the velocity.
                const dt = sigmas[i + 1] - sigmas[i];
                for (x, v) |*xi, vi| xi.* += dt * vi;
                const now = std.Io.Clock.real.now(self.io);
                try note(progress, "step {d}/{d} (sigma {d:.4}) {d:.2}s\n", .{
                    i + 1,                                                                   n_steps, sigmas[i],
                    @as(f64, @floatFromInt(now.nanoseconds - step_start.nanoseconds)) / 1e9,
                });
                step_start = now;
            }
            try note(progress, "sampled {d} steps in {d:.1}s\n", .{
                n_steps,
                @as(f64, @floatFromInt(std.Io.Clock.real.now(self.io).nanoseconds - samp_start.nanoseconds)) / 1e9,
            });

            // ...and once more at the final sigma, because the last Euler step moved
            // the preserved rows off their line and nothing re-places them after it.
            if (cont) |c| placePreserved(x, noise0, c.ref, shape, c, sigmas[n_steps]);
        }

        // The trunk is done with the card. Its pins are exactly what the decode
        // cannot evict, so drop them rather than leaving the VAE to stream around
        // a model that will not be read again.
        if (self.pinCache()) |pc| pc.stopPinning();
        if (self.cu_be) |b| {
            b.freeAttnScratch();
            b.evictWeights();
        }
        if (self.gpu_ctx) |c| c.evictWeights();

        self.processLatentOut(x, shape, shifts);
        return self.decodeClip(gpa, x, shape, progress);
    }

    /// Place the preserved rows of a continuation on their flow trajectory at
    /// `sigma`: `x = sigma * noise + (1 - sigma) * ref`.
    ///
    /// Both halves are planar and the preserved part is a temporal PREFIX of each
    /// channel, not a prefix of the buffer, so this walks channels rather than
    /// masking elementwise.
    pub fn placePreserved(
        x: []f32,
        noise: []const f32,
        ref: []const f32,
        shape: LatentShape,
        cont: Continuation,
        sigma: f32,
    ) void {
        const hw = shape.h * shape.w;
        const blend = struct {
            fn go(dst: []f32, nz: []const f32, rf: []const f32, s: f32) void {
                const one_minus = 1.0 - s;
                for (dst, nz, rf) |*d, n, r| d.* = s * n + one_minus * r;
            }
        }.go;

        for (0..minimax_h3.latent_channels) |c| {
            const off = c * shape.t * hw;
            const n = cont.latent_t * hw;
            blend(x[off..][0..n], noise[off..][0..n], ref[off..][0..n], sigma);
        }
        if (cont.audio_t == 0) return;
        const audio = shape.audio.?;
        const base = shape.audioOffset();
        for (0..minimax_h3.audio_latent_channels) |c| {
            for (0..minimax_h3.audio_channels) |s| {
                const off = base + (c * minimax_h3.audio_channels + s) * audio.t;
                blend(x[off..][0..cont.audio_t], noise[off..][0..cont.audio_t], ref[off..][0..cont.audio_t], sigma);
            }
        }
    }

    /// Put a latent INTO the sampler's carried space, in place: the mirror of
    /// `processLatentOut` and of ComfyUI's `process_latent_in`. Needed by anything
    /// that hands the sampler a latent it did not draw itself.
    pub fn processLatentIn(self: *const Session, latent: []f32, shape: LatentShape, shifts: minimax_h3.Shifts) void {
        const scale = self.audioScale(shifts);
        if (scale == 1.0) return;
        for (latent[shape.audioOffset()..]) |*a| a.* *= scale;
    }

    /// Undo the sampler's audio carry, in place: the pack's audio half is scaled
    /// onto the video schedule while sampling and has to come back before the
    /// audio VAE sees it. The mirror of ComfyUI's `process_latent_out`.
    pub fn processLatentOut(self: *const Session, latent: []f32, shape: LatentShape, shifts: minimax_h3.Shifts) void {
        const scale = self.audioScale(shifts);
        if (scale == 1.0) return;
        const inv = 1.0 / scale;
        for (latent[shape.audioOffset()..]) |*a| a.* *= inv;
    }

    /// The scale the sampler carries H3's audio stream at, `shift_video /
    /// shift_audio`.
    ///
    /// Carrying the audio latent scaled onto the video schedule makes the pack an
    /// ordinary single-schedule flow latent, which is what lets a stock sampler
    /// step it. `ClipDenoiser.predict` undoes the scale before the network sees
    /// it and converts the velocity back afterwards.
    pub fn audioScale(self: *const Session, shifts: minimax_h3.Shifts) f32 {
        if (self.family() != .minimax_h3) return 1.0;
        return shifts.carryScale();
    }

    /// The shift pair a `ClipOptions` selects, each field falling back to the
    /// family's own default.
    ///
    /// One place, so the schedule, the timestep labels, the per-step carry and
    /// the final unscale cannot end up reading different pairs.
    pub fn clipShifts(self: *const Session, o: ClipOptions) minimax_h3.Shifts {
        return .{
            .video = o.shift orelse defaultShift(self.family()),
            .audio = o.shift_audio orelse minimax_h3.shift_audio,
        };
    }

    /// Per-render state for a video family: the packed layout, the trunk
    /// workspace, and the refined text. All three depend only on the shape and
    /// the prompt, so they are built once per render rather than per step.
    ///
    /// The still-image `Denoiser` cannot serve here: its latent is one stream and
    /// its per-backend sessions are bound to `(lat_h, lat_w)`.
    pub const ClipDenoiser = struct {
        sess: *Session,
        shape: LatentShape,
        layout: minimax_h3.PackedLayout,
        /// The host trunk's scratch. Allocated only when the trunk actually runs
        /// on the host: at the default render it is over 4 GB, which is not
        /// something to reserve for a device path that never touches it.
        ws: ?minimax_h3.Workspace = null,
        /// The CUDA trunk, when this checkpoint and backend support it.
        cu: ?minimax_h3_cuda.Session = null,
        cu_ws: ?minimax_h3_cuda.Workspace = null,
        /// The Vulkan trunk, same condition on the other backend.
        vk: ?minimax_h3_gpu.Session = null,
        vk_ws: ?minimax_h3_gpu.Workspace = null,
        /// `[text_len][hidden]`, through `condition_proj` and the token refiner.
        text: []f32,
        /// Patchified reference condition rows, BORROWED from the conditioning
        /// (which must outlive this denoiser, as the doc on `Denoiser` says of
        /// every conditioning). Re-injected every step and never denoised.
        cond_video: []const f32 = &.{},
        /// The audio half of the same thing, empty when no reference carries a
        /// soundtrack.
        cond_audio: []const f32 = &.{},
        /// Denoise masks for the two target segments, 1 = generate. BORROWED, like
        /// the condition rows, and reduced once per render rather than per step.
        video_mask: []const f32 = &.{},
        audio_mask: []const f32 = &.{},
        /// Both stream shifts. The video one drives the sigma schedule; the pair
        /// sets the audio carry.
        shifts: minimax_h3.Shifts,

        pub fn deinit(self: *ClipDenoiser, gpa: std.mem.Allocator) void {
            if (self.sess.cu_be) |b| {
                if (self.cu_ws) |*w| w.deinit(b);
                if (self.cu) |*c| c.deinit(b);
            }
            if (self.sess.gpu_ctx) |gc| {
                if (self.vk_ws) |*w| w.deinit(gc);
                if (self.vk) |*c| c.deinit(gc);
            }
            // `.{}` until `refineText` runs, so an early failure frees nothing.
            if (self.text.len > 0) gpa.free(self.text);
            if (self.ws) |*w| w.deinit(gpa);
            self.layout.deinit();
            self.* = undefined;
        }

        /// Whether the trunk runs on the device for this render.
        pub fn onDevice(self: *const ClipDenoiser) bool {
            return self.cu != null or self.vk != null;
        }

        /// Whether the step's forwards run in lockstep (`Denoiser.lockstep`): never, a
        /// clip step is one forward.
        pub fn lockstep(_: *const ClipDenoiser) bool {
            return false;
        }

        pub fn lockstepBlock(_: *const ClipDenoiser) ?u64 {
            return null;
        }

        /// One denoiser step over the packed latent.
        ///
        /// `latent` and `v_out` are both the flat pack (visual then audio), and
        /// the audio half of BOTH is in the sampler's carried space: scaled onto
        /// the video schedule. The conversion in and out of the network's own
        /// space happens here, so a sampler never has to know about it.
        pub fn predict(self: *ClipDenoiser, gpa: std.mem.Allocator, v_out: []f32, latent: []const f32, sigma: f32) !void {
            const sh = self.shape;
            std.debug.assert(latent.len == sh.elems() and v_out.len == sh.elems());
            const m = &self.sess.models.minimax_h3;
            const n_v = sh.audioOffset();
            const n_a = sh.audioElems();

            // The reference clamps the video sigma before dividing by it.
            const sigma_v = @max(sigma, 1e-6);
            const sigma_a = self.shifts.audioSigma(sigma_v);
            const carry = sigma_a / sigma_v;
            const scale = self.sess.audioScale(self.shifts);

            // Undo the carry: the network only ever sees a stream's own latent.
            const audio_in = try gpa.alloc(f32, n_a);
            defer gpa.free(audio_in);
            for (audio_in, latent[n_v..]) |*o, x| o.* = x * carry;

            const in: minimax_h3.Inputs = .{
                .video = latent[0..n_v],
                .audio = audio_in,
                .text = self.text,
                .sigma = sigma_v,
                .shifts = self.shifts,
                // Condition rows go in every step: they are pinned at the cond
                // timestep rather than denoised.
                .cond_video = self.cond_video,
                .cond_audio = self.cond_audio,
                .video_mask = self.video_mask,
                .audio_mask = self.audio_mask,
            };
            if (self.cu) |*cu| {
                try minimax_h3_cuda.forward(
                    &m.dit,
                    self.sess.cu_be.?,
                    cu,
                    &self.cu_ws.?,
                    self.sess.io,
                    gpa,
                    &self.layout,
                    v_out[0..n_v],
                    v_out[n_v..],
                    in,
                    null,
                );
            } else if (self.vk) |*vk| {
                try minimax_h3_gpu.forward(
                    &m.dit,
                    self.sess.gpu_ctx.?,
                    vk,
                    &self.vk_ws.?,
                    self.sess.io,
                    gpa,
                    &self.layout,
                    v_out[0..n_v],
                    v_out[n_v..],
                    in,
                    null,
                );
            } else {
                try minimax_h3.forward(&m.dit, self.sess.io, gpa, &self.ws.?, &self.layout, v_out[0..n_v], v_out[n_v..], in);
            }

            // ...and convert the audio velocity back to the carried variable.
            // The first term is proportional to the LATENT, not to a velocity:
            // it is the chain rule for a variable whose scale moves with sigma.
            const dk = 1.0 + (scale - 1.0) * sigma_a;
            for (v_out[n_v..], latent[n_v..]) |*v, x| {
                v.* = (1.0 - scale) * (x * carry) + dk * v.*;
            }
        }
    };

    /// Build the per-render state for a clip.
    pub fn clipDenoiser(self: *Session, gpa: std.mem.Allocator, cond: Cond, shape: LatentShape, shifts: minimax_h3.Shifts) !ClipDenoiser {
        if (self.family() != .minimax_h3) return error.FamilyIsNotVideo;
        // A clip caches its text rows and device sessions without the rebuild
        // `Denoiser.syncLora` does, so a scheduled file would apply its step-0
        // strength to the whole clip.
        if (self.lora) |*st| for (st.files.items) |f| if (f.schedule != .always) {
            std.log.err("lora: {s} has a step schedule, which a video clip does not apply yet", .{f.path});
            return error.LoraScheduleUnsupported;
        };
        lin_cuda.dual_lin.trunk_int8 = self.intGemmFor(.denoiser);
        lin_cuda.dual_lin.trunk_fp8 = self.fp8_gemm;
        lin_cuda.dual_lin.trunk_fp4 = self.fp4_gemm;
        const m = &self.models.minimax_h3;
        const audio = shape.audio orelse return error.FamilyIsNotVideo;

        // The DiT folds 2x2 latent cells into one token, so the grid it packs is
        // the latent rounded UP to that patch.
        var layout = try minimax_h3.PackedLayout.build(gpa, .{
            .text_len = cond.seq,
            .latent_t = shape.t,
            .latent_h = (shape.h + 1) / 2 * 2,
            .latent_w = (shape.w + 1) / 2 * 2,
            .audio_t = audio.t,
            // The references and the text region's VIDEO-tagged spans both come
            // from `encode`, the only thing that processed the pictures.
        }, if (cond.h3) |r| r.keyframes else &.{}, if (cond.h3) |r| r.refs else &.{}, if (cond.h3) |r| r.tag_spans else &.{});
        errdefer layout.deinit();

        var d: ClipDenoiser = .{
            .sess = self,
            .shape = shape,
            .layout = layout,
            .text = &.{},
            .cond_video = if (cond.h3) |r| r.cond_video else &.{},
            .cond_audio = if (cond.h3) |r| r.cond_audio else &.{},
            .shifts = shifts,
        };
        errdefer d.deinit(gpa);

        // Device first: the host trunk's workspace is over 4 GB at the default
        // render, so only allocate it when the trunk really runs there.
        if (self.cu_be) |b| {
            if (minimax_h3_cuda.supported(&m.dit)) {
                self.setMemTag(.dit);
                d.cu = try minimax_h3_cuda.Session.init(b, gpa, &m.dit, &layout);
                d.cu_ws = try minimax_h3_cuda.Workspace.init(b, &m.dit, layout.seq_len, self.actFor(.denoiser));
            } else {
                std.log.warn("MiniMax H3: this checkpoint's trunk weights have no CUDA path " ++
                    "(int8 convrot only); the trunk runs on the CPU. Expect CPU sampling speed.", .{});
            }
        }
        if (d.cu == null) {
            if (self.gpu_ctx) |gc| {
                if (minimax_h3_gpu.supported(gc, &m.dit)) {
                    self.setMemTag(.dit);
                    d.vk = try minimax_h3_gpu.Session.init(gc, gpa, &m.dit, &layout);
                    d.vk_ws = try minimax_h3_gpu.Workspace.init(gc, &m.dit, layout.seq_len, self.actFor(.denoiser));
                } else {
                    std.log.warn("MiniMax H3: this checkpoint's trunk weights have no Vulkan path " ++
                        "(int8 convrot only); the trunk runs on the CPU. Expect CPU sampling speed.", .{});
                }
            }
        }
        if (d.cu == null and d.vk == null) d.ws = try minimax_h3.Workspace.init(gpa, m.dit.cfg, &layout);

        // `condition_proj` + the token refiner, once per render rather than per
        // step: the reference does the same in `extra_conds`.
        d.text = try gpa.alloc(f32, cond.seq * m.dit.cfg.hidden);
        try minimax_h3.refineText(&m.dit, self.io, gpa, d.text, cond.data, cond.seq);
        return d;
    }

    /// The video VAE's device window decode, as a `minimax_h3_vae.Volume`.
    ///
    /// Its session and scratch are per WINDOW SHAPE, and the chunking decodes
    /// every window at one shape, so both are built once per clip.
    /// The Vulkan twin of `DeviceVolume`, same per-window-shape lifetime and the
    /// same short-window fallback.
    const VkVolume = struct {
        gc: *gpu_mod.Context,
        dec: *const minimax_h3_vae.VideoDecoder,
        sess: minimax_h3_vae_gpu.Session,
        ws: minimax_h3_vae_gpu.Workspace,

        /// `tiles` is how many tiles of this shape a decode has, to batch into a pass.
        fn init(gc: *gpu_mod.Context, gpa: std.mem.Allocator, dec: *const minimax_h3_vae.VideoDecoder, t: usize, h: usize, w: usize, act: Act, tiles: usize) !VkVolume {
            const seq = t * h * w + dec.cfg.n_register + 1;
            const windows = minimax_h3_vae.windowsFitting(dec.cfg, seq, act.bytes(), tiles);
            var sess = try minimax_h3_vae_gpu.Session.init(gc, gpa, dec, t, h, w, windows);
            errdefer sess.deinit(gc);
            const ws = try minimax_h3_vae_gpu.Workspace.init(gc, gpa, dec, sess.seq, sess.grid, act, windows);
            return .{ .gc = gc, .dec = dec, .sess = sess, .ws = ws };
        }

        fn deinit(self: *VkVolume) void {
            self.ws.deinit(self.gc);
            self.sess.deinit(self.gc);
        }

        fn volume(self: *VkVolume) minimax_h3_vae.Volume {
            return .{ .ctx = self, .call = call, .many = many, .batch = self.sess.windows };
        }

        fn many(ctx: *anyopaque, io: std.Io, gpa: std.mem.Allocator, outs: []const []f32, zs: []const []f32, t: usize, h: usize, w: usize) anyerror!void {
            const self: *VkVolume = @ptrCast(@alignCast(ctx));
            if (t * h * w + self.dec.cfg.n_register + 1 != self.sess.seq) {
                for (outs, zs) |o, z| try call(ctx, io, gpa, o, z, t, h, w);
                return;
            }
            try minimax_h3_vae_gpu.decodeVolumes(self.dec, self.gc, &self.sess, &self.ws, io, gpa, outs, zs, t, h, w);
            for (outs) |o| if (!precision.allFinite(o)) return error.GpuDecodeNonFinite;
        }

        fn call(ctx: *anyopaque, io: std.Io, gpa: std.mem.Allocator, out: []f32, z: []const f32, t: usize, h: usize, w: usize) anyerror!void {
            const self: *VkVolume = @ptrCast(@alignCast(ctx));
            if (t * h * w + self.dec.cfg.n_register + 1 != self.sess.seq) {
                return minimax_h3_vae.decodeVolume(self.dec, io, gpa, out, z, t, h, w);
            }
            try minimax_h3_vae_gpu.decodeVolume(self.dec, self.gc, &self.sess, &self.ws, io, gpa, out, z, t, h, w);
            if (!precision.allFinite(out)) return error.GpuDecodeNonFinite;
        }
    };

    const DeviceVolume = struct {
        be: *cuda.Backend,
        dec: *const minimax_h3_vae.VideoDecoder,
        sess: minimax_h3_vae_cuda.Session,
        ws: minimax_h3_vae_cuda.Workspace,

        /// `tiles` is how many tiles of this shape a decode has, to batch into a pass.
        fn init(be: *cuda.Backend, gpa: std.mem.Allocator, dec: *const minimax_h3_vae.VideoDecoder, t: usize, h: usize, w: usize, act: Act, tiles: usize) !DeviceVolume {
            const seq = t * h * w + dec.cfg.n_register + 1;
            const windows = minimax_h3_vae.windowsFitting(dec.cfg, seq, act.bytes(), tiles);
            var sess = try minimax_h3_vae_cuda.Session.init(be, gpa, dec, t, h, w, windows);
            errdefer sess.deinit(be);
            const ws = try minimax_h3_vae_cuda.Workspace.init(be, dec, sess.seq, sess.grid, act, windows);
            return .{ .be = be, .dec = dec, .sess = sess, .ws = ws };
        }

        fn deinit(self: *DeviceVolume) void {
            self.ws.deinit(self.be);
            self.sess.deinit(self.be);
        }

        fn volume(self: *DeviceVolume) minimax_h3_vae.Volume {
            return .{ .ctx = self, .call = call, .many = many, .batch = self.sess.windows };
        }

        fn many(ctx: *anyopaque, io: std.Io, gpa: std.mem.Allocator, outs: []const []f32, zs: []const []f32, t: usize, h: usize, w: usize) anyerror!void {
            const self: *DeviceVolume = @ptrCast(@alignCast(ctx));
            if (t * h * w + self.dec.cfg.n_register + 1 != self.sess.seq) {
                for (outs, zs) |o, z| try call(ctx, io, gpa, o, z, t, h, w);
                return;
            }
            try minimax_h3_vae_cuda.decodeVolumes(self.dec, self.be, &self.sess, &self.ws, io, gpa, outs, zs, t, h, w);
            for (outs) |o| if (!precision.allFinite(o)) return error.GpuDecodeNonFinite;
        }

        fn call(ctx: *anyopaque, io: std.Io, gpa: std.mem.Allocator, out: []f32, z: []const f32, t: usize, h: usize, w: usize) anyerror!void {
            const self: *DeviceVolume = @ptrCast(@alignCast(ctx));
            // The last window can be SHORTER than the session's shape, and the
            // rope table is sized for that shape. Fall back rather than index a
            // table built for a different grid.
            if (t * h * w + self.dec.cfg.n_register + 1 != self.sess.seq) {
                return minimax_h3_vae.decodeVolume(self.dec, io, gpa, out, z, t, h, w);
            }
            try minimax_h3_vae_cuda.decodeVolume(self.dec, self.be, &self.sess, &self.ws, io, gpa, out, z, t, h, w);
            if (!precision.allFinite(out)) return error.GpuDecodeNonFinite;
        }
    };

    /// Decode a packed two-stream latent to a clip: frames plus the soundtrack
    /// the same run produced.
    ///
    /// The `decode` sibling for the still-image families returns an `Image`; a
    /// video family cannot, because its result has a second modality and a frame
    /// rate. Both decoders run here, so a caller gets one coherent result rather
    /// than having to pair them itself.
    ///
    /// `latent` is the flat pack: the visual stream followed by the audio one,
    /// split at `shape.audioOffset()`. It is NOT modified.
    /// A reference picture, as a caller hands it in: planar `[3][h][w]` f32 in
    /// [0, 1]. The CLI decodes a PNG into this; the GUI would hand over a frame.
    pub const RefImage = struct {
        rgb: []const f32,
        width: usize,
        height: usize,
    };

    /// A reference SOUNDTRACK, as a caller hands it in: interleaved f32 in
    /// [-1, 1] at whatever rate the file had. The pipeline resamples to the audio
    /// VAE's 32 kHz, because the resampling FILTER is part of the reference
    /// implementation and not something a caller should have to reproduce.
    pub const RefAudio = struct {
        /// `[frames][channels]`, interleaved.
        samples: []const f32,
        channels: usize,
        sample_rate: u32,
    };

    /// A reference VIDEO: frames at 24 fps, planar `[3][h][w]` each, all the same
    /// size.
    pub const RefVideo = struct {
        /// One entry per frame, in order.
        frames: []const RefImage,
        /// The video's own soundtrack. A reference video WITH audio is one block
        /// carrying both streams; the node spells that as a separate kind
        /// ("video_audio") but the layout treats it as a video whose `audio_t` is
        /// nonzero.
        soundtrack: ?RefAudio = null,
    };

    /// A clip to CONTINUE from: hold its opening fixed and generate the rest.
    ///
    /// Unlike a reference, this is not conditioning: the source's latent goes into
    /// the sampler's own buffer and the preserved rows are held on their exact flow
    /// trajectory at every step, while a denoise mask tells the trunk those rows are
    /// already clean. A reference sits outside the timeline; this IS the timeline's
    /// first frames.
    pub const ContinueFrom = struct {
        /// Source frames in order, any size: they are resized to the target canvas.
        frames: []const RefImage,
        /// The source's soundtrack. Without it the audio restarts from noise while
        /// the video continues, which is audible.
        audio: ?RefAudio = null,
        /// PIXEL frames held fixed from the start. Snapped DOWN to a legal clip
        /// length, because the VAE's temporal chunking only lands on that grid; the
        /// snapped count is what actually gets preserved and is reported.
        preserve_frames: usize,
    };

    /// A continuation, prepared: the sampler's own reference latent plus the two
    /// denoise masks that tell the trunk which rows it is.
    pub const Continuation = struct {
        /// The packed latent (visual then audio) with the preserved rows filled in
        /// and the rest zero, already in the sampler's CARRIED space so it can be
        /// blended into `x` directly.
        ref: []f32,
        /// Per-2x2-patch-row values for the video target segment, 0 = preserve.
        video_mask: []f32,
        /// Per-row values for the audio target segment, empty when the source had
        /// no soundtrack.
        audio_mask: []f32,
        /// What was actually preserved, after snapping.
        frames: usize,
        latent_t: usize,
        audio_t: usize,

        pub fn deinit(self: *Continuation, gpa: std.mem.Allocator) void {
            gpa.free(self.ref);
            gpa.free(self.video_mask);
            if (self.audio_mask.len > 0) gpa.free(self.audio_mask);
            self.* = undefined;
        }
    };

    /// A reference soundtrack, encoded: the DiT's `ref_audio` condition rows.
    ///
    /// Audio never reaches the vision tower, so unlike a picture this has only one
    /// half. The prompt gets an `<Audio j>` LABEL and no block.
    pub const EncodedAudio = struct {
        /// `[2 * audio_t][audio_latent_channels]`, channel-major (see
        /// `minimax_h3.packAudio`).
        rows: []f32,
        audio_t: usize,

        pub fn deinit(self: *EncodedAudio, gpa: std.mem.Allocator) void {
            gpa.free(self.rows);
            self.* = undefined;
        }
    };

    /// A reference video, encoded. Several vision blocks (one per temporal pair at
    /// 2 fps) against ONE set of condition rows spanning several latent frames.
    pub const EncodedVideo = struct {
        /// `blocks.len` tower outputs, each `[tokens][enc_hidden]`.
        merged: [][]f32,
        /// `[block][deepstack_index]`, each `[tokens][enc_hidden]`.
        deepstack: [][][]f32,
        grid_h: usize,
        grid_w: usize,
        /// Midpoint seconds per block, for the `<T.T seconds>` labels.
        timestamps: []f32,
        cond_rows: []f32,
        latent_t: usize,
        lat_h: usize,
        lat_w: usize,
        /// The soundtrack's rows, empty when the reference video is silent. They
        /// pack immediately BEFORE the video's own rows and share its cursor
        /// origin, which is why they belong to the same encoded block.
        audio: ?EncodedAudio = null,

        pub fn deinit(self: *EncodedVideo, gpa: std.mem.Allocator) void {
            for (self.merged) |m| gpa.free(m);
            gpa.free(self.merged);
            for (self.deepstack) |per_block| {
                for (per_block) |d| gpa.free(d);
                gpa.free(per_block);
            }
            gpa.free(self.deepstack);
            gpa.free(self.timestamps);
            gpa.free(self.cond_rows);
            if (self.audio) |*au| au.deinit(gpa);
            self.* = undefined;
        }
    };

    /// A keyframe request: a picture anchored at a PIXEL FRAME of the target
    /// video, as opposed to a reference, which sits outside the timeline.
    ///
    /// Three things differ from a reference and all three come from the node:
    /// a keyframe is resized to the GENERATION's canvas (so it shares the
    /// target's latent grid) rather than to a grid of its own; the FIRST frame is
    /// a plain stretch while a LAST frame is an aspect-preserving cover crop (the
    /// node calls them "geometry anchor" and "follower"); and it carries a frame
    /// index, which is what places it on the shared timeline.
    pub const KeyframeReq = struct {
        img: RefImage,
        frame_index: usize,
        /// True for a last/interior frame, false for the first.
        cover_crop: bool,
    };

    /// Everything the model needs from one reference picture, produced together.
    ///
    /// The two halves go to different places -- the tower's features into the LLM's
    /// token stream, the VAE latent into the DiT's condition rows -- and they have
    /// to describe the SAME resized image or the prompt refers to one picture while
    /// the trunk conditions on another. Producing both here is what keeps the two
    /// resize policies from drifting apart.
    pub const EncodedRef = struct {
        /// `[tokens][enc_hidden]`, the tower's merged output.
        merged: []f32,
        /// One per deepstack index, each `[tokens][enc_hidden]`.
        deepstack: [][]f32,
        /// PRE-merge patch grid, which the presentation and mrope both need.
        grid_h: usize,
        grid_w: usize,
        /// Patchified condition rows, `[(lat_h/2)*(lat_w/2)][videoPatchDim]`.
        cond_rows: []f32,
        lat_h: usize,
        lat_w: usize,

        pub fn deinit(self: *EncodedRef, gpa: std.mem.Allocator) void {
            gpa.free(self.merged);
            for (self.deepstack) |d| gpa.free(d);
            gpa.free(self.deepstack);
            gpa.free(self.cond_rows);
            self.* = undefined;
        }
    };

    /// Aspect-preserving cover crop to `(dh, dw)`: scale so the shorter relative
    /// axis fills, then take the centre. The node's `"center"` policy, used for a
    /// LAST keyframe; a first keyframe stretches instead, because it is the
    /// geometry the rest of the clip is built on.
    fn coverCrop(gpa: std.mem.Allocator, img: RefImage, dh: usize, dw: usize) ![]f32 {
        const sh = img.height;
        const sw = img.width;
        // The source rectangle that has the destination's aspect ratio.
        const want = @as(f64, @floatFromInt(dw)) / @as(f64, @floatFromInt(dh));
        var cw = sw;
        var ch = sh;
        if (@as(f64, @floatFromInt(sw)) / @as(f64, @floatFromInt(sh)) > want) {
            cw = @intFromFloat(@round(@as(f64, @floatFromInt(sh)) * want));
        } else {
            ch = @intFromFloat(@round(@as(f64, @floatFromInt(sw)) / want));
        }
        cw = @max(1, @min(cw, sw));
        ch = @max(1, @min(ch, sh));
        const y0 = (sh - ch) / 2;
        const x0 = (sw - cw) / 2;

        const crop = try gpa.alloc(f32, 3 * ch * cw);
        defer gpa.free(crop);
        for (0..3) |c| {
            for (0..ch) |y| {
                const src = img.rgb[c * sh * sw + (y0 + y) * sw + x0 ..][0..cw];
                @memcpy(crop[c * ch * cw + y * cw ..][0..cw], src);
            }
        }
        const out = try gpa.alloc(f32, 3 * dh * dw);
        errdefer gpa.free(out);
        minimax_h3_vit.resizeBilinear(out, crop, ch, cw, dh, dw);
        return out;
    }

    /// One keyframe through both towers, at the GENERATION's canvas.
    /// The vision tower, on the device when this backend has it.
    ///
    /// It is the largest single host allocation in a render that uses a reference
    /// at all -- measured at 3.8 GB against 772 MB for the same render with none --
    /// and it is paid per reference, not per step. The CPU path stays the fallback
    /// and the reference for `minimax-h3-vit-cuda-test`.
    fn h3Vit(self: *Session, gpa: std.mem.Allocator, vit: *const minimax_h3_vit.Vit, patches: []const f32, gh: usize, gw: usize) !minimax_h3_vit.Encoded {
        if (self.cu_be) |b| {
            if (minimax_h3_vit_cuda.supported(vit)) {
                self.setMemTag(.te);
                return minimax_h3_vit_cuda.encode(vit, b, gpa, patches, gh, gw);
            }
        }
        return minimax_h3_vit.encode(vit, self.io, gpa, patches, gh, gw);
    }

    fn h3EncodeKeyframe(
        self: *Session,
        gpa: std.mem.Allocator,
        m: *MiniMaxH3Models,
        kf: KeyframeReq,
        canvas_h: usize,
        canvas_w: usize,
    ) !EncodedRef {
        try self.h3EnsureRefModels(gpa, m);
        const vit = &m.vit.?;
        const venc = &m.venc.?;

        // The canvas, not a grid of its own: a keyframe shares the target's
        // spatial grid, which is what lets its rows sit in the same patch layout.
        const pix = if (kf.cover_crop)
            try coverCrop(gpa, kf.img, canvas_h, canvas_w)
        else blk: {
            const o = try gpa.alloc(f32, 3 * canvas_h * canvas_w);
            minimax_h3_vit.resizeBilinear(o, kf.img.rgb, kf.img.height, kf.img.width, canvas_h, canvas_w);
            break :blk o;
        };
        defer gpa.free(pix);

        // The ViT still wants its own 32 px grid, so it re-resizes the canvas
        // image; the VAE takes the canvas directly.
        var prep = try minimax_h3_vit.preprocessStill(gpa, vit.cfg, pix, canvas_h, canvas_w, 3136, canvas_h * canvas_w);
        defer prep.deinit(gpa);
        var enc = try self.h3Vit(gpa, vit, prep.patches, prep.grid_h, prep.grid_w);
        errdefer enc.deinit(gpa);

        const vae_in = try gpa.alloc(f32, 3 * canvas_h * canvas_w);
        defer gpa.free(vae_in);
        for (vae_in, pix) |*d, v| d.* = v * 2.0 - 1.0;
        const sp: minimax_h3_vae.Spatial = .{ .ratio = minimax_h3.spatial_downscale };
        var vdev = try self.h3VencDevice(gpa, m);
        defer if (vdev) |*d| d.deinit();
        const dev_moments = if (vdev) |*d| d.moments() else null;
        const lat = try minimax_h3_vae_encode.encode(venc, self.io, gpa, .{
            .d = @constCast(vae_in),
            .ch = 3,
            .t = 1,
            .h = canvas_h,
            .w = canvas_w,
        }, sp, dev_moments);
        defer gpa.free(lat.d);

        const frame_rows = (lat.h / minimax_h3.patch_h) * (lat.w / minimax_h3.patch_w);
        const cond_rows = try gpa.alloc(f32, frame_rows * m.dit.cfg.videoPatchDim());
        errdefer gpa.free(cond_rows);
        minimax_h3.patchifyVideo(cond_rows, lat.d, lat.t, lat.h, lat.w);

        return .{
            .merged = enc.merged,
            .deepstack = enc.deepstack,
            .grid_h = prep.grid_h,
            .grid_w = prep.grid_w,
            .cond_rows = cond_rows,
            .lat_h = lat.h,
            .lat_w = lat.w,
        };
    }

    /// One reference video through both towers.
    ///
    /// The two halves see the clip DIFFERENTLY and that is the point:
    ///
    /// - the VAE encodes EVERY frame, so the DiT's condition rows carry the whole
    ///   motion;
    /// - the tower sees it at 2 fps in temporal PAIRS, each labelled with its
    ///   midpoint timestamp, so a 5 s clip costs ten vision blocks rather than 120.
    ///   Those tokens ride through every sampling step.
    fn h3EncodeRefVideo(
        self: *Session,
        gpa: std.mem.Allocator,
        m: *MiniMaxH3Models,
        vid: RefVideo,
        target_frames: usize,
    ) !EncodedVideo {
        try self.h3EnsureRefModels(gpa, m);
        const vit = &m.vit.?;
        const venc = &m.venc.?;
        if (vid.frames.len == 0) return error.RefVideoTooShort;

        // Crop DOWN to a legal clip length; never pad up, which would invent
        // motion the reference does not have.
        const n = try minimax_h3.refVideoFrames(vid.frames.len, target_frames);
        const src_w = vid.frames[0].width;
        const src_h = vid.frames[0].height;
        for (vid.frames[0..n]) |f| {
            if (f.width != src_w or f.height != src_h) return error.RefVideoRagged;
        }

        // The reference video's OWN canvas: a 768 px short edge, not the
        // generation's size and not the clip's own.
        const canvas = minimax_h3.adaptCanvas(src_w, src_h);
        const cw = canvas.w;
        const ch = canvas.h;

        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const a = arena.allocator();

        // What the VAE encode will actually peak at, reported before doing it.
        // ⚠️ The clip chunking pads a short reference UP to `clip_length` (17), so
        // a 5-frame reference costs the same as a 17-frame one; the frame count
        // you passed is not what sets the peak.
        const peak = minimax_h3_vae_encode.peakBytesFor(venc.cfg, venc.cfg.clip_length, ch, cw);
        std.log.info("minimax_h3: reference video {d} frames at {d}x{d}, VAE encode HOST peak {d} MB", .{ n, cw, ch, peak >> 20 });

        // Every frame at the canvas, planar, once: both halves read these.
        const scaled = try a.alloc([]f32, n);
        for (vid.frames[0..n], scaled) |f, *dst| {
            dst.* = try a.alloc(f32, 3 * ch * cw);
            minimax_h3_vit.resizeBilinear(dst.*, f.rgb, f.height, f.width, ch, cw);
        }

        // --- the tower's half: 2 fps, in pairs --------------------------------
        const stride = minimax_h3.refVideoSampleStride();
        var sampled: std.ArrayList(usize) = .empty;
        var fi: usize = 0;
        while (fi < n) : (fi += stride) try sampled.append(a, fi);
        // An odd count repeat-pads its LAST frame to fill the temporal patch.
        if (sampled.items.len % 2 == 1) try sampled.append(a, sampled.items[sampled.items.len - 1]);
        const n_blocks = sampled.items.len / 2;

        const merged = try gpa.alloc([]f32, n_blocks);
        var m_done: usize = 0;
        errdefer {
            for (merged[0..m_done]) |x| gpa.free(x);
            gpa.free(merged);
        }
        const ds = try gpa.alloc([][]f32, n_blocks);
        var d_done: usize = 0;
        errdefer {
            for (ds[0..d_done]) |per| {
                for (per) |x| gpa.free(x);
                gpa.free(per);
            }
            gpa.free(ds);
        }
        const timestamps = try gpa.alloc(f32, n_blocks);
        errdefer gpa.free(timestamps);

        var grid_h: usize = 0;
        var grid_w: usize = 0;
        for (0..n_blocks) |bi| {
            const fa = sampled.items[2 * bi];
            const fb = sampled.items[2 * bi + 1];
            var prep = try minimax_h3_vit.preprocessPair(gpa, vit.cfg, scaled[fa], scaled[fb], ch, cw, 3136, ch * cw);
            defer prep.deinit(gpa);
            grid_h = prep.grid_h;
            grid_w = prep.grid_w;
            const enc = try self.h3Vit(gpa, vit, prep.patches, prep.grid_h, prep.grid_w);
            merged[bi] = enc.merged;
            m_done += 1;
            ds[bi] = enc.deepstack;
            d_done += 1;
            // The label is the PAIR's midpoint in the tower's 2 fps timeline, so
            // block b covers samples 2b and 2b+1 at 0.5 s apart.
            timestamps[bi] = (@as(f32, @floatFromInt(2 * bi)) + @as(f32, @floatFromInt(2 * bi + 1))) / 2.0 / 2.0;
        }

        // --- the DiT's half: every frame through the VAE ----------------------
        const vol = try a.alloc(f32, 3 * n * ch * cw);
        const plane = ch * cw;
        for (0..3) |c| {
            for (0..n) |t| {
                const src = scaled[t][c * plane ..][0..plane];
                const dst = vol[(c * n + t) * plane ..][0..plane];
                for (dst, src) |*d, v| d.* = v * 2.0 - 1.0;
            }
        }
        const sp: minimax_h3_vae.Spatial = .{ .ratio = minimax_h3.spatial_downscale };
        var vdev = try self.h3VencDevice(gpa, m);
        defer if (vdev) |*d| d.deinit();
        const dev_moments = if (vdev) |*d| d.moments() else null;
        const lat = try minimax_h3_vae_encode.encode(venc, self.io, gpa, .{
            .d = vol,
            .ch = 3,
            .t = n,
            .h = ch,
            .w = cw,
        }, sp, dev_moments);
        defer gpa.free(lat.d);

        const frame_rows = (lat.h / minimax_h3.patch_h) * (lat.w / minimax_h3.patch_w);
        const cond_rows = try gpa.alloc(f32, lat.t * frame_rows * m.dit.cfg.videoPatchDim());
        errdefer gpa.free(cond_rows);
        minimax_h3.patchifyVideo(cond_rows, lat.d, lat.t, lat.h, lat.w);

        // --- the soundtrack, if there is one ----------------------------------
        // ⚠️ The reference encodes the WHOLE soundtrack even though it cropped the
        // frames down to a legal clip length, so a reference video's audio can be
        // longer than its video. The layout already handles that (a block's time
        // span is the max of its two streams), and matching the reference matters
        // more than tidying it, but a large mismatch is worth saying out loud.
        var enc_audio: ?EncodedAudio = null;
        errdefer if (enc_audio) |*au| au.deinit(gpa);
        if (vid.soundtrack) |snd| {
            enc_audio = try self.h3EncodeRefAudio(gpa, m, snd);
            const av_t = minimax_h3.audioLatentT(n);
            const got = enc_audio.?.audio_t;
            if (got > av_t + 4 or got + 4 < av_t) std.log.warn(
                "minimax_h3: reference video kept {d} frames ({d} audio latent frames) but its " ++
                    "soundtrack encodes to {d}; the reference implementation does not trim " ++
                    "either to match, so the block spans the longer of the two",
                .{ n, av_t, got },
            );
        }

        return .{
            .merged = merged,
            .deepstack = ds,
            .grid_h = grid_h,
            .grid_w = grid_w,
            .timestamps = timestamps,
            .cond_rows = cond_rows,
            .latent_t = lat.t,
            .lat_h = lat.h,
            .lat_w = lat.w,
            .audio = enc_audio,
        };
    }

    /// Encode a continuation source into the sampler's own latent plus its masks.
    ///
    /// The source is resized to the TARGET's canvas and its preserved prefix run
    /// through both VAE encoders, so the result lines up row for row with the
    /// latent being sampled. Everything past the preserved prefix is left zero and
    /// masked to 1 (generate), so it never reaches the trunk as content.
    fn h3EncodeContinuation(
        self: *Session,
        gpa: std.mem.Allocator,
        m: *MiniMaxH3Models,
        cf: ContinueFrom,
        shape: LatentShape,
        shifts: minimax_h3.Shifts,
    ) !Continuation {
        try self.h3EnsureRefModels(gpa, m);
        const venc = &m.venc.?;
        const audio = shape.audio orelse return error.FamilyIsNotVideo;
        if (cf.frames.len == 0) return error.RefVideoTooShort;

        const target_frames = self.pixelFrames(shape);
        // Snapped DOWN to the VAE's temporal grid, and never past either the
        // source's own length or the target's.
        const n = try minimax_h3.refVideoFrames(@min(cf.frames.len, cf.preserve_frames), target_frames);
        const lat_t_pre = minimax_h3.videoLatentT(n);
        if (lat_t_pre > shape.t) return error.RefVideoTooShort;
        const at_pre = @min(minimax_h3.audioLatentT(n), audio.t);

        const ds = self.spatialDownscale();
        const ch = shape.h * ds;
        const cw = shape.w * ds;

        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const a = arena.allocator();

        const peak = minimax_h3_vae_encode.peakBytesFor(venc.cfg, venc.cfg.clip_length, ch, cw);
        std.log.info(
            "minimax_h3: continuing from {d} frames at {d}x{d} ({d} of {d} video latent frames, " ++
                "{d} of {d} audio), VAE encode HOST peak {d} MB",
            .{ n, cw, ch, lat_t_pre, shape.t, at_pre, audio.t, peak >> 20 },
        );

        // Every preserved frame at the target canvas, in the VAE's [-1, 1].
        const plane = ch * cw;
        const vol = try a.alloc(f32, 3 * n * plane);
        {
            const scaled = try a.alloc(f32, 3 * plane);
            for (cf.frames[0..n], 0..) |f, t| {
                minimax_h3_vit.resizeBilinear(scaled, f.rgb, f.height, f.width, ch, cw);
                for (0..3) |c| {
                    const src = scaled[c * plane ..][0..plane];
                    const dst = vol[(c * n + t) * plane ..][0..plane];
                    for (dst, src) |*d, vv| d.* = vv * 2.0 - 1.0;
                }
            }
        }
        const sp: minimax_h3_vae.Spatial = .{ .ratio = minimax_h3.spatial_downscale };
        var vdev = try self.h3VencDevice(gpa, m);
        defer if (vdev) |*d| d.deinit();
        const dev_moments = if (vdev) |*d| d.moments() else null;
        const lat = try minimax_h3_vae_encode.encode(venc, self.io, gpa, .{
            .d = vol,
            .ch = 3,
            .t = n,
            .h = ch,
            .w = cw,
        }, sp, dev_moments);
        defer gpa.free(lat.d);
        if (lat.t != lat_t_pre or lat.h != shape.h or lat.w != shape.w) {
            std.log.err(
                "minimax_h3: the continuation encoded to [{d}][{d}][{d}] but the render is " ++
                    "[{d}][{d}][{d}]; they must line up row for row",
                .{ lat.t, lat.h, lat.w, shape.t, shape.h, shape.w },
            );
            return error.ShapeMismatch;
        }

        // --- the sampler's reference latent ----------------------------------
        const ref = try gpa.alloc(f32, shape.elems());
        errdefer gpa.free(ref);
        @memset(ref, 0);
        const n_v = shape.audioOffset();
        // Video is planar [24][t][h][w]; copy the preserved temporal prefix of
        // every channel.
        const c_v = minimax_h3.latent_channels;
        const hw = shape.h * shape.w;
        for (0..c_v) |c| {
            const src = lat.d[c * lat.t * hw ..][0 .. lat_t_pre * hw];
            @memcpy(ref[c * shape.t * hw ..][0 .. lat_t_pre * hw], src);
        }

        var audio_mask: []f32 = &.{};
        errdefer if (audio_mask.len > 0) gpa.free(audio_mask);
        if (cf.audio) |snd| {
            var enc_a = try self.h3EncodeRefAudio(gpa, m, snd);
            defer enc_a.deinit(gpa);
            const have = @min(at_pre, enc_a.audio_t);
            // The rows come back channel-major; unpack the prefix straight into the
            // planar audio half.
            const c_a = minimax_h3.audio_latent_channels;
            for (0..minimax_h3.audio_channels) |s| {
                for (0..have) |i| {
                    const row = enc_a.rows[(s * enc_a.audio_t + i) * c_a ..][0..c_a];
                    for (0..c_a) |c| {
                        ref[n_v + (c * minimax_h3.audio_channels + s) * audio.t + i] = row[c];
                    }
                }
            }
            audio_mask = try gpa.alloc(f32, minimax_h3.audio_channels * audio.t);
            for (audio_mask, 0..) |*mk, j| {
                const i = j % audio.t;
                mk.* = if (i < have) 0.0 else 1.0;
            }
            if (have < at_pre) std.log.warn(
                "minimax_h3: the continuation's soundtrack covers only {d} of the {d} audio " ++
                    "latent frames its video does; the rest regenerates",
                .{ have, at_pre },
            );
        }

        // The audio half of the reference has to be in the CARRIED space, because
        // that is the space `x` is in for the whole sampling run.
        self.processLatentIn(ref, shape, shifts);

        // --- the video mask ---------------------------------------------------
        // Built as a per-CELL mask and reduced by `maskRowValues`, so the
        // patch-row reduction is the one the reference does rather than a second
        // implementation of it here.
        const cells = try a.alloc(f32, shape.t * shape.h * shape.w);
        for (0..shape.t) |t| {
            const v: f32 = if (t < lat_t_pre) 0.0 else 1.0;
            @memset(cells[t * shape.h * shape.w ..][0 .. shape.h * shape.w], v);
        }
        // The DiT patches a latent rounded UP to 2x2, which is the grid the mask
        // rows are counted on.
        const grid_h = (shape.h + 1) / 2 * 2;
        const grid_w = (shape.w + 1) / 2 * 2;
        const video_mask = (try minimax_h3.maskRowValues(gpa, cells, shape.t, shape.h, shape.w, grid_h, grid_w)) orelse {
            // Every row generates, i.e. nothing was preserved after snapping.
            std.log.err("minimax_h3: --preserve-frames {d} snapped to nothing to preserve", .{cf.preserve_frames});
            return error.RefVideoTooShort;
        };
        return .{
            .ref = ref,
            .video_mask = video_mask,
            .audio_mask = audio_mask,
            .frames = n,
            .latent_t = lat_t_pre,
            .audio_t = if (audio_mask.len > 0) at_pre else 0,
        };
    }

    /// The video VAE encoder's device hook, or null when this backend or checkpoint
    /// has no path for it.
    ///
    /// Per CALL SITE rather than per render, because the `Ctx` owns a device
    /// workspace and there is no reason to keep one alive between references. The
    /// permuted weights DO persist, on the model bundle.
    fn h3VencDevice(self: *Session, gpa: std.mem.Allocator, m: *MiniMaxH3Models) !?minimax_h3_vae_encode_cuda.Ctx {
        const be = self.cu_be orelse return null;
        const venc = &m.venc.?;
        if (!minimax_h3_vae_encode_cuda.supported(venc)) return null;
        if (m.venc_cu == null) {
            m.venc_cu = minimax_h3_vae_encode_cuda.Session.init(gpa, venc) catch |err| {
                std.log.warn("minimax_h3: the video encoder has no device path ({t}); encoding on the CPU", .{err});
                return null;
            };
            // Said once, because the host-peak figures the callers report above are
            // then not what the run actually costs: at 17 frames of 256x256 the
            // host peak is 4.35 GB and 48 s, the device 1.8 GB of VRAM and 1.1 s.
            std.log.info("minimax_h3: the video VAE encode runs on the device", .{});
        }
        self.setMemTag(.vae);
        return .{ .enc = venc, .sess = &m.venc_cu.?, .be = be, .gpa = gpa };
    }

    /// The audio encode on the device, if this backend and checkpoint allow it.
    ///
    /// Returns false when it did not run, so the caller falls back rather than
    /// failing: an unsupported shape or a missing device is a slower render, not a
    /// broken one. Worth having on the device for both reasons at once -- 16-22x at
    /// a realistic reference length on the vendor-library arm, and the host peak
    /// (297 MB for six seconds) moves to VRAM that is free at this point in a
    /// render. On the hand-PTX arm it is correct and about even, because that arm
    /// has no tiled f32 GEMM.
    fn h3AudioEncodeDevice(
        self: *Session,
        gpa: std.mem.Allocator,
        m: *MiniMaxH3Models,
        out: []f32,
        wav: []const f32,
        frames: usize,
        chans: usize,
    ) !bool {
        const be = self.cu_be orelse return false;
        const enc = &m.aenc.?;
        if (!minimax_h3_audio_encode_cuda.supported(enc)) return false;
        if (m.aenc_cu == null) {
            m.aenc_cu = minimax_h3_audio_encode_cuda.Session.init(gpa, enc) catch |err| {
                std.log.warn("minimax_h3: the audio encoder has no device path ({t}); encoding on the CPU", .{err});
                return false;
            };
        }
        self.setMemTag(.vae);
        var ws = try minimax_h3_audio_encode_cuda.Workspace.init(be, enc, frames);
        defer ws.deinit(be);
        try minimax_h3_audio_encode_cuda.encode(enc, &m.aenc_cu.?, be, &ws, gpa, out, wav, frames, chans);
        return true;
    }

    /// Load the audio VAE's encode side, once, on first soundtrack use.
    ///
    /// Separate from `h3EnsureRefModels` because a reference SOUNDTRACK needs
    /// neither the vision tower nor the video encoder, and a silent reference
    /// video needs this one not at all.
    fn h3EnsureAudioEncoder(gpa: std.mem.Allocator, m: *MiniMaxH3Models) !void {
        if (m.aenc != null) return;
        const store = if (m.audio_st) |*st| st.store() else if (m.audio_view) |v| v.base else m.dit_st.store();
        m.aenc = minimax_h3_audio_encode.AudioEncoder.load(gpa, store, .{}) catch |err| {
            std.log.err("minimax_h3: this audio VAE carries no usable encoder ({t}); reference audio needs one", .{err});
            return error.ComponentNotInCheckpoint;
        };
    }

    /// One reference soundtrack: resample to 32 kHz, encode, patchify.
    ///
    /// ⚠️ **The reference NODE transposes the waveform before handing it to the
    /// VAE** (`waveform[:1].movedim(1, -1)` on a `[B, C, L]` tensor), which feeds
    /// `encode` a `[1, L, C]` and makes it read the sample count as the stereo
    /// width. `MiniMaxH3AudioVAE.encode`'s own contract is `[B, 2, L]`, and that is
    /// what is followed here: the node's transpose cannot be what the model was
    /// trained on, since it would encode two samples across L "channels".
    fn h3EncodeRefAudio(
        self: *Session,
        gpa: std.mem.Allocator,
        m: *MiniMaxH3Models,
        au: RefAudio,
    ) !EncodedAudio {
        try h3EnsureAudioEncoder(gpa, m);
        const enc = &m.aenc.?;
        if (au.channels == 0 or au.samples.len < au.channels) return error.RefAudioEmpty;

        var w: audio_file.Wave = .{
            .samples = try gpa.dupe(f32, au.samples),
            .channels = au.channels,
            .sample_rate = au.sample_rate,
        };
        defer w.deinit(gpa);
        if (w.sample_rate != minimax_h3_audio.sample_rate) {
            const rs = try audio_file.resample(gpa, w, minimax_h3_audio.sample_rate, .{});
            w.deinit(gpa);
            w = rs;
        }

        // More than two channels are mixed down to the first two rather than
        // refused: the model has exactly one stereo pair and a caller handing over
        // a 5.1 file means "use this audio".
        const chans = @min(w.channels, minimax_h3.audio_channels);
        const frames = w.frames();
        const packed_wav = if (w.channels == chans) w.samples else blk: {
            const out = try gpa.alloc(f32, frames * chans);
            for (0..frames) |i| {
                for (0..chans) |c| out[i * chans + c] = w.samples[i * w.channels + c];
            }
            break :blk out;
        };
        defer if (packed_wav.ptr != w.samples.ptr) gpa.free(packed_wav);

        const at = enc.latentFrames(frames);
        if (at == 0) return error.RefAudioEmpty;
        std.log.info(
            "minimax_h3: reference audio {d:.2} s at {d} Hz -> {d} latent frames, encode HOST peak {d} MB",
            .{ w.seconds(), w.sample_rate, at, enc.peakBytesFor(frames) >> 20 },
        );

        const c_lat = enc.latentChannels();
        const z = try gpa.alloc(f32, c_lat * minimax_h3.audio_channels * at);
        defer gpa.free(z);
        if (try self.h3AudioEncodeDevice(gpa, m, z, packed_wav, frames, chans)) {
            // done on the device
        } else {
            try minimax_h3_audio_encode.encode(enc, self.io, gpa, z, packed_wav, frames, chans);
        }

        const rows = try gpa.alloc(f32, minimax_h3.audio_channels * at * minimax_h3.audio_latent_channels);
        errdefer gpa.free(rows);
        minimax_h3.packAudio(rows, z, at);
        return .{ .rows = rows, .audio_t = at };
    }

    /// Load the Qwen3-VL-4B vision tower, once, on first reference use.
    ///
    /// Lazy because it is ~550 MB of host memory a text-to-image render never
    /// reads. It comes out of the TEXT ENCODER's store under `model.visual.`,
    /// not a file of its own: the VL export puts it beside the language model,
    /// which sits at `model.language_model.` in the same file.
    fn mfEnsureVit(self: *Session, gpa: std.mem.Allocator, m: *MageFlowModels) !void {
        _ = self;
        if (m.vit != null) return;
        const enc_store = if (m.enc_st) |*st| st.store() else if (m.enc_view) |v| v.base else m.dit_st.store();
        var pfx = try weights_mod.Prefixed.init(gpa, enc_store, "model.visual.");
        defer pfx.deinit(gpa);
        m.vit = minimax_h3_vit.Vit.load(gpa, pfx.store(), minimax_h3_vit.Config.qwen3vl_4b) catch |err| {
            std.log.err("mageflow: this text encoder carries no usable `model.visual.` vision tower ({t}); reference images need one", .{err});
            return error.ComponentNotInCheckpoint;
        };
    }

    /// A Qwen3.5 text encoder's final-normed states for `ids`, on whichever device the
    /// session has. Its integer weights run the encoder dial's arithmetic. Caller frees.
    fn runQwen35(self: *Session, gpa: std.mem.Allocator, enc: *const moss_image_text.Encoder, ids: []const u32) ![]f32 {
        const out = try gpa.alloc(f32, ids.len * enc.hidden());
        errdefer gpa.free(out);
        const cap = @import("tp_core").kv_cache.Capacity.fixed(ids.len);
        if (self.cu_be) |b| {
            var use = lin_cuda.Use.llm(qwen35_cuda.CudaLM.prefill_batch);
            use.int8 = lin_cuda.dual_lin.encoderInt8();
            var lm = try qwen35_cuda.CudaLM.initUse(gpa, b, &enc.lm, cap, use);
            defer lm.deinit();
            try lm.encode(ids, out);
        } else if (self.gpu_ctx) |gc| {
            var use = lin_gpu.Use.llm(qwen35_gpu.VulkanLM.prefill_batch);
            use.int8 = lin_cuda.dual_lin.encoderInt8();
            var lm = try qwen35_gpu.VulkanLM.initUse(gpa, gc, &enc.lm, cap, use);
            defer lm.deinit();
            try lm.encode(ids, out);
        } else {
            const host = try enc.encodeIds(self.io, gpa, ids);
            defer gpa.free(host);
            @memcpy(out, host);
        }
        return out;
    }

    /// Mage-Flow's conditioning, text-only or with reference pictures.
    /// `mageflow_text.prepare` owns the presentation; this adds the encode and
    /// the prefix strip.
    /// Fibo 2.0: the prompt as ComfyUI's tokenizer rewrites it (`fibo2_text`), the
    /// whole templated sequence through the fifteen taps, then the six bundles.
    fn encodeFibo2(self: *Session, gpa: std.mem.Allocator, m: *Fibo2Models, text: []const u8, o: EncodeOptions) !Cond {
        const prepared = switch (o.prompt_type) {
            .negative => try fibo2_text.negative(gpa, text),
            .positive => blk: {
                const p = try fibo2_text.prepare(gpa, text, false);
                defer {
                    for (p.draws) |d| gpa.free(d);
                    gpa.free(p.draws);
                }
                // ComfyUI shows Qwen3-VL a drawing of each string below sigma 0.9; this
                // conditions every step on the base caption.
                if (p.draws.len > 0) std.log.warn("fibo2: the caption's text_render strings are not drawn for the encoder; text rendering follows the caption alone", .{});
                break :blk p.text;
            },
        };
        defer gpa.free(prepared);
        var ids: std.ArrayList(u32) = .empty;
        defer ids.deinit(gpa);
        try m.tok.encode(gpa, prepared, &ids);
        const taps = try self.runQwen3(gpa, &m.enc, ids.items, o);
        defer gpa.free(taps);
        const data = try fibo2_text.bundles(gpa, taps, ids.items.len, m.enc.cfg.hidden);
        return .{ .data = data, .seq = ids.items.len };
    }

    fn encodeMageFlow(self: *Session, gpa: std.mem.Allocator, m: *MageFlowModels, text: []const u8, o: EncodeOptions) !Cond {
        const imgs = o.mf_ref_images;
        var refs: []mageflow_text.RefImage = &.{};
        defer if (refs.len > 0) gpa.free(refs);
        if (imgs.len > 0) {
            try self.mfEnsureVit(gpa, m);
            refs = try gpa.alloc(mageflow_text.RefImage, imgs.len);
            for (imgs, refs) |img, *r| r.* = .{ .rgb = img.rgb, .h = img.height, .w = img.width };
        }

        var cond = try mageflow_text.prepare(
            gpa,
            self.io,
            &m.tok,
            if (m.vit) |*v| v else null,
            text,
            refs,
            m.enc.cfg.hidden,
            m.enc.cfg.rope_dims,
        );
        defer cond.deinit();

        const full = try self.runQwen3Vision(gpa, &m.enc, cond.ids, cond.vision, o);
        defer gpa.free(full);
        // krea2's strip, over krea2's checkpoint, and still a different
        // conditioning: `Variant.mageflow` taps ONE state (the last, normalized)
        // where krea2 taps twelve, so `row` is one hidden width rather than
        // twelve. Read from the encoder so the two cannot disagree.
        const offset = mageflow_text.stripOffset(cond.ids);
        const seq_out = cond.ids.len - offset;
        const row = m.enc.taps.len * m.enc.cfg.hidden;
        const data = try gpa.alloc(f32, seq_out * row);
        @memcpy(data, full[offset * row ..][0 .. seq_out * row]);
        return .{ .data = data, .seq = seq_out };
    }

    /// VAE-encode each reference at the RENDER's resolution, which is what the
    /// DiT's reference tokens are: Mage's RoPE aligns reference and target
    /// content by position, so a reference at a different extent would be
    /// describing different places. Caller frees with `freeMageFlowRefs`.
    pub fn mageflowRefLatents(
        self: *Session,
        gpa: std.mem.Allocator,
        imgs: []const RefImage,
        width: usize,
        height: usize,
    ) ![]mageflow.Ref {
        if (self.family() != .mageflow) return error.FamilyNotImplemented;
        const m = &self.models.mageflow;
        const lat_h = height / mage_vae.spatial_scale;
        const lat_w = width / mage_vae.spatial_scale;

        const out = try gpa.alloc(mageflow.Ref, imgs.len);
        var done: usize = 0;
        errdefer {
            for (out[0..done]) |r| gpa.free(r.lat);
            gpa.free(out);
        }
        for (imgs, out) |img, *ref| {
            const resized = try gpa.alloc(f32, 3 * height * width);
            defer gpa.free(resized);
            if (img.height == height and img.width == width) {
                @memcpy(resized, img.rgb);
            } else {
                image.resizeBicubic(resized, img.rgb, img.height, img.width, height, width);
            }
            // `VAE.process_input`: the codec takes [-1, 1], the caller hands [0, 1].
            for (resized) |*v| v.* = v.* * 2.0 - 1.0;
            const cl = try planarToInterleaved(gpa, resized, 3, height * width);
            defer gpa.free(cl);
            // Only the distilled codec encodes: `sd_vae` is a decoder, so a render
            // holding the anchor file has no way to turn a reference into a latent.
            // Refuse by name rather than render an edit that silently ignores its
            // reference, which is what an empty `Ref` list would do.
            const vae = switch (m.vae) {
                .distilled => |*v| v,
                .anchor => {
                    std.log.err("mageflow: reference images need the distilled Mage-VAE; the Flux2 anchor VAE ({s}) decodes but cannot encode", .{sd_vae.packed_latent_probe});
                    return error.ComponentNotInCheckpoint;
                },
            };
            const lat_cl = try vae.encode(self.io, gpa, cl, height, width);
            defer gpa.free(lat_cl);
            ref.* = .{
                .lat = try interleavedToPlanar(gpa, lat_cl, mageflow.channels, lat_h * lat_w),
                .h = lat_h,
                .w = lat_w,
            };
            done += 1;
        }
        return out;
    }

    pub fn freeMageFlowRefs(gpa: std.mem.Allocator, refs: []const mageflow.Ref) void {
        for (refs) |r| gpa.free(r.lat);
        gpa.free(refs);
    }

    /// Load the vision tower and the VAE encoder, once, on first reference use.
    ///
    /// Lazy because between them they are ~350 MB of host memory that a t2va
    /// render never reads. The tower comes out of the TEXT ENCODER's store under
    /// `visual.`, not a file of its own: this export puts it beside the language
    /// model.
    fn h3EnsureRefModels(self: *Session, gpa: std.mem.Allocator, m: *MiniMaxH3Models) !void {
        if (m.vit == null) {
            // The tower lives beside the language model in the TEXT ENCODER's own
            // file when there is one, and only inside the primary checkpoint when
            // the encoder was bundled. `enc_view` is null in the common
            // (separate-file) case, so falling back to the DiT store there looks
            // for `visual.` in the wrong file entirely.
            const enc_store = if (m.enc_st) |*st| st.store() else if (m.enc_view) |v| v.base else m.dit_st.store();
            var pfx = try weights_mod.Prefixed.init(gpa, enc_store, "visual.");
            defer pfx.deinit(gpa);
            m.vit = minimax_h3_vit.Vit.load(gpa, pfx.store(), minimax_h3_vit.Config.qwen3vl_32b) catch |err| {
                std.log.err("minimax_h3: this text encoder carries no usable `visual.` vision tower ({t}); references need one", .{err});
                return error.ComponentNotInCheckpoint;
            };
        }
        if (m.venc == null) {
            const vae_store = if (m.vae_st) |*st| st.store() else if (m.vae_view) |v| v.base else m.dit_st.store();
            m.venc = minimax_h3_vae_encode.VideoEncoder.load(gpa, vae_store, null) catch |err| {
                std.log.err("minimax_h3: this VAE carries no usable encoder ({t}); references need one", .{err});
                return error.ComponentNotInCheckpoint;
            };
        }
        _ = self;
    }

    /// The H3 presentation through the encoder: vision blocks, their DeepStack
    /// features and the multimodal rope, then the walk. `refs` are the pictures and
    /// `vids` the reference videos, in presentation order; `n_blocks` counts both.
    fn h3EncodeVision(
        self: *Session,
        gpa: std.mem.Allocator,
        m: *MiniMaxH3Models,
        p: *const minimax_h3_present.Presentation,
        refs: []const EncodedRef,
        vids: []const EncodedVideo,
        n_blocks: usize,
        o: EncodeOptions,
    ) ![]f32 {
        var vision: qwen3.TextEncoder.Vision = .{};
        var pos: []f32 = &.{};
        defer if (pos.len > 0) gpa.free(pos);
        var blocks: []qwen3.TextEncoder.Vision.Block = &.{};
        defer if (blocks.len > 0) gpa.free(blocks);
        var ds: [][]f32 = &.{};
        defer if (ds.len > 0) gpa.free(ds);

        if (p.blocks.len > 0) {
            std.debug.assert(p.blocks.len == n_blocks);
            vision.inject = try p.injectSpans(gpa, qwen3.TextEncoder.Vision.Span);

            // Presentation order: every picture's single block, then each
            // video's blocks in temporal order. `flatMerged` walks the two
            // sources as one list so the tower rows, the deepstack
            // concatenation and the injection spans cannot disagree.
            blocks = try gpa.alloc(qwen3.TextEncoder.Vision.Block, n_blocks);
            {
                var bi: usize = 0;
                for (refs) |r| {
                    blocks[bi] = .{ .at = p.blocks[bi].index, .rows = r.merged };
                    bi += 1;
                }
                for (vids) |v| {
                    for (v.merged) |mg| {
                        blocks[bi] = .{ .at = p.blocks[bi].index, .rows = mg };
                        bi += 1;
                    }
                }
                std.debug.assert(bi == n_blocks);
            }
            vision.blocks = blocks;

            // DeepStack features are CONCATENATED across blocks per layer,
            // in the same order, and the injection spans select them in
            // sequence order. The two agree because both walk pictures then
            // videos.
            const n_ds = if (refs.len > 0) refs[0].deepstack.len else vids[0].deepstack[0].len;
            ds = try gpa.alloc([]f32, n_ds);
            var built: usize = 0;
            errdefer for (ds[0..built]) |d| gpa.free(d);
            const eh = m.enc.cfg.hidden;
            const total = vision.injectRows(); // sum, not a range
            for (ds, 0..) |*d, li| {
                d.* = try gpa.alloc(f32, total * eh);
                built += 1;
                var row: usize = 0;
                for (refs) |r| {
                    const src = r.deepstack[li];
                    @memcpy(d.*[row * eh ..][0..src.len], src);
                    row += src.len / eh;
                }
                for (vids) |v| {
                    for (v.deepstack) |per_block| {
                        const src = per_block[li];
                        @memcpy(d.*[row * eh ..][0..src.len], src);
                        row += src.len / eh;
                    }
                }
            }
            vision.deepstack = ds;

            // Multimodal rope, which only exists once there is an image.
            const spans = try p.imageSpans(gpa);
            defer gpa.free(spans);
            pos = try gpa.alloc(f32, 3 * p.ids.len);
            try minimax_h3_vit.mropePositions(pos, p.ids.len, spans);
            vision.positions = pos;
            vision.rope_dims = m.enc.cfg.rope_dims;
        }

        return self.runQwen3Vision(gpa, &m.enc, p.ids, vision, o);
    }

    /// MiniMax-H3-Image: the H3 presentation with `Picture i: ` labels and edit
    /// pictures only (no keyframes, videos or audio).
    fn encodeH3Image(self: *Session, gpa: std.mem.Allocator, m: *MiniMaxH3Models, text: []const u8, o: EncodeOptions) !Cond {
        const refs = try gpa.alloc(EncodedRef, o.h3_ref_images.len);
        var n_done: usize = 0;
        defer {
            for (refs[0..n_done]) |*r| r.deinit(gpa);
            gpa.free(refs);
        }
        for (o.h3_ref_images, refs) |img, *out| {
            out.* = try self.h3ImageEncodeRef(gpa, m, img);
            n_done += 1;
        }

        const items = try gpa.alloc(minimax_h3_present.Item, refs.len);
        defer gpa.free(items);
        for (refs, items) |r, *it| it.* = .{ .image = .{ .h = r.grid_h, .w = r.grid_w } };
        var p = try minimax_h3_present.buildWith(gpa, &m.tok, text, items, .plain);
        defer p.deinit();

        const data = try self.h3EncodeVision(gpa, m, &p, refs, &.{}, refs.len, o);
        errdefer gpa.free(data);
        if (refs.len == 0) return .{ .data = data, .seq = p.ids.len };

        const layout_refs = try gpa.alloc(minimax_h3.Ref, refs.len);
        errdefer gpa.free(layout_refs);
        var cond_len: usize = 0;
        for (refs, layout_refs) |r, *lr| {
            lr.* = .{ .kind = .image, .latent_t = 1, .latent_h = r.lat_h, .latent_w = r.lat_w };
            cond_len += r.cond_rows.len;
        }
        const cond = try gpa.alloc(f32, cond_len);
        errdefer gpa.free(cond);
        const pieces = try gpa.alloc([]const f32, refs.len);
        defer gpa.free(pieces);
        for (refs, pieces) |r, *pc| pc.* = r.cond_rows;
        try minimax_h3.packCondRows(gpa, cond, pieces, o.render_seed);
        const kfs = try gpa.alloc(minimax_h3.Keyframe, 0);
        errdefer gpa.free(kfs);
        const cond_au = try gpa.alloc(f32, 0);
        errdefer gpa.free(cond_au);
        return .{ .data = data, .seq = p.ids.len, .h3 = .{
            .keyframes = kfs,
            .refs = layout_refs,
            .cond_video = cond,
            .cond_audio = cond_au,
            .tag_spans = try p.tagSpans(gpa),
        } };
    }

    /// One MiniMax-H3-Image edit picture through both towers, as
    /// `MiniMaxH3ImageConditioning` prepares it: a Lanczos copy at a 1024 px short
    /// edge for the vision tower and another at a short edge clamped to
    /// [1024, 2048] for the VAE, which encodes a posterior SAMPLE rather than the
    /// mean.
    fn h3ImageEncodeRef(self: *Session, gpa: std.mem.Allocator, m: *MiniMaxH3Models, img: RefImage) !EncodedRef {
        try self.h3EnsureRefModels(gpa, m);
        const vit = &m.vit.?;
        const venc = &m.venc.?;

        const vs = minimax_h3.imageRefSize(img.width, img.height, minimax_h3.image_ref_short_edge, minimax_h3.image_ref_short_edge);
        const vis = try gpa.alloc(f32, 3 * vs.h * vs.w);
        defer gpa.free(vis);
        // the node's `_resize_to` leaves a picture already at its size untouched
        if (vs.h == img.height and vs.w == img.width) {
            @memcpy(vis, img.rgb);
        } else {
            try resample.lanczosPlanar(gpa, vis, img.rgb, img.height, img.width, vs.h, vs.w);
        }
        // Qwen's own resize then sees an in-range, 32-aligned picture and keeps it.
        var prep = try minimax_h3_vit.preprocessStill(gpa, vit.cfg, vis, vs.h, vs.w, 3136, 12845056);
        defer prep.deinit(gpa);
        var enc = try self.h3Vit(gpa, vit, prep.patches, prep.grid_h, prep.grid_w);
        errdefer enc.deinit(gpa);

        const ps = minimax_h3.imageRefSize(img.width, img.height, minimax_h3.image_ref_short_edge, minimax_h3.image_ref_vae_max_short_edge);
        const sp: minimax_h3_vae.Spatial = .{ .ratio = minimax_h3.spatial_downscale };
        var vdev = try self.h3VencDevice(gpa, m);
        defer if (vdev) |*d| d.deinit();
        const dev_moments = if (vdev) |*d| d.moments() else null;
        const lat = try minimax_h3_vae_encode.encodeImageRef(venc, self.io, gpa, img.rgb, img.height, img.width, ps.h, ps.w, sp, dev_moments, minimax_h3.image_encode_seed);
        defer gpa.free(lat.d);

        const frame_rows = (lat.h / minimax_h3.patch_h) * (lat.w / minimax_h3.patch_w);
        const cond_rows = try gpa.alloc(f32, frame_rows * m.dit.cfg.videoPatchDim());
        errdefer gpa.free(cond_rows);
        minimax_h3.patchifyVideo(cond_rows, lat.d, lat.t, lat.h, lat.w);

        return .{
            .merged = enc.merged,
            .deepstack = enc.deepstack,
            .grid_h = prep.grid_h,
            .grid_w = prep.grid_w,
            .cond_rows = cond_rows,
            .lat_h = lat.h,
            .lat_w = lat.w,
        };
    }

    /// One reference picture through both towers.
    ///
    /// `area_cap` is the pixel budget the ViT resize clamps to, which is the
    /// reference's `ref_image_size` policy: `match` passes the generation's own
    /// area so a reference costs no more than a frame, `max` passes a much larger
    /// cap for identity fidelity. Reference tokens ride through EVERY sampling
    /// step, so the choice is a real cost.
    fn h3EncodeRef(
        self: *Session,
        gpa: std.mem.Allocator,
        m: *MiniMaxH3Models,
        img: RefImage,
        area_cap: usize,
    ) !EncodedRef {
        try self.h3EnsureRefModels(gpa, m);
        const vit = &m.vit.?;
        const venc = &m.venc.?;

        // --- the LLM's half: resize, patchify, run the tower ------------------
        var prep = try minimax_h3_vit.preprocessStill(gpa, vit.cfg, img.rgb, img.height, img.width, 3136, area_cap);
        defer prep.deinit(gpa);
        var enc = try self.h3Vit(gpa, vit, prep.patches, prep.grid_h, prep.grid_w);
        errdefer enc.deinit(gpa);

        // --- the DiT's half: the SAME resized extent through the VAE ----------
        // The tower's grid fixes the resized pixel size, so the VAE sees exactly
        // the picture the prompt is describing. Resizing twice, independently, is
        // how the two would end up looking at different crops.
        const px_h = prep.grid_h * vit.cfg.patch;
        const px_w = prep.grid_w * vit.cfg.patch;
        // The VAE's own 16x grid has to divide it, and the ViT's 32 px unit
        // guarantees that.
        std.debug.assert(px_h % minimax_h3.spatial_downscale == 0 and px_w % minimax_h3.spatial_downscale == 0);
        const resized = try gpa.alloc(f32, 3 * px_h * px_w);
        defer gpa.free(resized);
        minimax_h3_vit.resizeBilinear(resized, img.rgb, img.height, img.width, px_h, px_w);
        // The VAE takes [-1, 1]; the caller hands over [0, 1].
        for (resized) |*v| v.* = v.* * 2.0 - 1.0;

        const sp: minimax_h3_vae.Spatial = .{ .ratio = minimax_h3.spatial_downscale };
        var vdev = try self.h3VencDevice(gpa, m);
        defer if (vdev) |*d| d.deinit();
        const dev_moments = if (vdev) |*d| d.moments() else null;
        const lat = try minimax_h3_vae_encode.encode(venc, self.io, gpa, .{
            .d = @constCast(resized),
            .ch = 3,
            .t = 1,
            .h = px_h,
            .w = px_w,
        }, sp, dev_moments);
        defer gpa.free(lat.d);

        const frame_rows = (lat.h / minimax_h3.patch_h) * (lat.w / minimax_h3.patch_w);
        const cond_rows = try gpa.alloc(f32, frame_rows * m.dit.cfg.videoPatchDim());
        errdefer gpa.free(cond_rows);
        minimax_h3.patchifyVideo(cond_rows, lat.d, lat.t, lat.h, lat.w);

        return .{
            .merged = enc.merged,
            .deepstack = enc.deepstack,
            .grid_h = prep.grid_h,
            .grid_w = prep.grid_w,
            .cond_rows = cond_rows,
            .lat_h = lat.h,
            .lat_w = lat.w,
        };
    }

    /// The BigVGAN decode on the device, or false when this backend or checkpoint
    /// cannot take it and the caller should run the host reference.
    ///
    /// The permuted-weight session is built LAZILY and cached: it is 135 MB of
    /// host memory and a pass over ~250 MB of f32 conv weights, which a render
    /// that never reaches the audio stage should not pay. The per-shape workspace
    /// is small (a few MB) and is built per decode.
    ///
    /// A device failure other than cancellation falls back rather than
    /// propagating: the host reference is pinned against ComfyUI and produces the
    /// same audio, just slower. Cancellation is the caller's own stop and must
    /// unwind.
    fn decodeAudioOnDevice(
        self: *Session,
        gpa: std.mem.Allocator,
        m: *MiniMaxH3Models,
        out: []f32,
        z: []const f32,
        t: usize,
    ) !bool {
        if (std.c.getenv("TP_AUDIO_CPU") != null) return false;
        if (!minimax_h3_audio_cuda.supported(&m.audio.?)) return false;
        const be = self.cu_be orelse return self.decodeAudioVk(m, gpa, out, z, t);
        if (m.audio_cu == null) {
            m.audio_cu = minimax_h3_audio_cuda.Session.init(gpa, &m.audio.?) catch |err| {
                std.log.warn("minimax_h3_audio_cuda: session build failed ({t}), decoding on the CPU", .{err});
                return false;
            };
        }
        var ws = minimax_h3_audio_cuda.Workspace.init(be, &m.audio.?, t) catch |err| {
            std.log.warn("minimax_h3_audio_cuda: workspace ({d} MB) failed ({t}), decoding on the CPU", .{
                minimax_h3_audio_cuda.Workspace.bytesFor(&m.audio.?, t) >> 20, err,
            });
            return false;
        };
        defer ws.deinit(be);
        // No cancel handle: `decodeClip` is a stage API and takes none, so the
        // video decode beside this one is uncancellable too. The audio decode is
        // now ~75 ms, so it is the video side that would be worth wiring.
        minimax_h3_audio_cuda.decode(&m.audio.?, &m.audio_cu.?, be, &ws, gpa, out, z, t, null) catch |err| {
            if (err == error.Canceled) return err;
            std.log.warn("minimax_h3_audio_cuda: decode failed ({t}), decoding on the CPU", .{err});
            return false;
        };
        return true;
    }

    /// The Vulkan arm of `decodeAudioDevice`, same fall-back-to-CPU contract: the
    /// session is host prep and shared, only the workspace and the kernels differ.
    fn decodeAudioVk(
        self: *Session,
        m: *MiniMaxH3Models,
        gpa: std.mem.Allocator,
        out: []f32,
        z: []const f32,
        t: usize,
    ) !bool {
        const gc = self.gpu_ctx orelse return false;
        if (m.audio_cu == null) {
            m.audio_cu = minimax_h3_audio_gpu.Session.init(gpa, &m.audio.?) catch |err| {
                std.log.warn("minimax_h3_audio_gpu: session build failed ({t}), decoding on the CPU", .{err});
                return false;
            };
        }
        var ws = minimax_h3_audio_gpu.Workspace.init(gc, gpa, &m.audio.?, t) catch |err| {
            std.log.warn("minimax_h3_audio_gpu: workspace failed ({t}), decoding on the CPU", .{err});
            return false;
        };
        defer ws.deinit(gc);
        minimax_h3_audio_gpu.decode(&m.audio.?, &m.audio_cu.?, gc, &ws, gpa, out, z, t, null) catch |err| {
            if (err == error.Canceled) return err;
            std.log.warn("minimax_h3_audio_gpu: decode failed ({t}), decoding on the CPU", .{err});
            return false;
        };
        return true;
    }

    /// Planar f32 in [0, 1] -> interleaved RGB8, frames back to back, one decoded
    /// window at a time. The frame index the run starts at is where it lands, so the
    /// clip assembles in place and the whole-clip f32 volume never exists.
    const Rgb8Sink = struct {
        rgb: []u8,
        plane: usize,
        chans: usize,

        fn sink(self: *Rgb8Sink) minimax_h3_vae.FrameSink {
            return .{ .ctx = @ptrCast(self), .call = call };
        }

        fn call(ctx: *anyopaque, run: []const f32, first: usize, n: usize) anyerror!void {
            const self: *Rgb8Sink = @ptrCast(@alignCast(ctx));
            const pl = self.plane;
            for (0..n) |f| {
                const dst = self.rgb[(first + f) * pl * 3 ..][0 .. pl * 3];
                for (0..pl) |i| {
                    inline for (0..3) |c| {
                        const v = run[(c * n + f) * pl + i];
                        dst[i * 3 + c] = @intFromFloat(@round(std.math.clamp(v, 0.0, 1.0) * 255.0));
                    }
                }
            }
        }
    };

    /// A non-finite device window reruns the video decode at the next wider dtype under
    /// `auto`, and is `error.NonFiniteActivation` under an explicit one.
    pub fn decodeClip(
        self: *Session,
        gpa: std.mem.Allocator,
        latent: []const f32,
        shape: LatentShape,
        progress: ?*std.Io.Writer,
    ) !Clip {
        while (true) {
            const act = self.actFor(.vae);
            return self.decodeClipAt(gpa, latent, shape, progress, act) catch |err| {
                if (err != error.GpuDecodeNonFinite) return err;
                self.last_failure = .{ .component = .vae, .act = act };
                const wider = self.widen(.vae, act) orelse return error.NonFiniteActivation;
                try note(progress, "{f}; rerunning the video decode at {t}\n", .{ self.last_failure.?, wider });
                continue;
            };
        }
    }

    /// MiniMax-H3-Image's decode: the reference's still path, one frame through
    /// the single-frame ViT in spatial tiles, then the ImageNet finalize. The
    /// latent statistics are the VAE's own (`VideoDecoder.latents_mean`).
    fn decodeH3Image(self: *Session, latent: []const f32, lat_h: usize, lat_w: usize, progress: ?*std.Io.Writer, act: Act) !Image {
        const gpa = self.gpa;
        const io = self.io;
        const m = &self.models.minimax_h3_image;
        const vcfg = m.vae.cfg;
        if (latent.len != vcfg.in_channels * lat_h * lat_w) return error.LatentSizeMismatch;
        self.setMemTag(.vae);
        try note(progress, "decoding latent...\n", .{});
        const t0 = std.Io.Clock.real.now(io).nanoseconds;

        // Sized for one tile, which is all the volume decode ever sees.
        const sp: minimax_h3_vae.Spatial = .{ .ratio = vcfg.patch };
        const cells = sp.tile / sp.ratio;
        var dev: ?DeviceVolume = null;
        defer if (dev) |*d| d.deinit();
        var vdev: ?VkVolume = null;
        defer if (vdev) |*d| d.deinit();
        const tiles = try minimax_h3_vae.tileCount(sp, gpa, vcfg, lat_h, lat_w);
        if (self.cu_be) |b| {
            if (minimax_h3_vae_cuda.supported(&m.vae)) dev = try DeviceVolume.init(b, gpa, &m.vae, 1, @min(lat_h, cells), @min(lat_w, cells), act, tiles);
        } else if (self.gpu_ctx) |gc| {
            if (minimax_h3_vae_gpu.supported(&m.vae)) vdev = try VkVolume.init(gc, gpa, &m.vae, 1, @min(lat_h, cells), @min(lat_w, cells), act, tiles);
        }

        const s = minimax_h3_vae.outputShape(vcfg, 1, lat_h, lat_w);
        const planar = try gpa.alloc(f32, vcfg.out_channels * s.height * s.width);
        defer gpa.free(planar);
        try minimax_h3_vae.decodeTiled(&m.vae, io, gpa, sp, planar, latent, 1, lat_h, lat_w, if (dev) |*d| d.volume() else if (vdev) |*d| d.volume() else null);
        minimax_h3_vae.finalizePixels(planar, vcfg.out_channels, s.height * s.width);
        try note(progress, "decoded in {d:.1}s\n", .{@as(f64, @floatFromInt(std.Io.Clock.real.now(io).nanoseconds - t0)) / 1e9});
        return .{
            .rgb = try image.planarUnitToRgb8(gpa, planar, s.width, s.height),
            .width = s.width,
            .height = s.height,
        };
    }

    fn decodeClipAt(
        self: *Session,
        gpa: std.mem.Allocator,
        latent: []const f32,
        shape: LatentShape,
        progress: ?*std.Io.Writer,
        act: Act,
    ) !Clip {
        const io = self.io;
        if (self.family() != .minimax_h3) return error.FamilyIsNotVideo;
        const m = &self.models.minimax_h3;
        const audio_shape = shape.audio orelse return error.FamilyIsNotVideo;
        if (latent.len != shape.elems()) return error.LatentSizeMismatch;

        const vcfg = m.vae.cfg;
        // The VAE's spatial patch and the DiT's latent grid have to agree, or the
        // clip decodes at a resolution the denoiser never sampled.
        if (shape.channels != vcfg.in_channels) return error.LatentSizeMismatch;

        self.setMemTag(.vae);
        try note(progress, "decoding video...\n", .{});
        const t0 = std.Io.Clock.real.now(io).nanoseconds;

        // The TEMPORALLY CHUNKED decode, not a whole-volume one: 2 latent frames
        // are 5 pixel frames, not 8, and the windows are blended. A whole-volume
        // decode would hand back a clip of the wrong length.
        const tp: minimax_h3_vae.Temporal = .{ .ratio_t = vcfg.patch_t };
        const out_shape = minimax_h3_vae.outputShape(vcfg, shape.t, shape.h, shape.w);
        const frames = tp.outputFrames(shape.t);

        // The device window decode, when this backend and VAE support it. Once
        // the trunk moved to the device this WAS the render: 420 s of a 460 s
        // decode at 256x256.
        var dev: ?DeviceVolume = null;
        defer if (dev) |*d| d.deinit();
        if (self.cu_be) |b| {
            if (std.c.getenv("TP_VAE_NAIVE") != null) minimax_h3_vae_cuda.force_naive_attn = true;
            if (std.c.getenv("TP_VAE_MAG") != null) minimax_h3_vae_cuda.dbg_mag = true;
            if (minimax_h3_vae_cuda.supported(&m.vae)) {
                // Sized for one TILE, not one window: the spatial tiling is what
                // the volume decode actually sees, and every tile is
                // `tile / patch` latent cells per axis (or the whole axis when
                // it is smaller than a tile). Sizing for the window instead
                // makes every tile miss the session's shape and fall back to the
                // host, which is a silent 100x.
                const sp: minimax_h3_vae.Spatial = .{ .ratio = vcfg.patch };
                const cells = sp.tile / sp.ratio;
                const win = @min(tp.chunkSize() + tp.tokenOverlap(), shape.t + tp.plan(shape.t).pad_tokens);
                dev = try DeviceVolume.init(b, gpa, &m.vae, win, @min(shape.h, cells), @min(shape.w, cells), act, try minimax_h3_vae.tileCount(sp, gpa, vcfg, shape.h, shape.w));
            }
        }
        var vdev: ?VkVolume = null;
        defer if (vdev) |*d| d.deinit();
        if (dev == null) {
            if (self.gpu_ctx) |gc| {
                if (std.c.getenv("TP_VAE_NAIVE") != null) minimax_h3_vae_gpu.force_naive_attn = true;
                if (minimax_h3_vae_gpu.supported(&m.vae)) {
                    const sp: minimax_h3_vae.Spatial = .{ .ratio = vcfg.patch };
                    const cells = sp.tile / sp.ratio;
                    const win = @min(tp.chunkSize() + tp.tokenOverlap(), shape.t + tp.plan(shape.t).pad_tokens);
                    vdev = try VkVolume.init(gc, gpa, &m.vae, win, @min(shape.h, cells), @min(shape.w, cells), act, try minimax_h3_vae.tileCount(sp, gpa, vcfg, shape.h, shape.w));
                }
            }
        }
        // The VAE and the DiT compute the clip length independently; if they ever
        // disagree the render has more or fewer frames than the model generated.
        std.debug.assert(frames == self.pixelFrames(shape));
        // Straight to RGB8 as each window finishes, rather than assembling the
        // whole clip as planar f32 and converting at the end: that volume is
        // 2.1 GB at 15 seconds of 512x768 against 427 MB for the same clip in 8
        // bits, and it is alive for the entire decode.
        const plane = out_shape.height * out_shape.width;
        const rgb = try gpa.alloc(u8, frames * plane * 3);
        errdefer gpa.free(rgb);
        var to_rgb: Rgb8Sink = .{ .rgb = rgb, .plane = plane, .chans = vcfg.out_channels };
        try minimax_h3_vae.decodeTemporalTo(
            &m.vae,
            io,
            gpa,
            tp,
            to_rgb.sink(),
            latent[0..shape.audioOffset()],
            shape.t,
            shape.h,
            shape.w,
            if (dev) |*d| d.volume() else if (vdev) |*d| d.volume() else null,
        );

        const t_vid = std.Io.Clock.real.now(io).nanoseconds;
        try note(progress, "video decoded in {d:.1}s, decoding audio...\n", .{
            @as(f64, @floatFromInt(t_vid - t0)) / 1e9,
        });
        const samples = audio_shape.t * m.audio.?.upsampleFactor();
        const audio = try gpa.alloc(f32, samples * minimax_h3_audio.stereo);
        errdefer gpa.free(audio);
        const zaudio = latent[shape.audioOffset()..];
        if (std.c.getenv("TP_AUDIO_MAG") != null) {
            // Whether the vocoder's INPUT is sane, and nothing more. It is a bad
            // proxy for the audio LEVEL: this moves 0.327 -> 0.395 across a 35 dB
            // swing in the rendered output, because the level is conditioned by
            // the prompt's audio description rather than by the latent's norm.
            var acc: f64 = 0;
            var peak: f64 = 0;
            for (zaudio) |v| {
                acc += @as(f64, v) * v;
                peak = @max(peak, @abs(@as(f64, v)));
            }
            try note(progress, "[audio] latent rms {d:.4} peak {d:.4} over {d} elems\n", .{
                @sqrt(acc / @as(f64, @floatFromInt(zaudio.len))), peak, zaudio.len,
            });
        }
        if (!try self.decodeAudioOnDevice(gpa, m, audio, zaudio, audio_shape.t)) {
            try minimax_h3_audio.decode(&m.audio.?, io, gpa, audio, zaudio, audio_shape.t);
        }

        try note(progress, "decoded in {d:.1}s\n", .{
            @as(f64, @floatFromInt(std.Io.Clock.real.now(io).nanoseconds - t0)) / 1e9,
        });

        return .{
            .rgb = rgb,
            .frames = frames,
            .width = out_shape.width,
            .height = out_shape.height,
            .fps_num = minimax_h3.fps,
            .audio = audio,
            .audio_channels = minimax_h3_audio.stereo,
            .audio_sample_rate = minimax_h3_audio.sample_rate,
        };
    }

    /// Stage 3, latent -> pixels on the resident VAE: denormalize onto a copy, then
    /// decode through the `decodePlanar` ladder (`VaeDecode` overrides it). `latent` is
    /// planar `[c][lat_h][lat_w]` and is not modified. Device allocations are tagged
    /// `.vae` for the VRAM meter.
    pub fn decode(
        self: *Session,
        latent: []const f32,
        lat_h: usize,
        lat_w: usize,
        o: DecodeOptions,
        progress: ?*std.Io.Writer,
    ) !Image {
        if (self.family().isAutoregressive()) return error.AutoregressiveFamily;
        const gpa = self.gpa;
        const io = self.io;
        // The decode grows the backend's shared scratch to its own size. Held, it sits
        // under the next image's sampling, outside the working set that image measured.
        const mark = self.scratchMark();
        defer self.releaseScratchGrown(mark);

        // Not built yet: H3 decodes through TWO VAEs, a ViT3D
        // video one and a BigVGAN audio one, and returns a `Clip` rather than an
        // `Image`. Neither is loaded, so refuse by name rather than fall through
        // to a decoder that would read this latent as a still.
        if (self.family() == .minimax_h3) return error.FamilyNotImplemented;
        if (self.family() == .minimax_h3_image) {
            while (true) {
                const act = self.actFor(.vae);
                return self.decodeH3Image(latent, lat_h, lat_w, progress, act) catch |err| {
                    if (err != error.GpuDecodeNonFinite) return err;
                    self.last_failure = .{ .component = .vae, .act = act };
                    const wider = self.widen(.vae, act) orelse return error.NonFiniteActivation;
                    try note(progress, "{f}; rerunning the decode at {t}\n", .{ self.last_failure.?, wider });
                    continue;
                };
            }
        }

        // The SD family differs from krea2 only in its normalization, its
        // AutoencoderKL takes `z / scaling_factor`, where Wan's is per-channel
        // (mean, std), and in which decoder the ladder below drives. Both arms
        // end up in `decodePlanar`, so the whole-image -> reclaim -> GPU-tiled ->
        // CPU-tiled recovery is shared.
        //
        // Keep the SD arm inside the ladder. At 1024x1536 the decoder wants 3 x 1.5 GiB
        // of activations, so with a resident LLM or another process on the card it will
        // not fit, and returning early instead surfaces either as `DeviceOutOfMemory`
        // or, once the OOM ladder has freed memory an in-flight kernel still referenced,
        // as a post-OOM stream fault at the next `cuMemcpyHtoD`
        // (`CUDA_ERROR_ILLEGAL_ADDRESS`, i.e. `error.CudaError`).
        // `recoverableDecodeErr` names that exact case.
        if (self.sd()) |m| {
            const ch = m.unet.cfg.channels;
            if (latent.len != ch * lat_h * lat_w) return error.LatentSizeMismatch;
            self.setMemTag(.vae);
            // Denormalize onto a copy: `decode` must not modify the caller's latent
            // (a caller holding it for a drift curve would otherwise have it
            // silently rescaled, there is a test for it).
            const x = try gpa.dupe(f32, latent);
            defer gpa.free(x);
            const inv = 1.0 / m.vae.cfg.scaling_factor;
            for (x) |*v| v.* *= inv;
            try note(progress, "decoding latent...\n", .{});
            const dec_start = std.Io.Clock.real.now(io);
            const planar = try self.decodeDialed(&m.vae, x, lat_h, lat_w, o, progress);
            defer gpa.free(planar);
            try note(progress, "decoded in {d:.1}s\n", .{@as(f64, @floatFromInt(std.Io.Clock.real.now(io).nanoseconds - dec_start.nanoseconds)) / 1e9});
            const width = lat_w * 8;
            const height = lat_h * 8;
            return .{
                .rgb = try image.planarF32ToRgb8(gpa, planar, width, height),
                .width = width,
                .height = height,
            };
        }

        // SenseNova has no VAE. The canvas already IS the image, so the whole of
        // "decode" is the [-1, 1] to RGB8 mapping, and `decodePlanar`'s
        // whole-image -> reclaim -> tiled ladder has nothing to recover from.
        if (self.family() == .sensenova) {
            if (latent.len != sensenova.latent_channels * lat_h * lat_w) return error.LatentSizeMismatch;
            const rgb = try gpa.alloc(u8, lat_h * lat_w * 3);
            errdefer gpa.free(rgb);
            sensenova.canvasToRgb(rgb, latent, lat_h * lat_w);
            return .{ .rgb = rgb, .width = lat_w, .height = lat_h };
        }

        // Beers has no VAE either: each latent cell is a 16x16 RGB tile.
        if (self.family() == .beers) {
            const cells = lat_h * lat_w;
            if (latent.len != beers.cell_dim * cells) return error.LatentSizeMismatch;
            const x = try gpa.alloc(f32, latent.len);
            defer gpa.free(x);
            beers.cellsFromPlanar(x, latent, cells);
            const planar = try gpa.alloc(f32, latent.len);
            defer gpa.free(planar);
            beers.statePlanar(planar, x, lat_h, lat_w);
            const w = lat_w * beers.cell_px;
            const h = lat_h * beers.cell_px;
            return .{ .rgb = try image.planarF32ToRgb8(gpa, planar, w, h), .width = w, .height = h };
        }

        // Mage-Flow. `latent_formats.Flux2.process_out` is the IDENTITY, so there
        // is no denormalization at all, and the codec does not tile: its heavy
        // half is per latent cell and is banded inside `mage_vae.decode`, so a
        // whole-image decode is already bounded. `decodePlanar`'s ladder would
        // have nothing to recover from and its tiles would cut the CoD decoder's
        // 32x32 attention windows.
        // MOSS-Image renders into the same latent and takes either codec too.
        if (self.mageVae()) |vae| {
            if (latent.len != mageflow.channels * lat_h * lat_w) return error.LatentSizeMismatch;
            self.setMemTag(.vae);
            try note(progress, "decoding latent...\n", .{});
            const dec_start = std.Io.Clock.real.now(io);
            const width = lat_w * mage_vae.spatial_scale;
            const height = lat_h * mage_vae.spatial_scale;
            const out: Image = switch (vae.*) {
                .distilled => |*v| blk: {
                    const z = try planarToInterleaved(gpa, latent, mageflow.channels, lat_h * lat_w);
                    defer gpa.free(z);
                    if (std.c.getenv("TP_VAE_MAG") != null) mage_vae_dev.mag.on = true;
                    self.dials.getPtr(.vae).setDial(o.vae_act);
                    // A non-finite device decode reruns at the next wider dtype under
                    // `auto`, and is `error.NonFiniteActivation` under an explicit one.
                    const rgb_f32 = while (true) {
                        const act = self.actFor(.vae);
                        const got = if (self.cu_be) |b|
                            try mage_vae_cuda.decode(v, b, io, gpa, z, lat_h, lat_w, act, o.cancel)
                        else if (self.gpu_ctx) |gc| vk: {
                            if (conv_gpu.needsRepack(gc)) try v.repackConvs(gpa);
                            break :vk try mage_vae_gpu.decode(v, gc, io, gpa, z, lat_h, lat_w, act, o.cancel);
                        } else break try v.decode(io, gpa, z, lat_h, lat_w);
                        if (precision.allFinite(got) and !precision.injected(.vae, act)) break got;
                        gpa.free(got);
                        self.last_failure = .{ .component = .vae, .act = act };
                        const wider = self.widen(.vae, act) orelse return error.NonFiniteActivation;
                        try note(progress, "{f}; rerunning the decode at {t}\n", .{ self.last_failure.?, wider });
                    };
                    defer gpa.free(rgb_f32);
                    break :blk .{
                        .rgb = try image.interleavedF32ToRgb8(gpa, rgb_f32, width, height),
                        .width = width,
                        .height = height,
                    };
                },
                // The anchor is an ordinary `AutoencoderKL` once the 2x2 fold is
                // undone, so it takes `decodePlanar`'s whole ladder (free VRAM and
                // retry, GPU tiles, CPU tiles) rather than the distilled codec's
                // single banded pass. The fold is host work on a latent-sized
                // buffer, which is why no device arm needs to know about it.
                .anchor => |*v| blk: {
                    const pl = v.packed_latent orelse return error.LatentSizeMismatch;
                    const x = try pl.unpack(gpa, latent, lat_h, lat_w, v.cfg.z_channels);
                    defer gpa.free(x);
                    const planar = try self.decodeDialed(v, x, lat_h * sd_vae.PackedLatent.fold, lat_w * sd_vae.PackedLatent.fold, o, progress);
                    defer gpa.free(planar);
                    break :blk .{
                        .rgb = try image.planarF32ToRgb8(gpa, planar, width, height),
                        .width = width,
                        .height = height,
                    };
                },
            };
            try note(progress, "decoded in {d:.1}s\n", .{@as(f64, @floatFromInt(std.Io.Clock.real.now(io).nanoseconds - dec_start.nanoseconds)) / 1e9});
            return out;
        }

        if (self.family() == .zimage) {
            const m = self.zi();
            if (latent.len != zimage.latent_channels * lat_h * lat_w) return error.LatentSizeMismatch;
            self.setMemTag(.vae);
            // Denormalize onto a copy (`decode` must not modify the caller's latent).
            // `latent_formats.Flux.process_out` is `z / scale + SHIFT`, the shift
            // term has no SD analogue, and dropping it decodes a latent offset by
            // 0.116, which is a plausible image with a colour cast rather than an error.
            const x = try gpa.dupe(f32, latent);
            defer gpa.free(x);
            const inv = 1.0 / m.vae.cfg.scaling_factor;
            for (x) |*v| v.* = v.* * inv + m.vae.cfg.shift_factor;
            try note(progress, "decoding latent...\n", .{});
            const dec_start = std.Io.Clock.real.now(io);
            const planar = try self.decodeDialed(&m.vae, x, lat_h, lat_w, o, progress);
            defer gpa.free(planar);
            try note(progress, "decoded in {d:.1}s\n", .{@as(f64, @floatFromInt(std.Io.Clock.real.now(io).nanoseconds - dec_start.nanoseconds)) / 1e9});
            const width = lat_w * 8;
            const height = lat_h * 8;
            return .{
                .rgb = try image.planarF32ToRgb8(gpa, planar, width, height),
                .width = width,
                .height = height,
            };
        }

        // Fibo 1.5: the Wan 2.2 TI2V VAE on the same ladder, at its own latent statistics.
        if (self.family() == .fibo) {
            const vae = &self.models.fibo.vae;
            const c = fibo.channels;
            if (latent.len != c * lat_h * lat_w) return error.LatentSizeMismatch;
            self.setMemTag(.vae);
            const x = try gpa.dupe(f32, latent);
            defer gpa.free(x);
            const plane = lat_h * lat_w;
            for (0..c) |ch| for (x[ch * plane ..][0..plane]) |*val| {
                val.* = val.* * fibo.latents_std[ch] + fibo.latents_mean[ch];
            };
            try note(progress, "decoding latent...\n", .{});
            const dec_start = std.Io.Clock.real.now(io);
            const planar = try self.decodeDialed(vae, x, lat_h, lat_w, o, progress);
            defer gpa.free(planar);
            try note(progress, "decoded in {d:.1}s\n", .{@as(f64, @floatFromInt(std.Io.Clock.real.now(io).nanoseconds - dec_start.nanoseconds)) / 1e9});
            const width = lat_w * vae.scale();
            const height = lat_h * vae.scale();
            if (planar.len != 3 * width * height) return error.LatentSizeMismatch;
            return .{ .rgb = try image.planarF32ToRgb8(gpa, planar, width, height), .width = width, .height = height };
        }

        // The Wan 2.2 layout at 16x, on the same ladder, but its own latent format
        // and an alpha plane: a transparent render is the point of the RGBA decoder.
        if (self.family() == .qwen_image21) {
            const vae = &self.models.qwen_image21.vae;
            const c = qwen_image21.latent_channels;
            if (latent.len != c * lat_h * lat_w) return error.LatentSizeMismatch;
            self.setMemTag(.vae);
            const x = try gpa.dupe(f32, latent);
            defer gpa.free(x);
            const plane = lat_h * lat_w;
            for (0..c) |ch| for (x[ch * plane ..][0..plane]) |*val| {
                val.* = val.* * qwen_image21.latents_std[ch] + qwen_image21.latents_mean[ch];
            };
            try note(progress, "decoding latent...\n", .{});
            const dec_start = std.Io.Clock.real.now(io);
            const planar = try self.decodeDialed(vae, x, lat_h, lat_w, o, progress);
            defer gpa.free(planar);
            try note(progress, "decoded in {d:.1}s\n", .{@as(f64, @floatFromInt(std.Io.Clock.real.now(io).nanoseconds - dec_start.nanoseconds)) / 1e9});
            const width = lat_w * vae.scale();
            const height = lat_h * vae.scale();
            const px = width * height;
            if (planar.len != vae.outChannels() * px) return error.LatentSizeMismatch;
            const rgb = try image.planarF32ToRgb8(gpa, planar[0 .. 3 * px], width, height);
            errdefer gpa.free(rgb);
            const alpha = if (vae.outChannels() == 4) try image.planarF32ToU8(gpa, planar[3 * px ..]) else null;
            return .{ .rgb = rgb, .alpha = alpha, .width = width, .height = height };
        }

        if (latent.len != wan_vae.latent_channels * lat_h * lat_w) return error.LatentSizeMismatch;

        // Anima shares this whole arm with krea2, and that is a fact about the
        // checkpoints rather than a convenience: its bundled `first_stage_model.*` is
        // byte-for-byte the stock Qwen-Image VAE, which is shape-for-shape krea2's
        // Wan 2.1 decoder, and its `latent_format` is `Wan21`, the same
        // `latents_mean`/`latents_std` this denormalization applies. Only the model
        // pointer differs.
        const wan: *wan_vae.Decoder = switch (self.models) {
            .krea2 => |*m| &m.vae,
            .anima => |*m| &m.vae,
            else => unreachable,
        };

        // Device allocations here (VAE weights + decode scratch) are tagged VAE.
        // NO evictWeights, the DiT stays resident for the next queued image;
        // under a tight budget the backend's LRU cache streams the overflow
        // reactively.
        self.setMemTag(.vae);

        // Denormalize onto a copy rather than in place: `generate` is done with
        // its latent by now, but a caller driving the stages itself may not be,
        // and silently rescaling their buffer would be a trap. ~2 MB at 1120x1680.
        const x = try gpa.dupe(f32, latent);
        defer gpa.free(x);
        {
            const plane = lat_h * lat_w;
            for (0..wan_vae.latent_channels) |c| {
                for (x[c * plane ..][0..plane]) |*val| {
                    val.* = val.* * wan_vae.latents_std[c] + wan_vae.latents_mean[c];
                }
            }
        }
        try note(progress, "decoding latent...\n", .{});
        const dec_start = std.Io.Clock.real.now(io);
        const planar = try self.decodeDialed(wan, x, lat_h, lat_w, o, progress);
        defer gpa.free(planar);
        try note(progress, "decoded in {d:.1}s\n", .{@as(f64, @floatFromInt(std.Io.Clock.real.now(io).nanoseconds - dec_start.nanoseconds)) / 1e9});

        const width = lat_w * 8;
        const height = lat_h * 8;
        return .{ .rgb = try image.planarF32ToRgb8(gpa, planar, width, height), .width = width, .height = height };
    }

    /// Decode an already-denormalized planar `[c][lat_h][lat_w]` latent to planar
    /// `[3][8*lat_h][8*lat_w]` pixels, through the adaptive ladder: whole-image
    /// (fastest, seamless) -> free VRAM and retry -> GPU tiling (bounded footprint)
    /// -> CPU tiling (the floor that cannot OOM). `v` is the family's adapter
    /// (`KreaVae` / `SdVae`), which supplies the per-backend tile context, the
    /// peak-VRAM estimate and the tile geometry, a whole-image decode is just a
    /// single tile covering the whole latent, so nothing else here is
    /// family-specific. Caller frees the result.
    /// `cpu_on_nonfinite` false returns a non-finite GPU decode as
    /// `error.GpuDecodeNonFinite` rather than rerunning it on the CPU tier.
    fn decodePlanar(
        self: *Session,
        v: anytype,
        x: []const f32,
        lat_h: usize,
        lat_w: usize,
        o: DecodeOptions,
        progress: ?*std.Io.Writer,
        cpu_on_nonfinite: bool,
    ) ![]f32 {
        const gpa = self.gpa;
        const io = self.io;
        // The whole-image decode is fastest and seamless, but its peak VRAM, in
        // particular the O(seq²) mid-block attention scores plane, grows with
        // image area and OOMs on large images. When it won't fit we decode in
        // overlapping tiles (bounded footprint, feather-blended seams) on the GPU
        // rather than crawling on the CPU; only if even a tile can't fit do we
        // drop to a CPU tiled decode. See models/vae_tiled.zig.
        const tp = v.tiling();
        // Decode-path override (o.vae_decode). `force_cpu` short-circuits every
        // backend to CPU tiling; `skip_whole` starts at GPU tiling (no whole-image
        // attempt). `auto`/`whole` leave both false, whole-image is already the
        // first attempt, so the two behave identically.
        const force_cpu = o.vae_decode == .cpu_tiled;
        const skip_whole = o.vae_decode == .gpu_tiled or o.vae_decode == .cpu_tiled;
        if (force_cpu) {
            try note(progress, "vae decode: tiling on CPU (forced)\n", .{});
            const saved = ops.matmul.gpu_dispatch;
            ops.matmul.gpu_dispatch = null;
            defer ops.matmul.gpu_dispatch = saved;
            var ct = try v.cpuCtx(gpa, io, o.cancel);
            defer ct.deinit(gpa);
            return vae_tiled.decode(gpa, io, x, lat_h, lat_w, tp, ct, @TypeOf(ct).call);
        }
        if (self.cu_be) |b| {
            const wt = v.cudaCtx(b, o.cancel);
            const Whole = @TypeOf(wt);
            // Attempt ladder, whole-image (fastest, seamless) -> GPU tiling
            // (bounded footprint) -> CPU (guaranteed). Before EACH GPU retry free
            // JUST ENOUGH VRAM and try again, keeping the rest resident so we
            // reload as little as possible: drop LRU weights from THIS backend's
            // own cache first (the denoiser, dead for the rest of this image,
            // re-streams next image), and only when that can't cover the deficit
            // reach into the chat LLM's context. The freed amount escalates so a
            // big deficit converges in a few retries. OOM can arrive as
            // DeviceOutOfMemory OR as a cuBLASLt / cuDNN out-of-workspace error OR
            // as a post-OOM stream fault (see recoverableDecodeErr).
            // (skip_whole jumps straight to tiling.)
            try note(progress, "vae decode: mode={s} pinned={d}MB streamed={d}MB free={d}MB\n", .{
                @tagName(o.vae_decode), b.pinnedWeightBytes() >> 20, b.evictableWeightBytes() >> 20, b.ctx.freeMiB(),
            });
            var want: u64 = reclaim_chunk;
            // The first attempt's peak activation VRAM. CUDA never materializes the
            // mid-block scores plane, cuDNN's fused SDPA under `.libs`, `be.attn`'s
            // online softmax otherwise. Tiled decode's first attempt is one tile, so
            // estimate at the tile size when skip_whole.
            const est = if (skip_whole) v.estimate(tp.tile, tp.tile, false) else v.estimate(lat_h, lat_w, false);
            var rec = DecodeReclaim.init(o.reclaim, est);
            // PROACTIVE pre-free to free ≥ 110% of the estimate, avoids burning full
            // failed decodes just to discover the deficit (the reactive loops below
            // still catch any shortfall, since the estimate can't see the opaque
            // cuBLASLt/cuDNN conv workspace).
            {
                const target = est + est / 10; // 110%
                // Unknown free VRAM: skip the proactive reclaim rather than read it
                // as zero and evict the whole cache. The reactive loops below still
                // catch a real shortfall, at the cost of one failed decode.
                if (b.ctx.memGetInfo()) |mi| {
                    try note(progress, "vae decode: est peak {d}MB, want free ≥ {d}MB (have {d}MB)\n", .{ est >> 20, target >> 20, mi.free >> 20 });
                    if (mi.free < target) _ = try rec.free(b, progress, io, target - mi.free, "to pre-free");
                } else {
                    try note(progress, "vae decode: est peak {d}MB, free VRAM unknown → no pre-reclaim\n", .{est >> 20});
                }
            }
            // A non-finite decode is an overflow at this dtype, not a memory shortage:
            // freeing VRAM or tiling reruns it, so it leaves the GPU tiers at once.
            gpu: {
                // Phase 1: whole-image with incremental eviction.
                if (!skip_whole) {
                    var round: usize = 0;
                    while (round < max_reclaim_rounds) : (round += 1) {
                        // What the attempt really reaches is the receipt for the
                        // estimate, on success and at the OOM alike.
                        b.resetUsedPeak();
                        if (finiteDecode(gpa, Whole.call(wt, gpa, io, x, lat_h, lat_w))) |p| {
                            try note(progress, "vae decode: whole-image peak {d}MB held, {d}MB of it weights (est {d}MB beyond them)\n", .{
                                b.usedPeak() >> 20, self.cachedWeightBytes() >> 20, est >> 20,
                            });
                            return p;
                        } else |err| if (err == error.GpuDecodeNonFinite) {
                            try note(progress, "vae decode: non-finite output (overflow at this activation dtype)\n", .{});
                            if (!cpu_on_nonfinite) return error.GpuDecodeNonFinite;
                            break :gpu;
                        } else if (!recoverableDecodeErr(err)) return err else try note(progress, "vae decode: whole-image OOM ({t}) at {d}MB held → freeing VRAM\n", .{ err, b.usedPeak() >> 20 });
                        if (try rec.free(b, progress, io, want, "for the whole image") == 0) break; // nothing left -> tile
                        want *|= 2;
                    }
                }
                // Phase 2: GPU tiling (bounded) with the same incremental eviction,
                // after the denoiser is evicted a tile easily fits, and it's far faster
                // than the CPU floor below.
                {
                    var tiles = tp;
                    var round: usize = 0;
                    while (round < max_reclaim_rounds) : (round += 1) {
                        try note(progress, "vae decode: tiling on GPU ({d}² latent tiles)\n", .{tiles.tile});
                        if (finiteDecode(gpa, vae_tiled.decode(gpa, io, x, lat_h, lat_w, tiles, wt, Whole.call))) |p| {
                            return p;
                        } else |err| if (err == error.GpuDecodeNonFinite) {
                            try note(progress, "vae decode: non-finite output (overflow at this activation dtype)\n", .{});
                            if (!cpu_on_nonfinite) return error.GpuDecodeNonFinite;
                            break :gpu;
                        } else if (!recoverableDecodeErr(err)) return err else try note(progress, "vae decode: GPU tiling ran out of VRAM ({t}) → freeing VRAM\n", .{err});
                        if (try rec.free(b, progress, io, want, "for tiling") == 0) {
                            tiles = smallerTiles(tiles) orelse break; // nothing left -> CPU
                            round = 0;
                            continue;
                        }
                        want *|= 2;
                    }
                }
            }
            // Phase 3: CPU tiling, the guaranteed VRAM-can't-OOM floor (slow).
            try note(progress, "vae decode: CPU tiled decode (exact, slow)\n", .{});
            const saved = ops.matmul.gpu_dispatch;
            ops.matmul.gpu_dispatch = null;
            defer ops.matmul.gpu_dispatch = saved;
            var ct = try v.cpuCtx(gpa, io, o.cancel);
            defer ct.deinit(gpa);
            return vae_tiled.decode(gpa, io, x, lat_h, lat_w, tp, ct, @TypeOf(ct).call);
        }
        if (self.gpu_ctx) |gc| {
            const wt = try v.vkCtx(gpa, gc, o.cancel);
            const Whole = @TypeOf(wt);
            // Whole-image decode first. The Vulkan mid-block attention is now
            // query-tiled (flash), so this OOMs only when the conv activation
            // buffers don't fit. On OOM free JUST ENOUGH VRAM and retry, keeping
            // the rest resident: each round drops LRU weights from this context's
            // own cache first (the denoiser), and only when that can't cover it
            // reaches into the chat LLM's context. The freed amount escalates so
            // a large deficit converges fast. If nothing more can be freed, tile
            // on the GPU; if even a tile won't fit, decode on the CPU.
            // (skip_whole jumps straight to tiling.)
            try note(progress, "vae decode: mode={s} free={d}MB\n", .{ @tagName(o.vae_decode), gc.liveVram() >> 20 });
            // The first attempt's peak; Vulkan DOES materialize a band of the
            // scores plane, in f32 (see `sd_vae_gpu.attn`).
            const est = if (skip_whole) v.estimate(tp.tile, tp.tile, true) else v.estimate(lat_h, lat_w, true);
            var rec = DecodeReclaim.init(o.reclaim, est);
            {
                // Proactive pre-free to ~110% of the estimate, so we don't burn a
                // full failed decode just to find the deficit.
                const target = est + est / 10;
                const free_now = gc.liveVram();
                try note(progress, "vae decode: est peak {d}MB, want free >= {d}MB (have {d}MB)\n", .{ est >> 20, target >> 20, free_now >> 20 });
                if (free_now < target) _ = try rec.free(gc, progress, io, target - free_now, "to pre-free");
            }
            gpu: {
                if (!skip_whole) {
                    var want: u64 = reclaim_chunk;
                    var round: usize = 0;
                    while (round < max_reclaim_rounds) : (round += 1) {
                        gc.resetUsedPeak();
                        if (finiteDecode(gpa, Whole.call(wt, gpa, io, x, lat_h, lat_w))) |p| {
                            try note(progress, "vae decode: whole-image peak {d}MB held, {d}MB of it weights (est {d}MB beyond them)\n", .{
                                gc.usedPeak() >> 20, self.cachedWeightBytes() >> 20, est >> 20,
                            });
                            return p;
                        } else |err| if (err == error.GpuDecodeNonFinite) {
                            try note(progress, "vae decode: non-finite output (overflow at this activation dtype)\n", .{});
                            if (!cpu_on_nonfinite) return error.GpuDecodeNonFinite;
                            break :gpu;
                        } else if (!recoverableDecodeErr(err)) return err else try note(progress, "vae decode: whole-image OOM ({t}) at {d}MB held -> freeing VRAM\n", .{ err, gc.usedPeak() >> 20 });
                        if (try rec.free(gc, progress, io, want, "for the whole image") == 0) break; // nothing left to free -> tile
                        want *|= 2; // escalate so a big deficit converges fast
                    }
                }
                // Phase 2: GPU tiling (bounded) with the same incremental eviction.
                {
                    var tiles = tp;
                    var wnt: u64 = reclaim_chunk;
                    var round: usize = 0;
                    while (round < max_reclaim_rounds) : (round += 1) {
                        try note(progress, "vae decode: tiling on GPU ({d}^2 latent tiles)\n", .{tiles.tile});
                        if (finiteDecode(gpa, vae_tiled.decode(gpa, io, x, lat_h, lat_w, tiles, wt, Whole.call))) |p| {
                            return p;
                        } else |err| if (err == error.GpuDecodeNonFinite) {
                            try note(progress, "vae decode: non-finite output (overflow at this activation dtype)\n", .{});
                            if (!cpu_on_nonfinite) return error.GpuDecodeNonFinite;
                            break :gpu;
                        } else if (!recoverableDecodeErr(err)) return err else try note(progress, "vae decode: GPU tiling ran out of VRAM ({t}) -> freeing VRAM\n", .{err});
                        const got = try rec.free(gc, progress, io, wnt, "for tiling");
                        if (got == 0) {
                            tiles = smallerTiles(tiles) orelse break; // nothing left -> CPU
                            round = 0;
                            continue;
                        }
                        wnt *|= 2;
                    }
                }
            }
            // Phase 3: CPU tiling, the guaranteed VRAM-can't-OOM floor (slow).
            try note(progress, "vae decode: falling back to the CPU tier (exact, slow)\n", .{});
            const saved = ops.matmul.gpu_dispatch;
            ops.matmul.gpu_dispatch = null;
            defer ops.matmul.gpu_dispatch = saved;
            var ct = try v.cpuCtx(gpa, io, o.cancel);
            defer ct.deinit(gpa);
            return vae_tiled.decode(gpa, io, x, lat_h, lat_w, tp, ct, @TypeOf(ct).call);
        }
        // CPU-only: tile once the whole-image scores plane (f32) gets large,
        // so a big image doesn't try to allocate tens of GB of host RAM.
        // (skip_whole, e.g. gpu_tiled with no GPU, forces tiling.)
        var ct = try v.cpuCtx(gpa, io, o.cancel);
        defer ct.deinit(gpa);
        if (!skip_whole and attnPlaneBytes(lat_h, lat_w, 4) < (1 << 30))
            return @TypeOf(ct).call(ct, gpa, io, x, lat_h, lat_w);
        try note(progress, "vae decode: tiling on CPU\n", .{});
        return vae_tiled.decode(gpa, io, x, lat_h, lat_w, tp, ct, @TypeOf(ct).call);
    }

    /// One image. A non-finite output under an `auto` dial reruns the render with
    /// that component one dtype wider (remembered for the session); otherwise it is
    /// `error.NonFiniteActivation`, with `last_failure` saying which, at what and when.
    pub fn generate(self: *Session, opts: Options, progress: ?*std.Io.Writer) !Image {
        self.beginRender(opts);
        if (self.family() == .nemotron_image) return self.generateNemotronImage(opts, progress);
        self.setDials(opts.te_act, opts.dit_act, opts.vae_act);
        self.cfg_lockstep = opts.cfg_lockstep;
        while (true) {
            return self.generateOnce(opts, progress) catch |err| {
                if (err != error.NonFiniteActivation) return err;
                const f = self.last_failure.?;
                const wider = self.widen(f.component, f.act) orelse {
                    try note(progress, "{f}\n", .{f});
                    // The caller is about to fail, and a buffered writer would drop this.
                    if (progress) |w| w.flush() catch {};
                    return err;
                };
                try note(progress, "{f}; rerunning the render with the {s} at {t}\n", .{ f, f.component.label(), wider });
                continue;
            };
        }
    }

    /// The CUDA decode with the LM still resident: the LM lends as many expert banks as
    /// the decoder needs, and one more for each attempt that runs out of VRAM anyway.
    fn decodeBesideLm(self: *Session, be: *cuda.Backend, codes: []const u32, gh: usize, gw: usize, rgb: []u8) !struct { banks: usize, peak: u64, estimate: u64 } {
        const m = &self.models.nemotron_image;
        const lm = &m.cuda_lm.?;
        const n = gh * gw;
        const est = m.decode_need.estimate(&m.decoder, n);
        var need = est;
        var banks: usize = 0;
        while (true) {
            const freed = lm.makeRoom(need);
            if (need != est and freed == 0) return error.DeviceOutOfMemory;
            banks += freed;
            const used0 = be.deviceUsed();
            be.resetUsedPeak();
            if (l24sq_vit_cuda.decode(&m.decoder, be, self.io, self.gpa, codes, gh, gw, rgb)) {
                const peak = be.usedPeak() -| used0;
                m.decode_need.record(n, peak);
                return .{ .banks = banks, .peak = peak, .estimate = est };
            } else |err| {
                if (!recoverableDecodeErr(err) or err == error.GpuDecodeNonFinite) return err;
                std.log.warn("[vram] nemotron_image: the decode ran out of VRAM ({t}); lending it more expert banks", .{err});
                need = (be.freeMiB() << 20) + (1 << 30);
            }
        }
    }

    /// What every image does before its first device op. A session is reused across GUI
    /// worker threads (one per queued image) and a CUDA context is current per thread,
    /// and the GUI sets the VRAM budget per image from what the resident LLM holds.
    fn beginRender(self: *Session, opts: Options) void {
        if (self.cu_be) |b| {
            b.bindThread();
            b.budget_override = opts.vram_budget;
            b.min_weights = opts.vram_min_weights;
        }
        if (self.gpu_ctx) |ctx| {
            ctx.budget_override = opts.vram_budget;
            ctx.min_weights = opts.vram_min_weights;
        }
    }

    /// Nemotron-Labs-Image's whole render: the language model writes the image's code
    /// rows under `nemotron_image`'s grammar, then the decoder turns them into pixels.
    /// Progress counts rows. A pause parks between tokens, and an unload while paused
    /// cancels, since the recurrent state is not snapshotted. The device LM lives in the
    /// session with its weights resident between renders; the decode borrows room from it.
    fn generateNemotronImage(self: *Session, opts: Options, progress: ?*std.Io.Writer) !Image {
        const gpa = self.gpa;
        const io = self.io;
        const m = &self.models.nemotron_image;
        try nemotron_image.checkSize(opts.width, opts.height);
        var prompt_ids: std.ArrayList(u32) = .empty;
        defer prompt_ids.deinit(gpa);
        try nemotron_image.buildPrompt(gpa, &m.tmpl, &m.tok, opts.width, opts.height, opts.prompt, &prompt_ids);
        const gh = opts.height / nemotron_image.patch;
        const gw = opts.width / nemotron_image.patch;
        const nopts_base: nemotron_image.Options = .{ .width = opts.width, .height = opts.height, .temperature = opts.temperature, .seed = opts.seed };
        const ctx = try nemotron_image.contextNeed(prompt_ids.items.len, nopts_base);

        const Hooks = struct {
            opts: *const Options,
            io: std.Io,
            preview: ?*NemotronPreview,
            fn poll(c: *anyopaque) ?anyerror {
                const h: *@This() = @ptrCast(@alignCast(c));
                if (h.opts.cancel) |f| if (f.load(.acquire)) return error.Canceled;
                if (h.opts.pause) |g| switch (g.checkpoint(h.io, h.opts.cancel)) {
                    .proceed => {},
                    .canceled, .unload => return error.Canceled,
                };
                return null;
            }
            fn row(c: *anyopaque, done: usize, total: usize, codes: []const u32) void {
                const h: *@This() = @ptrCast(@alignCast(c));
                const p = h.opts.on_step orelse return;
                const pv = if (h.preview) |np| np.take(h.opts, done, codes) else null;
                p.step(p.ctx, done, total, pv);
            }
        };
        var preview: ?NemotronPreview = if (self.cu_be) |be| .{ .session = self, .be = be, .width = opts.width, .height = opts.height } else null;
        defer if (preview) |*p| p.deinit();
        var hooks: Hooks = .{ .opts = &opts, .io = io, .preview = if (preview) |*p| p else null };
        var nopts = nopts_base;
        nopts.stop = .{ .ctx = &hooks, .poll = Hooks.poll };
        const rows: nemotron_image.Progress = .{ .ctx = &hooks, .row = Hooks.row };

        try note(progress, "writing {d} rows of codes...\n", .{gh});
        var r = if (self.cu_be) |be| blk: {
            if (m.cuda_lm) |*lm| try lm.ensureCapacity(ctx) else m.cuda_lm = try nemotron_h_cuda.CudaLM.init(gpa, io, be, &m.lm, .fixed(ctx));
            const lm = &m.cuda_lm.?;
            try lm.resetCache();
            const uploaded = try lm.warmWeights();
            if (uploaded > 0) std.log.info("[vram] nemotron_image: uploaded {d} MiB of LM weights", .{uploaded >> 20});
            break :blk try nemotron_image.generate(lm, io, gpa, &m.tok, m.vocab, prompt_ids.items, nopts, rows);
        } else blk: {
            var lm = try nemotron_h.CpuModel.init(gpa, io, &m.lm, .fixed(ctx));
            defer lm.deinit();
            break :blk try nemotron_image.generate(&lm, io, gpa, &m.tok, m.vocab, prompt_ids.items, nopts, rows);
        };
        defer r.deinit(gpa);

        try note(progress, "decoding...\n", .{});
        const rgb = try gpa.alloc(u8, 3 * opts.width * opts.height);
        errdefer gpa.free(rgb);
        if (self.cu_be) |be| {
            const d = try self.decodeBesideLm(be, r.codes, gh, gw, rgb);
            std.log.info("[vram] nemotron_image: decoded beside the LM, {d} expert banks lent; the decode peaked at {d} MiB, estimated {d} MiB", .{ d.banks, d.peak >> 20, d.estimate >> 20 });
        } else
            try m.decoder.decode(io, gpa, r.codes, gh, gw, rgb);
        return .{
            .rgb = rgb,
            .width = opts.width,
            .height = opts.height,
            .weight_dtype = self.weightDtype(),
            .family = .nemotron_image,
            .sources = self.sources,
        };
    }

    fn generateOnce(self: *Session, opts: Options, progress: ?*std.Io.Writer) !Image {
        const gpa = self.gpa;
        const io = self.io;
        // A direction file cut for another model would be indexed past its end.
        if (opts.act_steer.dirs.len > 0) if (self.actShape()) |want| {
            if (opts.act_steer.dirs.len != want.blocks * want.features) return error.ActDirsShape;
        };
        // Set from `opts` every render, including back to off: a session outlives one
        // image, so leaving the last one's steering installed would carry it forward.
        _ = self.setActSteer(if (opts.act_steer.dirs.len > 0) .{
            .dirs = opts.act_steer.dirs,
            .scale = opts.act_steer.scale,
            .op = opts.act_steer.op,
            .curve_at = opts.act_steer.curve_at,
            .keep_norm = opts.act_steer.keep_norm,
        } else null);
        // Every family takes multiples of 8; the patch-2 denoisers also need an even
        // latent (`pixelMultiple`). The SD UNets take odd latents, which ComfyUI's own
        // presets emit (1032x1552 -> 129x194), via `Workspace.skip_hw`.
        if (opts.width % 8 != 0 or opts.height % 8 != 0) return error.SizeNotMultipleOf8;
        // Before the render moves anything: the figure the arbiter sized the
        // peer's eviction by, compared against the measurement at the sampling peak.
        const need = self.residencyNeed(opts.width, opts.height);
        std.log.info("[diff-vram] need weights={d}MB scratch={d}MB ({s})", .{
            need.weights >> 20, need.scratch >> 20, if (self.measuredWorkingSet(opts.width, opts.height) != null) "measured" else "unmeasured",
        });
        const px_multiple = self.family().pixelMultiple(self.spatialDownscale());
        if (opts.width % px_multiple != 0 or opts.height % px_multiple != 0) return error.SizeNotPatchAligned;
        if (opts.steps < 1) return error.NoSteps;
        // Per-render, not per-session: the GUI snapshots a config per queued image.
        self.compat = opts.compatConfig();
        self.fp8_gemm = opts.dit_fp8_gemm;
        self.fp4_gemm = opts.dit_fp4_gemm;
        // Per family, not `/ 8`: SenseNova generates in pixel space, so its
        // "latent" is the canvas at full resolution.
        const px_per_lat = self.spatialDownscale();
        const lat_h = opts.height / px_per_lat;
        const lat_w = opts.width / px_per_lat;
        // Family-dependent: 16 latent channels for krea2's Wan VAE, 4 for SD's
        // AutoencoderKL. Hardcoding 16 here ran SD's 4-channel UNet correctly for
        // four steps and then failed in `decode` with `LatentSizeMismatch`, the
        // sampling loop only ever touches whole latents, so the mismatch surfaced as
        // far from its cause as possible.
        const lat_len = self.latentChannels() * lat_h * lat_w;
        const use_cfg = opts.cfg != 1.0;
        const total_start = std.Io.Clock.real.now(io);

        const gpu_ctx = self.gpu_ctx;
        const cu_be = self.cu_be;
        // Don't pin the transient text encoder (Stage 1): its weights are only
        // needed for this image's encode, so they should cycle out. Pinning is
        // armed for the DiT below (after encode), so the DiT stays resident
        // across queued images while the encoder/VAE cycle in the leftover.
        if (self.pinCache()) |pc| pc.stopPinning();

        // The sigma schedule is computed HERE, before the text encode, only because an
        // A1111 prompt schedule is indexed by step and so needs the step count up front.
        // That count is `sigmas.len - 1`, NOT `opts.steps`: `ddim_uniform` strides the
        // sigma table and `beta` de-duplicates rungs, so either can return a different
        // number than requested. Hoisting is safe, `scheduleAt` is pure and touches no
        // RNG, so the noise draw below is unchanged and the render stays bit-identical.
        const shift = self.resolvedShift(opts);
        const sigmas = if (opts.sampler.discardsPenultimateSigma()) blk: {
            const full = try self.scheduleAt(gpa, opts.steps + 1, shift, opts.scheduler, lat_h, lat_w);
            defer gpa.free(full);
            break :blk try sampler.dropPenultimate(gpa, full);
        } else try self.scheduleAt(gpa, opts.steps, shift, opts.scheduler, lat_h, lat_w);
        defer gpa.free(sigmas);
        const nsteps = sigmas.len - 1;
        if (nsteps != opts.steps) {
            try note(progress, "scheduler {t} produced {d} steps for a request of {d}\n", .{
                opts.scheduler orelse sampler.Scheduler.defaultFor(self.sigmaTable(shift)), nsteps, opts.steps,
            });
        }
        if (try missesDistilledGrid(gpa, self.family(), opts.scheduler)) {
            try note(progress, "warning: scheduler {t} misses the sigmas this model was distilled at; " ++
                "expect broken anatomy. simple or sgm_uniform land on them\n", .{opts.scheduler orelse sampler.Scheduler.defaultFor(self.sigmaTable(shift))});
        }

        // Stage 1: text encoding (reusing the resident encoder).
        const enc_start = std.Io.Clock.real.now(io);
        var cond_pos = try self.encode(gpa, opts.prompt, opts.encodeOptions(.positive, nsteps));
        defer cond_pos.deinit(gpa);
        // The negative branch says so, because SenseNova's negative under editing
        // is the reference pictures with no prompt rather than an empty prompt.
        // MiniMax-H3-Image's negative is the positive zeroed, built by its denoiser.
        var cond_neg: ?Cond = if (use_cfg and self.family() != .minimax_h3_image)
            try self.encode(gpa, opts.negative, opts.encodeOptions(.negative, nsteps))
        else
            null;
        defer if (cond_neg) |*c| c.deinit(gpa);
        // The variant count is worth reporting: an A1111 `[a|b]` or `[a:b:0.5]` silently
        // becomes several conditionings, and "1 variant" is the difference between a
        // schedule that took effect and syntax that was read as plain text.
        const n_variants = cond_pos.entryCount() + if (cond_neg) |*c| c.entryCount() - 1 else 0;
        try note(progress, "encoded prompt ({d} tokens{s}{s}) in {d:.1}s\n", .{
            cond_pos.seq,
            if (use_cfg) " + negative" else "",
            if (n_variants > 1) ", scheduled" else "",
            @as(f64, @floatFromInt(std.Io.Clock.real.now(io).nanoseconds - enc_start.nanoseconds)) / 1e9,
        });
        if (n_variants > 1) try note(progress, "prompt schedule: {d} distinct conditionings\n", .{n_variants});

        self.armDenoiserResidency(opts.reclaim, opts.width, opts.height);

        // Stage 2: flow-matching sampling (reusing the resident DiT). DiT weights
        // (streamed lazily during forward) + per-step attention scratch are tagged
        // DiT; the per-image working set (GPU session, activation workspace,
        // preview decode) is tagged `latent` below.
        self.setMemTag(.dit);
        // `sigmas`/`nsteps` were computed before the encode (see there); the initial
        // latent is scaled by `sigmas[0]`, which is 1.0 for krea2 (a bit-identical no-op)
        // and ~14.6 for SD.

        const lat_shape: LatentShape = .{ .channels = self.latentChannels(), .h = lat_h, .w = lat_w };
        const x = try gpa.alloc(f32, lat_len);
        defer gpa.free(x);
        // Resume: restore the suspended latent instead of drawing fresh noise
        // (the schedule + conditioning above are recomputed identically). A
        // length mismatch (shouldn't happen, resume reuses the same opts) falls
        // back to a fresh draw rather than a bad copy.
        if (opts.resume_from) |r| {
            if (r.latent.len == x.len) @memcpy(x, r.latent) else {
                sampler.fillNoiseFrom(x, opts.seed, self.compat.noise_src);
                self.scaleInitialNoise(x, sigmas[0], lat_shape);
            }
        } else {
            sampler.fillNoiseFrom(x, opts.seed, self.compat.noise_src);
            self.scaleInitialNoise(x, sigmas[0], lat_shape);
        }

        {
            const v = try gpa.alloc(f32, lat_len);
            defer gpa.free(v);

            // The sampler's per-render state (a multistep history, a Brownian path, a
            // noise generator, or nothing at all for euler). Built HERE, between the
            // initial-noise scaling and the denoiser, because both orderings matter:
            //
            //  - After `scaleInitialNoise`: ComfyUI scales the starting latent by
            //    the *unoffset* first sigma (its `noise_scaling` runs before the
            //    sampler function, which offsets a clone), and `init` mutates
            //    `sigmas[0]` for the SDE samplers.
            //  - Before `self.denoiser(...)`: that precomputes a timestep vector
            //    per schedule entry, so it has to see the offset value or step 0 falls
            //    off its own cache.
            var stepper = try sampler.Stepper.init(
                gpa,
                opts.sampler,
                sigmas,
                lat_len,
                self.parameterization(),
                .{
                    .eta = opts.eta,
                    // Fresh noise at the scale the model was trained to remove; a unit
                    // draw into a family with a wider one renders stripes.
                    .s_noise = opts.s_noise * self.noiseUnit(lat_shape),
                    // ComfyUI seeds every sampler's noise from the render's own seed
                    // (`extra_args["seed"]`), the same one that drew the latent.
                    .seed = opts.seed,
                    // The generator that drew the latent, which each sampler turns into
                    // its own (`sampler.stepNoiseSource`) rather than using directly:
                    // ComfyUI forces the SDE samplers' tree to the CPU and leaves the
                    // ancestral draw on the latent's device. Wiring only the initial
                    // latent would have made euler reproduce and left every stochastic
                    // render wrong, with nothing failing.
                    .latent_noise_src = self.compat.noise_src,
                },
                self.sigmaTable(shift),
            );
            defer stepper.deinit();
            // Rebuild what a resume needs: the multistep history for an SDE stepper,
            // the position in the noise sequence for the ancestral one. Both are
            // silent when missed, see `Stepper.resumeFrom`.
            if (opts.resume_from) |r| stepper.resumeFrom(@min(r.step, nsteps), blk: {
                var h: sampler.Stepper.History = .{ .h = r.hist_h, .h2 = r.hist_h2 };
                for (r.hist) |b| {
                    const buf = b orelse break;
                    if (buf.len != lat_len) break :blk null;
                    h.bufs[h.n] = buf;
                    h.n += 1;
                }
                break :blk if (h.n == 0) null else h;
            });

            // The per-image denoiser: text fusion, rope table, timestep vectors and
            // activation workspace, built once here (they depend on the prompt +
            // resolution) and reused every step. The DiT WEIGHTS stay cached in the
            // backend across images, independently of this.
            // Mage-Flow-Edit's reference LATENTS, BEFORE the denoiser: they set
            // the image token count, so every buffer and the RoPE table are
            // sized from them. The same references go on both CFG branches.
            const mf_refs: []const mageflow.Ref = if (self.family() == .mageflow and opts.mf_ref_images.len > 0)
                try self.mageflowRefLatents(gpa, opts.mf_ref_images, lat_w * mage_vae.spatial_scale, lat_h * mage_vae.spatial_scale)
            else
                &.{};
            defer if (mf_refs.len > 0) freeMageFlowRefs(gpa, mf_refs);

            var den = try self.denoiserWithRefs(gpa, cond_pos, cond_neg, opts.cfg, lat_h, lat_w, sigmas, mf_refs);
            defer den.deinit(gpa);

            // A preview can be produced this run when there's a step hook AND
            // either the static preview is on OR a live control is attached (which
            // can toggle it on mid-generation). When a live control is present we
            // allocate the (small) scratch buffers and preload the taew decoder up
            // front regardless of the CURRENT method, so a mid-run switch to any
            // method takes effect on the next step with no reload.
            const preview_active = opts.on_step != null and (opts.preview or opts.preview_live != null);
            // The working set is the high-water over the steps (see `ws`).
            self.resetWorkingSetPeak();
            self.step_upload.store(0, .release);

            // Scratch for the per-step latent2rgb preview (latent resolution RGB8).
            const preview_scratch: ?[]u8 = if (preview_active)
                try gpa.alloc(u8, lat_h * lat_w * 3)
            else
                null;
            defer if (preview_scratch) |ps| gpa.free(ps);

            // Scratch for the per-step denoised (x0) estimate that we preview.
            // We decode the model's clean-image estimate `x - sigma*v`, not the
            // raw noisy latent `x`, matching ComfyUI's preview (it decodes the
            // `denoised` sample), so the preview reads as a blurry image that
            // sharpens rather than noise that resolves only at the last steps.
            const preview_x0: ?[]f32 = if (preview_active)
                try gpa.alloc(f32, x.len)
            else
                null;
            defer if (preview_x0) |p| gpa.free(p);

            // Clamp a latent-resolution divisor to the grid so a large divisor on
            // a small latent can't collapse to a 0-sized decode. 0 -> the adaptive
            // default that targets a ~256px preview.
            const clampDs = struct {
                fn f(ds: usize, lh: usize, lw: usize) usize {
                    return @min(@max(1, @min(lh, lw)), if (ds > 0) ds else @max(1, @max(lh, lw) / 32));
                }
            }.f;

            // The approx VAE for a sharper preview (`Approx`). Loaded up front whenever
            // a preview is active and one is configured, even if the current method
            // isn't taesd, so a live switch to it is instant. Without one, a taesd
            // request degrades to latent2rgb.
            var approx_file: ?Container = null;
            defer if (approx_file) |*c| c.deinit();
            var approx: ?Approx = null;
            defer if (approx) |*d| d.deinit(cu_be, gpu_ctx);
            if (preview_active) if (opts.taew_path) |tp| approx_blk: {
                approx_file = Container.open(gpa, io, tp) catch |err| {
                    try note(progress, "preview decoder open failed ({t}); latent2rgb preview\n", .{err});
                    break :approx_blk;
                };
                if (Approx.load(gpa, approx_file.?.store(), self.family(), self.latentChannels())) |d| {
                    approx = d;
                    try note(progress, "preview: {t} approx-VAE ready\n", .{d.dec});
                } else |err| try note(progress, "preview decoder load failed ({t}); latent2rgb preview\n", .{err});
            };

            // What a second-order sampler calls for its own mid-step forward, at a
            // sigma that is not on the schedule. Every device session computes the
            // timestep for a sigma it has no cached entry for, so this is exact and
            // not merely accepted; `step` is the A1111 per-step prompt variant, which
            // the probe shares with the step it belongs to.
            const StepModel = struct {
                den: *Denoiser,
                gpa: std.mem.Allocator,
                step: usize,
                cancel: ?*std.atomic.Value(bool),

                fn predict(ctx: *anyopaque, v_out: []f32, x_in: []const f32, sigma: f32) anyerror!void {
                    const sm: *@This() = @ptrCast(@alignCast(ctx));
                    return sm.den.predictAt(sm.gpa, v_out, x_in, sigma, sm.step, sm.cancel);
                }
            };
            var step_model: StepModel = .{ .den = &den, .gpa = gpa, .step = 0, .cancel = opts.cancel };

            const sampling_start = std.Io.Clock.real.now(io);
            const start_step = if (opts.resume_from) |r| @min(r.step, nsteps) else 0;
            for (start_step..nsteps) |i| {
                if (opts.cancel) |c| if (c.load(.acquire)) return error.Canceled;
                if (opts.pause) |g| switch (g.checkpoint(io, opts.cancel)) {
                    .proceed => {},
                    .canceled => return error.Canceled,
                    // Unload-while-paused: snapshot the in-flight latent + this
                    // step to host so the caller can free the model and resume
                    // bit-identically later (via resume_from). `x` here is the
                    // input to step `i` (the checkpoint runs before the forward).
                    .unload => {
                        if (opts.suspend_out) |so| {
                            // A multistep sampler's history is part of the state a
                            // bit-identical resume needs; null for the others, whose
                            // state `resumeFrom` rebuilds from the step index alone.
                            var snap: Snapshot = .{ .latent = try gpa.dupe(f32, x), .step = i };
                            errdefer snap.deinit(gpa);
                            if (stepper.history()) |h| {
                                for (h.slice(), snap.hist[0..h.n]) |b, *slot| slot.* = try gpa.dupe(f32, b);
                                snap.hist_h = h.h;
                                snap.hist_h2 = h.h2;
                            }
                            so.* = snap;
                            return error.Paused;
                        }
                        return error.Canceled;
                    },
                };
                const start = std.Io.Clock.real.now(io);
                const uploads_before = self.weightUploads();
                const demotions_before = self.pinDemotions();
                try den.predictAt(gpa, v, x, sigmas[i], i, opts.cancel);
                step_model.step = i;
                try stepper.step(x, v, sigmas, i, .{ .ctx = &step_model, .predictFn = StepModel.predict });
                const ms = @as(f64, @floatFromInt(std.Io.Clock.real.now(io).nanoseconds - start.nanoseconds)) / 1e6;
                try note(progress, "step {d}/{d}  sigma {d:.3} -> {d:.3}  ({d:.3}s)\n", .{ i + 1, nsteps, sigmas[i], sigmas[i + 1], ms / 1000.0 });
                // The magnitudes the step ran on, when asked. A render that comes out
                // solid white says only that the decode saturated; these say whether the
                // model's prediction or the latent it was applied to is what grew, and at
                // which step, which is the difference between a denoiser bug and a
                // sampler one.
                traceStep(i, v, x);
                // Step 1 uploads everything once; from step 2 an upload is a re-upload.
                if (i >= 1) self.step_upload.store(self.weightUploads() - uploads_before, .release);
                if (self.budgetBound()) std.log.info("[diff-vram] step {d}: {d}MB uploaded, {d} pins demoted, working set peak {d}MB", .{
                    i + 1, (self.weightUploads() - uploads_before) >> 20, self.pinDemotions() - demotions_before, self.workingSetPeak() >> 20,
                });
                if (i == 1) {
                    self.topUpDenoiserResidency(opts.reclaim, self.workingSetPeak());
                    self.replanDenoiserPin(self.workingSetPeak(), den.lockstepBlock());
                }
                if (opts.on_step) |p| {
                    // Live-preview decode allocations (taew weights + scratch) are
                    // working memory, not DiT.
                    self.setMemTag(.latent);
                    defer self.setMemTag(.dit);
                    var pv: ?Preview = null;
                    var taew_rgb: ?[]const u8 = null;
                    defer if (taew_rgb) |r| gpa.free(r);

                    // Effective preview method + resolution THIS step. A live
                    // control (the GUI) overrides the static fields, so a method /
                    // quality change made mid-generation shows on the next step. A
                    // taesd request with no decoder loaded degrades to latent2rgb.
                    var method: u8 = if (opts.preview_live) |lp|
                        lp.method.load(.acquire)
                    else if (opts.preview)
                        (if (approx != null) @as(u8, 2) else 1)
                    else
                        0;
                    if (method == 2 and approx == null) method = 1;

                    if (method != 0) {
                        // Denoised (x0) estimate = x_i - sigma_i*v. `eulerStep` above
                        // set x to x_{i+1} = x_i + (sigma_{i+1} - sigma_i)*v, so the
                        // clean estimate in terms of the post-step latent is
                        // x - sigma_{i+1}*v (collapses to x on the final step where
                        // sigma_{i+1}==0).
                        //
                        // That reconstruction is only valid for an Euler step. Every
                        // other sampler's latent is not `x_i + dt*v` (it lands short of
                        // the next sigma, or carries an exponential drift term, and
                        // then has noise added), so reading the estimate back out of it
                        // would preview a differently-scaled image that *looks*
                        // plausible. Each keeps the same quantity to hand.
                        const x0: []const f32 = if (stepper.denoised()) |d|
                            d
                        else if (preview_x0) |px0| blk: {
                            const s_next = sigmas[i + 1];
                            for (px0, x, v) |*o, xi, vi| o.* = xi - s_next * vi;
                            break :blk px0;
                        } else x;
                        if (method == 2) if (approx) |*d| taew_blk: {
                            const live_ds: usize = if (opts.preview_live) |lp| lp.ds.load(.acquire) else opts.preview_ds;
                            const ds = clampDs(live_ds, lat_h, lat_w);
                            const shot = d.preview(cu_be, gpu_ctx, io, gpa, x0, self.latentChannels(), lat_h, lat_w, ds) catch break :taew_blk;
                            taew_rgb = shot.rgb;
                            pv = shot;
                        };
                        if (pv == null) if (preview_scratch) |ps| {
                            self.latentPreviewInto(ps, x0, .{ .channels = self.latentChannels(), .h = lat_h, .w = lat_w }, 0);
                            pv = .{ .rgb = ps, .width = lat_w, .height = lat_h };
                        };
                    }
                    p.step(p.ctx, i + 1, nsteps, pv);
                }
            }
            self.recordWorkingSet(opts.width, opts.height, self.workingSetPeak());
            const sampling_s = @as(f64, @floatFromInt(std.Io.Clock.real.now(io).nanoseconds - sampling_start.nanoseconds)) / 1e9;
            try note(progress, "sampling {d} steps in {d:.1}s ({d:.2}s/step)\n", .{ nsteps, sampling_s, sampling_s / @as(f64, @floatFromInt(nsteps)) });
            // Peak-of-sampling attribution (the per-image session/workspace is
            // still alive here), the same numbers the GUI meter shows, and what
            // the arbiter planned this image against beside what it took. Here
            // and not after the decode, whose ladder evicts the denoiser first.
            if (self.cu_be != null or self.gpu_ctx != null) {
                const bd = self.vramBreakdown();
                std.log.info("[diff-vram] breakdown te={d}MB dit={d}MB latent={d}MB vae={d}MB (used={d}MB)", .{
                    bd.te >> 20, bd.dit >> 20, bd.latent >> 20, bd.vae >> 20, bd.total() >> 20,
                });
                // Less the decoder, which loads for the decode and is not expected
                // here; with it the line would always read "not fully loaded". The
                // scratch term is a reserve, not a forecast: a working set under it
                // is the reserve doing its job, only one past it is a wrong number.
                const have = self.residencyHave();
                var at_peak = need;
                at_peak.weights -|= self.decoderPayloadLen();
                at_peak.scratch = @min(at_peak.scratch, have.scratch);
                vram.logResidency("diffusion", at_peak, have);
            }
        }

        if (opts.cancel) |c| if (c.load(.acquire)) return error.Canceled;

        var img = try self.decode(x, lat_h, lat_w, .{
            .vae_decode = opts.vae_decode,
            .vae_act = opts.vae_act,
            .cancel = opts.cancel,
            .reclaim = opts.reclaim,
        }, progress);
        errdefer img.deinit(gpa);
        img.shift = self.resolvedShift(opts);
        img.weight_dtype = self.weightDtype();
        img.family = self.family();
        img.acts = self.acts();
        img.sources = self.sources;
        try note(progress, "total time {d:.1}s\n", .{@as(f64, @floatFromInt(std.Io.Clock.real.now(io).nanoseconds - total_start.nanoseconds)) / 1e9});
        return img;
    }
};

/// One-shot text-to-image: load the models, generate a single image, free.
/// Used by the CLI and tests; the GUI uses a persistent `Session` across a queue.
pub fn generate(io: std.Io, gpa: std.mem.Allocator, opts: Options, progress: ?*std.Io.Writer) !Image {
    // Reject invalid dimensions/steps before loading any models (Session.init
    // maps ~18 GiB of checkpoints). Only the /8 rule is checkable here; the /16 one
    // depends on the family, which is not known until the denoiser is open, so
    // `Session.generate` re-checks.
    if (opts.width % 8 != 0 or opts.height % 8 != 0) return error.SizeNotMultipleOf8;
    if (opts.steps < 1) return error.NoSteps;
    var s = try Session.init(io, gpa, opts, progress);
    defer s.deinit();
    return s.generate(opts, progress);
}

/// The live preview's approx VAE: TAEHV (`taew2_1`) for the Wan-latent families,
/// TAESD for SD1.5, SDXL and Z-Image's Flux latent. Which file fits which family is
/// `model_spec.previewFits`; this refuses a decoder whose latent width is not the
/// session's, which is all a file named on the command line can be checked for.
const Approx = struct {
    dec: Dec,
    /// The device buffers of the backend the session runs, made at the first preview.
    cu: ?taehv_cuda_mod.Scratch = null,
    vk: ?taehv_gpu_mod.Scratch = null,

    const Dec = union(enum) {
        taehv: taehv_mod.Decoder,
        taesd: taesd_mod.Decoder,
    };

    const spatial_scale = 8;
    comptime {
        std.debug.assert(taehv_mod.spatial_scale == spatial_scale and taesd_mod.spatial_scale == spatial_scale);
    }

    fn load(gpa: std.mem.Allocator, store: weights_mod.WeightStore, fam: Family, latent_channels: usize) !Approx {
        switch (fam) {
            // Anima's latent is a Wan 2.1 latent in the same normalization as Krea2's.
            .krea2, .anima => return .{ .dec = .{ .taehv = try .load(gpa, store) } },
            .sd15, .sdxl, .zimage => {
                var d: taesd_mod.Decoder = try .load(gpa, store);
                errdefer d.deinit();
                if (d.latent_channels != latent_channels) return error.PreviewDecoderMismatch;
                return .{ .dec = .{ .taesd = d } };
            },
            else => return error.NoPreviewDecoder,
        }
    }

    fn deinit(self: *Approx, cu_be: ?*cuda.Backend, gpu_ctx: ?*gpu_mod.Context) void {
        if (self.cu) |*s| s.deinit(cu_be.?);
        if (self.vk) |*s| s.deinit(gpu_ctx.?);
        switch (self.dec) {
            inline else => |*d| d.deinit(),
        }
    }

    /// The preview of `x0` at 1/`ds` of the image's size. TAEHV decodes a latent
    /// box-shrunk by `ds`. TAESD decodes the whole latent and shrinks the image, as
    /// ComfyUI's previewer does: averaging its latent shrinks the variance it was
    /// trained on, and a 768x768 SDXL preview from a 1/3 latent came out gridded at
    /// 24.2 dB against the final image where the whole latent gave 27.5 dB.
    fn preview(self: *Approx, cu_be: ?*cuda.Backend, gpu_ctx: ?*gpu_mod.Context, io: std.Io, gpa: std.mem.Allocator, x0: []const f32, c: usize, lat_h: usize, lat_w: usize, ds: usize) !Preview {
        switch (self.dec) {
            .taehv => {
                const th = lat_h / ds;
                const tw = lat_w / ds;
                const small = try downsampleLatent(gpa, x0, c, lat_h, lat_w, ds);
                defer gpa.free(small);
                const rgb = try self.decode(cu_be, gpu_ctx, io, gpa, small, th, tw);
                return .{ .rgb = rgb, .width = tw * spatial_scale, .height = th * spatial_scale };
            },
            .taesd => {
                const full = try self.decode(cu_be, gpu_ctx, io, gpa, x0, lat_h, lat_w);
                const w = lat_w * spatial_scale;
                const h = lat_h * spatial_scale;
                if (ds == 1) return .{ .rgb = full, .width = w, .height = h };
                defer gpa.free(full);
                return .{ .rgb = try shrinkRgb(gpa, full, w, h, ds), .width = w / ds, .height = h / ds };
            },
        }
    }

    /// RGB8 `[8*zh][8*zw][3]` on whichever backend the session runs. Caller frees.
    fn decode(self: *Approx, cu_be: ?*cuda.Backend, gpu_ctx: ?*gpu_mod.Context, io: std.Io, gpa: std.mem.Allocator, z: []const f32, zh: usize, zw: usize) ![]u8 {
        const taesd = self.dec == .taesd;
        if (cu_be) |b| {
            if (self.cu == null) self.cu = .init(if (taesd) taehv_cuda_mod.taesd_act else taehv_cuda_mod.taehv_act);
            return switch (self.dec) {
                .taehv => |*d| taehv_cuda_mod.decode(d, b, &self.cu.?, gpa, z, zh, zw),
                .taesd => |*d| taehv_cuda_mod.decodeTaesd(d, b, &self.cu.?, gpa, z, zh, zw),
            };
        }
        if (gpu_ctx) |gc| {
            if (self.vk == null) self.vk = .init(if (taesd) taehv_gpu_mod.taesd_act else taehv_gpu_mod.taehv_act);
            return switch (self.dec) {
                .taehv => |*d| taehv_gpu_mod.decode(d, gc, &self.vk.?, gpa, z, zh, zw),
                .taesd => |*d| taehv_gpu_mod.decodeTaesd(d, gc, &self.vk.?, gpa, z, zh, zw),
            };
        }
        return switch (self.dec) {
            inline else => |*d| d.decode(io, gpa, z, zh, zw),
        };
    }
};

/// Box-filter an RGB8 image by an integer factor; a ragged edge is dropped.
fn shrinkRgb(gpa: std.mem.Allocator, rgb: []const u8, w: usize, h: usize, f: usize) ![]u8 {
    const ow = w / f;
    const oh = h / f;
    const out = try gpa.alloc(u8, ow * oh * 3);
    for (0..oh) |oy| for (0..ow) |ox| for (0..3) |ch| {
        var sum: u32 = 0;
        for (0..f) |dy| for (0..f) |dx| {
            sum += rgb[((oy * f + dy) * w + ox * f + dx) * 3 + ch];
        };
        out[(oy * ow + ox) * 3 + ch] = @intCast((sum + @as(u32, @intCast(f * f / 2))) / @as(u32, @intCast(f * f)));
    };
    return out;
}

test "shrinkRgb averages each block per channel" {
    const gpa = std.testing.allocator;
    // 4x2, factor 2: two blocks.
    const px = [_]u8{ 0, 10, 20, 2, 10, 20, 100, 0, 255, 100, 0, 255, 0, 10, 20, 2, 10, 20, 100, 0, 255, 100, 0, 255 };
    const got = try shrinkRgb(gpa, &px, 4, 2, 2);
    defer gpa.free(got);
    try std.testing.expectEqualSlices(u8, &.{ 1, 10, 20, 100, 0, 255 }, got);
}

/// Box-average a planar [c][h][w] latent down by integer factor `f`
/// (-> [c][h/f][w/f]) so the taew preview decode stays cheap.
///
/// `c` is a parameter, not `wan_vae.latent_channels`: hardcoding krea2's 16 read
/// four times past the end of an SD latent, which crashed the GUI's first previewed
/// SD render (`index out of bounds: index 0, len 0`) rather than producing a bad
/// preview.
fn downsampleLatent(gpa: std.mem.Allocator, x: []const f32, c: usize, h: usize, w: usize, f: usize) ![]f32 {
    const th = h / f;
    const tw = w / f;
    const out = try gpa.alloc(f32, c * th * tw);
    const inv: f32 = 1.0 / @as(f32, @floatFromInt(f * f));
    for (0..c) |ch| {
        const src = x[ch * h * w ..];
        const dst = out[ch * th * tw ..];
        for (0..th) |oy| for (0..tw) |ox| {
            var sum: f32 = 0;
            for (0..f) |dy| for (0..f) |dx| {
                sum += src[(oy * f + dy) * w + (ox * f + dx)];
            };
            dst[oy * tw + ox] = sum * inv;
        };
    }
    return out;
}

/// DIAGNOSTIC: per-step magnitudes of the model's prediction and the latent
/// (`TP_STEP_TRACE`). See the call site.
fn traceStep(i: usize, v: []const f32, x: []const f32) void {
    if (std.c.getenv("TP_STEP_TRACE") == null) return;
    var vm: f32 = 0;
    var xm: f32 = 0;
    var nonfinite: usize = 0;
    for (v) |t| vm = @max(vm, @abs(t));
    for (x) |t| {
        xm = @max(xm, @abs(t));
        if (!std.math.isFinite(t)) nonfinite += 1;
    }
    std.debug.print("[step] {d:>2}  max|v| {d:12.3}  max|x| {d:12.3}  non-finite x {d}\n", .{ i, vm, xm, nonfinite });
}

fn note(progress: ?*std.Io.Writer, comptime fmt: []const u8, args: anytype) !void {
    if (progress) |w| {
        try w.print(fmt, args);
        try w.flush();
    }
}

test "metadata names the file a component was read from, not the side path it was offered" {
    var src: Sources = .initFill(.none);
    src.set(.conditioner, .primary);
    src.set(.decoder, .side);
    try std.testing.expectEqualStrings("ckpt.safetensors", usedPath(src, .conditioner, "ckpt.safetensors", "qwen3.safetensors"));
    try std.testing.expectEqualStrings("vae.safetensors", usedPath(src, .decoder, "ckpt.safetensors", "vae.safetensors"));
    try std.testing.expectEqualStrings("", usedPath(src, .conditioner2, "ckpt.safetensors", "clip_g.safetensors"));
}

test "a created session starts with the fields deinit frees defaulted" {
    // The poison stands in for the recycled allocation a model switch hands back.
    // Without the defaults `lora` reads as non-null and `deinit` walks a garbage map.
    const gpa = std.testing.allocator;
    const s = try gpa.create(Session);
    defer gpa.destroy(s);
    @memset(std.mem.asBytes(s), 0xaa);
    init_defaults.applyTo(s);
    try std.testing.expect(s.lora == null);
    try std.testing.expectEqual(@as(usize, 0), s.lora_sts.len);
}

test "the live preview follows the family's own latent format" {
    // Regression: the per-step preview was krea2-only, `downsampleLatent` hardcoded 16
    // channels and the latent2rgb call went straight to `wan_vae`, so the first
    // previewed SD render read four planes past the end of a 4-channel latent and
    // panicked mid-generation (`index out of bounds: index 0, len 0`), for BOTH SD1.5
    // and SDXL. Only the union's tag is read here, so an undefined payload is safe and
    // this stays a fast CPU test.
    const gpa = std.testing.allocator;
    const lat_h = 4;
    const lat_w = 6;
    const rgb = try gpa.alloc(u8, lat_h * lat_w * 3);
    defer gpa.free(rgb);

    var sess: Session = init_defaults.of(Session);
    const fams = comptime std.enums.values(Family);
    var prev: [fams.len][]u8 = undefined;
    inline for (fams, 0..) |fam, fi| {
        sess.models = @unionInit(Models, @tagName(fam), undefined);
        const ch: usize = switch (fam) {
            .krea2 => wan_vae.latent_channels,
            .zimage => zimage.latent_channels,
            .anima => anima.latent_channels,
            .minimax_h3, .minimax_h3_image => minimax_h3.latent_channels,
            .sensenova => sensenova.latent_channels,
            .mageflow, .moss_image, .fibo2 => mageflow.channels,
            .fibo => fibo.channels,
            .qwen_image21 => qwen_image21.latent_channels,
            .sd15, .sdxl => sd_vae.latent_channels,
            .nemotron_image => 0,
            .beers => beers.cell_dim,
        };
        // Exactly the family's channel count, a read one plane past the end is an
        // out-of-bounds panic, which is what the bug was.
        const z = try gpa.alloc(f32, ch * lat_h * lat_w);
        defer gpa.free(z);
        for (z, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 7)) * 0.1 - 0.3;
        sess.latentPreviewInto(rgb, z, .{ .channels = ch, .h = lat_h, .w = lat_w }, 0);
        prev[fi] = try gpa.dupe(u8, rgb);
    }
    defer for (prev) |p| gpa.free(p);
    const of = struct {
        fn f(pv: []const []u8, fam: Family) []const u8 {
            return pv[@backingInt(fam)];
        }
    }.f;
    // Each family uses its OWN factors: sharing SD1.5's for SDXL is not a crash, just a
    // preview with plausible structure and wrong colours. krea2 and Z-Image are the
    // pair that matters most here, both are 16-channel, so the wrong matrix is not
    // even an out-of-bounds read, just quietly wrong colours.
    try std.testing.expect(!std.mem.eql(u8, of(&prev, .sd15), of(&prev, .sdxl)));
    try std.testing.expect(!std.mem.eql(u8, of(&prev, .krea2), of(&prev, .zimage)));
    // ...and the one pair that must be IDENTICAL: Anima's latent format IS
    // `Wan21`, the same one krea2 uses, so it must resolve to krea2's matrix and not
    // to Z-Image's (which is also 16-channel, and therefore also not a crash). This
    // asserts the sharing is deliberate rather than a fall-through.
    try std.testing.expectEqualSlices(u8, of(&prev, .krea2), of(&prev, .anima));
    try std.testing.expect(!std.mem.eql(u8, of(&prev, .zimage), of(&prev, .anima)));
    // MOSS-Image renders into Mage-Flow's latent format.
    try std.testing.expectEqualSlices(u8, of(&prev, .mageflow), of(&prev, .moss_image));
}

test "downsampleLatent box-averages every plane of a non-krea2 latent" {
    const gpa = std.testing.allocator;
    const c = sd_vae.latent_channels;
    const h = 4;
    const w = 4;
    const x = try gpa.alloc(f32, c * h * w);
    defer gpa.free(x);
    // Plane `ch` is filled with its own index so a channel mixup shows up as a value.
    for (0..c) |ch| for (x[ch * h * w ..][0 .. h * w]) |*v| {
        v.* = @floatFromInt(ch);
    };
    const small = try downsampleLatent(gpa, x, c, h, w, 2);
    defer gpa.free(small);
    try std.testing.expectEqual(@as(usize, c * 2 * 2), small.len);
    for (0..c) |ch| for (small[ch * 4 ..][0..4]) |v| {
        try std.testing.expectApproxEqAbs(@as(f32, @floatFromInt(ch)), v, 1e-6);
    };
}

test "options validation" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    // 100 is not a multiple of 8, so this is rejected before any checkpoint opens.
    // The /16 rule belongs to the patch-2 denoisers and is checked in
    // `Session.generate`, where the family is known; a size like 1032x1552 (odd
    // latent) is valid for the SD UNets and only they can say so.
    try std.testing.expectError(error.SizeNotMultipleOf8, generate(io, gpa, .{ .prompt = "x", .width = 100, .height = 96 }, null));
    try std.testing.expectError(error.NoSteps, generate(io, gpa, .{ .prompt = "x", .steps = 0 }, null));
}

test "only the patch-2 denoisers require an even latent" {
    // The distinction the size gate turns on: a 2x2-patch trunk folds four latent
    // cells into one token and cannot take an odd grid, the SD UNets can.
    for ([_]Family{ .krea2, .zimage, .anima }) |f| try std.testing.expect(f.latentMustBeEven());
    for ([_]Family{ .sd15, .sdxl }) |f| try std.testing.expect(!f.latentMustBeEven());
    // A 16 px cell folded 2x2 needs 32 px; an 8 px VAE cell 16.
    try std.testing.expectEqual(@as(usize, 32), Family.beers.pixelMultiple(Family.beers.spatialScale()));
    try std.testing.expectEqual(@as(usize, 32), Family.minimax_h3_image.pixelMultiple(Family.minimax_h3_image.spatialScale()));
    try std.testing.expectEqual(@as(usize, 16), Family.krea2.pixelMultiple(8));
    try std.testing.expectEqual(@as(usize, 8), Family.sdxl.pixelMultiple(8));
}

test "vramBreakdown folds only the untagged remainder into latent" {
    const gib_b: u64 = 1 << 30;
    // Typical mid-generation state: all four tags populated plus a little
    // untagged init overhead. The measured latent must be preserved and only
    // the remainder added, so the parts sum to deviceUsed.
    const b = Session.foldUntagged(
        .{ .te = 5 * gib_b, .dit = 13 * gib_b, .vae = 1 * gib_b, .latent = 2 * gib_b },
        21 * gib_b + (100 << 20),
    );
    try std.testing.expectEqual(2 * gib_b + (100 << 20), b.latent);
    try std.testing.expectEqual(21 * gib_b + (100 << 20), b.total());
    // Counters momentarily exceeding deviceUsed (benign cross-thread race) must
    // saturate, not underflow.
    const r = Session.foldUntagged(.{ .te = 2 * gib_b, .dit = 2 * gib_b, .vae = 0, .latent = 0 }, 3 * gib_b);
    try std.testing.expectEqual(@as(u64, 0), r.latent);
}

test "the SD tile adapter transposes both ways at every latent width" {
    // `vae_tiled` and `Session.decode` speak planar `[c][h][w]`; the SD decoders
    // speak channel-last `[h*w][c]`. `sdTile` is the single seam between them, and
    // it is the seam because getting this wrong is rms-preserving, every value
    // survives, only its position moves, which is how the layout bug that reached a
    // rendered image stayed invisible to every magnitude check (see "the sampler's
    // planar latent survives a round trip through the UNet's layout").
    //
    // Run at 4 AND 16 channels. The same decoder body serves SD's 4-channel
    // latent and Z-Image's 16-channel Flux latent, so `sdTile` must derive the count
    // from the data rather than from `sd_vae.latent_channels`: the constant transposes
    // the first quarter of a Z-Image latent and reads past it for the rest. A
    // 4-channel-only test cannot see that, 4 being the hardcoded value, and the render
    // it produces is a band of
    // colour noise over flat grey rather than an error.
    //
    // The dummy decoder asserts the layout it is HANDED and emits a distinct known
    // pattern, so the two transpositions are pinned independently: a test that only
    // checked the round trip would pass with both of them wrong.
    const gpa = std.testing.allocator;
    const th = 2;
    const tw = 3;
    const n = th * tw;

    inline for (.{ sd_vae.latent_channels, zimage.latent_channels }) |c_in| {
        const sub = try gpa.alloc(f32, c_in * n); // planar [c][th][tw]
        defer gpa.free(sub);
        for (0..c_in) |c| {
            for (0..n) |p| sub[c * n + p] = @floatFromInt(c * 1000 + p);
        }

        const Dummy = struct {
            fn inner(_: @This(), a: std.mem.Allocator, z: []const f32, ith: usize, itw: usize) anyerror![]f32 {
                const nn = ith * itw;
                // Handed channel-last: a position's channels are adjacent.
                try std.testing.expectEqual(nn * c_in, z.len);
                for (0..nn) |p| {
                    for (0..c_in) |c| {
                        try std.testing.expectEqual(@as(f32, @floatFromInt(c * 1000 + p)), z[p * c_in + c]);
                    }
                }
                // Emit channel-last pixels, the shape a real SD decoder returns.
                const pn = nn * sd_vae.spatial_scale * sd_vae.spatial_scale;
                const out = try a.alloc(f32, pn * 3);
                for (0..pn) |p| {
                    for (0..3) |c| out[p * 3 + c] = @floatFromInt(c * 100000 + p);
                }
                return out;
            }
        };

        const planar = try sdTile(gpa, sub, th, tw, Dummy{}, Dummy.inner);
        defer gpa.free(planar);

        const pn = n * sd_vae.spatial_scale * sd_vae.spatial_scale;
        try std.testing.expectEqual(pn * 3, planar.len);
        for (0..3) |c| {
            for (0..pn) |p| {
                try std.testing.expectEqual(@as(f32, @floatFromInt(c * 100000 + p)), planar[c * pn + p]);
            }
        }
    }
}

test "finiteDecode passes finite pixels and refuses any non-finite one" {
    const gpa = std.testing.allocator;
    const ok = try gpa.dupe(f32, &.{ 0, -1, 1e30 });
    const got = try finiteDecode(gpa, ok);
    defer gpa.free(got);
    try std.testing.expectEqual(ok.ptr, got.ptr);
    for ([_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }) |bad| {
        // The allocator's leak check is what proves the refused buffer was freed.
        const p = try gpa.dupe(f32, &.{ 0.5, bad, 0.25 });
        try std.testing.expectError(error.GpuDecodeNonFinite, finiteDecode(gpa, p));
    }
    try std.testing.expectError(error.DeviceOutOfMemory, finiteDecode(gpa, error.DeviceOutOfMemory));
}

test "recoverableDecodeErr classifies VAE-decode fallbacks" {
    // Every way a GPU decode can run out of VRAM must trigger the reclaim +
    // tiling ladder, including the cuBLASLt / cuDNN out-of-workspace errors and
    // the hand-PTX post-OOM stream fault.
    try std.testing.expect(recoverableDecodeErr(error.DeviceOutOfMemory));
    try std.testing.expect(recoverableDecodeErr(error.OutOfMemory));
    try std.testing.expect(recoverableDecodeErr(error.CudaError));
    try std.testing.expect(recoverableDecodeErr(error.CublasLtError));
    try std.testing.expect(recoverableDecodeErr(error.CudnnError));
    // A device decode that came back non-finite: the CPU tier is exact, so the ladder
    // must reach it rather than hand back a white image.
    try std.testing.expect(recoverableDecodeErr(error.GpuDecodeNonFinite));
    // Cancellation and structural errors must propagate, never be masked by a
    // silent CPU fallback.
    try std.testing.expect(!recoverableDecodeErr(error.Canceled));
    try std.testing.expect(!recoverableDecodeErr(error.SizeNotPatchAligned));
}

const test_gate = @import("tp_models").test_gate;

/// The checkpoints the composed-stages test needs. Defaults, so a machine with
/// the standard `models/` layout runs it and any other self-skips.
const test_paths = struct {
    const dit = "models/diffusion_model/krea2CenterSemiraw_v10Fp8.safetensors";
    const te = build_options.model_root ++ "/text_encoders/qwen3VLInstruct4bHeretic_v10.safetensors";
    const vae = build_options.model_root ++ "/vae/krea2RealVae_v10.safetensors";
};

test "a cached steering encode conditions exactly as a fresh one" {
    // One term per mode, so each `sideEncode` call site is exercised: the
    // direction's text, the empty prompt's, and concat's appended rows.
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const ckpt = build_options.model_root ++ "/checkpoints/dreamshaper_8.safetensors";
    try test_gate.requireModelFile(io, ckpt);

    var sess = try Session.init(io, gpa, .{ .prompt = "", .backend = .cpu, .dit_path = ckpt }, null);
    defer sess.deinit();

    const steers = [_]CondNoise.Steer{
        .{ .text = "moon", .scale = 0.5, .mode = .prompt },
        .{ .text = "fog", .scale = -0.3, .mode = .empty },
        .{ .text = "a red kite", .scale = 1, .mode = .concat },
    };
    const o: EncodeOptions = .{ .cond_noise = .{ .steers = &steers } };
    const prompt = "a lighthouse on a cliff";

    var first = try sess.encode(gpa, prompt, o);
    defer first.deinit(gpa);
    var filled: usize = 0;
    for (sess.side_encodes.entries) |e| filled += @intFromBool(e != null);
    // "moon", "fog", "" (fog's contrast) and "a red kite".
    try std.testing.expectEqual(@as(usize, 4), filled);

    var hit = try sess.encode(gpa, prompt, o);
    defer hit.deinit(gpa);
    sess.encoderChanged();
    var fresh = try sess.encode(gpa, prompt, o);
    defer fresh.deinit(gpa);
    for ([_]*const Cond{ &hit, &fresh }) |c| {
        try std.testing.expectEqual(first.seq, c.seq);
        try std.testing.expectEqualSlices(f32, first.data, c.data);
    }

    // A different term must not be served the first one's rows.
    var other_steers = steers;
    other_steers[0].text = "sun";
    var other = try sess.encode(gpa, prompt, .{ .cond_noise = .{ .steers = &other_steers } });
    defer other.deinit(gpa);
    try std.testing.expect(!std.mem.eql(f32, first.data, other.data));
}

test "Beers renders the reference's own generate_image through the public stages" {
    // The fixture's `rloop` is the reference's whole render from saved noise: the
    // seed's instruction, the empty negative as its bare unconditional block, the
    // kappa schedule, the noise scaled by cell count, CFG on x0 and the byte mapping.
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const ckpt = build_options.model_root ++ "/checkpoints/beers/beers_sft_bf16.safetensors";
    const fixture = "src/models/assets/beers_real.safetensors";
    try test_gate.requireModelFile(io, ckpt);
    try test_gate.requireModelFile(io, fixture);

    var fx = try safetensors.SafeTensors.open(gpa, io, fixture);
    defer fx.deinit();
    const meta = fx.metadata.?;
    const Loop = struct { grid: [2]usize, steps: usize, shift: f32, cfg: f32, kappa: f32, seed: u64 };
    const parsed = try std.json.parseFromSlice(Loop, gpa, meta.get("loop").?.string, .{});
    defer parsed.deinit();
    const L = parsed.value;
    const gh = L.grid[0];
    const gw = L.grid[1];
    const cells = gh * gw;
    try std.testing.expectEqual(beers.default_kappa, L.kappa);

    var sess = try Session.init(io, gpa, .{ .prompt = "", .backend = .cpu, .dit_path = ckpt }, null);
    defer sess.deinit();
    try std.testing.expectEqual(Family.beers, sess.family());

    var pos = try sess.encode(gpa, meta.get("prompt").?.string, .{ .render_seed = L.seed });
    defer pos.deinit(gpa);
    const ids = fx.get("rloop.cond_ids").?;
    const n_ids = ids.info.elemCount();
    const boi = for (0..n_ids) |i| {
        if (std.mem.readInt(i32, ids.bytes[i * 4 ..][0..4], .little) == beers.real_ids.boi) break i;
    } else return error.MissingTensor;
    try std.testing.expectEqual(boi + 1, pos.seq);
    var neg = try sess.encode(gpa, "", .{ .prompt_type = .negative, .render_seed = L.seed });
    defer neg.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 1), neg.seq);

    const sigmas = try familySchedule(gpa, .beers, &.{}, L.steps, L.shift, null, gh, gw);
    defer gpa.free(sigmas);
    var den = try sess.denoiser(gpa, pos, neg, L.cfg, gh, gw, sigmas);
    defer den.deinit(gpa);

    const noise = try fx.get("rloop.noise").?.toF32Alloc(gpa);
    defer gpa.free(noise);
    const x = try gpa.alloc(f32, noise.len);
    defer gpa.free(x);
    beers.planarFromCells(x, noise, cells);
    sess.scaleInitialNoise(x, sigmas[0], .{ .channels = beers.cell_dim, .h = gh, .w = gw });
    const v = try gpa.alloc(f32, x.len);
    defer gpa.free(v);
    for (0..L.steps) |i| {
        try den.predict(gpa, v, x, sigmas[i], null);
        for (x, v) |*xv, vv| xv.* += vv * (sigmas[i + 1] - sigmas[i]);
    }

    const state = try gpa.alloc(f32, x.len);
    defer gpa.free(state);
    beers.cellsFromPlanar(state, x, cells);
    const got = try gpa.alloc(f32, x.len);
    defer gpa.free(got);
    beers.stateToImage(got, state, gh, gw);
    const want = try fx.get("rloop.image").?.toF32Alloc(gpa);
    defer gpa.free(want);
    var num: f64 = 0;
    var den2: f64 = 0;
    for (want, got) |w, g| {
        num += (w - g) * (w - g);
        den2 += w * w;
    }
    const rel = @sqrt(num / den2);
    errdefer std.debug.print("beers render: image rel L2 {e}\n", .{rel});
    try std.testing.expect(rel < 1e-4);

    var img = try sess.decode(x, gh, gw, .{}, null);
    defer img.deinit(gpa);
    const want_bytes = fx.get("rloop.bytes").?.bytes;
    try std.testing.expectEqual(want_bytes.len, img.rgb.len);
    var off: usize = 0;
    var worst: u8 = 0;
    for (want_bytes, img.rgb) |w, g| {
        const d = if (w > g) w - g else g - w;
        off += @intFromBool(d != 0);
        worst = @max(worst, d);
    }
    errdefer std.debug.print("beers render: {d} of {d} bytes differ, worst by {d}\n", .{ off, want_bytes.len, worst });
    try std.testing.expect(worst <= 1 and off * 200 <= want_bytes.len);
}

test "generate composed from the public stages is bit-identical to Session.generate" {
    // The acceptance test for the stage split: `encode` / `schedule` / `denoiser`
    // + `predict` / `decode` must be able to reproduce `generate` exactly, or they
    // are not the same computation and a caller driving them (level 2, img2img, a
    // custom sampler) is measuring something else.
    //
    // Small and CPU: 128² is 64 DiT tokens, and the CPU path is the one the
    // measurement harnesses anchor on.
    //
    // Run once clean and once with conditioning noise on. The second pass is what
    // says the perturbation lives INSIDE `encode` rather than at a call site: a hook
    // that `generate` applies and the stage caller does not would reproduce exactly
    // here on the first pass and disagree on the second.
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    inline for (.{ test_paths.dit, test_paths.te, test_paths.vae }) |p| try test_gate.requireModelFile(io, p);

    for ([_]CondNoise{ .{}, .{ .curve = "a*(1-t)", .amount = 0.05 } }) |cn| {
        try stagesMatchGenerate(gpa, io, cn);
    }
}

fn stagesMatchGenerate(gpa: std.mem.Allocator, io: std.Io, cn: CondNoise) !void {
    const opts: Options = .{
        .prompt = "a copper teapot on a windowsill",
        .width = 128,
        .height = 128,
        .steps = 2,
        .cfg = 1.0,
        .seed = 4242,
        .backend = .cpu,
        .dit_path = test_paths.dit,
        .text_encoder_path = test_paths.te,
        .vae_path = test_paths.vae,
        .cond_noise = cn,
    };
    const lat_h = opts.height / 8;
    const lat_w = opts.width / 8;
    const lat_len = wan_vae.latent_channels * lat_h * lat_w;

    var sess = try Session.init(io, gpa, opts, null);
    defer sess.deinit();

    var whole = try sess.generate(opts, null);
    defer whole.deinit(gpa);

    // The same image, driven stage by stage, this is the reference usage.
    const sigmas = try schedule(gpa, opts.steps, opts.shift);
    defer gpa.free(sigmas);
    try std.testing.expectEqual(opts.steps + 1, sigmas.len);

    // Through `Options.encodeOptions` for the same reason the noise below goes
    // through `compatConfig`: a field this test spells out by hand is a field
    // `generate` can start setting differently without the test noticing.
    var cond = try sess.encode(gpa, opts.prompt, opts.encodeOptions(.positive, sigmas.len - 1));
    defer cond.deinit(gpa);

    const x = try gpa.alloc(f32, lat_len);
    defer gpa.free(x);
    // Through `compatConfig` rather than the default-source form: this test's whole claim
    // is that the stages reproduce `generate`, so it has to draw from whatever generator
    // `generate` would have used.
    sampler.fillNoiseFrom(x, opts.seed, opts.compatConfig().noise_src);

    const v = try gpa.alloc(f32, lat_len);
    defer gpa.free(v);

    var den = try sess.denoiser(gpa, cond, null, opts.cfg, lat_h, lat_w, sigmas);
    defer den.deinit(gpa);

    // The one-shot `Session.predict`, level 2's primitive, must agree with the
    // loop's own first forward. If it does not, every level-2 number describes a
    // model nobody renders with.
    const v_oneshot = try gpa.alloc(f32, lat_len);
    defer gpa.free(v_oneshot);
    try sess.predict(gpa, v_oneshot, x, lat_h, lat_w, sigmas[0], cond);

    for (0..opts.steps) |i| {
        try den.predict(gpa, v, x, sigmas[i], null);
        if (i == 0) try std.testing.expectEqualSlices(f32, v, v_oneshot);
        sampler.eulerStep(x, v, sigmas[i], sigmas[i + 1]);
    }

    var staged = try sess.decode(x, lat_h, lat_w, .{}, null);
    defer staged.deinit(gpa);

    try std.testing.expectEqual(whole.width, staged.width);
    try std.testing.expectEqual(whole.height, staged.height);
    try std.testing.expectEqualSlices(u8, whole.rgb, staged.rgb);
}

test "decode does not modify the caller's latent" {
    // `generate` is finished with its latent when it decodes, so denormalizing in
    // place was safe there; a caller holding the latent for a drift curve is not,
    // and a silent rescale would corrupt every subsequent step.
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    inline for (.{ test_paths.dit, test_paths.te, test_paths.vae }) |p| try test_gate.requireModelFile(io, p);

    const opts: Options = .{
        .prompt = "x",
        .width = 128,
        .height = 128,
        .backend = .cpu,
        .dit_path = test_paths.dit,
        .text_encoder_path = test_paths.te,
        .vae_path = test_paths.vae,
    };
    var sess = try Session.init(io, gpa, opts, null);
    defer sess.deinit();

    const lat_h = opts.height / 8;
    const lat_w = opts.width / 8;
    const x = try gpa.alloc(f32, wan_vae.latent_channels * lat_h * lat_w);
    defer gpa.free(x);
    sampler.fillNoise(x, 7);
    const before = try gpa.dupe(f32, x);
    defer gpa.free(before);

    var img = try sess.decode(x, lat_h, lat_w, .{}, null);
    defer img.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 128), img.width);
    try std.testing.expectEqualSlices(f32, before, x);
}

test "stepLevels is the session's schedule, read as noise levels" {
    // The levels `lora-schedule-test` printed for krea2 at 4 steps and 256x256
    // from a loaded session; a UI preview that disagreed would label the wrong
    // steps. SD's level is its timestep fraction, falling from near 1 to 0.
    const gpa = std.testing.allocator;
    const k = try stepLevels(gpa, .krea2, 256, 256, 4, null);
    defer gpa.free(k);
    errdefer std.debug.print("krea2 levels {any}\n", .{k});
    try std.testing.expectEqual(@as(usize, 4), k.len);
    for (k, [_]f32{ 1.0, 0.9045, 0.7595, 0.5128 }) |got, want| try std.testing.expectApproxEqAbs(want, got, 5e-5);

    const sd = try stepLevels(gpa, .sd15, 512, 512, 10, null);
    defer gpa.free(sd);
    errdefer std.debug.print("sd15 levels {any}\n", .{sd});
    try std.testing.expect(sd[0] > 0.99 and sd[0] <= 1);
    for (sd[1..], sd[0 .. sd.len - 1]) |b, a| try std.testing.expect(b < a);
    // The last step starts at the ladder's smallest sigma, which is timestep 0.
    try std.testing.expectEqual(@as(f32, 0), sd[sd.len - 1]);
}

test "a CFG denoiser needs a negative conditioning" {
    // The two go together; accepting cfg != 1 with no negative cond would
    // dereference null inside the sampling loop.
    const gpa = std.testing.allocator;
    var sess: Session = init_defaults.of(Session);
    sess.gpa = gpa;
    sess.gpu_ctx = null;
    sess.cu_be = null;
    try std.testing.expectError(
        error.CfgNeedsNegativeCond,
        sess.denoiser(gpa, .{ .data = &.{}, .seq = 0 }, null, 2.5, 16, 16, &.{ 1.0, 0.0 }),
    );
}

test "Container picks the reader by magic, not by extension" {
    // A misnamed checkpoint reaching the wrong parser reports `InvalidHeader`, which
    // says nothing about the real problem. Sniffing means the name is irrelevant; only
    // the bytes decide.
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    // A minimal valid safetensors, deliberately named `.gguf`.
    const header =
        \\{"w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}
    ;
    var st_bytes: [8 + header.len + 8]u8 = undefined;
    std.mem.writeInt(u64, st_bytes[0..8], header.len, .little);
    @memcpy(st_bytes[8..][0..header.len], header);
    const vals = [2]f32{ 1.5, -2.5 };
    @memcpy(st_bytes[8 + header.len ..], std.mem.sliceAsBytes(&vals));
    {
        const f = try tmp.dir.createFile(io, "lying.gguf", .{ .truncate = true });
        defer f.close(io);
        var buf: [64]u8 = undefined;
        var w = f.writer(io, &buf);
        try w.interface.writeAll(&st_bytes);
        try w.interface.flush();
    }

    var c = try Container.openIn(gpa, io, tmp.dir, "lying.gguf");
    defer c.deinit();
    try std.testing.expect(c == .safetensors);
    try std.testing.expectEqual(@as(usize, 1), c.store().count());
    try std.testing.expectEqual(@as(usize, 8), c.payloadLen());
}

test "family detection reads the denoiser's own tensor names" {
    // Name-based rather than flag-based on purpose: a mistyped `--arch` in front of a
    // measurement is exactly the kind of input error the whole harness exists to rule
    // out. Both spellings of each family must resolve, a full single-file checkpoint
    // keeps the LDM container prefix, and ggufy's model-only GGUF strips it.
    const gpa = std.testing.allocator;

    // The SDXL cases carry the SD1.5 stem as well, because that is what a real
    // SDXL checkpoint looks like: both are LDM UNets with the same `input_blocks.0.0`.
    // So these two cases are the ones that pin the *order* of the checks, testing SDXL
    // with `label_emb` alone would pass even if the stem were read first, and every SDXL
    // checkpoint would then load as SD1.5 and fail on a missing fourth level.
    const cases = [_]struct { names: []const []const u8, want: Family }{
        .{ .names = &.{"model.diffusion_model.input_blocks.0.0.weight"}, .want = .sd15 },
        .{ .names = &.{"input_blocks.0.0.weight"}, .want = .sd15 },
        .{ .names = &.{ "model.diffusion_model.input_blocks.0.0.weight", "model.diffusion_model.label_emb.0.0.weight" }, .want = .sdxl },
        .{ .names = &.{ "input_blocks.0.0.weight", "label_emb.0.0.weight" }, .want = .sdxl },
        .{ .names = &.{"model.diffusion_model.blocks.0.attn.wq.weight"}, .want = .krea2 },
        .{ .names = &.{"blocks.0.attn.wq.weight"}, .want = .krea2 },
        // Z-Image needs BOTH tensors, which is ComfyUI's own test:
        // `cap_embedder.1.weight` alone is shared with stock Lumina 2 and OmniGen2,
        // and the `noise_refiner` qk-norm is what says this is the NextDiT shape.
        // These cases therefore also pin that a `cap_embedder` on its own is NOT
        // enough (the negative case below).
        .{ .names = &.{ "model.diffusion_model.cap_embedder.1.weight", "model.diffusion_model.noise_refiner.0.attention.k_norm.weight" }, .want = .zimage },
        .{ .names = &.{ "cap_embedder.1.weight", "noise_refiner.0.attention.k_norm.weight" }, .want = .zimage },
        // The Anima cases carry the Cosmos-Predict2 trunk tensor as well,
        // because that is what a real Anima checkpoint looks like: it IS a
        // `MiniTrainDIT`, so `blocks.0.mlp.layer1.weight` is shared with stock Cosmos
        // and is NOT a usable probe. `model_detection` upgrades `"cosmos_predict2"`
        // to `"anima"` purely on the adapter's presence, and these cases pin that the
        // adapter is what decides (the negative case below is the other half).
        .{ .names = &.{ "model.diffusion_model.blocks.0.mlp.layer1.weight", "model.diffusion_model.llm_adapter.blocks.0.cross_attn.q_proj.weight" }, .want = .anima },
        .{ .names = &.{ "blocks.0.mlp.layer1.weight", "llm_adapter.blocks.0.cross_attn.q_proj.weight" }, .want = .anima },
        // MiniMax H3 needs BOTH patch projections, ComfyUI's own test: one
        // projection per stream is what makes it a joint audio-video model. The
        // negative case below pins that the video one alone is not enough.
        .{ .names = &.{ "model.diffusion_model.video_patch_proj.weight", "model.diffusion_model.audio_patch_proj.weight", "model.diffusion_model.condition_proj.weight" }, .want = .minimax_h3 },
        .{ .names = &.{ "video_patch_proj.weight", "audio_patch_proj.weight", "condition_proj.weight" }, .want = .minimax_h3 },
        // The image release is the same trunk with no audio stream.
        .{ .names = &.{ "model.diffusion_model.video_patch_proj.weight", "model.diffusion_model.condition_proj.weight" }, .want = .minimax_h3_image },
        .{ .names = &.{ "video_patch_proj.weight", "condition_proj.weight" }, .want = .minimax_h3_image },
    };
    for (cases) |c| {
        var buf: [512]u8 = undefined;
        var fbs = std.Io.Writer.fixed(&buf);
        try fbs.writeByte('{');
        for (c.names, 0..) |nm, i| {
            if (i > 0) try fbs.writeByte(',');
            try fbs.print("\"{s}\":{{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]}}", .{nm});
        }
        try fbs.writeByte('}');
        const header = fbs.buffered();
        const file = try gpa.alloc(u8, 8 + header.len + 8);
        defer gpa.free(file);
        std.mem.writeInt(u64, file[0..8], header.len, .little);
        @memcpy(file[8..][0..header.len], header);
        @memset(file[8 + header.len ..], 0);

        var st = try safetensors.SafeTensors.initFromSlice(gpa, file);
        defer st.deinit();
        try std.testing.expectEqual(c.want, try detectFamily(.{ .safetensors = &st }));
        // And the component resolver finds the denoiser under whichever spelling the
        // file used, handing back a store in which it sits at the root.
        var r = try resolveComponent(gpa, c.want, .denoiser, .{ .safetensors = &st }, null, false);
        defer if (r.view) |v| {
            v.deinit(gpa);
            gpa.destroy(v);
        };
        const probe = (try componentSpec(c.want, .denoiser)).probes[0];
        try std.testing.expect(r.store.get(probe) != null);
    }

    // A checkpoint of neither family is an error, not a default: silently treating an
    // unknown architecture as krea2 would fail deep inside a weight load.
    {
        const header = "{\"nonsense.weight\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]}}";
        var file: [8 + header.len + 8]u8 = undefined;
        std.mem.writeInt(u64, file[0..8], header.len, .little);
        @memcpy(file[8..][0..header.len], header);
        @memset(file[8 + header.len ..], 0);
        var st = try safetensors.SafeTensors.initFromSlice(gpa, &file);
        defer st.deinit();
        try std.testing.expectError(error.UnknownArchitecture, detectFamily(.{ .safetensors = &st }));
    }

    // `cap_embedder.1.weight` on its OWN is not Z-Image: stock Lumina 2 and
    // OmniGen2 have it too. This case is what gives the two-tensor probe teeth,
    // without it, a single-tensor test would pass either way.
    {
        const header = "{\"cap_embedder.1.weight\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]}}";
        var file: [8 + header.len + 8]u8 = undefined;
        std.mem.writeInt(u64, file[0..8], header.len, .little);
        @memcpy(file[8..][0..header.len], header);
        @memset(file[8 + header.len ..], 0);
        var st = try safetensors.SafeTensors.initFromSlice(gpa, &file);
        defer st.deinit();
        try std.testing.expectError(error.UnknownArchitecture, detectFamily(.{ .safetensors = &st }));
    }

    // H3's video patch projection ALONE is not H3. Without this the two-tensor
    // probe has no teeth: a single-tensor test would pass either way, and the
    // pair is precisely what says both streams are denoised together.
    {
        const header = "{\"video_patch_proj.weight\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]}}";
        var file: [8 + header.len + 8]u8 = undefined;
        std.mem.writeInt(u64, file[0..8], header.len, .little);
        @memcpy(file[8..][0..header.len], header);
        @memset(file[8 + header.len ..], 0);
        var st = try safetensors.SafeTensors.initFromSlice(gpa, &file);
        defer st.deinit();
        try std.testing.expectError(error.UnknownArchitecture, detectFamily(.{ .safetensors = &st }));
    }

    // And the same shape for Anima: a Cosmos-Predict2 trunk WITHOUT the adapter is
    // not Anima, and must be reported rather than loaded as one and then failing on
    // ~100 missing adapter tensors. This is what gives the adapter probe teeth, a
    // probe on `blocks.0.mlp.layer1.weight` would pass the positive cases above and
    // this one too.
    {
        const header = "{\"blocks.0.mlp.layer1.weight\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]}}";
        var file: [8 + header.len + 8]u8 = undefined;
        std.mem.writeInt(u64, file[0..8], header.len, .little);
        @memcpy(file[8..][0..header.len], header);
        @memset(file[8 + header.len ..], 0);
        var st = try safetensors.SafeTensors.initFromSlice(gpa, &file);
        defer st.deinit();
        try std.testing.expectError(error.UnknownArchitecture, detectFamily(.{ .safetensors = &st }));
    }
}

test "each family's schedule shift and defaulted component paths are its own" {
    // Three constants that produce a plausible image when wrong, so none of them
    // can be left to a shared default:
    //
    //  - the SHIFT. Z-Image trained on 3.0 and krea2 on 1.15, and `Options.shift`
    //    defaults to krea2's. At 8 steps the wrong one is the difference between a
    //    finished image and a smeared one, a valid schedule with the steps in the
    //    wrong places, not an error.
    //  - the two DEFAULTED component paths. `Options`' are krea2's files, and
    //    handing krea2's Qwen3-VL encoder to Z-Image resolves to nothing (its
    //    language model is nested a level deeper), which reports
    //    `ComponentNotInCheckpoint`, the exact failure a joined SD1.5 checkpoint hit.
    try std.testing.expectEqual(sampler.default_shift, defaultShift(.krea2));
    try std.testing.expectEqual(@as(f32, 3.0), defaultShift(.zimage));
    try std.testing.expect(defaultShift(.krea2) != defaultShift(.zimage));

    // Only an EXPLICIT request overrides the family's own value.
    var sess: Session = init_defaults.of(Session);
    sess.models = .{ .zimage = undefined };
    try std.testing.expectEqual(@as(f32, 3.0), sess.resolvedShift(.{ .prompt = "" }));
    try std.testing.expectEqual(@as(f32, 1.7), sess.resolvedShift(.{ .prompt = "", .shift = 1.7, .explicit_shift = true }));
    sess.models = .{ .krea2 = undefined };
    try std.testing.expectEqual(sampler.default_shift, sess.resolvedShift(.{ .prompt = "" }));

    // Z-Image names its own side files; every other family keeps using `Options`'.
    try std.testing.expect(defaultComponentPath(.zimage, .conditioner).len > 0);
    try std.testing.expect(defaultComponentPath(.zimage, .decoder).len > 0);
    try std.testing.expectEqual(@as(usize, 0), defaultComponentPath(.krea2, .conditioner).len);

    // --- Anima ------------------------------------------------------------
    // Its shift is numerically Z-Image's 3.0 over a bit-identical table, but read
    // from `anima`'s own constant so a retrain of either can move independently.
    try std.testing.expectEqual(@as(f32, 3.0), defaultShift(.anima));
    sess.models = .{ .anima = undefined };
    try std.testing.expectEqual(@as(f32, 3.0), sess.resolvedShift(.{ .prompt = "" }));

    // --- MiniMax H3 -------------------------------------------------------
    // 12.0, four times any other family's, and it is the VIDEO shift: the audio
    // stream's 3.0 is derived from it inside the model rather than being a second
    // schedule. Sampling H3 on krea2's 1.15 is a valid schedule with the steps in
    // entirely the wrong places.
    try std.testing.expectEqual(@as(f32, 12.0), defaultShift(.minimax_h3));
    try std.testing.expect(defaultShift(.minimax_h3) != defaultShift(.anima));
    sess.models = .{ .minimax_h3 = undefined };
    try std.testing.expectEqual(@as(f32, 12.0), sess.resolvedShift(.{ .prompt = "" }));

    // Anima names a default ENCODER but deliberately no default decoder: its
    // VAE is normally bundled in the denoiser checkpoint, and naming a path here would
    // send the resolver at a file that has nothing to do with this family, the same
    // failure a joined SD1.5 checkpoint hit when a *defaulted* path was treated as a
    // request. A defaulted path that does not exist is not an error; the resolver
    // falls through to the checkpoint's own copy.
    try std.testing.expect(defaultComponentPath(.anima, .conditioner).len > 0);
    try std.testing.expectEqual(@as(usize, 0), defaultComponentPath(.anima, .decoder).len);

    // Anima's decoder probe is the WAN VAE's (`decoder.conv1.weight`), not the
    // `AutoencoderKL` one the SD family and Z-Image use, the two namings are
    // disjoint, which is what stops a wrong side file being accepted here.
    const a_dec = try componentSpec(.anima, .decoder);
    const k_dec = try componentSpec(.krea2, .decoder);
    const z_dec = try componentSpec(.zimage, .decoder);
    try std.testing.expectEqualStrings(k_dec.probes[0], a_dec.probes[0]);
    try std.testing.expect(!std.mem.eql(u8, z_dec.probes[0], a_dec.probes[0]));

    // ...and its conditioner probe is Z-Image's plain-Qwen3 one, not krea2's
    // VL-nested one: `model.embed_tokens.weight` vs `model.language_model....`.
    const a_cond = try componentSpec(.anima, .conditioner);
    const k_cond = try componentSpec(.krea2, .conditioner);
    try std.testing.expectEqualStrings("model.embed_tokens.weight", a_cond.probes[0]);
    try std.testing.expect(!std.mem.eql(u8, k_cond.probes[0], a_cond.probes[0]));

    // Unlike every other family here, Anima CAN apply prompt weights, on its T5
    // branch. See `supportsPromptWeights`.
    try std.testing.expect(supportsPromptWeights(.anima));
    try std.testing.expect(!supportsPromptWeights(.krea2));
    try std.testing.expect(!supportsPromptWeights(.zimage));
}

test "container style is orthogonal to family: bundled, split, and explicit override" {
    // Container style is orthogonal to the architecture: any family ships joined OR
    // split, an explicitly requested file overrides a bundled component, and a
    // DEFAULTED path never does.
    const gpa = std.testing.allocator;

    const Builder = struct {
        /// A one-tensor safetensors file under `name`.
        fn file(buf: []u8, name: []const u8) ![]u8 {
            var hdr: [512]u8 = undefined;
            const header = try std.mem.print(&hdr, "{{\"{s}\":{{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]}}}}", .{name});
            std.mem.writeInt(u64, buf[0..8], header.len, .little);
            @memcpy(buf[8..][0..header.len], header);
            @memset(buf[8 + header.len ..][0..8], 0);
            return buf[0 .. 8 + header.len + 8];
        }
    };

    // A "bundled" primary: the SD conditioner nested under the LDM prefix.
    var b1: [640]u8 = undefined;
    var bundled = try safetensors.SafeTensors.initFromSlice(gpa, try Builder.file(&b1, "cond_stage_model.transformer.text_model.final_layer_norm.weight"));
    defer bundled.deinit();
    // A separate conditioner file, bare HF spelling.
    var b2: [640]u8 = undefined;
    var side = try safetensors.SafeTensors.initFromSlice(gpa, try Builder.file(&b2, "text_model.final_layer_norm.weight"));
    defer side.deinit();

    const probe = (try componentSpec(.sd15, .conditioner)).probes[0];

    // 1. Bundled only: found inside the primary, through a prefix view.
    {
        var r = try resolveComponent(gpa, .sd15, .conditioner, .{ .safetensors = &bundled }, null, false);
        defer if (r.view) |v| {
            v.deinit(gpa);
            gpa.destroy(v);
        };
        try std.testing.expect(r.view != null);
        try std.testing.expect(r.store.get(probe) != null);
        // The view's namespace is the stripped one, or a consumer enumerating it
        // (the capture sanity gate) would miss on every name.
        try std.testing.expectEqual(@as(usize, 1), r.store.names().len);
        try std.testing.expectEqualStrings(probe, r.store.names()[0]);
    }

    // 2. Split: the primary has no conditioner, the side file does.
    {
        var unet: [640]u8 = undefined;
        var primary = try safetensors.SafeTensors.initFromSlice(gpa, try Builder.file(&unet, "model.diffusion_model.input_blocks.0.0.weight"));
        defer primary.deinit();
        var r = try resolveComponent(gpa, .sd15, .conditioner, .{ .safetensors = &primary }, .{ .safetensors = &side }, false);
        defer if (r.view) |v| {
            v.deinit(gpa);
            gpa.destroy(v);
        };
        try std.testing.expect(r.store.get(probe) != null);
    }

    // 3. Explicit override: the primary DOES carry one, and the flag still wins.
    {
        const r = try resolveComponent(gpa, .sd15, .conditioner, .{ .safetensors = &bundled }, .{ .safetensors = &side }, true);
        defer if (r.view) |v| {
            v.deinit(gpa);
            gpa.destroy(v);
        };
        // Which prefix resolved is how we know WHERE it came from: the side file
        // spells it `text_model.`, the bundle `cond_stage_model.transformer.text_model.`.
        // (Both are candidate spellings, so "no view" would not have distinguished
        // them, the first version of this test asserted that and was simply wrong.)
        try std.testing.expectEqualStrings("text_model.", r.view.?.prefix);
    }

    // 4. A *defaulted* side file does NOT override a bundled component. (This is the
    //    case that broke a joined SD checkpoint: the default krea2 encoder path was
    //    treated as a request, so the resolver looked for CLIP inside qwen3.)
    {
        const r = try resolveComponent(gpa, .sd15, .conditioner, .{ .safetensors = &bundled }, .{ .safetensors = &side }, false);
        defer if (r.view) |v| {
            v.deinit(gpa);
            gpa.destroy(v);
        };
        try std.testing.expectEqualStrings("cond_stage_model.transformer.text_model.", r.view.?.prefix);
    }

    // 5. Nowhere at all is an error, not a silent fallback.
    {
        var empty: [640]u8 = undefined;
        var nothing = try safetensors.SafeTensors.initFromSlice(gpa, try Builder.file(&empty, "unrelated.weight"));
        defer nothing.deinit();
        try std.testing.expectError(
            error.ComponentNotInCheckpoint,
            resolveComponent(gpa, .sd15, .conditioner, .{ .safetensors = &nothing }, null, false),
        );
    }
}

test "the sampler's planar latent survives a round trip through the UNet's layout" {
    // The bug this pins reached a rendered image. The sampler works in planar
    // `[c][h][w]` (krea2's DiT and both VAEs do) while `sd_unet.forward` works in
    // channel-last `[h*w][c]`, and feeding one to the other is rms-preserving:
    // every value survives, only its position moves. Per-step magnitudes therefore
    // matched the reference to a fraction of a percent while the image became a
    // periodic streak pattern, and the UNet parity tests could not see it, because
    // they transpose explicitly before calling `forward`.
    const gpa = std.testing.allocator;
    const ch = 4;
    const h = 3;
    const w = 5;
    const plane = h * w;

    const planar = try gpa.alloc(f32, ch * plane);
    defer gpa.free(planar);
    for (planar, 0..) |*v, i| v.* = @floatFromInt(i);

    // Forward transposition, exactly as `predictSd` does it.
    const cl = try gpa.alloc(f32, ch * plane);
    defer gpa.free(cl);
    for (0..plane) |px| {
        for (0..ch) |c| cl[px * ch + c] = planar[c * plane + px];
    }
    // Channel-last means a position's channels are adjacent.
    try std.testing.expectEqual(planar[0], cl[0]);
    try std.testing.expectEqual(planar[plane], cl[1]);
    try std.testing.expectEqual(planar[2 * plane], cl[2]);

    const back = try gpa.alloc(f32, ch * plane);
    defer gpa.free(back);
    channelLastToPlanar(back, cl, ch, plane);
    try std.testing.expectEqualSlices(f32, planar, back);

    // And the property that makes the bug so quiet: the wrong layout has the SAME
    // norm. Any test that only checks magnitudes passes on scrambled data.
    var n_planar: f64 = 0;
    var n_cl: f64 = 0;
    for (planar, cl) |a, b| {
        n_planar += a * a;
        n_cl += b * b;
    }
    try std.testing.expectEqual(n_planar, n_cl);
}

test "a scheduled prompt deduplicates by text and indexes every step" {
    // The dedup is the load-bearing part: `[a|b]` contributes a schedule entry per STEP
    // (upstream's `collect_steps` does), so without it a 35-step render would encode 35
    // conditionings for 2 prompts and build 35 device sessions per branch.
    const gpa = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();

    {
        const plan = try planSchedule(arena.allocator(), gpa, "[a|b] cat", 35);
        defer gpa.free(plan.at);
        try std.testing.expectEqual(@as(usize, 2), plan.texts.len);
        try std.testing.expectEqual(@as(usize, 35), plan.at.len);
        // Alternating, 1-based: step 1 -> "a", step 2 -> "b", ...
        try std.testing.expectEqualStrings("a cat", plan.texts[0]);
        try std.testing.expectEqualStrings("b cat", plan.texts[1]);
        for (plan.at, 0..) |ix, step| try std.testing.expectEqual(@as(u8, @intCast(step % 2)), ix);
    }
    {
        // Prompt editing: one boundary, so two texts and a step index that switches once.
        const plan = try planSchedule(arena.allocator(), gpa, "a [cat:dog:0.5] b", 10);
        defer gpa.free(plan.at);
        try std.testing.expectEqual(@as(usize, 2), plan.texts.len);
        try std.testing.expectEqualStrings("a cat b", plan.texts[0]);
        try std.testing.expectEqualStrings("a dog b", plan.texts[1]);
        for (plan.at[0..5]) |ix| try std.testing.expectEqual(@as(u8, 0), ix);
        for (plan.at[5..]) |ix| try std.testing.expectEqual(@as(u8, 1), ix);
    }
    {
        // No scheduling syntax: one text, every step on it. This is the path every
        // ComfyUI-dialect prompt and most A1111 prompts take, so it must stay trivial.
        const plan = try planSchedule(arena.allocator(), gpa, "1girl, (shiny skin:1.1)", 20);
        defer gpa.free(plan.at);
        try std.testing.expectEqual(@as(usize, 1), plan.texts.len);
        for (plan.at) |ix| try std.testing.expectEqual(@as(u8, 0), ix);
    }
}

test "Cond entry accessors treat the parent as entry 0" {
    // The compatibility claim that keeps ggufy and the composed-stages equality working:
    // a Cond with no schedule has exactly one entry and it is itself.
    const gpa = std.testing.allocator;
    var plain: Cond = .{ .data = try gpa.alloc(f32, 4), .seq = 1 };
    defer plain.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 1), plain.entryCount());
    try std.testing.expectEqual(&plain, plain.entry(0));

    const extra = try gpa.alloc(Cond, 1);
    extra[0] = .{ .data = try gpa.alloc(f32, 4), .seq = 2 };
    const at = try gpa.alloc(u8, 4);
    @memcpy(at, &[_]u8{ 0, 1, 1, 0 });
    var sched: Cond = .{ .data = try gpa.alloc(f32, 4), .seq = 1, .sched = .{ .extra = extra, .at = at } };
    defer sched.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 2), sched.entryCount());
    try std.testing.expectEqual(@as(usize, 2), sched.entry(1).seq);
    try std.testing.expectEqual(@as(usize, 1), sched.sched.?.indexAt(2));
    // Past the end clamps to the last step rather than reading out of bounds, a schedule
    // built for fewer steps than the render still resolves.
    try std.testing.expectEqual(@as(usize, 0), sched.sched.?.indexAt(99));
}

test "compat resolves A1111's three sampling defaults, and a per-knob override wins" {
    // All THREE, which is the point of the aggregate: A1111 disagrees with ComfyUI on
    // every one of them, and the render only reproduces if they all flip together. A
    // future edit that added a fourth convention to `.a1111` while leaving one at
    // ComfyUI's value is exactly what this catches.
    const a: CompatConfig = .of(.a1111);
    try std.testing.expectEqual(noise_mod.Source.nv_philox, a.noise_src);
    try std.testing.expectEqual(false, a.sgm_noise_multiplier);
    try std.testing.expectEqual(false, a.quantize_timestep);

    const c: CompatConfig = .of(.comfy);
    try std.testing.expectEqual(noise_mod.Source.torch_cpu, c.noise_src);
    try std.testing.expectEqual(true, c.sgm_noise_multiplier);
    try std.testing.expectEqual(true, c.quantize_timestep);

    // The default stays ComfyUI's, since that is what every render here reproduced
    // before this was selectable.
    const dflt: Options = .{ .prompt = "x" };
    try std.testing.expectEqual(c, dflt.compatConfig());

    // An override beats the aggregate in both directions, an A1111 user who set
    // `randn_source` to CPU, or a ComfyUI user probing just the RNG.
    var o: Options = .{ .prompt = "x", .compat = .a1111, .rng = .torch_cpu };
    var got = o.compatConfig();
    try std.testing.expectEqual(noise_mod.Source.torch_cpu, got.noise_src);
    try std.testing.expectEqual(false, got.sgm_noise_multiplier); // the others untouched

    o = .{ .prompt = "x", .rng = .nv_philox, .quantize_timestep = false };
    got = o.compatConfig();
    try std.testing.expectEqual(noise_mod.Source.nv_philox, got.noise_src);
    try std.testing.expectEqual(true, got.sgm_noise_multiplier);
    try std.testing.expectEqual(false, got.quantize_timestep);
}

test "the timestep quantization switch is not a no-op on a real schedule" {
    // The cheap half of `--compat a1111` to get wrong silently: both branches return a
    // well-defined timestep and neither errors, so nothing but a render comparison
    // notices. Pin that they actually differ, and that only one of them is integral.
    const gpa = std.testing.allocator;
    const ladder = try sampler.sdSigmasFull(gpa);
    defer gpa.free(ladder);
    const sigmas = try sampler.sdSchedule(gpa, 8);
    defer gpa.free(sigmas);

    var any_differ = false;
    for (sigmas[0..8]) |sg| {
        const q = sampler.sdModelTimestep(ladder, sg);
        const f = sampler.sdTimestepForSigma(ladder, sg);
        try std.testing.expectEqual(@round(q), q);
        if (@abs(q - f) > 0.05) any_differ = true;
    }
    try std.testing.expect(any_differ);
}

test "prompt-weight support is read off the encoder, not a list of architectures" {
    // The predicate must come from the ENCODER. SD.Next's equivalent is a substring match
    // on pipeline class names, and its own file shows the failure mode: Chroma and HiDream
    // commented out of the list, and a `'Flux2' not in cls` guard bolted on so the `Flux`
    // substring does not swallow a different architecture. Ours cannot drift, and a new
    // encoder that declares nothing fails to compile rather than defaulting.
    try std.testing.expect(!supportsPromptWeights(.krea2));
    try std.testing.expect(supportsPromptWeights(.sd15));
    try std.testing.expect(supportsPromptWeights(.sdxl));
    // Read through the encoder types, so this test fails if a declaration is flipped without
    // the pipeline noticing.
    try std.testing.expectEqual(clip_text.TextEncoder.supports_prompt_weights, supportsPromptWeights(.sdxl));
    try std.testing.expectEqual(qwen3.TextEncoder.supports_prompt_weights, supportsPromptWeights(.krea2));
}

test "an unweightable prompt is reported as such, never refused" {
    // History, because the behaviour reversed twice: a BLANKET
    // `error.PromptSyntaxUnsupportedForFamily` (reported as "why does krea2 report
    // PromptSyntaxUnsupportedForFamily?"), then a refusal narrowed to weighted prompts, now a
    // warning. See `weightsWouldBeDropped` for what settled it. Returning a bool rather than
    // logging is also what lets this test stay silent on success.
    const gpa = std.testing.allocator;
    const o: EncodeOptions = .{ .prompt_syntax = .a1111 };

    for ([_][]const u8{
        "a cat sitting on a mat",
        "", // an empty negative goes through the same path
        "a cat, BREAK, best quality", // a boundary krea2 has no concept of either way
        "a cat \\(cute\\) on a mat", // escaped parens are literal text, weight 1.0
    }) |text| {
        errdefer std.debug.print("nothing should be dropped from: '{s}'\n", .{text});
        try std.testing.expect(!try Session.weightsWouldBeDropped(gpa, text, o));
    }

    // Real weights: reported, so the caller can say so, and the render still proceeds.
    for ([_][]const u8{
        "a (cat:1.3) on a mat",
        "a (cat) on a mat", // bare parens are 1.1 under this dialect
        "a [cat] on a mat", // and brackets are 1/1.1 de-emphasis, not literal text
    }) |text| {
        errdefer std.debug.print("weights should have been noticed in: '{s}'\n", .{text});
        try std.testing.expect(try Session.weightsWouldBeDropped(gpa, text, o));
    }

    // `.ignore` already asked for the weights to be dropped, so there is nothing to report.
    try std.testing.expect(!try Session.weightsWouldBeDropped(gpa, "a (cat:1.3) on a mat", .{ .prompt_syntax = .a1111, .emphasis = .ignore }));

    // Per-step scheduling checked THROUGH `planSchedule`, not on the raw text: the
    // scheduling brackets are resolved before `encodeText` ever sees the prompt, so checking
    // `[cat:dog:0.5]` directly would describe a string the pipeline never passes, and would
    // read as de-emphasis, since a bare `[...]` is 1/1.1 once the schedule is stripped.
    for ([_][]const u8{ "a [cat:dog:0.5] on a mat", "a [cat|dog] on a mat" }) |text| {
        var arena_state = std.heap.ArenaAllocator.init(gpa);
        defer arena_state.deinit();
        const plan = try planSchedule(arena_state.allocator(), gpa, text, 4);
        defer gpa.free(plan.at);
        try std.testing.expectEqual(@as(usize, 2), plan.texts.len); // it really did schedule
        for (plan.texts) |t| try std.testing.expect(!try Session.weightsWouldBeDropped(gpa, t, o));
    }
}

test "a still latent shape is a one-frame single-stream video shape" {
    // Every image family goes through the same descriptor: t defaults to 1 and
    // there is no second stream, so the element count is the old
    // channels * h * w and nothing else changes for them.
    const still: LatentShape = .{ .channels = 16, .h = 96, .w = 64 };
    try std.testing.expectEqual(@as(usize, 1), still.t);
    try std.testing.expectEqual(@as(usize, 96 * 64), still.plane());
    try std.testing.expectEqual(@as(usize, 16 * 96 * 64), still.visualElems());
    try std.testing.expectEqual(@as(usize, 0), still.audioElems());
    try std.testing.expectEqual(still.visualElems(), still.elems());
    try std.testing.expect(!still.isVideo());
    // with no audio stream the split sits at the very end
    try std.testing.expectEqual(still.elems(), still.audioOffset());
}

test "an audio-video latent packs the audio stream after the visual one" {
    // MiniMax H3's development shape: 256x256, 5 frames
    const av: LatentShape = .{
        .channels = 24,
        .t = 2,
        .h = 16,
        .w = 16,
        .audio = .{ .channels = 32, .streams = 2, .t = 8 },
    };
    try std.testing.expect(av.isVideo());
    try std.testing.expectEqual(@as(usize, 24 * 2 * 256), av.visualElems());
    try std.testing.expectEqual(@as(usize, 32 * 2 * 8), av.audioElems());
    try std.testing.expectEqual(av.visualElems() + av.audioElems(), av.elems());
    // the audio slice of a packed buffer starts where the visual stream ends,
    // which is the split ComfyUI's own latent scaling keys on
    try std.testing.expectEqual(av.visualElems(), av.audioOffset());
    try std.testing.expectEqual(av.audioElems(), av.elems() - av.audioOffset());
}

test "latent shape equality distinguishes the audio stream" {
    const a: LatentShape = .{ .channels = 24, .t = 2, .h = 16, .w = 16 };
    var b = a;
    try std.testing.expect(a.eql(b));

    // a differing frame count is a different shape, which is what makes a
    // cached per-resolution workspace safe to reuse or not
    b.t = 3;
    try std.testing.expect(!a.eql(b));

    // and so is gaining or losing the second stream, even at equal visual dims
    b = a;
    b.audio = .{ .channels = 32, .streams = 2, .t = 8 };
    try std.testing.expect(!a.eql(b));
    try std.testing.expect(!b.eql(a));

    var c = b;
    c.audio.?.t = 9;
    try std.testing.expect(!b.eql(c));
}

test "clip indexes frames and reports its audio length per channel" {
    const gpa = std.testing.allocator;
    const w = 4;
    const h = 2;
    const frames = 3;
    var clip: Clip = .{
        .rgb = try gpa.alloc(u8, frames * h * w * 3),
        .frames = frames,
        .width = w,
        .height = h,
        .fps_num = 24,
        .audio = try gpa.alloc(f32, 10 * 2),
        .audio_channels = 2,
        .audio_sample_rate = 32000,
    };
    defer clip.deinit(gpa);

    try std.testing.expectEqual(@as(usize, h * w * 3), clip.frameBytes());
    // frames are back to back in one allocation, so frame i is a plain slice
    for (0..frames) |i| {
        @memset(clip.frame(i), @intCast(i + 1));
    }
    try std.testing.expectEqual(@as(u8, 1), clip.rgb[0]);
    try std.testing.expectEqual(@as(u8, 3), clip.rgb[clip.rgb.len - 1]);

    try std.testing.expect(clip.hasAudio());
    // interleaved, so the per-channel length is half the buffer
    try std.testing.expectEqual(@as(usize, 10), clip.audioFrames());
}

test "a silent clip carries no audio buffer" {
    const gpa = std.testing.allocator;
    var clip: Clip = .{
        .rgb = try gpa.alloc(u8, 3),
        .frames = 1,
        .width = 1,
        .height = 1,
        .fps_num = 24,
    };
    defer clip.deinit(gpa);
    try std.testing.expect(!clip.hasAudio());
    try std.testing.expectEqual(@as(usize, 0), clip.audioFrames());
    try std.testing.expectEqual(@as(u32, 1), clip.fps_den);
}

test "the two clip shifts fall back independently" {
    // `--shift` used to move BOTH the video schedule and the audio carry ratio,
    // because the audio shift was a module constant the video one was divided
    // into. That is how the same prompt rendered near-silent at shift 12 and
    // hard-clipped at shift 1. Overriding one must leave the other alone.
    var sess: Session = init_defaults.of(Session);
    sess.models = .{ .minimax_h3 = undefined };

    const both_default = sess.clipShifts(.{ .prompt = "" });
    try std.testing.expectEqual(minimax_h3.shift_video, both_default.video);
    try std.testing.expectEqual(minimax_h3.shift_audio, both_default.audio);

    const video_only = sess.clipShifts(.{ .prompt = "", .shift = 1.0 });
    try std.testing.expectEqual(@as(f32, 1.0), video_only.video);
    try std.testing.expectEqual(minimax_h3.shift_audio, video_only.audio);

    const audio_only = sess.clipShifts(.{ .prompt = "", .shift_audio = 0.25 });
    try std.testing.expectEqual(minimax_h3.shift_video, audio_only.video);
    try std.testing.expectEqual(@as(f32, 0.25), audio_only.audio);

    // The pair the ratio makes recoverable: moving both by the same factor keeps
    // the audio carry identical while the video schedule changes completely.
    const scaled = sess.clipShifts(.{ .prompt = "", .shift = 1.0, .shift_audio = 0.25 });
    try std.testing.expectApproxEqRel(both_default.carryScale(), scaled.carryScale(), 1e-6);
    try std.testing.expect(scaled.video != both_default.video);

    // `audioScale` reads the pair, and is 1.0 for a family without an audio
    // stream no matter what is passed.
    try std.testing.expectApproxEqRel(@as(f32, 4.0), sess.audioScale(both_default), 1e-6);
    sess.models = .{ .krea2 = undefined };
    try std.testing.expectEqual(@as(f32, 1.0), sess.audioScale(both_default));
}

test "a clip's parameters block records both shifts" {
    // A reader re-renders from this block, and H3's two shifts change the video
    // schedule AND the audio level, so recording only one is a wrong answer in
    // exactly the way a hardcoded field there would be.
    const gpa = std.testing.allocator;
    const base = try gpa.dupe(u8, "prompt\nSteps: 4, Sampler: Euler, Seed: 0");
    const out = try appendClipParams(gpa, base, .{ .video = 1.0, .audio = 0.25 });
    defer gpa.free(out);
    try std.testing.expect(std.mem.startsWith(u8, out, "prompt\nSteps: 4"));
    try std.testing.expect(std.mem.find(u8, out, "Shift: 1.0000") != null);
    try std.testing.expect(std.mem.find(u8, out, "Audio shift: 0.2500") != null);
    // The image path must be untouched: this only ever appends.
    try std.testing.expect(std.mem.find(u8, out, "Audio shift").? > std.mem.find(u8, out, "Shift:").?);
}

test "latent shape is the family's own, spatial downscale included" {
    var sess: Session = init_defaults.of(Session);

    // Every still-image family here is an 8x VAE, which is why `/ 8` used to be
    // hardcoded at the call sites.
    sess.models = .{ .krea2 = undefined };
    try std.testing.expectEqual(@as(usize, 8), sess.spatialDownscale());
    const still = try sess.latentShape(1024, 768, 1);
    try std.testing.expectEqual(@as(usize, 96), still.h);
    try std.testing.expectEqual(@as(usize, 128), still.w);
    try std.testing.expectEqual(@as(usize, 1), still.t);
    try std.testing.expect(still.audio == null);
    try std.testing.expectEqual(@as(usize, 1), sess.pixelFrames(still));

    // A still family asked for a clip is a programming error, not an argument
    // quietly ignored.
    try std.testing.expectError(error.FamilyIsNotVideo, sess.latentShape(1024, 768, 24));

    // H3's video VAE is 16x, so the SAME pixel size is a different latent. This
    // is the one that would have been silently wrong under the old hardcode.
    sess.models = .{ .minimax_h3 = undefined };
    try std.testing.expectEqual(@as(usize, 16), sess.spatialDownscale());
    const clip = try sess.latentShape(1344, 768, 124);
    try std.testing.expectEqual(@as(usize, 48), clip.h);
    try std.testing.expectEqual(@as(usize, 84), clip.w);
    try std.testing.expectEqual(@as(usize, 24), clip.channels);
    // the default ~5s render
    try std.testing.expectEqual(@as(usize, 37), clip.t);
    try std.testing.expectEqual(@as(usize, 124), sess.pixelFrames(clip));
    // and it carries an audio stream, sized off the same frame count
    try std.testing.expectEqual(@as(usize, 207), clip.audio.?.t);
    try std.testing.expectEqual(@as(usize, 2), clip.audio.?.streams);
    try std.testing.expectEqual(@as(usize, 32), clip.audio.?.channels);
}

test "a requested frame count snaps to the family's grid" {
    var sess: Session = init_defaults.of(Session);
    sess.models = .{ .minimax_h3 = undefined };

    // H3 only accepts 17k + 5 frames, so a caller must read the result back
    // rather than assume its request survived. 100 is not on the grid; 107 is.
    const asked = try sess.latentShape(512, 512, 100);
    try std.testing.expectEqual(@as(usize, 107), sess.pixelFrames(asked));
    try std.testing.expect(sess.pixelFrames(asked) != 100);

    // an on-grid request is left alone
    const exact = try sess.latentShape(512, 512, 124);
    try std.testing.expectEqual(@as(usize, 124), sess.pixelFrames(exact));

    // and the shortest clip is 5 frames, whatever was asked for
    const tiny = try sess.latentShape(512, 512, 1);
    try std.testing.expectEqual(@as(usize, 5), sess.pixelFrames(tiny));
    try std.testing.expectEqual(@as(usize, 2), tiny.t);
}

test "a continuation's preserved rows ride the flow line between noise and source" {
    // `placePreserved` is the whole user-facing half of a denoise mask: the trunk is
    // told those rows are clean, and this is what makes them BE the source. At sigma
    // 1 they are the initial noise, at sigma 0 the source exactly, and in between
    // the straight line -- which is where the reference's `scale_latent_inpaint`
    // (inherited flow noise-scaling) puts them.
    const gpa = std.testing.allocator;
    const shape: LatentShape = .{
        .channels = minimax_h3.latent_channels,
        .t = 4,
        .h = 2,
        .w = 3,
        .audio = .{ .channels = minimax_h3.audio_latent_channels, .streams = 2, .t = 6 },
    };
    const cont: Session.Continuation = .{
        .ref = &.{},
        .video_mask = &.{},
        .audio_mask = &.{},
        .frames = 5,
        .latent_t = 2, // a temporal PREFIX, not the whole thing
        .audio_t = 3,
    };

    const n = shape.elems();
    const noise = try gpa.alloc(f32, n);
    defer gpa.free(noise);
    const ref = try gpa.alloc(f32, n);
    defer gpa.free(ref);
    const x = try gpa.alloc(f32, n);
    defer gpa.free(x);
    for (noise, 0..) |*q, i| q.* = @floatFromInt(i % 97);
    for (ref, 0..) |*q, i| q.* = -@as(f32, @floatFromInt(i % 31));

    // sigma 0: the preserved prefix is the source, the rest is untouched.
    @memset(x, 12345.0);
    Session.placePreserved(x, noise, ref, shape, cont, 0.0);
    const hw = shape.h * shape.w;
    for (0..minimax_h3.latent_channels) |c| {
        const off = c * shape.t * hw;
        for (0..shape.t * hw) |j| {
            if (j < cont.latent_t * hw) {
                try std.testing.expectEqual(ref[off + j], x[off + j]);
            } else {
                // Past the prefix nothing was written, or a continuation would be
                // silently overwriting the rows it is supposed to generate.
                try std.testing.expectEqual(@as(f32, 12345.0), x[off + j]);
            }
        }
    }
    // ...and the audio half, whose prefix is per stereo channel, not per buffer.
    const base = shape.audioOffset();
    const at = shape.audio.?.t;
    for (0..minimax_h3.audio_latent_channels) |c| {
        for (0..2) |sc| {
            const off = base + (c * 2 + sc) * at;
            for (0..at) |i| {
                if (i < cont.audio_t) {
                    try std.testing.expectEqual(ref[off + i], x[off + i]);
                } else {
                    try std.testing.expectEqual(@as(f32, 12345.0), x[off + i]);
                }
            }
        }
    }

    // sigma 1: the initial noise.
    @memset(x, 0);
    Session.placePreserved(x, noise, ref, shape, cont, 1.0);
    for (0..cont.latent_t * hw) |j| try std.testing.expectEqual(noise[j], x[j]);

    // ...and the midpoint is the average, i.e. a straight line.
    @memset(x, 0);
    Session.placePreserved(x, noise, ref, shape, cont, 0.5);
    for (0..cont.latent_t * hw) |j| {
        try std.testing.expectApproxEqAbs(0.5 * (noise[j] + ref[j]), x[j], 1e-5);
    }

    // An audio-less continuation touches only the video half.
    var no_audio = cont;
    no_audio.audio_t = 0;
    @memset(x, 7.0);
    Session.placePreserved(x, noise, ref, shape, no_audio, 0.0);
    for (x[base..]) |q| try std.testing.expectEqual(@as(f32, 7.0), q);
}

test "a video latent's preview reads the temporal stride, not the plane" {
    // The trap: a video latent is planar [c][t][h][w], so channel c's frame f
    // starts at (c*t + f)*plane. Reading it with an image family's `c*plane`
    // stride previews channel 0 of several FRAMES as if they were several
    // CHANNELS of one, which has plausible structure and wrong colours.
    const gpa = std.testing.allocator;
    var sess: Session = init_defaults.of(Session);
    sess.models = .{ .minimax_h3 = undefined };

    const h = 4;
    const w = 4;
    const t = 3;
    const plane = h * w;
    const z = try gpa.alloc(f32, minimax_h3.latent_channels * t * plane);
    defer gpa.free(z);
    // make each frame distinct, and constant within itself
    for (0..minimax_h3.latent_channels) |c| {
        for (0..t) |f| {
            const v = @as(f32, @floatFromInt(f)) * 0.25 - 0.25;
            @memset(z[(c * t + f) * plane ..][0..plane], v);
        }
    }

    const shape: LatentShape = .{ .channels = minimax_h3.latent_channels, .t = t, .h = h, .w = w };
    var per_frame: [t][]u8 = undefined;
    for (0..t) |f| {
        const rgb = try gpa.alloc(u8, plane * 3);
        sess.latentPreviewInto(rgb, z, shape, f);
        per_frame[f] = rgb;
    }
    defer for (per_frame) |b| gpa.free(b);

    // each frame previews differently, so `frame` is genuinely being honoured
    try std.testing.expect(!std.mem.eql(u8, per_frame[0], per_frame[1]));
    try std.testing.expect(!std.mem.eql(u8, per_frame[1], per_frame[2]));
    // and a frame is constant across its pixels, because its latent is
    for (per_frame) |b| {
        for (0..plane) |p| {
            try std.testing.expectEqualSlices(u8, b[0..3], b[p * 3 ..][0..3]);
        }
    }
}

/// The real MiniMax H3 denoiser. Named here rather than reusing
/// `minimax_h3.zig`'s copy because this is the *resolver's* view of it: the
/// question is whether `detectFamily` and `resolveComponent` agree with the file
/// on disk, which synthetic headers cannot answer.
const h3_dit_path = build_options.model_root ++ "/diffusion_models/h3/10erosMaxInt8Ref2va_v10Beta.safetensors";

test "the real H3 checkpoint detects and resolves as MiniMax H3" {
    // The synthetic-header cases above pin the detection RULES; this pins that
    // the rules match a real file. A probe naming a tensor the checkpoint spells
    // differently passes every synthetic test and reports
    // `UnknownArchitecture` on the only file that matters.
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    try test_gate.requireModelFile(io, h3_dit_path);

    var st = try safetensors.SafeTensors.open(gpa, io, h3_dit_path);
    defer st.deinit();
    const store: weights_mod.WeightStore = .{ .safetensors = &st };

    try std.testing.expectEqual(Family.minimax_h3, try detectFamily(store));

    // and the denoiser resolves out of it, at the root (this checkpoint carries
    // no container prefix), so a loader never sees the spelling
    var r = try resolveComponent(gpa, .minimax_h3, .denoiser, store, null, false);
    defer if (r.view) |v| {
        v.deinit(gpa);
        gpa.destroy(v);
    };
    try std.testing.expect(r.store.get(minimax_h3_video_probe) != null);
    try std.testing.expect(r.store.get(minimax_h3_audio_probe) != null);

    // H3 is the one family with a second decoder, and this checkpoint is the DiT
    // alone: neither VAE is bundled, so both must report rather than resolve to
    // some other tensor that happens to match.
    try std.testing.expectError(
        error.ComponentNotInCheckpoint,
        resolveComponent(gpa, .minimax_h3, .decoder, store, null, false),
    );
    try std.testing.expectError(
        error.ComponentNotInCheckpoint,
        resolveComponent(gpa, .minimax_h3, .decoder2, store, null, false),
    );
    // ...and it is not an SDXL-style two-tower family, so there is no second
    // conditioner to ask for at all. A different error from the one above: this
    // is a programming error, not a missing file.
    try std.testing.expectError(error.NoSuchComponent, componentSpec(.minimax_h3, .conditioner2));
}

// ---------------------------------------------------------------------------
// Conditioning noise
// ---------------------------------------------------------------------------

test "a conditioning layout addresses every element exactly once" {
    // Three shapes that differ in the ways the families do: a plain one, SDXL's two
    // unequal segments, and SenseNova's depth-outermost order. A layout that
    // mis-addresses any of them writes a depth curve across the wrong axis and
    // renders something plausible.
    const cases = [_]Session.CondLayout{
        .{ .rows = 5, .segs = 1, .w = 7 },
        .{ .rows = 4, .segs = 12, .w = 3 },
        .{ .rows = 6, .segs = 2, .w = 768, .w2 = 1280 },
        .{ .rows = 3, .segs = 8, .w = 5, .segs_outer = true, .t_period = 2 },
    };
    for (cases) |lay| {
        const seen = try std.testing.allocator.alloc(bool, lay.len());
        defer std.testing.allocator.free(seen);
        @memset(seen, false);
        for (0..lay.segs) |s| {
            for (0..lay.rows) |r| {
                const off = lay.offset(s, r);
                errdefer std.debug.print("seg {d} row {d} offset {d} of {d}\n", .{ s, r, off, lay.len() });
                try std.testing.expect(off + lay.segLen(s) <= lay.len());
                for (seen[off..][0..lay.segLen(s)]) |*b| {
                    try std.testing.expect(!b.*);
                    b.* = true;
                }
            }
        }
        for (seen) |b| try std.testing.expect(b);
    }
}

test "a conditioning layout puts the segments where the family reads them" {
    // Covering every element proves nothing about ORDER: a transposed walk is just
    // as much a bijection, and it is the failure that renders something plausible.
    // So pin both orders against what actually reads the buffer.

    // Tokens outermost, segments within a row: row 1 starts a whole row on, and
    // segment 1 of row 0 sits right after segment 0.
    const rows: Session.CondLayout = .{ .rows = 4, .segs = 2, .w = 768, .w2 = 1280 };
    try std.testing.expectEqual(@as(usize, 0), rows.offset(0, 0));
    try std.testing.expectEqual(@as(usize, 768), rows.offset(1, 0));
    try std.testing.expectEqual(@as(usize, 2048), rows.offset(0, 1));

    // SenseNova is the other way round, and `sensenova.Prefix` is the definition:
    // its own accessors are what the denoiser reads, so the layout agrees with them
    // or the noise lands on the wrong layers.
    const n_layers = 3;
    const seq = 5;
    const kv_dim = 4;
    var kv: [n_layers * 2 * seq * kv_dim]f32 = undefined;
    const pre: sensenova.Prefix = .{
        .kv = &kv,
        .seq = seq,
        .kv_dim = kv_dim,
        .n_layers = n_layers,
        .time = seq,
    };
    const lay: Session.CondLayout = .{
        .rows = seq,
        .segs = n_layers * 2,
        .w = kv_dim,
        .segs_outer = true,
        .t_period = 2,
    };
    try std.testing.expectEqual(kv.len, lay.len());
    for (0..n_layers) |l| {
        const k = pre.key(l);
        const v = pre.value(l);
        try std.testing.expectEqual((@intFromPtr(k.ptr) - @intFromPtr(&kv)) / @sizeOf(f32), lay.offset(l * 2, 0));
        try std.testing.expectEqual((@intFromPtr(v.ptr) - @intFromPtr(&kv)) / @sizeOf(f32), lay.offset(l * 2 + 1, 0));
        // And a token steps by one row WITHIN the layer's half, not by a whole row
        // of every layer's state.
        try std.testing.expectEqual(lay.offset(l * 2, 0) + kv_dim, lay.offset(l * 2, 1));
    }
}

test "segment depth runs 0 to 1, and a K/V pair shares one" {
    const flat: Session.CondLayout = .{ .rows = 1, .segs = 1, .w = 4 };
    try std.testing.expectEqual(@as(f32, 0), flat.depth(0));

    const taps: Session.CondLayout = .{ .rows = 1, .segs = 12, .w = 4 };
    try std.testing.expectEqual(@as(f32, 0), taps.depth(0));
    try std.testing.expectEqual(@as(f32, 1), taps.depth(11));

    // SenseNova: 4 layers, K and V each. Both halves of a layer read one depth, and
    // the last layer is still exactly 1.
    const kv: Session.CondLayout = .{ .rows = 1, .segs = 8, .w = 4, .segs_outer = true, .t_period = 2 };
    try std.testing.expectEqual(@as(f32, 0), kv.depth(0));
    try std.testing.expectEqual(@as(f32, 0), kv.depth(1));
    try std.testing.expectEqual(kv.depth(2), kv.depth(3));
    try std.testing.expectEqual(@as(f32, 1), kv.depth(7));
}

test "conditioning noise: off is bit-identical, and the same seed repeats" {
    const gpa = std.testing.allocator;
    const lay: Session.CondLayout = .{ .rows = 8, .segs = 3, .w = 16 };

    const base = try gpa.alloc(f32, lay.len());
    defer gpa.free(base);
    for (base, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.37);

    // An empty curve and a zero amount each have to leave the buffer ALONE, exactly.
    // Not "close": off must be bit-identical or a sigma sweep has no control row.
    for ([_][]const u8{ "", "a" }) |curve| {
        const amount: f32 = if (curve.len == 0) 1 else 0;
        const buf = try gpa.dupe(f32, base);
        defer gpa.free(buf);
        try Session.perturbCondBuffer(gpa, buf, lay, curve, amount, 99, .independent, false);
        try std.testing.expectEqualSlices(f32, base, buf);
    }

    // The same seed reproduces, a different one does not. A knob whose output does
    // not repeat cannot be swept: two amounts would differ by an unrelated draw
    // rather than by the amount.
    const a1 = try gpa.dupe(f32, base);
    defer gpa.free(a1);
    const a2 = try gpa.dupe(f32, base);
    defer gpa.free(a2);
    const b = try gpa.dupe(f32, base);
    defer gpa.free(b);
    try Session.perturbCondBuffer(gpa, a1, lay, "a", 0.1, 7, .independent, false);
    try Session.perturbCondBuffer(gpa, a2, lay, "a", 0.1, 7, .independent, false);
    try Session.perturbCondBuffer(gpa, b, lay, "a", 0.1, 8, .independent, false);
    try std.testing.expectEqualSlices(f32, a1, a2);
    try std.testing.expect(!std.mem.eql(f32, a1, b));
}

test "conditioning noise: doubling the amount doubles the delta exactly" {
    // The draw happens once, before shaping, so an amplitude sweep is a RAY through
    // conditioning space: every point is the same direction at a different distance.
    // Without that, two amounts are two unrelated images and the sweep says nothing.
    const gpa = std.testing.allocator;
    const lay: Session.CondLayout = .{ .rows = 6, .segs = 2, .w = 8, .w2 = 12 };

    const base = try gpa.alloc(f32, lay.len());
    defer gpa.free(base);
    for (base, 0..) |*v, i| v.* = @cos(@as(f32, @floatFromInt(i)) * 0.11) * 3;

    const one = try gpa.dupe(f32, base);
    defer gpa.free(one);
    const two = try gpa.dupe(f32, base);
    defer gpa.free(two);
    try Session.perturbCondBuffer(gpa, one, lay, "a*(1-t)", 0.05, 3, .independent, false);
    try Session.perturbCondBuffer(gpa, two, lay, "a*(1-t)", 0.10, 3, .independent, false);

    for (base, one, two) |o, x, y| {
        errdefer std.debug.print("base {d} one {d} two {d}\n", .{ o, x, y });
        try std.testing.expectApproxEqAbs(2 * (x - o), y - o, 1e-6);
    }
}

test "conditioning noise lands where the curve puts it" {
    // The claim the whole feature rests on: a curve over the segment axis perturbs
    // the taps it names and not the others. Measured as a per-segment delta, not
    // read off the source.
    const gpa = std.testing.allocator;
    const lay: Session.CondLayout = .{ .rows = 4, .segs = 4, .w = 32 };

    const base = try gpa.alloc(f32, lay.len());
    defer gpa.free(base);
    for (base, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.21) + 1.5;

    const buf = try gpa.dupe(f32, base);
    defer gpa.free(buf);
    // Nonzero only below t = 0.5, i.e. segments 0 and 1 of 4 (t = 0, 1/3, 2/3, 1).
    try Session.perturbCondBuffer(gpa, buf, lay, "max(0, a*(1-t/0.5))", 0.3, 11, .independent, false);

    for (0..lay.segs) |s| {
        var moved: f64 = 0;
        for (0..lay.rows) |r| {
            const off = lay.offset(s, r);
            for (base[off..][0..lay.w], buf[off..][0..lay.w]) |o, x| moved += @abs(x - o);
        }
        errdefer std.debug.print("segment {d} (t={d:.3}) moved {d}\n", .{ s, lay.depth(s), moved });
        if (lay.depth(s) < 0.5) try std.testing.expect(moved > 0) else try std.testing.expectEqual(@as(f64, 0), moved);
    }
}

test "conditioning noise scales with the conditioning's own magnitude" {
    // One amount has to mean the same thing on a tap whose states are O(1) and one
    // whose states are O(30), or a curve written for krea2's shallow taps silently
    // erases its deep ones. Checked as the SAME buffer at two magnitudes rather than
    // two segments of one buffer, so the two draws are the same numbers and the
    // comparison is exact instead of being read through sampling noise. The factor
    // is a power of two so that it, the RMS it produces and every sum along the way
    // scale exactly in f32, and the check can expect equality rather than pick a
    // tolerance that would also pass for a slightly wrong scaling.
    const gpa = std.testing.allocator;
    const lay: Session.CondLayout = .{ .rows = 4, .segs = 2, .w = 64 };

    const quiet = try gpa.alloc(f32, lay.len());
    defer gpa.free(quiet);
    for (quiet, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.3);
    const loud = try gpa.alloc(f32, lay.len());
    defer gpa.free(loud);
    for (loud, quiet) |*v, q| v.* = q * 128;

    const qn = try gpa.dupe(f32, quiet);
    defer gpa.free(qn);
    const ln = try gpa.dupe(f32, loud);
    defer gpa.free(ln);
    try Session.perturbCondBuffer(gpa, qn, lay, "a", 0.1, 5, .independent, false);
    try Session.perturbCondBuffer(gpa, ln, lay, "a", 0.1, 5, .independent, false);

    for (quiet, qn, loud, ln) |q, qx, l, lx| {
        errdefer std.debug.print("quiet delta {d}, loud delta {d}\n", .{ qx - q, lx - l });
        try std.testing.expectEqual(128 * (qx - q), lx - l);
    }
}

test "conditioning noise seeds differ by branch, prompt and render seed" {
    const cn: CondNoise = .{ .curve = "a", .amount = 0.1 };
    const pos = cn.seedFor(42, .positive, "a cat");
    try std.testing.expect(pos != cn.seedFor(42, .negative, "a cat"));
    try std.testing.expect(pos != cn.seedFor(42, .positive, "a dog"));
    try std.testing.expect(pos != cn.seedFor(43, .positive, "a cat"));
    try std.testing.expectEqual(pos, cn.seedFor(42, .positive, "a cat"));

    // An explicit seed pins the field: the render seed stops mattering, which is how
    // you hold the damage still and sweep something else.
    const pinned: CondNoise = .{ .curve = "a", .seed = 7 };
    try std.testing.expectEqual(pinned.seedFor(1, .positive, "a cat"), pinned.seedFor(2, .positive, "a cat"));
}

test "a shared draw moves a token's taps in ONE direction, an independent one in twelve" {
    // The property krea2's projector reacts to is DIRECTION, not equality: each tap
    // still scales the shared draw by its own segment RMS, so the deltas come out
    // parallel rather than identical. Cosine against tap 0 is the honest check.
    const gpa = std.testing.allocator;
    const lay: Session.CondLayout = .{ .rows = 5, .segs = 12, .w = 256 };

    const base = try gpa.alloc(f32, lay.len());
    defer gpa.free(base);
    for (base, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.19);

    for ([_]CondNoise.Shape{ .shared, .independent }) |shape| {
        const buf = try gpa.dupe(f32, base);
        defer gpa.free(buf);
        try Session.perturbCondBuffer(gpa, buf, lay, "a", 0.1, 4, shape, false);
        for (0..lay.rows) |r| {
            const o0 = lay.offset(0, r);
            for (1..lay.segs) |seg| {
                const os = lay.offset(seg, r);
                var dot: f64 = 0;
                var n0: f64 = 0;
                var ns: f64 = 0;
                for (0..lay.w) |i| {
                    const d0: f64 = buf[o0 + i] - base[o0 + i];
                    const ds: f64 = buf[os + i] - base[os + i];
                    dot += d0 * ds;
                    n0 += d0 * d0;
                    ns += ds * ds;
                }
                const cos = dot / (@sqrt(n0) * @sqrt(ns));
                errdefer std.debug.print("shape {t}, row {d}, tap {d}, cos {d:.4}\n", .{ shape, r, seg, cos });
                switch (shape) {
                    // Parallel to the bit, since it IS the same draw rescaled.
                    .shared => try std.testing.expect(cos > 0.9999),
                    // Two independent 256-dim draws: cosine ~ 1/sqrt(256) = 0.06.
                    .independent => try std.testing.expect(@abs(cos) < 0.4),
                }
            }
        }
    }
}

test "keeping the norm leaves each vector the length it had" {
    // Every row identical, so a row's own norm IS its segment's RMS and the inflation
    // has a closed form: sqrt(1 + sigma^2) = 1.414 at sigma 1. That is the whole
    // reason the knob exists -- without it sigma 1 also makes the conditioning 41%
    // LOUDER, which is a second thing changing at once.
    const gpa = std.testing.allocator;
    const lay: Session.CondLayout = .{ .rows = 4, .segs = 2, .w = 1024 };

    const base = try gpa.alloc(f32, lay.len());
    defer gpa.free(base);
    for (0..lay.segs) |seg| for (0..lay.rows) |r| {
        const off = lay.offset(seg, r);
        for (base[off..][0..lay.w], 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.07);
    };

    const norm = struct {
        fn of(b: []const f32) f64 {
            var acc: f64 = 0;
            for (b) |v| acc += @as(f64, v) * v;
            return @sqrt(acc);
        }
    }.of;

    const loud = try gpa.dupe(f32, base);
    defer gpa.free(loud);
    try Session.perturbCondBuffer(gpa, loud, lay, "a", 1.0, 2, .independent, false);
    const held = try gpa.dupe(f32, base);
    defer gpa.free(held);
    try Session.perturbCondBuffer(gpa, held, lay, "a", 1.0, 2, .independent, true);

    for (0..lay.segs) |seg| for (0..lay.rows) |r| {
        const off = lay.offset(seg, r);
        const n0 = norm(base[off..][0..lay.w]);
        errdefer std.debug.print("seg {d} row {d}: base {d:.3} loud {d:.3} held {d:.3}\n", .{
            seg, r, n0, norm(loud[off..][0..lay.w]), norm(held[off..][0..lay.w]),
        });
        try std.testing.expectApproxEqRel(@as(f64, 1.414), norm(loud[off..][0..lay.w]) / n0, 0.05);
        try std.testing.expectApproxEqRel(n0, norm(held[off..][0..lay.w]), 1e-5);
    };
}

test "the conditioning's sigma ceiling is its own, not the LLM's" {
    // Same rejection of nonsense, a different ceiling, and the LLM's must not move:
    // there sigma multiplies a quantization scale and past 1 the scale flips sign.
    try std.testing.expectEqual(@as(f32, 0), Session.condSigma(-1));
    try std.testing.expectEqual(@as(f32, 0), Session.condSigma(std.math.nan(f32)));
    try std.testing.expectEqual(@as(f32, 0), Session.condSigma(std.math.inf(f32) * 0));
    try std.testing.expectEqual(@as(f32, 2.5), Session.condSigma(2.5));
    try std.testing.expectEqual(Session.max_cond_sigma, Session.condSigma(1e9));
    try std.testing.expect(Session.max_cond_sigma > 1);
    try std.testing.expectEqual(@as(f32, 1), noise_curve.sanitize(1e9));
}

test "the negative branch is left alone unless asked for" {
    const off: CondNoise = .{ .curve = "a", .amount = 0.2 };
    try std.testing.expectEqual(@as(f32, 0.2), off.amountFor(.positive));
    // Default 0: one field on both branches would partly cancel in `v_pos - v_neg`.
    try std.testing.expectEqual(@as(f32, 0), off.amountFor(.negative));

    const both: CondNoise = .{ .curve = "a", .amount = 0.2, .neg_scale = 0.5 };
    try std.testing.expectEqual(@as(f32, 0.1), both.amountFor(.negative));
}

test "steering moves the conditioning along the direction, and sign reverses it" {
    const gpa = std.testing.allocator;
    const lay: Session.CondLayout = .{ .rows = 4, .segs = 3, .w = 32 };

    const base = try gpa.alloc(f32, lay.len());
    defer gpa.free(base);
    for (base, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.23) * 2;

    // A distinct unit direction per segment, which is the shape `steerDirection`
    // returns: `[segs][w]`, each normalized.
    const dir = try gpa.alloc(f32, lay.segs * lay.w);
    defer gpa.free(dir);
    for (0..lay.segs) |seg| {
        const d = dir[seg * lay.w ..][0..lay.w];
        for (d, 0..) |*v, i| v.* = if (i % lay.segs == seg) 1 else 0;
        var sum: f64 = 0;
        for (d) |v| sum += @as(f64, v) * v;
        const n: f32 = @floatCast(@sqrt(sum));
        for (d) |*v| v.* /= n;
    }

    const up = try gpa.dupe(f32, base);
    defer gpa.free(up);
    const down = try gpa.dupe(f32, base);
    defer gpa.free(down);
    Session.steerCondBuffer(up, lay, dir, "a", 0.2);
    Session.steerCondBuffer(down, lay, dir, "a", -0.2);

    for (0..lay.segs) |seg| {
        const d = dir[seg * lay.w ..][0..lay.w];
        for (0..lay.rows) |r| {
            const off = lay.offset(seg, r);
            for (0..lay.w) |i| {
                const du = up[off + i] - base[off + i];
                const dd = down[off + i] - base[off + i];
                errdefer std.debug.print("seg {d} row {d} el {d}: up {d} down {d} dir {d}\n", .{ seg, r, i, du, dd, d[i] });
                // The move is ALONG the direction: zero where the direction is zero.
                if (d[i] == 0) try std.testing.expectEqual(@as(f32, 0), du);
                // ...and the opposite sign for the opposite scale. Approx, not
                // exact: `x + k` and `x - k` round independently in f32, so the two
                // deltas can differ by an ulp without the operator being asymmetric.
                try std.testing.expectApproxEqAbs(-du, dd, 1e-6);
            }
        }
    }
    // Zero scale is exactly a no-op, so off is bit-identical.
    const none = try gpa.dupe(f32, base);
    defer gpa.free(none);
    Session.steerCondBuffer(none, lay, dir, "a", 0);
    try std.testing.expectEqualSlices(f32, base, none);
}

test "a steering curve shapes the move per tap" {
    // The curve is the same shape knob the noise uses; a tap it zeroes must not move.
    const gpa = std.testing.allocator;
    const lay: Session.CondLayout = .{ .rows = 2, .segs = 4, .w = 16 };
    const base = try gpa.alloc(f32, lay.len());
    defer gpa.free(base);
    for (base, 0..) |*v, i| v.* = @cos(@as(f32, @floatFromInt(i)) * 0.31) + 2;
    const dir = try gpa.alloc(f32, lay.segs * lay.w);
    defer gpa.free(dir);
    for (dir) |*v| v.* = 1.0 / @sqrt(@as(f32, @floatFromInt(lay.w)));

    const got = try gpa.dupe(f32, base);
    defer gpa.free(got);
    // Nonzero only below t = 0.5, i.e. segments 0 and 1 of 4.
    Session.steerCondBuffer(got, lay, dir, "max(0, a*(1-t/0.5))", 0.3);

    for (0..lay.segs) |seg| {
        var moved: f64 = 0;
        for (0..lay.rows) |r| {
            const off = lay.offset(seg, r);
            for (base[off..][0..lay.w], got[off..][0..lay.w]) |o, x| moved += @abs(x - o);
        }
        errdefer std.debug.print("segment {d} (t={d:.2}) moved {d}\n", .{ seg, lay.depth(seg), moved });
        if (lay.depth(seg) < 0.5) try std.testing.expect(moved > 0) else try std.testing.expectEqual(@as(f64, 0), moved);
    }
}
