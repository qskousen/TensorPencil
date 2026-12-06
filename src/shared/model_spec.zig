//! What the GUI knows about a diffusion checkpoint before it loads one, and the single
//! place the GUI's architecture knowledge lives:
//!
//! - What is in a file (`inspect` / `inspectSide`), so settings can say "this checkpoint
//!   has its own text encoder and VAE" instead of making the user guess, and so the two
//!   side paths can be presented as the overrides they are.
//! - What a family supports and expects (`traits`): backends it has kernels for, and the
//!   resolution / step / CFG defaults that make it produce an image rather than mush.
//! - What is still missing (`missing`), the readiness predicate the studio, the chat
//!   image tool and the settings screen all share.
//!
//! Container style is a property of the FILE, not of the architecture: any model ships
//! either bundled (denoiser, text encoder and VAE under their own prefixes) or as
//! separate files, and `pipeline.resolveComponent` handles all four combinations. The
//! GUI must not demand three paths before it will build an engine, or a bundled
//! checkpoint cannot be configured at all.
//!
//! Adding an architecture is a `Family` arm in the pipeline plus one entry in each of
//! the two tables here; nothing else in the GUI enumerates families.
//!
//! Everything here is ADVISORY, never a gate. `pipeline.Session.init` is the authority on
//! whether a checkpoint loads: it resolves components and rejects an unsupported backend
//! itself. Two things below deliberately mirror private knowledge in `pipeline.zig` (the
//! per-component probe names in `componentSpec`, and the CPU-only rule for SD1.5), and
//! mirrored knowledge drifts. Staying advisory bounds that drift to a stale hint in the
//! settings screen rather than a model the GUI refuses to load. If the pipeline ever
//! exports those two facts, delete the tables and call it.
const std = @import("std");
const tp = @import("TensorPencil");
const PromptStyle = @import("config.zig").PromptStyle;

const pipeline = tp.pipeline;

pub const Family = pipeline.Family;
pub const Component = pipeline.Component;
pub const Backend = pipeline.Backend;

/// Which pipeline components a checkpoint carries. A file may hold any subset: a
/// full single-file checkpoint has all of them, ggufy's model-only GGUF has just
/// the denoiser, a VAE export has just the decoder.
///
/// `conditioner2` is SDXL's second text tower (OpenCLIP bigG). It is a real,
/// separately-resolved component, `--text-encoder-2` overrides it independently
/// of the first, so it is modelled here rather than assumed to travel with
/// `conditioner`.
pub const Contents = struct {
    denoiser: bool = false,
    conditioner: bool = false,
    conditioner2: bool = false,
    decoder: bool = false,
    /// MiniMax H3's audio VAE. Modelled like `conditioner2` and for the same
    /// reason: it resolves independently, so a checkpoint can carry one decoder
    /// and not the other.
    decoder2: bool = false,

    pub fn has(self: Contents, comp: Component) bool {
        return switch (comp) {
            .denoiser => self.denoiser,
            .conditioner => self.conditioner,
            .conditioner2 => self.conditioner2,
            .decoder => self.decoder,
            .decoder2 => self.decoder2,
        };
    }
};

/// What a primary checkpoint turned out to be.
pub const Info = struct {
    family: Family,
    contents: Contents,

    /// True when this one file is the whole pipeline (the "checkpoint-style"
    /// case), the GUI needs no side paths at all. Family-aware, because "every
    /// component" means one more thing for SDXL than for the others.
    pub fn isComplete(self: Info) bool {
        const t = traits(self.family);
        return self.contents.denoiser and self.contents.conditioner and
            (t.no_decoder or self.contents.decoder) and
            (!t.dual_conditioner or self.contents.conditioner2) and
            (!t.dual_decoder or self.contents.decoder2);
    }
};

// ── The probe table ───────────────────────────────────────────────────────────
// A mirror of `pipeline.componentSpec`: one tensor name per component, tried
// under each prefix spelling that architecture is distributed with. See the
// advisory warning in the module doc, a drifted entry costs a hint, not a load.

const Spec = struct {
    prefixes: []const []const u8,
    probe: []const u8,
};

/// Does `store` carry `comp` under any prefix spelling `fam` is distributed with?
/// The prefix/probe table lives in `pipeline`, not here. A second copy of the same
/// rules drifts as soon as the pipeline learns that a component's tensor names differ
/// by CONTAINER. A GGUF text
/// encoder is `embed_tokens.weight` where safetensors is `model.embed_tokens.weight`,
/// so `pipeline.resolveComponent` loaded it happily while this copy, still probing
/// one spelling, reported the file as carrying no conditioner, the GUI refusing a
/// file the engine could open. One table, one answer.
pub fn storeHas(store: tp.weights.WeightStore, fam: Family, comp: Component) bool {
    return probeView(store, fam, comp) != null;
}

/// The probe tensor that says `store` carries `comp` for `fam`, so a caller can
/// read its shape. Same table and order as `storeHas`.
pub fn probeView(store: tp.weights.WeightStore, fam: Family, comp: Component) ?tp.weights.TensorView {
    const s = pipeline.componentSpec(fam, comp) catch return null;
    for (s.prefixes) |pfx| {
        for (s.probes) |probe| {
            var buf: [256]u8 = undefined;
            if (pfx.len + probe.len > buf.len) continue;
            @memcpy(buf[0..pfx.len], pfx);
            @memcpy(buf[pfx.len..][0..probe.len], probe);
            if (store.get(buf[0 .. pfx.len + probe.len])) |v| return v;
        }
    }
    return null;
}

/// Whether a file that answers `probeView` for (`fam`, `comp`) is the RIGHT one
/// for it, which the probe alone cannot say: Z-Image's Qwen3-4B encoder and
/// Anima's Qwen3-0.6B share `model.embed_tokens.weight`, and the SD family's
/// 4-channel KL VAE shares `decoder.conv_in.weight` with Z-Image's 16-channel
/// Flux VAE. Each width is read off the engine's own config for that family, so
/// this cannot disagree with what the loader will then demand.
///
/// True for a probe with no width to check (H3's audio VAE has one shape).
pub fn componentFits(view: tp.weights.TensorView, fam: Family, comp: Component) bool {
    const dims = view.info.shape.slice();
    const models = tp.models;
    return switch (comp) {
        // Embedding tables are [vocab][hidden]; CLIP's probe is a norm, [hidden].
        .conditioner => switch (fam) {
            // Mage-Flow reads krea2's Qwen3-VL-4B file, at a different tap.
            .krea2, .mageflow, .fibo2 => dims.len == 2 and dims[1] == models.qwen3.Config.vl_4b.hidden,
            .qwen_image21 => dims.len == 2 and dims[1] == models.qwen3.Config.vl_8b.hidden,
            // The probe is a k projection, `[kv_dim][hidden]`.
            .fibo => dims.len == 2 and dims[1] == models.qwen3.Config.smollm3_3b.hidden and dims[0] == models.qwen3.Config.smollm3_3b.kvDim(),
            .zimage => dims.len == 2 and dims[1] == models.qwen3.Config.qwen3_4b.hidden,
            .anima => dims.len == 2 and dims[1] == models.qwen3.Config.qwen3_0_6b.hidden,
            .minimax_h3, .minimax_h3_image => dims.len == 2 and dims[1] == models.qwen3.Config.qwen3vl_32b_h3.hidden,
            // Not a side file: SenseNova's "conditioner" is the trunk's own
            // understanding half, in the checkpoint the denoiser came from.
            .sensenova => dims.len == 2 and dims[1] == models.sensenova.u15_8b.dim,
            // The language model's first Mamba input projection; widths are the GGUF's.
            .nemotron_image => dims.len == 2,
            // Its own LM, in the same file.
            .beers => dims.len == 2 and dims[1] == models.beers.Config.sft.lm.hidden,
            // The probe is a DeltaNet `A_log`, `[v_heads]`; `storeFits` checks the width.
            .moss_image => dims.len == 1,
            .sd15, .sdxl => dims.len == 1 and dims[0] == models.clip_text.clip_l.hidden,
        },
        .conditioner2 => switch (fam) {
            .sdxl => dims.len == 1 and dims[0] == models.clip_text.clip_g.hidden,
            else => true,
        },
        // `decoder.conv_in.weight` is [inner][z][3][3]; the Wan probe has one shape.
        .decoder => switch (fam) {
            .sd15 => dims.len == 4 and dims[1] == models.sd_vae.sd15.z_channels,
            .sdxl => dims.len == 4 and dims[1] == models.sd_vae.sdxl.z_channels,
            .zimage => dims.len == 4 and dims[1] == models.sd_vae.flux.z_channels,
            // Mage-Flow takes either codec for its latent space, so this accepts
            // either probe: the Mage-VAE's encoder output projection,
            // `[2 * latent_channels][hidden][1][1]` (mean and logvar stacked), or
            // the Flux2 anchor's fold BatchNorm, a bare `[latent_channels]` whose
            // width is what separates it from any other `AutoencoderKL`.
            .mageflow, .moss_image, .fibo2 => (dims.len == 4 and dims[0] == 2 * models.mage_vae.latent_channels) or
                (dims.len == 1 and dims[0] == models.mage_vae.latent_channels),
            // The nested stage's norm: `storeFits` checks the latent width.
            .qwen_image21, .fibo => dims.len == 4,
            // `decoder.conv1.weight` is [inner][z][t][3][3]; the Qwen-Image 2.1 and
            // Wan 2.2 VAEs carry it too, at 64 and 48 channels.
            .krea2, .anima => dims.len == 5 and dims[1] == models.wan_vae.latent_channels,
            // The probe is a decoder block's `to_qkv`, `[3 * dim][dim]`: the image
            // release's single-frame decoder is the 1024-wide one.
            .minimax_h3 => dims.len == 2 and dims[1] != models.minimax_h3_vae.Config.image_decoder_dim,
            .minimax_h3_image => dims.len == 2 and dims[1] == models.minimax_h3_vae.Config.image_decoder_dim,
            .sensenova, .beers => true,
            // The codebook, `[codes][embed_dim]`.
            .nemotron_image => dims.len == 2,
        },
        .decoder2, .denoiser => true,
    };
}

/// The file carries the component, it is the right width for `fam`, and for a
/// Qwen3-based encoder it has EXACTLY the depth the family's loader will demand.
/// Width alone is not enough there: every 5120-wide chat model would pass as
/// H3's encoder, and the loader then fails on the 50th layer of a 64-layer file.
/// Depth is read off the last layer's norm, which exists at every width and
/// container, and the one past it, which must not.
pub fn storeFits(store: tp.weights.WeightStore, fam: Family, comp: Component) bool {
    const v = probeView(store, fam, comp) orelse return false;
    if (!componentFits(v, fam, comp)) return false;
    if ((fam == .qwen_image21 or fam == .fibo) and comp == .decoder) {
        // Both are the Wan 2.2 nesting, told apart by the latent width: Qwen-Image 2.1's
        // RGBA VAE at 64, the TI2V video VAE Fibo 1.5 decodes with at 48.
        const root = v.info.name[0 .. std.mem.find(u8, v.info.name, "decoder.") orelse return false];
        var buf: [256]u8 = undefined;
        const name = std.mem.print(&buf, "{s}decoder.conv1.weight", .{root}) catch return false;
        const c = store.get(name) orelse return false;
        const cd = c.info.shape.slice();
        const z: usize = if (fam == .fibo) tp.models.fibo.channels else tp.models.qwen_image21.latent_channels;
        return cd.len == 5 and cd[1] == z;
    }
    if (comp != .conditioner) return true;
    if (fam == .moss_image) {
        // A Qwen3.5 at the width the released DiT reads; any depth runs.
        const root = v.info.name[0 .. std.mem.find(u8, v.info.name, "layers.") orelse return false];
        var buf: [256]u8 = undefined;
        const name = std.mem.print(&buf, "{s}embed_tokens.weight", .{root}) catch return false;
        const e = store.get(name) orelse return false;
        const ed = e.info.shape.slice();
        return ed.len == 2 and ed[1] == tp.models.moss_image.txt_dim;
    }
    // Krea2 wants Qwen3-VL-4B, Z-Image plain Qwen3-4B: same vocab, width and
    // depth, different rope, and either can sit at `model.`. The vision tower
    // is the only structural difference. A VL file stripped of its tower is
    // the plain model as far as anything here can see.
    // A GGUF keeps its vision tower in a separate mmproj file, so it never
    // carries one and the question cannot be asked of it.
    //
    // Nor is its RoPE base grounds to refuse it. A plain Qwen3-4B GGUF on
    // Mage-Flow is off-distribution, not broken: measured, it follows the prompt
    // and renders in a different style, missing an attribute here and there, and
    // it wants more steps to converge (garbage at 8, fine at 30). That is a
    // choice to offer, not one to take away; `pipeline` warns instead.
    if ((fam == .krea2 or fam == .zimage or fam == .mageflow or fam == .qwen_image21) and store != .gguf) {
        // Under whatever the probe answered under: a bundled checkpoint keeps
        // its encoder beneath a prefix, and the tower sits beneath the same one.
        // Asked flat, such a file answers "no tower" and is then offered to the
        // one family it is wrong for.
        const wants_tower = fam != .zimage;
        if (wants_tower != tp.models.qwen3.Config.hasVisionTower(store, containerPrefix(v.info.name))) return false;
    }
    const cfg = encoderConfig(fam) orelse return true;
    // The probe is `<root>embed_tokens.weight` or a tensor of `<root>layers.0`;
    // layers sit at the root either way.
    const name = v.info.name;
    const root = if (std.mem.endsWith(u8, name, "embed_tokens.weight"))
        name[0 .. name.len - "embed_tokens.weight".len]
    else
        name[0 .. std.mem.find(u8, name, "layers.") orelse return false];
    if (trainedAsGenerator(store, root)) return false;
    return layerNormExists(store, root, cfg.n_layers - 1) and !layerNormExists(store, root, cfg.n_layers);
}

/// A language model with a timestep embedder beside it is an image generator's
/// trunk (HiDream-O1 is Qwen3-VL-8B retrained that way). It has the encoder's
/// exact shape, but not the hidden states the DiT was trained on: the render is noise.
fn trainedAsGenerator(store: tp.weights.WeightStore, root: []const u8) bool {
    const trimmed = std.mem.trimEnd(u8, root, ".");
    const parent = root[0 .. if (std.mem.findScalarLast(u8, trimmed, '.')) |i| i + 1 else 0];
    for (store.names()) |name| {
        if (!std.mem.startsWith(u8, name, parent)) continue;
        const rest = name[parent.len..];
        for ([_][]const u8{ "t_embedder", "time_embed", "timestep_embed" }) |m| {
            if (std.mem.startsWith(u8, rest, m)) return true;
        }
    }
    return false;
}

/// What a probed tensor name sits under, up to the language tower's own
/// `model.`: empty for a split file, the container's prefix for a bundled one.
fn containerPrefix(name: []const u8) []const u8 {
    return name[0 .. std.mem.find(u8, name, "model.") orelse 0];
}

fn layerNormExists(store: tp.weights.WeightStore, root: []const u8, layer: usize) bool {
    var buf: [256]u8 = undefined;
    const name = std.mem.print(&buf, "{s}layers.{d}.input_layernorm.weight", .{ root, layer }) catch return false;
    return store.get(name) != null;
}

/// The Qwen3 configuration a family's text encoder is loaded with, null for the
/// CLIP families. Read from the engine so a retrained encoder moves both.
fn encoderConfig(fam: Family) ?tp.models.qwen3.Config {
    const C = tp.models.qwen3.Config;
    return switch (fam) {
        .krea2, .mageflow, .fibo2 => C.vl_4b,
        .qwen_image21 => C.vl_8b,
        .fibo => C.smollm3_3b,
        .zimage => C.qwen3_4b,
        .anima => C.qwen3_0_6b,
        .minimax_h3, .minimax_h3_image => C.qwen3vl_32b_h3,
        // Not a Qwen3 encoder file: the depth check below is about a SIDE
        // encoder's layer count, and SenseNova has no side encoder to check.
        .sd15, .sdxl, .sensenova, .moss_image, .nemotron_image, .beers => null,
    };
}

/// The tensor that says a file is the TAEHV (`taew2_1`) approx-VAE the preview
/// ladder can load: a 16-channel Wan latent, which Krea2 and Anima share and
/// Z-Image, a Flux latent of the same width, does not.
pub const taehv_probe = "decoder.1.weight";

/// Whether the approx VAE in `store`, named `name`, decodes `fam`'s latent: TAEHV
/// for the Wan families, TAESD for the rest. Two TAESD files of one shape can be
/// trained on different latent scalings (`taesd_decoder` SD1.5 and
/// `taesdxl_decoder` SDXL, `taef1_decoder` Flux and `taesd3_decoder` SD3), and the
/// wrong one decodes plausible colours, so TAESD files go by ComfyUI's name prefix
/// (`latent_format.taesd_decoder_name`) after their width.
pub fn previewFits(store: tp.weights.WeightStore, fam: Family, name: []const u8) bool {
    if (store.get(taehv_probe)) |v| {
        const dims = v.info.shape.slice();
        if (!(dims.len == 4 and dims[1] == tp.models.taehv.latent_channels)) return false;
        return fam == .krea2 or fam == .anima;
    }
    const lc = tp.models.taesd.latentChannels(store) orelse return false;
    const want: struct { []const u8, usize } = switch (fam) {
        .sd15 => .{ "taesd_decoder", 4 },
        .sdxl => .{ "taesdxl_decoder", 4 },
        .zimage => .{ "taef1_decoder", 16 },
        else => return false,
    };
    return lc == want[1] and std.mem.startsWith(u8, name, want[0]);
}

/// A fingerprint of the rules above, for a cache that stores what a file was
/// taken for. `catalog` reuses a cached entry whenever the file's size and mtime
/// still match, so a probe added to the table or a width check widened reaches
/// no file that did not move: after Mage-Flow learned to decode with Flux 2's
/// VAE, that file went on reading as "fits nothing" in every existing index.
/// Mixed into the index version, a rule change empties the cache instead.
///
/// Covers this file, which holds the width and depth checks, the pipeline's
/// probe table, the two LoRA modules a LoRA's placement is read through
/// (`lora.zig`'s spellings, `lora_sd.sdFits`) and `llm/model_file.zig`, which
/// decides what a safetensors chat model is. NOT `pipeline.detectFamily` or
/// the GGUF metadata `catalog.probe` reads for a chat model;
/// `catalog.index_version` is the hand bump for those.
pub const rules_fingerprint: u32 = blk: {
    @setEvalBranchQuota(1 << 22);
    var h = std.hash.Wyhash.init(0);
    h.update(@embedFile("model_spec.zig"));
    h.update(std.mem.asBytes(&tp.models.lora.source_fingerprint));
    h.update(std.mem.asBytes(&tp.models.lora_sd.source_fingerprint));
    h.update(std.mem.asBytes(&tp.llm.model_file.source_fingerprint));
    for (std.enums.values(Family)) |fam| {
        h.update(@tagName(fam));
        for (std.enums.values(Component)) |comp| {
            const s = pipeline.componentSpec(fam, comp) catch continue;
            for (s.prefixes) |p| h.update(p);
            for (s.probes) |p| h.update(p);
        }
    }
    break :blk @truncate(h.final());
};

// ── LoRA sidecars ─────────────────────────────────────────────────────────────

/// What a LoRA file turned out to be, for the menu row.
pub const LoraInfo = struct {
    /// Weights it patches.
    targets: u32 = 0,
    /// Rank of the first factor read. Real files are one rank throughout, and
    /// this is a label, not something the loader relies on.
    rank: u32 = 0,
    /// Deepest block it names (`layers.N`, `blocks.N`), plus one. Zero when it
    /// names none.
    depth: u32 = 0,
    /// Whether a sidecar family can apply it: native `diffusion_model.` keys and no
    /// reshaped pad (`lora.Sidecar.refusedSuffix`).
    sidecar: bool = true,
    /// Targets under another spelling (diffusers' `transformer.` or bare names),
    /// which only a family whose key map lists it reads, and their `depth`. Kept apart
    /// because a text-encoder LoRA in the same file is deeper than the denoiser.
    foreign: bool = false,
    foreign_depth: u32 = 0,
    /// A reshaped pad anywhere, which no sidecar takes under any spelling.
    refused: bool = false,
};

/// Keys that end one adapter target, in every form either LoRA route reads.
const target_ends = [_][]const u8{ ".hada_w1_a", ".lokr_w1", ".lokr_w1_a", ".diff" };

/// Read a LoRA's shape from its header, or null when the file is not one.
///
/// One pass over the names, since a LoRA file is all factor keys and there is no
/// single probe tensor to look for the way there is for a component.
pub fn loraScan(store: tp.weights.WeightStore) ?LoraInfo {
    const lora = tp.models.lora;
    var out: LoraInfo = .{};
    var native = false;
    for (store.names()) |name| {
        if (lora.Sidecar.refusedSuffix(name) != null) {
            out.sidecar = false;
            out.refused = true;
        }
        const ends = for (lora.dialects) |d| {
            if (std.mem.endsWith(u8, name, d.b)) break true;
        } else for (target_ends) |e| {
            if (std.mem.endsWith(u8, name, e)) break true;
        } else false;
        if (!ends) {
            if (out.rank == 0) for (lora.dialects) |d| if (std.mem.endsWith(u8, name, d.a)) {
                if (store.get(name)) |v| {
                    const dims = v.info.shape.slice();
                    if (dims.len >= 2) out.rank = @intCast(dims[0]);
                }
            };
            continue;
        }
        out.targets += 1;
        const depth = if (layerIndex(name)) |n| n + 1 else 0;
        if (std.mem.startsWith(u8, name, lora.Sidecar.prefix) or std.mem.startsWith(u8, name, lora.kohya_prefix)) {
            native = true;
            out.depth = @max(out.depth, depth);
        } else {
            out.foreign = true;
            out.foreign_depth = @max(out.foreign_depth, depth);
        }
    }
    if (!native) out.sidecar = false;
    return if (out.targets == 0) null else out;
}

/// The deepest `layers.<N>.` or `blocks.<N>.` index in a tensor name, or null,
/// with `_` for either dot in kohya's spelling. `blocks` also matches
/// `transformer_blocks` and `layerwise_blocks`, which is the point: it is what
/// tells a 60-block Qwen-Image LoRA from a Mage-Flow one, the two sharing every
/// name and width.
fn layerIndex(name: []const u8) ?u32 {
    var best: ?u32 = null;
    for ([_][]const u8{ "layers", "blocks" }) |key| {
        var from: usize = 0;
        while (std.mem.findPos(u8, name, from, key)) |at| {
            from = at + key.len;
            const rest = name[from..];
            if (rest.len < 2 or (rest[0] != '.' and rest[0] != '_')) continue;
            var end: usize = 1;
            while (end < rest.len and std.ascii.isDigit(rest[end])) end += 1;
            if (end == 1 or (end < rest.len and rest[end] != '.' and rest[end] != '_')) continue;
            const n = std.fmt.parseInt(u32, rest[1..end], 10) catch continue;
            best = @max(best orelse 0, n);
        }
    }
    return best;
}

/// Whether a LoRA `loraScan` accepted can patch `fam`.
///
/// The SD family's test is its own key map and context width
/// (`lora_sd.sdFits`), and an adapter form its sidecar takes. Every other family is a sidecar, tested on the
/// family's own root and widths read off the engine's config, so it cannot
/// disagree with what the attach then demands. ⚠️ Depth is a BOUND, not the
/// equality `storeFits` uses for a side file: a style LoRA legitimately patches
/// only some layers.
pub fn loraFits(store: tp.weights.WeightStore, fam: Family) bool {
    const info = loraScan(store) orelse return false;
    switch (fam) {
        .sd15 => return tp.models.lora_sd.sidecarTakes(store) and tp.models.lora_sd.sdFits(std.heap.smp_allocator, store, tp.models.sd_unet.sd15),
        .sdxl => return tp.models.lora_sd.sidecarTakes(store) and tp.models.lora_sd.sdFits(std.heap.smp_allocator, store, tp.models.sd_unet.sdxl),
        else => {},
    }
    const spec = loraSpec(fam) orelse return false;
    // One target, checked on both sides: `a` contracts the model's width and `b`
    // emits the linear's own. A LoRA for another variant of this architecture has
    // the right names and the wrong widths.
    var kb: [256]u8 = undefined;
    const kohya_probe = tp.models.lora.kohyaStem(&kb, spec.probe) orelse return false;
    if (info.sidecar and info.depth <= spec.layers and
        (loraTargetFits(store, tp.models.lora.Sidecar.prefix, spec.probe, spec.in_dim, spec.out_dim) or
            loraTargetFits(store, tp.models.lora.kohya_prefix, kohya_probe, spec.in_dim, spec.out_dim))) return true;
    // A diffusers spelling: its targets are bare or `transformer.`, and only a family
    // whose key map lists those reads them.
    if (info.refused or !info.foreign or info.foreign_depth > spec.layers) return false;
    for (spec.prefixes) |p| if (loraTargetFits(store, p, spec.probe, spec.in_dim, spec.out_dim)) return true;
    return false;
}

const LoraSpec = struct {
    /// A base tensor name this family's LoRAs are certain to patch, without the
    /// `.weight`, as the files spell it.
    probe: []const u8,
    in_dim: usize,
    out_dim: usize,
    /// The most blocks a file may name. Unbounded where the depth varies by
    /// checkpoint.
    layers: u32 = std.math.maxInt(u32),
    /// The family's other spellings (`lora.KeyMap.prefixes`).
    prefixes: []const []const u8 = &.{},
};

/// The one linear every sidecar LoRA for a family patches, and its widths: the
/// first block's query projection. Anima's width is the 2B trunk's, and its depth
/// is left unbounded because the trunk ships at more than one. H3's projection is
/// the fused `qkv_proj`, the only spelling its sidecar resolves.
fn loraSpec(fam: Family) ?LoraSpec {
    const m = tp.models;
    return switch (fam) {
        .sensenova => blk: {
            const cfg = m.sensenova.u15_8b;
            break :blk .{
                .probe = "language_model.model.layers.0.self_attn.q_proj_mot_gen",
                .in_dim = cfg.dim,
                .out_dim = cfg.qDim(),
                .layers = @intCast(cfg.n_layers),
            };
        },
        .krea2 => .{ .probe = "blocks.0.attn.wq", .in_dim = m.dit.features, .out_dim = m.dit.features, .layers = m.dit.n_blocks },
        .zimage => .{
            .probe = "layers.0.attention.to_q",
            .in_dim = m.zimage.z_image.dim,
            .out_dim = m.zimage.z_image.dim,
            .layers = @intCast(m.zimage.z_image.n_layers),
        },
        .anima => .{ .probe = "blocks.0.self_attn.q_proj", .in_dim = m.anima.anima_2b.dim, .out_dim = m.anima.anima_2b.dim },
        .mageflow => .{ .probe = "transformer_blocks.0.attn.to_q", .in_dim = m.mageflow.features, .out_dim = m.mageflow.features, .layers = m.mageflow.n_blocks },
        .moss_image => .{ .probe = "layers.0.proj.q", .in_dim = m.moss_image.features, .out_dim = m.moss_image.features, .layers = m.moss_image.n_blocks },
        .qwen_image21 => .{
            .probe = "transformer_blocks.0.attn.to_q",
            .in_dim = m.qwen_image21.features,
            .out_dim = m.qwen_image21.features,
            .layers = m.qwen_image21.n_blocks,
            .prefixes = m.qwen_image21.loraKeys(true).prefixes,
        },
        .fibo2 => .{ .probe = "layers.0.attention.to_q", .in_dim = m.fibo2.release.dim, .out_dim = m.fibo2.release.dim, .layers = m.fibo2.release.n_layers },
        .fibo => .{ .probe = "transformer_blocks.0.attn.to_q", .in_dim = m.fibo.release.dim, .out_dim = m.fibo.release.dim, .layers = m.fibo.release.n_double },
        .minimax_h3, .minimax_h3_image => blk: {
            const t = m.minimax_h3.release_trunk;
            break :blk .{ .probe = "blocks.0.attn.qkv_proj", .in_dim = t.hidden, .out_dim = t.qkvDim(), .layers = @intCast(t.n_layers) };
        },
        .sd15, .sdxl, .nemotron_image, .beers => null,
    };
}

fn loraTargetFits(store: tp.weights.WeightStore, prefix: []const u8, probe: []const u8, in_dim: usize, out_dim: usize) bool {
    const lora = tp.models.lora;
    var buf: [512]u8 = undefined;
    for (lora.dialects) |d| {
        const a = std.mem.print(&buf, "{s}{s}{s}", .{ prefix, probe, d.a }) catch continue;
        const av = store.get(a) orelse continue;
        const ad = av.info.shape.slice();
        if (ad.len != 2 or ad[1] != in_dim) return false;
        const b = std.mem.print(&buf, "{s}{s}{s}", .{ prefix, probe, d.b }) catch return false;
        const bv = store.get(b) orelse return false;
        const bd = bv.info.shape.slice();
        return bd.len == 2 and bd[0] == out_dim and bd[1] == ad[0];
    }
    return false;
}

/// Everything `fam` could contribute, from one open store.
pub fn scan(store: tp.weights.WeightStore, fam: Family) Contents {
    return .{
        .denoiser = storeHas(store, fam, .denoiser),
        .conditioner = storeHas(store, fam, .conditioner),
        .conditioner2 = storeHas(store, fam, .conditioner2),
        .decoder = storeHas(store, fam, .decoder),
        .decoder2 = storeHas(store, fam, .decoder2),
    };
}

// ── Per-family traits ─────────────────────────────────────────────────────────

/// GUI-facing properties of an architecture: what it runs on, and the parameters
/// that make it produce an image.
pub const Traits = struct {
    /// Name for the settings/status UI.
    label: []const u8,
    /// The name a menu or chip uses ("Krea 2"): the architecture alone, no
    /// explanation, because it sits next to a file name that is already long.
    short: []const u8,
    /// Backends the engine has kernels for. A family still CPU-only lists just
    /// `.cpu`: offering a device with no kernels reads as a hang, not a fallback.
    /// Advisory; the session decides, and warns by name when a checkpoint's dtype
    /// leaves the trunk on the host.
    backends: []const Backend,
    /// Whether this architecture has a SECOND text tower (SDXL's OpenCLIP bigG).
    /// Drives the extra path row and the readiness check; the pipeline resolves
    /// `conditioner2` independently of `conditioner`.
    dual_conditioner: bool = false,
    /// Whether this architecture has a SECOND decoder (H3's audio VAE), which
    /// resolves independently of the first.
    dual_decoder: bool = false,
    /// Whether this architecture has NO decoder at all: SenseNova generates in
    /// pixel space, so its canvas IS the image. Without this the settings form
    /// shows a `VAE — none` row in amber, reporting a required piece missing
    /// that cannot exist, and the readiness check never passes.
    no_decoder: bool = false,
    /// The prompt its text encoder reads best: tags for the CLIP families,
    /// sentences for the ones that encode with an LLM. Picks Expand mode's
    /// default expander.
    prompt_style: PromptStyle = .prose,
    /// Default pixel frame count. 1 for every still-image family; a video family
    /// SNAPS this to its own grid, so read the shape back from
    /// `Session.latentShape` rather than trusting it.
    frames: usize = 1,
    /// Default generation parameters. These are NOT interchangeable between
    /// families: SD at krea2's CFG 1.0 has no classifier-free guidance at all, and
    /// krea2 at SD1.5's 512² is below the resolution it was trained for.
    width: usize,
    height: usize,
    steps: usize,
    cfg: f32,

    pub fn supports(self: Traits, b: Backend) bool {
        for (self.backends) |x| if (x == b) return true;
        return false;
    }
};

const all_backends = [_]Backend{ .cpu, .vulkan, .zig_cuda, .cuda };

/// What a render's progress counts, for a caption: denoising steps, or the code rows
/// an autoregressive family writes. `family` is the host's tag; an unknown one is steps.
pub fn progressUnit(family: []const u8) []const u8 {
    const f = std.meta.stringToEnum(Family, family) orelse return "step";
    return if (f.isAutoregressive()) "row" else "step";
}

test "progress is in rows for an autoregressive family and steps otherwise" {
    try std.testing.expectEqualStrings("row", progressUnit("nemotron_image"));
    try std.testing.expectEqualStrings("step", progressUnit("krea2"));
    try std.testing.expectEqualStrings("step", progressUnit(""));
}

pub fn traits(fam: Family) Traits {
    return switch (fam) {
        .krea2 => .{
            .label = "krea2 (flow-matching DiT)",
            .short = "Krea 2",
            .backends = &all_backends,
            .width = 1024,
            .height = 1024,
            .steps = 8,
            .cfg = 1.0,
        },
        // The official Z-Image Turbo defaults: 1024², 8 steps, cfg 1 (no negative
        // branch), from ComfyUI's own template for it.
        //
        .zimage => .{
            .label = "Z-Image (NextDiT)",
            .short = "Z-Image",
            .backends = &all_backends,
            .width = 1024,
            .height = 1024,
            .steps = 8,
            .cfg = 1.0,
        },
        // ComfyUI's own `image_anima_base_v1` template: 1024x1024, 30 steps, cfg 4,
        // euler + `simple`.
        .anima => .{
            .label = "Anima (Cosmos MiniTrainDIT + LLM adapter)",
            .short = "Anima",
            .backends = &all_backends,
            .width = 1024,
            .height = 1024,
            .steps = 30,
            .cfg = 4.0,
        },
        // The node defaults from `comfy_extras/nodes_minimax_h3.py`: 1344x768 and
        // 124 frames (~5s at 24 fps, the bottom of its trained 124-362 range).
        //
        // cfg 1.0 is read off the node signatures, not guessed: every H3
        // conditioning node outputs ONE conditioning (`positive`) and takes no
        // negative, so there is no branch to guide against. No workflow template
        // for it ships locally, so the STEP count is the one value here with no
        // upstream source; the 4-step turbo LoRA is the intended fast path.
        .minimax_h3 => .{
            .label = "MiniMax H3 (joint audio-video DiT)",
            .short = "MiniMax H3",
            .backends = &all_backends,
            .dual_decoder = true,
            .width = 1344,
            .height = 768,
            .frames = 124,
            .steps = 30,
            .cfg = 1.0,
        },
        // ComfyUI's `image_minimax_h3_image_edit` template: 6 steps (one per PDD
        // head), cfg 1 against a zeroed negative, euler + `simple`. 2048x2048 is
        // the conditioning node's own default; the template says the model is
        // best at 4 to 20 MP.
        .minimax_h3_image => .{
            .label = "MiniMax H3 Image (DiT, distilled heads)",
            .short = "MiniMax H3 Image",
            .backends = &all_backends,
            .width = 2048,
            .height = 2048,
            .steps = 6,
            .cfg = 1.0,
        },
        // The workflow the ComfyUI PR ships with: 1024x1024, 50 steps, cfg 4,
        // euler + `normal`, shift 3. The 8-step distilled LoRA is the fast path,
        // and it is a separate file rather than a checkpoint variant.
        // Autoregressive: `steps` and `cfg` are never read (`Family.isAutoregressive`);
        // ~1 megapixel is what it was trained for, and below it the size header drifts.
        .nemotron_image => .{
            .label = "Nemotron-Labs-Image (autoregressive, codebook tokens)",
            .short = "Nemotron Image",
            .backends = &.{ .cpu, .zig_cuda, .cuda },
            .width = 1024,
            .height = 1024,
            .steps = 1,
            .cfg = 1.0,
        },
        // The reference's own defaults: a 128x128 cell grid, 75 steps, cfg 4.
        .beers => .{
            .label = "Beers (pixel-space chat model)",
            .short = "Beers",
            .backends = &all_backends,
            .no_decoder = true,
            .width = 2048,
            .height = 2048,
            .steps = tp.models.beers.default_steps,
            .cfg = tp.models.beers.default_cfg,
        },
        .sensenova => .{
            .label = "SenseNova U1.5 (pixel-space MoT)",
            .short = "SenseNova",
            .backends = &all_backends,
            .no_decoder = true,
            .width = 1024,
            .height = 1024,
            // 8 steps at cfg 1 is what this model is run at. 50 steps at cfg 4
            // is 12x the forwards for a worse picture: the schedule is short and
            // the model wants no negative pass.
            .steps = 8,
            .cfg = 1.0,
        },
        // ComfyUI's own `image_mage_flow_t2i_int8` template: 1024x1024, 30 steps,
        // cfg 5, euler + `simple`. The 4-step turbo variant is a separate LoRA
        // file, not a checkpoint of its own.
        .mageflow => .{
            .label = "Mage-Flow (double-stream MMDiT)",
            .short = "Mage-Flow",
            .backends = &all_backends,
            .width = 1024,
            .height = 1024,
            .steps = 30,
            .cfg = 5.0,
        },
        // Bria's own recommendation (diffusers' pipeline): 50 steps, cfg 5, 1024².
        .fibo => .{
            .label = "Fibo 1.5 (MMDiT)",
            .short = "Fibo 1.5",
            .backends = &all_backends,
            .width = 1024,
            .height = 1024,
            .steps = 50,
            .cfg = 5.0,
        },
        // Bria's own recommendation and ComfyUI's template: 50 steps, cfg 5, ~1 MP.
        .fibo2 => .{
            .label = "Fibo 2.0 (single-stream DiT)",
            .short = "Fibo 2.0",
            .backends = &all_backends,
            .width = 1024,
            .height = 1024,
            .steps = 50,
            .cfg = 5.0,
        },
        // ComfyUI's `image_moss_image_t2i` template: 1024x1024, 25 steps, cfg 2.5,
        // `simple` with `er_sde`.
        .moss_image => .{
            .label = "MOSS-Image (single-stream DiT)",
            .short = "MOSS-Image",
            .backends = &all_backends,
            .width = 1024,
            .height = 1024,
            .steps = 25,
            .cfg = 2.5,
        },
        // diffusers' `QwenImage21Pipeline`: 1024x1024, 40 steps, no guidance ("meant
        // to be sampled without guidance"). Turbo is a checkpoint indistinguishable
        // by its weights; it runs on the `turbo` scheduler's 8 fixed sigmas.
        .qwen_image21 => .{
            .label = "Qwen-Image 2.1 (block-causal DiT)",
            .short = "Qwen-Image 2.1",
            .backends = &all_backends,
            .width = 1024,
            .height = 1024,
            .steps = 40,
            .cfg = 1.0,
        },
        .sd15 => .{
            .label = "SD1.5 (UNet)",
            .short = "SD 1.5",
            .backends = &all_backends,
            .prompt_style = .tags,
            .width = 512,
            .height = 512,
            .steps = 20,
            .cfg = 7.5,
        },
        // SDXL's native resolution is 1024²: it was trained with the size
        // micro-conditioning telling it so, and asking for 512² gets a model that
        // knows it is being asked for a small image and renders like it.
        .sdxl => .{
            .label = "SDXL (UNet, dual CLIP)",
            .short = "SDXL",
            .backends = &all_backends,
            .dual_conditioner = true,
            .prompt_style = .tags,
            .width = 1024,
            .height = 1024,
            .steps = 20,
            .cfg = 7.5,
        },
    };
}

// ── Readiness ─────────────────────────────────────────────────────────────────

/// Which override paths the user has actually set. A struct rather than a
/// positional list of bools so adding a component cannot silently transpose two
/// arguments at a call site.
pub const Overrides = struct {
    conditioner: bool = false,
    conditioner2: bool = false,
    decoder: bool = false,
    decoder2: bool = false,
};

/// Which components nothing supplies. The GUI shows these; the pipeline is what
/// actually enforces them (`error.ComponentNotInCheckpoint`).
pub const Missing = struct {
    conditioner: bool = false,
    conditioner2: bool = false,
    decoder: bool = false,
    decoder2: bool = false,

    pub fn any(self: Missing) bool {
        return self.conditioner or self.conditioner2 or self.decoder or self.decoder2;
    }
};

/// Given what the primary checkpoint carries and which overrides are set, what is
/// still unaccounted for.
///
/// A supplied side file counts even when we could not read it: an unreadable
/// *explicit* path fails loudly in `Session.init` with a real error, and
/// reporting it as "missing" here would name the wrong problem.
///
/// `conditioner2` can only be missing for an architecture that has one, for
/// everything else the pipeline never asks for it.
pub fn missing(info: Info, have: Overrides) Missing {
    const t = traits(info.family);
    return .{
        .conditioner = !info.contents.conditioner and !have.conditioner,
        .conditioner2 = t.dual_conditioner and !info.contents.conditioner2 and !have.conditioner2,
        .decoder = !t.no_decoder and !info.contents.decoder and !have.decoder,
        .decoder2 = t.dual_decoder and !info.contents.decoder2 and !have.decoder2,
    };
}

// ── Cached inspection ─────────────────────────────────────────────────────────

/// The result of looking at one path. `unset` for an empty path (the normal
/// state of an unused override), `failed` when the file could not be read or
/// recognized.
pub const Probe = union(enum) {
    unset,
    failed: anyerror,
    ok: Info,

    pub fn info(self: Probe) ?Info {
        return switch (self) {
            .ok => |i| i,
            else => null,
        };
    }
};

/// One path slot's memoized inspection.
///
/// Opening a checkpoint parses (and mmaps) its header, so the settings screen,
/// which re-renders every frame, must not do it per frame. The cache re-probes
/// only when the path text (or, for a side file, the family it is scanned
/// against) actually changes, which is exactly when the user edits the field.
pub const Cache = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    /// Owned copy of the path `result` describes ("" when nothing probed yet).
    path: []u8 = &.{},
    /// The family a *side* file was scanned against; null for a primary probe.
    fam_key: ?Family = null,
    result: Probe = .unset,

    pub fn init(gpa: std.mem.Allocator, io: std.Io) Cache {
        return .{ .gpa = gpa, .io = io };
    }

    pub fn deinit(self: *Cache) void {
        if (self.path.len > 0) self.gpa.free(self.path);
        self.* = undefined;
    }

    /// Drop the memo so the next call re-reads the file (e.g. after the user
    /// replaced the file on disk under an unchanged path).
    pub fn invalidate(self: *Cache) void {
        if (self.path.len > 0) self.gpa.free(self.path);
        self.path = &.{};
        self.fam_key = null;
        self.result = .unset;
    }

    /// Inspect a PRIMARY checkpoint: the denoiser decides the architecture, so
    /// this is the only probe that can determine a family.
    pub fn primary(self: *Cache, path: []const u8) Probe {
        return self.probe(path, null);
    }

    /// Inspect a SIDE file (text encoder / VAE) against an already-known family.
    /// A standalone CLIP or VAE export holds no denoiser, so it cannot name its
    /// own architecture, the primary checkpoint's family is the key.
    pub fn side(self: *Cache, path: []const u8, fam: Family) Probe {
        return self.probe(path, fam);
    }

    fn probe(self: *Cache, path: []const u8, fam: ?Family) Probe {
        if (std.mem.eql(u8, path, self.path) and famEql(fam, self.fam_key)) return self.result;

        if (self.path.len > 0) self.gpa.free(self.path);
        self.path = self.gpa.dupe(u8, path) catch &.{};
        self.fam_key = fam;
        self.result = if (path.len == 0) .unset else read(self.gpa, self.io, path, fam);
        return self.result;
    }

    fn famEql(a: ?Family, b: ?Family) bool {
        if (a == null and b == null) return true;
        if (a == null or b == null) return false;
        return a.? == b.?;
    }
};

/// Open `path` and report what it holds. `fam` null means "detect it" (primary);
/// non-null means "scan against this family" (a side file).
fn read(gpa: std.mem.Allocator, io: std.Io, path: []const u8, fam: ?Family) Probe {
    // Opens by MAGIC, so a GGUF denoiser works here exactly as it does in the
    // pipeline, the GUI never has to care which container a file uses. Header
    // only: a probe answers from names and shapes, and mapping a 14 GB DiT to
    // draw a settings line pulled the whole file through the page cache.
    var c = pipeline.Container.openHeader(gpa, io, path) catch |err| return .{ .failed = err };
    defer c.deinit();
    const store = c.store();
    const family = fam orelse (pipeline.detectFamily(store) catch |err| return .{ .failed = err });
    return .{ .ok = .{ .family = family, .contents = scan(store, family) } };
}

/// One-shot inspection of a primary checkpoint (no memo). For callers outside a
/// render loop.
pub fn inspect(gpa: std.mem.Allocator, io: std.Io, path: []const u8) Probe {
    return read(gpa, io, path, null);
}

/// One-shot inspection of a side file against a known family (no memo).
pub fn inspectSide(gpa: std.mem.Allocator, io: std.Io, path: []const u8, fam: Family) Probe {
    return read(gpa, io, path, fam);
}

// ── Tests ─────────────────────────────────────────────────────────────────────

test "traits: every family runs on the CPU, and the GPU list is per family" {
    // A family with fewer than all three device backends names EXACTLY the ones it
    // has kernels for: the GUI hides the rest, so a too-generous entry is a backend
    // it offers and the render then fails on. Add a row, do not edit the loop.
    const Narrowed = struct { fam: Family, devices: []const Backend };
    const narrowed = [_]Narrowed{
        // No Vulkan forward for its language model yet.
        .{ .fam = .nemotron_image, .devices = &.{ .zig_cuda, .cuda } },
    };
    inline for (@typeInfo(Family).@"enum".field_values) |value| {
        const fam: Family = @fromBackingInt(value);
        const t = traits(fam);
        // Every family runs on the CPU, without exception, that is the floor.
        try std.testing.expect(t.supports(.cpu));
        var devices: []const Backend = &.{ .vulkan, .zig_cuda, .cuda };
        for (narrowed) |n| {
            if (n.fam == fam) devices = n.devices;
        }
        for ([_]Backend{ .vulkan, .zig_cuda, .cuda }) |b| {
            var want = false;
            for (devices) |d| {
                if (d == b) want = true;
            }
            errdefer std.debug.print("{t} supports({t}) = {}\n", .{ fam, b, t.supports(b) });
            try std.testing.expectEqual(want, t.supports(b));
        }
    }
}

test "traits: each family has a label, a resolution and a positive step count" {
    inline for (@typeInfo(Family).@"enum".field_values) |value| {
        const t = traits(@fromBackingInt(value));
        try std.testing.expect(t.label.len > 0);
        try std.testing.expect(t.short.len > 0 and t.short.len < t.label.len);
        try std.testing.expect(t.width > 0 and t.height > 0);
        try std.testing.expect(t.steps > 0);
        try std.testing.expect(t.cfg >= 1.0);
    }
}

test "traits: the CLIP families read tags and every LLM-encoded one reads prose" {
    for (std.enums.values(Family)) |f| {
        const want: PromptStyle = switch (f) {
            .sd15, .sdxl => .tags,
            else => .prose,
        };
        errdefer std.debug.print("{t} reads {t}\n", .{ f, traits(f).prompt_style });
        try std.testing.expectEqual(want, traits(f).prompt_style);
    }
}

test "traits: the families' defaults differ in the fields that matter" {
    // Swapping one family's CFG or resolution for another's is a visibly wrong
    // image, not a preference, these must not converge by accident.
    try std.testing.expect(traits(.sd15).cfg != traits(.krea2).cfg);
    try std.testing.expect(traits(.sd15).width != traits(.krea2).width);
    try std.testing.expect(traits(.sdxl).width != traits(.sd15).width);
    // SDXL is the only dual-tower architecture today.
    try std.testing.expect(traits(.sdxl).dual_conditioner);
    try std.testing.expect(!traits(.sd15).dual_conditioner);
    try std.testing.expect(!traits(.krea2).dual_conditioner);
}

/// A zero-payload safetensors over the given tensors, which is all a
/// header-only probe reads. Same idea as `catalog.stFile`, kept here so this
/// module's tests do not depend on that one's private helper.
const StTensor = struct { name: []const u8, dims: []const usize };

fn stFile(gpa: std.mem.Allocator, specs: []const StTensor) ![]u8 {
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

test "loraFits accepts a SenseNova sidecar and refuses a wrong-width one" {
    const gpa = std.testing.allocator;
    const cfg = tp.models.sensenova.u15_8b;
    const rank: usize = 128;
    const root = "diffusion_model.language_model.model.layers.0.self_attn.q_proj_mot_gen";

    // The shipped turbo LoRA's spelling and shapes: kohya `lora_down`/`lora_up`,
    // `a` contracting the model width and `b` emitting the linear's own.
    {
        const bytes = try stFile(gpa, &.{
            .{ .name = root ++ ".lora_down.weight", .dims = &.{ rank, cfg.dim } },
            .{ .name = root ++ ".lora_up.weight", .dims = &.{ cfg.qDim(), rank } },
        });
        defer gpa.free(bytes);
        var st = try tp.safetensors.SafeTensors.initFromSlice(gpa, bytes);
        defer st.deinit();
        const store: tp.weights.WeightStore = .{ .safetensors = &st };

        const info = loraScan(store).?;
        try std.testing.expectEqual(@as(u32, 1), info.targets);
        try std.testing.expectEqual(@as(u32, rank), info.rank);
        try std.testing.expectEqual(@as(u32, 1), info.depth);
        try std.testing.expect(loraFits(store, .sensenova));
        // No other family has a sidecar path, so none may claim it.
        for ([_]Family{ .krea2, .zimage, .anima, .sd15, .sdxl, .minimax_h3 }) |f| {
            try std.testing.expect(!loraFits(store, f));
        }
    }

    // Right names, wrong width: a LoRA for another variant of the architecture.
    // Its factors would still multiply, into the wrong columns.
    {
        const bytes = try stFile(gpa, &.{
            .{ .name = root ++ ".lora_down.weight", .dims = &.{ rank, cfg.dim / 2 } },
            .{ .name = root ++ ".lora_up.weight", .dims = &.{ cfg.qDim(), rank } },
        });
        defer gpa.free(bytes);
        var st = try tp.safetensors.SafeTensors.initFromSlice(gpa, bytes);
        defer st.deinit();
        const store: tp.weights.WeightStore = .{ .safetensors = &st };
        try std.testing.expect(loraScan(store) != null); // it IS a LoRA...
        try std.testing.expect(!loraFits(store, .sensenova)); // ...for something else
    }

    // Deeper than the trunk: also another variant. Depth is a BOUND, though, so
    // a LoRA that patches only some layers is fine, which the next case pins.
    {
        var buf: [256]u8 = undefined;
        const deep = try std.mem.print(&buf, "diffusion_model.language_model.model.layers.{d}.self_attn.q_proj_mot_gen.lora_down.weight", .{cfg.n_layers});
        const bytes = try stFile(gpa, &.{
            .{ .name = deep, .dims = &.{ rank, cfg.dim } },
        });
        defer gpa.free(bytes);
        var st = try tp.safetensors.SafeTensors.initFromSlice(gpa, bytes);
        defer st.deinit();
        const store: tp.weights.WeightStore = .{ .safetensors = &st };
        try std.testing.expect(!loraFits(store, .sensenova));
    }
}

test "a partial-depth LoRA fits, a DoRA fits, and a reshaped pad is refused" {
    const gpa = std.testing.allocator;
    const cfg = tp.models.sensenova.u15_8b;
    const rank: usize = 64;

    // Layer 0 and layer 5 only, which is a perfectly good style LoRA. Demanding
    // it name the deepest layer (the equality `storeFits` uses for a side file)
    // would reject it.
    {
        const bytes = try stFile(gpa, &.{
            .{ .name = "diffusion_model.language_model.model.layers.0.self_attn.q_proj_mot_gen.lora_down.weight", .dims = &.{ rank, cfg.dim } },
            .{ .name = "diffusion_model.language_model.model.layers.0.self_attn.q_proj_mot_gen.lora_up.weight", .dims = &.{ cfg.qDim(), rank } },
            .{ .name = "diffusion_model.language_model.model.layers.5.self_attn.q_proj_mot_gen.lora_down.weight", .dims = &.{ rank, cfg.dim } },
            .{ .name = "diffusion_model.language_model.model.layers.5.self_attn.q_proj_mot_gen.lora_up.weight", .dims = &.{ cfg.qDim(), rank } },
        });
        defer gpa.free(bytes);
        var st = try tp.safetensors.SafeTensors.initFromSlice(gpa, bytes);
        defer st.deinit();
        const store: tp.weights.WeightStore = .{ .safetensors = &st };
        const info = loraScan(store).?;
        try std.testing.expectEqual(@as(u32, 2), info.targets);
        try std.testing.expectEqual(@as(u32, 6), info.depth);
        try std.testing.expect(loraFits(store, .sensenova));
    }

    // DoRA is a sidecar too (its ratio is built from the base weight at attach).
    {
        const bytes = try stFile(gpa, &.{
            .{ .name = "diffusion_model.language_model.model.layers.0.self_attn.q_proj_mot_gen.lora_down.weight", .dims = &.{ rank, cfg.dim } },
            .{ .name = "diffusion_model.language_model.model.layers.0.self_attn.q_proj_mot_gen.lora_up.weight", .dims = &.{ cfg.qDim(), rank } },
            .{ .name = "diffusion_model.language_model.model.layers.0.self_attn.q_proj_mot_gen.dora_scale", .dims = &.{cfg.qDim()} },
        });
        defer gpa.free(bytes);
        var st = try tp.safetensors.SafeTensors.initFromSlice(gpa, bytes);
        defer st.deinit();
        const store: tp.weights.WeightStore = .{ .safetensors = &st };
        try std.testing.expect(loraScan(store).?.sidecar);
        try std.testing.expect(loraFits(store, .sensenova));
    }

    // A reshaped pad changes the base weight's own shape, which a sidecar cannot.
    {
        const bytes = try stFile(gpa, &.{
            .{ .name = "diffusion_model.language_model.model.layers.0.self_attn.q_proj_mot_gen.lora_down.weight", .dims = &.{ rank, cfg.dim } },
            .{ .name = "diffusion_model.language_model.model.layers.0.self_attn.q_proj_mot_gen.lora_up.weight", .dims = &.{ cfg.qDim(), rank } },
            .{ .name = "diffusion_model.language_model.model.layers.0.self_attn.q_proj_mot_gen.reshape_weight", .dims = &.{2} },
        });
        defer gpa.free(bytes);
        var st = try tp.safetensors.SafeTensors.initFromSlice(gpa, bytes);
        defer st.deinit();
        const store: tp.weights.WeightStore = .{ .safetensors = &st };
        try std.testing.expect(!loraScan(store).?.sidecar);
        try std.testing.expect(!loraFits(store, .sensenova));
    }

    // A kohya SD LoRA, one diffusers-named target and one LDM-named. The two SD
    // UNets share LDM names, so what places it is the cross-attention `to_k`
    // input: 768 is CLIP-L's context, SD1.5's; SDXL's is 2048. And no sidecar
    // family takes it.
    {
        const bytes = try stFile(gpa, &.{
            .{ .name = "lora_unet_down_blocks_0_attentions_0_proj_in.lora_down.weight", .dims = &.{ 32, 320 } },
            .{ .name = "lora_unet_down_blocks_0_attentions_0_proj_in.lora_up.weight", .dims = &.{ 320, 32 } },
            .{ .name = "lora_unet_input_blocks_4_1_transformer_blocks_0_attn2_to_k.lora_down.weight", .dims = &.{ 32, 768 } },
            .{ .name = "lora_unet_input_blocks_4_1_transformer_blocks_0_attn2_to_k.lora_up.weight", .dims = &.{ 640, 32 } },
        });
        defer gpa.free(bytes);
        var st = try tp.safetensors.SafeTensors.initFromSlice(gpa, bytes);
        defer st.deinit();
        const store: tp.weights.WeightStore = .{ .safetensors = &st };
        const info = loraScan(store).?;
        try std.testing.expectEqual(@as(u32, 2), info.targets);
        try std.testing.expect(loraFits(store, .sd15));
        try std.testing.expect(!loraFits(store, .sdxl));
        try std.testing.expect(!loraFits(store, .sensenova));
    }
}

test "loraFits offers an H3 trunk LoRA to both H3 families and to no other" {
    const gpa = std.testing.allocator;
    const t = tp.models.minimax_h3.release_trunk;
    const r: usize = 4;
    const qa = "diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight";
    const qb = "diffusion_model.blocks.0.attn.qkv_proj.lora_B.weight";
    const Case = struct { name: []const u8, specs: []const StTensor, fits: bool };
    const cases = [_]Case{
        // The shipped turbo LoRA's spelling (`lora_A`/`lora_B`) and widths.
        .{ .name = "turbo", .fits = true, .specs = &.{
            .{ .name = qa, .dims = &.{ r, t.hidden } },
            .{ .name = qb, .dims = &.{ t.qkvDim(), r } },
        } },
        .{ .name = "kohya", .fits = true, .specs = &.{
            .{ .name = "lora_unet_blocks_0_attn_qkv_proj.lora_down.weight", .dims = &.{ r, t.hidden } },
            .{ .name = "lora_unet_blocks_0_attn_qkv_proj.lora_up.weight", .dims = &.{ t.qkvDim(), r } },
        } },
        // A narrower trunk's: the right names, factors into the wrong columns.
        .{ .name = "narrow", .fits = false, .specs = &.{
            .{ .name = qa, .dims = &.{ r, t.hidden / 2 } },
            .{ .name = qb, .dims = &.{ t.qkvDim(), r } },
        } },
        // One block past the trunk's last: a deeper variant.
        .{ .name = "deep", .fits = false, .specs = &.{
            .{ .name = qa, .dims = &.{ r, t.hidden } },
            .{ .name = qb, .dims = &.{ t.qkvDim(), r } },
            .{ .name = std.fmt.comptimePrint("diffusion_model.blocks.{d}.attn.qkv_proj.lora_A.weight", .{t.n_layers}), .dims = &.{ r, t.hidden } },
            .{ .name = std.fmt.comptimePrint("diffusion_model.blocks.{d}.attn.qkv_proj.lora_B.weight", .{t.n_layers}), .dims = &.{ t.qkvDim(), r } },
        } },
    };
    for (cases) |c| {
        const bytes = try stFile(gpa, c.specs);
        defer gpa.free(bytes);
        var st = try tp.safetensors.SafeTensors.initFromSlice(gpa, bytes);
        defer st.deinit();
        const store: tp.weights.WeightStore = .{ .safetensors = &st };
        for (std.enums.values(Family)) |f| {
            const want = c.fits and (f == .minimax_h3 or f == .minimax_h3_image);
            errdefer std.debug.print("case {s}: loraFits({t}) = {}\n", .{ c.name, f, !want });
            try std.testing.expectEqual(want, loraFits(store, f));
        }
    }
}

test "missing: a bundled SD1.5 checkpoint needs no side files" {
    const bundled: Info = .{
        .family = .sd15,
        .contents = .{ .denoiser = true, .conditioner = true, .decoder = true },
    };
    try std.testing.expect(bundled.isComplete());
    try std.testing.expect(!missing(bundled, .{}).any());
}

test "missing: a denoiser-only checkpoint needs both, until they are supplied" {
    const only_unet: Info = .{ .family = .sd15, .contents = .{ .denoiser = true } };
    try std.testing.expect(!only_unet.isComplete());

    const none = missing(only_unet, .{});
    try std.testing.expect(none.conditioner and none.decoder);

    const te_only = missing(only_unet, .{ .conditioner = true });
    try std.testing.expect(!te_only.conditioner and te_only.decoder);

    const both = missing(only_unet, .{ .conditioner = true, .decoder = true });
    try std.testing.expect(!both.any());
}

test "missing: a bundled component is satisfied even with no override set" {
    // ggufy's SD arm: the GGUF holds only the UNet, CLIP+VAE come from the
    // original checkpoint. The mirror case, a checkpoint with a VAE but no
    // text encoder, must ask for exactly one file, not two.
    const unet_and_vae: Info = .{
        .family = .sd15,
        .contents = .{ .denoiser = true, .decoder = true },
    };
    const m = missing(unet_and_vae, .{});
    try std.testing.expect(m.conditioner);
    try std.testing.expect(!m.decoder);
}

test "missing: SDXL's second tower counts, and only for SDXL" {
    // A checkpoint holding both towers is complete...
    const bundled: Info = .{ .family = .sdxl, .contents = .{
        .denoiser = true,
        .conditioner = true,
        .conditioner2 = true,
        .decoder = true,
    } };
    try std.testing.expect(bundled.isComplete());
    try std.testing.expect(!missing(bundled, .{}).any());

    // ...while one holding only CLIP-L is NOT, even though every other
    // architecture would call the same contents complete.
    const half: Info = .{ .family = .sdxl, .contents = .{
        .denoiser = true,
        .conditioner = true,
        .decoder = true,
    } };
    try std.testing.expect(!half.isComplete());
    const m = missing(half, .{});
    try std.testing.expect(m.conditioner2);
    try std.testing.expect(!m.conditioner and !m.decoder);
    // Supplying it as an override resolves it.
    try std.testing.expect(!missing(half, .{ .conditioner2 = true }).any());

    // The identical contents under a single-tower family ask for nothing.
    const sd15: Info = .{ .family = .sd15, .contents = half.contents };
    try std.testing.expect(sd15.isComplete());
    try std.testing.expect(!missing(sd15, .{}).any());
    // ...and an override for a tower the architecture does not have is simply
    // ignored here (the pipeline never resolves `conditioner2` for it).
    try std.testing.expect(!missing(sd15, .{ .conditioner2 = true }).any());
}

test "spec: only SDXL probes a second tower, with its own spelling" {
    // Reads `pipeline`'s table directly, this file no longer keeps a copy, and the
    // point of the test is that the GUI's readiness view and the pipeline's resolver
    // cannot disagree about what a checkpoint contains.
    _ = try pipeline.componentSpec(.sdxl, .conditioner2);
    try std.testing.expectError(error.NoSuchComponent, pipeline.componentSpec(.sd15, .conditioner2));
    try std.testing.expectError(error.NoSuchComponent, pipeline.componentSpec(.krea2, .conditioner2));
    // The two SDXL towers are spelled differently inside one file; reusing
    // embedder 0's probe for embedder 1 would find nothing and report a bundled
    // checkpoint as incomplete.
    try std.testing.expect(!std.mem.eql(
        u8,
        (try pipeline.componentSpec(.sdxl, .conditioner)).probes[0],
        (try pipeline.componentSpec(.sdxl, .conditioner2)).probes[0],
    ));
}

test "the GUI sees a GGUF text encoder as carrying a conditioner" {
    // The regression this file's `storeHas` comment describes: the GUI kept its own
    // probe table with ONE spelling per component, so a `.gguf` encoder, whose tensors
    // are `embed_tokens.weight`, not `model.embed_tokens.weight`, scanned as empty and
    // the settings panel refused a file the engine loads fine.
    const gpa = std.testing.allocator;
    var b = try tp.gguf.TestBuilder.init(gpa, 3, 1, 1);
    defer b.deinit();
    try b.kvStr("general.architecture", "qwen3");
    // llama.cpp's spelling, which `canonicalName` maps to a BARE `embed_tokens.weight`
    // no `model.` to restore. That is the whole bug in one tensor name.
    try b.tensor("token_embd.weight", &.{ 4, 2 }, 0, 0);
    const file = try b.finish(&@as([32]u8, @splat(0)));
    defer gpa.free(file);
    var g = try tp.gguf.Gguf.initFromSlice(gpa, file);
    defer g.deinit();
    try std.testing.expect(storeHas(.{ .gguf = &g }, .zimage, .conditioner));
    try std.testing.expect(storeHas(.{ .gguf = &g }, .krea2, .conditioner));
}

fn viewOf(dims: []const usize) tp.weights.TensorView {
    return .{
        .info = .{ .name = "t", .dtype = .f32, .shape = tp.tensor.Shape.init(dims), .start = 0, .end = 0 },
        .bytes = &.{},
    };
}

test "componentFits tells the two Qwen3 encoders and the two KL VAEs apart" {
    // The same probe name answers for all of these; only the width says which.
    const q4b = viewOf(&.{ 151936, 2560 });
    const q06b = viewOf(&.{ 151936, 1024 });
    try std.testing.expect(componentFits(q4b, .zimage, .conditioner));
    try std.testing.expect(!componentFits(q4b, .anima, .conditioner));
    try std.testing.expect(componentFits(q06b, .anima, .conditioner));
    try std.testing.expect(!componentFits(q06b, .zimage, .conditioner));
    try std.testing.expect(componentFits(q4b, .krea2, .conditioner));

    const kl4 = viewOf(&.{ 512, 4, 3, 3 });
    const kl16 = viewOf(&.{ 512, 16, 3, 3 });
    try std.testing.expect(componentFits(kl4, .sd15, .decoder));
    try std.testing.expect(componentFits(kl4, .sdxl, .decoder));
    try std.testing.expect(!componentFits(kl4, .zimage, .decoder));
    try std.testing.expect(componentFits(kl16, .zimage, .decoder));
    try std.testing.expect(!componentFits(kl16, .sd15, .decoder));

    // `decoder.conv1.weight` of the Wan 2.1, Wan 2.2 and Qwen-Image 2.1 VAEs.
    const wan21 = viewOf(&.{ 384, 16, 3, 3, 3 });
    const wan22 = viewOf(&.{ 1024, 48, 3, 3, 3 });
    const qi21 = viewOf(&.{ 1152, 64, 1, 3, 3 });
    for ([_]Family{ .krea2, .anima }) |fam| {
        try std.testing.expect(componentFits(wan21, fam, .decoder));
        try std.testing.expect(!componentFits(wan22, fam, .decoder));
        try std.testing.expect(!componentFits(qi21, fam, .decoder));
    }

    // CLIP-L and CLIP-G norms.
    try std.testing.expect(componentFits(viewOf(&.{768}), .sd15, .conditioner));
    try std.testing.expect(!componentFits(viewOf(&.{1280}), .sd15, .conditioner));
    try std.testing.expect(componentFits(viewOf(&.{1280}), .sdxl, .conditioner2));
    try std.testing.expect(!componentFits(viewOf(&.{768}), .sdxl, .conditioner2));
}

test "Contents.has covers every component" {
    const c: Contents = .{ .denoiser = true, .decoder = true, .conditioner2 = true };
    inline for (@typeInfo(Component).@"enum".field_values) |value| {
        const comp: Component = @fromBackingInt(value);
        const want = switch (comp) {
            .denoiser, .decoder, .conditioner2 => true,
            // both left false above, so a `has` that ignored its argument fails
            .conditioner, .decoder2 => false,
        };
        try std.testing.expectEqual(want, c.has(comp));
    }
}

test "Cache memoizes by path and re-probes when it changes" {
    var threaded = std.Io.Threaded.init(std.testing.allocator, .{});
    defer threaded.deinit();
    var cache = Cache.init(std.testing.allocator, threaded.io());
    defer cache.deinit();

    // An empty path is "not configured", not an error.
    try std.testing.expect(cache.primary("") == .unset);
    try std.testing.expect(cache.primary("") == .unset);

    // A path that cannot exist probes once and memoizes the failure.
    const p = "/nonexistent/tp-gui-test-checkpoint.safetensors";
    try std.testing.expect(cache.primary(p) == .failed);
    // Same path -> memo (no second open).
    try std.testing.expect(cache.primary(p) == .failed);
    try std.testing.expectEqualStrings(p, cache.path);
    // Back to empty -> unset again.
    try std.testing.expect(cache.primary("") == .unset);
    try std.testing.expectEqual(@as(usize, 0), cache.path.len);
}

test "Cache keys a side probe on the family too" {
    var threaded = std.Io.Threaded.init(std.testing.allocator, .{});
    defer threaded.deinit();
    var cache = Cache.init(std.testing.allocator, threaded.io());
    defer cache.deinit();

    const p = "/nonexistent/tp-gui-test-vae.safetensors";
    _ = cache.side(p, .krea2);
    try std.testing.expectEqual(@as(?Family, .krea2), cache.fam_key);
    // Same path, different family: must re-probe rather than reuse the krea2
    // answer, the probe names are per-family.
    _ = cache.side(p, .sd15);
    try std.testing.expectEqual(@as(?Family, .sd15), cache.fam_key);
}

/// libc getenv (std.posix.getenv is gone; the module links libc via
/// TensorPencil). Only used by the opt-in test below.
extern fn getenv(name: [*:0]const u8) ?[*:0]const u8;

test "probe tables match a real checkpoint (opt-in)" {
    // The probe names here MIRROR `pipeline.componentSpec`, and a mirror drifts.
    // Point TP_SPEC_CHECKPOINT at a real bundled checkpoint to check the tables
    // against one; unset (the default, and CI) skips. Silent on success, a
    // passing test must not write to stderr.
    const raw = getenv("TP_SPEC_CHECKPOINT") orelse return;
    const path = std.mem.span(raw);
    if (path.len == 0) return;

    var threaded = std.Io.Threaded.init(std.testing.allocator, .{});
    defer threaded.deinit();

    const r = inspect(std.testing.allocator, threaded.io(), path);
    errdefer std.debug.print("TP_SPEC_CHECKPOINT={s} -> {any}\n", .{ path, r });
    const info = r.info() orelse return error.CheckpointNotRecognized;
    // A bundled checkpoint must read as complete. If this fails the prefix
    // spellings drifted from the pipeline's, and the settings screen is telling
    // users a working model is missing pieces.
    try std.testing.expect(info.contents.denoiser);
    try std.testing.expect(info.isComplete());
}

test "the vision tower tells krea2's encoder from Z-Image's at either nesting" {
    const gpa = std.testing.allocator;
    const hidden = tp.models.qwen3.Config.vl_4b.hidden;
    const last = tp.models.qwen3.Config.vl_4b.n_layers - 1;
    const tower = "model.visual.patch_embed.proj.weight";
    var nb: [80]u8 = undefined;
    var fb: [80]u8 = undefined;
    const nested_norm = try std.mem.print(&nb, "model.language_model.layers.{d}.input_layernorm.weight", .{last});
    const flat_norm = try std.mem.print(&fb, "model.layers.{d}.input_layernorm.weight", .{last});

    const check = struct {
        fn f(bytes: []u8, what: []const u8, want_krea2: bool) !void {
            var st = try tp.safetensors.SafeTensors.initFromSlice(std.testing.allocator, bytes);
            defer st.deinit();
            const store: tp.weights.WeightStore = .{ .safetensors = &st };
            const k = storeFits(store, .krea2, .conditioner);
            const z = storeFits(store, .zimage, .conditioner);
            errdefer std.debug.print("{s}: krea2={} zimage={}\n", .{ what, k, z });
            // Exactly one family may take any of them.
            try std.testing.expectEqual(want_krea2, k);
            try std.testing.expectEqual(!want_krea2, z);
            // And the ENGINE must answer the same: the VL config resolves onto a
            // prefix a krea2 encoder actually has, and onto one a plain Qwen3-4B
            // does not, so that file fails by tensor name instead of loading at
            // 1e6 where the diffusion model was trained against 5e6.
            const vl = tp.models.qwen3.Config.vl_4b;
            var pb: [96]u8 = undefined;
            const embed = try std.mem.print(&pb, "{s}embed_tokens.weight", .{vl.resolvePrefix(store)});
            try std.testing.expectEqual(want_krea2, store.get(embed) != null);
        }
    }.f;

    // `componentFits` reads the width only, so a short vocab keeps these small;
    // the depth probe wants the last layer's norm and not the one past it.
    {
        const bytes = try stFile(gpa, &.{
            .{ .name = "model.language_model.embed_tokens.weight", .dims = &.{ 4, hidden } },
            .{ .name = nested_norm, .dims = &.{hidden} },
            .{ .name = tower, .dims = &.{ 2, 2 } },
        });
        defer gpa.free(bytes);
        try check(bytes, "VL nested", true);
    }
    {
        const bytes = try stFile(gpa, &.{
            .{ .name = "model.embed_tokens.weight", .dims = &.{ 4, hidden } },
            .{ .name = flat_norm, .dims = &.{hidden} },
            .{ .name = tower, .dims = &.{ 2, 2 } },
        });
        defer gpa.free(bytes);
        try check(bytes, "VL flattened onto model.", true);
    }
    {
        const bytes = try stFile(gpa, &.{
            .{ .name = "model.embed_tokens.weight", .dims = &.{ 4, hidden } },
            .{ .name = flat_norm, .dims = &.{hidden} },
        });
        defer gpa.free(bytes);
        try check(bytes, "plain Qwen3-4B", false);
    }
    // A bundled checkpoint keeps the whole encoder under a prefix, tower and
    // all. Asked flat, such a file answers "no tower" and is then taken for the
    // one family it is wrong for.
    {
        var eb: [96]u8 = undefined;
        var pnb: [96]u8 = undefined;
        var tb: [96]u8 = undefined;
        const bytes = try stFile(gpa, &.{
            .{ .name = try std.mem.print(&eb, "text_encoders.model.embed_tokens.weight", .{}), .dims = &.{ 4, hidden } },
            .{ .name = try std.mem.print(&pnb, "text_encoders.{s}", .{flat_norm}), .dims = &.{hidden} },
            .{ .name = try std.mem.print(&tb, "text_encoders.{s}", .{tower}), .dims = &.{ 2, 2 } },
        });
        defer gpa.free(bytes);
        var st = try tp.safetensors.SafeTensors.initFromSlice(gpa, bytes);
        defer st.deinit();
        const store: tp.weights.WeightStore = .{ .safetensors = &st };
        try std.testing.expect(storeFits(store, .krea2, .conditioner));
        try std.testing.expect(!storeFits(store, .zimage, .conditioner));
    }
}

test "a language model retrained as an image generator is no family's text encoder" {
    const gpa = std.testing.allocator;
    const hidden = tp.models.qwen3.Config.vl_8b.hidden;
    var nb: [80]u8 = undefined;
    const norm = try std.mem.print(&nb, "model.language_model.layers.{d}.input_layernorm.weight", .{tp.models.qwen3.Config.vl_8b.n_layers - 1});
    const encoder = [_]StTensor{
        .{ .name = "model.language_model.embed_tokens.weight", .dims = &.{ 4, hidden } },
        .{ .name = norm, .dims = &.{hidden} },
        .{ .name = "model.visual.patch_embed.proj.weight", .dims = &.{ 2, 2 } },
    };
    const cases = [_]struct { extra: ?StTensor, fits: bool }{
        .{ .extra = null, .fits = true },
        // HiDream-O1's layout: the generator heads sit beside the language model.
        .{ .extra = .{ .name = "model.t_embedder1.mlp.0.weight", .dims = &.{ 2, 2 } }, .fits = false },
        // A bundled checkpoint's denoiser lives under its own root, not beside the encoder.
        .{ .extra = .{ .name = "model.diffusion_model.t_embedder.mlp.0.weight", .dims = &.{ 2, 2 } }, .fits = true },
    };
    for (cases) |c| {
        var tensors: std.ArrayList(StTensor) = .empty;
        defer tensors.deinit(gpa);
        try tensors.appendSlice(gpa, &encoder);
        if (c.extra) |e| try tensors.append(gpa, e);
        const bytes = try stFile(gpa, tensors.items);
        defer gpa.free(bytes);
        var st = try tp.safetensors.SafeTensors.initFromSlice(gpa, bytes);
        defer st.deinit();
        const got = storeFits(.{ .safetensors = &st }, .qwen_image21, .conditioner);
        errdefer std.debug.print("extra {?s}: fits={}\n", .{ if (c.extra) |e| e.name else null, got });
        try std.testing.expectEqual(c.fits, got);
    }
}

test "loraFits takes a diffusers-spelled Qwen-Image 2.1 LoRA and nothing else claims it" {
    const gpa = std.testing.allocator;
    const d = tp.models.qwen_image21.features;
    const rank: usize = 16;
    // diffusers writes `transformer.<name>`; bare names are the same file without it.
    for ([_][]const u8{ "transformer.", "" }) |pfx| {
        var na: [128]u8 = undefined;
        var nb: [128]u8 = undefined;
        const a = try std.mem.print(&na, "{s}transformer_blocks.0.attn.to_q.lora_A.weight", .{pfx});
        const b = try std.mem.print(&nb, "{s}transformer_blocks.0.attn.to_q.lora_B.weight", .{pfx});
        const bytes = try stFile(gpa, &.{
            .{ .name = a, .dims = &.{ rank, d } },
            .{ .name = b, .dims = &.{ d, rank } },
        });
        defer gpa.free(bytes);
        var st = try tp.safetensors.SafeTensors.initFromSlice(gpa, bytes);
        defer st.deinit();
        const store: tp.weights.WeightStore = .{ .safetensors = &st };
        errdefer std.debug.print("prefix '{s}'\n", .{pfx});
        try std.testing.expect(loraFits(store, .qwen_image21));
        // Mage-Flow and MOSS share the name and read only `diffusion_model.`.
        for ([_]Family{ .mageflow, .moss_image, .krea2, .zimage, .sensenova }) |f|
            try std.testing.expect(!loraFits(store, f));
    }
    // Qwen-Image 1.0's LoRAs use the same bare names at 3072 wide and 60 deep.
    {
        const bytes = try stFile(gpa, &.{
            .{ .name = "transformer_blocks.59.attn.to_q.lora_A.weight", .dims = &.{ rank, 3072 } },
            .{ .name = "transformer_blocks.59.attn.to_q.lora_B.weight", .dims = &.{ 3072, rank } },
            .{ .name = "transformer_blocks.0.attn.to_q.lora_A.weight", .dims = &.{ rank, 3072 } },
            .{ .name = "transformer_blocks.0.attn.to_q.lora_B.weight", .dims = &.{ 3072, rank } },
        });
        defer gpa.free(bytes);
        var st = try tp.safetensors.SafeTensors.initFromSlice(gpa, bytes);
        defer st.deinit();
        try std.testing.expect(!loraFits(.{ .safetensors = &st }, .qwen_image21));
    }
}
