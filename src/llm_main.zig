//! tp-llm, LLM chat CLI, a thin driver over the TensorPencil library.
//!
//! One-shot (--prompt) or interactive multi-turn chat (no --prompt) over the
//! Qwen3-VL-4B stack on the cpu / vulkan / zig-cuda / cuda backends. Use
//! -Doptimize=ReleaseFast; Debug is far too slow for a 4B model.

const std = @import("std");
const Io = std.Io;

const TensorPencil = @import("TensorPencil");
const vips = @import("vips");
const qwen3 = TensorPencil.models.qwen3;
const qwen3_cuda = TensorPencil.models.qwen3_cuda;
const llm = TensorPencil.llm;
const residency = TensorPencil.residency;

/// libc getenv (std.posix.getenv is gone; we link libc). Used for the
/// TP_VIT_DUMP debug hook.
extern fn getenv(name: [*:0]const u8) ?[*:0]const u8;

const usage =
    \\usage: tp-llm --model <qwen3.safetensors> --prompt <text>
    \\              [--backend cpu|zig-cuda|cuda|vulkan]  (default: CUDA with an NVIDIA device, else Vulkan, else cpu)
    \\              [--system <text>] [--tools <tools.json>]
    \\              [--max-tokens <n>] [--max-context <n>]
    \\              [--kv-dtype f32|f16|q8_0] [--mmap pread|mmap|buffered]
    \\              [--temperature <t>] [--top-k <n>] [--top-p <p>] [--min-p <p>]
    \\              [--repeat-penalty <r>] [--repeat-last-n <n>]
    \\              [--presence-penalty <p>] [--frequency-penalty <p>]
    \\              [--seed <n>] [--greedy] [--no-think] [--reasoning-effort high|medium|low]
    \\              [--reasoning-markers "<open>,<close>"]
    \\              [--canonical-template]
    \\              [--weight-noise <curve>] [--weight-noise-amount <a>]
    \\              [--weight-noise-seed <n>]
    \\              [--spec-k <n>] [--draft-model <qwen3.safetensors>]
    \\              [--eagle <eagle3.safetensors>] [--tree <nodes>]
    \\              [--vram-budget <GiB>] [--cpu-layers tail|attn] [--offload-grow]
    \\              [--llm-gemm auto|grouped|mmq|dequant] [--bench <rounds>]
    \\              [--image <image> --mmproj <mmproj.gguf>]
    \\              [--vision-budget low|medium|high|ultra|max | <tokens>]  (gemma4v)
    \\
    \\--max-context caps the context window; the default is the model's
    \\trained context length (up to 128k). Only a small initial slice of KV
    \\rows (4096, or the prompt size) is committed up front; the cache grows
    \\in place on demand, so a large window costs VRAM only as the
    \\conversation actually fills it. Under VRAM pressure growth migrates
    \\whole layers to the CPU (hybrid split) instead of failing, and the
    \\session ends only when nothing more can be freed.
    \\Speculative runs (--spec-k/--draft-model/--eagle/--tree) reserve
    \\the whole window physically up front, so their default window stays 4096.
    \\--backend vulkan, without an explicit --max-context, auto-sizes to the
    \\largest window whose KV fits in VRAM beside the weights,
    \\capped at the trained length.
    \\Sampling defaults follow Qwen3 non-thinking recommendations:
    \\temperature 0.7, top-k 20, top-p 0.8. --greedy = --temperature 0.
    \\--min-p drops candidates below <p> times the top candidate's
    \\probability (default 0 = off). The penalties scan the last
    \\--repeat-last-n context tokens (default 64; 0 disables them):
    \\--repeat-penalty divides a seen token's positive logit (default 1 =
    \\off), --presence-penalty subtracts a flat amount from every seen
    \\token, --frequency-penalty subtracts per occurrence (defaults 0 =
    \\off; llama.cpp formulas). Any active penalty needs the full logits,
    \\so it takes the CPU-sampling path on GPU backends (slower per token).
    \\Seed defaults to the clock; pass --seed to reproduce a session (it is
    \\the base of a per-turn seed sequence, so turns stay independent).
    \\Reasoning is on by default for models that support it (Qwen3.5, K2 Horizon, Gemma 4,
    \\Muse Glimmer): the model emits a thought block before its answer. --no-think disables
    \\it (the turn is primed with an empty thought so the model answers directly);
    \\--think forces it on. No effect on non-reasoning models (e.g. Gemma 3).
    \\--reasoning-effort selects K2 Horizon's or Muse Glimmer's high, medium, or low thought mode.
    \\Which markers delimit a thought block is read from the model's OWN chat
    \\template when it names a pair this build knows, and only otherwise guessed
    \\from the architecture. --reasoning-markers overrides both, for a fine-tune
    \\that invented its own (e.g. --reasoning-markers "<reason>,</reason>").
    \\--weight-noise perturbs the block-quant weights DURING generation: every
    \\256-weight super-block's scale is multiplied by 1 + sigma*u, u uniform in
    \\[-1,1], redrawn on every forward pass. Unlike temperature, which can only
    \\reweight the distribution the weights already produced, this samples a
    \\nearby MODEL, so the token ranking itself moves while grammar stays intact.
    \\The argument is a CURVE, not a constant: an expression in `t`, the
    \\normalized layer depth, 0 at the first decoder layer and exactly 1 at the
    \\LM head (`l` and `n` give absolute positions; abs sqrt exp log sin cos min
    \\max clamp pow and pi are available; there is no conditional, use max/clamp
    \\to gate). A bare number is a flat curve.
    \\WHERE the noise sits matters more than how much. At a matched budget, late
    \\noise corrupts tokens (glyph salad) while early noise of the same size
    \\leaves prose fluent and changes what the model is reasoning about, so a
    \\front-loaded curve takes a far bigger amplitude than a flat one:
    \\  0.03                     flat, mild rephrasing
    \\  0.08*(1-t)^2             front-loaded, clearly different wording
    \\  0.4*(1-t)^2              a different answer, still clean prose
    \\  max(0, 0.6*(1-t/0.4))    noise on the first 40% of the stack only
    \\A curve may also read `a`, which --weight-noise-amount sets (default 1), so
    \\the shape and the amount stay separate knobs: --weight-noise "a*(1-t)^2"
    \\--weight-noise-amount 0.4 is the third line above. A curve that never
    \\mentions `a` simply ignores the amount.
    \\Pushed too far the failure mode is structural, not lexical: fluent
    \\sentences with a broken plan (0.8*(1-t)^3 loops). 0 or "" = off, and off
    \\is bit-identical. CUDA backends only, and only where the weight's dtype
    \\has a noise path.
    \\--weight-noise-seed bases the stream: the same seed, curve and prompt
    \\reproduce a generation exactly, which is what makes a sweep readable.
    \\--llm-gemm forces the kernel every batched (prefill / verify) block-quant
    \\linear takes on the CUDA backends: grouped dp4a GEMVs, the packed-weight
    \\MMQ tensor-core GEMM, or dequant-to-f16 GEMM. The default picks per weight
    \\by shape and row count; this makes those crossovers measurable from one
    \\binary. Decode (one row) is unaffected, and a weight that cannot take the
    \\forced kernel keeps its automatic route.
    \\--canonical-template ignores the model's own embedded chat template and
    \\renders a known-good one instead: Google's upstream template for Gemma 4,
    \\froggeric's fixed template for Qwen 3.5/3.6/3.8. For finetunes and
    \\requantizations shipping an older or altered variant. A file carrying no
    \\template at all already gets the stand-in without this flag.
    \\--spec-k enables speculative decoding (prompt-lookup drafting, up to n
    \\tokens verified per forward; lossless — same output distribution).
    \\--draft-model drafts with a smaller model instead (e.g. Qwen3-0.6B;
    \\cpu / zig-cuda / cuda backends; implies --spec-k 4 unless given).
    \\--eagle drafts with a trained EAGLE-3 head reading the target's own
    \\hidden states (zig-cuda / cuda; implies --spec-k 4 unless given).
    \\--tree drafts a branching token TREE per verify forward instead of a
    \\chain (up to <nodes> tree nodes, e.g. 16; requires --eagle and
    \\--greedy; still lossless — byte-identical to vanilla greedy).
    \\--tools <tools.json> declares functions the model may call, rendered in
    \\its OWN trained format by its embedded chat template (a JSON array of
    \\{"name","description","parameters"} objects, or the OpenAI
    \\{"type":"function","function":{…}} wrapping — either spelling). The calls
    \\in each reply are parsed back out and printed; nothing is executed, so
    \\answer one by hand with /tool <result> and the model sees it as a real
    \\tool response. A template that renders no tool declarations (Gemma 3,
    \\plain llama) says so instead of silently dropping them.
    \\Without --prompt, tp-llm runs an interactive multi-turn chat: Enter
    \\sends the message, Shift-Enter (or Alt-Enter) inserts a newline, and
    \\pasted multi-line text stays one message (bracketed paste); /exit or
    \\Ctrl-D quits. Piped stdin reads one message per line. With --mmproj
    \\on the zig-cuda/cuda backends, chat turns may attach images anywhere
    \\in the message as @path.jpg or @"path with spaces.png" mentions
    \\(multiple per turn; qwen35 GGUF models). Images decode via system
    \\libvips: jpeg/png/webp/gif/tiff/bmp, EXIF rotation applied.
    \\LLM weights are always fully resident on the device (never streamed
    \\per token). A model that doesn't fit degrades via the CPU layer split:
    \\--cpu-layers (qwen3/qwen35 GGUF, zig-cuda/cuda, text-only) fits the model
    \\under --vram-budget by running whole layers on the CPU (their weights
    \\never touch the device). The layer count is derived from the budget;
    \\"tail" keeps a contiguous device prefix (the last N layers go to CPU),
    \\"attn" evicts the KV-growing attention layers first.
    \\--offload-grow (implies the split, attn policy unless --cpu-layers given)
    \\is the DYNAMIC form: it starts with as many layers on the GPU as fit under
    \\--vram-budget and migrates more to the CPU on demand as the KV cache grows,
    \\so short contexts run at full speed and long ones degrade gradually.
    \\--vram-budget <GiB> caps device memory for the split planners above and
    \\has no effect without one of them (weight streaming has been removed).
    \\
;

/// `--canonical-template`: render a known-good chat template instead of the
/// model's embedded one, for finetunes and requantizations that ship an older
/// or altered variant. Google's upstream one for gemma4, froggeric's fixed one
/// for qwen35. Set in `main`'s arg loop, read by `runGemma4` / `runQwen35`.
/// A checkpoint carrying NO template at all does not need this: `fromGguf`
/// already stands one in where it can.
var g_canonical_template: bool = false;

/// `--bench N`: time N warm rounds of the one-shot prompt on the live stepper instead
/// of chatting (`benchStepper`). Read by the drivers that support it.
var g_bench_rounds: usize = 0;

pub fn main(init: std.process.Init) !void {
    const arena: std.mem.Allocator = init.arena.allocator();
    // DIAGNOSTICS of the decode GEMV policy (`dual_lin.dual_decode`, `.decode_dp4a`):
    // the dual row GEMV for every block quant, and the f32 dequant in place of the
    // q8 activation, so one model measures the two kernels against each other.
    if (getenv("TP_DUAL_DECODE") != null) TensorPencil.models.dual_lin.dual_decode = true;
    if (getenv("TP_NO_DP4A") != null) TensorPencil.models.dual_lin.decode_dp4a = false;
    const io = init.io;
    const args = try init.minimal.args.toSlice(arena);
    // Per-token buffers churn (alloc/free every forward pass); the process
    // arena never frees, so the generation loop gets a real allocator.
    const gpa = std.heap.smp_allocator;

    var stdout_buffer: [4096]u8 = undefined;
    var stdout_file_writer: Io.File.Writer = .init(.stdout(), io, &stdout_buffer);
    const stdout = &stdout_file_writer.interface;
    if (args.len == 2 and std.mem.eql(u8, args[1], "--version")) {
        try stdout.print("tp-llm {s}\n", .{@import("version").string});
        return stdout.flush();
    }

    var model_path: ?[]const u8 = null;
    var debug_batch: usize = 0;
    var image_path: ?[]const u8 = null;
    var mmproj_path: ?[]const u8 = null;
    var vision_budget: usize = 0; // 0 = tower default (gemma4v: "high" = 280 tokens)
    var draft_path: ?[]const u8 = null;
    var eagle_path: ?[]const u8 = null;
    var prompt: ?[]const u8 = null;
    var system: ?[]const u8 = null;
    var tools_path: ?[]const u8 = null;
    var backend_arg: ?BackendKind = null;
    var profile = false;
    var vram_budget: u64 = 0;
    var cpu_split: ?TensorPencil.models.qwen35_cuda.CpuSplitPolicy = null;
    var dynamic_offload = false;
    var max_context_arg: ?usize = null;
    var opts: llm.engine.Options = .{ .seed = @truncate(@as(u96, @bitCast(Io.Clock.real.now(io).nanoseconds))) };

    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--model")) {
            model_path = try nextArg(args, &i);
        } else if (std.mem.eql(u8, a, "--debug-batch")) {
            debug_batch = try std.fmt.parseInt(usize, try nextArg(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--image")) {
            image_path = try nextArg(args, &i);
        } else if (std.mem.eql(u8, a, "--mmproj")) {
            mmproj_path = try nextArg(args, &i);
        } else if (std.mem.eql(u8, a, "--vision-budget")) {
            const v = try nextArg(args, &i);
            vision_budget = if (TensorPencil.models.gemma4v_vit.Budget.parse(v)) |b|
                b.tokens()
            else
                std.fmt.parseInt(usize, v, 10) catch {
                    try stdout.print("unknown --vision-budget: {s} (low|medium|high|ultra|max | <tokens>)\n", .{v});
                    try stdout.flush();
                    return error.InvalidArgument;
                };
        } else if (std.mem.eql(u8, a, "--prompt")) {
            prompt = try nextArg(args, &i);
        } else if (std.mem.eql(u8, a, "--system")) {
            system = try nextArg(args, &i);
        } else if (std.mem.eql(u8, a, "--tools")) {
            tools_path = try nextArg(args, &i);
        } else if (std.mem.eql(u8, a, "--max-tokens")) {
            opts.max_new_tokens = try std.fmt.parseInt(usize, try nextArg(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--max-context")) {
            max_context_arg = try std.fmt.parseInt(usize, try nextArg(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--kv-dtype")) {
            const name = try nextArg(args, &i);
            opts.kv_dtype = llm.kv_cache.KvDtype.parse(name) orelse {
                try stdout.print("unknown --kv-dtype: {s} (f32 | f16 | q8_0)\n", .{name});
                try stdout.flush();
                return error.InvalidArgument;
            };
        } else if (std.mem.eql(u8, a, "--temperature")) {
            opts.sampling.temperature = try std.fmt.parseFloat(f32, try nextArg(args, &i));
        } else if (std.mem.eql(u8, a, "--top-k")) {
            opts.sampling.top_k = try std.fmt.parseInt(usize, try nextArg(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--top-p")) {
            opts.sampling.top_p = try std.fmt.parseFloat(f32, try nextArg(args, &i));
        } else if (std.mem.eql(u8, a, "--min-p")) {
            opts.sampling.min_p = try std.fmt.parseFloat(f32, try nextArg(args, &i));
        } else if (std.mem.eql(u8, a, "--repeat-penalty")) {
            opts.sampling.repeat_penalty = try std.fmt.parseFloat(f32, try nextArg(args, &i));
        } else if (std.mem.eql(u8, a, "--repeat-last-n")) {
            opts.sampling.repeat_last_n = try std.fmt.parseInt(usize, try nextArg(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--presence-penalty")) {
            opts.sampling.presence_penalty = try std.fmt.parseFloat(f32, try nextArg(args, &i));
        } else if (std.mem.eql(u8, a, "--frequency-penalty")) {
            opts.sampling.frequency_penalty = try std.fmt.parseFloat(f32, try nextArg(args, &i));
        } else if (std.mem.eql(u8, a, "--seed")) {
            opts.seed = try std.fmt.parseInt(u64, try nextArg(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--greedy")) {
            opts.sampling.temperature = 0;
        } else if (std.mem.eql(u8, a, "--think")) {
            llm.chat.setThinking(true);
        } else if (std.mem.eql(u8, a, "--no-think")) {
            llm.chat.setThinking(false);
        } else if (std.mem.eql(u8, a, "--reasoning-markers")) {
            const v = try nextArg(args, &i);
            const comma = std.mem.findScalar(u8, v, ',') orelse {
                try stdout.print("--reasoning-markers: expected \"<open>,<close>\", got {s}\n", .{v});
                try stdout.flush();
                return error.InvalidArgument;
            };
            if (comma == 0 or comma + 1 == v.len) {
                try stdout.print("--reasoning-markers: both markers must be non-empty\n", .{});
                try stdout.flush();
                return error.InvalidArgument;
            }
            llm.chat.reasoning_override = .{ .open = v[0..comma], .close = v[comma + 1 ..] };
        } else if (std.mem.eql(u8, a, "--reasoning-effort")) {
            const name = try nextArg(args, &i);
            llm.chat.setReasoningEffort(std.meta.stringToEnum(llm.chat.ReasoningEffort, name) orelse {
                try stdout.print("unknown --reasoning-effort: {s} (high | medium | low)\n", .{name});
                try stdout.flush();
                return error.InvalidArgument;
            });
        } else if (std.mem.eql(u8, a, "--mmap")) {
            // How checkpoint bytes are read; see safetensors.ReadMode. Shared with
            // the diffusion CLI and the GUI so one setting governs every loader.
            const name = try nextArg(args, &i);
            TensorPencil.safetensors.read_mode = TensorPencil.safetensors.parseReadMode(name) orelse {
                try stdout.print("unknown --mmap: {s} (pread | mmap | buffered)\n", .{name});
                try stdout.flush();
                return error.InvalidArgument;
            };
        } else if (std.mem.eql(u8, a, "--weight-noise")) {
            const expr = try nextArg(args, &i);
            TensorPencil.noise_curve.validate(expr) catch {
                try stdout.print("--weight-noise: not a valid curve: {s}\n", .{expr});
                try stdout.print("  a number (0.03) or an expression in t, 0 at the first layer to 1 at the LM head,\n", .{});
                try stdout.print("  e.g. 0.08*(1-t)^2 . abs sqrt exp log sin cos min max clamp pow, pi, and l/n.\n", .{});
                try stdout.flush();
                return error.InvalidArgument;
            };
            llm.session.weight_noise_curve = expr;
        } else if (std.mem.eql(u8, a, "--weight-noise-amount")) {
            llm.session.weight_noise_amount = try std.fmt.parseFloat(f32, try nextArg(args, &i));
        } else if (std.mem.eql(u8, a, "--weight-noise-seed")) {
            llm.session.weight_noise_seed = try std.fmt.parseInt(u32, try nextArg(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--canonical-template")) {
            g_canonical_template = true;
        } else if (std.mem.eql(u8, a, "--spec-k")) {
            opts.spec_k = try std.fmt.parseInt(usize, try nextArg(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--tree")) {
            opts.tree_nodes = try std.fmt.parseInt(usize, try nextArg(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--draft-model")) {
            draft_path = try nextArg(args, &i);
        } else if (std.mem.eql(u8, a, "--eagle")) {
            eagle_path = try nextArg(args, &i);
        } else if (std.mem.eql(u8, a, "--vram-budget")) {
            const gib = try std.fmt.parseFloat(f64, try nextArg(args, &i));
            vram_budget = @intFromFloat(gib * (1 << 30));
        } else if (std.mem.eql(u8, a, "--cpu-layers")) {
            const name = try nextArg(args, &i);
            cpu_split = std.meta.stringToEnum(TensorPencil.models.qwen35_cuda.CpuSplitPolicy, name) orelse {
                try stdout.print("unknown --cpu-layers policy: {s} (tail | attn)\n", .{name});
                try stdout.flush();
                return error.InvalidArgument;
            };
        } else if (std.mem.eql(u8, a, "--offload-grow")) {
            dynamic_offload = true;
        } else if (std.mem.eql(u8, a, "--llm-gemm")) {
            const name = try nextArg(args, &i);
            TensorPencil.models.dual_lin.force = std.meta.stringToEnum(TensorPencil.models.dual_lin.Force, name) orelse {
                try stdout.print("unknown --llm-gemm: {s} (auto | grouped | mmq | dequant)\n", .{name});
                try stdout.flush();
                return error.InvalidArgument;
            };
        } else if (std.mem.eql(u8, a, "--profile")) {
            profile = true;
        } else if (std.mem.eql(u8, a, "--bench")) {
            g_bench_rounds = try std.fmt.parseInt(usize, try nextArg(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--backend")) {
            const name = try nextArg(args, &i);
            backend_arg = std.meta.stringToEnum(BackendKind, name) orelse {
                try stdout.print("unknown backend: {s} (cpu | zig-cuda | cuda | vulkan)\n", .{name});
                try stdout.flush();
                return error.InvalidArgument;
            };
        } else {
            try stdout.writeAll(usage);
            try stdout.flush();
            return error.InvalidArgument;
        }
    }
    // Unnamed, the backend is the machine's: CUDA with an NVIDIA device, else Vulkan.
    const backend: BackendKind = backend_arg orelse switch (TensorPencil.pipeline.detectBackend()) {
        .cpu => .cpu,
        .vulkan => .vulkan,
        .zig_cuda => .@"zig-cuda",
        .cuda => .cuda,
    };
    const path = model_path orelse {
        try stdout.writeAll(usage);
        try stdout.flush();
        return error.MissingArgument;
    };
    // Tool declarations, if any: parsed ONCE into the process arena and read
    // from the global by every render site (one-shot and interactive alike), so
    // the two cannot disagree about what the model was told it can call. A bad
    // file is fatal here rather than a silently tool-less prompt, the failure
    // mode of "declared tools that never arrived" is a model that simply never
    // calls anything, which looks like the model's fault.
    if (tools_path) |tp| {
        const bytes = std.Io.Dir.cwd().readFileAlloc(io, tp, arena, .limited(4 * 1024 * 1024)) catch |err| {
            try stdout.print("cannot read --tools {s}: {t}\n", .{ tp, err });
            try stdout.flush();
            return error.InvalidArgument;
        };
        llm.chat_template.tools = llm.chat_template.parseTools(arena, bytes) catch |err| {
            try stdout.print("--tools {s} is not a valid tool declaration ({t}); expected a JSON array of " ++
                "{{\"name\",\"description\",\"parameters\"}} (or the OpenAI {{\"type\":\"function\",…}} wrapping)\n", .{ tp, err });
            try stdout.flush();
            return error.InvalidArgument;
        };
    }
    // LLM weights never stream: --vram-budget only sizes the CPU/GPU split
    // planners, so alone it would silently do nothing.
    if (vram_budget != 0 and cpu_split == null and !dynamic_offload) {
        try stdout.writeAll("--vram-budget needs --cpu-layers or --offload-grow (weight streaming has been removed; a model that doesn't fit offloads layers to the CPU)\n");
        try stdout.flush();
        return error.InvalidArgument;
    }

    // Container chosen by extension: .gguf or safetensors.
    var st = try ModelFile.openNamed(arena, io, path);
    defer st.deinit();

    // Default context ceiling: the model's trained context length (growth
    // commits KV rows only as the conversation fills, so a big ceiling costs
    // VRAM lazily, and stops gracefully when even layer offload can't
    // free enough). Speculative sessions allocate the whole window physically
    // up front, so without an explicit --max-context they keep the 4096
    // default. Vulkan AUTO-SIZES to what VRAM holds in its backend block below;
    // 4096 here is a transient placeholder it overrides (it must be set before
    // capacityPlan runs).
    const fixed_session = opts.spec_k > 0 or opts.tree_nodes > 0 or draft_path != null or eagle_path != null;
    opts.max_context = max_context_arg orelse
        (if (fixed_session or backend == .vulkan) 4096 else @min(trainedContext(&st), auto_context_cap));

    // --weight-noise on a checkpoint nothing will read it from is a silent no-op,
    // which for a knob whose whole purpose is measuring an effect is the worst
    // failure. Warn rather than refuse: it costs nothing to run without it, and the
    // reason is worth saying out loud.
    if (llm.session.weight_noise_curve.len != 0 and st == .gguf and
        !llm.session.weightNoiseSupported(&st.gguf))
    {
        const arch = st.gguf.getStr("general.architecture") orelse "?";
        if (!llm.session.archSupportsWeightNoise(arch))
            try stdout.print("[warn] --weight-noise is ignored: no {s} stepper publishes a per-layer sigma (k2-horizon does not)\n", .{arch})
        else
            try stdout.print("[warn] --weight-noise is ignored: this {s} checkpoint's linears are in a dtype with no noised kernels (q4_0/q4_k/q5_k/q6_k/iq4_xs are wired; q8_0/q1_0/q2_0 and the k-quant and codebook formats that decode through the dual GEMV are not)\n", .{arch});
        try stdout.flush();
    }

    // Architecture dispatch: qwen35 (hybrid DeltaNet) has its own model and
    // steppers (cpu / zig-cuda / cuda), and no speculative decoding (the
    // recurrent state cannot roll back past rejected drafts).
    if (llm.model_file.arch(&st) != null and std.mem.eql(u8, llm.model_file.arch(&st).?, "qwen35")) {
        if (draft_path != null or eagle_path != null or opts.spec_k > 0 or opts.tree_nodes > 0) {
            try stdout.writeAll("speculative decoding is not supported for qwen35 models (recurrent state cannot roll back)\n");
            try stdout.flush();
            return error.InvalidArgument;
        }
        if (image_path != null) {
            if (backend == .cpu or backend == .vulkan) {
                try stdout.writeAll("--image requires the zig-cuda or cuda backend\n");
                try stdout.flush();
                return error.InvalidArgument;
            }
            if (mmproj_path == null) {
                try stdout.writeAll("--image requires --mmproj <mmproj.gguf> (the vision tower ships separately)\n");
                try stdout.flush();
                return error.InvalidArgument;
            }
            if (prompt == null) {
                try stdout.writeAll("--image requires --prompt (one-shot); in interactive chat, attach images with @path.png mentions instead\n");
                try stdout.flush();
                return error.InvalidArgument;
            }
        }
        return runQwen35(arena, gpa, io, &st, backend, vram_budget, cpu_split, dynamic_offload, image_path, mmproj_path, prompt, system, opts, profile, debug_batch, stdout);
    }

    if (st == .gguf and st.gguf.getStr("general.architecture") != null and
        std.mem.eql(u8, st.gguf.getStr("general.architecture").?, "k2-horizon"))
    {
        if (draft_path != null or eagle_path != null or opts.spec_k > 0 or opts.tree_nodes > 0) {
            try stdout.writeAll("speculative decoding is not supported for K2 Horizon yet\n");
            try stdout.flush();
            return error.InvalidArgument;
        }
        if (image_path != null or mmproj_path != null) {
            try stdout.writeAll("K2 Horizon is text-only\n");
            try stdout.flush();
            return error.InvalidArgument;
        }
        if (cpu_split != null or dynamic_offload) {
            try stdout.writeAll("K2 Horizon streams routed experts; --cpu-layers / --offload-grow is not used\n");
            try stdout.flush();
            return error.InvalidArgument;
        }
        return runK2Horizon(arena, gpa, io, &st.gguf, backend, prompt, system, opts, profile, stdout);
    }

    // Gemma 3 (sandwich norms, dual local/global RoPE): its own CPU model.
    if (st == .gguf and st.gguf.getStr("general.architecture") != null and
        std.mem.eql(u8, st.gguf.getStr("general.architecture").?, "gemma3"))
    {
        if (draft_path != null or eagle_path != null or opts.spec_k > 0 or opts.tree_nodes > 0) {
            try stdout.writeAll("speculative decoding is not supported for gemma3 models yet\n");
            try stdout.flush();
            return error.InvalidArgument;
        }
        if (cpu_split != null or dynamic_offload) {
            try stdout.writeAll("--cpu-layers / --offload-grow is only supported for qwen35 models\n");
            try stdout.flush();
            return error.InvalidArgument;
        }
        return runGemma3(arena, gpa, io, &st.gguf, backend, image_path, mmproj_path, prompt, system, opts, profile, stdout);
    }

    // Muse Glimmer: Gemma 2 derivative sharing the dense decoder stack.
    if (st == .gguf and st.gguf.getStr("general.architecture") != null and
        std.mem.eql(u8, st.gguf.getStr("general.architecture").?, "muse-glimmer"))
    {
        if (draft_path != null or eagle_path != null or opts.spec_k > 0 or opts.tree_nodes > 0) {
            try stdout.writeAll("speculative decoding is not supported for muse-glimmer models yet\n");
            try stdout.flush();
            return error.InvalidArgument;
        }
        if (cpu_split != null or dynamic_offload) {
            try stdout.writeAll("--cpu-layers / --offload-grow is only supported for qwen35 models\n");
            try stdout.flush();
            return error.InvalidArgument;
        }
        return runMuseGlimmer(arena, gpa, io, &st.gguf, backend, image_path, mmproj_path, prompt, system, opts, profile, stdout);
    }

    // Gemma 4 (per-layer local/global attention geometry, V-norm, out_scale,
    // proportional RoPE): text-only CPU model for now (GPU + vision are
    // follow-ups).
    if (st == .gguf and st.gguf.getStr("general.architecture") != null and
        std.mem.eql(u8, st.gguf.getStr("general.architecture").?, "gemma4"))
    {
        if (draft_path != null or eagle_path != null or opts.spec_k > 0 or opts.tree_nodes > 0) {
            try stdout.writeAll("speculative decoding is not supported for gemma4 models yet\n");
            try stdout.flush();
            return error.InvalidArgument;
        }
        if (cpu_split != null or dynamic_offload) {
            try stdout.writeAll("--cpu-layers / --offload-grow is only supported for qwen35 models\n");
            try stdout.flush();
            return error.InvalidArgument;
        }
        return runGemma4(arena, gpa, io, &st.gguf, backend, image_path, mmproj_path, vision_budget, prompt, system, opts, profile, stdout);
    }

    if ((cpu_split != null or dynamic_offload) and backend != .@"zig-cuda" and backend != .cuda) {
        try stdout.writeAll("--cpu-layers / --offload-grow (hybrid CPU/GPU split) needs a CUDA backend\n");
        try stdout.flush();
        return error.InvalidArgument;
    }
    if ((cpu_split != null or dynamic_offload) and (eagle_path != null or opts.tree_nodes > 0)) {
        try stdout.writeAll("--cpu-layers / --offload-grow cannot combine with --eagle / --tree (device-only fixed-capacity layouts)\n");
        try stdout.flush();
        return error.InvalidArgument;
    }

    if (image_path != null) {
        try stdout.writeAll("--image is only supported for qwen35 (Qwen3.5/3.6) GGUF models\n");
        try stdout.flush();
        return error.InvalidArgument;
    }

    return runQwen3(arena, gpa, io, &st, backend, vram_budget, cpu_split, dynamic_offload, draft_path, eagle_path, max_context_arg, prompt, system, opts, profile, stdout);
}

/// One-shot / chat session for a Qwen3 model (the Krea 2 text-encoder stack /
/// the tp-llm target): cpu / zig-cuda / cuda / vulkan, plus speculative decoding
/// (n-gram --spec-k, a --draft-model, or an --eagle head with optional --tree).
fn runQwen3(
    arena: std.mem.Allocator,
    gpa: std.mem.Allocator,
    io: Io,
    st: *ModelFile,
    backend: BackendKind,
    vram_budget: u64,
    cpu_split: ?TensorPencil.models.qwen35_cuda.CpuSplitPolicy,
    dynamic_offload: bool,
    draft_path: ?[]const u8,
    eagle_path: ?[]const u8,
    max_context_arg: ?usize,
    prompt: ?[]const u8,
    system: ?[]const u8,
    opts_in: llm.engine.Options,
    profile: bool,
    stdout: *Io.Writer,
) !void {
    var opts = opts_in;
    var lm = try qwen3.CausalLM.load(arena, st.store());
    defer lm.deinit();
    // Tokenizer: a GGUF checkpoint carries its own vocab (which may differ from
    // the embedded Qwen3 one, e.g. Qwen3.6's 248k tokens); fall back to the
    // embedded tokenizer when the file has none (ComfyUI-style conversions strip it).
    var tok = switch (st.*) {
        .gguf => |*g| TensorPencil.tokenizer.Tokenizer.initFromGguf(arena, g) catch |err| switch (err) {
            error.MissingTokenizer => try TensorPencil.tokenizer.Tokenizer.init(arena),
            else => return err,
        },
        .safetensors, .sharded, .pth => try TensorPencil.tokenizer.Tokenizer.init(arena),
    };
    defer tok.deinit();
    llm.chat.applyTokenizer(&tok);
    setupFileChatTemplate(arena, st, &tok, system, null);

    // Draft model for speculative decoding (same tokenizer family; its own KV
    // cache and stepper). Implies spec decoding. The mapped checkpoint must
    // outlive the session, weights are views into it.
    var draft_st: ?ModelFile = null;
    defer if (draft_st) |*s| s.deinit();
    var draft_lm: ?qwen3.CausalLM = null;
    defer if (draft_lm) |*d| d.deinit();
    if (draft_path) |dp| {
        if (backend == .vulkan) {
            try stdout.writeAll("--draft-model is not supported on the vulkan backend yet (use --spec-k for n-gram drafting)\n");
            try stdout.flush();
            return error.InvalidArgument;
        }
        draft_st = try ModelFile.openNamed(arena, io, dp);
        draft_lm = try qwen3.CausalLM.load(arena, draft_st.?.store());
        if (opts.spec_k == 0) opts.spec_k = 4;
    }
    // EAGLE-3 head (reads the target's tapped hidden states; CUDA only).
    var eagle_st: ?TensorPencil.SafeTensors = null;
    defer if (eagle_st) |*s| s.deinit();
    if (eagle_path) |ep| {
        if (backend != .@"zig-cuda" and backend != .cuda) {
            try stdout.writeAll("--eagle requires the zig-cuda or cuda backend\n");
            try stdout.flush();
            return error.InvalidArgument;
        }
        if (draft_path != null) {
            try stdout.writeAll("--eagle and --draft-model are mutually exclusive\n");
            try stdout.flush();
            return error.InvalidArgument;
        }
        eagle_st = try TensorPencil.SafeTensors.open(arena, io, ep);
        if (opts.spec_k == 0) opts.spec_k = 4;
    }
    // Tree drafting (v1): EAGLE head trees, greedy only.
    if (opts.tree_nodes > 0) {
        if (eagle_path == null) {
            try stdout.writeAll("--tree requires --eagle (tree drafting needs a proposeTree drafter)\n");
            try stdout.flush();
            return error.InvalidArgument;
        }
        if (opts.sampling.temperature != 0) {
            try stdout.writeAll("--tree requires --greedy (v1 trees are greedy-only)\n");
            try stdout.flush();
            return error.InvalidArgument;
        }
    }
    var spec_stats: llm.spec.Stats = .{};
    if (opts.spec_k > 0 or opts.tree_nodes > 0) opts.spec_stats = &spec_stats;

    // With --prompt: one-shot. Without: interactive chat (one user turn per
    // line; the KV cache carries the whole conversation across turns).
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(gpa);
    // One-shot `--prompt` renders through the embedded template when present
    // (correct `[INST]` for Mistral/llama; identical to a chat first turn).
    // Interactive (prompt == null) with a template leaves `ids` empty here,
    // `renderDrivenChat` re-renders the whole transcript and takes the system
    // from `chat_template.system_prompt`; only the no-template hand-glue
    // interactive fallback needs the system primed into `ids` up front.
    if (prompt) |p| {
        try appendOneShotPrompt(&tok, gpa, io, system, p, &ids);
    } else if (llm.chat_template.active == null) {
        try llm.chat.appendSystem(&tok, gpa, system, &ids);
    }

    // Bring the Vulkan device up now and size the window to what VRAM can hold
    // (the qwen3 cache grows into it; qwen35 and gemma3 reserve it whole) before
    // the banner and capacityPlan below read opts.max_context (an explicit
    // --max-context always wins). CUDA defaults to the trained length. The
    // context is reused by session.run's vulkan arm.
    var vk_ctx: ?*TensorPencil.gpu.Context = null;
    defer if (vk_ctx) |c| c.deinit();
    if (backend == .vulkan) {
        const ctx = try TensorPencil.gpu.Context.init(arena, io);
        vk_ctx = ctx;
        if (max_context_arg == null) {
            const free = ctx.liveVram();
            const weight_est: u64 = if (st.store().mapping()) |m| m.len else 0;
            const per_tok = TensorPencil.models.qwen3_gpu.VulkanLM.kvWindowBytes(lm.cfg, 1, opts.kv_dtype);
            const avail = free -| weight_est -| (2 << 30); // activations + freqs + margin
            const trained = @min(trainedContext(st), auto_context_cap);
            opts.max_context = std.math.clamp(avail / per_tok, 4096, trained);
        }
    }

    try stdout.print("[{s} backend, {d} prompt tokens, ctx window {d}, max {d} new/turn, temp {d:.2}, seed {d}]\n", .{
        @tagName(backend), ids.items.len, opts.max_context, opts.max_new_tokens, opts.sampling.temperature, opts.seed,
    });
    if (prompt == null) try stdout.writeAll("[interactive chat: Enter sends, Shift- or Alt-Enter adds a line, /exit or Ctrl-D quits]\n");
    try stdout.writeAll("\n");
    try stdout.flush();

    // One-shot caps the window at the request; a chat session gets the whole
    // --max-context window. Speculative runs stay fixed-capacity (the tree
    // batch region and EAGLE tap buffers stride by capacity).
    const cap = try capacityPlan(opts, prompt, ids.items.len, opts.spec_k > 0 or opts.tree_nodes > 0 or draft_path != null or eagle_path != null);
    const prompt_len = if (prompt == null) @min(512, cap.max) else ids.items.len;

    const t_init = Io.Clock.real.now(io).nanoseconds;
    // Dense CUDA bring-up: every weight pins resident on first touch (LLM
    // weights never stream); a CPU split migrates whole layers instead
    // (evictWeightBytes refunds their pin claims).
    const be_cuda = try llm.session.bringUpCuda(arena, backend, profile);
    defer if (be_cuda) |b| b.deinit();
    // Read weight bytes from the checkpoint FILE rather than faulting the
    // mapping; no-op unless read_mode is .pread (see session.useFileReads).
    if (be_cuda) |be| be.ctx.addWeightReader(llm.session.containerReader(st));

    const dev: llm.session.Devices = .{ .cu_be = be_cuda, .vk_ctx = vk_ctx };
    const driver: Qwen3Driver = .{
        .be_cuda = be_cuda,
        .draft_lm = if (draft_lm) |*d| d else null,
        .eagle_st = if (eagle_st) |*e| e else null,
        .target_lm = &lm,
        .cap = cap,
        .prompt_len = prompt_len,
        .vram_budget = vram_budget,
        .cpu_split = cpu_split,
        .dynamic_offload = dynamic_offload,
        .tok = &tok,
        .io = io,
        .gpa = gpa,
        .ids = &ids,
        .opts = opts,
        .stdout = stdout,
        .prompt = prompt,
    };
    const res = try llm.session.run(Qwen3Spec, dev, backend, &lm, prompt_len, llm.session.no_prefill, driver, io, gpa, cap, stdout);
    if (profile) if (be_cuda) |b| {
        try stdout.print("\n\nprofile (device, sync-per-op):\n", .{});
        try llm.session.printCudaProfile(stdout, b);
    };

    const setup_s = @as(f64, @floatFromInt(res.t0 - t_init)) / 1e9;
    const elapsed_s = @as(f64, @floatFromInt(Io.Clock.real.now(io).nanoseconds - res.t0)) / 1e9;
    try llm.session.printSummary(stdout, prompt != null, res.n, setup_s, elapsed_s, res.stats, res.timing);
    if (opts.spec_k > 0 or opts.tree_nodes > 0) {
        const pct = if (spec_stats.drafted > 0)
            100.0 * @as(f64, @floatFromInt(spec_stats.accepted)) / @as(f64, @floatFromInt(spec_stats.drafted))
        else
            0.0;
        try stdout.print("[spec: {d}/{d} drafts accepted ({d:.0}%), {d} verify forwards for {d} tokens]\n", .{
            spec_stats.accepted, spec_stats.drafted, pct, spec_stats.forwards, res.n,
        });
    }
    try stdout.flush();
}

/// Session-lifetime vision context for @image mentions in interactive
/// turns (qwen35 on the CUDA backends).
/// The session's vision tower + backend for interactive @image mentions,
/// one variant per architecture (Qwen3-VL's ViT vs Gemma 3's SigLIP tower).
const ImageChat = union(enum) {
    qwen35: struct { vit: *const TensorPencil.models.vit35.Vit, be: *TensorPencil.gpu.cuda.Backend },
    gemma3: struct { vit: *const TensorPencil.models.gemma_vit.Vit, be: *TensorPencil.gpu.cuda.Backend, io: Io },
    // gemma4's two projector types: the shallow "uv" embedder or the full
    // "gemma4v" SigLIP tower (exactly one is set). Both yield {embeds,grid}.
    gemma4: struct {
        uv: ?*const TensorPencil.models.gemma4_vit.Vit,
        v: ?*const TensorPencil.models.gemma4v_vit.Vit,
        be: *TensorPencil.gpu.cuda.Backend,
        io: Io,
    },
    muse_glimmer: struct { vit: *const TensorPencil.models.muse_glimmer_vit.Vit, be: *TensorPencil.gpu.cuda.Backend },
};

/// Build and prefill an interactive turn containing @image mentions:
/// encode each mentioned PNG on the session ViT, append the interleaved
/// user turn + assistant open, then prefill everything through the last
/// image (text via prefill, image rows via prefillImage) so the engine's
/// cached()-based prefill takes over from the tail. Returns false, with
/// a message, and ids untouched or rolled back, when images are
/// unavailable, a file fails to decode, or the turn doesn't fit the
/// remaining context.
fn imageTurn(
    model: anytype,
    img_chat: ?ImageChat,
    tok: *const TensorPencil.tokenizer.Tokenizer,
    gpa: std.mem.Allocator,
    parts: []const llm.chat.Part,
    ids: *std.ArrayList(u32),
    stdout: *Io.Writer,
) !bool {
    const M = switch (@typeInfo(@TypeOf(model))) {
        .pointer => |p| p.child,
        else => @TypeOf(model),
    };
    if (comptime !@hasDecl(M, "prefillImage")) {
        try stdout.writeAll("[@image mentions need the zig-cuda or cuda backend]\n");
        return false;
    } else {
        const ic = img_chat orelse {
            try stdout.writeAll("[@image mentions need --mmproj <mmproj.gguf> and the zig-cuda or cuda backend]\n");
            return false;
        };

        // Encoded image (embeds owned by gpa), arch-independent so both
        // vision towers feed the same prefill loop.
        const Img = struct { embeds: []f32, grid_w: usize, grid_h: usize };
        var imgs: std.ArrayList(Img) = .empty;
        defer {
            for (imgs.items) |im| gpa.free(im.embeds);
            imgs.deinit(gpa);
        }
        var segs: std.ArrayList(llm.chat.Segment) = .empty;
        defer segs.deinit(gpa);
        for (parts) |p| switch (p) {
            .text => |t| try segs.append(gpa, .{ .text = t }),
            .image => |path| {
                const dec = vips.loadRgb(gpa, path) catch |err| {
                    try stdout.print("[can't load {s}: {t}]\n", .{ path, err });
                    return false;
                };
                defer gpa.free(dec.pixels);
                const im: Img = switch (ic) {
                    .qwen35 => |q| blk: {
                        const e = try TensorPencil.models.vit35_cuda.encode(q.vit, q.be, gpa, dec.pixels, dec.width, dec.height);
                        break :blk .{ .embeds = e.embeds, .grid_w = e.grid_w, .grid_h = e.grid_h };
                    },
                    .gemma3 => |g| blk: {
                        const e = try TensorPencil.models.gemma_vit_cuda.encode(g.vit, g.be, g.io, gpa, dec.pixels, dec.width, dec.height);
                        break :blk .{ .embeds = e.embeds, .grid_w = e.grid_w, .grid_h = e.grid_h };
                    },
                    // gemma4 vision runs through the render-driven path
                    // (encodeMention); this legacy glue loop only handles the
                    // non-template archs, so the arm is here for exhaustiveness.
                    .gemma4 => |g4| blk: {
                        if (g4.uv) |uv| {
                            const e = try TensorPencil.models.gemma4_vit_cuda.encode(uv, g4.be, g4.io, gpa, dec.pixels, dec.width, dec.height);
                            break :blk .{ .embeds = e.embeds, .grid_w = e.grid_w, .grid_h = e.grid_h };
                        }
                        const e = try TensorPencil.models.gemma4v_vit_cuda.encode(g4.v.?, g4.be, g4.io, gpa, dec.pixels, dec.width, dec.height);
                        break :blk .{ .embeds = e.embeds, .grid_w = e.grid_w, .grid_h = e.grid_h };
                    },
                    .muse_glimmer => |m| blk: {
                        const e = try TensorPencil.models.muse_glimmer_vit_cuda.encode(m.vit, m.be, gpa, dec.pixels, dec.width, dec.height);
                        break :blk .{ .embeds = e.embeds, .grid_w = e.grid_w, .grid_h = e.grid_h };
                    },
                };
                try imgs.append(gpa, im);
                try segs.append(gpa, .{ .image = .{ .grid_w = im.grid_w, .grid_h = im.grid_h } });
                try stdout.print("[{s}: {d}x{d} -> {d} rows]\n", .{ path, dec.width, dec.height, im.grid_w * im.grid_h });
                try stdout.flush();
            },
        };

        // Append + interleave via the shared helper (same core the GUI worker
        // uses). On a context-full growth failure, roll the turn's tokens back
        // and bail gracefully instead of erroring the session.
        const ids_before = ids.items.len;
        llm.session.prefillImageTurn(model, tok, gpa, ids, segs.items, imgs.items) catch |err| {
            if (err == error.ContextFull) {
                try stdout.print("[turn needs {d} rows, only {d} left in context]\n", .{ ids.items.len - model.cached(), model.remaining() });
                ids.shrinkRetainingCapacity(ids_before);
                return false;
            }
            return err;
        };
        return true;
    }
}

/// Read one interactive message with the raw-mode editor (Shift/Alt-Enter
/// insert newlines, bracketed paste keeps pasted newlines literal). The
/// tty is raw and the terminal modes are enabled only inside this call,
/// generation runs with the terminal cooked again, so Ctrl-C still kills
/// a running reply. Returns null at end of session (Ctrl-D, closed stdin).
fn readEditorMessage(ed: *llm.repl.Editor, fd: std.posix.fd_t, stdin: *Io.Reader, gpa: std.mem.Allocator, stdout: *Io.Writer) !?[]const u8 {
    var raw = try TensorPencil.rawtty.RawTty.enter(fd);
    defer raw.leave();
    try stdout.writeAll(llm.repl.enter_seq);
    try stdout.flush();
    defer {
        stdout.writeAll(llm.repl.leave_seq) catch {};
        stdout.flush() catch {};
    }
    ed.reset();
    while (true) {
        const b = stdin.takeByte() catch |err| switch (err) {
            error.EndOfStream => return null,
            else => |e| return e,
        };
        switch (try ed.feed(gpa, b, stdout)) {
            .none => try stdout.flush(),
            .cancel => {
                try stdout.writeAll("> ");
                try stdout.flush();
            },
            .submit => return ed.message(),
            .eof => return null,
        }
    }
}

// --- render-driven multi-turn (jinja chat_template) -------------------------
// The model's own embedded template is the single source of truth for the
// prompt (strips prior-turn thoughts, handles the system/`<|think|>` cue, BOS,
// etc.). We keep a transcript of {role, raw content} and, each turn, render the
// FULL transcript to a token sequence, reconcile it with the committed KV
// (rewind to the longest common prefix, which for a stripped thought lands
// exactly on the previous turn's boundary), and generate. Text-only CUDA path
// only (gated in runSession); image/spec/no-template sessions keep the glue.

const Boundary = struct { q: usize, snap: []u8 };

/// Load the model's embedded chat_template (if any) into the process globals so
/// `renderDrivenChat` uses it; `arena` must outlive the session (weights/tok
/// arena). No-op-safe: a model without a template leaves `active` null and the
/// hand glue runs. `bos` is the decoded BOS string the template emits.
fn setupChatTemplate(arena: std.mem.Allocator, g: *const TensorPencil.Gguf, tok: *const TensorPencil.tokenizer.Tokenizer, system: ?[]const u8) void {
    setupChatTemplateWith(arena, llm.chat_template.ChatTemplate.fromGguf(arena, g) catch null, tok, system);
}

/// `setupChatTemplate` for either container: the file's own template, or the
/// embedded one for a safetensors model's family. `override_src` (when non-null)
/// replaces it, used by the `--canonical-template` override.
fn setupFileChatTemplate(arena: std.mem.Allocator, file: *const ModelFile, tok: *const TensorPencil.tokenizer.Tokenizer, system: ?[]const u8, override_src: ?[]const u8) void {
    const ct = if (override_src) |src|
        (llm.chat_template.ChatTemplate.fromSource(arena, src) catch null)
    else
        (llm.model_file.template(arena, file) catch null);
    setupChatTemplateWith(arena, ct, tok, system);
}

fn setupChatTemplateWith(arena: std.mem.Allocator, ct: ?llm.chat_template.ChatTemplate, tok: *const TensorPencil.tokenizer.Tokenizer, system: ?[]const u8) void {
    llm.chat_template.active = ct;
    // What the model's own template says its thought markers are, which outranks the
    // per-family guess (see `chat.reasoning`).
    llm.chat.observeReasoning(arena, if (llm.chat_template.active) |*t| t else null);
    llm.chat_template.system_prompt = system;
    llm.chat_template.bos = if (tok.bos) |b| (tok.decodeAlloc(arena, &.{b}) catch "") else "";
    llm.chat_template.eos = if (tok.eos) |e| (tok.decodeAlloc(arena, &.{e}) catch "") else "";
}

/// Build the initial `--prompt` one-shot token ids. When the model shipped an
/// embedded chat_template, render `[system,] user` through it, the SAME source
/// of truth the interactive `renderDrivenChat` uses, so a one-shot and a chat
/// first turn are byte-identical (and Mistral/llama models get their real
/// `[INST]` format instead of the ChatML hand glue). Falls back to the
/// per-family hand glue when there is no template.
fn appendOneShotPrompt(
    tok: *const TensorPencil.tokenizer.Tokenizer,
    gpa: std.mem.Allocator,
    io: Io,
    system: ?[]const u8,
    prompt: []const u8,
    ids: *std.ArrayList(u32),
) !void {
    if (llm.chat_template.active) |*ct| {
        var msgs: std.ArrayList(llm.chat_template.Message) = .empty;
        defer msgs.deinit(gpa);
        if (system) |s| try msgs.append(gpa, .{ .role = .system, .content = s });
        try msgs.append(gpa, .{ .role = .user, .content = prompt });
        const date = try llm.chat_template.currentDate(gpa, io);
        defer gpa.free(date);
        try ct.renderIds(tok, gpa, .{
            .messages = msgs.items,
            .bos_token = llm.chat_template.bos,
            .eos_token = llm.chat_template.eos,
            .enable_thinking = llm.chat.enable_thinking,
            .reasoning_effort = llm.chat.templateReasoningEffort(),
            .current_date = date,
            .add_generation_prompt = true,
            .tools = llm.chat_template.tools,
        }, ids);
        try llm.chat.appendGenerationSuffixFor(tok, gpa, llm.chat.enable_thinking, ids);
    } else {
        try llm.chat.appendSystem(tok, gpa, system, ids);
        try llm.chat.appendUser(tok, gpa, prompt, ids);
        try llm.chat.openAssistant(tok, gpa, ids);
    }
}

fn childType(comptime T: type) type {
    return switch (@typeInfo(T)) {
        .pointer => |p| p.child,
        else => T,
    };
}

/// Longest common prefix length of two id sequences.
fn lcpLen(a: []const u32, b: []const u32) usize {
    const n = @min(a.len, b.len);
    var i: usize = 0;
    while (i < n and a[i] == b[i]) i += 1;
    return i;
}

/// Rewind the committed KV to `d` tokens, returning the length actually left
/// committed (≤ d). `truncate` (append-only attention) rewinds to any d;
/// otherwise a boundary checkpoint covering d is restored (SWA/recurrent);
/// failing both, the context is reset to 0 and the caller reprefills whole.
fn rewindTo(model: anytype, gpa: std.mem.Allocator, d: usize, boundary: *?Boundary) !usize {
    const M = childType(@TypeOf(model));
    if (model.cached() == d) return d;
    if (comptime @hasDecl(M, "truncate")) {
        model.truncate(d);
        return d;
    }
    if (boundary.*) |b| {
        if (b.q <= d and comptime @hasDecl(M, "restoreCheckpoint")) {
            try model.restoreCheckpoint(b.snap, b.q);
            return b.q;
        }
    }
    try model.resetCache();
    if (boundary.*) |b| {
        gpa.free(b.snap);
        boundary.* = null;
    }
    return 0;
}

/// Snapshot the current committed position as the turn boundary (so the NEXT
/// turn can rewind here in O(answer) on SWA/recurrent archs). No-op / free for
/// append-only archs (checkpointBytes == 0), which rewind via `truncate`.
fn updateBoundary(model: anytype, gpa: std.mem.Allocator, boundary: *?Boundary) void {
    const M = childType(@TypeOf(model));
    if (comptime !@hasDecl(M, "checkpoint")) return;
    if (boundary.*) |b| gpa.free(b.snap);
    boundary.* = null;
    const snap = gpa.alloc(u8, model.checkpointBytes()) catch return;
    model.checkpoint(snap) catch {
        gpa.free(snap);
        return;
    };
    boundary.* = .{ .q = model.cached(), .snap = snap };
}

/// Interactive multi-turn chat driven by the embedded chat_template. Returns
/// total tokens generated. Assumes `chat_template.active != null`.
/// Guard `--mmproj`: the vision-tower slot must be a CLIP projector
/// (mmproj-*.gguf), not an LLM. A wrong pick otherwise dies deep in the tower
/// loader with a cryptic `UnknownModelConfig`; surface it clearly here.
fn requireVisionTower(mmg: *const TensorPencil.Gguf, path: []const u8, stdout: *Io.Writer) !void {
    if (mmg.isVisionProjector()) return;
    try stdout.print("[--mmproj '{s}' is not a CLIP vision tower — its architecture is '{s}'. Pass an mmproj-*.gguf vision tower, not an LLM model.]\n", .{ path, mmg.getStr("general.architecture") orelse "?" });
    try stdout.flush();
    return error.MmprojNotVisionTower;
}

/// Arch-independent encoded image (embeds gpa-owned), matching `imageTurn`.
const RenderImg = struct { embeds: []f32, grid_w: usize, grid_h: usize };

/// Encode one @-mentioned image on the session's vision tower. Returns null
/// (with a message) if the file can't be decoded.
fn encodeMention(ic: ImageChat, gpa: std.mem.Allocator, path: []const u8, stdout: *Io.Writer) !?RenderImg {
    const dec = vips.loadRgb(gpa, path) catch |err| {
        try stdout.print("[can't load {s}: {t}]\n", .{ path, err });
        return null;
    };
    defer gpa.free(dec.pixels);
    const im: RenderImg = switch (ic) {
        .qwen35 => |q| blk: {
            const e = try TensorPencil.models.vit35_cuda.encode(q.vit, q.be, gpa, dec.pixels, dec.width, dec.height);
            break :blk .{ .embeds = e.embeds, .grid_w = e.grid_w, .grid_h = e.grid_h };
        },
        .gemma3 => |g| blk: {
            const e = try TensorPencil.models.gemma_vit_cuda.encode(g.vit, g.be, g.io, gpa, dec.pixels, dec.width, dec.height);
            break :blk .{ .embeds = e.embeds, .grid_w = e.grid_w, .grid_h = e.grid_h };
        },
        .gemma4 => |g4| blk: {
            if (g4.uv) |uv| {
                const e = try TensorPencil.models.gemma4_vit_cuda.encode(uv, g4.be, g4.io, gpa, dec.pixels, dec.width, dec.height);
                break :blk .{ .embeds = e.embeds, .grid_w = e.grid_w, .grid_h = e.grid_h };
            }
            const e = try TensorPencil.models.gemma4v_vit_cuda.encode(g4.v.?, g4.be, g4.io, gpa, dec.pixels, dec.width, dec.height);
            break :blk .{ .embeds = e.embeds, .grid_w = e.grid_w, .grid_h = e.grid_h };
        },
        .muse_glimmer => |m| blk: {
            const e = try TensorPencil.models.muse_glimmer_vit_cuda.encode(m.vit, m.be, gpa, dec.pixels, dec.width, dec.height);
            break :blk .{ .embeds = e.embeds, .grid_w = e.grid_w, .grid_h = e.grid_h };
        },
    };
    try stdout.print("[{s}: {d}x{d} -> {d} rows]\n", .{ path, dec.width, dec.height, im.grid_w * im.grid_h });
    try stdout.flush();
    return im;
}

/// The family's image-placeholder expansion, or null if the vocab lacks the
/// markers (text-only). Keyed off the active chat family.
fn imageExpandFor(tok: *const TensorPencil.tokenizer.Tokenizer) ?llm.chat_template.ImageExpand {
    return switch (llm.chat.family) {
        .chatml => llm.chat_template.ImageExpand.chatml(tok),
        .k2_horizon => null,
        .gemma => llm.chat_template.ImageExpand.gemma3(tok),
        .gemma4 => llm.chat_template.ImageExpand.gemma4(tok),
        .muse_glimmer => llm.chat_template.ImageExpand.muse(tok),
    };
}

/// Prefill `ids[from..to)`, splicing each current-turn image's ViT embeddings
/// in at its recorded row (via `prefillImage`) instead of the pad tokens. Rows
/// not in `cur_rows` (past-turn images, only reachable after a full context
/// reset) prefill as their plain pad tokens, degraded but safe.
fn prefillTail(model: anytype, gpa: std.mem.Allocator, ids: []const u32, from: usize, to: usize, cur_rows: []const usize, cur_imgs: []const RenderImg) !void {
    _ = gpa;
    var cur = from;
    for (cur_rows, cur_imgs) |row, im| {
        if (row < from or row >= to) continue;
        if (row > cur) try model.prefill(ids[cur..row]);
        try model.prefillImage(im.embeds, im.grid_w, im.grid_h);
        cur = row + im.grid_w * im.grid_h;
    }
    if (to > cur) try model.prefill(ids[cur..to]);
}

/// Print the tool calls a finished reply contains, so a human can see what the
/// model asked for and answer it with `/tool`. Purely a report: nothing is
/// executed, and the assistant turn is replayed as the RAW text it generated
/// (which already carries the call in the model's own trained format), so this
/// cannot alter the next prompt.
///
/// Scans the ANSWER only. A reasoning model routinely writes a call out while
/// deciding whether to make it; printing those would have a user answering a
/// call that was never made.
fn reportToolCalls(
    gpa: std.mem.Allocator,
    reply: []const u8,
    primed: bool,
    tool_role_ok: bool,
    stdout: *Io.Writer,
) !void {
    const answer = llm.tool_call.answerText(reply, llm.chat.reasoning(), primed);
    if (!llm.tool_call.hasBlock(answer)) return;

    var calls: std.ArrayList(llm.tool_call.Call) = .empty;
    defer {
        for (calls.items) |*c| c.deinit(gpa);
        calls.deinit(gpa);
    }
    var bad: usize = 0;
    llm.tool_call.parseAll(gpa, answer, &calls, &bad) catch return;
    for (calls.items) |c| try stdout.print("\n[tool call] {s}({s})", .{ c.name, c.arguments_json });
    if (bad > 0) try stdout.print("\n[{d} malformed tool call(s) in this reply]", .{bad});
    if (calls.items.len > 0 and tool_role_ok)
        try stdout.writeAll("\n[answer with: /tool <result>]");
    try stdout.writeAll("\n");
    try stdout.flush();
}

/// Parse a Muse tool-recipient body into the transcript's `ToolCall` list.
fn parseMuseToolCalls(gpa: std.mem.Allocator, body: []const u8) !?[]llm.chat_template.ToolCall {
    var calls: std.ArrayList(llm.tool_call.Call) = .empty;
    var bad: usize = 0;
    llm.tool_call.parseAll(gpa, body, &calls, &bad) catch |err| {
        for (calls.items) |*c| c.deinit(gpa);
        calls.deinit(gpa);
        return err;
    };
    if (calls.items.len == 0) {
        calls.deinit(gpa);
        return null;
    }
    const arr = gpa.alloc(llm.chat_template.ToolCall, calls.items.len) catch |err| {
        for (calls.items) |*c| c.deinit(gpa);
        calls.deinit(gpa);
        return err;
    };
    for (calls.items, 0..) |c, i| arr[i] = .{ .name = c.name, .arguments_json = c.arguments_json };
    calls.deinit(gpa); // fields moved into arr
    return arr;
}

/// Turn a raw Muse Glimmer assistant generation into a structured template
/// message: strip the recipient envelopes, keep reasoning apart from answer and
/// hand any `<atem:function_calls>` back as `tool_calls` so the next render
/// reproduces the trained transcript instead of escaping protocol markup.
fn museAssistantMessage(gpa: std.mem.Allocator, reply: []const u8) !llm.chat_template.Message {
    const m = llm.tool_call.splitMuse(reply);
    const content = try gpa.dupe(u8, m.answer);
    errdefer gpa.free(content);
    var reasoning: ?[]const u8 = null;
    if (m.think) |t| {
        reasoning = try gpa.dupe(u8, t);
        errdefer if (reasoning) |r| if (r.len > 0) gpa.free(r);
    }
    var tool_calls: ?[]llm.chat_template.ToolCall = null;
    if (m.tool) |tb| {
        tool_calls = try parseMuseToolCalls(gpa, tb);
        errdefer if (tool_calls) |cs| {
            for (cs) |c| {
                if (c.name.len > 0) gpa.free(c.name);
                if (c.arguments_json.len > 0) gpa.free(c.arguments_json);
            }
            gpa.free(cs);
        };
    }
    return .{
        .role = .assistant,
        .content = content,
        .reasoning_content = reasoning,
        .tool_calls = tool_calls,
    };
}

fn lastAssistantToolName(transcript: []const llm.chat_template.Message) ?[]const u8 {
    var i = transcript.len;
    while (i > 0) {
        i -= 1;
        if (transcript[i].role != .assistant) continue;
        if (transcript[i].tool_calls) |calls| if (calls.len > 0) return calls[calls.len - 1].name;
    }
    return null;
}

fn renderDrivenChat(
    model: anytype,
    tok: *const TensorPencil.tokenizer.Tokenizer,
    io: Io,
    gpa: std.mem.Allocator,
    opts: llm.engine.Options,
    stdout: *Io.Writer,
    img_chat: ?ImageChat,
    /// Accumulates each turn's prefill/decode split (see engine.Timing).
    timing: *llm.engine.Timing,
) !usize {
    const M = childType(@TypeOf(model));
    const ct = &llm.chat_template.active.?;
    const bos = llm.chat_template.bos;
    const eos = llm.chat_template.eos;
    const img_ok = comptime @hasDecl(M, "prefillImage");
    const exp: ?llm.chat_template.ImageExpand = if (img_ok and img_chat != null) imageExpandFor(tok) else null;
    const current_date = try llm.chat_template.currentDate(gpa, io);
    defer gpa.free(current_date);

    // Tool capability is MEASURED off the loaded template, never inferred from
    // the architecture (see chat_template.supportsTools): a finetune that strips
    // its tool branch would otherwise be handed a declaration that silently
    // vanishes, and the model would look like it just refuses to call anything.
    const tool_role_ok = ct.supportsToolRole(gpa);
    if (llm.chat_template.tools) |decls| {
        if (ct.supportsTools(gpa)) {
            try stdout.print("[{d} tool(s) declared; the reply's calls are parsed back out, answer one with /tool <result>]\n", .{decls.len});
        } else {
            try stdout.writeAll("[warning: this model's chat template renders no tool declarations — --tools has no effect on it]\n");
        }
        try stdout.flush();
    }

    var transcript: std.ArrayList(llm.chat_template.Message) = .empty;
    defer {
        for (transcript.items) |m| {
            if (m.parts) |ps| {
                for (ps) |p| if (p == .text) gpa.free(p.text);
                gpa.free(ps);
            } else {
                if (m.content.len > 0) gpa.free(m.content);
                if (m.reasoning_content) |r| if (r.len > 0) gpa.free(r);
            }
            if (m.name.len > 0) gpa.free(m.name);
            if (m.recipient.len > 0) gpa.free(m.recipient);
            if (m.tool_calls) |calls| {
                for (calls) |c| {
                    if (c.name.len > 0) gpa.free(c.name);
                    if (c.arguments_json.len > 0) gpa.free(c.arguments_json);
                }
                gpa.free(calls);
            }
        }
        transcript.deinit(gpa);
    }
    if (llm.chat_template.system_prompt) |s|
        try transcript.append(gpa, .{ .role = .system, .content = try gpa.dupe(u8, s) });

    var committed: std.ArrayList(u32) = .empty;
    defer committed.deinit(gpa);
    var desired: std.ArrayList(u32) = .empty;
    defer desired.deinit(gpa);
    var boundary: ?Boundary = null;
    defer if (boundary) |b| gpa.free(b.snap);

    const stdin_file: Io.File = .stdin();
    var stdin_buffer: [64 * 1024]u8 = undefined;
    var stdin_reader: Io.File.Reader = .initStreaming(stdin_file, io, &stdin_buffer);
    const stdin = &stdin_reader.interface;
    const tty = stdin_file.isTty(io) catch false;
    var ed: llm.repl.Editor = .{};
    defer ed.deinit(gpa);

    var seeds = llm.sample.SeedSeq.init(opts.seed);
    var turn_opts = opts;
    var total: usize = 0;
    while (true) {
        try stdout.writeAll("\n> ");
        try stdout.flush();
        const msg = if (tty)
            (try readEditorMessage(&ed, stdin_file.handle, stdin, gpa, stdout)) orelse break
        else
            (try stdin.takeDelimiter('\n')) orelse break;
        const line = std.mem.trim(u8, msg, " \t\r\n");
        if (line.len == 0) continue;
        if (std.mem.eql(u8, line, "/exit")) break;

        // `/tool <result>` replays a tool's OUTPUT as the next turn instead of a
        // user message, so a real call/answer round trip can be driven by hand:
        // this engine declares tools and parses the calls back out, but it
        // executes nothing, and inventing an executor here would be guessing at
        // what a caller wants run. Refused outright when the loaded template has
        // no tool role, gemma3 RAISES on one, which would kill the render.
        var is_tool_turn = false;
        if (std.mem.startsWith(u8, line, "/tool")) {
            const body = std.mem.trim(u8, line["/tool".len..], " \t");
            if (!tool_role_ok) {
                try stdout.writeAll("[this model's chat template has no tool role; send the result as an ordinary message]\n");
                try stdout.flush();
                continue;
            }
            if (body.len == 0) {
                try stdout.writeAll("usage: /tool <what the tool returned>\n");
                try stdout.flush();
                continue;
            }
            var tool_name: []const u8 = "";
            if (llm.chat.family == .muse_glimmer) {
                const name = lastAssistantToolName(transcript.items) orelse {
                    try stdout.writeAll("[no recent tool call to answer; send the result as an ordinary message]\n");
                    try stdout.flush();
                    continue;
                };
                tool_name = try gpa.dupe(u8, name);
            }
            errdefer if (tool_name.len > 0) gpa.free(tool_name);
            try transcript.append(gpa, .{ .role = .tool, .content = try gpa.dupe(u8, body), .name = tool_name });
            is_tool_turn = true;
        }

        // @image mentions: encode this turn's images now (on the session ViT)
        // and stage a multimodal user message; the ViT embeds are spliced in at
        // the image rows during prefill below. Only enabled when the arch has a
        // vision path + template image markers.
        var cur_imgs: std.ArrayList(RenderImg) = .empty;
        defer {
            for (cur_imgs.items) |im| gpa.free(im.embeds);
            cur_imgs.deinit(gpa);
        }
        var used_parts = false;
        if (!is_tool_turn and exp != null and std.mem.findScalar(u8, line, '@') != null) {
            var parts: std.ArrayList(llm.chat.Part) = .empty;
            defer parts.deinit(gpa);
            try llm.chat.parseImageMentions(gpa, line, &parts);
            var has_image = false;
            for (parts.items) |p| {
                if (p == .image) has_image = true;
            }
            if (has_image) {
                var mparts: std.ArrayList(llm.chat_template.Part) = .empty;
                errdefer {
                    for (mparts.items) |p| if (p == .text) gpa.free(p.text);
                    mparts.deinit(gpa);
                }
                var ok = true;
                for (parts.items) |p| switch (p) {
                    .text => |t| try mparts.append(gpa, .{ .text = try gpa.dupe(u8, t) }),
                    .image => |path| {
                        const im = (try encodeMention(img_chat.?, gpa, path, stdout)) orelse {
                            ok = false;
                            break;
                        };
                        try cur_imgs.append(gpa, im);
                        try mparts.append(gpa, .{ .image = .{ .grid_w = im.grid_w, .grid_h = im.grid_h } });
                    },
                };
                if (!ok) {
                    for (mparts.items) |p| if (p == .text) gpa.free(p.text);
                    mparts.deinit(gpa);
                    for (cur_imgs.items) |im| gpa.free(im.embeds);
                    cur_imgs.clearRetainingCapacity();
                    continue;
                }
                try transcript.append(gpa, .{ .role = .user, .parts = try mparts.toOwnedSlice(gpa) });
                used_parts = true;
            }
        }
        if (!used_parts and !is_tool_turn)
            try transcript.append(gpa, .{ .role = .user, .content = try gpa.dupe(u8, line) });

        // Collect every image's grid (transcript order) for the placeholder
        // expansion, and render + reconcile.
        var grids: std.ArrayList(llm.chat_template.Grid) = .empty;
        defer grids.deinit(gpa);
        for (transcript.items) |m| if (m.parts) |ps| for (ps) |p| {
            if (p == .image) try grids.append(gpa, .{ .grid_w = p.image.grid_w, .grid_h = p.image.grid_h });
        };

        desired.clearRetainingCapacity();
        var image_rows: std.ArrayList(usize) = .empty;
        defer image_rows.deinit(gpa);
        const ropts: llm.chat_template.RenderOpts = .{
            .messages = transcript.items,
            .bos_token = bos,
            .eos_token = eos,
            .enable_thinking = llm.chat.enable_thinking,
            .reasoning_effort = llm.chat.templateReasoningEffort(),
            .current_date = current_date,
            .add_generation_prompt = true,
            .tools = llm.chat_template.tools,
        };
        if (exp) |e|
            try ct.renderIdsMM(tok, gpa, ropts, e, grids.items, &desired, &image_rows)
        else
            try ct.renderIds(tok, gpa, ropts, &desired);
        try llm.chat.appendGenerationSuffixFor(tok, gpa, llm.chat.enable_thinking, &desired);

        if (getenv("TP_DUMP_CTX") != null) {
            const dbg = try tok.decodeAlloc(gpa, desired.items);
            defer gpa.free(dbg);
            std.debug.print("\n===== RENDERED PROMPT ({d} tok) =====\n{s}\n===== END =====\n", .{ desired.items.len, dbg });
        }
        const d = lcpLen(committed.items, desired.items);
        const kept = try rewindTo(model, gpa, d, &boundary);
        if (desired.items.len > model.cached() + model.remaining())
            try model.ensureCapacity(desired.items.len);
        // Prefill everything up to the boundary (all but the last prompt token,
        // which engine.generate forwards), splicing this turn's image embeds at
        // their rows. `cur_imgs` pair with the LAST `cur_imgs.len` image rows
        // (this turn's images; earlier rows are past turns, already in the KV).
        const to = desired.items.len - 1;
        if (to > kept) {
            if (img_ok and cur_imgs.items.len > 0) {
                const cur_rows = image_rows.items[image_rows.items.len - cur_imgs.items.len ..];
                try prefillTail(model, gpa, desired.items, kept, to, cur_rows, cur_imgs.items);
            } else {
                try model.prefill(desired.items[kept..to]);
            }
        }
        updateBoundary(model, gpa, &boundary);

        // Does THIS render leave the reasoning block open? Measured from the
        // prompt's tail (the template primes `...assistant\n<think>\n` when
        // thinking is on), because it decides where the answer, and so where a
        // real tool call, as opposed to one the model merely weighed, starts.
        const primed = blk: {
            const tail_n = @min(desired.items.len, 16);
            const tail = tok.decodeAlloc(gpa, desired.items[desired.items.len - tail_n ..]) catch break :blk false;
            defer gpa.free(tail);
            break :blk llm.tool_call.endsInsideThought(tail, llm.chat.reasoning());
        };

        const t0 = Io.Clock.real.now(io).nanoseconds;
        turn_opts.seed = seeds.next();
        var turn_timing: llm.engine.Timing = .{};
        turn_opts.timing = &turn_timing;
        const gen_start = desired.items.len;
        const n = llm.engine.generate(model, tok, io, gpa, &desired, turn_opts, stdout) catch |err| switch (err) {
            error.ContextFull => {
                try stdout.writeAll("\n[context window full]\n");
                try stdout.flush();
                break;
            },
            else => return err,
        };

        timing.add(turn_timing);
        committed.clearRetainingCapacity();
        try committed.appendSlice(gpa, desired.items);
        // Store the assistant reply RAW (thought included), strip_thinking
        // removes it from context on the next render. Muse Glimmer's recipient
        // protocol is parsed into structured content/reasoning/tool calls so the
        // template can re-render it as the trained transcript instead of escaping
        // the markup into prose on the next turn.
        const reply = try tok.decodeAlloc(gpa, desired.items[gen_start..]);
        total += n;
        try reportToolCalls(gpa, reply, primed, tool_role_ok, stdout);
        if (llm.chat.family == .muse_glimmer) {
            const assistant_msg = try museAssistantMessage(gpa, reply);
            gpa.free(reply);
            try transcript.append(gpa, assistant_msg);
        } else {
            try transcript.append(gpa, .{ .role = .assistant, .content = reply });
        }

        const st = llm.session.Stats.of(model);
        const dt = @as(f64, @floatFromInt(Io.Clock.real.now(io).nanoseconds - t0)) / 1e9;
        var vbuf: [32]u8 = undefined;
        var rbuf: [96]u8 = undefined;
        try stdout.print("\n[{d} tok in {d:.1}s{s}, ctx {d}/{d}{s}]\n", .{
            n, dt, llm.session.rateSuffix(turn_timing, &rbuf), st.tokens, st.window, st.vramSuffix(&vbuf),
        });
        try stdout.flush();
    }
    return total;
}

/// Drive one generation (--prompt) or an interactive chat loop (no
/// --prompt): each message becomes a user turn, the assistant's reply
/// streams back, and the turn is sealed so the KV cache carries the whole
/// conversation. `drafter` is null (vanilla / n-gram speculative via
/// engine.generate) or a *spec.ModelDrafter. Returns total tokens generated.
fn runSession(
    model: anytype,
    drafter: anytype,
    tok: *const TensorPencil.tokenizer.Tokenizer,
    io: Io,
    gpa: std.mem.Allocator,
    ids: *std.ArrayList(u32),
    opts: llm.engine.Options,
    stdout: *Io.Writer,
    prompt: ?[]const u8,
    img_chat: ?ImageChat,
    /// Accumulates every turn's prefill/decode split (see engine.Timing), so
    /// the summary can report pp/tg rates instead of one conflated tok/s.
    timing: *llm.engine.Timing,
) !usize {
    // opts.seed is the session's BASE seed (clock or --seed); every turn
    // samples with a fresh seed drawn from this sequence so two turns (or a
    // repeated prompt) never replay the same RNG stream, while a fixed
    // --seed still reproduces the whole session.
    var seeds = llm.sample.SeedSeq.init(opts.seed);
    var turn_opts = opts;

    if (prompt != null) {
        turn_opts.seed = seeds.next();
        turn_opts.timing = timing;
        return doGenerate(model, drafter, tok, io, gpa, ids, turn_opts, stdout);
    }

    // Render-driven interactive chat when the model shipped a chat_template and
    // the stepper exposes the KV primitives (no speculative drafter). Handles
    // both text and @image turns; the hand glue below only runs for
    // no-template / speculative sessions. Fixes prior-turn thought
    // accumulation (TODO #1), text and vision alike.
    {
        const M = childType(@TypeOf(model));
        const drafter_null = @typeInfo(@TypeOf(drafter)) == .null;
        if (comptime drafter_null and @hasDecl(M, "resetCache") and @hasDecl(M, "prefill") and @hasDecl(M, "ensureCapacity")) {
            if (llm.chat_template.active != null)
                return renderDrivenChat(model, tok, io, gpa, opts, stdout, img_chat, timing);
        }
    }

    const stdin_file: Io.File = .stdin();
    var stdin_buffer: [64 * 1024]u8 = undefined;
    var stdin_reader: Io.File.Reader = .initStreaming(stdin_file, io, &stdin_buffer);
    const stdin = &stdin_reader.interface;
    // A real terminal gets the raw-mode editor (multi-line paste stays one
    // message, Shift/Alt-Enter insert newlines); piped stdin keeps one
    // message per line so scripted sessions are unchanged.
    const tty = stdin_file.isTty(io) catch false;
    var ed: llm.repl.Editor = .{};
    defer ed.deinit(gpa);

    var total: usize = 0;
    while (true) {
        try stdout.writeAll("\n> ");
        try stdout.flush();
        const msg = if (tty)
            (try readEditorMessage(&ed, stdin_file.handle, stdin, gpa, stdout)) orelse break
        else
            (try stdin.takeDelimiter('\n')) orelse break; // null = EOF
        const line = std.mem.trim(u8, msg, " \t\r\n");
        if (line.len == 0) continue;
        if (std.mem.eql(u8, line, "/exit")) break;

        // @image mentions become interleaved vision blocks, prefilled
        // (with prefillImage) before the engine sees the turn's tail.
        var parts: std.ArrayList(llm.chat.Part) = .empty;
        defer parts.deinit(gpa);
        var has_image = false;
        if (std.mem.findScalar(u8, line, '@') != null) {
            try llm.chat.parseImageMentions(gpa, line, &parts);
            for (parts.items) |p| {
                if (p == .image) has_image = true;
            }
        }
        if (has_image) {
            if (!try imageTurn(model, img_chat, tok, gpa, parts.items, ids, stdout)) continue;
        } else {
            try llm.chat.appendUser(tok, gpa, line, ids);
            try llm.chat.openAssistant(tok, gpa, ids);
        }
        const t0 = Io.Clock.real.now(io).nanoseconds;
        turn_opts.seed = seeds.next();
        var turn_timing: llm.engine.Timing = .{};
        turn_opts.timing = &turn_timing;
        const n = doGenerate(model, drafter, tok, io, gpa, ids, turn_opts, stdout) catch |err| switch (err) {
            error.ContextFull => {
                try stdout.writeAll("\n[context window full]\n");
                try stdout.flush();
                break;
            },
            else => return err,
        };
        timing.add(turn_timing);
        try llm.chat.closeAssistant(gpa, ids);
        total += n;

        // The window a growable cache reports is its ceiling, not the
        // currently committed slice; the session is only over when the
        // ceiling itself is reached. `Stats.of` also carries device VRAM.
        const st = llm.session.Stats.of(model);
        const window = st.window;
        const dt = @as(f64, @floatFromInt(Io.Clock.real.now(io).nanoseconds - t0)) / 1e9;
        var vbuf: [32]u8 = undefined;
        var rbuf: [96]u8 = undefined;
        try stdout.print("\n[{d} tok in {d:.1}s{s}, ctx {d}/{d}{s}]\n", .{
            n, dt, llm.session.rateSuffix(turn_timing, &rbuf), st.tokens, window, st.vramSuffix(&vbuf),
        });
        try stdout.flush();
        if (model.cached() >= window) {
            try stdout.writeAll("[context window full]\n");
            try stdout.flush();
            break;
        }
    }
    return total;
}

/// The generation `driver` for the non-speculative architectures (gemma3,
/// gemma4, qwen35): drive one turn / the chat loop with no model drafter.
/// `session.run` calls `drive` on the constructed stepper. (qwen3's driver,
/// which selects a draft / EAGLE drafter, lives with the qwen3 path.)
const SimpleDriver = struct {
    tok: *const TensorPencil.tokenizer.Tokenizer,
    io: Io,
    gpa: std.mem.Allocator,
    ids: *std.ArrayList(u32),
    opts: llm.engine.Options,
    stdout: *Io.Writer,
    prompt: ?[]const u8,
    img_chat: ?ImageChat,
    pub fn drive(self: SimpleDriver, model: anytype) !llm.session.RunResult {
        const t0 = Io.Clock.real.now(self.io).nanoseconds;
        if (g_bench_rounds > 0) {
            try benchStepper(model, self.io, self.gpa, self.ids.items, g_bench_rounds, self.stdout);
            return .{ .n = 0, .t0 = t0, .stats = llm.session.Stats.of(model), .timing = .{} };
        }
        var timing: llm.engine.Timing = .{};
        const n = try runSession(model, null, self.tok, self.io, self.gpa, self.ids, self.opts, self.stdout, self.prompt, self.img_chat, &timing);
        return .{ .n = n, .t0 = t0, .stats = llm.session.Stats.of(model), .timing = timing };
    }
};

/// The generation `driver` for qwen35: like `SimpleDriver`, but first applies a
/// hybrid CPU/GPU layer split (`--cpu-layers` / `--offload-grow`) to the built
/// CUDA model and prints the split banner. The split is CUDA-only, so the setup
/// is `@hasDecl`-guarded, it compiles away for the cpu / vulkan steppers (which
/// the earlier feature gate has already restricted to no-split).
const Qwen35Driver = struct {
    cpu_split: ?TensorPencil.models.qwen35_cuda.CpuSplitPolicy,
    dynamic_offload: bool,
    vram_budget: u64,
    n_layers: usize,
    tok: *const TensorPencil.tokenizer.Tokenizer,
    io: Io,
    gpa: std.mem.Allocator,
    ids: *std.ArrayList(u32),
    opts: llm.engine.Options,
    stdout: *Io.Writer,
    prompt: ?[]const u8,
    img_chat: ?ImageChat,
    pub fn drive(self: Qwen35Driver, model: anytype) !llm.session.RunResult {
        const M = @typeInfo(@TypeOf(model)).pointer.child;
        if (comptime @hasDecl(M, "enableCpuSplit")) {
            if (self.cpu_split != null or self.dynamic_offload) {
                // Dynamic offload defaults to the attn policy (frees KV-growing
                // layers first, recovering the most VRAM per migration).
                const pol = self.cpu_split orelse .attn;
                model.io = self.io; // host layers may prefill before the first step
                // Through the shared resolver, so --vram-budget means the same
                // thing here as the GUI meter's limit handle and gets the same
                // physical-reserve clamp (see residency.resolveBudget).
                const budget = residency.resolveBudget(model, self.vram_budget);
                try model.enableCpuSplit(pol, budget, self.dynamic_offload);
                if (model.split) |sp| {
                    const mode = if (sp.dynamic) "offload-grow" else "cpu-layers";
                    try self.stdout.print("[--{s} {s}: {d}/{d} layers on CPU at start, {d} on GPU]\n", .{ mode, @tagName(sp.policy), sp.n_cpu, self.n_layers, self.n_layers - sp.n_cpu });
                } else {
                    try self.stdout.writeAll("[--cpu-layers: model fits under --vram-budget; no split needed]\n");
                }
                try self.stdout.flush();
            }
        }
        // t0 after the (setup) cpu-split migration, so it counts as setup not generation.
        const t0 = Io.Clock.real.now(self.io).nanoseconds;
        if (g_bench_rounds > 0) {
            try benchStepper(model, self.io, self.gpa, self.ids.items, g_bench_rounds, self.stdout);
            return .{ .n = 0, .t0 = t0, .stats = llm.session.Stats.of(model), .timing = .{} };
        }
        var timing: llm.engine.Timing = .{};
        const n = try runSession(model, null, self.tok, self.io, self.gpa, self.ids, self.opts, self.stdout, self.prompt, self.img_chat, &timing);
        return .{ .n = n, .t0 = t0, .stats = llm.session.Stats.of(model), .timing = timing };
    }
};

/// `--bench`: one untimed warm-up round, then `rounds` of (reset, prefill `ids`, decode
/// 32 greedy tokens) on one stepper, each forward a plain `step` with a host argmax so
/// every backend runs the same calls. Prints each round's rates and two hashes, of the
/// prefill's last logits and of the decoded ids: a change that should be exact must
/// leave both alone.
fn benchStepper(model: anytype, io: Io, gpa: std.mem.Allocator, ids: []const u32, rounds: usize, stdout: *Io.Writer) !void {
    if (comptime !@hasDecl(@typeInfo(@TypeOf(model)).pointer.child, "resetCache")) {
        try stdout.writeAll("--bench needs a stepper that can reset its cache\n");
        return;
    }
    const decode = 32;
    // A stepper with a diagnostic switch gets it alternated per round, so its two
    // settings are timed interleaved in one process.
    const M = @typeInfo(@TypeOf(model)).pointer.child;
    const toggle: ?*bool = if (comptime @hasDecl(M, "bench_toggle")) M.bench_toggle else null;
    const arms: usize = if (toggle != null) 2 else 1;
    defer if (toggle) |t| {
        t.* = false;
    };
    const logits = try gpa.alloc(f32, model.vocab());
    defer gpa.free(logits);
    const pp = try gpa.alloc(f64, rounds * arms);
    defer gpa.free(pp);
    const tg = try gpa.alloc(f64, rounds * arms);
    defer gpa.free(tg);
    for (0..(rounds + 1) * arms) |ri| {
        const arm = ri % arms;
        const r = ri / arms;
        if (toggle) |t| t.* = arm == 1;
        try model.resetCache();
        const t0 = Io.Clock.awake.now(io).nanoseconds;
        try model.step(io, ids, logits);
        const t1 = Io.Clock.awake.now(io).nanoseconds;
        const lh = std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(logits));
        var out: [decode]u32 = undefined;
        for (&out) |*o| {
            o.* = @intCast(std.mem.findMax(f32, logits));
            try model.step(io, o[0..1], logits);
        }
        const t2 = Io.Clock.awake.now(io).nanoseconds;
        if (getenv("TP_VK_STATS") != null) {
            const C = TensorPencil.gpu.Context;
            try stdout.print("vk round {d}{s}: {d} dispatches, {d} barriers; conflicts same-offset {d}, other-offset {d}, untracked {d}; raw {d} war {d} waw {d}\n", .{ r, armName(toggle != null, arm), C.stat_ops, C.stat_barriers, C.stat_conflict_same, C.stat_conflict_other, C.stat_conflict_poison, C.stat_conflict_raw, C.stat_conflict_war, C.stat_conflict_waw });
            C.stat_conflict_raw = 0;
            C.stat_conflict_war = 0;
            C.stat_conflict_waw = 0;
            C.stat_ops = 0;
            C.stat_barriers = 0;
            C.stat_conflict_same = 0;
            C.stat_conflict_other = 0;
            C.stat_conflict_poison = 0;
        }
        if (r == 0) continue;
        const slot = arm * rounds + r - 1;
        pp[slot] = @as(f64, @floatFromInt(ids.len)) / (@as(f64, @floatFromInt(t1 - t0)) / 1e9);
        tg[slot] = decode / (@as(f64, @floatFromInt(t2 - t1)) / 1e9);
        try stdout.print("bench round {d}{s}: pp {d} @ {d:.1} tok/s, tg {d} @ {d:.1} tok/s, logits {x:0>16}, ids {x:0>16}\n", .{ r, armName(toggle != null, arm), ids.len, pp[slot], decode, tg[slot], lh, std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(&out)) });
    }
    for (0..arms) |arm| {
        const p = pp[arm * rounds ..][0..rounds];
        const g = tg[arm * rounds ..][0..rounds];
        std.mem.sort(f64, p, {}, std.sort.asc(f64));
        std.mem.sort(f64, g, {}, std.sort.asc(f64));
        try stdout.print("bench median{s}: pp {d:.1} tok/s, tg {d:.1} tok/s over {d} warm rounds\n", .{ armName(toggle != null, arm), p[rounds / 2], g[rounds / 2], rounds });
    }
    try stdout.flush();
}

fn armName(toggled: bool, arm: usize) []const u8 {
    return if (!toggled) "" else if (arm == 1) " (toggle on)" else " (toggle off)";
}

/// qwen3's `Spec`: unlike the uniform archs, its CUDA stepper sizes fixed batch and
/// tap buffers from the prompt length, so the builders thread `first_seq` through.
const Qwen3Spec = struct {
    pub const Model = qwen3.CausalLM;
    pub const Cpu = llm.engine.CpuModel;
    pub const Cuda = qwen3_cuda.CudaLM;
    pub const Vulkan = TensorPencil.models.qwen3_gpu.VulkanLM;
    pub fn buildCpu(gpa: std.mem.Allocator, io: std.Io, lm: *const Model, cap: llm.engine.Capacity) !Cpu {
        return Cpu.init(gpa, io, lm, cap);
    }
    pub fn buildCuda(gpa: std.mem.Allocator, be: *TensorPencil.gpu.cuda.Backend, lm: *const Model, cap: llm.engine.Capacity, first_seq: usize) !Cuda {
        return Cuda.init(gpa, be, lm, cap, first_seq);
    }
    pub fn buildVulkan(gpa: std.mem.Allocator, ctx: *TensorPencil.gpu.Context, lm: *const Model, cap: llm.engine.Capacity, first_seq: usize) !Vulkan {
        _ = first_seq;
        return Vulkan.init(gpa, ctx, lm, cap);
    }
};

/// The generation `driver` for qwen3: selects a speculative drafter and drives
/// generation. EAGLE (a trained head over the target's tapped hidden states)
/// and a CUDA draft model are CUDA-only; a CPU draft model runs on the CPU
/// stepper; everything else (n-gram `--spec-k`, or vanilla) uses a null drafter
/// (engine.generate handles n-gram internally). Branch selection is by exact
/// stepper type, so the CUDA/CPU-only construction compiles away for the other
/// backends (Vulkan falls through to the plain path).
const Qwen3Driver = struct {
    be_cuda: ?*TensorPencil.gpu.cuda.Backend,
    draft_lm: ?*qwen3.CausalLM,
    eagle_st: ?*TensorPencil.SafeTensors,
    target_lm: *const qwen3.CausalLM,
    cap: llm.engine.Capacity,
    prompt_len: usize,
    vram_budget: u64,
    cpu_split: ?TensorPencil.models.qwen35_cuda.CpuSplitPolicy,
    dynamic_offload: bool,
    tok: *const TensorPencil.tokenizer.Tokenizer,
    io: Io,
    gpa: std.mem.Allocator,
    ids: *std.ArrayList(u32),
    opts: llm.engine.Options,
    stdout: *Io.Writer,
    prompt: ?[]const u8,

    // Stamp t0 here (after any drafter/EAGLE construction in `drive`) so that
    // setup work is not attributed to generation time.
    fn gen(self: Qwen3Driver, model: anytype, drafter: anytype) !llm.session.RunResult {
        const t0 = Io.Clock.real.now(self.io).nanoseconds;
        if (g_bench_rounds > 0) {
            try benchStepper(model, self.io, self.gpa, self.ids.items, g_bench_rounds, self.stdout);
            return .{ .n = 0, .t0 = t0, .stats = llm.session.Stats.of(model), .timing = .{} };
        }
        var timing: llm.engine.Timing = .{};
        const n = try runSession(model, drafter, self.tok, self.io, self.gpa, self.ids, self.opts, self.stdout, self.prompt, null, &timing);
        return .{ .n = n, .t0 = t0, .stats = llm.session.Stats.of(model), .timing = timing };
    }

    pub fn drive(self: Qwen3Driver, model: anytype) !llm.session.RunResult {
        const M = @typeInfo(@TypeOf(model)).pointer.child;
        if (comptime M == Qwen3Spec.Cuda) {
            if (self.cpu_split != null or self.dynamic_offload) {
                // Same CLI surface as the qwen35 runner (the global flag is
                // typed on its policy enum; the variants are identical).
                const pol: TensorPencil.models.qwen3_cuda.CpuSplitPolicy = switch (self.cpu_split orelse .attn) {
                    .tail => .tail,
                    .attn => .attn,
                };
                model.io = self.io; // host layers may prefill before the first step
                // Shared resolver, same as the qwen35 runner above.
                const budget = residency.resolveBudget(model, self.vram_budget);
                try model.enableCpuSplit(pol, budget, self.dynamic_offload);
                if (model.split) |sp| {
                    const mode = if (sp.dynamic) "offload-grow" else "cpu-layers";
                    try self.stdout.print("[--{s} {s}: {d}/{d} layers on CPU at start, {d} on GPU]\n", .{ mode, @tagName(sp.policy), sp.n_cpu, model.cfg.n_layers, model.cfg.n_layers - sp.n_cpu });
                } else {
                    try self.stdout.writeAll("[--cpu-layers: model fits under --vram-budget; no split needed]\n");
                }
                try self.stdout.flush();
            }
            if (self.eagle_st) |est| {
                try model.enableTaps(TensorPencil.models.eagle3.default_tap_layers);
                if (self.opts.tree_nodes > 0) try model.enableTree();
                var head = try TensorPencil.models.eagle3.Eagle3Head.load(self.gpa, self.be_cuda.?, est, self.target_lm, self.cap.max);
                defer head.deinit();
                var drafter = try TensorPencil.models.eagle3.Eagle3Drafter.init(self.gpa, &head, model);
                defer drafter.deinit();
                return self.gen(model, &drafter);
            }
            if (self.draft_lm) |dlm| {
                var draft = try M.init(self.gpa, self.be_cuda.?, dlm, self.cap, self.prompt_len);
                defer draft.deinit();
                var drafter = try llm.spec.ModelDrafter(M).init(self.gpa, self.io, &draft);
                defer drafter.deinit();
                return self.gen(model, &drafter);
            }
        } else if (comptime M == Qwen3Spec.Cpu) {
            if (self.draft_lm) |dlm| {
                var draft = try M.init(self.gpa, self.io, dlm, self.cap);
                defer draft.deinit();
                var drafter = try llm.spec.ModelDrafter(M).init(self.gpa, self.io, &draft);
                defer drafter.deinit();
                return self.gen(model, &drafter);
            }
        }
        return self.gen(model, null);
    }
};

/// One turn's generation: engine.generate for null drafters (vanilla, or
/// n-gram speculative when spec_k > 0), spec.generate for a model drafter.
fn doGenerate(
    model: anytype,
    drafter: anytype,
    tok: *const TensorPencil.tokenizer.Tokenizer,
    io: Io,
    gpa: std.mem.Allocator,
    ids: *std.ArrayList(u32),
    opts: llm.engine.Options,
    stdout: *Io.Writer,
) !usize {
    if (comptime @TypeOf(drafter) == @TypeOf(null)) {
        return llm.engine.generate(model, tok, io, gpa, ids, opts, stdout);
    } else {
        return llm.spec.generate(model, drafter, tok, io, gpa, ids, opts, stdout);
    }
}

/// One-shot / chat session for a qwen35 hybrid model (cpu stepper).
fn runQwen35(
    arena: std.mem.Allocator,
    gpa: std.mem.Allocator,
    io: Io,
    file: *const ModelFile,
    backend: BackendKind,
    vram_budget: u64,
    cpu_split: ?TensorPencil.models.qwen35_cuda.CpuSplitPolicy,
    dynamic_offload: bool,
    image_path: ?[]const u8,
    mmproj_path: ?[]const u8,
    prompt: ?[]const u8,
    system: ?[]const u8,
    opts: llm.engine.Options,
    profile: bool,
    debug_batch: usize,
    stdout: *Io.Writer,
) !void {
    const qwen35 = TensorPencil.models.qwen35;
    var lm = switch (file.*) {
        .gguf => |*g| try qwen35.Model.load(arena, g),
        .safetensors, .sharded, .pth => try qwen35.Model.loadHf(arena, file.store()),
    };
    defer lm.deinit();
    var tok = try llm.model_file.tokenizer(arena, file);
    defer tok.deinit();
    llm.chat.applyTokenizer(&tok);
    setupFileChatTemplate(arena, file, &tok, system, if (g_canonical_template) llm.chat_template.ChatTemplate.qwen35_fixed_src else null);

    // Hybrid CPU/GPU layer split (--cpu-layers / --offload-grow): CUDA-only,
    // needs a budget as the VRAM ceiling, and text-only (the CPU path uses
    // scalar RoPE, which matches M-RoPE for text but not image positions).
    if (cpu_split != null or dynamic_offload) {
        if (backend != .@"zig-cuda" and backend != .cuda) {
            try stdout.writeAll("--cpu-layers / --offload-grow requires the zig-cuda or cuda backend\n");
            try stdout.flush();
            return error.InvalidArgument;
        }
        if (vram_budget == 0) {
            try stdout.writeAll("--cpu-layers needs --vram-budget <GiB> to size the CPU/GPU split\n");
            try stdout.flush();
            return error.InvalidArgument;
        }
        if (image_path != null or mmproj_path != null) {
            try stdout.writeAll("--cpu-layers is not supported with images yet (CPU layers use scalar RoPE; M-RoPE positions differ per axis)\n");
            try stdout.flush();
            return error.InvalidArgument;
        }
    }

    // Debug escape hatch: force the CPU ViT on GPU backends (A/B the CUDA
    // vision tower against the reference path).
    const debug_cpu_vit = false;

    // CUDA backends create the device context up front so the ViT (image
    // encode) can run on it before the LLM claims the VRAM. (bringUpCuda isn't
    // used here only because of that ordering; the residency policy is the
    // same: every weight pins resident, LLM weights never stream.)
    const cuda_be = TensorPencil.gpu.cuda.Backend;
    const be_cuda: ?*cuda_be = switch (backend) {
        .cuda => try cuda_be.initLibs(arena),
        .@"zig-cuda" => try cuda_be.init(arena),
        else => null,
    };
    defer if (be_cuda) |be| be.deinit();
    if (be_cuda) |be| llm.session.configureCuda(be, profile);
    // Read weight bytes from the checkpoint FILE rather than faulting the
    // mapping; no-op unless read_mode is .pread (see session.useFileReads).
    if (be_cuda) |be| be.ctx.addWeightReader(llm.session.containerReader(file));
    // Vulkan context up front: the LLM and a one-shot --image's tower run on it.
    const vk_ctx: ?*TensorPencil.gpu.Context = if (backend == .vulkan) try TensorPencil.gpu.Context.init(arena, io) else null;
    defer if (vk_ctx) |c| c.deinit();

    // The vision tower stays loaded for the whole session when --mmproj is
    // given: --image encodes up front (one-shot), and interactive turns can
    // attach images with @path.png mentions at any point. The tower's host
    // side is cheap (mmap + a small arena); its device weights are scoped
    // per encode and never stay resident under the LLM.
    var mmg: ?TensorPencil.Gguf = null;
    defer if (mmg) |*mg| mg.deinit();
    var vit: ?TensorPencil.models.vit35.Vit = null;
    defer if (vit) |*v| v.deinit();
    if (mmproj_path) |mp| {
        mmg = try TensorPencil.Gguf.open(arena, io, mp);
        try requireVisionTower(&mmg.?, mp, stdout);
        vit = try TensorPencil.models.vit35.Vit.load(arena, &mmg.?);
    }
    const img_chat: ?ImageChat = if (vit != null and be_cuda != null and !debug_cpu_vit)
        .{ .qwen35 = .{ .vit = &vit.?, .be = be_cuda.? } }
    else
        null;

    // Encode a --image up front; the embeddings are injected during
    // prefill. Wrapping mirrors llama.cpp mtmd: the image leads the user
    // turn as <|vision_start|>[embeddings]<|vision_end|>.
    var img: ?TensorPencil.models.vit35.Vit.Encoded = null;
    defer if (img) |*e| e.deinit(gpa);
    if (image_path) |ip| {
        const dec = try vips.loadRgb(gpa, ip);
        defer gpa.free(dec.pixels);
        const t_vit = Io.Clock.real.now(io).nanoseconds;
        const on_vk = vk_ctx != null and !debug_cpu_vit;
        img = if (img_chat) |ic|
            try TensorPencil.models.vit35_cuda.encode(ic.qwen35.vit, ic.qwen35.be, gpa, dec.pixels, dec.width, dec.height)
        else if (on_vk)
            try TensorPencil.models.vit35_gpu.encode(&vit.?, vk_ctx.?, gpa, dec.pixels, dec.width, dec.height)
        else
            try vit.?.encode(io, gpa, dec.pixels, dec.width, dec.height);
        const vit_s = @as(f64, @floatFromInt(Io.Clock.real.now(io).nanoseconds - t_vit)) / 1e9;
        try stdout.print("[image {d}x{d} -> {d}x{d} tokens; vit {d:.1}s ({s})]\n", .{
            dec.width, dec.height, img.?.grid_w, img.?.grid_h, vit_s, if (img_chat != null or on_vk) "gpu" else "cpu",
        });
        try stdout.flush();
    }

    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(gpa);
    // For an image one-shot, the tokens before/after the embedding block are
    // tracked so prefill can interleave them with prefillImage.
    var n_pre: usize = 0;
    if (img) |*e| {
        // Hand glue, not the template: the image block has to be spliced in as
        // pad rows at a known offset, which a rendered string cannot express.
        try llm.chat.appendSystem(&tok, gpa, system, &ids);
        try tok.encode(gpa, "<|im_start|>user\n<|vision_start|>", &ids);
        n_pre = ids.items.len;
        // Placeholders keep ids aligned with cache rows (sampling penalties
        // and the engine's cached()-based prefill both index by row).
        const pad_id = tok.specialId("<|image_pad|>") orelse tok.pad;
        try ids.appendNTimes(gpa, pad_id, e.grid_w * e.grid_h);
        try tok.encode(gpa, "<|vision_end|>", &ids);
        try tok.encode(gpa, prompt.?, &ids);
        try tok.encode(gpa, "<|im_end|>\n<|im_start|>assistant\n", &ids);
    } else if (prompt) |p| {
        // Through the chat template, the same source of truth the interactive
        // `renderDrivenChat` below uses, so a one-shot and a chat first turn
        // agree. Falls back to the hand glue when there is no template.
        try appendOneShotPrompt(&tok, gpa, io, system, p, &ids);
    } else {
        try llm.chat.appendSystem(&tok, gpa, system, &ids);
    }

    try stdout.print("[{s} backend, qwen35 {d}L hybrid, {d} prompt tokens, ctx window {d}, max {d} new/turn, temp {d:.2}, seed {d}]\n", .{
        @tagName(backend), lm.cfg.n_layers, ids.items.len, opts.max_context, opts.max_new_tokens, opts.sampling.temperature, opts.seed,
    });
    if (prompt == null) {
        try stdout.writeAll("[interactive chat: Enter sends, Shift- or Alt-Enter adds a line, /exit or Ctrl-D quits]\n");
        if (img_chat != null) try stdout.writeAll("[attach images with @path.jpg / @\"path with spaces.png\" (png/jpeg/webp/gif/tiff), anywhere in a message]\n");
    }
    try stdout.writeAll("\n");
    try stdout.flush();

    // Commit a small initial KV slice and grow toward the window on demand
    // (no speculative decoding for qwen35, so sessions are always dynamic).
    const cap = try capacityPlan(opts, prompt, ids.items.len, false);

    // --debug-batch <n>: diff sequential vs batched prefill of the first
    // <n> prompt tokens, layer by layer, then exit.
    if (debug_batch > 0) {
        const dbg_n = debug_batch;
        const be = be_cuda orelse try cuda_be.init(arena);
        defer if (be_cuda == null) be.deinit();
        var model = try TensorPencil.models.qwen35_cuda.CudaLM.init(gpa, be, &lm, cap);
        defer model.deinit();
        const nl = lm.cfg.n_layers;
        const dump_seq = try gpa.alloc(f32, nl * lm.cfg.hidden);
        defer gpa.free(dump_seq);
        const dump_bat = try gpa.alloc(f32, nl * lm.cfg.hidden);
        defer gpa.free(dump_bat);
        const op_seq = try gpa.alloc(f32, dbg_n * lm.cfg.hidden);
        defer gpa.free(op_seq);
        const op_bat = try gpa.alloc(f32, dbg_n * lm.cfg.hidden);
        defer gpa.free(op_bat);
        @memset(op_seq, 0);
        @memset(op_bat, 0);
        const toks = ids.items[0..dbg_n];

        // Sequential reference: capture layer-0 normed per token.
        model.op_dump = op_seq;
        model.op_dump_row = 0;
        for (toks[0 .. dbg_n - 1]) |id| try model.debugStepOne(id);
        model.layer_dump = dump_seq;
        try model.debugStepOne(toks[dbg_n - 1]);
        model.layer_dump = null;
        model.op_dump = null;

        try model.resetCache();
        model.layer_dump = dump_bat;
        model.op_dump = op_bat;
        try model.prefill(toks);
        model.layer_dump = null;
        model.op_dump = null;

        for (0..nl) |l| {
            var worst: f32 = 0;
            var rel: f32 = 0;
            for (dump_seq[l * lm.cfg.hidden ..][0..lm.cfg.hidden], dump_bat[l * lm.cfg.hidden ..][0..lm.cfg.hidden]) |a, bb| {
                worst = @max(worst, @abs(a - bb));
                rel = @max(rel, @abs(a - bb) / (@abs(a) + 1e-3));
            }
            try stdout.print("layer {d:>2} ({s}): max abs diff {d:.6} rel {d:.4}\n", .{ l, if (lm.cfg.isRecurrent(l)) "lin " else "attn", worst, rel });
        }
        for (0..dbg_n) |r| {
            var worst: f32 = 0;
            for (op_seq[r * lm.cfg.hidden ..][0..lm.cfg.hidden], op_bat[r * lm.cfg.hidden ..][0..lm.cfg.hidden]) |a, bb| {
                worst = @max(worst, @abs(a - bb));
            }
            if (worst > 1e-4) try stdout.print("layer0 normed row {d:>3}: max diff {d:.6}\n", .{ r, worst });
        }
        try stdout.flush();
        return;
    }

    // --profile: wall-clock forward-pass breakdown on cpu, device op timings on
    // the CUDA backends. Enable the cpu profiler before generation; reported
    // after `run` (before the summary, matching the old per-arm ordering).
    if (profile and backend == .cpu) {
        TensorPencil.prof.reset();
        TensorPencil.prof.enabled = true;
    }

    const dev: llm.session.Devices = .{ .cu_be = be_cuda, .vk_ctx = vk_ctx };
    const Spec = llm.session.UniformSpec(
        qwen35.Model,
        qwen35.CpuModel,
        TensorPencil.models.qwen35_cuda.CudaLM,
        TensorPencil.models.qwen35_gpu.VulkanLM,
    );
    const n_img: usize = if (img) |*e| e.grid_w * e.grid_h else 0;
    const prefiller: llm.session.ImagePrefiller(TensorPencil.models.vit35.Vit.Encoded) = .{
        .img = if (img) |*e| e else null,
        .n_pre = n_pre,
        .n_img = n_img,
        .ids = ids.items,
    };
    const driver: Qwen35Driver = .{
        .cpu_split = cpu_split,
        .dynamic_offload = dynamic_offload,
        .vram_budget = vram_budget,
        .n_layers = lm.cfg.n_layers,
        .tok = &tok,
        .io = io,
        .gpa = gpa,
        .ids = &ids,
        .opts = opts,
        .stdout = stdout,
        .prompt = prompt,
        .img_chat = img_chat,
    };

    const t_init = Io.Clock.real.now(io).nanoseconds;
    const res = try llm.session.run(Spec, dev, backend, &lm, ids.items.len, prefiller, driver, io, gpa, cap, stdout);
    if (profile) {
        if (backend == .cpu) {
            TensorPencil.prof.report(stdout) catch {};
        } else if (be_cuda) |be| {
            llm.session.printCudaProfile(stdout, be) catch {};
            stdout.flush() catch {};
        }
    }
    const setup_s = @as(f64, @floatFromInt(res.t0 - t_init)) / 1e9;
    const elapsed_s = @as(f64, @floatFromInt(Io.Clock.real.now(io).nanoseconds - res.t0)) / 1e9;
    try llm.session.printSummary(stdout, prompt != null, res.n, setup_s, elapsed_s, res.stats, res.timing);
    try stdout.flush();
}

fn runK2Horizon(
    arena: std.mem.Allocator,
    gpa: std.mem.Allocator,
    io: Io,
    g: *const TensorPencil.Gguf,
    backend: BackendKind,
    prompt: ?[]const u8,
    system: ?[]const u8,
    opts: llm.engine.Options,
    profile: bool,
    stdout: *Io.Writer,
) !void {
    const k2 = TensorPencil.models.k2_horizon;
    var lm = try k2.Model.load(arena, g);
    defer lm.deinit();
    var tok = try TensorPencil.tokenizer.Tokenizer.initFromGguf(arena, g);
    defer tok.deinit();
    llm.chat.applyTokenizer(&tok);
    llm.chat.setFamily(.k2_horizon);
    setupChatTemplate(arena, g, &tok, system);

    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(gpa);
    if (prompt) |p| {
        try appendOneShotPrompt(&tok, gpa, io, system, p, &ids);
    } else if (llm.chat_template.active == null) {
        try llm.chat.appendSystem(&tok, gpa, system, &ids);
    }
    try stdout.print("[{s} backend, K2 Horizon {d}L, {d} prompt tokens, ctx window {d}, max {d} new/turn, temp {d:.2}, seed {d}]\n", .{
        @tagName(backend), lm.cfg.n_layers, ids.items.len, opts.max_context, opts.max_new_tokens, opts.sampling.temperature, opts.seed,
    });
    if (prompt == null)
        try stdout.writeAll("[interactive chat: Enter sends, Shift- or Alt-Enter adds a line, /exit or Ctrl-D quits]\n");
    try stdout.writeAll("\n");
    try stdout.flush();

    const cap = try capacityPlan(opts, prompt, ids.items.len, false);
    if (profile and backend == .cpu) {
        TensorPencil.prof.reset();
        TensorPencil.prof.enabled = true;
    }

    const t_init = Io.Clock.real.now(io).nanoseconds;
    const be_cuda = try llm.session.bringUpCuda(arena, backend, profile);
    defer if (be_cuda) |be| be.deinit();
    llm.session.useFileReads(be_cuda, g);
    const vk_ctx: ?*TensorPencil.gpu.Context = if (backend == .vulkan) try TensorPencil.gpu.Context.init(arena, io) else null;
    defer if (vk_ctx) |c| c.deinit();
    const Spec = llm.session.UniformSpec(k2.Model, k2.CpuModel, TensorPencil.models.k2_horizon_cuda.CudaLM, TensorPencil.models.k2_horizon_gpu.VulkanLM);
    const driver: SimpleDriver = .{
        .tok = &tok,
        .io = io,
        .gpa = gpa,
        .ids = &ids,
        .opts = opts,
        .stdout = stdout,
        .prompt = prompt,
        .img_chat = null,
    };
    const dev: llm.session.Devices = .{ .cu_be = be_cuda, .vk_ctx = vk_ctx };
    const res = try llm.session.run(Spec, dev, backend, &lm, ids.items.len, llm.session.no_prefill, driver, io, gpa, cap, stdout);
    if (profile) {
        if (backend == .cpu) {
            TensorPencil.prof.report(stdout) catch {};
        } else if (be_cuda) |be| {
            llm.session.printCudaProfile(stdout, be) catch {};
        }
    }
    const setup_s = @as(f64, @floatFromInt(res.t0 - t_init)) / 1e9;
    const elapsed_s = @as(f64, @floatFromInt(Io.Clock.real.now(io).nanoseconds - res.t0)) / 1e9;
    try llm.session.printSummary(stdout, prompt != null, res.n, setup_s, elapsed_s, res.stats, res.timing);
    try stdout.flush();
}

/// One-shot / chat session for a Gemma 3 model (cpu / zig-cuda / cuda,
/// text-only).
fn runGemma3(
    arena: std.mem.Allocator,
    gpa: std.mem.Allocator,
    io: Io,
    g: *const TensorPencil.Gguf,
    backend: BackendKind,
    image_path: ?[]const u8,
    mmproj_path: ?[]const u8,
    prompt: ?[]const u8,
    system: ?[]const u8,
    opts: llm.engine.Options,
    profile: bool,
    stdout: *Io.Writer,
) !void {
    if (image_path != null) {
        if (mmproj_path == null) {
            try stdout.writeAll("--image requires --mmproj <mmproj.gguf> (the SigLIP vision tower ships separately)\n");
            try stdout.flush();
            return error.InvalidArgument;
        }
        if (prompt == null) {
            try stdout.writeAll("--image requires --prompt (one-shot captioning)\n");
            try stdout.flush();
            return error.InvalidArgument;
        }
    }
    const gemma3 = TensorPencil.models.gemma3;
    var lm = try gemma3.Model.load(arena, g);
    defer lm.deinit();
    var tok = try TensorPencil.tokenizer.Tokenizer.initFromGguf(arena, g);
    defer tok.deinit();
    llm.chat.applyTokenizer(&tok);
    llm.chat.setFamily(.gemma);
    // Render the model's OWN embedded chat_template (its image branch emits
    // <start_of_image>, expanded by ImageExpand.gemma3). Mirrors gemma4/qwen35:
    // interactive CUDA sessions go render-driven (strips prior-turn junk, no
    // hand-glue drift); the cpu/vulkan steppers (no resetCache) and the one-shot
    // --prompt/--image path keep the glue.
    setupChatTemplate(arena, g, &tok, system);

    // CUDA backend created up front (so the ViT can encode before the LLM
    // claims VRAM); null on cpu. Every weight pins resident (never streamed).
    const be_cuda = try llm.session.bringUpCuda(arena, backend, profile);
    defer if (be_cuda) |b| b.deinit();
    // Read weight bytes from the checkpoint FILE rather than faulting the
    // mapping; no-op unless read_mode is .pread (see session.useFileReads).
    llm.session.useFileReads(be_cuda, g);
    // Vulkan context created up front too (shared by the ViT and the LLM).
    const vk_ctx: ?*TensorPencil.gpu.Context = if (backend == .vulkan) try TensorPencil.gpu.Context.init(arena, io) else null;
    defer if (vk_ctx) |c| c.deinit();

    // Vision tower stays loaded for the whole session (--mmproj): --image
    // encodes up front (one-shot). The projected embeddings are injected
    // UNSCALED during prefill. On CUDA the tower runs device-side (GPU ViT)
    // and interactive @path.png mentions are supported; on Vulkan --image
    // runs the SigLIP blocks device-side too (gemma_vit_gpu).
    var mmg: ?TensorPencil.Gguf = null;
    defer if (mmg) |*mg| mg.deinit();
    var vit: ?TensorPencil.models.gemma_vit.Vit = null;
    defer if (vit) |*v| v.deinit();
    var vit_gpu: ?TensorPencil.models.gemma_vit_gpu.VitGpu = null;
    defer if (vit_gpu) |*v| v.deinit();
    if (mmproj_path) |mp| {
        mmg = try TensorPencil.Gguf.open(arena, io, mp);
        try requireVisionTower(&mmg.?, mp, stdout);
        vit = try TensorPencil.models.gemma_vit.Vit.load(arena, &mmg.?);
        if (vk_ctx != null) vit_gpu = try TensorPencil.models.gemma_vit_gpu.VitGpu.load(arena, &vit.?);
    }
    const img_chat: ?ImageChat = if (vit != null and be_cuda != null)
        .{ .gemma3 = .{ .vit = &vit.?, .be = be_cuda.?, .io = io } }
    else
        null;

    var img: ?TensorPencil.models.gemma_vit.Vit.Encoded = null;
    defer if (img) |*e| e.deinit(gpa);
    if (image_path) |ip| {
        const dec = try vips.loadRgb(gpa, ip);
        defer gpa.free(dec.pixels);
        const t_vit = Io.Clock.real.now(io).nanoseconds;
        img = if (be_cuda) |b|
            try TensorPencil.models.gemma_vit_cuda.encode(&vit.?, b, io, gpa, dec.pixels, dec.width, dec.height)
        else if (vk_ctx) |c|
            try vit_gpu.?.encode(c, io, gpa, dec.pixels, dec.width, dec.height)
        else
            try vit.?.encode(io, gpa, dec.pixels, dec.width, dec.height);
        const dev = if (be_cuda != null or vk_ctx != null) "gpu" else "cpu";
        const vit_s = @as(f64, @floatFromInt(Io.Clock.real.now(io).nanoseconds - t_vit)) / 1e9;
        try stdout.print("[image {d}x{d} -> {d} tokens; vit {d:.1}s ({s})]\n", .{ dec.width, dec.height, img.?.grid_w * img.?.grid_h, vit_s, dev });
        try stdout.flush();
    }

    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(gpa);
    // Gemma prompts begin with a single BOS ({{ bos_token }} in the template).
    if (tok.specialId("<bos>")) |bos| try ids.append(gpa, bos);
    // Rows before the image block, and the block's soft-token count, the
    // one-shot prefill interleaves text / image / text around them.
    var n_pre: usize = 0;
    var n_img: usize = 0;
    if (img) |*e| {
        n_img = e.grid_w * e.grid_h;
        try tok.encode(gpa, "<start_of_turn>user\n", &ids);
        n_pre = try llm.chat.appendGemmaImage(&tok, gpa, n_img, &ids);
        try tok.encode(gpa, prompt.?, &ids);
        try tok.encode(gpa, "<end_of_turn>\n", &ids);
        try llm.chat.openAssistant(&tok, gpa, &ids);
    } else {
        try llm.chat.appendSystem(&tok, gpa, system, &ids);
        if (prompt) |p| {
            try llm.chat.appendUser(&tok, gpa, p, &ids);
            try llm.chat.openAssistant(&tok, gpa, &ids);
        }
    }

    try stdout.print("[{s} backend, gemma3 {d}L, {d} prompt tokens, ctx window {d}, max {d} new/turn, temp {d:.2}, seed {d}]\n", .{
        @tagName(backend), lm.cfg.n_layers, ids.items.len, opts.max_context, opts.max_new_tokens, opts.sampling.temperature, opts.seed,
    });
    if (prompt == null) {
        try stdout.writeAll("[interactive chat: Enter sends, Shift- or Alt-Enter adds a line, /exit or Ctrl-D quits]\n");
        if (img_chat != null) try stdout.writeAll("[attach images with @path.jpg / @\"path with spaces.png\" (png/jpeg/webp/gif/tiff), anywhere in a message]\n");
    }
    try stdout.writeAll("\n");
    try stdout.flush();

    const cap = try capacityPlan(opts, prompt, ids.items.len, false);
    if (profile) {
        TensorPencil.prof.reset();
        TensorPencil.prof.enabled = true;
    }
    defer if (profile) TensorPencil.prof.report(stdout) catch {};

    const dev: llm.session.Devices = .{ .cu_be = be_cuda, .vk_ctx = vk_ctx };
    const Spec = llm.session.UniformSpec(
        gemma3.Model,
        gemma3.CpuModel,
        TensorPencil.models.gemma3_cuda.CudaLM,
        TensorPencil.models.gemma3_gpu.VulkanLM,
    );
    const prefiller: llm.session.ImagePrefiller(TensorPencil.models.gemma_vit.Vit.Encoded) = .{
        .img = if (img) |*e| e else null,
        .n_pre = n_pre,
        .n_img = n_img,
        .ids = ids.items,
    };
    // On Vulkan there is no CUDA backend, so img_chat is already null (interactive
    // @image is CUDA-only), the driver passes it uniformly.
    const driver: SimpleDriver = .{ .tok = &tok, .io = io, .gpa = gpa, .ids = &ids, .opts = opts, .stdout = stdout, .prompt = prompt, .img_chat = img_chat };

    const t_init = Io.Clock.real.now(io).nanoseconds;
    const res = try llm.session.run(Spec, dev, backend, &lm, ids.items.len, prefiller, driver, io, gpa, cap, stdout);
    const setup_s = @as(f64, @floatFromInt(res.t0 - t_init)) / 1e9;
    const elapsed_s = @as(f64, @floatFromInt(Io.Clock.real.now(io).nanoseconds - res.t0)) / 1e9;
    try llm.session.printSummary(stdout, prompt != null, res.n, setup_s, elapsed_s, res.stats, res.timing);
    try stdout.flush();
}

fn runGemma4(
    arena: std.mem.Allocator,
    gpa: std.mem.Allocator,
    io: Io,
    g: *const TensorPencil.Gguf,
    backend: BackendKind,
    image_path: ?[]const u8,
    mmproj_path: ?[]const u8,
    vision_budget: usize,
    prompt: ?[]const u8,
    system: ?[]const u8,
    opts: llm.engine.Options,
    profile: bool,
    stdout: *Io.Writer,
) !void {
    if (image_path != null) {
        if (mmproj_path == null) {
            try stdout.writeAll("--image requires --mmproj <mmproj.gguf> (the vision embedder ships separately)\n");
            try stdout.flush();
            return error.InvalidArgument;
        }
        if (prompt == null) {
            try stdout.writeAll("--image is one-shot (needs --prompt); for interactive gemma4 vision, drop the --image flag and use @path.png mentions in the chat instead\n");
            try stdout.flush();
            return error.InvalidArgument;
        }
    }
    const gemma4 = TensorPencil.models.gemma4;
    var lm = try gemma4.Model.load(arena, g);
    defer lm.deinit();
    // Size the LLM's image-prefill scratch + LOCAL KV ring for the vision token
    // budget (a bidirectional image block prefills in one pass). Default (280)
    // stays lean; a bigger --vision-budget grows these buffers accordingly.
    if (vision_budget != 0) lm.cfg.image_budget = vision_budget;
    var tok = try TensorPencil.tokenizer.Tokenizer.initFromGguf(arena, g);
    defer tok.deinit();
    llm.chat.applyTokenizer(&tok);
    llm.chat.setFamily(.gemma4);
    const ct: ?llm.chat_template.ChatTemplate = if (g_canonical_template)
        llm.chat_template.ChatTemplate.fromSource(arena, llm.chat_template.ChatTemplate.gemma4_canonical_src) catch null
    else
        llm.chat_template.ChatTemplate.fromGguf(arena, g) catch null;
    setupChatTemplateWith(arena, ct, &tok, system);

    // CUDA backend created up front so the vision embedder can encode
    // device-side (the LLM claims VRAM after). Null on cpu. A 0 budget pins the
    // whole model resident (the 12B Q4_0 fits the 3090).
    const be_cuda = try llm.session.bringUpCuda(arena, backend, profile);
    defer if (be_cuda) |bb| bb.deinit();
    // Read weight bytes from the checkpoint FILE rather than faulting the
    // mapping; no-op unless read_mode is .pread (see session.useFileReads).
    llm.session.useFileReads(be_cuda, g);
    const vk_ctx: ?*TensorPencil.gpu.Context = if (backend == .vulkan) try TensorPencil.gpu.Context.init(arena, io) else null;
    defer if (vk_ctx) |c| c.deinit();

    // Vision embedder (--mmproj), dispatched by clip.vision.projector_type:
    //   "gemma4uv" -> shallow "unified" embedder (12B; no ViT blocks), runs
    //     device-side on CUDA (host on cpu).
    //   "gemma4v"  -> full SigLIP tower (31B); CPU forward for now (a CUDA
    //     encoder is a follow-up), even under --backend cuda where the LLM is
    //     still device-resident.
    // --image encodes up front (one-shot); the embeddings inject UNSCALED at
    // prefill. Both towers expose the same {embeds, grid_w, grid_h} contract, so
    // the downstream prefill/interleave is projector-agnostic.
    const ImgEmbeds = struct { embeds: []f32, grid_w: usize, grid_h: usize };
    var mmg: ?TensorPencil.Gguf = null;
    defer if (mmg) |*mg| mg.deinit();
    var vit_uv: ?TensorPencil.models.gemma4_vit.Vit = null;
    defer if (vit_uv) |*v| v.deinit();
    var vit_v: ?TensorPencil.models.gemma4v_vit.Vit = null;
    defer if (vit_v) |*v| v.deinit();
    var proj_v = false;
    if (mmproj_path) |mp| {
        mmg = try TensorPencil.Gguf.open(arena, io, mp);
        try requireVisionTower(&mmg.?, mp, stdout);
        const pt = mmg.?.getStr("clip.vision.projector_type") orelse return error.UnknownModelConfig;
        if (std.mem.eql(u8, pt, "gemma4v")) {
            proj_v = true;
            vit_v = try TensorPencil.models.gemma4v_vit.Vit.load(arena, &mmg.?);
            if (vision_budget != 0) vit_v.?.cfg.max_tokens = vision_budget;
        } else {
            vit_uv = try TensorPencil.models.gemma4_vit.Vit.load(arena, &mmg.?);
        }
    }
    var img: ?ImgEmbeds = null;
    defer if (img) |e| gpa.free(e.embeds);
    if (image_path) |ip| {
        const dec = try vips.loadRgb(gpa, ip);
        defer gpa.free(dec.pixels);
        // Debug: TP_VIT_DUMP=<path.png> writes the EXACT letterboxed image the
        // gemma4v tower ingests (to confirm it sees the whole image, not a crop).
        // std.posix.getenv is gone; we link libc, so use getenv directly.
        if (proj_v) if (getenv("TP_VIT_DUMP")) |dp_c| {
            const dp = std.mem.span(dp_c);
            const pp = try vit_v.?.preprocessedRgb(gpa, dec.pixels, dec.width, dec.height);
            defer gpa.free(pp.pixels);
            var png: std.ArrayList(u8) = .empty;
            defer png.deinit(gpa);
            try TensorPencil.image.encodePngRgb(gpa, &png, pp.pixels, pp.width, pp.height);
            try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = dp, .data = png.items });
            try stdout.print("[vit input dumped to {s}: {d}x{d} (source {d}x{d})]\n", .{ dp, pp.width, pp.height, dec.width, dec.height });
            try stdout.flush();
        };
        const t_vit = Io.Clock.real.now(io).nanoseconds;
        const on_gpu = be_cuda != null or vk_ctx != null;
        if (proj_v) {
            const e = if (be_cuda) |bb|
                try TensorPencil.models.gemma4v_vit_cuda.encode(&vit_v.?, bb, io, gpa, dec.pixels, dec.width, dec.height)
            else if (vk_ctx) |c|
                try TensorPencil.models.gemma4v_vit_gpu.encode(&vit_v.?, c, io, gpa, dec.pixels, dec.width, dec.height)
            else
                try vit_v.?.encode(io, gpa, dec.pixels, dec.width, dec.height);
            img = .{ .embeds = e.embeds, .grid_w = e.grid_w, .grid_h = e.grid_h };
        } else {
            const e = if (be_cuda) |bb|
                try TensorPencil.models.gemma4_vit_cuda.encode(&vit_uv.?, bb, io, gpa, dec.pixels, dec.width, dec.height)
            else if (vk_ctx) |c|
                try TensorPencil.models.gemma4_vit_gpu.encode(&vit_uv.?, c, io, gpa, dec.pixels, dec.width, dec.height)
            else
                try vit_uv.?.encode(io, gpa, dec.pixels, dec.width, dec.height);
            img = .{ .embeds = e.embeds, .grid_w = e.grid_w, .grid_h = e.grid_h };
        }
        const vit_s = @as(f64, @floatFromInt(Io.Clock.real.now(io).nanoseconds - t_vit)) / 1e9;
        try stdout.print("[image {d}x{d} -> {d} tokens; vit {d:.1}s ({s})]\n", .{ dec.width, dec.height, img.?.grid_w * img.?.grid_h, vit_s, if (on_gpu) "gpu" else "cpu" });
        try stdout.flush();
    }

    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(gpa);
    // Gemma 4 prompts begin with a single BOS.
    if (tok.specialId("<bos>")) |bos| try ids.append(gpa, bos);
    // Rows before the image block, and the block's token count, the one-shot
    // prefill interleaves text / image / text around them.
    var n_pre: usize = 0;
    var n_img: usize = 0;
    if (img) |*e| {
        n_img = e.grid_w * e.grid_h;
        try tok.encode(gpa, "<|turn>user\n", &ids);
        try ids.append(gpa, tok.specialId("<|image>") orelse return error.MissingImageToken);
        n_pre = ids.items.len;
        // Placeholder rows (overwritten by prefillImage; keep ids aligned with
        // cache rows). The id is immaterial to the forward.
        try ids.appendNTimes(gpa, tok.pad, n_img);
        try ids.append(gpa, tok.specialId("<image|>") orelse return error.MissingImageToken);
        try tok.encode(gpa, prompt.?, &ids);
        try tok.encode(gpa, "<turn|>\n", &ids);
        try llm.chat.openAssistant(&tok, gpa, &ids);
    } else {
        try llm.chat.appendSystem(&tok, gpa, system, &ids);
        if (prompt) |p| {
            try llm.chat.appendUser(&tok, gpa, p, &ids);
            try llm.chat.openAssistant(&tok, gpa, &ids);
        }
    }

    try stdout.print("[{s} backend, gemma4 {d}L, {d} prompt tokens, ctx window {d}, max {d} new/turn, temp {d:.2}, seed {d}]\n", .{
        @tagName(backend), lm.cfg.n_layers, ids.items.len, opts.max_context, opts.max_new_tokens, opts.sampling.temperature, opts.seed,
    });
    if (prompt == null) {
        try stdout.writeAll("[interactive chat: Enter sends, Shift- or Alt-Enter adds a line, /exit or Ctrl-D quits]\n");
    }
    try stdout.writeAll("\n");
    try stdout.flush();

    const cap = try capacityPlan(opts, prompt, ids.items.len, false);
    if (profile) {
        TensorPencil.prof.reset();
        TensorPencil.prof.enabled = true;
    }
    defer if (profile) TensorPencil.prof.report(stdout) catch {};

    // CUDA backend + pinning were set up front (before the vision encode).
    const dev: llm.session.Devices = .{ .cu_be = be_cuda, .vk_ctx = vk_ctx };
    const Spec = llm.session.UniformSpec(
        gemma4.Model,
        gemma4.CpuModel,
        TensorPencil.models.gemma4_cuda.CudaLM,
        TensorPencil.models.gemma4_gpu.VulkanLM,
    );
    const prefiller: llm.session.ImagePrefiller(ImgEmbeds) = .{
        .img = if (img) |*e| e else null,
        .n_pre = n_pre,
        .n_img = n_img,
        .ids = ids.items,
    };
    // Interactive @image (prompt == null): the render-driven loop encodes each
    // mentioned image on the resident vision tower and splices the embeds in at
    // the placeholder rows (one-shot --image uses the prefiller above instead).
    const img_chat: ?ImageChat = if (prompt == null and be_cuda != null and (vit_uv != null or vit_v != null))
        .{ .gemma4 = .{
            .uv = if (vit_uv) |*u| u else null,
            .v = if (vit_v) |*v| v else null,
            .be = be_cuda.?,
            .io = io,
        } }
    else
        null;
    if (prompt == null and img_chat != null)
        try stdout.writeAll("[attach images with @path.jpg / @\"path with spaces.png\" (png/jpeg/webp/gif/tiff), anywhere in a message]\n");
    const driver: SimpleDriver = .{ .tok = &tok, .io = io, .gpa = gpa, .ids = &ids, .opts = opts, .stdout = stdout, .prompt = prompt, .img_chat = img_chat };

    const t_init = Io.Clock.real.now(io).nanoseconds;
    // gemma4 ignores --vram-budget (it always pins the whole model), so pass 0.
    const res = try llm.session.run(Spec, dev, backend, &lm, ids.items.len, prefiller, driver, io, gpa, cap, stdout);
    // On a CUDA backend the device breakdown is the useful one; the `defer`
    // above only covers the CPU profiler (which stays empty on cuda/zig-cuda).
    if (profile) if (be_cuda) |be| {
        llm.session.printCudaProfile(stdout, be) catch {};
        stdout.flush() catch {};
    };
    const setup_s = @as(f64, @floatFromInt(res.t0 - t_init)) / 1e9;
    const elapsed_s = @as(f64, @floatFromInt(Io.Clock.real.now(io).nanoseconds - res.t0)) / 1e9;
    try llm.session.printSummary(stdout, prompt != null, res.n, setup_s, elapsed_s, res.stats, res.timing);
    try stdout.flush();
}

fn runMuseGlimmer(
    arena: std.mem.Allocator,
    gpa: std.mem.Allocator,
    io: Io,
    g: *const TensorPencil.Gguf,
    backend: BackendKind,
    image_path: ?[]const u8,
    mmproj_path: ?[]const u8,
    prompt: ?[]const u8,
    system: ?[]const u8,
    opts: llm.engine.Options,
    profile: bool,
    stdout: *Io.Writer,
) !void {
    if (image_path != null) {
        if (mmproj_path == null) {
            try stdout.writeAll("--image requires --mmproj <mmproj.gguf> (the vision tower ships separately)\n");
            try stdout.flush();
            return error.InvalidArgument;
        }
        if (prompt == null) {
            try stdout.writeAll("--image is one-shot (needs --prompt); in interactive chat attach images with @path.png mentions instead\n");
            try stdout.flush();
            return error.InvalidArgument;
        }
    }
    const gemma4 = TensorPencil.models.gemma4;
    var lm = try gemma4.Model.load(arena, g);
    defer lm.deinit();
    var tok = try TensorPencil.tokenizer.Tokenizer.initFromGguf(arena, g);
    defer tok.deinit();
    llm.chat.applyTokenizer(&tok);
    llm.chat.setFamily(.muse_glimmer);
    const ct: ?llm.chat_template.ChatTemplate = llm.chat_template.ChatTemplate.fromGguf(arena, g) catch null;
    setupChatTemplateWith(arena, ct, &tok, system);

    const be_cuda = try llm.session.bringUpCuda(arena, backend, profile);
    defer if (be_cuda) |bb| bb.deinit();
    llm.session.useFileReads(be_cuda, g);
    const vk_ctx: ?*TensorPencil.gpu.Context = if (backend == .vulkan) try TensorPencil.gpu.Context.init(arena, io) else null;
    defer if (vk_ctx) |c| c.deinit();

    const ImgEmbeds = struct { embeds: []f32, grid_w: usize, grid_h: usize };
    var mmg: ?TensorPencil.Gguf = null;
    defer if (mmg) |*mg| mg.deinit();
    var vit: ?TensorPencil.models.muse_glimmer_vit.Vit = null;
    defer if (vit) |*v| v.deinit();
    var img: ?ImgEmbeds = null;
    defer if (img) |e| gpa.free(e.embeds);
    var n_pre: usize = 0;
    var n_img: usize = 0;
    var image_rows: std.ArrayList(usize) = .empty;
    defer image_rows.deinit(gpa);

    if (mmproj_path) |mp| {
        mmg = try TensorPencil.Gguf.open(arena, io, mp);
        try requireVisionTower(&mmg.?, mp, stdout);
        vit = try TensorPencil.models.muse_glimmer_vit.Vit.load(arena, &mmg.?);
        if (image_path) |ip| {
            const dec = try vips.loadRgb(gpa, ip);
            defer gpa.free(dec.pixels);
            const t_vit = Io.Clock.real.now(io).nanoseconds;
            const e = if (be_cuda) |bb|
                try TensorPencil.models.muse_glimmer_vit_cuda.encode(&vit.?, bb, gpa, dec.pixels, dec.width, dec.height)
            else if (vk_ctx) |c|
                try TensorPencil.models.muse_glimmer_vit_gpu.encode(&vit.?, c, gpa, dec.pixels, dec.width, dec.height)
            else
                try vit.?.encode(io, gpa, dec.pixels, dec.width, dec.height);
            img = .{ .embeds = e.embeds, .grid_w = e.grid_w, .grid_h = e.grid_h };
            const vit_s = @as(f64, @floatFromInt(Io.Clock.real.now(io).nanoseconds - t_vit)) / 1e9;
            try stdout.print("[image {d}x{d} -> {d} tokens; vit {d:.1}s ({s})]\n", .{
                dec.width, dec.height, e.grid_w * e.grid_h, vit_s, if (be_cuda != null or vk_ctx != null) "gpu" else "cpu",
            });
            try stdout.flush();
        }
    }

    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(gpa);
    if (img) |*e| {
        n_img = e.grid_w * e.grid_h;
        const active = llm.chat_template.active orelse {
            try stdout.writeAll("--image needs a chat template (this checkpoint shipped none)\n");
            try stdout.flush();
            return error.InvalidArgument;
        };
        var parts: std.ArrayList(llm.chat_template.Part) = .empty;
        defer parts.deinit(gpa);
        try parts.append(gpa, .{ .image = .{ .grid_w = e.grid_w, .grid_h = e.grid_h } });
        try parts.append(gpa, .{ .text = prompt.? });
        var msgs: std.ArrayList(llm.chat_template.Message) = .empty;
        defer msgs.deinit(gpa);
        if (system) |s| try msgs.append(gpa, .{ .role = .system, .content = s });
        try msgs.append(gpa, .{ .role = .user, .parts = parts.items });
        const grids = [_]llm.chat_template.Grid{.{ .grid_w = e.grid_w, .grid_h = e.grid_h }};
        const exp = llm.chat_template.ImageExpand.muse(&tok) orelse {
            try stdout.writeAll("image tokenizer specials are missing (<|patch|>, <|image_start|>, <|image_end|>)\n");
            try stdout.flush();
            return error.InvalidArgument;
        };
        const date = try llm.chat_template.currentDate(gpa, io);
        defer gpa.free(date);
        try active.renderIdsMM(&tok, gpa, .{
            .messages = msgs.items,
            .bos_token = llm.chat_template.bos,
            .eos_token = llm.chat_template.eos,
            .enable_thinking = llm.chat.enable_thinking,
            .reasoning_effort = llm.chat.templateReasoningEffort(),
            .current_date = date,
            .add_generation_prompt = true,
            .tools = llm.chat_template.tools,
        }, exp, &grids, &ids, &image_rows);
        try llm.chat.appendGenerationSuffixFor(&tok, gpa, llm.chat.enable_thinking, &ids);
        n_pre = image_rows.items[0];
    } else if (prompt) |p| {
        try appendOneShotPrompt(&tok, gpa, io, system, p, &ids);
    } else if (llm.chat_template.active == null) {
        try llm.chat.appendSystem(&tok, gpa, system, &ids);
    }
    try stdout.print("[{s} backend, muse-glimmer {d}L, {d} prompt tokens, ctx window {d}, max {d} new/turn, temp {d:.2}, seed {d}]\n", .{
        @tagName(backend), lm.cfg.n_layers, ids.items.len, opts.max_context, opts.max_new_tokens, opts.sampling.temperature, opts.seed,
    });
    if (prompt == null) {
        try stdout.writeAll("[interactive chat: Enter sends, Shift- or Alt-Enter adds a line, /exit or Ctrl-D quits]\n");
    }
    try stdout.writeAll("\n");
    try stdout.flush();

    const cap = try capacityPlan(opts, prompt, ids.items.len, false);
    if (profile) {
        TensorPencil.prof.reset();
        TensorPencil.prof.enabled = true;
    }
    defer if (profile) TensorPencil.prof.report(stdout) catch {};

    const dev: llm.session.Devices = .{ .cu_be = be_cuda, .vk_ctx = vk_ctx };
    const Spec = llm.session.UniformSpec(
        gemma4.Model,
        gemma4.CpuModel,
        TensorPencil.models.gemma4_cuda.CudaLM,
        TensorPencil.models.gemma4_gpu.VulkanLM,
    );
    const prefiller: llm.session.ImagePrefiller(ImgEmbeds) = .{
        .img = if (img) |*e| e else null,
        .n_pre = n_pre,
        .n_img = n_img,
        .ids = ids.items,
    };
    var img_chat: ?ImageChat = null;
    if (prompt == null and be_cuda != null) if (vit) |*v| {
        img_chat = .{ .muse_glimmer = .{ .vit = v, .be = be_cuda.? } };
    };
    if (prompt == null and img_chat != null)
        try stdout.writeAll("[attach images with @path.jpg / @\"path with spaces.png\" (png/jpeg/webp/gif/tiff), anywhere in a message]\n");
    const driver: SimpleDriver = .{ .tok = &tok, .io = io, .gpa = gpa, .ids = &ids, .opts = opts, .stdout = stdout, .prompt = prompt, .img_chat = img_chat };

    const t_init = Io.Clock.real.now(io).nanoseconds;
    const res = try llm.session.run(Spec, dev, backend, &lm, ids.items.len, prefiller, driver, io, gpa, cap, stdout);
    if (profile) if (be_cuda) |be| {
        llm.session.printCudaProfile(stdout, be) catch {};
        stdout.flush() catch {};
    };
    const setup_s = @as(f64, @floatFromInt(res.t0 - t_init)) / 1e9;
    const elapsed_s = @as(f64, @floatFromInt(Io.Clock.real.now(io).nanoseconds - res.t0)) / 1e9;
    try llm.session.printSummary(stdout, prompt != null, res.n, setup_s, elapsed_s, res.stats, res.timing);
    try stdout.flush();
}

/// Ceiling for the auto (no --max-context) window: bounds the up-front RoPE
/// table (rows x head_dim/2 x 2 f32, 64 MB at 128k for head_dim 128) and
/// the per-layer VA reservations. Physical VRAM, not this, is what actually
/// limits a session; pass --max-context to raise it.
const auto_context_cap: usize = 128 << 10;

/// The model's trained context length, falling back to the native Qwen3 window.
fn trainedContext(st: *const ModelFile) usize {
    return llm.model_file.trainedContext(st) orelse 32768;
}

/// KV-cache sizing for a session: the ceiling is the old fixed capacity
/// (one-shot request size, or the whole --max-context window for chat);
/// dynamic sessions commit only min(4096, prompt + 1) rows up front and grow
/// toward it. `fixed` forces initial == max (speculative decoding).
fn capacityPlan(opts: llm.engine.Options, prompt: ?[]const u8, n_prompt: usize, fixed: bool) !llm.engine.Capacity {
    const max = if (prompt == null) opts.max_context else try llm.engine.capacityFor(opts, n_prompt);
    if (fixed) return .{ .initial = max, .max = max, .kv_dtype = opts.kv_dtype };
    return .{
        .initial = @min(max, @max(n_prompt + 1, llm.kv_cache.initial_context)),
        .max = max,
        .kv_dtype = opts.kv_dtype,
    };
}

const BackendKind = llm.session.BackendKind;

/// A checkpoint opened from disk, either format, picked by its magic.
const ModelFile = TensorPencil.Container;

fn nextArg(args: []const [:0]const u8, i: *usize) ![]const u8 {
    i.* += 1;
    if (i.* >= args.len) return error.MissingArgument;
    return args[i.*];
}
