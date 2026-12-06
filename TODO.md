- Beers (`models/beers.zig`) renders on the CPU, CUDA and Vulkan. What is left, in order:
  - Shared device weights (`gpu/cuda/shared_weights.zig`) are CUDA only; Vulkan still
    holds two copies. The arbiter plans a queue start before the image model has adopted
    anything, so on a card where both engines fit only when counted once it reads
    contention and moves LLM layers it would then share. An LLM offloading a layer the
    image model also holds frees no VRAM, so its settle loop may offload more than needed.
  - The denoiser setup drops the trunk weights the device prefill just uploaded (as
    unpinned encoder weights), and step 1 uploads them again (~0.35 s at 2 MP).
  - A GUI render at 2 MP ran 2.95 s/step; the same host path here (`driver-probe`, chat
    LLM resident) runs 1.68. Unexplained, likely GPU contention on that run.
  - SenseNova's stochastic samplers now inject noise at `Session.noiseUnit` too (4 at
    1024 px, unit before); no render receipt for them yet.
  - The Normal schedule leaves cell-sized speckles at 2 MP (Euler, cfg 4, shift 3) where
    the reference schedule renders clean. Unchecked whether the reference's own loop
    on those sigmas does the same.
  - An activation dial (bf16 storage): at 512 px a zig-cuda forward is ~99 ms, 70 of it
    GEMMs at ~40 TFLOP/s, the rest `pad_bf16` (an f32 to bf16 copy per GEMM), norms and
    attention; bf16 activations remove the copies and halve the elementwise traffic.
  - Vulkan runs the same forward in ~139 ms, 0.31 s/step at cfg 4. At Beers' shapes the
    bf16 coop GEMM is 78 ms a forward (~37 TFLOP/s) against zig-cuda's 66 (`vk-gemm16-bench`
    against `gemm16-bench`). The kernel stages through registers two sub-slabs deep with a
    barrier every 32 of k; zig-cuda's pipe is cp.async 3-4 stages deep at k 64. With the
    padded slabs a third stage needs 56 KiB and k 64 per barrier 70, past NVIDIA's 48; a
    narrower wg tile (128x64) would fit either, at more A traffic. Measure before choosing.
  - The 8-warp fp8 coop GEMM keeps unpadded slabs at 48 KiB (the padded ones need 53).
    Unmeasured whether the 4-warp padded kernel beats it on the fp8 DiTs.
  - The quad-typed shared memory and the dense row-bounded store are spec-legal and pass
    `spirv-val`, but have only run on NVIDIA: run `lin-vk-test` and `vk-gemm16-bench` on
    the AMD and Intel boxes.
  - zig-cuda's narrow GEMMs (`co` 640 to 1024 at k 2560) leave SMs idle on any tile;
    a split-K arm would take them from ~14 to cuBLASLt's ~25 TFLOP/s.
  - `minimax_h3_vit_cuda.encode` still has its own tower; move it onto
    `minimax_h3_vit_dev` like Beers.
  - ggufy's GGUF (bf16, q4_k) and W4A8 conversions: name mapping, then `cond-diff` /
    `velocity-diff` against the bf16 file, since a quantized prefix can lose the prompt.
  - Images in chat: on the CPU an image is read (`forwardChat`), and a render after a chat
    turn, with or without history images, matches the reference's `chat(force_image)`.
    Left: the GUI route, a device prefill of image blocks (mRoPE plus bidirectional pad
    runs) in the Qwen3 chat steppers, and the processor's antialiased bicubic resize for
    an upload that is not a multiple of 32 px. The model does not write `boi` on its own:
    the trained routes are a forced block after the assistant header, or think mode, where
    the reference itself appends `boi` after `</think>`.
  - tp-gui's image tool is declared natively for Beers, which calls it as bare JSON;
    the call renders on Settings' image model. With the tool declared, Beers answers
    plain questions as JSON (`{"answer": "Paris"}`) and now and then calls it for a
    question; a system-prompt line asking for prose made both worse. Unmeasured: whether
    sampling (the reference's defaults, which are tp-gui's) instead of greedy changes
    either.
  - Beers' think mode can run away under greedy decoding with no repeat penalty (a
    pancake recipe thought past 3000 tokens, with the tool on or off).
  - The catalog offers Beers' LM as krea2's, Mage-Flow's and Fibo 2's Qwen3-VL-4B text
    encoder. It was retrained to draw; what it does to their conditioning is unmeasured
    (`cond-diff` against the stock encoder tells).
  - Thinking defaults on for every reasoning-capable model, so Beers thinks unless told
    not to; the reference defaults it off.
  - Studio: the size picker in cells of 16 px, kappa as a control, the 2048 px default.
  - Vulkan, editing (dual CFG at shift 6, cfg 6), think mode (the model writes a caption
    before the image) and SSG.
  - A LoRA sidecar, once a Beers LoRA exists to test against.
- MiniMax H3 / H3-Image, what is left:
  - The H3-Image trunk at 1024² int8 is 0.27 s/step against ComfyUI's 0.28. The GPU is
    busy 99% of a forward; what is left:
    - The modulation table is built on the device (`AdalnDevice`, `adaln_table`) except
      under a LoRA on an adaLN, which still takes ~23 ms a step on the host
      (`buildModTable` and its 58 MB upload). A device-side LoRA delta on the adaLN
      would close that.
    - `gated_add` (~9.5 ms, at bandwidth) only goes by folding `x += gate * y` into the
      out/fc2 GEMM epilogue, which needs the LoRA sidecar to add its delta gated too.
    - `rms_mod` (~12 ms) writes `t1` in f32 for the prep to re-read; folding the norm
      into the int8 prep (as `PrepLoad.silu_mul` folds the MLP product) removes a pass.
  - `lin_cuda.gemmPlanes` runs a fused weight as one GEMM; H3 uses it for qkv and fc1.
    MOSS-Image (qkv, up/gate), Qwen-Image 2.1 and Fibo 2 (qkv) still run row views one
    by one. Z-Image's qkv planes are unequal (GQA), which the kernel's one `p_split`
    does not take.
  - `--first-frame` does not anchor an H3 clip: frame 0 ignores the keyframe, with or
    without its condition noise, on the Ref2VA checkpoint, the only video one here.
    Unknown whether that checkpoint ignores keyframes or our keyframe path is wrong;
    ComfyUI with the same keyframe tells.
  - The GUI cannot render H3 (video) at all: `engine/diffuser.zig` only calls
    `Session.generate`, which returns `error.FamilyNotImplemented` for `.minimax_h3`. It
    needs a clip path (`Session.generateClip`) through driver, serve and client, with
    frames and audio out, before the menu entry and its backends and LoRAs do anything.
  - `loraFits` offers H3-Image a LoRA that also patches the PDD head bank
    (`final_layer.video_out`), which `DiT.attachLora` refuses with
    `error.UnsupportedLora`. Refuse it at scan time, or support the bank.
  - A PDD video checkpoint (a head bank on the runtime shift's grid) is refused by name.
  - The 40 GB bf16 H3-Image release has not been rendered.
- ComfyUI's int8 attention (`ops/sage_attn.zig`, `gpu/cuda/sage.zig`) covers head dim 128
  with more than 1024 keys only. comfy-kitchen takes 64-key tiles at 1024 keys or fewer (and
  at 512 or fewer unfused probabilities), an H4 rotation at 256 or fewer and an H64 one at
  head dim 64; those shapes run ordinary attention here, which is H3-Image below about
  1024², and Vulkan runs ordinary attention everywhere. Each new path needs its own case in
  `tools/gen_sage_attn_fixture.py` and a byte-exact check in `sage-attn-cuda-test`.
- Zig 0.17 port, what is left:
  - Four SPIR-V backend bugs to report upstream (Codeberg), each with a minimal repro: an
    access chain into a FIXED array at a comptime-known index is typed as a pointer to the
    array (our buffers are runtime arrays now, which avoids it; the well-typed-modules test
    in `gpu/context.zig` fails if it returns); an `@intCast` that changes only signedness
    emits no conversion, so a store, `/` or `%` on it is invalid (`convt1dCa` and
    `svdqValue` use `@bitCast`; `spv.typeErrors` counts them); a runtime-array buffer
    struct is emitted three times with Block on only one, and the unused copies are invalid
    for Vulkan (`spv.dropUnusedRuntimeArrayStructs` removes them; drop it once fixed);
    inline-asm `OpDecorate` on a variable is dropped without an error.
  - A native Windows build (redpc has only Zig 0.16): build.zig compiles the SPIR-V
    kernels as Compile steps again, which 0.16 could not do on a Windows host, and a
    Windows test run finds the pinned DLLs through a PATH entry that is relative to the
    build root.
  - Vulkan decode on gemma-4 12B q4_0 is within ~1.5% of the 0.16 build (it was 3.5%
    before `dual.zig`'s entry kept its body out of line); per-kernel GPU time is within
    1-2%, at the noise of `TP_VK_PROFILE`. Not chased further.
  - `NoContraction` on the f32 quant GEMVs (needed so a routed row equals its one-row
    GEMV bit for bit under 0.17) costs ~2.3% on that path (`vk-gemv-bench` f32 column).
- zig-cuda's fused attention (`kernels.buildFlashAttn`, `cuda-flash-attn-test [--bench]`),
  what is left. Each item is unmeasured:
  - Head widths past 128 still take the three-pass pipeline (SD1.5's 160, padded to 256)
    or the f32-band `opAttnTCFlash` (every VAE mid-block's single 512-wide head). A
    variant that splits the head across warps, or keeps O in shared, would cover them.
  - Krea2's f16 MLP chain under an f32 stream (`mlpPlan`, `chain16`) is still
    `.libs`-only, though the int8 GEMMs now write f16 on both arms.
  - zig-cuda fp8 decodes each weight to 16-bit per GEMM (Krea2 1024²: `dequant` 110 ms of
    a 2.5 s forward, 4.6%) and then runs the f16 GEMM at twice int8's matmul time. Keeping
    the decoded copy for pinned weights would trade 2x their VRAM for the 110 ms; unmeasured.
  - The diffusion pin reserve (`attn_scratch_budget` + margin, `[diff-vram] reserve=`)
    was sized for the three-pass scores plane, which `flash_attn` never allocates; the
    VAE's 512-wide head still uses that scratch. Sizing it from the path that runs would
    pin ~2 GB more weights on a card that cannot hold the whole model.
  - LLM prefill on zig-cuda keeps its own causal attention; `opAttnTCCausal` is the
    fused kernel's causal entry.
- weight dispatch (`dual_lin`, `lin_cuda` / `lin_gpu`, `conv_cuda` / `conv_gpu`), what is left:
  - the SD LoRA sidecar costs +12-16% per step on SDXL; ~9.5 ms/step of B side on SD1.5
    768² is not yet attributed between its GEMM, the `lo` bf16 pass and launch count.
    LoKr, DoRA and whole diffs, which it refuses, each have an exact runtime form (LoKr's
    kron is two reshaped GEMMs, DoRA a per-row or per-column scale computed at attach)
  - SenseNova's generation check cannot tell rounding-flip drift from a defect past a few
    layers on the 4-token canvas (BACKEND.md 2G). Mage-Flow's split (weight-only walk,
    noise magnitude, per-route emulation; BACKEND.md 2H) is the shape to move it onto.
  - Vulkan's fp8 coop GEMM is built with f16 accumulators unconditionally
    (`coopmat.coop_acc_h16`), while its f16-store sibling is gated on the device offering
    them (`coop_acc_f16`): Intel Alchemist offers f32/s32 only. Untested there.
  - `--vram-budget` on CUDA refuses a 72 MB allocation mid-forward on a 1024² krea2 int8
    render at 6, 10 and 16 GiB, intermittently at 16, with every unevictable entry pinned
    (~190) or an unconsumed prefetch (13): the pin claims leave the activations no room.
  - Vulkan's W8A16 (an explicit `--dit-act f16` / `--te-act f16` on int8) runs ~1.5x a
    W8A8 krea2 step: the f16 coop GEMM is 44-52 TF/s against int8's 77-90 (`vk-wo-bench`).
    The f16/bf16 coop GEMM's own rate (~50 of the card's ~71) is the lever; it is also
    61% of a 1024² Wan decode on Vulkan.
  - Vulkan's fused int8 prep at 25600 (four padded chunks) rotates twice, 242 GB/s on the
    3090 and 160 on the RX 6800 XT; it runs only under an explicit W8A8 on a 32B encoder.
  - `opMatmulIntWoF32` (W8A32) rotates the whole WEIGHT per GEMM through `rotate_fwht`,
    one thread per group, which spills its 256 floats to scratch.
  - Vulkan linears still re-cast and re-pad an operand that is already 16-bit
    (`coopGemmPad`); reading an aligned one directly is open.
  - The f16 weight-only integer routes (`*_wo16`, krea2's text fusion) have no checkpoint
    here that reaches them; only `lin-cuda-test` and `lin-vk-test` run them.
  - These real-model test files are gone from this machine and their tests skip: the
    `krea2CenterSemiraw_v10{Fp8,Int8,Int8-ASYM_W4A8_INT8,Int8-INT4_CONVROT_SR}` DiTs,
    `anim-q4k-calib.gguf`, `lpips_alex`, the two Anima int8/W4A8 conversions,
    `models/assets/minimax_h3_vae.safetensors`.
- LLM on Vulkan, against CUDA (Qwen3-4B q4_k 112 vs 131 tok/s decode):
  - decode is GEMV-bound (74% of GPU time) and the GEMVs match CUDA's back to back; what
    is left is each GEMV's ramp and drain between barriers, so the lever is the step's
    structure: silu_mul folded into the down GEMV (0.13 ms a token), more `independent`
    groups, or a persistent decode kernel. Design it before building it. The attention
    merge is 7 us a call.
  - prefill attention is scalar; a coopmat flash kernel is the lever. A block-quant
    prefill re-expands every weight to f16 per chunk (why the chunk is 2048).
  - every dense weight is cached twice (GEMV and coop layouts): a bf16 4B holds 16 GB.
  - the q8 decode GEMV is wired but off, and `OpSDot` alone would not turn it on
    (MEASURED: q8 trails the f32 route on the k-quants). A q8 kernel decoding in
    16-element units is what could change that.
- the one-thread-per-query `Backend.attn` kernel in its remaining callers (the DiT text
  fusion, anima, the embedders, the H3 VAE and audio encoder, CLIP), most of them
  non-causal, which `opAttnDecode` has no mode for
- activation precision: fp8 as a GEMM-input route (like W8A8) on cards with fp8 tensor
  cores is unbuilt
- mageflow: the Vulkan bf16 GEMM runs at 38 TFLOP/s against cuBLASLt's 52, and it
  is at its OWN ceiling, not being called badly (`anima-vk-bench` reports 36.8-40.2
  at every shape). Kernel work: tiling, double-buffering, swizzle. The same bench
  shows int8 at 72-75 TFLOP/s on the same card, so a `mage_flow_t2i_int8`
  checkpoint is the bigger practical win and needs no new code, just the file
- mageflow: Vulkan attention materializes an 856 MB scores plane at 1024x1024 and
  reads it twice (softmax table, then PV), ~31 GB a forward, which is why it is 25%
  of the step against the CUDA arm's 15% on cuDNN's fused kernel. Query banding
  would keep a tile in L2; the blocker is that the coopmat scores shader comes out
  of a SPIR-V builder with no query offset, unlike the f32 `attn_scores` elt kernel
  which already bands
- mageflow: the 64-row TEXT stream is 8% of the Vulkan GEMM time for 1.5% of the
  FLOPs, because m=64 leaves 24 workgroups on 82 SMs. Fusing q/k/v into one GEMM
  per stream triples the occupancy and reads the activation once instead of three
  times; the cost is concatenated weights, ~1.4 GB more VRAM, and dropping the
  zero-copy mapping
- mageflow: the DiT step is 1.22x slower than ComfyUI's (0.755 vs 0.621 s/step at
  1024x1024 cfg 5, interleaved on the same 3090). WHERE is not measured. Ruled out:
  the GEMM arm, since `--backend cuda` and `zig-cuda` time identically because
  `lin_cuda`'s `.bf16` route takes hand-PTX `opGemmBf16` on both. Two candidates for
  an isolation: the separate `opAddBiasRows` pass after every block GEMM, which
  ComfyUI folds into cuBLASLt's epilogue (an `opGemmBf16` that takes a real bias
  would remove ~10 GB/step of traffic, ESTIMATED not measured), and the per-block
  text q/k/v copies. The codec is not where to look: its warm decode ties ComfyUI's
  (49 ms at 1024x1024)
- VAE decode on Vulkan against CUDA (warm, 1024x1024, `generate --decode-bench`): SDXL 378
  vs 370 ms, SD1.5 327 vs 261, Z-Image 321 vs 260, krea2 182 vs 134, Qwen-Image 2.1 670
  vs 547, Mage-VAE 78 vs 47. Mage's Vulkan GEMMs are ~24 ms a decode against CUDA's ~9,
  many of them small-m, with ~37 ms of wall outside the GPU against CUDA's ~16. On CUDA the
  implicit-GEMM conv still takes only a 16-bit source with `ci % 32` and `co % 64`
  (Vulkan's takes f32 sources, `ci % 8` and any `co`), so the f32-chain VAEs (SDXL,
  Qwen-Image 2.1) and the 144/288-wide Wan 2.2 levels gather a patch there: about 80 ms
  of Qwen-Image 2.1's CUDA decode. An f32 source wants a cast pass to f16 ahead of the
  existing kernel (its epilogue already multiplies `act_div` back); any `co` wants
  zero-filled B rows past `co` and column-masked stores
- H3-Image VAE decode at 1024x1024: Vulkan 306 ms, CUDA 205 (they were 1278 and 280
  before its attention batched heads and its spatial tiles batched into one pass,
  `minimax_h3_vae.windowsFitting`). A smaller f16 coop tile for small-m GEMMs was
  measured and is not built: 32x32 won 25% while every window was its own GEMM (m=261),
  and lost 15% once they batched; Z-Image's encoder sends 9 ops through that GEMM. Worth
  revisiting only with a workload whose GEMMs stay small
- mageflow: the edit path has never run against Mage-Flow-EDIT (`mage_flow_edit_bf16` /
  `mage_flow_edit_int8_convrot`), which is not on this box
- mageflow: the VAE ENCODE side is still host-only (`mage_vae.encode`), which costs
  a fixed second or so per reference image on the edit path rather than per step.
  It shares the DiCo block and the 2 head blocks with decode, so the device arm is
  mostly assembled already; what it needs new is the `[3][h][w]` patch embed at
  stride 16 and the affine `LayerNorm2d` the head blocks use. Host on Vulkan too,
  for the same reason
- gpu: still per backend, and candidates for `kernels/dual.zig`: CUDA's block-quant decode
  GEMVs (warp-per-row dp4a/f16; Vulkan's are the dual ones), its attention and the GEMMs.
  CUDA keeps its own attention: the dual pair cost it 17% of qwen35 prefill, and 7% once
  the dual attention grouped its query heads (`attn_rows_g*`, CUDA's `attn_split_g` idea;
  Qwen3.5-9B q6_k pp 1578 vs 1694, interleaved, `qwen35_cuda.dual_kernels`). What is left
  of the 7% is unattributed between the attention and the GDN chunk.
- gpu: shared memory stays out of the Zig-emitted kernels until Vulkan stops hanging
  NVIDIA on workgroup memory. That blocker is what keeps `qk_rmsnorm_par` alive for
  the one-row decode norm, and what parks the LLM's `normWide` on the 3-pass chain:
  splitting a wide row across subgroups needs a cross-subgroup reduce. MEASURED, so
  don't retry it as-is at one row: a subgroup-per-row `normWide` is 32 lanes on one
  multiprocessor and costs 6% of decode (30.9 -> 29.0 tok/s, 8B q8_0)
- fp8 W8A8 for text encoders, to make it their default too: `Use.encoder` pins fp8 to
  weight-only because W8A8 is unmeasured on a conditioning pass. Measure on an sm_89+ card
  (gen) with an fp8 encoder (Krea2's Qwen3-VL 4B fp8, CLIP, the SenseNova prefix): the
  conditioning against the bf16 encoder's (`cond-diff`) under each mode, against the
  perturb floor, then a render A/B. Watch for the outlier channels that made int8 W8A8 lose
  conditioning (SenseNova, H3's 32B encoder); e4m3's range may hold them where per-token
  int8 could not. If it holds, a `--te-fp8-gemm` dial beside `--te-int-gemm`
- fp8 W8A8 is the denoiser default on sm_89+ (`--dit-fp8-gemm weight_only` opts out); text
  encoders and LLMs keep fp8 weight-only, unmeasured there. Measured on a PRO 6000, Krea2 Turbo 1024²: zig-cuda 816 -> 352 ms a forward, the cuDNN arm 585 -> 357;
  velocity vs the bf16 source 0.118 weight-only, 0.108 W8A8 (noise floor 5.7e-2 against
  weight-only's 1.5e-3); render vs bf16 30.8 dB weight-only, 29.5 dB W8A8. The int8 convrot
  file of the same model measures 0.027 and 34.4 dB at the same speed
- int4 convrot on sm_8x still runs W4A4, whose arithmetic adds about as much velocity
  error as the int4 weight itself (Krea2 Turbo on the PRO 6000: 0.21 vs the weight's 0.23,
  W4A8 adds 0.018). Measure the 3090's W4A4 against `i4_i8` there for speed and error
  (`diffusion-profile --ab s4` needs the inverse knob) and decide whether W4A8 should be
  the default everywhere. GGUF `--dit-gguf-gemm int4` (`blockq_i4`) is still the s4 GEMM
  on every card, slow on sm_120
- NVFP4 on Blackwell: W4A4 is the denoiser default, W4A8 and weight-only by `--dit-fp4-gemm`.
  Open: the nvf4 GEMM
  reaches 1.64x s8 of the mma's 2x, so profile its scale loads (12 global u32 per k64 step)
  against staging them through shared; SVDQuant fp4 on the same mma; cuBLASLt's block-scaled
  fp4 GEMM for the `cuda` arm; text encoders under W4A8/W4A4; MXFP4/MXFP8 files are unread
  (MXFP4 would take `kind::mxf8f6f4` with ue8m0 scales for a true fp4 x e4m3 W4A8)
- begin filling in holes in the capabilities grid (BACKEND.md)
- preview: `taef2_decoder` (Flux 2's TAESD, GroupNorm in its middle blocks) is refused until
  the TAEHV adapters have a device GroupNorm. TAEHV still decodes a box-shrunk latent, which
  gridded TAESD's previews; unmeasured for TAEHV. On Vulkan the TAESD block's residual add
  is still its own pass (~1.5 ms of a ~21 ms 1024x1024 decode): `coopmat.ConvGemm` has no
  binding left for the residual in the shared 4-buffer layout
- even a tiny bit of offloading of gemma4 31b is extremely slow
- vulkan diffusion pinning (`gpu/weight_pin.zig`): validate on the AMD and Intel boxes, a
  `--vram-budget` render against the fit render, byte-identical. RADV's and Intel's
  `VK_EXT_memory_budget` numbers feed `pin_floor` and are unchecked there
- diffusion: cfg lockstep (`models/cfg_lanes.zig`) covers SD1.5/SDXL, krea2, Z-Image, Anima,
  Mage-Flow and Fibo 2. Every other family runs two forwards per step and streams each weight
  twice under a budget: moss_image, qwen_image21 (target pass), fibo, sensenova (canvas pass),
  minimax_h3_image. Per family: name the state carried between blocks as `Workspace.lane_fields`,
  wrap each block in `ls.each`, read buffers off the workspace at each call (a copied handle
  struct goes stale when a lane swaps), add `initLane` / `laneBytes` (`cfg_lanes.laneBytes`) /
  `forwardLanes`, wire `predict*` like krea2's `predictRaw`, report the largest block's weight
  bytes as `Denoiser.lane_block` (`cfg_lanes.weightBytes`), run a stage once when its inputs are
  the same for every lane (Z-Image's and Fibo 2's noise refiners), and gate with
  `cfg-lockstep-test <ckpt> --text-encoder P [--negative T]` on both backends
- diffusion: Z-Image refuses cfg (`error.CondLengthMismatch` in `Session.denoiser`) when the prompt
  and the negative pad to different 32-row caption buckets, so a short negative against a long
  prompt cannot render. Check what ComfyUI does (separate passes with their own image positions,
  or a repeat to a common length) and match it; if each lane keeps its own positions, lockstep's
  shared noise refiner must become per lane (`img_d` a lane field)
- diffusion: `auto` cfg lockstep is taken only when the denoiser streams, but on Z-Image it also
  saves the second noise-refiner pass (fit case CUDA 2.314 -> 2.230 s/step, Vulkan 13.70 -> 13.21,
  one ABC/CBA pass; Fibo 2 likewise, CUDA 1.405 -> 1.370, Vulkan 3.130 -> 3.070). Let `auto`
  take lockstep in the fit case for a family whose lockstep skips work, when the lane fits
- diffusion: `cfg_lanes.weightBytes` sizes a block from the checkpoint's bytes, but Vulkan decodes
  int4 convrot to int8 at upload, so a Vulkan int4 block (krea2 int4: reported 207 MB) holds about
  twice that. Harmless on krea2, where the four-weight window already covered it (measured), but
  `weight_pin.lockstepRoom` can come out short for an int4 family whose block outgrows the window on
  Vulkan. Size a weight as the backend stores it. Unmeasured
- diffusion: the first image's arm reserve does not count the lockstep lane, so Vulkan SDXL 1024
  at 5 GiB demotes 34 pins over steps 1-2 (CUDA 0). Check a second image at the same size arms
  without demotions
- diffusion: `--vram-budget min` keeps no streaming window, so lockstep saves nothing there and
  a cfg step streams the denoiser twice (CUDA SDXL 1024: 1.15 s/step vs 0.27 fit). A one-block
  window under `min` would let lockstep halve it
- diffusion: `residencyNeed` plans a working set measured under a budget as
  `expectedWorkingSet` at the unbudgeted cap, adding back the whole cap difference, so under
  budgets below 8 GiB it over-plans by up to that gap when the scratch did not fill the cap
  (CUDA SDXL 1024: 616 MB measured, 800 planned at a 7.3 GiB grant). Note the bytes each cap
  site actually cut (CUDA opAttnTCBatched and the rect path, dit_gpu, attn_gpu,
  minimax_h3_vae_gpu) and add back only those
- diffusion: the H3 clip loop's arm, high-water reset and `replanDenoiserPin` are unmeasured
  (need more than an 18G cap)
- tp-gui: the shared-card handover is checked only with chat and image in turn (driver-probe
  `--step`); a chat turn sent mid-image (the arbiter's split arm) and families other than SDXL
  are unmeasured
- gui: the VRAM meter's DiT segment is `memTagUsed(.dit)` (pins plus the streaming window
  and deferred frees), so under a squeeze it still moves ~0.7 GB within each step. Draw
  `pinnedWeightBytes` solid and the rest as a "streaming" band
- cond noise: a trajectory axis (noise varying over the denoising steps; high sigma sets
  composition, low sigma texture). Needs a per-step re-upload on each device session
  (5 families x 2 backends), or `Cond.Schedule` with K buckets at K sessions' worth of
  fused text
- cond noise: multiplicative mode (`x *= 1 + sigma*u`). Stays nearer the manifold but
  gives up the ray property
- cond noise: a saved curve library and a curve-shape sparkline are unwired
- act steer: the client sends one saved `act_dirs` to every host, and a remote host drops
  any it did not derive, so a steer derived on remote host A works on A only and a local
  path on no remote host. Better: the client remembers which host derived the file and
  sends `act_dirs` only there (`Hosts.postSettingsTo`)
- act steer: `pipeline.generateOnce` refuses a direction file whose size is not this
  krea2's blocks x features (`error.ActDirsShape`) with no test; it needs a krea2 session,
  so a gated real-model check; now also reachable from chat-model renders, which carry
  the saved act steer. And the diffuser renders unsteered (a warning) when an
  `act_dirs` file fails to load but fails the whole render on `ActDirsShape`: pick one
- cond steer: terms whose directions overlap partly cancel where their signs oppose. The
  engine logs the overlap; orthogonalizing terms against each other would fix the
  magnitudes at the cost of order-dependence
- act steer moves global attributes and cannot place an object: the capture averages the
  residual over image tokens and the apply adds one vector to every token, so neither end
  carries position. A `moon` direction shifts time of day instead of drawing a moon.
  Per-token placement is the fix and it is a much larger change. The health check is the
  cosine between directions for UNRELATED concepts against a random-direction control:
  near the 1/sqrt(features) floor means the derive is separating concepts, high means it
  has collapsed onto one axis again
- cond noise: the krea2 tap sweep says the DiT leans on the DEEP encoder taps (2.6x the
  effect of the shallow ones at a mirrored budget, BACKEND.md 2K). Turn that into a TE
  quantization budget: quantize taps 0-3 harder than 8-11 and check the render against
  the dense encoder on an INTERMEDIATE (the conditioning), not on an image
- cond noise: text-encoder WEIGHT noise is the other half and a different feature -- it
  would ride the existing block-quant kernels rather than a host buffer, and it answers
  the encoder's quantization budget directly
- there's no good visiblity of "how much of the model is in vram" for either side
- llm weight noise (`--weight-noise`, BACKEND.md 6) is unwired on k2-horizon's stepper,
  the dequant-to-f16 fallback (the batched route for q4_0 and iq4_nl),
  `opGemvQuantQ8Batch`, and the fp8/bf16/int8-convrot GEMMs
- llm weight noise: the interesting use is not diversity but UNCERTAINTY. Sample
  one token k times under independent perturbations: a lead that survives is
  redundantly encoded (the model knows it), one that flips is riding a few fragile
  weights (a guess). Logit entropy cannot tell confidently-right from
  confidently-wrong; this can, in principle. Needs a k-sample harness and a
  calibration set to know whether it actually correlates with hallucination
- llm weight noise: sweep the curve against factual recall vs grammar on a real
  benchmark to turn it into a quant error-budget oracle (how much scale precision
  an arch tolerates, PER DEPTH, measurable before writing a new format's kernel).
  The placement result (BACKEND.md 6) says the useful output is a sigma-vs-depth
  tolerance profile, not one number, and it suggests mixed-precision quantization
  should follow that profile rather than ggml's fixed early-layer bump. Everything
  measured so far is single prompts eyeballed, not a curve
- llm prefill: port `buildMmqPipeQ1_0`'s cp.async double-buffered pipeline to the
  UNPACKED variants of `buildMmqPipeQ4K` (q5_k, iq4_xs), leaving q4_k/q6_k on the
  single-buffered path. `TP_MMQ_NOSTAGE` measures the ceiling: exposed A-staging is
  worth 0% on q4_k (raw copy), 12% on q5_k, 30% on iq4_xs, and q1_0's own header
  records 65.0 -> 86.9 TOPS for the same rewrite. ~10% end-to-end on a q5_k model
- llm prefill: q6_k's MMQ pipe is correct but measures ~1.0x against dequant+f16, so
  `mmqPipeFaster` leaves it off. It is the only k-quant still on the f16 route. Worth
  retrying with PLAIN s8 staging, the lever that took q5_k/iq4_xs from ~32 to ~68 TOPS
- safetensors chat models (`llm/model_file.zig`), what is left:
  - vision: an HF Qwen3.5 file carries its own `model.visual.*` tower, which nothing reads;
    only a separate mmproj GGUF gives it eyes.
  - the embedding table stays resident at the file's width (bf16, 2 GB for Qwen3.5 9B
    against 0.8 GB for the Q6_K GGUF's), though a decode step reads one row of it.
  - the HF file's MTP layers (`mtp.*`) are unused.
  - qwen3 is recognized only as a `qwen3.Config.detect` preset (theta is in no tensor), so
    an 8B/14B/32B Qwen3 safetensors is not offered; qwen35 sizes are labelled only for the
    two `model_file.sizeLabel` verified (9B, 27B).
  - Vulkan's dense fp8 GEMV (`gemv_partial`, `WCode.f8`) still runs one k a pass; the int8
    arm went from 131 to 67 us a linear at 8 k a pass. Unmeasured for fp8.
  - `act_rot_direct` (17 us a call on the 3090, 12% of a Vulkan int8 decode) could compute
    four outputs a thread from one read of x.
- serve privacy, what `wire.Content`, `serve/log.zig` and its taint scan leave uncovered:
  - the engine's other files (`chat.zig`, `diffuser.zig` and its `gen:` progress forwarder,
    `driver.zig`, `scan.zig`) still log through `std.log` with `{s}`, outside the audit, the
    source scan and the taint check; moving them onto `serve/log.zig` means vouching for or
    rewriting about 60 `{s}` sites
  - engine-internal user text (`chat.Message`, `diffuser.GenImage.prompt/req_negative`,
    `Driver.pending_submit`/`conv_system`) is still plain `[]u8`
  - `wire.SteerSpec.text` (a fixed `[96]u8` a user types) and the `RenderParams` holding it
    still print under `{any}`
  - nothing catches a `format` method that prints user text, or `log.safe` around user
    text, off the paths the canary suites drive
  - `act_derive` is not in the host canary test: its failure path logs at `err`, which
    fails any test
- hosts: the scheduler places at enqueue and never moves a job afterwards, so a host that
  dies with pending work fails it rather than re-placing it. `chat_contention` and the
  cold-start step cost are assumed figures with no measurement behind them
- hosts: two local hosts share one card with two arbiters that only see each other as
  "others hold" (a 31B chat model beside a diffusion pipeline prefilled at 1 tok/s), so a
  second local host is for a second card or a small model until the scheduler weighs VRAM
- hosts: a non-NVIDIA host's busy figure is THIS PROCESS's, not the whole card's, so another
  program's work on a shared GPU is invisible; i915's counter overshoots (107%) and is clamped
- remote hosts: the token sits in the settings file in plaintext (a `token_file` per host,
  or a keychain shim, would move it); no `--idle-exit`; one client at a time; nothing
  removes a model file from a host
- studio Expand mode (the LLM writes the middle of the prompt from an idea), what is left.
  Every layer is in, from `chat.Session.complete` to the studio composer; checked by
  `chat-probe --complete`, `serve-probe --complete [--cancel]`, `hosts-probe --expand`
  and `ui-probe --studio --expand [--click]`.
  - not yet driven in the running app: the composer's clicks were checked through
    `ui-probe`, the queue and the hosts through `hosts-probe`, never the two together.
  - the first Vulkan `--complete` run on Qwen3.5-9B diverged (the empty-session
    completion and the chat run after it) and did not reproduce in seven later runs,
    two with a cold pipeline cache. Cause unknown; plain chat was deterministic in
    every run.
- lora: DoRA over LoKr refuses (no file seen); in a stack, a DoRA's norms read the
  base weight where ComfyUI's merge reads it with the earlier files merged in; a
  denoiser adapter on a convolution refuses (the SD path takes them)
- lora schedules: an H3 clip refuses a scheduled file (`clipDenoiser`), since its text
  rows and device sessions are built once without `Denoiser.syncLora`'s rebuild; the
  GUI should not offer an H3 video schedule until it does. A
  rebuild costs ~0.2 s per change on a 1024² krea2 int8 render (one per image for a
  window, every step for a curve); rebuilding only the per-conditioning state instead
  of the whole denoiser would cut that. The SDA LoRA (gate on the first 2 of 8 steps,
  `window:1-0.93` on our default schedule) measured on a krea2 Turbo finetune, 3
  prompts x 16 seeds: CLIP-H pairwise distance +59%, pixel std +12% (its card: +85%,
  +34%); always-on degrades visibly, as the card says. SenseNova's prefix KV is built at
  encode, outside any schedule; whether its LoRAs (on the `_mot_gen` copy) reach that
  path is unchecked
- lora: no CLI measures how far a LoRA moves the SD/SDXL conditioning (`cond-diff`
  compares two checkpoints). A `--lora` arm on it would put a number on textxl's text
  half, whose 352 keys all attach to CLIP-L/G yet moved nothing visible
- sensenova: the 64x64 canvas in the device tests carries ~25x the 96x40 case's
  device-vs-CPU error at the same depth, on BOTH arms and with the same reference
  magnitude, so it is neither a backend nor a small denominator (the printed control row
  rules that out). It does not move the full-render figure, but nothing explains it. At
  all 42 layers it fails the check's bound (8.2e-2 against 4.4e-2 on cuda, f32), which was
  fitted to 32 layers
- tp-gui chat runs every arch on Vulkan. There is no CPU arm: `chat.zig` refuses `.cpu`. A
  new stepper joins `Arch` only once `llm/stepper.zig`'s ledger line for it is empty. The
  CPU steppers already prefill in chunks at the `boundary` hook; qwen35 and k2 still lack
  `prefillImage` and the rest of the CUDA method set.
- k2-horizon on Vulkan decodes at 85% of CUDA (BACKEND.md 9). What is left is GPU kernel
  time, the q6_k `_sdot` GEMVs below half the card's bandwidth at its shapes; `gemvx`
  reading each weight row once for several of an expert's rows would let device routing
  take batches past 64.
- `k2.HostCost` compares a 128-row CPU pass against one unoverlapped stage; CUDA's staging
  overlaps compute at large batches, so between ~100 and ~200 rows it may pick the CPU
  where staging was cheaper. Unmeasured.
- Vulkan fp8 on a device that flushes f16 subnormals (`fp8_wide`) expands every weight to
  f16 per GEMM and runs without krea2's staged paths: 3.51 s a forward on the RX 6800 XT,
  0.97 on the 3090 forced, against 0.61 for the folded GEMM there. The fp8 coop kernel with
  a device-screened warp tile (its tile is fixed at 64x64, and with f32 accumulators it was
  4x slower than the f32 GEMM on that card) would read 1-byte weights and skip the expansion.
- sensenova: int4 convrot is the FORMAT, not the file or the reader (ggufy's bytes equal
  comfy_kitchen's; our GEMM equals its decode to 2e-6). Two separate costs: the WEIGHTS of
  the gen copy's `mlp_mot_gen.gate_proj` / `up_proj` (ggufy rule file keeping them and
  `mlp.down_proj` at int8: `sensenova_u15_int4_convrot_mlp8`, 13.0 GB, velocity 0.043 vs
  0.22, clean weight-only and on Vulkan), and CUDA's 4-bit ACTIVATIONS, which still grain
  that file under `auto`. CUDA has no int4-weight int8-activation route; Vulkan already
  runs one (decode to int8) and renders it clean. Conditioning stays 0.55 from the base
  copy's int4 roles.
- sensenova: `sensenova_u15_asym_w4a8_int8` renders washed-out WHITE on CUDA and Vulkan
  (512², 28 steps, cfg 4, seed 42) with no non-finite warning, though `quant-attrib`
  (8 steps, cfg 1) puts its velocity error at 0.053 and its conditioning at 0.88.
- sensenova: image EDITING renders the reference's structure exactly and its TONE
  wrong: at a 1024^2 canvas with a photographic reference of 16 tokens or more the
  output posterizes (46-54% of pixels clipped, against 0% for the same prompt with no
  reference). It is not the conditioning and not a device arm. Measured: the edit
  prefix matches ComfyUI to 2.1e-4 at fp32 over 4 layers and to the bf16 floor
  (2.6e-2 k, 5.3e-2 v) over all 42; a whole denoiser forward on that prefix matches
  `_forward` to 9.5e-7; ids, thw indexes and the block-causal mask match cell by
  cell; CPU and CUDA agree. It depends on the reference's CONTENT (a smooth
  photographic reference posterizes, white noise at the same shape does not) and on
  the canvas (256^2 and 512^2 canvases are clean, 1024^2 is not). Unmeasured, and the
  reason this is still open: whether ComfyUI's own 42-layer render of the same
  checkpoint differs, because a 42-layer fp32 reference does not fit this box's RAM.
  Next probe is `img_cfg_scale` -- SenseNova's own `modeling_neo_chat.py` guides
  editing with TWO scales and ComfyUI's port carries one, though at cfg 1 the two
  agree, which is where the defect already shows
- h3 text encoder: the 50-layer encode streams all 23 GB every prompt (2.4 s) because the
  weight cache is LRU and a sequential walk larger than the cache evicts each layer just
  before its next use. Keeping the first ~25 layers resident across prompts (a pin
  scoped to the encoder that the DiT's `evictUnpinned` still drops, or MRU-aware
  eviction for scans) would halve it. Only matters if the DiT leaves that VRAM free
- vulkan decode: Qwen3.5-9B Q6_K gains 2% from the `OpSDot` GEMVs on the RX 6800 XT where
  its q6_k kernel measures 1.44x; profile what else a token spends there (its GDN layers,
  attention). The q4_0 `_sdot` GEMV still trails CUDA's dp4a one by ~25% at the large shapes.
- vulkan barriers: synchronization validation is clean on AMD (BACKEND.md 5); the NVIDIA-only
  paths are unvalidated, since the layer is not installed on the 3090 box. The levers it
  measured: write-after-write on reused scratch is 21% of a decode's barriers
  (alternate the buffers in the model), and binding extents would clear the 10% that fall
  on another offset, once every GEMM's padded write is known to stay inside its view.
- windows: libvips and the libav set have to come from somewhere with `.pc` files (the
  release workflow's MSYS2 step). The gated suite on the Windows box intermittently
  ends "test runner failed to respond for 1m" after every test passed, only seen on runs
  that recompiled; cause unconfirmed
- macos: no Metal backend, so a Mac is CPU-only, which the README's own numbers put at
  ~290 s/step. The Vulkan arm would reach it through MoltenVK (`openVulkanLib` already
  names the dylibs) but coopmat is unlikely to be there, so the non-coop GEMM path is
  what would have to carry it
- cuda: a context faulted in tp-gui with both models resident (image generated, then a
  chat turn). `Context.check` reports it with the kernels the ring holds, but the FAULT
  ITSELF is unattributed: the only capture is aftermath, every
  call in the context already failing with the same sticky code. The next occurrence
  should name a kernel; `CUDA_LAUNCH_BLOCKING=1` pins it to one launch. Suspect the
  paths the handover exercises, LLM promote-at-boundary and the growable KV, not the
  copy that reports it
- sampler: ComfyUI's samplers not yet in `core/sampler.zig`: the `_cfg_pp` family, which
  needs the UNCONDITIONAL prediction as well as the guided one (a second output from the
  denoiser, not a second call); `exp_heun_2_x0_sde` and `sa_solver_pece` (a few lines over
  the seeds and SA bodies; `use_pece` adds an evaluation per step). `dpm_fast` /
  `dpm_adaptive` pick their own step count and do not fit. A new one is a `Kind`, a stepper
  arm and a fixture in `tools/gen_sampler_fixtures.py`, then a whole render against
  `tools/render_sd_ref.py`, read against the reference's own `--force-fp32` render as well
  as our f32 self-floor (gradient_estimation and lcm sit far below our floor, and ComfyUI's
  fp16-vs-fp32 shows the same gap). `lcm`'s A1111 name "LCM" is unverified
- tp-gui fonts: the faces embed uncompressed, 21.5 MB. Measured on the 10 MB CJK
  face in ReleaseFast: std zstd inflates at 22 MB/s (0.77 ratio, ~1 s for the set,
  8 s in Debug), std xz at 27 MB/s (0.70), std flate at 190 MB/s but only 0.86, so
  ~3 MB for 110 ms. libzstd does the same frame in 10 ms. `tools/gen_fonts.py
  --pack zstd` emits the frames; wiring them in is worth it only with a libzstd
  dependency, which is a 4.5 MB saving to weigh against a new C library
- MOSS-Image, what support left open:
  1. int8 attention. The checkpoint asks for `comfy_kitchen_int8` per layer, and that
     choice alone moves ComfyUI's render 16 dB (BACKEND.md 2L), so matching ComfyUI as
     shipped needs a quantized QK^T route; it is also most of ComfyUI's speed lead
     (attention is a third of our 1024² forward, `moss-image-cuda-test --prof`).
  2. Speed: 1.17 s/step against ComfyUI's 0.694 at 1024². Measured per forward: GEMMs
     217 ms, attention 165 ms, elementwise 89 ms (464 launches: the `v_div` pair, rmsMod,
     situ, gatedAdd, both qk norms and ropes per block) on the 3090. `situ` could fold
     into the down projection's activation quant as ComfyUI's does.
  3. `MOSSImageLayoutPrompt`, ComfyUI's bounding-box layout prompt (a JSON caption with
     per-box captions and colours), for tp-gui.
  4. `effectiveAct(.encoder)` still answers f32 for MOSS: the Qwen3.5 encode runs on the
     device (`runQwen35`) at whatever `CudaLM`/`VulkanLM` store, which was never read off.
     The PNG's activation field says f32 regardless.
- Fibo 2.0, what support left open:
  1. Text-render captions. A `text_render` entry with text is drawn (Pillow's built-in
     Aileron at 20 px, black on white) and shown to Qwen3-VL through its vision tower,
     and that conditioning replaces the base caption below sigma 0.9. Today every step
     takes the base caption, with a warning. Needs the drawing, the 4B tower
     (`minimax_h3_vit` runs Mage-Flow's), and a per-step conditioning switch.
  2. Editing and Edit Turbo: reference latents (Flux 2 VAE ENCODE, which only Mage-VAE
     has here) on rope planes after the image's, t = 0 modulation of their rows in the
     refiner too, and the vision tower for the instruction. The turbo LoRA in
     Comfy-Org's repack is untested.
  3. Speed, one forward at 1024² (cfg runs two; ComfyUI ~1.26 s each): 1.40 s on `cuda`
     (GEMMs ~67 TFLOPS, at the 3090's dense peak; cuDNN attention 223 ms), 1.71 s on
     `zig-cuda`, the default: matmul 1222 ms, attention 200, elementwise 111. Of the
     matmul, `hgemm` itself is ~950 ms (cuBLASLt's whole matmul is 940) and ~110 ms is
     `pad_bf16` + `bias_compact` staging around every GEMM: the engine-wide lever is a
     GEMM that reads the 16-bit stream and writes it back directly. The host final layer
     is 23 ms and the finite check plus download 28 ms per forward.
- diffusers folders, what is left: a transfer between hosts is one file, so a split
  checkpoint is refused (`blob.refuseSplit`) rather than sent; sending one needs a
  manifest that names every shard. A diffusers-format Wan 2.1 VAE (krea2, Anima) is not
  read: `wan_vae.wan22FromDiffusers` covers the 2.2 layout only, derived from a file on
  this box, and no 2.1 one is here. No sharded HF chat model is here either, so
  `tp-llm` on one is unchecked.
- Fibo 1.5, what support left open:
  1. Fibo Edit 1.5 (`briaai/Fibo-Edit-1.5-*`) is not supported.
  2. LoRA on either Fibo untested against a real LoRA file.
  3. Stream width: f32 by default; bf16 renders but was not judged against the
     perturbation floor (`diffusion-profile --ab`), and f16 was not tried.
- Qwen-Image 2.1, what support left open:
  1. Reference editing. The CPU DiT takes `Ref`s spliced at a slot (the toy fixture pins
     it); missing are the 2.2-layout VAE ENCODER (alpha padded at 1.0 as ComfyUI does),
     the 8B encoder's vision tower presenting the reference to the text, the slot syntax
     in the prompt, and the device arms' image prefix parts beyond the rect call.
  2. The f16 DiT stream measured slower than f32 in one run (2.15 against 1.38 s/step,
     int8, CUDA, shared card). An interleaved same-binary A/B decides the default; a
     profile first, since "flat or slower f16" has been dispatcher staging before.
  3. The VAE at f32 only: f16 overflows it and bf16 is 2-3e-2. Find which tensor
     outgrows f16 (an exact power-of-two prescale as elsewhere) before calling it.
  4. The prefix's text runs on Vulkan go through the per-thread `attn_causal_batched`.
     Fine at a prompt's length and run once per conditioning; long prompts or image
     prefixes want the tensor-core path with a causal row bound.
  5. Nunchaku SVDQuant (`ops/svdq.zig`), what is left:
     - the format's own W4A4 group-64 arithmetic: on CUDA a group-scaled s4 IMMA GEMM
       would run what Nunchaku runs; today W8A8 against a per-row int8 regrid.
     - speed: measured once each on a shared card at 1024², W8A8 ran 1.51 s/step against
       int8's 1.48 on zig-cuda and 1.71 against 1.50 on Vulkan. Candidates, unmeasured:
       the smoothing as its own pass (fuse into the int8 prep), the f32 widening of a
       16-bit `x` and f32 `y` plane (no typed path yet), the low-rank GEMMs per view
       where one fused `to_qkv` pair would serve three.
     - a user LoRA on a Nunchaku file: names its targets `to_q` / `img_mlp.proj`, which
       these files ship fused under other names; untested.
- EmbeddingGemma 2 (`DIFFKEEP_GEMMA2.md`), what is left:
  - the audio tower (a Gemma 4 conformer, 300M, `gemma4_audio` in transformers) and video
    (frames through the image tower at 140 tokens each, one `<|image>` block per frame).
  - the image tower encodes one image per call, so batching only amortizes the text body
    (CUDA 123 -> 110 ms/image). Batching the tower and overlapping the 14 ms CPU resize
    with the device are the next levers; the CUDA tower is 55 ms of device time at 280
    tokens, linears ~15 TFLOP/s.
  - the GGUF `gemma4v` path (Gemma 4 chat) runs quick GELU and an align-corners bilinear
    resize, both from llama.cpp. On EmbeddingGemma 2's tower, quick GELU in place of
    transformers' tanh drops the worst soft token to cosine 0.9934; the 31B tower has not
    been compared with transformers. Settle it against a transformers Gemma 4 run.
- `attn_bounded` (both EmbeddingGemmas' device attention) is a flash-decoding kernel, one
  subgroup per query row and a subgroup reduce per key. At 2048 tokens it is 90% of
  EmbeddingGemma 300M's device time (8.6 ms a layer on the 3090, ~0.5 TFLOPS) and a batch
  of 8 is slower per item than one. A tiled encoder kernel (key blocks in shared memory,
  per-row `[start, end)` bounds kept) on both arms is the lever.
- LiveGrid, a tp-gui mode for seeing how parameters change a model's output: one prompt,
  N axes, a render per cell, the grid filling in live as cells finish. A1111's X/Y/Z plot
  is the prior art; this one is N-dimensional, live, and can grow after it is made.
  - An axis is a parameter plus its values: a numeric range and step (cfg, steps, shift,
    denoise, a LoRA's strength) or a list (sampler, scheduler, seeds, LoRAs, a prompt
    search-and-replace). Everything not on an axis is fixed from the studio's settings,
    seed included, so a cell differs from its neighbour only in what the axes say.
  - A cell is keyed by its full parameter set, not its grid position, so editing the grid
    (add an axis, extend or refine a range, drop a value) keeps every finished cell.
    Adding an axis files the existing cells under that axis's current value; the GUI
    has to show which one.
  - Cells go through the existing queue and placement (`client/sched.zig`), so a grid
    spreads across hosts. Fill order matters for a live view: coarse to fine (corners,
    then midpoints) shows the whole picture early, rather than row by row.
  - Display: two axes form the visible grid, the rest are sliders or arrow keys that step
    through slices, and any axis can be swapped onto the grid. A cell opens in the
    viewer and the studio like any other render, and its saved PNG records its own
    parameters.
  - Before it starts, show the cell count and an estimated time from measured s/step;
    three axes of ten values each is 1000 renders.
  - Persist a grid (its definition plus references to its images) so it can be
    reopened and extended later.
- a `tp.embed` encoder's close frees the scratch every model on its backend grew while it
  was open (one mark per encoder lifetime; freeing per forward cost 5-17% on Vulkan). Before a
  backend hosts a CUDA-graph-capturing model beside an embed encoder, give it per-owner
  scratch accounting, or that close frees scratch the graph reads
- CUDA `evictUnpinned` / `trimUnpinned` / the LRU drop only the base weight: the `bias16`,
  `bq_scales` and converted copies at that address stay on the device (stamp-checked and
  valid while the host bytes live, but the VRAM is not given back). Decide whether
  `evictUnpinned` (the text encoder drop) takes them too
- CUDA group views (`weight_aliases`) go invalid when their owner is LRU-evicted, and each
  member then uploads as its own buffer. LLMs pin everything so it does not bite today, but a
  streamed group loses its single allocation
- CUDA model-init errdefers (`*_cuda.zig` `init`, e.g. k2_horizon `freqs_d`, gemma3
  `uploadFreqs`) free a buffer right after a pageable `tensorUpload` when a later host
  allocation fails; `cuMemcpyHtoD` from pageable memory may return before its DMA lands and
  `cuMemFree` does not promise to wait. One `cuCtxSynchronize` when a model init unwinds,
  not a per-site sync (model-load failure only)
- the `testdata/gpu-tests` marker gates every Vulkan device test and a few CUDA ones
  (qwen3_cuda, eagle3), so `-Dintegration` without it still reports green having run almost
  no Vulkan tests. Decide whether the marker is still needed (it exists for an NVIDIA 580
  driver fault on workgroup-storage kernels) or should become a loud skip count
- `test_device`'s scan for a bare `catch return error.SkipZigTest` on a device init reads
  `src/` at run time inside the `tp_gpu` test binary, so the build cache skips it when only a
  model file changed. Make it a build step whose inputs are the scanned files, or scan in
  each root's test binary
- the Vulkan fp8 LUT path (`opMatmulFp8Wide`, devices that flush f16 subnormals) has no held
  check that reaches it on the 3090: run lin-vk-test with `force_fp8_wide`, or on the Arc/AMD
  boxes
- held checks cover lin-*-test and lora-*-test; the per-family forward commands
  (`*-cuda-test` / `*-vk-test`) still have none. Extend `HostTrack` + `heldAfter` to them
- cuBLASLt 16-bit-D GEMMs WITHOUT a bias that per-shape timing cannot recover: f16
  64x3072x12288 1.3x, 512x1280x5120 1.08x, bf16 m=154/256 k 3-4k 1.11-1.27x
  (`lt16-bench --zero-bias` still runs the epilogue, so time an unbiased GEMM directly). With
  a bias the race's no-split candidates recover 64x3072x12288 to 0.75x and 512x1280x5120 to
  0.87-0.89x, so racing the reduction-NONE top 8 beside the COMPUTE_TYPE list may close the
  unbiased case too (assumed: the fast no-split algorithm sits outside the COMPUTE_TYPE top 8)
- the cuBLASLt prefill route's separate bias fill costs 1-3 us on the smallest biased bf16
  GEMMs (24x320, 77x768, 16x1024; `lt16-bench`). A C layout with ld 0 broadcasts the bias for
  free and measured 0.50 ulps, but cuBLASLt documents ld as non-overlapping: adopt it only
  behind a per-plan known-answer check, or fuse the fill into the input's producer
- the timed cuBLASLt 16-bit-D pick (`ltTime`) can differ between processes where candidates
  are within noise (1 of 17 shapes over 3 runs), so one seed can differ by summation order
  across runs. A persisted per-device pick table would fix it, but is a new tp-serve write
  path (privacy list): needs the user's call
- the CPU UNet (every CPU conv with checkpoint-order weights) decodes every conv weight to
  f32 on every forward, 2.2 GB of decode per SD1.5 forward: deliberate to keep quantized
  files small, but its cost against the GEMMs in a CPU render is unmeasured
- Vulkan `Context.opEmbedGather` is pinned by its device test but no stepper calls it (an
  interleaved qwen35 A/B measured under 0.6% either way); revisit once Vulkan decode is no
  longer dispatch-bound or gets a recorded decode
- q4_1/q5_0/q5_1 have no CUDA int8 block decode (`blockQFormat`), MMQ or hand GEMV, so they
  run the dual GEMV and the bf16 dequant route like q4_0; whether that matters for an LLM in
  these formats is unmeasured
- `lora-restack-test` stage 6 times include the text re-encode `setLoras` forces; time the
  denoise alone if the sidecar's own per-swap cost is wanted
