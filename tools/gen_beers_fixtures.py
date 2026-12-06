#!/usr/bin/env python3
"""Reference fixtures for Beers (HF `cheers_v2`), from the checkpoint's own remote
code, `modeling_cheers_v2.py` (ernie-research/Beers-SFT).

Beers is Qwen3-VL-4B retrained to denoise pixels. Every step runs the noisy image
(16x16 RGB per raw cell, the state itself) through the vision tower as a still,
splices the merged tokens into the language model after a time token, and two
diffusion heads turn the image rows' hidden states into an x0 prediction: a low
head at the merged grid, a gate that mixes in the tower's raw patch embedding,
a high head at the raw grid, and a post stack at the 768 pixel channels.

## Two tiers

`--tiny` (default) runs the reference's own classes at reduced width with every
weight filled by `fill()`, a counter hash that `beers.zig`'s tests reproduce bit
for bit, so the fixture carries the tensor manifest and the stage outputs but no
weights. The special token ids are remapped below a 512-row vocab by patching
the module's globals, which is all the reference reads them from. Widths the
reduction cannot pin are pinned at real width without weights: the head RoPE at
head dims 80, 64 and 48, both timestep embeddings, the kappa schedule, the noise
scale and the tokenization.

`--real` runs the real checkpoint in fp32 on the CPU at a small grid and records
the same stages, tied to the single-file export by sha256. Bound it:
    systemd-run --user --scope -p MemoryMax=32G -p MemorySwapMax=0 \\
        /home/qt/genai/comfyui/nvenv/bin/python tools/gen_beers_fixtures.py --real

`--chat` runs the same model through the reference's text chat greedily and
records each prompt's ids, the chosen tokens and the first step's top logits
(src/models/assets/beers_chat.safetensors), under the same bound.

## Conventions these fixtures exist to catch (each a silent wrong answer)

- the noisy state enters the vision tower as a still: both temporal slots hold
  the same frame, rows in merged block order, values raw (no normalization);
- the gate reads the tower's patch embedding BEFORE the position embedding,
  un-merged to raster order, through LayerNorms at eps 1e-5 (the heads' RMSNorms
  are 1e-6);
- each head prepends a time token that the RoPE leaves unrotated, and its 2-D
  RoPE rotates only the first half of the head dim, rows then columns;
- the low head's output unmerges (h, ph, w, pw, c) into raw cells;
- the model's t is sigma * 1000 and clean context images use t = 0;
- image rows attend each other bidirectionally and the prefix causally;
- the head predicts x0; a step is `x + (x - x0) / sigma * (sigma_next - sigma)`;
- the initial noise is scaled by min(sqrt(H * W / 256), 4) over raw cells.

Usage:
    systemd-run --user --scope -p MemoryMax=8G -p MemorySwapMax=0 \\
        /home/qt/genai/comfyui/nvenv/bin/python tools/gen_beers_fixtures.py
"""

import argparse
import hashlib
import json
import math
import os
import sys

import numpy as np
import torch
from safetensors.torch import save_file

REF_DIR = "/mnt/watch/beers-sft"
REAL_FILE = "/mnt/watch/beers-sft/out/beers_sft_bf16.safetensors"
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TINY_OUT = os.path.join(REPO, "src", "models", "assets", "beers_tiny.safetensors")
REAL_OUT = os.path.join(REPO, "src", "models", "assets", "beers_real.safetensors")

sys.path.insert(0, REF_DIR)
import modeling_cheers_v2 as M  # noqa: E402
from configuration_cheers_v2 import CheersV2Config  # noqa: E402

FILL_SEED = 0xBEE25EED
MASK64 = (1 << 64) - 1


def splitmix(x):
    """splitmix64's output function over a uint64 array (wrapping arithmetic)."""
    x = x.astype(np.uint64)
    with np.errstate(over="ignore"):
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        x = x ^ (x >> np.uint64(31))
    return x


def fill(index, name, shape):
    """Tensor `index` of the sorted manifest. Must match `beers.zig`'s `fillValue`."""
    n = int(np.prod(shape))
    key = int(splitmix(np.array([(FILL_SEED + index) & MASK64], dtype=np.uint64))[0])
    with np.errstate(over="ignore"):
        ctr = np.uint64(key) + (np.arange(n, dtype=np.uint64) + np.uint64(1)) * np.uint64(0x9E3779B97F4A7C15)
    u = (splitmix(ctr) >> np.uint64(40)).astype(np.float32) * np.float32(2.0 ** -24) - np.float32(0.5)
    if name.endswith(".bias"):
        v = u * np.float32(0.1)
    elif len(shape) == 1:
        v = u * np.float32(0.2) + np.float32(1.0)
    else:
        fan_in = int(np.prod(shape[1:]))
        v = u * np.float32(3.4 / math.sqrt(fan_in))
    return torch.from_numpy(v.reshape(shape).copy())


# --- tiny tier -------------------------------------------------------------

TINY_IDS = dict(IMG_PAD_ID=500, BOI_ID=501, EOI_ID=502, TIME_TOKEN_ID=503,
                IM_START_ID=504, IM_END_ID=505, EOS_ID=505)
VOCAB = 512
GRID_H, GRID_W = 4, 6  # raw cells (16 px each); merged 2 x 3


def tiny_config():
    return CheersV2Config(
        text_config=dict(hidden_size=256, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                         head_dim=128, intermediate_size=512, vocab_size=VOCAB, rms_norm_eps=1e-6,
                         rope_theta=5000000, tie_word_embeddings=True,
                         rope_scaling={"mrope_interleaved": True, "mrope_section": [24, 20, 20],
                                       "rope_type": "default"}),
        vision_config=dict(depth=2, hidden_size=128, num_heads=2, intermediate_size=256, patch_size=16,
                           temporal_patch_size=2, spatial_merge_size=2, in_channels=3,
                           num_position_embeddings=2304, out_hidden_size=256, deepstack_visual_indexes=[0, 1],
                           hidden_act="gelu_pytorch_tanh"),
        transfusion_config=dict(adaln_dim=64, frequency_embedding_size=64, time_token_freq_dim=32,
                                low_num_layers=1, low_patch_size=2, high_num_layers=2, high_embed_dim=128,
                                high_num_heads=2, high_num_kv_heads=2, high_patch_size=1, high_output_dim=768,
                                high_post_num_layers=1, diffusion_head_qk_norm=True),
        image_token_id=TINY_IDS["IMG_PAD_ID"], vision_start_token_id=TINY_IDS["BOI_ID"],
        vision_end_token_id=TINY_IDS["EOI_ID"], time_token_id=TINY_IDS["TIME_TOKEN_ID"],
    )


def manifest_of(model):
    sd = model.state_dict()
    names = sorted(k for k in sd if k != "lm_head.weight")
    return [(n, list(sd[n].shape)) for n in names]


def fill_model(model, manifest):
    sd = model.state_dict()
    with torch.no_grad():
        for i, (name, shape) in enumerate(manifest):
            sd[name].copy_(fill(i, name, shape))
        model.lm_head.weight = model.model.language_model.embed_tokens.weight


class Capture:
    """Forward hooks and method wraps that record each stage of one call."""

    def __init__(self, m):
        self.m = m
        self.got = {}
        self.handles = []

    def hook(self, key, module, which="out", arg=0):
        def fn(mod, inp, out):
            if key in self.got:
                return
            self.got[key] = (out if which == "out" else inp[arg]).detach().clone()
        self.handles.append(module.register_forward_hook(fn))

    def wrap(self, key, attr, arg=None):
        orig = getattr(self.m, attr)

        def fn(*a, **kw):
            out = orig(*a, **kw)
            if key not in self.got:
                v = out if arg is None else a[arg]
                self.got[key] = v.detach().clone() if torch.is_tensor(v) else v
            return out
        setattr(self.m, attr, fn)
        self.handles.append((attr, orig))

    def close(self):
        for h in self.handles:
            if isinstance(h, tuple):
                setattr(self.m, h[0], h[1])
            else:
                h.remove()


def stage_capture(m, ids, lat, t, pos, grid, prefix):
    """One `_predict_x0` with every stage recorded under `prefix`."""
    cap = Capture(m)
    cap.wrap("vit", "_run_vit_for_gen")
    cap.wrap("vision_data", "_latents_to_vision_data")
    cap.wrap("lm_in", "_llm_forward_gen", arg=0)
    cap.wrap("lm_out", "_llm_forward_gen")
    cap.hook("low", m.diffusion_head_low)
    cap.hook("low_block0", m.diffusion_head_low.diffusion_head_a[0])
    cap.hook("gate_low", m.cheers_hi_gate, which="in", arg=0)
    cap.hook("gate_patch", m.cheers_hi_gate, which="in", arg=1)
    cap.hook("gated", m.cheers_hi_gate)
    cap.hook("high", m.diffusion_head_high)
    with torch.no_grad():
        x0 = m._predict_x0(ids, lat, t, pos, grid)
        t_low, t_high = m.cheers_time_embeddings(t)
        t_tok = m.time_token(t)
    cap.close()
    g = cap.got
    img = (ids[0] == M.IMG_PAD_ID)
    merged, patch = g["vit"]
    out = {
        f"{prefix}.x0": x0,
        f"{prefix}.vision_data": g["vision_data"],
        f"{prefix}.vit_merged": merged,
        f"{prefix}.vit_patch": patch,
        f"{prefix}.lm_in": g["lm_in"][0],
        f"{prefix}.lm_img": g["lm_out"][0][img],
        f"{prefix}.low": g["low"],
        f"{prefix}.low_block0": g["low_block0"],
        f"{prefix}.gate_low": g["gate_low"],
        f"{prefix}.gate_patch": g["gate_patch"],
        f"{prefix}.gated": g["gated"],
        f"{prefix}.high": g["high"],
        f"{prefix}.t_low": t_low[0],
        f"{prefix}.t_high": t_high[0],
        f"{prefix}.t_token": t_tok[0],
        f"{prefix}.ids": ids[0].to(torch.int32),
        f"{prefix}.pos": pos[:, 0, :].to(torch.int32),
    }
    return out


def real_width_pins(out):
    """Width-free conventions at the real model's widths, no weights involved."""
    hs = torch.arange(3).repeat_interleave(5)
    ws = torch.arange(5).repeat(3)
    for hd in (80, 64, 48):
        cos, sin = M.DiTRotaryEmbedding(hd)(torch.zeros(1, dtype=torch.float32), (hs, ws))
        out[f"rope{hd}.cos"] = cos
        out[f"rope{hd}.sin"] = sin
    ts = torch.tensor([0.0, 3.0, 412.5, 1000.0])
    out["temb1024"] = M.timestep_embedding(ts, 1024)
    out["temb256"] = M.timestep_embedding(ts, 256)
    for steps, shift in ((75, 3.0), (24, 3.0), (30, 6.0), (7, 1.0)):
        out[f"sigmas.{steps}.{int(shift)}"] = torch.tensor(M.sigmas(steps, shift, 0.35), dtype=torch.float64)
    out["sigmas.10.3.k0"] = torch.tensor(M.sigmas(10, 3.0, 0.0), dtype=torch.float64)


def tokenizer_pins(out, meta):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(REF_DIR, trust_remote_code=True)
    m = M.CheersV2ForConditionalGeneration.__new__(M.CheersV2ForConditionalGeneration)
    cases = [
        ("A red fox sitting in a snowy pine forest at dawn", "Generate an image based on the following description: "),
        ("一只白色猫咪, soft light", "请根据以下描述生成一张图片："),
    ]
    for i, (p, instr) in enumerate(cases):
        ids = M.CheersV2ForConditionalGeneration._build_gen_prompt_ids(m, tok, p, True, instr)
        out[f"tok.{i}"] = torch.tensor(ids, dtype=torch.int32)
    meta["tok_cases"] = json.dumps(cases, ensure_ascii=False)
    meta["instructions"] = json.dumps(M.GEN_INSTRUCTION_PROMPTS, ensure_ascii=False)


def tiny():
    real_ids = {k: getattr(M, k) for k in TINY_IDS}
    for k, v in TINY_IDS.items():
        setattr(M, k, v)
    torch.manual_seed(0)
    m = M.CheersV2ForConditionalGeneration(tiny_config()).float().eval()
    manifest = manifest_of(m)
    fill_model(m, manifest)

    seq_h, seq_w = GRID_H // 2, GRID_W // 2
    I = M
    prompt = [I.IM_START_ID, 17, 3, I.IM_END_ID, 3, I.IM_START_ID, 18, 3, 40, 41, 42]
    ids = torch.tensor([prompt + [I.BOI_ID, I.TIME_TOKEN_ID] + [I.IMG_PAD_ID] * (seq_h * seq_w) + [I.EOI_ID, I.EOS_ID]])
    pos = m._build_gen_position_ids(ids, seq_h, seq_w, "cpu")
    assert torch.equal(pos, m._build_mrope_position_ids(ids, torch.tensor([[1, GRID_H, GRID_W]])))
    uncond = torch.tensor([[I.BOI_ID, I.TIME_TOKEN_ID] + [I.IMG_PAD_ID] * (seq_h * seq_w) + [I.EOI_ID, I.IM_END_ID]])
    upos = m._build_gen_position_ids(uncond, seq_h, seq_w, "cpu")
    grid = torch.tensor([[1, GRID_H, GRID_W]])

    gen = torch.Generator().manual_seed(7)
    lat = torch.randn(GRID_H * GRID_W, 768, generator=gen) * 1.3
    t = torch.tensor([637.25])

    out = {"in.latents": lat, "in.t": t}
    out.update(stage_capture(m, ids, lat, t, pos, grid, "cond"))
    out.update(stage_capture(m, uncond, lat, t, upos, grid, "uncond"))

    # The cached path the chat route takes must give the same x0 on this layout.
    with torch.no_grad():
        n_pre = ids.shape[1] - (seq_h * seq_w) - 4
        prefix_kv = m._gen_prefix_kv(ids[:, :n_pre], torch.empty(0, 0), [], [], pos[:, :, :n_pre])
        end = n_pre + 2 + seq_h * seq_w
        mask = m._build_edit_attention_mask(ids, torch.float32, noise_block_ranges=[(n_pre, end)])
        cached = m._predict_x0_gen_cached(prefix_kv, mask[..., n_pre:end, :end], ids[:, n_pre:end],
                                          pos[:, :, n_pre:end], (2, 2 + seq_h * seq_w), lat, t, grid)
    rel = float((cached - out["cond.x0"]).norm() / out["cond.x0"].norm())
    assert rel < 1e-5, f"cached path disagrees: {rel}"

    # The denoising loop: three steps with CFG, from a fixed state.
    steps, shift, cfg_scale = 3, 3.0, 4.0
    sched = m._make_flow_scheduler(steps, shift, "cpu", 0.35)
    x = torch.randn(GRID_H * GRID_W, 768, generator=gen) * min(math.sqrt(GRID_H * GRID_W / 256.0), 4.0)
    out["loop.x_init"] = x.clone()
    with torch.no_grad():
        img = m._run_denoising_loop(
            sched, x, GRID_H, GRID_W,
            lambda lat_, t_: m._predict_x0(ids, lat_, t_, pos, grid),
            lambda lat_, t_: m._predict_x0(uncond, lat_, t_, upos, grid),
            True, False, cfg_scale, 1.0, None)
    out["loop.image"] = img
    out["loop.sigmas"] = sched.sigmas.to(torch.float64)

    for k, v in real_ids.items():
        setattr(M, k, v)
    real_width_pins(out)
    meta = {
        "manifest": json.dumps(manifest),
        "fill_seed": str(FILL_SEED),
        "ids": json.dumps(TINY_IDS),
        "grid": json.dumps([GRID_H, GRID_W]),
        "loop": json.dumps({"steps": steps, "shift": shift, "cfg": cfg_scale, "kappa": 0.35}),
        "note": "generated by tools/gen_beers_fixtures.py from modeling_cheers_v2.py; do not hand-edit",
    }
    tokenizer_pins(out, meta)
    out = {k: v.contiguous() for k, v in out.items()}
    save_file(out, TINY_OUT, metadata=meta)
    print(f"wrote {TINY_OUT}: {len(out)} tensors, {os.path.getsize(TINY_OUT)} bytes")
    print(f"  x0 rms {out['cond.x0'].pow(2).mean().sqrt():.4f}, uncond-cond rel "
          f"{(out['uncond.x0'] - out['cond.x0']).norm() / out['cond.x0'].norm():.4f}")


# --- real tier -------------------------------------------------------------

REAL_GRID = (8, 10)
REAL_PROMPT = "A red fox sitting in a snowy pine forest at dawn"
REAL_INSTRUCTION = "Generate an image based on the following description: "
REAL_T = 412.5
# A whole render through the reference's own `generate_image`, at a grid whose noise
# scale is not 1 and a seed whose instruction (seed % 22, as `beers.instructionFor`
# picks it) is one of the Chinese ones.
LOOP = {"grid": [8, 12], "steps": 6, "shift": 3.0, "cfg": 4.0, "kappa": 0.35, "seed": 5}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 24)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def reference_render(m, tok, out, loop):
    """A whole render through the reference's own `generate_image`, with the noise it
    drew reproduced and checked by re-running its loop on it."""
    lh, lw = loop["grid"]
    instr = M.GEN_INSTRUCTION_PROMPTS[loop["seed"] % len(M.GEN_INSTRUCTION_PROMPTS)]
    img = m.generate_image(REAL_PROMPT, height=lh, width=lw, num_steps=loop["steps"], shift=loop["shift"],
                           cfg_scale=loop["cfg"], seed=loop["seed"], instruction_prompt=instr, kappa=loop["kappa"])
    torch.manual_seed(loop["seed"])
    noise = torch.randn(lh * lw, 768)
    with torch.no_grad():
        lids = m._build_gen_sequence(tok, REAL_PROMPT, lh // 2, lw // 2, "cpu",
                                     add_instruction_prefix=True, instruction_prompt=instr)
        lpos = m._build_gen_position_ids(lids, lh // 2, lw // 2, "cpu")
        lun, lupos = m._build_uncond_gen(tok, "", lh // 2, lw // 2, "cpu")
        lgrid = torch.tensor([[1, lh, lw]])
        sched = m._make_flow_scheduler(loop["steps"], loop["shift"], "cpu", loop["kappa"])
        again = m._run_denoising_loop(
            sched, noise * min(math.sqrt(lh * lw / 256.0), 4.0), lh, lw,
            lambda x_, t_: m._predict_x0(lids, x_, t_, lpos, lgrid),
            lambda x_, t_: m._predict_x0(lun, x_, t_, lupos, lgrid),
            True, False, loop["cfg"], 1.0, None)
    assert torch.equal(again, img), "reproduced noise does not give generate_image's render"
    out["rloop.noise"] = noise
    out["rloop.image"] = img
    out["rloop.bytes"] = torch.from_numpy((img.clamp(0, 1).permute(1, 2, 0).numpy() * 255).round().astype(np.uint8))
    out["rloop.cond_ids"] = lids[0].to(torch.int32)


def real(grid, out_path, loop):
    from transformers import AutoTokenizer
    torch.set_num_threads(os.cpu_count())
    tok = AutoTokenizer.from_pretrained(REF_DIR, trust_remote_code=True)
    m = M.CheersV2ForConditionalGeneration.from_pretrained(REF_DIR, torch_dtype=torch.float32).eval()
    gh, gw = grid
    seq_h, seq_w = gh // 2, gw // 2
    with torch.no_grad():
        ids = m._build_gen_sequence(tok, REAL_PROMPT, seq_h, seq_w, "cpu",
                                    add_instruction_prefix=True, instruction_prompt=REAL_INSTRUCTION)
        pos = m._build_gen_position_ids(ids, seq_h, seq_w, "cpu")
        uncond, upos = m._build_uncond_gen(tok, "", seq_h, seq_w, "cpu")
    thw = torch.tensor([[1, gh, gw]])
    gen = torch.Generator().manual_seed(11)
    lat = torch.randn(gh * gw, 768, generator=gen) * 0.8
    t = torch.tensor([REAL_T])
    out = {"in.latents": lat, "in.t": t}
    out.update(stage_capture(m, ids, lat, t, pos, thw, "cond"))
    out.update(stage_capture(m, uncond, lat, t, upos, thw, "uncond"))
    meta = {
        "checkpoint_sha256": sha256(REAL_FILE),
        "grid": json.dumps(list(grid)),
        "prompt": REAL_PROMPT,
        "instruction": REAL_INSTRUCTION,
        "note": "generated by tools/gen_beers_fixtures.py --real (fp32 CPU over the bf16 checkpoint); do not hand-edit",
    }
    if loop is not None:
        reference_render(m, tok, out, loop)
        meta["loop"] = json.dumps(loop)
    keep = {k: v.contiguous() for k, v in out.items()
            if not k.endswith((".lm_in", ".vision_data", ".low_block0"))}
    save_file(keep, out_path, metadata=meta)
    print(f"wrote {out_path}: {len(keep)} tensors, {os.path.getsize(out_path)} bytes")


CHAT_CASES = [
    # (name, prompt, think, new tokens)
    ("capital", "What is the capital of Australia? Answer in one sentence.", False, 24),
    ("zh", "用一句话介绍一下长城。", False, 24),
    ("think", "How many letters r are in the word strawberry?", True, 32),
]
CHAT_HISTORY = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Hi there."},
    {"role": "assistant", "content": "Hello! How can I help you today?"},
    {"role": "user", "content": "Tell me a short joke."},
]


def chat(out_path):
    """Greedy text chat through the reference's own `generate_chat_text`, every chosen
    token and the first step's top logits recorded as `_select_next_token` sees them,
    and `_build_chat_sequence`'s ids for a multi-turn history."""
    from transformers import AutoTokenizer
    torch.set_num_threads(os.cpu_count())
    tok = AutoTokenizer.from_pretrained(REF_DIR, trust_remote_code=True)
    m = M.CheersV2ForConditionalGeneration.from_pretrained(REF_DIR, torch_dtype=torch.float32).eval()
    out = {}
    pick = m._select_next_token
    for name, prompt, think, n in CHAT_CASES:
        seen = {"ids": [], "logits": None, "prompt": None}
        lm_forward = m.model.language_model.forward

        def record_prompt(*a, **kw):
            if seen["prompt"] is None:
                seen["prompt"] = kw["input_ids"][0].tolist()
            return lm_forward(*a, **kw)

        def record(logits, *a, **kw):
            if seen["logits"] is None:
                seen["logits"] = logits.float().clone()
            got = pick(logits, *a, **kw)
            seen["ids"].append(got)
            return got

        m._select_next_token = record
        m.model.language_model.forward = record_prompt
        with torch.no_grad():
            text = m.generate_chat_text(prompt, max_new_tokens=n, enable_think=think, do_sample=False)
        m._select_next_token = pick
        m.model.language_model.forward = lm_forward
        top = torch.topk(seen["logits"], 8)
        out[f"{name}.prompt_ids"] = torch.tensor(seen["prompt"], dtype=torch.int32)
        out[f"{name}.greedy_ids"] = torch.tensor(seen["ids"], dtype=torch.int32)
        out[f"{name}.top_ids"] = top.indices.to(torch.int32)
        out[f"{name}.top_logits"] = top.values
        print(f"{name}: {len(seen['prompt'])} prompt ids, {len(seen['ids'])} greedy: {text!r}")
    ids, _ = m._build_chat_sequence(tok, m._normalize_chat_messages(CHAT_HISTORY), [], "cpu")
    out["history.prompt_ids"] = ids[0].to(torch.int32)
    meta = {
        "checkpoint_sha256": sha256(REAL_FILE),
        "cases": json.dumps(CHAT_CASES, ensure_ascii=False),
        "history": json.dumps(CHAT_HISTORY, ensure_ascii=False),
        "note": "generated by tools/gen_beers_fixtures.py --chat (fp32 CPU over the bf16 checkpoint); do not hand-edit",
    }
    save_file({k: v.contiguous() for k, v in out.items()}, out_path, metadata=meta)
    print(f"wrote {out_path}: {len(out)} tensors, {os.path.getsize(out_path)} bytes")


def synthetic_image(size=256):
    """A red disc on a blue field with a yellow bar: plain enough to name."""
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (size, size), (40, 70, 200))
    d = ImageDraw.Draw(img)
    d.ellipse((60, 60, 196, 196), fill=(220, 30, 30))
    d.rectangle((0, 220, size, 240), fill=(240, 220, 40))
    return img


CHAT_IMAGE_CASES = [
    # (name, messages builder, chat kwargs)
    ("understand", lambda im: [{"role": "user", "content": [{"type": "image", "image": im},
                                                           {"type": "text", "text": "What color is the circle? Answer in one word."}]}],
     {"max_new_tokens": 16}),
    ("draw", lambda im: [{"role": "user", "content": "Generate an image of a red apple on a wooden table."}],
     {"height": 8, "width": 8, "num_steps": 3, "cfg_scale": 4.0, "seed": 5, "force_image": True,
      "add_instruction_prefix": False}),
    ("redraw", lambda im: [{"role": "user", "content": [{"type": "image", "image": im},
                                                       {"type": "text", "text": "Generate an image of this scene at night."}]}],
     {"height": 8, "width": 8, "num_steps": 3, "cfg_scale": 4.0, "seed": 9, "force_image": True,
      "add_instruction_prefix": False}),
]


def chat_image(out_path):
    """The reference's own `chat()` over an image in, an image out and both, each
    intermediate recorded as the reference's own methods see it."""
    from transformers import AutoTokenizer  # noqa: F401
    torch.set_num_threads(os.cpu_count())
    m = M.CheersV2ForConditionalGeneration.from_pretrained(REF_DIR, torch_dtype=torch.float32).eval()
    im = synthetic_image()
    out = {"image.rgb": torch.from_numpy(np.asarray(im).copy())}
    meta = {}
    orig = {k: getattr(m, k) for k in ("_select_next_token", "_decode_with_image_context", "_gen_prefix_kv",
                                         "_run_denoising_loop", "_build_img_only_gen_sequence", "_encode_prompt_images_for_edit")}
    for name, build, kw in CHAT_IMAGE_CASES:
        rec = {"ids": [], "logits": None}

        def pick(logits, *a, **k):
            if rec["logits"] is None:
                rec["logits"] = logits.float().clone()
            got = orig["_select_next_token"](logits, *a, **k)
            rec["ids"].append(got)
            return got

        def decode(input_ids, embeds, grid, *a, **k):
            rec["prompt_ids"] = input_ids[0].clone()
            rec["prompt_pos"] = m._build_mrope_position_ids(input_ids, grid)[:, 0].clone()
            return orig["_decode_with_image_context"](input_ids, embeds, grid, *a, **k)

        def encode(images, *a, **k):
            r = orig["_encode_prompt_images_for_edit"](images, *a, **k)
            rec["vision"] = r[0].float().clone()
            rec["grid"] = r[1].clone()
            return r

        def prefix_kv(ids, embeds, ti, ps, pos):
            rec.setdefault("prefixes", []).append((ids[0].clone(), pos[:, 0].clone()))
            return orig["_gen_prefix_kv"](ids, embeds, ti, ps, pos)

        def img_only(*a, **k):
            r = orig["_build_img_only_gen_sequence"](*a, **k)
            rec["img_only_ids"] = r[0][0].clone()
            return r

        def loop(sched, latents, *a, **k):
            rec["noise"] = latents.clone()
            rec["sigmas"] = sched.sigmas.clone()
            return orig["_run_denoising_loop"](sched, latents, *a, **k)

        m._select_next_token, m._decode_with_image_context, m._gen_prefix_kv = pick, decode, prefix_kv
        m._run_denoising_loop, m._build_img_only_gen_sequence, m._encode_prompt_images_for_edit = loop, img_only, encode
        with torch.no_grad():
            res = m.chat(build(im), do_sample=False, **kw)
        for k, v in orig.items():
            setattr(m, k, v)

        if "prompt_ids" in rec:
            out[f"{name}.prompt_ids"] = rec["prompt_ids"].to(torch.int32)
            out[f"{name}.prompt_pos"] = rec["prompt_pos"].to(torch.int32)
            out[f"{name}.greedy_ids"] = torch.tensor(rec["ids"], dtype=torch.int32)
            top = torch.topk(rec["logits"], 8)
            out[f"{name}.top_ids"] = top.indices.to(torch.int32)
            out[f"{name}.top_logits"] = top.values
        if "vision" in rec:
            out[f"{name}.vision"] = rec["vision"]
            out[f"{name}.grid"] = rec["grid"].to(torch.int32)
        if res["type"] == "image":
            ids, pos = rec["prefixes"][0]
            out[f"{name}.gen_prefix_ids"] = ids.to(torch.int32)
            out[f"{name}.gen_prefix_pos"] = pos.to(torch.int32)
            if "img_only_ids" in rec:
                out[f"{name}.img_only_ids"] = rec["img_only_ids"].to(torch.int32)
            out[f"{name}.noise"] = rec["noise"]
            out[f"{name}.sigmas"] = rec["sigmas"].float()
            out[f"{name}.image"] = res["image"].float()
        meta[name] = json.dumps({"type": res["type"], "text": res.get("text", ""), "kwargs": kw}, ensure_ascii=False)
        print(f"{name}: {res['type']} text={res.get('text', '')!r} greedy={len(rec['ids'])} prefixes={len(rec.get('prefixes', []))}")
    meta["checkpoint_sha256"] = sha256(REAL_FILE)
    meta["note"] = "generated by tools/gen_beers_fixtures.py --chat-image (fp32 CPU over the bf16 checkpoint); do not hand-edit"
    save_file({k: v.contiguous() for k, v in out.items()}, out_path, metadata=meta)
    print(f"wrote {out_path}: {len(out)} tensors, {os.path.getsize(out_path)} bytes")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true")
    ap.add_argument("--chat", action="store_true")
    ap.add_argument("--chat-image", action="store_true")
    ap.add_argument("--grid", type=int, nargs=2, help="--real: the stage grid in cells")
    ap.add_argument("--loop", help="--real: a JSON render to record instead of the default, or 'none'")
    ap.add_argument("--out", help="--real: write here instead of the repo asset")
    a = ap.parse_args()
    if a.chat_image:
        chat_image(a.out or os.path.join(REPO, "src/models/assets/beers_chat_image.safetensors"))
    elif a.chat:
        chat(a.out or os.path.join(REPO, "src/models/assets/beers_chat.safetensors"))
    elif a.real:
        loop = LOOP if a.loop is None else (None if a.loop == "none" else json.loads(a.loop))
        real(tuple(a.grid or REAL_GRID), a.out or REAL_OUT, loop)
    else:
        tiny()
