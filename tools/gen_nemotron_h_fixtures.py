#!/usr/bin/env python3
"""Nemotron-H MoE forward fixture: per-position logits from transformers' own
NemotronHForCausalLM on ggufy's micro checkpoint, beside the GGUF llama.cpp's
converter wrote for that checkpoint.

The checkpoint and GGUF come from ggufy's test fixtures (gen_nemotron_h_fixtures.py
there): pattern "MEM*E", so one block of each kind, with 2 SSM groups over 8 heads
and 4 experts routed top-2. The model's shipped modeling_nemotron_h.py needs
mamba_ssm's Triton kernels even on CPU; transformers' native port is pure torch
and is what runs here.

Run with a venv whose transformers has models/nemotron_h:
    /dump/venv-eg2/bin/python -P tools/gen_nemotron_h_fixtures.py

Outputs (src/models/assets/):
    nemotron_h_micro.gguf          copy of ggufy's ref-f32.gguf
    nemotron_h_ref.safetensors     ids [T] i32, logits [T, vocab] f32
"""
import hashlib
import os
import shutil
import sys

import torch
from safetensors.torch import save_file

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "src", "models", "assets")
SRC = os.environ.get("GGUFY_NEMOTRON", os.path.expanduser("~/genai/ggufy/src/test_fixtures/nemotron_h"))

IDS = [1, 22, 9, 30, 4, 17, 3, 25, 12, 7, 28, 19, 2]


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    from transformers import NemotronHForCausalLM

    # from_pretrained applies transformers' own rename from NVIDIA's backbone.*
    # per-expert layout to its fused experts; strict loading reports anything left
    # at init.
    model, info = NemotronHForCausalLM.from_pretrained(
        SRC, dtype=torch.float32, attn_implementation="eager", output_loading_info=True
    )
    model.eval()
    cfg = model.config
    assert not info["missing_keys"] and not info["unexpected_keys"] and not info["mismatched_keys"], info

    ids = torch.tensor([IDS])
    with torch.no_grad():
        logits = model(input_ids=ids).logits[0].float()
    assert logits.shape == (len(IDS), cfg.vocab_size), logits.shape
    assert logits.abs().max() > 0.1 and logits.std() > 0.01

    # The fixture must notice a block of each kind: zeroing one block's mixer has
    # to move the logits by far more than the test's tolerance.
    for i, kind in enumerate(cfg.hybrid_override_pattern):
        blk = model.model.layers[i]
        with torch.no_grad():
            saved = {n: p.clone() for n, p in blk.mixer.named_parameters()}
            for p in blk.mixer.parameters():
                p.zero_()
            moved = (model(input_ids=ids).logits[0] - logits).abs().max().item()
            for n, p in blk.mixer.named_parameters():
                p.copy_(saved[n])
        assert moved > 1e-2, (i, kind, moved)

    os.makedirs(OUT, exist_ok=True)
    gguf = os.path.join(OUT, "nemotron_h_micro.gguf")
    shutil.copyfile(os.path.join(SRC, "ref-f32.gguf"), gguf)
    save_file(
        {"ids": torch.tensor(IDS, dtype=torch.int32), "logits": logits.contiguous()},
        os.path.join(OUT, "nemotron_h_ref.safetensors"),
        metadata={
            "source_safetensors_sha256": sha256(os.path.join(SRC, "model.safetensors")),
            "gguf_sha256": sha256(gguf),
            "transformers": __import__("transformers").__version__,
            "torch": torch.__version__,
        },
    )
    print("wrote", gguf, "and nemotron_h_ref.safetensors; max |logit|", logits.abs().max().item())


if __name__ == "__main__":
    sys.exit(main())
