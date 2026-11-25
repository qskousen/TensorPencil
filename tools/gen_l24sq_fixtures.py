#!/usr/bin/env python3
"""Pin the Nemotron-Labs-Image tokenizer's DECODER by executing NVIDIA's own
`L24SQViTModel.decode` (modeling_l24sq_vit.py from the model download).

The reference is NVIDIA-proprietary, so it is imported from the download at
generation time and never vendored; the fixture records the sha256 of the file it
executed. It does `from .configuration_l24sq_vit import ...`, so both files are
copied into a temporary package first.

Two fixtures:

  default  a tiny model (width 64, 4 heads of 16, 2 layers, patch 8, a 50-entry
           codebook) with every parameter set to seeded random values, decoding
           a 3x5 grid of random codes. Ungated.
           -> src/models/assets/l24sq_vit_ref.safetensors
  --real   the release checkpoint's decoder on a 4x6 grid of seeded random
           codes; only the decoder-side tensors are loaded (the encoder and the
           distill head stay on the meta device). Tied to the checkpoint by sha256.
           -> src/models/assets/l24sq_vit_real.safetensors

Both store `test.codes` (I32 [gh, gw]) and `test.image` (F32 [3, gh*p, gw*p], the
decode after the clamp, before any uint8 conversion). The tiny one also stores
the decoder-side weights under their checkpoint names.

Usage:
    /home/qt/genai/comfyui/nvenv/bin/python -I tools/gen_l24sq_fixtures.py [--real]
"""

import argparse
import hashlib
import importlib
import json
import os
import shutil
import sys
import tempfile

import torch
import safetensors.torch
from safetensors import safe_open

ASSETS = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "models", "assets"
)
DEFAULT_REF = "/mnt/watch/nemotron-labs-image/Nemotron-Labs-Image-Tokenizer"
DECODER_PREFIXES = ("decoder.", "quantize.", "post_quant_embed.")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def import_reference(ref_dir, tmp):
    pkg = os.path.join(tmp, "l24sq_ref")
    os.makedirs(pkg)
    for name in ("configuration_l24sq_vit.py", "modeling_l24sq_vit.py"):
        shutil.copyfile(os.path.join(ref_dir, name), os.path.join(pkg, name))
    open(os.path.join(pkg, "__init__.py"), "w").close()
    sys.path.insert(0, tmp)
    cfg_mod = importlib.import_module("l24sq_ref.configuration_l24sq_vit")
    mdl_mod = importlib.import_module("l24sq_ref.modeling_l24sq_vit")
    return cfg_mod, mdl_mod


def is_decoder_side(name):
    return name.startswith(DECODER_PREFIXES) and not name.startswith("decoder.distill_mlp.")


def check_not_degenerate(img):
    clamped = ((img <= -1.0) | (img >= 1.0)).float().mean().item()
    std = img.std().item()
    print(f"output {tuple(img.shape)}: std {std:.4f}, clamped {clamped:.4%}")
    assert clamped < 0.25, f"{clamped:.2%} of the output is clamped"
    assert std > 0.05, f"output std {std} is too flat to pin anything"


def tiny(mdl_mod, cfg_mod, meta):
    torch.manual_seed(20261125)
    cfg = cfg_mod.L24SQViTConfig(
        patch_size=8, width=64, layers=2, heads=4, mlp_ratio=4.0,
        dim_ffn_output=96, n_embed=50, embed_dim=24, distill_depth=None,
    )
    model = mdl_mod.L24SQViTModel(cfg).eval()
    assert not hasattr(model.decoder, "distill_mlp")

    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.dim() == 1 and name.endswith(".weight"):  # RMSNorm scales
                p.copy_(1.0 + torch.randn(p.shape) * 0.2)
            elif name.endswith(".bias"):
                p.copy_(torch.randn(p.shape) * 0.1)
            elif name == "quantize.embedding.weight":
                p.copy_(torch.randn(p.shape) * 3.0)  # far from unit norm, so the L2 norm matters
            else:
                p.copy_(torch.randn(p.shape) / p.shape[1] ** 0.5)

    gh, gw = 3, 5
    codes = torch.randint(0, cfg.n_embed, (gh, gw))
    img = model.decode(indices=codes.reshape(1, -1), grid_size=(gh, gw))[0]
    check_not_degenerate(img)

    tensors = {n: t.contiguous() for n, t in model.state_dict().items() if is_decoder_side(n)}
    tensors["test.codes"] = codes.to(torch.int32).contiguous()
    tensors["test.image"] = img.contiguous()
    meta["head_dim"] = str(cfg.width // cfg.heads)
    return tensors, "l24sq_vit_ref.safetensors"


def real(mdl_mod, cfg_mod, ref_dir, meta):
    ckpt = os.path.join(ref_dir, "model.safetensors")
    with open(os.path.join(ref_dir, "config.json")) as f:
        raw = json.load(f)
    for k in ("auto_map", "model_type", "transformers_version"):
        raw.pop(k, None)
    cfg = cfg_mod.L24SQViTConfig(**raw)
    with torch.device("meta"):
        model = mdl_mod.L24SQViTModel(cfg)
    sd = {}
    with safe_open(ckpt, "pt") as f:
        for name in f.keys():
            if is_decoder_side(name):
                sd[name] = f.get_tensor(name)
    missing = [n for n, _ in model.named_parameters() if is_decoder_side(n) and n not in sd]
    assert not missing, missing
    model.load_state_dict(sd, strict=False, assign=True)
    model.eval()

    gh, gw = 4, 6
    g = torch.Generator().manual_seed(20261125)
    codes = torch.randint(0, cfg.n_embed, (gh, gw), generator=g)
    img = model.decode(indices=codes.reshape(1, -1), grid_size=(gh, gw))[0]
    check_not_degenerate(img)

    meta["head_dim"] = str(cfg.width // cfg.heads)
    meta["checkpoint_sha256"] = sha256(ckpt)
    tensors = {
        "test.codes": codes.to(torch.int32).contiguous(),
        "test.image": img.contiguous(),
    }
    return tensors, "l24sq_vit_real.safetensors"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref-dir", default=DEFAULT_REF)
    ap.add_argument("--real", action="store_true")
    args = ap.parse_args()

    meta = {
        "generator": "tools/gen_l24sq_fixtures.py",
        "modeling_sha256": sha256(os.path.join(args.ref_dir, "modeling_l24sq_vit.py")),
    }
    with tempfile.TemporaryDirectory() as tmp:
        cfg_mod, mdl_mod = import_reference(args.ref_dir, tmp)
        with torch.no_grad():
            if args.real:
                tensors, name = real(mdl_mod, cfg_mod, args.ref_dir, meta)
            else:
                tensors, name = tiny(mdl_mod, cfg_mod, meta)
    out = os.path.join(ASSETS, name)
    safetensors.torch.save_file(tensors, out, metadata=meta)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
