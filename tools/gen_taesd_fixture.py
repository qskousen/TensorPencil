#!/usr/bin/env python3
"""Generate src/models/assets/taesd_narrow.{pth,json} and taesd_narrow_gn.pth by
running ComfyUI's own TAESD classes (comfy/taesd/taesd.py).

    /home/qt/genai/comfyui/nvenv/bin/python tools/gen_taesd_fixture.py [--comfy /home/qt/genai/comfyui]

ComfyUI's Decoder hard-codes 64 channels; this builds the same Sequential, index
for index, at width 8 from the same `conv`, `Block` and `Clamp`, so the fixture is
small enough to embed and still pins the layer order, the Block's residual, the
nearest upsample and the input clamp. `disable_weight_init` leaves weights
uninitialized, so every parameter is drawn here. The GN file is the Flux 2 shape
(GroupNorm pool in blocks 3-5), which the loader must refuse.
"""
import argparse
import json
import os
import sys

import torch
import torch.nn as nn

ap = argparse.ArgumentParser()
ap.add_argument("--comfy", default="/home/qt/genai/comfyui")
ap.add_argument("--real", metavar="VAE_APPROX_DIR",
                help="also write taesd_real.json from the real decoders in this folder (gated test)")
args = ap.parse_args()
sys.path.insert(0, args.comfy)
from comfy.taesd.taesd import TAESD, Block, Clamp, conv  # noqa: E402

out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "models", "assets")


def narrow(n, lc, gn):
    return nn.Sequential(
        Clamp(), conv(lc, n), nn.ReLU(),
        Block(n, n, gn), Block(n, n, gn), Block(n, n, gn), nn.Upsample(scale_factor=2), conv(n, n, bias=False),
        Block(n, n), Block(n, n), Block(n, n), nn.Upsample(scale_factor=2), conv(n, n, bias=False),
        Block(n, n), Block(n, n), Block(n, n), nn.Upsample(scale_factor=2), conv(n, n, bias=False),
        Block(n, n), conv(n, 3),
    )


def init(m):
    g = torch.Generator().manual_seed(77)
    with torch.no_grad():
        for name, p in m.named_parameters():
            fan_in = p[0].numel() if p.dim() > 1 else 1
            p.copy_(torch.randn(p.shape, generator=g) / fan_in ** 0.5 * (1.0 if p.dim() > 1 else 0.1))


def main():
    n, lc, zh, zw = 8, 4, 3, 4
    dec = narrow(n, lc, False)
    init(dec)
    latent = torch.randn(1, lc, zh, zw, generator=torch.Generator().manual_seed(5)) * 2.5
    with torch.no_grad():
        y = dec(latent)[0]  # [3, 8zh, 8zw]
    # Teeth: the clamp must bite somewhere, or tanh(x/3)*3 is untested.
    assert latent.abs().max() > 3.0
    assert y.shape == (3, 8 * zh, 8 * zw)
    torch.save(dec.state_dict(), os.path.join(out_dir, "taesd_narrow.pth"))
    with open(os.path.join(out_dir, "taesd_narrow.json"), "w") as f:
        json.dump({
            "zh": zh, "zw": zw,
            "latent": latent[0].flatten().tolist(),
            "out": y.permute(1, 2, 0).flatten().tolist(),
        }, f)

    gn = narrow(n, 32, True)
    init(gn)
    assert "3.pool.0.weight" in gn.state_dict()
    torch.save(gn.state_dict(), os.path.join(out_dir, "taesd_narrow_gn.pth"))
    print("wrote taesd fixtures", file=sys.stderr)
    if args.real:
        real(args.real)


def real(folder):
    import hashlib
    cases = []
    for name, lc in (("taesd_decoder", 4), ("taesdxl_decoder", 4), ("taef1_decoder", 16)):
        path = os.path.join(folder, name + ".pth")
        t = TAESD(None, path, latent_channels=lc)
        # `TAESD.decode` is decoder((x - shift) * scale) * 2 - 1; for these widths the
        # shift and scale are the identity, so the decoder's own output is the reference.
        assert float(t.vae_scale) == 1.0 and float(t.vae_shift) == 0.0
        zh, zw = 3, 4
        latent = torch.randn(1, lc, zh, zw, generator=torch.Generator().manual_seed(11)) * 1.5
        with torch.no_grad():
            y = t.taesd_decoder(latent)[0]
        cases.append({
            "file": name + ".pth",
            "sha256": hashlib.sha256(open(path, "rb").read()).hexdigest(),
            "zh": zh, "zw": zw,
            "latent": latent[0].flatten().tolist(),
            "out": y.permute(1, 2, 0).flatten().tolist(),
        })
    with open(os.path.join(out_dir, "taesd_real.json"), "w") as f:
        json.dump(cases, f)
    print("wrote taesd_real.json", file=sys.stderr)


if __name__ == "__main__":
    main()
