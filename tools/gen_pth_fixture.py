#!/usr/bin/env python3
"""Generate src/core/assets/pth_fixture.{pth,json} and pth_nested.pth by running
torch.save, the writer `core/pth.zig` reads.

    /dump/venv-eg2/bin/python tools/gen_pth_fixture.py

The state dict is a module's own (so it carries `_metadata` and pickles through
OrderedDict + BUILD), plus the cases a reader gets wrong silently: two tensors
sharing one storage at an offset, a bf16 and an f16 tensor, an int64 buffer, a
0-d tensor, and a Parameter (`_rebuild_parameter`). `pth_nested.pth` wraps a
state dict under "state_dict" beside a non-tensor value, as Lightning saves.
"""
import json
import os
import sys

import torch

here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "core", "assets")


class M(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 4, 3)
        self.norm = torch.nn.GroupNorm(2, 4)
        self.register_buffer("steps", torch.tensor([7, -3, 2**40], dtype=torch.int64))


def main():
    torch.manual_seed(1234)
    m = M()
    sd = m.state_dict()
    base = torch.randn(12)
    sd["shared.a"] = base[:6]
    sd["shared.b"] = base[6:].view(2, 3)
    sd["half"] = torch.randn(2, 5).to(torch.float16)
    sd["bf16"] = torch.randn(3, 2).to(torch.bfloat16)
    sd["scalar"] = torch.tensor(0.25)
    sd["param"] = torch.nn.Parameter(torch.randn(4))

    # Teeth: the offset view must really share storage at a non-zero offset, and
    # the Parameter must survive as one, or the cases above test nothing.
    assert sd["shared.b"].untyped_storage().data_ptr() == sd["shared.a"].untyped_storage().data_ptr()
    assert sd["shared.b"].storage_offset() == 6
    assert isinstance(sd["param"], torch.nn.Parameter)
    assert hasattr(sd, "_metadata")

    torch.save(sd, os.path.join(here, "pth_fixture.pth"))
    want = {}
    for k, v in sd.items():
        t = v.detach()
        want[k] = {
            "dtype": {torch.float32: "f32", torch.float16: "f16", torch.bfloat16: "bf16", torch.int64: "i64"}[t.dtype],
            "shape": list(t.shape),
            "values": [int(x) for x in t.flatten().tolist()] if t.dtype == torch.int64
            else [float(x) for x in t.float().flatten().tolist()],
        }
    with open(os.path.join(here, "pth_fixture.json"), "w") as f:
        json.dump(want, f, sort_keys=True)

    nested = {"state_dict": {"w": torch.arange(6, dtype=torch.float32).view(2, 3)}, "epoch": 3}
    torch.save(nested, os.path.join(here, "pth_nested.pth"))
    print("wrote", len(want), "tensors", file=sys.stderr)


if __name__ == "__main__":
    main()
