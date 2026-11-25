//! The Nemotron-H device forward, written once over a backend adapter
//! (`nemotron_h_cuda.Dev`): `n` embedded rows in `bufs.x` through every block, at the
//! positions the adapter's cache is at. Does not advance the cache length.
//!
//! The adapter holds `cfg`, `lm` and `bufs` and supplies the ops: `norm` (a block's
//! input RMSNorm), `linear`, `view` (a byte range of a buffer), `add`, `siluMul`,
//! `relu2`, the Mamba2 steps (`convStep`, `scanStep`, `gatedNorm`), the attention steps
//! (`storeKv`, `attend`) and the routed experts (`experts`).
//!
//! The Mamba2 recurrence is serial in time, so a block's conv, scan and gated norm run a
//! token at a time while its projections run over all `n` rows; the per-token form is the
//! decode step itself.

const std = @import("std");
const nemotron_h = @import("nemotron_h.zig");
const ops = @import("tp_ops");

pub fn forward(d: anytype, n: usize) !void {
    const cfg = d.cfg;
    const b = d.bufs;
    const ctok = ops.cancel.token;
    for (d.lm.layers, 0..) |*layer, l| {
        if (ops.cancel.canceled(ctok)) return error.Canceled;
        try d.norm(l, n);
        switch (layer.*) {
            .mamba => |*ml| try mamba(d, ml, l, n),
            .attn => |*al| {
                try d.linear(b.q, b.normed, n, al.q);
                try d.linear(b.k, b.normed, n, al.k);
                try d.linear(b.v, b.normed, n, al.v);
                try d.storeKv(l, n);
                try d.attend(l, n);
                try d.linear(b.y, b.attn, n, al.o);
            },
            .moe => |*el| {
                try d.experts(l, el, n);
                try d.linear(b.shared, b.normed, n, el.shared_up);
                try d.relu2(b.shared, n * cfg.shared_ff);
                try d.linear(b.shared_out, b.shared, n, el.shared_down);
                try d.add(b.y, b.shared_out, n * cfg.hidden);
            },
        }
        try d.add(b.x, b.y, n * cfg.hidden);
    }
}

fn mamba(d: anytype, ml: *const nemotron_h.Mamba, l: usize, n: usize) !void {
    const cfg = d.cfg;
    const b = d.bufs;
    const inner = cfg.mamba.inner();
    const rows = cfg.inProjRows();
    try d.linear(b.proj, b.normed, n, ml.in);
    for (0..n) |t| {
        const row = try d.view(b.proj, t * rows * 4, rows * 4);
        try d.convStep(l, row);
        try d.scanStep(l, row);
        // z = silu(z) * y, in the in_proj row's z.
        const z = try d.view(row, 0, inner * 4);
        try d.siluMul(z, try d.view(b.conv, 0, inner * 4), inner);
        try d.gatedNorm(l, z, try d.view(b.ssm_y, t * inner * 4, inner * 4));
    }
    try d.linear(b.y, b.ssm_y, n, ml.out);
}
