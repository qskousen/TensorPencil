//! CPU steps of the recurrent layers, one token at a time: the depthwise causal conv
//! that qwen35's gated-DeltaNet and Nemotron-H's Mamba2 layers both run ahead of their
//! state update, and the Mamba2 state update itself.

const std = @import("std");

/// One token through a per-channel causal conv of `taps` taps, then SiLU. `state` holds
/// each channel's previous `taps - 1` inputs, oldest first, and rolls forward one; `w` is
/// [channels][taps] with w[0] on the oldest input.
pub fn convStep(state: []f32, w: []const f32, bias: ?[]const f32, x: []const f32, out: []f32, channels: usize, taps: usize) void {
    for (0..channels) |c| {
        const st = state[c * (taps - 1) ..][0 .. taps - 1];
        const wc = w[c * taps ..][0..taps];
        var acc: f32 = wc[taps - 1] * x[c];
        for (0..taps - 1) |k| acc += wc[k] * st[k];
        if (bias) |b| acc += b[c];
        for (0..taps - 2) |k| st[k] = st[k + 1];
        st[taps - 2] = x[c];
        out[c] = acc / (1.0 + @exp(-acc));
    }
}

pub fn softplus(x: f32) f32 {
    return if (x > 20) x else @log(1 + @exp(x));
}

pub const Mamba2 = struct {
    heads: usize,
    head_dim: usize,
    groups: usize,
    state: usize,

    pub fn inner(self: Mamba2) usize {
        return self.heads * self.head_dim;
    }

    /// The B/C group head `h` reads: groups are consecutive runs of heads.
    pub fn group(self: Mamba2, h: usize) usize {
        return h / (self.heads / self.groups);
    }

    pub fn stateLen(self: Mamba2) usize {
        return self.heads * self.head_dim * self.state;
    }
};

/// One token of the Mamba2 update, per head h with dt = softplus(dt_raw[h] + dt_bias[h]):
///   S[h][p][n] = S[h][p][n] * exp(dt * a[h]) + dt * x[h][p] * B[g][n]
///   y[h][p]    = sum_n S[h][p][n] * C[g][n] + d[h] * x[h][p]
/// `a` is the negative decay rate (-exp(A_log)), `s` is [heads][head_dim][state].
pub fn mamba2Step(m: Mamba2, s: []f32, x: []const f32, b: []const f32, c: []const f32, dt_raw: []const f32, dt_bias: []const f32, a: []const f32, d: []const f32, y: []f32) void {
    for (0..m.heads) |h| {
        const dt = softplus(dt_raw[h] + dt_bias[h]);
        const decay = @exp(dt * a[h]);
        const g = m.group(h);
        const bg = b[g * m.state ..][0..m.state];
        const cg = c[g * m.state ..][0..m.state];
        for (0..m.head_dim) |p| {
            const xp = x[h * m.head_dim + p];
            const row = s[(h * m.head_dim + p) * m.state ..][0..m.state];
            const dx = dt * xp;
            var acc: f32 = 0;
            for (row, bg, cg) |*sv, bv, cv| {
                sv.* = sv.* * decay + dx * bv;
                acc += sv.* * cv;
            }
            y[h * m.head_dim + p] = acc + d[h] * xp;
        }
    }
}

test "mamba2Step accumulates a decayed outer product and reads it through C" {
    const m: Mamba2 = .{ .heads = 2, .head_dim = 1, .groups = 1, .state = 2 };
    var s = [_]f32{ 1, 2, 3, 4 };
    const x = [_]f32{ 2, -1 };
    const b = [_]f32{ 0.5, 1 };
    const c = [_]f32{ 1, -1 };
    const dt_raw = [_]f32{ 0, 1 };
    const zero = [_]f32{ 0, 0 };
    const a = [_]f32{ -1, -0.5 };
    const d = [_]f32{ 0.25, 2 };
    var y: [2]f32 = undefined;
    mamba2Step(m, &s, &x, &b, &c, &dt_raw, &zero, &a, &d, &y);
    for (0..2) |h| {
        const dt = softplus(dt_raw[h]);
        const decay = @exp(dt * a[h]);
        const s0 = [_]f32{ 1, 2, 3, 4 };
        var want: f32 = d[h] * x[h];
        for (0..2) |n| {
            const sv = s0[h * 2 + n] * decay + dt * x[h] * b[n];
            try std.testing.expectApproxEqAbs(sv, s[h * 2 + n], 1e-6);
            want += sv * c[n];
        }
        try std.testing.expectApproxEqAbs(want, y[h], 1e-6);
    }
}
