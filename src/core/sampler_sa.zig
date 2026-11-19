//! `sa_solver`, the Stochastic Adams predictor-corrector: one evaluation per step,
//! up to four previous clean-image estimates, in data prediction and half-logSNR
//! time.
//!
//! The model is evaluated at the PREDICTED state, which is what the loop carries as
//! `x`; the corrected state is this stepper's own (`x_corr`). The corrector reuses the
//! noise the previous predictor drew, so that noise is state too, and both go in the
//! resume history beside the estimates.
//!
//! Noise is on (`tau = eta`) only for sigmas inside `[percent_to_sigma(0.8),
//! percent_to_sigma(0.2)]` of the model's own table, drawn from the latent device's
//! generator. ComfyUI's `KSampler` runs it at eta 1; the dial is its `SamplerSASolver`
//! node's.
const std = @import("std");
const noise = @import("noise.zig");
const sampler = @import("sampler.zig");

pub const predictor_order = 3;
pub const corrector_order = 4;
pub const max_order = @max(predictor_order, corrector_order);

pub const Options = struct {
    eta: f64 = 1,
    s_noise: f64 = 1,
    seed: u64 = 0,
    noise_src: noise.Source = .nv_philox,
};

pub const SaSolverStepper = struct {
    gpa: std.mem.Allocator,
    sigmas: []f32,
    lambdas: []f64,
    eta: f64,
    s_noise: f64,
    tau_hi: f64,
    tau_lo: f64,
    rng: noise.Generator,
    denoised: []f32,
    /// Previous estimates, oldest first; `n_preds` are valid.
    preds: [max_order][]f32,
    n_preds: usize = 0,
    x_corr: []f32,
    /// The previous predictor's noise, which the corrector adds back.
    noise: []f32,
    acc: []f32,
    h: f64 = 0,
    tau_t: f64 = 0,

    /// Offsets `sigmas[0]` on a flow model.
    pub fn init(
        gpa: std.mem.Allocator,
        sigmas: []f32,
        n: usize,
        param: sampler.Parameterization,
        opts: Options,
        table: sampler.SigmaTable,
    ) !SaSolverStepper {
        std.debug.assert(sigmas.len >= 2);
        std.debug.assert(n > 0);
        _ = sampler.offsetFirstSigma(sigmas, param, table);
        const lambdas = try gpa.alloc(f64, sigmas.len);
        errdefer gpa.free(lambdas);
        for (lambdas, sigmas) |*l, s| l.* = param.halfLogSnr(s);

        const denoised = try gpa.alloc(f32, n);
        errdefer gpa.free(denoised);
        var preds: [max_order][]f32 = undefined;
        var made: usize = 0;
        errdefer for (preds[0..made]) |p| gpa.free(p);
        for (&preds) |*p| {
            p.* = try gpa.alloc(f32, n);
            made += 1;
        }
        const x_corr = try gpa.alloc(f32, n);
        errdefer gpa.free(x_corr);
        const nb = try gpa.alloc(f32, n);
        errdefer gpa.free(nb);
        const acc = try gpa.alloc(f32, n);
        errdefer gpa.free(acc);
        @memset(nb, 0);

        return .{
            .gpa = gpa,
            .sigmas = sigmas,
            .lambdas = lambdas,
            .eta = opts.eta,
            .s_noise = opts.s_noise,
            .tau_hi = table.percentToSigma(0.2) orelse return error.NoSigmaTable,
            .tau_lo = table.percentToSigma(0.8) orelse return error.NoSigmaTable,
            .rng = .init(opts.seed, opts.noise_src),
            .denoised = denoised,
            .preds = preds,
            .x_corr = x_corr,
            .noise = nb,
            .acc = acc,
        };
    }

    pub fn deinit(self: *SaSolverStepper) void {
        self.gpa.free(self.lambdas);
        self.gpa.free(self.denoised);
        for (self.preds) |p| self.gpa.free(p);
        self.gpa.free(self.x_corr);
        self.gpa.free(self.noise);
        self.gpa.free(self.acc);
        self.* = undefined;
    }

    /// `get_tau_interval_func`, compared on f64 as the reference compares floats.
    fn tau(self: *const SaSolverStepper, sigma: f32) f64 {
        if (self.eta <= 0) return 0;
        const s: f64 = sigma;
        return if (self.tau_hi >= s and s >= self.tau_lo) self.eta else 0;
    }

    fn draws(self: *const SaSolverStepper, i: usize) bool {
        const sn = self.sigmas[i + 1];
        return sn != 0 and self.tau(sn) > 0 and self.s_noise > 0;
    }

    /// Appends `denoised`, dropping the oldest estimate once all are in use.
    fn pushPred(self: *SaSolverStepper) void {
        if (self.n_preds == max_order) {
            const oldest = self.preds[0];
            @memmove(self.preds[0 .. max_order - 1], self.preds[1..]);
            self.preds[max_order - 1] = oldest;
            self.n_preds -= 1;
        }
        @memcpy(self.preds[self.n_preds], self.denoised);
        self.n_preds += 1;
    }

    /// `acc = sum_k preds[k] * b[k]` over the newest `b.len` estimates, oldest first.
    fn combine(self: *SaSolverStepper, b: []const f64) void {
        const base = self.n_preds - b.len;
        @memset(self.acc, 0);
        for (b, 0..) |bk, k| {
            const c: f32 = @floatCast(bk);
            for (self.acc, self.preds[base + k]) |*a, p| a.* += p * c;
        }
    }

    pub fn step(self: *SaSolverStepper, x: []f32, v: []const f32, i: usize) void {
        std.debug.assert(x.len == self.denoised.len);
        std.debug.assert(i + 1 < self.sigmas.len);
        const sg = self.sigmas;
        const sigma = sg[i];
        const sigma_next = sg[i + 1];
        {
            const s: f32 = sigma;
            for (self.denoised, x, v) |*d, xi, vi| d.* = xi - s * vi;
        }
        self.pushPred();

        var p_order: usize = @min(predictor_order, self.n_preds);
        // The reference skips the corrector at `i == 0`, the one step with no earlier
        // estimate; keying on the estimates also covers a resume handed no history.
        var c_order: usize = if (self.n_preds < 2 or sigma_next == 0) 0 else @min(corrector_order, self.n_preds);
        if (sg[sg.len - 1] == 0) {
            p_order = @min(p_order, sg.len - 2 - i);
            c_order = @min(c_order, sg.len - 1 - i);
        }

        if (c_order == 0) {
            @memcpy(self.x_corr, x);
        } else {
            var b: [max_order]f64 = undefined;
            adamsCoeffs(b[0..c_order], sigma, self.lambdas[i + 1 - c_order .. i + 1], self.lambdas[i - 1], self.lambdas[i], self.tau_t);
            self.combine(b[0..c_order]);
            const cx: f32 = @floatCast(@as(f64, sigma) / sg[i - 1] * @exp(-(self.tau_t * self.tau_t) * self.h));
            const add_noise = self.tau_t > 0 and self.s_noise > 0;
            for (self.x_corr, self.acc, self.noise) |*xc, a, z| {
                xc.* = cx * xc.* + a;
                if (add_noise) xc.* += z;
            }
        }

        if (sigma_next == 0) {
            @memcpy(x, self.denoised);
            return;
        }
        self.tau_t = self.tau(sigma_next);
        var b: [max_order]f64 = undefined;
        adamsCoeffs(b[0..p_order], sigma_next, self.lambdas[i + 1 - p_order .. i + 1], self.lambdas[i], self.lambdas[i + 1], self.tau_t);
        self.combine(b[0..p_order]);
        self.h = self.lambdas[i + 1] - self.lambdas[i];
        const cx: f32 = @floatCast(@as(f64, sigma_next) / sigma * @exp(-(self.tau_t * self.tau_t) * self.h));
        for (x, self.x_corr, self.acc) |*xi, xc, a| xi.* = cx * xc + a;
        if (self.draws(i)) {
            self.rng.randn(self.noise);
            const c: f32 = @floatCast(@as(f64, sigma_next) * @sqrt(-std.math.expm1(-2 * self.tau_t * self.tau_t * self.h)) * self.s_noise);
            for (x, self.noise) |*xi, *z| {
                z.* *= c;
                xi.* += z.*;
            }
        }
    }

    pub fn fastForward(self: *SaSolverStepper, steps_done: usize) void {
        for (0..@min(steps_done, self.sigmas.len - 1)) |i| {
            if (self.draws(i)) self.rng.randn(self.noise);
        }
    }

    /// The buffers `restore` takes back, in its order: the corrected state, the
    /// carried noise, then the estimates oldest first.
    pub fn history(self: *const SaSolverStepper, out: *sampler.Stepper.History) void {
        if (self.n_preds == 0) return;
        out.push(self.x_corr);
        out.push(self.noise);
        for (self.preds[0..self.n_preds]) |p| out.push(p);
    }

    /// Reinstates the state before step `start_step`; the step size and noise level
    /// come back off the schedule. Call after `fastForward`.
    pub fn restore(self: *SaSolverStepper, start_step: usize, bufs: []const []const f32) void {
        if (start_step == 0 or bufs.len < 3) return;
        @memcpy(self.x_corr, bufs[0]);
        @memcpy(self.noise, bufs[1]);
        self.n_preds = @min(bufs.len - 2, max_order);
        for (self.preds[0..self.n_preds], bufs[2..][0..self.n_preds]) |p, b| @memcpy(p, b);
        self.h = self.lambdas[start_step] - self.lambdas[start_step - 1];
        self.tau_t = self.tau(self.sigmas[start_step]);
    }
};

/// `compute_stochastic_adams_b_coeffs` (not the simple order-2 form, which ComfyUI's
/// sampler never selects): the Lagrange basis over `lambdas` integrated against
/// `exp((1 + tau^2) x)` from `ls` to `lt`, scaled by `alpha_t`.
pub fn adamsCoeffs(out: []f64, sigma_next: f32, lambdas: []const f64, ls: f64, lt: f64, tau_t: f64) void {
    const n = out.len;
    std.debug.assert(n == lambdas.len and n >= 1 and n <= max_order);
    const tau_mul = 1 + tau_t * tau_t;
    const h = lt - ls;
    const decay = @exp(-tau_mul * h);

    // The integral of `exp(tau_mul x) x^p` by parts, with `exp(tau_mul lt)` factored
    // out: `e[p] = sum_{q <= p} (-1)^(p-q) p!/q! tau_mul^(q-p) (lt^q - ls^q decay)`.
    var e: [max_order]f64 = undefined;
    for (0..n) |p| {
        var acc: f64 = 0;
        var c: f64 = 1;
        var q: usize = p + 1;
        while (q > 0) {
            q -= 1;
            const term = std.math.pow(f64, lt, @floatFromInt(q)) - std.math.pow(f64, ls, @floatFromInt(q)) * decay;
            acc += c * term;
            c *= -@as(f64, @floatFromInt(q)) / tau_mul;
        }
        e[p] = acc;
    }

    // Solve `V^T L = e` with `V[k][p] = lambdas[k]^p`, partial pivoting.
    var a: [max_order][max_order + 1]f64 = undefined;
    for (0..n) |p| {
        for (0..n) |k| a[p][k] = std.math.pow(f64, lambdas[k], @floatFromInt(p));
        a[p][n] = e[p];
    }
    for (0..n) |col| {
        var piv = col;
        for (col + 1..n) |r| if (@abs(a[r][col]) > @abs(a[piv][col])) {
            piv = r;
        };
        std.mem.swap([max_order + 1]f64, &a[col], &a[piv]);
        for (col + 1..n) |r| {
            const f = a[r][col] / a[col][col];
            for (col..n + 1) |k| a[r][k] -= f * a[col][k];
        }
    }
    var l: [max_order]f64 = undefined;
    var r = n;
    while (r > 0) {
        r -= 1;
        var s = a[r][n];
        for (r + 1..n) |k| s -= a[r][k] * l[k];
        l[r] = s / a[r][r];
    }
    const alpha_t = @as(f64, sigma_next) * @exp(lt);
    for (out, l[0..n]) |*o, li| o.* = alpha_t * li;
}

test "adamsCoeffs at order one is the exponential integrator's first-order weight" {
    // One estimate: `alpha_t * -expm1(-(1 + tau^2) h)`.
    var b: [1]f64 = undefined;
    for ([_]f64{ 0, 1 }) |tau_t| {
        adamsCoeffs(&b, 0.5, &.{0.3}, 0.3, 0.9, tau_t);
        const tm = 1 + tau_t * tau_t;
        const want = 0.5 * @exp(0.9) * -std.math.expm1(-tm * 0.6);
        try std.testing.expectApproxEqRel(want, b[0], 1e-12);
    }
    // Weights of any order sum to the first-order one: a constant estimate is
    // integrated exactly.
    var b4: [4]f64 = undefined;
    var b1: [1]f64 = undefined;
    adamsCoeffs(&b4, 0.4, &.{ -1.0, -0.4, 0.1, 0.5 }, 0.5, 1.1, 1);
    adamsCoeffs(&b1, 0.4, &.{0.5}, 0.5, 1.1, 1);
    try std.testing.expectApproxEqRel(b1[0], b4[0] + b4[1] + b4[2] + b4[3], 1e-9);
}
