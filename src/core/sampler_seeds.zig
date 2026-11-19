//! The single-step exponential integrators in data prediction and half-logSNR time,
//! one `sample_seeds_2` / `sample_seeds_3` body each in ComfyUI:
//!
//!  - `seeds_2`: one probe at `r = 1/2`, the `phi_1` combination.
//!  - `exp_heun_2_x0`: `seeds_2` with `r = 1`, the `phi_2` combination, eta and
//!    s_noise forced to 0. The probe sits on the destination's lambda.
//!  - `seeds_3`: probes at 1/3 and 2/3 of the step.
//!
//! They dispatch on `CONST` through the half-logSNR and offset the first sigma, as
//! the SDE samplers do, but draw from the latent device's generator
//! (`default_noise_sampler`), not a Brownian tree: one draw per stage, none on the
//! last step. The noise is carried across a step's stages, decayed by each segment.
const std = @import("std");
const noise = @import("noise.zig");
const sampler = @import("sampler.zig");

pub const Variant = enum { seeds_2, seeds_3, exp_heun_2_x0 };

pub const Options = struct {
    eta: f64 = 1,
    s_noise: f64 = 1,
    seed: u64 = 0,
    noise_src: noise.Source = .nv_philox,
};

pub const SeedsStepper = struct {
    gpa: std.mem.Allocator,
    variant: Variant,
    sigmas: []f32,
    param: sampler.Parameterization,
    eta: f64,
    s_noise: f64,
    rng: noise.Generator,
    /// The first evaluation's clean-image estimate.
    denoised: []f32,
    /// Each probe's latent, overwritten by its clean-image estimate once evaluated.
    x2: []f32,
    v2: []f32,
    /// seeds_3's second probe; empty for the others.
    x3: []f32,
    v3: []f32,
    /// The noise carried from stage to stage within one step.
    sde: []f32,
    noise_buf: []f32,

    /// Offsets `sigmas[0]` on a flow model.
    pub fn init(
        gpa: std.mem.Allocator,
        variant: Variant,
        sigmas: []f32,
        n: usize,
        param: sampler.Parameterization,
        opts: Options,
        table: sampler.SigmaTable,
    ) !SeedsStepper {
        std.debug.assert(sigmas.len >= 2);
        std.debug.assert(n > 0);
        const denoised = try gpa.alloc(f32, n);
        errdefer gpa.free(denoised);
        const x2 = try gpa.alloc(f32, n);
        errdefer gpa.free(x2);
        const v2 = try gpa.alloc(f32, n);
        errdefer gpa.free(v2);
        const n3: usize = if (variant == .seeds_3) n else 0;
        const x3 = try gpa.alloc(f32, n3);
        errdefer gpa.free(x3);
        const v3 = try gpa.alloc(f32, n3);
        errdefer gpa.free(v3);
        const sde = try gpa.alloc(f32, n);
        errdefer gpa.free(sde);
        const noise_buf = try gpa.alloc(f32, n);
        errdefer gpa.free(noise_buf);

        _ = sampler.offsetFirstSigma(sigmas, param, table);
        const det = variant == .exp_heun_2_x0;
        return .{
            .gpa = gpa,
            .variant = variant,
            .sigmas = sigmas,
            .param = param,
            .eta = if (det) 0 else opts.eta,
            .s_noise = if (det) 0 else opts.s_noise,
            .rng = .init(opts.seed, opts.noise_src),
            .denoised = denoised,
            .x2 = x2,
            .v2 = v2,
            .x3 = x3,
            .v3 = v3,
            .sde = sde,
            .noise_buf = noise_buf,
        };
    }

    pub fn deinit(self: *SeedsStepper) void {
        self.gpa.free(self.denoised);
        self.gpa.free(self.x2);
        self.gpa.free(self.v2);
        self.gpa.free(self.x3);
        self.gpa.free(self.v3);
        self.gpa.free(self.sde);
        self.gpa.free(self.noise_buf);
        self.* = undefined;
    }

    fn injects(self: *const SeedsStepper) bool {
        return self.eta > 0 and self.s_noise > 0;
    }

    fn drawsAt(self: *const SeedsStepper, i: usize) usize {
        if (!self.injects() or self.sigmas[i + 1] == 0) return 0;
        return if (self.variant == .seeds_3) 3 else 2;
    }

    pub fn step(self: *SeedsStepper, x: []f32, v: []const f32, i: usize, model: sampler.Model) !void {
        std.debug.assert(x.len == self.denoised.len);
        std.debug.assert(i + 1 < self.sigmas.len);
        const sigma = self.sigmas[i];
        const sigma_next = self.sigmas[i + 1];
        {
            const s: f32 = sigma;
            for (self.denoised, x, v) |*d, xi, vi| d.* = xi - s * vi;
        }
        if (sigma_next == 0) {
            @memcpy(x, self.denoised);
            return;
        }
        const ls = self.param.halfLogSnr(sigma);
        const lt = self.param.halfLogSnr(sigma_next);
        const h = lt - ls;
        switch (self.variant) {
            .seeds_2 => try self.twoStage(x, sigma, sigma_next, ls, lt, h, 0.5, .phi_1, model),
            .exp_heun_2_x0 => try self.twoStage(x, sigma, sigma_next, ls, lt, h, 1.0, .phi_2, model),
            .seeds_3 => try self.threeStage(x, sigma, sigma_next, ls, lt, h, model),
        }
    }

    /// The stage from `x` to the probe at fraction `r`, into `out`, starting the
    /// carried noise. Returns the probe's sigma.
    fn firstProbe(self: *SeedsStepper, out: []f32, x: []const f32, sigma: f32, ls: f64, lt: f64, h: f64, r: f64) f64 {
        const l1 = torchLerp(ls, lt, r);
        const s1 = self.param.sigmaFor(l1);
        const a1 = s1 * @exp(l1);
        const h_eta = h * (self.eta + 1);
        const cx: f32 = @floatCast(s1 / sigma * @exp(-r * h * self.eta));
        const cd: f32 = @floatCast(a1 * std.math.expm1(-r * h_eta));
        for (out, x, self.denoised) |*o, xi, d| o.* = cx * xi - cd * d;
        if (self.injects()) {
            self.rng.randn(self.noise_buf);
            const cz: f32 = @floatCast(@sqrt(-std.math.expm1(-2 * r * h * self.eta)));
            const cn: f32 = @floatCast(s1 * self.s_noise);
            for (out, self.sde, self.noise_buf) |*o, *e, z| {
                e.* = cz * z;
                o.* += e.* * cn;
            }
        }
        return s1;
    }

    /// Decays the carried noise over the segment `seg = (r_from - r_to) * h * eta`,
    /// adds a fresh draw for it and applies it at `sigma_to`.
    fn carryNoise(self: *SeedsStepper, out: []f32, seg: f64, sigma_to: f64) void {
        self.rng.randn(self.noise_buf);
        const decay: f32 = @floatCast(@exp(seg));
        const cz: f32 = @floatCast(@sqrt(-std.math.expm1(2 * seg)));
        const cn: f32 = @floatCast(sigma_to * self.s_noise);
        for (out, self.sde, self.noise_buf) |*o, *e, z| {
            e.* = e.* * decay + cz * z;
            o.* += e.* * cn;
        }
    }

    /// Evaluates the probe in `xp` at `sp`, leaving its clean-image estimate in `xp`.
    fn evalProbe(xp: []f32, vp: []f32, sp: f64, model: sampler.Model) !void {
        const s: f32 = @floatCast(sp);
        try model.predict(vp, xp, s);
        for (xp, vp) |*o, vi| o.* -= s * vi;
    }

    fn twoStage(
        self: *SeedsStepper,
        x: []f32,
        sigma: f32,
        sigma_next: f32,
        ls: f64,
        lt: f64,
        h: f64,
        r: f64,
        solver: enum { phi_1, phi_2 },
        model: sampler.Model,
    ) !void {
        const s1 = self.firstProbe(self.x2, x, sigma, ls, lt, h, r);
        try evalProbe(self.x2, self.v2, s1, model);
        const d2 = self.x2;

        const sn: f64 = sigma_next;
        const h_eta = h * (self.eta + 1);
        const at = sn * @exp(lt);
        const cx: f32 = @floatCast(sn / sigma * @exp(-h * self.eta));
        switch (solver) {
            .phi_1 => {
                const fac: f32 = @floatCast(1 / (2 * r));
                const c: f32 = @floatCast(at * std.math.expm1(-h_eta));
                for (x, self.denoised, d2) |*xi, d, e| xi.* = cx * xi.* - c * lerp32(d, e, fac);
            },
            .phi_2 => {
                const b2 = eiPhi2(-h_eta) / r;
                const b1 = std.math.expm1(-h_eta) - b2;
                const c1: f32 = @floatCast(b1);
                const c2: f32 = @floatCast(b2);
                const ca: f32 = @floatCast(at);
                for (x, self.denoised, d2) |*xi, d, e| xi.* = cx * xi.* - ca * (c1 * d + c2 * e);
            },
        }
        if (self.injects()) self.carryNoise(x, (r - 1) * h * self.eta, sn);
    }

    fn threeStage(self: *SeedsStepper, x: []f32, sigma: f32, sigma_next: f32, ls: f64, lt: f64, h: f64, model: sampler.Model) !void {
        const r1: f64 = 1.0 / 3.0;
        const r2: f64 = 2.0 / 3.0;
        const h_eta = h * (self.eta + 1);

        const s1 = self.firstProbe(self.x2, x, sigma, ls, lt, h, r1);
        try evalProbe(self.x2, self.v2, s1, model);
        const d2 = self.x2;

        const l2 = torchLerp(ls, lt, r2);
        const s2 = self.param.sigmaFor(l2);
        {
            const a2 = s2 * @exp(l2);
            const a32 = r2 / r1 * eiPhi2(-r2 * h_eta);
            const a31 = std.math.expm1(-r2 * h_eta) - a32;
            const cx: f32 = @floatCast(s2 / sigma * @exp(-r2 * h * self.eta));
            const ca: f32 = @floatCast(a2);
            const c1: f32 = @floatCast(a31);
            const c2: f32 = @floatCast(a32);
            for (self.x3, x, self.denoised, d2) |*o, xi, d, e| o.* = cx * xi - ca * (c1 * d + c2 * e);
            if (self.injects()) self.carryNoise(self.x3, (r1 - r2) * h * self.eta, s2);
        }
        try evalProbe(self.x3, self.v3, s2, model);
        const d3 = self.x3;

        const sn: f64 = sigma_next;
        const b3 = eiPhi2(-h_eta) / r2;
        const b1 = std.math.expm1(-h_eta) - b3;
        const cx: f32 = @floatCast(sn / sigma * @exp(-h * self.eta));
        const ca: f32 = @floatCast(sn * @exp(lt));
        const c1: f32 = @floatCast(b1);
        const c3: f32 = @floatCast(b3);
        for (x, self.denoised, d3) |*xi, d, e| xi.* = cx * xi.* - ca * (c1 * d + c3 * e);
        if (self.injects()) self.carryNoise(x, (r2 - 1) * h * self.eta, sn);
    }

    pub fn fastForward(self: *SeedsStepper, steps_done: usize) void {
        for (0..@min(steps_done, self.sigmas.len - 1)) |i| {
            for (0..self.drawsAt(i)) |_| self.rng.randn(self.noise_buf);
        }
    }
};

/// `ei_h_phi_2(h) = (expm1(h) - h) / h`.
fn eiPhi2(h: f64) f64 {
    return (std.math.expm1(h) - h) / h;
}

/// `torch.lerp`, which takes the far end's form at weights of one half and above.
fn torchLerp(a: f64, b: f64, w: f64) f64 {
    return if (w < 0.5) a + w * (b - a) else b - (b - a) * (1 - w);
}

fn lerp32(a: f32, b: f32, w: f32) f32 {
    return if (w < 0.5) a + w * (b - a) else b - (b - a) * (1 - w);
}

test "exp_heun_2_x0 draws nothing and ignores eta" {
    const gpa = std.testing.allocator;
    const n = 16;
    var out: [2][n]f32 = undefined;
    for (&out, [_]f64{ 0, 1 }) |*dst, eta| {
        const sigmas = try sampler.sdSchedule(gpa, 5);
        defer gpa.free(sigmas);
        var st = try SeedsStepper.init(gpa, .exp_heun_2_x0, sigmas, n, .eps, .{ .eta = eta, .seed = @intFromFloat(eta) }, .{ .flux = sampler.default_shift });
        defer st.deinit();
        var lin: Lin = .{};
        var x: [n]f32 = undefined;
        for (&x, 0..) |*xi, j| xi.* = @as(f32, @floatFromInt(j)) * 0.3 - 2;
        var v: [n]f32 = undefined;
        for (0..5) |i| {
            try lin.model().predict(&v, &x, sigmas[i]);
            try st.step(&x, &v, i, lin.model());
        }
        try std.testing.expectEqual(@as(usize, 0), st.drawsAt(0));
        dst.* = x;
    }
    try std.testing.expectEqualSlices(f32, &out[0], &out[1]);
}

test "a resumed seeds render continues the noise sequence" {
    const gpa = std.testing.allocator;
    const n = 16;
    const steps = 5;
    const run = struct {
        fn go(a: std.mem.Allocator, variant: Variant, x: *[n]f32, from: usize, to: usize) !void {
            const sigmas = try sampler.sdSchedule(a, steps);
            defer a.free(sigmas);
            var st = try SeedsStepper.init(a, variant, sigmas, n, .eps, .{ .seed = 9 }, .{ .flux = sampler.default_shift });
            defer st.deinit();
            st.fastForward(from);
            var lin: Lin = .{};
            var v: [n]f32 = undefined;
            for (from..to) |i| {
                try lin.model().predict(&v, x, sigmas[i]);
                try st.step(x, &v, i, lin.model());
            }
        }
    };
    for ([_]Variant{ .seeds_2, .seeds_3 }) |variant| {
        var straight: [n]f32 = undefined;
        for (&straight, 0..) |*xi, j| xi.* = @floatFromInt(j % 5);
        var split = straight;
        try run.go(gpa, variant, &straight, 0, steps);
        try run.go(gpa, variant, &split, 0, 2);
        try run.go(gpa, variant, &split, 2, steps);
        try std.testing.expectEqualSlices(f32, &straight, &split);
    }
}

const Lin = struct {
    fn predictFn(ctx: *anyopaque, v_out: []f32, x: []const f32, sigma: f32) anyerror!void {
        _ = ctx;
        _ = sigma;
        for (v_out, x) |*o, xi| o.* = 0.07 * xi + 0.2;
    }
    fn model(self: *Lin) sampler.Model {
        return .{ .ctx = self, .predictFn = predictFn };
    }
};
