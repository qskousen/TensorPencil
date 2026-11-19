//! Three one-evaluation samplers with no probe and at most one buffer of history:
//!
//!  - `gradient_estimation`: Euler plus `(ge_gamma - 1)` times the change in the
//!    derivative since the last step. Deterministic, one body for every family.
//!  - `lcm`: jump to the clean-image estimate, then re-noise it to the next sigma
//!    with the model's own `noise_scaling`, which is the one `CONST` dispatch here:
//!    `x + sigma * z` for eps, `sigma * z + (1 - sigma) * x` for flow.
//!  - `ddpm`: the ancestral DDPM posterior step, written in alpha_cumprod form for an
//!    eps model and run unchanged on every family, as ComfyUI runs it.
//!
//! The last two draw from the latent device's generator (`default_noise_sampler`)
//! on every step but the last.
const std = @import("std");
const noise = @import("noise.zig");
const sampler = @import("sampler.zig");

/// ComfyUI's default `ge_gamma`, which its `KSampler` never changes.
pub const ge_gamma: f32 = 2;

pub const GradientStepper = struct {
    gpa: std.mem.Allocator,
    sigmas: []const f32,
    denoised: []f32,
    old_d: []f32,
    have_old: bool = false,

    pub fn init(gpa: std.mem.Allocator, sigmas: []const f32, n: usize) !GradientStepper {
        const denoised = try gpa.alloc(f32, n);
        errdefer gpa.free(denoised);
        const old_d = try gpa.alloc(f32, n);
        return .{ .gpa = gpa, .sigmas = sigmas, .denoised = denoised, .old_d = old_d };
    }

    pub fn deinit(self: *GradientStepper) void {
        self.gpa.free(self.denoised);
        self.gpa.free(self.old_d);
        self.* = undefined;
    }

    pub fn step(self: *GradientStepper, x: []f32, v: []const f32, i: usize) void {
        const sigma = self.sigmas[i];
        const sigma_next = self.sigmas[i + 1];
        for (self.denoised, x, v) |*d, xi, vi| d.* = xi - sigma * vi;
        if (sigma_next == 0) {
            @memcpy(x, self.denoised);
        } else {
            const dt = sigma_next - sigma;
            // The reference gates on `i >= 1`; `have_old` also covers a resume that
            // was handed no history.
            const correct = i >= 1 and self.have_old;
            for (x, v, self.old_d) |*xi, d, od| {
                xi.* += d * dt;
                if (correct) xi.* += ((ge_gamma - 1) * (d - od)) * dt;
            }
        }
        @memcpy(self.old_d, v);
        self.have_old = true;
    }

    pub fn restore(self: *GradientStepper, old_d: []const f32) void {
        @memcpy(self.old_d, old_d);
        self.have_old = true;
    }
};

pub const Method = enum { lcm, ddpm };

pub const NoiseStepper = struct {
    gpa: std.mem.Allocator,
    method: Method,
    sigmas: []const f32,
    param: sampler.Parameterization,
    s_noise: f32,
    rng: noise.Generator,
    denoised: []f32,
    noise_buf: []f32,

    pub const Options = struct {
        /// lcm only; ddpm has no such dial.
        s_noise: f64 = 1,
        seed: u64 = 0,
        noise_src: noise.Source = .nv_philox,
    };

    pub fn init(gpa: std.mem.Allocator, method: Method, sigmas: []const f32, n: usize, param: sampler.Parameterization, opts: Options) !NoiseStepper {
        const denoised = try gpa.alloc(f32, n);
        errdefer gpa.free(denoised);
        const noise_buf = try gpa.alloc(f32, n);
        return .{
            .gpa = gpa,
            .method = method,
            .sigmas = sigmas,
            .param = param,
            .s_noise = @floatCast(opts.s_noise),
            .rng = .init(opts.seed, opts.noise_src),
            .denoised = denoised,
            .noise_buf = noise_buf,
        };
    }

    pub fn deinit(self: *NoiseStepper) void {
        self.gpa.free(self.denoised);
        self.gpa.free(self.noise_buf);
        self.* = undefined;
    }

    fn draws(self: *const NoiseStepper, i: usize) bool {
        return self.sigmas[i + 1] > 0;
    }

    pub fn step(self: *NoiseStepper, x: []f32, v: []const f32, i: usize) void {
        const sigma = self.sigmas[i];
        const sn = self.sigmas[i + 1];
        for (self.denoised, x, v) |*d, xi, vi| d.* = xi - sigma * vi;
        switch (self.method) {
            .lcm => {
                @memcpy(x, self.denoised);
                if (!self.draws(i)) return;
                self.rng.randn(self.noise_buf);
                // The reference multiplies only when s_noise is not 1.
                if (self.s_noise != 1) for (self.noise_buf) |*z| {
                    z.* *= self.s_noise;
                };
                switch (self.param) {
                    .eps => for (x, self.noise_buf) |*xi, z| {
                        xi.* = z * sn + xi.*;
                    },
                    .flow => for (x, self.noise_buf) |*xi, z| {
                        xi.* = sn * z + (1 - sn) * xi.*;
                    },
                }
            },
            .ddpm => {
                // `generic_step_sampler` over `DDPMSampler_step`. The scalars are 0-dim
                // f32 tensors there, and `1 - alpha` cancels to a few bits, so they
                // are formed in f32 in the reference's order.
                const ac = 1 / (sigma * sigma + 1);
                const acp = 1 / (sn * sn + 1);
                const alpha = ac / acp;
                const one_m_alpha = 1 - alpha;
                const c_in = @sqrt(1 + sigma * sigma);
                const c_mu = @sqrt(1 / alpha);
                const c_sq = @sqrt(1 - ac);
                const c_out: f32 = if (sn != 0) @sqrt(1 + sn * sn) else 1;
                const c_z = @sqrt(one_m_alpha * (1 - acp) / (1 - ac));
                const draw = self.draws(i);
                if (draw) self.rng.randn(self.noise_buf);
                for (x, v, self.noise_buf) |*xi, e, z| {
                    var mu = c_mu * (xi.* / c_in - one_m_alpha * e / c_sq);
                    if (draw) mu += c_z * z;
                    xi.* = mu * c_out;
                }
            },
        }
    }

    pub fn fastForward(self: *NoiseStepper, steps_done: usize) void {
        for (0..@min(steps_done, self.sigmas.len - 1)) |i| {
            if (self.draws(i)) self.rng.randn(self.noise_buf);
        }
    }
};

test "gradient_estimation is euler on its first step and lands on the estimate" {
    const gpa = std.testing.allocator;
    const sigmas = try sampler.sdSchedule(gpa, 4);
    defer gpa.free(sigmas);
    var st = try GradientStepper.init(gpa, sigmas, 3);
    defer st.deinit();
    var a = [_]f32{ 1, -2, 0.5 };
    var b = a;
    const v = [_]f32{ 0.1, 0.2, -0.3 };
    st.step(&a, &v, 0);
    sampler.eulerStep(&b, &v, sigmas[0], sigmas[1]);
    try std.testing.expectEqualSlices(f32, &b, &a);
    st.step(&a, &v, 1);
    st.step(&a, &v, 2);
    st.step(&a, &v, 3);
    try std.testing.expectEqualSlices(f32, st.denoised, &a);
}
