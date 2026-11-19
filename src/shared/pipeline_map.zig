//! The settings enums against the pipeline's. They are separate enums because
//! the config's carry UI labels and a stable serialized spelling, and each map
//! is written out rather than derived from tag names so a member with no twin
//! is a compile error here, not a silently wrong row.
const std = @import("std");
const tp = @import("TensorPencil");
const pipeline = tp.pipeline;
const config = @import("config.zig");

/// `auto` resolves to this machine's devices, so call it where the engine runs.
pub fn toPipelineBackend(b: config.Backend) pipeline.Backend {
    return switch (b) {
        .cpu => .cpu,
        .vulkan => .vulkan,
        .zig_cuda => .zig_cuda,
        .cuda => .cuda,
        .auto => pipeline.detectBackend(),
    };
}

/// The backend `b` names, or null for `auto`, which a client cannot resolve for a
/// host it does not run on.
pub fn explicitBackend(b: config.Backend) ?pipeline.Backend {
    return if (b == .auto) null else toPipelineBackend(b);
}

pub fn fromPipelineBackend(b: pipeline.Backend) config.Backend {
    return switch (b) {
        .cpu => .cpu,
        .vulkan => .vulkan,
        .zig_cuda => .zig_cuda,
        .cuda => .cuda,
    };
}

pub fn toPipelineVae(v: config.VaeDecode) pipeline.VaeDecode {
    return switch (v) {
        .auto => .auto,
        .whole => .whole,
        .gpu_tiled => .gpu_tiled,
        .cpu_tiled => .cpu_tiled,
    };
}

pub fn toPipelineAct(p: config.Precision) ?pipeline.Act {
    return switch (p) {
        .auto => null,
        .f32 => .f32,
        .f16 => .f16,
        .bf16 => .bf16,
    };
}

pub fn toPipelineSyntax(s: config.PromptSyntax) pipeline.PromptSyntax {
    return switch (s) {
        .comfy => .comfy,
        .a1111 => .a1111,
    };
}

pub fn toPipelineCondShape(s: config.CondShape) pipeline.CondNoise.Shape {
    return switch (s) {
        .shared => .shared,
        .independent => .independent,
    };
}

pub fn toPipelineSteerMode(c: config.SteerMode) pipeline.CondNoise.Mode {
    return switch (c) {
        .prompt => .prompt,
        .empty => .empty,
        .orthogonal => .orthogonal,
        .concat => .concat,
    };
}

/// The saved conditioning noise and steering as a render takes them. The result
/// borrows `c`'s text and points into `steers`. A term with no text or no scale is
/// dropped, as the studio drops it: each one costs a text-encoder forward.
pub fn condNoise(c: *const config.Config, steers: *[config.max_steers]pipeline.CondNoise.Steer) pipeline.CondNoise {
    var n: usize = 0;
    for (c.cond_steers.slice()) |*t| {
        const s: pipeline.CondNoise.Steer = .{ .text = t.text.slice(), .scale = t.scale, .mode = toPipelineSteerMode(t.mode) };
        if (!s.on()) continue;
        steers[n] = s;
        n += 1;
    }
    return .{
        // The toggle is the switch: an empty curve is off on the engine side.
        .curve = if (c.cond_noise) c.cond_noise_curve.slice() else "",
        .amount = c.cond_noise_amount,
        .shape = toPipelineCondShape(c.cond_noise_shape),
        .keep_norm = c.cond_noise_keep_norm,
        .neg_scale = c.cond_noise_negative,
        .steers = steers[0..n],
    };
}

pub fn toPipelineActOp(o: config.ActOp) pipeline.dit_act.Op {
    return switch (o) {
        .add => .add,
        .gain => .gain,
    };
}

pub fn toPipelineCompat(c: config.Compat) pipeline.Compat {
    return switch (c) {
        .comfy => .comfy,
        .a1111 => .a1111,
    };
}

pub fn toPipelineEmphasis(e: config.Emphasis) pipeline.Emphasis {
    return switch (e) {
        .original => .original,
        .no_norm => .no_norm,
        .ignore => .ignore,
    };
}

/// The two enums share their names; a member missing from either fails here.
pub fn toPipelineSampler(s: config.Sampler) tp.sampler.Kind {
    return switch (s) {
        inline else => |t| @field(tp.sampler.Kind, @tagName(t)),
    };
}

/// `.default` -> null, meaning "the architecture's own", which
/// `Session.scheduleWith` resolves per family.
pub fn toPipelineScheduler(s: config.Scheduler) ?tp.sampler.Scheduler {
    return switch (s) {
        .default => null,
        .normal => .normal,
        .karras => .karras,
        .exponential => .exponential,
        .sgm_uniform => .sgm_uniform,
        .simple => .simple,
        .ddim_uniform => .ddim_uniform,
        .beta => .beta,
        .linear_quadratic => .linear_quadratic,
        .kl_optimal => .kl_optimal,
        .reference => .reference,
        .turbo => .turbo,
    };
}

/// The inverses, for a form seeded from a render that already happened.
pub fn fromPipelineSampler(k: tp.sampler.Kind) config.Sampler {
    return switch (k) {
        inline else => |t| @field(config.Sampler, @tagName(t)),
    };
}

pub fn fromPipelineScheduler(s: ?tp.sampler.Scheduler) config.Scheduler {
    const v = s orelse return .default;
    return switch (v) {
        .normal => .normal,
        .karras => .karras,
        .exponential => .exponential,
        .sgm_uniform => .sgm_uniform,
        .simple => .simple,
        .ddim_uniform => .ddim_uniform,
        .beta => .beta,
        .linear_quadratic => .linear_quadratic,
        .kl_optimal => .kl_optimal,
        .reference => .reference,
        .turbo => .turbo,
    };
}

/// Round a requested edge to a multiple of 16 (the pipeline's requirement)
/// within sane bounds.
pub fn clampDim(n: usize) usize {
    const c = std.math.clamp(n, 256, 4096);
    return c / 16 * 16;
}

test "clampDim rounds to multiple of 16 within bounds" {
    try std.testing.expectEqual(@as(usize, 1024), clampDim(1024));
    try std.testing.expectEqual(@as(usize, 1024), clampDim(1030));
    try std.testing.expectEqual(@as(usize, 256), clampDim(10));
    try std.testing.expectEqual(@as(usize, 4096), clampDim(99999));
    try std.testing.expectEqual(@as(usize, 512), clampDim(519));
}

test "auto names no backend a client could check, and resolves to one where it runs" {
    try std.testing.expectEqual(@as(?pipeline.Backend, null), explicitBackend(.auto));
    try std.testing.expectEqual(@as(?pipeline.Backend, .vulkan), explicitBackend(.vulkan));
    try std.testing.expectEqual(pipeline.detectBackend(), toPipelineBackend(.auto));
}

test "the sampler and scheduler maps invert each other" {
    inline for (@typeInfo(config.Sampler).@"enum".field_values) |value| {
        const s: config.Sampler = @fromBackingInt(value);
        try std.testing.expectEqual(s, fromPipelineSampler(toPipelineSampler(s)));
    }
    inline for (@typeInfo(config.Scheduler).@"enum".field_values) |value| {
        const s: config.Scheduler = @fromBackingInt(value);
        try std.testing.expectEqual(s, fromPipelineScheduler(toPipelineScheduler(s)));
    }
}
