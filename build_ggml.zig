const std = @import("std");

// Source paths are relative to the ggml package root. The package is supplied
// as a fetched dependency (see build.zig.zon `.ggml`, formerly a git submodule
// under vendor/ggml), so all files are resolved via `ggml_dep.path(...)` — this
// keeps the build working for external consumers who obtain us through
// `zig fetch` (git submodules are not fetched by the Zig package manager).

// ── Compiler flag arrays ─────────────────────────────────────────────────────

const base_flags = [_][]const u8{
    "-O3",
    "-fno-sanitize=undefined",
    "-ffast-math",
    "-fno-finite-math-only", // keeps inf/nan behaviour sane despite ffast-math
    "-Wno-macro-redefined",  // _GNU_SOURCE is set both by Zig and by GGML headers
};

const base_c_flags   = base_flags ++ [_][]const u8{ "-std=c11" };
const base_cpp_flags = base_flags ++ [_][]const u8{ "-std=c++17" };

// Compiler ISA flags — tell the compiler it may EMIT these instructions
const x86_isa_flags = [_][]const u8{
    "-msse4.2",
    "-mavx",
    "-mavx2",
    "-mfma",
    "-mf16c",
    "-mbmi2",
};

// GGML's own feature defines — tell GGML's #ifdefs which paths to compile
// Both sets are required: ISA flags alone are not enough.
const x86_ggml_defines = [_][]const u8{
    "-DGGML_SSE42",
    "-DGGML_AVX",
    "-DGGML_AVX2",
    "-DGGML_FMA",
    "-DGGML_F16C",
    "-DGGML_BMI2",
};

const x86_c_flags   = base_c_flags   ++ x86_isa_flags ++ x86_ggml_defines;
const x86_cpp_flags = base_cpp_flags ++ x86_isa_flags ++ x86_ggml_defines;

// ── Source file lists (relative to the ggml package root) ────────────────────

// Group 1 — ggml-base: pure logic, no SIMD
const base_c_sources = [_][]const u8{
    "src/ggml.c",
    "src/ggml-alloc.c",
    "src/ggml-quants.c",
};
const base_cpp_sources = [_][]const u8{
    "src/ggml.cpp",
    "src/ggml-backend.cpp",
    // Added in recent ggml: the "meta" backend buffer (deferred/no-alloc tensor
    // contexts) referenced by ggml-backend.cpp / ggml-alloc.c.
    "src/ggml-backend-meta.cpp",
    "src/ggml-opt.cpp",
    "src/ggml-threading.cpp",
    "src/gguf.cpp",
};

// Group 2 — ggml-backend-reg: needs C++ exceptions, no SIMD
// Intentionally separate so we never pass -fno-exceptions to it.
const reg_cpp_sources = [_][]const u8{
    "src/ggml-backend-reg.cpp",
};

// Group 3 — ggml-cpu: shared CPU kernel files (get SIMD flags on x86)
const cpu_c_sources = [_][]const u8{
    "src/ggml-cpu/ggml-cpu.c",
    "src/ggml-cpu/quants.c",
};
const cpu_cpp_sources = [_][]const u8{
    "src/ggml-cpu/ggml-cpu.cpp",
    "src/ggml-cpu/repack.cpp",
    "src/ggml-cpu/hbm.cpp",
    "src/ggml-cpu/traits.cpp",
    "src/ggml-cpu/binary-ops.cpp",
    "src/ggml-cpu/unary-ops.cpp",
    "src/ggml-cpu/vec.cpp",
    "src/ggml-cpu/ops.cpp",
    // AMX files compile fine without AMX flags — they just won't activate.
    // Include them so the symbol table is complete on x86 builds.
    "src/ggml-cpu/amx/amx.cpp",
    "src/ggml-cpu/amx/mmq.cpp",
};

// Group 3 — arch-specific CPU sources
const cpu_x86_c_sources = [_][]const u8{
    "src/ggml-cpu/arch/x86/quants.c",
};
const cpu_x86_cpp_sources = [_][]const u8{
    "src/ggml-cpu/arch/x86/repack.cpp",
    "src/ggml-cpu/llamafile/sgemm.cpp",
};

const cpu_arm_c_sources = [_][]const u8{
    "src/ggml-cpu/arch/arm/quants.c",
};
const cpu_arm_cpp_sources = [_][]const u8{
    "src/ggml-cpu/arch/arm/repack.cpp",
};

// ── Public API ───────────────────────────────────────────────────────────────

/// OpenMP runtime to compile and link against (include dir of its `omp.h`, library
/// name, and the directory holding that library).
pub const Omp = struct { include: []const u8, lib: []const u8, lib_dir: []const u8 };

/// Build and return the static GGML library from the fetched `ggml_dep`.
/// Use this if you need to inspect or further configure the library step.
pub fn buildLib(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.lang.Optimize,
    ggml_dep: *std.Build.Dependency,
    omp: ?Omp,
) *std.Build.Step.Compile {
    const lib = b.addLibrary(.{
        .name = "ggml",
        .linkage = .static,
        .root_module = b.createModule(.{
            .target = target,
            .optimize = optimize,
            .link_libcpp = true,
        }),
    });

    addSources(lib, target, ggml_dep, b.allocator, omp);
    return lib;
}

// ── Internal implementation ──────────────────────────────────────────────────

fn addSources(
    lib: *std.Build.Step.Compile,
    target: std.Build.ResolvedTarget,
    ggml_dep: *std.Build.Dependency,
    alloc: std.mem.Allocator,
    omp: ?Omp,
) void {
    const arch = target.result.cpu.arch;
    const os   = target.result.os.tag;
    const is_x86 = arch == .x86_64 or arch == .x86;
    const is_arm = arch == .aarch64;

    // Include paths (into the fetched ggml package).
    lib.root_module.addIncludePath(ggml_dep.path("include"));
    lib.root_module.addIncludePath(ggml_dep.path("src"));
    lib.root_module.addIncludePath(ggml_dep.path("src/ggml-cpu"));

    // Platform macros — use addCMacro rather than -D flags to avoid
    // the "macro redefined" warning from Zig's built-in definitions.
    switch (os) {
        .linux   => lib.root_module.addCMacro("_GNU_SOURCE",            ""),
        .windows => lib.root_module.addCMacro("_CRT_SECURE_NO_WARNINGS",""),
        .macos   => lib.root_module.addCMacro("_DARWIN_C_SOURCE",       ""),
        else     => {},
    }
    // Required by GGML to emit version/commit strings
    lib.root_module.addCMacro("GGML_VERSION", "\"0.0.0\"");
    lib.root_module.addCMacro("GGML_COMMIT",  "\"unknown\"");
    // Activates weight repacking optimisation in the CPU backend
    lib.root_module.addCMacro("GGML_USE_CPU_REPACK", "1");
    lib.root_module.addCMacro("GGML_USE_LLAMAFILE", "1");
    // OpenMP graph compute (llama.cpp's CPU threading path). Wired where an
    // OpenMP runtime with headers is found on the build host.
    if (omp) |o| {
        lib.root_module.addCMacro("GGML_USE_OPENMP", "1");
        lib.root_module.addIncludePath(.{ .cwd_relative = o.include });
        lib.root_module.addLibraryPath(.{ .cwd_relative = o.lib_dir });
        lib.root_module.linkSystemLibrary(o.lib, .{});
    }

    // Windows-specific: GGML uses __attribute__((format(...))) which MSVC
    // doesn't understand; the macro definition below disables it.
    if (os == .windows) {
        lib.root_module.addCMacro("GGML_ATTRIBUTE_FORMAT(...)", "");
    }

    // All C++ files need libc++ (satisfies exception/RTTI runtime symbols,
    // including the SEH glue on Windows that was causing link errors).

    const addC = struct {
        fn f(l: *std.Build.Step.Compile, dep: *std.Build.Dependency, files: []const []const u8, flags: []const []const u8) void {
            for (files) |sub| l.root_module.addCSourceFile(.{ .file = dep.path(sub), .flags = flags });
        }
    }.f;

    // ── Group 1: ggml-base (no SIMD) ────────────────────────────────────────
    addC(lib, ggml_dep, &base_c_sources,   &base_c_flags);
    addC(lib, ggml_dep, &base_cpp_sources, &base_cpp_flags);

    // ── Group 2: backend registry (C++ exceptions required, no SIMD) ────────
    addC(lib, ggml_dep, &reg_cpp_sources, &base_cpp_flags);

    // ── Group 3: CPU backend (SIMD flags on x86, matching the build target) ─
    var c_cpu: std.ArrayList([]const u8) = .empty;
    var cpp_cpu: std.ArrayList([]const u8) = .empty;
    defer c_cpu.deinit(alloc);
    defer cpp_cpu.deinit(alloc);
    var omp_flags: [2][]const u8 = undefined;
    if (omp) |o| {
        omp_flags = .{ "-fopenmp", std.fmt.allocPrint(alloc, "-I{s}", .{o.include}) catch @panic("oom") };
    } else {
        omp_flags = .{ "", "" };
    }
    c_cpu.appendSlice(alloc, &base_c_flags) catch @panic("oom");
    cpp_cpu.appendSlice(alloc, &base_cpp_flags) catch @panic("oom");
    if (omp != null) {
        c_cpu.appendSlice(alloc, &omp_flags) catch @panic("oom");
        cpp_cpu.appendSlice(alloc, &omp_flags) catch @panic("oom");
    }
    var c_x86: std.ArrayList([]const u8) = .empty;
    var cpp_x86: std.ArrayList([]const u8) = .empty;
    defer c_x86.deinit(alloc);
    defer cpp_x86.deinit(alloc);
    if (is_x86) {
        c_x86.appendSlice(alloc, &base_c_flags) catch @panic("oom");
        cpp_x86.appendSlice(alloc, &base_cpp_flags) catch @panic("oom");
        if (omp != null) {
            c_x86.appendSlice(alloc, &omp_flags) catch @panic("oom");
            cpp_x86.appendSlice(alloc, &omp_flags) catch @panic("oom");
        }
        const avx512f = target.result.cpu.has(.x86, .avx512f);
        const avx512dq = avx512f and target.result.cpu.has(.x86, .avx512dq);
        const avx512bw = avx512f and target.result.cpu.has(.x86, .avx512bw);
        const avx512vl = avx512f and target.result.cpu.has(.x86, .avx512vl);
        const avx512vnni = avx512f and target.result.cpu.has(.x86, .avx512vnni);
        const avx512vbmi = avx512f and target.result.cpu.has(.x86, .avx512vbmi);
        const avx512bf16 = avx512f and target.result.cpu.has(.x86, .avx512bf16);
        const add_isa = struct {
            fn f(list: *std.ArrayList([]const u8), a: std.mem.Allocator, extra: []const []const u8) void {
                list.appendSlice(a, &x86_isa_flags) catch @panic("oom");
                list.appendSlice(a, &x86_ggml_defines) catch @panic("oom");
                list.appendSlice(a, extra) catch @panic("oom");
            }
        }.f;
        var extra_c: std.ArrayList([]const u8) = .empty;
        defer extra_c.deinit(alloc);
        if (avx512f) {
            const feats = [_][]const u8{ "-mavx512f", "-mavx512cd" };
            extra_c.appendSlice(alloc, &feats) catch @panic("oom");
            if (avx512dq) extra_c.append(alloc, "-mavx512dq") catch @panic("oom");
            if (avx512bw) extra_c.append(alloc, "-mavx512bw") catch @panic("oom");
            if (avx512vl) extra_c.append(alloc, "-mavx512vl") catch @panic("oom");
            if (avx512vnni) extra_c.append(alloc, "-mavx512vnni") catch @panic("oom");
            if (avx512vbmi) extra_c.append(alloc, "-mavx512vbmi") catch @panic("oom");
            if (avx512bf16) extra_c.append(alloc, "-mavx512bf16") catch @panic("oom");
            lib.root_module.addCMacro("GGML_AVX512", "1");
            if (avx512vnni) lib.root_module.addCMacro("GGML_AVX512_VNNI", "1");
            if (avx512vbmi) lib.root_module.addCMacro("GGML_AVX512_VBMI", "1");
            if (avx512bf16) lib.root_module.addCMacro("GGML_AVX512_BF16", "1");
        } else {
            const no512 = [_][]const u8{ "-U__AVX512F__", "-U__AVX512BF16__", "-U__AVX512VNNI__", "-U__AVX512VBMI__", "-U__AVX512CD__", "-U__AVX512BW__", "-U__AVX512DQ__", "-U__AVX512VL__" };
            extra_c.appendSlice(alloc, &no512) catch @panic("oom");
        }
        add_isa(&c_x86, alloc, extra_c.items);
        add_isa(&cpp_x86, alloc, extra_c.items);
        c_cpu.appendSlice(alloc, c_x86.items) catch @panic("oom");
        cpp_cpu.appendSlice(alloc, cpp_x86.items) catch @panic("oom");
    }

    addC(lib, ggml_dep, &cpu_c_sources,   c_cpu.items);
    addC(lib, ggml_dep, &cpu_cpp_sources, cpp_cpu.items);

    // Arch-specific sources
    if (is_x86) {
        addC(lib, ggml_dep, &cpu_x86_c_sources,   c_x86.items);
        addC(lib, ggml_dep, &cpu_x86_cpp_sources, cpp_x86.items);
    } else if (is_arm) {
        addC(lib, ggml_dep, &cpu_arm_c_sources,   &base_c_flags);
        addC(lib, ggml_dep, &cpu_arm_cpp_sources, &base_cpp_flags);
    }
}
