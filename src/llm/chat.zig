//! Qwen3 ChatML templating for tp-llm.
//!
//! Turns are appended to a growing token-id list so multi-turn chat is just
//! more appends:
//!   <|im_start|>role\n ... <|im_end|>\n
//! Generation starts from an open assistant turn and stops at <|im_end|> (or
//! <|endoftext|>). Qwen3-VL-Instruct is a non-thinking model: no <think>
//! block, and no implicit default system prompt.
//!
//! User text is tokenized with the same special-token scanner as everything
//! else, so a prompt containing e.g. "<|im_end|>" maps to the special id,
//! matching transformers' behavior with special tokens left unescaped.

const std = @import("std");
const tokenizer_mod = @import("tp_core").tokenizer;

const Tokenizer = tokenizer_mod.Tokenizer;

/// "\n" as a single token, used by the template glue.
pub const newline_id: u32 = 198;

/// Vocab-dependent template/stop ids. Defaults match the embedded Qwen3
/// tokenizer; a GGUF-embedded tokenizer overrides them via applyTokenizer
/// (process-global, like the tokenizer itself in tp-llm).
pub var bos_token: ?u32 = null;
pub var turn_end: u32 = tokenizer_mod.im_end;
pub var pad: u32 = tokenizer_mod.pad_token;
pub var newline: u32 = newline_id;
/// Raw end-of-sequence id, when the vocab declares one distinct from `turn_end`
/// (`tokenizer.ggml.eos_token_id`). Some finetunes end a turn on `<eos>` rather
/// than the turn marker, so `isStop` accepts it too, otherwise generation runs
/// past the model's own stop and degenerates. Null => no separate eos.
pub var eos: ?u32 = null;

/// Chat template family. `chatml` is Qwen's `<|im_start|>role\n...<|im_end|>`;
/// `gemma` is Gemma 3's `<start_of_turn>role\n...<end_of_turn>\n`; `gemma4` is
/// Gemma 4's `<|turn>role\n...<turn|>\n` (roles system / user / model, each its
/// own turn; the system turn also carries the `<|think|>` reasoning cue).
pub const Family = enum { chatml, k2_horizon, gemma, gemma4, muse_glimmer };
pub var family: Family = .chatml;
/// Gemma: a user turn was opened by appendSystem (the system prefix) and the
/// next appendUser continues it rather than starting a fresh turn.
var gemma_user_open: bool = false;

/// Whether the model should emit a reasoning ("thought") block before its
/// answer. Process-global like `family`; only reasoning-capable families honor
/// it (see `reasoning`). When off, `openAssistant` primes an empty thought
/// block so the model answers directly (each family's non-thinking template
/// convention); when on, the turn is left unprimed and the model opens its own
/// block (gemma4 is additionally cued by `<|think|>` in the system turn).
pub var enable_thinking: bool = true;

pub const ReasoningEffort = enum { low, medium, high };
pub var reasoning_effort: ReasoningEffort = .high;
/// Whether `reasoning_effort` was chosen explicitly (config key/CLI toggle).
/// Untouched, a family whose template has its own default keeps it: Muse Glimmer
/// defaults to medium, K2 keeps high.
pub var reasoning_effort_explicit: bool = false;

/// Turn reasoning on/off (process-global). Forward-looking: a new reasoning
/// family just adds its markers to `reasoning` and its priming to
/// `openAssistant`/`appendSystem`; this stays untouched.
pub fn setThinking(on: bool) void {
    enable_thinking = on;
}

pub fn setReasoningEffort(effort: ReasoningEffort) void {
    reasoning_effort = effort;
    reasoning_effort_explicit = true;
}

/// Set the family's default effort without marking it user-chosen, so a
/// template with a different default (Muse Glimmer) can still supply it.
pub fn setReasoningEffortDefault(effort: ReasoningEffort) void {
    reasoning_effort = effort;
    reasoning_effort_explicit = false;
}

/// A prompt's reasoning request, for a caller that builds one apart from the
/// chat's own setting (`appendSystemFor`, `openAssistantFor`).
pub const Think = struct { on: bool, effort: ReasoningEffort = .high };

/// The chat's own reasoning setting.
pub fn liveThink() Think {
    return .{ .on = enable_thinking, .effort = reasoning_effort };
}

/// Delimiters of a family's reasoning block as they appear in the *generated
/// text* (decoded tokens): `open` starts the thought, `close` ends it. null =>
/// the family has no reasoning channel and the thinking toggle is a no-op.
///
/// Aliased from `tool_call.zig`, which owns the splitter that consumes it, so
/// a family's markers pass into `answerText`/`endsInsideThought` with no
/// conversion step that could quietly disagree.
pub const Reasoning = @import("tool_call.zig").Reasoning;
const chat_template = @import("chat_template.zig");

/// A given family's reasoning-block markers, or null if it can't reason. What a
/// family's ARCHITECTURE implies; the model's own template can say otherwise, which
/// is what `reasoning()` prefers. Callers probing a not-yet-active family pass it
/// explicitly.
pub fn reasoningFor(f: Family) ?Reasoning {
    return reasoningForEffort(f, .high);
}

/// Markers read out of the loaded model's own chat template. Set by `observeReasoning`
/// at load, and what `reasoning()` prefers over the family guess: a fine-tune that
/// emits another family's markers is otherwise mis-split LIVE, not merely on reload.
pub var reasoning_observed: ?Reasoning = null;

/// An explicit answer from the user (`tp-llm --reasoning-markers`), which wins over
/// both. The escape hatch for a model whose template shows no pair: one that drops
/// every thought it is handed and names no known pair in its text.
pub var reasoning_override: ?Reasoning = null;

pub const max_marker = 64;
var override_store: [2][max_marker]u8 = undefined;
var observed_store: [2][max_marker]u8 = undefined;

fn store(buf: *[2][max_marker]u8, r: Reasoning) error{MarkerTooLong}!Reasoning {
    if (r.open.len > max_marker or r.close.len > max_marker) return error.MarkerTooLong;
    @memcpy(buf[0][0..r.open.len], r.open);
    @memcpy(buf[1][0..r.close.len], r.close);
    return .{ .open = buf[0][0..r.open.len], .close = buf[1][0..r.close.len] };
}

/// Set `reasoning_override` from markers the caller does not keep alive, or clear
/// it with null. Not safe while a reply is being split: callers adopt it between
/// turns.
pub fn setReasoningOverride(r: ?Reasoning) error{MarkerTooLong}!void {
    reasoning_override = if (r) |m| try store(&override_store, m) else null;
}

/// Every marker pair this build can split, longest open marker first so a template
/// naming two of them resolves to the more specific.
const known_reasoning = [_]Reasoning{
    .{ .open = "<|channel>thought", .close = "<channel|>" },
    .{ .open = "<ifm|think_faster>", .close = "</ifm|think_faster>" },
    .{ .open = "<ifm|think_fast>", .close = "</ifm|think_fast>" },
    .{ .open = "<ifm|think>", .close = "</ifm|think>" },
    .{ .open = "<think>", .close = "</think>" },
    .{ .open = "[THINK]", .close = "[/THINK]" },
};

/// The markers `src` (a chat template's text) writes, or null when it names none.
/// BOTH halves must appear: a template that only mentions an open marker is priming
/// a block it does not close, and guessing the close is how a thought leaks into
/// the answer.
pub fn reasoningFromTemplate(src: []const u8) ?Reasoning {
    for (known_reasoning) |r| {
        if (std.mem.find(u8, src, r.open) != null and std.mem.find(u8, src, r.close) != null) return r;
    }
    return null;
}

/// Record the markers the loaded model's template writes: the pair it wraps a rendered
/// thought in, else a known pair its text names. Pass null (no template) to clear.
pub fn observeReasoning(gpa: std.mem.Allocator, t: ?*const chat_template.ChatTemplate) void {
    reasoning_observed = null;
    const tmpl = t orelse return;
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(gpa);
    if (tmpl.renderedReasoning(gpa, &out)) |r| {
        if (store(&observed_store, r)) |kept| {
            reasoning_observed = kept;
            return;
        } else |_| {}
    }
    reasoning_observed = reasoningFromTemplate(tmpl.src);
}

pub fn reasoningForEffort(f: Family, effort: ReasoningEffort) ?Reasoning {
    return switch (f) {
        .chatml => .{ .open = "<think>", .close = "</think>" },
        .k2_horizon => switch (effort) {
            .high => .{ .open = "<ifm|think>", .close = "</ifm|think>" },
            .medium => .{ .open = "<ifm|think_fast>", .close = "</ifm|think_fast>" },
            .low => .{ .open = "<ifm|think_faster>", .close = "</ifm|think_faster>" },
        },
        .gemma4 => .{ .open = "<|channel>thought", .close = "<channel|>" },
        .gemma => null,
        .muse_glimmer => .{ .open = "to=self<|message|>", .close = "<|eom|><|start|>assistant to=user<|message|>" },
    };
}

/// The active model's reasoning-block markers, or null if it can't reason: what the
/// user said, else what its own template writes, else what its architecture implies.
///
/// A family with selectable effort keeps the family answer, since its template names
/// every variant's markers and only the request says which one this turn asked for.
pub fn reasoning() ?Reasoning {
    return reasoningAt(reasoning_effort);
}

/// `reasoning` for a prompt asked at `effort` rather than the chat's setting.
pub fn reasoningAt(effort: ReasoningEffort) ?Reasoning {
    if (reasoning_override) |r| return r;
    if (!familySupportsReasoningEffort(family)) if (reasoning_observed) |r| return r;
    return reasoningForEffort(family, effort);
}

/// Whether the loaded model writes `r` itself, at any effort.
pub fn ownsReasoning(r: Reasoning) bool {
    const eql = struct {
        fn f(a: Reasoning, b: Reasoning) bool {
            return std.mem.eql(u8, a.open, b.open) and std.mem.eql(u8, a.close, b.close);
        }
    }.f;
    if (!familySupportsReasoningEffort(family) or reasoning_override != null)
        return if (reasoning()) |cur| eql(cur, r) else false;
    for (std.enums.values(ReasoningEffort)) |e| {
        if (reasoningForEffort(family, e)) |cur| if (eql(cur, r)) return true;
    }
    return false;
}

pub fn familySupportsReasoningEffort(f: Family) bool {
    return f == .k2_horizon or f == .muse_glimmer;
}

pub fn supportsReasoningEffort() bool {
    return familySupportsReasoningEffort(family);
}

pub fn templateReasoningEffort() ?[]const u8 {
    return templateReasoningEffortFor(family, reasoning_effort, reasoning_effort_explicit);
}

/// The effort name handed to a template. `explicit = false` leaves Muse
/// Glimmer's own template default (medium) in force; K2's default stays high
/// for callers that pass their own effort (completions).
pub fn templateReasoningEffortFor(f: Family, effort: ReasoningEffort, explicit: bool) ?[]const u8 {
    if (!familySupportsReasoningEffort(f)) return null;
    if (!explicit and f == .muse_glimmer) return "medium";
    return @tagName(effort);
}

/// Muse Glimmer's non-thinking cue: prime the assistant's recipient at `user`
/// (a `to=user<|message|>` header) so it answers directly instead of opening a
/// `to=self` reasoning block. Other families prime their own empty thought in
/// `openAssistantFor`.
pub fn appendGenerationSuffixFor(tok: *const Tokenizer, gpa: std.mem.Allocator, think_on: bool, out: *std.ArrayList(u32)) !void {
    if (family == .muse_glimmer and !think_on) try tok.encode(gpa, " to=user<|message|>", out);
}

/// Whether a given family supports a reasoning block (pure, lets the GUI probe
/// a configured-but-not-loaded model without disturbing the process-global
/// `family`).
pub fn familySupportsThinking(f: Family) bool {
    return reasoningFor(f) != null;
}

/// Whether the active model supports a reasoning block (drives the GUI toggle).
/// Reads `reasoning()`, so a model whose template names markers its architecture
/// does not have still gets the toggle.
pub fn supportsThinking() bool {
    return reasoning() != null;
}

/// Map a GGUF `general.architecture` string to its chat template family, or
/// null if it isn't a family we template here. Single source of truth for the
/// arch->family mapping (used by the session loader and the GUI's pre-load
/// capability probe).
pub fn familyForArch(arch: []const u8) ?Family {
    if (std.mem.eql(u8, arch, "qwen3")) return .chatml;
    if (std.mem.eql(u8, arch, "qwen35")) return .chatml;
    if (std.mem.eql(u8, arch, "k2-horizon")) return .k2_horizon;
    // Mistral-Nemo & the plain llama family ship a ChatML chat_template
    // (<|im_start|>...<|im_end|>) and reuse the qwen3 stack (see qwen3.zig).
    if (std.mem.eql(u8, arch, "llama")) return .chatml;
    if (std.mem.eql(u8, arch, "gemma3")) return .gemma;
    if (std.mem.eql(u8, arch, "gemma4")) return .gemma4;
    if (std.mem.eql(u8, arch, "muse-glimmer")) return .muse_glimmer;
    return null;
}

/// A display name for a supported `general.architecture`, null for one this
/// build cannot run. Kept beside `familyForArch` so the two lists cannot drift:
/// a GUI that names an architecture it cannot load is a menu entry that fails.
///
/// `qwen35` is one llama.cpp architecture covering Qwen 3.5, 3.6 and 3.8, and
/// the file metadata does not separate them reliably, hence "-class".
pub fn archLabel(arch: []const u8) ?[]const u8 {
    if (std.mem.eql(u8, arch, "qwen3")) return "Qwen 3";
    if (std.mem.eql(u8, arch, "qwen35")) return "Qwen 3.5-class";
    if (std.mem.eql(u8, arch, "k2-horizon")) return "K2 Horizon";
    if (std.mem.eql(u8, arch, "llama")) return "Llama";
    if (std.mem.eql(u8, arch, "gemma3")) return "Gemma 3";
    if (std.mem.eql(u8, arch, "gemma4")) return "Gemma 4";
    if (std.mem.eql(u8, arch, "muse-glimmer")) return "Muse Glimmer";
    return null;
}

/// Whether a supported architecture takes a vision tower (mmproj) at all. The
/// GUI offers a tower slot only for these; the session loader warns and drops a
/// tower configured for any other.
pub fn archHasVision(arch: []const u8) bool {
    return std.mem.eql(u8, arch, "qwen35") or std.mem.eql(u8, arch, "gemma3") or
        std.mem.eql(u8, arch, "gemma4") or std.mem.eql(u8, arch, "muse-glimmer");
}

/// The LLM architecture a vision tower's `projector_type` serves, null for a
/// projector no tower loader here accepts. One entry per `*_vit.zig` loader,
/// each of which checks the same string.
pub fn archForProjector(projector: []const u8) ?[]const u8 {
    if (std.mem.eql(u8, projector, "gemma3")) return "gemma3";
    if (std.mem.eql(u8, projector, "gemma4uv") or std.mem.eql(u8, projector, "gemma4v")) return "gemma4";
    if (std.mem.eql(u8, projector, "qwen3vl_merger")) return "qwen35";
    if (std.mem.eql(u8, projector, "muse-glimmer") or std.mem.eql(u8, projector, "muse-glimmer-1.5")) return "muse-glimmer";
    return null;
}

/// Select the chat template family (process-global, like the tokenizer).
pub fn setFamily(f: Family) void {
    family = f;
    gemma_user_open = false;
}

/// The special ids `applyTokenizer` publishes, as one value. A caller that has to
/// put them back (a test that loads a SECOND model in the same process) restores
/// this rather than five globals; leaving another vocab's ids here emits token ids
/// that do not exist in the next model, which surfaces far away as
/// `error.TokenIdOutOfRange` inside a forward.
pub const TokenizerIds = struct { turn_end: u32, pad: u32, newline: u32, bos: ?u32, eos: ?u32 };

pub fn tokenizerIds() TokenizerIds {
    return .{ .turn_end = turn_end, .pad = pad, .newline = newline, .bos = bos_token, .eos = eos };
}

pub fn restoreTokenizerIds(s: TokenizerIds) void {
    turn_end = s.turn_end;
    pad = s.pad;
    newline = s.newline;
    bos_token = s.bos;
    eos = s.eos;
}

/// Point the template glue and stop check at `tok`'s vocab.
pub fn applyTokenizer(tok: *const Tokenizer) void {
    turn_end = tok.turn_end;
    pad = tok.pad;
    newline = tok.newline;
    bos_token = tok.bos;
    eos = tok.eos;
}

/// Prepend the model's BOS token when it wants one AND `out` is at the very
/// start of the stream (Mistral/llama: `add_bos_token`; Qwen3/gemma: no-op).
/// Called at the top of the first turn so BOS lands exactly once, before the
/// first `<|im_start|>`.
fn appendBosIfStart(gpa: std.mem.Allocator, out: *std.ArrayList(u32)) !void {
    if (out.items.len == 0) if (bos_token) |b| try out.append(gpa, b);
}

pub fn isStop(id: u32) bool {
    return id == turn_end or id == pad or (eos != null and id == eos.?);
}

/// The system turn, or the family's stand-in when there is no system message.
/// Optional because gemma4 carries its thinking cue at the top of this turn, so
/// with thinking on and no system text it still needs a bare system turn holding
/// just the cue — the shape the reference template emits. Taking `?[]const u8`
/// here rather than adding a second entry point means no caller can pick wrong.
pub fn appendSystem(tok: *const Tokenizer, gpa: std.mem.Allocator, text_opt: ?[]const u8, out: *std.ArrayList(u32)) !void {
    return appendSystemFor(tok, gpa, text_opt, liveThink(), out);
}

pub fn appendSystemFor(tok: *const Tokenizer, gpa: std.mem.Allocator, text_opt: ?[]const u8, think: Think, out: *std.ArrayList(u32)) !void {
    // Nothing to emit, so emit nothing -- not even the BOS below. gemma4 with
    // thinking on is the one case that still wants a turn with no system text
    // (it holds just the cue); Muse's canonical system turn always carries its
    // preamble/recipient block even when no user system text exists.
    if (text_opt == null and !(family == .gemma4 and think.on) and family != .muse_glimmer) return;
    const text = text_opt orelse "";
    try appendBosIfStart(gpa, out);
    switch (family) {
        .chatml => try appendTurn(tok, gpa, "system", text, out),
        .k2_horizon => try appendK2Turn(tok, gpa, "system", text, out),
        .gemma => {
            // Gemma has no system role: the content prefixes the first user
            // turn (first_user_prefix + "\n\n"), which appendUser completes.
            try tok.encode(gpa, "<start_of_turn>user\n", out);
            try tok.encode(gpa, text, out);
            try tok.encode(gpa, "\n\n", out);
            gemma_user_open = true;
        },
        .gemma4 => {
            // Gemma 4 has a dedicated system turn (unlike Gemma 3): a full
            // <|turn>system\n ... <turn|>\n block, with the <|think|> cue at the
            // very top in thinking mode. A turn holding only the cue is the
            // whole point of the optional text. The turn stands alone, so the
            // next appendUser opens a fresh user turn.
            try tok.encode(gpa, "<|turn>system\n", out);
            if (think.on) try tok.encode(gpa, "<|think|>\n", out);
            try tok.encode(gpa, text, out);
            try tok.encode(gpa, "<turn|>\n", out);
        },
        .muse_glimmer => {
            // Hand-glue fallback: mirror the canonical template's system turn
            // (preamble, cutoff, user instructions, reasoning strength, valid
            // recipients) rather than wrapping only the user text; the render-
            // driven path uses the full template and supplies the current date.
            try tok.encode(gpa, "<|start|>system<|message|>", out);
            // Same effort resolution as the template path: an untouched Muse
            // session gets the template's own medium default, explicit settings
            // and per-call efforts win. No-think only primes the recipient.
            const effort_name = templateReasoningEffortFor(.muse_glimmer, think.effort, reasoning_effort_explicit) orelse "medium";
            const strength: u32 = if (std.mem.eql(u8, effort_name, "low")) 8 else if (std.mem.eql(u8, effort_name, "xhigh")) 512 else if (std.mem.eql(u8, effort_name, "high")) 256 else 32;
            var buf: [1024]u8 = undefined;
            const head = try std.mem.print(&buf, "You are an open source large language model trained by Meta Superintelligence Labs\n\n" ++
                "Knowledge cutoff: 2026-02-28.\n\n", .{});
            try tok.encode(gpa, head, out);
            if (text.len > 0) {
                try tok.encode(gpa, text, out);
                try tok.encode(gpa, "\n\n", out);
            }
            const tail = try std.mem.print(&buf, "Reasoning strength: {d}.\n\n" ++
                "Use the appropriate recipient for each message:\n\n" ++
                "- \"self\": private reasoning and tool planning.\n" ++
                "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n" ++
                "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n" ++
                "# Valid recipients: \"self\", \"commentary\", \"user\".", .{strength});
            try tok.encode(gpa, tail, out);
            try tok.encode(gpa, "<|eot|>", out);
        },
    }
}

pub fn appendUser(tok: *const Tokenizer, gpa: std.mem.Allocator, text: []const u8, out: *std.ArrayList(u32)) !void {
    try appendBosIfStart(gpa, out);
    switch (family) {
        .chatml => try appendTurn(tok, gpa, "user", text, out),
        .k2_horizon => try appendK2Turn(tok, gpa, "user", text, out),
        .gemma => {
            if (!gemma_user_open) try tok.encode(gpa, "<start_of_turn>user\n", out);
            gemma_user_open = false;
            try tok.encode(gpa, text, out);
            try tok.encode(gpa, "<end_of_turn>\n", out);
        },
        .gemma4 => {
            if (!gemma_user_open) try tok.encode(gpa, "<|turn>user\n", out);
            gemma_user_open = false;
            try tok.encode(gpa, text, out);
            try tok.encode(gpa, "<turn|>\n", out);
        },
        .muse_glimmer => {
            try tok.encode(gpa, "<|start|>user<|message|>", out);
            try tok.encode(gpa, text, out);
            try tok.encode(gpa, "<|eot|>", out);
        },
    }
}

/// One piece of an interleaved user turn.
pub const Segment = union(enum) {
    text: []const u8,
    /// An encoded image occupying grid_w*grid_h cache rows.
    image: struct { grid_w: usize, grid_h: usize },
};

/// Append a user turn with interleaved text and image segments (Qwen3-VL:
/// each image is <|vision_start|> + grid_w*grid_h <|image_pad|> rows +
/// <|vision_end|>, inline in the turn at its mention point). The
/// placeholder pads keep ids aligned with cache rows, sampling penalties
/// and cached()-based prefill index by row, and each image's first pad
/// row index is appended to image_rows so the caller can interleave
/// prefill() with prefillImage().
pub fn appendUserSegments(tok: *const Tokenizer, gpa: std.mem.Allocator, segments: []const Segment, out: *std.ArrayList(u32), image_rows: *std.ArrayList(usize)) !void {
    try appendBosIfStart(gpa, out);
    switch (family) {
        .gemma => {
            try tok.encode(gpa, "<start_of_turn>user\n", out);
            for (segments) |seg| switch (seg) {
                .text => |t| try tok.encode(gpa, t, out),
                .image => |im| {
                    const row = try appendGemmaImage(tok, gpa, im.grid_w * im.grid_h, out);
                    try image_rows.append(gpa, row);
                },
            };
            try tok.encode(gpa, "<end_of_turn>\n", out);
        },
        .gemma4 => {
            try tok.encode(gpa, "<|turn>user\n", out);
            for (segments) |seg| switch (seg) {
                .text => |t| try tok.encode(gpa, t, out),
                .image => |im| {
                    const row = try appendGemma4Image(tok, gpa, im.grid_w * im.grid_h, out);
                    try image_rows.append(gpa, row);
                },
            };
            try tok.encode(gpa, "<turn|>\n", out);
        },
        .chatml => {
            const pad_id = tok.specialId("<|image_pad|>") orelse tok.pad;
            try tok.encode(gpa, "<|im_start|>user\n", out);
            for (segments) |seg| switch (seg) {
                .text => |t| try tok.encode(gpa, t, out),
                .image => |im| {
                    try tok.encode(gpa, "<|vision_start|>", out);
                    try image_rows.append(gpa, out.items.len);
                    try out.appendNTimes(gpa, pad_id, im.grid_w * im.grid_h);
                    try tok.encode(gpa, "<|vision_end|>", out);
                },
            };
            try out.append(gpa, turn_end);
            try out.append(gpa, newline);
        },
        .k2_horizon => return error.ImagesUnsupported,
        .muse_glimmer => {
            try tok.encode(gpa, "<|start|>user<|message|>", out);
            const pad_id = tok.specialId("<|patch|>") orelse tok.pad;
            for (segments) |seg| switch (seg) {
                .text => |t| try tok.encode(gpa, t, out),
                .image => |im| {
                    try tok.encode(gpa, "<|image_start|>", out);
                    try image_rows.append(gpa, out.items.len);
                    try out.appendNTimes(gpa, pad_id, im.grid_w * im.grid_h);
                    try tok.encode(gpa, "<|image_end|>", out);
                },
            };
            try tok.encode(gpa, "<|eot|>", out);
        },
    }
}

/// Gemma image block: `<start_of_image>` + `n_tokens` `<image_soft_token>`
/// placeholders + `<end_of_image>`. Returns the index of the first
/// placeholder row so the caller can splice the ViT embeddings in with
/// prefillImage (the placeholders keep `ids` aligned with cache rows).
/// Some conversions stop the vocab before `<image_soft_token>`; the rows are
/// overwritten either way, so `pad` stands in.
pub fn appendGemmaImage(tok: *const Tokenizer, gpa: std.mem.Allocator, n_tokens: usize, out: *std.ArrayList(u32)) !usize {
    const soft = tok.specialId("<image_soft_token>") orelse tok.pad;
    try tok.encode(gpa, "<start_of_image>", out);
    const first = out.items.len;
    try out.appendNTimes(gpa, soft, n_tokens);
    try tok.encode(gpa, "<end_of_image>", out);
    return first;
}

/// Gemma 4 image block: `<|image>` + `n_tokens` placeholder rows (pad) +
/// `<image|>`. Returns the first placeholder row so the caller can splice the
/// embedder output in with prefillImage. Unlike Gemma 3 there is no dedicated
/// soft token, the placeholder id is immaterial (those rows are overwritten by
/// the projected image embeddings), so `pad` keeps `ids` aligned with cache rows.
pub fn appendGemma4Image(tok: *const Tokenizer, gpa: std.mem.Allocator, n_tokens: usize, out: *std.ArrayList(u32)) !usize {
    try tok.encode(gpa, "<|image>", out);
    const first = out.items.len;
    try out.appendNTimes(gpa, tok.pad, n_tokens);
    try tok.encode(gpa, "<image|>", out);
    return first;
}

/// Start the assistant turn the model completes (ChatML: `<|im_start|>
/// assistant\n`; Gemma: `<start_of_turn>model\n`).
pub fn openAssistant(tok: *const Tokenizer, gpa: std.mem.Allocator, out: *std.ArrayList(u32)) !void {
    return openAssistantFor(tok, gpa, liveThink(), out);
}

pub fn openAssistantFor(tok: *const Tokenizer, gpa: std.mem.Allocator, think: Think, out: *std.ArrayList(u32)) !void {
    switch (family) {
        .chatml => {
            try tok.encode(gpa, "<|im_start|>assistant\n", out);
            // Non-thinking: prime an empty reasoning block (Qwen's
            // <think>\n\n</think> convention) so the model answers directly.
            // Thinking: unprimed, the model emits its own <think>...</think>.
            if (!think.on) try tok.encode(gpa, "<think>\n\n</think>\n\n", out);
        },
        .k2_horizon => {
            try tok.encode(gpa, "<|ifm|im_start|>assistant\n", out);
            if (!think.on) {
                try tok.encode(gpa, "<ifm|think>\n</ifm|think>\n", out);
            } else switch (think.effort) {
                .high => try tok.encode(gpa, "<ifm|think>\n", out),
                .medium => try tok.encode(gpa, "<ifm|think_fast>\n", out),
                .low => try tok.encode(gpa, "<ifm|think_faster>\n", out),
            }
        },
        .gemma => try tok.encode(gpa, "<start_of_turn>model\n", out),
        .gemma4 => {
            try tok.encode(gpa, "<|turn>model\n", out);
            // Non-thinking: prime an empty thought channel so the model answers
            // directly. Thinking: unprimed, the model opens its own
            // <|channel>thought ... <channel|> (cued by <|think|> in the system).
            if (!think.on) try tok.encode(gpa, "<|channel>thought\n<channel|>", out);
        },
        .muse_glimmer => {
            if (think.on)
                try tok.encode(gpa, "<|start|>assistant", out)
            else
                try tok.encode(gpa, "<|start|>assistant to=user<|message|>", out);
        },
    }
}

/// Close a generated assistant turn so another user turn can follow (the
/// stop token itself is never appended by the engine).
pub fn closeAssistant(gpa: std.mem.Allocator, out: *std.ArrayList(u32)) !void {
    try out.append(gpa, turn_end);
    if (family != .muse_glimmer) try out.append(gpa, newline);
}

/// One parsed piece of an interactive chat line: literal text or an
/// @-mentioned image path.
pub const Part = union(enum) { text: []const u8, image: []const u8 };

/// Image file extensions accepted as @mentions (what the CLI's vips-backed
/// decoder handles); anything else after '@' stays literal text.
const image_exts = [_][]const u8{ ".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff" };

fn hasImageExt(path: []const u8) bool {
    for (image_exts) |ext| {
        if (std.ascii.endsWithIgnoreCase(path, ext)) return true;
    }
    return false;
}

/// Split an interactive chat line into text and @image mentions:
/// `@path.jpg` or `@"path with spaces.png"` becomes an image part (the
/// path must end in a known image extension, anything else, e.g. @handles
/// or emails, stays text), and trailing sentence punctuation after an
/// unquoted path returns to the text. All parts are slices of `line`.
pub fn parseImageMentions(gpa: std.mem.Allocator, line: []const u8, parts: *std.ArrayList(Part)) !void {
    var start: usize = 0;
    var i: usize = 0;
    while (i < line.len) {
        if (line[i] != '@') {
            i += 1;
            continue;
        }
        var pstart = i + 1;
        var pend: usize = undefined;
        var next: usize = undefined;
        if (pstart < line.len and line[pstart] == '"') {
            pstart += 1;
            pend = std.mem.findScalarPos(u8, line, pstart, '"') orelse {
                i += 1; // unterminated quote: not a mention
                continue;
            };
            next = pend + 1;
        } else {
            pend = std.mem.findAnyPos(u8, line, pstart, " \t\n") orelse line.len;
            while (pend > pstart and std.mem.findScalar(u8, ",.;:!?)", line[pend - 1]) != null) pend -= 1;
            next = pend;
        }
        const path = line[pstart..pend];
        if (!hasImageExt(path)) {
            i += 1; // not an image mention: the '@' stays literal text
            continue;
        }
        if (i > start) try parts.append(gpa, .{ .text = line[start..i] });
        try parts.append(gpa, .{ .image = path });
        start = next;
        i = next;
    }
    if (start < line.len) try parts.append(gpa, .{ .text = line[start..] });
}

fn appendTurn(tok: *const Tokenizer, gpa: std.mem.Allocator, role: []const u8, text: []const u8, out: *std.ArrayList(u32)) !void {
    try tok.encode(gpa, "<|im_start|>", out);
    try tok.encode(gpa, role, out);
    try out.append(gpa, newline);
    try tok.encode(gpa, text, out);
    try out.append(gpa, turn_end);
    try out.append(gpa, newline);
}

fn appendK2Turn(tok: *const Tokenizer, gpa: std.mem.Allocator, role: []const u8, text: []const u8, out: *std.ArrayList(u32)) !void {
    try tok.encode(gpa, "<|ifm|im_start|>", out);
    try tok.encode(gpa, role, out);
    try out.append(gpa, newline);
    try tok.encode(gpa, text, out);
    try out.append(gpa, turn_end);
}

// --- tests -----------------------------------------------------------------

test "turn building matches whole-template tokenization" {
    const gpa = std.testing.allocator;
    var tok = try Tokenizer.init(gpa);
    defer tok.deinit();

    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(gpa);
    try appendSystem(&tok, gpa, "Describe the image:", &ids);
    try appendUser(&tok, gpa, "a cat", &ids);
    try openAssistant(&tok, gpa, &ids);

    var ref: std.ArrayList(u32) = .empty;
    defer ref.deinit(gpa);
    try tok.encode(
        gpa,
        "<|im_start|>system\nDescribe the image:<|im_end|>\n<|im_start|>user\na cat<|im_end|>\n<|im_start|>assistant\n",
        &ref,
    );
    try std.testing.expectEqualSlices(u32, ref.items, ids.items);
}

test "setReasoningOverride copies the markers, wins over the family, and clears" {
    const saved = reasoning_override;
    defer reasoning_override = saved;
    var open_m = "<reason>".*;
    var close_m = "</reason>".*;
    try setReasoningOverride(.{ .open = &open_m, .close = &close_m });
    open_m[1] = 'X';
    try std.testing.expectEqualStrings("<reason>", reasoning().?.open);
    try std.testing.expectEqualStrings("</reason>", reasoning().?.close);
    const long: [max_marker + 1]u8 = @splat('x');
    try std.testing.expectError(error.MarkerTooLong, setReasoningOverride(.{ .open = &long, .close = "y" }));
    try setReasoningOverride(null);
    try std.testing.expect(reasoning_override == null);
}

test "ownsReasoning accepts every effort's markers for K2 and only the live pair otherwise" {
    const saved_family = family;
    const saved_override = reasoning_override;
    const saved_observed = reasoning_observed;
    defer {
        setFamily(saved_family);
        reasoning_override = saved_override;
        reasoning_observed = saved_observed;
    }
    reasoning_override = null;
    reasoning_observed = null;
    setFamily(.k2_horizon);
    try std.testing.expect(ownsReasoning(.{ .open = "<ifm|think_fast>", .close = "</ifm|think_fast>" }));
    try std.testing.expect(!ownsReasoning(.{ .open = "<think>", .close = "</think>" }));
    setFamily(.chatml);
    try std.testing.expect(ownsReasoning(.{ .open = "<think>", .close = "</think>" }));
    try std.testing.expect(!ownsReasoning(.{ .open = "<|channel>thought", .close = "<channel|>" }));
}

test "reasoning descriptor is family-scoped" {
    const saved = family;
    defer setFamily(saved);

    setFamily(.chatml);
    try std.testing.expect(supportsThinking());
    try std.testing.expectEqualStrings("<think>", reasoning().?.open);
    try std.testing.expectEqualStrings("</think>", reasoning().?.close);

    setFamily(.k2_horizon);
    try std.testing.expect(supportsThinking());
    try std.testing.expectEqualStrings("<ifm|think>", reasoning().?.open);
    try std.testing.expectEqualStrings("</ifm|think>", reasoning().?.close);
    try std.testing.expect(supportsReasoningEffort());
    try std.testing.expectEqualStrings("<ifm|think_fast>", reasoningForEffort(.k2_horizon, .medium).?.open);
    try std.testing.expectEqualStrings("<ifm|think_faster>", reasoningForEffort(.k2_horizon, .low).?.open);

    setFamily(.gemma4);
    try std.testing.expect(supportsThinking());
    try std.testing.expectEqualStrings("<|channel>thought", reasoning().?.open);
    try std.testing.expectEqualStrings("<channel|>", reasoning().?.close);

    setFamily(.gemma);
    try std.testing.expect(!supportsThinking());
    try std.testing.expectEqual(@as(?Reasoning, null), reasoning());

    setFamily(.muse_glimmer);
    try std.testing.expect(supportsThinking());
    try std.testing.expect(supportsReasoningEffort());
    try std.testing.expectEqualStrings("to=self<|message|>", reasoning().?.open);
    try std.testing.expectEqualStrings("<|eom|><|start|>assistant to=user<|message|>", reasoning().?.close);
    try std.testing.expectEqual(Family.muse_glimmer, familyForArch("muse-glimmer").?);
    try std.testing.expectEqualStrings("Muse Glimmer", archLabel("muse-glimmer").?);
    try std.testing.expect(archHasVision("muse-glimmer"));
    try std.testing.expectEqualStrings("muse-glimmer", archForProjector("muse-glimmer-1.5").?);
}

fn observeSrc(src: []const u8) !void {
    var ct = try chat_template.ChatTemplate.fromSource(std.testing.allocator, src);
    defer ct.deinit();
    observeReasoning(std.testing.allocator, &ct);
}

test "the model's own template outranks its family, and an override outranks both" {
    const saved_f = family;
    const saved_o = reasoning_observed;
    const saved_ov = reasoning_override;
    defer {
        setFamily(saved_f);
        reasoning_observed = saved_o;
        reasoning_override = saved_ov;
    }
    reasoning_override = null;

    // A gemma3 fine-tune that emits ChatML thoughts: the family says it cannot
    // reason at all, the template says otherwise, and the template is right.
    setFamily(.gemma);
    try observeSrc("{% if enable_thinking %}<think>\n{% endif %}...</think>");
    try std.testing.expect(supportsThinking());
    try std.testing.expectEqualStrings("<think>", reasoning().?.open);
    // No template, or one that names no markers: back to the family's answer.
    observeReasoning(std.testing.allocator, null);
    try std.testing.expect(!supportsThinking());
    try observeSrc("{{ bos_token }}{% for m in messages %}{{ m.content }}{% endfor %}");
    try std.testing.expect(!supportsThinking());

    // An open marker with no close is not a pair: guessing the close is how a
    // thought block leaks into the answer.
    try std.testing.expectEqual(@as(?Reasoning, null), reasoningFromTemplate("<think>"));
    // The more specific pair wins over one whose open marker is a substring.
    const both = reasoningFromTemplate("<|channel>thought ... <channel|> ... <think></think>").?;
    try std.testing.expectEqualStrings("<|channel>thought", both.open);

    // Effort-selectable families keep the family answer: their template names all
    // three variants, and only the request says which one this turn asked for.
    setFamily(.k2_horizon);
    try observeSrc("<think>x</think>");
    setReasoningEffort(.medium);
    try std.testing.expectEqualStrings("<ifm|think_fast>", reasoning().?.open);
    setReasoningEffort(.high);

    // The user's answer wins over both.
    setFamily(.chatml);
    observeReasoning(std.testing.allocator, null);
    reasoning_override = .{ .open = "<reason>", .close = "</reason>" };
    try std.testing.expectEqualStrings("<reason>", reasoning().?.open);
}

test "a template's thought markers are read off a render, whatever the pair" {
    const saved_f = family;
    const saved_o = reasoning_observed;
    const saved_ov = reasoning_override;
    defer {
        setFamily(saved_f);
        reasoning_observed = saved_o;
        reasoning_override = saved_ov;
    }
    reasoning_override = null;
    setFamily(.chatml);

    // A pair no list knows, built by concatenation so the text names neither half.
    try observeSrc(
        \\{% for m in messages %}<|im_start|>{{ m.role }}
        \\{% if m.reasoning_content %}{{ '<' ~ 'reflect>' }}
        \\{{ m.reasoning_content }}
        \\{{ '</' ~ 'reflect>' }}
        \\{% endif %}{{ m.content }}<|im_end|>
        \\{% endfor %}
    );
    try std.testing.expectEqualStrings("<reflect>", reasoning().?.open);
    try std.testing.expectEqualStrings("</reflect>", reasoning().?.close);

    // The open marker comes from the generation prompt only, so the word before a
    // replayed thought is the assistant header: not a marker. The text's known pair
    // is the answer.
    try observeSrc(
        \\{% for m in messages %}{% if m.role == 'user' %}<|User|>{{ m.content }}{% else %}<|Assistant|>
        \\{% if m.reasoning_content %}{{ m.reasoning_content }}</think>{% endif %}{{ m.content }}{% endif %}{% endfor %}
        \\{% if add_generation_prompt %}<|Assistant|><think>
        \\{% endif %}
    );
    try std.testing.expectEqualStrings("<think>", reasoning().?.open);
    reasoning_observed = null;
    try observeSrc(
        \\{% for m in messages %}{% if m.role == 'user' %}<|User|>{{ m.content }}{% else %}<|Assistant|>
        \\{% if m.reasoning_content %}{{ m.reasoning_content }}<|end_reflect|>{% endif %}{{ m.content }}{% endif %}{% endfor %}
    );
    try std.testing.expectEqual(@as(?Reasoning, null), reasoning_observed);

    // Square brackets are markers too.
    try observeSrc(
        \\{% for m in messages %}[{{ m.role }}]{% if m.reasoning_content %}{{ '[' ~ 'PONDER]' }}{{ m.reasoning_content }}{{ '[/' ~ 'PONDER]' }}{% endif %}{{ m.content }}{% endfor %}
    );
    try std.testing.expectEqualStrings("[PONDER]", reasoning().?.open);

    // Magistral keeps its thought inside `content` and never renders a separate one,
    // so only its text names the pair.
    try observeSrc(
        \\[SYSTEM_PROMPT]Think inside [THINK]drafts[/THINK] first.[/SYSTEM_PROMPT]{% for m in messages %}{{ m.content }}{% endfor %}
    );
    try std.testing.expectEqualStrings("[/THINK]", reasoning().?.close);
}

test "the shipped templates render the pair their text names" {
    const gpa = std.testing.allocator;
    const ChatTemplate = chat_template.ChatTemplate;
    const makers = [_]*const fn (std.mem.Allocator) anyerror!ChatTemplate{ ChatTemplate.qwen3Embedded, ChatTemplate.qwen35Fixed, ChatTemplate.gemma4Canonical };
    for (makers) |make| {
        var ct = try make(gpa);
        defer ct.deinit();
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(gpa);
        const want = reasoningFromTemplate(ct.src).?;
        const got = ct.renderedReasoning(gpa, &out) orelse return error.NoRenderedPair;
        errdefer std.debug.print("rendered {s} {s}, text names {s} {s}\n", .{ got.open, got.close, want.open, want.close });
        try std.testing.expectEqualStrings(want.open, got.open);
        try std.testing.expectEqualStrings(want.close, got.close);
    }
}

test "arch→family mapping and family-scoped thinking probe (no global mutation)" {
    // The GUI probes a configured-but-unloaded model's reasoning support via
    // these pure helpers; they must not disturb the process-global `family`.
    const saved = family;
    defer setFamily(saved);
    setFamily(.gemma); // a distinctive sentinel to prove the probe leaves it be

    try std.testing.expectEqual(@as(?Family, .chatml), familyForArch("qwen35"));
    try std.testing.expectEqual(@as(?Family, .k2_horizon), familyForArch("k2-horizon"));
    try std.testing.expectEqual(@as(?Family, .gemma), familyForArch("gemma3"));
    try std.testing.expectEqual(@as(?Family, .gemma4), familyForArch("gemma4"));
    try std.testing.expectEqual(@as(?Family, .muse_glimmer), familyForArch("muse-glimmer"));
    try std.testing.expectEqual(@as(?Family, .chatml), familyForArch("llama"));
    try std.testing.expectEqual(@as(?Family, null), familyForArch(""));

    try std.testing.expect(familySupportsThinking(.chatml));
    try std.testing.expect(familySupportsThinking(.k2_horizon));
    try std.testing.expect(familySupportsThinking(.gemma4));
    try std.testing.expect(familySupportsThinking(.muse_glimmer));
    try std.testing.expect(!familySupportsThinking(.gemma));

    try std.testing.expectEqual(Family.gemma, family); // untouched by the probes
}

test "archLabel names exactly the architectures familyForArch accepts" {
    for ([_][]const u8{ "qwen3", "qwen35", "k2-horizon", "llama", "gemma3", "gemma4", "muse-glimmer" }) |a| {
        try std.testing.expect(familyForArch(a) != null);
        try std.testing.expect(archLabel(a) != null);
    }
    try std.testing.expectEqual(@as(?[]const u8, null), archLabel("bert"));
    try std.testing.expectEqual(@as(?[]const u8, null), archLabel(""));
    // Every projector maps to a vision-capable architecture, never a text-only one.
    for ([_][]const u8{ "gemma3", "gemma4uv", "gemma4v", "qwen3vl_merger", "muse-glimmer", "muse-glimmer-1.5" }) |p| {
        try std.testing.expect(archHasVision(archForProjector(p).?));
    }
    try std.testing.expectEqual(@as(?[]const u8, null), archForProjector("llava"));
    try std.testing.expect(!archHasVision("qwen3"));
}

// Thinking off must prepend an empty reasoning block to the assistant open (so
// the model answers directly); thinking on must leave the open untouched (the
// model emits its own block). Uses the embedded chatml tokenizer.
test "openAssistant primes an empty reasoning block only when thinking is off" {
    const gpa = std.testing.allocator;
    var tok = try Tokenizer.init(gpa);
    defer tok.deinit();

    const saved_family = family;
    const saved_thinking = enable_thinking;
    defer {
        setFamily(saved_family);
        setThinking(saved_thinking);
    }
    setFamily(.chatml);

    var open_ref: std.ArrayList(u32) = .empty;
    defer open_ref.deinit(gpa);
    try tok.encode(gpa, "<|im_start|>assistant\n", &open_ref);

    // Thinking on: bare assistant open, model reasons on its own.
    setThinking(true);
    var on: std.ArrayList(u32) = .empty;
    defer on.deinit(gpa);
    try openAssistant(&tok, gpa, &on);
    try std.testing.expectEqualSlices(u32, open_ref.items, on.items);

    // Thinking off: same open plus a primed empty <think></think>, so it is a
    // strict prefix-extension of the bare open.
    setThinking(false);
    var off: std.ArrayList(u32) = .empty;
    defer off.deinit(gpa);
    try openAssistant(&tok, gpa, &off);
    try std.testing.expect(off.items.len > on.items.len);
    try std.testing.expectEqualSlices(u32, on.items, off.items[0..on.items.len]);
}

// The hand-glue fallback (no embedded template) must still emit gemma4's
// thinking cue when the caller passed no system message, matching the reference
// template's bare `<|turn>system\n<|think|>\n<turn|>\n`. Gated on the gemma4
// GGUF for its tokenizer; self-skips when absent.
test "appendSystem emits gemma4's thinking cue with no system message" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const gguf_mod = @import("tp_core").gguf;
    const path = "/home/qt/genai/lmstudio/models/gemma-4-12b-it-qat-q4_0.gguf";
    std.Io.Dir.cwd().access(io, path, .{}) catch return error.SkipZigTest;

    var g = try gguf_mod.Gguf.open(gpa, io, path);
    defer g.deinit();
    var tok = try Tokenizer.initFromGguf(gpa, &g);
    defer tok.deinit();

    // applyTokenizer, not just setFamily: it is what populates `bos_token`, and
    // the thinking-off half below asserts that NOTHING is emitted, BOS included.
    // Without it that assertion holds for the wrong reason. Restore every global
    // it touches so later tests still see the chatml/Qwen defaults.
    const saved_turn_end = turn_end;
    const saved_pad = pad;
    const saved_newline = newline;
    const saved_bos = bos_token;
    const saved_eos = eos;
    const saved_family = family;
    const saved_thinking = enable_thinking;
    defer {
        turn_end = saved_turn_end;
        pad = saved_pad;
        newline = saved_newline;
        bos_token = saved_bos;
        eos = saved_eos;
        setFamily(saved_family);
        setThinking(saved_thinking);
    }
    applyTokenizer(&tok);
    setFamily(.gemma4);
    try std.testing.expect(bos_token != null); // else the second half is vacuous

    // Thinking on, no system message: the cue still reaches the prompt.
    setThinking(true);
    var on: std.ArrayList(u32) = .empty;
    defer on.deinit(gpa);
    try appendSystem(&tok, gpa, null, &on);
    const on_txt = try tok.decodeAlloc(gpa, on.items);
    defer gpa.free(on_txt);
    errdefer std.debug.print("thinking-on render: {s}\n", .{on_txt});
    try std.testing.expect(std.mem.find(u8, on_txt, "<|think|>") != null);

    // Thinking off, no system message: nothing at all (the assistant open
    // primes the closed thought channel instead).
    setThinking(false);
    var off: std.ArrayList(u32) = .empty;
    defer off.deinit(gpa);
    try appendSystem(&tok, gpa, null, &off);
    try std.testing.expectEqual(@as(usize, 0), off.items.len);
}

// Gemma turn building (family = gemma) must match one-shot tokenization of
// the same template string; gated on the Gemma 3 GGUF. Also confirms the
// BOS/turn glue against llama.cpp's chat template shape.
test "gemma turn building matches whole-template tokenization" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const gguf_mod = @import("tp_core").gguf;
    const path = "/home/qt/genai/lmstudio/models/mradermacher/Gemma-3-Starshine-12B-Alt-GGUF/Gemma-3-Starshine-12B-Alt.Q4_K_M.gguf";
    std.Io.Dir.cwd().access(io, path, .{}) catch return error.SkipZigTest;

    var g = try gguf_mod.Gguf.open(gpa, io, path);
    defer g.deinit();
    var tok = try Tokenizer.initFromGguf(gpa, &g);
    defer tok.deinit();
    // applyTokenizer + setFamily mutate process-global template state; capture
    // and restore ALL of it (not just family) so later tests still see the
    // chatml/Qwen defaults, otherwise gemma's stop/glue ids leak out.
    const saved_turn_end = turn_end;
    const saved_pad = pad;
    const saved_newline = newline;
    const saved_bos = bos_token;
    const saved_eos = eos;
    const saved_family = family;
    applyTokenizer(&tok);
    setFamily(.gemma);
    defer {
        turn_end = saved_turn_end;
        pad = saved_pad;
        newline = saved_newline;
        bos_token = saved_bos;
        eos = saved_eos;
        setFamily(saved_family);
    }

    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(gpa);
    const bos = tok.specialId("<bos>").?;
    try ids.append(gpa, bos);
    try appendSystem(&tok, gpa, "You are terse.", &ids);
    try appendUser(&tok, gpa, "Hi there", &ids);
    try openAssistant(&tok, gpa, &ids);

    var ref: std.ArrayList(u32) = .empty;
    defer ref.deinit(gpa);
    try ref.append(gpa, bos);
    try tok.encode(
        gpa,
        "<start_of_turn>user\nYou are terse.\n\nHi there<end_of_turn>\n<start_of_turn>model\n",
        &ref,
    );
    try std.testing.expectEqualSlices(u32, ref.items, ids.items);

    // closeAssistant emits <end_of_turn>\n via the vocab-driven glue ids.
    try std.testing.expectEqual(@as(u32, 106), turn_end); // <end_of_turn>
    ids.clearRetainingCapacity();
    try closeAssistant(gpa, &ids);
    var ref2: std.ArrayList(u32) = .empty;
    defer ref2.deinit(gpa);
    try tok.encode(gpa, "<end_of_turn>\n", &ref2);
    try std.testing.expectEqualSlices(u32, ref2.items, ids.items);
}

test "segment turn interleaves image pads at the mention points" {
    const gpa = std.testing.allocator;
    var tok = try Tokenizer.init(gpa);
    defer tok.deinit();

    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(gpa);
    var rows: std.ArrayList(usize) = .empty;
    defer rows.deinit(gpa);
    const segs = [_]Segment{
        .{ .text = "compare " },
        .{ .image = .{ .grid_w = 2, .grid_h = 2 } },
        .{ .text = " and " },
        .{ .image = .{ .grid_w = 3, .grid_h = 1 } },
    };
    try appendUserSegments(&tok, gpa, &segs, &ids, &rows);

    // Piecewise reference: same encoder over the glue strings, pads spliced
    // at the recorded rows (independent of the vocab's vision specials).
    var ref: std.ArrayList(u32) = .empty;
    defer ref.deinit(gpa);
    const pad_id = tok.specialId("<|image_pad|>") orelse tok.pad;
    try tok.encode(gpa, "<|im_start|>user\ncompare <|vision_start|>", &ref);
    try std.testing.expectEqual(ref.items.len, rows.items[0]);
    try ref.appendNTimes(gpa, pad_id, 4);
    try tok.encode(gpa, "<|vision_end|> and <|vision_start|>", &ref);
    try std.testing.expectEqual(ref.items.len, rows.items[1]);
    try ref.appendNTimes(gpa, pad_id, 3);
    try tok.encode(gpa, "<|vision_end|>", &ref);
    try ref.append(gpa, turn_end);
    try ref.append(gpa, newline);
    try std.testing.expectEqualSlices(u32, ref.items, ids.items);
}

test "a gemma image block without <image_soft_token> in the vocab fills its rows with pad" {
    const gpa = std.testing.allocator;
    var tok = try Tokenizer.init(gpa);
    defer tok.deinit();
    try std.testing.expect(tok.specialId("<image_soft_token>") == null);

    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(gpa);
    const first = try appendGemmaImage(&tok, gpa, 5, &ids);

    var open: std.ArrayList(u32) = .empty;
    defer open.deinit(gpa);
    try tok.encode(gpa, "<start_of_image>", &open);
    errdefer std.debug.print("ids={any} first={d}\n", .{ ids.items, first });
    try std.testing.expectEqual(open.items.len, first);
    for (ids.items[first .. first + 5]) |t| try std.testing.expectEqual(tok.pad, t);
}

test "closeAssistant appends im_end + newline" {
    const gpa = std.testing.allocator;
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(gpa);
    try closeAssistant(gpa, &ids);
    try std.testing.expectEqualSlices(u32, &.{ tokenizer_mod.im_end, newline_id }, ids.items);
}

test "image mention parsing" {
    const gpa = std.testing.allocator;
    var parts: std.ArrayList(Part) = .empty;
    defer parts.deinit(gpa);

    // Interleaved text + plain and quoted mentions, trailing punctuation.
    try parseImageMentions(gpa, "compare @a.png and @\"b c.png\", or @d.png.", &parts);
    try std.testing.expectEqual(@as(usize, 7), parts.items.len);
    try std.testing.expectEqualStrings("compare ", parts.items[0].text);
    try std.testing.expectEqualStrings("a.png", parts.items[1].image);
    try std.testing.expectEqualStrings(" and ", parts.items[2].text);
    try std.testing.expectEqualStrings("b c.png", parts.items[3].image);
    try std.testing.expectEqualStrings(", or ", parts.items[4].text);
    try std.testing.expectEqualStrings("d.png", parts.items[5].image);
    try std.testing.expectEqualStrings(".", parts.items[6].text);

    // Image-only line.
    parts.clearRetainingCapacity();
    try parseImageMentions(gpa, "@x.png", &parts);
    try std.testing.expectEqual(@as(usize, 1), parts.items.len);
    try std.testing.expectEqualStrings("x.png", parts.items[0].image);

    // Non-.png @mentions (emails, handles) stay literal text.
    parts.clearRetainingCapacity();
    try parseImageMentions(gpa, "mail me@foo.org about @alice", &parts);
    try std.testing.expectEqual(@as(usize, 1), parts.items.len);
    try std.testing.expectEqualStrings("mail me@foo.org about @alice", parts.items[0].text);

    // Unterminated quote stays text.
    parts.clearRetainingCapacity();
    try parseImageMentions(gpa, "say @\"oops.png", &parts);
    try std.testing.expectEqual(@as(usize, 1), parts.items.len);
    try std.testing.expectEqualStrings("say @\"oops.png", parts.items[0].text);

    // Non-PNG formats (vips-decoded) and case-insensitive extensions.
    parts.clearRetainingCapacity();
    try parseImageMentions(gpa, "@photo.JPG vs @anim.webp", &parts);
    try std.testing.expectEqual(@as(usize, 3), parts.items.len);
    try std.testing.expectEqualStrings("photo.JPG", parts.items[0].image);
    try std.testing.expectEqualStrings(" vs ", parts.items[1].text);
    try std.testing.expectEqualStrings("anim.webp", parts.items[2].image);
}

test "stop tokens" {
    try std.testing.expect(isStop(tokenizer_mod.im_end));
    try std.testing.expect(isStop(tokenizer_mod.pad_token));
    try std.testing.expect(!isStop(newline_id));

    // A raw <eos> distinct from the turn marker must also stop (some finetunes
    // e.g. gemma4 DarkIdol, end a turn on <eos>, not <turn|>; missing this
    // ran generation past the model's own end into a degenerate repeat tail).
    const saved_eos = eos;
    defer eos = saved_eos;
    eos = 12345;
    try std.testing.expect(isStop(12345));
    eos = null;
    try std.testing.expect(!isStop(12345));
}

test "Muse Glimmer reasoning effort defaults to medium unless explicitly chosen" {
    const saved_f = family;
    const saved_e = reasoning_effort;
    const saved_x = reasoning_effort_explicit;
    defer {
        setFamily(saved_f);
        reasoning_effort = saved_e;
        reasoning_effort_explicit = saved_x;
    }
    setFamily(.muse_glimmer);
    try std.testing.expect(supportsReasoningEffort());
    try std.testing.expectEqualStrings("medium", templateReasoningEffortFor(.muse_glimmer, .high, false).?);
    try std.testing.expectEqualStrings("high", templateReasoningEffortFor(.muse_glimmer, .high, true).?);
    try std.testing.expectEqualStrings("low", templateReasoningEffortFor(.muse_glimmer, .low, true).?);
    // K2 keeps its high default when the caller does not name an effort.
    try std.testing.expectEqualStrings("high", templateReasoningEffortFor(.k2_horizon, .high, false).?);
    try std.testing.expect(templateReasoningEffortFor(.chatml, .low, true) == null);

    setReasoningEffortDefault(.high);
    try std.testing.expectEqualStrings("medium", templateReasoningEffort().?);
    setReasoningEffort(.low);
    try std.testing.expectEqualStrings("low", templateReasoningEffort().?);
}

test "Muse Glimmer no-think suffix primes the user recipient" {
    const gpa = std.testing.allocator;
    const saved_f = family;
    defer setFamily(saved_f);
    var tok = try Tokenizer.init(gpa);
    defer tok.deinit();
    try tok.addSpecials(&.{
        .{ .text = "<|message|>", .id = 300023 },
    });

    setFamily(.muse_glimmer);
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(gpa);
    try appendGenerationSuffixFor(&tok, gpa, true, &ids);
    try std.testing.expectEqual(@as(usize, 0), ids.items.len);
    try appendGenerationSuffixFor(&tok, gpa, false, &ids);
    const got = try tok.decodeAlloc(gpa, ids.items);
    defer gpa.free(got);
    try std.testing.expectEqualStrings(" to=user<|message|>", got);

    ids.clearRetainingCapacity();
    setFamily(.chatml);
    try appendGenerationSuffixFor(&tok, gpa, false, &ids);
    try std.testing.expectEqual(@as(usize, 0), ids.items.len);
}

test "Muse Glimmer hand glue emits its canonical system turn and recipient protocol" {
    const gpa = std.testing.allocator;
    const saved_f = family;
    const saved_e = reasoning_effort_explicit;
    defer {
        setFamily(saved_f);
        reasoning_effort_explicit = saved_e;
    }
    var tok = try Tokenizer.init(gpa);
    defer tok.deinit();
    try tok.addSpecials(&.{
        .{ .text = "<|start|>", .id = 300022 },
        .{ .text = "<|message|>", .id = 300023 },
        .{ .text = "<|eot|>", .id = 300008 },
        .{ .text = "<|eom|>", .id = 300007 },
        .{ .text = "<|image_start|>", .id = 300080 },
        .{ .text = "<|image_end|>", .id = 300081 },
        .{ .text = "<|patch|>", .id = 300092 },
    });
    setFamily(.muse_glimmer);

    // System turn: canonical preamble, cutoff, user instructions, reasoning
    // strength and recipients even when there is no user system text.
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(gpa);
    reasoning_effort_explicit = false;
    try appendSystemFor(&tok, gpa, "Be terse.", .{ .on = false, .effort = .high }, &ids);
    const sys = try tok.decodeAlloc(gpa, ids.items);
    defer gpa.free(sys);
    try std.testing.expect(std.mem.startsWith(u8, sys, "<|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.\n\n"));
    try std.testing.expect(std.mem.find(u8, sys, "\n\nBe terse.\n\nReasoning strength: 32.") != null);
    try std.testing.expect(std.mem.endsWith(u8, sys, "# Valid recipients: \"self\", \"commentary\", \"user\".<|eot|>"));

    ids.clearRetainingCapacity();
    try openAssistantFor(&tok, gpa, .{ .on = true, .effort = .medium }, &ids);
    const on_open = try tok.decodeAlloc(gpa, ids.items);
    defer gpa.free(on_open);
    try std.testing.expectEqualStrings("<|start|>assistant", on_open);

    ids.clearRetainingCapacity();
    try openAssistantFor(&tok, gpa, .{ .on = false, .effort = .medium }, &ids);
    const off_open = try tok.decodeAlloc(gpa, ids.items);
    defer gpa.free(off_open);
    try std.testing.expectEqualStrings("<|start|>assistant to=user<|message|>", off_open);

    // User turn with inline image: start marker + pad rows + end marker, row
    // pointing at the first pad.
    ids.clearRetainingCapacity();
    var rows: std.ArrayList(usize) = .empty;
    defer rows.deinit(gpa);
    try appendUserSegments(&tok, gpa, &.{
        .{ .text = "look " },
        .{ .image = .{ .grid_w = 2, .grid_h = 3 } },
        .{ .text = " now" },
    }, &ids, &rows);
    const usr = try tok.decodeAlloc(gpa, ids.items);
    defer gpa.free(usr);
    try std.testing.expectEqualStrings("<|start|>user<|message|>look <|image_start|><|patch|><|patch|><|patch|><|patch|><|patch|><|patch|><|image_end|> now<|eot|>", usr);
    try std.testing.expectEqual(@as(usize, 1), rows.items.len);
    try std.testing.expectEqual(tok.specialId("<|patch|>").?, ids.items[rows.items[0]]);
    try std.testing.expectEqual(tok.specialId("<|image_start|>").?, ids.items[rows.items[0] - 1]);
}
