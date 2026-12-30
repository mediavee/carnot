# Changelog

## [Unreleased]

## [0.2.7] - 2026-12-30

### Fixes
- Decode the `name` and `description` of skill, command and agent frontmatter as YAML in the Turn-1 catalogues (`--skills-dir`, `--claude-plugin`): folded and literal blocks, multi-line values, quotes and escapes now show their text on one line instead of `>-`, `\"` or a clipped apostrophe, and nested keys no longer replace the top-level ones. Headers that are not valid YAML still load.

## [0.2.6] - 2026-12-28

### Performance
- Preserve Anthropic cache breakpoint 2 (`1h` in `Hybrid`) on the stable Turn-1 head across compaction consecutive-user merges, placing breakpoint 3 (`5m`) on the merged compaction summary instead of rewriting Turn 1 on every compaction (#55).
- Persist `turns_since_last_compaction` in `SessionManager` so compaction cooldown survives process restarts and RPC reconnects, and add `mode: "soft"` to RPC `compact` so maintenance compactions respect cooldown unless at or above the hard trigger (#55).

### Features
- Add `PromptProvenance::{Directive, Notice}` to `Message` and optional `provenance` on RPC `prompt`/`follow_up` so non-directive machine wakes are excluded from anchored objectives and user follow-up extraction (#55).
## [0.2.5] - 2026-12-28

### Features
- Add late-threshold background pre-compaction (`background_pre_compaction`, default on; `--no-background-pre-compaction` CLI flag): when context reaches 90% of the compaction trigger (and after an idle RPC run settles above that mark), the agent forks the existing prompt-cache prefix in a background task to stream the semantic compaction handoff while the session keeps working. When compaction fires, a ready and valid handoff is spliced in with zero LLM wait, keeping post-snapshot messages verbatim when they fit the tail budget (or noting any gap in `EmergencyOverflow`).
- Add optional `compaction_focus` to `host/register` and static/dynamic compaction focus hooks on `Module` (`MemoryModule`, `HooksModule`, `ClaudePluginsModule`, `HostRpcModule`) so background pre-compaction matches the real `before_compact` focus and never double-bills hosts or dynamic hooks (#52).

## [0.2.4] - 2026-12-27

### Performance
- Cold-prune large image blocks in `cold_prune_message`, replacing them with compact placeholders once they age past the live tail.
- Re-encode large opaque PNG screenshots (> 512 KiB) as JPEG Q85 when smaller, preserving alpha-bearing PNGs unchanged.
- Deduplicate unchanged image `Read` calls within the same session (with `fresh: true`, back-to-back repeat escape hatch, and reset on compaction or cold prune).

## [0.2.3] - 2026-12-25

### Features
- Add `--keep-warm-idle <minutes>` (`keep_warm_idle_max_secs`, default 0): an RPC session that waits for its next prompt keeps its short-TTL prompt cache warm with the same zero-output refreshes as a long tool wave, for at most that long. The clock starts when a run settles and stops on the next prompt, a compaction, an abort, or a model, effort or cache lifetime change; its cost is reported as `usage_recorded` events between runs.

## [0.2.2] - 2026-12-21

### Features
- Add `claude-opus-5-6` and `claude-sonnet-5-6` to the model catalog; `claude-sonnet-5-6` is the new `anthropic` default.

### Fixes
- Recover sessions whose web search results the Anthropic API refuses to decrypt (``Invalid `encrypted_content` in `search_result` block``), which happened on every turn after a gateway moved the session to another account: the request is sent once more with those searches replayed as text (query, titles and URLs).

## [0.2.1] - 2026-12-17

### Fixes
- Skip blank text blocks when replaying a session to Anthropic: a text block that carried only a web search citation is stored empty, and the API's `text content blocks must be non-empty` rejection broke every later turn of that session (#44).

### Performance
- Read only the requested line windows for `Read` and `Grep`, bound `ReadTranscript` pagination, update context estimates incrementally, redraw only changed terminal items, and serialize RPC admission with the final reply (#42).

## [0.2.0] - 2026-12-10

### Features
- Include pure-Rust `ext-hooks`, `ext-claude-plugins`, and opt-in detached `ext-claude-sub` in default `carnot-cli` builds (`default-ext`) while keeping official `anthropic` pure API-key/gateway traffic, and eliminate remaining CI wall-clock test flakes (#40).
- Add Wave-3 long-horizon & hybrid-REPL upgrades (#35, #36, #37):
  - Add frontier model catalog entries (`gpt-6.2-sol`, `gpt-6.2-astra`, `gemini-4-carbon`/`neon`/`hydrogen`, `claude-opus-5-5` 128K output), URL-gated gateway `x-session-affinity` headers with same-origin redirect policy, and Harbor Gemini/Anthropic/OpenAI runtime parity (#35).
  - Emit `<harness_notice kind="bash-running" untrusted="true">` progress check-ins instead of prematurely settling when `bash_wake_wait_ms` expires, reserve the final turn for `bash-done`, hold back unterminated lines and unclosed PEM blocks across running deltas, persist redacted live background jobs in the compaction footer, and harden truncated-line `Read`/`Edit` guards plus `--resume` validation (#36).
  - Include `carnot-ext-repl` in default `carnot-cli` builds (deferred by default when `python3` is visible in the active sandbox/POSIX `PATH`, eager with `--repl`, disabled with `--no-repl`/`--profile minimal`), and expose `CarnotBuilder::keep_warm_cache(bool)` with CLI `--keep-warm-cache` / `--no-keep-warm-cache`, `config.toml` support, and backwards-compatible Harbor tri-state `repl` parity (#37).
- Add Wave-2 autonomous loop hardening (#29): workspace-snapshot short-circuit (`state_hash`) before re-running autonomous gates and `--goal` verifiers, idle-turn circuit-breaker (`IDLE_TURN_CAP = 3`), empty-reply recovery (up to 3 retries with automatic compaction when context ≥ 50% or 200k tokens), silent context-overflow detection, closed `<harness_notice>` framing with tag neutralization, subscription quota park & auto-wake (`resets_at > 60s`), global failover retry cap (`8`), and terminal HTTP 402 handling.
- Add reactive post-turn wake-ups for yielded `Bash` jobs with batching, `consumed` suppression, and `KeepWarmGuard` cache preservation (#30), plus cross-process OS `SessionLease` (PID + start-time verification) and PID-recycling-safe orphan process reaping across Seatbelt/Landlock/bwrap backends.
- Add persistent execution state surviving compaction (#31): `CodeMode` keeps a persistent QuickJS runtime with `store()` transactions across calls (emitting `<harness_notice kind="codemode-state">`), and new opt-in `carnot-ext-repl` (`--repl`, `--features ext-repl`) provides a lazy-spawned persistent `PythonRepl` running inside `carnot-sandbox` with CAS spilling, secret redaction, timeout recovery, and `<harness_notice kind="python-state">`.
- Add prompt introspection, transcript access, side questions, OpenAI Responses routing, and swarm scale primitives (#32):
  - Route OpenAI `gpt-5*`/`gpt-6*`/`o3*`/`o4*`/`codex-*` models to stateless `openai-responses` (`store: false`, `include: ["reasoning.encrypted_content"]`, `session_id` header, turn-scoped `x-codex-turn-state` sticky routing, dynamic per-model `model_routes` evaluation, and 24h `prompt_cache_retention` strictly whitelisted to `gpt-5.1`–`gpt-5.4`).
  - Add deferred `ReadTranscript` tool (`defer_loading: true`, pre-clip secret redaction, pagination & substring search across pre-compaction history).
  - Add cache-warm `/btw <question>` side questions in CLI REPL, TUI, and Rust SDK (`Agent::ask_side_question`, `disable_tool_use: true`, `skip_tail_cache_write: true`, `Esc`/`Ctrl+C` cancellation).
  - Add zero-API-call `carnot prompt --inspect [--json]` offline prefix, tool-budget, and capability auditor.
  - Add `FleetClaim` atomic lease tool and adaptive push/pull coordinator digest with unified inbox/archive locking and ingress secret redaction in `carnot-ext-subagent`.
- Rewrite the static system prompt as ~200 words of tool facts (no workflow rules, still free of date, path, git and environment data).
- Add `--shell-only` (`CarnotBuilder::shell_only`): `Bash` stays the only built-in workspace tool; `Read`, `Edit`, `Write` and `Grep` are excluded, while the sandbox, CAS spilling and compaction are unchanged.
- A failing `Bash` command appends up to three `[carnot:diagnostic-context]` windows (±6 numbered lines, ≤ 2.5 KiB) around the `path:line` sites it reports (rustc, Python, `path:line[:col]`), only for regular text files inside the workspace that the deny policy allows and that are not already in view; those lines can be edited by line number right away. Reruns of a failing command start with `[carnot:delta fixed N · new M · still K]`, or `[carnot:delta all N previous failures fixed]` once it passes (last 16 commands remembered).
- `Grep` collects up to 4×`limit` matches, ranks them (recently edited files, recently read files, definition lines, source trees before test/doc trees), groups the kept ones by file (`path:` then `  L12: text`) and accepts `context` (0–3 lines); shown lines can be edited by line number without a `Read`.
- `Read` accepts `fresh: true` (skipping stubs and auto-outline); a range already shown for the same file version returns a one-line stub, and repeating the same call returns the full text (bare `Read` keeps the 800-line auto-outline threshold).
- `Edit` and `Write` report `post_hash`; a rejected `Edit` records the numbered window it shows, so the retry needs no `Read`.
- The `ReadTracker` survives compaction and session resume: compaction keeps full-file hashes for `Edit`/`Write` conflict checks and shows current text around the latest edits of up to five files in the footer, while `--resume`, `session/load` and cold-pruning rebuild line views from surviving `Read` results (lines checked against disk) for targeted line-range `Edit` without unlocking blind `Write`.
- `Bash` waits 120 s before yielding a job (was 60 s); the default hard timeout stays 60 min; collecting a job waits up to `min(yield_ms, max_timeout_ms, 10 min)` by default (120 s with default config) and up to `min(max_timeout_ms, 30 min)` with an explicit `timeout` (was 2 min).
- Add the deferred `Compact` tool (`handoff`, `next_step`, optional `keep_files` ≤ 5 and `force`; registered with compaction unless excluded via `excluded_tools`; deferred via `defer_loading: true` on Anthropic — which enables native `tool_search_tool_regex` when no other deferred tools are present — and promoted directly or routed through `ToolSearch` on non-native providers): the model folds its own context into the handoff it writes, with no summarization call and no message kept after the summary. The handoff is neutralized and framed as non-authoritative; Tier-0 anchors stay intact and turn-1 messages with harness context, attachments, or text over 24 KiB stay verbatim up to 32k tokens; `keep_files` come back as numbered snippets (≤ 6 KiB, confined reads) that can be edited by line. It must be the only tool call of its turn, and below 75% context fill it is refused, with `current_ctx`, `estimated_post_ctx`, `write_read_ratio` and `break_even_turns`, when it would save under 4,000 tokens or take more than 15 turns to repay rewriting the cache. `CompactionApplied` reports `mode: "model"`.
- Add sensor notes (`modules.sensors`, default on, off in the `minimal` profile): one-line facts appended to the conversation and never removed. `[carnot:meter turn=12/50 ctx=104k/200k (52%) cost=$0.42/$2.00]` when 50, 80 or 95% of the turn, context or cost budget is crossed (and right before the first resumed turn after `--resume`); `[carnot:revisit ...]` when a file returns to a content it already had; `[carnot:stall ...]` when a command fails the same way across ≥ 3 runs and ≥ 5 edits; `[carnot:explore ...]` at 12, 24 and 48 consecutive read-only turns; and one `[carnot:state ...]` follow-up turn per prompt when the model stops on edits its last verification `Bash` run failed or did not cover.
- Add the cache clock (`keep_warm_cache`, default on; `Provider::keep_warm`, `Agent::spawn_keep_warm_guard`): while a tool wave, autonomous gate, goal verification or subagent fleet wait sends no request, the last request is re-sent with `max_tokens: 0` shortly before the 5-minute cache tail expires (at most 8 times per wait, fewer on models whose cache write/read price ratio is lower). Only on providers with explicit cache breakpoints, a cached prefix ≥ 2,048 tokens and a rolling TTL ≤ 10 min; skipped when the request is incompatible with `max_tokens: 0` (extended thinking `budget_tokens`, structured outputs `output_config.format`, or forced `tool_choice`). The cost is reported as `keep_warm_pings` / `keep_warm_cost_usd` and included in the session total; a cache-reading refresh keeps `hybrid` retention from switching to `long` after the wait. The subagent coordinator's heartbeat turn goes from 240 s to 30 min while the clock is active, and wakes promptly if the clock stops early.
- `Subagent` accepts `role` (`explore`/`research` start a fresh worker at low effort, `review` at medium, `implement` at the parent's; an explicit `effort` wins), and fresh workers receive the workspace facts and `AGENTS.md`/`CLAUDE.md` block. `fork: true` is refused when the provider, model or effort differs from the parent's.
- `LspQuery` accepts `queries` (up to 16, run concurrently). Edits of one tool turn wait once for diagnostics instead of once per edit, and new errors in other files the session has open are reported with the edit that caused them. Modules get an `after_tool_batch` hook, called once per tool turn.
- Goal mode runs every `verify_commands` entry and reports each result, shows the verifier untracked files (≤ 64) and `git diff --stat HEAD`, and gives it 8,192 output tokens (was 1,024).

### Performance & footprint
- Speed up local Rust iteration (#38): set `debug = "line-tables-only"` in `[profile.dev]` (3.6× faster incremental `carnot-cli` test relink on Apple Silicon) and add `[profile.fast-release]` (`opt-level = 2`, `lto = "thin"`, `codegen-units = 16`, ~2× faster release builds).
- Cargo output compression applies from three collapsed lines (was eight), drops empty test suites and groups repeated identical rustc diagnostics per file as `header (×N; first at path:line)` after the first occurrence.
- Shrink the macOS release binary from 11.7 MB to 7.3 MB (7.0 MiB, `−37.3%`; `__TEXT.__const` from 5.55 MB to 0.95 MB): tree-sitter grammars become the opt-in `syntax` feature (`carnot-tools`, `carnot-cli`), replaced by default with a dependency-free lexical outliner and delimiter check (Rust, Python, TypeScript/JavaScript, Go, plus Markdown headings, top-level JSON keys and TOML tables); `serde_json` drops `preserve_order` (JSON objects are now emitted with sorted keys); the bundled `webpki-root-certs` fallback is only linked off Apple and Windows.
- Start a session in a linked git worktree with persisted session state in 6.1 ms median instead of 28.0 ms (`−78.2%`): the sandbox reads `.git`/`commondir` instead of spawning `git rev-parse`, and grants git write access only when the `gitdir: ` pointer is well formed, `HEAD` is a regular file naming a ref or object id, and `objects`/`refs`/`logs` are real directories rather than symlinks.
- Cut an `Edit`/`Write` atomic write on macOS from ~4.9 ms to ~0.3 ms and speed up macOS `SessionStore` appends by ~8.8 ms (`fsync` instead of `F_FULLFSYNC`; an OS/process crash preserves writes, while sudden power loss may lose the last write); CAS blobs skip the flush; a blob already stored is reused only after its BLAKE3 digest is verified, and a corrupt one is replaced atomically.
- Run `Grep` 2–3× faster (one regex pass per file when the file has no `\r` and the pattern no text anchor such as `\A`, `\z` or `(?-m)`, with the same matching lines as the per-line search; reused read buffer; fewer `canonicalize` calls), cache tool specs, cap `ReadTracker` diff texts at 8 MiB, and run `carnot doctor` without a Tokio runtime.

### Fixes
- Send `static_system_prompt` as the leading `developer`/`system` input item on `openai-responses` (omitting top-level `instructions`, matching Codex CLI) and raise `MAX_STICKY_HEADER_BYTES` from 512 to 8,192 bytes so 780-byte OpenAI Fernet `x-codex-turn-state` headers are preserved instead of silently dropped (#33).
- Grant git write access in worktrees created with `git worktree add --relative-paths`: the sandbox resolved their relative back-pointer from the process directory and rejected them.
- Stop treating a mid-session effort change as cache-safe on Anthropic: `output_config.effort` is rendered into the prompt, so a different value invalidates the cached messages. `effort_preserves_cache` is now `false` for every Anthropic model (RPC `set_effort` with `scoped: true` no longer applies there, `Module::select_effort` is ignored, compaction keeps the session effort) and an effort change is reported as a cache break.
- Goal stagnation no longer depends on the verifier's wording: the fingerprint is the workspace content (status, diff against `HEAD`, untracked files; a bounded file walk outside git) plus the failing commands with their normalized output, so an unchanged workspace stagnates and a changing one does not.

### Maintenance
- Spilled tool output is pruned after its 7-day retention at the start of every session, not only on the first spill, and from the temp fallback store too; `carnot doctor` runs the same pass and reports it under `cas` (`retention_days`, `pruned_blobs`).
- The MCP Streamable HTTP transport reads SSE `data:` fields per the specification (one leading space removed instead of all leading whitespace). The four LLM adapters and the three MCP transports now share one incremental SSE decoder that no longer copies each event out of the receive buffer.
- MCP stdio, drop-in extensions and LSP servers run on one JSON-RPC peer: a drop-in extension that sends a request now gets a `-32601` error instead of silence, a message over 16 MiB closes an extension connection (as it already did for MCP and LSP), and an LSP request fails as soon as its server exits instead of at its timeout.
- Every effort parser accepts the same names and aliases (`med`, `extra-high`, `extra_high`, `ultrathink`): RPC `set_effort`, host extensions, ACP, `/effort`, `Subagent` and `effort` in `config.toml`. `--effort` still takes the five canonical names.
- `carnot-core` gains shared primitives (`ReasoningEffort::parse`/`as_str`, `clip_utf8`, `fsutil::atomic_write`, `sse::SseDecoder`, `jsonrpc`, `display`) with the Tokio and `reqwest` helpers behind the opt-in `rt` and `http` features; `ResolvedProviderSpec::direct`/`from_catalog` and `ProviderRegistry::resolve_spec_and_build` are new, and `ResolvedRpcModel` is now an alias of `ResolvedModelTarget`.
- Remove `McpClient::take_list_changed`, which nothing read: `tools/list_changed` still invalidates the schema cache.
- Enable nine more Clippy lints workspace-wide (`await_holding_lock`, `await_holding_refcell_ref`, `large_futures`, `inefficient_to_string`, `needless_collect`, `iter_with_drain`, `zero_sized_map_values`, `mutex_atomic`, `or_fun_call`).
- Consolidate workspace test fixtures (`−990` net Rust test LOC), move the 28-literal hardcoded-provider source scan into `scripts/validate_catalog.py`, replace wall-clock races (including the macOS `codemode` flake) with deterministic concurrency barriers and event-driven signals, harden sandbox/grep/Anthropic/CLI/Bash security and regression witnesses, and accelerate slow unit tests via paused Tokio clocks and minimal fixtures (`10.85 s → 9.31 s` post-compile).
- Update `benchmarks/render_footprint_svg.py` to plot apples-to-apples eager Turn-1 static prefix tokens (`static_prefix_eager_est_tokens`) and refresh `assets/benchmarks-{light,dark}.svg` and `README.md` with freshly measured numbers.

## [0.1.4] - 2026-12-01

### Features
- `turn_start` events carry `message_id`, the session entry id the assistant message of that request is journaled under, reserved before it streams: a host can match live output to the journal. A retry of the same request (transient stream error, emergency compaction) announces the same id again; a request that is stopped, fails for good or ends in an empty refusal leaves its id unused. Consumers that ignore unknown fields are unaffected.

## [0.1.3] - 2026-12-01

### Features
- Add Claude Pro/Max OAuth PKCE login (`carnot auth login anthropic`, including `--manual` copy-code `code#state` and JSON token exchange/refresh), `ANTHROPIC_OAUTH_TOKEN` support, and declarative `compat.claude_subscription` override for secret-hiding key proxies.
- Add Anthropic subscription wire adaptation (`claude-cli` headers, subscription betas, `x-anthropic-billing-header`, identity block, static prompt relocation preserving the 4-breakpoint cache ladder, and Claude Code tool name round-tripping).
- Add opt-in `ClaudeCodeSource` (`--claude-code-credentials`, `claude_code_credentials = true` in `~/.carnot/config.toml`, `CarnotBuilder::claude_code_credentials`) to reuse `~/.claude/.credentials.json` and macOS Keychain sign-ins with locked atomic write-back and `claude -p` fallback.

## [0.1.2] - 2026-11-30

### Fixes
- Stop replaying a `server_tool_use` whose result never came back (a response can end right after one): the Anthropic API refused every later request of the session with HTTP 400. A call answered in a later message, or still pending after `pause_turn`, is kept.
- Scale images to a 1568 px long edge when they enter a session and when a stored session loads: full-size screenshots broke Anthropic's many-image limit (HTTP 400) once a request carried more than 20 images. Sessions already stuck resume.

## [0.1.1] - 2026-11-27

### Performance & footprint
- Shrink release binary from 16.5 MB to 10.7 MB (`opt-level = "z"`, gzip-only `reqwest` without `brotli`/`deflate`, QuickJS `ext-codemode` opt-in).
- Cut cold start to 9.0 ms (core) / 9.7 ms (full) and peak RSS to 11.0 / 11.4 MiB by eliminating eager `git` subprocesses in `fast_git_branch` and `prune_stale_forks`, lazily initializing `WebFetch`/`WebSearch` HTTP clients, sharing `Arc<ProviderCatalog>` across `CarnotBuilder` and `SubagentModule`, and skipping `spawn_blocking` on single-threaded CLI runtimes.
- Tighten static system prompt (986 → 757 chars) and tool schema descriptions (836 tok core / 1 866 tok full).

### Fixes & architecture
- Replace custom HTTP/1.1 parser in `carnot-protocol` with `hyper` (with `half_close(true)` and native chunked transfer encoding).
- Skip persisting empty assistant messages on 0-token provider refusals.
- Split large modules (`anthropic`, `bash`, `acp`, `subagent`) into submodules.
- Add unit tests for `openai_responses`, `google`, `rpc`, `sandbox`, and `providers.json` schema validation in CI.
- Add reproducible footprint SVG generator (`benchmarks/render_footprint_svg.py`) and updated README charts.

## [0.1.0] - 2026-11-26

Initial release.

### Core runtime
- Async turn loop with effect-based parallel tool scheduling, live tool progress events, and a branching JSONL session log (`carnot-agent`, `carnot-session`).
- Static system prompt and 5 core tool schemas (`Read`, `Edit`, `Write`, `Grep`, `Bash`) kept byte-identical across directories, dates, and sessions (`carnot audit-prefix`).
- Configurable prompt-cache TTL (`short`, `hybrid`, `long`) and two-tier compaction that reuses the warm prefix.
- Content-addressed BLAKE3 spill store (`carnot-cas`) with secret redaction before writing to disk and deterministic output compressors for common test/build tools.

### Sandboxing & security
- OS sandbox for `Bash` (`carnot-sandbox`): macOS Seatbelt, Linux `bwrap`, and Linux Landlock (ABI v1–v6) fallback inside containers. Fails closed when no backend is available unless `--no-sandbox` is passed.
- Path confinement and `.git` write protection in `Read`, `Edit`, `Write`, and `Grep`.
- Workspace-local MCP configs, hooks, and drop-in extensions require explicit opt-in flags.

### Providers, protocols & extensions
- Data-driven provider catalog (`crates/carnot-ai/catalog/providers.json`) with 21 providers, multi-protocol `model_routes`, OAuth 2.0 (`carnot auth`), and offline `faux` provider for tests.
- Transports (`carnot-protocol`): ACP stdio, JSON-RPC stdio, and `hyper`-based HTTP/SSE server (`carnot serve`) with Bearer auth and localhost Host/Origin checks.
- SDKs: Rust (`carnot::CarnotBuilder`), Python (`sdk/python`), and TypeScript (`sdk/ts`).
- Built-in extensions: `web`, `lsp`, `subagent`, `memory`, `goal`, `hooks`, `claude-plugins`, and opt-in `codemode` (`--features ext-codemode`), plus MCP client and `carnot-ext/1` drop-in file extensions.
- Optional Ratatui TUI (`carnot-tui`) and plain REPL (`carnot --plain`).
