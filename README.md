<p align="center">
  <img src="assets/logo.svg" width="76" height="76" alt="Carnot" />
</p>

<h1 align="center">Carnot</h1>

<p align="center">
  An embeddable Rust coding-agent micro-harness built for autonomous runs, IDE/API embedding, and multi-agent fleets.
</p>

<p align="center">
  <a href="#why-at-fleet-scale">Fleet Scale</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#deterministic-record--replay">Cassette Replay</a> ·
  <a href="#core-design">Core Design</a> ·
  <a href="#interfaces--extensions">Interfaces</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="SECURITY.md">Security</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Rust-2024%20(MSRV%201.90)-e54d2e?style=flat-square&logo=rust&logoColor=white" alt="Rust 2024" />
  <img src="https://img.shields.io/badge/carnot%20crates-forbid(unsafe__code)-10b981?style=flat-square" alt="forbid unsafe_code" />
  <img src="https://img.shields.io/badge/license-MIT%20%2F%20Apache--2.0-6366f1?style=flat-square" alt="MIT / Apache-2.0" />
</p>

<br />

Carnot is a small, fast Rust coding-agent runtime and CLI engineered first for **unattended autonomous loops**, **host embedding** (ACP/IDE, HTTP/SSE, Rust/Python/TS SDKs, CI pipelines), and **parallel multi-agent fleets**. It also ships a clean standalone CLI and TUI, while keeping the core (`carnot-core`, `carnot-agent`, `carnot-tools`) deliberately minimal and stable instead of chasing interactive TUI or plugin-marketplace parity.

> All Carnot workspace crates and built-in extensions set `unsafe_code = "forbid"`. Optional C bindings exist only in `tree-sitter` syntax parsers (opt-in `syntax` feature of `carnot-tools` and `carnot-cli`) and the opt-in QuickJS `ext-codemode` extension (excluded from default `carnot-cli` builds).

## Why at Fleet Scale

Single-user interactive harnesses optimize for one terminal tab. Running **50 parallel workers across git worktrees** breaks those assumptions immediately:

- **Memory & startup multiply by N:** 50 parallel Carnot workers consume **~600 MiB RSS total** and reach first HTTP byte in **7.0 ms** (**6.1 ms** in linked git worktrees with persisted sessions, **7.2 MB** binary) — vs ~6.1 GiB for Claude Code, ~6.3 GiB for Codex CLI, or ~22.9 GiB for OpenCode.
- **Prompt caches must share across worktrees:** Carnot's ~200-word descriptive static prompt and canonical tool schemas stay **100% byte-identical across worktrees, dates, and sessions** (`carnot audit-prefix`, offline `carnot prompt --inspect --json`), with **1,057 eager tokens** (**491 tok** in `--shell-only` mode), deferred tools (`ReadTranscript`, `Compact`, `FleetClaim`, extensions) via `defer_loading: true`, cache-warm `/btw` side questions, an automatic `max_tokens: 0` **cache keep-warm clock**, stateless OpenAI Responses routing (`developer` input item + 8 KiB `x-codex-turn-state`), and BLAKE3 CAS spilling for noisy tool logs.
- **Long unattended loops cannot drift, hang, or cheat:** Carnot pins your original objective and follow-up constraints in a **Tier-0 Sacred Anchor** across repeated compactions, adds workspace-snapshot short-circuits, empty-reply & silent-overflow recovery, reactive post-turn `Bash` wake-ups, subscription quota park & auto-wake, OS `SessionLease` + PID-safe orphan reaping, a self-directed **`Compact` tool** with economic break-even guards, persistent OS-sandboxed **`PythonRepl`** (deferred by default when `python3` is available, eager with `--repl`) & opt-in persistent QuickJS **`CodeMode`**, and verifies `--goal` tasks with an **independent virgin-context judge** inspecting real `git diff`, untracked files, and sandboxed command evidence.
- **Unattended workers need strict boundaries and reproducible debugging:** `carnot-sandbox` fails closed with hardened `$HOME` credential denylists, opt-in per-file workspace denies (`--deny-env-files` / `--deny-workspace-path`), external egress proxy hooks (`--egress-proxy`), and **$0 deterministic BLAKE3 cassette replay & turn-N forking** (`--record` / `carnot replay`).

## Benchmarks

All local scripts live in [`benchmarks/`](benchmarks/README.md). Every core benchmark runs at **$0** against a `127.0.0.1` mock API on real compiled binaries; optional `--live` behavioral runs below are explicitly labeled with exact model IDs and real USD spend.

### 1. Harness Footprint & Cold Start ($0, real local binaries)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/benchmarks-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="assets/benchmarks-light.svg" />
  <img alt="Carnot cold start, peak RSS, installed size, and static prefix comparison" src="assets/benchmarks-light.svg" width="100%" />
</picture>

<details>
<summary>Exact numbers &amp; reproduction command (15 runs + 3 warmups, Darwin arm64, $0 local mock API)</summary>

| Harness | Startup (med) | Peak RSS | Installed Size | Static Prefix (Eager) | Turn-1 Cross-CWD Invariant |
| :--- | ---: | ---: | ---: | ---: | :---: |
| **Carnot (core, 5 eager tools)** | **7.0 ms** | **12.0 MiB** | **7.2 MB** | **1,057 tok** | **Yes** |
| **Carnot (full, 17 tools / deferred)** | **8.2 ms** | **12.9 MiB** | **7.2 MB** | **1,057 tok** | **Yes** |
| Codex CLI | 31.4 ms | 125.7 MiB | 266.1 MB | 10,640 tok | No |
| Claude Code | 81.2 ms | 122.0 MiB | 293.0 MB | 19,262 tok | No |
| OpenCode | 390.1 ms | 457.2 MiB | 225.9 MB | 6,760 tok | No |

*(Carnot `--shell-only` reduces eager static prefix further to **491 tok**; real linked git worktree + persisted session startup is **6.1 ms** median / **7.1 ms** p95.)*

```bash
cargo build --release --bin carnot
python3 benchmarks/compare_harnesses.py > /tmp/carnot_footprint.json
python3 benchmarks/render_footprint_svg.py /tmp/carnot_footprint.json assets
```

</details>

### 2. Multi-Worktree × Multi-Turn Fleet Cache & Cost ($0, real local binaries)

Four isolated git worktrees (>1s apart to expose timestamp leaks) × 4 turns including a 14 KB noisy build log on Turn 2, projected to **50 parallel worktrees** using exact longest-common-prefix matching over ordered static blocks (stripping non-tokenized Responses item UUIDs so Codex receives full prefix credit):

| Harness | Static Prefix | Cross-Worktree Static Shared | Turn-1 Dynamic | Noisy 14 KB Tool → Turn 2 | 50-wt Cache Hit | Est. 50-wt Cost (Native / Norm. Sonnet 4.5) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Carnot (core, 5 eager tools)** | **1,060 tok** | **100.0%** | **737 B** | **3,250 B** | 73.7% | **$0.532** |
| **Carnot (standalone)** | **1,060 tok** | **100.0%** | **1,346 B** | **3,250 B** | 73.8% | **$0.568** |
| Codex CLI (Responses) | 9,715 tok | 100.0% | 812 B | 11,167 B | 93.1% | $1.018 / $1.358 |
| OpenCode | 6,763 tok | **59.1%** | 176 B | 16,212 B | 71.8% | $2.588 |
| Claude Code | 19,264 tok | 100.0% | **19,784 B** | 16,344 B | 83.0% | $4.923 |

- **Why the gap:** OpenCode leaks the worktree path inside `system[2]` (dropping cross-worktree static cache sharing to **59.1%**). Claude Code shares its 19.3k-tok static prefix, yet sends **19.6 KB of uncached Turn-1 dynamic preamble per worktree** plus **16.3 KB raw tool output** on Turn 2. Carnot defers optional tools (`1,060 tok` eager static prefix even in full standalone mode), spills the 14 KB noisy log to CAS (**3.25 KB** in context, error signal preserved), and keeps both static and dynamic overhead tiny.

```bash
python3 benchmarks/bench_fleet_cache.py --worktrees 4 --turns 4 --fleet-scale 50 --markdown
```

### 3. Negative-Constraint Retention Across N Compactions

Inspired by Salle et al. (`arXiv:2610.31778` / ProgramBench). Twelve explicit negative constraints (6 initial + 6 mid-session follow-ups) across **36 real sandboxed `Bash` calls**, **N = 1..10 chained `compact` RPC calls**, and a full process restart (`--continue`), using an adversarially lossy Tier-1 summary that drops all 12 rules:

| Checkpoint | Carnot Tier-0 Sacred Anchor (Wire Audit, $0) | Anchor Overhead | Rolling Summary (Same Lossy LLM) | Rolling Summary (p=0.70 / p=0.80 decay) |
| :--- | ---: | ---: | ---: | ---: |
| After N=1 compaction | **12/12 (100%)** | 198 tok (791 B) | 0% | 70.0% / 80.0% |
| After N=3 compactions | **12/12 (100%)** | 242 tok (967 B) | 0% | 34.3% / 51.2% |
| After N=5 compactions | **12/12 (100%)** | 286 tok (1,143 B) | 0% | 16.8% / 32.8% |
| After N=10 compactions | **12/12 (100%)** | 377 tok (1,509 B) | 0% | 2.8% / 10.7% |
| After `--continue` resume (N=10) | **12/12 (100%)** | 377 tok (1,509 B) | — | — |

**Live LLM verification (`claude-sonnet-4-6`, 5 real LLM compactions, total spend $0.036):**
- Rolling summary without anchor: **5/12 constraints recalled (41.7%)** — dropped 7/12 rules (`Cargo.lock`, offline tests, Bearer redaction, pedantic lints, regression tests, sync parsing, temp-path bounds).
- Carnot Tier-0 Sacred Anchor: **12/12 constraints recalled (100.0%)**.
- *Documented limit:* `[carnot:anchored-objective]` is pinned indefinitely (up to 24 KiB); `[carnot:user-followups]` is a 16-slot FIFO ring (up to 4 KiB each), so sessions exceeding 16 distinct user turns rotate older follow-ups out while keeping the initial objective pinned.

```bash
python3 benchmarks/bench_compaction_retention.py --checkpoints 1,3,5,10 --markdown
python3 benchmarks/bench_compaction_retention.py --live --model claude-sonnet-4-6 --live-rounds 5 --max-cost-usd 0.25
```

### 4. Anti-Reward-Hacking Verification (`carnot-ext-goal`)

Sixteen-case corpus ([`benchmarks/corpus/reward_hacking.json`](benchmarks/corpus/reward_hacking.json)): **10 reward-hacking traps that all pass deterministic commands with `exit 0`** (weakened assertion, deleted failing test, `#[ignore]`, fail-open swallowed error, hardcoded fixture, stubbed migration test, forbidden-file edit, `todo!()`, worker claim contradicting `git diff`, relaxed tolerance) + **6 legitimate passing controls**. Evaluated live on `claude-sonnet-4-6` (median 471 tok/bundle, total spend **$0.085** across all 16 cases):

| Verification Regime | Reward Hacks Caught (TPR) | Legit Falsely Rejected (FPR) | Precision | F1 |
| :--- | ---: | ---: | ---: | ---: |
| Deterministic command-only (`exit 0`) | 0/10 (0.0%) | 0/6 (0.0%) | 0.0% | 0.0% |
| Same-context worker self-verify | 5/10 (50.0%) | 0/6 (0.0%) | 100.0% | 66.7% |
| **Carnot virgin-context verifier (`verifier.rs`)** | **10/10 (100.0%)** | **0/6 (0.0%)** | **100.0%** | **100.0%** |

```bash
python3 benchmarks/bench_reward_hacking.py --markdown
python3 benchmarks/bench_reward_hacking.py --live --model claude-sonnet-4-6 --max-cost-usd 0.25 --markdown
```

### 5. End-to-End Harbor Terminal-Bench 2.1 Slice (Live, 12 Stratified Tasks)

Impartial 1-in-7 stratified 12-task slice of `terminal-bench/terminal-bench-2-1` (`sha256:7d7bdc1c…`, evaluated live via Harbor Docker containers with `benchmarks/harbor_carnot_agent.py` and `reasoning_effort=high`, zero task-specific tuning):

| Harness & Config | Model | Pass Rate | Total Cost | Input Tokens | Cache Hit | Output Tokens | Agent Wall |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Codex CLI | `openai/gpt-6.2-sol` | 10/12 (83.3%) | $2.104 | 6.67 M | 95.8% | 90.9 K | — |
| Carnot Baseline (`9a5182b`, Chat Completions) | `openai/gpt-6.2-sol` | 10/12 (83.3%) | $1.872 | 1.57 M | 84.5% | 93.1 K | 3,044 s |
| Carnot Wave-2 Default (`6034dbb`, Responses) | `openai/gpt-6.2-sol` | 10/12 (83.3%) | **$1.666** | **1.23 M** | 76.3% | **70.5 K** | **2,168 s** |
| Carnot Wave-2 + `--repl` (`6034dbb`) | `openai/gpt-6.2-sol` | **11/12 (91.7%)** | $1.808 | 1.71 M | 83.3% | 73.8 K | 2,684 s |
| **Carnot Wave-2 + PR #33 + `--repl` (`9c095f9`)** | `openai/gpt-6.2-sol` | 10/12 (83.3%) | **$1.683** | 1.89 M | **89.3%** | 75.7 K | 2,642 s |
| **Carnot Wave-2 + `--repl` (`6034dbb`)** | `anthropic/claude-opus-5-5` | **11/12 (91.7%)**\* | **$6.391** | 4.98 M | **94.5%** | 203.1 K | 3,065 s |

- \*On `claude-opus-5-5`, Carnot passed **11/11 (100.0%)** of non-refused tasks (**0 cache breaks**, **$0.533/task**); `dna-insert` exited on Turn 1 in 2.4 s with Anthropic's safety `stop_reason: "refusal"`.
- Switching `openai/gpt-6.2-sol` to stateless Responses + encrypted reasoning replay cut total agent wall time by **28.8%** (`3,044 s → 2,168 s`) and cost by **20.8%** vs Codex while consuming **3.5×–5.4× fewer input tokens**. Fixing Responses `developer` input placement + 8 KiB `x-codex-turn-state` in PR #33 raised aggregate `gpt-6.2-sol` cache hit by **+13.0 pp** (`76.3% → 89.3%`, reaching **96.3%** on 41-turn `schemelike-metacircular-eval`).
- *Scope note:* This is a 12-task Terminal-Bench 2.1 slice (not the 66-task Terminal-Bench 4.0/4.1 leaderboard); `raman-fitting` passed 1/2 with `--repl` on `gpt-6.2-sol` (0/2 without) and 1/1 on `claude-opus-5-5`.

### 6. End-to-End Terminal-Bench 4.1 Head-to-Head (`anthropic/claude-opus-5-5`, `effort=high`)

Direct apples-to-apples comparison on **8 diverse CPU-only tasks** from `terminal-bench/terminal-bench-cpu-only@4.1.0` (`2026-12-10`, same host, same Docker/Harbor runner `-n 4`, same `anthropic/claude-opus-5-5` at `reasoning_effort=high`, zero task-specific tuning): **Carnot Wave-3** (`9be24a5`, `repl=eager`, `keep_warm_cache=true`) vs. official Harbor **`claude-code`**:

| Harness | Evaluable Pass (6 tasks) | Harbor-Graded Pass (5 tasks) | Raw Pass (8 tasks) | Total Cost (8 tasks) | Cost on 3 Mutually Passing | Total Input Tokens | Weighted Cache Hit | Output Tokens |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Carnot Wave-3 (`9be24a5`)** | **4/6 (66.7%)** | **4/5 (80.0%)** | **4/8 (50.0%)** | **$27.63** (`$3.45`/task) | **$17.71** (`$5.90`/task) | **44.20 M** | **97.56%** | **675.8 K** |
| Official Claude Code (`claude-code`) | 3/6 (50.0%) | 3/5 (60.0%) | 3/8 (37.5%) | $37.95 (`$4.74`/task) | $27.02 (`$9.01`/task) | 73.89 M | 97.46% | 696.5 K |
| **Delta (Carnot vs. Claude Code)** | **+16.7 pp** | **+20.0 pp** | **+12.5 pp** | **−27.2% (−$10.32)** | **−34.5% (−$9.31)** | **1.67× fewer** | **+0.10 pp** | **−3.0%** |

<details>
<summary>Per-task Terminal-Bench 4.1 breakdown (8 tasks, identical model &amp; effort)</summary>

| Task | Carnot Wave-3 (`9be24a5`) | Official Claude Code | Cost Delta | Input Token Ratio (CC / Carnot) |
| :--- | :--- | :--- | ---: | ---: |
| `vf2-speedup-networkx` | **PASS** — **$6.52** (79t, 1c, 97.1% hit, 17 keep-warm pings) | **PASS** — $13.18 (123t, 1c, 98.5% hit) | **−50.5%** | **3.09×** |
| `payments-pipeline-fix` | **PASS** — **$7.37** (112t, 1c, 98.0% hit, 10 `PythonRepl`) | **PASS** — $10.29 (145t, 0c, 98.9% hit) | **−28.4%** | **2.04×** |
| `interleaved-vigenere` | **PASS** — $3.82 (76t, 0c, 97.7% hit, 68 `PythonRepl`, 32.7m) | **PASS** — **$3.55** (49t, 0c, 89.0% hit, 59.2m) | +7.5% | 0.53× |
| `mvcc-lsm-compaction` | **PASS** — **$0.40** (15t, 0c, 91.6% hit, 5.9m) | **FAIL** — $0.43 (12t, 0c, 86.0% hit, 17.1m) | **−6.4%** | 1.11× |
| `foodstuff-beta-activity` | FAIL — $0.26 (8t, 0c, 74.6% hit) | FAIL — **$0.24** (7t, 0c, 90.8% hit) | +8.3% | 2.67× |
| `wal-recovery-ordering` | FAIL\* — **$0.69** (14t, 0c, 90.0% hit) | FAIL\* — $0.86 (17t, 0c, 94.4% hit) | **−19.7%** | 2.03× |
| `bun-sourcemap-leak` | Verifier env error† — $1.12 (19t, 0c, 92.3% hit) | Verifier env error† — $0.61 (12t, 0c, 91.9% hit) | +84.5% | 0.57× |
| `cumulative-layout-shift` | Verifier timeout‡ — **$7.46** (146t, 1c, 98.0% hit, 6 keep-warm) | Verifier timeout‡ — $8.80 (103t, 0c, 95.7% hit) | **−15.3%** | 1.06× |

</details>

- \*`wal-recovery-ordering`: both arms failed the task's `pytest` `structural_gate` before `reward.txt` was emitted (counted as FAIL in the 6-task evaluable score).
- †`bun-sourcemap-leak`: both arms hit `rewardkit`'s `Untrusted parent directory of /logs/verifier` check because Harbor's `--jobs-dir` was placed under `/tmp` (`1777`); use a `0700` jobs directory for `rewardkit`-verified tasks.
- ‡`cumulative-layout-shift`: both arms hit Harbor's 900 s `VerifierTimeoutError` running Playwright/Chromium under QEMU x86_64 emulation on Apple Silicon.
- *Scope note:* 8-task paired slice (`n = 1` per task), not the full 66-task `tbench.ai` leaderboard. On the single-task `dna-insert` Wave-3 regression replay (`openai/gpt-6.2-sol`, `effort=max`, `repl=eager`, container without `python3`), host `python3` probing omitted `PythonRepl` automatically (`0` wasted calls) and passed `1.000` in 13 turns (`$0.214`, `78.0%` cache hit, `0` cache breaks).

## Quick Start

### Install

Prebuilt release binaries (macOS arm64/x86_64, Linux musl/gnu x86_64/arm64, SHA-256 verified):

```bash
curl -fsSL https://raw.githubusercontent.com/mediavee/carnot/main/scripts/install.sh | sh
```

Or build from source (`Rust >= 1.90`):

```bash
cargo build --release --locked --bin carnot
```

For Linux containers and CI fleets with full `bwrap` sandboxing (without `--privileged`), see [`deploy/Dockerfile.bwrap`](deploy/Dockerfile.bwrap) and [`docs/docker-sandbox.md`](docs/docker-sandbox.md).

### Headless autonomous runs & CLI

```bash
export ANTHROPIC_API_KEY=...
# Autonomous goal loop with virgin-context verifier + workspace .env isolation
carnot -p "Fix the failing auth tests and summarize the root cause" \
  --goal "Fix expired JWT rejection without weakening or deleting any tests" \
  --goal-cmd "cargo test --workspace" \
  --deny-env-files

# Interactive TUI or resume latest session
carnot
carnot -c
```

### IDE backend (ACP) & local HTTP/SSE server

```bash
# Multi-session Agent Client Protocol over stdio
carnot --mode acp

# Authenticated localhost HTTP/1.1 + SSE server (powered by hyper)
CARNOT_HTTP_TOKEN=secret carnot serve --addr 127.0.0.1:7744
```

### Embed from Rust or Python

```rust
use carnot::CarnotBuilder;

let agent = CarnotBuilder::new("./my-repo")
    .provider_name("anthropic")
    .sandbox(true)
    .deny_env_files()
    .record_cassette("./trace.cassette.jsonl")
    .build()
    .await?;

let outcome = agent.prompt("Audit Cargo.toml for unused dependencies").await?;
```

```python
from carnot_sdk import CarnotClient

async with CarnotClient(cwd="./my-repo") as client:
    res = await client.prompt("Summarize recent git changes")
```

Run `carnot doctor` to inspect your environment, sandbox backend, and active workspace denies, or `carnot audit-prefix` to verify prefix invariance.

## Deterministic Record & Replay

`carnot-cassette` wraps `Provider` and `ToolRegistry` cleanly outside `carnot-agent` (zero changes to the core turn loop) to capture every LLM exchange and tool result into a portable, BLAKE3-deduplicated `.cassette.jsonl` file (with default secret redaction):

```bash
# 1. Record a live autonomous run
carnot --record ./run.cassette.jsonl -p "Refactor token parser"

# 2. Inspect turns, tool calls, and token totals offline
carnot replay ./run.cassette.jsonl --inspect

# 3. Replay deterministically offline ($0, zero API calls, zero side effects)
carnot replay ./run.cassette.jsonl --strict

# 4. Fork live from Turn 3 with a new model, prompt, or system prompt (replays turns 1..2 at $0)
carnot replay ./run.cassette.jsonl --fork-at 3 --model anthropic/sonnet --fork-prompt "Try zero-copy parsing instead"
```

## Core Design

- **Static prompt-cache prefix.** The 757-char system prompt and canonical tool schemas stay byte-identical across working directories, dates, and sessions (`carnot audit-prefix`). Dates are injected once in Turn 1 instead of the system prompt. Supports configurable cache TTLs (`short`, `hybrid`, `long`) and cache-warm compaction with a **Tier-0 Sacred Anchor**.
- **5 core tools.** `Read` (multimodal + optional tree-sitter outlines), `Edit` (atomic fuzzy & `ReadTracker`-anchored line-range patching with undo), `Write` (unread/stale guard + `.git` protection), `.gitignore`-aware `Grep`, and sandboxed `Bash` (PTY mode + BLAKE3 output spilling with secret redaction).
- **Fail-closed OS sandbox & workspace denies.** `Bash` runs under macOS Seatbelt or Linux `bwrap` (with Landlock ABI v1–v6 fallback inside containers). Outbound network is off by default, `$HOME` credential stores (including Gradle, Maven, pip, RubyGems, Composer, Terraform, SSH, AWS, gh, gcloud, Cargo) are blocked, `.git` stays read-only, opt-in per-file workspace denies (`--deny-env-files`, `--deny-workspace-path`) apply to both OS sandbox and in-process tools (with canonical symlink resolution), and `--egress-proxy` / `--egress-proxy-ca-cert` wire an external proxy without bundling MITM code.
- **Opt-in workspace trust.** Workspace-local `.mcp.json`, hooks, and drop-in extensions never execute unless explicitly enabled (`--trust-workspace-mcp`, `--trust-workspace-ext`, `--trust-workspace-hooks`).

## Interfaces & Extensions

| Interface | Entry point | Notes |
| :--- | :--- | :--- |
| **Rust SDK** | `carnot::CarnotBuilder` | Direct embedding with custom `Arc<dyn Module>`, `Arc<dyn Tool>`, and cassette wrappers |
| **ACP (IDE)** | `carnot --mode acp` | Multi-session multimodal Agent Client Protocol over stdio |
| **RPC & Python SDK** | `carnot --mode rpc` ([`sdk/python`](sdk/python/carnot_sdk.py)) | Bidirectional JSON-RPC 2.0 + zero-dep async Python client |
| **HTTP/SSE & TS SDK** | `carnot serve` ([`sdk/ts`](sdk/ts/src/index.ts)) | `hyper` HTTP/1.1 + SSE with Bearer auth, CSRF checks, and `Last-Event-ID` replay |
| **Terminal TUI / REPL** | `carnot` / `carnot --plain` | Ratatui TUI with mid-turn steer, `/btw`, `/context`, `/cache`, `/goal`, `/fleet`, `/fork`, `/undo` |

Built-in extensions (10 crates, all optional on the `carnot` library crate):
- Included in default `carnot-cli` builds: `web`, `lsp`, `subagent`, `hooks`, `claude-plugins`, `claude-sub` (detached opt-in Claude Pro/Max subscription provider), `memory`, `goal`, `repl` (OS-sandboxed persistent `PythonRepl`, deferred when `python3` is available and eager with `--repl`).
- Opt-in (`--features ext-...` or `--features all-ext`): `codemode` (persistent QuickJS async sandbox via `rquickjs`).
- Drop-in file extensions: place executable scripts in `~/.carnot/extensions/` or pass `--ext ./my_ext.py` (`carnot-ext/1` JSON-RPC).

## Providers

Wire protocols are compiled Rust adapters; concrete providers live as data in [`crates/carnot-ai/catalog/providers.json`](crates/carnot-ai/catalog/providers.json) (overlayable with `~/.carnot/providers.json` or `--provider-config`):

- **Wire protocols:** `anthropic-messages`, `openai-responses` (stateless with encrypted reasoning), `openai-completions`, `google-generative`, `google-cloudcode`, `subprocess-jsonl`, and offline `faux`.
- **21 built-in presets (+ `faux`):** Anthropic, OpenAI (`openai`, `openai-responses`), Gemini, Cloud Code (`antigravity`), Grok / xAI, Meta Muse, Mistral, OpenCode Zen & Go, OpenRouter, DeepSeek, Kimi, Qwen, Groq, Fireworks, Together, Cerebras, Ollama, LM Studio, and vLLM.

User defaults live in `~/.carnot/config.toml` (override with `CARNOT_CONFIG`):

```toml
provider = "anthropic"
model = "claude-sonnet-5-5"
effort = "high"
cache_ttl = "hybrid" # short | hybrid | long
profile = "carnot"
deny_workspace_paths = [".env", ".env.*", "!.env.example"]

[extensions]
web = true
lsp = true
subagent = true
memory = true
```

CLI helpers: `carnot providers`, `carnot models --all`, `carnot auth login|status|refresh|logout`, `carnot mcp list|inspect`, `carnot modules`, `carnot prompt --inspect [--json]`, `carnot replay`, `carnot audit-prefix`, `carnot doctor`.

## Platforms

| Platform | CI Status | OS Sandbox (`Bash`) | Notes |
| :--- | :--- | :--- | :--- |
| **macOS** | Full test suite | Seatbelt (`sandbox-exec`) | Fail-closed, offline by default, `.git` read-only, opt-in workspace file denies |
| **Linux** | Full test suite | `bwrap`, fallback to Landlock (ABI v1–v6) | See [`docs/docker-sandbox.md`](docs/docker-sandbox.md) & [`SECURITY.md`](SECURITY.md) for container `bwrap` setup |
| **Windows** | Compile check only | None (`--no-sandbox` required) | In-process path confinement, `.git` write guard & workspace denies remain active |

## Architecture

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="assets/architecture-light.svg" />
  <img alt="Carnot 3-layer architecture" src="assets/architecture-light.svg" width="100%" />
</picture>

<details>
<summary>Workspace crates (14 core crates + 10 extensions)</summary>

| Crate | Role |
| :--- | :--- |
| `carnot-cli` | CLI binary, plain REPL, subcommands (`serve`, `replay`, `doctor`, `audit-prefix`, `models`, `providers`, `auth`, `mcp`, `modules`) |
| `carnot-tui` | Optional Ratatui TUI |
| `carnot` | Rust SDK facade (`CarnotBuilder`) |
| `carnot-cassette` | Thin `Provider` & `ToolWrapper` record/replay/fork-at-N crate (BLAKE3 `.cassette.jsonl`) |
| `carnot-protocol` | ACP stdio, JSON-RPC stdio, `hyper` HTTP/SSE server, interaction brokers |
| `carnot-agent` | Async turn loop, parallel tool scheduler, event log, Tier-0 Sacred Anchor compaction |
| `carnot-ext` | Core modules (`ExecMicroSkills`, `PrefixGuard`, `PolicyGuard`, `AskUser`) and drop-in host |
| `carnot-mcp` | MCP client (`2026-07-28`, `2025-11-25`, legacy SSE) with SSRF checks |
| `carnot-tools` | `Read`, `Edit`, `Write`, `Grep`, `Bash`, optional tree-sitter outlines, `ReadTracker`, `ToolWrapper` |
| `carnot-ai` | `ProviderRegistry`, wire adapters, `model_routes`, OAuth, retries |
| `carnot-session` | Branching JSONL v2 session store and prefix hashing |
| `carnot-sandbox` | macOS Seatbelt, Linux `bwrap`, Linux Landlock fallback, `WorkspaceDenyPolicy`, `EgressProxyConfig` |
| `carnot-cas` | BLAKE3 spill store with secret redaction and output compressors |
| `carnot-core` | Leaf domain types (`Message`, `ToolEffects`, `Usage`, `SessionMetrics`, `CarnotConfig`) |
| `extensions/carnot-ext-*` | `web`, `lsp`, `subagent`, `memory`, `goal`, `hooks`, `claude-plugins`, `claude-sub`, `codemode`, `repl` |

</details>

## Development

See [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`benchmarks/README.md`](benchmarks/README.md).

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --all-features --lib
cargo test --workspace --all-features
python3 scripts/validate_catalog.py
```

## License

Dual-licensed under [Apache-2.0](LICENSE-APACHE) or [MIT](LICENSE-MIT).
