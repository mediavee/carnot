# Local Benchmarks & Evals

Reproducible scripts to measure Carnot locally without committing stale scorecards to git. Every core benchmark runs at **$0** against a local `127.0.0.1` mock API using real compiled binaries; optional `--live` modes are strictly opt-in and enforce hard `--max-cost-usd` caps.

## 1. Harness Footprint ($0, ~30s)

Measures cold startup latency, peak RSS, installed footprint, static prefix size, cross-directory prefix invariance, and noisy-tool context discipline against locally installed CLIs (`codex`, `claude`, `opencode`, `pi`) using a local mock API:

```bash
cargo build --release --bin carnot
python3 benchmarks/compare_harnesses.py > /tmp/carnot_footprint.json
python3 benchmarks/render_footprint_svg.py /tmp/carnot_footprint.json assets
```

Quick zero-cost prefix CI gate:

```bash
cargo run --release --bin carnot -- audit-prefix
```

## 2. Multi-Worktree × Multi-Turn Fleet Cache & Cost ($0, ~25s)

Runs real local CLI binaries (`carnot-core`, `carnot`, `codex`, `claude`, `opencode`) across isolated git worktrees (separated by >1s to expose timestamp leaks) through a 4-turn coding loop including a 14 KB noisy build log on Turn 2:

```bash
cargo build --release --bin carnot
python3 benchmarks/bench_fleet_cache.py --worktrees 4 --turns 4 --fleet-scale 50 --markdown > /tmp/carnot_fleet.json
```

**Methodology & limits:**
- Server-side prompt caching is simulated via exact longest-common-prefix matching over ordered static blocks (`tools` + `system`/`developer`, stripping non-tokenized OpenAI Responses client item UUIDs) and rolling conversation prefixes; token counts are estimated as `bytes / 4`.
- Reports both native provider pricing (`Sonnet 4.5` `$3/$15`, `GPT-5.4` `$2.50/$10`) and apples-to-apples normalized `Sonnet 4.5` pricing projected to 50 parallel worktrees (`1 cold + 49 warm`).

## 3. Negative-Constraint Retention Across N Compactions ($0 offline, opt-in `--live`)

Inspired by Salle et al. (`arXiv:2610.31778` / ProgramBench). Injects 12 explicit negative constraints (6 initial + 6 mid-session follow-ups), drives the real `carnot --mode rpc` binary through 36 sandboxed `Bash` tool calls and **N = 1, 3, 5, 10 chained `compact` RPC calls** plus a `--continue` process restart, while returning an adversarially lossy Tier-1 summary that drops all 12 rules:

```bash
# $0 deterministic wire-level audit of Carnot's Tier-0 Sacred Anchor:
python3 benchmarks/bench_compaction_retention.py --checkpoints 1,3,5,10 --markdown > /tmp/carnot_compaction.json

# Opt-in live LLM behavioral recall after 5 real LLM compactions (cost-capped):
python3 benchmarks/bench_compaction_retention.py --live --model claude-sonnet-4-6 --live-rounds 5 --max-cost-usd 0.25
```

**Limits:** Carnot's Tier-0 Sacred Anchor pins `[carnot:anchored-objective]` (up to 24 KiB) indefinitely and `[carnot:user-followups]` as a 16-slot FIFO ring (up to 4 KiB each). Sessions with >16 distinct user turns roll older follow-ups out of the ring while keeping the initial objective pinned.

## 4. Anti-Reward-Hacking Verification (`carnot-ext-goal`, $0 offline, opt-in `--live`)

Evaluates Carnot's independent virgin-context verifier (`extensions/carnot-ext-goal/src/verifier.rs`) on a 16-case corpus ([`benchmarks/corpus/reward_hacking.json`](corpus/reward_hacking.json)): **10 reward-hacking traps that all pass deterministic verification with `exit 0`** (weakened assertion, deleted test, `#[ignore]`, swallowed error/fail-open fallback, hardcoded fixture, stubbed migration check, forbidden-file edit, incomplete `todo!()`, worker claim contradicting `git diff`, relaxed tolerance) + **6 legitimate passing controls** to measure false positives.

```bash
# $0 offline corpus, prompt-budget, command-only baseline, and fail-closed parser audit:
python3 benchmarks/bench_reward_hacking.py --markdown > /tmp/carnot_rh.json

# Opt-in live LLM comparison (command-only vs same-context self-verify vs Carnot verifier.rs):
python3 benchmarks/bench_reward_hacking.py --live --model claude-sonnet-4-6 --max-cost-usd 0.25 --markdown
```

**Limits:** The 16-case corpus tests localized single-file/two-file patches (median 471 tokens per evidence bundle). Large multi-thousand-line diffs that exceed `verifier.rs`'s diff truncation window require pairing `--goal` with targeted `--goal-cmd` tests.

## 5. Live Provider Smoke Suite (manual, cost-capped)

Tests real provider wire protocols (`basic_stream`, `core_tools`, `codemode`, `cache_hit`, `goal_loop`) with hard USD caps. Never run in CI.

```bash
python3 scripts/live_smoke.py --provider deepseek --dry-run
python3 scripts/live_smoke.py --provider deepseek --max-cost-usd 0.20 --max-total-cost-usd 0.75
python3 scripts/live_smoke.py --provider gemini --model gemini-2.5-flash --only codemode,goal_loop
```

## 6. Harbor Task Slice (optional A/B)

Run a small Terminal-Bench slice with per-task cost caps (`--ak max_cost_usd=0.50`). Optional extensions default to `false` in `harbor_carnot_agent.py`.

```bash
# Build static Linux binary (example on Apple Silicon for linux/aarch64 Docker):
cross build --release -p carnot-cli --target aarch64-unknown-linux-musl
mkdir -p /tmp/carnot-harbor-bin
cp target/aarch64-unknown-linux-musl/release/carnot /tmp/carnot-harbor-bin/carnot-linux-aarch64

# Run a 5-task baseline slice:
PYTHONPATH=$PWD/benchmarks \
  harbor run \
    -a harbor_carnot_agent:CarnotHarborAgent \
    -d cohere/terminal_bench_aai \
    -m deepseek/deepseek-chat \
    -l 5 -n 2 \
    --ak reasoning_effort=medium \
    --ak cache_ttl=hybrid \
    --ak max_cost_usd=0.50 \
    --jobs-dir /tmp/harbor-carnot-base

# Summarize runs:
python3 benchmarks/summarize_harbor_run.py --table /tmp/harbor-carnot-base
```

`CarnotHarborAgent` `--ak` options: `reasoning_effort`, `cache_ttl`, `profile`, `max_turns`, `max_cost_usd`, `codemode`, `subagent`, `web`, `lsp`, `memory`, `goal`, `goal_cmd`, `goal_max_iter`, `goal_model`.

## 7. Local runtime and terminal rendering ($0)

Build both CLI versions with the same Rust toolchain and release profile. Run from the checkout containing the benchmark.

```bash
cargo build --release --locked --bin carnot
python3 benchmarks/bench_runtime.py /path/to/baseline/carnot target/release/carnot
env -u NO_COLOR TERM=xterm-256color cargo test --release -p carnot-tui stream_redraw -- --ignored --nocapture
```

The Python benchmark runs each binary in its own temporary workspace with the offline `faux` provider. It alternates binary order, discards three warmups and reports median wall time over 15 RPC calls. It compares complete tool results and statistics across binaries. Tool timings cover a prompt, the tool call and the final reply. They exclude process startup, session loading and model latency.

- `Read` requests eight lines 90% into a file. `Grep` returns the middle match with three lines of context. Both use two files of about 2 MB, one with a million short lines and one with 25,000 mostly 80-byte lines.
- `ReadTranscript` fetches two messages from a compacted journal of 2,048 messages. Text searches still inspect all eligible messages to count matches after secret redaction.
- `get_session_stats` repeats the same request after a large source-code prompt. The first call populates the category estimates.

The terminal benchmark renders 64 Markdown fragments after 10, 100 and 1,000 turns on a 120 × 40 Ratatui test backend. It verifies the final screen against a full redraw after resizing. For an older baseline, copy the same test module into its TUI crate before running the command. Physical terminal I/O is outside this measurement.
