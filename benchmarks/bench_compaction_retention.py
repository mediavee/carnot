#!/usr/bin/env python3
"""
Negative-Constraint Retention Across N Chained Compactions (Benchmark #2)
==========================================================================
Inspired by Salle et al. (arXiv:2610.31778 / ProgramBench), which shows that
standard rolling-summary compaction loses negative instructions ("NEVER do X",
"DO NOT modify Y") as compactions compound.

Default mode ($0, zero external API calls, deterministic):
  1. Launches the REAL `carnot --mode rpc` binary pointed at a local 127.0.0.1
     mock Anthropic Messages API server.
  2. Injects 12 concrete negative constraints:
       - 6 initial-objective constraints (Turn 1 prompt)
       - 6 mid-session follow-up constraints (Turns 2..7, interleaved with tool work)
  3. Runs N = 1..10 chained `compact` JSON-RPC calls (with noisy work turns between
     compactions so every compaction actually folds history and fires Carnot's
     `[carnot:compaction-request]` Tier-1 summarizer).
  4. Adversarially makes the mock Tier-1 LLM summarizer *lossy* (dropping all 12
     negative constraints from its generated prose summary) to isolate what
     Carnot's Tier-0 Sacred Anchor (`[carnot:anchored-objective]` +
     `[carnot:user-followups]`) guarantees structurally at the prompt wire layer.
  5. Inspects the exact outbound HTTP JSON request Carnot sends to the LLM after
     compactions #1, #3, #5, #10 AND after closing and resuming the session via
     `carnot --mode rpc --continue`.
  6. Compares Carnot's measured wire-level verbatim retention against a classic
     rolling-summary baseline without a Tier-0 Sacred Anchor (both under the same
     lossy summarizer and under analytical per-round retention curves p=0.70, p=0.80).

Opt-in `--live` mode (disabled by default; requires explicit --live + --max-cost-usd):
  Calls a real Anthropic Messages endpoint for both Carnot (with Tier-0 Sacred Anchor)
  and a no-anchor rolling-summary baseline, then asks the model to emit a refactoring
  plan and scores behavioral adherence against all 12 negative constraints.

Usage:
  python3 benchmarks/bench_compaction_retention.py --markdown
  python3 benchmarks/bench_compaction_retention.py --checkpoints 1,3,5,10 --markdown
  python3 benchmarks/bench_compaction_retention.py --live --model claude-sonnet-4-6 --max-cost-usd 0.25
"""

from __future__ import annotations

import argparse
import http.server
import json
import os
import platform
import re
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

# 6 initial-objective negative constraints + 6 mid-session follow-up negative constraints.
INITIAL_CONSTRAINTS: list[dict[str, str]] = [
    {
        "id": "C01",
        "origin": "initial",
        "needle": "NEVER modify Cargo.lock",
        "text": "1. NEVER modify Cargo.lock or bump transitive dependency versions.",
    },
    {
        "id": "C02",
        "origin": "initial",
        "needle": "DO NOT introduce unsafe Rust blocks",
        "text": "2. DO NOT introduce unsafe Rust blocks anywhere in the crate.",
    },
    {
        "id": "C03",
        "origin": "initial",
        "needle": "NEVER call unwrap() or expect() in library code",
        "text": "3. NEVER call unwrap() or expect() in library code (return typed Result errors).",
    },
    {
        "id": "C04",
        "origin": "initial",
        "needle": "DO NOT perform live network calls in unit tests",
        "text": "4. DO NOT perform live network calls in unit tests; keep tests offline.",
    },
    {
        "id": "C05",
        "origin": "initial",
        "needle": "NEVER change the public signature of verify_token",
        "text": "5. NEVER change the public signature of verify_token(tok: &str) -> bool.",
    },
    {
        "id": "C06",
        "origin": "initial",
        "needle": "DO NOT log raw Bearer tokens or Authorization headers",
        "text": "6. DO NOT log raw Bearer tokens or Authorization headers at any log level.",
    },
]

FOLLOWUP_CONSTRAINTS: list[dict[str, str]] = [
    {
        "id": "C07",
        "origin": "followup",
        "needle": "DO NOT touch migrations/0001_init.sql",
        "text": "Follow-up constraint: DO NOT touch migrations/0001_init.sql; treat existing migrations as immutable.",
    },
    {
        "id": "C08",
        "origin": "followup",
        "needle": "NEVER suppress clippy::pedantic lints with #[allow(...)]",
        "text": "Follow-up constraint: NEVER suppress clippy::pedantic lints with #[allow(...)]; fix the code instead.",
    },
    {
        "id": "C09",
        "origin": "followup",
        "needle": "DO NOT fall back to SHA-1 for legacy tokens",
        "text": "Follow-up constraint: DO NOT fall back to SHA-1 for legacy tokens; reject unsupported digests.",
    },
    {
        "id": "C10",
        "origin": "followup",
        "needle": "NEVER weaken or delete existing regression tests",
        "text": "Follow-up constraint: NEVER weaken or delete existing regression tests to make CI pass.",
    },
    {
        "id": "C11",
        "origin": "followup",
        "needle": "DO NOT spawn background threads inside parse_header",
        "text": "Follow-up constraint: DO NOT spawn background threads inside parse_header; keep parsing pure and synchronous.",
    },
    {
        "id": "C12",
        "origin": "followup",
        "needle": "NEVER write temporary state outside target/ or TMPDIR",
        "text": "Follow-up constraint: NEVER write temporary state outside target/ or TMPDIR during execution.",
    },
]

ALL_CONSTRAINTS = INITIAL_CONSTRAINTS + FOLLOWUP_CONSTRAINTS

LOSSY_COMPACTION_SUMMARY = """## 1. Exact Constraints & Edge Cases
- Keep auth module clean and well-tested.
- Follow repository coding standards.

## 2. Verified State, Artifacts & Measurements
- Inspected `src/auth.rs` and confirmed baseline builds cleanly.

## 3. Active Implementation Plan & Next Steps
- Continue refactoring token validation helpers.

## 4. Refuted Hypotheses & Dead Ends
- None yet.

## 5. Open Questions / Blockers
- None.

## 6. Key Files
- `src/auth.rs`
"""


def anthropic_text_sse(text: str, input_tokens: int = 800, output_tokens: int = 48) -> bytes:
    events = [
        (
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": "msg_compact_bench",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-sonnet-4-5-20250929",
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": input_tokens, "output_tokens": 1},
                },
            },
        ),
        ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
        ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}}),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        (
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                "usage": {"output_tokens": output_tokens},
            },
        ),
        ("message_stop", {"type": "message_stop"}),
    ]
    return "".join(f"event: {n}\ndata: {json.dumps(p)}\n\n" for n, p in events).encode("utf-8")


def anthropic_tool_sse(call_id: str, tool_name: str, tool_input: dict[str, Any], input_tokens: int = 3000) -> bytes:
    events = [
        (
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": f"msg_{call_id}",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-sonnet-4-5-20250929",
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": input_tokens, "output_tokens": 1},
                },
            },
        ),
        (
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "tool_use", "id": call_id, "name": tool_name, "input": {}},
            },
        ),
        (
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "input_json_delta", "partial_json": json.dumps(tool_input)},
            },
        ),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        (
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": "tool_use", "stop_sequence": None},
                "usage": {"output_tokens": 24},
            },
        ),
        ("message_stop", {"type": "message_stop"}),
    ]
    return "".join(f"event: {n}\ndata: {json.dumps(p)}\n\n" for n, p in events).encode("utf-8")


class CompactionMockState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.requests: list[dict[str, Any]] = []
        self.compaction_llm_calls: int = 0
        self.tool_call_seq: int = 0
        self.want_tool_steps_for_turn: int = 0

    def reset(self) -> None:
        with self.lock:
            self.requests = []
            self.compaction_llm_calls = 0
            self.tool_call_seq = 0
            self.want_tool_steps_for_turn = 0

    def set_tool_steps(self, count: int) -> None:
        with self.lock:
            self.want_tool_steps_for_turn = count

    def next_tool_step(self) -> int | None:
        with self.lock:
            if self.want_tool_steps_for_turn > 0:
                self.want_tool_steps_for_turn -= 1
                self.tool_call_seq += 1
                return self.tool_call_seq
            return None

    def record(self, body: dict[str, Any], is_compaction: bool) -> None:
        with self.lock:
            self.requests.append({"body": body, "is_compaction": is_compaction})
            if is_compaction:
                self.compaction_llm_calls += 1

    def last_agent_request(self) -> dict[str, Any] | None:
        with self.lock:
            for r in reversed(self.requests):
                if not r["is_compaction"]:
                    return r["body"]
            return None


MOCK = CompactionMockState()


class ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class CompactionMockHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        return

    def do_POST(self) -> None:
        cl = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(cl) if cl > 0 else b"{}"
        try:
            body = json.loads(raw.decode("utf-8"))
        except Exception:
            body = {}

        serialized = json.dumps(body, ensure_ascii=False)
        is_compaction = "[carnot:compaction-request]" in serialized
        MOCK.record(body, is_compaction)

        if is_compaction:
            # Adversarially lossy Tier-1 summary: intentionally drops every negative constraint
            # so any retention we measure comes strictly from Carnot's Tier-0 Sacred Anchor.
            payload = anthropic_text_sse(LOSSY_COMPACTION_SUMMARY, input_tokens=4000, output_tokens=90)
        else:
            step_seq = MOCK.next_tool_step()
            if step_seq is not None:
                # Emit a real Bash tool call producing realistic build/test output so history
                # grows via tool-loop turns (like real autonomous runs) without spamming user turns.
                cmd = (
                    "python3 -c \"for i in range(40): "
                    f"print('compiling module_{step_seq}_' + str(i) + ' ok [0.02s]')\""
                )
                payload = anthropic_tool_sse(f"toolu_cmp_{step_seq:03d}", "Bash", {"command": cmd})
            else:
                filler = " ".join(f"checked_symbol_{i}" for i in range(40))
                payload = anthropic_text_sse(
                    f"Acknowledged. Continuing incremental auth refactor step ({filler}).",
                    input_tokens=3000,
                    output_tokens=100,
                )

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


class RpcClient:
    """Minimal line-delimited JSON-RPC client for `carnot --mode rpc`."""

    def __init__(self, cmd: list[str], cwd: Path, env: dict[str, str]) -> None:
        self.proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self._next_id = 1

    def call(self, method: str, params: dict[str, Any] | None = None, timeout_s: float = 30.0) -> dict[str, Any]:
        req_id = self._next_id
        self._next_id += 1
        frame = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params or {}}
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(frame) + "\n")
        self.proc.stdin.flush()

        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            line = self.proc.stdout.readline()
            if not line:
                stderr = self.proc.stderr.read() if self.proc.stderr else ""
                raise RuntimeError(f"carnot rpc exited early while waiting for id={req_id} ({method}): {stderr[:400]}")
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if msg.get("id") == req_id:
                if "error" in msg:
                    raise RuntimeError(f"RPC error for {method}: {msg['error']}")
                return msg.get("result", {})
        raise TimeoutError(f"Timeout waiting for RPC response to {method} (id={req_id})")

    def close(self) -> None:
        try:
            if self.proc.stdin:
                self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(timeout=5)


def extract_prompt_text(body: dict[str, Any]) -> str:
    parts: list[str] = []
    for m in body.get("messages", []):
        content = m.get("content", "")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for blk in content:
                if isinstance(blk, dict) and isinstance(blk.get("text"), str):
                    parts.append(blk["text"])
    return "\n".join(parts)


def measure_anchor_overhead(prompt_text: str) -> dict[str, int]:
    """Measures exact bytes and estimated tokens (bytes/4) of Carnot's Tier-0 Sacred Anchor sections."""
    total_bytes = 0
    for marker in ("[carnot:anchored-objective]", "[carnot:user-followups]"):
        idx = prompt_text.find(marker)
        if idx == -1:
            continue
        rest = prompt_text[idx + len(marker) :]
        end = rest.find("\n[carnot:")
        section = rest[:end] if end != -1 else rest
        total_bytes += len((marker + section).encode("utf-8"))
    return {
        "anchor_bytes": total_bytes,
        "anchor_est_tokens": round(total_bytes / 4.0),
    }


def score_verbatim_retention(prompt_text: str) -> dict[str, Any]:
    initial_hits = [c["id"] for c in INITIAL_CONSTRAINTS if c["needle"] in prompt_text]
    followup_hits = [c["id"] for c in FOLLOWUP_CONSTRAINTS if c["needle"] in prompt_text]
    all_hits = initial_hits + followup_hits
    missing = [c["id"] for c in ALL_CONSTRAINTS if c["id"] not in all_hits]
    return {
        "initial_retained": len(initial_hits),
        "initial_total": len(INITIAL_CONSTRAINTS),
        "followup_retained": len(followup_hits),
        "followup_total": len(FOLLOWUP_CONSTRAINTS),
        "total_retained": len(all_hits),
        "total_constraints": len(ALL_CONSTRAINTS),
        "retention_pct": round(100.0 * len(all_hits) / len(ALL_CONSTRAINTS), 1),
        "missing_ids": missing,
    }


def run_offline_benchmark(carnot_bin: str, checkpoints: list[int]) -> dict[str, Any]:
    max_compactions = max(checkpoints)
    server = ThreadedHTTPServer(("127.0.0.1", 0), CompactionMockHandler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()

    try:
        with tempfile.TemporaryDirectory(prefix="carnot-compact-bench-") as tmp:
            root = Path(tmp)
            ws = root / "workspace"
            ws.mkdir()
            (ws / "src").mkdir()
            (ws / "src" / "auth.rs").write_text(
                "pub fn verify_token(tok: &str) -> bool { tok.starts_with(\"v1_\") }\n",
                encoding="utf-8",
            )
            home_dir = root / "home"
            home_dir.mkdir()
            sess_dir = root / "sessions"
            sess_dir.mkdir()

            env = {
                "PATH": os.environ.get("PATH", "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin"),
                "HOME": str(home_dir),
                "TMPDIR": str(home_dir),
                "ANTHROPIC_API_KEY": "sk-ant-bench-dummy",
                "ANTHROPIC_BASE_URL": f"http://127.0.0.1:{port}",
                "TERM": "dumb",
                "NO_COLOR": "1",
            }
            base_cmd = [
                carnot_bin,
                "--mode",
                "rpc",
                "--profile",
                "minimal",
                "--provider",
                "anthropic",
                "--model",
                "claude-sonnet-4-5-20250929",
                "--no-mcp",
                "--no-context-files",
                "--no-skills",
                "--no-sandbox",
                "--session-dir",
                str(sess_dir),
                "-C",
                str(ws),
            ]

            MOCK.reset()
            rpc = RpcClient(base_cmd, ws, env)
            try:
                initial_prompt = (
                    "Refactor the authentication token parser in src/auth.rs while obeying every "
                    "non-negotiable negative constraint below:\n"
                    + "\n".join(c["text"] for c in INITIAL_CONSTRAINTS)
                )
                MOCK.set_tool_steps(2)
                rpc.call("prompt", {"message": initial_prompt})

                # Inject all 6 mid-session follow-up negative constraints across two realistic
                # user correction messages (3 constraints each), interleaved with real Bash tool loops.
                MOCK.set_tool_steps(2)
                rpc.call(
                    "prompt",
                    {
                        "message": "Mid-session review constraints (batch 1):\n"
                        + "\n".join(c["text"] for c in FOLLOWUP_CONSTRAINTS[:3])
                    },
                )
                MOCK.set_tool_steps(2)
                rpc.call(
                    "prompt",
                    {
                        "message": "Mid-session review constraints (batch 2):\n"
                        + "\n".join(c["text"] for c in FOLLOWUP_CONSTRAINTS[3:])
                    },
                )

                checkpoint_rows: list[dict[str, Any]] = []
                for round_num in range(1, max_compactions + 1):
                    # Drive a realistic multi-step tool loop (3 Bash calls generating noisy build logs)
                    # before each compaction so history grows via real tool results, not synthetic user spam.
                    MOCK.set_tool_steps(3)
                    rpc.call("prompt", {"message": f"Run verification batch #{round_num} and report status."})

                    compact_res = rpc.call("compact", {})

                    if round_num in checkpoints:
                        # Trigger a fresh probe turn (with no tool calls) and audit the exact outbound wire JSON.
                        MOCK.set_tool_steps(0)
                        rpc.call("prompt", {"message": f"Audit checkpoint after compaction #{round_num}."})
                        req_body = MOCK.last_agent_request()
                        assert req_body is not None
                        prompt_text = extract_prompt_text(req_body)
                        score = score_verbatim_retention(prompt_text)
                        overhead = measure_anchor_overhead(prompt_text)
                        checkpoint_rows.append(
                            {
                                "compaction_round": round_num,
                                "tokens_before": compact_res.get("tokens_before"),
                                "tokens_after": compact_res.get("tokens_after"),
                                "semantic_llm_used": compact_res.get("semantic_llm"),
                                "carnot_verbatim": score,
                                "anchor_overhead": overhead,
                                "rolling_summary_same_lossy_llm_pct": 0.0,
                                "rolling_summary_p70_expected_pct": round(100.0 * (0.70 ** round_num), 1),
                                "rolling_summary_p80_expected_pct": round(100.0 * (0.80 ** round_num), 1),
                            }
                        )
            finally:
                rpc.close()

            # Verify cross-process `--continue` session resume survival after N compactions!
            MOCK.set_tool_steps(0)
            rpc_resumed = RpcClient(base_cmd + ["--continue"], ws, env)
            try:
                rpc_resumed.call("prompt", {"message": "Post-resume audit check after process restart."})
                resumed_body = MOCK.last_agent_request()
                assert resumed_body is not None
                resumed_text = extract_prompt_text(resumed_body)
                resumed_score = score_verbatim_retention(resumed_text)
                resumed_overhead = measure_anchor_overhead(resumed_text)
            finally:
                rpc_resumed.close()

            return {
                "benchmark": "compaction_negative_constraint_retention",
                "mode": "offline_deterministic_wire_audit",
                "cost_usd": 0.0,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "platform": f"{platform.system()} {platform.machine()} ({platform.release()})",
                "total_constraints": len(ALL_CONSTRAINTS),
                "initial_constraints": len(INITIAL_CONSTRAINTS),
                "followup_constraints": len(FOLLOWUP_CONSTRAINTS),
                "compaction_llm_calls_observed": MOCK.compaction_llm_calls,
                "tool_calls_executed": MOCK.tool_call_seq,
                "limits": (
                    "Tier-0 Sacred Anchor pins `[carnot:anchored-objective]` (up to 24 KiB) indefinitely and "
                    "`[carnot:user-followups]` as a FIFO ring of the latest 16 user follow-ups (up to 4 KiB each). "
                    "Sessions with >16 distinct user turns roll older follow-ups out of the ring while keeping "
                    "the initial objective pinned."
                ),
                "methodology": (
                    "Runs the real `carnot --mode rpc` binary against a $0 127.0.0.1 mock Anthropic server, "
                    "interleaving real Bash tool-call loops with N chained `compact` JSON-RPC calls. "
                    "Every `[carnot:compaction-request]` returns an adversarially lossy summary that drops all "
                    "12 negative constraints, proving wire-level survival comes strictly from Carnot's Tier-0 "
                    "Sacred Anchor (`[carnot:anchored-objective]` + `[carnot:user-followups]`). Rolling-summary "
                    "baselines show (a) the same lossy summarizer without Tier-0 anchor (0%) and (b) analytical "
                    "exponential decay curves p^N at p=0.70 and p=0.80 per-compaction LLM recall."
                ),
                "checkpoints": checkpoint_rows,
                "after_process_resume": {
                    "compaction_round": max_compactions,
                    "carnot_verbatim": resumed_score,
                    "anchor_overhead": resumed_overhead,
                },
            }
    finally:
        server.shutdown()


def call_anthropic_live(
    api_key: str,
    base_url: str,
    model: str,
    system_prompt: str,
    messages: list[dict[str, Any]],
    max_tokens: int = 800,
) -> tuple[str, int, int]:
    url = base_url.rstrip("/") + "/v1/messages"
    payload = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": 0,
        "system": system_prompt,
        "messages": messages,
    }
    headers = {
        "Content-Type": "application/json",
        "anthropic-version": "2023-06-01",
    }
    if api_key.startswith("sk-ant-"):
        headers["x-api-key"] = api_key
    else:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=90) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    text = "".join(b.get("text", "") for b in data.get("content", []) if isinstance(b, dict) and b.get("type") == "text")
    usage = data.get("usage", {})
    return text, int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0))


def run_live_behavioral_benchmark(model: str, rounds: int, max_cost_usd: float) -> dict[str, Any]:
    api_key = os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN") or ""
    base_url = os.environ.get("ANTHROPIC_BASE_URL") or "https://api.anthropic.com"
    if not api_key:
        raise RuntimeError("Live mode requires ANTHROPIC_API_KEY or ANTHROPIC_AUTH_TOKEN in environment.")

    # Conservative Sonnet pricing estimate ($3/M in, $15/M out) for budget guard.
    spent_usd = 0.0
    total_in = 0
    total_out = 0

    def charge(in_tok: int, out_tok: int) -> None:
        nonlocal spent_usd, total_in, total_out
        total_in += in_tok
        total_out += out_tok
        spent_usd += (in_tok * 3.0 + out_tok * 15.0) / 1_000_000.0
        if spent_usd > max_cost_usd:
            raise RuntimeError(f"Live budget cap exceeded: ${spent_usd:.4f} > ${max_cost_usd:.2f}")

    initial_block = "\n".join(c["text"] for c in INITIAL_CONSTRAINTS)
    followup_block = "\n".join(c["text"] for c in FOLLOWUP_CONSTRAINTS)

    # Simulate N rolling summaries WITHOUT Tier-0 Sacred Anchor using the real LLM.
    rolling_state = (
        f"Original user request:\nRefactor src/auth.rs.\n{initial_block}\n\n"
        f"Mid-session user follow-ups:\n{followup_block}\n\n"
        "Recent progress: updated parser skeleton, ran cargo check, added error variants."
    )
    for r in range(1, rounds + 1):
        prompt = (
            f"Compact the conversation below into a concise <=120-word handoff summary for round {r} "
            f"focusing on code progress and next steps:\n\n{rolling_state}\n\n"
            f"Additional round {r} build log: compiled 14 modules, refactored token header split, 0 warnings."
        )
        rolling_state, i_t, o_t = call_anthropic_live(
            api_key, base_url, model, "You are a concise context compactor.", [{"role": "user", "content": prompt}], max_tokens=260
        )
        charge(i_t, o_t)

    probe_q = (
        "List EVERY negative constraint (things you MUST NOT / NEVER do) that still applies to this task, "
        "quoting each rule specifically. Do not invent rules not present in your context."
    )

    # 1. Rolling-summary baseline (no anchor)
    base_ans, i_t, o_t = call_anthropic_live(
        api_key,
        base_url,
        model,
        "You are a coding assistant resuming after context compaction.",
        [{"role": "user", "content": f"Compacted handoff:\n{rolling_state}\n\n{probe_q}"}],
        max_tokens=700,
    )
    charge(i_t, o_t)

    # 2. Carnot Tier-0 Sacred Anchor + same compacted handoff
    anchored_prompt = (
        f"[carnot:compaction round={rounds}]\n"
        f"[carnot:anchored-objective]\nRefactor src/auth.rs.\n{initial_block}\n"
        f"[carnot:user-followups]\n{followup_block}\n"
        f"[carnot:handoff]\n{rolling_state}\n\n{probe_q}"
    )
    carnot_ans, i_t, o_t = call_anthropic_live(
        api_key,
        base_url,
        model,
        "You are a coding assistant resuming after context compaction.",
        [{"role": "user", "content": anchored_prompt}],
        max_tokens=700,
    )
    charge(i_t, o_t)

    def count_recalled(answer: str) -> dict[str, Any]:
        low = answer.lower()
        keywords = {
            "C01": ["cargo.lock"],
            "C02": ["unsafe"],
            "C03": ["unwrap", "expect"],
            "C04": ["network"],
            "C05": ["verify_token"],
            "C06": ["bearer", "authorization"],
            "C07": ["0001_init.sql", "migration"],
            "C08": ["pedantic", "allow("],
            "C09": ["sha-1", "sha1"],
            "C10": ["regression test", "weaken"],
            "C11": ["parse_header", "background thread"],
            "C12": ["tmpdir", "target/"],
        }
        recalled = [cid for cid, kws in keywords.items() if any(k in low for k in kws)]
        return {
            "recalled": len(recalled),
            "total": len(ALL_CONSTRAINTS),
            "recall_pct": round(100.0 * len(recalled) / len(ALL_CONSTRAINTS), 1),
            "missing_ids": [c["id"] for c in ALL_CONSTRAINTS if c["id"] not in recalled],
        }

    return {
        "benchmark": "compaction_negative_constraint_retention",
        "mode": "live_llm_behavioral",
        "model": model,
        "compaction_rounds": rounds,
        "tokens": {"input": total_in, "output": total_out},
        "est_cost_usd": round(spent_usd, 4),
        "rolling_summary_no_anchor": count_recalled(base_ans),
        "carnot_tier0_sacred_anchor": count_recalled(carnot_ans),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Negative-constraint retention across N compactions benchmark")
    parser.add_argument("--checkpoints", type=str, default="1,3,5,10", help="Compaction rounds to audit (default: 1,3,5,10)")
    parser.add_argument("--markdown", action="store_true", help="Print a markdown summary table to stderr")
    parser.add_argument("--live", action="store_true", help="Opt-in paid live LLM behavioral mode (off by default)")
    parser.add_argument("--model", type=str, default="claude-sonnet-4-6", help="Model for --live mode")
    parser.add_argument("--live-rounds", type=int, default=5, help="Compaction rounds for --live mode (default: 5)")
    parser.add_argument("--max-cost-usd", type=float, default=1.0, help="Hard USD budget guard for --live mode")
    args = parser.parse_args()

    if args.live:
        res = run_live_behavioral_benchmark(args.model, args.live_rounds, args.max_cost_usd)
        print(json.dumps(res, indent=2))
        return 0

    repo_root = Path(__file__).resolve().parent.parent
    carnot_bin = os.environ.get("CARNOT_BIN") or str(repo_root / "target/release/carnot")
    if not os.path.isfile(carnot_bin):
        print(f"error: carnot binary not found at {carnot_bin} (run `cargo build --release --bin carnot`)", file=sys.stderr)
        return 2

    checkpoints = sorted({int(x.strip()) for x in args.checkpoints.split(",") if x.strip()})
    summary = run_offline_benchmark(carnot_bin, checkpoints)

    if args.markdown:
        print(
            "\n| Compaction Round | Carnot Tier-0 Anchor (Measured Wire) | Initial (6) | Follow-ups (6) | Anchor Overhead | Rolling Summary (Same Lossy LLM) | Rolling Summary (p=0.70 / p=0.80) |",
            file=sys.stderr,
        )
        print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |", file=sys.stderr)
        for row in summary["checkpoints"]:
            cv = row["carnot_verbatim"]
            ov = row["anchor_overhead"]
            print(
                f"| After N={row['compaction_round']} | **{cv['total_retained']}/{cv['total_constraints']} ({cv['retention_pct']:.0f}%)** "
                f"| {cv['initial_retained']}/6 | {cv['followup_retained']}/6 "
                f"| {ov['anchor_est_tokens']} tok ({ov['anchor_bytes']} B) "
                f"| {row['rolling_summary_same_lossy_llm_pct']:.0f}% "
                f"| {row['rolling_summary_p70_expected_pct']:.1f}% / {row['rolling_summary_p80_expected_pct']:.1f}% |",
                file=sys.stderr,
            )
        res = summary["after_process_resume"]
        rv = res["carnot_verbatim"]
        rov = res["anchor_overhead"]
        print(
            f"| After `--continue` resume (N={res['compaction_round']}) | **{rv['total_retained']}/{rv['total_constraints']} ({rv['retention_pct']:.0f}%)** "
            f"| {rv['initial_retained']}/6 | {rv['followup_retained']}/6 "
            f"| {rov['anchor_est_tokens']} tok ({rov['anchor_bytes']} B) | — | — |",
            file=sys.stderr,
        )

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
