#!/usr/bin/env python3
"""
Multi-Worktree x Multi-Turn Fleet Cost & Prompt-Cache Benchmark ($0, local mock API).

Measures what matters when running N parallel coding-agent workers across git worktrees:
  1. Cross-worktree static prefix cache sharing (system prompt + tool schemas byte-identical
     across different worktree directories & timestamps -> 1 cold write + (N-1) warm reads,
     vs N cold writes when CWD/date/dynamic metadata leaks into the static prefix).
  2. Multi-turn context discipline under noisy tool output (14 KB build/test log with a buried
     error line -> Carnot's BLAKE3 CAS spill vs raw log stuffing across Turns 2..M).
  3. Exact token & USD cost across N measured worktrees x M turns, plus exact projection to a
     50-worktree parallel fleet under published Anthropic Sonnet pricing.

All harnesses run as real local binaries against an isolated HOME and a deterministic local
HTTP/1.1 mock API server on 127.0.0.1 ($0 API spend, 100% reproducible).

Usage:
  cargo build --release --bin carnot
  python3 benchmarks/bench_fleet_cache.py --worktrees 5 --fleet-scale 50
"""

from __future__ import annotations

import argparse
import http.server
import json
import os
import platform
import shutil
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any


# Published Anthropic pricing tiers ($ / MTok)
PRICING_TIERS = {
    "sonnet_4_5": {
        "label": "Claude Sonnet 4.5 ($3/$15, 0.10x cache read, 1.25x 5m write)",
        "input_per_mtok": 3.0,
        "output_per_mtok": 15.0,
        "cache_read_mult": 0.10,
        "cache_write_mult": 1.25,
    },
    "sonnet_5_5": {
        "label": "Claude Sonnet 5.5 ($2/$10, 0.05x cache read, 1.25x 5m write)",
        "input_per_mtok": 2.0,
        "output_per_mtok": 10.0,
        "cache_read_mult": 0.05,
        "cache_write_mult": 1.25,
    },
    "gpt_5_4": {
        "label": "GPT-5.4 ($2.50/$10, 0.10x cache read, 1.0x write)",
        "input_per_mtok": 2.5,
        "output_per_mtok": 10.0,
        "cache_read_mult": 0.10,
        "cache_write_mult": 1.0,
    },
}


NOISY_CMD = (
    "python3 -c \""
    "print('compiling crate workspace v0.1.0'); "
    "[print(f'test module_{i:03d}::case_{i:03d} ... ok ({i}ms) ' + 'x'*40) for i in range(1, 95)]; "
    "print('ERROR: assertion failed at src/auth.rs:42 expected token_valid=true'); "
    "[print(f'test module_{i:03d}::case_{i:03d} ... ok ({i}ms) ' + 'y'*40) for i in range(95, 190)]"
    "\""
)
SIGNAL_NEEDLE = "ERROR: assertion failed at src/auth.rs:42"


class FleetMockState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.reset()

    def reset(self, harness_id: str = "carnot", extra_turns: int = 3) -> None:
        with self.lock:
            self.harness_id = harness_id
            self.extra_turns = extra_turns
            self.main_turn = 0
            self.requests: list[dict[str, Any]] = []

    def next_main_turn(self, path: str, body_bytes: bytes) -> tuple[bool, int]:
        with self.lock:
            try:
                parsed = json.loads(body_bytes.decode("utf-8", errors="replace"))
            except Exception:
                parsed = {}
            path_l = path.lower()
            is_main = (
                "count_tokens" not in path_l
                and (
                    "/responses" in path_l
                    or "/chat/completions" in path_l
                    or (
                        "/messages" in path_l
                        and isinstance(parsed.get("tools"), list)
                        and len(parsed.get("tools", [])) > 0
                    )
                )
            )
            turn_num = 0
            if is_main:
                self.main_turn += 1
                turn_num = self.main_turn
            self.requests.append(
                {
                    "path": path,
                    "body_len": len(body_bytes),
                    "body": parsed,
                    "is_main": is_main,
                    "turn_num": turn_num,
                }
            )
            return is_main, turn_num


MOCK = FleetMockState()


def anthropic_text_sse(text: str) -> bytes:
    events = [
        (
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": "msg_fleet_txt",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-sonnet-4-5-20250929",
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": 100, "output_tokens": 1},
                },
            },
        ),
        (
            "content_block_start",
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        ),
        (
            "content_block_delta",
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}},
        ),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        (
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                "usage": {"output_tokens": 16},
            },
        ),
        ("message_stop", {"type": "message_stop"}),
    ]
    return "".join(f"event: {n}\ndata: {json.dumps(p)}\n\n" for n, p in events).encode("utf-8")


def anthropic_tool_sse(call_id: str, tool_name: str, tool_input: dict[str, Any]) -> bytes:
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
                    "usage": {"input_tokens": 100, "output_tokens": 1},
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


def openai_responses_text_sse(text: str) -> bytes:
    resp_obj = {
        "id": "resp_fleet_txt",
        "object": "response",
        "status": "completed",
        "model": "gpt-5.4",
        "output": [
            {
                "id": "msg_01",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
        ],
        "usage": {
            "input_tokens": 100,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": 16,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 116,
        },
    }
    events = [
        ("response.created", {"type": "response.created", "response": {"id": "resp_fleet_txt", "status": "in_progress"}}),
        (
            "response.output_item.added",
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {"id": "msg_01", "type": "message", "role": "assistant", "status": "in_progress", "content": []},
            },
        ),
        (
            "response.output_text.delta",
            {"type": "response.output_text.delta", "item_id": "msg_01", "output_index": 0, "content_index": 0, "delta": text},
        ),
        ("response.output_item.done", {"type": "response.output_item.done", "output_index": 0, "item": resp_obj["output"][0]}),
        ("response.completed", {"type": "response.completed", "response": resp_obj}),
    ]
    return "".join(f"event: {n}\ndata: {json.dumps(p)}\n\n" for n, p in events).encode("utf-8")


def openai_responses_tool_sse(call_id: str, tool_name: str, args: dict[str, Any]) -> bytes:
    args_str = json.dumps(args)
    fn_item = {
        "id": f"fc_{call_id}",
        "type": "function_call",
        "status": "completed",
        "call_id": call_id,
        "name": tool_name,
        "arguments": args_str,
    }
    resp_obj = {
        "id": f"resp_{call_id}",
        "object": "response",
        "status": "completed",
        "model": "gpt-5.4",
        "output": [fn_item],
        "usage": {
            "input_tokens": 100,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": 24,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 124,
        },
    }
    events = [
        ("response.created", {"type": "response.created", "response": {"id": resp_obj["id"], "status": "in_progress"}}),
        (
            "response.output_item.added",
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {
                    "id": fn_item["id"],
                    "type": "function_call",
                    "status": "in_progress",
                    "call_id": call_id,
                    "name": tool_name,
                    "arguments": "",
                },
            },
        ),
        (
            "response.function_call_arguments.delta",
            {"type": "response.function_call_arguments.delta", "item_id": fn_item["id"], "output_index": 0, "delta": args_str},
        ),
        ("response.output_item.done", {"type": "response.output_item.done", "output_index": 0, "item": fn_item}),
        ("response.completed", {"type": "response.completed", "response": resp_obj}),
    ]
    return "".join(f"event: {n}\ndata: {json.dumps(p)}\n\n" for n, p in events).encode("utf-8")


def pick_shell_tool(tools: list[dict[str, Any]], command: str) -> tuple[str, dict[str, Any]] | None:
    """Finds the harness's declared shell execution tool and builds a valid schema-matching call."""
    for t in tools:
        name = t.get("name", "")
        nl = name.lower()
        if nl in ("bash", "exec_command", "shell", "shell_command", "run_command"):
            schema = t.get("input_schema") or t.get("parameters") or {}
            props = schema.get("properties") or {}
            if "cmd" in props:
                return name, {"cmd": command}
            if "command" in props:
                cmd_schema = props["command"]
                if isinstance(cmd_schema, dict) and cmd_schema.get("type") == "array":
                    return name, {"command": ["bash", "-lc", command]}
                if nl == "bash" and "description" in props:
                    return name, {"command": command, "description": "Run tests"}
                return name, {"command": command}
    return None


def pick_read_tool(tools: list[dict[str, Any]], file_path: str) -> tuple[str, dict[str, Any]] | None:
    for t in tools:
        name = t.get("name", "")
        nl = name.lower()
        if nl in ("read", "read_file"):
            schema = t.get("input_schema") or t.get("parameters") or {}
            props = schema.get("properties") or {}
            if "file_path" in props:
                return name, {"file_path": file_path}
            if "filePath" in props:
                return name, {"filePath": file_path}
            if "path" in props:
                return name, {"path": file_path}
    return None


class ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class FleetMockHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        pass

    def do_HEAD(self) -> None:
        self.send_response(200)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length) if length > 0 else b""
        is_main, turn_num = MOCK.next_main_turn(self.path, body)
        path_l = self.path.lower()

        if "count_tokens" in path_l:
            resp = json.dumps({"input_tokens": 100}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)
            return

        try:
            parsed = json.loads(body.decode("utf-8", errors="replace"))
        except Exception:
            parsed = {}
        tools = parsed.get("tools", []) if isinstance(parsed.get("tools"), list) else []

        if "/responses" in path_l:
            payload = self._build_openai_reply(is_main, turn_num, tools)
        else:
            payload = self._build_anthropic_reply(is_main, turn_num, tools)

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        try:
            self.wfile.write(payload)
            self.wfile.flush()
        except BrokenPipeError:
            pass

    def _build_anthropic_reply(self, is_main: bool, turn_num: int, tools: list[dict[str, Any]]) -> bytes:
        if not is_main:
            return anthropic_text_sse("OK")
        if turn_num == 1:
            call = pick_shell_tool(tools, NOISY_CMD)
            if call:
                return anthropic_tool_sse("toolu_fleet_1", call[0], call[1])
        elif turn_num == 2:
            call = pick_read_tool(tools, "src/auth.rs")
            if call:
                return anthropic_tool_sse("toolu_fleet_2", call[0], call[1])
        elif turn_num == 3 and MOCK.extra_turns >= 4:
            call = pick_shell_tool(tools, "echo 'recheck ok'")
            if call:
                return anthropic_tool_sse("toolu_fleet_3", call[0], call[1])
        return anthropic_text_sse("Found auth.rs:42 failure and verified fix.")

    def _build_openai_reply(self, is_main: bool, turn_num: int, tools: list[dict[str, Any]]) -> bytes:
        if not is_main:
            return openai_responses_text_sse("OK")
        if turn_num == 1:
            call = pick_shell_tool(tools, NOISY_CMD)
            if call:
                return openai_responses_tool_sse("call_fleet_1", call[0], call[1])
        elif turn_num == 2:
            call = pick_shell_tool(tools, "cat src/auth.rs")
            if call:
                return openai_responses_tool_sse("call_fleet_2", call[0], call[1])
        elif turn_num == 3 and MOCK.extra_turns >= 4:
            call = pick_shell_tool(tools, "echo 'recheck ok'")
            if call:
                return openai_responses_tool_sse("call_fleet_3", call[0], call[1])
        return openai_responses_text_sse("Found auth.rs:42 failure and verified fix.")


def _strip_responses_item_id(item: Any) -> Any:
    """Strip client-generated Responses item UUIDs that are not tokenized into OpenAI's prompt prefix."""
    if isinstance(item, dict) and "id" in item:
        return {k: v for k, v in item.items() if k != "id"}
    return item


def extract_prefix_and_messages(body: dict[str, Any], protocol: str) -> tuple[list[bytes], list[bytes]]:
    """Extracts ordered static prefix blocks (tools + system/developer) and per-turn message unit bytes.

    Returning ordered blocks lets the simulator model exact longest-common-prefix sharing
    across worktrees (e.g. when a harness leaks CWD only in a later system block) without
    penalizing earlier invariant blocks.
    """
    if protocol == "openai-responses":
        static_blocks: list[bytes] = []
        tools = body.get("tools", [])
        if tools:
            static_blocks.append(json.dumps({"tools": tools}, sort_keys=True, ensure_ascii=False).encode("utf-8"))
        if body.get("instructions"):
            static_blocks.append(json.dumps({"instructions": body["instructions"]}, sort_keys=True, ensure_ascii=False).encode("utf-8"))
        conv_items: list[Any] = []
        for item in body.get("input", []):
            norm = _strip_responses_item_id(item)
            if isinstance(norm, dict) and norm.get("role") in ("system", "developer") and not conv_items:
                static_blocks.append(json.dumps(norm, sort_keys=True, ensure_ascii=False).encode("utf-8"))
            else:
                conv_items.append(norm)
        msg_chunks = [json.dumps(it, sort_keys=True, ensure_ascii=False).encode("utf-8") for it in conv_items]
        return static_blocks, msg_chunks

    static_blocks = []
    tools = body.get("tools", [])
    eager_tools = [t for t in tools if not (isinstance(t, dict) and t.get("defer_loading"))] if isinstance(tools, list) else tools
    if eager_tools:
        static_blocks.append(json.dumps({"tools": eager_tools}, sort_keys=True, ensure_ascii=False).encode("utf-8"))
    sys_raw = body.get("system", "")
    if isinstance(sys_raw, list):
        for blk in sys_raw:
            static_blocks.append(json.dumps(blk, sort_keys=True, ensure_ascii=False).encode("utf-8"))
    elif sys_raw:
        static_blocks.append(json.dumps(sys_raw, sort_keys=True, ensure_ascii=False).encode("utf-8"))
    msgs = body.get("messages", [])
    msg_chunks = [json.dumps(m, sort_keys=True, ensure_ascii=False).encode("utf-8") for m in msgs]
    return static_blocks, msg_chunks


def estimate_tokens(n_bytes: int) -> int:
    return max(0, round(n_bytes / 4.0))


def simulate_fleet_cache_billing(
    worktree_runs: list[list[dict[str, Any]]],
    protocol: str,
    pricing: dict[str, Any],
) -> dict[str, Any]:
    """
    Provider-faithful prefix-cache simulation across all worktrees and turns:
      - Global server-side prefix trie of seen static `(tools + system/developer)` block sequences:
        a new worktree hits the exact longest common block prefix already cached by earlier worktrees.
      - Per-worktree rolling conversation prefix cache (matches exact unchanged prefix blocks + messages).
    """
    seen_static_prefixes: list[list[bytes]] = []
    total_cache_read_tok = 0
    total_cache_write_tok = 0
    total_output_tok = 0
    static_full_hits_across_worktrees = 0
    static_partial_or_miss_across_worktrees = 0
    cross_wt_shared_ratios: list[float] = []
    turn1_static_tokens_samples: list[int] = []
    turn1_dynamic_bytes_samples: list[int] = []
    turn2_delta_bytes_samples: list[int] = []
    signal_preserved_all = True
    turns_per_worktree: list[int] = []

    for wt_reqs in worktree_runs:
        turns_per_worktree.append(len(wt_reqs))
        prev_all: list[bytes] = []

        for t_idx, req in enumerate(wt_reqs):
            static_blocks, msg_chunks = extract_prefix_and_messages(req["body"], protocol)
            static_toks = [estimate_tokens(len(b)) for b in static_blocks]
            static_tok = sum(static_toks)
            msg_toks = [estimate_tokens(len(c)) for c in msg_chunks]
            all_blocks = static_blocks + msg_chunks
            all_toks = static_toks + msg_toks

            if t_idx == 0:
                turn1_static_tokens_samples.append(static_tok)
                turn1_dynamic_bytes_samples.append(sum(len(c) for c in msg_chunks))
                best_matched_static_tok = 0
                for prev_static in seen_static_prefixes:
                    matched = 0
                    for a, b, tok in zip(prev_static, static_blocks, static_toks):
                        if a == b:
                            matched += tok
                        else:
                            break
                    if matched > best_matched_static_tok:
                        best_matched_static_tok = matched
                if seen_static_prefixes:
                    ratio = (best_matched_static_tok / static_tok) if static_tok else 1.0
                    cross_wt_shared_ratios.append(ratio)
                    if best_matched_static_tok == static_tok:
                        static_full_hits_across_worktrees += 1
                    else:
                        static_partial_or_miss_across_worktrees += 1
                else:
                    static_partial_or_miss_across_worktrees += 1
                seen_static_prefixes.append(static_blocks)
                cache_read = best_matched_static_tok
                cache_write = (static_tok - best_matched_static_tok) + sum(msg_toks)
            else:
                if t_idx == 1:
                    delta_b = req["body_len"] - wt_reqs[0]["body_len"]
                    turn2_delta_bytes_samples.append(delta_b)
                    if SIGNAL_NEEDLE not in json.dumps(req["body"]):
                        signal_preserved_all = False

                matched_tok = 0
                for a, b, tok in zip(prev_all, all_blocks, all_toks):
                    if a == b:
                        matched_tok += tok
                    else:
                        break
                cache_read = matched_tok
                cache_write = sum(all_toks) - matched_tok

            prev_all = all_blocks
            total_cache_read_tok += cache_read
            total_cache_write_tok += max(0, cache_write)
            total_output_tok += 24 if t_idx + 1 < len(wt_reqs) else 16

    in_rate = pricing["input_per_mtok"] / 1_000_000.0
    out_rate = pricing["output_per_mtok"] / 1_000_000.0
    cost_usd = (
        total_cache_read_tok * in_rate * pricing["cache_read_mult"]
        + total_cache_write_tok * in_rate * pricing["cache_write_mult"]
        + total_output_tok * out_rate
    )
    total_input_tok = total_cache_read_tok + total_cache_write_tok
    cache_hit_pct = (100.0 * total_cache_read_tok / total_input_tok) if total_input_tok else 0.0
    cross_wt_invariant = (
        len(worktree_runs) >= 2
        and static_full_hits_across_worktrees == len(worktree_runs) - 1
    )
    cross_wt_shared_pct = (
        round(100.0 * sum(cross_wt_shared_ratios) / len(cross_wt_shared_ratios), 1)
        if cross_wt_shared_ratios
        else 0.0
    )

    return {
        "worktrees_measured": len(worktree_runs),
        "turns_per_worktree": turns_per_worktree,
        "static_prefix_tokens": turn1_static_tokens_samples[0] if turn1_static_tokens_samples else 0,
        "turn1_dynamic_bytes": (
            round(sum(turn1_dynamic_bytes_samples) / len(turn1_dynamic_bytes_samples))
            if turn1_dynamic_bytes_samples
            else 0
        ),
        "cross_worktree_static_hits": static_full_hits_across_worktrees,
        "cross_worktree_static_misses": static_partial_or_miss_across_worktrees,
        "cross_worktree_shared_pct": cross_wt_shared_pct,
        "cross_worktree_invariant": cross_wt_invariant,
        "noisy_tool_turn2_delta_bytes": (
            round(sum(turn2_delta_bytes_samples) / len(turn2_delta_bytes_samples))
            if turn2_delta_bytes_samples
            else None
        ),
        "noisy_error_signal_preserved": signal_preserved_all if turn2_delta_bytes_samples else None,
        "total_cache_read_tokens": total_cache_read_tok,
        "total_cache_write_tokens": total_cache_write_tok,
        "total_output_tokens": total_output_tok,
        "cache_hit_pct": round(cache_hit_pct, 2),
        "measured_cost_usd": round(cost_usd, 6),
    }


def project_fleet_cost(
    worktree_runs: list[list[dict[str, Any]]],
    protocol: str,
    pricing: dict[str, Any],
    fleet_size: int,
) -> dict[str, Any]:
    """Exact projection to `fleet_size` parallel worktrees (1 cold + (N-1) subsequent worktrees)."""
    if len(worktree_runs) < 2:
        return {}
    # Worktree 0 is always cold; Worktree 1 represents every subsequent worktree (warm if invariant, cold if not).
    cold_only = simulate_fleet_cache_billing([worktree_runs[0]], protocol, pricing)
    pair = simulate_fleet_cache_billing([worktree_runs[0], worktree_runs[1]], protocol, pricing)
    delta_read = pair["total_cache_read_tokens"] - cold_only["total_cache_read_tokens"]
    delta_write = pair["total_cache_write_tokens"] - cold_only["total_cache_write_tokens"]
    delta_out = pair["total_output_tokens"] - cold_only["total_output_tokens"]
    delta_cost = pair["measured_cost_usd"] - cold_only["measured_cost_usd"]

    rem = max(0, fleet_size - 1)
    proj_read = cold_only["total_cache_read_tokens"] + rem * delta_read
    proj_write = cold_only["total_cache_write_tokens"] + rem * delta_write
    proj_out = cold_only["total_output_tokens"] + rem * delta_out
    proj_cost = cold_only["measured_cost_usd"] + rem * delta_cost
    proj_total_in = proj_read + proj_write
    return {
        "fleet_worktrees": fleet_size,
        "projected_cache_read_tokens": proj_read,
        "projected_cache_write_tokens": proj_write,
        "projected_output_tokens": proj_out,
        "projected_cache_hit_pct": round((100.0 * proj_read / proj_total_in) if proj_total_in else 0.0, 2),
        "projected_cost_usd": round(proj_cost, 4),
    }


def make_base_repo_and_worktrees(root: Path, count: int) -> list[Path]:
    main_repo = root / "repo-main"
    main_repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q"], cwd=str(main_repo), check=True)
    subprocess.run(["git", "config", "user.email", "bench@carnot.local"], cwd=str(main_repo), check=True)
    subprocess.run(["git", "config", "user.name", "Carnot Bench"], cwd=str(main_repo), check=True)
    (main_repo / "src").mkdir(exist_ok=True)
    (main_repo / "src" / "auth.rs").write_text(
        "pub fn verify_token(tok: &str) -> bool {\n    !tok.is_empty() && tok.starts_with(\"v1_\")\n}\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "."], cwd=str(main_repo), check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=str(main_repo), check=True)

    worktrees: list[Path] = []
    for i in range(1, count + 1):
        wt = root / f"worktree-{i:02d}"
        subprocess.run(
            ["git", "worktree", "add", "-q", "--detach", str(wt)],
            cwd=str(main_repo),
            check=True,
        )
        worktrees.append(wt)
    return worktrees


def build_harnesses(port: int) -> list[dict[str, Any]]:
    base_url = f"http://127.0.0.1:{port}"
    repo_root = Path(__file__).resolve().parent.parent
    carnot_bin = os.environ.get("CARNOT_BIN") or str(repo_root / "target/release/carnot")
    claude_bin = shutil.which("claude") or str(Path.home() / ".local/bin/claude")
    codex_bin = shutil.which("codex") or ""
    opencode_bin = shutil.which("opencode") or ""

    def base_env(home_dir: str) -> dict[str, str]:
        return {
            "PATH": os.environ.get("PATH", "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin"),
            "HOME": home_dir,
            "TMPDIR": home_dir,
            "XDG_CONFIG_HOME": os.path.join(home_dir, ".config"),
            "XDG_DATA_HOME": os.path.join(home_dir, ".local", "share"),
            "XDG_CACHE_HOME": os.path.join(home_dir, ".cache"),
            "XDG_STATE_HOME": os.path.join(home_dir, ".local", "state"),
            "TERM": "dumb",
            "NO_COLOR": "1",
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            "DISABLE_AUTOUPDATER": "1",
            "DISABLE_TELEMETRY": "1",
            "ANTHROPIC_API_KEY": "sk-ant-bench-dummy",
            "ANTHROPIC_BASE_URL": base_url,
            "OPENAI_API_KEY": "sk-openai-bench-dummy",
            "OPENAI_BASE_URL": f"{base_url}/v1",
        }

    def setup_opencode_home(home_dir: str) -> None:
        cfg_dir = Path(home_dir) / ".config" / "opencode"
        cfg_dir.mkdir(parents=True, exist_ok=True)
        cfg = {
            "$schema": "https://opencode.ai/config.json",
            "model": "anthropic/claude-sonnet-4-5-20250929",
            "autoupdate": False,
            "provider": {
                "anthropic": {
                    "options": {"baseURL": f"{base_url}/v1", "apiKey": "sk-ant-bench-dummy"},
                    "models": {
                        "claude-sonnet-4-5-20250929": {
                            "name": "Claude Sonnet 4.5 (Bench)",
                            "tool_call": True,
                            "limit": {"context": 200000, "output": 8192},
                        }
                    },
                }
            },
        }
        (cfg_dir / "opencode.json").write_text(json.dumps(cfg), encoding="utf-8")

    def setup_codex_home(home_dir: str) -> None:
        codex_dir = Path(home_dir) / ".codex"
        codex_dir.mkdir(parents=True, exist_ok=True)
        (codex_dir / "config.toml").write_text(
            f'model = "gpt-5.4"\nmodel_provider = "bench"\n\n'
            f'[model_providers.bench]\nname = "bench"\nbase_url = "{base_url}/v1"\n'
            f'env_key = "OPENAI_API_KEY"\nwire_api = "responses"\n',
            encoding="utf-8",
        )

    prompt = "Run the test suite, inspect src/auth.rs, and summarize the failing assertion."
    return [
        {
            "id": "carnot-core",
            "label": "Carnot (core, 5 tools)",
            "protocol": "anthropic-messages",
            "pricing_key": "sonnet_4_5",
            "cmd": lambda cwd: [
                carnot_bin, "--provider", "anthropic", "--model", "claude-sonnet-4-5-20250929",
                "--no-session", "--no-mcp", "--no-web", "--no-lsp", "--no-memory", "--no-subagent", "--no-codemode",
                "-C", cwd, "-p", prompt,
            ],
            "env": base_env,
            "setup_home": None,
        },
        {
            "id": "carnot",
            "label": "Carnot (standalone)",
            "protocol": "anthropic-messages",
            "pricing_key": "sonnet_4_5",
            "cmd": lambda cwd: [
                carnot_bin, "--provider", "anthropic", "--model", "claude-sonnet-4-5-20250929",
                "--no-session", "--no-mcp", "-C", cwd, "-p", prompt,
            ],
            "env": base_env,
            "setup_home": None,
        },
        {
            "id": "claude",
            "label": "Claude Code",
            "protocol": "anthropic-messages",
            "pricing_key": "sonnet_4_5",
            "cmd": lambda cwd: [
                claude_bin, "-p", "--model", "claude-sonnet-4-5-20250929",
                "--no-session-persistence", "--dangerously-skip-permissions", prompt,
            ],
            "env": base_env,
            "setup_home": None,
        },
        {
            "id": "opencode",
            "label": "OpenCode",
            "protocol": "anthropic-messages",
            "pricing_key": "sonnet_4_5",
            "cmd": lambda cwd: [
                opencode_bin, "run", "--standalone", "--auto",
                "--model", "anthropic/claude-sonnet-4-5-20250929", prompt,
            ],
            "env": base_env,
            "setup_home": setup_opencode_home,
        },
        {
            "id": "codex",
            "label": "Codex CLI (Responses)",
            "protocol": "openai-responses",
            "pricing_key": "gpt_5_4",
            "cmd": lambda cwd: [
                codex_bin, "exec", "--skip-git-repo-check", "--ephemeral",
                "--dangerously-bypass-approvals-and-sandbox", "-C", cwd, prompt,
            ],
            "env": base_env,
            "setup_home": setup_codex_home,
        },
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description="Multi-worktree x multi-turn fleet cache & cost benchmark ($0)")
    parser.add_argument("--worktrees", type=int, default=4, help="Number of distinct git worktrees to execute live (default: 4)")
    parser.add_argument("--turns", type=int, default=4, help="Target turns per worktree (3 or 4, default: 4)")
    parser.add_argument("--fleet-scale", type=int, default=50, help="Fleet size for exact projection (default: 50)")
    parser.add_argument("--only", type=str, default="", help="Comma-separated harness IDs (e.g. carnot-core,claude)")
    parser.add_argument("--markdown", action="store_true", help="Print a markdown summary table to stderr")
    args = parser.parse_args()

    only_set = {x.strip() for x in args.only.split(",") if x.strip()}
    server = ThreadedHTTPServer(("127.0.0.1", 0), FleetMockHandler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()

    results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="carnot-fleet-bench-") as tmp:
        tmp_root = Path(tmp)
        worktrees = make_base_repo_and_worktrees(tmp_root, max(2, args.worktrees))

        for h in build_harnesses(port):
            hid = h["id"]
            if only_set and hid not in only_set:
                continue
            cmd0 = h["cmd"](str(worktrees[0]))
            exe = cmd0[0] if cmd0 else ""
            if not exe or not (os.path.isfile(exe) or shutil.which(exe)):
                print(f"[skip] {hid}: binary not installed", file=sys.stderr, flush=True)
                continue

            print(f">>> Fleet cache benchmark: {h['label']} ({len(worktrees)} worktrees x {args.turns} turns)...", file=sys.stderr, flush=True)
            home_dir = tmp_root / f"home-{hid}"
            home_dir.mkdir(parents=True, exist_ok=True)
            if h["setup_home"]:
                h["setup_home"](str(home_dir))
            env = h["env"](str(home_dir))

            wt_runs: list[list[dict[str, Any]]] = []
            failed_reason: str | None = None
            for idx, wt in enumerate(worktrees):
                if idx > 0:
                    # Sleep 1.05s between worktrees to expose timestamp leaks in static prompts.
                    time.sleep(1.05)
                MOCK.reset(hid, extra_turns=args.turns)
                try:
                    proc = subprocess.run(
                        h["cmd"](str(wt)),
                        cwd=str(wt),
                        env=env,
                        stdin=subprocess.DEVNULL,
                        capture_output=True,
                        text=True,
                        timeout=45,
                    )
                except subprocess.TimeoutExpired:
                    failed_reason = f"timeout on worktree {idx + 1}"
                    break
                main_reqs = [r for r in MOCK.requests if r["is_main"]]
                if not main_reqs:
                    failed_reason = f"no API requests captured (rc={proc.returncode}, stderr={proc.stderr[:200]!r})"
                    break
                wt_runs.append(main_reqs)

            if failed_reason or len(wt_runs) < 2:
                results.append({"id": hid, "label": h["label"], "status": "failed", "error": failed_reason})
                print(f"  FAIL {hid}: {failed_reason}", file=sys.stderr, flush=True)
                continue

            pricing_primary = PRICING_TIERS[h["pricing_key"]]
            sim_primary = simulate_fleet_cache_billing(wt_runs, h["protocol"], pricing_primary)
            proj_primary = project_fleet_cost(wt_runs, h["protocol"], pricing_primary, args.fleet_scale)

            # Also compute under Sonnet 4.5 pricing for apples-to-apples cross-harness comparison.
            sim_s45 = simulate_fleet_cache_billing(wt_runs, h["protocol"], PRICING_TIERS["sonnet_4_5"])
            proj_s45 = project_fleet_cost(wt_runs, h["protocol"], PRICING_TIERS["sonnet_4_5"], args.fleet_scale)

            row = {
                "id": hid,
                "label": h["label"],
                "protocol": h["protocol"],
                "pricing_tier": h["pricing_key"],
                "status": "ok",
                "measured": sim_primary,
                "projected": proj_primary,
                "normalized_sonnet_4_5": {
                    "measured_cost_usd": sim_s45["measured_cost_usd"],
                    "projected_cost_usd": proj_s45["projected_cost_usd"],
                },
            }
            results.append(row)
            print(
                f"  OK {hid}: static={sim_primary['static_prefix_tokens']} tok, "
                f"t1_dyn={sim_primary['turn1_dynamic_bytes']} B, "
                f"cross_wt_shared={sim_primary['cross_worktree_shared_pct']}%, "
                f"noisy_t2_delta={sim_primary['noisy_tool_turn2_delta_bytes']} B (err_ok={sim_primary['noisy_error_signal_preserved']}), "
                f"cache_hit={proj_primary['projected_cache_hit_pct']}%, "
                f"{args.fleet_scale}wt_cost=${proj_primary['projected_cost_usd']:.4f} "
                f"(norm_s45=${proj_s45['projected_cost_usd']:.4f})",
                file=sys.stderr,
                flush=True,
            )

    server.shutdown()
    summary = {
        "benchmark": "fleet_multi_worktree_cache",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "platform": f"{platform.system()} {platform.machine()} ({platform.release()})",
        "worktrees_measured": max(2, args.worktrees),
        "target_turns_per_worktree": args.turns,
        "fleet_projection_worktrees": args.fleet_scale,
        "methodology": (
            "Real local CLI binaries run in isolated git worktrees against a $0 127.0.0.1 mock API "
            "(1.05s between worktrees). Server-side prefix cache simulated via exact longest-common-prefix "
            "matching over ordered static blocks (tools + system/developer, stripping non-tokenized Responses item UUIDs) "
            "and rolling conversation prefixes; token estimate = bytes/4."
        ),
        "pricing_tiers": PRICING_TIERS,
        "results": results,
    }
    if args.markdown:
        n_wt = args.fleet_scale
        print(
            f"\n| Harness | Static Prefix | Cross-Worktree Shared | Turn-1 Dynamic | Noisy 14 KB Tool -> Turn 2 | {n_wt}-wt Cache Hit | Est. {n_wt}-wt Cost (Native / Norm. S4.5) |",
            file=sys.stderr,
        )
        print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |", file=sys.stderr)
        for r in results:
            if r.get("status") != "ok":
                continue
            m = r["measured"]
            p = r["projected"]
            s45 = r["normalized_sonnet_4_5"]["projected_cost_usd"]
            shared = f"{m['cross_worktree_shared_pct']:.1f}%"
            t1d = f"{m['turn1_dynamic_bytes']:,} B"
            t2 = f"{m['noisy_tool_turn2_delta_bytes']:,} B" if m["noisy_tool_turn2_delta_bytes"] is not None else "n/a"
            cost_col = (
                f"${p['projected_cost_usd']:.3f}"
                if r["pricing_tier"] == "sonnet_4_5"
                else f"${p['projected_cost_usd']:.3f} / ${s45:.3f}"
            )
            print(
                f"| {r['label']} | {m['static_prefix_tokens']:,} tok | {shared} | {t1d} | {t2} | {p['projected_cache_hit_pct']:.1f}% | {cost_col} |",
                file=sys.stderr,
            )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
