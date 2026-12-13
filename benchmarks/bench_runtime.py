"""Compare warm Carnot stdio RPC calls with the deterministic faux provider."""

import argparse
import json
import os
import statistics
import tempfile
import time
from contextlib import ExitStack, closing
from pathlib import Path

from bench_compaction_retention import RpcClient

WARMUPS = 3


def transcript(path, header):
    """Build a compacted session with a large journal and a small active context."""
    now = time.time_ns() // 1_000_000
    with path.open("w", encoding="utf-8") as out:
        print(json.dumps(header), file=out)

        def append(kind, **fields):
            entry = dict(entry_type=kind, timestamp_unix_ms=now, **fields)
            print(json.dumps(entry), file=out)

        for i in range(2048):
            text = f"entry {i} " + "build succeeded in 0.34s\n" * 80
            role = "assistant" if i % 2 else "user"
            append(
                "message",
                id=str(i),
                parent_id=str(i - 1) if i else None,
                message={"role": role, "content": [{"type": "text", "text": text}]},
            )
        summary = [{"type": "text", "text": "[carnot:compaction manual] Done"}]
        append(
            "compaction",
            id="summary",
            kept_tail_count=0,
            strip_thinking_from_tail=True,
            summary_message={"role": "user", "content": summary},
        )


def launch(binary, root, name, params, count):
    cmd = [str(binary), "--mode", "rpc", "--provider", "faux", "--profile", "minimal", "--no-mcp"]
    env = {"HOME": str(root), "PATH": os.environ["PATH"]}
    if name == "ReadTranscript":
        with closing(RpcClient(cmd + ["--no-session"], root, env)) as seed:
            header = seed.call("get_entries")["entries"][0]
        path = root / "history.jsonl"
        transcript(path, header)
        cmd += ["--resume", str(path)]
    else:
        cmd += ["--no-session"]
    script = []
    for n in range(count):
        if params is not None:
            call = {"id": f"call-{n}", "name": name, "input": params}
            script.append({"tool_calls": [call]})
        script.append({"text": "ok"})
    env["CARNOT_FAUX_SCRIPT"] = json.dumps(script)
    return RpcClient(cmd, root, env)


def call_tool(client):
    # Older releases could still report busy just after replying. Include retries in timing.
    for attempt in range(5):
        try:
            return client.call("prompt", {"message": "go"})
        except RuntimeError as err:
            if "-32001" not in str(err) or attempt == 4:
                raise


def outputs(client, count):
    entries = client.call("get_entries")["entries"]
    results = [
        block
        for entry in entries
        if entry["entry_type"] == "message"
        for block in entry["message"]["content"]
        if block["type"] == "tool_result"
    ]
    if len(results) != count or any(block["is_error"] for block in results):
        raise RuntimeError("Expected one successful tool result per prompt")
    return results


def measure(binaries, name, params, runs):
    count = runs + WARMUPS
    with ExitStack() as stack:
        clients = []
        for binary in binaries:
            root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            (root / "short.txt").write_bytes(b"x\n" * 500_000 + b"NEEDLE\n" + b"x\n" * 499_999)
            line = b"x" * 79 + b"\n"
            (root / "wide.txt").write_bytes(line * 12_500 + b"NEEDLE\n" + line * 12_499)
            client = stack.enter_context(closing(launch(binary, root, name, params, count)))
            if params is None:
                client.call("prompt", {"message": "fn parse(x: u32) -> u32 { x + 1 }\n" * 11_000})
            clients.append(client)

        samples = [[] for _ in clients]
        order = range(len(clients))
        for n in range(count):
            replies = []
            for i in order if n % 2 else reversed(order):
                start = time.perf_counter_ns()
                reply = clients[i].call(name) if params is None else call_tool(clients[i])
                elapsed = (time.perf_counter_ns() - start) / 1e6
                if n >= WARMUPS:
                    samples[i].append(elapsed)
                if params is None:
                    if not reply["context_breakdown"]:
                        raise RuntimeError("Missing usage anchor")
                    replies.append(reply)
                elif reply["final_text"] != "ok":
                    raise RuntimeError(f"Unexpected reply from {binaries[i]}")
            if any(r != replies[0] for r in replies):
                raise RuntimeError(f"{name} returned different results")

        if params is not None:
            expected = outputs(clients[0], count)
            if any(outputs(client, count) != expected for client in clients[1:]):
                raise RuntimeError(f"{name} returned different tool results")

        return [round(statistics.median(series), 4) for series in samples]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binaries", type=Path, nargs="+")
    parser.add_argument("--runs", type=int, default=15)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    binaries = [p.resolve(strict=True) for p in args.binaries]
    for name, params in [
        ("Read", {"file_path": "short.txt", "offset": 900001, "limit": 8, "fresh": True}),
        ("Read", {"file_path": "wide.txt", "offset": 22501, "limit": 8, "fresh": True}),
        ("Grep", {"path": "short.txt", "pattern": "NEEDLE", "context": 3}),
        ("Grep", {"path": "wide.txt", "pattern": "NEEDLE", "context": 3}),
        ("ReadTranscript", {"limit": 2, "start_index": 100}),
        ("get_session_stats", None),
    ]:
        times = measure(binaries, name, params, args.runs)
        print(
            json.dumps(
                {"case": name, "input": params, "median_ms": dict(zip(map(str, binaries), times))}
            )
        )


if __name__ == "__main__":
    main()
