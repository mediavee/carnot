"""
Harbor Agent Adapter for Carnot (`carnot-cli`).

Usage with Harbor (Terminal-Bench Hard / Terminal-Bench 2.0 / SWE-bench):

    PYTHONPATH=/path/to/carnot/benchmarks \
      harbor run \
        -a harbor_carnot_agent:CarnotHarborAgent \
        -d cohere/terminal_bench_aai \
        -m anthropic/claude-sonnet-5-5 \
        --ak reasoning_effort=medium \
        -n 4

Supports both `linux/aarch64` and `linux/x86_64` containers via static musl binaries
built in `/tmp/carnot-harbor-bin/` (override with `CARNOT_HARBOR_BIN_DIR` or `--ak bin_dir=...`).
"""

from __future__ import annotations

import json
import os
import shlex
import tempfile
from pathlib import Path
from typing import ClassVar, Literal

from pydantic import Field

from harbor.agents.agent_auth_resolution import (
    ModelConnectionSpec,
    ProviderAccess,
    ResolvedModelConnection,
)
from harbor.agents.base import BaseAgent
from harbor.agents.capabilities import AgentCapabilities
from harbor.agents.options import AgentOptions
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext, ModelUsage
from harbor.models.model_api_format import ModelApiFormat

DEFAULT_BIN_DIR = Path(os.environ.get("CARNOT_HARBOR_BIN_DIR", "/tmp/carnot-harbor-bin"))

FORWARD_ENV_KEYS = (
    "ANTHROPIC_BASE_URL",
    "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_API_KEY",
    "OPENAI_BASE_URL",
    "OPENAI_API_KEY",
    "XAI_BASE_URL",
    "XAI_API_KEY",
    "GROK_API_KEY",
    "MUSE_BASE_URL",
    "MUSE_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "OPENROUTER_API_KEY",
    "DEEPSEEK_API_KEY",
)


class CarnotHarborOptions(AgentOptions):
    reasoning_effort: Literal["low", "medium", "high", "xhigh", "max"] | None = Field(
        default="medium",
        description="Carnot --effort level (low, medium, high, xhigh, max).",
    )
    cache_ttl: Literal["short", "hybrid", "long", "5m", "1h", "24h"] = Field(
        default="hybrid",
        description="Carnot --cache-ttl policy (short|hybrid|long, or 5m|1h|24h).",
    )
    bin_dir: str | None = Field(
        default=None,
        description="Directory containing carnot-linux-aarch64 / carnot-linux-x86_64 binaries.",
    )
    profile: Literal["minimal", "standard", "carnot"] = Field(
        default="carnot",
        description="Carnot module profile preset.",
    )
    max_turns: int | None = Field(
        default=None,
        description="Optional override for Carnot --max-turns (default 500).",
    )
    max_cost_usd: float | None = Field(
        default=None,
        description="Hard per-task USD circuit-breaker passed to Carnot --max-cost-usd.",
    )
    subagent: bool = Field(
        default=False,
        description="Enable Carnot disposable-context Subagent tool (default false for clean A/B).",
    )
    codemode: bool = Field(
        default=False,
        description="Enable isolated QuickJS CodeMode tool orchestration (default false for clean A/B).",
    )
    repl: Literal["off", "deferred", "eager"] | bool = Field(
        default="off",
        description=(
            "Persistent PythonRepl mode: 'off' (or false, passes --no-repl), 'deferred' "
            "(uses Carnot's default hybrid deferred mode when python3 is available), or "
            "'eager' (or true, passes --repl)."
        ),
    )
    shell_only: bool = Field(
        default=False,
        description="Restrict built-in tools to Bash only (drops Read/Edit/Write/Grep).",
    )
    keep_warm_cache: bool = Field(
        default=True,
        description="Enable background prompt-cache keep-warm clock during long tool/job waits.",
    )
    web: bool = Field(
        default=False,
        description="Enable Carnot web search/fetch extension (default false in offline containers).",
    )
    lsp: bool = Field(
        default=False,
        description="Enable Carnot LSP diagnostics extension (default false for clean A/B).",
    )
    memory: bool = Field(
        default=False,
        description="Enable Carnot cross-session memory extension (default false in isolated trials).",
    )
    goal: str | None = Field(
        default=None,
        description="Optional natural-language goal criterion passed to Carnot --goal.",
    )
    goal_cmd: str | None = Field(
        default=None,
        description="Optional deterministic verification shell command passed to Carnot --goal-cmd.",
    )
    goal_max_iter: int | None = Field(
        default=None,
        description="Optional max iterations for --goal / --goal-cmd (default 8).",
    )
    goal_model: str | None = Field(
        default=None,
        description="Optional verifier model/provider override passed to --goal-model.",
    )


class CarnotHarborAgent(BaseAgent):
    capabilities: ClassVar[AgentCapabilities] = AgentCapabilities(
        base_url=True,
        reasoning_effort=True,
        skills=True,
        mcp_servers=True,
    )
    options_model: ClassVar[type[AgentOptions] | None] = CarnotHarborOptions

    MODEL_CONNECTION: ClassVar[ModelConnectionSpec | None] = ModelConnectionSpec(
        default_provider="anthropic",
        agent_provider_access=ProviderAccess(
            api_key_candidate_names=[
                "ANTHROPIC_AUTH_TOKEN",
                "ANTHROPIC_API_KEY",
                "OPENAI_API_KEY",
                "XAI_API_KEY",
                "GEMINI_API_KEY",
            ],
            base_url_candidate_names=[],
        ),
        api_key_destination_names={
            "anthropic": "ANTHROPIC_API_KEY",
            "openai": "OPENAI_API_KEY",
            "gemini": "GEMINI_API_KEY",
            "default": "ANTHROPIC_API_KEY",
        },
        base_url_destination_names={
            "anthropic": "ANTHROPIC_BASE_URL",
            "openai": "OPENAI_BASE_URL",
            "gemini": "GOOGLE_GEMINI_BASE_URL",
            "default": "ANTHROPIC_BASE_URL",
        },
        supported_api_formats=[
            ModelApiFormat.ANTHROPIC_MESSAGES,
            ModelApiFormat.OPENAI_CHAT_COMPLETIONS,
            ModelApiFormat.OPENAI_RESPONSES,
            ModelApiFormat.GOOGLE_GENERATE_CONTENT,
        ],
        default_api_format_by_provider={
            "anthropic": ModelApiFormat.ANTHROPIC_MESSAGES,
            "openai": ModelApiFormat.OPENAI_RESPONSES,
            "gemini": ModelApiFormat.GOOGLE_GENERATE_CONTENT,
            "default": ModelApiFormat.ANTHROPIC_MESSAGES,
        },
    )

    @classmethod
    def resolve_model_connection_for_execution(
        cls,
        model_name: str | None,
        resolve_env,
        *,
        spec: ModelConnectionSpec | None = None,
        **kwargs,
    ) -> ResolvedModelConnection:
        raw = (model_name or "").strip()
        prov = raw.split("/", 1)[0].strip().lower() if "/" in raw else "anthropic"
        if prov in ("gemini", "google", "google-gemini"):
            # Share exact Gemini URL/key candidate order between Harbor preflight and runtime so
            # OPENAI_BASE_URL / ANTHROPIC_BASE_URL never hijack Gemini and GEMINI_BASE_URL is honored.
            base_spec = spec or cls.MODEL_CONNECTION
            assert base_spec is not None
            gemini_spec = ModelConnectionSpec(
                default_provider="gemini",
                agent_provider_access=ProviderAccess(
                    api_key_candidate_names=["GEMINI_API_KEY", "GOOGLE_API_KEY"],
                    base_url_candidate_names=["GOOGLE_GEMINI_BASE_URL", "GEMINI_BASE_URL"],
                ),
                api_key_destination_names=base_spec.api_key_destination_names,
                base_url_destination_names=base_spec.base_url_destination_names,
                supported_api_formats=[ModelApiFormat.GOOGLE_GENERATE_CONTENT],
                default_api_format_by_provider=base_spec.default_api_format_by_provider,
            )
            normalized_model = f"gemini/{raw.split('/', 1)[1]}" if "/" in raw else model_name
            return super().resolve_model_connection_for_execution(
                normalized_model, resolve_env, spec=gemini_spec, **kwargs
            )
        return super().resolve_model_connection_for_execution(
            model_name, resolve_env, spec=spec, **kwargs
        )

    @staticmethod
    def name() -> str:
        return "carnot"

    def version(self) -> str | None:
        return "0.1.0"

    def _carnot_options(self) -> CarnotHarborOptions:
        if isinstance(self.options, CarnotHarborOptions):
            return self.options
        return CarnotHarborOptions()

    def _resolve_provider_and_model(self) -> tuple[str, str]:
        raw = (self.model_name or "anthropic/claude-sonnet-5-5").strip()
        if "/" in raw:
            prov, model = raw.split("/", 1)
            return prov.strip().lower(), model.strip()
        return "anthropic", raw

    async def setup(self, environment: BaseEnvironment) -> None:
        opts = self._carnot_options()
        bin_dir = Path(opts.bin_dir) if opts.bin_dir else DEFAULT_BIN_DIR

        arch_res = await environment.exec("uname -m", user="root")
        arch = (arch_res.stdout or "").strip()
        if arch in ("aarch64", "arm64"):
            local_bin = bin_dir / "carnot-linux-aarch64"
        elif arch in ("x86_64", "amd64"):
            local_bin = bin_dir / "carnot-linux-x86_64"
        else:
            raise RuntimeError(f"Unsupported container architecture for Carnot: {arch!r}")

        if not local_bin.is_file():
            raise FileNotFoundError(
                f"Carnot Linux binary not found at {local_bin}. "
                f"Build static musl binaries into {bin_dir} first."
            )

        await environment.upload_file(local_bin, "/usr/local/bin/carnot")
        chmod_res = await environment.exec(
            "chmod 755 /usr/local/bin/carnot && /usr/local/bin/carnot --version",
            user="root",
        )
        if chmod_res.return_code != 0:
            raise RuntimeError(
                f"Carnot binary verification failed (rc={chmod_res.return_code}): "
                f"{chmod_res.stdout} {chmod_res.stderr}"
            )

    def _build_env(self) -> dict[str, str]:
        env: dict[str, str] = {
            "NO_COLOR": "1",
            "TERM": "dumb",
        }
        for key in FORWARD_ENV_KEYS:
            val = self._get_env(key)
            if val is not None and val != "":
                env[key] = val
        # Apply the exact connection resolved by Harbor preflight (`model_connection`) so preflight
        # and runtime always select the identical provider URL and credential.
        conn = self.model_connection
        resolved_url = conn.user_supplied_base_url or conn.resolved_base_url
        provider, _ = self._resolve_provider_and_model()
        if conn.api_key is not None:
            if provider == "anthropic":
                if conn.api_key_source_name == "ANTHROPIC_AUTH_TOKEN":
                    env["ANTHROPIC_AUTH_TOKEN"] = conn.api_key
                    env.pop("ANTHROPIC_API_KEY", None)
                else:
                    env["ANTHROPIC_API_KEY"] = conn.api_key
                    env.pop("ANTHROPIC_AUTH_TOKEN", None)
            elif provider in ("gemini", "google", "google-gemini"):
                env["GEMINI_API_KEY"] = conn.api_key
                env.pop("GOOGLE_API_KEY", None)
            elif provider == "openai":
                env["OPENAI_API_KEY"] = conn.api_key
        if resolved_url is not None:
            if provider == "anthropic":
                env["ANTHROPIC_BASE_URL"] = resolved_url
            elif provider in ("gemini", "google", "google-gemini"):
                env["GOOGLE_GEMINI_BASE_URL"] = resolved_url
                env.pop("GEMINI_BASE_URL", None)
            else:
                env["OPENAI_BASE_URL"] = resolved_url
        elif provider in ("gemini", "google", "google-gemini"):
            gemini_base = self._get_env("GOOGLE_GEMINI_BASE_URL", "GEMINI_BASE_URL")
            if gemini_base:
                env["GOOGLE_GEMINI_BASE_URL"] = gemini_base
                env.pop("GEMINI_BASE_URL", None)
        return env

    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        opts = self._carnot_options()
        provider, model = self._resolve_provider_and_model()
        effort = opts.reasoning_effort or "medium"

        # Upload prompt via temp file (0644 so non-root container users can read it!)
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, suffix=".txt") as tf:
            tf.write(instruction)
            prompt_host_path = Path(tf.name)
        try:
            os.chmod(prompt_host_path, 0o644)
            await environment.upload_file(prompt_host_path, "/tmp/.carnot-prompt.txt")
        finally:
            prompt_host_path.unlink(missing_ok=True)

        extra_flags: list[str] = []
        if opts.max_turns is not None:
            extra_flags.append(f"--max-turns {int(opts.max_turns)}")
        if opts.max_cost_usd is not None and opts.max_cost_usd > 0:
            extra_flags.append(f"--max-cost-usd {float(opts.max_cost_usd):.4f}")
        # Explicitly toggle standalone batteries so A/B runs remain 100% deterministic.
        extra_flags.append("--subagent" if opts.subagent else "--no-subagent")
        extra_flags.append("--codemode" if opts.codemode else "--no-codemode")
        repl_mode = (
            "eager"
            if opts.repl is True
            else "off"
            if opts.repl is False
            else opts.repl
        )
        if repl_mode == "eager":
            extra_flags.append("--repl")
        elif repl_mode == "off":
            extra_flags.append("--no-repl")
        if opts.shell_only:
            extra_flags.append("--shell-only")
        # Carnot enables keep_warm_cache by default; only pass --no-keep-warm-cache when disabled
        # so older pinned binaries remain compatible for A/B comparisons.
        if not opts.keep_warm_cache:
            extra_flags.append("--no-keep-warm-cache")
        extra_flags.append("--web" if opts.web else "--no-web")
        extra_flags.append("--lsp" if opts.lsp else "--no-lsp")
        extra_flags.append("--memory" if opts.memory else "--no-memory")
        if opts.goal:
            extra_flags.append(f"--goal {shlex.quote(opts.goal)}")
        if opts.goal_cmd:
            extra_flags.append(f"--goal-cmd {shlex.quote(opts.goal_cmd)}")
        if opts.goal_max_iter is not None:
            extra_flags.append(f"--goal-max-iter {int(opts.goal_max_iter)}")
        if opts.goal_model:
            extra_flags.append(f"--goal-model {shlex.quote(opts.goal_model)}")
        if self.skills_dir:
            extra_flags.append(f"--skills-dir {shlex.quote(str(self.skills_dir))}")

        if self.mcp_servers:
            mcp_map: dict[str, dict] = {}
            for srv in self.mcp_servers:
                transport = getattr(srv, "transport", None)
                url = getattr(srv, "url", None)
                command = getattr(srv, "command", None)
                args = getattr(srv, "args", None) or []
                headers = getattr(srv, "headers", None) or {}
                if url:
                    entry: dict = {"url": str(url), "lazy": False}
                    if transport:
                        entry["transport"] = str(transport)
                    if headers:
                        entry["headers"] = dict(headers)
                    mcp_map[str(srv.name)] = entry
                elif command:
                    mcp_map[str(srv.name)] = {
                        "command": str(command),
                        "args": [str(a) for a in args],
                        "lazy": False,
                    }
            if mcp_map:
                with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, suffix=".json") as mf:
                    json.dump({"mcpServers": mcp_map}, mf)
                    mcp_host_path = Path(mf.name)
                try:
                    os.chmod(mcp_host_path, 0o644)
                    await environment.upload_file(mcp_host_path, "/tmp/.carnot-mcp.json")
                finally:
                    mcp_host_path.unlink(missing_ok=True)
                extra_flags.append("--mcp-config /tmp/.carnot-mcp.json")

        flags_str = (" " + " ".join(extra_flags)) if extra_flags else ""

        log_dir = str(self.environment_logs_dir)
        jsonl_path = f"{log_dir}/carnot.jsonl"
        stderr_path = f"{log_dir}/carnot.stderr.log"

        cmd = (
            f"mkdir -p {shlex.quote(log_dir)} && "
            f"/usr/local/bin/carnot "
            f"--no-sandbox --no-session "
            f"--mode json "
            f"--profile {shlex.quote(opts.profile)} "
            f"--provider {shlex.quote(provider)} "
            f"--model {shlex.quote(model)} "
            f"--effort {shlex.quote(effort)} "
            f"--cache-ttl {shlex.quote(opts.cache_ttl)}"
            f"{flags_str} "
            f"--prompt-file /tmp/.carnot-prompt.txt "
            f"> {shlex.quote(jsonl_path)} 2> {shlex.quote(stderr_path)}; "
            f"rc=$?; rm -rf .carnot /tmp/.carnot-prompt.txt /tmp/.carnot-mcp.json; exit $rc"
        )

        res = await environment.exec(cmd, env=self._build_env())
        host_jsonl = self.logs_dir / "carnot.jsonl"
        if not host_jsonl.is_file():
            try:
                host_jsonl.parent.mkdir(parents=True, exist_ok=True)
                await environment.download_file(jsonl_path, host_jsonl)
            except Exception:
                pass
        self.populate_context_post_run(context)
        if context.metadata is None:
            context.metadata = {}
        context.metadata["return_code"] = res.return_code
        context.metadata["carnot_effort"] = effort
        context.metadata["carnot_cache_ttl"] = opts.cache_ttl
        context.metadata["carnot_profile"] = opts.profile
        context.metadata["carnot_codemode"] = opts.codemode
        context.metadata["carnot_repl"] = repl_mode
        context.metadata["carnot_keep_warm_cache"] = opts.keep_warm_cache
        context.metadata["carnot_subagent"] = opts.subagent
        if opts.max_cost_usd is not None:
            context.metadata["carnot_max_cost_usd"] = opts.max_cost_usd

    def populate_context_post_run(self, context: AgentContext) -> None:
        jsonl_file = self.logs_dir / "carnot.jsonl"
        if not jsonl_file.is_file():
            return

        in_t = 0
        cr_t = 0
        cw5_t = 0
        cw1_t = 0
        out_t = 0
        cost_usd = 0.0
        turns = 0
        compactions = 0
        codemode_calls = 0
        settled_metrics: dict | None = None
        last_error: str | None = None

        try:
            for line in jsonl_file.read_text(encoding="utf-8", errors="replace").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    continue
                kind = ev.get("event")
                if kind == "usage_recorded":
                    turns += 1
                    u = ev.get("usage") or {}
                    in_t += int(u.get("input_tokens", 0) or 0)
                    cr_t += int(u.get("cache_read_tokens", 0) or 0)
                    cw5_t += int(u.get("cache_write_5m_tokens", 0) or 0)
                    cw1_t += int(u.get("cache_write_1h_tokens", 0) or 0)
                    out_t += int(u.get("output_tokens", 0) or 0)
                    cost_usd += float(u.get("cost_usd", 0.0) or 0.0)
                elif kind in ("compaction_applied", "rewind_applied"):
                    compactions += 1
                elif kind == "tool_start" and (ev.get("tool") == "CodeMode" or ev.get("name") == "CodeMode"):
                    codemode_calls += 1
                elif kind == "run_settled":
                    settled_metrics = ev.get("metrics")
                elif kind == "error":
                    last_error = str(ev.get("message", ""))
        except OSError:
            return

        if settled_metrics and isinstance(settled_metrics.get("total_usage"), dict):
            u = settled_metrics["total_usage"]
            in_t = int(u.get("input_tokens", in_t) or 0)
            cr_t = int(u.get("cache_read_tokens", cr_t) or 0)
            cw5_t = int(u.get("cache_write_5m_tokens", cw5_t) or 0)
            cw1_t = int(u.get("cache_write_1h_tokens", cw1_t) or 0)
            out_t = int(u.get("output_tokens", out_t) or 0)
            cost_usd = float(u.get("cost_usd", cost_usd) or 0.0)
            turns = int(settled_metrics.get("turns", turns) or turns)
            compactions = int(
                settled_metrics.get("compactions_applied", settled_metrics.get("rewinds_applied", compactions))
                or compactions
            )

        total_in = in_t + cr_t + cw5_t + cw1_t
        if total_in > 0 or out_t > 0:
            context.n_input_tokens = total_in
            context.n_cache_tokens = cr_t
            context.n_output_tokens = out_t
            context.cost_usd = round(cost_usd, 6)
            _, model = self._resolve_provider_and_model()
            context.model_usage = {
                model: ModelUsage(
                    n_input_tokens=total_in,
                    n_cache_tokens=cr_t,
                    n_output_tokens=out_t,
                    cost_usd=round(cost_usd, 6),
                )
            }

        meta = dict(context.metadata or {})
        meta.update(
            {
                "turns": turns,
                "compactions_applied": compactions,
                "codemode_calls": codemode_calls,
                "cache_read_tokens": cr_t,
                "cache_write_5m_tokens": cw5_t,
                "cache_write_1h_tokens": cw1_t,
                "uncached_input_tokens": in_t,
                "cache_hit_rate": round(cr_t / total_in, 4) if total_in > 0 else 0.0,
            }
        )
        if last_error:
            meta["last_error"] = last_error[:400]
        context.metadata = meta
