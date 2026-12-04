# Security

All Carnot workspace crates and built-in extensions set `unsafe_code = "forbid"`. Optional C bindings exist in `tree-sitter` parsers (`carnot-tools` default feature) and the opt-in `carnot-ext-codemode` QuickJS extension.

## Boundaries

1. **OS sandbox (`carnot-sandbox`, fail-closed)**
   - `Bash` runs inside macOS Seatbelt (`sandbox-exec`), Linux `bwrap`, or Linux Landlock (ABI v1–v6) when `bwrap` cannot create user namespaces inside a container.
   - Outbound network is off by default (`--allow-network` to enable). Writes are limited to the workspace, and common `$HOME` credential stores (`~/.ssh`, `~/.aws`, `~/.gnupg`, `~/.kube`, `~/.docker`, `~/.config/gh`, `~/.config/gcloud`, `~/.carnot/auth.json`, `~/.carnot/server.token`, `$CARGO_HOME/credentials*`, `~/.gradle/gradle.properties`, `~/.m2/settings*.xml`, `~/.config/pip/pip.conf`, `~/.pip/pip.conf`, `~/.gem/credentials`, `~/.composer/auth.json`, `~/.terraform.d/credentials.tfrc.json`, plus env-driven overrides like `GRADLE_USER_HOME`, `PIP_CONFIG_FILE`, `NPM_CONFIG_USERCONFIG`, `COMPOSER_HOME`, `TF_CLI_CONFIG_FILE`, `NETRC`) are blocked across Seatbelt and `bwrap` (and `$HOME` is not mounted at all under Landlock).
   - **Opt-in per-file workspace denies (`--deny-workspace-path`, `--deny-env-files`, or `deny_workspace_paths` in `~/.carnot/config.toml`):** supports `.gitignore`-style globs and `!` negations (e.g. `.env`, `.env.*`, `!.env.example`). Enforced in Seatbelt (exact literals/subpaths + workspace-anchored regexes covering new file creation and symlink targets), Linux `bwrap` (`/dev/null` bind masks & directory `--tmpfs`), **and** in-process tools (`Read`, `Edit`, `Write`, `Grep` with canonical symlink resolution).
   - **External egress proxy hook (`--egress-proxy`, `--egress-proxy-ca-cert`, `EgressProxyConfig`):** Carnot does not bundle an in-process MITM proxy; this optional plumbing injects standard proxy/CA env vars, mounts the CA cert read-only inside `bwrap`/Landlock, and (on macOS Seatbelt) can scope outbound TCP strictly to a loopback proxy port when general network is off.
   - Seatbelt and `bwrap` keep `<workspace>/.git` read-only. Landlock is additive allow-only and cannot carve `.git` or `deny_workspace_paths` out of a writable workspace (`carnot doctor` warns when Landlock is active; see [`docs/docker-sandbox.md`](docs/docker-sandbox.md) to keep `bwrap` active inside Docker/CI without `--privileged`). In-process `Read`/`Edit`/`Write`/`Grep` always enforce `.git` write denial and configured `deny_workspace_paths` across all platforms.
   - Provider API keys discovered from `providers.json` are scrubbed from child environments.
   - **Windows:** no OS sandbox backend is implemented yet. `carnot-sandbox` fails closed unless `--no-sandbox` is passed. In-process path confinement, `.git` write protection, and configured `deny_workspace_paths` remain active.

2. **Filesystem confinement (`carnot-tools`)**
   - `Read`, `Edit`, `Write`, and `Grep` reject `..` traversal, out-of-workspace absolute paths, and dangling symlinks escaping `workspace_root`, and enforce opt-in `deny_workspace_paths` on both lexical and canonical symlink-resolved targets.

3. **Secret redaction (`carnot-cas`, `carnot-cassette`, `carnot-ext-memory`, `carnot-ext/policy`)**
   - Common tokens, API keys, Bearer headers, and PEM private keys are redacted before spilling outputs to `.carnot/h/`, recording portable `.cassette.jsonl` traces (`--record`), or saving memory entries.

4. **SSRF checks (`carnot-mcp`, `carnot-ext-web`)**
   - `WebFetch` and workspace MCP HTTP clients resolve DNS and reject loopback, private, link-local, and metadata IPs (such as `169.254.169.254`), re-check redirects (max 5), and cap response bodies at 2 MiB.

5. **Workspace trust (opt-in)**
   - Carnot never executes workspace-local `.mcp.json`, `.carnot/extensions/`, `.carnot/hooks.json`, or `.claude/settings.json` unless you pass `--trust-workspace-mcp`, `--trust-workspace-ext`, or `--trust-workspace-hooks`.
   - Explicitly trusted hooks, drop-in extensions, and stdio MCP servers run with your user privileges outside the `Bash` sandbox.

6. **PolicyGuard ordering**
   - When enabled, `PolicyGuardModule` runs last in `before_tool_call` so earlier extensions cannot bypass it via `RewriteInput`.

7. **HTTP/SSE server (`carnot serve`)**
   - Uses `hyper` over `127.0.0.1` with constant-time Bearer token auth (`CARNOT_HTTP_TOKEN` or an auto-generated `0600` token at `~/.carnot/server.token`), strict loopback `Host` and `Origin` checks, `Content-Type: application/json` enforcement on POST bodies, and bounded connections, headers, body size (8 MiB), and read timeouts. Unauthenticated requests are rejected before reading the body.

## Reporting a vulnerability

Open a private security advisory on GitHub or contact the maintainers directly with reproduction steps. Do not post exploit details in public issues before a fix is available.
