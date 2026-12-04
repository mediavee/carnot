# Running Carnot in Docker & Linux CI with Full `bwrap` Sandboxing

On Linux, `carnot-sandbox` prefers **bubblewrap (`bwrap`)** because it isolates the workspace with:
- Network namespace isolation (`--unshare-net`, offline by default)
- Read-only `<workspace>/.git` bind mount
- Per-file workspace denials (`--deny-env-files` / `--deny-workspace-path`, masked over `/dev/null` or `--tmpfs`)
- `$HOME` credential denylists

Inside a default Docker container, Docker's default seccomp profile blocks `unshare` / `clone(CLONE_NEWUSER)`. When `bwrap` cannot create user namespaces, Carnot falls back to **Linux Landlock (ABI v1–v6)** — which is additive allow-only and therefore **cannot** carve `.git` or `deny_workspace_paths` out of a writable workspace for `Bash` commands (in-process `Read`/`Edit`/`Write`/`Grep` still enforce them).

## Recommended Setup (No `--privileged`)

Build the minimal runtime image from [`deploy/Dockerfile.bwrap`](../deploy/Dockerfile.bwrap):

```bash
docker build -f deploy/Dockerfile.bwrap -t carnot-worker:local .
```

Run a non-root worker with user namespaces enabled for `bwrap`, without granting `--privileged`:

```bash
docker run --rm \
  --security-opt seccomp=unconfined \
  --security-opt apparmor=unconfined \
  -v "$PWD:/workspace" \
  -e ANTHROPIC_API_KEY \
  carnot-worker:local \
  doctor
```

Verify that `carnot doctor` reports `bwrap` (not `landlock`):

```json
"sandbox": {
  "backend": "bwrap",
  "available": true
}
```

> **Tightening seccomp further:** instead of `seccomp=unconfined`, copy Docker's default seccomp JSON and allow `unshare`, `clone`, `clone3`, `mount`, `umount2`, and `pivot_root` inside the user namespace. Do **not** grant `--privileged` or `CAP_SYS_ADMIN` to the outer container.

## Fleet / CI Hardening Example

Combine `bwrap`, opt-in `.env` isolation, deterministic cassette recording, and an optional external egress proxy sidecar:

```bash
docker run --rm \
  --security-opt seccomp=unconfined \
  --security-opt apparmor=unconfined \
  --read-only \
  --tmpfs /tmp:rw,nosuid,nodev \
  -v "$PWD:/workspace" \
  -e ANTHROPIC_API_KEY \
  carnot-worker:local \
  -C /workspace \
  --deny-env-files \
  --record /tmp/worker.cassette.jsonl \
  --goal "Fix the failing unit tests without weakening assertions" \
  --goal-cmd "cargo test --workspace" \
  -p "Investigate and fix the auth regression"
```

## Host Kernel Prerequisites (Ubuntu 24.04+ / Kubernetes)

- **Ubuntu 24.04+ hosts:** AppArmor restricts unprivileged user namespaces by default (`kernel.apparmor_restrict_unprivileged_userns=1`). Passing `--security-opt apparmor=unconfined` on the worker container (or installing an AppArmor profile granting `userns` to `/usr/bin/bwrap`) lets `bwrap` run as non-root `uid 1000`.
- **Kubernetes 1.30+:** enable pod-level user namespaces (`spec.hostUsers: false`) so `bwrap` runs isolated without host-root mapping.
- **When `bwrap` cannot be enabled:** Carnot's Landlock fallback still confines writes to the workspace and blocks `$HOME`, while in-process tools (`Read`/`Edit`/`Write`/`Grep`) continue enforcing `.git` write protection and `--deny-workspace-path` / `--deny-env-files`. Keep secrets out of the workspace filesystem (inject them via an external egress proxy sidecar or `--egress-proxy` rather than `.env` files on disk).
