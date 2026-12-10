import ast
import io
import json
import os
import signal
import sys
import tempfile
import time
import traceback
import types


def _main():
    # Isolate the NDJSON protocol pipes from user code, C extensions, and child subprocesses:
    # - Save fd 0/1/2 to non-inheritable private descriptors for protocol I/O and fallback stderr.
    # - Point OS fd 0 to /dev/null so `input()` or subprocesses never consume protocol commands.
    # - Point OS fd 1 to fd 2 outside cells so stray C-level writes never corrupt NDJSON.
    proto_in_fd = os.dup(0)
    proto_out_fd = os.dup(1)
    saved_stderr_fd = os.dup(2)
    for fd in (proto_in_fd, proto_out_fd, saved_stderr_fd):
        try:
            os.set_inheritable(fd, False)
        except OSError:
            pass

    proto_in = os.fdopen(proto_in_fd, "r", encoding="utf-8", errors="replace")
    proto_out = os.fdopen(proto_out_fd, "w", encoding="utf-8", buffering=1)

    try:
        devnull = os.open(os.devnull, os.O_RDONLY)
        try:
            os.dup2(devnull, 0)
        finally:
            os.close(devnull)
    except OSError:
        pass
    try:
        os.dup2(saved_stderr_fd, 1)
    except OSError:
        pass

    max_stream_chars = 2 * 1024 * 1024
    max_native_bytes = 256 * 1024
    max_repr_chars = 65_536
    max_var_entries = 24

    class _BoundedWriter(io.TextIOBase):
        def __init__(self, limit):
            self._buf = []
            self._size = 0
            self._limit = limit
            self.truncated = False

        def write(self, s):
            if not isinstance(s, str):
                s = str(s)
            if not s:
                return 0
            if self._size >= self._limit:
                self.truncated = True
                return len(s)
            rem = self._limit - self._size
            if len(s) > rem:
                self._buf.append(s[:rem])
                self._size += rem
                self.truncated = True
            else:
                self._buf.append(s)
                self._size += len(s)
            return len(s)

        def flush(self):
            pass

        def getvalue(self):
            text = "".join(self._buf)
            if self.truncated:
                text += "\n[... stream capped at 2 MiB ...]"
            return text

    def _clean_single_line(s):
        return str(s).replace("\r", " ").replace("\n", " ")

    def _describe_var(name, val):
        safe_name = _clean_single_line(name)
        try:
            if isinstance(val, types.ModuleType):
                return f"{safe_name}: module({_clean_single_line(val.__name__)})"
            if isinstance(val, type):
                return f"{safe_name}: class"
            if callable(val):
                return f"{safe_name}: fn"
            tname = _clean_single_line(type(val).__name__)
            shape = getattr(val, "shape", None)
            dtype = getattr(val, "dtype", None)
            if shape is not None and isinstance(shape, tuple):
                if dtype is not None:
                    return f"{safe_name}: {tname}{shape} {_clean_single_line(dtype)}"
                return f"{safe_name}: {tname}{shape}"
            if isinstance(val, bool):
                return f"{safe_name}: bool={val}"
            if isinstance(val, int):
                if abs(val) < 10**12:
                    return f"{safe_name}: int={val}"
                return f"{safe_name}: int"
            if isinstance(val, float):
                return f"{safe_name}: float={val:.6g}"
            if isinstance(val, (str, bytes, bytearray)):
                return f"{safe_name}: {tname}(len={len(val)})"
            if isinstance(val, (list, tuple, dict, set, frozenset)):
                return f"{safe_name}: {tname}(len={len(val)})"
            return f"{safe_name}: {tname}"
        except Exception:
            return f"{safe_name}: object"

    def _summarize_namespace(ns):
        entries = []
        for k in sorted(ns.keys()):
            if k.startswith("_"):
                continue
            entries.append(_describe_var(k, ns[k]))
            if len(entries) >= max_var_entries:
                break
        return entries

    def _format_cell_traceback(exc_type, exc_val, exc_tb):
        # Drop internal kernel wrapper frames so tracebacks start cleanly at `<cell>`.
        tb = exc_tb
        while tb is not None and tb.tb_frame.f_code.co_filename == "<carnot_repl>":
            tb = tb.tb_next
        return "".join(traceback.format_exception(exc_type, exc_val, tb)).rstrip()

    def _send(payload):
        proto_out.write(json.dumps(payload, ensure_ascii=False) + "\n")
        proto_out.flush()

    def _fresh_ns():
        mod = types.ModuleType("__main__")
        mod.__builtins__ = __builtins__
        sys.modules["__main__"] = mod
        return mod.__dict__

    has_sigalrm = hasattr(signal, "SIGALRM") and hasattr(signal, "setitimer")

    def _timeout_handler(_signum, _frame):
        raise KeyboardInterrupt("cell execution timed out")

    # Ignore SIGINT/SIGALRM outside active user-cell execution so a late signal arriving during
    # protocol I/O or namespace inspection can never tear an NDJSON response frame.
    try:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    except (OSError, ValueError):
        pass
    if has_sigalrm:
        try:
            signal.signal(signal.SIGALRM, signal.SIG_IGN)
        except (OSError, ValueError):
            pass

    ns = _fresh_ns()
    _send({"op": "ready", "python": sys.version.split()[0]})

    while True:
        try:
            line = proto_in.readline()
        except KeyboardInterrupt:
            continue
        if not line:
            break
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception as exc:
            _send({"id": 0, "ok": False, "error": f"invalid request JSON: {exc}"})
            continue

        req_id = req.get("id", 0)
        op = req.get("op", "exec")
        if op == "reset":
            ns = _fresh_ns()
            _send({"id": req_id, "ok": True, "vars": []})
            continue

        code = req.get("code", "")
        if not isinstance(code, str):
            _send({"id": req_id, "ok": False, "error": "code must be a string", "vars": _summarize_namespace(ns)})
            continue

        timeout_s = req.get("timeout_s")
        out_buf = _BoundedWriter(max_stream_chars)
        err_buf = _BoundedWriter(max_stream_chars)
        old_out, old_err = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = out_buf, err_buf

        # Synchronously capture C-level/subprocess writes to OS fd 1 & fd 2 per cell via an
        # unlinked temp file in sandboxed TMPDIR so output is never lost or attributed to the
        # next cell.
        cap_file = None
        try:
            cap_file = tempfile.TemporaryFile()
            cap_fd = cap_file.fileno()
            os.dup2(cap_fd, 1)
            os.dup2(cap_fd, 2)
        except OSError:
            if cap_file is not None:
                try:
                    cap_file.close()
                except OSError:
                    pass
                cap_file = None

        t0 = time.monotonic()
        ok = True
        interrupted = False
        result_repr = None
        error_text = None

        try:
            try:
                signal.signal(signal.SIGINT, signal.default_int_handler)
            except (OSError, ValueError):
                pass
            if has_sigalrm and isinstance(timeout_s, (int, float)) and timeout_s > 0:
                try:
                    signal.signal(signal.SIGALRM, _timeout_handler)
                    signal.setitimer(signal.ITIMER_REAL, float(timeout_s))
                except (OSError, ValueError):
                    pass

            tree = ast.parse(code, "<cell>", "exec")
            last_expr = None
            if tree.body and isinstance(tree.body[-1], ast.Expr):
                last_expr = ast.Expression(body=tree.body.pop().value)
            if tree.body:
                exec(compile(tree, "<cell>", "exec"), ns, ns)
            if last_expr is not None:
                val = eval(compile(last_expr, "<cell>", "eval"), ns, ns)
                if val is not None:
                    ns["_"] = val
                    rendered = repr(val)
                    if len(rendered) > max_repr_chars:
                        rendered = rendered[:max_repr_chars] + "\n[... repr truncated ...]"
                    result_repr = rendered
        except KeyboardInterrupt:
            ok = False
            interrupted = True
            error_text = "KeyboardInterrupt: execution timed out or cancelled (previous variables preserved)"
        except SystemExit as exc:
            ok = False
            error_text = f"SystemExit({exc.code!r}) intercepted to keep persistent REPL alive"
        except BaseException:
            ok = False
            error_text = _format_cell_traceback(*sys.exc_info())
        finally:
            if has_sigalrm:
                try:
                    signal.setitimer(signal.ITIMER_REAL, 0.0)
                    signal.signal(signal.SIGALRM, signal.SIG_IGN)
                except (OSError, ValueError):
                    pass
            try:
                signal.signal(signal.SIGINT, signal.SIG_IGN)
            except (OSError, ValueError):
                pass
            sys.stdout, sys.stderr = old_out, old_err

        native_out = ""
        if cap_file is not None:
            try:
                os.dup2(saved_stderr_fd, 1)
                os.dup2(saved_stderr_fd, 2)
            except OSError:
                pass
            try:
                cap_file.seek(0)
                raw_native = cap_file.read(max_native_bytes + 1)
                if raw_native:
                    truncated = len(raw_native) > max_native_bytes
                    text = raw_native[:max_native_bytes].decode("utf-8", errors="replace")
                    if truncated:
                        text += "\n[... native fd output capped at 256 KiB ...]"
                    native_out = text
            except OSError:
                pass
            finally:
                try:
                    cap_file.close()
                except OSError:
                    pass

        duration_ms = int((time.monotonic() - t0) * 1000)
        _send(
            {
                "id": req_id,
                "ok": ok,
                "interrupted": interrupted,
                "stdout": out_buf.getvalue(),
                "stderr": err_buf.getvalue(),
                "native_out": native_out,
                "result": result_repr,
                "error": error_text,
                "duration_ms": duration_ms,
                "vars": _summarize_namespace(ns),
            }
        )


if __name__ == "__main__":
    _main()
