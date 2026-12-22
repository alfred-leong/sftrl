"""Subprocess sandbox for executing model-generated Python against stdin/stdout tests.

Isolation layers (best-effort, local — no container):
  - ``python -I`` isolated interpreter (ignores env/site customizations)
  - per-process ``RLIMIT_CPU`` (CPU seconds), ``RLIMIT_AS`` (address space),
    ``RLIMIT_CORE=0`` via ``preexec_fn``
  - hard wall-clock ``timeout`` (kills the whole process group)
  - minimal env, throwaway cwd
  - optional ``unshare -n`` (network namespace drop) when the kernel allows
    unprivileged user namespaces; otherwise runs without network isolation

This executes untrusted code, so it is deliberately conservative and is unit-tested
in isolation (tests/test_rewards.py) before any training run.
"""

from __future__ import annotations

import os
import resource
import shutil
import subprocess
import sys
import tempfile

# Whether `unshare -rn` works here (cached after first probe).
_UNSHARE_OK: bool | None = None


def _unshare_available() -> bool:
    global _UNSHARE_OK
    if _UNSHARE_OK is None:
        if shutil.which("unshare") is None:
            _UNSHARE_OK = False
        else:
            try:
                r = subprocess.run(
                    ["unshare", "-rn", "true"],
                    capture_output=True, timeout=5,
                )
                _UNSHARE_OK = r.returncode == 0
            except Exception:  # noqa: BLE001
                _UNSHARE_OK = False
    return _UNSHARE_OK


def _make_preexec(cpu_s: int, mem_bytes: int):
    def _limits():
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s + 1))
        resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        os.setsid()  # own process group so timeout kills children too
    return _limits


def run_stdin(code: str, stdin: str, *, timeout: float = 6.0,
              cpu_s: int = 6, mem_mb: int = 1024) -> tuple[str | None, str]:
    """Run `code` with `stdin`; return (stdout or None on failure, status).

    status in {"ok","timeout","error","empty"}; stdout is None unless status=="ok".
    """
    if not code.strip():
        return None, "empty"
    workdir = tempfile.mkdtemp(prefix="codeexec_")
    src = os.path.join(workdir, "sol.py")
    with open(src, "w") as f:
        f.write(code)
    argv = [sys.executable, "-I", src]
    if _unshare_available():
        argv = ["unshare", "-rn"] + argv
    env = {"PATH": "/usr/bin:/bin", "PYTHONHASHSEED": "0",
           "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    try:
        proc = subprocess.run(
            argv, input=stdin, capture_output=True, text=True,
            timeout=timeout, cwd=workdir, env=env,
            preexec_fn=_make_preexec(cpu_s, mem_mb * 1024 * 1024),
        )
        if proc.returncode != 0:
            return None, "error"
        return proc.stdout, "ok"
    except subprocess.TimeoutExpired:
        return None, "timeout"
    except Exception:  # noqa: BLE001
        return None, "error"
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def _norm(s: str) -> list[str]:
    """Normalize stdout for comparison: strip trailing ws per line, drop trailing blanks."""
    lines = [ln.rstrip() for ln in (s or "").replace("\r\n", "\n").split("\n")]
    while lines and lines[-1] == "":
        lines.pop()
    return lines


def outputs_match(got: str, expected: str) -> bool:
    return _norm(got) == _norm(expected)
