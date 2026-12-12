"""Fail-closed pass@1 execution metric for HumanEval and MBPP.

Every candidate is evaluated in a fresh Bubblewrap namespace.  The namespace
has no network, exposes only the system Python runtime read-only, and provides
an ephemeral /tmp.  There is deliberately no unsandboxed fallback.  A JSONL
audit record is emitted for every scored document so the campaign runner can
prove that the sandbox was engaged exactly once per sample.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import tempfile
import time
from typing import Iterable, Union


_TIMEOUT_SECONDS = 8
_MEMORY_BYTES = 1024 * 1024 * 1024
_OUTPUT_BYTES = 1024 * 1024

_HARNESS = r"""
import builtins
import os
import sys

program = sys.stdin.read()
sys.stdin.close()

def audit(event, args):
    if (
        event.startswith("socket.")
        or event.startswith("subprocess.")
        or event in {
            "os.system", "os.exec", "os.posix_spawn", "os.fork",
            "ctypes.dlopen", "ctypes.dlsym", "ctypes.dlsym/handle",
        }
    ):
        raise PermissionError("sandbox denied operation")

sys.addaudithook(audit)
builtins.exit = None
builtins.quit = None
os.environ.clear()
os.environ.update({
    "LANG": "C.UTF-8",
    "LC_ALL": "C.UTF-8",
    "OMP_NUM_THREADS": "1",
    "PYTHONHASHSEED": "0",
})
exec(compile(program, "<candidate>", "exec"), {})
"""


def _limits() -> None:
    resource.setrlimit(resource.RLIMIT_CPU, (6, 6))
    resource.setrlimit(resource.RLIMIT_AS, (_MEMORY_BYTES, _MEMORY_BYTES))
    resource.setrlimit(resource.RLIMIT_DATA, (_MEMORY_BYTES, _MEMORY_BYTES))
    resource.setrlimit(resource.RLIMIT_STACK, (64 * 1024**2, 64 * 1024**2))
    resource.setrlimit(resource.RLIMIT_FSIZE, (_OUTPUT_BYTES, _OUTPUT_BYTES))
    resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))
    resource.setrlimit(resource.RLIMIT_NPROC, (64, 64))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def _audit_path() -> Path | None:
    value = os.environ.get("ACCEPTMOE_CODE_EXECUTION_AUDIT")
    return Path(value) if value else None


def _append_audit(row: dict) -> None:
    path = _audit_path()
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        handle.write(json.dumps(row, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _sandbox_paths() -> tuple[Path, Path]:
    sandbox = Path(
        os.environ.get("ACCEPTMOE_CODE_SANDBOX_BIN")
        or shutil.which("bwrap")
        or ""
    )
    python = Path(
        os.environ.get("ACCEPTMOE_CODE_SANDBOX_PYTHON", "/usr/bin/python3")
    )
    if not sandbox.is_file() or not os.access(sandbox, os.X_OK):
        raise RuntimeError("Bubblewrap (bwrap) is required for code evaluation")
    if not python.is_file() or not os.access(python, os.X_OK):
        raise RuntimeError("ACCEPTMOE_CODE_SANDBOX_PYTHON is not executable")
    return sandbox, python


def _command(sandbox: Path, python: Path) -> list[str]:
    command = [
        str(sandbox),
        "--die-with-parent", "--new-session", "--unshare-all",
        "--proc", "/proc", "--dev", "/dev", "--size", str(64 * 1024**2), "--tmpfs", "/tmp",
        "--dir", "/home", "--chdir", "/tmp", "--clearenv",
        "--setenv", "LANG", "C.UTF-8",
        "--setenv", "LC_ALL", "C.UTF-8",
        "--setenv", "PYTHONDONTWRITEBYTECODE", "1",
        "--setenv", "PYTHONHASHSEED", "0",
        "--setenv", "PYTHONNOUSERSITE", "1",
    ]
    for root in ("/usr", "/lib", "/lib64"):
        if Path(root).exists():
            command += ["--ro-bind", root, root]
    command += [str(python), "-I", "-B", "-c", _HARNESS]
    return command


def preflight() -> dict:
    """Prove that the sandbox can run Python and cannot read the host cwd."""
    sandbox, python = _sandbox_paths()
    marker = "import pathlib\nassert not pathlib.Path('/etc/passwd').exists()\n"
    completed = subprocess.run(
        _command(sandbox, python),
        input=marker.encode(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        preexec_fn=_limits,
        timeout=_TIMEOUT_SECONDS,
        check=False,
    )
    if completed.returncode != 0:
        diagnostic = completed.stderr.decode("utf-8", errors="replace")[-512:]
        raise RuntimeError(f"Bubblewrap preflight failed: {diagnostic}")
    return {
        "pass": True,
        "sandbox": "bubblewrap",
        "binary_sha256": hashlib.sha256(sandbox.read_bytes()).hexdigest(),
        "python": str(python),
        "network": "unshared",
        "host_filesystem": "not_mounted",
    }


def _run(program: str) -> bool:
    started = time.monotonic()
    row = {
        "schema": 1,
        "program_sha256": hashlib.sha256(program.encode()).hexdigest(),
        "sandbox": "bubblewrap",
        "network": "unshared",
        "filesystem": "minimal_read_only_runtime_plus_ephemeral_tmp",
        "timeout_seconds": _TIMEOUT_SECONDS,
        "memory_bytes": _MEMORY_BYTES,
    }
    try:
        sandbox, python = _sandbox_paths()
        with tempfile.TemporaryFile() as output:
            completed = subprocess.run(
                _command(sandbox, python),
                input=program.encode(),
                stdout=output,
                stderr=output,
                preexec_fn=_limits,
                timeout=_TIMEOUT_SECONDS,
                check=False,
            )
            output.seek(0)
            diagnostic = output.read(_OUTPUT_BYTES)
        row["output_sha256"] = hashlib.sha256(diagnostic).hexdigest()
        row["returncode"] = completed.returncode
        passed = completed.returncode == 0
        row["status"] = "passed" if passed else "failed"
        if not passed:
            row["diagnostic"] = diagnostic.decode(
                "utf-8", errors="replace"
            )[-1024:]
    except subprocess.TimeoutExpired:
        passed = False
        row["status"] = "timed_out"
    except BaseException as exc:
        passed = False
        row["status"] = f"sandbox_error:{type(exc).__name__}"
        row["error"] = str(exc)[:512]
    row["passed"] = passed
    row["duration_seconds"] = round(time.monotonic() - started, 6)
    _append_audit(row)
    return passed


def _normalise(
    references: Union[str, list[str]],
    predictions: Union[str, list[list[str]]],
) -> tuple[list[str], list[list[str]]]:
    refs = [references] if isinstance(references, str) else list(references)
    if isinstance(predictions, str):
        preds = [[predictions]]
    else:
        values = list(predictions)
        preds = (
            [[item] for item in values]
            if values and isinstance(values[0], str)
            else [list(item) for item in values]
        )
    if len(refs) != len(preds):
        raise ValueError("reference/prediction length mismatch")
    return refs, preds


def sandbox_pass_at_k(
    references: list[str],
    predictions: list[list[str]],
    k: Iterable[int] | int | None = None,
):
    ks = [k] if isinstance(k, int) else list(k or [])
    if ks != [1]:
        raise ValueError("frozen protocol permits k=[1] only")
    refs, preds = _normalise(references, predictions)
    if any(len(candidates) != 1 for candidates in preds):
        raise ValueError("frozen greedy protocol requires one candidate per document")
    scores = [
        float(_run(candidate + "\n" + reference))
        for reference, (candidate,) in zip(refs, preds)
    ]
    return {"pass@1": sum(scores) / len(scores) if scores else 0.0}


def sandbox_pass_at_1(
    references: Union[str, list[str]],
    predictions: Union[str, list[list[str]]],
) -> float:
    refs, preds = _normalise(references, predictions)
    if any(len(candidates) != 1 for candidates in preds):
        raise ValueError("frozen greedy protocol requires one candidate per document")
    scores = [
        float(_run(candidate + "\n" + reference))
        for reference, (candidate,) in zip(refs, preds)
    ]
    return sum(scores) / len(scores) if scores else 0.0
