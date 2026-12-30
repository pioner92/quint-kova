"""Atomic, concurrency-safe binary cache for Quint -> Kova native executables.

Caches ONLY the compiled native binary and lowering metadata (NEVER test/sim verdicts).
Cache key includes:
  1. Exact source file + full transitive .qnt import closure SHA-256
  2. Quint CLI version and package/binary SHA-256
  3. Lowering engine version + SHA-256 of all scripts/quint_kova/*.py and flatten_quint.mjs
  4. Semantics version, main module, invariant spec, observations, test_match, scheduler,
     normalized bounds (incl. adaptive container cap budget), and compile profile/flags
  5. Kova compiler binary SHA-256 and version string
  6. Host OS and architecture
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import pathlib
import platform
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from typing import Any

from . import (
    CACHE_SCHEMA_VERSION,
    DEFAULT_INNER_LIST_CAP,
    DEFAULT_INNER_SET_CAP,
    DEFAULT_LIST_CAP,
    DEFAULT_MAP_CAP,
    DEFAULT_MAX_CONTAINER_BYTES,
    DEFAULT_MAX_DEADLOCK_RETRIES,
    DEFAULT_MAX_PLANS,
    DEFAULT_NESTED_MAP_CAP,
    DEFAULT_SET_CAP,
    LOWERING_VERSION,
    SEMANTICS_VERSION,
)
from .emit import CodeEmitter
from .lower import lower_typed_ast
from .types import LoweringError, Unsupported

_DECL_STOP_WORDS = frozenset({
    "module",
    "var",
    "val",
    "pure",
    "def",
    "action",
    "run",
    "const",
    "type",
    "assume",
    "invariant",
    "import",
    "export",
    "instance",
})


class CacheError(Exception):
    """Raised on cache corruption, toolchain error, or build failure."""


class CancelledError(Exception):
    """Raised when SIGINT/SIGTERM interrupts compilation or execution."""


class ActiveChildGuard:
    """Thread-safe tracker of active child process groups and temp dirs for clean cancellation."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.procs: set[subprocess.Popen[Any]] = set()
        self.temp_dirs: set[pathlib.Path] = set()
        self.cancelled = False

    def add_proc(self, p: subprocess.Popen[Any]) -> None:
        with self._lock:
            self.procs.add(p)

    def remove_proc(self, p: subprocess.Popen[Any]) -> None:
        with self._lock:
            self.procs.discard(p)

    def add_temp_dir(self, d: pathlib.Path) -> None:
        with self._lock:
            self.temp_dirs.add(d)

    def remove_temp_dir(self, d: pathlib.Path) -> None:
        with self._lock:
            self.temp_dirs.discard(d)

    def signal_cancel(self) -> None:
        self.cancelled = True
        for p in list(self.procs):
            if p.returncode is None:
                try:
                    os.killpg(p.pid, signal.SIGTERM)
                except OSError:
                    pass
        for td in list(self.temp_dirs):
            shutil.rmtree(td, ignore_errors=True)


_GUARD = ActiveChildGuard()


def register_temp_dir(path: pathlib.Path) -> None:
    _GUARD.add_temp_dir(path)


def unregister_temp_dir(path: pathlib.Path) -> None:
    _GUARD.remove_temp_dir(path)


def install_signal_handlers() -> None:
    def _handle(signum: int, _frame: Any) -> None:
        _GUARD.signal_cancel()
        raise CancelledError(f"interrupted by signal {signum}")

    for sig in (signal.SIGINT, signal.SIGTERM):
        if signal.getsignal(sig) is not signal.SIG_IGN:
            signal.signal(sig, _handle)


def run_managed(
    cmd: list[str],
    cwd: pathlib.Path | None = None,
    env: dict[str, str] | None = None,
    timeout: float | None = None,
) -> dict[str, Any]:
    """Run a child command in its own process group with wait4 wall/CPU/RSS accounting."""
    if _GUARD.cancelled:
        raise CancelledError("cancelled before launch")
    t0 = time.perf_counter_ns()
    p = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    _GUARD.add_proc(p)
    timed_out = threading.Event()
    timer: threading.Timer | None = None

    def _on_timeout() -> None:
        timed_out.set()
        if p.returncode is None:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except OSError:
                pass

    if timeout is not None and timeout > 0:
        timer = threading.Timer(timeout, _on_timeout)
        timer.daemon = True
        timer.start()

    try:
        assert p.stdout is not None
        out = p.stdout.read()
        p.stdout.close()
        _, status, usage = os.wait4(p.pid, 0)
        rc = os.waitstatus_to_exitcode(status)
        p.returncode = rc
    except BaseException:
        if p.stdout is not None:
            try:
                p.stdout.close()
            except OSError:
                pass
        if p.returncode is None:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except OSError:
                pass
            try:
                p.wait(timeout=1.0)
            except Exception:
                pass
        raise
    finally:
        if timer is not None:
            timer.cancel()
        _GUARD.remove_proc(p)

    if timed_out.is_set():
        raise CacheError(f"command timed out after {timeout}s: {' '.join(cmd[:4])}")
    if _GUARD.cancelled:
        raise CancelledError("cancelled during command execution")
    wall_ms = (time.perf_counter_ns() - t0) / 1e6
    rss_div = 1048576.0 if platform.system() == "Darwin" else 1024.0
    return {
        "cmd": cmd,
        "rc": rc,
        "out": out.decode("utf-8", errors="replace"),
        "wall_ms": wall_ms,
        "cpu_ms": (usage.ru_utime + usage.ru_stime) * 1000.0,
        "rss_mib": usage.ru_maxrss / rss_div,
    }


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def resolve_quint_bin(
    search_root: pathlib.Path | None = None,
    explicit: str | pathlib.Path | None = None,
) -> pathlib.Path:
    if explicit:
        p = pathlib.Path(explicit)
        if p.is_file():
            return p.resolve()
        raise CacheError(f"--quint-bin does not exist: {explicit}")
    env_bin = os.environ.get("QUINT_BIN")
    if env_bin:
        p = pathlib.Path(env_bin)
        if p.is_file():
            return p.resolve()
        raise CacheError(f"QUINT_BIN does not exist: {env_bin}")
    candidates: list[pathlib.Path] = []
    if search_root is not None:
        candidates.append(search_root / "node_modules/.bin/quint")
    candidates.append(pathlib.Path.cwd() / "node_modules/.bin/quint")
    for local in candidates:
        if local.exists():
            return local.resolve()
    found = shutil.which("quint")
    if found:
        return pathlib.Path(found).resolve()
    raise CacheError("quint binary not found (set QUINT_BIN, pass --quint-bin, or install @informalsystems/quint)")


def resolve_quint_dist(quint_bin: pathlib.Path) -> pathlib.Path:
    """Locate @informalsystems/quint/dist/src relative to realpath(quint_bin)."""
    q_real = quint_bin.resolve()
    for anc in (q_real.parent, q_real.parent.parent, q_real.parent.parent.parent):
        cand = anc / "dist/src"
        if (cand / "cliCommands.js").is_file():
            return cand
        cand2 = anc / "src"
        if (cand2 / "cliCommands.js").is_file():
            return cand2
    raise CacheError(f"could not locate @informalsystems/quint/dist/src from {quint_bin}")


def resolve_kova_bin(explicit: str | pathlib.Path | None = None) -> pathlib.Path:
    if explicit:
        p = pathlib.Path(explicit)
        if p.is_file():
            return p.resolve()
        raise CacheError(f"--kova-bin does not exist: {explicit}")
    for var in ("KOVA_BIN", "QUINT_KOVA_BIN"):
        env_bin = os.environ.get(var)
        if env_bin:
            p = pathlib.Path(env_bin)
            if p.is_file():
                return p.resolve()
            raise CacheError(f"{var} does not exist: {env_bin}")
    for name in ("kova_proved", "kova"):
        found = shutil.which(name)
        if found:
            return pathlib.Path(found).resolve()
    raise CacheError("kova compiler not found in PATH (set KOVA_BIN or pass --kova-bin)")


def default_cache_dir() -> pathlib.Path:
    env_dir = os.environ.get("QUINT_KOVA_CACHE_DIR")
    if env_dir:
        return pathlib.Path(env_dir)
    base = os.environ.get("XDG_CACHE_HOME") or str(pathlib.Path.home() / ".cache")
    return pathlib.Path(base) / "quint-kova"


def ensure_cache_dir(cache_dir: pathlib.Path) -> None:
    (cache_dir / "entries").mkdir(parents=True, exist_ok=True)
    (cache_dir / "locks").mkdir(parents=True, exist_ok=True)
    (cache_dir / "tmp").mkdir(parents=True, exist_ok=True)
    tag = cache_dir / "CACHEDIR.TAG"
    if not tag.exists():
        tag.write_text(
            "Signature: 8a477f597d28d172789f06886806bc55\n"
            "# quint-kova compiled binary cache.\n",
            "utf-8",
        )


def _tokenize_quint_source(text: str) -> list[tuple[str, str]]:
    """Lex Quint source skipping // comments, /* */ comments, and decoding \"...\" strings."""
    tokens: list[tuple[str, str]] = []
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if ch.isspace():
            i += 1
            continue
        if ch == "/" and nxt == "/":
            i += 2
            while i < n and text[i] != "\n":
                i += 1
            continue
        if ch == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (text[i] == "*" and text[i + 1] == "/"):
                i += 1
            i = min(n, i + 2)
            continue
        if ch == '"':
            i += 1
            chars: list[str] = []
            while i < n and text[i] != '"':
                if text[i] == "\\" and i + 1 < n:
                    esc = text[i + 1]
                    if esc == "n":
                        chars.append("\n")
                    elif esc == "t":
                        chars.append("\t")
                    elif esc == "r":
                        chars.append("\r")
                    else:
                        chars.append(esc)
                    i += 2
                else:
                    chars.append(text[i])
                    i += 1
            if i < n and text[i] == '"':
                i += 1
            tokens.append(("str", "".join(chars)))
            continue
        if ch.isalpha() or ch == "_":
            j = i + 1
            while j < n and (text[j].isalnum() or text[j] == "_"):
                j += 1
            tokens.append(("id", text[i:j]))
            i = j
            continue
        tokens.append(("punct", ch))
        i += 1
    return tokens


def _extract_quint_import_paths(text: str) -> list[str]:
    """Extract relative `from \"...\"` paths from import/export declarations outside comments/strings."""
    toks = _tokenize_quint_source(text)
    paths: list[str] = []
    n = len(toks)
    i = 0
    while i < n:
        kind, val = toks[i]
        if kind == "id" and val in ("import", "export"):
            j = i + 1
            pdepth = 0
            while j < n:
                jk, jv = toks[j]
                if jk == "punct":
                    if jv == "(":
                        pdepth += 1
                    elif jv == ")" and pdepth > 0:
                        pdepth -= 1
                    elif pdepth == 0 and jv in ("{", "}", ";"):
                        break
                elif pdepth == 0 and jk == "id":
                    if jv == "from" and j + 1 < n and toks[j + 1][0] == "str":
                        paths.append(toks[j + 1][1])
                        j += 1
                        break
                    if jv in _DECL_STOP_WORDS:
                        j -= 1
                        break
                j += 1
            i = j + 1
        else:
            i += 1
    return paths


def collect_source_closure(model_path: pathlib.Path) -> list[tuple[str, str]]:
    """Resolve model + transitive relative .qnt imports and hash each file."""
    root_dir = model_path.resolve().parent
    visited: dict[pathlib.Path, str] = {}
    stack = [model_path.resolve()]
    while stack:
        cur = stack.pop()
        if cur in visited:
            continue
        if not cur.is_file():
            raise CacheError(f"missing Quint source file in import closure: {cur}")
        visited[cur] = sha256_file(cur)
        for rel in _extract_quint_import_paths(cur.read_text("utf-8")):
            cand = (cur.parent / rel).resolve()
            if not cand.is_file() and not cand.name.endswith(".qnt"):
                cand = (cand.parent / (cand.name + ".qnt")).resolve()
            if not cand.is_file():
                raise CacheError(f"unresolved Quint import {rel!r} from {cur}")
            if cand not in visited:
                stack.append(cand)
    entries: list[tuple[str, str]] = []
    for p, digest in sorted(visited.items(), key=lambda kv: str(kv[0])):
        label = pathlib.PurePosixPath(os.path.relpath(p, root_dir).replace(os.sep, "/")).as_posix()
        entries.append((label, digest))
    return sorted(entries)


def hash_lowering_sources() -> list[tuple[str, str]]:
    pkg_dir = pathlib.Path(__file__).resolve().parent
    files = sorted(
        p for p in list(pkg_dir.glob("*.py")) + list(pkg_dir.glob("*.mjs"))
        if not p.name.startswith("test_") and p.name != "bench.py"
    )
    return [(p.name, sha256_file(p)) for p in files]


@dataclass(frozen=True)
class ToolchainIdentity:
    quint_bin: pathlib.Path
    quint_version: str
    quint_identity_sha: str
    kova_bin: pathlib.Path
    kova_version: str
    kova_bin_sha: str
    host_arch: str


def probe_toolchain(
    search_root: pathlib.Path | None = None,
    *,
    quint_bin: str | pathlib.Path | None = None,
    kova_bin: str | pathlib.Path | None = None,
) -> ToolchainIdentity:
    qbin = resolve_quint_bin(search_root, explicit=quint_bin)
    kbin = resolve_kova_bin(explicit=kova_bin)
    k_ver_res = run_managed([str(kbin), "--version"])
    if k_ver_res["rc"] != 0:
        raise CacheError(f"kova --version failed: {k_ver_res['out']}")

    q_real = qbin.resolve()
    q_hasher = hashlib.sha256()
    q_hasher.update(sha256_file(q_real).encode())
    pkg_json: pathlib.Path | None = None
    for anc in (q_real.parent, q_real.parent.parent, q_real.parent.parent.parent):
        cand = anc / "package.json"
        if cand.is_file():
            pkg_json = cand
            break

    q_version: str | None = None
    if pkg_json is not None:
        q_hasher.update(sha256_file(pkg_json).encode())
        try:
            pkg_data = json.loads(pkg_json.read_text("utf-8"))
            if isinstance(pkg_data.get("version"), str) and "quint" in str(pkg_data.get("name", "")):
                q_version = pkg_data["version"].strip()
        except (OSError, json.JSONDecodeError):
            pass
        dist_src = pkg_json.parent / "dist/src"
        if dist_src.is_dir():
            for sub in (
                dist_src / "cliCommands.js",
                dist_src / "types",
                dist_src / "parsing",
                dist_src / "flattening",
            ):
                if sub.is_file():
                    q_hasher.update(sha256_file(sub).encode())
                elif sub.is_dir():
                    for jsf in sorted(sub.glob("*.js")):
                        q_hasher.update(jsf.name.encode())
                        q_hasher.update(sha256_file(jsf).encode())
    if not q_version:
        q_ver_res = run_managed([str(qbin), "--version"])
        if q_ver_res["rc"] != 0:
            raise CacheError(f"quint --version failed: {q_ver_res['out']}")
        q_version = q_ver_res["out"].strip()

    arch = os.environ.get("QUINT_KOVA_ARCH_OVERRIDE") or f"{platform.system()}-{platform.machine()}"
    return ToolchainIdentity(
        quint_bin=qbin,
        quint_version=q_version,
        quint_identity_sha=q_hasher.hexdigest(),
        kova_bin=kbin,
        kova_version=k_ver_res["out"].strip(),
        kova_bin_sha=sha256_file(kbin),
        host_arch=arch,
    )


def _compiler_env_fingerprint() -> dict[str, str]:
    keys = ("CC", "CFLAGS", "LDFLAGS", "SDKROOT", "MACOSX_DEPLOYMENT_TARGET")
    out: dict[str, str] = {}
    for k in keys:
        if k in os.environ:
            out[k] = os.environ[k]
    for k, v in sorted(os.environ.items()):
        if k.startswith("KOVA_"):
            out[k] = v
    return out


def _normalize_bounds(bounds: dict[str, int] | None = None) -> dict[str, int]:
    """Normalize partial or omitted bounds dicts with consistent defaults for cache keys and builds."""
    b: dict[str, int] = {
        "set_cap": DEFAULT_SET_CAP,
        "list_cap": DEFAULT_LIST_CAP,
        "map_cap": DEFAULT_MAP_CAP,
        "nested_map_cap": DEFAULT_NESTED_MAP_CAP,
        "inner_set_cap": DEFAULT_INNER_SET_CAP,
        "inner_list_cap": DEFAULT_INNER_LIST_CAP,
        "max_container_bytes": DEFAULT_MAX_CONTAINER_BYTES,
        "max_plans": DEFAULT_MAX_PLANS,
        "max_deadlock_retries": DEFAULT_MAX_DEADLOCK_RETRIES,
    }
    if bounds:
        b.update(bounds)
        if "inner_set_cap" not in bounds:
            b["inner_set_cap"] = min(b["inner_set_cap"], b["set_cap"])
        if "inner_list_cap" not in bounds:
            b["inner_list_cap"] = min(b["inner_list_cap"], b["list_cap"])
    return b


def compute_cache_key(
    model_path: pathlib.Path,
    toolchain: ToolchainIdentity,
    compile_profile: str = "release",
    invariant_name: str = "inv_all",
    extra_kova_flags: tuple[str, ...] = (),
    bounds: dict[str, int] | None = None,
    source_closure: list[tuple[str, str]] | None = None,
    main_module: str | None = None,
    observations: tuple[str, ...] = (),
    test_match: str = "^test_",
    scheduler: str = "hierarchical",
    retain_imported_runs: bool = False,
    set_fold_order: str = "strict",
    include_tests: bool = True,
    int_width: int | None = None,
) -> tuple[str, dict[str, Any]]:
    b = _normalize_bounds(bounds)
    closure = source_closure if source_closure is not None else collect_source_closure(model_path)
    key_obj: dict[str, Any] = {
        "cache_schema": CACHE_SCHEMA_VERSION,
        "lowering_version": LOWERING_VERSION,
        "semantics_version": SEMANTICS_VERSION,
        "main_module": main_module,
        "invariant_name": invariant_name,
        "observations": list(observations),
        "test_match": test_match,
        "scheduler": scheduler,
        "retain_imported_runs": retain_imported_runs,
        "set_fold_order": set_fold_order,
        "include_tests": include_tests,
        "int_width": int_width,
        "compile_profile": compile_profile,
        "extra_kova_flags": list(extra_kova_flags),
        "bounds": b,
        "source_closure": closure,
        "quint_version": toolchain.quint_version,
        "quint_identity_sha": toolchain.quint_identity_sha,
        "kova_version": toolchain.kova_version,
        "kova_bin_sha": toolchain.kova_bin_sha,
        "lowering_sources": hash_lowering_sources(),
        "compiler_env": _compiler_env_fingerprint(),
        "host_arch": toolchain.host_arch,
    }
    canonical = json.dumps(key_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest(), key_obj


@dataclass
class CompiledArtifact:
    cache_key: str
    cache_hit: bool
    binary_path: pathlib.Path
    meta_path: pathlib.Path
    meta: dict[str, Any]
    timings_ms: dict[str, float]
    key_inputs: dict[str, Any]


def _verify_cached_entry(entry_dir: pathlib.Path, expected_key: str) -> tuple[pathlib.Path, pathlib.Path, dict[str, Any]]:
    manifest_path = entry_dir / "manifest.json"
    bin_path = entry_dir / "model_bin"
    meta_path = entry_dir / "meta.json"
    if not (manifest_path.is_file() and bin_path.is_file() and meta_path.is_file()):
        raise CacheError(f"incomplete cache entry at {entry_dir}")
    manifest = json.loads(manifest_path.read_text("utf-8"))
    if manifest.get("cache_key") != expected_key:
        raise CacheError("cache manifest key mismatch")
    if sha256_file(bin_path) != manifest.get("binary_sha256"):
        raise CacheError(f"cache binary SHA-256 tamper detected in {entry_dir}")
    if sha256_file(meta_path) != manifest.get("meta_sha256"):
        raise CacheError(f"cache meta SHA-256 tamper detected in {entry_dir}")
    meta = json.loads(meta_path.read_text("utf-8"))
    return bin_path, meta_path, meta


def try_fetch_cached(
    model_path: pathlib.Path,
    toolchain: ToolchainIdentity,
    cache_dir: pathlib.Path,
    compile_profile: str = "release",
    invariant_name: str = "inv_all",
    extra_kova_flags: tuple[str, ...] = (),
    bounds: dict[str, int] | None = None,
    main_module: str | None = None,
    observations: tuple[str, ...] = (),
    test_match: str = "^test_",
    scheduler: str = "hierarchical",
    retain_imported_runs: bool = False,
    set_fold_order: str = "strict",
    include_tests: bool = True,
    int_width: int | None = None,
) -> CompiledArtifact | None:
    ensure_cache_dir(cache_dir)
    b = _normalize_bounds(bounds)
    cache_key, key_inputs = compute_cache_key(
        model_path,
        toolchain,
        compile_profile=compile_profile,
        invariant_name=invariant_name,
        extra_kova_flags=extra_kova_flags,
        bounds=b,
        main_module=main_module,
        observations=observations,
        test_match=test_match,
        scheduler=scheduler,
        retain_imported_runs=retain_imported_runs,
        set_fold_order=set_fold_order,
        include_tests=include_tests,
        int_width=int_width,
    )
    entry_dir = cache_dir / "entries" / cache_key
    if not entry_dir.is_dir():
        return None
    bin_path, meta_path, meta = _verify_cached_entry(entry_dir, cache_key)
    return CompiledArtifact(
        cache_key=cache_key,
        cache_hit=True,
        binary_path=bin_path,
        meta_path=meta_path,
        meta=meta,
        timings_ms={"lower_ms": 0.0, "format_ms": 0.0, "compile_ms": 0.0, "kova_test_ms": 0.0},
        key_inputs=key_inputs,
    )


def compile_or_fetch(
    model_path: pathlib.Path,
    ast_doc: dict[str, Any],
    toolchain: ToolchainIdentity,
    cache_dir: pathlib.Path,
    compile_profile: str = "release",
    invariant_name: str = "inv_all",
    extra_kova_flags: tuple[str, ...] = (),
    bounds: dict[str, int] | None = None,
    run_kova_tests: bool = False,
    expected_closure: list[tuple[str, str]] | None = None,
    main_module: str | None = None,
    observations: tuple[str, ...] = (),
    test_match: str = "^test_",
    scheduler: str = "hierarchical",
    retain_imported_runs: bool = False,
    set_fold_order: str = "strict",
    include_tests: bool = True,
    int_width: int | None = None,
) -> CompiledArtifact:
    """Lower, compile, and atomically publish the native Kova binary for a typed/flattened Quint AST."""
    ensure_cache_dir(cache_dir)
    b = _normalize_bounds(bounds)
    t_lower0 = time.perf_counter_ns()
    lowered = lower_typed_ast(
        ast_doc,
        invariant_name=invariant_name,
        max_plans=b["max_plans"],
        set_cap=b["set_cap"],
        observations=observations,
        test_match=test_match,
        set_fold_order=set_fold_order,
        include_tests=include_tests,
        int_width=int_width,
    )
    lower_ms = (time.perf_counter_ns() - t_lower0) / 1e6

    cur_closure = collect_source_closure(model_path)
    if expected_closure is not None and cur_closure != expected_closure:
        raise CacheError(f"source closure modified during typecheck for {model_path.name} (TOCTOU)")

    cache_key, key_inputs = compute_cache_key(
        model_path,
        toolchain,
        compile_profile=compile_profile,
        invariant_name=invariant_name,
        extra_kova_flags=extra_kova_flags,
        bounds=b,
        source_closure=cur_closure,
        main_module=main_module,
        observations=observations,
        test_match=test_match,
        scheduler=scheduler,
        retain_imported_runs=retain_imported_runs,
        set_fold_order=set_fold_order,
        include_tests=include_tests,
        int_width=int_width,
    )
    entry_dir = cache_dir / "entries" / cache_key
    lock_path = cache_dir / "locks" / f"{cache_key}.lock"

    if entry_dir.is_dir() and not run_kova_tests:
        bin_path, meta_path, meta = _verify_cached_entry(entry_dir, cache_key)
        return CompiledArtifact(
            cache_key=cache_key,
            cache_hit=True,
            binary_path=bin_path,
            meta_path=meta_path,
            meta=meta,
            timings_ms={"lower_ms": lower_ms, "format_ms": 0.0, "compile_ms": 0.0, "kova_test_ms": 0.0},
            key_inputs=key_inputs,
        )

    with lock_path.open("a+b") as lock_f:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
        try:
            already_cached = entry_dir.is_dir()
            if already_cached and not run_kova_tests:
                bin_path, meta_path, meta = _verify_cached_entry(entry_dir, cache_key)
                return CompiledArtifact(
                    cache_key=cache_key,
                    cache_hit=True,
                    binary_path=bin_path,
                    meta_path=meta_path,
                    meta=meta,
                    timings_ms={"lower_ms": lower_ms, "format_ms": 0.0, "compile_ms": 0.0, "kova_test_ms": 0.0},
                    key_inputs=key_inputs,
                )

            tmp_build = pathlib.Path(tempfile.mkdtemp(prefix=f"{cache_key[:12]}-", dir=cache_dir / "tmp"))
            _GUARD.add_temp_dir(tmp_build)
            try:
                pkg_dir = tmp_build / "pkg"
                out_dir = tmp_build / "out"
                stage_dir = tmp_build / "stage"
                out_dir.mkdir(parents=True, exist_ok=True)
                stage_dir.mkdir(parents=True, exist_ok=True)

                emitter = CodeEmitter(
                    lowered,
                    set_cap=b["set_cap"],
                    list_cap=b["list_cap"],
                    map_cap=b["map_cap"],
                    nested_map_cap=b["nested_map_cap"],
                    inner_set_cap=b["inner_set_cap"],
                    inner_list_cap=b["inner_list_cap"],
                    max_container_bytes=b["max_container_bytes"],
                    max_deadlock_retries=b["max_deadlock_retries"],
                )
                emitter.emit_package(pkg_dir)

                fcmd = [str(toolchain.kova_bin), "check", "--no-cache", "."]
                fres = run_managed(fcmd, cwd=pkg_dir)
                if fres["rc"] != 0:
                    raise CacheError(f"kova check failed:\n{fres['out']}")

                kova_test_ms = 0.0
                if run_kova_tests:
                    tcmd = [str(toolchain.kova_bin), "test", "--no-cache"]
                    if compile_profile == "release":
                        tcmd.append("--release")
                    elif compile_profile == "sanitize":
                        tcmd.append("--sanitize")
                    tcmd.extend(extra_kova_flags)
                    tcmd.append(".")
                    tres = run_managed(tcmd, cwd=pkg_dir)
                    kova_test_ms = tres["wall_ms"]
                    if tres["rc"] != 0:
                        raise CacheError(f"kova test ({compile_profile}) failed:\n{tres['out']}")

                if already_cached:
                    bin_path, meta_path, meta = _verify_cached_entry(entry_dir, cache_key)
                    return CompiledArtifact(
                        cache_key=cache_key,
                        cache_hit=True,
                        binary_path=bin_path,
                        meta_path=meta_path,
                        meta=meta,
                        timings_ms={
                            "lower_ms": lower_ms,
                            "format_ms": fres["wall_ms"],
                            "compile_ms": 0.0,
                            "kova_test_ms": kova_test_ms,
                        },
                        key_inputs=key_inputs,
                    )

                bcmd = [str(toolchain.kova_bin), "build", "--no-cache", f"--out-dir={out_dir}"]
                if compile_profile == "release":
                    bcmd.append("--release")
                elif compile_profile == "sanitize":
                    bcmd.append("--sanitize")
                bcmd.extend(extra_kova_flags)
                bcmd.append(".")
                bres = run_managed(bcmd, cwd=pkg_dir)
                if bres["rc"] != 0:
                    raise CacheError(f"kova build ({compile_profile}) failed:\n{bres['out']}")

                safe_pkg = "".join(
                    ch if ch.isalnum() or ch == "_" else "_" for ch in lowered.module_name
                )
                built_bin = out_dir / f"{safe_pkg}_qk"
                if not built_bin.is_file():
                    cands = [p for p in out_dir.iterdir() if p.is_file() and os.access(p, os.X_OK)]
                    if len(cands) != 1:
                        raise CacheError(f"expected compiled binary in {out_dir}, found {cands}")
                    built_bin = cands[0]

                staged_bin = stage_dir / "model_bin"
                shutil.copy2(built_bin, staged_bin)
                os.chmod(staged_bin, 0o755)
                meta_dict = lowered.to_meta_dict()
                staged_meta = stage_dir / "meta.json"
                staged_meta.write_text(json.dumps(meta_dict, indent=2, sort_keys=True) + "\n", "utf-8")
                manifest = {
                    "cache_schema": CACHE_SCHEMA_VERSION,
                    "cache_key": cache_key,
                    "binary_sha256": sha256_file(staged_bin),
                    "meta_sha256": sha256_file(staged_meta),
                    "key_inputs": key_inputs,
                }
                (stage_dir / "manifest.json").write_text(
                    json.dumps(manifest, indent=2, sort_keys=True) + "\n", "utf-8"
                )

                if collect_source_closure(model_path) != cur_closure:
                    raise CacheError(f"source closure modified during compile for {model_path.name} (TOCTOU)")

                try:
                    os.rename(stage_dir, entry_dir)
                except OSError:
                    if not entry_dir.is_dir():
                        raise
                bin_path, meta_path, meta = _verify_cached_entry(entry_dir, cache_key)
                return CompiledArtifact(
                    cache_key=cache_key,
                    cache_hit=False,
                    binary_path=bin_path,
                    meta_path=meta_path,
                    meta=meta,
                    timings_ms={
                        "lower_ms": lower_ms,
                        "format_ms": fres["wall_ms"],
                        "compile_ms": fres["wall_ms"] + bres["wall_ms"],
                        "kova_test_ms": kova_test_ms,
                        "compile_cpu_ms": fres["cpu_ms"] + bres["cpu_ms"],
                        "compile_rss_mib": max(fres["rss_mib"], bres["rss_mib"]),
                    },
                    key_inputs=key_inputs,
                )
            finally:
                _GUARD.remove_temp_dir(tmp_build)
                shutil.rmtree(tmp_build, ignore_errors=True)
        finally:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)


def _needs_flatten(
    model_path: pathlib.Path,
    main_module: str | None = None,
    observations: tuple[str, ...] = (),
) -> bool:
    if main_module or observations:
        return True
    toks = _tokenize_quint_source(model_path.read_text("utf-8"))
    mod_count = 0
    for idx, (tk, tv) in enumerate(toks):
        if tk == "id" and tv in ("import", "export", "instance"):
            return True
        if (
            tk == "id"
            and tv == "module"
            and idx + 2 < len(toks)
            and toks[idx + 1][0] == "id"
            and toks[idx + 2] == ("punct", "{")
        ):
            mod_count += 1
            if mod_count > 1:
                return True
    return False


def typecheck_or_flatten_model_with_stats(
    model_path: pathlib.Path,
    toolchain: ToolchainIdentity,
    main_module: str | None = None,
    invariant_name: str = "inv_all",
    observations: tuple[str, ...] = (),
    retain_imported_runs: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run official Quint typecheck or official flattening with TOCTOU closure verification."""
    closure_before = collect_source_closure(model_path)
    use_flatten = _needs_flatten(model_path, main_module=main_module, observations=observations)
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="qk-tc-"))
    _GUARD.add_temp_dir(tmp)
    try:
        ast_out = tmp / f"{model_path.stem}.ast.json"
        if use_flatten:
            qdist = resolve_quint_dist(toolchain.quint_bin)
            flattener = pathlib.Path(__file__).resolve().parent / "flatten_quint.mjs"
            cmd = [
                "node",
                str(flattener),
                f"--quint-dist={qdist}",
                f"--input={model_path.resolve()}",
                f"--out={ast_out}",
            ]
            if main_module:
                cmd.append(f"--main={main_module}")
            if invariant_name:
                cmd.append(f"--invariant={invariant_name}")
            for obs in observations:
                cmd.append(f"--observation={obs}")
            if retain_imported_runs:
                cmd.append("--retain-imported-runs")
            res = run_managed(cmd)
        else:
            res = run_managed(
                [str(toolchain.quint_bin), "typecheck", str(model_path), "--out", str(ast_out)]
            )
        if res["rc"] != 0 or not ast_out.is_file():
            stage = "flatten" if use_flatten else "typecheck"
            raise CacheError(f"official Quint {stage} failed for {model_path.name}:\n{res['out']}")
        closure_after = collect_source_closure(model_path)
        if closure_after != closure_before:
            raise CacheError(f"source closure modified during typecheck for {model_path.name} (TOCTOU)")
        doc = json.loads(ast_out.read_text("utf-8"))
        return doc, {
            "wall_ms": res["wall_ms"],
            "cpu_ms": res["cpu_ms"],
            "rss_mib": res["rss_mib"],
            "closure": closure_after,
            "flattened": use_flatten,
        }
    finally:
        _GUARD.remove_temp_dir(tmp)
        shutil.rmtree(tmp, ignore_errors=True)


def typecheck_or_flatten_model(
    model_path: pathlib.Path,
    toolchain: ToolchainIdentity,
    main_module: str | None = None,
    invariant_name: str = "inv_all",
    observations: tuple[str, ...] = (),
    retain_imported_runs: bool = False,
) -> tuple[dict[str, Any], float]:
    doc, stats = typecheck_or_flatten_model_with_stats(
        model_path,
        toolchain,
        main_module=main_module,
        invariant_name=invariant_name,
        observations=observations,
        retain_imported_runs=retain_imported_runs,
    )
    return doc, stats["wall_ms"]


def typecheck_model(
    model_path: pathlib.Path,
    toolchain: ToolchainIdentity,
) -> tuple[dict[str, Any], float]:
    """Run official Quint typecheck (or flatten for multi-module specs) with TOCTOU verification."""
    return typecheck_or_flatten_model(
        model_path, toolchain, invariant_name="inv_all", retain_imported_runs=True
    )


def typecheck_model_with_stats(
    model_path: pathlib.Path,
    toolchain: ToolchainIdentity,
) -> tuple[dict[str, Any], dict[str, Any]]:
    return typecheck_or_flatten_model_with_stats(
        model_path, toolchain, invariant_name="inv_all", retain_imported_runs=True
    )


def fetch_or_build_model(
    model_path: pathlib.Path,
    toolchain: ToolchainIdentity,
    cache_dir: pathlib.Path,
    compile_profile: str = "release",
    invariant_name: str = "inv_all",
    extra_kova_flags: tuple[str, ...] = (),
    bounds: dict[str, int] | None = None,
    main_module: str | None = None,
    observations: tuple[str, ...] = (),
    test_match: str = "^test_",
    scheduler: str = "hierarchical",
    retain_imported_runs: bool = False,
    run_kova_tests: bool = False,
    set_fold_order: str = "strict",
    include_tests: bool = True,
    int_width: int | None = None,
) -> tuple[CompiledArtifact, float]:
    """Lock-deduplicated cold build / lock-free warm fetch."""
    b = _normalize_bounds(bounds)
    if not run_kova_tests:
        hit = try_fetch_cached(
            model_path,
            toolchain,
            cache_dir=cache_dir,
            compile_profile=compile_profile,
            invariant_name=invariant_name,
            extra_kova_flags=extra_kova_flags,
            bounds=b,
            main_module=main_module,
            observations=observations,
            test_match=test_match,
            scheduler=scheduler,
            retain_imported_runs=retain_imported_runs,
            set_fold_order=set_fold_order,
            include_tests=include_tests,
            int_width=int_width,
        )
        if hit is not None:
            return hit, 0.0

    ensure_cache_dir(cache_dir)
    cache_key, _ = compute_cache_key(
        model_path,
        toolchain,
        compile_profile=compile_profile,
        invariant_name=invariant_name,
        extra_kova_flags=extra_kova_flags,
        bounds=b,
        main_module=main_module,
        observations=observations,
        test_match=test_match,
        scheduler=scheduler,
        retain_imported_runs=retain_imported_runs,
        set_fold_order=set_fold_order,
        include_tests=include_tests,
        int_width=int_width,
    )
    tc_lock = cache_dir / "locks" / f"{cache_key}.tc.lock"
    with tc_lock.open("a+b") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            if not run_kova_tests:
                hit2 = try_fetch_cached(
                    model_path,
                    toolchain,
                    cache_dir=cache_dir,
                    compile_profile=compile_profile,
                    invariant_name=invariant_name,
                    extra_kova_flags=extra_kova_flags,
                    bounds=b,
                    main_module=main_module,
                    observations=observations,
                    test_match=test_match,
                    scheduler=scheduler,
                    retain_imported_runs=retain_imported_runs,
                    set_fold_order=set_fold_order,
                    include_tests=include_tests,
                    int_width=int_width,
                )
                if hit2 is not None:
                    return hit2, 0.0
            ast_doc, tc_stats = typecheck_or_flatten_model_with_stats(
                model_path,
                toolchain,
                main_module=main_module,
                invariant_name=invariant_name,
                observations=observations,
                retain_imported_runs=retain_imported_runs,
            )
            art = compile_or_fetch(
                model_path,
                ast_doc,
                toolchain,
                cache_dir=cache_dir,
                compile_profile=compile_profile,
                invariant_name=invariant_name,
                extra_kova_flags=extra_kova_flags,
                bounds=b,
                run_kova_tests=run_kova_tests,
                expected_closure=tc_stats["closure"],
                main_module=main_module,
                observations=observations,
                test_match=test_match,
                scheduler=scheduler,
                retain_imported_runs=retain_imported_runs,
                set_fold_order=set_fold_order,
                include_tests=include_tests,
                int_width=int_width,
            )
            return art, tc_stats["wall_ms"]
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
