#!/usr/bin/env python3
"""Measure public Quint fixtures with identical simulation budgets. No third-party dependencies."""
import argparse
import hashlib
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from quint_kova import __version__
from quint_kova.cache import probe_toolchain
from quint_kova.itf import parse_quint_sim_output

FIXTURES = {"counter_record": 10000, "sum_variants": 10000, "multi_mod_app": 5000,
            "powerset_maps": 5000, "bounded_collections": 5000}
SEED, STEPS = "0x4567", 30
MODES = ("typescript_cli", "rust_cli", "kova_cold_cli", "kova_cached_cli", "kova_binary")


def run(argv):
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    start = time.perf_counter_ns()
    proc = subprocess.run(argv, cwd=ROOT, env=env, text=True, capture_output=True, timeout=300)
    ms = (time.perf_counter_ns() - start) / 1e6
    if proc.returncode:
        raise RuntimeError(f"{Path(argv[0]).name} failed ({proc.returncode}):\n{proc.stdout}{proc.stderr}")
    return ms, proc.stdout + proc.stderr


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cpu_model():
    if platform.system() == "Darwin":
        result = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True)
        if result.returncode == 0:
            return result.stdout.strip()
    return platform.processor() or None


def measurement(model, samples, rep, mode, cache, artifact, quint, kova):
    common = [f"--max-samples={samples}", f"--max-steps={STEPS}", f"--seed={SEED}"]
    if mode in MODES[:2]:
        args = [quint, "run", str(model), "--invariant=inv_all", "--verbosity=1", *common]
        args += ["--backend=rust", "--n-threads=1"] if mode == "rust_cli" else ["--backend=typescript"]
        ms, stdout = run(args)
        result = parse_quint_sim_output(stdout)
        if not result["ok"]:
            raise RuntimeError(f"{mode}: no successful simulation verdict: {stdout}")
        evidence = {"verdict": "no_violation", "reported_engine_ms": result["engine_ms"]}
    else:
        if mode == "kova_binary":
            args = [artifact, *common]
        else:
            sim_cache = cache if mode == "kova_cached_cli" else cache.parent / f"cold-{rep}"
            if mode == "kova_cold_cli" and sim_cache.exists():
                raise RuntimeError("Cold cache unexpectedly exists")
            args = [sys.executable, "-m", "quint_kova.runner", "sim", str(model),
                    f"--quint-bin={quint}", f"--kova-bin={kova}", "--invariant=inv_all",
                    f"--cache-dir={sim_cache}", *common]
        ms, stdout = run(args)
        m = re.search(r"^traces=(\d+) steps=(\d+) attempts=(\d+) digest=(\d+) ", stdout, re.M)
        if not m or int(m[1]) != samples:
            raise RuntimeError(f"{mode}: unexpected sample count: {stdout}")
        evidence = {"verdict": "no_violation", "traces": int(m[1]), "steps": int(m[2]), "digest": m[4]}
    return {"mode": mode, "repetition": rep + 1, "wall_ms": round(ms, 3), **evidence}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rounds", default=3, type=int, help="timed repetitions per fixture and mode")
    p.add_argument("--output", type=Path, required=True, help="new JSON output file")
    p.add_argument("--smoke", action="store_true", help="one fixture, ten traces; not a publishable benchmark")
    p.add_argument("--kova-only", action="store_true", help="time only the three Kova modes")
    p.add_argument("--expect-kova-sha256", metavar="HASH", help="refuse to run a different compiler binary")
    opts = p.parse_args()
    if opts.rounds < 1 or opts.output.exists():
        p.error("choose positive rounds and a new output file")
    tools = probe_toolchain(ROOT)
    quint, kova = tools.quint_bin, tools.kova_bin
    if opts.expect_kova_sha256 and opts.expect_kova_sha256.lower() != tools.kova_bin_sha:
        p.error("Kova compiler SHA-256 does not match --expect-kova-sha256")
    modes = MODES[2:] if opts.kova_only else MODES
    fixtures = {"counter_record": 10} if opts.smoke else FIXTURES
    # Provision Rust evaluator (may download on first use) outside the timed rounds.
    if not opts.kova_only:
        _, warmup = run([quint, "run", "tests/fixtures/counter_record.qnt", "--backend=rust", "--n-threads=1",
                         "--invariant=inv_all", "--max-samples=1", "--max-steps=1", "--verbosity=1"])
        if not parse_quint_sim_output(warmup)["ok"]:
            raise RuntimeError("Rust preflight did not report a successful verdict")
    data = {"source_commit": run(["git", "rev-parse", "HEAD"])[1].strip(),
            "host": {"os": platform.system(), "version": platform.mac_ver()[0] or platform.release(),
                     "arch": platform.machine(), "cpu": cpu_model()},
            "runner_sha256": sha(Path(__file__)), "quint_kova": __version__,
            "quint": tools.quint_version, "quint_frontend_sha256": tools.quint_identity_sha,
            "kova": tools.kova_version, "kova_sha256": tools.kova_bin_sha,
            "node": run(["node", "--version"])[1].strip(), "python": platform.python_version(),
            "profile": "release", "invariant": "inv_all", "seed": SEED, "max_steps": STEPS,
            "rust_threads": 1, "rounds": opts.rounds, "smoke": opts.smoke, "modes": list(modes),
            "fixture_sha256": {f.name: sha(f) for f in sorted((ROOT / "tests/fixtures").glob("*.qnt"))},
            "fixtures": {}}
    with tempfile.TemporaryDirectory(prefix="quint-kova-benchmark-") as tmp:
        for i, (name, samples) in enumerate(fixtures.items()):
            model = ROOT / "tests/fixtures" / f"{name}.qnt"
            cache = Path(tmp) / name / "prebuilt"
            compile_args = [sys.executable, "-m", "quint_kova.runner", "compile", str(model),
                            f"--quint-bin={quint}", f"--kova-bin={kova}", f"--cache-dir={cache}", "--invariant=inv_all"]
            build = json.loads(run(compile_args)[1])
            hit = json.loads(run(compile_args)[1])
            if build["cache_hit"] or not hit["cache_hit"] or build["cache_key"] != hit["cache_key"]:
                raise RuntimeError("Cache precondition failed")
            artifact = Path(build["binary"])
            measurements = []
            for rep in range(opts.rounds):
                off = (i + rep) % len(modes)
                for mode in modes[off:] + modes[:off]:
                    measurements.append(measurement(model, samples, rep, mode, cache, artifact, quint, kova))
            if len({row["digest"] for row in measurements if "digest" in row}) != 1:
                raise RuntimeError(f"Kova modes disagreed for {name}")
            data["fixtures"][name] = {
                "max_samples": samples, "native_binary_bytes": artifact.stat().st_size,
                "measurements": measurements,
                "median_wall_ms": {m: statistics.median(r["wall_ms"] for r in measurements if r["mode"] == m)
                                   for m in modes}}
            print(f"{name}: {len(measurements)} valid runs", flush=True)
    data["sum_median_wall_ms"] = {
        m: round(sum(f["median_wall_ms"][m] for f in data["fixtures"].values()), 3) for m in modes}
    with opts.output.open("x", encoding="utf-8") as file:
        json.dump(data, file, indent=2)
        file.write("\n")


if __name__ == "__main__":
    main()
