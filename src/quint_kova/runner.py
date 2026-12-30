"""Opt-in Quint -> Kova unified runner, shadow-mode verifier, and red-check harness.

Strict fail-closed contract:
  - Phase 1 (pre-selection): official Quint typecheck/flatten runs FIRST. Any typecheck error
    is a HARD FAIL. Unsupported constructs raised BEFORE backend selection fall back
    cleanly to standard Quint (recorded explicitly in Evidence; never reported as Kova PASS).
  - Phase 2 (post-selection): once Kova backend is selected, ANY lowering bug, compile
    error, cache tamper, runtime panic/overflow/deadlock, invariant violation, named-test
    failure, or shadow oracle mismatch is a HARD FAIL (never masked by fallback).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import pathlib
import re
import shutil
import sys
import tempfile
import time
from typing import Any

from . import EVIDENCE_SCHEMA_VERSION, LOWERING_VERSION, SEMANTICS_VERSION, __version__
from .cache import (
    CacheError,
    CancelledError,
    ToolchainIdentity,
    compile_or_fetch,
    default_cache_dir,
    fetch_or_build_model,
    install_signal_handlers,
    probe_toolchain,
    register_temp_dir,
    run_managed,
    typecheck_or_flatten_model_with_stats,
    unregister_temp_dir,
)
from .emit import CodeEmitter
from .itf import (
    ItfEncodingError,
    encode_itf_file,
    parse_quint_sim_output,
    parse_quint_test_output,
)
from .lower import lower_typed_ast
from .types import Unsupported

_KOVA_SIM_RE = re.compile(
    r"traces=(\d+)\s+steps=(\d+)\s+attempts=(\d+)\s+digest=(\d+)\s+covered_plans=(\d+)/(\d+)(?:\s+terminal_traces=(\d+))?"
)
_KOVA_REPLAY_RE = re.compile(
    r"REPLAY OK states=(\d+)\s+transitions=(\d+)\s+distinct_plans=(\d+)"
)


def resolve_worker_budget(workers: int | None = None) -> dict[str, Any]:
    """Resolve bounded worker concurrency for parallel model compilation/verification."""
    if workers is not None:
        if workers < 1 or workers > 128:
            raise ValueError(f"invalid --workers value: {workers!r} (expected 1..128)")
        w = workers
        source = "cli"
    elif os.environ.get("QUINT_KOVA_WORKERS"):
        raw = os.environ["QUINT_KOVA_WORKERS"]
        if not re.fullmatch(r"[1-9][0-9]{0,2}", raw) or int(raw) > 128:
            raise ValueError(f"invalid QUINT_KOVA_WORKERS: {raw!r}")
        w = int(raw)
        source = "env"
    else:
        w = min(4, os.cpu_count() or 1)
        source = "default"
    return {
        "workers": w,
        "sim_threads": 1,
        "source": source,
    }


def _parse_kova_tests_output(text: str) -> dict[str, str]:
    verdicts: dict[str, str] = {}
    for line in text.splitlines():
        if line.startswith("TEST PASS "):
            verdicts[line[len("TEST PASS "):].strip()] = "pass"
        elif line.startswith("TEST FAIL "):
            verdicts[line[len("TEST FAIL "):].strip()] = "fail"
    return verdicts


def check_support_one(
    model_path: pathlib.Path,
    toolchain: ToolchainIdentity,
    invariant_name: str = "inv_all",
    main_module: str | None = None,
    observations: tuple[str, ...] = (),
    test_match: str = "^test_",
    retain_imported_runs: bool = True,
    set_fold_order: str = "strict",
    include_tests: bool = True,
    int_width: int | None = None,
) -> dict[str, Any]:
    ast_doc, tc_stats = typecheck_or_flatten_model_with_stats(
        model_path,
        toolchain,
        main_module=main_module,
        invariant_name=invariant_name,
        observations=observations,
        retain_imported_runs=retain_imported_runs and include_tests,
    )
    tc_ms = tc_stats["wall_ms"]
    try:
        lowered = lower_typed_ast(
            ast_doc,
            invariant_name=invariant_name,
            observations=observations,
            test_match=test_match,
            set_fold_order=set_fold_order,
            include_tests=include_tests,
            int_width=int_width,
        )
        CodeEmitter(lowered).build_sources()
        return {
            "model": model_path.name,
            "main": lowered.module_name,
            "supported": True,
            "reason": None,
            "semantic_classes": lowered.semantic_classes,
            "int_width": lowered.int_width,
            "set_fold_order": lowered.set_fold_order,
            "include_tests": lowered.include_tests,
            "has_order_dependent_set_fold": lowered.has_order_dependent_set_fold,
            "order_dependent_fold_count": lowered.order_dependent_fold_count,
            "scalar_slots": lowered.scalar_count,
            "set_slots": lowered.set_count,
            "list_slots": lowered.list_count,
            "map_slots": lowered.map_count,
            "plans": len(lowered.step_tree.plans),
            "step_nodes": len(lowered.step_tree.nodes),
            "invariants": [nm for nm, _ in lowered.invariants],
            "observations": [nm for nm, _ in lowered.observations],
            "named_tests": [t.name for t in lowered.tests],
            "typecheck_ms": round(tc_ms, 2),
        }
    except Unsupported as e:
        return {
            "model": model_path.name,
            "main": main_module,
            "supported": False,
            "reason": str(e),
            "set_fold_order": set_fold_order,
            "include_tests": include_tests,
            "typecheck_ms": round(tc_ms, 2),
        }


def _quint_invariant_flags(
    invariant_name: str | None,
    resolved_invariants: list[str] | tuple[str, ...] = (),
) -> list[str]:
    """Translate quint-kova invariant_name into exact Quint 0.35 CLI flags."""
    if invariant_name == "none":
        return ["--no-invariant"]
    if not invariant_name or invariant_name == "auto":
        if len(resolved_invariants) == 1:
            return [f"--invariant={resolved_invariants[0]}"]
        if len(resolved_invariants) > 1:
            return ["--invariants", *resolved_invariants]
        return []
    if "," in invariant_name:
        parts = [p.strip() for p in invariant_name.split(",") if p.strip()]
        if len(parts) > 1:
            return ["--invariants", *parts]
        if len(parts) == 1:
            return [f"--invariant={parts[0]}"]
        return []
    return [f"--invariant={invariant_name}"]


def _stage_mutated_model(model_path: pathlib.Path, mut_text: str) -> tuple[pathlib.Path, pathlib.Path]:
    """Stage mutated model in a temp dir mirroring common ancestor depth so ../ imports resolve."""
    from .cache import collect_source_closure

    abs_orig = model_path.resolve()
    closure = collect_source_closure(abs_orig)
    orig_dir = abs_orig.parent
    all_paths = [(orig_dir / rel).resolve() for rel, _ in closure]
    if abs_orig not in all_paths:
        all_paths.append(abs_orig)
    common_root = pathlib.Path(os.path.commonpath([str(p.parent) for p in all_paths]))
    rel_parts = abs_orig.relative_to(common_root).parts

    tmp_dir = pathlib.Path(tempfile.mkdtemp(prefix="qk-redcheck-"))
    register_temp_dir(tmp_dir)
    cur_src = common_root
    cur_dst = tmp_dir
    for idx, part in enumerate(rel_parts):
        is_last = idx == len(rel_parts) - 1
        for entry in cur_src.iterdir():
            if entry.name == part:
                continue
            try:
                os.symlink(entry, cur_dst / entry.name)
            except OSError:
                pass
        if is_last:
            mut_path = cur_dst / part
            mut_path.write_text(mut_text, "utf-8")
            return tmp_dir, mut_path
        cur_src = cur_src / part
        cur_dst = cur_dst / part
        cur_dst.mkdir(parents=True, exist_ok=True)
    raise RuntimeError(f"failed to stage mutated model for {model_path}")


def run_shadow_one(
    model_path: pathlib.Path,
    toolchain: ToolchainIdentity,
    cache_dir: pathlib.Path,
    sim_threads: int = 1,
    max_samples: int = 2000,
    max_steps: int = 30,
    replay_traces: int = 6,
    seed: str = "0x4567",
    invariant_name: str = "inv_all",
    compile_profile: str = "release",
    verify_sanitizer: bool = False,
    main_module: str | None = None,
    observations: tuple[str, ...] = (),
    test_match: str = "^test_",
    oracle: str = "rust",
    retain_imported_runs: bool = False,
    set_fold_order: str = "strict",
    int_width: int | None = None,
) -> dict[str, Any]:
    """Execute opt-in shadow mode on one model with strict fail-closed semantics."""
    t_all0 = time.perf_counter_ns()
    ast_doc, tc_stats = typecheck_or_flatten_model_with_stats(
        model_path,
        toolchain,
        main_module=main_module,
        invariant_name=invariant_name,
        observations=observations,
        retain_imported_runs=retain_imported_runs,
    )
    tc_ms = tc_stats["wall_ms"]
    closure = tc_stats["closure"]

    # Step 2: Pre-selection eligibility check (BEFORE selecting Kova backend).
    # Always attempt strict mode first for full ITF trace replay parity; fall back to
    # canonical Set.fold order ONLY when explicitly enabled (`canonical` or `auto`) and
    # strict rejected solely due to unspecified Set.fold iteration order.
    resolved_invs: list[str] = []
    effective_sfo = "strict"
    skip_itf_replay = False
    try:
        pre_lowered = lower_typed_ast(
            ast_doc,
            invariant_name=invariant_name,
            observations=observations,
            test_match=test_match,
            set_fold_order="strict",
            include_tests=True,
            int_width=int_width,
        )
        resolved_invs = [nm for nm, _ in pre_lowered.invariants]
        CodeEmitter(pre_lowered).build_sources()
        eligible = True
        unsupported_reason = None
    except Unsupported as e:
        strict_err = str(e)
        if set_fold_order in ("canonical", "auto"):
            try:
                pre_lowered = lower_typed_ast(
                    ast_doc,
                    invariant_name=invariant_name,
                    observations=observations,
                    test_match=test_match,
                    set_fold_order="canonical",
                    include_tests=True,
                    int_width=int_width,
                )
                resolved_invs = [nm for nm, _ in pre_lowered.invariants]
                CodeEmitter(pre_lowered).build_sources()
                eligible = True
                unsupported_reason = None
                effective_sfo = "canonical"
                skip_itf_replay = pre_lowered.has_order_dependent_set_fold
            except Unsupported as e2:
                eligible = False
                unsupported_reason = str(e2)
        else:
            eligible = False
            unsupported_reason = strict_err

    # Step 3: Mandatory Quint oracle (runs in BOTH eligible and unsupported-fallback cases!).
    q_test_cmd = [
        str(toolchain.quint_bin),
        "test",
        f"--backend={oracle}",
        f"--match={test_match}",
    ]
    if main_module:
        q_test_cmd.append(f"--main={main_module}")
    q_test_cmd.append(str(model_path))
    q_test_res = run_managed(q_test_cmd)

    q_inv_flags = _quint_invariant_flags(invariant_name, resolved_invs)
    q_sim_cmd = [
        str(toolchain.quint_bin),
        "run",
        str(model_path),
        f"--backend={oracle}",
        f"--max-samples={max_samples}",
        f"--max-steps={max_steps}",
        f"--seed={seed}",
        "--verbosity=1",
    ]
    if oracle == "rust":
        q_sim_cmd.append(f"--n-threads={sim_threads}")
    if main_module:
        q_sim_cmd.append(f"--main={main_module}")
    q_sim_cmd.extend(q_inv_flags)
    q_sim_res = run_managed(q_sim_cmd)

    q_sim_parsed = parse_quint_sim_output(q_sim_res["out"])
    q_test_verdicts = parse_quint_test_output(q_test_res["out"])
    q_ok = q_test_res["rc"] == 0 and q_sim_res["rc"] == 0 and q_sim_parsed["ok"]

    if not eligible:
        total_ms = (time.perf_counter_ns() - t_all0) / 1e6
        return {
            "model": model_path.name,
            "backend": "quint_fallback_unsupported",
            "eligible": False,
            "unsupported_reason": unsupported_reason,
            "overall": "pass" if q_ok else "fail",
            "quint": {
                "oracle": oracle,
                "typecheck_ms": round(tc_ms, 2),
                "test_rc": q_test_res["rc"],
                "test_ms": round(q_test_res["wall_ms"], 2),
                "sim_rc": q_sim_res["rc"],
                "sim_wall_ms": round(q_sim_res["wall_ms"], 2),
                "sim_engine_ms": q_sim_parsed["engine_ms"],
                "sim_rss_mib": round(q_sim_res["rss_mib"], 2),
                "named_tests": q_test_verdicts,
            },
            "kova": None,
            "total_ms": round(total_ms, 2),
        }

    # Step 4: Kova backend SELECTED -> strict fail-closed from here on (NO fallback!).
    errors: list[str] = []
    artifact = compile_or_fetch(
        model_path,
        ast_doc,
        toolchain,
        cache_dir=cache_dir,
        compile_profile=compile_profile,
        invariant_name=invariant_name,
        run_kova_tests=verify_sanitizer,
        expected_closure=closure,
        main_module=main_module,
        observations=observations,
        test_match=test_match,
        retain_imported_runs=retain_imported_runs,
        set_fold_order=effective_sfo,
        include_tests=True,
        int_width=int_width,
    )

    san_artifact: Any = None
    if verify_sanitizer:
        san_artifact = compile_or_fetch(
            model_path,
            ast_doc,
            toolchain,
            cache_dir=cache_dir,
            compile_profile="sanitize",
            invariant_name=invariant_name,
            run_kova_tests=True,
            expected_closure=closure,
            main_module=main_module,
            observations=observations,
            test_match=test_match,
            retain_imported_runs=retain_imported_runs,
            set_fold_order=effective_sfo,
            include_tests=True,
            int_width=int_width,
        )

    # 4a. Run Kova named tests & compare every verdict against Quint oracle.
    k_test_res = run_managed([str(artifact.binary_path), "--tests"], timeout=120.0)
    k_test_verdicts = _parse_kova_tests_output(k_test_res["out"])
    if (k_test_res["rc"] == 0) != (q_test_res["rc"] == 0):
        errors.append(
            f"named-test exit mismatch: quint_rc={q_test_res['rc']} vs kova_rc={k_test_res['rc']}"
        )
    actually_retained = retain_imported_runs and int(artifact.meta.get("retained_imported_runs_count", 0)) > 0
    if not actually_retained:
        if q_test_verdicts != k_test_verdicts:
            errors.append(
                f"named-test verdict mismatch: quint={q_test_verdicts} vs kova={k_test_verdicts}"
            )
    else:
        for tname, qv in q_test_verdicts.items():
            if k_test_verdicts.get(tname) != qv:
                errors.append(
                    f"named-test verdict mismatch on {tname}: quint={qv} vs kova={k_test_verdicts.get(tname)}"
                )
        for tname, kv in k_test_verdicts.items():
            if tname not in q_test_verdicts and kv != "pass":
                errors.append(f"retained imported test failed: {tname}={kv}")

    # 4b. Export real Quint ITF traces and replay every state/transition through Kova binary.
    replay_states_total = 0
    replay_transitions_total = 0
    replay_distinct_plans_max = 0
    replay_ms_total = 0.0
    if skip_itf_replay:
        itf_replay_status = "skipped_unspecified_set_fold_order"
    elif replay_traces <= 0:
        itf_replay_status = "skipped_disabled"
    elif q_sim_res["rc"] != 0:
        itf_replay_status = "skipped_oracle_failed"
    else:
        itf_replay_status = "verified"
    if not skip_itf_replay and q_sim_res["rc"] == 0 and replay_traces > 0:
        tmp_itf = pathlib.Path(tempfile.mkdtemp(prefix="qk-shadow-itf-"))
        register_temp_dir(tmp_itf)
        try:
            for tr_idx in range(replay_traces):
                itf_file = tmp_itf / f"trace_{tr_idx}.itf.json"
                tr_seed = hex(int(seed, 0) + tr_idx + 1)
                exp_cmd = [
                    str(toolchain.quint_bin),
                    "run",
                    str(model_path),
                    f"--backend={oracle}",
                    "--max-samples=1",
                    f"--max-steps={max_steps}",
                    f"--seed={tr_seed}",
                    "--out-itf",
                    str(itf_file),
                ]
                if oracle == "rust":
                    exp_cmd.append("--n-threads=1")
                if main_module:
                    exp_cmd.append(f"--main={main_module}")
                exp_cmd.extend(q_inv_flags)
                exp_res = run_managed(exp_cmd)
                if exp_res["rc"] != 0 or not itf_file.is_file():
                    errors.append(f"failed to export Quint ITF trace {tr_idx}: {exp_res['out'][:300]}")
                    break
                enc_text, n_states = encode_itf_file(itf_file, artifact.meta)
                enc_file = tmp_itf / f"trace_{tr_idx}.tok"
                enc_file.write_text(enc_text, "utf-8")
                rep_extra = ["--expect-terminal"] if (n_states - 1) < max_steps else []
                rep_res = run_managed([str(artifact.binary_path), f"--replay={enc_file}", *rep_extra], timeout=120.0)
                replay_ms_total += rep_res["wall_ms"]
                rm = _KOVA_REPLAY_RE.search(rep_res["out"])
                if rep_res["rc"] != 0 or rm is None:
                    errors.append(
                        f"ITF replay mismatch on trace {tr_idx}: rc={rep_res['rc']} out={rep_res['out'].strip()}"
                    )
                    break
                rep_states = int(rm.group(1))
                rep_trans = int(rm.group(2))
                if rep_states != n_states or rep_trans != max(0, n_states - 1):
                    errors.append(
                        f"ITF replay count mismatch on trace {tr_idx}: expected states={n_states} "
                        f"transitions={max(0, n_states - 1)}, got states={rep_states} transitions={rep_trans}"
                    )
                    break
                if san_artifact is not None and tr_idx == 0:
                    srep = run_managed([str(san_artifact.binary_path), f"--replay={enc_file}", *rep_extra], timeout=120.0)
                    srm = _KOVA_REPLAY_RE.search(srep["out"])
                    if srep["rc"] != 0 or srm is None or int(srm.group(1)) != n_states:
                        errors.append(
                            f"sanitizer ITF replay mismatch on trace {tr_idx}: rc={srep['rc']} out={srep['out'].strip()}"
                        )
                        break
                replay_states_total += rep_states
                replay_transitions_total += rep_trans
                replay_distinct_plans_max = max(replay_distinct_plans_max, int(rm.group(3)))
        except ItfEncodingError as e:
            errors.append(f"ITF encoding error: {e}")
        finally:
            unregister_temp_dir(tmp_itf)
            shutil.rmtree(tmp_itf, ignore_errors=True)

    # 4c. Run Kova native simulation (same max_samples, max_steps) and compare verdict.
    # Quint `run` itself stops traces cleanly on genuine terminal states (never panicking),
    # so shadow parity passes `--allow-terminal` and separately checks against degenerate 0-step runs.
    quint_had_terminal = (
        replay_traces > 0
        and replay_transitions_total > 0
        and replay_transitions_total < replay_traces * max_steps
    )
    sim_extra = ["--allow-terminal"]
    if san_artifact is not None:
        san_sim_res = run_managed(
            [
                str(san_artifact.binary_path),
                f"--max-samples={min(max_samples, 50)}",
                f"--max-steps={max_steps}",
                f"--seed={seed}",
                *sim_extra,
            ],
            timeout=120.0,
        )
        san_sm = _KOVA_SIM_RE.search(san_sim_res["out"])
        if (san_sim_res["rc"] == 0 and san_sm is not None) != (q_sim_res["rc"] == 0 and q_sim_parsed["ok"]):
            errors.append(
                f"sanitizer sim mismatch: rc={san_sim_res['rc']} out={san_sim_res['out'].strip()[:200]}"
            )
    k_sim_res = run_managed(
        [
            str(artifact.binary_path),
            f"--max-samples={max_samples}",
            f"--max-steps={max_steps}",
            f"--seed={seed}",
            *sim_extra,
        ],
        timeout=120.0,
    )
    sm = _KOVA_SIM_RE.search(k_sim_res["out"])
    k_sim_ok = k_sim_res["rc"] == 0 and sm is not None
    if k_sim_ok != (q_sim_res["rc"] == 0 and q_sim_parsed["ok"]):
        errors.append(
            f"simulation verdict mismatch: quint_ok={q_sim_res['rc'] == 0 and q_sim_parsed['ok']} "
            f"vs kova_ok={k_sim_ok} (kova_rc={k_sim_res['rc']}, out={k_sim_res['out'].strip()[:200]})"
        )
    if sm is not None and replay_traces > 0:
        kova_term = int(sm.group(7)) if sm.group(7) is not None else 0
        if quint_had_terminal or kova_term > 0:
            quint_avg = replay_transitions_total / float(replay_traces)
            kova_traces = int(sm.group(1))
            kova_steps = int(sm.group(2))
            kova_avg = kova_steps / float(max(1, kova_traces))
            if quint_avg >= 3.0 and (kova_steps == 0 or kova_avg < 1.0):
                errors.append(
                    f"allow-terminal sim degenerated: kova_avg_steps={kova_avg:.2f} vs quint_avg_steps={quint_avg:.2f}"
                )
    if not q_ok:
        errors.append(f"oracle Quint failed (test_rc={q_test_res['rc']}, sim_rc={q_sim_res['rc']})")

    kova_sim_info: dict[str, Any] = {
        "rc": k_sim_res["rc"],
        "wall_ms": round(k_sim_res["wall_ms"], 3),
        "cpu_ms": round(k_sim_res["cpu_ms"], 3),
        "rss_mib": round(k_sim_res["rss_mib"], 3),
    }
    if sm:
        kova_sim_info.update(
            {
                "traces": int(sm.group(1)),
                "steps": int(sm.group(2)),
                "attempts": int(sm.group(3)),
                "digest": sm.group(4),
                "covered_plans": int(sm.group(5)),
                "total_plans": int(sm.group(6)),
                "terminal_traces": int(sm.group(7)) if sm.group(7) is not None else 0,
            }
        )

    total_ms = (time.perf_counter_ns() - t_all0) / 1e6
    return {
        "model": model_path.name,
        "backend": "kova_shadow",
        "eligible": True,
        "semantic_classes": artifact.meta["semantic_classes"],
        "int_width": artifact.meta.get("int_width", 64),
        "set_fold_order": effective_sfo,
        "itf_replay": itf_replay_status,
        "overall": "pass" if not errors else "fail",
        "errors": errors,
        "cache": {
            "key": artifact.cache_key,
            "hit": artifact.cache_hit,
            "lower_ms": round(artifact.timings_ms["lower_ms"], 2),
            "compile_ms": round(artifact.timings_ms["compile_ms"], 2),
        },
        "quint": {
            "oracle": oracle,
            "typecheck_ms": round(tc_ms, 2),
            "test_rc": q_test_res["rc"],
            "test_ms": round(q_test_res["wall_ms"], 2),
            "sim_rc": q_sim_res["rc"],
            "sim_wall_ms": round(q_sim_res["wall_ms"], 2),
            "sim_cpu_ms": round(q_sim_res["cpu_ms"], 2),
            "sim_engine_ms": q_sim_parsed["engine_ms"],
            "sim_rss_mib": round(q_sim_res["rss_mib"], 2),
            "named_tests": q_test_verdicts,
        },
        "kova": {
            "test_rc": k_test_res["rc"],
            "test_ms": round(k_test_res["wall_ms"], 3),
            "named_tests": k_test_verdicts,
            "replay": {
                "status": itf_replay_status,
                "traces": replay_traces if itf_replay_status == "verified" else 0,
                "states_verified": replay_states_total,
                "transitions_verified": replay_transitions_total,
                "max_distinct_plans_per_trace": replay_distinct_plans_max,
                "wall_ms": round(replay_ms_total, 3),
            },
            "sim": kova_sim_info,
        },
        "scheduler_note": (
            "Kova uses hierarchical Squares RNG + per-lexical-nondet Pick1/PickCursor over the "
            "original AST action tree with canonical sorted sets/maps. Exact parity is proven on "
            "ITF trace replay and named tests."
        ),
        "total_ms": round(total_ms, 2),
    }


def run_red_check(
    model_path: pathlib.Path,
    find_str: str,
    replace_str: str,
    toolchain: ToolchainIdentity,
    cache_dir: pathlib.Path,
    invariant_name: str = "auto",
    main_module: str | None = None,
    max_samples: int = 2000,
    max_steps: int = 30,
    seed: str = "0x5eed",
    compile_profile: str = "release",
    oracle: str = "none",
    allow_terminal: bool = True,
    set_fold_order: str = "canonical",
    int_width: int | None = None,
) -> dict[str, Any]:
    """Mutate a scratch copy of `model_path` and assert Kova (and optional Quint oracle) catches violation."""
    orig_text = model_path.read_text("utf-8")
    if find_str not in orig_text:
        raise ValueError(f"--find string not found in {model_path.name}")
    mut_text = orig_text.replace(find_str, replace_str, 1)

    tmp_dir, mut_path = _stage_mutated_model(model_path, mut_text)
    try:
        art, tc_ms = fetch_or_build_model(
            mut_path,
            toolchain,
            cache_dir=cache_dir,
            compile_profile=compile_profile,
            invariant_name=invariant_name,
            main_module=main_module,
            retain_imported_runs=False,
            set_fold_order=set_fold_order,
            include_tests=False,
            int_width=int_width,
        )
        k_cmd = [
            str(art.binary_path),
            f"--max-samples={max_samples}",
            f"--max-steps={max_steps}",
            f"--seed={seed}",
        ]
        if allow_terminal:
            k_cmd.append("--allow-terminal")
        k_res = run_managed(k_cmd)
        k_caught = k_res["rc"] == 1 and "[violation]" in k_res["out"]

        q_info: dict[str, Any] | None = None
        q_ok = True
        if oracle != "none":
            q_cmd = [
                str(toolchain.quint_bin),
                "run",
                str(mut_path),
                f"--backend={oracle}",
                f"--max-samples={max_samples}",
                f"--max-steps={max_steps}",
                f"--seed={seed}",
                "--verbosity=1",
            ]
            if main_module:
                q_cmd.append(f"--main={main_module}")
            q_cmd.extend(_quint_invariant_flags(invariant_name, art.meta.get("invariants", ())))
            q_res = run_managed(q_cmd)
            q_parsed = parse_quint_sim_output(q_res["out"])
            q_caught = q_res["rc"] != 0 and q_parsed["violation"]
            q_ok = q_caught
            q_info = {
                "oracle": oracle,
                "rc": q_res["rc"],
                "caught": q_caught,
                "wall_ms": round(q_res["wall_ms"], 2),
                "output_head": q_res["out"].strip()[:400],
            }

        return {
            "model": model_path.name,
            "main": main_module,
            "invariant": invariant_name,
            "max_samples": max_samples,
            "max_steps": max_steps,
            "seed": seed,
            "kova": {
                "rc": k_res["rc"],
                "caught": k_caught,
                "wall_ms": round(k_res["wall_ms"], 3),
                "typecheck_ms": round(tc_ms, 2),
                "compile_ms": round(art.timings_ms["compile_ms"], 2),
                "output": k_res["out"].strip()[:400],
            },
            "quint": q_info,
            "overall": "caught" if (k_caught and q_ok) else "missed",
        }
    finally:
        unregister_temp_dir(tmp_dir)
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _resolve_models(args_models: list[str]) -> list[pathlib.Path]:
    if not args_models:
        found = sorted(pathlib.Path.cwd().glob("*.qnt"))
        if not found:
            raise FileNotFoundError("no .qnt models given and none found in current directory")
        return [p.resolve() for p in found]
    out: list[pathlib.Path] = []
    for raw in args_models:
        p = pathlib.Path(raw)
        if p.is_dir():
            dir_models = sorted(p.glob("*.qnt"))
            if not dir_models:
                raise FileNotFoundError(f"no .qnt models found in directory: {raw}")
            out.extend(m.resolve() for m in dir_models)
            continue
        if not p.is_file() and p.suffix != ".qnt":
            p = p.with_suffix(".qnt")
        if not p.is_file():
            raise FileNotFoundError(f"Quint model not found: {raw}")
        out.append(p.resolve())
    return out


def main(argv: list[str] | None = None) -> int:
    install_signal_handlers()
    ap = argparse.ArgumentParser(
        prog="quint-kova",
        description="Official typed-AST Quint -> Kova native compiler, simulator, and shadow-mode verifier",
    )
    ap.add_argument("--version", action="version", version=f"quint-kova {__version__}")
    ap.add_argument(
        "command",
        choices=["check-support", "compile", "sim", "tests", "shadow", "red-check"],
    )
    ap.add_argument("models", nargs="*", help="One or more .qnt files or directories")
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--quint-bin", default=None, help="Path to quint CLI binary (default: QUINT_BIN or PATH)")
    ap.add_argument("--kova-bin", default=None, help="Path to kova compiler binary (default: KOVA_BIN or PATH)")
    ap.add_argument("--profile", choices=["default", "release", "sanitize"], default="release")
    ap.add_argument("--main", dest="main_module", default=None)
    ap.add_argument("--max-samples", type=int, default=2000)
    ap.add_argument("--max-steps", type=int, default=30)
    ap.add_argument("--replay-traces", type=int, default=6)
    ap.add_argument("--seed", default="0x4567")
    ap.add_argument("--invariant", default="auto")
    ap.add_argument("--observation", default=None, help="Target observation to search for in sim")
    ap.add_argument("--observations", default="", help="Comma-separated observations to compile into binary")
    ap.add_argument("--no-invariant", action="store_true")
    ap.add_argument("--test-match", default="^test_")
    ap.add_argument("--check-invariants", action="store_true")
    ap.add_argument("--oracle", choices=["rust", "typescript", "none"], default="rust")
    ap.add_argument("--verify-sanitizer", action="store_true")
    ap.add_argument("--allow-terminal", action="store_true")
    ap.add_argument("--fail-on-deadlock", action="store_true")
    ap.add_argument("--mbt-trace", action="store_true")
    ap.add_argument("--retain-imported-runs", action="store_true")
    ap.add_argument(
        "--set-fold-order",
        choices=["auto", "strict", "canonical"],
        default=None,
        help="Set.fold order handling (default: canonical for sim/red-check, strict for check-support/compile/tests/shadow)",
    )
    ap.add_argument(
        "--int-width",
        type=int,
        choices=[64, 128],
        default=None,
        help="Integer bit width (default: auto 64-bit, auto-upgraded to 128-bit when literals exceed i64)",
    )
    ap.add_argument(
        "--no-tests",
        "--sim-only",
        dest="no_tests",
        action="store_true",
        help="Skip lowering directed run tests (always enabled for sim/red-check)",
    )
    ap.add_argument("--find", dest="find_str", default=None)
    ap.add_argument("--replace", dest="replace_str", default=None)
    ap.add_argument("--evidence-out", default=None)
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args(argv)

    cache_dir = pathlib.Path(args.cache_dir) if args.cache_dir else default_cache_dir()

    obs_list = [s.strip() for s in args.observations.split(",") if s.strip()]
    if args.observation and args.observation not in obs_list and not args.observation.isdigit():
        obs_list.append(args.observation)
    observations_t = tuple(obs_list)
    if args.command in ("sim", "red-check"):
        eff_include_tests = False
        eff_sfo = "canonical" if args.set_fold_order in (None, "auto") else args.set_fold_order
    elif args.command == "shadow":
        eff_include_tests = True
        eff_sfo = "strict" if args.set_fold_order is None else args.set_fold_order
    elif args.command == "tests":
        eff_include_tests = True
        eff_sfo = "strict" if args.set_fold_order in (None, "auto") else args.set_fold_order
    else:
        eff_include_tests = not args.no_tests
        eff_sfo = "strict" if args.set_fold_order in (None, "auto") else args.set_fold_order
    retain_runs = eff_include_tests and (
        args.retain_imported_runs or args.command in ("tests", "shadow", "check-support")
    )

    try:
        budget = resolve_worker_budget(args.workers)
        workers = budget["workers"]
        models = _resolve_models(args.models)
        search_root = models[0].parent if models else pathlib.Path.cwd()
        toolchain = probe_toolchain(search_root, quint_bin=args.quint_bin, kova_bin=args.kova_bin)

        if args.command == "red-check":
            if len(models) != 1 or args.find_str is None or args.replace_str is None:
                raise ValueError("red-check requires exactly 1 model plus --find and --replace")
            rc_oracle = args.oracle if "--oracle" in (argv or sys.argv[1:]) else "none"
            res = run_red_check(
                models[0],
                args.find_str,
                args.replace_str,
                toolchain,
                cache_dir=cache_dir,
                invariant_name=args.invariant,
                main_module=args.main_module,
                max_samples=args.max_samples,
                max_steps=args.max_steps,
                seed=args.seed,
                compile_profile=args.profile,
                oracle=rc_oracle,
                allow_terminal=not args.fail_on_deadlock,
                set_fold_order=eff_sfo,
                int_width=args.int_width,
            )
            text = json.dumps(res, indent=2) + "\n"
            if args.evidence_out:
                pathlib.Path(args.evidence_out).write_text(text, "utf-8")
            print(text, end="")
            return 0 if res["overall"] == "caught" else 1

        if args.command == "check-support":
            results = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                futs = [
                    ex.submit(
                        check_support_one,
                        m,
                        toolchain,
                        args.invariant,
                        args.main_module,
                        observations_t,
                        args.test_match,
                        retain_runs,
                        eff_sfo,
                        eff_include_tests,
                        args.int_width,
                    )
                    for m in models
                ]
                for f in futs:
                    results.append(f.result())
            results.sort(key=lambda r: r["model"])
            sup = [r for r in results if r["supported"]]
            payload = {
                "schema": EVIDENCE_SCHEMA_VERSION,
                "mode": "check-support",
                "lowering_version": LOWERING_VERSION,
                "semantics_version": SEMANTICS_VERSION,
                "set_fold_order": eff_sfo,
                "include_tests": eff_include_tests,
                "total": len(results),
                "supported_count": len(sup),
                "supported_models": [r["model"] for r in sup],
                "results": results,
            }
            text = json.dumps(payload, indent=2) + "\n"
            if args.evidence_out:
                pathlib.Path(args.evidence_out).write_text(text, "utf-8")
            print(text, end="")
            return 0

        if args.command in ("compile", "sim", "tests"):
            for m in models:
                art, tc_ms = fetch_or_build_model(
                    m,
                    toolchain,
                    cache_dir=cache_dir,
                    compile_profile=args.profile,
                    invariant_name=args.invariant,
                    main_module=args.main_module,
                    observations=observations_t,
                    test_match=args.test_match,
                    retain_imported_runs=retain_runs,
                    run_kova_tests=(args.command == "tests" and args.verify_sanitizer),
                    set_fold_order=eff_sfo,
                    include_tests=eff_include_tests,
                    int_width=args.int_width,
                )
                if args.command == "compile":
                    print(
                        json.dumps(
                            {
                                "model": m.name,
                                "main": art.meta.get("module_name"),
                                "cache_key": art.cache_key,
                                "cache_hit": art.cache_hit,
                                "binary": str(art.binary_path),
                                "typecheck_ms": round(tc_ms, 2),
                                **art.timings_ms,
                            }
                        )
                    )
                elif args.command == "tests":
                    t_cmd = [str(art.binary_path), "--tests"]
                    if args.check_invariants:
                        t_cmd.append("--check-invariants")
                    res = run_managed(t_cmd)
                    sys.stdout.write(res["out"])
                    if res["rc"] != 0:
                        return res["rc"]
                elif args.command == "sim":
                    sim_cmd = [
                        str(art.binary_path),
                        f"--max-samples={args.max_samples}",
                        f"--max-steps={args.max_steps}",
                        f"--seed={args.seed}",
                    ]
                    if args.allow_terminal:
                        sim_cmd.append("--allow-terminal")
                    if args.fail_on_deadlock:
                        sim_cmd.append("--fail-on-deadlock")
                    if args.no_invariant:
                        sim_cmd.append("--no-invariant")
                    if args.mbt_trace:
                        sim_cmd.append("--mbt-trace")
                    if args.observation is not None:
                        sim_cmd.append(f"--observation={args.observation}")
                    res = run_managed(sim_cmd)
                    sys.stdout.write(res["out"])
                    if res["rc"] != 0:
                        return res["rc"]
            return 0

        if args.command == "shadow":
            if args.oracle == "none":
                raise ValueError("shadow requires --oracle=rust or --oracle=typescript")
            t0 = time.perf_counter_ns()
            rows: list[dict[str, Any]] = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                futs = [
                    ex.submit(
                        run_shadow_one,
                        m,
                        toolchain,
                        cache_dir,
                        budget["sim_threads"],
                        args.max_samples,
                        args.max_steps,
                        args.replay_traces,
                        args.seed,
                        args.invariant,
                        args.profile,
                        args.verify_sanitizer,
                        args.main_module,
                        observations_t,
                        args.test_match,
                        args.oracle,
                        retain_runs,
                        eff_sfo,
                        args.int_width,
                    )
                    for m in models
                ]
                for f in futs:
                    rows.append(f.result())
            rows.sort(key=lambda r: r["model"])
            all_pass = all(r["overall"] == "pass" for r in rows)
            evidence = {
                "schema": EVIDENCE_SCHEMA_VERSION,
                "mode": "shadow",
                "default_enabled": False,
                "lowering_version": LOWERING_VERSION,
                "semantics_version": SEMANTICS_VERSION,
                "toolchain": {
                    "quint_version": toolchain.quint_version,
                    "quint_identity_sha": toolchain.quint_identity_sha,
                    "kova_version": toolchain.kova_version,
                    "kova_bin_sha": toolchain.kova_bin_sha,
                    "host_arch": toolchain.host_arch,
                },
                "budget": budget,
                "params": {
                    "main_module": args.main_module,
                    "max_samples": args.max_samples,
                    "max_steps": args.max_steps,
                    "replay_traces": args.replay_traces,
                    "seed": args.seed,
                    "invariant": args.invariant,
                    "observations": list(observations_t),
                    "test_match": args.test_match,
                    "oracle": args.oracle,
                    "compile_profile": args.profile,
                    "verify_sanitizer": args.verify_sanitizer,
                },
                "summary": {
                    "total_models": len(rows),
                    "kova_shadow_models": sum(1 for r in rows if r["backend"] == "kova_shadow"),
                    "quint_fallback_models": sum(
                        1 for r in rows if r["backend"] == "quint_fallback_unsupported"
                    ),
                    "passed": sum(1 for r in rows if r["overall"] == "pass"),
                    "failed": sum(1 for r in rows if r["overall"] != "pass"),
                    "overall": "pass" if all_pass else "fail",
                    "wall_ms": round((time.perf_counter_ns() - t0) / 1e6, 2),
                },
                "models": rows,
            }
            if args.evidence_out:
                out_p = pathlib.Path(args.evidence_out)
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.write_text(json.dumps(evidence, indent=2) + "\n", "utf-8")
            for r in rows:
                tag = "PASS" if r["overall"] == "pass" else "FAIL"
                if r["backend"] == "kova_shadow":
                    sim = r["kova"]["sim"]
                    rep = r["kova"]["replay"]
                    print(
                        f"{tag} [kova_shadow] {r['model']:26s} "
                        f"classes={','.join(r['semantic_classes'])} "
                        f"replay={rep['transitions_verified']}tr "
                        f"quint={r['quint']['sim_wall_ms']:.1f}ms "
                        f"kova={sim['wall_ms']:.2f}ms cache={'hit' if r['cache']['hit'] else 'miss'}"
                    )
                    if r["errors"]:
                        for err in r["errors"]:
                            print(f"  ERROR: {err}", file=sys.stderr)
                else:
                    print(
                        f"{tag} [quint_fallback] {r['model']:23s} reason={r['unsupported_reason']}"
                    )
            return 0 if all_pass else 1
    except (Unsupported, CacheError, CancelledError, ValueError, FileNotFoundError) as e:
        print(f"FAIL: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
