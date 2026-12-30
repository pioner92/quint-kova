"""Comprehensive standalone verification suite for quint-kova.

Covers:
  1. Exact ITF state parity, original named tests, and default/release/sanitize profiles
     across scalar/record, nested Set/List/Map, algebraic Sum variants, parameterized
     multi-module imports, and lazy powerset/setOfMaps fixtures.
  2. Negative invariant mutations across every semantic class (must fail sim, replay, shadow).
  3. Fail-closed behavior: unsupported pre-selection fallback, typecheck error hard-fail,
     deadlock, checked i64 overflow, Set/List/Map capacity overflow, List OOB/head/tail,
     Map missing key get/set, assert(false), shadow oracle mismatch, and cache tamper.
  4. All 6 binary cache invalidation axes, warm cache hit, 6-way concurrent compilation,
     SIGTERM cancellation cleanup, and worker budget enforcement.
  5. Unified recursive core, algebraic sums, multi-module flattening, pure helpers, folds,
     powerset/setOfMaps, hierarchical scheduler, observations, red-checks, and all
     adversarial review regressions.
"""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from dataclasses import replace

TESTS_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
SRC_DIR = REPO_ROOT / "src"
FIXTURES_DIR = TESTS_DIR / "fixtures"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from quint_kova import cache, lower, runner  # noqa: E402
from quint_kova.types import Unsupported  # noqa: E402

FIXTURE_MODELS = [
    "counter_record.qnt",
    "bounded_collections.qnt",
    "sum_variants.qnt",
    "multi_mod_app.qnt",
    "powerset_maps.qnt",
]


def _cli_cmd(*extra: str) -> list[str]:
    return [sys.executable, "-B", "-m", "quint_kova.runner", *extra]


def _cli_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{SRC_DIR}{os.pathsep}{existing}" if existing else str(SRC_DIR)
    if extra:
        env.update(extra)
    return env


class QuintKovaSuite(unittest.TestCase):
    tc: cache.ToolchainIdentity
    tmp_root: pathlib.Path
    shared_cache: pathlib.Path

    @classmethod
    def setUpClass(cls) -> None:
        cls.tc = cache.probe_toolchain(REPO_ROOT)
        cls.tmp_root = pathlib.Path(tempfile.mkdtemp(prefix="qk-test-suite-"))
        cls.shared_cache = cls.tmp_root / "shared-cache"

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.tmp_root, ignore_errors=True)

    def _write_temp_qnt(self, name: str, text: str) -> pathlib.Path:
        d = pathlib.Path(tempfile.mkdtemp(prefix=f"qk-case-{name}-", dir=self.tmp_root))
        p = d / f"{name}.qnt"
        p.write_text(text, "utf-8")
        return p

    # ---- 1. Standalone corpus: default + release + sanitize + ITF parity ----

    def test_01_fixture_corpus_profiles_and_itf_parity(self) -> None:
        for name in FIXTURE_MODELS:
            model = FIXTURES_DIR / name
            traces = 8 if name == "counter_record.qnt" else 4
            with self.subTest(model=name):
                res = runner.run_shadow_one(
                    model,
                    self.tc,
                    cache_dir=self.shared_cache,
                    sim_threads=1,
                    max_samples=1000,
                    max_steps=25,
                    replay_traces=traces,
                    seed="0x4567",
                    compile_profile="release",
                    verify_sanitizer=True,
                )
                self.assertEqual(res["backend"], "kova_shadow", res)
                self.assertEqual(res["overall"], "pass", res.get("errors"))
                self.assertEqual(res["errors"], [])
                self.assertGreaterEqual(res["kova"]["replay"]["transitions_verified"], traces * 10)
                self.assertGreater(len(res["kova"]["named_tests"]), 0)

                # Also verify default (unoptimized debug) profile builds and passes all kova tests.
                ast_doc, _ = cache.typecheck_or_flatten_model(model, self.tc, retain_imported_runs=True)
                art_def = cache.compile_or_fetch(
                    model,
                    ast_doc,
                    self.tc,
                    cache_dir=self.shared_cache,
                    compile_profile="default",
                    retain_imported_runs=True,
                    run_kova_tests=True,
                )
                t_res = cache.run_managed([str(art_def.binary_path), "--tests"])
                self.assertEqual(t_res["rc"], 0, t_res["out"])

    # ---- 2. CLI end-to-end check-support, sim, observations, tests, and directory scan ----

    def test_02_cli_subcommands_on_fixtures_directory(self) -> None:
        r_sup = subprocess.run(
            _cli_cmd("check-support", "--workers=2", str(FIXTURES_DIR / "counter_record.qnt"), str(FIXTURES_DIR / "sum_variants.qnt")),
            capture_output=True,
            text=True,
            env=_cli_env(),
            timeout=120,
        )
        self.assertEqual(r_sup.returncode, 0, r_sup.stdout + r_sup.stderr)
        payload = json.loads(r_sup.stdout)
        self.assertEqual(payload["supported_count"], 2, payload)

        r_obs = subprocess.run(
            _cli_cmd(
                "sim",
                f"--cache-dir={self.shared_cache}",
                "--observation=wasLocked",
                "--no-invariant",
                "--max-samples=200",
                "--max-steps=25",
                str(FIXTURES_DIR / "counter_record.qnt"),
            ),
            capture_output=True,
            text=True,
            env=_cli_env(),
            timeout=120,
        )
        self.assertEqual(r_obs.returncode, 0, r_obs.stdout + r_obs.stderr)
        self.assertIn("OBSERVED name=wasLocked", r_obs.stdout)

    # ---- 3. Negative invariant mutations across EVERY semantic class ----

    def test_03_negative_invariant_mutations_all_classes(self) -> None:
        cases = [
            (
                "scalar_counter_record",
                "counter_record.qnt",
                "val inv_all = inv_bounds and inv_mode and inv_locked_idle",
                "val inv_all = inv_bounds and inv_mode and inv_locked_idle and st.count < 3",
            ),
            (
                "collections_bounded",
                "bounded_collections.qnt",
                "val inv_all = inv_keys_stable and inv_active_subset and inv_scores_bounded",
                "val inv_all = inv_keys_stable and inv_active_subset and inv_scores_bounded and active.size() < 2",
            ),
            (
                "sum_variants",
                "sum_variants.qnt",
                "val inv_all = inv_priority_range and inv_completed_bounds",
                "val inv_all = inv_priority_range and inv_completed_bounds and completed == 0",
            ),
            (
                "powerset_maps",
                "powerset_maps.qnt",
                "val inv_all = inv_selected_subset and inv_grants_domain",
                "val inv_all = inv_selected_subset and inv_grants_domain and selected.size() < 2",
            ),
        ]
        for label, fname, needle, mutated in cases:
            with self.subTest(case=label):
                orig = (FIXTURES_DIR / fname).read_text("utf-8")
                self.assertIn(needle, orig, f"anchor missing in {fname}")
                bad_path = self._write_temp_qnt(f"mut_{label}", orig.replace(needle, mutated, 1))
                ast_doc, _ = cache.typecheck_model(bad_path, self.tc)
                art = cache.compile_or_fetch(bad_path, ast_doc, self.tc, cache_dir=self.shared_cache)

                # Must fail in Kova native simulation.
                sim = cache.run_managed([str(art.binary_path), "--max-samples=200", "--max-steps=30", "--seed=0x1234"])
                self.assertNotEqual(sim["rc"], 0, f"mutated {label} unexpectedly passed sim: {sim['out']}")
                self.assertIn("invariant violated", sim["out"])

                # Export Quint's own counterexample ITF trace for the mutated model and verify
                # Kova --replay catches the exact same invariant violation on that trace.
                itf_p = bad_path.parent / "counterexample.itf.json"
                qexp = cache.run_managed([
                    str(self.tc.quint_bin), "run", str(bad_path),
                    "--backend=rust", "--n-threads=1", "--max-samples=200", "--max-steps=30",
                    "--invariant=inv_all", "--seed=0x1234", "--out-itf", str(itf_p),
                ])
                self.assertNotEqual(qexp["rc"], 0, f"Quint did not violate mutated {label}: {qexp['out']}")
                self.assertTrue(itf_p.is_file(), f"Quint did not emit counterexample ITF for {label}")
                from quint_kova import itf as itf_mod
                tok_text, _ = itf_mod.encode_itf_file(itf_p, art.meta)
                tok_p = bad_path.parent / "counterexample.tok"
                tok_p.write_text(tok_text, "utf-8")
                rep = cache.run_managed([str(art.binary_path), f"--replay={tok_p}"])
                self.assertNotEqual(rep["rc"], 0, f"mutated {label} unexpectedly passed replay: {rep['out']}")
                self.assertIn("REPLAY FAIL invariant false", rep["out"])

                # Must ALSO fail in shadow mode (never masked).
                sh = runner.run_shadow_one(
                    bad_path,
                    self.tc,
                    cache_dir=self.shared_cache,
                    max_samples=200,
                    max_steps=30,
                    replay_traces=0,
                    seed="0x1234",
                )
                self.assertEqual(sh["backend"], "kova_shadow")
                self.assertEqual(sh["overall"], "fail")

    # ---- 4. Unsupported models fall back pre-selection; errors fail closed ----

    def test_04_unsupported_models_fallback_cleanly_never_false_pass(self) -> None:
        unsup_cases = [
            (
                "unsup_set_fold_list",
                """module unsup_set_fold_list {
  var xs: List[int]
  action init = xs' = []
  action step = xs' = Set(1, 2).fold([], (acc, e) => acc.append(e))
  val inv_all = xs.length() <= 2
  run test_init = init.expect(xs.length() == 0)
}
""",
            ),
            (
                "unsup_bigint_const",
                """module unsup_bigint_const {
  var x: int
  action init = x' = 0
  action step = x' = 340282366920938463463374607431768211456
  val inv_all = x >= 0
  run test_init = init.expect(x == 0)
}
""",
            ),
            (
                "unsup_filter_pick_test",
                """module unsup_filter_pick_test {
  var bag: Set[int]
  var picked: int
  action init = all { bag' = Set(1, 2, 3), picked' = 0 }
  action pick_pos = {
    nondet v = bag.filter(e => e > 0).oneOf()
    all { bag' = bag, picked' = v }
  }
  action step = pick_pos
  val inv_all = picked >= 0
  run test_pick = init.then(pick_pos).expect(picked > 0)
}
""",
            ),
        ]
        for label, src in unsup_cases:
            with self.subTest(model=label):
                p = self._write_temp_qnt(label, src)
                res = runner.run_shadow_one(
                    p,
                    self.tc,
                    cache_dir=self.shared_cache,
                    max_samples=50,
                    max_steps=10,
                    replay_traces=0,
                )
                self.assertEqual(res["backend"], "quint_fallback_unsupported")
                self.assertFalse(res["eligible"])
                self.assertIsNone(res["kova"])
                self.assertTrue(res["unsupported_reason"])
                self.assertEqual(res["overall"], "pass")

    def test_05_typecheck_error_fails_closed_no_fallback(self) -> None:
        bad = self._write_temp_qnt(
            "bad_tc",
            "module bad_tc {\n  var x: int\n  action init = x' = \"not_an_int\"\n  action step = x' = x\n  val inv_all = x == 0\n}\n",
        )
        with self.assertRaises(cache.CacheError):
            runner.run_shadow_one(bad, self.tc, cache_dir=self.shared_cache, max_samples=10, max_steps=5)

    def test_06_deadlock_overflow_bounds_and_assert_fail_closed(self) -> None:
        # 6a. Deadlock after step 1
        dead = self._write_temp_qnt(
            "deadlock_case",
            """module deadlock_case {
  var done: bool
  action init = done' = false
  action step = all { not(done), done' = true }
  val inv_all = true
}
""",
        )
        art = cache.compile_or_fetch(dead, cache.typecheck_model(dead, self.tc)[0], self.tc, cache_dir=self.shared_cache)
        r = cache.run_managed([str(art.binary_path), "--max-samples=5", "--max-steps=5"])
        self.assertNotEqual(r["rc"], 0)
        self.assertIn("deadlock or retry bound exhausted", r["out"])

        # 6b. Checked i64 overflow in --release mode
        ovf = self._write_temp_qnt(
            "i64_overflow",
            """module i64_overflow {
  var x: int
  action init = x' = 4611686018427387904
  action step = x' = x + x
  val inv_all = true
}
""",
        )
        art = cache.compile_or_fetch(ovf, cache.typecheck_model(ovf, self.tc)[0], self.tc, cache_dir=self.shared_cache, compile_profile="release")
        r = cache.run_managed([str(art.binary_path), "--max-samples=2", "--max-steps=3"])
        self.assertNotEqual(r["rc"], 0, f"i64 overflow was NOT trapped in release: {r['out']}")

        # 6c. Set capacity overflow (with set_cap=4)
        set_ovf = self._write_temp_qnt(
            "set_cap_ovf",
            """module set_cap_ovf {
  var n: int
  var bag: Set[int]
  action init = all { n' = 0, bag' = Set() }
  action step = all { n' = n + 1, bag' = bag.union(Set(n)) }
  val inv_all = true
}
""",
        )
        bounds_small = {"set_cap": 4, "list_cap": 4, "map_cap": 4, "max_plans": 64, "max_deadlock_retries": 64}
        art = cache.compile_or_fetch(
            set_ovf, cache.typecheck_model(set_ovf, self.tc)[0], self.tc, cache_dir=self.shared_cache, bounds=bounds_small
        )
        r = cache.run_managed([str(art.binary_path), "--max-samples=2", "--max-steps=10"])
        self.assertNotEqual(r["rc"], 0)
        self.assertIn("set capacity exceeded", r["out"])

        # 6d. List capacity overflow (with list_cap=4)
        list_ovf = self._write_temp_qnt(
            "list_cap_ovf",
            """module list_cap_ovf {
  var xs: List[int]
  action init = xs' = []
  action step = xs' = xs.append(1)
  val inv_all = true
}
""",
        )
        art = cache.compile_or_fetch(
            list_ovf, cache.typecheck_model(list_ovf, self.tc)[0], self.tc, cache_dir=self.shared_cache, bounds=bounds_small
        )
        r = cache.run_managed([str(art.binary_path), "--max-samples=2", "--max-steps=10"])
        self.assertNotEqual(r["rc"], 0)
        self.assertIn("list capacity exceeded", r["out"])

        # 6e. Map capacity overflow (with map_cap=4)
        map_ovf = self._write_temp_qnt(
            "map_cap_ovf",
            """module map_cap_ovf {
  var n: int
  var mp: int -> int
  action init = all { n' = 0, mp' = Map() }
  action step = all { n' = n + 1, mp' = mp.put(n, n) }
  val inv_all = true
}
""",
        )
        art = cache.compile_or_fetch(
            map_ovf, cache.typecheck_model(map_ovf, self.tc)[0], self.tc, cache_dir=self.shared_cache, bounds=bounds_small
        )
        r = cache.run_managed([str(art.binary_path), "--max-samples=2", "--max-steps=10"])
        self.assertNotEqual(r["rc"], 0)
        self.assertIn("map capacity exceeded", r["out"])

        # 6f. Out-of-bounds list nth
        oob = self._write_temp_qnt(
            "list_oob",
            """module list_oob {
  var xs: List[int]
  var y: int
  action init = all { xs' = [10], y' = 0 }
  action step = all { xs' = xs, y' = xs.nth(5) }
  val inv_all = true
}
""",
        )
        art = cache.compile_or_fetch(oob, cache.typecheck_model(oob, self.tc)[0], self.tc, cache_dir=self.shared_cache)
        r = cache.run_managed([str(art.binary_path), "--max-samples=2", "--max-steps=2"])
        self.assertNotEqual(r["rc"], 0)
        self.assertIn("list index out of bounds", r["out"])

        # 6g. Missing key in Map.get and Map.set
        mget = self._write_temp_qnt(
            "map_missing_get",
            """module map_missing_get {
  var mp: int -> int
  var y: int
  action init = all { mp' = Map(1 -> 10), y' = 0 }
  action step = all { mp' = mp, y' = mp.get(99) }
  val inv_all = true
}
""",
        )
        art = cache.compile_or_fetch(mget, cache.typecheck_model(mget, self.tc)[0], self.tc, cache_dir=self.shared_cache)
        r = cache.run_managed([str(art.binary_path), "--max-samples=2", "--max-steps=2"])
        self.assertNotEqual(r["rc"], 0)
        self.assertIn("map get on missing key", r["out"])

        mset = self._write_temp_qnt(
            "map_missing_set",
            """module map_missing_set {
  var mp: int -> int
  action init = mp' = Map(1 -> 10)
  action step = mp' = mp.set(99, 20)
  val inv_all = true
}
""",
        )
        art = cache.compile_or_fetch(mset, cache.typecheck_model(mset, self.tc)[0], self.tc, cache_dir=self.shared_cache)
        r = cache.run_managed([str(art.binary_path), "--max-samples=2", "--max-steps=2"])
        self.assertNotEqual(r["rc"], 0)
        self.assertIn("map set on missing key", r["out"])

        # 6h. assert(false) inside action must PANIC (never silently disable guard)
        asrt = self._write_temp_qnt(
            "assert_fail",
            """module assert_fail {
  var x: int
  action init = x' = 0
  action step = all { assert(false), x' = x + 1 }
  val inv_all = true
}
""",
        )
        art = cache.compile_or_fetch(asrt, cache.typecheck_model(asrt, self.tc)[0], self.tc, cache_dir=self.shared_cache)
        r = cache.run_managed([str(art.binary_path), "--max-samples=2", "--max-steps=2"])
        self.assertNotEqual(r["rc"], 0)
        self.assertIn("assertion failed", r["out"])

    # ---- 5. Shadow oracle mismatch & cache tamper fail closed ----

    def test_07_cache_tamper_fails_closed(self) -> None:
        iso_cache = self.tmp_root / "tamper-cache"
        model = FIXTURES_DIR / "counter_record.qnt"
        ast_doc, _ = cache.typecheck_model(model, self.tc)
        art = cache.compile_or_fetch(model, ast_doc, self.tc, cache_dir=iso_cache)
        self.assertFalse(art.cache_hit)

        # Warm hit works before tamper
        hit = cache.try_fetch_cached(model, self.tc, cache_dir=iso_cache)
        self.assertIsNotNone(hit)
        assert hit is not None
        self.assertTrue(hit.cache_hit)

        # Tamper 1 byte in cached binary -> MUST raise CacheError (never run tampered binary!)
        raw = bytearray(art.binary_path.read_bytes())
        raw[-1] ^= 0xFF
        art.binary_path.write_bytes(bytes(raw))
        with self.assertRaises(cache.CacheError) as ctx:
            cache.try_fetch_cached(model, self.tc, cache_dir=iso_cache)
        self.assertIn("tamper", str(ctx.exception))

        # Restore binary, tamper meta.json -> MUST ALSO raise CacheError
        raw[-1] ^= 0xFF
        art.binary_path.write_bytes(bytes(raw))
        art.meta_path.write_text(art.meta_path.read_text("utf-8") + " ", "utf-8")
        with self.assertRaises(cache.CacheError) as ctx2:
            cache.compile_or_fetch(model, ast_doc, self.tc, cache_dir=iso_cache)
        self.assertIn("tamper", str(ctx2.exception))

    def test_08_shadow_mismatch_hard_fails_never_masks(self) -> None:
        """If Kova binary disagrees with Quint oracle after selection, shadow MUST fail."""
        iso_cache = self.tmp_root / "mismatch-cache"
        model = FIXTURES_DIR / "counter_record.qnt"
        ast_doc, _ = cache.typecheck_model(model, self.tc)
        art = cache.compile_or_fetch(model, ast_doc, self.tc, cache_dir=iso_cache)

        # Replace binary with a stub that fails --tests AND re-sign manifest to simulate a bug
        # inside the compiled binary (past cache integrity).
        stub = art.binary_path
        stub.write_text("#!/bin/sh\necho 'TEST FAIL test_open'\nexit 1\n", "utf-8")
        os.chmod(stub, 0o755)
        man_p = stub.parent / "manifest.json"
        man = json.loads(man_p.read_text("utf-8"))
        man["binary_sha256"] = cache.sha256_file(stub)
        man_p.write_text(json.dumps(man, indent=2) + "\n", "utf-8")

        res = runner.run_shadow_one(
            model,
            self.tc,
            cache_dir=iso_cache,
            max_samples=50,
            max_steps=10,
            replay_traces=1,
        )
        self.assertEqual(res["backend"], "kova_shadow")
        self.assertEqual(res["overall"], "fail")
        self.assertTrue(any("mismatch" in e for e in res["errors"]), res["errors"])

    # ---- 6. All 6 cache invalidation axes ----

    def test_09_all_six_cache_invalidation_axes(self) -> None:
        d = pathlib.Path(tempfile.mkdtemp(prefix="qk-axes-", dir=self.tmp_root))
        dep = d / "helper_dep.qnt"
        dep.write_text("module helper_dep {\n  pure val K = 1\n}\n", "utf-8")
        main_q = d / "main_m.qnt"
        main_q.write_text(
            'module main_m {\n  import helper_dep.* from "./helper_dep"\n  var x: int\n  action init = x\' = K\n  action step = x\' = x\n  val inv_all = x == K\n}\n',
            "utf-8",
        )

        k_base, inputs = cache.compute_cache_key(main_q, self.tc)
        self.assertEqual(len(inputs["source_closure"]), 2)

        # Axis 1: direct source edit
        main_q.write_text(main_q.read_text("utf-8") + "// comment edit\n", "utf-8")
        k_src, _ = cache.compute_cache_key(main_q, self.tc)
        self.assertNotEqual(k_base, k_src)

        # Axis 2: transitive import edit
        dep.write_text("module helper_dep {\n  pure val K = 2\n}\n", "utf-8")
        k_imp, _ = cache.compute_cache_key(main_q, self.tc)
        self.assertNotEqual(k_src, k_imp)

        # Axis 3: Quint version / identity change
        tc_q = replace(self.tc, quint_version=self.tc.quint_version + "+next")
        k_qver, _ = cache.compute_cache_key(main_q, tc_q)
        self.assertNotEqual(k_imp, k_qver)

        # Axis 4: Kova binary SHA / compile flags / profile / bounds / invariant
        tc_k = replace(self.tc, kova_bin_sha="0" * 64)
        k_kova, _ = cache.compute_cache_key(main_q, tc_k)
        self.assertNotEqual(k_imp, k_kova)

        k_prof, _ = cache.compute_cache_key(main_q, self.tc, compile_profile="default")
        self.assertNotEqual(k_imp, k_prof)

        k_flag, _ = cache.compute_cache_key(main_q, self.tc, extra_kova_flags=("--verbose",))
        self.assertNotEqual(k_imp, k_flag)

        k_bnd, _ = cache.compute_cache_key(
            main_q,
            self.tc,
            bounds={"set_cap": 32, "list_cap": 64, "map_cap": 64, "max_plans": 512, "max_deadlock_retries": 4096},
        )
        self.assertNotEqual(k_imp, k_bnd)

        k_inv, _ = cache.compute_cache_key(main_q, self.tc, invariant_name="inv_other")
        self.assertNotEqual(k_imp, k_inv)

        # Axis 5: lowering script sources are hashed into key_inputs
        self.assertGreaterEqual(len(inputs["lowering_sources"]), 6)
        orig_hash_fn = cache.hash_lowering_sources
        try:
            cache.hash_lowering_sources = lambda: [("lower.py", "f" * 64)]  # type: ignore[assignment]
            k_low, _ = cache.compute_cache_key(main_q, self.tc)
            self.assertNotEqual(k_imp, k_low)
        finally:
            cache.hash_lowering_sources = orig_hash_fn  # type: ignore[assignment]

        # Axis 6: host arch override
        tc_arch = replace(self.tc, host_arch="Linux-x86_64")
        k_arch, _ = cache.compute_cache_key(main_q, tc_arch)
        self.assertNotEqual(k_imp, k_arch)

    # ---- 7. Concurrency, SIGTERM cancellation, worker budgets, CLI error handling ----

    def test_10_concurrent_six_process_build_same_key(self) -> None:
        conc_cache = self.tmp_root / "conc-cache"
        cmd = _cli_cmd(
            "compile",
            f"--cache-dir={conc_cache}",
            str(FIXTURES_DIR / "counter_record.qnt"),
        )
        procs = [
            subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=_cli_env())
            for _ in range(6)
        ]
        keys = set()
        for p in procs:
            out, err = p.communicate(timeout=60)
            self.assertEqual(p.returncode, 0, f"concurrent build failed: {err}\n{out}")
            rec = json.loads(out.strip())
            keys.add(rec["cache_key"])
        self.assertEqual(len(keys), 1)
        self.assertEqual(list((conc_cache / "tmp").iterdir()), [])
        self.assertEqual(len(list((conc_cache / "entries").iterdir())), 1)

    def test_11_sigterm_cancellation_leaves_clean_cache(self) -> None:
        sig_cache = self.tmp_root / "sig-cache"
        cmd = _cli_cmd(
            "compile",
            f"--cache-dir={sig_cache}",
            str(FIXTURES_DIR / "bounded_collections.qnt"),
        )
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=_cli_env())
        # Wait until build starts creating a tmp directory, then send SIGTERM.
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and not (sig_cache / "tmp").exists():
            time.sleep(0.05)
        time.sleep(0.3)
        p.send_signal(signal.SIGTERM)
        p.communicate(timeout=15)
        self.assertNotEqual(p.returncode, 0)
        if (sig_cache / "tmp").exists():
            self.assertEqual(list((sig_cache / "tmp").iterdir()), [], "orphaned tmp dir after SIGTERM")
        if (sig_cache / "entries").exists():
            for entry in (sig_cache / "entries").iterdir():
                # Any committed entry must be intact and pass SHA-256 verification.
                cache._verify_cached_entry(entry, entry.name)

    def test_12_worker_budgets_and_cli_fail_closed(self) -> None:
        saved = os.environ.get("QUINT_KOVA_WORKERS")
        try:
            os.environ.pop("QUINT_KOVA_WORKERS", None)
            b = runner.resolve_worker_budget()
            self.assertGreaterEqual(b["workers"], 1)
            self.assertEqual(b["source"], "default")

            os.environ["QUINT_KOVA_WORKERS"] = "3"
            b_env = runner.resolve_worker_budget()
            self.assertEqual(b_env["workers"], 3)
            self.assertEqual(b_env["source"], "env")

            b_cli = runner.resolve_worker_budget(2)
            self.assertEqual(b_cli["workers"], 2)
            self.assertEqual(b_cli["source"], "cli")

            with self.assertRaises(ValueError):
                runner.resolve_worker_budget(0)

            os.environ["QUINT_KOVA_WORKERS"] = "0"
            with self.assertRaises(ValueError):
                runner.resolve_worker_budget()
        finally:
            if saved is None:
                os.environ.pop("QUINT_KOVA_WORKERS", None)
            else:
                os.environ["QUINT_KOVA_WORKERS"] = saved

        # Invalid QUINT_KOVA_WORKERS exits 2 cleanly without traceback.
        bad_cli = subprocess.run(
            _cli_cmd("check-support", str(FIXTURES_DIR / "counter_record.qnt")),
            capture_output=True,
            text=True,
            env=_cli_env({"QUINT_KOVA_WORKERS": "0"}),
            timeout=30,
        )
        self.assertEqual(bad_cli.returncode, 2)
        self.assertIn("FAIL:", bad_cli.stderr)
        self.assertNotIn("Traceback", bad_cli.stderr)

        # Missing model path exits 2 cleanly without traceback.
        bad_path = subprocess.run(
            _cli_cmd("check-support", str(self.tmp_root / "does_not_exist.qnt")),
            capture_output=True,
            text=True,
            env=_cli_env(),
            timeout=30,
        )
        self.assertEqual(bad_path.returncode, 2)
        self.assertIn("FAIL:", bad_path.stderr)
        self.assertNotIn("Traceback", bad_path.stderr)

    # ---- 8. Regression tests covering all adversarial review findings ----

    def test_13_adversarial_review_regressions(self) -> None:
        # R-02: State.digest() handles negative i64 (< -1_000_000) and I64_MIN without checked u64 panic.
        neg_i64 = self._write_temp_qnt(
            "neg_digest",
            """module neg_digest {
  var x: int
  var s: Set[int]
  action init = all { x' = -9223372036854775808, s' = Set(-5000000, 9223372036854775800) }
  action step = all { x' = x, s' = s }
  val inv_all = x < -1000000
}
""",
        )
        art_neg = cache.compile_or_fetch(neg_i64, cache.typecheck_model(neg_i64, self.tc)[0], self.tc, cache_dir=self.shared_cache)
        r_neg = cache.run_managed([str(art_neg.binary_path), "--max-samples=20", "--max-steps=5"])
        self.assertEqual(r_neg["rc"], 0, r_neg["out"])

        # R-03: DAG-shared scalar fold (referenced twice in one expr) alpha-renames without duplicate var.
        shared_fold = self._write_temp_qnt(
            "shared_fold",
            """module shared_fold {
  var bag: Set[int]
  var total: int
  action init = all { bag' = Set(1, 2, 3), total' = 0 }
  action step = {
    val sum = bag.fold(0, (a, e) => a + e)
    all { sum > 0, bag' = bag, total' = sum + sum }
  }
  val inv_all = total == 0 or total == 12
  run test_double = init.then(step).expect(total == 12 and inv_all)
}
""",
        )
        sh_f = runner.run_shadow_one(shared_fold, self.tc, cache_dir=self.shared_cache, max_samples=50, max_steps=5, replay_traces=2)
        self.assertEqual(sh_f["overall"], "pass", sh_f)

        # R-04, R-05, R-06, R-07, R-10, R-14: fail-closed Unsupported pre-selection on unsound constructs.
        must_reject = [
            (
                "empty_map_setby",
                """module empty_map_setby {
  var m: int -> int
  action init = m' = Map()
  action step = m' = Map().setBy(1, v => v)
  val inv_all = true
}
""",
            ),
            (
                "unresolved_fold_map",
                """module unresolved_fold_map {
  var s: Set[int]
  var ok: bool
  action init = all { s' = Set(1), ok' = true }
  action step = {
    val r = s.fold({ a: Map(), b: 0 }, (acc, e) => { a: acc.a, b: acc.b + e })
    all { s' = s, ok' = r.b >= 0 }
  }
  val inv_all = ok
}
""",
            ),
            (
                "bigint_beyond_i128",
                """module bigint_beyond_i128 {
  var x: int
  action init = x' = 0
  action step = x' = 170141183460469231731687303715884105728
  val inv_all = x >= 0
}
""",
            ),
            (
                "non_run_test_def",
                """module non_run_test_def {
  var x: int
  action init = x' = 0
  action step = x' = x
  val inv_all = x == 0
  action test_as_action = init
}
""",
            ),
            (
                "set_fold_into_list",
                """module set_fold_into_list {
  var xs: List[str]
  action init = xs' = []
  action step = xs' = Set("z", "a", "m").fold([], (acc, e) => acc.append(e))
  val inv_all = true
}
""",
            ),
        ]
        for label, src in must_reject:
            with self.subTest(reject=label):
                p = self._write_temp_qnt(label, src)
                doc, _ = cache.typecheck_model(p, self.tc)
                with self.assertRaises(Unsupported, msg=f"{label} should raise Unsupported"):
                    lower.lower_typed_ast(doc)

        # R-04 eager evaluation parity: dropped record field, empty-set operand, and discarded _ param
        # MUST panic at runtime just like Quint 0.35 (never silently return a value).
        must_panic_eager = [
            (
                "partial_oneof_element",
                """module partial_oneof_element {
  var xs: List[int]
  var x: int
  action init = all { xs' = [], x' = 0 }
  action step = {
    nondet v = Set(xs.head(), 1).oneOf()
    all { xs' = xs, x' = v }
  }
  val inv_all = true
}
""",
                "head on empty list",
            ),
            (
                "drop_nontotal_field",
                """module drop_nontotal_field {
  var xs: List[int]
  var x: int
  action init = all { xs' = [], x' = 0 }
  action step = all { xs' = xs, x' = { a: xs.head(), b: 1 }.b }
  val inv_all = true
}
""",
                "head on empty list",
            ),
            (
                "partial_empty_set_contains",
                """module partial_empty_set_contains {
  var xs: List[int]
  var ok: bool
  action init = all { xs' = [], ok' = false }
  action step = all { xs' = xs, ok' = Set().contains(xs.head()) }
  val inv_all = true
}
""",
                "head on empty list",
            ),
            (
                "partial_discarded_param",
                """module partial_discarded_param {
  var xs: List[int]
  var ok: bool
  pure def ignore(_: int): bool = true
  action init = all { xs' = [], ok' = false }
  action step = all { xs' = xs, ok' = ignore(xs.head()) }
  val inv_all = true
}
""",
                "head on empty list",
            ),
            (
                "map_record_get_missing_drop",
                """module map_record_get_missing_drop {
  var mp: int -> { a: int, b: int }
  var y: int
  action init = all { mp' = Map(1 -> { a: 1, b: 2 }), y' = 0 }
  action step = all { mp' = mp, y' = mp.get(99).with("a", 5).a }
  val inv_all = true
}
""",
                "map get on missing key",
            ),
        ]
        for label, src, expected_msg in must_panic_eager:
            with self.subTest(eager_panic=label):
                p = self._write_temp_qnt(label, src)
                doc, _ = cache.typecheck_model(p, self.tc)
                art_ep = cache.compile_or_fetch(p, doc, self.tc, cache_dir=self.shared_cache)
                rp = cache.run_managed([str(art_ep.binary_path), "--max-samples=2", "--max-steps=2"])
                self.assertNotEqual(rp["rc"], 0, f"{label} silently skipped partial error: {rp['out']}")
                self.assertIn(expected_msg, rp["out"])

        # R-10: itf.py parses ANSI output, Quint 0.35 failed test format, and Infinity traces/sec.
        from quint_kova import itf as itf_mod
        self.assertEqual(
            itf_mod.parse_quint_test_output("\x1b[32mok\x1b[0m test_good passed\n  1) test_bad failed after 1 test(s)\n"),
            {"test_good": "pass", "test_bad": "fail"},
        )
        sim_inf = itf_mod.parse_quint_sim_output("\x1b[32m[ok]\x1b[0m No violation found (0ms at Infinity traces/second).")
        self.assertTrue(sim_inf["ok"])

        # R-10: 0-test model exits non-zero on standalone --tests (matching Quint 0.35).
        r_notests = cache.run_managed([str(art_neg.binary_path), "--tests"])
        self.assertNotEqual(r_notests["rc"], 0)

        # R-12: generated binary CLI fails closed on unknown flags, empty values, zero samples, overflow.
        for bad_flag in ("--bogus", "--max-samples=", "--max-samples=0", "--max-steps=0", "--seed=99999999999999999999999"):
            rf = cache.run_managed([str(art_neg.binary_path), bad_flag])
            self.assertNotEqual(rf["rc"], 0, f"CLI accepted bad flag {bad_flag}: {rf['out']}")

        # R-14: String interning is canonicalized lexicographically (independent of AST encounter order).
        lex_canon = self._write_temp_qnt(
            "lex_str_canon",
            """module lex_str_canon {
  var s: Set[str]
  action init = s' = Set("z", "a", "m")
  action step = s' = s
  val inv_all = s.size() == 3
}
""",
        )
        m_lex = lower.lower_typed_ast(cache.typecheck_model(lex_canon, self.tc)[0])
        self.assertEqual(list(m_lex.strings.keys()), ["a", "m", "z"])
        self.assertEqual(list(m_lex.strings.values()), [1, 2, 3])

        # R-15: Local env variable shadowing top-level action evaluates bool guard, not action.
        shadow_act = self._write_temp_qnt(
            "shadow_act",
            """module shadow_act {
  var x: int
  action bump = x' = x + 1
  action guard_step(bump: bool): bool = all { bump, x' = x + 2 }
  action init = x' = 0
  action step = any { guard_step(true), bump }
  val inv_all = x >= 0
  run test_shadow = init.then(guard_step(true)).expect(x == 2)
}
""",
        )
        sh_sa = runner.run_shadow_one(shadow_act, self.tc, cache_dir=self.shared_cache, max_samples=50, max_steps=5, replay_traces=2)
        self.assertEqual(sh_sa["overall"], "pass", sh_sa)

        # R-09 & R-17: compiler_env invalidates key; commented imports ignored; parent imports share key across dirs.
        wt_a = pathlib.Path(tempfile.mkdtemp(prefix="qk-wta-", dir=self.tmp_root))
        wt_b = pathlib.Path(tempfile.mkdtemp(prefix="qk-wtb-", dir=self.tmp_root))
        for wt in (wt_a, wt_b):
            (wt / "sub").mkdir()
            (wt / "common.qnt").write_text("module common { pure val C = 1 }\n", "utf-8")
            (wt / "sub/m.qnt").write_text(
                '/* import ghost.* from "./missing" */\n'
                '// import ghost2.* from "./missing2"\n'
                'module m {\n  import common.* from "../common"\n  var x: int\n  action init = x\' = C\n  action step = x\' = x\n  val inv_all = x == C\n}\n',
                "utf-8",
            )
        ka, _ = cache.compute_cache_key(wt_a / "sub/m.qnt", self.tc)
        kb, _ = cache.compute_cache_key(wt_b / "sub/m.qnt", self.tc)
        self.assertEqual(ka, kb, "parent relative import should share cache key across worktrees")

        os.environ["KOVA_CACHE_KEY_PROBE_TEST"] = "1"
        try:
            k_env, _ = cache.compute_cache_key(wt_a / "sub/m.qnt", self.tc)
            self.assertNotEqual(ka, k_env, "KOVA_* env var must invalidate cache key")
        finally:
            os.environ.pop("KOVA_CACHE_KEY_PROBE_TEST", None)

        # R-01: Immutable cache entry is never swapped/removed when run_kova_tests=True on cache hit.
        imm_cache = self.tmp_root / "imm-cache"
        fc = FIXTURES_DIR / "counter_record.qnt"
        fc_doc, _ = cache.typecheck_model(fc, self.tc)
        art1 = cache.compile_or_fetch(fc, fc_doc, self.tc, cache_dir=imm_cache)
        ino1 = art1.binary_path.stat().st_ino
        art2 = cache.compile_or_fetch(fc, fc_doc, self.tc, cache_dir=imm_cache, run_kova_tests=True)
        self.assertTrue(art2.cache_hit)
        self.assertEqual(art2.binary_path.stat().st_ino, ino1, "immutable cached binary inode must never be replaced")

    # ---- 9. Extended semantic classes (tuples, nested maps, nondet init, range) ----

    def test_14_extended_classes_default_release_sanitize(self) -> None:
        ext_models = [
            (
                "syn_class4_tuples",
                """module syn_class4_tuples {
  var pairs: Set[(int, str)]
  var idx: (int, str) -> int
  action init = all { pairs' = Set((1, "a")), idx' = Map((1, "a") -> 10) }
  action addPair(k: int, tag: str): bool = all {
    pairs' = pairs.union(Set((k, tag))),
    idx' = idx.put((k, tag), k * 10),
  }
  action step = {
    nondet k = Set(1, 2).oneOf()
    nondet tag = Set("a", "b").oneOf()
    addPair(k, tag)
  }
  val inv_all = pairs.size() >= 1 and idx.keys().subseteq(pairs)
  run test_tuple_map = init.then(addPair(2, "b")).expect(pairs.size() == 2 and idx.get((2, "b")) == 20)
}
""",
            ),
            (
                "syn_class5_nested_map_flatten",
                """module syn_class5_nested_map_flatten {
  var groups: str -> Set[int]
  action init = groups' = Map("a" -> Set(1), "b" -> Set(2))
  action addVal(g: str, v: int): bool = groups' = groups.put(g, groups.get(g).union(Set(v)))
  action step = {
    nondet g = groups.keys().oneOf()
    nondet v = 1.to(3).oneOf()
    addVal(g, v)
  }
  val inv_all = groups.keys().map(k => groups.get(k)).flatten().subseteq(1.to(3))
  run test_nested_flatten = init.then(addVal("a", 3)).expect(groups.get("a") == Set(1, 3) and inv_all)
}
""",
            ),
            (
                "syn_class6_nondet_init_range",
                """module syn_class6_nondet_init_range {
  var xs: List[int]
  action init = {
    nondet n = Set(1, 2).oneOf()
    xs' = range(0, n)
  }
  action pushVal(v: int): bool = all {
    xs.length() < 4,
    xs' = xs.append(v),
  }
  action step = {
    nondet v = 0.to(xs.length()).oneOf()
    pushVal(v)
  }
  val inv_all = xs.length() >= 1 and xs.length() <= 4
  run test_nondet_init_run = init.then(pushVal(1)).expect(xs.length() >= 2 and inv_all)
}
""",
            ),
        ]
        for label, src in ext_models:
            model = self._write_temp_qnt(label, src)
            with self.subTest(model=label):
                res = runner.run_shadow_one(
                    model,
                    self.tc,
                    cache_dir=self.shared_cache,
                    sim_threads=1,
                    max_samples=500,
                    max_steps=20,
                    replay_traces=4,
                    seed="0x5151",
                    compile_profile="release",
                    verify_sanitizer=True,
                )
                self.assertEqual(res["backend"], "kova_shadow", res)
                self.assertEqual(res["overall"], "pass", res.get("errors"))
                self.assertEqual(res["errors"], [])
                self.assertEqual(res["quint"]["named_tests"], res["kova"]["named_tests"])

                ast_doc, _ = cache.typecheck_model(model, self.tc)
                art_def = cache.compile_or_fetch(
                    model,
                    ast_doc,
                    self.tc,
                    cache_dir=self.shared_cache,
                    compile_profile="default",
                    run_kova_tests=True,
                )
                t_res = cache.run_managed([str(art_def.binary_path), "--tests"])
                self.assertEqual(t_res["rc"], 0, t_res["out"])

    def test_15_extended_negative_invariant_mutations(self) -> None:
        from quint_kova import itf as itf_mod

        cases = [
            (
                "mut_nondet_init_range",
                """module mut_nondet_init_range {
  var xs: List[int]
  action init = {
    nondet n = Set(1, 2).oneOf()
    xs' = range(0, n)
  }
  action step = all { xs.length() < 4, xs' = xs.append(xs.length()) }
  val inv_all = xs.length() < 3
}
""",
            ),
            (
                "mut_nested_map_size",
                """module mut_nested_map_size {
  var m: str -> Set[int]
  action init = m' = Map("a" -> Set(1))
  action step = {
    nondet v = 1.to(4).oneOf()
    m' = m.put("a", m.get("a").union(Set(v)))
  }
  val inv_all = m.get("a").size() < 3
}
""",
            ),
        ]
        for label, src in cases:
            with self.subTest(case=label):
                bad_path = self._write_temp_qnt(label, src)
                ast_doc, _ = cache.typecheck_model(bad_path, self.tc)
                art = cache.compile_or_fetch(bad_path, ast_doc, self.tc, cache_dir=self.shared_cache)

                sim = cache.run_managed([str(art.binary_path), "--max-samples=200", "--max-steps=20", "--seed=0x1234"])
                self.assertNotEqual(sim["rc"], 0, f"mutated {label} unexpectedly passed sim: {sim['out']}")
                self.assertIn("invariant violated", sim["out"])

                itf_p = bad_path.parent / "counterexample.itf.json"
                qexp = cache.run_managed([
                    str(self.tc.quint_bin), "run", str(bad_path),
                    "--backend=rust", "--n-threads=1", "--max-samples=200", "--max-steps=20",
                    "--invariant=inv_all", "--seed=0x1234", "--out-itf", str(itf_p),
                ])
                self.assertNotEqual(qexp["rc"], 0, f"Quint did not violate mutated {label}: {qexp['out']}")
                tok_text, _ = itf_mod.encode_itf_file(itf_p, art.meta)
                tok_p = bad_path.parent / "counterexample.tok"
                tok_p.write_text(tok_text, "utf-8")
                rep = cache.run_managed([str(art.binary_path), f"--replay={tok_p}"])
                self.assertNotEqual(rep["rc"], 0, f"mutated {label} unexpectedly passed replay: {rep['out']}")
                self.assertIn("REPLAY FAIL invariant false", rep["out"])

                sh = runner.run_shadow_one(
                    bad_path,
                    self.tc,
                    cache_dir=self.shared_cache,
                    max_samples=200,
                    max_steps=20,
                    replay_traces=0,
                    seed="0x1234",
                )
                self.assertEqual(sh["backend"], "kova_shadow")
                self.assertEqual(sh["overall"], "fail")

    def test_16_phase2_capacity_overflow_and_runtime_traps(self) -> None:
        bounds_tiny = {
            "set_cap": 4,
            "list_cap": 4,
            "map_cap": 4,
            "nested_map_cap": 3,
            "inner_set_cap": 3,
            "inner_list_cap": 3,
            "max_plans": 64,
            "max_deadlock_retries": 64,
        }

        # 16a. BsetRec capacity overflow
        bsetrec_ovf = self._write_temp_qnt(
            "bsetrec_ovf",
            """module bsetrec_ovf {
  var n: int
  var bag: Set[{ a: int, b: int }]
  action init = all { n' = 0, bag' = Set() }
  action step = all { n' = n + 1, bag' = bag.union(Set({ a: n, b: n + 1 })) }
  val inv_all = true
}
""",
        )
        art = cache.compile_or_fetch(
            bsetrec_ovf, cache.typecheck_model(bsetrec_ovf, self.tc)[0], self.tc,
            cache_dir=self.shared_cache, bounds=bounds_tiny,
        )
        r = cache.run_managed([str(art.binary_path), "--max-samples=2", "--max-steps=8"])
        self.assertNotEqual(r["rc"], 0)
        self.assertIn("set capacity exceeded", r["out"])

        # 16b. BlistRec capacity overflow
        blistrec_ovf = self._write_temp_qnt(
            "blistrec_ovf",
            """module blistrec_ovf {
  var n: int
  var xs: List[(int, int)]
  action init = all { n' = 0, xs' = [] }
  action step = all { n' = n + 1, xs' = xs.append((n, n + 1)) }
  val inv_all = true
}
""",
        )
        art = cache.compile_or_fetch(
            blistrec_ovf, cache.typecheck_model(blistrec_ovf, self.tc)[0], self.tc,
            cache_dir=self.shared_cache, bounds=bounds_tiny,
        )
        r = cache.run_managed([str(art.binary_path), "--max-samples=2", "--max-steps=8"])
        self.assertNotEqual(r["rc"], 0)
        self.assertIn("list capacity exceeded", r["out"])

        # 16c. BmapSet key capacity overflow
        bmapset_key_ovf = self._write_temp_qnt(
            "bmapset_key_ovf",
            """module bmapset_key_ovf {
  var n: int
  var mp: int -> Set[int]
  action init = all { n' = 0, mp' = Map() }
  action step = all { n' = n + 1, mp' = mp.put(n, Set(n)) }
  val inv_all = true
}
""",
        )
        art = cache.compile_or_fetch(
            bmapset_key_ovf, cache.typecheck_model(bmapset_key_ovf, self.tc)[0], self.tc,
            cache_dir=self.shared_cache, bounds=bounds_tiny,
        )
        r = cache.run_managed([str(art.binary_path), "--max-samples=2", "--max-steps=8"])
        self.assertNotEqual(r["rc"], 0)
        self.assertIn("nested map/collection capacity exceeded", r["out"])

        # 16d. BmapSet inner Set capacity overflow
        bmapset_inner_ovf = self._write_temp_qnt(
            "bmapset_inner_ovf",
            """module bmapset_inner_ovf {
  var n: int
  var mp: int -> Set[int]
  action init = all { n' = 0, mp' = Map(1 -> Set()) }
  action step = all { n' = n + 1, mp' = mp.setBy(1, s => s.union(Set(n))) }
  val inv_all = true
}
""",
        )
        art = cache.compile_or_fetch(
            bmapset_inner_ovf, cache.typecheck_model(bmapset_inner_ovf, self.tc)[0], self.tc,
            cache_dir=self.shared_cache, bounds=bounds_tiny,
        )
        r = cache.run_managed([str(art.binary_path), "--max-samples=2", "--max-steps=8"])
        self.assertNotEqual(r["rc"], 0)
        self.assertIn("nested map/collection capacity exceeded", r["out"])

        # 16e. BmapList inner List capacity overflow
        bmaplist_inner_ovf = self._write_temp_qnt(
            "bmaplist_inner_ovf",
            """module bmaplist_inner_ovf {
  var n: int
  var mp: int -> List[int]
  action init = all { n' = 0, mp' = Map(1 -> []) }
  action step = all { n' = n + 1, mp' = mp.setBy(1, xs => xs.append(n)) }
  val inv_all = true
}
""",
        )
        art = cache.compile_or_fetch(
            bmaplist_inner_ovf, cache.typecheck_model(bmaplist_inner_ovf, self.tc)[0], self.tc,
            cache_dir=self.shared_cache, bounds=bounds_tiny,
        )
        r = cache.run_managed([str(art.binary_path), "--max-samples=2", "--max-steps=8"])
        self.assertNotEqual(r["rc"], 0)
        self.assertIn("nested map/collection capacity exceeded", r["out"])

        # 16f. Empty dynamic runtime-state oneOf deadlock trap
        empty_dyn_oneof = self._write_temp_qnt(
            "empty_dyn_oneof",
            """module empty_dyn_oneof {
  var bag: Set[int]
  action init = bag' = Set(1)
  action step = {
    nondet x = bag.oneOf()
    bag' = bag.exclude(Set(x))
  }
  val inv_all = true
}
""",
        )
        art = cache.compile_or_fetch(
            empty_dyn_oneof, cache.typecheck_model(empty_dyn_oneof, self.tc)[0], self.tc,
            cache_dir=self.shared_cache, bounds=bounds_tiny,
        )
        r = cache.run_managed([str(art.binary_path), "--max-samples=2", "--max-steps=5"])
        self.assertNotEqual(r["rc"], 0)
        self.assertIn("deadlock or retry bound exhausted", r["out"])

        # 16g. range(lo, hi) list capacity overflow trap
        range_ovf = self._write_temp_qnt(
            "range_ovf",
            """module range_ovf {
  var xs: List[int]
  action init = xs' = []
  action step = xs' = range(0, 10)
  val inv_all = true
}
""",
        )
        art = cache.compile_or_fetch(
            range_ovf, cache.typecheck_model(range_ovf, self.tc)[0], self.tc,
            cache_dir=self.shared_cache, bounds=bounds_tiny,
        )
        r = cache.run_managed([str(art.binary_path), "--max-samples=2", "--max-steps=3"])
        self.assertNotEqual(r["rc"], 0)
        self.assertIn("list capacity exceeded", r["out"])

        # 16h. idiv divide-by-zero and I64_MIN / -1 overflow traps
        idiv_zero = self._write_temp_qnt(
            "idiv_zero",
            """module idiv_zero {
  var x: int
  action init = x' = 10
  action step = x' = x / 0
  val inv_all = true
}
""",
        )
        art = cache.compile_or_fetch(
            idiv_zero, cache.typecheck_model(idiv_zero, self.tc)[0], self.tc,
            cache_dir=self.shared_cache,
        )
        r = cache.run_managed([str(art.binary_path), "--max-samples=2", "--max-steps=2"])
        self.assertNotEqual(r["rc"], 0)
        self.assertIn("division by zero", r["out"])

        idiv_min = self._write_temp_qnt(
            "idiv_min",
            """module idiv_min {
  var x: int
  action init = x' = -9223372036854775808
  action step = x' = x / -1
  val inv_all = true
}
""",
        )
        art = cache.compile_or_fetch(
            idiv_min, cache.typecheck_model(idiv_min, self.tc)[0], self.tc,
            cache_dir=self.shared_cache,
        )
        r = cache.run_managed([str(art.binary_path), "--max-samples=2", "--max-steps=2"])
        self.assertNotEqual(r["rc"], 0)
        self.assertIn("integer overflow", r["out"])

        # 16i. Ambiguous dynamic oneOf inside directed test must panic fail-closed (never guess)
        ambig_dir = self._write_temp_qnt(
            "ambig_dir_oneof",
            """module ambig_dir_oneof {
  var bag: Set[int]
  var picked: int
  action init = all { bag' = Set(1, 2), picked' = 0 }
  action pick = {
    nondet x = bag.oneOf()
    all { bag' = bag, picked' = x }
  }
  action step = pick
  val inv_all = true
  run test_ambig = init.then(pick).expect(picked > 0)
}
""",
        )
        art = cache.compile_or_fetch(
            ambig_dir, cache.typecheck_model(ambig_dir, self.tc)[0], self.tc,
            cache_dir=self.shared_cache,
        )
        r = cache.run_managed([str(art.binary_path), "--tests"])
        self.assertNotEqual(r["rc"], 0)
        self.assertIn("ambiguous nondeterministic step in directed test", r["out"])

        # 16j. Lazy Quint `val` parity: partial `val` guarded in action does not spuriously panic
        lazy_val = self._write_temp_qnt(
            "lazy_val_parity",
            """module lazy_val_parity {
  var mp: int -> int
  var last: int
  action init = all { mp' = Map(), last' = 0 }
  action read_one = {
    val v = mp.get(1)
    all { mp.keys().contains(1), mp' = mp, last' = v }
  }
  action put_one = all { mp' = mp.put(1, 42), last' = last }
  action step = any { read_one, put_one }
  val inv_all = last == 0 or last == 42
  run test_lazy = init.then(read_one.fail())
}
""",
        )
        sh_lv = runner.run_shadow_one(
            lazy_val, self.tc, cache_dir=self.shared_cache, max_samples=50, max_steps=5, replay_traces=2
        )
        self.assertEqual(sh_lv["overall"], "pass", sh_lv)

    def test_17_phase2_adversarial_review_regressions(self) -> None:
        from quint_kova import emit as emit_mod
        from quint_kova import itf as itf_mod

        # P0-1: fold_proj dead-field elimination must preserve errors & traps on unprojected fields.
        p01_cases = [
            (
                "fold_dead_body_div0",
                """module fold_dead_body_div0 {
  var y: int
  action init = y' = 0
  action step = y' = [1].foldl({ a: 0, b: 0 }, (acc, x) => { a: acc.a + x, b: 1 / 0 }).a
  val inv_all = true
}
""",
                "division by zero",
            ),
            (
                "fold_dead_init_div0",
                """module fold_dead_init_div0 {
  var xs: List[int]
  var y: int
  action init = all { xs' = [], y' = 0 }
  action step = all { xs' = xs, y' = xs.foldl({ a: 0, b: 1 / 0 }, (acc, _) => acc).a }
  val inv_all = true
}
""",
                "division by zero",
            ),
            (
                "fold_dead_body_overflow",
                """module fold_dead_body_overflow {
  var y: int
  action init = y' = 0
  action step = y' = [1, 2].foldl({ a: 0, b: 4611686018427387904 }, (acc, x) => { a: acc.a + x, b: acc.b + acc.b }).a
  val inv_all = true
}
""",
                "overflow",
            ),
        ]
        for label, src, expected in p01_cases:
            with self.subTest(p01=label):
                p = self._write_temp_qnt(label, src)
                art = cache.compile_or_fetch(
                    p, cache.typecheck_model(p, self.tc)[0], self.tc,
                    cache_dir=self.shared_cache, compile_profile="release",
                )
                r = cache.run_managed([str(art.binary_path), "--max-samples=2", "--max-steps=2"])
                self.assertNotEqual(r["rc"], 0, f"{label} silently dropped dead-field error: {r['out']}")
                self.assertIn(expected, r["out"].lower())

        # P0-2: eager call-by-value arguments must still trap when bound to lazy val, guarded actionAll, or empty nondet.
        p02_cases = [
            (
                "arg_lazy_val_unused",
                """module arg_lazy_val_unused {
  var ok: bool
  pure def f1(p: int): bool = { val unused = p; true }
  action init = ok' = true
  action step = ok' = f1(1 / 0)
  val inv_all = ok
}
""",
            ),
            (
                "arg_lazy_val_guarded_action",
                """module arg_lazy_val_guarded_action {
  var x: int
  action a1(p: int): bool = { val v = p; all { false, x' = v } }
  action init = x' = 0
  action step = any { a1(1 / 0), x' = x }
  val inv_all = true
}
""",
            ),
            (
                "arg_empty_nondet_action",
                """module arg_empty_nondet_action {
  var x: int
  action a2(p: int): bool = { nondet k = Set().oneOf(); x' = p + k }
  action init = x' = 0
  action step = any { a2(1 / 0), x' = x }
  val inv_all = true
}
""",
            ),
        ]
        for label, src in p02_cases:
            with self.subTest(p02=label):
                p = self._write_temp_qnt(label, src)
                art = cache.compile_or_fetch(p, cache.typecheck_model(p, self.tc)[0], self.tc, cache_dir=self.shared_cache)
                r = cache.run_managed([str(art.binary_path), "--max-samples=20", "--max-steps=5"])
                self.assertNotEqual(r["rc"], 0, f"{label} skipped eager call arg error: {r['out']}")
                self.assertIn("division by zero", r["out"])

        # P0-3: .fail() must NEVER invert QNT513 (prior disabled), QNT508 (expect false), or ambiguous steps into PASS.
        p03_cases = [
            (
                "fail_prior_disabled_qnt513",
                """module fail_prior_disabled_qnt513 {
  var x: int
  action init = x' = 0
  action disabled = all { false, x' = 1 }
  action ok = x' = x + 1
  action step = ok
  val inv_all = true
  run test_qnt513 = init.then(disabled).then(ok).fail()
}
""",
                "prior step failed before .fail()",
            ),
            (
                "fail_expect_false_qnt508",
                """module fail_expect_false_qnt508 {
  var x: int
  action init = x' = 0
  action ok = x' = x + 1
  action step = ok
  val inv_all = true
  run test_qnt508 = init.then(ok).expect(false).fail()
}
""",
                "expect failed inside .fail() test",
            ),
            (
                "fail_ambig_static",
                """module fail_ambig_static {
  var x: int
  action init = x' = 0
  action ambig = any { x' = 1, x' = 2 }
  action step = ambig
  val inv_all = true
  run test_ambig = init.then(ambig).fail()
}
""",
                "ambiguous nondeterministic step in directed test",
            ),
        ]
        for label, src, expected in p03_cases:
            with self.subTest(p03=label):
                p = self._write_temp_qnt(label, src)
                art = cache.compile_or_fetch(p, cache.typecheck_model(p, self.tc)[0], self.tc, cache_dir=self.shared_cache)
                r = cache.run_managed([str(art.binary_path), "--tests"])
                self.assertNotEqual(r["rc"], 0, f"{label} falsely passed .fail(): {r['out']}")
                self.assertIn(expected, r["out"])

        # P1-1: --expect-terminal catches non-terminal truncated traces and accepts genuinely terminal traces;
        # runner.py sim supports --allow-terminal and reports terminal_traces=.
        term_qnt = self._write_temp_qnt(
            "expect_terminal_check",
            """module expect_terminal_check {
  var n: int
  action init = n' = 0
  action step = all { n < 2, n' = n + 1 }
  val inv_all = n <= 2
  run test_two = init.then(step).then(step).expect(n == 2)
}
""",
        )
        art_term = cache.compile_or_fetch(
            term_qnt, cache.typecheck_model(term_qnt, self.tc)[0], self.tc, cache_dir=self.shared_cache
        )
        tok_terminal = term_qnt.parent / "terminal.tok"
        tok_terminal.write_text("3\n0\n1\n2\n", "utf-8")
        r_ok = cache.run_managed([str(art_term.binary_path), f"--replay={tok_terminal}", "--expect-terminal"])
        self.assertEqual(r_ok["rc"], 0, r_ok["out"])

        tok_nonterm = term_qnt.parent / "nonterm.tok"
        tok_nonterm.write_text("2\n0\n1\n", "utf-8")
        r_bad = cache.run_managed([str(art_term.binary_path), f"--replay={tok_nonterm}", "--expect-terminal"])
        self.assertNotEqual(r_bad["rc"], 0, r_bad["out"])
        self.assertIn("expected terminal state", r_bad["out"])

        r_cli_sim = subprocess.run(
            _cli_cmd(
                "sim",
                f"--cache-dir={self.shared_cache}",
                "--allow-terminal",
                "--max-samples=20",
                "--max-steps=5",
                str(term_qnt),
            ),
            capture_output=True,
            text=True,
            env=_cli_env(),
            timeout=60,
        )
        self.assertEqual(r_cli_sim.returncode, 0, r_cli_sim.stdout + r_cli_sim.stderr)
        self.assertIn("terminal_traces=20", r_cli_sim.stdout)

        # P1-2: Local pure def shadowing top-level action resolves to local pure def in action guard & filter.
        shadow_pure = self._write_temp_qnt(
            "shadow_local_puredef",
            """module shadow_local_puredef {
  var x: int
  action check_it(v: int): bool = x' = v + 100
  action init = x' = 0
  action step = {
    pure def check_it(v: int): bool = v == 0
    all { check_it(x), Set(0, 1).filter(check_it) == Set(0), x' = x }
  }
  val inv_all = x == 0
  run test_shadow_pure = init.then(step).expect(x == 0)
}
""",
        )
        sh_sp = runner.run_shadow_one(shadow_pure, self.tc, cache_dir=self.shared_cache, max_samples=20, max_steps=4, replay_traces=2)
        self.assertEqual(sh_sp["overall"], "pass", sh_sp)

        # P1-3: BsetRec literal > 64 elements fails closed under default set_cap=128.
        big_tup_elems = ", ".join(f"({i}, {i})" for i in range(65))
        big_bsetrec = self._write_temp_qnt(
            "bsetrec_lit_65",
            f"""module bsetrec_lit_65 {{
  var s: Set[(int, int)]
  action init = s' = Set({big_tup_elems})
  action step = s' = s
  val inv_all = true
}}
""",
        )
        with self.assertRaises(Unsupported):
            lower.lower_typed_ast(cache.typecheck_model(big_bsetrec, self.tc)[0])

        # P1-4: 0.reps(...) rejected fail-closed (Quint raises QNT502).
        zero_reps = self._write_temp_qnt(
            "zero_reps",
            """module zero_reps {
  var x: int
  action init = x' = 0
  action step = x' = x + 1
  val inv_all = true
  run test_zero = init.then(0.reps(_ => step))
}
""",
        )
        with self.assertRaises(Unsupported):
            lower.lower_typed_ast(cache.typecheck_model(zero_reps, self.tc)[0])

        # P1-5: Guarded branches in multi-init directed tests skip disabled init branches and fail if 0 enabled.
        guarded_init = self._write_temp_qnt(
            "guarded_multi_init",
            """module guarded_multi_init {
  var x: int
  action init = any { all { false, x' = 1 }, all { true, x' = 2 } }
  action step = x' = x
  val inv_all = x == 2
  run test_guarded_ok = init.then(step).expect(x == 2)
}
""",
        )
        sh_gi = runner.run_shadow_one(guarded_init, self.tc, cache_dir=self.shared_cache, max_samples=20, max_steps=3, replay_traces=2)
        self.assertEqual(sh_gi["overall"], "pass", sh_gi)

        all_disabled_init = self._write_temp_qnt(
            "all_disabled_multi_init",
            """module all_disabled_multi_init {
  var x: int
  action init = any { all { false, x' = 1 }, all { false, x' = 2 } }
  action step = x' = x
  val inv_all = true
  run test_none_enabled = init.expect(true)
}
""",
        )
        art_adi = cache.compile_or_fetch(
            all_disabled_init, cache.typecheck_model(all_disabled_init, self.tc)[0], self.tc, cache_dir=self.shared_cache
        )
        r_adi = cache.run_managed([str(art_adi.binary_path), "--tests"])
        self.assertNotEqual(r_adi["rc"], 0, f"all-disabled multi-init test unexpectedly passed: {r_adi['out']}")

        # P1-6: Set.fold accumulating into Class 5 Map[K -> List[V]] rejected fail-closed.
        set_fold_map_list = self._write_temp_qnt(
            "set_fold_map_list",
            """module set_fold_map_list {
  var mp: int -> List[str]
  action init = mp' = Map(1 -> [])
  action step = mp' = Set("z", "a").fold(Map(1 -> []), (m, e) => m.setBy(1, xs => xs.append(e)))
  val inv_all = true
}
""",
        )
        with self.assertRaises(Unsupported):
            lower.lower_typed_ast(cache.typecheck_model(set_fold_map_list, self.tc)[0])

        # P1-7 & P2-4: range(lo, hi) edge cases, negative idiv, Set(Set(), Set()).flatten(), Map duplicate keys,
        # and BmapNk* (compound-key nested Map) ITF round-trip + shadow parity.
        arith_and_coll = self._write_temp_qnt(
            "arith_range_flatten_bmapnk",
            """module arith_range_flatten_bmapnk {
  var ok: bool
  var mp: (int, int) -> Set[int]
  var flat_s: Set[int]
  action init = all {
    ok' = true,
    mp' = Map((1, 2) -> Set(10), (1, 2) -> Set(20), (2, 1) -> Set()),
    flat_s' = Set(Set(), Set()).flatten(),
  }
  action step = all {
    ok' = and {
      range(5, 5) == [],
      range(5, 2) == [],
      range(-3, 2) == [-3, -2, -1, 0, 1],
      (-7) / 2 == -3,
      7 / (-2) == -3,
      (-7) / (-2) == 3,
      mp.get((1, 2)) == Set(20),
      flat_s == Set(),
    },
    mp' = mp.setBy((2, 1), old => old.union(Set(99))),
    flat_s' = Set(Set(), Set()).flatten(),
  }
  val inv_all = ok
  run test_edges = init.then(step).expect(ok and mp.get((2, 1)) == Set(99))
}
""",
        )
        sh_ac = runner.run_shadow_one(
            arith_and_coll, self.tc, cache_dir=self.shared_cache,
            max_samples=30, max_steps=4, replay_traces=2, verify_sanitizer=True,
        )
        self.assertEqual(sh_ac["overall"], "pass", sh_ac)

        # P2-4: BmapNk* overflow trap, Map duplicate key eager error, and tuples(Set(), Set(1/0)) eager error.
        bounds_tiny = {"set_cap": 4, "list_cap": 4, "map_cap": 4, "nested_map_cap": 2, "inner_set_cap": 2, "inner_list_cap": 2}
        bmapnk_ovf = self._write_temp_qnt(
            "bmapnk_ovf",
            """module bmapnk_ovf {
  var n: int
  var mp: (int, int) -> Set[int]
  action init = all { n' = 0, mp' = Map() }
  action step = all { n' = n + 1, mp' = mp.put((n, n), Set(n)) }
  val inv_all = true
}
""",
        )
        art_nk = cache.compile_or_fetch(
            bmapnk_ovf, cache.typecheck_model(bmapnk_ovf, self.tc)[0], self.tc,
            cache_dir=self.shared_cache, bounds=bounds_tiny,
        )
        r_nk = cache.run_managed([str(art_nk.binary_path), "--max-samples=2", "--max-steps=5"])
        self.assertNotEqual(r_nk["rc"], 0)
        self.assertIn("nested map/collection capacity exceeded", r_nk["out"])

        dup_key_err = self._write_temp_qnt(
            "map_dup_key_eager",
            """module map_dup_key_eager {
  var mp: int -> int
  action init = mp' = Map(1 -> 1)
  action step = mp' = Map(1 -> (1 / 0), 1 -> 2)
  val inv_all = true
}
""",
        )
        art_dk = cache.compile_or_fetch(
            dup_key_err, cache.typecheck_model(dup_key_err, self.tc)[0], self.tc, cache_dir=self.shared_cache
        )
        r_dk = cache.run_managed([str(art_dk.binary_path), "--max-samples=2", "--max-steps=2"])
        self.assertNotEqual(r_dk["rc"], 0)
        self.assertIn("division by zero", r_dk["out"])

        tup_empty_err = self._write_temp_qnt(
            "tuples_empty_eager",
            """module tuples_empty_eager {
  var s: Set[(int, int)]
  action init = s' = Set()
  action step = s' = tuples(Set(), Set(1 / 0))
  val inv_all = true
}
""",
        )
        art_te = cache.compile_or_fetch(
            tup_empty_err, cache.typecheck_model(tup_empty_err, self.tc)[0], self.tc, cache_dir=self.shared_cache
        )
        r_te = cache.run_managed([str(art_te.binary_path), "--max-samples=2", "--max-steps=2"])
        self.assertNotEqual(r_te["rc"], 0)
        self.assertIn("division by zero", r_te["out"])

        # P2-1 & P2-3: Partial bounds normalization matches full normalized bounds; CodeEmitter rejects inner_cap > outer_cap.
        k_part, _ = cache.compute_cache_key(arith_and_coll, self.tc, bounds={"set_cap": 16})
        k_full, _ = cache.compute_cache_key(
            arith_and_coll,
            self.tc,
            bounds=cache._normalize_bounds({"set_cap": 16}),
        )
        self.assertEqual(k_part, k_full)
        low_ac = lower.lower_typed_ast(cache.typecheck_model(arith_and_coll, self.tc)[0])
        with self.assertRaises(ValueError):
            emit_mod.CodeEmitter(low_ac, set_cap=4, inner_set_cap=8)
        with self.assertRaises(ValueError):
            emit_mod.CodeEmitter(low_ac, list_cap=4, inner_list_cap=8)
        self.assertIsNotNone(itf_mod)

    # ---- 18. Deep nested collections, adaptive capacities, overflow traps & sanitize ----

    def test_18_deep_nested_collections_adaptive_caps_and_sanitize(self) -> None:
        deep_qnt = self._write_temp_qnt(
            "deep_nested_colls",
            """module deep_nested_colls {
  type Item = { tag: str, score: int }
  var by_group: str -> List[Item]
  var buckets: List[Set[int]]
  var clusters: Set[Set[int]]
  var matrix: int -> (str -> int)

  action init = all {
    by_group' = Map("g1" -> [{ tag: "a", score: 1 }], "g2" -> []),
    buckets' = [Set(1, 2), Set()],
    clusters' = Set(Set(1), Set(1, 2)),
    matrix' = Map(1 -> Map("x" -> 10), 2 -> Map()),
  }

  action add_item = {
    nondet g = Set("g1", "g2").oneOf()
    nondet sc = 1.to(3).oneOf()
    all {
      by_group.get(g).length() < 4,
      by_group' = by_group.setBy(g, xs => xs.append({ tag: g, score: sc })),
      buckets' = buckets.replaceAt(1, buckets[1].union(Set(sc))),
      clusters' = clusters.union(Set(Set(sc))),
      matrix' = matrix.setBy(1, row => row.put(g, sc)),
    }
  }

  action step = any {
    add_item,
    all { by_group' = by_group, buckets' = buckets, clusters' = clusters, matrix' = matrix },
  }

  val inv_all = and {
    by_group.keys() == Set("g1", "g2"),
    buckets.length() == 2,
    clusters.flatten().subseteq(Set(1, 2, 3)),
    matrix.get(1).get("x") == 10,
  }

  run test_deep_nested = init
    .then(all {
      by_group' = by_group.setBy("g2", xs => xs.append({ tag: "b", score: 2 })),
      buckets' = buckets.replaceAt(1, Set(2)),
      clusters' = clusters.union(Set(Set(2))),
      matrix' = matrix.setBy(2, row => row.put("y", 7)),
    })
    .expect(by_group.get("g2").length() == 1 and matrix.get(2).get("y") == 7 and inv_all)
}
""",
        )
        sh = runner.run_shadow_one(
            deep_qnt,
            self.tc,
            cache_dir=self.shared_cache,
            max_samples=100,
            max_steps=12,
            replay_traces=4,
            seed="0x2025",
            verify_sanitizer=True,
        )
        self.assertEqual(sh["overall"], "pass", sh.get("errors"))
        self.assertEqual(sh["kova"]["replay"]["transitions_verified"], 4 * 12)

        # Adaptive capacity overflow trap on deep nested Map[int -> Map[int -> int]]
        ovf_qnt = self._write_temp_qnt(
            "deep_map_ovf",
            """module deep_map_ovf {
  var n: int
  var m: int -> (int -> int)
  action init = all { n' = 0, m' = Map(0 -> Map()) }
  action step = all { n' = n + 1, m' = m.put(n, Map(n -> n)) }
  val inv_all = true
}
""",
        )
        tiny_bounds = {"set_cap": 4, "list_cap": 4, "map_cap": 4, "nested_map_cap": 2, "inner_set_cap": 2, "inner_list_cap": 2}
        art = cache.compile_or_fetch(
            ovf_qnt,
            cache.typecheck_or_flatten_model(ovf_qnt, self.tc)[0],
            self.tc,
            cache_dir=self.shared_cache,
            bounds=tiny_bounds,
        )
        r = cache.run_managed([str(art.binary_path), "--max-samples=2", "--max-steps=5"])
        self.assertNotEqual(r["rc"], 0)
        self.assertIn("capacity exceeded", r["out"])

    # ---- 19. Algebraic Sum types (variant / matchVariant / wildcard / ITF round-trip) ----

    def test_19_algebraic_sum_types_variant_match_and_itf(self) -> None:
        sum_qnt = self._write_temp_qnt(
            "algebraic_sum_types",
            """module algebraic_sum_types {
  type Payload = { val_n: int, tags: Set[str] }
  type Status =
    | Idle
    | Count(int)
    | Active(Payload)

  var st: Status
  var history: List[Status]

  pure def score_of(s: Status): int = match s {
    | Idle => 0
    | Count(n) => n
    | Active(p) => p.val_n + p.tags.size()
  }

  pure def is_idle_wildcard(s: Status): bool = match s {
    | Idle => true
    | _ => false
  }

  // Lazy arm check: untaken arm divides by zero and must never trap when not matched.
  pure def safe_lazy_match(s: Status): int = match s {
    | Idle => 1
    | Count(n) => if (n == 0) 10 else 100 / n
    | Active(p) => if (p.val_n == 0) 20 else 100 / p.val_n
  }

  action init = all {
    st' = Idle,
    history' = [Idle],
  }

  action step = any {
    {
      nondet k = 1.to(3).oneOf()
      val nxt = Count(k)
      all { history.length() < 12, st' = nxt, history' = history.append(nxt) }
    },
    {
      nondet k = 1.to(2).oneOf()
      val nxt = Active({ val_n: k, tags: Set("a", "b") })
      all { history.length() < 12, st' = nxt, history' = history.append(nxt) }
    },
    all { st' = Idle, history' = history },
  }

  val inv_all = and {
    score_of(st) >= 0,
    safe_lazy_match(st) > 0,
    is_idle_wildcard(st) == (st == Idle),
  }

  run test_sum_variants = init
    .then(all { st' = Count(2), history' = history.append(Count(2)) })
    .expect(score_of(st) == 2 and not(is_idle_wildcard(st)))
    .then(all { st' = Active({ val_n: 5, tags: Set("x") }), history' = history })
    .expect(score_of(st) == 6 and safe_lazy_match(st) == 20)
}
""",
        )
        sh = runner.run_shadow_one(
            sum_qnt,
            self.tc,
            cache_dir=self.shared_cache,
            max_samples=100,
            max_steps=10,
            replay_traces=4,
            seed="0x3031",
            verify_sanitizer=True,
        )
        self.assertEqual(sh["overall"], "pass", sh.get("errors"))
        self.assertIn("sum_variant", sh["semantic_classes"])
        self.assertEqual(sh["kova"]["replay"]["transitions_verified"], 4 * 10)

    # ---- 20. Multi-module parameterized import, --main, and retained imported runs ----

    def test_20_multi_module_parameterized_import_and_retained_runs(self) -> None:
        mm_qnt = self._write_temp_qnt(
            "param_multi_mod",
            """module baseCounter {
  const MAX_VAL: int
  var count: int

  action init = count' = 0
  action inc = all { count < MAX_VAL, count' = count + 1 }
  action reset = count' = 0
  action step = any { inc, reset }

  invariant withinBound = count >= 0 and count <= MAX_VAL

  run baseReachTest = init.then(inc).then(inc).expect(count == 2 and withinBound)
}

module lowInstance {
  import baseCounter(MAX_VAL = 2).*
}

module highInstance {
  import baseCounter(MAX_VAL = 4).*
  run highOnlyTest = init.then(inc).then(inc).then(inc).expect(count == 3 and withinBound)
}
""",
        )
        for main_mod, expected_tests in (("lowInstance", {"baseReachTest": "pass"}), ("highInstance", {"baseReachTest": "pass", "highOnlyTest": "pass"})):
            with self.subTest(main=main_mod):
                sh = runner.run_shadow_one(
                    mm_qnt,
                    self.tc,
                    cache_dir=self.shared_cache,
                    main_module=main_mod,
                    invariant_name="auto",
                    test_match="Test$",
                    retain_imported_runs=True,
                    max_samples=60,
                    max_steps=10,
                    replay_traces=3,
                    seed="0x4040",
                    verify_sanitizer=True,
                )
                self.assertEqual(sh["overall"], "pass", sh.get("errors"))
                self.assertEqual(sh["kova"]["named_tests"], expected_tests)
                self.assertEqual(sh["kova"]["replay"]["transitions_verified"], 3 * 10)

    # ---- 21. Pure helper extraction, compound_ite, eager arg errors & lazy val ----

    def test_21_pure_helpers_compound_ite_and_let_val_semantics(self) -> None:
        helper_qnt = self._write_temp_qnt(
            "helper_compound_ite",
            """module helper_compound_ite {
  type Box = { a: int, b: int, tags: Set[int] }
  var r: Box

  pure def bump(x: Box, d: int): Box = {
    val doubled = d + d
    if (doubled > 4) { a: x.a + doubled, b: x.b + 1, tags: x.tags.union(Set(doubled)) }
    else { a: x.a + 1, b: x.b, tags: x.tags.union(Set(d)) }
  }

  action init = r' = { a: 0, b: 0, tags: Set() }
  action step = {
    nondet d = 1.to(4).oneOf()
    val lazy_bad = 10 / (d - 1)
    any {
      all { d > 1, r' = bump(r.with("b", lazy_bad), d) },
      all { d == 1, r' = bump(r, d) },
    }
  }
  val inv_all = r.a >= 0 and r.tags.size() <= 8
  run test_helper_ite = init
    .then(r' = bump(r, 3))
    .expect(r.a == 6 and r.b == 1 and r.tags.contains(6))
}
""",
        )
        sh = runner.run_shadow_one(
            helper_qnt,
            self.tc,
            cache_dir=self.shared_cache,
            max_samples=80,
            max_steps=10,
            replay_traces=3,
            seed="0x5050",
            verify_sanitizer=True,
        )
        self.assertEqual(sh["overall"], "pass", sh.get("errors"))

        # Eager call-arg evaluation in extracted helper (unused param still traps 1/0)
        eager_qnt = self._write_temp_qnt(
            "helper_eager_arg_trap",
            """module helper_eager_arg_trap {
  var x: int
  pure def ignore_second(a: int, _b: int): int = a + 1
  action init = x' = 0
  action step = x' = ignore_second(x, 1 / 0)
  val inv_all = true
}
""",
        )
        art = cache.compile_or_fetch(
            eager_qnt, cache.typecheck_or_flatten_model(eager_qnt, self.tc)[0], self.tc, cache_dir=self.shared_cache
        )
        r = cache.run_managed([str(art.binary_path), "--max-samples=2", "--max-steps=2"])
        self.assertNotEqual(r["rc"], 0)
        self.assertIn("division by zero", r["out"])

    # ---- 22. Polymorphic helpers, higher-order closures, List.foldl & Set.fold rules ----

    def test_22_polymorphic_helpers_closures_and_folds(self) -> None:
        poly_qnt = self._write_temp_qnt(
            "poly_closures_folds",
            """module poly_closures_folds {
  pure def removeKey(m: k -> v, key: k): k -> v =
    m.keys().exclude(Set(key)).mapBy(x => m.get(x))

  pure def applyTwice(f: (int) => int, v: int): int = f(f(v))

  var mi: int -> str
  var ms: str -> int
  var total: int

  action init = all {
    mi' = Map(1 -> "a", 2 -> "b"),
    ms' = Map("k1" -> 10, "k2" -> 20),
    total' = 0,
  }

  action step = {
    val summed = [1, 2, 3].foldl({ acc: 0, cnt: 0 }, (st, e) => { acc: st.acc + e, cnt: st.cnt + 1 })
    val peak = Set(2, 9, 4).fold(0, (a, b) => if (b > a) b else a)
    val only_one = Set(1, 2, 3).filter(x => x == 2).fold(0, (_, x) => x)
    all {
      mi' = removeKey(mi, 2).put(2, "b"),
      ms' = removeKey(ms, "k2").put("k2", applyTwice(z => z + 1, only_one)),
      total' = summed.acc + peak,
    }
  }

  val inv_all = mi.keys() == Set(1, 2) and ms.keys() == Set("k1", "k2") and (total == 0 or total == 15)
  run test_poly_and_folds = init.then(step).expect(ms.get("k2") == 4 and total == 15)
}
""",
        )
        sh = runner.run_shadow_one(
            poly_qnt,
            self.tc,
            cache_dir=self.shared_cache,
            max_samples=40,
            max_steps=5,
            replay_traces=2,
            seed="0x6060",
            verify_sanitizer=True,
        )
        self.assertEqual(sh["overall"], "pass", sh.get("errors"))

        # Runtime non-singleton Set.fold panic when acc is unused and set size > 1
        nonsingle_qnt = self._write_temp_qnt(
            "nonsingleton_set_fold",
            """module nonsingleton_set_fold {
  var x: int
  action init = x' = 0
  action step = x' = Set(1, 2, 3).filter(v => v > 0).fold(0, (_, v) => v)
  val inv_all = true
}
""",
        )
        art_ns = cache.compile_or_fetch(
            nonsingle_qnt,
            cache.typecheck_or_flatten_model(nonsingle_qnt, self.tc)[0],
            self.tc,
            cache_dir=self.shared_cache,
        )
        r_ns = cache.run_managed([str(art_ns.binary_path), "--max-samples=2", "--max-steps=2"])
        self.assertNotEqual(r_ns["rc"], 0)
        self.assertIn("non-singleton Set.fold", r_ns["out"])

    # ---- 23. Lazy powerset, materialized powerset, and setOfMaps ----

    def test_23_powerset_and_set_of_maps_domains_and_materialized(self) -> None:
        ps_qnt = self._write_temp_qnt(
            "powerset_and_setofmaps",
            """module powerset_and_setofmaps {
  pure val KEYS = Set("a", "b")
  pure val VALS = Set(1, 2)

  var sub: Set[int]
  var nonempty_sub: Set[int]
  var mapping: str -> int
  var empty_dom_map: str -> int
  var mat_count: int

  action init = all {
    sub' = Set(),
    nonempty_sub' = Set(1),
    mapping' = Map("a" -> 1, "b" -> 1),
    empty_dom_map' = Map(),
    mat_count' = Set(1, 2, 3).powerset().filter(s => s.size() == 2).size(),
  }

  action step = {
    nondet s1 = Set(1, 2, 3).powerset().oneOf()
    nondet s2 = Set(1, 2, 3).powerset().exclude(Set(Set())).oneOf()
    nondet mp = KEYS.setOfMaps(VALS).oneOf()
    nondet emp = Set().setOfMaps(VALS).oneOf()
    nondet emp_dyn = KEYS.exclude(KEYS).setOfMaps(VALS).oneOf()
    all {
      sub' = s1,
      nonempty_sub' = s2,
      mapping' = mp,
      empty_dom_map' = if (emp == emp_dyn) emp else emp_dyn,
      mat_count' = Set(1, 2, 3).powerset().filter(s => s.size() == 2).size(),
    }
  }

  val inv_all = and {
    sub.subseteq(Set(1, 2, 3)),
    nonempty_sub.size() >= 1,
    mapping.keys() == KEYS,
    empty_dom_map == Map(),
    mat_count == 3,
  }

  run test_mat_ps = init.expect(mat_count == 3 and empty_dom_map == Map())
}
""",
        )
        sh = runner.run_shadow_one(
            ps_qnt,
            self.tc,
            cache_dir=self.shared_cache,
            max_samples=100,
            max_steps=8,
            replay_traces=4,
            seed="0x7070",
            verify_sanitizer=True,
        )
        self.assertEqual(sh["overall"], "pass", sh.get("errors"))
        self.assertEqual(sh["kova"]["replay"]["transitions_verified"], 4 * 8)

        # Bounded materialized powerset (>5 elements) traps fail-closed
        big_mat_ps = self._write_temp_qnt(
            "big_mat_powerset",
            """module big_mat_powerset {
  var c: int
  action init = c' = 0
  action step = c' = 1.to(6).powerset().size()
  val inv_all = true
}
""",
        )
        art_ps = cache.compile_or_fetch(
            big_mat_ps,
            cache.typecheck_or_flatten_model(big_mat_ps, self.tc)[0],
            self.tc,
            cache_dir=self.shared_cache,
        )
        r_ps = cache.run_managed([str(art_ps.binary_path), "--max-samples=2", "--max-steps=2"])
        self.assertNotEqual(r_ps["rc"], 0)
        self.assertIn("materialized powerset exceeds bound", r_ps["out"])

    # ---- 24. Hierarchical actionAny weighting & per-lexical-nondet retry cursor canaries ----

    def test_24_hierarchical_action_any_and_lexical_nondet_canaries(self) -> None:
        # 24a. Asymmetric any { left, any { r1..r10 } }: left must get ~50% weight (NOT 1/11 = 9%).
        asym_qnt = self._write_temp_qnt(
            "hier_any_weighting",
            """module hier_any_weighting {
  var left_hits: int
  var total: int

  action init = all { left_hits' = 0, total' = 0 }
  action go_left = all { left_hits' = left_hits + 1, total' = total + 1 }
  action go_right(k: int): bool = all { k >= 0, left_hits' = left_hits, total' = total + 1 }

  action step = any {
    go_left,
    any {
      go_right(1), go_right(2), go_right(3), go_right(4), go_right(5),
      go_right(6), go_right(7), go_right(8), go_right(9), go_right(10),
    },
  }

  // After 200 steps in a single trace, 50/50 left_hits is ~100 (+/-35); flat 1/11 would be ~18!
  val obsLeftBalanced = total == 200 and left_hits >= 70 and left_hits <= 130
  val inv_all = true
}
""",
        )
        ast_a, st_a = cache.typecheck_or_flatten_model_with_stats(
            asym_qnt, self.tc, invariant_name="inv_all", observations=("obsLeftBalanced",)
        )
        art_a = cache.compile_or_fetch(
            asym_qnt,
            ast_a,
            self.tc,
            cache_dir=self.shared_cache,
            invariant_name="inv_all",
            observations=("obsLeftBalanced",),
            expected_closure=st_a["closure"],
        )
        r_a = cache.run_managed([
            str(art_a.binary_path),
            "--sim",
            "--observation=obsLeftBalanced",
            "--max-samples=20",
            "--max-steps=200",
            "--seed=0x5eed",
        ])
        self.assertEqual(r_a["rc"], 0, f"hierarchical any weighting canary failed: {r_a['out']}")
        self.assertIn("OBSERVED name=obsLeftBalanced", r_a["out"])

        # 24b. Per-lexical-nondet retry cursor canary: outer nondet fails 95% of the time (x != 20);
        # a grouped mixed-radix cursor wraps inner y to index 0 (value 1) on every outer retry,
        # whereas independent per-lexical-nondet cursors draw a fresh random y when x == 20 is entered.
        lex_qnt = self._write_temp_qnt(
            "lexical_nondet_cursor",
            """module lexical_nondet_cursor {
  var seen_y: Set[int]
  action init = seen_y' = Set()
  action step = {
    nondet x = 1.to(20).oneOf()
    nondet y = 1.to(12).oneOf()
    all {
      x == 20,
      seen_y' = seen_y.union(Set(y)),
    }
  }
  val obsDiverseNonMinY = seen_y.exclude(Set(1)).size() >= 7
  val inv_all = seen_y.subseteq(1.to(12))
}
""",
        )
        ast_l, st_l = cache.typecheck_or_flatten_model_with_stats(
            lex_qnt, self.tc, invariant_name="inv_all", observations=("obsDiverseNonMinY",)
        )
        art_l = cache.compile_or_fetch(
            lex_qnt,
            ast_l,
            self.tc,
            cache_dir=self.shared_cache,
            invariant_name="inv_all",
            observations=("obsDiverseNonMinY",),
            expected_closure=st_l["closure"],
        )
        r_l = cache.run_managed([
            str(art_l.binary_path),
            "--sim",
            "--observation=obsDiverseNonMinY",
            "--max-samples=20",
            "--max-steps=20",
            "--seed=0x5eed",
        ])
        self.assertEqual(r_l["rc"], 0, f"lexical nondet cursor canary failed: {r_l['out']}")
        self.assertIn("OBSERVED name=obsDiverseNonMinY", r_l["out"])

    # ---- 25. Multi-invariant auto-discovery, native --observation & red-check ----

    def test_25_multi_invariant_observations_and_red_check(self) -> None:
        mi_qnt = self._write_temp_qnt(
            "multi_inv_obs_red",
            """module multi_inv_obs_red {
  var x: int
  action init = x' = 0
  action inc = all { x < 5, x' = x + 1 }
  action dec = all { x > 0, x' = x - 1 }
  action step = any { inc, dec }

  invariant nonNeg = x >= 0
  invariant atMostFive = x <= 5

  val obsHitFive = x == 5
  val obsImpossible = x == 99
}
""",
        )
        ast_m, st_m = cache.typecheck_or_flatten_model_with_stats(
            mi_qnt, self.tc, invariant_name="auto", observations=("obsHitFive", "obsImpossible")
        )
        art_m = cache.compile_or_fetch(
            mi_qnt,
            ast_m,
            self.tc,
            cache_dir=self.shared_cache,
            invariant_name="auto",
            observations=("obsHitFive", "obsImpossible"),
            expected_closure=st_m["closure"],
        )
        self.assertEqual(art_m.meta["invariants"], ["nonNeg", "atMostFive"])

        r_hit = cache.run_managed([
            str(art_m.binary_path),
            "--sim",
            "--observation=obsHitFive",
            "--max-samples=200",
            "--max-steps=30",
            "--seed=0x5eed",
        ])
        self.assertEqual(r_hit["rc"], 0, r_hit["out"])
        self.assertIn("OBSERVED name=obsHitFive", r_hit["out"])

        r_miss = cache.run_managed([
            str(art_m.binary_path),
            "--sim",
            "--observation=obsImpossible",
            "--max-samples=30",
            "--max-steps=10",
            "--seed=0x5eed",
        ])
        self.assertEqual(r_miss["rc"], 2, r_miss["out"])
        self.assertIn("MISSED name=obsImpossible", r_miss["out"])

        # Red-check mutation must be caught by BOTH Kova and Quint oracle.
        rc_res = runner.run_red_check(
            mi_qnt,
            "action inc = all { x < 5, x' = x + 1 }",
            "action inc = all { x < 7, x' = x + 1 }",
            self.tc,
            cache_dir=self.shared_cache,
            invariant_name="atMostFive",
            max_samples=200,
            max_steps=20,
            seed="0x5eed",
            oracle="rust",
        )
        self.assertTrue(rc_res["kova"]["caught"], rc_res)
        self.assertTrue(rc_res["quint"]["caught"], rc_res)
        self.assertEqual(rc_res["overall"], "caught", rc_res)

    # ---- 26. Unified adversarial review regressions (all P0, P1, P2 findings) ----

    def test_26_unified_adversarial_review_regressions(self) -> None:
        # P0-1: Unit/zero-leaf partial side effects must NEVER be dropped in make_seq.
        unit_traps = [
            (
                "unit_map_missing",
                """module unit_map_missing {
  var m: int -> ()
  var ok: bool
  action init = all { m' = Map(1 -> ()), ok' = true }
  action step = all { m' = m, ok' = (m.get(99) == ()) }
  val inv_all = ok
}
""",
                "map get on missing key",
            ),
            (
                "unit_list_head",
                """module unit_list_head {
  var xs: List[()]
  var ok: bool
  action init = all { xs' = [], ok' = true }
  action step = all { xs' = xs, ok' = (xs.head() == ()) }
  val inv_all = ok
}
""",
                "head on empty list",
            ),
            (
                "unit_list_nth",
                """module unit_list_nth {
  var xs: List[()]
  var ok: bool
  action init = all { xs' = [()], ok' = true }
  action step = all { xs' = xs, ok' = (xs.nth(5) == ()) }
  val inv_all = ok
}
""",
                "list index out of bounds",
            ),
            (
                "unit_set_get_only",
                """module unit_set_get_only {
  var s: Set[()]
  var ok: bool
  action init = all { s' = Set(), ok' = true }
  action step = all { s' = s, ok' = (s.getOnlyElement() == ()) }
  val inv_all = ok
}
""",
                "getOnlyElement requires singleton set",
            ),
            (
                "unit_dropped_rec_field",
                """module unit_dropped_rec_field {
  var ok: bool
  action init = ok' = true
  action step = ok' = ({ a: 1 / 0, b: () }.b == ())
  val inv_all = ok
}
""",
                "division by zero",
            ),
            (
                "unit_dropped_tup_item",
                """module unit_dropped_tup_item {
  var ok: bool
  action init = ok' = true
  action step = ok' = ((1 / 0, ())._2 == ())
  val inv_all = ok
}
""",
                "division by zero",
            ),
            (
                "unit_ite_cond_trap",
                """module unit_ite_cond_trap {
  var ok: bool
  action init = ok' = true
  action step = ok' = ((if (1 / 0 == 0) () else ()) == ())
  val inv_all = ok
}
""",
                "division by zero",
            ),
            (
                "unit_helper_eager_arg",
                """module unit_helper_eager_arg {
  var ok: bool
  pure def ign(_x: int): () = ()
  action init = ok' = true
  action step = ok' = (ign(1 / 0) == ())
  val inv_all = ok
}
""",
                "division by zero",
            ),
        ]
        for label, src, needle in unit_traps:
            with self.subTest(p0_1=label):
                p = self._write_temp_qnt(label, src)
                doc, _ = cache.typecheck_or_flatten_model(p, self.tc)
                art = cache.compile_or_fetch(p, doc, self.tc, cache_dir=self.shared_cache)
                r = cache.run_managed([str(art.binary_path), "--max-samples=2", "--max-steps=2"])
                self.assertNotEqual(r["rc"], 0, r["out"])
                self.assertIn(needle, r["out"])

        # P0-1 lazy branch check: untaken unit branch with 1/0 must NOT trap.
        unit_lazy = self._write_temp_qnt(
            "unit_ite_lazy_ok",
            """module unit_ite_lazy_ok {
  var ok: bool
  action init = ok' = true
  action step = ok' = ((if (false) (1 / 0, ())._2 else ()) == ())
  val inv_all = ok
  run test_lazy = init.then(step).expect(ok)
}
""",
        )
        sh_ul = runner.run_shadow_one(
            unit_lazy, self.tc, cache_dir=self.shared_cache, max_samples=10, max_steps=3, replay_traces=1
        )
        self.assertEqual(sh_ul["overall"], "pass", sh_ul.get("errors"))

        # P0-2: set_fold_single must eagerly evaluate init even when |S| == 1.
        sfs_init_trap = self._write_temp_qnt(
            "set_fold_single_init_trap",
            """module set_fold_single_init_trap {
  var x: int
  action init = x' = 0
  action step = x' = Set(42).fold(1 / 0, (_, v) => v)
  val inv_all = true
}
""",
        )
        art_sfs = cache.compile_or_fetch(
            sfs_init_trap,
            cache.typecheck_or_flatten_model(sfs_init_trap, self.tc)[0],
            self.tc,
            cache_dir=self.shared_cache,
        )
        r_sfs = cache.run_managed([str(art_sfs.binary_path), "--max-samples=2", "--max-steps=2"])
        self.assertNotEqual(r_sfs["rc"], 0, r_sfs["out"])
        self.assertIn("division by zero", r_sfs["out"])

        # P0-3: Strict order-independence whitelist rejects non-AC Set.fold fail-closed.
        bad_set_folds = [
            (
                "noncomm_arith_fold",
                """module noncomm_arith_fold {
  var x: int
  action init = x' = 0
  action step = x' = Set(3, 1, 2).fold(0, (acc, e) => acc * 10 + e)
  val inv_all = true
}
""",
            ),
            (
                "first_elem_str_fold",
                """module first_elem_str_fold {
  var s: str
  action init = s' = ""
  action step = s' = Set("z", "a").fold("", (acc, e) => if (acc == "") e else acc)
  val inv_all = true
}
""",
            ),
            (
                "colliding_key_map_fold",
                """module colliding_key_map_fold {
  var m: int -> str
  action init = m' = Map()
  action step = m' = Set((1, "a"), (1, "b")).fold(Map(), (acc, kv) => acc.put(kv._1, kv._2))
  val inv_all = true
}
""",
            ),
            (
                "cross_field_rec_fold",
                """module cross_field_rec_fold {
  var r: { a: int, b: int }
  action init = r' = { a: 0, b: 0 }
  action step = r' = Set(1, 2).fold({ a: 0, b: 0 }, (acc, e) => { a: acc.a + e, b: acc.b + acc.a })
  val inv_all = true
}
""",
            ),
        ]
        for label, src in bad_set_folds:
            with self.subTest(p0_3=label):
                p = self._write_temp_qnt(label, src)
                doc, _ = cache.typecheck_or_flatten_model(p, self.tc)
                with self.assertRaises(Unsupported, msg=f"{label} should raise Unsupported"):
                    lower.lower_typed_ast(doc)

        # P0-3 sentinel guard: sentinel value inside Set.fold must trap at runtime.
        sent_trap = self._write_temp_qnt(
            "sentinel_fold_trap",
            """module sentinel_fold_trap {
  var x: int
  action init = x' = 0
  action step = x' = Set(0, 5).fold(0, (acc, e) => if (acc == 0 or e < acc) e else acc)
  val inv_all = true
}
""",
        )
        art_st = cache.compile_or_fetch(
            sent_trap,
            cache.typecheck_or_flatten_model(sent_trap, self.tc)[0],
            self.tc,
            cache_dir=self.shared_cache,
        )
        r_st = cache.run_managed([str(art_st.binary_path), "--max-samples=2", "--max-steps=2"])
        self.assertNotEqual(r_st["rc"], 0, r_st["out"])
        self.assertIn("sentinel value inside Set.fold", r_st["out"])

        # P0-4: matchVariant error preservation, wildcard arm order, and named wildcard rejection.
        mv_traps = [
            (
                "mv_payload_ignored_trap",
                """module mv_payload_ignored_trap {
  type Tag = | Idle | Count(int)
  var x: int
  action init = x' = 0
  action step = x' = match Count(1 / 0) {
    | Idle => 1
    | Count(_) => 2
  }
  val inv_all = true
}
""",
                "division by zero",
            ),
            (
                "mv_wildcard_only_map_get",
                """module mv_wildcard_only_map_get {
  type Tag = | Idle | Count(int)
  var m: int -> Tag
  var x: int
  action init = all { m' = Map(1 -> Idle), x' = 0 }
  action step = all {
    m' = m,
    x' = match m.get(99) {
      | _ => 42
    },
  }
  val inv_all = true
}
""",
                "map get on missing key",
            ),
            (
                "mv_single_variant_map_get",
                """module mv_single_variant_map_get {
  type Only = | Wrap(int)
  var m: int -> Only
  var x: int
  action init = all { m' = Map(), x' = 0 }
  action step = all {
    m' = m,
    x' = match m.get(99) {
      | Wrap(_) => 42
    },
  }
  val inv_all = true
}
""",
                "map get on missing key",
            ),
        ]
        for label, src, needle in mv_traps:
            with self.subTest(p0_4=label):
                p = self._write_temp_qnt(label, src)
                doc, _ = cache.typecheck_or_flatten_model(p, self.tc)
                art = cache.compile_or_fetch(p, doc, self.tc, cache_dir=self.shared_cache)
                r = cache.run_managed([str(art.binary_path), "--max-samples=2", "--max-steps=2"])
                self.assertNotEqual(r["rc"], 0, r["out"])
                self.assertIn(needle, r["out"])

        # P0-4 wildcard arm order & named wildcard rejection (directly exercising matchVariant AST):
        mv_base = self._write_temp_qnt(
            "mv_ast_base",
            """module mv_ast_base {
  type Tag = | Idle | Count(int)
  var x: int
  action init = x' = 0
  action step = x' = match Count(5) {
    | Count(_) => 20
    | _ => 10
  }
  val inv_all = x == 0 or x == 10
}
""",
        )
        doc_mv, _ = cache.typecheck_or_flatten_model(mv_base, self.tc)
        import copy
        doc_swapped = copy.deepcopy(doc_mv)

        def _swap_mv_arms(n: Any) -> None:
            if isinstance(n, dict):
                if n.get("kind") == "app" and n.get("opcode") == "matchVariant" and len(n.get("args", [])) == 5:
                    a = n["args"]
                    n["args"] = [a[0], a[3], a[4], a[1], a[2]]
                for v in n.values():
                    _swap_mv_arms(v)
            elif isinstance(n, list):
                for v in n:
                    _swap_mv_arms(v)

        _swap_mv_arms(doc_swapped["modules"][0])
        art_mvo = cache.compile_or_fetch(mv_base, doc_swapped, self.tc, cache_dir=self.tmp_root / "mv-swap-cache")
        r_mvo = cache.run_managed([str(art_mvo.binary_path), "--max-samples=2", "--max-steps=2"])
        self.assertEqual(r_mvo["rc"], 0, r_mvo["out"])

        # P0-4 named wildcard binding used in body rejected fail-closed.
        doc_nwc = copy.deepcopy(doc_mv)

        def _inject_named_wc(n: Any) -> None:
            if isinstance(n, dict):
                if n.get("kind") == "app" and n.get("opcode") == "matchVariant":
                    a = n["args"]
                    for i in range(1, len(a), 2):
                        if a[i].get("value") == "_":
                            a[i + 1]["params"][0]["name"] = "w"
                            a[i + 1]["expr"] = {"id": 99999, "kind": "name", "name": "w"}
                for v in n.values():
                    _inject_named_wc(v)
            elif isinstance(n, list):
                for v in n:
                    _inject_named_wc(v)

        _inject_named_wc(doc_nwc["modules"][0])
        with self.assertRaises(Unsupported):
            lower.lower_typed_ast(doc_nwc)

        # P0-5: Dead-branch let_val with Kova capacity overflow must NOT evaluate eagerly.
        dead_let = self._write_temp_qnt(
            "dead_branch_let_val",
            """module dead_branch_let_val {
  var x: int
  action init = x' = 0
  action step = {
    val big = 1.to(20)
    x' = if (false) big.size() + big.size() else 1
  }
  val inv_all = x == 0 or x == 1
}
""",
        )
        art_dl = cache.compile_or_fetch(
            dead_let,
            cache.typecheck_or_flatten_model(dead_let, self.tc)[0],
            self.tc,
            cache_dir=self.shared_cache,
            bounds={"set_cap": 4, "list_cap": 4, "map_cap": 4, "nested_map_cap": 4, "inner_set_cap": 4, "inner_list_cap": 4},
            run_kova_tests=True,
        )
        r_dl = cache.run_managed([str(art_dl.binary_path), "--max-samples=2", "--max-steps=3"])
        self.assertEqual(r_dl["rc"], 0, r_dl["out"])

        # P0-6: Unused pick domain with Kova capacity overflow must NOT be skipped in replay/enabled.
        pick_ovf = self._write_temp_qnt(
            "unused_pick_ovf",
            """module unused_pick_ovf {
  var x: int
  action init = x' = 0
  action step = {
    nondet _u = 1.to(12).oneOf()
    x' = x + 1
  }
  val inv_all = true
}
""",
        )
        art_po = cache.compile_or_fetch(
            pick_ovf,
            cache.typecheck_or_flatten_model(pick_ovf, self.tc)[0],
            self.tc,
            cache_dir=self.shared_cache,
            bounds={"set_cap": 4, "list_cap": 4, "map_cap": 4, "nested_map_cap": 4, "inner_set_cap": 4, "inner_list_cap": 4},
        )
        tok_file = self.tmp_root / "pick_ovf.tok"
        tok_file.write_text("2\n0\n1\n", "utf-8")
        r_po = cache.run_managed([str(art_po.binary_path), f"--replay={tok_file}"])
        self.assertNotEqual(r_po["rc"], 0, r_po["out"])
        self.assertIn("set capacity exceeded", r_po["out"])

        # P1-1: Tokenizing collect_source_closure handles string-arg imports, fake string imports, dotted names.
        p11_dir = pathlib.Path(tempfile.mkdtemp(prefix="qk-p11-", dir=self.tmp_root))
        (p11_dir / "dep.v2.qnt").write_text(
            'module depV2 {\n  const TAG: str\n  pure val OUT = TAG\n}\n',
            "utf-8",
        )
        p11_main = p11_dir / "main_p11.qnt"
        p11_main.write_text(
            'module main_p11 {\n'
            '  import depV2(TAG = "v1").* from "./dep.v2"\n'
            '  pure val FAKE = "import ghost.* from \\"./does_not_exist\\""\n'
            '  var s: str\n'
            '  action init = s\' = OUT\n'
            '  action step = s\' = FAKE\n'
            '  val inv_all = true\n'
            '}\n',
            "utf-8",
        )
        cl_p11 = dict(cache.collect_source_closure(p11_main))
        self.assertIn("dep.v2.qnt", cl_p11)
        self.assertIn("main_p11.qnt", cl_p11)

        # P1-2: specialize_empty_collections must NOT corrupt polymorphic helper def type variables.
        poly_spec = self._write_temp_qnt(
            "poly_spec_safe",
            """module poly_spec_safe {
  type IntBox = { v: int, tag: str }
  pure def wrap(x: a): { v: a, tag: str } = { v: x, tag: "ok" }
  var bi: IntBox
  var bs: { v: str, tag: str }
  action init = all { bi' = wrap(1), bs' = wrap("hi") }
  action step = all { bi' = wrap(bi.v + 1), bs' = wrap("bye") }
  val inv_all = bi.tag == "ok" and bs.tag == "ok"
  run test_poly_spec = init.then(step).expect(bi.v == 2 and bs.v == "bye")
}
""",
        )
        sh_ps = runner.run_shadow_one(
            poly_spec, self.tc, cache_dir=self.shared_cache, max_samples=10, max_steps=3, replay_traces=1
        )
        self.assertEqual(sh_ps["overall"], "pass", sh_ps.get("errors"))

        # P1-3: Recursive coerce_val & powerset(Set()) partial preservation.
        rec_coerce = self._write_temp_qnt(
            "recursive_coerce_ok",
            """module recursive_coerce_ok {
  var ss: Set[Set[int]]
  var ll: List[List[int]]
  var mm: int -> (str -> int)
  action init = all {
    ss' = Set(Set()),
    ll' = [[]],
    mm' = Map(1 -> Map()),
  }
  action step = all {
    ss' = ss.union(Set(Set(1))),
    ll' = ll.append([2]),
    mm' = mm.put(2, Map("k" -> 3)),
  }
  val inv_all = ss.contains(Set()) and ll.length() >= 1 and mm.keys().contains(1)
  run test_rec_coerce = init.then(step).expect(ss.contains(Set(1)) and mm.get(2).get("k") == 3)
}
""",
        )
        sh_rc = runner.run_shadow_one(
            rec_coerce, self.tc, cache_dir=self.shared_cache, max_samples=10, max_steps=3, replay_traces=1
        )
        self.assertEqual(sh_rc["overall"], "pass", sh_rc.get("errors"))

        # P1-4: flatten_quint.mjs private import isolation, comment/string module header, and ../ parent imports.
        p14_root = pathlib.Path(tempfile.mkdtemp(prefix="qk-p14-", dir=self.tmp_root))
        (p14_root / "shared").mkdir()
        (p14_root / "sub").mkdir()
        (p14_root / "shared" / "priv_base.qnt").write_text(
            """module privBase {
  var x: int
  action init = x' = 0
  action inc = all { x < 3, x' = x + 1 }
  action step = inc
  invariant leThree = x <= 3
  run secretPrivateTest = init.then(inc).expect(x == 1)
}
""",
            "utf-8",
        )
        (p14_root / "shared" / "mid.qnt").write_text(
            """module midMod {
  import privBase.* from "./priv_base"
  export privBase.x
  export privBase.init
  export privBase.inc
  export privBase.step
  export privBase.leThree
  run midPublicTest = init.then(inc).then(inc).expect(x == 2)
}
""",
            "utf-8",
        )
        p14_main = p14_root / "sub" / "app.qnt"
        p14_main.write_text(
            """// Decoy comment: module appMod {
module appMod {
  pure val DECOY = "module appMod {"
  import midMod.* from "../shared/mid"
  action step2 = all { x < 3, x' = x + 1 }
  run localAppTest = init.then(inc).expect(x == 1)
}
""",
            "utf-8",
        )
        doc14, _ = cache.typecheck_or_flatten_model(
            p14_main, self.tc, main_module="appMod", invariant_name="auto", retain_imported_runs=True
        )
        low14 = lower.lower_typed_ast(doc14, invariant_name="auto", test_match="Test$")
        tnames14 = {t.name for t in low14.tests}
        self.assertEqual(tnames14, {"localAppTest", "midPublicTest"})
        self.assertNotIn("secretPrivateTest", tnames14)
        self.assertEqual(low14.retained_imported_runs_count, 1)

        # P1-4 red-check staging with ../ parent imports:
        rc14 = runner.run_red_check(
            p14_main,
            "action step2 = all { x < 3, x' = x + 1 }",
            "action step2 = all { x < 5, x' = x + 1 }",
            self.tc,
            cache_dir=self.shared_cache,
            main_module="appMod",
            invariant_name="leThree",
            max_samples=20,
            max_steps=5,
            oracle="none",
        )
        # Mutation was on unused action step2; stage & compile cleanly with ../ imports!
        self.assertEqual(rc14["kova"]["rc"], 0, rc14)

        # P1-5: Quint oracle invariant flags (--no-invariant, auto inv_all, comma-separated --invariants).
        self.assertEqual(runner._quint_invariant_flags("none"), ["--no-invariant"])
        self.assertEqual(runner._quint_invariant_flags("auto", ["inv_all"]), ["--invariant=inv_all"])
        self.assertEqual(runner._quint_invariant_flags("invA,invB"), ["--invariants", "invA", "invB"])
        multi_inv = self._write_temp_qnt(
            "multi_inv_comma",
            """module multi_inv_comma {
  var x: int
  action init = x' = 0
  action step = x' = if (x < 3) x + 1 else 3
  val invA = x >= 0
  val invB = x <= 3
  run test_mi = init.then(step).expect(x == 1)
}
""",
        )
        sh_mi = runner.run_shadow_one(
            multi_inv, self.tc, cache_dir=self.shared_cache, invariant_name="invA,invB", max_samples=20, max_steps=5, replay_traces=1
        )
        self.assertEqual(sh_mi["overall"], "pass", sh_mi.get("errors"))

        # P1-6: reps(...).fail() must panic (QNT513 parity), NEVER false-pass!
        reps_fail = self._write_temp_qnt(
            "reps_fail_qnt513",
            """module reps_fail_qnt513 {
  var x: int
  action init = x' = 0
  action dec = all { x > 0, x' = x - 1 }
  action step = x' = x + 1
  val inv_all = x >= 0
  run test_reps_fail = init.then(reps(2, _ => dec)).fail()
}
""",
        )
        art_rf = cache.compile_or_fetch(
            reps_fail, cache.typecheck_or_flatten_model(reps_fail, self.tc)[0], self.tc, cache_dir=self.shared_cache
        )
        r_rf = cache.run_managed([str(art_rf.binary_path), "--tests"])
        self.assertNotEqual(r_rf["rc"], 0, r_rf["out"])
        self.assertIn("prior step failed before .fail()", r_rf["out"])

        # P1-7: chooseSome rejected fail-closed.
        cs_qnt = self._write_temp_qnt(
            "choose_some_reject",
            """module choose_some_reject {
  var x: int
  action init = x' = 0
  action step = x' = Set(1, 2).chooseSome()
  val inv_all = true
}
""",
        )
        with self.assertRaises(Unsupported):
            lower.lower_typed_ast(cache.typecheck_or_flatten_model(cs_qnt, self.tc)[0])

        # P2-1: map_domain_count pre-multiply overflow guard.
        som_ovf = self._write_temp_qnt(
            "setofmaps_overflow",
            """module setofmaps_overflow {
  var m: int -> int
  action init = m' = Map()
  action step = {
    nondet mp = 1.to(30).setOfMaps(1.to(4)).oneOf()
    m' = mp
  }
  val inv_all = true
}
""",
        )
        art_som = cache.compile_or_fetch(
            som_ovf, cache.typecheck_or_flatten_model(som_ovf, self.tc)[0], self.tc, cache_dir=self.shared_cache
        )
        r_som = cache.run_managed([str(art_som.binary_path), "--max-samples=2", "--max-steps=2"])
        self.assertNotEqual(r_som["rc"], 0, r_som["out"])
        self.assertIn("setOfMaps cardinality exceeds supported bound", r_som["out"])

        # P2-2: --mbt-trace records non-negative recovered plan index (`chosen = rch`).
        mbt_rec = self._write_temp_qnt(
            "mbt_recovery_trace",
            """module mbt_recovery_trace {
  var x: int
  action init = x' = 0
  action step = {
    nondet k = 1.to(120).oneOf()
    all { k <= 10, x' = x + 1 }
  }
  val inv_all = x >= 0
}
""",
        )
        art_mbt = cache.compile_or_fetch(
            mbt_rec, cache.typecheck_or_flatten_model(mbt_rec, self.tc)[0], self.tc, cache_dir=self.shared_cache
        )
        r_mbt = cache.run_managed([
            str(art_mbt.binary_path),
            "--max-samples=2",
            "--max-steps=5",
            "--seed=0x4567",
            "--mbt-trace",
        ])
        self.assertEqual(r_mbt["rc"], 0, r_mbt["out"])
        step_trace_lines = [
            ln for ln in r_mbt["out"].splitlines()
            if ln.startswith("TRACE\t") and ln.split("\t")[2] != "0"
        ]
        self.assertTrue(step_trace_lines)
        for ln in step_trace_lines:
            self.assertGreaterEqual(int(ln.split("\t")[4]), 0, ln)

        # P2-3: Set(()).mapBy(_ => 7) compiles cleanly without unused variable errors.
        unit_mapby = self._write_temp_qnt(
            "unit_key_mapby",
            """module unit_key_mapby {
  var m: () -> int
  action init = m' = Set(()).mapBy(_ => 7)
  action step = m' = Set(()).mapBy(_ => 7)
  val inv_all = m.get(()) == 7
  run test_unit_mapby = init.then(step).expect(m.get(()) == 7)
}
""",
        )
        sh_umb = runner.run_shadow_one(
            unit_mapby, self.tc, cache_dir=self.shared_cache, max_samples=10, max_steps=3, replay_traces=1, verify_sanitizer=True
        )
        self.assertEqual(sh_umb["overall"], "pass", sh_umb.get("errors"))

        # P2-4: Non-run test definition rejected under custom test_match="Test$".
        nonrun_custom = self._write_temp_qnt(
            "nonrun_custom_match",
            """module nonrun_custom_match {
  var x: int
  action init = x' = 0
  action step = x' = x
  val inv_all = x == 0
  action badActionTest = init
}
""",
        )
        with self.assertRaises(Unsupported):
            lower.lower_typed_ast(
                cache.typecheck_or_flatten_model(nonrun_custom, self.tc)[0],
                test_match="Test$",
            )

        # P2-5: Tight max_container_bytes AND deep nesting scale container top_cap down to stay within budget.
        from quint_kova import types as qtypes
        reg_tight = qtypes.TypeRegistry(max_container_bytes=2048)
        deep2 = qtypes.MapT(
            qtypes.INT_T,
            qtypes.MapT(qtypes.INT_T, qtypes.MapT(qtypes.INT_T, qtypes.INT_T)),
        )
        d2_info = reg_tight.register_container(deep2)
        self.assertLess(d2_info.top_cap, 8)
        reg_def = qtypes.TypeRegistry()
        deep3 = qtypes.MapT(qtypes.INT_T, deep2)
        d3_info = reg_def.register_container(deep3)
        self.assertLessEqual(d3_info.top_bytes, qtypes.DEFAULT_MAX_CONTAINER_BYTES)
        deep4 = qtypes.MapT(qtypes.INT_T, deep3)
        d4_info = reg_def.register_container(deep4)
        self.assertLess(d4_info.top_cap, 8)
        self.assertLessEqual(d4_info.top_bytes, qtypes.DEFAULT_MAX_CONTAINER_BYTES)

        # P2-7: Single-module model has retained_imported_runs_count == 0 even with retain_imported_runs=True.
        self.assertEqual(art_mbt.meta.get("retained_imported_runs_count"), 0)

        # P2-6: set_exists / set_forall with partial predicate must NOT short-circuit past trapping element.
        partial_exists = self._write_temp_qnt(
            "partial_exists_trap",
            """module partial_exists_trap {
  var ok: bool
  action init = ok' = true
  action step = ok' = Set(0, 1).exists(x => 10 / x > 0)
  val inv_all = true
}
""",
        )
        art_pe = cache.compile_or_fetch(
            partial_exists,
            cache.typecheck_or_flatten_model(partial_exists, self.tc)[0],
            self.tc,
            cache_dir=self.shared_cache,
        )
        r_pe = cache.run_managed([str(art_pe.binary_path), "--max-samples=2", "--max-steps=2"])
        self.assertNotEqual(r_pe["rc"], 0, r_pe["out"])
        self.assertIn("division by zero", r_pe["out"])

        # Re-review Blocker 1: _canonicalize_strings must preserve sentinel_checks AND from_reps.
        canon_preserve = self._write_temp_qnt(
            "canon_preserve_meta",
            """module canon_preserve_meta {
  var tag: str
  var x: int
  action init = all { tag' = "zebra", x' = 0 }
  action dec = all { x > 0, tag' = "alpha", x' = x - 1 }
  action step = all {
    tag' = "alpha",
    x' = Set(-1, 5).fold(-1, (acc, e) => if (acc == -1 or e < acc) e else acc),
  }
  val inv_all = x >= -1
  run test_reps_after_canon = init.then(reps(2, _ => dec)).fail()
}
""",
        )
        art_cp = cache.compile_or_fetch(
            canon_preserve,
            cache.typecheck_or_flatten_model(canon_preserve, self.tc)[0],
            self.tc,
            cache_dir=self.shared_cache,
        )
        r_cp_sim = cache.run_managed([str(art_cp.binary_path), "--max-samples=2", "--max-steps=2"])
        self.assertNotEqual(r_cp_sim["rc"], 0, r_cp_sim["out"])
        self.assertIn("sentinel value inside Set.fold", r_cp_sim["out"])
        r_cp_test = cache.run_managed([str(art_cp.binary_path), "--tests"])
        self.assertNotEqual(r_cp_test["rc"], 0, r_cp_test["out"])
        self.assertIn("prior step failed before .fail()", r_cp_test["out"])

        # Re-review Blocker 2: mixed non-commuting operators across ite branches in Set.fold rejected.
        mixed_folds = [
            ("mix_add_mul", "int", "0", "Set(1, 2).fold(1, (acc, e) => if (e == 1) acc + 10 else acc * 2)"),
            ("mix_set_ue", "Set[int]", "Set()", "Set(1, 2).fold(Set(), (acc, e) => if (e == 1) acc.union(Set(99)) else acc.exclude(Set(99)))"),
            ("mix_const_add", "int", "0", "Set(1, 2).fold(0, (acc, e) => if (e == 1) 100 else acc + e)"),
            ("mix_map_const", "int -> int", "Map()", "Set(1, 2).fold(Map(), (acc, e) => if (e == 1) acc.put(0, 10) else acc.put(0, 20))"),
            ("mix_max_min", "int", "0", "Set(1, 2).fold(0, (acc, e) => if (e == 1) (if (acc < 5) 5 else acc) else (if (acc > 5) 5 else acc))"),
        ]
        for tag, vty, init_v, body_expr in mixed_folds:
            mf_qnt = self._write_temp_qnt(
                f"fold_{tag}",
                f"""module fold_{tag} {{
  var v: {vty}
  action init = v' = {init_v}
  action step = v' = {body_expr}
  val inv_all = true
}}
""",
            )
            with self.assertRaises(Unsupported, msg=f"expected Unsupported for {tag}"):
                lower.lower_typed_ast(cache.typecheck_or_flatten_model(mf_qnt, self.tc)[0])

        # Re-review Blocker 3: remaining 0-leaf unit-effect sites trap cleanly (never dropped).
        unit_sites = [
            ("field_unit_miss", "var m: int -> ()\n  var x: int\n  action init = all { m' = Map(), x' = 0 }\n  action step = all { m' = m, x' = { a: m.get(99), b: 42 }.b }"),
            ("item_unit_miss", "var m: int -> ()\n  var x: int\n  action init = all { m' = Map(), x' = 0 }\n  action step = all { m' = m, x' = (m.get(99), 42)._2 }"),
            ("contains_unit_miss", "var m: int -> ()\n  var b: bool\n  action init = all { m' = Map(), b' = false }\n  action step = all { m' = m, b' = Set(()).contains(m.get(99)) }"),
            ("helper_unit_div0", "pure def boom(n: int): () = (1 / n, ())._2\n  var x: int\n  var u: ()\n  action init = all { x' = 0, u' = () }\n  action step = all { x' = x, u' = boom(0) }"),
            ("fold_unit_init_miss", "var m: int -> ()\n  var u: ()\n  action init = all { m' = Map(), u' = () }\n  action step = all { m' = m, u' = Set(1).fold(m.get(99), (_, _) => ()) }"),
        ]
        for tag, body_block in unit_sites:
            us_qnt = self._write_temp_qnt(
                f"unit_{tag}",
                f"""module unit_{tag} {{
  {body_block}
  val inv_all = true
}}
""",
            )
            art_us = cache.compile_or_fetch(
                us_qnt,
                cache.typecheck_or_flatten_model(us_qnt, self.tc)[0],
                self.tc,
                cache_dir=self.shared_cache,
            )
            r_us = cache.run_managed([str(art_us.binary_path), "--max-samples=2", "--max-steps=2"])
            self.assertNotEqual(r_us["rc"], 0, f"{tag} should trap: {r_us['out']}")

    def test_27_zero_copy_inplace_arena_regressions(self) -> None:
        from quint_kova import emit as emit_mod

        # 27a. Heavy nested-map / large-record pure helpers, leaf-slicing, pass-through,
        # out-param, in-place fold accumulators (append/prepend/let_val/nested _mut),
        # fused list_slice/list_tail folds, and height-stratified Arena under ASan/UBSan.
        heavy_qnt = self._write_temp_qnt(
            "heavy_zero_copy_arena",
            """module heavy_zero_copy_arena {
  type Bucket = { id: int, tags: Set[int], hist: List[int], attrs: int -> int }
  type Snap = {
    buckets: int -> Bucket,
    order: List[Bucket],
    active: Set[int],
    scores: int -> int,
    tick: int,
  }

  var st: Snap

  pure def bump_bucket(b: Bucket, delta: int): Bucket = {
    val next_attrs = b.attrs.put(delta, delta * 3)
    { ...b, tags: b.tags.union(Set(delta)), hist: b.hist.append(delta), attrs: next_attrs }
  }

  pure def rebuild_order(bm: int -> Bucket, keys_xs: List[int]): List[Bucket] =
    keys_xs.foldl([], (acc, k) =>
      if (bm.keys().contains(k)) acc.append(bm.get(k)) else acc
    )

  pure def prepend_walk(sc: int -> int, seed_k: int): List[int] =
    range(0, 3).foldl([], (acc, _) => {
      val cur = if (acc.length() == 0) seed_k else acc.head()
      val nxt = if (sc.keys().contains(cur)) sc.get(cur) else -1
      if (nxt < 0) acc else [nxt].concat(acc)
    })

  pure def slice_sum(xs: List[Bucket], hi: int): int =
    xs.slice(0, hi).foldl(0, (acc, b) => acc + b.id + b.tags.size())

  pure def tail_count(xs: List[Bucket]): int =
    if (xs.length() == 0) 0 else xs.tail().foldl(0, (acc, b) => acc + b.hist.length())

  pure def merge_nested(bm: int -> Bucket, xs: List[int]): int -> int =
    xs.foldl(Map(), (acc, k) =>
      if (bm.keys().contains(k))
        bm.get(k).hist.foldl(acc, (inner, t) => inner.put(k * 10 + t, t))
      else acc
    )

  // Only reads st.scores and st.tick while passing through st.buckets/st.order/st.active unchanged
  pure def update_scores_only(s0: Snap, k: int, v: int): Snap =
    if (s0.tick >= 0) { ...s0, scores: s0.scores.put(k, v), tick: s0.tick + 1 } else s0

  action init = {
    val b0: Bucket = { id: 1, tags: Set(1), hist: [1], attrs: Map(1 -> 3) }
    val b1: Bucket = { id: 2, tags: Set(2), hist: [2], attrs: Map(2 -> 6) }
    st' = {
      buckets: Map(1 -> b0, 2 -> b1),
      order: [b0, b1],
      active: Set(1, 2),
      scores: Map(1 -> 2, 2 -> 1),
      tick: 0,
    }
  }

  action act_bump = {
    nondet k = Set(1, 2).oneOf()
    val bm2 = st.buckets.setBy(k, b => bump_bucket(b, st.tick + 1))
    val ord2 = rebuild_order(bm2, [1, 2])
    all {
      st.tick < 6,
      st' = { ...st, buckets: bm2, order: ord2, tick: st.tick + 1 },
    }
  }

  action act_score_pass_through = {
    nondet k = Set(1, 2, 3).oneOf()
    val walk = prepend_walk(st.scores, k)
    val merged = merge_nested(st.buckets, [1, 2])
    all {
      st.tick < 6,
      walk.length() >= 0,
      merged.keys().size() >= 0,
      st' = update_scores_only(st, k, (st.tick + k) % 4),
    }
  }

  action act_noop_check = all {
    slice_sum(st.order, st.order.length()) >= 0,
    tail_count(st.order) >= 0,
    st' = st,
  }

  action step = any { act_bump, act_score_pass_through, act_noop_check }

  val inv_all = and {
    st.tick >= 0,
    st.buckets.keys().size() == 2,
    st.order.length() == 2,
    slice_sum(st.order, st.order.length()) >= 3,
    tail_count(st.order) >= 1,
  }

  run test_heavy_seq = init
    .then(act_noop_check)
    .expect(st.tick == 0 and st.order.length() == 2)
}
""",
        )
        ast_h, _ = cache.typecheck_or_flatten_model(heavy_qnt, self.tc)
        low_h = lower.lower_typed_ast(ast_h)
        _, main_src_h, _ = emit_mod.CodeEmitter(low_h).build_sources()
        self.assertNotIn("var next = s", main_src_h)
        self.assertIn("struct Arena0", main_src_h)
        self.assertIn("fn box_ar_", main_src_h)
        self.assertIn("->helper_", main_src_h)
        self.assertIn("->eval_fold_", main_src_h)
        self.assertIn("->prepend_mut(", main_src_h)
        self.assertIn("_mut(", main_src_h)
        sh_heavy = runner.run_shadow_one(
            heavy_qnt,
            self.tc,
            cache_dir=self.shared_cache,
            max_samples=40,
            max_steps=8,
            replay_traces=2,
            verify_sanitizer=True,
        )
        self.assertEqual(sh_heavy["overall"], "pass", sh_heavy.get("errors"))

        # 27b. Simultaneous transactional swaps (scalars + large Map/Set/List containers)
        # and cross-slot functional updates (m1' = m2.put(...), m2' = m1.put(...)).
        swap_qnt = self._write_temp_qnt(
            "transactional_swaps",
            """module transactional_swaps {
  var a: int
  var b: int
  var m1: int -> Set[int]
  var m2: int -> Set[int]
  var s1: Set[(int, int)]
  var s2: Set[(int, int)]
  var xs1: List[(int, int)]
  var xs2: List[(int, int)]

  action init = all {
    a' = 1,
    b' = 2,
    m1' = Map(1 -> Set(10)),
    m2' = Map(2 -> Set(20, 21)),
    s1' = Set((1, 10)),
    s2' = Set((2, 20)),
    xs1' = [(1, 1)],
    xs2' = [(2, 2), (3, 3)],
  }

  action swap_all = all {
    a' = b,
    b' = a,
    m1' = m2,
    m2' = m1,
    s1' = s2,
    s2' = s1,
    xs1' = xs2,
    xs2' = xs1,
  }

  action cross_update = all {
    a' = a + b,
    b' = a,
    m1' = m2.put(9, Set(a)),
    m2' = m1.put(8, Set(b)),
    s1' = s2.union(Set((a, b))),
    s2' = s1.exclude(Set((1, 10))),
    xs1' = xs2.append((a, b)),
    xs2' = xs1.replaceAt(0, (b, a)),
  }

  action step = any { swap_all, cross_update }

  val inv_all = and {
    a >= 1,
    b >= 1,
    m1.keys().size() >= 1,
    m2.keys().size() >= 1,
    xs1.length() >= 1,
    xs2.length() >= 1,
  }

  run test_double_swap = init
    .then(swap_all)
    .expect(a == 2 and b == 1 and m1.keys() == Set(2) and m2.keys() == Set(1) and xs1.length() == 2 and xs2.length() == 1)
    .then(swap_all)
    .expect(a == 1 and b == 2 and m1.keys() == Set(1) and m2.keys() == Set(2) and xs1.length() == 1 and xs2.length() == 2)
    .then(cross_update)
    .expect(a == 3 and b == 1 and m1.keys() == Set(2, 9) and m2.keys() == Set(1, 8) and xs2.head() == (2, 1))
}
""",
        )
        sh_swap = runner.run_shadow_one(
            swap_qnt,
            self.tc,
            cache_dir=self.shared_cache,
            max_samples=40,
            max_steps=6,
            replay_traces=2,
            verify_sanitizer=True,
        )
        self.assertEqual(sh_swap["overall"], "pass", sh_swap.get("errors"))

        # 27c. Guard-failure non-mutation + chained in-place updates (put.put, setBy,
        # union.exclude, append.replaceAt) + directed .fail() + backtracking parity.
        guard_chain_qnt = self._write_temp_qnt(
            "guard_non_mutation_and_chains",
            """module guard_non_mutation_and_chains {
  var mp: int -> Set[int]
  var bag: Set[int]
  var log: List[int]
  var n: int

  pure def heavy_check(m: int -> Set[int], k: int): bool =
    m.put(k, Set(k, k + 1)).keys().contains(k)

  action init = all {
    mp' = Map(0 -> Set(0)),
    bag' = Set(0),
    log' = [0],
    n' = 0,
  }

  // Must NEVER mutate state when trailing guard fails after evaluating container ops.
  action fail_after_work = all {
    heavy_check(mp, n + 10),
    mp.put(99, Set(99)).keys().size() > 0,
    n > 999,
    mp' = mp.put(99, Set(99)),
    bag' = bag.union(Set(99)),
    log' = log.append(99),
    n' = n + 100,
  }

  action chain_mutate = all {
    n < 6,
    mp' = mp.put(n + 1, Set(n)).put(n + 2, Set(n + 1)).setBy(0, s => s.union(Set(n + 1))),
    bag' = bag.union(Set(n + 1, n + 2)).exclude(Set(n)),
    log' = log.append(n + 1).replaceAt(0, n + 1),
    n' = n + 1,
  }

  action step = any { fail_after_work, chain_mutate }

  val inv_all = and {
    not(mp.keys().contains(99)),
    not(bag.contains(99)),
    log.length() == n + 1,
    log.head() == n,
    mp.get(0).size() == n + 1,
  }

  run test_guard_fail = init.then(fail_after_work).fail()
  run test_backtrack_and_chain = init
    .then(step)
    .expect(n == 1 and mp.keys() == Set(0, 1, 2) and bag == Set(1, 2) and log == [1, 1] and not(mp.keys().contains(99)))
    .then(step)
    .expect(n == 2 and mp.keys() == Set(0, 1, 2, 3) and bag == Set(2, 3) and log == [2, 1, 2])
}
""",
        )
        sh_gc = runner.run_shadow_one(
            guard_chain_qnt,
            self.tc,
            cache_dir=self.shared_cache,
            max_samples=40,
            max_steps=5,
            replay_traces=2,
            verify_sanitizer=True,
        )
        self.assertEqual(sh_gc["overall"], "pass", sh_gc.get("errors"))

        # 27d. Eager pass-through panic, lazy untaken compound_ite arm, and fused list_slice trap order.
        pt_trap = self._write_temp_qnt(
            "passthrough_eager_trap",
            """module passthrough_eager_trap {
  type Pair = { a: int -> int, b: int }
  var p: Pair
  pure def keep_a(x: Pair, unused_tag: int): Pair = { ...x, b: x.b + 1 }
  action init = p' = { a: Map(1 -> 2), b: 0 }
  action step = p' = keep_a(p, 1 / 0)
  val inv_all = true
}
""",
        )
        art_pt = cache.compile_or_fetch(
            pt_trap, cache.typecheck_or_flatten_model(pt_trap, self.tc)[0], self.tc, cache_dir=self.shared_cache
        )
        r_pt = cache.run_managed([str(art_pt.binary_path), "--max-samples=2", "--max-steps=2"])
        self.assertNotEqual(r_pt["rc"], 0, r_pt["out"])
        self.assertIn("division by zero", r_pt["out"])

        lazy_cite = self._write_temp_qnt(
            "lazy_compound_ite_large",
            """module lazy_compound_ite_large {
  type BigRec = { m: int -> Set[int], v: int }
  var r: BigRec
  pure def pick_rec(cur: BigRec, flag: bool): BigRec =
    if (flag) { ...cur, v: cur.v + 1 } else { m: cur.m.put(1 / 0, Set(0)), v: 1 / 0 }
  action init = r' = { m: Map(1 -> Set(1)), v: 0 }
  action step = r' = pick_rec(r, true)
  val inv_all = r.v >= 0 and r.m.keys() == Set(1)
  run test_lazy_cite = init.then(step).expect(r.v == 1)
}
""",
        )
        sh_lc = runner.run_shadow_one(
            lazy_cite, self.tc, cache_dir=self.shared_cache, max_samples=10, max_steps=4, replay_traces=1, verify_sanitizer=True
        )
        self.assertEqual(sh_lc["overall"], "pass", sh_lc.get("errors"))

        slice_order_trap = self._write_temp_qnt(
            "slice_fold_trap_order",
            """module slice_fold_trap_order {
  var x: int
  action init = x' = 0
  action step = x' = [1, 2].slice(0, 99).foldl(1 / 0, (acc, e) => acc + e)
  val inv_all = true
}
""",
        )
        art_so = cache.compile_or_fetch(
            slice_order_trap,
            cache.typecheck_or_flatten_model(slice_order_trap, self.tc)[0],
            self.tc,
            cache_dir=self.shared_cache,
        )
        r_so = cache.run_managed([str(art_so.binary_path), "--max-samples=2", "--max-steps=2"])
        self.assertNotEqual(r_so["rc"], 0, r_so["out"])
        self.assertIn("slice out of bounds", r_so["out"])

        # 27e. Pass-through-only projection from multi-leaf helper & compound_let must compile
        # with zero unused-local errors under kova check/build --release.
        pt_only = self._write_temp_qnt(
            "passthrough_only_proj",
            """module passthrough_only_proj {
  type Wrap = { flag: bool, keep_xs: List[int] }
  var xs: List[int]
  var flag: bool
  pure def wrap_with_const(ys: List[int]): Wrap = { flag: false, keep_xs: ys }
  pure def project_only_pass(ys: List[int]): Wrap = {
    val w = wrap_with_const(ys)
    { flag: ys.length() > 0, keep_xs: w.keep_xs }
  }
  action init = all { xs' = [1, 2], flag' = false }
  action step = {
    val r = project_only_pass(xs)
    all { xs' = r.keep_xs, flag' = r.flag }
  }
  val inv_all = xs == [1, 2]
  run test_pt_only = init.then(step).expect(flag and xs == [1, 2])
}
""",
        )
        sh_pto = runner.run_shadow_one(
            pt_only, self.tc, cache_dir=self.shared_cache, max_samples=10, max_steps=3, replay_traces=1, verify_sanitizer=True
        )
        self.assertEqual(sh_pto["overall"], "pass", sh_pto.get("errors"))

    # ---- 28. Adversarial review regressions (P0-1, P1-1..3, P2-1..4) ----

    def test_28_adversarial_zero_copy_review_regressions(self) -> None:
        from quint_kova import emit as emit_mod
        from quint_kova import types as qtypes

        # 28a (P0-1): Projected path Arena stratification — >=256B container computed before pick
        # loop and CSE-reused inside the loop while leaf action overwrites same container type and
        # fails on pick 0. Must NOT corrupt outer Arena slot in has_enabled_step / matches_step.
        p01_qnt = self._write_temp_qnt(
            "p01_path_arena_strat",
            """module p01_path_arena_strat {
  var mp: int -> Set[int]
  var x: int

  action init = all {
    mp' = Map(0 -> Set(0)),
    x' = 0,
  }

  action pick_after_big = all {
    mp.put(100, Set(1, 2)).keys().contains(100),
    nondet k = Set(0, 1).oneOf()
    all {
      mp.put(100, Set(1, 2)).keys().contains(100),
      mp.put(100, Set(1, 2)).get(100) == Set(1, 2),
      nondet j = Set(10, 20).oneOf()
      all {
        mp.put(200, Set(9)).keys().contains(200),
        k == 1,
        j == 20,
        x < 40,
        x' = x + j,
        mp' = mp.put(x + 1, Set(j)),
      }
    }
  }

  action step = pick_after_big

  val inv_all = x >= 0 and x <= 40

  run test_p01_steps = init
    .then(step)
    .expect(x == 20 and mp.get(1) == Set(20))
    .then(step)
    .expect(x == 40 and mp.get(21) == Set(20))

  run test_p01_deadlock = init.then(step).then(step).then(step).fail()
}
""",
        )
        low_p01 = lower.lower_typed_ast(cache.typecheck_or_flatten_model(p01_qnt, self.tc)[0])
        _, main_p01, _ = emit_mod.CodeEmitter(low_p01).build_sources()
        self.assertIn("mut ar.sub", main_p01, "expected projected path fn to pass sub-arena to leaf act")
        self.assertNotIn("__AR_", main_p01, "unresolved arena placeholder in emitted Kova")
        sh_p01 = runner.run_shadow_one(
            p01_qnt,
            self.tc,
            cache_dir=self.shared_cache,
            max_samples=25,
            max_steps=2,
            replay_traces=2,
            verify_sanitizer=True,
        )
        self.assertEqual(sh_p01["overall"], "pass", sh_p01.get("errors"))

        # Verify has_enabled_step via --expect-terminal on non-terminal vs terminal trace!
        art_p01 = cache.compile_or_fetch(
            p01_qnt, cache.typecheck_or_flatten_model(p01_qnt, self.tc)[0], self.tc, cache_dir=self.shared_cache
        )
        # Slot order: s0 = mp (Map(0 -> Set(0))), s1 = x (0) -> 1-state trace at init is NON-terminal.
        tok_nonterm_p01 = p01_qnt.parent / "p01_nonterm.tok"
        tok_nonterm_p01.write_text("1\n1 0 1 0\n0\n", "utf-8")
        r_nt = cache.run_managed([str(art_p01.binary_path), f"--replay={tok_nonterm_p01}", "--expect-terminal"])
        self.assertNotEqual(r_nt["rc"], 0, r_nt["out"])
        self.assertIn("expected terminal state", r_nt["out"])
        # 3-state full trace ending at x == 40 IS genuinely terminal (matches_step x2 + has_enabled_step == false).
        tok_term_p01 = p01_qnt.parent / "p01_term.tok"
        tok_term_p01.write_text(
            "3\n"
            "1 0 1 0\n0\n"
            "2 0 1 0 1 1 20\n20\n"
            "3 0 1 0 1 1 20 21 1 20\n40\n",
            "utf-8",
        )
        r_t = cache.run_managed([str(art_p01.binary_path), f"--replay={tok_term_p01}", "--expect-terminal"])
        self.assertEqual(r_t["rc"], 0, r_t["out"])
        self.assertIn("REPLAY OK", r_t["out"])

        # Path-only Arena edge case (leaf_h is None, path_h == 0): only a fail_action branch guard allocates >=256B.
        p01_path_only = self._write_temp_qnt(
            "p01_path_only_arena",
            """module p01_path_only_arena {
  var mp: int -> Set[int]
  var x: int
  action init = all { mp' = Map(), x' = 0 }
  action step = all {
    x < 2,
    x' = x + 1,
    mp' = mp,
  }
  action disabled_big =
    if (mp.put(9, Set(9)).keys().contains(999)) all { x' = x, mp' = mp }
    else all { false, x' = x, mp' = mp }
  val inv_all = x <= 2
  run test_path_only = init.then(step).expect(x == 1).then(step).expect(x == 2)
  run test_path_only_fail = init.then(disabled_big.fail())
}
""",
        )
        low_po = lower.lower_typed_ast(cache.typecheck_or_flatten_model(p01_path_only, self.tc)[0])
        _, main_po, _ = emit_mod.CodeEmitter(low_po).build_sources()
        self.assertIn("struct Arena0", main_po)
        self.assertNotIn("struct Arena1", main_po)
        self.assertIn("step_sim(_: mut Rng)", main_po)
        self.assertNotIn("__AR_", main_po)
        sh_po = runner.run_shadow_one(
            p01_path_only,
            self.tc,
            cache_dir=self.shared_cache,
            max_samples=15,
            max_steps=2,
            replay_traces=1,
            verify_sanitizer=True,
        )
        self.assertEqual(sh_po["overall"], "pass", sh_po.get("errors"))

        # 28b (P1-1): Fold ite updating acc in-place on one branch and returning acc via
        # pass-through helper AND via compound_ite on other branches (no self-borrow copy_live_into).
        p11_qnt = self._write_temp_qnt(
            "p11_fold_self_passthrough",
            """module p11_fold_self_passthrough {
  type Wrap = { m: int -> Set[int], tag: int }
  var mp: int -> Set[int]

  pure def pass_wrap(w: Wrap, d: int): Wrap = { ...w, tag: w.tag + d }

  action init = mp' = Map(0 -> Set(0))
  action step = mp' = [1, 2, 3, 4].foldl(mp, (acc, k) =>
    if (k == 1) acc.put(k, Set(k))
    else if (k == 2) pass_wrap({ m: acc, tag: k }, 1).m
    else (if (k == 3) { m: acc, tag: 10 } else { m: acc, tag: 20 }).m
  )
  val inv_all = mp.keys() == Set(0) or mp.keys() == Set(0, 1)
  run test_p11 = init.then(step).expect(mp.keys() == Set(0, 1) and mp.get(1) == Set(1))
}
""",
        )
        low_p11 = lower.lower_typed_ast(cache.typecheck_or_flatten_model(p11_qnt, self.tc)[0])
        _, main_p11, _ = emit_mod.CodeEmitter(low_p11).build_sources()
        self.assertNotIn("(out).copy_live_into(mut out)", main_p11)
        sh_p11 = runner.run_shadow_one(
            p11_qnt, self.tc, cache_dir=self.shared_cache, max_samples=15, max_steps=3, replay_traces=1, verify_sanitizer=True
        )
        self.assertEqual(sh_p11["overall"], "pass", sh_p11.get("errors"))

        # 28c (P1-2): Nested no-op folds must NOT emit unmutated `out: mut T` warning/error.
        p12_qnt = self._write_temp_qnt(
            "p12_nested_noop_fold",
            """module p12_nested_noop_fold {
  var mp: int -> Set[int]
  action init = mp' = Map(1 -> Set(1))
  action step = all {
    mp' = [1, 2].foldl(Map(1 -> Set(1)), (acc, x) =>
      [3, 4].foldl(
        [5].foldl(acc, (inner, _) => inner),
        (inner2, y) => if (x + y > 0) inner2 else inner2
      )
    )
  }
  val inv_all = mp == Map(1 -> Set(1))
  run test_p12 = init.then(step).expect(mp == Map(1 -> Set(1)))
}
""",
        )
        sh_p12 = runner.run_shadow_one(
            p12_qnt, self.tc, cache_dir=self.shared_cache, max_samples=10, max_steps=3, replay_traces=1, verify_sanitizer=True
        )
        self.assertEqual(sh_p12["overall"], "pass", sh_p12.get("errors"))

        # 28d (P1-3): Trap-ordering preservation across all 3 subcases.
        bounds_cap2 = {"set_cap": 2, "list_cap": 2, "map_cap": 2, "nested_map_cap": 2, "inner_set_cap": 2, "inner_list_cap": 2}
        trap_cases = [
            (
                "p13a_set_union_lit_at_cap",
                """module p13a_set_union_lit_at_cap {
  var st: Set[int]
  action init = st' = Set(1, 2)
  action step = st' = st.union(Set(999, 1 / 0))
  val inv_all = true
}
""",
                bounds_cap2,
                "division by zero",
            ),
            (
                "p13a_set_union_fold_at_cap",
                """module p13a_set_union_fold_at_cap {
  var st: Set[int]
  action init = st' = Set(1, 2)
  action step = st' = [1].foldl(st, (acc, _) => acc.union(Set(999, 1 / 0)))
  val inv_all = true
}
""",
                bounds_cap2,
                "division by zero",
            ),
            (
                "p13a_set_union_lhs_traps_chain",
                """module p13a_set_union_lhs_traps_chain {
  var st: Set[int]
  action init = st' = Set(1, 2)
  action step = st' = Set(1 / 0).union(st.union(Set(999)))
  val inv_all = true
}
""",
                bounds_cap2,
                "division by zero",
            ),
            (
                "p13b_list_append_big_row_at_cap",
                """module p13b_list_append_big_row_at_cap {
  type BigRow = { a: int, m: int -> int, s: Set[int], xs: List[int] }
  var xs: List[BigRow]
  action init = xs' = [
    { a: 1, m: Map(1 -> 1), s: Set(1), xs: [1] },
    { a: 2, m: Map(2 -> 2), s: Set(2), xs: [2] },
  ]
  action step = xs' = [1].foldl(xs, (acc, _) => acc.append({ a: 1 / 0, m: Map(3 -> 3), s: Set(3), xs: [3] }))
  val inv_all = true
}
""",
                bounds_cap2,
                "division by zero",
            ),
            (
                "p13b_list_append_into_big_row_at_cap",
                """module p13b_list_append_into_big_row_at_cap {
  type BigRow = { a: int, m: int -> int, s: Set[int], xs: List[int] }
  var xs: List[BigRow]
  var ys: List[BigRow]
  action init = all {
    xs' = [
      { a: 1, m: Map(1 -> 1), s: Set(1), xs: [1] },
      { a: 2, m: Map(2 -> 2), s: Set(2), xs: [2] },
    ],
    ys' = [],
  }
  action step = all {
    xs' = xs,
    ys' = xs.append({ a: 1 / 0, m: Map(3 -> 3), s: Set(3), xs: [3] }),
  }
  val inv_all = true
}
""",
                bounds_cap2,
                "division by zero",
            ),
            (
                "p13c_replace_at_then_div_zero",
                """module p13c_replace_at_then_div_zero {
  var xs: List[int]
  action init = xs' = [10, 20]
  action step = xs' = xs.replaceAt(99, 20).append(1 / 0)
  val inv_all = true
}
""",
                None,
                "replaceAt out of bounds",
            ),
            (
                "p13c_map_set_missing_then_div_zero",
                """module p13c_map_set_missing_then_div_zero {
  var mp: int -> int
  action init = mp' = Map(1 -> 10)
  action step = mp' = mp.set(999, 0).put(1, 1 / 0)
  val inv_all = true
}
""",
                None,
                "map set on missing key",
            ),
            (
                "p13c_deferred_slot_trap_before_later_slot",
                """module p13c_deferred_slot_trap_before_later_slot {
  var xs: List[int]
  var ys: List[int]
  action init = all { xs' = [10], ys' = [20] }
  action step = all {
    xs' = xs.replaceAt(99, 20),
    ys' = xs.append(1 / 0),
  }
  val inv_all = true
}
""",
                None,
                "replaceAt out of bounds",
            ),
        ]
        for label, src, bnds, expected_err in trap_cases:
            with self.subTest(p13=label):
                p = self._write_temp_qnt(label, src)
                art = cache.compile_or_fetch(
                    p,
                    cache.typecheck_or_flatten_model(p, self.tc)[0],
                    self.tc,
                    cache_dir=self.shared_cache,
                    bounds=bnds,
                )
                r = cache.run_managed([str(art.binary_path), "--max-samples=2", "--max-steps=2"])
                self.assertNotEqual(r["rc"], 0, f"{label} did not trap: {r['out']}")
                self.assertIn(expected_err, r["out"], f"{label} wrong trap order: {r['out']}")

        # 28e (P2-1): Shared deep ite DAG inside _emit_into must respect MAX_EMIT_EXPR_VISITS.
        dag_depth = 20
        dag_lets = "\n".join(
            f"    val m{i} = if (k == {i}) m{i - 1} else m{i - 1}" for i in range(1, dag_depth + 1)
        )
        p21_qnt = self._write_temp_qnt(
            "p21_deep_ite_into_guard",
            f"""module p21_deep_ite_into_guard {{
  var mp: int -> Set[int]
  var k: int
  action init = all {{ mp' = Map(0 -> Set(0)), k' = 0 }}
  action step = {{
    val m0 = mp
{dag_lets}
    all {{ mp' = m{dag_depth}, k' = k + 1 }}
  }}
  val inv_all = true
}}
""",
        )
        # Note: identical arms may be folded by lowerer, so test direct Expr DAG against _emit_into & _emit_compound_into!
        low_base = lower.lower_typed_ast(cache.typecheck_or_flatten_model(p21_qnt, self.tc)[0])
        em_guard = emit_mod.CodeEmitter(low_base)
        em_guard._reset_ctx(arena_active=True)
        big_map_t = qtypes.MapT(qtypes.INT_T, qtypes.SetT(qtypes.INT_T))
        cur_e = qtypes.Expr(big_map_t, "map_empty", ())
        cond_e = qtypes.Expr(qtypes.BOOL_T, "const", (1,))
        for d in range(18):
            other_e = qtypes.Expr(
                big_map_t,
                "map_put",
                (cur_e, (qtypes.Expr(qtypes.INT_T, "const", (d,)),), (qtypes.Expr(qtypes.SetT(qtypes.INT_T), "set_empty", ()),)),
            )
            cur_e = qtypes.Expr(big_map_t, "ite", (cond_e, cur_e, other_e))
        with self.assertRaises(Unsupported) as cm_into:
            em_guard._emit_into("dst", big_map_t, cur_e, [], 1, "s")
        self.assertIn("exceeds safe bound", str(cm_into.exception))

        em_guard2 = emit_mod.CodeEmitter(low_base)
        em_guard2._reset_ctx(arena_active=True)
        rec_t = qtypes.RecT((("a", big_map_t), ("b", qtypes.INT_T)))
        cur_c0 = qtypes.Expr(big_map_t, "map_empty", ())
        cur_c1 = qtypes.Expr(qtypes.INT_T, "const", (0,))
        for d in range(18):
            other_c0 = qtypes.Expr(
                big_map_t,
                "map_put",
                (cur_c0, (qtypes.Expr(qtypes.INT_T, "const", (d,)),), (qtypes.Expr(qtypes.SetT(qtypes.INT_T), "set_empty", ()),)),
            )
            cite = qtypes.Expr(
                qtypes.CompoundRefT(rec_t),
                "compound_ite",
                (
                    cond_e,
                    (cur_c0, qtypes.Expr(qtypes.INT_T, "const", (d,))),
                    (other_c0, qtypes.Expr(qtypes.INT_T, "const", (d + 1,))),
                ),
            )
            cur_c0 = qtypes.Expr(big_map_t, "compound_get", (cite, 0))
            cur_c1 = qtypes.Expr(qtypes.INT_T, "compound_get", (cite, 1))
        with self.assertRaises(Unsupported) as cm_comp:
            em_guard2._emit_compound_into("dst", rec_t, (cur_c0, cur_c1), {}, (0, 1), [], 1, "s")
        self.assertIn("exceeds safe bound", str(cm_comp.exception))

        # 28f (P2-2): is_init with all-zero assignments (including synthetic guard reading slot)
        # must still mutate `s` so Kova never warns about unmutated `s: mut State`.
        p22_qnt = self._write_temp_qnt(
            "p22_init_all_zero",
            """module p22_init_all_zero {
  var x: int
  var mp: int -> Set[int]
  action init = all {
    1 == 1,
    x' = 0,
    mp' = Map(),
  }
  action step = all {
    x' = x + 1,
    mp' = mp,
  }
  val inv_all = x >= 0
  run test_p22 = init.then(step).expect(x == 1 and mp == Map())
}
""",
        )
        low_p22 = lower.lower_typed_ast(cache.typecheck_or_flatten_model(p22_qnt, self.tc)[0])
        em_p22 = emit_mod.CodeEmitter(low_p22)
        slot0 = low_p22.slots[0]
        synth_init_plan = qtypes.Plan(
            steps=(("guard", qtypes.Expr(qtypes.BOOL_T, "eq", (qtypes.Expr(slot0.ty, "slot", (slot0,)), qtypes.Expr(qtypes.INT_T, "const", (0,))))),),
            assigns=low_p22.init_tree.plans[0].assigns,
        )
        p22_buf: list[str] = []
        em_p22._emit_leaf_plan_fn("synth_init_act", synth_init_plan, 0, False, True, p22_buf)
        self.assertIn("s.s0 = 0", "\n".join(p22_buf))
        sh_p22 = runner.run_shadow_one(
            p22_qnt, self.tc, cache_dir=self.shared_cache, max_samples=10, max_steps=3, replay_traces=1, verify_sanitizer=True
        )
        self.assertEqual(sh_p22["overall"], "pass", sh_p22.get("errors"))

        # 28g (P2-3): Empty pure target >=256B in compound_ite + pass-through let_val arg without double-eval.
        p23_qnt = self._write_temp_qnt(
            "p23_empty_pure_and_pt_let",
            """module p23_empty_pure_and_pt_let {
  type BoxRec = { m: int -> Set[int], v: int }
  var mp: int -> Set[int]
  var n: int

  pure def keep_m(r: BoxRec): BoxRec = { ...r, v: r.v + 1 }

  pure def empty_both(flag: bool): BoxRec =
    if (flag) { m: Map(), v: 1 } else { m: Map(), v: 2 }

  action init = all { mp' = Map(0 -> Set(0)), n' = 0 }
  action step = {
    val r1 = keep_m({
      m: {
        val t = mp.put(n + 1, Set(n))
        t
      },
      v: n,
    })
    val r2 = empty_both(n % 2 == 0)
    all {
      mp' = if (r1.m.keys().size() > 0) r1.m else r2.m,
      n' = r1.v + r2.v,
    }
  }
  val inv_all = n >= 0 and mp.keys().contains(0)
  run test_p23 = init.then(step).expect(n == 2 and mp.keys() == Set(0, 1))
}
""",
        )
        low_p23 = lower.lower_typed_ast(cache.typecheck_or_flatten_model(p23_qnt, self.tc)[0])
        _, main_p23, _ = emit_mod.CodeEmitter(low_p23).build_sources()
        step_act_idx = main_p23.index("->step_act_0(")
        step_act_end = main_p23.index("\n}\n", step_act_idx)
        step_act_src = main_p23[step_act_idx:step_act_end]
        self.assertEqual(step_act_src.count("put_row_mut"), 1, f"pass-through let_val double-evaluated:\n{step_act_src}")
        self.assertNotIn("empty_map0()", step_act_src, f"empty pure target allocated stack empty_map0():\n{step_act_src}")
        sh_p23 = runner.run_shadow_one(
            p23_qnt, self.tc, cache_dir=self.shared_cache, max_samples=15, max_steps=4, replay_traces=1, verify_sanitizer=True
        )
        self.assertEqual(sh_p23["overall"], "pass", sh_p23.get("errors"))

        # 28h (P2-4): _args_alias_dst conservatively treats dynamic sibling indices as aliasing.
        self.assertTrue(emit_mod.CodeEmitter._args_alias_dst("a.items[i]", ["a.items[j]"]))
        self.assertTrue(emit_mod.CodeEmitter._args_alias_dst("a.items[i].c0", ["a.items[j]"]))
        self.assertFalse(emit_mod.CodeEmitter._args_alias_dst("a.items[i]", ["b.items[j]"]))

        # 28i (R2 P1): Unread pass-through let_val returning a stable field/index ref must not emit unused locals.
        p23_unused_qnt = self._write_temp_qnt(
            "p23_pt_let_stable_ref_unused",
            """module p23_pt_let_stable_ref_unused {
  type SmallRec = { a: int, b: int }
  type WideRec = { a: int, b: int, c: int, d: int, e: int }
  type PairSmall = { tag: int, val_a: int }
  type PairWide = { tag: int, big: int -> Set[int], val_a: int }
  var ms: int -> SmallRec
  var mw: int -> WideRec
  var bm: int -> Set[int]
  var x: int

  pure def keep_small(p: PairSmall): PairSmall = { tag: p.tag + 1, val_a: p.val_a }
  pure def keep_wide(p: PairWide): PairWide = { tag: p.tag + 1, big: p.big.put(p.tag, Set(p.tag)), val_a: p.val_a }

  action init = all {
    ms' = Map(1 -> { a: 10, b: 20 }, 2 -> { a: 30, b: 40 }),
    mw' = Map(1 -> { a: 100, b: 2, c: 3, d: 4, e: 5 }, 2 -> { a: 200, b: 2, c: 3, d: 4, e: 5 }),
    bm' = Map(),
    x' = 0,
  }
  action step = {
    val t1 = keep_small({ tag: x, val_a: { val k = (x % 2) + 1; ms.get(k).a } }).tag
    val t2 = keep_small({ tag: t1, val_a: { val k = (x % 2) + 1; mw.get(k).a } }).tag
    val w = keep_wide({ tag: t2, big: bm, val_a: { val k = (x % 2) + 1; ms.get(k).a } })
    all {
      ms' = ms,
      mw' = mw,
      bm' = w.big,
      x' = w.tag,
    }
  }
  val inv_all = x >= 0
  run test_p23_stable_ref = init.then(step).expect(x == 3 and bm.keys() == Set(2))
}
""",
        )
        sh_p23_u = runner.run_shadow_one(
            p23_unused_qnt,
            self.tc,
            cache_dir=self.shared_cache,
            max_samples=15,
            max_steps=4,
            replay_traces=1,
            verify_sanitizer=True,
        )
        self.assertEqual(sh_p23_u["overall"], "pass", sh_p23_u.get("errors"))

    def test_29_v050_full_coverage_upgrades(self) -> None:
        # ---- Upgrade 1: Non-recursive nested higher-order calls + genuine recursion rejected ----
        hof_qnt = self._write_temp_qnt(
            "v050_nested_hof",
            """module v050_nested_hof {
  type Item = { id: int, slot: int }
  var items: List[Item]

  pure def every(xs: List[Item], ok: Item => bool): bool =
    xs.indices().forall(n => ok(xs.nth(n)))

  action with_item(do_act: Item => bool): bool = {
    nondet idx = items.indices().oneOf()
    do_act(items.nth(idx))
  }

  action init = items' = [{ id: 1, slot: 10 }, { id: 2, slot: 20 }]
  action bump(it: Item): bool =
    items' = items.foldl([], (acc, x) => acc.append(if (x.id == it.id) { ...x, slot: x.slot + 1 } else x))
  action step = with_item(it => bump(it))

  val inv_all = every(items, a => every(items, b => a.id == b.id or a.slot != b.slot or a.slot >= 10))
  run test_nested_hof = init.then(bump({ id: 1, slot: 10 })).expect(
    every(items, a => every(items, b => a.id == b.id or a.slot != b.slot))
  )
}
""",
        )
        sh_hof = runner.run_shadow_one(
            hof_qnt, self.tc, cache_dir=self.shared_cache,
            max_samples=40, max_steps=6, replay_traces=2, verify_sanitizer=True,
        )
        self.assertEqual(sh_hof["overall"], "pass", sh_hof.get("errors"))

        # Genuine direct & closure-captured recursion must STILL fail closed in lower.py!
        # (Quint's parser rejects syntactic cycles with QNT099, so we also inject cyclic AST calls
        # directly to verify our lexical cycle guard and dynamic call-depth guard fail closed.)
        import copy as _copy
        rec_base = self._write_temp_qnt(
            "v050_rec_ast_base",
            """module v050_rec_ast_base {
  var x: int
  pure def apply1(f: int => int, v: int): int = f(v)
  pure def helper(n: int): int = n
  pure def bad(n: int): int = if (n <= 0) 0 else helper(n - 1)
  pure def bad_hof(n: int): int = if (n <= 0) 0 else apply1(m => helper(m), n - 1)
  action init = x' = 0
  action step = x' = bad(2)
  val inv_all = true
}
""",
        )
        doc_rb, _ = cache.typecheck_model(rec_base, self.tc)

        def _rewrite_call(node: object, old_op: str, new_op: str) -> None:
            if isinstance(node, dict):
                if node.get("kind") == "app" and node.get("opcode") == old_op:
                    node["opcode"] = new_op
                for v in node.values():
                    _rewrite_call(v, old_op, new_op)
            elif isinstance(node, list):
                for item in node:
                    _rewrite_call(item, old_op, new_op)

        doc_rec_direct = _copy.deepcopy(doc_rb)
        for decl in doc_rec_direct["modules"][0]["declarations"]:
            if decl.get("name") == "bad":
                _rewrite_call(decl["expr"], "helper", "bad")
        with self.assertRaises(Unsupported) as cm1:
            lower.lower_typed_ast(doc_rec_direct)
        self.assertIn("recursive definition unsupported", str(cm1.exception))

        doc_rec_hof = _copy.deepcopy(doc_rb)
        for decl in doc_rec_hof["modules"][0]["declarations"]:
            if decl.get("name") == "bad_hof":
                _rewrite_call(decl["expr"], "helper", "bad_hof")
            if decl.get("name") == "step":
                _rewrite_call(decl["expr"], "bad", "bad_hof")
        with self.assertRaises(Unsupported) as cm2:
            lower.lower_typed_ast(doc_rec_hof)
        self.assertIn("recursive definition unsupported", str(cm2.exception))

        # ---- Upgrade 2: Polymorphic fold_acc coercion during fixed-point inference ----
        poly_fold_qnt = self._write_temp_qnt(
            "v050_poly_fold_acc",
            """module v050_poly_fold_acc {
  type Slot = { tags: Set[str], scores: str -> int }
  var slots: List[Slot]

  action init = slots' = [{ tags: Set(), scores: Map() }, { tags: Set(), scores: Map() }]
  action step = {
    val updated = Set(0, 1).fold(
      [{ tags: Set(), scores: Map() }, { tags: Set(), scores: Map() }],
      (acc, i) => acc.replaceAt(i, {
        tags: acc.nth(i).tags.union(Set("ok")),
        scores: acc.nth(i).scores.put("k", i + 1),
      })
    )
    slots' = updated
  }
  val inv_all = slots.length() == 2 and slots.indices().forall(i =>
    slots.nth(i).tags.size() <= 1 and slots.nth(i).scores.keys().size() <= 1
  )
  run test_poly_fold = init.then(step).expect(
    slots.nth(0).tags == Set("ok") and slots.nth(1).scores.get("k") == 2
  )
}
""",
        )
        sh_poly = runner.run_shadow_one(
            poly_fold_qnt, self.tc, cache_dir=self.shared_cache,
            max_samples=30, max_steps=5, replay_traces=2, verify_sanitizer=True,
        )
        self.assertEqual(sh_poly["overall"], "pass", sh_poly.get("errors"))

        # ---- Upgrade 3: Non-initial init in directed tests + include_tests=False cache separation ----
        reinit_qnt = self._write_temp_qnt(
            "v050_reinit_and_nondet",
            """module v050_reinit_and_nondet {
  var x: int
  action init = x' = 0
  action inc = x' = x + 1
  action step = if (x < 5) inc else init
  val inv_all = x >= 0 and x <= 5
  run test_reinit = init.then(inc).expect(x == 1).then(init).expect(x == 0).then(inc).expect(x == 1 and inv_all)
}
""",
        )
        sh_reinit = runner.run_shadow_one(
            reinit_qnt, self.tc, cache_dir=self.shared_cache,
            max_samples=40, max_steps=8, replay_traces=2, verify_sanitizer=True,
        )
        self.assertEqual(sh_reinit["overall"], "pass", sh_reinit.get("errors"))

        nondet_reinit_qnt = self._write_temp_qnt(
            "v050_nondet_reinit",
            """module v050_nondet_reinit {
  var x: int
  action init = any { x' = 0, x' = 1 }
  action inc = x' = x + 1
  action step = if (x < 4) inc else init
  val inv_all = x >= 0 and x <= 4
  run test_nondet_reinit = init.then(inc).expect(x >= 1).then(init).expect(x == 0 or x == 1)
}
""",
        )
        sh_nd_reinit = runner.run_shadow_one(
            nondet_reinit_qnt, self.tc, cache_dir=self.shared_cache,
            max_samples=30, max_steps=6, replay_traces=2,
        )
        self.assertEqual(sh_nd_reinit["overall"], "pass", sh_nd_reinit.get("errors"))

        # Test include_tests=False skips test-only unsupported filter pick & separates cache keys
        sim_only_qnt = self._write_temp_qnt(
            "v050_sim_only_tests",
            """module v050_sim_only_tests {
  var bag: Set[int]
  var picked: int
  action init = all { bag' = Set(1, 2, 3), picked' = 0 }
  action pick_pos = {
    nondet v = bag.filter(e => e > 0).oneOf()
    all { bag' = bag, picked' = v }
  }
  action step = pick_pos
  val inv_all = picked >= 0 and picked <= 3
  run test_filter_pick = init.then(pick_pos).expect(picked > 0)
}
""",
        )
        doc_so, _ = cache.typecheck_model(sim_only_qnt, self.tc)
        with self.assertRaises(Unsupported):
            lower.lower_typed_ast(doc_so, include_tests=True)
        low_so = lower.lower_typed_ast(doc_so, include_tests=False)
        self.assertFalse(low_so.include_tests)
        self.assertEqual(len(low_so.tests), 0)
        art_so = cache.compile_or_fetch(
            sim_only_qnt, doc_so, self.tc, cache_dir=self.shared_cache, include_tests=False
        )
        r_so = cache.run_managed([str(art_so.binary_path), "--max-samples=50", "--max-steps=10"])
        self.assertEqual(r_so["rc"], 0, r_so["out"])
        # Cache key separation: include_tests=True vs False on a test-valid model produce distinct keys
        k_t = cache.compute_cache_key(reinit_qnt, self.tc, include_tests=True)
        k_f = cache.compute_cache_key(reinit_qnt, self.tc, include_tests=False)
        self.assertNotEqual(k_t[0], k_f[0])

        # ---- Upgrade 4: Partial assignment preceding guard / nondet in actionAll ----
        partial_ok_qnt = self._write_temp_qnt(
            "v050_partial_before_guard",
            """module v050_partial_before_guard {
  var mp: str -> int
  var out: int
  var ready: bool
  action init = all { mp' = Map("a" -> 10, "b" -> 20), out' = 0, ready' = true }
  action try_move = all {
    out' = mp.get("a") + 1,
    ready,
    nondet k = Set("a", "b").oneOf()
    all { mp' = mp.put(k, mp.get(k) + 1), ready' = not(ready) },
  }
  action reset = all { not(ready), mp' = mp, out' = out, ready' = true }
  action step = any { try_move, reset }
  val inv_all = out >= 0 and mp.keys() == Set("a", "b")
  run test_rollback_guard = init.then(all { out' = mp.get("a") + 5, false, mp' = mp, ready' = ready }).fail()
}
""",
        )
        sh_part = runner.run_shadow_one(
            partial_ok_qnt, self.tc, cache_dir=self.shared_cache,
            max_samples=60, max_steps=10, replay_traces=3, verify_sanitizer=True,
        )
        self.assertEqual(sh_part["overall"], "pass", sh_part.get("errors"))

        # Negative trap-order test: partial assignment BEFORE false guard MUST trap (matching Quint Rust)!
        partial_trap_qnt = self._write_temp_qnt(
            "v050_partial_trap_before_false",
            """module v050_partial_trap_before_false {
  var mp: str -> int
  var out: int
  action init = all { mp' = Map("a" -> 1), out' = 0 }
  action step = all {
    out' = mp.get("missing"),
    false,
    mp' = mp,
  }
  val inv_all = true
}
""",
        )
        doc_pt, _ = cache.typecheck_model(partial_trap_qnt, self.tc)
        art_pt = cache.compile_or_fetch(partial_trap_qnt, doc_pt, self.tc, cache_dir=self.shared_cache)
        r_pt = cache.run_managed([str(art_pt.binary_path), "--max-samples=5", "--max-steps=5"])
        self.assertNotEqual(r_pt["rc"], 0, "partial write before false guard must trap, not return false")
        self.assertIn("map get on missing key", r_pt["out"])
        # Confirm official Quint Rust also traps on this exact model!
        q_pt = cache.run_managed([
            str(self.tc.quint_bin), "run", str(partial_trap_qnt),
            "--backend=rust", "--max-samples=5", "--max-steps=5",
        ])
        self.assertNotEqual(q_pt["rc"], 0, f"Quint Rust should also trap: {q_pt['out']}")

        # ---- Upgrade 5: Exact signed 128-bit integers (Qint128) ----
        i128_qnt = self._write_temp_qnt(
            "v050_qint128_full",
            """module v050_qint128_full {
  pure val I64_MAX = 9223372036854775807
  pure val U64_MAX = 18446744073709551615
  var total: int
  var neg_v: int
  var bag: Set[int]
  var ledger: int -> int
  var hist: List[int]

  action init = all {
    total' = U64_MAX,
    neg_v' = -7,
    bag' = Set(U64_MAX, I64_MAX + 1, -U64_MAX),
    ledger' = Map(U64_MAX -> 100, -U64_MAX -> -100),
    hist' = [I64_MAX, U64_MAX, U64_MAX + 1],
  }
  action step = {
    nondet d = Set(-3, 2, 5).oneOf()
    val next_tot = if (total < U64_MAX + 1000) total + d else U64_MAX
    val q = (-7) / d
    val r = (-7) % d
    val prod = (I64_MAX + 1) * 4
    val pw = 2 ^ 70
    val rng = (-1).to(1).map(o => U64_MAX + o)
    all {
      total' = next_tot,
      neg_v' = q + r + (prod / 4) - (I64_MAX + 1) + (pw / pw),
      bag' = bag.union(rng),
      ledger' = ledger.put(next_tot, ledger.get(U64_MAX) + 1),
      hist' = hist.replaceAt(1, next_tot).slice(0, 3),
    }
  }
  val inv_all = and {
    total >= U64_MAX - 100,
    bag.contains(U64_MAX),
    bag.contains(-U64_MAX),
    ledger.get(U64_MAX) >= 100,
    hist.length() == 3,
    hist.nth(0) == I64_MAX,
    hist.nth(2) == U64_MAX + 1,
  }
  run test_i128_arith = init.then(all {
    total' = U64_MAX + 1,
    neg_v' = (-7) / 3 + (-7) % 3,
    bag' = bag.union((U64_MAX - 1).to(U64_MAX + 1)),
    ledger' = ledger.put(U64_MAX + 1, (I64_MAX + 1) * 2),
    hist' = hist.replaceAt(0, (-U64_MAX) - 1),
  }).expect(
    total == 18446744073709551616
    and neg_v == -3
    and ledger.get(18446744073709551616) == 18446744073709551616
    and hist.nth(0) == -18446744073709551616
    and bag.size() == 5
  )
}
""",
        )
        doc_128, _ = cache.typecheck_model(i128_qnt, self.tc)
        low_128 = lower.lower_typed_ast(doc_128)
        self.assertEqual(low_128.int_width, 128)
        sh_128 = runner.run_shadow_one(
            i128_qnt, self.tc, cache_dir=self.shared_cache,
            oracle="typescript",
            max_samples=40, max_steps=8, replay_traces=3, verify_sanitizer=True,
        )
        self.assertEqual(sh_128["overall"], "pass", sh_128.get("errors"))
        # Also verify exact Quint Rust ITF replay parity on 128-bit model (without 128-bit .to() bounds which Quint Rust rejects with QNT601)
        i128_rust_qnt = self._write_temp_qnt(
            "v050_qint128_rust_parity",
            """module v050_qint128_rust_parity {
  pure val I64_MAX = 9223372036854775807
  pure val U64_MAX = 18446744073709551615
  var total: int
  var ledger: int -> int
  action init = all { total' = U64_MAX, ledger' = Map(U64_MAX -> 1) }
  action step = {
    nondet d = Set(-3, 2, 5).oneOf()
    val nt = total + d
    all { total' = nt, ledger' = ledger.put(nt, (I64_MAX + 1) * 2) }
  }
  val inv_all = total >= U64_MAX - 100 and ledger.keys().contains(U64_MAX)
  run test_rust_i128 = init.then(all { total' = U64_MAX + 1, ledger' = ledger.put(U64_MAX + 1, 2) }).expect(total == 18446744073709551616)
}
""",
        )
        sh_128_r = runner.run_shadow_one(
            i128_rust_qnt, self.tc, cache_dir=self.shared_cache,
            oracle="rust",
            max_samples=40, max_steps=8, replay_traces=4,
        )
        self.assertEqual(sh_128_r["overall"], "pass", sh_128_r.get("errors"))

        # Check explicit int_width=128 vs 64 cache separation
        k_64 = cache.compute_cache_key(reinit_qnt, self.tc, int_width=64)
        k_128 = cache.compute_cache_key(reinit_qnt, self.tc, int_width=128)
        self.assertNotEqual(k_64[0], k_128[0])

        # Checked i128 overflow and I128_MIN / -1 must trap cleanly!
        for label, body_expr in [
            ("v050_i128_add_ovf", "170141183460469231731687303715884105727 + 1"),
            ("v050_i128_div_min", "(-170141183460469231731687303715884105728) / (-1)"),
        ]:
            with self.subTest(i128_trap=label):
                p = self._write_temp_qnt(
                    label,
                    f"""module {label} {{
  var x: int
  action init = x' = 0
  action step = x' = {body_expr}
  val inv_all = true
}}
""",
                )
                art = cache.compile_or_fetch(p, cache.typecheck_model(p, self.tc)[0], self.tc, cache_dir=self.shared_cache)
                r = cache.run_managed([str(art.binary_path), "--max-samples=5", "--max-steps=5"])
                self.assertNotEqual(r["rc"], 0, f"{label} did not trap: {r['out']}")
                self.assertIn("integer overflow", r["out"])

        # ---- Upgrade 6: Strengthened strict Set.fold + canonical Set.fold mode ----
        # 6a. Newly strict order-independent patterns: List.replaceAt at injective index,
        # filtered max, if (c >= id) c + 1 else id, and record max on injective key.
        strict_fold_qnt = self._write_temp_qnt(
            "v050_strict_set_fold",
            """module v050_strict_set_fold {
  type Entry = { id: int, score: int }
  var board: List[int]
  var next_id: int
  var top_even: int
  var best: Entry

  action init = all {
    board' = [0, 0, 0, 0],
    next_id' = 0,
    top_even' = -1,
    best' = { id: -1, score: -1 },
  }
  action step = {
    val ids = Set(0, 1, 2, 3)
    val b2 = ids.fold(board, (acc, i) => acc.replaceAt(i, board.nth(i) + i + 1))
    val nid = ids.fold(0, (id, c) => if (c >= id) c + 1 else id)
    val te = ids.fold(-1, (m, c) => if (c % 2 == 0 and c > m) c else m)
    val recs = ids.map(i => { id: i, score: (i % 3) * 10 })
    val be = recs.fold(
      { id: -1, score: -1 },
      (cur, r) => if (r.score > cur.score or (r.score == cur.score and r.id > cur.id)) r else cur
    )
    all { board' = b2, next_id' = nid, top_even' = te, best' = be }
  }
  val inv_all = and {
    board.length() == 4,
    next_id == 0 or next_id == 4,
    top_even == -1 or top_even == 2,
    best.id == -1 or best.id == 2,
  }
  run test_strict_folds = init.then(step).expect(
    board == [1, 2, 3, 4] and next_id == 4 and top_even == 2 and best == { id: 2, score: 20 }
  )
}
""",
        )
        doc_sf, _ = cache.typecheck_model(strict_fold_qnt, self.tc)
        low_sf = lower.lower_typed_ast(doc_sf, set_fold_order="strict")
        self.assertFalse(low_sf.has_order_dependent_set_fold)
        sh_sf = runner.run_shadow_one(
            strict_fold_qnt, self.tc, cache_dir=self.shared_cache,
            max_samples=40, max_steps=6, replay_traces=3, set_fold_order="strict", verify_sanitizer=True,
        )
        self.assertEqual(sh_sf["overall"], "pass", sh_sf.get("errors"))
        self.assertEqual(sh_sf["itf_replay"], "verified")

        # 6b. Canonical Set.fold mode on order-dependent accumulator (RecT with List + Map + Set + non-singleton extract)
        canon_fold_qnt = self._write_temp_qnt(
            "v050_canonical_set_fold",
            """module v050_canonical_set_fold {
  type Acc = { order: List[int], seen: Set[int], pos: int -> int }
  var st: Acc
  var picked: int

  action init = all {
    st' = { order: [], seen: Set(), pos: Map() },
    picked' = 0,
  }
  action step = {
    val xs = Set(3, 1, 2)
    val next_st = xs.fold(
      { order: [], seen: Set(), pos: Map() },
      (acc, e) => {
        order: acc.order.append(e),
        seen: acc.seen.union(Set(e)),
        pos: acc.pos.put(e, acc.order.length()),
      }
    )
    val one = xs.fold(0, (_, x) => x)
    all { st' = next_st, picked' = one }
  }
  val inv_all = st.seen.size() == st.order.length() and st.pos.keys() == st.seen and (picked == 0 or Set(1, 2, 3).contains(picked))
  run test_canon_fold = init.then(step).expect(st.seen == Set(1, 2, 3) and st.order.length() == 3 and inv_all)
}
""",
        )
        doc_cf, _ = cache.typecheck_model(canon_fold_qnt, self.tc)
        with self.assertRaises(Unsupported):
            lower.lower_typed_ast(doc_cf, set_fold_order="strict")
        low_cf = lower.lower_typed_ast(doc_cf, set_fold_order="canonical")
        self.assertTrue(low_cf.has_order_dependent_set_fold)
        self.assertGreaterEqual(low_cf.order_dependent_fold_count, 2)
        # Cache key separation between strict and canonical
        k_s = cache.compute_cache_key(canon_fold_qnt, self.tc, set_fold_order="strict")
        k_c = cache.compute_cache_key(canon_fold_qnt, self.tc, set_fold_order="canonical")
        self.assertNotEqual(k_s[0], k_c[0])
        # Shadow auto mode falls back cleanly to canonical and marks itf_replay skipped!
        sh_cf = runner.run_shadow_one(
            canon_fold_qnt, self.tc, cache_dir=self.shared_cache,
            max_samples=40, max_steps=6, replay_traces=2, set_fold_order="auto", verify_sanitizer=True,
        )
        self.assertEqual(sh_cf["overall"], "pass", sh_cf.get("errors"))
        self.assertEqual(sh_cf["set_fold_order"], "canonical")
        self.assertEqual(sh_cf["itf_replay"], "skipped_unspecified_set_fold_order")

        # Broken inv_all in canonical Set.fold mode MUST still fail closed ([violation])!
        canon_broken_qnt = self._write_temp_qnt(
            "v050_canonical_broken_inv",
            """module v050_canonical_broken_inv {
  var xs: List[int]
  action init = xs' = []
  action step = xs' = Set(1, 2, 3).fold([], (acc, e) => acc.append(e))
  val inv_all = xs.length() < 3
}
""",
        )
        art_cb = cache.compile_or_fetch(
            canon_broken_qnt,
            cache.typecheck_model(canon_broken_qnt, self.tc)[0],
            self.tc,
            cache_dir=self.shared_cache,
            set_fold_order="canonical",
            include_tests=False,
        )
        r_cb = cache.run_managed([str(art_cb.binary_path), "--max-samples=20", "--max-steps=5"])
        self.assertNotEqual(r_cb["rc"], 0, "broken invariant in canonical Set.fold mode must fail closed")
        self.assertIn("[violation]", r_cb["out"])

        # ---- Adversarial Audit Regressions (P0-1 .. P2-2) ----

        # P0-1: _unfold_for_order_check must abort on fold_eval (helper wrapping foldl AND local val wrapping foldl)
        for label, src in [
            (
                "v050_p01_helper_foldl",
                """module v050_p01_helper_foldl {
  var xs: List[int]
  pure def push_one(a: List[int], v: int): List[int] = [1].foldl(a, (cur, _) => cur.append(v))
  action init = xs' = []
  action step = xs' = Set(1, 2).fold([], (acc, e) => push_one(acc, e))
  val inv_all = xs.length() <= 2
}
""",
            ),
            (
                "v050_p01_local_foldl",
                """module v050_p01_local_foldl {
  var xs: List[int]
  action init = xs' = []
  action step = xs' = Set(1, 2).fold([], (acc, e) => {
    val u = acc
    val t = [1].foldl(u, (cur, _) => cur.append(e))
    t
  })
  val inv_all = xs.length() <= 2
}
""",
            ),
        ]:
            with self.subTest(p01=label):
                p = self._write_temp_qnt(label, src)
                doc_p01, _ = cache.typecheck_model(p, self.tc)
                with self.assertRaises(Unsupported):
                    lower.lower_typed_ast(doc_p01, set_fold_order="strict")
                low_p01_c = lower.lower_typed_ast(doc_p01, set_fold_order="canonical")
                self.assertTrue(low_p01_c.has_order_dependent_set_fold)

        # P0-2: Guarded set_fold_sentinel must NOT spuriously panic on filtered-out elements or evaluate dead partial branches;
        # and canonical mode must emit plain set_fold (not set_fold_sentinel).
        p02_qnt = self._write_temp_qnt(
            "v050_p02_guarded_sentinel",
            """module v050_p02_guarded_sentinel {
  var a: int
  var b: int
  action init = all { a' = 0, b' = -1 }
  action step = all {
    a' = Set(0, 5).fold(0, (acc, x) => if (x > 0 and (acc == 0 or x > acc)) x else acc),
    b' = Set(0, 2).fold(-1, (acc, x) => if (x > 0 and (acc == -1 or (10 / x) > acc)) (10 / x) else acc),
  }
  val inv_all = (a == 0 or a == 5) and (b == -1 or b == 5)
  run test_guarded_sentinels = init.then(step).expect(a == 5 and b == 5)
}
""",
        )
        sh_p02 = runner.run_shadow_one(
            p02_qnt, self.tc, cache_dir=self.shared_cache,
            max_samples=20, max_steps=4, replay_traces=2, set_fold_order="strict", verify_sanitizer=True,
        )
        self.assertEqual(sh_p02["overall"], "pass", sh_p02.get("errors"))
        doc_p02, _ = cache.typecheck_model(p02_qnt, self.tc)
        low_p02_c = lower.lower_typed_ast(doc_p02, set_fold_order="canonical")
        self.assertTrue(low_p02_c.has_order_dependent_set_fold)
        self.assertTrue(all(f.op != "set_fold_sentinel" for f in low_p02_c.folds.values()))
        art_p02_c = cache.compile_or_fetch(
            p02_qnt, doc_p02, self.tc, cache_dir=self.shared_cache, set_fold_order="canonical"
        )
        r_p02_c = cache.run_managed([str(art_p02_c.binary_path), "--tests"])
        self.assertEqual(r_p02_c["rc"], 0, r_p02_c["out"])

        # P0-3: map_put vs map_set must NOT share a mergeable map_const tag across ite branches
        p03_qnt = self._write_temp_qnt(
            "v050_p03_map_put_vs_set",
            """module v050_p03_map_put_vs_set {
  var m: int -> int
  action init = m' = Map()
  action step = m' = Set(1, 2).fold(Map(), (acc, x) => if (x == 1) acc.put(0, 42) else acc.set(0, 42))
  val inv_all = true
}
""",
        )
        with self.assertRaises(Unsupported):
            lower.lower_typed_ast(cache.typecheck_model(p03_qnt, self.tc)[0], set_fold_order="strict")

        # P0-4: Short-circuit and/or trap-order dependence must be rejected in strict mode
        for label, src in [
            (
                "v050_p04_filtered_and_trap",
                """module v050_p04_filtered_and_trap {
  var v: int
  action init = v' = 2
  action step = v' = Set(0, 1, 3).fold(2, (acc, x) => if (x < acc and (1 / (x - 1) != 0)) x else acc)
  val inv_all = true
}
""",
            ),
            (
                "v050_p04_bool_and_trap",
                """module v050_p04_bool_and_trap {
  var ok: bool
  action init = ok' = true
  action step = ok' = Set(1, 2).fold(true, (acc, x) => acc and (1 / (x - 2) != 0))
  val inv_all = true
}
""",
            ),
        ]:
            with self.subTest(p04=label):
                p = self._write_temp_qnt(label, src)
                with self.assertRaises(Unsupported):
                    lower.lower_typed_ast(cache.typecheck_model(p, self.tc)[0], set_fold_order="strict")

        # P1-1: Polymorphic row/compound coercion must never crash CodeEmitter; shared CompoundRefT coerces cleanly
        from quint_kova import emit as emit_mod

        p11_filter_qnt = self._write_temp_qnt(
            "v050_p11_poly_set_filter",
            """module v050_p11_poly_set_filter {
  type R = { a: int, s: Set[int] }
  var xs: Set[R]
  pure def mk_filtered(k) = Set({ a: k, s: Set() }).filter(r => r.a == k)
  action init = xs' = Set()
  action step = xs' = mk_filtered(1)
  val inv_all = xs.size() <= 1
}
""",
        )
        doc_p11f, _ = cache.typecheck_model(p11_filter_qnt, self.tc)
        try:
            low_p11f = lower.lower_typed_ast(doc_p11f)
        except Unsupported:
            pass  # Clean fail-closed pre-selection is expected!
        else:
            # If it lowers concretely, CodeEmitter must succeed with zero crashes.
            emit_mod.CodeEmitter(low_p11f).build_sources()

        p11_nth_qnt = self._write_temp_qnt(
            "v050_p11_multi_field_nth",
            """module v050_p11_multi_field_nth {
  type Box = { nums: Set[int], tags: Set[str] }
  var box: Box
  action init = box' = { nums: Set(), tags: Set() }
  action step = box' = [{ nums: Set(), tags: Set() }].nth(0)
  val inv_all = box.nums.size() == 0 and box.tags.size() == 0
  run test_multi_nth = init.then(step).expect(inv_all)
}
""",
        )
        sh_p11n = runner.run_shadow_one(
            p11_nth_qnt, self.tc, cache_dir=self.shared_cache,
            max_samples=20, max_steps=4, replay_traces=2,
        )
        self.assertEqual(sh_p11n["overall"], "pass", sh_p11n.get("errors"))

        # P1-2: Partial assignment before false guard in nondet static init must trap in directed test (matching Quint)
        p12_qnt = self._write_temp_qnt(
            "v050_p12_nondet_init_trap",
            """module v050_p12_nondet_init_trap {
  var x: int
  var y: int
  action init = any {
    all { x' = 1 / 0, false, y' = 0 },
    all { x' = 1, y' = 2 },
  }
  action step = all { x' = x, y' = y }
  val inv_all = true
  run test_init_trap = init.expect(x == 1)
}
""",
        )
        doc_p12, _ = cache.typecheck_model(p12_qnt, self.tc)
        art_p12 = cache.compile_or_fetch(p12_qnt, doc_p12, self.tc, cache_dir=self.shared_cache)
        r_p12 = cache.run_managed([str(art_p12.binary_path), "--tests"])
        self.assertNotEqual(r_p12["rc"], 0, f"nondet init partial trap before false guard must trap: {r_p12['out']}")
        self.assertIn("division by zero", r_p12["out"])

        # P2-1: q128_to_str emits valid Kova syntax (no inline `;`)
        em_128 = emit_mod.CodeEmitter(low_128)
        em_128.helpers.add("q128_to_str")
        em_128.helpers.add("q128_u128")
        _, main_128_str, _ = em_128.build_sources()
        self.assertIn("fn (v: Qint128).to_str() String {", main_128_str)
        self.assertNotIn("j -= 1; out->push", main_128_str)

        # P2-2: itf_replay_status reports skipped_oracle_failed (with traces=0) when Quint sim fails
        p22_qnt = self._write_temp_qnt(
            "v050_p22_oracle_failed_replay",
            """module v050_p22_oracle_failed_replay {
  var x: int
  action init = x' = 0
  action step = x' = x + 1
  val inv_all = x < 2
}
""",
        )
        sh_p22 = runner.run_shadow_one(
            p22_qnt, self.tc, cache_dir=self.shared_cache,
            max_samples=10, max_steps=5, replay_traces=2,
        )
        self.assertEqual(sh_p22["overall"], "fail")
        self.assertEqual(sh_p22["itf_replay"], "skipped_oracle_failed")
        self.assertEqual(sh_p22["kova"]["replay"]["traces"], 0)

        # Re-audit P1-1: fold probe flag is thread-local (isolated across worker threads)
        from quint_kova import types as qtypes_mod
        import threading as _threading

        seen_other_thread: list[bool] = []
        prev_probe = qtypes_mod.set_in_fold_probe(True)
        try:
            self.assertTrue(qtypes_mod.in_fold_probe())
            t = _threading.Thread(target=lambda: seen_other_thread.append(qtypes_mod.in_fold_probe()))
            t.start()
            t.join()
            self.assertEqual(seen_other_thread, [False])
        finally:
            qtypes_mod.set_in_fold_probe(prev_probe)
        self.assertFalse(qtypes_mod.in_fold_probe())

        # Re-audit P2-1: discarded local_let trial with polymorphic body_ty rolls back folds & counts
        p21_roll_qnt = self._write_temp_qnt(
            "v050_p21_local_let_rollback",
            """module v050_p21_local_let_rollback {
  var st: { a: List[int], b: Set[int] }
  action init = st' = { a: [], b: Set() }
  action step = {
    val tmp = [1].foldl(0, (_, _) => 1)
    st' = { a: Set(1, 2).fold([tmp], (acc, e) => acc.append(tmp + e)), b: Set() }
  }
  val inv_all = st.a.length() <= 3 and st.b.size() == 0
}
""",
        )
        doc_p21r, _ = cache.typecheck_model(p21_roll_qnt, self.tc)
        low_p21r = lower.lower_typed_ast(doc_p21r, set_fold_order="canonical", include_tests=False)
        self.assertEqual(low_p21r.order_dependent_fold_count, 1)
        # Ensure zero orphan folds reference deleted local_leaf IDs and codegen succeeds
        for fd in low_p21r.folds.values():
            for ex in (fd.coll, *fd.init_leaves, *fd.body_leaves):
                stack = [ex]
                while stack:
                    cur = stack.pop()
                    if isinstance(cur, qtypes_mod.Expr):
                        if cur.op == "local_leaf":
                            self.assertIn(int(cur.args[0]), low_p21r.local_types)
                        for a in cur.args:
                            stack.append(a)
                    elif isinstance(cur, tuple):
                        stack.extend(cur)
        emit_mod.CodeEmitter(low_p21r).build_sources()


if __name__ == "__main__":
    unittest.main(verbosity=2)
