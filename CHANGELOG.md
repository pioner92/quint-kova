# Changelog

All notable changes to `quint-kova` are documented in this file.

## [0.5.0] - 2026-12-30

### Added
- **Higher-order nested operator & action calls:** Lexical definition cycle tracking with a bounded dynamic call depth (`<= 32`) allows non-recursive nested calls to higher-order operators (e.g., `every(a => every(b => ...))`) and higher-order action lambdas while continuing to reject genuine direct, mutual, or closure-captured recursion.
- **Polymorphic `fold_acc` coercion:** Fixed-point type inference in `Set.fold` / `List.foldl` now coerces polymorphic accumulator expressions (`fold_acc`, `fold_get`, `local_leaf`, `helper_param`, etc.) to unified concrete types while preserving strict concrete-type validation prior to code generation.
- **Non-initial `init` in directed tests & sim-only lowering (`include_tests=False`):** Directed `run test_*` sequences now support deterministic and bounded nondeterministic `init` re-initialization at any step position (`s_idx >= 1`), and `sim` / `red-check` (and `--sim-only` / `--no-tests`) skip test lowering via `include_tests=False` (separated in the binary cache key).
- **Partial assignments before guards/`nondet` in `actionAll`:** Pending partial assignments whose right-hand sides are not proven total now flush their non-total leaf and effect checks before subsequent guards, `assert`, `nondet`, `any`, or `if` nodes—preserving exact Quint left-to-right trap ordering and rollback-free guard failure semantics.
- **Exact signed 128-bit integers (`Qint128`):** Automatic upgrade to checked signed 128-bit two's-complement arithmetic (`Qint128`) whenever integer literals exceed `i64` bounds (or explicitly via `--int-width=128`), with full support for containers, ranges, hashing, ITF `#bigint` serialization, and overflow/div-by-zero trapping while keeping standard 64-bit models zero-overhead `i64`.
- **Strengthened order-independent `Set.fold` proof + `--set-fold-order=canonical|strict`:**
  - Extended strict order-independence verification (`--set-fold-order=strict`) to cover injective `List.replaceAt`, filtered `max`/`min`, `if (c >= acc) c + 1 else acc`, record `max`/`min` on injective/tie-broken keys, and memoized deep helper unfolding.
  - Added `--set-fold-order=canonical` (default for `sim`) to lower order-dependent `Set.fold` expressions over canonically sorted sets with stack-safe arena commits, and `--set-fold-order=auto` in `shadow` (trying `strict` first for exact ITF replay parity, then falling back to `canonical` for simulation + named-test parity while recording `itf_replay: "skipped_unspecified_set_fold_order"`).
- Cache & semantics metadata updated (`LOWERING_VERSION = "0.5.0"`, `SEMANTICS_VERSION = "quint-kova-sem-v4"`) with `set_fold_order`, `include_tests`, and `int_width` encoded in the binary cache key.

### Fixed
- Avoided Kova reserved primitive type names (`f32`/`f64`) when generating container row reader locals (`rf{j}`).
- Aligned depth-2 `List` top-level capacity budget with depth-2 `Set`/`Map` budgets under default memory limits so deep lists of nested records do not prematurely hit capacity panics.

## [0.4.1] - 2026-12-30

### Performance
- Transactional 3-phase in-place leaf commits eliminating full-`State` copies (`var next = s` / `s = next`) while preserving exact simultaneous swap semantics, guard-failure non-mutation, and Quint trap ordering.
- Bottom-up helper leaf-slicing and transitive pass-through return elimination across `helper_call`, `compound_ite`, `compound_let`, and `let_val`.
- Out-parameter (`out: mut Ret`) emission for large (`>= 256 B`) helper/fold returns, demand-driven in-place fold accumulators (`eval_fold_*_mut`), live-only (`0..<len`) container copies, and direct large-row field writes (`>= 64 B`).
- Zero-copy indexed reads on stable container references, fused range/slice/tail/key/index iterators, and height-stratified heap-boxed `Arena` temporaries (stratifying helper/fold, leaf-plan, and projected path tiers so large nested-container models run with O(1) stack frames under both release and ASan/UBSan).

### Added
- Synthetic regression suites `test_27_zero_copy_inplace_arena_regressions` and `test_28_adversarial_zero_copy_review_regressions` (28-group standalone test corpus, all passing under default, release, and ASan/UBSan).

## [0.4.0] - 2026-12-30

### Added
- Standalone Python package (`quint-kova`) with CLI entrypoint (`quint-kova check-support | compile | sim | tests | shadow | red-check`).
- Arbitrary-depth recursive type system (`Scalar`, `Rec`, `Tup` incl. unit `()`, `Sum` variants, nested `Set`/`List`/`Map`) with stack-safe adaptive checked capacities and recursive ITF encoding.
- Official Quint multi-module flattener (`flatten_quint.mjs`) supporting `import`/`export`/`instance`, parameterized modules, and export-only imported `run` retention.
- Scoped contextual empty-collection specialization (`specialize.py`) protecting polymorphic type scheme variables.
- Compact pure helper extraction (`helper_<id>`), lazy `compound_ite`, sound definite-eval `let_val`, in-place local container mutations, polymorphic `def`s, lexical closures, `List.foldl`, strict monoid-tagged order-independent `Set.fold` verification, and lazy/materialized `powerset` & `setOfMaps`.
- Hierarchical `ActionTree` scheduler (`scheduler.py`) with exact 64-bit wrapping Squares RNG, Fisher-Yates `actionAny` branch weighting, and independent `Pick1`/`PickCursor` per lexical `nondet`.
- Multi-invariant (`auto`, single, comma-separated), `--observation`, `--test-match`, `--verify-sanitizer` (ASan/UBSan), and `red-check` mutation sensitivity harness.
- Cryptographic atomic binary-only cache (`quint-kova-cache-v2`, `quint-kova-sem-v3`) with lexer-based transitive `.qnt` closure hashing, TOCTOU protection, and zero verdict caching.
- 26-group standalone synthetic test corpus and macOS/Linux CI workflow.
