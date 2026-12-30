# Changelog

All notable changes to `quint-kova` are documented in this file.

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
