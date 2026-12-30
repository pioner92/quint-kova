# Changelog

All notable changes to `quint-kova` are documented in this file.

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
