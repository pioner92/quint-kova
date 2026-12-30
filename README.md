# quint-kova

**Official typed-AST Quint → [Kova Next](https://github.com/pioner92/kova-next) native compiler, simulator, ITF trace verifier, and shadow-mode runner.**

`quint-kova` compiles a strictly verified bounded subset of [Quint](https://github.com/informalsystems/quint) (0.35+) specifications directly from Quint's official typechecked/flattened AST into standalone native Kova binaries — keeping `.qnt` files as the single canonical source of truth with **zero manual rewrites**.

---

## Key Properties

- **Official Quint frontend:** Runs `@informalsystems/quint` (`load -> parse -> typecheck -> compile --flatten`) first. Syntax and type errors always fail closed.
- **Strict fail-closed contract:**
  - *Pre-selection:* Unsupported constructs (e.g., `BigInt` outside signed `i64`, order-dependent `Set.fold`, `chooseSome`, LTL temporal operators) are cleanly rejected before execution and fall back to standard Quint in `shadow` mode.
  - *Post-selection:* Once compiled to Kova, any lowering, compiler, cache-integrity, overflow, invariant, named-test, or oracle-mismatch error is a hard failure — never silently masked by fallback.
- **Binary-only cryptographic cache:** Caches compiled native executables and lowering metadata (never simulation/test verdicts), keyed by transitive `.qnt` source closure, Quint package identity, lowering source hashes, semantics/schema versions, bounds, compile profile, Kova binary SHA-256, and host architecture, with atomic publishing and TOCTOU verification.
- **Hierarchical Quint scheduler:** Exact 64-bit wrapping Squares RNG (matching Quint TS), Fisher-Yates `actionAny` branch weighting, and one independent `Pick1`/`PickCursor` per lexical `nondet` let (re-drawing inner choices on outer retries).
- **Rich Quint type & language support:** Arbitrary-depth nested `Set`, `List`, `Map`, closed `Record`s, `Tuple`s (including unit `()`), algebraic `Sum` types (`variant`/`matchVariant`), parameterized multi-module imports/exports/instances, polymorphic `def`s, lexical closures, compact pure helpers (`helper_<id>`), lazy `compound_ite`, `List.foldl`, provably order-independent `Set.fold`, and lazy/materialized `powerset` & `setOfMaps`.
- **Differential shadow verification:** Replays real Quint ITF traces step-by-step against the generated native binary, compares named tests and invariant verdicts, and supports ASan/UBSan builds (`--verify-sanitizer`).

---

## Requirements

- Python `>= 3.11`
- Node.js `>= 20` and `@informalsystems/quint` (`0.35.x`)
- [Kova Next](https://github.com/pioner92/kova-next) compiler (`kova` or `kova_proved`)

---

## Installation

```bash
pip install -e .
```

Configure toolchain locations (or ensure `quint` and `kova` / `kova_proved` are in `PATH`):

```bash
export QUINT_BIN=/path/to/quint
export KOVA_BIN=/path/to/kova_proved
```

---

## Quick Start

```bash
# 1. Inspect support status across a directory of .qnt models
quint-kova check-support tests/fixtures/

# 2. Compile a model into a cached native release binary
quint-kova compile tests/fixtures/counter_record.qnt

# 3. Run native simulation (2000 traces x 30 steps)
quint-kova sim tests/fixtures/counter_record.qnt --max-samples=2000 --max-steps=30 --seed=0x4567

# 4. Search for an observation witness
quint-kova sim tests/fixtures/counter_record.qnt --observation=wasLocked --no-invariant

# 5. Execute named `run test_*` scenarios natively
quint-kova tests tests/fixtures/counter_record.qnt

# 6. Run shadow-mode verification against Quint (ITF replay + named tests + ASan/UBSan)
quint-kova shadow tests/fixtures/ --oracle=rust --replay-traces=4 --verify-sanitizer

# 7. Run a mutation red-check (expect the invariant to catch the injected bug)
quint-kova red-check tests/fixtures/counter_record.qnt \
  --invariant=inv_bounds \
  --find="st.count < st.limit" \
  --replace="st.count <= st.limit" \
  --max-samples=500 --max-steps=20
```

---

## Architecture

```
  .qnt (+ transitive imports)
        │
        ▼
  Official Quint Frontend (quint typecheck / flatten_quint.mjs)
        │  typed FlatModule JSON (BigInt-safe)
        ▼
  Contextual Empty-Collection Specialization (specialize.py)
        │
        ▼
  Unified Lowerer (lower.py + types.py)
        │  Recursive TypeRegistry, HelperDefs, FoldDefs, ActionTree
        ▼
  Kova Code Emitter (emit.py + scheduler.py)
        │  Zero-warning Kova source + Squares RNG + PickCursor + ITF replay
        ▼
  Kova Compiler (default / release / sanitize) -> Atomic Binary Cache (cache.py)
        │
        ▼
  Native Execution & Shadow Verifier (runner.py + itf.py)
```

See detailed documentation in:
- [`docs/architecture.md`](docs/architecture.md)
- [`docs/supported-subset.md`](docs/supported-subset.md)
- [`docs/semantics-and-caching.md`](docs/semantics-and-caching.md)

---

## Honest Scope & Limitations

`quint-kova` targets **bounded simulation, observation search, directed `run` tests, and ITF trace replay**. It does **not** replace symbolic model checkers (e.g., Apalache) or temporal logic (`always`/`eventually`).

Known boundaries (all rejected fail-closed before backend selection):
1. **Signed 64-bit integers (`i64`):** Checked signed arithmetic traps on overflow/division-by-zero; constants outside `[-2^63, 2^63 - 1]` are rejected pre-selection.
2. **Order-dependent `Set.fold` & `chooseSome`:** Because Quint `Set` iteration order is unspecified, only provably order-independent monoid folds and runtime-checked singletons are accepted.
3. **Stochastic seed trajectories:** While Squares RNG and `PickCursor` match Quint TS, dynamic `Set` elements are canonically sorted rather than hash-trie ordered, so rare multi-step bugs can hit at different trace counts on a single fixed seed (use multiple spaced counter seeds or larger budgets for mutation checks).
4. **Recursive `def` and LTL operators:** Rejected pre-selection.
5. **Deeply nested large value-type maps:** Models with large depth-2/3 `Map<K, Rec<Map, Set>>` state values remain memory-tiny (single-digit MiB RSS) but can incur value-copy overhead in tight helper loops relative to reference-counted interpreters.

---

## Running the Test Suite

```bash
QUINT_BIN=/path/to/quint KOVA_BIN=/path/to/kova_proved \
  PYTHONPATH=src python3 -B -W error::ResourceWarning -m unittest discover -s tests -v
```

---

## License

[MIT](LICENSE)
