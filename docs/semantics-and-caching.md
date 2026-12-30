# Semantics, Scheduling, and Caching

## Evaluation & Soundness Contract

1. **Pure helper calls vs local `val`:**
   - Arguments to `def`/`pure def` calls are evaluated eagerly (matching Quint 0.35).
   - Local `val` bindings preserve call-by-name laziness; they are hoisted into eager `let_val` / `compound_let` temporaries only when static analysis proves the binding is definitely evaluated (`_ast_definitely_evaluates`).
   - Record/tuple field projection (`{ a: 1/0, b: 2 }.b`) and `matchVariant` preserve partial errors in discarded fields/scrutinees, including 0-leaf unit `()` expressions (`TupVal.effects`).
   - `set_forall` and `set_exists` only short-circuit when the predicate is provably total (`quint_total`); partial predicates evaluate every element to avoid order-dependent trapping.
2. **Directed test `.fail()` semantics:**
   - `.fail()` succeeds only when the final action evaluates to `false` (disabled).
   - Prior disabled steps (`QNT513`), failing `expect(...)` (`QNT508`), disabled iterations inside `reps(...)`, runtime panics, and ambiguous nondeterministic steps inside directed tests always fail hard.
3. **Checked arithmetic & bounded containers:**
   - All integer arithmetic uses Kova checked `i64` ops (no silent wraparound).
   - All `Set`, `List`, and `Map` containers check capacity bounds on every insert/append/put and panic immediately on overflow (never silently truncate).

## Hierarchical Scheduler & PRNG

- **RNG:** Exact 64-bit counter-based Squares RNG (`key = 0xfb9e125878fa6cb3`) matching `@informalsystems/quint`'s `rng.js`.
  - *Note on counter seeds:* Because Squares advances `counter += 1` per draw, consecutive integer seeds like `0x1` and `0x2` overlap by one draw. For independent multi-seed runs, space seeds across disjoint counter regions (e.g., `0x10000000`, `0x20000000`, ...).
- **`actionAny`:** Fisher-Yates shuffle over immediate children at each `actionAny` node, preserving Quint's hierarchical branch weighting.
- **Per-lexical-`nondet` cursors:** Every lexical `nondet x = D.oneOf()` allocates its own `Pick1` (or multidimensional `PickCursor` strictly for a single `setOfMaps`). Domains with `bound < 100` retry cyclically after a `false` action body, re-drawing inner `nondet` picks on every outer retry; domains with `bound >= 100` perform a single random draw (matching Quint TS).

## Binary-Only Cryptographic Cache (`quint-kova-cache-v2`)

`quint-kova` **never caches simulation or test verdicts** — only compiled native binaries and lowering metadata.

Every cache entry under `<cache_dir>/entries/<sha256>/` (`manifest.json`, `meta.json`, `model_bin`) is keyed by:
- Exact source file + full transitive `.qnt` import closure SHA-256 (lexed with comment/string awareness and TOCTOU-verified after typecheck/flatten)
- Quint CLI version + package/typechecker/flattener JS SHA-256
- Lowering version (`0.4.1`), semantics version (`quint-kova-sem-v3`), cache schema version (`quint-kova-cache-v2`), and SHA-256 of every `.py` and `.mjs` source file in `src/quint_kova/`
- `main_module`, `invariant_name`, `observations`, `test_match`, `scheduler`, `retain_imported_runs`, and normalized container/plan bounds
- Kova compiler binary SHA-256, version string, compile profile (`default`/`release`/`sanitize`), extra compiler flags, compiler environment fingerprint (`CC`, `CFLAGS`, `LDFLAGS`, `SDKROOT`, `KOVA_*`), and host OS/architecture

Before returning a cached artifact, `cache.py` re-hashes `model_bin` and `meta.json` against `manifest.json` and raises `CacheError` fail-closed on any corruption or tamper.
