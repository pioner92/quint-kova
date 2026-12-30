# Supported Quint Subset

`quint-kova` follows a strict fail-closed contract: anything outside the verified subset raises `Unsupported` during lowering (before backend selection) and is never silently miscompiled.

## Supported Features

| Category | Supported Constructs | Notes |
|---|---|---|
| **Scalars** | `int` (checked signed `i64`; automatic or explicit `--int-width=128` signed `Qint128`), `bool`, `str` | Checked signed truncation-toward-zero `/` and `%` (`MIN % -1 == 0`, traps on `/ 0` and `MIN / -1`). Models with literals within `i64` stay zero-overhead `i64`; literals outside `i64` (up to `i128`) auto-upgrade to `Qint128`. |
| **Compounds** | Closed `Record` (construction, field access, `{ ...r, f: v }`), `Tuple` (`(a, b, ...)`, `._1`, unit `()`), `Sum` types (`variant`, `matchVariant`, wildcard `_`) | Arbitrary nesting; exact arm order and scrutinee error preservation on `matchVariant`. |
| **Sets** | `Set(...)`, `a.to(b)`, `union`, `exclude`, `intersect`, `subseteq`, `contains`/`in`, `size`, `isFinite`, `filter`, `map`, `flatMap`, `flatten`, `forall`, `exists`, `getOnlyElement`, `tuples`, `powerset` | Bounded checked capacity (overflow panics). Materialized `powerset` up to cardinality 5; lazy `powerset` and `powerset().exclude(Set(Set()))` in `oneOf`. |
| **Lists** | `[...]`, `range`, `append`, `concat`, `length`, `indices`, `nth`, `head`, `tail`, `slice`, `replaceAt`, `select`, `listMap`, `foldl` | Bounded checked capacity; out-of-bounds / empty `head`/`tail` trap cleanly. |
| **Maps** | `Map(...)`, `keys`, `get`, `put`, `set`, `setBy`, `mapBy`, `setOfMaps` | Arbitrary nested key/value types; missing key traps cleanly; lazy `setOfMaps` in `oneOf` (including `Set().setOfMaps(S) == {Map()}`). |
| **Definitions** | `val`, `pure val`, `def`, `pure def` (incl. polymorphic defs, nested higher-order calls, and higher-order action lambdas), `action`, `run`, `const` (via module instantiation) | Pure helpers extracted into compact Kova functions with strict eager args and lazy local `let val`; non-recursive nested calls to higher-order operators supported within a strict depth bound (`<= 32`). |
| **Folds** | `List.foldl`; `Set.fold` (strict order-independent proof or `--set-fold-order=canonical`) | `--set-fold-order=strict` verifies order-independent monoid updates (incl. injective `List.replaceAt`, filtered `max`/`min`, injective/AC map updates, and runtime-checked singletons) for exact ITF replay parity. `--set-fold-order=canonical` (default for `sim`) iterates canonically sorted sets for valid Quint simulation. |
| **Actions & Tests** | `init`, `step`, `all` (incl. partial assignments before guards/`nondet` with exact trap ordering), `any`, `if/else`, `nondet x = S.oneOf()`, `assert`, `x' = e`, `then`, `expect`, `fail()`, `reps(n, i => act)`, non-initial `init` in `run` tests | Multi-invariant (`auto`, single, comma-separated), observations (`--observation`), configurable `--test-match`, sim-only lowering (`--sim-only` / `include_tests=False`). |
| **Modules** | `import`, `export`, `instance`, parameterized modules, relative `../` imports | Flattened through official `@informalsystems/quint`. |

## Explicitly Unsupported (Fail-Closed Pre-Selection)

- Arbitrary-precision `BigInt` literals or computations outside signed `i128` (or outside `i64` when `--int-width=64`).
- Order-dependent `Set.fold` in `--set-fold-order=strict` mode, and `chooseSome` (`QNT501` in Quint 0.35 TS).
- Recursive `def` definitions (direct, mutual, or closure-captured).
- Temporal logic / model-checking operators (`always`, `eventually`, `next`, `weakFair`, `strongFair`, `enabled`).
- Ambiguous nondeterministic picks inside directed `run` tests.
- Dynamic `nondet` with unsupported non-finite/unbounded domains.
