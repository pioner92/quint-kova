# Supported Quint Subset

`quint-kova` follows a strict fail-closed contract: anything outside the verified subset raises `Unsupported` during lowering (before backend selection) and is never silently miscompiled.

## Supported Features

| Category | Supported Constructs | Notes |
|---|---|---|
| **Scalars** | `int` (checked signed `i64`), `bool`, `str` | Checked signed truncation-toward-zero `/` and `%` (`I64_MIN % -1 == 0`, traps on `/ 0` and `I64_MIN / -1`). |
| **Compounds** | Closed `Record` (construction, field access, `{ ...r, f: v }`), `Tuple` (`(a, b, ...)`, `._1`, unit `()`), `Sum` types (`variant`, `matchVariant`, wildcard `_`) | Arbitrary nesting; exact arm order and scrutinee error preservation on `matchVariant`. |
| **Sets** | `Set(...)`, `a.to(b)`, `union`, `exclude`, `intersect`, `subseteq`, `contains`/`in`, `size`, `isFinite`, `filter`, `map`, `flatMap`, `flatten`, `forall`, `exists`, `getOnlyElement`, `tuples`, `powerset` | Bounded checked capacity (overflow panics). Materialized `powerset` up to cardinality 5; lazy `powerset` and `powerset().exclude(Set(Set()))` in `oneOf`. |
| **Lists** | `[...]`, `range`, `append`, `concat`, `length`, `indices`, `nth`, `head`, `tail`, `slice`, `replaceAt`, `select`, `listMap`, `foldl` | Bounded checked capacity; out-of-bounds / empty `head`/`tail` trap cleanly. |
| **Maps** | `Map(...)`, `keys`, `get`, `put`, `set`, `setBy`, `mapBy`, `setOfMaps` | Arbitrary nested key/value types; missing key traps cleanly; lazy `setOfMaps` in `oneOf` (including `Set().setOfMaps(S) == {Map()}`). |
| **Definitions** | `val`, `pure val`, `def`, `pure def` (incl. polymorphic defs & higher-order closures), `action`, `run`, `const` (via module instantiation) | Pure helpers extracted into compact Kova functions with strict eager args and lazy local `let val`. |
| **Folds** | `List.foldl`; `Set.fold` for provably order-independent monoid updates (`+`, `-`, `*`, `and`, `or`, `max`, `min`, sentinel `min`/`max`, `union`, `exclude`, `intersect`, constant/injective/AC map updates) and runtime-checked singletons | Order-dependent `Set.fold` (e.g., into `List`, mixed non-commuting `ite` operators, colliding map puts) rejected fail-closed. |
| **Actions & Tests** | `init`, `step`, `all`, `any`, `if/else`, `nondet x = S.oneOf()`, `assert`, `x' = e`, `then`, `expect`, `fail()`, `reps(n, i => act)` | Multi-invariant (`auto`, single, comma-separated), observations (`--observation`), configurable `--test-match`. |
| **Modules** | `import`, `export`, `instance`, parameterized modules, relative `../` imports | Flattened through official `@informalsystems/quint`. |

## Explicitly Unsupported (Fail-Closed Pre-Selection)

- Arbitrary-precision `BigInt` literals or computations outside signed `i64`.
- Order-dependent `Set.fold` and `chooseSome` (Quint `Set` iteration order is unspecified; `chooseSome` is `QNT501` in Quint 0.35 TS).
- Recursive `def` definitions.
- Temporal logic / model-checking operators (`always`, `eventually`, `next`, `weakFair`, `strongFair`, `enabled`).
- Ambiguous nondeterministic picks inside directed `run` tests, or `init` invoked mid-test.
- Partial state assignments preceding a failing guard inside `actionAll`.
- Dynamic `nondet` with unsupported non-finite/unbounded domains.
