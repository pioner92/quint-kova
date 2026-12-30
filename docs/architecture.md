# Architecture

`quint-kova` is organized as a single pipeline with strictly separated frontend, IR, codegen, caching, and verification layers under `src/quint_kova/`.

## Pipeline Stages

1. **Official Quint Frontend (`cache.py`, `flatten_quint.mjs`)**
   - Single-module specifications without `import`/`export`/`instance` directives run `quint typecheck --out <ast.json>`.
   - Multi-module, parameterized, or multi-invariant/observation specifications invoke `flatten_quint.mjs`, which drives `@informalsystems/quint`'s official `load -> parse -> typecheck -> compile(flatten=true)` pipeline directly and emits BigInt-safe JSON.
   - Optional `--retain-imported-runs` aliases exported/directly imported `run` definitions in an ephemeral staged copy (preserving `../` relative import depth without ever mutating source files).

2. **Contextual Empty-Collection Specialization (`specialize.py`)**
   - Resolves unconstrained inference type variables on empty collection literals inside closed records or sums against unique declared concrete schemas.
   - Protects all polymorphic `oper`/`def` scheme variables (`typeVariables`) and scopes substitutions per declaration so unrelated polymorphic helpers are never altered.

3. **Recursive Type System (`types.py`)**
   - Represents arbitrary-depth `ScalarT` (`int`, `bool`, `str`), `RecT`, `TupT` (including 0-leaf unit `()`), `SumT`, `SetT`, `ListT`, and `MapT`.
   - `TypeRegistry` registers concrete container and compound layouts in bottom-up topological order using stack-safe adaptive checked capacities (`max_container_bytes`, overflow traps fail-closed with `panic`).
   - All generated struct fields use `c0, c1, ...` to avoid collisions with Kova primitive keywords (`f32`, `f64`, etc.).

4. **Unified Lowering (`lower.py`)**
   - Lowers pure expressions with strict eager argument evaluation for extracted helpers (`helper_<hid>`), lazy `compound_ite`, sound call-by-name `let val` (hoisted to `let_val`/`compound_let` only when `_ast_definitely_evaluates` holds), and full 0-leaf unit side-effect preservation (`TupVal.effects`).
   - Extracts `List.foldl` and verified `Set.fold` into `eval_fold_<fid>` functions. `Set.fold` enforces a strict monoid-tagged order-independence verifier (`check_ac_expr` + `merge_tags` on `ite`), runtime sentinel checks (`set_fold_sentinel`), or runtime singleton guards (`set_fold_single` / `set_fold_singleton_acc`), rejecting order-dependent folds fail-closed.
   - Lowers `init` and `step` into a hierarchical `ActionTree` preserving exact `actionAny` nesting, `guard`/`assert` prefixes, lazy `ite` branches, and per-lexical-`nondet` `pick` nodes (`set`, `powerset`, `setOfMaps`).

5. **Kova Code Generation (`emit.py`, `scheduler.py`)**
   - Emits zero-warning standalone Kova source (`kova.toml` + `src/main.kova`) with demand-driven helper/fold/container pruning.
   - Uses in-place mutation helpers (`->insert_mut`, `->append_mut`, `->put_row_mut`) on freshly allocated local containers and zero-copy `_pack_compound` pass-through.
   - Embeds `scheduler.py` primitives: 64-bit wrapping Squares RNG (`key = 0xfb9e125878fa6cb3`), Fisher-Yates `actionAny` traversal, `Pick1` / `PickCursor`, exhaustive ITF replay matching (`matches_init`, `matches_step` with per-leaf pick projection), deadlock probing (`has_enabled_step`), and directed `run` tests (`dir_*` with QNT513/QNT508 and ambiguity checks).

6. **Atomic Binary Cache & Runner (`cache.py`, `runner.py`, `itf.py`)**
   - Compiles generated Kova packages via `kova build` (`default`, `release`, or `sanitize` ASan/UBSan) and publishes binaries atomically into `<cache_dir>/entries/<sha256>/` under per-key `flock`.
   - `runner.py` orchestrates `check-support`, `compile`, `sim`, `tests`, `shadow` (differential ITF replay + oracle verdict comparison), and `red-check` mutation checks.
