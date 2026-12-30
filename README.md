# quint-kova

Run bounded [Quint](https://github.com/informalsystems/quint) simulations as native executables. Keep the model, invariants and named tests in the same `.qnt` file; no hand-written Kova translation is needed.

The official Quint frontend typechecks and flattens the model. `quint-kova` then translates the supported subset to [Kova](https://github.com/kovalang-org/kova) and emits a native executable. Kova targets ARM64 and x86-64 directly, without translating through C/C++ or using Clang/LLVM for code generation. This is an independent tool, not an official Quint backend.

[Quick start](#quick-start) · [Benchmarks](#benchmarks) · [Supported subset](docs/supported-subset.md) · [How it works](docs/architecture.md)

## Quick start

Start with Python 3.11+, Node.js 20+ and the public [Kova 0.3.1 release](https://github.com/kovalang-org/kova/releases/tag/v0.3.1), with `kova` on your `PATH`. The commands below use the upstream compiler on macOS; other Kova versions are not covered by the benchmark.

```sh
git clone https://github.com/pioner92/quint-kova.git
cd quint-kova
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e .
npm install --no-save --package-lock=false @informalsystems/quint@0.35.0
export QUINT_BIN="$PWD/node_modules/.bin/quint"
export KOVA_BIN="$(command -v kova)"
```

Try the [counter model](tests/fixtures/counter_record.qnt). Its counter can only increment while active and below the limit, making it a small example with a meaningful invariant.

```sh
model=tests/fixtures/counter_record.qnt
quint-kova sim "$model" --invariant=inv_all --max-samples=2000 --max-steps=30 --seed=0x4567
quint-kova tests "$model"
```

`sim` reports the number of traces and steps; `tests` runs the model's named scenarios. The first simulation builds an executable. Repeating it can reuse the binary, **never the verdict**: the simulation still runs. For a toolchain installed elsewhere, set `QUINT_BIN` or `KOVA_BIN` to an executable path.

## Benchmarks

On five [public models](tests/fixtures), the official Quint commands took **15.44 s** with TypeScript and **4.74 s** with Rust. Running the prepared Kova executables took **0.57 s** in total. Including the reported first build and simulation for each model, Kova took **2.55 s**.

| Model | Trace budget | Quint TS | Quint Rust¹ | Kova: build + run | Kova: already built² |
| --- | ---: | ---: | ---: | ---: | ---: |
| `counter_record` | 10,000 | 3,423 ms | 1,155 ms | 387 ms | 19.0 ms |
| `sum_variants` | 10,000 | 4,489 ms | 1,182 ms | 440 ms | 57.2 ms |
| `multi_mod_app` | 5,000 | 1,519 ms | 645 ms | 439 ms | 46.7 ms |
| `powerset_maps` | 5,000 | 2,169 ms | 630 ms | 469 ms | 97.5 ms |
| `bounded_collections` | 5,000 | 3,835 ms | 1,130 ms | 818 ms | 354.2 ms |
| **Total** | **35,000** | **15.44 s** | **4.74 s** | **2.55 s** | **0.57 s** |

¹ Apple silicon, Quint 0.35.0, single-threaded Rust evaluator, invariant `inv_all`, seed `0x4567`, at most 30 steps per trace. The native timings in this table used **Kova Next**. The public upstream compiler used in the quick start was tested separately; these are not its timings.

² Median of three prepared runs per model. The resulting **26.9× vs TypeScript** and **8.3× vs Rust** compare the sum of prepared-native times against the official CLI times. They do **not** measure the speedup of invoking a fresh `quint-kova sim` command with a warm cache. The [method and runner](benchmarks/README.md) separate those cases and include the reported memory and build figures.

## Check a model against Quint

```sh
quint-kova check-support "$model"
quint-kova shadow "$model" --oracle=rust --replay-traces=4
```

`check-support` explains whether a model can use the native backend. `shadow` runs an official Quint evaluator as a reference, compares named-test and simulation verdicts, and replays its ITF traces against the compiled model. Unsupported models can use the reference evaluator in shadow mode. A type error, a native failure after selection, or a mismatch is reported as a failure, not retried as a success.

For direct use, `quint-kova compile "$model"` prints JSON containing the path to the executable. For a targeted check, `quint-kova red-check` mutates a model and checks whether the invariant catches the change. See `quint-kova --help` for options.

## Where it fits

Use it for bounded simulation, finding observation witnesses, running named scenarios and replaying concrete traces. It does **not** prove that an invariant holds for every possible execution, and it does not replace a symbolic checker such as Apalache.

- **Data:** Records, tuples, variants, finite sets, lists and maps are supported. Native integers use checked signed 64-bit values by default, automatically upgrading to checked signed 128-bit values (`Qint128`) when literals exceed `i64` (or via `--int-width=128`), and collections have explicit bounds.
- **Language:** Recursive definitions and temporal properties are outside the native subset. Order-dependent `Set.fold` is rejected in `--set-fold-order=strict` mode (for exact ITF trace replay parity) and lowered over canonically sorted sets in `--set-fold-order=canonical` mode (default for `sim`).
- **Replay vs. sampling:** A concrete Quint trace can be checked step by step. A shared random seed alone does not guarantee identical paths across backends: set iteration order can differ.

See the [supported constructs and bounds](docs/supported-subset.md) and [scheduler and cache semantics](docs/semantics-and-caching.md).

## Development

From the checkout with the toolchain configured:

```sh
python -B -W error::ResourceWarning -m unittest discover -s tests -v
```

[MIT license](LICENSE).
