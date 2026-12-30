# Benchmark: bounded simulation

How long does it take to get an invariant verdict on an existing Quint model? The runner compares the official TypeScript and Rust evaluators with Kova and separates command startup and compilation from execution of a prebuilt model. No application-private fixtures or manually translated models are needed.

## Published results

The [main table](../README.md#benchmarks) is a maintainer-reported run on Darwin arm64. The native toolchain was Kova Next, identifying itself as `kova 0.3.1 (commit cf2205dfa6ee)`. The upstream release identifies itself the same way, so this version string alone does not distinguish the two. The original per-run logs and compiler binary hash are not part of the report. The runner below records the actual compiler hash for new runs.

A native cache miss included the Quint frontend, lowering, Kova checking and release compilation, then simulation. The reported cache-miss totals are not separate measurements of shell startup. Prepared times were medians of three runs after a binary cache hit. The Rust baseline used the **official Quint Rust evaluator**. It did not translate each model to Rust and compile it with `rustc`.

| Fixture | Quint TS RSS | Quint Rust RSS | Prepared Kova RSS | Compiler stage | Compiler RSS | Native executable |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `counter_record` | 266.9 MiB | 120.7 MiB | 1.66 MiB | 42.7 ms | 28.4 MiB | 198.0 KiB |
| `sum_variants` | 217.9 MiB | 118.7 MiB | 1.66 MiB | 45.2 ms | 28.9 MiB | 198.0 KiB |
| `multi_mod_app` | 215.8 MiB | 118.5 MiB | 1.67 MiB | 41.9 ms | 28.8 MiB | 214.2 KiB |
| `powerset_maps` | 237.7 MiB | 119.6 MiB | 1.66 MiB | 46.4 ms | 29.3 MiB | 214.2 KiB |
| `bounded_collections` | 282.6 MiB | 118.4 MiB | 1.83 MiB | 56.7 ms | 30.0 MiB | 230.3 KiB |

RSS is the reported peak resident memory, not total memory for every process in a workflow. In particular, the prepared Kova figures exclude the Python wrapper, Quint frontend and compiler. The frontend took 311–390 ms per model; it is separate from the 42–57 ms Kova compiler stage. In this version the CLI's `compile_ms` includes both `kova check` and `kova build`, so do not add `format_ms` to it (`format_ms` is the check time). Executable sizes are files on disk, not a complete toolchain installation.

## Reproduce

From the repository root, follow the [quick start](../README.md#quick-start), then run:

```sh
python benchmarks/run.py --rounds 3 --output results.json
```

To time a second compiler without rerunning the official evaluators, set `KOVA_BIN` to its absolute path and add `--kova-only`. To pin an exact compiler binary, pass its SHA-256 with `--expect-kova-sha256`.

All dependencies, including Quint's Rust evaluator, must be available. The runner does an untimed Rust preflight, which may download that evaluator on first use. Stop other CPU-intensive jobs before timing. Use `--smoke --rounds 1` for one ten-trace wiring check, not a performance result.

## Workload

| Model | What it exercises | Trace budget |
| --- | --- | ---: |
| [counter_record](../tests/fixtures/counter_record.qnt) | Record updates and guarded actions | 10,000 |
| [sum_variants](../tests/fixtures/sum_variants.qnt) | Variant construction and matching | 10,000 |
| [multi_mod_app](../tests/fixtures/multi_mod_app.qnt) | An instance of an imported, parameterized module | 5,000 |
| [powerset_maps](../tests/fixtures/powerset_maps.qnt) | Choices over subsets and maps | 5,000 |
| [bounded_collections](../tests/fixtures/bounded_collections.qnt) | Set, list and map updates | 5,000 |

Every mode uses the same public source, invariant (`inv_all`), seed (`0x4567`), trace budget and 30-step limit. The limit is a maximum, not a required trace length. Matching budgets and passing verdicts do not imply identical random paths; set traversal order can vary between evaluators. Use `quint-kova shadow` for concrete trace replay.

## What is timed?

Measurements use monotonic wall time from process launch through exit, not the engine's self-reported time.

| Mode | Work in the timed interval |
| --- | --- |
| TypeScript CLI | Start the official `quint run --backend=typescript` process and run the simulation. |
| Rust CLI | Start the official `quint run --backend=rust --n-threads=1` process and run the simulation. |
| Kova, empty cache | Run `quint-kova sim` from source with a new **quint-kova artifact cache**: load the toolchain, process the model, compile the executable and simulate. The OS file cache is not flushed. |
| Kova, cached CLI | Run the same command with a populated, integrity-checked cache. It still starts Python, identifies the toolchain and runs a fresh simulation. |
| Kova, executable only | Start the previously built release executable directly. No Python or Quint frontend startup and no compilation. This is **not** a cached CLI timing. |

For a one-off check, compare the two official commands with the empty-cache Kova command. For repeat runs through the public runner, use the cached CLI time. The executable-only measurement answers what a caller can expect when it already holds the compiled artifact. No published mode times the Rust or JavaScript engine in isolation.

Each round rotates the order of the five modes; runs are sequential. The runner rejects failures, missing success verdicts and native trace counts that do not match the budget. It also checks that the cold, cached and direct native modes produce the same digest. The JSON includes every wall time, per-model medians, sums of those medians, fixture and tool identifiers, and release executable sizes. Totals are not pooled medians or averages of per-model speedups. The new runner does not sample RSS: the official CLI and a prebuilt binary have different process boundaries.
