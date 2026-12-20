# c-vs-rul-bench

Benchmark the same `f64` columnar kernel written in C, in Rul (`.rl`) - <https://github.com/rul-lang/rul>,
and in zerolang - <https://github.com/vercel-labs/zerolang>, with identical input data and comparable timing methodology on any host.

## The kernel

All implementations compute, over a flat `f64` column of length `N`:

```text
sum += (x > 100.0) ? x * x : 0.0
```

The workload is memory-bound SIMD streaming: read 8 bytes/element, compare,
multiply, select, and reduce — the canonical shape Rul's columnar
`f64x8`/`maskx8` ISA is designed for.

## Repository layout

| File | Purpose |
|---|---|
| `main.rls` | Rul program — 7-node SSA-DAG: `ArenaInput` → `ConstF64` → `CmpGt` → `Mul` → `SelectZero` → `ReduceSum` → `AssertContract` (`f64x8`, `pol=simd`) |
| `main.c` | C program with the same math. Two builds: hand-written AVX2 (x86) / NEON (ARM) intrinsics with one or four accumulators (`x8` argument), and a `-O3 -ffast-math` auto-vectorized scalar variant (`-DRUL_BENCH_NO_INTRINSICS`) |
| `main.zero.hex` | zerolang program: hand-authored WebAssembly bytes (`wasm32-browser`, `f64x2` SIMD) with two exports, `kernel_x2` and `kernel_x8` |
| `main.zero.wasm` | The 571-byte module packed from `main.zero.hex`, committed so the `zero` CLI is optional |
| `bench_zero.mjs` | Loads the column into the module and times both exports on V8 |
| `gen_data.py` | Generates `data/arena_0.bin` — N little-endian `f64` values, deterministic, ~80% above the threshold |
| `bench.sh` | Orchestrates toolchain discovery/build, data generation, C compilation, timing, and the summary table |

## Quickstart

```bash
./bench.sh [N] [C_ITERS] [RUL_ROUNDS]
```

Defaults: `N=8388608` (64 MiB), `C_ITERS=7`, `RUL_ROUNDS=5`.

Prerequisites: `python3`, a C compiler (`cc`), and the `rul` toolchain.
`bench.sh` locates `rul` via `$RUL_BIN`, then `../rul/target/release/rul`,
then `PATH`; if none exists it runs `cargo build --release --bin rul`
inside `../rul`.

The zerolang rows also need `node` and are skipped without it. If the `zero`
CLI is found via `$ZERO_BIN` or `PATH`, `bench.sh` repacks and statically
verifies the module before timing it.

## How timing works

- C: the arena file is `fread` once, then the compute kernel runs
  `C_ITERS` times; best wall time wins (file I/O excluded).
- Rul: `rul check` verifies the program, then `rul autotune main.rls`
  sweeps `ExecPolicy` candidates (`AutoL1Tile`, `SimdStream`, `MultiCore`)
  and reports `exec_ns` for the in-process Tier-2 fused engine. The script
  takes the min `ExecNs` per policy across `RUL_ROUNDS` invocations to
  damp single-shot noise.
- Rul AOT (Linux only): on Linux, `bench.sh` additionally runs
  `rul build` and times the resulting standalone ELF64 directly.
- zerolang: `zero` has no compiler. Programs are authored as x86-64 or
  WebAssembly bytes, and its own wasm interpreter is a debugging tool, so the
  module is timed on V8 through `node --no-liftoff` (optimizing tier from the
  first call). The profile caps memory at 16 MiB, so the column is split across
  several instances (4 at the default `N`), all loaded before timing. Best of
  `C_ITERS` passes wins. `bench.sh` fails if the result differs from C's.

## Sample results

macOS (Apple Silicon), `N = 8,388,608` (64 MiB):

| Version | Best time | Throughput |
|---|---|---|
| Rul-T2, MultiCore | 1.39 ms | ~48 GB/s |
| C-intrinsics-x8 (NEON, 4 accumulators) | 1.47 ms | ~46 GB/s |
| Zero-x8 (wasm on V8, 4 accumulators) | 1.49 ms | ~45 GB/s |
| Rul-T2, AutoL1Tile | 1.79 ms | ~38 GB/s |
| Rul-T2, SimdStream | 1.81 ms | ~37 GB/s |
| C-auto-vec (`-O3 -ffast-math`) | 2.19 ms | ~31 GB/s |
| C-intrinsics (NEON, 1 accumulator) | 4.24 ms | ~16 GB/s |
| Zero-x2 (wasm on V8, 1 accumulator) | 4.25 ms | ~16 GB/s |

Measured on an Apple M1 with Node v24.22.1.

→ Rul's best time is ~1.06x faster than the best C variant, and it comes from
the `MultiCore` policy, while C and Zero use one thread. Against Rul
`SimdStream`, `C-intrinsics-x8` is ~1.2x faster.

→ The number of accumulators matters more than the language. With one, C and
Zero both take about 4.25 ms, because every add waits for the previous one.
With four, both take under 1.5 ms.

All implementations produce identical output (`6.9236808061e+11`),
cross-checked against `rul trace` / `rul run --tier0`.

## Token usage for AI coding agents

| Version | Tokens to write the kernel |
|---|---:|
| Rul, compact syntax | 107 |
| C, minimal complete program | 182 |
| Rul, explicit syntax | 224 |
| Zero, one kernel, bytes only / with comments | 597 / 1,975 |

An agent also has to load a reference for Rul (1,548 to 14,453 tokens) or Zero (3,992), so C is
cheapest for a one-off kernel. See [docs/token-usage.md](docs/token-usage.md) for the method and limits.

## Caveats

- The zerolang rows measure hand-written wasm as compiled by V8. zerolang's
  native target (Linux `x86_64` ELF64) is not benchmarked here.
- `rul build`/`rul run` emit Linux ELF64 only (no Mach-O/PE backend
  yet). On macOS the native binary cannot exec, so `bench.sh` reports
  Tier-2 engine timings via `rul autotune`. On Linux it also times the
  compiled AOT ELF.
- Rul `exec_ns` is measured per autotune round inside the Rust engine —
  it excludes verify/compile time and process startup, matching the C
  side which times only the compute loop.
- When modifying the kernel, keep the threshold (`100.0`) in sync across
  `main.rls` (`ConstF64` node), `main.c`, and `main.zero.hex` (`f64.const`,
  `44 00 00 00 00 00 00 59 40`, four times) — they are independent literals.
- `N` below the default fails at the Rul step, because `main.rls` hard-codes
  the arena length.

## Manual commands

```bash
python3 gen_data.py 8388608 # regenerate data/arena_0.bin
cc -O3 -march=native -o bench_intrinsics main.c
./bench_intrinsics data/arena_0.bin 7    # one accumulator
./bench_intrinsics data/arena_0.bin 7 x8 # four accumulators

zero pack --file main.zero.hex --out main.zero.wasm
zero verify-wasm-leaf --wasm main.zero.wasm --target wasm32-browser
node --no-liftoff bench_zero.mjs main.zero.wasm data/arena_0.bin 7

../rul/target/release/rul check main.rls
../rul/target/release/rul autotune main.rls # per-policy ExecNs
../rul/target/release/rul trace main.rls # white-box per-node trace
```
