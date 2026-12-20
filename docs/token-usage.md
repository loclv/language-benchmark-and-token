# Token usage for AI coding agents

How many tokens an agent writes, and has to read first, to produce the benchmark kernel
(`sum += (x > 100.0) ? x * x : 0.0`) in C, Rul and zerolang. Measured 2026-12-21.

## Writing the kernel

| Version | Bytes | Tokens |
|---|---:|---:|
| Rul, compact syntax | 208 | 107 |
| C, minimal complete program | 487 | 182 |
| Rul, explicit syntax (as in `main.rls`) | 501 | 224 |
| C, NEON function, 1 accumulator | 592 | 237 |
| C, NEON function, 4 accumulators | 700 | 278 |
| Zero, `kernel_x2` only, bytes only | 834 | 597 |
| Zero, `kernel_x2` only, with comments (as in `main.zero.hex`) | 7,435 | 1,975 |

- Compact Rul is about 40% smaller than plain C. It packs to the same 192-byte binary as the
  explicit version.
- Zero takes 3 to 11 times as many tokens as the minimal C program: hex bytes tokenize badly
  and need comments to stay readable.
- The C program and the Rul program are complete. The NEON rows are one function each, and the
  Zero rows are a module that still needs a host such as `bench_zero.mjs`.

## Learning the language first

An agent usually knows C already. For Rul and Zero it will probably need a reference in context:

| Reference | Tokens |
|---|---:|
| C | about 0 (assumed) |
| Rul skill file (`.agents/skills/rul/SKILL.md`) | 1,548 |
| Zero `docs/wasm-contract.md` | 3,992 |
| Rul ISA card (`docs/rul_isa_card_v1.md`) | 14,453 |

For a one-off kernel, C is the cheapest overall. Compact Rul saves 75 tokens per kernel, so it
takes about 21 kernels of this size to pay back the skill file, or about 193 for the full ISA
card. Zero never catches up on tokens.

## Method and limits

- Counted with `gpt-tokenizer`, encoding `o200k_base`; `cl100k_base` was within about 3%.
  Claude and other models use different tokenizers, so trust the ratios more than the exact
  numbers.
- Rul sources and references come from rul `1.3.1` plus later fixes (commit `bd5af99`), where
  the source extension is `.rul`. Comment lines were removed from the Rul sources before counting.
- Zero references come from the zerolang default branch on the measurement date.
- This is a static count for one small kernel. It leaves out reasoning, failed attempts, and
  compiler or verifier output, which can outweigh the source. Measuring those needs real agent
  runs on each language.

## Sources counted

Rul, compact syntax:

```text
cap 0x0
arena 0 len=8388608
$0 = ArenaInput f64x8 0
$1 = ConstF64 100.0
$2 = CmpGt maskx8 $0 $1
$3 = Mul f64x8 $0 $0
$4 = SelectZero f64x8 $2 $3
$5 = ReduceSum f64x1 $4
$6 = AssertContract f64x1 $5
output $6
```

C, minimal complete program:

```c
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    FILE *f = argc > 1 ? fopen(argv[1], "rb") : NULL;
    if (!f) return 1;
    fseek(f, 0, SEEK_END);
    size_t n = (size_t)ftell(f) / sizeof(double);
    rewind(f);
    double *x = malloc(n * sizeof *x);
    if (!x || fread(x, sizeof *x, n, f) != n) return 1;
    double sum = 0.0;
    for (size_t i = 0; i < n; i++)
        sum += x[i] > 100.0 ? x[i] * x[i] : 0.0;
    printf("%.10e\n", sum);
    return 0;
}
```
