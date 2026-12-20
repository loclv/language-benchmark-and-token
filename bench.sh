#!/usr/bin/env bash
# Benchmark: identical f64 columnar kernel in C (AVX2/scalar, -O3 -march=native)
# vs Rul (.rls -> Tier-2 fused SIMD engine via `rul autotune`)
# vs zerolang (hand-authored wasm f64x2 bytes, timed on V8 through node).
#
# Kernel: sum += (x > 100.0) ? x*x : 0.0   over data/arena_0.bin
#
# Usage: ./bench.sh [N] [C_ITERS] [RUL_ROUNDS]
#   N           column length (default 8388608 = 64 MiB)
#   C_ITERS     timed repetitions for the C binary (default 7, best-of)
#   RUL_ROUNDS  `rul autotune` invocations; min ExecNs per policy wins (default 5)
#
# zerolang needs `node`; it is skipped if node is missing. If the `zero` CLI is found
# ($ZERO_BIN or PATH) the module is repacked from main.zero.hex and statically
# verified first; otherwise the committed main.zero.wasm is used as is.
#
# NOTE: `rul build`/`rul run` emit Linux ELF64 binaries. On Linux the script also
# times the native AOT ELF; on macOS it falls back to the in-process Tier-2
# engine timings reported by `rul autotune`.
set -euo pipefail
cd "$(dirname "$0")"

N="${1:-8388608}"
C_ITERS="${2:-7}"
RUL_ROUNDS="${3:-5}"

# --- locate / build the rul toolchain -------------------------------------
if [ -n "${RUL_BIN:-}" ]; then
  RUL="$RUL_BIN"
elif [ -x "../rul/target/release/rul" ]; then
  RUL="../rul/target/release/rul"
elif command -v rul >/dev/null 2>&1; then
  RUL="$(command -v rul)"
else
  echo "rul binary not found; building ../rul (cargo build --release --bin rul)" >&2
  (cd ../rul && cargo build --release --bin rul)
  RUL="../rul/target/release/rul"
fi
echo "rul: $RUL ($("$RUL" version 2>/dev/null | head -1 || echo '?'))"

# --- data ------------------------------------------------------------------
python3 gen_data.py "$N"
DATA=data/arena_0.bin
BYTES=$(stat -f%z "$DATA" 2>/dev/null || stat -c%s "$DATA")

# compare numerically with a tolerance: the lane count changes f64 rounding order
same_result() {
  awk -v a="$1" -v b="$2" 'BEGIN{d=a-b; if(d<0)d=-d; m=a<0?-a:a; exit !(d<=m*1e-9)}'
}

# --- C build & timed run ----------------------------------------------------
CC="${CC:-cc}"
run_c() { # name, extra flags
  local name="$1"; shift
  "$CC" -O3 -march=native "$@" -o "bench_$name" main.c
  local out best ms
  out=$("./bench_$name" "$DATA" "$C_ITERS")
  best=$(echo "$out" | sed -n 's/.*best=\([0-9.]*\) ms/\1/p')
  echo "C-$name : $out"
  BEST_C_MS="$best"
}

run_c intrinsics
C_MS="$BEST_C_MS"
C_RES=$(./bench_intrinsics "$DATA" 1 | sed -n 's/result=\([^ ]*\).*/\1/p')

# same binary, four accumulators instead of one
OUT=$(./bench_intrinsics "$DATA" "$C_ITERS" x8)
echo "C-intrinsics-x8 : $OUT"
C_X8_MS=$(echo "$OUT" | sed -n 's/.*best=\([0-9.]*\) ms/\1/p')
C_X8_RES=$(echo "$OUT" | sed -n 's/result=\([^ ]*\).*/\1/p')
same_result "$C_RES" "$C_X8_RES" \
  || { echo "C x8 result $C_X8_RES does not match C result $C_RES" >&2; exit 1; }

run_c autovec -DRUL_BENCH_NO_INTRINSICS -ffast-math
C_AUTO_MS="$BEST_C_MS"

# --- Rul: verify + autotune (Tier-2 engine) ---------------------------------
"$RUL" check main.rls >/dev/null
BEST_T2_MS=""
BEST_POLICY=""
declare -A MIN_NS=()
for round in $(seq 1 "$RUL_ROUNDS"); do
  OUT=$("$RUL" autotune main.rls)
  echo "$OUT" | sed 's/^/rul   : /' | tail -n +2
  # parse "  - Policy=X | ExecNs=N | ..." lines
  while IFS= read -r line; do
    pol=$(echo "$line" | sed -n 's/.*Policy=\([A-Za-z0-9]*\).*/\1/p')
    ns=$(echo "$line"  | sed -n 's/.*ExecNs=\([0-9]*\).*/\1/p')
    [ -z "$pol" ] || [ -z "$ns" ] && continue
    prev=${MIN_NS[$pol]:-} 
    if [ -z "$prev" ] || [ "$ns" -lt "$prev" ]; then MIN_NS[$pol]=$ns; fi
  done <<< "$(echo "$OUT" | grep 'Policy=')"
done

for pol in "${!MIN_NS[@]}"; do
  ms=$(awk -v ns="${MIN_NS[$pol]}" 'BEGIN{printf "%.3f", ns/1e6}')
  echo "rul-$pol(min of $RUL_ROUNDS): ${ms} ms"
  # pick fastest policy for headline comparison
  if [ -z "$BEST_T2_MS" ] || awk -v a="$ms" -v b="$BEST_T2_MS" 'BEGIN{exit !(a<b)}'; then
    BEST_T2_MS="$ms"; BEST_POLICY="$pol"
  fi
done

# --- Rul AOT native ELF (Linux only) ----------------------------------------
RUL_AOT_MS=""
if [ "$(uname -s)" = "Linux" ]; then
  "$RUL" build main.rls >/dev/null
  ELF=build/main
  # probe: ELF takes the arena file path as argv[1], prints 8-byte f64 on stdout
  if "$ELF" "$DATA" >/dev/null 2>&1; then
    t0=$(python3 -c 'import time;print(time.perf_counter())')
    for _ in $(seq 1 "$C_ITERS"); do "$ELF" "$DATA" >/dev/null; done
    t1=$(python3 -c 'import time;print(time.perf_counter())')
    RUL_AOT_MS=$(awk -v d="$t0" -v e="$t1" -v i="$C_ITERS" 'BEGIN{printf "%.3f",(e-d)/i*1e3}')
    echo "rul-AOT-ELF(min-avg of $C_ITERS): ${RUL_AOT_MS} ms"
  fi
else
  echo "rul-AOT-ELF: skipped (AOT emits Linux ELF64; $(uname -s) cannot exec it)"
fi

# --- zerolang: pack + verify (optional), timed on V8 ------------------------
ZERO_X2_MS=""
ZERO_X8_MS=""
if command -v node >/dev/null 2>&1; then
  ZERO="${ZERO_BIN:-$(command -v zero || true)}"
  if [ -n "$ZERO" ]; then
    "$ZERO" pack --file main.zero.hex --out main.zero.wasm >/dev/null
    "$ZERO" verify-wasm-leaf --wasm main.zero.wasm --target wasm32-browser >/dev/null
    echo "zero  : $ZERO ($("$ZERO" --version)), module packed and verified"
  else
    echo "zero  : CLI not found; using committed main.zero.wasm without re-verifying"
  fi
  # --no-liftoff: compile with the optimizing tier up front, so no pass runs baseline code
  ZERO_OUT=$(node --no-liftoff bench_zero.mjs main.zero.wasm "$DATA" "$C_ITERS")
  echo "$ZERO_OUT" | sed 's/^/zero  : /'
  ZERO_X2_MS=$(echo "$ZERO_OUT" | sed -n 's/^kernel_x2 .*best=\([0-9.]*\) ms/\1/p')
  ZERO_X8_MS=$(echo "$ZERO_OUT" | sed -n 's/^kernel_x8 .*best=\([0-9.]*\) ms/\1/p')
  ZERO_RES=$(echo "$ZERO_OUT" | sed -n 's/^kernel_x8 result=\([^ ]*\).*/\1/p')
  same_result "$C_RES" "$ZERO_RES" \
    || { echo "zero result $ZERO_RES does not match C result $C_RES" >&2; exit 1; }
else
  echo "zero  : skipped (node not found)"
fi

# --- summary -----------------------------------------------------------------
echo "---------------------------------------------------------------"
echo "kernel: sum((x>100) ? x*x : 0), n=$N ($BYTES bytes)"
echo "C-intrinsics  best: ${C_MS} ms   (1 accumulator, result=$C_RES)"
echo "C-intrin-x8   best: ${C_X8_MS} ms   (4 accumulators)"
echo "C-auto-vec    best: ${C_AUTO_MS} ms   (-O3 -ffast-math, no intrinsics)"
echo "Rul-T2        best: ${BEST_T2_MS} ms   (policy=$BEST_POLICY, in-process engine)"
[ -n "$ZERO_X8_MS" ] && echo "Zero-x2       best: ${ZERO_X2_MS} ms   (wasm f64x2, 1 accumulator, V8)"
[ -n "$ZERO_X8_MS" ] && echo "Zero-x8       best: ${ZERO_X8_MS} ms   (wasm f64x2, 4 accumulators, V8)"
[ -n "$RUL_AOT_MS" ] && echo "Rul-AOT       avg : ${RUL_AOT_MS} ms   (native ELF64)"
if [ -n "$RUL_AOT_MS" ]; then
  awk -v c="$C_X8_MS" -v r="$RUL_AOT_MS" 'BEGIN{printf "speedup  C-intrin-x8/Rul-AOT  = %.2f x\n", c/r}'
else
  awk -v c="$C_X8_MS" -v r="$BEST_T2_MS" 'BEGIN{printf "speedup  C-intrin-x8/Rul-T2   = %.2f x\n", c/r}'
fi
if [ -n "$ZERO_X8_MS" ]; then
  awk -v c="$C_MS" -v z="$ZERO_X2_MS" 'BEGIN{printf "speedup  C-intrinsics/Zero-x2  = %.2f x\n", c/z}'
  awk -v c="$C_X8_MS" -v z="$ZERO_X8_MS" 'BEGIN{printf "speedup  C-intrin-x8/Zero-x8  = %.2f x\n", c/z}'
fi
