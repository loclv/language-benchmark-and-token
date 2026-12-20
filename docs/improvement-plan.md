# Improvement plan: make the C / Rul / Zero benchmark fairer and easier to trust

Goal: each row compares like with like, and the summary says why a row wins.

## 1. Fair C baseline (do first)
- Add a four-accumulator kernel to `main.c` for NEON and AVX2, as a new `C-intrinsics-x8` row.
- Keep the current one-accumulator kernel; it is the fair match for `Zero-x2`.
- A scratch NEON version (not in the repo) took 1.47 ms, against 1.40 ms for Rul and 1.48 ms for `Zero-x8`.
- Rewrite the README's "Rul is ~1.5x faster than the best C variant", which will no longer hold.

## 2. Separate single-core from multi-core
- Label every row with its thread count. Rul's best time comes from its `MultiCore` policy; C and Zero use one thread.
- Compare single-core rows with Rul `SimdStream`, and add a threaded C row to compare with `MultiCore`.

## 3. Any N works
- `main.rls` hard-codes `len=8388608`, so a smaller N fails and a larger one may not be fully read.
- Have `bench.sh` write a temporary `.rls` with the requested length, leaving `main.rls` unchanged.
- Then sweep N from L1-sized to 64 MiB to separate compute speed from memory bandwidth.

## 4. Better statistics
- Report median and spread as well as best; Rul `MultiCore` ranged from 1.41 to 2.65 ms in one run.
- Give every version the same number of timed passes, plus untimed warm-up passes. Today it is 7 for C and 5 rounds for Rul.
- Check Rul's result automatically too; only Zero's is compared with C's today.

## 5. Linux x86-64
- Run on Linux to get the AVX2 and Rul AOT rows.
- Fix AOT timing: it is an average that includes process startup and file reading, unlike the other rows.
- Optional: write a native x86-64 Zero kernel. Zero's leaf verifier refuses SIMD, so it would run unverified.

## 6. Housekeeping
- Ignore `data/`, `bench_intrinsics` and `bench_autovec`, and stop tracking the two binaries.
- Save each run as JSON with CPU and tool versions, and generate the README table from it.

## Order and checks
- Suggested scope: 1 to 4, then 6. Leave 5 until a Linux x86-64 machine is available.
- After each step, run `bench.sh` at the default N and an odd N; all results must agree within 1e-9.

## Open questions
- Is a Linux x86-64 machine available for step 5?
- Should the headline be the single-core comparison? Recommended: yes.
