// Times the zerolang kernel (main.zero.wasm) on V8.
//
// Usage: node --no-liftoff bench_zero.mjs <module.wasm> <arena_0.bin> [iters]
//
// A wasm32-browser module may hold at most 16 MiB of linear memory, so the column
// is split across as many instances as it needs. All shards are loaded before timing
// starts; one timed pass calls the kernel once per shard and adds the partial sums.
import { closeSync, fstatSync, openSync, readFileSync, readSync } from "node:fs";

const [wasmPath, dataPath, itersArg = "7"] = process.argv.slice(2);
if (!dataPath) {
  console.error("usage: bench_zero.mjs <module.wasm> <arena_0.bin> [iters]");
  process.exit(2);
}
const iters = Number(itersArg);
const SHARD = 16 * 1024 * 1024;

const module = new WebAssembly.Module(readFileSync(wasmPath));
const fd = openSync(dataPath, "r");
const total = fstatSync(fd).size;
if (total === 0 || total % 8 !== 0) throw new Error("bad arena size");

const shards = [];
for (let pos = 0; pos < total; pos += SHARD) {
  const { exports } = new WebAssembly.Instance(module);
  const bytes = Math.min(SHARD, total - pos);
  const view = new Uint8Array(exports.memory.buffer, 0, bytes);
  for (let got = 0; got < bytes; ) {
    const n = readSync(fd, view, got, bytes - got, pos + got);
    if (n === 0) throw new Error("short read");
    got += n;
  }
  shards.push({ exports, bytes });
}
closeSync(fd);

for (const name of ["kernel_x2", "kernel_x8"]) {
  const calls = shards.map(({ exports, bytes }) => ({ fn: exports[name], bytes }));
  let sum = 0;
  let best = Infinity;
  for (let r = 0; r < iters; r++) {
    const t0 = performance.now();
    sum = 0;
    for (const { fn, bytes } of calls) sum += fn(bytes);
    best = Math.min(best, performance.now() - t0);
  }
  console.log(`${name} result=${sum.toExponential(10)} n=${total / 8} shards=${calls.length} best=${best.toFixed(3)} ms`);
}
