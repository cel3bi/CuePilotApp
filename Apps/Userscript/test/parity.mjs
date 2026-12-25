// node test/parity.mjs MODEL_DIR CHECK_DIR: browser runtime vs the trained network
import fs from "node:fs";
const [dir, chk] = process.argv.slice(2), src = fs.readFileSync(new URL("../src/boardnet.js", import.meta.url), "utf8");
const { Net } = new Function(src + "\nreturn { Net, BoardNet };")();
const net = new Net(JSON.parse(fs.readFileSync(dir + "/boardnet.json")), fs.readFileSync(dir + "/boardnet.bin"), new WebAssembly.Module(fs.readFileSync(new URL("../src/kernel.wasm", import.meta.url))));
for (const m of ["find", "read"]) {
  const f32 = (p) => { const b = fs.readFileSync(p); return new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length)); };
  const x = f32(`${chk}/${m}.x`), y = f32(`${chk}/${m}.y`), C = net.meta[m].out;
  net.input(m).set(x);
  let o, t = performance.now(); const N = 12;
  for (let i = 0; i < N; i++) { net.input(m).set(x); o = net.run(m); }
  t = (performance.now() - t) / N;
  let d = 0, mx = 0;
  for (let c = 0; c < C; c++) for (let i = 0; i < o.H; i++) for (let j = 0; j < o.W; j++) { const a = y[(c * o.H + i) * o.W + j]; d = Math.max(d, Math.abs(a - o.at(c, i, j))); mx = Math.max(mx, Math.abs(a)); }
  console.log(m, "max diff", d.toFixed(5), "of", mx.toFixed(2), " ", t.toFixed(0), "ms");
  if (d > 0.02 * Math.max(1, mx)) process.exitCode = 1;
}
