// Runs the browser engine on frames piped in by Apps/Windows/bench/userscript.py.
// stdin: 8 bytes (width, height, little-endian) + RGBA; stdout: one JSON line per frame.
import fs from "node:fs";
const at = (p) => new URL(p, import.meta.url), dir = process.env.CUEPILOT_MODEL ? process.env.CUEPILOT_MODEL.replaceAll("\\", "/") + "/" : null;
const model = (n) => fs.readFileSync(dir ? dir + n : at("../../../Recognition/model/" + n));
const { Engine } = new Function(["boardnet", "shots", "vision", "teams", "learn", "engine"].map((n) => fs.readFileSync(at(`../src/${n}.js`), "utf8")).join("\n") + "\nreturn { Engine };")();
const e = new Engine(JSON.parse(model("boardnet.json")), model("boardnet.bin"), new WebAssembly.Module(fs.readFileSync(at("../src/kernel.wasm"))));
let buf = [], have = 0;
process.stdin.on("data", (c) => {
  buf.push(c); have += c.length;
  while (have >= 8) {
    if (buf.length > 1 && buf[0].length < 8) buf = [Buffer.concat(buf)];
    const w = buf[0].readUInt32LE(0), h = buf[0].readUInt32LE(4), n = 8 + w * h * 4;
    if (have < n) return;
    const all = Buffer.concat(buf), data = new Uint8ClampedArray(all.subarray(8, n)); buf = [all.subarray(n)]; have -= n;
    e.reset(); if (!process.env.CUEPILOT_LEARN) { e.leans = []; e.tilt = 0; e.offs = []; e.centred = false; }
    let r; try { r = e.step({ w, h, data }, { side: "any" }); if (r.table) r.table = e.T.quad; } catch (x) { r = { error: x.stack }; }
    process.stdout.write(JSON.stringify(r) + "\n");
  }
});
