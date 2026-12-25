// node build.mjs          ->  cuepilot.user.js, the file people install
// node build.mjs --test   ->  dist/cuepilot.test.js, the same with hooks for bench/live_userscript.py
import fs from "node:fs";
const at = (p) => new URL(p, import.meta.url), txt = (p) => fs.readFileSync(at(p), "utf8"), b64 = (p) => fs.readFileSync(at(p)).toString("base64");
const test = process.argv.includes("--test"), ver = JSON.parse(txt("package.json")).version, M = "../../Recognition/model/";
const core = ["boardnet", "shots", "vision", "teams", "learn", "engine"].map((n) => txt(`src/${n}.js`)).join("\n");
const head = `// ==UserScript==
// @name         CuePilot
// @namespace    https://github.com/cel3bi/CuePilotApp
// @version      ${ver}
// @description  Reads the pool table in a browser game and draws the shot: aim line, ghost ball, rail bounces, and the best pot for your side.
// @author       cel3bi
// @license      MIT
// @match        *://*/*
// @run-at       document-idle
// @grant        GM_registerMenuCommand
// @grant        GM_addValueChangeListener
// @grant        GM_getValue
// @grant        GM_setValue
// @downloadURL  https://raw.githubusercontent.com/cel3bi/CuePilotApp/main/Apps/Userscript/cuepilot.user.js
// @updateURL    https://raw.githubusercontent.com/cel3bi/CuePilotApp/main/Apps/Userscript/cuepilot.user.js
// ==/UserScript==
`;
const out = `${head}
(() => {
"use strict";
const TEST = ${test};
const MODEL = { meta: ${txt(M + "boardnet.json")}, bin: "${b64(M + "boardnet.bin")}", wasm: "${b64("src/kernel.wasm")}" };
const CORE = ${JSON.stringify(core)};
${core}
${txt("src/page.js")}
})();
`;
if (test) fs.mkdirSync(at("dist"), { recursive: true });
fs.writeFileSync(at(test ? "dist/cuepilot.test.js" : "cuepilot.user.js"), out);
console.log((out.length / 1024).toFixed(0) + " KB");
