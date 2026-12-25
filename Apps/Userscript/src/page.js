// The part that lives in the page: finds the game, grabs frames, draws.
(() => {
  const store = { get: (k, d) => { try { return GM_getValue(k, d); } catch { return d; } }, set: (k, v) => { try { GM_setValue(k, v); } catch { /* no storage */ } } };
  const opt = Object.assign({ side: "open", banks: false, best: true, lines: true, x: 16, y: 16 }, store.get("opt", {}));
  const save = () => store.set("opt", { ...opt, pin: undefined });
  let run = null;

  const visible = (el) => { const r = el.getBoundingClientRect(); return Math.max(0, Math.min(r.right, innerWidth) - Math.max(r.left, 0)) * Math.max(0, Math.min(r.bottom, innerHeight) - Math.max(r.top, 0)); };
  // canvases can hide inside open shadow roots
  function canvases(root = document, out = []) { for (const el of root.querySelectorAll("*")) { if (el.tagName === "CANVAS" && !el.dataset.cuepilot) out.push(el); if (el.shadowRoot) canvases(el.shadowRoot, out); } return out; }
  const biggest = () => canvases().map((el) => [visible(el), el]).filter((q) => q[0] > 40000).sort((a, b) => b[0] - a[0])[0]?.[1] || null;

  // ----------------------------------------------------------- frames
  class Source {
    constructor(el) { this.el = el; this.c = document.createElement("canvas"); this.c.dataset.cuepilot = "1"; this.g = this.c.getContext("2d", { willReadFrequently: true }); this.video = null; this.blank = 0; }
    static async tab(el) { // the player picks this tab in the browser's own dialog
      const st = await navigator.mediaDevices.getDisplayMedia({ video: { frameRate: 30 }, audio: false, preferCurrentTab: true, selfBrowserSurface: "include" });
      const [tr] = st.getVideoTracks();
      if (typeof RestrictionTarget === "undefined") { tr.stop(); throw new Error("This browser can't leave the overlay out of a tab capture. Use the Windows app here."); }
      el.style.isolation = "isolate"; await tr.restrictTo(await RestrictionTarget.fromElement(el));
      const s = new Source(el); s.stream = st; s.video = Object.assign(document.createElement("video"), { srcObject: st, muted: true }); await s.video.play(); return s;
    }
    stop() { (this.stream || this.video?.srcObject)?.getTracks().forEach((t) => t.stop()); }
    rect() { return this.el.getBoundingClientRect(); }
    grab() {
      const src = this.video || this.el, w0 = this.video ? src.videoWidth : src.width, h0 = this.video ? src.videoHeight : src.height;
      if (!w0 || !h0) return null;
      const k = Math.min(1, 1600 / Math.max(w0, h0)), w = Math.round(w0 * k), h = Math.round(h0 * k);
      if (this.c.width !== w || this.c.height !== h) { this.c.width = w; this.c.height = h; }
      this.g.drawImage(src, 0, 0, w, h);
      const d = this.g.getImageData(0, 0, w, h); // throws when the game's images block reading
      if (!this.video) { // a WebGL canvas can read back empty after it's shown; its stream can't
        let any = false; for (let i = 3 + 4 * ((w * h) >> 1), n = 0; n < 400 && !any; n++, i = (i + 4 * 7919) % d.data.length | 3) any = d.data[i] > 0 && (d.data[i - 1] | d.data[i - 2] | d.data[i - 3]) > 0;
        if (!any && ++this.blank === 3 && this.el.captureStream) { this.video = Object.assign(document.createElement("video"), { srcObject: this.el.captureStream(30), muted: true }); this.video.play(); }
        if (!any) return null;
        this.blank = 0;
      }
      return { w, h, data: d.data };
    }
  }

  // ----------------------------------------------------------- engine host
  const b64 = (s) => { const b = atob(s), u = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i); return u; };
  function host() {
    const init = { meta: MODEL.meta, bin: b64(MODEL.bin), wasm: b64(MODEL.wasm) };
    const inline = () => { const e = new Engine(init.meta, init.bin, new WebAssembly.Module(init.wasm)); return { step: (f, o) => new Promise((r) => setTimeout(() => r(e.step(f, o)))), stop() {} }; };
    return new Promise((done) => {
      let w, url;
      const fall = () => { w?.terminate(); done(inline()); };
      try {
        url = URL.createObjectURL(new Blob([CORE + "\nlet E;onmessage=(m)=>{const d=m.data;if(d.init){E=new Engine(d.init.meta,d.init.bin,new WebAssembly.Module(d.init.wasm));postMessage({ready:1});return;}let r;try{r=E.step({w:d.w,h:d.h,data:new Uint8ClampedArray(d.buf)},d.opt);}catch(e){r={error:String(e&&e.message||e)};E.reset();}postMessage(r);};"], { type: "text/javascript" }));
        w = new Worker(url);
      } catch { return fall(); }
      const t = setTimeout(fall, 4000);
      w.onerror = () => { clearTimeout(t); fall(); };
      w.onmessage = () => { clearTimeout(t); URL.revokeObjectURL(url); let cb; w.onmessage = (m) => cb(m.data); done({ step: (f, o) => new Promise((r) => { cb = r; w.postMessage({ w: f.w, h: f.h, buf: f.data.buffer, opt: o }, [f.data.buffer]); }), stop: () => w.terminate() }); };
      w.postMessage({ init });
    });
  }

  // ----------------------------------------------------------- drawing
  const C = { aim: "#fff", obj: "#ffd400", after: "#7fd4ff", good: "#35e07a", bad: "#ff4d4d" };
  function draw(g, r, s, dpr) {
    const P = (p) => [p[0] * s, p[1] * s], lw = Math.max(1.25 * dpr, 0.14 * r.R * s);
    const stroke = (pts, col, w = lw, dash = []) => { if (!pts || pts.length < 2) return; g.beginPath(); pts.forEach((p, i) => (i ? g.lineTo(...P(p)) : g.moveTo(...P(p)))); g.lineJoin = g.lineCap = "round"; g.setLineDash([]); g.strokeStyle = "rgba(0,0,0,.55)"; g.lineWidth = w + 2 * dpr; if (!dash.length) g.stroke(); g.setLineDash(dash.map((d) => d * dpr)); g.strokeStyle = col; g.lineWidth = w; g.stroke(); g.setLineDash([]); };
    const ring = (c, rad, col, w = lw) => { g.beginPath(); g.arc(...P(c), rad * s, 0, 7); g.strokeStyle = "rgba(0,0,0,.5)"; g.lineWidth = w + 1.6 * dpr; g.stroke(); g.strokeStyle = col; g.lineWidth = w; g.stroke(); };
    if (r.cue < 0 || !r.balls) return;
    const cue = r.balls[r.cue].c, b = r.shots && r.shots[0], on = r.status === "pot";
    for (const i of r.legal || []) ring(r.balls[i].c, r.R * 1.28, "rgba(53,224,122,.75)", 1.2 * dpr);
    if (opt.best && b && !(on && r.lines?.target === b.target)) {
      stroke([cue, b.ghost], C.good, lw * 0.8, [7, 6]); ring(b.ghost, r.R, C.good, lw * 0.7); stroke(b.path, C.good, lw * 0.8, [7, 6]);
      const q = r.pockets.find((p) => p.id === b.pocket); if (q) ring(q.c, r.R * 1.5, C.good, lw);
    }
    if (opt.lines && r.lines) {
      const L = r.lines, bad = r.status === "wrong ball" || r.status === "scratch";
      // every cushion makes the rest fainter: spin and speed change what a ball does after one, and the picture can't show them
      const path = (pts, n, col, was = 0) => { if (pts) for (let k = n; k >= 0; k--) { g.globalAlpha = [1, 0.62, 0.36, 0.24][Math.min(k + was, 3)]; stroke(k === n ? pts.slice(k) : pts.slice(k, k + 2), col); } g.globalAlpha = 1; };
      path(L.object, L.bounces[1], bad ? C.bad : on ? C.good : C.obj, L.bounces[0]); stroke(L.after, C.after, lw * 0.7); path(L.cue, L.bounces[0], bad ? C.bad : C.aim);
      if (L.ghost) ring(L.ghost, r.R, bad ? C.bad : C.aim);
    }
  }
  function pocketName(r, id) {
    const c = r.pockets.find((p) => p.id === id).c, xs = r.pockets.map((p) => p.c[0]), ys = r.pockets.map((p) => p.c[1]), f = (v, a) => (v - Math.min(...a)) / (Math.max(...a) - Math.min(...a)), x = f(c[0], xs), y = f(c[1], ys);
    const v = y < 0.3 ? "top" : y > 0.7 ? "bottom" : "middle", h = x < 0.3 ? "left" : x > 0.7 ? "right" : "middle";
    return `${v} ${h}`;
  }
  const kindName = (r, i) => { const k = r.balls[i].kind, plain = r.names.solids === "Solids"; return k === "eight" ? "8 ball" : plain ? k : `${r.names[k + "s"].toLowerCase()} ball`; };
  function say(r) {
    if (!r.table) return ["No table found", ""];
    if (r.cue < 0) return ["Can't see the cue ball", ""];
    const s = r.shots && r.shots[0], tip = s ? `${kindName(r, s.target)} to ${pocketName(r, s.pocket)}${s.rail ? ", one rail" : ""}` : "No clear pot";
    if (!r.aim) return [tip, s ? `±${s.margin.toFixed(1)}°` : ""];
    if (r.status === "scratch") return ["Scratch", s ? "Easiest: " + tip : tip];
    if (r.status === "wrong ball") return ["Wrong ball first", s ? "Easiest: " + tip : tip];
    if (r.status === "pot") return ["On target", `${kindName(r, r.lines.target)} to ${pocketName(r, r.lines.pocket)}`];
    return [s && r.turn !== null ? `Turn ${r.turn > 0 ? "↻" : "↺"} ${Math.abs(r.turn).toFixed(1)}°` : "No clear pot", s ? tip : ""];
  }

  // ----------------------------------------------------------- panel
  function panel() {
    const h = document.createElement("div"); h.style.cssText = "all:initial;position:fixed;z-index:2147483647;left:0;top:0"; h.dataset.cuepilot = "1";
    const r = h.attachShadow({ mode: "open" });
    r.innerHTML = `<style>:host{color-scheme:dark}*{box-sizing:border-box}.p{position:fixed;width:216px;font:12px/1.35 system-ui,sans-serif;color:#eef1ee;background:#14201bf2;border:1px solid #2f4a3e;border-radius:8px;user-select:none}
.t{display:flex;align-items:center;gap:8px;padding:7px 6px 7px 10px;cursor:move;font-weight:600}.t span{flex:1}.t button{padding:2px 7px}
.b{padding:0 10px 10px}.m{font-size:17px;font-weight:650;line-height:1.2;min-height:21px}.s{color:#a9bdb2;min-height:16px;margin:2px 0 9px}
button{font:inherit;color:inherit;background:#22352c;border:1px solid #35503f;border-radius:5px;padding:5px 0;cursor:pointer}button:hover{background:#2b4438}button:focus-visible{outline:2px solid #35e07a;outline-offset:1px}
button[aria-pressed=true]{background:#1f7a48;border-color:#35e07a}.g{display:grid;grid-template-columns:repeat(4,1fr);gap:4px}.g+.g{grid-template-columns:repeat(3,1fr);margin-top:6px}.f{color:#7f958a;margin-top:8px}.ok{color:#35e07a}.no{color:#ff7a7a}.c .b{display:none}</style>
<div class="p"><div class="t"><span>CuePilot</span><button data-a="fold" aria-label="Fold panel">–</button><button data-a="stop" aria-label="Stop CuePilot">✕</button></div>
<div class="b"><div class="m" role="status"></div><div class="s"></div><div class="g">${Object.entries({ open: "Open", solids: "Solid", stripes: "Stripe", any: "Any" }).map(([k, v]) => `<button data-side="${k}">${v}</button>`).join("")}</div>
<div class="g"><button data-t="lines">Lines</button><button data-t="best">Best shot</button><button data-t="banks">Banks</button></div><div class="f"></div></div></div>`;
    const q = (s) => r.querySelector(s), box = q(".p");
    const put = () => { opt.x = Math.max(0, Math.min(innerWidth - 216, opt.x)); opt.y = Math.max(0, Math.min(innerHeight - 40, opt.y)); box.style.left = opt.x + "px"; box.style.top = opt.y + "px"; };
    const sync = () => { r.querySelectorAll("[data-side]").forEach((b) => b.setAttribute("aria-pressed", b.dataset.side === opt.side)); r.querySelectorAll("[data-t]").forEach((b) => b.setAttribute("aria-pressed", !!opt[b.dataset.t])); };
    r.addEventListener("click", (e) => { const b = e.target.closest("button"); if (!b) return; if (b.dataset.side) { opt.side = b.dataset.side; opt.pin = null; } else if (b.dataset.t) opt[b.dataset.t] = !opt[b.dataset.t]; else if (b.dataset.a === "stop") return stop(); else { box.classList.toggle("c"); opt.moved = true; } sync(); save(); });
    q(".t").addEventListener("pointerdown", (e) => { if (e.target.closest("button")) return; const dx = e.clientX - opt.x, dy = e.clientY - opt.y, mv = (m) => { opt.x = m.clientX - dx; opt.y = m.clientY - dy; put(); }, up = () => { removeEventListener("pointermove", mv, true); removeEventListener("pointerup", up, true); opt.moved = true; save(); }; addEventListener("pointermove", mv, true); addEventListener("pointerup", up, true); });
    for (const t of ["pointerdown", "mousedown", "click", "mouseup", "pointerup", "touchstart", "wheel"]) h.addEventListener(t, (e) => e.stopPropagation()); // a click on the panel is never a shot
    let folded = false;
    // until you put it somewhere yourself, sit in the corner that hides least of the table
    const avoid = (l, t, ri, bo) => {
      if (opt.moved) return;
      if (folded) box.classList.remove("c");
      const w = 216, k = box.offsetHeight, hides = ([x, y]) => Math.max(0, Math.min(x + w, ri) - Math.max(x, l)) * Math.max(0, Math.min(y + k, bo) - Math.max(y, t));
      const X = [16, innerWidth - w - 16], Y = [16, innerHeight - k - 16], best = [[opt.x, opt.y], ...X.flatMap((x) => Y.map((y) => [x, y]))].reduce((a, b) => (hides(b) < hides(a) - 1 ? b : a));
      [opt.x, opt.y] = best;
      const full = hides(best) > 0.01 * (ri - l) * (bo - t); // no free corner: fold up
      if (full) box.classList.add("c"); else if (folded) box.classList.remove("c");
      folded = full; if (full && best[1] > 16) opt.y = innerHeight - box.offsetHeight - 16;
      put();
    };
    put(); sync();
    return { h, put, avoid, names(n) { for (const k of ["solids", "stripes"]) q(`[data-side=${k}]`).textContent = n[k]; }, set(a, b, c, cls) { q(".t span").textContent = box.classList.contains("c") ? a : "CuePilot"; q(".m").textContent = a; q(".m").className = "m " + (cls || ""); q(".s").textContent = b; q(".f").textContent = c; } };
  }

  // ----------------------------------------------------------- run
  function stop() { if (!run) return; const r = run; run = null; cancelAnimationFrame(r.raf); r.eng?.stop(); r.src.stop(); r.ov.remove(); r.pan.h.remove(); removeEventListener("pointerdown", r.pick, true); }
  async function start(src) {
    stop();
    const ov = document.createElement("canvas"), g = ov.getContext("2d"), pan = panel(), me = (run = { src, ov, pan, busy: false, last: null });
    ov.dataset.cuepilot = "1"; ov.style.cssText = "all:initial;position:fixed;pointer-events:none;z-index:2147483646";
    const home = () => document.fullscreenElement || document.documentElement;
    home().append(ov, pan.h); pan.set("Starting…", "", "");
    // Alt+click a ball to aim at that one; Alt+click the cloth to clear
    me.pick = (e) => { if (!e.altKey || !me.last?.table) return; const b = src.rect(), k = me.last.w / b.width; if (e.clientX < b.left || e.clientX > b.right || e.clientY < b.top || e.clientY > b.bottom) return; e.preventDefault(); e.stopImmediatePropagation(); opt.pin = [(e.clientX - b.left) * k, (e.clientY - b.top) * k]; };
    addEventListener("pointerdown", me.pick, true);
    const game = "game:" + location.host + location.pathname.slice(0, 80); me.known = store.get(game, null); // what earlier shots here taught
    try { me.eng = await host(); } catch (e) { pan.set("Can't start here", String(e.message || e), "", "no"); return; }
    let fps = 0, n = 0, t1 = performance.now();
    const tick = async () => {
      if (run !== me) return;
      me.raf = requestAnimationFrame(tick);
      if (!src.el.isConnected) { const el = biggest(); if (!el) return stop(); src.el = el; }
      if (ov.parentNode !== home()) home().append(ov, pan.h);
      const b = src.rect(), dpr = devicePixelRatio || 1, w = Math.round(b.width * dpr), h = Math.round(b.height * dpr);
      if (ov.width !== w || ov.height !== h) { ov.width = w; ov.height = h; }
      ov.style.left = b.left + "px"; ov.style.top = b.top + "px"; ov.style.width = b.width + "px"; ov.style.height = b.height + "px";
      if (me.busy) return;
      me.busy = true;
      try {
        const f = src.grab();
        if (f) {
          const t = performance.now(), r = await me.eng.step(f, { side: opt.side, banks: opt.banks, pin: opt.pin, known: me.known });
          if (r.learned) store.set(game, r.learned);
          if (run !== me) return;
          if (r.error) throw new Error(r.error);
          me.last = r; n++; if (performance.now() - t1 > 1000) { fps = Math.round((n * 1000) / (performance.now() - t1)); n = 0; t1 = performance.now(); }
          g.clearRect(0, 0, ov.width, ov.height); if (r.table) draw(g, r, ov.width / r.w, dpr);
          if (r.table) { // once the table has settled somewhere new, get the panel off it
            const z = b.width / r.w, X = r.table.map((q) => b.left + q[0] * z), Y = r.table.map((q) => b.top + q[1] * z), at = [Math.min(...X), Math.min(...Y), Math.max(...X), Math.max(...Y)];
            const far = (o) => !o || at.some((v, i) => Math.abs(v - o[i]) > 12);
            if (far(me.seen)) { me.seen = at; me.same = 0; } else if (++me.same === 8 && far(me.placed)) { me.placed = at; pan.avoid(...at); }
          }
          const [a, c] = say(r); if (r.names) pan.names(r.names); pan.set(a, c, r.table ? `${r.left.solids} ${r.names.solids.toLowerCase()} · ${r.left.stripes} ${r.names.stripes.toLowerCase()} · ${fps}/s · ${Math.round(performance.now() - t)} ms` : "", r.status === "pot" ? "ok" : r.status === "scratch" || r.status === "wrong ball" ? "no" : "");
          window.dispatchEvent(new CustomEvent("cuepilot", { detail: TEST ? JSON.stringify(r) : null }));
        }
      } catch (e) {
        if (e.name === "SecurityError") { cancelAnimationFrame(me.raf); pan.set("This game blocks reading", "Press Alt+Shift+C and share this tab", "", "no"); return; }
        pan.set("Error", String(e.message || e), "", "no");
      } finally { me.busy = false; }
    };
    tick();
  }
  const toggle = () => { if (run) return stop(); const el = biggest(); if (el) start(new Source(el)); };
  const share = async () => { const el = biggest() || [...document.querySelectorAll("iframe,video,object,embed")].map((q) => [visible(q), q]).sort((a, b) => b[0] - a[0])[0]?.[1]; if (!el) return; try { start(await Source.tab(el)); } catch (e) { if (e.name !== "NotAllowedError") alert(e.message); } };
  addEventListener("keydown", (e) => { if (!e.altKey || e.code !== "KeyC" || e.ctrlKey || e.metaKey) return; e.preventDefault(); e.shiftKey ? share() : toggle(); }, true);
  try { // the menu lives in the top page; the game is often in a frame
    GM_registerMenuCommand("Start / stop (Alt+C)", () => GM_setValue("go", Date.now()));
    GM_addValueChangeListener("go", (_k, _o, _n, remote) => { if (document.hasFocus() || (!remote && self === top) || document.visibilityState === "visible") toggle(); });
  } catch { /* no menu in this script manager */ }
  if (TEST) window.__cuepilot = { toggle, opt };
})();
