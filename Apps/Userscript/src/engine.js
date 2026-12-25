// One frame in, everything to draw out. Runs in a worker, or in the page if
// the site blocks workers.
class Engine {
  constructor(meta, bin, wasm) { this.net = new BoardNet(meta, bin, wasm); this.leans = []; this.tilt = 0; this.offs = []; this.centred = false; this.seenShots = new ShotObserver(); this.known = { inset: [], contact: [], rebound: [] }; this.reset(); }
  reset() { this.T = null; this.quad = null; this.balls = []; this.cue = -1; this.hint = null; this.at = 0; this.patch = null; this.shots = null; this.key = ""; this.teams = new Teams(); this.rest = 0; this.held = false; this.rails = null; this.fitted = 0; this.sizes = []; }

  _use() { // what this game has shown so far, after three shots' worth
    const { T, known } = this, v = (k, d) => settled(known[k], d);
    T.inset = v("inset", 1) * T.R; T.contact = v("contact", 2) * T.R; T.rebound = v("rebound", 1);
  }
  _patch(f) { // small grey thumbnail of the board, to notice balls moving
    const o = [], v = [0, 0, 0];
    for (let j = 0; j < 14; j++) for (let i = 0; i < 28; i++) { samp(f, ...this.T.img([(this.T.L * (i + 0.5)) / 28, (this.T.W * (j + 0.5)) / 14]), v); o.push(v[0] + v[1] + v[2]); }
    for (const b of this.balls) { samp(f, b.c[0], b.c[1], v); o.push(v[0] + v[1] + v[2]); }
    return o;
  }
  _board(f) {
    const still = this.T && this.rails && railsSame(railLook(f, this.T.quad), this.rails);
    let rd = this.quad ? this.net.read(f, this.quad, still ? 1 : 2) : null;
    if (!rd || rd.conf < 0.45) { const q = this.net.find(f); rd = q ? this.net.read(f, q.quad) : null; }
    if (!rd || rd.conf < 0.3 || (!rd.balls.length && rd.pockets.length < 3)) { this.reset(); return false; }
    const now = performance.now(), again = still && now - this.fitted >= 5000; let same = still && !again && this.quad && rd.quad.every((p, i) => len(p, this.quad[i]) < 0.02 * len(this.quad[0], this.quad[1]));
    const r0 = rd.balls.length ? median(rd.balls.map((b) => b.r)) : len(rd.quad[0], rd.quad[1]) / 45, old = this.balls;
    if (!same) {
      const q = skipLip(f, refineNose(f, settleQuad(f, rd.quad, r0)[0]), r0); this.fitted = now;
      if (still && q.every((p, i) => len(p, this.T.quad[i]) < 1)) same = true; // looked again, nothing new
      else { this.T = new Table(q, null); this.quad = rd.quad; this.rails = railLook(f, this.T.quad); }
    }
    const T = this.T;
    this.balls = rd.balls.map((b) => {
      const q = r0 >= 3.5 ? refineBall(f, b.c, r0) : null;
      return { c: q ? q.c : b.c, r: q ? q.r : null, mr: b.r, kind: b.kind, raw: b.kind, score: b.score };
    });
    const fit = this.balls.map((b) => b.r).filter(Boolean), one = fit.length ? median(fit) : r0;
    this.sizes = [...(same ? this.sizes.slice(-39) : []), edgeRadius(f, this.balls.map((b) => b.c), one) || one]; // the balls are one size: settle on the middle of what's been read so far
    const R = median(this.sizes);
    if (!same || Math.abs(R / this.Rpx - 1) > 0.02) { this.Rpx = R; T.setR(R); for (const p of rd.pockets) { const q = T.tab(p.c), k = T.pockets.reduce((a, b) => (len(b.c, q) < len(a.c, q) ? b : a)); if (len(k.c, q) < 2.5 * T.R) k.c = q; } refinePockets(f, T); }
    else if (Math.abs(R / this.Rpx - 1) > 0.002) { T.R *= R / this.Rpx; this.Rpx = R; }
    placeBalls(f, this.balls.map((b) => b.c), R).forEach((c, i) => {
      const o = old.find((p) => len(p.c, c) < Math.max(0.8, 0.06 * r0)); // still ball: average the jitter away
      this.balls[i].c = o ? [o.c[0] + 0.4 * (c[0] - o.c[0]), o.c[1] + 0.4 * (c[1] - o.c[1])] : c;
    });
    this._use();
    this.cue = this.balls.findIndex((b) => b.kind === "cue");
    this.teams.kinds(f, this.balls).forEach((k, i) => { this.balls[i].kind = k; });
    this.seen = rd.aim !== null && rd.aimConf > 0.4 ? rd.aim : null; // the model's rough aim
    return true;
  }
  others() { return this.balls.filter((_, i) => i !== this.cue).map((b) => b.c); }
  touching() { const q = this.balls[this.cue]; return this.balls.some((b) => b !== q && len(b.c, q.c) < 2.5 * this.Rpx); }
  step(f, opt = {}) {
    const t0 = performance.now(), out = { w: f.w, h: f.h };
    if (opt.known && !this.told) { this.told = true; for (const k in this.known) this.known[k] = (opt.known[k] || []).slice(); }
    let fresh = !this.T || t0 - this.at > (opt.every || 250);
    if (!fresh) { const p = this._patch(f), q = this.patch; let d = 0; for (let i = 0; i < p.length; i++) if (Math.abs(p[i] - q[i]) > 60) d++; if (d > 3) fresh = true; }
    let aim = null; const held = this.held && this.cue >= 0 ? { a: this.hint, c: this.balls[this.cue].c } : null;
    const fit = (slop) => {
      const c = this.balls[this.cue].c, R = this.Rpx, a = fitAim(f, c, R, this.hint, 16, slop, this.T.quad, this.tilt, this.touching(), this.others()), s = a && a.stick;
      if (s && s.score > 0.8 && s.span > 6 * R && goodGuide(a.guide, R)) { // both are drawn: learn how far a raised stick leans in this game
        const d = wrap(s.angle - a.guide.angle), x = lean(c, s.angle, this.T.quad), l = this.leans;
        if (Math.abs(d) < 4 / DEG && (!l.length || Math.abs(x - l[l.length - 1][0]) > 0.01)) { this.leans = [...l.slice(-59), [x, d]]; this.tilt = tiltFrom(this.leans) || this.tilt; }
      }
      if (a && a.source !== "stick" && goodGuide(a.guide, R)) {
        if (this.offs.every((o) => len(o.c, c) > 2 * R)) { this.offs = [...this.offs.slice(-59), { c, v: [lean(c, a.guide.angle, this.T.quad), a.guide.offset / R] }]; this.centred = guideIsCentred(this.offs.map((o) => o.v)); }
        if (this.centred) { const s = onGuide(a, R); a.start = [c[0] + s[0], c[1] + s[1]]; }
      }
      return a;
    };
    const find = () => { // exact aim from the rough one. No line, no answer.
      if (this.hint === null || this.cue < 0) return null;
      const a = fit(7); return a && a.score >= 0.25 && chosen(a, this.Rpx) >= 1.8 ? a : null;
    };
    if (!fresh && this.hint !== null && this.cue >= 0) { aim = fit(9); if (!aim || aim.score < 0.6) { aim = null; fresh = true; } }
    if (fresh) {
      if (!this._board(f)) return { ...out, table: null, ms: performance.now() - t0 };
      this.at = t0; this.patch = this._patch(f);
      const was = held && this.cue >= 0 && len(held.c, this.balls[this.cue].c) < 0.3 * this.Rpx ? held.a : null;
      if (was !== null) { this.hint = was; aim = fit(9); if (aim && aim.score < 0.6) aim = null; }
      if (!aim || (this.seen !== null && Math.cos(this.seen - aim.angle) < 0.97)) { // nothing to follow, or the model points elsewhere: look properly
        const keep = aim; this.hint = this.seen;
        if (this.cue >= 0 && t0 > this.rest) { const q = performance.now(); this.hint = roughAim(f, this.balls[this.cue].c, this.Rpx, this.seen, this.touching(), this.T.quad, this.others()); const e = performance.now(); this.rest = e + 3 * (e - q); aim = find() || keep; }
        else aim = keep || find();
      }
      if (!aim) this.hint = null;
    }
    if (aim) this.hint = aim.angle;
    this.held = !!aim;
    const T = this.T, img = (p) => T.img(p), objs = this.balls.filter((_, i) => i !== this.cue), kinds = objs.map((b) => b.kind), side = opt.side || "open";
    Object.assign(out, { table: T.quad, R: this.Rpx, balls: this.balls, cue: this.cue, aim, pockets: T.pockets.map((p) => ({ id: p.id, c: img(p.c), t: p.c, tip: p.tip, hole: p.hole })), left: legal(kinds, side)[1], names: this.teams.names });
    if (this.cue >= 0) {
      const c = T.tab(this.balls[this.cue].c), B = objs.map((b) => T.tab(b.c));
      let [ok] = legal(kinds, side), pin = null;
      if (opt.pin) { let k = -1, d = 1.5 * this.Rpx; objs.forEach((b, i) => { const q = len(b.c, opt.pin); if (q < d) { d = q; k = i; } }); if (k >= 0) pin = k; }
      const key = [side, !!opt.banks, pin, T.inset / T.R, T.contact / T.R, T.rebound, ...[c, ...B].flat().map((v) => Math.round((v / T.R) * 12))].join();
      if (key !== this.key) { this.key = key; this.shots = findShots(T, c, B, pin !== null ? [pin] : ok, !!opt.banks); }
      let v = null, at = c;
      if (aim) { const o = aim.start || this.balls[this.cue].c, q = T.tab([o[0] + 10 * Math.cos(aim.angle), o[1] + 10 * Math.sin(aim.angle)]); at = T.tab(o); v = [q[0] - at[0], q[1] - at[1]]; }
      const a = advise(T, at, B, kinds, side, v, this.shots.slice()), back = objs.map((b) => this.balls.indexOf(b));
      out.legal = a.legal.map((i) => back[i]); out.status = a.status; out.turn = a.turn;
      if (a.shot) out.lines = { cue: a.shot.cue.pts.map(img), ghost: a.shot.ghost ? img(a.shot.ghost) : null, target: a.shot.target !== undefined ? back[a.shot.target] : null, object: a.shot.object ? a.shot.object.pts.map(img) : null, pocket: a.shot.object?.pocket || null, after: a.shot.after ? a.shot.after.pts.map(img) : null, bounces: [a.shot.cue.bounces, a.shot.object ? a.shot.object.bounces : 0] };
      out.shots = a.shots.slice(0, 5).map((s) => { const p = predict(T, c, [Math.cos(s.angle), Math.sin(s.angle)], B, 1, 1); return { target: back[s.target], pocket: s.pocket, margin: s.margin, cut: s.cut, rail: s.rail, ghost: img(s.ghost), path: p.object ? p.object.pts.map(img) : [] }; });
    }
    if (fresh) {
      const got = this.seenShots.feed(T, this.cue >= 0 ? this.balls[this.cue].c : null, objs.map((b) => b.c), aim ? aim.angle : null);
      if (got && Object.values(got).some((v) => v.length)) { for (const k in got) this.known[k] = [...this.known[k], ...got[k]].slice(-60); out.learned = this.known; }
    }
    out.ms = performance.now() - t0; out.fresh = fresh;
    return out;
  }
}
