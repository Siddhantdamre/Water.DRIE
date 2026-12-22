/* Water.DRIE in the browser. The same maths as drie/reservoir.py, plan.py and accounting.py;
   tests/test_planner.py runs both on the same series and compares every number. */
(function (root) {
  "use strict";
  const DAY = 86400000;
  const toDay = (iso) => Math.round(Date.parse(iso + "T00:00:00Z") / DAY);
  const toIso = (d) => new Date(d * DAY).toISOString().slice(0, 10);

  // the same calendar date in another year (29 February becomes the 28th, as in Python)
  function sameDay(year, day) {
    const d = new Date(day * DAY), m = d.getUTCMonth();
    const dd = m === 1 ? Math.min(d.getUTCDate(), 28) : d.getUTCDate();
    return Math.round(Date.UTC(year, m, dd) / DAY);
  }

  // s = {d0: first day, x: [storage or null]}
  function slice(s, start, n) {
    const i = start - s.d0;
    if (i < 0 || i + n > s.x.length) return null;
    const w = s.x.slice(i, i + n);
    return w.some((v) => v === null || !Number.isFinite(v)) ? null : w;
  }

  function ensemble(s, day, horizon, factor, cap, firstYear) {
    const now = slice(s, day, 1);
    if (!now) return null;
    const year = new Date(day * DAY).getUTCFullYear(), raw = [], years = [];
    for (let y = firstYear; y < year; y++) {
      const w = slice(s, sameDay(y, day), horizon + 1);
      if (w) { raw.push(w.slice(1).map((v) => now[0] + v - w[0])); years.push(y); }
    }
    if (raw.length < 8) return null;
    const mean = Array.from({ length: horizon }, (_, k) => raw.reduce((a, p) => a + p[k], 0) / raw.length);
    const clip = (v) => Math.min(cap, Math.max(0, v));
    return { now: now[0], years, mean: mean.map(clip), paths: raw.map((p) => p.map((v, k) => clip(mean[k] + factor * (v - mean[k])))) };
  }

  const chance = (paths, line) => paths.filter((p) => Math.min(...p) <= line).length / paths.length;

  function requiredSaving(paths, line, delay) {
    return paths.map((p) => {
      let c = 0;
      for (let i = 0; i < p.length; i++) {
        if (i < delay) { if (p[i] < line) return Infinity; } else c = Math.max(c, (line - p[i]) / (i + 1 - delay));
      }
      return c;
    });
  }

  function savingForRisk(required, risk) {
    const c = [...required].sort((a, b) => (a === b ? 0 : a - b)), n = c.length;
    return c[Math.min(n, Math.max(1, Math.ceil((1 - risk) * n - 1e-9))) - 1];
  }

  function cheapestPlan(required, days, price, loss) {
    const n = required.length;
    let best = null;
    for (const s of [...new Set([0, ...required.filter(Number.isFinite)])].sort((a, b) => a - b)) {
      const risk = required.filter((c) => c > s).length / n;
      const total = s * days * price + risk * loss;
      if (!best || total < best.total - 1e-9) best = { per_day: s, water_cost: s * days * price, risk, expected_loss: risk * loss, total };
    }
    best.do_nothing = (required.filter((c) => c > 0).length / n) * loss;
    return best;
  }

  // isotonic map: straight lines between fitted points, flat outside
  function calibrate([xs, ys], p) {
    if (p <= xs[0]) return ys[0];
    for (let i = 1; i < xs.length; i++) if (p <= xs[i]) return ys[i - 1] + ((ys[i] - ys[i - 1]) * (p - xs[i - 1])) / (xs[i] - xs[i - 1]);
    return ys[ys.length - 1];
  }

  function median(v) { const a = [...v].sort((x, y) => x - y), m = a.length >> 1; return a.length % 2 ? a[m] : (a[m - 1] + a[m]) / 2; }

  function ledger(s, startYear, startMonth, months, firstYear) {
    const at = (y, m) => Math.round(Date.UTC(y, m, 1) / DAY), rows = [];
    for (let k = 0; k < months; k++) {
      const y = startYear + Math.floor((startMonth + k) / 12), m = (startMonth + k) % 12;
      const y2 = m === 11 ? y + 1 : y, m2 = (m + 1) % 12;
      const w = slice(s, at(y, m), at(y2, m2) - at(y, m) + 1);
      if (!w) continue;
      let gains = 0, draws = 0;
      for (let i = 1; i < w.length; i++) { const d = w[i] - w[i - 1]; if (d > 0) gains += d; else draws -= d; }
      const usual = [];
      for (let q = firstYear; q < y; q++) {
        const a = slice(s, at(q, m), 1), b = slice(s, at(q + y2 - y, m2), 1);
        if (a && b) usual.push(b[0] - a[0]);
      }
      const change = w[w.length - 1] - w[0], med = usual.length ? median(usual) : null;
      rows.push({ month: `${y}-${String(m + 1).padStart(2, "0")}`, opening: w[0], gains, draws, closing: w[w.length - 1], change, usual_change: med, versus_usual: med === null ? null : change - med });
    }
    return rows;
  }

  // "date,storage" per line -> daily series; gaps up to 31 days are filled with a straight line
  function parseCsv(text) {
    const pts = new Map();
    let bad = 0;
    for (const line of text.split(/\r?\n/)) {
      if (!line.trim()) continue;
      const f = line.split(/[,;\t]/).map((v) => v.trim().replace(/^"|"$/g, "")), v = Number(f[1]);
      const day = /^\d{4}-\d{2}-\d{2}$/.test(f[0]) ? toDay(f[0]) : NaN;
      if (Number.isFinite(day) && toIso(day) === f[0] && f[1] !== "" && Number.isFinite(v) && v >= 0) pts.set(day, v); else bad++;
    }
    if (pts.size < 2) throw new Error("No rows read. Each line should look like 2024-03-28,1250");
    const days = [...pts.keys()].sort((a, b) => a - b), d0 = days[0], last = days[days.length - 1];
    if (last - d0 > 73000) throw new Error("The dates span more than 200 years. Check the first column.");
    const x = Array(last - d0 + 1).fill(null);
    days.forEach((d, i) => {
      x[d - d0] = pts.get(d);
      const p = days[i - 1], gap = d - p;
      if (i && gap <= 31) for (let j = 1; j < gap; j++) x[p + j - d0] = pts.get(p) + ((pts.get(d) - pts.get(p)) * j) / gap;
    });
    return { d0, x, rows: pts.size, skipped: bad };
  }

  // built-in data: first value then daily differences, in units of 100 acre-feet; null = no reading
  function unpack(r) {
    let v = 0;
    return { d0: toDay(r.start), x: r.delta.map((d) => (d === null ? null : (v += d) * 100)) };
  }

  const api = { toDay, toIso, sameDay, slice, ensemble, chance, requiredSaving, savingForRisk, cheapestPlan, calibrate, ledger, parseCsv, unpack };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.DRIE = api;
})(this);
