// What the front page shows, with no page code in it, so node can test it against the planner's own maths.

export const LAKES = [
  { code: 'ORO', label: 'Oroville, April 2021', name: 'Lake Oroville', date: '2021-04-28', days: 186, pct: 24.32, why: 'the level where its power plant had to shut down' },
  { code: 'FOL', label: 'Folsom, May 2015', name: 'Folsom Lake', date: '2015-05-15', days: 120, pct: 30, why: '30% of capacity' },
  { code: 'SHA', label: 'Shasta, April 2022', name: 'Shasta Lake', date: '2022-04-15', days: 180, pct: 30, why: '30% of capacity' },
];

/** One lake on one day: every earlier year replayed from that day's level, and what really happened. */
export function scene(D, data, lake) {
  const r = data.reservoirs[lake.code], s = D.unpack(r), day = D.toDay(lake.date), line = lake.pct / 100 * r.capacity;
  const e = D.ensemble(s, day, lake.days, data.factor, r.capacity, data.first_year, r.snow);
  const real = D.slice(s, day + 1, lake.days), k = real ? real.findIndex((v) => v < line) : -1;
  const need = D.requiredSaving(e.paths, line, 0), wait = D.requiredSaving(e.paths, line, 60).filter(Number.isFinite);
  return { ...lake, day, line, cap: r.capacity, now: e.now, years: e.years, paths: e.paths, real, crossed: k < 0 ? null : day + 1 + k, need, top: Math.max(D.savingForRisk(need, .1) * 1.7, D.savingForRisk(wait, .5)) };
}

/** Levels on day `t` when `save` is held back each day after `delay` days. A year is lost once it dips below the line. */
export function outcome(s, save, delay, t) {
  const level = [], gone = [];
  for (const p of s.paths) {
    let lost = false;
    for (let k = 0; k < t && !lost; k++) lost = p[k] + save * Math.max(0, k + 1 - delay) < s.line - 1e-6;
    gone.push(lost); level.push(t ? Math.min(s.cap, p[t - 1] + save * Math.max(0, t - delay)) : s.now);
  }
  return { level, gone, lost: gone.filter(Boolean).length };
}
