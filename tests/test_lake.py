"""The front page must agree with the planner's maths and with the numbers quoted in the README."""
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
JS = """
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { LAKES, scene, outcome } from './docs/lake.mjs';
const require = createRequire(import.meta.url); globalThis.window = {}; require('./docs/planner_data.js');
const D = require('./docs/engine.js'), data = window.DRIE_DATA;
for (const lake of LAKES) {
  const s = scene(D, data, lake);
  assert.ok(s.years.every((y) => y < +lake.date.slice(0, 4)), 'only earlier years');
  for (const delay of [0, 30, 60]) {
    const need = D.requiredSaving(s.paths, s.line, delay);
    for (const save of [0, 500, 2500, 8000]) assert.equal(outcome(s, save, delay, s.days).lost, need.filter((c) => c > save + 1e-6).length);
    const plan = D.savingForRisk(need, .1);
    if (Number.isFinite(plan)) assert.ok(outcome(s, plan, delay, s.days).lost <= .1 * need.length);
  }
  let before = 0;
  for (let t = 0; t <= s.days; t++) { const n = outcome(s, 0, 0, t).lost; assert.ok(n >= before); before = n; }
}
const o = scene(D, data, LAKES[0]);
assert.equal(D.toIso(o.crossed), '2021-08-05');
assert.equal(scene(D, data, LAKES[2]).crossed, null);
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_front_page_agrees_with_the_planner():
    r = subprocess.run(["node", "--input-type=module", "-e", JS], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
