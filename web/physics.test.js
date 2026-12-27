// Run with node --test web/physics.test.js
"use strict";
const {test} = require("node:test");
const assert = require("node:assert/strict");
const {vertices, makeModel, distance, drift, limits, defaults, fov} = require("./physics.js");

function close(actual, expected, eps = 1e-9) {
  assert.ok(Math.abs(actual - expected) < eps, actual + " != " + expected);
}

function* samples(n = 12) {
  const [a, b, c] = vertices;
  for (let i = 0; i <= n; i++)
    for (let j = 0; j <= n - i; j++)
      yield a.map((x, k) => (i * x + j * b[k] + (n - i - j) * c[k]) / n);
}

// For this constant-z example, every horizontal cross section through
// the hull is an interval. Find its ends using all pairs of vertices.
function checkHull(bounds, [x, y, z]) {
  const points = bounds.flat();
  let lo = Infinity, hi = -Infinity;
  for (const a of points) for (const b of points) {
    if (b[1] <= a[1] || y < a[1] - 1e-9 || y > b[1] + 1e-9) continue;
    const crossing = a[0] + (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]);
    lo = Math.min(lo, crossing);
    hi = Math.max(hi, crossing);
  }
  close(z, distance);
  assert.ok(x >= lo - 1e-9 && x <= hi + 1e-9);
}

test("default frame reproduces the 480 px desktop example and the turning point", () => {
  const m = makeModel("coordinate", 0.15, 0.6);
  const px = p => 240 + 240 / Math.tan(Math.PI * fov / 360) * p[0] / p[2];
  // The direct triangle interval replaces the old sphere interval. The
  // first contact is at an edge/vertex and the last contact is interior.
  close(m.interval[0], 0.14847814, 1e-6);
  close(m.interval[1], 0.6, 1e-6);
  close(m.times[0], m.interval[0], 1e-8);
  close(m.times[1], m.interval[1], 1e-8);
  close(px(m.bounds[0][0]), 76.13542, 1e-4);
  close(px(m.bounds[1][2]), 407.22232, 1e-4);
  close(px(m.emit(vertices[0])), 76.13542, 1e-4);
  close(px(m.emit([-1.4, 0, 0])), 77.31342, 1e-4);
  const sphere = makeModel("coordinate", 0.15, 0.6, {timeSource: "sphere"});
  close(sphere.interval[0], -1.28407748, 1e-6);
  close(sphere.interval[1], 2.47079851, 1e-6);
  assert.deepEqual(sphere.interval, sphere.sphereInterval);
});

for (const [mode, limit] of Object.entries(limits)) {
  test(mode + " recovers emission events for both signs, rest and extrema", () => {
    for (const time of [-2.5, -0.7, 0, 0.6, 2.5]) {
      for (const rate of [-limit, -defaults[mode], 0, defaults[mode], limit]) {
        const m = makeModel(mode, rate, time);
        if (mode === "coordinate") {
          const [l, r] = m.times;
          assert.ok(m.times.every(u => u >= m.interval[0] && u <= m.interval[1]));
          assert.ok(rate * l ** 2 <= rate * r ** 2);
          for (let i = 0; i < 2; i++) {
            m.bounds[i].forEach((p, j) => close(p[0], vertices[j][0] + 0.5 * rate * m.times[i] ** 2));
          }
        } else {
          assert.equal(m.interval, null);
          assert.equal(m.times, null);
          if (mode !== "linear") assert.equal(m.bounds, null);
        }
        for (const q of samples()) {
          const p = m.emit(q);
          if (m.bounds) checkHull(m.bounds, p);
          const u = distance + time - Math.hypot(...p);
          const [x, y, z] = p;
          close(y, q[1]);
          // Recover original q from the measured event, independently
          // of the forward solver. q.z = 0 for the reference triangle.
          if (mode === "linear") {
            close(x, rate * u + Math.sqrt(1 - rate ** 2) * q[0]);
          } else if (mode === "coordinate") {
            close(x, q[0] + 0.5 * rate * u * u);
            assert.ok(u >= m.interval[0] && u <= m.interval[1]);
          } else if (mode === "proper") {
            close(x, rate ? (Math.hypot(1 + rate * q[0], rate * u) - 1) / rate : q[0]);
            close(z, distance);
          } else {
            const v = mode === "combined" ? drift : 0;
            const gamma = 1 / Math.sqrt(1 - v * v);
            const angle = rate * gamma * (u - v * x);
            close(gamma * (x - v * u), q[0] * Math.cos(angle));
            close(z, distance - q[0] * Math.sin(angle));
          }
        }
      }
    }
  });
}
