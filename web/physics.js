// Camera coordinates: +x right, +y up, +z forward. Units have c = 1.
// This is the single-triangle example in meshes.py, with the same time
// origin, rate limits, projection and Y rotation axis as renderer.py.
const LabPhysics = (() => {
  "use strict";
  const vertices = [[-1.4, -1.55, 0], [-1.4, 1.55, 0], [1.4, -0.16, 0]];
  const distance = 4.6, fov = 48, drift = 0.6;
  const limits = {linear: 0.98, coordinate: 0.17, proper: 0.52, spin: 0.67, combined: 0.67};
  const defaults = {linear: 0.85, coordinate: 0.15, proper: 0.4, spin: 0.5, combined: 0.5};
  const radius = Math.max(...vertices.map(p => Math.hypot(...p)));
  const center = vertices[0].map((_, i) => vertices.reduce((s, p) => s + p[i], 0) / 3);
  const faceRadius = Math.max(...vertices.map(p => Math.hypot(...p.map((v, i) => v - center[i]))));

  function linearModel(v, T) {
    const k = 1 - v * v;
    const simultaneous = ([x, y, z]) => [v * T + x * Math.sqrt(k), y, distance + z];
    function emit(q) {
      const [x, y, z] = simultaneous(q);
      const h = v * x, b2 = x * x + y * y + z * z;
      const r = Math.sqrt(h * h + k * b2);
      const s = h >= 0 ? b2 / (r + h) : (r - h) / k;
      return [x - v * s, y, z];
    }
    // shaders/curved.vert: the tangent at the centroid bounds the delay
    // from below. This second triangle is not a simultaneous snapshot.
    const [x, y, z] = emit(center);
    const den = Math.hypot(x, y, z) + v * x;
    function support(q) {
      const [a, b, c] = simultaneous(q);
      return [a - v * (a * x + b * y + c * z) / den, b, c];
    }
    return {emit, bounds: [vertices.map(emit), vertices.map(support)]};
  }

  // Solve |p(T-s)| = s for a subluminal trajectory. The last component
  // returned by sample is p dot velocity, used for the Newton derivative.
  function crossing(lo, hi, sample) {
    let s = (lo + hi) / 2;
    for (let i = 0; i < 48; i++) {
      const [x, y, z, pv] = sample(s);
      const r = Math.hypot(x, y, z);
      const residual = r - s;
      if (Math.abs(residual) < 1e-12) return [x, y, z];
      if (residual > 0) lo = s;
      else hi = s;
      const next = s + residual / (1 + pv / r);
      s = next > lo && next < hi ? next : (lo + hi) / 2;
    }
    return sample(s).slice(0, 3);
  }

  function coordinateModel(a, T) {
    const shift = u => 0.5 * a * u * u;
    const snapshot = u => vertices.map(([x, y, z]) => [x + shift(u), y, distance + z]);

    // Same global sphere and conservative bisection as Renderer.view.
    // Keeping the same iteration count also reproduces the slight padding.
    let duration = 2.5 + radius;
    while (distance - 2.5 + duration <= radius + Math.hypot(distance, 0.45 * duration) + 0.01)
      duration += 0.1;
    let lo = distance - radius, hi = T + duration + 0.01;
    for (let i = 0; i < 16; i++) {
      const s = (lo + hi) / 2;
      if (s >= radius + Math.hypot(distance, shift(T - s))) hi = s;
      else lo = s;
    }
    // shaders/dynamic.geom faceTimes: solve the two tangencies with
    // the smaller sphere centred on this face and round outwards.
    function contact(side) {
      let l = distance - radius - 0.0005, h = hi + 0.0005;
      const [x, y, z] = center;
      for (let i = 0; i < 11; i++) {
        const s = (l + h) / 2;
        if (Math.hypot(x + shift(T - s), y, distance + z) + side * faceRadius > s) l = s;
        else h = s;
      }
      return side < 0 ? l - 0.0001 : h + 0.0001;
    }
    const near = contact(-1), far = contact(1);
    const interval = [T - far, T - near];
    // u is measured from the instant of rest. Its sign matters in labels
    // even though displacement depends only on u². Include a reversal.
    const [first, last] = interval;
    const small = Math.max(first, Math.min(last, 0));
    const large = Math.abs(first) > Math.abs(last) ? first : last;
    const times = a < 0 ? [large, small] : [small, large];
    function emit([x, y, z]) {
      return crossing(near, far, s => {
        const u = T - s, px = x + shift(u);
        return [px, y, distance + z, px * a * u];
      });
    }
    return {emit, interval, times, bounds: times.map(snapshot)};
  }

  function properModel(a, T) {
    // Physical branch of x + k*s = K, as in shaders/motion.glsl.
    function emit([x, y, z]) {
      const k = a * T, d2 = y * y + (distance + z) ** 2;
      const K = x + 0.5 * a * (x * x + d2 + T * T);
      const r = Math.sqrt(Math.max(0, K * K + (1 - k * k) * d2));
      const s = k * K >= 0 ? (K * K + d2) / (r + k * K) : (r - k * K) / (1 - k * k);
      const u = T - s, b = 1 + a * x;
      return [x + a * u * u / (Math.hypot(b, a * u) + b), y, distance + z];
    }
    return {emit};
  }

  function rotationModel(omega, T, speed) {
    // Solve in the inertial frame of the axle. Transform the photon
    // back to the camera frame at its own light travel time.
    const gamma = 1 / Math.sqrt(1 - speed * speed);
    const reception = gamma * T, cx = speed * reception;
    const d = Math.hypot(distance, cx);
    function emit([x, y, z]) {
      const p = crossing(d - radius - 0.0005, d + radius + 0.0005, s => {
        const angle = omega * (reception - s);
        const c = Math.cos(angle), sn = Math.sin(angle);
        const dx = x * c + z * sn, dz = z * c - x * sn;
        return [cx + dx, y, distance + dz, omega * (cx * dz - distance * dx)];
      });
      if (speed) p[0] = gamma * (p[0] - speed * Math.hypot(...p));
      return p;
    }
    return {emit};
  }

  // time is the desktop slider value. T is the camera's reception epoch.
  // emit(q) returns the camera-space location of the emission event.
  // coordinate.times follows left/right spatial order, not time order.
  function makeModel(mode, rate = defaults[mode], time = 0) {
    if (!Number.isFinite(rate) || !(Math.abs(rate) <= limits[mode] + 1e-9))
      throw new RangeError("Invalid motion or rate");
    if (!Number.isFinite(time) || (mode !== "spin" && Math.abs(time) > 2.5))
      throw new RangeError("Invalid reception time");
    const T = distance + time;
    const base = {bounds: null, interval: null, times: null};
    switch (mode) {
      case "linear": return {...base, ...linearModel(rate, T)};
      case "coordinate": return {...base, ...coordinateModel(rate, T)};
      case "proper": return {...base, ...properModel(rate, T)};
      default: return {...base, ...rotationModel(rate, T, mode === "combined" ? drift : 0)};
    }
  }
  return {vertices, distance, fov, drift, limits, defaults, makeModel};
})();
if (typeof module !== "undefined" && module.exports) module.exports = LabPhysics;
