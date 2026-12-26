"""Exhaustive CPU float64 reference for the GPU's rotating curved triangles.

Run `python independent_rotation.py --verify` to regenerate rotation-validation.csv.
Every pixel center is paired with every original triangle, including background
pixels. The CPU uses camera-frame light distance, no GPU candidate bounds, and
rotation_roots.roots (phase extrema and bisection, independent of the shader's
Taylor subdivision and Newton iteration). This is a numerical reference, not
an interval-arithmetic proof. These scenes have no continuously coplanar rays.

Errors are measured on common hits only. A layer is a distinct light distance
(ties within 1e-9 are merged). Face IDs on tied nearest layers are interchangeable.
"""
import argparse
import csv
from dataclasses import dataclass
from math import cos, pi, radians, sin, sqrt, tan
from pathlib import Path

import moderngl
import numpy as np

from meshes import mesh
from renderer import DISTANCE, Renderer, Target
from rotation_roots import roots


@dataclass(frozen=True)
class Case:
    scene: str
    axis: str
    omega: float
    time: float
    drift: float = 0.0


CASES = (Case("cube", "y", .56, .6),
         Case("cube", "x", -.58, 1.5, .6),
         Case("fold", "y", 1., 0.))


def triangles(scene):
    if scene == "fold":
        # For the central ray, h = s-D, q.x = h sin(h) = pi/12. Both
        # h = +/- pi/6 lie strictly inside this one subluminal triangle.
        x = pi/12
        return np.array([[[x, -.3, -.9], [x, -.3, .9], [x, .9, 0]]], np.float32)
    return mesh(scene)


def cpu_reference(case, tris, size, pixels=None):
    width, height = size
    focal = .5*height / tan(radians(48)/2)
    a, b, c = tris.astype(np.float64).transpose(1, 0, 2)
    n = np.cross(b-a, c-a)
    area2 = np.sum(n*n, axis=1, keepdims=True)
    # Dual in-plane basis for independent barycentric tests.
    basis = np.stack((np.cross(c-a, n)/area2, np.cross(n, b-a)/area2), axis=1)
    radius = np.linalg.norm(tris.astype(np.float64), axis=2).max()
    k = "xyz".index(case.axis)
    i, j = (k+1) % 3, (k+2) % 3
    v = case.drift
    gamma = 1/sqrt(1-v*v)
    T = gamma*(DISTANCE+case.time)
    cs, sn = cos(-case.omega*T), sin(-case.omega*T)

    def initial_rotation(x, y, z):
        p = [x, y, z]
        p[i], p[j] = cs*p[i]-sn*p[j], sn*p[i]+cs*p[j]
        return p

    # In the axle frame the emission time is T - gamma*(1+v*dx)*s.
    # Absorb the constant -omega*T phase into the ray origin and direction.
    origin = initial_rotation(-v*T, 0., -DISTANCE)
    planes = []
    for index, normal in enumerate(n):
        nk, ni, nj = map(float, normal[[k, i, j]])
        planes.append((nk, ni, nj, nk*origin[k] - float(normal @ a[index]),
                       ni*origin[i]+nj*origin[j], nj*origin[i]-ni*origin[j]))

    # Optional sparse list of (row, column) for auditing a high-res image.
    shape = (height, width) if pixels is None else (len(pixels),)
    hits = np.zeros((*shape, 4))
    layers = np.zeros(shape, dtype=int)
    closest_ids = np.zeros(shape, dtype=int)
    same_face_multi = 0
    for idx in np.ndindex(shape):
        row, col = idx if pixels is None else pixels[idx[0]]
        x, y = (col+.5-width/2)/focal, (row+.5-height/2)/focal
        dz = 1/sqrt(1 + x*x + y*y)
        dx, dy = x*dz, y*dz
        direction = initial_rotation(gamma*(dx+v), dy, dz)
        w = case.omega*gamma*(1 + v*dx)
        # The X boost leaves z unchanged and rotation preserves radius.
        lo, hi = max(.05, DISTANCE-radius)/dz, min(1000., DISTANCE+radius)/dz
        candidates = []
        repeated = False
        for face, (nk, ni, nj, l0, p0, q0) in enumerate(planes):
            # F(s) = L(s) + P(s) cos(w*s) + Q(s) sin(w*s), affine L,P,Q.
            L = l0, nk*direction[k]
            P = p0, ni*direction[i]+nj*direction[j]
            Q = q0, nj*direction[i]-ni*direction[j]
            for s in roots(L, P, Q, w, lo, hi):
                p = [origin[t]+s*direction[t] for t in range(3)]
                co, si = cos(w*s), sin(w*s)
                p[i], p[j] = co*p[i]-si*p[j], si*p[i]+co*p[j]
                u, v_bary = basis[face] @ (p-a[face])
                if min(u, v_bary, 1-u-v_bary) < -1e-10:
                    continue
                if candidates and candidates[-1][1] == face+1:
                    repeated |= abs(candidates[-1][0]-s) > 1e-9
                candidates.append((s, face+1, p))
        if not candidates:
            continue
        same_face_multi += int(repeated)
        candidates.sort()
        s, face_id, p = candidates[0]
        hits[idx] = (*p, s*dz)
        tied = len(candidates) > 1 and candidates[1][0]-s <= 1e-9
        closest_ids[idx] = -1 if tied else face_id
        layers[idx] = 1 + sum(b[0]-a[0] > 1e-9
                              for a, b in zip(candidates, candidates[1:]))
    return hits, layers, closest_ids, same_face_multi


def validate(renderer, target, case):
    tris = triangles(case.scene)
    ref, layers, ids, repeated = cpu_reference(case, tris, target.size)
    motion = "combined" if case.drift else "spin"
    renderer.set_mesh(tris, case.scene)
    view = renderer.view(motion, case.omega, case.time, axis=case.axis, drift=case.drift)
    renderer.render(target, view, "curved")
    gpu = target.read()
    face = np.frombuffer(target.face.read(), np.float32).reshape(ids.shape)
    if not np.isfinite(gpu).all():
        raise ArithmeticError("GPU returned nonfinite coordinates")
    expected, visible = layers > 0, gpu[..., 3] > 0
    common = expected & visible
    difference = (gpu-ref)[common]
    xyz = np.linalg.norm(difference[:, :3], axis=1)
    depth = abs(difference[:, 3])
    if case.scene == "fold" and all(n % 2 for n in target.size):
        mid = tuple(n//2 for n in layers.shape)
        if layers[mid] != 2 or abs(ref[mid][3] - (DISTANCE-pi/6)) > 1e-7:
            raise AssertionError("The analytical two-root check failed")
    return dict(scene=case.scene, motion=motion, axis=case.axis, omega=case.omega,
                time=case.time, drift=case.drift, distance=DISTANCE, fov_deg=48,
                width=target.size[0], height=target.size[1], triangles=len(tris),
                samples=layers.size, pixel_triangle_pairs=layers.size*len(tris),
                cpu_hit_px=expected.sum(), cpu_miss_px=(~expected).sum(),
                cpu_multilayer_px=(layers > 1).sum(), cpu_max_layers=layers.max(),
                cpu_multi_same_face_px=repeated, cpu_nearest_ties_px=(ids < 0).sum(),
                gpu_hit_px=visible.sum(), false_positive_px=(visible & ~expected).sum(),
                false_negative_px=(expected & ~visible).sum(), common_px=common.sum(),
                wrong_unique_face_px=(common & (ids > 0) & (face != ids)).sum(),
                xyz_p99=np.percentile(xyz, 99), xyz_max=xyz.max(),
                depth_p99=np.percentile(depth, 99), depth_max=depth.max(),
                gpu=renderer.ctx.info["GL_RENDERER"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=97)
    parser.add_argument("--height", type=int, default=65)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("rotation-validation.csv"))
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if min(args.width, args.height) < 32:
        parser.error("Use at least 32 pixels on each axis")
    ctx = moderngl.create_standalone_context(require=450)
    renderer = Renderer(ctx)
    target = Target(ctx, (args.width, args.height))
    try:
        rows = []
        for case in CASES:
            row = validate(renderer, target, case)
            print(row, flush=True)
            rows.append(row)
    finally:
        target.release()
        renderer.release()
        ctx.release()
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    if args.verify:
        for row in rows:
            if (not row["cpu_miss_px"] or not row["cpu_multilayer_px"] or
                    row["false_positive_px"] or row["false_negative_px"] or
                    row["wrong_unique_face_px"] or max(row["depth_max"],row["xyz_max"]) > 1e-3):
                raise AssertionError(row)


if __name__ == "__main__":
    main()
