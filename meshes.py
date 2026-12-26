"""Rest-frame triangle meshes. Camera coordinates are right, up, forward (+Z)."""

from itertools import combinations, product
from pathlib import Path

import numpy as np


def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _cube():
    # Consecutive triangle pairs face -Z, -X, +Y, +X, -Y, +Z respectively.
    x, y, z = np.eye(3)
    triangles = []
    for n in (-z, -x, y, x, -y, z):
        u = y if n[0] else x
        v = np.cross(n, u)
        a, b, c, d = n - u - v, n + u - v, n + u + v, n - u + v
        triangles.extend(((a, b, c), (a, c, d)))
    angle = np.deg2rad(-15)
    co, si = np.cos(angle), np.sin(angle)
    rotation = np.array([[1, 0, 0], [0, co, -si], [0, si, co]])
    return 1.05 * np.array(triangles) @ rotation.T


def _sphere():
    # Find the 20 equilateral faces of the regular icosahedron.
    phi = (1 + np.sqrt(5)) / 2
    verts = [np.roll([a, b, 0.0], k)
             for a, b in product((-1, 1), (-phi, phi)) for k in range(3)]
    faces = []
    for a, b, c in combinations(verts, 3):
        if max(np.dot(e, e) for e in (a - b, b - c, c - a)) > 4 + 1e-12:
            continue
        if np.dot(a, np.cross(b - a, c - a)) < 0:
            b, c = c, b
        faces.append((a, b, c))
    triangles = _unit(np.array(faces))
    for _ in range(2):
        a, b, c = triangles.transpose(1, 0, 2)
        ab, bc, ca = _unit(a + b), _unit(b + c), _unit(c + a)
        children = [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        triangles = np.concatenate([np.stack(child, axis=1) for child in children])
    return triangles * 1.46


def _knot(rings, sides):
    """A smooth, closed trefoil tube, sampled at two resolutions."""
    t = np.arange(rings) * (2 * np.pi / rings)
    u = np.arange(sides)[:, None] * (2 * np.pi / sides)
    co, si = np.cos, np.sin
    # The Y component ranges from -2.0625 to 3 before centering.
    path = np.column_stack((si(t) + 2 * si(2*t), 2 * co(2*t) - co(t) - 0.46875, -si(3*t)))
    tangent = _unit(np.column_stack((co(t) + 4 * co(2*t), si(t) - 4 * si(2*t), -3 * co(3*t))))
    # The tangent's XY projection is never zero, so this frame closes smoothly.
    normal = _unit(np.cross(tangent, [0, 0, 1]))
    binormal = np.cross(tangent, normal)
    tube = path[:, None] + 0.49 * (normal[:, None] * co(u) + binormal[:, None] * si(u))

    # Wrap indices in both directions instead of resampling the seam at 2 pi.
    i = np.arange(rings * sides).reshape(rings, sides)
    j, k = np.roll(i, -1, axis=1), np.roll(i, -1, axis=0)
    opposite = np.roll(j, -1, axis=0)
    faces = np.stack((i, j, opposite, i, opposite, k), axis=-1).reshape(-1, 3)
    return 0.49 * tube.reshape(-1, 3)[faces]


def _obj(path):
    """Read OBJ positions and triangle or convex polygon faces, ignoring materials."""
    vertices, faces = [], []
    with path.open(encoding="utf-8-sig", errors="replace") as source:
        for line_no, line in enumerate(source, 1):
            fields = line.partition("#")[0].split()
            if not fields or fields[0] not in ("v", "f"):
                continue
            try:
                if len(fields) < 4:
                    raise ValueError("expected at least three components")
                if fields[0] == "v":
                    vertices.append(tuple(map(float, fields[1:4])))
                    continue
                polygon = []
                for token in fields[1:]:
                    idx = int(token.split("/", 1)[0])
                    idx = idx - 1 if idx >= 0 else len(vertices) + idx
                    if idx < 0 or idx >= len(vertices):
                        raise ValueError("invalid vertex index")
                    polygon.append(idx)
                faces.extend((polygon[0], b, c) for b, c in zip(polygon[1:], polygon[2:]))
            except ValueError as exc:
                raise ValueError(f"{path}:{line_no}: {exc}") from exc
    if not faces:
        raise ValueError(f"{path}: no OBJ faces")
    triangles = np.asarray(vertices)[faces]
    low, high = triangles.min(axis=(0, 1)), triangles.max(axis=(0, 1))
    size = np.max(high - low)
    if not np.isfinite(size) or size <= 0:
        raise ValueError(f"{path}: invalid mesh size")
    return ((triangles - low) - (high - low) / 2) / size * 2.8


def mesh(name: str) -> np.ndarray:
    """Return a contiguous (N, 3, 3) float32 array of rest-frame triangles.

    Built-ins have outward winding. OBJ files retain their original winding and
    are centered and uniformly scaled to a longest bounding-box side of 2.8.
    """
    if name == "cube":
        triangles = _cube()
    elif name == "triangle":
        triangles = [[[-1.4, -1.55, 0], [-1.4, 1.55, 0], [1.4, -0.16, 0]]]
    elif name == "sphere":
        triangles = _sphere()
    elif name == "knot":
        triangles = _knot(128, 16)
    elif name == "dense":
        triangles = _knot(384, 64)
    elif Path(name).suffix.lower() == ".obj":
        triangles = _obj(Path(name))
    else:
        raise ValueError(f"Unknown mesh {name!r}. Use cube, triangle, sphere, knot, dense, or a .obj file.")
    return np.ascontiguousarray(triangles, dtype=np.float32)
