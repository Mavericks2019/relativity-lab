"""Cross-check the rest-frame GPU BVH against camera-frame float64 intersections."""
import unittest
from pathlib import Path

import moderngl
import numpy as np

from ray import RayMesh


W, H = 127, 91


def reference(triangles, beta, center):
    # In camera coordinates the effective ray is s*(d + beta). Intersect
    # contracted triangles by plane + barycentric coordinates, without a BVH.
    y, x = np.indices((H, W))
    d = np.stack((x + .5 - W/2, y + .5 - H/2, np.full_like(x, H)), axis=-1)
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    contraction = np.eye(3) - np.outer(beta, beta) / (1 + np.sqrt(1 - beta @ beta))
    face = np.zeros((H, W))
    hit = np.zeros((H, W, 4))
    for i, (a, b, c) in enumerate(triangles @ contraction + center):
        n = np.cross(b-a, c-a)
        s = (n @ a) / ((d + beta) @ n)
        z = s * d[:, :, 2]
        delta = (d + beta) * s[:, :, None] - a
        u = delta @ np.cross(c-a, n) / (n @ n)
        v = delta @ np.cross(n, b-a) / (n @ n)
        mask = ((u >= 0) & (v >= 0) & (u + v <= 1) & (z >= .05) & (z < 1000)
                & ((face == 0) | (z < hit[:, :, 3])))
        face[mask] = i + 1
        hit[mask, :3] = np.stack((1-u-v, u, v), axis=-1)[mask] @ triangles[i]
        hit[mask, 3] = z[mask]
    return face, hit


class RayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        def shader(name):
            return (Path(__file__).parent / "shaders" / name).read_text(encoding="utf8")

        ctx = cls.ctx = moderngl.create_standalone_context(require=450)
        cls.addClassCleanup(ctx.release)
        version = "#version 450 core\n"
        cls.program = ctx.program(
            vertex_shader=version + shader("fullscreen.vert"),
            fragment_shader=version + "#define FRAGMENT\n" + shader("common.glsl")
                            + "\n" + shader("ray.frag"))
        cls.program["viewport"].value = W, H
        cls.program["focal"].value = H
        cls.vao = ctx.vertex_array(cls.program, [])
        cls.fbo = ctx.framebuffer([ctx.texture((W, H), n, dtype="f4") for n in (4, 1)])
        cls.fbo.use()

    def draw(self, triangles, beta, center):
        mesh = RayMesh(self.ctx, triangles)
        self.addCleanup(mesh.release)
        mesh.bind()
        self.program["beta"].value = beta
        self.program["center"].value = center
        self.vao.render(vertices=3)
        ids = self.fbo.read(components=1, attachment=1, dtype="f4")
        hit = self.fbo.read(components=4, dtype="f4")
        return (np.frombuffer(ids, np.float32).reshape(H, W),
                np.frombuffer(hit, np.float32).reshape(H, W, 4))

    def test_parallel_slab_boundary(self):
        ids, _ = self.draw([[[-1, -1, 0], [0, -1, 0], [0, 1, 0]]], (0, 0, 0), (0, 0, 4))
        self.assertEqual(ids[H//2, W//2], 1)

    def test_occlusion_and_motion(self):
        rng = np.random.default_rng(200)
        mesh = rng.uniform([-2, -1, -1], [2, 1, 1], size=(65, 3, 3)).astype(np.float32)
        for b in [(0, 0, 0), (.8, 0, 0), (.1, .1, -.96), (.9, .3, -.2), (.99, 0, 0), (0, 0, .999)]:
            with self.subTest(beta=b):
                beta = np.array(b, dtype=float)
                center = 4 * beta + [0, 0, 4]
                ids, hit = self.draw(mesh, beta, center)
                want_ids, want_hit = reference(mesh, beta, center)
                np.testing.assert_array_equal(ids, want_ids)
                np.testing.assert_allclose(hit, want_hit, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
