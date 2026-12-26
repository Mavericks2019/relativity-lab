"""GPU geometry checks. Run with python -m unittest test_render."""
from math import atan, degrees
import unittest

import moderngl
import numpy as np

from meshes import mesh
from renderer import Renderer, Target, View


W, H = 320, 240
FOCAL = 162
FOV = degrees(2 * atan(H / (2 * FOCAL)))


class RenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ctx = moderngl.create_standalone_context(require=450)
        cls.addClassCleanup(ctx.release)
        cls.renderer = Renderer(ctx)
        cls.addClassCleanup(cls.renderer.release)
        cls.target = Target(ctx, (W, H))
        cls.addClassCleanup(cls.target.release)

    def draw(self, view, mode, level=1):
        self.renderer.render(self.target, view, mode, level)
        return self.target.read()

    def test_static_rectangle(self):
        a, b, c, d = [(-.5, -1/3, 0), (.5, -1/3, 0), (.5, 1/3, 0), (-.5, 1/3, 0)]
        self.renderer.set_mesh([[a, b, c], [a, c, d]])
        view = View((0, 0, 0), (0, 0, 1), FOV)
        y, x = np.indices((H, W))
        u, v = (x + .5 - W/2) / FOCAL, (y + .5 - H/2) / FOCAL
        mask = (abs(u) < .5) & (abs(v) < 1/3)
        expected = np.stack((u, v, np.zeros_like(u), np.ones_like(u)), axis=-1)
        for mode in ("ray", "vertex", "tess", "curved"):
            with self.subTest(mode=mode):
                hit = self.draw(view, mode, 8)
                np.testing.assert_array_equal(hit[..., 3] > 0, mask)
                np.testing.assert_allclose(hit[mask], expected[mask], atol=3e-4)

    def test_bent_edge_and_tessellation(self):
        # B=(.8, y, 1) emits at x=0 for y=0, but x=-5/27 at both
        # endpoints. At f=162 the straight chord misses by 30 pixels.
        y = 25/36
        self.renderer.set_mesh([[[0, -y, 0], [0, y, 0], [1.1, 0, 0]]])
        view = View((.8, 0, 0), (.8, 0, 1), FOV)
        ref = self.draw(view, "ray")
        mask = ref[..., 3] > 0
        flat = self.draw(view, "vertex")
        self.assertEqual(np.argmax(mask[H//2]), W//2)
        self.assertEqual(np.argmax(flat[H//2, :, 3] > 0), W//2 - 30)
        np.testing.assert_allclose(self.draw(view, "curved"), ref, atol=1e-5)

        # Both silhouette and surface coordinates must improve. Allow small
        # subpixel rounding differences between hardware tessellators.
        coverage, position = [], []
        for level in (1, 4, 16, 64):
            hit = self.draw(view, "tess", level)
            visible = hit[..., 3] > 0
            coverage.append(np.count_nonzero(mask ^ visible))
            position.append(np.abs(hit - ref)[mask & visible].mean())
        for errors in (coverage, position):
            self.assertTrue(all(b < a / 4 for a, b in zip(errors, errors[1:])), errors)
        self.assertLessEqual(coverage[-1], 5)
        self.assertLess(position[-1], 1e-4)

    def test_curved_oblique_motion_and_self_occlusion(self):
        self.renderer.set_mesh(mesh("knot"))
        beta = (-.77, .2, .28)
        view = View(beta, tuple(4.6 * np.array(beta) + [0, 0, 4.6]))
        ref = self.draw(view, "ray")
        hit = self.draw(view, "curved")
        mask = ref[..., 3] > 0
        self.assertGreater(mask.sum(), 10000)
        # A silhouette grazing a pixel center can flip a depth layer.
        error = np.max(np.abs(ref - hit), axis=-1)
        self.assertLessEqual(np.count_nonzero(error > 2e-3), 2)
        self.assertLess(np.percentile(error[mask], 99), 3e-5)

    def test_curved_near_plane_and_depth_order(self):
        # The first triangle straddles the eye plane. The second, drawn
        # last, must only show through where the first is absent or clipped.
        self.renderer.set_mesh([
            [[-.09, -.05, -.07], [.09, -.05, -.07], [0, .07, .07]],
            [[-.4, -.4, .075], [.4, -.4, .075], [0, .4, .075]],
        ])
        view = View((.45, 0, 0), (.0225, 0, .05))
        ref = self.draw(view, "ray")
        hit = self.draw(view, "curved")
        ids = np.frombuffer(self.target.face.read(), np.float32).reshape(H, W)
        self.assertEqual(ids[90, W//2], 2)
        self.assertEqual(ids[190, W//2], 1)
        self.assertGreaterEqual(hit[..., 3].min(), .05)
        np.testing.assert_allclose(hit, ref, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
