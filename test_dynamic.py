"""Check GPU coverage and emission events against independent camera-frame physics."""
import unittest
from math import tau

import moderngl
import numpy as np

from meshes import mesh
from independent_rotation import Case, cpu_reference
from renderer import DISTANCE as D, Renderer, Target, View


W, H = 151, 103
DRIFT = .6
GAMMA = 1 / np.sqrt(1 - DRIFT**2)


def project_back(z):
    """Recover the camera-frame emission position from pixel center and depth."""
    y, x = np.indices((H, W))
    focal = .5 * H / np.tan(np.deg2rad(24))
    return np.stack(((x+.5-W/2)*z/focal, (y+.5-H/2)*z/focal,
                     np.broadcast_to(z, (H, W))), axis=-1)


def rotate(q, axis, angle):
    i, j = {"x": (1, 2), "y": (2, 0), "z": (0, 1)}[axis]
    cs, sn = np.cos(angle), np.sin(angle)
    p = q.copy()
    p[..., i] = cs*q[..., i] - sn*q[..., j]
    p[..., j] = sn*q[..., i] + cs*q[..., j]
    return p


class DynamicTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ctx = moderngl.create_standalone_context(require=450)
        cls.addClassCleanup(ctx.release)
        cls.renderer = Renderer(ctx)
        cls.addClassCleanup(cls.renderer.release)
        cls.target = Target(ctx, (W, H))
        cls.addClassCleanup(cls.target.release)

    def draw(self, view, mode):
        self.renderer.render(self.target, view, mode)
        return self.target.read()

    def test_coverage_against_fixed_depth_plane(self):
        # X translation, a Z rotation and an X boost all preserve z.
        # Thus the light travel time is known even for background pixels.
        self.renderer.set_mesh([[[-1, -1, 0], [1, -1, 0], [0, 1, 0]]])
        p = project_back(D)
        x = p[..., 0]
        for motion, rate, time in [("coordinate", -.13, -1.5), ("proper", .37, 1.75),
                                   ("spin", -.53, .8), ("combined", .52, -.9)]:
            view = self.renderer.view(motion, rate, time, axis="z", drift=DRIFT)
            u = D + time - np.linalg.norm(p, axis=-1)
            q = p - [0, 0, D]
            if motion == "coordinate":
                q[..., 0] -= .5 * rate * u**2
            elif motion == "proper":
                k = 1 + rate*x
                q[..., 0] = (np.sqrt(np.maximum(k**2 - (rate*u)**2, 0)) - 1)/rate
                q[..., 0][k <= np.abs(rate*u)] = np.inf
            else:
                if motion == "combined":
                    q[..., 0] = GAMMA * (x - DRIFT*u)
                    u = GAMMA * (u - DRIFT*x)
                q = rotate(q, "z", -rate*u)
            mask = (q[..., 1] >= -1) & (2*np.abs(q[..., 0]) + q[..., 1] <= 1)
            modes = (("ray", "curved", "hull", "triangle", "interp")
                     if motion == "coordinate" else ("ray", "curved", "interp"))
            for mode in modes:
                with self.subTest(motion=motion, mode=mode):
                    hit = self.draw(view, mode)
                    np.testing.assert_array_equal(hit[..., 3] > 0, mask)
                    np.testing.assert_allclose(hit[mask, :3], q[mask], atol=1e-5)
                    np.testing.assert_allclose(hit[mask, 3], D, atol=2e-6)

    def test_coordinate_hull(self):
        # Include a reversal inside the emission interval, both acceleration
        # signs, monotone displacement at the time limits, and the static case.
        for scene in ("triangle", "cube", "sphere", "knot"):
            self.renderer.set_mesh(mesh(scene))
            for rate, time in ((.15, .6), (-.15, .6), (.15, -2.5), (-.15, 2.5), (0, 0)):
                with self.subTest(scene=scene, rate=rate, time=time):
                    view = self.renderer.view("coordinate", rate, time)
                    hit = self.draw(view, "hull")
                    np.testing.assert_array_equal(hit, self.draw(view, "curved"))
                    ref = self.draw(view, "ray")
                    np.testing.assert_array_equal(hit[..., 3] > 0, ref[..., 3] > 0)
                    np.testing.assert_allclose(hit, ref, atol=2e-4)

    def test_coordinate_triangle_window(self):
        # The direct window uses the actual triangle's nearest and farthest
        # distances instead of the centroid sphere. It must retain exactly
        # the same visible pixels and material positions as the sphere bound.
        for scene in ("triangle", "cube", "sphere", "knot"):
            self.renderer.set_mesh(mesh(scene))
            for rate, time in ((.15, .6), (-.15, .6), (.15, -2.5),
                               (-.15, 2.5), (.01, .6)):
                with self.subTest(scene=scene, rate=rate, time=time):
                    view = self.renderer.view("coordinate", rate, time)
                    direct = self.draw(view, "triangle")
                    ref = self.draw(view, "ray")
                    np.testing.assert_array_equal(direct[..., 3] > 0,
                                                  ref[..., 3] > 0)
                    np.testing.assert_allclose(direct, ref, atol=2e-4)

    def test_coordinate_triangle_window_near_plane(self):
        self.renderer.set_mesh([[[0, 0, -.12], [.1, -.1, .05],
                                 [-.1, -.1, .05]]])
        view = View((0., 0., 0.), (0., 0., .15), motion="coordinate",
                    rate=.08, reception=.18, light_range=(.001, .6))
        direct = self.draw(view, "triangle")
        ref = self.draw(view, "ray")
        self.assertGreater(np.count_nonzero(direct[..., 3]), 0)
        np.testing.assert_array_equal(direct[..., 3] > 0, ref[..., 3] > 0)
        np.testing.assert_allclose(direct, ref, atol=2e-4)

    def test_interpolation_bound_all_motions(self):
        # The generic two-snapshot bound must remain conservative for every
        # dynamic model. Linear motion is the zero-curvature fallback.
        for scene in ("triangle", "cube", "sphere", "knot"):
            self.renderer.set_mesh(mesh(scene))
            for motion, rate, time, axis in (
                    ("linear", .85, 0., "y"),
                    ("coordinate", .15, .6, "y"),
                    ("proper", .4, .6, "y"),
                    ("spin", .5, .4, "y"),
                    ("combined", .5, -.4, "y")):
                with self.subTest(scene=scene, motion=motion):
                    view = self.renderer.view(motion, rate, time, axis=axis,
                                              drift=DRIFT)
                    bound = self.draw(view, "interp")
                    ref = self.draw(view, "ray")
                    np.testing.assert_array_equal(bound[..., 3] > 0,
                                                  ref[..., 3] > 0)
                    np.testing.assert_allclose(bound, ref, atol=2e-4)

    def test_coordinate_hull_near_plane(self):
        # A custom close-up puts the apex behind NEAR. Its projection must
        # be clipped per pixel, rather than dropping the entire face.
        self.renderer.set_mesh([[[0, 0, -.12], [.1, -.1, .05], [-.1, -.1, .05]]])
        view = View((0., 0., 0.), (0., 0., .15), motion="coordinate", rate=.08,
                    reception=.18, light_range=(.001, .6))
        hit = self.draw(view, "hull")
        z = hit[..., 3]
        self.assertGreater(np.count_nonzero(z), 0)
        self.assertGreaterEqual(z[z > 0].min(), .05)
        np.testing.assert_allclose(hit, self.draw(view, "ray"), atol=2e-4)

    def test_coordinate_hull_rejects_other_motions(self):
        self.renderer.set_mesh(mesh("triangle"))
        for motion in ("linear", "proper", "spin", "combined"):
            with self.subTest(motion=motion), self.assertRaises(ValueError):
                self.draw(self.renderer.view(motion), "hull")

    def test_emission_and_occlusion(self):
        self.renderer.set_mesh(mesh("cube"))
        cases = [("coordinate", -.14, .45, "x"), ("proper", -.42, -1.25, "x"),
                 ("spin", .55, -.7, "x"), ("spin", -.54, .75, "y"),
                 ("combined", -.48, .95, "y"), ("combined", .43, -1.4, "x")]
        for motion, rate, time, axis in cases:
            with self.subTest(motion=motion, axis=axis):
                view = self.renderer.view(motion, rate, time, axis=axis, drift=DRIFT)
                ref = self.draw(view, "ray")
                hit = self.draw(view, "curved")
                visible = ref[..., 3] > 0
                self.assertGreater(visible.sum(), 3000)
                np.testing.assert_array_equal(visible, hit[..., 3] > 0)
                np.testing.assert_allclose(hit, ref, atol=2e-4)

                # Advance every returned material point to its emission time.
                # For a translating rotor the spin clock is the Lorentz time
                # at that point, which depends on its X position.
                p = project_back(ref[..., 3])[visible]
                q = ref[visible, :3].astype(float)
                u = D + time - np.linalg.norm(p, axis=1)
                if motion == "coordinate":
                    q[:, 0] += .5 * rate * u**2
                elif motion == "proper":
                    q[:, 0] = (np.hypot(1 + rate*q[:, 0], rate*u) - 1)/rate
                else:
                    if motion == "combined":
                        u = GAMMA * (u - DRIFT*p[:, 0])
                    q = rotate(q, axis, rate*u)
                    if motion == "combined":
                        q[:, 0] = GAMMA * (q[:, 0] + DRIFT*u)
                np.testing.assert_allclose(q + [0, 0, D], p, atol=2e-5)

    def test_zero_limits(self):
        self.renderer.set_mesh(mesh("cube"))
        view = self.renderer.view
        for motion in ("coordinate", "proper", "spin", "combined"):
            with self.subTest(motion=motion):
                speed = DRIFT if motion == "combined" else 0
                ref = self.draw(view("linear", speed, .8), "ray")
                hit = self.draw(view(motion, 0, .8, drift=DRIFT), "curved")
                np.testing.assert_allclose(hit, ref, atol=1e-4)
        spin = self.draw(view("spin", -.4, .6), "ray")
        no_drift = self.draw(view("combined", -.4, .6, drift=0), "curved")
        np.testing.assert_allclose(no_drift, spin, atol=2e-4)

    def test_edge_on_rotating_plane(self):
        # The x=0 plane stays edge-on throughout this rotation. The centre
        # column is coplanar for all s; neither traversal may count a hit.
        self.renderer.set_mesh([[[0, -1, -.6], [0, 1, -.6], [0, 0, 1]]])
        view = self.renderer.view("spin", .3, axis="x")
        for mode in ("curved", "ray"):
            with self.subTest(mode=mode):
                self.assertFalse(np.any(self.draw(view, mode)[..., 3]))

    def test_near_tangent_rotating_cube(self):
        # Regression at the 1080p silhouette. One ray has two close roots,
        # while the second narrowly misses. Check the CPU root independently
        # instead of simply expecting the two GPU traversals to agree.
        tris = mesh("cube")
        self.renderer.set_mesh(tris)
        target = Target(self.renderer.ctx, (1920, 1080))
        self.addCleanup(target.release)
        for pose, x, y, count in [(0, 1253, 289, 2), (8, 1304, 396, 0)]:
            case = Case("cube", "y", .5, pose*tau/4.5)
            cpu, layers, _, _ = cpu_reference(case, tris, target.size, [(y,x)])
            self.assertEqual(layers[0], count)
            view = self.renderer.view("spin", case.omega, case.time, axis=case.axis)
            for mode in ("curved", "ray"):
                with self.subTest(pose=pose, mode=mode):
                    self.renderer.render(target, view, mode)
                    raw = target.fbo.read(viewport=(x,y,1,1), components=4, dtype="f4")
                    hit = np.frombuffer(raw, np.float32)
                    np.testing.assert_allclose(hit, cpu[0], atol=3e-4, rtol=0)


if __name__ == "__main__":
    unittest.main()
