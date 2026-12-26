"""Geometric invariants of the benchmark input meshes."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from meshes import mesh


class MeshTests(unittest.TestCase):
    def test_closed_geometry(self):
        for name, count in (("cube", 12), ("sphere", 320), ("knot", 4096), ("dense", 49152)):
            with self.subTest(name=name):
                t = mesh(name)
                self.assertEqual(t.shape, (count, 3, 3))
                self.assertTrue(t.flags.c_contiguous and t.dtype == np.float32)
                normals = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
                self.assertTrue(np.all(np.linalg.norm(normals, axis=1) > 0))
                self.assertGreater(np.sum(t[:, 0] * normals), 0)  # positive signed volume

                # Every directed edge must have exactly one identical reverse edge.
                verts, idx = np.unique(t.reshape(-1, 3), axis=0, return_inverse=True)
                i = idx.reshape(-1, 3)
                j = np.roll(i, -1, axis=1)
                forward = (i * len(verts) + j).ravel()
                reverse = (j * len(verts) + i).ravel()
                self.assertEqual(np.unique(forward).size, count * 3)
                np.testing.assert_array_equal(np.sort(forward), np.sort(reverse))

    def test_obj(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "quad.obj"
            vertices = "v 1 0 1\nv 3 0 1\nv 3 1 1\nv 1 1 1\n"
            path.write_text(vertices + "f 1/1/2 2//2 -2 -1 # quad\n")
            t = mesh(str(path))
            self.assertEqual(t.shape, (2, 3, 3))
            np.testing.assert_allclose(t.min(axis=(0, 1)), [-1.4, -0.7, 0])
            np.testing.assert_allclose(t.max(axis=(0, 1)), [1.4, 0.7, 0])
            path.write_text(vertices + "f 0 1 2\n")
            with self.assertRaisesRegex(ValueError, "invalid vertex index"):
                mesh(str(path))


if __name__ == "__main__":
    unittest.main()
