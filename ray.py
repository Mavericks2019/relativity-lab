"""Static, stackless BVH in the mesh's rest frame. No per-frame rebuild."""

import numpy as np


def _build_bvh(triangles):
    """Emit nodes in depth-first order, with escape links for rejected subtrees."""
    lower, upper = triangles.min(axis=1), triangles.max(axis=1)
    centers = (lower + upper) * 0.5
    count = len(triangles)
    # std430: vec3 low, int first, vec3 high, int end_or_negative_escape.
    nodes = np.empty((2 * count - 1, 8), dtype=np.float32)
    links = nodes.view(np.int32)
    order = np.arange(count, dtype=np.int32)
    cursor = 0

    def visit(start, end):
        nonlocal cursor
        index = cursor
        cursor += 1
        ids = order[start:end]
        nodes[index, :3] = lower[ids].min(axis=0)
        nodes[index, 4:7] = upper[ids].max(axis=0)
        links[index, 3] = start
        if end - start <= 4:
            links[index, 7] = end
            return

        # Median split bounds tree depth even for coincident centers.
        points = centers[ids]
        axis = np.ptp(points, axis=0).argmax()
        mid = (end + start) // 2
        ids[:] = ids[np.argpartition(points[:, axis], mid - start)]
        visit(start, mid)
        visit(mid, end)
        links[index, 7] = -cursor

    visit(0, count)
    # A ray parallel to a slab may lie exactly on its upper boundary. Make
    # slabs conservative so the shader's finite reciprocal still includes it.
    nodes = nodes[:cursor]
    margin = np.finfo(np.float32).eps * 8 * np.max(np.abs(triangles))
    nodes[:, :3] -= margin
    nodes[:, 4:7] += margin
    return nodes, order


class RayMesh:
    """Own the two shader storage buffers used by shaders/ray.frag."""

    def __init__(self, ctx, triangles):
        triangles = np.asarray(triangles, dtype=np.float32)
        if triangles.ndim != 3 or triangles.shape[1:] != (3, 3) or not len(triangles):
            raise ValueError("expected a nonempty (N, 3, 3) triangle mesh")
        nodes, order = _build_bvh(triangles)
        # Preserve the one-based original face ID across BVH reordering.
        records = np.zeros((len(order), 3, 4), dtype=np.float32)
        records[:, :, :3] = triangles[order]
        records[:, 0, 3] = order + 1
        self.nodes = ctx.buffer(nodes)
        self.faces = ctx.buffer(records)

    def bind(self):
        self.nodes.bind_to_storage_buffer(0)
        self.faces.bind_to_storage_buffer(1)

    def release(self):
        self.nodes.release()
        self.faces.release()
