"""Fixed-surface scaling and ablation study for steady rotation.

The progressively refined cubes have the same planar surface. No geometry
readback or occlusion counters are included in the timing queries.
"""
import argparse
import csv
from math import tau
from pathlib import Path

import moderngl as gl
import numpy as np

from benchmark import differences, measure
from meshes import mesh
from renderer import Renderer, Target, shader


def cube(level):
    faces = mesh("cube").astype(np.float64)
    for _ in range(level):
        a, b, c = faces.transpose(1, 0, 2)
        u, v, w = (a+b)/2, (b+c)/2, (c+a)/2
        faces = np.concatenate([np.stack(tri, axis=1) for tri in
                                ((a,u,w), (u,b,v), (w,v,c), (u,v,w))])
    return np.ascontiguousarray(faces, dtype=np.float32)


class StudyRenderer(Renderer):
    def _dynamic_path(self, motion, mode):
        # All variants keep the same vertex shader and arc envelope.
        if mode not in ("wide", "count", "countwide"):
            return super()._dynamic_path(motion, mode)
        key = (motion, mode)
        if key not in self.dynamic:
            geom = shader("dynamic.geom", motion)
            if mode.endswith("wide"):
                geom = geom.replace("#version 450 core\n",
                                    "#version 450 core\n#define WHOLE_OBJECT_INTERVAL\n")
            frag = ("#version 450 core\nout vec4 rgb; void main(){ rgb=vec4(1.); }"
                    if mode.startswith("count") else shader("dynamic.frag", motion))
            self.dynamic[key] = self.ctx.program(vertex_shader=shader("tess.vert", motion),
                                                  geometry_shader=geom, fragment_shader=frag)
        return super()._dynamic_path(motion, mode)

    def candidates(self, target, view, wide=False):
        # Count rectangle samples, including overlap, before any hit test.
        # No discard, no depth rejection, one sample per pixel.
        query = self.ctx.query(samples=True)
        self.ctx.depth_func = "1"
        try:
            with query:
                self.render(target, view, "countwide" if wide else "count")
            return query.samples
        finally:
            self.ctx.depth_func = "<"


def run(args):
    ctx = gl.create_standalone_context(require=450)
    renderer = StudyRenderer(ctx)
    target = Target(ctx, (args.width, args.height))
    frames = []
    # Randomize blocks to reduce bias from temperature and clock drift.
    rng = np.random.default_rng(2026)
    scenes = [("cube", n) for n in range(7)] + [("knot",0), ("dense",0)]
    try:
        for index in rng.permutation(len(scenes)):
            name, level = scenes[index]
            renderer.set_mesh(cube(level) if name == "cube" else mesh(name), name)
            methods = [("curved",1), ("ray",1), ("vertex",1), ("tess",4)]
            # Whole-object time spans become prohibitively costly with many
            # faces. Only run that ablation on the first three cube meshes.
            if renderer.count <= 192:
                methods.append(("wide",1))
            for p in rng.permutation(args.poses):
                time = tau*p/(args.poses*.5)
                view = renderer.view("spin", value=.5, axis="y", time=time)
                timings = measure(renderer, target, view, methods, args.samples, args.batch)
                renderer.render(target, view, "ray")
                ref = target.read()
                if not np.isfinite(ref).all():
                    raise ArithmeticError("Nonfinite BVH result")
                for key in methods:
                    mode, n = key
                    if mode == "ray":
                        cand = ref
                    else:
                        renderer.render(target, view, mode, n)
                        cand = target.read()
                    if not np.isfinite(cand).all():
                        raise ArithmeticError("Nonfinite hit buffer")
                    stats = differences(cand, ref)
                    count = ""
                    if mode in ("curved","wide"):
                        count = renderer.candidates(target, view, mode=="wide")
                        if count < stats["reference_px"]-stats["xor_px"]:
                            raise ValueError("Rectangle counter below visible area")
                    p50, p95 = np.percentile(timings[key], [50,95])
                    frames.append(dict(scene=name, triangles=renderer.count,
                                       pose=p, angle_deg=360*p/args.poses, time=time,
                                       mode=mode if mode != "tess" else "tess4",
                                       gpu_ms=p50, gpu_p95_ms=p95, candidates=count,
                                       **stats, width=args.width, height=args.height,
                                       samples=args.samples, batch=args.batch, omega=.5,
                                       axis="y", fov=48, gpu=ctx.info["GL_RENDERER"],
                                       gl=ctx.info["GL_VERSION"]))
            if ctx.error != "GL_NO_ERROR":
                raise RuntimeError("OpenGL reported an error")
            print(name, renderer.count, "triangles measured", flush=True)
    finally:
        target.release()
        renderer.release()
        ctx.release()
    with args.output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=frames[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted(frames, key=lambda f:(f["scene"],f["triangles"],f["pose"],f["mode"])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--poses", type=int, default=9)
    parser.add_argument("--samples", type=int, default=15)
    parser.add_argument("--batch", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("rotation-study.csv"))
    args = parser.parse_args()
    if min(args.width, args.height, args.poses, args.samples, args.batch) <= 0:
        parser.error("All counts and dimensions must be positive")
    run(args)
