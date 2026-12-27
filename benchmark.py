"""Measure GPU geometry times and compare binary coverage and surface positions."""
import argparse
import csv
from pathlib import Path

import moderngl as gl
import numpy as np

from meshes import mesh
from renderer import MOTIONS, Renderer, Target, max_level, start_time


def differences(candidate, reference):
    a, b = candidate[..., 3] > 0, reference[..., 3] > 0
    both = a & b
    xor = np.count_nonzero(a ^ b)
    union = np.count_nonzero(a | b)
    if both.any():
        delta = candidate[both] - reference[both]
        position = np.linalg.norm(delta[:, :3], axis=1)
        z = np.abs(delta[:, 3])
        p99, z99, worst = np.percentile(position, 99), np.percentile(z, 99), position.max()
        bad = np.count_nonzero(position > 1e-3)
    else:
        p99 = z99 = worst = float("nan")
        bad = 0
    return dict(reference_px=int(b.sum()), xor_px=xor, xor_pct=100*xor/max(union, 1),
                xyz_p99=float(p99), depth_p99=float(z99), xyz_max=float(worst),
                common_over_1e_3=bad)


def measure(renderer, target, view, methods, samples, batch):
    """Round-robin GPU queries. Synchronize only when reading a batch of queries."""
    timings = {key: [] for key in methods}
    queries = {key: renderer.ctx.query(time=True) for key in methods}
    for i in range(samples + 5):
        start = i % len(methods)
        for key in methods[start:] + methods[:start]:
            with queries[key]:
                for _ in range(batch):
                    renderer.render(target, view, *key)
        for key in methods:
            ms = queries[key].elapsed / (batch * 1e6)
            if i >= 5:
                timings[key].append(ms)
    return timings


def compare(renderer, target, view, levels, samples=7, batch=3, *,
            include_hull=False, include_bounds=False, include_interp=False):
    """One pose for all methods. Keep mask/depth readbacks outside timers."""
    methods = [("ray", 1), ("vertex", 1)] + [("tess", n) for n in levels] + [("curved", 1)]
    if (include_hull or include_bounds) and view.motion == "coordinate":
        methods.append(("hull", 1))
    if include_bounds and view.motion == "coordinate":
        methods.append(("triangle", 1))
    if include_interp:
        methods.append(("interp", 1))
    timings = measure(renderer, target, view, methods, samples, batch)
    renderer.render(target, view, "ray")
    ref = target.read()
    rows = []
    for mode, level in methods:
        name = mode if mode != "tess" else f"tess{level}"
        p50, p95 = np.percentile(timings[mode, level], [50, 95])
        if mode == "ray":
            metrics = dict(reference_px=int((ref[...,3]>0).sum()), xor_px=0, xor_pct=0.,
                           xyz_p99=0., depth_p99=0., xyz_max=0., common_over_1e_3=0)
        else:
            renderer.render(target, view, mode, level)
            metrics = differences(target.read(), ref)
        rows.append(dict(mode=name, gpu_ms=round(float(p50), 6),
                         gpu_p95_ms=round(float(p95), 6), **metrics))
    return rows


def run(args):
    ctx = gl.create_standalone_context(require=450)
    renderer = Renderer(ctx)
    motions = MOTIONS if "all" in args.motions else args.motions
    gpu = ctx.info["GL_RENDERER"]
    size = args.width, args.height
    print(gpu, ctx.info["GL_VERSION"], size)
    print("motion     scene      tris   path       GPU ms   p95 ms    XOR px   XOR %    |dq| p99    |dz| p99")
    target = Target(ctx, size)
    rows = []
    for scene in args.scenes:
        renderer.set_mesh(mesh(scene), scene)
        levels = [n for n in args.levels if n <= max_level(renderer.count)]
        for motion in motions:
            value = args.value if args.value is not None else renderer.default(motion, args.axis)
            times = args.times or [start_time(motion)]
            for t in times:
                view = renderer.view(motion, value, t, args.angle, args.axis, args.drift)
                for metrics in compare(renderer, target, view, levels, args.samples, args.batch,
                                       include_hull=args.include_hull,
                                       include_bounds=args.include_bounds,
                                       include_interp=args.include_interp):
                    row = dict(scene=scene, triangles=renderer.count, motion=motion, **metrics,
                               width=size[0], height=size[1], time=t, value=value,
                               beta=value if motion=="linear" else args.drift if motion=="combined" else 0.,
                               axis=args.axis if motion in ("combined","spin") else "",
                               angle=args.angle if motion=="linear" else 0, samples=args.samples,
                               batch=args.batch, gpu=gpu, gl=ctx.info["GL_VERSION"])
                    rows.append(row)
                    print(f"{motion:10} {scene:9} {renderer.count:5}   {row['mode']:7}"
                          f" {row['gpu_ms']:9.4f} {row['gpu_p95_ms']:8.4f}"
                          f" {row['xor_px']:9} {row['xor_pct']:7.3f} {row['xyz_p99']:11.3g}"
                          f" {row['depth_p99']:11.3g}", flush=True)
    default = "benchmark.csv" if motions == ["linear"] else "motion-benchmark.csv"
    with (args.output or Path(default)).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    target.release()
    renderer.release()
    ctx.release()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--height", type=int, default=1080)
    p.add_argument("--motions", nargs="+", choices=(*MOTIONS, "all"), default=["linear"])
    p.add_argument("--include-hull", action="store_true",
                   help="Also measure the two-snapshot hull for nonzero coordinate acceleration")
    p.add_argument("--include-bounds", action="store_true",
                   help="Measure rectangle, sphere six-point and direct triangle six-point bounds")
    p.add_argument("--include-interp", action="store_true",
                   help="Measure the generic linear-interpolation error-bound candidate")
    p.add_argument("--value", "--speed", type=float, help="Signed model parameter")
    p.add_argument("--times", nargs="+", type=float, help="Reception times in [-2.5,2.5]")
    p.add_argument("--axis", choices=("x","y","z"), default="y")
    p.add_argument("--drift", type=float, default=.6)
    p.add_argument("--levels", nargs="+", type=int, default=[2,4,8,16,32,64])
    p.add_argument("--angle", type=float, default=0.)
    p.add_argument("--samples", type=int, default=31)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--scenes", nargs="+", default=["triangle", "cube", "sphere", "knot", "dense"])
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if min(args.width, args.height, args.batch, args.samples) < 1:
        p.error("Dimensions, samples and batch must be positive")
    if min(args.levels)<1 or max(args.levels)>64 or not abs(args.drift)<=.98:
        p.error("Use levels in 1..64 and a subluminal drift in [-0.98,0.98]")
    run(args)
