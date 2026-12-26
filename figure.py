"""Render a full-resolution GPU comparison and annotate it with benchmark.csv."""
import argparse
import csv
from functools import lru_cache
from pathlib import Path

import moderngl as gl
from PIL import Image, ImageDraw, ImageFont

from meshes import mesh
from renderer import MOTIONS, Renderer, Target, View, start_time


ROOT = Path(__file__).resolve().parent
SIZE = (1920, 1080)
SIDE = 370
METHODS = ("vertex", "tess8", "curved")


def render_panels(motions=False):
    """Read back the viewer's own full-size color and error passes, then crop."""
    ctx = gl.create_standalone_context(require=450)
    renderer = Renderer(ctx)
    renderer.set_mesh(mesh("cube"), "cube")
    ref, ras = Target(ctx, SIZE), Target(ctx, SIZE)
    dst = ctx.simple_framebuffer(SIZE)

    def image(panel):
        renderer.show(dst, (0, 0, *SIZE), ras, ref, panel)
        rgb = Image.frombytes("RGB", SIZE, dst.read(components=3))
        w, h = SIZE
        square = rgb.crop(((w - h) // 2, 0, (w + h) // 2, h))
        return square.transpose(Image.Transpose.FLIP_TOP_BOTTOM).resize(
            (SIDE, SIDE), Image.Resampling.LANCZOS)

    images = {}
    try:
        if motions:
            for motion in MOTIONS:
                view = renderer.view(motion, time=start_time(motion))
                renderer.render(ref, view, "ray")
                reference = ref.read()[..., 3] > 0
                for mode in ("vertex", "tess", "curved"):
                    renderer.render(ras, view, mode, 8)
                    xor = int(((ras.read()[..., 3] > 0) ^ reference).sum())
                    images[motion, mode] = image(0), xor
            return images
        renderer.render(ras, View.passing(0), "ray")
        view = View.passing(0.85)
        renderer.render(ref, view, "ray")
        images["static"] = image(0)
        images["ray"] = image(1)
        for key in METHODS:
            renderer.render(ras, view, "tess" if key == "tess8" else key, 8)
            images[key] = image(0)
            images[key + "_error"] = image(2)
    finally:
        dst.release()
        ref.release()
        ras.release()
        renderer.release()
        ctx.release()
    return images


@lru_cache(None)
def font(size, bold):
    for name in (("msyhbd.ttc", "NotoSansCJK-Bold.ttc") if bold else
                 ("msyh.ttc", "NotoSansCJK-Regular.ttc")):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    raise OSError("Install Microsoft YaHei or Noto Sans CJK to draw the Chinese labels.")


def make_figure():
    with (ROOT / "benchmark.csv").open(encoding="utf-8") as source:
        stats = {r["mode"]: r for r in csv.DictReader(source)
                 if r["scene"] == "cube" and (int(r["width"]), int(r["height"])) == SIZE
                 and float(r["beta"]) == 0.85 and float(r["angle"]) == 0}
    if not all(k in stats for k in ("ray", *METHODS)):
        raise ValueError("Run benchmark.py with default settings before making this figure.")
    images = render_panels()
    canvas = Image.new("RGB", (1600, 936), "#080f1b")
    draw = ImageDraw.Draw(canvas)
    white, muted, cyan = "#edf5ff", "#aabdd3", "#79e1e0"

    def text(x, y, title, size=19, color=white, bold=False, anchor="lm"):
        draw.text((x, y), title, font=font(size, bold), fill=color, anchor=anchor)

    def panel(key, col, row):
        x, y = 36 + col * (SIDE + 16), 98 + row * (SIDE + 16)
        canvas.paste(images[key], (x, y))
        return x + 18, y + 30

    def timing(key):
        return f"{float(stats[key]['gpu_ms']):.3f} ms"

    text(36, 48, "Past-light-cone rasterization and ray tracing", 36, bold=True)
    text(1564, 50, "Cube side 2.1     /     transverse speed 0.85 c     /     12 triangles     /     1920 x 1080", 22,
         muted, anchor="rm")
    x, y = panel("static", 0, 0)
    text(x, y, "Ray tracing at rest", 22, bold=True)
    x, y = panel("ray", 0, 1)
    text(x, y, "Moving ray-tracing reference", 22, bold=True)
    text(x + SIDE - 36, y, timing("ray"), 20, cyan, anchor="rm")
    for col, (key, label) in enumerate(zip(METHODS, (
            "Vertex transform only", "Hardware tessellation, 8 per edge", "Analytic curved raster")), start=1):
        x, y = panel(key, col, 0)
        text(x, y, label, 22, bold=True)
        text(x + SIDE - 36, y, timing(key), 20, cyan, anchor="rm")
        x, y = panel(key + "_error", col, 1)
        text(x, y, "Coverage difference", 22, bold=True)
        text(x + SIDE - 36, y, f"{int(stats[key]['xor_px']):,} pixels", 22, bold=True, anchor="rm")
        text(x, y + 31, "Rest-frame position error P99", 17, muted)
        text(x + SIDE - 36, y + 31, f"{float(stats[key]['xyz_p99']):.3g}", 17, muted, anchor="rm")

    gpu = stats["ray"]["gpu"].split("/")[0].replace("NVIDIA GeForce ", "")
    text(36, 894, f"{gpu}  ·  median GPU geometry time", 18, muted)
    text(440, 894, "Compared with moving ray tracing", 19)
    for x, fill, label in [(620, "#ff3d75", "Raster-only coverage"), (780, "#1af5e0", "Ray-only coverage")]:
        draw.rectangle((x, 887, x + 14, 901), fill)
        text(x + 25, 894, label, 18, muted)
    text(956, 894, "Position error in common coverage", 18, muted)
    # Same squared, log-scaled transfer function as show.frag.
    text(1170, 894, "≤ 0.00001", 18)
    for i in range(190):
        color = tuple(round(a + (b-a) * (i / 189)**2)
                      for a, b in zip((28, 43, 61), (255, 179, 46)))
        draw.line((1275+i, 887, 1275+i, 901), color)
    text(1480, 894, "≥ 0.1", 18)
    canvas.save(ROOT / "comparison.png")


def motion_figure():
    """Show the original vertex approximation and the per-fragment solution."""
    images = render_panels(motions=True)
    canvas = Image.new("RGB", (1690, 885), "#0a1220")
    draw = ImageDraw.Draw(canvas)
    white, muted, cyan = "#edf5ff", "#aabdd3", "#64e5d4"

    def text(x, y, s, size=19, color=white, bold=False, anchor="lm"):
        draw.text((x, y), s, font=font(size, bold), fill=color, anchor=anchor)

    text(32, 46, "Cube on the past light cone", 34, bold=True)
    text(1658, 49, "1920 x 1080   /   12 triangles   /   same reception time per column   /   coverage difference versus BVH",
         20, muted, anchor="rm")
    draw.line((32, 89, 1658, 89), "#2e4054", 2)
    for y, label, sub in [(291, "Vertex-only", "straight edges"), (618, "Curved", "per pixel")]:
        text(32, y, label, 22, bold=True)
        text(32, y+34, sub, 17, muted)
    text(32, 811, "Tessellation 8", 20, bold=True)
    text(32, 848, "Coverage difference", 17, muted)
    for i, motion in enumerate(MOTIONS):
        x = 164 + i*302
        label = ("Uniform translation", "Coordinate acceleration", "Proper acceleration", "Steady rotation", "Translation + rotation")[i]
        text(x, 125, f"{i+4}   {label}", 16, white, True)
        text(x+283, 125, f"t = {start_time(motion):.1f}", 14, muted, anchor="rm")
        for mode, y in [("vertex", 151), ("curved", 478)]:
            img, xor = images[motion, mode]
            canvas.paste(img.resize((284, 284), Image.Resampling.LANCZOS), (x, y))
            text(x+142, y+302, f"coverage diff   {xor:,} px", 18, cyan if not xor else muted,
                 anchor="mm")
        draw.line((x, 804, x+284, 804), "#2e4054", 1)
        text(x+142, 838, f"{images[motion, 'tess'][1]:,} px", 20, anchor="mm")
    canvas.save(ROOT / "motion-comparison.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motions", action="store_true", help="Render all five motions")
    if parser.parse_args().motions:
        motion_figure()
    else:
        make_figure()
