"""Optional silent comparison movie. Requires imageio-ffmpeg for H.264 encoding."""
from pathlib import Path

import imageio_ffmpeg
import moderngl as gl
import numpy as np
from PIL import Image, ImageDraw

from figure import font
from meshes import mesh
from renderer import Renderer, Target, View


WIDTH, HEIGHT, SIDE = 1536, 704, 480
LEFT = (30, 528, 1026)
FPS = 60
WHITE, MUTED, MINT = "#eaf1fa", "#aabdd3", "#66ebd8"


def frames():
    ctx = gl.create_standalone_context(require=450)
    renderer = Renderer(ctx)
    size = (SIDE, SIDE)
    vertex, curved, ref = (Target(ctx, size) for _ in range(3))
    dst = ctx.simple_framebuffer((WIDTH, SIDE))
    for scene, title in [("cube", "立方体"), ("triangle", "三角形"), ("knot", "三叶结")]:
        triangles = mesh(scene)
        renderer.set_mesh(triangles, scene)
        base = Image.new("RGB", (WIDTH, HEIGHT), "#0c1420")
        draw = ImageDraw.Draw(base)
        draw.text((30, 42), "过去光锥与运动中的网格", WHITE, font(31, True), "lm")
        draw.text((1506, 42), f"{title}   /   {len(triangles):,} 个三角形     ·     横向匀速  0.85 c     →",
                  MINT, font(22, False), "rm")
        for x, label in zip(LEFT, ("仅变换原顶点", "解析曲边光栅", "光线追踪基准")):
            draw.text((x, 107), label, WHITE, font(22, True), "lm")
        for i in range(4 * FPS):
            time = i / FPS - 2.0
            view = View.passing(.85, time)
            for target, mode in ((vertex, "vertex"), (curved, "curved"), (ref, "ray")):
                renderer.render(target, view, mode)
            for x, target in zip(LEFT, (vertex, curved, ref)):
                renderer.show(dst, (x, 0, SIDE, SIDE), target, ref, 0)
            frame = base.copy()
            draw = ImageDraw.Draw(frame)
            tiles = Image.frombytes("RGB", dst.size, dst.read(components=3))
            for x in LEFT:
                tile = tiles.crop((x, 0, x + SIDE, SIDE))
                frame.paste(tile.transpose(Image.Transpose.FLIP_TOP_BOTTOM), (x, 140))
            expected = ref.read()[..., 3] > 0
            for x, target in zip(LEFT, (vertex, curved)):
                count = np.count_nonzero((target.read()[..., 3] > 0) ^ expected)
                draw.text((x, 658), "与光追覆盖不同", MUTED, font(19, False), "lm")
                draw.text((x + SIDE, 658), f"{count:,} 像素", MINT, font(21, True), "rm")
            draw.text((LEFT[2], 658), "相机接收时刻", MUTED, font(19, False), "lm")
            draw.text((1506, 658), f"t = {time:+.2f}", WHITE, font(21, True), "rm")
            yield frame.tobytes()
    for obj in (dst, vertex, curved, ref, renderer, ctx):
        obj.release()


if __name__ == "__main__":
    writer = imageio_ffmpeg.write_frames(
        str(Path(__file__).with_name("motion.mp4")), (WIDTH, HEIGHT), fps=FPS,
        codec="libx264", output_params=["-crf", "17", "-movflags", "+faststart"], quality=None)
    writer.send(None)
    try:
        for data in frames():
            writer.send(data)
    finally:
        writer.close()
