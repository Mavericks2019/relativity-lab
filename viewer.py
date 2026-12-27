"""GPU comparison viewer. Launch with python viewer.py or pass an OBJ path."""
import argparse
from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path
from time import perf_counter, sleep

import glfw
import moderngl as gl
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from meshes import mesh
from benchmark import compare
from renderer import TIME_LIMIT, Renderer, Target, max_level, shader, start_time

WIDTH, HEIGHT = 1536, 888
PANEL, TOP = 480, 138
LEFTS = (30, 528, 1026)
TRACK_X, TRACK_Y, TRACK_RADIUS = 744, 810, 225
SCENES = {"cube": "立方体", "triangle": "三角形", "sphere": "球面",
          "knot": "三叶结", "dense": "高密度结"}
MODES = {"vertex": "仅原顶点", "tess": "硬件细分", "curved": "解析曲边",
         "interp": "插值误差界"}
BOUNDS = {
    "rectangle": "包围球 · 矩形",
    "hull": "包围球 · 六点凸包",
    "triangle": "直接三角形 · 六点凸包",
}
MOTIONS = {"linear": "匀速平移", "coordinate": "恒定坐标加速",
           "proper": "恒定固有加速", "spin": "定轴匀速旋转", "combined": "平移 + 旋转"}
PARAMETERS = {"linear": ("速度", "c"), "coordinate": ("坐标加速度", ""),
              "proper": ("中心固有加速度", ""), "spin": ("角速度", ""),
              "combined": ("共动系角速度", "")}
DESCRIPTIONS = {
    "linear": "沿运动方向发生长度收缩。相机在 t = 0 看到物体中心经过画面中央。",
    "proper": "固有加速度随位置变化以保持刚性。t = 0 时看到的中心瞬时静止。",
    "spin": "转轴通过中心，边缘线速度低于光速。角速度按每单位时间的弧度计。",
}
ACCENT, WHITE, MUTED = "#64e5d4", "#eaf1fa", "#99abc2"
BACKGROUND = "#111925"


@lru_cache(None)
def font(size, bold=False):
    for file in (("msyhbd.ttc" if bold else "msyh.ttc"), "NotoSansCJK-Regular.ttc",
                 "C:/Windows/Fonts/simhei.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(file, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


class Viewer:
    def __init__(self, window, args):
        self.win = window
        self.ctx = ctx = gl.create_context(require=450)
        self.renderer = Renderer(ctx)
        self.ui = ctx.texture((WIDTH, HEIGHT), 3)
        self.overlay = ctx.program(vertex_shader=shader("fullscreen.vert"),
                                   fragment_shader=shader("ui.frag"))
        self.background = ctx.vertex_array(self.overlay, [])
        self.scenes = dict(SCENES)
        if args.scene not in self.scenes:
            self.scenes[args.scene] = "OBJ"
        self.mode, self.level = args.mode, args.level
        self.bounds = args.bounds
        self.targets = []
        self.motion, self.axis, self.angle = args.motion, args.axis, args.angle
        self.drift = args.drift
        self.values = {}
        self.time = start_time(self.motion) if args.time is None else args.time
        self.play = args.play
        self.continuous = bool(args.measure)
        self.snapshot = bool(args.snapshot)
        self.comparing = args.compare
        self.timing = not args.no_timing
        self.queries = [(ctx.query(time=True), ctx.query(time=True)) for _ in range(3)]
        self.gpu_ms = None
        self.next_query = 0
        self.sample = 0
        self.grid = True
        self.buttons = []
        self.dragging = False
        self.load(args.scene)
        if args.value is not None:
            if not -self.maximum <= args.value <= self.maximum:
                raise ValueError(f"{self.motion} requires |value| <= {self.maximum:g} for {self.scene}")
            self.set_value(args.value)
        glfw.set_key_callback(window, self.key)
        glfw.set_mouse_button_callback(window, self.click)
        glfw.set_cursor_pos_callback(window, self.drag)

    def load(self, name):
        self.renderer.set_mesh(mesh(name), name)
        self.scene = name
        self.limit = max_level(self.renderer.count)
        self.level = min(self.level, self.limit)
        self.update_range()

    def update_range(self):
        # An imported mesh or a different spin axis can change the allowed range.
        self.maximum = self.renderer.limit(self.motion, self.axis)
        self.set_value(self.values.get(self.motion, self.renderer.default(self.motion, self.axis)))

    def set_value(self, value):
        self.value = self.values[self.motion] = min(self.maximum, max(-self.maximum, value))
        self.dirty = True

    @property
    def has_bounds_choice(self):
        # Zero acceleration uses the static renderer, with no moving bounds.
        return self.motion == "coordinate" and self.value != 0

    @property
    def raster_mode(self):
        if self.has_bounds_choice and self.mode == "curved":
            return self.bounds
        return self.mode

    def draw_ui(self):
        # Cached while playing. GPU timing labels are separate texture patches.
        bg = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
        draw = ImageDraw.Draw(bg)
        self.buttons.clear()

        def label(x, y, text, size=18, color=WHITE, bold=False, anchor="lm"):
            draw.text((x, y), text, font=font(size, bold), fill=color, anchor=anchor)

        def button(x, y, w, text, action, selected=False):
            box = (x, y-20, x+w, y+20)
            draw.rounded_rectangle(box, radius=8, fill="#164645" if selected else "#1b293a",
                                   outline="#3f9c96" if selected else "#304155")
            label(x+w//2, y-1, text, 17, ACCENT if selected else WHITE, selected, "mm")
            self.buttons.append((box, action))

        draw.line([(30, 80), (1506, 80)], "#2b3749", 1)
        draw.line([(30, 696), (1506, 696)], "#2b3749", 1)
        draw.polygon([(31, 27), (66, 27), (49, 58)], outline=ACCENT, width=3)
        draw.arc((31, 20, 66, 34), 0, 180, ACCENT, 2)
        label(82, 40, "过去光锥", 27, WHITE, True)
        label(215, 42, "相对论成像   /   c = 1", 17, MUTED)
        for i, (key, name) in enumerate(MOTIONS.items()):
            x = 410 + i*184
            active = self.motion == key
            if active:
                draw.rounded_rectangle((x, 11, x+176, 77), radius=9, fill="#152f38")
                draw.rectangle((x, 77, x+176, 80), fill=ACCENT)
            label(x+88, 42, f"{i+4}   {name}", 18, ACCENT if active else WHITE, active, "mm")
            self.buttons.append(((x, 11, x+176, 80), key))
        label(1505, 40, f"{self.renderer.count:,}  个三角形", 17, MUTED, anchor="rm")

        curved = "解析曲边" if self.motion == "linear" else "曲边求交"
        raster = curved if self.mode == "curved" else MODES[self.mode]
        if self.has_bounds_choice and self.mode == "curved":
            raster = BOUNDS[self.bounds]
        solver = {"linear": "直线求交", "coordinate": "二次求根",
                  "proper": "二次求根", "spin": "数值求根", "combined": "数值求根"}[self.motion]
        if self.value == 0:
            solver = "直线求交"
            if self.motion == "coordinate" and self.mode == "curved":
                raster = "静止 · 直边"
        third = ("同帧对比", "GPU 几何耗时与误差") if self.comparing else ("几何误差", "与光追逐像素比较")
        for i, (name, sub) in enumerate((("光锥光栅化", raster),
                                          ("BVH 光追", solver),
                                          third)):
            x = LEFTS[i]
            label(x, 110, f"0{i+1}", 17, ACCENT, True)
            label(x+36, 109, name, 21, WHITE, True)
            end = x + PANEL - (136 if i < 2 and self.timing else 0)
            label(end, 110, sub, 16, MUTED, anchor="rm")
        button(30, 658, 115, "仅原顶点", "vertex", self.mode == "vertex")
        button(154, 658, 38, "−", "less")
        button(197, 658, 139, f"每边 {self.level} 段", "tess", self.mode == "tess")
        button(341, 658, 38, "+", "more")
        button(388, 658, 122, curved, "curved", self.mode == "curved")
        button(518, 658, 122, "插值误差界", "interp", self.mode == "interp")
        button(650, 658, 122, "表面网格", "grid", self.grid)
        button(782, 658, 122, "GPU 计时", "timing", self.timing)
        button(914, 658, 216, "B   返回误差图" if self.comparing else "B   同帧对比",
               "compare", self.comparing)
        if self.comparing:
            label(1140, 657, "已暂停  ·  改变参数后重新测量，播放时回到误差图", 16, MUTED)
        else:
            for x, color, name in [(1026, "#ff3d75", "仅光栅"), (1150, "#19f5e0", "仅光追"),
                                   (1270, "#ffb32e", "越亮，表面位置偏差越大")]:
                draw.ellipse((x, 652, x+11, 663), fill=color)
                label(x+20, 657, name, 16)

        button(30, 736, 58, "−0.1", "earlier")
        clock = f"t = {self.time:+.2f}" if not self.play or self.snapshot else "播放中"
        label(147, 736, clock, 17, WHITE, anchor="mm")
        button(207, 736, 58, "+0.1", "later")
        spacing = 620 // len(self.scenes)
        for i, (key, text) in enumerate(self.scenes.items()):
            button(286+i*spacing, 736, spacing-10, text, key, self.scene == key)
        if self.has_bounds_choice:
            label(924, 735, "曲边候选区", 17, MUTED)
            button(990, 736, 82, "矩形", "rectangle", self.raster_mode == "rectangle")
            button(1080, 736, 160, "包围球 · 六点", "hull", self.raster_mode == "hull")
            button(1248, 736, 226, "直接三角形 · 六点", "triangle", self.raster_mode == "triangle")
            label(1535, 735, "H  循环", 16, MUTED, anchor="rm")
        elif self.motion == "coordinate":
            label(924, 735, "加速度为零，两个极限位置重合。调节加速度后可切换候选区。", 16, MUTED)
        elif self.motion == "combined":
            label(924, 735, "沿 X 轴平移", 17, MUTED)
            button(1036, 736, 39, "−", "drift_down")
            label(1132, 735, f"{self.drift:+.2f} c", 20, ACCENT, True, "mm")
            button(1189, 736, 39, "+", "drift_up")
            label(1506, 735, "角速度在平移共动系中测量", 16, MUTED, anchor="rm")
        else:
            label(924, 735, DESCRIPTIONS[self.motion], 16, MUTED)

        cx, cy, radius = TRACK_X, TRACK_Y, TRACK_RADIUS
        button(30, cy, 114, "暂停" if self.play else "播放", "play", self.play)
        button(154, cy, 111, "回到中心", "reset")
        param, unit = PARAMETERS[self.motion]
        label(286, cy, param, 17, MUTED)
        precision = 2 if self.motion == "linear" else 3
        label(493, cy-1, f"{self.value:+.{precision}f} {unit}".strip(), 21, ACCENT, True, "rm")
        draw.line([(cx-radius, cy), (cx+radius, cy)], "#35465d", 6)
        handle = cx + round(radius * self.value / self.maximum)
        draw.line([(cx, cy), (handle, cy)], ACCENT, 6)
        draw.ellipse((handle-9, cy-9, handle+9, cy+9), fill=WHITE)
        for n in (-1, 0, 1):
            value = f"{n*self.maximum:+.{precision}f}" if n else "0"
            label(cx + n*radius, cy+31, value, 14, MUTED, anchor="mm")
        if self.motion == "linear":
            label(1026, cy, "运动方向", 17, MUTED)
            for i, (angle, name) in enumerate(((0, "横向"), (30, "+30°"), (-30, "−30°"))):
                button(1118+i*100, cy, 90, name, angle, self.angle == angle)
        elif self.motion in ("spin", "combined"):
            label(1026, cy, "旋转轴", 17, MUTED)
            for i, axis in enumerate("xyz"):
                button(1118+i*100, cy, 90, axis.upper(), axis, self.axis == axis)
        else:
            label(1026, cy, "加速方向", 17, MUTED)
            button(1118, cy, 140, "沿 −X", "negative", self.value < 0)
            button(1268, cy, 140, "沿 +X", "positive", self.value > 0)
        button(1418, cy, 88, "停转" if self.motion == "combined" else "静止", "stop", self.value == 0)
        label(30, 861, "空格 播放或暂停     ← → 调参     [ ] 时间步进     R 居中     Esc 退出", 14, MUTED)
        if self.motion == "coordinate":
            label(800, 861, "各点的坐标加速度相同，t = 0 时看到的中心瞬时静止。", 14, MUTED, anchor="mm")
        hint = "Shift + ← → 调平移速度     Shift + 0 停平移     0 停转" if self.motion == "combined" else "0 静止"
        if self.has_bounds_choice:
            hint += "     H 循环候选区"
        label(1506, 861, f"1 / 2 / 3 / I 切换光栅算法     G 网格     T 计时     {hint}", 14, MUTED, anchor="rm")
        self.ui.write(bg.tobytes())
        self.dirty = False

    def act(self, action):
        if action in self.scenes:
            if action != self.scene:
                self.load(action)
                self.time = start_time(self.motion)
        elif action in MOTIONS:
            if action != self.motion:
                self.motion = action
                self.time = start_time(action)
                self.update_range()
        elif action in MODES:
            self.mode = action
        elif action in BOUNDS and self.has_bounds_choice:
            self.bounds = action
            self.mode = "curved"
        elif action in ("less", "more"):
            n = self.level * 2 if action == "more" else self.level // 2
            self.level = min(self.limit, max(2, n))
            self.mode = "tess"
        elif action == "play":
            self.play = not self.play
            self.comparing = False
        elif action == "compare":
            self.comparing = not self.comparing
            self.play = False
        elif action == "reset":
            self.time = 0.0
            self.play = False
        elif action in ("earlier", "later"):
            self.time = round(self.time + (.1 if action == "later" else -.1), 6)
            if self.motion != "spin":
                self.time = min(TIME_LIMIT, max(-TIME_LIMIT, self.time))
            self.play = False
        elif action == "stop":
            self.set_value(0.0)
        elif action in ("drift_up", "drift_down"):
            self.adjust_drift(.05 if action == "drift_up" else -.05)
        elif action == "grid":
            self.grid = not self.grid
        elif action == "timing":
            self.timing = not self.timing
        elif action in ("x", "y", "z"):
            self.axis = action
            self.update_range()
        elif action in ("negative", "positive"):
            magnitude = abs(self.value) or self.renderer.default(self.motion, self.axis)
            self.set_value(-magnitude if action == "negative" else magnitude)
        elif isinstance(action, int):
            self.angle = action
        self.dirty = True

    def adjust_drift(self, delta):
        limit = self.renderer.limit("linear")
        self.drift = min(limit, max(-limit, round(self.drift + delta, 2)))
        self.dirty = True

    def key(self, window, key, scancode, action, mods):
        if action == glfw.RELEASE:
            return
        if key == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(window, True)
        elif self.motion == "combined" and mods & glfw.MOD_SHIFT and key in (glfw.KEY_LEFT, glfw.KEY_RIGHT, glfw.KEY_0):
            self.adjust_drift({glfw.KEY_LEFT: -.01, glfw.KEY_RIGHT: .01, glfw.KEY_0: -self.drift}[key])
        elif key in (glfw.KEY_RIGHT, glfw.KEY_LEFT):
            step = .01 if self.motion == "linear" else max(.001, round(self.maximum / 100, 3))
            self.set_value(round(self.value + (step if key == glfw.KEY_RIGHT else -step), 3))
        elif action == glfw.PRESS and key == glfw.KEY_H and self.has_bounds_choice:
            order = ("triangle", "hull", "rectangle")
            self.act(order[(order.index(self.bounds) + 1) % len(order)])
        elif action == glfw.PRESS:
            keys = {glfw.KEY_SPACE: "play", glfw.KEY_R: "reset", glfw.KEY_G: "grid",
                    glfw.KEY_T: "timing", glfw.KEY_B: "compare",
                    glfw.KEY_LEFT_BRACKET: "earlier", glfw.KEY_RIGHT_BRACKET: "later",
                    glfw.KEY_1: "vertex", glfw.KEY_2: "tess", glfw.KEY_3: "curved",
                    glfw.KEY_I: "interp",
                    glfw.KEY_4: "linear", glfw.KEY_5: "coordinate",
                    glfw.KEY_6: "proper", glfw.KEY_7: "spin",
                    glfw.KEY_8: "combined",
                    glfw.KEY_MINUS: "less", glfw.KEY_EQUAL: "more", glfw.KEY_0: "stop"}
            if key in keys:
                self.act(keys[key])

    def click(self, window, button, action, mods):
        if button != glfw.MOUSE_BUTTON_LEFT:
            return
        if self.dragging:
            self.dirty = True
        self.dragging = False
        if action != glfw.PRESS:
            return
        w, h = glfw.get_window_size(window)
        mx, my = glfw.get_cursor_pos(window)
        ox, oy, _, _, scale = self.layout(w, h)
        x, y = (mx - ox) / scale, (my - oy) / scale
        if x < 0 or y < 0 or x > WIDTH or y > HEIGHT:
            return
        if abs(x - TRACK_X) <= TRACK_RADIUS + 12 and TRACK_Y-21 <= y <= TRACK_Y+40:
            self.dragging = True
            self.drag(window, mx, my)
        else:
            for (x0, y0, x1, y1), key in self.buttons:
                if x0 <= x <= x1 and y0 <= y <= y1:
                    self.act(key)
                    break

    def drag(self, window, x, y):
        if self.dragging:
            ww, wh = glfw.get_window_size(window)
            ox, oy, _, _, scale = self.layout(ww, wh)
            dx = (x - ox) / scale - TRACK_X
            precision = 2 if self.motion == "linear" else 3
            self.set_value(round(dx * self.maximum / TRACK_RADIUS, precision))

    @staticmethod
    def layout(width, height):
        """Fit the fixed design canvas without stretching it when maximized."""
        scale = min(width / WIDTH, height / HEIGHT)
        content_w, content_h = round(WIDTH * scale), round(HEIGHT * scale)
        origin_x = (width - content_w) // 2
        origin_y = (height - content_h) // 2
        return origin_x, origin_y, content_w, content_h, scale

    def show_comparison(self, view):
        """Freeze a common camera pose; exclude readbacks and UI from GPU times."""
        ras, ref = self.targets
        rows = compare(self.renderer, ras, view, [self.level],
                       include_bounds=self.has_bounds_choice,
                       include_interp=True)
        # Comparison passes reused the raster target. Restore the selected pair.
        self.renderer.render(ras, view, self.raster_mode, self.level)
        self.renderer.render(ref, view, "ray")
        by_name = {row['mode']: row for row in rows}
        current = f"tess{self.level}" if self.mode=="tess" else self.raster_mode
        if self.timing:
            self.write_times([by_name[current]["gpu_ms"], by_name["ray"]["gpu_ms"]])
        panel = Image.new("RGB", (PANEL, PANEL), "#0d1725")
        draw = ImageDraw.Draw(panel)

        def label(x, y, text, size=16, color=WHITE, bold=False, anchor="lm"):
            draw.text((x, y), text, font=font(size, bold), fill=color, anchor=anchor)

        label(18, 28, f"{ras.size[0]} × {ras.size[1]}   /   t = {self.time:+.2f}", 17, WHITE, True)
        label(460, 28, "7 批 × 3 次取中位数", 15, MUTED, anchor="rm")
        label(18, 77, "算法", 16, MUTED)
        for x, heading in [(237,"耗时 ms"),(346,"覆盖差 px"),(460,"位置差 P99")]:
            label(x, 77, heading, 16, MUTED, anchor="rm")
        levels = [("vertex","仅原顶点"),(f"tess{self.level}", f"每边 {self.level} 段")]
        if self.has_bounds_choice:
            levels.extend([("curved", "曲边 · 包围球矩形"),
                           ("hull", "曲边 · 包围球六点"),
                           ("triangle", "曲边 · 直接三角形"),
                           ("interp", "曲边 · 插值误差界")])
        else:
            levels.append(("curved", "静止 · 直边" if self.motion == "coordinate" else "曲边求交"))
            levels.append(("interp", "曲边 · 插值误差界"))
        levels.append(("ray","BVH 光追"))
        longest = max(row["gpu_ms"] for row in rows) or 1
        for i, (key, name) in enumerate(levels):
            row = by_name[key]
            # Seven rows fit in the 480 px comparison panel with the generic
            # interpolation-bound candidate included.
            y = 119 + (40 if self.has_bounds_choice else 56)*i
            color = ACCENT if current == key else WHITE
            label(18, y, name, 17, color, current == key)
            label(237, y, f"{row['gpu_ms']:.4f}", 17, color, anchor="rm")
            label(346, y, "基准" if key=="ray" else f"{row['xor_px']:,}", 17, color, anchor="rm")
            val = row['xyz_p99']
            label(460, y, "—" if key=="ray" or not np.isfinite(val) else f"{val:.3g}",
                  17, color, anchor="rm")
            draw.line((18,y+24,460,y+24), "#26394e", 5)
            draw.line((18,y+24,18+442*row['gpu_ms']/longest,y+24),
                      ACCENT if current==key else "#699ace", 5)
        draw.line((18,382,462,382), "#2b3749")
        label(18, 412, "覆盖差统计两种算法中仅有一方命中的像素。", 16, MUTED)
        label(18, 445, "位置差取共同命中点的模型坐标距离第 99 百分位。", 16, MUTED)
        self.ui.write(panel.tobytes(), viewport=(LEFTS[2], TOP, PANEL, PANEL))

    def draw_geometry(self, view):
        ras, ref = self.targets
        if self.comparing and not self.dragging:
            self.show_comparison(view)
            return

        def pair(queries=(nullcontext(), nullcontext())):
            with queries[0]:
                self.renderer.render(ras, view, self.raster_mode, self.level)
            with queries[1]:
                self.renderer.render(ref, view, "ray")

        if not self.timing or self.dragging:
            pair()
            return

        if self.snapshot or not (self.play or self.continuous):
            # Static views have no subsequent frames to collect pending results.
            pair()  # Warm up any newly selected shader.
            for queries in self.queries:
                pair(queries)
        elif perf_counter() >= self.next_query:
            # Sample three ordinary frames. Wait two more frames before reading
            # GL_TIME_ELAPSED, avoiding synchronization in the hot path.
            n = len(self.queries)
            if self.sample < n:
                pair(self.queries[self.sample])
            else:
                pair()
            self.sample += 1
            if self.sample < n + 2:
                return
        else:
            pair()
            return

        times = [[q.elapsed / 1e6 for q in queries] for queries in self.queries]
        self.write_times(np.median(times, axis=0))
        self.next_query = perf_counter() + .5
        self.sample = 0

    def write_times(self, times):
        self.gpu_ms = times
        for x, ms in zip(LEFTS, self.gpu_ms):
            patch = Image.new("RGB", (125, 36), BACKGROUND)
            draw = ImageDraw.Draw(patch)
            draw.text((124, 18), f"{ms:.3f} ms", font=font(18, True), fill=ACCENT, anchor="rm")
            self.ui.write(patch.tobytes(), viewport=(x + PANEL - 125, 92, *patch.size))

    def draw(self, dt):
        ctx = self.ctx
        w, h = glfw.get_framebuffer_size(self.win)
        ox, oy, cw, ch, scale = self.layout(w, h)
        side = max(1, round(PANEL * scale))
        if not self.targets or self.targets[0].size != (side, side):
            for target in self.targets:
                target.release()
            self.targets = [Target(ctx, (side, side)) for _ in range(2)]
            self.dirty = True
        redraw = self.dirty or self.play or self.continuous
        if self.dirty:
            self.sample = self.next_query = 0
            self.gpu_ms = None
            self.draw_ui()
        if self.play:
            self.time += dt
            if self.motion != "spin":
                self.time = (self.time + TIME_LIMIT) % (2 * TIME_LIMIT) - TIME_LIMIT
        if redraw:
            view = self.renderer.view(self.motion, self.value, self.time, self.angle, self.axis, self.drift)
            self.draw_geometry(view)
        ras, ref = self.targets
        ctx.screen.use()
        ctx.screen.clear(0.067, 0.098, 0.145, 1.0)
        ctx.viewport = (ox, oy, cw, ch)
        self.ui.use(0)
        self.overlay["viewport"].value = (cw, ch)
        self.overlay["origin"].value = (ox, oy)
        self.background.render(vertices=3)
        for i, x in enumerate(LEFTS):
            if i == 2 and self.comparing and not self.dragging:
                break
            rect = (ox + round(x*scale), oy + ch-round(TOP*scale)-side, side, side)
            self.renderer.show(ctx.screen, rect, ras, ref, i, self.grid)

    def run(self, args):
        start = last = tick = deadline = perf_counter()
        period = 1 / args.fps if args.fps else 0
        measured = None
        previous = start
        durations = []
        active = []
        frames = 0
        while not glfw.window_should_close(self.win):
            begin = perf_counter()
            glfw.poll_events()
            if min(glfw.get_framebuffer_size(self.win)) <= 0:
                glfw.wait_events_timeout(.1)
                last = perf_counter()
                continue
            now = perf_counter()
            self.draw(now - last)
            last = now
            if args.snapshot:
                size = glfw.get_framebuffer_size(self.win)
                raw = self.ctx.screen.read(viewport=(0, 0, *size), components=3, alignment=1)
                Image.frombytes("RGB", size, raw).transpose(Image.Transpose.FLIP_TOP_BOTTOM).save(args.snapshot)
                break
            glfw.swap_buffers(self.win)
            if args.measure:
                # Do not credit the CPU for frames still in the GPU queue.
                self.ctx.finish()
            ready = perf_counter()
            frames += 1
            if now-tick >= .5:
                title = (f"过去光锥   /   {MOTIONS[self.motion]}   /   {frames / (now-tick):.1f} FPS   /   "
                         f"{self.targets[0].size[0]} px × 3   /   t = {self.time:+.2f}")
                glfw.set_window_title(self.win, title)
                frames, tick = 0, now
            # Some compositors ignore the requested swap interval.
            if period:
                deadline = max(deadline + period, ready)
                remaining = deadline - perf_counter()
                if remaining > 0:
                    sleep(remaining)
            if args.measure and begin-start >= 1.0:
                end = perf_counter()
                if measured is None:
                    measured = previous = begin
                durations.append(end - previous)
                previous = end
                active.append(ready - begin)
                if end - measured >= args.measure:
                    print(self.ctx.info["GL_RENDERER"], glfw.get_framebuffer_size(self.win),
                          "panel", self.targets[0].size, self.scene, self.motion, self.raster_mode,
                          f"{len(durations)} frames, {1/np.mean(durations):.1f} fps,"
                          f" p95 {1000*np.percentile(durations, 95):.3f} ms,"
                          f" p95 before cap {1000*np.percentile(active, 95):.3f} ms")
                    break
            if not self.play and not args.measure:
                # A paused comparison has no changing pixels. Let the GPU idle.
                glfw.set_window_title(self.win, f"过去光锥   /   {MOTIONS[self.motion]}   /   已暂停   /   t = {self.time:+.2f}")
                glfw.wait_events()
                last = tick = deadline = perf_counter()
                frames = 0
        self.renderer.release()
        for resource in [*self.targets, self.background, self.overlay, self.ui]:
            resource.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", nargs="?", default="cube", help="cube, triangle, sphere, knot, dense or .obj")
    parser.add_argument("--motion", choices=MOTIONS, default="linear")
    parser.add_argument("--value", "--speed", type=float, help="Signed velocity, acceleration or angular velocity")
    parser.add_argument("--drift", type=float, default=.6, help="Combined motion: X velocity in units of c")
    parser.add_argument("--axis", choices=("x", "y", "z"), default="y", help="Spin axis")
    parser.add_argument("--angle", type=int, choices=(0, 30, -30), default=0, help="Linear motion angle in degrees")
    parser.add_argument("--time", type=float, help="Reception time in [-2.5, 2.5], unrestricted for spin")
    parser.add_argument("--no-timing", action="store_true", help="Disable GPU pass timers")
    parser.add_argument("--compare", action="store_true", help="Pause and compare all applicable methods")
    parser.add_argument("--mode", choices=MODES, default="curved")
    parser.add_argument("--bounds", choices=tuple(BOUNDS), default="triangle",
                        help="Coordinate acceleration candidate bound: triangle, hull or rectangle (H cycles)")
    parser.add_argument("--level", type=int, default=8)
    parser.add_argument("--fps", type=int, default=120, help="Frame rate cap (0 for uncapped)")
    parser.add_argument("--panel", type=int, default=PANEL, help="Preferred square panel size in pixels")
    parser.add_argument("--play", action="store_true")
    parser.add_argument("--measure", type=float, metavar="SECONDS", help="Measure the whole window, then exit")
    parser.add_argument("--snapshot", type=Path, help="Save one frame and exit")
    args = parser.parse_args()
    if args.compare and (args.play or args.measure):
        parser.error("--compare is for paused frames. Use --measure for continuous playback.")
    if not 1 <= args.level <= 64:
        parser.error("Use 1 <= level <= 64")
    if args.time is not None and (not np.isfinite(args.time) or
                                  (args.motion != "spin" and abs(args.time) > TIME_LIMIT)):
        parser.error("Use finite time in [-2.5, 2.5] unless spinning in place")
    if not -.98 <= args.drift <= .98:
        parser.error("Use -0.98 <= drift <= 0.98")
    if args.fps < 0 or args.panel < 240 or (args.measure is not None and args.measure <= 0):
        parser.error("Require fps >= 0, panel >= 240 and a positive measurement duration")
    if not glfw.init():
        raise RuntimeError("GLFW initialization failed")
    try:
        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 4)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 5)
        glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
        glfw.window_hint(glfw.VISIBLE, not bool(args.snapshot))
        _, _, width, height = glfw.get_monitor_workarea(glfw.get_primary_monitor())
        scale = min(args.panel/PANEL, width*.95/WIDTH, (height - 80)/HEIGHT)
        win = glfw.create_window(round(WIDTH*scale), round(HEIGHT*scale), "过去光锥", None, None)
        if not win:
            raise RuntimeError("An OpenGL 4.5 capable driver is required")
        glfw.set_window_aspect_ratio(win, WIDTH, HEIGHT)
        glfw.make_context_current(win)
        glfw.swap_interval(1 if args.fps else 0)
        try:
            viewer = Viewer(win, args)
        except ValueError as exc:
            parser.error(str(exc))
        viewer.run(args)
    finally:
        glfw.terminate()


if __name__ == "__main__":
    main()
