"""Shared GPU paths for the interactive viewer, offline checks and timings."""
from dataclasses import dataclass
from math import cos, sin, radians, tan, sqrt, hypot, floor, isfinite, remainder, tau
from pathlib import Path

import moderngl as gl
import numpy as np

from ray import RayMesh


SHADERS = Path(__file__).resolve().parent / "shaders"
MOTIONS = ("linear", "coordinate", "proper", "spin", "combined")
AXES = {"x": (1., 0., 0.), "y": (0., 1., 0.), "z": (0., 0., 1.)}
DISTANCE = 4.6
TIME_LIMIT = 2.5


def start_time(motion):
    # At the reference emission epoch the translating accelerators are at rest.
    return .6 if motion in ("coordinate", "proper") else 0.


def shader(filename, motion="linear", *, hull=False, triangle=False, interpolation=False):
    prefix = "#version 450 core\n"
    if hull:
        prefix += "#define SIX_POINT_HULL\n"
    if triangle:
        prefix += "#define DIRECT_TRIANGLE_TIMES\n"
    if interpolation:
        prefix += "#define INTERPOLATION_BOUND\n"
    if filename.endswith(".frag"):
        prefix += "#define FRAGMENT\n"
    sources = ["common.glsl"]
    if motion != "linear":
        if motion == "combined":
            prefix += "#define BOOST\n"
            motion = "spin"
        prefix += f"#define MOTION {MOTIONS.index(motion)}\n"
        sources.append("motion.glsl")
        if filename in ("dynamic.frag", "dynamic_ray.frag"):
            sources.append("intersect.glsl")
    return prefix + "\n".join((SHADERS / f).read_text(encoding="utf-8") for f in [*sources, filename])


@dataclass(frozen=True)
class View:
    beta: tuple
    center: tuple
    fov: float = 48.0
    motion: str = "linear"
    rate: float = 0.
    reception: float = 0.
    axis: tuple = AXES["y"]
    light_range: tuple = ()

    def __post_init__(self):
        if not sum(v*v for v in self.beta) < 1 or not 0 < self.fov < 180:
            raise ValueError("Require |beta| < 1 and a vertical FOV between 0 and 180 degrees")

    @classmethod
    def passing(cls, speed=0.85, time=0.0, angle=0.0, distance=4.6):
        """The central point's photon received at time 0 left (0,0,distance)."""
        beta = (speed*cos(radians(angle)), 0.0, speed*sin(radians(angle)))
        center = tuple(x + v*(distance + time) for x, v in zip((0, 0, distance), beta))
        return cls(beta, center)

    def focal(self, height):
        return 0.5 * height / tan(radians(self.fov) * 0.5)


class Target:
    """The two color attachments store rest xyz + emission depth, and face ID."""
    def __init__(self, ctx, size):
        self.size = size
        self.hit = ctx.texture(size, 4, dtype="f4")
        self.face = ctx.texture(size, 1, dtype="f4")
        for tex in (self.hit, self.face):
            tex.filter = (gl.NEAREST, gl.NEAREST)
        self.depth = ctx.depth_renderbuffer(size)
        self.fbo = ctx.framebuffer([self.hit, self.face], self.depth)

    def read(self):
        """Read only for validation. Row zero is the bottom of the image."""
        w, h = self.size
        return np.frombuffer(self.hit.read(), np.float32).reshape(h, w, 4)

    def release(self):
        for obj in (self.fbo, self.depth, self.face, self.hit):
            obj.release()


class Renderer:
    def __init__(self, ctx):
        self.ctx = ctx
        self.programs = {}
        for mode in ("ray", "vertex", "tess", "curved", "show"):
            vs = "fullscreen" if mode in ("ray", "show") else mode
            fs = "mesh" if mode in ("tess", "vertex") else mode
            stages = {}
            if mode == "tess":
                stages.update(tess_control_shader=shader("tess.tesc"),
                              tess_evaluation_shader=shader("tess.tese"))
            self.programs[mode] = ctx.program(vertex_shader=shader(vs + ".vert"),
                                              fragment_shader=shader(fs + ".frag"), **stages)
        ctx.patch_vertices = 3
        self.vaos = {}
        self.dynamic = {}
        self.show_vao = ctx.vertex_array(self.programs["show"], [])
        self.count = 0

    def set_mesh(self, triangles, name="custom"):
        self._release_mesh()
        triangles = np.ascontiguousarray(triangles, dtype=np.float32)
        self.ray = RayMesh(self.ctx, triangles)
        self.vbo = self.ctx.buffer(triangles)
        self.count = len(triangles)
        xyz = triangles.reshape(-1, 3).astype(np.float64)
        self.radius = float(np.linalg.norm(xyz, axis=1).max())
        self.half_x = float(np.max(np.abs(xyz[:, 0])))
        self.radial = {k: float(np.linalg.norm(np.cross(xyz,v), axis=1).max())
                       for k, v in AXES.items()}
        self.scene = {"cube": 1, "triangle": 2, "sphere": 3}.get(name, 0)
        for mode in ("vertex", "tess"):
            self.vaos[mode] = self.ctx.vertex_array(
                self.programs[mode], [(self.vbo, "3f", "q")])
        self.vaos["curved"] = self.ctx.vertex_array(
            self.programs["curved"], [(self.vbo, "3f 3f 3f /i", "a", "b", "c")])
        self.vaos["ray"] = self.ctx.vertex_array(self.programs["ray"], [])

    def limit(self, motion, axis="y"):
        """Physical parameter limits, rounded down for the lab controls."""
        if motion == "linear":
            return .98
        if motion == "coordinate":
            limit = .90 / self._duration()
        elif motion == "proper":
            limit = min(.52, .85 / max(self.half_x, 1e-6))
        elif motion in ("spin", "combined"):
            limit = min(1., .94 / max(self.radial[axis], 1e-6))
        else:
            raise ValueError(f"Unknown motion {motion}")
        return floor(100*limit)/100

    def default(self, motion, axis="y"):
        wanted = dict(linear=.85, coordinate=.15, proper=.4, spin=.5, combined=.5)[motion]
        return min(wanted, self.limit(motion, axis))

    def _duration(self):
        # At u=-U the distance of every point is <= R+hypot(D,0.45U).
        # Ensure even the earliest reception is later than that arrival.
        u = TIME_LIMIT + self.radius
        while DISTANCE-TIME_LIMIT+u <= self.radius+hypot(DISTANCE,.45*u)+.01:
            u += .1
        return u+.01

    def view(self, motion="linear", value=None, time=0., angle=0., axis="y", drift=.6):
        """T is reception time, u=T-s the emission epoch, q a material point."""
        if value is None:
            value = self.default(motion, axis)
        if not abs(value) <= self.limit(motion, axis) + 1e-9:
            raise ValueError(f"Unsafe rate for {motion} and this mesh")
        if not isfinite(time) or (motion != "spin" and abs(time) > TIME_LIMIT):
            raise ValueError("Time must be finite and in [-2.5,2.5] for translations")
        if motion == "spin" and value:
            # A rotor repeats after one revolution, independently of the
            # light delay. Keep GPU sine/cosine arguments small on long runs.
            time = remainder(time, tau / abs(value))
        if motion == "combined" and value == 0:
            return View.passing(drift, time)
        if motion == "linear" or value == 0:
            return View.passing(value, time, angle)
        if self.radius >= DISTANCE-.05:
            raise ValueError("Dynamic modes require a mesh inside the camera distance")
        T = DISTANCE+time
        if motion == "combined":
            if not abs(drift) < 1:
                raise ValueError("Drift speed must be subluminal")
            # Boost the reception event into the frame translating along +X.
            # The centre relative to the receiving camera is now (v*T',0,D).
            T /= sqrt(1.-drift*drift)
            radius = self.radius+.0005
            distance = hypot(DISTANCE, drift*T)
            return View((drift,0.,0.), (drift*T,0.,DISTANCE), motion=motion,
                        rate=value, reception=T, axis=AXES[axis],
                        light_range=(distance-radius, distance+radius))
        lo = DISTANCE-self.radius
        hi = DISTANCE+self.radius
        if motion != "spin":
            # At fixed u both translations fit a sphere of radius R around
            # labPoint(0,u). Find a conservative upper endpoint by bisection.
            def after_arrival(s):
                u = T-s
                den = 2 if motion == "coordinate" else 1+hypot(1,value*u)
                return s >= self.radius+hypot(DISTANCE, value*u*u/den)

            if motion == "coordinate":
                hi = T+self._duration()
            else:
                if T+1/abs(value) <= self.radius:
                    raise ValueError("Mesh extends beyond the acceleration horizon")
                while not after_arrival(hi):
                    hi *= 2
            left = lo
            for _ in range(16):
                mid = .5*(hi+left)
                if after_arrival(mid):
                    hi = mid
                else:
                    left = mid
        return View((0.,0.,0.), (0.,0.,DISTANCE), motion=motion, rate=value,
                    reception=T, axis=AXES[axis], light_range=(lo-.0005, hi+.0005))

    def _dynamic_path(self, motion, mode):
        """Specialize only the programs in use. Keep them across mesh changes."""
        key = (motion, mode)
        if key not in self.dynamic:
            vs = {"ray":"fullscreen", "vertex":"vertex", "curved":"tess", "hull":"tess", "triangle":"tess", "interp":"tess", "tess":"tess"}[mode]
            fs = {"curved":"dynamic", "hull":"dynamic", "triangle":"dynamic", "interp":"dynamic", "ray":"dynamic_ray"}.get(mode,"mesh")
            stages = {}
            if mode in ("curved", "hull", "triangle", "interp"):
                stages["geometry_shader"] = shader("dynamic.geom", motion,
                                                     hull=mode in ("hull", "triangle"),
                                                     triangle=mode == "triangle",
                                                     interpolation=mode == "interp")
            if mode == "tess":
                stages.update(tess_control_shader=shader("tess.tesc", motion),
                              tess_evaluation_shader=shader("tess.tese", motion))
            self.dynamic[key] = self.ctx.program(vertex_shader=shader(vs+".vert", motion),
                                                fragment_shader=shader(fs+".frag", motion), **stages)
        prog = self.dynamic[key]
        if key not in self.vaos:
            content = [] if mode == "ray" else [(self.vbo, "3f", "q")]
            self.vaos[key] = self.ctx.vertex_array(prog, content)
        return prog, self.vaos[key]

    def render(self, target, view, mode, level=1):
        """One GPU geometry pass, without CPU readback or visualization."""
        if mode in ("hull", "triangle") and view.motion != "coordinate":
            # view() maps zero acceleration to a static linear view.
            if view.motion != "linear" or any(view.beta):
                raise ValueError("The two-snapshot bounds require coordinate acceleration")
            mode = "curved"
        if mode == "interp" and view.motion == "linear":
            # The linear model already has an analytic six-control-point
            # candidate in curved.vert. Reuse it as the zero-curvature limit.
            mode = "curved"
        target.fbo.use()
        target.fbo.clear()
        self.ctx.enable_only(0 if mode == "ray" else gl.DEPTH_TEST)
        if view.motion == "linear":
            p, vao = self.programs[mode], self.vaos[mode]
            p["beta"].value = view.beta
        else:
            p, vao = self._dynamic_path(view.motion, mode)
            if "beta" in p:
                p["beta"].value = view.beta
            p["rate"].value = view.rate
            p["reception"].value = view.reception
            if "axis" in p:
                p["axis"].value = view.axis
            if "lightRange" in p:
                p["lightRange"].value = view.light_range
        p["viewport"].value = target.size
        p["focal"].value = view.focal(target.size[1])
        p["center"].value = view.center
        if mode == "ray":
            self.ray.bind()
            vao.render(vertices=3)
        elif mode == "curved" and view.motion == "linear":
            vao.render(gl.TRIANGLE_STRIP, vertices=4, instances=self.count)
        elif mode == "tess":
            if not 1 <= level <= 64:
                raise ValueError("OpenGL equal-spacing tessellation requires 1..64")
            p["level"].value = float(level)
            vao.render(gl.PATCHES)
        else:
            vao.render()

    def show(self, dst, rect, ras, ref, panel, grid=True):
        """Draw a raster, reference or error panel entirely on the GPU."""
        dst.use()
        self.ctx.viewport = rect
        self.ctx.enable_only(0)
        for unit, tex in enumerate((ras.hit, ras.face, ref.hit, ref.face)):
            tex.use(unit)
        p = self.programs["show"]
        p["panel"].value = panel
        p["scene"].value = self.scene
        p["grid"].value = grid
        p["rect"].value = rect
        self.show_vao.render(vertices=3)

    def _release_mesh(self):
        if self.count:
            for vao in self.vaos.values():
                vao.release()
            self.vaos.clear()
            self.ray.release()
            self.vbo.release()
            self.count = 0

    def release(self):
        self._release_mesh()
        self.show_vao.release()
        for program in self.programs.values():
            program.release()
        for program in self.dynamic.values():
            program.release()


def max_level(count):
    """Interactive budget of roughly two million generated triangles."""
    return min(64, max(1, int(sqrt(2_000_000 / (1.5 * count)))))
