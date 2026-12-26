"""Isolated, single-triangle GPU checks for accelerated and rotating meshes.

Run this file to regenerate motion-probe.png. It does not change viewer.py.
Time is measured in light travel units, the camera is at rest looking along +Z.
"""
import argparse
from math import ceil, cos, pi, sin, hypot
from pathlib import Path

import moderngl as gl
import numpy as np
from PIL import Image, ImageDraw

from figure import font
from renderer import shader
from rotation_roots import roots


W, H, F = 1001, 681, 280
MID = (H // 2, W // 2)
AXIS = np.array([0., 0., 1.])
CENTER = np.array([-.4, 0., 0.])
ACCEL = np.array([[.2, -.20, .185], [.2, .20, .185], [.2, 0., 2.65]])
SPIN = np.array([[0., -.9, 1.], [0., .9, 1.], [0., 0., 9.]])


def turn(q, axis, theta):
    axial = np.outer(q @ axis, axis).reshape(q.shape)
    return axial + cos(theta)*(q-axial) + sin(theta)*np.cross(axis, q)


def accelerated_controls(tri, L):
    """Six Bezier controls of the exact past-cone patch for this camera."""
    if L <= 0 or min(tri[:, 0]) <= -L:
        raise ValueError("The experiment requires L>0 and all vertices in the right wedge")
    p = tri.copy()
    p[:, 0] += (tri*tri).sum(1)/(2*L)
    off = (p + np.roll(p, -1, axis=0))/2
    off[:, 0] -= ((tri-np.roll(tri, -1, axis=0))**2).sum(1)/(4*L)
    return np.vstack((p, off))


def spin_bounds(tri, axis, center, omega):
    """Enclose all potential light times in a finite cylinder, then bound arcs."""
    axial = np.outer(tri @ axis, axis)
    radius = np.linalg.norm(tri-axial, axis=1).max()
    if abs(omega)*radius >= 1:
        raise ValueError("Rim speed must be strictly below c")
    a = (tri + center) @ axis
    b = np.linalg.norm(np.cross(axis, center))
    lo = hypot(max(0, a.min(), -a.max()), max(0, b-radius))
    hi = hypot(max(abs(a)), b+radius)
    # A small pad also covers a flat time interval and endpoint roundoff.
    lo, hi = max(0., lo-1e-5), hi+1e-5
    k = max(1, ceil(abs(omega)*(hi-lo)/(pi/2)))
    theta = np.linspace(-omega*lo, -omega*hi, k+1)
    points = [center + turn(tri, axis, t) for t in theta]
    for u, v in zip(theta, theta[1:]):
        # Intersection of the two endpoint tangents of each vertex arc.
        points.append(center + axial + turn(tri-axial, axis, (u+v)/2)/cos((u-v)/2))
    return np.vstack(points), (lo, hi)


def rectangle(control):
    if min(control[:, 2]) <= .05:
        return (0, 0, W, H)
    uv = F*control[:, :2]/control[:, 2:] + [W/2, H/2]
    x, y = np.clip(np.floor(uv.min(0)-1).astype(int), 0, [W, H])
    r, t = np.clip(np.ceil(uv.max(0)+1).astype(int), 0, [W, H])
    return int(x), int(y), int(r-x), int(t-y)


def direction(pixel):
    y, x = pixel
    d = np.array([x-W//2, y-H//2, F], float)
    return d/np.linalg.norm(d)


def spin_hits(tri, axis, center, omega, limits, d):
    """Independent CPU solver: isolate the zeros of F'' then F' then F."""
    n = np.cross(tri[1]-tri[0], tri[2]-tri[0])
    n /= np.linalg.norm(n)
    v = np.array([-center, d])
    axial = np.outer(v @ axis, axis)
    lin = axial @ n
    lin[0] -= n @ tri[0]
    lo, hi = max(limits[0], .05/d[2]), min(limits[1], 1000/d[2])
    if lo > hi:
        return []
    candidates = roots(lin, (v-axial) @ n, np.cross(axis, v) @ n, omega, lo, hi)
    hits = []
    for s in candidates:
        q = turn(s*d-center, axis, omega*s)
        sides = np.cross(np.roll(tri, -1, axis=0)-tri, q-tri) @ n
        if min(sides) >= -1e-11:
            hits.append(s)
    return hits


def gpu(ctx, fbo, name, tri, controls, **uniforms):
    prog = ctx.program(vertex_shader=shader('fullscreen.vert'),
                       fragment_shader=shader(name+'_probe.frag'))
    vao = ctx.vertex_array(prog, [])
    for key, val in dict(viewport=(W,H), focal=F, a=tri[0], b=tri[1], c=tri[2], **uniforms).items():
        prog[key].value = tuple(val) if isinstance(val, np.ndarray) else val
    fbo.use()

    def draw(bounds):
        ctx.scissor = None
        fbo.clear()
        ctx.scissor = bounds
        vao.render(vertices=3)
        ctx.scissor = None
        return np.frombuffer(fbo.read(components=4, dtype='f4'), 'f4').reshape(H,W,4).copy()

    data = draw(rectangle(controls))
    full = draw(None)
    np.testing.assert_array_equal(data[..., :3], full[..., :3])
    vao.release()
    prog.release()
    return data


def check_spin(ctx, fbo, tri, axis=AXIS, center=CENTER, omega=1., verify=False):
    controls, limits = spin_bounds(tri, axis, center, omega)
    data = gpu(ctx, fbo, 'rotating', tri, controls, axis=axis, center=center,
               omega=omega, timeRange=limits)
    # Fall back for ambiguous intervals, including tangencies. The original
    # CPU inputs are float64. This is an offline check, not a live renderer.
    uncertain = np.argwhere(data[...,3] != 0)
    for y, x in uncertain:
        hits = spin_hits(tri, axis, center, omega, limits, direction((y,x)))
        data[y,x,:3] = [*(hits+[0.,0.])[:2], len(hits)]
    print('rotation: CPU fallback pixels', len(uncertain))
    rng = np.random.default_rng(7382)
    error, tested = 0., 0
    for count in np.unique(data[...,2]):
        points = np.argwhere(data[...,2] == count)
        ntest = (len(points) if count else 5000) if verify else 100
        for idx in rng.choice(len(points), size=min(ntest,len(points)), replace=False):
            y, x = points[idx]
            hits = spin_hits(tri, axis, center, omega, limits, direction((y,x)))
            tested += 1
            assert len(hits) == count, (x,y,hits,count)
            for i,s in enumerate(hits[:2]):
                error = max(error, abs(float(data[y,x,i])-s))
    print(tested, 'CPU checks, max |ds| of first two roots', error)
    assert error < 2e-4
    return data


def make_image(accelerated, spin):
    """Visualize pre-depth-test multiplicity. Magnify a crop using nearest pixels."""
    palette = np.array([[14,25,43], [75,200,192], [255,188,72], [244,105,91],
                        [201,146,255]], np.uint8)
    canvas = Image.new('RGB', (1600, 886), '#0e192b')
    draw = ImageDraw.Draw(canvas)
    white, sub = '#f1f6fd', '#afc2d8'

    def label(x, y, text, size=26, fill=white, bold=False, anchor='lm'):
        draw.text((x,y), text, fill=fill, font=font(size,bold), anchor=anchor)

    def picture(array):
        return Image.fromarray(palette[array[::-1,:,2].astype(int)])

    label(44, 52, '同一条视线能命中一张三角面几次？', 39, bold=True)
    for i in range(1,5):
        x = 940+(i-1)*158
        draw.ellipse((x,43,x+20,63), tuple(palette[i]))
        label(x+32, 51, f'{i} 次', 26)
    draw.line((44,103,1556,103), '#2a4058', 2)
    draw.line((537,135,537,800), '#2a4058', 2)
    label(265,151,'直线恒定固有加速',31,white,True,'mm')
    label(1044,151,'绕固定轴匀速旋转',31,white,True,'mm')
    left = picture(accelerated).crop((664,26,918,655)).resize((220,545),Image.Resampling.NEAREST)
    canvas.paste(left,(181,193))
    label(65,458,'2 次',27,tuple(palette[2]),True)
    draw.line((130,460,211,460),white,2)
    draw.ellipse((215,455,225,465),outline=white,width=2)
    label(265,781,'一个像素对应两处发光点',24,sub,False,'mm')

    main = picture(spin).crop((122,223,633,423)).resize((930,364),Image.Resampling.NEAREST)
    canvas.paste(main,(582,192))
    # Crop around the small four-hit region, with a connector on the source.
    patch = picture(spin).crop((465,330,503,349))
    x, y = 1240, 599
    canvas.paste(patch.resize((304,152),Image.Resampling.NEAREST),(x,y))
    box = tuple(round(z) for z in (582+(465-122)*930/511,192+(330-223)*364/200,
                                    582+(503-122)*930/511,192+(349-223)*364/200))
    draw.rectangle(box,outline=white,width=2)
    draw.line([(box[2],box[3]),(1459,555),(1459,y)],sub,2)
    draw.rectangle((x,y,x+304,y+152),outline=sub,width=2)
    label(1392,781,'局部放大',23,sub,False,'mm')
    label(591,614,'一条视线的四个光程',26,sub)
    label(591,672,'1.571    4.712    7.011    7.854',32,white,True)
    label(591,730,'不透明表面只显示最近一层',25,sub)
    draw.line((44,815,1556,815), '#2a4058', 2)
    label(44,850,'每个场景只有一个三角形，正反面都参与求交。颜色表示深度测试前的交点数。',23,sub)
    label(1556,850,'渲染分辨率  1001 × 681    /    局部裁切',23,sub,False,'rm')
    canvas.save(Path(__file__).with_name('motion-probe.png'))


def main(verify=False):
    ctx = gl.create_standalone_context(require=450)
    print(ctx.info['GL_RENDERER'])
    texture = ctx.texture((W,H), 4, dtype='f4')
    fbo = ctx.framebuffer([texture])
    accelerated = gpu(ctx, fbo, 'accelerated', ACCEL, accelerated_controls(ACCEL, 1.), L=1.)
    spin = check_spin(ctx, fbo, SPIN, verify=verify)
    tangent = np.array([[.4,-.6,1.], [.4,.6,1.], [.4,0.,9.]])
    tangent_hits = check_spin(ctx, fbo, tangent)
    tests = [('accelerated', accelerated, (MID[0], MID[1]+210), [.5, 1.375, 2]),
             ('rotation', spin, MID, [pi/2, 3*pi/2, 2]),
             ('tangent', tangent_hits, MID, [2*pi, 0., 1])]
    for name, data, px, answer in tests:
        print(name, data[px], 'hit histogram', np.unique(data[...,2], return_counts=True))
        np.testing.assert_allclose(data[px][:3], answer, atol=2e-5)
    four = (MID[0], MID[1]-16)
    expected = [pi/2, 3*pi/2, .4*hypot(16,F)/16, 5*pi/2]
    _, limits = spin_bounds(SPIN, AXIS, CENTER, 1.)
    np.testing.assert_allclose(spin_hits(SPIN, AXIS, CENTER, 1., limits, direction(four)), expected)
    np.testing.assert_allclose(spin[four][:3], [*expected[:2], 4], atol=2e-5)
    print('four hits at (-16,0):', expected)
    make_image(accelerated, spin)
    fbo.release()
    texture.release()
    ctx.release()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', action='store_true',
                        help='Recheck all occupied pixels of the rotating example and 5000 misses')
    main(parser.parse_args().verify)
