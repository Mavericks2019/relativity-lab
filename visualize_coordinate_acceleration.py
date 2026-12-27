"""Rotatable 2+1 spacetime diagram for a uniformly accelerating triangle.

The retained coordinates are (x,z,t); the material y coordinate is suppressed.
At t=0 the triangle has vertices B_i.  Every material point follows

    p(q,t) = q + 1/2*a*t**2*e_x,

so all simultaneous physical snapshots are translated copies of the original
triangle.  The observer receives at (0,0,0), and the past light cone is
 t = -sqrt(x**2+z**2).  The visible surface is obtained by intersecting the
world sheet with that cone, point by point.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.tri import Triangulation
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

ROOT = Path(__file__).resolve().parent
FIGURES = ROOT / "figures"
FIGURES.mkdir(exist_ok=True)

# Coordinates are (x,z) in the reference material slice t=0.
B = np.array([
    [-0.8, 4.2],
    [ 0.8, 4.2],
    [ 0.0, 5.5],
], dtype=float)
ACCELERATION = 0.12  # coordinate acceleration along +x, c=1
EX = np.array([1.0, 0.0])


def position(q: np.ndarray, t: float) -> np.ndarray:
    """Position of material coordinate q at coordinate time t."""
    return np.asarray(q) + 0.5 * ACCELERATION * t * t * EX


def light_cone_residual(q: np.ndarray, t: float) -> float:
    """f(t)=0 is intersection with the observer's past cone."""
    return float(np.linalg.norm(position(q, t)) + t)


def latest_emission_time(q: np.ndarray) -> float:
    """Find the latest (closest to zero) negative cone intersection.

    A constant coordinate acceleration can create an earlier second crossing if
    the model is extrapolated too far.  We deliberately choose the latest
    crossing because this is the event whose light reaches the observer first
    along that material worldline.
    """
    hi = 0.0
    f_hi = light_cone_residual(q, hi)
    step = 0.02
    lo = hi - step
    f_lo = light_cone_residual(q, lo)
    while f_lo > 0.0 and lo > -80.0:
        hi, f_hi = lo, f_lo
        lo -= step
        f_lo = light_cone_residual(q, lo)
    if f_lo > 0.0:
        raise RuntimeError("no past-light-cone intersection in search interval")
    # bisection, with f(lo)<0<f(hi)
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        fm = light_cone_residual(q, mid)
        if fm > 0.0:
            hi, f_hi = mid, fm
        else:
            lo, f_lo = mid, fm
    return 0.5 * (lo + hi)


def sample_geometry(n: int = 36) -> dict[str, np.ndarray]:
    times = np.array([latest_emission_time(b) for b in B])
    P = np.array([position(b, t) for b, t in zip(B, times)])
    lam_rows, true_rows = [], []
    for i in range(n):
        for j in range(n - i):
            l1 = i / (n - 1)
            l2 = j / (n - 1)
            lam = np.array([l1, l2, 1.0 - l1 - l2])
            q = lam @ B
            t = latest_emission_time(q)
            lam_rows.append(lam)
            true_rows.append([*position(q, t), t])
    lam_rows = np.asarray(lam_rows)
    true = np.asarray(true_rows)
    tri = Triangulation(lam_rows[:, 0], lam_rows[:, 1])
    edges = []
    for ia, ib in ((0, 1), (1, 2), (2, 0)):
        s = np.linspace(0.0, 1.0, 240)
        qs = (1.0 - s)[:, None] * B[ia] + s[:, None] * B[ib]
        ts = np.array([latest_emission_time(q) for q in qs])
        edges.append(np.column_stack((np.array([position(q, t) for q, t in zip(qs, ts)]), ts)))
    return {"times": times, "P": P, "true": true, "triangles": tri.triangles, "edges": edges}


def cone_grid(rmax: float, nr: int = 22, na: int = 120):
    r = np.linspace(0.0, rmax, nr)
    a = np.linspace(0.0, 2.0 * np.pi, na)
    rr, aa = np.meshgrid(r, a, indexing="ij")
    return rr * np.cos(aa), rr * np.sin(aa), -rr


def add_poly(ax, rows, face, edge, alpha=0.2, ls="-"):
    poly = Poly3DCollection([rows], facecolor=face, edgecolor=edge, alpha=alpha, linewidth=1.5)
    poly.set_linestyle(ls)
    ax.add_collection3d(poly)


def static_figure(g):
    P, times, true = g["P"], g["times"], g["true"]
    rmax = max(np.linalg.norm(P, axis=1).max(), np.linalg.norm(B, axis=1).max()) + 0.7
    cx, cz, ct = cone_grid(rmax)
    fig = plt.figure(figsize=(12.0, 8.9))
    ax = fig.add_subplot(111, projection="3d")
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.plot_surface(cx, cz, ct, color="#b8cbd5", alpha=0.18, linewidth=0, shade=False)

    # Synchronized physical snapshots. They are all copies of the same material
    # triangle, translated by 1/2*a*t^2 in +x.
    slice_specs = [(0.0, "#3cad84", "#16735b", "t=0 reference triangle", "--"),
                   (-2.0, "#9f77d3", "#69409d", "same triangle at t=-2", ":"),
                   (-4.0, "#e3a74c", "#ae6815", "same triangle at t=-4", ":")]
    for t, fc, ec, _, ls in slice_specs:
        pts = np.column_stack((position(B, t), np.full(3, t)))
        add_poly(ax, pts, fc, ec, alpha=0.10 if t else 0.18, ls=ls)
        ax.plot(np.r_[pts[:, 0], pts[0, 0]], np.r_[pts[:, 1], pts[0, 1]], np.r_[pts[:, 2], pts[0, 2]], color=ec, linewidth=2.2, linestyle=ls)

    # Exact cone/world-sheet intersection.
    ax.plot_trisurf(true[:, 0], true[:, 1], true[:, 2], triangles=g["triangles"], color="#18cdb8", alpha=0.74, linewidth=0.06, edgecolor="#08786f")
    for edge in g["edges"]:
        ax.plot(edge[:, 0], edge[:, 1], edge[:, 2], color="#08786f", linewidth=3.2)

    # Parabolic world lines of the three material vertices.
    world_colors = ["#d1495b", "#7b4fb1", "#dd7d2b"]
    for i, c in enumerate(world_colors):
        tt = np.linspace(min(times[i] - 0.2, -7.5), 0.0, 180)
        pp = np.array([position(B[i], t) for t in tt])
        ax.plot(pp[:, 0], pp[:, 1], tt, color=c, linewidth=2.4)
        ax.scatter([B[i, 0]], [B[i, 1]], [0], s=46, color="#16735b", edgecolor="white", zorder=10)
        ax.scatter([P[i, 0]], [P[i, 1]], [times[i]], s=52, color="#08786f", edgecolor="white", zorder=10)
        ax.text(B[i, 0] + .08, B[i, 1] + .08, .08, f"B{i+1}", color="#16735b", fontsize=10)
        ax.text(P[i, 0] + .08, P[i, 1] + .07, times[i] - .08, f"P{i+1}", color="#075f5b", fontsize=10)

    ax.scatter([0], [0], [0], color="#e64a5f", s=66, edgecolor="white", zorder=12)
    ax.text(.12, .12, .1, "observer O\n(reception t=0)", color="#963040", fontsize=10)
    ax.set_xlabel("x  (retained spatial coordinate)", labelpad=10)
    ax.set_ylabel("z  (depth; y suppressed)", labelpad=10)
    ax.set_zlabel("t  (time relative to reception)", labelpad=10)
    ax.set_title("Straight coordinate acceleration in 2+1 spacetime\noriginal triangle, vertex worldlines, and the exact past-light-cone intersection", pad=18, fontsize=14, fontweight="bold", color="#173b53")
    ax.set_xlim(-2.0, 4.3); ax.set_ylim(-0.8, 6.4); ax.set_zlim(min(times.min() - .7, -7.0), .5)
    ax.set_box_aspect((1.0, 1.15, 1.15)); ax.view_init(elev=21, azim=-58); ax.grid(True, alpha=.28)
    legend = [
        Line2D([0],[0], color="#b8cbd5", linewidth=8, alpha=.6, label="past light cone  t=-√(x²+z²)"),
        Line2D([0],[0], color="#08786f", linewidth=3, label="true curved intersection"),
        Line2D([0],[0], color="#16735b", linestyle="--", linewidth=2, label="original triangle at t=0"),
        Line2D([0],[0], color="#7b4fb1", linewidth=2, label="synchronized slice t=-2"),
        Line2D([0],[0], color="#d1495b", linewidth=2.5, label="vertex worldlines (parabolas)"),
    ]
    ax.legend(handles=legend, loc="upper left", bbox_to_anchor=(-.02,.98), fontsize=9, frameon=True)
    fig.text(.5, .015, "Every material point has the same +x acceleration.  The observer receives different points at different times, so the cone cut is curved even though every simultaneous physical snapshot is a translated copy.", ha="center", fontsize=9.3, color="#536773")
    fig.savefig(FIGURES / "coordinate_acceleration_spacetime.png", dpi=240, bbox_inches="tight")
    fig.savefig(FIGURES / "coordinate_acceleration_spacetime.pdf", bbox_inches="tight")
    plt.close(fig)


def write_html(g):
    P, times, true = g["P"], g["times"], g["true"]
    rmax = max(np.linalg.norm(P, axis=1).max(), np.linalg.norm(B, axis=1).max()) + .7
    cx, cz, ct = cone_grid(rmax, 22, 110)
    def a(x): return np.asarray(x).tolist()
    def tri_rows(t): return np.column_stack((position(B,t), np.full(3,t)))
    payload = {
        "B": a(tri_rows(0)), "slice2": a(tri_rows(-2)), "slice4": a(tri_rows(-4)),
        "P": a(np.column_stack((P,times))), "true": a(true), "tri": a(g["triangles"]),
        "edges": [a(e) for e in g["edges"]], "cone": {"x":a(cx),"z":a(cz),"t":a(ct)},
        "world": [a(np.column_stack((np.array([position(B[i],t) for t in np.linspace(min(times[i]-.2,-7.5),0,180)]), np.linspace(min(times[i]-.2,-7.5),0,180)))) for i in range(3)],
        "times": a(times),
    }
    data = json.dumps(payload, separators=(",", ":"))
    html = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Coordinate acceleration spacetime diagram</title><script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script><style>html,body{{margin:0;height:100%;font-family:system-ui,sans-serif;background:#0b1320;color:#eef6ff}}#plot{{width:100%;height:calc(100vh - 118px)}}header{{height:118px;box-sizing:border-box;padding:12px 20px;background:#101d2e;border-bottom:1px solid #334b65;display:flex;align-items:flex-start;justify-content:space-between;gap:18px}}h1{{font-size:19px;margin:0 0 5px;color:#f4f8fc}}p{{font-size:12px;line-height:1.42;margin:0;color:#b5c4d5;max-width:880px}}.buttons{{display:flex;gap:7px;flex-shrink:0}}button{{border:1px solid #466079;border-radius:5px;background:#182a40;color:#dbe8f5;padding:7px 10px;cursor:pointer}}button.active{{background:#2b5b68;border-color:#56e3c6;color:#fff}}</style></head><body><header><div><h1>Straight coordinate acceleration of the original triangle</h1><p>Each material point follows <b>p(q,t)=q+½at²eₓ</b>, with a=0.12 and t=0 at reception. Green, purple, and gold are simultaneous physical snapshots. The bright cyan sheet is the real intersection with the observer's past light cone. Drag to rotate.</p></div><div class="buttons"><button id="physical" class="active">Physical evolution</button><button id="intersection">Cone intersection</button></div></header><div id="plot"></div><script>const D={data};const teal='#32e3c8',green='#55d6a4',purple='#b084e1',gold='#f3bd63',cone='#93a9bd',blue='#7ea6ff';function xyz(a){{return{{x:a.map(p=>p[0]),y:a.map(p=>p[1]),z:a.map(p=>p[2])}}}}function line(a,c,n,d='solid',w=4){{const q=xyz(a);return{{type:'scatter3d',mode:'lines',x:q.x,y:q.y,z:q.z,line:{{color:c,width:w,dash:d}},name:n,hoverinfo:'skip'}}}}function mesh(a,c,n,o=.18){{const q=xyz(a);return{{type:'mesh3d',x:q.x,y:q.y,z:q.z,i:[0],j:[1],k:[2],color:c,opacity:o,name:n,flatshading:true,hoverinfo:'skip'}}}}const traces=[];traces.push({{type:'surface',x:D.cone.x,y:D.cone.z,z:D.cone.t,opacity:.13,showscale:false,colorscale:[[0,cone],[1,cone]],name:'past light cone',hoverinfo:'skip'}});traces.push(mesh(D.B,green,'original triangle t=0',.16));traces.push(line([...D.B,D.B[0]],green,'original triangle t=0','dash',5));traces.push(mesh(D.slice2,purple,'snapshot t=-2',.09));traces.push(line([...D.slice2,D.slice2[0]],purple,'snapshot t=-2','dot',4));traces.push(mesh(D.slice4,gold,'snapshot t=-4',.09));traces.push(line([...D.slice4,D.slice4[0]],gold,'snapshot t=-4','dot',4));D.world.forEach((w,i)=>traces.push(line(w,['#d1495b','#7b4fb1','#dd7d2b'][i],'vertex worldline '+(i+1),'solid',5)));const q=xyz(D.true);traces.push({{type:'mesh3d',x:q.x,y:q.y,z:q.z,i:D.tri.map(t=>t[0]),j:D.tri.map(t=>t[1]),k:D.tri.map(t=>t[2]),color:teal,opacity:.85,name:'exact curved cone intersection',hoverinfo:'skip'}});D.edges.forEach(e=>traces.push(line(e,teal,'curved boundary','solid',7)));const p=xyz(D.P);traces.push({{type:'scatter3d',mode:'markers+text',x:p.x,y:p.y,z:p.z,marker:{{size:5,color:teal,line:{{color:'#fff',width:1}}}},text:['P1','P2','P3'],textposition:'top center',name:'emission events',hovertemplate:'%{{text}}<extra></extra>'}});const layout={{paper_bgcolor:'#0b1320',plot_bgcolor:'#0b1320',font:{{color:'#dbe8f5'}},margin:{{l:0,r:0,t:0,b:0}},scene:{{xaxis:{{title:'x'}},yaxis:{{title:'z'}},zaxis:{{title:'t (reception at 0)'}},aspectmode:'manual',aspectratio:{{x:1,y:1.15,z:1.1}},camera:{{eye:{{x:1.45,y:1.55,z:1.2}}}},bgcolor:'#0b1320'}},legend:{{bgcolor:'rgba(13,29,46,.86)',font:{{size:11}}}}}};Plotly.newPlot('plot',traces,layout,{{responsive:true,displaylogo:false}});document.getElementById('physical').onclick=()=>{{Plotly.relayout('plot',{{'scene.camera.eye':{{x:1.45,y:1.55,z:1.2}}}});document.getElementById('physical').classList.add('active');document.getElementById('intersection').classList.remove('active')}};document.getElementById('intersection').onclick=()=>{{Plotly.relayout('plot',{{'scene.camera.eye':{{x:1.9,y:1.05,z:.9}}}});document.getElementById('intersection').classList.add('active');document.getElementById('physical').classList.remove('active')}};</script></body></html>'''
    (ROOT / "coordinate_acceleration_spacetime.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    geo = sample_geometry()
    static_figure(geo)
    write_html(geo)
    print("vertex emission times:", geo["times"])
    print("wrote figures/coordinate_acceleration_spacetime.{png,pdf} and coordinate_acceleration_spacetime.html")
