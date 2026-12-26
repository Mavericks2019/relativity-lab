"""Concrete counterexample where the exact curved edge leaves T^-'s box.

The example is the one used by ``test_render.py``.  It is deliberately small
enough to calculate by hand and large enough to produce a 30-pixel miss at a
focal length of 162 pixels.

Run this file from the repository root to regenerate the PNG, PDF and the
rotatable HTML page.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon, Rectangle


ROOT = Path(__file__).resolve().parent
FIGURES = ROOT / "figures"
FIGURES.mkdir(exist_ok=True)

BETA = 0.8
FOCAL = 162.0
Y = 25.0 / 36.0

# The three simultaneous positions at t=0.  The first two form the edge that
# will bulge outside the straight triangle's screen-space bounding box.
B = np.array([
    [0.8, -Y, 1.0],
    [0.8, +Y, 1.0],
    [0.6, 0.0, 1.0],
], dtype=float)
V = np.array([BETA, 0.0, 0.0], dtype=float)


def light_time(b: np.ndarray) -> float:
    k = 1.0 - float(V @ V)
    h = float(V @ b)
    f = math.sqrt(h * h + k * float(b @ b))
    return (f - h) / k


def observed_point(b: np.ndarray) -> np.ndarray:
    return b - V * light_time(b)


def screen_point(b: np.ndarray) -> np.ndarray:
    p = observed_point(b)
    return np.array([p[0] / p[2], p[1] / p[2]])


def edge_curve(a: int, b: int, samples: int = 401) -> np.ndarray:
    u = np.linspace(0.0, 1.0, samples)
    material = (1.0 - u)[:, None] * B[a] + u[:, None] * B[b]
    return np.array([screen_point(q) for q in material])


def geometry() -> dict[str, object]:
    vertices = np.array([screen_point(q) for q in B])
    edges = [edge_curve(0, 1), edge_curve(1, 2), edge_curve(2, 0)]
    # The midpoint of the first material edge is the strongest and simplest
    # witness.  Its exact screen coordinate is (0,0).
    midpoint_material = (B[0] + B[1]) / 2.0
    midpoint_screen = screen_point(midpoint_material)
    xmin, xmax = vertices[:, 0].min(), vertices[:, 0].max()
    ymin, ymax = vertices[:, 1].min(), vertices[:, 1].max()
    return {
        "vertices": vertices,
        "edges": edges,
        "midpoint_material": midpoint_material,
        "midpoint_screen": midpoint_screen,
        "bbox": np.array([xmin, xmax, ymin, ymax]),
    }


def make_static(g: dict[str, object]) -> None:
    vertices = g["vertices"]
    edges = g["edges"]
    midpoint = g["midpoint_screen"]
    xmin, xmax, ymin, ymax = g["bbox"]

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13.2, 5.9), gridspec_kw={"wspace": 0.28})
    fig.patch.set_facecolor("white")

    # Left.  The material-space triangle at t=0.
    ax0.add_patch(Polygon(B[:, :2], closed=True, facecolor="#dcefe6", edgecolor="#25745d", linewidth=2.3))
    ax0.scatter(B[:, 0], B[:, 1], color="#25745d", s=45, zorder=5)
    for i, q in enumerate(B, 1):
        ax0.text(q[0] + 0.018, q[1] + 0.035, rf"$B_{i}$", color="#176b42", fontsize=12)
    ax0.plot([B[0, 0], B[1, 0]], [B[0, 1], B[1, 1]], color="#bf4b55", linewidth=4)
    ax0.scatter([midpoint[0] * 0 + 0.8], [0], color="#bf4b55", s=35, zorder=6)
    ax0.set_title("Material edge at $t=0$", loc="left", color="#18324b", fontweight="bold")
    ax0.set_xlabel("$x$ at $t=0$")
    ax0.set_ylabel("$y$ at $t=0$")
    ax0.set_aspect("equal")
    ax0.grid(True, alpha=0.28)
    ax0.text(0.02, 0.03, r"$B_1=(0.8,-25/36,1)$ and $B_2=(0.8,25/36,1)$", transform=ax0.transAxes, fontsize=9, color="#566d79")

    # Right.  The rasterizer sees this projected screen-space geometry.
    tri = vertices[[0, 1, 2]]
    ax1.add_patch(Polygon(tri, closed=True, facecolor="#18324b", alpha=0.10, edgecolor="#18324b", linewidth=2.4, label=r"$T^-$ straight triangle"))
    ax1.add_patch(Rectangle((xmin, ymin), xmax - xmin, ymax - ymin, fill=False, edgecolor="#18324b", linewidth=2.0, linestyle="--", label=r"bbox($T^-$)"))
    exact_boundary = np.vstack((edges[0], edges[1][1:], edges[2][1:]))
    ax1.add_patch(Polygon(exact_boundary, closed=True, facecolor="#087f7b", alpha=0.12, edgecolor="none"))
    for i, edge in enumerate(edges):
        ax1.plot(edge[:, 0], edge[:, 1], color="#087f7b", linewidth=2.4, label="exact curved boundary" if i == 0 else None)
    ax1.plot(edges[0][:, 0], edges[0][:, 1], color="#bf4b55", linewidth=4.0, label="bulging edge")
    ax1.scatter(vertices[:, 0], vertices[:, 1], color="#18324b", s=45, zorder=6)
    for i, p in enumerate(vertices, 1):
        ax1.text(p[0] + 0.006, p[1] + 0.035, rf"$P_{i}$", color="#18324b", fontsize=12)
    ax1.scatter([midpoint[0]], [midpoint[1]], color="#bf4b55", edgecolor="white", linewidth=1.2, s=75, zorder=8)
    ax1.text(midpoint[0] + 0.008, midpoint[1] + 0.05, r"exact midpoint $M$", color="#a83240", fontsize=10)
    ax1.annotate("outside the straight-triangle box", xy=midpoint, xytext=(-0.145, 0.42),
                 arrowprops={"arrowstyle": "->", "color": "#bf4b55", "lw": 1.5}, color="#a83240", fontsize=10, ha="center")
    ax1.annotate("$\\Delta u=5/27$\n$162\\Delta u=30$ pixels", xy=(xmax, -0.48), xytext=(-0.13, -0.59),
                 arrowprops={"arrowstyle": "<->", "color": "#b5710b", "lw": 1.5}, color="#9c6504", fontsize=10, ha="center")
    ax1.axvline(xmax, color="#b5710b", linewidth=1.3, linestyle=":")
    ax1.set_title("Screen-space projection", loc="left", color="#18324b", fontweight="bold")
    ax1.set_xlabel(r"$u=P_x/P_z$")
    ax1.set_ylabel(r"$v=P_y/P_z$")
    ax1.set_xlim(-0.27, 0.05)
    ax1.set_ylim(-0.82, 0.82)
    ax1.set_aspect("equal")
    ax1.grid(True, alpha=0.28)
    ax1.legend(loc="upper left", fontsize=8.5, frameon=True)

    fig.suptitle("A real curved edge leaves the axis-aligned bounding box of the straight triangle", fontsize=15, color="#18324b", fontweight="bold", y=.98)
    fig.text(.5, .015, r"$\beta=(0.8,0,0)$, $B_1=(0.8,-25/36,1)$, $B_2=(0.8,25/36,1)$, $B_3=(0.6,0,1)$.  The endpoints have $u=-5/27$, while the true midpoint has $u=0$.", ha="center", fontsize=9.5, color="#566d79")
    fig.savefig(FIGURES / "curved_edge_outside_bbox.png", dpi=240, bbox_inches="tight")
    fig.savefig(FIGURES / "curved_edge_outside_bbox.pdf", bbox_inches="tight")
    plt.close(fig)


def make_html(g: dict[str, object]) -> None:
    vertices = g["vertices"]
    edges = g["edges"]
    midpoint = g["midpoint_screen"]
    xmin, xmax, ymin, ymax = g["bbox"]
    # A Plotly page lets the reader zoom the exact bulge and inspect both axes.
    tri = vertices[[0, 1, 2]]
    edge_data = [e.tolist() for e in edges]
    payload = {
        "vertices": vertices.tolist(),
        "edges": edge_data,
        "midpoint": midpoint.tolist(),
        "bbox": [float(xmin), float(xmax), float(ymin), float(ymax)],
    }
    data = json.dumps(payload, separators=(",", ":"))
    html = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Curved edge outside the straight triangle bounding box</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>html,body{{margin:0;height:100%;font-family:system-ui,sans-serif;color:#18324b}}#plot{{width:100%;height:calc(100vh - 62px)}}header{{height:62px;box-sizing:border-box;padding:10px 18px;border-bottom:1px solid #d5e1e5}}h1{{font-size:18px;margin:0 0 3px}}p{{font-size:12px;margin:0;color:#566d79}}</style></head>
<body><header><h1>Curved edge outside the straight-triangle bounding box</h1><p>Drag or zoom. The red midpoint is outside the dashed box built from the three observed vertices.</p></header><div id="plot"></div>
<script>
const D={data};
const traces=[];
const tri=D.vertices;
traces.push({{type:'scatter',mode:'lines',x:[tri[0][0],tri[1][0],tri[2][0],tri[0][0]],y:[tri[0][1],tri[1][1],tri[2][1],tri[0][1]],fill:'toself',fillcolor:'rgba(24,50,75,.10)',line:{{color:'#18324b',width:3}},name:'T^- straight triangle'}});
const b=D.bbox; traces.push({{type:'scatter',mode:'lines',x:[b[0],b[1],b[1],b[0],b[0]],y:[b[2],b[2],b[3],b[3],b[2]],line:{{color:'#18324b',width:2,dash:'dash'}},name:'bbox(T^-)'}});
for (let i=0;i<D.edges.length;i++) {{const e=D.edges[i];traces.push({{type:'scatter',mode:'lines',x:e.map(p=>p[0]),y:e.map(p=>p[1]),line:{{color:i===0?'#bf4b55':'#087f7b',width:i===0?5:3}},name:i===0?'bulging exact edge':'exact curved boundary'}});}}
traces.push({{type:'scatter',mode:'markers+text',x:tri.map(p=>p[0]),y:tri.map(p=>p[1]),text:['P1','P2','P3'],textposition:'top center',marker:{{color:'#18324b',size:9}},name:'observed vertices'}});
traces.push({{type:'scatter',mode:'markers+text',x:[D.midpoint[0]],y:[D.midpoint[1]],text:['exact midpoint M'],textposition:'top right',marker:{{color:'#bf4b55',size:12,line:{{color:'#fff',width:2}}}},name:'outside-box midpoint'}});
const layout={{margin:{{l:70,r:20,t:10,b:60}},xaxis:{{title:'u = P_x / P_z',range:[-0.27,0.05],zeroline:true,gridcolor:'#d5e1e5'}},yaxis:{{title:'v = P_y / P_z',range:[-0.82,0.82],scaleanchor:'x',scaleratio:1,gridcolor:'#d5e1e5'}},legend:{{orientation:'h',y:1.12}},annotations:[{{x:D.midpoint[0],y:D.midpoint[1],text:'outside bbox by 5/27<br>= 30 pixels at f=162',showarrow:true,arrowcolor:'#bf4b55',ax:90,ay:-50}}]}};
Plotly.newPlot('plot',traces,layout,{{responsive:true,displaylogo:false}});
</script></body></html>'''
    (ROOT / "curved_edge_counterexample.html").write_text(html, encoding="utf-8")


def main() -> None:
    g = geometry()
    make_static(g)
    make_html(g)
    print(ROOT / "curved_edge_counterexample.html")
    print(FIGURES / "curved_edge_outside_bbox.png")
    print("screen vertices:", g["vertices"])
    print("screen midpoint:", g["midpoint_screen"])
    print("straight bbox:", g["bbox"])


if __name__ == "__main__":
    main()
