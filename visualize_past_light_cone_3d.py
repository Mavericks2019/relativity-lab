"""Build a rotatable 2+1 dimensional spacetime diagram.

The original construction lives in (x, y, z, t).  This figure drops the
material y coordinate and keeps (x, z, t), so the observer's past light cone
is visible as an actual cone.  The script writes

* ``past_light_cone_3d.html``  -- drag to rotate, scroll to zoom, and use the
  camera button to save a screenshot;
* ``figures/past_light_cone_3d.png`` -- a paper-ready view chosen below; and
* ``figures/past_light_cone_3d.pdf`` -- the same view in vector form.

The two triangles are four-dimensional affine triangles shown in the reduced
(x, z, t) coordinates.  ``T^-`` joins the three observed vertex events.  ``T+``
uses the tangent-plane estimate of emission time and is an auxiliary support
triangle, not a second physical snapshot.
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

# A deliberately asymmetric triangle makes the different emission times easy
# to see.  Each row is (x, z) at observer time t=0.  The y coordinate is dropped.
B = np.array([
    [0.00, 4.25],
    [0.80, 5.45],
    [1.70, 4.05],
], dtype=float)
V = np.array([0.45, 0.0], dtype=float)  # (v_x, v_z), c=1


def emission_time(b: np.ndarray) -> float:
    """Return t<0 from |b+v*t|=-t for a uniform translation."""
    k = 1.0 - float(V @ V)
    h = float(V @ b)
    f = math.sqrt(h * h + k * float(b @ b))
    return -(f - h) / k


def make_geometry() -> dict[str, np.ndarray]:
    times = np.array([emission_time(b) for b in B])
    P = B + times[:, None] * V

    # Tangent plane of t(b), evaluated at the reference-triangle centroid.
    M = B.mean(axis=0)
    tc = emission_time(M)
    Pc = M + V * tc
    grad_t = -Pc / (float(V @ Pc) - tc)
    support_times = tc + (B - M) @ grad_t
    Q = B + support_times[:, None] * V

    # Dense barycentric samples of the exact intersection surface.
    n = 31
    lam_rows = []
    true_rows = []
    for i in range(n):
        for j in range(n - i):
            lam = np.array([i / (n - 1), j / (n - 1), 1.0 - (i + j) / (n - 1)])
            b = lam @ B
            t = emission_time(b)
            lam_rows.append(lam)
            true_rows.append([*(b + V * t), t])
    lam = np.asarray(lam_rows)
    true = np.asarray(true_rows)
    # Triangulation in the (lambda_1, lambda_2) parameter domain.
    tri = Triangulation(lam[:, 0], lam[:, 1])

    # Sample the three exact curved edges separately for a strong outline.
    edges = []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        u = np.linspace(0.0, 1.0, 240)
        bs = (1.0 - u)[:, None] * B[a] + u[:, None] * B[b]
        ts = np.array([emission_time(x) for x in bs])
        edges.append(np.column_stack((bs + ts[:, None] * V, ts)))

    return {
        "times": times,
        "P": P,
        "support_times": support_times,
        "Q": Q,
        "M": M,
        "tc": np.array([tc]),
        "true": true,
        "triangles": tri.triangles,
        "edges": edges,
    }


def make_cone(rmax: float, nr: int = 18, na: int = 96) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return x, z, t grids for t=-sqrt(x^2+z^2)."""
    r = np.linspace(0.0, rmax * 1.06, nr)
    a = np.linspace(0.0, 2.0 * np.pi, na)
    rr, aa = np.meshgrid(r, a, indexing="ij")
    return rr * np.cos(aa), rr * np.sin(aa), -rr


def xyz(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map reduced (x,z,t) rows to Matplotlib/Plotly x,y,z slots."""
    return points[:, 0], points[:, 1], points[:, 2]


def add_triangle(ax, points: np.ndarray, color: str, alpha: float, edge: str, linestyle: str = "-"):
    poly = Poly3DCollection([points[:, [0, 1, 2]]], facecolor=color, edgecolor=edge, alpha=alpha, linewidth=1.7)
    poly.set_linestyle(linestyle)
    ax.add_collection3d(poly)


def static_figure(g: dict[str, np.ndarray]) -> None:
    P, Q = g["P"], g["Q"]
    times, support_times = g["times"], g["support_times"]
    true = g["true"]
    rmax = max(np.linalg.norm(P, axis=1).max(), np.linalg.norm(Q, axis=1).max())
    cx, cz, ct = make_cone(rmax)

    fig = plt.figure(figsize=(11.4, 8.6))
    ax = fig.add_subplot(111, projection="3d")
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    # The cone is a reference surface.  It is deliberately transparent so all
    # three triangle constructions remain visible.
    ax.plot_surface(cx, cz, ct, color="#b9cbd6", alpha=0.18, linewidth=0, shade=False)

    B3 = np.column_stack((B, np.zeros(3)))
    P3 = np.column_stack((P, times))
    Q3 = np.column_stack((Q, support_times))
    add_triangle(ax, B3, "#4d9a80", 0.22, "#25745d", "--")
    add_triangle(ax, P3, "#18324b", 0.20, "#18324b", "-")
    add_triangle(ax, Q3, "#d39a2c", 0.18, "#b5710b", "--")

    # Exact curved intersection surface and its three curved boundaries.
    ax.plot_trisurf(true[:, 0], true[:, 1], true[:, 2], triangles=g["triangles"],
                    color="#087f7b", alpha=0.68, linewidth=0.10, edgecolor="#087f7b")
    for edge in g["edges"]:
        ax.plot(edge[:, 0], edge[:, 1], edge[:, 2], color="#075f5b", linewidth=3.0)

    # Three vertex worldlines.  Their endpoints at t=0 are the simultaneous
    # positions B_i, while their lower endpoints are the observed events P_i.
    world_colors = ["#bf4b55", "#8d4a9e", "#cf6b28"]
    for i, color in enumerate(world_colors):
        ax.plot([B[i, 0], P[i, 0]], [B[i, 1], P[i, 1]], [0.0, times[i]],
                color=color, linewidth=2.7)
        ax.scatter([B[i, 0]], [B[i, 1]], [0.0], color="#25745d", s=42, edgecolor="white", zorder=10)
        ax.scatter([P[i, 0]], [P[i, 1]], [times[i]], color="#18324b", s=45, edgecolor="white", zorder=10)
        ax.scatter([Q[i, 0]], [Q[i, 1]], [support_times[i]], color="#d39a2c", marker="D", s=42, edgecolor="white", zorder=10)
        ax.text(B[i, 0] + 0.08, B[i, 1] + 0.08, 0.04, rf"$B_{i+1}$", color="#25745d", fontsize=11)
        ax.text(P[i, 0] + 0.08, P[i, 1] + 0.08, times[i] - 0.03, rf"$P_{i+1}^-$", color="#18324b", fontsize=10)
        ax.text(Q[i, 0] + 0.08, Q[i, 1] - 0.12, support_times[i] + 0.03, rf"$P_{i+1}^+$", color="#9c6504", fontsize=10)

    # Observer and a short t=0 axis marker.
    ax.scatter([0], [0], [0], color="#bf4b55", s=60, edgecolor="white", zorder=12)
    ax.text(0.10, 0.10, 0.06, "observer O", color="#8f3340", fontsize=10)
    ax.text(float(B[:, 0].mean()), float(B[:, 1].mean()), 0.13, "B triangle at t=0", color="#25745d", fontsize=11)

    ax.set_xlabel("x  (the retained spatial coordinate)", labelpad=10, fontsize=10)
    ax.set_ylabel("z  (depth)", labelpad=10, fontsize=10)
    ax.set_zlabel("t  (emission time; t=0 at reception)", labelpad=10, fontsize=10)
    ax.set_title("Past-light-cone intersection of a translating triangle\n2+1 view: the y coordinate is compressed", pad=18, fontsize=15, color="#18324b", fontweight="bold")
    ax.set_xlim(-3.0, 3.0)
    ax.set_ylim(-1.0, 6.0)
    ax.set_zlim(times.min() * 1.08, 0.35)
    ax.set_box_aspect((1.0, 1.25, 1.15))
    ax.view_init(elev=22.0, azim=-58.0)
    ax.grid(True, alpha=0.28)

    legend = [
        Line2D([0], [0], color="#b9cbd6", linewidth=8, alpha=.6, label="past light cone  t=-√(x²+z²)"),
        Line2D([0], [0], color="#075f5b", linewidth=3, label="exact curved intersection"),
        Line2D([0], [0], color="#18324b", linewidth=2, label=r"$T^-$  straight vertex triangle"),
        Line2D([0], [0], color="#b5710b", linewidth=2, linestyle="--", label=r"$T^+$  tangent-support triangle"),
        Line2D([0], [0], color="#25745d", linewidth=2, linestyle="--", label="B triangle at t=0"),
        Line2D([0], [0], color="#8d4a9e", linewidth=2.5, label="vertex worldlines"),
    ]
    ax.legend(handles=legend, loc="upper left", bbox_to_anchor=(-0.02, 0.98), fontsize=9, frameon=True)
    fig.text(.5, .015, "The lower blue triangle contains the three observed events.  The gold triangle is calculated from the tangent-time bound; it is not another snapshot.", ha="center", fontsize=9.5, color="#566d79")
    fig.savefig(FIGURES / "past_light_cone_3d.png", dpi=240, bbox_inches="tight")
    fig.savefig(FIGURES / "past_light_cone_3d.pdf", bbox_inches="tight")
    plt.close(fig)


def write_html(g: dict[str, np.ndarray]) -> None:
    P, Q = g["P"], g["Q"]
    times, support_times = g["times"], g["support_times"]
    true = g["true"]
    tri = g["triangles"]
    rmax = max(np.linalg.norm(P, axis=1).max(), np.linalg.norm(Q, axis=1).max())
    cone_x, cone_z, cone_t = make_cone(rmax, nr=20, na=100)

    def arr(a):
        return np.asarray(a).tolist()

    B3 = np.column_stack((B, np.zeros(3)))
    P3 = np.column_stack((P, times))
    Q3 = np.column_stack((Q, support_times))
    world = [np.column_stack((np.vstack((B[i], P[i])), [0.0, times[i]])) for i in range(3)]
    edge_xyz = [edge for edge in g["edges"]]

    # Plotly's data objects are intentionally plain JSON so this file can be
    # opened directly.  The CDN script is only needed when the page is opened.
    payload = {
        "B": arr(B3), "P": arr(P3), "Q": arr(Q3),
        "true": arr(true), "tri": arr(tri), "world": [arr(x) for x in world],
        "edges": [arr(x) for x in edge_xyz],
        "cone": {"x": arr(cone_x), "z": arr(cone_z), "t": arr(cone_t)},
    }
    data_json = json.dumps(payload, separators=(",", ":"))
    html = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Past-light-cone triangle in 2+1 spacetime</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>html,body{{margin:0;height:100%;font-family:system-ui,sans-serif;background:#0b1320;color:#eef6ff}}#plot{{width:100%;height:calc(100vh - 78px)}}header{{height:78px;box-sizing:border-box;padding:10px 20px;background:#101d2e;border-bottom:1px solid #334b65;display:flex;align-items:center;justify-content:space-between;gap:16px}}h1{{font-size:19px;margin:0 0 4px;color:#f4f8fc}}p{{font-size:12px;margin:0;color:#aabacc}}.view-buttons{{display:flex;gap:8px;flex-shrink:0}}.view-buttons button{{border:1px solid #466079;border-radius:5px;background:#182a40;color:#dbe8f5;padding:7px 11px;cursor:pointer}}.view-buttons button.active{{background:#2b5b68;border-color:#56e3c6;color:#fff}}</style></head>
<body><header><div><h1>Past-light-cone intersection of a translating triangle</h1><p>Bright cyan is the exact curved intersection between the translucent T⁻ and T⁺ triangles. Drag to rotate and use the camera button to save a screenshot.</p></div><div class="view-buttons"><button id="focus-view" class="active">Focus on triangles</button><button id="overview-view">Full cone overview</button></div></header><div id="plot"></div>
<script>
const D={data_json};
const blue='#7ea6ff', gold='#ffc45c', teal='#36e3c6', green='#59d6a3', cone='#93a9bd';
function xyz(rows){{return {{x:rows.map(p=>p[0]),y:rows.map(p=>p[1]),z:rows.map(p=>p[2])}};}}
const traces=[];
traces.push({{type:'surface',x:D.cone.x,y:D.cone.z,z:D.cone.t,opacity:.12,showscale:false,colorscale:[[0,cone],[1,cone]],name:'past light cone',hoverinfo:'skip'}});
function tri(name, rows, color, opacity){{const q=xyz(rows);return {{type:'mesh3d',x:q.x,y:q.y,z:q.z,i:[0],j:[1],k:[2],color:color,opacity:opacity,name:name,flatshading:true,contour:{{show:true,color:color,width:3}},lighting:{{ambient:.85,diffuse:.65,specular:.15}},hovertemplate:name+'<extra></extra>'}};}}
function edge(rows,color,name,dash='solid',width=5){{const q=xyz(rows);return {{type:'scatter3d',mode:'lines',x:q.x,y:q.y,z:q.z,line:{{color:color,width:width,dash:dash}},name:name,hoverinfo:'skip'}};}}
traces.push(tri('B triangle at t=0',D.B,green,.08));
traces.push(edge([...D.B,D.B[0]],green,'B triangle at t=0','dash',5));
traces.push(tri('T^- straight vertex triangle',D.P,blue,.12));
traces.push(edge([...D.P,D.P[0]],blue,'T^- straight vertex triangle','dash',6));
traces.push(tri('T^+ tangent-support triangle',D.Q,gold,.12));
traces.push(edge([...D.Q,D.Q[0]],gold,'T^+ tangent-support triangle','dash',6));
const q=xyz(D.true); traces.push({{type:'mesh3d',x:q.x,y:q.y,z:q.z,i:D.tri.map(t=>t[0]),j:D.tri.map(t=>t[1]),k:D.tri.map(t=>t[2]),color:teal,opacity:.88,name:'exact curved intersection',lighting:{{ambient:.9,diffuse:.75,specular:.1}},hoverinfo:'skip'}});
for (const e of D.edges) {{traces.push(edge(e,teal,'exact curved boundary','solid',9));}}
const wc=['#f08c9b','#c39bff','#ffad68'];
for (let i=0;i<3;i++){{const q=xyz(D.world[i]);traces.push({{type:'scatter3d',mode:'lines',x:q.x,y:q.y,z:q.z,line:{{color:wc[i],width:4}},opacity:.75,name:'W'+(i+1)+' worldline',hoverinfo:'skip'}});}}
function points(rows,name,color,symbol,text){{const q=xyz(rows);return {{type:'scatter3d',mode:'markers+text',x:q.x,y:q.y,z:q.z,text:text,textposition:'top center',marker:{{size:6,color:color,symbol:symbol,line:{{color:'#f4f8fc',width:1}}}},name:name,hovertemplate:name+'<br>x=%{{x:.3f}}<br>z=%{{y:.3f}}<br>t=%{{z:.3f}}<extra></extra>'}};}}
function label(rows,text,color){{const q=xyz([rows]);return {{type:'scatter3d',mode:'text',x:q.x,y:q.y,z:q.z,text:[text],textfont:{{color:color,size:14}},showlegend:false,hoverinfo:'skip'}};}}
traces.push(points(D.B,'B_i at t=0',green,'circle',['B1','B2','B3']));
traces.push(points(D.P,'P_i^- observed events',blue,'circle',['P1^-','P2^-','P3^-']));
traces.push(points(D.Q,'P_i^+ support events',gold,'diamond',['P1^+','P2^+','P3^+']));
traces.push(label(D.B.map(p=>p).reduce((a,p)=>[a[0]+p[0]/3,a[1]+p[1]/3,a[2]+p[2]/3],[0,0,0]),'B at t=0',green));
traces.push(label(D.P.map(p=>p).reduce((a,p)=>[a[0]+p[0]/3,a[1]+p[1]/3,a[2]+p[2]/3],[0,0,0]),'T⁻',blue));
traces.push(label(D.Q.map(p=>p).reduce((a,p)=>[a[0]+p[0]/3,a[1]+p[1]/3,a[2]+p[2]/3],[0,0,0]),'T⁺',gold));
traces.push(label([0,0,0],'observer O','#ff8091'));
const axis={{titlefont:{{color:'#e3edf7'}},tickfont:{{color:'#b7c8d9'}},gridcolor:'#2c4057',zerolinecolor:'#6a8199',linecolor:'#6a8199',showbackground:true,backgroundcolor:'#0f1b2b'}};
const focusRanges={{x:[-2.7,2.1],y:[3.5,5.8],z:[-6.2,.35]}};
const overviewRanges={{x:[-3.0,3.0],y:[0,6.0],z:[-6.2,.35]}};
const layout={{margin:{{l:0,r:0,t:0,b:0}},paper_bgcolor:'#0b1320',plot_bgcolor:'#0b1320',font:{{color:'#e8f1f8'}},scene:{{bgcolor:'#0b1320',xaxis:{{...axis,title:'x · retained spatial coordinate',range:focusRanges.x}},yaxis:{{...axis,title:'z · depth',range:focusRanges.y}},zaxis:{{...axis,title:'t · emission time',range:focusRanges.z}},aspectmode:'manual',aspectratio:{{x:1.25,y:1.0,z:1.10}},camera:{{eye:{{x:1.55,y:1.45,z:1.05}},projection:{{type:'perspective'}}}}}},legend:{{bgcolor:'rgba(10,22,37,.90)',bordercolor:'#466079',borderwidth:1,font:{{size:12,color:'#e8f1f8'}},x:.01,y:.99}},showlegend:true}};
const config={{responsive:true,displaylogo:false,toImageButtonOptions:{{format:'png',filename:'past_light_cone_3d',scale:2}},modeBarButtonsToAdd:['resetCameraDefault3d']}};
Plotly.newPlot('plot',traces,layout,config).then(()=>{{
  const focusButton=document.getElementById('focus-view'), overviewButton=document.getElementById('overview-view');
  const setView=(ranges,button)=>{{Plotly.relayout('plot',{{'scene.xaxis.range':ranges.x,'scene.yaxis.range':ranges.y,'scene.zaxis.range':ranges.z,'scene.camera.eye':button===focusButton?{{x:1.55,y:1.45,z:1.05}}:{{x:1.6,y:1.55,z:1.0}}}}); focusButton.classList.toggle('active',button===focusButton); overviewButton.classList.toggle('active',button===overviewButton);}};
  focusButton.addEventListener('click',()=>setView(focusRanges,focusButton));
  overviewButton.addEventListener('click',()=>setView(overviewRanges,overviewButton));
}});
</script></body></html>'''
    (ROOT / "past_light_cone_3d.html").write_text(html, encoding="utf-8")


def main() -> None:
    geometry = make_geometry()
    static_figure(geometry)
    write_html(geometry)
    print(ROOT / "past_light_cone_3d.html")
    print(FIGURES / "past_light_cone_3d.png")


if __name__ == "__main__":
    main()
