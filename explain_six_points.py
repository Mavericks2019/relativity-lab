"""Animated explanation of the six-point envelope.

The animation uses a convex synthetic delay function only for illustration. It
shows the same barycentric material point in the simultaneous reference
triangle, the vertex-interpolation triangle, the tangent-support triangle, and
the true past-light-cone image.
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Polygon, FancyArrowPatch
from matplotlib.path import Path as MPath
from matplotlib.patches import PathPatch
from matplotlib import tri as mtri

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "paper_figures"
OUT.mkdir(exist_ok=True)

B = np.array([[-1.15, -0.78], [-0.52, 1.08], [1.16, -0.63]], dtype=float)
beta = np.array([0.52, 0.20])
base = 1.90
quad = 0.22

def sfun(x):
    x = np.asarray(x)
    return base + quad * np.sum(x*x, axis=-1)

def grad_s(x):
    return 2.0 * quad * np.asarray(x)

M = B.mean(axis=0)
s_i = sfun(B)
s_M = float(sfun(M))
g = grad_s(M)
L_i = B @ g
Pminus = B - s_i[:, None] * beta
Pplus = B - L_i[:, None] * beta

# Dense barycentric samples for the true curved image.
grid = []
for i in range(31):
    for j in range(31 - i):
        lam = np.array([i / 30, j / 30, 1.0 - (i + j) / 30])
        x = lam @ B
        ss = float(sfun(x))
        grid.append((lam, x - ss * beta))
lam_grid = np.array([g[0] for g in grid])
P_grid = np.array([g[1] for g in grid])
# triangulation in barycentric parameter domain
xy = lam_grid[:, :2]
tri = mtri.Triangulation(xy[:, 0], xy[:, 1])

# A closed path through the material triangle, with a pause near the center.
vertices = [np.array([1., 0., 0.]), np.array([0., 1., 0.]), np.array([0., 0., 1.]), np.array([1., 0., 0.])]
def moving_lambda(frame, nframes):
    # 3 edges, then a small interior loop
    q = frame / (nframes - 1)
    if q < 0.75:
        z = q / 0.75 * 3
        k = min(int(z), 2)
        a = z - k
        return (1-a) * vertices[k] + a * vertices[k+1]
    u = (q - .75) / .25
    return np.array([.34 + .11*np.cos(2*np.pi*u),
                     .33 + .10*np.sin(2*np.pi*u),
                     .33 - .11*np.cos(2*np.pi*u) - .10*np.sin(2*np.pi*u)])

def setup(ax, title):
    ax.set_aspect("equal")
    ax.set_xlim(-1.85, 2.15)
    ax.set_ylim(-1.55, 1.65)
    ax.set_facecolor("#fbfcfd")
    ax.grid(True, color="#d7e2e5", lw=.6, alpha=.6)
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color="#18324b")
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(labelsize=7, colors="#788d98")

fig, (axL, axR) = plt.subplots(1, 2, figsize=(12, 5.8), gridspec_kw={"wspace": .20})
fig.patch.set_facecolor("white")
fig.suptitle("Why the second triangle exists", fontsize=17, fontweight="bold", color="#18324b", y=.98)
fig.text(.5, .935, "The support triangle is an envelope, not a second physical snapshot", ha="center", fontsize=10, color="#566d79")

setup(axL, "1  Same material point on the reference triangle")
axL.add_patch(Polygon(B, closed=True, facecolor="#e6eef5", edgecolor="#18324b", lw=2, ls="--"))
axL.scatter(B[:,0], B[:,1], c="#18324b", s=35, zorder=5)
for i, p in enumerate(B, 1):
    axL.text(p[0]+.07, p[1]+.08, rf"$B_{i}$", color="#18324b", fontsize=11, fontweight="bold")
axL.scatter([M[0]], [M[1]], c="#bf4b55", s=45, zorder=6)
axL.text(M[0]+.07, M[1]-.18, r"reference $M$", color="#bf4b55", fontsize=9)
axL.add_patch(FancyArrowPatch((.18,-1.25),(.95,-1.25), arrowstyle="->", mutation_scale=12, color="#b5710b", lw=2))
axL.text(.56,-1.42,r"motion direction $\beta$",ha="center",color="#b5710b",fontsize=9)
active_B, active_p, active_q, active_pm = [None]*4
active_B = axL.scatter([], [], s=70, c="#087f7b", edgecolors="white", linewidths=1.5, zorder=7)
lam_text = axL.text(-1.75, 1.42, "", color="#087f7b", fontsize=10, fontweight="bold")
axL.text(-1.72,-1.44,"$\lambda$ labels one fixed material point",color="#566d79",fontsize=8.5)

setup(axR, "2  Three images of that same point")
axR.add_patch(Polygon(Pminus, closed=True, facecolor="#18324b", alpha=.12, edgecolor="#18324b", lw=2))
axR.add_patch(Polygon(Pplus, closed=True, facecolor="#b5710b", alpha=.12, edgecolor="#b5710b", lw=2))
# True curved region from mapped dense triangles
axR.scatter(P_grid[:,0], P_grid[:,1], s=3, color="#62cfc3", alpha=0.07, zorder=1)
# True mapped boundaries
for a, b in [(0,1),(1,2),(2,0)]:
    tt = np.linspace(0,1,180)
    lam = np.zeros((len(tt),3)); lam[:,a] = 1-tt; lam[:,b] = tt
    x = lam @ B
    pp = x - sfun(x)[:,None] * beta
    axR.plot(pp[:,0], pp[:,1], color="#087f7b", lw=3, zorder=3)
# labels and vertices
for i, p in enumerate(Pminus, 1):
    axR.scatter([p[0]], [p[1]], c="#18324b", s=33, zorder=5)
    axR.text(p[0]-.03, p[1]-.18, rf"$P_{i}^-$", color="#18324b", fontsize=10, ha="center")
for i, p in enumerate(Pplus, 1):
    axR.scatter([p[0]], [p[1]], c="white", edgecolors="#b5710b", marker="D", s=45, zorder=6)
    axR.text(p[0]+.04, p[1]+.12, rf"$P_{i}^+$", color="#b5710b", fontsize=10)
axR.text(-1.68,1.39,r"$T^-=$ vertex-interpolation triangle",color="#18324b",fontsize=9)
axR.text(-1.68,1.20,r"$T^+=$ tangent-support triangle",color="#b5710b",fontsize=9)
axR.text(-1.68,1.01,r"teal curve = true light-cone image",color="#087f7b",fontsize=9)
active_plus = axR.scatter([], [], s=65, c="white", edgecolors="#b5710b", marker="D", linewidths=1.6, zorder=8)
active_true = axR.scatter([], [], s=75, c="#087f7b", edgecolors="white", linewidths=1.5, zorder=9)
active_minus = axR.scatter([], [], s=65, c="#18324b", edgecolors="white", linewidths=1.0, zorder=8)
link, = axR.plot([], [], color="#566d79", lw=1.4, ls=":", zorder=7)
labels = [axR.text(0,0,"",fontsize=9,color="#087f7b"), axR.text(0,0,"",fontsize=9,color="#b5710b"), axR.text(0,0,"",fontsize=9,color="#18324b")]
formula = fig.text(.5, .035, r"$L(\lambda)\;\leq\;s(\lambda)\;\leq\;U(\lambda)$   and   $P_{true}(\lambda)$ lies between $P^+(\lambda)$ and $P^-(\lambda)$", ha="center", fontsize=10, color="#18324b")

nframes = 100
def update(frame):
    lam = moving_lambda(frame, nframes)
    x = lam @ B
    ss = float(sfun(x))
    U = float(lam @ s_i)
    L = float(lam @ L_i)
    pminus = x - U * beta
    pplus = x - L * beta
    ptrue = x - ss * beta
    active_B.set_offsets([x])
    active_plus.set_offsets([pplus])
    active_true.set_offsets([ptrue])
    active_minus.set_offsets([pminus])
    link.set_data([pplus[0], pminus[0]], [pplus[1], pminus[1]])
    labels[0].set_position((ptrue[0]+.08, ptrue[1]+.06)); labels[0].set_text("true point")
    labels[1].set_position((pplus[0]+.08, pplus[1]-.16)); labels[1].set_text("support")
    labels[2].set_position((pminus[0]+.08, pminus[1]+.10)); labels[2].set_text("linear")
    lam_text.set_text(rf"$\lambda=({lam[0]:.2f},{lam[1]:.2f},{lam[2]:.2f})$")
    return [active_B, active_plus, active_true, active_minus, link, *labels, lam_text]

ani = FuncAnimation(fig, update, frames=nframes, interval=90, blit=True)
ani.save(OUT / "six_point_explainer.gif", writer=PillowWriter(fps=12), dpi=120)
# Also save a representative static frame for quick viewing.
update(45)
fig.savefig(OUT / "six_point_explainer.png", dpi=180, bbox_inches="tight")
plt.close(fig)
print(OUT / "six_point_explainer.gif")
