"""High-resolution figures for the plain-language six-point derivation."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, FancyArrowPatch

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "paper_figures"
OUT.mkdir(exist_ok=True)
NAVY = "#18324b"
TEAL = "#087f7b"
GOLD = "#b5710b"
RED = "#bf4b55"
GRID = "#d5e1e5"
PALE = "#e7f0f5"

# A 2-D schematic of the 3-D observer coordinates.
B = np.array([[-1.15, -.76], [-.48, 1.05], [1.20, -.60]], float)
v = np.array([.42, .13])
v2 = float(v @ v)

def time_at(b):
    b = np.asarray(b)
    h = float(v @ b)
    return (-h - np.sqrt(h*h + (1-v2)*float(b @ b))) / (1-v2)

def p_at(b):
    t = time_at(b)
    return np.asarray(b) + v*t

times = np.array([time_at(x) for x in B])
P = B + times[:,None]*v
bc = B.mean(axis=0)
tc = time_at(bc)
pc = bc + v*tc
grad_t = -(bc + v*tc) / (float(v @ (bc + v*tc)) - tc)
tangent_times = tc + (B-bc) @ grad_t
Q = B + tangent_times[:,None]*v


def finish(ax, title):
    ax.set_aspect("equal")
    ax.set_facecolor("#fbfcfd")
    ax.grid(True, color=GRID, lw=.6, alpha=.7)
    ax.set_title(title, loc="left", color=NAVY, fontsize=12, fontweight="bold", pad=8)
    ax.tick_params(labelsize=8, colors="#6b818b")


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=.12)
    fig.savefig(OUT / f"{name}.png", dpi=240, bbox_inches="tight", pad_inches=.12)
    plt.close(fig)


def figure_one():
    fig, axs = plt.subplots(1, 2, figsize=(12, 5.4), gridspec_kw={"wspace":.22})
    fig.suptitle("The first triangle is a straight-edge approximation", color=NAVY, fontsize=15, fontweight="bold", y=.985)
    fig.text(.5, .93, "Three vertex events are known exactly. The curved edge between them is not yet known.", ha="center", color="#566d79", fontsize=10)
    ax = axs[0]; finish(ax, "1  Reference positions at time $t=0$")
    ax.add_patch(Polygon(B, closed=True, facecolor=PALE, edgecolor=NAVY, lw=2, ls="--"))
    ax.scatter(B[:,0], B[:,1], s=48, color=NAVY, zorder=5)
    for i, b in enumerate(B, 1):
        ax.text(b[0]+.06, b[1]+.08, rf"$b_{i}$", fontsize=12, color=NAVY, fontweight="bold")
    ax.scatter([bc[0]], [bc[1]], s=42, color=RED, zorder=6)
    ax.text(bc[0]+.08, bc[1]-.18, r"reference point $b_c$", color=RED, fontsize=9)
    ax.add_patch(FancyArrowPatch((-.05,-1.38),(.72,-1.38), arrowstyle="->", mutation_scale=12, color=GOLD, lw=2))
    ax.text(.34,-1.55,r"motion direction $v$",ha="center",color=GOLD,fontsize=9)
    ax.set_xlim(-1.75,1.75); ax.set_ylim(-1.75,1.45)
    ax.text(-1.62,1.25,r"same material triangle",color=NAVY,fontsize=9)

    ax = axs[1]; finish(ax, "2  What the observer receives at time $0$")
    ax.add_patch(Polygon(P, closed=True, facecolor="#e8eef4", edgecolor=NAVY, lw=2, ls="--"))
    ax.scatter(P[:,0], P[:,1], s=48, color=NAVY, zorder=5)
    # exact curved edges
    for a,b in [(0,1),(1,2),(2,0)]:
        u=np.linspace(0,1,220)
        bb=(1-u)[:,None]*B[a]+u[:,None]*B[b]
        pp=bb+np.array([time_at(x) for x in bb])[:,None]*v
        ax.plot(pp[:,0],pp[:,1],color=TEAL,lw=3,zorder=4)
    for i,p in enumerate(P,1):
        ax.text(p[0]+.06,p[1]+.08,rf"$p_{i},\ t_{i}={times[i-1]:.2f}$",fontsize=10,color=NAVY)
    ax.text(-1.63,1.24,r"dark triangle: $\sum_i\lambda_i(p_i,t_i)$",color=NAVY,fontsize=9)
    ax.text(-1.63,1.05,"teal curves: exact light-cone image",color=TEAL,fontsize=9)
    ax.text(-1.63,-1.56,"The straight edges are only the first approximation.",color="#566d79",fontsize=9)
    ax.set_xlim(-1.75,1.75); ax.set_ylim(-1.75,1.45)
    save(fig,"straight_triangle_derivation")


def figure_two():
    fig, axs = plt.subplots(1,2,figsize=(12,5.4),gridspec_kw={"wspace":.22})
    fig.suptitle("The second triangle comes from a tangent estimate of emission time", color=NAVY, fontsize=15, fontweight="bold", y=.985)
    fig.text(.5,.93,"The same material parameter is used in the time diagram and in the spatial diagram.",ha="center",color="#566d79",fontsize=10)
    # time plot along edge b1-b2
    ax=axs[0]
    ax.set_facecolor("#fbfcfd"); ax.grid(True,color=GRID,lw=.6,alpha=.7)
    ax.set_title("1  One edge: time bounds",loc="left",color=NAVY,fontsize=12,fontweight="bold",pad=8)
    u=np.linspace(0,1,500)
    bb=(1-u)[:,None]*B[0]+u[:,None]*B[1]
    tt=np.array([time_at(x) for x in bb])
    tline=(1-u)*times[0]+u*times[1]
    ttan=tc + (bb-bc)@grad_t
    ax.plot(u,tline,color=NAVY,lw=2.2,ls="--",label=r"$t_{\rm straight}(\lambda)$")
    ax.plot(u,tt,color=TEAL,lw=3,label=r"$t_{\rm true}(\lambda)$")
    ax.plot(u,ttan,color=GOLD,lw=2.2,ls="-.",label=r"$t_{\rm tangent}(\lambda)$")
    ax.scatter([0,1],[times[0],times[1]],color=NAVY,s=35,zorder=5)
    ax.set_xlabel(r"material parameter $\lambda$ on edge $b_1\!\to\!b_2$",color="#566d79")
    ax.set_ylabel("emission time",color="#566d79")
    ax.legend(frameon=True,facecolor="white",edgecolor=GRID,fontsize=8,loc="lower right")
    ax.text(.04, .94, r"$t_{\rm straight}\leq t_{\rm true}\leq t_{\rm tangent}$",transform=ax.transAxes,color=NAVY,fontsize=10,fontweight="bold")
    # spatial triangle plot
    ax=axs[1]; finish(ax,"2  Two spatial triangles and the true curve")
    ax.add_patch(Polygon(P,closed=True,facecolor="#18324b",alpha=.10,edgecolor=NAVY,lw=2))
    ax.add_patch(Polygon(Q,closed=True,facecolor=GOLD,alpha=.14,edgecolor=GOLD,lw=2))
    for a,b in [(0,1),(1,2),(2,0)]:
        u2=np.linspace(0,1,220)
        bb2=(1-u2)[:,None]*B[a]+u2[:,None]*B[b]
        pp2=bb2+np.array([time_at(x) for x in bb2])[:,None]*v
        ax.plot(pp2[:,0],pp2[:,1],color=TEAL,lw=3)
    ax.scatter(P[:,0],P[:,1],s=40,color=NAVY,zorder=5)
    ax.scatter(Q[:,0],Q[:,1],s=52,facecolors="white",edgecolors=GOLD,marker="D",zorder=6)
    for i,p in enumerate(P,1): ax.text(p[0]-.03,p[1]-.18,rf"$p_{i}$",color=NAVY,fontsize=10,ha="center")
    for i,q in enumerate(Q,1): ax.text(q[0]+.05,q[1]+.08,rf"$\tilde{{p}}_{i}$",color=GOLD,fontsize=10)
    # selected point at edge midpoint
    lam=np.array([.5,.5,0.])
    bmid=lam@B; s_mid=time_at(bmid); p_mid=bmid+v*s_mid
    ps=lam@P; qs=lam@Q
    ax.plot([ps[0],qs[0]],[ps[1],qs[1]],color="#566d79",lw=1.5,ls=":")
    ax.scatter([p_mid[0]],[p_mid[1]],s=70,color=TEAL,edgecolors="white",zorder=8)
    ax.text(p_mid[0]+.08,p_mid[1]+.08,r"true point",color=TEAL,fontsize=9)
    ax.text(-1.67,1.27,"blue: straight-edge triangle",color=NAVY,fontsize=9)
    ax.text(-1.67,1.08,"gold: tangent-time safety triangle",color=GOLD,fontsize=9)
    ax.text(-1.67,.89,"teal: exact curved image",color=TEAL,fontsize=9)
    ax.text(-1.67,-1.57,"same $\lambda$ gives the dotted segment",color="#566d79",fontsize=9)
    ax.set_xlim(-1.8,1.85); ax.set_ylim(-1.75,1.48)
    save(fig,"support_triangle_derivation")

if __name__ == "__main__":
    figure_one(); figure_two()
