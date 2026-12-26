"""Generate explanatory figures for the English LaTeX draft.

The diagrams are deliberately schematic. They expose the construction used by
the renderer instead of pretending that a projected curve is a straight mesh.
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle, Circle, FancyArrowPatch
from matplotlib.path import Path as MPath
from matplotlib.patches import PathPatch

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "paper_figures"
OUT.mkdir(exist_ok=True)
NAVY = "#18324b"
TEAL = "#087f7b"
CYAN = "#62cfc3"
GOLD = "#b5710b"
ORANGE = "#dc9140"
RED = "#bf4b55"
PALE = "#eef5f7"
GRID = "#c8d8dd"


def setup(ax, title=None):
    ax.set_aspect("equal")
    ax.set_facecolor("#fbfcfd")
    ax.axis("off")
    if title:
        ax.set_title(title, loc="left", color=NAVY, fontsize=10.5, fontweight="bold", pad=7)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=.08)
    fig.savefig(OUT / f"{name}.png", dpi=220, bbox_inches="tight", pad_inches=.08)
    plt.close(fig)


def past_cone():
    fig, ax = plt.subplots(figsize=(9, 4.4))
    setup(ax, "A photograph samples world-lines on the observer's past light cone")
    ax.set_xlim(-4.8, 4.8); ax.set_ylim(-3.1, 2.8)
    # space-time cone, with t upward and x horizontal
    ax.fill([-1.0, 0, 1.0, 0], [0, -2.4, 0, -2.4], color="#dce9f0", alpha=.9)
    ax.plot([-1, 0, 1], [0, -2.4, 0], color=NAVY, lw=2.2)
    ax.plot([0, 0], [-2.55, 2.15], color=GRID, lw=1.2)
    ax.plot([-4.2, 4.2], [0, 0], color=GRID, lw=1.2)
    ax.annotate("space", (4.2, 0), xytext=(4.1, .15), color=GRID, ha="right", fontsize=10)
    ax.annotate("time", (0, 2.15), xytext=(.13, 2.15), color=GRID, fontsize=10)
    # observer and moving material points
    ax.scatter([0], [0], s=70, color=RED, zorder=5)
    ax.text(.17, .12, "reception event O", color=RED, fontsize=10)
    for x0, slope, label in [(-2.9,.18,"A"), (-1.5,-.10,"B"), (2.0,.12,"C")]:
        ax.plot([x0, x0+slope*2.4], [2.4, 0], color=TEAL, lw=2)
        xe=x0+slope*2.4
        ax.scatter([xe], [-abs(xe)], s=48, color=TEAL, zorder=5)
        ax.text(x0-.08, 2.52, label, color=TEAL, fontsize=11, fontweight="bold")
    # event labels and rays
    for x, y, lab in [(-1, -2.4, "E_A"), (0,-2.4,"E_B"), (1,-2.4,"E_C")]:
        ax.scatter([x], [y], s=40, color=NAVY, zorder=6)
        ax.text(x+.12, y-.27, lab, color=NAVY, fontsize=10)
    ax.annotate("past light cone", (-.9,-1.25), xytext=(-3.4,-1.08), color=NAVY,
                arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.2), fontsize=10)
    ax.text(2.2,-2.72,r"event position $\mathbf{p}=s\mathbf{d}$", color=NAVY, fontsize=10)
    save(fig, "past_light_cone")


def curved_edge(ax, p0, p1, bend=.36, color=TEAL, lw=3, label=None):
    p0=np.asarray(p0); p1=np.asarray(p1); d=p1-p0
    mid=(p0+p1)/2 + bend*np.array([-d[1],d[0]])
    path=MPath([p0, mid, p1], [MPath.MOVETO,MPath.CURVE3,MPath.CURVE3])
    ax.add_patch(PathPatch(path, fill=False, color=color, lw=lw))
    if label: ax.text(*mid, label, color=color, fontsize=10)


def six_point_bound():
    fig, axs = plt.subplots(1,3,figsize=(13.2,4.3), gridspec_kw={"wspace":.12})
    # panel 1 material triangle and curved image surface
    ax=axs[0]; setup(ax,"1  Map material points")
    ax.set_xlim(-1.7,1.8);ax.set_ylim(-1.5,1.45)
    tri=np.array([[-1.25,-.9],[-.9,1.0],[1.25,-.72]])
    ax.add_patch(Polygon(tri,closed=True,facecolor="#dce7f2",edgecolor=NAVY,lw=2,ls="--"))
    # curved edges in projected/emission plane
    curved_edge(ax,tri[0],tri[1],.18);curved_edge(ax,tri[1],tri[2],.30);curved_edge(ax,tri[2],tri[0],-.30)
    ax.scatter(tri[:,0],tri[:,1],s=45,color=NAVY,zorder=5)
    for i,p in enumerate(tri):ax.text(p[0]+.08,p[1]+.09,rf"$P_{i+1}^-$",color=NAVY,fontsize=10)
    aux=tri + np.array([[.18,-.16],[.16,.23],[-.18,.12]])
    for p in aux:
        ax.scatter(*p,s=45,marker="D",facecolors="white",edgecolors=GOLD,lw=1.7,zorder=6)
    for p,q in zip(tri,aux):ax.plot([p[0],q[0]],[p[1],q[1]],ls=":",color=GOLD,lw=1)
    ax.text(-1.54,-1.28,r"$P_i^- = B_i-\beta s_i$",color=NAVY,fontsize=9)
    ax.text(.15,1.27,r"$P_i^+ = B_i-\beta(g\cdot B_i)$",color=GOLD,fontsize=8.8,ha="center")
    ax.text(-1.42,.05,"actual curved boundary",color=TEAL,fontsize=9,rotation=32)
    # panel 2 convex envelope and projection
    ax=axs[1];setup(ax,"2  Six-point conservative hull")
    ax.set_xlim(-1.7,1.8);ax.set_ylim(-1.5,1.45)
    hull=np.array([[-1.4,-.93],[-.84,1.22],[1.47,-.92],[1.38,-.60],[-.73,1.34],[-1.55,-.72]])
    ax.add_patch(Polygon(hull,closed=True,facecolor="#f9edd9",edgecolor=GOLD,lw=2))
    ax.plot(*np.vstack([hull,hull[0]]).T,color=GOLD,lw=2)
    for i,p in enumerate(hull[:3]):
        ax.scatter(*p,s=45,color=NAVY,zorder=5);ax.text(p[0]+.08,p[1]+.08,rf"$P_{i+1}^-$",color=NAVY,fontsize=9)
    for i,p in enumerate(hull[3:]):
        ax.scatter(*p,s=45,marker="D",facecolors="white",edgecolors=GOLD,lw=1.7,zorder=5);ax.text(p[0]-.06,p[1]-.18,rf"$P_{i+1}^+$",color=GOLD,fontsize=9)
    ax.text(0,-1.30,"convex hull of the six points",ha="center",color=GOLD,fontsize=10,fontweight="bold")
    ax.plot([-1.18,1.25],[-.77,-.77],ls="--",color=NAVY,lw=1)
    # panel 3 screen pixels and rectangle
    ax=axs[2];setup(ax,"3  Keep candidate pixels")
    ax.set_xlim(-1.6,1.8);ax.set_ylim(-1.5,1.45)
    for x in np.arange(-1.3,1.5,.22): ax.plot([x,x],[-1.22,1.18],color=GRID,lw=.45)
    for y in np.arange(-1.2,1.2,.22): ax.plot([-1.3,1.5],[y,y],color=GRID,lw=.45)
    ax.add_patch(Rectangle((-.95,-.84),1.82,1.67,fill=False,edgecolor=GOLD,ls="--",lw=2))
    curve=np.array([[-.92,-.66],[-.55,-.37],[-.05,-.02],[.43,.45],[.80,.82]])
    ax.plot(curve[:,0],curve[:,1],color=TEAL,lw=3)
    ax.plot(curve[:,0],-curve[:,1],color=TEAL,lw=3)
    ax.fill_between(curve[:,0],-curve[:,1],curve[:,1],color=CYAN,alpha=.35)
    ax.scatter([.22],[.19],s=75,facecolors="white",edgecolors=TEAL,lw=2,zorder=6)
    ax.scatter([1.15],[.86],s=75,marker="x",color=RED,lw=2,zorder=6)
    ax.annotate("A: test the true curve",(.22,.19),xytext=(-.88,1.20),color=TEAL,fontsize=9,
                arrowprops=dict(arrowstyle="->",color=TEAL,lw=1))
    ax.annotate("B: reject outside",(1.15,.86),xytext=(.54,1.20),color=RED,fontsize=9,
                arrowprops=dict(arrowstyle="->",color=RED,lw=1))
    ax.text(0,-1.40,"rectangle is conservative; fragments are exact",ha="center",color=NAVY,fontsize=9.5)
    save(fig,"six_point_bound")


def fragment_intersection():
    fig, axs=plt.subplots(1,2,figsize=(10.5,4.2),gridspec_kw={"wspace":.2})
    ax=axs[0];setup(ax,"Fragment stage: inverse ray")
    ax.set_xlim(-1.5,1.6);ax.set_ylim(-1.35,1.4)
    tri=np.array([[-1.1,-.85],[-.65,1.0],[1.2,-.65]])
    ax.add_patch(Polygon(tri,facecolor="#dce7f2",edgecolor=NAVY,lw=2))
    ax.text(-.9,-1.12,"rest-frame triangle",color=NAVY,fontsize=9)
    path=np.array([[-1.3,-1.05],[-.95,-.55],[-.47,-.05],[-.02,.31],[.45,.55],[.93,.69],[1.36,.73]])
    ax.plot(path[:,0],path[:,1],color=TEAL,lw=2.8)
    ax.scatter([-.47,.45],[ -.05,.55],color=RED,s=45,zorder=5)
    ax.text(-.7,.10,r"$s_1$",color=RED,fontsize=10);ax.text(.5,.70,r"$s_2$",color=RED,fontsize=10)
    ax.annotate("q(s) = inverse light ray",(.02,.31),xytext=(-1.37,1.18),color=TEAL,fontsize=9,
                arrowprops=dict(arrowstyle="->",color=TEAL,lw=1))
    ax.text(-1.3,-1.30,"check plane equation and barycentric coordinates",color=NAVY,fontsize=8.8)
    ax=axs[1];setup(ax,"Root isolation for $F(s)$")
    s=np.linspace(0,1,500);F=(s-.26)*(s-.71)*(1+.3*np.sin(9*s))
    ax.set_xlim(0,1);ax.set_ylim(-.25,.25)
    ax.axhline(0,color=GRID,lw=1);ax.plot(s,F,color=TEAL,lw=2.3)
    for x,lab in [(.26,"first valid root"),(.71,"later root")]:
        ax.scatter([x],[0],s=45,color=RED,zorder=5);ax.text(x+.02,.055,lab,color=RED,fontsize=9)
    for x in [.1,.38,.58,.83]:ax.axvline(x,color=GOLD,ls="--",lw=.8)
    ax.text(.02,.22,r"$F(s)=n\cdot q(s)-h$",color=NAVY,fontsize=10)
    ax.text(.02,-.22,"discard intervals with a Taylor bound; split near stationary points",color=NAVY,fontsize=8.5)
    save(fig,"fragment_intersection")


def rotation_envelope():
    fig,axs=plt.subplots(1,2,figsize=(10.5,4.2),gridspec_kw={"wspace":.18})
    ax=axs[0];setup(ax,"Rotation: arc envelope")
    ax.set_xlim(-1.45,1.55);ax.set_ylim(-1.45,1.45)
    theta=np.linspace(-.95,.98,180);r=1.0
    arc=np.c_[r*np.cos(theta),r*np.sin(theta)]
    ax.plot(arc[:,0],arc[:,1],color=TEAL,lw=3)
    p0,p1=arc[0],arc[-1]; ax.scatter([p0[0],p1[0]],[p0[1],p1[1]],s=45,color=NAVY,zorder=5)
    tan0=np.array([-np.sin(theta[0]),np.cos(theta[0])]);tan1=np.array([-np.sin(theta[-1]),np.cos(theta[-1])])
    A=np.column_stack([tan0,-tan1]);uv=np.linalg.solve(A,p1-p0); inter=p0+uv[0]*tan0
    ax.add_patch(Polygon([p0,p1,inter],facecolor="#f9edd9",edgecolor=GOLD,lw=1.8,alpha=.8))
    ax.plot([p0[0],inter[0]],[p0[1],inter[1]],ls="--",color=GOLD);ax.plot([p1[0],inter[0]],[p1[1],inter[1]],ls="--",color=GOLD)
    ax.scatter(*inter,s=55,marker="D",facecolors="white",edgecolors=GOLD,lw=1.8,zorder=6)
    ax.text(-1.36,1.20,"endpoint",color=NAVY,fontsize=9);ax.text(.55,1.18,"endpoint",color=NAVY,fontsize=9)
    ax.text(-.28,-1.31,"arc is enclosed by endpoints + tangent intersection",ha="center",color=GOLD,fontsize=8.8)
    ax=axs[1];setup(ax,"Project and solve $F(s)$")
    ax.set_xlim(-1.55,1.55);ax.set_ylim(-1.45,1.45)
    for x in np.arange(-1.25,1.3,.22):ax.plot([x,x],[-1.2,1.2],color=GRID,lw=.45)
    for y in np.arange(-1.2,1.2,.22):ax.plot([-1.25,1.25],[y,y],color=GRID,lw=.45)
    ax.add_patch(Rectangle((-.98,-.79),1.8,1.58,fill=False,edgecolor=GOLD,ls="--",lw=2))
    ang=np.linspace(-.85,.8,150);x=.2+.72*np.cos(ang);y=.02+.93*np.sin(ang)
    ax.plot(x,y,color=TEAL,lw=3);ax.fill_between(x,y-.02,y+.02,color=CYAN,alpha=.5)
    ax.scatter([-.3],[.14],s=70,facecolors="white",edgecolors=TEAL,lw=2)
    ax.text(-1.4,1.18,"candidate pixels",color=GOLD,fontsize=9)
    ax.text(-1.38,-1.35,r"$F(s)=A(s)+B(s)\cos(\omega s)+C(s)\sin(\omega s)$",color=NAVY,fontsize=8.6)
    ax.text(.18,.24,"nearest valid root",color=TEAL,fontsize=9)
    save(fig,"rotation_envelope")


def pipeline():
    fig,ax=plt.subplots(figsize=(11,2.7)); setup(ax,"One triangle, one frame, four GPU stages")
    ax.set_xlim(0,11);ax.set_ylim(0,2.4)
    boxes=[("1","World-line model","q -> p(t)"),("2","Conservative envelope","six points / arcs"),("3","Candidate raster","screen rectangle"),("4","Fragment solve","nearest valid root")]
    for i,(n,a,b) in enumerate(boxes):
        x=.25+i*2.7
        ax.add_patch(Rectangle((x,.64),2.05,1.05,facecolor="#e4f4f1" if i in [1,3] else PALE,edgecolor=TEAL,lw=1.6))
        ax.text(x+.18,1.40,n,color=TEAL,fontsize=15,fontweight="bold")
        ax.text(x+.43,1.38,a,color=NAVY,fontsize=9.4,fontweight="bold")
        ax.text(x+.43,1.05,b,color=NAVY,fontsize=9)
        if i<3:
            ax.add_patch(FancyArrowPatch((x+2.1,1.17),(x+2.55,1.17),
                                         arrowstyle="->",mutation_scale=12,
                                         color=GOLD,lw=1.6))
    save(fig,"pipeline")


if __name__ == "__main__":
    past_cone(); six_point_bound(); fragment_intersection(); rotation_envelope()


