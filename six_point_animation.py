"""Animated explanation of the six-point support construction.

The animation uses a fixed simultaneous triangle B_i and a constant velocity
beta. For each barycentric lambda it shows the true point P(B), the vertex
interpolation P^-_lambda and the tangent interpolation P^+_lambda. The true
point lies on the segment joining the latter two because
  g dot B <= s(B) <= sum lambda_i s_i.
"""
from pathlib import Path
from io import BytesIO
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.animation import PillowWriter
from scipy.spatial import ConvexHull

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'paper_figures'; OUT.mkdir(exist_ok=True)
NAVY='#17324d'; TEAL='#087f7b'; GOLD='#b5710b'; RED='#bf4b55'; BLUE='#37668e'; CYAN='#65cfc2'; MUTED='#5a7180'; PALE='#eef5f7'; GRID='#d1dfe2'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9.5,'axes.titleweight':'bold','axes.titlecolor':NAVY})

beta=.80
bvec=np.array([beta,0.,0.])
# A fixed plane at z=4.5 makes the world-space picture readable and leaves
# the perspective divide as a simple scale. The construction is still 3-D.
B=np.array([[-1.05,-.82,4.50],[-.78,1.02,4.50],[1.12,-.30,4.50]],float)

def delay(x):
    h=x@bvec; k=1-beta*beta
    F=np.sqrt(h*h+k*np.sum(x*x,axis=-1))
    return (F-h)/k

def emission(x):
    s=delay(x)
    return x-bvec*s[...,None]

M=B.mean(axis=0)
s_i=delay(B)
s_M=delay(M)
F_M=np.sqrt((M@bvec)**2+(1-beta*beta)*np.dot(M,M))
g=emission(M)[0] if emission(M).ndim==2 else emission(M)
# emission(M) is a 3-vector and g is its normalized support gradient.
g=g/F_M
Pminus=emission(B)
Pplus=B-bvec*(B@g)[:,None]

# Barycentric animation path: edges and an interior return path.
A=np.array([1.,0.,0.]); C=np.array([0.,0.,1.]); D=np.array([0.,1.,0.])
segments=[]
for u,v in [(A,D),(D,C),(C,A),(A,(A+D+C)/3),( (A+D+C)/3,D),(D,(A+D+C)/3),((A+D+C)/3,C),(C,(A+D+C)/3)]:
    q=np.linspace(0,1,13)[:,None]
    segments.extend((1-q)*u+q*v)
lam=np.array(segments)
# Close a short pause at the end.
lam=np.vstack([lam, np.repeat(lam[-1][None,:],8,axis=0)])

def world2(a): return np.asarray(a)[...,:2]
def image2(a):
    a=np.asarray(a)
    return a[...,:2]/a[...,2,None]
B2=world2(B); pm2=image2(Pminus); pp2=image2(Pplus)
# Surface samples for a filled point cloud and boundary curves.
grid=[]
for i in range(41):
    u=i/40
    for j in range(41-i):
        v=j/40
        l=np.array([1-u-v,u,v])
        grid.append(emission(l@B))
Pgrid=image2(np.array(grid))
hull=ConvexHull(np.vstack([pm2,pp2])).vertices
hullpts=np.vstack([pm2,pp2])[hull]
# scalar path values
s_true=np.array([delay(l@B) for l in lam])
s_sec=lam@s_i
s_tan=np.array([g@(l@B) for l in lam])


def setup(ax):
    ax.set_facecolor('#fbfcfd'); ax.grid(False); ax.set_aspect('equal')
    for s in ax.spines.values(): s.set_color('#d9e4e7')
    ax.tick_params(labelsize=7,colors=MUTED)

def arrow(ax,xy,xytext,text,color):
    ax.annotate(text,xy=xy,xytext=xytext,color=color,fontsize=8.5,
                arrowprops=dict(arrowstyle='->',color=color,lw=1))

def frame(k):
    fig,axs=plt.subplots(2,2,figsize=(11.4,7.0),gridspec_kw={'wspace':.27,'hspace':.34})
    fig.patch.set_facecolor('white')
    l=lam[k]; Bq=l@B; Pq=emission(Bq)
    Pm=l@Pminus; Pp=l@Pplus
    Pmi=image2(Pm); Ppi=image2(Pp); Pqi=image2(Pq)
    for ax in axs.flat: setup(ax)
    fig.suptitle('Six-point conservative support: the true point stays between two linear interpolants',fontsize=15,fontweight='bold',color=NAVY,y=.985)
    # panel A: simultaneous triangle and lambda
    ax=axs[0,0]; ax.set_title('A  Simultaneous triangle $B_i$',loc='left',fontsize=11)
    ax.add_patch(Polygon(B2,closed=True,facecolor='#dbe8f1',edgecolor=BLUE,lw=2))
    ax.plot(np.r_[B2[:,0],B2[0,0]],np.r_[B2[:,1],B2[0,1]],'--',color=BLUE,lw=1)
    for i,p in enumerate(B2):
        ax.scatter(*p,s=52,color=NAVY,zorder=4); ax.text(p[0]+.06,p[1]+.08,fr'$B_{i+1}$',color=NAVY,fontsize=11)
        ax.plot([Bq[0],p[0]],[Bq[1],p[1]],'--',color=GRID,lw=.8)
    ax.scatter(*world2(Bq),s=82,color=RED,zorder=5)
    ax.text(Bq[0]+.06,Bq[1]+.08,r'$B(\lambda)$',color=RED,fontsize=10)
    ax.text(-1.42,-1.18,fr'$\lambda=({l[0]:.2f},{l[1]:.2f},{l[2]:.2f})$',color=RED,fontsize=9)
    ax.set_xlim(-1.45,1.48);ax.set_ylim(-1.22,1.28)
    # panel B: true transformed surface and support triangles
    ax=axs[0,1]; ax.set_title('B  Past-light-cone surface in event space',loc='left',fontsize=11)
    ax.scatter(Pgrid[:,0],Pgrid[:,1],s=2,c=TEAL,alpha=.14,rasterized=True)
    ax.add_patch(Polygon(pm2,closed=True,facecolor='#d8f0eb',edgecolor=TEAL,lw=2,alpha=.65))
    ax.add_patch(Polygon(pp2,closed=True,facecolor='#fff0d6',edgecolor=GOLD,lw=1.9,alpha=.46))
    ax.plot(np.r_[pm2[:,0],pm2[0,0]],np.r_[pm2[:,1],pm2[0,1]],color=TEAL,lw=2)
    ax.plot(np.r_[pp2[:,0],pp2[0,0]],np.r_[pp2[:,1],pp2[0,1]],color=GOLD,lw=2,ls='--')
    for i,p in enumerate(pm2):
        ax.scatter(*p,s=40,color=TEAL,zorder=5); ax.text(p[0]-.14,p[1]-.18,fr'$P_{i+1}^-$',color=TEAL,fontsize=8.8)
    for i,p in enumerate(pp2):
        ax.scatter(*p,s=48,marker='D',facecolors='white',edgecolors=GOLD,lw=1.7,zorder=5); ax.text(p[0]+.05,p[1]+.14,fr'$P_{i+1}^+$',color=GOLD,fontsize=8.8)
    ax.plot([Pmi[0],Ppi[0]],[Pmi[1],Ppi[1]],color=RED,lw=2,ls=':')
    ax.scatter(*Pqi,s=82,color=RED,zorder=6);ax.scatter(*Pmi,s=52,facecolors='white',edgecolors=TEAL,lw=1.6,zorder=6);ax.scatter(*Ppi,s=52,marker='D',facecolors='white',edgecolors=GOLD,lw=1.6,zorder=6)
    ax.text(Pqi[0]+.06,Pqi[1]+.08,r'$P(B(\lambda))$',color=RED,fontsize=9)
    ax.set_xlim(-2.30,-.35);ax.set_ylim(-1.00,.90)
    arrow(ax,(-1.50,.5),(-2.18,.66),'true mapped surface',TEAL)
    # panel C scalar inequalities
    ax=axs[1,0]; ax.set_title('C  Why the segment is conservative',loc='left',fontsize=11)
    x=np.arange(len(lam)); ax.plot(x,s_sec,color=TEAL,lw=2,label=r'$\sum_i\lambda_i s_i$ (vertex secant)');ax.plot(x,s_tan,color=GOLD,lw=2,ls='--',label=r'$g\cdot B(\lambda)$ (tangent)');ax.plot(x,s_true,color=RED,lw=2.4,label=r'$s(B(\lambda))$ (true)')
    ax.fill_between(x,s_tan,s_sec,color='#f7e1ae',alpha=.5)
    ax.axvline(k,color=RED,lw=1.5,ls=':'); ax.scatter([k],[s_true[k]],color=RED,s=35,zorder=4)
    ax.set_xlim(0,len(lam)-1);ax.set_ylabel('light distance $s$',fontsize=8);ax.set_xlabel('barycentric path index',fontsize=8);ax.legend(fontsize=7,loc='lower right',frameon=False)
    # The inequality is repeated in the footer so the plot stays uncluttered.
    # panel D: correspondence and six points
    ax=axs[1,1]; ax.set_title('D  The moving point and the two support points',loc='left',fontsize=11)
    ax.add_patch(Polygon(hullpts,closed=True,facecolor='#fff5e0',edgecolor=GOLD,lw=1.6,alpha=.45))
    ax.add_patch(Polygon(pm2,closed=True,facecolor='#d8f0eb',edgecolor=TEAL,lw=1.7,alpha=.55))
    ax.add_patch(Polygon(pp2,closed=True,facecolor='#fff0d6',edgecolor=GOLD,lw=1.7,ls='--',alpha=.35))
    ax.plot([Pmi[0],Pqi[0]],[Pmi[1],Pqi[1]],color=TEAL,lw=1.8)
    ax.plot([Pqi[0],Ppi[0]],[Pqi[1],Ppi[1]],color=GOLD,lw=1.8)
    ax.scatter(*Pmi,s=65,facecolors='white',edgecolors=TEAL,lw=2,zorder=5);ax.scatter(*Ppi,s=65,marker='D',facecolors='white',edgecolors=GOLD,lw=2,zorder=5);ax.scatter(*Pqi,s=90,color=RED,zorder=6)
    ax.text(Pmi[0]-.15,Pmi[1]-.18,r'$P^-_\lambda$',color=TEAL,fontsize=10);ax.text(Ppi[0]+.06,Ppi[1]+.10,r'$P^+_\lambda$',color=GOLD,fontsize=10);ax.text(Pqi[0]+.07,Pqi[1]+.08,r'$P_\lambda$',color=RED,fontsize=10)
    ax.text(-2.24,-.92,'$P^-_\lambda$ and $P^+_\lambda$ are affine in $\lambda$;\n$P_\lambda$ is the nonlinear light-cone point.',color=NAVY,fontsize=8.5)
    ax.set_xlim(-2.30,-.35);ax.set_ylim(-1.00,.90)
    # common footer
    fig.text(.5,.012,'At every barycentric coordinate $\lambda$, the exact point lies on the segment $[P^-_\lambda,P^+_\lambda]$.',ha='center',fontsize=10,color=NAVY)
    bio=BytesIO(); fig.savefig(bio,format='png',dpi=150,bbox_inches='tight',facecolor='white');plt.close(fig);bio.seek(0)
    from PIL import Image
    return Image.open(bio).convert('RGB')

if __name__=='__main__':
    from PIL import Image
    # Render a compact 40-frame loop at 7 fps. The first frame is also emitted
    # as a high-resolution PNG suitable for a LaTeX static figure.
    frames=[frame(i) for i in range(len(lam))]
    frames[0].save(OUT/'six_point_support_animation.gif',save_all=True,append_images=frames[1:],duration=140,loop=0,optimize=False)
    mid=min(range(len(lam)), key=lambda i: np.linalg.norm(lam[i]-(A+D+C)/3))
    frames[mid].save(OUT/'six_point_support_frame.png')
    print('wrote',OUT/'six_point_support_animation.gif',OUT/'six_point_support_frame.png',len(frames),'frames')

