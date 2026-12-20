"""Proposed MatSAM3 architecture. All microstructures are vector illustrations."""
from pathlib import Path
import sys
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, FancyBboxPatch, Polygon
from PIL import Image

out=Path(__file__).resolve().parent
qa=out/'qa'
qa.mkdir(exist_ok=True)
skills=Path.home()/'.codex/skills/scipilot-figure-skill/scripts'
sys.path.insert(0,str(skills))
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],
                     'svg.fonttype':'none','pdf.fonttype':42,'savefig.facecolor':'white'})
ink='#142E48'
blue='#0C64AA'
teal='#00766A'
orange='#AF4613'
purple='#6247A1'
mint='#35E3CA'
gold='#FFCB56'
H=115
f=plt.figure(figsize=(183/25.4,H/25.4),dpi=160)
ax=f.add_axes([0,0,1,1],xlim=(0,183),ylim=(0,H))
ax.axis('off')
def txt(x,y,s,c=ink,z=7.3,b=True,ha='center'):
    ax.text(x,y,s,color=c,fontsize=z,ha=ha,va='center',weight='bold' if b else 'normal',zorder=8)
def line(p,c=ink,lw=.9,ls='-',z=3):
    ax.plot(*zip(*p),lw=lw,c=c,ls=ls,solid_capstyle='round',zorder=z)
def arrow(*p,c=ink):
    if len(p)>2: line(p[:-1],c)
    ax.annotate('',xy=p[-1],xytext=p[-2],arrowprops=dict(arrowstyle='-|>',mutation_scale=8,lw=.9,color=c,shrinkA=0,shrinkB=0),zorder=4)
def rect(x,y,w,h,fc,ec='none',r=0,lw=.65,z=1):
    kw=dict(facecolor=fc,edgecolor=ec,lw=lw,zorder=z)
    p=FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0,rounding_size={r}',**kw) if r else Rectangle((x,y),w,h,**kw)
    ax.add_patch(p)
def circ(x,y,r,fc,ec='none',lw=.8):
    ax.add_patch(Circle((x,y),r,fc=fc,ec=ec,lw=lw,zorder=5))
def poly(p,c,ec='none',lw=.4):
    ax.add_patch(Polygon(p,fc=c,ec=ec,lw=lw,zorder=2))
def grid(x,y,w,h,n,m,c,shift=0):
    rgb=np.array(mpl.colors.to_rgb(c))
    for i in range(n):
        for j in range(m):
            k=.19+.78*((i*5+j*3+i*j+shift+2)%11)/10
            rect(x+i*w/n,y+j*h/m,w/n,h/m,1-k+rgb*k,'white',lw=.35,z=4)
def panel(x,y,w,h,num,code,title,c,bg):
    rect(x,y,w,h,bg,c,2)
    rect(x+2,y+h-9,17,7,c,r=1.3)
    txt(x+10.5,y+h-5.5,code,'white',8.9)
    txt(x+21,y+h-5.5,title,c,7.5,ha='left')
    txt(x+w-4,y+h-5.5,num,c,7.1)
def op(x,y,angle):
    circ(x,y,3.15,'white',blue)
    for t in [angle,angle+np.pi/2]:
        v=1.5*np.array([np.cos(t),np.sin(t)])
        line([np.array([x,y])-v,np.array([x,y])+v],blue,1,z=6)
def crystal(x,y,r,idx,scale=1):
    a=np.linspace(0,2*np.pi,120)
    rad=r*scale*(1+.11*np.cos(3*a+idx)+.06*np.sin(6*a-idx)+.035*np.cos(13*a))
    return np.stack((x+rad*np.cos(a),y+rad*.82*np.sin(a)),1)
def field(x,y,w,h,mode='raw'):
    rect(x,y,w,h,'#29394A',r=.65)
    rng=np.random.default_rng(478)
    for _ in range(165):
        u,v=rng.uniform(.03,.97,2)
        rect(x+u*w,y+v*h,w*.006,w*.006,'#627485')
    for i,(u,v,r) in enumerate([(.28,.64,.176),(.74,.73,.126),(.66,.29,.139),(.22,.18,.066),(.49,.88,.038),(.91,.45,.04)]):
        a,b,d=x+u*w,y+v*h,r*min(w,h*1.28)
        poly(crystal(a,b,d,i,1.24),mint if mode=='all' or (mode=='seed' and i==0) else '#8B99A4')
        poly(crystal(a,b,d,i),'#F5F6F6')
        if (mode=='seed' and i==0) or (mode=='search' and i<4):
            rect(a-1.44*d,b-1.19*d,2.88*d,2.38*d,'none',gold,lw=.8,z=4)
def encoder(x,y,c,visual=False):
    for k in range(3):
        rect(x+1.6*k,y+1.4*k,16,8,'white',c,1)
    grid(x+4.7,y+4.1,13,5.4,6,2,c)
    if visual:
        for j in range(3):
            for i in range(3):rect(x-1+i*1.85,y-1+j*1.85,1.85,1.85,[teal,'#8DD5CA',ink][(i+j)%3],'white',lw=.3,z=5)

# Two parallel encoders. Only the vision-language branch sees the image.
txt(2,111,'MatSAM3',ink,11,ha='left')
txt(24,111,'Proposed architecture',ink,7.5,False,'left')
rect(2,88,31,14,'#F1F0F9',purple,1.7)
txt(17.5,97.5,'Carbide',purple,8.2)
txt(17.5,92.5,'dilution band',purple,8.2)
field(2,54,31,23)
arrow((33,95),(44,95),c=purple)
arrow((38,95),(38,74),(44,74),c=purple)
circ(38,95,.75,purple)
arrow((33,65),(41,65),(41,69),(44,69),c=teal)
encoder(46,90,purple)
txt(55.5,104,'MatSciBERT',purple,8.3)
encoder(46,66,teal,True)
txt(55.5,80,'Qwen2.5-VL',teal,8.3)
arrow((66.5,95),(72,95),c=purple)
grid(73,92.5,28,5,11,1,purple)
txt(87,101.7,'Material embedding',purple,7)
arrow((66.5,71),(71,71),c=teal)
rect(72,65,30,13,'#ECF9F6',teal,1.5)
txt(87,74,'“Jagged gray rims',teal,7.1)
txt(87,69,'on bright grains”',teal,7.1)
arrow((102,95),(111,95),c=purple)
arrow((102,71),(111,71),c=teal)
panel(106,55,75.5,59,'01','MSA','Materials Semantic Adapter',blue,'#F0F7FD')
# Projection and sigmoid gate
for i,n in enumerate([3,4,3]):
    x=113+i*6
    for y in np.linspace(91,99,n):
        if i:
            for q in np.linspace(91,99,[3,4][i-1]):line([(x-6,q),(x,y)],'#859CC1',.4)
        circ(x,y,.73,'white',purple)
arrow((126.5,95),(131,95),c=purple)
grid(132,93,13,4,8,1,purple)
arrow((146,95),(150,95),c=purple)
arrow((109,95),(109,83),(114,83),c=purple)
circ(109,95,.7,purple)
z=np.linspace(-5,5,60)
line([(115,87),(115,79),(126,79)],ink,.6)
line(list(zip(120.5+z,80+6/(1+np.exp(-z)))),blue,1.25)
arrow((127,83),(131,83),c=blue)
grid(132,81,13,4,8,1,blue)
arrow((146,83),(148,83),(148,89),(153.5,89),(153.5,91.5),c=blue)
op(153.5,95,np.pi/4)
rect(112,66,19,10,'white',teal,1.3)
txt(121.5,72.9,'SAM3',teal,6.7)
txt(121.5,69,'text encoder',teal,6.6)
arrow((131.5,71),(135,71),c=teal)
grid(136,67,12,8,8,3,teal)
arrow((148,71),(150,71),c=teal)
op(153.5,71,0)
arrow((157,95),(167,95),(167,81),(153.5,81),(153.5,74.6),c=blue)
arrow((157,71),(160,71),c=blue)
grid(161,66,17,10,8,4,teal)
for i in range(4): grid(161,66+i*2.5,17,.75,8,1,purple)
txt(169.5,61.5,'Fused tokens',blue,6.7)
# Image stream and frozen segmenter
arrow((17.5,54),(17.5,48),(47,48))
rect(48,44,30,8,'#EAF0F6',r=1)
txt(63,48,'Image encoder',ink,7.2)
arrow((79,48),(85,48))
for j in range(3):
    x=86+j*2.1
    poly([(x,42),(x+10,45),(x+10,54),(x,51)],['#203855','#497CA7','#8CC4DE'][j],'white')
arrow((101,48),(141,48),(141,40))
circ(112,48,.75,ink)
arrow((112,48),(112,39.6),c=teal)
txt(121,51.5,'Dense features',teal,6.6)
arrow((169.5,58),(169.5,40),c=blue)
rect(130,2,51.5,37,ink,r=2)
txt(158,33.5,'Frozen SAM3','white',8.5)
for th in np.arange(6)*np.pi/3:
    v=np.array([np.cos(th),np.sin(th)])
    p=np.array([138,33.5])
    line([p,p+v*3.5],'white',.8)
    for s in [-1,1]:line([p+2*v,p+2.9*v+s*.9*np.array([-v[1],v[0]])],'white',.6)
field(139,5,33,23,'seed')
# Prototype retrieval
panel(64,2,60,37,'02','PCR','Prototype retrieval',teal,'#ECF9F6')
arrow((129,18),(120,18),c=teal)
poly(crystal(113,18,5,0,1.25),teal)
poly(crystal(113,18,5,0),'#ECF9F6')
grid(105,6,15,3,8,1,teal)
arrow((113,11.7),(113,9.5),c=teal)
arrow((104.5,7.5),(100,7.5),(100,17),(97,17),c=teal)
field(68,5,28,22,'search')
# Morphology detail
panel(1.5,2,56,37,'03','MAR','Boundary refinement',orange,'#FFF4EB')
arrow((67,17),(54,17),c=orange)
field(31,6,22,20,'all')
circ(15,16,10.2,'#29394A',orange)
t=np.linspace(-1,1,130)
x=15+9*t
y=16+1.35*np.sin(t*5)+.55*np.cos(t*14)
def patch(p,c):
    obj=Polygon(p,fc=c,ec='none',zorder=6)
    obj.set_clip_path(Circle((15,16),10,transform=ax.transData))
    ax.add_patch(obj)
patch([*zip(x,y+1.5),(26,3),(4,3)],mint)
patch([*zip(x,y-1.5),(26,3),(4,3)],'#F6F7F8')
line([(6.5,18.5),(10,18.5),(10,19.7),(16,19.7),(16,17.7),(23,17.7)],gold,.9,'--',7)
line([(24,20),(35,21),(35,18),(24,12)],orange,.7)
circ(35,19.5,1.6,'none',gold)
p=qa/'architecture.png'
f.savefig(p,dpi=165)
Image.open(p).convert('L').save(qa/'architecture_gray.png')
if skills.exists():
    from visual_qa import audit_layout
    issues=audit_layout(f)
    assert not issues,issues
if '--export' in sys.argv:
    for ext in ['png','pdf','svg']:
        f.savefig(out/('MatSAM3_architecture.'+ext),dpi=600)
    svg=out/'MatSAM3_architecture.svg'
    svg.write_text('\n'.join(l.rstrip() for l in svg.read_text().splitlines())+'\n')
