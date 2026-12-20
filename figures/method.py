"""Proposed MatSAM3 architecture. Aachen IMG_00001 panels from the archived comparison."""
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
purple='#6247A1'
mint='#35E3CA'
H=117

def method(export=True):
    name='MatSAM3_method'
    f=plt.figure(figsize=(183/25.4,H/25.4),dpi=160)
    ax=f.add_axes([0,0,1,1],xlim=(0,183),ylim=(16,16+H))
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
    def panel(x,y,w,h,code,title,c,bg):
        rect(x,y,w,h,bg,c,2)
        rect(x+2,y+h-9,17,7,c,r=1.3)
        txt(x+10.5,y+h-5.5,code,'white',8.9)
        txt(x+21,y+h-5.5,title,c,7.5,ha='left')

    def op(x,y,angle):
        circ(x,y,3.15,'white',blue)
        for t in [angle,angle+np.pi/2]:
            v=1.5*np.array([np.cos(t),np.sin(t)])
            line([np.array([x,y])-v,np.array([x,y])+v],blue,1,z=6)
    montage=np.asarray(Image.open(out/'Aachen_comparison.png').convert('L'))
    assert montage.shape==(755,2161)
    image=montage[78:708,15:855]
    gt=montage[62:362,889:1289]>127
    pred=montage[433:733,889:1289]>127
    def micrograph(x,y,w,mask=None,color=mint):
        h=.75*w
        ax.imshow(image,cmap='gray',extent=(x,x+w,y,y+h),vmin=0,vmax=255,
                  interpolation='bilinear',aspect='auto',zorder=2)
        if mask is not None:
            X=np.linspace(x,x+w,400)
            Y=np.linspace(y+h,y,300)
            ax.contourf(X,Y,mask.astype(float),levels=[.5,1.5],colors=[color],alpha=.78,zorder=4)
            ax.contour(X,Y,mask.astype(float),levels=[.5],colors=['white'],linewidths=.36,zorder=5)

    def encoder(x,y,c,visual=False):
        for k in range(3):
            rect(x+1.6*k,y+1.4*k,16,8,'white',c,1)
        grid(x+4.7,y+4.1,13,5.4,6,2,c)
        if visual:
            for j in range(3):
                for i in range(3):rect(x-1+i*1.85,y-1+j*1.85,1.85,1.85,[teal,'#8DD5CA',ink][(i+j)%3],'white',lw=.3,z=5)

    # Two parallel encoders. Only the vision-language branch sees the image.
    txt(2,127,'MatSAM3',ink,11,ha='left')
    txt(25,127,'Proposed semantic adaptation',ink,7.5,False,'left')
    rect(2,104,31,14,'#F1F0F9',purple,1.7)
    txt(17.5,113.5,'Martensite–',purple,8.2)
    txt(17.5,108.5,'austenite',purple,8.2)
    txt(17.5,99.8,'Phase name',purple,7)
    micrograph(1,53,34)
    txt(18,82,'Aachen · IMG_00001',ink,7.2)
    arrow((33,111),(44,111),c=purple)
    arrow((38,111),(38,83),(44,83),c=purple)
    circ(38,111,.75,purple)
    arrow((35,65),(41,65),(41,78),(44,78),c=teal)
    encoder(46,106,purple)
    txt(55.5,120,'MatSciBERT',purple,8.3)
    encoder(46,75,teal,True)
    txt(55.5,89,'Qwen2.5-VL',teal,8.3)
    # Contextual word vectors pooled into a single material embedding.
    arrow((66.5,111),(69,111),c=purple)
    grid(70,106,10,10,6,4,purple)
    for yy in [107.25,109.75,112.25,114.75]:
        line([(80.5,yy),(86.5,111)],purple,.55)
    circ(86.5,111,.65,purple)
    arrow((87,111),(90,111),c=purple)
    grid(90.5,109,12,4,6,1,purple)
    txt(75,102.8,'Tokens',purple,6.8)
    txt(86,116.8,'Pool',purple,6.6)
    txt(96,102.8,'Embedding',purple,6.8)
    # A zoom of the same field illustrates the wording, not a model attention map.
    arrow((66.3,80),(69,80),c=teal)
    rect(70,60,32,36,'#ECF9F6',teal,1.5)
    ax.imshow(image[85:285,60:760],cmap='gray',extent=(71.5,100.5,84.5,92.8),
              vmin=0,vmax=255,interpolation='bilinear',aspect='auto',zorder=3)
    txt(86,81,'Example description',teal,7)
    arrow((86,78.8),(86,76.3),c=teal)
    txt(86,73,'“Elongated islands',teal,7.1)
    txt(86,68.8,'in the upper part',teal,7.1)
    txt(86,64.6,'of the image”',teal,7.1)
    arrow((102.5,111),(111,111),c=purple)
    arrow((102,69),(111,69),c=teal)
    panel(106,55,75.5,76,'MSA','Materials Semantic Adapter',blue,'#F0F7FD')
    for i,n in enumerate([3,4,3]):
        x=113+i*6
        for y in np.linspace(107,115,n):
            if i:
                for q in np.linspace(107,115,[3,4][i-1]):line([(x-6,q),(x,y)],'#859CC1',.4)
            circ(x,y,.73,'white',purple)
    txt(119,103,'MLP + norm',purple,6.7)
    arrow((126.5,111),(131,111),c=purple)
    grid(132,109,13,4,8,1,purple)
    arrow((146,111),(150,111),c=purple)
    arrow((109,111),(109,91),(113,91),c=purple)
    circ(109,111,.7,purple)
    z=np.linspace(-5,5,60)
    line([(114,96),(114,87),(125,87)],ink,.6)
    line(list(zip(119.5+z,88+7/(1+np.exp(-z)))),blue,1.25)
    txt(119.5,83,'Sigmoid gate',blue,6.65)
    arrow((126,91),(131,91),c=blue)
    grid(132,89,13,4,8,1,blue)
    arrow((146,91),(153.5,91),(153.5,107.4),c=blue)
    op(153.5,111,np.pi/4)
    rect(112,64,19,10,'white',teal,1.3)
    txt(121.5,71,'SAM3',teal,6.7)
    txt(121.5,67,'text encoder',teal,6.6)
    arrow((131.5,69),(135,69),c=teal)
    grid(136,65,12,8,8,4,teal)
    arrow((148,69),(150,69),c=teal)
    op(153.5,69,0)
    arrow((157,111),(170,111),(170,101),c=purple)
    grid(162,96,16,4,8,1,purple)
    txt(170,91.5,'Residual',purple,6.75)
    arrow((170,88.5),(170,81),(153.5,81),(153.5,72.6),c=purple)
    arrow((157,69),(160,69),c=blue)
    grid(161,64,17,10,8,4,teal)
    for i in range(4): grid(161,64+i*2.5,17,.75,8,1,purple)
    txt(169.5,60,'Fused tokens',blue,6.7)

    # The image bypasses the language adapter.
    arrow((18,53),(18,34),(26,34))
    rect(27,24,25,20,'#EBF1F7',r=2)
    encoder(30,31,ink)
    txt(39.5,27.5,'Image encoder',ink,7)
    arrow((53,34),(57,34))
    for j in range(3):
        x=58+j*3
        poly([(x,25),(x+12,29),(x+12,43),(x,39)],['#203855','#497CA7','#8CC4DE'][j],'white')
    txt(67,21.5,'Image features',ink,7)
    arrow((77,34),(81,34))
    arrow((169.5,57),(169.5,50.5),(96,50.5),(96,45),c=blue)
    rect(82,24,28,20,ink,r=2)
    txt(96,28,'Frozen SAM3','white',7.8)
    for th in np.arange(6)*np.pi/3:
        v=np.array([np.cos(th),np.sin(th)])
        p=np.array([96,36.5])
        line([p,p+v*5],'white',1)
        for sign in [-1,1]:
            line([p+3*v,p+4.3*v+sign*1.4*np.array([-v[1],v[0]])],'white',.7)
    line([(114,17.8),(114,47.5)],'#9AACBD',.7,'--')
    txt(148,46.5,'Aachen  /  archived baseline',ink,7.4)
    micrograph(117,22,31,gt,'#FFD35D')
    micrograph(150,22,31,pred)
    txt(132.5,19.2,'Ground truth',ink,7)
    txt(165.5,19.2,'SAM3 visual prompt',teal,6.8)
    path=qa/(name+'.png')
    f.savefig(path,dpi=145)
    Image.open(path).convert('L').save(qa/(name+'_gray.png'))
    if skills.exists():
        from visual_qa import audit_layout
        issues=audit_layout(f)
        print(name,issues)
        assert not issues
    if export:
        for ext in ['png','pdf','svg']:
            f.savefig(out/(name+'.'+ext),dpi=600)
        svg=out/(name+'.svg')
        svg.write_text('\n'.join(s.rstrip() for s in svg.read_text().splitlines())+'\n')
    plt.close(f)

if __name__=='__main__':
    method('--export' in sys.argv)
