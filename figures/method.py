"""MatSAM3 vector schematic with panels from the archived comparison figure."""
from pathlib import Path
import sys
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle, Circle, FancyBboxPatch
import numpy as np
from PIL import Image

out=Path(__file__).resolve().parent
qa=out/'qa'
qa.mkdir(exist_ok=True)
skills=Path.home()/'.codex/skills/scipilot-figure-skill/scripts'
sys.path.insert(0,str(skills))
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],
                      'svg.fonttype':'none','pdf.fonttype':42})
navy,blue,teal,gold,orange='#173451','#126CB0','#007D78','#FFD861','#BB5018'
a=np.asarray(Image.open(out/'Aachen_comparison.png').convert('L'))
assert a.shape==(755,2161)
im=a[78:708,15:855]
gt=a[62:362,889:1289]>127
textmask=a[62:362,1317:1717]>127
visual=a[433:733,889:1289]>127
assert not textmask.any() and gt.any() and visual.any()
def draw(labels=True,export=False):
    name='MatSAM3_method' if labels else 'MatSAM3_visual'
    f=plt.figure(figsize=(183/25.4,106/25.4),dpi=160)
    ax=f.add_axes([0,0,1,1],xlim=(0,183),ylim=(0,106))
    ax.axis('off')
    def label(x,y,s,c=navy,size=7.4,ha='center'):
        if labels: ax.text(x,y,s,ha=ha,va='center',color=c,size=size,weight='bold')
    def line(points,c=navy,lw=1,**kw):
        ax.plot(*zip(*points),color=c,lw=lw,solid_capstyle='round',**kw)
    def arrow(points,c=navy):
        if len(points)>2: line(points[:-1],c)
        ax.annotate('',xy=points[-1],xytext=points[-2],arrowprops=dict(arrowstyle='-|>',mutation_scale=8,color=c,lw=1,shrinkA=0,shrinkB=0))
    def poly(p,c,ec='none',lw=.45):
        ax.add_patch(Polygon(p,fc=c,ec=ec,lw=lw))
    def circle(x,y,r,fc,ec,lw=1):
        ax.add_patch(Circle((x,y),r,fc=fc,ec=ec,lw=lw,zorder=4))
    def picture(x,y,w,img):
        ax.imshow(img,cmap='gray',extent=(x,x+w,y,y+w*.75),vmin=0,vmax=255,interpolation='bilinear',aspect='auto')
    def grid(x,y,w,h,m,n,c,skew=0):
        rgb=np.array(mpl.colors.to_rgb(c))
        for i in range(m):
            for j in range(n):
                u=x+i*w/m
                v=y+j*h/n+i*skew/m
                k=.16+.8*((i*5+j*3+i*j+2)%11)/10
                poly([(u,v),(u+w/m,v+skew/m),(u+w/m,v+skew/m+h/n),(u,v+h/n)],rgb*k+1-k,'white',.35)
    label(3,102,'a   Prompting',size=9,ha='left')
    picture(3,54,41,im)
    label(23.5,50,'Micrograph')
    arrow([(45,69),(50,69)])
    for j in range(3):
        x=51+j*3
        poly([(x,55),(x+14,60),(x+14,84),(x,79)],['#184275','#4396CD','white'][j],blue)
    grid(57,55,14,24,6,8,blue,5)
    label(61,50,'Image tokens')
    arrow([(72,69),(83,69)])
    # Two prompt inputs converge on the same frozen backbone.
    ax.add_patch(FancyBboxPatch((57,90),15,8,boxstyle='round,pad=.1,rounding_size=1.8',fc='#E4F3FF',ec=blue,lw=.85))
    poly([(59,91),(59,87.7),(63,91)],blue)
    for i,w in enumerate([9,6,8]): line([(60,96-2*i),(60+w,96-2*i)],blue,.88)
    label(53,94,'Text',blue,ha='right')
    arrow([(73,94),(80,94)],blue)
    grid(81,91,21,6,9,2,blue)
    arrow([(92,90),(92,82)],blue)
    # Isometric SAM3 block and freeze symbol
    poly([(84,59),(108,59),(108,79),(84,79)],'#183D65')
    poly([(84,79),(89,83),(113,83),(108,79)],'#86BBDC')
    poly([(108,59),(113,63),(113,83),(108,79)],'#2B709F')
    for theta in np.arange(6)*np.pi/3:
        v=np.array([np.cos(theta),np.sin(theta)])
        p=np.array([96,71 if labels else 69])
        line([p,p+v*5],'white',1.05)
        for s in [-1,1]:
            line([p+3*v,p+4.25*v+s*1.25*np.array([-v[1],v[0]])],'white',.8)
    label(96,63,'SAM3','white',8.2)
    picture(82,37.5,24,im)
    r,t=np.where(gt)
    xx,yy=82+t.min()*.06,55.5-r.max()*.06
    w,h=np.ptp(t)*.06,np.ptp(r)*.06
    ax.add_patch(Rectangle((xx,yy),w,h,fc='none',ec=gold,lw=1))
    for x in (xx,xx+w):
        for y in (yy,yy+h): circle(x,y,.55,gold,gold,.2)
    label(79,46,'Box',teal,ha='right')
    arrow([(94,56),(94,58.6)],teal)
    for y,mask,col in [(86,textmask,blue),(54,visual,teal)]:
        start=75 if col==blue else 64
        arrow([(114,start),(122,start),(122,y),(134,y)],col)
        if col==blue:
            for j in range(3): line([(124,y+3+j*1.4),(130-j%2*2,y+3+j*1.4)],blue,.85)
        else:
            ax.add_patch(Rectangle((124,y+2.5),6,4,fc='none',ec=teal,lw=.9))
            for u in [124,130]:
                for v in [y+2.5,y+6.5]: circle(u,v,.38,teal,teal,.2)
        picture(135,y-15,42,im)
        X=np.linspace(135,177,400)
        Y=np.linspace(y+16.5,y-15,300)
        if mask.any():
            ax.contourf(X,Y,mask.astype(float),levels=[.5,1.5],colors=['#18DDC5'],alpha=.85)
        ax.contour(X,Y,gt.astype(float),levels=[.5],colors=[gold],linewidths=.95,linestyles='dashed')
    if labels: line([(134,36),(140,36)],'#A77900',1.2,ls='--')
    label(141,36,'GT',size=6.8,ha='left')
    if labels: poly([(153,35),(158,35),(158,37),(153,37)],'#12BFA9')
    label(159,36,'Prediction',size=6.8,ha='left')
    # Residual adapter schematic. Values and layer widths are illustrative.
    ax.add_patch(FancyBboxPatch((1,1),181,31,boxstyle='round,pad=0,rounding_size=2',fc='#FFFAF4',ec=orange,ls=(0,(4,3)),lw=.7,zorder=-1))
    label(4,28,'b   Proposed adapter',orange,8.6,'left')
    grid(5,12,19,5,9,1,orange)
    label(14.5,7,'Material',orange)
    for y in [21,8]:
        arrow([(25,14.5),(30,14.5),(30,y),(36,y)],orange)
        arrow([(54,y),(60,y)],orange)
        grid(61,y-2,15,4,9,1,orange if y==21 else teal)
        arrow([(77,y),(90,y),(90,18.4 if y==21 else 10.6)],orange)
    for i,n in enumerate([3,5,3]):
        x=38+i*7
        for y in np.linspace(17,25,n):
            if i:
                for q in np.linspace(17,25,[3,5][i-1]): line([(x-7,q),(x,y)],'#CC936F',.38)
            circle(x,y,.8,'white',orange,.7)
    line([(38,12),(38,4),(52,4)],navy,.6)
    z=np.linspace(-5,5,80)
    line(list(zip(45+z*1.25,5+6/(1+np.exp(-z)))),teal,1.4)
    for x,ang in [(90,np.pi/4),(110,0)]:
        circle(x,14.5,3.7,'white',navy)
        for t in [ang,ang+np.pi/2]:
            delta=np.array([np.cos(t),np.sin(t)])*1.85
            line([np.array([x,14.5])-delta,np.array([x,14.5])+delta],navy,1.1,zorder=6)
    arrow([(94,14.5),(106,14.5)],orange)
    grid(101,24,18,5,9,2,blue)
    arrow([(110,23.7),(110,18.5)],blue)
    label(98,26.5,'Text',blue,ha='right')
    arrow([(114,14.5),(124,14.5)])
    grid(125,9,21,11,9,4,blue)
    for j in range(4):
        grid(125,9+j*2.75,21,.86,9,1,orange)
    label(135.5,5,'Adapted tokens')
    arrow([(147,14.5),(155,14.5)])
    for j in range(3):
        x=156+j*3
        poly([(x,7),(x+13,10),(x+13,22),(x,19)],['#ABCFE4','#5088AC',navy][j],'white')
    label(166,5,'SAM3')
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
            f.savefig(out/(name+'.'+ext),dpi=400)
        svg=out/(name+'.svg')
        svg.write_text('\n'.join(s.rstrip() for s in svg.read_text().splitlines())+'\n')
    plt.close(f)

def method():
    for labels in (True,False): draw(labels,True)
if __name__=='__main__':
    for labels in (True,False): draw(labels,'--export' in sys.argv)
