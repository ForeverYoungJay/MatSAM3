"""Plot archived qualitative comparisons and the MatSAM3 workflow."""
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
from PIL import Image

out = Path(__file__).resolve().parent
root = out.parent
ink, blue, teal, rust = '#142D44', '#1267A2', '#00776C', '#A3471E'
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],
                     'text.color':ink,'pdf.fonttype':42,'svg.fonttype':'none'})
def page(h):
    return plt.figure(figsize=(183/25.4,h/25.4),dpi=150)
def save(fig,name):
    for ext in ['png','pdf','svg']:
        fig.savefig(out/(name+'.'+ext),dpi=300,facecolor='white')
    fig.savefig('/tmp/'+name+'.png',dpi=138)
    plt.close(fig)
def panel(fig,rect,arr,label,color=ink):
    ax=fig.add_axes(rect)
    ax.imshow(arr,cmap='gray',interpolation='nearest',vmin=0,vmax=255)
    ax.set_xticks([])
    ax.set_yticks([])
    for edge in ax.spines.values():
        edge.set_color('#708396')
        edge.set_linewidth(.6)
    ax.set_title(label,fontsize=8.6,fontweight='bold',color=color,pad=4)

def comparisons():
    # The archived montage has 275 px column pitch and 260 x 195 px panels.
    preview=root/'preview'
    sheet=np.asarray(Image.open(preview/'aachen_IMG_00001_methods_row_sam2.jpg'))
    assert sheet.shape[:2]==(250,1925),sheet.shape
    fig=page(64)
    panel(fig,[.006,.06,.39,.84],np.asarray(Image.open(preview/'IMG_00001.png').convert('RGB')),'Aachen  /  IMG_00001')
    labels=['Ground truth','Text','SAM2-style box','SAM3 visual','Prototype','ECMA']
    for i,label in enumerate(labels):
        x=7+275*(i+1)
        arr=sheet[28:223,x:x+260]
        if i==0:
            gt=Image.open(preview/'IMG_00001_mask.png').resize((260,195))
            assert ((np.asarray(gt)>127)==(arr[:,:,0]>127)).mean()>.99
        panel(fig,[.41+.198*(i%3),.515-.49*(i//3),.188,.405],arr,label,teal if not i else blue)
    save(fig,'Aachen_comparison')
    folder=root/'compare'
    fig=page(40)
    for j,(name,label) in enumerate([('micrograph39.jpg','MetalDAM  /  39'),('gt.png','Austenite GT'),
                                      ('single_prompt.png','Fixed text'),('llm_ensemble.png','VLM ensemble'),
                                      ('sam2_box.png','SAM2-style box')]):
        a=np.asarray(Image.open(folder/name))[:703]
        assert a.shape[:2]==(703,1024)
        if j==1: a=(a==1).astype('uint8')*255
        panel(fig,[.005+j*.199,.155,.19,.61],a,label,[ink,teal,blue,blue,blue][j])
        if j:
            fig.text(.1+j*.199,.055,f'{(a>0).mean():.2%} foreground',ha='center',fontsize=7.5)
    save(fig,'MetalDAM_comparison')

def method():
    fig=page(92)
    ax=fig.add_axes([0,0,1,1],xlim=(0,100),ylim=(0,50))
    ax.axis('off')
    def text(x,y,t,size=8,c=ink,bold=False,ha='left'):
        ax.text(x,y,t,fontsize=size,color=c,weight='bold' if bold else 'normal',ha=ha,va='center')
    def box(x,y,w,h,t,sub,c,bg,dashed=False):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=1',
                     fc=bg,ec=c,lw=.8,ls='--' if dashed else '-'))
        text(x+w/2,y+h/2+1.35,t,8.1,c,True,'center')
        text(x+w/2,y+h/2-1.35,sub,7.1,ink,False,'center')
    def arrow(x,y,x2,y2,c=ink):
        ax.annotate('',xy=(x2,y2),xytext=(x,y),arrowprops=dict(arrowstyle='-|>',lw=.95,color=c,shrinkA=1,shrinkB=1))
    text(1,47.8,'a    Frozen SAM3 diagnostics',10,ink,True)
    text(99,47.8,'Separate runs on the same micrograph',7.5,ink,False,'right')
    for y,c,bg,left,mid,right in [
        (34.5,blue,'#ECF5FD',('Text prompts','Phase names or descriptions'),('SAM3 text prompting','Rank masks and filter by score'),('Concept retrieval','Full-class IoU and prompt gap')),
        (22.5,teal,'#E8F6F2',('Reference box','Largest annotated component'),('SAM3 box prompting','Rank candidate masks'),('Local delineation','Top-1 and best component IoU'))]:
        for x,w,(t,s) in [(1,28,left),(36,28,mid),(71,28,right)]:
            box(x,y,w,9,t,s,c,bg)
        arrow(29,y+4.5,36,y+4.5,c)
        arrow(64,y+4.5,71,y+4.5,c)
    ax.plot([1,99],[19.8]*2,color='#C7D2DD',lw=.75)
    text(1,17,'b    Proposed adaptation',10,ink,True)
    text(99,17,'Pending end-to-end evaluation',7.5,rust,True,'right')
    for x,t,s in [(1,'Semantic adapter','Gated residual on text tokens'),(36,'Frozen SAM3','Image and adapted text'),(71,'Optional refinement','Thin phase boundaries')]:
        box(x,5,28,9,t,s,rust,'#FFF4EA',True)
    arrow(29,9.5,36,9.5,rust)
    arrow(64,9.5,71,9.5,rust)
    text(1,2,'Adapted tokens  =  text tokens  +  sigmoid(gate(m)) × LayerNorm(MLP(m))',7.4,ink,True)
    text(99,2,'m = material embedding',7.4,ink,False,'right')
    save(fig,'MatSAM3_method')

if __name__=='__main__':
    method()
    comparisons()
