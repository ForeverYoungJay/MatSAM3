"""Plot archived qualitative comparisons and the MatSAM3 workflow."""
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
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

if __package__:
    from .method import method
else:
    from method import method

if __name__=='__main__':
    method()
    comparisons()
