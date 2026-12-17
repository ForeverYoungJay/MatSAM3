"""Regenerate from repository CSVs. Use --export after reviewing previews."""
import sys,json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image
out=Path(__file__).resolve().parent
root=out.parent/'results'
qa=out/'qa'
qa.mkdir(exist_ok=True)
skill=Path.home()/'.codex/skills/scipilot-figure-skill/scripts'
if skill.exists():
    sys.path.insert(0,str(skill))
    from setup_style import setup_style
    from visual_qa import audit_layout,render_preview
    from export_figure import export_figure
    setup_style('nature','en',False,constrained_layout=False)
ink,blue,orange,grey,line='#192E42','#006DA8','#C34B09','#536577','#D9E1E7'
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','DejaVu Sans'],
 'font.size':8,'axes.labelsize':8,'xtick.labelsize':7.5,'ytick.labelsize':8,'text.color':ink,
 'axes.labelcolor':ink,'xtick.color':grey,'ytick.color':ink,'axes.edgecolor':grey,
 'axes.linewidth':.55,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,
 'svg.fonttype':'none','savefig.bbox':None,'axes.grid':False,'text.usetex':False})
def canvas(h):
    return plt.figure(figsize=(183/25.4,h/25.4),dpi=150)
def title(f,x,y,letter,label):
    f.text(x,y,letter,weight='bold',size=11,va='baseline')
    f.text(x+.033,y,label,weight='bold',size=9,va='baseline')
def finish(f,name):
    p=str(qa/(name+'.png'))
    if skill.exists():
        render_preview(f,p,dpi=135)
        issues=audit_layout(f)
        print(name,issues)
        assert not issues
    else: f.savefig(p,dpi=135)
    Image.open(p).convert('L').save(qa/(name+'_gray.png'))
    if '--export' in sys.argv:
        if skill.exists():
            export_figure(f,str(out/name),formats=['pdf','svg','png'],dpi=600,tight=False)
        else:
            for ext in ['pdf','svg','png']: f.savefig(out/(name+'.'+ext),dpi=600)
    plt.close(f)
def read(folder,kind='prompt'):
    path=root/folder
    d=pd.read_csv(path/f'per_{kind}.csv')
    assert not d.isna().any().any()
    assert not d.duplicated(['sample_id']+(['prompt'] if kind=='prompt' else [])).any()
    return d,json.loads((path/'summary.json').read_text())
def ci(v):
    idx=np.random.default_rng(2026).integers(len(v),size=(5000,len(v)))
    return np.quantile(v.to_numpy()[idx].mean(1),[.025,.975])
ni=['niwc_dilution_band','niwc_reprecipitated_carbide']
folders=['terminology_gap_'+s+'_t010' for s in ['austenite','precipitate','precipitate_short_v2']]+[s+'_t010' for s in ni]
labels=['Austenite','Precipitate, v1','Precipitate, v2','Carbide dilution band','Reprecipitated carbide']
ids=['sem600','sem700','sem800','sem1000']
units=[]
raw=[]
for i,path in enumerate(folders):
    d,s=read(path)
    raw.append(d)
    assert d.groupby('sample_id').size().eq(6).all()
    a=d.groupby(['specimen_id','prompt_family'],sort=False).iou.mean().unstack()
    a['best']=d[d.prompt_family=='visual'].groupby(['specimen_id','prompt']).iou.mean().groupby(level=0).max()
    a['foreground']=d.groupby('specimen_id').target_area_fraction.mean()
    a['gap']=a.visual-a.scientific
    a['guard']=a.best-a.foreground
    assert np.isclose(a.gap.mean(),s['overall']['visual_minus_scientific_iou'])
    assert np.allclose(ci(a.gap),s['overall']['gap_bootstrap_95ci'])
    if 'quality_guard' in s: assert np.allclose(ci(a.guard),s['quality_guard']['improvement_bootstrap_95ci'])
    units.append(a)
pd.concat(units,keys=labels,names=['target']).to_csv(out/'fig1_units.csv')
def base(ax):
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='y',length=0,pad=6)
    ax.tick_params(axis='x',length=2)
    ax.grid(axis='x',color=line,lw=.45)
    ax.set_axisbelow(True)
f=canvas(104)
for j,(var,head,col) in enumerate([('gap','Visual mean − scientific mean',blue),('guard','Best visual − all foreground',orange)]):
    x=.276+.37*j
    title(f,x-.012,.935,'ab'[j],head)
    ax=f.add_axes([x,.166,.265,.705])
    base(ax)
    ax.set(xlim=(-.31,.31),ylim=(4.6,-.7),xticks=[-.3,-.15,0,.15,.3],xlabel='Paired IoU difference')
    ax.axvline(0,color=grey,lw=.9)
    ax.set_yticks(range(5),[f'{n}  ({len(a)})' for n,a in zip(labels,units)] if not j else ['']*5)
    ax.axhline(2.5,color=line,lw=.7)
    for i,a in enumerate(units):
        v=a[var]
        lo,hi=ci(v)
        print(labels[i],var,v.mean(),lo,hi)
        if i>=3:
            ax.scatter(v,np.arange(4)*.1+i+.11,s=10,facecolor='white',edgecolor=col,lw=.75,zorder=4)
        ax.plot([lo,hi],[i,i],lw=1.45,c=col,solid_capstyle='round')
        ax.plot(v.mean(),i,'D',ms=4.8,color=col)
        ax.text(1.035,i,f'{v.mean():+.4f}'.replace('-','−') if abs(v.mean())>1e-7 else '0.0000',
                transform=ax.get_yaxis_transform(),va='center',size=7.6,weight='bold')
f.text(.016,.935,'Target (n)',weight='bold',size=9)
for y,t in [(.876,'MetalDAM  /  images'),(.422,'Ni–WC  /  parent images')]:
    f.text(.016,y,t,color=grey,size=7.5,weight='bold')
f.text(.5,.032,'Diamonds show means with 95% bootstrap intervals. Open circles show the four Ni–WC parent images.',ha='center',size=7.6)
finish(f,'Fig1_prompt_effects')

f=canvas(111)
tables=[]
for k,d in enumerate(raw[3:]):
    h=d.groupby(['prompt_family','prompt_index','prompt','specimen_id']).iou.mean().unstack()[ids]
    tables.append(h)
    y=.555-.442*k
    title(f,.015,y+.391,'ab'[k],labels[k+3])
    ax=f.add_axes([.59,y,.397,.344])
    im=ax.imshow(h,aspect='auto',cmap='Blues',vmin=0,vmax=.27,interpolation='none')
    ax.set_xticks(range(4),[v.upper() for v in ids])
    ax.xaxis.tick_top()
    ax.tick_params(length=0,pad=3)
    ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(False)
    for i,((family,index,prompt),row) in enumerate(h.iterrows()):
        ax.text(-.62,i,prompt,ha='right',va='center',size=7.15)
        for j,val in enumerate(row):
            ax.text(j,i,f'{val:.3f}' if val else '0',ha='center',va='center',color='white' if val>.19 else ink,weight='bold' if val else 'normal')
    for i in range(1,6): ax.axhline(i-.5,color=grey if i==3 else 'white',lw=.7,xmin=0)
    for i in range(1,4): ax.axvline(i-.5,color='white',lw=.8)
    for ii,(word,c) in enumerate([('Scientific',ink),('Visual',blue)]):
        f.text(.024,y+.344*(.75-.5*ii),word,rotation=90,ha='center',va='center',size=7.5,color=c,weight='bold')
    f.add_artist(Line2D([.045,.59],[y+.172]*2,transform=f.transFigure,c=grey,lw=.7))
cax=f.add_axes([.59,.058,.397,.018])
f.colorbar(im,cax=cax,orientation='horizontal',ticks=[0,.05,.1,.15,.2,.25])
cax.tick_params(length=2,pad=2)
f.text(.567,.059,'Mean union IoU within each parent image',ha='right')
pd.concat(tables,keys=labels[3:],names=['target']).to_csv(out/'fig2_prompts.csv')
finish(f,'Fig2_prompt_sensitivity')

f=canvas(102)
cols=['top1_component_iou','best_component_iou','top1_class_iou','class_union_iou']
metrics=['Top-1, boxed component','Best, boxed component','Top-1, full class','Union, full class']
styles=[('o',blue),('D',blue),('s',orange),('^',orange)]
oracles=[]
for k,path in enumerate(ni):
    d,s=read(path+'_oracle_box_t010','sample')
    a=d.groupby('specimen_id')[cols].mean().loc[ids]
    for c in cols: assert np.isclose(a[c].mean(),s[c]['mean'])
    a.loc['Mean']=a.mean()
    oracles.append(a)
    x=.122+.46*k
    title(f,x-.036,.932,'ab'[k],labels[k+3])
    ax=f.add_axes([x,.224,.387,.64])
    base(ax)
    ax.set(xlim=(-.015,1.015),ylim=(4.52,-.52),xticks=np.arange(0,1.01,.2),xlabel='IoU')
    ax.set_yticks(range(5),[z.upper() for z in ids]+['Mean'] if not k else ['']*5)
    ax.axhspan(3.51,4.52,color='#EFF3F6',zorder=-2)
    for n,(marker,c) in enumerate(styles):
        yy=np.arange(5)+[-.29,-.10,.10,.29][n]
        ax.scatter(a.iloc[:,n],yy,marker=marker,s=20,edgecolor=c,facecolor=c if n%2==0 else 'white',lw=1,zorder=4)
        ax.text(a.iloc[4,n]+(.036 if a.iloc[4,n]<.72 else -.036),yy[-1],f'{a.iloc[4,n]:.3f}',
                ha='left' if a.iloc[4,n]<.72 else 'right',va='center',color=c,weight='bold',size=7.2)
handles=[Line2D([],[],ls='',marker=m,mec=c,mfc=c if not i%2 else 'white',ms=5) for i,(m,c) in enumerate(styles)]
f.legend(handles,metrics,loc='lower center',bbox_to_anchor=(.5,.012),ncol=4,frameon=False,fontsize=7.4,columnspacing=1.25,handletextpad=.3)
pd.concat(oracles,keys=labels[3:],names=['target']).to_csv(out/'fig3_oracle.csv')
finish(f,'Fig3_box_diagnostic')

f=canvas(81)
top=[]
for k,d in enumerate([read('terminology_gap_precipitate_thresholdfree_v3')[0]]+raw[3:]):
    a=d.groupby(['specimen_id','prompt_family']).top1_iou.mean().unstack()
    top.append(a)
    x=.078+.322*k
    title(f,x-.059,.919,'abc'[k],['Precipitate','Carbide dilution band','Reprecipitated carbide'][k])
    ax=f.add_axes([x,.287,.25,.565])
    lim=.04 if not k else .45
    ticks=np.linspace(0,lim,5 if not k else 4)
    ax.set(xlim=(-.025*lim,lim),ylim=(-.025*lim,lim),xticks=ticks,yticks=ticks)
    ax.set_aspect('equal')
    ax.plot([0,lim],[0,lim],ls='--',color=grey,lw=.8)
    if not k:
        ax.scatter(a.scientific,a.visual,s=18,color=blue,alpha=.65,lw=0)
        ax.set_ylabel('Visual top-1 IoU')
    else:
        for i,u in enumerate(ids):
            ax.scatter(*a.loc[u,['scientific','visual']],s=24,marker='os^D'[i],color=blue)
    ax.set_xlabel('Scientific top-1 IoU')
    ax.tick_params(length=2)
    f.text(x+.125,.128,'Mean difference  '+f'{(a.visual-a.scientific).mean():+.5f}'.replace('-','−'),ha='center',weight='bold',size=7.6)
f.text(.202,.045,'MetalDAM  /  17 images',ha='center',size=7.5)
f.legend([Line2D([],[],ls='',marker=m,color=blue,ms=4.5) for m in 'os^D'],[i.upper() for i in ids],ncol=4,
         loc='lower center',bbox_to_anchor=(.686,.017),frameon=False,fontsize=7.5,handletextpad=.25,columnspacing=1.3)
pd.concat(top,keys=['Precipitate v3']+labels[3:],names=['target']).to_csv(out/'figS1_top1.csv')
finish(f,'FigS1_top1')
