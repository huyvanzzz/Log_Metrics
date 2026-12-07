"""Compact causal figures; no mutation of older measurement plotting."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from internvl_analysis.localization import PARTITIONS, CAMERAS
from internvl_sum24.plotting import _export, _norm

COLORS = {'top':'#0072B2','random':'#E69F00','bottom':'#009E73'}

def causal_limits(groups):
    points=[p for records in groups.values() for p in records]
    def bounds(key):
        values=np.array([p[key] for p in points],dtype=float)
        if not np.isfinite(values).all():raise ValueError('Nonfinite causal scatter')
        low=min(0.,float(values.min())) if values.size else 0.
        high=max(1.,float(values.max())) if values.size else 1.
        pad=max((high-low)*.04,1.e-5)
        return low-pad,high+pad
    return bounds('comp'),bounds('sgap')

def plot_causal(groups,out,*,top_k,dpi=300):
    limits=causal_limits(groups);files=[]
    def draw(ax,records,title):
        for strategy,color in COLORS.items():
            selected=[p for p in records if p['strategy']==strategy]
            ax.scatter([p['comp'] for p in selected],[p['sgap'] for p in selected],s=12,alpha=.45,color=color,label=strategy.title())
        ax.set(title=title,xlabel='Comprehensiveness',ylabel='Sufficiency gap',xlim=limits[0],ylim=limits[1]);ax.legend()
    for name,records in groups.items():
        fig,ax=plt.subplots(figsize=(6,5),layout='constrained');draw(ax,records,f'{name}; compact K={top_k}')
        files+=_export(fig,out,name,dpi)
    if len(groups)>1:
        fig,axes=plt.subplots(1,len(groups),figsize=(6*len(groups),5),squeeze=False,layout='constrained')
        for ax,(name,records) in zip(axes[0],groups.items()):draw(ax,records,f'{name}; compact K={top_k}')
        files+=_export(fig,out,'causal_comparison',dpi)
    return files

def plot_localization(summaries,out,*,dpi=300):
    files=[]
    for partition in PARTITIONS:
        fig,ax=plt.subplots(figsize=(7,4),layout='constrained');notes=[]
        for task,summary in sorted(summaries.items()):
            info=summary[partition];group=info['groups'][0];layer=group['layers'][0]
            if group['accuracy'] is not None:ax.bar(str(layer),group['accuracy'],color=COLORS['top'])
            else:ax.text(.5,.5,f'Layer {layer}: N/A',transform=ax.transAxes,ha='center')
            notes.append(f"L{layer}: eligible {info['eligible_targets']}/{info['total_targets']}")
        ax.set(ylim=(0,1),xlabel='Decoder block index',ylabel='Global-peak accuracy',title=partition.replace('_',' '))
        ax.text(.5,-.25,'; '.join(notes),transform=ax.transAxes,ha='center',fontsize=9)
        files+=_export(fig,out,'localization_'+partition,dpi)
    return files


def plot_montage(examples,image_paths,out,*,partition,layer,dpi=300):
    from PIL import Image
    from matplotlib.patches import Rectangle
    if partition not in PARTITIONS:raise ValueError('Unknown partition')
    examples=list(examples)[:3]
    if not examples:return []
    maps=[np.asarray(e['group_map']) for e in examples]
    if any(m.shape!=(1536,) or not np.isfinite(m).all() or (m<0).any() for m in maps):raise ValueError('Invalid localization map')
    norm=_norm(np.stack(maps));cmap=plt.colormaps['viridis'].with_extremes(bad='#bdbdbd')
    fig,axes=plt.subplots(len(examples),3,figsize=(14,4*len(examples)),squeeze=False,layout='constrained')
    try:
        for row,(example,values) in enumerate(zip(examples,maps)):
            target=example['target'];peak=example['group_result'];camera=target['camera'];width,height=target['image_size'];extent=(0,width,height,0)
            with Image.open(image_paths[example['camera_paths'][camera]]) as source:image=np.asarray(source.convert('RGB'))
            for ax in axes[row,:2]:
                ax.imshow(image,extent=extent);x1,y1,x2,y2=target['bbox'];ax.add_patch(Rectangle((x1,y1),x2-x1,y2-y1,fill=False,ec='#E69F00',lw=2));ax.axis('off')
            axes[row,0].set_title(camera+': input and bbox');axes[row,0].text(.5,-.07,example['matched_span']['text'],transform=axes[row,0].transAxes,ha='center',wrap=True)
            ci=CAMERAS.index(camera);axes[row,1].imshow(np.ma.masked_equal(values[ci*256:(ci+1)*256].reshape(16,16),0),extent=extent,cmap=cmap,norm=norm,alpha=.65)
            axes[row,1].set_title(f'Layer index {layer}: target camera')
            peak_camera=peak['peak_camera'];ax=axes[row,2]
            with Image.open(image_paths[example['camera_paths'][peak_camera]]) as source:image=np.asarray(source.convert('RGB'))
            ph,pw=image.shape[:2];ax.imshow(image,extent=(0,pw,ph,0));ci=CAMERAS.index(peak_camera)
            ax.imshow(np.ma.masked_equal(values[ci*256:(ci+1)*256].reshape(16,16),0),extent=(0,pw,ph,0),cmap=cmap,norm=norm,alpha=.65)
            r,c=divmod(peak['peak_index']%256,16);ax.plot((c+.5)*pw/16,(r+.5)*ph/16,'+',color='white',markersize=14,mew=2);ax.axis('off');ax.set_title(peak_camera+': global peak; '+('hit' if peak['correct'] else 'miss'))
        fig.suptitle(f'Deterministic layer index {layer} localization examples (post hoc)')
        return _export(fig,out,'montage_'+partition,dpi)
    except BaseException:
        plt.close(fig);raise
