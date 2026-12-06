"""CPU-only visualizations of the original 24-layer sum measurement."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from internvl_analysis.localization import CAMERAS, PARTITIONS


def _export(fig,out,name,dpi):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    files=[out/(name+suffix) for suffix in ('.png','.pdf')]
    try:
        for path in files:fig.savefig(path,dpi=dpi,bbox_inches='tight')
    finally:plt.close(fig)
    return files


def _norm(values):
    positive=np.asarray(values)[np.asarray(values)>0]
    maximum=float(positive.max()) if positive.size else 1.
    minimum=float(positive.min()) if positive.size else 1.e-6
    return LogNorm(min(minimum,maximum/10),maximum)


def plot_prompt(mean,out,*,dpi=300):
    values=np.asarray(mean)
    if values.shape!=(1536,) or not np.isfinite(values).all() or (values<0).any():raise ValueError('Expected finite nonnegative Sum24 vector [1536]')
    files=[];cmap=plt.colormaps['viridis'].with_extremes(bad='#bdbdbd');norm=_norm(values)
    fig,ax=plt.subplots(figsize=(15,4),layout='constrained')
    positive=values>0
    ax.bar(np.arange(1536)[positive],values[positive],width=1,color=cmap(norm(values[positive])))
    ax.set(xlabel='Camera / visual token index',ylabel='Mean summed attention score (log)',yscale='log',title='Mean summed attention score — layers 0–23',xlim=(-.5,1535.5))
    if not positive.any():ax.set_ylim(1.e-6,1.)
    ax.set_xticks(np.arange(6)*256+127.5,CAMERAS)
    for boundary in range(256,1536,256):ax.axvline(boundary-.5,color='#777777',lw=.7,alpha=.7)
    files+=_export(fig,out,'prompt_tokens',dpi)
    fig,axes=plt.subplots(1,6,figsize=(18,3.5),layout='constrained')
    for i,ax in enumerate(axes):
        image=ax.imshow(np.ma.masked_equal(values[i*256:(i+1)*256].reshape(16,16),0),cmap=cmap,norm=norm,interpolation='nearest');ax.set_title(CAMERAS[i]);ax.set_xticks([]);ax.set_yticks([])
    fig.colorbar(image,ax=list(axes),label='Mean summed attention score — layers 0–23 (log)',shrink=.8)
    files+=_export(fig,out,'prompt_spatial',dpi)
    fig,ax=plt.subplots(figsize=(8,4),layout='constrained')
    counts,edges=np.histogram(values,bins=100)
    positive=counts[counts>0];countnorm=LogNorm(1,max(2,int(positive.max()) if positive.size else 2))
    ax.bar(edges[:-1],counts,width=np.diff(edges),align='edge',color=plt.colormaps['magma'](countnorm(np.maximum(counts,1))))
    ax.set(xlabel='Mean summed attention score — layers 0–23 (linear)',ylabel='Position count (log)',yscale='log',title='1536 mean visual positions; 100 bins')
    files+=_export(fig,out,'prompt_histogram',dpi)
    return files


def plot_causal_scatter(records,out,*,dpi=300):
    fig,ax=plt.subplots(figsize=(7,6),layout='constrained')
    for strategy,label,color in (('top','Top','#0072B2'),('random','Random','#E69F00'),('bottom','Bottom','#009E73')):
        points=[r for r in records if r['strategy']==strategy]
        ax.scatter([r['comp'] for r in points],[r['sgap'] for r in points],s=12,alpha=.45,c=color,label=label)
    ax.set(xlabel='Comprehensiveness: removal drop',ylabel='Sufficiency gap: keep-only drop',title='Original response causal scores: Sum layers 0–23');ax.legend()
    return _export(fig,out,'causal_scatter',dpi)


def plot_localization_bars(summary,out,*,dpi=300):
    files=[]
    for partition in PARTITIONS:
        info=summary[partition];group=info['groups'][0]
        fig,ax=plt.subplots(figsize=(5,4),layout='constrained')
        if group['accuracy'] is not None:ax.bar(['Sum layers 0–23'],[group['accuracy']],color='#0072B2')
        else:ax.text(.5,.5,'No eligible targets',transform=ax.transAxes,ha='center')
        ax.set(ylim=(0,1),ylabel='Global-peak localization accuracy',title=partition.replace('_',' '))
        ax.text(.5,-.2,f"Eligible {info['eligible_targets']} / {info['total_targets']} targets",transform=ax.transAxes,ha='center')
        files+=_export(fig,out,'localization_'+partition,dpi)
    return files


def plot_montage(examples,image_paths,out,*,partition,dpi=300):
    from PIL import Image
    from matplotlib.patches import Rectangle
    if partition not in PARTITIONS:raise ValueError('Unknown partition')
    examples=list(examples)[:3]
    if not examples:return []
    maps=[np.asarray(e['group_map']) for e in examples]
    if any(m.shape!=(1536,) or not np.isfinite(m).all() or (m<0).any() for m in maps):raise ValueError('Invalid Sum24 montage map')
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
            axes[row,1].set_title('Sum layers 0–23: target camera')
            peak_camera=peak['peak_camera'];ax=axes[row,2]
            with Image.open(image_paths[example['camera_paths'][peak_camera]]) as source:image=np.asarray(source.convert('RGB'))
            ph,pw=image.shape[:2];ax.imshow(image,extent=(0,pw,ph,0));ci=CAMERAS.index(peak_camera)
            ax.imshow(np.ma.masked_equal(values[ci*256:(ci+1)*256].reshape(16,16),0),extent=(0,pw,ph,0),cmap=cmap,norm=norm,alpha=.65)
            r,c=divmod(peak['peak_index']%256,16);ax.plot((c+.5)*pw/16,(r+.5)*ph/16,'+',color='white',markersize=14,mew=2);ax.axis('off');ax.set_title(peak_camera+': global peak; '+('hit' if peak['correct'] else 'miss'))
        fig.suptitle('Deterministic Sum layers 0–23 localization examples')
        return _export(fig,out,'montage_'+partition,dpi)
    except BaseException:
        plt.close(fig);raise
