"""CPU-only figures for FP32-reconstructed InternVL attention. No model imports."""
from pathlib import Path
import json
import zipfile
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.cm import ScalarMappable
from .localization import CAMERAS, LAYER_GROUPS, PARTITIONS

_STYLE={'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,
        'axes.spines.right':False,'pdf.fonttype':42,'figure.facecolor':'white'}
_FIGURES={'token_atlas','spatial_atlas','layer_histogram','generated_groups',
           'generated_histogram','causal_scatter','localization_with_coordinates',
           'localization_without_coordinates','montage_with_coordinates',
           'montage_without_coordinates'}


def _values(values):
    values=np.asarray(values,dtype=np.float64)
    if values.shape!=(24,1536) or not np.isfinite(values).all() or (values<0).any():
        raise ValueError('Expected finite nonnegative [24,1536] attention means')
    return values


def shared_scales(values):
    values=_values(values)
    maximum=float(values.max()) or 1.
    positive=values[values>0]
    minimum=float(positive.min()) if positive.size else maximum*1e-6
    minimum=max(np.finfo(float).tiny,10.**np.floor(np.log10(minimum)))
    if minimum>=maximum:minimum=maximum/10
    return dict(vmax=maximum,log_vmin=minimum,
                histogram_edges=np.linspace(0,maximum,101),zero_display='gray; no bar')


def histogram_counts(values,edges):
    values=_values(values);edges=np.asarray(edges)
    if edges.shape!=(101,) or not np.isfinite(edges).all() or not np.all(np.diff(edges)>0):
        raise ValueError('Expected 100 common increasing linear bins')
    if not np.allclose(np.diff(edges),np.diff(edges)[0]):raise ValueError('Bins must be linear')
    counts=np.stack([np.histogram(row,edges)[0] for row in values])
    if not np.all(counts.sum(1)==1536):raise ValueError('Bins must contain all 1536 positions')
    return counts


def _export(fig,out,name,dpi=300):
    root=Path(out);root.mkdir(parents=True,exist_ok=True)
    paths=[root/f'{name}.{ext}' for ext in ('png','pdf')]
    try:
        for path in paths:fig.savefig(path,dpi=dpi,facecolor='white')
    finally:plt.close(fig)
    return paths


def plot_token_atlas(values,out,*,title='Last-prompt visual attention',scales=None,dpi=300):
    values=_values(values);scales=shared_scales(values) if scales is None else scales
    norm=LogNorm(scales['log_vmin'],scales['vmax'])
    with plt.rc_context(_STYLE):
        fig,axes=plt.subplots(6,4,figsize=(24,23),layout='constrained')
        for layer,ax in enumerate(axes.flat):
            row=values[layer];colors=plt.colormaps['viridis'](norm(np.ma.masked_equal(row,0)))
            ax.bar(np.arange(1536),row,width=1,linewidth=0,color=colors)
            for boundary in range(256,1536,256):ax.axvline(boundary-.5,color='.7',lw=.5)
            ax.set(yscale='log',ylim=(scales['log_vmin'],scales['vmax']),xlim=(-.5,1535.5),
                   title=f'Layer {layer}',xlabel='Visual-token index',ylabel='Mean attention (log)')
            ax.set_xticks([0,256,512,768,1024,1280,1535])
            top=ax.secondary_xaxis('top');top.set_xticks(np.arange(6)*256+127.5,CAMERAS,rotation=25,fontsize=6)
            top.tick_params(length=0);ax.set_title(f'Layer {layer}',pad=35)
        fig.suptitle(title)
        fig.colorbar(ScalarMappable(norm=norm,cmap='viridis'),ax=axes,label='Mean attention (log)',shrink=.6)
        return _export(fig,out,'token_atlas',dpi)


def plot_spatial_atlas(values,out,*,title='Last-prompt spatial attention',scales=None,dpi=300):
    values=_values(values);scales=shared_scales(values) if scales is None else scales
    norm=LogNorm(scales['log_vmin'],scales['vmax']);cmap=plt.colormaps['viridis'].with_extremes(bad='lightgray')
    with plt.rc_context(_STYLE):
        fig=plt.figure(figsize=(28,17),layout='constrained')
        grid=fig.add_gridspec(6,5,width_ratios=[1,1,1,1,.035])
        for layer in range(24):
            sub=fig.add_subfigure(grid[layer//4,layer%4]);sub.suptitle(f'Layer {layer}')
            axes=sub.subplots(1,6,gridspec_kw={'wspace':.05})
            for camera,(name,ax) in enumerate(zip(CAMERAS,axes)):
                ax.imshow(np.ma.masked_equal(values[layer,camera*256:(camera+1)*256].reshape(16,16),0),
                          norm=norm,cmap=cmap,origin='upper',interpolation='none')
                ax.set_title(name,rotation=30,fontsize=6);ax.set_xticks([]);ax.set_yticks([])
                for spine in ax.spines.values():spine.set_visible(False)
        fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),cax=fig.add_subplot(grid[:,4]),label='Mean attention (log; zero = gray)')
        fig.suptitle(title)
        return _export(fig,out,'spatial_atlas',dpi)


def plot_layer_histogram(values,out,*,title='Distribution of visual attention',scales=None,dpi=300,name='layer_histogram'):
    values=_values(values);scales=shared_scales(values) if scales is None else scales
    edges=scales['histogram_edges'];counts=histogram_counts(values,edges)
    with plt.rc_context(_STYLE):
        fig,ax=plt.subplots(figsize=(11,7),layout='constrained')
        im=ax.imshow(np.ma.masked_equal(counts.T,0),origin='lower',aspect='auto',interpolation='none',
            extent=(-.5,23.5,edges[0],edges[-1]),cmap='magma',norm=LogNorm(1,max(2,int(counts.max()))))
        ax.set(title=title,xlabel='Layer',ylabel='Mean visual-token attention');ax.set_xticks(range(24))
        fig.colorbar(im,ax=ax,label='Visual-position count (log)')
        return _export(fig,out,name,dpi)


def plot_generated_groups(mean,std,out,*,dpi=300):
    mean,std=np.asarray(mean),np.asarray(std)
    if mean.shape!=(24,3) or std.shape!=(24,3) or not np.isfinite(mean).all() or not np.isfinite(std).all() or (std<0).any():
        raise ValueError('Expected finite [24,3] group means and nonnegative SD')
    with plt.rc_context(_STYLE):
        fig,ax=plt.subplots(figsize=(10,5),layout='constrained')
        for index,(name,color) in enumerate(zip(('Image','Prompt','Generated'),('#0072B2','#E69F00','#009E73'))):
            ax.plot(range(24),mean[:,index],label=name,color=color)
            ax.fill_between(range(24),np.clip(mean[:,index]-std[:,index],0,1),np.clip(mean[:,index]+std[:,index],0,1),color=color,alpha=.2)
        ax.set(xlabel='Layer',ylabel='Attention fraction',ylim=(0,1));ax.set_xticks(range(24));ax.legend();ax.grid(alpha=.2)
        return _export(fig,out,'generated_groups',dpi)


def plot_causal_scatter(records,out,*,dpi=300):
    """Records: layer, strategy (top/bottom/random), comp, sgap; one point/question."""
    records=list(records);layers=(1,6,12,18,23)
    points=[(float(r['comp']),float(r['sgap'])) for r in records]
    if points and not np.isfinite(points).all():raise ValueError('Nonfinite causal scores')
    if any(r['layer'] not in layers or r['strategy'] not in ('top','bottom','random') for r in records):raise ValueError('Unknown causal layer/strategy')
    values=np.asarray(points or [(0.,0.),(1.,1.)]);lo=values.min(0);hi=values.max(0);pad=np.maximum((hi-lo)*.05,.02)
    with plt.rc_context(_STYLE):
        fig,axes=plt.subplots(1,5,figsize=(21,4.5),layout='constrained')
        for layer,ax in zip(layers,axes):
            for strategy,color in (('top','#0072B2'),('random','#E69F00'),('bottom','#009E73')):
                subset=[r for r in records if r['layer']==layer and r['strategy']==strategy]
                ax.scatter([r['comp'] for r in subset],[r['sgap'] for r in subset],s=14,alpha=.65,color=color,label=strategy.title())
            ax.set(title=f'Layer {layer}',xlabel='Normalized comprehensiveness',ylabel='Normalized sufficiency gap',
                   xlim=(lo[0]-pad[0],hi[0]+pad[0]),ylim=(lo[1]-pad[1],hi[1]+pad[1]));ax.grid(alpha=.15)
        axes[0].legend()
        return _export(fig,out,'causal_scatter',dpi)


def plot_localization_bars(summary,out,*,dpi=300):
    paths=[]
    for partition in PARTITIONS:
        data=summary[partition];groups=data['groups']
        with plt.rc_context(_STYLE):
            fig,ax=plt.subplots(figsize=(9,5),layout='constrained')
            values=[g['accuracy'] if g['accuracy'] is not None else 0 for g in groups]
            bars=ax.bar(range(6),values,color='#0072B2')
            for bar,g in zip(bars,groups):ax.annotate('N/A' if g['accuracy'] is None else f"{g['accuracy']:.1%}",(bar.get_x()+bar.get_width()/2,bar.get_height()),ha='center',va='bottom')
            ax.set_xticks(range(6),[f'{a}–{b}' for a,b in LAYER_GROUPS]);ax.set(ylim=(0,1.08),xlabel='Layers',ylabel='Localization accuracy',title=f"{partition.replace('_',' ')}; eligible {data['eligible_targets']}/{data['total_targets']}")
            paths+=_export(fig,out,'localization_'+partition,dpi)
    return paths


def bundle_figures(directory,output,*,names,metadata,caption):
    """Strict allowlist: figures only, no checkpoints/cache/shards or traversal."""
    names=list(names)
    if not names or len(names)!=len(set(names)) or any(name not in _FIGURES for name in names):raise ValueError('Unknown/duplicate figure name')
    root=Path(directory);paths=[root/f'{name}.{ext}' for name in names for ext in ('png','pdf')]
    if any(not p.is_file() or p.stat().st_size==0 for p in paths):raise ValueError('Missing/empty figure')
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(output,'w',compression=zipfile.ZIP_STORED) as archive:
        for path in paths:archive.write(path,path.name)
        archive.writestr('metadata.json',json.dumps(metadata,sort_keys=True,indent=2,allow_nan=False)+'\n')
        archive.writestr('caption.txt',str(caption)+'\n')
    return output


def plot_prompt(mean,out,*,dpi=300):
    scales=shared_scales(mean)
    return (plot_token_atlas(mean,out,scales=scales,dpi=dpi)+plot_spatial_atlas(mean,out,scales=scales,dpi=dpi)
            +plot_layer_histogram(mean,out,scales=scales,dpi=dpi))


def plot_generated(mean,std,visual_mean,out,*,dpi=300):
    return plot_generated_groups(mean,std,out,dpi=dpi)+plot_layer_histogram(visual_mean,out,name='generated_histogram',dpi=dpi)


def plot_montage(examples,image_paths,out,*,partition,dpi=300):
    """Examples require group_map[1536]; wrong-camera peaks get their own panel."""
    from PIL import Image
    from matplotlib.patches import Rectangle
    if partition not in PARTITIONS:raise ValueError('Unknown localization partition')
    examples=list(examples)[:3]
    if not examples:return []
    maps=[np.asarray(e['group_map'],dtype=float) for e in examples]
    if any(m.shape!=(1536,) or not np.isfinite(m).all() or (m<0).any() for m in maps):raise ValueError('Expected nonnegative finite group_map[1536]')
    maximum=max(float(m.max()) for m in maps) or 1.
    positives=np.concatenate([m[m>0] for m in maps]);minimum=float(positives.min()) if positives.size else maximum*1e-6
    norm=LogNorm(min(minimum,maximum/10),maximum)
    with plt.rc_context(_STYLE):
        fig,axes=plt.subplots(len(examples),3,figsize=(14,4*len(examples)),squeeze=False,layout='constrained')
        for row,(example,values) in enumerate(zip(examples,maps)):
            target=example['target'];group=example['group_result'];camera=target['camera'];peak_camera=group['peak_camera']
            raw=example['camera_paths'][camera]
            with Image.open(image_paths[raw]) as source:image=np.asarray(source.convert('RGB'))
            width,height=target['image_size'];extent=(0,width,height,0)
            x1,y1,x2,y2=target['bbox']
            for ax in axes[row,:2]:
                ax.imshow(image,extent=extent);ax.add_patch(Rectangle((x1,y1),x2-x1,y2-y1,fill=False,ec='#E69F00',lw=2));ax.axis('off')
            axes[row,0].set_title(f'{camera}: input and annotated bbox')
            ci=CAMERAS.index(camera)
            axes[row,1].imshow(np.ma.masked_equal(values[ci*256:(ci+1)*256].reshape(16,16),0),extent=extent,origin='upper',cmap='viridis',norm=norm,alpha=.65,interpolation='bilinear')
            axes[row,1].set_title(f"Layers {group['layer_start']}–{group['layer_end']}: target camera")
            peak_ax=axes[row,1] if peak_camera==camera else axes[row,2]
            if peak_camera!=camera:
                with Image.open(image_paths[example['camera_paths'][peak_camera]]) as source:peak_image=np.asarray(source.convert('RGB'))
                pw,ph=peak_image.shape[1],peak_image.shape[0]
                peak_ax.imshow(peak_image,extent=(0,pw,ph,0));pi=CAMERAS.index(peak_camera)
                peak_ax.imshow(np.ma.masked_equal(values[pi*256:(pi+1)*256].reshape(16,16),0),extent=(0,pw,ph,0),origin='upper',cmap='viridis',norm=norm,alpha=.65,interpolation='bilinear')
                token=group['peak_index']%256;r,c=divmod(token,16);center=((c+.5)*pw/16,(r+.5)*ph/16)
                peak_ax.set_title(f'{peak_camera}: global peak (wrong camera)')
            else:
                center=group['peak_center'];axes[row,2].axis('off')
            peak_ax.plot(*center,'+',color='white',markersize=13,mew=2)
            axes[row,2].axis('off')
            axes[row,0].set_xlabel(example['matched_span']['text']);axes[row,0].text(.5,-.08,example['matched_span']['text'],transform=axes[row,0].transAxes,ha='center')
        fig.suptitle('Post-hoc examples from highest-accuracy layer group')
        return _export(fig,out,'montage_'+partition,dpi)
