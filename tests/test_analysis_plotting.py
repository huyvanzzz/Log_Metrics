import numpy as np
import pytest
from internvl_analysis import plotting as p


def test_histogram_and_scales_zero():
    value=np.zeros((24,1536)); value[23,1535]=.1
    scales=p.shared_scales(value)
    counts=p.histogram_counts(value,scales['histogram_edges'])
    assert counts.shape==(24,100)
    assert np.all(counts.sum(1)==1536)
    assert scales['log_vmin']>0
    with pytest.raises(ValueError):p.shared_scales(np.zeros((30,384)))


def test_atlas_layout_and_log(monkeypatch,tmp_path):
    observed={}
    def capture(fig,out,name,dpi):
        observed[name]=fig
        return []
    monkeypatch.setattr(p,'_export',capture)
    values=np.ones((24,1536))*.001;values[:,0]=0
    p.plot_token_atlas(values,tmp_path)
    fig=observed['token_atlas']
    assert len([ax for ax in fig.axes if len(ax.patches)==1536])==24
    assert all(ax.get_yscale()=='log' for ax in fig.axes if ax.patches)
    p.plt.close(fig)
    p.plot_spatial_atlas(values,tmp_path)
    fig=observed['spatial_atlas']; axes=[ax for ax in fig.axes if ax.images]
    assert len(axes)==144 and all(ax.images[0].get_array().shape==(16,16) for ax in axes)
    assert axes[0].images[0].get_array().mask[0,0]
    p.plt.close(fig)


def test_export_and_allowlist(tmp_path):
    paths=p.plot_layer_histogram(np.zeros((24,1536)),tmp_path,dpi=30)
    assert {path.suffix for path in paths}=={'.png','.pdf'}
    archive=p.bundle_figures(tmp_path,tmp_path/'figures.zip',names=['layer_histogram'],metadata={'x':1},caption='definition')
    import zipfile
    with zipfile.ZipFile(archive) as z:
        assert set(z.namelist())=={'layer_histogram.png','layer_histogram.pdf','metadata.json','caption.txt'}
        assert all(x.compress_type==zipfile.ZIP_STORED for x in z.infolist())


def test_montage_wrong_camera_and_causal_limits(tmp_path,monkeypatch):
    from PIL import Image
    images={}
    for name in ('front','back'):
        images[name]=tmp_path/(name+'.png');Image.new('RGB',(160,90)).save(images[name])
    captured={}
    monkeypatch.setattr(p,'_export',lambda fig,out,name,dpi:captured.setdefault(name,fig))
    example=dict(target={'camera':'Front','image_size':[160,90],'bbox':[0,0,40,40]},
        matched_span={'text':'Red car'},camera_paths={'Front':'front','Back':'back'},group_map=np.ones(1536),
        group_result={'peak_camera':'Back','peak_index':768,'peak_center':[5,2.8125], 'layer_start':0,'layer_end':3})
    p.plot_montage([example],images,tmp_path,partition='with_coordinates')
    fig=captured['montage_with_coordinates'];assert len(fig.axes[2].images)==2
    assert len(fig.axes[1].lines)==0 and len(fig.axes[2].lines)==1
    p.plt.close(fig)
    p.plot_causal_scatter([dict(layer=1,strategy='top',comp=-1,sgap=2)],tmp_path)
    fig=captured['causal_scatter'];assert len({ax.get_xlim() for ax in fig.axes})==1
    assert len({ax.get_ylim() for ax in fig.axes})==1
    p.plt.close(fig)
