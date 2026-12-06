import numpy as np

def test_prompt_plot_outputs_and_closes(tmp_path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from internvl_sum24.plotting import plot_prompt
    files=plot_prompt(np.arange(1536,dtype=float),tmp_path,dpi=30)
    assert len(files)==6 and all(p.exists() for p in files)
    assert not plt.get_fignums()

def test_prompt_bars_share_spatial_scale_and_camera_labels(tmp_path,monkeypatch):
    import matplotlib.pyplot as plt
    import internvl_sum24.plotting as plotting
    captured=[]
    def capture(fig,out,name,dpi):
        captured.append((name,fig));return []
    monkeypatch.setattr(plotting,'_export',capture)
    values=np.arange(1536,dtype=float);values[0]=0
    plotting.plot_prompt(values,tmp_path,dpi=30)
    try:
        bars=captured[0][1].axes[0]
        assert bars.get_yscale()=='log'
        assert len(bars.patches)==1535
        assert [t.get_text() for t in bars.get_xticklabels()]==list(plotting.CAMERAS)
        assert len(bars.lines)==5
        spatial=captured[1][1].axes[0].images[0]
        import numpy.testing as npt
        npt.assert_allclose(bars.patches[-1].get_facecolor(),spatial.cmap(spatial.norm(values[-1])))
    finally:
        for _,fig in captured:plt.close(fig)
