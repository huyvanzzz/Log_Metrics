"""Plot only observed seven-point quality; dense selection has no fabricated quality."""
from pathlib import Path
import pandas as pd


def plots(output):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    output=Path(output)
    table=pd.read_csv(output/'summary_all_seeds.csv')
    observed=table[(table.split=='test') & (table['mode']=='mean_k') & (table.evaluation_source=='measured_7')]
    for metric in ('deg_pct','cvar95_pct'):
        fig,ax=plt.subplots(figsize=(7,4))
        for name,rows in observed.groupby('experiment'):
            points=rows.groupby('target')[['mean_prefill_tflops',metric]].mean().sort_values('mean_prefill_tflops')
            ax.plot(points.mean_prefill_tflops,points[metric],marker='o',label=name)
        ax.set(xlabel='Realized test prefill TFLOPs',ylabel=metric,title='Measured K7 quality; validation-frozen lambda')
        ax.legend();fig.tight_layout();fig.savefig(output/f'{metric}_vs_compute.png',dpi=160);plt.close(fig)
