"""CPU-only reports for the fixed two-layer localization experiment."""
import csv
import io
import json
import math
import os
from pathlib import Path
import zipfile

from smolvlm_probing.state import atomic_json, digest

PARTITIONS = ('with_coordinates', 'without_coordinates')
LAYERS = (17, 22)


def _table(results):
    metadata = results['metadata']
    if metadata.get('layer_indices') != list(LAYERS):
        raise ValueError('Report requires exact layer indices [17,22]')
    rows = []
    for partition in PARTITIONS:
        data = results['summary'][partition]
        groups = data['groups']
        if len(groups) != 2:
            raise ValueError('Report requires two singleton layers')
        for layer, group in zip(LAYERS, groups):
            total, correct = group['total'], group['correct']
            if (group['layers'] != [layer, layer] or total != data['eligible_targets']
                    or not 0 <= correct <= total or total > data['total_targets']):
                raise ValueError('Localization layers or eligible denominator differ')
            expected = correct / total if total else None
            if (group['accuracy'] is None) != (expected is None) or (
                    expected is not None and not math.isclose(group['accuracy'], expected, abs_tol=1e-12)):
                raise ValueError('Accuracy differs from verified counts')
            rows.append(dict(partition=partition, layer_index=layer, layer_number=layer+1,
                correct=correct, eligible_targets=total, accuracy=expected,
                total_targets=data['total_targets'], coverage=data['coverage'],
                unreachable_total=data['unreachable_total'],
                unreachable_eligible=data['unreachable_eligible']))
    return rows


def render_results(results, output):
    """Write exact counts, two bars/partition, audits and a bounded artifact ZIP."""
    rows = _table(results)  # Validate before writing anything.
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    figures = output / 'figures'
    figures.mkdir(exist_ok=True)
    atomic_json(output/'summary.json', results['summary'])
    atomic_json(output/'figure_metadata.json', results['metadata'])
    atomic_json(output/'responses.json', results.get('responses', []))
    audit = [{**record, 'targets': [{key: value for key, value in target.items()
              if key != 'attention_maps'} for target in record['targets']]}
             for record in results['localization'] if record['targets']]
    atomic_json(output/'localization_audit.json', audit)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    (output/'summary.csv').write_text(buffer.getvalue(), encoding='utf-8')
    paths = []
    with plt.rc_context({'font.family':'serif', 'pdf.fonttype':42, 'figure.facecolor':'white'}):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), layout='constrained')
        try:
            for ax, partition in zip(axes, PARTITIONS):
                subset = [row for row in rows if row['partition'] == partition]
                values = [100*row['accuracy'] if row['accuracy'] is not None else 0 for row in subset]
                bars = ax.bar([0, 1], values, color=['#4776a9', '#d28c45'])
                labels = [f"{value:.1f}%\n{row['correct']}/{row['eligible_targets']}" if row['accuracy'] is not None
                          else 'N/A (0 eligible)' for row, value in zip(subset, values)]
                ax.bar_label(bars, labels=labels, padding=4, fontsize=10)
                data = results['summary'][partition]
                coverage = data['coverage']
                coverage_text = f'{coverage:.1%}' if coverage is not None else 'N/A'
                ax.set(title=partition.replace('_',' ') + f'\nCoverage: {coverage_text}',
                       xticks=[0, 1], xticklabels=['Index 17\nLayer 18', 'Index 22\nLayer 23'],
                       ylim=(0, 116), ylabel='Localization accuracy (%)')
            fig.suptitle('Direct attention from generated object-phrase tokens')
            for extension in ('png', 'pdf'):
                path = figures/f'localization_indices17_22.{extension}'
                fig.savefig(path, dpi=300)
                paths.append(path)
        finally:
            plt.close(fig)
    caption = ('Mean heads and original generated object-phrase query tokens, separately at indices 17 and 22. '
        'Global peak over 384 visual positions; correct camera and inclusive bbox grid-center hit. '
        'No layer averaging, prompt-query substitution, causal perturbation or best-layer selection. '
        'The two layers share the same eligible targets within each partition.')
    (figures/'caption.txt').write_text(caption+'\n', encoding='utf-8')
    names = ['summary.json','summary.csv','figure_metadata.json','responses.json','localization_audit.json',
             'figures/caption.txt',*[p.relative_to(output).as_posix() for p in paths]]
    if (output/'localization_run.json').is_file():
        names.append('localization_run.json')
    for path in (output/'logs').glob('*'):
        if path.is_file() and path.suffix in ('.log','.json','.jsonl') and not path.name.endswith('.pid.json'):
            names.append(path.relative_to(output).as_posix())
    archive = output/'localization_indices17_22.zip'
    temporary = archive.with_suffix('.partial.zip')
    with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED) as zipped:
        for name in names:
            zipped.write(output/name, arcname=name)
        zipped.writestr('manifest.json', json.dumps(dict(sha256={name:digest(output/name) for name in names},
            layer_indices=list(LAYERS), metadata=results['metadata']), indent=2, allow_nan=False))
    os.replace(temporary, archive)
    return dict(figures=paths, archive=archive, table=rows)
