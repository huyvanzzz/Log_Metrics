import json,zipfile
from pathlib import Path
import pytest


def results():
    groups=[{'layers':[17,17],'correct':1,'total':2,'accuracy':.5},
            {'layers':[22,22],'correct':2,'total':2,'accuracy':1.0}]
    part={'total_targets':3,'eligible_targets':2,'coverage':2/3,'reasons':{'eligible':2,'missing_phrase':1},
          'groups':groups,'unreachable_total':1,'unreachable_eligible':1}
    return {'summary':{'with_coordinates':part,'without_coordinates':part},
            'metadata':{'layer_indices':[17,22],'query':'generated token representation including own key'},
            'localization':[{'sample_id':'s','partition':'with_coordinates','targets':[{'attention_maps':[[0]*384]*2,'status':'eligible'}]}],
            'responses':[{'sample_id':'s','generated_ids':[1],'response':'A road.'}]}


def test_report_numbers_figures_and_payload_free_zip(tmp_path):
    from smolvlm_localization_layers.report import render_results
    (tmp_path/'checkpoint.pt').write_bytes(b'excluded')
    output=render_results(results(),tmp_path)
    assert len(output['figures'])==2
    assert all(Path(path).stat().st_size for path in output['figures'])
    with zipfile.ZipFile(output['archive']) as archive:
        names=archive.namelist()
        assert 'summary.csv' in names and 'localization_audit.json' in names
        assert not any(n.endswith('.pt') for n in names)
        assert b'attention_maps' not in archive.read('localization_audit.json')
        assert archive.read('summary.csv').decode().count('with_coordinates')==2
        assert 'manifest.json' in names
    assert json.loads((tmp_path/'summary.json').read_text())==results()['summary']


def test_report_rejects_mixed_layers_and_denominators(tmp_path):
    from smolvlm_localization_layers.report import render_results
    data=results();data['summary']['with_coordinates']['groups'][1]['total']=3
    with pytest.raises(ValueError):render_results(data,tmp_path)
    assert not (tmp_path/'summary.json').exists()
