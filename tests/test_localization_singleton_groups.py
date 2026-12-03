import numpy as np
import pytest
from smolvlm_probing.localization import evaluate_targets,aggregate_localization
from test_probing_localization import target


def test_singleton_layers_use_same_eligibility_and_original_peak():
    obj=target()
    decisions=[dict(status='eligible',target=obj,token_indices=[0],object_tag='one'),
               dict(status='missing_phrase',target=target(tag='two'),token_indices=[])]
    maps=np.zeros((1,2,384));maps[0,0,0]=.2;maps[0,1,64]=.3
    groups=((17,17),(22,22))
    evaluated=evaluate_targets(decisions,maps,layer_groups=groups)
    result=aggregate_localization([dict(sample_id='x',partition='with_coordinates',targets=evaluated)],layer_groups=groups)
    scores=result['with_coordinates']
    assert scores['eligible_targets']==1 and scores['total_targets']==2
    assert [(r['layers'],r['correct'],r['total']) for r in scores['groups']]==[([17,17],1,1),([22,22],0,1)]
    assert result['without_coordinates']['groups'][0]['accuracy'] is None


@pytest.mark.parametrize('groups',[(),((17,16),),((17,17),(17,17)),((True,True),),((30,30),)])
def test_aggregate_rejects_invalid_layer_groups(groups):
    with pytest.raises(ValueError):aggregate_localization([],layer_groups=groups)
