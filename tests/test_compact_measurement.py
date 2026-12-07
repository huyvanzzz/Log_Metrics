import types
import numpy as np
import torch

def test_compact_predecessors_and_logical_positions():
    from internvl_compact_checks.measurement import prepare_compact_replay
    model=types.SimpleNamespace(model=types.SimpleNamespace(layers=[]),get_input_embeddings=lambda:torch.nn.Embedding(30,3))
    rows=[dict(input_ids=[1,5,5,5,5,8],image_positions=[1,2,3,4]),dict(input_ids=[1,5,5,5,5,9,8],image_positions=[1,2,3,4])]
    b=prepare_compact_replay(model,rows,np.ones((2,4,3),dtype='f4'),[[10,2,11],[12]],selections=[[1],[2]],special_ids=[2])
    assert b['input_ids'][0].tolist()==[1,5,8,10,2,11]
    assert b['position_ids'][0].tolist()==[0,2,5,6,7,8]
    assert b['content_query_positions'][0]==[3,5]
    assert b['content_labels'][0].tolist()==[-100,-100,-100,10,-100,11]
    assert b['image_positions']==[[1],[2]]
    c=prepare_compact_replay(model,rows,np.ones((2,4,3),dtype='f4'),[[10],[12]],selections=[list(range(4))]*2,action='remove')
    assert c['image_positions']==[[],[]]
    assert c['position_ids'][0,-3:].tolist()==[0,5,6]

def test_unique_conditions_and_reduction():
    from internvl_compact_checks.measurement import causal_specs,reduce_ranking
    assert len(causal_specs(['sum24']))==10
    assert len(causal_specs(['sum24','16','17']))==18
    values=np.ones((2,24,1536),dtype='f4')/1536
    np.testing.assert_allclose(reduce_ranking(values,list(range(24)),'sum24'),24/1536)


def test_compact_scoring_matches_full_head_oracle_without_outer_forward():
    from internvl_compact_checks.measurement import prepare_compact_replay
    from internvl_analysis.collector import score_fixed_answer
    class Decoder:
        layers=[]
        def __call__(self,inputs_embeds=None,**kwargs):
            return types.SimpleNamespace(last_hidden_state=inputs_embeds.cumsum(1))
    embedding=torch.nn.Embedding(30,3)
    class Model:
        model=Decoder()
        output=torch.nn.Linear(3,30,bias=False)
        def get_input_embeddings(self):return embedding
        def __call__(self,*args,**kwargs):raise AssertionError('Outer last-position head must not run')
    model=Model()
    rows=[dict(input_ids=[1,5,5,5,5,8],image_positions=[1,2,3,4]),dict(input_ids=[1,5,5,5,5,9,8],image_positions=[1,2,3,4])]
    for action in ('keep','remove'):
        b=prepare_compact_replay(model,rows,np.ones((2,4,3),dtype='f4'),[[10,2,11],[12]],selections=[[1],[2]],special_ids=[2],action=action)
        h=model.model(**b).last_hidden_state
        full=model.output(h).float().log_softmax(-1)
        expected=[]
        for i,positions in enumerate(b['content_query_positions']):
            expected.append(torch.stack([full[i,p-1,b['input_ids'][i,p]] for p in positions]).mean())
        torch.testing.assert_close(score_fixed_answer(model,b,chunk_size=1),torch.stack(expected))
