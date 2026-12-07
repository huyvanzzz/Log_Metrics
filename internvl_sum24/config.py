SCHEMA='internvl-sum24-workflow-v1'
PROMPT_SCHEMA='internvl-sum24-prompt-v1'
LAYERS=tuple(range(24))
VISUAL_TOKENS=1536
TEST_COUNT=16817
PROBING_COUNT=2581
CAUSAL_K=64
PARTITIONS=('with_coordinates','without_coordinates')


def validate_options(k,batch_size):
    if type(k) is not int or not 1<=k<=VISUAL_TOKENS:raise ValueError('TOP_K must be an integer 1–1536')
    if type(batch_size) is not int or batch_size<1:raise ValueError('BATCH_SIZE must be a positive integer')
    return k,batch_size


def validate_causal_k(value):
    if type(value) is not int or not 1<=value<=VISUAL_TOKENS:raise ValueError('CAUSAL_TOP_K must be an integer 1–1536')
    return value
