"""Immutable benchmark policies shared by cache, inputs and workers."""
MODEL_ID = 'OpenGVLab/InternVL2_5-2B'
MODEL_REVISION = '573169ee54df216786bb9a189e9a32a060a008cf'
PREPARED_ID = 'huyvanzzz/prepared_data'
PREPARED_REVISION = 'd2a6914f681dbb9148c4ac11e6fa92452010506e'
PREPARED_SHA256 = '0459b3120bcacd35044613ae89c653d01671344ae5bff28e701bd160cfc5c112'
IMAGE_ID = 'minhdang0901/drivelm-nuscenes-v1-0'
IMAGE_REVISION = '6c4336a5279eaba3f3dfc5b525cc6ba57d55d61a'
CAMERA_KEYS = ('Front','Front-Left','Front-Right','Back','Back-Left','Back-Right')
CAMERA_LABELS = CAMERA_KEYS
COUNT = TEST_COUNT = 16817
FRAME_COUNT = 189
BATCH_SIZE = 16
CONFIGS = ('base', 'top_k')
SEED = 42
TOP_K = 64
MAX_NEW_TOKENS = 512
IMAGE_TOKEN_ID = 92546
EOS_TOKEN_ID = 92542
PAD_TOKEN_ID = 2
VISUAL_TOKENS = 1536
GEOMETRY = (6,256,2048)


def validate_top_k(top_k):
    if type(top_k) is not int or not 1 <= top_k <= VISUAL_TOKENS:
        raise ValueError(f'top_k must be an integer from 1 to {VISUAL_TOKENS}')
    return top_k


def validate_run_policy(config, top_k=None):
    if config.get('schema_version') != 2 or config.get('configs') != list(CONFIGS):
        raise ValueError('Unsupported benchmark run schema (legacy top32); choose a new OUTPUT')
    actual = validate_top_k(config.get('top_k'))
    if top_k is not None and actual != validate_top_k(top_k):
        raise ValueError('Resume measurement identity mismatch: top_k changed; choose a new OUTPUT')
    return config
