"""Compact-only protocol, independent of old zero-embedding experiments."""
SCHEMA='internvl-compact-checks-v1'
TASKS=('causal_sum24','causal_16','causal_17','localization_16','localization_17','localization_18')
VISUAL_TOKENS=1536
BATCH_SIZE=8
TOP_K=64
MAX_NEW_TOKENS=64

def validate_options(top_k=64,batch_size=8,tasks=None):
    if type(top_k) is not int or not 1<=top_k<=VISUAL_TOKENS:raise ValueError('CAUSAL_TOP_K must be an integer 1-1536')
    if type(batch_size) is not int or batch_size<1:raise ValueError('BATCH_SIZE must be a positive integer')
    tasks=list(TASKS if tasks is None else tasks)
    if not tasks or any(t not in TASKS for t in tasks) or len(tasks)!=len(set(tasks)):raise ValueError('RUN_TASKS must contain distinct supported tasks')
    return top_k,batch_size,tasks
