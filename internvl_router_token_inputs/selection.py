"""Torch-free deterministic selection and camera-preserving adaptive spatial bins."""
import numpy as np


def region_ids(indices):
    patch = np.asarray(indices)%256
    return (patch//16//4)*4+(patch%16//4)


def importance_order(scores, maximum=128):
    scores = np.asarray(scores)
    if scores.ndim!=2 or scores.shape[1]!=1536 or not np.isfinite(scores).all():
        raise ValueError('Expected finite [QA,1536] original attention scores')
    return np.argsort(-scores,axis=1,kind='stable')[:,:maximum].astype(np.uint16)


def random_indices(rows, count, seed, namespace):
    if not 1<=count<=1536:
        raise ValueError('Invalid random token count')
    return np.stack([np.sort(np.random.default_rng(np.random.SeedSequence(
        [int(seed),int(namespace),int(row)])).choice(1536,count,replace=False)) for row in rows]).astype(np.uint16)


def pool_plan(total):
    """Balanced cameras; adaptive rectangles within each 16x16 patch grid.

    96 = six 4x4 outputs (original MP4); 64 = 11/11/11/11/10/10 cells.
    The 10/11-cell outputs use three horizontal strips with 3/4 adaptive columns.
    """
    if not 6<=total<=1536:
        raise ValueError('Pooling needs at least one token per camera')
    groups = []
    for camera in range(6):
        count = total//6+int(camera<total%6)
        height = int(np.sqrt(count))
        for y in range(height):
            width = count//height+int(y<count%height)
            y0,y1 = y*16//height,int(np.ceil((y+1)*16/height))
            for x in range(width):
                x0,x1 = x*16//width,int(np.ceil((x+1)*16/width))
                indices = camera*256+(np.arange(y0,y1)[:,None]*16+np.arange(x0,x1)[None,:]).ravel()
                groups.append(indices.astype(np.uint16))
    if len(groups)!=total:
        raise ValueError('Adaptive pool plan count mismatch')
    cameras = np.array([int(g[0])//256 for g in groups],np.int64)
    weights = np.stack([np.bincount(region_ids(g),minlength=16)/len(g) for g in groups]).astype(np.float32)
    return groups,cameras,weights


def pool_frame(frame, total):
    groups,_,_ = pool_plan(total)
    flat = np.asarray(frame).reshape(1536,-1)
    return np.stack([flat[g].mean(0,dtype=np.float32) for g in groups]).astype(np.float16)


def selected_geometry(indices):
    indices = np.asarray(indices)
    return indices.astype(np.int64)//256,np.eye(16,dtype=np.float32)[region_ids(indices)]
