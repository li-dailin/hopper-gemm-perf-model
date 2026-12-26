import random

SEEDS=(1900,1901,1902)
MODES=[f'{b}/{s}' for b in (64,128) for s in (2,3,4)]
DIMS=[(m,3584,k) for k in (3584,18944) for m in (64,512,1024)]
TARGETS=[d for d in DIMS if d[0]>64]

def order(seed,d,rep,short):
    options=MODES[:] if short else MODES+['cuBLAS']
    random.Random(str([seed,*d,rep,int(short)])).shuffle(options)
    return options

def inputs(seed,k):
    import numpy as np
    rng=np.random.RandomState([seed,k])
    return tuple(rng.randint(0,5,size=(n,k),dtype=np.int8)-np.int8(2) for n in (1024,3584))
