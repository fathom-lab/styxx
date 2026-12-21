"""The told-nothing search on made-up word sets: even groups, uneven groups, no groups, and a larger uneven set.

    python papers/mind-instrument/telepathy-v1/made_up_landmarks.py     (about two minutes on four cores)

No model's arrays are read. Its output on the build machine is made_up_landmarks.txt. Not used by any runner.
"""
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import telepathy_landmarks as lm    # noqa: E402
import telepathy_lib as lib         # noqa: E402
import telepathy_search as ts       # noqa: E402

def dm(X):
    X=X-X.mean(0); X=X/np.linalg.norm(X,axis=1,keepdims=True)
    G=X@X.T; return np.sqrt(np.maximum(0,2-2*G))*(1-np.eye(len(X)))
def world(sizes, noise, seed, dim=40, spread=0.6):
    r=np.random.default_rng(seed)
    cents=r.standard_normal((len(sizes),dim))
    Z=np.concatenate([cents[i]+spread*r.standard_normal((s,dim)) for i,s in enumerate(sizes)])
    out=[]
    for _ in range(2):
        Q,_=np.linalg.qr(r.standard_normal((dim,dim))); out.append(dm((Z+noise*r.standard_normal(Z.shape))@Q))
    n=len(Z); sa,sb=r.permutation(n),r.permutation(n)
    return out[0][sa][:,sa], out[1][sb][:,sb], np.argsort(sb)[sa]
def job(a):
    name,sizes,noise,seed=a
    DA,DB,truth=world(sizes,noise,seed); t=time.time()
    v0=lib.translate_v0(DA,DB); o=lm.search(DA,DB,seed,v0=v0)
    A,B=ts.standardise(DA),ts.standardise(DB)
    return name,noise,seed,(v0==truth).mean(),(o['pi']==truth).mean(),o['agreement'],ts.agreement(A,B,truth),o['chosen'],o['chosen_k'],time.time()-t
if __name__=='__main__':
    r=np.random.default_rng(5)
    jobs=[('8x12',[12]*8,0.35,s) for s in range(2)]+[('uneven96',[30,20,14,10,8,6,5,3],0.35,s) for s in range(2)]+[('nogroups96',[1]*96,0.35,s) for s in range(2)]+[('uneven240',[40,30,25,25,20,20,15,15,12,10,10,8,6,4],0.35,s) for s in range(2)]
    with Pool(4) as p:
        for x in p.imap(job,jobs): print('%-11s noise %.2f seed %d | june %.2f | search %.2f | agree %.3f truth %.3f | %s k=%s | %.0fs'%x,flush=True)
