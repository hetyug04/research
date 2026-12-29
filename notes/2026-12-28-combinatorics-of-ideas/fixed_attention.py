"""Which attention weights can be reused across loop steps?
Read-only demonstration on the local LoopedWSP weights. Requires NumPy.
Run: python fixed_attention.py [path-to-looped-wsp-probe]
The maze comparison uses the same local 5x5 neighbourhood as run_grid.py.
It does not test the full-attention or perturbed runners.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import numpy as np
import csv,sys,time,json
base = Path(sys.argv[1]) if len(sys.argv)>1 else Path.home()/'.gemini/antigravity/scratch/looped-wsp-probe'
folder=base/'LoopedWSP/weights/networks'
def load(file):
    W={}
    with np.load(file, allow_pickle=False) as z:
        for k in sorted({x.rsplit('.',1)[0] for x in z.files}):
            a=np.zeros(tuple(z[k+'.shape']))
            a.flat[z[k+'.idx'].astype(int)]=z[k+'.val']
            W[k]=a
    return W

def inspect(W,config):
    # Overapproximation: any nonzero coefficient could write its output.
    # A write anywhere in the repeated block counts, including later layers.
    written=np.zeros(W['out.W'].shape[0],dtype=bool)
    for i,heads in enumerate(config['layers']):
        p='L%d.' % i
        written |= W[p+'W2'].any(0) | (W[p+'b2']!=0)
        if heads: written |= W[p+'Wo'].any(0)
    reads=[]
    for i,heads in enumerate(config['layers']):
        offset=0
        for dk,dv in heads:
            cols=slice(offset,offset+dk)
            p='L%d.' % i
            reads.append(W[p+'Wq'][:,cols].any(1) | W[p+'Wk'][:,cols].any(1))
            offset+=dk
    return written,reads

def demonstrate(W,maze,cache):
    # Reuse the weights for each location, not the changing values.
    n=30
    r,c=np.divmod(np.arange(n*n),n)
    chars=np.array(['# SGo'.index(x) for x in maze])
    h=W['emb.row'][r]+W['emb.col'][c]+W['emb.char'][chars]
    dr,dc=np.meshgrid(np.arange(-2,3),np.arange(-2,3),indexing='ij')
    rr,cc=r[:,None]+dr.ravel(),c[:,None]+dc.ravel()
    valid=(rr>=0)&(rr<n)&(cc>=0)&(cc<n)
    near=np.where(valid,n*rr+cc,0)
    weights=None
    for step in range(1,2*n*n+1):
        if weights is None or not cache:
            q=h@W['L0.Wq']
            k=h@W['L0.Wk']
            weights=[]
            for start in (0,8,16,24):
                sl=slice(start,start+8)
                logits=np.einsum('id,ijd->ij',q[:,sl],k[near,sl])/np.sqrt(8.)
                logits[~valid]=-np.inf
                exp=np.exp(logits-logits.max(axis=1,keepdims=True))
                weights.append(exp/exp.sum(axis=1,keepdims=True))
        values=h@W['L0.Wv']
        heads=[np.einsum('ij,ijd->id',a,values[near,8*i:8*i+8]) for i,a in enumerate(weights)]
        mid=h+np.hstack(heads)@W['L0.Wo']
        new=mid+np.maximum(mid@W['L0.W1']+W['L0.b1'],0.)@W['L0.W2']+W['L0.b2']
        if np.array_equal(new,h): break
        h=new
    pred=''.join('# SGo'[x] for x in (h@W['out.W']+W['out.b']).argmax(axis=1))
    return h,step,pred

if __name__=='__main__':
    print('Per fixed input and fixed mask. Not certified does not mean variable.')
    for file in sorted(folder.glob('*.npz')):
        W=load(file)
        cfg=json.loads(file.with_suffix('.json').read_text())
        written,reads=inspect(W,cfg)
        fixed=sum(not np.any(written & read) for read in reads)
        print(f'{file.stem}: {fixed}/{len(reads)} attention heads certified fixed')
        if file.stem=='maze':
            print('  read by Q/K:',np.flatnonzero(np.logical_or.reduce(reads)))
            print('  never written:',np.flatnonzero(~written))
            assert fixed==len(reads)==4
            maze_weights=W
    with open(base/'data/test.csv',newline='') as f:
        rows=csv.reader(f)
        next(rows)
        for i in range(3):
            _,maze,target,*_=next(rows)
            cases=[]
            for cache in ([False,True] if i%2==0 else [True,False]):
                t=time.perf_counter()
                state,steps,answer=demonstrate(maze_weights,maze,cache)
                elapsed=time.perf_counter()-t
                print(f'Maze {i}: cache={cache}, {steps} steps, {elapsed:.3f} s, target match={answer==target}',flush=True)
                assert answer==target
                cases.append((state,steps,answer))
            assert np.array_equal(cases[0][0],cases[1][0]) and cases[0][1:]==cases[1][1:]
            print('  Same final state, step count and output.',flush=True)

