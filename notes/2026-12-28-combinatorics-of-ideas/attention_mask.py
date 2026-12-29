"""Print a sufficient set of zeros for constant attention over maze iterations.
True entries in protected_zeros(W) must stay zero. This does not preserve
the initial attention pattern across models, nor does it guarantee accuracy.
"""
from fixed_attention import load, folder, inspect, np, json

def protected_zeros(W):
    fixed=W['L0.Wq'].any(1) | W['L0.Wk'].any(1)
    keep = {k:np.zeros_like(v,dtype=bool) for k,v in W.items()}
    for k in ('L0.Wo','L0.W2'):
        keep[k][:,fixed]=True
    keep['L0.b2'][fixed]=True
    for k in ('L0.Wq','L0.Wk'):
        keep[k][~fixed,:]=True
    assert not any(W[k][keep[k]].any() for k in W)
    return keep

if __name__=='__main__':
    W=load(folder/'maze.npz')
    keep=protected_zeros(W)
    cfg=json.loads((folder/'maze.json').read_text())
    count=0
    for k,v in W.items():
        active=v[:30] if k in ('emb.row','emb.col') else v
        count+=active.size-np.count_nonzero(active)
        if keep[k].any(): print(k,int(keep[k].sum()))
    # Check the dependency calculation with EVERY unprotected entry nonzero.
    pattern={k:(~keep[k]).astype(float) for k in W}
    writes,reads=inspect(pattern,cfg)
    assert all(not np.any(writes & r) for r in reads)
    print('State indices that remain fixed:',np.flatnonzero(~writes))
    n=sum(int(v.sum()) for v in keep.values())
    print('Active zeros (30x30):',count,'kept:',n,'other zeros:',count-n)
    # Demonstrate a case where this structural guarantee disappears.
    pattern['L0.b2'][0]=1
    writes,reads=inspect(pattern,cfg)
    print('Heads still certified after allowing writes to column 0:',sum(not np.any(writes & r) for r in reads))

