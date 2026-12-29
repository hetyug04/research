"""CPU reconstruction of Algorithm 1 and Appendix C. Run in the data folder."""
import numpy as np
import scipy.sparse as sp
from time import perf_counter
from pathlib import Path
import csv, json

K = 256
T = 5
SEEDS = range(10)
MIX = (.125,.25,.375,.50,.625,.75,.875)
PRIOR = (4,8,16,32,64,128,256)
def smooth(x):
    return .9*x.toarray()+.1/x.shape[1]

def score(x,c):
    logc=np.log(c)
    return .9*(x@np.ascontiguousarray(logc.T)) + .1*logc.mean(1)

def evaluate(x,c):
    assert c.min()>0 and np.allclose(c.sum(1),1,rtol=1e-10)
    z=score(x,c)
    hits=np.bincount(z.argmax(1),minlength=K)
    return float(entropy[id(x)]-z.max(1).mean()), int((hits>0).sum())

def stats(x,labels):
    counts=np.bincount(labels,minlength=K)
    group=sp.csr_matrix((np.full(x.shape[0],.9),(labels,np.arange(x.shape[0]))),shape=(K,x.shape[0]))
    total=(group@x).toarray()
    total+=counts[:,None]*(.1/x.shape[1])
    return counts,total

def split_dead(c,n,s,dead,rng):
    # Sequential size-biased draws from surviving (including already split) clusters.
    w=n.copy()
    w[dead]=0
    for j in dead:
        p=np.cumsum(w)
        donor=p.searchsorted(rng.random()*p[-1],side='right')
        r=c[donor].copy()
        c[j]=r*(1+delta)
        c[donor]=r*(1-delta)
        for i in (j,donor):
            c[i]/=c[i].sum()
            n[i]=w[i]=w[donor]*.5 if i==j else w[j]
            s[i]=c[i]*n[i]

def train(init,seed,mode='ema',batch=1024,revive=True,epochs=T):
    c=init.copy()
    n=np.full(K,1e-10)
    s=c*n[:,None]
    last_n=np.zeros_like(n)
    last_s=np.zeros_like(s)
    rng=np.random.default_rng(seed+1000)
    donors=np.random.default_rng(seed+2000)
    if mode=='lloyd':
        for _ in range(25):
            counts,s=stats(train_x,score(train_x,c).argmax(1))
            n=counts.astype(float)
            c=s/np.maximum(n[:,None],1)
            split_dead(c,n,s,np.flatnonzero(n==0),donors)
        return c
    bpe=N//batch
    peak=np.clip(1.1171*K**(-.5596)*batch**.9644*N**(-.4310)*epochs**(-.1379),1e-4,1.)
    for epoch in range(epochs):
        order=rng.permutation(N)[:bpe*batch].reshape(bpe,batch)
        for step,indices in enumerate(order):
            t=epoch*bpe+step
            x=train_x[indices]
            count,total=stats(x,score(x,c).argmax(1))
            if mode=='ema':
                alpha=peak*(.55+.45*np.cos(np.pi*t/(epochs*bpe)))
                n*=1-alpha
                s*=1-alpha
                n+=alpha*count
                s+=alpha*total
                if epoch==epochs-1:
                    last_n+=count
                    last_s+=total
            else:
                n+=count
                s+=total
            c=s/n[:,None]
            if revive and (t+1)%5==0:
                # Sculley rate n/(t+1) relative to mean is the same as n relative to mean.
                dead=np.flatnonzero(n<.1*n.mean())
                split_dead(c,n,s,dead,donors)
                last_n[dead]=0
                last_s[dead]=0
    if mode!='ema':
        return c
    final=c.copy()
    ok=last_n>0
    final[ok]=last_s[ok]/last_n[ok,None]
    return final,c,last_n

def variants(init,seed):
    c,raw,n=train(init,seed)
    yield 'base','e5',c
    yield 'base','raw5',raw
    yield 'base','uniform50',.5*c+.5/c.shape[1]
    yield 'base','global',np.broadcast_to(bg,c.shape)
    for f in MIX:
        yield 'mix',str(f),(1-f)*c+f*bg
    for m in PRIOR:
        yield 'prior',str(m),(n[:,None]*c+m*bg)/(n[:,None]+m)
    yield 'base','e3',train(init,seed,batch=512,epochs=3)[0]
    for b in (256,1024,4096):
        for r in (False,True):
            yield 'sculley',f's{b}r{int(r)}',train(init,seed,'sculley',b,r)
    yield 'base','lloyd25',train(init,seed,'lloyd')

def write(filename,rows):
    with open(filename,'w',newline='') as file:
        w=csv.DictWriter(file,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
