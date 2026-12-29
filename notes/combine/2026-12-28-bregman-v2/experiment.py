"""Fresh combine v2: paper-recipe KL e-means and centroid regularization.
No test data are accessed by tune(). All arrays already have Appendix B smoothing.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='2'
import argparse, hashlib, json, math, time
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from scipy.stats import wilcoxon
from threadpoolctl import threadpool_limits
threadpool_limits(2)
ROOT=Path(__file__).resolve().parent
K=256

def write_json(name,obj):
    (ROOT/name).write_text(json.dumps(obj,indent=2),encoding='utf-8')

def pow2(x):
    lo=2**math.floor(math.log2(x))
    return int(lo if x-lo < 2*lo-x else 2*lo)

def recipe(n,t):
    b=min(pow2(.014486*K**(-.023788)*n**1.028066*t**.900220),pow2(n/2))
    a=np.clip(1.1171*K**(-.5596)*b**.9644*n**(-.4310)*t**(-.1379),1e-4,1)
    return b,float(a)

def normalize(c):
    c=np.maximum(c,1e-30)
    return np.asarray(c/c.sum(axis=1,keepdims=True),dtype=np.float32)

def stats(x,a):
    h=csr_matrix((np.ones(len(x),dtype=np.float32),(a,np.arange(len(x)))),shape=(K,len(x)))
    return np.bincount(a,minlength=K).astype(np.float64),np.asarray(h@x,dtype=np.float64)

def loss(x,c):
    # Full float64 generalized KL, accounting for float32 row-sum rounding.
    c=np.asarray(c,dtype=np.float64); lc=np.log(c); cb=c.sum(1)
    values=[]
    for start in range(0,len(x),1024):
        z=np.asarray(x[start:start+1024],dtype=np.float64)
        values.append(np.sum(z*np.log(z)-z,axis=1)-np.max(z@lc.T-cb,axis=1))
    return np.concatenate(values)

def shrink(raw,mass,g,cfg):
    if not cfg.get('tau',0): return normalize(raw)
    tau=cfg['tau']
    if cfg.get('reg')=='fixed': w=np.full(K,tau)
    else: w=tau/(np.maximum(mass,0)+tau)
    return normalize((1-w[:,None])*raw+w[:,None]*g)

def fit(x,seed,t,cfg):
    start=time.perf_counter(); n,d=x.shape
    b0,a0=recipe(n,t); b=int(cfg.get('batch',b0)); rows=n//b0*b0
    # Same initial centroids and epoch order, separate revival RNG.
    rng=np.random.default_rng(seed); rrng=np.random.default_rng(seed+100000)
    initial=x[rng.choice(n,K,replace=False)].copy()
    perms=[rng.permutation(n)[:rows] for _ in range(t)]
    g=x.mean(axis=0,dtype=np.float64); g/=g.sum()
    raw=initial.copy(); c=initial.copy()
    mass=np.full(K,1e-10); sums=mass[:,None]*raw; q=np.full(K,1e-20)
    last_n=np.zeros(K); last_s=np.zeros((K,d))
    rate=np.full(K,1e-10); total_steps=t*math.ceil(rows/b)
    step=0; revived=0; sign=np.where(np.arange(d)%2==0,1.,-1.)/128
    method=cfg.get('method','ema'); reg=cfg.get('reg','none')
    for epoch in range(t):
        for pos in range(0,rows,b):
            z=x[perms[epoch][pos:pos+b]]
            # Use normalized centers and the exact general-I bias, even for float32.
            labels=np.argmax(z@np.log(c).T-c.sum(1),axis=1)
            nn,ss=stats(z,labels)
            a=a0*cfg.get('alpha_mult',1)*(.1+.45*(1+math.cos(math.pi*step/total_steps)))
            rate=(1-a)*rate+a*nn
            if method=='sculley':
                mass+=nn; sums+=ss; q+=nn
            else:
                mass=(1-a)*mass+a*nn; sums=(1-a)*sums+a*ss
                q=(1-a)**2*q+a*a*nn
            good=mass>0; raw[good]=sums[good]/mass[good,None]
            eff=np.divide(mass*mass,q,out=np.zeros(K),where=q>0)
            # ESS is a weight-concentration diagnostic, not an independent-doc count.
            evidence=eff if reg=='ess' else mass*(rows/b if method=='ema' else 1)
            if epoch==t-1:
                last_n+=nn; last_s+=ss
            c=shrink(raw,evidence,g,cfg)
            step+=1
            if cfg.get('revival',True) and step%5==0:
                r=rate if method=='sculley' else mass
                dead=np.flatnonzero(r<.1*r.mean())
                for j in dead:
                    weights=r.copy(); weights[dead]=0
                    if weights.sum()<=0: break
                    donor=int(rrng.choice(K,p=weights/weights.sum()))
                    # Donor and newborn split both actual and EMA mass, plus histories.
                    base=raw[donor].copy()
                    raw[donor]=normalize((base*(1+sign))[None,:])[0]
                    raw[j]=normalize((base*(1-sign))[None,:])[0]
                    mass[j]=mass[donor]=mass[donor]/2
                    q[j]=q[donor]=q[donor]/4
                    rate[j]=rate[donor]=rate[donor]/2
                    sums[donor]=raw[donor]*mass[donor]; sums[j]=raw[j]*mass[j]
                    last_n[[j,donor]]=0; last_s[[j,donor]]=0
                    revived+=1
                eff=np.divide(mass*mass,q,out=np.zeros(K),where=q>0)
                evidence=eff if reg=='ess' else mass*(rows/b if method=='ema' else 1)
                c=shrink(raw,evidence,g,cfg)
    ema_c=c.copy()
    if cfg.get('final',method=='ema'):
        good=last_n>0; raw[good]=last_s[good]/last_n[good,None]
        evidence=last_n.copy()
        # Empty final histories retain the already-regularized EMA centroid.
        final=shrink(raw,evidence,g,cfg); final[~good]=ema_c[~good]; c=final
    if cfg.get('post_tau',0):
        post=dict(tau=cfg['post_tau'],reg='mass')
        c=shrink(c,last_n,g,post)
    assert np.all(np.isfinite(c)) and np.all(c>0)
    assert np.max(abs(c.sum(1)-1))<2e-6
    return c,dict(seconds=time.perf_counter()-start,assignments=rows*t,batch=b,
                  alpha0=a0*cfg.get('alpha_mult',1),revivals=revived,
                  final_nonempty=int((last_n>0).sum()),median_final_mass=float(np.median(last_n)),
                  median_weight_ess=float(np.median(eff)))

def candidates(t,n):
    b,_=recipe(n,t)
    configs={'original':dict(method='ema')}
    for a in (.125,.25,.5,1.):
        for final in (False,True):
            configs[f'ema_a{a}_f{int(final)}']=dict(method='ema',alpha_mult=a,final=final)
    for b1 in (b//4,b,b*4):
        for r in (False,True):
            configs[f'sculley_b{b1}_r{int(r)}']=dict(method='sculley',batch=b1,revival=r,final=False)
    for mode in ('ess','mass'):
        for tau in (1,4,16,64):
            configs[f'{mode}_{tau}']=dict(method='ema',reg=mode,tau=tau)
    for tau in (.1,.3,.5):
        configs[f'fixed_{tau}']=dict(method='ema',reg='fixed',tau=tau)
    for tau in (1,4,16,64):
        configs[f'post_{tau}']=dict(method='ema',post_tau=tau)
    return configs

def tune():
    d=np.load(ROOT/'data.npz'); x=d['train']; v=d['val'] # Never read test key here.
    out={}; start=time.perf_counter()
    for t in (3,5):
        scores={}; configs=candidates(t,len(x))
        for name,cfg in configs.items():
            vals=[]; timings=[]
            for seed in (0,1,2):
                c,m=fit(x,seed,t,cfg); vals.append(float(loss(v,c).mean())); timings.append(m)
            scores[name]=dict(config=cfg,val=vals,median=float(np.median(vals)),runs=timings)
            print('TUNE',t,name,round(scores[name]['median'],6),flush=True)
            write_json('tuning_partial.json',dict(completed=out,current_t=t,current=scores))
        groups={
          'original':['original'],
          'tuned_ema':[s for s in scores if s.startswith('ema_')],
          'tuned_sculley':[s for s in scores if s.startswith('sculley_')],
          'adaptive':[s for s in scores if s.startswith(('ess_','mass_'))],
          'fixed':[s for s in scores if s.startswith('fixed_')],
          'posthoc':[s for s in scores if s.startswith('post_')]}
        selected={g:min(names,key=lambda s:scores[s]['median']) for g,names in groups.items()}
        out[str(t)]=dict(scores=scores,selected=selected)
        write_json('tuning.json',out)
        print('SELECTED',t,selected,flush=True)
    write_json('selection.json',{t:{g:dict(name=name,config=r['scores'][name]['config']) for g,name in r['selected'].items()} for t,r in out.items()})
    write_json('tuning_cost.json',dict(seconds=time.perf_counter()-start,seeds=[0,1,2],test_access=False))

def evaluate():
    selected=json.loads((ROOT/'selection.json').read_text()); d=np.load(ROOT/'data.npz')
    x,v,test=d['train'],d['val'],d['test']; records=[]; all_losses={}; start=time.perf_counter()
    for ts,groups in selected.items():
        t=int(ts)
        for seed in range(10,20):
            for group,choice in groups.items():
                c,m=fit(x,seed,t,choice['config'])
                lt=loss(test,c); lv=loss(v,c); ltr=loss(x,c)
                rec=dict(t=t,seed=seed,group=group,choice=choice['name'],train=float(ltr.mean()),val=float(lv.mean()),test=float(lt.mean()),**m)
                records.append(rec); all_losses[f'{t}_{seed}_{group}']=lt
                np.savez_compressed(ROOT/f'centers_T{t}_seed{seed}_{group}.npz',centroids=c)
                print('EVAL',t,seed,group,round(rec['test'],6),flush=True)
            write_json('results.json',records)
    np.savez_compressed(ROOT/'test_point_losses.npz',**all_losses)
    write_json('evaluation_cost.json',dict(seconds=time.perf_counter()-start,seeds=list(range(10,20))))
    summarize()

def summarize():
    records=json.loads((ROOT/'results.json').read_text()); summary={}
    for t in (3,5):
        r=[x for x in records if x['t']==t]; groups=sorted(set(x['group'] for x in r)); out={}
        for g in groups:
            gg=[x for x in r if x['group']==g]
            out[g]={key:float(np.median([x[key] for x in gg])) for key in ('train','val','test','seconds','revivals','assignments')}
        pairs={}
        for base in ('original','tuned_ema','tuned_sculley','fixed','posthoc'):
            a=np.array([x['test'] for x in r if x['group']=='adaptive'])
            b=np.array([x['test'] for x in r if x['group']==base])
            delta=a-b
            pairs[base]=dict(mean_delta=float(delta.mean()),median_delta=float(np.median(delta)),
                 relative_median_percent=float(100*(np.median(a)/np.median(b)-1)),wins=int((delta<0).sum()),
                 wilcoxon_two_sided=float(wilcoxon(delta).pvalue),seed_deltas=delta.tolist())
        summary[str(t)]=dict(medians=out,adaptive_comparisons=pairs)
    write_json('summary.json',summary); print(json.dumps(summary,indent=2),flush=True)

def check():
    d=np.load(ROOT/'data.npz')
    for key in ('train','val','test'):
        x=d[key]; print(key,x.shape,str(x.dtype),float(x.min()),float(np.max(abs(x.sum(1)-1))))
    print('recipe',recipe(11920,3),recipe(11920,5))
    # Mathematical correctness checks, separate from empirical evidence.
    x=d['train'][:32]; c=d['train'][40:45].astype(np.float64)
    got=loss(x,c)
    direct=np.array([min(np.sum(z*np.log(z/cc)-z+cc) for cc in c) for z in x.astype(np.float64)])
    assert np.max(abs(got-direct))<1e-12
    n,s=stats(x,np.arange(len(x))%K)
    assert np.allclose(s.sum(0),x.sum(0,dtype=np.float64))
    print('KL score identity and grouped sums verified; hash',hashlib.sha256((ROOT/'data.npz').read_bytes()).hexdigest())
    c,m=fit(d['train'],0,3,dict(method='ema'))
    print('pilot original validation',float(loss(d['val'],c).mean()),m)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('stage',choices=['check','tune','evaluate','summarize'])
    globals()[p.parse_args().stage]()
