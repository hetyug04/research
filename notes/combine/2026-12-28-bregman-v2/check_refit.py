import numpy as np
from experiment import loss,shrink
d=np.load("data.npz"); x=d['train'].astype(float);v=d['val'];g=x.mean(0)
a=[]
for i in range(10,20):
 row=[]
 for k in ['fixed','adaptive']:
  c=np.load(f'centers_T5_seed{i}_{k}.npz')['centroids'].astype(float)
  y=(x@np.log(c.T)-c.sum(1)).argmax(1)
  n=np.bincount(y,minlength=256)
  m=np.zeros_like(c);np.add.at(m,y,x); m/=n[:,None]
  row.extend([loss(v,shrink(m,n,g,dict(reg=r,tau=t))).mean() for r,t in [('fixed',.3),('mass',16)]])
 a.append(row)
a=np.array(a);print(a.mean(0));print((a[:,0]>a[:,1]).sum(),(a[:,0]>a[:,2]).sum(),(a[:,1]>a[:,3]).sum())
