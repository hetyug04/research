from pathlib import Path
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import CountVectorizer
import numpy as np
from sklearn import __version__
import os
os.chdir(Path(__file__).resolve().parent)
d=fetch_20newsgroups(subset="all",remove=("headers","footers","quotes"),shuffle=False,data_home="../2026-12-28-bregman/cache")
assert len(d.data)==18846
print(__version__,len(d.data),flush=True)
for pattern in (r'(?u)\b[a-zA-Z]{2,}\b',r'(?u)\b[a-zA-Z]+\b',r'(?u)\b[a-zA-Z]{3,}\b',r'[a-zA-Z]+',r'[a-zA-Z]{2,}'):
    v=CountVectorizer(max_features=2000,stop_words="english",token_pattern=pattern)
    x=v.fit_transform(d.data)
    keep=np.asarray(x.sum(axis=1)).ravel()>=10
    print(pattern,keep.sum(),flush=True)
    if keep.sum()==14920: break

assert keep.sum()==14920
xs=x[keep].astype(np.float64)
a=np.asarray(xs.multiply(1/np.asarray(xs.sum(axis=1))).toarray())
a=(.9*a+.1/2000).astype('float32')
perm=np.random.default_rng(42).permutation(len(a))
np.savez("data.npz",train=a[perm[:11920]],val=a[perm[11920:13420]],test=a[perm[13420:]])
print(a.shape,a.min(),a.max(),np.max(abs(a.sum(1)-1)))
