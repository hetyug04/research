from pathlib import Path
import json,hashlib,numpy as np
p=Path(__file__).resolve().parent
r=json.loads((p/'results.json').read_text()); manifest=json.loads((p/'manifest.json').read_text())
assert len(r)==120
assert len({(x['t'],x['seed'],x['group']) for x in r})==120
assert all(np.isfinite(x[key]) for x in r for key in ('train','val','test','seconds'))
assert all(x['assignments']=={3:35328,5:56320}[x['t']] for x in r)
assert hashlib.sha256((p/'selection.json').read_bytes()).hexdigest()==manifest['files']['selection.json']
assert hashlib.sha256((p/'experiment.py').read_bytes()).hexdigest()==manifest['files']['experiment.py']
l=np.load(p/'test_point_losses.npz'); assert len(l.files)==120
for x in r:
    v=l[f"{x['t']}_{x['seed']}_{x['group']}"]
    assert v.shape==(1500,) and abs(v.mean()-x['test'])<1e-12
assert len(list(p.glob('centers_T*.npz')))==120
(p/'integrity-check.json').write_text(json.dumps({'passed':True,'runs':120,'unchanged_selection_and_code':True,'paired_budget_verified':True,'per_document_objectives_match':True},indent=2))
e=p/'evidence.md'; e.write_text(e.read_text(encoding='utf-8-sig').replace('status: partial','status: worked'),encoding='utf-8')
print('PASS: all 120 runs, fixed budgets, frozen selection/code, saved centroids, and point-level losses consistent.')
