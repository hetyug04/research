"""Reproduce the cross-round check from the deposited projection, or pass a v5 archive root."""
from pathlib import Path
from collections import Counter
import sys, csv, json
HERE = Path(__file__).resolve().parent
def read_archive(directory):
    f = directory / 'flagship'
    ids = json.loads((f/'swe/r3_fresh65.json').read_text())
    assert len(set(ids)) == len(ids) == 65
    assert set(ids) <= set(json.loads((f/'swe/fresh_gold.json').read_text()))
    fields = {}
    for rnd,folder,prefix in [(2,'runs_full','flag_'), (3,'runs_r3','r3_')]:
        for name,arm in [('textbook','moves'),('dgm','dgm_best' if rnd==2 else 'dgm_best_16k')]:
            root=f/folder/(prefix+arm+('_s45' if rnd==2 else ''))
            tasks = {r['instance_id']:r for r in map(json.loads,(root/'results.jsonl').read_text().splitlines())}
            if rnd==3 and (root/'regrade.json').exists():
                for k,v in json.loads((root/'regrade.json').read_text()).get('regraded',{}).items():
                    if k in tasks and v.get('after') is not None: tasks[k]['resolved']=v['after']
            fields[name+str(rnd)]={k:'early' if tasks[k]['failed_step']=='agent' else ('solved' if tasks[k]['resolved'] else 'other') for k in ids}
    return [{'task':i,**{k:d[i] for k,d in fields.items()}} for i in ids]

with (HERE/'same65.csv').open(encoding='utf-8-sig') as f:
    rows=list(csv.DictReader(f))
assert len(rows)==len({x['task'] for x in rows})==65
if len(sys.argv)>1:
    replay=read_archive(Path(sys.argv[1]))
    assert sorted(replay,key=lambda x:x['task']) == sorted(rows,key=lambda x:x['task'])
    print('Agrees with supplied v5 archive.')
for agent in ('dgm','textbook'):
    x=[(r[agent+'2'],r[agent+'3']) for r in rows]
    counts=Counter(x)
    flipped=[(a,b) for a,b in x if (a=='solved')!=(b=='solved')]
    print(agent, 'solved by round:',[sum(t[i]=='solved' for t in x) for i in (0,1)])
    print('solved status changed:',len(flipped),'of which involve early ending:',sum('early' in t for t in flipped))
    for a in ('early','other','solved'):
        print(a, [counts[a,b] for b in ('early','other','solved')])

