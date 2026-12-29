from pathlib import Path
import json, csv
from collections import Counter
root = Path(__file__).resolve().parent
data = root.parent/'data'/'flagship'
def by_task(batch,agent):
    return {v["instance_id"]: v for v in map(json.loads,(data/batch/'sensitivity'/'sens_results.jsonl').read_text().splitlines()) if v["agent"]==agent}

def kept(row, group, name):
    if row[name]!='early':return row[name]=='solved'
    return bool(group[row['task']]['resolved'])

s2=by_task('runs_full','dgm_best')
s3=by_task('runs_r3','dgm_best_16k')
t3=by_task('runs_r3','moves')
with (root/'same65.csv').open(encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
out=[]
for r in rows:
    task=r["task"]
    if r['dgm3']!='early' or s3[task]['had_patch']:continue
    prev=kept(r,s2,'dgm2')
    status='official solve' if r['dgm2']=='solved' else 'saved patch passed' if prev else 'not solved'
    out.append(dict(task=task,round3_textbook_with_salvage=kept(r,t3,'textbook3'),round2_DGM=status))
print('Among early endings without a patch for DGM, equal-cap round:')
print(len(out), Counter((d['round3_textbook_with_salvage'],d['round2_DGM']) for d in out))
with (root/'no_patch_replay.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)

