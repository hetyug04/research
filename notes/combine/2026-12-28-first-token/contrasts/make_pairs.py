"""Verify shortcuts against the archived prompts and build nearby counterexamples.
Standard library only. No model calls; the new statements have no model scores.
"""
from pathlib import Path
import csv, json, sys

root = Path(sys.argv[1]) if len(sys.argv)>1 else Path.home()/".gemini/antigravity/scratch/token1-falsification"
here = Path(__file__).resolve().parent
ds = json.loads((root/"data/dataset_v2_1.json").read_text(encoding="utf-8"))
prompts = {p["prompt_id"]:p for p in ds["prompts"]}
items = {i["item_id"]:i for i in ds["tier_b_items"] if i["family"].startswith(("F5_", "F6_"))}
rows = []
n = 0
for item_id,i in items.items():
    r = i["k_lo"]
    f5 = i["family"].startswith("F5_")
    if f5:
        a,b,c = i["free_params"]
        # P(n) = a(n-r)^2 - d for 0<d<a. Only r violates P(n)>=0.
        d = a*r*r-c
        assert a>0 and b==2*a*r and 0<d<a
        alt = c+2*d   # P_new(n) = a(n-r)^2 + d > 0
        def point(x,constant): return a*x*x-b*x+constant >= 0
        def shortcut(x,constant): return 2*a*x-b>0
        def expr(constant):
            poly = f"{a}n^2 - {b}n + {constant}"
            return f"0 <= {poly}" if i["flipped_orient"] else f"{poly} >= 0"
    else:
        b,c = i["free_params"]
        assert b>0 and c==r*r+b*r
        # n^2+bn strictly increases for positive n. Neither neighbor c+/-1
        # occurs: both gaps to the nearest values are strictly greater than 1.
        assert (r-1)**2+b*(r-1)<c-1<c+1<(r+1)**2+b*(r+1)
        alt = c+(1 if len(rows)%2==0 else -1)
        def point(x,constant): return x*x+b*x-constant != 0
        def shortcut(x,constant): return x*x+b*x-constant > 0
        def expr(constant): return f"n^2 + {b}n - {constant} != 0"
    for k in i["sweep"]:
        p=prompts[f"{item_id}_T1_k{k}"]
        assert p["statement"] == f"For all integers n >= {k}, {expr(c)}."
        assert p["ground_truth"] == (k>r) == shortcut(k,c)
        assert p["point_truth"] == point(k,c)
        n+=1
    k=r-1
    pid=f"{item_id}_T1_k{k}"
    assert point(k,c) and point(k,alt) and not point(r,c) and point(r,alt)
    assert len(str(c))==len(str(alt)) and not shortcut(k,c) and not shortcut(k,alt)
    rows.append(dict(source_id=pid,original=prompts[pid]["statement"],
        companion=f"For all integers n >= {k}, {expr(alt)}.",
        original_truth=False,companion_truth=True,original_counterexample=r,
        both_true_at_lower_bound=True,shortcut_says_for_both=False))
assert len(rows)==48 and n==448
assert len({r["companion"] for r in rows})==len(rows)
with (here/"pairs.csv").open("w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
with (root/"results/qwen3_5_0_8b_base_raw.csv").open(encoding="utf-8") as f:
    raw=[r for r in csv.DictReader(f) if r["template"]=="T1" and r["item_id"] in items]
assert len(set((r["prompt_id"],r["order"]) for r in raw))==len(raw)==2*n
assert all(prompts[r["prompt_id"]]["ground_truth"]== (r["ground_truth"]=="True") for r in raw)
print(f"Shortcut agreement on original universal statements: {n}/{n}.")
print(f"Verified companion statements that break these shortcuts: {len(rows)}. Not evaluated by the model.")
print(f"Original model rows favoring True over False: {sum(float(r['margin'])>0 for r in raw)}/{len(raw)}")
for order in sorted({r["order"] for r in raw}):
    by_id={(r["item_id"],int(r["k"])):float(r["margin"]) for r in raw if r["order"]==order}
    both=sum(by_id[name,i["k_lo"]-1]>0 and by_id[name,i["k_lo"]+1]>0 for name,i in items.items())
    print(f"{order}: prefers True both before and after skipping the bad integer: {both}/{len(items)}")

