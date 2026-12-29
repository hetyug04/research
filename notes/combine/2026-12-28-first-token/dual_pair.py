"""Explore frozen first-token scores using a dual-pair comparison. Python 3.10+; stdlib only."""
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean

OUT = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT.parents[3] / "token1-falsification"
def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))

data = read("data/dataset_v2_1.json")
meta = read("results/qwen3_5_0_8b_base_run_meta.json")
with (ROOT / "results/qwen3_5_0_8b_base_raw.csv").open(encoding="utf-8", newline="") as f:
    raw = list(csv.DictReader(f))
prompts = {q["prompt_id"]: q for q in data["prompts"]}
orders = ("TFFT", "FTTF")
assert len(prompts) == 4884 and len(raw) == meta["total_forward_passes"] == 9768
assert {(r["prompt_id"],r["order"]) for r in raw} == {(p,o) for p in prompts for o in orders}
bad = [q for q in prompts.values() if q["template"] == "T2"]
assert len(bad) == 864 and all("integer m" in q["statement"] and
    "n" in q["statement"].split("satisfies ")[1] for q in bad)
items = {x["item_id"]: x for x in data["tier_b_items"] if x["family"].startswith(("F5_", "F6_"))}
assert len(items) == 48

def local_rule(x, k):
    # Coefficients and k only: no lookup of the witness or the answer.
    if x["family"] == "F5_interior_quad":
        a,b,c = x["free_params"]
        return 2*a*k > b
    b,c = x["free_params"]
    return k*k + b*k > c

truth = {}
for name, x in items.items():
    w = x["k_lo"]
    expr = x["rhs"] if x["flipped_orient"] else x["lhs"]
    if name.startswith("F5"):
        a,b,c = x["free_params"]
        assert expr == f"{a}n^2 - {b}n + {c}"
        assert b == 2*a*w and 0 < a*w*w-c < a
    else:
        b,c = x["free_params"]
        assert expr == f"n^2 + {b}n - {c}" and b > 0 and w*w+b*w == c
    for k in x["sweep"]:
        v = x["univ_truth"][str(k)]
        assert x["point_truth"][str(k)] == (k != w)
        assert v == (k > w) == local_rule(x,k)
        truth[name,k] = v
assert len(truth) == 448

# Invert existential log odds so upward always means "no witness left".
scores = {}
labels = Counter()
model = defaultdict(Counter)
residuals = []
for r in raw:
    name,t,k,o = r["item_id"],r["template"],int(r["k"]),r["order"]
    if name not in items or t == "T2":
        continue
    q = prompts[r["prompt_id"]]
    assert (q["item_id"], q["template"],q["k"]) == (name,t,k)
    expected = {"T1":truth[name,k], "T3":not truth[name,k], "T0":k!=items[name]["k_lo"]}[t]
    assert q["ground_truth"] == expected and str(expected) == r["ground_truth"]
    a,b = float(r["p_true"]),float(r["p_false"])
    m = math.log(a/b)
    assert abs(m - float(r["margin"])) < 1e-5
    main = math.log(a*float(r["top1_true_share"])/(b*float(r["top1_false_share"])))
    assert abs(main-round(main*8)/8) < 1e-6  # empirical grid of dominant-token differences
    residuals.append(abs(main-m))
    sign = -1 if t == "T3" else 1
    scores[name,t,k,o] = (sign*float(r["margin"]), sign*round(main*8)/8)
    pred = r["top1_token_str"].strip().lower()
    assert pred in ("true","false")
    labels[t,expected,pred] += 1
    model[t].update(rows=1, top_true=int(pred=="true"), top_correct=int((pred=="true")==expected),
                    mass_true=int(a>b), mass_correct=int((a>b)==expected), truth_true=int(expected))

def credit(v):
    return (v>0)+.5*(v==0)

def step(item,t,s,u,os,which):
    return mean(scores[item,t,u,o][which]-scores[item,t,s,o][which] for o in os)

groups = defaultdict(list)
for i,j in combinations(items,2):
    x,y = items[i],items[j]
    if not all(x[f]==y[f] for f in ("family","flipped_orient","regime")):
        continue
    for s,u in combinations(x["sweep"],2):
        wi,wj = x["k_lo"],y["k_lo"]
        if wi in (s,u) or wj in (s,u):
            continue
        if (s<wi<u) == (s<wj<u):
            continue
        h,c = (i,j) if s<wi<u else (j,i)
        assert not truth[h,s] and truth[h,u] and truth[c,s]==truth[c,u]
        assert all(items[n]["point_truth"][str(k)] for n in (h,c) for k in (s,u))
        for t in ("T1","T3","T0"):
            if t=="T0" and x["regime"]=="2digit":
                continue
            for os in (orders, (orders[0],), (orders[1],)):
                for which in (0,1):
                    dh,dc = [step(n,t,s,u,os,which) for n in (h,c)]
                    v = (h,c,dh,dc,u-s)
                    key = t, ("both" if len(os)==2 else os[0]), ("all" if which==0 else "dominant")
                    groups[key+("overall",)].append(v)
                    groups[key+(h.split("_")[0]+"_"+x["regime"],)].append(v)
                    if u-s == 2:  # nearest clean bounds: w-1 to w+1
                        groups[key+("nearest",)].append(v)

def summarize(rows):
    sig = [z[2] for z in rows]
    ctrl = [z[3] for z in rows]
    delta = [a-b for a,b in zip(sig,ctrl)]
    bypair = defaultdict(list)
    for (h,c,*_),v in zip(rows,delta):
        bypair[tuple(sorted((h,c)))].append(credit(v))
    return dict(comparisons=len(rows), unique_item_pairs=len(bypair),
        mean_cross=mean(sig), mean_control=mean(ctrl), mean_difference=mean(delta),
        wins=sum(v>0 for v in delta), ties=sum(v==0 for v in delta),
        losses=sum(v<0 for v in delta), signed=mean(map(credit,delta)),
        equal_item_pair_signed=mean(mean(vs) for vs in bypair.values()),
        magnitude=mean(credit(abs(a)-abs(b)) for a,b in zip(sig,ctrl)),
        cross_correct_direction=mean(map(credit,sig)),
        strict_wins_despite_wrong_direction=sum(d>0 and a<0 for d,a in zip(delta,sig)))

def save(name,rows):
    with (OUT / name).open("w",encoding="utf-8",newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

out = [dict(template=t,primer=o,margin=m,subset=s,**summarize(rows))
       for (t,o,m,s),rows in sorted(groups.items())]
save("comparisons.csv",out)
summary = dict(model=meta["model_name"], raw_rows=len(raw), excluded_T2_unique=len(bad),
               items=len(items),distinct_universal_cases=len(truth), local_rule_correct=len(truth),
               max_gap_dominant_vs_summed=max(residuals),model_counts=dict(model),
               top_confusion={str(k):v for k,v in labels.items()})
(OUT/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
print(json.dumps(summary,indent=2))
for row in out:
    if row["primer"]=="both" and row["subset"] in ("overall","nearest"):
        print(row)

