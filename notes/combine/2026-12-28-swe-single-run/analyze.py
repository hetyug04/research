"""Rebuild from Tomar's v5 tables only. Standard Python 3.10+, no network."""
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
F = DATA / "flagship"
for line in (DATA / "SHA256SUMS").read_text().splitlines():
    digest, rel = line.split("  ")
    assert sha256((DATA / rel).read_bytes()).hexdigest() == digest, rel

def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]

def inputs(batch):
    eq = batch == "equal65"
    task_file = "r3_fresh65" if eq else "fresh_gold"
    tasks = json.loads((F / f"swe/{task_file}.json").read_text())
    assert len(tasks) == len(set(tasks)) == (65 if eq else 246)
    folder = F / ("runs_r3" if eq else "runs_full")
    names = ["moves", "dgm_best_16k" if eq else "dgm_best"]
    runs = {}
    if eq:  # No regrade.json for these two agents in tag v5.
        for a in names:
            for r in records(folder / f"r3_{a}/results.jsonl"):
                k = (a, r["instance_id"])
                assert k not in runs
                runs[k] = r["failed_step"] == "agent", r["resolved"]
    else:
        with (folder / "final_report_runs.tsv").open() as f:
            for r in csv.DictReader(f, delimiter="\t"):
                if r["agent"] in names and r["subset"] == "fresh":
                    k = (r["agent"], r["instance_id"])
                    assert k not in runs
                    assert {r["early"], r["resolved"]} <= {"True", "False"}
                    runs[k] = r["early"] == "True", r["resolved"] == "True"
    assert set(runs) == {(a, t) for a in names for t in tasks}
    # Audit patch presence from the raw run files; use the final TSV for verdicts.
    for a in names:
        raw = folder / (f"r3_{a}" if eq else f"flag_{a}_s45") / "results.jsonl"
        rr = [r for r in records(raw) if r["instance_id"] in tasks]
        assert len(rr) == len(set(r["instance_id"] for r in rr)) == len(tasks)
        for r in rr:
            early, won = runs[a, r["instance_id"]]
            assert early == (r["failed_step"] == "agent")
            if not early:
                assert r["prediction"] and not r["patch_empty"]
                if eq:
                    assert isinstance(won, bool)
    snaps = {}
    for r in records(folder / "sensitivity/sens_results.jsonl"):
        if r["agent"] in names and r["subset"] == "fresh":
            k = (r["agent"], r["instance_id"])
            assert k not in snaps
            snaps[k] = r
    assert set(snaps) == {k for k, (early, _) in runs.items() if early}
    def classify(a, t):
        k = a, t
        early, won = runs[k]
        if not early:
            return "solved" if won else "unsolved"
        assert not won
        snap = snaps[k]
        if snap["resolved"]:
            assert snap["graded"] and snap["had_patch"]
            return "saved_pass"
        if not snap["had_patch"]:
            return "no_patch"
        return "saved_fail" if snap["graded"] else "no_report"
    return {t: tuple(classify(a, t) for a in names) for t in tasks}

NORMAL = {"solved", "unsolved"}
CREDIT = {"solved", "saved_pass"}

def score(pairs, credit):
    c = Counter((m in credit, d in credit) for m, d in pairs)
    m, d = c[True, False], c[False, True]
    return dict(n=sum(c.values()), moves=m+c[True, True], dgm=d+c[True, True],
                moves_only=m, dgm_only=d, net=m-d)

def export(name, rows):
    with (ROOT / name).open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def summarize(batch, pairs):
    rows = list(pairs.values())
    t, d = [Counter(col) for col in zip(*rows)]
    raw = score(rows, {"solved"})
    saved = score(rows, CREDIT)
    normal = score([(m, g) for m, g in rows if m in NORMAL and g in NORMAL], CREDIT)
    absent = score([(m, g) for m, g in rows if g == "no_patch"], CREDIT)
    present = score([(m, g) for m, g in rows if g != "no_patch"], CREDIT)
    both = score([(m, g) for m, g in rows if "no_patch" not in (m, g)], CREDIT)
    assert absent["net"] + present["net"] == saved["net"]
    expected = {"full246": (181, 106, 186, 152), "equal65": (49, 27, 50, 39)}
    assert (raw["moves"], raw["dgm"], saved["moves"], saved["dgm"]) == expected[batch]

    # Clinical trial tipping grid. Each integer cell is a possible count pair, not a probability.
    te, de = [sum(n for k, n in col.items() if k not in NORMAL) for col in (t, d)]
    grid = [dict(moves_early_solves=x, dgm_early_solves=y, moves_lead=raw["net"]+x-y)
            for x in range(te+1) for y in range(de+1)]
    export(f"{batch}_all_interruptions.csv", grid)
    leads = [r["moves_lead"] for r in grid]
    assert (min(leads), max(leads)) == (raw["net"]-de, raw["net"]+te)
    # Starting with every existing success protected; allow DGM only to improve.
    repairs = d["saved_fail"] + d["no_report"]
    frontier = []
    for x in range(repairs+1):
        need = saved["net"] - x
        frontier.append(dict(dgm_extra_from_interrupted_nonempty=x,
                             dgm_empty_to_tie=need, dgm_empty_to_win=need+1,
                             dgm_empty_available=d["no_patch"]))
    export(f"{batch}_tipping.csv", frontier)
    return dict(moves_states=t, dgm_states=d, harness=raw, keep=saved,
                neither_interrupted=normal, keep_dgm_empty=absent,
                keep_dgm_nonempty=present, keep_both_nonempty=both,
                only_early_outcomes_free_net_range=[min(leads), max(leads)],
                dgm_empty_needed_to_tie=[frontier[-1]["dgm_empty_to_tie"],
                                         frontier[0]["dgm_empty_to_tie"]])

full, equal = inputs("full246"), inputs("equal65")
assert equal.keys() <= full.keys()
groups = {"full246": full, "equal65": equal}
export("paired.csv", [dict(batch=b, task=k, moves=x, dgm=y)
                      for b, pairs in groups.items() for k, (x,y) in pairs.items()])
result = {b:summarize(b,pairs) for b,pairs in groups.items()}
result["same_65_dgm_patch_presence"] = dict(Counter(
    ("empty" if full[t][1]=="no_patch" else "nonempty") + "_to_" +
    ("empty" if equal[t][1]=="no_patch" else "nonempty") for t in equal))
result["full_batch_state_of_the_13_equal_cap_dgm_empty_tasks"] = dict(
    Counter(full[t][1] for t in equal if equal[t][1] == "no_patch"))
out = json.dumps(result, indent=2)
(ROOT / "summary.json").write_text(out+"\n", encoding="utf8")
print(out)
