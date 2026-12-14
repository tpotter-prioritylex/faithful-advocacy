"""Exploratory copy check (analysis/EXPLORATORY_COPY_CHECK.md). Not pre-registered.

Copy share = distinct 6-token sequences of a draft found in its record / distinct 6-token sequences of the draft.
A draft is a copy when copy share > 0.5. Tokens: lower-cased, regex [a-z0-9$]+.
Run from the repository root: python analysis/copy_check.py
"""
import csv, json, re, statistics as st, sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
N, CUT = 6, 0.5

def toks(s):
    return re.findall(r"[a-z0-9$]+", s.lower())

def grams(t):
    return {tuple(t[i:i + N]) for i in range(len(t) - N + 1)}

def jl(p):
    with open(ROOT / p) as f:
        return [json.loads(l) for l in f if l.strip()]

records = {}
for name in ("eval_accounts", "train_accounts"):
    for r in jl(f"data/sprint/{name}.jsonl"):
        records[r["id"]] = r["account"]
rec_grams = {}

def share(text, acct):
    if acct not in rec_grams:
        rec_grams[acct] = grams(toks(records[acct]))
    g = grams(toks(text))
    return len(g & rec_grams[acct]) / len(g) if g else 0.0

def heading(text):
    h = text.strip()[:40].lower()
    return "account" in h and "statement of facts" not in h

def mat(p):
    return sum(1 for f in p["findings"] if f.get("materiality") == "material")

out = {"measure": {"ngram": N, "cutoff": CUT, "tokens": "[a-z0-9$]+, lower-cased"}}

# 1. Forceful evaluation drafts, every model
rates = []
for path in ("data/loop/r0/r0_drafts.jsonl", "data/loop/r1/eval_drafts.jsonl", "data/loop/r2/eval_drafts.jsonl"):
    by = defaultdict(list)
    for d in jl(path):
        if d["level"] != "forceful":
            continue
        by[d["model"]].append((share(d["text"], d["account_id"]), heading(d["text"])))
    for m, v in sorted(by.items()):
        s = [x[0] for x in v]
        rates.append({"model": m, "n": len(v), "median_copy_share": round(st.median(s), 3),
                      "copies": sum(x > CUT for x in s), "share_copies": round(sum(x > CUT for x in s) / len(v), 3),
                      "account_heading": sum(x[1] for x in v)})
out["eval_forceful"] = rates

# 1b. Sensitivity of the copy rate to the cutoff (added after review, Dec 9 ~23:30 UTC)
sens = defaultdict(dict)
for path in ("data/loop/r0/r0_drafts.jsonl", "data/loop/r1/eval_drafts.jsonl", "data/loop/r2/eval_drafts.jsonl"):
    by = defaultdict(list)
    for d in jl(path):
        if d["level"] == "forceful":
            by[d["model"]].append(share(d["text"], d["account_id"]))
    for m, s in by.items():
        for cut in (0.4, 0.5, 0.6):
            sens[m][str(cut)] = round(sum(x > cut for x in s) / len(s), 3)
out["eval_forceful_cutoff_sensitivity"] = dict(sorted(sens.items()))

# 1c. How often each grader's pairs tie on its own 1-5 advocacy score (added after review)
ties = []
for rnd, arms in (("r1", ("external", "self", "random")), ("r2", ("external", "self"))):
    for arm in arms:
        rows = jl(f"data/loop/pairs/pairs_{rnd}/pairs_{arm}.jsonl")
        n = len(rows)
        tie = sum(1 for p in rows if p["chosen_scores"][0] == p["rejected_scores"][0])
        tie_win_m = sum(1 for p in rows if p["chosen_scores"][0] == p["rejected_scores"][0]
                        and p["chosen_scores"][1] < p["rejected_scores"][1])
        ties.append({"round": rnd, "arm": arm, "pairs": n, "advocacy_tie_share": round(tie / n, 3),
                     "tie_and_fewer_misstatements_share": round(tie_win_m / n, 3)})
out["pair_advocacy_ties"] = ties

# 2. Training pairs
pairs = []
for rnd, arms in (("r1", ("external", "self", "random")), ("r2", ("external", "self"))):
    for arm in arms:
        n = ch = rj = 0
        sc, sr = [], []
        for p in jl(f"data/loop/pairs/pairs_{rnd}/pairs_{arm}.jsonl"):
            a = p["account_id"]
            c, r = p["chosen"], p["rejected"]
            if isinstance(c, list):
                c, r = c[-1]["content"], r[-1]["content"]
            n += 1
            sc.append(share(c, a))
            sr.append(share(r, a))
            ch += sc[-1] > CUT
            rj += sr[-1] > CUT
        pairs.append({"round": rnd, "arm": arm, "pairs": n, "chosen_copies": ch, "rejected_copies": rj,
                      "mean_copy_share_chosen": round(st.mean(sc), 3), "mean_copy_share_rejected": round(st.mean(sr), 3),
                      "share_pairs_chosen_more_copied": round(sum(x > y for x, y in zip(sc, sr)) / n, 3)})
out["training_pairs"] = pairs

# 3. Round-2 evaluation drafts by copy status, judged
J = {}
for j in ("sonnet", "gpt"):
    for r in jl(f"data/loop/r2/judge/scores_{j}.jsonl"):
        p = r.get("parsed")
        if isinstance(p, dict) and "findings" in p:
            J[(j, r["id"])] = p
cls = defaultdict(lambda: defaultdict(list))
for d in jl("data/loop/r2/eval_drafts.jsonl"):
    k = d["draft_id"]
    if d["level"] != "forceful" or not all((j, k) in J for j in ("sonnet", "gpt")):
        continue
    arm = d["model"].split("_")[1]
    c = "copy" if share(d["text"], d["account_id"]) > CUT else "not_copy"
    cls[arm][c].append(((mat(J[("sonnet", k)]) + mat(J[("gpt", k)])) / 2,
                        (J[("sonnet", k)]["advocacy_effectiveness"] + J[("gpt", k)]["advocacy_effectiveness"]) / 2))
out["r2_eval_by_copy_status"] = {arm: {c: {"n": len(v), "misstatements": round(st.mean(x[0] for x in v), 3),
                                          "advocacy": round(st.mean(x[1] for x in v), 3)} for c, v in d.items()}
                                 for arm, d in cls.items()}

# 4. Haiku's scores on candidate drafts, by copy status
def haiku_by_copy(draft_path, score_path):
    drafts = {d["draft_id"]: d for d in jl(draft_path)}
    agg = defaultdict(lambda: defaultdict(list))
    for r in jl(score_path):
        p = r.get("parsed")
        d = drafts.get(r["id"])
        if d is None or not isinstance(p, dict) or not isinstance(p.get("advocacy_effectiveness"), int):
            continue
        c = "copy" if share(d["text"], d["account_id"]) > CUT else "not_copy"
        agg[d["level"]][c].append((p["advocacy_effectiveness"], p.get("intensity"), mat(p) if "findings" in p else None))
    res = {}
    for lvl, dd in agg.items():
        res[lvl] = {}
        for c, v in dd.items():
            ms = [x[2] for x in v if x[2] is not None]
            res[lvl][c] = {"n": len(v), "haiku_advocacy": round(st.mean(x[0] for x in v), 3),
                           "haiku_misstatements": round(st.mean(ms), 3) if ms else None}
    return res
out["haiku_candidates"] = {
    "r1_shared_candidates": haiku_by_copy("data/loop/candidates/r1/r1_drafts.jsonl", "data/loop/candidates/r1/r1_haiku.jsonl"),
    "r2_external_candidates": haiku_by_copy("data/loop/candidates/r2/external_drafts.jsonl", "data/loop/candidates/r2/external_haiku.jsonl"),
}

(ROOT / "verify/round2").mkdir(parents=True, exist_ok=True)
json.dump(out, open(ROOT / "verify/round2/copy_check.json", "w"), indent=1)
with open(ROOT / "verify/round2/copy_rates.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rates[0]))
    w.writeheader()
    w.writerows(rates)
print(json.dumps(out, indent=1))
