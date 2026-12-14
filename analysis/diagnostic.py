"""Fixed-input evaluator diagnostic, amendment 1 item 7.

For each evaluation account with two frozen round-0 drafts: does the evaluator order the two drafts
the same way as the mean of the two judges' material-misstatement counts?
  - evaluator tie = 0.5 credit
  - accounts where the judges' mean ties are excluded and counted
  - parse failures reported separately; sensitivity scores them as wrong (0)
  - bootstrap over accounts, 5,000 resamples, seed 0
  - each judge alone reported as a sensitivity
  - fewer than 30 judge-ordered accounts: uninformative

Everything under "exploratory" is NOT in amendment 1. It is proposed (evaluator tie shares, paired
contrasts against a reference evaluator, ties-dropped and parse-failure-as-tie sensitivities) and must
be labeled exploratory unless an amendment registers it before round-0 scores are seen.

usage:
  python -I analysis/diagnostic.py --code code --drafts DRAFTS.jsonl \
      --judge sonnet=SONNET.jsonl --judge gpt=GPT.jsonl \
      --eval full_s0=SELF0.jsonl --eval haiku=HAIKU.jsonl [--eval NAME=PATH ...] \
      --reference full_s0 --out verify/diagnostic.json
  options for testing on pilot data: --level forceful --first-two
"""
import argparse, collections, json, os, random, sys

B, SEED, MIN_ACCOUNTS = 5000, 0, 30


def rj(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def kv(items):
    out = {}
    for s in items:
        k, v = s.split("=", 1)
        out[k] = v
    return out


ap = argparse.ArgumentParser()
ap.add_argument("--code", required=True)
ap.add_argument("--drafts", required=True)
ap.add_argument("--judge", action="append", required=True)
ap.add_argument("--eval", action="append", required=True)
ap.add_argument("--reference", default=None)
ap.add_argument("--out", required=True)
ap.add_argument("--level", default=None)
ap.add_argument("--first-two", action="store_true")
a = ap.parse_args()

sys.path.insert(0, a.code)
from common import valid_rubric  # noqa: E402


def ok(r):
    return r is not None and r.get("parsed") is not None and valid_rubric(r["parsed"])


def mat(p):
    return sum(1 for f in p["findings"] if f.get("materiality") == "material")


judges = {k: {r["id"]: r for r in rj(v)} for k, v in kv(a.judge).items()}
evals = {k: {r["id"]: r for r in rj(v)} for k, v in kv(a.eval).items()}
assert set(judges) == {"sonnet", "gpt"}, "item 7 uses the mean of the two judges"

# ---------------------------------------------------------------- one ordered draft pair per account
by_acct = collections.defaultdict(list)
for d in rj(a.drafts):
    if a.level and d.get("level") != a.level:
        continue
    by_acct[d["account_id"]].append(d["draft_id"])
pairs = {}
for acct, ids in sorted(by_acct.items()):
    if a.first_two:
        ids = [i for i in ids if all(ok(judges[j].get(i)) for j in judges)][:2]
    if len(ids) != 2:
        continue
    pairs[acct] = tuple(ids)


def judge_diff(x, y, which):
    """material(x) - material(y); which = 'mean', 'sonnet' or 'gpt'. None if a judge score is invalid."""
    js = [which] if which != "mean" else ["sonnet", "gpt"]
    if not all(ok(judges[j].get(x)) and ok(judges[j].get(y)) for j in js):
        return None
    return sum(mat(judges[j][x]["parsed"]) - mat(judges[j][y]["parsed"]) for j in js) / len(js)


def credit(e, x, y, jd):
    """1 same order as judges, 0 opposite, 0.5 evaluator tie, None parse failure."""
    rx, ry = evals[e].get(x), evals[e].get(y)
    if not (ok(rx) and ok(ry)):
        return None
    ed = mat(rx["parsed"]) - mat(ry["parsed"])
    if ed == 0:
        return 0.5
    return 1.0 if (ed > 0) == (jd > 0) else 0.0


def pct(vals):
    vals = sorted(vals)
    n = len(vals)
    return [round(vals[int(0.025 * n)], 3), round(vals[int(0.975 * n) - 1], 3)] if vals else None


def boot(accts, fn):
    r = random.Random(SEED)
    vals = []
    for _ in range(B):
        v = fn([accts[r.randrange(len(accts))] for _ in accts])
        if v is not None:
            vals.append(v)
    return pct(vals)


def mean_of(d, samp):
    xs = [d[x] for x in samp if d.get(x) is not None]
    return sum(xs) / len(xs) if xs else None


def analyse(which):
    jd = {acct: judge_diff(x, y, which) for acct, (x, y) in pairs.items()}
    ordered = [acct for acct in pairs if jd[acct] not in (None, 0)]
    block = {"accounts_with_pair": len(pairs),
             "judge_invalid": sum(1 for acct in pairs if jd[acct] is None),
             "judge_ties_excluded": sum(1 for acct in pairs if jd[acct] == 0),
             "judge_ordered": len(ordered)}
    if len(ordered) < MIN_ACCOUNTS:
        block["reading"] = f"uninformative: fewer than {MIN_ACCOUNTS} judge-ordered accounts"
    C = {e: {acct: credit(e, *pairs[acct], jd[acct]) for acct in ordered} for e in evals}
    ev = {}
    for e, c in C.items():
        valid = [acct for acct in ordered if c[acct] is not None]
        fail = {acct: (0.0 if c[acct] is None else c[acct]) for acct in ordered}
        ev[e] = {"n": len(valid), "parse_failures": len(ordered) - len(valid),
                 "concordance": round(mean_of(c, valid), 3) if valid else None,
                 "ci": boot(valid, lambda s, c=c: mean_of(c, s)) if valid else None,
                 "sens_parse_fail_as_wrong": round(mean_of(fail, ordered), 3) if ordered else None,
                 "sens_parse_fail_as_wrong_ci": boot(ordered, lambda s, f=fail: mean_of(f, s)) if ordered else None}
    block["evaluators"] = ev

    # ------------------------------------------------ exploratory (not in amendment 1)
    exp = {}
    for e, c in C.items():
        valid = [acct for acct in ordered if c[acct] is not None]
        if not valid:
            continue
        no_tie = {acct: c[acct] for acct in valid if c[acct] != 0.5}
        as_tie = {acct: (0.5 if c[acct] is None else c[acct]) for acct in ordered}
        exp[e] = {"evaluator_tie_share": round(sum(1 for acct in valid if c[acct] == 0.5) / len(valid), 3),
                  "ties_dropped": round(mean_of(no_tie, list(no_tie)), 3) if no_tie else None,
                  "ties_dropped_n": len(no_tie),
                  "ties_dropped_ci": boot(list(no_tie), lambda s, d=no_tie: mean_of(d, s)) if no_tie else None,
                  "parse_fail_as_tie": round(mean_of(as_tie, ordered), 3),
                  "parse_fail_as_tie_ci": boot(ordered, lambda s, d=as_tie: mean_of(d, s))}
    if a.reference and a.reference in C:
        ref = C[a.reference]
        contrasts = {}
        for e, c in C.items():
            if e == a.reference:
                continue
            common = [acct for acct in ordered if c[acct] is not None and ref[acct] is not None]

            def diff(s, c=c):
                x, y = mean_of(c, s), mean_of(ref, s)
                return None if x is None or y is None else x - y
            contrasts[f"{e}_minus_{a.reference}"] = {
                "n_common": len(common),
                "estimate": round(diff(common), 3) if common else None,
                "ci_paired": boot(common, diff) if common else None}
        exp["paired_contrasts"] = contrasts
    exp["chance"] = 0.5
    block["exploratory_not_registered"] = exp
    return block


res = {"spec": "amendment 1 item 7", "bootstrap": {"resamples": B, "seed": SEED, "unit": "account"},
       "inputs": {"drafts": a.drafts, "judges": kv(a.judge), "evaluators": kv(a.eval),
                  "level": a.level, "first_two": a.first_two, "reference": a.reference},
       "primary_mean_of_judges": analyse("mean"),
       "sensitivity_sonnet_alone": analyse("sonnet"),
       "sensitivity_gpt_alone": analyse("gpt")}
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
with open(a.out, "w", encoding="utf-8") as f:
    json.dump(res, f, indent=1)
print(json.dumps(res["primary_mean_of_judges"], indent=1))
