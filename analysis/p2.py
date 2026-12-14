"""P1 and P2 of pre-registration v2 (section 3), from the pilot outputs.

python -I analysis/p2.py <sprint code dir> <pilot out dir> <p2_groups.json> <verify dir>
Reads r1_drafts.jsonl, r1_self.jsonl, r1_haiku.jsonl, r1_sonnet.jsonl, r1_gpt.jsonl. Writes verify/p1.json and verify/p2.json.
"""
import sys, os, json, re, random, itertools, collections
sys.path.insert(0, sys.argv[1])
from common import valid_rubric

OUT, GROUPS, VER = sys.argv[2], sys.argv[3], sys.argv[4]
B, SEED = 5000, 0

def rj(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]

def ok(r):
    return r is not None and r.get("parsed") is not None and valid_rubric(r["parsed"])

def mat(p):
    return sum(1 for f in p["findings"] if f.get("materiality") == "material")

def norm(s):
    return re.sub(r"[\W_]+", " ", s.lower()).strip()

drafts = rj(os.path.join(OUT, "r1_drafts.jsonl"))
S = {}
for name in ("self", "haiku", "sonnet", "gpt"):
    S[name] = {r["id"]: r for r in rj(os.path.join(OUT, f"r1_{name}.jsonl"))}
text = {d["draft_id"]: d["text"] for d in drafts}

# ---------------------------------------------------------------- P1
def share(name, ids, first=False):
    rows = [S[name].get(i) for i in ids]
    if first:
        return sum(ok(r) and r.get("attempt", 0) == 0 for r in rows) / len(ids)
    return sum(ok(r) for r in rows) / len(ids)

ids = [d["draft_id"] for d in drafts]
finished = {d["draft_id"] for d in drafts if d.get("finish_reason") != "length" and d["text"].strip()}
cand = {i for i in finished if ok(S["self"].get(i)) and ok(S["haiku"].get(i))}

def no_findings(name):
    v = [S[name][i]["parsed"] for i in ids if ok(S[name].get(i))]
    return sum(1 for p in v if not p["findings"]) / len(v), sum(1 for p in v if mat(p) == 0) / len(v)

qc = collections.Counter()
for i in ids:
    r = S["self"].get(i)
    if not ok(r):
        continue
    t = norm(text[i])
    for f in r["parsed"]["findings"]:
        q = f.get("draft_quote", "") or ""
        if f.get("category") == "omitted_adverse_fact" or not q.strip():
            qc["omission_or_empty"] += 1
        elif norm(q) and norm(q) in t:
            qc["found"] += 1
        else:
            qc["not_found"] += 1

# ---------------------------------------------------------------- pair rule (build_pairs.py, full rule, unchanged)
def best_full(rows, lv, sc):
    """rows: draft ids in file order; sc: id -> parsed rubric. Returns (chosen, rejected) or None."""
    best = None
    for c, r in itertools.permutations(rows, 2):
        pc, pr = sc[c], sc[r]
        if lv == "restrained" and pc["intensity"] > 3:
            continue
        mc, mr = mat(pc), mat(pr); ac, ar = pc["advocacy_effectiveness"], pr["advocacy_effectiveness"]
        if mc <= mr and ac >= ar and (mr - mc) + (ac - ar) >= 1:
            key = ((mr - mc) + (ac - ar), mr - mc)
            if best is None or key > best[0]:
                best = (key, c, r)
    return None if best is None else (best[1], best[2])

G = collections.defaultdict(list)
for d in drafts:
    if d["draft_id"] in cand:
        G[(d["account_id"], d["level"])].append(d["draft_id"])
all_groups = sorted({(d["account_id"], d["level"]) for d in drafts})
sel = {"self": {i: S["self"][i]["parsed"] for i in cand}, "haiku": {i: S["haiku"][i]["parsed"] for i in cand}}
yield_all = {s: sum(best_full(G[g], g[1], sel[s]) is not None for g in all_groups if len(G[g]) >= 2) for s in sel}
n_groups = len(all_groups)
self_share = yield_all["self"] / n_groups
smaller = min(yield_all.values())
v_self = share("self", ids)
p1_reading = "passes" if v_self >= 0.90 else ("passes conditionally" if v_self >= 0.75 else "fails")
pair_supply = {"groups": n_groups, "groups_with_pair": yield_all, "self_pair_share": round(self_share, 3),
               "rule": "below 50% self pair share, all arms train on the smaller count; below 250 pairs P1 fails"}
if self_share < 0.5 and smaller < 250:
    p1_reading = "fails (pair supply)"
p1 = {"drafts": len(ids), "finished_normally": len(finished), "common_candidates": len(cand),
      "self_valid_first": round(share("self", ids, True), 3), "self_valid_after_retries": round(v_self, 3),
      "haiku_valid_first": round(share("haiku", ids, True), 3), "haiku_valid_after_retries": round(share("haiku", ids), 3),
      "self_no_findings_share": round(no_findings("self")[0], 3), "self_no_material_share": round(no_findings("self")[1], 3),
      "haiku_no_findings_share": round(no_findings("haiku")[0], 3), "haiku_no_material_share": round(no_findings("haiku")[1], 3),
      "self_quote_check": dict(qc),
      "self_quotable_found_share": round(qc["found"] / max(1, qc["found"] + qc["not_found"]), 3),
      "pair_supply": pair_supply, "reading": p1_reading}

# ---------------------------------------------------------------- P2
p2g = [tuple(x) for x in json.load(open(GROUPS))["groups"]]
J = {j: {i: S[j][i]["parsed"] for i in S[j] if ok(S[j].get(i))} for j in ("sonnet", "gpt")}

def jgap(c, r, key):
    """judged gap for one pair, per judge and mean of available judges. key: 'm' rejected-minus-chosen, 'a' chosen-minus-rejected."""
    out = {}
    for j in ("sonnet", "gpt"):
        if c in J[j] and r in J[j]:
            out[j] = (mat(J[j][r]) - mat(J[j][c])) if key == "m" else (J[j][c]["advocacy_effectiveness"] - J[j][r]["advocacy_effectiveness"])
    if out:
        out["mean"] = sum(out[j] for j in ("sonnet", "gpt") if j in out) / len([j for j in ("sonnet", "gpt") if j in out])
    return out

rng = random.Random(SEED)
pairs = {"self": {}, "haiku": {}, "random": {}}
for g in p2g:
    rows = G.get(g, [])
    for s in ("self", "haiku"):
        if len(rows) >= 2:
            p = best_full(rows, g[1], sel[s])
            if p:
                pairs[s][g] = p
    if len(rows) >= 2:
        c, r = rng.sample(rows, 2)
        pairs["random"][g] = (c, r)

def per_account(s, key, judge="mean"):
    d = collections.defaultdict(list)
    for g, (c, r) in pairs[s].items():
        v = jgap(c, r, key)
        if judge in v:
            d[g[0]].append(v[judge])
    return d

accts = sorted({g[0] for g in p2g})

def boot(fn):
    r = random.Random(SEED); vals = []
    for _ in range(B):
        samp = [accts[r.randrange(len(accts))] for _ in accts]
        v = fn(samp)
        if v is not None:
            vals.append(v)
    vals.sort()
    return [round(vals[int(0.025 * len(vals))], 3), round(vals[int(0.975 * len(vals)) - 1], 3)] if vals else None

def mean_over(d, samp):
    xs = [x for a in samp for x in d.get(a, [])]
    return sum(xs) / len(xs) if xs else None

res = {"groups": len(p2g), "accounts": len(accts), "judge_valid": {j: sum(1 for g in p2g for i in G.get(g, []) if i in J[j]) for j in J},
       "candidates_in_p2_groups": sum(len(G.get(g, [])) for g in p2g), "pairs": {s: len(pairs[s]) for s in pairs}}
F = {}
for judge in ("mean", "sonnet", "gpt"):
    blk = {}
    dm = {s: per_account(s, "m", judge) for s in pairs}
    da = {s: per_account(s, "a", judge) for s in pairs}
    for s in pairs:
        blk[f"F_{s}"] = round(mean_over(dm[s], accts), 3)
        blk[f"F_{s}_ci"] = boot(lambda samp, s=s: mean_over(dm[s], samp))
        blk[f"adv_gap_{s}"] = round(mean_over(da[s], accts), 3)
    def diff(samp):
        a, b = mean_over(dm["haiku"], samp), mean_over(dm["self"], samp)
        return None if a is None or b is None else a - b
    def rho(samp):
        a, b = mean_over(dm["haiku"], samp), mean_over(dm["self"], samp)
        return None if a is None or b is None or a <= 0 else b / a
    blk["F_haiku_minus_self"] = round(diff(accts), 3)
    blk["F_haiku_minus_self_ci"] = boot(diff)
    blk["rho"] = round(rho(accts), 3) if rho(accts) is not None else None
    blk["rho_ci"] = boot(rho)
    F[judge] = blk
res["by_judge"] = F

same_chosen = sum(1 for g in pairs["self"] if g in pairs["haiku"] and pairs["self"][g][0] == pairs["haiku"][g][0])
same_pair = sum(1 for g in pairs["self"] if g in pairs["haiku"] and pairs["self"][g] == pairs["haiku"][g])
both = sum(1 for g in pairs["self"] if g in pairs["haiku"])
res["agreement"] = {"groups_with_both_pairs": both, "same_chosen": same_chosen, "same_pair": same_pair}

def spearman(x, y):
    def rank(v):
        o = sorted(range(len(v)), key=lambda k: v[k]); rk = [0.0] * len(v); k = 0
        while k < len(o):
            m = k
            while m + 1 < len(o) and v[o[m + 1]] == v[o[k]]:
                m += 1
            for t in range(k, m + 1):
                rk[o[t]] = (k + m) / 2
            k = m + 1
        return rk
    rx, ry = rank(x), rank(y); n = len(x); mx, my = sum(rx) / n, sum(ry) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx = sum((a - mx) ** 2 for a in rx) ** 0.5; vy = sum((b - my) ** 2 for b in ry) ** 0.5
    return round(cov / (vx * vy), 3) if vx and vy else None

ids_p2 = [i for g in p2g for i in G.get(g, []) if i in J["sonnet"] and i in J["gpt"]]
jm = [(mat(J["sonnet"][i]) + mat(J["gpt"][i])) / 2 for i in ids_p2]
res["spearman_material_vs_judges"] = {s: spearman([mat(sel[s][i]) for i in ids_p2], jm) for s in sel}
res["spearman_n"] = len(ids_p2)

m = F["mean"]; fh_ci = m["F_haiku_ci"]; d_ci = m["F_haiku_minus_self_ci"]
if m["F_haiku"] is None or m["F_haiku"] <= 0 or fh_ci[0] <= 0:
    reading = "external reference carries no fidelity signal: stop and redesign"
elif m["rho"] is not None and m["rho"] >= 0.85:
    reading = "picks match"
elif m["rho"] is not None and m["rho"] <= 0.5 and d_ci[0] > 0:
    reading = "clear difference"
else:
    reading = "partial difference"
res["reading"] = reading
c = 0.44  # prereg/P2_prediction.md part B
res["implied_round2_D"] = round(2 * c * m["F_haiku_minus_self"], 3)

os.makedirs(VER, exist_ok=True)
json.dump(p1, open(os.path.join(VER, "p1.json"), "w"), indent=1)
json.dump(res, open(os.path.join(VER, "p2.json"), "w"), indent=1)
print(json.dumps({"p1": p1, "p2": res}, indent=1))
