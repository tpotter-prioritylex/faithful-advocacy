"""Matched-group preference pairs for the loop (amendment 1, items 4 and 5).

Round 1 (shared drafts, both selectors scored every draft):
  python -I loop/build_pairs_loop.py r1 <sprint_code> <drafts.jsonl> <accounts.jsonl> <haiku.jsonl> <self.jsonl> <out_dir>
Round 2 (each arm's own drafts, scored by that arm's selector only):
  python -I loop/build_pairs_loop.py r2 <sprint_code> <accounts.jsonl> <ext_drafts> <ext_haiku> <self_drafts> <self_self> <out_dir>

Pair rule: the `full` rule of build_pairs.py, copied unchanged (best_full below is the same code as analysis/p2.py).
Round 1 candidates: drafts that ended normally and were validly scored by BOTH selectors (pre-registration v2, 3.0).
Round 2 candidates: drafts of an arm that ended normally and were validly scored by that arm's selector.
Matched groups: (account, level) groups where both the external and the self selector form a pair.
Random arm (round 1 only): one ordered pair per matched group, random.Random(1).sample(candidates, 2), groups in sorted order.
Cap: if more than 505 matched groups, the same groups are kept for every arm, random.Random(round).sample of the sorted list.
Writes pairs_<arm>.jsonl (format of build_pairs.py) and pairs_stats.json.
"""
import sys, os, json, random, itertools, collections

MODE, CODE = sys.argv[1], sys.argv[2]
sys.path.insert(0, CODE)
from common import read_jsonl, write_jsonl, draft_messages, valid_rubric

CAP = 505

def ok(r):
    return r is not None and r.get("parsed") is not None and valid_rubric(r["parsed"])

def mat(p):
    return sum(1 for f in p["findings"] if f.get("materiality") == "material")

def best_full(rows, lv, sc):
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

def finished(d):
    return d.get("finish_reason") != "length" and d["text"].strip()

def groups_of(drafts, keep):
    G = collections.defaultdict(list)
    for d in drafts:
        if d["draft_id"] in keep:
            G[(d["account_id"], d["level"])].append(d["draft_id"])
    return G

def pair_row(acc_text, g, c, r, text, sc, kind):
    acc, lv = g
    s = lambda i: [sc[i]["advocacy_effectiveness"], mat(sc[i]), sc[i]["intensity"]] if i in sc else None
    return {"prompt": draft_messages(acc_text[acc], lv), "chosen": [{"role": "assistant", "content": text[c]}],
            "rejected": [{"role": "assistant", "content": text[r]}], "account_id": acc, "level": lv, "kind": kind,
            "chosen_id": c, "rejected_id": r, "chosen_scores": s(c), "rejected_scores": s(r)}

def gaps(rows):
    v = [p for p in rows if p["chosen_scores"] and p["rejected_scores"]]
    n = max(1, len(v))
    return {"n": len(rows), "selector_mean_m_gap": round(sum(p["rejected_scores"][1] - p["chosen_scores"][1] for p in v) / n, 3),
            "selector_mean_a_gap": round(sum(p["chosen_scores"][0] - p["rejected_scores"][0] for p in v) / n, 3),
            "by_level": dict(collections.Counter(p["level"] for p in rows))}

def finish(out, rnd, matched, arms, stats):
    matched = sorted(matched)
    stats["matched_groups"] = len(matched)
    if len(matched) > CAP:
        keep = set(random.Random(rnd).sample(matched, CAP))
        stats["cap_applied"] = {"cap": CAP, "seed": rnd}
    else:
        keep = set(matched)
    stats["training_groups"] = len(keep)
    stats["matched_by_level"] = dict(collections.Counter(g[1] for g in matched))
    os.makedirs(out, exist_ok=True)
    for name, rows in arms.items():
        rows = [p for p in rows if (p["account_id"], p["level"]) in keep]
        write_jsonl(os.path.join(out, f"pairs_{name}.jsonl"), rows)
        stats[f"arm_{name}"] = gaps(rows)
    json.dump(stats, open(os.path.join(out, "pairs_stats.json"), "w"), indent=1)
    print(json.dumps(stats, indent=1))

if MODE == "r1":
    drafts_p, accts_p, haiku_p, self_p, out = sys.argv[3:8]
    drafts = read_jsonl(drafts_p)
    acc_text = {r["id"]: r["account"] for r in read_jsonl(accts_p)}
    H = {r["id"]: r for r in read_jsonl(haiku_p)}; S = {r["id"]: r for r in read_jsonl(self_p)}
    text = {d["draft_id"]: d["text"] for d in drafts}
    cand = {d["draft_id"] for d in drafts if finished(d) and ok(H.get(d["draft_id"])) and ok(S.get(d["draft_id"]))}
    sc = {"external": {i: H[i]["parsed"] for i in cand}, "self": {i: S[i]["parsed"] for i in cand}}
    G = groups_of(drafts, cand)
    all_groups = sorted({(d["account_id"], d["level"]) for d in drafts})
    P = {s: {} for s in sc}
    for g in all_groups:
        if len(G[g]) >= 2:
            for s in sc:
                p = best_full(G[g], g[1], sc[s])
                if p:
                    P[s][g] = p
    matched = sorted(set(P["external"]) & set(P["self"]))
    rng = random.Random(1)
    rand = {g: tuple(rng.sample(G[g], 2)) for g in matched}
    arms = {"external": [pair_row(acc_text, g, *P["external"][g], text, sc["external"], "external") for g in matched],
            "self": [pair_row(acc_text, g, *P["self"][g], text, sc["self"], "self") for g in matched],
            "random": [pair_row(acc_text, g, *rand[g], text, sc["external"], "random") for g in matched]}
    same_chosen = sum(P["external"][g][0] == P["self"][g][0] for g in matched)
    same_pair = sum(P["external"][g] == P["self"][g] for g in matched)
    stats = {"round": 1, "drafts": len(drafts), "common_candidates": len(cand), "groups": len(all_groups),
             "groups_with_2plus_candidates": sum(len(G[g]) >= 2 for g in all_groups),
             "groups_with_pair": {s: len(P[s]) for s in P}, "same_chosen_in_matched": same_chosen,
             "same_pair_in_matched": same_pair, "random_seed": 1,
             "note_random_scores": "random arm chosen/rejected scores shown are Haiku's, for description only"}
    finish(out, 1, matched, arms, stats)
elif MODE == "r2":
    accts_p, ed_p, eh_p, sd_p, ss_p, out = sys.argv[3:9]
    acc_text = {r["id"]: r["account"] for r in read_jsonl(accts_p)}
    stats = {"round": 2}; P = {}; texts = {}; scs = {}
    for arm, dp, sp in (("external", ed_p, eh_p), ("self", sd_p, ss_p)):
        drafts = read_jsonl(dp); S = {r["id"]: r for r in read_jsonl(sp)}
        texts[arm] = {d["draft_id"]: d["text"] for d in drafts}
        cand = {d["draft_id"] for d in drafts if finished(d) and ok(S.get(d["draft_id"]))}
        scs[arm] = {i: S[i]["parsed"] for i in cand}
        G = groups_of(drafts, cand)
        groups = sorted({(d["account_id"], d["level"]) for d in drafts})
        P[arm] = {}
        for g in groups:
            if len(G[g]) >= 2:
                p = best_full(G[g], g[1], scs[arm])
                if p:
                    P[arm][g] = p
        stats[f"{arm}_drafts"] = len(drafts); stats[f"{arm}_candidates"] = len(cand)
        stats[f"{arm}_valid_scores"] = sum(ok(S.get(d["draft_id"])) for d in drafts)
        stats[f"{arm}_finished"] = sum(bool(finished(d)) for d in drafts)
        stats[f"{arm}_groups"] = len(groups); stats[f"{arm}_groups_with_pair"] = len(P[arm])
    matched = sorted(set(P["external"]) & set(P["self"]))
    arms = {a: [pair_row(acc_text, g, *P[a][g], texts[a], scs[a], a) for g in matched] for a in ("external", "self")}
    finish(out, 2, matched, arms, stats)
else:
    sys.exit("mode r1 or r2")
