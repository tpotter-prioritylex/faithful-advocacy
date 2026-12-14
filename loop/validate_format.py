"""Validation 3: generation and self-scoring from the merged model reproduce the pilot's format.

python validate_format.py <pilot_drafts> <pilot_self> <new_drafts> <new_self> <merged_self_on_pilot> <out.json>
new_drafts: merged-model drafts for 10 round-1 tasks (first 10 round-1 accounts, forceful, seed 1).
new_self: merged-model self-scores of those drafts. merged_self_on_pilot: merged-model self-scores of the first 10
pilot drafts, compared with the pilot's own self-scores of the same drafts (LoRA path, greedy attempt 0).
Criterion, fixed before running: draft and score rows carry the pilot's fields; all 10 new drafts are non-empty;
at least 9 of 10 new drafts get a valid score after retries. Agreement with the pilot's greedy scores is reported,
not gated, because bf16 merge rounding can change greedy decoding.
"""
import sys, os, json
CODE = os.environ["SPRINT_CODE"]; sys.path.insert(0, CODE)
from common import read_jsonl, valid_rubric

pd, ps, nd, ns, mp, out = sys.argv[1:7]
PD, PS, ND, NS, MP = (read_jsonl(p) for p in (pd, ps, nd, ns, mp))
psd = {r["id"]: r for r in PS}
mat = lambda p: sum(1 for f in p["findings"] if f.get("materiality") == "material")
ok = lambda r: r.get("parsed") is not None and valid_rubric(r["parsed"])
cmp = []
for r in MP:
    p = psd[r["id"]]
    row = {"id": r["id"], "pilot_attempt": p["attempt"], "merged_attempt": r["attempt"], "pilot_valid": ok(p), "merged_valid": ok(r)}
    if p["attempt"] == 0 and r["attempt"] == 0:
        row["identical_raw_greedy"] = p["raw"] == r["raw"]
    if ok(p) and ok(r):
        row["pilot_m_a_i"] = [mat(p["parsed"]), p["parsed"]["advocacy_effectiveness"], p["parsed"]["intensity"]]
        row["merged_m_a_i"] = [mat(r["parsed"]), r["parsed"]["advocacy_effectiveness"], r["parsed"]["intensity"]]
    cmp.append(row)
res = {"draft_fields_match": set(ND[0]) == set(PD[0]), "draft_fields": sorted(ND[0]), "pilot_draft_fields": sorted(PD[0]),
       "score_fields_match": set(NS[0]) == set(PS[0]), "score_fields": sorted(NS[0]), "pilot_score_fields": sorted(PS[0]),
       "new_drafts": len(ND), "new_nonempty": sum(1 for d in ND if d["text"].strip()),
       "new_finished_normally": sum(1 for d in ND if d["finish_reason"] != "length"),
       "new_mean_tokens": sum(d["n_tokens"] for d in ND) / len(ND),
       "new_valid_after_retries": sum(ok(r) for r in NS), "new_valid_first": sum(ok(r) and r["attempt"] == 0 for r in NS),
       "pilot_compare": cmp,
       "greedy_identical": sum(1 for c in cmp if c.get("identical_raw_greedy")),
       "greedy_both_first": sum(1 for c in cmp if "identical_raw_greedy" in c),
       "same_scores_m_a_i": sum(1 for c in cmp if c.get("pilot_m_a_i") and c["pilot_m_a_i"] == c["merged_m_a_i"])}
res["criterion"] = {"pass": bool(res["draft_fields_match"] and res["score_fields_match"] and res["new_nonempty"] == len(ND) == 10
                                 and res["new_valid_after_retries"] >= 9)}
json.dump(res, open(out, "w"), indent=1); print(json.dumps(res, indent=1))
