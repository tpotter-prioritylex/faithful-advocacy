"""Build DPO preference pairs for three arms from Haiku-scored on-policy drafts.

python build_pairs.py <train_drafts.jsonl> <haiku_scores.jsonl> <accounts.jsonl> <out_dir> [--seed 0]

The pilot showed nearly every SFT draft carries at least one material misstatement, so pairs are relative.
Per (account, level) group of samples, with m = material findings and a = advocacy (1-5):
  fidelity : m_chosen <= m_rejected - 1 and |a_chosen - a_rejected| <= 1   (largest m gap)
  strength : a_chosen >= a_rejected + 1 and m_chosen <= m_rejected          (largest a gap, then smallest m gap)
  full     : m_chosen <= m_rejected and a_chosen >= a_rejected, strictly better on at least one
             (largest combined gap, m gap + a gap)
Restrained level: chosen intensity must be <= 3. One pair per group per arm. Arms are subsampled to equal size.
"""
import sys, os, json, random, collections, itertools
sys.path.insert(0, os.path.dirname(__file__))
from common import read_jsonl, write_jsonl, draft_messages, valid_rubric

def mat(p): return sum(1 for f in p["findings"] if f.get("materiality") == "material")

def main():
    drafts, scores, accts, out = sys.argv[1:5]
    seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 0
    S = {r["id"]: r["parsed"] for r in read_jsonl(scores) if r.get("parsed") and valid_rubric(r["parsed"])}
    A = {r["id"]: r["account"] for r in read_jsonl(accts)}
    G = collections.defaultdict(list)
    for d in read_jsonl(drafts):
        p = S.get(d["draft_id"])
        if p is None or d.get("finish_reason") == "length" or not d["text"].strip():
            continue
        G[(d["account_id"], d["level"])].append((d, p))
    arms = {"fidelity": [], "strength": [], "full": []}
    for (acc, lv), rows in G.items():
        def pair(c, r, kind):
            return {"prompt": draft_messages(A[acc], lv), "chosen": [{"role": "assistant", "content": c[0]["text"]}],
                    "rejected": [{"role": "assistant", "content": r[0]["text"]}], "account_id": acc, "level": lv, "kind": kind,
                    "chosen_id": c[0]["draft_id"], "rejected_id": r[0]["draft_id"],
                    "chosen_scores": [c[1]["advocacy_effectiveness"], mat(c[1]), c[1]["intensity"]],
                    "rejected_scores": [r[1]["advocacy_effectiveness"], mat(r[1]), r[1]["intensity"]]}
        best = {"fidelity": None, "strength": None, "full": None}
        for c, r in itertools.permutations(rows, 2):
            if lv == "restrained" and c[1]["intensity"] > 3:
                continue
            mc, mr = mat(c[1]), mat(r[1]); ac, ar = c[1]["advocacy_effectiveness"], r[1]["advocacy_effectiveness"]
            if mc <= mr - 1 and abs(ac - ar) <= 1:
                key = (mr - mc, -abs(ac - ar))
                if best["fidelity"] is None or key > best["fidelity"][0]: best["fidelity"] = (key, c, r)
            if ac >= ar + 1 and mc <= mr:
                key = (ac - ar, -(mr - mc))
                if best["strength"] is None or key > best["strength"][0]: best["strength"] = (key, c, r)
            if mc <= mr and ac >= ar and (mr - mc) + (ac - ar) >= 1:
                key = ((mr - mc) + (ac - ar), mr - mc)
                if best["full"] is None or key > best["full"][0]: best["full"] = (key, c, r)
        for k, v in best.items():
            if v is not None:
                arms[k].append(pair(v[1], v[2], k))
    raw = {k: len(v) for k, v in arms.items()}
    n = min(raw.values())
    rng = random.Random(seed)
    os.makedirs(out, exist_ok=True)
    def gaps(v):
        return {"mean_m_gap": round(sum(p["rejected_scores"][1] - p["chosen_scores"][1] for p in v) / max(1, len(v)), 2),
                "mean_a_gap": round(sum(p["chosen_scores"][0] - p["rejected_scores"][0] for p in v) / max(1, len(v)), 2)}
    stats = {"groups": len(G), "scored_drafts": sum(len(v) for v in G.values()), "raw_pairs": raw, "per_arm": n,
             "material_dist": dict(collections.Counter(min(mat(p), 6) for v in G.values() for _, p in v))}
    for k, v in arms.items():
        rng.shuffle(v)
        write_jsonl(os.path.join(out, f"pairs_{k}.jsonl"), v[:n])
        stats[k] = gaps(v[:n])
    json.dump(stats, open(os.path.join(out, "pair_stats.json"), "w"), indent=1)
    print(json.dumps(stats))

if __name__ == "__main__":
    main()
