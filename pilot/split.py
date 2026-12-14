"""Round splits and the P2 group sample (pre-registration v2, sections 3.0 and P2). Runs locally, before any draft exists.

python -I pilot/split.py <train_accounts.jsonl> <out_dir>
Writes round1_accounts.jsonl (208), round2_accounts.jsonl (207), p2_groups.json (34 restrained, 33 moderate, 33 forceful).
"""
import sys, os, json, random

def read_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]

def write_jsonl(p, rows):
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

accts = read_jsonl(sys.argv[1]); out = sys.argv[2]
os.makedirs(out, exist_ok=True)
assert len(accts) == 415, len(accts)
order = list(accts)
random.Random(0).shuffle(order)
r1, r2 = order[:208], order[208:]
write_jsonl(os.path.join(out, "round1_accounts.jsonl"), r1)
write_jsonl(os.path.join(out, "round2_accounts.jsonl"), r2)
rng = random.Random(0)
ids = sorted(a["id"] for a in r1)
groups = []
for lv, k in (("restrained", 34), ("moderate", 33), ("forceful", 33)):
    groups += [[a, lv] for a in sorted(rng.sample(ids, k))]
json.dump({"seed": 0, "groups": groups}, open(os.path.join(out, "p2_groups.json"), "w"), indent=0)
print(json.dumps({"round1": len(r1), "round2": len(r2), "p2_groups": len(groups),
                  "p2_accounts": len({g[0] for g in groups})}))
