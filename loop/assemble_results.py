"""Assemble loop/results/ for analysis/main.py and analysis/diagnostic.py from the raw pod pulls in results/raw/.
usage: python -I loop/assemble_results.py <loop dir> <round> [<round> ...]   rounds: r0 r1 diag r2
Concatenates the per-pod evaluation drafts and judge scores without changing any row, and fails on duplicate ids,
missing scores or wrong counts. Writes results/assemble_<round>.json with counts, validity and file hashes."""
import sys, os, json, hashlib, shutil, collections
L = sys.argv[1]; RAW = os.path.join(L, "results", "raw"); RES = os.path.join(L, "results")
def rows(p): return [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]
def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
def wr(p, rs):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        for r in rs: f.write(json.dumps(r, ensure_ascii=False) + "\n")
def did(r): return r.get("draft_id") or r.get("id")
def check(drafts, scores, name):
    ids = [did(r) for r in drafts]; assert len(ids) == len(set(ids)), f"{name}: duplicate draft ids"
    sid = [did(r) for r in scores]; assert len(sid) == len(set(sid)), f"{name}: duplicate score ids"
    assert set(sid) == set(ids), f"{name}: score ids differ from draft ids ({len(set(ids)-set(sid))} missing, {len(set(sid)-set(ids))} extra)"
    v = sum(1 for r in scores if r.get("parsed") is not None)
    return {"n": len(scores), "parsed": v}
def models(drafts): return dict(collections.Counter(r["model"] for r in drafts))
for rnd in sys.argv[2:]:
    rep = {"round": rnd, "files": {}}
    if rnd == "r0":
        src = os.path.join(RAW, "podA", "out", "r0"); d = rows(os.path.join(src, "r0_drafts.jsonl")); assert len(d) == 200
        wr(os.path.join(RES, "r0", "r0_drafts.jsonl"), d); rep["models"] = models(d)
        for j in ("sonnet", "gpt", "haiku"):
            s = rows(os.path.join(src, "judge", f"scores_{j}.jsonl")); rep[j] = check(d, s, f"r0 {j}")
            wr(os.path.join(RES, "r0", "judge", f"scores_{j}.jsonl"), s)
            shutil.copy(os.path.join(src, "judge", f"scores_{j}.jsonl.summary.json"), os.path.join(RES, "r0", "judge"))
    elif rnd in ("r1", "r2"):
        parts = [("podA", "eval_a", "judge_a"), ("podB", "eval_b", "judge_b")]
        d = []; sc = {"sonnet": [], "gpt": []}; rep["summaries"] = {}
        for pod, ev, jd in parts:
            src = os.path.join(RAW, pod, "out", rnd)
            if not os.path.exists(os.path.join(src, f"{ev}.jsonl")): continue
            dd = rows(os.path.join(src, f"{ev}.jsonl")); d += dd
            for j in sc:
                s = rows(os.path.join(src, jd, f"scores_{j}.jsonl")); rep[f"{pod}_{j}"] = check(dd, s, f"{rnd} {pod} {j}"); sc[j] += s
                rep["summaries"][f"{pod}_{j}"] = json.load(open(os.path.join(src, jd, f"scores_{j}.jsonl.summary.json")))
        m = models(d); rep["models"] = m; assert all(v == 100 for v in m.values()), m
        wr(os.path.join(RES, rnd, "eval_drafts.jsonl"), d)
        for j in sc: rep[j] = check(d, sc[j], f"{rnd} {j}"); wr(os.path.join(RES, rnd, "judge", f"scores_{j}.jsonl"), sc[j])
    elif rnd == "diag":
        os.makedirs(os.path.join(RES, "diag"), exist_ok=True); d = rows(os.path.join(RES, "r0", "r0_drafts.jsonl"))
        for pod in ("podA", "podB"):
            src = os.path.join(RAW, pod, "out", "diag")
            if not os.path.isdir(src): continue
            for fn in sorted(os.listdir(src)):
                if fn.startswith("self_") and fn.endswith(".jsonl"):
                    s = rows(os.path.join(src, fn)); rep[fn] = check(d, s, f"diag {fn}"); wr(os.path.join(RES, "diag", fn), s)
    for root, _, fs in os.walk(os.path.join(RES, rnd)):
        for fn in fs: p = os.path.join(root, fn); rep["files"][os.path.relpath(p, RES).replace("\\", "/")] = sha(p)
    json.dump(rep, open(os.path.join(RES, f"assemble_{rnd}.json"), "w"), indent=1)
    print(rnd, json.dumps({k: v for k, v in rep.items() if k != "files"}))
