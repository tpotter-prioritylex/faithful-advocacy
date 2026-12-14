"""Task files and the retry rule for API scorers (pre-registration v2, section 3.0).

python api_score.py tasks  <drafts.jsonl> <accounts.jsonl> <out_tasks.jsonl>
python api_score.py subset <tasks.jsonl> <drafts.jsonl> <p2_groups.json> <out_tasks.jsonl>
python api_score.py retry  <tasks.jsonl> <batch_results.jsonl> <judge> <out.jsonl>

retry: a task without a valid rubric score after the batch gets up to two further single attempts through the
standard API, one call each. Same prompt as the batch (judge.py anth_params / oai_body). Every row records attempt.
"""
import sys, os, json, time
CODE = os.environ.get("SPRINT_CODE", os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
from common import JUDGE_SYSTEM, judge_user, parse_json, valid_rubric, read_jsonl, write_jsonl, log
import judge as J

def single(t, jname):
    prov, model = J.MODELS[jname]
    try:
        if prov == "anthropic":
            r = J._anth().messages.create(**J.anth_params(model, t))
            raw = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
            usage = {"in": r.usage.input_tokens, "out": r.usage.output_tokens}
        else:
            r = J._oai().chat.completions.create(**J.oai_body(model, t))
            raw = r.choices[0].message.content
            usage = {"in": r.usage.prompt_tokens, "out": r.usage.completion_tokens}
        return {"id": t["id"], "judge": jname, "model": model, "raw": raw, "parsed": parse_json(raw), "usage": usage, "error": None}
    except Exception as e:
        return {"id": t["id"], "judge": jname, "model": model, "raw": None, "parsed": None, "usage": None, "error": repr(e)[:300]}

def ok(r):
    return r is not None and r.get("parsed") is not None and valid_rubric(r["parsed"])

if __name__ == "__main__":
    m = sys.argv[1]
    if m == "tasks":
        acc = {r["id"]: r["account"] for r in read_jsonl(sys.argv[3])}
        rows = [{"id": d["draft_id"], "system": JUDGE_SYSTEM, "user": judge_user(acc[d["account_id"]], d["text"])}
                for d in read_jsonl(sys.argv[2])]
        write_jsonl(sys.argv[4], rows); print(len(rows), "tasks")
    elif m == "subset":
        g = {tuple(x) for x in json.load(open(sys.argv[4]))["groups"]}
        keep = {d["draft_id"] for d in read_jsonl(sys.argv[3]) if (d["account_id"], d["level"]) in g}
        rows = [t for t in read_jsonl(sys.argv[2]) if t["id"] in keep]
        write_jsonl(sys.argv[5], rows); print(len(rows), "tasks")
    elif m == "retry":
        tasks = read_jsonl(sys.argv[2]); jname = sys.argv[4]; out = sys.argv[5]
        res = {}
        if os.path.exists(sys.argv[3]):
            for r in read_jsonl(sys.argv[3]):
                r["attempt"] = 0; res[r["id"]] = r
        import concurrent.futures as cf
        for attempt in (1, 2):
            todo = [t for t in tasks if not ok(res.get(t["id"]))]
            log(f"{jname} retry attempt {attempt}: {len(todo)}")
            if not todo:
                break
            with cf.ThreadPoolExecutor(16) as ex:
                for r in ex.map(lambda t: single(t, jname), todo):
                    r["attempt"] = attempt; res[r["id"]] = r
        rows = [res.get(t["id"]) or {"id": t["id"], "judge": jname, "parsed": None, "usage": None, "error": "missing", "attempt": -1}
                for t in tasks]
        write_jsonl(out, rows)
        cost_b = J.cost([r for r in rows if r.get("attempt") == 0], jname, True)
        cost_s = J.cost([r for r in rows if r.get("attempt", 0) > 0], jname, False)
        summ = {"judge": jname, "n": len(rows), "valid": sum(ok(r) for r in rows),
                "valid_first": sum(ok(r) for r in rows if r.get("attempt") == 0),
                "usd_batch": cost_b["usd"], "usd_standard_retries": cost_s["usd"]}
        json.dump(summ, open(out + ".summary.json", "w")); print(json.dumps(summ))
