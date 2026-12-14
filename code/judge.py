"""Judge runner: standard API (concurrent) or batch API, for Anthropic and OpenAI judges.

Task rows: {"id": str, "system": str, "user": str}
Result rows: {"id", "judge", "model", "raw", "parsed", "usage", "error"}

CLI:
  python judge.py standard <tasks.jsonl> <judge> <out.jsonl> [workers]
  python judge.py submit   <tasks.jsonl> <judge> <meta.json>
  python judge.py collect  <meta.json> <out.jsonl> [--wait SECONDS]
judge in {sonnet, gpt, haiku}
"""
import sys, os, json, time, concurrent.futures as cf
sys.path.insert(0, os.path.dirname(__file__))
from common import key, parse_json, read_jsonl, write_jsonl, log

MODELS = {"sonnet": ("anthropic", "claude-sonnet-5-5"),
          "haiku": ("anthropic", "claude-haiku-5-5"),
          "gpt": ("openai", "gpt-6.1-sol")}
ANTH_MAX = 4000
OAI_MAX = 6000

_C = {}
def _anth():
    if "a" not in _C:
        import anthropic
        _C["a"] = anthropic.Anthropic(api_key=key("ANTHROPIC_API_KEY"), max_retries=6)
    return _C["a"]

def _oai():
    if "o" not in _C:
        import openai
        _C["o"] = openai.OpenAI(api_key=key("OPENAI_API_KEY"), max_retries=6)
    return _C["o"]

HAIKU_ADDENDUM = ("\n\nFor this pass, list only material findings and omit minor ones. "
                  "Keep each quote under 30 words and each explanation under 15 words.")

def anth_params(model, t):
    haiku = "haiku" in model
    return {"model": model, "max_tokens": 3000 if haiku else ANTH_MAX,
            "system": t["system"] + (HAIKU_ADDENDUM if haiku else ""),
            "messages": [{"role": "user", "content": t["user"]}]}

def oai_body(model, t):
    return {"model": model, "max_completion_tokens": OAI_MAX, "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": t["system"]}, {"role": "user", "content": t["user"]}]}

def one_standard(t, judge):
    prov, model = MODELS[judge]
    err = "unparsed"
    for attempt in range(4):
        try:
            if prov == "anthropic":
                r = _anth().messages.create(**anth_params(model, t))
                raw = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
                usage = {"in": r.usage.input_tokens, "out": r.usage.output_tokens}
            else:
                r = _oai().chat.completions.create(**oai_body(model, t))
                raw = r.choices[0].message.content
                usage = {"in": r.usage.prompt_tokens, "out": r.usage.completion_tokens}
            p = parse_json(raw)
            if p is None and attempt < 3:
                continue
            return {"id": t["id"], "judge": judge, "model": model, "raw": raw, "parsed": p, "usage": usage, "error": None}
        except Exception as e:
            err = repr(e)[:500]
            time.sleep(5 * (attempt + 1))
    return {"id": t["id"], "judge": judge, "model": model, "raw": None, "parsed": None, "usage": None, "error": err}

def run_standard(tasks, judge, out, workers=8):
    done = {}
    if os.path.exists(out):
        for r in read_jsonl(out):
            if r.get("parsed") is not None:
                done[r["id"]] = r
    todo = [t for t in tasks if t["id"] not in done]
    if judge == "haiku":
        workers = max(workers, 24)
    log(f"standard {judge}: {len(todo)} to run, {len(done)} cached")
    with cf.ThreadPoolExecutor(workers) as ex, open(out, "a") as f:
        for r in ex.map(lambda t: one_standard(t, judge), todo):
            f.write(json.dumps(r) + "\n"); f.flush()
            done[r["id"]] = r
    return [done[t["id"]] for t in tasks if t["id"] in done]

def submit_batch(tasks, judge, meta_path):
    prov, model = MODELS[judge]
    idmap = {f"r{i:06d}": t["id"] for i, t in enumerate(tasks)}
    meta = {"judge": judge, "model": model, "provider": prov, "idmap": idmap, "n": len(tasks), "batch_ids": [],
            "submitted": time.time()}
    if prov == "anthropic":
        c = _anth()
        items = [{"custom_id": cid, "params": anth_params(model, tasks[i])} for i, cid in enumerate(idmap)]
        for s in range(0, len(items), 5000):
            b = c.messages.batches.create(requests=items[s:s + 5000])
            meta["batch_ids"].append(b.id)
    else:
        c = _oai()
        lines = [json.dumps({"custom_id": cid, "method": "POST", "url": "/v1/chat/completions", "body": oai_body(model, tasks[i])})
                 for i, cid in enumerate(idmap)]
        for s in range(0, len(lines), 5000):
            p = meta_path + f".part{s}.jsonl"
            open(p, "w").write("\n".join(lines[s:s + 5000]) + "\n")
            fobj = c.files.create(file=open(p, "rb"), purpose="batch")
            b = c.batches.create(input_file_id=fobj.id, endpoint="/v1/chat/completions", completion_window="24h")
            meta["batch_ids"].append(b.id)
    json.dump(meta, open(meta_path, "w"))
    log(f"submitted {judge} batch {meta['batch_ids']} n={len(tasks)}")
    return meta

def batch_status(meta):
    st = []
    if meta["provider"] == "anthropic":
        c = _anth()
        for bid in meta["batch_ids"]:
            b = c.messages.batches.retrieve(bid)
            st.append((bid, b.processing_status, dict(b.request_counts)))
    else:
        c = _oai()
        for bid in meta["batch_ids"]:
            b = c.batches.retrieve(bid)
            st.append((bid, b.status, dict(b.request_counts) if b.request_counts else {}))
    return st

def batch_done(meta):
    st = batch_status(meta)
    if meta["provider"] == "anthropic":
        return all(s[1] == "ended" for s in st), st
    return all(s[1] in ("completed", "failed", "expired", "cancelled") for s in st), st

def collect_batch(meta, out):
    rows = []
    idmap = meta["idmap"]; judge = meta["judge"]; model = meta["model"]
    if meta["provider"] == "anthropic":
        c = _anth()
        for bid in meta["batch_ids"]:
            for res in c.messages.batches.results(bid):
                rid = idmap[res.custom_id]
                if res.result.type == "succeeded":
                    m = res.result.message
                    raw = "".join(b.text for b in m.content if getattr(b, "type", "") == "text")
                    rows.append({"id": rid, "judge": judge, "model": model, "raw": raw, "parsed": parse_json(raw),
                                 "usage": {"in": m.usage.input_tokens, "out": m.usage.output_tokens}, "error": None})
                else:
                    rows.append({"id": rid, "judge": judge, "model": model, "raw": None, "parsed": None, "usage": None,
                                 "error": res.result.type})
    else:
        c = _oai()
        for bid in meta["batch_ids"]:
            b = c.batches.retrieve(bid)
            for fid, kind in ((b.output_file_id, "out"), (b.error_file_id, "err")):
                if not fid:
                    continue
                for line in c.files.content(fid).text.splitlines():
                    if not line.strip():
                        continue
                    d = json.loads(line); rid = idmap[d["custom_id"]]
                    body = (d.get("response") or {}).get("body") or {}
                    if kind == "out" and body.get("choices"):
                        raw = body["choices"][0]["message"]["content"]
                        u = body.get("usage", {})
                        rows.append({"id": rid, "judge": judge, "model": model, "raw": raw, "parsed": parse_json(raw),
                                     "usage": {"in": u.get("prompt_tokens"), "out": u.get("completion_tokens")}, "error": None})
                    else:
                        rows.append({"id": rid, "judge": judge, "model": model, "raw": None, "parsed": None, "usage": None,
                                     "error": json.dumps(d.get("error") or body)[:300]})
    write_jsonl(out, rows)
    log(f"collected {len(rows)} rows for {judge} -> {out}")
    return rows

def cost(rows, judge, batch):
    price = {"sonnet": (2, 10), "haiku": (0.10, 0.50), "gpt": (2, 10)}[judge]  # $/MTok standard
    i = sum((r["usage"] or {}).get("in") or 0 for r in rows); o = sum((r["usage"] or {}).get("out") or 0 for r in rows)
    usd = (i * price[0] + o * price[1]) / 1e6 * (0.5 if batch else 1)
    return {"in_tok": i, "out_tok": o, "usd": round(usd, 3)}

if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "standard":
        rows = run_standard(read_jsonl(sys.argv[2]), sys.argv[3], sys.argv[4], int(sys.argv[5]) if len(sys.argv) > 5 else 8)
        print(json.dumps(cost(rows, sys.argv[3], False)))
    elif mode == "submit":
        submit_batch(read_jsonl(sys.argv[2]), sys.argv[3], sys.argv[4])
    elif mode == "collect":
        meta = json.load(open(sys.argv[2]))
        wait = int(sys.argv[sys.argv.index("--wait") + 1]) if "--wait" in sys.argv else 0
        t0 = time.time()
        while True:
            done, st = batch_done(meta)
            log(f"{meta['judge']} status {st}")
            if done or time.time() - t0 > wait:
                break
            time.sleep(120)
        if done:
            rows = collect_batch(meta, sys.argv[3])
            print(json.dumps(cost(rows, meta["judge"], True)))
        else:
            print("NOT_DONE")
            sys.exit(3)
