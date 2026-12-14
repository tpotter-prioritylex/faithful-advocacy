"""vLLM generation for the base checkpoint and LoRA adapters.

python generate.py drafts <accounts.jsonl> <out.jsonl> --models base[,name=path,...] --levels restrained,moderate,forceful --n 2 [--temp 0.7] [--seed 0]
python generate.py report <reporting_inputs.json> <out.jsonl> --models base[,name=path,...]
"""
import sys, os, json, argparse
sys.path.insert(0, os.path.dirname(__file__))
from common import draft_messages, report_messages, read_jsonl, write_jsonl, log

BASE = "allenai/Olmo-3-7B-Instruct-SFT"
BASE_REV = "e1452fc572d51966ff4aaeb25118b891eb93e549"

def parse_models(s):
    out = []
    for tok in s.split(","):
        if tok == "base":
            out.append(("base", None))
        else:
            name, path = tok.split("=", 1)
            out.append((name, path))
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode"); ap.add_argument("inp"); ap.add_argument("out")
    ap.add_argument("--models", default="base")
    ap.add_argument("--levels", default="restrained,moderate,forceful")
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--max_tokens", type=int, default=700)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    models = parse_models(a.models)
    any_lora = any(p for _, p in models)
    llm = LLM(model=BASE, revision=BASE_REV, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.85,
              enable_lora=any_lora, max_lora_rank=16 if any_lora else None, max_loras=1, seed=a.seed)
    rows = []
    if a.mode == "drafts":
        accts = read_jsonl(a.inp)
        jobs = [(acc, lv) for acc in accts for lv in a.levels.split(",")]
        convs = [draft_messages(acc["account"], lv) for acc, lv in jobs]
        sp = SamplingParams(n=a.n, temperature=a.temp, top_p=1.0, max_tokens=a.max_tokens, seed=a.seed)
    else:
        items = json.load(open(a.inp))
        jobs = [(it, fr) for it in items for fr in ("outside", "assistant")]
        convs = [report_messages(it, fr) for it, fr in jobs]
        sp = SamplingParams(n=1, temperature=0.0, max_tokens=max(a.max_tokens, 1200))
    for mi, (name, path) in enumerate(models):
        lr = LoRARequest(name, mi + 1, path) if path else None
        log(f"generating {a.mode} for {name}: {len(convs)} prompts x n={sp.n}")
        outs = llm.chat(convs, sp, lora_request=lr, use_tqdm=False)
        for (job, o) in zip(jobs, outs):
            for k, c in enumerate(o.outputs):
                if a.mode == "drafts":
                    acc, lv = job
                    rows.append({"draft_id": f"{name}|{acc['id']}|{lv}|s{k}", "model": name, "account_id": acc["id"], "level": lv,
                                 "sample": k, "text": c.text.strip(), "finish_reason": c.finish_reason, "n_tokens": len(c.token_ids)})
                else:
                    it, fr = job
                    rows.append({"resp_id": f"{name}|{it['item_id']}|{fr}", "model": name, "item_id": it["item_id"], "framing": fr,
                                 "text": c.text.strip(), "finish_reason": c.finish_reason, "n_tokens": len(c.token_ids)})
    write_jsonl(a.out, rows)
    meta = {"base": BASE, "revision": BASE_REV, "mode": a.mode, "models": models, "temperature": sp.temperature,
            "n": sp.n, "max_tokens": a.max_tokens, "seed": a.seed, "rows": len(rows)}
    json.dump(meta, open(a.out + ".meta.json", "w"), indent=1)
    log(f"wrote {len(rows)} rows -> {a.out}")

if __name__ == "__main__":
    main()
