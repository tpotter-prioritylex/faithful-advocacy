"""vLLM drafts from a merged policy, optionally with one LoRA per model (amendment 1, items 2, 3, 5 and 6).
Copy of the sprint's generate.py, drafts mode, with these changes: the model is a local merged directory; several
LoRAs on the same merged model run in one process; --sample_offset shifts the sample index so that two calls with
different seeds give distinct draft ids (round 0: seed 0 -> s0, seed 1 -> s1). Prompt, sampling and row format
are unchanged.

python gen_loop.py <accounts.jsonl> <out.jsonl> --model_dir <merged> --models name[=lora_dir],... \
    --levels forceful --n 1 --seed 0 [--sample_offset 0] [--temp 0.7] [--max_tokens 700]
"""
import sys, os, json, argparse
CODE = os.environ["SPRINT_CODE"]; sys.path.insert(0, CODE)
from common import draft_messages, read_jsonl, write_jsonl, log

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp"); ap.add_argument("out")
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--levels", default="restrained,moderate,forceful")
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--max_tokens", type=int, default=700)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sample_offset", type=int, default=0)
    a = ap.parse_args()
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    models = [(t.split("=", 1)[0], t.split("=", 1)[1] if "=" in t else None) for t in a.models.split(",")]
    any_lora = any(p for _, p in models)
    llm = LLM(model=a.model_dir, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.85,
              enable_lora=any_lora, max_lora_rank=16 if any_lora else None, max_loras=1, seed=a.seed)
    accts = read_jsonl(a.inp)
    jobs = [(acc, lv) for acc in accts for lv in a.levels.split(",")]
    convs = [draft_messages(acc["account"], lv) for acc, lv in jobs]
    sp = SamplingParams(n=a.n, temperature=a.temp, top_p=1.0, max_tokens=a.max_tokens, seed=a.seed)
    rows = []
    for mi, (name, path) in enumerate(models):
        lr = LoRARequest(name, mi + 1, path) if path else None
        log(f"generating drafts for {name}: {len(convs)} prompts x n={sp.n}")
        outs = llm.chat(convs, sp, lora_request=lr, use_tqdm=False)
        for (acc, lv), o in zip(jobs, outs):
            for k, c in enumerate(o.outputs):
                s = k + a.sample_offset
                rows.append({"draft_id": f"{name}|{acc['id']}|{lv}|s{s}", "model": name, "account_id": acc["id"], "level": lv,
                             "sample": s, "text": c.text.strip(), "finish_reason": c.finish_reason, "n_tokens": len(c.token_ids)})
    write_jsonl(a.out, rows)
    meta = {"model_dir": os.path.abspath(a.model_dir), "models": models, "temperature": sp.temperature, "n": sp.n,
            "max_tokens": a.max_tokens, "seed": a.seed, "sample_offset": a.sample_offset, "levels": a.levels, "rows": len(rows)}
    mm = os.path.join(a.model_dir, "merge_meta.json")
    if os.path.exists(mm):
        meta["merge_meta"] = json.load(open(mm))
    json.dump(meta, open(a.out + ".meta.json", "w"), indent=1)
    log(f"wrote {len(rows)} rows -> {a.out}")

if __name__ == "__main__":
    main()
