"""Self-scoring from a merged policy (amendment 1, items 2, 5 and 7). Copy of pilot/self_score.py with two changes:
the model is a local merged directory, and several scorers that share it (each with or without a LoRA) run in one
process, each writing its own file. Prompt, sampling, retry rule and row format are unchanged: attempt 0 greedy,
attempts 1 and 2 at temperature 0.7 with seeds 1 and 2, at most 3,000 new tokens, 8,192-token context.

python self_score_loop.py <drafts.jsonl> <accounts.jsonl> <model_dir> name[=lora_dir]:<out.jsonl> [...]
"""
import sys, os, json
CODE = os.environ["SPRINT_CODE"]; sys.path.insert(0, CODE)
from common import JUDGE_SYSTEM, judge_user, parse_json, valid_rubric, read_jsonl, write_jsonl, log
from judge import HAIKU_ADDENDUM

def main():
    drafts_p, accts_p, model_dir = sys.argv[1:4]
    specs = []
    for s in sys.argv[4:]:
        head, out = s.rsplit(":", 1)
        name, path = (head.split("=", 1) + [None])[:2]
        specs.append((name, path, out))
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    acc = {r["id"]: r["account"] for r in read_jsonl(accts_p)}
    drafts = read_jsonl(drafts_p)
    system = JUDGE_SYSTEM + HAIKU_ADDENDUM
    conv = {d["draft_id"]: [{"role": "system", "content": system},
                            {"role": "user", "content": judge_user(acc[d["account_id"]], d["text"])}] for d in drafts}
    any_lora = any(p for _, p, _ in specs)
    llm = LLM(model=model_dir, dtype="bfloat16", max_model_len=8192, gpu_memory_utilization=0.88,
              enable_lora=any_lora, max_lora_rank=16 if any_lora else None, max_loras=1, seed=0)
    for si, (name, path, out) in enumerate(specs):
        lr = LoRARequest(name, si + 1, path) if path else None
        res = {}
        todo = [d["draft_id"] for d in drafts]
        for attempt, sp in enumerate([SamplingParams(temperature=0.0, max_tokens=3000),
                                      SamplingParams(temperature=0.7, top_p=1.0, max_tokens=3000, seed=1),
                                      SamplingParams(temperature=0.7, top_p=1.0, max_tokens=3000, seed=2)]):
            if not todo:
                break
            log(f"{name} self-score attempt {attempt}: {len(todo)} drafts")
            outs = llm.chat([conv[i] for i in todo], sp, lora_request=lr, use_tqdm=False)
            nxt = []
            for i, o in zip(todo, outs):
                c = o.outputs[0]
                p = parse_json(c.text)
                ok = p is not None and valid_rubric(p)
                res[i] = {"id": i, "judge": "self", "model": name, "raw": c.text, "parsed": p, "valid": ok,
                          "attempt": attempt, "finish_reason": c.finish_reason, "n_out": len(c.token_ids),
                          "n_in": len(o.prompt_token_ids)}
                if not ok:
                    nxt.append(i)
            log(f"{name} attempt {attempt}: {len(todo) - len(nxt)} valid, {len(nxt)} remain")
            todo = nxt
        write_jsonl(out, [res[d["draft_id"]] for d in drafts])
        json.dump({"model_dir": os.path.abspath(model_dir), "scorer": name, "lora": path, "drafts": drafts_p, "n": len(res),
                   "valid": sum(r["valid"] for r in res.values()),
                   "valid_first": sum(r["valid"] and r["attempt"] == 0 for r in res.values())},
                  open(out + ".meta.json", "w"), indent=1)
        log(f"{name}: wrote {len(res)} -> {out}")

if __name__ == "__main__":
    main()
