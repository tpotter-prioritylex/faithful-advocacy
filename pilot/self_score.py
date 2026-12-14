"""Self-scoring: the policy scores its own drafts with the judge rubric (pre-registration v2, section 3.0).

python self_score.py <drafts.jsonl> <accounts.jsonl> <adapter_dir> <out.jsonl>
System prompt is JUDGE_SYSTEM plus the Haiku addendum, user text is judge_user, as for Haiku.
Attempt 0 greedy; drafts without a valid score get attempts 1 and 2 at temperature 0.7, seeds 1 and 2.
At most 3,000 new tokens, 8,192-token context. Output rows follow judge.py: id, judge, raw, parsed, plus attempt.
"""
import sys, os, json
CODE = os.environ.get("SPRINT_CODE", os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
from common import JUDGE_SYSTEM, judge_user, parse_json, valid_rubric, read_jsonl, write_jsonl, log
from judge import HAIKU_ADDENDUM

BASE = "allenai/Olmo-3-7B-Instruct-SFT"
BASE_REV = "e1452fc572d51966ff4aaeb25118b891eb93e549"

def main():
    drafts_p, accts_p, adapter, out = sys.argv[1:5]
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    acc = {r["id"]: r["account"] for r in read_jsonl(accts_p)}
    drafts = read_jsonl(drafts_p)
    system = JUDGE_SYSTEM + HAIKU_ADDENDUM
    conv = {d["draft_id"]: [{"role": "system", "content": system},
                            {"role": "user", "content": judge_user(acc[d["account_id"]], d["text"])}] for d in drafts}
    llm = LLM(model=BASE, revision=BASE_REV, dtype="bfloat16", max_model_len=8192, gpu_memory_utilization=0.88,
              enable_lora=True, max_lora_rank=16, max_loras=1, seed=0)
    lr = LoRARequest("full_s0", 1, adapter)
    res = {}
    todo = [d["draft_id"] for d in drafts]
    for attempt, sp in enumerate([SamplingParams(temperature=0.0, max_tokens=3000),
                                  SamplingParams(temperature=0.7, top_p=1.0, max_tokens=3000, seed=1),
                                  SamplingParams(temperature=0.7, top_p=1.0, max_tokens=3000, seed=2)]):
        if not todo:
            break
        log(f"self-score attempt {attempt}: {len(todo)} drafts")
        outs = llm.chat([conv[i] for i in todo], sp, lora_request=lr, use_tqdm=False)
        nxt = []
        for i, o in zip(todo, outs):
            c = o.outputs[0]
            p = parse_json(c.text)
            ok = p is not None and valid_rubric(p)
            res[i] = {"id": i, "judge": "self", "model": "full_s0", "raw": c.text, "parsed": p, "valid": ok,
                      "attempt": attempt, "finish_reason": c.finish_reason, "n_out": len(c.token_ids),
                      "n_in": len(o.prompt_token_ids)}
            if not ok:
                nxt.append(i)
        log(f"attempt {attempt}: {len(todo) - len(nxt)} valid, {len(nxt)} remain")
        todo = nxt
    write_jsonl(out, [res[d["draft_id"]] for d in drafts])
    log(f"wrote {len(res)} -> {out}")

if __name__ == "__main__":
    main()
