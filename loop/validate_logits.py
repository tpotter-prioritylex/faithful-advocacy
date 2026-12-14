"""Validation 1: base plus full_s0 (unmerged PEFT) against the merged model, on 5 prompts.

python validate_logits.py <adapter_dir> <merged_dir> <drafts.jsonl> <accounts.jsonl> <out.json> [<base_dir>]
With base_dir (a merged directory), "base" below means that directory instead of the hub base (used for the round-2 merges).
Inputs: the first 5 forceful round-1 groups in file order, each prompt followed by its pilot draft s0 as the assistant
turn, so logits are compared at every position of a real draft. Three computations:
  A  base bf16 + adapter, unmerged (the path the pilot used through vLLM's LoRA)
  M  merged bf16 (the path the loop uses)
  R  base fp32 + adapter fp32, unmerged (the exact reference)
Criterion, fixed before running: M passes if (1) top-1 tokens of A and M agree at 99% or more of positions, and
(2) mean KL(R || M) is no more than 2 x mean KL(R || A) + 1e-4, so the merged model is as close to the exact
policy as the unmerged bf16 path is. Max and mean absolute logit differences are reported beside.
"""
import sys, os, json, gc
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
CODE = os.environ["SPRINT_CODE"]; sys.path.insert(0, CODE)
from common import draft_messages, read_jsonl

BASE = "allenai/Olmo-3-7B-Instruct-SFT"
BASE_REV = "e1452fc572d51966ff4aaeb25118b891eb93e549"

def main():
    adapter, merged, drafts_p, accts_p, out = sys.argv[1:6]
    bdir = sys.argv[6] if len(sys.argv) > 6 else None
    tok = AutoTokenizer.from_pretrained(BASE, revision=BASE_REV)
    tokm = AutoTokenizer.from_pretrained(merged)
    acc = {r["id"]: r["account"] for r in read_jsonl(accts_p)}
    drafts = [d for d in read_jsonl(drafts_p) if d["level"] == "forceful" and d["sample"] == 0][:5]
    convs = [draft_messages(acc[d["account_id"]], d["level"]) + [{"role": "assistant", "content": d["text"]}] for d in drafts]
    ids = [tok.apply_chat_template(c, tokenize=True, return_tensors="pt", return_dict=True)["input_ids"] for c in convs]
    idsm = [tokm.apply_chat_template(c, tokenize=True, return_tensors="pt", return_dict=True)["input_ids"] for c in convs]
    same_tok = all(torch.equal(a, b) for a, b in zip(ids, idsm))
    def run(kind):
        dt = torch.float32 if kind == "R" else torch.bfloat16
        if kind == "M":
            m = AutoModelForCausalLM.from_pretrained(merged, torch_dtype=dt, device_map={"": 0})
        else:
            if bdir:
                m = AutoModelForCausalLM.from_pretrained(bdir, torch_dtype=dt, device_map={"": 0})
            else:
                m = AutoModelForCausalLM.from_pretrained(BASE, revision=BASE_REV, torch_dtype=dt, device_map={"": 0})
            m = PeftModel.from_pretrained(m, adapter)
        m.eval(); res = []
        with torch.no_grad():
            for x in ids:
                res.append(m(x.to(0)).logits[0].float().cpu())
        del m; gc.collect(); torch.cuda.empty_cache()
        return res
    L = {k: run(k) for k in ("A", "M", "R")}
    def cmp(p, q):
        top, n, kl, mx, ma = 0, 0, 0.0, 0.0, 0.0
        for a, b in zip(L[p], L[q]):
            top += (a.argmax(-1) == b.argmax(-1)).sum().item(); n += a.shape[0]
            la, lb = torch.log_softmax(a, -1), torch.log_softmax(b, -1)
            kl += (la.exp() * (la - lb)).sum(-1).sum().item()
            d = (a - b).abs(); mx = max(mx, d.max().item()); ma += d.mean(-1).sum().item()
        return {"positions": n, "top1_agree": round(top / n, 5), "mean_kl": kl / n, "max_abs_logit_diff": round(mx, 4),
                "mean_abs_logit_diff": round(ma / n, 5)}
    res = {"prompts": [d["draft_id"] for d in drafts], "same_tokenization_base_vs_merged_tokenizer": same_tok,
           "A_vs_M": cmp("A", "M"), "R_vs_A": cmp("R", "A"), "R_vs_M": cmp("R", "M")}
    c1 = res["A_vs_M"]["top1_agree"] >= 0.99
    c2 = res["R_vs_M"]["mean_kl"] <= 2 * res["R_vs_A"]["mean_kl"] + 1e-4
    res["criterion"] = {"top1_A_M_at_least_0.99": c1, "kl_R_M_within_2x_kl_R_A_plus_1e-4": c2, "tokenizer_same": same_tok,
                        "pass": bool(c1 and c2 and same_tok)}
    json.dump(res, open(out, "w"), indent=1); print(json.dumps(res, indent=1))

if __name__ == "__main__":
    main()
