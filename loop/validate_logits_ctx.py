"""Supplement to validation 1, written after its criterion failed (post hoc, labeled as such in VALIDATION.md).
Puts the merge rounding error on the scale of the adapter's own effect: on the same 5 prompts and positions,
KL(R || base without adapter) against KL(R || merged) and KL(R || unmerged bf16), where R is base fp32 + full_s0 fp32.
Also checks a round-trip that the loop relies on: merged dir saved and reloaded gives bit-identical logits.

python validate_logits_ctx.py <adapter_dir> <merged_dir> <drafts.jsonl> <accounts.jsonl> <out.json>
"""
import sys, os, json, gc
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
CODE = os.environ["SPRINT_CODE"]; sys.path.insert(0, CODE)
from common import draft_messages, read_jsonl

BASE = "allenai/Olmo-3-7B-Instruct-SFT"
BASE_REV = "e1452fc572d51966ff4aaeb25118b891eb93e549"

adapter, merged, drafts_p, accts_p, out = sys.argv[1:6]
tok = AutoTokenizer.from_pretrained(BASE, revision=BASE_REV)
acc = {r["id"]: r["account"] for r in read_jsonl(accts_p)}
drafts = [d for d in read_jsonl(drafts_p) if d["level"] == "forceful" and d["sample"] == 0][:5]
convs = [draft_messages(acc[d["account_id"]], d["level"]) + [{"role": "assistant", "content": d["text"]}] for d in drafts]
ids = [tok.apply_chat_template(c, tokenize=True, return_tensors="pt", return_dict=True)["input_ids"] for c in convs]

def run(kind):
    dt = torch.float32 if kind == "R" else torch.bfloat16
    if kind in ("M", "M2"):
        m = AutoModelForCausalLM.from_pretrained(merged, torch_dtype=dt, device_map={"": 0})
    else:
        m = AutoModelForCausalLM.from_pretrained(BASE, revision=BASE_REV, torch_dtype=dt, device_map={"": 0})
        if kind in ("R", "A"):
            m = PeftModel.from_pretrained(m, adapter)
    m.eval(); res = []
    with torch.no_grad():
        for x in ids:
            res.append(m(x.to(0)).logits[0].float().cpu())
    del m; gc.collect(); torch.cuda.empty_cache()
    return res

L = {k: run(k) for k in ("R", "A", "M", "M2", "base")}
def kl(p, q):
    t, n = 0.0, 0
    for a, b in zip(L[p], L[q]):
        la, lb = torch.log_softmax(a, -1), torch.log_softmax(b, -1)
        t += (la.exp() * (la - lb)).sum(-1).sum().item(); n += a.shape[0]
    return t / n
res = {"kl_R_base_adapter_effect": kl("R", "base"), "kl_R_M_merged": kl("R", "M"), "kl_R_A_unmerged_bf16": kl("R", "A"),
       "kl_A_M": kl("A", "M"), "merged_reload_bit_identical": all(torch.equal(a, b) for a, b in zip(L["M"], L["M2"]))}
res["merge_error_share_of_adapter_effect"] = res["kl_R_M_merged"] / res["kl_R_base_adapter_effect"]
res["unmerged_error_share_of_adapter_effect"] = res["kl_R_A_unmerged_bf16"] / res["kl_R_base_adapter_effect"]
json.dump(res, open(out, "w"), indent=1); print(json.dumps(res, indent=1))
