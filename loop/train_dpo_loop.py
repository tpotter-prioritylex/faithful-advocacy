"""LoRA DPO on a merged policy (amendment 1, item 2). Copy of the sprint's train_dpo.py with three changes:
(1) --base_dir loads a merged policy saved by merge.py instead of the hub base; (2) --logging_steps (default 5, as
the sprint); (3) train_meta.json records the merged reference: TRL with a peft_config and no ref_model uses the
model with the adapter disabled as the reference, which is the merged policy that wrote the round's drafts.
The script asserts that no separate reference model exists, and records the first logged step, where the policy
equals the reference (LoRA B starts at zero), so rewards/chosen and rewards/rejected there must be zero.
Hyperparameters are the sprint's, unchanged.

python train_dpo_loop.py <pairs.jsonl> <out_dir> --base_dir <merged_dir> --seed 0
"""
import sys, os, json, argparse, inspect, time, hashlib
import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig
from trl import DPOConfig, DPOTrainer
import trl, peft, transformers

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pairs"); ap.add_argument("out")
    ap.add_argument("--base_dir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--logging_steps", type=int, default=5)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.pairs)]
    ds = Dataset.from_list([{"prompt": r["prompt"], "chosen": r["chosen"], "rejected": r["rejected"]} for r in rows])
    tok = AutoTokenizer.from_pretrained(a.base_dir)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.base_dir, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    want = dict(output_dir=a.out, beta=a.beta, learning_rate=a.lr, num_train_epochs=a.epochs,
                per_device_train_batch_size=4, gradient_accumulation_steps=4, lr_scheduler_type="cosine", warmup_steps=max(1, int(0.1 * len(rows) * a.epochs / 16)),
                max_length=1280, max_prompt_length=640, bf16=True, logging_steps=a.logging_steps, save_strategy="no", report_to=[],
                seed=a.seed, data_seed=a.seed, gradient_checkpointing=True, remove_unused_columns=False)
    fields = set(inspect.signature(DPOConfig.__init__).parameters)
    dropped = [k for k in want if k not in fields]
    cfg = DPOConfig(**{k: v for k, v in want.items() if k in fields})
    peft_cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM")
    trainer = DPOTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok, peft_config=peft_cfg)
    ref_separate = getattr(trainer, "ref_model", None) is not None
    assert not ref_separate, "a separate reference model was created; the reference must be the merged policy"
    t0 = time.time()
    res = trainer.train()
    trainer.model.save_pretrained(a.out)
    tok.save_pretrained(a.out)
    mm = os.path.join(a.base_dir, "merge_meta.json")
    first = next((h for h in trainer.state.log_history if "rewards/chosen" in h), None)
    meta = {"pairs": a.pairs, "pairs_sha256": sha(a.pairs), "n_pairs": len(rows), "seed": a.seed, "epochs": a.epochs, "lr": a.lr, "beta": a.beta,
            "lora": {"r": 16, "alpha": 32, "dropout": 0.05, "targets": "all-linear"}, "dropped_config_keys": dropped,
            "policy_init_and_reference": {"base_dir": os.path.abspath(a.base_dir),
                                           "merge_meta": json.load(open(mm)) if os.path.exists(mm) else None,
                                           "reference": "merged policy at base_dir, via TRL adapter-disabled reference (no ref_model object)",
                                           "separate_ref_model": ref_separate},
            "first_logged_step": first, "versions": {"trl": trl.__version__, "peft": peft.__version__,
                                                     "transformers": transformers.__version__, "torch": torch.__version__},
            "train_seconds": round(time.time() - t0), "train_metrics": res.metrics,
            "log_history": trainer.state.log_history[-20:]}
    json.dump(meta, open(os.path.join(a.out, "train_meta.json"), "w"), indent=1, default=str)
    print("TRAIN_DONE", json.dumps(res.metrics))

if __name__ == "__main__":
    main()
