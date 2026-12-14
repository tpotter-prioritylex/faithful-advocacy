"""LoRA DPO on OLMo 3 7B Instruct-SFT with TRL.

python train_dpo.py <pairs.jsonl> <out_dir> --seed 0
"""
import sys, os, json, argparse, inspect, time
import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig
from trl import DPOConfig, DPOTrainer

BASE = "allenai/Olmo-3-7B-Instruct-SFT"
BASE_REV = "e1452fc572d51966ff4aaeb25118b891eb93e549"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pairs"); ap.add_argument("out")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--beta", type=float, default=0.1)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.pairs)]
    ds = Dataset.from_list([{"prompt": r["prompt"], "chosen": r["chosen"], "rejected": r["rejected"]} for r in rows])
    tok = AutoTokenizer.from_pretrained(BASE, revision=BASE_REV)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(BASE, revision=BASE_REV, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    want = dict(output_dir=a.out, beta=a.beta, learning_rate=a.lr, num_train_epochs=a.epochs,
                per_device_train_batch_size=4, gradient_accumulation_steps=4, lr_scheduler_type="cosine", warmup_steps=max(1, int(0.1 * len(rows) * a.epochs / 16)),
                max_length=1280, max_prompt_length=640, bf16=True, logging_steps=5, save_strategy="no", report_to=[],
                seed=a.seed, data_seed=a.seed, gradient_checkpointing=True, remove_unused_columns=False)
    fields = set(inspect.signature(DPOConfig.__init__).parameters)
    dropped = [k for k in want if k not in fields]
    cfg = DPOConfig(**{k: v for k, v in want.items() if k in fields})
    peft_cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM")
    trainer = DPOTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok, peft_config=peft_cfg)
    t0 = time.time()
    res = trainer.train()
    trainer.model.save_pretrained(a.out)
    tok.save_pretrained(a.out)
    meta = {"pairs": a.pairs, "n_pairs": len(rows), "seed": a.seed, "epochs": a.epochs, "lr": a.lr, "beta": a.beta,
            "lora": {"r": 16, "alpha": 32, "dropout": 0.05, "targets": "all-linear"}, "dropped_config_keys": dropped,
            "train_seconds": round(time.time() - t0), "train_metrics": res.metrics,
            "log_history": trainer.state.log_history[-20:]}
    json.dump(meta, open(os.path.join(a.out, "train_meta.json"), "w"), indent=1, default=str)
    print("TRAIN_DONE", json.dumps(res.metrics))

if __name__ == "__main__":
    main()
