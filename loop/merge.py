"""Merge a LoRA adapter into a base and save the merged policy (amendment 1, item 2).

python merge.py <base: BASE or merged dir> <adapter_dir> <out_dir>
The base is loaded in float32, the adapter merged with PEFT merge_and_unload, and the result cast once to bfloat16
and saved. The tokenizer and chat template are those of the pinned base revision. merge_meta.json records the
inputs, their hashes, package versions and the hash of every saved weight shard.
"""
import sys, os, json, hashlib, glob, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import peft, transformers

BASE = "allenai/Olmo-3-7B-Instruct-SFT"
BASE_REV = "e1452fc572d51966ff4aaeb25118b891eb93e549"

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()

def main():
    base, adapter, out = sys.argv[1:4]
    t0 = time.time()
    kw = dict(revision=BASE_REV) if base == "BASE" else {}
    src = BASE if base == "BASE" else base
    model = AutoModelForCausalLM.from_pretrained(src, torch_dtype=torch.float32, device_map={"": 0}, **kw)
    model = PeftModel.from_pretrained(model, adapter)
    model = model.merge_and_unload()
    model = model.to(torch.bfloat16)
    model.config.torch_dtype = torch.bfloat16
    os.makedirs(out, exist_ok=True)
    # transformers 5 refuses to save the base's own generation_config (temperature and top_p without do_sample).
    # Save a blank one, then overwrite it with the source's generation_config.json verbatim. Sampling in the loop
    # always passes explicit vLLM SamplingParams, so this file does not change any draft or score.
    from transformers import GenerationConfig
    import shutil
    from huggingface_hub import hf_hub_download
    model.generation_config = GenerationConfig()
    model.save_pretrained(out, safe_serialization=True)
    gsrc = hf_hub_download(BASE, "generation_config.json", revision=BASE_REV) if base == "BASE" else os.path.join(base, "generation_config.json")
    shutil.copyfile(gsrc, os.path.join(out, "generation_config.json"))
    AutoTokenizer.from_pretrained(BASE, revision=BASE_REV).save_pretrained(out)
    parent = None
    if base != "BASE" and os.path.exists(os.path.join(base, "merge_meta.json")):
        parent = json.load(open(os.path.join(base, "merge_meta.json")))
    meta = {"base": src, "base_revision": BASE_REV if base == "BASE" else None, "parent_merge": parent,
            "adapter": adapter, "adapter_sha256": sha(os.path.join(adapter, "adapter_model.safetensors")),
            "merge_dtype": "float32, cast once to bfloat16", "peft": peft.__version__, "transformers": transformers.__version__,
            "torch": torch.__version__, "seconds": round(time.time() - t0),
            "shards": {os.path.basename(p): sha(p) for p in sorted(glob.glob(os.path.join(out, "*.safetensors")))}}
    json.dump(meta, open(os.path.join(out, "merge_meta.json"), "w"), indent=1)
    print("MERGE_DONE", out, json.dumps(meta["shards"]))

if __name__ == "__main__":
    main()
