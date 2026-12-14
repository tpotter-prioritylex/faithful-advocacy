"""Norms of an adapter's LoRA B matrices (zero at initialization), to confirm training moved the weights.
python check_adapter.py <adapter_dir> [...]"""
import sys, json
from safetensors.torch import load_file
for d in sys.argv[1:]:
    t = load_file(d + "/adapter_model.safetensors")
    b = [v.float().norm().item() for k, v in t.items() if "lora_B" in k]
    print(json.dumps({"adapter": d, "lora_B_tensors": len(b), "nonzero": sum(x > 0 for x in b), "mean_norm": sum(b) / len(b)}))
