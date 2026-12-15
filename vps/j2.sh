#!/bin/bash
set -x
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python - <<'PY'
import os, torch
a = 0.6
v8 = torch.load("out_g1/seed20261113/F0/F0_lora.pt", map_location="cpu")
hb = torch.load("out_h/seed20261113/F0/F0_lora.pt", map_location="cpu")
out = {k: (a*v8[k].float() + (1-a)*hb[k].float()).to(v8[k].dtype) for k in v8 if k in hb}
d = "out_j/seed20261113/F0"
os.makedirs(d, exist_ok=True)
torch.save(out, os.path.join(d, "F0_lora.pt"))
print("exported", len(out), "tensors alpha=", a)
PY
touch out_j/J2_EXPORT_DONE

python -m harpll.s0_diag --root out_j --seed 20261113 --temps 1.0 --k 64 \
  --out out_j/s0diag_j.json > out_j/j2_cot.log 2>&1
python -m harpll.t3_eval --root out_j --seed 20261113 --passk 64 \
  --out out_j/t3eval_j.json > out_j/j2_t3.log 2>&1
python -m harpll.cot_eval_extra --root out_j --seed 20261113 \
  --splits iid_val,iid_test,ood_comp,counterfactual \
  --gen-batch 16 --out out_j/guard_j.json > out_j/j2_guard.log 2>&1
touch out_j/J2_DONE
