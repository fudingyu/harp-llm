#!/bin/bash
# K4: 导出 B×a06 α=0.6 最优权重 -> 双通道验证
set -x
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

while pgrep -f "t2l_interp --seed 20261113 --v8 out_j" > /dev/null; do sleep 30; done

python - <<'PY'
import os, torch
a = 0.6
base = torch.load("out_j/seed20261113/F0/F0_lora.pt", map_location="cpu")
bsft = torch.load("out_k/b_a06/seed20261113/F0/F0_lora.pt", map_location="cpu")
out = {k: (a*base[k].float() + (1-a)*bsft[k].float()).to(base[k].dtype)
       for k in base if k in bsft}
d = "out_k/best/seed20261113/F0"
os.makedirs(d, exist_ok=True)
torch.save(out, os.path.join(d, "F0_lora.pt"))
print("exported", len(out), "alpha=0.6")
PY
touch out_k/K4_EXPORT_DONE

python -m harpll.s0_diag --root out_k/best --seed 20261113 --temps 1.0 --k 64 \
  --out out_k/best_cot.json > out_k/k4_cot.log 2>&1
python -m harpll.cot_eval_extra --root out_k/best --seed 20261113 \
  --splits iid_val,iid_test,ood_comp,counterfactual \
  --gen-batch 16 --out out_k/best_guard.json > out_k/k4_guard.log 2>&1
touch out_k/K4_DONE
