#!/bin/bash
# D2:同秩(r32)插值 W = a*D1 + (1-a)*init32(init32 与 BEST 逐位等价)
# 用法:bash vps/d2_chain.sh 0.8 0.6
set -x
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HARP_LORA_R=32
mkdir -p out_d

for a in "$@"; do
  n=$(python -c "print(int(round(float('$a')*100)))")
  python - "$a" "a$n" <<'PY'
import os, sys, torch
a = float(sys.argv[1]); tag = sys.argv[2]
base = torch.load("out_d/init32/seed20261113/F0/F0_lora.pt", map_location="cpu")
d1 = torch.load("out_d/d1/seed20261113/F0/F0_lora.pt", map_location="cpu")
out = {k: (a*d1[k].float() + (1-a)*base[k].float()).to(base[k].dtype)
       for k in base if k in d1}
d = f"out_d/{tag}/seed20261113/F0"
os.makedirs(d, exist_ok=True)
torch.save(out, os.path.join(d, "F0_lora.pt"))
print("exported", d, len(out))
PY
  python -m harpll.t3_eval --root out_d/a$n --seed 20261113 \
    --out out_d/a${n}_t3.json > out_d/a${n}_eval.log 2>&1
done
echo D2_ALL_DONE
