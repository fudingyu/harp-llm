#!/bin/bash
# 4B 第二阶段:S2(A* SFT from S1z, lr1e-5, 同 K2-B 配方) -> S3 同秩插值 0.8/0.6
# 用法:bash vps/b2_chain4.sh [S1z 目录名,默认 s1z]
set -x
SRC=${1:-s1z}
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-4B-ms
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HARP_LORA_R=16
export HARP_EVAL_CHUNK=4
mkdir -p out_4b

python -m harpll.train_b_sft --data data/bsft2 --replay-data data/pilot_v8 \
  --init-root out_4b/$SRC --out-root out_4b/s2$SRC \
  --seed 20261113 --epochs 1 --lr 1e-5 --mix 0.3 \
  > out_4b/s2${SRC}_train.log 2>&1 || { echo S2_TRAIN_FAIL; exit 1; }
touch out_4b/S2${SRC}_TRAIN_DONE

python -m harpll.t3_eval --root out_4b/s2$SRC --seed 20261113 \
  --out out_4b/s2${SRC}_t3.json > out_4b/s2${SRC}_eval.log 2>&1
touch out_4b/S2${SRC}_EVAL_DONE

for a in 0.8 0.6; do
  n=$(python -c "print(int(round(float('$a')*100)))")
  python - out_4b/s2$SRC out_4b/$SRC "$a" <<'PY'
import os, sys, torch
src, base_root, a = sys.argv[1], sys.argv[2], float(sys.argv[3])
src_sd = torch.load(os.path.join(src, "seed20261113/F0/F0_lora.pt"), map_location="cpu")
base = torch.load(os.path.join(base_root, "seed20261113/F0/F0_lora.pt"), map_location="cpu")
out = {k: (a*src_sd[k].float() + (1-a)*base[k].float()).to(base[k].dtype)
       for k in base if k in src_sd}
d = f"out_4b/m{int(round(a*100))}/seed20261113/F0"
os.makedirs(d, exist_ok=True)
torch.save(out, os.path.join(d, "F0_lora.pt"))
print("exported", d, len(out))
PY
  python -m harpll.t3_eval --root out_4b/m$n --seed 20261113 \
    --out out_4b/m${n}_t3.json > out_4b/m${n}_eval.log 2>&1
done
echo B4S2_ALL_DONE
