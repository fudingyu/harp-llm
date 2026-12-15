#!/bin/bash
# M2: B2(A* SFT on bsft2, 起点 a06) -> 插值 β -> 三带 greedy
set -x
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p out_m

python -m harpll.train_b_sft --data data/bsft2 --init-root out_j \
  --out-root out_m/b2 --seed 20261113 --epochs 1 > out_m/m2_train.log 2>&1
touch out_m/M2_TRAIN_DONE

# 插值 β:W = β*a06 + (1-β)*B2
for b in 0.8 0.6; do
python - <<PY
import os, torch
beta = float("$b")
base = torch.load("out_j/seed20261113/F0/F0_lora.pt", map_location="cpu")
b2 = torch.load("out_m/b2/seed20261113/F0/F0_lora.pt", map_location="cpu")
out = {k: (beta*base[k].float() + (1-beta)*b2[k].float()).to(base[k].dtype)
       for k in base if k in b2}
d = f"out_m/beta{int(beta*100):02d}/seed20261113/F0"
os.makedirs(d, exist_ok=True)
torch.save(out, os.path.join(d, "F0_lora.pt"))
print("exported", d, len(out))
PY
done
touch out_m/M2_INTERP_DONE

for r in b2 beta80 beta60; do
  python -m harpll.t3_eval --root out_m/$r --seed 20261113 \
    --out out_m/${r}_t3.json > out_m/m2_eval_$r.log 2>&1
done
touch out_m/M2_GREEDY_DONE

# 中段 31-40 补测(L 轮未完成):BEST 的 k=32 池
python -m harpll.sample_pool --root out_k/best --seed 20261113 --k 32 \
  --splits ood_len2 --outdir out_l > out_l/pool2.log 2>&1
python -m harpll.pool_stats --pool out_l/pool_ood_len2.json \
  --out out_l/stats_oodlen2.json --ks 1,2,4,8,16,32 >> out_l/pool2.log 2>&1
python -m harpll.consensus_eval --pool out_l/pool_ood_len2.json \
  --out out_l/cons_oodlen2.json >> out_l/pool2.log 2>&1
touch out_l/L2_DONE
