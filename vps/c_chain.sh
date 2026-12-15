#!/bin/bash
# C 轮:MLM-U(k=3)从 BEST 出发,同 M 轮 b2 配方;再同秩插值 0.8/0.6
set -x
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p out_c

python -m harpll.train_b_sft --data data/bsft2 --replay-data data/pilot_v8 \
  --init-root out_k/best --out-root out_c/c1 \
  --seed 20261113 --epochs 1 --lr 1e-5 --mix 0.3 --mlmu-k 3 \
  > out_c/c1_train.log 2>&1
touch out_c/C1_TRAIN_DONE

python -m harpll.t3_eval --root out_c/c1 --seed 20261113 \
  --out out_c/c1_t3.json > out_c/c1_eval.log 2>&1
touch out_c/C1_EVAL_DONE

for a in 0.8 0.6; do
  n=$(python -c "print(int(round(float('$a')*100)))")
  python - out_c/c1 out_k/best "$a" "c$n" <<'PY'
import os, sys, torch
src, base_root, a, tag = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
src_sd = torch.load(os.path.join(src, "seed20261113/F0/F0_lora.pt"), map_location="cpu")
base = torch.load(os.path.join(base_root, "seed20261113/F0/F0_lora.pt"), map_location="cpu")
out = {k: (a*src_sd[k].float() + (1-a)*base[k].float()).to(base[k].dtype)
       for k in base if k in src_sd}
d = f"out_c/{tag}/seed20261113/F0"
os.makedirs(d, exist_ok=True)
torch.save(out, os.path.join(d, "F0_lora.pt"))
print("exported", d, len(out))
PY
  python -m harpll.t3_eval --root out_c/c${n} --seed 20261113 \
    --out out_c/c${n}_t3.json > out_c/c${n}_eval.log 2>&1
done
echo C_ALL_DONE
