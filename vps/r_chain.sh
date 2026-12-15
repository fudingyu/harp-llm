#!/bin/bash
# B-2:相对索引格式(步骤行 "还剩 d 步" 代替 "第k步"),整链重训 + 插值
# 注意:d 来自 BFS,属 oracle 辅助输入,读数与"纯模型能力"分线报告
set -x
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HARP_LORA_R=16
mkdir -p out_r

# 1) v8r = v8 等价物(同 v8 配方:12 ep / lr 1e-4),只是换行格式
python -m harpll.train_b_sft --data data/pilot_v8 --replay-data data/pilot_v8 \
  --init-root none --out-root out_r/v8r --rel-format \
  --seed 20261113 --epochs 12 --lr 1e-4 --mix 0 \
  > out_r/v8r_train.log 2>&1 || { echo V8R_FAIL; exit 1; }
touch out_r/V8R_TRAIN_DONE

python -m harpll.t3_eval --root out_r/v8r --seed 20261113 --rel-format \
  --out out_r/v8r_t3.json > out_r/v8r_eval.log 2>&1
touch out_r/V8R_EVAL_DONE

# 2) Br = A* 全轨迹 SFT(同 K2-B 配方:1 ep / lr 1e-5 / mix 0.3)
python -m harpll.train_b_sft --data data/bsft2 --replay-data data/pilot_v8 \
  --init-root out_r/v8r --out-root out_r/br --rel-format \
  --seed 20261113 --epochs 1 --lr 1e-5 --mix 0.3 \
  > out_r/br_train.log 2>&1 || { echo BR_FAIL; exit 1; }
touch out_r/BR_TRAIN_DONE

python -m harpll.t3_eval --root out_r/br --seed 20261113 --rel-format \
  --out out_r/br_t3.json > out_r/br_eval.log 2>&1
touch out_r/BR_EVAL_DONE

# 3) 插值 0.6(Br × v8r)
python - out_r/br out_r/v8r 0.6 <<'PY'
import os, sys, torch
src, base_root, a = sys.argv[1], sys.argv[2], float(sys.argv[3])
src_sd = torch.load(os.path.join(src, "seed20261113/F0/F0_lora.pt"), map_location="cpu")
base = torch.load(os.path.join(base_root, "seed20261113/F0/F0_lora.pt"), map_location="cpu")
out = {k: (a*src_sd[k].float() + (1-a)*base[k].float()).to(base[k].dtype)
       for k in base if k in src_sd}
d = "out_r/m60/seed20261113/F0"
os.makedirs(d, exist_ok=True)
torch.save(out, os.path.join(d, "F0_lora.pt"))
print("exported", d, len(out))
PY
python -m harpll.t3_eval --root out_r/m60 --seed 20261113 --rel-format \
  --out out_r/m60_t3.json > out_r/m60_eval.log 2>&1
touch out_r/M60_EVAL_DONE

echo BR_ALL_DONE
