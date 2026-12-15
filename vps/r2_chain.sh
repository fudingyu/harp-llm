#!/bin/bash
# B-2 重跑(§9.5 实验 1):提高格式可学性,过"带内 ≥0.50"门
# 诊断依据:docs/DEEP-BAND-DIAGNOSIS-2026-12-03.md §9
# 原 v8r 12ep 带内仅 0.44(未过门),熵 0.42-0.47(拟合明显不足)
# 本跑:20 ep,同 lr;若带内 >=0.50 则过门,再看 m60 深带
set -x
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HARP_LORA_R=16
mkdir -p out_r2

# v8r2 = v8 等价物,20 ep(原 12 ep)
python -m harpll.train_b_sft --data data/pilot_v8 --replay-data data/pilot_v8 \
  --init-root none --out-root out_r2/v8r2 --rel-format \
  --seed 20261113 --epochs 20 --lr 1e-4 --mix 0 \
  > out_r2/v8r2_train.log 2>&1 || { echo V8R2_FAIL; exit 1; }
touch out_r2/V8R2_TRAIN_DONE

python -m harpll.t3_eval --root out_r2/v8r2 --seed 20261113 --rel-format \
  --out out_r2/v8r2_t3.json > out_r2/v8r2_eval.log 2>&1
touch out_r2/V8R2_EVAL_DONE

# 若带内 <0.50,后面不用跑了
python - <<'PY'
import json, sys
d = json.load(open('out_r2/v8r2_t3.json'))
r0 = d['rows'][0]
if r0['success'] < 0.50:
    print('GATE_FAIL in-band=%.2f' % r0['success'])
    sys.exit(3)
print('GATE_PASS in-band=%.2f' % r0['success'])
PY
if [ $? -ne 0 ]; then echo V8R2_GATE_FAIL; exit 2; fi
touch out_r2/V8R2_GATE_PASS

# Br2 = A* 全轨迹 SFT(同 K2-B 配方)
python -m harpll.train_b_sft --data data/bsft2 --replay-data data/pilot_v8 \
  --init-root out_r2/v8r2 --out-root out_r2/br2 --rel-format \
  --seed 20261113 --epochs 1 --lr 1e-5 --mix 0.3 \
  > out_r2/br2_train.log 2>&1 || { echo BR2_FAIL; exit 1; }
touch out_r2/BR2_TRAIN_DONE

python -m harpll.t3_eval --root out_r2/br2 --seed 20261113 --rel-format \
  --out out_r2/br2_t3.json > out_r2/br2_eval.log 2>&1
touch out_r2/BR2_EVAL_DONE

# m60 = 0.6*Br2 + 0.4*v8r2
python - out_r2/br2 out_r2/v8r2 0.6 <<'PY'
import os, sys, torch
src, base_root, a = sys.argv[1], sys.argv[2], float(sys.argv[3])
src_sd = torch.load(os.path.join(src, "seed20261113/F0/F0_lora.pt"), map_location="cpu")
base = torch.load(os.path.join(base_root, "seed20261113/F0/F0_lora.pt"), map_location="cpu")
out = {k: (a*src_sd[k].float() + (1-a)*base[k].float()).to(base[k].dtype)
       for k in base if k in src_sd}
d = "out_r2/m60b/seed20261113/F0"
os.makedirs(d, exist_ok=True)
torch.save(out, os.path.join(d, "F0_lora.pt"))
print("exported", d, len(out))
PY
python -m harpll.t3_eval --root out_r2/m60b --seed 20261113 --rel-format \
  --out out_r2/m60b_t3.json > out_r2/m60b_eval.log 2>&1
touch out_r2/M60B_EVAL_DONE

echo R2_ALL_DONE
