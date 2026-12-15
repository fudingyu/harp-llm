#!/bin/bash
# §9.5 实验 2:位置抖动(不依赖 oracle)
# 依据:docs/DEEP-BAND-DIAGNOSIS-2026-12-03.md §9.5、docs/LIT-DEEP-BAND-2026-12-03.md §2.1
# 假设:后段 hazard 跳 3 倍是因为 "第k步" 的 k 超出训练分布(arXiv:2607.18759)
# 做法:训练时给步号加随机偏移(每 epoch 重抽),推理不变
set -x
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HARP_LORA_R=16
mkdir -p out_j

# j1: tail 模式(k0=5 保留前 5 步锚点),jitter 12
python -m harpll.train_posjitter --data data/pilot_v8 --out-root out_j/j1 \
  --seed 20261113 --epochs 12 --lr 1e-4 --jitter 12 --mode tail --k0 5 \
  > out_j/j1_train.log 2>&1 || { echo J1_FAIL; exit 1; }
touch out_j/J1_TRAIN_DONE

python -m harpll.t3_eval --root out_j/j1 --seed 20261113 \
  --out out_j/j1_t3.json > out_j/j1_eval.log 2>&1
touch out_j/J1_EVAL_DONE

echo J_ALL_DONE

# 附加:脱轨探针(测后段 hazard 是否掉回 1.2%)
python -m harpll.derail_probe --root out_j/j1 --seed 20261113 \
  --data data/ood_len3 --split ood_len3 \
  --out out_j/j1_derail.json > out_j/j1_derail.log 2>&1
touch out_j/J1_DERAIL_DONE
echo J_PROBE_DONE
