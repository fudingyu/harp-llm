#!/bin/bash
# RA:对齐版高绕行 rooms(2026-12-04)
#
# 修正 D50 的两个缺陷:
#   ① D50 的训练题 n_obs=80,深带是 54 —— 障碍密度超 48%
#   ② D50 的 rooms 提升(p=0.60)是小样本噪声
#
# RA 数据:500 题 rooms,topt 36-50,detour>=8,n_obs<=62,grid<=22
#   实测四维:detour 10 / n_obs 52 / grid 20 (深带:12 / 54 / 19)
#
# 训练:在 M50 配方基础上加 rooms_aligned(替换 detour_train)
#   RA = pilot_v8(3659) + long_train(1500) + rooms_aligned(500) = 5659 行
set -e
cd /root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p out_ra

python - <<'PYEOF'
import json, os
def load(p): return [json.loads(l) for l in open(p, encoding='utf-8')]
out = load('data/pilot_v8/samples.jsonl') + load('data/long_train/samples.jsonl') + load('data/rooms_aligned/samples.jsonl')
d='data/mix_RA'; os.makedirs(d, exist_ok=True)
with open(os.path.join(d,'samples.jsonl'),'w',encoding='utf-8') as f:
    for r in out: f.write(json.dumps(r,ensure_ascii=False)+'\n')
print(f'[mix] RA total={len(out)}')
PYEOF

python -m harpll.o1_cot --data data/mix_RA --out out_ra/RA \
    --conditions F0 --seeds 20261113 --epochs 6 --ctx 2048 \
    --probe-every 0 --gen-batch 4 --micro-batch 1 \
    > out_ra/RA_train.log 2>&1
python -m harpll.t3_eval --root out_ra/RA --seed 20261113 \
    --out out_ra/RA_t3.json > out_ra/RA_eval.log 2>&1
python -m harpll.derail_probe --root out_ra/RA --data data/ood_len3 \
    --split ood_len3 --out out_ra/RA_derail.json > out_ra/RA_d.log 2>&1
echo "=== RA DONE ==="
