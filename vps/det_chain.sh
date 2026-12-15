#!/bin/bash
# 高绕行混训(2026-12-04 第二批)
#
# §31 发现:M50 的深带提升全在 gate(0.94)和 corridor(0.35),
#   rooms 停在 0.06 一步没动。根因是训练集 rooms 的 detour 中位 2,
#   而深带 rooms 是 10-14。生成器在 16-22 网格上只有 1.6% 能造出高 detour 题。
#
# 本实验:加入 data/detour_train(1000 题,rooms+corridor,detour>=8,topt 36-50),
#   与 M50 的配方混合。
#
#   D50: pilot_v8(3659) + long_train(1500) + detour_train(1000) = 6159 行
#   对照:M50 已有的 0.56/0.52/0.44
#
# 判据:rooms 从 0.06 跳到 0.4+ => 绕行量是独立维度,第二个杠杆找到了
#        rooms 仍 <=0.15  => 绕行不是瓶颈
set -e
cd /root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p out_det

echo "=== 构造 D50 ==="
python - <<'PYEOF'
import json, os
def load(p): return [json.loads(l) for l in open(p, encoding='utf-8')]
short = load('data/pilot_v8/samples.jsonl')
long_ = load('data/long_train/samples.jsonl')
det   = load('data/detour_train/samples.jsonl')
out = short + long_ + det
d='data/mix_D50'; os.makedirs(d, exist_ok=True)
with open(os.path.join(d,'samples.jsonl'),'w',encoding='utf-8') as f:
    for r in out: f.write(json.dumps(r,ensure_ascii=False)+'\n')
nl=sum(1 for r in out if r.get('meta',{}).get('longtrain'))
print(f'[mix] D50: total={len(out)} long={nl} det={len(det)} short={len(short)}')
PYEOF

echo "=== D50 训练 6 ep ==="
python -m harpll.o1_cot --data data/mix_D50 --out out_det/D50 \
    --conditions F0 --seeds 20261113 --epochs 6 --ctx 2048 \
    --probe-every 0 --gen-batch 4 --micro-batch 1 \
    > out_det/D50_train.log 2>&1
python -m harpll.t3_eval --root out_det/D50 --seed 20261113 \
    --out out_det/D50_t3.json > out_det/D50_eval.log 2>&1
python -m harpll.derail_probe --root out_det/D50 --data data/ood_len3 \
    --split ood_len3 --out out_det/D50_derail.json > out_det/D50_d.log 2>&1

echo "=== DET DONE ==="
