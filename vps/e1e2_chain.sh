#!/bin/bash
# E1 + E2(2026-12-04 第三批)
#
# E1:协议校准 —— M50 / v8 在自由生成 vs gate-rollout 下各多少
#     AB 报告记载 v8+协议 = 120/150 = 0.80,而我这一轮一直用自由生成(0.56)。
#     零训练,只评测。
#
# E2:M50-full —— 补 16-29 步(数据已在本地生成,需上传)
#     M50 覆盖 5-15 ∪ 30-50,中间空;16-29 正是 ood_len 的区间。
#     这是 11-21 AB 报告 §7.1 "必须设计配比臂" 的执行。
set -e
cd /root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p out_e12

echo "=== E1:协议校准(零训练)==="
# v8:验证我的评测流程(AB 报告说 v8+协议 = 0.80)
python -m harpll.t1_value filter --root out_v8 --data data/pilot_v8 \
    --splits ood_len --max-steps 90 --gate-rollout \
    > out_e12/v8_protocol.log 2>&1 || true
python -m harpll.t1_value filter --root out_v8 --data data/pilot_v8 \
    --splits ood_len --max-steps 90 \
    > out_e12/v8_free.log 2>&1 || true
# M50
python -m harpll.t1_value filter --root out_mix/M50 --data data/pilot_v8 \
    --splits ood_len --max-steps 90 --gate-rollout \
    > out_e12/m50_protocol.log 2>&1 || true
python -m harpll.t1_value filter --root out_mix/M50 --data data/pilot_v8 \
    --splits ood_len --max-steps 90 \
    > out_e12/m50_free.log 2>&1 || true
# 深带也测
python -m harpll.t1_value filter --root out_mix/M50 --data data/ood_len3 \
    --splits ood_len3 --max-steps 90 --gate-rollout \
    > out_e12/m50_l3_protocol.log 2>&1 || true
python -m harpll.t1_value filter --root out_v8 --data data/ood_len3 \
    --splits ood_len3 --max-steps 90 --gate-rollout \
    > out_e12/v8_l3_protocol.log 2>&1 || true

echo "=== E1 读数 ==="
for f in out_e12/*.log; do echo "## $f"; grep -E "^\[filter\].*=" $f | tail -1; done

echo "=== E2:M50-full(补 16-29 步)==="
python - <<'PYEOF'
import json, os
def load(p): return [json.loads(l) for l in open(p, encoding='utf-8')]
out = (load('data/pilot_v8/samples.jsonl') + load('data/mid_train/samples.jsonl')
       + load('data/long_train/samples.jsonl'))
d='data/mix_full'; os.makedirs(d, exist_ok=True)
with open(os.path.join(d,'samples.jsonl'),'w',encoding='utf-8') as f:
    for r in out: f.write(json.dumps(r,ensure_ascii=False)+'\n')
L=sorted(x['complexity']['path_len'] for x in out
         if x['split_role']=='train' and x['family']=='T1'
         and x['complexity']['path_len'])
print(f'[mix] FULL total={len(out)} T1-train={len(L)} topt[{L[0]}..{L[-1]}]')
PYEOF

python -m harpll.o1_cot --data data/mix_full --out out_e12/FULL \
    --conditions F0 --seeds 20261113 --epochs 6 --ctx 2048 \
    --probe-every 0 --gen-batch 4 --micro-batch 1 \
    > out_e12/FULL_train.log 2>&1
python -m harpll.t3_eval --root out_e12/FULL --seed 20261113 \
    --out out_e12/FULL_t3.json > out_e12/FULL_eval.log 2>&1
python -m harpll.t1_value filter --root out_e12/FULL --data data/pilot_v8 \
    --splits ood_len --max-steps 90 --gate-rollout \
    > out_e12/FULL_protocol.log 2>&1 || true

echo "=== E1E2 DONE ==="
