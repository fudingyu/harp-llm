#!/bin/bash
# d_r64 评测波补跑（r64 ckpt 需 --lora-rank 64；在链 DONE 后 GPU 空闲时跑）
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
NAME=d_r64
mkdir -p out_${NAME}_extra
python -m harpll.cot_eval_extra --root out_$NAME --cond F0 --data data/pilot_v8 \
  --seeds 20261113,20261114,20261115 --splits ood_len --families T1 --max-new 640 \
  --gen-batch 16 --diag --lora-rank 64 \
  --out out_${NAME}_extra/extra_len640.json > eval_${NAME}_len.log 2>&1 &
python -m harpll.cot_eval_extra --root out_$NAME --cond F0 --data data/pilot_v8 \
  --seeds 20261113,20261114,20261115 --splits ood_style --families T1 --max-new 220 \
  --gen-batch 16 --lora-rank 64 \
  --out out_${NAME}_extra/extra_style.json > eval_${NAME}_style.log 2>&1 &
for S in 20261113 20261114 20261115; do
  python -m harpll.t1_value filter --root out_$NAME --data data/pilot_v8 --seed $S \
    --splits ood_len,ood_comp --dir out_${NAME}_rollout_$S --dump --gate-rollout \
    --lora-rank 64 > eval_${NAME}_ro_$S.log 2>&1 &
done
wait
echo "=== reeval rc check ===" >> d_chain.log
for f in eval_${NAME}_len.log eval_${NAME}_style.log eval_${NAME}_ro_20261113.log; do
  if grep -q "Error\|Traceback" $f; then echo "REEVAL_ERROR in $f" >> d_chain.log; tail -3 $f >> d_chain.log; fi
done
ls out_${NAME}_extra/ out_${NAME}_rollout_*/filter_actions.json >> d_chain.log 2>&1
echo REEVAL_DONE > D_REEVAL_DONE
