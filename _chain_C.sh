#!/bin/bash
# 等 T 臂训练结束,再串行启动 C 臂(并行会 OOM:两臂各 ~11.4GB,卡只有 23.5GB)
cd /root/harpll_cot_env
echo "chain_C started at $(date)" >> /root/harpll_cot_env/out_dt/chain_C.log
while pgrep -f "o1_cot --data data/mix_DT" > /dev/null; do
  sleep 60
done
echo "T finished at $(date), starting C" >> /root/harpll_cot_env/out_dt/chain_C.log
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -u -m harpll.o1_cot --data data/mix_DC --out out_dt/C \
  --conditions F0 --seeds 20261113 --epochs 6 --ctx 2048 --probe-every 0 \
  --gen-batch 4 --micro-batch 1 >> /root/harpll_cot_env/out_dt/train_C.log 2>&1
echo "CHAIN_C_DONE $(date)" >> /root/harpll_cot_env/out_dt/chain_C.log
