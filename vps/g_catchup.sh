#!/bin/bash
# G 轮串行补跑(等 G2_G1_DONE 后启动;一次只跑一个,避免 OOM)
set -x
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

while [ ! -f out_g/G2_G1_DONE ]; do sleep 60; done

# 1) u100 快照三分支 + pass@64
mkdir -p out_g1u100/seed20261113/F0
cp out_g1/seed20261113/snap/u100.pt out_g1u100/seed20261113/F0/F0_lora.pt
python -m harpll.t3_eval --root out_g1u100 --seed 20261113 --passk 64 \
  --out out_g/g1u100_t3eval.json > out_g/g1u100_t3eval.log 2>&1
touch out_g/CATCH1_DONE

# 2) F2 CoT 双口径
python -m harpll.s0_diag --root out_f2 --temps 1.0 --k 64 \
  --out out_g/s0diag_f2.json > out_g/s0diag_f2.log 2>&1
touch out_g/CATCH2_DONE

# 3) F2 T4 保留
python -m harpll.passk --ckpt-name out_f2 --seed 20261113 --pools t4comp \
  --out out_g/passk_t4_f2.json > out_g/passk_t4_f2.log 2>&1
touch out_g/CATCH3_DONE

# 4) F2 三分支 greedy(pass@64 已有 ood_len/ood_len2;跳过 ood_len3 pass@k)
python -m harpll.t3_eval --root out_f2 --seed 20261113 \
  --out out_g/f2_t3eval.json > out_g/f2_t3eval.log 2>&1
touch out_g/CATCH4_DONE
