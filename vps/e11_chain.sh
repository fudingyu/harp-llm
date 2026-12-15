#!/bin/bash
# 实验 11 链:三臂训练 + 评测(2026-12-13,预注册 PREREG-E11-LOOPDEPTH-2026-12-13.md)
set -x
cd /root/harpll_cot_env || exit 1
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p out_e11

# G0(结构恒等门禁)
python -m harpll.loopdepth --g0 data/pilot_v8 --n 2 --dtype bfloat16 --device cuda \
    > out_e11/g0_gpu.log 2>&1

# A 臂:6 ep + 循环(轮数 {2,3})
python -m harpll.train_e11_loop --arm A --epochs 6 --loop --micro 2 \
    --out-root out_e11 > out_e11/trainA.log 2>&1
python _e11_loop_eval.py --root out_e11/A --tag A --ks 1,2,3,4 \
    > out_e11/evalA.log 2>&1

# C 臂:6 ep,不装循环(同代码路径对照)
python -m harpll.train_e11_loop --arm C --epochs 6 --micro 2 \
    --out-root out_e11 > out_e11/trainC.log 2>&1
python _e11_loop_eval.py --root out_e11/C --tag C --ks 1 --no-loop \
    > out_e11/evalC.log 2>&1

# B 臂:12 ep,不装循环(训练算力对齐)
python -m harpll.train_e11_loop --arm B --epochs 12 --micro 2 \
    --out-root out_e11 > out_e11/trainB.log 2>&1
python _e11_loop_eval.py --root out_e11/B --tag B --ks 1 --no-loop \
    > out_e11/evalB.log 2>&1

touch out_e11/E11_DONE
