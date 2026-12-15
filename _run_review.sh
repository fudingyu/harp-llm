#!/bin/bash
# 第二意见 §5.1–§5.3 的逐条执行(同一 E10 / M50r 权重,零训练)
set -u
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
export PYTHONIOENCODING=utf-8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
E10=out_e10/R
run() { tag=$1; shift; if [ -f "out_calib/e12_${tag}_deep.json" ]; then echo "[chain] skip $tag"; return; fi
  echo "[chain] === $tag $(date +%T)"; python -u _e12_rollout.py --root $E10 --tag "$tag" --device cuda "$@" 2>&1 \
  | grep --line-buffered -E '^\[e12|Traceback|Error'; }
echo "[chain] start $(date +%F' '%T)"

# §5.1 S1=基线(E12b);S2/S3/S4 = 让模型参与更多,看成功率在哪一步掉下来
run gaptie --rule gap --tie-break model --data-dir data/probe/true
run s2     --rule s2 --data-dir data/probe/true
run s3     --rule s3 --beta 1.0 --data-dir data/probe/true
run s4     --rule s4 --conf 0.9 --data-dir data/probe/true
# §5.5 路线 A 的补步:门类题用状态一致的现算距离(纯 oracle 上界,预期 50/50)
run live   --rule gap --tie-break model --tv-source live --data-dir data/probe/true

# §5.3 修正版 E13-lite(BFS 到终点 + 判据=落在最短路上)
echo "[chain] === e13fix $(date +%T)"
python -u _e13_probe.py --root out_m50r/R --train-data data/mix_M50 --per-problem 6 --steps 400 \
  --out out_calib/e13fix_probe.json --device cuda 2>&1 | grep --line-buffered -E '^\[e13|Traceback|Error'

# §5.2/§5.3 E15 旋转评测(方向先验诊断) + 同权重 LM 头基线
run rot180  --rule none --data-dir data/rot_r180
run rotfliph --rule none --data-dir data/rot_fliph

# 路线 B 的第三个前提:模型不训练能否写出四邻距离(与同批状态上"选动作"对照)
echo "[chain] === e17 neighbor $(date +%T)"
python -u _e17_neighbor_probe.py --root out_m50r/R --device cuda 2>&1   | grep --line-buffered -E '^\[e17|Traceback|Error'

echo "[chain] ALLDONE $(date +%F' '%T)"
