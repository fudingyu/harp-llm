#!/bin/bash
# E17:2D 字符网格表征(在同一份 mix_M50_d4 底层参数上重渲染,单变量对比 E16)
set -u
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
export PYTHONIOENCODING=utf-8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "[chain] start $(date +%F' '%T)"

echo "[chain] === 1/6 生成 2D 视角 $(date +%T)"
[ -f data/mix_M50_d4_g2d/samples.jsonl ] || python _e17_make_grid2d.py --src data/mix_M50_d4 --out data/mix_M50_d4_g2d
for pair in "data/pilot_v8 data/g2d_in" "data/ood_len2 data/g2d_mid" "data/ood_len3 data/g2d_deep" "data/rot_r180 data/g2d_rot180" "data/rot_fliph data/g2d_rotfliph"; do
  set -- $pair
  [ -f "$2/samples.jsonl" ] || python _e17_make_grid2d.py --src "$1" --out "$2"
done

echo "[chain] === 2/6 合并评测集 $(date +%T)"
[ -f data/e17_eval_orig/samples.jsonl ] || python _e17_merge.py --out data/e17_eval_orig --dirs data/g2d_in data/g2d_mid data/g2d_deep
[ -f data/e17_eval_rot180/samples.jsonl ] || python _e17_merge.py --out data/e17_eval_rot180 --dirs data/g2d_rot180
[ -f data/e17_eval_rotfliph/samples.jsonl ] || python _e17_merge.py --out data/e17_eval_rotfliph --dirs data/g2d_rotfliph

echo "[chain] === 3/6 上卡前检查 $(date +%T)"
python _e17_check.py data/mix_M50_d4_g2d data/mix_M50_d4 2>&1 | tee out_calib/e17_check.txt
rc=${PIPESTATUS[0]}
if [ "$rc" != "0" ]; then echo "[chain] CHECK_FAILED rc=$rc"; exit 4; fi

echo "[chain] === 4/6 训练(强制 nl_grid2d) $(date +%T)"
python -m harpll.o1_cot --data data/mix_M50_d4_g2d --out out_e17/R \
    --conditions F0 --seeds 20261113 --epochs 6 --ctx 2048 --view nl_grid2d \
    --probe-every 0 --gen-batch 4 --micro-batch 1 > out_e17_train.log 2>&1
echo "[chain] 训练退出码 $? ; $(tail -1 out_e17_train.log | tr '\n' ' ')"

echo "[chain] === 5/6 冒烟闸门(3 题) $(date +%T)"
python _smoke_gate.py --root out_e17/R --view nl_grid2d --data-dir data/e17_eval_orig --limit 3 --device cuda 2>&1 | tee out_calib/e17_smoke.txt
rc2=${PIPESTATUS[0]}
if [ "$rc2" != "0" ]; then echo "[chain] SMOKE_FAILED rc=$rc2"; exit 5; fi

echo "[chain] === 6/6 评测 $(date +%T)"
ev() { tag=$1; dir=$2
  python -u _e12_rollout.py --root out_e17/R --tag "e17_$tag" --rule none --view nl_grid2d \
    --data-dir "$dir" --device cuda 2>&1 | grep --line-buffered -E '^\[e12|Traceback|Error'
}
ev orig     data/e17_eval_orig
ev rot180   data/e17_eval_rot180
ev rotfliph data/e17_eval_rotfliph

echo "[chain] ALLDONE $(date +%F' '%T)"
