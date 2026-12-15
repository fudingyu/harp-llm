#!/bin/bash
# D 系三臂全自动链（容量 r64 / 课程 T4-headstart / 优化 lr4）
# 预注册判据冻结于 docs/PREREGISTRATION-v5.md §9（2026-11-21，先于结果）
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

LOG=d_chain.log
mark() { echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $LOG; }

MD5=$(md5sum data/pilot_v8/samples.jsonl | cut -c1-8)
if [ "$MD5" != "493ca5eb" ]; then
  mark "FATAL: pilot_v8 md5=$MD5 != 493ca5eb"
  echo "md5=$MD5" > D_CHAIN_FAIL
  exit 1
fi
mark "data guard OK md5=$MD5"

SEEDS=20261113,20261114,20261115

run_arm () {
  NAME=$1; shift
  mark "=== ARM $NAME train start: $*"
  python -m harpll.o1_cot --data data/pilot_v8 --out out_$NAME \
    --conditions F0 --seeds $SEEDS --epochs 12 --probe-every 2 \
    --gen-batch 16 --micro-batch 8 "$@" > train_$NAME.log 2>&1
  RC=$?
  mark "=== ARM $NAME train rc=$RC"
  if [ $RC -ne 0 ]; then
    mark "ARM $NAME TRAIN_FAILED (tail below)"
    tail -5 train_$NAME.log >> $LOG
    return 1
  fi
  mkdir -p out_${NAME}_extra
  python -m harpll.cot_eval_extra --root out_$NAME --cond F0 --data data/pilot_v8 \
    --seeds $SEEDS --splits ood_len --families T1 --max-new 640 --gen-batch 16 --diag \
    --out out_${NAME}_extra/extra_len640.json > eval_${NAME}_len.log 2>&1 &
  python -m harpll.cot_eval_extra --root out_$NAME --cond F0 --data data/pilot_v8 \
    --seeds $SEEDS --splits ood_style --families T1 --max-new 220 --gen-batch 16 \
    --out out_${NAME}_extra/extra_style.json > eval_${NAME}_style.log 2>&1 &
  for S in 20261113 20261114 20261115; do
    python -m harpll.t1_value filter --root out_$NAME --data data/pilot_v8 --seed $S \
      --splits ood_len,ood_comp --dir out_${NAME}_rollout_$S --dump --gate-rollout \
      > eval_${NAME}_ro_$S.log 2>&1 &
  done
  wait
  mark "=== ARM $NAME eval done"
  return 0
}

run_arm d_r64 --lora-rank 64 --lora-alpha 128; R1=$?
run_arm d_cur --t4-headstart 4;                R2=$?
run_arm d_lr4 --lr 4e-4;                       R3=$?
mark "ALL_ARMS_ATTEMPTED r64=$R1 cur=$R2 lr4=$R3"

mkdir -p /root/sj-fs/backup_20261121
tar czf /root/sj-fs/backup_20261121/d_series_1121.tar.gz \
  out_d_r64 out_d_cur out_d_lr4 out_d_r64_extra out_d_cur_extra out_d_lr4_extra \
  out_d_r64_rollout_* out_d_cur_rollout_* out_d_lr4_rollout_* \
  train_d_*.log eval_d_*.log d_chain.log 2>>$LOG
NT=$(tar tzf /root/sj-fs/backup_20261121/d_series_1121.tar.gz | wc -l)
mark "BACKUP tar entries=$NT"
echo "r64=$R1 cur=$R2 lr4=$R3 backup_entries=$NT" > D_CHAIN_DONE
mark "D_CHAIN_DONE"
