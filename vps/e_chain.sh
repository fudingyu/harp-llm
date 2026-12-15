#!/bin/bash
# E 系全自动链: E0 pass@k 分诊 -> 门判定 -> E1 GRPO ×3 seed -> 评测波
#             -> E2(数据就绪则跑) -> 评测波 -> 判定 -> 备份 sj-fs -> DONE
# 判据冻结: docs/PREREGISTRATION-v5.md §10 (2026-11-23, 先于任何结果)
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

LOG=e_chain.log
mark() { echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $LOG; }

MD5=$(md5sum data/pilot_v8/samples.jsonl | cut -c1-8)
if [ "$MD5" != "493ca5eb" ]; then
  mark "FATAL: pilot_v8 md5=$MD5 != 493ca5eb"
  echo "md5=$MD5" > E_CHAIN_FAIL
  exit 1
fi
mark "data guard OK md5=$MD5"

# ---------- E0: 三 ckpt 采样分诊(串行, 各 ~30min) ----------
mkdir -p out_e0
for CK in base v8 d_cur; do
  mark "=== E0 passk $CK start"
  python -m harpll.passk --ckpt-name $CK --data data/pilot_v8 \
    --seed 20261113 --k 64 --gen-batch 64 \
    --out out_e0/passk_$CK.json > passk_$CK.log 2>&1
  RC=$?
  mark "=== E0 passk $CK rc=$RC"
  if [ $RC -ne 0 ]; then
    mark "E0 $CK FAILED (tail below)"; tail -5 passk_$CK.log >> $LOG
    echo "passk_$CK rc=$RC" > E_CHAIN_FAIL
    exit 1
  fi
done

python vps_local/collect_e0.py out_e0 2>&1 | tee out_e0/gate.txt
GATE=$(cat out_e0/GATE_LETTER)
GATE_RAW=$(cat out_e0/GATE_LETTER_RAW)
mark "=== GATE raw=$GATE_RAW launch=$GATE"

# ---------- E1: GRPO ×3 seed (门非 C 才跑) ----------
if [ "$GATE" != "C" ]; then
  for S in 20261113 20261114 20261115; do
    mark "=== E1 grpo seed$S start"
    python -m harpll.grpo_e1 --seed $S --steps 400 --out out_e1 \
      > train_e1_$S.log 2>&1
    RC=$?
    mark "=== E1 grpo seed$S rc=$RC"
    if [ $RC -ne 0 ]; then
      mark "E1 seed$S TRAIN_FAILED (tail below)"; tail -5 train_e1_$S.log >> $LOG
      echo "grpo_$S rc=$RC" > E_CHAIN_FAIL
      exit 1
    fi
  done
  # E1 评测波(5 进程并行, 与 D 系完全同构, r16 默认)
  mkdir -p out_e1_extra
  python -m harpll.cot_eval_extra --root out_e1 --cond F0 --data data/pilot_v8 \
    --seeds 20261113,20261114,20261115 --splits ood_len --families T1 \
    --max-new 640 --gen-batch 16 --diag \
    --out out_e1_extra/extra_len640.json > eval_e1_len.log 2>&1 &
  python -m harpll.cot_eval_extra --root out_e1 --cond F0 --data data/pilot_v8 \
    --seeds 20261113,20261114,20261115 --splits ood_style --families T1 \
    --max-new 220 --gen-batch 16 \
    --out out_e1_extra/extra_style.json > eval_e1_style.log 2>&1 &
  for S in 20261113 20261114 20261115; do
    python -m harpll.t1_value filter --root out_e1 --data data/pilot_v8 --seed $S \
      --splits ood_len,ood_comp --dir out_e1_rollout_$S --dump --gate-rollout \
      > eval_e1_ro_$S.log 2>&1 &
  done
  wait
  mark "=== E1 eval wave done"
  python vps_local/collect_e1.py e1 2>&1 | tee out_e1/reg.txt
  for f in eval_e1_len.log eval_e1_style.log eval_e1_ro_20261113.log; do
    if grep -q "Error\|Traceback" $f; then
      mark "E1_EVAL_ERROR in $f"; tail -3 $f >> $LOG
    fi
  done
else
  mark "GATE C -> 训练线全停(E3 需用户批准)"
fi

# ---------- E2: 数据就绪则跑(对照臂/门 B 主攻) ----------
if [ -f e2_data/E2_DATA_READY ]; then
  for S in 20261113 20261114 20261115; do
    mark "=== E2 sft seed$S start"
    python -m harpll.e2_sft --seed $S --data e2_data --out out_e2 \
      > train_e2_$S.log 2>&1
    RC=$?
    mark "=== E2 sft seed$S rc=$RC"
    if [ $RC -ne 0 ]; then
      mark "E2 seed$S TRAIN_FAILED"; tail -5 train_e2_$S.log >> $LOG
      break
    fi
  done
  if ls out_e2/seed20261115/F0/F0_lora.pt >/dev/null 2>&1; then
    mkdir -p out_e2_extra
    python -m harpll.cot_eval_extra --root out_e2 --cond F0 --data data/pilot_v8 \
      --seeds 20261113,20261114,20261115 --splits ood_len --families T1 \
      --max-new 640 --gen-batch 16 --diag \
      --out out_e2_extra/extra_len640.json > eval_e2_len.log 2>&1 &
    python -m harpll.cot_eval_extra --root out_e2 --cond F0 --data data/pilot_v8 \
      --seeds 20261113,20261114,20261115 --splits ood_style --families T1 \
      --max-new 220 --gen-batch 16 \
      --out out_e2_extra/extra_style.json > eval_e2_style.log 2>&1 &
    for S in 20261113 20261114 20261115; do
      python -m harpll.t1_value filter --root out_e2 --data data/pilot_v8 --seed $S \
        --splits ood_len,ood_comp --dir out_e2_rollout_$S --dump --gate-rollout \
        > eval_e2_ro_$S.log 2>&1 &
    done
    wait
    mark "=== E2 eval wave done"
    python vps_local/collect_e1.py e2 2>&1 | tee out_e2/reg.txt
  fi
else
  mark "E2 data not ready, skipped (可后补: 推数据+标 E2_DATA_READY 后单独跑)"
fi

# ---------- 备份 + DONE ----------
mkdir -p /root/sj-fs/backup_20261123
tar czf /root/sj-fs/backup_20261123/e_series_1123.tar.gz \
  out_e0 out_e1 out_e1_extra out_e1_rollout_* out_e1_VERDICT \
  out_e2 out_e2_extra out_e2_rollout_* out_e2_VERDICT \
  passk_*.log train_e1_*.log train_e2_*.log eval_e1_*.log eval_e2_*.log \
  e_chain.log 2>>$LOG
NT=$(tar tzf /root/sj-fs/backup_20261123/e_series_1123.tar.gz | wc -l)
mark "BACKUP tar entries=$NT"
echo "gate_raw=$GATE_RAW launch=$GATE backup_entries=$NT" > E_CHAIN_DONE
mark "E_CHAIN_DONE"
