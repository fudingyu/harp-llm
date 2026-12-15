#!/bin/bash
# ⑭⑮ 全自动链：0a SE-BoN → 0b WiSE-FT(Stage A 门→B→C) → 1 T4 步级修复 → 判定 → 备份
# 判据冻结：docs/PREREGISTRATION-v5.md §10.8/§10.9（2026-11-23，先于结果）
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

LOG=w_chain.log
mark() { echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $LOG; }

MD5=$(md5sum data/pilot_v8/samples.jsonl | cut -c1-8)
if [ "$MD5" != "493ca5eb" ]; then
  mark "FATAL: md5=$MD5"; echo "md5=$MD5" > W_CHAIN_FAIL; exit 1
fi
mark "data guard OK"

mkdir -p out_t4bo out_wiseft out_t4repair

# ---------- 0a SE-BoN ----------
for MN in 220 448; do
  mark "0a sebn mn$MN start"
  python -m harpll.sebn --max-new $MN --out out_t4bo/bestof_mn$MN.json \
    > sebn_mn$MN.log 2>&1
  RC=$?
  mark "0a sebn mn$MN rc=$RC"
  if [ $RC -ne 0 ]; then
    mark "SEBN_FAIL mn$MN"; tail -5 sebn_mn$MN.log >> $LOG
    echo "sebn mn$MN rc=$RC" > W_CHAIN_FAIL; exit 1
  fi
done

# ---------- 0b Stage A：s15 25 题 k=32 扫描 ----------
mark "0b stageA baseline"
python -m harpll.passk --ckpt-name out_v8 --seed 20261115 --pools ood_len \
  --k 32 --limit 25 --max-new 640 \
  --out out_wiseft/sweep_base_s15.json > wsweep_base.log 2>&1
RC=$?
if [ $RC -ne 0 ]; then
  mark "STAGEA_BASE_FAIL"; tail -5 wsweep_base.log >> $LOG
  echo "base rc=$RC" > W_CHAIN_FAIL; exit 1
fi

for E in 1 2 4; do
  for A in 50 80; do
    NAME=e${E}a${A}
    python -m harpll.wiseft --kind interp --seed 20261115 --early-ep $E \
      --alpha 0.${A} --out out_wiseft/$NAME > wbuild_$NAME.log 2>&1
    python -m harpll.passk --ckpt-name out_wiseft/$NAME --lora-rank 32 \
      --seed 20261115 --pools ood_len --k 32 --limit 25 --max-new 640 \
      --out out_wiseft/sweep_$NAME.json >> wsweep_$NAME.log 2>&1
    mark "0b stageA $NAME rc=$?"
  done
done
for S in 50 80; do
  NAME=s$S
  python -m harpll.wiseft --kind scale --seed 20261115 --scale 0.$S \
    --out out_wiseft/$NAME > wbuild_$NAME.log 2>&1
  python -m harpll.passk --ckpt-name out_wiseft/$NAME --lora-rank 16 \
    --seed 20261115 --pools ood_len --k 32 --limit 25 --max-new 640 \
    --out out_wiseft/sweep_$NAME.json >> wsweep_$NAME.log 2>&1
  mark "0b stageA $NAME rc=$?"
done

python vps_local/pick_best.py out_wiseft 2>&1 | tee out_wiseft/pick.log
source out_wiseft/BEST.sh
mark "0b stageA best=$BEST_NAME delta=$BEST_DELTA ok=$BEST_OK"

# ---------- 0b Stage B+C：确认 + 护栏 ----------
if [ "$BEST_OK" = "1" ]; then
  for SEED in 20261113 20261114 20261115; do
    python -m harpll.wiseft --kind $BEST_KIND --seed $SEED \
      --early-ep $BEST_EARLY --alpha $BEST_ALPHA --scale $BEST_SCALE \
      --out out_wiseft/$BEST_NAME > wbuild_${BEST_NAME}_$SEED.log 2>&1
    mark "0b build $BEST_NAME seed$SEED rc=$?"
    python -m harpll.passk --ckpt-name out_wiseft/$BEST_NAME \
      --lora-rank $BEST_RANK --seed $SEED --pools ood_len \
      --k 64 --max-new 640 \
      --out out_wiseft/confirm_${BEST_NAME}_s$SEED.json \
      > wconf_${BEST_NAME}_$SEED.log 2>&1
    mark "0b confirm $BEST_NAME seed$SEED rc=$?"
  done
  mark "0b guards start"
  python -m harpll.cot_eval_extra --root out_wiseft/$BEST_NAME --cond F0 \
    --data data/pilot_v8 --seeds 20261113,20261114,20261115 \
    --splits ood_len --families T1 --max-new 640 --gen-batch 16 \
    --lora-rank $BEST_RANK \
    --out out_wiseft/guard_len.json > wguard_len.log 2>&1
  python -m harpll.cot_eval_extra --root out_wiseft/$BEST_NAME --cond F0 \
    --data data/pilot_v8 --seeds 20261113,20261114,20261115 \
    --splits iid_test --max-new 220 --gen-batch 16 \
    --lora-rank $BEST_RANK \
    --out out_wiseft/guard_iid.json > wguard_iid.log 2>&1
  mark "0b guards done"
else
  mark "0b StageA gate FAIL -> skip Stage B/C"
fi

# ---------- 1 T4 步级修复 ----------
for SEED in 20261113 20261114 20261115; do
  for POOL in t4comp t4cf; do
    mark "1 t4repair seed$SEED $POOL start"
    python -m harpll.t4_repair --seed $SEED --pool $POOL --k 64 --max-new 448 \
      --out out_t4repair/${POOL}_s$SEED.json > t4rep_${SEED}_${POOL}.log 2>&1
    mark "1 t4repair seed$SEED $POOL rc=$?"
  done
done

# ---------- 判定 ----------
python vps_local/collect_w.py 2>&1 | tee out_wiseft/report.txt
grep -a "SEBN\|WISEFT\|T4REP" out_wiseft/report.txt >> $LOG

# ---------- 备份 + DONE ----------
mkdir -p /root/sj-fs/backup_20261123
tar czf /root/sj-fs/backup_20261123/w_series_1123.tar.gz \
  out_t4bo out_wiseft out_t4repair sebn_*.log wsweep_*.log \
  wconf_*.log wguard_*.log wbuild_*.log t4rep_*.log w_chain.log 2>>$LOG
NT=$(tar tzf /root/sj-fs/backup_20261123/w_series_1123.tar.gz | wc -l)
mark "BACKUP entries=$NT"
echo "backup_entries=$NT" > W_CHAIN_DONE
mark "W_CHAIN_DONE"
