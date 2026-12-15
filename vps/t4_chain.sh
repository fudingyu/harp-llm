#!/bin/bash
# ⑬ T4 路由 best-of-N 确认跑（PREREG v5 §10.7 冻结, 2026-11-23）
# 3 seed × {mn220 主臂 + mn448 描述臂} × {t4comp 20 + t4cf 8} -> collect -> 备份 -> DONE
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

LOG=t4_chain.log
mark() { echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $LOG; }

MD5=$(md5sum data/pilot_v8/samples.jsonl | cut -c1-8)
if [ "$MD5" != "493ca5eb" ]; then
  mark "FATAL: md5=$MD5"
  echo "md5=$MD5" > T4_CHAIN_FAIL
  exit 1
fi
mark "data guard OK"

mkdir -p out_t4
for S in 20261113 20261114 20261115; do
  for MN in 220 448; do
    mark "=== passk seed$S mn$MN start"
    python -m harpll.passk --ckpt-name out_v8 --seed $S \
      --pools t4comp,t4cf --k 64 --gen-batch 64 --max-new $MN \
      --out out_t4/bestof_s${S}_mn${MN}.json > passk_s${S}_mn${MN}.log 2>&1
    RC=$?
    mark "=== passk seed$S mn$MN rc=$RC"
    if [ $RC -ne 0 ]; then
      mark "FAILED seed$S mn$MN (tail below)"; tail -5 passk_s${S}_mn${MN}.log >> $LOG
      echo "passk_s${S}_mn${MN} rc=$RC" > T4_CHAIN_FAIL
      exit 1
    fi
  done
done

python vps_local/collect_t4.py out_t4 2>&1 | tee out_t4/verdict.txt
grep -a "T4BO" out_t4/verdict.txt >> $LOG

mkdir -p /root/sj-fs/backup_20261123
tar czf /root/sj-fs/backup_20261123/t4_bestof_1123.tar.gz \
  out_t4 passk_s*_mn*.log t4_chain.log 2>>$LOG
NT=$(tar tzf /root/sj-fs/backup_20261123/t4_bestof_1123.tar.gz | wc -l)
mark "BACKUP entries=$NT"
echo "backup_entries=$NT" > T4_CHAIN_DONE
mark "T4_CHAIN_DONE"
