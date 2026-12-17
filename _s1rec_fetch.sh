#!/bin/bash
# S1-REC 回传 + 备份(本地执行,全链跑完后;须连 RtbplY7q = VPS_SERVER_INDEX=1)
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-/c/Python313/python.exe}"
export VPS_SERVER_INDEX=1 MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL="*"
mkdir -p out_calib/s1rec

echo "=== 1. 链日志尾部"
$PY vps/vps_run.py --timeout 60 "hostname; cd /root/harpll_cot_env && grep -E '^\[s1_rec\] (===|ALLDONE)|^\[s1:L0' s1_rec.log | tail -9"

echo "=== 2. 远端 md5"
$PY vps/vps_run.py --timeout 120 "cd /root/harpll_cot_env && md5sum out_calib/s1rec_k*_*.json out_calib/s1rec_table.txt out_s1_rec/k*/best_model.pt out_s1_rec/k*/last_model.pt out_s1_rec/k*/train_log.json 2>&1" | tee out_calib/s1rec/remote_md5.txt

echo "=== 3. 下载评测 JSON 与训练日志(连续登录约 35 次后服务端会节流,失败则冷却后重试)"
missing=0
dl_to() {   # remote_path local_path
  local lp="$2" want
  if [ -f "$lp" ]; then
    want=$(grep -E "  $1\$" out_calib/s1rec/remote_md5.txt | cut -c1-32)
    if [ -n "$want" ] && [ "$(python -c "import hashlib,sys;print(hashlib.md5(open(sys.argv[1],'rb').read()).hexdigest())" "$lp")" = "$want" ]; then
      return 0
    fi
  fi
  for try in 1 2 3; do
    if "$PY" vps/vps_download.py "/root/harpll_cot_env/$1" "$lp" >/dev/null 2>&1; then return 0; fi
    sleep 95
  done
  echo "  ! 缺 $1" >&2; missing=$((missing + 1))
}
dl() {
  local lp="out_calib/s1rec/$(basename "$1")" want
  # 已下载且与远端 md5 一致的文件直接跳过,避免重复登录触发节流
  if [ -f "$lp" ]; then
    want=$(grep -E "  $1\$" out_calib/s1rec/remote_md5.txt | cut -c1-32)
    if [ -n "$want" ] && [ "$(python -c "import hashlib,sys;print(hashlib.md5(open(sys.argv[1],'rb').read()).hexdigest())" "$lp")" = "$want" ]; then
      return 0
    fi
  fi
  for try in 1 2 3; do
    if "$PY" vps/vps_download.py "/root/harpll_cot_env/$1" "out_calib/s1rec/$(basename "$1")" >/dev/null 2>&1; then
      return 0
    fi
    [ -f "out_calib/s1rec/$(basename "$1")" ] && [ "$try" -gt 1 ] && return 0   # 之前已下过
    sleep 95
  done
  echo "  ! 缺 $1" >&2; missing=$((missing + 1))
}
for k in 1 2 4 8; do
  for o in orig rot180 rotfliph; do
    for b in in mid deep; do dl "out_calib/s1rec_k${k}_${o}_${b}.json"; done
  done
  dl "out_calib/s1rec_k${k}_summary.json"
  # 四臂的 train_log.json 同名,必须落到各自的子目录,否则后下载的覆盖前面的
  mkdir -p "out_calib/s1rec/k${k}"
  dl_to "out_s1_rec/k${k}/train_log.json" "out_calib/s1rec/k${k}/train_log.json"
done
dl "out_calib/s1rec_table.txt"
if [ "$missing" -gt 0 ]; then echo "[FAIL] 缺失 ${missing} 个文件" >&2; exit 1; fi

echo "=== 4. 本地复核(与远端 md5 对账)"
python - <<'EOF'
import hashlib, os, re
ok = True
for line in open("out_calib/s1rec/remote_md5.txt", encoding="utf-8", errors="replace"):
    m = re.match(r"([0-9a-f]{32})\s+(\S+)", line.strip())
    if not m:
        continue
    h, rp = m.groups()
    if "/k" in rp and rp.endswith("train_log.json"):
        lp = os.path.join("out_calib/s1rec", re.search(r"/(k\d+)/", rp).group(1), "train_log.json")
    else:
        lp = os.path.join("out_calib/s1rec", os.path.basename(rp))
    if not os.path.exists(lp):
        continue  # 权重 .pt 不回传,只留在远端备份
    lh = hashlib.md5(open(lp, "rb").read()).hexdigest()
    if lh != h:
        ok = False
        print("MD5 MISMATCH", rp)
print("LOCAL_MD5_OK" if ok else "LOCAL_MD5_FAIL")
EOF

echo "=== 5. 备份 /root/sj-fs/s1rec(每臂一个子目录,避免同名 best_model.pt 互相覆盖)"
$PY vps/vps_run.py --timeout 300 "mkdir -p /root/sj-fs/s1rec && cd /root/harpll_cot_env && cp out_calib/s1rec_*.json out_calib/s1rec_table.txt s1_rec.log out_s1_rec/k*.log /root/sj-fs/s1rec/ && for k in 1 2 4 8; do mkdir -p /root/sj-fs/s1rec/k\$k && cp out_s1_rec/k\$k/best_model.pt out_s1_rec/k\$k/last_model.pt out_s1_rec/k\$k/train_log.json /root/sj-fs/s1rec/k\$k/; done && find /root/sj-fs/s1rec -type f | wc -l && md5sum /root/sj-fs/s1rec/k*/best_model.pt /root/sj-fs/s1rec/k*/last_model.pt"

echo "=== 完成。下一步:控制台关机 RtbplY7q 并确认「已暂停计费」"
