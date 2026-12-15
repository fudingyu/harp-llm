#!/bin/bash
# 实验 10a 打包 + 上传 + 解包 + 启动链(本地执行,需 VPS 已开机)
# 用法: bash _e10a_push.sh
set -eu
cd "$(dirname "$0")"
SRC="C:/MyData/Development/AutoClaw/harp-recheck/e10probe"
PY=/c/Python313/python.exe          # 必须用这个解释器:vps/*.py 依赖 pywinpty
export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL="*"

echo "=== 1. 打包 12 变体"
rm -rf _tmp/e10probe_pack && mkdir -p _tmp/e10probe_pack
for v in true notable shuffled plus7 amp9 amp99 amp99S rowshift1 colshift1 rot180 const0 amp99L; do
  mkdir -p "_tmp/e10probe_pack/$v"
  cp "$SRC/$v/samples.jsonl" "_tmp/e10probe_pack/$v/"
done
tar czf _tmp/e10probe.tar.gz -C _tmp/e10probe_pack .
ls -l _tmp/e10probe.tar.gz
md5sum _tmp/e10probe.tar.gz

echo "=== 2. 上传(约 7MB,gzip+b64 分块)"
$PY vps/vps_upload.py _tmp/e10probe.tar.gz /root/harpll_cot_env/e10probe.tar.gz

echo "=== 3. 上传脚本"
for f in _e10_probe_run.py _e10a_chain.sh _s12_discriminator.py; do
  $PY vps/vps_upload.py "$f" "/root/harpll_cot_env/$f"
done

echo "=== 4. 解包 + 自检 + 启动"
$PY vps/vps_run.py --timeout 300 \
  "cd /root/harpll_cot_env && mkdir -p data/probe && tar xzf e10probe.tar.gz -C data/probe && ls data/probe | tr '\n' ' '" \
  "cd /root/harpll_cot_env && for v in true notable shuffled plus7 amp9 amp99 amp99S rowshift1 colshift1 rot180 const0 amp99L; do printf '%s ' \$v; wc -l < data/probe/\$v/samples.jsonl; done"

echo "=== 5. 后台启动链"
$PY vps/vps_run.py --timeout 120 \
  "cd /root/harpll_cot_env && rm -f e10a_chain.log && env -C /root/harpll_cot_env nohup bash _e10a_chain.sh > e10a_chain.log 2>&1 < /dev/null & sleep 3; head -5 e10a_chain.log"

echo "=== 完成。监视: $PY vps/vps_run.py \"tail -5 /root/harpll_cot_env/e10a_chain.log\""
