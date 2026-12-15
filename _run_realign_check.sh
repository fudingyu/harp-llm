#!/bin/bash
# E22 (零训练口径复核): LM 头读出位置对齐(无尾空格) A/B — E18-ce-margin 与 E20-LM
# 同一权重/同一数据,只切换 --lm-hidden last(旧口径) vs pre(对齐口径)。
set -euo pipefail
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
export PYTHONIOENCODING=utf-8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
BANDS="${BANDS:-deep}"
DATA="${DATA:-data/e17_eval_orig}"
VIEW="${VIEW:-nl_grid2d}"
echo "[realign] start $(date +%F' '%T) bands=${BANDS} data=${DATA}"

echo "[realign] sanity: prompt token alignment"
python - <<'PY'
import json
from harpll.t1_value import load_tok, state_text
tok = load_tok()
recs = [json.loads(l) for l in open("data/e17_eval_orig/samples.jsonl", encoding="utf-8")]
r = [x for x in recs if x.get("family") == "T1" and "nl_grid2d" in x["views"]][0]
p_pre = state_text(r, [], view="nl_grid2d") + "第1步:"
p_last = state_text(r, [], view="nl_grid2d") + "第1步: "
ids_pre = tok(p_pre)["input_ids"]
ids_last = tok(p_last)["input_ids"]
print("pre_tail", [tok.decode([i]) for i in ids_pre[-2:]],
      "last_tail", [tok.decode([i]) for i in ids_last[-2:]])
assert ids_last[:-1] == ids_pre, "尾空格前后 prompt token 前缀不一致"
assert len(ids_last) == len(ids_pre) + 1 and tok.decode([ids_last[-1]]) == " ", \
    "尾空格 token 假设不成立(非独立空格 token)"
print("ALIGN_SANITY_OK")
PY

run() {
  local tag=$1 root=$2 hidden=$3
  echo "[realign] --- ${tag} (--lm-hidden ${hidden}) $(date +%T)"
  python -u _e12_rollout.py --root "$root" --tag "$tag" --rule none \
      --view "$VIEW" --data-dir "$DATA" --bands "$BANDS" \
      --lm-hidden "$hidden" --device cuda 2>&1 | tee "out_calib/e12_${tag}.log"
}

run e18cemargin_realign_last out_e18/cemargin last
run e18cemargin_realign_pre  out_e18/cemargin pre
run e20lm_realign_last       out_e20/R        last
run e20lm_realign_pre        out_e20/R        pre

echo "[realign] ALLDONE $(date +%F' '%T)"
