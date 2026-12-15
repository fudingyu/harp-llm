# -*- coding: utf-8 -*-
"""E19(Qwen3-0.6B)上卡前检查:Qwen3 tokenizer 下 2D 视角往返/等宽 + 训练最长样本 < ctx。

用法: python _e19_check.py data/mix_M50_d4_g2d <tok_dir> [ctx]
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/root/harpll_cot_env")
from transformers import AutoTokenizer

from harpll.o1_cot import ANS_MARK, STEPS_MARK, cot_lines
from harpll import pilot as cpu_pilot
from harpll.render_grid2d import check_record, grid_text

data, tokdir = sys.argv[1], sys.argv[2]
ctx = int(sys.argv[3]) if len(sys.argv) > 3 else 2048
tok = AutoTokenizer.from_pretrained(tokdir)
recs = [json.loads(l) for l in open(f"{data}/samples.jsonl", encoding="utf-8")]
t1 = [r for r in recs if r.get("family") == "T1"]
miss = [r["sample_id"] for r in t1 if "nl_grid2d" not in r.get("views", {})]
bad = 0
for r in t1:
    good, msg = check_record(r, tok)
    bad += (not good)
print(f"[e19check] T1 {len(t1)} 条,缺视角 {len(miss)},往返/等宽失败 {bad}")

NL = chr(10)
tr = [r for r in t1 if r.get("split_role") == "train"]
mx = 0
over = 0
for r in tr:
    body = grid_text(r["params"]) + STEPS_MARK + NL.join(cot_lines(r)) + NL \
        + ANS_MARK + cpu_pilot.answer_text(r)
    n = len(tok(body)["input_ids"]) + 1
    mx = max(mx, n)
    over += (n > ctx)
print(f"[e19check] 训练 T1 {len(tr)} 条,最长样本 {mx} token,超 {ctx} 的 {over} 条")

ok = (not miss) and bad == 0 and over == 0
print("[e19check] " + ("PASS" if ok else "FAIL"))
sys.exit(0 if ok else 1)
