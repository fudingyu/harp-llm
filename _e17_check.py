# -*- coding: utf-8 -*-
"""E17 上卡前检查:视角齐全 / 非 T1 未改 / 训练最长样本 < ctx / 往返一致。

用法: python _e17_check.py data/mix_M50_d4_g2d data/mix_M50_d4
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/root/harpll_cot_env")
from harpll.t1_value import load_tok
from harpll.o1_cot import cot_lines, STEPS_MARK, ANS_MARK
from harpll import pilot as cpu_pilot
from harpll.render_grid2d import check_record, grid_text

aug, src, ctx = sys.argv[1], sys.argv[2], 2048
tok = load_tok()
A = [json.loads(l) for l in open(f"{aug}/samples.jsonl", encoding="utf-8")]
S = [json.loads(l) for l in open(f"{src}/samples.jsonl", encoding="utf-8")]
ok = True
NL = chr(10)
# 1) 非 T1 记录逐条未变
a_n = [r for r in A if r.get("family") != "T1"]; s_n = [r for r in S if r.get("family") != "T1"]
same = len(a_n) == len(s_n) and all(json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True) for a, b in zip(a_n, s_n))
print(f"[check] 非T1 记录 {len(a_n)}/{len(s_n)} 逐条相同 {same}"); ok &= same
# 2) 所有 T1 都有 nl_grid2d,且往返一致
t1 = [r for r in A if r.get("family") == "T1"]
miss = [r["sample_id"] for r in t1 if "nl_grid2d" not in r.get("views", {})]
bad = 0
for r in t1:
    good, msg = check_record(r, tok)
    bad += (not good)
print(f"[check] T1 {len(t1)} 条,缺视角 {len(miss)},往返/等宽失败 {bad}"); ok &= (not miss and bad == 0)
# 3) 训练样本(强制 grid 视角)最长长度
tr = [r for r in t1 if r.get("split_role") == "train"]
mx = 0; over = 0
for r in tr:
    body = grid_text(r["params"]) + STEPS_MARK + NL.join(cot_lines(r)) + NL + ANS_MARK + cpu_pilot.answer_text(r)
    n = len(tok(body)["input_ids"]) + 1
    mx = max(mx, n); over += (n > ctx)
print(f"[check] 训练 T1 {len(tr)} 条,最长样本 {mx} token,超 {ctx} 的 {over} 条"); ok &= (over == 0)
print("[check] " + ("PASS" if ok else "FAIL"))
sys.exit(0 if ok else 1)
