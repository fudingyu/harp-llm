# -*- coding: utf-8 -*-
"""E16 上卡前检查:只增广训练角色 / 长度不超上下文 / 朝向分布。任一不过则非零退出。"""
import collections, json, sys
sys.path.insert(0, "/root/harpll_cot_env")
from harpll.t1_value import load_tok
from harpll.o1_cot import cot_lines, STEPS_MARK, ANS_MARK
from harpll import pilot as cpu_pilot
aug, src, ctx = sys.argv[1], sys.argv[2], 2048
tok = load_tok()
A = [json.loads(l) for l in open(f"{aug}/samples.jsonl", encoding="utf-8")]
S = [json.loads(l) for l in open(f"{src}/samples.jsonl", encoding="utf-8")]
ok = True
# 1) 只动 train 的 T1;其余逐字节相同
a_nont = [r for r in A if not (r.get("split_role") == "train" and r.get("family") == "T1")]
s_nont = [r for r in S if not (r.get("split_role") == "train" and r.get("family") == "T1")]
same = len(a_nont) == len(s_nont) and all(json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True) for a, b in zip(a_nont, s_nont))
print(f"[check] 非训练T1 题:增广 {len(a_nont)} / 原 {len(s_nont)} / 逐条相同 {same}")
ok &= same
tr = [r for r in A if r.get("split_role") == "train" and r.get("family") == "T1"]
tr0 = [r for r in S if r.get("split_role") == "train" and r.get("family") == "T1"]
print(f"[check] 训练 T1 题:增广 {len(tr)} / 原 {len(tr0)}")
ok &= (len(tr) == len(tr0))
# 2) 长度
mx = 0; over = 0
for r in tr:
    NL = chr(10)
    # build_rows 随机选视角,所以四种视角都要量
    tail_txt = STEPS_MARK + NL.join(cot_lines(r)) + NL + ANS_MARK + cpu_pilot.answer_text(r)
    worst = max(len(tok(v + tail_txt)["input_ids"]) for v in r["views"].values()) + 1
    mx = max(mx, worst); over += (worst > ctx)
print(f"[check] 训练样本最长 {mx} token / 超过 {ctx} 的 {over} 条")
ok &= (over == 0)
# 3) 朝向分布
q = collections.Counter(); mv = collections.Counter(); n = 0
for r in tr:
    s, g = r["params"]["start"], r["params"]["goal"]; a = r["answer"]["actions"]
    if not a: continue
    n += 1
    q[("下" if g[0] > s[0] else "上" if g[0] < s[0] else "平") + "·" + ("右" if g[1] > s[1] else "左" if g[1] < s[1] else "平")] += 1
    mv[a[0]] += 1
print("[check] 终点象限: " + "  ".join(f"{k} {v/n:.1%}" for k, v in q.most_common()))
print("[check] 首步方向: " + "  ".join(f"{k} {v/n:.1%}" for k, v in sorted(mv.items())))
big = max(mv.values()) / n
# §2a 修订(2026-12-15):非方阵只能用 Klein 四元群,基准语料首步 D 约占 72%
# ⇒ D/U 各约 36% 是结构下界,35% 不可达。降为非阻断记录项;
# 硬门槛改为终点象限均衡(< 28%),见 PREREG-E16 §2a。
print(f"[check] 占比最高的首步方向 {big:.1%}(记录项,不再阻断;见 PREREG §2a)")
qmax = max(q.values()) / n
print(f"[check] 占比最高的终点象限 {qmax:.1%}(硬门槛 < 28%)")
ok &= (qmax < 0.28)
print("[check] " + ("PASS" if ok else "FAIL"))
sys.exit(0 if ok else 1)
