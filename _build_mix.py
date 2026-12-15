# -*- coding: utf-8 -*-
"""合并出两臂训练语料(纯 IO)。

T 臂: mix_M50 + dt_treat(1500 全深陷阱)
      深陷阱密度 = (291+1500)/6659 ≈ 26.9%
C 臂: mix_M50 + 350 道 dt_treat + 1150 道 dt_ctrl
      深陷阱密度 = (291+350)/6659 ≈ 9.6%  ← 刻意对齐 M50 基线的 9.7%

两臂总题数相同(6659)、新增题数相同(1500)、topt 与模板分布相同,
唯一差别是深陷阱密度。⇒ 干净的单变量对照。
"""
import json, os, random, collections

random.seed(20261215)


def rd(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


tpl_of = lambda r: r["template_id"].split("-")[-2]

base = rd("data/mix_M50/samples.jsonl")
treat = rd("data/dt_treat/samples.jsonl")
ctrl = rd("data/dt_ctrl/samples.jsonl")
print(f"mix_M50 {len(base)}  dt_treat {len(treat)}  dt_ctrl {len(ctrl)}")

# C 臂的 350 道深陷阱:按模板等比例抽,保证模板分布不变
by_t = collections.defaultdict(list)
for r in treat:
    by_t[tpl_of(r)].append(r)
C_DEEP = 68          # C 臂新增的深陷阱数:使密度 = (291+68)/(3000+700) = 9.7%
frac = C_DEEP / len(treat)
pick = []
for t in sorted(by_t):
    lst = by_t[t]
    k = int(round(len(lst) * frac))
    pick += random.sample(lst, min(k, len(lst)))
rest = [r for r in treat if r not in pick]
random.shuffle(rest)
while len(pick) < C_DEEP and rest:
    pick.append(rest.pop())
print(f"C 臂深陷阱样本 {len(pick)}/{C_DEEP}  模板 {dict(collections.Counter(tpl_of(r) for r in pick))}")

for name, extra in (("mix_DT", treat[:700]), ("mix_DC", pick + ctrl[:700 - len(pick)])):
    recs = base + extra
    os.makedirs(f"data/{name}", exist_ok=True)
    with open(f"data/{name}/samples.jsonl", "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tr = [r for r in recs if r.get("split_role") == "train"]
    n_dt = sum(1 for r in tr if r["sample_id"].startswith("T1-DT-"))
    n_dc = sum(1 for r in tr if r["sample_id"].startswith("T1-DC-"))
    def _len(r):
        a = r.get("answer") or {}
        if "optimal_len" in a:
            return a["optimal_len"]
        c = r.get("complexity") or {}
        return c.get("path_len") or 0
    lens = sorted(_len(r) for r in tr)
    print(f"{name}: 总 {len(recs)}  train {len(tr)}  新增深陷阱 {n_dt}  新增非深 {n_dc}"
          f"  train_topt med={lens[len(lens)//2]} mean={sum(lens)/len(lens):.1f}")
print("DONE")
