"""Pilot 数据质量分析: 分布/难度真实性/偏差/成本 → 改进方向。

运行（项目根目录）: python analysis/pilot_report.py [out/pilot_v0]
输出: 终端报告 + analysis/pilot_report.json
"""
import json
import os
import random
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from harpll import registry, t1_path, t2_transfer, t4_program

OUT = sys.argv[1] if len(sys.argv) > 1 else "out/pilot_v0"
report = {}


def manhattan(p):
    return abs(p["goal"][0] - p["start"][0]) + abs(p["goal"][1] - p["start"][1])


def cjk_tokens(text):
    """粗估: CJK 字符 ≈1 token/字, ASCII ≈1 token/4 字符。"""
    cjk = sum(1 for ch in text if ord(ch) > 0x2E7F)
    return cjk + (len(text) - cjk) / 4


recs = [json.loads(l) for l in open(os.path.join(OUT, "samples.jsonl"), encoding="utf-8")]
by_fs = {}
for r in recs:
    by_fs.setdefault((r["family"], r["split_role"]), []).append(r)

print(f"== 总量: {len(recs)} 条 ==")
report["n_total"] = len(recs)

# ---------- 1. 训练集内参数重复 ----------
print("\n[1] train 内 param_hash 重复（重复=同题双份, 浪费预算+加倍权重）")
dups = {}
for fam in ("T1", "T2", "T4"):
    tr = by_fs.get((fam, "train"), [])
    c = Counter(r["struct_id"]["param_hash"] for r in tr)
    n_dup = sum(v - 1 for v in c.values() if v > 1)
    dups[fam] = {"train_n": len(tr), "dup": n_dup,
                 "dup_rate": round(n_dup / max(len(tr), 1), 3)}
    print(f"  {fam}: {len(tr)} 条中重复 {n_dup} ({dups[fam]['dup_rate']:.1%})")
report["train_dup"] = dups

# ---------- 2. T1: 装饰性障碍（最短路=曼哈顿 → 障碍没起到绕行作用） ----------
print("\n[2] T1 装饰性障碍率（train, 最短路==曼哈顿距离 → 障碍纯摆设）")
t1_deco = {}
for tpl in registry.family_templates("T1", "train"):
    tr = [r for r in by_fs.get(("T1", "train"), []) if r["template_id"] == tpl["id"]]
    if not tr:
        continue
    deco = sum(1 for r in tr
               if r["answer"].get("optimal_len") == manhattan(r["params"]))
    t1_deco[tpl["id"]] = {"n": len(tr), "deco_rate": round(deco / len(tr), 3)}
    print(f"  {tpl['id']}: {deco}/{len(tr)} = {deco/len(tr):.0%}")
report["t1_decorative"] = t1_deco

# ---------- 3. T2: 规则空转率（去掉规则后 min_steps 不变 → 规则不影响最优行为） ----------
print("\n[3] T2 规则空转率（min_steps(有规则)==min_steps(无规则) → 规则装饰性）")
t2_rule = {}
for tpl in registry.family_templates("T2", "train"):
    if "rule" not in tpl["id"] and tpl["id"] != "T2-condchain-01":
        continue
    trs = [r for r in by_fs.get(("T2", "train"), []) if r["template_id"] == tpl["id"]]
    occ = [r for r in by_fs.get(("T2", "ood_comp"), []) if r["template_id"] == tpl["id"]]
    lens = [r for r in by_fs.get(("T2", "ood_len"), []) if r["template_id"] == tpl["id"]]
    for label, pool in (("train", trs), ("ood_comp", occ), ("ood_len", lens)):
        vac = 0
        for r in pool:
            p2 = dict(r["params"]); p2["rules"] = []
            ms_wo = t2_transfer.bfs_min_steps(p2)
            if ms_wo is not None and ms_wo == r["complexity"].get("min_steps"):
                vac += 1
        if pool:
            t2_rule[f"{tpl['id']}/{label}"] = {
                "n": len(pool), "vacuous_rate": round(vac / len(pool), 3)}
            print(f"  {tpl['id']}/{label}: {vac}/{len(pool)} = {vac/len(pool):.0%} 空转")
report["t2_rule_vacuous"] = t2_rule

# ---------- 4. T4: 分支/循环对答案的真实影响 ----------
print("\n[4] T4 分支/循环装饰率（翻转条件常数/循环次数, 答案不变 → 装饰性）")
rng = random.Random(42)
t4_deco = {"branch": [0, 0], "loop": [0, 0]}
for r in by_fs.get(("T4", "train"), []):
    atoms = t4_program.editable_atoms(r["params"])
    base_val = r["answer"]["value"]
    for path, cur in atoms:
        kind = "branch" if path.endswith(".3") else (
            "loop" if path.endswith(".1") else None)
        if kind is None:
            continue
        t4_deco[kind][1] += 1
        changed = False
        for delta in (-1, 1):
            new = cur + delta
            if kind == "loop" and new < 1:
                continue
            np = t4_program.apply_atom(r["params"], path, new)
            if t4_program.interpret(np["prog"])[0][r["params"]["query_var"]] != base_val:
                changed = True
                break
        if not changed:
            t4_deco[kind][0] += 1
for kind, (deco, tot) in t4_deco.items():
    print(f"  {kind}: {deco}/{tot} = {deco/max(tot,1):.0%} 装饰性原子")
report["t4_decorative"] = {k: {"decorative": v[0], "total": v[1],
                               "rate": round(v[0] / max(v[1], 1), 3)}
                           for k, v in t4_deco.items()}

# T4 答案值分布（答案先验偏差）
vals = Counter(r["answer"]["value"] for r in by_fs.get(("T4", "train"), []))
top = vals.most_common(5)
print(f"  T4 答案值 top5: {top} (覆盖 {sum(v for _, v in top)}/{sum(vals.values())})")
report["t4_value_top5"] = top

# ---------- 5. 反事实 flip / 不可达率 ----------
print("\n[5] 反事实质量（flip=答案改变; 不可达=新约束使任务无解）")
cf = {}
for fam in ("T1", "T2", "T4"):
    pool = by_fs.get((fam, "counterfactual"), [])
    flips = sum(1 for r in pool if r["meta"].get("cf_flip"))
    unreach = sum(1 for r in pool if r["answer"].get("unreachable"))
    cf[fam] = {"n": len(pool), "flip_rate": round(flips / max(len(pool), 1), 3),
               "unreachable_rate": round(unreach / max(len(pool), 1), 3)}
    print(f"  {fam}: n={len(pool)}, flip {cf[fam]['flip_rate']:.0%}, "
          f"不可达 {cf[fam]['unreachable_rate']:.0%}")
report["counterfactual"] = cf

# ---------- 6. ood_len 边界真实性（按模板声明的 OOD 轴） ----------
print("\n[6] ood_len 边界（按注册表声明的 OOD 轴, 须严格大于 train 最大值）")
gaps = {}
for tpl in registry.TEMPLATES:
    tid = tpl["id"]
    axis = tpl.get("ood_axis")
    tr = [r for r in recs if r["template_id"] == tid and r["split_role"] == "train"]
    lo = [r for r in recs if r["template_id"] == tid and r["split_role"] == "ood_len"]
    if not tr or not lo or axis is None:
        continue
    tmax = max((r["complexity"].get(axis, 0) or 0) for r in tr)
    omin = min((r["complexity"].get(axis, 0) or 0) for r in lo)
    gaps[tid] = {"axis": axis, "train_max": tmax, "ood_min": omin, "ok": omin > tmax}
    flag = "OK" if omin > tmax else "**重叠!**"
    print(f"  {tid} (axis={axis}): train max={tmax} < ood min={omin} {flag}")
report["ood_len_boundary"] = gaps

# ---------- 7. ood_comp 难度对齐（按声明 ood_axis, 中位数; |差|≤1 视为对齐） ----------
print("\n[7] ood_comp 与 train 难度对齐（按声明 ood_axis, 中位数）")
align = {}
for fam in ("T1", "T2", "T4"):
    comp_tpl = registry.family_templates(fam, "ood_comp")[0]
    axis = comp_tpl["ood_axis"]
    # train 侧同样按"模板声明轴==axis"过滤（否则无循环模板的 k=1 会污染中位数）
    axis_tpls = {t["id"] for t in registry.family_templates(fam, "train")
                 if t["ood_axis"] == axis}
    tr = [r["complexity"][axis] for r in by_fs.get((fam, "train"), [])
          if r["template_id"] in axis_tpls
          and r["complexity"].get(axis) is not None]
    oc = [r["complexity"][axis] for r in by_fs.get((fam, "ood_comp"), [])
          if r["complexity"].get(axis) is not None]
    med = lambda pool: sorted(pool)[len(pool) // 2] if pool else None
    mt, mo = med(tr), med(oc)
    align[fam] = {"axis": axis, "train_med": mt, "comp_med": mo,
                  "aligned": (mt is not None and mo is not None
                              and abs(mt - mo) <= 1),
                  "comp_n": len(oc)}
    print(f"  {fam} (axis={axis}): train 中位 {mt} vs comp 中位 {mo} "
          f"(n={len(oc)}) {'OK' if align[fam]['aligned'] else '**偏移**'}")
report["ood_comp_align"] = align

# ---------- 8. 风格孪生复用 ----------
print("\n[8] ood_style 孪生复用（同一 train 样本被多次换风格）")
twin = {}
for fam in ("T1", "T2", "T4"):
    pool = by_fs.get((fam, "ood_style"), [])
    srcs = Counter(r["meta"].get("style_of") for r in pool)
    twin[fam] = {"n": len(pool), "unique_twin": len(srcs),
                 "max_reuse": max(srcs.values()) if srcs else 0}
    print(f"  {fam}: {len(pool)} 条 → {len(srcs)} 个不同孪生 (最多复用 {twin[fam]['max_reuse']} 次)")
report["style_twins"] = twin

# ---------- 9. 跨域影子多样性 ----------
print("\n[9] ood_domain 影子实例多样性（caps/init 形状）")
sh = by_fs.get(("T2", "ood_domain"), [])
shapes = Counter(tuple(r["params"]["caps"]) for r in sh)
inits = Counter(tuple(r["params"]["init"]) for r in sh)
report["ood_domain"] = {"n": len(sh), "distinct_caps_shapes": len(shapes),
                        "distinct_init_shapes": len(inits),
                        "note": "c0 必占量保 min_steps=L 等价; init 余量散布 c1..c3"}
print(f"  n={len(sh)}, caps 形状 {len(shapes)} 种, init 形状 {len(inits)} 种")

# ---------- 10. 视角长度与 CJK 感知 token 估算 ----------
print("\n[10] 视角长度与 token 估算（chars/4 占位 vs CJK 感知）")
views_tokens = {}
for fam in ("T1", "T2", "T4"):
    tr = by_fs.get((fam, "train"), [])
    per_view = {}
    for v in ("nl", "json", "math", "code"):
        chars = sum(len(r["views"][v]) for r in tr) / max(len(tr), 1)
        per_view[v] = round(chars)
    tk_cjk = sum(cjk_tokens(r["views"]["nl"]) + cjk_tokens(r["views"]["json"])
                 + cjk_tokens(r["views"]["math"]) + cjk_tokens(r["views"]["code"])
                 for r in tr) / max(len(tr), 1)
    tk_old = sum(r["meta"]["token_est"]["approx_tokens"] for r in tr) / max(len(tr), 1)
    views_tokens[fam] = {"per_view_chars": per_view,
                         "tokens_cjk_aware": round(tk_cjk),
                         "tokens_chars_div4": round(tk_old)}
    print(f"  {fam}: 各视角均长 {per_view}; token 估算 CJK感知≈{tk_cjk:.0f} vs chars/4≈{tk_old:.0f}")
report["view_tokens"] = views_tokens

# ---------- 11. 生成吞吐与满量外推 ----------
print("\n[11] 生成吞吐（每族 5 样本/模板计时）→ 满量外推")
rng = random.Random(99)
throughput = {}
for fam, mod in (("T1", t1_path), ("T2", t2_transfer), ("T4", t4_program)):
    t0 = time.perf_counter()
    n_done = 0
    for tpl in registry.family_templates(fam, "train"):
        b = registry.bucket(tpl["id"], "train")
        for _ in range(5):
            mod.gen(tpl["id"], rng, b)
            n_done += 1
    dt = time.perf_counter() - t0
    sps = n_done / dt
    # 规范 §8 满量: 每族 ≈ 38k 条 (train 20k + val/test 4k + comp 3k + len 6k + style 2k + cf 2k + domain 2k)
    throughput[fam] = {"samples_per_sec": round(sps, 2),
                       "full_scale_hours": round(38000 / sps / 3600, 2)}
    print(f"  {fam}: {sps:.1f} 样本/秒 → 满量 38k 条 ≈ {38000/sps/3600:.2f} 小时")
report["throughput"] = throughput

with open("analysis/pilot_report.json", "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=2)
print("\n已写 analysis/pilot_report.json")
