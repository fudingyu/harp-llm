# -*- coding: utf-8 -*-
"""§12.1 判别器的结果分析:显著性 + 模板分解 + 振荡画像。

读 out_calib/s12_<tag>.json,输出:
  1. FREE vs FREE_NV 的 McNemar 精确检验(配对,同题)
  2. 逐模板对比
  3. 振荡画像:回访步占比、2-循环题占比、有/无振荡题成功率
  4. 与官方 free 基线的对照(带内 0.56 / 深带 0.44)

为什么用 McNemar 而不是 Fisher:两臂跑在**同一批题**上,是配对设计。
McNemar 只看"不一致的对"(FREE 对/NV 错 vs FREE 错/NV 对),功效高得多。
"""
import json, os, sys, math

# GBK 控制台下 ⇒ 等字符会 UnicodeEncodeError,强制 stdout 用 utf-8
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

def mcnemar_exact(b, c):
    """双侧精确 McNemar。b = 仅臂1成功数, c = 仅臂2成功数。"""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # 双侧:p = 2 * P(X <= k), X ~ Bin(n, 0.5)
    p = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2 * p)


def analyze(tag):
    p = f"out_calib/s12_{tag}.json"
    if not os.path.isfile(p):
        print(f"[an] MISSING {p}")
        return
    d = json.load(open(p, encoding="utf-8"))
    free = {x[0]: x for x in d["free"]}
    nv = {x[0]: x for x in d["free_nv"]}
    ids = [k for k in free if k in nv]
    print(f"\n{'='*66}\n[{tag}]  band={d['band']}  root={d['root']}  n={len(ids)}")
    print("=" * 66)

    ok_f = sum(free[i][2] for i in ids)
    ok_n = sum(nv[i][2] for i in ids)
    b = sum(1 for i in ids if free[i][2] and not nv[i][2])   # 仅 free 对
    c = sum(1 for i in ids if nv[i][2] and not free[i][2])   # 仅 nv 对
    pv = mcnemar_exact(b, c)
    print(f"FREE    {ok_f}/{len(ids)} = {ok_f/len(ids):.3f}")
    print(f"FREE_NV {ok_n}/{len(ids)} = {ok_n/len(ids):.3f}")
    print(f"不一致对: 仅FREE对={b}  仅NV对={c}   McNemar 精确 p = {pv:.4f}")
    if pv >= 0.05:
        # 措辞按 §46.9 预注册:只能说"去掉回访动作不改变成功率",
        # 不能推"振荡不是主因"(禁掉 A→B 后模型可能走 A→C→A)。
        print("  => 无显著差异:强制去掉回访动作不改变成功率。")
        print("     [注意] 这不能推出'振荡不是主因'。要区分'本来就没回访'与")
        print("     '禁掉后换个地方振荡',必须看下面的 FREE 臂回访步占比。")
    else:
        print("  => 显著:" + ("禁回访有效(模型会主动回访且有害)" if c > b
                             else "禁回访有害(模型需要回访来恢复)"))

    # 逐模板
    print(f"\n{'模板':<14}{'FREE':>10}{'FREE_NV':>12}{'Δ':>6}")
    tm = {}
    for i in ids:
        k = free[i][1].split("-")[-2]
        tm.setdefault(k, [0, 0, 0, 0])
        tm[k][0] += free[i][2]; tm[k][2] += nv[i][2]; tm[k][1] += 1; tm[k][3] += 1
    for k, (a, n, a2, n2) in sorted(tm.items()):
        print(f"{k:<14}{a:>6}/{n:<3}{a2:>8}/{n2:<3}{a2-a:>+6}")

    # 振荡画像(来自 FREE 臂)
    rows = [free[i] for i in ids]
    n_osc = sum(1 for r in rows if r[5] > 0)
    rev = sum(r[4] for r in rows)
    steps = sum(r[3] for r in rows)
    print(f"\nFREE 臂轨迹画像:")
    print(f"  含 2-步振荡(A→B→A)的题  {n_osc}/{len(rows)} = {n_osc/len(rows):.3f}")
    print(f"  回访步 / 总步           {rev}/{steps} = {rev/max(steps,1):.3f}")
    o = [r for r in rows if r[5] > 0]
    no = [r for r in rows if r[5] == 0]
    if o:
        print(f"  有振荡题成功率  {sum(r[2] for r in o)}/{len(o)} = "
              f"{sum(r[2] for r in o)/len(o):.3f}")
    if no:
        print(f"  无振荡题成功率  {sum(r[2] for r in no)}/{len(no)} = "
              f"{sum(r[2] for r in no)/len(no):.3f}")

    # 步数超支题(振荡耗尽预算的典型)
    over = [r for r in rows if r[3] > 1.6 * 40]
    print(f"  走满/超预算题(>64 步)  {len(over)}/{len(rows)}")
    return {"tag": tag, "free": ok_f, "nv": ok_n, "n": len(ids),
            "b": b, "c": c, "p": pv, "n_osc": n_osc, "rev": rev, "steps": steps}


if __name__ == "__main__":
    tags = sys.argv[1:] or ["m50_in", "m50_deep"]
    out = [analyze(t) for t in tags]
    print(f"\n{'='*66}\n汇总")
    for r in out:
        if r:
            print(f"  {r['tag']:<10} FREE {r['free']}/{r['n']}  "
                  f"NV {r['nv']}/{r['n']}  p={r['p']:.4f}  "
                  f"振荡题 {r['n_osc']}/{r['n']}")
