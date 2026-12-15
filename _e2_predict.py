# -*- coding: utf-8 -*-
"""E2:并列岔口(D 与 R 都降距)上,"D 是否在最短路上"这个标签,
    能不能用**题面可见的特征**预测出来?

动机:
  E1c 显示深带每步准确率卡在 88–90%,需要 ≥93%。三臂都推不动。
  问题:这 5pp 是"数据没给到"还是"信息不在题面/模型抓不到"?

  做法:把所有并列状态的标签(D 是否在最短路)与特征做分类,交叉验证 AUC。
   - **非 oracle 特征**(只看地图/曼哈顿,不需要 BFS):
       depD, depR(沿递减还能走几步)、两者差与比值、
       D/R 落点的自由邻居数、5x5 邻域障碍数、到目标曼哈顿距离、步号、网格尺寸
   - **oracle 特征**(需要 BFS):D/R 落点的真实剩余距离

判读:
  非 oracle AUC ≥0.85  ⇒ 信息在题面里,模型学不到是**容量**问题;
  非 oracle AUC ≈0.6   ⇒ 题面没有可用的简单特征,**必须靠前瞻/搜索**;
  oracle AUC 接近 1.0  ⇒ 标签本身可被"剩余距离"完美解释(符合定义)。
"""
import json, os, sys, collections
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, accuracy_score

HERE = r"C:\MyData\Development\AutoClaw\harp-recheck"
src = open(os.path.join(HERE, "s12_recheck.py"), encoding="utf-8").read().split("\ndef run(")[0]
exec(src)
REPO = r"C:\MyData\Development\ZCode\harp-llm"

BANDS = (("in", "data/pilot_v8", "ood_len"),
         ("mid", "data/ood_len2", "ood_len2"),
         ("deep", "data/ood_len3", "ood_len3"))

rows = []
for band, ddir, split in BANDS:
    recs = [json.loads(l) for l in open(os.path.join(REPO, ddir, "samples.jsonl"), encoding="utf-8")]
    pool = [r for r in recs if r["split_role"] == split and r.get("family") == "T1"]
    for r in pool:
        env = Env(r["params"]); D = distances(env); L = md_len(env)
        s = env.init_state()
        for step, a in enumerate(r["answer"]["actions"]):
            m0 = env.manh(s)
            legal = env.legal(s)
            md = {x: env.step(s, x) for x in legal if env.manh(env.step(s, x)) < m0}
            if "D" in md and "R" in md:
                tD, tR = md["D"], md["R"]
                depD, depR = 1 + L(tD), 1 + L(tR)
                D_on = int(D.get(tD, 10**9) == D[s] - 1)
                R_on = int(D.get(tR, 10**9) == D[s] - 1)
                if D_on == R_on:
                    s = env.step(s, a); continue      # 两者都对或都错,不可判别
                def obspatch(x, y, rad=2):
                    c = 0
                    for dx in range(-rad, rad + 1):
                        for dy in range(-rad, rad + 1):
                            if (x + dx, y + dy) in env.obs:
                                c += 1
                    return c
                feat_nooracle = [
                    depD, depR, depD - depR, depD / max(depR, 1),
                    len(env.legal(tD)), len(env.legal(tR)),
                    obspatch(tD[0], tD[1]), obspatch(tR[0], tR[1]),
                    env.manh(s), step, env.h, env.w,
                    int(tD[0] in (0, env.h - 1) or tD[1] in (0, env.w - 1)),
                    int(tR[0] in (0, env.h - 1) or tR[1] in (0, env.w - 1)),
                ]
                feat_oracle = [D.get(tD, 999), D.get(tR, 999),
                               D.get(tD, 999) - D.get(tR, 999)]
                rows.append({"band": band, "y": D_on,
                             "f": feat_nooracle, "fo": feat_oracle})
            s = env.step(s, a)

X = np.array([r["f"] for r in rows], dtype=float)
y = np.array([r["y"] for r in rows])
XO = np.array([r["fo"] for r in rows], dtype=float)
B = np.array([r["band"] for r in rows])
print(f"并列可判别样本 {len(y)}  (D 正确 {y.sum()}, R 正确 {len(y)-y.sum()})")
print("  按带:", dict(collections.Counter(B)))

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)


def report(name, Xm):
    for clf_name, clf in (("GBDT", GradientBoostingClassifier(random_state=0, n_estimators=200, max_depth=3)),
                          ("LR", LogisticRegression(max_iter=2000))):
        p = cross_val_predict(clf, Xm, y, cv=skf, method="predict_proba")[:, 1]
        print(f"  {name:10s} {clf_name:5s} AUC={roc_auc_score(y, p):.3f} "
              f"acc@0.5={accuracy_score(y, p > 0.5):.3f}")
    # 只看深带
    m = (B == "deep")
    if m.sum() > 50 and len(set(y[m])) > 1:
        p = cross_val_predict(GradientBoostingClassifier(random_state=0, n_estimators=200,
                                                         max_depth=3),
                              Xm[m], y[m], cv=StratifiedKFold(5, shuffle=True, random_state=0),
                              method="predict_proba")[:, 1]
        print(f"  {name:10s} 仅深带 GBDT AUC={roc_auc_score(y[m], p):.3f} "
              f"acc={accuracy_score(y[m], p > 0.5):.3f} (n={m.sum()})")


report("非oracle", X)
report("带oracle", np.hstack([X, XO]))
