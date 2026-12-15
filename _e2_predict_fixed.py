# -*- coding: utf-8 -*-
"""E2 更正版(2026-12-12,按第二意见 §4.2 意见重算)。

三处修正:
  ① `depD/depR = 1 + L(t)` 是**递归搜索量**,不是"题面一眼可见" —— 单独列一行。
  ② 交叉验证必须**按题分组**(GroupKFold),否则同一张地图的状态跨训练/测试,读数虚高。
  ③ 分三档特征:仅一眼可见 / +连走步数 / +BFS 真实距离。
"""
import json, os, sys, collections
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, GroupKFold, cross_val_predict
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
            md = {x: env.step(s, x) for x in env.legal(s) if env.manh(env.step(s, x)) < m0}
            if "D" in md and "R" in md:
                tD, tR = md["D"], md["R"]
                D_on = int(D.get(tD, 10**9) == D[s] - 1)
                R_on = int(D.get(tR, 10**9) == D[s] - 1)
                if D_on != R_on:
                    def obspatch(x, y, rad=2):
                        return sum(1 for dx in range(-rad, rad + 1) for dy in range(-rad, rad + 1)
                                   if (x + dx, y + dy) in env.obs)
                    eye = [len(env.legal(tD)), len(env.legal(tR)),
                           obspatch(tD[0], tD[1]), obspatch(tR[0], tR[1]),
                           env.manh(s), step, env.h, env.w,
                           int(tD[0] in (0, env.h - 1) or tD[1] in (0, env.w - 1)),
                           int(tR[0] in (0, env.h - 1) or tR[1] in (0, env.w - 1))]
                    dep = [1 + L(tD), 1 + L(tR)]
                    orc = [D.get(tD, 999), D.get(tR, 999)]
                    rows.append({"band": band, "sid": r["sample_id"], "y": D_on,
                                 "eye": eye, "dep": dep, "orc": orc})
            s = env.step(s, a)

y = np.array([r["y"] for r in rows])
gid = np.array([r["sid"] for r in rows])
B = np.array([r["band"] for r in rows])
FE = {"仅一眼可见": [r["eye"] for r in rows],
      "一眼可见+连走步数(dep)": [r["eye"] + r["dep"] for r in rows],
      "一眼可见+dep+BFS距离": [r["eye"] + r["dep"] + r["orc"] for r in rows]}
print(f"并列可判别样本 {len(y)}(D 正确 {y.sum()}, R 正确 {len(y)-y.sum()})")
print(f"  按带: {dict(collections.Counter(B))}")

_, gcodes = np.unique(gid, return_inverse=True)
clf_kw = dict(random_state=0, n_estimators=200, max_depth=3)
print(f"\n{'特征集':22s} {'随机分折AUC':>12s} {'随机折acc':>10s} {'按题分组AUC':>12s} {'分组折acc':>10s}")
for name, Xl in FE.items():
    X = np.array(Xl, dtype=float)
    p1 = cross_val_predict(GradientBoostingClassifier(**clf_kw), X, y,
                           cv=StratifiedKFold(5, shuffle=True, random_state=0),
                           method="predict_proba")[:, 1]
    p2 = cross_val_predict(GradientBoostingClassifier(**clf_kw), X, y,
                           cv=GroupKFold(5), groups=gcodes,
                           method="predict_proba")[:, 1]
    print(f"{name:22s} {roc_auc_score(y,p1):>12.3f} {accuracy_score(y,p1>.5):>10.3f} "
          f"{roc_auc_score(y,p2):>12.3f} {accuracy_score(y,p2>.5):>10.3f}")

print("\n仅深带:")
m = B == "deep"
for name, Xl in FE.items():
    X = np.array(Xl, dtype=float)[m]
    gm = gcodes[m]; ym = y[m]
    p2 = cross_val_predict(GradientBoostingClassifier(**clf_kw), X, ym,
                           cv=GroupKFold(5), groups=gm, method="predict_proba")[:, 1]
    print(f"  {name:22s} 分组折 AUC={roc_auc_score(ym,p2):.3f} acc={accuracy_score(ym,p2>.5):.3f} (n={m.sum()})")
