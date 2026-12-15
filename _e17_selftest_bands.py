# -*- coding: utf-8 -*-
"""离线端到端自检:用假模型跑 _e12_rollout 的三带循环,确认 --view 时三个带都不被跳过。

不需要 GPU/权重:把 load_model 与 model_action_probs 换成桩函数。
数据用本地带 nl_grid2d 的 pilot_v8 副本(每题取 1 道,limit=1)。
"""
import io, json, os, sys, tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _e12_rollout as R
from harpll.render_grid2d import grid_text


class Dummy:
    def eval(self):
        return self

    def to(self, *a, **k):
        return self


def fake_load_model(*a, **k):
    return Dummy()


def fake_probs(model, tok, rec, path, device, aid, summary_every=0, view="nl",
               align=False):
    # 均匀概率;记录一次"实际用了哪个视角"
    R._view_used.append(view)
    legal = ("U", "D", "L", "R")
    return {a: 0.25 for a in legal}


R._view_used = []
# main() 内是局部 import,所以补丁要打在 harpll.t1_value 上
import harpll.t1_value as _tv
_tv.load_model = fake_load_model
_tv.model_action_probs = fake_probs

# 造一份三带各 1 题的 g2d 数据
src = {"in": ("data/pilot_v8", "ood_len"),
       "mid": ("data/ood_len2", "ood_len2"),
       "deep": ("data/ood_len3", "ood_len3")}
recs = []
for name, (d, split) in src.items():
    for line in open(os.path.join(d, "samples.jsonl"), encoding="utf-8"):
        r = json.loads(line)
        if r.get("family") == "T1" and r.get("split_role") == split:
            r["views"]["nl_grid2d"] = grid_text(r["params"])
            recs.append(r)
            break
outd = tempfile.mkdtemp(prefix="g2dsel_")
os.makedirs(outd, exist_ok=True)
with open(os.path.join(outd, "samples.jsonl"), "w", encoding="utf-8") as f:
    for r in recs:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

argv = ["x", "--root", "dummy", "--tag", "selftest", "--rule", "none",
        "--view", "nl_grid2d", "--data-dir", outd, "--limit", "1",
        "--device", "cpu", "--out-dir", outd]
sys.argv = argv
R.main()

made = sorted(os.path.basename(p) for p in __import__("glob").glob(os.path.join(outd, "e12_selftest_*.json")))
print("\n[selftest] 产出文件:", made)
print("[selftest] 三带齐全:", len(made) == 3)
print("[selftest] 模型收到的视角:", set(R._view_used))
