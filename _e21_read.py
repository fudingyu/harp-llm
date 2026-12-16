# -*- coding: utf-8 -*-
"""E21 读数: 三朝向 × 三带 + deep parse + 诊断(冷启动/暴露偏差)。"""
import json
import os
import sys


def load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "out_calib"
    print("=== E21 主评测 (LM 头, 精确最优长度)")
    for name in ("orig", "rot180", "rotfliph"):
        for band in ("in", "mid", "deep"):
            p = os.path.join(root, f"e21_e21_{name}_{band}.json")
            if not os.path.exists(p):
                print(f"[e21:{name}:{band}] 缺失")
                continue
            d = load(p)
            s = d["summary"]
            print(
                f"[e21:{name}:{band}] ok={s['ok']}/{s['total']} non_gate={s['non_gate_ok']}/{s['non_gate_total']} "
                f"parse={s['anchor_parse_rate']:.3f} exact={s['anchor_exact_rate']:.3f} "
                f"mae={s['anchor_mae']} argmin={s['anchor_argmin_acc']:.3f} "
                f"agree={s['lm_anchor_agree_rate']:.3f} max120={s['hit_max_steps']} "
                f"tmpl={s['by_template']}"
            )
    for f in ("e21_e21_orig_parse_deep.json",):
        p = os.path.join(root, f)
        if os.path.exists(p):
            d = load(p)
            s = d["summary"]
            print(f"[e21:parse:deep] ok={s['ok']}/{s['total']} non_gate={s['non_gate_ok']}/{s['non_gate_total']} "
                  f"parse={s['anchor_parse_rate']:.3f} exact={s['anchor_exact_rate']:.3f} "
                  f"mae={s['anchor_mae']} argmin={s['anchor_argmin_acc']:.3f} "
                  f"agree={s['lm_anchor_agree_rate']:.3f} max120={s['hit_max_steps']}")
    pd = os.path.join(root, "e21_diag_e21diag_deep.json")
    if os.path.exists(pd):
        d = load(pd)
        print(f"[e21:diag:deep] n={d['n']} steps={d['steps']} lm_action_acc={d['lm_action_acc']}")
        for k, v in d["agg"].items():
            print(f"    {k}: {v}")


if __name__ == "__main__":
    main()
