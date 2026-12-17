# -*- coding: utf-8 -*-
"""S1-REC 读数: 各 K × 朝向 × 带的成功率、非门类、死循环与走满 120 步数。

多行 python -c 会被 VPS 的 PTY 压成一行, 所以落成脚本文件上传执行。
用法: python _s1rec_read.py [out_calib]
"""
import json
import os
import sys


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "out_calib"
    ks = [k for k in (1, 2, 4, 8) if os.path.exists(os.path.join(root, f"s1rec_k{k}_orig_deep.json"))]
    print("K | orient | band | ok | non_gate | loop_locked | hit_max120 | first_err_med | bait 1-4 | 5-8 | 9+")
    for k in ks:
        for o in ("orig", "rot180", "rotfliph"):
            for b in ("in", "mid", "deep"):
                p = os.path.join(root, f"s1rec_k{k}_{o}_{b}.json")
                if not os.path.exists(p):
                    continue
                d = json.load(open(p, encoding="utf-8"))
                bt = d.get("bait_by_depth", {})
                bs = " | ".join(f"{bt[x]['ok']}/{bt[x]['n']}" if bt.get(x) and bt[x].get("n") else "-" for x in ("1-4", "5-8", "9+"))
                print(f"{k} | {o:8s} | {b:4s} | {d['ok']:2d}/{d['total']} | {d['non_gate_ok']:2d}/{d['non_gate_total']} "
                      f"| {d['loop_locked']:2d} | {d['hit_max_steps']:2d} | {str(d['first_err_med']):>4s} | {bs}")
        s = os.path.join(root, f"s1rec_k{k}_summary.json")
        if os.path.exists(s):
            d = json.load(open(s, encoding="utf-8"))
            g = d.get("gate_stats", {})
            print(f"  K={k}: best_val_opt={d.get('best_val_opt')} params={d.get('param_count')} "
                  f"gate_tanh_abs_mean={g.get('tanh_abs_mean')} git={d.get('git_commit')}")
    if not ks:
        print("no results yet")


if __name__ == "__main__":
    main()
