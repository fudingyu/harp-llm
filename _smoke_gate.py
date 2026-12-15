# -*- coding: utf-8 -*-
"""冒烟闸门(2026-12-15 立为硬规矩):全量评测前先跑 3 题,三条判据全过才放行。

判据(按 Hydrogen 修正版,避免"震荡满 120 步"误判):
  (a) 指定的全部带都产出 JSON,且 len(free) == limit;
  (b) 非 nl 视角时控制台必须打印 "view=... OK";
  (c) 每带第 1 题:该题的 rows 行数 == 该题的步数(free[0][1]),且所有动作用在该状态合法。

用法(在 VPS 上,全量跑之前):
  python _smoke_gate.py --root out_e17/R --view nl_grid2d --data-dir data/e17_eval_orig --limit 3
退出码 0 = 放行;非 0 = 拦住。
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harpll.t1_value import T1Env


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--view", default="nl")
    ap.add_argument("--data-dir", default="")
    ap.add_argument("--bands", default="in,mid,deep")
    ap.add_argument("--limit", type=int, default=3)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--rule", default="none")
    args = ap.parse_args()

    tag = "smoke"
    default_band_dirs = {"in": "data/pilot_v8", "mid": "data/ood_len2", "deep": "data/ood_len3"}
    with tempfile.TemporaryDirectory(prefix="smoke_") as tmp:
        cmd = [sys.executable, "-u", "_e12_rollout.py", "--root", args.root,
               "--tag", tag, "--rule", args.rule, "--view", args.view,
               "--bands", args.bands, "--limit", str(args.limit),
               "--device", args.device, "--out-dir", tmp]
        if args.data_dir:
            cmd += ["--data-dir", args.data_dir]
        print("[smoke] run:", " ".join(cmd[-8:]), flush=True)
        p = subprocess.run(cmd, capture_output=True, text=True)
        out = p.stdout + p.stderr
        ok = (p.returncode == 0)

        # (b) 视角生效
        if args.view and args.view != "nl":
            seen = out.count(f"view={args.view} OK")
            want_n = len([b for b in args.bands.split(",") if b])
            v_ok = seen == want_n
            print(f"[smoke] (b) view OK 打印 {seen}/{want_n} 次 -> {'OK' if v_ok else 'FAIL'}")
            ok &= v_ok
        else:
            print("[smoke] (b) view=nl,跳过")

        # (a)(c) 逐带检查产出
        def _load_recs(ddir):
            m = {}
            fp = os.path.join(ddir, "samples.jsonl") if ddir else ""
            if fp and os.path.isfile(fp):
                with open(fp, encoding="utf-8") as fh:
                    for l in fh:
                        r = json.loads(l)
                        m[r["sample_id"]] = r
            return m

        base_recs = _load_recs(args.data_dir) if args.data_dir else {}
        for band in [b for b in args.bands.split(",") if b]:
            f = os.path.join(tmp, f"e12_{tag}_{band}.json")
            if not os.path.isfile(f):
                print(f"[smoke] (a) {band}: 无产出 -> FAIL"); ok = False; continue
            with open(f, encoding="utf-8") as fh:
                d = json.load(fh)
            n = len(d["free"])
            a_ok = (n == args.limit)
            print(f"[smoke] (a) {band}: free {n} (期望 {args.limit}) -> {'OK' if a_ok else 'FAIL'}")
            ok &= a_ok
            # (c) 检查全部 free 样本:每题 rows 行数 == 该题步数;所有动作合法(不可静默跳过)
            if not d["free"]:
                print(f"[smoke] (c) {band}: free 为空 -> FAIL"); ok = False; continue
            recs_by_sid = base_recs or _load_recs(d.get("data_dir") or default_band_dirs.get(band))
            c1 = True
            legal_ok = True
            checked = 0
            for sid_i, steps_i, _ in d["free"]:
                rows_i = [r for r in d["rows"] if r[0] == sid_i]
                if len(rows_i) != steps_i or steps_i <= 0:
                    c1 = False
                if sid_i not in recs_by_sid:
                    legal_ok = False
                    continue
                env = T1Env(recs_by_sid[sid_i]["params"])
                for r in rows_i:
                    checked += 1
                    st = tuple(r[4])
                    if r[5] not in env.legal((st[0], st[1], st[2])):
                        legal_ok = False
                        break
            if checked == 0:
                legal_ok = False
            print(f"[smoke] (c) {band}: 检查 {len(d['free'])} 题 {checked} 步 -> "
                  f"步数匹配 {'OK' if c1 else 'FAIL'}; 动作合法 {'OK' if legal_ok else 'FAIL'}")
            ok &= c1 and legal_ok

    print(f"[smoke] 结论: {'PASS(放行)' if ok else 'FAIL(拦住)'}")
    if not ok:
        print("\n[smoke] 日志尾部:\n" + out[-1500:])
    sys.exit(0 if ok else 5)


if __name__ == "__main__":
    main()
