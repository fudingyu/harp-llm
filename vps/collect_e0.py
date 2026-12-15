# -*- coding: utf-8 -*-
"""E0 门判定(PREREG v5 §10.2 冻结判据)。

读 out_e0/passk_{base,v8,d_cur}.json, 输出 [GATE]/[T4]/[NARROW] 行,
写 out_e0/GATE_LETTER(训练启动判据=非 C)与 GATE_LETTER_RAW(含中间带原值)。
"""
import json
import sys

DIR = sys.argv[1] if len(sys.argv) > 1 else "out_e0"


def pk(name, pool, k="64"):
    d = json.load(open(f"{DIR}/passk_{name}.json", encoding="utf-8"))
    p = d["pools"][pool]
    return p["pass_at_k"][k], p


def main():
    b64, bp = pk("base", "ood_len")
    v64, vp = pk("v8", "ood_len")
    b1 = bp["pass_at_k"]["1"]
    v1 = vp["pass_at_k"]["1"]
    print(f"[E0] ood_len pass@1(T=1.0):  base={b1} v8={v1}")
    print(f"[E0] ood_len pass@64(T=1.0): base={b64} v8={v64}")
    gate_raw = None
    if b64 >= 0.93 and v64 >= 0.93:
        gate_raw = "A"
    elif b64 >= 0.85 and v64 < 0.90:
        gate_raw = "B"
    elif b64 < 0.85 and v64 < 0.85:
        gate_raw = "C"
    else:
        gate_raw = "A-prime" if v64 >= 0.90 else "B-prime"
    gate = "C" if gate_raw == "C" else "A"
    print(f"[GATE] raw={gate_raw} 启动判据(非C)-> {gate}")
    # T4 副诊断
    try:
        d0 = json.load(open(f"{DIR}/passk_base.json", encoding="utf-8"))
        v0 = json.load(open(f"{DIR}/passk_v8.json", encoding="utf-8"))
        bt4 = d0["pools"]["comp"]["t4comp_pass_at_k"]["64"]
        vt4 = v0["pools"]["comp"]["t4comp_pass_at_k"]["64"]
        closed = bt4 < 0.05 and vt4 < 0.05
        print(f"[T4] t4comp pass@64: base={bt4} v8={vt4} -> "
              f"{'CLOSED@0.8B' if closed else 'OPEN'}")
        with open(f"{DIR}/T4_VERDICT", "w", encoding="utf-8") as f:
            f.write("CLOSED" if closed else "OPEN")
    except KeyError as e:
        print(f"[T4] missing: {e}")
    # 收窄测量
    try:
        dc = json.load(open(f"{DIR}/passk_d_cur.json", encoding="utf-8"))
        dp = dc["pools"]["ood_len"]
        d64, d1 = dp["pass_at_k"]["64"], dp["pass_at_k"]["1"]
        narrowed = d1 > v1 and d64 < v64
        print(f"[NARROW] d_cur pass@1={d1} pass@64={d64} vs v8 {v1}/{v64} "
              f"-> {'NARROWED(特化收窄实证)' if narrowed else 'NOT-NARROWED'}")
        with open(f"{DIR}/NARROW_VERDICT", "w", encoding="utf-8") as f:
            f.write("NARROWED" if narrowed else "NOT-NARROWED")
    except FileNotFoundError:
        print("[NARROW] passk_d_cur.json missing")
    with open(f"{DIR}/GATE_LETTER", "w", encoding="utf-8") as f:
        f.write(gate)
    with open(f"{DIR}/GATE_LETTER_RAW", "w", encoding="utf-8") as f:
        f.write(gate_raw)
    # 全池 pass@64 总表
    for name in ("base", "v8", "d_cur"):
        try:
            d = json.load(open(f"{DIR}/passk_{name}.json", encoding="utf-8"))
            row = {pl: d["pools"][pl]["pass_at_k"]["64"]
                   for pl in d["pools"] if "t4comp" not in pl}
            print(f"[TABLE] {name} pass@64: {row}")
        except FileNotFoundError:
            pass


if __name__ == "__main__":
    main()
