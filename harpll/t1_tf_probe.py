# -*- coding: utf-8 -*-
"""B0 选步诊断:教师强制下,模型对 gold 每一步动作的排名。

问题(第三梯队 B):A 类错=选步错。搜索/验证器能否救,取决于两点:
  ① 局部策略:在正确前缀上,模型给 gold 动作的排名是多少?
     (top-1 就错 → 局部策略墙;gold 在 top-k → 搜索/验证器有候选)
  ② 误差累积:TF top-1 高但自由跑失败 → 执行漂移,验证器可复位。
本脚本只做前向,不生成:每条 gold CoT 一次 forward,逐 "第k步: X," 位置取
四动作候选(U/D/L/R 带前导空格,单 token)的 logits 排名。

输出:每 split 的 step 级 top1/top2/top4、全局 rank、按步号分箱、逐 item 汇总。

用法(VPS):
  python -m harpll.t1_tf_probe --root out_v5 --data data/pilot_v5 --cond F0 \
      --seeds 20261113 --splits ood_comp,ood_len,iid_test --out out_tf_probe
"""
from __future__ import annotations

import argparse
import json
import os
import re

ACTIONS = ("U", "D", "L", "R")
STEP_RE = re.compile(r"第(\d+)步: ([UDLR]),")


def build_text(rec, tok, steps_mark, ans_mark):
    """与 o1_cot.build_rows 同构的 gold 完成区文本(nl 视角,评测口径)。"""
    from . import o1_cot, pilot as cpu_pilot
    lines = o1_cot.cot_lines(rec)
    mid = steps_mark + "\n".join(lines) + "\n" if lines else ""
    return (rec["views"]["nl"] + mid + ans_mark
            + cpu_pilot.answer_text(rec) + tok.eos_token)


def action_positions(text, tok):
    """返回 [(step_no, char_pos, token_idx)];token_idx=动作 token 的位置。"""
    enc = tok(text, return_offsets_mapping=True)
    ids = enc["input_ids"]
    offs = enc["offset_mapping"]
    out = []
    for m in STEP_RE.finditer(text):
        pos = m.start(2)
        idx = None
        for i, (s, e) in enumerate(offs):
            if s <= pos < e:
                idx = i
                break
        if idx is None:
            continue
        out.append((int(m.group(1)), pos, idx))
    return ids, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--data", default="data/pilot_v5")
    ap.add_argument("--cond", default="F0")
    ap.add_argument("--seeds", default="20261113")
    ap.add_argument("--splits", default="ood_comp,ood_len,iid_test")
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit", type=int, default=0, help="每 split 只取前 N 条")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from .o1_gate2 import inject_lora, HF_DIR, ANS_MARK
    from .o1_cot import STEPS_MARK

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(HF_DIR)
    aid = {a: tok(" " + a)["input_ids"] for a in ACTIONS}
    for a, v in aid.items():
        assert len(v) == 1, (a, v)
    aid = {a: v[0] for a, v in aid.items()}
    a_ids = torch.tensor([aid[a] for a in ACTIONS])

    recs = [json.loads(l) for l in
            open(os.path.join(args.data, "samples.jsonl"), encoding="utf-8")]
    pools = {sp: [r for r in recs if r["split_role"] == sp
                  and r["family"] == "T1"] for sp in args.splits.split(",")}
    for sp, p in pools.items():
        if args.limit:
            pools[sp] = p[:args.limit]
        print(f"[tf] {sp}: {len(pools[sp])}", flush=True)

    out_path = args.out or (args.root.rstrip("/\\") + "_tf")
    os.makedirs(os.path.join(out_path), exist_ok=True)
    grand = {}
    for seed_s in args.seeds.split(","):
        seed = int(seed_s)
        ckpt = os.path.join(args.root, f"seed{seed}", args.cond,
                            f"{args.cond}_lora.pt")
        m = AutoModelForCausalLM.from_pretrained(HF_DIR, dtype=torch.bfloat16)
        m.eval()
        inject_lora(m)
        sd = torch.load(ckpt, map_location="cpu")
        msd = dict(m.named_parameters())
        with torch.no_grad():
            for k, v in sd.items():
                if k in msd:
                    msd[k].copy_(v.to(msd[k].dtype))
        m = m.to(device)

        seed_res = {}
        for sp, pool in pools.items():
            items = []
            for rec in pool:
                text = build_text(rec, tok, STEPS_MARK, ANS_MARK)
                ids, positions = action_positions(text, tok)
                if not positions:
                    continue
                x = torch.tensor([ids], device=device)
                with torch.no_grad():
                    logits = m(input_ids=x).logits
                steps = []
                for (k, _, idx) in positions:
                    gold = ids[idx]
                    gold_names = [a for a in ACTIONS if aid[a] == gold]
                    if not gold_names:
                        continue
                    gname = gold_names[0]
                    gl = logits[0, idx - 1].float()
                    four = gl[a_ids]                      # [4]
                    order4 = torch.argsort(four, descending=True).tolist()
                    rank4 = order4.index(ACTIONS.index(gname)) + 1
                    rank_all = int((gl > gl[gold]).sum().item()) + 1
                    steps.append({
                        "k": k, "gold": gname,
                        "pred": ACTIONS[order4[0]],
                        "top1": rank4 == 1, "top2": rank4 <= 2,
                        "top4": rank4 <= 4,
                        "rank4": rank4, "rank_all": rank_all,
                        "p_gold": float(torch.softmax(gl, -1)[gold]),
                        "p4_gold": float(torch.softmax(four, -1)[
                            ACTIONS.index(gname)]),
                    })
                items.append({
                    "sample_id": rec["sample_id"],
                    "template_id": rec["template_id"],
                    "path_len": len(rec["answer"]["actions"]),
                    "prompt_tok": len(tok(rec["views"]["nl"])["input_ids"]),
                    "seq_tok": len(ids),
                    "all_top1": all(s["top1"] for s in steps),
                    "steps": steps,
                })
            n_step = sum(len(x["steps"]) for x in items)
            top1 = sum(s["top1"] for x in items for s in x["steps"])
            top2 = sum(s["top2"] for x in items for s in x["steps"])
            seed_res[sp] = {
                "n_items": len(items), "n_steps": n_step,
                "top1": top1, "top2": top2,
                "top1_rate": round(top1 / max(n_step, 1), 4),
                "top2_rate": round(top2 / max(n_step, 1), 4),
                "plan_all_top1": sum(x["all_top1"] for x in items),
                "by_step_bin": {
                    f"{lo}-{hi}": {
                        "n": sum(1 for x in items for s in x["steps"]
                                 if lo <= s["k"] <= hi),
                        "top1": sum(1 for x in items for s in x["steps"]
                                    if lo <= s["k"] <= hi and s["top1"])}
                    for lo, hi in ((1, 5), (6, 10), (11, 15), (16, 99))},
                "items": items,
            }
            print(f"[tf] seed{seed} {sp}: steps={n_step} "
                  f"top1={top1}/{n_step}={seed_res[sp]['top1_rate']} "
                  f"top2={top2}/{n_step} plan_all_top1="
                  f"{seed_res[sp]['plan_all_top1']}/{len(items)}", flush=True)
        grand[str(seed)] = seed_res
        del m
        if device == "cuda":
            torch.cuda.empty_cache()
        with open(os.path.join(out_path, "tf_probe.json"), "w",
                  encoding="utf-8") as f:
            json.dump(grand, f, ensure_ascii=False, indent=1)
    print(f"[tf] 完成 → {out_path}/tf_probe.json", flush=True)


if __name__ == "__main__":
    main()
