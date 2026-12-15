# -*- coding: utf-8 -*-
"""F1b 先行探测(零训练):F0(SFT 后)checkpoint 上,in-context 已解示例能否改变行为。

背景:v4 探测① C1/C2 在 D0(直答 SFT)上提示词被无视(C1 逐题=C0、C2 破格式);
F0 是 CoT-SFT——示例块本身在训练分布内,是"提示词能不能进脑子"的公平复测条件,
也是 F1b(MLC episode prompt 训练臂)立项前的最便宜读数。

prompt 构造(逐字节对齐训练分布):
  [示例块 × s] 每块 = ex_view + STEPS_MARK + gold步骤行 + "\n" + ANS_MARK + gold答案
  块间分隔 = "\n\n"(训练分布外,但这是 few-shot 的最小必要分隔)
  查询 = view + STEPS_MARK(= gen_eval fmt='cot' 同款,含于 o1_cot._mk_prompt)
示例选择:同 template_id 的 train 记录(同模板异实例;确定性采样,排除自身)。
判读(预注册):任一 shot 条件 ood ≥ 0-shot +8pp(≥+4/48)→ F1b 训练臂值得立项;
全部 <+8pp → F1b 归档(零训练就无效,训练版期望受限)。

用法(VPS):
  python -m harpll.cot_probe_icl --root out_v5 --cond F0 --seed 20261113 \
      --data data/pilot_v5 --shots 0,1,2 --split ood_comp \
      --gen-batch 8 --device cuda
"""
from __future__ import annotations

import argparse
import json
import os
import random


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--cond", default="F0")
    ap.add_argument("--data", default="data/pilot_v5")
    ap.add_argument("--seed", type=int, default=20261113)
    ap.add_argument("--shots", default="0,1,2")
    ap.add_argument("--split", default="ood_comp")
    ap.add_argument("--max-new", type=int, default=220)
    ap.add_argument("--gen-batch", type=int, default=8,
                    help="仅当 fmt=cot+max_new=220 时可用 >1(门禁口径)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from .o1_gate2 import inject_lora, HF_DIR, ANS_MARK
    from .o1_cot import STEPS_MARK, cot_lines, cpu_pilot, eval_splits, gen_texts

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(HF_DIR)
    eos = tok.eos_token_id
    recs_all = [json.loads(l) for l in
                open(os.path.join(args.data, "samples.jsonl"),
                     encoding="utf-8")]
    train_pool = [r for r in recs_all if r["split_role"] == "train"]
    by_tpl = {}
    for r in train_pool:
        by_tpl.setdefault(r["template_id"], []).append(r)
    splits = eval_splits(args.data)
    pool = list(splits[args.split])
    if args.limit:
        pool = pool[:args.limit]

    out_root = args.out_root or (args.root.rstrip("/\\") + "_icl")
    os.makedirs(out_root, exist_ok=True)

    m = AutoModelForCausalLM.from_pretrained(HF_DIR, dtype=torch.bfloat16)
    m.eval()
    inject_lora(m)
    sd = torch.load(os.path.join(args.root, f"seed{args.seed}", args.cond,
                                 f"{args.cond}_lora.pt"), map_location="cpu")
    msd = dict(m.named_parameters())
    with torch.no_grad():
        for k, v in sd.items():
            if k in msd:
                msd[k].copy_(v.to(msd[k].dtype))
    m = m.to(device)

    def ex_block(ex):
        lines = cot_lines(ex)
        return (ex["views"]["nl"] + STEPS_MARK + "\n".join(lines) + "\n"
                + ANS_MARK + cpu_pilot.answer_text(ex))

    summary = {}
    rows_out = []
    for shots in [int(x) for x in args.shots.split(",")]:
        rng = random.Random(20261119)
        recs2 = []
        for r in pool:
            cands = [x for x in by_tpl.get(r["template_id"], [])
                     if x["sample_id"] != r["sample_id"]]
            exs = rng.sample(cands, shots) if shots and cands else []
            body = "\n\n".join(ex_block(x) for x in exs)
            r2 = dict(r)
            v2 = dict(r["views"])
            v2["nl"] = (body + "\n\n" + r["views"]["nl"]) if exs \
                else r["views"]["nl"]
            r2["views"] = v2
            recs2.append(r2)
        ids_all = gen_texts(m, tok, recs2, args.max_new, device, fmt="cot",
                            greedy_batch=args.gen_batch if shots == 0 else 1)
        ok_n, fam = 0, {}
        for r, ids in zip(recs2, ids_all):
            gen = tok.decode([t for t in ids if t != eos])
            gen = gen.split("<|endoftext|>")[0]
            ans_txt = gen.split("答案")[-1].lstrip("：: ")
            ok = cpu_pilot.verify_answer(
                r, cpu_pilot.parse_answer(r["family"], ans_txt))
            f = fam.setdefault(r["family"], [0, 0])
            f[0] += int(bool(ok)); f[1] += 1
            ok_n += int(bool(ok))
            rows_out.append({"shots": shots, "split": args.split,
                             "sample_id": r["sample_id"],
                             "family": r["family"], "ok": bool(ok),
                             "gen": gen})
        summary[shots] = {"n": len(recs2), "ok": ok_n,
                          "success": round(ok_n / max(len(recs2), 1), 4),
                          "per_family": {k: f"{a}/{b}" for k, (a, b)
                                         in sorted(fam.items())}}
        print(f"[icl] shots={shots}: {ok_n}/{len(recs2)} "
              f"= {summary[shots]['success']}  {summary[shots]['per_family']}",
              flush=True)

    base = summary.get(0, {}).get("success")
    verdict = "NO-GO(全部 <+8pp)" if base is not None and all(
        summary[s]["success"] - base < 0.08 for s in summary if s > 0) \
        else "GO(存在 ≥+8pp 条件)"
    print(f"[icl] 判读: {verdict}", flush=True)
    with open(os.path.join(out_root,
                           f"icl_s{args.seed}_{args.split}.json"), "w",
              encoding="utf-8") as f:
        json.dump({"summary": summary, "verdict": verdict}, f,
                  ensure_ascii=False, indent=1)
    with open(os.path.join(out_root,
                           f"icl_s{args.seed}_{args.split}.jsonl"), "w",
              encoding="utf-8") as f:
        for x in rows_out:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print(f"[icl] 完成 → {out_root}", flush=True)


if __name__ == "__main__":
    main()
