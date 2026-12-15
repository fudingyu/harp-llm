# -*- coding: utf-8 -*-
"""P2 第一梯队:CoT 零训练探测(复用 B0@seed1 LoRA,不改模型)。

依据:smallmodel-lab cells_qwen08——0.8B 数学题"正文写步骤"5%→65%(13×),
其他杠杆(think 通道/few-shot/投票/重试)全部无效。HARP 此前全部实验都是
"直接报答案"格式——本探测检验:换 CoT 格式能否解锁 ood 生成。

条件(T2-ood 12 条主测,T1/T4 各 12/20 条辅测):
  C0  直接答案(复刻 B0 eval 口径,对齐用)
  C1  CoT-zero:步骤化提示词,零示例
  C2  CoT-1shot:给 1 个带完整步骤的 train 示范(iid_train[0],非 ood)
判据(预注册):T2-ood 上任一 CoT 条件 ≥6/12(超 B0 基线 +2)→ 假设存活,
  进入训练轮(CoT-SFT ± 步级 JEPA);否则 CoT 路线判负。
用法: python -m harpll.cot_probe --families T2
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch

from .o1_gate2 import inject_lora, HF_DIR, ANS_MARK
from . import pilot as cpu_pilot

CKPT = "out/o1_matrix_v1/seed20261113/B0/B0_lora.pt"
DATA = "out/pilot_v2/samples.jsonl"
MAX_NEW = 220          # CoT 需要更多 token(数学 65% 时 avg 157 tok)
STOPS = ["</s>"]


COT_INSTR = {
    "T2": ("请一步步求解：每做一次转移，写一行「第k步: 源→目标:数量, 转移后各容器量=(...)」；"
           "检查不超过容量、不违反规则；最后一行写:答案: <操作序列>。"),
    "T1": ("请一步步求解：每走一步，写一行「第k步: 方向, 走后位置=(x,y)」；"
           "注意障碍与门规则；最后一行写:答案: <移动序列>。"),
    "T4": ("请一步步执行程序：每执行一条语句或一轮循环，写一行变量当前值；"
           "最后一行写:答案: <整数>。"),
}

ONE_SHOT = {
    "T2": ("题目:有 3 个容器 c0..c2。初始量 = (2, 0, 0)，容量 = (5, 5, 5)。"
           "允许转移方向：c0→c1、c1→c2。规则：无。每次转移需指定源、目标与数量；"
           "转出后源不为负，转入后不超过容量。目标是最终各容器量达到 = (0, 2, 2)，"
           "步数不超过 4。请给出操作序列（如 c0→c1:3）。",
           "第1步: c0→c1:2, 转移后各容器量=(0,2,0)\n"
           "第2步: c1→c2:2, 转移后各容器量=(0,0,2)\n"
           "答案: c0→c1:2;c1→c2:2"),
}


def load_model():
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(HF_DIR)
    m = AutoModelForCausalLM.from_pretrained(HF_DIR, dtype=torch.float32)
    sd = torch.load(CKPT, map_location="cpu")
    inject_lora(m)
    msd = dict(m.named_parameters())
    with torch.no_grad():
        for k, v in sd.items():
            if k in msd:
                msd[k].copy_(v)
    m.eval()
    return m, tok


@torch.no_grad()
def gen(m, tok, prompt, max_new=MAX_NEW):
    ids = tok(prompt)["input_ids"][-512:]
    for _ in range(max_new):
        lg = m(input_ids=torch.tensor([ids])).logits
        nxt = int(lg[0, -1].argmax())
        if nxt == tok.eos_token_id:
            break
        ids = ids + [nxt]
    text = tok.decode(ids)
    for s in STOPS:
        text = text.split(s)[0]
    return text.split(ANS_MARK)[-1]


def extract_answer(fam, text):
    """从 CoT 尾部提取答案行;失败退回整段交给 parse(它自带容错)。"""
    for line in reversed([l.strip() for l in text.strip().splitlines()]):
        if line.startswith("答案:"):
            return line[len("答案:"):].strip()
    return text.strip()[-120:]


def eval_cond(m, tok, recs, fam, mode):
    ok, detail = 0, []
    for r in recs:
        if mode == "C0":
            prompt = r["views"]["nl"] + ANS_MARK
        else:
            parts = [COT_INSTR[fam], "", r["views"]["nl"]]
            if mode == "C2":
                q, a = ONE_SHOT[fam]
                parts = [COT_INSTR[fam], "", "例题:" + q, "解答:" + a, "", "题目:" + r["views"]["nl"]]
            else:
                parts = [COT_INSTR[fam], "", "题目:" + r["views"]["nl"]]
            prompt = "\n".join(parts) + "\n解答:"
        out = gen(m, tok, prompt)
        ans = extract_answer(fam, out) if mode != "C0" else out
        good = bool(cpu_pilot.verify_answer(
            r, cpu_pilot.parse_answer(fam, ans)))
        ok += int(good)
        detail.append(int(good))
    return {"n": len(recs), "ok": ok, "success": round(ok / len(recs), 3),
            "detail": detail}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", default="T2")
    ap.add_argument("--out", default="out/p2_cot_probe.json")
    args = ap.parse_args(argv)
    m, tok = load_model()
    recs = [json.loads(l) for l in open(DATA, encoding="utf-8")]
    res = {"meta": {"ckpt": CKPT, "max_new": MAX_NEW,
                    "basis": "smallmodel-lab cells_qwen08: CoT 5%->65%"}}
    for fam in args.families.split(","):
        pool = [r for r in recs if r["family"] == fam
                and r["split_role"] == "ood_comp"]
        for mode in ("C0", "C1", "C2"):
            t0 = time.time()
            r = eval_cond(m, tok, pool, fam, mode)
            res[f"{fam}.{mode}"] = r
            print(f"[{fam}|{mode}] {r['ok']}/{r['n']} = {r['success']:.3f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(res, f, ensure_ascii=False, indent=2)
    print("saved →", args.out)


if __name__ == "__main__":
    main()
