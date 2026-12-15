# -*- coding: utf-8 -*-
"""诊断 train_t3_grpo 的 pg 异常(±1e9 量级)。

对 2 题 rollout,取 2 条轨迹,逐步对照:
  A) 训练路径:整文本 offset 定位 -> forward_at_positions -> masked logp
  B) 参考路径:逐前缀 state_text+marker -> 四动作 softmax
打印每步 (pos, token 验证, mask 行, lgm 行, logp_chosen, B 路径 prob)。
"""
from __future__ import annotations

import json
import os

import torch

from .o1_gate2 import inject_lora, HF_DIR
from .t1_value import load_tok, _a_ids, state_text, ACTIONS
from .train_t3_grpo import (rollout_group, build_traj_tokens,
                            forward_at_positions, idx4_tensor)


def main():
    device = "cuda"
    torch.manual_seed(0)
    from transformers import AutoModelForCausalLM
    recs = [json.loads(l) for l in
            open("data/t2long/samples.jsonl", encoding="utf-8")][:2]
    m = AutoModelForCausalLM.from_pretrained(HF_DIR, dtype=torch.bfloat16)
    inject_lora(m, r=16, alpha=32)
    sd = torch.load("out_v8/seed20261113/F0/F0_lora.pt", map_location="cpu")
    msd = dict(m.named_parameters())
    with torch.no_grad():
        for k, v in sd.items():
            if k in msd:
                msd[k].copy_(v.to(msd[k].dtype))
    m = m.to(device).eval()
    tok = load_tok()
    aid = _a_ids(tok)
    i4 = idx4_tensor(aid, device)

    trajs, topts = rollout_group(m, tok, recs, device, aid, 4, 1.0)
    print(f"[dbg] topts={topts}", flush=True)
    for p in range(2):
        paths = [tr["path"] for tr in trajs[p]]
        toks = build_traj_tokens(tok, recs[p], paths, aid)
        for b in (0, 1):
            tr = trajs[p][b]
            print(f"[dbg] prob{p} traj{b} T={len(tr['chosen'])} "
                  f"toks_none={toks[b] is None}", flush=True)
            if toks[b] is None:
                continue
            ids_b, att_b, pos_l, act_l = toks[b]
            lg = forward_at_positions(m, ids_b.to(device), att_b.to(device),
                                      pos_l, device, i4)
            lg = lg.detach()
            for k in range(min(len(tr["chosen"]), 12)):
                legal = tr["legal"][k]
                mask = [1.0 if a in legal else 0.0 for a in ACTIONS]
                lgm = lg[k] + torch.tensor(mask, device=device
                                           ).sub(1.0) * 1e9
                lp = torch.log_softmax(lgm, -1)[tr["chosen"][k]].item()
                # B 路径:逐前缀
                pre = state_text(recs[p], tr["path"][:k]) + \
                    f"第{k + 1}步: "
                ids = tok(pre)["input_ids"]
                with torch.no_grad():
                    h = m.model(input_ids=torch.tensor([ids], device=device)
                                ).last_hidden_state[0, -1]
                    lgb = m.lm_head(h).float()[i4]
                pb = torch.softmax(lgb, -1)[tr["chosen"][k]].item()
                print(f"  k={k} act={ACTIONS[tr['chosen'][k]]} "
                      f"legal={legal} mask={mask} "
                      f"lgm={[round(float(x), 2) for x in lgm]} "
                      f"logpA={lp:.3f} probB={pb:.4f}", flush=True)
            print(f"  R={tr['R']:.1f} ok={tr['ok']}", flush=True)


if __name__ == "__main__":
    main()
