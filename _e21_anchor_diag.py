# -*- coding: utf-8 -*-
"""E21 诊断: 冷启动(第 1 步无历史)与暴露偏差(gold 历史上下文)读数(零训练, 需已训练权重)。

跑 E21 训练完的权重, 做两件事:
  1) 冷启动: 空历史下的第 1 步锚点生成精确率 / MAE / argmin / LM 动作准确率;
  2) 暴露偏差: teacher-forced 历史(= gold 锚点逐字节写回上下文)下, 每一步的锚点生成精确率 /
     MAE / argmin / LM 动作准确率。与自由运行(模型自产历史)的 anchor_exact_rate 对比,
     差值就是暴露偏差的规模。
不喂任何真值给模型(真值只用于统计比对)。

用法:
  python _e21_anchor_diag.py --root out_e21/anchor --tag e21diag \
      --data-dir data/e17_eval_orig --view nl_grid2d --bands deep --device cuda
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from harpll.t1_value import ACTIONS, T1Env
from harpll.train_e21_anchor import (
    ANCHOR_SEP,
    anchor_argmin,
    anchor_values,
    format_anchor,
    parse_anchor,
    step_prompt_prefix,
)


def _cut(gen_text: str) -> str:
    s = gen_text
    for stop in (" ->", "->", "\n"):
        idx = s.find(stop)
        if idx >= 0:
            s = s[:idx]
    return s


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--cond", default="F0")
    ap.add_argument("--seed", type=int, default=20261113)
    ap.add_argument("--tag", default="e21diag")
    ap.add_argument("--view", default="nl_grid2d")
    ap.add_argument("--data-dir", default="")
    ap.add_argument("--bands", default="deep")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-anchor-tokens", type=int, default=32)
    ap.add_argument("--ctx", type=int, default=3072)
    ap.add_argument("--anchor-mode", default="abs", choices=["abs", "delta"])
    ap.add_argument("--out-dir", default="out_calib")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)

    import torch
    import torch.nn.functional as F
    from transformers import StoppingCriteria, StoppingCriteriaList
    from _e21_anchor_eval import BANDS, _load_band_pool
    from harpll.t1_value import _a_ids, load_model, load_tok

    device = args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"
    tok = load_tok()
    aid = _a_ids(tok)
    aid_list = [aid[a] for a in ACTIONS]
    aid_t = torch.tensor(aid_list, device=device)
    m = load_model(args.root, args.seed, args.cond, device=device)
    m.eval()
    head_w = getattr(m, "lm_head", None) or m.model.embed_tokens

    class _Stop(StoppingCriteria):
        def __init__(self, plen):
            super().__init__()
            self.plen = plen

        def __call__(self, input_ids, scores, **kwargs):
            out = []
            for row in input_ids:
                t = tok.decode(row[self.plen:].tolist(), skip_special_tokens=True)
                out.append(("->" in t) or ("\n" in t))
            return torch.tensor(out, dtype=torch.bool, device=input_ids.device)

    def _fit_prompt(rec, history, cap):
        h = history
        prompt = step_prompt_prefix(rec, h, view=args.view)
        ids = tok(prompt)["input_ids"]
        while cap and len(ids) > cap and h:
            h = h[1:]
            prompt = step_prompt_prefix(rec, h, view=args.view)
            ids = tok(prompt)["input_ids"]
        if cap and len(ids) > cap:
            ids = ids[-cap:]
        return prompt, ids

    def gen_anchor(rec, history):
        in_cap = (args.ctx - args.max_anchor_tokens - 16) if args.ctx else 0
        prompt, ids = _fit_prompt(rec, history, in_cap)
        inp = torch.tensor([ids], device=device, dtype=torch.long)
        with torch.no_grad():
            g = m.generate(
                input_ids=inp, attention_mask=torch.ones_like(inp),
                max_new_tokens=args.max_anchor_tokens, do_sample=False,
                pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id,
                stopping_criteria=StoppingCriteriaList([_Stop(inp.shape[1])]),
            )
        txt = tok.decode(g[0, inp.shape[1]:].tolist(), skip_special_tokens=True)
        raw = _cut(txt)
        anc = raw.strip()
        raw = (" " + anc) if anc else ""
        return anc, raw, prompt

    def lm_probs(prompt, anc_raw):
        act_prompt = prompt + anc_raw + ANCHOR_SEP.rstrip()
        ids = tok(act_prompt)["input_ids"]
        if args.ctx and len(ids) > args.ctx:
            ids = ids[-args.ctx:]
        a_inp = torch.tensor([ids], device=device, dtype=torch.long)
        with torch.no_grad():
            h = m.model(input_ids=a_inp).last_hidden_state[0, -1]
            z = head_w(h).float().index_select(0, aid_t)
            p = F.softmax(z, -1).tolist()
        return {a: float(p[i]) for i, a in enumerate(ACTIONS)}

    want = [b.strip() for b in args.bands.split(",") if b.strip()]
    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()
    for band, def_dir, role in BANDS:
        if band not in want:
            continue
        pool, used_dir = _load_band_pool(args.data_dir or None, def_dir, role,
                                         args.view, limit=args.limit)
        rows = []
        # [n, exact, raw_exact, mae_sum, mae_cnt(per-neighbor), argmin, lm_ok]
        agg = defaultdict(lambda: [0, 0, 0, 0.0, 0, 0, 0])
        act_acc = [0, 0]
        for idx, rec in enumerate(pool):
            env = T1Env(rec["params"])
            acts = rec["answer"]["actions"]
            s = env.init_state()
            gold_hist = []
            for j, gact in enumerate(acts, 1):
                gvals = anchor_values(env, s, mode=args.anchor_mode)
                ganc = format_anchor(gvals, mode=args.anchor_mode)
                anc, raw, prompt = gen_anchor(rec, gold_hist)
                parsed = parse_anchor(anc)
                exact = int(parsed == gvals)
                raw_exact = int(anc == ganc)
                mae_step_sum = 0.0
                mae_step_cnt = 0
                for a in env.legal(s):
                    gv, pv = gvals[a], parsed.get(a)
                    if isinstance(gv, int) and isinstance(pv, int):
                        mae_step_sum += abs(pv - gv)
                        mae_step_cnt += 1
                step_mae = round(mae_step_sum / mae_step_cnt, 3) if mae_step_cnt else None
                best = anchor_argmin(parsed, env.legal(s))
                d0 = env.bfs(s)
                star = [a for a in env.legal(s)
                        if d0 is not None and env.bfs(env.step(s, a)) == d0 - 1]
                argmin_ok = int(bool(best) and any(a in star for a in best))
                p = lm_probs(prompt, raw)
                lm_ch = max(env.legal(s), key=lambda a: p[a])
                lm_ok = int(lm_ch in star)
                for key in ("all", "cold" if j == 1 else "tf_after"):
                    c = agg[key]
                    c[0] += 1
                    c[1] += exact
                    c[2] += raw_exact
                    c[3] += mae_step_sum
                    c[4] += mae_step_cnt
                    c[5] += argmin_ok
                    c[6] += lm_ok
                act_acc[0] += lm_ok
                act_acc[1] += 1
                rows.append([rec.get("sample_id"), j, exact, step_mae, argmin_ok,
                             lm_ok, anc, ganc])
                s = env.step(s, gact)
                gold_hist.append((ganc, gact, (s[0], s[1])))
        out = {"band": band, "n": len(pool), "steps": len(rows),
               "agg": {k: {"n": v[0], "exact": v[1],
                           "exact_rate": round(v[1] / v[0], 4) if v[0] else 0.0,
                           "raw_exact_rate": round(v[2] / v[0], 4) if v[0] else 0.0,
                           "mae": round(v[3] / v[4], 3) if v[4] else None,
                           "argmin_acc": round(v[5] / v[0], 4) if v[0] else 0.0,
                           "lm_action_acc": round(v[6] / v[0], 4) if v[0] else 0.0}
                       for k, v in agg.items()},
               "lm_action_acc": round(act_acc[0] / act_acc[1], 4) if act_acc[1] else 0.0,
               "rows": rows}
        fp = os.path.join(args.out_dir, f"e21_diag_{args.tag}_{band}.json")
        with open(fp, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False)
        print(f"[diag:{args.tag}:{band}] n={len(pool)} steps={len(rows)} "
              f"cold={out['agg'].get('cold')} tf_after={out['agg'].get('tf_after')} "
              f"all={out['agg'].get('all')} lm_action_acc={out['lm_action_acc']} "
              f"({time.time() - t0:.0f}s) -> {fp}", flush=True)
    print(f"[diag:{args.tag}] ALLDONE", flush=True)


if __name__ == "__main__":
    main()
