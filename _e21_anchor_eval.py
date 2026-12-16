# -*- coding: utf-8 -*-
"""E21 (路线 B) 100% 自回归锚点自由运行评测(零表 / 零 BFS / 零 Oracle)。

每一步:
  1) 输入历史上下文 + "第k步: 四邻D: "
  2) 模型自回归生成四邻距离锚点文本(如 "U=12,D=14,L=X,R=10"),直到输出 " -> 动作:" 或换行
  3) 在 " -> 动作: " 之后由 LM 头读取 ("U","D","L","R") 四个动作概率(仅合法动作内选 argmax;
     --action-mode parse 可选对照:直接按模型自己写出的锚点 argmin 选步,用于诊断锚点与动作一致性)
  4) 将模型自己写出的锚点、动作与新位置追加回历史上下文,继续下一步(绝不注入真值锚点)。

离线诊断指标(仅用于统计,不喂给模型):
  - 整轨成功率(in/mid/deep,按 template_id 拆分,单独报非门类 corridor+rooms)
  - 锚点解析成功率、合法可达邻居 MAE、四邻完全一致率、锚点 argmin 命中 A*(s) 率
  - LM 选步与自回归锚点 argmin 一致率(拆清“算错距离”vs“算对但没按最小走”)

用法:
  python _e21_anchor_eval.py --root out_e21/anchor --tag e21_orig \
      --data-dir data/e17_eval_orig --view nl_grid2d --device cuda
  python _e21_anchor_eval.py --root out_e21/anchor --tag e21_smoke \
      --data-dir data/e17_eval_orig --view nl_grid2d --smoke --limit 3 --device cuda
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
    parse_anchor,
    state_text_anchor,
    step_prompt_prefix,
)

BANDS = (
    ("in", "data/pilot_v8", "ood_len"),
    ("mid", "data/ood_len2", "ood_len2"),
    ("deep", "data/ood_len3", "ood_len3"),
)
MAX_STEPS = 120


def _cut_anchor_text(gen_text: str) -> str:
    """从自回归续写中截取 ' -> 动作:' 或换行前的四邻锚点原文(保留前导空白)。"""
    s = gen_text
    for stop in (" ->", "->", "\n"):
        idx = s.find(stop)
        if idx >= 0:
            s = s[:idx]
    return s


def _extract_anchor_str(gen_text: str) -> str:
    """从自回归续写中截取 ' -> 动作:' 或换行前的四邻锚点文本(去首尾空白)。"""
    return _cut_anchor_text(gen_text).strip()


def _load_band_pool(data_dir: str | None, default_dir: str, split_role: str,
                    view: str, limit: int = 0) -> tuple[list[dict], str]:
    ddir = data_dir or default_dir
    path = os.path.join(ddir, "samples.jsonl")
    with open(path, encoding="utf-8") as f:
        recs = [json.loads(line) for line in f if line.strip()]
    pool = [
        r for r in recs
        if r.get("family") == "T1"
        and r.get("split_role") == split_role
        and not r["answer"].get("unreachable")
    ]
    if limit > 0:
        pool = pool[:limit]
    if view and view != "nl":
        missing = [r.get("sample_id") for r in pool if view not in (r.get("views") or {})]
        if missing:
            raise KeyError(
                f"评测集 {path} ({split_role}) 有 {len(missing)} 条缺少视角 '{view}': {missing[:5]}"
            )
    return pool, ddir


def eval_band(m, tok, aid: dict[str, int], pool: list[dict], band: str,
              view: str, anchor_mode: str, action_mode: str,
              max_anchor_tokens: int, ctx: int, device: str):
    import torch
    import torch.nn.functional as F

    head_w = getattr(m, "lm_head", None) or m.model.embed_tokens
    aid_list = [aid[a] for a in ACTIONS]
    aid_t = torch.tensor(aid_list, device=device, dtype=torch.long)

    from transformers import StoppingCriteria, StoppingCriteriaList

    class _AnchorStop(StoppingCriteria):
        """生成到 '->' 或换行即停,不必把整行锚点后 32 token 跑满。"""

        def __init__(self, prompt_len: int):
            super().__init__()
            self.prompt_len = prompt_len

        def __call__(self, input_ids, scores, **kwargs):
            stop = []
            for row in input_ids:
                txt = tok.decode(
                    row[self.prompt_len:].tolist(), skip_special_tokens=True
                )
                stop.append(("->" in txt) or ("\n" in txt))
            return torch.tensor(stop, dtype=torch.bool, device=input_ids.device)

    def _cap_ids(ids, rec, cap):
        """兜底截断: 超长时保留题面头部 + 最近尾部."""
        if not cap or len(ids) <= cap:
            return ids
        head_ids = tok(state_text_anchor(rec, [], view=view))["input_ids"]
        keep = cap - len(head_ids)
        if keep <= 8:
            return ids[-cap:]
        return head_ids + ids[len(ids) - keep:]

    def _fit_step_prompt(rec, history, cap):
        """超长时按完整历史步丢弃最早条目,避免在任意 token 边界切碎步骤行."""
        h = history
        prompt = step_prompt_prefix(rec, h, view=view)
        ids = tok(prompt)["input_ids"]
        while cap and len(ids) > cap and h:
            h = h[1:]
            prompt = step_prompt_prefix(rec, h, view=view)
            ids = tok(prompt)["input_ids"]
        if cap and len(ids) > cap:
            ids = _cap_ids(ids, rec, cap)
        return prompt, ids

    free = []
    rows = []
    by_tmpl = defaultdict(lambda: [0, 0])  # [ok, total]
    n_steps = n_parse_ok = n_exact = n_argmin_hit = n_agree = n_opt = 0
    mae_sum = 0.0
    mae_cnt = 0
    hit_max = 0

    for idx, rec in enumerate(pool):
        env = T1Env(rec["params"])
        s = env.init_state()
        history: list[tuple[str, str, tuple[int, int]]] = []
        sid = rec.get("sample_id", f"{band}_{idx}")
        tmpl = rec.get("template_id", "unknown")
        first_err = None
        ok = 0

        for j in range(1, MAX_STEPS + 1):
            legal = env.legal(s)
            if not legal:
                break
            in_cap = (ctx - max_anchor_tokens - 16) if ctx else 0
            prompt, in_ids = _fit_step_prompt(rec, history, in_cap)
            inp = torch.tensor([in_ids], device=device, dtype=torch.long)
            att = torch.ones_like(inp)

            with torch.no_grad():
                gen = m.generate(
                    input_ids=inp,
                    attention_mask=att,
                    max_new_tokens=max_anchor_tokens,
                    do_sample=False,
                    pad_token_id=tok.eos_token_id,
                    eos_token_id=tok.eos_token_id,
                    stopping_criteria=StoppingCriteriaList([_AnchorStop(inp.shape[1])]),
                )
            new_ids = gen[0, inp.shape[1]:].tolist()
            gen_txt = tok.decode(new_ids, skip_special_tokens=True)
            anc_raw = _cut_anchor_text(gen_txt)
            anc_str = anc_raw.strip()
            # 提示词末尾是 "四邻D:"(无空格);训练文本此处锚点首 token 是 " U"(带空格),
            # 统一规整为单前导空格且无尾空格,避免模型在 "->" 前多吐空格导致双空格错位
            anc_raw = (" " + anc_str) if anc_str else ""
            parsed = parse_anchor(anc_str)

            # 在模型自己生成的锚点后拼上 " -> 动作:"(不带尾空格!),前向读出动作分布。
            # 训练期动作 token 是 " R"/" D"(带前导空格)且由 ":"(25) 位置的 hidden 预测;
            # 若这里保留 ANCHOR_SEP 的尾空格,会多出 token 220 ' ',hidden 错位一位。
            act_prompt = prompt + anc_raw + ANCHOR_SEP.rstrip()
            act_ids = _cap_ids(tok(act_prompt)["input_ids"], rec, ctx or 0)
            a_inp = torch.tensor([act_ids], device=device, dtype=torch.long)
            with torch.no_grad():
                h_last = m.model(input_ids=a_inp).last_hidden_state[0, -1]
                z = head_w(h_last).float()
                z4 = z.index_select(0, aid_t)
                p4 = F.softmax(z4, dim=-1).tolist()
            p_map = {a: float(p4[i]) for i, a in enumerate(ACTIONS)}
            lm_choice = max(legal, key=lambda a: p_map[a])
            anc_best = anchor_argmin(parsed, legal)

            if action_mode == "parse" and anc_best:
                chosen = max(anc_best, key=lambda a: p_map[a])
            else:
                chosen = lm_choice

            # 离线诊断(仅统计,不参与决策)
            gt_vals = anchor_values(env, s, mode=anchor_mode)
            d0 = env.bfs(s)
            d_next = env.bfs(env.step(s, chosen))
            step_opt = int(d0 is not None and d_next is not None and d_next == d0 - 1)
            if not step_opt and first_err is None:
                first_err = j

            parse_ok = int(all(parsed[a] is not None for a in ACTIONS))
            exact_ok = int(parsed == gt_vals)
            star_acts = [
                a for a in legal
                if d0 is not None and env.bfs(env.step(s, a)) == d0 - 1
            ]
            argmin_hit = int(bool(anc_best) and any(a in star_acts for a in anc_best))
            agree = int(bool(anc_best) and (lm_choice in anc_best))

            for a in legal:
                gv, pv = gt_vals[a], parsed.get(a)
                if isinstance(gv, int) and isinstance(pv, int):
                    mae_sum += abs(pv - gv)
                    mae_cnt += 1

            n_steps += 1
            n_parse_ok += parse_ok
            n_exact += exact_ok
            n_argmin_hit += argmin_hit
            n_agree += agree
            n_opt += step_opt

            rows.append([
                sid, band, tmpl, j, list(s), anc_str, chosen,
                step_opt, parse_ok, exact_ok, argmin_hit, agree,
            ])

            s = env.step(s, chosen)
            history.append((anc_str, chosen, (s[0], s[1])))
            if env.is_goal(s):
                # 与 E12/E17–E20 口径一致:必须恰好走到最优长度才算对
                ok = int(len(history) == len(rec["answer"]["actions"]))
                break

        if not ok and len(history) >= MAX_STEPS:
            hit_max += 1
        free.append([sid, len(history), ok, tmpl, first_err])
        by_tmpl[tmpl][1] += 1
        by_tmpl[tmpl][0] += ok

    n_tot = len(pool)
    n_ok = sum(x[2] for x in free)
    non_gate_tot = sum(v[1] for k, v in by_tmpl.items() if "gate" not in k.lower())
    non_gate_ok = sum(v[0] for k, v in by_tmpl.items() if "gate" not in k.lower())

    summary = {
        "band": band,
        "ok": n_ok,
        "total": n_tot,
        "acc": round(n_ok / n_tot, 4) if n_tot else 0.0,
        "non_gate_ok": non_gate_ok,
        "non_gate_total": non_gate_tot,
        "hit_max_steps": hit_max,
        "by_template": {k: f"{v[0]}/{v[1]}" for k, v in sorted(by_tmpl.items())},
        "steps": n_steps,
        "step_opt_rate": round(n_opt / n_steps, 4) if n_steps else 0.0,
        "anchor_parse_rate": round(n_parse_ok / n_steps, 4) if n_steps else 0.0,
        "anchor_exact_rate": round(n_exact / n_steps, 4) if n_steps else 0.0,
        "anchor_mae": round(mae_sum / mae_cnt, 3) if mae_cnt else None,
        "anchor_argmin_acc": round(n_argmin_hit / n_steps, 4) if n_steps else 0.0,
        "lm_anchor_agree_rate": round(n_agree / n_steps, 4) if n_steps else 0.0,
    }
    return summary, free, rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="训练输出根目录,如 out_e21/anchor")
    ap.add_argument("--cond", default="F0")
    ap.add_argument("--seed", type=int, default=20261113)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--view", default="nl_grid2d")
    ap.add_argument("--data-dir", default="")
    ap.add_argument("--bands", default="in,mid,deep")
    ap.add_argument("--anchor-mode", default="abs", choices=["abs", "delta"])
    ap.add_argument("--action-mode", default="lm", choices=["lm", "parse"])
    ap.add_argument("--max-anchor-tokens", type=int, default=32)
    ap.add_argument("--ctx", type=int, default=3072)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out-dir", default="out_calib")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)

    import torch
    from harpll.t1_value import _a_ids, load_model, load_tok

    device = args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"
    tok = load_tok()
    aid = _a_ids(tok)
    m = load_model(args.root, args.seed, args.cond, device=device)
    m.eval()

    want_bands = [b.strip() for b in args.bands.split(",") if b.strip()]
    os.makedirs(args.out_dir, exist_ok=True)
    limit = args.limit or (3 if args.smoke else 0)
    t0 = time.time()

    all_summaries = {}
    for band, def_dir, split_role in BANDS:
        if band not in want_bands:
            continue
        pool, used_dir = _load_band_pool(
            args.data_dir or None, def_dir, split_role, args.view, limit=limit
        )
        summary, free, rows = eval_band(
            m, tok, aid, pool, band, args.view, args.anchor_mode,
            args.action_mode, args.max_anchor_tokens, args.ctx, device,
        )
        all_summaries[band] = summary
        out_path = os.path.join(args.out_dir, f"e21_{args.tag}_{band}.json")
        payload = {
            "provenance": {
                "root": args.root,
                "seed": args.seed,
                "cond": args.cond,
                "view": args.view,
                "data_dir": used_dir,
                "anchor_mode": args.anchor_mode,
                "action_mode": args.action_mode,
                "ctx": args.ctx,
            },
            "summary": summary,
            "free": free,
            "rows": rows,
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)
        print(
            f"[e21:{args.tag}:{band}] {summary['ok']}/{summary['total']} "
            f"(非门类 {summary['non_gate_ok']}/{summary['non_gate_total']}) "
            f"parse={summary['anchor_parse_rate']:.3f} mae={summary['anchor_mae']} "
            f"argmin={summary['anchor_argmin_acc']:.3f} agree={summary['lm_anchor_agree_rate']:.3f} "
            f"max120={summary['hit_max_steps']} ({time.time() - t0:.0f}s)",
            flush=True,
        )
        if args.smoke:
            assert len(free) == len(pool) and len(rows) > 0, "冒烟输出为空"
            assert summary["anchor_parse_rate"] > 0.5, (
                f"冒烟失败: 锚点解析率过低 ({summary['anchor_parse_rate']})"
            )

    if args.smoke:
        print(f"[e21:{args.tag}] SMOKE PASS", flush=True)


if __name__ == "__main__":
    main()
