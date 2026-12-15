# -*- coding: utf-8 -*-
"""E18 损失改造的基础件:给每条记录标出"动作 token 位置 → 最优动作集 / 合法动作集"。

按 Hydrogen Q3 的规格:
  - 在 `{act}` token 位置上,主损失用**均匀软目标** q(a) = 1/|A*(s)|(A* = 合法且落在最短路上的动作);
  - 另加**成对 hinge** margin(γ=2.0, λ_m=0.5),作用于全状态的所有合法非最优动作;
  - 不做位置加权(实验 7 已证此路错),不改变各位置 w=1 的占比。

定位用 tokenizer 的 offset_mapping(与 train_wdet 同一做法):
  - 逐字符找 `第k步: <动作>` 里动作字母的字符偏移,再映射到 token 下标;
  - 不能用"子串重 tokenize 再数长度",BPE 边界不保证一致。

本模块只做标注(零 GPU),训练脚本 train_e18_soft.py 用它。
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ACTIONS = ("U", "D", "L", "R")


def action_sets(rec):
    """沿金标路径,对每一步给出 (A_star 里四个动作的下标列表, 合法非最优下标列表)。

    返回 list[ (a_star_idx, bad_idx) ],与 rec["answer"]["actions"] 等长。
    动作下标按 ACTIONS = (U, D, L, R)。
    """
    from harpll.t1_value import T1Env

    env = T1Env(rec["params"])
    s = env.init_state()
    out = []
    for a in rec["answer"]["actions"]:
        d0 = env.bfs(s)
        legal = env.legal(s)
        star, bad = [], []
        for i, x in enumerate(ACTIONS):
            if x not in legal:
                continue
            d1 = env.bfs(env.step(s, x))
            ok = (d1 is not None and d0 is not None and d1 == d0 - 1)
            (star if ok else bad).append(i)
        out.append((star, bad))
        s = env.step(s, a)
    return out


def locate_action_tokens(rec, tok, view="nl", summary_every=0, rel=False,
                         chunk=0):
    """返回 dict: token 下标 -> (star_idx, bad_idx, gold_idx)。

    先按与 build_rows 完全相同的拼接拿到 text;再按 offset_mapping 定位。
    """
    from harpll.o1_cot import ANS_MARK, STEPS_MARK, cot_lines
    from harpll import pilot as cpu_pilot
    from harpll.t1_value import state_text

    head = state_text(rec, [], view=view)  # 只取视角文本(不含 STEPS_MARK)
    # state_text 在 head 末尾带 STEPS_MARK;build_rows 里 head 是 views[v],分隔符单独加
    if head.endswith(STEPS_MARK):
        head = head[: -len(STEPS_MARK)]
    lines = cot_lines(rec, 1)
    text = head + STEPS_MARK + "\n".join(lines) + "\n" + ANS_MARK \
        + cpu_pilot.answer_text(rec)

    enc = tok(text, return_offsets_mapping=True)
    offs = enc["offset_mapping"]
    ids = enc["input_ids"]

    sets = action_sets(rec)
    out = {}
    base = len(head + STEPS_MARK)
    cur = base
    for i, ln in enumerate(lines):
        # 行形如 "第1步: D, 走后位置=(1,0)"
        pos = ln.index(": ") + 2
        ch = cur + pos
        tidx = None
        for j, (cs, ce) in enumerate(offs):
            if cs <= ch < ce:
                tidx = j
                break
        if tidx is None:
            cur += len(ln) + 1
            continue
        gold_ch = ln[pos]
        gold_idx = ACTIONS.index(gold_ch) if gold_ch in ACTIONS else None
        star, bad = sets[i] if i < len(sets) else ([], [])
        out[tidx] = (tuple(star), tuple(bad), gold_idx)
        cur += len(ln) + 1
    return out, ids, text


if __name__ == "__main__":
    import json
    from harpll.t1_value import load_tok

    tok = load_tok()
    path = sys.argv[1] if len(sys.argv) > 1 else "data/ood_len3/samples.jsonl"
    view = sys.argv[2] if len(sys.argv) > 2 else "nl"
    from harpll.render_grid2d import grid_text

    recs = [json.loads(l) for l in open(path, encoding="utf-8")]
    recs = [r for r in recs if r.get("family") == "T1"][:30]
    n_ok = n_tot = 0
    star_hist = {}
    for r in recs:
        if view == "nl_grid2d":
            r["views"]["nl_grid2d"] = grid_text(r["params"])
        info, ids, text = locate_action_tokens(r, tok, view=view)
        steps = len(r["answer"]["actions"])
        n_ok += (len(info) == steps)
        n_tot += 1
        for _, (st, bad, g) in info.items():
            star_hist[len(st)] = star_hist.get(len(st), 0) + 1
            # 校验:该位置的 token 解码出来应当是动作字母
            dec = tok.decode([ids[_]])
            assert dec.strip() in ACTIONS, (r["sample_id"], repr(dec))
    print(f"[soft] 题 {n_tot},步数全对齐 {n_ok}/{n_tot}")
    print("[soft] |A*| 分布:", dict(sorted(star_hist.items())))
    print("[soft] 解码抽检通过(动作字母)")
