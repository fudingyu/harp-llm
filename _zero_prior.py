# -*- coding: utf-8 -*-
"""零模型基线:纯字母先验 vs 曼哈顿贪心 vs 协议(门控+rollout)。

动机(HANDOFF-FORMAT-V2-PROMPT §6.1 第 2 条):
  Laya/Snake 实测 —— 模型按方向词的熟悉度排序(right>left>down>up),
  并未读标签内容;拿掉方向词才被迫读标签。
  本项目的动作就是 U/D/L/R 英文方向词。

若"纯字母先验"(完全不看网格,按固定优先级取第一个合法动作)在深带
就能复现模型量级的成功率,说明模型在深带主要靠字母/方向先验,
而不是在做距离判断 ⇒ 中性化动作标签(中性名)是直接可用的杠杆。

四个策略,全部零模型、无 BFS:
  prior_fixed   固定字母序 U<D<L<R,取第一个合法
  prior_learned 用训练集 gold 动作频率当先验(带内 1044 步统计)
  manhattan     曼哈顿贪心(允许回退)
  manh_novisit  曼哈顿贪心 + 禁回访
"""
import json, os, sys, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harpll.t1_value import T1Env

BANDS = [("in", "data/pilot_v8/samples.jsonl", "ood_len"),
         ("deep", "data/ood_len3/samples.jsonl", "ood_len3")]


def man(env, s):
    return abs(s[0] - env.goal[0]) + abs(s[1] - env.goal[1])


def run(env, policy, max_steps=120):
    s = env.init_state()
    path = []
    seen = {s}
    for _ in range(max_steps):
        if env.is_goal(s) and len(path) >= env.min_answer_steps():
            break
        legal = env.legal(s)
        if not legal:
            break
        a = policy(env, s, legal, seen)
        s = env.step(s, a)
        seen.add(s)
        path.append(a)
    return path


def p_fixed(env, s, legal, seen):
    return legal[0]                      # ACTIONS 顺序 U,D,L,R


def make_p_learned(order):
    def f(env, s, legal, seen):
        return min(legal, key=lambda x: order[x])
    return f


def p_manh(env, s, legal, seen):
    return min(legal, key=lambda x: man(env, env.step(s, x)))


def p_manh_nv(env, s, legal, seen):
    nv = [a for a in legal if env.step(s, a) not in seen]
    pool = nv or legal
    return min(pool, key=lambda x: man(env, env.step(s, x)))


def rollout_score(env, s0, max_steps=60):
    s = s0
    seen = {s0}
    n = 0
    for _ in range(max_steps):
        if env.is_goal(s):
            return (1, n)
        legal = [a for a in env.legal(s) if env.step(s, a) not in seen]
        if not legal:
            return (0, n)
        cur = man(env, s)
        ms = {a: man(env, env.step(s, a)) for a in legal}
        m = min(ms.values())
        if m >= cur:
            return (0, n)
        s = env.step(s, min(x for x in legal if ms[x] == m))
        seen.add(s)
        n += 1
    return (0, n)


def p_gate_rollout_prior(env, s, legal, seen):
    """协议的门控 + rollout,但并列内用字母先验而不是模型概率。
    ⇒ 协议能给零模型带来多少,上界估计。"""
    cand = legal
    if not env.gate:
        cur = man(env, s)
        m1 = {a: man(env, env.step(s, a)) for a in legal}
        best = min(m1.values())
        if best < cur:
            cand = [a for a in legal if m1[a] == best]
        if len(cand) > 1:
            sc = {x: rollout_score(env, env.step(s, x)) for x in cand}
            b = max(sc.values())
            cand = [x for x in cand if sc[x] == b]
    return cand[0]


def load_band(path, split):
    recs = [json.loads(l) for l in open(path, encoding="utf-8")]
    return [r for r in recs if r["split_role"] == split and r["family"] == "T1"]


def gold_freq(pool):
    c = collections.Counter()
    for r in pool:
        c.update(r["answer"]["actions"])
    return c


def verify(rec, acts):
    from harpll.t1_path import verify as V
    v = V(rec["params"], acts)
    return bool(v["ok"] and v.get("optimal"))


def main():
    # 先验用带内训练池统计(train split),不用评测题,避免泄漏
    tr = [json.loads(l) for l in
          open("data/pilot_v8/samples.jsonl", encoding="utf-8")]
    tr = [r for r in tr if r["split_role"] == "train" and r["family"] == "T1"]
    freq = gold_freq(tr)
    tot = sum(freq.values())
    # 频率高的排前面
    order = {a: -freq[a] / tot for a in "UDLR"}
    print("[prior] train gold freq:", {a: round(freq[a] / tot, 3) for a in "UDLR"},
          flush=True)

    pols = [("prior_fixed", p_fixed),
            ("prior_learned", make_p_learned(order)),
            ("manhattan", p_manh),
            ("manh_novisit", p_manh_nv),
            ("gate_rollout_prior", p_gate_rollout_prior)]

    out = {}
    for tag, path, split in BANDS:
        pool = load_band(path, split)
        print(f"\n== {tag}  n={len(pool)}", flush=True)
        out[tag] = {}
        for name, pol in pols:
            ok = sum(verify(r, run(T1Env(r["params"]), pol)) for r in pool)
            out[tag][name] = [ok, len(pool)]
            print(f"   {name:20s} {ok}/{len(pool)} = {ok/len(pool):.3f}",
                  flush=True)

    json.dump(out, open("out_calib/zero_model.json", "w"),
              ensure_ascii=False, indent=1)
    print("\n[zero] saved out_calib/zero_model.json", flush=True)


if __name__ == "__main__":
    main()
