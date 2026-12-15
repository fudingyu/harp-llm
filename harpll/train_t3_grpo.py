# -*- coding: utf-8 -*-
"""T3(2026-11-28):GRPO + PBRS 势形成形,0.8B LoRA on-policy。

修复 T2L 崩溃的两个根因:状态分布 on-policy(学生自己 rollout);
目标为整轨迹势形回报的组内标准化优势(非 argmax margin)。

- 策略 π(a|s) = softmax(mask 到合法动作的四动作 logits);
- 奖励 r_t = Φ(s_{t+1})−Φ(s_t),Φ=−BFS(教科书 PBRS,不可 hack);
  终止 bonus:到目标且 len==topt +3;到目标但更长 +3−(len−topt);
  未达/入不可达区 −2;
- 优势 = 组内 (R−mean)/(std+1e-4),裁剪 ±3;组内无差异跳过;
- 正则:熵 bonus(ent_coef)+ 对 v8 参考策略 4-way KL 锚(kl_coef);
- 回放:每 update p=0.2 改跑原始 pilot_v8 CoT CE;
- 训练侧:整条轨迹一次前向 + offset 定位动作 token(token 化不可解析
  时回退逐前缀前向,回退率入日志);
- 监控:每 eval_every 次 update 对 ood_len 50 题无门控 greedy 评测,
  只记录不选 ckpt;停机条件冻结于 PREREG §13.2。

用法(VPS):
  python -m harpll.train_t3_grpo --seed 20261113 --data data/t2long \
      --out-root out_t3 --updates 600
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

import torch

from .o1_gate2 import inject_lora, HF_DIR, lora_rank, lora_alpha
from .t1_value import T1Env, state_text, ACTIONS
from .o1_cot import STEPS_MARK, build_rows


# ---------- 基础前向 ----------

def batch_logits(model, tok, texts, device, chunk=None):
    """右 pad 批量前向,取每条最后非 pad 位置的词表 logits。

    分块前向(`HARP_EVAL_CHUNK` 指定条数/块,**默认 0=不分块**,与历史读数逐位可比):
    4B 基座上全 50 题一次前向约 3 万 token,会顶满 24GB;设 8 后逐条结果不变
    (右 pad + mask,每行有效前缀一致)。"""
    if chunk is None:
        chunk = int(os.environ.get("HARP_EVAL_CHUNK", "0"))
    if chunk <= 0:
        chunk = max(len(texts), 1)
    outs = []
    with torch.no_grad():
        for i in range(0, len(texts), chunk):
            enc = tok(texts[i:i + chunk], padding=True, return_tensors="pt")
            ids = enc["input_ids"].to(device)
            att = enc["attention_mask"].to(device)
            h = model.model(input_ids=ids,
                            attention_mask=att).last_hidden_state
            last = att.sum(1) - 1
            head = getattr(model, "lm_head", None) or model.model.embed_tokens
            hh = h[torch.arange(h.size(0), device=device), last]
            outs.append(head(hh).float())
    return torch.cat(outs)


def idx4_tensor(aid, device):
    return torch.tensor([aid[a] for a in ACTIONS], device=device)


# ---------- rollout(on-policy,2 题联合批量) ----------

def rollout_group(model, tok, recs, device, aid, G, temp):
    envs = [T1Env(r["params"]) for r in recs]
    topts = [e.bfs(e.init_state()) for e in envs]
    if any(t is None for t in topts):
        return None, None
    trajs = [[{"path": [], "legal": [], "chosen": [], "rews": [],
               "s": envs[p].init_state(), "done": False, "unreach": False}
              for _ in range(G)] for p in range(len(recs))]
    i4 = idx4_tensor(aid, device)
    maxT = max(topts) + 8
    for _t in range(maxT):
        texts, owners = [], []
        for p in range(len(recs)):
            for g, tr in enumerate(trajs[p]):
                if tr["done"]:
                    continue
                s = tr["s"]
                topt = topts[p]
                if envs[p].is_goal(s) and len(tr["path"]) >= topt:
                    tr["done"] = True
                    continue
                if len(tr["path"]) >= topt + 8 or not envs[p].legal(s):
                    tr["done"] = True
                    continue
                texts.append(state_text(recs[p], tr["path"])
                             + f"第{len(tr['path']) + 1}步: ")
                owners.append((p, g, envs[p].legal(s)))
        if not texts:
            break
        mask_rows = [[1.0 if a in legal else 0.0 for a in ACTIONS]
                     for (_p, _g, legal) in owners]
        with torch.no_grad():
            lg = batch_logits(model, tok, texts, device)[:, i4]
            mask_t = torch.tensor(mask_rows, device=device)
            pm = torch.softmax((lg + (mask_t - 1.0) * 1e9) / temp, -1)
        for b, (p, g, legal) in enumerate(owners):
            tr = trajs[p][g]
            ai = int(torch.multinomial(pm[b], 1))
            a = ACTIONS[ai]
            s = tr["s"]
            ns = envs[p].step(s, a)
            tr["legal"].append(legal)
            tr["chosen"].append(ai)
            tr["path"].append((a, ns))
            d_cur = envs[p].bfs(s)
            d_new = envs[p].bfs(ns)
            if d_new is None:
                tr["rews"].append(-1.0)
                tr["unreach"] = True
                tr["done"] = True
                continue
            tr["rews"].append(float(d_cur - d_new))
            tr["s"] = ns
    for p in range(len(recs)):
        topt = topts[p]
        for tr in trajs[p]:
            s = tr["s"]
            if tr["unreach"]:
                term = -2.0
            elif envs[p].is_goal(s):
                term = 3.0 - max(0, len(tr["path"]) - topt)
            else:
                term = -2.0
            tr["term"] = term
            tr["R"] = sum(tr["rews"]) + term
            tr["ok"] = int(envs[p].is_goal(s) and len(tr["path"]) == topt)
    return trajs, topts


# ---------- 训练侧:整轨迹一次前向取逐动作 logits ----------

def build_traj_tokens(tok, rec, paths, aid):
    """对每条轨迹做整文本 token 化 + offset 定位动作 token。
    返回 [(ids, att, pos_list, act_list)] 或 None(fallback)。"""
    texts = [state_text(rec, p) for p in paths]
    enc = tok(texts, padding=True, return_offsets_mapping=True,
              return_tensors="pt")
    ids = enc["input_ids"]
    offs = enc["offset_mapping"].tolist()
    head_len = len(rec["views"]["nl"]) + len(STEPS_MARK)
    out = []
    for b, p in enumerate(paths):
        off_b = offs[b]
        pos, acts = [], []
        ok = True
        char = head_len
        for k, (a, s) in enumerate(p):
            line = f"第{k + 1}步: {a}, 走后位置=({s[0]},{s[1]})\n"
            pa = char + line.index(a)
            j = None
            for i2, (st, en) in enumerate(off_b):
                if st <= pa < en:
                    j = i2
                    break
            if j is None or j == 0 or int(ids[b][j]) != aid[a]:
                ok = False
                break
            pos.append(j - 1)
            acts.append(ACTIONS.index(a))
            char += len(line)
        if not ok:
            out.append(None)
            continue
        out.append((ids[b], enc["attention_mask"][b], pos, acts))
    return out


def forward_at_positions(model, ids_t, att_t, pos_list, device, i4):
    """单条轨迹:一次前向取各动作位置的 4 动作 logits [T,4]。"""
    h = model.model(input_ids=ids_t.unsqueeze(0),
                    attention_mask=att_t.unsqueeze(0)
                    ).last_hidden_state[0]
    head = getattr(model, "lm_head", None) or model.model.embed_tokens
    pl = torch.tensor(pos_list, device=device)
    return head(h[pl]).float()[:, i4]


def traj_prefix_logits(model, tok, rec, path, device, i4):
    """慢路径:逐前缀前向(整文本 token 化不可解析时)。"""
    lgs = []
    for k in range(len(path)):
        pre = state_text(rec, path[:k]) + f"第{k + 1}步: "
        enc = tok(pre)["input_ids"]
        head = getattr(model, "lm_head", None) or model.model.embed_tokens
        h = model.model(input_ids=torch.tensor([enc], device=device)
                        ).last_hidden_state[0, -1]
        lgs.append(head(h).float()[i4])
    return torch.stack(lgs)


# ---------- 监控评测(无门控 greedy,批量 lockstep) ----------

def eval_passk(model, tok, aid, pool, device, k, temp=1.0,
               view="", rel=False, replan=0, frontier_layers=0):
    """动作级 pass@k:每题 k 条采样轨迹(要求精确最优长度),支持 view/rel/replan/frontier。"""
    was_training = model.training
    model.eval()
    i4 = idx4_tensor(aid, device)
    vals = []
    with torch.no_grad():
        for rec in pool:
            env = T1Env(rec["params"])
            s0 = env.init_state()
            topt = env.bfs(s0)
            if topt is None:
                vals.append(0.0)
                continue
            trajs = [{"path": [], "s": s0, "done": False, "ok": 0}
                     for _ in range(k)]
            for _t in range(topt + 8):
                alive, texts = [], []
                for tr in trajs:
                    if tr["done"]:
                        continue
                    s = tr["s"]
                    if env.is_goal(s):
                        tr["done"] = True
                        tr["ok"] = int(len(tr["path"]) == topt)
                        continue
                    legal = env.legal(s)
                    if len(tr["path"]) >= topt + 8 or not legal:
                        tr["done"] = True
                        continue
                    if view == "nl_frontier":
                        from .frontier import state_text_frontier
                        txt = (state_text_frontier(rec, tr["path"],
                                                   max_layers=frontier_layers)
                               + f"第{len(tr['path']) + 1}步: ")
                    elif rel:
                        dd = env.bfs(s)
                        txt = (state_text(rec, tr["path"], rel=True,
                                          chunk=replan, view=view or "nl")
                               + f"还剩{0 if dd is None else dd}步: ")
                    else:
                        txt = (state_text(rec, tr["path"], chunk=replan,
                                          view=view or "nl")
                               + f"第{len(tr['path']) + 1}步: ")
                    texts.append(txt)
                    alive.append((tr, legal))
                if not alive:
                    break
                mask_rows = [[1.0 if a in legal else 0.0 for a in ACTIONS]
                             for (_tr, legal) in alive]
                lg = batch_logits(model, tok, texts, device)[:, i4]
                mask_t = torch.tensor(mask_rows, device=device)
                pm = torch.softmax((lg + (mask_t - 1.0) * 1e9) / temp, -1)
                for b, (tr, legal) in enumerate(alive):
                    ai = int(torch.multinomial(pm[b], 1))
                    ns = env.step(tr["s"], ACTIONS[ai])
                    tr["path"].append((ACTIONS[ai], ns))
                    tr["s"] = ns
            vals.append(1.0 if any(tr["ok"] for tr in trajs) else 0.0)
    if was_training:
        model.train()
    return round(sum(vals) / max(len(vals), 1), 4)


def eval_greedy(model, tok, aid, pool, device, summary_every=0, rel=False,
                replan=0, view="", frontier_layers=0):
    was_training = model.training
    model.eval()
    envs = [T1Env(r["params"]) for r in pool]
    states = [e.init_state() for e in envs]
    paths = [[] for _ in pool]
    topts = [e.bfs(s) for e, s in zip(envs, states)]
    oks = [0] * len(pool)
    ents, opts = [], []
    i4 = idx4_tensor(aid, device)
    active = [i for i in range(len(pool)) if topts[i] is not None]
    maxT = max((topts[i] or 0) + 8 for i in active) if active else 0
    for _t in range(maxT):
        batch = []
        for i in active:
            e, s, L = envs[i], states[i], len(paths[i])
            if L >= topts[i] or not e.legal(s):
                oks[i] = int(e.is_goal(s) and L == topts[i])
                continue
            batch.append(i)
        active = batch
        if not batch:
            break
        if view == "nl_frontier":
            # S3:题面 + 前沿表 + 已走步骤。与训练端 views["nl_frontier"] 逐字节一致
            from .frontier import state_text_frontier
            texts = [state_text_frontier(pool[i], paths[i],
                                         max_layers=frontier_layers)
                     + f"第{len(paths[i]) + 1}步: " for i in batch]
        elif rel:
            def _d(i):
                dd = envs[i].bfs(states[i])
                return 0 if dd is None else dd
            texts = [state_text(pool[i], paths[i], rel=True, chunk=replan)
                     + f"还剩{_d(i)}步: " for i in batch]
        else:
            texts = [state_text(pool[i], paths[i],
                                summary_every=summary_every, chunk=replan,
                                view=view or "nl")
                     + f"第{len(paths[i]) + 1}步: " for i in batch]
        with torch.no_grad():
            lg = batch_logits(model, tok, texts, device)
            p4 = torch.softmax(lg[:, i4], -1)
        for b, i in enumerate(batch):
            e, s = envs[i], states[i]
            legal = e.legal(s)
            pv = {a: float(p4[b, k]) for k, a in enumerate(ACTIONS)}
            top = max(legal, key=lambda a: pv[a])
            z = sum(pv[a] for a in legal) + 1e-12
            ents.append(-sum((pv[a] / z) * math.log(max(pv[a] / z, 1e-12)) for a in legal))
            dcur = e.bfs(s)
            opt = 0
            if dcur is not None:
                for a in legal:
                    d2 = e.bfs(e.step(s, a))
                    if d2 is not None and d2 == dcur - 1 and a == top:
                        opt = 1
            opts.append(opt)
            s2 = e.step(s, top)
            states[i] = s2
            paths[i].append((top, s2))
    n_ok = sum(oks)
    if was_training:
        model.train()
    return {"success": round(n_ok / len(pool), 4), "n_ok": n_ok,
            "top1_opt": round(sum(opts) / max(len(opts), 1), 4),
            "entropy": round(sum(ents) / max(len(ents), 1), 4),
            "n_steps": len(ents), "n": len(pool)}


# ---------- 主流程 ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/t2long")
    ap.add_argument("--eval-data", default="data/pilot_v8")
    ap.add_argument("--replay-data", default="data/pilot_v8")
    ap.add_argument("--eval-split", default="ood_len")
    ap.add_argument("--seed", type=int, default=20261113)
    ap.add_argument("--v8", default="out_v8")
    ap.add_argument("--out-root", default="out_t3")
    ap.add_argument("--G", type=int, default=8)
    ap.add_argument("--batch-problems", type=int, default=2)
    ap.add_argument("--updates", type=int, default=600)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--eval-limit", type=int, default=0)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--ent-coef", type=float, default=0.01)
    ap.add_argument("--ent-target", default="",
                    help="lo,hi:批次熵目标带,出带自适应调 ent_coef(×2/÷2,夹在[0.005,0.08])")
    ap.add_argument("--kl-coef", type=float, default=0.05)
    ap.add_argument("--mix", type=float, default=0.2)
    ap.add_argument("--max-hours", type=float, default=3.5)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-harness-check", action="store_true")
    ap.add_argument("--stop-mode", choices=("entropy", "task"),
                    default="entropy",
                    help="task=熵退役,停止只看任务指标(§G 预注册)")
    ap.add_argument("--init-root", default="",
                    help="策略权重起点(空=--v8);ref 恒为 --v8")
    ap.add_argument("--passk-eval", type=int, default=0,
                    help="每次 eval 附带动作级 pass@k 监控(k, 0=关)")
    ap.add_argument("--passk-deep", action="store_true",
                    help="pass@k 监控扩展到深带(耗时长;缺省只在带内,深带由终评覆盖)")
    ap.add_argument("--deep-data", default="",
                    help="深带监控数据目录(如 data/ood_len3;空=关)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    device = args.device
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    dt = getattr(torch, args.dtype)
    ent_lo = ent_hi = None
    if args.ent_target:
        ent_lo, ent_hi = [float(x) for x in args.ent_target.split(",")]

    recs = [json.loads(l) for l in
            open(os.path.join(args.data, "samples.jsonl"), encoding="utf-8")]
    pool = [r for r in recs if r["family"] == "T1"]
    if args.limit:
        pool = pool[:args.limit]
    ev_recs = [json.loads(l) for l in
               open(os.path.join(args.eval_data, "samples.jsonl"),
                    encoding="utf-8")]
    ev_pool = [r for r in ev_recs
               if r["split_role"] == args.eval_split and r["family"] == "T1"]
    if args.eval_limit:
        ev_pool = ev_pool[:args.eval_limit]
    deep_pool = []
    if args.deep_data:
        d_recs = [json.loads(l) for l in
                  open(os.path.join(args.deep_data, "samples.jsonl"),
                       encoding="utf-8")]
        deep_pool = [r for r in d_recs
                     if r["split_role"] == "ood_len3" and r["family"] == "T1"]
    print(f"[t3] train={len(pool)} eval={len(ev_pool)} "
          f"G={args.G} bp={args.batch_problems}", flush=True)

    from transformers import AutoModelForCausalLM
    from .t1_value import load_tok, _a_ids

    def build_policy(root):
        m = AutoModelForCausalLM.from_pretrained(HF_DIR, dtype=dt)
        inject_lora(m, r=lora_rank(), alpha=lora_alpha())
        sd = torch.load(os.path.join(root, f"seed{args.seed}", "F0",
                                     "F0_lora.pt"), map_location="cpu")
        msd = dict(m.named_parameters())
        hit = 0
        miss = []
        with torch.no_grad():
            for k, v in sd.items():
                if k in msd:
                    msd[k].copy_(v.to(msd[k].dtype))
                    hit += 1
                else:
                    miss.append(k)
        if hit != len(sd):
            raise RuntimeError(f"[t3] checkpoint mismatch {hit}/{len(sd)}, missing={miss[:5]}")
        print(f"[t3] {root} 装载 {hit}/{len(sd)}", flush=True)
        return m

    policy = build_policy(args.init_root or args.v8).to(device)
    policy.train()
    params = [p for p in policy.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr)
    ref = build_policy(args.v8).to(device)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)

    tok = load_tok()
    aid = _a_ids(tok)
    i4 = idx4_tensor(aid, device)
    head = getattr(policy, "lm_head", None) or policy.model.embed_tokens
    std_rows = build_rows(args.replay_data, tok, "train", fmt="cot", seed=777)

    out_dir = os.path.join(args.out_root, f"seed{args.seed}", "F0")
    snap_dir = os.path.join(args.out_root, f"seed{args.seed}", "snap")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(snap_dir, exist_ok=True)

    def save(tag):
        keep = {k: v.detach().cpu() for k, v in policy.named_parameters()
                if v.requires_grad}
        path = os.path.join(out_dir if tag == "last" else snap_dir,
                            "F0_lora.pt" if tag == "last" else f"u{tag}.pt")
        torch.save(keep, path)
        return path

    log, t0 = [], time.time()
    stop = None

    def monitor(u):
        policy.eval()
        r = eval_greedy(policy, tok, aid, ev_pool, device)
        policy.train()
        r["update"] = u
        r["wall"] = round(time.time() - t0, 1)
        log.append({"kind": "eval", **r})
        print(f"[t3] eval u{u}: {r}", flush=True)
        json.dump({"args": vars(args), "log": log},
                  open(os.path.join(out_dir, "train_log.json"), "w",
                       encoding="utf-8"), ensure_ascii=False, indent=1)
        return r

    ev0 = monitor(0)
    if not args.no_harness_check and abs(ev0["success"] - 0.60) > 0.06:
        stop = "harness_mismatch"
        print(f"[t3] ABORT harness mismatch: {ev0['success']} vs 0.60±0.06",
              flush=True)
    save("last")

    order = list(range(len(pool)))
    ent_coef_u = args.ent_coef
    rollout_temp = args.temp
    prev_low = prev_high = False
    prev_success = None
    best_ma = None
    stall = 0
    u = 0
    fb_total = fb_rows = 0
    while stop is None and u < args.updates:
        if time.time() - t0 > args.max_hours * 3600:
            stop = "wallclock"
            break
        lr = args.lr * min(1.0, (u + 1) / 20)
        for gp in opt.param_groups:
            gp["lr"] = lr
        use_std = args.mix > 0 and rng.random() < args.mix
        if use_std:
            seq, ncpl, _, _ = std_rows[rng.randrange(len(std_rows))]
            if len(seq) < 4:
                continue
            ids = torch.tensor([seq], device=device)
            h = policy.model(input_ids=ids).last_hidden_state
            pos = torch.arange(len(seq) - ncpl - 1, len(seq) - 1,
                               device=device)
            sel = head(h[0, pos]).float()
            loss = torch.nn.functional.cross_entropy(sel, ids[0, pos + 1])
            loss.backward()
            kind = "ce"
            pg = ent = kl = 0.0
            n_rows = len(seq)
            adv_m = 0.0
        else:
            rng.shuffle(order)
            prows = [pool[i] for i in order[:args.batch_problems]]
            trajs, topts = rollout_group(policy, tok, prows, device, aid,
                                         args.G, rollout_temp)
            if trajs is None:
                continue
            # 第一遍(无前向):组内标准化优势 + 行数统计
            plan, total_rows = [], 0
            for p in range(len(prows)):
                Rs = [tr["R"] for tr in trajs[p]]
                mean = sum(Rs) / len(Rs)
                std = math.sqrt(sum((r - mean) ** 2 for r in Rs) / len(Rs))
                if std < 1e-4:
                    continue
                for b, tr in enumerate(trajs[p]):
                    a = max(-3.0, min(3.0, (tr["R"] - mean) / (std + 1e-4)))
                    if abs(a) < 1e-6 or not tr["legal"]:
                        continue
                    plan.append((p, b, a, len(tr["legal"])))
                    total_rows += len(tr["legal"])
            if not plan:
                continue
            toks_cache = {}
            for p in range(len(prows)):
                toks_cache[p] = build_traj_tokens(
                    tok, prows[p], [tr["path"] for tr in trajs[p]], aid)
            # 第二遍:逐轨迹 前向->加权损失->立即 backward(峰值=单轨迹图)
            pg_acc = ent_acc = kl_acc = 0.0
            adv_plan = [x[2] for x in plan]
            for (p, b, adv_b, rows_t) in plan:
                tr = trajs[p][b]
                w = rows_t / total_rows
                toks = toks_cache[p][b]
                if toks is None:
                    fb_total += 1
                    lg = traj_prefix_logits(policy, tok, prows[p],
                                            tr["path"], device, i4)
                    with torch.no_grad():
                        rlg = traj_prefix_logits(ref, tok, prows[p],
                                                 tr["path"], device, i4)
                else:
                    ids_b, att_b, pos_l, act_l = toks
                    lg = forward_at_positions(policy, ids_b.to(device),
                                              att_b.to(device), pos_l,
                                              device, i4)
                    with torch.no_grad():
                        rlg = forward_at_positions(ref, ids_b.to(device),
                                                   att_b.to(device), pos_l,
                                                   device, i4)
                mask = torch.tensor([[1.0 if a in legal else 0.0
                                      for a in ACTIONS]
                                     for legal in tr["legal"]],
                                    device=device)
                chosen = torch.tensor(tr["chosen"], device=device)
                lgm = lg + (mask - 1.0) * 1e9
                logp = torch.log_softmax(lgm, -1)
                ar = torch.arange(len(tr["legal"]), device=device)
                pg_t = -(adv_b * logp[ar, chosen]).mean()
                pm4 = torch.softmax(lgm, -1)
                ent_t = -(pm4 * torch.log(pm4 + 1e-12)).sum(-1).mean()
                rlp = torch.log_softmax(rlg + (mask - 1.0) * 1e9, -1)
                kl_t = (pm4 * (torch.log(pm4 + 1e-12) - rlp)).sum(-1).mean()
                (w * (pg_t + args.kl_coef * kl_t
                      - ent_coef_u * ent_t)).backward()
                pg_acc += float(pg_t.detach()) * w
                ent_acc += float(ent_t.detach()) * w
                kl_acc += float(kl_t.detach()) * w
                if not math.isfinite(float(pg_t.detach())):
                    raise RuntimeError(f"NaN@u{u}")
            kind = "grpo"
            n_rows = total_rows
            adv_m = round(sum(adv_plan) / len(adv_plan), 3)
            pg, ent, kl = pg_acc, ent_acc, kl_acc
            loss = torch.tensor(pg + args.kl_coef * kl - ent_coef_u * ent)
            if ent_lo is not None:
                if ent < ent_lo:
                    ent_coef_u = min(ent_coef_u + 0.002 * (ent_lo - ent),
                                     0.02)
                elif ent > ent_hi:
                    ent_coef_u = max(ent_coef_u - 0.002 * (ent - ent_hi),
                                     0.001)
                else:
                    ent_coef_u = max(ent_coef_u - 0.0005, 0.001)
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad()
        if not math.isfinite(float(loss)):
            raise RuntimeError(f"NaN@u{u}")
        u += 1
        if u % 10 == 0:
            print(f"[t3] u{u}/{args.updates} {kind} pg={float(pg):.4f} "
                  f"ent={float(ent):.4f} kl={float(kl):.4f} adv={adv_m} "
                  f"rows={n_rows} gn={float(gn):.2f} fb={fb_total} "
                  f"ec={ent_coef_u:.4f} T={rollout_temp} "
                  f"({time.time() - t0:.0f}s)", flush=True)
            log.append({"kind": kind, "update": u, "pg": round(float(pg), 4),
                        "ent": round(float(ent), 4),
                        "kl": round(float(kl), 4), "adv": adv_m,
                        "rows": n_rows, "gn": round(float(gn), 2),
                        "fb": fb_total,
                        "wall": round(time.time() - t0, 1)})
        if u % args.eval_every == 0:
            save("last")
            save(u)
            r = monitor(u)
            if deep_pool:
                rd = eval_greedy(policy, tok, aid, deep_pool, device)
                r["deep_success"] = rd["success"]
                r["deep_entropy"] = rd["entropy"]
                print(f"[t3] deep u{u}: s={rd['success']} "
                      f"H={rd['entropy']}", flush=True)
            if args.passk_eval > 0:
                r["passk"] = eval_passk(policy, tok, aid, ev_pool, device,
                                        args.passk_eval)
                if deep_pool and args.passk_deep:
                    r["passk_deep"] = eval_passk(policy, tok, aid,
                                                 deep_pool, device,
                                                 args.passk_eval)
                print(f"[t3] pass@{args.passk_eval} u{u}: "
                      f"in={r.get('passk')} deep={r.get('passk_deep')}",
                      flush=True)
            with open(os.path.join(out_dir, "train_log.json"), "w", encoding="utf-8") as f:
                json.dump({"args": vars(args), "log": log}, f, ensure_ascii=False, indent=1)
            if ent_lo is not None:
                rollout_temp = 1.2 if r["entropy"] < ent_lo else args.temp
            if args.stop_mode == "entropy":
                if r["entropy"] < 0.12:
                    stop = "entropy_floor"
                elif prev_low and r["entropy"] < 0.15:
                    stop = "entropy_collapse2"
                elif prev_high and r["entropy"] > 0.30:
                    stop = "entropy_surge"
                elif r["success"] < 0.55:
                    stop = "success_drop"
            else:
                if r["success"] < 0.55:
                    stop = "success_drop"
                else:
                    ma2 = r["success"] if prev_success is None \
                        else (r["success"] + prev_success) / 2
                    if best_ma is None or ma2 > best_ma + 0.02:
                        best_ma = ma2 if best_ma is None \
                            else max(best_ma, ma2)
                        stall = 0
                    else:
                        stall += 1
                        if stall >= 3 and u >= 300:
                            stop = "plateau"
            prev_success = r["success"]
            prev_low = r["entropy"] < 0.15
            prev_high = r["entropy"] > 0.30

    final = save("last")
    ev_final = monitor(u)
    with open(os.path.join(out_dir, "train_log.json"), "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "stop": stop, "log": log,
                   "eval_final": ev_final, "final_ckpt": final,
                   "fb_total": fb_total, "fb_rows": fb_rows,
                   "wall": round(time.time() - t0, 1)},
                  f, ensure_ascii=False, indent=1)
    print(f"[t3] DONE stop={stop} u={u} final={ev_final}", flush=True)


if __name__ == "__main__":
    main()
