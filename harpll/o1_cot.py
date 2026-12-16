# -*- coding: utf-8 -*-
"""v4 ②:CoT-SFT(D0 直答 vs D1 步骤)→ v5 扩展(F0 数据基线 / F1 计划-执行分层 /
F2 度数课程),ROCm/HIP bf16 或 CUDA。

数据(冻结):
  v4:pilot_v2 train 463;v5:pilot_v5 train 2502(冻结 split 逐字保留,
  模板均衡 278×9,φ:T1 len≥8 68%/T2 ops≥4 46.8%,stage 边界见 manifest)。
  gold 操作序列确定性展开:T2 逐步容器量 / T1 逐步位置 / T4 逐语句变量快照。
  IMPOSSIBLE 无轨迹,保持直接答案(与 D0 同格式尾部)。

格式(F1 = F0 之外唯一差异,PREREG-v5 §3 spec):
  cot(F0/D1):  head + "\n步骤：\n" + 步骤行 + "\n" + ANS_MARK + answer + EOS
  plan(F1/F2): head + "\n计划: " + 计划行 + "\n步骤：\n" + 步骤行 + "\n" + ANS_MARK + answer + EOS
  计划行:T1="R D D R R U"(空格动作字母)/ T2="c0→c1:3; c1→c2:2" /
         T4=执行 trace 语句渲染(";" 连接,与 t4_program._math_stmt 一致)
  CE 掩码 = 整个完成区(计划+步骤+答案+EOS),计划行在损失内。

训练协议(三臂一致,PREREG-v5 §3):LoRA r16/α32 全注入面,lr 1e-4,warmup 20,
AdamW,CTX 640,微批规则同 v4;12ep 起步;每 2ep 抽评(ood_comp+iid_test)写
train_log.json(grokking 曲线观测);3 种子 20261113/14/15。
episode 制度(保守版):train 行按 template_id 分组循环采样(各模板占比均衡)。
F2 = F1 + 度数课程:每 epoch 内按 stage1→2→3 重排(行集与 F1 严格相同,
总步数自动相等);stage 边界读 --data 的 manifest.json(v5 生成时冻结)。

评测:HF generate KV-cache,greedy,bs=1(右 PAD 批会错位 RoPE);
F0/F1 prompt 与训练分布逐字节对齐(D1 教训:prompt 不含 ANS_MARK);
max_new:F0=220,F1/F2=280(计划行更长,§3 允许,已记入变更记录);
解析失败=错。新指标(F1/F2):plan 正确率(计划行与 gold 精确匹配,空白不敏感)、
纯执行错误率(计划对但终答错的条件错误率)。

用法:
  python -m harpll.o1_cot --conditions D0,D1 --seeds 20261113              # v4 复现
  python -m harpll.o1_cot --conditions F0,F1,F2 --seeds 20261113 \
      --data out/pilot_v5 --out out/o1_cot_v5 --epochs 12                   # v5 Stage1
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch

from .o1_gate2 import inject_lora, HF_DIR, ANS_MARK
from . import pilot as cpu_pilot
from . import t4_program
from .vk_pilot import VIEWS

CTX = 640  # CoT 序列更长(BPE 后 D1 最长 ~600)

# 条件 → 格式/课程映射(v5 §3;D0/D1 保持 v4 原义)
COND_FMT = {"D0": "direct", "D1": "cot", "F0": "cot", "F1": "plan", "F2": "plan"}

PLAN_MARK = "\n计划: "   # F1 计划行头(半角冒号+空格,§3 spec)
STEPS_MARK = "\n步骤：\n"  # v4 原步骤头(全角冒号)


def plan_line(rec: dict) -> str | None:
    """gold 计划行(§3 紧凑记法)。IMPOSSIBLE → None(无计划行,同 v4 直答尾部)。"""
    fam, a = rec["family"], rec["answer"]
    if a.get("unreachable"):
        return None
    if fam == "T1":
        return " ".join(a["actions"])
    if fam == "T2":
        return "; ".join(f"c{i}→c{j}:{amt}" for i, j, amt in a["ops"])
    if fam == "T4":
        _, trace, _, _ = t4_program.interpret(rec["params"]["prog"])
        return "; ".join(t4_program._math_stmt(e["stmt"]) for e in trace)
    raise KeyError(fam)


def _norm_plan(s: str) -> str:
    return "".join(s.split())  # 空白不敏感的精确匹配


def cot_lines(rec: dict, start: int = 1, rel: bool = False,
              chunk: int = 0) -> list[str]:
    """gold 轨迹 → 步骤行列表。IMPOSSIBLE 返回 []。

    rel=True:行首改用"还剩 d 步"(d=BFS 距离,oracle 辅助)代替"第k步"。
    chunk>0:每 chunk 步插入一行 `[重规划]`(实验 9),与 `state_text` 的推理格式
    逐字节一致 —— 两边必须用同一个 chunk 值,否则训练/推理分布偏移。"""
    fam, a = rec["family"], rec["answer"]
    if a.get("unreachable"):
        return []
    if fam == "T1":
        r, c = rec["params"]["start"]
        dmap = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}
        if rel:
            from .t1_value import T1Env
            env = T1Env(rec["params"])
            prev = env.init_state()
            out = []
            for act in a["actions"]:
                d = env.bfs(prev)
                prev = env.step(prev, act)
                out.append(f"还剩{d}步: {act}, "
                           f"走后位置=({prev[0]},{prev[1]})")
            return out
        out = []
        for k, act in enumerate(a["actions"], start):
            dr, dc = dmap[act]
            r, c = r + dr, c + dc
            out.append(f"第{k}步: {act}, 走后位置=({r},{c})")
            if chunk > 0 and (k - start + 1) % chunk == 0:
                out.append(f"[重规划] 当前在 ({r},{c}),"
                           f"请重新判断下一步方向。")
        return out
    if fam == "T2":
        st = list(rec["params"]["init"])
        out = []
        for k, (i, j, amt) in enumerate(a["ops"], 1):
            st[i] -= amt
            st[j] += amt
            out.append(f"第{k}步: c{i}→c{j}:{amt}, "
                       f"转移后各容器量=({','.join(map(str, st))})")
        return out
    if fam == "T4":
        _, trace, _, _ = t4_program.interpret(rec["params"]["prog"])
        out = []
        for k, ent in enumerate(trace, 1):
            desc = t4_program._math_stmt(ent["stmt"])
            vs = ",".join(f"{k2}={v}" for k2, v in ent["vars"].items())
            out.append(f"第{k}步: {desc} → {vs}" if vs else f"第{k}步: {desc}")
        return out
    raise KeyError(fam)


def build_rows(data_dir, tok, split_role, fmt="cot", seed=0, manifest=None,
               only_family=None, rel=False, chunk=0, view=None, ctx=None):
    """fmt='cot':完成区=步骤+答案+EOS;'plan':计划行+步骤+答案+EOS;
    fmt='direct':=v3 口径(答案+EOS)。manifest=F2 课程边界来源。
    only_family=D 系课程臂(--t4-headstart)用:只取指定族的行。

    ctx: 序列长度上限。None=模块默认 CTX(640)。
    **S3 必须传 1280**:前沿表在 head 里,而左截断 `ids[-CTX:]` 会砍掉 head
    的前半段(含前沿表),导致训练时模型看不到表。实测第 21 步起 34/50 超 640。
    view: 强制使用某个视角(如 S3 的 "nl_frontier")。None=按 VIEWS 随机。
    **S3 必须传 view="nl_frontier"**:只有该视角带前沿表,随机选视角会导致
    训练时多数样本没有前沿表,而推理时有 —— 分布不一致。
    """
    recs = [json.loads(l) for l in
            open(os.path.join(data_dir, "samples.jsonl"), encoding="utf-8")]
    pool = [r for r in recs if r["split_role"] == split_role]
    if only_family:
        pool = [r for r in pool if r["family"] == only_family]
    rng = np.random.default_rng(seed)
    rows = []
    for r in pool:
        dagger = bool(fmt == "cot" and r.get("dagger_prefix"))
        assert not (rel and dagger), "rel 格式暂不支持 dagger_prefix 记录"
        if view is not None:
            # 对 T1 显式指定视角时禁止静默回退到 nl; T2/T4 等非 T1 题族若无该视角可回退 nl 保持训练量一致
            if view in r["views"]:
                v = view
            elif r.get("family") == "T1":
                raise KeyError(
                    f"T1 样本 {r.get('sample_id')!r} 缺少显式指定的视角 {view!r}"
                )
            else:
                v = "nl"
        else:
            v = "nl" if dagger else rng.choice(VIEWS)
        head = r["views"][v]
        if fmt in ("cot", "plan"):
            lines = cot_lines(r, start=(len(r["dagger_prefix"]) + 1)
                              if dagger else 1, rel=rel, chunk=chunk)
            mid = ""
            if lines:
                if fmt == "plan":
                    mid = PLAN_MARK + plan_line(r) + STEPS_MARK + "\n".join(lines) + "\n"
                else:
                    mid = STEPS_MARK + "\n".join(lines) + "\n"
        else:
            mid = ""
        if fmt == "cot" and r.get("dagger_prefix"):
            prefix = r["dagger_prefix"]
            head += STEPS_MARK
            for i, item in enumerate(prefix, 1):
                st = item["state"]
                head += (f"第{i}步: {item['action']}, "
                         f"走后位置=({st[0]},{st[1]})\n")
            if lines:
                head += f"第{len(prefix) + 1}步: "
                first = lines[0].split(": ", 1)[1]
                mid = first + "\n"
                if len(lines) > 1:
                    mid += "\n".join(lines[1:]) + "\n"
        text = head + mid + ANS_MARK + cpu_pilot.answer_text(r)
        ids = tok(text)["input_ids"] + [tok.eos_token_id]
        # 完成区 = view 结束之后(计划+步骤+答案标记+答案+EOS),按 head 长度精确切;
        # 左截断(-CTX)只截 head,完成区完整保留
        if dagger and mid:
            # dagger 分支 head 以 "第{k}步: " 结尾(带尾空格): tok(head) 单独分词时该空格
            # 是独立 token,而 tok(text) 中空格与动作字母合并成单 token(如 " D")⇒ 用
            # tok(head) 会多算 1 个前缀 token,把续写首步的动作 token 误排除在 CE 完成区之外。
            # 改按去掉尾空格的 head 算前缀 token 数(与 tok(text) 逐 token 对齐)。
            n_head_ids = len(tok(head[:-1])["input_ids"])
        else:
            n_head_ids = len(tok(head)["input_ids"])
        n_cpl = len(ids) - n_head_ids
        _ctx = ctx or CTX
        seq = ids[-_ctx:]
        n_cpl = min(n_cpl, len(seq) - 2)
        rows.append((seq, n_cpl, v, r))
    return rows


def batch_pad(rows, tok):
    T = max(len(r[0]) for r in rows)
    pad = tok.eos_token_id
    ids = torch.full((len(rows), T), pad, dtype=torch.long)
    att = torch.zeros(len(rows), T, dtype=torch.long)
    msk = torch.zeros(len(rows), T - 1)
    for i, (seq, na, _, _) in enumerate(rows):
        L = len(seq)
        ids[i, :L] = torch.tensor(seq)
        att[i, :L] = 1
        msk[i, L - 1 - na:L - 1] = 1.0
    return ids, att, msk


def episode_order(rows, rng):
    """episode 制度(保守版):按 template_id 分组循环交织,各模板占比均衡。"""
    by_tpl: dict = {}
    for r in rows:
        by_tpl.setdefault(r[3]["template_id"], []).append(r)
    for k in by_tpl:
        rng.shuffle(by_tpl[k])
    order, tpls = [], sorted(by_tpl)
    live = {k: list(by_tpl[k]) for k in tpls}
    while any(live[k] for k in tpls):
        k_order = list(tpls)
        rng.shuffle(k_order)
        for k in k_order:
            if live[k]:
                order.append(live[k].pop())
    return order


def curriculum_order(rows, rng, boundaries):
    """F2 度数课程:行集与 F1 完全相同,epoch 内按 stage1→2→3 重排;
    每段内部再做 episode 交织(模板均衡)。边界来自 manifest(v5 冻结)。"""
    def stage_of(r):
        fam, gl = r[3]["family"], gold_len(r[3])
        b = boundaries[fam]
        if gl <= b["b12"]:
            return 1
        if gl <= b["b23"]:
            return 2
        return 3
    by_stage = {1: [], 2: [], 3: []}
    for r in rows:
        by_stage[stage_of(r)].append(r)
    out = []
    for s in (1, 2, 3):
        out.extend(episode_order(by_stage[s], rng))
    return out


def gold_len(rec: dict) -> int:
    fam, a = rec["family"], rec["answer"]
    if fam == "T1":
        return len(a["actions"])
    if fam == "T2":
        return len(a["ops"])
    _, trace, _, _ = t4_program.interpret(rec["params"]["prog"])
    return len(trace)


def _mk_prompt(rec, fmt, view="nl"):
    """评测 prompt(与训练分布逐字节对齐;view 为空/缺失时回退 nl)。"""
    head = rec["views"].get(view) or rec["views"]["nl"]
    if fmt == "plan":
        return head + PLAN_MARK
    if fmt == "cot":
        return head + STEPS_MARK
    return head + ANS_MARK


@torch.no_grad()
def gen_texts(m, tok, recs, max_new, device, fmt="cot", greedy_batch=1,
              view="nl"):
    """生成评测文本,返回每条的新 token(不含 prompt 段)。

    greedy_batch=1 → 逐条 greedy(= v4 原口径,逐字节可比);
    greedy_batch>1 → 左 PAD 批量 greedy(KV cache,按长度降序装桶减少 padding)。
    批量与逐条的 token 级一致性须先过 harpll.gen_selftest 门禁(bf16 批形状
    差异可致边界翻转,变更记录口径)。
    """
    eos = tok.eos_token_id
    prompts = [_mk_prompt(r, fmt, view) for r in recs]
    outs = [None] * len(prompts)
    if greedy_batch <= 1:
        for i, p in enumerate(prompts):
            ids = tok(p)["input_ids"]
            g = m.generate(torch.tensor([ids]).to(device),
                           max_new_tokens=max_new, do_sample=False,
                           eos_token_id=eos, pad_token_id=eos)[0].tolist()
            outs[i] = g[len(ids):]
        return outs
    # 批量路径:按 prompt 长度降序装桶(同桶长度接近 → padding 浪费最小)
    lens = [len(tok(p)["input_ids"]) for p in prompts]
    order = sorted(range(len(prompts)), key=lambda i: -lens[i])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    old_side = tok.padding_side
    tok.padding_side = "left"  # 左 PAD:真 token 靠右,生成段从 width: 起切
    try:
        for b0 in range(0, len(order), greedy_batch):
            idx = order[b0:b0 + greedy_batch]
            enc = tok([prompts[i] for i in idx], padding=True,
                      return_tensors="pt")
            ids = enc["input_ids"].to(device)
            att = enc["attention_mask"].to(device)
            width = ids.shape[1]
            g = m.generate(input_ids=ids, attention_mask=att,
                           max_new_tokens=max_new, do_sample=False,
                           eos_token_id=eos, pad_token_id=eos)
            g = g[:, width:].tolist()
            for j, i in enumerate(idx):
                row = g[j]
                # 批量里已完成的序列会被 pad_token_id(=eos) 填到批内最长,
                # 逐条路径则在首个 eos 处停 → 截到首个 eos(含),两路径逐 token 可比
                if eos in row:
                    row = row[:row.index(eos) + 1]
                outs[i] = row
    finally:
        tok.padding_side = old_side
    return outs


@torch.no_grad()
def gen_eval(m, tok, recs, max_new, device, fmt="cot", greedy_batch=1,
             collect=False, view="nl"):
    """评测:greedy;fmt 决定 prompt(与训练分布逐字节对齐)。
    F1/F2(fmt='plan')额外产出 plan 正确率与纯执行错误率。
    collect=True → 额外返回逐样本 (sample_id, family, gen, ok) 列表
    (--dump-gen 落盘 generations.jsonl;v5 教训:eval 只存聚合数则分诊
    必须重生成,生成文本必须随评测落盘)。"""
    m.eval()
    res = {}
    rows = []
    eos = tok.eos_token_id
    all_ids = gen_texts(m, tok, recs, max_new, device, fmt=fmt,
                        greedy_batch=greedy_batch, view=view)
    for r, gen_ids in zip(recs, all_ids):
        gen = tok.decode([t for t in gen_ids if t != eos])
        gen = gen.split("<|endoftext|>")[0]
        ans_txt = gen.split("答案")[-1].lstrip("：: ")
        ok = cpu_pilot.verify_answer(
            r, cpu_pilot.parse_answer(r["family"], ans_txt))
        if collect:
            rows.append({"sample_id": r["sample_id"], "family": r["family"],
                         "gen": gen, "ok": bool(ok)})
        f = res.setdefault(r["family"], {
            "n": 0, "ok": 0, "steps": 0, "plan_ok": 0, "plan_n": 0,
            "plan_ok_wrong": 0})
        f["n"] += 1
        f["ok"] += int(bool(ok))
        f["steps"] += int("第1步" in gen)
        if fmt == "plan":
            gold_p = plan_line(r)
            if gold_p is not None:
                f["plan_n"] += 1
                mp = gen.split("\n步骤")[0] if "\n步骤" in gen else None
                p_hit = mp is not None and _norm_plan(mp) == _norm_plan(gold_p)
                f["plan_ok"] += int(p_hit)
                f["plan_ok_wrong"] += int(p_hit and not ok)
    m.train()
    per, pn, pok, pew = {}, 0, 0, 0
    for k, v in sorted(res.items()):
        d = {"n": v["n"], "ok": v["ok"], "with_steps": v["steps"]}
        if v["plan_n"]:
            d["plan_n"] = v["plan_n"]
            d["plan_ok"] = v["plan_ok"]
            d["plan_acc"] = round(v["plan_ok"] / v["plan_n"], 4)
            if v["plan_ok"]:
                d["pure_exec_err"] = round(v["plan_ok_wrong"] / v["plan_ok"], 4)
            pn += v["plan_n"]
            pok += v["plan_ok"]
            pew += v["plan_ok_wrong"]
        per[k] = d
    n_ok = sum(v["ok"] for v in res.values())
    n_all = sum(v["n"] for v in res.values())
    out = {"n": n_all, "success": round(n_ok / max(n_all, 1), 4),
           "per_family": per}
    if pn:  # 全体口径(F1/F2 新指标,§4)
        out["plan_acc"] = round(pok / pn, 4)
        out["pure_exec_err"] = round(pew / max(pok, 1), 4)
    return (out, rows) if collect else out


def eval_splits(data_dir):
    recs = [json.loads(l) for l in
            open(os.path.join(data_dir, "samples.jsonl"), encoding="utf-8")]
    by = {}
    for r in recs:
        by.setdefault(r["split_role"], []).append(r)
    return {sp: by[sp] for sp in ("iid_val", "iid_test", "ood_comp",
                                  "counterfactual") if by.get(sp)}


def train_cond(cond, seed, data_dir, tok, cfg, device, resume_from=0):
    from transformers import AutoModelForCausalLM
    torch.manual_seed(seed)
    fmt = COND_FMT[cond]
    m = AutoModelForCausalLM.from_pretrained(HF_DIR, dtype=torch.bfloat16)
    m.train()
    inject_lora(m, r=cfg.lora_rank, alpha=cfg.lora_alpha)
    m = m.to(device)
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr)
    head_w = getattr(m, "lm_head", None) or m.model.embed_tokens

    rng = np.random.default_rng(seed)
    warmup, log = 20, []
    ep_last = []  # 每 epoch 末 loss(修:原先 train_log 全记成终值)
    step, t0 = 0, time.time()
    max_len_seen = 0
    boundaries = None
    if cond == "F2":
        mp = os.path.join(data_dir, "manifest.json")
        boundaries = json.load(open(mp, encoding="utf-8"))["stage_boundaries"]
    # 断点续训(HIP 硬中止保险,11-17):载入上轮 LoRA,优化器状态重建(变更记录)
    if resume_from > 0:
        sd = torch.load(cfg.ckpt_fmt.format(cond=cond, seed=seed,
                                           ep=resume_from), map_location="cpu")
        msd = dict(m.named_parameters())
        with torch.no_grad():
            for k, v in sd.items():
                if k in msd:
                    msd[k].copy_(v)
        print(f"[{cond}@{seed}] resume from ep{resume_from}", flush=True)
    # D 系课程臂:每 epoch 行数固定=全量 train 行数(总步数与基线严格相等),
    # 前 t4_headstart 个 epoch 用 T4 行循环填充(先单独教程序,再进全混合)
    n_full = sum(1 for l in open(os.path.join(data_dir, "samples.jsonl"),
                                 encoding="utf-8")
                 if json.loads(l)["split_role"] == "train")
    for ep in range(resume_from, cfg.epochs):
        if getattr(cfg, "t4_headstart", 0) and ep < cfg.t4_headstart:
            rows = build_rows(data_dir, tok, "train", fmt=fmt, seed=1000 + ep,
                              only_family="T4",
                              rel=getattr(cfg, "rel_format", False),
                              view=(getattr(cfg, "view", "") or None),
                              ctx=(getattr(cfg, "ctx", 0) or None))
            assert rows, "T4-headstart: train 池中无 T4 行"
            rows = [rows[i % len(rows)] for i in range(n_full)]
            print(f"[{cond}@{seed}] ep{ep+1}: T4-headstart 课程 "
                  f"({len(set(id(r[-1]) for r in rows))} uniq -> {len(rows)} 行)",
                  flush=True)
        else:
            rows = build_rows(data_dir, tok, "train", fmt=fmt, seed=1000 + ep,
                              rel=getattr(cfg, "rel_format", False),
                              view=(getattr(cfg, "view", "") or None),
                              ctx=(getattr(cfg, "ctx", 0) or None))
        max_len_seen = max(max_len_seen, max(len(x[0]) for x in rows))
        # 微批: 显式覆盖 > 长度自动(>320tok 降 2) > 默认 4(480×微批4 在 780M OOM 过)
        if getattr(cfg, "micro_batch", 0):
            micro = cfg.micro_batch
        elif max_len_seen > 320:
            micro = 2
        else:
            micro = 4
        accum = 8 // micro
        if cond == "F2":
            order = curriculum_order(rows, rng, boundaries)
        elif cond in ("F0", "F1"):
            order = episode_order(rows, rng)  # episode 制度:模板均衡(v5 三臂)
        else:
            order = [rows[j] for j in rng.permutation(len(rows))]  # D0/D1:v4 原采样
        opt.zero_grad()
        for bi, i0 in enumerate(range(0, len(order), micro)):
            chunk = [order[j] for j in range(i0, min(i0 + micro, len(order)))]
            ids, att, msk = batch_pad(chunk, tok)
            ids, att, msk = ids.to(device), att.to(device), msk.to(device)
            h = m.model(input_ids=ids, attention_mask=att).last_hidden_state
            # 只对完成区位置算 LM head(v7-fast 补丁):原实现对全部位置算
            # [B,T,248k] logits 再抽完成区,数学等价但显存/算力浪费数倍。
            pos = msk.nonzero(as_tuple=True)
            sel = head_w(h[pos[0], pos[1]]).float()
            tgt = ids[:, 1:][pos]
            loss = torch.nn.functional.cross_entropy(
                sel, tgt, reduction="sum") / msk.sum().clamp(min=1)
            (loss / accum).backward()
            if (bi + 1) % accum == 0 or i0 + micro >= len(order):
                gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
                lr_now = cfg.lr * min(1.0, (step + 1) / warmup)
                for gp in opt.param_groups:
                    gp["lr"] = lr_now
                opt.step()
                opt.zero_grad()
                step += 1
                if not math.isfinite(float(loss)):
                    raise RuntimeError(f"NaN@{cond}@seed{seed}@step{step}")
                log.append({"step": step, "loss": round(float(loss), 4)})
            if step % 20 == 0 and (bi + 1) % accum == 0:
                print(f"[{cond}@{seed}] ep{ep+1} step{step} "
                      f"loss={float(loss):.4f} ({time.time()-t0:.0f}s)",
                      flush=True)
        torch.save({n: p.detach().clone().cpu()
                    for n, p in m.named_parameters() if p.requires_grad},
                   cfg.ckpt_fmt.format(cond=cond, seed=seed, ep=ep + 1))
        ep_last.append(log[-1]["loss"] if log else None)
        torch.cuda.empty_cache()
        print(f"[{cond}@{seed}] ep{ep+1}/{cfg.epochs} 完成 "
              f"({time.time()-t0:.0f}s) micro={micro}", flush=True)
    print(f"[{cond}@{seed}] 训练完成 max_seq={max_len_seen}", flush=True)
    return m, log, ep_last


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="out/pilot_v2")
    ap.add_argument("--out", default="out/o1_cot_v1")
    ap.add_argument("--conditions", default="D0,D1")
    ap.add_argument("--seeds", default="20261113")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-new-direct", type=int, default=40)
    ap.add_argument("--max-new-cot", type=int, default=220)
    ap.add_argument("--max-new-plan", type=int, default=280,
                    help="F1/F2 生成预算(计划行更长;变更记录)")
    ap.add_argument("--resume-from", type=int, default=0,
                    help="从第 N epoch 的 LoRA 存档续训(优化器状态重建)")
    ap.add_argument("--lora-rank", type=int, default=16,
                    help="D 系容量臂: LoRA rank(默认 16=协议基线)")
    ap.add_argument("--lora-alpha", type=float, default=32.0,
                    help="D 系容量臂: LoRA alpha(默认 32)")
    ap.add_argument("--t4-headstart", type=int, default=0,
                    help="D 系课程臂: 前 N 个 epoch 用 T4 行循环填充(总步数不变)")
    ap.add_argument("--micro-batch", type=int, default=0,
                    help="微批大小覆盖(0=自动:>320tok 用2否则4;低显存机设2)")
    ap.add_argument("--probe-every", type=int, default=2,
                    help="每 N ep 抽评(0=关);评 ood_comp+iid_test 写 train_log.json")
    ap.add_argument("--gen-batch", type=int, default=1,
                    help="生成批大小(1=逐条 v4 口径;>1 左 PAD 批量,须先过 gen_selftest)")
    ap.add_argument("--eval-only", action="store_true",
                    help="跳过训练,加载 {cond}_lora.pt 直接评测(敏感性复评/续评)")
    ap.add_argument("--rel-format", action="store_true",
                    help="步骤行用 '还剩 d 步'(BFS 距离,oracle 辅助)代替 '第k步'。"
                         "**必须与评测端 t1_value --rel 一致**。")
    ap.add_argument("--view", default="",
                    help="强制视角(如 nl_grid2d);空=按 VIEWS 随机。缺失视角回退 nl")
    ap.add_argument("--ctx", type=int, default=0,
                    help="序列长度上限(0=默认 640)。**长程数据必须调大**:"
                         "o1_cot 是左截断 ids[-CTX:],会砍掉题面头部。"
                         "实测 long_train(topt 30-50)在 640 下 1500/1500 全被截断。")
    ap.add_argument("--dump-gen", action="store_true",
                    help="评测时把逐样本生成文本落盘 generations.jsonl"
                         "(分诊/投票的原料;v5 教训:只有聚合数要重生成)")
    args = ap.parse_args(argv)
    args.ckpt_fmt = os.path.join(args.out, "seed{seed}", "{cond}",
                                 "{cond}_lora_ep{ep}.pt")

    from transformers import AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[env] device={device} torch={torch.__version__}", flush=True)
    tok = AutoTokenizer.from_pretrained(HF_DIR)
    os.makedirs(args.out, exist_ok=True)
    splits = eval_splits(args.data)
    max_new_map = {"direct": args.max_new_direct, "cot": args.max_new_cot,
                   "plan": args.max_new_plan}

    for seed_s in args.seeds.split(","):
        seed = int(seed_s)
        for cond in args.conditions.split(","):
            assert cond in COND_FMT, f"未知条件 {cond}(可选: {sorted(COND_FMT)})"
            out_dir = os.path.join(args.out, f"seed{seed}", cond)
            os.makedirs(out_dir, exist_ok=True)
            eval_json = os.path.join(out_dir, "eval.json")
            if os.path.exists(eval_json):
                print(f"[cot] {cond}@{seed} 已完成,跳过", flush=True)
                continue
            fmt = COND_FMT[cond]
            if args.eval_only:
                from transformers import AutoModelForCausalLM
                m = AutoModelForCausalLM.from_pretrained(
                    HF_DIR, dtype=torch.bfloat16)
                m.eval()
                inject_lora(m, r=args.lora_rank, alpha=args.lora_alpha)
                sd = torch.load(os.path.join(out_dir, f"{cond}_lora.pt"),
                                map_location="cpu")
                msd = dict(m.named_parameters())
                with torch.no_grad():
                    for k, v in sd.items():
                        if k in msd:
                            msd[k].copy_(v.to(msd[k].dtype))
                m = m.to(device)
                log, ep_last = [], []
            else:
                m, log, ep_last = train_cond(cond, seed, args.data, tok, args,
                                             device,
                                             resume_from=args.resume_from)
            # 逐 ep train_log(含每 2ep 抽评;grokking 曲线观测,v5 §3)
            tl_path = os.path.join(out_dir, "train_log.json")
            train_log = []
            if args.probe_every > 0 and not args.eval_only:
                probe_splits = {sp: splits[sp] for sp in ("ood_comp", "iid_test")
                                if sp in splits}
                start_ep = args.resume_from + 1
                # 续训:保留前段曲线(ep<start_ep 的旧条目)
                if args.resume_from > 0 and os.path.exists(tl_path):
                    old = json.load(open(tl_path, encoding="utf-8"))
                    train_log = [e for e in old if e["ep"] < start_ep]
                for ep in range(start_ep, args.epochs + 1):
                    entry = {"ep": ep,
                             "loss_tail": ep_last[ep - start_ep]
                             if ep - start_ep < len(ep_last) else None}
                    if ep % args.probe_every == 0 or ep == args.epochs:
                        ck = cfg_ckpt(args, cond, seed, ep)
                        m2 = _reload_lora(m, ck, device, r=args.lora_rank)
                        pr = {}
                        for sp, pool in probe_splits.items():
                            ev = gen_eval(m2, tok, pool, max_new_map[fmt],
                                          device, fmt=fmt,
                                          greedy_batch=args.gen_batch,
                                          view=(getattr(args, "view", "") or "nl"))
                            pr[sp] = ev["success"]
                        entry["probe"] = pr
                        del m2
                        torch.cuda.empty_cache()
                    train_log.append(entry)
                    with open(tl_path, "w", encoding="utf-8") as f:
                        json.dump(train_log, f, ensure_ascii=False, indent=1)
            if not args.eval_only:
                torch.save({n: p.detach().clone().cpu()
                            for n, p in m.named_parameters() if p.requires_grad},
                           os.path.join(out_dir, f"{cond}_lora.pt"))
            m.eval()
            ev = {"eval": {}, "train_log_tail": log[-50:],
                  "fmt": fmt, "max_new": max_new_map[fmt],
                  "probe": train_log if args.probe_every > 0 else None}
            dump_rows = []
            for sp, pool in splits.items():
                r = gen_eval(m, tok, pool, max_new_map[fmt],
                             device, fmt=fmt,
                             greedy_batch=args.gen_batch,
                             collect=args.dump_gen,
                             view=(getattr(args, "view", "") or "nl"))
                if args.dump_gen:
                    ev["eval"][sp], rows = r
                    dump_rows += [{"split": sp, **x} for x in rows]
                else:
                    ev["eval"][sp] = r
                print(f"[{cond}@{seed}] {sp}: {ev['eval'][sp]['success']}",
                      flush=True)
            if args.dump_gen:
                with open(os.path.join(out_dir, "generations.jsonl"), "w",
                          encoding="utf-8") as f:
                    for x in dump_rows:
                        f.write(json.dumps(x, ensure_ascii=False) + "\n")
                print(f"[cot] {cond}@{seed} 生成文本落盘 "
                      f"{len(dump_rows)} 条", flush=True)
            with open(eval_json, "w", encoding="utf-8") as f:
                json.dump(ev, f, ensure_ascii=False, indent=2)
            print(f"[cot] {cond}@{seed} eval → {eval_json}", flush=True)
            del m
            torch.cuda.empty_cache()


def cfg_ckpt(args, cond, seed, ep):
    return args.ckpt_fmt.format(cond=cond, seed=seed, ep=ep)


def _reload_lora(m, ckpt, device, r=16):
    """抽评用:从 ep 存档重建模型(不污染主训练态)。rank 须与训练一致。"""
    from transformers import AutoModelForCausalLM
    from .o1_gate2 import inject_lora
    m2 = AutoModelForCausalLM.from_pretrained(HF_DIR, dtype=torch.bfloat16)
    m2.eval()
    inject_lora(m2, r=r)
    sd = torch.load(ckpt, map_location="cpu")
    msd = dict(m2.named_parameters())
    with torch.no_grad():
        for k, v in sd.items():
            if k in msd:
                msd[k].copy_(v.to(msd[k].dtype))
    return m2.to(device)


if __name__ == "__main__":
    main()
