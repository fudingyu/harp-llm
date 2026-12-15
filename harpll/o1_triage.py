# -*- coding: utf-8 -*-
"""任务0(v5 §5):D1 三种子错题分诊(A 计划错 / B 步骤算错 / C 格式解析)。

背景:v4 eval.json 只存聚合数、生成文本未落盘 → 按 v4 同协议重新生成并落盘:
  prompt = view["nl"] + "\\n步骤：\\n"(不含 ANS_MARK),greedy bs=1,max_new=220,
  与 o1_cot.gen_eval 逐行同款;重生成的逐 split 成功数与存储 eval.json 对照作保真校验
  (seed1 原评测在 ROCm/CPU、seed2/3 在 4090,跨硬件 bf16 边界样本可能翻转,如实记录)。

分类(对每条错题,先格式后计划后执行;计划/状态定义对三族统一):
  计划单元 = T1 动作字母 / T2 转移对 (i,j) / T4 语句渲染串(t4_program._math_stmt)
  状态单元 = T1 走后位置 / T2 转移后各容器量 / T4 变量快照
  C 格式解析: 缺"第1步"或"答案"标记,或答案区不可解析(空/无数字)
  A 计划错:   可解析但计划单元序列 != gold
              A_pure       偏离点之前状态与 gold 重模拟一致(会算但选错步)
              A_drift      偏离点之前状态已错(算错导致选岔,机制上属"算不动")
              A_workdiv    步骤区工作与 gold 一致但答案区计划偏离(写答不一致)
              A_unknown    步骤区状态不可解析,无法归因
              A_impossible 可达性判断错(双向)
  B 步骤算错: 计划单元序列 == gold 但终答错(记录首个状态偏离步)
用法:
  python -m harpll.o1_triage --root <out_cot> --data <pilot_v2> \
      --seeds 20261113,20261114,20261115 --device cuda
  python -m harpll.o1_triage --selftest    # 分类器单测(无需模型)
"""
from __future__ import annotations

import argparse
import json
import os
import re

CAT_ORDER = ("C", "A", "B")


# ---------- 步骤区解析 ----------

def parse_step_lines(gen: str, fam: str):
    """模型步骤区 → [(k, plan_unit, state_or_None)]。plan_unit:
    T1=动作字母;T2=(i,j);T4=desc 渲染串。state: T1=(r,c);T2=tuple(量);
    T4=tuple(sorted vars)。解析失败的行 plan/state 为 None。"""
    steps = []
    cur = None
    for raw in gen.splitlines():
        m = re.match(r".*第\s*(\d+)\s*步\s*[:：]\s*(.*)", raw)
        if m:
            cur = [int(m.group(1)), m.group(2).strip()]
            steps.append(cur)
        elif cur is not None and raw.strip() and not raw.startswith(("答案", "<")):
            cur[1] += " " + raw.strip()  # 折行续接
    out = []
    for k, body in steps:
        plan, state = None, None
        if fam == "T1":
            mp = re.match(r"([UDLR])\s*[,，]", body)
            ms = re.search(r"位置\s*=\s*[（(]\s*(-?\d+)\s*[,，]\s*(-?\d+)\s*[）)]",
                           body)
            if mp:
                plan = mp.group(1)
            if ms:
                state = (int(ms.group(1)), int(ms.group(2)))
        elif fam == "T2":
            mp = re.match(r"c(\d+)\s*[→>-]\s*c(\d+)", body)
            ms = re.search(r"各容器量\s*=\s*[（(]\s*([-\d\s,，]+)[）)]", body)
            if mp:
                plan = (int(mp.group(1)), int(mp.group(2)))
            if ms:
                try:
                    state = tuple(int(x) for x in
                                  re.split(r"[,，\s]+", ms.group(1).strip())
                                  if x != "")
                except ValueError:
                    state = None
        elif fam == "T4":
            if "→" in body:
                desc, vs = body.split("→", 1)
            elif "->" in body:
                desc, vs = body.split("->", 1)
            else:
                desc, vs = body, ""
            plan = desc.strip()
            pairs = re.findall(r"(\w+)\s*=\s*(-?\d+)", vs)
            state = tuple(sorted((a, int(b)) for a, b in pairs)) or None
        out.append((k, plan, state))
    return out


def gold_plan_states(rec: dict):
    """gold 计划/状态序列(与 o1_cot.cot_lines 同一重模拟)。不可达 → (None, None)。"""
    fam, a, p = rec["family"], rec["answer"], rec["params"]
    if a.get("unreachable"):
        return None, None
    if fam == "T1":
        r, c = p["start"]
        dmap = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}
        plan, states = [], []
        for act in a["actions"]:
            dr, dc = dmap[act]
            r, c = r + dr, c + dc
            plan.append(act)
            states.append((r, c))
        return plan, states
    if fam == "T2":
        st = list(p["init"])
        plan, states = [], []
        for (i, j, amt) in a["ops"]:
            st[i] -= amt
            st[j] += amt
            plan.append((i, j))
            states.append(tuple(st))
        return plan, states
    if fam == "T4":
        from . import t4_program
        _, trace, _, _ = t4_program.interpret(p["prog"])
        plan = [t4_program._math_stmt(e["stmt"]) for e in trace]
        states = [tuple(sorted(e["vars"].items())) for e in trace]
        return plan, states
    raise KeyError(fam)


# ---------- 分类器 ----------

def _first_div(model_seq, gold_seq):
    """首个偏离下标;完全一致 → len(gold)(越界哨兵)。model 缺行 → 在缺失处偏离。"""
    if gold_seq is None:
        return None
    for i in range(max(len(model_seq), len(gold_seq))):
        if i >= len(model_seq) or i >= len(gold_seq) or \
                model_seq[i] != gold_seq[i]:
            return i
    return len(gold_seq)


def classify(rec: dict, gen: str):
    """单条样本 → dict(category, subtype, ok, ...diagnostics)。ok=True 时 category='-'。"""
    fam = rec["family"]
    gold_plan, gold_states = gold_plan_states(rec)
    has_steps = "第1步" in gen
    has_ans = "答案" in gen
    ans_txt = gen.split("答案")[-1].lstrip("：: ") if has_ans else ""
    from . import pilot as cpu_pilot
    parsed = cpu_pilot.parse_answer(fam, ans_txt)
    ok = cpu_pilot.verify_answer(rec, parsed)
    d = {"ok": ok, "has_steps": has_steps, "has_ans": has_ans,
         "answer_text": ans_txt, "parsed": str(parsed), "category": "-",
         "subtype": "", "plan_div": None, "state_div": None}
    if ok:
        return d

    def C(sub):
        d.update(category="C", subtype=sub)
        return d

    def A(sub, dp, ds):
        d.update(category="A", subtype=sub, plan_div=dp, state_div=ds)
        return d

    def B(sub, ds):
        d.update(category="B", subtype=sub, plan_div=None, state_div=ds)
        return d

    # C:格式/解析(截断伪影单列:len≥240 字符≈220 token 预算耗尽,非格式锁)
    if not has_ans:
        if len(gen) >= 240:
            return C("no_ans_trunc")
        return C("no_ans" + ("" if has_steps else "+no_steps"))
    parsed_empty = parsed is None or (isinstance(parsed, list) and not parsed)
    if parsed_empty and parsed != "IMPOSSIBLE":
        return C("unparseable")

    # A:可达性错判(双向;"答案:IMPOSSIBLE"是合法格式,属计划层错误)
    if (parsed == "IMPOSSIBLE") != (gold_plan is None):
        return A("impossible", None, None)
    if not has_steps:
        return C("no_steps")

    steps = parse_step_lines(gen, fam)
    m_states = [s for _, _, s in steps]
    n_state = sum(s is not None for s in m_states)

    if fam == "T4":
        # 答案只有一个数,计划住在步骤区:desc 序列即计划
        m_plan = [p for _, p, _ in steps]
        dp = _first_div(m_plan, gold_plan)
        ds = _first_div(m_states, gold_states)
        if dp < len(gold_plan):
            sub = ("A_drift" if (ds is not None and ds < dp and n_state > 0)
                   else "A_pure" if n_state > 0 else "A_unknown")
            return A(sub, dp, ds)
        ds2 = _first_div(m_states, gold_states)
        return B("value_wrong", ds2 if ds2 < len(gold_states) else None)

    # T1/T2:答案区承载计划;步骤区供状态归因
    if fam == "T1":
        gold_seq = gold_plan
        m_graded = parsed if isinstance(parsed, list) else []
        m_step_plan = [p for _, p, _ in steps]
    else:  # T2
        gold_seq = gold_plan
        m_graded = [tuple(op[:2]) for op in parsed] \
            if isinstance(parsed, list) else []
        m_step_plan = [p for _, p, _ in steps]
    dp_graded = _first_div(m_graded, gold_seq)
    dp_step = _first_div(m_step_plan, gold_seq)
    ds = _first_div(m_states, gold_states)
    if dp_graded < len(gold_seq):
        if n_state == 0:
            sub = "A_unknown"
        elif dp_step is None or dp_step >= len(gold_seq):
            sub = "A_workdiv"  # 步骤区工作与 gold 一致,答案区计划偏离
        elif ds is not None and ds < dp_step:
            sub = "A_drift"
        else:
            sub = "A_pure"
        return A(sub, dp_graded, ds if isinstance(ds, int) else None)
    # 计划一致但终答错 → B
    if fam == "T2":
        amts_m = [int(op[2]) for op in parsed] if isinstance(parsed, list) else []
        amts_g = [op[2] for op in rec["answer"]["ops"]]
        sub = "amt_wrong" if amts_m != amts_g else "consistency"
    else:
        sub = "consistency"  # T1:计划对却 verify 负(理论罕见,兜底)
    return B(sub, ds if isinstance(ds, int) else None)


# ---------- 生成(v4/v5 gen_eval 同款协议) ----------

def gen_recs(m, tok, recs, max_new, device, fmt="cot", greedy_batch=1):
    """逐样本生成文本。greedy_batch=1 → 本地逐条 greedy(基准口径);
    >1 → 复用 o1_cot.gen_texts 左 PAD 批量(等价性门禁只覆盖 fmt=cot +
    max_new=220 这一种形态,其他形态用 bs=1)。"""
    import torch
    from .o1_cot import gen_texts as cot_gen_texts, _mk_prompt
    eos = tok.eos_token_id
    out = []
    if greedy_batch > 1:
        ids_list = cot_gen_texts(m, tok, recs, max_new, device, fmt=fmt,
                                 greedy_batch=greedy_batch)
        for r, ids in zip(recs, ids_list):
            gen = tok.decode([t for t in ids if t != eos])
            gen = gen.split("<|endoftext|>")[0]
            out.append((r, gen))
        return out
    m.eval()
    with torch.no_grad():
        for r in recs:
            prompt = _mk_prompt(r, fmt)
            ids = tok(prompt)["input_ids"]
            gen_ids = m.generate(torch.tensor([ids]).to(device),
                                 max_new_tokens=max_new,
                                 do_sample=False,
                                 eos_token_id=eos,
                                 pad_token_id=eos)[0].tolist()
            gen = tok.decode([t for t in gen_ids[len(ids):] if t != eos])
            gen = gen.split("<|endoftext|>")[0]
            out.append((r, gen))
    m.train()
    return out


# ---------- 自测 ----------

def _t1rec(actions, unreachable=False):
    # 3×3 空网格,起点 (0,0),终点 (1,1):R→(0,1),D→(1,1) 为最优
    return {"family": "T1",
            "answer": {"unreachable": unreachable,
                       "actions": actions, "optimal_len": len(actions)},
            "params": {"w": 3, "h": 3, "start": [0, 0], "goal": [1, 1],
                       "obstacles": [], "gate": None}}


def _t2rec(init, ops, unreachable=False):
    # 4 容器链 0→1→2→3,goal=gold ops 执行后的终态
    amounts = list(init)
    for (i, j, amt) in ops:
        amounts[i] -= amt
        amounts[j] += amt
    return {"family": "T2",
            "answer": {"unreachable": unreachable, "ops": ops},
            "params": {"n": len(init), "init": list(init),
                       "caps": [max(x + 3, amounts[k] + 3)
                                for k, x in enumerate(init)],
                       "edges": [[0, 1], [1, 2], [2, 3], [0, 2]],
                       "rules": [], "goal": amounts, "max_steps": len(ops)}}


def _t4rec(prog, value, qv="x0"):
    return {"family": "T4", "answer": {"value": value},
            "params": {"prog": prog, "query_var": qv}}


def selftest():
    # T1 正确
    g = "第1步: R, 走后位置=(0,1)\n第2步: D, 走后位置=(1,1)\n答案：R,D"
    r = classify(_t1rec(["R", "D"]), g)
    assert r["ok"] and r["category"] == "-", r
    # T1 A_pure:状态对、第3步选错
    g = ("第1步: R, 走后位置=(0,1)\n第2步: D, 走后位置=(1,1)\n"
         "第3步: U, 走后位置=(0,1)\n答案：R,D,U")
    r = classify(_t1rec(["R", "D", "R"]), g)
    assert (r["category"], r["subtype"]) == ("A", "A_pure"), r
    # T1 A_drift:第2步状态算错,第3步选岔
    g = ("第1步: R, 走后位置=(0,1)\n第2步: D, 走后位置=(2,1)\n"
         "第3步: L, 走后位置=(2,0)\n答案：R,D,L")
    r = classify(_t1rec(["R", "D", "R"]), g)
    assert (r["category"], r["subtype"]) == ("A", "A_drift"), r
    # T1 C:无答案标记
    r = classify(_t1rec(["R"]), "第1步: R, 走后位置=(0,1)")
    assert (r["category"], r["subtype"]) == ("C", "no_ans"), r
    # T1 C:答案区无可解析字母
    r = classify(_t1rec(["R"]), "第1步: R, 走后位置=(0,1)\n答案：向右走")
    assert (r["category"], r["subtype"]) == ("C", "unparseable"), r
    # T1 A_impossible:gold 可达,模型答 IMPOSSIBLE
    r = classify(_t1rec(["R"]), "答案：IMPOSSIBLE")
    assert (r["category"], r["subtype"]) == ("A", "impossible"), r
    # T1 A_impossible:gold 不可达,模型给路径
    r = classify(_t1rec([], unreachable=True),
                 "第1步: R, 走后位置=(0,1)\n答案：R")
    assert (r["category"], r["subtype"]) == ("A", "impossible"), r
    # T2 正确
    g = ("第1步: c0→c1:1, 转移后各容器量=(2,10,7,3)\n"
         "第2步: c1→c2:1, 转移后各容器量=(2,9,8,3)\n答案：0>1:1;1>2:1")
    r = classify(_t2rec([3, 9, 7, 3], [[0, 1, 1], [1, 2, 1]]), g)
    assert r["ok"] and r["category"] == "-", r
    # T2 B:结构对量错
    g = ("第1步: c0→c1:2, 转移后各容器量=(1,11,7,3)\n"
         "第2步: c1→c2:1, 转移后各容器量=(1,10,8,3)\n答案：0>1:2;1>2:1")
    r = classify(_t2rec([3, 9, 7, 3], [[0, 1, 1], [1, 2, 1]]), g)
    assert (r["category"], r["subtype"]) == ("B", "amt_wrong"), r
    # T2 A_pure:第2步转移选错(状态正确)
    g = ("第1步: c0→c1:1, 转移后各容器量=(2,10,7,3)\n"
         "第2步: c2→c3:1, 转移后各容器量=(2,10,6,4)\n答案：0>1:1;2>3:1")
    r = classify(_t2rec([3, 9, 7, 3], [[0, 1, 1], [1, 2, 1]]), g)
    assert (r["category"], r["subtype"]) == ("A", "A_pure"), r
    # T2 A_drift:第1步量就错(状态漂移),第2步选岔
    g = ("第1步: c0→c1:3, 转移后各容器量=(0,12,7,3)\n"
         "第2步: c2→c3:1, 转移后各容器量=(0,12,6,4)\n答案：0>1:3;2>3:1")
    r = classify(_t2rec([3, 9, 7, 3], [[0, 1, 1], [1, 2, 1]]), g)
    assert (r["category"], r["subtype"]) == ("A", "A_drift"), r
    # T2 C:答案区记法错(→ 而非 >)
    r = classify(_t2rec([3, 9], [[0, 1, 1]]),
                 "第1步: c0→c1:1, 转移后各容器量=(2,10)\n答案：c0→c1:1")
    assert (r["category"], r["subtype"]) == ("C", "unparseable"), r
    # T4 B:语句全对,终值错
    prog = [["set", "x0", 7], ["add", "x0", 1]]
    from . import t4_program
    _, trace, _, _ = t4_program.interpret(prog)
    lines = "".join(
        f"第{k}步: {t4_program._math_stmt(e['stmt'])} → " +
        ",".join(f"{a}={b}" for a, b in sorted(e["vars"].items())) + "\n"
        for k, e in enumerate(trace, 1))
    r = classify(_t4rec(prog, 8), lines + "答案：9")
    assert (r["category"], r["subtype"]) == ("B", "value_wrong"), r
    # T4 A:漏执行一条语句(desc 序列偏离)
    r = classify(_t4rec(prog, 8),
                 "第1步: x0:=7 → x0=7\n答案：7")
    assert (r["category"], r["subtype"]) == ("A", "A_pure"), r
    print("[selftest] 12/12 通过")


# ---------- 主流程 ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="out/o1_cot_v1",
                    help="含 seed*/{cond}/{cond}_lora.pt,eval.json 的目录")
    ap.add_argument("--cond", default="D1",
                    help="被分诊条件(D1=v4 口径/F0=v5 数据基线);prompt 格式"
                         "随 o1_cot.COND_FMT 自动对齐")
    ap.add_argument("--data", default="out/pilot_v2")
    ap.add_argument("--out-root", default=None,
                    help="分诊输出目录(默认 <root>_triage)")
    ap.add_argument("--seeds", default="20261113,20261114,20261115")
    ap.add_argument("--device", default=None)
    ap.add_argument("--max-new", type=int, default=220)
    ap.add_argument("--greedy-batch", type=int, default=1,
                    help="生成批大小(>1 复用 o1_cot.gen_texts 左 PAD 批量;"
                         "等价性门禁只覆盖 fmt=cot+max_new=220,F0 分诊可用 8)")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from .o1_gate2 import inject_lora, HF_DIR
    from .o1_cot import COND_FMT

    fmt = COND_FMT[args.cond]
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(HF_DIR)
    out_root = args.out_root or (args.root.rstrip("/\\") + "_triage")
    os.makedirs(out_root, exist_ok=True)
    recs_all = [json.loads(l) for l in
                open(os.path.join(args.data, "samples.jsonl"), encoding="utf-8")]
    from .o1_cot import eval_splits
    splits = eval_splits(args.data)
    grand = {}
    for seed_s in args.seeds.split(","):
        seed = int(seed_s)
        ckpt = os.path.join(args.root, f"seed{seed}", args.cond,
                            f"{args.cond}_lora.pt")
        out_dir = os.path.join(out_root, f"seed{seed}")
        os.makedirs(out_dir, exist_ok=True)
        print(f"[triage] seed{seed} ← {ckpt}", flush=True)
        m = AutoModelForCausalLM.from_pretrained(HF_DIR, dtype=torch.bfloat16)
        m.eval()
        inject_lora(m)
        sd = torch.load(ckpt, map_location="cpu")
        msd = dict(m.named_parameters())
        missing = [k for k in sd if k not in msd]
        assert not missing, f"LoRA 键不匹配: {missing[:3]}"
        with torch.no_grad():
            for k, v in sd.items():
                msd[k].copy_(v.to(msd[k].dtype))
        m = m.to(device)

        seed_rows, seed_sum = [], {}
        stored = {}
        spath = os.path.join(args.root, f"seed{seed}", args.cond, "eval.json")
        if os.path.exists(spath):
            ev = json.load(open(spath, encoding="utf-8"))["eval"]
            stored = {sp: (ev[sp]["success"], ev[sp]["n"]) for sp in ev}
        for sp, pool in splits.items():
            for r, gen in gen_recs(m, tok, pool, args.max_new, device,
                                   fmt=fmt, greedy_batch=args.greedy_batch):
                c = classify(r, gen)
                seed_rows.append({"seed": seed, "split": sp,
                                  "sample_id": r["sample_id"],
                                  "family": r["family"], **c, "gen": gen})
            ok_n = sum(x["ok"] for x in seed_rows if x["split"] == sp)
            n = sum(1 for x in seed_rows if x["split"] == sp)
            seed_sum[sp] = {"regen_ok": ok_n, "n": n,
                            "regen_success": round(ok_n / max(n, 1), 4),
                            "stored_success": stored.get(sp, (None, None))[0]}
            print(f"  {sp}: regen {ok_n}/{n} vs stored "
                  f"{stored.get(sp, ('-',))[0]}", flush=True)
        del m
        if device == "cuda":
            torch.cuda.empty_cache()

        wrong = [x for x in seed_rows if not x["ok"]]
        tab = {}
        for x in wrong:
            key = f"{x['family']}|{x['category']}|{x['subtype']}"
            tab[key] = tab.get(key, 0) + 1
        grand[seed] = {"crosscheck": seed_sum,
                       "n_wrong": len(wrong), "cells": tab,
                       "by_family": {}}
        for fam in ("T1", "T2", "T4"):
            fw = [x for x in wrong if x["family"] == fam]
            grand[seed]["by_family"][fam] = {
                "n_wrong": len(fw),
                "A": sum(x["category"] == "A" for x in fw),
                "B": sum(x["category"] == "B" for x in fw),
                "C": sum(x["category"] == "C" for x in fw)}
        with open(os.path.join(out_dir, "generations.jsonl"), "w",
                  encoding="utf-8") as f:
            for x in seed_rows:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
        print(f"[triage] seed{seed}: 错题 {len(wrong)} → {json.dumps(tab, ensure_ascii=False, default=str)}",
              flush=True)

    # 三种子合并表(直接可读;逐 seed 表在 triage_summary.json)
    if grand:
        mcells, mfam = {}, {f: {"n_wrong": 0, "A": 0, "B": 0, "C": 0}
                            for f in ("T1", "T2", "T4")}
        n_wrong_all = 0
        for sd_ in grand.values():
            n_wrong_all += sd_["n_wrong"]
            for k, v in sd_["cells"].items():
                mcells[k] = mcells.get(k, 0) + v
            for f in mfam:
                for kk in mfam[f]:
                    mfam[f][kk] += sd_["by_family"][f][kk]
        print(f"[triage] 三种子合并: 错题 {n_wrong_all}", flush=True)
        for k, v in sorted(mcells.items(), key=lambda x: -x[1]):
            print(f"    {k}: {v}", flush=True)
        for f, v in mfam.items():
            print(f"    {f}: {json.dumps(v)}", flush=True)

    with open(os.path.join(out_root, "triage_summary.json"), "w",
              encoding="utf-8") as f:
        json.dump(grand, f, ensure_ascii=False, indent=2, default=str)
    print(f"[triage] 完成 → {out_root}", flush=True)


if __name__ == "__main__":
    main()
