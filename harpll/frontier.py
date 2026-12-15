# -*- coding: utf-8 -*-
"""S3 第 1 步:oracle BFS 前沿表"读图"测试。

动机(docs/SECOND-OPINION-ASSESSMENT-2026-12-03.md §13):
  冲突步错误率 8.70% vs 非冲突 0.85%(10.2x, p=9.5e-08),但"为什么"未定:
    - 覆盖(override):模型能算距离,冲突时被曼哈顿先验压过
    - 回退(fallback)  :模型没有可用的距离信号,只能退回曼哈顿
  两种读法的药方相反(数据 vs 结构)。**读图测试直接区分它们**:
  把 gold BFS 前沿表作为**输入前缀**给模型,只训 1 epoch。
    - 若 q_f 跳到 ≥0.99 ⇒ 模型**能读、能执行**,缺口全在"自己算距离"
      ⇒ scratchpad(S3 全量)值得投入
    - 若 q_f 仍在 0.96 附近 ⇒ 缺口在读取/执行层,不是"算不出"
      ⇒ 应改格式研究,而非加结构

设计要点:
  - **前沿表由 BFS 确定性生成,零标注成本**(这是我们相对 PRM 类工作的优势)
  - 前沿表放在**题面之后、步骤行之前**,格式固定
  - 前沿表**不写"该走哪一步"**,只写每层有哪些格子 —— 信息等价于 BFS 距离图,
    但需要模型自己"按层行走"
  - 训练与推理用同一个 `frontier_text`,逐字节一致(实验 9 的教训)

用法(VPS):
  # 生成带前沿表的训练数据
  python -m harpll.frontier --data data/pilot_v8 --split train --out data/frontier_v8
  # 训练 1 epoch(从 BEST 出发,低 lr,温和配方)
  python -m harpll.train_b_sft --data data/frontier_v8 --init-root out_k/best \
      --out-root out_s3/f1 --epochs 1 --lr 1e-5
  # 评测(需 --frontier 让推理侧也注入同一张表)
  python -m harpll.derail_probe --root out_s3/f1 --data data/ood_len3 \
      --split ood_len3 --frontier --out out_s3/f1_derail.json
"""
from __future__ import annotations

import argparse
import json
import os
from collections import deque

from .t1_value import T1Env, DMAP, ACTIONS

FRONTIER_MARK = "\n搜索前沿(从终点逐层向外):\n"
FRONTIER_END = "\n行走:\n"


def bfs_frontier(env):
    """从终点做反向 BFS,返回 [(dist, sorted cells)] 或 None(不可达)。

    **实现要点(踩过的坑)**:
      1. 状态是 (r, c, has_switch),必须按**状态**建图,不能只按格子。
         门题里同一格有"未刷卡/已刷卡"两个状态,距离可能不同。
      2. goal 处 has_switch 任意(env.is_goal 只看坐标)⇒ 两种都要作种子。
      3. 反向转移必须用**前一状态**判断合法性(env.legal(prev) 里含 prev),
         不能拿当前格判断。

    返回时按格子聚合取最小距离;若该格的最短到达状态是"已刷卡",标 `*`。
    """
    starts = [(env.goal[0], env.goal[1], False),
              (env.goal[0], env.goal[1], True)]
    dist = {}
    q = deque()
    for s0 in starts:
        dist[s0] = 0
        q.append(s0)
    while q:
        cur = q.popleft()
        d = dist[cur]
        # 枚举所有能一步走到 cur 的前一状态 prev
        for a in ACTIONS:
            dr, dc = DMAP[a]
            pr, pc = cur[0] - dr, cur[1] - dc
            if not (0 <= pr < env.h and 0 <= pc < env.w):
                continue
            if (pr, pc) in env.obs:
                continue
            for hs_prev in (False, True):
                prev = (pr, pc, hs_prev)
                # 关键:用 prev 判断这一步是否合法(门未开时不能进门)
                if a not in env.legal(prev):
                    continue
                if env.step(prev, a) != cur:
                    continue
                if prev not in dist:
                    dist[prev] = d + 1
                    q.append(prev)
    if not dist:
        return None
    # 按格子聚合:**同一格的两个 hs 状态若距离不同,都保留**(用 `*` 区分)。
    # 不能简单取 min —— 门题里 (r,c,hs=False) 与 (r,c,hs=True) 的距离可能差很多,
    # 取 min 会让起点看起来比真实更近(实测差 4 步)。
    layers = {}
    for (r, c, hs), d in dist.items():
        layers.setdefault(d, []).append((r, c, hs))
    out = []
    for d in sorted(layers):
        cells = sorted(layers[d])
        out.append((d, cells))
    return out


def frontier_text(rec, env=None, compact=True, max_layers=0):
    """生成前沿表文本。

    **必须 compact**(2026-12-03 晚):原始格式对每个格子同时列出 hs=False/True,
    导致每个格子重复两次、文本达题面的 17 倍(中位 5427 字符)。
    压缩后:同一格只列一次,只有"该格的最短到达需要已刷卡"时才标 `*`。

    格式:
      搜索前沿(从终点逐层向外):
      第0层: (3,5)
      第1层: (2,5) (4,5)
      ...
      第12层: (0,0)        ← 无 * = 不需刷卡
    """
    env = env or T1Env(rec["params"])
    fr = bfs_frontier(env)
    if not fr:
        return ""
    if not compact:
        lines = [FRONTIER_MARK.rstrip("\n")]
        for d, cells in fr:
            items = " ".join(f"({r},{c})" + ("*" if hs else "")
                             for r, c, hs in cells)
            lines.append(f"第{d}层: {items}")
        return "\n".join(lines) + "\n"
    # compact:按格子聚合到最小距离;只有"最短路径要求 hs=True"才标 *
    best = {}
    for d, cells in fr:
        for (r, c, hs) in cells:
            k = (r, c)
            if k not in best or d < best[k][0]:
                best[k] = (d, hs)
    layers = {}
    for (r, c), (d, hs) in best.items():
        layers.setdefault(d, []).append((r, c, hs))
    lines = [FRONTIER_MARK.rstrip("\n")]
    # 门题:起点可能"最短到达需已刷卡",但起点实际是未刷卡状态
    # ⇒ 真实行走距离 > 前沿表里该格的最小层数。必须显式说明,否则模型会被误导。
    s0 = env.init_state()
    note = None
    if env.gate:
        start_cell = (s0[0], s0[1])
        # 起点(未刷卡)在反向图里的真实距离
        d_true = None
        for d, cs in fr:
            if (s0[0], s0[1], s0[2]) in cs:
                d_true = d
                break
        d_min = best.get(start_cell, (None, None))[0]
        if d_true is not None and d_min is not None and d_true != d_min:
            note = (f"注:起点 ({s0[0]},{s0[1]}) 在未刷卡状态下距离为 {d_true} 层;"
                    f"表中该格的 {d_min} 层是已刷卡状态的距离。"
                    f"必须先到刷卡点 ({env.sw[0]},{env.sw[1]}) 才能穿过门 "
                    f"({env.gc[0]},{env.gc[1]})。")
    ds = sorted(layers)
    truncated = False
    if max_layers > 0 and max_layers < len(ds):
        # **截断必须保住起点所在的层**: 锚定 d_start, 避免死胡同层更深时把起点层切掉
        if max_layers == 1:
            ds = ds[:1]
        else:
            d_start = best.get((s0[0], s0[1]), (None, None))[0]
            if d_start is not None and d_start in ds:
                idx_s = ds.index(d_start)
                tail_n = max_layers - 1
                lo_i = max(1, idx_s - tail_n + 1)
                hi_i = lo_i + tail_n
                if hi_i > len(ds):
                    hi_i = len(ds)
                    lo_i = max(1, hi_i - tail_n)
                ds = ds[:1] + ds[lo_i:hi_i]
            else:
                ds = ds[:1] + ds[-(max_layers - 1):]
        truncated = True
    for d in ds:
        items = " ".join(f"({r},{c})" + ("*" if hs else "")
                         for r, c, hs in sorted(layers[d]))
        lines.append(f"第{d}层: {items}")
    if truncated:
        lines.append(f"(为控制长度只列 {len(ds)} 层:终点附近与脚下附近;"
                     f"中间层需自行判断)")
    if note:
        lines.append(note)
    return "\n".join(lines) + "\n"


def state_text_frontier(rec, path, env=None, max_layers=0):
    """推理侧:题面 + 前沿表 + "行走:" + STEPS_MARK + 已走步骤。

    **必须与训练侧逐字节一致**。训练侧的构造是:
        rec.views["nl"] + frontier_text(rec) + FRONTIER_END
        + STEPS_MARK + "\\n".join(cot_lines(rec)) + "\\n"
    所以本函数返回的前缀必须恰好是:
        nl + frontier + FRONTIER_END + STEPS_MARK + <已走步骤行>
    调用方再拼 `f"第{k}步: "`。

    踩过的坑(2026-12-03):初版把 STEPS_MARK 剥掉了,导致训练/推理差一个
    `\\n步骤：\\n`,10/10 样本不一致。实验 9 的教训:必须逐字节对齐。
    """
    from .t1_value import state_text
    from .o1_cot import STEPS_MARK
    env = env or T1Env(rec["params"])
    head = rec["views"]["nl"]
    fr = frontier_text(rec, env, max_layers=max_layers)
    body = state_text(rec, path)
    assert body.startswith(head), "state_text 的 head 与 rec.nl 不一致"
    rest = body[len(head):]
    # rest = STEPS_MARK + 步骤行  (state_text 恒以此开头)
    if not rest.startswith(STEPS_MARK):
        raise AssertionError(f"state_text 的 rest 不以 STEPS_MARK 开头: {rest[:40]!r}")
    return head + fr + FRONTIER_END + rest


def cot_lines_frontier(rec, start=1):
    """训练侧:步骤行(与 cot_lines 的 T1 分支完全一致)。"""
    from .o1_cot import cot_lines
    return cot_lines(rec, start=start)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/pilot_v8")
    ap.add_argument("--split", default="train")
    ap.add_argument("--family", default="T1")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True, help="输出目录(复制 samples.jsonl 并注入 frontier)")
    ap.add_argument("--max-layers", type=int, default=0,
                    help=">0 时前沿表只列前 k 层(控制 token 数,避免超 CTX)")
    ap.add_argument("--verify", action="store_true", help="只验证一致性,不写文件")
    args = ap.parse_args()

    recs = [json.loads(l) for l in
            open(os.path.join(args.data, "samples.jsonl"), encoding="utf-8")]
    pool = [r for r in recs if r["split_role"] == args.split
            and r["family"] == args.family]
    if args.limit:
        pool = pool[:args.limit]
    print(f"[frontier] pool={len(pool)} split={args.split}", flush=True)

    # 统计前沿表规模(判断输出长度是否可接受)
    sizes, ok = [], 0
    for r in pool:
        fr = frontier_text(r, max_layers=args.max_layers)
        if not fr:
            continue
        ok += 1
        sizes.append(len(fr))
    if sizes:
        sizes.sort()
        print(f"[frontier] 生成成功 {ok}/{len(pool)};"
              f" 字符数 min={sizes[0]} median={sizes[len(sizes)//2]} max={sizes[-1]}",
              flush=True)

    # 一致性验证:训练侧文本 == 推理侧文本(空 path 时)
    bad = 0
    from .o1_cot import STEPS_MARK as _SM
    for r in pool[:20]:
        env = T1Env(r["params"])
        # 训练侧空 path 的前缀 = nl + frontier + 行走: + 步骤头
        a = (r["views"]["nl"]
             + frontier_text(r, env, max_layers=args.max_layers)
             + FRONTIER_END + _SM)
        b = state_text_frontier(r, [], env, max_layers=args.max_layers)
        if a != b:
            bad += 1
            if bad == 1:
                print("[frontier] 不一致样例:", flush=True)
                print("  train:", repr(a[-200:]), flush=True)
                print("  infer:", repr(b[-200:]), flush=True)
    print(f"[frontier] 训练/推理一致性: {20 - bad}/20 通过", flush=True)

    if args.verify:
        return
    if bad:
        raise SystemExit("一致性未通过,拒绝写数据")

    os.makedirs(args.out, exist_ok=True)
    n = 0
    with open(os.path.join(args.out, "samples.jsonl"), "w",
              encoding="utf-8") as f:
        for r in recs:
            if r["split_role"] == args.split and r["family"] == args.family:
                env = T1Env(r["params"])
                fr = frontier_text(r, env, max_layers=args.max_layers)
                if fr:
                    r = dict(r)
                    r["views"] = dict(r["views"])
                    r["views"]["nl_frontier"] = r["views"]["nl"] + fr + FRONTIER_END
                    n += 1
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[frontier] wrote {n} rows with views.nl_frontier -> {args.out}",
          flush=True)


if __name__ == "__main__":
    main()
