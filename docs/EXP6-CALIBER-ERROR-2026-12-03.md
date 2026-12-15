# 实验 6 口径错误记录(2026-12-03)

> 本文记录一次**我自己的测量错误**,以及修正方法。
> 按 AGENTS.md 纪律,错误必须留档,不能悄悄改掉。

## 1. 错误

第一次跑实验 6(pass@k 按绕行分组),用 `harpll/passk.py` 的 `sample_problem`。
结果:

```
pass_at_k = {'1': 0.0, '2': 0.0, '4': 0.0, '8': 0.0, '16': 0.0, '32': 0.0, '64': 0.0}
mean_has_ans_rate = 0.7353
mean_hit_max_rate = 0.2838
```

我当时的解读倾向是"能力不在采样分布里"。

## 2. 为什么错

`passk.py:77` 的 `sample_problem` 是**纯采样**:

```python
g = m.generate(input_ids=inp, attention_mask=att,
               max_new_tokens=max_new,
               do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
               eos_token_id=eos, pad_token_id=eos)
```

**没有合法动作约束**。模型在每一步都可能生成非法动作(撞墙/越界/门锁),
一旦非法就永久脱轨。

而贪心评测 `train_t3_grpo.eval_greedy:290-292` 是:

```python
legal = e.legal(s)
pv = {a: float(p4[b, k]) for k, a in enumerate(ACTIONS)}
top = max(legal, key=lambda a: pv[a])     # ← 只在合法动作里选
```

**两者口径不同,不可比。**

`has_ans=0.735` 说明格式没问题,但格式对不代表动作合法。
`mean_len=49.0`(= topt 41 + budget 8)说明每条轨迹都跑满预算、
**没有一条到达目标** —— 这正是"撞墙后永久脱轨"的特征。

## 3. 决定性验证

我做了三步验证:

### 3.1 贪心能复现

`derail_probe --limit 5` 复现 success=0/5(前 5 题恰好都失败),与整体 0.32 一致。
⇒ 贪心评测本身没问题。

### 3.2 逐题对比贪心 vs 采样

单题追踪发现:贪心在第 26 步脱轨后仍继续走 15 步,
其中 step 27/28/30/33/39/40/41 的 `ok=True` —— **局部正确不等于整题成功**。

### 3.3 关键对照:贪心成功的题,采样能否成功?

对贪心成功的 6 题各采 k=8:

| 题 | 采样成功 |
|---|---|
| T1-L3-00007 | 0/8 |
| T1-L3-00008 | **7/8** |
| T1-L3-00026 | **2/8** |
| T1-L3-00034 | **7/8** |
| T1-L3-00035 | **8/8** |
| T1-L3-00036 | **8/8** |
| 合计 | **32/48 = 67%** |

⇒ **采样完全正常。** 前一次的 `pass@64=0` 纯粹是口径错误。

## 4. 修正

新建 `harpll/passk_legal.py`,在采样时加合法掩码:

```python
mask = torch.tensor([[0.0 if a in lg else -1e9 for a in ACTIONS] for lg in legals],
                    device=device)
pm = torch.softmax((lgs + mask) / temp, -1)
ai = int(torch.multinomial(pm[b], 1))
```

验证:对 `sample_legal` 在已知贪心成功的 4 题上直接调用,
得到 **4/8、5/8、8/8、8/8** —— 与独立实现的 `dbg_ss.py` 结果一致。

## 5. 顺带发现的第二个问题

`harpll/passk.py` 的 `POOL_SPEC` 里**没有 `ood_len3`**。
用 `--pools ood_len` 在 `data/ood_len3` 上跑,会筛 `split_role=="ood_len"` ⇒ **n=0 题**,
然后 `ZeroDivisionError`。

已修:加 `"ood_len3": ("ood_len3", "T1", 640)`。

## 6. 教训

1. **跨评测器的读数必须先核对口径**(合法约束 / 温度 / 预算 / 截断),不能直接比较。
   这与 `top1_opt` 那次错误同类(局部口径 ≠ 全局口径)。
2. **`has_ans` 正常 ≠ 动作合法**。格式正确与动作合法是两个独立的检查。
3. **`mean_len == topt + budget` 是"从未到达目标"的信号**,应当作为自动断言。

建议在 `passk_legal.py` 里加断言:
```python
assert not all(L == topt + 8 for _, L in res), "所有轨迹都耗尽预算,检查合法性约束"
```
## 7. 第三个问题:进度日志间隔掩盖了卡顿

首次跑实验 6b(k=64)时,进度日志每 5 题打印一次。日志停在 20/50 达 13 分钟,
我无法判断是"这一批题慢"还是"卡死了"。

**修正**:改为**每题都打印**,并带上耗时与速率:

```
[passk-legal] 9/50 c=8/16 len=[43, 41, 45, 49]... 累计=14 (151s, 16.8s/题)
```

`len=[...]` 是关键诊断字段:若全为 `topt+8`,说明轨迹耗尽预算、从未到达目标。

## 8. 最终口径

| 项 | 值 |
|---|---|
| 采样器 | `harpll/passk_legal.py`(合法动作掩码) |
| k | 16(为控制耗时;k=64 在深带需 ~80 min) |
| 温度 | 1.0,top_p=1.0,top_k=0 |
| 判据 | 与贪心同口径(都只选合法动作) |

**k=16 的局限**:pass@64 无法直接测,只能用 k≤16 的曲线。
若要 pass@64 需另跑,成本 ~80 min。
