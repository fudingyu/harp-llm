# 深带墙相关文献(2026-12-03 检索)

> 触发问题:五轮干预(O/D/C/B-2/4B)全部卡在深带 success 0.30–0.34。
> 诊断见 `docs/DEEP-BAND-DIAGNOSIS-2026-12-03.md`。本文只列**能对症**的文献,不做综述。

## 0. 我们的三个实测事实(检索的靶子)

| 事实 | 数值 | 出处 |
|---|---|---|
| **F1** 失败集中在"唯一保距步"(forced),不是"多解选择步"(choice) | 32/34 脱轨在 forced;forced 正确率 0.7152 vs choice 0.9007 | `out/diag/derail_best2.json` |
| **F2** 后段风险跳升 3 倍 | 前 20 步 1.23%/步,21 步后 3.70%/步 | 同上,生存分析 |
| **F3** 相对索引把"深/带内风险比"从 2.36× 压到 1.04×,但绝对水平掉了 | v8 2.36× → m60 1.04× | `docs/B2-ROUND-RESULTS-2026-12-03.md` §3 |

## 1. F1 对应:误差不收缩,必须显式训练"恢复/闭环"

| 文献 | 核心结论 | 与 F1 的关系 |
|---|---|---|
| **`arXiv:2610.01626`** *Measuring the Stability Assumption Behind Action Chunking*(2026) | 注入的动作误差**常放大而非收缩**;"可信稳定态"罕见;建议显式训练扰动/闭环反应 | **最相关**。我们测到 forced 步正确率仅 0.715,说明误差不会自己收缩 |
| `arXiv:2507.09061` *Action Chunking and Exploratory Data Collection Yield Exponential Improvements*(2025) | 证明分块 + 探索性示范在不同区间**避免指数复合误差**;机制是控制论稳定性 | 给"为什么缩短有效 horizon 有效"的理论 |
| `arXiv:2304.13705` ACT(2023) | 用序列生成(分块)对抗复合误差 | 分块的原始动机 |
| `arXiv:2608.02547` *Why Does Action Chunking Improve BC*(2026) | 分块的好处来自非马尔可夫表达力 + 减复合误差 + 隐式集成,**不是**时间一致性 | 排除"分块=平滑"的误解 |

**可移植的做法**:把"45 步一次决定"改成"5 步一块、块间 replan"。对应我们的任务:
一次输出 5 个动作,块内不重新看状态,块间用 BFS 重算。**成本低,可直接试。**

## 2. F2 对应:位置/长度泛化

| 文献 | 核心结论 | 与 F2 的关系 |
|---|---|---|
| **`arXiv:2607.18759`** *Relative Positions Generalize, Absolute Positions Memorize*(2026) | 相对 PE 的泛化来自旋转等变性;**绝对 PE 的失败来自训练中固定的超范围位置** | **直接解释 F3**:`第k步` 是绝对位置,k>30 超出训练分布 ⇒ 后段风险跳升 |
| `arXiv:2305.19466` *Impact of Positional Encoding on Length Generalization*(2023) | 系统对比 APE/T5/ALiBi/RoPE/NoPE,**NoPE 最强**,常见显式方案都弱 | 说明"去掉绝对位置"本身是有效方向 |
| `arXiv:2404.12224` *Length Generalization without Position Encoding*(2024) | NoPE 外推更远,但仍有上限(注意力分散);调 head temperature 可改善 | 给"相对索引为何仍不够"的解释:注意力分散没解决 |
| `arXiv:2602.14050` *Position Encoding with Random Float Sampling*(2026) | 连续随机采样位置值,减少 OOD 位置索引 | **训练期技巧**,不需要改推理格式 |
| `arXiv:2610.04518` *Length Generalization Needs Proper Regularization*(2026) | 正则化与架构同样重要;weight decay 伤害外推,dropout/VPAD 有益 | 我们的 lr/epoch 配方可能正好在"记忆"一侧 |

**可移植的做法**:`arXiv:2602.14050` 的随机位置采样——训练时把 `第k步` 的 k 随机抖动,
推理时用真实 k。这比 B-2 的"换语义"更轻,且不需要 oracle。

### 2.1 两篇的机制已核(2026-12-03 补)

- **`2607.18759` 原文机制**:"绝对 PE 的失败来自**超范围位置未被约束**,
  训练出的头**钉在训练范围内的固定绝对位置**"(优化侧解释:是隐式偏置决定泛化,不是"不存在泛化解")。
  **⇒ 精确对应我们的观测**:`第k步` 的 k 在 41–50 时超出训练分布(15–30),
  模型钉在训练范围内 ⇒ 后段 hazard 跳 3 倍。
- **`2602.14050` 原文做法**:Random Float Sampling(RFS),用**连续随机值**替代离散位置索引,
  可插进绝对正弦/RoPE/ALiBi。**摘要未给具体分布与推理流程,也无数值结果** ⇒ 实现需自己定。

**实现草案**(待写):
```
训练时:cot_lines(..., jitter) → 第(k + U{0..J})步,  J 取 8–16
推理时:第(k)步,  k 从 1 开始(不变)
```
注意:jitter 会让"第1步"不再是 1,与题面的"从起点出发"语义轻微不一致。
**备选**:只对 k ≥ 某阈值施加偏移,保持前几步的语义锚点。两种都要试。

## 3. 单步计算深度不足(forced 步是"读局部结构")

| 文献 | 核心结论 | 与 F1/F2 的关系 |
|---|---|---|
| **`arXiv:2611.40377`** StepJEPA(2026) | step-level latent 目标 + 自适应停机,**改善 depth extrapolation 与多跳图/DAG 推理** | 唯一报告"深度外推 + 多跳图"改善的工作,最对症 |
| `arXiv:2507.06203` *A Survey on Latent Reasoning*(2025) | 综述 activation recurrence / hidden-state propagation 替代 token-level CoT | 地图 |
| `arXiv:2611.40948` *What Survives a Loop?*(2026) | 四遍循环 + depth read,CommonsenseQA +10.23pp | 循环确实能加有效深度 |
| `arXiv:2612.03067` *Shallow Training, Deep Gains*(2026) | 浅层 reward 微调可迁移到更深循环 | 降低循环方案的训练成本 |
| `Loop-Transformer文献与代码检索-2026-11-26.md` §10(本地) | MoLT / Looped-Qwen3.8-27B / LoomFormer 的实现要点 | 工程落地参考 |

**注意**:本地 `Loop-Transformer` 文档 §7 已写明风险——"你的主缺口是**选步**而不是**算不出**"。
F1 修正了这个判断:**forced 步上确实"算不出"**(0.715),所以循环深度重新变得对症。

## 4. 搜索/验证:能否绕过单条轨迹的复合误差

| 文献 | 核心结论 | 与我们的关系 |
|---|---|---|
| `arXiv:2408.03314` *Scaling LLM Test-Time Compute Optimally*(2024) | process verifier 搜索 + 自适应分配,可超过 14× 大模型 | forced 步正是 process verifier 可介入处 |
| `arXiv:2502.12118` *Scaling TTC Without Verification or RL is Suboptimal*(2025) | 有验证器的搜索优于无验证器的蒸馏,差距随预算扩大 | 说明"抬 q"与"k 条挑"是两条不同的路 |
| `arXiv:2411.19477` *Provable Scaling Laws for TTC*(2024) | 给出 knockout/league 聚合的失败概率衰减保证 | 理论支撑 |
| `arXiv:2502.07154` *Limiting Confidence Improves Math Reasoning*(2025) | 交叉熵训练会**降低 pass@N**(过度自信);限置信损失改善采样搜索 | **重要**:解释了为什么 SFT 抬 top1 但 pass@k 未必涨 |

**与我们已有读数对照**:L 轮共识 minlen@32 达 0.92/0.84/0.46,深带 0.46 > greedy 0.34。
但那是"选出来"的,不是"模型自己能"。`arXiv:2502.07154` 提醒:继续 SFT 可能反而压低 pass@k。

## 5. 自校正:为什么不能靠 prompt

| 文献 | 核心结论 |
|---|---|
| **`arXiv:2310.01798`** *LLMs Cannot Self-Correct Reasoning Yet*(2023) | **无外部反馈**的内在自校正不可靠,甚至有害 |
| `arXiv:2507.02778` *Self-Correction Bench*(2025) | 模型能改"别人指出的错",但看不见"自己的错"(activation gap) |
| `arXiv:2402.13035` *Learning to Check*(2024) | 用 step-level 检查数据微调后**可以**改善 |
| `arXiv:2506.15894` *Single-Utterance Self-Correction of Perturbed Reasoning*(2025) | 插入合成错误时,模型有内在纠正能力(但有边界) |
| `arXiv:2608.11573` *Reinforcing Step-level Reasoning for Self-Correction*(2026) | 两阶段 RL:先强化 step-level 推理,再训显式自验证 |

**对我们的含义**:F1 说 forced 步错了就一路错下去,靠"让模型自己检查"不行(`2310.01798`)。
但 `2402.13035`/`2608.11573` 说明**用检查数据训练**可行 ⇒ 数据侧有路。

## 6. 训练在自生成状态上

| 文献 | 核心结论 | 与我们的关系 |
|---|---|---|
| `arXiv:2306.08543` MiniLLM(2023) | reverse-KL on-policy 蒸馏,减少 exposure bias | 理论框架 |
| **`arXiv:2611.03133`** *Student-Prefix Teacher Adaptation*(2026) | 先在学生生成的前缀上适配教师,再蒸馏 ⇒ 监督在**学生真正走到的状态**上更可靠 | **直接对应**"forced 步要在自己走到的状态上练" |
| `arXiv:2606.19659` SAGE-OPD(2026) | 只在可靠轮次干预 + 教师置信度加权,**防止多轮复合误差** | 干预位置的选取策略 |
| `arXiv:2605.19433` *Backtracking When It Strays*(2026) | 监控学生 rollout,回退到教师纠正的安全态,同时处理两侧 exposure bias | 回退机制 |
| `arXiv:2412.07057` *Interactive and Hybrid IL Provably Beats BC*(2024) | state-wise 交互标注**可证明**优于 BC | DAgger 类方法的理论 |

**注意**:我们 O 轮做过 DAgger-SFT,**FAIL**(压到熵 0.22 也没用)。但 O 轮 DAgger 是"在模型状态上给 gold 动作",
而 `2611.03133`/`2605.19433` 强调的是**教师在该状态上重新求解**,两者不同。这是一个未试的变体。

## 7. 优先级建议

按"能直接救活一个已判 FAIL 的项"排序:

| 序 | 方向 | 依据 | 成本 | 判据 |
|---|---|---|---|---|
| **1** | **B-2 重跑,过格式可学性门** | F3 + `2607.18759`(相对位置泛化) | 20 min | v8r2 带内 ≥0.50;m60 深带 ≥0.38 |
| **2** | **训练期随机位置抖动**(不改推理格式) | `2602.14050` | 15 min | 深带 hazard 后段是否掉回 1.2% |
| **3** | **分块输出(5 步一块,块间 replan)** | `2610.01626`/`2507.09061` | 1–2 h(需改生成器) | forced 步有效 horizon 是否缩短 |
| 4 | 循环深度(StepJEPA 式) | `2611.40377` | 3–5 h + 工程 | 同参数下 forced 步正确率 |
| 5 | 搜索/验证(process verifier) | `2408.03314` | 已有共识通道,边际低 | 已 0.46,接近上限 |

**建议**:先做 1 和 2(共 35 分钟,纯训练侧改动,不碰推理)。若 1 过门且 m60 ≥0.38 ⇒ B-2 翻案,
相对索引成为主线(须标 oracle 辅助);若 2 有效 ⇒ 得到不依赖 oracle 的版本。
两者都失败 ⇒ 才考虑 3/4(需改生成器或架构)。

## 8. 检索方法说明

- 来源:arXiv API(`export.arxiv.org`),按 relevance 与 submittedDate 排序,每个查询取前 10–15 条。
- 时间范围:以 2023–2026 为主,重点 2026 年预印本。
- **未核实**:所有 arXiv id 与结论均来自 API 返回的摘要,**未逐篇读全文**。引用前须核对原文。
- 已知缺口:没有检索到"网格最短路的 forced/choice 步分解"这类直接对应的工作——
  这个分解是我们自己的口径,文献里没有同名概念。
