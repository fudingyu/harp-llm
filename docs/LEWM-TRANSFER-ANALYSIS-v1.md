# LeWM 迁移适配分析 v1——"15M 能行"能否解决"2.78M 单步推理不够"

> 依据：LeWorldModel（Maes, Le Lidec, Scieur, LeCun, Balestriero，
> [arXiv:2603.19312](https://arxiv.org/abs/2603.19312)）全文 + 本项目 v1/v3 pilot
> 终局数据 + 两把零成本实测尺（diag_topk / diag_beam，2026-11-15）。
> 结论先行：**不适合作为容量墙的解药**——LeWM "15M 能行"的两个支柱在我们场景
> 下一个被实测否定（搜索机制），一个治的不是我们的病（SIGReg）。但可摘两件小
> 工具，且它的成功配方反向印证 O1 路线。

## 1. LeWM 三行账本

| 件 | 内容 |
|---|---|
| 模型（15M） | 编码器 ViT-Tiny ~5M（像素→192 维 latent，CLS+BN 投影）+ 预测器 ViT-S ~10M（历史 3 帧 causal，AdaLN 注入动作，自回归预测下一帧 latent） |
| 损失（两项） | `L = MSE(ẑ_{t+1}, z_{t+1}) + λ·SIGReg`（LeJEPA 的各向同性高斯正则，λ=0.1，鲁棒区间 [0.01,0.2]）——**无 stop-grad/无 EMA/无预训练**，端到端 |
| 推理（规划） | **不做生成**：CEM 采样 300 候选动作序列 × 30 迭代 = ~9000 次 latent rollout 前向，成本 = ‖ẑ_H − z_goal‖²（z_goal 来自**真实目标观测**的编码），MPC 每 5 步重规划；选出动作后**直接在环境执行** |
| 数据 | 10k-20k 条轨迹 × ~100-200 步 = **每环境 1-4M 转移**，10 epoch，单卡 L40S 几小时 |
| 成绩 | Push-T 胜 PLDM +18%、与 DINO-WM（1.2B 冻结 DINOv2 编码器）竞争，规划快 48×；环境全部为**连续控制**（导航/推块/机械臂） |

## 2. "15M 能行"的两个支柱，逐一对照我们的场景

### 支柱 A：评分器 + 外置搜索——**实测否定**

LeWM 网络内部从不算答案：它学的是"局部动力学评分函数"，组合复杂度外置给
CEM（9000 次前向/题），且成本函数（goal embedding）来自**真值目标观测**、
不依赖网络——搜索质量由 goal 信号直接驱动。

迁移到我们的任务需要两样东西，逐项检验：

1. **逐位候选质量**（gold 是否在 top-k 内）——已测（`diag_topk`，B0×3 种子，
   ood_comp，TF 前缀口径）：T1 top4=1.00、T2 top4=0.99、T4 top16≈1.0。表面上
   "候选集里有答案"，**但这主要是答案字母表很小的产物**（T1 只有 {U,D,L,R,逗号,
   EOS} 6 个合理 token，4/275 的 top-4 命中 6-token 字母表几乎必然）。
2. **序列级搜索能否回收**——已测（`diag_beam`，beam=8，best-of-8 verify，B0×3
   种子，ood_comp）：

   | 族 | greedy | best_of_beam8 | 判读 |
   |---|---|---|---|
   | T1 | 0.000 | **0.000** | 18 步路径：错误分支不衰减——模型给"局部合理但全局违约"的路径打同样高的分，8 个存活候选全是错路 |
   | T2 | 0.000 | **0.000** | 同病，全局守恒/最优性判断缺失 |
   | T4 | 0.100 | **0.250** | 答案仅 2-4 token，beam-8 覆盖了可行空间的大半 → 2.5× 回收 |

   同一管线同一判分，T4 涨 T1/T2 不涨 → 差异来自**任务结构**（答案长度×全局约束
   密度），不是实现问题。

3. **深层原因**：我们 beam 的序列评分 = NTP 概率本身——模型既当动力学又当成本
   函数，而它缺的恰恰是"全局一致性判断"（=容量墙本身）。**网络算不出的东西，
   用网络自己打分搜索也算不出**。LeWM 之所以搜索有效，是因为它的成本函数里有
   不依赖网络的真值信号（goal embedding）；而我们的任务有完美 oracle（BFS/解释
   器）——搜索机制的增值空间在我们场景=0（oracle 本身就是最优搜索器）。

**判决：搜索机制不迁移。**（若强行迁移=把 oracle 当成本函数——那是绕过模型，
只配当上界诊断，不构成算法。）

### 支柱 B：SIGReg 两项式稳定训练——**治的不是我们的病**

- LeWM 的核心贡献=证明 JEPA 无需 stop-grad/EMA 可端到端稳定（防坍塌）。
- 我们的坍塌指标三轮全健康（pair_cos 0.47-0.50、repr_std 正常）——**我们没有
  坍塌病**。
- v3 判负的病是**容量**（primitive 池 TF 0.67<0.80，步级推理算不过来）——
  SIGReg 对此无作用机制。
- 可摘项：D4d（SIGReg 替换 stop-grad+norm-MSE）依然是合理的管线简化（两项式
  +λ 二分搜索），列入 O1 轮组件库，但**预期移动指标=0**，不作为主检验臂。

### 附带错配：任务性质与数据量

- **平滑连续动力学 vs 精确离散符号计算**：LeWM 的 latent 预测容忍误差（MPC
  replanning 兜底、论文自认"finer details not fully captured"）；我们 exact-match
  不容忍，且评测=一次生成、无 replanning 机会。
- **数据量差 3 个数量级**：LeWM 每环境 1-4M 转移 vs 我们 463 条。**这是 v1-v3
  从未动过的变量**（我们只测过"更多 epoch 无效"=C2c，没测过"更多数据无效"）。
  我们的生成器程序化放量零边际成本——这是 LeWM 分析给我们的最大提醒：容量墙
  的"数据侧假设"存在一个未检验的空白。

## 3. 可摘清单（按性价比）

| # | 摘什么 | 成本 | 预期 | 判据 |
|---|---|---|---|---|
| 1 | **数据放量臂**：generator 放量至 10-50k 样本，NTP 基线重训 | 单格 ~15min（管线现成） | 若墙是数据墙→prim TF 大幅抬；若是算力墙→不动（v3 已证 epoch 维无效，这是数据维的第一次检验） | prim TF（token 口径） |
| 2 | SIGReg（D4d）进 O1 组件库 | 极小（host 侧，λ 二分） | 管线简化，成功率预期 0 | 坍塌指标 |
| 3 | ~~评分器+搜索~~ | — | **已实测否定**（beam8 零回收） | — |

## 4. 对 O1 轮的含义

LeWM 的成功配方 = **预训练大编码器(DINOv2)+小预测头+推理期规划**——它的 15M
从来不是"15M 自己会推理"。这恰好同构于我们 O1 计划的形状：**0.8B 预训练基座
（≈LeWM 的 DINOv2 位置）+ 训练期 JEPA 头（推理丢弃）+ 固定推理参数**。
agentworld-mini 的 0.8B→4B 断崖（62.9→87.7）是同一结论的另一面：**网络内部
单步计算能力随规模增长，这不是训练法能绕过的**。

## 5. 实验留档

- `harpll/diag_topk.py` → out/diag_d0/topk.json（B0×3，top1/4/16/64 覆盖率）
- `harpll/diag_beam.py` → out/diag_d0/beam8.json（B0×3，greedy vs best-of-8）
- 两把尺都进 O1 轮工具箱（换 tokenizer 后重刻度即用）

## 6. 来源

- [LeWorldModel: Stable End-to-End Joint-Embedding (arXiv:2603.19312)](https://arxiv.org/abs/2603.19312)（Maes et al. 2026，Mila）
- [LeJEPA/SIGReg (arXiv:2511.08544)](https://arxiv.org/abs/2511.08544)（anti-collapse 机制出处）
- [DINO-WM (Zhou et al. 2025, ICML)](https://arxiv.org/abs/2411.04999)（LeWM 的 foundation-encoder 对照臂）
- 本项目：docs\ALGORITHM-DIRECTIONS-v1.md §0.8（v3 终局）、docs\O1-BASE-DECISION-v1.md（O1 闸门链）
