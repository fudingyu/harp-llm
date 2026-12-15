# 文献档案：E0/⑬ 之后六个开放问题的解法盘点

**冻结日期**：2026-11-23（分析完成于任何新实验之前）
**检索通道**：OpenAlex API（主，含摘要重建+引用数）、arXiv API（限流时退避）、
WebFetch（单篇 abs 兜底）。**证据等级**：A=读了摘要且含关键数字；B=读了摘要；
C=仅标题/一句话（本文中已标注）。与 2026-11 之前负责人既有清单（STaR/R1/
TinyZero/Snell/Lightman/Zhou/Lee/Power/Dziri 等）互补，不重复收录。

---

## 问题 1：SFT 收窄采样支撑（v8 ood_len pass@64=0.66 < 贪心 0.80；d_cur NARROWED）

**这是文献中最成熟的一条线，且存在零训练解。**

| 论文 | 证据 | 核心 | 对我们的动作 |
|---|---|---|---|
| **Weight Ensembling Improves Reasoning**（2504.10478, 2025, cites=43） | **A** | 逐字命中我们的现象：SFT 中 Pass@1 稳定升、Pass@k 快速崩；**把最新 ckpt 与早期 ckpt 权重插值（WiSE-FT）几乎完全恢复 Pass@k 且同时改善 Pass@1**；与温度缩放互补（温度只能在 bias-variance 间权衡，插值同时降两者）；RL 续训数据效率也更好 | **批次 0 首选**：我们有全部 epoch 存档（ep1/2/4/8/12）。线性插值 LoRA 参数→测 ood_len pass@64。零训练 |
| **Preserving Diversity in SFT**（2408.16673, ICLR 2025, cites=51） | A | CE 只最大化观测数据似然→多样性下降；提出博弈论形式，等价于**reverse KL + 熵正则**；GEM 算法，3B-70B 上 CE 级下游性能+显著多样性 | 若插值不够：换 SFT 目标（GEM 式）重训 F0 |
| **SED-SFT: Selectively Encouraging Diversity in SFT**（2602.07464, ACL 2026 short, cites=8） | A | CE 诱导 mode collapse，限制后续 RL 探索；SFT 中**选择性**鼓励多样性 | 备选（实现更简单） |
| **CurioSFT / Entropy-Preserving SFT via Adaptive Self-Distillation**（2602.02244, ACL 2026 long, cites=14） | A | SFT→RL 的瓶颈是 SFT 过度自信+多样性下降；自探索蒸馏（向温度放大自教师）+ 熵引导温度选择；SFT 阶段 OOD **+2.9**，后续 RL **+5.0** | 若插值不够：先做这个（数据不动只换目标） |
| **SRFT**（2506.19767, ICLR 2026, cites=93） | A | 熵视角：SFT=粗粒度全局策略改变，RL=细粒度选择性优化；熵感知加权单阶段统一 | 理论语言 + 单阶段备选（改动大，暂缓） |
| **Proximal SFT**（2508.17784, 2025） | B | TRPO/信赖域式 SFT，缓解泛化退化 | 备选，改动中等 |
| **The Choice of Divergence**（2509.07430, ICLR 2026, cites=48） | **A** | RLVR 的 Pass@1↑/Pass@k↓ 悖论：reverse-KL 加速收窄、无散度项无保护；**mass-covering f-散度（forward KL/JS）对初始策略做 rehearsal** 可缓解 | 若 E1' 复活：GRPO 加 forward-KL 锚（DPH-RL 式） |
| **Weak-Model Guidance in RLVR**（2608.27420, 2026） | A | RLVR 熵塌缩→大 k pass@k 掉；**用更弱模型产的前缀续写**恢复覆盖，增益随 k 增大 | 我们不适用（base 格式崩、d_cur T4 近灭），但机制=跨生成器多样性，支持 SE-BoN |
| OPD 线：GKD（2306.13649, ICLR 2024）、OPD 综述（2604.00626, cites=206）、Rethinking OPD（2604.13016, cites=368）、Self-Distilled Reasoner（2601.18734, cites=721）、CataOPD（2609.29518）、Entropy-Aware OPD（2603.07079）、Decoupling KL and Trajectories（2605.16826） | B | on-policy 蒸馏（学生自采样+教师 token 级监督）修复 off-policy 分布错配；熵感知版本防止收窄；CataOPD 用教师作"催化剂"处理无正样本 | 若走"自蒸馏"路线：GKD 框架 + 我们的精确验证器做教师信号（比 logits 教师更便宜） |
| **RLVR Implicitly Incentivizes Correct Reasoning**（2506.14245, ICLR 2026, cites=333） | **A** | 反方：RLVR **能扩展推理边界**（非仅采样效率）；提出 **CoT-Pass@K**（中间步也须正确） | 报告纪律：我们的 E0 pass@k 只算终答；应同时报 CoT-Pass@k 作为口径对照（不改变门 C，因为协议指标=终答） |

**综合判断 P1**：我们的 d_cur NARROWED 与 v8 pass@64<贪心不是孤例，而是
"CE-SFT 收窄分布"的标准现象；**最便宜的解法是权重插值（零训练），其次
是换 SFT 目标（熵保留）**。若两者都无效，再考虑 OPD/RL。

---

## 问题 2：T4 残余失败（格式完备但错；mn448 剩 21/60）

| 论文 | 证据 | 核心 | 对我们的动作 |
|---|---|---|---|
| **VerMCTS**（2402.08147, 2024, cites=39） | **A** | 用逻辑验证器**检查部分程序**给出价值上界，引导 MCTS；pass@5000 绝对 **+30%** vs 重复采样 | **T4 步级回溯的模板**：t4_program 可对任意前缀精确校验（值上界=剩余步数），与 VerMCTS 结构同构 |
| **LogicTrack**（2026-09） | C | 形式逻辑求解器逐步打分驱动回溯树搜索 | 同上（标题级证据，待补 ID/摘要） |
| **VGSC / Verifier-Guided Self-Consistency**（2611.06606, 2026） | A | 步正确性 + 未来结果估计双信号驱动 accept/resample，保持多轨迹+末端一致性；比纯 BoN 能"转向"而不窄化 | T4：双信号均有确定性版本（前缀正确性 + 剩余步可行） |
| **Limits of PRM-Guided Tree Search**（2510.20272, 2025） | **A** | 23 题案例：PRM 树搜索**不优于 BoN**；原因=PRM 状态值估计差、深度越深越不可靠、OOD 泛化差 | **反面教材→我们的优势**：t4_program 是精确验证器，不受此三限 |
| **ROC-n-reroll**（2507.12399, 2025） | A | 验证器不完美时 BoN/RS 极限由 ROC 几何决定；RS 优于 BoN | 精确验证器=完美 ROC → ⑬ 的 pass@N 是干净上界，可直接引用 |
| **Lessons of Developing PRMs**（ACL 2025 Findings, cites=197） | A | MC 估计步标签有系统问题，PRM 易高估 | 不要训练 PRM；用符号步级真值 |
| ThinkPRM（TMLR 2026, cites=172）/ GenPRM（AAAI, cites=125）/ RM-R1（ICLR 2026, cites=203） | B | 生成式验证器（CoT 验证）数据效率高、可 scale test-time | 备选（若需对无符号真值的族做步级验证）；我们 T4 不需要 |
| **Is Self-Repair a Silver Bullet?**（2306.09896, ICLR 2024, cites=306） | B | 无外部信号的自我修复基本无效；**执行反馈/测试**驱动时有效 | T4 修复必须用 oracle 前缀校验（不能靠模型自查） |
| **RLEF**（2410.02089, 2024, cites=202） | B | 用执行反馈做 RL，模型学会利用反馈修复 | 若走训练路线：修复行为可用 RL 内化（成本高，暂缓） |
| CodeTree（NAACL 2025, cites=78） | B | 执行反馈+树搜索做代码生成 | 工程参考 |
| **CES benchmark**（2510.15079, 2025） | A | 程序执行模拟：81% "coherent"，其中 **53% 仍错**；推理模型反而更 incoherent（语言捷径） | T4 的"通顺但错"是普遍结构；报告引用 |

**综合判断 P2**：文献支持"精确验证器 + 步级回溯"路线；PRM 路线的失败原因
（不精确/深度/OOD）恰好都不适用于我们。VerMCTS/VGSC/LogicTrack 给出现成
算法结构；**Aletheia（下）进一步证明小模型可学修复**。

---

## 问题 3：s15 种子级分布缺失 + 种子方差

| 论文 | 证据 | 核心 | 对我们的动作 |
|---|---|---|---|
| **A Sober Look at Progress in LM Reasoning**（2504.07086, 2025, cites=126） | A | 推理评测缺统计根基、单点比较不可靠 | 报告纪律（我们已按种子合并） |
| **Lessons from the Trenches on Reproducible Evaluation**（2405.14782, 2024, cites=333） | B | 评测灵敏度/可复现性方法学 | 引用 |
| Ensemble LLM Survey（2025, cites=113） | B | LLM 集成方法地图 | 引用（SE-BoN 定位） |
| **本项目零成本实证**（⑬ 数据离线） | — | 3-seed 22/22/20 并集：T4 comp **94.0%(mn220)/97.7%(mn448)**；**pass@192=100%**；s15 的 19 道 c=0 题全被 s13/s14 覆盖；t4cf 无集成增益 | **SE-BoN 确认跑**（~1h）；预注册 ≥48/60 |

**综合判断 P3**：无专治论文；权重插值（P1）与 SE-BoN（本项目）是两条互补的
"多样性来源"路线——前者单模型内恢复，后者跨模型并集。

---

## 问题 4：规模分诊（4B）

| 论文 | 证据 | 核心 | 对我们的动作 |
|---|---|---|---|
| **Reward Granularity in RLVR: small LMs**（2607.02869, 2026） | **A** | 0.5B Qwen2.5：过程奖励 **63.7% vs 结果奖励 53.8%**（+10pp）；混合权重失配会反伤 | 若 4B 走 RL：奖励必须含步级项（我们免费） |
| Learning from Less（2604.18381, 2026） | B | 低数据/低算力 RLVR 可行 | 支持小预算 RL |
| RLVR Implicitly...（2506.14245） | A | RLVR 可扩展边界（反 Yue） | 与 Yue 并列引用，避免单边叙事 |
| TinyZero（负责人清单） | — | 3B 纯 RLVR 单卡复现 | E3 的依据 |

**综合判断 P4**：4B 分诊设计不变；RL 阶段设计改为"过程奖励 GRPO + forward-KL 锚"。

---

## 问题 5：CoT 格式 / 长度泛化

| 论文 | 证据 | 核心 | 对我们的动作 |
|---|---|---|---|
| Transformers Provably Learn CoT with Length Generalization（NeurIPS 2025, cites=28） | B | 状态更新型 CoT 的任务上，长度泛化可证明 | 支持我们的逐步状态记账格式（T1/T4） |
| Finite State Automata Inside Transformers with CoT（ACL 2025, cites=22） | B | 机制层面：CoT 让 Transformer 实现状态机 | 解释 T1/T4 的可行性边界 |
| Algorithmic Scratchpads and Curriculum Staging for Tiny Transformers（2610.09003, 2026） | B | 10M 级小 Transformer，scratchpad 展开+课程分阶段学四则运算 | "格式+课程"在小模型可行；与 D-cur 教训对照 |
| Transformers Can Achieve Length Generalization But Not Robustly（2402.09371, 2024, cites=108） | B | 加法长度泛化可成但不稳健 | 警示：不要指望单一格式改动 |
| Globality Barrier / Inductive Scratchpad（NeurIPS 2024, cites=68） | B | 全局性任务需要归纳式 scratchpad | T4/comp 塌陷的理论语言 |

**综合判断 P5**：格式路线（距离场逐步态）有理论支持但文献均显示"可成不稳健"；
优先级维持在 P1/P2 之后（只在插值/SFT 目标都无效时再试）。

---

## 问题 6：长训练 / grokking（可选对照）

| 论文 | 证据 | 核心 | 对我们的动作 |
|---|---|---|---|
| Grokked Transformers are Implicit Reasoners（2405.15071, 2024, cites=97） | B | 隐式推理只能通过**远超过拟合点的长训练**（grokking）获得 | 12ep 可能远不够；但成本高 |
| Weight Decay Regimes in Grokking（2605.20441, 2026） | B | wd 是记忆/泛化/崩塌三区的标量控制参数 | 若做 40ep：先扫 wd |
| Spectral Theory of Grokking（2609.26679）/ Inductive Bias（2602.06702）/ Low-Rank Decay（2606.04405） | B | 机制理论（lazy→rich、LN 位置、尺度不变性） | 引用 |

**综合判断 P6**：低优先；若做，先做 wd×ep 小网格而非直接 40ep。

---

## 补充：验证器蒸馏 / 搜索轨迹（E2 的复活依据）

| 论文 | 证据 | 核心 | 对我们的动作 |
|---|---|---|---|
| **Project Aletheia: Verifier-Guided Distillation of Backtracking for SLMs**（2601.14290, 2026, cites=10） | **A** | <10B 小模型在严格约束满足上失败=线性过度自信轨迹；**用验证器引导蒸馏"冲突检测+回溯"过程**（而非只蒸馏答案） | **E2 的直接背书**：我们的 2300 行搜索轨迹（撞墙/偏离→回退）正是这类数据；若 P1 解药无效，E2 升级为主攻 |
| Backtracking When It Strays（2605.19433, 2026, cites=14） | B | 回溯蒸馏的双重暴露偏差；回到最后安全态+教师纠偏 | E2 设计警示（我们的数据已有"回退到(r,c)"安全态） |
| ASTRO（2507.00417, 2025, cites=17) | B | 用 MCTS 轨迹（反思/回溯）+ RL 训练搜索式推理 | E2 的 RL 版备选 |
| How Much Backtracking is Enough?（2025-05） | C | SFT 中回溯步数剂量与后续 RL 的交互 | E2 剂量设计参考 |

---

## 补充检索（覆盖缺口，2026-11-23 补）

**小模型推理基线**：
- **ThinkSLM**（EMNLP 2025, cites=70）：首个 SLM 推理基准，72 个 SLM×17 个基准×3 次重复；结论=小模型推理并非不可能，取决于训练方式。→ 4B 分诊的对照语境；也支持"0.8B 失败不等于小模型失败"。
- Small Language Models: Survey（2409.15790, cites=314）。

**权重空间方法（P1 的零训练备选）**：
- WiSE-FT 原始（2109.01903, CVPR 2022）：微调权重与预训练权重插值恢复 OOD 鲁棒性——WiSE-FT-for-reasoning（2504.10478）把它搬到 Pass@k。
- **MonoSoup**（2602.09689, 2026）：单 ckpt 后处理——对每层更新做 SVD，拆成高能（任务适配）/低能（入侵）方向并抑制后者；data-free、无超参。**若早/晚 ckpt 插值损害 pass@1，这是第二备选**（只需一个 ckpt）。
- RESTA（ACL 2024, cites=166）：任务算术（权重向量加减）在 PEFT 上有效——支持"LoRA 参数线性操作"的合法性。
- Model Fusion via Bayesian Optimization（NeurIPS 2024）：ckpt 选择/融合的超参搜索框架（若插值 α 需要更细搜索）。

**数据重复（否决 40ep grokking 的依据）**：
- **Internal Data Repetition Destroys Language Models**（2606.24998, 2026）：在 Chinchilla 时代重测重复代价，用无重复拟合的 scaling law 报告 compute-equivalent loss——重复显著损害模型。
- Selecting Repetition Counts Across Model Scales（2610.05126, 2026）：最优重复次数随模型规模变化。
→ 我们 12ep 已经是 12× 重复；40ep=40×，文献方向明确不利。**grokking 长训练对照降级为"仅在你明确要求时做，且先做 wd 网格"**。

---

## 五条交叉洞察

1. **我们的现象不是模型怪癖，而是 CE-SFT 的普遍签名**：WiSE-FT 论文把
   "Pass@1↑/Pass@k↓"作为独立失败模式研究，Preserving-Diversity/CurioSFT/SRFT
   从损失函数层面解释同一机制。d_cur 的 NARROWED 与 v8 的 0.66 应合并叙述。
2. **"精确验证器"把我们放在 PRM 文献的有利一侧**：PRM 树搜索失败的三条
   原因（不精确/深度/OOD）在符号验证器下全部消失；VerMCTS 的 +30% 与
   ROC-n-reroll 的完美 ROC 极限共同支持"T4 步级回溯"的高先验。
3. **宽度问题有两个正交解**：单模型内用权重插值（WiSE-FT），跨模型用
   种子并集（SE-BoN）。两者都不改训练配方，符合"零和"约束。
4. **若要再训练，目标函数比数据更关键**：CurioSFT/GEM/Proximal-SFT 都是
   "同数据换损失"；E2/Aletheia 是"同任务换轨迹形态"。前者便宜一个量级。
5. **评测口径要补 CoT-Pass@K**：终答 pass@k 会低估"推理边界"（2506.14245）；
   我们 ⑫ 的门 C 对部署协议仍成立，但论文报告应双口径。

---

## 修订后的实验矩阵（判据草案，待冻结）

| 批次 | 实验 | 依据 | 成本 | 预注册主判据（草案） |
|---|---|---|---|---|
| **0a** | SE-BoN 确认跑：3 seed 各 22/22/20 采样，T4 comp+cf | 本项目 ⑬ 离线 | ~1h ¥2 | T4 comp ≥48/60（并集估计 56-59） |
| **0b** | **WiSE-FT 扫描**：ep12 × ep{1,2,4} × α∈{0.2,0.4,0.6,0.8}，测 ood_len pass@64 + iid pass@1 | 2504.10478 | ~1.5h ¥3 | ood_len pass@64 ≥0.85（vs 0.66）；iid pass@1 不降 >3pp |
| **1** | T4 步级回溯修复：B1 前缀诊断 → B2 截断续生成（VerMCTS/VGSC 式） | VerMCTS/LogicTrack | ~2h ¥4 | 单 ckpt T4 comp ≥45/60（mn448） |
| **2a** | 若 0b 达标：E1' GRPO（过程奖励 + forward-KL 锚） | 2607.02869 + DPH-RL | ~10h ¥19 | 原 §10.3 判据（126/150） |
| **2b** | 若 0b 不达标：F0-Curio 熵保留 SFT（或 GEM）3 seed → pass@64 | CurioSFT/GEM | ~1.5d ¥18 | pass@64 ≥0.85；协议护栏 |
| **3** | 4B 分诊 A1-A3 | TinyZero/gate C | ~7h ¥12 | pass@64 ≥0.85 |
| **4** | E2 搜索轨迹蒸馏（Aletheia 式，数据已就绪） | 2601.14290 | ~1d ¥12 | 搜索样轨迹提升 pass@64 或 T4 修复率 |
| **5** | 可选：40ep×wd 网格 / CoT 格式改写 / CoT-Pass@K 双口径 | grokking/format 线 | 视预算 | 暂缓 |

**建议执行序**：0a+0b（同一次开机，~3h）→ 结果决定 2a 还是 2b；批次 1 与 0 并行
（0b 扫描时 GPU 空档）。所有判据在开机前写入 PREREG §10.8/§10.9。
