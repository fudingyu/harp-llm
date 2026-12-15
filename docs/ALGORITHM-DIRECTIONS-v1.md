# 算法改进方向 v1 —— 基于 seed1 "任务地板 / 表征信号" 机制分析

> 依据:seed1 探针 9 槽完整表 + JEPA 定点分析(见会话记录,核心结论已在 HANDOFF)。
> 约束:固定推理参数量(HARP 前提)——所有改动必须是**训练期专用**组件(辅助头/损失/数据),推理时丢弃,模型主体参数量不变。
> 状态:方向文档,未经实验验证;进入实施前须走 preregistration v2。

## 0.5 三种子后的有效性审计（2026-11-15 深夜补）

B2 修复重跑 + 三种子数据落地后，本文各部分的证据等级更新：

| 内容 | 三种子后状态 |
|---|---|
| 三闸门分析（传导断裂） | ✅ 成立——闸3 的数学账本（TF 86.4% vs 贪心 5%，p^n）是 B0 内部现象，三种子稳健，与 8 号 bug 无关 |
| 成功率地板=能力不足 | ✅ 强化（全条件 1.7-3.3%，四主检验 Holm 全 p=1.0） |
| C1 定点=族均值（杀实例留族级） | ✅✅ **增强**——C1@T2.Z1 三种子 [0,0,0]、@T2.Z2 [1,1,1]，定点分析最坚实存活证据 |
| B2 定点=三 sheet 平均 | 🔄 从"被 bug 污染的撤回"变为"未证伪+弱方向支持"——重跑后 B2−B0 mean −0.028/+0.056，方向与预测一致但 n=12 检验力不足 |
| B3 定点=层级可分保留 | ⚠️ 降级——B3−B0@Z1 未复现（seed2 全零）；仅 B3−B2@Z1 +0.084（2/3 种子）弱存 |
| B1 定点=实例保留 | ⚠️ Z1 降级（[+0.167,0,−0.167]）；Z2 存活（mean +0.389，2/3 种子）——**B1/C1 的 Z2 抬升是 JEPA 探针唯一过半复现的信号** |
| 风格纠缠 | ✅ T4 侧铁稳（T4.Z3 三种子 18/18 格全零 vs shuffle 0.44；T4.Z1 全 0.05）；⚠️ T1 侧降级（B0≈shuffle 而非<shuffle，B1/C1 抬升不稳） |
| "数值绑定弱"（D5 动机） | ✅✅ 增强——B0@T2.Z1 三种子 [0,0,0.17]、@T4.Z1 全 0.05，数值内容 OOD 不可线性读出是铁稳事实 |
| seed1 的 B3 头条信号 | ❌ 死亡——不复现，本文若引用 seed1 单种子数字处一律以本表为准 |
| D0-D6 各方向 | 全部保留；D3/D4 的动机等级从"seed1 实证"降为"机制理论+弱方向证据"，预期管理相应下调；D4b（C1 改 margin）与 D5（数值绑定）证据增强 |
| 实施层新增 | **任何 v3 辅助损失必须过"梯度到达性验证"**（dh_max 哨兵 + 对照/处理组 checkpoint 差异检查——8 号 bug 教训）；pilot.py 的 B2 无同款 bug（torch autograd 自动反传，手工梯度转译 run_matrix.py 时才引入） |

结论：**v3 推荐组合（B3'=D3+D4a+D5，B0'=D1）结构不变，顺序强化**——先 D0+D1 抬能力地板，地板起来后探针与成功率才有分辨力，D3/D4 的传导才有东西可传。

## 0.7 D0 实测结果（2026-11-15，六 checkpoint：B0×3 + C2×3）

`harpll/diag_d0.py`（roll_acc(i)=自身前缀下逐位命中率 vs tf_acc(i)=gold 前缀），
结果 `out/diag_d0/d0_matrix.json`。三闸门之闸1（argmax 量化）的直接测量：

| 判定 | 证据（三种子平均） |
|---|---|
| **纯容量是主成分** | T1/T4 roll≈TF 逐位吻合（T1 0.69 vs 0.68；T4 0.39 vs 0.55）；TF 本身 ood_comp 仅 0.50-0.70：T1 首方向 0.19、T4 首数字 0.45；T1 偶数位（逗号）=1.00、奇数位（方向）~0.5 |
| **曝光偏差是二阶成分** | T2 ood roll(0.37-0.59) < TF(0.63-0.72)，有落差但远小于 TF 自身缺口；iid 上 roll≈TF |
| **训练量可抬 T2**（训练法墙有空间） | C2：T2 TF 0.63→0.82、T2 ood roll 0.37→0.72；但 T1/T4 对 compute 不敏感 → 要换监督形态（primitive），不是加 epoch |
| T2 失败链 | 首 op 关键位（位置 3-7）错一个 → 全链崩（roll 位置 8 后→0）——primitive 单 op 监督直接对症 |
| 早停 | T2 ood 早停率 0.83-1.0（模型大量提前 EOS）——"何时停"也是未教会的技能 |

**裁决：D1 优先实施；D2 暂缓（预置条件未触发）**。已落地为 preregistration v2
（B0c/B3c/C2c），见 docs\PREREGISTRATION-v2.md。

## 0.8 v3 终局（2026-11-15）——§2 D1 的判负条件触发，算法线封存

seed 20261113 三格（B0c/B3c/C2c）跑完，**§2 预写的判负条件成立**：

- primitive 池 TF（判据口径）= **0.665 / 0.668 / 0.667**，全部 < 0.80；
  尺子已验证（未训练同池 0.0）；C2c（53ep）与 B0c（30ep）同分 → 加算力无效。
- 分族：T1 0.56 / T2 0.79 / T4 0.53——墙的位置在**步级推理**（第一个方向字符
  需解迷宫、第一个数字需执行程序），黄金上下文在手也只对一半；
  **不是监督粒度问题，课程救不了**（本文 §2 的前提"模型当前连原语都未熟练，
  组合损失被稀释"只对了一半——原语未熟练的原因是算不过来，不是没教过）。
- 成功率地板不变（ood_comp 0.021-0.042）；探针有零星方向性痕迹（T2.Z1 B0c
  0→0.167、T1.Z1 B3c 0.438→0.50，n=12 单种子，不构成证据）。
- **再校准**：本文 M1 引用的"TF 86.4%"被逗号位污染——语义位训练分布内
  也只有 ~0.5-0.6，该规模真实逐位能力比 86.4% 显示的更弱。

**按 preregistration v2 §⑤ 止损：seed2/3 不跑，D0-D6 算法线封存，等 O1 基座。**
本文保留为机制档案；D0/容量判据/组件库/统计管线四件交付物直接服务 O1 轮。

## 0. 机制→方向映射总表

| # | 机制发现(证据) | 改进方向 | 文献锚点 | 成本 |
|---|---|---|---|---|
| M1 | exact-match = p^n 指数压缩 + 地板截断(TF 86.4% → 贪心 5%) | D0 滚动 TF 诊断 / D2 采样调度 | Huszár 2015 批评;Dynamic Scheduled Sampling 2301.13753 | 低/中 |
| M2 | token 级能力缺口(T2 只输出 1/4 ops) | D1 分技能课程 | Lake 2019 meta seq2seq;Dekker & Lake 2022;CompIL 2511.09082 | 中 |
| M3 | JEPA 梯度只在末层答案位进主干(LM head 由 NTP 塑形,读出解耦) | D3 多层对齐(REPA 式) | REPA 2410.06940;LLM-JEPA 2025 | 小 |
| M4 | B2 定点=三 sheet 平均(层级信息抵消);C1 定点=族均值(实例抹除) | D4a 层级正交罚 / D4b C1 改 margin 对比 / D4c EMA teacher / D4d SIGReg | LeJEPA 2511.08544;I-JEPA 2301.08243;VICReg | 极小 |
| M5 | 字符级数字绑定弱(NTP 只学局部字符续接;T2.Z1/T4.Z1 探针最弱) | D5 数值绑定辅助头 | Abacus 2405.17399(反面参照);probe-in-the-loop | 极小 |
| M6 | 风格纠缠(T1.Z1 ood 0.19 < shuffle;T4.Z3 全条件 ood 0.00) | D6 模板对抗 / 内容-风格解耦 | Zheng 2022 解耦 seq2seq;DANN Ganin | 小/中 |

## 1. D0(先做):滚动 teacher-forcing 诊断——把 M1 拆成"曝光偏差"与"纯容量"

**问题**:TF 命中 86.4% 但自由生成 5%,这个落差有两个候选成因:①每步条件在自己的错误前缀上分布外(曝光偏差);②每步条件不变但组合步数变长后 p^n 压缩(纯容量)。**二者对应完全不同的药方**(D1 vs D2),必须先拆开。

**设计**:评测脚本加一个 roll-TF 口径——答案区内,位置 i 之前喂**模型自己贪心生成的 token**(而非 gold),i 处仍测 argmax 命中率:
```
roll_acc(i) = P(argmax(logits[i]) == gold[i] | prefix = 生成到 i 的自由前缀)
```
对照 TF_acc(i)(前缀=gold)。若 roll_acc 随 i 快速衰减且显著低于 TF_acc → 曝光偏差成分大,D2 值得做;若 roll_acc ≈ TF_acc 且都只有 86% → 纯容量,D2 收益有限,D1 优先。

**成本**:纯评测端,vk_eval 批化生成循环里顺手加;无训练改动。

## 2. D1:分技能课程(primitive → composition)——主攻能力地板

**证据对应**:T2 失败模式=只输出 1/4 ops(原语在、组合缺);探针显示原语量(init 值)已线性可解码(0.17)但解码器从不组合。

**设计**(Lake 2019 的 primitive-first 课程思想,适配我们的模板生成器):
1. 数据生成器加两档粒度样本(程序化生成,不加标注成本):
   - **primitive 样本**:单 op 答案(如 T2 只执行一条规则一次),答案长度 4-6 字符 → p^n 压缩从 p^18 降到 p^4;
   - **prefix-conditioned 样本**:上下文里给已生成 op 前缀(合成"自己生成到一半"的分布),监督下一个 op。
2. 课程调度:epoch 前 1/3 以 primitive 为主(70%),中 1/3 混合(40/40/20),末 1/3 回全答案分布(保证收敛分布正确)。
3. 推理不变:仍是完整答案的 NTP 生成,无新增参数、无 scratchpad。

**为什么对**:M1 的 p^n 是指数墙——把"每步 86%"提高到 92%(0.86^18=5% → 0.92^18=22%)或把有效 n 缩短(primitive 监督让模型对 op 边界格外可靠),二者都直接抬地板。课程的核心是**先单独教会每个 op,再要求组合**——模型当前连原语都未熟练,组合损失在梯度上被稀释。

**风险**:课程改变了数据分布,矩阵所有条件须重跑(preregistration v2);prefix 样本的上下文格式要设计成推理时不出现的"合成态",注意别教模型在推理时输出前缀格式。

**判负条件**:primitive 样本上成功率 <80%(说明连单 op 都学不会 = 模型/预算根本不够,直接结论"2.78M 不可行,等 O1")。

## 3. D2:调度采样(答案区逐步混入自己的生成)——主攻曝光偏差

**证据对应**:TF 86.4% vs 贪心 5% 的落差(M1);D0 若拆出曝光偏差成分大则做。

**设计**(采用 Dynamic Scheduled Sampling 2301.13753 的 imitation-loss 变体,规避 Huszár 2015 对原版 SS "优化错误目标"的批评):
- 答案区每步以概率 β(i) 用模型自己的贪心 token 替换 gold 前缀:Transformer 下须两段式——先用 gold 跑一遍拿自己的续写,再喂回重算该步 loss;或每 k 步做一次"自生成步"。
- β 从 0 线性退火到 0.25-0.3,只在答案区(pars 不动)。
- imitation loss:对被替换位置的 loss 用 gold 的交叉熵 + 对未替换位置用自生成前缀下的 gold 交叉熵(原文的折中)。

**成本**:中(每步多一次前向或每 k 步一次);Vulkan 管线复用 forward,无新 kernel。

**风险**:Huszár 批评(该目标可能系统性偏离最大似然);小数据 463 条下自生成前缀方差大。**只在 D0 拆出明确曝光偏差成分后做**。

## 4. D3:REPA 式多层对齐——把 JEPA 整形压力从"末层答案位"推进到主干

**证据对应**:M3。当前 JEPA 头只读**末层答案位**表征;探针也读末层。LM head 由 NTP 塑形 → 表征改善停在最后一层,主干(2-3 层)仍是纯 NTP 几何。

**设计**(REPA 2410.06940 的核心迁移:对齐中间层,而非只对齐输出层):
- 在第 2 层(4 层中)加线性投影 P_l(La×dz,La=d=256),把中间层隐态(答案区位置)对齐到同一 JEPA 目标:
  `L_align = ‖norm(P_l·h_l[ans]) − tgt‖²`,λ_REPA ≈ 0.5~1.0(REPA 论文用大权重+前期强、后期退火)。
- 投影头训练后丢弃 → 推理参数量不变。
- REPA 的实测教训(作者与 follow-up "REPA Works Until It Doesn't"):对齐要在训练**早期**权重最大(前期把几何摆对,后期让任务损失接管);末层对齐会与任务头打架 → 我们当前"只对齐末层"恰好踩了它的坑。

**为什么对**:这是"表征改善传导到生成"的最直接文献先例——REPA 在扩散模型上把生成质量训练加速 17.5×,机制就是"表征对齐先改变主干几何,生成头跟随"。我们的 D3 = 同构操作。

**成本**:小(一个线性头 + 一次 host matmul;repr 提取已有)。

**预期移动指标**:探针槽位不变差的前提下,ood_comp 成功率对 B3 条件先动;若探针抬而成功率不动,则传导闸门仍在(回去看 M1)。

## 5. D4:JEPA 定点修正包——直接落实 B2/C1 的定点教训

**证据对应**:M4。B2 定点=三 sheet 平均(层级信息数学上抵消);C1 定点=族均值(实例抹除)。

- **D4a 层级正交罚(B3 专属,一行损失)**:
  `L_orth = Σ_{i<j} cos²(pred_i, pred_j)`(pred_k=第 k 级头的预测),λ≈0.1。
  作用:显式禁止"三个头输出同一个平均方向"——B3 定点分析显示它天然保留层级可分性,加正交罚把这个性质从"涌现"变成"约束"。
- **D4b C1 改 margin 对比(负对照的合法版本)**:
  现 C1:MSE(z, 族内随机 mate) → 定点=族均值,实例信息被抹(这正是它做负对照的方式,但它抹得太干净,连"约束强度"都测不了)。
  改:`L = max(0, m + d(z, z⁻_mate) − d(z, z⁺_same))`(InfoNCE/margin 形式,z⁺_same=同样本另一视角)。
  作用:负样本只是**推开的下界**而非**吸引的目标**——定点不再是族均值。C1 从"塌缩负对照"升级为"带约束的对照",Z1 槽不再注定 0。
- **D4c EMA teacher 目标(I-JEPA/BYOL/Mean Teacher 标准件)**:
  目标表征取 EMA(τ=0.99)编码器副本而非当前权重 no-grad——sheet 目标更稳,减少自目标噪声。EMA 更新 = lerp,host 侧一行;头训练后丢弃。
- **D4d(可选,stretch)LeJEPA SIGReg**:各头嵌入加各向同性高斯正则,替代 stop-grad 启发式(arXiv:2511.08544)。理论干净但工程量大于收益,列 v3 观察。

**成本**:D4a/D4b 极小(纯 host numpy,现有 jepa_loss_grad 旁加函数);D4c 小。

## 6. D5:数值绑定辅助头(probe-in-the-loop)——主攻字符级数字绑定

**证据对应**:M5。T2.Z1(=init 总和分桶)是唯一连续数值槽,B0 ood 0.00——NTP 表征里数值内容几乎不可线性读出。

**设计**:训练期在答案位表征上加线性头预测数值桶标签(就是探针的 y),**梯度回传进编码器**(探针从"事后测量"变成"训练信号"),λ≈0.1:
```
L_num = CE(W_num · h[ans], bucket(sum(init)))   # T2;T4 用 |set| 桶
```
标签零成本(探针管线已有);头推理时丢弃。

**文献锚点**:probe-in-the-loop 使潜在概念可解码(Pokémon world model 辅助损失);反面教训 "Beyond Decodability"(解码探针≠编码使用)提示:此头保证"可解码",是否"被用"仍要看生成指标——所以主指标仍须是成功率/覆盖数,不能是探针。

**与 Abacus(2405.17399)的关系**:Abacus 加 place-value 位置嵌入效果好但要动推理参数与 PE 结构,违反固定推理参数约束;D5 是它的"训练期替身"。

## 7. D6:风格去纠缠——主攻 T1.Z1<T4.Z3 式塌陷

**证据对应**:M6。B0 在 T1.Z1 的 ood 探针(0.19)低于随机桶(0.1)与 shuffle(0.286)——iid 风格方向在训练池占优、OOD 断裂;T4.Z3 全条件 ood 0.00 同病。

- **D6a 模板对抗头(最小版)**:线性头从答案位表征预测 template_id,梯度反转(Ganin DANN),λ 小(0.05)且后期退火。风险:模板信息对 NTP 预测可能真有用,过强会伤 loss;必须 λ 退火 + 监控 NTP loss。
- **D6b 内容-风格双投影(Zheng 2022 思路,v3)**:表征拆 content/style 两个线性投影,JEPA/sheet 目标只定义在 content 投影上,style 投影接模板判别(不反转,作副产品)。手术量中等,是"解耦改善组合泛化"的直接文献对应。
- **D6c 数据侧(零算法)**:批内模板平衡采样 + 同程序多表面形式改写(generator 支持,改写即增广)——先做这个,它最便宜。

## 8. 推荐组合(pilot v3 预注册草案)

**原则**:先诊断(D0),再加"极小成本×强机制对应"的组合,一次只动一个叙事变量。

**v3 最小组合**(全部训练期专用,推理参数量不变,符合 HARP 前提):
```
B3' = B3 + D3(多层对齐) + D4a(层级正交罚) + D5(数值绑定头)
B0' = B0 + D1(课程)                        # B0' 对照排除"课程本身"的混淆
对照:B3'(组合) vs B3(v1 复跑) vs B0'(课程版 NTP) vs C2'(课程版 compute-matched)
主检验:B3' − B0' on ood_comp;探针槽 + T2 op 覆盖数作机制指标
```
若 D0 诊断显示曝光偏差大 → 追加 D2;若模板对抗不伤 NTP → D6a 进入下一轮。

**判负/止损预置**:primitive 样本成功率 <80% → 结论"容量墙",停止算法改进,等 O1;B3' 探针抬而成功率不动 → 传导闸门=LM head,尝试答案区 LM head 低频重训(成本高,v4 议)。

## 9. 明确不做(理由留档)

- **加大模型/参数**:违反 HARP 固定推理参数量前提——这是实验的自变量边界,不是可调旋钮。
- **batch 8→32 提利用率**:preregistration 冻结项,改变梯度噪声结构,留 O1 后工程轮。
- **RL/序列级 reward(MRT)**:463 样本下方差不可控,且无 VLP 预算;TF/课程先把监督信号榨干。
- **动 B1/B2/C1 条件定义**:矩阵 v1 三种子还没跑完,先出统计再谈改设计。

## 10. 来源

- REPA: [arXiv:2410.06940](https://arxiv.org/abs/2410.06940)(Training Diffusion Transformers Is Easier Than You Think, ICLR 2025 Oral)
- LeJEPA/SIGReg: [arXiv:2511.08544](https://arxiv.org/abs/2511.08544)(Balestriero & LeCun)
- I-JEPA/EMA teacher: [arXiv:2301.08243](https://arxiv.org/abs/2301.08243);EMAN: [arXiv:2101.05379](https://arxiv.org/abs/2101.05379)
- Abacus Embeddings: [arXiv:2405.17399](https://arxiv.org/html/2405.17399v1)(NeurIPS 2024)
- Dynamic Scheduled Sampling: [arXiv:2301.13753](https://arxiv.org/html/2301.13753);scheduled sampling 原版批评: Huszár 2015 "How (not) to train your generative model";Professor Forcing: [arXiv:1610.09038](https://arxiv.org/abs/1610.09038)
- primitive→composition 课程: Lake 2019 meta seq2seq(NeurIPS);Dekker & Lake 2022;CompIL: [arXiv:2511.09082](https://arxiv.org/abs/2511.09082)
- 解耦×组合泛化: Zheng et al. 2022 "Disentangled Sequence-to-Sequence Learning for Compositional Generalization";[arXiv:2210.00482](https://arxiv.org/html/2210.00482v2)
- 探针方法论警示: "Linear Probes Detect Task Format, Not Reasoning Mode" [arXiv:2606.02907](https://arxiv.org/html/2606.02907v2);"Beyond Decodability" (Shen et al. 2026);"Cosine Misleads" [arXiv:2606.05753](https://arxiv.org/html/2606.05753v1)
- JEPA×语言现状: "The JEPA Paradox in Language" [arXiv:2607.23531](https://arxiv.org/html/2607.23531v1);"Objective or Recipe?" [OpenReview FQHdKJNlD6](https://openreview.net/forum?id=FQHdKJNlD6)
