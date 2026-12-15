# 深带墙:问题总结 + 文献方案(2026-12-14)

> 背景:E11(循环深度)已判 FAIL 并伤中带;E12(读出规则 rollout)/E13-lite(隐状态读出)正在跑。
> 本文做两件事:**把问题按最新证据重新表述**,以及**把文献里还没试过的杠杆列出来并排序**。
> 所有数字都标了来源:† = 本项目实测/复算;外链 = 文献。

---

## 0. 一句话

深带 0.32 不是"不会走迷宫",而是**一个在训练分布上正确的方向先验("往下走"),在少数陷阱处压过了局部证据**;
而局部证据(表值)只差 2,且模型只把它当布尔检查。**本轮新发现:整个基准的终点恒在起点右下,方向先验在边际上是对的**——
这既是模型的护身符,也是它学不会条件计算的原因。

---

## 1. 状态表

| # | 结论 | 证据 |
|---|---|---|
| 1 | 深带解题率 0.32(E10)/0.42(M50r)/0.46(A 臂) | † |
| 2 | 深带单步 q_f = 85.33%(1099/1288) | † |
| 3 | 错误**成簇**:`a=P(错\|前对)=6.4%`、`b=P(错\|前错)=54.3%`、8.5× | † |
| 4 | 致命岔口的表值**恒差 2**(183/183) | † |
| 5 | 改表值(好/坏)**都**把 D 率推高 9–10pp ⇒ 只做布尔检查 | † |
| 6 | 强制读出(β=3 / r>0.4)teacher-forced 到 20–22/50,β 非单调 | † |
| 7 | 完美执行上界 0.64–0.74 | † |
| 8 | 循环深度:深带 −0.16pp(FAIL),**中带 −9 题(p=0.004)** | †E11 |
| 9 | 局部几何覆盖 69%(深带)≈ 带内 67% ⇒ 不是"没见过形状" | †P0-0 |
| 10 | 未被覆盖的轴 = 绕行量(训练 rooms 98.4% detour<8,深带 10–14) | 账本 §31.6 |
| 11 | 长度**不是**外推(long_train topt 30–50 覆盖 41–48) | † |
| 12 | **终点相对起点 100% 在右下**(train 与 deep 都是) | †**本轮新** |
| 13 | 首步方向:D 71.9% / R 28.1%(train);深带 82%/18% | †**本轮新** |
| 14 | 训练标签由固定方向序 BFS 生成 ⇒ 多解岔口 94–99.9% 取 D | 账本 |
| 15 | E12/E13 在跑(表题面上的读出规则;隐状态上的 cls vs reg) | — |

---

## 2. 问题的三层表述

### 2.1 复合层(为什么"平均好一点"没用)

`P(整题全对) = (1−a)^k`,`a=6.4%`、`k≈20` ⇒ 0.27;实测 0.32。要 0.50 需要 **a≤3.5%**。
**要点:要动的是错误段的"长度",不是平均正确率。**

### 2.2 读出层(为什么"表没用")

模型在打平处的分数排序是"D 最大",而正确动作在 logits 里常是第二名(p≈0.25 vs 0.70)。
把表值改好或改坏,**结果一样**(都 +9~10pp D)⇒ 数值没有进入排序;只有"是不是布尔最小"进入。
强制读出能救一半(0.44),但非单调、且需要外挂。

### 2.3 先验层(本轮新证据,也是最能解释一切的一层)

**整个基准的终点恒在起点右下**(100%),所以"往下走"在边际上**是对的**:首步 D 占 72–82%。
于是模型学到的是一个**边际最优**规则;陷阱态是"条件最优"与"边际最优"冲突的地方,
而冲突的证据只有差 2 —— **弱证据压不过强先验**。

这一层解释了三件此前分开的事:
1. 为什么数据臂只挪习惯不改判别力:数据改变的是先验的强度,不是证据的强度;
2. 为什么表没用:表的 argmin 提供的正是"条件"信息,而模型已经有一个 72% 准的边际规则;
3. 为什么错误"成簇":进入诱饵段后,先验连续多步都指向 D,错误的持续性来自先验的持续性。

> 注:这不否认"深带确实难"(0.32 仍远低于带内 0.66);它只是说明**难度的一部分来自基准的方向偏置**,
> 而偏置让"学会条件计算"这件事变得更难,因为边际规则已经足够好。

---

## 3. 文献:五条路线(按与我们的契合度排序)

### 3.1 D4 对称增广 / 等变(新,最便宜,直击方向先验)

- **SiT: Symmetry-Invariant Transformers for Generalisation in RL** — 指出"全局 90° 旋转是精确对称、局部 patch 不是",
  把对称性做进注意力可提升 OOD 泛化;并强调**动作也要随状态同变**。
  [openreview](https://openreview.net/pdf?id=SWrwurHAeq)
- **E(2)-Equivariant Graph Planning for Navigation**(RA-L 2024)— 注入 `R²⋊D₈` 对称后,**对大图泛化更好、退化更少**。
  [khoury.northeastern.edu](https://www.khoury.northeastern.edu/home/lsw/papers/ral2024-equnav.pdf)
- **ARC-AGI-2 Technical Report** — 用 D4 增广"**防止方向敏感启发式**"(prevent orientation-sensitive heuristics)。
  这句话几乎是我们 §2.3 的处方。
  [researchgate](https://www.researchgate.net/publication/401720035_ARC-AGI-2_Technical_Report)
- **Integrating Symmetry into Differentiable Planning** — 把 VIN 的卷积看成 `Z²` 上的 D4 可操纵场,
  规划器因此等变。[openreview](https://openreview.net/pdf?id=lxdWr1jN8-h)
- **How Do Transformers Learn to Represent Symmetries?**(arXiv:2610.10305)— 有限增广能否让 Transformer 学到对称,
  给出可学性排序(非保角 < 保角 < 平移/旋转/尺度子群)。[arxiv](https://arxiv.org/abs/2610.10305)

**对我们的含义**:D4 增广不是"更多数据",而是**把边际最优的先验换成必须做条件计算的规则**。
这正是 §2.3 指出的病灶。而且它同时消掉 §1.14 的标签伪影。

### 3.2 读出/值头(已在做)

- Discrete NAR(ICML 2025):架构足以容纳正确解,连续读出在 OOD 失败;用离散状态转移动监督可得"可证明正确"。
- Neural A*(ICML 2021, Yonetani et al., arXiv:2009.07476):网络出**势/代价图**,argmin 由外部硬搜索执行。
- Park et al. 2025(arXiv:2502.06047):同时回归距离与其梯度,证明全局最小即精确最短路。

### 3.3 递归不稳定(§16,已核对)

Tong et al. ICLR 2026(arXiv:2604.15306):空间迁移强、长度崩;**数据覆盖设上限**、RL 只稳不超、
平行采样救不了;**加"刚好越界"的窄带数据可救**。
我们的对应:长度不是我们的边界(已覆盖),**绕行量才是**(§1.10);窄箱版尚未测。

### 3.4 验证器/搜索(结构性,非平行采样)

- **On the Scaling Flaws of Verifier-Guided Beam Search**(ICLR 2026):验证器引导的束搜索**不如重复采样**。
  [openreview](https://openreview.net/pdf?id=ZN1fL8jLfr)
- OCL 搜索(arXiv:2606.00618):**按深度配预算**的 A* 式搜索,规划域 87.3% vs MCTS 49.8%。
  与我们的"错误成簇/深节点欠探索"同构,但属规划域、且需要可用的启发式。

### 3.5 势/对偶(理论)

HodgeRank(Jiang et al. 2011)、SEDD 的比值学习、p-eikonal 退火 —— 已在 `MATH-ROUTE` 与复核文档里,
这里不重复;唯一新增:**这些都不解决"先验 vs 条件"的问题**,它们改的是读出形式。

---

## 4. 新实验提案(还没做的)

### E15(诊断,零训练,≈15 分钟 GPU):**旋转评测集**

**假设**:如果模型靠的是"右下方向先验",那么把评测题面整体旋转后,深带正确率会显著下降。

**做法**:用 `harpll/gen_d4_aug.py`(本轮已写)对 `data/ood_len3`/`ood_len2`/`pilot_v8` 的评测段做
`r90/r180/flipv/trans` 四个变换(题面与动作同步重写,已用 BFS 逐条验证合法且最优),
用**同一个权重**跑 rollout,比较原始 vs 旋转。

**判据(冻结)**:
- 旋转后深带 ≤ 原始 −10pp ⇒ **方向先验主导**,E16 必做;
- 旋转后持平(±5pp)⇒ 模型已等变,墙不在方向,转 E14(绕行窄箱);
- 旋转后更高 ⇒ 少见,单独记录(可能原方向恰是"难方向")。

**成本**:4 个变换 × 3 带 × 50 题 ≈ 15 分钟。

### E16(训练,≈1–1.2 小时):**D4 增广训练**

**做法**:`python -m harpll.gen_d4_aug --src data/mix_M50 --out data/mix_M50_d4 --per 1`
每条原题随机取一个变换(语料规模不变 ⇒ **训练算力与 M50r 完全相同**),再训 6 ep 同配方。
评测跑**原始 + 旋转**两套。

**判据(冻结)**:
- 旋转集 ≥ 原始集 −5pp(等变化成立)**且** 原始深带 ≥0.44 ⇒ 真增益;
- 原始深带 ≥0.44 但旋转集崩 ⇒ 只是"学会了另一套方向先验",记为过拟合;
- 两边都 <0.36 ⇒ 方向不是主因,回 E14。

**为什么它便宜且干净**:不改模型、不改损失、不改超参,只改数据的朝向分布;
`gen_d4_aug.py` 已在本地通过 BFS 校验(见 §6)。

### E14(保留,数据轴):窄 detour 带

若 E15 判定"方向不是主因",E14 仍是对 detour 轴的唯一干净检验(替换而非追加,保持 29% 长程比例)。

---

## 5. 排序与预算

| 顺序 | 实验 | GPU | 判据 | 出口 |
|---|---|---|---|---|
| 0(在跑) | E12/E13 | ~45 min | 读出能否在 rollout 兑现;D 是否线性可解码 | 决定"读出"主线 |
| 1 | **E15 旋转评测** | 15 min | 旋转后掉 ≥10pp? | 是 ⇒ E16;否 ⇒ E14 |
| 2 | **E16 D4 增广** | 1.2 h | 等变 + 原始 ≥0.44 | 定"先验"是不是主因 |
| 3 | E14 窄 detour | 1.5 h | rooms 涨且 corridor 不退 | 数据轴定案 |
| 4 | E13 全量值头(条件式) | 1 h | E13-lite 若 reg 胜出才做 | 内化读出 |

**新方案总成本**:约 3 小时 / ¥6,不改变现有主线。

---

## 6. 工程记录(避免重犯)

本轮 E12 连踩两个**会静默产出错数**的坑,都已修:

1. **`decide()` 在全部四个动作上取 argmax**,而 `model_action_probs` 返回的是四个动作(含不合法)的概率
   ⇒ 基线臂会选中撞墙动作。自检没发现,因为 probe dump 的 `p` 只含合法动作。
   修法:`decide(..., legal=...)`,并在 rollout 里断言 `ch in legal`。
   症状:深带 `none` 跑出 14/50(而正确基线是 16/50)。
2. **E12 用错题面**:`data/ood_len3` 是**无表**题面,四条规则全部无法触发(`tv` 为空),
   `none` 臂跑出 in 33 / mid 17 —— 这正是 `notable`(删表)的读数。
   修法:`--data-dir data/probe/true`(E10a 的带表题面,150 题)。**这条如果没抓,E12 会输出四份一模一样的假结果。**

另:Windows 上改 `.sh` 会被写成 CRLF,远端 bash 报 `set: -: invalid option`;必须转回 LF 再传。

---

## 7. 引用

- SiT: Symmetry-Invariant Transformers — https://openreview.net/pdf?id=SWrwurHAeq
- E(2)-Equivariant Graph Planning for Navigation — https://www.khoury.northeastern.edu/home/lsw/papers/ral2024-equnav.pdf
- ARC-AGI-2 Technical Report(D4 增广防方向启发式)— https://www.researchgate.net/publication/401720035_ARC-AGI-2_Technical_Report
- Integrating Symmetry into Differentiable Planning — https://openreview.net/pdf?id=lxdWr1jN8-h
- How Do Transformers Learn to Represent Symmetries? — https://arxiv.org/abs/2610.10305
- Tong et al., Generalization in LLM Problem Solving: The Case of the Shortest Path — https://arxiv.org/abs/2604.15306
- Scaling Flaws of Verifier-Guided Beam Search — https://openreview.net/pdf?id=ZN1fL8jLfr
- Yonetani et al., Path Planning using Neural A* Search — https://arxiv.org/abs/2009.07476


---

## 8. 更正(2026-12-14 晚,第二意见核查后)

- §6 的"增广后首步 D30.6/U30.6/L19.4/R19.4"是 `--per 8`(5.5 倍语料)的数。E16 用的 `--per 1` 当时实测 D 44–48%、
  **恒等变换占 44%**,方向先验只削弱约三分之一。**已修**抽样(不抽恒等、非方阵在 r180/fliph/flipv 间轮转):
  现在 `--per 1` 首步 **D 22.2% / L 23.2% / R 13.5% / U 41.1%**,恒等 0%,终点四象限 33/31/30/5。
- §2.3 的"先验层"解释仍然成立,但 **E12 的 0.94 不能当作它的证据**(那是外部每步查表,见 `RESULTS-E12E13` 顶部更正块)。
  真正检验它的是 **E15 旋转评测**:同一权重只改题面朝向,若深带掉 ≥10pp 则方向先验主导。
- E15/E16 的顺序:**E15 先做**(零训练、15 分钟),E16 视 E15 结果决定。
