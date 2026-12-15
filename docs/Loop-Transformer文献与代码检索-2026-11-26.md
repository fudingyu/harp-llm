# Loop Transformer 文献与代码检索（面向 harp-llm 复现）

**日期**：2026-11-26（GLM-5.4 于 2026-11-23 发布）
**补充**：2026-11-29 追加 §9（Inkling 2 Mini 与 TML-d24-varloop-research 一手事实；dlouapre《Looped transformers》文章与实验代码评估；据此修正 §5.4 第 3 / 6 / 7 条）；2026-12-02 追加 §10（MoLT、Looped-Qwen3.8-27B、LoomFormer 三项新参考的评估）
**目的**：为在 harp-llm（Qwen3.5-0.8B 文本塔 + LoRA r16 + 合成规划任务 T1/T2/T4）上复现 GLM-5.4 的 Loop Transformer 提供文献与代码底稿。本文只做检索与映射，不含任何实验结论。
**检索通道**：智谱官方博客（中/英）、arXiv API（复用 `tools/arxiv_q.py` 的代理通道：12 组检索式 + 4 页分页 + 75 个编号批量核验，其中 1 个被证伪后弃用）、arXiv 摘要页与 HTML 全文、GitHub 仓库页、HuggingFace 页、Awesome-Loop-Models 目录。
**证据等级**：**A** = 读到摘要或正文的相关段落且含关键数字；**B** = 读到摘要（含节选）；**C** = 仅标题。来源类型另标 **【官方】【论文】【代码】【目录】【二手】**；**【推断】** 是作者本人的推理，未经实验验证。A 级中有 11 篇由协查任务核对了 arXiv HTML 全文的相关段落（见文末的详稿路径）。
**纪律**：正文所有 arXiv 编号均经 API 或摘要页核验。2026 年的论文绝大多数是未经同行评审的预印本，venue 以 arXiv comment 或官方仓库为准。

---

## 0. 结论先行

1. **官方只披露了机制，没有披露配方。** GLM-5.4 = 把 GLM-5 基座的中间 28 层跑 2 轮，外加三项改动。层号区间、门控公式、训练 token 量、学习率、是否全参数训练均未披露；权重未发布（HF `zai-org` 止于 GLM-5.3），无论文，无 vLLM/SGLang 实现。能复现的是「机制」，不是「数值」。
2. **这条路线在 2026 年已是一条成型的文献线**：「把已预训练模型改造成循环模型」。与你设定最接近的是 [2608.11233](https://arxiv.org/abs/2608.11233)：Qwen2.5-0.5B-Instruct 切成 Prelude / 共享循环块 / Coda，**冻结基座、只训 6M 参数的 adapter**，一轮时与原基座相当。其后依次是 Retrofitted Recurrence（2511.07384）、LoopRes（2611.31094）、LoopUS（2605.11011）。
3. **三项改动里只有①（门控渐进更新）值得在你的设定里复现。** ②③是 1M 上下文 + 稀疏注意力的部署成本优化：你的上下文 ≤ 约 800 token，全部全注意力层的 KV 一轮约 9.8 MB；基座没有索引器。若要做共享，必须训练时就共享，推理时强行复用会掉分（Ouro：prefill 阶段复用掉超过 10 分）。详稿见 `C:\MyData\Development\AutoClaw\loop-survey-raw\03-glm-and-kv-and-sparse.md` §2。
4. **「激活范数随轮数膨胀」是文献里的已知病，解法已成族**：Rectified Looped Transformer 的插值写回（2611.16265）、ReZero 式零初始化门（2003.04887）、MoR 的 expert-choice 门控公式（2507.10524）、Loop-Count Schedules 对门值范围的实测（2611.29704）。GLM 的①与它们同族。
5. **算力对齐后的收益并不稳，取决于和谁比。** 2502.17416 在 1B 上做了双对照：12 层循环 2 次对「同参数不循环」全面胜出；对「24 层同算力」则困惑度输（7.90 对 7.40）、数学应用题赢（34.3 对 29.3）、闭卷 QA 输（9.3 对 11.2）。折算率是 r 次循环约等于 r^0.46 个独立层（2604.21106）。你的实验必须带 FLOP 对齐对照臂。
6. **你的基座有一个专属实现坑**：Qwen3.5 的 GDN 层把卷积/递归状态与全注意力 KV 都按 `layer_idx` 存进同一个 `DynamicCache`，同一层模块跑两遍会互相覆盖（【推断】，读码得出，未运行验证）。解法见 §5。
7. **最贴近你架构的公开实例是 SenseNova-Loop-9B**（商汤，2026-11-17 开源，Apache-2.0）：同样是「3 线性注意力 + 1 全注意力」，循环边界对齐完整 4 层组，中间 24 层跑 2 轮。
8. **改造路线上有三条共识**：轮间用门控写入而不是覆盖；默认不加 step / loop embedding（Huginn 原文报告它破坏外推）；K 小的时候用全量反传，不用截断反传。
9. **你的任务有一个别人没有的条件：精确的中间状态真值。** PAR（2610.27628）让第 k 轮的预测对齐前 k 步操作后的状态，Qwen2.5-0.5B 上 32 步训练外推到 512 步的全状态准确率 95.5%。这条与你的逐步 CoT 数据天然契合，可作为第二阶段方向。
10. **首轮漏了 Inkling 2 Mini**（Thinking Machines，2026-11-20 发布）：中间 12 层跑 3 轮的 26.4B MoE，循环位置对比与训练算力效率均有公开数字，另有可变轮数的研究版。补充事实与对 §5.4 的修正见 §9。

---

## 1. GLM-5.4 Loop Transformer：已披露与未披露

来源：中文 https://www.zhipuai.cn/zh/research/164 ；英文 https://z.ai/blog/glm-5.4 （均为【官方】A）

| 项 | 官方原话（中文版） | 备注 |
|---|---|---|
| 循环对象 | 「GLM-5.4对GLM-5基座中的28层做两轮循环」 | 改的是「中间层」；具体层号未披露 |
| 为何改造而非从头训 | 「权重共享虽然提高了参数效率，但在同等预训练计算量下，效果仍不如不共享权重的模型」 | 与 §3.E 的 φ=0.46 实测一致 |
| ① 门控渐进更新 | 「为每一轮设置独立的逐token门控，按比例将该轮的候选变化写回残差流」 | 动机：「直接用每轮输出覆盖隐状态，激活范数会随循环轮数过度膨胀，后续层接收到的表示也会偏离原模型熟悉的尺度与分布」。训练后：第一轮建立全局上下文、多数位置门值小；第二轮精炼、放开门控；门随 token 预测难度调节 |
| ② KV cache 全局共享 + 滑窗独立 | 「第二轮复用第一轮选出的稀疏KV，同时保留滑动窗口内由第二轮生成的KV」 | 面向 1M 上下文的部署成本 |
| ③ 复用稀疏注意力索引 | 「第二轮循环直接复用第一轮索引器生成的索引，不增加任何索引器开销」 | 「与每轮重新计算索引的效果几乎相当」 |
| 规模验证 | 1B、4B、30B 到 750B 逐级验证；30B 同参数量对照「整体训练计算量仅增加约10%」 | 图注：30B，经 200K 长文本 SFT 后，开启 thinking 评测 |
| 收益 | 「推理链越长，Loop的帮助越大。提升最大的是数学推理、长上下文和代码」；输出长度下降 10%–14% | 英文版写的是 math, scientific reasoning, and long-context，与中文版不一致，引用需注明版本 |
| 开放问题 | 「如何实现自适应计算，让不同难度的token获得不同的计算量；以及随着循环轮数和模型规模继续增加，Loop的收益会如何变化」 | 对应 §3.C 的 ACT 一族 |
| 开源 | 「模型权重计划以负责任的方式开源」 | 无日期；截至 2026-11-26 HF 无仓库、无 config |

**未披露**（按全文缺失判定）：28 层的层号区间；门控是逐 token 标量还是逐通道、激活函数、初始化；继续训练的 token 量、学习率、阶段划分；全参数还是 LoRA；MoE 路由是否每轮重算；②③的消融数字；GLM-5.4 自身的任何基准分数。

**基座事实**（【官方】）：GLM-5 的 config `num_hidden_layers=78`（技术报告写 80，冲突未解）、256 个专家、DSA 索引器 `index_topk=2048`。按 78 层 + 28 层循环，每 token 层调用 +36%，与「训练计算量 +约10%」口径不同，官方未解释（【推断】后者可能指相对全量预训练算力的增量）。

**中文二手解读**：【二手】C 知乎《GLM-5.4 与Loop Transformer：循环深度原理精读》 https://zhuanlan.zhihu.com/p/2108218154220634432 （约 5.6 万字，第 7 章有最小实现代码；作者把所有 GLM-5.4 相关内容自标为「推断」，其中「第 8 到第 30 层」无一手依据）。

---

## 2. 必读清单（按与你的设定的相关度排序）

| # | 文献 | 为什么必读 | 代码 / 权重 |
|---|---|---|---|
| 1 | [GLM-5.4 博客](https://www.zhipuai.cn/zh/research/164) | 唯一的一手机制描述 | 无 |
| 2 | [Retrofitting Recurrent Depth into a Pretrained LM](https://arxiv.org/abs/2608.11233) | **与你的设定最接近**：Qwen2.5-0.5B-Instruct，冻结基座只训 6M adapter（对照 180M 全块），一轮恒等路径；带中间步监督时「一轮做一步」 | 摘要未给 |
| 3 | [Retrofitted Recurrence](https://arxiv.org/abs/2511.07384) | 已预训练 Llama/OLMo 改成深度循环；函数保持的转换流程 + 递归数课程 | [mcleish7/retrofitting-recurrence](https://github.com/mcleish7/retrofitting-recurrence) + [HF 模型集](https://huggingface.co/collections/tomg-group-umd/retrofitting-recurrence) |
| 4 | [LoopRes](https://arxiv.org/abs/2611.31094) | 直接回应「微调成循环只比 SFT 多一点收益」；2× 算力下 Qwen3-1.7B-Base 相对 SFT 提升 29.1%（摘要称） | [NUS-HPC-AI-Lab/LoopRes](https://github.com/NUS-HPC-AI-Lab/LoopRes)（MIT） |
| 5 | [Reasoning with Latent Thoughts](https://arxiv.org/abs/2502.17416) | iso-param 与 iso-FLOP 双对照的范式，决定你的对照臂怎么设 | — |
| 6 | [Iso-depth scaling laws](https://arxiv.org/abs/2604.21106) | 「一次循环值多少个独立层」的定量答案 | — |
| 7 | [Loop-Count Schedules](https://arxiv.org/abs/2611.29704) | 每轮残差门控的门值范围与训练调度的关系 | [kvoyager/gatedloop-transformer](https://github.com/kvoyager/gatedloop-transformer) |
| 8 | [Rectified Looped Transformer](https://arxiv.org/abs/2611.16265) | 轮间写回的稳定性理论（范数有界、扰动放大上界） | — |
| 9 | [Huginn / Recurrent Depth](https://arxiv.org/abs/2502.05171) | prelude–core–coda 拓扑、输入注入、轮数采样、KV 索引设计 | [seal-rg/recurrent-pretraining](https://github.com/seal-rg/recurrent-pretraining) + [huginn-0125](https://huggingface.co/tomg-group-umd/huginn-0125) |
| 10 | [Mixture-of-Recursions](https://arxiv.org/abs/2507.10524) | expert-choice 门控公式与 GLM①同形；跨递归 KV 策略的负面结果 | [raymin0223/mixture_of_recursions](https://github.com/raymin0223/mixture_of_recursions) |
| 11 | [PAR: Progress-Aligned Recurrence](https://arxiv.org/abs/2610.27628) | 0.5B Qwen 上「第 k 轮对齐第 k 步」的监督 + 状态范数锚定，长度外推 16× | — |
| 12 | [SenseNova-Loop-9B](https://github.com/OpenSenseNova/SenseNova-Loop) | 与你同类的混合注意力循环模型，有权重 | Apache-2.0；HF `sensenova/SenseNova-Loop-9B` |

（2026-12-02 补充三项，评估见 §10：[MoLT](https://arxiv.org/abs/2611.34923)（华科 + 字节 Seed；含 Qwen3.5-0.8B-Base 的 100B token 循环化续训，按相关度应排前三）、[Looped-Qwen3.8-27B](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B)（Qwen3.5 系混合架构上的冻结基座循环改造工程，与 §5.4 逐条对应）、[LoomFormer](https://arxiv.org/abs/2611.30634)（非循环的低 FLOP 路线，仅背景）。）

---

## 3. 文献地图

### A. 源头与理论（为什么「循环 = 更深」成立）

| 文献 | 证据 | 核心 | 对我们的动作 |
|---|---|---|---|
| [Universal Transformers](https://arxiv.org/abs/1807.03819)（ICLR 2019） | A【论文】 | 跨层共享权重；步数按任务固定（LAMBADA 上 6 步最佳）或用 ACT（平均 8.2 步）；带固定的（位置, 步数）正弦坐标嵌入；Transition 是逐位置卷积或 FFN；ACT 在翻译上略伤；WMT14 En-De 28.9 对 Transformer base 28.0 BLEU（参数对齐，非算力对齐） | 引用为源头；官方实现在 tensor2tensor（TF1），只作参考 |
| [Looped Transformers as Programmable Computers](https://arxiv.org/abs/2301.13196)（ICML 2023） | C【目录】 | 把循环 Transformer 看作可编程计算机 | 理论背景 |
| [Looped Transformers are Better at Learning Learning Algorithms](https://arxiv.org/abs/2311.12424)（ICLR 2024） | A【论文】 | 0.79M 参数的循环模型匹配 12 层 9.48M；`Y_{t+1} = M(Y_t + P)`，每轮把 prompt 嵌入加回；**去掉输入注入（纯权重共享）后，训练轮数之外迅速发散** | 「每轮回注输入」的出处；代码 [Leiay/looped_transformer](https://github.com/Leiay/looped_transformer) |
| [Looped Transformers for Length Generalization](https://arxiv.org/abs/2409.15647)（ICLR 2025） | A【论文】 | 每轮把输入嵌入加到上一轮输出；步数 T(n) 已知，迭代 T 次后只对最终输出算损失；自适应步数显著改善长度泛化 | 与 ood_len 直接相关；代码 [UW-Madison-Lee-Lab/looped-tf](https://github.com/UW-Madison-Lee-Lab/looped-tf) |
| [Reasoning with Latent Thoughts](https://arxiv.org/abs/2502.17416)（ICLR 2025，Google Research） | A【论文】 | 1B 语言模型，(12⊗2) / (12⊗1) / (24⊗1)：验证困惑度 7.90 / 8.16 / 7.40；数学应用题 34.3 / 26.7 / 29.3；闭卷 QA 9.3 / 8.2 / 11.2。循环整个模型之外另测了 middle looping (4,4,1) | 对照臂的设置范式；middle looping 的依据 |
| [Recurrent Depth / Huginn](https://arxiv.org/abs/2502.05171)（目录页标 NeurIPS 2025） | A【论文】【代码】 | 3.5B、800B token，(2, 4, 2)，h=5280；`s_i = R(e, s_{i-1})`，[s; e] 过 adapter，即每轮重新注入输入；训练时轮数从 log-normal Poisson 采样（均值 32），只对最后 8 轮反传；**把步号输入核心块「cannot extrapolate」**；两次失败 run 出现 hidden state collapse，靠 embedding scale、pre-norm、learned adapter 修复；只跑一次递归来评测时，180B 到 800B 的 checkpoint 不再提升 | 拓扑、注入、轮数采样的参照；cache 索引做法的参照 |
| [Ouro](https://arxiv.org/abs/2510.25741)（ByteDance Seed 等） | A【论文】【官方项目页】 | 1.4B / 2.6B，R=4，7.7T token；最初用 8 轮出现 loss spike 与梯度震荡，降到 4 轮；每轮都经 LM head 出预测，损失为按学到的退出分布加权的各轮交叉熵加熵正则；知识容量约 2 bits/参数，与非循环相同；六项均分 T=1 为 49.9、T=4 为 72.4、T=8 为 69.9；比同参数 Transformer 需要更小的学习率 | 「轮数收益在训练轮数处见顶」的量化参照；[项目页](https://ouro-llm.github.io/) |
| [Coconut](https://arxiv.org/abs/2412.06769)（COLM 2025） | A【论文】 | 在预训练 GPT-2 上微调；不是深度循环，是把最后隐状态回填为下一位置的输入嵌入 | 外围 |
| [Pause Tokens](https://arxiv.org/abs/2310.02226)（ICLR 2024） | A【论文】 | 1B 与 130M；预训练与微调都带 pause 才有明显收益，只在微调阶段引入收益很小、GSM8k 上反而变差 | 外围：显式占位与循环的对照 |
| [Tiny Recursive Models](https://arxiv.org/abs/2510.04871) | A【论文】 | 7M 参数、2 层网络，对答案与潜状态做递归更新 | 外围（不是 Transformer 层循环） |

### B. 把已预训练模型改造成循环（与 GLM-5.4 同路线，最相关）

| 文献 | 证据 | 核心 | 对我们的动作 |
|---|---|---|---|
| [Retrofitting Recurrent Depth into a Pretrained LM](https://arxiv.org/abs/2608.11233)（2026-07，单作者预印本） | A【论文】 | Qwen2.5-0.5B-Instruct 切成 Prelude / 权重共享 Recurrent Block / Coda，带「一轮恒等路径」与后续轮的 re-entry bridge；一轮时在预注册的 ARC 测试上与原基座相当；两档预算：冻结基座只训 6M 参数的 adapter，或 180M 全块；带中间步监督时模型「一轮做一步任务」，且只在终答上退火后仍保留；adapter 与全块总体相当（83.8% 对 84.0%），到深度 11 为止领先，之后落后 | **预算与形态最接近你的工作**。先读它，再决定 adapter-only 够不够 |
| [Retrofitted Recurrence](https://arxiv.org/abs/2511.07384) | A【论文】【代码】 | 把已预训练的非循环 LM 转成深度循环；用「递归数课程」逐步增加有效深度，保持性能并降低总算力；数学上，同算力预算下优于直接后训练原模型 | 转换脚本带隐状态逐层相等的校验（README：应打印大量 `True, 0.000`），这个门禁可照搬 |
| [LoopRes](https://arxiv.org/abs/2611.31094)（2026-11-23） | A【论文】【代码】 | 「从头训循环收益有限；微调成循环便宜，但相对 SFT 也只有边际收益」。LoopRes 在 Attention Residuals 上让循环层直接注意到更早各轮的输出，给每个来源一个可训练的 loop-aware key，并限制每层只看最近 W 轮；6 个预训练 LLM、3 个模型族、9 个基准；2× 算力下 Qwen3-1.7B-Base 相对 SFT 提升 29.1%，规模到 30B；1.7B 到 8B 之间随算力增长比 SFT 更陡 | 改造路线的最新结果。repo 的 `configs/sft.yaml` 就是「预训练模型单步 SFT」对照，实验结构可照搬 |
| [LoopUS](https://arxiv.org/abs/2605.11011) | A【论文】 | 后训练框架，把预训练 LLM 重构为编码器 + 循环推理块 + 解码器；四件套：按表示动态分块、输入相关选择门控（缓解隐状态漂移）、随机深度监督、置信头早退 | 门控与分块方法可直接借鉴 |
| [TaH2](https://arxiv.org/abs/2609.35748) | A【论文】 | 后训练循环模型：准确率–算力斜率常比非循环基线陡，但**同算力下不如基线**；许多 token 不从额外迭代受益；联合后训练骨干与「迭代决策器」 | Loop 臂必须同算力对照；「难 token 才循环」正是 GLM 的开放问题 |
| [ELR: One Model to Loop Them All](https://arxiv.org/abs/2610.12582) | A【论文】 | 一轮时与同尺寸非循环模型相当（无「一轮税」）；三件套：带学习步长的门控状态更新、每个 optimizer step 内混合轮数、按轮序号与预算做条件化（零初始化） | 门控与轮数采样的实现样例 |
| [PAR: Progress-Aligned Recurrence](https://arxiv.org/abs/2610.27628) | A【论文】 | 第 k 轮的预测对齐前 k 步操作后的状态，并把递归状态重标定到首轮范数；Qwen2.5-0.5B 上至多 32 步训练，512 步（16×）全状态准确率 95.5%；去掉范数锚定后外推倍数降到 2.2× 以下 | 第二阶段的监督设计；范数锚定是 GLM①的廉价替代或补充 |
| [RELAY](https://arxiv.org/abs/2502.08482)（work in progress） | B【论文】 | 把 CoT 步与循环迭代对齐并施加中间监督 | 同上 |
| [UpLoop](https://arxiv.org/abs/2610.41720) | A【论文】 | 预训练阶段用 upcycling：浅模型逐步加深，把省下的算力用于之后重复执行共享中间块；参数、token、FLOPs 与稠密基线严格对齐；1.3B 上 22 任务均分 22.99 → 27.52 | 属于预训练调度而非改造；参考其严格 FLOPs 记账 |
| [Relaxed Recursive Transformers](https://arxiv.org/abs/2410.20672)（ICLR 2025） | A【论文】 | 把现有 LLM 转成更小的递归 Transformer，用 depth-wise LoRA 放松层绑定；LoRA 用截断 SVD 近似预训练权重来初始化，优于零初始化；stepwise 初始化最优；rank 越高恢复越好 | 「每轮独立低秩参数」的出处；注意其目标是缩小，与 GLM 的加深方向相反 |
| [Loop Dropout](https://arxiv.org/abs/2609.34218) | A【论文】 | 标准 LoRA 适配循环模型有明显的 late-loop bias：共享更新在早期轮作用有限；随机掩码 adapter 的应用并做 inverse-survival 重缩放 | 给第二轮单独 LoRA 的依据 |
| [Ouroboros](https://arxiv.org/abs/2604.02051) | A【论文】 | Qwen2.5-3B 切成 Prelude / Recurrent / Coda（36 层留 17 层）；Controller 超网络对 SVD 初始化的 LoRA 基做逐步对角调制，配门控递归与逐步 LayerNorm；仅 9.2M 可训练参数 | 「每轮差异化」的小参数方案（对照「只加门控」）；[代码](https://github.com/RightNow-AI/ouroboros) |
| [Training-Free Looped Transformers](https://arxiv.org/abs/2605.23872) | A【论文】 | 推理时包装器循环冻结 checkpoint 的连续中间层块；朴素重复通常掉点；把循环视为同一个 ODE 的阻尼子步；Qwen3-4B-Instruct 的 MMLU-Pro +2.64 pp | 零训练探测臂（§6 的 L0）的做法模板 |
| [Inner Loop Inference](https://arxiv.org/abs/2602.14759) | B【论文】 | 推理时重复施加选定层区间，多项基准上有小幅但稳定的提升 | 同上 |
| [RecurTrace](https://arxiv.org/abs/2609.03379) | A【论文】 | Loop Memory Attention 让循环层注意到自己之前各轮的状态，配 halting head；MathQA 56.9%@平均 2.0 轮 | 进阶项，第一阶段不做 |
| [MobileLLM](https://arxiv.org/abs/2402.14905)（ICML 2024） | B【论文】 | 亚十亿参数模型的架构设计 | 小模型上权重共享有效的先例；[代码](https://github.com/facebookresearch/MobileLLM) |
| [ALBERT](https://arxiv.org/abs/1909.11942)（ICLR 2020） | B【论文】 | 跨层参数共享 | 源头 |

### C. 轮间写回与稳定性（对应 GLM①）

| 文献 | 证据 | 核心 | 对我们的动作 |
|---|---|---|---|
| [Rectified Looped Transformer](https://arxiv.org/abs/2611.16265) | A【论文】 | 直接把上一轮输出当下一轮输入会导致隐状态尺度增长、扰动放大；RLT 在「当前状态」与「其预测」之间线性插值得到下一轮输入，证明范数跨轮一致有界；同训练与推理深度下 ppl 更低 | GLM①的理论近亲：`h + g·(B(h) − h)` 在 g∈[0,1] 时就是一种插值 |
| [Loopback Transformer](https://arxiv.org/abs/2611.07226) | A【论文】 | 块输出同时包含输入与新更新，给输出加权会连带重新加权历史；改为把输入留在单独路径、只读各次更新，用几何衰减加注意力分配权重 | 解释了「为什么按比例写回候选变化而不是覆盖」 |
| [Loop-Count Schedules](https://arxiv.org/abs/2611.29704)（单作者预印本） | A【论文】【代码】 | 46M–110M、2B token、每次循环带学习残差门：若训练时采样范围含 R=1（有些步只跑一遍并在单遍上算损失），门收敛到 0.1–0.5，额外各轮变成小修正；若范围从 R=2 起，门保持 0.6–0.9，每轮保持整层强度 | **直接决定门控初始化与损失读出**。训练时不要混入 K=1 的样本 |
| [Gated Recurrent Transformers](https://arxiv.org/abs/2608.15062) | A【论文】 | 固定深度的 prelude 与 coda 夹一个共享核心；逐元素更新门以隐状态、prelude 输出和每步重采样的噪声为条件 | 逐通道门的实现样例 |
| [Agreement rather than normalisation](https://arxiv.org/abs/2610.31943) | A【论文】 | Ouro 发布权重在轮边界带归一化；去掉后 Ouro-1.4B / 2.6B 在训练轮数处准确率归零，但范数只变了 2.021 倍，原因不是范数增长；该归一化在一轮时是恒等，可作实现校验 | 对「范数膨胀」叙事的一个反例，值得读 |
| [LOOM: Looping Beyond Twice](https://arxiv.org/abs/2610.01153) | A【论文】 | 循环 MoE 的两个障碍：隐状态方差随迭代增长；router 每轮选同一批专家 | 「每轮回注输入嵌入」作为稳定手段的出处 |
| [ARLoop](https://arxiv.org/abs/2611.05234) | A【论文】 | 注意力残差：每层输入由沿深度的注意力选择性聚合；循环模型不需要完整残差历史，滑窗深度注意力即可；140M/370M、R=1–5，放大到 0.6B/1.2B | LoopRes 的前身 |
| [StateLoop](https://arxiv.org/abs/2610.35544) | A【论文】 | 每 token 额外一份持久状态，由学习门控决定保留多少；优势随训练轮数增长 | 轮数 ≥3 时的备选 |
| [Parcae](https://arxiv.org/abs/2604.12946)（目录页标 LIT Workshop @ ICLR 2026） | A【论文】 | 把循环看成残差流上的非线性时变动力系统；不稳定来自注入参数谱范数过大；约束后 ppl 最多降 6.3% | 稳定性诊断工具 |
| [Loop-μP](https://arxiv.org/abs/2606.18524) | B【论文】 | 循环数增加会让最佳超参漂移；残差缩放下的超参迁移 | 扫学习率时参考 |
| [MeSH](https://arxiv.org/abs/2510.07739)（ICLR 2026） | A【论文】 | 同算力下递归模型落后于非递归；两个病因：各轮计算无分化、单一隐状态信息过载；显式记忆缓冲 + 轻量路由使各轮功能分化 | 「跨轮分工」的机制解释与对策 |
| [Mixture of LoRAs](https://arxiv.org/abs/2512.12880) | A【论文】 | 共享 FFN 内插 LoRA 专家，做 token 条件的权重调制 | 每轮差异化参数的备选 |
| [Block Recursive Transformers](https://arxiv.org/abs/2610.24998)（EMNLP Findings 2026） | A【论文】 | 把层切成连续块、每块先递归复用再进入下一块；至 1.7B | 「循环一个连续中间块而非整栈」的依据 |
| [ReZero](https://arxiv.org/abs/2003.04887) | B【论文】 | 残差分支乘可学习 α，零初始化 | 门控零初始化的出处 |
| [LayerScale](https://arxiv.org/abs/2103.17239)（CaiT） | B【论文】 | 每个残差分支乘可学习的逐通道向量 | 逐通道门的出处 |
| [Highway Networks](https://arxiv.org/abs/1505.00387) | B【论文】 | 带门的残差 | 源头 |
| [ACT](https://arxiv.org/abs/1603.08983) / [PonderNet](https://arxiv.org/abs/2107.05407) / [Mixture-of-Depths](https://arxiv.org/abs/2404.02258) | B【论文】 | 学习每个位置的计算量 | 对应 GLM 的开放问题，第一阶段不做 |

### D. KV 与状态的跨轮处理（对应 GLM②③）

| 文献 | 证据 | 核心 | 对我们的动作 |
|---|---|---|---|
| [Mixture-of-Recursions](https://arxiv.org/abs/2507.10524)（NeurIPS 2025） | A【论文】 | 四种共享策略中 Middle-Cycle（只共享中间层、保留首尾层）最有效；等训练 FLOPs 且模型更小时显著降低验证困惑度；KV 两种策略：recursion-wise caching（各轮各存）与 recursive sharing（复用第一轮），共享「degrades expert-choice but benefits token-choice routing」 | 不做纯共享；「只循环中间层」的依据。expert-choice 公式 `ℋ' = g·f(ℋ) + ℋ` 与 GLM①同形 |
| [Parallel Loop Transformer](https://arxiv.org/abs/2510.24824) | A【论文】 | Cross-Loop Parallelism 让不同 token 的不同轮在同一遍内并行；第一轮的 KV 被其余各轮共享，再用 Gated Sliding-Window Attention 结合全局与局部 | **与 GLM②同构的公开先例**（从头训练） |
| [The Surprising Effectiveness of Shared Memory in Looped Transformers](https://arxiv.org/abs/2610.02383) | A【论文】 | 从头预训练：只有第一轮写 cache，后续轮读它并保留自己的短窗；共享不掉点反而涨点；150M–1B，五轮时验证困惑度比同尺寸标准 Transformer 低 1.12–1.82，上下文显存少 76–79% | 同上。说明②必须在训练时就启用 |
| [Huginn](https://arxiv.org/abs/2502.05171) §6.2 | A【论文】【代码】 | 零样本 KV 共享：设预算 k，第 i 轮读写第 i mod k 个槽位；k=4 时 MTBench 不掉点（5.86） | 小模型上「共享可行」的证据（省显存，不是涨点） |
| Ouro Table 14（[项目页](https://ouro-llm.github.io/)同表） | A【论文】 | 各轮独立 KV 为 4× 内存：GSM8K / MATH-500 为 78.92 / 82.40；decode 只留最后一轮 78.85 / 80.40；只留第一轮 18.73 / 8.43；**prefill 阶段各轮必须有自己的 KV，强行复用掉超过 10 分** | 「共享哪一轮」与「哪个阶段」差别巨大 |
| [Architectures and KV Replay for Depth-Recurrent LMs](https://arxiv.org/abs/2611.19446)（NeurIPS 2026 LIGHT Workshop） | A【论文】 | 研究循环混合架构：多数注意力层换成 mLSTM 或 Gated DeltaNet，保留周期性注意力锚点；KV replay：只有部分轮写 KV、后续轮复用 | **与 Qwen3.5 同类的混合循环架构**，值得读全文 |
| [MixerLoop: Allocating Recurrent Compute](https://arxiv.org/abs/2608.18230) | A【论文】 | 追问「什么该循环」：只重复每个 Gated DeltaNet mixer，dense FFN 只走一次；15M 与 110M 上与不循环、整块循环对比 | 混合架构的另一种循环粒度，第二阶段可试 |
| [CART](https://arxiv.org/abs/2606.01495) | B【论文】 | K/V 由多层 prelude 只算一次，循环核做交叉注意力 | 另一种共享拓扑 |
| [LSTM-Style Looped Transformers with Shared KV Caches](https://arxiv.org/abs/2610.33360) | B【论文】 | 循环核共享单个 KV cache | 同上 |
| [YOCO](https://arxiv.org/abs/2405.05254) / [CLA](https://arxiv.org/abs/2405.12981) | B【论文】 | 跨层复用 KV（非循环） | 背景即可 |
| [DSA](https://arxiv.org/abs/2512.02556) / [NSA](https://arxiv.org/abs/2502.11089) / [MoBA](https://arxiv.org/abs/2502.13189) | 【论文】 | 稀疏注意力与索引器 | 你的基座没有索引器，略过 |
| [IndexCache](https://arxiv.org/abs/2603.12201) / [MLI](https://arxiv.org/abs/2611.03768) / [LongCat LSA](https://arxiv.org/abs/2608.01662) | 【论文】 | 跨层复用 top-k 索引的先例 | 同上 |

### E. 算力对齐与「何时有效」

| 文献 | 证据 | 核心 | 对我们的动作 |
|---|---|---|---|
| [Iso-depth scaling laws](https://arxiv.org/abs/2604.21106)（NeurIPS 2026 Spotlight） | A【论文】 | 一次循环等价于 r^φ 个独立块，φ=0.46：r=4 时 410M 循环模型与 580M 非循环模型损失相当，但训练成本相当于 1B 非循环；截断反传把 φ 降到 0.38 | ①印证 GLM「同等训练算力下不如不共享」；②K=2 时全量反传 |
| [Truncate or Not?](https://arxiv.org/abs/2610.26030) | A【论文】 | 近 600 次训练拟合统一 scaling law；同算力下「对更少的轮做完整反传」稳定优于截断反传 | 同上 |
| [SMELT](https://arxiv.org/abs/2609.01343) | A【论文】 | 严格对齐每 token FLOPs、非嵌入参数、KV cache；「中间层循环两次」；算力最优前沿省 6.8–18.0% 训练 FLOPs；Code 上优势最大；机制：第二次经过降低了 attention sink | 三项预算对齐的记账模板；与 GLM「代码提升大」一致 |
| [How to Loop Your Transformer](https://arxiv.org/abs/2610.40325) | A【论文】 | 至 1B、155B token、32 轮：固定参数预算下循环整个 Transformer 质量最强；训练 FLOPs 受限时循环中间块回报更好；加轮并非一律有益，会饱和、反转、失稳 | 「循环中间块」的取舍依据 |
| [Loop Before You Leap](https://arxiv.org/abs/2611.06206)（BabyLM 2026） | A【论文】 | 100M 词预算、每条件 3 seed：12 层 × 4 轮在匹配推理算力下比标准 48 层高 5.4 BLiMP 点 | 小预算下的正面数据点 |
| [Closing the Loop: Practical Training Recipes](https://arxiv.org/abs/2610.00673) | A【论文】 | 把 Ouro 的 7.7T token 训练预算降到 310B；同数据同步数下 1.4B LoopLM 优于参数匹配的稠密模型 | 参数对齐下的正面数据点 |
| [What Makes Recurrence Effective in LoopLMs?](https://arxiv.org/abs/2609.36636) | A【论文】 | 递归可改善训练视野之外的推理，但损害知识任务；更难的推理实例并不稳定受益更多 | 回归门要盯 iid 与知识型 split |
| [Learning to Compute Is Not Learning to Retain](https://arxiv.org/abs/2610.19768) | A【论文】 | 训练于 32 轮的模型在 64 轮只保留 22% 的正确答案；每例监督一个随机位置可保 99.8% | 推理时不要默认加大轮数 |
| [Think-at-Hard](https://arxiv.org/abs/2511.08577)（ICML 2026） | A【论文】 | latent overthinking：多数 token 第一遍已对，后续迭代有时改错；轻量 decider 只在可能出错的 token 上触发迭代 | 同上；也是 GLM「雷霆大思考」现象的一个解释 |
| [Truncated Backprop](https://arxiv.org/abs/2610.28871) / [Deeper Backprop or More Updates](https://arxiv.org/abs/2610.38422) | B【论文】 | 截断反传丢多少梯度；训练预算怎么在「反传更深」与「更多更新」之间分 | K=2 暂不需要 |
| [Length Generalization in Looped Transformers](https://arxiv.org/abs/2609.33144) | A【论文】 | MR-Loop 与 DR-Loop 两种机制；都能外推到比训练更长的推理链，但更深处都变得不可靠 | 与长度 OOD 最相关的理论工作 |
| [What Each Loop Does](https://arxiv.org/abs/2609.39892) | A【论文】 | 权重共享不等于每轮做同一件事；图游走任务上每轮前进的步数不同；一个线性层 J 就能把冻结的循环导向不同转移 | 「跨轮分工」的机制证据；[代码](https://github.com/wjjpku/howloop) |
| [Rethinking Fixed-Horizon Latent Reasoning](https://arxiv.org/abs/2611.24001) | B【论文】 | 把潜推理跑满预设长度反而可能降低表现 | 推理时轮数不是越大越好 |
| [Does Latent CoT Actually Reason?](https://arxiv.org/abs/2610.21182) | B【论文】 | 潜推理的统一分类 | 写报告时的定位语言 |

---

## 4. 代码盘点

| 排序 | 仓库 | 许可证 | 基座 / 框架 | 可复用 | 备注 |
|---|---|---|---|---|---|
| 1 | [NUS-HPC-AI-Lab/LoopRes](https://github.com/NUS-HPC-AI-Lab/LoopRes) | MIT | Qwen3 等；HF transformers 风格（先 `import loopres` 再 `AutoModelForCausalLM`）；flash-attn | `loopres/model.py`（方法与全部配置键）；`configs/loopres.yaml` 与 `configs/sft.yaml` 的对照设计；权重 `oahzxl/LoopRes-Qwen3-1.7B` | 目录页显示 ★52 |
| 2 | [mcleish7/retrofitting-recurrence](https://github.com/mcleish7/retrofitting-recurrence) | 未核实 | TinyLlama / Llama / OLMo；README 要求 transformers==4.51.0（之后版本 KV-cache 有破坏性变更） | 预训练模型到循环的转换脚本（含隐状态逐层相等校验）；递归数课程的训练脚本；HF 转换后模型集 | 作者含 Huginn 团队；目录页显示 ★73 |
| 3 | [OpenSenseNova/SenseNova-Loop](https://github.com/OpenSenseNova/SenseNova-Loop) | Apache-2.0 | 32 层混合注意力；transformers 5.18.0 + remote code | 混合注意力循环的真实实现：循环区间 [4, 28)、2 轮，32 层执行成 56 次；vLLM PR #64832、SGLang PR #47281；微调示例在 OpenSenseNova/torchtitan | 2026-11-17 发布权重；稳定手段是双流 mHC（Sinkhorn 20 次迭代）；技术报告 TBD；训练方式 README 未说明 |
| 4 | [raymin0223/mixture_of_recursions](https://github.com/raymin0223/mixture_of_recursions) | 未核实 | Llama 架构改造；torch 2.6.0 / transformers 4.52.4 | expert-choice 与 token-choice 路由器；recursion-wise KV caching；360M 预训练 checkpoint | 从头预训练代码；KV 共享是「对共享 cache 全量计算再 mask」的简化实现；★652 |
| 5 | [seal-rg/recurrent-pretraining](https://github.com/seal-rg/recurrent-pretraining) | 未核实 | Huginn 3.5B；自研 `raven_modeling_minimal.py` | `HuginnDynamicCache`：cache 以「层或递归步」为键，注释明确要求递归步索引与首尾层索引不重叠 | ★1,000 |
| 6 | [RoniLeor/recgemma](https://github.com/RoniLeor/recgemma) | Apache-2.0 | 原始版 Gemma | strict / relaxed 转换、SVD 初始化 LoRA、「cache-safe effective layer indices」 | 自标 research preview，未实现训练；只支持 gemma-2b |
| 7 | [ifm-ai/xllm-loop](https://github.com/ifm-ai/xllm-loop) | 未核实 | 2610.23036 的配套代码与 checkpoint | prelude–循环块–coda 拓扑与输入注入的从头训练实现 | 链接来自 arXiv comment，未打开核实 |
| 8 | [kvoyager/gatedloop-transformer](https://github.com/kvoyager/gatedloop-transformer)、[yancyou/Loopback](https://github.com/yancyou/Loopback)、[RightNow-AI/ouroboros](https://github.com/RightNow-AI/ouroboros)、[ccapps42/CART](https://github.com/ccapps42/CART)、[wjjpku/howloop](https://github.com/wjjpku/howloop)、thu-nics/TaH | 未核实 | 小规模 | 各自论文的最小实现 | 论文配套；TaH 的仓库地址据摘要，未核实 |
| 9 | [ByteDance/Ouro-1.4B](https://huggingface.co/ByteDance/Ouro-1.4B) / 2.6B（含 Thinking） | Apache-2.0 | 从头预训练的 LoopLM，R=4 | 现成的循环模型，可作推理行为参照 | 不是改造路线；vLLM 自 0.27.0 起移除支持，0.26.0 为最后版本 |
| 10 | [Leiay/looped_transformer](https://github.com/Leiay/looped_transformer)、[UW-Madison-Lee-Lab/looped-tf](https://github.com/UW-Madison-Lee-Lab/looped-tf)、[facebookresearch/coconut](https://github.com/facebookresearch/coconut) | 未核实 | 理论论文的最小实现 | 循环训练的最小代码 | ★74 / ★15 / ★1,752 |
| 11 | [facebookresearch/MobileLLM](https://github.com/facebookresearch/MobileLLM)、[tensor2tensor](https://github.com/tensorflow/tensor2tensor) | — | 历史 | 仅作参考 | Universal Transformer 官方实现是 TF1 |
| 目录 | [huskydoge/Awesome-Loop-Models](https://github.com/huskydoge/Awesome-Loop-Models) | MIT | 444 篇论文 + 9 篇博客，每篇带设计轴标注（loop_topology、sharing、depth_control） | §5.3「改造预训练模型」（18 篇）、§4.2「残差操作与初始化」（12 篇）、§7.2「KV cache」（18 篇）、§8.3「循环何时无效」（14 篇） | 每日更新；有[网页版浏览器](https://huskydoge.github.io/Awesome-Loop-Models/index.html) |

**未找到**：HuggingFace transformers 原生支持循环的配置项（未穷尽核实）；Karpathy 本人关于 looped transformer 的公开讨论；llama.cpp 的 `num_loops=2` 支持只有二手来源（dev.to 提到 PR #25994），未核实；Relaxed Recursive Transformers 与 Ouro 的官方 GitHub 代码仓。

---

## 5. 映射到 harp-llm

### 5.1 基座事实（本机 `Qwen3.5-0.8B-hf/config.json`）

24 层；`layer_types` 以 4 层为周期（linear, linear, linear, full）；全注意力层为 0 起算的第 3、7、11、15、19、23 层；`head_dim=256`、`num_key_value_heads=2`。每 token 每个全注意力层的 KV 为 2 × 2 × 256 × 2 字节 = 2048 字节，800 token × 6 层 ≈ 9.8 MB/轮。

### 5.2 接入点（transformers v5.22.1 的 `transformers/models/qwen3_5/modeling_qwen3_5.py`，与你 VPS 环境同版本）

- `Qwen3_5TextModel.forward`：先 `past_key_values = DynamicCache(config=self.config)`，再 `for i, decoder_layer in enumerate(self.layers[: self.config.num_hidden_layers])` 逐层调用（约 L1276–1286）。
- `Qwen3_5DecoderLayer.forward`：`h = h + Mixer(LN(h))`，然后 `h = h + MLP(LN(h))`。
- 全注意力层：`past_key_values.update(key_states, value_states, self.layer_idx)`。
- GDN 层：`cache_params.get_conv_state(self.layer_idx)`、`update_conv_state(..., self.layer_idx)`、`update_recurrent_state(..., self.layer_idx)`。

### 5.3 专属坑（【推断】，读码得出，未运行验证）

同一个层模块在一次 forward 里跑两遍时，注意力的 KV 与 GDN 的卷积/递归状态都写进同一个 `layer_idx` 槽位：第二遍覆盖第一遍，解码时第一遍读到的是上一个 token 第二遍留下的状态。你的评测走 `model.generate`（默认 `use_cache=True`），一定会踩到。

### 5.4 最小实现建议（待你审定，全部为【推断】）

1. **循环区间对齐完整 4 层组**（SenseNova 的原则）。候选 A：层 [4, 20)，16 层，层调用 24 → 40（+67%）；候选 B：层 [8, 20)，12 层（+50%）。两者首尾各留一个全注意力层。
2. **缓存**：给第二轮独立槽位。把第二轮的 `layer_idx` 映射为 `24 + i` 并让 cache 有 48 个槽位，或照 Huginn 让轮次索引与层索引不重叠。不要复制模块对象：你的 `inject_lora` 按模块名替换 `nn.Linear`，复制后两份引用容易只包到一份。
3. **写回**：`h ← h + g_r ⊙ (B(h) − h)`，`g_r` 是第 r 轮独立的逐 token 门。首选初始化是 g₁=1、g₂=0：K=1 时与原基座逐位一致，可直接当实现正确性的单元测试（2608.11233 的一轮恒等路径、2610.31943 的「一轮时是恒等」都是这个做法）。风险是 LoRA 小预算下 g₂ 可能停在 0；若先导实验里 g₂ 不动，再换成 g₁=g₂=0.5 的阻尼初始化。（2026-11-29 更新：两种初始化改为并列为先导实验的两臂，不再分先后，见 §9.4。2026-12-02：Looped-Qwen3.8 的 WorkspaceEntry 给出第三种写法——门零初始化但差值取「上一轮状态 RMS 对齐到 anchor」的全秩向量，保证第 0 步梯度非零，见 §10.2。）
4. **每轮差异化**：先只加门控（参数量可忽略）；消融再加「LoRA 的 A 共享、B 每轮独立」或轮次 embedding。Loop Dropout 指出 LoRA 在循环模型上有 late-loop bias，第二轮要有自己的适配通道。（2026-12-02：Looped-Qwen3.8 的替代做法是共享 A + 逐轮/剩余轮数双槽位增益调制，参数更省，见 §10.2。）
5. **不加 step / loop embedding**（Huginn 原文报告它破坏外推）；若要加，照 ELR 做零初始化并单独消融。
6. **训练**：K=2 全量反传；训练样本不要混入 K=1（Loop-Count Schedules）。首轮先固定 K=2，不做轮数采样，省算力。（2026-11-29 更新：L1 成立后可加一个 {2, 3} 轮数采样的低成本臂，下界不含 1，见 §9.4。）
7. **输入回注**：先不做。门控稳不住时，再考虑每轮把块输入加回去（2311.12424、LOOM）或照 PAR 把状态范数锚定到首轮。（2026-11-29 更新：降级条件细化，见 §9.4。）
8. **KV 与状态**：第二轮直接算新 KV 与新状态，不做共享，不做索引复用。
9. **只走 HF 路线**：llama.cpp fork 那条线先不动。

---

## 6. 实验矩阵草案（判据待冻结）

| 臂 | 内容 | 对照 | 成本（【推断】） |
|---|---|---|---|
| G0 工程门禁 | 零训练，K=1 与 K=2（g₂=0）两条路径的输出都应与原基座逐 token 一致；`use_cache=True` 与 `False` 对拍 | 原基座 | 一次前向 |
| L0 零训练探测 | 现有 v8 s13 适配器 + 推理时循环中间块（阻尼子步） | 同 checkpoint 单遍 | 一次评测；文献预期是持平或掉点 |
| L1 主实验 | Loop 2 轮 + 门控 + LoRA；数据 v8（md5 493ca5eb）、同步数；3 seed | v8（已有 3 seed）；FLOP 对齐臂（基线 epoch × 约 1.6） | 训练段约 1.6×；按 HANDOFF 的口径（2502 行 12ep 约 14 分钟）v8 约 15–20 分钟，Loop 臂约 25–35 分钟/seed |
| L2 消融 | 门控初始化（1/0 对 0.5/0.5）；每轮独立 LoRA；区间 A 与 B；推理轮数 1 / 2 / 3 | — | — |
| L3 监督对齐 | 第 k 轮读出对齐第 k 步之后的真值状态（PAR / RELAY） | L1 | 需要改损失与读出头 |

**判据草案**：主判据为 ood_len 的逐步读法相对 v8 的配对提升且 Fisher 双侧 p<0.05；回归门为 iid / style / cf / comp 不劣（知识与记忆型任务是循环的已知受害项）；FLOP 对齐臂必须同时报告；推理侧另报「同解码 FLOPs 下的 best-of-N」对照（TaH2 的教训）。ood_len 建议拆成「短路径不掉点」与「长路径提升」两个数同时报。

**这个实验回答的问题**：机制在你的预算下是否成立。LoopRes、Retrofitted Recurrence 的训练量级远大于 3k 行 LoRA SFT（具体 token 量摘要未给），GLM 的配方未披露；2608.11233 是唯一在 0.5B、冻结基座、adapter-only 条件下报告成功的，但它的轮数更深、带中间步监督。

---

## 7. 风险与未知

- **Loop 是否对症 ood_len 没有直接证据。** GLM 只报告了通用基准；Huginn 中「循环与 CoT 在多步任务上如何分工」的数字未核到。
- **你的主缺口是「选步」而不是「算不出」**（NEXT-STEP-2026-11-25：逐步读法贪心 0.48 对 64 采样 0.84）。循环增加的是每 token 的深度，是否会改变 top-1 的选步，文献里没有对应结论。
- **门可能学成「不循环」**：g₂ 停在 0 时模型退回单遍，需要监测。
- **2026 年的论文多为预印本**，其中若干是单作者，结论可能随版本变化。
- **GLM 未披露配方**，「复现」只能到机制层面。

---

## 8. 待证项与核验记录

| 项 | 现状 |
|---|---|
| GLM-5.4 的循环层区间、门控公式、训练配方、是否全参数 | 官方未披露；权重发布后看 config 与建模代码 |
| GLM-5 层数 80（技术报告）对 78（config） | 冲突未解 |
| Huginn 的「不给 CoT 只靠循环」数字 | 论文表格为图片，未核到 |
| 「Roberts et al. 2025」（记忆型与推理型任务的最优 token/参数比） | 未定位到原始论文；GLM-5.3 博客里没有这句话，最接近的出处是智谱 2026 年中期报告 |
| SenseNova-Loop 的训练方式、两轮之间 KV 与状态的处理 | 模型卡未写 |
| MoR、recurrent-pretraining 的许可证 | 仓库页未读到 |
| llama.cpp `num_loops=2` | 仅二手来源 |
| `modeling_qwen3_5.py` | 读的是 v5.22.1 tag；main 分支文件大小不同（88,991 对 87,748 字节），未做 diff |
| 「Training Strategies for Looped Transformers」 | 按标题在 arXiv 检索 0 命中，未收录 |
| Universal Transformer 的 transition | 原文是逐位置卷积或 FFN；常见说法「GRU」在 v3 全文 0 命中，未收录 |
| **弃用编号** | 2509.14213 经核验是一篇 COVID 人口学论文，与主题无关；「Scaling Latent Reasoning via Looped Language Models」即 Ouro，编号 2510.25741 |
| MoLT（2611.34923）的许可证 | 仓库无 LICENSE 文件（GitHub API，2026-12-02）；论文 PDF 在仓库内 |
| Looped-Qwen3.8-27B 的基准数字 | 自报、单次运行、无 seed 与显著性检验，未复现（§10.2） |

**检索过程说明**：四路并行检索。「循环理论」与「GLM 周边 + KV + 稀疏索引」两路由后台协查完成，详稿在 `C:\MyData\Development\AutoClaw\loop-survey-raw\` 下的 `01-looped-theory.md`（含 226 条标题的总表与 10 条结论）和 `03-glm-and-kv-and-sparse.md`（含官方原话逐条摘录与检索日志）。「预训练模型改循环 + 门控」「代码盘点」两路的后台任务执行失败，由我直接完成。辅助脚本与下载的源码同在该目录。

---

## 9. 2026-11-29 补充：Inkling 2 Mini 与 dlouapre《Looped transformers》评估

**起因**：你给出 HuggingFace Space [dlouapre/looped-transformers](https://huggingface.co/spaces/dlouapre/looped-transformers)，问文章与实验代码对复现是否有帮助。
**本节读了什么**：文章正文全文（MDX，内含 305 行 `loopexp.py`）与它公开的三个数据文件 `law.json` / `facts.json` / `varloop.json`；[Inkling 2 Mini 发布页](https://thinkingmachines.ai/news/inkling-2-mini/)、[Inkling 2 Mini 模型卡](https://thinkingmachines.ai/model-card/inkling-2-mini/)、[TML-d24-varloop-research 模型卡](https://huggingface.co/thinkingmachines/TML-d24-varloop-research) 三份全文。**未在本机运行 `loopexp.py`**（本机无 torch）。原始材料与复核脚本在 `C:\MyData\Development\AutoClaw\loop-survey-raw\dlouapre\`（`inspect.py` 打印结构，`check.py` 取关键数字）。

### 9.1 首轮遗漏的一手来源：Inkling 2 Mini

首轮检索（11-26）没有覆盖 11-20 发布的 Inkling 2 Mini。它是第二个公开的循环模型实例，披露程度远高于 GLM-5.4。

| 事实 | 数值 | 等级 | 对我们的动作 |
|---|---|---|---|
| 结构 | 24 层分 4 块 × 6 层，中间两块（第 7–18 层）跑 3 次，共 48 次层应用；26.4B 总参的 MoE（每层 128 个专家取 8），单轮 3.4B 激活，每多一轮约 +1.0B，三轮 5.4B | A【官方】 | 佐证「循环区间取中间段」，位置与 §5.4 第 1 条的候选 B 相近 |
| 循环位置对比 | 循环中间 12 层在 28 项评测中的 27 项优于循环最后 12 层；算力等效增益（无循环基线追平其 loss 所需的算力倍数）中间层 1.51–1.91×，末层 1.24–1.36×（训练第 2,000 步，3 次评测的最低与最高值） | A【官方】 | 「取中间层」的直接证据；测于 scaling ladder 早期 |
| 轮间连接 | 用 Attention Residuals（每层读取前面各块的输出并自行学习混合）；每轮从 prelude 输出起步，第 2、3 轮额外读上一轮的 message，经学习到的门并入；**门初始完全阻断 message，训练中逐步放开** | A【官方】 | 即 §5.4 第 7 条「输入回注」与门控写回的组合，在 26B 规模上跑通 |
| 训练算力效率 | 对比同系列未剪枝的非循环模型：非循环模型训练算力少 7.5%，但按其 scaling law 需要超过 1.5× 的**训练**算力才能追平循环版的 held-out loss | A【官方】 | §0 第 5 条「算力对齐后收益不稳」的反向数据点（外推值，非实测）；FLOP 对齐臂仍必须带 |
| 知识对推理 | 循环不增加知识容量：AA-Omniscience 与同尺寸模型持平；varloop 模型上 GraphWalks BFS、MRCR v2 随轮数提升，AA-Omniscience、SimpleQA Verified、SimpleVQA、WorldVQA 不随轮数提升 | A【官方】 | 与 §6 的回归门（iid / style / cf / comp 不劣）方向一致：知识型任务是监测项而非受益项 |
| 可变轮数研究版 | TML-d24-varloop-research（11-20，Apache 2.0）：中间 12 层训练时采样 1–5 轮（比例 1:2:6:2:1），后训练固定 3 轮 | A【官方】 | 「训练时采样轮数、推理时可选轮数」在 26B 上可行的公开实例 |
| varloop 按轮数评测（1→5 轮） | GraphWalks BFS 256K：23.5 / 56.0 / 64.3 / 64.3 / 63.8；MRCR v2 8-needle 256K–512K：27.2 / 65.2 / 89.2 / 93.4 / 92.1；BrowseComp：29.4 / 53.8 / 65.7 / 69.4 / 71.0；HLE (text only)：10.5 / 20.0 / 24.9 / 25.4 / 25.9；SimpleQA Verified：6.3 / 6.5 / 7.3 / 6.8 / 6.7 | A【官方】 | 多步与长上下文任务收益大、3 轮后趋平，知识型基本不动。模型卡提醒：3 轮主导训练，其他轮数的分数可能低估 |
| 超出训练轮数 | N-Hop Lookup 上到 10 轮（训练轮数的两倍）仍在提升；无 CoT 时间视野 16 秒（1 轮）→ 37 秒（3 轮） | A【官方】 | 「推理轮数超过训练轮数仍有效」目前唯一的大规模公开数据点 |
| CoT 压缩 | GPQA Diamond 上五种轮数都答对的题：平均推理 token 3,703（1 轮）/ 1,731（3 轮）/ 1,661（5 轮） | A【官方】 | Loop 臂若上线，按 §6 判据报告同解码 FLOPs 对照 |

### 9.2 dlouapre 文章：是什么、可信度如何

**是什么**：一篇讲解文（Astro + MDX 静态站，CC-BY 4.0，创建于 2026-11-25，作者为 HF 员工）。前半讲 Inkling 2 Mini 与 GLM-5.4，后半用从零训练的 0.6–2M 参数玩具模型做四组实验。

**对 GLM-5.4 的转述**：与官方文档说法一致（由 GLM-5 续训改造、28 层跑两轮、逐 token 逐轮门、第二轮复用第一轮的 KV 加滑动窗口并复用稀疏索引、30B 对照多约 10% 训练算力）。

**文章自有实验**：正文数字与公开数据文件逐项核对一致，见 9.3。

**三处对 Inkling 的转述与一手来源不符**：

| 文章说法 | 一手来源 | 处理 |
|---|---|---|
| 非循环模型「需要 140% 更多**推理**算力」才能达到循环版的 loss（称在长 agentic 轨迹上实测） | 发布页：非循环模型训练算力少 7.5%，但按 scaling law 需要超过 1.5× 的**训练**算力追平循环版的 held-out loss。发布页与模型卡全文均无「140%」「inference compute」「long agentic」 | 以发布页为准。文章结论段「循环的收益体现在推理侧」因此不成立 |
| GraphWalks「从 5.7 到 52.1」（1→3 轮） | 模型卡 GraphWalks BFS 256K：23.5 → 64.3 | 以模型卡为准。文章同时引用的 BrowseComp 29.4→65.7、HLE 10.5→24.9、SimpleQA 6.3→7.3 与模型卡一致；文章自己也注明「发表前请对照模型卡核对」 |
| 「48 次层应用各自保留一份 KV cache，注意力内存随轮数增长」 | 发布页与模型卡全文均无 KV cache 相关表述 | 未核实，不引用 |

### 9.3 文章自有实验：数据核对

| 实验 | 设定 | 文章数字 | 复核（数据文件） | 种子数 |
|---|---|---|---|---|
| 深度定律（`law.json`） | 单层 core 循环 1–4 次，对 1–4 个独立层；外加 prelude 与 coda；训练链长至多 48 | 3 层到 7 跳；4 层：深 14–15、循环 10–11；5 层：循环 16–19、深 15；6 层均到 48 | 一致：L=3 为 7；L=4 深 15 / 14、循环 10 / 11；L=5 循环 19 / 16、深 15 / 15；L=6 全部 48 | 2（L=3 两族是同一个模型，只训 1 次） |
| 事实记忆（`facts.json`） | 100 万条随机事实，每条 6 bit | 299k / 294k / 662k；2.17 / 2.13 / 1.97 bit 每参数 | 一致：299,153 / 293,504 / 662,217 | 1 |
| 可变轮数（`varloop.json`） | 两层 core，训练每步随机 1–6 轮，链长至多 16；测试 1–16 轮、链长至多 48 | 可达 7 / 16 / 24 / 36 / 38 跳（1 / 2 / 3 / 6 / 7 轮）；固定 4 轮训练的同构模型 18 跳，可变模型跑 4 轮时 29 跳 | 一致；第二个种子跑 4 轮时同为 29 跳，峰值约 31 | 2（固定 4 轮为 1） |
| 逐轮读出 | 每轮结束后读答案 | 第 1 轮指向 8 跳处、第 2 轮 16 跳（指针倍增） | 一致（16 / 24 / 32 跳链上的概率质量）；第二个种子无此清晰模式，文章已说明 | 2 |
| 范数与门 | plain / inject / gated 三种轮间连接 | 无门：16 轮后范数为初始的 17–27 倍；有门：范数平稳，可达 26–28 跳且不退化，但峰值低于 inject（28 对 38）；门在 4 / 8 / 16 跳链上分别于第 3 / 4 / 6 轮降到 0.1 以下 | 一致：inject 17.1× 与 19.8×、plain 27.4×；gated 1.9× 与 1.0×；第二个种子的门在第 2 / 3 / 3 轮关闭，可达止于 25 跳 | inject 2、gated 2、plain 1 |

**等级**：A【二手】（博客实验，正文与数据文件均已核对）。
**局限**：单任务、从零训练、双向注意力、无位置编码、无 KV cache、单 token 作答的玩具模型；每个配置 1–2 个种子，无显著性检验。「全关的门打不开」那一次尝试只有文字叙述、没有数据文件，且只训了 2,000 步（正式实验为 15,000 步）。

**方法学上值得记的一条**：作者指出长链上准确率「回升」是排除法伪影——链越长，剩下的候选链越少，越容易猜中。我们的 ood_len 若在长路径上回升，先核对各长度下的随机猜测基线是否恒定。

**读 `loopexp.py` 得到的代码事实**：

- gated 变体的门是 `sigmoid(Linear(2D → 1))`，PyTorch 默认初始化下初始值集中在 0.5 附近。即文章里**跑通的门是半开初始化**，全关初始化只出现在那次失败的尝试里。
- 门是逐 token 的标量，且跨轮共享（作者注明 GLM-5.4 是每轮独立的门）。
- 训练配方：批 512、AdamW lr 1e-3、余弦、300 步预热、梯度裁剪 1.0、bf16、15,000 步；链长课程从 4 线性增到 16（前 40% 步内），作者称不设课程则模型学不到东西。
- `max_solved` 定义为「到该长度为止所有长度的准确率均不低于 90%」的最大长度。

### 9.4 对 §5.4 的修正

| 条目 | 原建议 | 修正后 | 依据 |
|---|---|---|---|
| 第 3 条（门初始化） | 首选 g₁=1、g₂=0；g₂ 不动再换 0.5/0.5 | 两种初始化**并列为先导实验的两臂**，不再分先后。零初始化臂按步记录 g₂ 均值，并预注册「多少步内 g₂ 均值未超过多少即判负」，阈值由你冻结。g₁=1、g₂=0 仍作 G0 工程门禁的单元测试 | 文章：全关的门 2,000 步只开到约 0.06，循环形同虚设；其跑通的门实为半开初始化（【二手】，玩具模型）。2608.11233、2610.31943 的零初始化是在 0.5B 级模型上成功的（【论文】）。【推断】两者不矛盾：规模与预算决定门能否打开 |
| 第 6 条（轮数采样） | 首轮固定 K=2，不做采样 | 主实验 L1 仍固定 K=2。L1 成立后加一个低成本臂：训练时每步从 {2, 3} 采样（**下界不含 1**），测试 K=2 与 K=3 | 文章：同样跑 4 轮，采样训练 29 跳对固定 4 轮 18 跳（2 个种子对 1 次运行）；TML varloop 到 10 轮仍提升【官方】；2611.29704：采样范围含 1 会让门收敛到 0.1–0.5 |
| 第 7 条（输入回注） | 先不做 | 维持「先不做」。降级条件写具体：门控稳不住时，优先用「每轮把块输入加回去 + 门控写回」的组合 | 文章：plain 范数膨胀 27 倍，inject 单独用也膨胀 17–20 倍，只有 gated 平稳 |
| 新增：L3 的读出模板 | — | L3「第 k 轮读出」照搬 `trace_model`：每轮结束后过读出头，按任务长度分别记录准确率、答案概率质量、隐状态范数、门均值 | 文章逐轮读出显示每轮完成一次指针倍增，给出了「每轮买到的步数」的度量方式 |
| 新增：「选步」的诊断线索 | — | L1 的训练与评测日志里**顺手记录每个样本每轮的门均值**（几乎零额外算力）。事后检验：第 2 轮的门均值是否随任务变长而升高、是否区分答对与答错的样本。若成立，可试作贪心逐步读法的停机信号 | 文章中链越长、门关得越晚（1 个种子清晰，1 个种子粗糙）【二手】。**【推断】**：文章的门控的是整段状态，我们门控的是逐层更新，且模型是改造而来的，现象未必迁移 |

### 9.5 代码可移植清单

| 可搬的内容 | 位置 | 搬法 |
|---|---|---|
| 三种轮间连接 | `LoopNet.forward` 的循环体（约 15 行） | 轮间连接消融的参考实现。plain：`x ← core(x)`；inject：`x ← core(h + e)`（e 为 prelude 输出）；gated：`h ← h + g ⊙ (core(h + e) − h)`。我们的门按 GLM 做成每轮独立 |
| 逐轮读出 | `trace_model` | L3 的评测模板（见 9.4） |
| 触达指标 | `eval_hops` 与 `max_solved` | 与 ood_len 同构：按长度扫准确率，取「到该长度为止全部不低于阈值」的最大长度 |
| 链跟随数据生成 | `chain_batch` | 可改造成 T1 式网格任务的廉价替身，用作「动 Qwen3.5 之前」的流水线预检 |
| 训练循环 | `train_chains` | 课程与每步随机轮数的写法 |

**不可直接用**：纯 PyTorch 单文件，与 HF、LoRA、因果解码、KV cache 无关，接不进现有流水线。作者自述全部实验约 3.5 GPU 小时（A10G，约 3.50 美元）。

### 9.6 结论

讲解部分有用且基本可靠（除 9.2 的三处），实验部分的数字真实、可复算。但它回答的是「循环为什么可能有用」，不是「Loop 在 Qwen3.5 + LoRA 的预算下是否改善 ood_len」。后者仍然只能靠 §6 的 L1。

---

## 10. 2026-12-02 补充：MoLT、Looped-Qwen3.8-27B、LoomFormer

**起因**：你给出三组链接（两篇 arXiv + 各自官方仓库，一个 HF 模型 + GitHub 工程），问是否可作参考。
**本节读了什么**：MoLT 论文 PDF 全文（35 页，本地抽取为 `paper.txt`，含 §4.5 Qwen 续训节）与官方仓库；Looped-Qwen3.8-27B 的 HF 模型卡、GitHub README、`ckpt_final.json`、核心源码 `looped_qwen38.py`（关键段精读）与 `train_loop.py`（轮数调度与损失项）；LoomFormer 的 arXiv 摘要页与官方 README、GitHub API 元信息。**未运行这三个项目的任何代码**。原始材料在 `C:\MyData\Development\AutoClaw\loop-survey-raw\molt\` 与 `loop-survey-raw\loopedqwen\`。

### 10.1 MoLT（arXiv:2611.34923，HUST-VL + 字节 Seed；github.com/hustvl/MoLT）

**是什么**：把「轮与轮之间传什么」当作设计变量，给出三种跨轮接口（注意力内的跨轮记忆叫 MoLA）：

| 变体 | 跨轮接口 | 解码代价 |
|---|---|---|
| MoLT-R | 保留残差流 + 跨轮读局部 KV（表达力优先） | 固定 N 轮：N× 持久 KV |
| MoLT-KV | 每轮从 embedding 重启，读「前轮严格前缀（j<t）记忆 KV + 本轮局部 KV」，消除同位置跨轮依赖；配合 loop forcing 可单遍解码且能超过训练轮数 | MoL：1× 持久 KV |
| U-MoLT | U 形：循环编码器建记忆 + cross-only 解码器读归一化编码器输出；跳过不用的解码遍历 | 固定 2 轮 1.5×，MoL-Hybrid 1× |

**Qwen3.5-0.8B-Base 的循环化续训**（论文 §4.5、Table 8）——目前唯一的「同基座」公开数据点：

| 事实 | 数值 | 等级 | 对我们的动作 |
|---|---|---|---|
| 基座构成 | 24 层 = 18 GDN + 6 全注意力（与账本 §5.1 的读码结果一致，互为佐证） | A【论文】 | — |
| 适配方式 | 12+12 切成编码器/解码器（各 9 GDN + 3 全注意力）；编码器 3 个全注意力层作 MoLA 反馈层（读前轮 j<t 记忆 KV），9 个 GDN 层状态**逐轮重置**；解码器 cross-only、逐层独立 KV 投影；CT1/CT2 只差解码器 GDN 记忆来源（自身输入 vs 由编码器输出投影；后者因 Qwen3.5 的 len-4 因果卷积仍带 28-token 窗口） | A【论文】 | 价值在跨轮接口的分类学与「同位置跨轮依赖」的消解思路，不在配方：结构手术比 GLM 式门控大得多 |
| 训练 | 100B token 全参数 CT（AdamW peak 1e-4、全局批 1.05M token、cosine）；训练 2 轮；逐轮等权监督（loop forcing：每个反馈轮从前轮记忆 KV 并行训练，类似 teacher forcing） | A【论文】 | 与 3k 行 LoRA SFT 差约 4 个数量级，效果不可外推 |
| 效果 | 11 域平均 CE 2.496 → 2.480（CT1）/ 2.483（CT2），全部下降，1.4× token 效率；只有 CE 口径，无任务指标 | A【论文】 | 证明「这条基座循环化后 CE 收益为正」，但幅度小 |
| 推理 | MoL-Hybrid-2 与不循环基线延迟持平（996.6 vs 1000.6 ms，~113M 模型） | A【论文】 | KV/延迟账目可作 §5.4-2、-8 的参照 |
| 工程状态 | 仓库只有 BlaGPT 框架上的最小 U-MoLT（非 HF）；Qwen CT 代码、MoLT-R/KV、Triton 核都在 TODO；**无 LICENSE 文件**；161 星 | A【代码】 | 暂无代码可搬；等 Qwen CT 代码放出再评；许可进 §8 待证 |

### 10.2 Looped-Qwen3.8-27B（jasontitus/loopedqwen，MIT，177 星；HF：sliderforthewin/Looped-Qwen3.8-27B）

**是什么**：社区项目，把冻结的 Qwen3.8-27B（64 层 = 16 个「3×GatedDeltaNet + 1×全注意力」宏块，与你的 0.8B 同架构家族）中段 16 层（24..39）改成可变轮数循环（T=1/2/3/4），只训一个 62.85M（0.23%）参数的 `gated_workspace` 适配器（Stage 1A/1B SFT + Stage 2 GSPO RLVR）。

**读码所得，与 §5.4 逐条对照**（源码：`looped_qwen38.py`、`train_loop.py`、`ckpt_final.json`）：

| # | 它的做法 | 对应条目 | 结论 |
|---|---|---|---|
| 1 | pass 0 跑原样冻结层并关闭全部适配器（`_set_core_lora_active(False)`）；T=1 与原基座逐位一致是结构性保证 | G0 工程门禁 | 同思路，且比「门为零」更稳 ✓ |
| 2 | WorkspaceEntry：`x0 = anchor + tanh(g_state)·(rms_match(norm(s_{p-1}), anchor) − anchor) + g_mix·lowrank(...)`。门全零初始化、按（第几轮，剩几轮）双槽位；初始化即恒等，但差值 (ŝ−anchor) 是 5120 维全秩向量，第 0 步梯度非零；先把上一轮状态 RMS 对齐到 anchor 再混入 | §5.4-3；§9.4 | 把「函数保持的零初始化」与 dlouapre 的「门打不开」两个担忧合并解决：零初始化 + 全秩差值保证梯度路径 + RMS 对齐防失衡。可作门初始化的第三种写法 |
| 3 | CrossPassMixer：`x + dk·x + γ·lowrank(norm(m_prev))`，γ、dk 零初始化、逐轮槽位；`1+dk` 乘子形式防权重衰减把残差流压向 0 | §5.4-3 | Inkling message 门的工程化版本，细节可搬 |
| 4 | 缓存：prelude 槽 + **每轮独立的核心层槽**（GDN 用 ArraysCache、注意力用 KVCache）+ coda 槽；vLLM 插件按 base_layer_idx 做槽位映射 | §5.4-2、§5.3 坑 | 「第二轮独立槽位」在 27B + vLLM 生产环境被验证可行 ✓ |
| 5 | LoRA r16（alpha 32），目标 `routing_and_out`（注意力 q/k/v/o + GDN 路由/输出投影）；共享 A + `(1 + pass_delta + rem_delta)` 逐轮/剩余轮数双槽位增益调制；coda 另有 r16（12 层） | §5.4-4 | 「每轮差异化」的省参数变体 |
| 6 | 训练每步采样 T∈{2,3,4}（T=2 概率 0.45、上限 4）；每个采样深度都过 coda+LM head 算 CE（深监督），并施加**对 T=1 原基座的稀疏 top-k KL 锚定**（λ=0.1，窗口 256、top-128；另有 `</think>` 停止位的单侧 KL 保护）；SFT 数据仅数千条（编码 1200 + GSM8K 300 + 每潜任务 400，与你的 3k 行同量级）；适配器槽位带 t_max 钳制，超训练轮数的槽复用最后一个已训练槽 | §5.4-6、§9.4；L3 | 「{2,3} 采样、下界不含 1」的社区先例；KL 锚定是多深度一致性的现成手段；L3 的每轮读出有 27B 先例 |
| 7 | 三种 carry 都是配置项：gated_workspace / anchor_reset（每轮回注 anchor）/ residual_refine（plain）；GDN 用 checkpointed log-space WY chunk scan 重算，冻结 GDN 临时切 eval() | §5.4-7、§5.3 坑 | 与 dlouapre 三变体相同的消融空间；GDN 跨轮状态的工程解法可参考 |

**效果数字（全部自报、单次运行、无 seed 与显著性检验，C 级，未复现）**：`<think>` token 减 52–71%；精度互有涨跌——AIME'24 93.3→96.7（T=2）、MMLU-Pro 82.2→83.2（T=3）、HumanEval+ Think 81.7→82.9、MBPP+ Direct 77.5→79.6；**知识/高预算任务下降**：GPQA Diamond（80k 预算）86.9→82.3（T=3）、AIME'25 90.0→86.7（T=3）。LoopCD（Apple，arXiv:2610.02185）推理期混合再 +3.2pp/314 题。
→ 再添一条「知识型任务是循环受害项」的社区证据（与 §0-6、§6 回归门方向一致）；token 压缩是稳定收益。

**局限**：无论文、无第三方复现；27B 与 0.8B 容量差 30×，门与适配器行为不能直接迁移；MLX + vLLM 插件实现，**无 HF transformers 版**，你的 5.22.1 流水线只能搬模式不能搬代码。

### 10.3 LoomFormer（arXiv:2611.30634，北邮 + 彩云 AI；Apache-2.0）

不是循环模型：Loom attention 让每个头用「垂直注意力」（门控线性注意力压缩的 per-token 矩阵记忆流）逐 token 重组头间线路，属 HC/mHC、MUDDFormer、AttnRes 一族；LoomPythia-2.8B 在 +1.95% FLOPs 下等效 3.19× 训练算力（摘要，300B token Pythia 配方）。
**对我们的动作**：不进复现路线。两点背景价值：(a) 它系统对比了 AttnRes——即 Inkling 2 Mini 采用的 Attention Residuals，读它等于给 §9.1 补上下文；(b) 它把「低 FLOP 架构改进的算力等效增益」抬到 3.19×（LoopRes 为 2×），提示 L1 的收益预期应按 2026-11 的文献水位设定。

### 10.4 结论

- **值得精读**：MoLT 论文（跨轮接口分类 + 同基座数据点）；Looped-Qwen3.8 的 `looped_qwen38.py`（§5.4 几乎每条都有现成对应实现）。
- **不能直接用**：MoLT 代码未放全且无许可证；Looped-Qwen 无 HF 实现、数字自报；两者分别是 100B token 全参数 CT 与 27B + RLVR，与你的 3k 行 LoRA SFT 设定均有差距。
- **对 §5.4 的增量**（原条目不动，供你审定）：门初始化可加 WorkspaceEntry 式第三写法（零初始化 + 全秩差值 + RMS 对齐 + 双槽位）；每轮差异化可用「共享 A + 逐轮增益调制」替代「复制 B」；轮数采样可加「对 T=1 基座的 KL 锚定」保多深度一致性；G0 的恒等保证用「pass 0 关适配器」的结构性做法最稳。
