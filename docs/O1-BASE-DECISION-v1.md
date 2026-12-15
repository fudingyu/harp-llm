# O1 基座决策文档 v1（证据清单 + 门槛链 + spike 方案）

> 状态：**决策材料**（2026-11-15）。上游纪律（UPSTREAM-HANDOFF §183）："0.8B" 是
> 目标规模约束不是已定模型，**不得自行指定模型**——本文给出候选×六维证据+
> 实测数字，最终由负责人裁定。裁定项共 4 个（§7）。
> 输入：v1/v3 pilot 两轮终局（容量墙在步级推理）、agentworld-mini 本地实测、
> Qwen3.5-0.8B 本机实测（safetensors/tokenizer/transformers 加载）。

## 0. O1 在门槛链中的位置（v3 终局后的更新）

pilot 两轮已定论：2.78M 纯训模型连**单步推理**都算不过来（primitive 池 TF
0.67 < 0.80）。因此 O1 轮的顺序不是"直接开主检验"，而是四级闸门：

```
Gate 0  基座存在性检查（零训练，llama.cpp zero/few-shot）——本文 §4.1
Gate 1  训练路径 spike（吞吐实测 → 墙钟换算 → 训练路径裁决）——本文 §5
Gate 2  LoRA-SFT 后容量判据（diag_prim 尺，token 口径重定义）≥0.80 才开主检验
Gate 3  主检验矩阵（preregistration v1 条件定义 × O1 超参校准）
```

## 1. 硬约束（固定）

| 维 | 内容 |
|---|---|
| 硬件 | Ryzen 8845HS + 780M iGPU(UMA 24GB)，无 CUDA；Vulkan 默认；ROCm 10/gfx1103 本机有 sdk wheels |
| 推理栈 | llama.cpp（b12465 Vulkan 本机已跑通全部候选模型）；评测协议=贪心+parse/verify |
| 训练栈 | 待 spike 裁决（§5）；训练期组件（JEPA 头/D3 层对齐/D4a/D5/课程）全部推理时丢弃，合并后推理参数量=基座 |
| 上游约束 | "0.8B"目标规模；训练中允许更新主干；辅助头训练后可移除；开销须透明报告 |
| 语言能力保留（O8） | 基座选定后定 benchmark（held-out 通用文本困惑度） |

## 2. 候选清单 × 证据（六维）

### 2.1 Qwen3.5-0.8B（**推荐主选**）

| 维 | 证据（本机实测，2026-11-15） |
|---|---|
| 开放权重/获取 | ✅ **已在本机**：HF 格式 `Downloads\LLM\Qwen3.5-0.8B-hf`（safetensors 873.4M）+ GGUF 多量化（Q8_K_XL/UD-Q8/rqQ4-Q6）+ MTP 变体；Qwen 系历史上 Apache 2.0（唯一待办：model card 终确认；ModelScope 国内可达，无需 VPN） |
| 参数口径（O2） | ✅ 实测：**总 873.4M / 文本主干(非 embedding) 516.5M / tied embedding 254.3M / vision 100.6M(不用) / MTP 2.1M**。文本侧合计 752.4M |
| 隐藏态/mask 可访问 | ✅ 本机 transformers 5.22.1 实测加载 `Qwen3_5ForCausalLM` 成功，`output_hidden_states=True` 标准 API；attention mask 标准 causal |
| 可训练性 | ✅/⚠️ LoRA 训练=训练路径 spike 裁决（§5）；已知风险：混合架构缺优化 kernel（causal_conv1d/flash-linear-attention）→ reference 实现正确但慢 |
| 原始能力基线 | ✅ **本地实测**：agentworld-mini E1=62.9（本机 llama.cpp Vulkan，Q8）——三档梯度的唯一直接证据：0.8B≈62.9 / 2B≈62.4 / 4B≈87.7 |
| 生态/复现 | ✅ llama.cpp b12465 Vulkan 推理已跑通（agentworld-mini 全链路）；GGUF 生态；tokenizer 实测**数字单 token**（'12>5:7'→`1,2,>,5,:,7`）对 T2/T4 数值精确判定友好 |

**必须知悉的三个架构事实**（写进 preregistration，不是缺点但要进设计）：
1. **混合注意力**：GDN 线性注意力 :75% + 全注意力每 4 层（`layer_types` 24 层，
   `full_attention_interval=4`）。含义：①D3 层对齐目标层应选**全注意力层**（层
   语义与 pilot 的 Transformer 同构）；②JEPA 读出位置（ans 位末层）不受影响；
   ③线性层的状态递推使 backward 计算图比纯 Transformer 复杂——这是训练路径
   spike 必测项。
2. **多模态包装**：config 含 vision tower（100.6M）。训练/推理只用 text 分支
   （本机已验证 text-only 加载），vision 权重冻结不进 LoRA，不计入推理参数量。
3. **248k 词表 tied embedding**：embedding 占名义参数 29%。若上游"0.8B"按
   非 embedding 口径解释，本模型实际主干 516.5M——口径裁定见 §7-②。

### 2.2 Qwen3-0.6B / Qwen3-1.7B（备选：纯 Transformer 同构）

| 维 | 证据 |
|---|---|
| 架构 | 标准 GQA Transformer（与 pilot/v1 矩阵同构）——backward/D3/JEPA 手术语义**零迁移成本**；D3 层语义无混合歧义 |
| 参数 | 0.6B（名义）/非 embedding ≈0.45B；1.7B 超档需豁免 |
| 能力 | 上一代（2025），推理弱于 3.5 代；本地无权重需下载（ModelScope 可达） |
| 训练 | 纯 Transformer → flash-attn 类 kernel 生态成熟；无 GDN kernel 缺失问题 |
| 定位 | 若 Qwen3.5-0.8B 的混合架构在 spike 中不可训练/吞吐过差，落此 |

### 2.3 Qwen3.5-4B（升级选项：需**书面豁免**规模约束）

| 维 | 证据 |
|---|---|
| 能力 | ✅ 本地实测 E1=87.7（断崖后的台阶）；唯一已证跨过"精确状态/错误因果"阈值的档 |
| 参数 | 4B 名义——**违反上游"0.8B"约束**，需负责人书面豁免并透明报告 |
| 成本 | 训练墙钟 ~5×0.8B；GGUF Q4 3.0GB 推理已跑通；HF 权重需下载 |
| 定位 | 若 Gate 0/Gate 2 显示 0.8B 档仍过不了容量闸门，这是预置的 Plan B |

### 2.4 落选与理由

| 候选 | 理由 |
|---|---|
| MiniCPM5-2B（本地有） | agentworld-mini 实测指令遵循弱（格式说明词泄漏进输出）；reasoning_content 吃 max_tokens 的坑；E1 62.4 无优于 0.8B |
| Spark-X2.6-4B（本地有） | 同 reasoning 坑；E1 82.2 < Qwen3.5-4B；无 license/训练生态优势 |
| SmolLM2-1.7B / Llama-3.2-1B / Gemma-3-1B | 2025 代际，能力弱于 Qwen3.5 同档（SmolLM2 是 sub-1B 开放模型里 GSM8K 最强**的上一代参照**）；Llama/Gemma license 附加条款；需额外下载 |

## 3. 训练路径候选（spike 裁决对象）

| 路径 | 内容 | 预期吞吐 | 风险 |
|---|---|---|---|
| **A. torch + ROCm-Windows**（推荐先测） | HF transformers + peft LoRA，bf16，iGPU 走 ROCm（本机已有 `rocm_sdk_device_gfx1103-10.0.0` wheels）；合并 LoRA → convert_hf_to_gguf → Vulkan 推理/评测 | 估 50-150 tok/s（780M ≈4.5 TFLOPS fp16 × 15-30% MFU；fwd+bwd ≈ 4-6 GFLOP/tok） | torch ROCm-Windows wheel 可得性（TheRock 路线）未验证；GDN 参考实现慢 |
| **B. torch CPU**（保底） | 同上，device=cpu | 估 5-15 tok/s → 单条件冒烟可行，全矩阵不可行（换算见下） | 无 |
| **C. llama.cpp fork 手写 backward**（不推荐，除非 A/B 双败） | fork 内加 JEPA 损失+LoRA backward | 高（推理级 kernel） | 工程量数周（GDN/RoPE/mrope/门控全要手写反传）；v3 的 layer_seeds 手术经验可迁移但对象大 180× |

**墙钟换算公式**（spike 实测 tok/s 后代入）：
```
单条件训练墙钟 = 463 样本 × 30 epoch × seq~250 tok ÷ tok/s
             ≈ 3.5M tok ÷ tok/s
全矩阵(6 条件 × 3 种子 + C2×1.74) ≈ 18 格 ≈ 66M tok ÷ tok/s
例：tok/s=80 → 单格 ~12h，矩阵 ~9.5 天（可接受）
    tok/s=10 → 单格 ~4 天，矩阵 ~32 天（不可接受，降级到砍条件/砍种子或升级 4B 豁免重议）
```

## 4. 判据链细节

### 4.1 Gate 0：基座存在性检查（零训练，决策后 1h 内可跑）

llama.cpp Vulkan + 本地 Q8 GGUF，冻结 pilot_v2 的 iid_test+ood_comp 抽样
（每族 10 条），zero-shot 与 2-shot（chat template，含格式说明）跑
parse_answer+verify。判读：
- **成功率 >0**：步级推理存在，LoRA-SFT 有东西可放大 → 主选确认；
- **=0 但 TF/格式可教**（答案格式命中、内容错）：典型"格式会、推理不会"→
  LoRA 教学必要性成立（与 agentworld-mini 结论一致），继续 Gate 1；
- **连格式都不可教**（few-shot 后仍乱套）：tokenizer/模板适配问题，回设计桌。

### 4.2 Gate 2：容量判据的 token 口径重定义（必须进 preregistration v3）

char 级 275 词表已废——diag_prim/diag_d0 的"字符命中率"改为**答案区 token 命中
率**（同一把尺按新 tokenizer 重新刻度；0.80 阈值语义不变：单 op 监督下答案区
逐 token 准确率）。探针管线（Z1/Z2/Z3 标签、ridge、shuffled 控制）不变，只换
repr 提取位置（ans 位末层 hidden；D3 读全注意力层）。

### 4.3 数据/评测口径迁移清单（char→BPE 连锁）

| 项 | v1/v2 冻结值 | O1 处理 |
|---|---|---|
| tokenizer | char 275 | Qwen BPE 248k（数字单 token ✓）；特殊标记 `<ans>/<eos>` 用 chat template 语义映射，不入词表 |
| 切分 | pilot_v2 冻结（463/39/38/48/...） | **原样复用**（split_role/sample_id 不动，只重 tokenize） |
| 贪心上限 | 40 token | T1 答案 token 数 ≈18、T2 ≈20 → 40 够用，保留 |
| ctx | 384 | BPE 后单序列 ~180-220 token → 384 富余，训练 ctx 可降到 256 提吞吐（preregistration 记录） |
| parse/verify | 不变 | 不变（文本级，与 tokenizer 无关） |
| 探针 ans 位 | <ans> 尾字符行 | 改为答案区首 token 前一行（chat template 下=assistant 起始位） |

## 5. Spike 清单（Gate 1，半天工作量）

1. torch-ROCm wheel 可得性验证（TheRock index + gfx1103；失败→CPU 路径实测）
2. LoRA 一步训练 numerics 检查（loss 有限、grads 非零、hidden_states 形状）
3. **实测 tok/s**（batch/ctx 扫 2-3 点：b8×ctx256、b16×ctx256）→ 代入 §3 公式
4. 合并 LoRA → GGUF → Vulkan 推理 sanity（合并前后输出一致）
5. 产出：训练路径裁决 + 墙钟预算表（preregistration v3 的输入）

## 6. 推荐（供负责人裁定，非决定）

**主选 Qwen3.5-0.8B + 训练路径 A/B 双测 + Gate 0 先行**。理由压缩成三句：
本机全链路证据最厚（HF+GGUF+llama.cpp 实测+transformers 加载全通过）；
数字单 token 与名义规模精确匹配上游约束；
混合架构的风险被 spike 直接量化，且备选（Qwen3-0.6B）与升级（4B 豁免）都留了。

## 7. 负责人裁定项（4 个）

| # | 裁定项 | 选项 |
|---|---|---|
| ① | 基座模型 | Qwen3.5-0.8B（推荐）/ Qwen3-0.6B（同构保底）/ Qwen3.5-4B（豁免档） |
| ② | 参数口径（O2） | 名义 873.4M（含 vision 不用）/ **文本侧 752.4M（推荐口径）** / 非 embedding 主干 516.5M |
| ③ | 是否先跑 Gate 0（零成本，1h） | 是（推荐）/ 否 |
| ④ | spike 范围 | A+B 双测（推荐）/ 仅 A / 仅 C（不推荐） |

## 8. 来源

- 本机实测（2026-11-15）：Qwen3.5-0.8B-hf safetensors 参数统计、tokenizer 行为、
  transformers 5.22.1 加载与 hidden_states；agentworld-mini REPORT.md（E1 梯度
  0.8B 62.9 / MiniCPM5-2B 62.4 / Qwen3.5-4B 87.7 / Spark-X2.6-4B 82.2）
- [Qwen3.5-0.8B model card](https://huggingface.co/Qwen/Qwen3.5-0.8B)（混合 GDN 架构、发布口径；license 终确认处）
- [LLMThinkBench (ACL 2026 Findings)](https://aclanthology.org/2026.findings-acl.1285.pdf)（小模型量化敏感性：0.5B Q4 相对损失 ~40% → 训练/评测用 Q8/bf16）
- [SmolLM2 arXiv:2501.05465](https://arxiv.org/abs/2501.05465)（sub-1B 上一代能力参照）
- [Small Language Models in Production 2026](https://zylos.ai/research/2026-01-16-small-language-models-production)（2026 SLM 格局）

## 9. Gate 0 + mini-spike 实测结果（2026-11-15，决策材料补全）

### Gate 0 存在性检查（`harpll/o1_gate0.py`，out/o1_gate0.json）

Qwen3.5-0.8B(Q8_K_XL) llama.cpp Vulkan，冻结 pilot_v2 抽样（ood_comp/iid_test
每族 10/5），贪心 + parse/verify（pilot 同款判分）：

| 模式 | ood_comp | iid_test | 分族（ood） |
|---|---|---|---|
| 0-shot | 0.000 | 0.000 | T1 0 / T2 0 / T4 0 |
| 2-shot | **0.067** | 0.067 | **T2 0.2** / T1 0 / T4 0 |

判读（按 §4.1 规则）：**格式可教**（few-shot 后输出语法全对：T1 方向序列/T2 转移
序列/T4 整数）；**T2 有真实推理痕迹**（2/10 组合 OOD 验证通过）；T1/T4 暂零
（T1 输出像 few-shot 答案的模式复制；T4 大量输出常数'1'）。→ **LoRA 教学必要性
成立，可进 Gate 1**；T2 是最有生命的族。推理速度 0.1-0.9s/题（iGPU Q8）。

### Gate 1 mini-spike（`harpll/o1_spike_cpu.py`，CPU 路径零安装）

手写 LoRA（r=16/α=32，仅全注意力层 q/k/v/o——混合架构 18 层线性注意力层模块名
不同，天然不匹配；**教训：注入前必须全冻结，否则未匹配层 94% 参数保持可训练
=退化成全量微调**）+ pilot 数据 batch（bs4/T158/答案区 CE）：

- 数值 sanity ✅：loss 单调降 7.56→5.80→4.63，梯度流正常
- **CPU 吞吐实测 53 tok/s → 单条件 ~18h、矩阵 18 格 ~13.7 天**（边界可行；
  路径 A ROCm iGPU 预期 2-4× → ~4-7 天，待 pip wheel 验证）
- 推论：LoRA（冻结主干）比全量微调 CPU 快 ~3×（免 700M 参数梯度+优化器）；
  上游"允许更新主干"与"LoRA 合并后参数量不变"兼容，LoRA 为默认训练形态

**对 §7 裁定项的影响**：①③④ 的证据已补齐——推荐维持不变（Qwen3.5-0.8B），
Gate 0/spike 已跑完；唯一剩余待批项 = **路径 A 的 pip 安装（torch-ROCm wheel）**
与 ②参数口径。负责人点头即可进 Gate 2（真实 LoRA-SFT + 容量判据）。

## 10. Gate 2 判定与协议修正（2026-11-16，先于 v3 结果冻结）

### 实测（CPU LoRA-SFT，`harpll/o1_gate2.py`）

| 轮 | 配置 | prim token TF | 判定 |
|---|---|---|---|
| 基线 | LoRA 随机初始化 | 0.1026 | 尺子有效 |
| **v1** | 3ep，96 模块/6.39M（GDN 0 注入=75% 层冻结） | 0.653→0.715→0.7314 | <0.80 |
| **v2** | 6ep，132 模块/9.34M（全投影面） | 0.657→0.726→0.734→0.737→0.739→**0.7522** | <0.80，平台确认（ep4-6 边际 +0.3/+0.2/+1.3pp） |

### 分解发现：判负含协议伪影

逐族逐位分解（v2 ep6）：**T1 答案区位置 2 = 0.00（636 样本全错）**、T2 位置 5 = 0.21
——机制性信号：SFT 纯全答案（无课程）从未教"短答案后 EOS"，prim 探针却要求它。
按内容位重算：**T2 0.95 ✓ / T4 0.87 ✓ / T1 0.72 ✗**。全答案 TF 对照：
train T1 0.784 / T2 0.963 / T4 0.873；**ood_comp T2 0.946（OOD 几乎无衰减，
生成 2/12 非零=O1 尺度首个真实生成成功）/ T1 0.569 / T4 0.534**。

结论：原始判据 0.7522 混合了 (a) EOS 时机协议伪影 (b) 真实内容能力；
T2 已实质跨过工作阈值，T1 内容位是独立真缺口。

### 修正协议（v3，本节冻结后才跑）

- SFT 混入 **D1 课程**（0.7/0.4/0.0 三段，= v3 预注册标准配方，非为过门临时发明），
  prim 探针回分布内；判据口径不变（prim 池 token TF ≥0.80）。
- 分支：**≥0.80** → 0.8B+课程成立 → preregistration v3（分族报告 T1 内容位）；
  **<0.80** → 0.8B 判负铁实 → 议 4B 豁免（上游约束变更，负责人裁定）。
- 无论结果，分族数字进报告（T1 内容位 0.72 是独立于 EOS 伪影的真缺口）。
- 训练栈决策（Vulkan 自研 GDN backward ~数周 / Qwen3-0.6B 降级 ~1-2 周 /
  ROCm pip）维持"判据过了才建"。

### v3 结果与终局判定（2026-11-16）

v3（课程版 6ep）：0.857→0.873（峰，70% prim 相位）→0.826→0.805→0.736→0.759
（退火回全答案）。**探针分数跟踪课程相位而非容量**——prim 行主导时过线
（0.86-0.87），退火回部署分布后衰减回 0.74-0.76（与 v2 平台重合）。
ep1-2 同时证明 EOS 时机**可学**（课程教得会），退火后**被遗忘**。

**判据字面裁决失效**：prim 池 TF 测的是"训练分布与探针的匹配度"，不是容量。
三轮不变量（裁决依据）：

| 量 | 数值 | 判读 |
|---|---|---|
| T2 内容位 / ood 全答案 TF / 生成 | 0.95 / **0.946** / 2/12 非零 | **决定性过线**——0.8B+LoRA 在 T2 上已具工作能力 |
| T4 内容位 / ood 全答案 TF | 0.87 / 0.534 | 边缘（内容过、OOD 断） |
| T1 内容位 / ood 全答案 TF / 生成 | 0.72 / 0.569 / 0 | **稳定容量边界**（三轮一致，课程不治） |

**终局判定：0.8B 档"全族通过"判负（T1/T4）；T2 单族决定性通过。**
负责人决策菜单：
- A. **4B 全族豁免**（训练成本 ~5×，训练栈问题同样存在）
- B. **0.8B×{T2} + 4B×{T1,T4}** 混合矩阵（T2 在 0.8B 已有分辨力，主检验可用
  小规模快跑；T1/T4 上 4B）——上游约束双重变更（规模×任务族）
- C. **0.8B 全族 + T1 作短板族如实报告**（预注册把 T1 列为预期负对照）
- D. 0.8B 内最后挣扎：LoRA rank↑/全参微调探针（7-14h/次，T1 0.72→0.80 期望低）
