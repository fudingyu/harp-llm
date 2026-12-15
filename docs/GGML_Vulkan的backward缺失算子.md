查完了本地 fork 的源码，给你一个有代码依据的回答。

## 你说得对：ggml 里确实有 kernel，但有三个关键缺口

我查的是本机那个 fork（`QoderTest/lsa_stage2_gpu/llama.cpp`，ggml 是完整源码树）。事实如下：

**1. 优化器 kernel 有** ✅
`ggml_opt_step_adamw` / `sgd` 都在（ggml.h:2901），而且 **Vulkan 后端实现了 F32 版本**（ggml-vulkan.cpp:9404 → `pipeline_opt_step_adamw_f32`）。

**2. 反向传播框架有** ✅
`ggml_build_backward_expand`（ggml.c:7507）+ `ggml_compute_backward`，llama.cpp 的 `llama-finetune` 示例（examples/training/）就是用 `ggml_opt` 跑通 LLaMA-1B finetune 的。

**3. 但 Qwen3.5 的 GDN 层没有 backward 规则** ❌ ——这是要害

`ggml_compute_backward` 的 switch 里有完整 backward 规则的算子只有这些：

```
DUP/ADD/ADD1/ACC/SUB/MUL/DIV/SQR/SQRT/LOG/SIN/COS/SUM/SUM_ROWS/MEAN/
REPEAT/REPEAT_BACK/RMS_NORM/MUL_MAT/SCALE/SET/CPY/CONT/RESHAPE/VIEW/
PERMUTE/TRANSPOSE/GET_ROWS/DIAG_MASK_*/SOFT_MAX/ROPE/IM2COL/POOL_2D/
WIN_*/UNARY/CROSS_ENTROPY_LOSS/GLU
```

**没有**：`SSM_CONV`、`SSM_SCAN`（GDN 的核心算子）、`RWKV_WKV6/7`、`GATED_LINEAR_ATTN`、`FLASH_ATTN_EXT`（这个是官方自己声明的："Flash attention is disabled during training because FLASH_ATTN_EXT has no backward pass"，README 原文）。

Qwen3.5-0.8B 是 **75% GDN 层（18/24 层）+ 每 4 层一个全注意力层**。也就是说：前向在 Vulkan 上全通（`ssm_scan_f32` pipeline 都在），但一旦 build_backward 走到第一个 GDN 层，直接 `GGML_ABORT("unsupported ggml op for backward pass")`——进程崩溃，不是变慢。

## 所以“用 ggml 的 kernel”实际意味着什么

要跑通 Qwen3.5 训练，得自己补的 kernel 至少是：

| 缺口 | 工作量 |
|---|---|
| `SSM_SCAN` backward（GDN 的 chunked 状态递推反传） | 核心难点，数值上是最复杂的部分 |
| `SSM_CONV` backward | 较小 |
| `FLASH_ATTN_EXT` backward（或改用有 backward 的旧式 attention 路径） | 中等 |
| `ggml_opt` 图构建里把 Qwen3.5 的 MTP/vision 旁路摘干净 | 中等 |

这正是 O1-BASE-DECISION §3 里“路径 C：llama.cpp fork 手写 backward，工程量数周”的来源——**不是 ggml 没有 kernel，而是 ggml 的 kernel 覆盖的是“推理全家桶 + 经典 Transformer 的训练”，而 Qwen3.5 这种 GDN 混合架构的训练 kernel 上游还没写**。ggml 上游也一样：finetune 示例目前只敢对纯 Transformer 架构（LLaMA/Stories）说“technically functional”。

## 顺带一个更省的中间路线（可议）

你本地这套 fork 其实提供了一个折中选项：**用 ggml 的 CPU backward + Vulkan AdamW step**？也不行——backward 图里 SSM_SCAN 的 CPU 实现同样只有 forward（ggml-cpu.c:2058 只有 forward 分发），所以 CPU 也会 ABORT。也就是说当前任何 ggml 后端都无法对 Qwen3.5 求 grad，除非补 kernel。

**结论**：CPU torch 不是因为“ggml 没 kernel”这种笼统原因，而是精确地因为“Qwen3.5 的 GDN 算子没有 backward 实现，torch 的 autograd 天然免写”。如果你觉得这条路线值得，下一步可以把“补 SSM_SCAN backward + FLASH_ATTN backward 的 fork 训练路径”立一个 spike 项来实测——工程量大约 1–2 周（比 v3 那次 layer_seeds 手术大，因为要在 shader 层面写反传），换来的是训练吞吐从 53 tok/s 提到 iGPU 的水准。是否立项由你定；矩阵主线不等它，继续在 CPU 上跑 seed2/3。




查完了，有实质性发现。结论先行：**有一个第三方 fork 已经把 Qwen3.5 需要的全部缺失 backward 算子补齐了（CPU+CUDA+Metal），而且正在推动进上游 llama.cpp；但 Vulkan 的 GDN backward kernel 全世界还没有人写**。

## 1. 上游官方（ggml-org/llama.cpp）现状

**主干已合并的**（#10544、#28520）：
- `ggml_opt` 训练框架 + AdamW/SGD step（Vulkan 有 F32 实现）
- `llama-finetune` 示例（但官方 README 明说只验证过纯 Transformer：Stories-260K / LLaMA-3.2-1B；**FLASH_ATTN_EXT 无 backward，训练时被禁用**）

**正在进行的**（这个很有意思）：

| PR/Issue | 内容 | 状态 |
|---|---|---|
| **#31258** | **CPU LoRA fine-tuning for dense and hybrid models**——一次性补齐 `GATED_DELTA_NET`、`SSM_CONV`、`CONCAT`、`L2_NORM`、`SIGMOID`、`GELU/GEGLU/REGLU/TANH` 的 **CPU backward**，外加 `llama-finetune-lora` 示例 | Open，作者 gianni-cor，2026-10-27 建 |
| #32126/32136/32151/32255 | 上述大 PR 按维护者要求**拆分的小 PR**（sigmoid/tanh/concat/GELU 系 backward） | Open，2026-11-12/14 更新 |
| #30085 | Feature request：hybrid GDN backward（正是 Qwen3.5 需要的那批算子） | Open |
| #28520 | 训练时 KV 投影梯度旁路修复 | 已合并 |

**关键细节**：#31258 的作者明确说 **已用 Qwen3.5-0.8B 测过**（"Tested on AMD EPYC 9654 … with Qwen3-0.6B, gemma3-1b & Qwen3.5-0.8B, rank 8, alpha 16"）。也就是说，**CPU 上的 Qwen3.5 LoRA 训练链路已经有人打通了**，就等维护者 JohannesGaessler 分批 review。他在 11-06 回复"拆成小 PR"，作者 11-12 已拆出第一批。合并时间表未知，但代码是公开可取的。

## 2. CambrianTech/llama.cpp fork（#30085 的提交方）——补得最全

这个 fork（2026-11-14 还在 push）把缺失算子补成了三后端：

| 算子 backward | CPU | CUDA | Metal | Vulkan |
|---|---|---|---|---|
| GATED_DELTA_NET_BACK（GDN 核心） | ✅ 0cfab022 | ✅ 38d12a61 + checkpointed 版（head 128） | ✅ 24d2d6e0（272 行 .metal） | ❌ |
| SSM_CONV / CONCAT / L2_NORM backward | ✅ 696ee2db | — | — | ❌ |
| SIGMOID backward | ✅ bdd5d887 | — | — | ❌ |
| out_prod 量化权重 backward（输出头） | — | ✅ | — | ❌ |

我核对了它的 Vulkan 目录（`ggml-vulkan/vulkan-shaders/`，169 个 shader）：`gated_delta_net.comp`、`ssm_scan.comp`、`ssm_conv.comp`、`flash_attn*.comp` 都只有**前向**，`GATED_DELTA_NET_BACK` 在 ggml-vulkan.cpp 里 0 次出现。**没有任何分支、任何第三方在 Vulkan 上写过这批 backward**（300 个分支全扫过，Vulkan 分支都是推理优化向：coopmat/async/mmq 之类）。

他们还自称：Qwen3.5-0.8B 上全窗口梯度对拍 cosine 0.998（CPU 参考实现 vs GPU kernel），以及一个生产化的 server-train 端点体系。质量看起来是认真的（还带 test-backend-ops 梯度测试、CONCAT 非连续梯度的正确性修复）。

## 3. 对我们 O1 线的直接含义

**好消息**：CPU torch 并不是唯一的零-自研路径了。三条新选项浮出：

- **A′（新，最省事）**：直接 clone/借取 CambrianTech fork 或 gianni-cor 的 #31258 分支，用 `llama-finetune-lora` 在 CPU 上训 Qwen3.5——**免去 torch/transformers 栈，评测直接 llama.cpp 闭环**，且 LoRA 可以直接存成 llama.cpp 的 adapter 格式，训完即用 Vulkan 推理评测。吞吐大概率和我们现在 torch CPU 同档（都是 CPU），但管线更短。
- **A″（中期）**：上游 #31258 一旦合并，这条路变成“官方原生支持”，跟着 update 就行。值得关注它的 review 进度。
- **Vulkan 训练**：仍然不存在——要想 iGPU 上训练，GDN backward 的 Vulkan shader 还是得自己写（现在有了 CPU 参考实现和 CUDA/Metal 双范本，难度比盲写低不少，但仍是周级工作）。

**我的建议**：主检验矩阵继续在 torch CPU 上跑完（已在途，别中途换栈）；seed 系列结束后，如果你想降复杂度或提速，值得立一个小 spike——把 CambrianTech fork 编译出来，用它的 `llama-finetune-lora` 对同一份 pilot_v2 数据复训一个 B0，对拍 torch 版的 eval.json。两条独立栈在同一个 SFT 配方上出同一结果，还能反过来加固主检验的可信度。

顺带一提：调查过程中 GitHub API 偶发限流/超时，不影响结论；所有关键 commit 号都已核对（0cfab022/38d12a61/24d2d6e0/696ee2db/bdd5d887）。




这是 issue #6758「ggml: add GPU support for Mamba models」——和我上一轮的调查正好接上，它讲的是**前向**侧的 SSM kernel 历史，而且时间线能对上。梳理一下：

## 这个 issue 讲了什么（时间线）

| 时间 | 事件 |
|---|---|
| 2024-04 | compilade 在 #5328 引入 Mamba **CPU-only** 支持；slaren 开此 issue 追踪缺口：`SSM_CONV`/`SSM_SCAN` 两个算子缺 GPU kernel |
| 2024-06 | jploski 第一版 CUDA naive 实现（有正确性问题，compilade 帮忙调） |
| 2024-06 | compilade 的巧思：`SSM_CONV` 可以用 `concat + im2col + mul_mat` 组合出来（不用专门 kernel），但性能 ~80% |
| 2024-08 | jploski 重来（falcon_mamba_cuda 分支）；piDack 在 A100 上优化 10×，开 PR #9186（未合并） |
| 2024-12 | 新人 david68cu 认领后又没下文 |
| 2024-12~2025-01 | **Vulkan 用户开始报崩溃**：Falcon-Mamba-7B 在 AMD iGPU 上 `GGML_ASSERT(... supports_incontiguous ...)` 失败——正是我们之前在 v3 里踩过的那类 Vulkan SSM 坑 |
| 2025-07 | **PR #7531（Jamba 混合架构 CUDA 支持）合并**——SSM_SCAN/SSM_CONV 的 CUDA 前向 kernel 由此进入主干 |
| 2026-04 | Jayluci4 提出性能改进（并行前缀扫描替代串行 scan）；JohannesGaessler 回复“不熟这个算子，得先研究” |
| 2026-07 | **PR #22675 合并**：Mamba-2 SSD chunked matmul 加速 CUDA prefill（+11-18% PP on hybrid Nemotron） |

## 和我们调查的接合点

1. **前向侧早已闭环**：CUDA 2025-07 合并、Vulkan 的 `ssm_scan.comp`/`ssm_conv.comp` 前向 shader 也在（我们本地 fork 里就有，Qwen3.5 推理才能在 780M 上跑通）。

2. **训练/backward 侧依然空白**：这个 issue 39 条评论里，**没有一条讨论 backward**——全是前向 kernel、性能和 Vulkan 崩溃。也就是说官方社区对 SSM 的关注点在“推理跑得快”，backward 至今没有进入这个 issue 的视野。backward 的推进全在我们上一轮查到的地方：CambrianTech fork（CPU/CUDA/Metal 的 `GATED_DELTA_NET_BACK`）和 gianni-cor 的 #31258（CPU backward 大 PR）。

3. **一个值得注意的表态**：2026-04 JohannesGaessler（ggml 训练代码原作者）在这条 issue 里说“我不熟悉 SSM_SCAN 实现的运算，需要先研究才能评论”——连核心维护者都对 SSM 算子不熟，侧面解释了为什么 backward 这块一直没人做：**门槛在“懂 Mamba/GDN 递推”的人同时要“懂 ggml 后端开发”，交集很小**。

4. **性能路线图参考**：#22675 的 SSD chunked matmul 思路（把 O(T·N) 串行扫描变成 chunk 并行 matmul）如果哪天我们要写 Vulkan backward，可以同时借 CambrianTech 的 CUDA backward 逻辑 + 这个 chunked 思路——GDN 的 delta rule 反传里也有同样的“时间递推可并行化”结构。

## 对我们的结论不变，但更立体了

- 这个 issue 佐证了上一轮判断：**SSM 系算子的 GPU 生态在 llama.cpp 里是“前向成熟、backward 无人区”**。
- 我们 O1 线当前的 CPU-torch 训练 + Vulkan 推理分工仍是当前约束下的合理解。
- 如果未来立项“Vulkan 训练栈”，材料比想象中齐：CambrianTech 的三份 backward 参考实现（CPU/CUDA/Metal）+ #22675 的 chunked 加速范式 + 这个 issue 里 compilade 的“用组合算子绕过专门 kernel”的思路（`SSM_CONV` 用 `im2col+mul_mat` 拼出来——backward 甚至可以完全不写新 kernel，直接用现有组合算子的 backward 链）。这可能是把“数周工程”压到“数天”的关键绕法。