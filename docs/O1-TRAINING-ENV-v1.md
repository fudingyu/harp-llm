# O1 训练环境问题说明书 v1（先搞清问题，再选环境）

> 2026-11-16。应负责人要求：先不急着开算，把「要算什么、要多少算力、
> 环境选项各是什么」写清楚。本文只陈述事实与账本，末尾给决策菜单。

## 1. 要算的问题是什么（冻结，不随环境变）

**科学问题**：固定推理参数量（0.8B，LoRA 合并后不变）下，在 SFT 之外加
「跨视角/跨层级 JEPA 辅助损失」（B1/B2/B3），能否提升组合泛化（ood_comp
生成成功率）？对照 = 纯 SFT（B0）与错配负对照（C1）与算力对齐对照（C2）。

**冻结的实验规格**（PREREGISTRATION-v3）：
- 基座 Qwen3.5-0.8B text tower（752.4M），LoRA r16/α32 全投影面（9.34M 可训练）
- 6 条件 × 3 种子 = 18 个训练格；B0/B1/B2/B3/C1 各 6 epoch，C2 11 epoch
- 数据：pilot_v2 冻结切分，463 条 train，平均 132 BPE token/条，bs 8
- 主指标：ood_comp 生成成功率（贪心 ≤40 tok），4 组配对 t 检验 + Holm

**已到手的部分结果**（CPU 跑完的第一格）：B0@seed1 完整可用，
ood_comp 0.104（T2 0.333 / T1 0.00 / T4 0.05）——止损条款未触发，
说明 0.8B+SFT 有可分辨的生成能力，主检验有意义。

## 2. 计算量账本（每格 = 一次条件×种子训练）

| 条件 | epoch | 步数 | 计算量 |
|---|---|---|---|
| B0 | 6 | 348 | 1.66 PFLOP |
| B1 | 6 | 348 | 2.22 PFLOP |
| B2 | 6 | 348 | 3.32 PFLOP |
| B3 | 6 | 348 | 3.32 PFLOP |
| C1 | 6 | 348 | 2.22 PFLOP |
| C2 | 11 | 638 | 6.09 PFLOP |

- 单 seed 合计 **18.8 PFLOP**；全矩阵（×3）**56.5 PFLOP**
- （fwd+bwd ≈ 6×N×tok；JEPA 条件额外 no-grad 前向：B1/C1 +1 次、B2/B3 +3 次/步）
- 显存需求（bf16 LoRA 冻结主干）：**约 3.1 GiB**（权重 1.4 + 激活 1.5 + LoRA 态 0.14）
  ——fp32 CPU 态约 6 GiB（当前 CPU 跑 B0 实测峰值 2.5 GB 进程内存，成立）

## 3. 本机硬件实测（2026-11-16 实测数据）

| 项 | 实测 |
|---|---|
| CPU | Ryzen 8845HS 8 核，torch 2.14 fp32：**251 GFLOPS**（19s/step 实测） |
| 780M iGPU (Vulkan/llama.cpp) | 解码 31.5 tok/s、prefill 139 tok/s（Q8 0.8B）——推理锚点 |
| 780M iGPU (ROCm/llama.cpp b11503) | 解码 18.7 tok/s、prefill 29 tok/s——**比 Vulkan 慢 40%** |
| 显存上限 | Vulkan 报 12.1 GB / ROCm 报 9.4 GB（UMA 共享，受 92% 占用的 24GB RAM 挤压） |
| ROCm SDK 资产 | gfx1103 device zip (0.06GB) + libraries zip (0.12GB) 已在 Downloads；llama-b11503-rocm 已解压可用 |
| PyPI 官方 | 无任何 rocm tag 的 torch；torch-directml 已从 PyPI 消失 |

> **2026-11-21 新增训练吞吐锚点**（gdn-backward-spike 实测，Qwen3.5-0.8B LoRA bf16）：
> 本机 780M Vulkan **282 tok/s**（c=256，~908 ms/步）；VPS 4090 HF+FLA ≈ **8900 tok/s**；
> CPU torch ≈ 53 tok/s。上表 31.5/18.7 tok/s 是**推理解码**口径，别与训练吞吐混用。

## 4. 环境选项 × 实测可行性

### 选项 A：本机 ROCm torch wheel（TheRock 社区构建）
- **已验证**：`https://rocm.nightlies.amd.com/v2/gfx110X-all/` 有
  `torch-2.9.1+rocm7.13.0a20260424-cp313-win_amd64.whl`（640MB），
  dry-run 解析成功，Python 3.13 匹配，磁盘 129GB 空闲足够
- 装 法：独立 venv（不动系统 torch 2.14），`pip install torch==2.9.1+rocm... --no-deps`
  + 现有 gfx1103 SDK zip 解压进 venv
- 预期速度：780M fp16 峰值 ~8.9 TFLOPS，MFU 15-25% → **seed1 2.4-3.9h，全矩阵 7-12h**
- 风险：TheRock 是预览构建；GDN 算子在 gfx1103 上可能有未实现 kernel
  （transformers 的 GDN 走 reference 实现=纯 torch 算子，风险较低）
- **必须先做 30 分钟 spike**：装好后跑 20 步 LoRA backward 验证 + 测实测 tok/s

### 选项 B：llama.cpp finetune（你已放的 llama-prism b10754）
- 实测：`llama-finetune.exe` 存在，但 (a) 对 Qwen3.5 混合架构直接
  `GGML_ASSERT` 崩溃（GDN 层不兼容训练图）；(b) 只支持纯 CE 全参微调，
  **没有 JEPA/辅助损失接口**，也没有 LoRA 训练
- 结论：除非把 JEPA 焊进 fork（≈v3 GDN 手术再翻倍的工程量），否则不可用
- ROCm llama.cpp 仅适合作**推理/评测**栈，且实测比 Vulkan 慢 40%
- **2026-11-21 状态更新：选项 B 的两大障碍均已被 gdn-backward-spike 项目清除**——
  fork 已补齐 GDN/SSM_CONV_BACK 全部训练 backward + LoRA 训练 API
  （`llama_adapter_lora_create_training`），本机 780M 实测 0.8B LoRA
  **282 tok/s**（c=256，async+l-tile+缓存默认栈），md5 闸门通过，HARP 真实
  数据训练冒烟通过。**"GDN 层不兼容训练图"不再成立**；仍缺的是 JEPA/辅助
  损失接口（若重启 JEPA 线需另行焊接），纯 NTP/CoT-SFT 训练已可直接在本机
  Vulkan 上跑。

### 选项 C：免费云 GPU
- 实测网络：Colab **不可达**（000）；Kaggle 可达（200）；ModelScope 可达
- Kaggle：免费 30h/周 P100/T4×2，单格 16GB 显存够 0.8B LoRA bf16，
  **全矩阵 <1h GPU 时间**——但需要你注册/上传数据/手动跑 notebook
- ModelScope：国内可达，有免费 GPU 实例（需实名+排队）
- 共同点：数据（1.8GB 模型 + 2MB 数据集）要上传；结果要回传；
  环境是标准 CUDA torch——**无任何架构风险，预注册零改动**

### 选项 D：继续 CPU（当前栈）
- 实测 19s/step → seed1 剩余 5 格 ~18h，全矩阵 ~63h（2.6 天纯计算）
- 优点：零新风险，已跑通 1/18；缺点：最慢，且 24GB RAM 已 92% 占用，
  训练时基本不能干别的

## 5. 组合建议（决策菜单）

| 方案 | 内容 | 总墙钟 | 新风险 |
|---|---|---|---|
| **A+C 混合（推荐）** | 先花 30min 做 A 的 ROCm spike；spike 过 → 本机跑全矩阵（7-12h，无人值守）；spike 败 → 数据打包上 Kaggle | ≤12h | A 低（可回落 C） |
| 仅 A | 本机 ROCm，spike 过才开 | 7-12h | 中（TheRock 预览构建） |
| 仅 C | 全部上 Kaggle/ModelScope | <1h GPU + 人工操作 1-2h | 低（标准 CUDA） |
| 仅 D | CPU 继续 | ~63h | 零 |

**我的推荐：A+C 混合**——理由：①A 的 wheel 已验证存在、下载源可达、
磁盘够；②即使 A 失败，C 的数据包与 A 共享同一套导出脚本，不浪费；
③B 已实测判负（架构崩溃+无 JEPA 接口），正式排除。

## 6. 无论选哪条，下一步共同动作

1. 写 `harpll/export_train_pack.py`：把 pilot_v2 数据 + 冻结超参 +
   o1_matrix 六条件定义打包成一个自包含训练包（CPU/ROCm/云三栈通用）
2. seed1 的 B0 已有结果保留（eval.json + lora.pt 已落盘），其余 17 格
   按选定环境补跑；断点续跑逻辑 o1_matrix.py 已内置（eval.json 存在即跳过）
3. 预注册不变：训练栈变更属于「环境」不属于「实验设计」，在变更记录
   留痕即可，统计口径零改动
