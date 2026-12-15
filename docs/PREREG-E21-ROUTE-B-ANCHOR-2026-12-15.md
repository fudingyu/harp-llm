# 预注册: E21 (路线 B) 2D+D4 逐步自回归四邻距离锚点 + Margin (2026-12-15)

> 依据: Hydrogen E20 裁定 §6 路线 B 规格(启动条件“(a) E20 仍无效”已满足)。
> 与前序单变量关系: 与 **E18-ce-margin** 及 **E20** 同底座、同数据 (`data/mix_M50_d4_g2d`)、同视角 (`nl_grid2d`)、同 LoRA/优化器/seed;唯一核心差异 = 将四邻距离监督从“E20 并行隐层回归头”改为“每步先自回归写出四邻距离锚点,再输出动作”的显式值工作记忆。

## 1. 基座、数据与长度门禁

- **模型**: `Qwen3.5-0.8B-hf` + LoRA `r16/α32`
- **数据**: 复用 `data/mix_M50_d4_g2d` (`--view nl_grid2d`,T2/T4 自动保持 `nl` 原格式),由 `harpll/train_e21_anchor.py` 确定性动态展开 T1 四邻锚点轨迹(无需额外生成大文件)。
- **上下文长度门禁**: 2D 网格题面最长约 1593 tokens,每步新增锚点约 20–24 tokens,深带 25–30 步轨迹总长约 2200–2400 tokens。默认 **`--ctx 3072`**(开跑前必须先执行 `--audit-len` 确认截断数为 0)。
- **训练配方**: 6 epoch、`lr=1e-4`、warmup 20、micro-batch 1 (accum 8)、`episode_order_e18`、seed `20261113`。

## 2. 锚点格式与损失口径

- **步骤行格式**(严格对应 Hydrogen 规格,训练与推理逐字节对齐):
  `第k步: 四邻D: U=...,D=...,L=...,R=... -> 动作: {act}, 走后位置=(r,c)`
- **锚点真值**(`--anchor-mode abs`,默认):
  - 合法且可达邻居: `int(env.bfs(env.step(s, a)))`(走入该邻居后到终点的真实剩余步数);
  - 非法动作(越界/障碍/未开锁门): `X`;
  - 合法但不可达: `INF`。
  - (预留 `--anchor-mode delta` 选项以备相对差 $\Delta D$ 对照,本主臂锁定 `abs`。)
- **总损失**: 完整完成区(含全部四邻锚点 token、动作 token、位置 token 与终答)的标准 one-hot CE + 动作位置成对 Margin(`γ=2.0`, `λ_m=0.5`,与 E18-ce-margin 一致)。

## 3. 零 Oracle 推理评测协议 (`_e21_anchor_eval.py`)

- **100% 自回归(无表 / 无 BFS / 无教师强制)**:
  - 第 $k$ 步输入 `state_text_anchor(rec, history) + "第k步: 四邻D: "`,由模型贪心生成锚点文本(上限 32 tokens,遇 `->` 或换行截停);
  - 拼接 ` -> 动作: ` 后读取 LM 对 `("U","D","L","R")` 的 logits,在合法动作集内选 argmax(`--action-mode lm` 为主判据口径);
  - 将模型自己写出的锚点与动作写回历史上下文继续走步。
- **评测矩阵**: 过 3 题冒烟闸门(校验视角与锚点解析率 > 50%)后,评测 `orig` / `rot180` / `rotfliph` × `in` / `mid` / `deep` 共 9 组;另附跑 1 组深带 `--action-mode parse`(直接按模型自回归写出的锚点取 argmin),用于拆清“锚点算错”还是“锚点算对但动作没跟从”。

## 4. 冻结判据(Hydrogen §6)

- **突破线(纯模型线胜出)**:
  - 原始深带 **≥ 26/50**(同时显著超越 E18-ce-margin=17、E20=17 与 M50r=21);
  - 深带非门类 `corridor+rooms` **≥ 10/34**;
  - 带内守门 **≥ 27/50**;
  - 旋转/翻转深带等变 **≥ orig − 5**。
- **中间档(22–25/50 或非门类 6–9/34)**: 说明显式值记忆确实撬动了深带绕路,值得检查 `anchor_mae` 与 `parse` 对照,再决定是否补 `delta` 模式或更大 `ctx`/数据。
- **未达线(≤ 21/50)**: 彻底封箱小模型纯自回归路线(隐式/显式逐拍值预测全部结案),正式按 **(c)** 收官。

## 5. 产物清单

- 权重与日志: `out_e21/anchor/seed20261113/F0/F0_lora.pt`、`meta.json`、`train_log.json`、`out_e21_train.log`
- 评测产物: `out_calib/e21_len_audit.txt`、`out_calib/e21_smoke.txt`、`out_calib/e21_e21_{orig,rot180,rotfliph}_{in,mid,deep}.json`、`out_calib/e21_e21_orig_parse_deep.json`
