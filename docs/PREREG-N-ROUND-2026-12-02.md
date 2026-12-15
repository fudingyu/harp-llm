# PREREGISTRATION §N（2026-12-02 冻结）

**依据**：`docs/EXECUTION-BRIEF-2026-12-02.md` §2–§3；M 轮已确认同分布补数据无效，当前唯一未直接检验的机制假设是「模型自己路径上的分布偏移」。

## N0 问题与判据逻辑

同一 BEST 模型在 oracle 前缀下每步正确率为 0.956，但在自己路径上 top1-opt 仅 0.783–0.799。N 轮只检验两条互不混淆的干预：

1. **B：格式零训练试探**——每 5 步插入状态摘要，判断长上下文中的额外摘要是否破坏现有策略。
2. **A：DAgger-SFT**——在 BEST 自己到达的状态上监督整条 BFS 最短路续写，判断 on-policy 状态监督能否修复分布偏移。

B 先于 A。B 若严重破坏格式兼容性，则记录负结果并继续 A；B 若兼容，也不在本轮启动完整格式重训（需从 v8 重跑全链，成本 5–8h），只提交下一轮建议。

## N1 B：格式零训练试探

### 实现

- 在 `harpll/t1_value.py` 的 `state_text()` 增加可选参数 `summary_every=0`。
- 开启时，每到 `summary_every` 的整数倍步，在该步普通行后插入一行：
  `第{i}步摘要: 走后位置=({r},{c}), 距目标曼哈顿={d}`
- 仅改变动作 rollout 的上下文表示；不训练、不改权重、不改冻结数据。
- `t3_eval` 增加 `--summary-every`，原默认值 0，历史口径不变。

### 执行与比较

- 同一 ckpt：`out_k/best/seed20261113/F0/F0_lora.pt`。
- 同一实现、同一冻结集、同一 greedy 解码，依次跑：
  - B0：`--summary-every 0`
  - B5：`--summary-every 5`
- 每臂均为三带 greedy：`ood_len`、`ood_len2`、`ood_len3`。
- 主比较为同实现内 B5 − B0；报告 success、top1-opt、entropy、n_steps。

### 冻结判据

| 结果 | 判定 |
|---|---|
| 三带 success 均无下降，且深带 top1-opt 下降 ≤2pp | 格式兼容；可考虑下一轮完整重训 |
| 任一深带 success 下降 ≥6pp，或深带 top1-opt 下降 ≥4pp | 格式明显不兼容；关闭 B |
| 其余 | 不确定；不启动完整重训，保留读数 |

50 题点估计 SE≈5.4pp；B 只做机制试探，不作独立「能力提升」声明。

## N2 A：DAgger-SFT

### 数据构造

- 源：`data/t2long2`（600 题，31–40）∪ `data/t2long3`（110 题，41–49），只取可达 T1。
- 学生：BEST，greedy + 合法 mask，逐题 rollout 至目标或 `topt+8`。
- 在每个模型实际到达且仍可达的状态上，用 BFS 生成一条确定性最短路续写。
- gate 已打开时，续写计算的 `params.gate` 置 `None`，避免重复要求踩开关。
- 每题最多均匀采 8 个状态；预期约 5,700 条。
- 每条样本保留：源题 ID、模型前缀动作/状态、当前状态、gold 续写动作/状态、源题最优长度、rollout 是否成功。
- 输出为新目录 `data/dagger2`，不改任何冻结数据。
- 全量 dedup：`sample_id` 唯一，`struct_id.param_hash` 加源题与步数后缀；语义 key 为 `(源题ID, 前缀动作, 当前状态)`。
- 冒烟：先用 `data/pilot_v8` 的 1 题验证生成、gate 处理、去重和渲染，再跑全量。

### 渲染修正（重要）

交接书建议「只改 `params.start` 与 `answer.actions`」会丢失模型前缀，无法检验 on-policy 分布偏移。N 轮采用最小兼容修正：

- 保留原题 `views` 与原始 `params`。
- 新增 `dagger_prefix` 字段保存模型前缀。
- `o1_cot.build_rows()` 对含 `dagger_prefix` 的样本：
  - prompt/head = 原题面 + 步骤头 + 模型前缀行 + `第{k+1}步: `；
  - completion = gold 后缀步骤行 + 答案行 + EOS；
  - CE 掩码只覆盖 gold 后缀，不训练模型前缀。
- 普通样本渲染逐字节不变。

### 训练

- 初始化：BEST。
- 数据：`data/dagger2`。
- 回放：`data/bsft2`，`--mix 0.3`。
- 1 epoch，lr=1e-5，micro=8，seed=20261113，LoRA r16/α32。
- 输出：`out_n/a_dagger/seed20261113/F0/F0_lora.pt`。

### 评测顺序（严格串行）

1. `t3_eval` 三带 greedy（含 top1-opt、entropy）。
2. 若主判据通过，补 `cot_eval_extra` 护栏：`iid_val,iid_test,ood_comp,counterfactual`。
3. 若深带 top1-opt 提升但 greedy 不动，按预注册分叉转 BFS 门控单列分析，不把 raw 成功算作提升。

### 冻结判据

| 指标 | 阈值 |
|---|---|
| 深带 top1-opt（41–50，自己路径） | **≥ 0.90** |
| 深带 greedy | **≥ 0.36** |
| 带内 greedy（15–30） | **≥ 0.76** |
| 护栏 iid_test | 相对 v8 下降不超过 10pp |

**判定规则**：

- 四个条件全过：A 成功，分布偏移假设获支持，进入三 seed/更大规模确认。
- top1-opt ≥0.90 但 deep greedy <0.36：机制改善但整题未兑现，检查 tie-break/选择器；不宣称 A 成功。
- top1-opt <0.90：A 未修复自己路径上的每步质量，分布偏移假设未获支持；转 C（MLM-U）/D（r32）或 4B。
- 护栏破：即使动作指标提升也不晋级，先检查回放比例与遗忘。

## N3 成本与停机

- B0+B5：约 16 min。
- DAgger 全量 rollout：约 40 min。
- SFT：约 2–5 min。
- A 三带评测：约 8 min；护栏：约 20 min。
- 合计 GPU 约 1.5h，预算上限 3h。
- 任一进程失败：保留日志与已完成权重，不并行重启评测；排查后只重跑失败步骤。

## N4 报告纪律

- BFS 门控 1.00 为构造性上界，必须单列，不与模型能力并列。
- 所有 50 题比较同时报告净不一致数与 McNemar；n=50 不把 2 题差当稳定提升。
- 结果写入 `docs/N-ROUND-RESULTS-2026-12-02.md`，更新 `HANDOFF.md` 置顶块，备份 `/root/sj-fs/backup_20261202/n_round.tar.gz`，拉回本地后关机。
