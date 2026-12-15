# N 轮实验交接：给下一个 Agent

> 更新：2026-12-02 晚  
> 项目根目录：`C:\MyData\Development\ZCode\harp-llm`  
> 远端工程：`/root/harpll_cot_env`  
> 当前状态：**N 轮已全部完成；RiKliGYb 已关机并暂停计费。没有后台实验在运行。**

## 0. 先读这一页

本轮验证“模型走偏后的分布偏移”假设，做了两条互不混淆的干预：

- **B：零训练格式试探**。每 5 步插入状态摘要，不训练。
- **A：DAgger-SFT**。用 BEST 自己走出的状态 + BFS 最短路续写训练。

结论：

1. **B 失败并关闭**：深带整题成功率 `0.34 → 0.24`，下降 10pp，触发预注册不兼容阈值。
2. **A 失败**：深带 top1-opt、深带 greedy、带内 greedy 三个主判据全部未过；短带和中段分别回退 18pp、30pp，熵约翻倍。
3. **不能声称分布偏移假设被证伪，也不能声称已经证明容量墙**。准确说法是：当前 B 的格式干预和当前 A 的渲染/训练配方无效。
4. 本轮**没有通过任何新方案**，现有最优仍是 `out_k/best`。
5. 下一轮尚未开始。候选优先级：**D（LoRA r32）→ C（MLM-U）→ 4B**；Loop Transformer 可作为 D 后、4B 前的可选机制实验，但必须先做 G0/L0。

本文件是 N 轮的单轮交接。更早的项目背景、12 个已关闭杠杆、完整资产表见 `docs/EXECUTION-BRIEF-2026-12-02.md`；其中该文件 §0–§3 的“下一步执行 A/B”已经过时，以本文件和 `docs/N-ROUND-RESULTS-2026-12-02.md` 为准。

---

## 1. 任务与评测口径

模型：Qwen3.5-0.8B + LoRA r16/α32。任务：在网格中用自然语言题面走到目标，模型输出 CoT 步骤行；评测动作通道的 greedy 成功率。

三带冻结评测集，每带 50 题：

| 难度带 | split | 数据目录 | 历史范围 |
|---|---|---|---|
| 15–30 步 | `ood_len` | `data/pilot_v8` 中 `split_role=ood_len` | 50 |
| 31–40 步 | `ood_len2` | `data/ood_len2` | 50 |
| 41–50 步 | `ood_len3` | `data/ood_len3` | 50 |

指标定义：

- `success`：整条轨迹正确的题数 / 50。
- `top1_opt`：模型自己路径上，下一步仍保持 BFS 最短距离的步数比例。
- `entropy`：自己路径上四动作分布的平均熵。
- `n_steps`：该带 50 条轨迹的总步数，三组相同，说明不是评测长度截断差异。

BFS 门控成功率 1.00 是构造性上界，**必须单列，不得当作模型能力**。

---

## 2. 实验前基线

BEST 权重：`out_k/best/seed20261113/F0/F0_lora.pt`。

| 通道 | 15–30 | 31–40 | 41–50 |
|---|---:|---:|---:|
| greedy | 0.78 | 0.66 | 0.32 |
| 共识 minlen@32 | 0.92 | 0.84 | 0.46 |

关键诊断：

- oracle 前缀下每步正确率：**0.956**。
- 模型自己路径上 top1-opt：约 **0.783–0.799**。
- 两者相差约 16pp，引出“走偏后状态落在分布外”的假设。

注意：N 轮 B0 是同实现重测，数值为 `0.78/0.68/0.34`，中段和深带比历史 BEST 各高 1–2 题。**所有 N 轮差值只对同轮 B0 计算，不与历史读数混算。**

---

## 3. B：每 5 步状态摘要，零训练

### 实现

`harpll/t1_value.py::state_text()` 新增 `summary_every=0`。开启后，每 5 步插入：

```text
第5步摘要: 走后位置=(r,c), 距目标曼哈顿=d
```

`t3_eval.py` 新增 `--summary-every`。默认 0，保持历史口径。只改动作 rollout 上下文，不改权重和冻结数据。

### 精确结果

| 配置 | split | success | n_ok | top1-opt | entropy | n_steps |
|---|---|---:|---:|---:|---:|---:|
| B0 | ood_len | 0.78 | 39/50 | 0.9454 | 0.1748 | 1044 |
| B0 | ood_len2 | 0.68 | 34/50 | 0.8920 | 0.1852 | 1583 |
| B0 | ood_len3 | 0.34 | 17/50 | 0.8213 | 0.2222 | 2155 |
| B5 | ood_len | 0.70 | 35/50 | 0.9425 | 0.2024 | 1044 |
| B5 | ood_len2 | 0.64 | 32/50 | 0.8913 | 0.2077 | 1583 |
| B5 | ood_len3 | 0.24 | 12/50 | 0.7852 | 0.2568 | 2155 |

B5 − B0：

- success：`−8pp / −4pp / −10pp`。
- 深带 top1-opt：`−3.61pp`。
- 深带 entropy：`+0.0346`。

### 判定

预注册阈值：深带 success 下降 ≥6pp，或深带 top1-opt 下降 ≥4pp，即关闭 B。实测 success 下降 10pp，**触发关闭**。

正确解读：这种“直接往训练外格式里插摘要”的实现与当前策略不兼容。不能据此证明摘要、状态压缩或格式重训永远无效。若未来做格式重训，必须从 v8 重跑整条训练链，不能只训 BEST。

---

## 4. A：DAgger 数据生成

### 数据规模

| 项目 | 数值 |
|---|---:|
| 源数据 | `data/t2long2` + `data/t2long3` |
| 源题数 | 600 + 110 = **710** |
| 学生模型 | BEST，greedy + 合法 mask |
| 每题最多采样状态数 | **8**，均匀采样 |
| 输出 | `data/dagger2` |
| 样本数 | **5,680** |
| rollout 整题成功 | **421/710 = 59.3%** |
| 不可达状态 | **0** |
| gold 续写长度 | 1–52 步 |

rollout 到目标或 `topt+8` 停止；只有仍可达的模型实际到达状态才进入样本。

### 关键渲染修正

原交接建议“只修改 `params.start` 和 `answer.actions`”会丢失模型前缀，无法检验分布偏移。实际实现改为：

- 保留原题 `views` 和原始 `params`；
- 新增 `dagger_prefix` 保存模型前缀动作和状态；
- prompt：原题面 + 模型前缀 + `第{k+1}步: `；
- completion：BFS gold 后缀 + 答案 + EOS；
- **CE 掩码只覆盖 gold 后缀，不训练模型前缀**；
- gate 已打开时，求 gold 续写使用 `gate=None`，避免重复要求踩开关。

普通非 DAgger 样本的渲染保持不变。

### 已做验证

- 本地 CPU 单题生成、渲染、去重冒烟通过。
- gate 已开状态的最短路续写与回放验证通过。
- `py_compile` 通过。
- 全量生成完成，manifest 与日志一致。

---

## 5. A：训练与结果

### 训练配方

| 项目 | 配置 |
|---|---|
| 初始化 | `out_k/best` |
| 新数据 | `data/dagger2`，5,680 条 |
| 回放数据 | `data/bsft2`，5,240 条 |
| 回放概率 | `--mix 0.3` |
| epoch | 1 |
| 学习率 | 1e-5，前 20 步 warmup |
| micro batch | 8 |
| seed | 20261113 |
| LoRA | r16/α32 |
| 总步数 | **710** |
| 训练耗时 | **111 秒** |
| 输出权重 | `out_n/a_dagger/seed20261113/F0/F0_lora.pt` |

`train_b_sft.py` 本轮未改，只复用已有训练器。

### 精确结果

| 配置 | split | success | n_ok | top1-opt | entropy | n_steps |
|---|---|---:|---:|---:|---:|---:|
| B0 | ood_len | 0.78 | 39/50 | 0.9454 | 0.1748 | 1044 |
| A | ood_len | **0.60** | **30/50** | 0.9167 | 0.3302 | 1044 |
| B0 | ood_len2 | 0.68 | 34/50 | 0.8920 | 0.1852 | 1583 |
| A | ood_len2 | **0.38** | **19/50** | 0.7884 | 0.3769 | 1583 |
| B0 | ood_len3 | 0.34 | 17/50 | 0.8213 | 0.2222 | 2155 |
| A | ood_len3 | **0.32** | **16/50** | 0.8042 | 0.4190 | 2155 |

A − B0：

- success：`−18pp / −30pp / −2pp`。
- top1-opt：`−2.87pp / −10.36pp / −1.71pp`。
- entropy：`+0.1554 / +0.1917 / +0.1968`，约翻倍。

### 预注册判据

| 指标 | 阈值 | 实测 | 判定 |
|---|---:|---:|---|
| 深带 top1-opt | ≥0.90 | 0.8042 | 失败 |
| 深带 greedy | ≥0.36 | 0.32 | 失败 |
| 带内 greedy | ≥0.76 | 0.60 | 失败 |
| iid_test 护栏 | 相对 v8 下降 ≤10pp | 未补测 | 主判据已失败，按预注册不补测 |

**A 未通过。** 失败方式不是“没有变化”，而是带内/中段大幅回退、深带不升、熵显著上升。

---

## 6. 结论边界与统计纪律

### 可以确认

- 当前零训练摘要格式干预会破坏现有策略。
- 当前 DAgger 数据渲染 + 1 epoch SFT 配方会造成明显退化。
- 当前实现没有把 on-policy 监督转化为稳定策略。

### 不能确认

- 不能说“分布偏移假设已被证伪”。更准确：**当前干预未支持该假设**。
- 不能说“0.8B 容量墙已被 N 轮证明”。容量不足仍是候选解释，但 N 轮负结果首先指向配方问题。
- 不能把 50 题中的 1–2 题差当作稳定提升。
- 三组 `t3.json` 只保存汇总指标，**没有逐题预测**，因此本轮未计算配对 McNemar；如需统计显著性，应修改评测输出逐题结果后重跑，不能从汇总 JSON 反推。

---

## 7. 代码改动清单

| 文件 | 改动 |
|---|---|
| `harpll/gen_dagger_sft.py` | 新增：BEST rollout、均匀状态采样、BFS 续写、gate 处理、manifest |
| `harpll/t1_value.py` | `state_text` / `model_action_probs` 增加 `summary_every` |
| `harpll/train_t3_grpo.py` | `eval_greedy` 透传 `summary_every`，统一 rollout 渲染 |
| `harpll/t3_eval.py` | 新增 `--summary-every`，写入结果 JSON |
| `harpll/o1_cot.py` | DAgger 样本保留模型前缀，CE 只覆盖 gold 后缀；普通样本不变 |
| `harpll/train_b_sft.py` | **未改**，直接复用 |

新增/修改脚本已做本地编译和 CPU 冒烟。GPU 实验使用远端实际代码完成。

---

## 8. 资产与备份

### 本地

- 结果：`out/n_readouts/b0/t3.json`
- 结果：`out/n_readouts/b5/t3.json`
- 结果：`out/n_readouts/a_dagger/t3.json`
- 数据 manifest：`out/n_readouts/a_dagger/dagger_manifest.json`
- 训练日志：`out/n_readouts/a_dagger/train.log`
- 生成日志：`out/n_readouts/a_dagger/gen.log`
- 预注册：`docs/PREREG-N-ROUND-2026-12-02.md`
- 结果报告：`docs/N-ROUND-RESULTS-2026-12-02.md`
- 本交接：`docs/AGENT-HANDOFF-N-ROUND-2026-12-02.md`

### 远端 `/root/harpll_cot_env`

- BEST：`out_k/best/seed20261113/F0/F0_lora.pt`
- A 权重：`out_n/a_dagger/seed20261113/F0/F0_lora.pt`
- 三组评测：`out_n/b0/t3.json`、`out_n/b5/t3.json`、`out_n/a_dagger/eval/t3.json`
- DAgger 数据：`data/dagger2/`
- 备份：`/root/sj-fs/backup_20261202/n_round.tar.gz`
- 备份大小约 34MB；md5 前缀 `7dee70e8…`

实例：**RiKliGYb，已关机，已暂停计费**。下次跑 GPU 需先在算家云控制台开机。使用内置浏览器已登录的算家云标签页操作，不要另开 Edge；操作后确认“已暂停计费”再结束。

---

## 9. 复现命令

以下命令在远端工程目录执行。**现在不需要重跑；仅供复核或下一轮建立同实现基线。**

```bash
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# B0
python -m harpll.t3_eval --root out_k/best --seed 20261113 \
  --summary-every 0 --out out_n/b0/t3.json

# B5
python -m harpll.t3_eval --root out_k/best --seed 20261113 \
  --summary-every 5 --out out_n/b5/t3.json

# DAgger 数据
python -m harpll.gen_dagger_sft --root out_k/best --seed 20261113 \
  --src data/t2long2,data/t2long3 --max-states 8 --out data/dagger2

# DAgger-SFT
python -m harpll.train_b_sft --data data/dagger2 --replay-data data/bsft2 \
  --init-root out_k/best --out-root out_n/a_dagger \
  --seed 20261113 --epochs 1 --mix 0.3

# A 评测
python -m harpll.t3_eval --root out_n/a_dagger --seed 20261113 \
  --out out_n/a_dagger/eval/t3.json
```

已知环境问题：`causal_conv1d` 未安装，会回退到参考实现，主要影响速度，不影响本轮结论。评测必须串行，禁止多个大评测并行，历史曾发生显存 OOM 互杀。

---

## 10. 给下一个 Agent 的开工建议

1. **不要重跑已完成的 N 轮**，除非要复核或修改了相关代码。
2. 先读 `docs/EXECUTION-BRIEF-2026-12-02.md` §1、§4–§7，了解历史约束、报告纪律、VPS 工具和资产。
3. 下一轮实验前先写新的预注册，冻结对照臂、主判据、护栏和停机条件。
4. 若做 **D（LoRA r32）**：
   - 现有 BEST 是 r16 权重，**不能直接加载进 r32 模型**，张量形状不匹配。
   - 当前 `train_b_sft.py` 和 `t3_eval.py` 没有暴露 rank 参数；需先参数化，评测时也要传对应 rank。
   - 需明确是“从 v8 完整重训 r32”还是“从某个可兼容初始化做 r32 阶段训练”，两者成本和结论不同，不能混称。
5. 若做 **C（MLM-U）**：需要同步修改 `cot_lines`、`state_text`、训练与评测格式，先做格式零训练兼容性试探。
6. 若做 **Loop Transformer**：先完成 G0 工程门禁与 L0 零训练试探，特别注意 Qwen3.5 的 GDN + Full Attention 混合缓存不能在同一层重复 forward 时复用同一槽位。
7. 若用户只想要可交付系统：BFS 门控 1.00 是现成但构造性的部署线；raw/共识模型能力必须单独报告。

**最终交接状态：N 轮已封账；没有待修复的失败进程；实例已关机；下一轮尚未启动。**

---

## 更新(2026-12-02 晚):N 轮的"下一步"已执行完毕

- **A(DAgger-SFT)线已关闭**:O 轮做了 N 轮漏掉的"插值降熵",深带 5 个 α 全为 0.30–0.32,
  证明不是"没压熵"而是"压了也没用"。见 `docs/O-ROUND-RESULTS-2026-12-02.md`;
- **D(LoRA r32)已做并 FAIL**:秩 16→32 只把深带每步抬 +1.3pp,success 仍 0.34。
  见 `docs/D-ROUND-RESULTS-2026-12-02.md`;
- **C(MLM-U)已做并 FAIL**:前瞻目标反而降低每步精度。见 `docs/C-ROUND-RESULTS-2026-12-02.md`;
- **接续请看**:`docs/AGENT-HANDOFF-ODC-ROUND-2026-12-02.md`(含 4B / Loop 的判断材料与复用坑)。
