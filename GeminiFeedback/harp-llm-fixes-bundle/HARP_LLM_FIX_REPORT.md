# `harp-llm` 项目全量修复与验证报告

## 1. 修复总览

本次共对 `harp-llm` 项目中 **34 个源码与脚本文件**实施了 **78 处定向修改**（统一补丁净变更 **`+437 / -299` 行**），覆盖此前排查出的全部 **P0（实验结论失真与静默数据/权重丢失）**、**P1（边界条件异常、防漏与可复现性）** 及 **P2（死代码、文件句柄泄漏与工程健壮性）** 问题，并配套提供 **25 项回归单测**（`tests/test_invariants.py`）与可直接 `git apply` 的统一补丁（`patches/all_fixes.patch`）。

| 模块类别 | 修改文件数 | 代表性修复要点 |
| :--- | :---: | :--- |
| 根目录评测与编排脚本 | 5 | `gold_states` 状态对齐、死代码清理、`--view` 全量校验、`set -euo pipefail`、防静默漏下载 |
| `harpll/` 评测、探针与审计 | 10 | `reach_probe` 终点早停、`eval_passk` 最优步长约束、合法动作重归一化熵、`A3`/`A5` 审计门禁、`lm_head` 兜底 |
| `harpll/` 训练、LoRA 与适配器 | 10 | SFT 全量梯度累积替代 1/N 抽样、冻结 Phase-1 LoRA 权重保存、`wiseft` 消除双倍缩放、严格权重加载、PAD 与截断修复 |
| `harpll/` 数据生成与渲染 | 9 | `alt_story` 行列修正、`math` 视图补全网格尺寸、`start==switch` 渲染容错、`frontier` 保底起点层、`ood_len2` 去重 |
| **合计** | **34** | **78 处定向修复（`+437 / -299` 行）+ 25 项回归测试** |

## 2. 验证结果汇总

所有 34 个修改文件均已在隔离沙盒中完成语法检查、补丁应用校验与修复前后回归对比：

| 检查项 | 修复前（原代码） | 修复后（修改版） | 说明 |
| :--- | :--- | :--- | :--- |
| `python3 -m py_compile`（32 个 `.py` 文件） | — | **通过（退出码 0）** | 覆盖全部修改的根脚本与 `harpll/*.py` |
| `bash -n`（`_run_e18ce.sh`、`_e18ce_fetch.sh`） | — | **通过（退出码 0）** | Shell 语法无误且保持 LF 换行 |
| `patch -p1 --dry-run < all_fixes.patch` | — | **通过（0 冲突）** | 保持各文件原始 CRLF/LF 换行符，可直接 `git apply` |
| `unittest` 纯 Python / 静态回归测试（15 项） | 1 通过 / **12 失败 / 2 报错** | **15/15 全部通过（0 失败，0 报错）** | 在沙盒中实测验证 |
| `unittest` 依赖 `torch` 的运行时测试（10 项） | 跳过（无 `torch`） | 跳过（沙盒未安装 `torch`） | 已内置 `HAS_TORCH` 守卫，部署至本地/GPU 环境可直接运行全量 25 项 |

## 3. 修改文件清单与修复明细

### 3.1 根目录评测与编排脚本（5 个）

1. **`_e11_loop_eval.py`**（P0 / P2）
   - 修复 `gold_states` 错位（off-by-one）：改为记录 `(a, s_post)` 而非转移前状态 `s_pre`，同步对齐 `qf_band` 的前后状态追踪。
   - 修正模块顶部互相矛盾的文档说明。
2. **`_e12_rollout.py`**（P0 / P1 / P2）
   - 删除 `decide_s` 中引用未定义变量 `r`/`fire` 的不可达死代码行。
   - `--view` 存在性校验从仅检查 `pool[0]` 扩展为校验整个 `pool`。
   - 输出 JSON 补全溯源字段（`root`、`seed`、`cond`、`view`、`data_dir`），所有文件读写改用 `with open`。
3. **`_smoke_gate.py`**（P1 / P2）
   - 将 `tempfile.mkdtemp` 替换为 `tempfile.TemporaryDirectory`，避免临时目录泄漏。
   - 合法性校验在未显式传参时自动回退至 `d.get("data_dir")` 或默认目录，不再静默跳过；遍历校验 `d["free"]` 全部样本（原代码仅检查 `free[0]`）；改用 `with open`。
4. **`_run_e18ce.sh`**（P0）
   - 将 `set -u` 升级为 `set -euo pipefail`，避免管道吞掉 Python 崩溃退出码。
   - 将 `| grep ...` 替换为 `| tee "out_calib/e12_${tag}.log"`，完整保留 traceback 与日志。
5. **`_e18ce_fetch.sh`**（P1）
   - 升级为 `set -euo pipefail`，支持通过 `PYTHON` 环境变量覆盖解释器（默认 `python3`）。
   - 统计缺失的 JSON 下载文件并在存在缺失时以退出码 `1` 失败，避免静默继续。

### 3.2 `harpll/` 评测、探针与审计模块（10 个）

6. **`harpll/reach_probe.py`**（P0 / P2）
   - 增加 `e.is_goal(s) or` 早停条件，确保已到达终点的最优轨迹不再越界一步、`derail_step` 正确为 `None`；文件读写改用 `with open`。
7. **`harpll/train_t3_grpo.py`**（P0 / P1 / P2）
   - 在 `batch_logits`、`forward_at_positions`、`traj_prefix_logits` 中加入 `lm_head` 兜底（`getattr(model, "lm_head", None) or model.model.embed_tokens`），兼容权重绑定模型。
   - `eval_passk` 严格要求 `len(tr["path"]) == topt`，并透传 `view`/`rel`/`replan`/`frontier_layers`。
   - `eval_greedy` 显式透传 `view=view or "nl"`，并在 `legal` 合法动作子集上重归一化后再计算策略熵。
   - 检查点加载增加严格键匹配校验（`hit == len(sd)`）；在写入 `deep_success`/`passk` 后重新落盘 `train_log.json`；文件 I/O 改用 `with open`。
8. **`harpll/t3_eval.py`**（P1 / P2）
   - 向 `eval_passk` 完整透传 `view`、`rel`、`replan`、`frontier_layers`；文件 I/O 改用 `with open`。
9. **`harpll/derail_probe.py`**（P0 / P2）
   - `_geo` 改为标准 `s2 = env.step(s, act)` 与 `env.bfs(s2)`，移除吞异常的裸 `except Exception`。
   - `_onpath_stats` 中的 `cerr`、`p_keep_conflict_err`、`p_keep_conflict_ok` 按 `(is_first_err(r) or onpath(r))` 过滤，排除脱轨后游荡步污染；删除死变量 `sel_ok`；改用 `with open`。
10. **`harpll/offpath_probe.py`**（P0 / P2）
    - 基于当前状态 `s` 动态计算 `is_detour`；在 `s = env.step(s, top)` 后立即更新 `first_off` 与 `first_off_det`，避免漏计末步脱轨；改用 `with open`。
11. **`harpll/chunk_eval.py`**（P0 / P2）
    - `state_text_chunk` 统一委托给 `state_text(rec, path, chunk=chunk)`，保留历史 `[重规划]` 标记行。
    - 策略熵改为在 `legal` 动作上重归一化计算；改用 `with open`。
12. **`harpll/passk_legal.py`**（P0 / P2）
    - 每步转移后立即检查是否到达终点，修复 `budget_extra=0` 时末步达标被判失败的问题。
    - 清理未使用的 `cpu_pilot`/`_mk_prompt` 导入；改用 `with open`。
13. **`harpll/len_probe.py`**（P1）
    - 同时记录截断后 `tok_len` 与截断前 `orig_tok_len`，解码时显式设置 `skip_special_tokens=False`。
14. **`harpll/audits.py`**（P0）
    - `A3_split_disjoint` 纳入 `ood_len2`、`ood_len3`、`ood_len4` 划分重叠检查。
    - `A5_comp_primitives_trained` 改为真实断言 `not a5_viol`（移除原硬编码 `True`）。
15. **`harpll/t1_value.py`**（P0 / P1）
    - `state_text` 在显式指定 `view != "nl"` 且缺失时抛出 `KeyError`，不再静默回退 `nl`。
    - `load_model` 增加严格权重加载校验；将模块导入期执行 `@__import__("torch").no_grad()` 改为函数内运行时 `with torch.no_grad():`。

### 3.3 `harpll/` 训练、LoRA 与适配器模块（10 个）

16. **`harpll/train_b_sft.py`**（P0 / P1 / P2）
    - 移除每个 micro-batch 随机丢弃其余样本的 1-in-`micro` 抽样，改为全量 epoch 遍历 + 梯度累积 + 每轮 shuffle。
    - 截断后钳制 `start_pos = max(0, len(seq) - ncpl - 1)` 防止负索引；严格检查点加载；改用 `with open`。
17. **`harpll/sft_align.py`**（P0 / P1 / P2）
    - 移除 1-in-8 样本丢弃，改为全量梯度累积 + 每轮 shuffle；钳制 `start_pos`；严格检查点加载；改用 `with open`。
18. **`harpll/train_e11_loop.py`**（P0 / P1 / P2）
    - 保存检查点时无条件保留所有 LoRA（`.A`/`.B`）及 `loop_gate` 参数，修复冻结 Phase-1 LoRA 权重在保存时丢失的问题。
    - 删除被覆盖的冗余 `torch.manual_seed(args.seed * 31 + 7)`；改用 `with open`。
19. **`harpll/o1_gate2.py`**（P0 / P1）
    - 移除写死的个人 Windows `HF_DIR` 本地回退路径。
    - `batch_rows` 改用 `pad_token_id`/`eos_token_id` 填充并对截断后 `n_ans` 做边界钳制。
    - `prim_tf_probe` 与 `greedy_eval` 显式将输入张量 `.to(device)`。
20. **`harpll/wiseft.py`**（P0）
    - 移除合并 `B'` 时的 `2.0 *` 双倍缩放，与 `o1_gate2.lora_alpha()` 保持一致。
21. **`harpll/loopdepth.py`**（P0 / P2）
    - `install_loop` 增加防重复挂载保护；`load_loop_state` 增加 `strict=True` 校验；改用 `with open`。
22. **`harpll/o1_cot.py`**（P1）
    - 对 `T1` 样本显式指定缺失 `view` 时抛出 `KeyError`（同时保留非 `T1` 任务回退 `nl` 的兼容行为）。
23. **`harpll/train_wdet.py`**（P2）
    - 移除未使用的 `canonical_path` 导入；改用 `with open`。
24. **`harpll/train_posjitter.py`**（P1 / P2）
    - 补充 `torch.manual_seed(args.seed)`；为 `renumber` 增加 `--ctx`（默认 `2048`）长度截断保护；严格检查点加载；改用 `with open`。
25. **`harpll/expand_rank.py`**（P1）
    - 扩秩后的 `a_new`/`b_new` 继承原张量 `dtype`；遇到孤立 `.B` 权重时显式抛出 `KeyError`。

### 3.4 `harpll/` 数据生成与渲染模块（9 个）

26. **`harpll/t1_path.py`**（P0）
    - 修复 `alt_story` 中宽高颠倒，改为 `{p['h']} 行 {p['w']} 列`。
    - `math` 视图前置 `W=...; H=...;` 边界声明。
27. **`harpll/render_grid2d.py`**（P0 / P1）
    - 移除模块顶层修改 `sys.path` 的副作用；校验网格各行宽度一致。
    - 当 `start == switch` 导致起点被 `K` 覆盖时，回退解析标题行中的 `S=(r,c)` / `G=(r,c)`，避免往返校验崩溃。
28. **`harpll/frontier.py`**（P0）
    - `max_layers` 截断以起点所在层 `d_start = best.get((s0[0], s0[1]), (None, None))[0]` 为锚点，确保存在更深死胡同时仍保留起点层。
29. **`harpll/gen_d4_aug.py`**（P1 / P2）
    - 引入独立计数器 `t1_idx` 计算 `off`，修复 `--keep-orig --per 1` 下的奇偶锁定。
    - 清理死变量 `rng` 与重复的 `if err:` 分支；改用 `with open`。
30. **`harpll/gen_long_train.py`**（P1 / P2）
    - 局部拷贝 `BIG_BUCKETS` 避免修改模块级全局列表；将高绕路网格 `[20, 26]` 与注释/日志对齐；移除未使用变量 `per`；增加空 `recs` 防护。
31. **`harpll/gen_mid_train.py`**（P1）
    - 默认 `--dedup` 加入 `data/ood_len2` 防止数据泄漏；增加空 `recs` 防护。
32. **`harpll/gen_detour.py`**（P1）
    - 将硬编码的 `len(base) - 491` 替换为实际训练集数量 `n_base_train`。
33. **`harpll/gen_ctrl.py`**（P1 / P2）
    - 将硬编码的 `len(base) - 491` 替换为实际训练集数量 `n_base_train`；改用 `with open`。
34. **`harpll/gen_dagger_sft.py`**（P1 / P2）
    - 移除未使用变量 `rng`；在 `dagger_meta` 中保留 `orig_start`/`orig_gate`；改用 `with open`。

## 4. 打包内容与落地部署指南

压缩包 `harp-llm-fixes-bundle.zip` 采用与原仓库完全一致的相对路径结构：

- **34 个已修复源码与脚本文件**：`_e11_loop_eval.py`、`_e12_rollout.py`、`_smoke_gate.py`、`_run_e18ce.sh`、`_e18ce_fetch.sh` 及 `harpll/` 下 29 个 `.py` 文件。
- **`tests/test_invariants.py`**：完整 25 项回归单测套件（15 项纯 Python/静态 + 10 项 `torch` 运行时）。
- **`patches/all_fixes.patch`**：基于原始文件生成的统一补丁（`git apply` 兼容）。
- **`HARP_LLM_FIX_REPORT.md`**：本报告。

### 方式 A：直接解压覆盖（推荐）

在你的本地 `harp-llm` 仓库根目录执行：

```bash
unzip -o harp-llm-fixes-bundle.zip -d .
chmod +x _run_e18ce.sh _e18ce_fetch.sh
```

### 方式 B：通过 Git 补丁应用

若仓库存在本地未提交改动，可先预览并应用补丁：

```bash
unzip -j harp-llm-fixes-bundle.zip patches/all_fixes.patch tests/test_invariants.py -d /tmp/harp_patch
git apply --check /tmp/harp_patch/all_fixes.patch
git apply /tmp/harp_patch/all_fixes.patch
mkdir -p tests && cp /tmp/harp_patch/test_invariants.py tests/
```

### 部署后全量验证命令（含 `torch` 环境）

在安装有 `torch` 的本地或 GPU 环境中运行全部 25 项回归测试：

```bash
python3 -m py_compile _e11_loop_eval.py _e12_rollout.py _smoke_gate.py harpll/*.py
bash -n _run_e18ce.sh && bash -n _e18ce_fetch.sh
python3 -m unittest -v tests/test_invariants.py
```
