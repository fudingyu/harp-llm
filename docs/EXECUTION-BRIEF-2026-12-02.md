# 执行交接书(2026-12-02)——给下一个 Agent

> **本文件是自包含的**:假设你没有任何上下文。读完即可开工。
> 项目根:`C:\MyData\Development\ZCode\harp-llm`
> 远端:算家云实例 **RiKliGYb**(RTX 4090D 24GB),工程目录 `/root/harpll_cot_env`
> **当前实例状态:已关机**(若你要跑 GPU 实验,先按 §7.1 开机)

---

## 0. 一分钟接手

**这是什么项目**:Qwen3.5-0.8B + LoRA r16/α32,做网格最短路规划(题面为自然语言,
模型输出 CoT 步骤行)。有精确符号验证器(BFS 距离),但"模型能力"口径要求**只用题面**。

**已经做到哪**:
- 0.8B 的能力面已定稿(见 §1.3),从基座 v8 的 0.60/0.44/0.08(15–30/31–40/41–50 步)
  提升到**贪心 0.78/0.66/0.32**,并新增**共识通道 0.92/0.84/0.46**;
- 12 个优化杠杆已确认关闭(§1.2),**不要重复做**;
- 选择器已 100% 兑现覆盖(minlen@32 = cover@32 在三带完全相等),**选择侧无空间**;
- 训练数据侧也已饱和:补 110 题 41–50 训练数据后深带仍 0.28(M 轮)。

**唯一还没被直接测过的机制假设**:§2 的**分布偏移**。

**下一个实验应该是**:§3 的 **A(DAgger-SFT)** + **B(格式的零训练试探)**,
合计 ~3h / ¥7,能判定该假设成立与否。不过就直接上 §5(4B)或收尾。

---

## 1. 已确认的事实(不要重做)

### 1.1 项目脉络(一句话各)

| 轮次 | 内容 | 结论 |
|---|---|---|
| v5–v8 | 数据构造 + SFT 配方 | 数据 463→2502 把组合 OOD 从 12%→45%(平台抬升);再扩到 8762 无增益 |
| 协议 | 曼哈顿门控 + rollout 破并列 | v8 时代 0.80 pass@1(符号信号进解码) |
| T2L | 离线步级 DPO 蒸馏(389 错误步) | **崩溃**:0.60→0.36,熵减半 |
| T3(A) | GRPO + BFS 势形成形(on-policy) | **成功**:0.60→0.72,护栏不破 |
| F | 3-seed 确认 + 混合 16–40 | 3/3 通过;混合覆盖使 iid_test −10.5pp(破护栏) |
| G | 延长跑(熵停机退役)+ 覆盖诊断 | 峰值 0.82;动作层 pass@64 无塌缩 |
| H | 共识选择 + 对齐 SFT | **minlen 共识 0.86/0.72/0.32**;对齐 SFT 修文本 0.46→0.84 |
| I | 共识 ckpt 依赖 + 三 seed 对齐 SFT | 深带 +2 题;文本 3/3 稳健,动作代价 2–6pp |
| J | u100 × H2b 插值 | α 是**熵/校准旋钮**,+4pp 在噪声内 |
| K | 失败模式 + D′ + A* 全轨迹 SFT(B) | **失败=探索无通路**;每步 0.956;B 使 top1-opt +7.6pp 但熵×3.5 |
| L | BEST 的覆盖与共识 | 深带 minlen 0.38→0.46、带内 0.88→0.92 |
| M | 补 41–50 训练数据 | **负结果**:深带仍 0.28,数据侧饱和 |

### 1.2 已关闭的杠杆(12 条,别再投)

温度↓ / 跨 seed 集成 / 自一致性投票 / 事后回溯(自修复)/ 纯数据缩放 /
输出空间改造(计划行、度数课程)/ 容量课程 lr(D 系)/ WiSE-FT 跨 seed 插值 /
RLVR 门(pass@64<0.85 未启动)/ 离线步级 DPO 蒸馏 / 价值头重排 /
**no-revisit 环剪枝**(K0:绕圈是伴随现象,失败因探索覆盖不含通路)/
**同分布补数据**(M:110 题 41–50 无效)。

### 1.3 当前最优 ckpt 与能力面

**BEST** = K 轮插值:`W = 0.6·W_a06 + 0.4·W_B(a06)`
- `a06` = J 轮 `W = 0.6·W_u100 + 0.4·W_H2b`
- `B(a06)` = A* 全轨迹 SFT(数据 `data/bsft`,起点 a06)
- 权重路径:`/root/harpll_cot_env/out_k/best/seed20261113/F0/F0_lora.pt`

| 通道 | 15–30 | 31–40 | 41–50 |
|---|---|---|---|
| 贪心动作 | 0.78 | 0.66 | 0.32 |
| **共识 minlen@32** | **0.92** | **0.84** | **0.46** |
| 覆盖 pass@32 | 0.92 | 0.84 | 0.46 |
| CoT step pass@64 | 0.82 | — | — |
| BFS 门控(构造性) | 1.00 | 1.00 | 1.00 |

**每步正确率(oracle 前缀下,D′ 测)**:0.956,且**不随位置衰减**。

### 1.4 评测集(全部冻结,不得改)

| 名字 | 数据目录 | 题数 |
|---|---|---|
| ood_len | `data/pilot_v8`(split_role=ood_len) | 50 |
| ood_len2 | `data/ood_len2` | 50 |
| ood_len3 | `data/ood_len3` | 50 |

---

## 2. 核心未解问题(这是本轮要测的)

### 2.1 分布偏移假设

| 测量 | 条件 | 数值 |
|---|---|---|
| 每步正确率(D′) | **oracle 前缀**下 | **0.956** |
| 保距率 top1-opt | **模型自己的路径**上 | 0.783–0.799 |

**同一模型,两种条件下差 16pp。** 容量问题会同时压低两者;只有**分布偏移**
才会造成这种分裂——走偏一步后,后续状态落在训练分布之外,每步正确率塌下来。

**推论**:M 轮"补同分布数据"无效,是因为新题仍长在"最优路径附近",没有覆盖
"走偏之后"的状态。要治这个,必须**在模型自己到达的状态上做监督**。

### 2.2 与已失败实验的区分(重要,别搞混)

T2L 失败的是**离线步级 DPO 偏好**(389 个错误步、margin 损失、正负样本对)。
本轮 A 要做的是**on-policy 全状态 SFT**:在模型自己的每个状态上,给出
"从该状态出发的整条 gold 续写",逐 token CE。监督信号密度高两个数量级,
且不是偏好对。

---

## 3. 待执行实验(按顺序,做完再决定下一个)

### A. DAgger-SFT(首选,~2h)

**目标**:把"模型自己路径上的保距率"从 0.799 推回 0.93+(接近 oracle 前缀下的 0.956)。

**数据构造**(需新写脚本 `harpll/gen_dagger_sft.py`):

```
for 每题 rec in (data/t2long2 ∪ data/t2long3)     # 31–40 与 41–49,共 710 题
    path = [] ; s = env.init_state()
    for step in range(topt + 8):
        if env.is_goal(s): break
        legal = env.legal(s)
        # 模型走一步(BEST,贪心,合法 mask)
        p = model_action_probs(m, tok, rec, path, device, aid)
        a = max(legal, key=lambda x: p[x])
        s = env.step(s, a); path.append((a, s))
        # 关键:在这个"模型实际到达的状态"上,记录 gold 续写
        d = env.bfs(s)
        if d is None: break
        gold_actions, gold_states = canonical_path_from(s)   # BFS 最短路(见下)
        emit {sample_id, path_actions, path_states, gold_actions, gold_states}
```

- `canonical_path_from(s)`:从状态 s 求一条最短路。**最简实现**——复制 `rec["params"]`,
  把 `start` 改成 `[s[0], s[1]]`,再调 `harpll/t1_path.py` 的 `canonical_path(params)`
  (`t1_path.py:62`),它会返回 `(actions, cells)`;注意 gate 状态:若 `s[2]`(已开门)为真
  而新 params 的 gate 仍在,需要把新 params 的 `gate` 置 `None`(门已开)后再算,
  否则 `canonical_path` 会认为还要去踩开关。
- **数据量控制**:每题最多取 8 个状态(均匀采样),710 题 → ~5,700 条。
- **必须混入**:30% 的 `data/bsft2` 原始 CE(防遗忘)。

**训练**(复用 `harpll/train_b_sft.py`,只需换数据目录):

```bash
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# 1) 生成 DAgger 数据(新脚本,GPU 前向 rollout,~40min)
python -m harpll.gen_dagger_sft --root out_k/best --seed 20261113 \
    --src data/t2long2,data/t2long3 --max-states 8 \
    --out data/dagger2

# 2) 渲染成 CoT 行并 SFT(需要一个把 {path, gold 续写} 拼成 CoT 的渲染器)
python -m harpll.train_b_sft --data data/dagger2 --replay-data data/bsft2 \
    --init-root out_k/best --out-root out_n/a_dagger \
    --seed 20261113 --epochs 1 --mix 0.3
```

> **实现提示**:`train_b_sft` 用 `o1_cot.build_rows(..., fmt="cot")`,它按
> `rec["answer"]["actions"]` 渲染完整路径。DAgger 数据要"前缀来自模型、后半段来自 gold",
> 因此最简做法是**生成新的 rec**:`params.start` 改成模型到达的那个状态、
> `answer.actions` 改成 gold 续写、`views.nl` 保留原题面。
> 这样 `build_rows` 不用改。**注意 `struct_id.param_hash` 要唯一**(加后缀),
> 否则可能被去重逻辑吞掉。

**判据(冻结,写进 PREREG 再跑)**:

| 指标 | 阈值 |
|---|---|
| 深带 top1-opt(自己路径) | **≥ 0.90** |
| 深带 greedy | ≥ 0.36 |
| 带内 greedy | ≥ 0.76 |
| 护栏 iid_test | 相对 v8 不掉 >10pp |

**若 top1-opt 提升但 greedy 不动** → 说明是"多解并列"问题(tie-break 不稳),
转去做 §4 的 BFS 门控单列,不再追求 raw。

### B. 格式的零训练试探(30min,便宜,先于重训)

**动机**:若 16pp 落差来自"长上下文里状态读不清",重发摘要会直接见效。

**做法(零训练)**:在 `harpll/t1_value.py` 的 `state_text()` 里加一个**可选开关**,
每 5 步插入一行摘要:

```
第5步: R, 走后位置=(3,7), 距目标曼哈顿=12
第6步: ...
```

用 BEST 直接跑 `t3_eval`(三带 greedy),对比开/关。

- 若**不掉**:说明模型能容忍额外信息 → 做完整重训(新格式训 + 新格式测),~3h;
- 若**大幅掉**:格式改动不兼容,放弃 B,直接进 C 或收尾。

**注意**:这是"改题面表示",等于换任务。若要重训,必须**从 v8 重跑整条链**
(v8 → u100 等价物 → 对齐 SFT → 插值),成本 5–8h,不是 1h。所以先做零训练试探。

### C. MLM-U 多步预测(3h,若 A/B 都不过)

文献 2412.05117 在迷宫任务上,用"每行预测未来 k 步 + 回溯步"胜过更大的 A* 监督模型。
改数据渲染(每行输出 k 步)+ 训练目标不变(仍是 CE)。需要改 `cot_lines` 与 `state_text`。

### D. LoRA r32(1h,便宜)

B2 有 5240 条含深带数据,r16 可能装不下。`inject_lora(r=32, alpha=64)`,
从 v8 重训 A*(耗时)或只对 B 阶段用 r32(快)。注意 `load_model` 有 `r=` 参数,
ckpt 必须匹配 rank。

### E. 若 A–D 全不过 → §5 的 4B

---

## 4. 两条必须分开的报告线(纪律,别混)

| 线 | 定义 | 当前数值 |
|---|---|---|
| **模型能力** | 只用题面,不用符号搜索 | 贪心 0.78/0.66/0.32;共识 0.92/0.84/0.46 |
| **符号搜索上界** | BFS 门控(每步只保留保距动作,模型仅 tie-break) | **1.00** |

**BFS 门控 1.00 是构造性的**:每步距离严格减 1 ⇒ 步数恒等于最短距离 ⇒
任何选择都成功。它证明"BFS 教师完美",**不证明模型强**。任何报告都必须单列,
不得与模型能力并列比较。(项目早期曾差点把它当能力,已在 docs/AB-第三梯队报告 §9
写明引用规则。)

**"重心转到 BFS 门控部署线"的含义**:承认这是**双交付物**——
①有符号环境时,BFS 门控 1.00 可直接部署(模型只 tie-break);
②评价 0.8B 本身时,报告 raw + 共识。
用户如果想"拿到能用的东西",①现在就能交;想"看 0.8B 上限",继续 A–D。

---

## 5. 4B 分叉(仅当 A–D 全不过,或用户明确要求)

**依据**:0.8B 每步上限 0.956 已测得;若 4B 到 0.98,则 45 步单条 0.16→0.40,
共识可望 0.70+。

**做法**(复用现有全部管线,只换 base):
1. 取 Qwen3.5-4B(或同级)HF 权重,`HARP_HF_DIR` 指过去;
2. `inject_lora(r=16, alpha=32)` 不变;
3. 依次跑:T3(GRPO+PBRS)→ 对齐 SFT → B(A* 全轨迹)→ 插值;
4. 评测同一套冻结集与判据。

**成本**:~7h GPU ≈ ¥15(不含数据生成,数据可复用)。

**注意**:4B 的显存占用,`batch`/`micro` 需下调;`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 必开。

---

## 6. 资产清单(精确路径,均在 VPS `/root/harpll_cot_env` 下)

### 6.1 权重

| 名称 | 路径 | 说明 |
|---|---|---|
| **BEST** | `out_k/best/seed20261113/F0/F0_lora.pt` | 当前最优;A/B 的起点 |
| B(a06) | `out_k/b_a06/seed20261113/F0/F0_lora.pt` | 熵 0.39,未插值 |
| B2(a06,bsft2) | `out_m/b2/seed20261113/F0/F0_lora.pt` | M 轮 |
| β=0.6(M) | `out_m/beta60/seed20261113/F0/F0_lora.pt` | M 轮最佳带内 |
| a06 | `out_j/seed20261113/F0/F0_lora.pt` | J 轮插值 |
| u100 | `out_g1/seed20261113/F0/F0_lora.pt` | T3 RL 延长跑 |
| H2b | `out_h/seed20261113/F0/F0_lora.pt` | 对齐 SFT |
| v8 | `out_v8/seed20261113/F0/F0_lora.pt` | 基座 |
| F1 三 seed | `out_f1/seed{20261114,20261115}/F0/` | s14/s15 的 u100 |

### 6.2 数据

| 名称 | 路径 | 内容 |
|---|---|---|
| pilot_v8 | `data/pilot_v8` | train 3168,md5 `493ca5eb…`;**冻结,勿改** |
| t2long | `data/t2long` | 600 题 16–30 |
| t2long2 | `data/t2long2` | 600 题 31–40 |
| **t2long3** | `data/t2long3` | **110 题 41–49**(M 轮新生成) |
| bsft | `data/bsft` | 4800 条(16–40 的 A* + 截断) |
| **bsft2** | `data/bsft2` | **5240 条**(含 41–49) |
| ood_len2 / ood_len3 | `data/ood_len2` / `data/ood_len3` | 冻结评测集,各 50 |

### 6.3 脚本(`harpll/`)

| 脚本 | 用途 |
|---|---|
| `t1_value.py` | **T1Env(符号环境)、state_text(渲染)、model_action_probs**;改格式改这里 |
| `t1_path.py` | 题目生成与 BFS:`gen/bucket`、`bfs_dist`、`canonical_path`、`to_structure` |
| `train_t3_grpo.py` | GRPO + PBRS;含 `eval_greedy` / `eval_passk` / `batch_logits` |
| `train_b_sft.py` | **A* 全轨迹 SFT**(本轮 A 复用) |
| `gen_b_suffix.py` | 后缀截断增广 |
| `gen_t2long3.py` | 41–50 训练题合成(慢,corridor 需 7万+ 次尝试) |
| `sample_pool.py` | k 条采样存池(供共识/覆盖分析) |
| `consensus_eval.py` | minlen/cluster/stepmaj 共识 |
| `pool_stats.py` | 从池算 pass@k / 可达题数 |
| `d_prime.py` | oracle 前缀比例扫描(测每步正确率) |
| `failure_modes.py` | 失败模式 + 覆盖通路判据 |
| `t2l_interp.py` | 权重插值扫描(`--v8/--pref/--alphas/--specs`) |
| `t3_eval.py` | 三带 greedy(+`--passk`) |
| `s0_diag.py` | CoT 双口径(strict/step-grounded)pass@64;`--root` 可指向任意 ckpt |
| `cot_eval_extra.py` | 护栏(iid_val/iid_test/ood_comp/cf) |

### 6.4 备份(sj-fs)

`/root/sj-fs/backup_YYYYMMDD/`。已有:`history_finals_20261123.tar.gz`(1.24G,356 条目)、
`s0_s1a_1124`、`t0_t2l_1125`、`t3_grpo_1128`、`f_round_1129`、`g_round_1129`、
`h_round_1129`、`k_round`、`l_round`、`m_round`(33 条目,md5 `0e6460f2…`)。
本地镜像:`out/*_readouts/`。

---

## 7. 工具链手册(所有坑都在这)

### 7.1 开关机(网页控制台)

浏览器(项目内 browser-use)打开
`https://www.suanjiayun.com/container/#/instanceMine`,定位卡片
`.dataBox` 且 `hasText: "RiKliGYb"`。

**开机(要 GPU)**:卡片内文本「立即开机」→ DOM 触发 → 弹窗「确 定」。
**无卡开机(纯 CPU/取数据,¥0.01/h)**:卡片「更多」→ 菜单项「无显卡开机」→「确 定」。
**关机**:卡片「立即关机」→ 弹窗「确 定」。

> **坑 1**:页面状态常滞留在「开机中/运行中」。**点击后必须 `tab.reload()` 再读**,
> 若仍显示「运行中」,说明第一次没生效,需再点一次。
> **坑 2**:坐标点击(`cua.click`)不可靠(布局会变、截图有缩放)。
> **用 DOM 触发**:`locator.getByText("立即关机",{exact:true}).first().evaluate(el => el.click())`,
> 弹窗用 `dialog.getByText("确 定").first().evaluate(el => el.click())`。
> **坑 3**:关机弹窗标题可能显示「实例开机」(组件复用),看正文「关机后GPU资源…」即可。

### 7.2 SSH 执行

```bash
MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL="*" python vps/vps_run.py --timeout 280 "cmd1" "cmd2"
```
- 凭据从 `C:\MyData\Development\ZCode\4090D VPS.txt` 解析,**密码只进内存,不落盘不回显**;
- 会话在菜单选 `0` 进容器;初始 cwd 是 `/`,**每条命令都要 `cd /root/harpll_cot_env &&`**;
- **坑 4**:`--timeout` 上限 600s;轮询用 `sleep 280` 而非更长(否则工具层面超时);
- **坑 5**:SSH 偶发 `Access denied` / `Software caused connection abort`(服务端节流)。
  **等 90–100s 再试**,不要连续重试。后台 chain 用 `nohup` 跑,不受断连影响。
- **坑 6**:`vps_run` 的 stdout 有时会吞输出/串入开机横幅。
  **解法:把结果写文件再用 `vps_download.py` 拉回**。

### 7.3 推送/拉取

```bash
# 推(自动 LF 规范化 + md5 校验)
MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL="*" python vps/push_file.py local_rel_path /root/harpll_cot_env/rel_path
# 拉
MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL="*" python vps/vps_download.py /root/harpll_cot_env/xxx.json out/xxx.json
```
- **坑 7**:`vps_download` 远端路径**必须绝对**(相对路径会报"远端无此文件");
- **坑 8**:推 `.sh` 时行尾会被规范成 LF,不要自己转。

### 7.4 跑训练/评测的固定环境(每次都要设)

```bash
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

- 后台跑:先 `mkdir -p <outdir>`,**再** `nohup bash x.sh > outdir/x.log 2>&1 &`
  (**坑 9**:目录不存在会导致重定向失败,脚本内的 `mkdir` 来不及);
- 完成后 `touch <outdir>/X_DONE`,轮询时检查该标记。

### 7.5 性能与 OOM

- 训练:`micro=8` + FLA 内核可达 4.2× 提速;当前 bsft2/bsft 的 SFT 约 100s/600 步;
- **坑 10**:**评测类任务严禁并行**。3 个 pass@64 同跑会 23.4GB OOM 连环互杀
  (曾导致 f2/u100 t3eval 全部静默失败)。一律串行。
- **坑 11**:`s0_diag` 的 `--out` 会**自动追加 `_T1.0` 后缀**,等文件的脚本别用原名;
- **坑 12**:`t2l_interp`(逐题前向)与 `t3_eval`(批量前向)有 ~2 题 bf16 抖动,
  **跨实现比较不成立**,只在同一实现内比较。

### 7.6 单次评测的成本参考

| 任务 | 时长 |
|---|---|
| `t3_eval` 三带 greedy(无 passk) | ~8 min |
| `t3_eval` 三带 + `--passk 64` | **1.5–2 h** |
| `s0_diag`(CoT, k=64) | ~28 min |
| `cot_eval_extra`(护栏 4 split) | ~20 min |
| `sample_pool` 深带 k=32 | ~40–60 min |
| `d_prime` 4 档 × k=8 | ~30 min |
| B SFT 1 epoch(5240 条) | ~2 min |

---

## 8. 工作纪律(项目一直在用,请遵守)

1. **先预注册再跑**:任何 GPU 实验前写 `docs/PREREG-*-ROUND-*.md`,
   冻结判据、成本、执行序。判据要**同口径可比**(曾因跨 k 比较写错阈值)。
2. **50 题上的点估计不可过度解读**:n=50 时 SE≈5.4pp、95%CI≈±10.7pp。
   声称"提升"需要配对 McNemar(≥6 个净不一致胜)或多 seed。
3. **BFS 门控单列**(§4)。
4. **每次实验后**:结果文档 `docs/*-ROUND-RESULTS-*.md` → HANDOFF 置顶块
   (用 Python 脚本插入,避免 Edit 在全角字符上失败)→ 备份 sj-fs → 拉回本地 → **关机**。
5. **不要改冻结数据**:`data/pilot_v8`(md5 `493ca5eb`)、`data/ood_len2`、`data/ood_len3`。
   新训练数据一律另建目录并全量 dedup。

---

## 9. 最近一次实验的完整读数在哪

| 内容 | 位置 |
|---|---|
| M 轮(负结果) | `docs/M-ROUND-RESULTS-2026-12-02.md` |
| K 轮(机制 + B) | `docs/K-ROUND-RESULTS-2026-11-30.md`(含 §8 L 轮补测) |
| L 轮 | `docs/PREREG-L-ROUND-2026-11-30.md` + K 文档 §8 |
| 剩余缺口与文献 | `docs/REMAINING-GAPS-AND-LITERATURE-2026-11-30.md` |
| 全局交接 | `HANDOFF.md`(置顶块按日期倒序) |

---

## 10. 你接手后的第一件事(建议)

1. 读 `docs/M-ROUND-RESULTS-2026-12-02.md`(最新)+ `HANDOFF.md` 置顶两块;
2. 写 `docs/PREREG-N-ROUND-*.md`:A(DAgger-SFT)+ B(格式零训练试探),含 §3 的判据;
3. 按 §7.1 **正常开机**(A 需要 GPU);
4. 写 `harpll/gen_dagger_sft.py`(§3 A 的伪代码),先在本地 CPU 上小样本冒烟
   (`--limit 2`,用 `data/pilot_v8`,但注意 DAgger 数据是 GPU rollout,冒烟可只用 1 题);
5. 推送 → 跑 → 按判据裁决 → 文档 → 备份 → 关机。

**若用户不想再投 GPU**:直接用 §1.3 的数字定稿,把 §4 的两条报告线写进最终报告即可。
