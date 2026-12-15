# 实验方案:绕行机制的三级验证(实验 5/6/7)

> 依据:`docs/ROUTE-ANALYSIS-2026-12-03.md` 的线路排序。
> 预注册时间:2026-12-03,**在任何训练/评测读数产生之前**。
> 本文件冻结判据;若要改判据必须新开一轮并写明原因。

## 0. 为什么先诊断再训练

绕行机制给了可证伪的靶子,但"绕行错"有两种成因,干预方向相反:

| 成因 | 含义 | 该做什么 |
|---|---|---|
| **(a) 能力层** | 即便给 gold 前缀,续写也续不对 | 改数据/架构;加数据(实验 4)预期收益低 |
| **(b) 数据层** | 没练过"连续绕行",但能力在 | 加数据(实验 4)或加权(实验 7)有效 |

**实验 5 和 6 合起来只要 35 分钟(零训练),就能判定是 (a) 还是 (b)。**
这比直接花 70 分钟跑实验 4 更省,也避免"跑完才知道方向错"。

## 1. 实验 5:D′ 按绕行步分层

| 项 | 值 |
|---|---|
| 编号 | 实验 5 |
| 代码 | `harpll/d_prime_strat.py`(新建,已本地干跑:40/50 题可配对) |
| 输入 | BEST `out_k/best` + 深带 `data/ood_len3` |
| 做法 | 每题枚举 gold 路径上所有切断点,分"绕行步之后"与"非绕行步之后",按 prefix 长度最近邻配对;k=8,T=1.0 |
| 读数 | `q_detour`、`q_normal`(各自按剩余步数折算每步正确率) |
| **主判据** | `q_detour ≤ q_normal − 0.05` ⇒ **CAPABILITY**(能力层);否则 **DATA_COVERAGE**(数据层) |
| 辅助 | `n_detour_lower` vs `n_detour_higher`(题内配对符号检验) |
| 成本 | ~15 min(GPU) |

**为什么配对**:同一题内比较,消除题级异质性(§3.3 已证边际乘积高估,存在 frailty)。
**为什么按剩余步数折算**:不同切断点剩余步数不同,直接比成功率会被长度混杂。

## 2. 实验 6:pass@k 按绕行步数分组

| 项 | 值 |
|---|---|
| 编号 | 实验 6 |
| 代码 | `harpll/passk_strat.py`(新建,消费 `harpll/passk.py` 的既有输出) |
| 输入 | 先用 `passk.py` 对深带采 k=64(T=1.0),再用本脚本分组 |
| 做法 | 按每题绕行步数分 {0} / {1} / {≥2},各组重算 pass@k |
| **主判据** | 绕行组 `pass@64 ≥ 0.5` ⇒ 能力在分布里(**解码侧有救**);`≤ 0.2` ⇒ 必须改数据/架构 |
| 成本 | 采样 ~20 min + 分析 <1 min |

**为什么能离线分组**:pass@k 的无偏估计量只依赖 (n, c),不需重新采样。

## 3. 实验 7:步级 loss 加权

| 项 | 值 |
|---|---|
| 编号 | 实验 7 |
| 代码 | `harpll/train_wdet.py`(新建,已本地验证:629 个加权 token 精确匹配普查的 629 个绕行步,抽检 200 题零错位) |
| 做法 | 逐 token CE,绕行步的**动作字母 token** 权重 = w,其余 1.0 |
| 档位 | w=5(主),若阳性再扫 w∈{3,10} |
| 配方 | 12 ep / lr 1e-4 / bs 1 / 从基座零初始化(与 BEST 同 seed,唯一变量=加权) |
| **主判据** | 绕行步 hazard **≤15%**(现 25%) |
| **护栏** | 带内 success ≥0.57(现 0.60);非绕行步 hazard 不升超 1pp |
| 成本 | ~55 min |

**为什么只加权动作字母**:不加权整行,避免把"走后位置"的数值也加权,
否则会把"绕行"与"坐标记忆"混在一起。

## 4. 实验 4(已就绪)的角色调整

数据已生成(`data/pilot_v8d`)。**根据实验 5/6 的结论决定它的优先级**:

| 实验 5/6 结论 | 实验 4 的处理 |
|---|---|
| 两者都指向 **DATA_COVERAGE** | 实验 4 升为**主攻**,立即跑 |
| 实验 5 指向 CAPABILITY 但实验 6 pass@64 高 | 实验 4 降级;**实验 7(加权)+ 解码侧重排**优先 |
| 两者都指向 **CAPABILITY** | 实验 4 **暂缓**,直接做实验 7 与架构线 |

## 5. 执行顺序与成本

| 序 | 实验 | 成本 | 累计 |
|---|---|---|---|
| 1 | 实验 5(D′ 分层) | 15 min | 15 min |
| 2 | 实验 6(采样 + 分组) | 20 min | 35 min |
| 3 | **决策点**:按 §4 选路 | — | — |
| 4 | 实验 4 或 7 | 55–70 min | ~105 min |

**总卡时 ~105 min ≈ ¥4**(不含开机)。

## 6. 判定纪律

1. **实验 5/6 的结论必须先落盘再决定下一步**,不允许"边跑边改判据"。
2. 若实验 5 与实验 6 结论**冲突**(一个说能力层、一个说数据层),
   以**实验 6 为准** —— 它测的是"从头采样能否覆盖",更贴近真实部署条件;
   实验 5 的 gold 前缀是理想化条件。
3. 所有数字用 `hazard` / `success` / `pass@k`,**不用 `top1_opt`**(它是局部口径,§1 已证)。

## 7. 编号账(AGENTS.md §3)

| 编号 | 用途 | 状态 |
|---|---|---|
| 实验 1 | B-2 相对索引 | FAIL |
| 实验 2 | 位置抖动 | FAIL 且反向 |
| 实验 3 | A 收窄(no-revisit + 在线 best_len) | **CANCELLED**(K 轮 K0 定案) |
| 实验 4 | 绕行步定向增广 | 数据就绪,待跑 |
| **实验 5** | **D′ 按绕行分层** | **本轮新增** |
| **实验 6** | **pass@k 按绕行分组** | **本轮新增** |
| **实验 7** | **步级 loss 加权** | **本轮新增** |
| — | student-prefix teacher 变体 | **关闭**(已验证与 DAgger 等价) |

## 8. 复现命令

```bash
# 实验 5:D′ 分层(15 min)
python -m harpll.d_prime_strat --root out_k/best --seed 20261113 \
    --data data/ood_len3 --split ood_len3 --k 8 \
    --out out_d5/detour_strat.json

# 实验 6:先采样再分组(20 min)
python -m harpll.passk --data data/ood_len3 --ckpt-name out_k/best \
    --seed 20261113 --k 64 --pools ood_len --out out_d5/passk_oodlen3.json
python -m harpll.passk_strat --passk out_d5/passk_oodlen3.json \
    --pool ood_len --data data/ood_len3 --split ood_len3 \
    --out out_d5/passk_strat.json

# 实验 7:加权训练(55 min)
python -m harpll.train_wdet --data data/pilot_v8 --out-root out_d5/w5 \
    --seed 20261113 --epochs 12 --lr 1e-4 --w 5
python -m harpll.t3_eval --root out_d5/w5 --seed 20261113 \
    --out out_d5/w5_t3.json
python -m harpll.derail_probe --root out_d5/w5 --seed 20261113 \
    --data data/ood_len3 --split ood_len3 --out out_d5/w5_derail.json
python -m harpll.geo_attrib out_d5/w5_derail.json data/ood_len3/samples.jsonl
```

⚠ `passk.py` 的 `--ckpt-name` 走它自己的 `load_model`(按根目录名),
需确认 `out_k/best` 是否在该通路的可接受格式内;若不兼容,用
`harpll/derail_probe.py` 的同款 `load_model` 路径,或加 `--lora-rank 16`。
**这一条需在跑之前先在 VPS 上 smoke 一题验证。**
