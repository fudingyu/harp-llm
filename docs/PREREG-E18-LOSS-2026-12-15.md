# 预注册:E18 损失改造(并列最优软目标 + 成对 margin,2026-12-15)

> 依据:Hydrogen Q3 原文(2026-12-15 收到)。
> 性质:两个臂,各一次训练(6 轮,约 1.2h/臂),同数据、同视角、同配方,只换损失。
> 前置:对照 = E17(2D+D4,纯单热 CE)。

## 1. 问题

在 2D 网格表征基座(E17:2D+D4,纯单热 CE)上,把动作 token 位置的损失从 one-hot CE 换成
①并列最优均匀软目标(A* 平分);②再加上全状态成对 hinge margin(γ=2.0, λ_m=0.5)。
问:深带会不会动?带内会不会掉?

## 2. 损失规格(按 Hydrogen Q3 原文落地)

记 A*(s) = {合法动作 a : bfs(δ(s,a)) = bfs(s) − 1},A_bad = 合法 \ A*;
z_a = 动作 token(" U"/" D"/" L"/" R")在 `第k步: ` 后的词表 logits
(在预测位置 = 动作 token 前一位置的隐状态上取)。

- **软目标**(在动作 token 位置):
  `L_soft(s) = −(1/|A*|) Σ_{a∈A*} log softmax_vocab(z)[a]`
  ——「全词表目标仅在 A* 上平分」口径(Hydrogen 给的二选一),与现单热 CE 仅差目标分布。
- **Margin**(全状态、所有合法非最优动作;等权,不放大诱饵):
  `L_margin(s) = 1/(|A*||A_bad|) Σ_{a*∈A*, a−∈A_bad} max(0, γ − (z_a* − z_a−))`, γ=2.0
- **总损失**:
  `loss = CE_mean_per_token + λ_m · mean_{动作位置}(L_margin(s))`, λ_m = 0.5
  `CE_mean_per_token` = 完成区全部 token 上的平均(动作位置用 L_soft,其余位置照旧 one-hot CE;
  分母不变、无位置加权)。
- 两臂:**soft 臂** λ_m=0(只换软目标);**margin 臂** λ_m=0.5。
- 定位:offset_mapping(同 `harpll/soft_target.py` / train_wdet 框架);本地自检 494/494 步对齐。

## 3. 对照与配方

- 对照 = **E17**(同数据 `mix_M50_d4_g2d`、同 view `nl_grid2d`、同 recipe、纯单热 CE 6 轮)。
- 配方逐项同 E17:Qwen3.5-0.8B + LoRA r16 α32,lr 1e-4,warmup 20,6 ep,ctx 2048,
  micro 1(accum 8),episode_order,seed 20261113。
- 评测:`data/e17_eval_orig` 三带(各 50),`_e12_rollout.py --rule none --view nl_grid2d`。
- 冒烟闸门(跑 3 题)先过(硬规矩)。

## 4. 判据(冻结)

主指标:深带解题数(自由运行,精确最优长度)。

1. **候选冠军**:任一臂 深带 ≥ E17深带 + 5 → 进候选(按 Q4 ±3 噪声线,+5 为显著门槛)。
2. **带内守门**:带内不得比 E17 低 >2pp(50 题 = 最多 1 题)。
3. **早偏判定**:若带内跌 >2pp 且 `first_err_step` 中位提前 → 早偏退化,该臂判负。
   `first_err_step` = 该题第一个非最优/非法动作的步号(0-based),在"有错题的题"上取中位。
4. **归因**:E18-soft vs E17 = 软目标单独效应;E18-margin vs E18-soft = margin 增量。
5. **全败**:两臂都不过 ⇒ 损失改造线在 2D+D4 / 6ep 预算下判负,转 E11-v2。

## 5. 不做的事

- 不调 λ_m / γ 网格(先按 Hydrogen 定值 0.5 / 2.0 跑一轮)。
- 不做位置加权(实验 7 已证伪)。
- 不改数据/视角/超参(保持对 E17 单变量)。

## 6. 产物与收尾

- 权重 `out_e18/{soft,margin}/seed20261113/F0/`;日志 `out_e18_{soft,margin}.log`
- 评测 `out_calib/e12_e18{soft,margin}_{in,mid,deep}.json`
- 收尾:回传 JSON → 备份 `/root/sj-fs/e18/` → 关机确认。

## 7. 结果(跑完填写)

**已填(2026-12-15 06:02)**:完整文档 `docs/RESULTS-E18-2026-12-15.md`。

| 带 | E17 纯CE | E18-soft(λ_m=0) | E18-margin(λ_m=0.5) |
|---|---:|---:|---:|
| 带内 | 28 | 23 | **34** |
| 中带 | 22 | 9 | **25** |
| 深带 | 14 | 14 | **18** |

- soft 臂:带内守门 **FAIL**(28→23,−10pp),中带 22→9(p=.0024),深带 14=14;
  first_err 中位不提前(11/20/23)→ 非早偏,整体变差 ⇒ 判负。
- margin 臂:带内守门 PASS(34);深带 18 = E17+4 < +5 门槛(配对 5:1,p=.219)→ **候选冠军未达**;
  但三带全升、走满 120 步减半(in 11→2,mid 19→8,deep 33→28)、中带门类 7/16→15/16;
  ⇒ 记"margin 方向有正信号、量级不足"。
- 归因:soft vs E17 = 软目标单独效应(有害);margin vs soft = margin 增量(in +11/mid +16/deep +4)。
- 两臂均未过候选门槛 ⇒ 按 §4-5 损失改造线在本设置下未判胜;转 E11-v2(06:07 启动)。
- 产物:`out_calib/e12_e18{soft,margin}_{in,mid,deep}.json`;备份 `/root/sj-fs/e18/`
  (soft_lora.pt md5 e14279da…,margin_lora.pt md5 5094de18…)。
