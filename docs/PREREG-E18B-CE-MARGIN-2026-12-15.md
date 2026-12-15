# 预注册:E18-ce-margin(纯 one-hot CE + 成对 margin,2026-12-15)

> 依据:Hydrogen 对 E18 结果的第 2 条裁定(2026-12-15)。
> 问:soft 目标单独有害、soft+margin 三带全升——margin 到底是真增益,还是"soft 拖后腿"里的修复?
> 这一臂把 soft 去掉:**纯 one-hot CE(同 E17)+ 成对 margin**;并顺带测旋转两套朝向确认等变。
> 顺序:不打断 E11-v2,也不插队挡 E19;**排在 E19 之后**。

## 1. 配方

- 同 E17/E18:Qwen3.5-0.8B + LoRA r16 α32;data `mix_M50_d4_g2d`,view `nl_grid2d`;
  6 ep,ctx 2048,micro 1,seed 20261113。
- 损失:动作位置用**原 one-hot CE(gold 动作,同 E17)**,再加成对 margin(γ=2.0,λ_m=0.5):
  `L = CE_mean_per_token + λ_m · mean_{动作位置}(L_margin)`,
  `L_margin(s) = 1/(|A*||A_bad|) Σ_{a*∈A*, a-∈legal\A*} max(0, γ − (z_a* − z_a−))`。
- 实现开关:`harpll/train_e18_soft.py --soft-target 0 --margin-lambda 0.5 --margin-gamma 2.0`
  (仅当 `--soft-target 0` 时才不改动作位置 CE)。
- 对照 = **E17**(纯单热 CE,同数据)。

## 2. 判据(冻结,沿用 E18 预注册 §4 同一口径)

- **主判据**:深带 ≥ E17+5(19)→ 候选冠军。
- **带内守门**:in ≥ E17−1(27)。
- **早偏**:带内跌 >2pp 且 first_err_step 中位提前 → 早偏退化。
- **归因**:E18-ce-margin vs E17 = margin 在纯 CE 上的净效应(没有软目标混淆);
  E18-ce-margin vs E18-margin = 软目标的代价。
- **顺带等变检查**:rot180 / rotfliph 两套朝向(与 E17 同两套题面);旋转深带不归零。

## 3. 不做

- 不调 λ/γ 网格;不做多 seed;不改其他超参。

## 4. 产物与收尾

- 权重 `out_e18/cemargin/seed20261113/F0/F0_lora.pt`;日志 `out_e18_cemargin.log`
- 评测 `out_calib/e12_e18cemargin_{in,mid,deep}.json`、
  `out_calib/e12_e18cemargin_rot180_{in,mid,deep}.json`、
  `out_calib/e12_e18cemargin_rotfliph_{in,mid,deep}.json`
- 收尾:回传 → 备份 `/root/sj-fs/e18ce/` → 关机确认(全部队列完了)

## 5. 结果(跑完填写)

**已填(2026-12-15 13:19)**:完整文档 `docs/RESULTS-E18B-CE-MARGIN-2026-12-15.md`。

- 三套朝向:原始 **34/24/17**;旋转180 **35/22/17**;上下翻转 **30/27/19**(in/mid/deep)。
  对照 E17:28/22/14、20/13/17、26/23/18。
- 主判据(深带 ≥ E17+5=19):**17,未达** → 按 Hydrogen §6 预置判词落 **14–18 档**:
  "margin 方向有正信号、深带量级不足"(不判胜)。
- 带内守门 PASS(34 ≥ 27);等变:旋转深带 17 / 19(orig 17),不归零。
- vs E17:in 28→34(11:5,p=.21);mid 22→24(p=.83);deep 14→17(3:0,p=.25)。
  rot180 in 20→35(17:2,**p=.0007**)⇒ margin 抹平了朝向不对称。
- vs E18-margin(soft+margin):34/24/17 vs 34/25/18,三带 p 全=1 ⇒ 去软目标无差。
- 深带模板:gate 三朝向全 16/16;corridor 0–2/17、rooms 1/17。
- 收尾:9 JSON 回传、备份 `/root/sj-fs/e18ce/`(F0_lora.pt md5 62af0547…)。

## 6. Hydrogen 预置判词(冻结于结果前,2026-12-15 12:2x)

| 深带结果 | 裁定与动作 |
|---|---|
| **≥ 19**(且带内守门 ≥27、旋转不归零) | 计为"通过预注册主判据"。补 seed 条件两档:若仅 **19–21**(未超 M50r 21 或非门类 ≤5/34)**暂不补 seed**,优先在其上叠 (a) 联 合回归头冲 25+;**仅当深带 ≥22/50(双超 E17 与 M50r,且非门类 ≥6/34)** 才立刻补 2 个 seed 做 3-seed 确认 |
| **14–18**(带内守门 PASS、旋转不归零) | 记"margin 方向有正信号(防振荡/带内中带改善),但深带量级不足"(不判胜);若继续冲纯模型深带 → (a) 2D+D4 联合回归头微调;否则 (c) 收口 |
| **≤ 13**(或带内 <27、或旋转归零) | 判负;回退保留 E17 为 2D+D4 基线,停止纯单步损失微调 |

**后续候选规格(若 ce-margin 不过线,Hydrogen 已定)**:

- **(a) 2D+D4 主干 LoRA + 四邻距离回归头联合微调(+ Margin)**:允许距离回归梯度回传进主干(区别于 E13 冻结主干换头);
  仅对 T1 样本、动作预测位置(pred_pos)的末层隐状态 h 接 `Linear(dim,4)->Δ̂`(U/D/L/R);
  回归目标 **ΔD = D(δ(s,a)) − D(s)**(合法最优 −1、绕步 ≥+1,`clamp(-2,12)`,非法动作 mask 掉;不回归绝对 D);
  损失 `L = CE_mean_per_token + 0.5·L_margin + λ_d·MSE_legal(Δ̂,ΔD)`,**λ_d=0.2**;
  判据:自由运行深带解题数(LM 头与 Δ̂ argmin 头各自独立评测,均无 oracle)**≥22/50** 才算实质突破,同时报 q_f。
- **(b) 路线 B(先显式写出四邻距离锚点再选动作)**:仅在 (a) 仍无效且决定再投 ~3h 算力时启动;
  训练用求解器真值监督生成 `四邻D: U=...,D=...,L=...,R=... -> 动作: ...`;推理 100% 模型自回归生成锚点(无外部表/BFS);
  判分仍要求走到终点且步数恰为最优;计入纯模型能力线;深带目标 ≥26/50。
- **(c) 最终收口口径**:路线 A(系统线,含 oracle)= 静态单表 gaptie 50/46/47 + live 50/50/50;
  纯模型线分两档:1D 单朝向 M50r = 32/18/21;四向等变 2D 基座取 E17/E18-margin/E18-ce-margin 中三朝向均稳健的最佳权重。

**口径确认**:2D 保留收益(带内 19→28 p=.035;q_f 87.4%→91.1%)记为"短/中程局部拓扑与单步 forced 判别收益";
旋转集 orig/rot180/rotfliph 三套接受;`batch_loss(use_soft=False)` 与 `_e18ce_read.py` 已复核(Δ 符号已按 Hydrogen 指正修正)。
