# PREREGISTRATION §G(2026-11-28 深夜冻结,任何 GPU 实验前)

**依据**:F 轮结果(docs/F-ROUND-RESULTS-2026-11-28.md)+ 定向文献
(RLVR pass@k 行为、延长训练停止准则、跨族保留;见结果文档引注)。

## G.0 问题(承 F 轮)

- **Q1 顶在哪**:熵停机三次截断训练(u100–u200/预算 600),0.78 是否到顶未知。
- **Q2 pass@k 塌缩风险**:RL 特化(熵 0.224→0.076)下,采样覆盖
  (v8: CoT pass@64 strict 0.70 / step 0.84)是否向 pass@1 收敛
  (2504.13837 预言方向);动作级 pass@k 轨迹未测。
- **Q3 跨族保留**:RL 后 T4comp pass@64 是否保住 v8 的 0.70。
- **Q4 报告线**:raw RL(0.72–0.78)与协议 0.80、BFS 门控 1.00 的并列口径。

## G.1 G1:延长跑(s13,熵停机退役)

- **起点**:`out_f2/seed20261113/F0`(F2 的 u200 ckpt,0.76/熵 0.097);
  **ref 恒为 v8**(KL 锚不随起点漂移);AdamW 动量重置(标准做法);
- 配方不变:v2(kl 0.01 + AEnt 熵带 + AEPO 温度门控,H<0.15 → T=1.2);
- **停止(冻结)**:success<0.55;**平台检测**:in-band moving-avg(2)
  连续 3 次 eval 无 ≥0.02 改进且 u≥300 → stop(文献:ScaleRL 2510.13786
  饱和式停止);updates 累计 ≥1000;墙钟 3.5h;**熵/pass@k 只监控不停止**;
- 监控:每 100 updates:**greedy on ood_len AND ood_len3(深带)**+
  **动作级 pass@8(两带,T=1.0)**(文献:2510.15047 探索塌缩先见诸
  深带 pass@k;ProRL 2505.24864 低位能力带才是延长训练的主战场);
  ckpt 每 eval 保存;
- **T4 保护**:现有 20% CE 回放(pilot_v8 全族,含 T4 行)即 RECAP
  (2510.21978)式混合保护;保留损失由 G2 的 t4comp pass@64 实测
  (对照 v8 的 0.70);备用杠杆:pass@k-as-reward(2508.10751)、
  ProRL 参考重置——本轮不启用,记录为预案;
- **判据(冻结)**:
  - 主 = 被选 ckpt(moving-avg(2) ood_len)≥ **0.80** → "超越协议",
    即 0.8B raw 新高;[0.78,0.80) = 平台确认;停滞/回落 = 顶确认;
  - 塌缩判据(文献预言方向,记录非 FAIL):pass@8 相对延长跑起点
    下降 >30% → "覆盖收敛";深带 pass@8 先于带内下降为预期模式
    (2510.15047);
  - 信息:ood_len2/ood_len3 终评;熵轨迹。
- 成本 ~2.5–3h。

## G.2 G2:终评套件(G1 被选 ckpt + F2 ckpt 对照)

1. `t3_eval --passk 64`:三分支 greedy + 动作级 pass@64(T=1.0);
2. `s0_diag --root <ckpt> --temps 1.0 --k 64`:CoT pass@64 双口径
   (strict / step-grounded)对照 v8 的 0.70/0.84;
3. `passk.py --ckpt-name <ckpt> --pools t4comp`:T4 保留对照 0.70;
4. 护栏(cot_eval_extra 4 split)仅对 G1 被选 ckpt。
- 判定口径:Q2 = CoT pass@64 与动作 pass@64 相对 v8/G1 起点的变化方向;
  Q3 = T4comp pass@64 相对 0.70 掉 >10pp 记为保留损失(信息性)。
- 成本 ~1–1.5h(G1 训练期间并行跑 F2 ckpt 部分)。

## G.3 执行序与预算

1. 开机;推代码;G1 启动(训练 ~2.5–3h);
2. 并行:G2 的 F2 ckpt 部分(passk ood_len/t4comp + s0_diag 双口径,~40min);
3. G1 结束:G2 的 G1 ckpt 部分 + 护栏;
4. 备份 sj-fs backup_20261128/g_round_*.tar.gz + 本地 out/g_readouts/;
5. 结果文档 docs/G-ROUND-RESULTS-2026-11-28.md + HANDOFF;关机。
- 总预算 ~4h ≈ ¥8。
