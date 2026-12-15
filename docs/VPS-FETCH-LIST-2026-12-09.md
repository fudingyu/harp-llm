# N 轮 VPS 取数清单(2026-12-09)

> 用途:无显卡开机后,按此清单回传本地。优先级从高到低。

## P0 — 逐题 JSON(体积小,是唯一不可再生的数据)

| 远端路径 | 本地目标 | 说明 |
|---|---|---|
| `/root/harpll_cot_env/out_m50r/n4_factorial.json` | `out_calib/n4_factorial.json` | 2×2 四臂逐题 |
| `/root/harpll_cot_env/out_m50r/n4_A_old_noban.json` | `out_calib/n4_A.json` | A 臂单跑(冗余) |
| `/root/harpll_cot_env/out_m50r/n5_deep.json` | `out_calib/n5_deep.json` | tau 扫描深带 |
| `/root/harpll_cot_env/out_m50r/n5_deep_hi.json` | `out_calib/n5_deep_hi.json` | tau 0.5/0.67 |
| `/root/harpll_cot_env/out_m50r/n5_deep_old.json` | `out_calib/n5_deep_old.json` | 后门控全禁(深带) |
| `/root/harpll_cot_env/out_m50r/n5_in.json` | `out_calib/n5_in.json` | tau 扫描带内 |
| `/root/harpll_cot_env/out_m50r/n5_in1.json` | `out_calib/n5_in1.json` | 带内 tau=1.0 |
| `/root/harpll_cot_env/out_m50r/n5_in_old.json` | `out_calib/n5_in_old.json` | 带内全 tau(正确打分) |
| `/root/harpll_cot_env/out_m50r/n5_all.json` | `out_calib/n5_all.json` | 若存在 |
| `/root/harpll_cot_env/out_calib/deep_m50r_nv.json` | `out_calib/deep_m50r_nv.json` | M50r gate_nv |
| `/root/harpll_cot_env/out_calib/deep_m50r.json` | `out_calib/deep_m50r.json` | M50r free/protocol |

## P1 — 日志(文本,体积小)

| 远端路径 | 说明 |
|---|---|
| `/root/harpll_cot_env/out_m50r/deep3.log` | 三臂同题对照(§15) |
| `/root/harpll_cot_env/out_m50r/n4.log` | 四臂日志 |
| `/root/harpll_cot_env/out_m50r/deep.log` | M50r free/protocol |
| `/root/harpll_cot_env/out_m50r/deep_nv.log` | M50r gate_nv |
| `/root/harpll_cot_env/out_m50r/deep_route.log` | 模板路由 |
| `/root/harpll_cot_env/out_m50r/train.log` | M50r 训练日志 |

## P2 — 权重(体积大,可选)

`/root/harpll_cot_env/out_m50r/R/seed20261113/F0/F0_lora_ep{1..6}.pt` 与 `F0_lora.pt`

- 每个约 37MB,gzip 后 34MB,24KB/块 ⇒ 每文件 1500+ 往返,**不可行**。
- **若需要,应在 VPS 上先转 fp16**(18.8MB)再传,或直接在 VPS 上继续用它做实验。
- **本轮结论:不传权重。** 需要重测时在 VPS 上跑。

## 执行顺序

1. 无显卡开机 → 确认 SSH 通
2. 一条命令核验全部 P0/P1 是否存在:
   ```bash
   cd /root/harpll_cot_env && ls -la out_m50r/*.json out_calib/*.json out_m50r/*.log 2>&1
   ```
3. 逐个 `python vps_download.py <remote> <local>`
4. **关机**(无显卡开机也计费,只是不计 GPU)

## 纪律

见 `feedback-vps-closeout`:回传 → 备份 sj-fs → 关机,三步缺一不得标 completed。
