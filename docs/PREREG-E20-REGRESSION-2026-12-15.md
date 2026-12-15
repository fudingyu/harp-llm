# 预注册:E20 2D+D4 主干 LoRA + 四邻距离回归头联合微调 + Margin(2026-12-15)

> 依据:Hydrogen 2026-12-15 正式放行的收官检验 (a) 规格。
> 与前序单变量关系:与 **E18-ce-margin** 同数据、同配方、同 seed;唯一新增 = 四邻距离回归头 +
> λ_d·L_reg,且**回归梯度回传进主干 LoRA**(区别于 E13 的"冻结主干换头")。

## 1. 基座与数据(与 E18-ce-margin 一致)

- 模型 `Qwen3.5-0.8B-hf` + LoRA `r16/α32`
- 数据 `data/mix_M50_d4_g2d`, `--view nl_grid2d`(T2/T4 自动回退 nl)
- 训练 6 epoch、lr 1e-4、warmup 20、ctx 2048、micro 1(accum 8)、episode_order、seed 20261113

## 2. 网络结构与梯度回传

- 在 pred_pos(T1 动作 token 前一位置的末层隐状态 h,已过最终 RMSNorm)上挂
  `reg_head = nn.Linear(h_dim, 4)`(h_dim=1024),输出通道严格按 ("U","D","L","R");直接吃 `h.float()`,
  **不做均值方差标准化**。
- `reg_head` 与 LoRA 参数一起放进同一个 `AdamW(lr=1e-4)`(梯度回传进主干)。
- 保存 `F0_lora.pt` 与 `F0_reg_head.pt`(state_dict + dim + mode='reg',无 mu/std)。

## 3. 目标与总损失

- 回归目标(全部 T1 动作位置):对每个合法动作 a∈A_legal(s):
  `ΔD(s,a) = D(δ(s,a)) − D(s)`(env.bfs 到终点距离;最优 −1、绕步 ≥+1;不可达取 12.0;
  clamp(−2.0, 12.0);非法动作 mask=0)。
- 主损失/Margin 同 E18-ce-margin(`use_soft=False`,γ=2.0,λ_m=0.5);
  `L_reg = ((pred − tgt)**2 * legal_mask).sum() / legal_mask.sum().clamp(min=1)`;
  总损失 `L = CE_mean_per_token + 0.5·L_margin + 0.2·L_reg`(λ_d=0.2)。

## 4. 本地零 GPU 自检(已过,`python -m harpll.train_e20_reg --selftest`)

- gold 步上 ΔD == −1:1266/1266(100%);star 集合 == {mask=1 且 ΔD=−1} 全一致;
- 合成前向/反向:h 与 reg_head 都拿到非零梯度;L_reg 数值与手算一致;
- 评测 prompt 对齐:无尾空格的 `state_text(...)+"第k步:"` 与训练 pred_pos 前缀逐 token 相同
  (带尾空格 prompt = 前缀 + [220])⇒ `_e12_rollout --head-hidden pre` 取同一隐状态。

## 5. 评测(两套读出头 × 三套朝向,均零 Oracle)

- 过 3 题冒烟闸门后,同一个联合训练权重分别测:
  1) **LM 头**:orig / rot180 / rotfliph(`--view nl_grid2d --rule none`,`--tag e20_lm_*`)
  2) **Δ̂ argmin 头**:orig / rot180 / rotfliph(`--head F0_reg_head.pt --head-mode reg --head-hidden pre`,
     `--tag e20_reg_*`)
- 另附跑 `q_f`(deep,LM 头,`_e11_loop_eval.py --no-loop`)对照 E11-v2 基线 91.1%。

## 6. 冻结判据(Hydrogen 原文)

- **突破线**:任一读出头在原始深带 **≥ 22/50**(同时超越 E17=14 与 M50r=21)、
  非门类 **corridor+rooms ≥ 6/34**、带内守门 **≥ 27/50**、旋转深带 **≥ orig − 5**。
- **否则(≤ 21/50)**:彻底关闭单步前向 0.6B–0.8B 改造线,正式按 **(c)** 完整收官
  (路线 A:gaptie 50/46/47 + live 50/50/50;纯模型两档:E18-ce-margin 与 M50r)。
- 收尾三件套:全部 JSON 与日志回传本地 → 备份权重与产物到 `/root/sj-fs/e20/` →
  算家云控制台点关机并确认「已关机 / 已暂停计费」。

## 7. 产物

- 权重 `out_e20/R/seed20261113/F0/F0_lora.pt` + `F0_reg_head.pt`;日志 `out_e20_train.log`
- 评测 `out_calib/e12_e20_{lm,reg}_{orig,rot180,rotfliph}_{in,mid,deep}.json`
  + `out_calib/e11_e20qf_qf_deep_K1.json` + `out_calib/e20_smoke.txt`

## 8. 结果(跑完填写)

**已填(2026-12-15 16:51)**:完整文档 `docs/RESULTS-E20-2026-12-15.md`。

- 三带 × 三朝向(in/mid/deep):
  - **LM 头**:orig 29/24/17;rot180 28/24/16;rotfliph 27/22/18。
  - **Δ̂ argmin 头**:orig 32/26/16;rot180 26/25/19;rotfliph 26/26/18。
- **突破线(任一读出头 orig deep ≥22 + 非门类 ≥6/34 + in ≥27 + 旋转不降>5):未达**
  (LM deep 17、非门类 1/34;regΔ deep 16、非门类 1/34)→ 按 Hydrogen 裁定关闭单步前向改造线,进入 (c) 收线。
- vs E17:LM deep 14→17(3:0,p=.25);regΔ deep 14→16(p=.63)。
- vs E18-ce-margin:LM in 34→29(4:9,p=.27)、deep 17→17;regΔ in→32、deep→16;均无显著提升。
- q_f(deep,LM,修复版脚本)= 1232/1288 = **95.65%**(旧 E11-v2 的 91.07% 是错位前缀口径,不可直接比)。
- 权重 md5:F0_lora `e9658c90400d18c8de2e464a3e175dfe`,F0_reg_head `84cf1cd19c75763bb8362972c27a0e88`;
  备份 `/root/sj-fs/e20/`。
