# E22 结果: LM 头读出位置对齐复核(零训练, 2026-12-16)

> 预注册:`docs/PREREG-E22-READOUT-ALIGN-2026-12-16.md`
> 权重:E18-ce-margin(`out_e18/cemargin`)与 E20-LM(`out_e20/R`),seed 20261113,F0
> 数据:`data/e17_eval_orig`,深带(ood_len3,n=50),`--view nl_grid2d`
> 实例 24HZXrIa(容器 9a811f1c01d5),`_run_realign_check.sh` 13:34:01 启动 → 13:52:58 `[realign] ALLDONE`

---

## 1. 背景与改了什么

- 审查发现 `harpll/t1_value.model_action_probs` 的 prompt 末尾带尾空格(`第k步: `):
  Qwen3.5 BPE 下训练文本 `第k步: D` = `:` + 合并 token ` D`(414),序列中无独立空格 token 220;
  旧函数把 220 喂给模型后读其后的 hidden 再在 ` D` 等 token 上取 softmax ⇒ 与训练 pred_pos 错位一位。
- 修复(分支 `fix/lm-readout-token-align`,commit `c537ec0` / `42b2c3c`):
  - `model_action_probs(..., align=False)` 新增可选对齐开关(默认旧口径,不改历史脚本);
  - `_e12_rollout.py --lm-hidden {last,pre}`(pre = prompt 无尾空格,末 token 为 `:`)+ JSON 加 `head_hidden`/`lm_hidden`;
  - `o1_cot.py` DAgger 完成区掩码 off-by-one 修复;
  - `tests/test_invariants.py` 新增 `_BPEStubTokenizer` + 3 条单测(28/28 pytest)。

## 2. 结果(深带 50 题,精确最优长度判分)

| 权重 | 旧口径 `--lm-hidden last` | 对齐口径 `--lm-hidden pre` | 配对(last 对 / last 错) | McNemar p | 步数合计(last/pre) |
|---|---:|---:|---:|---:|---:|
| E18-ce-margin | **17/50** | **18/50** | 0 / 1 | 1.0000 | 4434 / 4442 |
| E20-LM | **17/50** | **15/50** | 2 / 0 | 0.5000 | 4243 / 4498 |

- `last` 列复现历史读数(E18-ce-margin orig deep 17;E20-LM orig deep 17)⇒ 旧口径执行无误。
- 对齐口径下:E18-ce-margin +1 题(不显著),E20-LM −2 题(不显著)。

## 3. 判定(按预注册 §4)

预注册判定:**pre ≤ last + 2 题(McNemar p ≥ 0.05)** → 旧口径未显著压低深带读数 →
维持原结论(E18-ce-margin orig deep 17、E20-LM orig deep 17;E20 后"单步前向 0.6B–0.8B 改造线关闭"
结论不变),仅记口径备注。

⇒ **P0 是真实的 token 语义错位,但对深带解题数的影响可以忽略**(两套权重一正一负,均不显著)。

## 4. 局限

- 只按预注册跑了深带,未重跑 in/mid。
- q_f(E11/E11-v2/E20)同样走旧口径 `model_action_probs`;本次未复测 q_f 对齐口径读数
- 深层诊断(锚点/step-level 分布)未另存,只取自由的 free 列表(JSON 已回传:4 个 `out_calib/e12_*_realign_{last,pre}_deep.json`)

## 5. 产物

- 本地:`out_calib/e12_{e18cemargin,e20lm}_realign_{last,pre}_deep.json`(md5
  `a6b5d339…` / `452264e4…` / `d21c9631…` / `195c15b4…`),`_e22_read.py`,`_run_realign_check.sh`
- 代码:`fix/lm-readout-token-align` 分支
