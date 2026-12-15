# 预注册: E22 LM 头读出位置对齐复核 (零训练, 2026-12-16)

> 缘起: 2026-12-16 代码审查发现 `harpll/t1_value.py:model_action_probs` 的 prompt 末尾是
> `第{k+1}步: `(带尾空格)。Qwen3.5 BPE 把训练文本 `第1步: D` 切成 `第1步:` + ` D`
> (空格与动作字母合并为单 token 414),序列中不存在独立空格 token 220;
> 该函数把 220 喂给模型、读其后的 hidden 再在 `aid`(533/414/436/423," D" 等带前导空格的
> 动作 token)上取 softmax ⇒ 与训练期预测位置(`:` 之后的 hidden)错位一位。

## 1. 波及范围(已知)

- 所有走 `model_action_probs`(默认旧口径)的历史 LM 头读数:
  E12/E16/E17/E18/E18-margin/E18-ce-margin/E19/E20-LM 的 free-run,以及 E11/E11-v2/E20 的 q_f。
- E20-regΔ 用 `_e12_rollout.py --head-hidden pre`(无尾空格,已对齐训练 pred_pos),
  故 E20-LM vs E20-regΔ 此前的对比并非同一 token 位置。
- 本次新增 `model_action_probs(..., align=True)` 与 `_e12_rollout.py --lm-hidden pre`;
  **默认仍为旧口径(last),不改任何历史脚本的既有输出口径**。

## 2. 问题

旧口径是否把 LM 头的深带读数压低? 若是, E20 后"单步前向 0.6B–0.8B 改造线关闭"的结论需按对齐口径重述。

## 3. 设计(零训练, A/B)

- **权重**: E18-ce-margin(`out_e18/cemargin`)与 E20-LM(`out_e20/R`), seed 20261113, cond F0。
- **数据**: `data/e17_eval_orig`, 深带(ood_len3, n=50), `--view nl_grid2d`, `--bands deep`。
- **两臂**: `--lm-hidden last`(旧口径复跑,作对照) vs `--lm-hidden pre`(对齐口径);
  同权重 / 同数据 / 同解码 / 同精确最优长度判分,唯一差异是 prompt 尾空格(及读出的 hidden 位置)。
- **脚本**: `_run_realign_check.sh`;输出 `out_calib/e12_<tag>_deep.json`
  (tag = `e18cemargin_realign_{last,pre}` / `e20lm_realign_{last,pre}`)。

## 4. 判定

- **pre ≤ last + 2 题(McNemar p ≥ 0.05)**: 旧口径未显著压低 → 维持原结论
  (E18-ce-margin orig deep 17、E20-LM orig deep 17;单步前向线关闭结论不变),仅记口径备注;
- **pre ≥ last + 3 题且 McNemar p < 0.05**: 旧读数被口径压低 → 按对齐口径重报;
  若 pre 深带 ≥ 22/50,则重新评估"单步前向线关闭"是否成立(并考虑在统一对齐口径下重测其它臂)。
- **次要读数**: 若深带有差异,再补跑 in/mid 三带(避免事后挑带);本预注册主读数锁定深带。

## 5. 产物

- 代码(分支 `fix/lm-readout-token-align`): `harpll/t1_value.py`(`align` 参数)、
  `harpll/o1_cot.py`(DAgger 完成区掩码 off-by-one)、`_e12_rollout.py`(`--lm-hidden`)、
  `tests/test_invariants.py`(BPE 假分词器 3 条新单测)、`_run_realign_check.sh`、`_push_realign.sh`。
- 结果: `out_calib/e12_*_realign_*_deep.json`;跑完另写 RESULTS-E22。
