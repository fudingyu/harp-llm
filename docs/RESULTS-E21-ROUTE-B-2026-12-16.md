# E21 结果: 路线 B — 2D+D4 逐步自回归四邻距离锚点 + Margin (2026-12-16)

> 预注册 `docs/PREREG-E21-ROUTE-B-ANCHOR-2026-12-15.md`
> 训练/主评测代码: 分支 `fix/lm-readout-token-align` 的 E21 修复版(相当于 `42b2c3c` 时的
> `harpll/train_e21_anchor.py` / `_e21_anchor_eval.py` / `_run_e21_anchor.sh`);
> 诊断 `_e21_anchor_diag.py` 用 Neon 订正版(`7e32451`,仅诊断用,不影响主评测)。
> 权重: `out_e21/anchor/seed20261113/F0/F0_lora.pt` md5 **edf7b3232f94cbc7ec35405d94959610**
> 实例 24HZXrIa(容器 9a811f1c01d5),用户手动开机;训练 6ep 6479s;链 `[e21] ALLDONE 23:29:04`;
> 诊断 `ALLDONE`(~23:55,1343s);备份 `/root/sj-fs/e21/`(27 files)、`/root/sj-fs/e22/`(9 files)。

---

## 0. 预检(开跑前)

- `--audit-len`(ctx 3072): train n=4668 max=2684(>2048:403,**>3072:0**);
  e17_eval_{orig,rot180,rotfliph} n=150 max≤2605(>3072:0)。
- 锚点值分布(train T1 3000 条 / 68155 步 / 218218 数值格): ≥40 的锚点格 3087=**1.41%**
  (≥45 仅 0.15%,最大 51);最优长度 ≥40 的训练记录 334/3000=**11.1%**;
  深带 eval 锚点 ≥40 约占 7.7%(最大 49)→ 40–49 数值监督存在但稀疏。

## 1. 主结果(三朝向 × 三带, LM 头, 严格最优长度)

| 朝向 | 带内 in | 中带 mid | 深带 deep | 深带非门类(corridor+rooms) |
|---|---:|---:|---:|---:|
| orig | **3/50** | **21/50** | **13/50** | 0/34 |
| rot180 | **1/50** | **18/50** | **8/50** | 0/34 |
| rotfliph | **5/50** | **13/50** | **11/50** | 0/34 |

- 按模板(orig): in corridor 1/20·gate 0/10·rooms 2/20;mid corridor 11/17·gate 9/16·rooms 1/17;
  deep corridor 0/17·gate 13/16·rooms 0/17。
- 深带走满 120 步:orig 37/50、rot180 39/50、rotfliph 39/50;带内走满 120 步 orig 44/50。
- 深带 parse 对照臂(orig, 直接按模型自写锚点 argmin 选步):**14/50**(非门类 0/34),
  LM/锚点一致率 0.963。

锚点离线诊断(自由运行,orig):
- in: parse .984、exact .000、MAE 9.09、argmin .912、agree .643
- mid: parse 1.000、exact .108、MAE 14.66、argmin .946、agree .825
- deep: parse 1.000、exact .080、MAE 19.96、argmin .854、agree .739

**配对对比(orig,vs E18-ce-margin)**:
- in 34→3(配对 1:33,p≈0)**带内崩塌**;mid 24→21(9:12,p=.66);deep 17→13(0:4,p=.125)。
- vs E17(28/22/14):in 28→3;mid 22→21;deep 14→13。

## 2. 冷启动 / 暴露偏差诊断(`_e21_anchor_diag.py`,deep, n=50,2155 步)

| 口径 | 步数 | anchor exact | MAE | argmin | LM 动作准确率 |
|---|---:|---:|---:|---:|---:|
| cold(第 1 步, 空历史) | 50 | 0.200 | 7.719 | **1.000** | **1.000** |
| tf_after(gold 历史, j≥2) | 2105 | **0.875** | 0.044 | 0.989 | 0.960 |
| all | 2155 | 0.859 | 0.153 | 0.989 | 0.961 |
| 自由运行(模型自产历史, 来自主评测) | — | **0.080** | 19.96 | 0.854 | — |

- **冷启动**:第 1 步写出的锚点数字大多不准(exact 20%)但 argmin 100%、动作 100% ——"排序对、数值错"。
- **暴露偏差**:gold 历史下 exact 87.5% vs 自产历史下 8.0%(约 11× 下跌),MAE 0.04→19.96;
  argmin 98.9%→85.4%;teacher-forced LM 动作准确率 96.0%,而自由运行只解出 13/50(26%)。
  ⇒ 误差主要来自"自己写错的历史继续用"的复合误差(暴露偏差),不是"不会写锚点"。
- parse 臂 14 vs LM 13(agree .963)⇒ 锚点算对时 LM 基本跟从,不是"算对不用"。

## 3. 判定(按预注册 §4)

- 突破线:orig 深带 ≥26 → **13 ✗**;非门类 ≥10/34 → **0 ✗**;带内 ≥27 → **3 ✗**;
  旋转深带 ≥ orig−5 → 8/11 ≥8 ✓(等变保住,但整体低位)。
- 中间档(22–25 或 6–9):不适用。
- **未达线(≤21)⇒ 按预注册:收线纯自回归路线(隐式/显式逐拍值预测全部结案),正式按 (c) 收官。**
  纯模型线保持 2D 最佳 **E18-ce-margin**(orig 34/24/17、rot180 35/22/17、rotfliph 30/27/19),
  1D 单朝向 **M50r**(32/18/21);路线 A(系统线,含 oracle):gaptie 50/46/47 + live 50/50/50。

## 4. 结论与读法

1. 显式逐步写四邻距离锚点**没有撬动深带**(orig 深带 13,低于 E17 的 14 / E18ce 的 17),且
   **带内从 34→3 崩塌**(44/50 走满 120 步)——模型在短题上循环。
2. 深带非门类 corridor+rooms 仍 **0/34**(与 E17/E18-ce-margin 同一堵墙)。
3. 诊断表明:在正确历史下模型一步 96% 选对、87.5% 写出精确锚点;失败主要发生在自己历史漂移后
   (暴露偏差),数字值尤其不稳(exact 87.5%→8%)。冷启动数值不准但次序对。
4. 按预注册判据,本设置下路线 B 未成立;纯 AR 小模型线按 (c) 收线(如需另开新编号重测,
   须先解决暴露偏差与数值监督稀疏两个已量化缺陷)。

## 5. 产物

- 权重:`out_e21/anchor/seed20261113/F0/F0_lora.pt` md5 edf7b3232f94cbc7ec35405d94959610
  (每 epoch 快照 F0_lora_ep1..6.pt 在 VPS 未备份)。
- 评测 JSON(本地 `out_calib/`):`e21_e21_{orig,rot180,rotfliph}_{in,mid,deep}.json`(9)、
  `e21_e21_orig_parse_deep.json`、`e21_diag_e21diag_deep.json`、`e21_len_audit.txt`、
  `e21_anchor_dist.txt`、`e21_smoke.txt`。
- 关键 md5:`e21_e21_orig_deep.json` 2e94ef3f3aeac0ac658895587fcb4f7f;
  `e21_e21_orig_parse_deep.json` 8c2995e72f1b3486d5ca64d03abdb2ff。
- 脚本:`_e21_read.py`、`_e21_fetch.sh`、`_e21_anchor_dist.py`、`_e21_anchor_diag.py`。
- 日志:`e21.log`、`out_e21_train.log`、`diag.log`(已备份 `/root/sj-fs/e21/`)。
