# PREREGISTRATION v3（O1 主检验矩阵冻结稿）

> 状态：**默认值冻结**（2026-11-16）。依据 = O1-BASE-DECISION-v1.md §10 终局判定
> + 负责人裁定 **C 选项**（0.8B 全族 + 短板族如实报告）。上游纪律不变：主结论
> 只按冻结值判定，任何变更须在本文件变更记录留痕。

## 0. 定位与预期管理（Gate 2 判定继承）

- 基座容量边界已实测（三轮不变量）：**T2 决定性过线**（ood token TF 0.946、
  生成 2/12 非零）、T4 边缘（内容 0.87/ood 0.534）、**T1 未过（内容 0.72）**。
- 本预注册按 C 选项执行：**T1 列为预期短板族**（主检验中如实报告、不作通过
  依据）；T2 为预期最有分辨力族。
- 训练栈：CPU torch（fp32，LoRA 冻结主干）——C 选项的组成决定；吞吐实测
  ~19s/step（bs8），全矩阵 3 种子 ≈ 1-1.5 天。ROCm/自研栈为后续加速项，
  不改冻结值。

## ① 基座与训练形态

| 项 | 冻结值 |
|---|---|
| 基座 | Qwen3.5-0.8B **text tower**（752.4M；vision/MTP 不用不训） |
| 适配 | LoRA r=16 / α=32，全投影面（in_proj_qkv/in_proj_z/out_proj/qkvo/MLP 三 proj = 132 模块，9.34M 可训练）；**主干全冻结** |
| 推理参数量 | 训练后 LoRA 合并回权重（W += α/r·BA），辅助头丢弃——推理参数量 = 基座不变（HARP 前提） |
| 数据 | `out/pilot_v2` 冻结切分（463/39/38/48/…），Qwen BPE 重编码；文本 = view + "答案：" + answer + EOS；答案区 CE（answer+EOS，不含标记） |
| 优化 | AdamW（仅 LoRA+头参数）lr 1e-4，warmup 20 步，clip 1.0，bs 8，**epochs 6**（Gate 2 v2 实测平台位） |
| 视角 | 每 epoch 每样本随机 4 视角之一（与 pilot 一致） |
| 精度 | fp32 CPU |
| 课程 | **不采用**（v3 Gate 实测：课程改变 prim 探针分数但不改部署分布指标；生成结果与 plain SFT 相同） |

## ② 条件定义（镜像 preregistration-v1，O1 化）

JEPA 公共件：repr = 末层 hidden @ prompt 末位行；目标端 stop-grad + norm-MSE；
λ=0.5（v1 冻结值）；预测头 = 2 层 MLP（d→d→d，GELU，torch 版 NPred），
**训练后丢弃**。sheet 目标 = z_sheet 文本（Z_TAG+JSON）经基座前向的末位 hidden
（no-grad）。梯度经 torch autograd 自动到达 LoRA（v3 的 layer_seeds 手术在
autograd 下不需要）。

| 条件 | 定义 |
|---|---|
| B0 | 纯答案区 CE |
| B1 | CE + λ·normMSE(head(repr_i), repr_j)，j=同样本异视角（no-grad 前向） |
| B2 | CE + λ·mean_k normMSE(共享 head(repr_i), sheet_k)，k∈{Z1,Z2,Z3} |
| B3 | CE + λ·mean_k normMSE(head_k(repr_i), sheet_k)，三个专属头 |
| C1 | 同 B1 但 j=同族异样本（错配负对照，配方同 run_matrix：(i+N//7)%N） |
| C2 | B0 逻辑，epochs×1.74=11（compute-matched） |

## ③ 种子与统计（继承 v1 §③）

- 种子 20261113/14/15 配对（LoRA init + 数据序同种子同条件一致）。
- 主指标：ood_comp 任务族宏平均**生成成功率**（贪心 ≤40 token，parse+verify，
  与 pilot 同款判分）。
- 主检验：4 配对对比 B1−B0 / B3−B0 / B3−B2 / B1−C1，配对 t + Holm（m=4）。
- 通过门槛：B3−B0 ≥ +5pp 且模板聚类 bootstrap 95% CI 不跨 0；iid_test 下降
  ≤2pp；B1−C1 同向。
- 机制指标（无门槛）：三级探针 Z1/Z2/Z3（hidden@ans 位，ridge+shuffled，复用
  vk_eval 标签与探针函数）；D0 曲线（token 口径）；反事实一致性。
- **T1 短板族条款**：T1 的主检验差分如实报告但不进入结论依据（Gate 2 容量
  判定 0.8B 未过 T1 内容位 0.72）；T2 为结论主力族。

## ④ 评测协议

- 生成评测：HF 贪心（bs=1，位置无错位），iid_test/iid_val/ood_comp/
  train_sample/counterfactual；**全部条件训练完统一评**（与训练解耦纪律）。
- 后续可选：合并 LoRA → GGUF → llama.cpp Vulkan 复评（纯加速项，不进主结论）。
- 探针/反事实/曲线：HF 前向提取（CPU，与训练同栈）。

## ⑤ 止损条款

1. **B0 无生成**：若 B0@seed1 的 ood_comp 生成全族为 0 且 iid_test 亦 0 →
   SFT 未产生可用生成，主检验无分辨力，记录后停（转 4B 豁免重议）。
2. 单种子先行：seed 20261113 全 6 条件完成并体检（loss 曲线/哨兵/探针）后，
   无异常再补 seed 20261114/15。
3. NaN/发散：任一条件训练中出现 NaN → 该格作废，lr 减半重跑一次，再败则
   记录并跳过该格（不阻塞其他格）。

## ⑥ 执行序

1. `o1_matrix.py` 实现六条件（torch autograd，无手工梯度手术）
2. 冒烟：B3 短跑（loss 有限、JEPA 项非零、梯度哨兵）
3. seed 20261113 六条件（~8h CPU）
4. 体检 → seed 20261114/15（~16h）
5. aggregate（v1 对比自动激活）+ 探针/D0 报告

## 变更记录

| 日期 | 变更 | 理由 | 科学影响 |
|---|---|---|---|
| 2026-11-16 | 初版冻结 | 负责人裁定 C 选项（O1-BASE-DECISION §10 决策菜单） | — |
