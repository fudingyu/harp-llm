# GPU 训练耗时问题——外部咨询交接文档

> 目的：请强模型评估手写 Vulkan kernel 训练管线的剩余优化空间。
> 所有数字均为本机实测；已证伪的假设列在 §5，请勿重走弯路。

## 1. 一段话摘要

在 AMD Radeon 780M iGPU（Windows 11, WDDM, wgpu-py→WGSL→SPIR-V→Vulkan）上从零手写 WGSL kernel 训练一个 2.78M 参数 Transformer（pilot 级科学实验）。经过三轮优化，满负荷每步从 1460ms 降到 409ms（3.6×），但 GPU 纯执行利用率仍只有 ~10%（63 GFLOP/步 ÷ 409ms ≈ 154 GFLOPS vs 理论 ~4.15 TFLOPS）。**已定位两大主瓶颈并修复**（attn 反向 kernel 并行度、GPU→CPU read 的 WDDM fence 往返），**剩余时间构成未完全归因**，且存在一个未解的"组合放大"之谜（单 kernel 快、组合慢数倍）。

## 2. 环境与任务规模

| 项 | 值 |
|---|---|
| GPU | AMD Radeon 780M iGPU（12 CU RDNA3，理论 FP32 ~4.15 TFLOPS，UMA 与 CPU 共享 DDR5） |
| 系统 | Windows 11，WDDM 显示驱动模型（无 Linux） |
| 栈 | Python 3.13 + wgpu-py（Vulkan backend）→ 手写 WGSL（25 个 compute kernel）→ SPIR-V |
| 模型 | pre-LN Transformer：d=256、4 层、ctx=384、vocab=275（char 级）、2.78M 参数 |
| 训练 | batch=8、463 样本（58 步/epoch）、60 epochs、AdamW（warmup 100 步 + update clamp ±0.01）|
| 每步计算量 | ~21 GFLOP（前向 ~7 + 反向 ~14）；满负荷 batch T=247 时 ~63 GFLOP（T 是变长 padding 后的批内最大长度，均值约 150-250）|
| 每步 kernel 数 | 前向 ~58 + 反向 ~70 + 优化器 ~26 ≈ **130 个 dispatch**（批提交：一个 encoder 多 pass，read 前统一 flush）|
| 纪律约束 | ①数值必须逐位一致（对拍纪律）；②batch/epochs 等已冻结（preregistration）；③无 CUDA 可用；④矩阵 18 个训练格正在排队跑 |

## 3. 优化历程时间线（每步做了什么、效果多少）

| 版本 | 改动 | 满负荷每步 | 备注 |
|---|---|---|---|
| v0 | 朴素 WGSL（每 kernel 一次 submit + encoder 创建；逐层 NaN 哨兵每层 read；每步 ~100 次 create_buffer；backward thread=(t,h,b) 并行度 8K） | 1140ms（均值 batch） | 利用率 ~1.3% |
| v1 | 批提交（惰性 encoder，read 前 flush）+ 形状参数 buffer 缓存 + 逐层哨兵改 debug 开关 + backward 临时 buffer 预分配复用 + tile matmul（16×16 共享内存，流量 ÷16） | 1460ms 满负荷（profile 495ms 小 T） | **tile matmul 仅 1.14×**——权重矩阵 0.75MB 全在 L2，朴素版打的不是 DRAM |
| v2 | **attn_dv/dq/dk 并行度改造**：j 通道升 grid.y（8K→2M threads，累加顺序不变，逐位一致）+ eval 贪心生成批化（batch 1→8，30min→4min） | 351ms 均值 / 满负荷未测 | 插桩发现三 kernel 占 backward 64% |
| v3 | **全 GPU 梯度管线**：emb 查表 GPU 化（emb_lookup）、emb 梯度 onehotᵀ@dx0 在 GPU（替代 host np.add.at，row 升序逐位一致）、dx0 不读回、clip 26 次 read→sqsum 归约 kernel 1 次 read、AdamW 含 emb（host emb adamw 退役）、attn_dp 换 batched tiled matmul | **409ms 满负荷（3.6×）** | 每步 read 29→2-3 次 |

## 4. 当前时间构成（409ms 满负荷）

已确认的构成（部分实测、部分推算）：
- **read 的 WDDM fence 往返**：实测队列空后 submit+read = **7-450ms 巨幅抖动**（Windows WDDM 帧调度延迟，与 GPU 无关；同样代码 Linux 上无此问题——未实测）；步内"热"往返 ~10ms。v2 时每步 29 次 read ≈ 290ms；v3 已压到 2-3 次
- **backward**：v2 时 163ms（T 较小）；v3 后应 ~100-150ms（attn_dp_bmm 又省 ~25ms）
- **read_logits**：3.4MB logits 读回 + WDDM 往返（v2 时 222ms 满负荷——其中含 GPU 前向真实执行等待 ~90ms + 往返）
- **未解**：v3 后 409ms 的精确分段**没有重测**（附录 A 有分段脚本方法）

## 5. 已证伪的假设（勿重走）

1. **matmul kernel 不是瓶颈**：单次 0.1ms（[1976,256]×[256,768]）；tile 化只 1.14×——权重矩阵（0.75MB）全在 L2，朴素版的重复读打的是 L2 不是 DRAM
2. **attention kernel 单点不是瓶颈**：改造后每个 0.2-0.3ms；改造前慢是因为 thread=(t,h,b) 只有 ~8K threads（并行度不足延迟暴露），已修
3. **pass 间 barrier 不是大头**：实测 0.118ms/pass × 130 = 15ms
4. **bind group / create_buffer / dispatch 的 CPU 开销小**：run() 0.04ms、create_buffer 0.007ms
5. **denormal 数据不影响**（softmax 极小值实测 0.1ms）
6. **buffer 尺寸不影响单 kernel 速度**（0.98MB vs 15MB pmat 同速）
7. **clip 的 scale 对 AdamW 单步是 no-op**（mh/√vh 比值不变）——但**通过 m/v 历史不是**（v0 的 host clip 把 scale 写回 gbuf，m/v 被永久缩放——这是已去除的意外行为，与本咨询无关但列出防止误判）
8. **microbenchmark 陷阱**：必须用真实 grid 与 buffer 尺寸——曾因 grid 传错 60× 并行度、K=256 误导出两轮错误归因

## 6. 未解之谜（请重点分析）

1. **组合放大之谜**：v1 时代，单 kernel 插桩合计 419ms vs 组合执行 1178ms（2.8×）。插桩=每 kernel 后 flush+read 强制同步。v2/v3 后未复测。候选解释：WDDM 对"一次大 encoder 提交"的 translate 成本？pass 间隐式 barrier 在长依赖链下的排水？GPU 频率状态？——**如何用 wgpu-py 可用的手段（timestamp query？）做 GPU 端精确归因？**
2. **409ms 满负荷的精确分段**：v3 后未重测。已知 read 只剩 2-3 次（理论 WDDM 成本 ~30-60ms）+ backward ~100-150ms + 前向提交 ~10ms——**剩余 ~150-250ms 归属不明**
3. **read 的 WDDM 往返能否绕开**：wgpu-py 有 DX12 backend——同一代码切 backend 后 fence 往返是否更便宜？map_async / unstaging buffer 方案？双缓冲流水线（read 上一步的 logits 与本步 forward 重叠——训练循环数据依赖允许吗？）

## 7. 候选优化方向（我的粗估，请评估优先级与遗漏）

| 方向 | 预期收益 | 工程量 | 风险 |
|---|---|---|---|
| A. CE loss/softmax 搬 GPU（省 read_logits 的 3.4MB read + WDDM 往返；log-sum-exp 数值语义需对拍，逐位门会破→改 run_check rel 1e-5 门） | -30~100ms/步 | 中 | 中（数值门降级） |
| B. 算子融合（matmul+bias、residual add 并入 matmul、ln_bwd_dx+add；130 pass→~70） | -30~60ms/步 | 大 | 中 |
| C. batch 8→32（FLOPs/步 ×4，kernel 数不变——利用率直接×2-4；**改 preregistration 冻结配置**，epochs 不变=总计算量×4 或 epochs÷4 重校准） | 利用率 3.7%→10%+ | 极小 | 科学层面：batch 改变梯度噪声结构（对照矩阵性质不变，但属 preregistration 变更须注明） |
| D. dx12 backend vs vulkan 的 WDDM 往返 A/B | 可能 -50~150ms/步 | 极小（换一行 backend 配置） | 低 |
| E. JEPA host 链 GPU 化（repr read、jepa_loss_grad 的 numpy） | JEPA 条件 -20ms/步 | 中 | 低 |
| F. mega-kernel（整个前向/反向写成少数大 kernel，WGSL 无动态并行的约束下手写调度） | 理论上消灭 kernel 粒度问题 | 极大 | 高 |
| G. 两级流水线：下一步 batch 的数据准备（host）与当前步 GPU 执行重叠 | host 侧 ~10ms/步 | 小 | 低（收益小） |

## 8. 关键代码事实（供分析参考）

- 队列语义：每步一个惰性 encoder，所有 dispatch record 进去，遇到 read 才 flush+submit——read 本身是同步点（copy to staging + fence wait + map）
- read_buffer 不支持 offset 参数（整读再切片）——logits 全矩阵 [B*T, V] 读回 3.4MB
- WGSL 无 f64、无 f32 atomic；workgroup 共享内存可用（tile matmul 在用）
- torch 在本机可用（CPU 版）作对拍参照；框架 wgpu-py 0.x 最新
- 已有的对拍基建：任意 kernel vs numpy 参照的逐位/容差门 + torch autograd 三方裁决 + 固定 seed 10 步 loss 基线——任何改动都能快速验证数值等价
- 训练循环伪代码：
  ```
  每步: forward(58 dispatch, 批提交) → read logits(3.4MB) → host CE → backward(70 dispatch)
       → onehot+matmul_t(dEmb, GPU) → sqsum 归约+read(320KB) → adamw(26 dispatch)
       → [JEPA 条件额外: 4 次 no-grad 前向 + repr read]
  ```

## 9. 请回答的问题

1. 409ms 满负荷的剩余构成，你判断主要在哪？（WDDM 往返 / GPU 执行 / host Python）
2. §6.1 组合放大之谜的最可能机制与验证方法？
3. §7 的方向排序与遗漏？特别是：**Windows+AMD+iGPU 上有没有系统级方案**（驱动/后端/提交模式）能绕开 WDDM fence 往返？
4. 对"科学实验的 tiny pilot"场景，你建议在哪个利用率水平收手转投别的瓶颈？
