好问题。**Shader 这个词是历史遗留：它现在 = “跑在 GPU 上的并行程序”，跟渲染已经没有必然关系。**

## 1. 词源 vs 现实

- 早年 GPU 只干一件事：算每个像素的颜色，这个“算颜色”的程序叫 shader（着色器）。
- 后来 GPU 厂商开放了通用计算管线，Vulkan 里叫 **compute shader（计算着色器）**，CUDA 里叫 **kernel**。三者是同一个东西：一段编译成 GPU 机器码（我们这里是 GLSL→SPIR-V）的程序，由成千上万个“线程”（invocation）同时执行。
- 所以今天写 shader ≠ 做渲染，= **给 GPU 写并行数学程序**。

## 2. 为什么神经网络计算特别适合 shader

GPU 的本质是几千个 ALU 并行。凡是能写成“**对大量独立数据做同一件事**”的问题都划算：

```
CPU 写法（串行）：for i in 0..N: out[i] = a[i] * b[i]   // 一个核循环 N 次
GPU 写法（shader）：每个线程算一个 out[i]，一次 dispatch 全部并行完成
```

矩阵乘、逐元素乘加、前缀和、gather——神经网络训练几乎全部是这类操作。这也就是我们账本里“29.6k 个节点 → 每个 dispatch 一次”的 dispatch 概念：**一次 dispatch = 提交一个 shader 让 GPU 跑一遍**。

## 3. 我们这个项目里，shader 就是“算子的 GPU 实现”

llama.cpp 的 Vulkan 后端本质上是**一个 shader 库 + 调度器**：

| ggml 算子 | 对应 shader |
|---|---|
| `MUL_MAT` | `mul_mat.comp` |
| `OUT_PROD` | `out_prod.comp`（我们加过 `out_prod_f16` 变体） |
| `SSM_CONV_BACK` | `ssm_conv_back_x.comp` / `_w.comp`（P2 写的） |
| `GATED_DELTA_NET`（融合前向） | `gated_delta_net.comp` |
| `GATED_DELTA_NET_BACK`（这次要写的） | 还没有 ← 唯一缺口 |

调度器对每个节点问一句 `supports_op`：有 shader 且类型匹配 → GPU 跑；没有 → 回落 CPU。P6.2 里 40 s vs 10 s 的差距、183 个 OUT_PROD 落单，全是“有没有 shader”的后果。

甚至我们修过的 bug 里一半就是 shader bug：
- `ssm_conv_back_x.comp` 的无符号下溢（`max(0u, o+1-n_t)` 回绕 → 梯度全零）；
- `wg_denoms` 和 LocalSize 错配 → dispatch 压成 1 个 workgroup；
- 0x119 蓝屏的嫌疑点也是一段 K=248320 的 f16 shader 循环过长。

## 4. 所以这次为什么要写 shader

GDN 反向的 **CPU 参考版已经写完并验证**（它是个单线程逆序扫描，数学正确）。但它每次只能用一个核，跑在 GPU 上反而浪费 780M 的几千个 ALU。要让 fused 路线真正提速（10 s → 3-5 s 的账），必须把同一个数学写成 compute shader：一个 workgroup 管一个 (head, seq)，每个 lane 持一小片状态矩阵，token 循环内用 barrier 同步——前向的 `gated_delta_net.comp` 就是现成的模板。

一句话总结：**CPU 版是“证明数学对”，shader 版才是“让 GPU 干活”。**