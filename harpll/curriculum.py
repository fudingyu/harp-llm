# -*- coding: utf-8 -*-
"""v3 训练期组件(ALGORITHM-DIRECTIONS-v1 的 D1/D3/D4a/D5,全部推理时丢弃)。

- D1 课程:primitive 样本 = gold 答案的首段(派生自冻结 train 数据,零生成器改动);
  课程调度 prim_prob(ep/epochs)= 0.7 / 0.4 / 0.0 三段。
  T2 首 transfer / T1 前 2 步 / T4 答案本就是单值(原样,等于无 primitive)。
- D4a 层级正交罚:Σ_{i<j} cos²(pred_i, pred_j),梯度只经预测头 dz 进编码器。
- D3 层级对齐头(LayerAlign):第 2 层输出经线性投影 P_l 对齐同 JEPA 目标;
  梯度 = dP_l(host AdamW)+ dh2 种子(run_matrix 经 backward(layer_seeds=…) 注入)。
- D5 数值绑定头(NumHead):答案位表征 CE 预测 Z1 数值桶,梯度并入 dh_seed。

纪律(8 号 bug):每个组件都有 max-abs 哨兵,训练结束由 run_one 检查梯度到达性。
"""
from __future__ import annotations

import numpy as np

from .vk_eval import z1_label  # D5 标签 = 探针的 y(同一口径)


# ----------------------------------------------------------------------------
# D1:primitive 课程
# ----------------------------------------------------------------------------

def primitive_rec(rec: dict) -> dict:
    """派生 primitive 样本:上下文/视角/z_labels 不变,答案=gold 首段。

    构造即真(gold 前缀),不需 verify;仅作训练目标,绝不进评测池。
    T1 前 2 步("U,D")/ T2 首 transfer("a>b:c")/ T4 与 IMPOSSIBLE 原样。"""
    fam, a = rec["family"], rec["answer"]
    r2 = dict(rec)
    if a.get("unreachable"):
        return r2  # IMPOSSIBLE 无 op 可拆
    if fam == "T1":
        r2["answer"] = {"actions": list(a["actions"][:2])}
    elif fam == "T2":
        r2["answer"] = {"ops": [tuple(a["ops"][0])]}
    # T4:答案已是单值,无拆分空间
    return r2


def prim_prob(ep: int, epochs: int) -> float:
    """课程调度:前 1/3 以 primitive 为主(70%),中 1/3 混合(40%),末 1/3 回全答案分布。"""
    ph = ep / max(epochs, 1)
    if ph < 1 / 3:
        return 0.7
    if ph < 2 / 3:
        return 0.4
    return 0.0


# ----------------------------------------------------------------------------
# D4a:层级正交罚
# ----------------------------------------------------------------------------

def orth_penalty_grad(zs: list, lam: float) -> tuple:
    """L_orth = Σ_{i<j} cos²(z_i, z_j)。返回 (loss, [dz_k])(已乘 lam)。
    推导:对单位向量 â=b/|b|,∂cos²/∂a = 2(a·b̂)b̂ 链回未归一化
    dz_a = 2(a·b̂)b̂/|a| − 2cos²·â/|a|(径向分量)。"""
    n = len(zs)
    loss = 0.0
    dzs = [np.zeros_like(z) for z in zs]
    for i in range(n):
        ni = np.linalg.norm(zs[i], axis=1, keepdims=True) + 1e-12
        ai = zs[i] / ni
        for j in range(i + 1, n):
            nj = np.linalg.norm(zs[j], axis=1, keepdims=True) + 1e-12
            aj = zs[j] / nj
            c = (ai * aj).sum(axis=1, keepdims=True)          # cos(i,j)
            loss += float((c * c).mean())
            # ∂/∂â_i = 2c·â_j;链回 â_i=z_i/|z_i|:dz_i = (2c·â_j − 2c²·â_i)/|z_i|
            dzs[i] += (2.0 * c * aj - 2.0 * (c * c) * ai) / ni
            dzs[j] += (2.0 * c * ai - 2.0 * (c * c) * aj) / nj
    k = max(1, n * (n - 1) // 2)
    return loss / k, [lam * d / k for d in dzs]


# ----------------------------------------------------------------------------
# D3:多层对齐头 / D5:数值绑定头(host 侧参数+AdamW,与 NPred 同款)
# ----------------------------------------------------------------------------

class _HostParam:
    """host numpy 参数 + AdamW(NPred 同款更新)。"""

    def __init__(self, params):
        self.params = params
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]

    def adamw(self, grads, step, lr, b1=0.9, b2=0.999, wd=0.01, eps=1e-8):
        for i, (p, g_) in enumerate(zip(self.params, grads)):
            self.m[i] = b1 * self.m[i] + (1 - b1) * g_
            self.v[i] = b2 * self.v[i] + (1 - b2) * g_ * g_
            mh = self.m[i] / max(1.0 - b1 ** step, 1e-8)
            vh = self.v[i] / max(1.0 - b2 ** step, 1e-8)
            p -= lr * (mh / (np.sqrt(vh) + eps) + wd * p)


class LayerAlign:
    """D3:z = norm 消除前 P_l·h → norm-MSE(z, tgt)。目标与层级头同一 sheet 表征。

    forward 返回 (z, loss_grad 可用缓存);backward 返回 (dh, [dP])。
    dh 由 run_matrix 上采样到全 rows 后经 backward(layer_seeds={l: dh}) 注入。"""

    def __init__(self, d, rng):
        s = 0.02
        self.W = rng.normal(0, s, (d, d)).astype(np.float32)
        self._hp = _HostParam([self.W])
        self.max_grad = 0.0  # 梯度到达性哨兵(dh 注入编码器的最大幅值)

    def forward(self, h):
        self.h_in = h
        return h @ self.W

    def backward(self, dz):
        dW = self.h_in.T @ dz
        dh = dz @ self.W.T
        return dh.astype(np.float32), [dW.astype(np.float32)]

    def update(self, grads, step, lr):
        self._hp.adamw(grads, step, lr)


class NumHead:
    """D5:CE(W·h[ans], z1_bucket)。原始表征(不归一化,头自学尺度)。
    backward 返回 dh(已乘 lam),由 run_matrix 并入 dh_acc(经 dh_seed 到达编码器)。"""

    def __init__(self, d, n_cls, rng):
        s = 0.02
        self.W = rng.normal(0, s, (d, n_cls)).astype(np.float32)
        self.b = np.zeros(n_cls, np.float32)
        self._hp = _HostParam([self.W, self.b])
        self.max_grad = 0.0  # 梯度到达性哨兵

    def forward(self, h):
        self.h_in = h
        self.logits = h @ self.W + self.b
        return self.logits

    def loss_grad(self, y):
        """CE 均值损失与 dlogits(softmax−onehot)/B。y: [B] int。"""
        lg = self.logits
        mx = lg.max(axis=1, keepdims=True)
        e = np.exp(lg - mx)
        pr = e / e.sum(axis=1, keepdims=True)
        B = len(y)
        dlog = pr.copy()
        dlog[np.arange(B), np.array(y)] -= 1.0
        dlog /= B
        loss = float(-np.log(np.maximum(pr[np.arange(B), np.array(y)], 1e-12)).mean())
        return loss, dlog.astype(np.float32)

    def backward_to_repr(self, dlog):
        """返回对表征的梯度 dh = dlog @ Wᵀ(乘 lam 由调用方做)。"""
        dh = dlog @ self.W.T
        dW = self.h_in.T @ dlog
        db = dlog.sum(axis=0)
        return dh.astype(np.float32), [dW.astype(np.float32), db.astype(np.float32)]

    def update(self, grads, step, lr):
        self._hp.adamw(grads, step, lr)


def num_labels(recs: list) -> list:
    """D5 标签 = Z1 探针的 y(逐样本);10 桶。"""
    return [z1_label(r) for r in recs]
