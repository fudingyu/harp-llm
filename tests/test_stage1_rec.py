# -*- coding: utf-8 -*-
"""Stage 1 (S1-REC) 单元测试：编码、防泄露切分、双向可见性、损失与脚本校验。"""
from __future__ import annotations

import os
import sys
import unittest

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from harpll.stage1_grid import (
    ACT_ID,
    BOS_ID,
    CANVAS_H,
    CANVAS_W,
    GLYPH_TO_ID,
    HEAD_LEN,
    NL_ID,
    ROW_STRIDE,
    SEP_ID,
    SEQ_LEN,
    base_problem_id,
    encode_state,
    split_train_val_records,
)
from harpll.stage1_rec_model import Stage1RecTransformer, sinusoidal_loop_embed
from harpll.t1_path import recompute
from harpll.train_e18_soft import _soft_hinge
from harpll.train_stage1_rec import compute_ce_margin_loss, eval_band


def _mk_rec(sid: str, params: dict, split_role: str = "train",
            family: str = "T1", d4_src: str | None = None,
            param_hash: str | None = None, template_id: str = "T1-corridor-01") -> dict:
    out = recompute(params)
    rec = {
        "sample_id": sid,
        "family": family,
        "template_id": template_id,
        "split_role": split_role,
        "params": params,
        "answer": out["answer"],
        "struct_id": {"param_hash": param_hash or f"ph_{sid}"},
        "views": {"nl": "stub"},
    }
    if d4_src is not None:
        rec["d4"] = {"src": d4_src, "tf": "r180"}
    return rec


class TestStage1Rec(unittest.TestCase):
    def test_encode_state_canvas_padding_and_gate_clearing(self):
        p = {
            "w": 4, "h": 3, "start": [0, 0], "goal": [0, 3],
            "obstacles": [[0, 1]],
            "gate": {"switch": [1, 0], "gate_cell": [1, 2]},
        }
        s0 = encode_state(p, (0, 0, False))
        self.assertEqual(len(s0), SEQ_LEN)
        self.assertEqual(s0[0], BOS_ID)
        self.assertEqual(s0[7], SEP_ID)
        self.assertEqual(s0[-1], ACT_ID)
        for r in range(CANVAS_H):
            self.assertEqual(s0[HEAD_LEN + r * ROW_STRIDE + CANVAS_W], NL_ID)
        # 踩开关前 K/X 存在，右/下补 #
        c0 = s0[HEAD_LEN:HEAD_LEN + 2 * ROW_STRIDE]
        self.assertEqual(c0[0], GLYPH_TO_ID["S"])
        self.assertEqual(c0[4], GLYPH_TO_ID["#"])
        self.assertEqual(c0[ROW_STRIDE + 0], GLYPH_TO_ID["K"])
        self.assertEqual(c0[ROW_STRIDE + 2], GLYPH_TO_ID["X"])

        # 踩上开关 (hs=True) 后，K/X 清为空地，S 在 (1,0)
        s1 = encode_state(p, (1, 0, True))
        c1 = s1[HEAD_LEN:HEAD_LEN + 2 * ROW_STRIDE]
        self.assertEqual(c1[ROW_STRIDE + 0], GLYPH_TO_ID["S"])
        self.assertEqual(c1[ROW_STRIDE + 2], GLYPH_TO_ID["."])

        # 越界尺寸必须抛 ValueError
        p_bad = dict(p, w=25)
        with self.assertRaises(ValueError):
            encode_state(p_bad, (0, 0, False))

    def test_split_train_val_groups_d4_and_filters_non_train(self):
        recs = []
        for idx in range(10):
            p = {
                "w": 4, "h": 4, "start": [0, 0], "goal": [3, 3],
                "obstacles": [[1, idx % 3]], "gate": None,
            }
            src_id = f"T1-{idx:05d}"
            recs.append(_mk_rec(f"{src_id}_d4id", p, split_role="train", d4_src=src_id, param_hash=f"h_{idx}_id"))
            p_rot = {
                "w": 4, "h": 4, "start": [3, 3], "goal": [0, 0],
                "obstacles": [[2, 3 - (idx % 3)]], "gate": None,
            }
            recs.append(_mk_rec(f"{src_id}_d4r180", p_rot, split_role="train", d4_src=src_id, param_hash=f"h_{idx}_r180"))
        # 混入非 train 角色与非 T1 样本，必须被过滤掉
        p_ood = {"w": 4, "h": 4, "start": [0, 0], "goal": [3, 3], "obstacles": [], "gate": None}
        recs.append(_mk_rec("T1-OOD-1", p_ood, split_role="ood_len"))
        recs.append({"sample_id": "T2-1", "family": "T2", "split_role": "train", "params": {}, "answer": {"ops": [[0, 1, 1]]}})

        tr, va, info = split_train_val_records(recs, seed=20261113, val_ratio=0.2)
        self.assertEqual(info["n_t1_train_records"], 20)
        tr_bases = {base_problem_id(r) for r in tr}
        va_bases = {base_problem_id(r) for r in va}
        self.assertFalse(tr_bases & va_bases)
        self.assertTrue(all(r["split_role"] == "train" and r["family"] == "T1" for r in tr + va))

    def test_model_param_invariance_bidir_and_grad(self):
        cnts = {k: Stage1RecTransformer(d_model=64, d_ff=128, n_heads=2, k_loops=k).count_params()
                for k in (1, 2, 4, 8)}
        self.assertEqual(len(set(cnts.values())), 1)

        m = Stage1RecTransformer(d_model=64, d_ff=128, n_heads=2, k_loops=2).eval()
        ids_a = torch.randint(5, 11, (1, SEQ_LEN), dtype=torch.long)
        ids_b = ids_a.clone()
        ids_b[0, -10] = 8 if int(ids_b[0, -10]) != 8 else 6
        with torch.no_grad():
            ya, _ = m.forward_features(ids_a)
            yb, _ = m.forward_features(ids_b)
        self.assertGreater(float((ya[0, 0] - yb[0, 0]).abs().max()), 1e-6)

        m.train()
        z4 = m(ids_a)
        star = torch.tensor([[True, False, False, False]])
        bad = torch.tensor([[False, True, True, False]])
        gold = torch.tensor([0], dtype=torch.long)
        loss, _, _ = compute_ce_margin_loss(z4, gold, star, bad, gamma=2.0, lam=0.5)
        loss.backward()
        self.assertIsNotNone(m.loop_gate.grad)
        self.assertGreater(float(m.loop_gate.grad.abs().sum()), 0.0)

    def test_core_residual_norm_bounded_across_k(self):
        """跨 K 的 Core 输出残差范数必须有界，否则 K 的单变量对比被"残差膨胀"污染。

        回归背景：修复前 h = h + g*u（g 跨圈共享）使范数随 K 线性增长，
        实测 K=8 进 Exit 层时为 79.0，而 K=1 仅 11.5（比值 6.87）。
        修复后（每圈更新除以 sqrt(K)）比值应明显小于线性增长。
        注意：比值随宽度变化（默认 384 宽实测 ~2.4；窄模型 128 宽 ~2.65），
        故此处用与真实实验相同的默认配置，阈值取 3.0（留余量）——
        关键是"显著低于修复前的 6.87"，而非某个精确数。
        通过 hook 抓真实 forward 中进入 Exit 层的残差，避免测试与实现脱节。
        """
        torch.manual_seed(0)
        final_norm = {}
        for k in (1, 2, 4, 8):
            # 使用默认配置（384/1024/6），与 VPS 实验一致
            m = Stage1RecTransformer(k_loops=k).eval()
            captured = {}

            def _grab(mod, args, out=None):
                captured["h"] = args[0].detach()

            handle = m.exit_layers[0].register_forward_pre_hook(_grab)
            ids = torch.randint(5, 11, (4, SEQ_LEN))
            with torch.no_grad():
                m(ids)
            handle.remove()
            final_norm[k] = float(captured["h"].float().norm(dim=-1).mean())
        ratio = final_norm[8] / final_norm[1]
        # 修复前为 6.87（线性膨胀）；修复后应 < 3.0
        self.assertLess(ratio, 3.0, f"K=8/K=1 残差范数比值 {ratio:.2f} 过大，K 对比被污染")
        # 范数随 K 仍应单调不减（缩放只抑制线性膨胀，不应逆转更新方向）
        self.assertLessEqual(final_norm[1], final_norm[2])
        self.assertLessEqual(final_norm[2], final_norm[4])
        self.assertLessEqual(final_norm[4], final_norm[8])

    def test_loop_embeddings_separable(self):
        """相邻圈嵌入必须可区分（base=10000 时 cos(e0,e1)=0.973，模型几乎分不清第 1/2 圈）。"""
        e = [sinusoidal_loop_embed(k, 384, torch.device("cpu"), torch.float32).flatten() for k in range(8)]
        self.assertLess(float(torch.nn.functional.cosine_similarity(e[0], e[1], dim=0)), 0.96)
        self.assertLess(float(torch.nn.functional.cosine_similarity(e[0], e[7], dim=0)), 0.6)

    def test_vectorized_margin_matches_e18_scalar_hinge(self):
        z4 = torch.tensor([[1.2, -0.3, 0.5, 1.2], [2.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
        gold = torch.tensor([0, 0], dtype=torch.long)
        star = torch.tensor([[True, False, False, True], [True, False, False, False]])
        bad = torch.tensor([[False, True, True, False], [False, False, False, False]])  # 第2条 A_bad 为空

        loss, ce, hi = compute_ce_margin_loss(z4, gold, star, bad, gamma=2.0, lam=0.5)
        lp = torch.log_softmax(z4, dim=-1)
        _, h0 = _soft_hinge(z4[0], lp[0], (0, 3), (1, 2), 2.0)
        _, h1 = _soft_hinge(z4[1], lp[1], (0,), (), 2.0)
        expected_hi = 0.5 * (h0 + h1)
        self.assertAlmostEqual(float(hi), float(expected_hi), places=5)
        self.assertAlmostEqual(float(loss), float(ce + 0.5 * expected_hi), places=5)

    def test_eval_band_exact_length_and_loop_locked(self):
        # 构造一个确定性模型，让其走两步到达目标 vs 往返锁死
        p = {"w": 3, "h": 1, "start": [0, 0], "goal": [0, 2], "obstacles": [], "gate": None}
        rec = _mk_rec("eval_1", p, split_role="ood_len")

        class _LoopModel(Stage1RecTransformer):
            def forward(self, ids: torch.Tensor) -> torch.Tensor:
                # 永远给 L/R 最高分中的 L/R 交替：在 (0,0) 只允许 R，但在 (0,1) 给 L 比 R 高 -> 死循环 (0,0)<->(0,1)
                b = ids.shape[0]
                out = torch.zeros((b, 4), dtype=torch.float32, device=ids.device)
                out[:, 2] = 5.0  # L
                out[:, 3] = 1.0  # R
                return out

        m = _LoopModel(d_model=32, d_ff=64, n_heads=2, k_loops=1)
        res = eval_band(m, [rec], "in", device="cpu")
        self.assertEqual(res["ok"], 0)
        self.assertEqual(res["hit_max_steps"], 1)
        self.assertEqual(res["loop_locked"], 1)

    def test_shell_scripts_lf_and_pipefail(self):
        for name in ("_run_stage1_rec.sh", "_push_stage1_rec.sh"):
            fp = os.path.join(ROOT, name)
            with open(fp, "rb") as f:
                raw = f.read()
            self.assertNotIn(b"\r\n", raw, f"{name} 必须为 LF 换行")
            self.assertIn(b"set -euo pipefail", raw)


if __name__ == "__main__":
    unittest.main()
