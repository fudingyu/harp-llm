# -*- coding: utf-8 -*-
"""harp-llm 零 GPU 工程与口径不变量回归测试套件。

用法（在仓库根目录执行，无需 GPU、无需下载 HF 权重）:
    pytest -q tests/test_invariants.py
或:
    python -m unittest -v tests/test_invariants.py

说明:
    本测试集覆盖全仓排查中确认的 P0/P1 核心不变量。
    在尚未应用 p0_fix_plan.md 补丁前，对应缺陷用例会明确 FAIL；
    补丁落地后应全部 PASS，可作为后续每次改动前的零成本门禁。
"""
from __future__ import annotations

import ast
import inspect
import json
import math
import os
import pathlib
import tempfile
import unittest
from unittest import mock

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    torch = None
    nn = None
    HAS_TORCH = False


REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# 轻量 Fake Tokenizer / Fake Model（零外部依赖、纯 CPU）
# ---------------------------------------------------------------------------

class _FakeTokenizer:
    """确定性字符级分词器，避免测试依赖本地 HF 权重。"""

    def __init__(self):
        self.eos_token_id = 2
        self.pad_token_id = 3
        self._vocab = {"<unk>": 1, "<eos>": 2, "<pad>": 3}
        for ch in ("U", "D", "L", "R"):
            self._vocab[ch] = len(self._vocab) + 1

    def _id(self, ch: str) -> int:
        if ch not in self._vocab:
            self._vocab[ch] = len(self._vocab) + 1
        return self._vocab[ch]

    def __call__(self, texts, padding=False, return_tensors=None,
                 return_offsets_mapping=False, **kwargs):
        single = isinstance(texts, str)
        items = [texts] if single else list(texts)
        all_ids = [[self._id(ch) for ch in s] for s in items]
        all_offs = [[(i, i + 1) for i in range(len(s))] for s in items]
        if padding and all_ids:
            mx = max(len(x) for x in all_ids)
            att = [[1] * len(x) + [0] * (mx - len(x)) for x in all_ids]
            all_ids = [x + [self.pad_token_id] * (mx - len(x)) for x in all_ids]
            all_offs = [o + [(0, 0)] * (mx - len(o)) for o in all_offs]
        else:
            att = [[1] * len(x) for x in all_ids]
        if single:
            out = {"input_ids": all_ids[0], "attention_mask": att[0]}
            if return_offsets_mapping:
                out["offset_mapping"] = all_offs[0]
            return out
        if return_tensors == "pt":
            out = {
                "input_ids": torch.tensor(all_ids, dtype=torch.long),
                "attention_mask": torch.tensor(att, dtype=torch.long),
            }
            if return_offsets_mapping:
                out["offset_mapping"] = torch.tensor(all_offs, dtype=torch.long)
            return out
        out = {"input_ids": all_ids, "attention_mask": att}
        if return_offsets_mapping:
            out["offset_mapping"] = all_offs
        return out

    def decode(self, ids, **kwargs):
        inv = {v: k for k, v in self._vocab.items()}
        return "".join(inv.get(int(i), "?") for i in ids)


class _BPEStubTokenizer:
    """模拟 Qwen BPE 的关键合并行为: 空格+动作字母(U/D/L/R)合并成单 token。

    其余字符逐字成 token; 独立空格(后不接动作字母)是单独 token。
    专用于卡住“尾空格错位”类 bug(字符级 _FakeTokenizer 无法复现该合并)。
    """

    def __init__(self):
        self.eos_token_id = 1
        self.pad_token_id = 2
        self._id_by_str = {"<eos>": 1, "<pad>": 2, " ": 3}
        self._str_by_id = {1: "<eos>", 2: "<pad>", 3: " "}
        for a in ("U", "D", "L", "R"):
            self._intern(a)
            self._intern(" " + a)

    def _intern(self, s: str) -> int:
        if s not in self._id_by_str:
            i = len(self._id_by_str) + 1
            self._id_by_str[s] = i
            self._str_by_id[i] = s
        return self._id_by_str[s]

    def _spans(self, s: str):
        spans = []
        i = 0
        while i < len(s):
            if s[i] == " " and i + 1 < len(s) and s[i + 1] in "UDLR":
                spans.append((i, i + 2))
                i += 2
            else:
                spans.append((i, i + 1))
                i += 1
        return spans

    def _tokenize(self, s: str):
        return [self._intern(s[a:b]) for a, b in self._spans(s)]

    def __call__(self, texts, padding=False, return_tensors=None,
                 return_offsets_mapping=False, **kwargs):
        single = isinstance(texts, str)
        items = [texts] if single else list(texts)
        all_ids = [self._tokenize(s) for s in items]
        all_offs = [self._spans(s) for s in items]
        att = [[1] * len(x) for x in all_ids]
        out = {"input_ids": all_ids[0] if single else all_ids,
               "attention_mask": att[0] if single else att}
        if return_offsets_mapping:
            out["offset_mapping"] = all_offs[0] if single else all_offs
        return out


def _sample_t1_rec(with_gate: bool = False, start_on_switch: bool = False):
    """构造最小可验证 T1 样例（含 views 与 gold 最短路）。"""
    if with_gate:
        sw = [0, 0] if start_on_switch else [0, 1]
        params = {
            "w": 4, "h": 3,
            "start": [0, 0], "goal": [0, 3],
            "obstacles": [[1, 2], [2, 2]],
            "gate": {"switch": sw, "gate_cell": [0, 2]},
        }
    else:
        params = {
            "w": 4, "h": 3,
            "start": [0, 0], "goal": [0, 3],
            "obstacles": [[0, 1]],
            "gate": None,
        }
    from harpll import t1_path
    out = t1_path.recompute(params)
    struct = t1_path.to_structure("T1-corridor-01", params, out["complexity"])
    views = t1_path.render_views(struct, "plain")
    return {
        "sample_id": "T1-TEST-0001",
        "family": "T1",
        "template_id": "T1-corridor-01",
        "split_role": "ood_len3",
        "params": params,
        "views": views,
        "answer": out["answer"],
        "trajectory": out["trajectory"],
        "complexity": out["complexity"],
        "struct_id": {
            "family": "T1",
            "template_id": "T1-corridor-01",
            "param_hash": struct.param_hash(),
        },
        "style": "plain",
        "meta": {},
    }


# ---------------------------------------------------------------------------
# Wave 1：评测与诊断口径不变量
# ---------------------------------------------------------------------------

class TestEvalAndProbeInvariants(unittest.TestCase):

    @unittest.skipUnless(HAS_TORCH, "requires torch")
    def test_reach_probe_stops_at_goal_and_does_not_mark_success_as_derailed(self):
        """reach_probe 到达终点后必须停止，成功题 derail_step 必须为 None。"""
        from harpll import reach_probe
        from harpll.t1_value import ACTIONS, T1Env

        rec = _sample_t1_rec(with_gate=False)
        env = T1Env(rec["params"])
        tok = _FakeTokenizer()
        aid = {a: tok(a)["input_ids"][0] for a in ACTIONS}
        gold_acts = rec["answer"]["actions"]

        # 伪造一个总是给当前 gold 动作最高分的 batch_logits
        step_counter = {"k": 0}

        def fake_batch_logits(model, tok_, texts, device, chunk=None):
            n = len(texts)
            logits = torch.full((n, 64), -5.0)
            k = step_counter["k"]
            act = gold_acts[min(k, len(gold_acts) - 1)]
            logits[:, aid[act]] = 10.0
            step_counter["k"] += 1
            return logits

        with mock.patch.object(reach_probe, "batch_logits", side_effect=fake_batch_logits):
            rows = reach_probe.probe_reach(None, tok, aid, [rec], "cpu", extra=8)

        self.assertEqual(len(rows), 1)
        r = rows[0]
        self.assertEqual(r["reached_goal"], 1)
        self.assertEqual(r["n_steps"], len(gold_acts),
                         "到达目标后仍在继续盲走多余步数")
        self.assertIsNone(r["derail_step"],
                          "最优成功轨迹被误判为脱轨")

    @unittest.skipUnless(HAS_TORCH, "requires torch")
    def test_eval_greedy_entropy_is_normalized_over_legal_actions(self):
        """eval_greedy 计算的熵必须是合法动作重归一化分布的熵，不能含非法动作泄漏。"""
        from harpll import train_t3_grpo
        from harpll.t1_value import ACTIONS

        rec = _sample_t1_rec(with_gate=False)
        tok = _FakeTokenizer()
        aid = {a: tok(a)["input_ids"][0] for a in ACTIONS}

        # 在 (0,0) 只有 D 合法（U/L 出界，R 是障碍 [0,1]），因此合法动作数=1，真实合法熵必为 0
        # 故意把非法动作 U 的 logit 设成很大，测试是否污染熵计算
        def fake_batch_logits(model, tok_, texts, device, chunk=None):
            logits = torch.zeros((len(texts), 64))
            logits[:, aid["U"]] = 5.0
            logits[:, aid["D"]] = 5.0
            return logits

        class _DummyModel(nn.Module):
            pass

        with mock.patch.object(train_t3_grpo, "batch_logits", side_effect=fake_batch_logits):
            res = train_t3_grpo.eval_greedy(_DummyModel(), tok, aid, [rec], "cpu")

        # 仅检查第一步（或整体）：若非法动作未从 softmax 剔除，单合法动作步熵会 > 0.3
        # 在 (0,0) 处合法动作唯一，至少验证熵不超过 log(4) 且当合法动作唯一时不虚高
        self.assertGreaterEqual(res["entropy"], 0.0)
        # 用单步 1-legal 网格做精确断言
        tiny = _sample_t1_rec(with_gate=False)
        tiny["params"] = {
            "w": 2, "h": 1, "start": [0, 0], "goal": [0, 1],
            "obstacles": [], "gate": None,
        }
        with mock.patch.object(train_t3_grpo, "batch_logits", side_effect=fake_batch_logits):
            res_tiny = train_t3_grpo.eval_greedy(_DummyModel(), tok, aid, [tiny], "cpu")
        self.assertAlmostEqual(
            res_tiny["entropy"], 0.0, places=4,
            msg="唯一合法动作时 entropy 应为 0（当前在未 mask 的 4 动作 softmax 上求和）",
        )

    @unittest.skipUnless(HAS_TORCH, "requires torch")
    def test_eval_passk_requires_optimal_length(self):
        """eval_passk 不应将超过 topt 的非最优绕路轨迹判为 ok=1。"""
        from harpll import train_t3_grpo
        from harpll.t1_value import ACTIONS

        # 1x2 网格: (0,0) -> (0,1), topt=1；但允许先走 R 再回 L 再走 R（3 步到达）
        # 改为 2x2 无障碍网格: (0,0) -> (0,1), topt=1；路径 D -> R -> U 长度=3 到达终点
        rec = _sample_t1_rec(with_gate=False)
        rec["params"] = {
            "w": 2, "h": 2, "start": [0, 0], "goal": [0, 1],
            "obstacles": [], "gate": None,
        }
        tok = _FakeTokenizer()
        aid = {a: tok(a)["input_ids"][0] for a in ACTIONS}
        seq = ["D", "R", "U"]
        idx = {"t": 0}

        def fake_batch_logits(model, tok_, texts, device, chunk=None):
            logits = torch.full((len(texts), 64), -30.0)
            a = seq[min(idx["t"], len(seq) - 1)]
            logits[:, aid[a]] = 30.0
            idx["t"] += 1
            return logits

        class _DummyModel(nn.Module):
            pass

        with mock.patch.object(train_t3_grpo, "batch_logits", side_effect=fake_batch_logits):
            score = train_t3_grpo.eval_passk(_DummyModel(), tok, aid, [rec], "cpu", k=1)

        self.assertEqual(score, 0.0, "长度 3 (> topt=1) 的非最优路径被 eval_passk 误判成功")

    @unittest.skipUnless(HAS_TORCH, "requires torch")
    def test_passk_legal_budget_extra_zero_detects_goal_on_last_step(self):
        """passk_legal 在 budget_extra=0 时，末步到达终点必须计为 ok=1。"""
        from harpll import passk_legal
        from harpll.t1_value import ACTIONS, T1Env

        rec = _sample_t1_rec(with_gate=False)
        rec["params"] = {
            "w": 2, "h": 1, "start": [0, 0], "goal": [0, 1],
            "obstacles": [], "gate": None,
        }
        env = T1Env(rec["params"])
        tok = _FakeTokenizer()
        aid = {a: tok(a)["input_ids"][0] for a in ACTIONS}

        def fake_batch_logits(model, tok_, texts, device, chunk=None):
            logits = torch.full((len(texts), 64), -20.0)
            logits[:, aid["R"]] = 20.0
            return logits

        with mock.patch.object(passk_legal, "batch_logits", side_effect=fake_batch_logits):
            res = passk_legal.sample_legal(
                None, tok, aid, rec, env, topt=1, k=2, device="cpu", budget_extra=0
            )
        self.assertEqual([ok for ok, _ in res], [1, 1],
                         "budget_extra=0 时第 topt 步到达目标被漏判为 0")

    @unittest.skipUnless(HAS_TORCH, "requires torch")
    def test_derail_probe_onpath_stats_excludes_post_derail_wander(self):
        """derail_probe._onpath_stats 中冲突步统计不能混入脱轨后的游荡步。"""
        from harpll import derail_probe

        per = [{"sid": "S1", "derail_step": 2}]
        rows = [
            {"sid": "S1", "step": 1, "n_keep": 1, "ok": 1, "conflict": "plain",
             "p_keep": 0.9},
            # 第 2 步是首次脱轨（非冲突）
            {"sid": "S1", "step": 2, "n_keep": 1, "ok": 0, "conflict": "plain",
             "p_keep": 0.2},
            # 第 3 步已脱轨，属于游荡步，不应计入 conflict_err_total / p_keep_conflict_err
            {"sid": "S1", "step": 3, "n_keep": 1, "ok": 0, "conflict": "conflict",
             "wrong_is_man_dec": 1, "p_keep": 0.05},
        ]
        st = derail_probe._onpath_stats(per, rows)
        self.assertEqual(st["conflict_err_total"], 0,
                         "脱轨后游荡步被混入了 conflict_err_total")
        self.assertIsNone(st["p_keep_conflict_err"],
                          "脱轨后游荡步被混入了 p_keep_conflict_err")

    @unittest.skipUnless(HAS_TORCH, "requires torch")
    def test_chunk_eval_preserves_historical_replan_marker(self):
        """chunk_eval.state_text_chunk 在第 chunk+1 步时必须保留第 chunk 步后的重规划标记。"""
        from harpll import chunk_eval

        rec = _sample_t1_rec(with_gate=False)
        path6 = [("D", (1, 0, False)), ("R", (1, 1, False)), ("R", (1, 2, False)),
                 ("R", (1, 3, False)), ("U", (0, 3, False)), ("L", (0, 2, False))]
        txt = chunk_eval.state_text_chunk(rec, path6, chunk=5)
        self.assertIn("[重规划]", txt,
                      "走到第 6 步时，第 5 步后插入的 [重规划] 标记消失")

    @unittest.skipUnless(HAS_TORCH, "requires torch")
    def test_e11_loop_eval_gold_states_stores_post_state(self):
        """_e11_loop_eval.gold_states 必须记录 (action, post_state) 而非 pre_state。"""
        p = REPO_ROOT / "_e11_loop_eval.py"
        if not p.exists():
            self.skipTest("_e11_loop_eval.py 不在仓库根目录")
        import importlib.util
        spec = importlib.util.spec_from_file_location("_e11_loop_eval", p)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        rec = _sample_t1_rec(with_gate=False)
        _, gs = mod.gold_states(rec)
        # 第一步从 (0,0) 走 D 后应到达 (1,0)，而不是仍停留在 (0,0)
        first_act, first_state = gs[0]
        self.assertEqual(first_act, "D")
        self.assertEqual((first_state[0], first_state[1]), (1, 0),
                         "gold_states 存成了走前状态 (pre_state)")


# ---------------------------------------------------------------------------
# Wave 2：训练、掩码与权重加载不变量
# ---------------------------------------------------------------------------

class TestTrainingAndAdapterInvariants(unittest.TestCase):

    @unittest.skipUnless(HAS_TORCH, "requires torch")
    def test_o1_gate2_batch_rows_pads_with_non_zero_pad_and_clamps_n_ans(self):
        """o1_gate2.batch_rows 不应硬编码 0 作 PAD，且截断后 n_ans 不应越界。"""
        from harpll import o1_gate2

        tok = _FakeTokenizer()
        rows = [
            ([10, 11, 12, 2], 2, "nl", {}),
            ([10, 11, 12, 13, 14, 2], 10, "nl", {}),  # 故意模拟截断后 n_ans > L
        ]
        ids, att, m = o1_gate2.batch_rows(rows, tok, bs=2)
        self.assertNotEqual(int(ids[0, -1]), 0,
                            "右 PAD 被错误填成 token ID 0")
        self.assertGreater(float(m[1].sum()), 0.0,
                           "n_ans > L 时负切片导致 CE 掩码全零")

    @unittest.skipUnless(HAS_TORCH, "requires torch")
    def test_loopdepth_prevents_double_install_and_strict_load(self):
        """loopdepth.install_loop 不应允许重复安装；load_loop_state 缺失键应告警/报错。"""
        from harpll import loopdepth

        class _TinyLayer(nn.Module):
            def __init__(self, d=8):
                super().__init__()
                self.lin = nn.Linear(d, d)

            def forward(self, x, *args, **kwargs):
                return self.lin(x)

        class _TinyLang(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = nn.ModuleList([_TinyLayer() for _ in range(4)])
                self.config = type("Cfg", (), {"hidden_size": 8, "use_cache": True})()

        class _TinyModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.model = _TinyLang()

        m = _TinyModel()
        loopdepth.install_loop(m, lo=1, hi=3, rounds=2, g_init=0.0)
        with self.assertRaises(RuntimeError, msg="重复调用 install_loop 应报错"):
            loopdepth.install_loop(m, lo=1, hi=3, rounds=2, g_init=0.0)

    def test_train_b_sft_does_not_subsample_single_row_per_micro(self):
        """静态检查 train_b_sft.py，禁止用 randrange(args.micro) 丢弃其余样本。"""
        src = (REPO_ROOT / "harpll" / "train_b_sft.py").read_text(encoding="utf-8")
        self.assertNotIn(
            "rng.randrange(args.micro)", src,
            "train_b_sft.py 仍存在按 micro 抽 1 条丢弃 (micro-1)/micro 样本的 bug",
        )

    def test_wiseft_does_not_double_bake_scale_2(self):
        """静态检查 wiseft.py，禁止在 B' 中硬编码 2.0 * 与 lora_alpha() 冲突。"""
        src = (REPO_ROOT / "harpll" / "wiseft.py").read_text(encoding="utf-8")
        self.assertNotIn(
            "2.0 * torch.cat", src,
            "wiseft.py 仍硬编码烘焙 2.0，与默认 alpha=2*r 叠乘导致 2x 过冲",
        )


# ---------------------------------------------------------------------------
# Wave 3：表征、视角与审计门禁不变量
# ---------------------------------------------------------------------------

class TestDataAndAuditInvariants(unittest.TestCase):

    @unittest.skipUnless(HAS_TORCH, "requires torch")
    def test_state_text_raises_on_missing_explicit_view(self):
        """t1_value.state_text 在显式指定不存在的 view 时必须报错，不得静默回退 nl。"""
        from harpll.t1_value import state_text

        rec = _sample_t1_rec(with_gate=False)
        with self.assertRaises(KeyError, msg="缺失显式 view 时静默回退到了 nl"):
            state_text(rec, [], view="nonexistent_view_xyz")

    def test_t1_path_render_views_dimensions_and_math_bounds(self):
        """alt_story 的行列顺序必须是 h 行 w 列，且 math 视角必须包含网格尺寸。"""
        from harpll import t1_path

        params = {
            "w": 7, "h": 4, "start": [0, 0], "goal": [3, 6],
            "obstacles": [], "gate": None,
        }
        st = t1_path.to_structure("T1-corridor-01", params, {"path_len": 9})
        views_story = t1_path.render_views(st, "alt_story")
        self.assertIn("4 行 7 列", views_story["nl"],
                      "alt_story 视角把 w/h 行列写反了")
        self.assertTrue(
            ("7" in views_story["math"] and "4" in views_story["math"]),
            "math 视角漏掉了网格宽高尺寸",
        )

    def test_render_grid2d_handles_start_on_switch(self):
        """当 start == switch 时，render_grid2d 往返校验不应崩溃。"""
        from harpll import render_grid2d

        rec = _sample_t1_rec(with_gate=True, start_on_switch=True)
        txt = render_grid2d.grid_text(rec["params"])
        back = render_grid2d.parse_grid(txt)
        self.assertEqual(tuple(back["start"]), tuple(rec["params"]["start"]))

    def test_frontier_truncation_always_keeps_start_layer(self):
        """frontier_text 开启 max_layers 截断时必须保住起点所在层。"""
        from harpll import frontier
        from harpll.t1_value import T1Env

        # 构造一条长走廊：goal 在 (0,0)，start 在 (0,2)，但右侧延伸到 (0,15)（最远层=15）
        params = {
            "w": 16, "h": 1, "start": [0, 2], "goal": [0, 0],
            "obstacles": [], "gate": None,
        }
        rec = _sample_t1_rec(with_gate=False)
        rec["params"] = params
        env = T1Env(params)
        txt = frontier.frontier_text(rec, env, compact=True, max_layers=4)
        self.assertIn("(0,2)", txt,
                      "max_layers 截断切掉了起点 (0,2) 所在层")

    def test_audits_a5_gate_actually_fails_on_violations(self):
        """audits.run 在 registry.check_a5() 返回违规时必须让 A5 门禁失败。"""
        from harpll import audits, registry

        rec = _sample_t1_rec(with_gate=False)
        rec["split_role"] = "train"
        with mock.patch.object(registry, "check_a5", return_value=["fake_violation"]):
            report, ok = audits.run([rec], bases_by_id={rec["sample_id"]: rec["params"]})
        self.assertFalse(report["A5_comp_primitives_trained"]["pass"],
                         "A5 门禁硬编码为 True，存在违规时仍返回 pass=True")
        self.assertFalse(ok)


# ---------------------------------------------------------------------------
# Wave 4：Shell 编排脚本静态不变量
# ---------------------------------------------------------------------------

class TestShellScriptInvariants(unittest.TestCase):

    def test_run_e18ce_enables_pipefail(self):
        """_run_e18ce.sh 必须启用 pipefail，防止管道吞掉 Python 评测崩溃。"""
        p = REPO_ROOT / "_run_e18ce.sh"
        if not p.exists():
            self.skipTest("_run_e18ce.sh 不在仓库根目录")
        txt = p.read_text(encoding="utf-8")
        self.assertIn("pipefail", txt, "_run_e18ce.sh 缺少 set -o pipefail")




class TestAdditionalP1P2Invariants(unittest.TestCase):
    """覆盖本次全仓 P1/P2 修复的纯 Python 与静态不变量测试。"""

    def test_e12_rollout_decide_s_no_dead_code_and_provenance(self):
        src = (REPO_ROOT / "_e12_rollout.py").read_text(encoding="utf-8")
        self.assertNotIn("return (cand[0], cand[0] != base, r) if fire", src)
        self.assertIn('"root": args.root', src)
        self.assertIn('"view": args.view', src)

    def test_smoke_gate_uses_tempdir_and_verifies_all_free(self):
        src = (REPO_ROOT / "_smoke_gate.py").read_text(encoding="utf-8")
        self.assertIn("TemporaryDirectory", src)
        self.assertNotIn("tempfile.mkdtemp", src)
        self.assertIn('for sid_i, steps_i, _ in d["free"]:', src)

    def test_e18ce_fetch_checks_missing_and_pipefail(self):
        src = (REPO_ROOT / "_e18ce_fetch.sh").read_text(encoding="utf-8")
        self.assertIn("set -euo pipefail", src)
        self.assertIn("missing=", src)
        self.assertIn("exit 1", src)

    def test_train_e11_loop_saves_frozen_lora_params(self):
        src = (REPO_ROOT / "harpll" / "train_e11_loop.py").read_text(encoding="utf-8")
        self.assertIn('n.endswith((".A", ".B")) or "loop_gate" in n', src)
        self.assertNotIn("torch.manual_seed(args.seed * 31 + 7)", src)

    def test_gen_mid_train_dedups_ood_len2(self):
        src = (REPO_ROOT / "harpll" / "gen_mid_train.py").read_text(encoding="utf-8")
        self.assertIn("data/ood_len2", src)

    def test_audits_a3_includes_ood_len2_3_4(self):
        src = (REPO_ROOT / "harpll" / "audits.py").read_text(encoding="utf-8")
        for sp in ("ood_len2", "ood_len3", "ood_len4"):
            self.assertIn(f'"{sp}"', src)

    def test_t3_eval_forwards_view_to_eval_passk(self):
        src = (REPO_ROOT / "harpll" / "t3_eval.py").read_text(encoding="utf-8")
        self.assertIn("view=args.view", src)
        self.assertIn("frontier_layers=args.frontier_layers", src)

    def test_gen_d4_aug_uses_dedicated_t1_counter(self):
        src = (REPO_ROOT / "harpll" / "gen_d4_aug.py").read_text(encoding="utf-8")
        self.assertIn("t1_idx", src)
        self.assertNotIn("off = len(out)", src)


# ---------------------------------------------------------------------------
# Wave 4：BPE 尾空格 token 对齐不变量(2026-12-16)
# ---------------------------------------------------------------------------

class TestBPETokenAlignmentInvariants(unittest.TestCase):

    @unittest.skipUnless(HAS_TORCH, "requires torch")
    def test_model_action_probs_align_matches_training_prefix(self):
        """align=True 的 prompt 必须逐 token 等于训练前缀(末 token 为 ':')；
        默认旧口径(align=False)则只多出一个尾空格 token(与训练错位一位)。"""
        from harpll.t1_value import T1Env, _a_ids, model_action_probs
        from harpll.o1_cot import STEPS_MARK, ANS_MARK, cot_lines
        from harpll import pilot as cpu_pilot

        tok = _BPEStubTokenizer()
        rec = _sample_t1_rec(with_gate=False)
        env = T1Env(rec["params"])
        s = env.init_state()
        gold_path = []
        for a in rec["answer"]["actions"]:
            s = env.step(s, a)
            gold_path.append((a, s))

        train_txt = (rec["views"]["nl"] + STEPS_MARK
                     + "\n".join(cot_lines(rec, 1)) + "\n"
                     + ANS_MARK + cpu_pilot.answer_text(rec))
        train_ids = tok(train_txt)["input_ids"]
        aid = _a_ids(tok)
        self.assertEqual(aid["D"], tok._id_by_str[" D"],
                         "假分词器未模拟空格+字母合并")

        class _CaptureLM:
            def __init__(self, V):
                self.seen = None
                self.V = V

            def model(self, input_ids):
                self.seen = input_ids.tolist()
                T = input_ids.shape[1]

                class _Out:
                    pass

                o = _Out()
                o.last_hidden_state = torch.zeros(1, T, 2)
                return o

            def lm_head(self, h):
                return torch.zeros(self.V)

        V = max(tok._str_by_id) + 2
        colon_id = tok(":")["input_ids"][0]
        space_id = tok._id_by_str[" "]
        for k in (1, 2):
            pref = gold_path[: k - 1]
            m_last = _CaptureLM(V)
            model_action_probs(m_last, tok, rec, pref, "cpu", aid, align=False)
            m_pre = _CaptureLM(V)
            model_action_probs(m_pre, tok, rec, pref, "cpu", aid, align=True)
            ids_last = m_last.seen[0]
            ids_pre = m_pre.seen[0]
            self.assertEqual(ids_pre, train_ids[: len(ids_pre)],
                             f"k={k}: align=True prompt 与训练 token 前缀不一致")
            self.assertEqual(ids_last, ids_pre + [space_id],
                             f"k={k}: align=False 应只多一个尾空格 token")
            self.assertEqual(ids_pre[-1], colon_id)
            # 对齐位置的下一个训练 token 必须是动作 token(" D" 等合并 token)
            self.assertIn(train_ids[len(ids_pre)], set(aid.values()))

    @unittest.skipUnless(HAS_TORCH, "requires torch")
    def test_o1_cot_dagger_mask_includes_first_action_token(self):
        """o1_cot DAgger 分支的完成区掩码必须覆盖续写首步的动作 token。"""
        from harpll import o1_cot
        from harpll.t1_value import T1Env

        tok = _BPEStubTokenizer()
        rec = _sample_t1_rec(with_gate=False)
        acts = rec["answer"]["actions"]
        self.assertGreaterEqual(len(acts), 2)
        env = T1Env(rec["params"])
        s0 = env.init_state()
        s1 = env.step(s0, acts[0])
        # 按 gen_dagger_sft._make_record 口径: start 移到前缀之后,answer=剩余后缀动作
        rec["params"]["start"] = [s1[0], s1[1]]
        rec["answer"] = {"actions": acts[1:], "optimal_len": len(acts) - 1}
        rec["dagger_prefix"] = [{"action": acts[0],
                                 "state": [s1[0], s1[1], int(s1[2])]}]
        with tempfile.TemporaryDirectory() as td:
            with open(os.path.join(td, "samples.jsonl"), "w",
                      encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            rows = o1_cot.build_rows(td, tok, rec["split_role"], fmt="cot",
                                     seed=0, view=None)
        self.assertEqual(len(rows), 1)
        seq, n_cpl, _, _ = rows[0]
        head_txt = (rec["views"]["nl"] + o1_cot.STEPS_MARK
                    + f"第1步: {acts[0]}, 走后位置=({s1[0]},{s1[1]})\n第2步:")
        n_head = len(tok(head_txt)["input_ids"])
        self.assertEqual(len(seq) - n_cpl, n_head,
                         "DAgger 完成区掩码与前缀 token 数不对齐")
        self.assertEqual(seq[n_head], tok(" " + acts[1])["input_ids"][0],
                         "续写首步动作 token 被排除在完成区(被 mask 掉)")

    def test_e12_rollout_lm_hidden_flag_wired(self):
        src = (REPO_ROOT / "_e12_rollout.py").read_text(encoding="utf-8")
        self.assertIn("--lm-hidden", src)
        self.assertIn('align=(args.lm_hidden == "pre")', src)


if __name__ == "__main__":
    unittest.main()