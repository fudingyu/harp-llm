# -*- coding: utf-8 -*-
"""E21 (路线 B) 零 torch 纯 Python 不变量单元测试。"""
from __future__ import annotations

import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from harpll.t1_value import T1Env
from harpll.train_e21_anchor import (
    ANCHOR_PREFIX,
    ANCHOR_SEP,
    anchor_argmin,
    anchor_cot_lines,
    anchor_values,
    format_anchor,
    parse_anchor,
    state_text_anchor,
    step_prompt_prefix,
)


def _make_gate_rec() -> dict:
    # 3x3 网格: S=(0,0), K=(1,0), 门=(1,2), 障碍=(0,1),(2,1), G=(0,2)
    # 路径: D(踩K) -> D(2,0)? 不, (1,0)->(1,1)->(1,2 门已开)->(0,2 G) = D,R,R,U (4步)
    return {
        "sample_id": "test_e21_gate",
        "family": "T1",
        "template_id": "t1_gate",
        "split_role": "train",
        "params": {
            "w": 3,
            "h": 3,
            "start": [0, 0],
            "goal": [0, 2],
            "obstacles": [[0, 1], [2, 1]],
            "gate": {"switch": [1, 0], "gate_cell": [1, 2]},
        },
        "views": {
            "nl": "nl_stub",
            "nl_grid2d": "S#G\nK.M\n.#.",
        },
        "answer": {"actions": ["D", "R", "R", "U"], "unreachable": False},
    }


class TestRouteBAnchorInvariants(unittest.TestCase):
    def test_anchor_values_abs_and_delta_with_gate_unlock(self):
        rec = _make_gate_rec()
        env = T1Env(rec["params"])
        s0 = env.init_state()  # (0,0,False)
        # s0 仅 D=(1,0) 合法(U/L 越界, R=(0,1) 障碍); D 后剩余 3 步
        v_abs = anchor_values(env, s0, mode="abs")
        self.assertEqual(v_abs, {"U": "X", "D": 3, "L": "X", "R": "X"})
        v_del = anchor_values(env, s0, mode="delta")
        self.assertEqual(v_del, {"U": "X", "D": -1, "L": "X", "R": "X"})

        # 走 D 到 (1,0,True) 踩开开关;再走 R 到 (1,1,True),此时 R=(1,2 门) 合法且剩余 1 步
        s1 = env.step(s0, "D")
        s2 = env.step(s1, "R")
        v2 = anchor_values(env, s2, mode="abs")
        self.assertEqual(v2["R"], 1)
        self.assertEqual(v2["U"], "X")
        self.assertEqual(v2["D"], "X")
        self.assertEqual(v2["L"], 3)

    def test_format_and_parse_roundtrip_and_argmin(self):
        vals = {"U": 12, "D": 10, "L": "X", "R": 10}
        txt = format_anchor(vals, mode="abs")
        self.assertEqual(txt, "U=12,D=10,L=X,R=10")
        parsed = parse_anchor(txt + " -> 动作: D")
        self.assertEqual(parsed, vals)
        self.assertEqual(anchor_argmin(parsed, ["U", "D", "R"]), ["D", "R"])

        # delta 模式带正号往返
        dvals = {"U": -1, "D": 1, "L": "INF", "R": "X"}
        dtxt = format_anchor(dvals, mode="delta")
        self.assertEqual(dtxt, "U=-1,D=+1,L=INF,R=X")
        self.assertEqual(parse_anchor(dtxt), dvals)
        self.assertEqual(anchor_argmin(parse_anchor(dtxt), ["U", "D", "L"]), ["U"])

    def test_cot_lines_match_state_text_and_step_prefix(self):
        rec = _make_gate_rec()
        lines = anchor_cot_lines(rec, 1, anchor_mode="abs")
        self.assertEqual(len(lines), 4)
        self.assertIn(ANCHOR_PREFIX, lines[0])
        self.assertIn(ANCHOR_SEP + "D, 走后位置=(1,0)", lines[0])

        # 推理前缀必须逐字节匹配训练文本前缀
        p1 = step_prompt_prefix(rec, [], view="nl_grid2d")
        train_prefix = rec["views"]["nl_grid2d"] + "\n步骤：\n" + "\n".join(lines) + "\n"
        self.assertTrue(train_prefix.startswith(p1))

        # 第 2 步历史拼装后仍逐字节对齐
        anc1 = lines[0].split(ANCHOR_PREFIX, 1)[1].split(ANCHOR_SEP, 1)[0]
        p2 = step_prompt_prefix(rec, [(anc1, "D", (1, 0))], view="nl_grid2d")
        self.assertTrue(train_prefix.startswith(p2))

        # 生成前缀必须止于无空格的 "四邻D:"(尾空格会成 token 220,与训练 token 边界错位)
        self.assertTrue(p1.endswith("第1步: 四邻D:"))
        self.assertFalse(p1.endswith(" "))
        self.assertTrue(p2.endswith("第2步: 四邻D:"))
        # 动作读出前缀必须止于 "动作:"(不帶尾空格)
        act_p1 = p1 + " " + anc1 + ANCHOR_SEP.rstrip()
        self.assertTrue(train_prefix.startswith(act_p1))
        self.assertFalse(act_p1.endswith(" "))
        # 答案标记必须与 E18/E20 语料一致(全角冒号)
        from harpll.train_e21_anchor import ANS_MARK
        self.assertEqual(ANS_MARK, "\n答案：")

    def test_state_text_anchor_rejects_missing_explicit_view(self):
        rec = _make_gate_rec()
        with self.assertRaises(KeyError):
            state_text_anchor(rec, [], view="nonexistent_view")

    def test_run_script_has_pipefail_and_lf(self):
        sh_path = os.path.join(ROOT, "_run_e21_anchor.sh")
        with open(sh_path, "rb") as f:
            raw = f.read()
        self.assertNotIn(b"\r\n", raw, "_run_e21_anchor.sh 必须为 LF 换行")
        self.assertIn(b"set -euo pipefail", raw)


if __name__ == "__main__":
    unittest.main()
