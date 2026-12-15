"""确定性测试: oracle 手工核算 + 切分/审计/反事实/端到端。

运行（项目根目录）: python tests/test_core.py
全部通过打印 PASS 并 exit 0。
"""
import json
import os
import random
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from harpll import audits, counterfactual, registry, splits, t1_path, t2_transfer, t4_program
from harpll.structure import Structure, leaf_diff
from harpll.gen import main as gen_main


def test_t1_oracle_basics():
    params = {"w": 5, "h": 5, "start": [0, 0], "goal": [4, 4],
              "obstacles": [[0, 2], [1, 2], [2, 2]], "gate": None}
    # 手工核算: 必须在第 3 行或第 4 行跨过 c=2 → 最短 8 步
    assert t1_path.bfs_dist(params) == 8, "最短路应为 8"
    actions, cells = t1_path.canonical_path(params)
    assert len(actions) == 8 and cells[0] == (0, 0) and cells[-1] == (4, 4)
    v = t1_path.verify(params, actions)
    assert v["ok"] and v["optimal"], f"gold 路径应合法且最优: {v}"
    # 撞障碍
    bad = actions[:len(actions)]
    # 强制走进 (0,2)（障碍）: U,R 会出界/撞墙 → 直接构造
    v2 = t1_path.verify(params, ["R", "R"])  # (0,1)→(0,2) 障碍
    assert not v2["ok"] and v2["reason"] == "obstacle"
    v3 = t1_path.verify(params, ["U"])      # 出界
    assert not v3["ok"] and v3["reason"] == "out_of_bounds"
    v4 = t1_path.verify(params, ["X"])      # 非法动作
    assert not v4["ok"] and v4["reason"] == "bad_action"
    # 次优路径: 开头绕一步再折返（(1,0)→(0,0)）→ 10 步合法但非最优
    longer = ["D", "U"] + actions
    v5 = t1_path.verify(params, longer)
    assert v5["ok"] and v5.get("optimal") is False, f"次优路径判定错误: {v5}"


def test_t1_gate_rule():
    params = {"w": 5, "h": 5, "start": [0, 0], "goal": [4, 4],
              "obstacles": [[0, 2], [1, 2], [3, 2], [4, 2]],
              "gate": {"switch": [0, 1], "gate_cell": [2, 2]}}
    # 门锁死时 c=2 整列不可通 → 门是割点
    locked = dict(params); locked["obstacles"] = sorted(
        params["obstacles"] + [[2, 2]])
    assert t1_path.bfs_dist(locked) is None, "锁门时应不可达（割点）"
    # 未刷卡进门 → gate_locked（(2,0)→(2,1)→(2,2) 未经开关）
    v = t1_path.verify(params, ["D", "D", "R", "R"])
    assert not v["ok"] and v["reason"] == "gate_locked", v
    # 手工核算: start→switch(1) + switch→gate(3) + gate→goal(4) = 8
    d = t1_path.bfs_dist(params)
    assert d == 8, f"过门最短路应为 8, 实得 {d}"
    actions, _ = t1_path.canonical_path(params)
    v2 = t1_path.verify(params, actions)
    assert v2["ok"] and v2["optimal"]


def test_t2_oracle_basics():
    p = {"n": 2, "init": [3, 0], "caps": [5, 5], "edges": [[0, 1]],
         "rules": [], "goal": [0, 3], "max_steps": 3}
    assert t2_transfer.verify(p, [[0, 1, 3]])["ok"]
    assert not t2_transfer.verify(p, [[0, 1, 4]])["ok"]      # 源不足
    assert not t2_transfer.verify(p, [[1, 0, 1]])["ok"]      # 非法边
    assert not t2_transfer.verify(p, [[0, 1, 0]])["ok"]      # 零数量
    assert t2_transfer.bfs_min_steps(p) == 1
    assert t2_transfer.canonical_plan(p) == [[0, 1, 3]]


def test_t2_rule_threshold():
    p = {"n": 3, "init": [2, 1, 0], "caps": [9, 9, 9],
         "edges": [[0, 1], [1, 2]],
         "rules": [{"type": "threshold", "cont": 1, "k": 2}],
         "goal": [1, 0, 2], "max_steps": 4}
    # 未达阈值直接转出 c1 → 违规
    v = t2_transfer.verify(p, [[1, 2, 1]])
    assert not v["ok"] and v["reason"] == "rule_violation", v
    # 先补足 c1 到 2 再转出 → 合法
    v2 = t2_transfer.verify(p, [[0, 1, 1], [1, 2, 2]])
    assert v2["ok"], v2
    assert t2_transfer.bfs_min_steps(p) == 2


def test_t4_interpret():
    prog = [["set", "x0", 3], ["set", "x1", 0],
            ["if", "x0", ">=", 2, [["add", "x1", 1]], [["add", "x1", -1]]]]
    vars, _, _, _ = t4_program.interpret(prog)
    assert vars["x1"] == 1
    p = {"prog": prog, "query_var": "x1"}
    assert t4_program.verify(p, 1)["ok"]
    assert not t4_program.verify(p, 2)["ok"]
    prog2 = [["set", "x0", 0], ["repeat", 3, [["add", "x0", 1]]]]
    vars2, _, _, iters = t4_program.interpret(prog2)
    assert vars2["x0"] == 3 and iters == 3
    # 分支在循环内: iter1 走 else(x0 0→1), iter2/3 走 then(x1 +1)
    prog3 = [["set", "x0", 0], ["set", "x1", 0],
             ["repeat", 3, [["if", "x0", ">=", 1,
                             [["add", "x1", 1]], [["add", "x0", 1]]]]]]
    vars3, _, taken, _ = t4_program.interpret(prog3)
    assert vars3["x1"] == 2 and vars3["x0"] == 1 and taken == 3


def test_struct_hash_stable():
    a = Structure("T2", "T2-chain-01", {"n": 2, "init": [3, 0], "caps": [5, 5]})
    b = Structure("T2", "T2-chain-01", {"caps": [5, 5], "init": [3, 0], "n": 2})
    assert a.param_hash() == b.param_hash(), "键序不应影响哈希"
    c = Structure("T2", "T2-chain-01", {"n": 2, "init": [2, 0], "caps": [5, 5]})
    assert a.param_hash() != c.param_hash()


def test_counterfactual_single_atom():
    rng = random.Random(7)
    # T4
    base = t4_program.gen("T4-branch-01", rng, registry.bucket("T4-branch-01", "train"))
    base["_family"] = "T4"
    cf = counterfactual.make_counterfactual(base, rng)
    assert cf is not None
    assert len(leaf_diff(base["params"], cf["params"])) == 1
    assert isinstance(cf["meta_cf"]["flip"], bool)
    # T1（障碍为排序列表, 用集合语义单原子比较）
    base1 = t1_path.gen("T1-corridor-01", rng,
                        registry.bucket("T1-corridor-01", "train"))
    base1["_family"] = "T1"
    cf1 = counterfactual.make_counterfactual(base1, rng)
    assert cf1 is not None
    assert counterfactual.single_atom_diff("T1", base1["params"],
                                           cf1["params"]) == 1


def test_t1_detour_enforced():
    """生成的走廊样本必须强制绕行（装饰性障碍=0）。"""
    rng = random.Random(11)
    for _ in range(5):
        out = t1_path.gen("T1-corridor-01", rng,
                          registry.bucket("T1-corridor-01", "train"))
        assert out["complexity"]["detour"] >= 1, "走廊样本必须 detour≥1"


def test_t2_rules_binding():
    """生成的规则样本必须绑定（去掉规则后最短步数严格变短）。"""
    rng = random.Random(12)
    for tid in ("T2-rule-threshold-01", "T2-rule-order-01"):
        out = t2_transfer.gen(tid, rng, registry.bucket(tid, "train"))
        p_wo = dict(out["params"]); p_wo["rules"] = []
        ms_wo = t2_transfer.bfs_min_steps(p_wo)
        ms = out["complexity"]["min_steps"]
        assert ms_wo is not None and ms > ms_wo, f"{tid} 规则必须绑定"
    # 长度验收: 实际 plan 长度落在桶区间内
    out2 = t2_transfer.gen("T2-chain-01", rng, registry.bucket("T2-chain-01", "train"))
    lo, hi = registry.bucket("T2-chain-01", "train")["ref_len"]
    assert lo <= out2["complexity"]["ref_len"] <= hi


def test_t4_primitives_relevant():
    """生成的分支/循环必须真实影响答案（装饰性=0）。"""
    rng = random.Random(13)
    out = t4_program.gen("T4-branch-01", rng,
                         registry.bucket("T4-branch-01", "train"))
    sens = t4_program.sensitivity(out["params"])
    assert sens["branch_total"] >= 1 \
        and sens["branch_relevant"] == sens["branch_total"], sens
    out2 = t4_program.gen("T4-loop-01", rng,
                          registry.bucket("T4-loop-01", "train"))
    sens2 = t4_program.sensitivity(out2["params"])
    assert sens2["loop_total"] >= 1 \
        and sens2["loop_relevant"] == sens2["loop_total"], sens2


def test_registry_a5():
    assert registry.check_a5() == [], "ood_comp 模板不得使用未训练原语"


def test_split_ratio_bands():
    """hash 分桶三波段在足够样本下都非空且比例正确（确定性种子）。"""
    rng = random.Random(123)
    counts = {"train": 0, "iid_val": 0, "iid_test": 0}
    for _ in range(2000):
        s = Structure("T1", "T1-corridor-01",
                      {"w": rng.randint(5, 9), "h": rng.randint(5, 9),
                       "start": [0, 0],
                       "goal": [rng.randint(1, 8), rng.randint(1, 8)],
                       "obstacles": [[rng.randint(1, 8), rng.randint(1, 8)]],
                       "gate": None})
        counts[splits.assign(s, style="plain", is_len_ood=False)] += 1
    assert counts["train"] > 1500 and counts["iid_val"] > 50 \
        and counts["iid_test"] > 50, counts


def test_end_to_end_gen_and_audit():
    tmp = tempfile.mkdtemp(prefix="harpll_test_")
    try:
        gen_main(["--out", tmp, "--seed", "20261113", "--per-template", "6",
                  "--comp-n", "3", "--len-ood-n", "2", "--style-n", "2",
                  "--cf-n", "2", "--cross-n", "2"])
    except SystemExit as e:
        raise AssertionError(f"生成/审计失败 exit={e.code}")
    recs = [json.loads(l) for l in
            open(os.path.join(tmp, "samples.jsonl"), encoding="utf-8")]
    assert recs, "应产出样本"
    splits_seen = {r["split_role"] for r in recs}
    # mini 规模下 iid_val 波段(7.5%)可能为空 → 波段覆盖由 test_split_ratio_bands 保证
    for need in ("train", "iid_test", "ood_comp", "ood_len",
                 "ood_style", "counterfactual", "ood_domain"):
        assert need in splits_seen, f"缺少切分 {need}"
    # json 视角往返一致
    for r in recs[:50]:
        js = json.loads(r["views"]["json"])
        assert js["params"] == r["params"], "json 视角必须无损还原 params"
    # C2 记账字段与 C1 配方
    assert all("token_est" in r["meta"] for r in recs)
    manifest = json.load(open(os.path.join(tmp, "manifest.json"), encoding="utf-8"))
    assert "c1_mismatch_recipe" in manifest
    report = json.load(open(os.path.join(tmp, "audit_report.json"), encoding="utf-8"))
    hard_fail = [k for k, v in report.items()
                 if not v["pass"] and k not in ("A4_near_dup_info",
                                                "A2_view_pure_signature")]
    assert not hard_fail, f"硬审计未过: {hard_fail}"


def test_split_assign_deterministic():
    s1 = Structure("T1", "T1-corridor-01", {"w": 5, "h": 5, "start": [0, 0],
                                            "goal": [4, 4], "obstacles": [], "gate": None})
    assert splits.assign(s1, style="plain", is_len_ood=False) == \
        splits.assign(s1, style="plain", is_len_ood=False)
    assert splits.assign(s1, style="alt_story", is_len_ood=False) == "ood_style"
    assert splits.assign(s1, style="plain", is_len_ood=True) == "ood_len"


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    fails = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except AssertionError as e:
            fails += 1
            print(f"FAIL {t.__name__}: {e}")
        except Exception as e:  # noqa
            fails += 1
            print(f"ERROR {t.__name__}: {type(e).__name__}: {e}")
    print(f"{len(tests) - fails}/{len(tests)} passed")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
