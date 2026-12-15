# -*- coding: utf-8 -*-
"""Patch follow-ups: fix test_invariants unpack + restore HF_DIR local fallback."""
import os

here = os.path.dirname(os.path.abspath(__file__))


def sub(path, old, new):
    p = os.path.join(here, path)
    s = open(p, encoding="utf-8").read()
    assert old in s, (path, old[:60])
    s = s.replace(old, new, 1)
    open(p, "w", encoding="utf-8").write(s)
    print("patched", path)


sub("tests/test_invariants.py",
    "        gs = mod.gold_states(rec)\n",
    "        _, gs = mod.gold_states(rec)\n")

bs = chr(92)
local_default = 'r"' + bs.join(["C:", "Users", "fdy10", "Downloads", "LLM",
                                "Qwen3.5-0.8B-hf"]) + '"'
sub("harpll/o1_gate2.py",
    'HF_DIR = os.environ.get("HARP_HF_DIR", "")',
    'HF_DIR = os.environ.get("HARP_HF_DIR") or ' + local_default)
print("done")
