# -*- coding: utf-8 -*-
"""对比 0.8B 与 4B 分词器在同一批 T1 题面上的 token 数。"""
import json

from transformers import AutoTokenizer

recs = [json.loads(l) for l in
        open("data/pilot_v8/samples.jsonl", encoding="utf-8")][:6]
t0 = AutoTokenizer.from_pretrained("model/Qwen3.5-0.8B-hf")
t4 = AutoTokenizer.from_pretrained("model/Qwen3.5-4B-ms")
print("vocab", t0.vocab_size, t4.vocab_size)
print("ids_equal", [t0(x)["input_ids"] == t4(x)["input_ids"]
                    for x in ["第1步: U, 走后位置=(1,0)"]])
for r in recs:
    s = r["views"]["nl"]
    print(len(t0(s)["input_ids"]), len(t4(s)["input_ids"]), repr(s[:28]))
