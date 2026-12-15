# -*- coding: utf-8 -*-
import json
import glob

for f in sorted(glob.glob("out_v8/seed*/F0/eval.json")):
    ev = json.load(open(f))
    it = ev["eval"]["iid_test"]
    print(f, "iid_test n=", it["n"], "succ=", it["success"],
          "pf=", it.get("per_family"))
    print("   compT4=", ev["eval"]["ood_comp"]["per_family"]["T4"])
