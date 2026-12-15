import json
d = json.load(open("/root/harpll_cot_env/out_m50r/n4_factorial.json"))
for k, v in d.items():
    tm = {}
    for sid, tid, o in v["per"]:
        t = tid.split("-")[-2]
        tm.setdefault(t, [0, 0]); tm[t][0] += o; tm[t][1] += 1
    print(k, v["ok"], "/", v["n"], "=", round(v["ok"]/v["n"], 3),
          {a: f"{b[0]}/{b[1]}" for a, b in sorted(tm.items())})
