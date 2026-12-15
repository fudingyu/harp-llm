import json
d = json.load(open("out_d5/passk_oodlen3.json"))
p = d["pools"]["ood_len3"]["problems"]
# 贪心能对 16/50。检查:哪些题的 c>0?全 0 说明验证路径有问题。
nz = [x for x in p if x["c"] > 0]
print("c>0 的题数:", len(nz))
print("c 分布:", {k: sum(1 for x in p if x["c"] == k) for k in range(0, 5)})
print("has_ans 均值 %.3f" % (sum(x["has_ans"] for x in p) / len(p) / 64))
print("hit_max 均值 %.3f" % (sum(x["hit_max"] for x in p) / len(p) / 64))
# 按模板看
from collections import defaultdict
g = defaultdict(list)
for x in p:
    g[x["template_id"]].append(x)
for t, v in g.items():
    print("%s n=%d c_sum=%d has_ans=%.3f hit_max=%.3f" % (
        t, len(v), sum(x["c"] for x in v),
        sum(x["has_ans"] for x in v) / len(v) / 64,
        sum(x["hit_max"] for x in v) / len(v) / 64))
