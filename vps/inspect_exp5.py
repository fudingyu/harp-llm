import json, statistics as st
d = json.load(open("out_d5/detour_strat.json"))
p = d["pairs"]
print("n_pairs", len(p))
rd = [x["det_succ"] / x["k"] for x in p]
rn = [x["norm_succ"] / x["k"] for x in p]
print("原始 det_succ/k 均值 %.4f" % (sum(rd) / len(rd)))
print("原始 norm_succ/k 均值 %.4f" % (sum(rn) / len(rn)))
print("原始 delta %.4f" % (sum(rd) / len(rd) - sum(rn) / len(rn)))
rem_d = [x["topt"] - x["det_len"] for x in p]
rem_n = [x["topt"] - x["norm_len"] for x in p]
print("det 剩余步 中位 %.1f 均值 %.2f" % (st.median(rem_d), sum(rem_d) / len(rem_d)))
print("norm 剩余步 中位 %.1f 均值 %.2f" % (st.median(rem_n), sum(rem_n) / len(rem_n)))
print("det_succ 分布", {k: sum(1 for x in p if x["det_succ"] == k) for k in range(0, 9)})
print("norm_succ 分布", {k: sum(1 for x in p if x["norm_succ"] == k) for k in range(0, 9)})
print("det 长度 中位 %.1f  norm 长度 中位 %.1f" % (
    st.median([x["det_len"] for x in p]), st.median([x["norm_len"] for x in p])))
# 关键:同一剩余步数区间内比较
print("\n按剩余步数分箱(只保留两侧都有样本的箱):")
for lo, hi in [(0, 5), (5, 10), (10, 15), (15, 25), (25, 50)]:
    dd = [(x["det_succ"], x["det_len"], x["topt"]) for x in p
          if lo <= x["topt"] - x["det_len"] < hi]
    nn = [(x["norm_succ"], x["norm_len"], x["topt"]) for x in p
          if lo <= x["topt"] - x["norm_len"] < hi]
    if not dd or not nn:
        continue
    md = sum(a / x["k"] if False else a for a, _, _ in dd) / len(dd) if False else \
         sum(x["det_succ"] for x in p if lo <= x["topt"] - x["det_len"] < hi) / len(dd)
    mn = sum(x["norm_succ"] for x in p if lo <= x["topt"] - x["norm_len"] < hi) / len(nn)
    print("  剩余[%2d,%2d): det n=%3d 成功均值=%.2f | norm n=%3d 成功均值=%.2f"
          % (lo, hi, len(dd), md, len(nn), mn))
