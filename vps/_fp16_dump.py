import torch, os, glob, json
src = "/root/harpll_cot_env/out_m50r/R/seed20261113/F0"
dst = "/root/sj-fs/backup_20261209/m50r_f16"
os.makedirs(dst, exist_ok=True)
info = {}
for p in sorted(glob.glob(src + "/*.pt")):
    sd = torch.load(p, map_location="cpu")
    out = {k: (v.half() if v.is_floating_point() else v) for k, v in sd.items()}
    name = os.path.basename(p)
    q = os.path.join(dst, name)
    torch.save(out, q)
    info[name] = {"n_tensors": len(out), "bytes": os.path.getsize(q)}
json.dump(info, open(dst + "/manifest.json", "w"), indent=1)
print(json.dumps(info, indent=1))
