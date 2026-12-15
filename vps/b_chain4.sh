#!/bin/bash
# 4B 轮:S1(v8 等价物,从基座) -> S2(A* SFT) -> S3(同秩插值 0.8/0.6)
set -x
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-4B-ms
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HARP_LORA_R=16
export HARP_EVAL_CHUNK=4
mkdir -p out_4b

# ---------- S1:v8 等价物(从基座,零初始化 LoRA) ----------
python -m harpll.train_b_sft --data data/pilot_v8 --replay-data data/pilot_v8 \
  --init-root none --out-root out_4b/s1 \
  --seed 20261113 --epochs 1 --lr 1e-5 --mix 0 \
  > out_4b/s1_train.log 2>&1 || { echo S1_TRAIN_FAIL; exit 1; }
touch out_4b/S1_TRAIN_DONE

python -m harpll.t3_eval --root out_4b/s1 --seed 20261113 \
  --out out_4b/s1_t3.json > out_4b/s1_eval.log 2>&1
touch out_4b/S1_EVAL_DONE

# ---------- S2:A* 全轨迹 SFT(从 S1) ----------
python -m harpll.train_b_sft --data data/bsft2 --replay-data data/pilot_v8 \
  --init-root out_4b/s1 --out-root out_4b/s2 \
  --seed 20261113 --epochs 1 --lr 1e-5 --mix 0.3 \
  > out_4b/s2_train.log 2>&1 || { echo S2_TRAIN_FAIL; exit 1; }
touch out_4b/S2_TRAIN_DONE

python -m harpll.t3_eval --root out_4b/s2 --seed 20261113 \
  --out out_4b/s2_t3.json > out_4b/s2_eval.log 2>&1
touch out_4b/S2_EVAL_DONE

# ---------- S3:同秩插值(两端同为 4B r16) ----------
for a in 0.8 0.6; do
  n=$(python -c "print(int(round(float('$a')*100)))")
  python - out_4b/s2 out_4b/s1 "$a" "s$a" <<'PY'
import os, sys, torch
src, base_root, a, tag = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
src_sd = torch.load(os.path.join(src, "seed20261113/F0/F0_lora.pt"), map_location="cpu")
base = torch.load(os.path.join(base_root, "seed20261113/F0/F0_lora.pt"), map_location="cpu")
out = {k: (a*src_sd[k].float() + (1-a)*base[k].float()).to(base[k].dtype)
       for k in base if k in src_sd}
d = f"out_4b/s{int(round(a*100))}/seed20261113/F0"
os.makedirs(d, exist_ok=True)
torch.save(out, os.path.join(d, "F0_lora.pt"))
print("exported", d, len(out))
PY
  python -m harpll.t3_eval --root out_4b/s$n --seed 20261113 \
    --out out_4b/s${n}_t3.json > out_4b/s${n}_eval.log 2>&1
done
echo B4_ALL_DONE
