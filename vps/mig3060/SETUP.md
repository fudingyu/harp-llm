# 新 3060 实例迁移与执行手册（2026-11-21）

> 前提：新实例 = Linux + RTX 3060 12GB。旧 4090 实例当前连接被拒（已关机），
> 全部资产在平台 sj-fs 备份（`/root/sj-fs/backup_20261120/`）。

## 0. 关键判定（连接后第一件事）

```bash
ls /root/sj-fs/ 2>/dev/null && echo SJFS_MOUNTED || echo SJFS_MISSING
```

- **SJFS_MOUNTED**（同账号 ceph 盘自动挂载）：一切从备份直取，最省事。
- **SJFS_MISSING**：先在平台控制台把 sj-fs 挂到本实例；若平台不支持跨实例挂载，
  走兜底：模型从 ModelScope 下载 + 短暂重启旧 4090 实例取小文件（pilot_v8 ~8MB、
  3 个 ckpt ~60MB，走本地中转 vps_download）。

## 1. 基础环境（~15 分钟）

```bash
cd /root && mkdir -p harpll_cot_env && cd harpll_cot_env
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r env/requirements.txt        # transformers 5.22.1 / numpy
# FLA 提速（Ampere sm86 可用，照 vps/README.md 配方，隔离目录不动系统）
python -m pip install --no-deps --target env/perf_deps fla-core==0.6.0 einops
python -m pip install --target env/perf_triton triton==3.5.0
```

## 2. 资产落位

| 资产 | 来源 | 落点 |
|---|---|---|
| harpll 代码 59 文件（含 gen_v8t4/t1_detour_planner 新模块） | 本地上传（manifest 见 upload_manifest.json，15.6MB） | `/root/harpll_cot_env/harpll/` |
| pilot_v2/v5/v7（本地副本 md5 与签发一致） | 本地上传 | `data/pilot_v{2,5,7}/` |
| **签发 pilot_v8**（md5 `493ca5eb`，3659 行） | sj-fs: `state_rest_20261120.tar.gz` 内 `data/pilot_v8/` | `data/pilot_v8/` |
| **out_v8 三种子 F0 ckpt** | sj-fs: `ckpt_out_v5678.tar.gz` 流式抽取 | `out_v8/seed*/F0/F0_lora.pt` |
| 模型 Qwen3.5-0.8B-hf（1.7G） | sj-fs `state_rest` 的 `model/`，或 ModelScope 下载 | `model/Qwen3.5-0.8B-hf/` |

```bash
# 从 sj-fs 备份抽取（tar.gz 流式，各约 5-10 分钟）
mkdir -p /root/harpll_cot_env/out_v8 /root/harpll_cot_env/data
tar xzf /root/sj-fs/backup_20261120/ckpt_out_v5678.tar.gz -C /root/harpll_cot_env \
    --wildcards "out_v8/seed*/F0/*" --strip-components=0
tar xzf /root/sj-fs/backup_20261120/state_rest_20261120.tar.gz -C /root/harpll_cot_env \
    "data/pilot_v8/samples.jsonl" "data/pilot_v8/manifest.json" "model/Qwen3.5-0.8B-hf/*"
# 校验
md5sum data/pilot_v8/samples.jsonl   # 必须 493ca5eb... 开头
```

## 3. 自检（8 项全 PASS 才继续）

```bash
export PYTHONPATH=$PWD HARP_HF_DIR=$PWD/model/Qwen3.5-0.8B-hf HARP_DATA=$PWD/data/pilot_v2
python env/install_check.py          # CUDA/bf16/tokenizer/数据/wgpu stub/LoRA dtype
# 冒烟
python -u -m harpll.o1_cot --conditions F0 --seeds 999 --epochs 1 \
  --data $HARP_DATA --out out_smoke   # 预期 device=cuda，~3 分钟
```

## 4. 任务排程（3060 12GB，串行）

```bash
# 环境三件套（每次 shell 必带）
export PYTHONPATH=$PWD/env/perf_triton:$PWD/env/perf_deps:$PWD
export HARP_HF_DIR=$PWD/model/Qwen3.5-0.8B-hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# ③ 重做 v8t4（基座=签发 v8；~2 分钟，A0-A7 必须 PASS）
python -m harpll.gen_v8t4 --base data/pilot_v8 --out data/pilot_v8t4 --per-t4 60

# ③ 训练 F0×3 seeds×12ep（micro=4；FLA+micro8 峰值 14.9GB 超 12GB，勿用 8）
nohup python -m harpll.o1_cot --data data/pilot_v8t4 --out out_v8t4 \
  --conditions F0 --seeds 20261113,20261114,20261115 --epochs 12 \
  --probe-every 2 --gen-batch 16 --micro-batch 4 \
  > v8t4_train.log 2>&1 &
# 预期 ~3-4h；若 OOM 退 auto（去掉 --micro-batch 4，>320tok 自动降 2，+1-2h）

# ③ 评测（训练完自动接：协议 + 生成全谱系，~1h）
# ① ranker 特征提取（3 ckpt × ~30-40 min；与训练错开跑）
```

## 5. 时间预算

setup 30-40min + 抽取备份 15-20min + ③训练 3-4h + ③评测 ~1h + ①特征 1.5-2.5h
→ **一个晚上全部落地**（② 已在本机完成，无需 GPU）。
