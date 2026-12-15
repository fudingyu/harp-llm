# MX150 CUDA 测速方案（O1 主检验矩阵提速试点）

> 目的：在一台 NVIDIA MX150（CUDA）笔记本上跑 O1 矩阵的单格训练，
> 实测吞吐，与本机 CPU（780M 机器，53 tok/s，~2h/格）对比，决定
> seed2/seed3 是否迁移到该机器跑。
>
> 原则：**只测速，不改科学口径**。超参/数据/条件定义全部沿用
> PREREGISTRATION-v3 冻结值；本机 CPU 的 seed1 继续跑不中断。

## 0. MX150 机器要求

| 项 | 要求 |
|---|---|
| GPU | NVIDIA MX150（2GB 或 4GB），驱动 ≥ 525（CUDA 12.x 运行时） |
| RAM | ≥ 8GB |
| 盘 | ≥ 12GB 空闲（torch wheel ~2.5GB + 模型 1.7GB + 环境） |
| 系统 | Windows 10/11 x64（与本机同构，减少变量） |
| Python | 3.10–3.13（建议 3.11，torch wheel 支持最全） |

## 1. 需要打包的东西（本机准备，一个 zip）

```
mx150_bench.zip
├─ harpll/                      # 代码包(204KB, 13 个文件)
│  ├─ __init__.py
│  ├─ o1_matrix.py              # 主入口(测速用 --smoke-steps/--bench)
│  ├─ o1_gate2.py               # LoRA 注入/build_rows(改: HF_DIR 环境变量化)
│  ├─ pilot.py                  # 数据/判分/CharTok(纯 python, 零 GPU 依赖)
│  ├─ vk_eval.py                # probe_three_levels(纯 numpy)
│  ├─ vk_pilot.py               # 仅被 vk_eval 顶部 import → 打 wgpu stub 绕过
│  ├─ vk_wgsl.py                # 同上(WGSL 字符串, 不执行)
│  ├─ curriculum.py  registry.py  t1_path.py  t2_transfer.py
│  ├─ t4_program.py  structure.py
│  └─ _wgpu_stub.py             # 新增: wgpu 假模块(仅 MX150 机用)
├─ data/
│  └─ pilot_v2/samples.jsonl    # 冻结切分(1.9MB, 原样复用, 只重 tokenize)
├─ model/
│  └─ Qwen3.5-0.8B-hf/          # 1.7GB safetensors+tokenizer(整目录拷贝)
├─ env/
│  ├─ requirements.txt          # torch/cu121, transformers==5.22.1, numpy==2.1.3
│  └─ install_check.py          # 环境自检脚本
└─ RUN.md                       # 下面第 3 节的命令清单
```

要点：
- **代码零改动可跑**：o1_matrix.py 的依赖闭包 = pilot(纯 py) + vk_eval(纯
  numpy) + o1_gate2(torch) + vk_pilot(仅 import 名)。唯一外部依赖 wgpu
  只在 vk_pilot 顶部 `import wgpu`——用 `_wgpu_stub.py` + `sys.modules`
  预注册绕过（或直接 `pip install wgpu`，纯 python wheel 也能装）。
- **HF_DIR 环境变量化**（打包前唯一代码改动，1 行）：
  `o1_gate2.py` 的 `HF_DIR` 改为
  `HF_DIR = os.environ.get("HARP_HF_DIR", r"C:\Users\fdy10\Downloads\LLM\Qwen3.5-0.8B-hf")`。
  本机不改行为（默认值相同），MX150 机设 `HARP_HF_DIR` 指向解压路径。
- **不要打包 venv**：torch CUDA wheel 很大，MX150 机直接 pip 装 cu121 版。

## 2. MX150 机环境安装（一次性，~15 分钟）

```bat
:: 1) Python 3.11(若无) + venv
python -m venv %USERPROFILE%\harp-env
%USERPROFILE%\harp-env\Scripts\activate

:: 2) torch CUDA 12.1 版(MX150 = sm_61, cu121 支持帕斯卡)
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install transformers==5.22.1 numpy==2.1.3

:: 3) 自检
python env\install_check.py
```

`install_check.py` 检查：torch.cuda.is_available()、设备名/显存、
transformers 能加载 tokenizer、samples.jsonl 可读。全绿才开始测速。

**2GB 显存版的降载预案**（4GB 版直接跑标准配置）：
- 训练 fp16（模型 half()），LoRA 参数也 half
- bs 8→2，ctx 截断 420→256 token（数据本来就 ~180-220 tok，几乎无损）
- 若仍 OOM：开 gradient checkpointing（transformers
  `model.gradient_checkpointing_enable()`），速度折半但能跑
- 注意：**bs 改变只影响测速换算，不进科学结论**（正式迁移跑会重标定）

## 3. 测速脚本（~40 分钟出结论）

在解压目录（含 harpll/、data/、model/）执行：

```bat
set HARP_HF_DIR=%CD%\model\Qwen3.5-0.8B-hf
set PYTHONPATH=%CD%

:: A. 冒烟(2 分钟): 数值 sanity, 确认 CUDA 上 loss 下降、无 NaN
python -u -m harpll.o1_matrix --data %CD%\data\pilot_v2 ^
  --conditions B0 --seeds 20261113 --smoke-steps 15

:: B. 测速(15-30 分钟): B0 跑满 1 epoch(58 步, bs8) 计时
python -u -m harpll.o1_matrix --data %CD%\data\pilot_v2 ^
  --conditions B0 --seeds 20261113 --bench-epoch 1

:: C. JEPA 单步测速(5-10 分钟): B3 的 JEPA 目标前向开销单独量化
python -u -m harpll.o1_matrix --data %CD%\data\pilot_v2 ^
  --conditions B3 --seeds 20261113 --smoke-steps 15
```

（`--bench-epoch` 为本次新增小开关：跑满 N 个 epoch 后打印
tok/s 与步时，不等同于正式训练；实现见第 4 节。）

### 判读表（预填好，测完直接对号）

| MX150 实测 | 结论 | 动作 |
|---|---|---|
| ≥ 150 tok/s | 比本机快 ≥3× | seed2/3 整体迁 MX150，~53h → ~15h |
| 80–150 tok/s | 快 1.5–3× | MX150 跑 JEPA 条件(B1/B2/B3/C1)，本机跑 B0/C2 |
| 40–80 tok/s | 与本机相当 | **不迁**（2GB 显存还要降载，不划算），本机 CPU 跑完 |
| < 40 tok/s 或 OOM | 慢/跑不动 | 不迁；若 4GB 版，可试 fp16+checkpointing 复测一次 |

## 4. 代码改动清单（打包前在本机完成，全部向后兼容）

1. `o1_gate2.py`：`HF_DIR` 环境变量化（上）
2. `o1_matrix.py`：
   - `main()` 加 `--device`（默认 cpu，透传 train_cond/eval_cond）
   - 加 `--fp16`（model.half() + autocast，仅测速用，正式跑仍 fp32 口径）
   - 加 `--bench-epoch N`（跑 N epoch 后输出 `tok/s = 总token/秒`）
   - `train_cond(..., device=...)`：batch 张量 `.to(device)`
3. 新增 `harpll/_wgpu_stub.py` + 在 MX150 机的 RUN.md 里用
   `sys.modules['wgpu']=stub` 预注册（或 pip install wgpu，二选一）
4. 以上改动在本机 CPU 回归一次冒烟（15 步），确认 CPU 路径行为不变，
   不影响正在跑的 seed1（后台进程用的是旧代码副本，改文件不影响已加载进程）

## 5. 正式迁移跑的纪律（测速通过后执行）

- seed2/seed3 的 12 格：机器归属记录进 HANDOFF（哪格哪台机、fp32/fp16、bs）
- **统计口径不变**：种子配对、条件超参、数据序全部按 PREG-v3；
  跨机器不改变随机性来源（种子仍 20261114/15）
- 训练完的 `eval.json` 拷回本机统一 aggregate（`--matrix out/o1_matrix_v1`）
- 若 MX150 用了 fp16/bs≠8：该格在本机 CPU 用同配置复跑 1 epoch 对拍
  loss 曲线，偏差 >5% 则该格以 CPU 版为准

## 6. 风险与回退

| 风险 | 处置 |
|---|---|
| 2GB 显存 OOM | fp16 + bs2 + checkpointing 三连；再不行放弃迁移 |
| MX150 架构老（sm_61）被新 torch 弃用 | 锁 torch 2.4-2.7 + cu121（帕斯卡仍支持）；实测定 |
| GDN 层 fp16 数值不稳 | 该层保持 fp32（autocast 自动处理 mixed）；仍不稳→整格 fp32 |
| 测速结果一般 | 不迁，本机 CPU 2.2 天跑完（已在途，无沉没成本） |
