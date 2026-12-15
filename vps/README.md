# 算家云 VPS 连接说明（4090D 实例）

> 最后验证：2026-11-17，实测连通 + 命令执行成功。

## 一句话用法

```bash
cd /c/MyData/Development/ZCode/harp-llm/vps
python vps_run.py "hostname" "nvidia-smi"                    # 多条命令顺序执行
python vps_run.py --timeout 600 "long_running_command"       # 长命令给足超时
```

凭据自动从 `C:\MyData\Development\ZCode\4090D VPS.txt` 解析，**密码不回显、不落明文盘**（临时 pwfile 用后即删）。

## 服务器信息

| 项目 | 值 |
|---|---|
| 地址 | `xn-a.suanjiayun.com:2020`（凭据文件里自动读取） |
| SSH 服务端 | `SSH-2.0-ssh2js1.15.0`（JavaScript 实现，**非标准**） |
| 实例 | 菜单序号 `0` = `GT1xYUO0`，容器 `cda459e38855`，root 登录 |
| 硬件 | RTX 4090D **24GB** / Xeon Platinum 8358 16 核 / 内存充足 |
| 系统 | Ubuntu 24.04.3 LTS，Python 3.12.3，venv 可用，**pip 未装** |
| 存储 | 系统盘 `/` 30G（代码/环境，随镜像保存）；数据盘 `/root/sj-tmp` 50G（快，关机不丢，不随镜像）；网盘 `/root/sj-fs` |

## 为什么是这套方案（踩坑史，别再走弯路）

服务端 `ssh2js` 与常见客户端兼容性极差，逐一验证过的结论：

| 客户端 | 结果 |
|---|---|
| paramiko（密码认证） | ❌ 认证超时，完全不兼容 |
| Git Bash OpenSSH + SSH_ASKPASS | ❌ 认证后立即断连 |
| plink 管道喂命令 | ⚠️ 认证能过，但无 PTY 菜单不输出、远端命令被拒 |
| **plink `-t` + pywinpty(ConPTY) 真终端** | ✅ **唯一全通** |

登录后有**两道交互关**，缺一不可：
1. 认证后服务端提示 `Access granted. Press Return to begin session` —— **必须补发一个 Return**（此前所有失败都卡在这一步）
2. 菜单 `请选择操作服务器:` —— 选 `0`（GT1xYUO0 实例）

`vps_run.py` 已把这两步自动化，并做了：
- **事件驱动**：每条命令带唯一标记 `DONE...END`，读到标记才算完成（不盲睡）
- `stty -echo` 关回显，防 PTY 输出错位
- 输出按 GBK 处理（服务端中文是 GBK），ANSI 控制序列已清洗

## 训练启动（v5 口径，必须三件套）

**别写 `cd X && nohup python ... &`**——整条 and-list 会被后台化，日志路径和退出码全乱。
用 `env -C` 换目录、显式注入两个环境变量：

```bash
env -C /root/harpll_cot_env \
    PYTHONPATH=/root/harpll_cot_env \
    HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf \
    nohup python -m harpll.o1_cot \
      --data data/pilot_v5 --out out_v5 --conditions F0 --seeds 20261113 \
      --epochs 12 --probe-every 2 --gen-batch 8 \
      > /root/harpll_cot_env/v5_run.log 2>&1 < /dev/null &
```

三件缺一不可：

| 件 | 缺了会怎样 | 为什么 |
|---|---|---|
| `PYTHONPATH=/root/harpll_cot_env` | `ModuleNotFoundError: wgpu` | 顶层 `sitecustomize.py` 靠它在解释器启动时装 `harpll/_wgpu_stub.py` 假模块；`o1_cot → o1_gate2 → curriculum → vk_eval → vk_pilot` **在 import 期**就 `import wgpu` |
| `HARP_HF_DIR=...` | `OSError: Repo id must use alphanumeric chars` | `harpll/o1_gate2.py:33` 的默认值是 Windows 路径 `C:\Users\...\Qwen3.5-0.8B-hf` |
| cwd=`/root/harpll_cot_env` | `--data data/pilot_v5` 找不到 | 数据路径是相对的（`env -C` 负责） |

`--gen-batch >1` 走左 PAD 批量 greedy，**首次使用前必须跑等价性门禁**：

```bash
env -C /root/harpll_cot_env PYTHONPATH=/root/harpll_cot_env \
    HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf \
    python -m harpll.gen_selftest \
      --ckpt out_v5/seed20261113/F0/F0_lora_ep12.pt --n 12 --batch 8
```

## 训练提速（2026-11-19 实测，仅用于**新**训练）

镜像自带的 `flash-linear-attention 0.6.0` 是残缺安装（`fla/` 在、`fla-core` 缺），
GDN 一直走 PyTorch 参考实现。隔离补齐后实测（pilot_v5，有效批 8，20 步中位）：

| 配置 | 步时 | 相对基线 |
|---|---|---|
| 原口径（参考 GDN，micro=2） | 925 ms | 1.00× |
| 仅 FLA（micro=2） | 618 ms | 1.50× |
| 仅 micro=8（参考 GDN） | 349 ms | 2.65× |
| **FLA + micro=8** | **220 ms** | **4.20×** |

最坏形状（连续最长序列，max_seq≈492）micro=8 峰值显存：参考 **20.05GB**、FLA
**14.90GB**，24GB 卡均不 OOM。算子级（T=470，前向+反向）18.23→4.28ms（**4.26×**），
前向最大绝对误差 4.9e-4（bf16 ulp 量级）；同批 20 步 loss 轨迹参考 .4445→.0305、
FLA .4421→.0304。评测侧生成 bs=16 **整 split 149/149 逐 token 全等、0 翻转**
（iid_val 8.23× / iid_test 8.09× / ood_comp 12.86× / cf 7.38×，合计
903.4s→97.0s=**9.31×**；相对 bs=8 的 153s 再快 **1.58×**）；bs=32 抽样全等但无额外收益。

一次性安装（隔离目录，不动原环境）：

```bash
python -m pip install --no-deps --target /root/harpll_cot_env/env/perf_deps \
    fla-core==0.6.0 einops
python -m pip install --no-deps --target /root/harpll_cot_env/env/perf_triton \
    triton==3.5.0
```

启动时把两个隔离目录放在 `PYTHONPATH` 最前（根目录仍要保留给 sitecustomize）：

```bash
env -C /root/harpll_cot_env \
    PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env \
    HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf \
    nohup python -m harpll.o1_cot --data data/pilot_v5 --out out_v5_fast \
      --conditions F0 --seeds 20261113 --epochs 12 \
      --probe-every 2 --gen-batch 16 --micro-batch 8 \
      > /root/harpll_cot_env/v5_fast.log 2>&1 < /dev/null &
```

**生效验证**：启动日志里 `falling back` 应从 2 条降到 **1 条**（只剩
`causal_conv1d`）；若仍是 2 条说明 FLA 没被加载。

限制（重要）：

- 内核改变浮点求和顺序 → 与旧结果**不逐位可比**。复现/重评旧臂必须用旧环境；
  新实验只能做统计比较。
- `--micro-batch 8` 同时改变梯度分组（有效批仍为 8），不是纯粹的速度开关。
- `causal_conv1d` 仍未装（源码编译时依赖下载被截断，非代码错误）；主收益来自 GDN。
- triton 3.5 只通过 `PYTHONPATH` 覆盖本进程；代码未用 `torch.compile`，不影响其余算子。

## 文件传输（大文件/中文/PTY 污染都用这两个）

```bash
python vps_upload.py   <本地路径> <远端绝对路径>    # gzip+b64 分块流式，末尾 md5 校验
python vps_download.py <远端路径> <本地路径>        # 远端 gzip -c | base64 -w190，白名单滤 PTY 噪声
```

Git Bash 下调用**必须**加 `MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL="*"`，否则 `/root/...`
会被改写成 `C:/Program Files/Git/root/...`。37MB ckpt ≈ 11 min（65-75 KB/s）。

## 已知坑（重要）

1. **容器 IPv6 是坏的**——`curl`/`pip` 凡走 IPv6 必挂死。测网络加 `curl -4`；pip 配置需强制 IPv4（如 `pip --index-url` 配 IPv4 可达的源，或 `env -i` 清掉 v6 优先）。
2. **并发会话节流**——短时间内多次连接会 `Access denied`（凭据明明正确）。连续失败后**冷却 90 秒**再试。
3. **服务端偶尔抖动/线路维护**——整段不可连时是平台问题，等恢复即可（已发生过两次）。
4. `unzip` 可用；`pip` 未装且 `ensurepip` 缺失，需 `apt install python3-pip` 或 get-pip。
5. 传大文件后先 `unzip -t` 校验（上次 633MB 截断包就是没校验直接解压才发现）。

## 依赖安装（一次性）

```bash
pip install pywinpty
```

plink.exe 已放在本目录（0.85，来自 https://the.earth.li/~sgtatham/putty/latest/w64/plink.exe）。

## 文件清单

```
vps/
├─ vps_run.py       # 批量执行器（本说明的主角）
├─ vps_upload.py    # 分块流式上传 + md5 校验
├─ vps_download.py  # 分块下载 + md5 校验
├─ poll_f2.sh       # 轮询等远端 eval.json 落盘（模板可复制）
├─ poll_f0ep30.sh   # 同上，附 grokking 曲线打印
├─ vps_menu_list.py # 菜单/实例探测
├─ patch_lora.py    # LoRA 存档改写工具
├─ plink.exe        # PuTTY 命令行 SSH 客户端 0.85
└─ README.md        # 本文件
```
