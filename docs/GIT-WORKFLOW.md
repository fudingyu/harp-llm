# harp-llm Git 与协作速查手册

> 配套规范见根目录 [AGENTS.md](../AGENTS.md) 与 [ARTIFACT-MANAGEMENT.md](ARTIFACT-MANAGEMENT.md)。

## 1. 首次初始化与推上 GitHub Public 仓库

```bash
cd /c/MyData/Development/ZCode/harp-llm
git init -b main
git status --short                     # 确认没有 *.pt / data/ / out*/ / *VPS*.txt / plink.exe
git add .
git commit -m "chore: initial clean codebase import"

# 使用 gh 创建 Public 仓库并推送
gh repo create harp-llm --public --source=. --remote=origin --push
```

## 2. 日常实验分支工作流

```bash
# 从干净的 main 开新实验分支
git checkout main
git pull --ff-only
git checkout -b exp/e21-topic

# 修改并自检后提交
python -m py_compile harpll/...
pytest -q
git add <changed-files>
git commit -m "exp(e21): <summary>"
git push -u origin exp/e21-topic
```

## 3. 实验结果绑定 Commit Hash

在启动训练或写汇总脚本时记录当前代码版本：

```bash
git rev-parse --short HEAD
git status --porcelain                 # 非空表示有未提交改动（dirty）
```

## 4. 与在线 Gemini 协作的导出 / 打补丁命令

```bash
# 1) 打包当前 HEAD 的纯代码给 Gemini（不含未跟踪文件与被忽略的大文件）
git archive -o /tmp/harp-code-$(git rev-parse --short HEAD).zip HEAD

# 2) 仅导出当前实验分支相对 main 的改动
git diff main...HEAD > /tmp/harp-branch.patch

# 3) 安全验证并应用 Gemini 给出的 .patch
git apply --check /tmp/gemini.patch && git apply /tmp/gemini.patch
```

## 5. 算家云实例代码同步

```bash
# 远端实例首次克隆（私有仓库需配好 SSH key 或 PAT）
git clone <repo-url> /root/harpll_cot_env_repo

# 后续同步代码
git fetch origin
git checkout exp/e21-topic
git pull --ff-only
```
