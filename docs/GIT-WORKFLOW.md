# harp-llm 本地 Git 与协作速查手册

> 配套规范见根目录 [AGENTS.md](../AGENTS.md) 与 [ARTIFACT-MANAGEMENT.md](ARTIFACT-MANAGEMENT.md)。
> 本仓库采用**纯本地 Git + Google Drive `ai-sync/`** 协作模式（不推 GitHub，算家云不连 Git）。

## 1. 日常实验分支工作流

```bash
cd /c/MyData/Development/ZCode/harp-llm

# 从干净的 main 开新实验分支
git checkout main
git checkout -b exp/e21-topic

# 修改并自检后提交
python -m py_compile harpll/...
python -m pytest -q tests/test_invariants.py
git status --short
git add <changed-files>
git commit -m "exp(e21): <summary>"
```

## 2. 实验结果绑定 Commit Hash

在启动训练或向算家云上传代码前记录当前版本：

```bash
git rev-parse --short HEAD
git status --porcelain                 # 非空表示有未提交改动（dirty）
```

## 3. 与在线 Gemini 协作（通过 `G:\我的云端硬盘\ai-sync\harp-llm\`）

> Gemini Web 不支持直接读取 `.zip`，全仓审计请使用展开的纯代码目录 `snapshots\latest\`。

```powershell
# 1) 将当前 HEAD 纯代码树增量同步到 G:\我的云端硬盘\ai-sync\harp-llm\snapshots\latest\
powershell -ExecutionPolicy Bypass -File tools\sync_gemini_snapshot.ps1
```

```bash
# 2) 仅导出相对基线的增量 .patch（纯文本，Gemini Web 可直接读取）
git diff main...HEAD > "/g/我的云端硬盘/ai-sync/harp-llm/patches/branch_$(git rev-parse --short HEAD).patch"

# 3) 一键验冲突、打补丁、跑测试并提交（自动从 patches/ 取最新 .patch）
powershell -ExecutionPolicy Bypass -File tools\apply_gemini_patch.ps1 -MergeToMain

# 或手动逐步合入 Gemini 放在 patches/ 里的 .patch：
git checkout -b gemini/fixes
git apply --check "/g/我的云端硬盘/ai-sync/harp-llm/patches/<name>.patch"
git apply "/g/我的云端硬盘/ai-sync/harp-llm/patches/<name>.patch"

# 4) 回归通过后提交并合回 main
python -m pytest -q tests/test_invariants.py
git commit -am "fix: apply gemini patch (<topic>)"
git checkout main && git merge --no-ff gemini/fixes
```
