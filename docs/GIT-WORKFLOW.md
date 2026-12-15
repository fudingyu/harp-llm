# harp-llm 本地 Git 速查手册

> 配套规范见根目录 [AGENTS.md](../AGENTS.md) 与 [ARTIFACT-MANAGEMENT.md](ARTIFACT-MANAGEMENT.md)。
> 本仓库采用**纯本地 Git + MCP 直连**模式（不推 GitHub，算家云不连 Git）。

## 1. 日常实验分支工作流

```powershell
cd C:\MyData\Development\ZCode\harp-llm

# 1) 查看当前分支与工作区状态（留意是否有并发会话未提交草稿）
git branch
git status --short

# 2) 从 main 开新分支修改
git checkout -b exp/e21-topic

# 3) 验证通过后，仅暂存自己改动的文件并提交
python -m pytest -q -rs tests/test_invariants.py
git add <changed-files>
git commit -m "exp(e21): <summary>"

# 4) 验证定案后合并回 main
git checkout main
git merge --no-ff exp/e21-topic
```

## 2. 实验结果绑定 Commit Hash

```powershell
git rev-parse --short HEAD
git status --porcelain                 # 非空表示有未提交改动（dirty）
```

## 3. 安全回滚与外置补丁校验

```powershell
# 撤销尚未暂存的本地修改
git restore <file>

# 安全撤销某次普通提交 / merge 提交
git revert <commit_sha>
git revert -m 1 <merge_sha>

# 若偶尔收到 .patch 文件，必须先校验再合入
git apply --check <file.patch>
git apply <file.patch>
```
