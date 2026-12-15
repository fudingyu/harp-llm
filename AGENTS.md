# AGENTS.md — harp-llm 项目协作与本地 Git 规范

本文件是对上级 [ZCode/AGENTS.md](../AGENTS.md) 通用纪律的补充，约束 `harp-llm` 在 **纯本地 Git + MCP 直连** 模式下的代码修改、算家云同步、实验记录与多 Agent 协作流程。

---

## 1. 继承的通用纪律（不可跳过）

- 仍须严格遵守上级 `../AGENTS.md` 全部条款：
  - **任务账本**：[docs/TASK-LEDGER.md](docs/TASK-LEDGER.md) 只增不删，未完成或被搁置的分支必须在账本留档；
  - **实验编号**：编号一经使用永不复用；
  - **产物管理**：先读 [docs/ARTIFACT-MANAGEMENT.md](docs/ARTIFACT-MANAGEMENT.md)，严禁读取或提交 `.pt` / `.safetensors` / `data/` / `out*/` 等大文件或二进制。
- **安全红线**：严禁读取 `C:\MyData\Development\ZCode\4090D VPS.txt`；严禁把仓库放进 Google Drive 同步。

---

## 2. 仓库边界：代码留本地 Git，大资产留算家云/网盘

- **Git 仅跟踪**：`harpll/`、`tests/`、`docs/`、`analysis/`、`tools/`、`vps/` 脚本与配置、根目录 `*.py` / `*.sh` / `*.md`、`AGENTS.md`、`.gitignore`、`.gitattributes`。
- **严禁提交进 Git**：
  - 模型权重与检查点（`*.pt`、`*.safetensors`、`*.gguf`、`*.bin`）
  - 数据集与大模型生成物（`data/`、`*.jsonl`、`out/`、`out_*/`、`_tmp/`）
  - 可执行文件与压缩包（`*.exe`、`*.tar.gz`、`*.tgz`、`*.zip`，包括 `vps/plink.exe`）
  - 任何服务器凭据（`*VPS*.txt`、`.env`、`*.key`、`*.pem`）
- 提交前必须检查 `git status --short` 与 `git diff --stat`，确认无大文件或敏感信息混入。

---

## 3. 分支与提交约定（纯本地 Git）

- **仓库性质**：纯本地 Git 仓库（不连 GitHub 远端）。
- **`main` 分支（受保护基线）**：
  - 始终保持可执行、`python -m pytest -q tests/test_invariants.py` 通过；
  - **禁止**在 `main` 上直接堆未验证的试探性修改。
- **工作分支命名**：
  - 新实验 / 消融：`exp/<round-or-topic>`（例如 `exp/e21-head-hidden`）
  - Bug 修复：`fix/<short-desc>`（例如 `fix/rollout-mask-align`）
  - Gemini MCP 修改：`gemini/<topic>`
  - 文档 / 账本更新：`docs/<short-desc>`
- **回滚方式**：不再手动建 `recover/` 目录备份；需要回退改动时使用 `git diff`、`git restore` 或 `git revert`。
- **Commit 溯源**：每次在算家云或本地跑正式实验时，将当前 `git rev-parse --short HEAD` 记录到实验输出 JSON 或 `docs/*-RESULTS-*.md` 中。
- **收尾提交门禁（每次改完必 commit）**：任何 Agent 修改代码、脚本或文档后、交付前必须：① `git status --short` 核对并**仅暂存自己本轮改动的文件**（禁盲目 `git add -A` 误带其他会话草稿）；② 运行 `python -m pytest -q tests/test_invariants.py`；③ 在当前分支执行 `git commit`。

---

## 4. 算家云（VPS）同步规范

- 算家云不连 Git，继续通过本地 `vps/vps_upload.py`（如 `_push_*.sh`）上传代码；
- 上传前先在本地分支提交（或明确标注基于哪个 commit），禁止让远端跑“未入库、无法追溯的改版”；
- 权重、数据集与训练产出继续保存在算家云 `sj-fs` / 本地 `out*/` / 网盘，不进 Git。

---

## 5. 多端 MCP 直连协作规范（ZCode / Antigravity / Gemini Web）

- Gemini Web 通过本地 `gemini-workspace` MCP（默认工作区 `C:\MyData\Development\ZCode`）直接读写本地仓库并执行检查，无需再通过 Google Drive 中转 `.patch` 或快照。
- **并发与平台注意**：
  1. 开始修改前先执行 `git status --short` 和 `git branch`，避免覆盖其他会话正在编辑的草稿；
  2. 多文件修改优先用精确局部编辑，禁止整文件盲目重写覆盖近期修复；
  3. 若需合入外部 `.patch`，仍须先切新分支并执行 `git apply --check <patch>`（必要时 `--3way`）校验；
  4. Windows 下 MCP `run_command` 底层为 `cmd.exe`（且 `kill` 不递归杀子进程树），跑 Python / Bash 脚本请显式调用 `python` / `bash` / `powershell`；
  5. 全部通过 `python -m pytest -q tests/test_invariants.py` 后再提交并视情况合并回 `main`。
