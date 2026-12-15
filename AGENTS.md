# AGENTS.md — harp-llm 项目协作与本地 Git 规范

本文件是对上级 [ZCode/AGENTS.md](../AGENTS.md) 通用纪律的补充，约束 `harp-llm` 在本地 Git + Google Drive（`ai-sync/`）模式下的代码修改、算家云同步、实验记录与在线 Gemini 协作流程。

---

## 1. 继承的通用纪律（不可跳过）

- 仍须严格遵守上级 `../AGENTS.md` 全部条款：
  - **任务账本**：[docs/TASK-LEDGER.md](docs/TASK-LEDGER.md) 只增不删，未完成或被搁置的分支必须在账本留档；
  - **实验编号**：编号一经使用永不复用；
  - **产物管理**：先读 [docs/ARTIFACT-MANAGEMENT.md](docs/ARTIFACT-MANAGEMENT.md)，严禁读取或提交 `.pt` / `.safetensors` / `data/` / `out*/` 等大文件或二进制。

---

## 2. 仓库边界：代码留本地 Git，大资产留算家云/网盘

- **Git 仅跟踪**：`harpll/`、`tests/`、`docs/`、`analysis/`、`tools/`、`vps/` 脚本与配置、根目录 `*.py` / `*.sh` / `*.md`、`AGENTS.md`、`.gitignore`。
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
  - 始终保持可执行、单元测试与 `--selftest` 通过；
  - **禁止**在 `main` 上直接堆未验证的试探性修改。
- **工作分支命名**：
  - 新实验 / 消融：`exp/<round-or-topic>`（例如 `exp/e21-head-hidden`）
  - Bug 修复：`fix/<short-desc>`（例如 `fix/rollout-mask-align`）
  - Gemini 补丁合入：`gemini/<topic>`
  - 文档 / 账本更新：`docs/<short-desc>`
- **回滚方式**：不再手动建 `recover/` 目录备份；需要回退改动时使用 `git diff`、`git restore` 或 `git revert`，实验前先确保工作区干净或已提交。
- **Commit 溯源**：每次在算家云或本地跑正式实验时，将当前 `git rev-parse --short HEAD`（及是否 dirty）记录到实验输出 JSON 或 `docs/*-RESULTS-*.md` 中，确保每份读数都能精确对应到代码版本。
- **收尾提交门禁（每次改完必 commit）**：任何 Agent 修改代码、脚本或文档后、结束交付前，必须：① `git status --short` 核对并**仅暂存自己本轮改动的文件**（禁止盲目 `git add -A` 误带其他会话未完成草稿）；② 运行 `python -m pytest -q tests/test_invariants.py` 自检；③ 在当前工作分支执行 `git commit`（未 commit 不算收尾）；④ 若需同步给 Gemini Web，再执行 `tools\sync_gemini_snapshot.ps1`。

---

## 4. 算家云（VPS）同步规范

- 算家云不连 GitHub，继续通过本地 `vps/vps_upload.py`（如 `_push_*.sh`）上传代码；
- 上传前必须先在本地对应分支提交（或明确标注基于哪个 commit），禁止让远端跑“本地未入库、无法追溯的改版”；
- 权重、数据集与训练产出继续保存在算家云 `sj-fs` / 本地 `out*/` / 网盘，不进 Git。

---

## 5. 与 Gemini 协作规范（本地 Git + Google Drive `ai-sync/`）

- **交换目录边界**：Google Drive 桌面版同步交换目录固定为 `G:\我的云端硬盘\ai-sync\harp-llm\{patches,snapshots,reports}\`（Git Bash 下为 `/g/我的云端硬盘/ai-sync/harp-llm/...`），本地真实代码仓库保持在原硬盘路径，**严禁**将代码仓库放进 Google Drive 同步。
- **发起审查前**：
  1. 确保改动已本地 `git commit`；
  2. 将当前分支名和 commit hash（`git rev-parse --short HEAD`）提供给 Gemini；
  3. 因 Gemini Web 不能直接读取 `.zip`，请运行同步脚本将当前 `HEAD` 的纯净源码树（只含 Git 跟踪文件、不含 `.git`）增量同步到展开目录 `G:\我的云端硬盘\ai-sync\harp-llm\snapshots\latest\`：
     ```powershell
     powershell -ExecutionPolicy Bypass -File tools\sync_gemini_snapshot.ps1
     ```
     或仅导出增量补丁给 Gemini：`git diff <base>..HEAD > "/g/我的云端硬盘/ai-sync/harp-llm/patches/diff_$(git rev-parse --short HEAD).patch"`。
- **合入 Gemini 补丁时**：
  1. 从 `G:\我的云端硬盘\ai-sync\harp-llm\patches\` 读取 Gemini 写入的 `.patch` 文件；
  2. 先切新分支（如 `git checkout -b gemini/<topic>`）；
  3. 必须先执行 `git apply --check <patch>` 校验是否与当前版本冲突（必要时用 `--3way`），**禁止整包覆盖源文件**；
  4. 合入后跑回归测试 `python -m pytest -q tests/test_invariants.py`，全部通过后再 `git commit` 并合并回 `main`。
