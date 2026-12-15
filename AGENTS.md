# AGENTS.md — harp-llm 项目协作与 Git 规范

本文件是对上级 [ZCode/AGENTS.md](../AGENTS.md) 通用纪律的补充，约束 `harp-llm` 在 Git / GitHub 迁移后的代码修改、算家云同步、实验记录与在线 Gemini 协作流程。

---

## 1. 继承的通用纪律（不可跳过）

- 仍须严格遵守上级 `../AGENTS.md` 全部条款：
  - **任务账本**：[docs/TASK-LEDGER.md](docs/TASK-LEDGER.md) 只增不删，未完成或被搁置的分支必须在账本留档；
  - **实验编号**：编号一经使用永不复用；
  - **产物管理**：先读 [docs/ARTIFACT-MANAGEMENT.md](docs/ARTIFACT-MANAGEMENT.md)，严禁读取或提交 `.pt` / `.safetensors` / `data/` / `out*/` 等大文件或二进制。

---

## 2. 仓库边界：代码走 GitHub，大资产走算家云/网盘

- **GitHub 仅跟踪**：`harpll/`、`tests/`、`docs/`、`analysis/`、`tools/`、`vps/` 脚本与配置、根目录 `*.py` / `*.sh` / `*.md`、`AGENTS.md`、`.gitignore`。
- **严禁提交进 Git**：
  - 模型权重与检查点（`*.pt`、`*.safetensors`、`*.gguf`、`*.bin`）
  - 数据集与大模型生成物（`data/`、`*.jsonl`、`out/`、`out_*/`、`_tmp/`）
  - 可执行文件与压缩包（`*.exe`、`*.tar.gz`、`*.tgz`、`*.zip`，包括 `vps/plink.exe`）
  - 任何服务器凭据（`*VPS*.txt`、`.env`、`*.key`、`*.pem`）
- 提交前必须检查 `git status --short` 与 `git diff --stat`，确认无大文件或敏感信息混入（GitHub 单文件上限 100 MB，仓库代码应保持在 10 MB 以内）。

---

## 3. 分支与提交约定

- **仓库性质**：GitHub **Public** 仓库（`harp-llm`）。
- **`main` 分支（受保护基线）**：
  - 始终保持可执行、单元测试与 `--selftest` 通过；
  - **禁止**在 `main` 上直接堆未验证的试探性修改，**禁止**对 `main` 执行 `git push --force`。
- **工作分支命名**：
  - 新实验 / 消融：`exp/<round-or-topic>`（例如 `exp/e21-head-hidden`）
  - Bug 修复：`fix/<short-desc>`（例如 `fix/rollout-mask-align`）
  - 文档 / 账本更新：`docs/<short-desc>`
- **回滚方式**：不再手动建 `recover/` 目录备份；需要回退改动时使用 `git diff`、`git restore` 或 `git revert`，实验前先确保工作区干净或已提交。
- **Commit 溯源**：每次在算家云或本地跑正式实验时，将当前 `git rev-parse --short HEAD`（及是否 dirty）记录到实验输出 JSON 或 `docs/*-RESULTS-*.md` 中，确保每份读数都能精确对应到代码版本。

---

## 4. 算家云（VPS）同步规范

- 代码优先通过 Git 同步：本地在对应分支 `git push`，算家云实例上 `git pull` 拉取同一分支；
- 若暂时使用 `vps/vps_upload.py` 推单文件热补丁，必须先在本地分支提交（或明确标注基于哪个 commit），禁止让远端跑“本地未入库的神秘改版”；
- 权重、数据集与训练产出继续保存在算家云 `sj-fs` / 本地 `out*/` / 网盘，不进 Git。

---

## 5. 与在线 Gemini（私有仓库）协作规范

私有仓库无法被在线 Gemini 直接拉取，按以下流程实现无错位双向同步：

1. **给 Gemini 看最新代码（导出纯净快照）**：
   - 使用 `git archive -o harp-code.zip HEAD`（通常 < 5 MB，严格对应当前最新 commit，不含大文件与历史垃圾）。
   - 或仅导出当前分支相对 `main` 的改动：`git diff main...HEAD > branch.patch`。
2. **应用 Gemini 给出的修改建议**：
   - 要求对方输出标准 **unified diff（`.patch`）**，不要整文件直接覆盖；
   - 本地 Agent 必须先执行：
     ```bash
     git apply --check suggested.patch
     ```
   - 确认无冲突、不会静默覆盖近期已修 Bug 后，再 `git apply suggested.patch`；
   - 修改后运行相关 `pytest` 与 `--selftest`，确认通过再 `git commit`。

---

## 6. 与 Gemini 协作规范（追加固定流程）

- **交换目录边界**：Google Drive 桌面版同步交换目录固定为 `G:\我的云端硬盘\ai-sync\harp-llm\{patches,snapshots,reports}\`（Git Bash 下为 `/g/我的云端硬盘/ai-sync/harp-llm/...`），本地真实代码仓库保持在原硬盘路径，**严禁**将代码仓库放进 Google Drive 同步。
- **发起审查前**：
  1. 确保改动已 `git commit` 并 `git push` 到 GitHub；
  2. 将当前分支名和完整或短 commit hash（`git rev-parse --short HEAD`）提供给 Gemini；
  3. 如需 Gemini 一次性审计全仓多个文件，执行：
     ```bash
     git archive -o "/g/我的云端硬盘/ai-sync/harp-llm/snapshots/code_$(git rev-parse --short HEAD).zip" HEAD
     ```
     导出纯代码快照（只含 Git 跟踪文件）。
- **合入 Gemini 补丁时**：
  1. 从 `G:\我的云端硬盘\ai-sync\harp-llm\patches\` 读取 Gemini 写入的 `.patch` 文件；
  2. 先切新分支（如 `git checkout -b gemini/<topic>`）；
  3. 必须先执行 `git apply --check <patch>` 校验是否与当前版本冲突（必要时用 `--3way`），**禁止整包覆盖源文件**；
  4. 合入后跑回归测试 `pytest -q tests/test_invariants.py`，全部通过后再 `git commit`、`git push` 并合并回 `main`。
