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
- **处理从 Web Gemini 返回的数据**（位于 `G:\我的云端硬盘\ai-sync\harp-llm\`）：
  1. **`patches\*.patch`（代码/文档补丁）**：
     - 优先使用一键脚本：`powershell -ExecutionPolicy Bypass -File tools\apply_gemini_patch.ps1`（加 `-MergeToMain` 可在测试通过后自动合并回 `main`、刷新 `snapshots\latest\` 并将补丁归档到 `patches\applied\`）；
     - 手动操作时：先切新分支（如 `git checkout -b gemini/<topic>`）→ 必须先执行 `git apply --check <patch>`（必要时 `--3way`），**禁止整包覆盖源文件** → 跑 `python -m pytest -q tests/test_invariants.py` 全通后再仅暂存补丁改动文件 `git commit` 并合并回 `main`。
  2. **`reports\*.md` 与 `reports\*.gdoc`（设计/审计报告）**：
     - 普通 `.md` 可直接读取，先核对文首 `Based on commit:` 与本地当前 `HEAD` 是否一致，再对照本地真实代码验证后执行（不盲信未核实描述）；
     - **若遇到 `.gdoc`（如 `xxx.md.gdoc`）**：这是 Web Gemini 误用 Google Docs 生成的网页快捷方式，本地 Agent 无法读取正文。有 `gdrive` CLI 权限时先 `gdrive readonly ls 1qbQwdUAsm2pBnG8ForQTSDt45LSKc5Ck` 查到 ID 再执行 `gdrive readonly export <FILE_ID> "<reports目录>\xxx.md" --format md` 导出后读取；无 `gdrive` 权限时**立刻提示用户**在浏览器点「文件 → 下载 → Markdown (.md)」存回同目录或请 Antigravity 导出，**严禁猜测 `.gdoc` 内容**。
  3. **`reports\SYNC_HISTORY.md` 与 `snapshots\`**：
     - `SYNC_HISTORY.md` 由 `sync_gemini_snapshot.ps1` / `apply_gemini_patch.ps1` 自动追加（只增不删，用于核对提交版本和回滚点）；
     - `snapshots\latest\` 仅作本地向 Web 输出的只读镜像，禁止反向拷回代码库覆盖源文件。
