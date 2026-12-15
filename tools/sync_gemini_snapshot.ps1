# Sync HEAD (Git-tracked files only, no .git) to Google Drive snapshots/latest/
# Unchanged files are skipped by SHA-256 so Drive Desktop only syncs diffs.
param(
    [switch]$RequireClean
)
$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$TargetRoot = "G:\我的云端硬盘\ai-sync\harp-llm\snapshots"
$LatestDir = Join-Path $TargetRoot "latest"
$Branch = (git -C $RepoRoot rev-parse --abbrev-ref HEAD).Trim()
$Sha = (git -C $RepoRoot rev-parse --short HEAD).Trim()

$dirtyLines = git -C $RepoRoot -c core.quotepath=false status --porcelain | Where-Object {
    $_ -match '\.(py|sh|ps1|bat|md|json|gitattributes)$'
}
if ($dirtyLines -and $dirtyLines.Count -gt 0) {
    Write-Warning ("Working tree has {0} uncommitted code/doc file(s); snapshot ONLY exports committed HEAD ({1})!" -f $dirtyLines.Count, $Sha)
    $dirtyLines | ForEach-Object { Write-Warning ("  " + $_) }
    if ($RequireClean) {
        throw "Aborting because -RequireClean was specified. Commit your changes first."
    }
}

$TmpTar = Join-Path $env:TEMP ("git_arch_harp_" + [guid]::NewGuid().ToString("N") + ".tar")
$TmpDir = Join-Path $env:TEMP ("git_arch_harp_" + [guid]::NewGuid().ToString("N"))

try {
    New-Item -ItemType Directory -Path $TmpDir -Force | Out-Null
    New-Item -ItemType Directory -Path $LatestDir -Force | Out-Null

    git -C $RepoRoot archive --format=tar -o $TmpTar HEAD
    if ($LASTEXITCODE -ne 0) { throw "git archive failed" }

    python -c "import sys, tarfile; tf = tarfile.open(sys.argv[1], 'r', encoding='utf-8'); kw = {'filter': 'data'} if sys.version_info >= (3, 12) else {}; tf.extractall(sys.argv[2], **kw); tf.close()" $TmpTar $TmpDir
    if ($LASTEXITCODE -ne 0) { throw "tar extract failed" }

    $srcFiles = Get-ChildItem -LiteralPath $TmpDir -Recurse -File
    $srcSet = @{}
    $copied = 0; $unchanged = 0; $removed = 0; $totalBytes = 0

    foreach ($sf in $srcFiles) {
        $rel = $sf.FullName.Substring($TmpDir.Length + 1)
        $srcSet[$rel] = $true
        $totalBytes += $sf.Length
        $df = Join-Path $LatestDir $rel
        $needCopy = $true
        if (Test-Path -LiteralPath $df) {
            $sh = (Get-FileHash -LiteralPath $sf.FullName -Algorithm SHA256).Hash
            $dh = (Get-FileHash -LiteralPath $df -Algorithm SHA256).Hash
            if ($sh -eq $dh) { $needCopy = $false }
        }
        if ($needCopy) {
            $parent = Split-Path -Parent $df
            if (-not (Test-Path -LiteralPath $parent)) { New-Item -ItemType Directory -Path $parent -Force | Out-Null }
            Copy-Item -LiteralPath $sf.FullName -Destination $df -Force
            $copied++
        } else {
            $unchanged++
        }
    }

    Get-ChildItem -LiteralPath $LatestDir -Recurse -File | ForEach-Object {
        $rel = $_.FullName.Substring($LatestDir.Length + 1)
        if (-not $srcSet.ContainsKey($rel)) {
            Remove-Item -LiteralPath $_.FullName -Force
            $removed++
        }
    }

    $meta = "repo=harp-llm`nbranch=$Branch`ncommit=$Sha`nfiles=$($srcFiles.Count)`nupdated=$(Get-Date -Format o)`n"
    [System.IO.File]::WriteAllText((Join-Path $TargetRoot "SNAPSHOT_VERSION.txt"), $meta, [System.Text.UTF8Encoding]::new($false))

    $ReportsDir = "G:\我的云端硬盘\ai-sync\harp-llm\reports"
    if (-not (Test-Path -LiteralPath $ReportsDir)) { New-Item -ItemType Directory -Path $ReportsDir -Force | Out-Null }
    $HistFile = Join-Path $ReportsDir "SYNC_HISTORY.md"
    if (-not (Test-Path -LiteralPath $HistFile)) {
        [System.IO.File]::WriteAllText($HistFile, "# harp-llm Sync & Patch History`n`n", [System.Text.UTF8Encoding]::new($false))
    }
    $Subject = (git -C $RepoRoot log -1 --pretty=%s HEAD).Trim()
    $Entry = "- [$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] **SYNC_SNAPSHOT** | branch=``$Branch`` | commit=``$Sha`` ($Subject) | total=$($srcFiles.Count) copied=$copied removed=$removed | rollback: ``git reset --hard $Sha```n"
    [System.IO.File]::AppendAllText($HistFile, $Entry, [System.Text.UTF8Encoding]::new($false))

    Write-Output ("Synced harp-llm @ {0} ({1}) -> {2} | total={3} ({4:N2} MB) copied={5} unchanged={6} removed={7}" -f $Sha, $Branch, $LatestDir, $srcFiles.Count, ($totalBytes / 1MB), $copied, $unchanged, $removed)
} finally {
    if (Test-Path -LiteralPath $TmpTar) { Remove-Item -LiteralPath $TmpTar -Force -ErrorAction SilentlyContinue }
    if (Test-Path -LiteralPath $TmpDir) { Remove-Item -LiteralPath $TmpDir -Recurse -Force -ErrorAction SilentlyContinue }
}
