param(
    [string]$RepoId = "Olannnn/bogor-headlight-overlays",
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$projectRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..")).Path
$bytetrackRoot = Join-Path $projectRoot "outputs\nb09_bytetrack"

$hfCandidates = @(
    (Join-Path $projectRoot ".venv\Scripts\hf.exe"),
    "C:\Users\Public\.venv\Scripts\hf.exe"
)
$hf = $hfCandidates | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
if (-not $hf) {
    $cmd = Get-Command hf -ErrorAction SilentlyContinue
    if ($cmd) { $hf = $cmd.Source }
}
if (-not $hf) {
    throw "CLI 'hf' tidak ditemukan. Pasang huggingface_hub[cli] di .venv atau PATH."
}

$env:HF_HUB_DISABLE_XET = "1"
$env:HF_HUB_ENABLE_HF_TRANSFER = "0"

Write-Host "Memeriksa sesi login Hugging Face..." -ForegroundColor Cyan
& $hf auth whoami
if ($LASTEXITCODE -ne 0) {
    throw "Belum login ke Hugging Face. Jalankan 'hf auth login' terlebih dahulu."
}

$models = @(
    "teacher_v3",
    "student_baseline",
    "student_distilled",
    "student_distilled_feature_only",
    "student_distilled_hybrid"
)
$cameras = @(
    "bogor-kab-bappenda1",
    "bogor-kab-bappenda2",
    "bogor-kab-bappenda3",
    "bogor-kab-pdam2",
    "bogor-kab-pemda2"
)
$suffixes = @("_overlay.mp4", "_overlay_with_standar.mp4")

$missingFiles = @()
$totalFiles = 0
$totalBytes = [int64]0

foreach ($model in $models) {
    $overlaysDir = Join-Path $bytetrackRoot "$model\overlays"
    if (-not (Test-Path -LiteralPath $overlaysDir -PathType Container)) {
        throw "Direktori overlay tidak ditemukan: $overlaysDir"
    }
    foreach ($camera in $cameras) {
        foreach ($suffix in $suffixes) {
            $fileName = "$camera$suffix"
            $filePath = Join-Path $overlaysDir $fileName
            if (-not (Test-Path -LiteralPath $filePath -PathType Leaf)) {
                $missingFiles += "revisi_kp/$model/$fileName"
            }
            else {
                $totalFiles += 1
                $totalBytes += (Get-Item -LiteralPath $filePath).Length
            }
        }
    }
}

if ($missingFiles.Count -gt 0) {
    throw ("File overlay berikut hilang ($($missingFiles.Count)): " + ($missingFiles -join ", "))
}

$totalMb = [math]::Round($totalBytes / 1MB, 2)
Write-Host "Terverifikasi $totalFiles file video overlay H.264 ($totalMb MB) untuk repo '$RepoId'." -ForegroundColor Green

foreach ($model in $models) {
    $overlaysDir = Join-Path $bytetrackRoot "$model\overlays"
    $pathInRepo = "revisi_kp/$model"
    $commitMsg = "Upload Revisi-KP $model H.264 overlays (10 videos)"
    Write-Host "`n===== Mengunggah $model -> $RepoId/$pathInRepo =====" -ForegroundColor Cyan
    if ($DryRun) {
        Write-Host "[DryRun] & `"$hf`" upload `"$RepoId`" `"$overlaysDir`" `"$pathInRepo`" --repo-type dataset --include `"*_overlay*.mp4`" --commit-message `"$commitMsg`"" -ForegroundColor Yellow
        continue
    }
    & $hf upload $RepoId $overlaysDir $pathInRepo --repo-type dataset --include "*_overlay*.mp4" --commit-message $commitMsg
    if ($LASTEXITCODE -ne 0) {
        throw "Upload gagal untuk model '$model' (exit code $LASTEXITCODE)."
    }
}

Write-Host "`nSelesai: seluruh $totalFiles video overlay Revisi-KP siap di dataset '$RepoId'." -ForegroundColor Green
