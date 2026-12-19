param(
    [ValidateSet("01_prepare", "02_baseline", "03_teacher", "04_pseudo", "05_distilled", "06_evaluate")]
    [string]$StartAt = "01_prepare"
)

$ErrorActionPreference = "Stop"
$projectRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..")).Path

$pythonCandidates = @(
    (Join-Path $projectRoot ".venv\Scripts\python.exe"),
    "C:\Users\Public\.venv\Scripts\python.exe"
)
$python = $pythonCandidates | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
if (-not $python) {
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if ($cmd) { $python = $cmd.Source }
}
if (-not $python) {
    throw "Python tidak ditemukan. Aktifkan virtualenv atau pasang di .venv."
}

$stages = @(
    @{ Key = "01_prepare";   Script = "scripts\01_prepare_data.py" },
    @{ Key = "02_baseline";  Script = "scripts\02_train_baseline_student.py" },
    @{ Key = "03_teacher";   Script = "scripts\03_train_teacher_dino.py" },
    @{ Key = "04_pseudo";    Script = "scripts\04_generate_pseudo_labels.py" },
    @{ Key = "05_distilled"; Script = "scripts\05_train_distilled_student.py" },
    @{ Key = "06_evaluate";  Script = "scripts\06_evaluate_ablation.py" }
)

$startIdx = ($stages | ForEach-Object { $_.Key }).IndexOf($StartAt)
if ($startIdx -lt 0) { throw "StartAt tidak dikenal: $StartAt" }

Push-Location $projectRoot
try {
    Write-Host "Menjalankan unit test sebelum pipeline..." -ForegroundColor Cyan
    & $python -m pytest -q
    if ($LASTEXITCODE -ne 0) { throw "Unit test gagal!" }

    for ($i = $startIdx; $i -lt $stages.Count; $i++) {
        $stage = $stages[$i]
        Write-Host "`n===== Menjalankan $($stage.Key) ($($stage.Script)) =====" -ForegroundColor Green
        & $python (Join-Path $projectRoot $stage.Script)
        if ($LASTEXITCODE -ne 0) {
            throw "Tahap $($stage.Key) gagal dengan exit code $LASTEXITCODE"
        }
    }
}
finally {
    Pop-Location
}

Write-Host "`nPipeline selesai dengan sukses." -ForegroundColor Green
