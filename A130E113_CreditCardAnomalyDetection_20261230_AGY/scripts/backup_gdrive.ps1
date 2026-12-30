# 一鍵打包專案程式、Markdown、圖表與報告，並備份至 Google Drive
param(
    [string]$GoogleDriveDir = ""
)
$ErrorActionPreference = "Stop"

$ProjectDir = Split-Path -Parent $PSScriptRoot
$ProjectName = "A130E113_CreditCardAnomalyDetection_20261230_AGY"
$BackupDir = Join-Path $ProjectDir "backup"
New-Item -ItemType Directory -Force -Path $BackupDir | Out-Null

$ZipPath = Join-Path $BackupDir "${ProjectName}_backup.zip"
if (Test-Path $ZipPath) { Remove-Item $ZipPath -Force }

# 排除 .venv、__pycache__、大型原始 CSV 與 backup 自身
$Stage = Join-Path $env:TEMP "${ProjectName}_stage"
if (Test-Path $Stage) { Remove-Item $Stage -Recurse -Force }
New-Item -ItemType Directory -Force -Path $Stage | Out-Null

robocopy $ProjectDir $Stage /E /XD .venv __pycache__ backup .git data /XF *.pyc *.zip | Out-Null
Compress-Archive -Path "$Stage\*" -DestinationPath $ZipPath -Force
Remove-Item $Stage -Recurse -Force

Write-Host "[OK] 已建立備份壓縮檔：$ZipPath" -ForegroundColor Green

# 自動偵測常見 Google Drive 掛載路徑
$Candidates = @(
    $GoogleDriveDir,
    "G:\我的雲端硬碟",
    "G:\My Drive",
    "$env:USERPROFILE\Google Drive",
    "$env:USERPROFILE\My Drive"
) | Where-Object { $_ -and (Test-Path $_) }

if ($Candidates.Count -gt 0) {
    $Dest = Join-Path $Candidates[0] $ProjectName
    New-Item -ItemType Directory -Force -Path $Dest | Out-Null
    Copy-Item $ZipPath -Destination $Dest -Force
    Write-Host "[OK] 已同步備份至 Google Drive：$Dest" -ForegroundColor Green
} else {
    Write-Host "[INFO] 本機尚未掛載 Google Drive Desktop，請直接將以下檔案拖曳上傳至 Google Drive：" -ForegroundColor Yellow
    Write-Host "       $ZipPath"
}
