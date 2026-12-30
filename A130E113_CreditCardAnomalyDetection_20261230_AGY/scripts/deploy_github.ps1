# 一鍵初始化 Git 並上傳至 GitHub 新 Repository
# 使用前請先安裝 Git (https://git-scm.com/) 與 GitHub CLI (https://cli.github.com/) 並執行 gh auth login
$ErrorActionPreference = "Stop"

$RepoName = "A130E113_CreditCardAnomalyDetection_20261230_AGY"
$Owner = "chang-rgd"
$ProjectDir = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectDir

if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    Write-Error "找不到 git。請先安裝 Git：winget install --id Git.Git -e"
    exit 1
}

if (-not (Test-Path ".git")) {
    git init
    git branch -M main
}

git add .
git status

$msg = "Initial commit: $RepoName (30 models + PCA/t-SNE/UMAP + Gradio + FastAPI + PPT/Word)"
git commit -m $msg

if (Get-Command gh -ErrorAction SilentlyContinue) {
    gh repo create "$Owner/$RepoName" --public --source=. --remote=origin --push
} else {
    Write-Host "尚未安裝 gh CLI。請先於瀏覽器建立 https://github.com/$Owner/$RepoName ，再執行：" -ForegroundColor Yellow
    Write-Host "  git remote add origin https://github.com/$Owner/$RepoName.git"
    Write-Host "  git push -u origin main"
}
