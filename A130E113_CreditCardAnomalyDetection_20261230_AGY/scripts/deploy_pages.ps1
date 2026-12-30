# 一鍵部署靜態網站至 Firebase Hosting / Cloudflare Pages / GitHub Pages
param(
    [ValidateSet("firebase", "cloudflare", "github-pages")]
    [string]$Target = "github-pages"
)
$ErrorActionPreference = "Stop"
$ProjectDir = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectDir

$SiteName = "A130E113_CreditCardAnomalyDetection_20261230_AGY"

switch ($Target) {
    "firebase" {
        Write-Host "部署至 Firebase Hosting（需要 Node.js / npx 與 Firebase 帳號登入）..." -ForegroundColor Cyan
        if (-not (Get-Command npx -ErrorAction SilentlyContinue)) {
            Write-Error "找不到 npx。請先安裝 Node.js LTS：winget install --id OpenJS.NodeJS.LTS -e"
            exit 1
        }
        npx firebase-tools login
        npx firebase-tools deploy --only hosting
    }
    "cloudflare" {
        Write-Host "部署至 Cloudflare Pages（名稱：$SiteName）..." -ForegroundColor Cyan
        if (-not (Get-Command npx -ErrorAction SilentlyContinue)) {
            Write-Error "找不到 npx。請先安裝 Node.js LTS：winget install --id OpenJS.NodeJS.LTS -e"
            exit 1
        }
        npx wrangler pages project create $SiteName.ToLower().Replace("_", "-") --production-branch=main
        npx wrangler pages deploy public --project-name=$SiteName.ToLower().Replace("_", "-")
    }
    "github-pages" {
        Write-Host "準備 GitHub Pages 分支 gh-pages..." -ForegroundColor Cyan
        Write-Host "若已完成 scripts/deploy_github.ps1，亦可於 GitHub Repo Settings -> Pages 選擇 gh-pages 分支部署。"
        if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
            Write-Error "找不到 git。請先安裝 Git。"
            exit 1
        }
        git subtree push --prefix public origin gh-pages
    }
}
