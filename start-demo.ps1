<#
rag-platform 展示用一鍵啟動腳本（筆電或桌機都能用）

做的事：
  1. 確認 Docker 有開，啟動 Qdrant
  2. 確認連得到 Ollama（筆電會透過 .env 的 OLLAMA_URL 連回桌機），並先把模型載入記憶體（暖機）
  3. 檢查 OCR 服務、ANTHROPIC_API_KEY（沒有也能展示，只是那個功能不能用）
  4. 各開一個縮小的視窗跑後端、前端，等兩個都好了自動打開瀏覽器

用法（在 repo 根目錄）：
  .\start-demo.ps1              # 全部啟動
  .\start-demo.ps1 -CheckOnly   # 只做檢查，不啟動前後端（出門前先跑這個）
  .\start-demo.ps1 -NoWarmup    # 跳過模型暖機

關閉：後端、前端兩個視窗各按 Ctrl+C 再關掉；Qdrant 不用關（要關就 docker compose down）。

注意：這支腳本不會把 Tailscale IP、API key 印在畫面上，展示時開著也沒關係。
#>
param(
    [switch]$CheckOnly,
    [switch]$NoWarmup,
    [string]$CondaEnv = "rag-platform"
)

$ErrorActionPreference = "Stop"
$Root     = $PSScriptRoot
$Backend  = Join-Path $Root "backend"
$Frontend = Join-Path $Root "frontend"
$BackendUrl  = "http://127.0.0.1:8000"
$FrontendUrl = "http://localhost:5173"

function Write-Step($msg) { Write-Host "`n▶ $msg" -ForegroundColor Cyan }
function Write-Ok($msg)   { Write-Host "  ✔ $msg" -ForegroundColor Green }
function Write-Warn($msg) { Write-Host "  ⚠ $msg" -ForegroundColor Yellow }
function Write-Fail($msg) { Write-Host "  ✘ $msg" -ForegroundColor Red }

# 讀 .env：跟後端一樣，先找 backend\.env，沒有再找根目錄 .env（筆電用根目錄那份）
function Get-DotEnvValue([string]$Name) {
    foreach ($path in @((Join-Path $Backend ".env"), (Join-Path $Root ".env"))) {
        if (-not (Test-Path $path)) { continue }
        foreach ($line in Get-Content $path -Encoding UTF8) {
            $t = $line.Trim()
            if ($t -eq "" -or $t.StartsWith("#")) { continue }
            if ($t -match "^\s*(export\s+)?$([regex]::Escape($Name))\s*=\s*(.*)$") {
                return $Matches[2].Trim().Trim('"').Trim("'")
            }
        }
    }
    return $null
}

function Test-Url([string]$Url, [int]$TimeoutSec = 3) {
    try {
        Invoke-WebRequest -Uri $Url -TimeoutSec $TimeoutSec -UseBasicParsing | Out-Null
        return $true
    } catch { return $false }
}

function Wait-Url([string]$Url, [int]$MaxSec, [string]$Name) {
    $sw = [Diagnostics.Stopwatch]::StartNew()
    while ($sw.Elapsed.TotalSeconds -lt $MaxSec) {
        if (Test-Url $Url 3) { Write-Ok "$Name 已就緒（$([int]$sw.Elapsed.TotalSeconds) 秒）"; return $true }
        Start-Sleep -Seconds 2
    }
    Write-Fail "$Name 等了 $MaxSec 秒還沒好，請看它的視窗有沒有錯誤訊息"
    return $false
}

$problems = 0

# ---------- 1. Docker + Qdrant ----------
Write-Step "1/5 Docker 與 Qdrant"
docker info *> $null
if ($LASTEXITCODE -ne 0) {
    Write-Fail "Docker 沒有在執行，請先打開 Docker Desktop，等左下角變綠燈再重跑"
    exit 1
}
Write-Ok "Docker 執行中"
Push-Location $Root
docker compose up -d *> $null
$composeExit = $LASTEXITCODE
Pop-Location
if ($composeExit -ne 0) { Write-Fail "docker compose up 失敗，請在 repo 根目錄手動執行 docker compose up -d 看錯誤"; exit 1 }
if (Wait-Url "http://localhost:6333/" 30 "Qdrant") { } else { exit 1 }

# ---------- 2. Ollama ----------
Write-Step "2/5 Ollama（模型）"
$ollama = Get-DotEnvValue "OLLAMA_URL"
if (-not $ollama) { $ollama = "http://localhost:11434" }
$ollama = $ollama.TrimEnd("/")
$llmModel = Get-DotEnvValue "OLLAMA_LLM_MODEL"
if (-not $llmModel) { $llmModel = "qwen3:14b" }
$where = if ($ollama -match "localhost|127\.0\.0\.1") { "本機" } else { "遠端（.env 的 OLLAMA_URL）" }
try {
    $tags = Invoke-RestMethod -Uri "$ollama/api/tags" -TimeoutSec 8
    Write-Ok "連得到 $where 的 Ollama"
    $names = @($tags.models | ForEach-Object { $_.name })
    foreach ($m in @($llmModel, "bge-m3")) {
        if ($names | Where-Object { $_ -eq $m -or $_ -eq "$m`:latest" }) { Write-Ok "模型 $m 存在" }
        else { Write-Warn "找不到模型 $m（在跑 Ollama 的那台執行 ollama pull $m）"; $problems++ }
    }
} catch {
    Write-Fail "連不到 $where 的 Ollama"
    Write-Host "     → 桌機有沒有開機、沒睡眠？Ollama 和 Tailscale 有沒有在跑？" -ForegroundColor Yellow
    Write-Host "     → 網路不通的話試手機熱點；真的不行就改用雲端版展示" -ForegroundColor Yellow
    exit 1
}

if (-not $NoWarmup -and -not $CheckOnly) {
    Write-Host "  … 暖機：把 $llmModel 和 bge-m3 先載入記憶體（第一次約 20～60 秒）"
    try {
        # prompt 空白 = 只載入模型不生成；keep_alive 讓模型留在記憶體 30 分鐘，展示時第一題不會卡
        $body = @{ model = $llmModel; prompt = ""; keep_alive = "30m" } | ConvertTo-Json
        Invoke-RestMethod -Uri "$ollama/api/generate" -Method Post -Body $body -ContentType "application/json" -TimeoutSec 180 | Out-Null
        $body = @{ model = "bge-m3"; input = "暖機"; keep_alive = "30m" } | ConvertTo-Json
        Invoke-RestMethod -Uri "$ollama/api/embed" -Method Post -Body $body -ContentType "application/json; charset=utf-8" -TimeoutSec 120 | Out-Null
        Write-Ok "模型已載入"
    } catch {
        Write-Warn "暖機失敗（不影響啟動，只是第一題會比較慢）"
    }
}

# ---------- 3. 選配功能 ----------
Write-Step "3/5 選配功能（沒有也能展示）"
$ocr = Get-DotEnvValue "OCR_URL"
if (-not $ocr) {
    Write-Warn "沒設定 OCR_URL：掃描版 PDF 不能上傳（文字版 PDF 不受影響）"
} elseif (Test-Url ($ocr.TrimEnd("/") + "/health") 5) {
    Write-Ok "OCR 服務連線正常"
} else {
    Write-Warn "連不到 OCR 服務：要展示掃描檔的話，先在桌機啟動 ocr_service"
}
if (Get-DotEnvValue "ANTHROPIC_API_KEY") {
    Write-Ok "有 ANTHROPIC_API_KEY（額度要另外到 Anthropic Console 確認）"
} else {
    Write-Warn "沒有 ANTHROPIC_API_KEY：Claude Agent 模式不能用"
}

if ($CheckOnly) {
    Write-Host ""
    if ($problems -eq 0) { Write-Host "檢查完成，可以展示。" -ForegroundColor Green }
    else { Write-Host "檢查完成，有 $problems 個警告，請看上面黃色的項目。" -ForegroundColor Yellow }
    exit 0
}

# ---------- 4. 後端 ----------
Write-Step "4/5 後端（port 8000）"
if (Test-Url "$BackendUrl/api/categories") {
    Write-Ok "後端已經在跑，略過"
} else {
    $cmd = "Set-Location '$Backend'; conda activate $CondaEnv; uvicorn main:app --host 127.0.0.1 --port 8000 --no-use-colors"
    Start-Process pwsh -ArgumentList "-NoExit", "-Command", $cmd -WindowStyle Minimized
    Write-Host "  … 已在縮小的視窗啟動，等它就緒"
    if (-not (Wait-Url "$BackendUrl/api/categories" 120 "後端")) { exit 1 }
}

# ---------- 5. 前端 ----------
Write-Step "5/5 前端（port 5173）"
if (Test-Url $FrontendUrl) {
    Write-Ok "前端已經在跑，略過"
} else {
    $install = if (Test-Path (Join-Path $Frontend "node_modules")) { "" } else { "npm install; " }
    # 只綁本機：不印出區網、Tailscale IP，同網路的其他人也連不進來
    $cmd = "Set-Location '$Frontend'; ${install}npx vite --host localhost"
    Start-Process pwsh -ArgumentList "-NoExit", "-Command", $cmd -WindowStyle Minimized
    Write-Host "  … 已在縮小的視窗啟動，等它就緒"
    if (-not (Wait-Url $FrontendUrl 90 "前端")) { exit 1 }
}

Start-Process $FrontendUrl
Write-Host "`n全部就緒，已打開 $FrontendUrl" -ForegroundColor Green
Write-Host "提醒：展示前 本地 RAG、Claude Agent 各問一題暖機；終端機視窗保持縮小。" -ForegroundColor Green
