<#
.SYNOPSIS
    One-command Windows bootstrap and launch script for AssetLoom Studio.
.DESCRIPTION
    Checks prerequisites (Python 3.10+, Node.js/npm), idempotently bootstraps
    virtual environment & frontend dependencies, reuses existing data directory,
    enforces loopback binding by default, never triggers automatic AI model
    downloads, and verifies end-to-end health of GPU Worker, FastAPI Backend,
    and Vite Frontend.
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\scripts\assetloom-win.ps1
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\scripts\assetloom-win.ps1 -SmokeOnly -DataDir "$env:TEMP\al-smoke" -WorkerPort 19770 -BackendPort 19780 -FrontendPort 15173
#>
[CmdletBinding()]
param(
    [string]$BindHost = "127.0.0.1",
    [int]$WorkerPort = 18770,
    [int]$BackendPort = 18780,
    [int]$FrontendPort = 5173,
    [string]$DataDir = "",
    [string]$VenvDir = "",
    [string]$ComfyUIUrl = "",
    [switch]$SmokeOnly,
    [switch]$SkipFrontend,
    [switch]$SkipInstall,
    [switch]$AllowRemote,
    [switch]$NoBrowser,
    [int]$TimeoutSec = 45
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$LoopbackHosts = @("127.0.0.1", "localhost", "::1")

if (-not $AllowRemote -and ($LoopbackHosts -notcontains $BindHost)) {
    Write-Error "Refusing to bind non-loopback host '$BindHost' without -AllowRemote."
    exit 2
}

if ([string]::IsNullOrWhiteSpace($DataDir)) {
    $DataDir = Join-Path $RepoRoot ".local-reference\studio-data"
}
if ([string]::IsNullOrWhiteSpace($VenvDir)) {
    $VenvDir = Join-Path $RepoRoot ".venv"
}

function Test-PortFree {
    param([string]$HostName, [int]$Port)
    $client = New-Object System.Net.Sockets.TcpClient
    try {
        $iar = $client.BeginConnect($HostName, $Port, $null, $null)
        $connected = $iar.AsyncWaitHandle.WaitOne(250, $false)
        if ($connected -and $client.Connected) {
            $client.EndConnect($iar)
            return $false
        }
        return $true
    } catch {
        return $true
    } finally {
        $client.Close()
    }
}

function Find-SystemPython {
    $pyLauncher = Get-Command "py" -ErrorAction SilentlyContinue
    if ($pyLauncher) {
        foreach ($verFlag in @("-3.12", "-3.11", "-3")) {
            try {
                $null = & $pyLauncher.Source $verFlag -c "import sys" 2>$null
                if ($LASTEXITCODE -eq 0) {
                    return @{ Exe = $pyLauncher.Source; PrefixArgs = @($verFlag); FromVenv = $false }
                }
            } catch {}
        }
    }
    $pythonCmd = Get-Command "python" -ErrorAction SilentlyContinue
    if ($pythonCmd) {
        return @{ Exe = $pythonCmd.Source; PrefixArgs = @(); FromVenv = $false }
    }
    return $null
}

function Test-PythonInterpreter {
    param([string]$Exe, [string[]]$PrefixArgs = @())
    try {
        $verOut = & $Exe @($PrefixArgs + @("-c", "import sys, sqlite3, json; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}')")) 2>&1
        if ($LASTEXITCODE -ne 0) {
            return @{ Ok = $false; Version = ""; Reason = ($verOut | Out-String).Trim() }
        }
        $verText = ($verOut | Select-Object -Last 1).ToString().Trim()
        $parts = $verText.Split(".")
        if ($parts.Length -lt 2) {
            return @{ Ok = $false; Version = $verText; Reason = "Unexpected Python version string: '$verText'" }
        }
        $major = [int]$parts[0]
        $minor = [int]$parts[1]
        if ($major -lt 3 -or ($major -eq 3 -and $minor -lt 10)) {
            return @{ Ok = $false; Version = $verText; Reason = "Python 3.10+ is required (found $verText)" }
        }
        return @{ Ok = $true; Version = $verText; Reason = "" }
    } catch {
        return @{ Ok = $false; Version = ""; Reason = $_.Exception.Message }
    }
}

function Invoke-Checked {
    param([string]$Exe, [string[]]$CommandArgs, [string]$WorkDir = $RepoRoot)
    Push-Location $WorkDir
    try {
        & $Exe @CommandArgs
        if ($LASTEXITCODE -ne 0) {
            throw "Command failed with exit code ${LASTEXITCODE}: $Exe $($CommandArgs -join ' ')"
        }
    } finally {
        Pop-Location
    }
}

function Get-FileSha256 {
    param([Parameter(Mandatory = $true)][string]$Path)
    $resolvedPath = (Resolve-Path -LiteralPath $Path).ProviderPath
    $sha256 = [System.Security.Cryptography.SHA256]::Create()
    $stream = [System.IO.File]::OpenRead($resolvedPath)
    try {
        $hashBytes = $sha256.ComputeHash($stream)
        return ([System.BitConverter]::ToString($hashBytes)).Replace("-", "").ToLowerInvariant()
    } finally {
        $stream.Dispose()
        $sha256.Dispose()
    }
}

function Wait-HttpOk {
    param([string]$Url, [int]$MaxSeconds = 45)
    $deadline = (Get-Date).AddSeconds($MaxSeconds)
    $lastErr = ""
    while ((Get-Date) -lt $deadline) {
        try {
            $resp = Invoke-WebRequest -UseBasicParsing -Uri $Url -TimeoutSec 3
            if ($resp.StatusCode -ge 200 -and $resp.StatusCode -lt 300) {
                return $resp
            }
        } catch {
            $lastErr = $_.Exception.Message
        }
        Start-Sleep -Milliseconds 350
    }
    throw "Health check timed out after ${MaxSeconds}s for ${Url}: ${lastErr}"
}

function Stop-ProcessTree {
    param(
        [System.Diagnostics.Process]$Proc,
        [int]$WaitMs = 3000
    )
    if ($null -eq $Proc) { return }
    try {
        if ($Proc.HasExited) { return }
        # Terminate only the owned child PID directly first (avoids unbounded
        # WMI/RPC hangs observed with `taskkill.exe /T` in restricted environments).
        try { Stop-Process -Id $Proc.Id -Force -ErrorAction SilentlyContinue } catch {}
        try {
            if (-not $Proc.HasExited) { $Proc.Kill() }
        } catch {}
        try {
            if ($Proc.WaitForExit($WaitMs)) { return }
        } catch {}
        # Bounded taskkill fallback strictly for the owned PID if still alive.
        if (-not $Proc.HasExited) {
            $tk = $null
            try {
                $tk = Start-Process -FilePath "taskkill.exe" -ArgumentList @("/PID", "$($Proc.Id)", "/T", "/F") `
                    -PassThru -WindowStyle Hidden -ErrorAction SilentlyContinue
                if ($null -ne $tk) {
                    if (-not $tk.WaitForExit($WaitMs)) {
                        try { Stop-Process -Id $tk.Id -Force -ErrorAction SilentlyContinue } catch {}
                    }
                }
            } catch {
                if ($null -ne $tk) {
                    try { Stop-Process -Id $tk.Id -Force -ErrorAction SilentlyContinue } catch {}
                }
            }
            try { [void]$Proc.WaitForExit(1000) } catch {}
        }
    } catch {
        # Best-effort bounded cleanup for owned child only
    }
}

Write-Host "=== AssetLoom Windows Bootstrap & Launch ==="
Write-Host "RepoRoot     : $RepoRoot"
Write-Host "BindHost     : $BindHost (loopback default)"
Write-Host "Ports        : Worker=$WorkerPort, Backend=$BackendPort, Frontend=$FrontendPort"
Write-Host "DataDir      : $DataDir (reused across reruns)"
Write-Host "VenvDir      : $VenvDir"

# 1. Prerequisites check & reused venv validation (before any install or launch)
$venvPython = Join-Path $VenvDir "Scripts\python.exe"
$reusingVenv = Test-Path $VenvDir
$sysPy = $null
$pyVerOut = ""

if ($reusingVenv) {
    if (-not (Test-Path $venvPython)) {
        Write-Error "[ASSETLOOM_REUSED_VENV_INVALID] Reused virtual environment at '$VenvDir' is invalid: missing '$venvPython'. No data in '$DataDir' was deleted. Remove or repair '$VenvDir' manually, or pass a fresh -VenvDir, then retry."
        exit 1
    }
    $venvCheck = Test-PythonInterpreter -Exe $venvPython
    if (-not $venvCheck.Ok) {
        Write-Error "[ASSETLOOM_REUSED_VENV_INVALID] Reused virtual environment Python at '$venvPython' failed validation ($($venvCheck.Reason)). No data in '$DataDir' was deleted. Remove or recreate '$VenvDir' manually, or pass a fresh -VenvDir, then retry."
        exit 1
    }
    $pyVerOut = $venvCheck.Version
    Write-Host "Python (venv): $pyVerOut (validated reused venv)"
} else {
    $sysPy = Find-SystemPython
    if ($null -eq $sysPy) {
        Write-Error "Python 3.10+ not found in PATH. No data in '$DataDir' was deleted. Install Python 3.12+ and retry."
        exit 1
    }
    $sysCheck = Test-PythonInterpreter -Exe $sysPy.Exe -PrefixArgs $sysPy.PrefixArgs
    if (-not $sysCheck.Ok) {
        Write-Error "System Python failed validation ($($sysCheck.Reason)). No data in '$DataDir' was deleted."
        exit 1
    }
    $pyVerOut = $sysCheck.Version
    Write-Host "Python       : $pyVerOut"
}

$npmCmd = $null
if (-not $SkipFrontend) {
    $nodeCmd = Get-Command "node" -ErrorAction SilentlyContinue
    $npmCmdObj = Get-Command "npm.cmd" -ErrorAction SilentlyContinue
    if (-not $npmCmdObj) { $npmCmdObj = Get-Command "npm" -ErrorAction SilentlyContinue }
    if (-not $nodeCmd -or -not $npmCmdObj) {
        Write-Error "Node.js 18+ and npm are required for Frontend Studio (or pass -SkipFrontend)."
        exit 1
    }
    $nodeVer = (& $nodeCmd.Source -v).Trim()
    $npmCmd = $npmCmdObj.Source
    Write-Host "Node.js      : $nodeVer"
}

# 2. Verify ports are free (fail-closed, no silent fallback)
$portsToCheck = @(
    @{ Name = "GPU Worker"; Port = $WorkerPort },
    @{ Name = "Backend FastAPI"; Port = $BackendPort }
)
if (-not $SkipFrontend) {
    $portsToCheck += @{ Name = "Frontend Vite"; Port = $FrontendPort }
}
foreach ($item in $portsToCheck) {
    if (-not (Test-PortFree -HostName $BindHost -Port $item.Port)) {
        Write-Error "Port $($item.Port) ($($item.Name)) on $BindHost is already in use. Stop existing process or pass custom ports."
        exit 1
    }
}

# 3. Safe idempotent bootstrap (venv + pip + frontend npm)
if (-not $reusingVenv) {
    Write-Host "[Bootstrap] Creating virtual environment at $VenvDir ..."
    Invoke-Checked -Exe $sysPy.Exe -CommandArgs ($sysPy.PrefixArgs + @("-m", "venv", $VenvDir))
    $createdCheck = Test-PythonInterpreter -Exe $venvPython
    if (-not $createdCheck.Ok) {
        Write-Error "Created virtual environment Python at '$venvPython' failed validation ($($createdCheck.Reason)). No data in '$DataDir' was deleted."
        exit 1
    }
}

$reqFile = Join-Path $RepoRoot "requirements.txt"
$reqStampFile = Join-Path $VenvDir ".assetloom-req.sha256"
$reqHash = Get-FileSha256 -Path $reqFile
$needPip = $true
if (-not $SkipInstall -and (Test-Path $reqStampFile)) {
    if ((Get-Content -Raw $reqStampFile).Trim() -eq $reqHash) {
        $needPip = $false
    }
}
if ($SkipInstall) {
    $needPip = $false
}
if ($needPip) {
    try {
        $pipCheck = & $venvPython -m pip --version 2>&1
        if ($LASTEXITCODE -ne 0) {
            throw ($pipCheck | Out-String).Trim()
        }
    } catch {
        Write-Error "[ASSETLOOM_REUSED_VENV_INVALID] Reused virtual environment at '$VenvDir' does not have a working pip ($($_.Exception.Message)). No data in '$DataDir' was deleted. Repair or recreate '$VenvDir' manually, then retry."
        exit 1
    }
    Write-Host "[Bootstrap] Installing Python backend dependencies from requirements.txt ..."
    Invoke-Checked -Exe $venvPython -CommandArgs @("-m", "pip", "install", "-r", $reqFile)
    Set-Content -Path $reqStampFile -Value $reqHash -NoNewline
} else {
    Write-Host "[Bootstrap] Reusing existing Python environment (requirements.txt unchanged)."
}

$frontendDir = Join-Path $RepoRoot "frontend"
if (-not $SkipFrontend) {
    $lockFile = Join-Path $frontendDir "package-lock.json"
    $nodeModulesDir = Join-Path $frontendDir "node_modules"
    $npmStampFile = Join-Path $nodeModulesDir ".assetloom-lock.sha256"
    $lockHash = Get-FileSha256 -Path $lockFile
    $needNpm = -not (Test-Path $nodeModulesDir)
    if (-not $needNpm -and -not $SkipInstall) {
        if (-not (Test-Path $npmStampFile) -or ((Get-Content -Raw $npmStampFile).Trim() -ne $lockHash)) {
            $needNpm = $true
        }
    }
    if ($SkipInstall) {
        $needNpm = $false
    }
    if ($needNpm) {
        Write-Host "[Bootstrap] Installing Frontend dependencies (npm ci) ..."
        Invoke-Checked -Exe $npmCmd -CommandArgs @("ci") -WorkDir $frontendDir
        Set-Content -Path $npmStampFile -Value $lockHash -NoNewline
    } else {
        Write-Host "[Bootstrap] Reusing existing frontend/node_modules."
    }
}

# 4. Ensure DataDir exists without touching existing data
$dataExisted = Test-Path (Join-Path $DataDir "assetloom.sqlite3")
New-Item -ItemType Directory -Force -Path $DataDir | Out-Null
$DataDir = (Resolve-Path $DataDir).Path
Write-Host "[Storage] DataDir ready ($DataDir; existing DB reused: $dataExisted)."

# 5. Enforce UTF-8 and offline / zero automatic model download policy
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:HF_HUB_DISABLE_TELEMETRY = "1"
$env:HF_HUB_DISABLE_IMPLICIT_TOKEN = "1"
$env:ASSETLOOM_DATA_DIR = $DataDir
$env:ASSETLOOM_GPU_WORKER_URL = "http://${BindHost}:${WorkerPort}"
$env:ASSETLOOM_BACKEND_URL = "http://${BindHost}:${BackendPort}"

# Preserve ComfyUI as default if explicitly passed or already running locally
$resolvedComfy = $ComfyUIUrl
if ([string]::IsNullOrWhiteSpace($resolvedComfy)) {
    $resolvedComfy = $env:ASSETLOOM_COMFYUI_URL
}
if ([string]::IsNullOrWhiteSpace($resolvedComfy)) {
    try {
        $cResp = Invoke-WebRequest -UseBasicParsing -Uri "http://127.0.0.1:8188/system_stats" -TimeoutSec 1
        if ($cResp.StatusCode -eq 200) {
            $resolvedComfy = "http://127.0.0.1:8188"
            Write-Host "[Worker] Detected local ComfyUI at $resolvedComfy (using installed checkpoints only, no downloads)."
        }
    } catch {
        # No local ComfyUI running; worker starts cleanly in Diffusers mode without downloading anything
    }
}

$logDir = Join-Path $DataDir "logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

$workerProc = $null
$backendProc = $null
$frontendProc = $null

try {
    # Launch GPU Worker
    $workerArgs = @("workers\gpu_worker.py", "--host", $BindHost, "--port", "$WorkerPort")
    if ($AllowRemote) { $workerArgs += "--allow-remote" }
    if (-not [string]::IsNullOrWhiteSpace($resolvedComfy)) {
        $workerArgs += @("--comfyui-url", $resolvedComfy)
    }
    $workerProc = Start-Process -FilePath $venvPython -ArgumentList $workerArgs -WorkingDirectory $RepoRoot `
        -RedirectStandardOutput (Join-Path $logDir "worker.out.log") `
        -RedirectStandardError (Join-Path $logDir "worker.err.log") `
        -PassThru -WindowStyle Hidden

    # Launch Backend FastAPI
    $backendArgs = @(
        "-m", "backend.app",
        "--host", $BindHost,
        "--port", "$BackendPort",
        "--data-dir", $DataDir,
        "--gpu-worker-url", "http://${BindHost}:${WorkerPort}"
    )
    $backendProc = Start-Process -FilePath $venvPython -ArgumentList $backendArgs -WorkingDirectory $RepoRoot `
        -RedirectStandardOutput (Join-Path $logDir "backend.out.log") `
        -RedirectStandardError (Join-Path $logDir "backend.err.log") `
        -PassThru -WindowStyle Hidden

    # Launch Frontend Vite dev server
    if (-not $SkipFrontend) {
        $viteArgs = @("run", "dev", "--", "--host", $BindHost, "--port", "$FrontendPort", "--strictPort")
        $frontendProc = Start-Process -FilePath $npmCmd -ArgumentList $viteArgs -WorkingDirectory $frontendDir `
            -RedirectStandardOutput (Join-Path $logDir "frontend.out.log") `
            -RedirectStandardError (Join-Path $logDir "frontend.err.log") `
            -PassThru -WindowStyle Hidden
    }

    # 6. Health smoke checks
    $workerHealthResp = Wait-HttpOk -Url "http://${BindHost}:${WorkerPort}/health" -MaxSeconds $TimeoutSec
    $workerHealth = $workerHealthResp.Content | ConvertFrom-Json
    if ($workerHealth.status -ne "ok") {
        throw "GPU Worker /health returned unexpected status: $($workerHealth.status)"
    }

    $backendHealthResp = Wait-HttpOk -Url "http://${BindHost}:${BackendPort}/api/health" -MaxSeconds $TimeoutSec
    $backendHealth = $backendHealthResp.Content | ConvertFrom-Json
    if ($backendHealth.status -ne "ok" -or -not $backendHealth.gpu_worker.reachable) {
        throw "Backend /api/health failed or cannot reach GPU Worker."
    }

    $frontendOk = $false
    $proxyOk = $false
    if (-not $SkipFrontend) {
        $feResp = Wait-HttpOk -Url "http://${BindHost}:${FrontendPort}/" -MaxSeconds $TimeoutSec
        $frontendOk = ($feResp.StatusCode -eq 200 -and $feResp.Content -match "AssetLoom")
        if (-not $frontendOk) {
            throw "Frontend index did not return expected AssetLoom HTML."
        }
        $proxyResp = Wait-HttpOk -Url "http://${BindHost}:${FrontendPort}/api/health" -MaxSeconds $TimeoutSec
        $proxyJson = $proxyResp.Content | ConvertFrom-Json
        $proxyOk = ($proxyJson.status -eq "ok" -and $proxyJson.gpu_worker.reachable)
        if (-not $proxyOk) {
            throw "Frontend /api/health proxy check failed."
        }
    }

    $summary = [ordered]@{
        schema                = "assetloom-win-smoke-v1"
        bind_host             = $BindHost
        worker_url            = "http://${BindHost}:${WorkerPort}"
        backend_url           = "http://${BindHost}:${BackendPort}"
        frontend_url          = if ($SkipFrontend) { $null } else { "http://${BindHost}:${FrontendPort}" }
        data_dir              = $DataDir
        reused_existing_db    = $dataExisted
        db_path               = $backendHealth.db_path
        worker_status         = $workerHealth.status
        worker_backend        = $workerHealth.hardware.backend
        backend_status        = $backendHealth.status
        backend_sees_worker   = [bool]$backendHealth.gpu_worker.reachable
        frontend_ok           = $frontendOk
        frontend_api_proxy_ok = $proxyOk
        no_auto_download_env  = ($env:HF_HUB_OFFLINE -eq "1")
    }
    Write-Host ($summary | ConvertTo-Json -Depth 5)

    if ($SmokeOnly) {
        Write-Host "[SmokeOnly] All health checks passed. Stopping spawned processes cleanly."
        exit 0
    }

    $uiUrl = if ($SkipFrontend) { "http://${BindHost}:${BackendPort}/api/health" } else { "http://${BindHost}:${FrontendPort}/" }
    Write-Host ""
    Write-Host "AssetLoom Studio is running at $uiUrl"
    Write-Host "Press Ctrl+C to stop all AssetLoom services."
    if (-not $NoBrowser -and -not $SkipFrontend) {
        Start-Process $uiUrl | Out-Null
    }
    while ($true) {
        Start-Sleep -Seconds 2
        if ($workerProc.HasExited -or $backendProc.HasExited -or ($frontendProc -and $frontendProc.HasExited)) {
            throw "One of the AssetLoom services exited unexpectedly. Check logs in $logDir."
        }
    }
} finally {
    if ($SmokeOnly -or ($null -ne $Error -and $Error.Count -gt 0)) {
        Stop-ProcessTree -Proc $frontendProc
        Stop-ProcessTree -Proc $backendProc
        Stop-ProcessTree -Proc $workerProc
    } else {
        Stop-ProcessTree -Proc $frontendProc
        Stop-ProcessTree -Proc $backendProc
        Stop-ProcessTree -Proc $workerProc
    }
}
