[CmdletBinding()]
param(
    [ValidateSet('32K','64K')][string]$Profile = '32K',
    [switch]$OpenWebUI,
    [string]$OpenWebUIExe,
    [switch]$CheckOnly,
    [switch]$GpuApproved
)

$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'common.ps1')
if (-not ($CheckOnly -or $GpuApproved)) {
    throw 'Starting Basalt loads the GPU model. Use -GpuApproved when ready, or -CheckOnly for preflight.'
}

function Start-ChatProcess($Exe, [string[]]$Arguments, $Directory, $Log, [hashtable]$Environment) {
    $previous = @{}
    $options = @{
        FilePath = $Exe
        ArgumentList = $Arguments
        WorkingDirectory = $Directory
        WindowStyle = 'Hidden'
        RedirectStandardOutput = "$Log.log"
        RedirectStandardError = "$Log.stderr.log"
        PassThru = $true
    }
    try {
        foreach ($name in $Environment.Keys) {
            $previous[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
            [Environment]::SetEnvironmentVariable($name, $Environment[$name], 'Process')
        }
        Start-Process @options
    } finally {
        foreach ($name in $previous.Keys) {
            [Environment]::SetEnvironmentVariable($name, $previous[$name], 'Process')
        }
    }
}

function Assert-LoopbackListener([int]$Port, $Owner) {
    $listeners = @(Get-ChatListeners $Port)
    if ($listeners.Count -ne 1 -or $listeners[0].Address.ToString() -cne '127.0.0.1') {
        throw "Expected exactly one loopback listener on port $Port."
    }
    $listenerPid = [AiLabChatNative]::LoopbackListenerPid($Port)
    if ($Owner.HasExited -or ($listenerPid -ne $Owner.Id -and
        $listenerPid -notin [AiLabChatNative]::Descendants($Owner.Id))) {
        throw "Port $Port is not owned by the chatbot process tree."
    }
}

function Write-MemoryEvent([string]$Event, [hashtable]$Fields) {
    $Fields.utc = [DateTime]::UtcNow.ToString('o')
    $Fields.event = $Event
    $Fields | ConvertTo-Json -Compress | Add-Content -LiteralPath $memoryLog -Encoding UTF8
}

function Test-BasaltIdle {
    Assert-LoopbackListener 18098 $server
    $status = Invoke-LocalJson $client "$chatApi/status"
    $status.busy -is [bool] -and -not $status.busy -and $status.queued -eq 0
}

function Invoke-ChatTrim {
    if ($server.HasExited -or -not (Test-BasaltIdle)) { return }
    $health = Invoke-LocalJson $client "$chatApi/health"
    if (-not $health.loaded -or $health.model -cne $chatModel) { return }
    $engines = @()
    try {
        foreach ($enginePid in [AiLabChatNative]::Descendants($server.Id)) {
            $process = Get-Process -Id $enginePid -ErrorAction SilentlyContinue
            if (-not $process) { continue }
            if ($process.ProcessName -eq 'basalt' -and $process.Path -eq $basaltExe -and
                $process.StartTime -ge $server.StartTime) { $engines += $process }
            else { $process.Dispose() }
        }
        if ($engines.Count -ne 1) { throw 'Could not uniquely identify the owned Basalt engine.' }
        $engine = $engines[0]
        $handle = $engine.Handle
        $engine.Refresh()
        $available = [AiLabChatNative]::AvailableMiB()
        if ($available -ge $trimBelowMiB -or $server.HasExited -or $engine.HasExited -or
            -not (Test-BasaltIdle)) { return }
        $before = $engine.WorkingSet64
        $privateBefore = $engine.PrivateMemorySize64
        [AiLabChatNative]::TrimWorkingSet($handle)
        $engine.Refresh()
        $after = [AiLabChatNative]::AvailableMiB()
        Write-MemoryEvent 'idle-trim' @{
            engine_pid = $engine.Id
            available_before_mib = $available
            available_after_mib = $after
            working_set_before_mib = [int]($before / 1MB)
            working_set_after_mib = [int]($engine.WorkingSet64 / 1MB)
            private_before_mib = [int]($privateBefore / 1MB)
            private_after_mib = [int]($engine.PrivateMemorySize64 / 1MB)
        }
        Write-Host "Idle engine trim complete. Available RAM $available -> $after MiB."
    } finally {
        foreach ($engine in $engines) { $engine.Dispose() }
    }
}

function Stop-ChatServer {
    if (-not $server -or $server.HasExited) { return }
    if ($ready) {
        $drain = [Diagnostics.Stopwatch]::StartNew()
        $unloadClient = New-LoopbackClient 12
        $result = $null
        try {
            do {
                try {
                    Assert-LoopbackListener 18098 $server
                    $result = Invoke-LocalJson $unloadClient "$chatApi/unload" -Post
                    if ($result.status -in @('unloaded','not loaded','unsupported')) { break }
                } catch { $result = $null }
                Start-Sleep -Seconds 1
            } while (-not $server.HasExited -and $drain.Elapsed.TotalSeconds -lt 30)
        } finally { $unloadClient.Dispose() }
        if ($result.status -eq 'unsupported') {
            Write-Host 'This engine does not expose unload. Ending the owned chatbot process tree.'
        } elseif ($result.status -notin @('unloaded','not loaded')) {
            Write-Warning 'The engine did not drain in time. Ending the owned chatbot process tree.'
        }
    }
    Stop-OwnedProcess $server
}

$root = Split-Path -Parent $PSScriptRoot
$basaltDir = Join-Path $root 'environments\basalt-v0.7.2\basalt-v0.7.2-windows-x64'
$basaltExe = (Resolve-Path -LiteralPath (Join-Path $basaltDir 'bin\basalt.exe')).Path
$basaltPython = (Resolve-Path -LiteralPath (Join-Path $basaltDir '.venv\Scripts\python.exe')).Path
$cudaDir = (Resolve-Path -LiteralPath (Join-Path $root 'environments\gemma-finetune\Lib\site-packages\torch\lib')).Path
$configPath = Join-Path $PSScriptRoot 'basalt.json'
$config = Get-Content -LiteralPath $configPath -Raw | ConvertFrom-Json
$expectedPack = '09bc931b1a7b8e2544fcc2b9d8c567f72e778fd4b4cbad0d7c21f7a74e3d07c0'
$pack = Get-Item -LiteralPath (Join-Path $PSScriptRoot $config.models[0].model)
$context = if ($Profile -eq '64K') { 65536 } else { 32768 }
foreach ($dll in 'cublas64_13.dll','cublasLt64_13.dll') {
    if (-not (Test-Path -LiteralPath (Join-Path $cudaDir $dll) -PathType Leaf)) { throw "Missing validated CUDA DLL $dll." }
}
Initialize-ChatNative
if ($OpenWebUI -or $OpenWebUIExe) {
    if ($OpenWebUIExe) {
        $OpenWebUIExe = (Resolve-Path -LiteralPath $OpenWebUIExe).Path
    } else {
        $OpenWebUIExe = (Get-Command open-webui.exe -CommandType Application -ErrorAction SilentlyContinue |
            Select-Object -First 1).Source
    }
    if (-not $OpenWebUIExe) {
        Write-Warning 'Open WebUI is missing. Run chatbot\chat.ps1 to chat in PowerShell.'
    }
}

$mutex = [Threading.Mutex]::new($false, $chatMutex)
$ownsMutex = $false
$stopSignal = $client = $server = $web = $null
$ready = $false
try {
    try { $ownsMutex = $mutex.WaitOne(0) } catch [Threading.AbandonedMutexException] { $ownsMutex = $true }
    if (-not $ownsMutex) { throw 'A Qwen4 chatbot supervisor is already running.' }
    $stopSignal = [Threading.EventWaitHandle]::new($false, [Threading.EventResetMode]::ManualReset, $chatStopEvent)
    if (Get-Process -Name basalt,ollama,strata,strata-engine -ErrorAction SilentlyContinue) {
        throw 'Stop the active inference runtime before starting Qwen4.'
    }
    if (Get-ChatListeners 18098) { throw 'Basalt port 18098 is occupied.' }
    if ($OpenWebUIExe -and (Get-ChatListeners 18099)) {
        Write-Warning 'Open WebUI port 18099 is occupied. Run chatbot\chat.ps1 to chat in PowerShell.'
        $OpenWebUIExe = $null
    }
    Write-Host 'Verifying the pinned Qwen4 pack. This reads 34.4 GB from disk and can take a while.'
    if ($pack.Length -ne 34384266513 -or (Get-FileHash -LiteralPath $pack.FullName).Hash -ne $expectedPack) {
        throw 'The local pack does not match the validated size and SHA-256.'
    }
    if ($stopSignal.WaitOne(0)) { return }
    $available = [AiLabChatNative]::AvailableMiB()
    Write-Host "Preflight: $Profile, FP16 KV, pinned pack verified, $available MiB available RAM."
    if ($available -lt $trimBelowMiB) {
        throw "Close memory-heavy applications to free at least $trimBelowMiB MiB before launch."
    }
    if ($CheckOnly) { return }

    $runDir = Join-Path $PSScriptRoot ('runtime\' + [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfffZ'))
    $null = New-Item -ItemType Directory -Path $runDir
    $memoryLog = Join-Path $runDir 'memory.jsonl'
    $sessionConfigPath = Join-Path $runDir 'basalt.json'
    $config.models[0].model = $pack.FullName
    $config.engine.'max-context' = $context
    [IO.File]::WriteAllText($sessionConfigPath, ($config | ConvertTo-Json -Depth 8))
    Write-MemoryEvent 'startup' @{ profile = $Profile; context = $context; available_mib = $available; pack_sha256 = $expectedPack }
    $client = New-LoopbackClient 3
    $arguments = @('serve','--python',('"{0}"' -f $basaltPython),'--config',('"{0}"' -f $sessionConfigPath),
        '--host','127.0.0.1','--port','18098')
    $server = Start-ChatProcess $basaltExe $arguments $basaltDir (Join-Path $runDir 'basalt') @{
        Path = "$cudaDir;$env:Path"
    }
    $null = $server.Handle
    Write-Host "Loading Qwen4. Session logs are in $runDir"
    $loading = [Diagnostics.Stopwatch]::StartNew()
    do {
        if ($server.HasExited) { throw "Basalt exited during startup. See $runDir." }
        if ($stopSignal.WaitOne(1000)) { return }
        try { $health = Invoke-LocalJson $client "$chatApi/health" } catch { $health = $null }
        if ($health.loaded) { break }
    } while ($loading.Elapsed.TotalSeconds -lt 300)
    if (-not $health.loaded -or $health.service -cne 'basalt' -or $health.model -cne $chatModel -or
        $health.max_context -ne $context -or $health.images -ne $false) {
        throw "Expected text-only Qwen4 with $context context. See $runDir."
    }
    Assert-LoopbackListener 18098 $server
    if ($chatModel -cnotin (Invoke-LocalJson $client "$chatApi/v1/models").data.id) {
        throw 'Basalt model discovery did not return the Qwen4 alias.'
    }
    $ready = $true
    Write-Host "Qwen4 ready. Basalt status dashboard: $chatApi/  API: $chatApi/v1"
    Write-Host 'Leave this window open. Run chatbot\chat.ps1 to chat or chatbot\stop.ps1 to stop from a second PowerShell.'

    if ($OpenWebUIExe -and -not $stopSignal.WaitOne(0)) {
        $webData = Join-Path $PSScriptRoot 'runtime\open-webui-data'
        $null = New-Item -ItemType Directory -Path $webData -Force
        $webEnv = @{
            DATA_DIR = $webData
            WEBUI_URL = $chatWeb
            WEBUI_AUTH = 'true'
            ENABLE_PERSISTENT_CONFIG = 'false'
            ENABLE_OPENAI_API = 'true'
            OPENAI_API_BASE_URL = "$chatApi/v1"
            OPENAI_API_BASE_URLS = "$chatApi/v1"
            OPENAI_API_KEY = 'basalt-local'
            OPENAI_API_KEYS = 'basalt-local'
            OPENAI_API_CONFIGS = '{}'
            ENABLE_OLLAMA_API = 'false'
            OFFLINE_MODE = 'true'
            HF_HUB_OFFLINE = '1'
            RAG_EMBEDDING_ENGINE = 'openai'
            RAG_OPENAI_API_BASE_URL = "$chatApi/v1"
            ENABLE_TITLE_GENERATION = 'false'
            ENABLE_TAGS_GENERATION = 'false'
            ENABLE_FOLLOW_UP_GENERATION = 'false'
            ENABLE_WEB_SEARCH = 'false'
            NO_PROXY = '127.0.0.1,localhost'
        }
        try {
            $web = Start-ChatProcess $OpenWebUIExe @('serve','--host','127.0.0.1','--port','18099') $runDir (Join-Path $runDir 'open-webui') $webEnv
            $null = $web.Handle
        } catch { Write-Warning "Open WebUI could not start. $($_.Exception.Message)" }
    }

    $webReady = $false
    $pressure = $false
    $idleSamples = 0
    $lastSample = -30
    $lastTrim = -60
    $uptime = [Diagnostics.Stopwatch]::StartNew()
    while (-not $stopSignal.WaitOne(2000)) {
        if ($server.HasExited) { throw "Basalt exited unexpectedly. See $runDir." }
        if ($web -and $web.HasExited) {
            Write-Warning "Open WebUI exited. Use the terminal client. See $runDir."
            $web.Dispose()
            $web = $null
        } elseif ($web -and -not $webReady -and (Get-ChatListeners 18099)) {
            try {
                Assert-LoopbackListener 18099 $web
                Write-Host "Open WebUI listening at $chatWeb/. Sign in and select $chatModel."
                $webReady = $true
            } catch {
                Write-Warning $_.Exception.Message
                Stop-OwnedProcess $web
            }
        }
        $available = [AiLabChatNative]::AvailableMiB()
        $elapsed = $uptime.Elapsed.TotalSeconds
        if ($elapsed -ge $lastSample + 30) {
            Write-MemoryEvent 'sample' @{ available_mib = $available }
            $lastSample = $elapsed
        }
        if ($available -ge $trimBelowMiB) {
            if ($pressure) { Write-MemoryEvent 'recovered' @{ available_mib = $available } }
            $pressure = $false
            $idleSamples = 0
            continue
        }
        if (-not $pressure) {
            Write-MemoryEvent 'pressure' @{ available_mib = $available }
            Write-Warning "Available RAM below $trimBelowMiB MiB. Waiting for an idle slot to reclaim mapped pages."
            $pressure = $true
        }
        if ($elapsed -lt $lastTrim + 60) { continue }
        try {
            if (Test-BasaltIdle) { $idleSamples++ } else { $idleSamples = 0 }
            if ($idleSamples -ge 2 -and -not $stopSignal.WaitOne(0)) {
                $lastTrim = $elapsed
                $idleSamples = 0
                Invoke-ChatTrim
                if ([AiLabChatNative]::AvailableMiB() -lt $ramFloorMiB) {
                    Write-Warning "RAM remains below Basalt's $ramFloorMiB MiB guard. Close other applications before retrying."
                }
            }
        } catch {
            $idleSamples = 0
            $lastTrim = $elapsed
            Write-MemoryEvent 'trim-skipped' @{ available_mib = $available; reason = $_.Exception.Message }
            Write-Warning "Idle recovery skipped. $($_.Exception.Message)"
        }
    }
} finally {
    try { Stop-OwnedProcess $web }
    finally {
        try { Stop-ChatServer }
        finally {
            if ($web) { $web.Dispose() }
            if ($server) { $server.Dispose() }
            if ($client) { $client.Dispose() }
            if ($stopSignal) { $stopSignal.Dispose() }
            if ($ownsMutex) { $mutex.ReleaseMutex() }
            $mutex.Dispose()
        }
    }
}
