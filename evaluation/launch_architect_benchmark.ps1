[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root 'environments\gemma-finetune\Scripts\python.exe'
$runner = 'evaluation\run_architect_benchmark.py'
$dataset = Join-Path $root 'evaluation\architect_suite\architect_benchmark_v1.jsonl'
$outputDir = Join-Path $root 'evaluation\architect_baseline'
$expectedHash = 'af00b11a993afe1512209da402aec57e94fee77918087be78cb4e78fbb1e80fd'

if (-not (Test-Path -LiteralPath $python)) { throw "Project Python launcher not found: $python" }
$health = & $python -c "import sys; print(sys.version); print(sys.executable)" 2>&1
if ($LASTEXITCODE -ne 0) { throw "Project Python environment is not runnable: $($health -join ' ')" }
$actualHash = (Get-FileHash -LiteralPath $dataset -Algorithm SHA256).Hash.ToLowerInvariant()
if ($actualHash -ne $expectedHash) { throw "Architect dataset fingerprint mismatch: $actualHash" }
$freeGiB = ([System.IO.DriveInfo]::new([IO.Path]::GetPathRoot($outputDir))).AvailableFreeSpace / 1GB
if ($freeGiB -lt 30) { throw ('Insufficient free space: {0:N2} GiB' -f $freeGiB) }
$gpu = & nvidia-smi --query-gpu=name,memory.total,memory.free,utilization.gpu --format=csv,noheader,nounits 2>&1
if ($LASTEXITCODE -ne 0) { throw "GPU preflight failed: $($gpu -join ' ')" }
$compute = & nvidia-smi --query-compute-apps=process_name --format=csv,noheader,nounits 2>$null
if ($compute -match '(?i)python(?:w)?\.exe') { throw 'Another Python GPU compute process is active.' }

$runId = Get-Date -Format 'yyyyMMdd_HHmmss'
New-Item -ItemType Directory -Path $outputDir -Force | Out-Null
$stem = "architect_baseline_$runId"
$stdout = Join-Path $outputDir "$stem.stdout.log"
$stderr = Join-Path $outputDir "$stem.stderr.log"
$receipt = Join-Path $outputDir "$stem.launch.json"
$arguments = @($runner, '--run-id', $runId, '--expected-dataset-sha256', $expectedHash)
$process = Start-Process -FilePath $python -ArgumentList $arguments -WorkingDirectory $root -RedirectStandardOutput $stdout -RedirectStandardError $stderr -WindowStyle Hidden -PassThru
$record = [ordered]@{
    run_id = $runId
    pid = $process.Id
    command = "& '$python' $runner --run-id $runId --expected-dataset-sha256 $expectedHash"
    started_at = (Get-Date).ToString('o')
    dataset_sha256 = $actualHash
    free_storage_gib = [math]::Round($freeGiB, 2)
    gpu_preflight = ($gpu -join ' ')
    stdout_log = $stdout
    stderr_log = $stderr
    results = (Join-Path $outputDir "$stem.jsonl")
    metadata = (Join-Path $outputDir "${stem}_metadata.json")
    status = (Join-Path $outputDir "${stem}_status.json")
}
$record | ConvertTo-Json | Set-Content -LiteralPath $receipt -Encoding utf8
$record | ConvertTo-Json

