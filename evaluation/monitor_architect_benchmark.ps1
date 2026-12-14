[CmdletBinding()]
param([string]$RunId)

$root = Join-Path $PSScriptRoot 'architect_baseline'
if (-not $RunId) {
    $receipt = Get-ChildItem -LiteralPath $root -Filter 'architect_baseline_*.launch.json' -File -ErrorAction Stop |
        Sort-Object LastWriteTime -Descending | Select-Object -First 1
} else {
    $receipt = Get-Item -LiteralPath (Join-Path $root "architect_baseline_$RunId.launch.json")
}
$launch = Get-Content -LiteralPath $receipt.FullName -Raw | ConvertFrom-Json
$status = if (Test-Path -LiteralPath $launch.status) { Get-Content -LiteralPath $launch.status -Raw | ConvertFrom-Json } else { $null }
$process = Get-Process -Id $launch.pid -ErrorAction SilentlyContinue
$rows = if (Test-Path -LiteralPath $launch.results) { @(Get-Content -LiteralPath $launch.results).Count } else { 0 }
[ordered]@{
    run_id = $launch.run_id
    pid = $launch.pid
    process_alive = [bool]$process
    stage = if ($status) { $status.stage } else { 'process_starting' }
    completed_tasks = if ($status) { $status.completed_tasks } else { $rows }
    total_tasks = if ($status) { $status.total_tasks } else { 50 }
    successful_tasks = if ($status) { $status.successful_tasks } else { $null }
    failed_tasks = if ($status) { $status.failed_tasks } else { $null }
    current_task_id = if ($status) { $status.current_task_id } else { $null }
    stdout_log = $launch.stdout_log
    stderr_log = $launch.stderr_log
    results = $launch.results
    metadata = $launch.metadata
} | ConvertTo-Json

