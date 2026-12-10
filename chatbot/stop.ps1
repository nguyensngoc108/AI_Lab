[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'common.ps1')

try { $signal = [Threading.EventWaitHandle]::OpenExisting($chatStopEvent) }
catch [Threading.WaitHandleCannotBeOpenedException] {
    if (Get-ChatListeners 18098) {
        throw 'No owned chatbot supervisor was found. Port 18098 is occupied and was left alone.'
    }
    Write-Host 'The Qwen4 chatbot is already stopped.'
    return
}
try {
    $null = $signal.Set()
    Write-Host 'Shutdown requested. Waiting for the chatbot to stop.'
} finally { $signal.Dispose() }

try { $mutex = [Threading.Mutex]::OpenExisting($chatMutex) }
catch [Threading.WaitHandleCannotBeOpenedException] { $mutex = $null }
if ($mutex) {
    $stopped = $false
    try {
        try { $stopped = $mutex.WaitOne(60000) } catch [Threading.AbandonedMutexException] { $stopped = $true }
        if (-not $stopped) { throw 'Shutdown is still pending. Check the startup console and session logs.' }
    } finally {
        if ($stopped) { $mutex.ReleaseMutex() }
        $mutex.Dispose()
    }
}
if (Get-ChatListeners 18098) { throw 'Port 18098 still has a listener. Inspect the startup console before restarting.' }
Write-Host 'The Qwen4 chatbot is stopped.'
