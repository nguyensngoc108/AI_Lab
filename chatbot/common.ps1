$chatModel = 'qwen4-35b-a3b-nvfp4'
$chatApi = 'http://127.0.0.1:18098'
$chatWeb = 'http://127.0.0.1:18099'
$chatMutex = 'Local\AI-Lab-Qwen4-Chat'
$chatStopEvent = 'Local\AI-Lab-Qwen4-Chat-Stop'
$ramFloorMiB = 4096
$trimBelowMiB = 6144

function New-LoopbackClient([int]$TimeoutSeconds) {
    Add-Type -AssemblyName System.Net.Http
    $handler = [Net.Http.HttpClientHandler]::new()
    $handler.UseProxy = $false
    $handler.AllowAutoRedirect = $false
    $client = [Net.Http.HttpClient]::new($handler)
    $client.Timeout = [TimeSpan]::FromSeconds($TimeoutSeconds)
    $client
}

function Invoke-LocalJson($Client, [string]$Uri, [switch]$Post) {
    $message = $null
    if ($Post) {
        $message = [Net.Http.StringContent]::new('{}', [Text.Encoding]::UTF8, 'application/json')
        try { $response = $Client.PostAsync($Uri, $message).GetAwaiter().GetResult() }
        finally { $message.Dispose() }
    } else {
        $response = $Client.GetAsync($Uri).GetAwaiter().GetResult()
    }
    try {
        $null = $response.EnsureSuccessStatusCode()
        $response.Content.ReadAsStringAsync().GetAwaiter().GetResult() | ConvertFrom-Json
    } finally { $response.Dispose() }
}

function Get-ChatListeners([int]$Port) {
    [Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetActiveTcpListeners() |
        Where-Object Port -eq $Port
}

function Initialize-ChatNative {
    if ('AiLabChatNative' -as [type]) { return }
    Add-Type -Path (Join-Path $PSScriptRoot 'ChatNative.cs')
}

function Stop-OwnedProcess($Process) {
    if (-not $Process -or $Process.HasExited) { return }
    # The live Process object holds the original process handle.
    $null = $Process.Handle
    $taskkill = Join-Path ([Environment]::SystemDirectory) 'taskkill.exe'
    & $taskkill /PID $Process.Id /T /F | Out-Null
    if (-not $Process.WaitForExit(10000)) { throw "Could not stop owned process $($Process.Id)." }
}
