[CmdletBinding()]
param([ValidateRange(1,16384)][int]$MaxTokens = 4096, [switch]$UsePersonalMemory)

$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'common.ps1')

$client = New-LoopbackClient 600
$history = [Collections.Generic.List[object]]::new()
$draft = [Collections.Generic.List[string]]::new()
try {
    try { $health = Invoke-LocalJson $client "$chatApi/health" }
    catch { throw 'Cannot reach the local Qwen4 server. Start it with chatbot\start.ps1.' }
    if (-not $health.loaded -or $health.service -cne 'basalt' -or $health.model -cne $chatModel) {
        throw 'Expected a loaded local Basalt Qwen4 model. Wait for the startup script to report ready.'
    }
    Write-Host "Claire - Qwen4 terminal chat ($($health.max_context) tokens). Enter adds a line. /send submits."
    Write-Host '/paste adds clipboard text. /file <path> adds a text file. /clear resets the chat. /exit leaves.'
    while ($true) {
        $line = Read-Host $(if ($draft.Count) { '...' } else { 'You' })
        if ($null -eq $line -or $line.Trim() -in @('/exit','/quit')) { break }
        $command = $line.Trim()
        if ($command -in @('/clear','/new')) {
            $history.Clear()
            $draft.Clear()
            Write-Host 'Conversation and draft cleared.'
            continue
        }
        if ($command -eq '/paste' -or $command -match '^/file(?:\s|$)') {
            try {
                if ($command -eq '/paste') {
                    $imported = Get-Clipboard -Format Text -Raw -ErrorAction Stop
                } else {
                    $filePath = ($command -replace '^/file\s*','').Trim()
                    if ($filePath -match '^"(.*)"$' -or $filePath -match "^'(.*)'$") {
                        $filePath = $Matches[1]
                    }
                    if (-not $filePath) { throw 'Enter /file followed by the path to a Markdown or TXT file.' }
                    $file = Get-Item -LiteralPath $filePath -ErrorAction Stop
                    if ($file -isnot [IO.FileInfo] -or $file.Extension -notin @('.md','.markdown','.txt')) {
                        throw 'Choose a Markdown (.md or .markdown) or TXT file.'
                    }
                    $imported = Get-Content -LiteralPath $file.FullName -Raw -Encoding UTF8 -ErrorAction Stop
                }
                if ([string]::IsNullOrWhiteSpace($imported)) { throw 'The source contains no text.' }
                $draft.Add($imported)
                Write-Host "Added $($imported.Length) characters to the draft. Type /send when ready."
            } catch { Write-Warning $_.Exception.Message }
            continue
        }
        if ($command -ne '/send') {
            $draft.Add($line)
            continue
        }
        $inputText = $draft -join [Environment]::NewLine
        if ([string]::IsNullOrWhiteSpace($inputText)) {
            Write-Warning 'Add some text before sending.'
            continue
        }

        $turn = @{ role = 'user'; content = $inputText }
        $memoryMessages = @()
        if ($UsePersonalMemory) {
            try {
                $contextJson = & node (Join-Path $PSScriptRoot 'memory-cli.mjs') context
                if ($LASTEXITCODE -ne 0) { throw 'Memory helper failed.' }
                $context = ConvertFrom-Json -InputObject $contextJson
                if ($context -is [string] -and $context.Length -gt 0 -and $context.Length -le 512) {
                    $memoryMessages = @(@{ role = 'system'; content = $context })
                }
            } catch { Write-Warning 'Local preferences unavailable; sending without them.' }
        }

        $body = @{
            model = $chatModel
            messages = $memoryMessages + $history.ToArray() + @($turn)
            max_tokens = $MaxTokens
            stream = $true
        } | ConvertTo-Json -Depth 12 -Compress
        $request = [Net.Http.HttpRequestMessage]::new([Net.Http.HttpMethod]::Post, "$chatApi/v1/chat/completions")
        $request.Content = [Net.Http.StringContent]::new($body, [Text.Encoding]::UTF8, 'application/json')
        $response = $reader = $null
        $answer = [Text.StringBuilder]::new()
        $complete = $printed = $false
        $finish = $null
        try {
            $response = $client.SendAsync($request, [Net.Http.HttpCompletionOption]::ResponseHeadersRead).GetAwaiter().GetResult()
            if (-not $response.IsSuccessStatusCode) {
                $detail = $response.Content.ReadAsStringAsync().GetAwaiter().GetResult()
                try { $detail = ($detail | ConvertFrom-Json).error.message } catch {}
                throw "HTTP $([int]$response.StatusCode) $detail"
            }
            $stream = $response.Content.ReadAsStreamAsync().GetAwaiter().GetResult()
            $reader = [IO.StreamReader]::new($stream, [Text.Encoding]::UTF8)
            while ($true) {
                $read = $reader.ReadLineAsync()
                if (-not $read.Wait(600000)) { throw 'The response stream timed out.' }
                $line = $read.GetAwaiter().GetResult()
                if ($null -eq $line) { break }
                if (-not $line.StartsWith('data:')) { continue }
                $data = $line.Substring(5).Trim()
                if ($data -ceq '[DONE]') { $complete = $true; break }
                $chunk = ConvertFrom-Json -InputObject $data
                if ($chunk.error) { throw $chunk.error.message }
                if (-not $chunk.choices) { continue }
                $choice = $chunk.choices[0]
                if ($choice.finish_reason) { $finish = $choice.finish_reason }
                if ($choice.delta.content) {
                    if (-not $printed) {
                        Write-Host 'Qwen4: ' -NoNewline
                        $printed = $true
                    }
                    Write-Host $choice.delta.content -NoNewline
                    $null = $answer.Append($choice.delta.content)
                }
            }
            if ($printed) { Write-Host; $printed = $false }
            if (-not $complete -or $finish -notin @('stop','length')) { throw 'Basalt did not complete the reply.' }
            if ($answer.Length -eq 0) { throw 'The reply ended before any visible text. Try a larger -MaxTokens value.' }
            $history.Add($turn)
            $history.Add(@{ role = 'assistant'; content = $answer.ToString() })
            $draft.Clear()
            if ($finish -eq 'length') { Write-Warning 'The reply reached the token limit.' }
        } catch {
            if ($printed) { Write-Host }
            Write-Warning "$($_.Exception.Message) Draft kept. Use /send to retry or /clear to reset."
        } finally {
            if ($reader) { $reader.Dispose() }
            if ($response) { $response.Dispose() }
            $request.Dispose()
        }
    }
} finally { $client.Dispose() }
