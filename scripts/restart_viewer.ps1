[CmdletBinding()]
param([ValidateRange(1, 65535)][int]$Port = 8766)

$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$projectPython = Join-Path $repo '.venv\Scripts\python.exe'
$viewer = Join-Path $repo 'web_ui\serve_ui.py'
if (-not (Test-Path -LiteralPath $projectPython -PathType Leaf)) {
    throw 'The project virtual environment is missing.'
}
$commit = (& git -C $repo rev-parse --short=7 HEAD).Trim()
if ($LASTEXITCODE -ne 0 -or $commit -notmatch '^[0-9a-f]{7,12}$') {
    throw 'Could not identify the checkout commit.'
}

$listeners = @(Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue)
if ($listeners.Count -gt 0) {
    $owners = @($listeners.OwningProcess | Sort-Object -Unique)
    if ($owners.Count -ne 1 -or @($listeners | Where-Object LocalAddress -ne '127.0.0.1').Count) {
        throw 'The port is in use by a different service.'
    }
    $existingViewer = Get-CimInstance Win32_Process -Filter "ProcessID = $($owners[0])"
    $escapedPython = [regex]::Escape($projectPython)
    $viewerArguments = '(?:"?(?:' + [regex]::Escape($viewer) + '|(?:\.[\\/])?web_ui[\\/]serve_ui\.py)"?)'
    $pattern = '^"?' + $escapedPython + '"?\s+(?:(?:-B|-u)\s+)*' + $viewerArguments +
               '(?:\s|$)'
    if ($existingViewer.CommandLine -notmatch $pattern) {
        throw 'The listener is not a viewer launched from this repository.'
    }
    Stop-Process -Id $existingViewer.ProcessId
    Wait-Process -Id $existingViewer.ProcessId -Timeout 10 -ErrorAction SilentlyContinue
}

$logs = Join-Path $repo 'work\viewer'
New-Item -ItemType Directory -Path $logs -Force | Out-Null
$arguments = '-B -u "' + $viewer + '" --port ' + $Port
$viewerProcess = Start-Process -FilePath $projectPython -ArgumentList $arguments -WorkingDirectory $repo `
    -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $logs 'viewer.out.log') `
    -RedirectStandardError (Join-Path $logs 'viewer.err.log')
$deadline = [DateTime]::UtcNow.AddSeconds(20)
$base = "http://127.0.0.1:$Port"
while ([DateTime]::UtcNow -lt $deadline) {
    if ($viewerProcess.HasExited) { throw 'Viewer stopped during startup. See work/viewer/viewer.err.log.' }
    $health = $null
    try {
        $health = Invoke-RestMethod -Uri "$base/api/health" -TimeoutSec 2
    } catch {
        Start-Sleep -Milliseconds 250
    }
    if ($health -and $health.commit -eq $commit) {
        Write-Output "$base is serving $($health.commit) (started $($health.started_at), Slack $($health.slack))."
        return
    }
}
throw 'The viewer did not report the expected commit. See work/viewer/viewer.err.log.'
