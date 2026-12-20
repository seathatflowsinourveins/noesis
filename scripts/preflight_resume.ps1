#Requires -Version 7.0
<#
.SYNOPSIS
    Idempotent Tier-0 SOTA Ecosystem Preflight & Post-Restart Seamless Resume Kit (Windows).
.DESCRIPTION
    Verifies and optionally reconciles the standalone noesis workstation (canonical repo: native WSL2 ext4 ~/noesis) after any
    Windows, WSL2, or Antigravity (AGY) restart:
      - Fail-closed zero live broker ports (:4001/:7496/:8798/:8796)
      - Default WSL2 distribution == Noesis-SOTA
      - Optional -Reconcile: starts inactive WSL2 systemd services (tier0-duckdb-ui,
        tier0-openbb-backend, tier0-ollama-docker-bridge, tier0-openbb-docker-bridge,
        tier0-paper-farm-execution) & automation timers and runs
        docker compose -p docker -f "$HOME/noesis/docker/compose.sota.yml" --profile alerting up -d
      - Optional -CleanLegacyLocked: invokes Z:\workspaces\finish_post_restart_cleanup.ps1 cleanly
      - Probes all 15/15 local portals (including real otelcol_* lines on :9464/metrics and
        Server: Caddy header on :8793)
      - Verifies the persisted Windows data directory, AGY native MCP config, 8/8 Windows+WSL2 Global Charter
        SHA-256, immutable risk.py SHA-256, git status & origin, and Paper Farm preflight readiness
      - Atomically writes Z:\sota-data\manifests\workstation_preflight_resume_manifest.json
#>
[CmdletBinding()]
param(
    [string]$RepoRoot = (Split-Path -Parent $PSScriptRoot),
    [string]$DataRoot = "",
    [string]$ManifestPath = "",
    [string]$ExpectedWslDistro = "Noesis-SOTA",
    [switch]$Reconcile,
    [switch]$CleanLegacyLocked,
    [switch]$Json
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$ExpectedRiskSha = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
$ExpectedCharterSha = "06106453f5f67890c4fa342869add2897f20b7bade06283ee411823261b0a2c2"
$ExpectedOriginSlug = "seathatflowsinourveins/noesis"
$ExpectedMcps = @("codebase-memory", "edgartools", "nautilus-engine", "xerj")
$ForbiddenLivePorts = @(4001, 7496, 8798, 8796)
$SystemdUnits = @(
    "tier0-duckdb-ui",
    "tier0-openbb-backend",
    "tier0-openbb-odp",
    "tier0-ollama-docker-bridge",
    "tier0-paper-farm-execution"
)
$RetiredSystemdUnits = @(
    "tier0-openbb-docker-bridge",
    "tier0-openbb-odp-docker-bridge"
)
$SystemdTimers = @(
    "tier0-compounding-loop.timer",
    "tier0-early-mover-compound.timer",
    "tier0-live-tier1-telemetry.timer",
    "tier0-multi-runtime-convergence.timer",
    "tier0-paper-farm-observe.timer",
    "tier0-workstation-sota-guard.timer"
)
# Item 736 Finding #13: tier0-wsl-cache-reclaim.timer is retired from the required timer set
# (never counted or enable --now'd here); scripts/preflight_resume.sh reports it as optional.
$CandidateLanes = @("sim-backtest", "paper", "half-auto-tv", "live")
$CleanupScriptPath = "Z:\workspaces\finish_post_restart_cleanup.ps1"

function Get-PersistedEnvValue {
    param([string]$Name, [switch]$PersistedOnly)
    $val = [Environment]::GetEnvironmentVariable($Name, "User")
    if ([string]::IsNullOrWhiteSpace($val)) {
        $val = [Environment]::GetEnvironmentVariable($Name, "Machine")
    }
    # The session value stands in only where the caller accepts an unpersisted one.
    if ([string]::IsNullOrWhiteSpace($val) -and -not $PersistedOnly) {
        $val = [Environment]::GetEnvironmentVariable($Name, "Process")
    }
    # Gate 7 compares the raw selected value. The $DataRoot default stays trimmed.
    return $(if ([string]::IsNullOrWhiteSpace($val)) { "" } elseif ($PersistedOnly) { $val } else { $val.Trim() })
}

if ([string]::IsNullOrWhiteSpace($DataRoot)) {
    $persistedDataRoot = Get-PersistedEnvValue -Name "TIER0_DATA_ROOT"
    $DataRoot = if (-not [string]::IsNullOrWhiteSpace($persistedDataRoot)) {
        $persistedDataRoot
    } else {
        "Z:\sota-data"
    }
}
$ManifestDir = Join-Path $DataRoot "manifests"
if ([string]::IsNullOrWhiteSpace($ManifestPath)) {
    $ManifestPath = Join-Path $ManifestDir "workstation_preflight_resume_manifest.json"
}

$Failures = [System.Collections.Generic.List[string]]::new()
$ReconcileActions = [System.Collections.Generic.List[object]]::new()
$Gates = [ordered]@{}

# -Unknown records a gate that could not measure what it checks. UNKNOWN is never ok, whatever
# -Passed says, and it blocks like a failure: it is added to $Failures.
function Record-Gate {
    param(
        [string]$Name,
        [bool]$Passed,
        [string]$Detail,
        [hashtable]$Meta = @{},
        [switch]$Unknown,
        [switch]$Closed
    )
    $ok = if ($Closed -and $Passed -and !$Unknown) { $null } else { $Passed -and !$Unknown }
    $entry = [ordered]@{
        ok     = $ok
        detail = $Detail
    }
    foreach ($k in $Meta.Keys) {
        $entry[$k] = $Meta[$k]
    }
    if ($Unknown) {
        $entry["status"] = "UNKNOWN"
    }
    $Gates[$Name] = $entry
    if ($false -eq $ok) {
        $Failures.Add($(if ($Unknown) { "${Name}: UNKNOWN $Detail" } else { "${Name}: $Detail" }))
    }
    if (-not $Json) {
        $tag = if ($null -eq $ok) { "CLOSED" } elseif ($Unknown) { "UNKNOWN" } elseif ($ok) { "OK" } else { "FAIL" }
        $color = if ($null -eq $ok) { "Yellow" } elseif ($ok) { "Green" } else { "Red" }
        Write-Host ("[{0}] {1}: {2}" -f $tag, $Name, $Detail) -ForegroundColor $color
    }
}

function Write-InfoLine {
    param([string]$Tag, [string]$Message, [string]$Color = "Cyan")
    if (-not $Json) {
        Write-Host ("[{0}] {1}" -f $Tag, $Message) -ForegroundColor $Color
    }
}

function Test-OmniHealthReply {
    param($Reply)
    if ($null -ne $Reply -and -not ($Reply -is [array]) -and
        $Reply -is [System.Management.Automation.PSCustomObject]) {
        $status = $Reply.PSObject.Properties['status']
        return ($null -ne $status -and $status.Value -is [string] -and $status.Value -eq "ok")
    }
    return $false
}

function Test-TcpPortOpen {
    param([string]$HostName, [int]$Port, [int]$TimeoutMs = 250)
    $client = [System.Net.Sockets.TcpClient]::new()
    try {
        $iar = $client.BeginConnect($HostName, $Port, $null, $null)
        if (-not $iar.AsyncWaitHandle.WaitOne($TimeoutMs, $false)) {
            return $false
        }
        $client.EndConnect($iar)
        return $true
    } catch {
        return $false
    } finally {
        $client.Dispose()
    }
}

function Invoke-PortalProbes {
    $portalSpecs = @(
        @{ Name = "xerj";             Url = "http://127.0.0.1:19200/" },
        @{ Name = "zensical";         Url = "http://127.0.0.1:18010/" },
        @{ Name = "mlflow";           Url = "http://127.0.0.1:15000/" },
        @{ Name = "dagster";          Url = "http://127.0.0.1:13000/" },
        @{ Name = "optuna-dashboard"; Url = "http://127.0.0.1:18080/" },
        @{ Name = "inspect-view";     Url = "http://127.0.0.1:17575/" },
        @{ Name = "prometheus";       Url = "http://127.0.0.1:19090/" },
        @{ Name = "grafana";          Url = "http://127.0.0.1:13001/" },
        @{ Name = "otel-telemetry";   Url = "http://127.0.0.1:9464/metrics" },
        @{ Name = "tearsheets";       Url = "http://127.0.0.1:18793/" },
        @{ Name = "finos-workspace";  Url = "http://127.0.0.1:11420/" },
        @{ Name = "finos-api";        Url = "http://127.0.0.1:8000/health" },
        @{ Name = "openbb-backend";   Url = "http://127.0.0.1:16900/" },
        @{ Name = "duckdb-ui";        Url = "http://127.0.0.1:4213/" },
        @{ Name = "otel-health";      Url = "http://127.0.0.1:13133/" }
    )

    $results = [System.Collections.Generic.List[object]]::new()
    foreach ($spec in $portalSpecs) {
        $statusCode = 0
        $ok = $false
        $note = ""
        try {
            $resp = Invoke-WebRequest -Uri $spec.Url -TimeoutSec 3 -UseBasicParsing -ErrorAction Stop
            $statusCode = [int]$resp.StatusCode
            $httpOk = ($statusCode -ge 200 -and $statusCode -lt 400)
            $ok = $httpOk

            if ($httpOk -and $spec.Name -eq "otel-telemetry") {
                $body = [string]$resp.Content
                $otelCount = ([regex]::Matches($body, '(?m)^otelcol_\w+')).Count
                $ok = ($otelCount -gt 0)
                $note = "otelcol_lines=$otelCount"
            } elseif ($httpOk -and $spec.Name -eq "tearsheets") {
                $serverHdr = [string]($resp.Headers["Server"] -join ",")
                $ok = ($serverHdr -match '(?i)\bCaddy\b')
                $note = "server=$serverHdr"
            } elseif ($httpOk -and $spec.Name -eq "zensical") {
                $body = [string]$resp.Content
                $canonical = ($body -match 'noesis')
                $ok = $canonical
                $note = "canonical_title=$canonical"
            } elseif ($httpOk -and $spec.Name -eq "finos-api") {
                $body = ([string]$resp.Content).Trim()
                $ok = ($body -match '"success"\s*:\s*true')
                $note = "health_ok=$ok"
            }
        } catch {
            $respProp = $_.Exception.PSObject.Properties["Response"]
            if ($null -ne $respProp -and $null -ne $respProp.Value) {
                $statusCode = [int]$respProp.Value.StatusCode
            }
            $note = $_.Exception.Message
        }

        $results.Add([ordered]@{
            name        = $spec.Name
            url         = $spec.Url
            status_code = $statusCode
            ok          = $ok
            note        = $note
        })
    }
    return @($results)
}

function Invoke-ExtendedPortalProbes {
    $extendedSpecs = @(
        @{ Name = "marimo-workbench"; Url = "http://127.0.0.1:12718/" },
        @{ Name = "alertmanager";     Url = "http://127.0.0.1:19093/-/healthy" },
        @{ Name = "ntfy";             Url = "http://127.0.0.1:18090/v1/health" },
        @{ Name = "loki";             Url = "http://127.0.0.1:3100/ready" }
    )
    $results = [System.Collections.Generic.List[object]]::new()
    foreach ($spec in $extendedSpecs) {
        $statusCode = 0
        $ok = $false
        $note = ""
        try {
            $resp = Invoke-WebRequest -Uri $spec.Url -TimeoutSec 3 -MaximumRedirection 0 -UseBasicParsing -ErrorAction Stop
            $statusCode = [int]$resp.StatusCode
            $ok = ($statusCode -ge 200 -and $statusCode -lt 400)
            $note = if ($spec.Name -eq "marimo-workbench" -and $statusCode -eq 200) {
                "passwordless_loopback=true http_code=$statusCode"
            } else {
                "http_code=$statusCode"
            }
        } catch {
            $respProp = $_.Exception.PSObject.Properties["Response"]
            if ($null -ne $respProp -and $null -ne $respProp.Value) {
                $statusCode = [int]$respProp.Value.StatusCode
            }
            if ($statusCode -ge 200 -and $statusCode -lt 400) {
                $ok = $true
                $note = if ($spec.Name -eq "marimo-workbench" -and ($statusCode -eq 302 -or $statusCode -eq 303)) {
                    "token_guarded=true http_code=$statusCode"
                } else {
                    "http_code=$statusCode"
                }
            } else {
                $note = $_.Exception.Message
            }
        }
        $results.Add([ordered]@{
            name        = $spec.Name
            url         = $spec.Url
            status_code = $statusCode
            ok          = $ok
            note        = $note
        })
    }
    return @($results)
}

# Item 736 / PR #317 R1 P1-2 (fail-closed parity with scripts/preflight_resume.sh): lanes are
# ready only on PASS (zero failures AND at least one gate), and zero ready lanes can never
# publish PASS.
function Resolve-PreflightVerdict {
    param(
        [int]$FailureCount,
        [int]$GatesTotal,
        [string[]]$CandidateLanes = @(),
        [switch]$PaperClosed
    )
    $healthy = $FailureCount -eq 0 -and $GatesTotal -gt 0
    $passed = $healthy -and !$PaperClosed -and $CandidateLanes.Count -gt 0
    $lanes = [string[]]@()
    if ($passed) { $lanes = $CandidateLanes }
    return [pscustomobject]@{
        Passed        = $passed
        Verdict       = $(if ($passed) { "PASS" } elseif ($healthy -and $PaperClosed) { "CLOSED" } else { "FAIL" })
        ReadyLanes    = $lanes
        ReadyLanesCsv = $(if ($lanes.Count -eq 0) { "none" } else { $lanes -join "," })
    }
}

# Owner backup gate (Item 736 Finding #4, PR #317 R1 P1-2): same receipt contract as
# check_restic_backup_receipt in scripts/preflight_resume.sh. Parsed with System.Text.Json so
# finished_at_utc stays a raw string (ConvertFrom-Json would coerce it into a local DateTime).
function Test-ResticBackupReceipt {
    param(
        [string]$Path,
        [string]$MaxAgeSecs = "129600",
        [string]$WslDistro = ""
    )
    function Stop-Unsafe([string]$Reason) {
        throw "invalid or stale restic backup receipt: $Reason"
    }
    [long]$maxAge = 0
    if ($MaxAgeSecs -cnotmatch '^[0-9]+$' -or -not [long]::TryParse($MaxAgeSecs, [ref]$maxAge) -or $maxAge -le 0) {
        Stop-Unsafe "TIER0_RESTIC_BACKUP_MAX_AGE_SECS must be a positive integer"
    }
    $raw = $null
    if (-not [string]::IsNullOrEmpty($WslDistro)) {
        if (-not (Get-Command wsl.exe -ErrorAction SilentlyContinue)) {
            Stop-Unsafe "${Path}: wsl.exe not available to read the ext4 receipt"
        }
        $catLines = @(& wsl.exe -d $WslDistro --exec sh -c 'cat -- "$HOME/.local/state/noesis/restic-backup-latest.json"' 2>$null)
        if ($LASTEXITCODE -ne 0) {
            Stop-Unsafe "${Path}: unreadable inside $WslDistro (exit $LASTEXITCODE)"
        }
        $raw = $catLines -join "`n"
    } else {
        try {
            $raw = [System.IO.File]::ReadAllText($Path, [System.Text.UTF8Encoding]::new($false, $true))
        } catch {
            Stop-Unsafe "${Path}: $($_.Exception.Message)"
        }
    }
    $doc = $null
    try {
        $doc = [System.Text.Json.JsonDocument]::Parse($raw)
    } catch {
        Stop-Unsafe "${Path}: $($_.Exception.Message)"
    }
    try {
        $root = $doc.RootElement
        if ($root.ValueKind -ne [System.Text.Json.JsonValueKind]::Object) {
            Stop-Unsafe "receipt root must be a JSON object"
        }
        $getProp = {
            param($Element, [string]$Name)
            $value = [System.Text.Json.JsonElement]::new()
            if ($Element.TryGetProperty($Name, [ref]$value)) { return , $value }
            return $null
        }
        $isTrue = {
            param($Element, [string]$Name)
            $value = & $getProp $Element $Name
            return ($null -ne $value -and $value.ValueKind -eq [System.Text.Json.JsonValueKind]::True)
        }
        $freshAge = {
            param([string]$Label, $Element)
            if ($null -eq $Element -or $Element.ValueKind -ne [System.Text.Json.JsonValueKind]::String) {
                Stop-Unsafe "missing or invalid ${Label}finished_at_utc"
            }
            $stamp = $Element.GetString()
            if ([string]::IsNullOrEmpty($stamp) -or $stamp -cne $stamp.Trim()) {
                Stop-Unsafe "missing or invalid ${Label}finished_at_utc"
            }
            $iso = '^(?<dt>\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d{1,6})?)?)(?<tz>[Zz]|[+-]\d{2}:\d{2}(?::\d{2}(?:\.\d{1,6})?)?)?$'
            $m = [regex]::Match($stamp, $iso)
            if (-not $m.Success) {
                Stop-Unsafe "${Label}finished_at_utc must be an ISO-8601 timestamp"
            }
            $formats = [string[]]@("yyyy-MM-dd'T'HH:mm", "yyyy-MM-dd'T'HH:mm:ss", "yyyy-MM-dd'T'HH:mm:ss.FFFFFF")
            $styles = [System.Globalization.DateTimeStyles]::AssumeUniversal -bor [System.Globalization.DateTimeStyles]::AdjustToUniversal
            $finished = [datetime]::MinValue
            if (-not [datetime]::TryParseExact(($m.Groups["dt"].Value -replace ' ', 'T'), $formats,
                    [System.Globalization.CultureInfo]::InvariantCulture, $styles, [ref]$finished)) {
                Stop-Unsafe "${Label}finished_at_utc must be an ISO-8601 timestamp"
            }
            $tz = $m.Groups["tz"].Value
            if ($tz -notin @("Z", "z") -and $tz -notmatch '^[+-]00:00(?::00(?:\.0{1,6})?)?$') {
                Stop-Unsafe "${Label}finished_at_utc must be a UTC ISO-8601 timestamp"
            }
            $age = ([datetime]::UtcNow - $finished).TotalSeconds
            if ($age -lt -60 -or $age -gt $maxAge) {
                Stop-Unsafe ("{0}receipt age {1:F0}s outside [-60, {2}] seconds" -f $Label, $age, $maxAge)
            }
            return $age
        }

        $code = & $getProp $root "exit_code"
        if ($null -eq $code -or $code.ValueKind -ne [System.Text.Json.JsonValueKind]::Number -or
                $code.GetRawText() -cnotmatch '^-?[0-9]+$' -or $code.GetRawText() -notmatch '^-?0+$') {
            $shown = if ($null -eq $code) { "None" } else { $code.GetRawText() }
            Stop-Unsafe "exit_code must be integer 0, got $shown"
        }
        if (-not (& $isTrue $root "verified_restore_ok")) {
            Stop-Unsafe "verified_restore_ok must be true"
        }
        $stampElement = & $getProp $root "finished_at_utc"
        $age = & $freshAge "" $stampElement
        $stamp = $stampElement.GetString()

        $entries = [System.Collections.Generic.List[object]]::new()
        foreach ($key in @("primary_z", "secondary_c", "secondary_repo")) {
            $entry = & $getProp $root $key
            if ($null -ne $entry) {
                $entries.Add([pscustomobject]@{ Label = $key; Entry = $entry; IsCopy = ($key -ne "primary_z") })
            }
        }
        $repos = & $getProp $root "repos"
        if ($null -ne $repos) {
            if ($repos.ValueKind -ne [System.Text.Json.JsonValueKind]::Array -or $repos.GetArrayLength() -eq 0) {
                Stop-Unsafe "repos must be a non-empty JSON array when present"
            }
            $i = 0
            foreach ($repoEntry in $repos.EnumerateArray()) {
                $entries.Add([pscustomobject]@{ Label = "repos[$i]"; Entry = $repoEntry; IsCopy = $false })
                $i++
            }
        }
        foreach ($item in $entries) {
            $label = $item.Label
            $entry = $item.Entry
            if ($entry.ValueKind -ne [System.Text.Json.JsonValueKind]::Object) {
                Stop-Unsafe "$label must be a JSON object"
            }
            $status = & $getProp $entry "status"
            if ($null -eq $status -or $status.ValueKind -ne [System.Text.Json.JsonValueKind]::String -or $status.GetString() -cne "OK") {
                $shown = if ($null -eq $status) { "None" } else { $status.GetRawText() }
                Stop-Unsafe "$label.status must be OK, got $shown"
            }
            if (-not (& $isTrue $entry "restic_check_ok")) {
                Stop-Unsafe "$label.restic_check_ok must be true"
            }
            foreach ($flag in @("restic_copy_ok", "verified_restore_ok")) {
                $required = ($item.IsCopy -and $flag -eq "restic_copy_ok")
                if (($required -or $null -ne (& $getProp $entry $flag)) -and -not (& $isTrue $entry $flag)) {
                    Stop-Unsafe "$label.$flag must be true"
                }
            }
            [void](& $freshAge "$label." (& $getProp $entry "finished_at_utc"))
        }
        $dual = if ($entries.Count -eq 0) { "absent" } else { (@($entries | ForEach-Object { $_.Label }) -join ",") }
        return ("exit_code=0 verified_restore_ok=true finished_at_utc={0} age_s={1:F0} dual_drive={2}" -f $stamp, $age, $dual)
    } finally {
        $doc.Dispose()
    }
}

# Only an explicit TIER0_RESTIC_BACKUP_GATE=disabled (offline fixtures) skips the gate, loudly;
# any other non-default value fails closed. TIER0_RESTIC_BACKUP_RECEIPT overrides the receipt
# path with a local file; otherwise the ext4 receipt is read inside $ExpectedWslDistro.
function Invoke-ResticBackupGate {
    $mode = if ([string]::IsNullOrEmpty($env:TIER0_RESTIC_BACKUP_GATE)) { "enforced" } else { $env:TIER0_RESTIC_BACKUP_GATE }
    $maxAgeSecs = if ([string]::IsNullOrEmpty($env:TIER0_RESTIC_BACKUP_MAX_AGE_SECS)) { "129600" } else { $env:TIER0_RESTIC_BACKUP_MAX_AGE_SECS }
    $receipt = $env:TIER0_RESTIC_BACKUP_RECEIPT
    $wslDistro = ""
    if ([string]::IsNullOrEmpty($receipt)) {
        $wslDistro = $ExpectedWslDistro
        $receipt = "wsl://$ExpectedWslDistro/`$HOME/.local/state/noesis/restic-backup-latest.json"
    }
    switch -CaseSensitive ($mode) {
        "enforced" {
            try {
                $detail = Test-ResticBackupReceipt -Path $receipt -MaxAgeSecs $maxAgeSecs -WslDistro $wslDistro
                Record-Gate -Name "restic_backup_fresh" -Passed $true -Detail "receipt=$receipt $detail"
            } catch {
                Record-Gate -Name "restic_backup_fresh" -Passed $false -Detail "receipt=$receipt $($_.Exception.Message)"
            }
        }
        "disabled" {
            Write-Warning "restic_backup_fresh gate disabled by TIER0_RESTIC_BACKUP_GATE=disabled (receipt=$receipt)"
        }
        default {
            Record-Gate -Name "restic_backup_fresh" -Passed $false -Detail "unsupported TIER0_RESTIC_BACKUP_GATE=$mode (expected enforced|disabled)"
        }
    }
}

# Dot-sourced (offline regression tests): expose the helpers above without running any probe.
if ($MyInvocation.InvocationName -eq '.') {
    return
}

# 1. Fail-closed zero live broker ports (4001/7496/8798/8796)
$LiveListeners = @(
    Get-NetTCPConnection -ErrorAction SilentlyContinue |
        Where-Object { $_.LocalPort -in $ForbiddenLivePorts -or $_.RemotePort -in $ForbiddenLivePorts }
)
$LiveProbes = @($ForbiddenLivePorts | Where-Object { Test-TcpPortOpen -HostName "127.0.0.1" -Port $_ -TimeoutMs 250 })
Record-Gate -Name "live_broker_ports_zero" `
    -Passed ($LiveListeners.Count -eq 0 -and $LiveProbes.Count -eq 0) `
    -Detail "listeners=$($LiveListeners.Count) probes=$($LiveProbes.Count) forbidden=$($ForbiddenLivePorts -join ',')" `
    -Meta @{
        forbidden_ports = $ForbiddenLivePorts
        listeners_count = $LiveListeners.Count
        open_probes     = $LiveProbes
    }

# 2. Default WSL2 distro == Noesis-SOTA
$DefaultDistro = ""
$DefaultDistroState = ""
$DefaultDistroVersion = ""
$WslCheckOk = $false
if (Get-Command wsl.exe -ErrorAction SilentlyContinue) {
    $prevOutEnc = [Console]::OutputEncoding
    try {
        [Console]::OutputEncoding = [System.Text.Encoding]::Unicode
        $wslLines = @(& wsl.exe -l -v 2>&1)
    } finally {
        [Console]::OutputEncoding = $prevOutEnc
    }
    foreach ($rawLine in $wslLines) {
        $cleanLine = ([string]$rawLine -replace "`0", "").Trim()
        if ($cleanLine -match '^\*\s+(\S+)\s+(\S+)\s+(\d+)\s*$') {
            $DefaultDistro = $Matches[1]
            $DefaultDistroState = $Matches[2]
            $DefaultDistroVersion = $Matches[3]
            break
        }
    }
    $WslCheckOk = ($DefaultDistro -eq $ExpectedWslDistro -and $DefaultDistroVersion -eq "2")
}
Record-Gate -Name "wsl_default_distro" `
    -Passed $WslCheckOk `
    -Detail "default=$DefaultDistro state=$DefaultDistroState version=$DefaultDistroVersion expected=$ExpectedWslDistro" `
    -Meta @{
        expected = $ExpectedWslDistro
        actual   = $DefaultDistro
        state    = $DefaultDistroState
        version  = $DefaultDistroVersion
    }

# 3. Optional -CleanLegacyLocked (idempotent post-restart cleanup via allowlisted script)
if ($CleanLegacyLocked) {
    $cleanupOk = $false
    $cleanupDetail = ""
    if (Test-Path -LiteralPath $CleanupScriptPath) {
        Write-InfoLine -Tag "CLEANUP" -Message "Invoking $CleanupScriptPath..."
        $cleanOut = & pwsh -NoProfile -ExecutionPolicy Bypass -File $CleanupScriptPath 2>&1
        $cleanExit = $LASTEXITCODE
        $cleanupOk = ($cleanExit -eq 0)
        $cleanupDetail = "exit=$cleanExit output=$((@($cleanOut) -join ' | ').Trim())"
    } else {
        $cleanupDetail = "missing script at $CleanupScriptPath"
    }
    $ReconcileActions.Add([ordered]@{
        action = "clean_legacy_locked"
        ok     = $cleanupOk
        detail = $cleanupDetail
    })
    Record-Gate -Name "legacy_locked_cleanup" -Passed $cleanupOk -Detail $cleanupDetail
}

# 4. Optional -Reconcile (WSL2 systemd services + Docker Compose stack)
if ($Reconcile) {
    if ($WslCheckOk) {
        Write-InfoLine -Tag "RECONCILE" -Message "Ensuring WSL2 systemd services and timers in $ExpectedWslDistro..."
        $unitList = ($SystemdUnits -join " ")
        $timerList = ($SystemdTimers -join " ")
        $systemdReconcileScript = "set -eu; for u in $unitList; do systemctl is-active --quiet `$u || systemctl start `$u; done; for t in $timerList; do (systemctl is-enabled --quiet `$t && systemctl is-active --quiet `$t) || systemctl enable --now `$t; done`n"
        $systemdReconcileB64 = [Convert]::ToBase64String([System.Text.Encoding]::UTF8.GetBytes($systemdReconcileScript))
        $sysRecOut = (& wsl.exe -d $ExpectedWslDistro -u root --exec sh -c "printf '%s' '$systemdReconcileB64' | base64 -d | sh -eu" 2>&1) -join "; "
        $sysRecOk = ($LASTEXITCODE -eq 0)
        $userUnitsCmd = 'if systemctl --user list-unit-files tier0-marimo-workbench.service 2>/dev/null | grep -q "tier0-marimo-workbench.service"; then systemctl --user is-active --quiet tier0-marimo-workbench.service || systemctl --user start tier0-marimo-workbench.service || true; fi; if [ -f "$HOME/.config/systemd/user/orca-serve.service" ]; then systemctl --user is-active --quiet orca-serve.service || systemctl --user start orca-serve.service || true; fi'
        $userUnitsB64 = [Convert]::ToBase64String([System.Text.Encoding]::UTF8.GetBytes($userUnitsCmd + "`n"))
        & wsl.exe -d $ExpectedWslDistro --exec bash -lc "printf '%s' '$userUnitsB64' | base64 -d | bash" *> $null
        $ReconcileActions.Add([ordered]@{
            action = "wsl_systemd_reconcile"
            ok     = $sysRecOk
            detail = if ($sysRecOk) { "units/timers ensured active ($unitList; $timerList)" } else { $sysRecOut }
        })

        Write-InfoLine -Tag "RECONCILE" -Message "Running Docker Compose --profile alerting up -d --wait in $ExpectedWslDistro..."
        $composeReconcileCmd = @'
set -eu
read_profile_var() {
  local key="$1"
  [ -r "$HOME/.profile" ] || return 0
  sed -nE "s/^[[:space:]]*export[[:space:]]+${key}=[\"']?([^\"'#[:space:]]+)[\"']?.*$/\1/p" "$HOME/.profile" | tail -n 1
}
TS_HOST="${TIER0_TAILSCALE_HOST:-$(read_profile_var TIER0_TAILSCALE_HOST)}"
TS_SHORT="${TIER0_TAILSCALE_SHORT:-$(read_profile_var TIER0_TAILSCALE_SHORT)}"
TS_IP="${TIER0_TAILSCALE_IP:-$(read_profile_var TIER0_TAILSCALE_IP)}"
TS_HOST="${TS_HOST:-localhost}"
if [ -z "$TS_SHORT" ]; then TS_SHORT="${TS_HOST%%.*}"; fi
TS_IP="${TS_IP:-127.0.0.1}"
REPO_ROOT="${TIER0_REPO_ROOT:-$(read_profile_var TIER0_REPO_ROOT)}"
DATA_ROOT="${TIER0_DATA_ROOT:-$(read_profile_var TIER0_DATA_ROOT)}"
REPO_ROOT="${REPO_ROOT:-$HOME/noesis}"
DATA_ROOT="${DATA_ROOT:-$HOME/sota-data}"
for _attempt in 1 2 3; do
  if TIER0_REPO_ROOT="$REPO_ROOT" \
     TIER0_DATA_ROOT="$DATA_ROOT" \
     TIER0_STATE_ROOT="$HOME/tier0-sota-state" \
     TIER0_TAILSCALE_HOST="$TS_HOST" \
     TIER0_TAILSCALE_SHORT="$TS_SHORT" \
     TIER0_TAILSCALE_IP="$TS_IP" \
     docker compose -p docker -f "$REPO_ROOT/docker/compose.sota.yml" --profile alerting up -d --wait --wait-timeout 45; then
    exit 0
  fi
  [ "$_attempt" -lt 3 ] && sleep 5
done
exit 1
'@
        $composeReconcileScript = ($composeReconcileCmd -replace "`r", "") + "`n"
        $composeReconcileB64 = [Convert]::ToBase64String([System.Text.Encoding]::UTF8.GetBytes($composeReconcileScript))
        $compRecOut = (& wsl.exe -d $ExpectedWslDistro --exec bash -lc "printf '%s' '$composeReconcileB64' | base64 -d | bash" 2>&1) -join "; "
        $compRecOk = ($LASTEXITCODE -eq 0)
        $ReconcileActions.Add([ordered]@{
            action = "docker_compose_up"
            ok     = $compRecOk
            detail = if ($compRecOk) { "docker compose -p docker --profile alerting up -d --wait succeeded" } else { $compRecOut }
        })
    } else {
        $ReconcileActions.Add([ordered]@{
            action = "reconcile_skipped"
            ok     = $false
            detail = "Default WSL2 distro is '$DefaultDistro' (expected '$ExpectedWslDistro')"
        })
    }
}

# 5. Verify WSL2 systemd services & Docker Compose stack
$SystemdStates = [ordered]@{}
$SystemdActiveCount = 0
$RetiredSystemdStates = [ordered]@{}
$RetiredInactiveCount = 0
if ($WslCheckOk) {
    $allCheckedUnits = @($SystemdUnits) + @($RetiredSystemdUnits)
    $unitStatusCmd = ($allCheckedUnits | ForEach-Object { "printf '%s=%s\n' '$_' `"`$(systemctl is-active '$_' 2>/dev/null || echo inactive)`"" }) -join "; "
    $unitLines = @(& wsl.exe -d $ExpectedWslDistro -- bash -lc $unitStatusCmd 2>&1)
    foreach ($ul in $unitLines) {
        if ([string]$ul -match '^([A-Za-z0-9_.-]+)=([A-Za-z0-9_.-]+)$') {
            $uName = $Matches[1]
            $uState = $Matches[2]
            if ($RetiredSystemdUnits -contains $uName) {
                $RetiredSystemdStates[$uName] = $uState
                if ($uState -eq "inactive") {
                    $RetiredInactiveCount++
                }
            } else {
                $SystemdStates[$uName] = $uState
                if ($uState -eq "active") {
                    $SystemdActiveCount++
                }
            }
        }
    }
}
Record-Gate -Name "wsl_systemd_services" `
    -Passed (($SystemdActiveCount -eq $SystemdUnits.Count) -and ($RetiredInactiveCount -eq $RetiredSystemdUnits.Count)) `
    -Detail "active=$SystemdActiveCount/$($SystemdUnits.Count) retired_inactive=$RetiredInactiveCount/$($RetiredSystemdUnits.Count)" `
    -Meta @{ units = $SystemdStates; retired_units = $RetiredSystemdStates }

$TimerStates = [ordered]@{}
$TimerHealthyCount = 0
if ($WslCheckOk) {
    $timerStatusCmd = ($SystemdTimers | ForEach-Object {
        $svc = $_ -replace '\.timer$', '.service'
        "s_act=`$(systemctl show -p ActiveState --value '$svc' 2>/dev/null || echo unknown); s_rc=0; s_res=`$(systemctl show -p Result --value '$svc' 2>/dev/null) || { s_res=unknown; s_rc=1; }; s_ts=`$(systemctl show -p ExecMainStartTimestampMonotonic --value '$svc' 2>/dev/null || echo unknown); printf '%s|%s|%s|%s|%s|%s|%s\n' '$_' `"`$(systemctl is-active '$_' 2>/dev/null || echo inactive)`" `"`$(systemctl is-enabled '$_' 2>/dev/null || echo disabled)`" `"`$s_act`" `"`$s_res`" `"`$s_ts`" `"`$s_rc`""
    }) -join "; "
    $timerStatusScript = ($timerStatusCmd -replace "`r", "") + "`n"
    $timerStatusB64 = [Convert]::ToBase64String([System.Text.Encoding]::UTF8.GetBytes($timerStatusScript))
    $timerLines = @(& wsl.exe -d $ExpectedWslDistro --exec bash -lc "printf '%s' '$timerStatusB64' | base64 -d | bash" 2>&1)
    foreach ($tl in $timerLines) {
        $parts = ([string]$tl).Split("|")
        if ($parts.Count -eq 7) {
            $tName = $parts[0]
            $tActive = $parts[1]
            $tEnabled = $parts[2]
            $sActive = $parts[3]
            $sResult = $parts[4]
            $sExecTs = $parts[5]
            $sShowRc = $parts[6]
            $svcResultOk = ($sShowRc -eq "0" -and $sActive -ne "failed" -and ($sResult -eq "success" -or ([string]::IsNullOrEmpty($sResult) -and $sExecTs -eq "0")))
            $tOk = ($tActive -eq "active" -and $tEnabled -eq "enabled" -and $svcResultOk)
            $TimerStates[$tName] = [ordered]@{
                active     = $tActive
                enabled    = $tEnabled
                svc_state  = $sActive
                svc_result = $sResult
                exec_ts    = $sExecTs
                ok         = $tOk
            }
            if ($tOk) {
                $TimerHealthyCount++
            }
        }
    }
}
Record-Gate -Name "wsl_systemd_timers" `
    -Passed ($TimerHealthyCount -eq $SystemdTimers.Count) `
    -Detail "healthy=$TimerHealthyCount/$($SystemdTimers.Count)" `
    -Meta @{ timers = $TimerStates }

$DockerRunning = 0
$DockerTotal = 0
$DockerUnhealthy = [System.Collections.Generic.List[string]]::new()
$DockerDetail = "wsl_unavailable"
if ($WslCheckOk) {
    $dockerPsCmd = 'docker compose -p docker -f "${TIER0_REPO_ROOT:-$HOME/noesis}/docker/compose.sota.yml" ps --format "{{.Name}}|{{.State}}|{{.Health}}"'
    $dockerLines = @(& wsl.exe -d $ExpectedWslDistro -- bash -lc $dockerPsCmd 2>&1)
    if ($LASTEXITCODE -eq 0) {
        foreach ($dl in $dockerLines) {
            if ([string]$dl -match '^([^|]+)\|([^|]*)\|(.*)$') {
                $cName = $Matches[1].Trim()
                $cState = $Matches[2].Trim()
                $cHealth = $Matches[3].Trim()
                $DockerTotal++
                if ($cState -eq "running" -and $cHealth -ne "unhealthy") {
                    $DockerRunning++
                } elseif ($cHealth -eq "unhealthy") {
                    $DockerUnhealthy.Add($cName)
                }
            }
        }
        $DockerDetail = "running=$DockerRunning/$DockerTotal unhealthy=$(if ($DockerUnhealthy.Count -gt 0) { $DockerUnhealthy -join ',' } else { 'none' })"
    } else {
        $DockerDetail = "docker compose ps failed: $($dockerLines -join '; ')"
    }
}
Record-Gate -Name "docker_compose_stack" `
    -Passed ($DockerTotal -ge 10 -and $DockerRunning -eq $DockerTotal -and $DockerUnhealthy.Count -eq 0) `
    -Detail $DockerDetail `
    -Meta @{
        running   = $DockerRunning
        total     = $DockerTotal
        unhealthy = @($DockerUnhealthy)
    }

# 6. Probe all 15/15 local portals (with bounded settle wait after -Reconcile)
$PortalResults = Invoke-PortalProbes
$HealthyPortals = @($PortalResults | Where-Object { $_.ok }).Count
if ($Reconcile -and $HealthyPortals -lt $PortalResults.Count) {
    for ($attempt = 1; $attempt -le 5; $attempt++) {
        Start-Sleep -Seconds 3
        $PortalResults = Invoke-PortalProbes
        $HealthyPortals = @($PortalResults | Where-Object { $_.ok }).Count
        if ($HealthyPortals -eq $PortalResults.Count) {
            break
        }
    }
}
$DownPortals = @($PortalResults | Where-Object { -not $_.ok } | ForEach-Object { "$($_.name)($($_.status_code):$($_.note))" })
$OtelResult = $PortalResults | Where-Object { $_.name -eq "otel-telemetry" } | Select-Object -First 1
$CaddyResult = $PortalResults | Where-Object { $_.name -eq "tearsheets" } | Select-Object -First 1
Record-Gate -Name "local_portals_15" `
    -Passed ($HealthyPortals -eq 15) `
    -Detail ("healthy={0}/15 {1} {2}{3}" -f $HealthyPortals, $OtelResult.note, $CaddyResult.note, $(if ($DownPortals.Count -gt 0) { " down=$($DownPortals -join ', ')" } else { "" })) `
    -Meta @{
        healthy = $HealthyPortals
        total   = $PortalResults.Count
        down    = $DownPortals
    }

# Companion extended loopback portals (non-blocking: Marimo :12718, Alertmanager :19093, ntfy :18090, Loki :3100)
$ExtendedPortalResults = Invoke-ExtendedPortalProbes
$HealthyExtendedPortals = @($ExtendedPortalResults | Where-Object { $_.ok }).Count
foreach ($ep in $ExtendedPortalResults) {
    Write-InfoLine -Tag "INFO" -Message ("extended_portal.{0}: ok={1} {2}" -f $ep.name, $ep.ok, $ep.note) -Color "DarkCyan"
}

# 7. Windows data directory. A pass states two Windows-side facts and nothing more:
#    - the User or Machine scope persists TIER0_DATA_ROOT=Z:\sota-data (a value held only by this
#      session does not count), and
#    - that path is a real directory, not a file, junction or symlink.
#    A pass does not certify the WSL view of that root (/mnt/z/sota-data is a 9p mount, not the ext4
#    operational data root), the WSL fallback of run_live_paper_farm.ps1, or the age or receipt of any
#    document under it. The repository and the Orca worktree base are no longer Windows paths
#    (ADR-0022 addendum 2026-12-09: canonical ext4 ~/noesis; ADR-0033 living amendment 2026-12-01:
#    ext4 ~/workspaces), so neither is expected here.
$ExpectedEnv = [ordered]@{
    TIER0_DATA_ROOT = "Z:\sota-data"
}
$EnvReport = [ordered]@{}
$EnvOk = $true
foreach ($k in $ExpectedEnv.Keys) {
    $expectedVal = $ExpectedEnv[$k]
    $persistedVal = Get-PersistedEnvValue -Name $k -PersistedOnly
    $processVal = [Environment]::GetEnvironmentVariable($k, "Process")
    $dirItem = $null
    if (Test-Path -LiteralPath $expectedVal -PathType Container) {
        $dirItem = Get-Item -LiteralPath $expectedVal -Force -ErrorAction SilentlyContinue
    }
    $isRedirect = ($null -ne $dirItem -and $dirItem.Attributes.HasFlag([System.IO.FileAttributes]::ReparsePoint))
    $isRealDirectory = ($null -ne $dirItem -and -not $isRedirect)
    # Gate 7 allows only case differences in the persisted path.
    $matchesPersisted = [string]::Equals($persistedVal, $expectedVal, [System.StringComparison]::OrdinalIgnoreCase)
    if (-not ($matchesPersisted -and $isRealDirectory)) {
        $EnvOk = $false
    }
    $EnvReport[$k] = [ordered]@{
        expected         = $expectedVal
        persisted        = $persistedVal
        process          = $(if ($null -eq $processVal) { "" } else { $processVal })
        real_directory   = $isRealDirectory
        redirect         = $isRedirect
        persisted_ok     = $matchesPersisted
        # A stale session is reported separately and cannot veto the persisted path.
        session_stale    = (-not [string]::Equals($processVal, $expectedVal, [System.StringComparison]::OrdinalIgnoreCase))
    }
}
$StaleSessionVars = @($EnvReport.Keys | Where-Object { $EnvReport[$_].session_stale })
Record-Gate -Name "disk_z_env" `
    -Passed $EnvOk `
    -Detail ("windows_data_dir_ok={0} session_needs_restart_vars={1}" -f $EnvOk, $(if ($StaleSessionVars.Count -eq 0) { "none" } else { $StaleSessionVars -join "," })) `
    -Meta @{
        variables     = $EnvReport
        scope         = "windows_directory_only"
        not_certified = @("wsl_view_of_this_root", "paper_farm_wsl_fallback", "document_age_or_receipt")
    }

# 8. AGY native MCP config ($env:USERPROFILE\.gemini\config\mcp_config.json)
$AgyMcpPath = Join-Path $env:USERPROFILE ".gemini\config\mcp_config.json"
$AgyMcpOk = $false
$AgyMcpServers = @()
$AgySkillsJsonStatus = "absent"
$AgyMcpDetail = "missing $AgyMcpPath"
if (Test-Path -LiteralPath $AgyMcpPath) {
    try {
        $mcpRaw = Get-Content -LiteralPath $AgyMcpPath -Raw -Encoding UTF8
        $mcpObj = $mcpRaw | ConvertFrom-Json
        $AgyMcpServers = @($mcpObj.mcpServers.PSObject.Properties.Name | Sort-Object)
        $namesMatch = (($AgyMcpServers -join ",") -eq (($ExpectedMcps | Sort-Object) -join ","))
        $noBashWrapper = ($mcpRaw -notmatch '"bash"')
        $missingBins = [System.Collections.Generic.List[string]]::new()
        foreach ($srvName in $AgyMcpServers) {
            $cmdPath = [string]$mcpObj.mcpServers.$srvName.command
            if (-not [string]::IsNullOrWhiteSpace($cmdPath) -and ($cmdPath -match '^[A-Za-z]:[/\\]')) {
                if (-not (Test-Path -LiteralPath $cmdPath)) {
                    $missingBins.Add("${srvName}:$cmdPath")
                }
            }
        }
        $nautSrv = $mcpObj.mcpServers.'nautilus-engine'
        $edgarSrv = $mcpObj.mcpServers.edgartools
        $nautCmd = [string]$nautSrv.command
        $nautArgs = @($nautSrv.args) -join " "
        $edgarCmd = [string]$edgarSrv.command
        $edgarArgs = @($edgarSrv.args) -join " "
        $diskZClean = (
            (($nautCmd -match 'noesis') -or ($nautArgs -match 'noesis')) -and
            (($edgarCmd -match 'noesis') -or ($edgarArgs -match 'noesis'))
        )
        $AgySkillsJsonPath = Join-Path $env:USERPROFILE ".gemini\config\skills.json"
        $AgySkillsJsonStatus = "absent"
        if (Test-Path -LiteralPath $AgySkillsJsonPath) {
            try {
                $skObj = Get-Content -LiteralPath $AgySkillsJsonPath -Raw -Encoding UTF8 | ConvertFrom-Json
                $skPaths = @($skObj.entries | ForEach-Object { [string]$_.path })
                $hasSkillsEntry = @($skPaths | Where-Object { $_ -match '\.claude[/\\]skills' -and $_ -match 'noesis' }).Count -gt 0
                $AgySkillsJsonStatus = if ($hasSkillsEntry) { "ok" } else { "missing_noesis_entry" }
            } catch {
                $AgySkillsJsonStatus = "parse_error"
            }
        }
        $AgyMcpOk = ($namesMatch -and $noBashWrapper -and $missingBins.Count -eq 0 -and $diskZClean)
        $AgyMcpDetail = "servers=$($AgyMcpServers -join ',') native_no_bash=$noBashWrapper disk_z_clean=$diskZClean missing_bins=$($missingBins.Count) skills_json=$AgySkillsJsonStatus"
    } catch {
        $AgyMcpDetail = "parse error: $($_.Exception.Message)"
    }
}
Record-Gate -Name "agy_native_mcp_config" `
    -Passed $AgyMcpOk `
    -Detail $AgyMcpDetail `
    -Meta @{
        path        = $AgyMcpPath
        servers     = $AgyMcpServers
        skills_json = $(if ($null -ne $AgySkillsJsonStatus) { $AgySkillsJsonStatus } else { "absent" })
    }

# 9. 8/8 Windows + WSL2 byte-identical Global Charter SHA-256
$WinCharterPaths = @(
    (Join-Path $env:USERPROFILE ".claude\CLAUDE.md"),
    (Join-Path $env:USERPROFILE ".codex\AGENTS.md"),
    (Join-Path $env:USERPROFILE ".gemini\GEMINI.md"),
    (Join-Path $env:USERPROFILE ".config\opencode\AGENTS.md")
)
$CharterMatches = 0
$CharterEntries = [System.Collections.Generic.List[object]]::new()
foreach ($wp in $WinCharterPaths) {
    $sha = "missing"
    $ok = $false
    if (Test-Path -LiteralPath $wp) {
        $sha = (Get-FileHash -LiteralPath $wp -Algorithm SHA256).Hash.ToLowerInvariant()
        $ok = ($sha -eq $ExpectedCharterSha)
    }
    if ($ok) { $CharterMatches++ }
    $CharterEntries.Add([ordered]@{ side = "windows"; path = $wp; sha256 = $sha; ok = $ok })
}

$WslCharterRelPaths = @(
    ".claude/CLAUDE.md",
    ".codex/AGENTS.md",
    ".gemini/GEMINI.md",
    ".config/opencode/AGENTS.md"
)
if ($WslCheckOk) {
    $wslHashCmd = 'cd && sha256sum .claude/CLAUDE.md .codex/AGENTS.md .gemini/GEMINI.md .config/opencode/AGENTS.md'
    $wslHashLines = @(& wsl.exe -d $ExpectedWslDistro -- bash -lc $wslHashCmd 2>&1)
    $wslSeen = @{}
    foreach ($hl in $wslHashLines) {
        if ([string]$hl -match '^([0-9a-fA-F]{64})\s+\*?(.+)$') {
            $wSha = $Matches[1].ToLowerInvariant()
            $wRel = $Matches[2].Trim()
            $wslSeen[$wRel] = $wSha
        }
    }
    foreach ($rel in $WslCharterRelPaths) {
        $wSha = if ($wslSeen.ContainsKey($rel)) { $wslSeen[$rel] } else { "missing" }
        $wOk = ($wSha -eq $ExpectedCharterSha)
        if ($wOk) { $CharterMatches++ }
        $CharterEntries.Add([ordered]@{ side = "wsl2"; path = "~/$rel"; sha256 = $wSha; ok = $wOk })
    }
} else {
    foreach ($rel in $WslCharterRelPaths) {
        $CharterEntries.Add([ordered]@{ side = "wsl2"; path = "~/$rel"; sha256 = "wsl_unavailable"; ok = $false })
    }
}
Record-Gate -Name "global_charter_sha256_8x8" `
    -Passed ($CharterMatches -eq 8 -and $CharterEntries.Count -eq 8) `
    -Detail "matched=$CharterMatches/8 expected=$ExpectedCharterSha" `
    -Meta @{
        expected_sha256 = $ExpectedCharterSha
        matched         = $CharterMatches
        total           = 8
        files           = @($CharterEntries)
    }

# 10. Immutable risk.py SHA-256
$RiskPath = Join-Path $RepoRoot "src\tier0_sota\risk.py"
$RiskSha = "missing"
$RiskOk = $false
if (Test-Path -LiteralPath $RiskPath) {
    $RiskSha = (Get-FileHash -LiteralPath $RiskPath -Algorithm SHA256).Hash.ToLowerInvariant()
    $RiskOk = ($RiskSha -eq $ExpectedRiskSha)
}
Record-Gate -Name "risk_kernel_sha256" `
    -Passed $RiskOk `
    -Detail $RiskSha `
    -Meta @{
        path            = $RiskPath
        expected_sha256 = $ExpectedRiskSha
        actual_sha256   = $RiskSha
    }

# 11. Git status & origin (seathatflowsinourveins/noesis)
$GitOk = $false
$GitOrigin = ""
$GitBranch = ""
$GitHead = ""
$GitDirtyCount = 0
$GitUnmergedCount = 0
if (Get-Command git -ErrorAction SilentlyContinue) {
    $originOut = (& git -C $RepoRoot remote get-url origin 2>&1)
    if ($LASTEXITCODE -eq 0) {
        $GitOrigin = ([string]($originOut | Select-Object -First 1)).Trim()
    }
    $branchOut = (& git -C $RepoRoot rev-parse --abbrev-ref HEAD 2>&1)
    if ($LASTEXITCODE -eq 0) {
        $GitBranch = ([string]($branchOut | Select-Object -First 1)).Trim()
    }
    $headOut = (& git -C $RepoRoot rev-parse --short HEAD 2>&1)
    if ($LASTEXITCODE -eq 0) {
        $GitHead = ([string]($headOut | Select-Object -First 1)).Trim()
    }
    $statusLines = @(& git -C $RepoRoot status --porcelain 2>&1)
    $statusExit = $LASTEXITCODE
    if ($statusExit -eq 0) {
        $nonEmpty = @($statusLines | Where-Object { -not [string]::IsNullOrWhiteSpace([string]$_) })
        $GitDirtyCount = $nonEmpty.Count
        $GitUnmergedCount = @($nonEmpty | Where-Object { [string]$_ -match '^(UU|AA|DD|AU|UA|DU|UD)\s' }).Count
    }
    $originMatches = ($GitOrigin -match 'seathatflowsinourveins/noesis(?:\.git)?$')
    $GitOk = ($statusExit -eq 0 -and $originMatches -and -not [string]::IsNullOrWhiteSpace($GitBranch) -and $GitUnmergedCount -eq 0)
}
Record-Gate -Name "git_status_and_origin" `
    -Passed $GitOk `
    -Detail "branch=$GitBranch head=$GitHead origin=$GitOrigin dirty=$GitDirtyCount unmerged=$GitUnmergedCount" `
    -Meta @{
        branch         = $GitBranch
        head_short     = $GitHead
        origin         = $GitOrigin
        expected_slug  = $ExpectedOriginSlug
        clean          = ($GitDirtyCount -eq 0)
        dirty_count    = $GitDirtyCount
        unmerged_count = $GitUnmergedCount
    }

# 12. Paper Farm preflight readiness
# Use the same calendar and paper endpoint checks as the Bash gate, in the required WSL distro.
$PaperPreflightOut = "WSL unavailable"
$PaperPreflightOk = $PerfManifestOk = $PaperClosed = $false
$SessionReason = ""
$PerfManifestPath = Join-Path $ManifestDir "paper_farm_live_performance_manifest.json"
if ($WslCheckOk) {
    $probe = 'source scripts/preflight_resume.sh || exit 1
        py=.venv/bin/python
        [[ -x "$py" ]] || py="$HOME/noesis/.venv/bin/python"
        dir=$(wslpath -u "$1") || exit 1
        paper_farm_preflight "$py" "$PWD" "$dir"'
    $PaperPreflightOut = (& wsl.exe -d $ExpectedWslDistro --cd $RepoRoot --exec bash -c ($probe.Replace("`r", "")) -- $ManifestDir 2>&1) -join " "
    $PaperPreflightOk = $LASTEXITCODE -eq 0 -and $PaperPreflightOut.Trim() -cmatch 'PREFLIGHT_OK .* session=(OPEN|weekend|holiday|nightly_pause|early_close)$'
    if ($PaperPreflightOk) { $SessionReason = $Matches[1] }
}

if (Test-Path -LiteralPath $PerfManifestPath) {
    # JsonElement enforces case and JSON types. Reject duplicate keys before any lookup.
    function Read-PublicationJson([string]$Text) {
        if ([Environment]::Version.Major -ge 10) {
            return [System.Text.Json.JsonElement]::Parse($Text, [System.Text.Json.JsonDocumentOptions]@{ AllowDuplicateProperties = $false })
        }
        # PowerShell before 7.6 lacks System.Text.Json's duplicate check.
        $settings = [Newtonsoft.Json.Linq.JsonLoadSettings]@{ DuplicatePropertyNameHandling = 'Error' }
        $null = [Newtonsoft.Json.Linq.JToken]::Parse($Text, $settings)
        $document = [System.Text.Json.JsonDocument]::Parse($Text)
        try { return $document.RootElement.Clone() } finally { $document.Dispose() }
    }
    function Get-PublicationUtc([System.Text.Json.JsonElement]$Stamp) {
        if ($Stamp.GetString() -cnotmatch 'T.*([Zz]|[+-]00:00)\z') { throw "Expected a UTC timestamp" }
        if ($Stamp.GetString().EndsWith('z')) {
            $Stamp = Read-PublicationJson ($Stamp.GetRawText() -creplace 'z"$','Z"')
        }
        return $Stamp.GetDateTimeOffset()
    }
    try {
        $maxAge = $env:PAPER_FARM_MANIFEST_MAX_AGE_SECONDS
        if ([string]::IsNullOrEmpty($maxAge)) { $maxAge = '600' }
        if ($maxAge -cnotmatch '^[0-9]+$' -or [long]$maxAge -le 0) { throw "Invalid age limit" }
        $utf8 = [System.Text.UTF8Encoding]::new($false, $true)
        $perfDoc = Read-PublicationJson ([IO.File]::ReadAllText($PerfManifestPath, $utf8))
        $generation = $perfDoc.GetProperty('publication_generation_id').GetString()
        $generated = Get-PublicationUtc $perfDoc.GetProperty('generated_at_utc')
        $deployed = $perfDoc.GetProperty('paper_live_deployed').GetBoolean()
        $status = $perfDoc.GetProperty('execution_status').GetString()
        $blockers = @($perfDoc.GetProperty('paper_live_deployed_blockers').EnumerateArray() | ForEach-Object { $_.GetString() })
        $closed = $SessionReason -cin 'weekend','holiday','nightly_pause','early_close' -and
            !$deployed -and $status -ceq 'CLOSED' -and $blockers -ccontains 'SUPERVISOR:CLOSED' -and
            @($blockers -cnotmatch '\A(?:SUPERVISOR:CLOSED|ALPACA_PA[123]:worker_fills=[0-9]+)\z').Count -eq 0
        $open = $SessionReason -cin 'OPEN','nightly_pause' -and $deployed -and !$blockers.Count -and
            $status -cin 'SUPERVISING','ORDER_ACKNOWLEDGED'
        $age = ([DateTimeOffset]::UtcNow - $generated).TotalSeconds
        if ($perfDoc.GetProperty('schema_version').GetString() -cne 'tier0.paper-farm-live-performance.v1' -or
            !$perfDoc.GetProperty('paper_only').GetBoolean() -or
            $perfDoc.GetProperty('live_execution_enabled').GetBoolean() -or
            !($open -or $closed) -or
            [string]::IsNullOrWhiteSpace($generation) -or $generation.Length -gt 512 -or
            $age -lt -60 -or $age -gt [long]$maxAge) { throw "Unsafe or stale paper publication" }

        # Only a complete final record can invalidate or precede the current inventory checks.
        $lastFailure = $null
        $failurePath = Join-Path $ManifestDir 'observer_failed_intervals.jsonl'
        try {
            $stream = [IO.File]::OpenRead($failurePath)
            try {
                $offset = [Math]::Max(0L, $stream.Length - 65536L)
                $stream.Position = $offset
                $bytes = [IO.BinaryReader]::new($stream).ReadBytes(65536)
                if ($bytes.Length -lt 2 -or $bytes[-1] -ne 10) { throw "Incomplete failure record" }
                $start = [Array]::LastIndexOf($bytes, [byte]10, $bytes.Length - 2) + 1
                if ($offset -gt 0 -and $start -eq 0) { throw "Oversized failure record" }
                $failure = Read-PublicationJson ($utf8.GetString($bytes, $start, $bytes.Length - 1 - $start))
                $lastFailure = Get-PublicationUtc $failure.GetProperty('failed_at_utc')
            } finally {
                $stream.Dispose()
            }
        } catch [IO.FileNotFoundException] {
            # The observer creates this log on its first failure.
        }

        foreach ($alias in 'ALPACA_PA1', 'ALPACA_PA2', 'ALPACA_PA3') {
            $lanePath = Join-Path $ManifestDir ($alias.ToLowerInvariant() + '_live_automation_status.json')
            if ([IO.FileInfo]::new($lanePath).Length -gt 1MB) { throw "Oversized lane status" }
            $lane = Read-PublicationJson ([IO.File]::ReadAllText($lanePath, $utf8))
            $proof = $perfDoc.GetProperty('per_lane').GetProperty($alias)
            $checked = Get-PublicationUtc $lane.GetProperty('inventory_checked_at_utc')
            if ($lane.GetProperty('account_alias').GetString() -cne $alias -or
                $lane.GetProperty('reconcile_status').GetString() -cne 'OK' -or
                !$lane.GetProperty('reconcile_caught_up').GetBoolean() -or
                $lane.GetProperty('reconcile_cycle_backlog_remaining').GetBoolean() -or
                $checked -ne (Get-PublicationUtc $proof.GetProperty('inventory_checked_at_utc')) -or
                $checked -gt $generated -or ([DateTimeOffset]::UtcNow - $checked).TotalSeconds -gt [long]$maxAge -or
                ($null -ne $lastFailure -and $checked -le $lastFailure)) { throw "Unverified lane $alias" }
            foreach ($row in $lane, $proof) {
                if (!$generation.Equals($row.GetProperty('publication_generation_id').GetString()) -or
                    !$row.GetProperty('inventory_parity_ok').GetBoolean() -or
                    $row.GetProperty('inventory_parity_reason').GetString() -cne 'ok' -or
                    $row.GetProperty('reconcile_faults').GetInt64() -ne 0 -or
                    $row.GetProperty('reconcile_parked_fills_count').GetInt64() -ne 0) {
                    throw "Unmatched publication or inventory fault for $alias"
                }
            }
        }
        $PerfManifestOk = $true
        $PaperClosed = $closed
    } catch {
        $PerfManifestOk = $false
    }
}
Record-Gate -Name "paper_farm_preflight" `
    -Passed ($PaperPreflightOk -and $PerfManifestOk) -Closed:$PaperClosed `
    -Detail "preflight=$PaperPreflightOk manifest_safe=$PerfManifestOk output=$PaperPreflightOut" `
    -Meta @{
        preflight_ok      = $PaperPreflightOk
        perf_manifest_ok  = $PerfManifestOk
        perf_manifest     = $PerfManifestPath
    }

# 13. OmniRoute local router (:20128) & OAuth account pool readiness
$OmniUrl = "http://127.0.0.1:20128/api/health"
$OmniHealthy = $false
try {
    $omniResp = Invoke-WebRequest -Uri $OmniUrl -TimeoutSec 3 -UseBasicParsing -ErrorAction Stop
    $omniBody = $omniResp.Content | ConvertFrom-Json -NoEnumerate
    $OmniHealthy = ($omniResp.StatusCode -eq 200 -and (Test-OmniHealthReply $omniBody))
} catch {
    $OmniHealthy = $false
}
if (-not $OmniHealthy -and $Reconcile) {
    Write-InfoLine -Tag "RECONCILE" -Message "Starting OmniRoute daemon hidden (:20128)..."
    $nodeExe = Join-Path $env:LOCALAPPDATA "mise\installs\node\global\node.exe"
    $omniMjs = Get-ChildItem (Join-Path $env:LOCALAPPDATA "mise\installs\node") -Filter "omniroute.mjs" -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty FullName
    $startOk = $false
    if ((Test-Path -LiteralPath $nodeExe) -and $omniMjs) {
        Start-Process -FilePath $nodeExe -ArgumentList @($omniMjs, "serve", "--no-open", "--no-tray") -WindowStyle Hidden | Out-Null
        $startOk = $true
    } elseif (Get-Command omniroute -ErrorAction SilentlyContinue) {
        Start-Process -FilePath "omniroute" -ArgumentList @("serve", "--daemon", "--no-open", "--no-tray") -WindowStyle Hidden | Out-Null
        $startOk = $true
    }
    if ($startOk) {
        for ($i = 1; $i -le 10; $i++) {
            Start-Sleep -Seconds 1
            try {
                $omniResp2 = Invoke-WebRequest -Uri $OmniUrl -TimeoutSec 2 -UseBasicParsing -ErrorAction Stop
                $omniBody2 = $omniResp2.Content | ConvertFrom-Json -NoEnumerate
                if ($omniResp2.StatusCode -eq 200 -and (Test-OmniHealthReply $omniBody2)) {
                    $OmniHealthy = $true
                    break
                }
            } catch {
                $OmniHealthy = $false
            }
        }
    }
    $ReconcileActions.Add([ordered]@{
        action = "omniroute_start"
        ok     = $OmniHealthy
        detail = if ($OmniHealthy) { "http://127.0.0.1:20128/api/health ok" } else { "failed to start :20128" }
    })
}

$OmniDbPath = Join-Path $env:USERPROFILE ".omniroute\storage.sqlite"
$OmniAutostartVbs = Test-Path -LiteralPath (Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs\Startup\OmniRoute.vbs")
$VenvPy = Join-Path $RepoRoot ".venv\Scripts\python.exe"
# The count stays $null until it is measured, and $OmniConnUnknown says why it was not. A count
# that cannot be read is not a zero: a checkout reached through the WSL share may hold no
# Windows venv, and then the gate has measured nothing.
$OmniConnActive = $null
$OmniConnUnknown = @(
    if (-not (Test-Path -LiteralPath $VenvPy)) { "venv_python_missing" }
    if (-not (Test-Path -LiteralPath $OmniDbPath)) { "storage_missing" }
) -join "+"
if ($OmniConnUnknown -eq "") {
    try {
        $cntOut = & $VenvPy -c "import sqlite3,sys; c=sqlite3.connect(sys.argv[1]); print(c.execute('SELECT count(*) FROM provider_connections WHERE is_active=1').fetchone()[0])" $OmniDbPath 2>$null
        $cntExit = $LASTEXITCODE
        $cntText = "$cntOut".Trim()
        if ($cntExit -ne 0) {
            $OmniConnUnknown = "count_exit_$cntExit"
        } elseif ($cntText -notmatch '^\d+$') {
            $OmniConnUnknown = "count_unparsable"
        } else {
            $OmniConnActive = [int]$cntText
        }
    } catch {
        $OmniConnUnknown = "count_exception: $($_.Exception.Message)"
    }
}
$OmniConnMeasured = ($null -ne $OmniConnActive)
$OmniConnText = if ($OmniConnMeasured) { "$OmniConnActive" } else { "unknown($OmniConnUnknown)" }
# PASS needs health ok and a measured count of 1 or more. Health ok with an unread count is a
# blocking UNKNOWN. Health not ok, or a measured zero, is a FAIL.
Record-Gate -Name "omniroute_local_router" `
    -Passed ($OmniHealthy -and $OmniConnMeasured -and $OmniConnActive -ge 1) `
    -Unknown:($OmniHealthy -and -not $OmniConnMeasured) `
    -Detail "health=$OmniHealthy active_oauth_connections=$OmniConnText autostart_vbs=$OmniAutostartVbs" `
    -Meta @{
        url                       = $OmniUrl
        healthy                   = $OmniHealthy
        active_oauth_connections  = $OmniConnActive
        count_unknown_reason      = $OmniConnUnknown
        autostart_vbs_present     = $OmniAutostartVbs
    }

# 14. Orca native multi-account readiness & zero global API-key CLI override
$OrcaAccountsOk = $false
$ClaudeAccountsCount = 0
$CodexAccountsCount = 0
$ClaudeModelUnrestricted = $false
$LeakedGlobalAuthVars = [System.Collections.Generic.List[string]]::new()
foreach ($gk in @("ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL", "OPENAI_API_KEY", "OPENAI_BASE_URL", "GEMINI_API_KEY")) {
    foreach ($sc in @("User", "Machine", "Process")) {
        $gv = [Environment]::GetEnvironmentVariable($gk, $sc)
        if (-not [string]::IsNullOrWhiteSpace($gv)) {
            $LeakedGlobalAuthVars.Add("${sc}:$gk")
        }
    }
}
$WinClaudeSettings = Join-Path $env:USERPROFILE ".claude\settings.json"
if (Test-Path -LiteralPath $WinClaudeSettings) {
    try {
        $cs = Get-Content -LiteralPath $WinClaudeSettings -Raw -Encoding UTF8 | ConvertFrom-Json
        $ClaudeModelUnrestricted = (-not ($cs.PSObject.Properties.Name -contains "availableModels"))
    } catch {
        $ClaudeModelUnrestricted = $false
    }
}
if (Get-Command orca -ErrorAction SilentlyContinue) {
    try {
        $orcaRaw = (& orca account list --json 2>&1) -join "`n"
        if ($LASTEXITCODE -eq 0) {
            $orcaDoc = $orcaRaw | ConvertFrom-Json
            if ($orcaDoc.ok -eq $true) {
                $ClaudeAccountsCount = @($orcaDoc.result.claude.accounts).Count
                $CodexAccountsCount = @($orcaDoc.result.codex.accounts).Count
                $OrcaAccountsOk = ($ClaudeAccountsCount -ge 1 -and $CodexAccountsCount -ge 1 -and $LeakedGlobalAuthVars.Count -eq 0 -and $ClaudeModelUnrestricted)
            }
        }
    } catch {
        $OrcaAccountsOk = $false
    }
}
Record-Gate -Name "orca_multi_account_readiness" `
    -Passed $OrcaAccountsOk `
    -Detail "claude_oauth=$ClaudeAccountsCount codex_oauth=$CodexAccountsCount model_unrestricted=$ClaudeModelUnrestricted leaked_global_keys=$($LeakedGlobalAuthVars.Count)" `
    -Meta @{
        claude_oauth_accounts     = $ClaudeAccountsCount
        codex_oauth_accounts      = $CodexAccountsCount
        claude_model_unrestricted = $ClaudeModelUnrestricted
        leaked_global_auth_vars   = @($LeakedGlobalAuthVars)
    }

# Owner backup gate: fail closed on a missing, stale or unverified ext4 restic receipt.
Invoke-ResticBackupGate

# Build & atomically write workstation_preflight_resume_manifest.json
$GatesPassed = @($Gates.Values | Where-Object { $_.ok }).Count
$GatesTotal = $Gates.Count
$PaperClosed = $Gates.Contains('paper_farm_preflight') -and $null -eq $Gates['paper_farm_preflight'].ok
$VerdictInfo = Resolve-PreflightVerdict -FailureCount $Failures.Count -GatesTotal $GatesTotal -CandidateLanes $CandidateLanes -PaperClosed:$PaperClosed
$AllPassed = $VerdictInfo.Passed
$Verdict = $VerdictInfo.Verdict
$ReadyLanes = $VerdictInfo.ReadyLanes

$ManifestObj = [ordered]@{
    schema_version                = "tier0.workstation-preflight-resume.v1"
    generated_at_utc              = [datetimeoffset]::UtcNow.ToString("o")
    platform                      = "windows"
    repo_root                     = $RepoRoot
    data_root                     = $DataRoot
    manifest_path                 = $ManifestPath
    reconcile_requested           = [bool]$Reconcile
    clean_legacy_locked_requested = [bool]$CleanLegacyLocked
    verdict                       = $Verdict
    passed                        = $AllPassed
    live_execution_enabled        = $false
    paper_only                    = $true
    gates_passed                  = $GatesPassed
    gates_total                   = $GatesTotal
    ready_lanes                   = $ReadyLanes
    portals_healthy               = $HealthyPortals
    portals_total                 = $PortalResults.Count
    portals                       = $PortalResults
    extended_portals_healthy      = $HealthyExtendedPortals
    extended_portals_total        = $ExtendedPortalResults.Count
    extended_portals              = $ExtendedPortalResults
    reconcile_actions             = @($ReconcileActions)
    failures                      = @($Failures)
    gates                         = $Gates
}

$manifestJson = ($ManifestObj | ConvertTo-Json -Depth 8) + "`n"
$manifestParent = Split-Path -Parent $ManifestPath
if (-not (Test-Path -LiteralPath $manifestParent)) {
    New-Item -ItemType Directory -Path $manifestParent -Force | Out-Null
}
$tmpPath = "$ManifestPath.tmp.$PID.$([guid]::NewGuid().ToString('N'))"
try {
    $utf8NoBom = [System.Text.UTF8Encoding]::new($false)
    [System.IO.File]::WriteAllText($tmpPath, $manifestJson, $utf8NoBom)
    [System.IO.File]::Move($tmpPath, $ManifestPath, $true)
} finally {
    if (Test-Path -LiteralPath $tmpPath) {
        Remove-Item -LiteralPath $tmpPath -Force -ErrorAction SilentlyContinue
    }
}

if ($Json) {
    Write-Output $manifestJson.TrimEnd()
} else {
    $vColor = if ($AllPassed) { "Green" } else { "Red" }
    Write-Host ("[VERDICT: {0}] Workstation Preflight & Resume ({1}/{2} gates, {3}/15 portals, lanes={4}) -> {5}" -f `
        $Verdict, $GatesPassed, $GatesTotal, $HealthyPortals, $VerdictInfo.ReadyLanesCsv, $ManifestPath) -ForegroundColor $vColor
}

if (-not $AllPassed) {
    if ($Verdict -eq "CLOSED") { exit 0 }
    exit 1
}
exit 0
