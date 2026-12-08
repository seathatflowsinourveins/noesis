#Requires -Version 7.0
<#
.SYNOPSIS
    Idempotent Windows Tailscale Serve configuration for Noesis dual-machine control plane (ADR-0034).
.DESCRIPTION
    Exposes Noesis mirrored WSL2 loopback services strictly over the private Tailscale tailnet
    via `tailscale serve --bg`:
      - TCP  2222  -> tcp://127.0.0.1:2222  (WSL2 loopback-only OpenSSH)
      - TCP  6768  -> tcp://127.0.0.1:6768  (WSL2 headless Linux Orca Server)
      - HTTPS external -> dedicated WSL2/Windows loopback targets:
        8793  -> 18793 (Caddy tearsheets)
        5000  -> 15000 (MLflow)
        8080  -> 18080 (Optuna Dashboard)
        3000  -> 13000 (Dagster)
        3001  -> 13001 (Grafana)
        8010  -> 18010 (Zensical)
        9200  -> 19200 (Xerj)
        2718  -> 12718 (Marimo)
        20128 -> 20128 (native Windows OmniRoute)
        7575  -> 17575 (Inspect View)
        6900  -> 16900 (OpenBB backend)
        1420  -> 11420 (FINOS Workspace frontend)
        9090  -> 19090 (Prometheus)
        9093  -> 19093 (Alertmanager)
        8090  -> 18090 (ntfy)
        (CSRF-guarded DuckDB SQL UI :4213, FINOS API :8000, OpenBB ODP :6901,
         and openbb-mcp-513 :16905 remain loopback/SSH-tunnel-only via `ssh -fN noesis-portals`)
    Strictly enforces:
      - Zero Tailscale Funnel (public Internet exposure) on any port
      - Zero live/paper broker, VNC, or CDP ports (4001, 4002, 5900, 6080, 7496, 7497, 8796, 8798, 9223) in Tailscale Serve
      - Zero forbidden live broker listeners (4001, 7496, 8798, 8796) on the workstation
      - Supports -VerifyOnly (read-only audit) and -DryRun (print commands without mutating)
#>
[CmdletBinding()]
param(
    [switch]$VerifyOnly,
    [switch]$DryRun,
    [string]$TailscaleBin = "tailscale"
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$TcpServePorts = @(2222, 6768)
$HttpsServePortMap = [ordered]@{
    8793  = 18793
    5000  = 15000
    8080  = 18080
    3000  = 13000
    3001  = 13001
    8010  = 18010
    9200  = 19200
    2718  = 12718
    20128 = 20128
    7575  = 17575
    6900  = 16900
    1420  = 11420
    9090  = 19090
    9093  = 19093
    8090  = 18090
}
$ForbiddenLiveBrokerPorts = @(4001, 7496, 8798, 8796)
$ForbiddenTailscaleBrokerPorts = @(4001, 4002, 7496, 7497, 8796, 8798)
$ForbiddenTailscaleExcludedPorts = @(4001, 4002, 5900, 6080, 7496, 7497, 8796, 8798, 9223)

# 1. Fail-closed static sanity: never allow any broker, VNC, or CDP port into Serve lists.
foreach ($p in ($TcpServePorts + @($HttpsServePortMap.Keys) + @($HttpsServePortMap.Values))) {
    if ($p -in $ForbiddenTailscaleExcludedPorts) {
        throw "FAIL-CLOSED: excluded broker/VNC/CDP port $p must never be configured in Tailscale Serve."
    }
}

# 2. Fail-closed live broker port firewall check on local workstation.
if (Get-Command Get-NetTCPConnection -ErrorAction SilentlyContinue) {
    $liveHits = @(
        Get-NetTCPConnection -ErrorAction SilentlyContinue |
            Where-Object { $_.LocalPort -in $ForbiddenLiveBrokerPorts -or $_.RemotePort -in $ForbiddenLiveBrokerPorts }
    )
    if ($liveHits.Count -gt 0) {
        throw "FAIL-CLOSED: forbidden live broker port detected ($($liveHits.LocalPort -join ','))."
    }
}

function Resolve-TailscaleBinary {
    param([string]$Requested)
    $cmd = Get-Command $Requested -ErrorAction SilentlyContinue
    if ($null -ne $cmd) {
        return $cmd.Source
    }
    $fallback = "C:\Program Files\Tailscale\tailscale.exe"
    if (Test-Path -LiteralPath $fallback) {
        return $fallback
    }
    throw "Tailscale CLI not found (checked '$Requested' and '$fallback')."
}

function Test-TailscaleServeState {
    param([string]$ExePath)

    $rawJson = (& $ExePath serve status --json 2>&1) -join "`n"
    if ($LASTEXITCODE -ne 0) {
        throw "tailscale serve status --json failed (exit $LASTEXITCODE): $rawJson"
    }
    $status = if ([string]::IsNullOrWhiteSpace($rawJson)) { [pscustomobject]@{} } else { $rawJson | ConvertFrom-Json }

    # Assert tailscale funnel is OFF on every port.
    if ($status.PSObject.Properties.Name -contains "AllowFunnel" -and $null -ne $status.AllowFunnel) {
        foreach ($prop in $status.AllowFunnel.PSObject.Properties) {
            if ([bool]$prop.Value) {
                throw "FAIL-CLOSED: tailscale funnel is ENABLED on '$($prop.Name)'; public Funnel exposure is forbidden (ADR-0034)."
            }
        }
    }

    # Assert zero broker ports exposed via TCP or Web Serve handlers.
    $tcpKeys = @()
    if ($status.PSObject.Properties.Name -contains "TCP" -and $null -ne $status.TCP) {
        $tcpKeys = @($status.TCP.PSObject.Properties.Name)
    }
    $webKeys = @()
    if ($status.PSObject.Properties.Name -contains "Web" -and $null -ne $status.Web) {
        $webKeys = @($status.Web.PSObject.Properties.Name)
    }

    foreach ($bp in $ForbiddenTailscaleExcludedPorts) {
        if (([string]$bp) -in $tcpKeys) {
            throw "FAIL-CLOSED: forbidden broker/VNC/CDP port $bp is exposed in Tailscale Serve TCP."
        }
        if (@($webKeys | Where-Object { $_ -match ":${bp}$" }).Count -gt 0) {
            throw "FAIL-CLOSED: forbidden broker/VNC/CDP port $bp is exposed in Tailscale Serve Web."
        }
    }

    $missingTcp = @()
    foreach ($tp in $TcpServePorts) {
        $key = [string]$tp
        if ($key -notin $tcpKeys) {
            $missingTcp += $tp
            continue
        }
        $fwd = [string]$status.TCP.$key.TCPForward
        if ($fwd -ne "127.0.0.1:$tp") {
            throw "FAIL-CLOSED: Tailscale Serve TCP :$tp forwards to '$fwd' (expected '127.0.0.1:$tp')."
        }
    }

    $missingHttps = @()
    foreach ($entry in $HttpsServePortMap.GetEnumerator()) {
        $extPort = [int]$entry.Key
        $targetPort = [int]$entry.Value
        $matched = @($webKeys | Where-Object { $_ -match ":${extPort}$" })
        if ($matched.Count -eq 0) {
            $missingHttps += $extPort
            continue
        }
        $webEntry = $status.Web.($matched[0])
        $proxyTarget = ""
        if ($null -ne $webEntry -and ($webEntry.PSObject.Properties.Name -contains "Handlers")) {
            $rootHandler = $webEntry.Handlers."/"
            if ($null -ne $rootHandler -and ($rootHandler.PSObject.Properties.Name -contains "Proxy")) {
                $proxyTarget = [string]$rootHandler.Proxy
            }
        }
        $expectedProxy = "http://127.0.0.1:$targetPort"
        if ($proxyTarget -ne $expectedProxy) {
            throw "FAIL-CLOSED: Tailscale Serve HTTPS :$extPort proxies to '$proxyTarget' (expected '$expectedProxy')."
        }
    }

    return [ordered]@{
        ok                   = ($missingTcp.Count -eq 0 -and $missingHttps.Count -eq 0)
        funnel_off           = $true
        broker_ports_zero    = $true
        tcp_ports_expected   = $TcpServePorts.Count
        tcp_ports_missing    = $missingTcp
        https_ports_expected = $HttpsServePortMap.Count
        https_ports_missing  = $missingHttps
    }
}

if ($DryRun) {
    Write-Host "[DRY-RUN] Noesis Windows Tailscale Serve Plan (ADR-0034; tailnet-only, zero Funnel, zero broker/VNC/CDP ports)" -ForegroundColor Cyan
    foreach ($tp in $TcpServePorts) {
        Write-Host "  tailscale serve --bg --tcp=$tp tcp://127.0.0.1:$tp" -ForegroundColor Gray
    }
    foreach ($entry in $HttpsServePortMap.GetEnumerator()) {
        $extPort = [int]$entry.Key
        $targetPort = [int]$entry.Value
        Write-Host "  tailscale serve --bg --https=$extPort http://127.0.0.1:$targetPort" -ForegroundColor Gray
    }
    Write-Host "  Assert: tailscale funnel OFF on all ports; zero excluded broker/VNC/CDP ports ($($ForbiddenTailscaleExcludedPorts -join ','))" -ForegroundColor Green
    exit 0
}

$ResolvedExe = Resolve-TailscaleBinary -Requested $TailscaleBin

if ($VerifyOnly) {
    $report = Test-TailscaleServeState -ExePath $ResolvedExe
    $report | ConvertTo-Json -Depth 4
    if (-not $report.ok) {
        throw "Tailscale Serve verification FAILED: missing_tcp=$($report.tcp_ports_missing -join ',') missing_https=$($report.https_ports_missing -join ',')"
    }
    Write-Host "[VERDICT: PASS] Tailscale Serve verified ($($TcpServePorts.Count) TCP + $($HttpsServePortMap.Count) HTTPS, funnel=OFF, broker_ports=0)." -ForegroundColor Green
    exit 0
}

foreach ($tp in $TcpServePorts) {
    Write-Host "[SERVE TCP] --tcp=$tp -> tcp://127.0.0.1:$tp" -ForegroundColor Cyan
    & $ResolvedExe serve --bg "--tcp=$tp" "tcp://127.0.0.1:$tp"
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to configure Tailscale Serve TCP :$tp (exit $LASTEXITCODE)"
    }
}

foreach ($entry in $HttpsServePortMap.GetEnumerator()) {
    $extPort = [int]$entry.Key
    $targetPort = [int]$entry.Value
    Write-Host "[SERVE HTTPS] --https=$extPort -> http://127.0.0.1:$targetPort" -ForegroundColor Cyan
    & $ResolvedExe serve --bg "--https=$extPort" "http://127.0.0.1:$targetPort"
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to configure Tailscale Serve HTTPS :$extPort -> :$targetPort (exit $LASTEXITCODE)"
    }
}

$finalReport = Test-TailscaleServeState -ExePath $ResolvedExe
if (-not $finalReport.ok) {
    throw "Post-apply Tailscale Serve verification FAILED: missing_tcp=$($finalReport.tcp_ports_missing -join ',') missing_https=$($finalReport.https_ports_missing -join ',')"
}
Write-Host "[VERDICT: PASS] Noesis Windows Tailscale Serve configured ($($TcpServePorts.Count) TCP + $($HttpsServePortMap.Count) HTTPS, funnel=OFF, broker_ports=0)." -ForegroundColor Green
