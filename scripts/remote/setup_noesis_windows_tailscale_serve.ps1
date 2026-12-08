#Requires -Version 7.0
<#
.SYNOPSIS
    Idempotent Windows Tailscale Serve configuration for Noesis dual-machine control plane (ADR-0034, Item 701).
.DESCRIPTION
    Exposes all 14 active Noesis mirrored WSL2 loopback services strictly over the private Tailscale tailnet
    via `tailscale serve --bg` with a strict +10000 external-vs-internal loopback port separation
    (0 port overlap so Windows tailscaled never collides with WSL2 loopback listeners on boot or restart):
      - TCP external -> dedicated WSL2 +10000 loopback targets (2 endpoints):
        2222  -> 12222 (WSL2 loopback-only OpenSSH / ssh.socket)
        6768  -> 16768 (WSL2 headless Linux Orca Server)
      - HTTPS external -> dedicated WSL2 +10000 loopback targets (12 endpoints):
        8793  -> 18793 (Caddy tearsheets)
        5000  -> 15000 (MLflow)
        8080  -> 18080 (Optuna Dashboard)
        3000  -> 13000 (Dagster)
        3001  -> 13001 (Grafana)
        8010  -> 18010 (Zensical)
        2718  -> 12718 (Marimo)
        7575  -> 17575 (Inspect View)
        6900  -> 16900 (OpenBB backend)
        1420  -> 11420 (FINOS Workspace frontend)
        9090  -> 19090 (Prometheus)
        8090  -> 18090 (ntfy)
        (Retired/stale Tailscale Serve ports dropped in Item 701:
         - 20128: OmniRoute retired from Tailscale Serve; optional Bifrost :20129 remains deferred without adding
         - 9093:  Alertmanager stays internal loopback :19093 / SSH-tunnel-only
         - 9200:  XERJ stays internal loopback :19200 / SSH-tunnel-only
         CSRF-guarded DuckDB SQL UI :4213, FINOS API :8000, OpenBB ODP :6901,
         and openbb-mcp-513 :16905 remain loopback/SSH-tunnel-only via `ssh -fN noesis-portals`)
    Strictly enforces:
      - Zero port overlap between all 14 Tailscale-served external ports and all 14 WSL2 internal bind ports
      - Zero Tailscale Funnel (public Internet exposure) on any port
      - Zero live/paper broker, VNC, or CDP ports (4001, 4002, 5900, 6080, 7496, 7497, 8796, 8798, 9223) in Tailscale Serve
      - Zero retired/stale (20128, 9093, 9200) or deferred (20129) ports in Tailscale Serve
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

$TcpServePortMap = [ordered]@{
    2222 = 12222
    6768 = 16768
}
$HttpsServePortMap = [ordered]@{
    8793 = 18793
    5000 = 15000
    8080 = 18080
    3000 = 13000
    3001 = 13001
    8010 = 18010
    2718 = 12718
    7575 = 17575
    6900 = 16900
    1420 = 11420
    9090 = 19090
    8090 = 18090
}
$RetiredStaleServePorts = @(20128, 9093, 9200)
$DeferredServePorts = @(20129)
$ForbiddenLiveBrokerPorts = @(4001, 7496, 8798, 8796)
$ForbiddenTailscaleBrokerPorts = @(4001, 4002, 7496, 7497, 8796, 8798)
$ForbiddenTailscaleExcludedPorts = @(4001, 4002, 5900, 6080, 7496, 7497, 8796, 8798, 9223)

$AllServedPorts = @($TcpServePortMap.Keys) + @($HttpsServePortMap.Keys)
$AllInternalBindPorts = @($TcpServePortMap.Values) + @($HttpsServePortMap.Values)

# 1. Fail-closed static sanity: zero excluded broker/VNC/CDP ports, zero stale/deferred ports,
#    and strict +10000 disjointness between all 14 Tailscale-served ports and WSL internal bind ports.
foreach ($p in ($AllServedPorts + $AllInternalBindPorts)) {
    if ($p -in $ForbiddenTailscaleExcludedPorts) {
        throw "FAIL-CLOSED: excluded broker/VNC/CDP port $p must never be configured in Tailscale Serve."
    }
}
foreach ($sp in $AllServedPorts) {
    if ($sp -in $RetiredStaleServePorts) {
        throw "FAIL-CLOSED: retired/stale port $sp must not be configured in Tailscale Serve."
    }
    if ($sp -in $DeferredServePorts) {
        throw "FAIL-CLOSED: deferred port $sp (Bifrost) must not be configured in Tailscale Serve."
    }
}
$OverlappingPorts = @($AllServedPorts | Where-Object { $_ -in $AllInternalBindPorts })
if ($OverlappingPorts.Count -gt 0) {
    throw "FAIL-CLOSED: Tailscale-served and WSL internal bind ports overlap ($($OverlappingPorts -join ',')); +10000 separation violated."
}
foreach ($entry in ($TcpServePortMap.GetEnumerator() + $HttpsServePortMap.GetEnumerator())) {
    $extPort = [int]$entry.Key
    $targetPort = [int]$entry.Value
    if ($targetPort -ne ($extPort + 10000)) {
        throw "FAIL-CLOSED: Tailscale Serve port $extPort targets $targetPort (expected $($extPort + 10000) under +10000 separation)."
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

function Get-TailscaleServeStatus {
    param([string]$ExePath)

    $rawJson = (& $ExePath serve status --json 2>&1) -join "`n"
    if ($LASTEXITCODE -ne 0) {
        throw "tailscale serve status --json failed (exit $LASTEXITCODE): $rawJson"
    }
    if ([string]::IsNullOrWhiteSpace($rawJson)) {
        return [pscustomobject]@{}
    }
    return ($rawJson | ConvertFrom-Json)
}

function Test-TailscaleServeState {
    param([string]$ExePath)

    $status = Get-TailscaleServeStatus -ExePath $ExePath

    # Assert tailscale funnel is OFF on every port.
    if ($status.PSObject.Properties.Name -contains "AllowFunnel" -and $null -ne $status.AllowFunnel) {
        foreach ($prop in $status.AllowFunnel.PSObject.Properties) {
            if ([bool]$prop.Value) {
                throw "FAIL-CLOSED: tailscale funnel is ENABLED on '$($prop.Name)'; public Funnel exposure is forbidden (ADR-0034)."
            }
        }
    }

    # Assert zero broker/VNC/CDP, retired/stale, or deferred ports exposed via TCP or Web Serve handlers.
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

    foreach ($stalePort in ($RetiredStaleServePorts + $DeferredServePorts)) {
        if (([string]$stalePort) -in $tcpKeys) {
            throw "FAIL-CLOSED: retired/deferred port $stalePort is still exposed in Tailscale Serve TCP (remove via 'tailscale serve --tcp=$stalePort off')."
        }
        if (@($webKeys | Where-Object { $_ -match ":${stalePort}$" }).Count -gt 0) {
            throw "FAIL-CLOSED: retired/deferred port $stalePort is still exposed in Tailscale Serve Web (remove via 'tailscale serve --https=$stalePort off')."
        }
    }

    $missingTcp = @()
    foreach ($entry in $TcpServePortMap.GetEnumerator()) {
        $extPort = [int]$entry.Key
        $targetPort = [int]$entry.Value
        $key = [string]$extPort
        if ($key -notin $tcpKeys) {
            $missingTcp += $extPort
            continue
        }
        $fwd = [string]$status.TCP.$key.TCPForward
        $expectedFwd = "127.0.0.1:$targetPort"
        if ($fwd -ne $expectedFwd) {
            throw "FAIL-CLOSED: Tailscale Serve TCP :$extPort forwards to '$fwd' (expected '$expectedFwd')."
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
        ok                       = ($missingTcp.Count -eq 0 -and $missingHttps.Count -eq 0)
        funnel_off               = $true
        broker_ports_zero        = $true
        stale_ports_zero         = $true
        disjoint_port_separation = $true
        tcp_ports_expected       = $TcpServePortMap.Count
        tcp_ports_missing        = $missingTcp
        https_ports_expected     = $HttpsServePortMap.Count
        https_ports_missing      = $missingHttps
    }
}

if ($DryRun) {
    Write-Host "[DRY-RUN] Noesis Windows Tailscale Serve Plan (ADR-0034 / Item 701; 14 endpoints, +10000 disjoint, zero Funnel, zero broker/VNC/CDP/stale ports)" -ForegroundColor Cyan
    foreach ($stalePort in $RetiredStaleServePorts) {
        Write-Host "  [CLEANUP IF PRESENT] tailscale serve --https=$stalePort off  (retired/stale; Bifrost :20129 remains deferred)" -ForegroundColor DarkYellow
    }
    foreach ($entry in $TcpServePortMap.GetEnumerator()) {
        $extPort = [int]$entry.Key
        $targetPort = [int]$entry.Value
        Write-Host "  tailscale serve --bg --tcp=$extPort tcp://127.0.0.1:$targetPort" -ForegroundColor Gray
    }
    foreach ($entry in $HttpsServePortMap.GetEnumerator()) {
        $extPort = [int]$entry.Key
        $targetPort = [int]$entry.Value
        Write-Host "  tailscale serve --bg --https=$extPort http://127.0.0.1:$targetPort" -ForegroundColor Gray
    }
    Write-Host "  Assert: 0 port overlap across $($AllServedPorts.Count) served ports vs $($AllInternalBindPorts.Count) WSL +10000 bind ports; tailscale funnel OFF; zero excluded broker/VNC/CDP ($($ForbiddenTailscaleExcludedPorts -join ',')) or retired/deferred ($($($RetiredStaleServePorts + $DeferredServePorts) -join ',')) ports" -ForegroundColor Green
    exit 0
}

$ResolvedExe = Resolve-TailscaleBinary -Requested $TailscaleBin

if ($VerifyOnly) {
    $report = Test-TailscaleServeState -ExePath $ResolvedExe
    $report | ConvertTo-Json -Depth 4
    if (-not $report.ok) {
        throw "Tailscale Serve verification FAILED: missing_tcp=$($report.tcp_ports_missing -join ',') missing_https=$($report.https_ports_missing -join ',')"
    }
    Write-Host "[VERDICT: PASS] Tailscale Serve verified ($($TcpServePortMap.Count) TCP + $($HttpsServePortMap.Count) HTTPS = $($AllServedPorts.Count) endpoints, 0 port overlap, stale_dropped=$($RetiredStaleServePorts -join ','), funnel=OFF, broker_ports=0)." -ForegroundColor Green
    exit 0
}

# Remove any stale/retired Tailscale Serve routes if currently published before applying the 14 active endpoints.
$currentStatus = Get-TailscaleServeStatus -ExePath $ResolvedExe
$currentTcpKeys = if ($currentStatus.PSObject.Properties.Name -contains "TCP" -and $null -ne $currentStatus.TCP) {
    @($currentStatus.TCP.PSObject.Properties.Name)
} else {
    @()
}
$currentWebKeys = if ($currentStatus.PSObject.Properties.Name -contains "Web" -and $null -ne $currentStatus.Web) {
    @($currentStatus.Web.PSObject.Properties.Name)
} else {
    @()
}
foreach ($stalePort in $RetiredStaleServePorts) {
    if (([string]$stalePort) -in $currentTcpKeys) {
        Write-Host "[RETIRE TCP] --tcp=$stalePort off" -ForegroundColor Yellow
        & $ResolvedExe serve "--tcp=$stalePort" off
        if ($LASTEXITCODE -ne 0) {
            throw "Failed to disable stale Tailscale Serve TCP :$stalePort (exit $LASTEXITCODE)"
        }
    }
    if (@($currentWebKeys | Where-Object { $_ -match ":${stalePort}$" }).Count -gt 0) {
        Write-Host "[RETIRE HTTPS] --https=$stalePort off" -ForegroundColor Yellow
        & $ResolvedExe serve "--https=$stalePort" off
        if ($LASTEXITCODE -ne 0) {
            throw "Failed to disable stale Tailscale Serve HTTPS :$stalePort (exit $LASTEXITCODE)"
        }
    }
}

foreach ($entry in $TcpServePortMap.GetEnumerator()) {
    $extPort = [int]$entry.Key
    $targetPort = [int]$entry.Value
    Write-Host "[SERVE TCP] --tcp=$extPort -> tcp://127.0.0.1:$targetPort" -ForegroundColor Cyan
    & $ResolvedExe serve --bg "--tcp=$extPort" "tcp://127.0.0.1:$targetPort"
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to configure Tailscale Serve TCP :$extPort -> :$targetPort (exit $LASTEXITCODE)"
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
Write-Host "[VERDICT: PASS] Noesis Windows Tailscale Serve configured ($($TcpServePortMap.Count) TCP + $($HttpsServePortMap.Count) HTTPS = $($AllServedPorts.Count) endpoints, 0 port overlap, stale_dropped=$($RetiredStaleServePorts -join ','), funnel=OFF, broker_ports=0)." -ForegroundColor Green
