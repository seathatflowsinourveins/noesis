#Requires -Version 7.0
<#
.SYNOPSIS
    Tier-0 SOTA TradingView Operator Console (display-only, semi_auto_confirmed=$false).
.DESCRIPTION
    PowerShell helpers for Pine v6 clipboard staging, Order Preset cards,
    Half-Auto extreme-mover order tickets, watchlist generation, and offline validation
    (zero CDP, zero live ports).
#>

$script:Tier0RepoRoot = Split-Path -Parent $PSScriptRoot
$script:Tier0Py       = Join-Path $script:Tier0RepoRoot '.venv\Scripts\python.exe'
$script:Tier0PyMode   = $null
$script:Tier0Manifest = if ($env:TIER0_DATA_ROOT) { Join-Path $env:TIER0_DATA_ROOT 'manifests' } else { 'Z:\sota-data\manifests' }
$script:Tier0PackDir  = Join-Path $script:Tier0Manifest 'tv_sota_pack'

function Resolve-Tier0PythonMode {
    if ($script:Tier0PyMode) { return $script:Tier0PyMode }
    if (Test-Path -LiteralPath $script:Tier0Py -PathType Leaf) {
        & $script:Tier0Py -B -c "import nautilus_trader" *> $null
        if ($LASTEXITCODE -eq 0) {
            $script:Tier0PyMode = 'venv'
            return $script:Tier0PyMode
        }
    }
    if (Get-Command uv -ErrorAction SilentlyContinue) {
        Push-Location $script:Tier0RepoRoot
        try {
            & uv run --no-sync python -B -c "import nautilus_trader" *> $null
            if ($LASTEXITCODE -eq 0) {
                $script:Tier0PyMode = 'uv'
                return $script:Tier0PyMode
            }
        } finally {
            Pop-Location
        }
    }
    throw (
        "Windows .venv at '$script:Tier0Py' is missing 'nautilus_trader' and 'uv run --no-sync python' is unavailable. " +
        "Repair Windows env with 'uv sync --frozen' in '$script:Tier0RepoRoot', or run WSL2 console: " +
        "wsl.exe -d Noesis-SOTA -- bash -lc '`$HOME/noesis/scripts/tv_console.sh <land|tickets|watchlist|ingest-clip|stage|confirm-paper>'"
    )
}

function Invoke-Tier0Python {
    param(
        [Parameter(Mandatory)][string[]]$Arguments,
        [string]$StdinText
    )
    $mode = Resolve-Tier0PythonMode
    $env:PYTHONDONTWRITEBYTECODE = '1'
    $env:PYTHONPATH = Join-Path $script:Tier0RepoRoot 'src'
    if ($mode -eq 'venv') {
        if ($PSBoundParameters.ContainsKey('StdinText')) {
            $StdinText | & $script:Tier0Py @Arguments
        } else {
            & $script:Tier0Py @Arguments
        }
        return
    }
    Push-Location $script:Tier0RepoRoot
    try {
        if ($PSBoundParameters.ContainsKey('StdinText')) {
            $StdinText | & uv run --no-sync python @Arguments
        } else {
            & uv run --no-sync python @Arguments
        }
    } finally {
        Pop-Location
    }
}

function tv-tickets {
    [CmdletBinding()]
    param(
        [string]$ManifestDir = $script:Tier0Manifest,
        [string]$OutDir      = $script:Tier0PackDir,
        [ValidateSet('ALPACA', 'IBKR')][string]$Venue = 'ALPACA',
        [ValidateSet('', 'IBKR_PAPER_4002', 'ALPACA_PAPER_200', 'ALPACA_PAPER_1000', 'IBKR_LIVE_3000', 'ALPACA_LIVE_PRO_LINE_1000', 'ALPACA_LIVE_ELITE_SMART_ROUTER')][string]$VenueProfile = ''
    )
    $tArgs = @('-B', '-m', 'tier0_sota.tv.tickets', '--manifest-dir', $ManifestDir, '--out-dir', $OutDir, '--venue', $Venue)
    if ($VenueProfile) { $tArgs += @('--venue-profile', $VenueProfile) }
    Invoke-Tier0Python -Arguments $tArgs
    if ($LASTEXITCODE -ne 0) { throw "tier0_sota.tv.tickets exited with code $LASTEXITCODE" }
    $mdPath = Join-Path $OutDir 'LIVE_HALF_AUTO_ORDER_TICKETS.md'
    if (Test-Path -LiteralPath $mdPath) { Get-Content -LiteralPath $mdPath -Encoding UTF8 }
}

function tv-handles {
    [CmdletBinding()]
    param([ValidateSet('', 'IBKR_PAPER_4002', 'ALPACA_PAPER_200', 'ALPACA_PAPER_1000')][string]$VenueProfile = '')
    $handleArgs = @('-B', '-m', 'tier0_sota.tv.tickets', '--show-handles')
    if ($VenueProfile) { $handleArgs += @('--venue-profile', $VenueProfile) }
    Invoke-Tier0Python -Arguments $handleArgs
    if ($LASTEXITCODE -ne 0) { throw "tier0_sota.tv.tickets --show-handles exited with code $LASTEXITCODE" }
}

function tv-presets {
    [CmdletBinding()]
    param(
        [string]$OutDir = $script:Tier0PackDir
    )
    $cardsPath = Join-Path $OutDir 'TV_ORDER_PRESET_CARDS.md'
    if (-not (Test-Path -LiteralPath $cardsPath)) {
        tv-tickets -OutDir $OutDir | Out-Null
    }
    if (Test-Path -LiteralPath $cardsPath) {
        Get-Content -LiteralPath $cardsPath -Encoding UTF8
    }
}

function tv-layout {
    [CmdletBinding()]
    param(
        [string]$OutDir = $script:Tier0PackDir
    )
    $quickPath = Join-Path $OutDir 'TV_LAYOUT_AND_PRESET_QUICKSTART.md'
    if (-not (Test-Path -LiteralPath $quickPath)) {
        tv-tickets -OutDir $OutDir | Out-Null
    }
    if (Test-Path -LiteralPath $quickPath) {
        Write-Host "[TV] Local guide only. Verify the two panes and study alerts in Supercharts."
        Get-Content -LiteralPath $quickPath -Encoding UTF8
    }
}

function tv-mcp-status {
    [CmdletBinding()]
    param()
    Invoke-Tier0Python -Arguments @('-B', (Join-Path $script:Tier0RepoRoot 'scripts\nautilus_mcp_server.py'), '--smoke')
    if ($LASTEXITCODE -ne 0) { throw "nautilus_mcp_server --smoke exited with code $LASTEXITCODE" }
    Write-Host "[MCP-TV-OFFICIAL] https://mcp.tradingview.com/mcp (personal OAuth 2.1) auth=unverified layout=unverified alerts=unverified" -ForegroundColor Cyan
    Write-Host "[MCP-PINE-LOCAL] pinescript-mcp==0.7.7 offline catalog only. Verify study alerts and layout in Supercharts." -ForegroundColor Cyan
    Write-Warning "Avoid just pine-ci for offline checks. Its uvx --from pinescript-mcp==0.7.7 fallback can download code. Use uv run --offline --no-sync pytest -q tests/test_tv_pine_v6_and_bridge.py tests/test_zero_self_invention_strategies.py tests/test_wave38_tv_ta14_and_layout_manifest.py tests/test_w61_pine_isticks_guard.py"
}

function Resolve-Tier0PublisherOutDir {
    param([string]$PublisherOutDir)
    $dir = $PublisherOutDir
    if (-not $dir -and $env:TIER0_TV_PUBLISHER_OUT_DIR) { $dir = $env:TIER0_TV_PUBLISHER_OUT_DIR }
    if (-not $dir) { $dir = Join-Path $HOME '.local\state\noesis\tv-publisher\out' }
    if ($dir -match 'tv_sota_pack') {
        throw "Display reads require governed publisher out dir with matching receipts (disjoint from tv_sota_pack): $dir"
    }
    return $dir
}

function Invoke-Tier0DisplayVerify {
    [CmdletBinding()]
    param(
        [string]$PublisherOutDir = '',
        [Parameter(Mandatory)][ValidateSet('--print-payload', '--print-watchlist-path')][string]$PrintFlag
    )
    $rawDir = if ($PublisherOutDir) { $PublisherOutDir } elseif ($env:TIER0_TV_PUBLISHER_OUT_DIR) { $env:TIER0_TV_PUBLISHER_OUT_DIR } else { '' }
    if ($rawDir -and ($rawDir -match 'tv_sota_pack')) {
        throw "Display reads require governed publisher out dir with matching receipts (disjoint from tv_sota_pack): $rawDir"
    }
    if ($IsLinux -or $IsMacOS) {
        $pubDir = Resolve-Tier0PublisherOutDir -PublisherOutDir $PublisherOutDir
        $out = Invoke-Tier0Python -Arguments @('-B', '-m', 'tier0_sota.tv.publisher', 'verify-display', '--out-dir', $pubDir, '--require-available', $PrintFlag)
        if ($LASTEXITCODE -ne 0) { throw "verify_display_bytes() validation failed for publisher out dir '$pubDir'" }
        return $out
    }
    # Native Windows host: tier0-tv-publisher runs in WSL2 Linux with linux-boottime:<boot_id> clock
    # evidence; route display verification through the supported WSL2 Linux reader so two-stage 60s
    # freshness and companion receipt checks remain active fail-closed.
    if (-not (Get-Command wsl.exe -ErrorAction SilentlyContinue)) {
        throw "Native Windows display freshness verification requires the WSL2 Linux reader ('wsl.exe -d Noesis-SOTA'); refusing unverified display read."
    }
    $distro = if ($env:TIER0_WSL_DISTRO) { $env:TIER0_WSL_DISTRO } else { 'Noesis-SOTA' }
    $linuxScript = @'
set -euo pipefail
repo_root="$1"
raw_out="$2"
print_flag="$3"
if [[ -z "$repo_root" ]]; then
  repo_root="$HOME/noesis"
elif [[ "$repo_root" == [A-Za-z]:* || "$repo_root" == ''* ]]; then
  repo_root="$(wslpath -u "$repo_root")"
fi
if [[ -z "$raw_out" ]]; then
  pub_dir="$HOME/.local/state/noesis/tv-publisher/out"
elif [[ "$raw_out" == [A-Za-z]:* || "$raw_out" == ''* ]]; then
  pub_dir="$(wslpath -u "$raw_out")"
else
  pub_dir="$raw_out"
fi
case "$pub_dir" in
  *tv_sota_pack*)
    printf '[ERR] Display reads require governed publisher out dir disjoint from tv_sota_pack: %s
' "$pub_dir" >&2
    exit 1
    ;;
esac
if [[ -x "$repo_root/.venv/bin/python" ]]; then
  py="$repo_root/.venv/bin/python"
elif [[ -x "$HOME/noesis/.venv/bin/python" ]]; then
  py="$HOME/noesis/.venv/bin/python"
else
  py="python3"
fi
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$repo_root/src" "$py" -B -m tier0_sota.tv.publisher verify-display --out-dir "$pub_dir" --require-available "$print_flag"
'@
    $linuxCmd = ($linuxScript -replace "`r`n", "`n")
    $out = & wsl.exe -d $distro -- bash -lc $linuxCmd _ $script:Tier0RepoRoot $rawDir $PrintFlag
    if ($LASTEXITCODE -ne 0) {
        $label = if ($rawDir) { $rawDir } else { "WSL2($distro):~/.local/state/noesis/tv-publisher/out" }
        throw "WSL2 verify_display_bytes() validation failed for publisher out dir '$label'"
    }
    return $out
}

function tv-watchlist-payload {
    [CmdletBinding()]
    param(
        [string]$PublisherOutDir = ''
    )
    # Validate all four retained display artifacts, receipts, availability, and 60s freshness fail-closed.
    Invoke-Tier0DisplayVerify -PublisherOutDir $PublisherOutDir -PrintFlag '--print-payload'
}

function tv-sync-pine {
    [CmdletBinding()]
    param(
        [string]$OutDir = $script:Tier0PackDir
    )
    $pineDir = Join-Path $script:Tier0RepoRoot 'pine'
    Invoke-Tier0Python -Arguments @('-B', '-m', 'tier0_sota.tv.tickets', '--sync-pine', $pineDir, '--out-dir', $OutDir)
    if ($LASTEXITCODE -ne 0) { throw "Pine sync failed for $OutDir (exit $LASTEXITCODE)" }
}

function tv-copy-pure-upstream {
    $path = Join-Path $script:Tier0RepoRoot 'pine\pure_upstream\tier0_pure_upstream_sota_24x5.pine'
    try { Get-Content -Raw -LiteralPath $path -Encoding UTF8 -ErrorAction Stop | Set-Clipboard -ErrorAction Stop }
    catch { throw "Copy failed. Open $path manually. $_" }
    Write-Host "[OK] Copied $path to clipboard -> paste in TradingView Pine Editor (Pane 0 <150L companion)." -ForegroundColor Green
}

function tv-copy-watchlist {
    [CmdletBinding()]
    param(
        [string]$PublisherOutDir = ''
    )
    # Fail-closed receipt, availability, and 60s freshness check strictly before clipboard copy.
    $watchPath = (Invoke-Tier0DisplayVerify -PublisherOutDir $PublisherOutDir -PrintFlag '--print-watchlist-path' | Select-Object -Last 1)
    if ([string]::IsNullOrWhiteSpace($watchPath)) {
        throw "verify_display_bytes() returned an empty watchlist path; clipboard untouched."
    }
    $clipPath = $watchPath.Trim()
    if (-not ($IsLinux -or $IsMacOS)) {
        $distro = if ($env:TIER0_WSL_DISTRO) { $env:TIER0_WSL_DISTRO } else { 'Noesis-SOTA' }
        $winPath = (& wsl.exe -d $distro -- wslpath -w $clipPath | Select-Object -Last 1)
        if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($winPath)) {
            throw "Failed to convert verified WSL2 watchlist path '$clipPath' via wslpath -w; clipboard untouched."
        }
        $clipPath = $winPath.Trim()
    }
    try { $clipPath | Set-Clipboard -ErrorAction Stop }
    catch { throw "Copy failed. Open $clipPath manually. $_" }
    Write-Host "[OK] Verified display receipts via verify_display_bytes() and copied watchlist path: $clipPath" -ForegroundColor Green
    Write-Host "[TV] TradingView -> Watchlist menu (...) -> Import list... -> Ctrl+V -> Open" -ForegroundColor Yellow
}

function tv-ingest {
    [CmdletBinding()]
    param(
        [string]$File,
        [switch]$Clipboard,
        [ValidateSet('IBKR', 'ALPACA')][string]$Venue = 'IBKR',
        [string]$StagedPath    = (Join-Path $script:Tier0PackDir 'staged_tv_presets.json'),
        [string]$WatchlistPath = (Join-Path $script:Tier0Manifest 'live_whole_market_movers_manifest.json')
    )
    $bridgeArgs = @('-B', '-m', 'tier0_sota.tv.bridge', '--staged-path', $StagedPath, '--watchlist-path', $WatchlistPath, '--venue', $Venue)
    if ($Clipboard -or -not $File) {
        $raw = Get-Clipboard -Raw
        if ([string]::IsNullOrWhiteSpace($raw)) { throw 'Clipboard is empty; pass -File or copy alert JSON first.' }
        $bridgeArgs += '--ingest-stdin'
        $res = Invoke-Tier0Python -Arguments $bridgeArgs -StdinText $raw
    } else {
        $bridgeArgs += @('--ingest-file', $File)
        $res = Invoke-Tier0Python -Arguments $bridgeArgs
    }
    if ($LASTEXITCODE -ne 0) { throw 'tv.bridge validation failed' }
    $res
    Write-Host "[OK] Stored for display only. Nothing was staged." -ForegroundColor Green
}

function tv-show {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)][string]$Symbol,
        [ValidateSet('BUY', 'SELL')][string]$Side = 'BUY',
        [Parameter(Mandatory)][string]$Price,
        [Parameter(Mandatory)][string]$StopPrice,
        [string]$NatrPct = '0.012',
        [ValidateSet('IBKR', 'ALPACA')][string]$Venue = 'IBKR',
        [ValidateSet('', 'IBKR_PAPER_4002', 'ALPACA_PAPER_200', 'ALPACA_PAPER_1000', 'IBKR_LIVE_3000', 'ALPACA_LIVE_PRO_LINE_1000', 'ALPACA_LIVE_ELITE_SMART_ROUTER')][string]$VenueProfile = '',
        [string]$StagedPath    = (Join-Path $script:Tier0PackDir 'staged_tv_presets.json'),
        [string]$WatchlistPath = (Join-Path $script:Tier0Manifest 'live_whole_market_movers_manifest.json')
    )
    $sym = $Symbol.Trim().ToUpperInvariant()
    $pyCode = @'
import json, sys, time
from decimal import Decimal
from tier0_sota.engine import (
    classify_us_equity_session_et,
    get_session_protection_profile,
    select_pooled_trailing_schedule,
)
sym, side, price, stop, natr_pct, venue, *profile = sys.argv[1:]
now_ms = (int(time.time()) // 60) * 60_000
sess = classify_us_equity_session_et(now_ms * 1_000_000)
if sess == 'CLOSED':
    raise SystemExit('Refused tv-show: XNYS 24/5 market session is CLOSED')
natr = Decimal(natr_pct)
sched, profiles = select_pooled_trailing_schedule(natr)
prof = get_session_protection_profile(sess, profiles)
payload = {
    'schema_version': 'tier0.tv-alert.v1',
    'symbol': sym,
    'ts_utc_ms': now_ms,
    'bar_confirmed': True,
    'side': side,
    'qty': 1,
    'venue': venue,
    'session': sess,
    'order_type': prof.order_mode,
    'trigger_price': price,
    'stop_price': stop,
    'limit_collar_bps': int(prof.limit_collar_bps),
    'trailing_schedule': sched,
    'natr_pct': natr_pct,
    'auto_reverse': True,
    'auto_reentry': True,
    'reentry_cooldown_secs': 60,
    'strategy_id': 'SignalExecutionStrategy',
    'semi_auto_confirmed': False,
    'script_kind': 'indicator',
    'data_source': 'tradingview_pine_v6',
}
if profile:
    payload['venue_profile'] = profile[0]
print(json.dumps(payload))
'@
    $pyArgs = @('-B', '-c', $pyCode, $sym, $Side, [string]$Price, [string]$StopPrice, [string]$NatrPct, $Venue)
    if ($VenueProfile) { $pyArgs += $VenueProfile }
    $raw = Invoke-Tier0Python -Arguments $pyArgs
    if ($LASTEXITCODE -ne 0) { throw 'Failed to compose display alert JSON' }
    $bridgeArgs = @('-B', '-m', 'tier0_sota.tv.bridge', '--ingest-stdin', '--staged-path', $StagedPath, '--watchlist-path', $WatchlistPath, '--venue', $Venue)
    $res = Invoke-Tier0Python -Arguments $bridgeArgs -StdinText $raw
    if ($LASTEXITCODE -ne 0) { throw 'tv.bridge validation failed' }
    $res
    Write-Host "[OK] Stored for display only. Nothing was staged." -ForegroundColor Green
}

function tv-prune-stale {
    [CmdletBinding()]
    param(
        [string]$ManifestDir = $script:Tier0Manifest,
        [string]$StagedPath  = (Join-Path $script:Tier0PackDir 'staged_tv_presets.json')
    )
    Invoke-Tier0Python -Arguments @('-B', '-m', 'tier0_sota.tv.bridge', '--prune-stale', '--staged-path', $StagedPath, '--manifest-dir', $ManifestDir)
    if ($LASTEXITCODE -ne 0) { throw "tier0_sota.tv.bridge --prune-stale exited with code $LASTEXITCODE" }
}

function tv-audit {
    [CmdletBinding()]
    param(
        [string]$OutDir = $script:Tier0PackDir
    )
    $auditPath = Join-Path $OutDir 'tv_half_auto_audit.duckdb'
    $pyCode = 'import json, sys; from pathlib import Path; from tier0_sota.tv.bridge import load_tv_audit_summary; print(json.dumps(load_tv_audit_summary(Path(sys.argv[1])), indent=2))'
    Invoke-Tier0Python -Arguments @('-B', '-c', $pyCode, $auditPath)
    if ($LASTEXITCODE -ne 0) { throw "tier0_sota.tv.bridge load_tv_audit_summary exited with code $LASTEXITCODE" }
}

function tv-preset-setup {
    [CmdletBinding()]
    param(
        [string]$ManifestDir = $script:Tier0Manifest,
        [string]$OutDir      = $script:Tier0PackDir,
        [ValidateSet('ALPACA', 'IBKR')][string]$Venue = 'ALPACA',
        [ValidateSet('', 'IBKR_PAPER_4002', 'ALPACA_PAPER_200', 'ALPACA_PAPER_1000')][string]$VenueProfile = 'ALPACA_PAPER_1000',
        [ValidateRange(1, 10)][int]$MaxStage = 3,
        [switch]$PruneOnly
    )
    if ($PruneOnly) {
        tv-prune-stale -ManifestDir $ManifestDir -StagedPath (Join-Path $OutDir 'staged_tv_presets.json')
        return
    }
    $effVp = if ($Venue -eq 'IBKR' -and $VenueProfile -eq 'ALPACA_PAPER_1000') { 'IBKR_PAPER_4002' } else { $VenueProfile }
    $pArgs = @('-B', '-m', 'tier0_sota.tv.tickets', '--preset-setup', '--manifest-dir', $ManifestDir, '--out-dir', $OutDir, '--venue', $Venue, '--max-stage', "$MaxStage")
    if ($effVp) { $pArgs += @('--venue-profile', $effVp) }
    Invoke-Tier0Python -Arguments $pArgs
    if ($LASTEXITCODE -ne 0) { throw "tier0_sota.tv.tickets --preset-setup exited with code $LASTEXITCODE" }
}

function tv-confirm-paper {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)][ValidatePattern('^[0-9a-fA-F]{16}$')][string]$AlertId,
        [ValidateRange(1, 10000)][int]$Qty = 1,
        [switch]$DryRun,
        [string]$ManifestDir = $script:Tier0Manifest
    )
    $keyFile = if ($env:FNOX_AGE_KEY_FILE) { $env:FNOX_AGE_KEY_FILE } else { [Environment]::GetEnvironmentVariable('FNOX_AGE_KEY_FILE', 'User') }
    if (-not $keyFile) { $keyFile = Join-Path $HOME '.config\fnox\age.txt' }
    if (-not (Get-Command fnox -ErrorAction SilentlyContinue)) { throw 'fnox is required for tv-confirm-paper (--profile paper)' }
    if (-not (Test-Path -LiteralPath $keyFile)) { throw "Missing fnox paper age key: $keyFile" }
    $env:FNOX_AGE_KEY_FILE = $keyFile
    $env:PYTHONDONTWRITEBYTECODE = '1'
    $env:PYTHONPATH = Join-Path $script:Tier0RepoRoot 'src'
    $runnerArgs = @(
        'exec', '--profile', 'paper', '--',
        'uv', 'run', '--no-sync', 'python', '-B', '-m', 'tier0_sota.live.runner',
        '--manifest-dir', $ManifestDir,
        '--confirm-tv-alert', $AlertId.Trim().ToLowerInvariant(),
        '--tv-qty', "$Qty"
    )
    if ($DryRun) { $runnerArgs += '--dry-run' }
    Push-Location $script:Tier0RepoRoot
    try {
        & fnox @runnerArgs
        if ($LASTEXITCODE -ne 0) { throw "tv-confirm-paper exited with code $LASTEXITCODE" }
    } finally {
        Pop-Location
    }
}

function tv-portals {
    foreach ($url in @(
        'http://localhost:11420/',
        'http://127.0.0.1:16900/widgets.json',
        'http://127.0.0.1:13001/',
        'http://127.0.0.1:13000/',
        'http://127.0.0.1:4213/',
        'http://127.0.0.1:18793/tv_sota_pack/'
    )) {
        Start-Process $url
    }
    Write-Host "[OK] Opened FINOS (localhost:11420), OpenBB (:16900), Grafana (:13001), Dagster (:13000), DuckDB UI (:4213), TV Pack (:18793/tv_sota_pack/)." -ForegroundColor Green
}

function tv-land {
    [CmdletBinding()]
    param(
        [string]$ManifestDir = $script:Tier0Manifest,
        [string]$OutDir      = $script:Tier0PackDir,
        [ValidateSet('ALPACA', 'IBKR')][string]$Venue = 'ALPACA',
        [ValidateSet('', 'IBKR_PAPER_4002', 'ALPACA_PAPER_200', 'ALPACA_PAPER_1000', 'IBKR_LIVE_3000', 'ALPACA_LIVE_PRO_LINE_1000', 'ALPACA_LIVE_ELITE_SMART_ROUTER')][string]$VenueProfile = ''
    )
    tv-tickets -ManifestDir $ManifestDir -OutDir $OutDir -Venue $Venue -VenueProfile $VenueProfile
    tv-sync-pine -OutDir $OutDir
    tv-copy-pure-upstream
    if (Test-Path -LiteralPath $OutDir) {
        Start-Process $OutDir
    }
    Write-Host "[TV-LAND] Local chart checklist (display-only, qty=1, semi_auto_confirmed=false)" -ForegroundColor Cyan
    Write-Host "  1. Pine Editor Ctrl+V -> Save (pure_upstream\tier0_pure_upstream_sota_24x5.pine is on your clipboard; NOT the watchlist path)" -ForegroundColor Yellow
    Write-Host "  2. Institutional 2-Pane: Pane 0 (VWAP, Right SVP<=20%, Vol) + Pane 1 (Volume delta ONLY; Technicals/RelVol DataWindow-only)" -ForegroundColor Yellow
    Write-Host "  3. Obtain the private governed display pair and verify both receipts before import." -ForegroundColor Yellow
    Write-Host "  4. Check the saved layout and study alerts in Supercharts. Leave webhooks off. Local limits do not prove broker entitlement." -ForegroundColor DarkCyan
}

function tv-e2e {
    [CmdletBinding()]
    param(
        [string]$ManifestDir = $script:Tier0Manifest,
        [string]$OutDir      = $script:Tier0PackDir,
        [ValidateSet('ALPACA', 'IBKR')][string]$Venue = 'ALPACA',
        [ValidateSet('', 'IBKR_PAPER_4002', 'ALPACA_PAPER_200', 'ALPACA_PAPER_1000')][string]$VenueProfile = '',
        [switch]$SkipLiveScan,
        [switch]$SkipTests
    )
    if (-not $VenueProfile -and $env:TIER0_VENUE_PROFILE) {
        $VenueProfile = $env:TIER0_VENUE_PROFILE
    }
    $previousRpm = $env:TIER0_ALPACA_RPM
    Push-Location $script:Tier0RepoRoot
    try {
        if ($VenueProfile -in @('ALPACA_PAPER_200', 'ALPACA_PAPER_1000')) {
            $env:TIER0_ALPACA_RPM = $VenueProfile.Split('_')[-1]
        }
        if (-not $SkipLiveScan) {
            $keyFile = if ($env:FNOX_AGE_KEY_FILE) { $env:FNOX_AGE_KEY_FILE } else { [Environment]::GetEnvironmentVariable('FNOX_AGE_KEY_FILE', 'User') }
            if (-not $keyFile) { $keyFile = Join-Path $HOME '.config\fnox\age.txt' }
            if ((Get-Command fnox -ErrorAction SilentlyContinue) -and (Test-Path -LiteralPath $keyFile)) {
                $env:FNOX_AGE_KEY_FILE = $keyFile
                $env:PYTHONDONTWRITEBYTECODE = '1'
                $env:PYTHONPATH = Join-Path $script:Tier0RepoRoot 'src'
                Write-Host "[TV-E2E] Running authenticated Paper Farm observation scan (--profile paper)..." -ForegroundColor Cyan
                & fnox exec --profile paper -- uv run --no-sync python -B -m tier0_sota.live.runner --observe --manifest-dir $ManifestDir
                if ($LASTEXITCODE -ne 0) {
                    throw "[VERDICT: FAILED] Paper observation scan exited with code $LASTEXITCODE"
                }
            } else {
                $SkipLiveScan = $true
                Write-Host "[INFO] Paper observation unavailable. Using local manifests only." -ForegroundColor DarkCyan
            }
        }
        tv-tickets -ManifestDir $ManifestDir -OutDir $OutDir -Venue $Venue -VenueProfile $VenueProfile | Out-Null
        tv-sync-pine -OutDir $OutDir
        tv-handles -VenueProfile $VenueProfile | Out-Null
        if (-not $SkipTests) {
            Invoke-Tier0Python -Arguments @('-m', 'ruff', 'check', 'src/tier0_sota/tv', 'tests/test_tv_automation.py')
            if ($LASTEXITCODE -ne 0) { throw 'ruff check failed' }
            Invoke-Tier0Python -Arguments @('-m', 'ty', 'check', 'src/tier0_sota/tv', 'tests/test_tv_automation.py')
            if ($LASTEXITCODE -ne 0) { throw 'ty check failed' }
            Invoke-Tier0Python -Arguments @('-m', 'pytest', '-q', 'tests/test_tv_automation.py')
            if ($LASTEXITCODE -ne 0) { throw 'pytest failed' }
        }
        if ($SkipLiveScan -or $SkipTests) {
            throw "[VERDICT: INCOMPLETE] scan_skipped=$SkipLiveScan tests_skipped=$SkipTests"
        }
        Write-Host "[VERDICT: PASS] Paper observation, local pack, handles, ruff, ty and pytest passed. Cloud state unverified." -ForegroundColor Green
    } finally {
        $env:TIER0_ALPACA_RPM = $previousRpm
        Pop-Location
    }
}

Write-Host "[TV-SOTA] Loaded: tv-land | tv-tickets | tv-presets | tv-preset-setup | tv-prune-stale | tv-audit | tv-layout | tv-watchlist-payload | tv-mcp-status | tv-handles | tv-show | tv-ingest | tv-confirm-paper | tv-sync-pine | tv-copy-pure-upstream | tv-copy-watchlist | tv-portals | tv-e2e" -ForegroundColor Cyan
