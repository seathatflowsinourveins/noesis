#Requires -Version 7.0
<#
.SYNOPSIS
    Master 12-gate end-to-end verifier for the standalone noesis Zero-Hook Grand-Reset blueprint ($RepoRoot).
.DESCRIPTION
    Checks all 12 master gates:
      1. Zero live broker ports (:4001/:7496/:8798/:8796)
      2. Immutable risk.py SHA-256 (ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847)
      3. ARCHITECTURE_MANIFEST.json across L0..L10 (11 layers) + all declared repository_files on disk
      4. Living MADR 4.0 ADRs (ADR-0001+), CATALOG.md, docs/index.md, zensical.toml, and zensical build --clean --strict
      5. 6/6 stdio MCP parity configs (incl. .pi/mcp.json; zero bash -c wrappers) + scripts/nautilus_mcp_server.py --smoke (12/12 tools)
      6. 15/15 hosted portals HTTP 200 on 127.0.0.1
      7. TradingView Pine v6 balance + JSON schema_v1.json safety invariants
      8. Paper Farm preflight + Z:\sota-data\manifests\paper_farm_live_performance_manifest.json
      9. Zero self-invented hooks (hooks_zero=True) + .claude/mcp-lanes/*.mcp.json + SOTA_STARRED_AND_BEYOND_MANIFEST.json + UPSTREAM_SKILLS_LOCK.json + paper-gatekeeper.md
     10. gitleaks detect --no-git = 0 leaks
     11. uv_lock_zero_yfinance_and_standalone (0 yfinance in uv.lock, 46/46 standalone .claude/skills/, 0 legacy refs in src/docs/pyproject.toml/manifests)
     12. z3_formal_risk_and_inspect_evals (evals/formal_risk_z3.py UNSAT PASS + evals/tier0_inspect_eval.py OK)
#>
[CmdletBinding()]
param(
    [string]$RepoRoot = (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)),
    [string]$ManifestDir = $(if ($env:TIER0_DATA_ROOT) { Join-Path $env:TIER0_DATA_ROOT "manifests" } else { "Z:\sota-data\manifests" }),
    [string]$WslDistro = $(if ($env:TIER0_WSL_DISTRO) { $env:TIER0_WSL_DISTRO } else { 'Noesis-SOTA' }),
    [string]$WslUser = $(if ($env:TIER0_WSL_USER) { $env:TIER0_WSL_USER } else { 'sota' }),
    [string]$VhdxPath = "Z:\WSL\$WslDistro\ext4.vhdx",
    [switch]$Json
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
# Gate results, not the caller's native-error preference, determine the final exit.
$PSNativeCommandUseErrorActionPreference = $false
. (Join-Path $PSScriptRoot '01_disk_z_and_wsl_setup.ps1') -WslDistro $WslDistro -WslUser $WslUser

$ExpectedRiskSha = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
$ExpectedMcps = @("codebase-memory", "xerj", "nautilus-engine", "edgartools")
$ForbiddenLivePorts = @(4001, 7496, 8798, 8796)
$Failures = [System.Collections.Generic.List[string]]::new()
$Results = [ordered]@{}

function Record-Gate {
    param([string]$Name, [bool]$Passed, [string]$Detail)
    $Results[$Name] = [ordered]@{ ok = $Passed; detail = $Detail }
    if (-not $Passed) {
        $Failures.Add("${Name}: $Detail")
    }
    if (-not $Json) {
        $tag = if ($Passed) { "OK" } else { "FAIL" }
        $color = if ($Passed) { "Green" } else { "Red" }
        Write-Host ("[{0}] {1}: {2}" -f $tag, $Name, $Detail) -ForegroundColor $color
    }
}

function Invoke-GateTool([string]$Tool, [string[]]$Arguments, [switch]$Capture) {
    try {
        $output = if ($Capture) { & $Tool @Arguments 2>$null } else { & $Tool @Arguments *> $null }
        return @{ Exit = $LASTEXITCODE; Output = $output }
    } catch { return @{ Exit = 'launch_error'; Output = $null } }
}

function Test-DiskZWslConfig([string]$Path) {
    # Identifiers have already passed the shared reader's ASCII grammar.
    $config = [hashtable]::new([StringComparer]::OrdinalIgnoreCase)
    $owners = [hashtable]::new([StringComparer]::OrdinalIgnoreCase)
    foreach ($key in 'processors','memory','swap','swapFile','dnsTunneling','localhostForwarding') { $owners[$key] = 'wsl2' }
    foreach ($key in 'autoMemoryReclaim','sparseVhd') { $owners[$key] = 'experimental' }
    $section = ''
    foreach ($record in Read-WslConfigRecords @(Read-WslConfigLines $Path)) {
        if ($record.Header) { $section = $record.Header; continue }
        if (-not $record.Key -or -not $owners.ContainsKey($record.Key)) { continue }
        if (-not ([string]::Equals($section, 'wsl2', [StringComparison]::Ordinal) -or
                  [string]::Equals($section, 'experimental', [StringComparison]::Ordinal))) { continue }
        # WSL takes the first occurrence, even when it uses a moved experimental alias.
        $key = $record.Key
        if (-not [string]::Equals($section, $owners[$key], [StringComparison]::Ordinal) -or $config.ContainsKey($key)) { return $false }
        $config[$key] = $record.Value
    }
    return (
        (Test-WslConfigNumber $config['processors'] '\A([1-9][0-9]*)\z' 1024) -and
        (Test-WslConfigNumber $config['memory'] '\A([1-9][0-9]*)GB\z' 65535) -and
        [string]::Equals($config['swap'], '32GB', [StringComparison]::Ordinal) -and
        [string]::Equals($config['swapFile'], 'Z:\WSL\swap\swap.vhdx', [StringComparison]::Ordinal) -and
        [string]::Equals($config['autoMemoryReclaim'], 'gradual', [StringComparison]::Ordinal) -and
        [string]::Equals($config['sparseVhd'], 'true', [StringComparison]::Ordinal) -and
        [string]::Equals($config['dnsTunneling'], 'true', [StringComparison]::Ordinal) -and
        [string]::Equals($config['localhostForwarding'], 'true', [StringComparison]::Ordinal)
    )
}

# 1. Zero live broker ports (fail closed)
$LiveListeners = @(
    Get-NetTCPConnection -ErrorAction SilentlyContinue |
        Where-Object { $_.LocalPort -in $ForbiddenLivePorts -or $_.RemotePort -in $ForbiddenLivePorts }
)
$LiveProbes = @()
foreach ($p in $ForbiddenLivePorts) {
    $c = [System.Net.Sockets.TcpClient]::new()
    try {
        $iar = $c.BeginConnect("127.0.0.1", $p, $null, $null)
        if ($iar.AsyncWaitHandle.WaitOne(250, $false)) {
            $c.EndConnect($iar)
            $LiveProbes += $p
        }
    } catch {
        # Expected closed port
    } finally {
        $c.Dispose()
    }
}
Record-Gate -Name "live_broker_ports_zero" -Passed ($LiveListeners.Count -eq 0 -and $LiveProbes.Count -eq 0) `
    -Detail "listeners=$($LiveListeners.Count) probes=$($LiveProbes.Count)"

# 2. Risk kernel SHA-256
$RiskPath = Join-Path $RepoRoot "src\tier0_sota\risk.py"
$RiskOk = $false
$RiskSha = "missing"
if (Test-Path -LiteralPath $RiskPath) {
    $RiskSha = (Get-FileHash -LiteralPath $RiskPath -Algorithm SHA256).Hash.ToLowerInvariant()
    $RiskOk = ($RiskSha -eq $ExpectedRiskSha)
}
Record-Gate -Name "risk_kernel_sha256" -Passed $RiskOk -Detail $RiskSha

# 3. ARCHITECTURE_MANIFEST.json across L0..L10 (11 layers)
$ArchPath = Join-Path $RepoRoot "ARCHITECTURE_MANIFEST.json"
$ArchOk = $false
$ArchDetail = "missing"
if (Test-Path -LiteralPath $ArchPath) {
    $arch = Get-Content -LiteralPath $ArchPath -Raw -Encoding UTF8 | ConvertFrom-Json
    $layers = @($arch.layers.PSObject.Properties.Name)
    $expectedLayers = @("L0", "L1", "L2", "L3", "L4", "L5", "L6", "L7", "L8", "L9", "L10")
    $missingLayers = @($expectedLayers | Where-Object { $_ -notin $layers })
    $missingFiles = @($arch.repository_files | Where-Object { -not (Test-Path -LiteralPath (Join-Path $RepoRoot $_)) })
    $safetyOk = ($arch.safety_invariants.live_execution_enabled -eq $false -and $arch.safety_invariants.paper_only -eq $true)
    $ArchOk = ($missingLayers.Count -eq 0 -and $missingFiles.Count -eq 0 -and $safetyOk -and $arch.risk_kernel.sha256 -eq $ExpectedRiskSha)
    $ArchDetail = "layers=$($layers.Count)/11 missing_files=$($missingFiles.Count) safety=$safetyOk"
}
Record-Gate -Name "architecture_manifest" -Passed $ArchOk -Detail $ArchDetail

# 4. Living Evolvable ADRs (ADR-0001+) + CATALOG.md + docs/index.md + zensical.toml + zensical build --clean
$AdrDir = Join-Path $RepoRoot "docs\adr"
$AdrFiles = @(Get-ChildItem -LiteralPath $AdrDir -Filter "ADR-*.md" -File -ErrorAction SilentlyContinue | Sort-Object Name)
$AdrsFound = $AdrFiles.Count
$CatalogPath = Join-Path $AdrDir "CATALOG.md"
$CatalogOk = Test-Path -LiteralPath $CatalogPath
$AllCataloged = $false
if ($CatalogOk -and $AdrsFound -ge 1) {
    $CatalogText = Get-Content -LiteralPath $CatalogPath -Raw -Encoding UTF8
    $MissingAdr = @($AdrFiles | Where-Object { $CatalogText -notmatch [regex]::Escape($_.Name) })
    $AllCataloged = ($MissingAdr.Count -eq 0) -and ($CatalogText -match "(?i)sole source of truth")
}
$IndexOk = Test-Path -LiteralPath (Join-Path $RepoRoot "docs\index.md")
$ZensicalTomlOk = Test-Path -LiteralPath (Join-Path $RepoRoot "zensical.toml")
$ZensicalExe = Join-Path $RepoRoot ".venv\Scripts\zensical.exe"
$ZensicalBuildOk = $false
$zensical = @{ Exit = 'missing' }
if ($ZensicalTomlOk -and (Test-Path -LiteralPath $ZensicalExe)) {
    Push-Location $RepoRoot
    try {
        $zensical = Invoke-GateTool $ZensicalExe @('build', '--clean', '--strict')
        $ZensicalBuildOk = ($zensical.Exit -eq 0)
    } finally {
        Pop-Location
    }
}
Record-Gate -Name "adrs_and_zensical" -Passed ($AdrsFound -ge 1 -and $AllCataloged -and $CatalogOk -and $IndexOk -and $ZensicalTomlOk -and $ZensicalBuildOk) `
    -Detail "adrs=$AdrsFound(living) cataloged=$AllCataloged catalog=$CatalogOk index=$IndexOk toml=$ZensicalTomlOk build=$ZensicalBuildOk exit=$($zensical.Exit)"

# 5. 6/6 stdio MCP parity + zero bash -c wrappers + nautilus_mcp_server.py --smoke
$McpOk = $true
$StdioMcpOk = $true
foreach ($spec in @(
    @{ Name = ".mcp.json"; Path = (Join-Path $RepoRoot ".mcp.json"); Key = "mcpServers" },
    @{ Name = ".claude/settings.json"; Path = (Join-Path $RepoRoot ".claude\settings.json"); Key = "mcpServers" },
    @{ Name = ".gemini/settings.json"; Path = (Join-Path $RepoRoot ".gemini\settings.json"); Key = "mcpServers" },
    @{ Name = "opencode.json"; Path = (Join-Path $RepoRoot "opencode.json"); Key = "mcp" },
    @{ Name = ".pi/mcp.json"; Path = (Join-Path $RepoRoot ".pi\mcp.json"); Key = "mcpServers" }
)) {
    if (-not (Test-Path -LiteralPath $spec.Path)) { $McpOk = $false; $StdioMcpOk = $false; continue }
    $rawTxt = Get-Content -LiteralPath $spec.Path -Raw -Encoding UTF8
    if ($rawTxt -match '"bash"') { $StdioMcpOk = $false }
    $obj = $rawTxt | ConvertFrom-Json
    $section = $obj.($spec.Key)
    if ($spec.Name -eq "opencode.json" -and ($section.PSObject.Properties.Name -contains "servers")) {
        $section = $section.servers
    }
    $names = @($section.PSObject.Properties.Name | Sort-Object)
    if (($names -join ",") -ne (($ExpectedMcps | Sort-Object) -join ",")) { $McpOk = $false }
}
$CodexCfg = Join-Path $RepoRoot ".codex\config.toml"
if (Test-Path -LiteralPath $CodexCfg) {
    $cRaw = Get-Content -LiteralPath $CodexCfg -Raw -Encoding UTF8
    if ($cRaw -match 'command\s*=\s*"bash"') { $StdioMcpOk = $false }
    $cMcps = @(
        [regex]::Matches($cRaw, '^\[mcp_servers\.([A-Za-z0-9_-]+)\]', [System.Text.RegularExpressions.RegexOptions]::Multiline) |
            ForEach-Object { $_.Groups[1].Value } | Sort-Object -Unique
    )
    if (($cMcps -join ",") -ne (($ExpectedMcps | Sort-Object) -join ",")) { $McpOk = $false }
} else { $McpOk = $false; $StdioMcpOk = $false }

$VenvPy = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$McpSmokeScript = Join-Path $RepoRoot "scripts\nautilus_mcp_server.py"
$McpSmokeOk = $false
$McpToolsCount = 0
$smoke = @{ Exit = 'missing' }
if ((Test-Path -LiteralPath $VenvPy) -and (Test-Path -LiteralPath $McpSmokeScript)) {
    $smoke = Invoke-GateTool $VenvPy @($McpSmokeScript, '--smoke') -Capture
    if ($smoke.Exit -eq 0) {
        try {
            $smokeJson = ($smoke.Output -join "`n") | ConvertFrom-Json
            $McpSmokeOk = ($smokeJson.ok -eq $true -and $smokeJson.tools_count -eq 12 -and $smokeJson.live_execution_enabled -eq $false)
            $McpToolsCount = [int]$smokeJson.tools_count
        } catch {
            $McpSmokeOk = $false
        }
    }
}
Record-Gate -Name "mcp_parity_and_smoke" -Passed ($McpOk -and $StdioMcpOk -and $McpSmokeOk) `
    -Detail "parity=$McpOk stdio=$StdioMcpOk smoke=$McpSmokeOk tools=$McpToolsCount/12 exit=$($smoke.Exit)"

# 6. 15/15 hosted portals HTTP 200
$PortalUrls = @(
    "http://127.0.0.1:19200/",
    "http://127.0.0.1:18010/",
    "http://127.0.0.1:15000/",
    "http://127.0.0.1:13000/",
    "http://127.0.0.1:18080/",
    "http://127.0.0.1:17575/",
    "http://127.0.0.1:19090/",
    "http://127.0.0.1:13001/",
    "http://127.0.0.1:9464/metrics",
    "http://127.0.0.1:18793/",
    "http://127.0.0.1:11420/",
    "http://127.0.0.1:8000/health",
    "http://127.0.0.1:16900/",
    "http://127.0.0.1:4213/",
    "http://127.0.0.1:13133/"
)
$PortalsUp = 0
$ZensicalCanonicalOk = $false
foreach ($u in $PortalUrls) {
    try {
        $resp = Invoke-WebRequest -Uri $u -TimeoutSec 2 -UseBasicParsing -ErrorAction Stop
        if ($resp.StatusCode -ge 200 -and $resp.StatusCode -lt 400) {
            $PortalsUp++
            if ($u -eq "http://127.0.0.1:18010/") {
                $body = [string]$resp.Content
                $ZensicalCanonicalOk = (
                    ($body -match "noesis") -and
                    ($body -notmatch "UNIFIED_ECOSYSTEM_INVENTORY") -and
                    ($body -notmatch "643\+48 Starred Atlas")
                )
            }
        }
    } catch {
        # Count stays unchanged
    }
}
Record-Gate -Name "hosted_portals_15" -Passed ($PortalsUp -eq 15 -and $ZensicalCanonicalOk) -Detail "$PortalsUp/15 HTTP 200 zensical_canonical=$ZensicalCanonicalOk"

# 7. TradingView Pine v6 balance + schema bridge
$PineFiles = @(
    (Join-Path $RepoRoot "pine\tier0_omni_sota_24x5.pine"),
    (Join-Path $RepoRoot "pine\tier0_market_regime.pine")
)
$PineOk = $true
foreach ($pf in $PineFiles) {
    if (-not (Test-Path -LiteralPath $pf)) { $PineOk = $false; continue }
    $txt = Get-Content -LiteralPath $pf -Raw -Encoding UTF8
    if ($txt -notmatch '//@version=6' -or $txt -match '9223') { $PineOk = $false }
    $pairs = @{ '(' = ')'; '[' = ']'; '{' = '}' }
    $stack = [System.Collections.Generic.Stack[char]]::new()
    foreach ($ch in $txt.ToCharArray()) {
        if ($pairs.ContainsKey([string]$ch)) { $stack.Push($ch) }
        elseif ($pairs.ContainsValue([string]$ch)) {
            if ($stack.Count -eq 0) { $PineOk = $false; break }
            $top = $stack.Pop()
            if ($pairs[[string]$top] -ne [string]$ch) { $PineOk = $false; break }
        }
    }
    if ($stack.Count -ne 0) { $PineOk = $false }
}
$SchemaPath = Join-Path $RepoRoot "src\tier0_sota\tv\schema_v1.json"
$SchemaOk = $false
if (Test-Path -LiteralPath $SchemaPath) {
    $sc = Get-Content -LiteralPath $SchemaPath -Raw -Encoding UTF8 | ConvertFrom-Json
    $SchemaOk = ($sc.properties.semi_auto_confirmed.const -eq $false -and $sc.properties.qty.const -eq 1)
}
Record-Gate -Name "tradingview_pine_and_schema" -Passed ($PineOk -and $SchemaOk) -Detail "pine_v6_balanced=$PineOk schema_v1_safe=$SchemaOk"

# 8. Paper Farm preflight + performance manifest
$PfScript = Join-Path $RepoRoot "scripts\run_live_paper_farm.ps1"
$PfPreflightOk = $false
$paper = @{ Exit = 'missing' }
if (Test-Path -LiteralPath $PfScript) {
    $paper = Invoke-GateTool pwsh @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $PfScript, '-Mode', 'preflight', '-ManifestDir', $ManifestDir, '-HostOnly', '-WslDistro', $WslDistro)
    $PfPreflightOk = ($paper.Exit -eq 0)
}
$PerfManifest = Join-Path $ManifestDir "paper_farm_live_performance_manifest.json"
$PerfManifestOk = $false
if (Test-Path -LiteralPath $PerfManifest) {
    $pm = Get-Content -LiteralPath $PerfManifest -Raw -Encoding UTF8 | ConvertFrom-Json
    $PerfManifestOk = ($pm.paper_only -eq $true -and $pm.live_execution_enabled -eq $false)
}
Record-Gate -Name "paper_farm_readiness" -Passed ($PfPreflightOk -and $PerfManifestOk) -Detail "preflight=$PfPreflightOk manifest=$PerfManifestOk exit=$($paper.Exit) (host-only; 2=Windows dependency unavailable)"

# 9. Zero-Hook Runtimes, Scoped MCP Lanes, Starred Manifest & Skills Lock
$LockPath = Join-Path $RepoRoot "UPSTREAM_SKILLS_LOCK.json"
$GatekeeperPath = Join-Path $RepoRoot ".claude\agents\paper-gatekeeper.md"
$CodexHooksPath = Join-Path $RepoRoot ".codex\hooks.json"
$OpenCodeCmdDir = Join-Path $RepoRoot ".opencode\commands"
$ClaudeSettingsPath = Join-Path $RepoRoot ".claude\settings.json"
$GeminiSettingsPath = Join-Path $RepoRoot ".gemini\settings.json"
$StarredPath = Join-Path $RepoRoot "SOTA_STARRED_AND_BEYOND_MANIFEST.json"

$ClaudeHasHooks = $true
if (Test-Path -LiteralPath $ClaudeSettingsPath) {
    $cs = Get-Content -LiteralPath $ClaudeSettingsPath -Raw -Encoding UTF8 | ConvertFrom-Json
    $ClaudeHasHooks = ($cs.PSObject.Properties.Name -contains "hooks")
}
$GeminiHasHooks = $true
if (Test-Path -LiteralPath $GeminiSettingsPath) {
    $gs = Get-Content -LiteralPath $GeminiSettingsPath -Raw -Encoding UTF8 | ConvertFrom-Json
    $GeminiHasHooks = ($gs.PSObject.Properties.Name -contains "hooks")
}
$CodexHasHooks = $true
if (Test-Path -LiteralPath $CodexCfg) {
    $cRaw2 = Get-Content -LiteralPath $CodexCfg -Raw -Encoding UTF8
    $CodexHasHooks = ($cRaw2 -match '(?m)^\s*hooks\s*=\s*true\b')
}
$HooksZeroOk = ((-not (Test-Path -LiteralPath $CodexHooksPath)) -and (-not $ClaudeHasHooks) -and (-not $GeminiHasHooks) -and (-not $CodexHasHooks))

$McpLanesOk = (@(
    @("sim.mcp.json", "paper.mcp.json", "tv.mcp.json", "gate.mcp.json") |
        Where-Object { -not (Test-Path -LiteralPath (Join-Path $RepoRoot ".claude\mcp-lanes\$_")) }
).Count -eq 0)

$StarredOk = $false
if (Test-Path -LiteralPath $StarredPath) {
    $sm = Get-Content -LiteralPath $StarredPath -Raw -Encoding UTF8 | ConvertFrom-Json
    $StarredOk = (
        $sm.schema_version -eq "tier0.sota-starred-beyond-manifest.v1" -and
        $sm.zero_self_invented_hooks -eq $true -and
        ($sm.PSObject.Properties.Name -contains "spdx_license_firewall")
    )
}

$GatekeeperOk = $false
if (Test-Path -LiteralPath $GatekeeperPath) {
    $gkRaw = Get-Content -LiteralPath $GatekeeperPath -Raw -Encoding UTF8
    $gkToolsMatch = [regex]::Match($gkRaw, '(?m)^tools:\s*(.+)$')
    $gkToolsLine = if ($gkToolsMatch.Success) { $gkToolsMatch.Groups[1].Value } else { "" }
    $GatekeeperOk = (
        ($gkRaw -match 'permissionMode:\s*plan') -and
        ($gkRaw -match '(?m)^disallowedTools:.*\bWrite\b.*\bEdit\b.*\bBash\b') -and
        ($gkToolsMatch.Success) -and
        ($gkToolsLine -notmatch '\b(Write|Edit|MultiEdit|NotebookEdit|Bash|PowerShell|Agent)\b') -and
        ($gkToolsLine -notmatch 'mcp__[a-z0-9_-]+__\*')
    )
}
$OrcaHookAllowRx = '[/\\]\.orca[/\\]agent-hooks[/\\]|orca-agent-hook-form=2|ORCA_AGENT_HOOK_ROOT|orca-agent-hook'
$UserLegacyHookRx = [string]::Join('|', @(
    'harness_directive_hook',
    ("tier0" + "-quant(?!-falsification)"),
    'codex@openai-codex',
    'plugins[/\\]cache[/\\]openai-codex',
    'oh-my-claudecode',
    'oh-my-claude-sisyphus',
    'oh-my-codex',
    'plugins[/\\]cache[/\\](?:omc|oh-my-codex-local)',
    'rtk-rewrite',
    '(?:^|[/\\\s"''])rtk(?:-[A-Za-z0-9_.-]+|\s+(?:hook|rewrite)|\.sh|\.py|\.exe)?(?:\s|$|["''])'
))
$UserLegacyPluginKeyRx = [string]::Join('|', @(
    '^codex@openai-codex$',
    '(?:^|@)openai-codex(?:$|@|-)',
    '^(?:oh-my-claudecode|oh-my-claude-sisyphus)@omc$',
    '^oh-my-codex@oh-my-codex-local$'
))

function Get-VerifyHookCommandText {
    param([object]$Entry)
    if ($null -eq $Entry) { return "" }
    if ($Entry -is [string]) { return $Entry }
    foreach ($key in @("command", "cmd", "script", "path")) {
        if ($Entry.PSObject.Properties.Name -contains $key) {
            $val = $Entry.$key
            if ($val -is [string] -and -not [string]::IsNullOrWhiteSpace($val)) {
                return $val
            }
        }
    }
    return ""
}

function Test-UserLegacyHooksClean {
    param([string]$ProfileRoot)
    $res = [ordered]@{
        Clean              = $true
        LegacyHookHits     = 0
        LegacyPluginHits   = 0
        LegacyCacheHits    = 0
        TotalLegacyHits    = 0
        OrcaHooksPreserved = 0
    }
    if ([string]::IsNullOrWhiteSpace($ProfileRoot)) {
        return $res
    }
    $userCfgs = @(
        (Join-Path $ProfileRoot ".claude" "settings.json"),
        (Join-Path $ProfileRoot ".gemini" "settings.json"),
        (Join-Path $ProfileRoot ".gemini" "config" "hooks.json"),
        (Join-Path $ProfileRoot ".codex" "hooks.json")
    )
    foreach ($userCfg in $userCfgs) {
        if (-not (Test-Path -LiteralPath $userCfg)) { continue }
        try {
            $uObj = Get-Content -LiteralPath $userCfg -Raw -Encoding UTF8 | ConvertFrom-Json
            if ($null -eq $uObj) { continue }
            foreach ($hooksKey in @("hooks", "orca-status")) {
                if (-not ($uObj.PSObject.Properties.Name -contains $hooksKey) -or $null -eq $uObj.$hooksKey) {
                    continue
                }
                foreach ($evtProp in $uObj.$hooksKey.PSObject.Properties) {
                    foreach ($mItem in @($evtProp.Value)) {
                        if ($null -eq $mItem) { continue }
                        $cmdList = [System.Collections.Generic.List[string]]::new()
                        if (($mItem -isnot [string]) -and ($mItem.PSObject.Properties.Name -contains "hooks")) {
                            foreach ($sub in @($mItem.hooks)) {
                                $txt = Get-VerifyHookCommandText -Entry $sub
                                if (-not [string]::IsNullOrWhiteSpace($txt)) {
                                    $cmdList.Add($txt)
                                }
                            }
                        } else {
                            $txt = Get-VerifyHookCommandText -Entry $mItem
                            if (-not [string]::IsNullOrWhiteSpace($txt)) {
                                $cmdList.Add($txt)
                            }
                        }
                        foreach ($cmdText in $cmdList) {
                            if ($cmdText -match $OrcaHookAllowRx) {
                                $res.OrcaHooksPreserved++
                                continue
                            }
                            if ($cmdText -match $UserLegacyHookRx) {
                                $res.LegacyHookHits++
                                $res.TotalLegacyHits++
                                $res.Clean = $false
                            }
                        }
                    }
                }
            }
            if (($uObj.PSObject.Properties.Name -contains "enabledPlugins") -and $null -ne $uObj.enabledPlugins) {
                foreach ($pkProp in $uObj.enabledPlugins.PSObject.Properties) {
                    if ($pkProp.Name -match $UserLegacyPluginKeyRx) {
                        $res.LegacyPluginHits++
                        $res.TotalLegacyHits++
                        $res.Clean = $false
                    }
                }
            }
        } catch {
            $res.Clean = $false
        }
    }
    $legacyCacheDirs = @(
        (Join-Path $ProfileRoot ".claude" "plugins" "cache" "openai-codex"),
        (Join-Path $ProfileRoot ".claude" "plugins" "cache" "omc"),
        (Join-Path $ProfileRoot ".codex" "plugins" "cache" "oh-my-codex-local"),
        (Join-Path $ProfileRoot ".config" "omc"),
        (Join-Path $ProfileRoot ".config" "claude-omc"),
        (Join-Path $ProfileRoot ".cache" "oh-my-codex")
    )
    foreach ($cacheDir in $legacyCacheDirs) {
        if (Test-Path -LiteralPath $cacheDir) {
            $res.LegacyCacheHits++
            $res.TotalLegacyHits++
            $res.Clean = $false
        }
    }
    return $res
}

$UserProfileRoot = if (-not [string]::IsNullOrWhiteSpace($env:USERPROFILE)) { $env:USERPROFILE } else { $env:HOME }
$UserHookCheck = Test-UserLegacyHooksClean -ProfileRoot $UserProfileRoot
$UserHooksCleanOk = [bool]$UserHookCheck.Clean
$UserLegacyHookHits = [int]$UserHookCheck.TotalLegacyHits
$RuntimeMetaOk = ($HooksZeroOk -and $UserHooksCleanOk -and $McpLanesOk -and $StarredOk -and (Test-Path -LiteralPath $LockPath) -and $GatekeeperOk -and (Test-Path -LiteralPath $OpenCodeCmdDir))
Record-Gate -Name "zero_hook_runtimes_and_manifests" -Passed $RuntimeMetaOk `
    -Detail "hooks_zero=$HooksZeroOk user_hooks_clean=$UserHooksCleanOk(legacy_hits=$UserLegacyHookHits,plugins=$($UserHookCheck.LegacyPluginHits),caches=$($UserHookCheck.LegacyCacheHits),orca_preserved=$($UserHookCheck.OrcaHooksPreserved)) mcp_lanes=$McpLanesOk starred_manifest=$StarredOk skills_lock=$(Test-Path $LockPath) gatekeeper_ro_allowlist=$GatekeeperOk"

# 10. Gitleaks = 0 leaks
$GitleaksCfg = Join-Path $RepoRoot ".gitleaks.toml"
$GitleaksOk = $false
$leaks = @{ Exit = 'missing' }
if (Get-Command gitleaks -ErrorAction SilentlyContinue) {
    $leaks = Invoke-GateTool gitleaks @('detect', '--no-git', '--source', $RepoRoot, '--config', $GitleaksCfg, '--no-banner')
    $GitleaksOk = ($leaks.Exit -eq 0)
}
Record-Gate -Name "gitleaks_zero_leaks" -Passed $GitleaksOk -Detail "exit=$($leaks.Exit)"

# 11. Zero transitive yfinance in uv.lock, 46/46 standalone .claude/skills/, and 0 legacy refs
$UvLockPath = Join-Path $RepoRoot "uv.lock"
$YfinanceMatches = if (Test-Path -LiteralPath $UvLockPath) {
    @(Select-String -LiteralPath $UvLockPath -Pattern "yfinance" -CaseSensitive:$false).Count
} else { -1 }

$StandaloneSkillsOk = $false
$StandaloneSkillsCount = 0
if (Test-Path -LiteralPath $LockPath) {
    $lockData = Get-Content -LiteralPath $LockPath -Raw -Encoding UTF8 | ConvertFrom-Json
    $lockedNames = @($lockData.skills | ForEach-Object { [string]$_.skill })
    $skillsRoot = Join-Path $RepoRoot ".claude\skills"
    $presentCount = @(
        $lockedNames | Where-Object {
            Test-Path -LiteralPath (Join-Path (Join-Path $skillsRoot $_) "SKILL.md")
        }
    ).Count
    $StandaloneSkillsCount = $presentCount
    $StandaloneSkillsOk = ($lockedNames.Count -ge 46 -and $presentCount -eq $lockedNames.Count)
}

$LegacyRegex = [string]::Join("|", @(
    ("tier0" + "-quant(?!-falsification)"),
    ("(?-i:" + "CLEAN" + " LIVE)"),
    ("sota-live-tv" + "-harness"),
    ("sota_compounding_1000rpm" + "_harness")
))
$ScanTargets = [System.Collections.Generic.List[string]]::new()
foreach ($relFile in @("pyproject.toml", "ARCHITECTURE_MANIFEST.json", "SOTA_STARRED_AND_BEYOND_MANIFEST.json")) {
    $p = Join-Path $RepoRoot $relFile
    if (Test-Path -LiteralPath $p) { $ScanTargets.Add($p) }
}
foreach ($relDir in @("src", "docs", "evals", "scripts")) {
    $d = Join-Path $RepoRoot $relDir
    if (Test-Path -LiteralPath $d) {
        foreach ($f in @(Get-ChildItem -LiteralPath $d -Recurse -File -ErrorAction SilentlyContinue | Where-Object { $_.FullName -notmatch '\\__pycache__\\' })) {
            $ScanTargets.Add($f.FullName)
        }
    }
}
$LegacyHits = @(Select-String -Path $ScanTargets.ToArray() -Pattern $LegacyRegex -ErrorAction SilentlyContinue).Count
Record-Gate -Name "uv_lock_zero_yfinance_and_standalone" -Passed ($YfinanceMatches -eq 0 -and $StandaloneSkillsOk -and $LegacyHits -eq 0) `
    -Detail "uv_lock_yfinance=$YfinanceMatches standalone_skills=$StandaloneSkillsCount/46 legacy_refs=$LegacyHits"

# 12. Z3 formal risk UNSAT proof + Inspect AI deterministic safety eval suite
$Z3Script = Join-Path $RepoRoot "evals\formal_risk_z3.py"
$InspectScript = Join-Path $RepoRoot "evals\tier0_inspect_eval.py"
$Z3Ok = $false
$InspectOk = $false
$z3 = $inspect = @{ Exit = 'missing' }
Push-Location $RepoRoot
try {
    $prevPyPath = $env:PYTHONPATH
    $env:PYTHONPATH = "$RepoRoot;$(Join-Path $RepoRoot 'src')"
    try {
        if ((Test-Path -LiteralPath $VenvPy) -and (Test-Path -LiteralPath $Z3Script)) {
            $z3 = Invoke-GateTool $VenvPy @($Z3Script) -Capture
            $Z3Ok = ($z3.Exit -eq 0 -and ($z3.Output -join "`n") -match 'Z3_FORMAL_RISK_PROOFS_UNSAT_OK=1')
        }
        if ((Test-Path -LiteralPath $VenvPy) -and (Test-Path -LiteralPath $InspectScript)) {
            $inspect = Invoke-GateTool $VenvPy @('-c', "from evals.tier0_inspect_eval import verify_inspect_safety_suite; r = verify_inspect_safety_suite(); assert (r.get('ok', True) if isinstance(r, dict) else bool(r))")
            $InspectOk = ($inspect.Exit -eq 0)
        }
    } finally {
        $env:PYTHONPATH = $prevPyPath
    }
} finally {
    Pop-Location
}
Record-Gate -Name "z3_formal_risk_and_inspect_evals" -Passed ($Z3Ok -and $InspectOk) `
    -Detail "z3_unsat=$Z3Ok inspect_eval=$InspectOk z3_exit=$($z3.Exit) inspect_exit=$($inspect.Exit)"

# The Windows host can check the selected VHDX, not the mount backing a live Linux
# path. Leave the latter to preflight_resume.sh; even a list-then-exec probe can wake WSL.
function Get-DiskZPosture([string]$Distro, [string]$User, [string]$Vhdx) {
    $posture = [ordered]@{
        distro = $Distro; user = $User; vhdx_path = $Vhdx; disk_z_vhdx = $false; wslconfig = $false
        hot_ext4 = $null; posture_status = 'distro_not_running_or_unprobed'
    }
    try { $posture.wslconfig = Test-DiskZWslConfig (Join-Path $env:USERPROFILE '.wslconfig') }
    catch { Write-Verbose 'WSL configuration unavailable' }
    try {
        # Do not access UNC distro shares (including \\wsl.localhost) as a side effect.
        if ($Vhdx -match '^Z:[\\/]') { $posture.disk_z_vhdx = Test-Path -LiteralPath $Vhdx -PathType Leaf -ErrorAction Stop }
    } catch { Write-Verbose 'Disk-Z VHDX unavailable' }
    return $posture
}
$posture = Get-DiskZPosture $WslDistro $WslUser $VhdxPath
if (-not $Json) {
    Write-Host "WSL distro=$WslDistro user=$WslUser hot_ext4=$($posture.posture_status)"
    foreach ($key in 'wslconfig', 'disk_z_vhdx') {
        if ($posture[$key]) { Write-Host "[OK] disk_z.$key" } else { Write-Warning "disk_z.$key not ready or unavailable" }
    }
}

if ($Json) {
    [ordered]@{
        schema_version = "tier0.grand-reset-verify.v3"
        repo_root      = $RepoRoot
        passed         = ($Failures.Count -eq 0)
        failures       = @($Failures)
        gates          = $Results
        disk_z_posture = $posture
    } | ConvertTo-Json -Depth 6
}

if ($Failures.Count -gt 0) {
    throw "Grand-Reset verification FAILED ($($Failures.Count) gate(s)): $($Failures -join '; ')"
}

if (-not $Json) {
    Write-Host "[VERDICT: PASS] Standalone Zero-Hook Grand-Reset Master Verification PASSED (12/12 gates green, hooks_zero=True, 0 live ports)." -ForegroundColor Green
}
