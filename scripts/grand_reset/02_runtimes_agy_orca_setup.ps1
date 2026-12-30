#Requires -Version 7.0
<#
.SYNOPSIS
    Idempotent standalone zero-hook setup & sync for Antigravity (AGY), Claude Code, Codex, OpenCode, and Orca.
.DESCRIPTION
    Syncs strictly from the standalone checkout $RepoRoot (historically the Disk-Z checkout Z:\noesis, now a cold archive):
      - Preserve official upstream Orca status hooks (~/.orca/agent-hooks/*.cmd) in ~/.gemini/settings.json
      - 6/6 stdio MCP parity (codebase-memory, xerj direct binaries; nautilus-engine, edgartools via uv run --no-sync; incl. .pi/mcp.json)
      - Fresh AGY (~/.gemini/settings.json, ~/.gemini/config/mcp_config.json, zero-copy ~/.gemini/config/skills.json)
      - Claude Code (.claude/settings.json, agents, commands, mcp-lanes, skills, ~/.claude/skills)
      - Codex (.codex/config.toml, .codex/agents/*.toml, ~/.codex/skills)
      - OpenCode (workspace opencode.json V2 + .opencode/commands; global ~/.config/opencode/opencode.json preserved)
      - oh-my-pi (.omp/agents/*.md) & pi (.pi/mcp.json -> ~/.pi/agent/mcp.json) CLI readiness
      - Clean purge of legacy OMC/OMX/codex@openai-codex hooks, plugin keys & caches (preserving Orca ~/.orca/agent-hooks/*, native Claude/Codex/AGY hooks, and omp)
      - Orca (orca.yaml + clean lane launch readiness)
      - All 46 vetted skills synced from $RepoRoot\.claude\skills to Claude/Codex and zero-copy referenced by AGY
#>
[CmdletBinding()]
param(
    [string]$RepoRoot = (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)),
    [string]$HomeDir = $env:USERPROFILE,
    [string]$SkillsSourceDir = "",
    [switch]$DryRun,
    [switch]$SkipSkillsSync
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$ExpectedMcps = @("codebase-memory", "xerj", "nautilus-engine", "edgartools")
$ForbiddenLivePorts = @(4001, 7496, 8798, 8796)

# Fail-closed live broker port check
$LivePorts = @(
    Get-NetTCPConnection -ErrorAction SilentlyContinue |
        Where-Object { $_.LocalPort -in $ForbiddenLivePorts -or $_.RemotePort -in $ForbiddenLivePorts }
)
if ($LivePorts.Count -ne 0) {
    throw "Refused setup: forbidden live broker ports detected ($($LivePorts.Count))."
}

if ([string]::IsNullOrWhiteSpace($SkillsSourceDir)) {
    $SkillsSourceDir = Join-Path $RepoRoot ".claude\skills"
}

$LockPath = Join-Path $RepoRoot "UPSTREAM_SKILLS_LOCK.json"
$LockedSkills = @()
if (Test-Path -LiteralPath $LockPath) {
    $lockObj = Get-Content -LiteralPath $LockPath -Raw -Encoding UTF8 | ConvertFrom-Json
    $LockedSkills = @($lockObj.skills | ForEach-Object { [string]$_.skill })
}

$RepoGeminiSettings = Join-Path $RepoRoot ".gemini\settings.json"
$RepoMcpJson = Join-Path $RepoRoot ".mcp.json"
$RepoClaudeSettings = Join-Path $RepoRoot ".claude\settings.json"
$RepoCodexConfig = Join-Path $RepoRoot ".codex\config.toml"
$LegacyCodexHooks = Join-Path $RepoRoot ".codex\hooks.json"
$RepoOpenCode = Join-Path $RepoRoot "opencode.json"
$RepoPiMcpJson = Join-Path $RepoRoot ".pi\mcp.json"
$RepoOrcaYaml = Join-Path $RepoRoot "orca.yaml"

foreach ($req in @($RepoGeminiSettings, $RepoMcpJson, $RepoClaudeSettings, $RepoCodexConfig, $RepoOpenCode, $RepoPiMcpJson, $RepoOrcaYaml)) {
    if (-not (Test-Path -LiteralPath $req)) {
        throw "Required repository config missing: $req"
    }
}

# Validate repo 6/6 stdio MCP parity strictly before touching user home
foreach ($cfgSpec in @(
    @{ Name = ".mcp.json"; Path = $RepoMcpJson; Key = "mcpServers" },
    @{ Name = ".claude/settings.json"; Path = $RepoClaudeSettings; Key = "mcpServers" },
    @{ Name = ".gemini/settings.json"; Path = $RepoGeminiSettings; Key = "mcpServers" },
    @{ Name = "opencode.json"; Path = $RepoOpenCode; Key = "mcp" },
    @{ Name = ".pi/mcp.json"; Path = $RepoPiMcpJson; Key = "mcpServers" }
)) {
    $obj = Get-Content -LiteralPath $cfgSpec.Path -Raw -Encoding UTF8 | ConvertFrom-Json
    $section = $obj.($cfgSpec.Key)
    if ($cfgSpec.Name -eq "opencode.json" -and ($section.PSObject.Properties.Name -contains "servers")) {
        $section = $section.servers
    }
    $names = @($section.PSObject.Properties.Name | Sort-Object)
    if (($names -join ",") -ne (($ExpectedMcps | Sort-Object) -join ",")) {
        throw "MCP parity check failed in $($cfgSpec.Name): got [$($names -join ',')]"
    }
}
$codexToml = Get-Content -LiteralPath $RepoCodexConfig -Raw -Encoding UTF8
$codexMcps = @(
    [regex]::Matches($codexToml, '^\[mcp_servers\.([A-Za-z0-9_-]+)\]', [System.Text.RegularExpressions.RegexOptions]::Multiline) |
        ForEach-Object { $_.Groups[1].Value } |
        Sort-Object -Unique
)
if (($codexMcps -join ",") -ne (($ExpectedMcps | Sort-Object) -join ",")) {
    throw "MCP parity check failed in .codex/config.toml: got [$($codexMcps -join ',')]"
}

# Check Zero-Hook status across repo runtimes
$ClaudeObj = Get-Content -LiteralPath $RepoClaudeSettings -Raw -Encoding UTF8 | ConvertFrom-Json
$GeminiObj = Get-Content -LiteralPath $RepoGeminiSettings -Raw -Encoding UTF8 | ConvertFrom-Json
$HooksZero = (
    (-not (Test-Path -LiteralPath $LegacyCodexHooks)) -and
    (-not ($ClaudeObj.PSObject.Properties.Name -contains "hooks")) -and
    (-not ($GeminiObj.PSObject.Properties.Name -contains "hooks")) -and
    ($codexToml -notmatch '(?m)^\s*hooks\s*=\s*true\b')
)

$AgyDir = Join-Path $HomeDir ".gemini"
$AgyConfigDir = Join-Path $AgyDir "config"
$AgySettingsTarget = Join-Path $AgyDir "settings.json"
$AgyMcpTarget = Join-Path $AgyConfigDir "mcp_config.json"
$AgySkillsConfigTarget = Join-Path $AgyConfigDir "skills.json"
$AgyCliDir = Join-Path $AgyDir "antigravity-cli"
$AgyCliSettingsTarget = Join-Path $AgyCliDir "settings.json"
$RepoRootSlash = ($RepoRoot.Replace('\', '/').TrimEnd('/'))
$SkillsSourceSlash = ($SkillsSourceDir.Replace('\', '/').TrimEnd('/'))

function Get-PersistedEnvVar {
    param([string]$Name)
    foreach ($scope in @("User", "Machine", "Process")) {
        $v = [Environment]::GetEnvironmentVariable($Name, $scope)
        if (-not [string]::IsNullOrWhiteSpace($v)) {
            return $v.Trim()
        }
    }
    return ""
}

$EdgarServerSpec = [ordered]@{
    command = "$RepoRootSlash/.venv/Scripts/edgartools-mcp.exe"
    args    = @()
}
$EdgarIdentityVal = Get-PersistedEnvVar -Name "EDGAR_IDENTITY"
if (-not [string]::IsNullOrWhiteSpace($EdgarIdentityVal)) {
    $EdgarServerSpec["env"] = [ordered]@{
        EDGAR_IDENTITY = $EdgarIdentityVal
    }
}

$CleanMcpServers = [ordered]@{
    "codebase-memory" = [ordered]@{
        command = "codebase-memory-mcp"
        args    = @()
    }
    "xerj" = [ordered]@{
        command = "xerj"
        args    = @("mcp", "--no-autostart", "--disable-feedback")
        env     = [ordered]@{
            XERJ_DISABLE_FEEDBACK = "true"
        }
    }
    "nautilus-engine" = [ordered]@{
        command = "$RepoRootSlash/.venv/Scripts/python.exe"
        args    = @("$RepoRootSlash/scripts/nautilus_mcp_server.py")
        env     = [ordered]@{
            PYTHONPATH              = "$RepoRootSlash/src;$RepoRootSlash"
            PYTHONDONTWRITEBYTECODE = "1"
        }
    }
    "edgartools" = $EdgarServerSpec
}

$XerjUrlVal = Get-PersistedEnvVar -Name "XERJ_URL"
if ([string]::IsNullOrWhiteSpace($XerjUrlVal)) {
    $XerjUrlVal = "http://127.0.0.1:19200"
}
$CleanMcpServers["xerj"]["env"]["XERJ_URL"] = $XerjUrlVal

$ClaudeDir = Join-Path $HomeDir ".claude"
$CodexDir = Join-Path $HomeDir ".codex"
$OpenCodeConfigDir = Join-Path $HomeDir ".config\opencode"
$PiAgentDir = Join-Path $HomeDir ".pi\agent"
$PiMcpTarget = Join-Path $PiAgentDir "mcp.json"

$SkillTargets = @(
    (Join-Path $ClaudeDir "skills"),
    (Join-Path $CodexDir "skills")
)

$CliChecks = [ordered]@{}
foreach ($cmd in @("claude", "codex", "gemini", "agy", "opencode", "omp", "pi", "orca", "uv", "codebase-memory-mcp", "xerj")) {
    $CliChecks[$cmd] = ($null -ne (Get-Command $cmd -ErrorAction SilentlyContinue))
}

$LegacyHookCaches = @(
    (Join-Path $ClaudeDir "plugins" "cache" "omc"),
    (Join-Path $ClaudeDir "plugins" "cache" "openai-codex"),
    (Join-Path $CodexDir "plugins" "cache" "oh-my-codex-local"),
    (Join-Path $HomeDir ".config" "omc"),
    (Join-Path $HomeDir ".config" "claude-omc"),
    (Join-Path $HomeDir ".cache" "oh-my-codex")
)

$OrcaHookPattern = '[/\\]\.orca[/\\]agent-hooks[/\\]|orca-agent-hook-form=2|ORCA_AGENT_HOOK_ROOT|orca-agent-hook'
$LegacyHookPattern = [string]::Join('|', @(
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
$LegacyPluginKeyPattern = [string]::Join('|', @(
    '^codex@openai-codex$',
    '(?:^|@)openai-codex(?:$|@|-)',
    '^(?:oh-my-claudecode|oh-my-claude-sisyphus)@omc$',
    '^oh-my-codex@oh-my-codex-local$'
))

function Get-HookEntryCommandText {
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

function Test-IsLegacyUserHookCommand {
    param([string]$CommandText)
    if ([string]::IsNullOrWhiteSpace($CommandText)) { return $false }
    if ($CommandText -match $OrcaHookPattern) { return $false }
    return ($CommandText -match $LegacyHookPattern)
}

function Test-IsLegacyPluginKey {
    param([string]$PluginKey)
    if ([string]::IsNullOrWhiteSpace($PluginKey)) { return $false }
    return ($PluginKey -match $LegacyPluginKeyPattern)
}

function Invoke-ScrubClaudeSettingsLegacyHooks {
    param(
        [string]$SettingsPath = "",
        [switch]$CheckOnly,
        [switch]$IsDedicatedHooksFile,
        [object]$SettingsObject = $null
    )
    $result = [ordered]@{
        LegacyFound        = 0
        LegacyPluginsFound = 0
        OrcaPreserved      = 0
        Changed            = $false
    }
    if ($null -ne $SettingsObject) {
        $obj = $SettingsObject
    } else {
        if (-not (Test-Path -LiteralPath $SettingsPath)) {
            return $result
        }
        try {
            $obj = Get-Content -LiteralPath $SettingsPath -Raw -Encoding UTF8 | ConvertFrom-Json
        } catch {
            return $result
        }
    }
    if ($null -eq $obj -or -not ($obj -is [System.Management.Automation.PSCustomObject])) {
        return $result
    }
    foreach ($hooksKey in @("hooks", "orca-status")) {
        if (-not ($obj.PSObject.Properties.Name -contains $hooksKey) -or -not ($obj.$hooksKey -is [System.Management.Automation.PSCustomObject])) {
            continue
        }
        $sectionDirty = $false
        $newHooks = [ordered]@{}
        foreach ($evtProp in $obj.$hooksKey.PSObject.Properties) {
            $eventItems = @($evtProp.Value)
            $keptMatchers = [System.Collections.Generic.List[object]]::new()
            foreach ($matcherItem in $eventItems) {
                if ($null -eq $matcherItem) { continue }
                if (($matcherItem -isnot [string]) -and ($matcherItem.PSObject.Properties.Name -contains "hooks")) {
                    $innerItems = @($matcherItem.hooks)
                    $keptInner = [System.Collections.Generic.List[object]]::new()
                    foreach ($sub in $innerItems) {
                        $cmdStr = Get-HookEntryCommandText -Entry $sub
                        if ($cmdStr -match $OrcaHookPattern) {
                            $result.OrcaPreserved++
                            $keptInner.Add($sub)
                        } elseif (Test-IsLegacyUserHookCommand -CommandText $cmdStr) {
                            $result.LegacyFound++
                            $sectionDirty = $true
                        } else {
                            $keptInner.Add($sub)
                        }
                    }
                    if ($keptInner.Count -gt 0) {
                        $copyMatcher = [ordered]@{}
                        foreach ($mp in $matcherItem.PSObject.Properties) {
                            if ($mp.Name -eq "hooks") {
                                $copyMatcher["hooks"] = @($keptInner)
                            } else {
                                $copyMatcher[$mp.Name] = $mp.Value
                            }
                        }
                        $keptMatchers.Add([pscustomobject]$copyMatcher)
                    } elseif ($innerItems.Count -gt 0) {
                        $sectionDirty = $true
                    }
                } else {
                    $cmdStr = Get-HookEntryCommandText -Entry $matcherItem
                    if ($cmdStr -match $OrcaHookPattern) {
                        $result.OrcaPreserved++
                        $keptMatchers.Add($matcherItem)
                    } elseif (Test-IsLegacyUserHookCommand -CommandText $cmdStr) {
                        $result.LegacyFound++
                        $sectionDirty = $true
                    } else {
                        $keptMatchers.Add($matcherItem)
                    }
                }
            }
            if ($keptMatchers.Count -gt 0) {
                $newHooks[$evtProp.Name] = @($keptMatchers)
            } elseif ($eventItems.Count -gt 0) {
                $sectionDirty = $true
            }
        }
        if ($sectionDirty) {
            $result.Changed = $true
            if ($newHooks.Count -gt 0 -or $IsDedicatedHooksFile) {
                $obj | Add-Member -MemberType NoteProperty -Name $hooksKey -Value ([pscustomobject]$newHooks) -Force
            } else {
                $obj.PSObject.Properties.Remove($hooksKey)
            }
        }
    }
    if (($obj.PSObject.Properties.Name -contains "enabledPlugins") -and ($obj.enabledPlugins -is [System.Management.Automation.PSCustomObject])) {
        $newEnabledPlugins = [ordered]@{}
        $pluginsDirty = $false
        foreach ($pkProp in $obj.enabledPlugins.PSObject.Properties) {
            if (Test-IsLegacyPluginKey -PluginKey $pkProp.Name) {
                $result.LegacyFound++
                $result.LegacyPluginsFound++
                $pluginsDirty = $true
            } else {
                $newEnabledPlugins[$pkProp.Name] = $pkProp.Value
            }
        }
        if ($pluginsDirty) {
            $result.Changed = $true
            $obj | Add-Member -MemberType NoteProperty -Name "enabledPlugins" -Value ([pscustomobject]$newEnabledPlugins) -Force
        }
    }
    if ($result.Changed -and -not $CheckOnly) {
        $jsonWarn = $null
        $serialized = ConvertTo-Json -InputObject $obj -Depth 100 -WarningVariable jsonWarn -WarningAction SilentlyContinue
        if ($null -ne $jsonWarn -and @($jsonWarn).Count -gt 0) {
            throw "Refused to write ${SettingsPath}: JSON serialization truncated at depth 100 ($($jsonWarn[0].Message))"
        }
        Save-BackupIfExists -TargetPath $SettingsPath
        Write-Utf8NoBom -Path $SettingsPath -Content ($serialized + "`n")
    }
    return $result
}

$ClaudeSettingsTarget = Join-Path $ClaudeDir "settings.json"
$CodexHooksTarget = Join-Path $CodexDir "hooks.json"
$AgyHooksTarget = Join-Path $AgyConfigDir "hooks.json"
$UserHookConfigSpecs = @(
    @{ Path = $ClaudeSettingsTarget; IsDedicatedHooksFile = $false },
    @{ Path = $AgySettingsTarget; IsDedicatedHooksFile = $false },
    @{ Path = $CodexHooksTarget; IsDedicatedHooksFile = $true },
    @{ Path = $AgyHooksTarget; IsDedicatedHooksFile = $true }
)
$ClaudeHookAudit = Invoke-ScrubClaudeSettingsLegacyHooks -SettingsPath $ClaudeSettingsTarget -CheckOnly
$TotalHookAuditLegacy = 0
$TotalHookAuditOrca = 0
foreach ($hookSpec in $UserHookConfigSpecs) {
    $specAudit = Invoke-ScrubClaudeSettingsLegacyHooks -SettingsPath $hookSpec.Path -CheckOnly -IsDedicatedHooksFile:([bool]$hookSpec.IsDedicatedHooksFile)
    $TotalHookAuditLegacy += [int]$specAudit.LegacyFound
    $TotalHookAuditOrca += [int]$specAudit.OrcaPreserved
}

if ($DryRun) {
    Write-Host "[DRY-RUN] Grand-Reset Step 02: Standalone Zero-Hook 8-Runtime + Fresh AGY + Orca Sync" -ForegroundColor Yellow
    Write-Host "  RepoRoot        : $RepoRoot" -ForegroundColor Cyan
    Write-Host "  HomeDir         : $HomeDir" -ForegroundColor Cyan
    Write-Host "  MCP Parity      : OK (6/6 stdio repo configs -> $($ExpectedMcps -join ', '))" -ForegroundColor Green
    Write-Host "  Hooks Zero      : $HooksZero (no .codex/hooks.json, no custom repo runtime hooks)" -ForegroundColor Cyan
    Write-Host "  User Hooks      : legacy=$TotalHookAuditLegacy (claude=$($ClaudeHookAudit.LegacyFound)) orca_preserved=$TotalHookAuditOrca ($ClaudeSettingsTarget, $AgySettingsTarget, $CodexHooksTarget, $AgyHooksTarget)" -ForegroundColor Cyan
    Write-Host "  Locked Skills   : $($LockedSkills.Count) skill(s) in UPSTREAM_SKILLS_LOCK.json (source=$SkillsSourceDir)" -ForegroundColor Cyan
    Write-Host "  AGY Targets     : $AgySettingsTarget, $AgyMcpTarget, $AgySkillsConfigTarget, $AgyCliSettingsTarget" -ForegroundColor Cyan
    Write-Host "  Claude Targets  : $RepoRoot\.claude\, $($SkillTargets[0])" -ForegroundColor Cyan
    Write-Host "  Codex Targets   : $RepoRoot\.codex\, $($SkillTargets[1])" -ForegroundColor Cyan
    Write-Host "  OpenCode Target : $RepoRoot\opencode.json (workspace-scoped; global $OpenCodeConfigDir\opencode.json preserved)" -ForegroundColor Cyan
    Write-Host "  Pi MCP Target   : $PiMcpTarget (provisioned from $RepoPiMcpJson)" -ForegroundColor Cyan
    Write-Host "  Legacy Purge    : $(@($LegacyHookCaches | Where-Object { Test-Path -LiteralPath $_ }).Count) stale OMC/OMX/codex@openai-codex path(s)" -ForegroundColor Cyan
    Write-Host "  Orca Config     : $RepoOrcaYaml" -ForegroundColor Cyan
    Write-Host "  CLI Availability: $(($CliChecks.GetEnumerator() | ForEach-Object { "$($_.Key)=$($_.Value)" }) -join ' | ')" -ForegroundColor Gray
    return
}

$Timestamp = (Get-Date).ToUniversalTime().ToString("yyyyMMddTHHmmssZ")

function Save-BackupIfExists {
    param([string]$TargetPath)
    if (Test-Path -LiteralPath $TargetPath) {
        $bak = "$TargetPath.bak-grand-reset-$Timestamp"
        Copy-Item -LiteralPath $TargetPath -Destination $bak -Force
    }
}

function Write-Utf8NoBom {
    param([string]$Path, [string]$Content)
    $parent = Split-Path -Parent $Path
    if ($parent) {
        New-Item -ItemType Directory -Path $parent -Force | Out-Null
    }
    $leaf = Split-Path -Leaf $Path
    $tmpName = ".{0}.{1}.{2}.tmp" -f $leaf, $PID, ([System.Guid]::NewGuid().ToString("N"))
    $tmpPath = if ($parent) { Join-Path $parent $tmpName } else { $tmpName }
    try {
        [System.IO.File]::WriteAllText($tmpPath, $Content, [System.Text.UTF8Encoding]::new($false))
        if (Test-Path -LiteralPath $Path) {
            try {
                $acl = Get-Acl -LiteralPath $Path
                Set-Acl -LiteralPath $tmpPath -AclObject $acl
            } catch {
                # Best-effort ACL preservation where supported by the host filesystem
            }
            [System.IO.File]::Replace($tmpPath, $Path, [NullString]::Value, $true)
        } else {
            [System.IO.File]::Move($tmpPath, $Path)
        }
    } finally {
        if (Test-Path -LiteralPath $tmpPath) {
            Remove-Item -LiteralPath $tmpPath -Force -ErrorAction SilentlyContinue
        }
    }
}

function ConvertTo-JsonStrict {
    param(
        [Parameter(Mandatory = $true)]
        [object]$InputObject,
        [string]$TargetPath = "<json>"
    )
    $jsonWarn = $null
    $serialized = ConvertTo-Json -InputObject $InputObject -Depth 100 -WarningVariable jsonWarn -WarningAction SilentlyContinue
    if ($null -ne $jsonWarn -and @($jsonWarn).Count -gt 0) {
        throw "Refused to write ${TargetPath}: JSON serialization truncated at depth 100 ($($jsonWarn[0].Message))"
    }
    return ($serialized + "`n")
}

function Write-Utf8NoBomIfChanged {
    param(
        [string]$Path,
        [string]$Content,
        [switch]$SkipBackup
    )
    $targetBytes = [System.Text.UTF8Encoding]::new($false).GetBytes($Content)
    if (Test-Path -LiteralPath $Path) {
        $existingBytes = [System.IO.File]::ReadAllBytes($Path)
        if ([System.Linq.Enumerable]::SequenceEqual([byte[]]$existingBytes, [byte[]]$targetBytes)) {
            return $false
        }
        if (-not $SkipBackup) {
            Save-BackupIfExists -TargetPath $Path
        }
    }
    Write-Utf8NoBom -Path $Path -Content $Content
    return $true
}

# 1. Sync AGY (~/.gemini/settings.json preserving native/Orca hooks, safe plugins & user keys; ~/.gemini/config/mcp_config.json, & ~/.gemini/config/skills.json)
$PurgedLegacyCount = 0
New-Item -ItemType Directory -Path $AgyConfigDir -Force | Out-Null
$RepoAgyObj = Get-Content -LiteralPath $RepoGeminiSettings -Raw -Encoding UTF8 | ConvertFrom-Json
$AgySettingsObj = $null
$AgySettingsBackedUpInvalid = $false
if (Test-Path -LiteralPath $AgySettingsTarget) {
    $ValidAgySettingsObj = $false
    try {
        $ExistingAgyObj = Get-Content -LiteralPath $AgySettingsTarget -Raw -Encoding UTF8 | ConvertFrom-Json
        if ($ExistingAgyObj -is [System.Management.Automation.PSCustomObject]) {
            $AgySettingsObj = $ExistingAgyObj
            $ValidAgySettingsObj = $true
        } elseif ($ExistingAgyObj -is [System.Collections.IDictionary]) {
            $AgySettingsObj = [pscustomobject]$ExistingAgyObj
            $ValidAgySettingsObj = $true
        }
    } catch {
        $ValidAgySettingsObj = $false
    }
    if (-not $ValidAgySettingsObj) {
        $InvalidAgyBak = "$AgySettingsTarget.bak-invalid-$Timestamp"
        Copy-Item -LiteralPath $AgySettingsTarget -Destination $InvalidAgyBak -Force
        $AgySettingsBackedUpInvalid = $true
    }
}
if ($null -eq $AgySettingsObj) {
    $AgySettingsObj = $RepoAgyObj
    if ($AgySettingsObj.PSObject.Properties.Name -contains "hooks") {
        $AgySettingsObj.PSObject.Properties.Remove("hooks")
    }
} else {
    foreach ($prop in $RepoAgyObj.PSObject.Properties) {
        if ($prop.Name -in @("hooks", "mcpServers")) { continue }
        if (-not ($AgySettingsObj.PSObject.Properties.Name -contains $prop.Name) -or $null -eq $AgySettingsObj.($prop.Name)) {
            $AgySettingsObj | Add-Member -MemberType NoteProperty -Name $prop.Name -Value $prop.Value -Force
        }
    }
}
$AgySettingsScrub = Invoke-ScrubClaudeSettingsLegacyHooks -SettingsObject $AgySettingsObj -CheckOnly
$PurgedLegacyCount += [int]$AgySettingsScrub.LegacyFound
$AgySettingsObj | Add-Member -MemberType NoteProperty -Name "mcpServers" -Value $CleanMcpServers -Force
$AgySettingsContent = ConvertTo-JsonStrict -InputObject $AgySettingsObj -TargetPath $AgySettingsTarget
[void](Write-Utf8NoBomIfChanged -Path $AgySettingsTarget -Content $AgySettingsContent -SkipBackup:$AgySettingsBackedUpInvalid)

$AgyMcpPayload = [ordered]@{ mcpServers = $CleanMcpServers }
$AgyMcpContent = ConvertTo-JsonStrict -InputObject $AgyMcpPayload -TargetPath $AgyMcpTarget
[void](Write-Utf8NoBomIfChanged -Path $AgyMcpTarget -Content $AgyMcpContent)

$GlobalGovernanceSpineSkills = @(
    "orca-cli",
    "orca-per-workspace-env",
    "orchestration",
    "tier0-code-intel-and-gates",
    "tier0-quant-falsification",
    "tier0-upstream-convergence",
    "verification-before-completion"
)
$AgySkillsPayload = [ordered]@{
    entries = @(
        [ordered]@{
            path         = $SkillsSourceSlash
            include_only = $GlobalGovernanceSpineSkills
        }
    )
}
$AgySkillsContent = ConvertTo-JsonStrict -InputObject $AgySkillsPayload -TargetPath $AgySkillsConfigTarget
[void](Write-Utf8NoBomIfChanged -Path $AgySkillsConfigTarget -Content $AgySkillsContent)

# 1a. Idempotently provision ~/.gemini/antigravity-cli/settings.json with Orchestrator (Neon) defaults (preserve user keys; never touch AGY Desktop config store)
New-Item -ItemType Directory -Path $AgyCliDir -Force | Out-Null
$AgyCliObj = [ordered]@{}
$AgyCliBackedUpInvalid = $false
if (Test-Path -LiteralPath $AgyCliSettingsTarget) {
    $ValidAgyCliObj = $false
    try {
        $ExistingCliObj = Get-Content -LiteralPath $AgyCliSettingsTarget -Raw -Encoding UTF8 | ConvertFrom-Json
        if ($ExistingCliObj -is [System.Management.Automation.PSCustomObject]) {
            foreach ($prop in $ExistingCliObj.PSObject.Properties) {
                $AgyCliObj[$prop.Name] = $prop.Value
            }
            $ValidAgyCliObj = $true
        } elseif ($ExistingCliObj -is [System.Collections.IDictionary]) {
            foreach ($k in $ExistingCliObj.Keys) {
                $AgyCliObj[$k] = $ExistingCliObj[$k]
            }
            $ValidAgyCliObj = $true
        }
    } catch {
        $ValidAgyCliObj = $false
    }
    if (-not $ValidAgyCliObj) {
        $AgyCliObj = [ordered]@{}
        $InvalidBak = "$AgyCliSettingsTarget.bak-invalid-$Timestamp"
        Copy-Item -LiteralPath $AgyCliSettingsTarget -Destination $InvalidBak -Force
        $AgyCliBackedUpInvalid = $true
    }
}
$ExistingOrch = [ordered]@{}
if ($AgyCliObj.Contains("orchestrator") -and $null -ne $AgyCliObj["orchestrator"]) {
    $rawOrch = $AgyCliObj["orchestrator"]
    if ($rawOrch -is [System.Collections.IDictionary]) {
        foreach ($k in $rawOrch.Keys) {
            $ExistingOrch[$k] = $rawOrch[$k]
        }
    } elseif ($null -ne $rawOrch.PSObject) {
        foreach ($prop in $rawOrch.PSObject.Properties) {
            $ExistingOrch[$prop.Name] = $prop.Value
        }
    }
}
$ExistingOrch["planner"] = "gemini-4-neon-xhigh"
$ExistingOrch["executor"] = "gemini-4-hydrogen-high"
$AgyCliObj["model"] = "gemini-pro-orchestrator-neon"
$AgyCliObj["agentMode"] = "auto"
$AgyCliObj["enableTerminalSandbox"] = $true
$AgyCliObj["allowNonWorkspaceAccess"] = $false
$AgyCliObj["orchestrator"] = $ExistingOrch
$AgyCliContent = ConvertTo-JsonStrict -InputObject $AgyCliObj -TargetPath $AgyCliSettingsTarget
[void](Write-Utf8NoBomIfChanged -Path $AgyCliSettingsTarget -Content $AgyCliContent -SkipBackup:$AgyCliBackedUpInvalid)

# 2. Preserve global OpenCode user config (do not overwrite ~/.config/opencode/opencode.json with workspace-relative repo paths)
New-Item -ItemType Directory -Path $OpenCodeConfigDir -Force | Out-Null

# 2a. Provision pi 1.7.0 global MCP config cleanly from tracked .pi/mcp.json (6/6 stdio MCP parity)
New-Item -ItemType Directory -Path $PiAgentDir -Force | Out-Null
$RepoPiMcpRaw = Get-Content -LiteralPath $RepoPiMcpJson -Raw -Encoding UTF8
[void](Write-Utf8NoBomIfChanged -Path $PiMcpTarget -Content $RepoPiMcpRaw)

# 2b. Purge legacy OMC/OMX/codex@openai-codex hook caches & scrub legacy hooks/plugin keys (never touching ~/.orca/agent-hooks, native hooks, or omp)
foreach ($hookSpec in $UserHookConfigSpecs) {
    if ($hookSpec.Path -eq $AgySettingsTarget) { continue }
    $scrubRes = Invoke-ScrubClaudeSettingsLegacyHooks -SettingsPath $hookSpec.Path -IsDedicatedHooksFile:([bool]$hookSpec.IsDedicatedHooksFile)
    $PurgedLegacyCount += [int]$scrubRes.LegacyFound
}
foreach ($legacyPath in $LegacyHookCaches) {
    if (Test-Path -LiteralPath $legacyPath) {
        Remove-Item -LiteralPath $legacyPath -Recurse -Force -ErrorAction SilentlyContinue
        $PurgedLegacyCount++
    }
}

# 3. Sync vetted standalone skills strictly from $RepoRoot\.claude\skills across AGY, Claude, and Codex
$SyncedSkillsCount = 0
if (-not $SkipSkillsSync -and $LockedSkills.Count -gt 0 -and (Test-Path -LiteralPath $SkillsSourceDir)) {
    foreach ($tRoot in $SkillTargets) {
        New-Item -ItemType Directory -Path $tRoot -Force | Out-Null
    }
    foreach ($skillName in $LockedSkills) {
        $srcSkill = Join-Path $SkillsSourceDir $skillName
        if (-not (Test-Path -LiteralPath $srcSkill)) { continue }
        $SyncedSkillsCount++
        foreach ($tRoot in $SkillTargets) {
            $dstSkill = Join-Path $tRoot $skillName
            if ($srcSkill.TrimEnd('\') -eq $dstSkill.TrimEnd('\')) { continue }
            New-Item -ItemType Directory -Path $dstSkill -Force | Out-Null
            Copy-Item -Path (Join-Path $srcSkill "*") -Destination $dstSkill -Recurse -Force
        }
    }
}

# 4. Verify Orca CLI + worktree discovery (read-only)
$OrcaWorktrees = 0
if ($CliChecks["orca"]) {
    try {
        $wtJson = orca worktree list --json | ConvertFrom-Json
        if ($wtJson.ok) {
            $OrcaWorktrees = [int]$wtJson.result.totalCount
        }
    } catch {
        Write-Verbose "Orca daemon not running or unreachable; skipped live worktree count."
    }
}

Write-Host ("[GRAND-RESET 02 OK] Standalone Zero-Hook AGY + 4-Runtime MCPs synced (hooks_zero={0}) | PurgedLegacy={1} | LockedSkills={2}/{3} | OrcaWorktrees={4} | LivePorts=0" -f `
    $HooksZero, $PurgedLegacyCount, $SyncedSkillsCount, $LockedSkills.Count, $OrcaWorktrees) -ForegroundColor Green
