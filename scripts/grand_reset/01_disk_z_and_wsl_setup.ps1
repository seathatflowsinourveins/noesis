#Requires -Version 7.0
<#
.SYNOPSIS
    Idempotent Disk-Z folder tree & WSL2 Noesis-SOTA bootstrap for noesis — Tier-0 SOTA.
.DESCRIPTION
    Initializes $RepoRoot (historically the Disk-Z checkout Z:\noesis, now a cold archive), Z:\sota-data\{prewall-lake,manifests,mlflow,duckdb,logs},
    Z:\sota-cache, and Z:\archive without formatting/wiping disks or shutting down WSL.
    Bootstraps WSL2 distro via scripts/grand_reset/01_wsl_bootstrap.sh.
    Both tiers are physically on Disk Z. Keep Orca worktrees and Linux caches on the distro's
    native ext4; use the Windows mount for the canonical archive and cross-OS artifacts only.
#>
[CmdletBinding()]
param(
    [string]$DataRoot = $(if ($env:TIER0_DATA_ROOT) { $env:TIER0_DATA_ROOT } else { "Z:\sota-data" }),
    [string]$CacheRoot = "Z:\sota-cache",
    [string]$ArchiveRoot = "Z:\archive",
    [string]$WslDistro = $(if ($env:TIER0_WSL_DISTRO) { $env:TIER0_WSL_DISTRO } else { "Noesis-SOTA" }),
    [string]$WslUser = $(if ($env:TIER0_WSL_USER) { $env:TIER0_WSL_USER } else { 'sota' }),
    [ValidateRange(1, 1024)][int]$Processors,
    [ValidateRange(1, 65535)][int]$MemoryGB,
    [switch]$DryRun
)

# WSL configfile.cpp parses a logical value across escaped newlines. Keep the
# original physical lines too: unrelated settings must survive a merge verbatim.
function Read-WslConfigLines([string]$Path) {
    # Decode UTF-8 explicitly: BOM-based UTF-16 autodetection could hide NUL bytes.
    $bytes = [IO.File]::ReadAllBytes($ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Path))
    $text = [Text.UTF8Encoding]::new($false, $true).GetString($bytes)
    if ($text.StartsWith([char]0xFEFF)) { $text = $text.Substring(1) }
    if ([regex]::IsMatch($text, '\x00|\r(?!\n)')) { throw 'Bare CR or NUL in .wslconfig.' }
    # Keep the empty field after a terminal newline: a final backslash can consume it.
    if ($text.Length) { [regex]::Split($text, '\r?\n') }
}

function Read-WslConfigRecords([string[]]$Lines) {
    $seen = [Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)
    $escapes = [Collections.Generic.Dictionary[char,char]]::new()
    $escapes.Add('\', '\'); $escapes.Add('"', '"')
    $escapes.Add('n', "`n"); $escapes.Add('t', "`t"); $escapes.Add('b', "`b")
    for ($i = 0; $i -lt $Lines.Count; $i++) {
        $first = $i
        $header = $key = $value = $comment = $null
        $line = $Lines[$i]
        $field = [regex]::Match($line, '\A[ \t]*([A-Za-z][A-Za-z0-9]*)[ \t]*=[ \t]*(.*)\z')
        if ($field.Success) {
            $key, $raw = $field.Groups[1].Value, $field.Groups[2].Value
            $decoded = [Text.StringBuilder]::new()
            $length = 0
            $quoted = $false
            for ($j = 0; $j -lt $raw.Length; $j++) {
                $ch = $raw[$j]
                if ($ch.Equals([char]'#') -and -not $quoted) { $comment = $raw.Substring($j); break }
                if ($ch.Equals([char]'"')) { $quoted = -not $quoted }
                elseif ($ch.Equals([char]'\')) {
                    if (++$j -eq $raw.Length) {
                        $length = $decoded.Length # The backslash makes preceding whitespace significant.
                        if (++$i -ge $Lines.Count) { throw "Unterminated continuation at line $($first + 1)" }
                        $raw = $Lines[$i]; $j = -1
                        continue
                    }
                    $escaped = [char]0
                    if (-not $escapes.TryGetValue($raw[$j], [ref]$escaped)) {
                        throw "Invalid WSL escape at line $($i + 1)"
                    }
                    [void]$decoded.Append($escaped)
                } else { [void]$decoded.Append($ch) }
                if (-not ($ch.Equals([char]' ') -or $ch.Equals([char]"`t"))) { $length = $decoded.Length }
            }
            if ($quoted) { throw "Unclosed WSL quote at line $($first + 1)" }
            $value = $decoded.ToString(0, $length)
        } elseif (-not [regex]::IsMatch($line, '\A[ \t]*(?:#.*)?\z')) {
            # Neither a field, blank nor comment: only an ASCII section header is valid.
            $match = [regex]::Match($line, '\A[ \t]*\[([A-Za-z][A-Za-z0-9]*)\][ \t]*(?:#.*)?\z')
            if (-not $match.Success) { throw "Invalid .wslconfig record at line $($first + 1)" }
            $header = $match.Groups[1].Value.ToLowerInvariant()
            if (([string]::Equals($header, 'wsl2', [StringComparison]::Ordinal) -or
                 [string]::Equals($header, 'experimental', [StringComparison]::Ordinal)) -and -not $seen.Add($header)) {
                throw "Duplicate [$header] in .wslconfig; resolve before applying."
            }
        }
        [pscustomobject]@{ Lines = $Lines[$first..$i]; Header = $header; Key = $key; Value = $value; Comment = $comment }
    }
}

function Test-WslConfigNumber([string]$Value, [string]$Pattern, [int]$Maximum) {
    $match = [regex]::Match($Value, $Pattern, [Text.RegularExpressions.RegexOptions]::CultureInvariant)
    $number = 0
    return ($match.Success -and
        [int]::TryParse($match.Groups[1].Value, [Globalization.NumberStyles]::None, [Globalization.CultureInfo]::InvariantCulture, [ref]$number) -and
        $number -ge 1 -and $number -le $Maximum)
}

# Dot-sourcing imports only the reader, never workstation setup.
if ($MyInvocation.InvocationName -eq '.') { return }

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$ScriptRepoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$RepoRoot = if ($env:TIER0_REPO_ROOT -and (Test-Path (Join-Path $env:TIER0_REPO_ROOT "src\tier0_sota"))) {
    $env:TIER0_REPO_ROOT
} else {
    $ScriptRepoRoot
}
$ForbiddenLivePorts = @(4001, 7496, 8798, 8796)

$Connections = @(Get-NetTCPConnection -ErrorAction Stop)
if ($Connections.Count -eq 0) {
    throw "Fail-closed: Get-NetTCPConnection returned no rows."
}
foreach ($Connection in $Connections) {
    foreach ($Port in @($Connection.LocalPort, $Connection.RemotePort)) {
        if ($Port -notmatch '^[0-9]{1,5}$' -or [int]$Port -gt 65535) {
            throw "Fail-closed: unreadable TCP port."
        }
        if ([int]$Port -in $ForbiddenLivePorts) {
            throw "Fail-closed: forbidden live broker port detected ($Port)."
        }
    }
    if ([int]$Connection.LocalPort -eq 0) { throw "Fail-closed: invalid local TCP port." }
}

# Size from physical host capacity, not the previous WSL VM limits. On small hosts
# cap the CPU floor at the available count and fall back to half RAM if the reserve won't fit.
if (-not $Processors -or -not $MemoryGB) {
    try {
        $system = Get-CimInstance Win32_ComputerSystem -ErrorAction Stop
        $threads = [int]$system.NumberOfLogicalProcessors
        $totalGB = [int][math]::Floor($system.TotalPhysicalMemory / 1GB)
        if ($threads -lt 1 -or $totalGB -lt 1) { throw 'Incomplete host capacity' }
    } catch {
        Write-Warning 'Host capacity unavailable; using conservative limits. Override with -Processors and -MemoryGB.'
        $threads = [Environment]::ProcessorCount
        $totalGB = 2
    }
    if (-not $Processors) { $Processors = [math]::Min(1024, [math]::Min($threads, [math]::Max(8, $threads - 4))) }
    if (-not $MemoryGB) {
        $MemoryGB = if ($totalGB -gt 20) {
            [math]::Min(65535, [math]::Min($totalGB - 20, [math]::Floor($totalGB * 0.85)))
        } else { [math]::Max(1, [math]::Floor($totalGB / 2)) }
    }
}

$settings = [ordered]@{
    wsl2 = [ordered]@{ processors = $Processors; memory = "${MemoryGB}GB"; swap = '32GB';
        swapFile = 'Z:\\WSL\\swap\\swap.vhdx'; dnsTunneling = 'true'; localhostForwarding = 'true' }
    experimental = [ordered]@{ autoMemoryReclaim = 'gradual'; sparseVhd = 'true' }
}

function Merge-WslSettings([string[]]$Lines, $Settings) {
    # Keep comments, custom kernels, network settings and unrelated sections. Replace
    # only the keys we own, in their proper INI sections, without appending duplicates.
    $seen = [Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)
    $owned = [hashtable]::new([StringComparer]::OrdinalIgnoreCase)
    foreach ($group in $Settings.Values) { foreach ($key in $group.Keys) { $owned[$key] = $true } }
    $section = ''
    foreach ($record in Read-WslConfigRecords $Lines) {
        if ($record.Header) {
            $section = $record.Header
            $record.Lines
            if ($Settings.Contains($section)) {
                [void]$seen.Add($section)
                foreach ($kv in $Settings[$section].GetEnumerator()) { "$($kv.Key)=$($kv.Value)" }
            }
        } elseif ($Settings.Contains($section) -and $record.Key -and $owned.ContainsKey($record.Key)) {
            # WSL takes the first spelling it sees, including a moved experimental
            # alias. Drop both spellings, keeping trailing # comments as own lines.
            if ($record.Comment) { $record.Comment }
            continue
        } else { $record.Lines }
    }
    foreach ($name in $Settings.Keys) {
        if (-not $seen.Contains($name)) {
            "[$name]"
            foreach ($kv in $Settings[$name].GetEnumerator()) { "$($kv.Key)=$($kv.Value)" }
        }
    }
}

Write-Host "WSL2 plan: processors=$Processors memory=${MemoryGB}GB swap=32GB (applies at the next operator-controlled WSL start)."
Write-Host @"
Two-tier storage, 100% on Disk Z:
  Hot: native ext4 (expected Z:\WSL\$WslDistro\ext4.vhdx; 1,150 MiB/s; 0.011 ms/stat).
       ~/workspaces (Orca, $WslUser), ~/.cache/noesis-hot-lake/derived/ (SHA-256 verified on sync),
       ~/.cache/{uv,noesis-venvs,duckdb-tmp,polars-tmp,huggingface,torch,trivy,noesis}, ~/tier0-sota-state, /var/lib/docker.
  Cold/shared: Z:\ (/mnt/z) NTFS: Z:\WSL backing VHDs, Z:\sota-data\prewall-lake canonical archive,
       Z:\noesis Windows anchor, TradingView and PowerShell artifacts.
"@

$Dirs = @(
    $RepoRoot,
    'Z:\WSL\swap',
    $DataRoot,
    (Join-Path $DataRoot "prewall-lake"),
    (Join-Path $DataRoot "manifests"),
    (Join-Path $DataRoot "mlflow"),
    (Join-Path $DataRoot "duckdb"),
    (Join-Path $DataRoot "logs"),
    $CacheRoot,
    (Join-Path $CacheRoot "uv"),
    (Join-Path $CacheRoot "uv-python"),
    $ArchiveRoot
)

foreach ($dir in $Dirs) {
    if ($DryRun) {
        Write-Host "[DRY-RUN] Ensure directory: $dir" -ForegroundColor Cyan
    } elseif (-not (Test-Path -LiteralPath $dir)) {
        New-Item -ItemType Directory -Path $dir -Force | Out-Null
        Write-Host "[CREATED] $dir" -ForegroundColor Green
    } else {
        Write-Host "[OK] Exists: $dir" -ForegroundColor DarkGray
    }
}

$BootstrapWin = Join-Path $RepoRoot "scripts\grand_reset\01_wsl_bootstrap.sh"
if (-not (Test-Path -LiteralPath $BootstrapWin)) {
    throw "Missing WSL bootstrap script: $BootstrapWin"
}
$RepoWsl = "/mnt/" + $RepoRoot.Substring(0, 1).ToLowerInvariant() + $RepoRoot.Substring(2).Replace("\", "/")
$BootstrapWsl = "$RepoWsl/scripts/grand_reset/01_wsl_bootstrap.sh"

$configPath = Join-Path $env:USERPROFILE '.wslconfig'
$existing = @(if (Test-Path -LiteralPath $configPath) { Read-WslConfigLines $configPath })
$updated = @(Merge-WslSettings $existing $settings)
if (-not [string]::Equals(($existing -join "`n"), ($updated -join "`n"), [StringComparison]::Ordinal)) {
    if ($DryRun) { Write-Host "[DRY-RUN] Would update $configPath" } else {
        $temp = "$configPath.$([guid]::NewGuid()).tmp"
        try {
            $text = $updated -join [Environment]::NewLine
            if ($updated[-1].Length) { $text += [Environment]::NewLine }
            [IO.File]::WriteAllText($temp, $text)
            [IO.File]::Move($temp, $configPath, $true)
        } finally { [IO.File]::Delete($temp) }
    }
}

if ($DryRun) {
    Write-Host "[DRY-RUN] Would run: wsl -d $WslDistro -u $WslUser -- bash $BootstrapWsl $RepoWsl" -ForegroundColor Cyan
    Write-Host "[VERDICT: DRY-RUN-OK] Disk-Z & WSL2 bootstrap plan verified (live_ports=0)." -ForegroundColor Green
    exit 0
}

& wsl -d $WslDistro -u $WslUser -- bash $BootstrapWsl $RepoWsl
if ($LASTEXITCODE -ne 0) {
    throw "01_wsl_bootstrap.sh failed with exit code $LASTEXITCODE"
}
Write-Host "[VERDICT: PASS] Disk-Z & WSL2 Noesis-SOTA bootstrap complete." -ForegroundColor Green
