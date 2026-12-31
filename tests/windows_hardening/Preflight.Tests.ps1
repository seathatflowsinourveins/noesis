Describe 'Windows preflight decisions' {
    BeforeAll {
        $source = "$PSScriptRoot/../../scripts/preflight_resume.ps1"
        $errors = $null
        $ast = [System.Management.Automation.Language.Parser]::ParseFile($source, [ref]$null, [ref]$errors)
        if ($errors.Count) { throw 'Preflight parse failed' }
        $statements = $ast.EndBlock.Statements

        # Require unique, consecutive top-level statements. Execute only their original text.
        function Get-PreflightBlock([string[]]$Prefixes) {
            $previous = -1
            $text = foreach ($prefix in $Prefixes) {
                $nodes = @($statements.Where({ ($_.Extent.Text -replace '\s+', ' ').StartsWith($prefix) }))
                if ($nodes.Count -ne 1) { throw "Expected one preflight statement starting with $prefix" }
                $index = $statements.IndexOf($nodes[0])
                if ($previous -ge 0 -and $index -ne $previous + 1) { throw "Unexpected statement before $prefix" }
                $previous = $index
                $nodes[0].Extent.Text
            }
            if (!$text) { throw 'Empty preflight selection' }
            [scriptblock]::Create($text -join "`n")
        }

        . (Get-PreflightBlock 'function Record-Gate {')
        . (Get-PreflightBlock 'function Resolve-PreflightVerdict {')
        $lanes = Get-PreflightBlock '$CandidateLanes = '
        $verdictBlock = Get-PreflightBlock @(
            '$GatesPassed = ', '$GatesTotal = ', '$VerdictInfo = ', '$AllPassed = ', '$Verdict = ', '$ReadyLanes = '
        )
        # A separate script scope lets the real exits return to Pester without spawning pwsh.
        $exitScript = "$TestDrive/decision.ps1"
        $decision = Get-PreflightBlock @('if (-not $AllPassed)', 'exit 0')
        if ($statements[-1].Extent.Text -ne 'exit 0') { throw 'Unexpected preflight tail' }
        Set-Content -LiteralPath $exitScript -Value $decision.ToString()

        function Assert-Outcome($Name, $Outcome) {
            . $lanes
            . $verdictBlock
            # Preserve the caller's exit state, including an initially absent LASTEXITCODE.
            $saved = Get-Variable LASTEXITCODE -Scope Global -ErrorAction SilentlyContinue
            if ($saved) { $priorCode = $saved.Value }
            try {
                Set-Variable LASTEXITCODE -Scope Global -Value -1
                & $exitScript
                $code = Get-Variable LASTEXITCODE -Scope Global -ValueOnly
            } finally {
                if ($saved) { Set-Variable LASTEXITCODE -Scope Global -Value $priorCode }
                else { Remove-Variable LASTEXITCODE -Scope Global }
            }
            $GatesTotal | Should -Be 1
            $GatesPassed | Should -Be ([int]($Outcome -eq 'PASS'))
            $Gates[$Name].ok | Should -Be ($Outcome -eq 'PASS')
            ($ReadyLanes -is [string[]]) | Should -BeTrue
            if ($Outcome -eq 'PASS') {
                $Failures.Count | Should -Be 0
                $Verdict | Should -BeExactly 'PASS'
                $ReadyLanes | Should -Be @('sim-backtest', 'paper', 'half-auto-tv', 'live')
                $code | Should -Be 0
            } else {
                $Failures.Count | Should -Be 1
                $Failures[0] | Should -BeLike "${Name}: *"
                $Verdict | Should -BeExactly 'FAIL'
                $ReadyLanes.Count | Should -Be 0
                $code | Should -Be 1
            }
        }

        # Shadow the static API in the same scope that compiles the persisted lookup and gate.
        $scopeDouble = {
            class Environment {
                static [hashtable] $Values
                static [object] GetEnvironmentVariable([string]$Name, [string]$Scope) {
                    if ($Name -ne 'TIER0_DATA_ROOT') { throw 'Unexpected variable' }
                    return [Environment]::Values[$Scope]
                }
            }
            [Environment]::Values = @{ User=$fixture.userRoot; Machine=$fixture.machine; Process=$fixture.session }
        }
        $lookup = Get-PreflightBlock 'function Get-PersistedEnvValue {'
        $gate7 = Get-PreflightBlock @(
            '$ExpectedEnv = ', '$EnvReport = ', '$EnvOk = ', 'foreach ($k in $ExpectedEnv.Keys)',
            '$StaleSessionVars = ', 'Record-Gate -Name "disk_z_env"'
        )
        $script:directory = [scriptblock]::Create(@($scopeDouble, $lookup, $gate7) -join "`n")
    }

    BeforeEach {
        $script:Json = $true
        $script:Failures = [System.Collections.Generic.List[string]]::new()
        $script:Gates = [ordered]@{}
    }

    It 'Gate 7 - <case>' -ForEach @(
        @{ case='User wins over wrong Machine'; userRoot='Z:\sota-data'; machine='other'; session='Z:\sota-data'; persisted='Z:\sota-data'; persistedOk=$true; stale=$false; kind='directory'; result='PASS' }
        @{ case='whitespace User falls back to Machine'; userRoot='  '; machine='Z:\sota-data'; session='Z:\sota-data'; persisted='Z:\sota-data'; persistedOk=$true; stale=$false; kind='directory'; result='PASS' }
        @{ case='stale session cannot veto User'; userRoot='Z:\sota-data'; session='stale'; persisted='Z:\sota-data'; persistedOk=$true; stale=$true; kind='directory'; result='PASS' }
        @{ case='wrong User overrides correct Machine'; userRoot='other'; machine='Z:\sota-data'; session='Z:\sota-data'; persisted='other'; persistedOk=$false; stale=$false; kind='directory'; result='FAIL' }
        @{ case='process only'; session='Z:\sota-data'; persisted=''; persistedOk=$false; stale=$false; kind='directory'; result='FAIL' }
        @{ case='unset'; persisted=''; persistedOk=$false; stale=$true; kind='directory'; result='FAIL' }
        @{ case='absent'; userRoot='Z:\sota-data'; persisted='Z:\sota-data'; persistedOk=$true; stale=$true; kind='absent'; result='FAIL' }
        @{ case='file'; userRoot='Z:\sota-data'; persisted='Z:\sota-data'; persistedOk=$true; stale=$true; kind='file'; result='FAIL' }
        @{ case='junction'; userRoot='Z:\sota-data'; persisted='Z:\sota-data'; persistedOk=$true; stale=$true; kind='junction'; result='FAIL' }
        @{ case='symlink'; userRoot='Z:\sota-data'; persisted='Z:\sota-data'; persistedOk=$true; stale=$true; kind='symlink'; result='FAIL' }
        @{ case='persisted identical'; userRoot='Z:\sota-data'; session='Z:\sota-data'; persisted='Z:\sota-data'; persistedOk=$true; stale=$false; kind='directory'; result='PASS' }
        @{ case='persisted case only'; userRoot='z:\SOTA-DATA'; session='Z:\sota-data'; persisted='z:\SOTA-DATA'; persistedOk=$true; stale=$false; kind='directory'; result='PASS' }
        @{ case='persisted trailing ASCII space'; userRoot='Z:\sota-data '; session='Z:\sota-data'; persisted='Z:\sota-data '; persistedOk=$false; stale=$false; kind='directory'; result='FAIL' }
        @{ case='persisted changed character'; userRoot='Z:\sota-date'; session='Z:\sota-data'; persisted='Z:\sota-date'; persistedOk=$false; stale=$false; kind='directory'; result='FAIL' }
        @{ case='persisted embedded U+00AD'; userRoot="Z:\sota-$([char]0x00AD)data"; session='Z:\sota-data'; persisted="Z:\sota-$([char]0x00AD)data"; persistedOk=$false; stale=$false; kind='directory'; result='FAIL' }
        @{ case='persisted embedded U+200B'; userRoot="Z:\sota-$([char]0x200B)data"; session='Z:\sota-data'; persisted="Z:\sota-$([char]0x200B)data"; persistedOk=$false; stale=$false; kind='directory'; result='FAIL' }
        @{ case='session identical'; userRoot='Z:\sota-data'; session='Z:\sota-data'; persisted='Z:\sota-data'; persistedOk=$true; stale=$false; kind='directory'; result='PASS' }
        @{ case='session case only'; userRoot='Z:\sota-data'; session='z:\SOTA-DATA'; persisted='Z:\sota-data'; persistedOk=$true; stale=$false; kind='directory'; result='PASS' }
        @{ case='session trailing ASCII space'; userRoot='Z:\sota-data'; session='Z:\sota-data '; persisted='Z:\sota-data'; persistedOk=$true; stale=$true; kind='directory'; result='PASS' }
        @{ case='session changed character'; userRoot='Z:\sota-data'; session='Z:\sota-date'; persisted='Z:\sota-data'; persistedOk=$true; stale=$true; kind='directory'; result='PASS' }
        @{ case='session embedded U+00AD'; userRoot='Z:\sota-data'; session="Z:\sota-$([char]0x00AD)data"; persisted='Z:\sota-data'; persistedOk=$true; stale=$true; kind='directory'; result='PASS' }
        @{ case='session embedded U+200B'; userRoot='Z:\sota-data'; session="Z:\sota-$([char]0x200B)data"; persisted='Z:\sota-data'; persistedOk=$true; stale=$true; kind='directory'; result='PASS' }
        @{ case='blank User keeps padded Machine raw'; userRoot='   '; machine='Z:\sota-data '; session='Z:\sota-data'; persisted='Z:\sota-data '; persistedOk=$false; stale=$false; kind='directory'; result='FAIL' }
    ) {
        $fixture = $_
        & {
            function Test-FixturePath($LiteralPath, $PathType) {
                if ($LiteralPath -ne 'Z:\sota-data') { throw 'Unexpected path' }
                return $kind -ne 'absent' -and ($PathType -ne 'Container' -or $kind -ne 'file')
            }
            function Get-FixtureItem($LiteralPath) {
                if ($LiteralPath -ne 'Z:\sota-data') { throw 'Unexpected item' }
                $attributes = [IO.FileAttributes]::Directory
                if ($kind -eq 'file') { $attributes = [IO.FileAttributes]::Archive }
                if ($kind -in 'junction','symlink') { $attributes = $attributes -bor [IO.FileAttributes]::ReparsePoint }
                [pscustomobject]@{ Attributes=$attributes }
            }
            Set-Alias Test-Path Test-FixturePath -Scope Local
            Set-Alias Get-Item Get-FixtureItem -Scope Local
            . $script:directory
        }
        Assert-Outcome disk_z_env $result
        $gate = $Gates.disk_z_env
        $gate.scope | Should -BeExactly 'windows_directory_only'
        $report = $gate.variables.TIER0_DATA_ROOT
        $report.persisted | Should -BeExactly $persisted
        $report.persisted_ok | Should -Be $persistedOk
        $report.process | Should -BeExactly ([string]$fixture.session)
        $report.session_stale | Should -Be $stale
        $report.real_directory | Should -Be ($kind -eq 'directory')
        $report.redirect | Should -Be ($kind -in 'junction','symlink')
    }
}
