Import-Module "$PSScriptRoot/../../scripts/windows_hardening/NoesisWindowsHardening.psm1"
Describe 'Recovery safeguards' {
    InModuleScope NoesisWindowsHardening {
        It 'checks signed reviewed script identity, route digest and affirmative self-test' {
            $pin='1'*64
            $spec=@{ServeDigest=$pin;RestartDigest=$pin}
            $proof=@{ServeDigest=$pin;RestartDigest=$pin;SelfTest='ok=True pending=False'}
            Assert-Review $spec $proof
            foreach ($field in 'SelfTest','ServeDigest','RestartDigest') {
                $bad=$proof.Clone()
                $bad[$field]='other'
                { Assert-Review $spec $bad } | Should -Throw
            }
        }
        It 'will not consume a one-use baseline after a scheme change' {
            Mock Get-Stage { 'fixture' }
            Mock Get-HostPin { 'fixture' }
            Mock Get-StagePhase { 'Captured' }
            Mock Write-StageFile {}
            Mock Get-Observation { @{Scheme='other'} }
            $spec=@{Kind='Ups';Instance='USB\VID_0001&PID_0002\A'}
            $baseline=@{Device='fixture';Scheme=[guid]::NewGuid().ToString();BATACTIONCRIT=2;BATLEVELLOW=20;BATLEVELCRIT=10}
            $script:saved=[Text.Encoding]::UTF8.GetBytes((Get-Canonical @{Host='fixture';Before=$baseline;Spec=$spec}))
            Mock Read-StageFile { $script:saved }
            { Invoke-Plane3 Undo $spec @{} (Get-Digest $script:saved) -Confirm:$false } | Should -Throw '*rollback state*'
            Should -Invoke Write-StageFile -Times 0 -Exactly
        }
        It 'checks the entire stage including unexpected late files' {
            $path=Join-Path $TestDrive 'stage'
            $null=[IO.Directory]::CreateDirectory($path)
            Mock Assert-StageItem {}
            $spec=@{Kind='Driver'}
            Get-StagePhase $path $spec | Should -Be 'Empty'
            foreach ($phase in 'Captured','Undoing','Restored') {
                [IO.File]::WriteAllText((Join-Path $path "$phase.json"),'{}')
                Get-StagePhase $path $spec | Should -Be $phase
            }
            [IO.File]::WriteAllText((Join-Path $path 'late.bin'),'')
            { Get-StagePhase $path $spec } | Should -Throw
        }
        It 'fails on post-write driver drift before reporting success' {
            Mock Assert-Mutation {}
            Mock Invoke-SystemTool {}
            Mock Get-RegistryEntry { @{Kind='DWord';Value=2} }
            Mock Invoke-SystemTool { 'START_TYPE : 2 AUTO_START' } -ParameterFilter { !$Write }
            { Invoke-Transition @{Kind='Driver'} @{Start=2} @{} } | Should -Throw '*drift*'
        }
        It 'round trips all five crash settings including absent entries' {
            $spec=@{Kind='Crash';FilterPages=1}
            $base=@{}
            foreach ($key in (Get-RegistryTarget $spec).Keys) { $base[$key]=@{Kind='Absent';Value=0} }
            $script:observed=$base.Clone()
            Mock Assert-Mutation {}
            Mock Get-Observation { $script:observed }
            Mock Invoke-NativeChange { $script:observed=$Desired }
            Invoke-Transition $spec $base @{}
            $script:observed.FilterPages.Value | Should -Be 1
            Invoke-Transition $spec $base @{} -Undo
            Assert-Same $script:observed $base
            Should -Invoke Assert-Mutation -Exactly -Times 10
        }
        It 'verifies WSL bytes beyond the two requested keys' {
            $ini=[Text.Encoding]::UTF8.GetBytes("[wsl2]`nfirewall=false`n[experimental]`nautoMemoryReclaim=disabled`n")
            $ok=ConvertTo-WslConfig $ini
            Assert-WslConfig $ini $ok
            foreach ($value in 'wrong','missing','extra') {
                $text=[Text.Encoding]::UTF8.GetString($ok)
                $bad=switch ($value) {
                    'wrong' { $text.Replace('gradual','disabled') }
                    'missing' { $text.Replace('firewall=true','') }
                    'extra' { $text+"`n" }
                }
                { Assert-WslConfig $ini ([Text.Encoding]::UTF8.GetBytes($bad)) } | Should -Throw
            }
        }
    }
}
