Import-Module "$PSScriptRoot/../../scripts/windows_hardening/NoesisWindowsHardening.psm1"
Describe 'Custody and admission' {
    InModuleScope NoesisWindowsHardening {
        It 'checks every byte of a pinned manifest and rejects duplicate keys' {
            $bytes=[Text.Encoding]::UTF8.GetBytes('{"Spec":{"Kind":"Driver"},"Before":{"Start":0},"Host":"fixture"}')
            $pin=Get-Digest $bytes
            (Read-Manifest $bytes $pin).Before.Start | Should -Be 0
            $bytes[2]=65
            { Read-Manifest $bytes $pin } | Should -Throw
            $bad=[Text.Encoding]::UTF8.GetBytes('{"Spec":1,"Spec":2,"Host":"fixture","Before":{}}')
            { Read-Manifest $bad (Get-Digest $bad) } | Should -Throw
        }
        It 'rejects inherited, extra or propagating permissions' {
            $rules=@(foreach ($sid in 'S-1-5-18','S-1-5-32-544') {
                @{IdentityReference=@{Value=$sid};AccessControlType='Allow';FileSystemRights='FullControl'
                    IsInherited=$false;InheritanceFlags=0;PropagationFlags=0}
            })
            Assert-AccessRule $rules $false
            { Assert-AccessRule $rules $true } | Should -Throw
            foreach ($prop in 'IsInherited','InheritanceFlags','PropagationFlags') {
                $original=$rules[0][$prop]
                $rules[0][$prop]=1
                { Assert-AccessRule $rules $false } | Should -Throw
                $rules[0][$prop]=$original
            }
            { Assert-AccessRule ($rules+$rules) $false } | Should -Throw
        }
        It 'holds verified bytes and rejects changed packages' {
            $path=Join-Path $TestDrive 'fixture.bin'
            [IO.File]::WriteAllBytes($path,[byte[]](1,2,3))
            $pin=Get-Digest ([byte[]](1,2,3))
            $stream=Open-PinnedFile $path $pin
            try { $stream.CanRead | Should -BeTrue } finally { $stream.Dispose() }
            [IO.File]::WriteAllBytes($path,[byte[]](1,2))
            { Open-PinnedFile $path $pin } | Should -Throw
        }
        Context 'Exporter Undo' {
            BeforeAll {
                $script:originalMsi=$script:MsiDigest
                $script:originalExe=$script:ExeDigest
                if (!$IsWindows) {
                    foreach ($cmd in 'Get-NetFirewallRule','Get-CimInstance') {
                        Set-Item "Function:$cmd" -Value {
                            param($ClassName,$OperationTimeoutSec,$PolicyStore,$Direction)
                            throw "Unexpected query $ClassName $OperationTimeoutSec $PolicyStore $Direction"
                        }
                    }
                }
            }
            AfterAll {
                $script:MsiDigest=$script:originalMsi
                $script:ExeDigest=$script:originalExe
            }
            BeforeEach {
                $testMsi=Join-Path $TestDrive $script:Package
                $testExe=Join-Path $TestDrive 'windows_exporter.exe'
                [IO.File]::WriteAllBytes($testMsi,[byte[]](1,2,3))
                [IO.File]::WriteAllBytes($testExe,[byte[]](4,5,6))
                $script:MsiDigest=Get-Digest ([IO.File]::ReadAllBytes($testMsi))
                $script:ExeDigest=Get-Digest ([IO.File]::ReadAllBytes($testExe))
                Mock Get-Stage { $TestDrive }
                Mock Assert-StageItem {}
                Mock Get-ExporterPath { $testExe }
                Mock Invoke-SystemTool { throw 'Unexpected dispatch' }
            }
            It 'releases the executable for deletion while keeping the staged MSI pinned during /x' {
                if ($IsWindows) {
                    # Reproduce the old sharing violation with the same handle and fixture.
                    $binary=Open-PinnedFile $testExe $script:ExeDigest
                    try { { [IO.File]::Delete($testExe) } | Should -Throw } finally { $binary.Dispose() }
                }
                Mock Invoke-SystemTool {
                    if ($IsWindows) {
                        { [IO.File]::Delete($testMsi) } | Should -Throw
                    } else {
                        # POSIX unlink permits open readers. An exclusive open detects a lingering pin.
                        [IO.File]::Open($testExe,'Open','Read','None').Dispose()
                    }
                    [IO.File]::Delete($testExe)
                    Test-Path -LiteralPath $testExe | Should -BeFalse
                } -ParameterFilter { $Arguments[0] -eq '/x' }
                Invoke-ExporterChange $false @{}
                Should -Invoke Invoke-SystemTool -Exactly -Times 1 -ParameterFilter {
                    $Tool -eq 'msiexec.exe' -and $Write -and $Arguments.Count -eq 4 -and
                    $Arguments[0] -eq '/x' -and $Arguments[1] -eq $testMsi -and
                    $Arguments[2] -eq '/qn' -and $Arguments[3] -eq '/norestart'
                }
                [IO.File]::Delete($testMsi)
                Test-Path -LiteralPath $testMsi | Should -BeFalse
            }
            It 'rejects a one-byte executable change before dispatch' {
                $bytes=[IO.File]::ReadAllBytes($testExe)
                $bytes[0]=$bytes[0] -bxor 1
                [IO.File]::WriteAllBytes($testExe,$bytes)
                { Invoke-ExporterChange $false @{} } | Should -Throw 'Payload digest mismatch'
                Should -Invoke Invoke-SystemTool -Exactly -Times 0
                [IO.File]::ReadAllBytes($testExe) | Should -Be $bytes
            }
            It 'recognizes the absent baseline only after the executable is gone' {
                Mock Get-NetFirewallRule {}
                Mock Get-CimInstance {}
                Mock Get-ItemProperty {}
                Mock Get-Listener {}
                { Get-ExporterState } | Should -Throw 'Incomplete or unexpected installation'
                [IO.File]::Delete($testExe)
                $digest=Get-Digest ([Text.Encoding]::UTF8.GetBytes('[]'))
                Assert-Same (Get-ExporterState) @{Installed=$false;Firewall=$digest}
            }
        }
        It 'requires matching host, independent spec and complete lifecycle' {
            Mock Get-Stage { 'fixture' }
            Mock Get-HostPin { 'fixture' }
            Mock Read-StageFile { $script:payload }
            Mock Get-StagePhase { 'Captured' }
            Mock Invoke-Transition {}
            Mock Write-StageFile {}
            Mock Assert-Mutation {}
            $script:payload=[Text.Encoding]::UTF8.GetBytes('{"Spec":{"Kind":"Driver"},"Before":{"Start":0},"Host":"fixture"}')
            $pin=Get-Digest $script:payload
            $ctx=@{RunId=[guid]::NewGuid().ToString()}
            { Invoke-Plane3 Apply @{Kind='Service'} $ctx $pin -Confirm:$false } | Should -Throw
            Invoke-Plane3 Apply @{Kind='Driver'} $ctx $pin -Confirm:$false
            Should -Invoke Invoke-Transition -Exactly -Times 1
            Mock Get-StagePhase { 'Restored' }
            { Invoke-Plane3 Apply @{Kind='Driver'} $ctx $pin -Confirm:$false } | Should -Throw
            Mock Get-HostPin { 'other' }
            { Invoke-Plane3 Undo @{Kind='Driver'} $ctx $pin -Confirm:$false } | Should -Throw
        }
    }
}
