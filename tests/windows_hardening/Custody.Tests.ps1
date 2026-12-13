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
