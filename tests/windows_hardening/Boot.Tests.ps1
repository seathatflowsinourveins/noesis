Import-Module "$PSScriptRoot/../../scripts/windows_hardening/NoesisWindowsHardening.psm1"
Describe 'Attended boot changes' {
    InModuleScope NoesisWindowsHardening {
        It 'checks challenge and final identity after confirmation' {
            Mock Get-BootIdentity { @{Challenge=$Context.Challenge} }
            Mock Read-SignedEvidence { @{Purpose='Restart'} }
            Mock Assert-Drain { throw 'changed boot' }
            Mock Assert-Elevation {}
            Mock Assert-Trust {}
            Mock Restart-Computer { throw 'unexpected dispatch' }
            $ctx=@{Challenge=[guid]::NewGuid().ToString();Receipt=@{};Inventory=@('a','b');MasterKey='fixture'}
            { Invoke-Plane3Restart $ctx -Confirm:$false } | Should -Throw
            $ctx.Challenge=(Get-Plane3Challenge).Challenge
            { Invoke-Plane3Restart $ctx -Confirm:$false } | Should -Throw '*changed boot*'
            Should -Invoke Restart-Computer -Times 0
            Mock Assert-Drain {}
            Mock Restart-Computer {}
            $ctx.Challenge=(Get-Plane3Challenge).Challenge
            Invoke-Plane3Restart $ctx -Confirm:$false
            { Invoke-Plane3Restart $ctx -Confirm:$false } | Should -Throw
            Should -Invoke Restart-Computer -Times 1 -Exactly
        }
        It 'retains original XML and changes only the approved task action' {
            $xml='<Task><Principals><Principal><LogonType>S4U</LogonType></Principal></Principals><Settings><Enabled>true</Enabled></Settings><Triggers><BootTrigger><Delay>PT1M</Delay></BootTrigger></Triggers><Actions><Exec><Command>prior</Command><Arguments>prior</Arguments></Exec></Actions></Task>'
            $original=Get-TaskState $xml
            $steps=@(Get-Transition @{Kind='BootStart'} $original)
            $steps[-1].Xml | Should -Match 'wsl.exe'
            $steps[0].Xml | Should -Match 'prior'
            foreach ($kind in 'Guard','Watchdog') {
                $plan=@(Get-Transition @{Kind=$kind} $original)
                $plan[-1].Xml | Should -BeExactly ''
            }
            { Get-TaskState ($xml.Replace('S4U','Password')) } | Should -Throw
        }
        It 'checks bounded boot identity and rejects missing guest IDs' {
            Mock Get-HostPin { 'fixture' }
            Mock Get-WindowsBoot { 123L }
            Mock Get-GuestBoot { '161a95b7-aca3-455d-832f-f108862ed5bb' }
            $ctx=@{Challenge=[guid]::NewGuid().ToString()}
            (Get-BootIdentity $ctx).HostId | Should -Be 'fixture'
            Mock Get-GuestBoot { '' }
            { Get-BootIdentity $ctx } | Should -Throw
        }
    }
}
