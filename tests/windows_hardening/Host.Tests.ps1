Import-Module "$PSScriptRoot/../../scripts/windows_hardening/NoesisWindowsHardening.psm1"
Describe 'Windows adapters' {
    InModuleScope NoesisWindowsHardening {
        BeforeAll {
            if (!$IsWindows) {
                foreach ($cmd in "Get-NetTCPConnection","Get-CimInstance","Get-PnpDevice") {
                    Set-Item "Function:$cmd" -Value { [CmdletBinding()] param([string]$ClassName,[int]$OperationTimeoutSec,[string]$Class) throw "Unexpected query $ClassName $OperationTimeoutSec $Class" }
                }
            }
        }
        It 'distinguishes empty listeners from a failed inventory' {
            Mock Get-NetTCPConnection { @{State='Closed';LocalPort=9182} }
            @(Get-Listener 9182).Count | Should -Be 0
            Mock Get-NetTCPConnection { throw 'provider failed' }
            { Get-Listener 9182 } | Should -Throw '*provider failed*'
        }
        It 'reports no BMC without hardware' {
            Mock Get-CimInstance { }
            (Get-BmcPreflight).Status | Should -Be 'N/A'
        }
        It 'joins the UPS uniquely before checking telemetry' {
            $script:instance='HID\VID_0001&PID_0002\A'
            Mock Get-PnpDevice { @{InstanceId=$script:instance;Status='OK';Present=$true} }
            $script:battery=@{PNPDeviceID=$script:instance;DeviceID='one';EstimatedChargeRemaining=75;BatteryStatus=1}
            Mock Get-CimInstance { $script:battery }
            Get-UpsDevice $script:instance | Should -Be 'one'
            $script:battery.BatteryStatus=12
            { Get-UpsDevice $script:instance } | Should -Throw
            $script:battery.BatteryStatus=1
            $script:battery.EstimatedChargeRemaining=$null
            { Get-UpsDevice $script:instance } | Should -Throw
            $script:battery.EstimatedChargeRemaining=75
            Mock Get-CimInstance { $script:battery; @{PNPDeviceID=$script:instance;DeviceID='two'} }
            { Get-UpsDevice $script:instance } | Should -Throw
        }
        It 'requires agreement between SCM and registry including disabled' {
            Mock Invoke-SystemTool { 'START_TYPE : 4 DISABLED' }
            Mock Get-RegistryEntry { @{Kind='DWord';Value=4} }
            (Get-Observation @{Kind='Driver'} @{}).Start | Should -Be 4
            Mock Get-RegistryEntry { @{Kind='DWord';Value=3} }
            { Get-Observation @{Kind='Driver'} @{} } | Should -Throw
        }
        It 'checks image, PID and loopback ownership' {
            $svc=@{PathName='"C:\fixed.exe"';ProcessId=42;State='Running'}
            Mock Get-Process { @{Path='C:\fixed.exe'} }
            Mock Get-Listener { @{LocalAddress='127.0.0.1';OwningProcess=42} }
            Assert-Image $svc 'C:\fixed.exe'
            Mock Get-Process { @{Path='C:\other.exe'} }
            { Assert-Image $svc 'C:\fixed.exe' } | Should -Throw
        }
        It 'compares all effective filters before admitting either direction' {
            $script:rule=@{Source='PersistentStore';SourceType='Local';Program='C:\app\steam.exe';Direction='Inbound';Action='Allow'
                Service='Any';Interface='Any';Profile='Private';Enabled='True';LocalPort='Any';Protocol='TCP';Edge='Block'}
            Mock Get-RuleSnapshot { $script:rule.Clone() }
            $spec=@{Kind='Steam';Image='C:\app\steam.exe';Name='rule'}
            (Get-RuleState $spec).Enabled | Should -Be 'True'
            foreach ($key in 'Service','Interface','Profile','Source','Program') {
                $script:change=$key
                Mock Get-RuleSnapshot { $copy=$script:rule.Clone();$copy[$script:change]='other';$copy } -ParameterFilter { $Store -eq 'ActiveStore' }
                { Get-RuleState $spec } | Should -Throw
            }
        }
    }
}
