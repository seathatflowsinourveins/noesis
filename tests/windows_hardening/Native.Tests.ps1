Import-Module "$PSScriptRoot/../../scripts/windows_hardening/NoesisWindowsHardening.psm1"
Describe 'Native mutation contracts' {
    InModuleScope NoesisWindowsHardening {
        BeforeAll {
            if (!$IsWindows) {
                foreach ($cmd in 'Stop-Service','Start-Service','Set-Service','Set-NetFirewallRule','Disable-PnpDevice','Enable-PnpDevice') {
                    Set-Item "Function:$cmd" -Value {
                        [CmdletBinding(SupportsShouldProcess)]
                        param([string]$Name,[string]$StartupType,[string]$PolicyStore,[string]$Enabled,[string]$InstanceId)
                        throw "Unexpected write $Name $StartupType $PolicyStore $Enabled $InstanceId"
                    }
                }
            }
        }
        BeforeEach {
            Mock Assert-Window {}
            Mock Invoke-SystemTool {}
            Mock Assert-Elevation {}
        }
        It 'rejects caller-supplied trust roots and partial inventories' {
            Mock Get-RegistryEntry { @{Kind='String';Value='invalid'} }
            { Assert-Trust 'key' @('a','b') } | Should -Throw
            $keyPin=Get-Digest ([Text.Encoding]::UTF8.GetBytes('key'))
            $listPin=Get-Digest ([Text.Encoding]::UTF8.GetBytes('["a","b"]'))
            Mock Get-RegistryEntry { @{Kind='String';Value=$keyPin} } -ParameterFilter { $Name -eq 'MasterKeySha256' }
            Mock Get-RegistryEntry { @{Kind='String';Value=$listPin} } -ParameterFilter { $Name -eq 'ActivationSha256' }
            Assert-Trust 'key' @('a','b')
            { Assert-Trust 'key' @('a') } | Should -Throw
        }
        It 'checks SCM writes both ways and never substitutes boot' {
            $spec=@{Kind='Driver'}
            Invoke-NativeChange $spec @{Start=2} @{Start=4} @{}
            Invoke-NativeChange $spec @{Start=4} @{Start=2} @{}
            Should -Invoke Invoke-SystemTool -Exactly -Times 1 -ParameterFilter { $Write -and $Arguments[-1] -eq 'disabled' }
            Should -Invoke Invoke-SystemTool -Exactly -Times 1 -ParameterFilter { $Write -and $Arguments[-1] -eq 'auto' }
        }
        It 'rechecks UPS identity before activating the same scheme' {
            $before=@{Scheme='scheme';BATLEVELLOW=10}
            $after=@{Scheme='scheme';BATLEVELLOW=25}
            Mock Get-Observation { @{Scheme='changed';BATLEVELLOW=25} }
            { Invoke-NativeChange @{Kind='Ups'} $before $after @{} } | Should -Throw
            Should -Invoke Invoke-SystemTool -Exactly -Times 0 -ParameterFilter { $Arguments[0] -eq '/setactive' }
        }
        It 'dispatches service steps without force and restores delayed startup' {
            Mock Stop-Service {}
            Mock Start-Service {}
            Mock Set-Service {}
            $spec=@{Kind='Service';Name='SunshineService'}
            $base=@{State='Running';Mode='Auto';Delayed=$true}
            $mid=@{State='Stopped';Mode='Auto';Delayed=$true}
            $end=@{State='Stopped';Mode='Disabled';Delayed=$false}
            Invoke-NativeChange $spec $base $mid @{}
            Invoke-NativeChange $spec $mid $end @{}
            Invoke-NativeChange $spec $end $mid @{}
            Invoke-NativeChange $spec $mid $base @{}
            Should -Invoke Stop-Service -Times 1 -Exactly
            Should -Invoke Start-Service -Times 1 -Exactly
            Should -Invoke Set-Service -Times 1 -Exactly -ParameterFilter { $StartupType -eq 'AutomaticDelayedStart' }
            Should -Invoke Assert-Window -Times 4 -Exactly
        }
        It 'uses a persistent rule for both directions' {
            Mock Set-NetFirewallRule {}
            $spec=@{Kind='Steam';Name='fixed'}
            Invoke-NativeChange $spec @{Enabled='True'} @{Enabled='False'} @{}
            Invoke-NativeChange $spec @{Enabled='False'} @{Enabled='True'} @{}
            Should -Invoke Set-NetFirewallRule -Times 2 -Exactly -ParameterFilter { $PolicyStore -eq 'PersistentStore' -and $Name -eq 'fixed' }
        }
        It 'pins both directions to the display instance' {
            Mock Disable-PnpDevice {}
            Mock Enable-PnpDevice {}
            $spec=@{Kind='Trial1';Instance='ROOT\DISPLAY\0001'}
            Invoke-NativeChange $spec @{Disabled=$false} @{Disabled=$true} @{}
            Invoke-NativeChange $spec @{Disabled=$true} @{Disabled=$false} @{}
            Should -Invoke Disable-PnpDevice -Times 1 -Exactly -ParameterFilter { $InstanceId -eq 'ROOT\DISPLAY\0001' }
            Should -Invoke Enable-PnpDevice -Times 1 -Exactly -ParameterFilter { $InstanceId -eq 'ROOT\DISPLAY\0001' }
        }
        It 'requires evidence on driver and display changes' {
            { Assert-Mutation @{Kind='Driver'} @{} } | Should -Throw
            { Assert-Mutation @{Kind='Trial3'} @{} } | Should -Throw
            Assert-Mutation @{Kind='Trial3'} @{DualConsole=$true}
        }
        It 'refuses automatic chassis writes and names the actual rollback target' {
            { Invoke-NativeChange @{Kind='Chassis'} @{Policy='previous'} @{Policy='always-on'} @{} } | Should -Throw '*always-on*'
        }
        It 'blocks a stale or incorrect publisher before staging' {
            Mock Get-Stage { 'fixture' }
            Mock Assert-StageItem {}
            Mock Open-PinnedFile { throw 'digest' }
            { Invoke-ExporterChange $true @{} } | Should -Throw '*digest*'
            Should -Invoke Invoke-SystemTool -Times 0 -Exactly
        }
    }
}
