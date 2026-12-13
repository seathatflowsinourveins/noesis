Import-Module "$PSScriptRoot/../../scripts/windows_hardening/NoesisWindowsHardening.psm1"
Describe 'Pinned transitions' {
    InModuleScope NoesisWindowsHardening {
        BeforeEach {
            $script:writes=0
            Mock Assert-Mutation { }
            Mock Get-Observation { $script:current }
            Mock Invoke-NativeChange {
                $script:current=$Desired.Clone()
                $script:writes++
            }
        }
        It 'round trips and reconciles <Kind>' -ForEach @(
            @{Kind='Service';Spec=@{Name='SunshineService';Image='C:\fixed.exe'};Base=@{Name='SunshineService';Image='C:\fixed.exe';Mode='Auto';Delayed=$true;State='Running';Dependents=@()}}
            @{Kind='Driver';Spec=@{};Base=@{Start=0}}
            @{Kind='Ups';Spec=@{Instance='USB\VID_0001&PID_0002\A'};Base=@{Device='device';Scheme='a26d3193-342e-4d93-b872-aa7813aef79b';BATACTIONCRIT=1;BATLEVELCRIT=5;BATLEVELLOW=10}}
            @{Kind='Chassis';Spec=@{};Base=@{Policy='always-on'}}
            @{Kind='Trial1';Spec=@{Instance='ROOT\DISPLAY\0001';Hardware='id'};Base=@{Disabled=$false}}
            @{Kind='Trial2';Spec=@{Instance='ROOT\DISPLAY\0002';Hardware='id'};Base=@{Disabled=$false}}
            @{Kind='Trial3';Spec=@{};Base=@{Kind='DWord';Value=2}}
            @{Kind='FastStartup';Spec=@{};Base=@{Kind='Absent';Value=0}}
            @{Kind='Orca';Spec=@{Image='C:\app\Orca.exe';Name='rule'};Base=@{Fingerprint='fixed';Protocol='Any';LocalPort='Any';Edge='Block';Enabled='True'}}
            @{Kind='Steam';Spec=@{Image='C:\app\steam.exe';Name='rule'};Base=@{Fingerprint='fixed';Protocol='TCP';LocalPort='123';Edge='Block';Enabled='True'}}
            @{Kind='Exporter';Spec=@{};Base=@{Installed=$false;Firewall='unchanged'}}
            @{Kind='Pagefile';Spec=@{};Base=@{InitialSize=1024;MaximumSize=204800}}
            @{Kind='Wsl';Spec=@{};Base=@{Content=[Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes("[wsl2]`n[experimental]`nautoMemoryReclaim=disabled"))}}
        ) {
            $Spec.Kind=$Kind
            $script:current=$Base.Clone()
            $steps=@(Get-Transition $Spec $Base)
            $steps.Count | Should -BeGreaterThan 1
            Invoke-Transition $Spec $Base @{}
            $script:writes | Should -Be ($steps.Count-1)
            Assert-Same $script:current $steps[-1]
            Invoke-Transition $Spec $Base @{} -Undo
            Assert-Same $script:current $Base
            Should -Invoke Assert-Mutation -Exactly -Times (2*($steps.Count-1))
            $script:current=$steps[1]
            Invoke-Transition $Spec $Base @{} -Undo
            Assert-Same $script:current $Base
            $script:current=@{Unexpected=$true}
            { Invoke-Transition $Spec $Base @{} -Undo } | Should -Throw
        }
        It 'rejects unsafe baselines' -ForEach @(
            @{Spec=@{Kind='Driver'};Base=@{Start=4}}
            @{Spec=@{Kind='Driver'};Base=@{Start=$null}}
            @{Spec=@{Kind='Service';Name='SunshineService';Image='C:\fixed.exe'};Base=@{Name='SunshineService';Image='C:\fixed.exe';Mode='Auto';Delayed=$false;State='Paused';Dependents=@()}}
            @{Spec=@{Kind='Service';Name='SunshineService';Image='C:\fixed.exe'};Base=@{Name='SunshineService';Image='C:\fixed.exe';Mode='Auto';Delayed=$false;State='Running';Dependents=@('other')}}
            @{Spec=@{Kind='Service';Name='other';Image='C:\fixed.exe'};Base=@{Name='other';Image='C:\fixed.exe';Mode='Auto';Delayed=$false;State='Running';Dependents=@()}}
            @{Spec=@{Kind='Trial1';Instance='other';Hardware='id'};Base=@{Disabled=$false}}
            @{Spec=@{Kind='Trial4'};Base=@{Kind='DWord';Value=0}}
            @{Spec=@{Kind='Trial3'};Base=@{Kind='Binary';Value=0}}
            @{Spec=@{Kind='Trial3'};Base=@{Kind='DWord';Value=1}}
            @{Spec=@{Kind='Chassis'};Base=@{Policy='previous'}}
            @{Spec=@{Kind='Chassis'};Base=@{Policy='unknown'}}
        ) { { Get-Transition $Spec $Base } | Should -Throw }
        It 'blocks a boundary crossed inside a loop and resumes undo' {
            $spec=@{Kind='Service';Name='SunshineService';Image='C:\fixed.exe'}
            $base=@{Name=$spec.Name;Image=$spec.Image;Mode='Auto';Delayed=$true;State='Running';Dependents=@()}
            $script:current=$base.Clone()
            Mock Assert-Mutation { if ($script:writes) { throw 'boundary' } }
            { Invoke-Transition $spec $base @{} } | Should -Throw '*boundary*'
            $script:writes | Should -Be 1
            $script:current.Image='other'
            { Invoke-Transition $spec $base @{} -Undo } | Should -Throw
        }
        It 'does not accept a silent write failure' {
            Mock Invoke-NativeChange { }
            $script:current=@{Start=3}
            { Invoke-Transition @{Kind='Driver'} $script:current @{} } | Should -Throw
        }
        It 'compares every registry tuple and restores only fixed coordinates' {
            $spec=@{Kind='Update';Hour=22}
            $base=@{}
            foreach ($name in (Get-RegistryTarget $spec).Keys) { $base[$name]=@{Kind='Absent';Value=0} }
            $base.Count | Should -Be 7
            $script:current=$base.Clone()
            Invoke-Transition $spec $base @{}
            Invoke-Transition $spec $base @{} -Undo
            Assert-Same $script:current $base
            $base.Remove('AutoDownload')
            $base.Other=@{Kind='Absent';Value=0}
            { Get-Transition $spec $base } | Should -Throw
        }
    }
}
