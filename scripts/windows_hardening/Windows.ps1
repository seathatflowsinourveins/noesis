Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function Assert-Mutation([hashtable]$Spec,[hashtable]$Context) {
    Assert-Elevation
    if ($Spec.Kind -in 'Wsl','Pagefile','Crash','BootStart','Guard') {
        Assert-Trust $Context.MasterKey $Context.Inventory
        $proof=Read-SignedEvidence $Context.Receipt $Context.MasterKey
        if ($Spec.Kind -in 'BootStart','Guard') { Assert-Review $Spec $proof }
        Assert-Drain $proof (Get-BootIdentity $Context) $Context.Inventory ([datetimeoffset]::UtcNow)
    }
    if ($Spec.Kind -eq 'Driver') {
        Assert-Trust $Context.MasterKey
        $proof=Read-SignedEvidence $Context.Attribution $Context.MasterKey
        Assert-Identity $proof (Get-BootIdentity $Context) ([datetimeoffset]::UtcNow)
        if (!'DriverAttribution'.Equals($proof.Purpose) -or !'ipmidrv'.Equals($proof.Driver) -or !$true.Equals($proof.SelConfirmed)) {
            throw 'Unverified Plane 1 attribution'
        }
    }
    if ($Spec.Kind -like 'Trial*' -and !$true.Equals($Context.DualConsole)) { throw 'Dual console required' }
    Assert-Window ([datetimeoffset]::UtcNow) -Weekend:($Spec.Kind -in 'Wsl','Pagefile','Crash','BootStart','Guard','Watchdog')
}

function Invoke-NativeChange([hashtable]$Spec,[hashtable]$Before,[hashtable]$Desired,[hashtable]$Context) {
    $delta=@($Desired.Keys | Where-Object { !(Get-Canonical $Before[$_]).Equals((Get-Canonical $Desired[$_])) })
    $field=$delta[0]
    switch -CaseSensitive ($Spec.Kind) {
        { $_ -cin 'BootStart','Guard','Watchdog' } {
            $name=$script:taskNames[$Spec.Kind]
            $path=Join-Path ([Environment]::GetFolderPath('LocalApplicationData')) 'sota-wslg-off\restart.ps1'
            $held=Open-PinnedFile $path $Spec.RestartDigest
            try {
              if (!$Desired.Xml) {
                if ($Spec.Kind -eq 'Watchdog') {
                    $local=$Context.Clone()
                    $local.ExpectedWatchdog=$Before
                    Assert-RecoveryGate $Spec $local
                }
                else {
                    $boot=Get-TaskObservation BootStart
                    Assert-Same $boot (Get-BootAction $boot.Xml)
                    Assert-Same (Get-Observation $Spec $Context) $Before
                    Assert-Mutation $Spec $Context
                }
                Assert-Window ([datetimeoffset]::UtcNow) -Weekend
                Unregister-ScheduledTask -TaskPath '\' -TaskName $name -Confirm:$false -ErrorAction Stop
              } else {
                Assert-Mutation $Spec $Context
                Register-ScheduledTask -TaskPath '\' -TaskName $name -Xml $Desired.Xml -Force -ErrorAction Stop | Out-Null
              }
            } finally { $held.Dispose() }
        }
        'Service' {
            Assert-Window ([datetimeoffset]::UtcNow)
            if ($Before.State -ne $Desired.State) {
                if ($Desired.State -eq 'Stopped') { Stop-Service -Name $Spec.Name -ErrorAction Stop }
                else { Start-Service -Name $Spec.Name -ErrorAction Stop }
            } else {
                $mode=if ($Desired.Delayed) { 'AutomaticDelayedStart' } elseif ($Desired.Mode -eq 'Auto') { 'Automatic' } else { $Desired.Mode }
                Set-Service -Name $Spec.Name -StartupType $mode -ErrorAction Stop
            }
        }
        'Driver' {
            $mode=@('boot','system','auto','demand','disabled')[$Desired.Start]
            $null=Invoke-SystemTool sc.exe @('config','ipmidrv','start=',$mode) -Write
        }
        'Ups' {
            $null=Invoke-SystemTool powercfg.exe @('/setdcvalueindex',$Before.Scheme,'SUB_BATTERY',$field,"$($Desired[$field])") -Write
            Assert-Same (Get-Observation $Spec $Context) $Desired
            $null=Invoke-SystemTool powercfg.exe @('/setactive',$Before.Scheme) -Write
        }
        'Chassis' { throw ('Owner action required. Verify PowerRestorePolicy = {0} in firmware.' -f $Desired.Policy) }
        { $_ -cin 'Trial1','Trial2' } {
            Assert-Window ([datetimeoffset]::UtcNow)
            if ($Desired.Disabled) { Disable-PnpDevice -InstanceId $Spec.Instance -Confirm:$false -ErrorAction Stop }
            else { Enable-PnpDevice -InstanceId $Spec.Instance -Confirm:$false -ErrorAction Stop }
        }
        { $_ -cin 'FastStartup','Trial3','Update','Crash' } {
            $targets=Get-RegistryTarget $Spec
            $entry=$Desired
            if ($targets.Count -eq 1) { $field=@($targets.Keys)[0] } else { $entry=$Desired[$field] }
            $key=[Microsoft.Win32.Registry]::LocalMachine.OpenSubKey($targets[$field][0],$true)
            try {
                Assert-Mutation $Spec $Context
                if ($entry.Kind -eq 'Absent') { $key.DeleteValue($field) }
                else { $key.SetValue($field,$entry.Value,[Microsoft.Win32.RegistryValueKind]$entry.Kind) }
            } finally { $key.Dispose() }
        }
        'Orca' {
            Assert-Window ([datetimeoffset]::UtcNow)
            Set-NetFirewallRule -PolicyStore PersistentStore -Name $Spec.Name -Protocol $Desired.Protocol -LocalPort $Desired.LocalPort -EdgeTraversalPolicy $Desired.Edge -ErrorAction Stop
        }
        'Steam' {
            Assert-Window ([datetimeoffset]::UtcNow)
            Set-NetFirewallRule -PolicyStore PersistentStore -Name $Spec.Name -Enabled $Desired.Enabled -ErrorAction Stop
        }
        'Exporter' { Invoke-ExporterChange $Desired.Installed $Context }
        'Pagefile' {
            $item=Get-Pagefile
            Assert-Same @{InitialSize=$item.InitialSize;MaximumSize=$item.MaximumSize} $Before
            Assert-Mutation $Spec $Context
            Set-CimInstance -InputObject $item -Property @{InitialSize=[uint32]$Desired.InitialSize;MaximumSize=[uint32]$Desired.MaximumSize} -ErrorAction Stop
        }
        'Wsl' {
            $path=Join-Path $env:USERPROFILE '.wslconfig'
            $bytes=[Convert]::FromBase64String($Desired.Content)
            Assert-Mutation $Spec $Context
            [IO.File]::WriteAllBytes($path,$bytes)
        }
        default { throw 'Unsupported operation' }
    }
}
