Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function Get-Canonical([object]$Value) {
    if ($Value -is [Collections.IDictionary]) {
        $entries=foreach ($key in ($Value.Keys | Sort-Object -CaseSensitive)) {
            (ConvertTo-Json -InputObject $key -Compress)+':'+(Get-Canonical $Value[$key])
        }
        return '{'+($entries -join ',')+'}'
    }
    if ($Value -is [array]) {
        $items=foreach ($item in $Value) { Get-Canonical $item }
        return '['+($items -join ',')+']'
    }
    return ConvertTo-Json -InputObject $Value -Compress
}

function Assert-Same([object]$Actual,[object]$Expected) {
    if (!(Get-Canonical $Actual).Equals((Get-Canonical $Expected))) { throw 'Unexpected state or identity drift' }
}

function Get-RegistryTarget([hashtable]$Spec) {
    $wu='SOFTWARE\Policies\Microsoft\Windows\WindowsUpdate'
    $crash='SYSTEM\CurrentControlSet\Control\CrashControl'
    switch -CaseSensitive ($Spec.Kind) {
        'Update' {
            if ($Spec.Hour -notin 0,22) { throw 'Unknown maintenance window' }
            return [ordered]@{
                MaintenanceWindowStartTime=@($wu,('{0:00}:00' -f $Spec.Hour))
                MaintenanceWindowDurationHours=@($wu,4)
                SetActiveHours=@($wu,1)
                ActiveHoursStart=@($wu,4)
                ActiveHoursEnd=@($wu,22)
                AutoDownload=@('SOFTWARE\Policies\Microsoft\WindowsStore',2)
                MaintenanceWindowEnabled=@($wu,1)
            }
        }
        'Crash' {
            if ($Spec.FilterPages -notin 0,1) { throw 'Invalid dump type' }
            return [ordered]@{
                CrashDumpEnabled=@($crash,1)
                FilterPages=@($crash,$Spec.FilterPages)
                AlwaysKeepMemoryDump=@($crash,1)
                NMICrashDump=@($crash,1)
                AutoReboot=@($crash,1)
            }
        }
        'FastStartup' { return @{HiberbootEnabled=@('SYSTEM\CurrentControlSet\Control\Session Manager\Power',0)} }
        'Trial3' { return @{HwSchMode=@('SYSTEM\CurrentControlSet\Control\GraphicsDrivers',1)} }
        default { throw 'Unknown registry target' }
    }
}

function Assert-RegistryValue([hashtable]$Entry,[string]$Kind) {
    if ($Entry.Count -ne 2 -or $Entry.Kind -cnotin 'Absent',$Kind -or
        ($Entry.Kind -eq 'String' -and $Entry.Value -isnot [string]) -or
        ($Entry.Kind -ne 'String' -and ($Entry.Value -isnot [int] -and $Entry.Value -isnot [long])) -or
        ($Entry.Kind -eq 'Absent' -and $Entry.Value -ne 0)) { throw 'Unrestorable registry kind or value' }
}

# Emit the baseline and each independently observable state, with no journal to overwrite.
function Get-Transition([hashtable]$Spec,[hashtable]$Base) {
    $state=$Base.Clone()
    $changes=[Collections.Generic.List[hashtable]]::new()
    switch -CaseSensitive ($Spec.Kind) {
        'BootStart' { $changes.Add((Get-BootAction $Base.Xml)) }
        { $_ -cin 'Guard','Watchdog' } {
            Assert-Same (Get-TaskState $Base.Xml) $Base
            $changes.Add(@{Xml=''})
        }
        'Service' {
            if ($Spec.Name -cnotin 'SunshineService','spacedeskService' -or !$Spec.Image -or
                $Base.Image -cne $Spec.Image -or $Base.Name -cne $Spec.Name -or
                $Base.Dependents -isnot [array] -or $Base.Dependents.Count -or
                $Base.Mode -cnotin 'Auto','Manual' -or $Base.State -cnotin 'Running','Stopped' -or
                $Base.Delayed -isnot [bool] -or ($Base.Delayed -and $Base.Mode -ne 'Auto')) { throw 'Unsafe service inventory' }
            $changes.Add(@{State='Stopped'})
            $changes.Add(@{Mode='Disabled';Delayed=$false})
        }
        'Driver' {
            if (($Base.Start -isnot [int] -and $Base.Start -isnot [long]) -or $Base.Start -notin 0..3) { throw 'Invalid driver baseline' }
            $changes.Add(@{Start=4})
        }
        'Ups' {
            Assert-Guid $Base.Scheme
            if (!$Base.Device -or $Spec.Instance -cnotmatch '^(HID|USB)\\VID_[0-9A-F]{4}&PID_[0-9A-F]{4}\\.+$' -or
                $Base.BATACTIONCRIT -notin 0..3 -or $Base.BATLEVELCRIT -notin 0..100 -or $Base.BATLEVELLOW -notin 0..100) { throw 'Invalid UPS baseline' }
            $changes.Add(@{BATACTIONCRIT=3})
            $changes.Add(@{BATLEVELCRIT=15})
            $changes.Add(@{BATLEVELLOW=25})
        }
        'Chassis' {
            if ($Base.Policy -cnotin 'always-on','always-off') { throw 'Unsupported or unchanged policy' }
            $changes.Add(@{Policy='previous'})
        }
        { $_ -cin 'Trial1','Trial2' } {
            if (!$Spec.Instance -or !$Spec.Hardware -or !$false.Equals($Base.Disabled) -or
                (($Spec.Kind -eq 'Trial1') -ne ($Spec.Instance -ceq 'ROOT\DISPLAY\0001'))) { throw 'Wrong display or no-op' }
            $changes.Add(@{Disabled=$true})
        }
        { $_ -cin 'FastStartup','Trial3' } {
            Assert-RegistryValue $Base DWord
            $targets=Get-RegistryTarget $Spec
            $changes.Add(@{Kind='DWord';Value=$targets[@($targets.Keys)[0]][1]})
        }
        { $_ -cin 'Update','Crash' } {
            $targets=Get-RegistryTarget $Spec
            if ($Base.Count -ne $targets.Count) { throw 'Incomplete registry inventory' }
            foreach ($name in $targets.Keys) {
                $value=$targets[$name][1]
                $type=if ($value -is [string]) { 'String' } else { 'DWord' }
                if (!$Base.ContainsKey($name)) { throw 'Missing target' }
                Assert-RegistryValue $Base[$name] $type
                $changes.Add(@{$name=@{Kind=$type;Value=$value}})
            }
        }
        'Orca' {
            if ($Base.Protocol -cnotin 'Any','TCP' -or $Base.LocalPort -cnotin 'Any','6770' -or $Base.Enabled -cne 'True') { throw 'Unexpected Orca rule' }
            $changes.Add(@{Protocol='TCP';LocalPort='6770';Edge='Block'})
        }
        'Steam' {
            if ($Base.Enabled -cne 'True') { throw 'Steam rule already disabled' }
            $changes.Add(@{Enabled='False'})
        }
        'Exporter' {
            if (!$false.Equals($Base.Installed) -or !$Base.Firewall) { throw 'Exporter already installed' }
            $changes.Add(@{Installed=$true})
        }
        'Pagefile' {
            if ($Base.InitialSize -le 0 -or $Base.MaximumSize -lt $Base.InitialSize) { throw 'Invalid pagefile baseline' }
            $changes.Add(@{InitialSize=131328;MaximumSize=245760})
        }
        'Wsl' {
            $changes.Add(@{Content=[Convert]::ToBase64String((ConvertTo-WslConfig ([Convert]::FromBase64String($Base.Content))))})
        }
        default { throw 'Unsupported target' }
    }
    $Base
    foreach ($change in $changes) {
        $next=$state.Clone()
        foreach ($field in $change.Keys) { $next[$field]=$change[$field] }
        if ((Get-Canonical $next).Equals((Get-Canonical $state))) { continue }
        $state=$next
        $state
    }
    if ((Get-Canonical $state).Equals((Get-Canonical $Base))) { throw 'No change' }
}

function Invoke-Transition([hashtable]$Spec,[hashtable]$Base,[hashtable]$Context,[switch]$Undo) {
    $steps=@(Get-Transition $Spec $Base)
    if ($Undo) { [array]::Reverse($steps) }
    $current=Get-Observation $Spec $Context
    $index=0
    while ($index -lt $steps.Count -and !(Get-Canonical $steps[$index]).Equals((Get-Canonical $current))) { $index++ }
    if ($index -eq $steps.Count) { throw 'Unrecognized partial state' }
    while ($index+1 -lt $steps.Count) {
        $before=$steps[$index]
        $index++
        $desired=$steps[$index]
        Assert-Same (Get-Observation $Spec $Context) $before
        Assert-Mutation $Spec $Context
        Invoke-NativeChange $Spec $before $desired $Context
        Assert-Same (Get-Observation $Spec $Context) $desired
    }
    if (!$Undo -and $Spec.Kind -eq 'Wsl') {
        Assert-WslConfig ([Convert]::FromBase64String($Base.Content)) ([Convert]::FromBase64String((Get-Observation $Spec $Context).Content))
    }
}
