Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function Get-Listener([int]$Port) {
    Get-NetTCPConnection -ErrorAction Stop | Where-Object { $_.State -eq 'Listen' -and $_.LocalPort -eq $Port }
}

function Get-BmcPreflight {
    $devices=@(Get-CimInstance -ClassName Win32_BMCDevice -OperationTimeoutSec 5)
    if (!$devices.Count) { return @{Status='N/A';Reachable=$false} }
    $provider=@(Get-CimInstance -Namespace root/wmi -ClassName Microsoft_IPMI -OperationTimeoutSec 5)
    if ($devices.Count -ne 1 -or $provider.Count -ne 1) { throw 'Local BMC unproven' }
    # Local Application / Get Device ID is read only.
    $request=@{NetworkFunction=[byte]6;Lun=[byte]0;Command=[byte]1;ResponderAddress=[byte]32;RequestDataSize=[uint32]0;RequestData=[byte[]]@()}
    $reply=Invoke-CimMethod -InputObject $provider[0] -MethodName RequestResponse -Arguments $request -OperationTimeoutSec 5
    if ($reply.CompletionCode -ne 0 -or $reply.ResponseDataSize -lt 6) { throw 'Device ID unconfirmed' }
    return @{Status='Unverified - Plane 1 MASTER';Reachable=$true}
}

function Get-UpsDevice([string]$Instance) {
    $p=@(Get-PnpDevice -Class Battery | Where-Object { $_.InstanceId -ceq $Instance })
    $b=@(Get-CimInstance -ClassName Win32_Battery -OperationTimeoutSec 5 | Where-Object { $_.PNPDeviceID -ceq $Instance })
    if ($p.Count -ne 1 -or !$p[0].Present -or $p[0].Status -cne 'OK' -or $b.Count -ne 1 -or
        [string]::IsNullOrWhiteSpace($b[0].DeviceID) -or $b[0].EstimatedChargeRemaining -notin 0..100 -or
        $b[0].BatteryStatus -notin 1..11) { throw 'Invalid UPS or telemetry' }
    return $b[0].DeviceID
}

function Invoke-SystemTool([ValidateSet('sc.exe','powercfg.exe','msiexec.exe')][string]$Tool,[string[]]$Arguments,[switch]$Write) {
    $start=[Diagnostics.ProcessStartInfo]::new([IO.Path]::Combine([Environment]::SystemDirectory,$Tool))
    $start.UseShellExecute=$false
    $start.RedirectStandardOutput=$true
    foreach ($arg in $Arguments) { $start.ArgumentList.Add($arg) }
    if ($Write) { Assert-Window ([datetimeoffset]::UtcNow) }
    $proc=[Diagnostics.Process]::Start($start)
    try {
        $result=$proc.StandardOutput.ReadToEndAsync()
        $timeout=if ($Tool -eq 'msiexec.exe') { 120000 } else { 5000 }
        if (!$proc.WaitForExit($timeout) -or $proc.ExitCode -ne 0 -or !$result.Wait(1000)) { throw 'Native operation failed or timed out. Reconcile before retry.' }
        return $result.Result
    } finally { $proc.Dispose() }
}

function Get-RegistryEntry([string]$Path,[string]$Name) {
    $key=[Microsoft.Win32.Registry]::LocalMachine.OpenSubKey($Path)
    if (!$key) { throw 'Required key missing' }
    try {
        if ($Name -notin $key.GetValueNames()) { return @{Kind='Absent';Value=0} }
        return @{Kind=$key.GetValueKind($Name).ToString();Value=$key.GetValue($Name,$null,'DoNotExpandEnvironmentNames')}
    } finally { $key.Dispose() }
}

function Get-RuleSnapshot([string]$Name,[string]$Store,[object]$Rule) {
    $rules=if ($Rule) { ,@($Rule) } else { ,@(Get-NetFirewallRule -PolicyStore $Store -ErrorAction Stop | Where-Object { $_.Name -ceq $Name }) }
    if ($rules.Count -ne 1 -or [Management.Automation.WildcardPattern]::ContainsWildcardCharacters($Name)) { throw 'Ambiguous rule' }
    $r=$rules[0]
    $state=@{Name=$Name;Source="$($r.PolicyStoreSource)";SourceType="$($r.PolicyStoreSourceType)"
        Direction="$($r.Direction)";Action="$($r.Action)";Profile="$($r.Profile)";Enabled="$($r.Enabled)";Edge="$($r.EdgeTraversalPolicy)"
        Loose="$($r.LooseSourceMapping)";LocalOnly="$($r.LocalOnlyMapping)";Platform=@($r.Platform)}
    foreach ($type in 'Application','Address','Port','Service','Interface','InterfaceType','Security') {
        $filter=@(& "Get-NetFirewall$($type)Filter" -AssociatedNetFirewallRule $r -ErrorAction Stop)
        if ($filter.Count -ne 1) { throw 'Ambiguous filter' }
        $data=@{}
        foreach ($prop in $filter[0].CimInstanceProperties) {
            if ($prop.Name -notin 'InstanceID','Caption','Description','ElementName','Protocol','LocalPort') {
                $data[$prop.Name]=@($prop.Value | Sort-Object)
            }
        }
        $state[$type]=$data
        if ($type -eq 'Application') { $state.Program=$filter[0].Program }
        if ($type -eq 'Port') {
            $state.Protocol="$($filter[0].Protocol)"
            $state.LocalPort=@($filter[0].LocalPort) -join ','
        }
    }
    return $state
}

function Get-RuleState([hashtable]$Spec) {
    $active=Get-RuleSnapshot $Spec.Name ActiveStore
    Assert-Same $active (Get-RuleSnapshot $Spec.Name PersistentStore)
    if ($active.SourceType -cne 'Local' -or $active.Source -cne 'PersistentStore' -or
        $active.Direction -cne 'Inbound' -or $active.Action -cne 'Allow' -or
        $Spec.Image -cnotmatch '^[A-Za-z]:\\[^*?]+\\[^\\]+\.exe$' -or $active.Program -cne $Spec.Image -or
        ($Spec.Kind -eq 'Steam' -and $Spec.Image -notmatch '\\steam\.exe$')) { throw 'Rule ownership or program mismatch' }
    if ($Spec.Kind -eq 'Orca') {
        if ($Spec.Image -notmatch '\\Orca\.exe$' -or !$active.Address.RemoteAddress.Count) { throw 'Missing Orca scope' }
        foreach ($cidr in $active.Address.RemoteAddress) {
            if ($cidr -notmatch '^([0-9.]+)(?:/(1[0-9]|2[0-9]|3[0-2]))?$') { throw 'Invalid remote scope' }
            $ip=[ipaddress]::Parse($Matches[1])
            $octets=$ip.GetAddressBytes()
            if ($ip.ToString() -cne $Matches[1] -or $octets[0] -ne 100 -or ($octets[1] -band 192) -ne 64) { throw 'Outside overlay' }
        }
    }
    $state=@{}
    foreach ($name in 'Enabled','Edge','Protocol','LocalPort') {
        $state[$name]=$active[$name]
        $active.Remove($name)
    }
    $state.Fingerprint=Get-Canonical $active
    return $state
}

function Assert-Image([object]$Service,[string]$Image) {
    $listeners=@(Get-Listener 9182)
    if ($Service.State -cne 'Running' -or $Service.ProcessId -le 0 -or
        $Service.PathName -cnotmatch ('^"'+[regex]::Escape($Image)+'"(\s|$)') -or
        (Get-Process -Id $Service.ProcessId -ErrorAction Stop).Path -cne $Image -or
        $listeners.Count -ne 1 -or $listeners[0].LocalAddress -cne '127.0.0.1' -or
        $listeners[0].OwningProcess -ne $Service.ProcessId) { throw 'Wrong service, image or listener' }
}

function Get-Pagefile {
    $files=@(Get-CimInstance Win32_PageFileSetting -OperationTimeoutSec 5)
    $usage=@(Get-CimInstance Win32_PageFileUsage -OperationTimeoutSec 5)
    $machine=Get-CimInstance Win32_ComputerSystem -OperationTimeoutSec 5
    $dump=Get-RegistryEntry 'SYSTEM\CurrentControlSet\Control\CrashControl' DumpFile
    $free=@{}
    foreach ($disk in (Get-CimInstance Win32_LogicalDisk -OperationTimeoutSec 5)) {
        if ($disk.DriveType -eq 3) { $free[$disk.DeviceID.TrimEnd(':')]=[math]::Floor($disk.FreeSpace/1MB) }
    }
    if ($files.Count -ne 1 -or $usage.Count -ne 1 -or $files[0].Name -ne 'C:\pagefile.sys' -or
        $usage[0].Name -ne $files[0].Name -or $dump.Kind -notin 'String','ExpandString') { throw 'Pagefile or dump target ambiguous' }
    Assert-Headroom @{Allocated=$usage[0].AllocatedBaseSize;Managed=$machine.AutomaticManagedPagefile;Ram=[math]::Ceiling($machine.TotalPhysicalMemory/1MB)
        Dump=[Environment]::ExpandEnvironmentVariables($dump.Value);Free=$free}
    return $files[0]
}

function Get-Observation([hashtable]$Spec,[hashtable]$Context) {
    switch -CaseSensitive ($Spec.Kind) {
        { $_ -cin 'BootStart','Guard','Watchdog' } { return Get-TaskObservation $Spec.Kind }
        'Service' {
            if ($Spec.Name -cnotin 'SunshineService','spacedeskService') { throw 'Unknown service' }
            $svc=@(Get-CimInstance Win32_Service -OperationTimeoutSec 5 | Where-Object { $_.Name -ceq $Spec.Name })
            if ($svc.Count -ne 1) { throw 'Missing service' }
            $item=Get-Service -Name $Spec.Name -ErrorAction Stop
            return @{Name=$svc[0].Name;Image=$svc[0].PathName;Mode=$svc[0].StartMode;Delayed=$svc[0].DelayedAutoStart
                State=$svc[0].State;Dependents=@($item.DependentServices | ForEach-Object { $_.Name })}
        }
        'Driver' {
            $entry=Get-RegistryEntry 'SYSTEM\CurrentControlSet\Services\ipmidrv' Start
            $sc=Invoke-SystemTool sc.exe @('qc','ipmidrv')
            if ($sc -notmatch '(?m)^\s*START_TYPE\s*:\s*([0-4])\s+' -or $entry.Kind -cne 'DWord' -or
                $null -eq $entry.Value -or $entry.Value -ne [int]$Matches[1]) { throw 'SCM mismatch' }
            return @{Start=$entry.Value}
        }
        'Ups' {
            $device=Get-UpsDevice $Spec.Instance
            $active=Invoke-SystemTool powercfg.exe @('/getactivescheme')
            if ($active -notmatch '\b([0-9a-f-]{36})\b') { throw 'No scheme' }
            $state=@{Scheme=$Matches[1];Device=$device}
            Assert-Guid $state.Scheme
            foreach ($name in 'BATACTIONCRIT','BATLEVELCRIT','BATLEVELLOW') {
                $query=Invoke-SystemTool powercfg.exe @('/query',$state.Scheme,'SUB_BATTERY',$name)
                if ($query -notmatch 'Current DC Power Setting Index:\s*0x([a-f0-9]+)') { throw 'DC read failure' }
                $state[$name]=[Convert]::ToInt32($Matches[1],16)
            }
            return $state
        }
        'Chassis' { return @{Policy=$Context.PowerRestorePolicy} }
        { $_ -cin 'Trial1','Trial2' } {
            $devices=@(Get-PnpDevice -Class Display | Where-Object { $_.Present -and $_.InstanceId -ceq $Spec.Instance })
            $ids=(Get-PnpDeviceProperty -InstanceId $Spec.Instance -KeyName DEVPKEY_Device_HardwareIds).Data
            if ($devices.Count -ne 1 -or $Spec.Hardware -cnotin $ids -or
                ($Spec.Kind -eq 'Trial2' -and $devices[0].FriendlyName -cne 'MuMuPlayer Virtual Display Adapter') -or
                "$($devices[0].Problem)" -cnotin 'CM_PROB_NONE','CM_PROB_DISABLED') { throw 'Display drift' }
            return @{Disabled=("$($devices[0].Problem)" -ceq 'CM_PROB_DISABLED')}
        }
        { $_ -cin 'FastStartup','Trial3','Crash','Update' } {
            $targets=Get-RegistryTarget $Spec
            $state=@{}
            foreach ($name in $targets.Keys) { $state[$name]=Get-RegistryEntry $targets[$name][0] $name }
            if ($targets.Count -eq 1) { return $state[$name] }
            if ($Spec.Kind -eq 'Crash') { $null=Get-Pagefile }
            return $state
        }
        { $_ -cin 'Orca','Steam' } { return Get-RuleState $Spec }
        'Exporter' { return Get-ExporterState }
        'Pagefile' {
            $file=Get-Pagefile
            return @{InitialSize=$file.InitialSize;MaximumSize=$file.MaximumSize}
        }
        'Wsl' {
            $file=Get-Item -LiteralPath (Join-Path $env:USERPROFILE '.wslconfig') -Force
            if ($file.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw 'Unexpected link' }
            return @{Content=[Convert]::ToBase64String([IO.File]::ReadAllBytes($file.FullName))}
        }
        default { throw 'Unsupported target' }
    }
}
