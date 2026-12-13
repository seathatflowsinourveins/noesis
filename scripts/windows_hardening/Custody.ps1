Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$script:Package='windows_exporter-0.32.2-amd64.msi'
$script:MsiDigest='03978be4ba62fcc3577e8c30e7dedc6f97fdae0dc2d65cd09aba5b1db8b26719'
$script:ExeDigest='e2f758a1f5a320986aecc80acbe8ae29e7cfd6c177d41c431ba48bb2cc9fa04f'

function Get-Digest([byte[]]$Bytes) {
    return [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($Bytes)).ToLowerInvariant()
}

function Get-HostPin {
    $machine=Get-RegistryEntry 'SOFTWARE\Microsoft\Cryptography' MachineGuid
    Assert-Guid $machine.Value
    $principal=[Security.Principal.WindowsIdentity]::GetCurrent()
    return Get-Digest ([Text.Encoding]::UTF8.GetBytes($machine.Value+'|'+$principal.User.Value))
}

function Read-Manifest([byte[]]$Bytes,[string]$Pin) {
    if (!(Get-Digest $Bytes).Equals($Pin)) { throw 'Manifest pin mismatch' }
    $doc=[Text.Json.JsonDocument]::Parse([Text.UTF8Encoding]::new($false,$true).GetString($Bytes))
    try { $data=ConvertFrom-Element $doc.RootElement } finally { $doc.Dispose() }
    if ($data.Count -ne 3 -or $data.Spec -isnot [hashtable] -or $data.Before -isnot [hashtable] -or !$data.Host) { throw 'Invalid manifest' }
    return $data
}

function Assert-AccessRule([array]$Rules,[bool]$Directory) {
    $seen=@{}
    $flags=if ($Directory) { 3 } else { 0 }
    foreach ($rule in $Rules) {
        $sid=$rule.IdentityReference.Value
        if ($sid -notin 'S-1-5-18','S-1-5-32-544' -or "$($rule.AccessControlType)" -ne 'Allow' -or
            "$($rule.FileSystemRights)" -ne 'FullControl' -or $rule.IsInherited -or
            [int]$rule.InheritanceFlags -ne $flags -or [int]$rule.PropagationFlags -ne 0) { throw 'Unsafe stage ACL' }
        $seen.Add($sid,$true)
    }
    if ($seen.Count -ne 2) { throw 'Incomplete stage ACL' }
}

function Assert-StageItem([string]$Path,[bool]$Directory) {
    $item=Get-Item -LiteralPath $Path -Force -ErrorAction Stop
    if ($item.PSIsContainer -ne $Directory -or ($item.Attributes -band [IO.FileAttributes]::ReparsePoint)) { throw 'Stage type or link' }
    $acl=Get-Acl -LiteralPath $Path -ErrorAction Stop
    $sid=[Security.Principal.SecurityIdentifier]
    if (!$acl.AreAccessRulesProtected -or $acl.GetOwner($sid).Value -notin 'S-1-5-18','S-1-5-32-544') { throw 'Unprotected stage' }
    Assert-AccessRule @($acl.GetAccessRules($true,$true,$sid)) $Directory
}

function Get-Stage([hashtable]$Context) {
    if (!$IsWindows -or ![Environment]::Is64BitProcess) { throw 'Requires native Windows x64' }
    $parent=[Environment]::GetFolderPath('ProgramFiles')
    $path=[IO.Path]::Combine($parent,'Plane3-'+[guid]::ParseExact($Context.RunId,'D').ToString())
    if ([IO.Path]::GetDirectoryName($path) -cne $parent -or
        ((Get-Item -LiteralPath $parent -Force).Attributes -band [IO.FileAttributes]::ReparsePoint)) { throw 'Untrusted parent' }
    Assert-StageItem $path $true
    return $path
}

function Get-StagePhase([string]$Path,[hashtable]$Spec) {
    $names=@{}
    foreach ($child in (Get-ChildItem -LiteralPath $Path -Force)) {
        Assert-StageItem $child.FullName $false
        $names.Add($child.Name,$true)
    }
    if ($Spec.Kind -eq 'Exporter') {
        if ($script:Package -cnotin $names.Keys) { throw 'Missing staged MSI' }
        $names.Remove($script:Package)
    }
    $expected=@()
    foreach ($phase in 'Empty','Captured','Undoing','Restored') {
        if ($phase -ne 'Empty') { $expected+="$phase.json" }
        if ((Get-Canonical @($names.Keys | Sort-Object)).Equals((Get-Canonical @($expected | Sort-Object)))) { return $phase }
    }
    throw 'Unexpected stage contents'
}

function Read-StageFile([string]$Path) {
    Assert-StageItem $Path $false
    return ,([IO.File]::ReadAllBytes($Path))
}

function Write-StageFile([string]$Path,[byte[]]$Bytes,[hashtable]$Spec,[hashtable]$Context) {
    $acl=[Security.AccessControl.FileSecurity]::new()
    $acl.SetAccessRuleProtection($true,$false)
    foreach ($value in 'S-1-5-18','S-1-5-32-544') {
        $sid=[Security.Principal.SecurityIdentifier]::new($value)
        $acl.AddAccessRule([Security.AccessControl.FileSystemAccessRule]::new($sid,'FullControl','Allow'))
    }
    $acl.SetOwner($sid)
    Assert-Mutation $Spec $Context
    $file=[IO.FileSystemAclExtensions]::Create([IO.FileInfo]::new($Path),'CreateNew','FullControl','None',4096,'WriteThrough',$acl)
    try { $file.Write($Bytes,0,$Bytes.Length); $file.Flush($true) } finally { $file.Dispose() }
    Assert-StageItem $Path $false
}

function Open-PinnedFile([string]$Path,[string]$Digest) {
    if ((Get-Item -LiteralPath $Path -Force).Attributes -band [IO.FileAttributes]::ReparsePoint) { throw 'Unexpected link' }
    $stream=[IO.File]::Open($Path,'Open','Read','Read')
    try {
        $hash=[Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($stream))
        if ($hash -ne $Digest) { throw 'Payload digest mismatch' }
        $stream.Position=0
        return $stream
    } catch { $stream.Dispose(); throw }
}

function Get-ExporterState {
    $exe=Join-Path ([Environment]::GetFolderPath('ProgramFiles')) 'windows_exporter\windows_exporter.exe'
    $rules=@(Get-NetFirewallRule -PolicyStore ActiveStore -Direction Inbound | Sort-Object Name)
    $snapshot=@(foreach ($rule in $rules) {
        $row=Get-RuleSnapshot $rule.Name ActiveStore $rule
        if ($row.Program -like '*windows_exporter*' -or $row.Name -like '*windows_exporter*') { throw 'Unexpected exporter firewall rule' }
        foreach ($port in $row.LocalPort.Split(',')) {
            if ($port -eq '9182' -or ($port -match '^(\d+)-(\d+)$' -and [int]$Matches[1] -le 9182 -and [int]$Matches[2] -ge 9182)) { throw 'Port conflict' }
        }
        $row
    })
    $digest=Get-Digest ([Text.Encoding]::UTF8.GetBytes((Get-Canonical $snapshot)))
    $services=@(Get-CimInstance Win32_Service -OperationTimeoutSec 5 | Where-Object { $_.Name -like '*windows_exporter*' -or $_.PathName -like '*windows_exporter*' })
    $packages=@(Get-ItemProperty -Path 'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\*','HKLM:\SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall\*' |
        Where-Object { $_.PSObject.Properties['DisplayName'] -and $_.DisplayName -like '*windows_exporter*' })
    if (!$services.Count -and !$packages.Count -and !(Test-Path -LiteralPath $exe) -and !@(Get-Listener 9182).Count) {
        return @{Installed=$false;Firewall=$digest}
    }
    if ($services.Count -ne 1 -or $services[0].Name -cne 'windows_exporter' -or $packages.Count -ne 1 -or
        $packages[0].DisplayVersion -notmatch '^0\.32\.2(\.0)?$') { throw 'Incomplete or unexpected installation' }
    $stream=Open-PinnedFile $exe $script:ExeDigest
    try { Assert-Image $services[0] $exe } finally { $stream.Dispose() }
    return @{Installed=$true;Firewall=$digest}
}

function Invoke-ExporterChange([bool]$Install,[hashtable]$Context) {
    $package=Join-Path (Get-Stage $Context) $script:Package
    Assert-StageItem $package $false
    $held=Open-PinnedFile $package $script:MsiDigest
    $binary=$null
    try {
        $options=if ($Install) {
            @('/i',$package,'/qn','/norestart','REMOVE=FirewallException','LISTEN_ADDR=127.0.0.1','LISTEN_PORT=9182',('ENABLED_COLLECTORS='+($script:Collectors -join ',')))
        } else {
            $exe=Join-Path ([Environment]::GetFolderPath('ProgramFiles')) 'windows_exporter\windows_exporter.exe'
            $binary=Open-PinnedFile $exe $script:ExeDigest
            @('/x',$package,'/qn','/norestart')
        }
        $null=Invoke-SystemTool msiexec.exe $options -Write
    } finally {
        if ($binary) { $binary.Dispose() }
        $held.Dispose()
    }
}

function Invoke-Plane3 {
    [CmdletBinding(SupportsShouldProcess,ConfirmImpact='High')]
    param(
        [Parameter(Mandatory)][ValidateSet('Capture','Apply','Undo')][string]$Action,
        [Parameter(Mandatory)][hashtable]$Spec,
        [Parameter(Mandatory)][hashtable]$Context,
        [string]$Pin
    )
    if (!$PSCmdlet.ShouldProcess($Spec.Kind,$Action)) { return }
    $stage=Get-Stage $Context
    $path=Join-Path $stage 'Captured.json'
    $phase=Get-StagePhase $stage $Spec
    $hostPin=Get-HostPin
    if ($Action -eq 'Capture') {
        if ($phase -ne 'Empty') { throw 'One-use stage required' }
        $before=Get-Observation $Spec $Context
        $null=@(Get-Transition $Spec $before)
        if ($Spec.Kind -eq 'Exporter') { (Open-PinnedFile (Join-Path $stage $script:Package) $script:MsiDigest).Dispose() }
        $bytes=[Text.Encoding]::UTF8.GetBytes((Get-Canonical @{Spec=$Spec;Before=$before;Host=$hostPin}))
        Write-StageFile $path $bytes $Spec $Context
        return Get-Digest $bytes
    }
    if ($phase -eq 'Empty' -or ($Action -eq 'Apply' -and $phase -ne 'Captured')) { throw 'Missing or consumed baseline' }
    $manifest=Read-Manifest (Read-StageFile $path) $Pin
    Assert-Same $manifest.Host $hostPin
    Assert-Same $manifest.Spec $Spec
    $base=$manifest.Before
    $steps=@(Get-Transition $Spec $base)
    $undo=$Action -eq 'Undo'
    if ($phase -eq 'Restored') { Assert-Same (Get-Observation $Spec $Context) $base; return }
    if ($undo -and $phase -eq 'Captured') {
        $current=Get-Canonical (Get-Observation $Spec $Context)
        if ($current -cnotin @($steps | ForEach-Object { Get-Canonical $_ })) { throw 'Unknown rollback state' }
        Write-StageFile (Join-Path $stage 'Undoing.json') ([byte[]](123,125)) $Spec $Context
    }
    Invoke-Transition $Spec $base $Context -Undo:$undo
    if ($undo) {
        Write-StageFile (Join-Path $stage 'Restored.json') ([byte[]](123,125)) $Spec $Context
    } elseif ($Spec.Kind -eq 'Exporter') {
        Assert-ExporterHealth
    } elseif ($Spec.Kind -eq 'Update') {
        Assert-Trust $Context.MasterKey
        $effective=Read-SignedEvidence $Context.PolicyReceipt $Context.MasterKey
        Assert-Identity $effective (Get-BootIdentity $Context) ([datetimeoffset]::UtcNow)
        if ($effective.Purpose -cne 'EffectiveUpdate' -or $effective.Pin -cne $Pin -or (Get-TimeZone).Id -ne 'Eastern Standard Time') { throw 'Policy authority missing' }
        Assert-UpdatePolicy $effective.Policy ([datetime]::Now) $Spec.Hour
    }
}
