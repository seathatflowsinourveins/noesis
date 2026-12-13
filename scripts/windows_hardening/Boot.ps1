Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$script:pendingChallenge=''
$script:taskNames=@{BootStart='SOTA-WSL-Boot-Start';Guard='SOTA-WSL-Boot-Guard';Watchdog='SOTA-WSL-Watchdog'}

function Get-WindowsBoot {
    $os=Get-CimInstance -ClassName Win32_OperatingSystem -OperationTimeoutSec 3 -ErrorAction Stop
    if ($os.LastBootUpTime -isnot [datetime] -or $os.LastBootUpTime.Kind -eq 'Unspecified') { throw 'Invalid Windows boot time' }
    return $os.LastBootUpTime.ToUniversalTime().Ticks
}

function Get-GuestBoot {
    # Bound even the opening of the Windows UNC handle. Never run a guest shell.
    $job=Start-ThreadJob -ScriptBlock {
        [IO.File]::ReadAllText('\\wsl.localhost\Noesis-SOTA\proc\sys\kernel\random\boot_id').Trim()
    }
    if (!(Wait-Job $job -Timeout 3)) { throw 'Guest identity timed out. Abort the session.' }
    try { return Receive-Job $job -ErrorAction Stop } finally { Remove-Job $job }
}

function Get-BootIdentity([hashtable]$Context) {
    $watch=[Diagnostics.Stopwatch]::StartNew()
    $pin=Get-HostPin
    $boot=Get-WindowsBoot
    $guest=Get-GuestBoot
    Assert-Guid $guest
    Assert-Guid $Context.Challenge
    if ($watch.Elapsed.TotalSeconds -gt 7) { throw 'Identity query expired' }
    return @{HostId=$pin;WindowsBoot=$boot;GuestBoot=$guest;Challenge=$Context.Challenge}
}

function Get-Plane3Challenge {
    $script:pendingChallenge=[guid]::NewGuid().ToString()
    return Get-BootIdentity @{Challenge=$script:pendingChallenge}
}

function Assert-Elevation {
    $principal=[Security.Principal.WindowsPrincipal]::new([Security.Principal.WindowsIdentity]::GetCurrent())
    if (!$principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) { throw 'Elevation required' }
}

function Invoke-Plane3Restart {
    [CmdletBinding(SupportsShouldProcess,ConfirmImpact='High')]
    param([Parameter(Mandatory)][hashtable]$Context)
    if (!$PSCmdlet.ShouldProcess('Local Windows host','Request graceful owner-attended restart')) { return }
    Assert-Elevation
    if (!$script:pendingChallenge -or !$script:pendingChallenge.Equals($Context.Challenge)) { throw 'Missing or consumed challenge' }
    $script:pendingChallenge=''
    Assert-Trust $Context.MasterKey $Context.Inventory
    $proof=Read-SignedEvidence $Context.Receipt $Context.MasterKey
    $identity=Get-BootIdentity $Context
    Assert-Drain $proof $identity $Context.Inventory ([datetimeoffset]::UtcNow)
    Restart-Computer -Confirm:$false -ErrorAction Stop
}

function Get-TaskState([string]$Xml) {
    if (!$Xml -or $Xml -match '<!DOCTYPE') { throw 'Invalid task XML' }
    $doc=[xml]$Xml
    $task=$doc.Task
    if ($task.Principals.Principal.LogonType -cnotin 'S4U','InteractiveToken','ServiceAccount' -or
        !$task.Settings -or !$task.Triggers -or !$task.Actions) { throw 'Task cannot be restored' }
    return @{Xml=$doc.DocumentElement.OuterXml}
}

function Get-BootAction([string]$Xml) {
    $doc=[xml]$Xml
    $t=$doc.Task
    if ($t.Principals.Principal.LogonType -cne 'S4U' -or $t.Settings.Enabled -cne 'true' -or
        $t.Triggers.ChildNodes.Count -ne 1 -or $t.Triggers.BootTrigger.Delay -cne 'PT1M' -or
        $t.Actions.ChildNodes.Count -ne 1 -or !$t.Actions.Exec) { throw 'Unapproved task shape' }
    $t.Actions.Exec.Command='C:\Program Files\WSL\wsl.exe'
    $t.Actions.Exec.Arguments='-d Noesis-SOTA --exec /usr/bin/true'
    return Get-TaskState $doc.OuterXml
}

function Get-TaskObservation([string]$Kind) {
    $name=$script:taskNames[$Kind]
    $items=@(Get-ScheduledTask -TaskPath '\' -ErrorAction Stop | Where-Object { $_.TaskName -ceq $name })
    if (!$items.Count) { return @{Xml=''} }
    if ($items.Count -ne 1 -or "$($items[0].State)" -notin 'Ready','Disabled') { throw 'Unstable task' }
    $state=Get-TaskState (Export-ScheduledTask -TaskPath '\' -TaskName $name)
    $doc=[xml]$state.Xml
    $mode=$doc.Task.Principals.Principal.LogonType
    if ($mode -eq 'InteractiveToken') { $mode='Interactive' }
    if ("$($items[0].Principal.LogonType)" -cne $mode -or
        ($doc.Task.Settings.Enabled -ceq 'true') -ne ("$($items[0].State)" -eq 'Ready')) { throw 'Task parity failure' }
    return $state
}

function Assert-Review([hashtable]$Spec,[hashtable]$Proof) {
    foreach ($field in 'ServeDigest','RestartDigest') {
        if ($Spec[$field] -isnot [string] -or $Spec[$field] -cnotmatch '^[a-f0-9]{64}$' -or
            !$Spec[$field].Equals($Proof[$field])) { throw 'Review identity mismatch' }
    }
    if ($Proof.SelfTest -isnot [string]) { throw 'Missing self-test' }
    Assert-SelfTest $Proof.SelfTest
}

function Assert-RecoveryGate([hashtable]$Spec,[hashtable]$Context) {
    Assert-Trust $Context.MasterKey
    $proof=Read-SignedEvidence $Context.Recovery $Context.MasterKey
    Assert-Review $Spec $proof
    Assert-BootAudit $proof.TaskRows $proof.Logons $proof.Identity.WindowsBoot $proof.AuditCovered
    $boot=Get-TaskObservation BootStart
    Assert-Same $boot (Get-BootAction $boot.Xml)
    $exporter=Get-ExporterState
    if (!$exporter.Installed) { throw 'Exporter missing' }
    if (($proof.Omni -ceq 'owner-retired') -eq (@(Get-Listener 20128).Count -gt 0)) { throw 'OmniRoute drift' }
    Assert-ExporterHealth
    Assert-Same (Get-TaskObservation Watchdog) $Context.ExpectedWatchdog
    $identity=Get-BootIdentity $Context
    if ($identity.WindowsBoot -le $Spec.OldWindowsBoot -or $Spec.OldWindowsBoot -le 0) { throw 'Windows boot unchanged' }
    Assert-Recovery $proof $identity $Spec.Routes $Spec.OldGuestBoot ([datetimeoffset]::UtcNow)
}
