Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function Assert-Trust([string]$PublicKey,[string[]]$Inventory) {
    $root='SOFTWARE\Noesis\Plane3'
    $key=Get-RegistryEntry $root MasterKeySha256
    if ($key.Kind -cne 'String' -or !(Get-Digest ([Text.Encoding]::UTF8.GetBytes($PublicKey))).Equals($key.Value)) {
        throw 'MASTER key is not independently pinned'
    }
    if ($PSBoundParameters.ContainsKey('Inventory')) {
        $pin=Get-RegistryEntry $root ActivationSha256
        if (!$Inventory -or $pin.Kind -cne 'String' -or !(Get-Digest ([Text.Encoding]::UTF8.GetBytes((Get-Canonical $Inventory)))).Equals($pin.Value)) {
            throw 'Incomplete activation inventory'
        }
    }
}

function ConvertFrom-Element([Text.Json.JsonElement]$Element) {
    switch ($Element.ValueKind) {
        'Object' {
            $map=@{}
            foreach ($pair in $Element.EnumerateObject()) {
                $map.Add($pair.Name,(ConvertFrom-Element $pair.Value))
            }
            return $map
        }
        'Array' { return ,@(foreach ($item in $Element.EnumerateArray()) { ConvertFrom-Element $item }) }
        'String' { return $Element.GetString() }
        'Number' { return $Element.GetInt64() }
        'True' { return $true }
        'False' { return $false }
        default { throw 'Invalid evidence type' }
    }
}

function Read-SignedEvidence([hashtable]$Receipt,[string]$PublicKey) {
    $bytes=[byte[]]$Receipt.Data.Clone()
    if ($bytes.Length -gt 65536) { throw 'Oversized receipt' }
    $rsa=[Security.Cryptography.RSA]::Create()
    try {
        $rsa.FromXmlString($PublicKey)
        if ($rsa.KeySize -lt 2048 -or !$rsa.VerifyData($bytes,[byte[]]$Receipt.Signature,
            [Security.Cryptography.HashAlgorithmName]::SHA256,[Security.Cryptography.RSASignaturePadding]::Pss)) {
            throw 'Signature rejected'
        }
        $doc=[Text.Json.JsonDocument]::Parse([Text.UTF8Encoding]::new($false,$true).GetString($bytes))
        try { return ConvertFrom-Element $doc.RootElement } finally { $doc.Dispose() }
    } finally { $rsa.Dispose() }
}

function Assert-Guid([string]$Value) {
    $format=if ($Value.StartsWith('{')) { 'B' } else { 'D' }
    if ($Value.Trim() -cne $Value -or [guid]::ParseExact($Value,$format) -eq [guid]::Empty) { throw 'Invalid GUID' }
}

function Assert-Identity([hashtable]$Proof,[hashtable]$Expected,[datetimeoffset]$Now) {
    Assert-Guid $Expected.GuestBoot
    Assert-Guid $Expected.Challenge
    if ([string]::IsNullOrWhiteSpace($Expected.HostId) -or $Expected.WindowsBoot -le 0 -or
        !'MASTER'.Equals($Proof.Issuer) -or $Proof.Identity -isnot [hashtable]) { throw 'Unbound proof' }
    foreach ($key in 'HostId','WindowsBoot','GuestBoot','Challenge') {
        if (![object]::Equals($Expected[$key],$Proof.Identity[$key])) { throw 'Wrong target or boot' }
    }
    if ($Proof.Issued -isnot [long] -or ($Now.ToUnixTimeSeconds()-$Proof.Issued) -notin 0..30) { throw 'Expired proof' }
}

function Assert-Drain([hashtable]$Proof,[hashtable]$Expected,[string[]]$Inventory,[datetimeoffset]$Now) {
    Assert-Identity $Proof $Expected $Now
    if (!'Restart'.Equals($Proof.Purpose) -or !'PAPER'.Equals($Proof.FlatOwner) -or
        !'runtime-held-through-teardown'.Equals($Proof.Inhibition) -or
        !$true.Equals($Proof.Complete) -or !$true.Equals($Proof.Attended)) { throw 'Missing drain authority' }
    $config=$Proof.Effective
    if ($config -isnot [hashtable] -or $config.Count -ne 5 -or !$true.Equals($config.Loaded) -or !$false.Equals($config.Reload) -or
        !$false.Equals($config.Live) -or !$false.Equals($config.Micro) -or
        $config.Files -isnot [array] -or $config.Files.Count) { throw 'Effective configuration rejected' }
    if ($Inventory.Count -lt 2 -or 'tier0-live-supervisor.service' -cnotin $Inventory -or
        $Proof.Inventory -isnot [array] -or $Proof.Inventory.Count -ne $Inventory.Count) { throw 'Incomplete inventory' }
    $seen=@{}
    for ($i=0;$i -lt $Inventory.Count;$i++) {
        if (!$Inventory[$i].Trim() -or !$Inventory[$i].Equals($Proof.Inventory[$i])) { throw 'Activation drift' }
        $seen.Add($Inventory[$i],$true)
    }
    foreach ($key in 'Active','Queued','Processes','Positions','Unprotected','OpenOrders','FillPaths') {
        if ($Proof[$key] -isnot [int] -and $Proof[$key] -isnot [long] -or $Proof[$key] -ne 0) { throw 'Residual exposure' }
    }
    foreach ($key in 'ConfigAt','DrainAt','FlatAt') {
        if ($Proof[$key] -isnot [long]) { throw 'Bad timestamp' }
    }
    if ($Proof.ConfigAt -ge $Proof.DrainAt -or $Proof.DrainAt -ge $Proof.FlatAt -or
        $Proof.FlatAt -gt $Proof.Issued -or $Now.ToUnixTimeSeconds()-$Proof.FlatAt -gt 60 -or
        $Now.ToUnixTimeSeconds()-$Proof.ConfigAt -gt 1800) { throw 'Invalid drain sequence' }
    Assert-Window $Now -Weekend
}

function Assert-Recovery([hashtable]$Proof,[hashtable]$Expected,[int[]]$Routes,[string]$OldBoot,[datetimeoffset]$Now) {
    Assert-Identity $Proof $Expected $Now
    Assert-Guid $OldBoot
    if ([guid]$OldBoot -eq [guid]$Expected.GuestBoot -or !'Retirement'.Equals($Proof.Purpose) -or
        !'connected'.Equals($Proof.Rpc) -or !$true.Equals($Proof.SignedOutPassed) -or
        ($Proof.Bots -isnot [long] -and $Proof.Bots -isnot [int]) -or $Proof.Bots -ne 0 -or
        $Proof.Omni -isnot [string] -or $Proof.Omni -cnotin 'owner-retired','owner-verified-active' -or !'healthy'.Equals($Proof.Exporter) -or
        $Routes.Count -ne 14 -or 2222 -notin $Routes -or 6768 -notin $Routes -or
        ($Routes | Sort-Object -Unique).Count -ne 14 -or $Proof.Routes -isnot [array] -or
        $Proof.Routes.Count -ne 14 -or (Compare-Object $Routes $Proof.Routes)) { throw 'Recovery unproven' }
    Assert-Window $Now -Weekend
}

# Input rows are the complete boot-task and Security audit slices, in record order.
function Assert-BootAudit([array]$Rows,[array]$Logons,[long]$Boot,[object]$Covered) {
    if (!$true.Equals($Covered) -or $Rows.Count -ne 3 -or $Rows[0].Id -ne 100 -or
        $Rows[1].Id -ne 201 -or $Rows[2].Id -ne 102 -or $Rows[1].ResultCode -cne '0' -or
        $Rows[1].ActionName -cne 'C:\Program Files\WSL\wsl.exe') { throw 'Task audit gap or conflict' }
    $last=$Boot
    foreach ($row in $Rows) {
        $instance=if ($row.Id -eq 201) { $row.TaskInstanceId } else { $row.InstanceId }
        Assert-Guid $instance
        if ([guid]$instance -ne [guid]$Rows[0].InstanceId -or $row.Time -lt $last) { throw 'Invalid sequence' }
        $last=$row.Time
    }
    $interactive=$false
    foreach ($logon in $Logons) {
        if ($logon.Id -ne 4624 -or $logon.Time -lt $Boot -or "$($logon.LogonType)" -notmatch '^\d+$' -or
            $logon.TargetUserSid -cnotmatch '^S-1-\d+(-\d+)+$' -or !$logon.TargetUserName) { throw 'Malformed logon' }
        if ($logon.LogonType -notin 2,7,10,11,12,13) { continue }
        if ($logon.TargetUserSid -match '^S-1-5-(18|19|20)$' -or
            ($logon.TargetUserSid -match '^S-1-5-90-0-\d+$' -and $logon.TargetUserName -match '^DWM-\d+$') -or
            ($logon.TargetUserSid -match '^S-1-5-96-0-\d+$' -and $logon.TargetUserName -match '^UMFD-\d+$')) { continue }
        if ($logon.Time -le $last) { throw 'Interactive before completion' }
        $interactive=$true
    }
    if (!$interactive) { throw 'Missing interactive evidence' }
}
