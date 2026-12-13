Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$script:Collectors = 'cpu,logical_disk,physical_disk,memory,net,os,pagefile,service,system,scheduled_task,time,update'.Split(',')

function Assert-Window([datetimeoffset]$Instant, [switch]$Weekend) {
    $et = [TimeZoneInfo]::ConvertTime($Instant,[TimeZoneInfo]::FindSystemTimeZoneById('Eastern Standard Time'))
    $minute = $et.Hour*60 + $et.Minute
    $weekday = [int]$et.DayOfWeek -in 1..5
    $buffer = if ($Weekend) { 30 } else { 15 }
    if (($minute -ge (1060-$buffer) -and $minute -lt 1230) -or
        ($weekday -and ($Weekend -or ($minute -ge 555 -and $minute -lt 960))) -or
        ($Weekend -and $et.DayOfWeek -eq 'Sunday' -and $minute -ge 1410)) { throw 'Excluded window' }
}

function Assert-SelfTest([string]$Text) {
    if ($Text.Trim() -cmatch '\A(ok=True|status=OK|SELFTEST_OK)[ \t]+pending=False\z') { return }
    $doc = [Text.Json.JsonDocument]::Parse([string]$Text)
    try {
        $seen = @{}
        foreach ($field in $doc.RootElement.EnumerateObject()) {
            $seen.Add($field.Name,$true)
            switch -CaseSensitive ($field.Name) {
                'pending' { if ($field.Value.ValueKind -ne 'False') { throw 'Pending' } }
                'ok' { if ($field.Value.ValueKind -ne 'True') { throw 'Negative result' } }
                'status' { if ($field.Value.GetString() -cne 'OK') { throw 'Bad status' } }
                default { throw 'Unknown field' }
            }
        }
        if ($seen.Count -ne 2 -or !$seen.ContainsKey('pending')) { throw 'Missing or ambiguous result' }
    } finally { $doc.Dispose() }
}

function Assert-CollectorSample([string]$Body) {
    $seen = @{}
    foreach ($line in ($Body -split '\r?\n')) {
        if ($line -cnotmatch '^\s*windows_exporter_collector_success\b') { continue }
        if ($line -cnotmatch '^windows_exporter_collector_success\{collector="([a-z_]+)"\}[ \t]+([+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?)[ \t]*$') {
            throw 'Invalid collector sample'
        }
        $name = $Matches[1]
        $number = [double]::Parse($Matches[2],[Globalization.CultureInfo]::InvariantCulture)
        if ($name -cnotin $script:Collectors -or ![double]::IsFinite($number) -or $number -ne 1) { throw 'Unhealthy collector' }
        $seen.Add($name,$true)
    }
    if ($seen.Count -ne $script:Collectors.Count) { throw 'Incomplete exporter response' }
}

function Assert-ExporterHealth {
    foreach ($route in '-/ready','metrics') {
        $r = Invoke-WebRequest -Uri "http://127.0.0.1:9182/$route" -MaximumRedirection 0 -TimeoutSec 5 -NoProxy -ErrorAction Stop
        if ($r.StatusCode -ne 200) { throw 'Unexpected exporter status' }
        if ($route -eq 'metrics') { Assert-CollectorSample $r.Content }
    }
}

function ConvertTo-WslConfig([byte[]]$Bytes, [switch]$Verify) {
    $enc = [Text.UTF8Encoding]::new($false,$true)
    foreach ($candidate in @([Text.UTF8Encoding]::new($true,$true),[Text.UnicodeEncoding]::new($false,$true,$true),[Text.UnicodeEncoding]::new($true,$true,$true))) {
        $bom = $candidate.GetPreamble()
        if ($Bytes.Length -ge $bom.Length -and [Linq.Enumerable]::SequenceEqual[byte]([byte[]]$Bytes[0..($bom.Length-1)],$bom)) {
            $enc=$candidate
            break
        }
    }
    $prefix = $enc.GetPreamble()
    $text = $enc.GetString($Bytes,$prefix.Length,$Bytes.Length-$prefix.Length)
    if ($text.Contains([char]0)) { throw 'Unsupported encoding' }
    $parts = [regex]::Split($text,'(\r\n|\n|\r)')
    $sections = @{}
    $keys = @{}
    $section = ''
    for ($i=0; $i -lt $parts.Length; $i+=2) {
        $line=$parts[$i].Trim()
        if (!$line -or $line -match '^[;#]') { continue }
        if ($line -match '^\[([a-z0-9_.-]+)\]$') {
            $section=$Matches[1]
            $sections.Add($section,$i)
            continue
        }
        if (!$section -or $line -notmatch '^([a-z0-9_.-]+)\s*=\s*(.*)$') { throw 'Invalid INI' }
        $key=$Matches[1]
        $value=$Matches[2]
        $keys.Add("$section/$key",$i)
        foreach ($spec in @(@('wsl2','firewall','true'),@('experimental','autoMemoryReclaim','gradual'))) {
            if ($key -ne $spec[1]) { continue }
            if ($section -cne $spec[0] -or $key -cne $spec[1] -or ($Verify -and $value -cne $spec[2])) { throw 'Wrong INI setting' }
            $parts[$i]="$key=$($spec[2])"
        }
    }
    if (!$sections.ContainsKey('wsl2') -or !$keys.ContainsKey('experimental/autoMemoryReclaim')) { throw 'Incomplete INI' }
    if (!$keys.ContainsKey('wsl2/firewall')) {
        if ($Verify) { throw 'Missing firewall' }
        $index=$sections['wsl2']
        $eol=if ($index+1 -lt $parts.Length) { $parts[$index+1] } else { "`r`n" }
        $parts[$index]+=$eol+'firewall=true'
    }
    return ,([byte[]]($prefix+$enc.GetBytes(($parts -join ''))))
}

function Assert-WslConfig([byte[]]$Before,[byte[]]$Actual) {
    $null = ConvertTo-WslConfig $Actual -Verify
    if (![Linq.Enumerable]::SequenceEqual[byte]((ConvertTo-WslConfig $Before),$Actual)) { throw 'INI bytes differ' }
}

function Assert-Headroom([hashtable]$State) {
    if ($State.Managed -isnot [bool] -or $State.Managed -or $State.Dump -notmatch '^([A-Z]):\\(?:[^\\.:]+\\)*[^\\.:]+\.dmp$') { throw 'Unknown management mode or dump path' }
    $drive=$Matches[1]
    foreach ($n in @($State.Allocated,$State.Ram,$State.Free.C,$State.Free[$drive])) {
        if ($n -isnot [ValueType] -or $n -is [bool] -or "$n" -notmatch '^\d+$' -or $n -le 0) { throw 'Invalid capacity' }
    }
    # Both complete and active dumps are budgeted at worst-case RAM plus header.
    $dump=[long]$State.Ram+256
    $growth=[math]::Max(0L,131328L-[long]$State.Allocated)
    if ($dump -gt 131328 -or $State.Free.C -lt 184320 -or $State.Free[$drive] -lt $dump -or
        ($drive -eq 'C' -and $State.Free.C -lt ($growth+$dump))) { throw 'Insufficient headroom' }
}

function Assert-UpdatePolicy([hashtable]$Policy,[datetime]$Local,[int]$Hour) {
    $anchor=[datetime]::ParseExact($Policy.Anchor,'yyyy-MM-dd',[Globalization.CultureInfo]::InvariantCulture).AddHours($Hour)
    if ($Hour -notin 0,22 -or $anchor.DayOfWeek -ne 'Saturday' -or $Local -lt $anchor -or
        $Policy.Winner -cnotin 'CSP','AU' -or $Policy.Enabled -isnot [bool] -or !$Policy.Enabled -or
        $Policy.Weekly -isnot [bool] -or !$Policy.Weekly -or $Policy.Day -ne 7 -or $Policy.Hour -ne $Hour -or
        $Policy.Duration -ne 4 -or $Policy.WeekSelectors -isnot [array] -or $Policy.WeekSelectors.Count -or
        $Policy.Conflicts -isnot [array] -or $Policy.Conflicts.Count) { throw 'Effective Saturday policy unproven' }
}
