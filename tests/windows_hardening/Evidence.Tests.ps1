    Import-Module "$PSScriptRoot/../../scripts/windows_hardening/NoesisWindowsHardening.psm1"
Describe 'Evidence' {
    InModuleScope NoesisWindowsHardening {
        It 'consumes one affirmative grammar' -ForEach @('ok=True pending=False','status=OK pending=False','{"pending":false,"ok":true}','{"status":"OK","pending":false}') {
            Assert-SelfTest $_
        }
        It 'rejects ambiguous self tests' -ForEach @(
            'ok=True pending=False ok = False','pending=False','ok=True pending=False failed',
            '{"pending":false,"ok":true,"error":false}',"{'pending':false,'ok':true}",
            '{"ok":true,"pending":false,"\u006fk":true}','{"ok":true,"status":"OK","pending":false}',
            '{"ok":"true","pending":false}','{"ok":true,"pending":0}'
        ) { $value = $_; { Assert-SelfTest $value } | Should -Throw }

        BeforeAll {
            $script:samples = ($script:Collectors | ForEach-Object { 'windows_exporter_collector_success{collector="' + $_ + '"} 1' }) -join "`n"
        }
        It 'checks both HTTP responses without redirects' {
            Mock Invoke-WebRequest { @{StatusCode=200;Content=$script:samples} }
            Assert-ExporterHealth
            Should -Invoke Invoke-WebRequest -Times 2 -Exactly -ParameterFilter { $MaximumRedirection -eq 0 -and $Uri -like 'http://127.0.0.1:9182/*' }
        }
        It 'rejects a redirect' {
            Mock Invoke-WebRequest { @{StatusCode=302;Content=$script:samples} }
            { Assert-ExporterHealth } | Should -Throw
        }
        It 'rejects spoofed metrics' -ForEach @('othercollector','collector_extra','other_metric','duplicate','cs','thermalzone') {
            $bad = switch ($_) {
                'duplicate' { "$script:samples`n$script:samples" }
                'other_metric' { $script:samples.Replace('windows_', 'other_') }
                { $_ -in 'cs','thermalzone' } { $script:samples.Replace('cpu',$_) }
                default { $script:samples.Replace('collector=',"$_=") }
            }
            { Assert-CollectorSample $bad } | Should -Throw
        }
        It 'refuses non-success' -ForEach @('-0','+0','.0','0e20','1e999','NaN','Inf','-1','1 garbage','0.5') {
            $bad = $script:samples.Replace('} 1',"} $_")
            { Assert-CollectorSample $bad } | Should -Throw
        }
        It 'preserves exact encoding, unrelated data and terminal lines' -ForEach @('utf-8','utf-16','utf-16BE') {
            $enc = [Text.Encoding]::GetEncoding($_)
            $ini = "[wsl2]`r`nmemory=78GB`n[experimental]`nautoMemoryReclaim=disabled`n[other]`nfoo=`u{e9}`n`n"
            $bytes = [byte[]]($enc.GetPreamble()+$enc.GetBytes($ini))
            $out = ConvertTo-WslConfig $bytes
            $expected = $ini.Replace("memory=","firewall=true`r`nmemory=").Replace('disabled','gradual')
            [Convert]::ToBase64String($out) | Should -BeExactly ([Convert]::ToBase64String($enc.GetPreamble()+$enc.GetBytes($expected)))
            Assert-WslConfig $bytes $out
            { Assert-WslConfig $bytes $bytes } | Should -Throw
        }
        It 'rejects misplaced and duplicate keys' -ForEach @('[wsl2]','firewall=true','autoMemoryReclaim=gradual','[wsl2]oops') {
            $bytes = [Text.Encoding]::UTF8.GetBytes("[wsl2]`n[experimental]`nautoMemoryReclaim=x`n$_")
            { ConvertTo-WslConfig $bytes } | Should -Throw
        }
        It 'computes per-volume reservations' {
            $p = @{Managed=$false;Allocated=1024;Ram=131072;Dump='C:\Windows\MEMORY.DMP';Free=@{C=184320;D=180000}}
            { Assert-Headroom $p } | Should -Throw
            $p.Dump='D:\MEMORY.DMP'
            Assert-Headroom $p
            $p.Managed=$null
            { Assert-Headroom $p } | Should -Throw
        }
        It 'checks the local anchor time and winning policy' {
            $policy=@{Anchor='2026-12-12';Hour=22;Enabled=$true;Winner='CSP';Weekly=$true;Day=7;WeekSelectors=@();Conflicts=@();Duration=4}
            $local=[datetime]'2026-12-12T21:00:00'
            { Assert-UpdatePolicy $policy $local 22 } | Should -Throw
            Assert-UpdatePolicy $policy ($local.AddHours(1)) 22
            foreach ($key in 'WeekSelectors','Conflicts','Enabled','Weekly','Winner','Day') {
                $bad=$policy.Clone()
                $bad[$key]='other'
                { Assert-UpdatePolicy $bad ($local.AddHours(1)) 22 } | Should -Throw
            }
        }
        It 'enforces the buffered boundary' -ForEach @('2026-12-14T14:15Z','2026-12-13T22:25Z','2026-12-15T00:00Z') {
            $instant=[datetimeoffset]$_
            { Assert-Window $instant } | Should -Throw
        }
        It 'reserves the weekend and larger buffer' {
            Assert-Window ([datetimeoffset]'2026-12-12T22:09Z') -Weekend
            { Assert-Window ([datetimeoffset]'2026-12-12T22:10Z') -Weekend } | Should -Throw
            { Assert-Window ([datetimeoffset]'2026-12-14T04:30Z') -Weekend } | Should -Throw
            { Assert-Window ([datetimeoffset]'2026-12-14T12:30Z') -Weekend } | Should -Throw
        }
    }
}
