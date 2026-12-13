Import-Module "$PSScriptRoot/../../scripts/windows_hardening/NoesisWindowsHardening.psm1"
Describe 'Authenticated evidence' {
    InModuleScope NoesisWindowsHardening {
        BeforeAll {
            $script:key=[Security.Cryptography.RSA]::Create(2048)
            $script:trust=$script:key.ToXmlString($false)
            function Get-TestProof([hashtable]$Data) {
                $bytes=[Text.Encoding]::UTF8.GetBytes((ConvertTo-Json -InputObject $Data -Depth 12 -Compress))
                @{Data=$bytes;Signature=$script:key.SignData($bytes,[Security.Cryptography.HashAlgorithmName]::SHA256,[Security.Cryptography.RSASignaturePadding]::Pss)}
            }
        }
        AfterAll { $script:key.Dispose() }
        BeforeEach {
            $script:now=[datetimeoffset]'2026-12-12T17:00Z'
            $script:identity=@{HostId='lab';WindowsBoot=600L;GuestBoot=[guid]::NewGuid().ToString();Challenge=[guid]::NewGuid().ToString()}
            $script:units=@('tier0-live-supervisor.service','alternate.timer','other.socket','event.path')
            $script:proof=@{
                Identity=$script:identity.Clone();Issuer='MASTER';Purpose='Restart';Inventory=$script:units.Clone()
                ConfigAt=$script:now.ToUnixTimeSeconds()-60;DrainAt=$script:now.ToUnixTimeSeconds()-30
                FlatAt=$script:now.ToUnixTimeSeconds()-15;Issued=$script:now.ToUnixTimeSeconds()-3
                Effective=@{Loaded=$true;Reload=$false;Files=@();Live=$false;Micro=$false}
                Inhibition='runtime-held-through-teardown';Complete=$true;Active=0;Queued=0;Processes=0
                Positions=0;Unprotected=0;OpenOrders=0;FillPaths=0;FlatOwner='PAPER';Attended=$true
            }
        }
        It 'authenticates the payload and rejects tampering' {
            $receipt=Get-TestProof $script:proof
            $result=Read-SignedEvidence $receipt $script:trust
            Assert-Drain $result $script:identity $script:units $script:now
            $receipt.Data[0]=0
            { Read-SignedEvidence $receipt $script:trust } | Should -Throw
        }
        Context '57/e7224 restart entry point' {
            BeforeEach {
                Mock Assert-Elevation {}
                Mock Assert-Window {}
                Mock Restart-Computer {}
                Mock Get-HostPin { 'lab' }
                Mock Get-WindowsBoot { 600L }
                Mock Get-GuestBoot { $script:identity.GuestBoot }
                Mock Get-RegistryEntry {
                    $value=if ($Name -eq 'MasterKeySha256') { $script:trust } else { Get-Canonical $script:units }
                    @{Kind='String';Value=(Get-Digest ([Text.Encoding]::UTF8.GetBytes($value)))}
                }
                $script:proof.Identity=Get-Plane3Challenge
                $issued=[datetimeoffset]::UtcNow.ToUnixTimeSeconds()
                $script:proof.ConfigAt=$issued-100
                $script:proof.DrainAt=$issued-80
                $script:proof.FlatAt=$issued-5
                $script:proof.Issued=$issued
                $script:restartContext=@{Challenge=$script:proof.Identity.Challenge;MasterKey=$script:trust;Inventory=$script:units}
            }
            It 'rejects <Case> without a fallback' -ForEach @(
                @{Case='missing';Reason='*Receipt*'}
                @{Case='stale';Reason='*Expired proof*'}
                @{Case='empty inventory';Reason='*Incomplete inventory*'}
                @{Case='legacy';Reason='*Missing drain authority*'}
                @{Case='mismatched boot';Reason='*Wrong target or boot*'}
            ) {
                switch ($Case) {
                    'stale' { $script:proof.Issued-=40; $script:proof.FlatAt-=40 }
                    'empty inventory' { $script:proof.Inventory=@() }
                    'legacy' { $script:proof.Inhibition=$true }
                    'mismatched boot' { $script:proof.Identity.GuestBoot=[guid]::NewGuid().ToString() }
                }
                if ($Case -ne 'missing') { $script:restartContext.Receipt=Get-TestProof $script:proof }
                { Invoke-Plane3Restart $script:restartContext -Confirm:$false } | Should -Throw -ExpectedMessage $Reason
                Should -Invoke Restart-Computer -Exactly -Times 0
            }
            It 'rejects an empty signed object and never dispatches' {
                $script:restartContext.Receipt=Get-TestProof @{}
                { Invoke-Plane3Restart $script:restartContext -Confirm:$false } | Should -Throw
                Should -Invoke Restart-Computer -Exactly -Times 0
            }
            It 'admits a fresh signed proof with an explicitly empty effective file list and zero exposure' {
                $script:proof.Effective.Files.Count | Should -Be 0
                $script:restartContext.Receipt=Get-TestProof $script:proof
                Invoke-Plane3Restart $script:restartContext -Confirm:$false
                Should -Invoke Restart-Computer -Exactly -Times 1
            }
        }
        It 'rejects invalid drain fields' -ForEach @(
            'ConfigAt','FlatAt','Issued','Inventory','Inhibition','Complete','Active','Queued','Processes','Positions',
            'Unprotected','OpenOrders','FillPaths','FlatOwner','Attended','Issuer','Purpose','Effective'
        ) {
            $script:proof[$_]=1
            { Assert-Drain $script:proof $script:identity $script:units $script:now } | Should -Throw
        }
        It 'rejects missing or unsafe effective configuration' -ForEach @('Loaded','Reload','Files','Live','Micro') {
            $script:proof.Effective.Remove($_)
            { Assert-Drain $script:proof $script:identity $script:units $script:now } | Should -Throw
        }
        It 'binds each identity and rejects reuse' -ForEach @('HostId','WindowsBoot','GuestBoot','Challenge') {
            $script:proof.Identity[$_]=''
            { Assert-Drain $script:proof $script:identity $script:units $script:now } | Should -Throw
        }
        It 'rejects early flatness, singleton inventory and expired final check' {
            { Assert-Drain $script:proof $script:identity $script:units ($script:now.AddMinutes(2)) } | Should -Throw
            $script:proof.FlatAt=$script:proof.DrainAt
            { Assert-Drain $script:proof $script:identity $script:units $script:now } | Should -Throw
            $script:proof.FlatAt=$script:proof.Issued-1
            $script:proof.Inventory=@($script:units[0])
            { Assert-Drain $script:proof $script:identity $script:proof.Inventory $script:now } | Should -Throw
        }
        It 'requires one consistent event sequence before the first interactive identity' {
            $id=[guid]::NewGuid().ToString()
            $rows=@(
                @{Id=100;Time=2;InstanceId=$id}
                @{Id=201;Time=3;TaskInstanceId=$id;ResultCode='0';ActionName='C:\Program Files\WSL\wsl.exe'}
                @{Id=102;Time=4;InstanceId=$id}
            )
            $logon=@{Id=4624;Time=5;LogonType=12;TargetUserSid='S-1-12-1-1';TargetUserName='fixture$'}
            Assert-BootAudit $rows @($logon) 1 $true
            { Assert-BootAudit $rows @($logon) 1 $false } | Should -Throw
            { Assert-BootAudit ($rows+$rows) @($logon) 1 $true } | Should -Throw
            $logon.Time=3
            { Assert-BootAudit $rows @($logon) 1 $true } | Should -Throw
            $logon.Time=5
            $rows[1].TaskInstanceId=[guid]::Empty.ToString()
            { Assert-BootAudit $rows @($logon) 1 $true } | Should -Throw
        }
        It 'binds remote health to fresh boot, RPC target and all routes' {
            $routes=@(2222,6768)+(10001..10012)
            $old=[guid]::NewGuid().ToString()
            $health=@{Purpose='Retirement';Identity=$script:identity;Issued=$script:now.ToUnixTimeSeconds();Routes=$routes
                Rpc='connected';Bots=0;Omni='owner-retired';Exporter='healthy';SignedOutPassed=$true;Issuer='MASTER'}
            Assert-Recovery $health $script:identity $routes $old $script:now
            foreach ($field in 'Routes','Rpc','Bots','Issued','Omni','Exporter','SignedOutPassed','Identity') {
                $bad=$health.Clone()
                $bad[$field]=$null
                { Assert-Recovery $bad $script:identity $routes $old $script:now } | Should -Throw
            }
            { Assert-Recovery $health $script:identity $routes '' $script:now } | Should -Throw
        }
    }
}
