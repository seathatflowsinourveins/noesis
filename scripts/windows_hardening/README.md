# Plane 3 Windows hardening

This draft targets elevated, owner-attended, 64-bit Windows PowerShell **Core 7.4+**. CI exercises local fixtures and mocks. It grants no admission to change a host, restart it or retire a watchdog. Firmware, hardware, signer integration and the signed-out recovery drill still require owner validation. No background job schedules changes.

## Validate without a host

From the repository root, run the following in PowerShell 7 with Pester 5.7.1 and PSScriptAnalyzer 1.24.0 available.

```powershell
Import-Module ./scripts/windows_hardening/NoesisWindowsHardening.psm1
Invoke-Pester ./tests/windows_hardening -Output Detailed
foreach ($folder in 'scripts/windows_hardening','tests/windows_hardening') {
    Invoke-ScriptAnalyzer -Path $folder -Recurse -Severity Error,Warning
}
```

The path-filtered Windows workflow also parses every source, checks action pins and scans the scoped files with gitleaks. Local Windows queries are opt-in. `Get-BmcPreflight` performs only a local device inventory and a read-only Get Device ID query. Missing hardware returns N/A. Ambiguous hardware, provider errors or failed queries block proof. Even successful reachability leaves the ipmi_exporter dependency **unverified, Plane 1 MASTER-owned**. No collector, rule or SEL verification is inferred.

## One target per maintenance operation

Use the exported `Invoke-Plane3` command with `-Action Capture`, `-Action Apply` or `-Action Undo`. Each invocation requires the same independently reviewed `-Spec` hashtable and a `-Context` hashtable. `-WhatIf` suppresses the entire operation. Windows prompts before the operation. A fresh Eastern time check protects each write and undo, including the longer weekend buffer for boot-related work.

1. Have the administrator provision an empty `Plane3-<RunId>` directory immediately under the native Program Files directory. Use a fresh canonical GUID for `Context.RunId`. Protect the directory and each staged file against inheritance, links and non-administrator writes. Owner must be SYSTEM or Administrators. Give only those two principals explicit FullControl, with container and object inheritance on directories, none on files, and no propagation flags. The exporter stage also requires the single approved MSI named below.
2. Capture after inspecting the target. Retain the returned lowercase SHA-256 **outside** the stage with the exact target specification. Treat the manifest as sensitive local configuration. Never commit receipts, identifiers, snapshots or binaries.
3. Supply that digest as `-Pin` on apply and undo. The module compares the host and operator binding, requested specification, exact inventory, manifest and current state. Only the captured state and deterministic intermediate and final states are admissible. Reconcile exceptions before retrying the same action. Never replace a missing baseline. A conflicting identity, incomplete MSI state, changed ACL or unidentified partial write requires manual investigation.
4. Undo moves through the same states in reverse. The first undo marker prevents reapplication even after interruption. A completed undo only permits verification of the restored state. Hardware and scheme identity must agree before consuming the UPS baseline. Serialize operations and reverse their order on rollback.

| Spec.Kind | Required selection and behavior |
| --- | --- |
| FastStartup, Update | Fixed registry coordinates. Update requires numeric Hour 0 or 22. All parent keys must already exist. Verify effective policy after refresh with a fresh PolicyReceipt and retry Apply against the same manifest. Registry configuration alone gives no execution credit. |
| Pagefile, Crash, Wsl | One manual system pagefile, measured allocation and free space on the pagefile and dump volumes. Crash requires numeric FilterPages 0 or 1. Both modes reserve worst-case RAM plus header. Wsl requires valid UTF-8 or BOM-marked UTF-16 and the two target sections. Verify actual allocation and Hyper-V policy after boot. |
| Service | Name is SunshineService or spacedeskService. Image is the exact approved SCM command line. All dependents block changes. |
| Orca, Steam | Name is one exact persistent local inbound rule. Image is the independently approved absolute executable path. Review full address, port, service, interface, security and profile filters before capture. Confirm remote RPC following any edit. |
| Exporter | Stage `windows_exporter-0.32.2-amd64.msi` from the [MIT release](https://github.com/prometheus-community/windows_exporter/releases/tag/v0.32.2). The module pins MSI and executable SHA-256 independently. Only 127.0.0.1 port 9182 and the twelve listed collectors are admitted. cs and thermalzone are excluded. |
| Ups | Instance identifies the exact approved HID or USB battery. Requires English powercfg output and unique valid telemetry. |
| Driver, Chassis | Driver requires a signed Attribution for ipmidrv on both paths. Chassis reads owner-observed Context.PowerRestorePolicy. Only always-on or always-off may precede previous. Follow the owner prompt in firmware, update the reading and rerun to verify. No BMC write is implemented. |
| Trial1, Trial2, Trial3 | Require Context.DualConsole true and one trial at a time. Trials 1 and 2 require Instance and Hardware. The first selects the fixed root display, the second the MuMuPlayer adapter. Trial3 only targets HwSchMode. |
| BootStart, Guard, Watchdog | Each captures its own task XML. Supply independently reviewed RestartDigest and ServeDigest. Provision the reviewed restart script separately. This module never deploys, moves or executes profile scripts. Watchdog also requires OldGuestBoot, OldWindowsBoot and Routes with the exact 14 expected ports. |

## Trust and receipt contract

The owner provisions two lowercase SHA-256 strings under the administrator-controlled native HKLM key `SOFTWARE\Noesis\Plane3`. `MasterKeySha256` pins the UTF-8 bytes of the MASTER RSA public XML supplied as `Context.MasterKey`. `ActivationSha256` pins the compact JSON string array of all activation identities in reviewed order, supplied separately as `Context.Inventory`. Include every activation source even outside conventional names. Missing trust material is a stop condition. The module never writes these pins or handles a signing key.

`Get-Plane3Challenge` samples the current host, Windows boot UTC ticks and guest boot GUID through a bounded Windows read, and issues a fresh GUID. Share this identity only with the authorized evidence issuer. Use the same session and set `Context.Challenge` to that GUID. Receipt fields in Context contain Data and Signature byte arrays. Data is strict UTF-8 JSON, at most 64 KiB, signed verbatim with RSA-PSS SHA-256, at least 2048 bits. Use integer Unix seconds for receipt times. All receipts carry Issuer MASTER, Identity, Purpose and Issued. Identity must equal the complete challenge response. See the Pester fixtures for field types.

- `Receipt` requires Purpose Restart. MASTER attests the exact redacted effective configuration, complete pinned runtime inhibition through teardown, no active or queued work or processes, owner attendance and PAPER-confirmed post-drain flatness with zero orders, positions, unprotected shares and fill paths. MASTER owns continuous inhibition and abort restoration. ConfigAt must precede DrainAt, then FlatAt, then issuance. Maximum ages are 30 minutes, 60 seconds for flatness and 30 seconds for issuance. `Invoke-Plane3Restart` consumes the challenge after confirmation and rechecks identity and the weekend window. Never infer safety from stopped services.
- Boot task receipts additionally bind ServeDigest, RestartDigest and one strict SelfTest result. `Recovery` requires Purpose Retirement, complete signed TaskRows and Logons in UTC ticks, AuditCovered, signed-out success, exact Routes, target RPC, zero local bots, owner-confirmed Omni status and exporter health. The local gate repeats boot, task, image, listener and HTTP checks. Retain the watchdog if any evidence is unavailable.
- `PolicyReceipt` requires Purpose EffectiveUpdate, the manifest Pin and the winning Policy with the local Anchor date, Hour, Duration, Saturday Day, Weekly, Enabled, Winner and explicit empty WeekSelectors and Conflicts. The authority must inspect resultant policy after application. `Attribution` requires Purpose DriverAttribution, Driver ipmidrv and SelConfirmed from MASTER. These external receipts are prerequisites. This repository does not produce them.
