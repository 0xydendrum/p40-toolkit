#Requires -RunAsAdministrator
# Ask Windows' PCI driver to rebalance bridge windows on multi-GPU boards
# (community "HackFlags = 0x600" workaround for Code 12 / insufficient resources
# when pairing a 24 GB Tesla P40 with another discrete GPU).
#
# Always creates a timestamped .reg backup before writing. Reversible via
# undo-pci-rebalance.ps1 followed by a reboot.
$ErrorActionPreference = 'Stop'
$regPath = 'HKLM\SYSTEM\CurrentControlSet\Services\pci\Parameters'
$psPath  = 'HKLM:\SYSTEM\CurrentControlSet\Services\pci\Parameters'
$bak = Join-Path $PSScriptRoot ("pci-params-backup-{0}.reg" -f (Get-Date -Format yyyyMMdd-HHmmss))

if (Test-Path $psPath) {
    reg export $regPath $bak /y | Out-Null
    if ($LASTEXITCODE -ne 0) {
        throw "reg export failed (exit code $LASTEXITCODE); aborting without modifying registry"
    }
    Write-Output "Backup written: $bak"
} else {
    New-Item $psPath -Force | Out-Null
    Write-Output "Created $regPath (did not exist previously)"
}

New-ItemProperty -Path $psPath -Name HackFlags -PropertyType DWord -Value 0x600 -Force | Out-Null
"HackFlags now: 0x{0:X}" -f (Get-ItemProperty $psPath).HackFlags
Write-Output "Reboot to apply. Verify Device Manager no longer reports Code 12 on the Tesla P40."
