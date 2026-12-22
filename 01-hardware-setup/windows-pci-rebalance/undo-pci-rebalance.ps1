#Requires -RunAsAdministrator
# Undo apply-pci-rebalance.ps1 by removing HackFlags, then reboot.
#
# Recovery if Windows fails to boot after setting HackFlags:
#   1. Let boot fail twice (or hold Shift + Restart) to open Recovery.
#   2. Troubleshoot -> Advanced options -> Command Prompt.
#   3. Run:
#        reg load HKLM\OFF C:\Windows\System32\config\SYSTEM
#        reg query HKLM\OFF\Select /v Current
#        # Replace 001 below with ControlSet00<Current> from the query above:
#        reg delete "HKLM\OFF\ControlSet001\Services\pci\Parameters" /v HackFlags /f
#        reg unload HKLM\OFF
#      (If C:\Windows does not exist in Recovery, check D:\ or E:\ first.)
$ErrorActionPreference = 'Stop'
$psPath = 'HKLM:\SYSTEM\CurrentControlSet\Services\pci\Parameters'
$props = Get-ItemProperty $psPath -ErrorAction SilentlyContinue
if ($null -ne $props -and $props.PSObject.Properties.Name -contains 'HackFlags') {
    Remove-ItemProperty -Path $psPath -Name HackFlags
    Write-Output "HackFlags removed. Reboot to restore default PCI window allocation."
} else {
    Write-Output "HackFlags is not set; nothing to undo."
}
