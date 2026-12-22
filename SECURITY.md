# Security Policy

## Scope

`p40-toolkit` includes root-capable system configuration helpers (`systemd` units, `sysctl`, `limits.d`, `kmodsign`/`insmod`, NVML clock setters) and a Windows registry script (`HackFlags`).

- Always inspect scripts and test with `--dry-run` before executing with `sudo` or Administrator privileges.
- `04-diagnostics-probes/nvml-audit.py` is strictly read-only and refuses any non-getter NVML symbol.
- Do not run `01-hardware-setup/windows-pci-rebalance/apply-pci-rebalance.ps1` without keeping the generated `.reg` backup and noting the Windows Recovery undo steps inside `undo-pci-rebalance.ps1`.

## Reporting Issues

If you discover a safety bug (for example, a missing rollback path, unsafe shell quoting, or an unintended hardware mutation), please open a GitHub issue with redacted output (`nvml-audit.py --redact-uuid`), or report it privately via **GitHub → Security → Report a vulnerability**.
