# Contributing to p40-toolkit

Thanks for helping keep Pascal (`sm_61`) and mixed-generation local-LLM workstations fast, safe, and well documented.

## Guidelines

1. **Keep scripts safe by default:**
   - Every hardware- or root-modifying script must accept `--help` and `--dry-run`.
   - Target GPUs by UUID or PCI bus ID (never assume device index `0` or `1`).
   - Always revert volatile clock/power settings inside `trap cleanup EXIT INT TERM`.
2. **Never commit private machine data:**
   - Redact GPU UUIDs (`nvml-audit.py --redact-uuid`), personal paths, usernames, hostnames, and private benchmark corpora.
3. **Preserve canonical arithmetic in `06-sm61-hetero-kernels/`:**
   - Keep `-ffp-contract=off` (host) and `--fmad=false` (CUDA) so CPU AVX2, CPU scalar, `sm_61`, and `sm_86` remain bit-identical.
4. **Test before opening a PR:**
   ```bash
   CUDA_VISIBLE_DEVICES="" pytest -v tests/test_toolkit.py
   ```
   If you modify CUDA kernels, also run `make -C 06-sm61-hetero-kernels test-cpu` and (if you have a CUDA 12.x host) `test-gpu`, noting your GPU model, driver branch, and CUDA version in the PR.
5. **Licensing:**
   - All contributions are submitted under the [MIT License](LICENSE). Third-party MIT/BSD/Apache-2.0 snippets are allowed only with upstream copyright and license notices added to [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
