# Third-Party Notices

This repository is licensed under the [MIT License](LICENSE). The standalone kernels in `06-sm61-hetero-kernels/` incorporate two small, MIT-licensed algorithmic patterns credited below. No non-MIT or attribution-licensed engine source files are included.

---

## 1. `ggml` / `llama.cpp` — `get_int_from_table_16` E2M1 Nibble Lookup

- **Where used:** `06-sm61-hetero-kernels/src/nc_mx.cu` (`mx_lut`)
- **Upstream source:** `https://github.com/ggml-org/llama.cpp` (`ggml/src/ggml-cuda/vecdotq.cuh`)
- **Pattern:** Register-only 16-entry nibble-to-`int8` lookup via two-stage `__byte_perm` instructions, avoiding shared memory or divergent table loads on Pascal (`sm_61`) and Ampere (`sm_86`).
- **License text (MIT):**

```text
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## 2. Project Maya — AVX2 MXFP4 Nibble-Dot Reduction Structure

- **Where used:** `06-sm61-hetero-kernels/src/nc_cpu_mx.cpp`
- **Upstream source:** `https://github.com/mw00/project-maya` (`src/ds4/ds4_mx_kern.inc`, commit `58ad9406`)
- **Pattern:** `pshufb` nibble-to-`int8` lookup, `vpmaddubsw` + `vpmaddwd`, and the horizontal-add tree (`tree8`) ordering eight block totals in lanes `0, 2, 4, 6, 1, 3, 5, 7`.
- **License text (MIT):**

```text
MIT License

Copyright (c) 2026 Peasant Smith and the Project Maya contributors
Copyright (c) 2026 Niko1221 and the Strata contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## Diagram Typography
Offline-safe font stacks reference `Instrument Serif`, `Geist`, and `Geist Mono` with system serif, sans-serif, and monospace fallbacks so every HTML and SVG diagram renders cleanly with zero external network requests.
