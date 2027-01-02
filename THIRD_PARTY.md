# Third-Party Notices and Licenses

The offline source-level ACO address32 capture strategy in
`asi/build/mesa/prepare_capture.py` and the dual-capture validation in
`asi/build/build_aco_records.py` are adapted from the OpenNR record producer
by Matheus Ferreira (`MatheusFerreiraS` / OpenNR). These adaptations are
incorporated and distributed in this repository under the **PolyForm
Noncommercial License 1.0.0** (see `LICENSE`) pursuant to direct permissive
authorization from the copyright holder to `TheAutomatic`. That authorization
applies solely to `TheAutomatic` / this repository and does not grant any
separate MIT or commercial license to third parties. These files are offline
build tools only and are not linked into the distributed Windows runtime.

OtterRR (`OtterRR.asi`, formerly OpenRR-ASI) is derived from upstream OpenRR and incorporates or adapts the following upstream and third-party software components:

---

## 1. Upstream OpenRR (`gpu/`, `runtime/`)

Upstream project: [OpenNeuralRendering/OpenRR](https://github.com/OpenNeuralRendering/OpenRR) (Matheus Ferreira / OpenNR).
Direct upstream MIT permission grant (2026-12-21): [OpenNeuralRendering/OpenRR/blob/main/MIT-PERMISSION.md](https://github.com/OpenNeuralRendering/OpenRR/blob/main/MIT-PERMISSION.md).

Original upstream MIT permission notice and license text preserved below:

```text
Permission under MIT terms

The OpenNR project, copyright holder of OpenRR, grants mochizuki0323 (DLSSNR-AMD) and TheAutomatic (OtterRR, formerly
OpenRR-ASI, and related projects) permission to use, copy, modify, merge, publish, distribute, sublicense and/or sell
the code of OpenRR, including the versions released under GPL-3.0-or-later, under the terms of the MIT License below.
The copyright notice and this permission notice must be kept in all copies or substantial portions. This grant is to
these two only; everyone else receives the code under the license in LICENSE.

The grant covers OpenNR's own code. It does not cover parts co-authored by other contributors (such as the changes based
on j0nsh1n's rdna4-study) or third-party code listed in THIRD_PARTY.md; those keep their own terms.
No NVIDIA material is in this repository or covered by this grant.

Date: 2026-12-21

---

MIT License

Copyright (c) 2026 Matheus Ferreira de Souza (OpenNR)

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

## 2. DLSSNR-AMD ASI Shell (`asi/src/rr_*.cpp`, `asi/src/rr_*.hpp`, `asi/build/`)

Adapted from `DLSSNR-AMD` (`windows/src/pe/`), Copyright (c) 2026 mochizuki0323.
- The PAL ELF, MessagePack, NRPAL002 parser and prologue in `gpu/src/rr_pal_binary.hpp` are adapted from `windows/src/core/nr_pal_binary.hpp` of the same project under the MIT license below.
- `asi/src/rr_ngx_abi.hpp` contains ABI declarations transcribed from NVIDIA NGX SDK headers (`nvsdk_ngx.h`, `nvsdk_ngx_defs.h`, `nvsdk_ngx_defs_dlssd.h`, `nvsdk_ngx_params.h`, `nvsdk_ngx_vk.h`) for binary interoperability without NVIDIA SDK header dependencies.

```text
MIT License

Copyright (c) 2026 mochizuki0323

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

## 3. d4r Wave64 Shader & Architecture Adaptations (`gpu/shaders/w64/`, `gpu/shaders/include/onr_rows64.glsl`, `gpu/src/w64_*.{hpp,cpp}`)

Upstream project: [countervolts/d4r](https://github.com/countervolts/d4r) (`v0.2.1`, Copyright (c) d4r contributors).

Selected RDNA 4 Wave64 compute kernel designs and shader adaptations are derived from `d4r` (`v0.2.1`) and incorporated into OtterRR pursuant to direct permission from the `d4r` authors. These adaptations are redistributed as part of OtterRR under the **PolyForm Noncommercial License 1.0.0** (see `LICENSE` and `NOTICE`); this permission applies to OtterRR and does not grant any separate license to third parties.

---

## 4. OptiScaler Plugin SDK (`asi/src/optiscaler_plugin.h`)

Upstream project: [optiscaler/OptiScaler](https://github.com/optiscaler/OptiScaler) (`plugin_sdk/optiscaler_plugin.h`).

```text
MIT License

Copyright (c) 2026 OptiScaler contributors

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

## 5. MinHook (`asi/third_party/minhook/`)

Full license text in `asi/third_party/minhook/LICENSE.txt`.

```text
MinHook - The Minimalistic API Hooking Library for x64/x86
Copyright (C) 2009-2017 Tsuda Kageyu.
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions
are met:

 1. Redistributions of source code must retain the above copyright
    notice, this list of conditions and the following disclaimer.
 2. Redistributions in binary form must reproduce the above copyright
    notice, this list of conditions and the following disclaimer in the
    documentation and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED
TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A
PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER
OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

================================================================================
Portions of this software are Copyright (c) 2008-2009, Vyacheslav Patkov.
================================================================================
Hacker Disassembler Engine 32 C
Copyright (c) 2008-2009, Vyacheslav Patkov.
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions
are met:

 1. Redistributions of source code must retain the above copyright
    notice, this list of conditions and the following disclaimer.
 2. Redistributions in binary form must reproduce the above copyright
    notice, this list of conditions and the following disclaimer in the
    documentation and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED
TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A
PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE REGENTS OR
CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

-------------------------------------------------------------------------------
Hacker Disassembler Engine 64 C
Copyright (c) 2008-2009, Vyacheslav Patkov.
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions
are met:

 1. Redistributions of source code must retain the above copyright
    notice, this list of conditions and the following disclaimer.
 2. Redistributions in binary form must reproduce the above copyright
    notice, this list of conditions and the following disclaimer in the
    documentation and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED
TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A
PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE REGENTS OR
CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

---

## 6. Khronos Vulkan-Headers (`asi/third_party/vulkan/`)

Copyright 2015-2026 The Khronos Group Inc. Dual-licensed under `Apache-2.0 OR MIT` (see `asi/third_party/vulkan/LICENSE.md`; full Apache-2.0 text at <https://opensource.org/licenses/Apache-2.0>, MIT text below):

```text
MIT License

Copyright 2015-2026 The Khronos Group Inc.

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

## 7. Mesa RADV / ACO (offline build tool)

Offline shader records are generated with Mesa 26.3.3, pinned to
`fdf425f62482414d8de33b623f2519819b5cb6a0`, with the source patches in
`asi/build/mesa/`. Mesa RADV/ACO sources used here retain their upstream MIT
license notices. The package includes generated shader records; Mesa shared
libraries, the noop DRM shim and the capture executable are build tools and
are not distributed in the Windows stage. See `asi/build/mesa/README.md` for
patch provenance and reproducible build instructions.

---

## 8. Noto Sans CJK SC (`OtterRR/lang/fonts/NotoSansCJKsc-Regular.ttf`)

Menu CJK glyph coverage (`zh-CN`, `ja`, `ko`) uses Google Noto Sans CJK SC,
licensed under the SIL Open Font License, Version 1.1.
Full license text in `asi/lang/fonts/Noto-CJK-LICENSE.txt`.
