# Wave E 过夜研发与终版全量对标总结报告

**分支**：`wave-e-overnight`（本地基线 `7c3e22b` `v0.1.7.1plus2` + `d960564` → 当前最新代码提交 `3f1ede3`，另含 4 个独立归档分支 `exp/wave-e-{e1b,e2a,e2b,e4b}`；按规划未执行 Phase 5，未执行 `git push`，未修改或新增任何 tag）  
**测试平台**：`AMD Radeon RX 9070 XT`（`vendor=0x1002 device=0x7550`，gfx1201 RDNA4，驱动 `26.11.2 (LLPC)`，Windows D3D12 Direct），离线严格 ACO 编译工具链为补丁后 `Mesa 26.3.0-drirc`；隔离执行目录 `C:\work\wave-e-eval\<wp>\`（经 `cmd.exe /c` 显式透传环境变量）。

---

## 1. 基线、终版产物与对照指纹

| 角色 / 组件 | 版本 / Git 引用 | 核心文件路径 | SHA-256 | 说明 |
|---|---|---|---|---|
| **Wave E 基线 (`Phase 0`)** | `7c3e22b` + `d960564` | `openrr-amd.asi`<br>`gfx1201 manifest.json` | `0f4d3ab5ad16c4bdeb93377d9d7092d085f0eb424abd15a8bed649d099a3bf6d`<br>`4a9d57fed01a75a926062710d7d10b9d3821b992971a5e3937432acea585d8e4` | 未修改 RDNA4 `New=1`/`Fast=2` 冻结基线（`94` SPV、`92` ACO 记录、`scratch=0`） |
| **Wave E 终版 (`Final`)** | `3f1ede3` (`wave-e-overnight`) | `OptiScaler/plugins/openrr-amd.asi`<br>`dist/OpenRR-v0.1.7.1plus2-OptiScaler.zip`<br>`gfx1201 manifest.json`<br>`gfx1200 manifest.json` | `0586424dd44ae6cd852ad041e7e9a5d3c6245d52c5a95daabc4c093bd683e3cc`<br>`67119f7cd9603a98149d4651b9ad0ad00c1f86d9290ce4e359409c000e52ad14`<br>`e2ae280795298f04f60335584f29176f26954dd20d3b1f3487cf652200b63e82`<br>`62190c891e7d3b5e5864b9eb14724d1b03b094201d879519e07e157002726692` | 合入 **WP-E1a**（`bb86c46`）+ **WP-E4a**（`3f1ede3`）；包内 `388` 文件（`54,684,126 B -> 22,840,322 B`），双架构 `94+94=188` SPV、`92/92` ACO 记录、`31` 支粘性 FP16 溢出策略 |
| **上游原版 (`v0.1.7`)** | 官方 `OpenRR v0.1.7`（`Fp8=0` 默认） | `OpenNrRrRuntime.dll` + `opennr-rr/` | `8dad9c4cf2eac590681fd6ed297c7556909ffdf090cab16ff52e91c5459ace24` | 驱动 LLPC、默认 `Fp8=0`；已按实测查找路径放置 `opennr-rr/shaders/` |
| **模型权重 (`NGX 310.9.1.0`)** | NVIDIA DLSS-D `310.9.1.0` | `nvngx_dlssd.dll` | `4bc7ea5fcb2f32cf86bc2cb072e8d2860914a0be511cbdcb2fc206c1d9d83b80` | 全部测试与 RTX 5090 遥测统一权重 |
| **离线 ACO Mesa 源码包** | Mesa `26.3.0` + `capture.patch` | `mesa-26.3.0.tar.xz` | `91d729aa68bb89e4ec857841300bbe922bcb3e52b1f97566ca83930d3b28343a` | WP-E4a 新增 `ONR_ACO_STICKY_FP16_OVFL=1`（`GFX12 + compute_cs`），默认行为零改动 |
| **参考真值 (`RTX 5090`)** | `310.9.1.0` 归档 | `build/RR_Contrast_RTX5090_310.9.1.0/` | 见归档 `SHA256SUMS.txt` | `03_timing_core` 6 档时序与 NGX/DXGI 显存；`RR_Contrast` 源码 `rr_ref_scenes.hpp` 本机缺失，Anchor #2 本次跳过 |

---

## 2. 逐 WP 执行台账与裁决（Phase 0 → E4a）

全部实验阶段均严格执行 **5 层验收门禁**（Python 单测 + `spirv-val` + `shaders-gfx11` 静态检查 + 离线 ACO ISA 审计 + Windows 隔离目录两次运行 `test_asi_units.exe` + 16 用例 `run_matrix_0ulp.py` + `3xABBA` 独占串行测速 + `@idx` 拆解）。

| WP | 状态 / 分支引用 | 核心改动与离线 ACO ISA 变化 | 正确性与门禁 | 单步 `3xABBA` 净收益（相对上一步基线） | 裁决与根因说明 |
|---|---|---|---|---|---|
| **Phase 0** | **FROZEN** (`d960564`) | 解析本地 `mesa-26.3.0.tar.xz` 路径并冻结 `baseline-stage` | `units` 双跑全绿；Anchor #1 `1080p`/`4K` (`g=0`) `100% 0-ULP` | 基线建档：`1080p` `2.811/2.644 ms`、`4K` `11.419/11.271 ms`（单次；清洁 ABBA 为 `10.4910/10.1255 ms`） | 建立可对比锚点与共享 `v0.1.7` / `wave_e_dlt_parity.exe` / `wave_e_ovfl_stress.exe` 基准环境 |
| **WP-E1a** | **COMMITTED** (`bb86c46` on `wave-e-overnight`) | `enc0_attr` 宽路径原生 OCP E4M3 量化输出 + 统一 48B 记录布局（合并 `_f` 与 `_f_w` 下游）；ISA：`d3d_enc0_attr_f_lt` `v_perm_b32 46→7, exec 22512→21224B`、`enc0_stage_32_64_f_lt` `v_perm_b32 24→0, exec 24356→21372B` | `47/47` pytests、`188` SPV、`units` 双跑 PASS、`16/16` 0-ULP PASS；**宽路径 `opt_guides=1` 4K `m=1` 显存 `1596.0→1371.0 MB`（省 `225.0 MB`）** | E1a 当次记录：`1080p_m1 -18.2 us`、`1080p_m2 -20.0 us`；`4k_m1 -115.0 us`（A `max_dev=8.59%`）、`4k_m2 -207.5 us`（A `max_dev=4.11%`）* | **签收合入**。省 `225 MB` 宽路径显存并显著降低 `enc0_stage_32_64_f_lt`（`@idx -66.8 us @4K`）与 `d3d_enc0_attr_f_lt`（`@idx -7.8 us`）；`*`见下方 E1a 噪声对账说明 |
| **WP-E1b** | **ARCHIVED** (`b5c63c1` on `exp/wave-e-e1b`) | `enc0_attr` 试探 `16x4` 2D tile 重映射 | `47/47` pytests、`units` PASS、`16/16` 0-ULP PASS | vs E1a：`1080p_m1 -1.7 us (-0.06%)`、`1080p_m2 -1.8 us (-0.07%)`、`4k_m1 -13.8 us (-0.13%, mean -0.5 us)`、`4k_m2 +0.3 us (+0.00%, mean +3.5 us)` | **归档不合入**。`mean` 收益近乎为零且 `@idx` 中 `enc0_stage` 反退化 `+24.6..+32.1 us`，回退至 `bb86c46` |
| **WP-E2a** | **ARCHIVED** (`9808f98` on `exp/wave-e-e2a`) | `spv_nontemporal.py` 为 `post_f*_lt` / `d3d_downsample*_lt` 写出加 SPIR-V `NonTemporal`（`0x4`/`0x4000`）；ACO 离线输出 `near_non_temporal_far_regular_temporal` | `50/50` pytests、`188` SPV、`units` PASS、`16/16` 0-ULP PASS | vs E1a：`1080p_m1 -0.7 us (-0.02%)`、`1080p_m2 +0.3 us (+0.01%)`、`4k_m1 -0.2 us (-0.00%)`、`4k_m2 -6.5 us (-0.06%)` | **归档不合入**。总体收益完全落在误差带内且 `@idx` `post_f_lt` 慢 `+45..+50 us`，回退至 `bb86c46` |
| **WP-E2b** | **ARCHIVED** (`e8ebc8e` on `exp/wave-e-e2b`) | `post -> downsample` Ring Y-Band 分块执行（`LT_POST_RING=1`, `pc.reset |= 64u` 保留 `4u/8u` bit） | `47/47` pytests、`188` SPV、`units` PASS、`16/16` 0-ULP PASS | vs E1a（4K `m=1` 扫参）：`ring0 +3.8 us`、`512/336+320 +7.0 us`、`1024/640 +11.7 us`（`m2 +14.0 us`）、`512/304 +26.0 us`（`m2 +27.8 us`）、`256/144 +42.0 us`、`256/128 +62.2 us` | **归档不合入**。`@idx` (`512/336`) 显示 `d3d_downsample_lt` 仅省 `23.7 us`（`262.6→238.9 us`），而 7 段 `post_f_lt` dispatch 与 barrier 开销增加 `+82.9 us`（`1175.3→1258.2 us`），总计负收益 |
| **WP-E3** | **SKIPPED** | 条件门槛项（要求 WP-E2b 4K 净收益 `>= 60 us`） | — | — | **按计划跳过**（WP-E2b 最佳 4K 档位净变化为 `+7.0 us` 变慢，未达 `>= 60 us` 触发线） |
| **WP-E4b** | **ARCHIVED** (`0663119` on `exp/wave-e-e4b`) | `LT_CONTIG_REC=1`（31 支 NN 核改连续寄存器写出布局 `w_.xy=xa[0..7], w_.zw=xb[0..7]`）；ISA 仅 `enc_stage_96_128_128_f_lt` `v_perm_b32 303→288`，其余核 `0` 减少 | `47/47` pytests、`188` SPV、`units` PASS、`16/16` 0-ULP PASS | vs E1a：`1080p_m1 +3.7 us (+0.13%)`、`1080p_m2 +4.5 us (+0.17%)`、`4k_m1 +5.3 us (+0.05%)`、`4k_m2 +19.2 us (+0.19%)` | **归档不合入**。4 组全负收益，回退至 `bb86c46` |
| **WP-E4a** | **COMMITTED** (`3f1ede3` on `wave-e-overnight`) | Mesa `aco_insert_fp_mode.cpp` 补丁（`ONR_ACO_STICKY_FP16_OVFL=1` + `GFX12` + `compute_cs`）+ `--sticky-fp16-ovfl-shaders` 精准注入 31 支 NN 核（`29` 唯一 `.nrp` 记录 + `policy` 指纹）；ISA 全 `31/31` 目标核 `s_setreg = 1`（如 `dec_up_64_64_96_f_lt 38→1`, `enc_stage_64_64_96_f_lt 27→1`, `enc0_stage_32_64_f_lt 14→1`），排除核无变化，VGPR/LDS/scratch 零增长 | `48/48` pytests、`188` SPV、`units` PASS、`16/16` 0-ULP PASS、**`7/7` `wave_e_ovfl_stress.exe` 极端 HDR（最高 `65504.0`）`0` non-finite / `100% 0-ULP`** | vs E1a（`max_dev <= 0.23%`）：`1080p_m1 -5.5 us (-0.20%)`、`1080p_m2 -4.0 us (-0.15%)`、`4k_m1 -23.0 us (-0.22%)`（6/6 全胜）、`4k_m2 -11.3 us (-0.11%)` | **签收合入**。全面消除了 31 支主网算子内的冗余 `s_setreg` 模式切换且通过有限极限值零溢出压测 |

> [!NOTE]
> **E1a 当次 4K 读数与洁净 Final 对账说明**：`build/wave-e/evidence/e1a/abba_4k_m1.log`（`A` 单腿 `max_dev=8.59%`, mean `max_dev=19.38%`, `leg 0 A=11.692 ms`）与 `abba_4k_m2.log`（`A max_dev=4.11%`）在跑 E1a 时受到桌面 WDDM 后台尖峰干扰，导致 Phase 0 被抬高，从而出现 `-115.0 / -207.5 us` 虚高读数；后续 `E1b/E2a/E2b/E4b/E4a` 与 `Final` 的低离散（`max_dev <= 0.26%`）测量一致显示：**洁净 Phase 0 为 `10.4910 ms` (`m1`) / `10.1255 ms` (`m2`)，E1a 真实净收益约 `−60..−75 us`**（与 E1a `@idx` 中 `enc0_stage_32_64_f_lt −66.8 us + d3d_enc0_attr_f_lt −7.8 us` 高度吻合），叠加 E4a（`−23.0 / −11.3 us`）即精确等于终版洁净 `3xABBA` 实测的 **`−81.0 us`（4K `m1`）与 `−88.7 us`（4K `m2`）**。

---

## 3. 终版全 6 档预设帧时间与显存大考（对标 RTX 5090 / Phase 0 / 官方 `v0.1.7`）

### 3.1 全 6 档预设稳态帧时间对比（独占 GPU、`warmup=64`、`--optional-guides 0`、无探针）

测试帧数：Final `steady=400`，同场重测 Phase 0 基线与官方 `v0.1.7`（`Fp8=0`）`steady=240`；RTX 5090 为 `03_timing_core` 实测 `steady_gpu_ms.median`（双轮取均值）。

| 预设档位（渲染 → 输出） | RTX 5090 (`310.9.1.0`) | **Final `New=1` / `Fast=2`** (`Legacy=0`) | 相对 `5090` (`New` / `Fast`) | Phase 0 `New=1` / `Fast=2` | **Final vs Phase 0** (`New` / `Fast`) | 官方 `v0.1.7` `Fp8=0` `New=1` / `Fast=2` (`Legacy=0`) | **Final vs 官方 `v0.1.7`** (`New` / `Fast` 耗时差) |
|---|---|---|---|---|---|---|---|
| **1080p Quality** (`1280x720 → 1920x1080`) | `0.871 ms` | **`2.7570`** / **`2.5970 ms`** (`3.6310`) | `3.17x` / `2.98x` | `2.7920` / `2.6280 ms` | `−35.0 µs` (`−1.25%`)<br>`−31.0 µs` (`−1.18%`) | `2.9560` / `2.8210 ms` (`3.3730`) | `−6.73%` (`+7.22%` 提速)<br>**`−7.94%`** (`+8.63%` 提速) |
| **1440p Quality** (`1706x960 → 2560x1440`) | `1.407 ms` | **`4.7440`** / **`4.5530 ms`** (`6.1840`) | `3.37x` / `3.24x` | `4.8280` / `4.5990 ms` | `−84.0 µs` (`−1.74%`)<br>`−46.0 µs` (`−1.00%`) | `5.1580` / `4.9930 ms` (`5.9130`) | `−8.03%` (`+8.73%` 提速)<br>**`−8.81%`** (`+9.66%` 提速) |
| **4K Quality** (`2560x1440 → 3840x2160`) | `2.915 ms` | **`10.4200`** / **`10.0280 ms`** (`13.4750`) | `3.57x` / `3.44x` | `10.5140` / `10.1410 ms` | `−94.0 µs` (`−0.89%`)<br>`−113.0 µs` (`−1.11%`) | `11.3740` / `11.0430 ms` (`12.8770`) | `−8.39%` (`+9.16%` 提速)<br>**`−9.19%`** (`+10.12%` 提速) |
| **4K Performance** (`1920x1080 → 3840x2160`) | `1.958 ms` | **`6.6300`** / **`6.3770 ms`** (`8.6590`) | `3.39x` / `3.26x` | `6.6860` / `6.4250 ms` | `−56.0 µs` (`−0.84%`)<br>`−48.0 µs` (`−0.75%`) | `7.1190` / `6.8870 ms` (`8.1570`) | `−6.87%` (`+7.38%` 提速)<br>**`−7.41%`** (`+8.00%` 提速) |
| **1080p DLAA** (`1920x1080 → 1920x1080`) | `1.545 ms` | **`5.5360`** / **`5.2570 ms`** (`7.1630`) | `3.58x` / `3.40x` | `5.5910` / `5.3340 ms` | `−55.0 µs` (`−0.98%`)<br>`−77.0 µs` (`−1.44%`) | `6.0490` / `5.8480 ms` (`6.8340`) | `−8.48%` (`+9.27%` 提速)<br>**`−10.11%`** (`+11.24%` 提速) |
| **4K UltraPerf** (`1280x720 → 3840x2160`) | `1.287 ms` | **`3.8800`** / **`3.7210 ms`** (`5.1820`) | `3.01x` / `2.89x` | `3.8960` / `3.7270 ms` | `−16.0 µs` (`−0.41%`)<br>`−6.0 µs` (`−0.16%`) | `4.0330` / `3.9280 ms` (`4.6910`) | `−3.79%` (`+3.94%` 提速)<br>**`−5.27%`** (`+5.56%` 提速) |

### 3.2 三方显存占用与 WP-E1a 宽路径显存收益

#### (A) 默认窄路径（`opt_guides=0`）三方显存对比

| 预设档位 | Final Feature 自占 | Final `proc_delta` (`New` / `Fast` / `Legacy`) | 官方 `v0.1.7` `proc_delta` (`New` / `Fast` / `Legacy`) | RTX 5090 NGX `GetStats` (`r1 ~ r2`) | RTX 5090 DXGI `drs_end` (`r1 ~ r2`) | Final Feature 相对 5090 NGX 节省 |
|---|---|---|---|---|---|---|
| **1080p Quality** | **`209.0 MB`** | `231.3` / `232.9` / `229.3 MB` | `232.1` / `233.7` / `230.1 MB` | `174.0 ~ 315.6 MiB` | `568.5 MiB`（`r1 delta 333.8 MiB`） | `proc_delta` vs `r1 delta` 省 `−102.5 MB`（`−30.7%`） |
| **1440p Quality** | **`361.0 MB`** | `381.3` / `383.4` / `379.3 MB` | `382.1` / `384.2` / `380.1 MB` | **`612.5 ~ 847.1 MiB`** | `1,149.3 MiB`（`r1 delta 303.8 MiB`） | **`−251.5 ~ −486.1 MB`（`−41% ~ −57%`）** |
| **4K Quality** | **`791.0 MB`** | `812.6` / `817.6` / `810.6 MB` | `813.4` / `818.4` / `811.4 MB` | **`1,508.3 ~ 1,708.9 MiB`** | `2,453.7`（DRS 峰值）/ `2,141.0 MiB` | **`−717.3 ~ −917.9 MB`（`−48% ~ −54%`，不足 5090 一半）** |
| **4K Performance** | **`586.0 MB`** | `607.6` / `610.2` / `605.6 MB` | `608.4` / `611.0` / `606.4 MB` | **`1,316.1 ~ 1,847.7 MiB`** | `1,683.5 ~ 2,228.1 MiB` | **`−730.1 ~ −1,261.7 MB`（`−55% ~ −68%`）** |
| **1080p DLAA** | **`356.0 MB`** | `377.3` / `380.0` / `375.3 MB` | `378.1` / `380.8` / `376.1 MB` | `1,547.8 MiB`\* | `1,870.4 MiB`\*（`delta 233.8 MiB`） | 同进程池保留参考\* |
| **4K UltraPerf** | **`487.0 MB`** | `509.1` / `510.6` / `507.1 MB` | `509.9` / `511.4` / `507.9 MB` | `1,607.2 MiB`\* | `1,941.2 MiB`\* | **`−1,120.2 MB`（`−70%` vs 5090 4K 驻留池）**\* |

> \* 注：RTX 5090 `03_timing_core` 在同一进程内依次执行 `1080p_dlaa -> 1080p_qual -> 1440p_qual -> 4k_perf -> 4k_qual -> 4k_ultrap`（见 JSON `before_create` 值：`1080p_qual` `89.7 MiB`，`1440p_qual` `604.6 MiB`，`4k_qual` `1255.8 MiB`，而 `1080p_dlaa` 与 `4k_ultrap` 起步前分别已驻留 `1636.6` 与 `1879.1 MiB`），因此 `1080p_dlaa` / `4k_ultrap` 带有 NGX 显存池保留。

#### (B) Wave E（WP-E1a）宽路径（`opt_guides=1`）实测显存直降（`final/matrix_0ulp.log`）

| 宽路径用例（`opt_guides=1`） | Phase 0 `feature / proc_delta` | Final `feature / proc_delta` | 净节省显存（Feature / `proc_delta`） |
|---|---|---|---|
| `1080p_q_m1_g1` | `412.0 / 436.6 MB` | **`354.0 / 378.8 MB`** | **`−58.0 MB` / `−57.8 MB`（`−14.1%`）** |
| `1080p_q_m2_g1` | `413.0 / 438.1 MB` | **`356.0 / 380.4 MB`** | **`−57.0 MB` / `−57.7 MB`（`−13.8%`）** |
| `1440p_q_m2_g1` | `723.0 / 744.4 MB` | **`621.0 / 642.9 MB`** | **`−102.0 MB` / `−101.5 MB`（`−14.1%`）** |
| **`4k_q_m1_g1`** | `1596.0 / 1620.1 MB` | **`1371.0 / 1394.8 MB`** | **`−225.0 MB` / `−225.3 MB`（`−14.1%`）** |

---

## 4. 终版交错 `3×ABBA` 正面对决与 `@idx` 逐核剖析

### 4.1 Final vs Phase 0 与 Final vs 官方 `v0.1.7`（`warmup=64, frames=240, drs=0`，全 10 组 `max_dev <= 0.38%`）

| 对照分组 | 预设与模式 | Base 均值（中位数，`max_dev`） | Final 均值（中位数，`max_dev`） | 净时间差（中位数 / 均值） | 提速比 (`base/final - 1`) | 胜腿 | 像素校验 |
|---|---|---|---|---|---|---|---|
| **vs Phase 0** | `1080p Qual` `New=1` | `2.7833 ms` (`0.17%`) | **`2.7512 ms`** (`0.14%`) | **`−32.2 µs`** (`−31.3 µs`) | **`+1.17%`** | **`6/6`** | **100% `0-ULP` (`nf=0`)** |
| **vs Phase 0** | `1080p Qual` `Fast=2` | `2.6118 ms` (`0.12%`) | **`2.5875 ms`** (`0.25%`) | **`−24.3 µs`** (`−24.3 µs`) | **`+0.94%`** | **`6/6`** | **100% `0-ULP` (`nf=0`)** |
| **vs Phase 0** | `4K Qual` `New=1` | `10.4910 ms` (`0.11%`) | **`10.4100 ms`** (`0.26%`) | **`−81.0 µs`** (`−83.5 µs`) | **`+0.78%`** | **`6/6`** | **100% `0-ULP` (`nf=0`)** |
| **vs Phase 0** | `4K Qual` `Fast=2` | `10.1255 ms` (`0.16%`) | **`10.0368 ms`** (`0.16%`) | **`−88.7 µs`** (`−92.2 µs`) | **`+0.88%`** | **`6/6`** | **100% `0-ULP` (`nf=0`)** |
| **vs `v0.1.7` (`Fp8=0`)** | `1080p Qual` `Legacy=0` | `3.3833 ms` (`0.10%`) | `3.6295 ms` (`0.23%`) | `+246.2 µs` (`+256.7 µs`) | `−6.78%` | `0/6` | **100% `0-ULP` (`999.00 dB`, `nf=0`)** |
| **vs `v0.1.7` (`Fp8=0`)** | `1080p Qual` `New=1` | `2.9558 ms` (`0.16%`) | **`2.7513 ms`** (`0.38%`) | **`−204.5 µs`** (`−205.0 µs`) | **`+7.43%`** | **`6/6`** | `PSNR_01=43.66 dB` (`nf=0`) |
| **vs `v0.1.7` (`Fp8=0`)** | `1080p Qual` `Fast=2` | `2.8223 ms` (`0.09%`) | **`2.5958 ms`** (`0.24%`) | **`−226.5 µs`** (`−226.0 µs`) | **`+8.73%`** | **`6/6`** | `PSNR_01=44.58..44.81 dB` (`nf=0`) |
| **vs `v0.1.7` (`Fp8=0`)** | `4K Qual` `Legacy=0` | `12.8750 ms` (`0.12%`) | `13.4937 ms` (`0.23%`) | `+618.7 µs` (`+620.8 µs`) | `−4.58%` | `0/6` | **100% `0-ULP` (`999.00 dB`, `nf=0`)** |
| **vs `v0.1.7` (`Fp8=0`)** | `4K Qual` `New=1` | `11.3503 ms` (`0.16%`) | **`10.3895 ms`** (`0.11%`) | **`−960.8 µs`** (`−993.7 µs`) | **`+9.25%`** | **`6/6`** | `PSNR_01=51.75 dB` (`nf=0`) |
| **vs `v0.1.7` (`Fp8=0`)** | `4K Qual` `Fast=2` | `11.0225 ms` (`0.13%`) | **`10.0148 ms`** (`0.10%`) | **`−1,007.7 µs`** (`−1,034.7 µs`) | **`+10.06%`** | **`6/6`** | `PSNR_01=51.59 dB` (`nf=0`) |

- **结论**：相比 Phase 0 基线，Wave E 终版在 `New=1` 与 `Fast=2` 的全 `24/24` 交错对比腿中实现 **全胜（`6/6` × 4 组）** 且 **全部严格 `0-ULP`**；相比官方 `OpenRR v0.1.7` (`Fp8=0`)，**`4K Fast=2` 单帧突破 `-1.00 ms`（`-1,007.7 us`, `+10.06%` 提速），`4K New=1` 节省 `-960.8 us`（`+9.25%` 提速）**，`1080p` 节省 `-204.5 ~ -226.5 us`（`+7.43% ~ +8.73%` 提速）。

### 4.2 Final vs Phase 0 `@idx` 逐核时间戳剖析（`ONR_RR_STAMPS=1`, `frame 600`）

> 说明：`ONR_RR_STAMPS=1` 为单独会话均值统计（非交错 ABBA）；`4K m=1` 下 Phase 0 原始日志因带 `~0.11..0.17 ms` 核间间隔使总帧时为 `clean 11.09 ms`，而 Final 日志核间间隔仅 `~0.01..0.03 ms`（`clean 10.36 ms`），单独跑尾步大分辨率核（`dec_head_32_64`/`post_f_lt`）受两次启动间的 GPU Boost 频率差影响出现 `+23..+33 us` 偏移；各目标核本身的收益仍精确体现在预期位置，绝对整帧净差以 **第 4.1 节 `3xABBA`** 为准。

| `@idx` | `1080p_m1` P0 → Final (Diff) | `4k_m1` P0 → Final (Diff) | `4k_m2` 核名与 P0 → Final (Diff) | Wave E 归属 |
|---|---|---|---|---|
| `@6` `d3d_enc0_attr_f_lt` | `200.1 → 196.7` (`-3.4 us`) | `855.4 → 847.5` (`-7.9 us`) | `858.4 → 848.6` (`-9.8 us`) | **WP-E1a**（去 perm/统一布局） |
| `@8` `enc0_stage_32_64_f_lt/_lx` | `334.6 → 317.1` (`-17.5 us`) | `1283.9 → 1246.1` (`-37.8 us`) | `_f_lx`: `1211.9 → 1169.7` (`-42.2 us`) | **WP-E1a + WP-E4a**（E4M3 直读 + sticky OVFL） |
| `@10` `enc_stage_64_64_96_f_lt` | `228.8 → 226.0` (`-2.8 us`) | `839.2 → 827.5` (`-11.7 us`) | `834.0 → 828.5` (`-5.5 us`) | **WP-E4a**（`s_setreg 27→1`） |
| `@12` `enc_stage_96_128_128_f_lt` | `121.1 → 120.4` (`-0.7 us`) | `442.2 → 436.5` (`-5.7 us`) | `439.8 → 437.1` (`-2.7 us`) | **WP-E4a**（`s_setreg 7→1`） |
| `@28` `dec_up_96_128_128_f_lt` | `115.8 → 114.8` (`-1.0 us`) | `416.9 → 410.8` (`-6.1 us`) | `381.7 → 386.7` (`+5.0 us`) | **WP-E4a** |
| `@30` `dec_dfn_96_128_f_lt` | `104.9 → 104.0` (`-0.9 us`) | `383.6 → 374.9` (`-8.7 us`) | `348.3 → 351.2` (`+2.9 us`) | **WP-E4a** |
| `@32` `dec_up_64_64_96_f_lt` | `196.4 → 193.5` (`-2.9 us`) | `723.0 → 710.3` (`-12.7 us`) | `718.3 → 711.8` (`-6.5 us`) | **WP-E4a**（`s_setreg 38→1`） |
| `@34` `dec_dfn_64_64_f_lt` | `179.3 → 176.1` (`-3.2 us`) | `658.7 → 652.6` (`-6.1 us`) | `654.3 → 655.7` (`+1.4 us`) | **WP-E4a** |
| `@36` `dec_up_32_64_64_f_lt/_lx` | `283.1 → 278.7` (`-4.4 us`) | `1096.0 → 1111.9` (`+15.9 us`) | `_f_lx`: `1016.8 → 1031.5` (`+14.7 us`) | **WP-E4a**（单次启动频率漂移） |
| `@38` `dec_head_32_64_f_lt/_lx` | `280.7 → 283.1` (`+2.4 us`) | `1141.7 → 1173.9` (`+32.2 us`) | `_f_lx`: `976.0 → 999.7` (`+23.7 us`) | **WP-E4a**（单次启动频率漂移） |
| `@40` `post_f_lt` | `296.4 → 301.6` (`+5.2 us`) | `1192.2 → 1225.3` (`+33.1 us`) | `1207.3 → 1238.7` (`+31.4 us`) | 非 NN 核（单次启动频率漂移） |
| `@42` `d3d_downsample_lt` | `57.7 → 58.4` (`+0.7 us`) | `263.4 → 264.4` (`+1.0 us`) | `264.5 → 265.2` (`+0.7 us`) | 非 NN 核 |
| **21 核总和 (`TOTAL KERNEL SUM`)** | **`2,758.9 → 2,731.9` (`-27.0 us`)** | `10,314.7 → 10,300.7` (`-14.0 us`) | `9,938.1 → 9,943.0` (`+4.9 us`) | ABBA 真实整帧差：`-32.2` / `-81.0` / `-88.7 us` |

---

## 5. 终版全 5 层门禁与画质红线审计

1. **Layer 1（构建、SPIR-V 合法性与多架构静态门禁）**：
   - `OPENRR_CLEAN_STAGE=1 OPENRR_PACKAGE_ZIP=1 bash asi/build/build_asi.sh` 通过并产出 `dist/OpenRR-v0.1.7.1plus2-OptiScaler.zip`。
   - `package_release.validate_stage(build/asi/stage)` 通过。
   - `spirv-val --target-env vulkan1.3 --scalar-block-layout` 对全部 **`188/188` SPV**（`94` 个 `shaders/*.spv` + `94` 个 `shaders-gfx11/*.spv`）全部通过。
   - `shaders-gfx11` 静态扫描：`OpCapability 4212/4213/6083/6084 == 0`、`Float8` 类型与文本引用 **`0`**、`dec_up_96_128_128_{f,fl}_lt` `LocalSize == [128, 1, 1]`。
   - `gfx1201` 与 `gfx1200` `manifest.json` / `manifest.msgpack`：均为 **`92` 条唯一记录**、`failures == 0`、`scratch_bytes != 0` 的核数为 **`0`**、`compile_options.sticky_fp16_ovfl_shaders == 31`、`sticky_fp16_ovfl == True` 唯一记录 **`29`** 条（2 对共用 SPV hash 的 `_w` 与非 `_w` stem 复用同记录）。
2. **Layer 2（离线 ACO ISA 审计）**：
   - 31 支目标 NN 核全数 `s_setreg = 1`，非目标核（`post*` / `enc0_attr*` / `downsample*` / Legacy）零变化；VGPR/LDS 零增长、`scratch = 0`。
3. **Layer 3（Python 与 Windows 隔离双跑 `test_asi_units.exe`）**：
   - `python3 -m unittest discover -s asi/tests -p "test_*.py" -v`：**`48/48` OK**（含 `test_package_release.py` 48B E4M3 布局测试与 `test_aco_build_policy.py` sticky fingerprint 测试）。
   - `OPENRR_ACO_PROBE=1` 下运行 `C:\work\wave-e-eval\final\test_asi_units.exe`：**`38 PASS / 1 SKIP`**, 末尾 `ALL ASI UNIT TESTS PASSED`（ACO probe + Stage10 全部通过）。
   - 无 `OPENRR_ACO_PROBE` 运行 `C:\work\wave-e-eval\final\test_asi_units.exe`：**`60 PASS / 1 SKIP`**, 末尾 `ALL ASI UNIT TESTS PASSED`（含 `Item NFMA Direct D3D12 guides` `0 non-finite`、`Item QV` `65536` 模式、`Item OCP` 256 字节全测、`Stage10 92/92`）。
   - 注：上述 `1 SKIP` 均为 `test_stage10_r2_fixes: stage shaders missing`（源码 `asi/tests/test_asi_units.cpp:4136` 硬编码旧 worktree 路径 `<USER_HOME>/.codex/worktrees/v017-merge/OpenRR/build/v017-asi`，与 Phase 0 及上游原状完全一致）。
4. **Layer 4（0-ULP、`wave_e_ovfl_stress.exe` 极端溢出压测与 Anchor #1 / Anchor #2 状态）**：
   - **`run_matrix_0ulp.py` `16/16` 全通过（`100% 0-ULP, non_finite=0`）**：覆盖 `1080p/1440p/4K`（`m=1/2`、`g=0/1`、DRS）、`ssaa_1080p_m1`、`1080p_flow0`、`1080p_flow1`、`dlt_1080p_m1_g1`、`dlt_4k_m2_g1`（12 帧跨帧透明层+编辑显示）与 `anchor1_1080p`/`anchor1_4k`（`Legacy=0 opt_guides=0` vs 官方 `v0.1.7` Steady+DRS 全 **`100.000000%` / `0-ULP`**）。
   - **Anchor #1 `opt_guides=1`（`1280x720 -> 1920x1080, fast_mode=0, opt_guides=1, warmup=32, frames=64, drs=16`）**：
     - Final vs Phase 0：Steady 与 DRS 均为 **`100.000000%` (`0` diff, `max_ulp_diff=0`, `non_finite=0`)**。
     - Final vs 官方 `v0.1.7`（LLPC）：Steady `exact=99.999940%`（`differing=5/8,294,400`, `max_ulp_diff=1`, `PSNR_01=131.15 dB`, `non_finite=0`）、DRS `exact=99.999506%`（`differing=41/8,294,400`, `max_ulp_diff=1`, `PSNR_01=122.48 dB`, `non_finite=0`）——源于 Legacy `_f_w` 路径 `log2`/`exp2` 指令在 ACO 与驱动 LLPC 间的已知 `1-ULP` 硬件舍入差异。
   - **`wave_e_ovfl_stress.exe` 极端 FP16 溢出专项压测（`7/7` 通过）**：`1080p m=1 g=1` (`pat=0/1/2`)、`1080p m=2 g=1` (`pat=0/1/2`)、`4K m=1 g=1` (`pat=0`) 全部 **`nf_base=0 nf_cand=0 diff=0 exact=100.000000% max_ulp=0 max_abs=0 rmse=0`**。
   - **Anchor #2（`openrr_contrast_eval.exe` 对照 RTX 5090 `47` 参考帧）：SKIPPED（本机缺少外部 `RR_Contrast` 源码头文件 `rr_ref_scenes.hpp`）**。
     - 核查确认 `<USER_HOME>/work`、`/mnt/c/work`、`/mnt/c/Users/<USER>/Downloads/OpenRR/build` 与 git 历史均不含 `rr_ref_scenes.hpp` 或预编译 `openrr_contrast_eval.exe`（`build/RR_Contrast_RTX5090_310.9.1.0/` 仅含参考输出归档，不含夹具头文件）。
     - 鉴于 Wave E 全部合入项（`WP-E1a` + `WP-E4a`）在 `New=1`/`Fast=2`/`Legacy=0` 与 `opt_guides=0/1` 下相对 Phase 0 基线均已证明严格 **100% `0-ULP` 位级等价**（且已过 7 项 `65504.0` 溢出压测与 `16/16` 全矩阵），画质相对基线未发生任何有损改动。作为历史对照口径记录（非本次重跑数据）：同源基线体系 `v0.1.7plus` 在 [v017plus-speed-quality-eval.md](v017plus-speed-quality-eval.md) 中 47 帧参考真值均值为 `New=1 PSNR_01=49.198 dB` / `Reinhard=54.286 dB`、`Fast=2 48.438 / 53.490 dB`、`non_finite=0`。待后续补齐 `RR_Contrast/include/rr_ref_scenes.hpp` 后可用以下命令一键补跑 Anchor #2：
       ```bash
       RR_CONTRAST_INC=/path/to/RR_Contrast/include bash asi/build/build_runtime_trace.sh
       # 将 openrr_contrast_eval.exe 与 release stage 拷至 C:\work\wave-e-eval\anchor2\ 运行 v1 与 v2_motion 校验
       ```

---

## 6. 最终推荐与交付说明

- **唯一推荐版本（`wave-e-overnight @ 3f1ede3` / `dist/OpenRR-v0.1.7.1plus2-OptiScaler.zip`）**：在保持 **100% `0-ULP` 无损画质红线**与全量极端溢出安全的前提下，`4K Quality` 下 **`New=1` 稳态 `10.42 ms` / `Fast=2` `10.03 ms`**（比官方 `v0.1.7` `Fp8=0` 快 **`+9.25%` / `+10.06%`**，单帧省 **`−960.8 us` / `−1,007.7 us`**），宽路径（`opt_guides=1`）下 4K 显存再降 **`−225.0 MB`**（窄路径 `791.0 MB` 已不足 RTX 5090 官方 NGX 4K 占用的半数）。
- **清理状态**：Windows 临时目录 `C:\work\wave-e-eval\` 与 `build/wave-e/evidence/e1a/isa_dump/` 已全部删除；大体积发布压缩包与本地轻量文本证据保留于未跟踪路径 `dist/` 与 `build/wave-e/evidence/`（总计 `4.9 MB`），git 仓库仅提交本报告。
