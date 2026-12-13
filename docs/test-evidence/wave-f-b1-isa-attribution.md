# Wave F WP-B1：离线 ACO ISA 归因与止损裁决报告（NO-GO）

> **裁决结论**：❌ **`NO-GO`（触发硬止损门禁，当场止损归档，不进入真机实现）**  
> **归因基线**：`wave-f @ 2413334`（代码终版 `3f1ede3`）、目标架构 `gfx1201`（RDNA4 Wave32）、离线编译器 `Mesa 26.3.0-drirc` ACO（含 `WP-E4a` `ONR_ACO_STICKY_FP16_OVFL=1`、`ONR_ACO_PRECISION=native`、`ONR_ACO_VECTOR_LOADS=1`、`ONR_ACO_CMAT_ADDRESS=1`）  
> **上游依据**：[WaveF_Plan.md §4 WP-B1](../local-plans/WaveF_Plan.md)（硬门禁：加载期静态权重预重排单核实证可减 `v_perm_b32 >= 100` 且 VGPR/scratch 零恶化，否则立即止损）

---

## 1. 核心量化结论（权重侧 vs 激活侧 100% 精确拆解）

对全部 3 个目标核（及其 `_fl_lt` 伴生核）的 `RADV_DEBUG=shaders` post-RA ACO IR 与最终指令流逐条回溯 `v_perm_b32` 的源寄存器（`src1` 字节源）、基址 SGPR（push constant 偏移）与消费指令（`v_wmma_*` 操作数 A vs 操作数 B）后，结果如下：

| 目标核（`gfx1201` ACO） | 执行体 / 关键宏 | VGPR / SGPR / LDS / Scratch / 代码体 | 总 `v_perm_b32` | **权重侧 `v_perm_b32`** | **激活侧 `v_perm_b32`** | 激活侧来源精确拆解 |
|---|---|---|---:|---:|---:|---|
| **`enc_stage_64_64_96_f_lt`** | `W2`, `ENC_MERGE_IN=1`, `LT_MI8`, `LT_MRG8`, `FP8QV`, `LT_PV8` | `240 / 108 / 9,728 B / 0 / 26,600 B` | **`256`** | **`0` (`0.0%`)** | **`256` (`100.0%`)** | `BB12`: **`128`**（`ENC_MERGE_IN` 读 `pc.x` 激活平面 8 次 `global_load_dwordx4` → `REC2Y` 拆入 16 个 `QB8`）<br>`BB58`: **`128`**（`LT_MRG8` 读 LDS 激活镜像 `lds4` 16 次 `ds_read_b64` → `REC2Y` 拆入 16 个 `QB8`） |
| **`enc_stage_96_128_128_f_lt`** | `W2`, `LT_MRG8`, `FP8QV` | `256 / 108 / 12,288 B / 0 / 23,068 B` | **`303`** | **`0` (`0.0%`)** | **`303` (`100.0%`)** | `BB12`: **`111`**（`XIN2Y` 读 `pc.x` 激活平面 6 次 `global_load_dwordx4` → 12 个 `QB8`：`96` 条核心字节拼装 + `15` 条 `256 VGPR` 压力下 RA 就地子字复制/打包）<br>`BB77`: **`192`**（`LT_MRG8` 读 LDS 激活镜像 `lds4` 24 次 `ds_read_b64` → `REC2Y` 拆入 24 个 `QB8`） |
| **`enc_stage_128_128_160_f_lt`** | `TR`, `LT_MRG8`, `FP8QV` | `256 / 108 / 29,696 B / 0 / 28,096 B` | **`320`** | **`0` (`0.0%`)** | **`320` (`100.0%`)** | `BB12`: **`64`**（`XIN8` 读 `pc.x` 激活平面 4 次 `global_load_dwordx4` → 8 个 `QB8`）<br>`BB67`: **`256`**（`LT_MRG8` 读 LDS 激活镜像 `lds4` 32 次 `ds_read_b64` → `REC2Y` 拆入 32 个 `QB8`） |
| **3 核合计** | — | 全部 `scratch = 0` | **`879`** | **`0` (`0.0%`)** | **`879` (`100.0%`)** | **静态权重预重排可削减 `v_perm_b32 = 0` / 核（硬门禁 `< 100`）** |

> 补充对照（`_fl_lt` 流式变体）：`enc_stage_96_128_128_fl_lt`（`VGPR=256, LDS=25,600 B, scratch=0, v_perm_b32=240`）与 `enc_stage_128_128_160_fl_lt`（`VGPR=256, LDS=29,696 B, scratch=0, v_perm_b32=320`）同样全由激活侧 `XIN8`/`LT_MRG8` 产生。

---

## 2. 源码与 ACO ISA 逐链路核证

### 2.1 为什么权重侧 `v_perm_b32 == 0`？

1. **FP8 静态权重已处于 RDNA4 Wave32 原生连续布局**：
   - `gpu/src/engine.cpp:305-370`（`UQ`/`UT8`/`U8`）已将 `in_a`、`in_b`、`fc1`、`fc2`、`mrg_w` 的 OCP E4M3 权重尾部按自然行优先 `[row][K]` 顺序存放；
   - Shader 中所有 FP8 权重加载均通过 `coopMatLoad(QA8, E4View(...).v, off, stride, ROW)`（以及 `enc_stage_64_64_96_f_lt` 中 `LT_PV8` 对 `in_b` 的 `coopMatLoad(QB8, E4View(wb8).v, ..., ENC_C, COL)`，其中 `[X][C]` 按列取 `16×16` B-tile 沿 `C` 维度同样 8 字节连续）；
   - 在 `gfx1201` Wave32 下，每个 lane 沿 `K` 维度持有 8 个连续 E4M3 字节，ACO 将全部 FP8 权重 `coopMatLoad` 直接降为**单条 `global_load_dwordx2`**，零 `v_perm_b32` 便直喂 `v_wmma_f32_16x16x16_fp8_fp8` 的矩阵 A（或 `LT_PV8` 的矩阵 B）。
2. **FP16 静态权重（`wout`、`dfn_w`）同样零 `v_perm_b32`**：
   - `wout` 与 `dfn_w` 通过 `coopMatLoad(MA, F16Buf, ..., ROW)` 加载，ACO 直接降为**单条 `global_load_dwordx4`**（8 个连续 FP16），直喂 `v_wmma_f16_16x16x16_f16` 矩阵 A，零 `v_perm_b32`。
3. **ISA 实证（WMMA 操作数回溯）**：
   - 全部 3 个核中，`v_wmma_f32_16x16x16_fp8_fp8` 的矩阵 A 操作数（权重）100% 由 `global_load_dwordx2`（或注意力的 `ds_read_b64` / `v_cvt_pk_fp8_f32`）直接提供；没有任何一条权重 `global_load_*` 流入 `v_perm_b32`。

### 2.2 全部 `879` 条 `v_perm_b32` 的真实成因（100% 激活侧）

1. **基址核验**：
   - 在 `enc_stage_64_64_96_f_lt`（`%126:s[26-27]`）、`enc_stage_96_128_128_f_lt`（`%118:s[30-31]`）、`enc_stage_128_128_160_f_lt`（`%115:s[22-23]`）中，`BB12` 流入 `v_perm_b32` 的全部 `global_load_dwordx4` 均由 RADV 内联首对用户 SGPR（`s[1]`→`s[9]` + `s[2]`，即 `struct P` 偏移 `0x00` 的 **`pc.x` 输入激活平面**）寻址；
   - `BB58`（`enc_stage_64`）、`BB77`（`enc_stage_96`）、`BB67`（`enc_stage_128`）中流入 `v_perm_b32` 的全部源数据均来自 `ds_read_b64` 读取的 **`LT_MRG8` LDS 激活镜像 `lds4`**（由 `XOUT2_MIR` / `XOUT_MIR` 写入当前层输出激活 `x2`）。
2. **指令形态与 `16 × v_perm_b32 / uvec4` 放大机理**：
   - 激活平面采用 `arena_pos` 交错排布，每个 `uint32`（`w[k]`）的低 2 字节（byte `0,1`）属于通道块 `ya`，高 2 字节（byte `2,3`）属于通道块 `yb`；
   - `REC2Y`（`gpu/shaders/include/onr_block_w2.glsl:21-23`、`onr_block_fast.glsl:356-358`）与 `XIN2Y`（`onr_block_w2.glsl:239-245`）对每个 `uvec4` 的 16 个字节逐字节执行标量 `uint8_t` 拆分与 `QB8` 元素赋值：
     ```glsl
     ya[2 * k_]     = uintBitsToFloate4m3EXT(uint8_t(o_ & 0xffu));
     ya[2 * k_ + 1] = uintBitsToFloate4m3EXT(uint8_t((o_ >> 8) & 0xffu));
     yb[2 * k_]     = uintBitsToFloate4m3EXT(uint8_t((o_ >> 16) & 0xffu));
     yb[2 * k_ + 1] = uintBitsToFloate4m3EXT(uint8_t(o_ >> 24));
     ```
   - ACO 的 `lower_to_hw_instrs` 将每个 8-bit 写入降为一条独立的字节插入 `v_perm_b32`（典型选择器序列 `0x07060500` / `0x07060104` / `0x07000504` / `0x01060504` 拼 `ya`，`0x07060502` / `0x07060304` / `0x07020504` / `0x03060504` 拼 `yb`），导致每 1 个 `uvec4`（16 字节激活）消耗 **16 条 `v_perm_b32`**（其中每 4 条才拼出一个 32-bit VGPR）。
   - 具体计数严格吻合：
     - `enc_stage_64_64_96_f_lt`：`ENC_MERGE_IN` 8 个 `uvec4 × 16 = 128` + `LT_MRG8` 8 个 `uvec4 × 16 = 128` = **`256`**；
     - `enc_stage_96_128_128_f_lt`：`XIN2Y` 6 个 `uvec4 × 16 = 96` + `256 VGPR` 压力下 4 组就地 `v_perm` 暂存拆解（`4 × 3 = 12`）与 3 条 `0x7060100` 对齐搬移（`+3`，共 `111`）+ `LT_MRG8` 12 个 `uvec4 × 16 = 192` = **`303`**；
     - `enc_stage_128_128_160_f_lt`：`XIN8` 4 个 `uvec4 × 16 = 64` + `LT_MRG8` 16 个 `uvec4 × 16 = 256` = **`320`**。

---

## 3. 门禁裁决与后续建议

1. **WP-B1 硬止损裁决**：
   - 加载期静态权重预重排在 `enc_stage_64_64_96_f_lt`、`enc_stage_96_128_128_f_lt`、`enc_stage_128_128_160_f_lt` 上实际可消除的权重侧 `v_perm_b32` 均为 **`0` 条/核**，远低于硬门禁 `>= 100` 条/核；且 `enc_stage_96` 与 `enc_stage_128` 已顶在 `256 VGPR` 天花板。
   - 依 `WaveF_Plan.md §4 WP-B1` 硬止损门禁，**立即裁定 `WP-B1 = NO-GO`**，不修改任何权重加载代码、不占用真机 GPU 测速队列。
2. **附带架构洞察（留档备查，不属于 `WP-B1`）**：
   - 激活侧 `REC2Y` / `XIN2Y` / `XIN8` 的 16 条单字节 `v_perm_b32 / uvec4` 源于“逐字节拆解再重装”，理论上每 2 个 `u32` 只需 2 条 16-bit 级 `v_perm_b32`（`0x05040100` 与 `0x07060302`），即 1 个 `uvec4` 仅需 **4 条** 而非 **16 条** `v_perm_b32`（零内存布局变化、零显存开销、严格 `0-ULP`）。但该优化属于 **ACO 编译器 lowering 或 Track A（`WP-A3`）GLSL 寄存器打包技巧**（且须验证在 `enc_stage_96/128` `256 VGPR` 压力下不触发 spill 及实机 `3×ABBA` 净收益），而非 `WP-B1` 静态权重副本路线。

---

## 4. 离线复现命令

```bash
python3 <USER_HOME>/work/OpenRR/build/wave-e/isa_audit.py --sticky-fp16-ovfl \
  <USER_HOME>/work/OpenRR/build/wave-e/baseline-stage/openrr-amd/shaders/enc_stage_64_64_96_f_lt.spv \
  <USER_HOME>/work/OpenRR/build/wave-e/baseline-stage/openrr-amd/shaders/enc_stage_96_128_128_f_lt.spv \
  <USER_HOME>/work/OpenRR/build/wave-e/baseline-stage/openrr-amd/shaders/enc_stage_128_128_160_f_lt.spv
```
