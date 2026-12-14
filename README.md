<div align="center">
  <h1>OtterRR</h1>
  <p><strong>原 OpenRR-ASI</strong> · AMD Radeon 光线重建插件</p>
  <p>
    <a href="https://github.com/TheAutomatic/OtterRR/releases"><img src="https://img.shields.io/github/v/release/TheAutomatic/OtterRR?include_prereleases&label=Release&color=007ec6" alt="Release" /></a>
    <a href="https://github.com/TheAutomatic/OtterRR/releases"><img src="https://img.shields.io/github/downloads/TheAutomatic/OtterRR/total?label=Downloads&color=4c1" alt="Downloads" /></a>
    <img src="https://img.shields.io/badge/Platform-Windows%20x64%20%7C%20Linux-555555" alt="Platform: Windows x64 | Linux" />
    <img src="https://img.shields.io/badge/GPU-AMD%20RDNA%204%20%2F%203.5%20%2F%203-ED1C24" alt="GPU: AMD RDNA 4 / 3.5 / 3" />
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-PolyForm%20Noncommercial-007ec6" alt="License: PolyForm Noncommercial" /></a>
  </p>
  <p><strong>简体中文</strong> · <a href="README.en.md">English</a></p>
</div>

> [!IMPORTANT]
> **源码公开 · 完全免费 · 严禁倒卖与抹除署名**：本仓库（**OtterRR**，原 `OpenRR-ASI`）由 `TheAutomatic` 编写/修改的独立 ASI 插件代码、构建打包工具及编译发行产物基于 **[PolyForm Noncommercial License 1.0.0](LICENSE)** 公开授权，仅限个人非商业使用，严禁有偿售卖、收费整合包/网盘/群分发及收费代安装。**二次修改/衍生分发须严格遵守 [NOTICE](NOTICE)**：允许署二改作者名，但必须完整保留原始作者（`TheAutomatic`）与全部上游作者（[OpenNeuralRendering/OpenRR](https://github.com/OpenNeuralRendering/OpenRR)、[mochizuki0323/DLSSNR-AMD](https://gitlab.com/mochizuki0323/DLSSNR-AMD) 等）署名、官方仓库链接及 `Required Notice:` 声明，严禁移除署名或篡改二进制信息/版本号冒充原创。如付费购买请立即申请退款并举报卖家！详见[许可证、免费声明与署名要求](#许可证)。

本项目衍生自 [Matheus Ferreira (`@MatheusFerreiraS`)](https://github.com/MatheusFerreiraS) 的 **[OpenRR](https://github.com/OpenNeuralRendering/OpenRR)**，在其基础光线重建网络实现之上，深度重构并新增定制了大量 GPU 计算内核，完成了底层算子调优、RDNA 4 离线 ACO 与原生 FP8 硬件加速管线及 v2.0 高速推理架构，并封装为面向 **[OptiScaler](https://github.com/optiscaler/OptiScaler)** 的原生 `.asi` 插件（配套 **[RedOtter](https://github.com/TheAutomatic/dlss-5-amd-project)** 生态开箱即用）。

**v2.0 系列（当前版本 `v2.0.1`）** 围绕 AMD 显卡的实际光追游戏体验全面打磨，兼顾**高规格画面还原度**与**轻快高效的运行速度**：偏爱极致画质与诊断对比的玩家可启用 **`Fidelity (Best Quality)` 高保真模式**；日常游玩则可使用采用 NVIDIA 同款运算精度并深度提速的 **`Standard` 标准模式与多档预设**（在 RX 9070 XT 240 帧热稳态离线基准测试中，`4K Quality` 下 **`v2.0 (Exp)` 仅 `7.121 ms`、`Ultra Performance` `7.847 ms`、`Balanced` 默认档 `8.978 ms`、`Full` 零补丁基线 `9.355 ms`**，第 1 轮进程显存净增低至 **`674.3–708.6 MiB`**，较官方 RTX 5090 NGX 常驻显存占用节省过半）。

**快速导航**：[1. 核心亮点](#1-核心亮点) · **[2. ⚡ 安装与升级](#2--安装与升级)** · [3. 预设档位与性能速查](#3-预设档位与性能速查) · [4. 常见问题与排查](#4-常见问题与排查) · [5. 构建与开源许可](#5-构建与开源许可) · [许可证](#许可证)

---

## 1. 核心亮点

- **⚡ 更快、更省显存的 RDNA 4 推理管线**：由本项目独立构建并持续打磨的离线预编译 ACO 管线、RDNA 4 原生 FP8 硬件加速与统一显存复用池，让各分辨率档位都保持轻快的帧耗时（RX 9070 XT `4K Quality` 原生直调稳态：`v2.0 (Exp)` **`7.121 ms`**、`Ultra Performance` **`7.847 ms`**、`Balanced` **`8.978 ms`**、`Full` **`9.355 ms`**）；`4K Quality` 第 1 轮进程本地显存净增仅 **`674.3–708.6 MiB`**（较官方 RTX 5090 NGX 常驻 `1.32–1.71 GiB` 节省过半），且动态分辨率（DRS）切换时**显存不翻倍**、保留历史画面不闪屏。
- **🎯 单一下拉 7 档协同：覆盖高保真参考到极限高速畅玩**：
  - **`Fidelity (Best Quality)`（高保真模式）**：全程使用未裁剪的高精度参考核并结合 RDNA 4 无损硬件提速；在同组以 RTX 5090 为参照的离线对比中，于 RX 9070 XT 参测 12 项配置内取得最高的复杂运动（`49.94 dB`）与高动态 HDR（`47.32 dB`）参考一致性，适合画质党与诊断对比。
  - **`Standard`（标准模式 6 档）**：采用与 NVIDIA 同款的硬件运算精度，涵盖 **`Full` / `Quality` / `Balanced`（默认）/ `Performance` / `Ultra Performance` / `v2.0 (Exp)`**。其中 **`Ultra Performance`**（`7.847 ms`）提供接近 `Full` 级别主干结构下的 8 ms 内高帧体验，**`v2.0 (Exp)`**（`7.121 ms`）进一步引入自研高速推理架构与 `.onrv2c1` 紧凑载荷，以小幅画质让步换取较 `RTX 5070`（`8.671 ms`）低 `17.9%` 的帧耗时。
- **🔌 官方 OptiScaler 原生 ASI 插件与稳定运行保障**：无需定制修改版 OptiScaler，以标准 `.asi` 插件形态自动注册光线重建通道与游戏内 **`PLUGINS -> OtterRR`** 统一单下拉设置面板，支持实时查看 GPU 耗时、免重启切换档位（`Re-init Upscaler`）、外部编辑 `OtterRR.ini` 约 0.5 秒自动生效及内置中日韩高清字体。针对实机运行进一步加固：修复 D3D12 下切换 `Fidelity`/`Standard` 或可选引导图时偶发 `DXGI_ERROR_DEVICE_HUNG` 的隐患，优化原生 Vulkan 可选引导图直读与渲染线程录制开销，在非 UAV 回退/桥接紧密 `RGBA16F` 路径免除冗余中间缓冲与拷贝，并完善自动曝光历史初始化；同一份 `OtterRR-v2.0.1.zip` 通用包支持 **Windows x64** 与 **Linux / SteamOS（Wine / Proton，Mesa RADV >= 26.3）**。
- **🛡️ 零原厂权重携带与安全校验**：发行包不携带任何闭源原厂模型权重，仅包含纯自研零原厂权重数据包（`.onrwdiff` / `.onrslim1` / `.onrv2c1`）；启动时自动读取游戏自带或用户自备的正版 `nvngx_dlssd.dll`（支持 **`310.9.1.0`** 与 **`310.9.16.0`**）并完成 SHA-256 完整性核验，文件不匹配或损坏时安全停用（fail-closed），绝不崩溃或静默输出错误画面。

---

## 2. ⚡ 安装与升级

### 2.1 运行环境要求

- **支持显卡**：
  - **AMD Radeon RX 9000 系列（RDNA 4）**：主力完整支持，启用 RDNA 4 原生 FP8 硬件加速与离线 ACO 优化管线（`Ultra Performance` 与 `v2.0 (Exp)` 自动走 RDNA 4 专属路径）。
  - **AMD Radeon RX 7000 系列 / 780M / 800M 等（RDNA 3 / 3.5）**：实验性支持，运行时自动切换至独立的 `shaders-gfx11/` 管线路径（RDNA 3 自动展开 `Quality` 选项，高速实验档自动回退兼容路径）。
- **支持操作系统**（同一份通用压缩包）：
  - **Windows x64**：需近期 AMD Adrenalin 驱动（支持 Vulkan 1.3 与 D3D12 直通 / 原生 Vulkan）。
  - **Linux / SteamOS（Wine / Proton）**：系统安装 **Mesa RADV >= 26.3** 即可直接运行，无需替换系统驱动或配置启动包装脚本。
- **前置框架**：官方 **[OptiScaler](https://github.com/optiscaler/OptiScaler) v0.10 nightly**。
- **原版 `nvngx_dlssd.dll` 文件**：支持 **`310.9.1.0`** 与 **`310.9.16.0`**（许多支持光线重建的游戏目录中已自带；本仓库与发布包不提供该文件，需由游戏自带或用户自行放入）。

### 2.2 方式一：使用 RedOtter 图形化启动器一键安装（推荐）

推荐使用 **[RedOtter (`dlss-5-amd-project`)](https://github.com/TheAutomatic/dlss-5-amd-project)** 图形化启动器（提供 Windows 与 Linux / SteamOS 版本）一键完成插件部署、在线更新、文件校验以及与其他插件的协同配置。

### 2.3 方式二：手动解压安装（Windows & Linux 通用包）

1. 确保游戏目录（游戏 `.exe` 所在目录）已部署好官方 **OptiScaler v0.10 nightly**（目录内有 `dxgi.dll` 等代理 DLL 与 `OptiScaler.ini`）。
2. 将 `OtterRR-v2.0.1.zip` 直接解压到游戏根目录，确认文件结构如下：

```text
<游戏根目录>（即游戏 .exe 与 OptiScaler.ini 所在目录）
├── dxgi.dll                        # 官方 OptiScaler v0.10 nightly（或 winmm.dll 等代理 DLL）
├── OptiScaler.ini                  # 必须开启 [Plugins] LoadAsiPlugins=true
├── nvngx_dlssd.dll                 # 游戏自带或用户自备（支持 310.9.1.0 / 310.9.16.0；也可放在 OtterRR/ 下）
├── OtterRR.ini                     # OtterRR 配置文件（外部编辑约 0.5 秒自动热重载，兼容旧 openrr-amd.ini）
├── OptiScaler/
│   └── plugins/
│       └── OtterRR.asi             # OtterRR 核心 ASI 插件（切勿改名为 *-loadlate.asi）
└── OtterRR/
    ├── patches/                    # v2.0 零原厂权重数据包（共 7 个：*.onrwdiff / ultra_perf.onrslim1 / v2.onrv2c1）
    ├── shaders/                    # RDNA 4 着色器（共 137 个 *.spv）
    ├── shaders-gfx11/              # RDNA 3 / 3.5 着色器（共 109 个 *.spv）
    ├── aco/                        # Windows RDNA 4 离线预编译 ACO 管线（gfx1201 / gfx1200；Linux 自动忽略）
    ├── lang/                       # 多语言文件（English / zh-CN / ja / ko）与内置中日韩字体（fonts/）
    └── tools/                      # 离线抓包一键自检工具（otterrr-cap-check.exe / .py）
```

3. 打开 `OptiScaler.ini`，开启 ASI 插件加载（OptiScaler 默认关闭）：

```ini
[Plugins]
LoadAsiPlugins=true
```

4. **Linux / SteamOS（Wine / Proton）补充要点**：
   - 解压时请保持 **`OptiScaler/plugins/OtterRR.asi`** 目录大小写不变（`O` 与 `S` 大写），确保在区分大小写的 Linux 文件系统上与 OptiScaler v0.10 目录正确合并；
   - Steam 启动项设置为：`WINEDLLOVERRIDES="dxgi=n,b" %command%`。

<details>
<summary>展开查看：从旧版升级注意事项与 <code>SHA256SUMS.txt</code> 完整性校验</summary>

- **从 `v1.0.x` 升级**：v2.0 已统一补丁命名与着色器清单。解压覆盖前，请**先清空旧的 `OtterRR/patches/`、`OtterRR/shaders/`、`OtterRR/shaders-gfx11/` 与 `OtterRR/aco/` 文件夹**再解压 v2.0.1，避免旧版命名补丁或旧着色器混留；原有的 `OtterRR.ini` 可直接保留。
- **从 `v0.1.x`（`openrr-amd.asi`）升级**：请**务必删除**旧版 `OptiScaler/plugins/openrr-amd.asi`、`openrr-amd/` 文件夹及早期遗留的 `openrr-ngx-host.dll`（并清理 `OptiScaler.ini` 中手动填写的 `[Libraries] NvngxPath`），防止新旧插件重复加载；旧 `openrr-amd.ini` 会自动兼容读取并在首次保存时迁移。
- **校验发布包完整性（`SHA256SUMS.txt`）**：
  - **Linux / WSL**：`sha256sum -c SHA256SUMS.txt`
  - **Windows PowerShell**：`Get-Content SHA256SUMS.txt | ForEach-Object { $h,$f = $_ -split '\s+',2; if ((Get-FileHash ($f.TrimStart('*')) -Algorithm SHA256).Hash.ToLower() -ne $h.ToLower()) { Write-Warning "MISMATCH: $f" } }`

</details>

---

## 3. 预设档位与性能速查

### 3.1 游戏内预设下拉菜单与 INI 配置说明

进游戏后按 `Insert` 打开 OptiScaler 菜单 → **`PLUGINS -> OtterRR`**，已统一为**单个预设下拉框**（切换后点击 `Re-init Upscaler` 免重启生效）：默认展示 `Full`、`Balanced`（默认）、`Ultra Performance`、`v2.0 (Exp)` 四个常用档位；勾选下方的 **`More Presets`（更多预设）** 后可额外显示 `Fidelity (Best Quality)`、`Quality` 与 `Performance`（RDNA 3 自动展开 `Quality`）。

也可直接编辑 `OtterRR.ini` 的 `[OtterRR]` 节（修改 `Mode` / `Preset` 约 0.5 秒自动热重载，[OtterRR.ini](asi/OtterRR.ini)）：

| 菜单显示名 | INI `Mode` | INI `Preset` | 默认菜单可见 | 特点与适用场景 |
|---|---|---|---|---|
| **高保真（最佳画质）** (`Fidelity (Best Quality)`) | `fidelity` *(兼容 `legacy`)* | *自动忽略* | 勾选 `More Presets` | 未裁剪 FP16 全参考核 + RDNA 4 无损硬件提速；7 档中参考一致性最高，适合画质党与诊断对比 |
| **完整** (`Full`) | `standard` | `full` | 直接显示 | 零补丁标准基线（FP8 高速管线 + 无损后处理加速），适合基准对标与离线抓包采集 |
| **质量** (`Quality`) | `standard` | `quality` | 勾选 `More Presets` *(RDNA 3 自动显示)* | 轻度加速预设（`quality.onrwdiff`），保留高画质接近 `Full` |
| **平衡（默认）** (`Balanced`) | `standard` | `balanced` | 直接显示（默认） | 默认推荐预设（`balanced.onrwdiff`），兼顾高帧率、低显存与静/动态画面稳定性 |
| **性能** (`Performance`) | `standard` | `performance` | 勾选 `More Presets` | 高刷提速预设（`performance.onrwdiff`），`4K Quality` 与 `RTX 5070` 基本持平 |
| **超性能** (`Ultra Performance`) | `standard` | `ultra_performance` | 直接显示 | RDNA 4 高速低显存档（`ultra_perf.onrslim1`，RDNA 3 自动兼容回退）；`4K Quality` 稳态落在 `8 ms` 以内 |
| **v2.0（实验）** (`v2.0 (Exp)`) | `standard` | `v2.0` / `v2_experimental` | 直接显示 | RDNA 4 极限提速实验模型（`v2.onrv2c1` + `v2.onrwdiff`，RDNA 3 自动兼容回退）；画质低于 `Ultra Performance`，换取最高帧率 |

### 3.2 RX 9070 XT 性能、显存与画质速查（240 帧热稳态）

测试平台：**AMD Radeon RX 9070 XT（RDNA 4，`gfx1201`）**，Windows 11，D3D12 原生直调（单帧串行 GPU 区间计时第 2 轮 240 帧统一双中项 P50），加载 **`nvngx_dlssd.dll 310.9.1.0`**（经逐段核验，供 OtterRR 提取使用的全部 186 项 Preset F 权重、24 项标量与噪声表与 `310.9.16.0` 100% 逐字节一致；数据采自 `v2.0.0-alpha` 定版性能/画质基准，`v2.0.1` 的 D3D12 直通路径主干与渲染算子不变）。

| 档位 / 模式（按 `4K Quality` 耗时升序） | `1080p Quality` | `1440p Quality` | `4K Performance` | **`4K Quality`** | 4KQ 第 1 轮进程显存净增 | 对 RTX 5090 参考 `PSNR_01` *(静态 / 运动 / HDR)* |
|---|---:|---:|---:|---:|---:|---:|
| **`v2.0 (Exp)`** *(极限提速实验)* | **`1.880 ms`** | **`3.235 ms`** | **`4.544 ms`** | **`7.121 ms`** | `684.5 MiB` | `42.53 / 36.66 / 34.97 dB` |
| **`Ultra Performance`** *(RDNA 4 高速)* | `2.077 ms` | `3.575 ms` | `4.970 ms` | **`7.847 ms`** | `708.6 MiB` | `46.83 / 40.00 / 37.94 dB` |
| **`Performance`** | `2.329 ms` | `3.987 ms` | `5.482 ms` | **`8.676 ms`** | `708.4 MiB` | `51.73 / 44.25 / 42.26 dB` |
| **`Balanced`（默认推荐）** | `2.431 ms` | `4.088 ms` | `5.658 ms` | **`8.978 ms`** | `683.1 MiB` | `52.29 / 46.06 / 43.54 dB` |
| **`Quality`** | `2.491 ms` | `4.222 ms` | `5.803 ms` | **`9.279 ms`** | `683.1 MiB` | `53.31 / 48.09 / 45.64 dB` |
| **`Full`** *(零补丁基线)* | `2.521 ms` | `4.273 ms` | `5.887 ms` | **`9.355 ms`** | **`674.3 MiB`** | `53.67 / 48.38 / 45.69 dB` |
| **`Fidelity (Best Quality)`** *(高保真)* | `3.477 ms` | `5.914 ms` | `8.346 ms` | **`13.040 ms`** | `810.8 MiB` | **`55.00 / 49.94 / 47.32 dB`** |

> 口径说明：显存列为独立第 1 轮（r1）DXGI 进程本地显存净增（MiB），非内部特征字段估算值；`PSNR_01` 为 24 帧 RTX 5090 `310.9.1.0` 输出参照下非 DRS 抽样均值（全 7 档全部实现 `0` 非有限值与 `98/98` 输入哈希门禁通过）。

<details>
<summary>展开查看：OptiScaler 完整游戏链路开销、跨卡/跨方案对比参考与 DRS 动态分辨率显存稳定性</summary>

- **OptiScaler 完整游戏链路观测差**：经 `OptiScaler (dxgi.dll)` 挂载运行（含状态保存/恢复与交换链集成），RX 9070 XT 在 `4K Quality` 下相对原生直调的观测差值为 **`+0.004 ~ +0.087 ms`**（`v2.0 (Exp)` `7.208 ms`、`Ultra Performance` `7.873 ms`、`Balanced` `8.993 ms`、`Full` `9.416 ms`、`Fidelity` `13.044 ms`）；因宿主进程与交换链差异，第 1 轮进程显存净增相对原生直调约高 `+100.3 MiB`。同挂载路径下 **`Ultra Performance`（`7.873 ms`）较 `WrongGPU v0.6.5 Fast`（`13.733 ms`）耗时低 `42.7%`**。
- **跨显卡速度参照（`4K Quality` 统一 240 帧双中项 P50）**：
  - NVIDIA 参照平台：`RTX 5090` `2.918 ms`、`RTX 5080 FE` `5.155 ms`、`RTX 4080` `5.805 ms`、`RTX 5070 Ti` `6.161 / 6.352 ms`（两张零售样卡独立测得）、`RTX 5070` `8.671 ms`。`RX 9070 XT` 上 **`OtterRR v2.0 (Exp)`（`7.121 ms`）与 `Ultra Performance`（`7.847 ms`）分别较 `RTX 5070` 耗时低 `17.9%` 与 `9.5%`**，`Performance` 在 `4K Performance`（`5.482` vs `5.658 ms`）低 `3.1%`。
  - RX 9070 XT 同类第三方方案：**`OtterRR Full`（`9.355 ms`）较 `d4r`（`windows.11.30` 默认 `1.5×`，`11.855 ms`）耗时低 `21.1%`**、第 1 轮进程显存净增低 `156.4 MiB`；`v2.0 (Exp)` 较 `d4r 1.25×` 耗时低 `38.4%` 且运动一致性接近（`36.66` vs `36.78 dB`）；`WrongGPU v0.6.5`（OptiScaler 插件）`Fast / Accurate` 为 `13.733 / 15.057 ms`（第 1 轮进程显存净增 `1573.3–1575.3 MiB`）。
  - 合成解析场景 `16-spp` 目标参考（vs 官方 `FSR-RR 1.2.1 + FSR 4.1.2`）：在 24 组同轮配对中，`OtterRR` 相对 `16-spp` 参考的亮度 SNR 均高出 **`+1.23 ~ +4.85 dB`**；在 `4K Quality` 与 `4K Native AA` 下，`v2.0 (Exp)` 平均重建耗时为 `6.962 ms` 与 `14.202 ms`，较同轮 `FSR-RR + FSR 4`（`7.323` 与 `15.450 ms`）分别低 **`4.9%`** 与 **`8.1%`**。
- **DRS 动态分辨率显存稳定性（`4K Quality` · 60 帧稳态 + 64 帧含 16 次动态 reset 切分辨率）**：`Full`（`653.0 → 653.0 MB`）、`Ultra Performance`（`653.0 → 653.0 MB`）、`v2.0 (Exp)`（`654.0 → 654.0 MB`）测试器特征显存读数均维持 **`0 MB` 增量**，避免切分辨率导致显存翻倍，并在容量内保留 `1.5×` 内部历史与曝光防止画面瞬闪。

</details>

---

## 4. 常见问题与排查

1. **按 `Insert` 菜单里看不到 `OtterRR` 或光线重建没生效？**
   - 确认使用的是 **OptiScaler v0.10 nightly**，且 `OptiScaler.ini` 中已设置 `[Plugins] LoadAsiPlugins=true`；
   - **切勿将 `OtterRR.asi` 改名为 `*-loadlate.asi`**：延迟加载会错过游戏启动阶段的能力注册与设备初始化时机；
   - 在 OptiScaler 菜单 `Upscalers -> RR Upscaler` 中确认已选为 `auto` 或 `OpenRR`。
2. **日志提示找不到 `nvngx_dlssd.dll` 或版本校验未通过？**
   - 请确认游戏根目录或 `OtterRR/` 文件夹下放有正版 **`nvngx_dlssd.dll`**，且文件属性中的版本号为 **`310.9.1.0`** 或 **`310.9.16.0`**；若刚从 `v1.0.x` 升级，请确认已清空 `OtterRR/patches/` 与 `OtterRR/shaders/` 中的旧版本遗留文件后再覆盖解压。
3. **与其他 `.asi` 插件（如 [`dlssnr-amd.asi`](https://gitlab.com/mochizuki0323/DLSSNR-AMD)）能一起用吗？**
   - 可以。直接将各插件同放在 `OptiScaler/plugins/` 下即可（均不要加 `loadlate` 后缀）。在 D3D12 游戏中 OtterRR 会自动采用无冲突直通模式并维护各自独立的历史帧（注：原生 Vulkan 游戏暂不支持在 OtterRR 输出画面上叠加 `dlssnr-amd.asi`）。
4. **刚进游戏头几秒为什么画面还没有降噪？**
   - 正常现象：模型组装与着色器管线编译全部放在后台线程异步执行，确保启动游戏不卡死主线程；后台就绪前画面按常规缩放直通，编译完成后会自动无缝切入光线重建。

<details>
<summary>展开查看：三步内置日志排查</summary>

遇到帧率异常、画面异常或闪退时，直接打开游戏目录下的 **`OtterRR.log`**：
1. **看常规日志（首帧及每 600 帧自动记录）**：检查后端是否为 `D3D12 Direct` 或 `Vulkan (the game's device)`（排查是否意外退回 `Vulkan Bridge`），并核对零拷贝直通标记 `direct_guides=1 direct_output=1`（正常直通时 `ingest` 与 `pack` 耗时接近 `0 ms`）。
2. **开启 D3D12 深度诊断（新建空文件触发）**：在**游戏 `.exe` 同目录**新建一个空文件 **`OtterRR.dred`** 后重启游戏，日志将额外记录 `[d3d12 diag]` 资源状态与 D3D12 设备移除崩溃线索（排查完删除该空文件即可）。
3. **查看细分阶段 GPU 耗时（环境变量触发）**：启动前设置环境变量 **`ONR_RR_STAMPS=1`**（Windows Steam 启动项：`cmd /c "set ONR_RR_STAMPS=1 && %command%"`；Linux Steam 启动项：`ONR_RR_STAMPS=1 %command%`），日志每 600 帧将输出各计算阶段精确耗时（排查完请**移除**该环境变量，不要只设为 `0`）。

</details>

<details>
<summary>展开查看：协助基准测速与离线抓包（附 <code>otterrr-cap-check</code> 一键自检工具）</summary>

1. **基准档位要求**：协助跑基准测速或录制 `.onrcap` 抓包素材时，请统一切换到 **`Full`**（即 `Mode = standard` + `Preset = full`，点击 `Re-init Upscaler` 或重启游戏生效；若仅反馈某个档位的画面问题，保持出问题的档位即可）。
2. **开启抓包**：去掉 `OtterRR.ini` 末尾 `[Debug]` 段前的分号注释，设置 `CaptureEnabled = true`、`CaptureDir`（默认 `%LOCALAPPDATA%\OpenRR\captures\<游戏名>`；Linux Proton 可填 `Z:\home\<用户名>\openrr_captures`）与 `CaptureFrames`（默认 `36`），在游戏内按 `Ctrl+Shift+F9`（可通过 `CaptureHotkey` 或 `CaptureStartFrame` 修改）开始录制。
3. **录完一键自检**：
   - **Windows**：将 `OtterRR\tools\otterrr-cap-check.exe` 复制到抓包目录双击运行（无需安装 Python）；
   - **Linux / 跨平台**：执行 `python3 OtterRR/tools/otterrr-cap-check.py <抓包目录>`（零第三方依赖，装有 `numpy` 时自动加速）；
   - 自动生成 `CAPTURE_CHECK_SUMMARY_{CN,EN}.txt` 与 `CAPTURE_CHECK_DETAIL.json`，全部显示 `[合格 / OK]` 即可打包反馈。

</details>

---

## 5. 构建与开源许可

### 5.1 从源码编译与打包（WSL / Linux / GitHub Actions）

安装 `x86_64-w64-mingw32-g++`、`python3` 与 `glslangValidator` 后执行：

```bash
bash asi/build/build_asi.sh
```

编译打包目录生成于 `build/asi/stage/`（分离调试符号位于 `build/asi/OtterRR.debug`，自检单测位于 `build/asi/test_asi_units.exe`）。当双目标（`gfx1201` / `gfx1200`）离线 ACO 记录就绪或指定 `OPENRR_PACKAGE_ZIP=1` 时，自动校验目录结构并在 `dist/` 下生成 `OtterRR-v<version>.zip`（当前为 `OtterRR-v2.0.1.zip`，也可运行 `python asi/build/package_release.py`）。离线 ACO 构建说明见 [`asi/build/mesa/README.md`](asi/build/mesa/README.md)，GitHub Actions 流程见 [`.github/workflows/package.yml`](.github/workflows/package.yml)。

> **硬件验证与支持说明**：运行期实机闭环测试基于 AMD Radeon RX 9070 XT（`gfx1201`），`gfx1200` 离线 ACO 记录通过离线构建与静态门禁校验。已实测游戏包括《赛博朋克 2077》《传送门 RTX》《生化危机 9 (`re9.exe`)》《007 First Light》《影之刃零》《夺宝奇兵：古老之圈 (Vulkan)》等。

<details>
<summary>展开查看：早期历史版本验证与测试证据归档（<code>v0.1.x – v1.0.x</code>）</summary>

历代实机单元测试（`test_asi_units.exe`）、D3D12 直通 / 命令切分 / Vulkan 互操作验证及历史版本测速报告统一归档于 **[`docs/test-evidence/`](docs/test-evidence/README.md)**：
- **早期底层机制实机验证日志（RX 9070 XT）**：[`rx9070xt-d3d12-validation-2026-11-08.log`](docs/test-evidence/rx9070xt-d3d12-validation-2026-11-08.log)。
- **`v0.1.7plus` 速度、画质与显存综合测评报告**：[`v017plus-speed-quality-eval.md`](docs/test-evidence/v017plus-speed-quality-eval.md)（[English](docs/test-evidence/v017plus-speed-quality-eval.en.md)）。
- **`v0.1.7` Stage 10 审计与复测记录**：[`v017-stage10-audit.md`](docs/test-evidence/v017-stage10-audit.md)。

</details>

---

## 致谢

感谢 Bloodvenus、米卡欣、没义务回答任何问题、一位路过的OW玩家、DovahKiinXII、哎哟不错噢丶、[@sbliuyongxin](https://github.com/sbliuyongxin) 为 v2.0 版本作出的贡献，如有遗漏请及时与我联系。

---

## 许可证

### 免费、禁止倒卖与二次开发署名要求
本项目**永久免费分发**，仅限个人、学习与科研等非商业用途。**严禁任何人在闲鱼、淘宝、QQ 群、付费网盘、收费整合包中售卖本插件或其编译产物，或以“付费远程代安装 / 付费调试 / 付费优化包”名义向他人收费提供。如果您是付费买到的，请立即申请退款并举报卖家！**

基于本项目的**非商业二次修改、重打包与衍生作品必须遵守 [NOTICE](NOTICE)**：二改作者可以署上自己的名字，但必须完整保留原始作者（`TheAutomatic`）署名、所有上游开源项目作者的版权声明、官方仓库链接以及全部 `Required Notice:` 行，**严禁抹除署名或仅修改二进制信息/版本号冒充原创**。

### 许可范围与上游归属
- **[本项目 (TheAutomatic / OtterRR，原 OpenRR-ASI)](https://github.com/TheAutomatic/OtterRR)** — **[PolyForm Noncommercial License 1.0.0](LICENSE)**（见 [NOTICE](NOTICE)）：**深度重构与新增定制的 GPU 计算内核及底层算子调优、RDNA 4 离线 ACO 编译/加载管线、RDNA 4 原生 FP8 协作矩阵与 Wave64 / 后处理 / 显存压缩着色器、v2.0 高速推理架构与零原厂权重数据包（`.onrwdiff` / `.onrslim1` / `.onrv2c1`）**、D3D12 Direct / 命令切分 / 原生 Vulkan / Linux Mesa RADV 运行时硬化、面向 OptiScaler 的原生 `.asi` 插件与游戏内交互面板、抓包自检与构建打包工具链及全部编译发行产物（注：上游 OpenRR 自 `v0.1.8` 起包含 `TheAutomatic` 共同作者署名的插件、ACO 管线与生命周期相关工作，系源自本项目早期研发并经单向书面授权供上游集成，详见 [NOTICE](NOTICE) 第 7 条）。
- **[上游 OpenRR (OpenNeuralRendering/OpenRR，`v0.1.0–v0.1.7` MIT 基线)](https://github.com/OpenNeuralRendering/OpenRR)** — **MIT License**（© 2026 OpenNR，Matheus Ferreira）：原始光线重建网络 Clean-room 重实现、初代基础 FP16 着色器（含实验性 `shaders-gfx11` 基础布局）、`nvngx_dlssd.dll` 初始权重偏移表以及早期基础引擎、运行时与验证测试框架（完整上游 MIT 许可正文保留于 [THIRD_PARTY.md](THIRD_PARTY.md)；离线 ACO 构建脚本中的 `address32` 捕获思路改编自 Matheus Ferreira 的记录生成工具并获直接授权，仅用于离线构建，详见 [NOTICE](NOTICE) 第 4 条）。
- **其他上游与第三方组件**（`mochizuki0323/DLSSNR-AMD` ASI 外壳与 PAL 二进制解析器、OptiScaler Plugin SDK、MinHook、Vulkan-Headers、Mesa RADV/ACO、Noto Sans CJK SC 等）各自保留原有开源许可，详见 [NOTICE](NOTICE) 与 [THIRD_PARTY.md](THIRD_PARTY.md)。

> 本仓库与发布包（含 `.onrwdiff`、`.onrslim1` 与 `.onrv2c1` 纯自研零原厂权重数据包）**不包含**任何 NVIDIA 专有二进制文件（如 `nvngx_dlssd.dll`）、提取的原厂模型权重或 OptiScaler 二进制文件。用户需自行提供合法持有的正版 `nvngx_dlssd.dll`（`310.9.1.0` 或 `310.9.16.0`）。
