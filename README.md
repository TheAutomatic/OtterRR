<div align="center">
  <img src="assets/branding/otterrr-logo.png" alt="OtterRR" width="128" />
  <h1>OtterRR</h1>
  <p>AMD Radeon 光线重建插件</p>
  <p>
    <a href="https://github.com/TheAutomatic/OtterRR/releases"><img src="https://img.shields.io/github/v/release/TheAutomatic/OtterRR?include_prereleases&label=Release&color=007ec6" alt="Release" /></a>
    <a href="https://github.com/TheAutomatic/OtterRR/releases"><img src="https://img.shields.io/github/downloads/TheAutomatic/OtterRR/total?label=Downloads&color=4c1" alt="Downloads" /></a>
    <a href="https://github.com/TheAutomatic/OtterRR/graphs/contributors"><img src="https://img.shields.io/github/contributors/TheAutomatic/OtterRR?label=Contributors&color=007ec6" alt="Contributors" /></a>
    <img src="https://img.shields.io/badge/Platform-Windows%20x64%20%7C%20Linux-555555" alt="Platform: Windows x64 | Linux" />
    <img src="https://img.shields.io/badge/GPU-AMD%20RDNA%204%20%2F%203.5%20%2F%203-ED1C24" alt="GPU: AMD RDNA 4 / 3.5 / 3" />
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-PolyForm%20Noncommercial-007ec6" alt="License: PolyForm Noncommercial" /></a>
  </p>
  <p><strong>简体中文</strong> · <a href="README.en.md">English</a></p>
</div>

> [!IMPORTANT]
> **源码公开 · 完全免费 · 严禁倒卖与抹除署名**
> - **非商业免费授权**：本仓库（**OtterRR**，原 `OpenRR-ASI`）由 `TheAutomatic` 编写/修改的代码、工具及编译发行产物基于 **[PolyForm Noncommercial License 1.0.0](LICENSE)** 授权，仅限个人非商业使用；**严禁有偿售卖、收费整合包/网盘/群分发或付费代安装**（如付费购买请立即申请退款并举报卖家！）。
> - **二改须保留署名**：二次修改与衍生分发须严格遵守 **[NOTICE](NOTICE)**——允许署二改作者名，但必须完整保留原始作者（`TheAutomatic`）与全部上游/授权项目作者（[OpenNeuralRendering/OpenRR](https://github.com/OpenNeuralRendering/OpenRR)、[mochizuki0323/DLSSNR-AMD](https://gitlab.com/mochizuki0323/DLSSNR-AMD)、[countervolts/d4r](https://github.com/countervolts/d4r) 等）署名、官方仓库链接及 `Required Notice:` 声明，严禁移除署名或篡改二进制信息/版本号冒充原创。详见[许可证](#许可证)。

本项目衍生自 [Matheus Ferreira (`@MatheusFerreiraS`)](https://github.com/MatheusFerreiraS) 的 **[OpenRR](https://github.com/OpenNeuralRendering/OpenRR)**，在其基础光线重建网络实现之上，深度重构并新增定制了大量 GPU 计算内核，完成了底层算子调优、RDNA 4 离线 ACO 与原生 FP8 Wave64 硬件加速管线，并封装为面向 **[OptiScaler](https://github.com/optiscaler/OptiScaler)** 的原生 `.asi` 插件（配套 **[RedOtter](https://github.com/TheAutomatic/dlss-5-amd-project)** 生态开箱即用）。

**`v2.2.0`** 为 RDNA 4 全面引入新一代 **Wave64 计算架构与低显存流水线**（借鉴了 **[d4r](https://github.com/countervolts/d4r) `v0.2.1`** 的 Wave64 等设计思路，并已获项目作者单独授权），在保持无权重裁剪原版精度的同时显著降低帧耗时与显存占用；同时引入按架构自动匹配的预设路由——RDNA 4 默认启用原版精度的 **`Full`** 档并提供更快的 **`Quality`** 档与更高精度的 **`Fidelity`** 档，RDNA 3 / 3.5 则继续完整保留全 7 档预设。

**快速导航**：[1. 核心亮点](#1-核心亮点) · **[2. ⚡ 安装与升级](#2--安装与升级)** · [3. 预设档位与性能画质测试](#3-预设档位与性能画质测试) · [4. 常见问题与排查](#4-常见问题与排查) · [5. 从源码构建](#5-从源码构建) · [许可证](#许可证)

---

## 1. 核心亮点

- **⚡ RDNA 4 新一代 Wave64 加速管线**<br>
  离线预编译 ACO 管线 + 原生 FP8 Wave64 协作矩阵 + 紧凑显存池与透明层优化。RX 9070 XT 在《赛博朋克 2077》4K 性能档下默认 `Full` 稳态耗时仅 **4.87 ms**（较上代 `v2.1.2 Full` 下降约 **14.9%**），《红色沙漠》4K 平衡档仅 **6.39 ms**，显存特征占用压低至 **~654 MiB（4K 质量）/ ~447 MiB（4K 性能）**。

- **🎯 分架构预设：画质还原与高帧兼顾**<br>
  默认 `Preset = auto` 按显卡架构自动选档：**RDNA 4** 聚焦零权重裁剪的 **`Full`（默认）**、轻量加速的 **`Quality`** 以及 Wave64 W8A16 高精度 **`Fidelity`**（位于“更多预设”中）；**RDNA 3 / 3.5** 默认启用 **`Quality`** 并完整保留 7 档预设。

- **🧩 原生 OptiScaler 插件 · 双平台通用**<br>
  适配 OptiScaler Nightly，标准 `.asi` 插件即装即用。游戏内面板实时看耗时、免重启秒切档位，`OtterRR.ini` 0.5 秒自动热重载，内置英中日韩四语（并支持自定义语言）；同一份压缩包通用支持 **Windows x64** 与 **Linux / SteamOS**（实测 Mesa RADV 26.2.8 及 26.3.0 可用）。

- **🛡️ 零原厂权重携带 · 安全自动停用**<br>
  发行包不携带任何闭源原厂权重。启动时自动读取本地正版 `nvngx_dlssd.dll`（支持 `310.9.1.0` / `310.9.16.0`），文件异常时自动安全停用。

---

## 2. ⚡ 安装与升级

### 2.1 运行环境要求

- **支持显卡**：
  - **AMD Radeon RX 9000 系列（RDNA 4）**：主力完整支持，启用全新 Wave64 原生 FP8 硬件加速与离线 ACO 管线，支持 `Full`（默认）、`Quality` 与 `Fidelity` 档位。
  - **AMD Radeon RX 7000 系列 / 780M / 800M 等（RDNA 3 / 3.5）**：运行时自动切换至独立的 `shaders-gfx11/`（FP16 WMMA）管线路径，默认启用 `Quality`，完整支持全部 7 个预设档位（含 4-Dec HeadFA、L1 Slim 与 `v2.1`）。
- **支持操作系统**（同一份通用压缩包）：
  - **Windows x64**：需近期 AMD Adrenalin 驱动（支持 Vulkan 1.3 与 D3D12 直通 / 原生 Vulkan）。
  - **Linux / SteamOS（Wine / Proton）**：系统安装 **Mesa RADV >= 26.2.8**（实测 **26.2.8** 及 **26.3.0** 可用）即可直接运行，无需替换系统驱动或配置启动包装脚本。
- **前置框架**：官方 **[OptiScaler](https://github.com/optiscaler/OptiScaler) Nightly（v0.10+）**。
- **原版 `nvngx_dlssd.dll` 文件**：支持 **`310.9.1.0`** 与 **`310.9.16.0`**（许多支持光线重建的游戏目录中已自带；本仓库与发布包不提供该文件，需由游戏自带或用户自行放入）。

### 2.2 方式一：使用 RedOtter 图形化启动器一键安装（推荐）

推荐使用 **[RedOtter (`dlss-5-amd-project`)](https://github.com/TheAutomatic/dlss-5-amd-project)** 图形化启动器（提供 Windows 与 Linux / SteamOS 版本）一键完成插件部署、在线更新、文件校验以及与其他插件的协同配置。

### 2.3 方式二：手动解压安装（Windows & Linux 通用包）

1. 确保游戏目录（游戏 `.exe` 所在目录）已部署好官方 **OptiScaler Nightly（v0.10+）**（目录内有 `dxgi.dll` 等代理 DLL 与 `OptiScaler.ini`）。
2. 将 `OtterRR-v2.2.0.zip` 直接解压到游戏根目录，确认文件结构如下：

```text
<游戏根目录>（即游戏 .exe 与 OptiScaler.ini 所在目录）
├── dxgi.dll                        # 官方 OptiScaler Nightly (v0.10+)（或 winmm.dll 等代理 DLL）
├── OptiScaler.ini                  # 必须开启 [Plugins] LoadAsiPlugins=true
├── nvngx_dlssd.dll                 # 游戏自带或用户自备（支持 310.9.1.0 / 310.9.16.0；也可放在 OtterRR/ 下）
├── OtterRR.ini                     # OtterRR 配置文件（默认 Preset = auto；外部编辑约 0.5 秒自动热重载）
├── OptiScaler/
│   └── plugins/
│       └── OtterRR.asi             # OtterRR 核心 ASI 插件（切勿改名为 *-loadlate.asi）
└── OtterRR/
    ├── patches/                    # 零原厂权重数据包（共 7 个，供 RDNA 3 / 3.5 多档预设使用）
    ├── shaders/                    # RDNA 4 着色器（共 162 个 *.spv，含新一代 Wave64 管线）
    ├── shaders-gfx11/              # RDNA 3 / 3.5 着色器（共 130 个 *.spv）
    ├── aco/                        # Windows RDNA 4 离线预编译 ACO 管线（gfx1201 / gfx1200；Linux 自动忽略）
    ├── lang/                       # 内置英中日韩四语文件（支持放入 <name>.txt 新增自定义语言）与中日韩字体（fonts/）
    └── tools/                      # 离线抓包一键自检工具（otterrr-cap-check.exe / .py）
```

3. 打开 `OptiScaler.ini`，开启 ASI 插件加载（OptiScaler 默认关闭）：

```ini
[Plugins]
LoadAsiPlugins=true
```

4. **Linux / SteamOS（Wine / Proton）补充要点**：
   - 解压时请保持 **`OptiScaler/plugins/OtterRR.asi`** 目录大小写不变（`O` 与 `S` 大写），确保在区分大小写的 Linux 文件系统上与 OptiScaler 目录正确合并；
   - Steam 启动项设置为：`WINEDLLOVERRIDES="dxgi=n,b" %command%`。

<details>
<summary>展开查看：从旧版升级注意事项</summary>

- **从 `v2.1.x` 或 `v2.2.0-preview*` 升级**：`v2.2.0` 替换了 RDNA 4 着色器集合与离线 ACO 记录。解压覆盖前，请**先清空旧的 `OtterRR/shaders/`、`OtterRR/shaders-gfx11/` 与 `OtterRR/aco/` 文件夹**再解压 `v2.2.0`，避免旧着色器混留；原有的 `OtterRR.ini` 可直接保留（RDNA 4 上旧配置里的 `Preset = balanced` 等档位会自动安全映射到新架构的 `Full`）。
- **从 `v1.0.x` / `v2.0.x` 升级**：同样请先清空 `OtterRR/patches/`、`OtterRR/shaders/`、`OtterRR/shaders-gfx11/` 与 `OtterRR/aco/` 后再覆盖解压。
- **从 `v0.1.x`（`openrr-amd.asi`）升级**：请**务必删除**旧版 `OptiScaler/plugins/openrr-amd.asi`、`openrr-amd/` 文件夹及早期遗留的 `openrr-ngx-host.dll`（并清理 `OptiScaler.ini` 中手动填写的 `[Libraries] NvngxPath`），防止新旧插件重复加载；旧 `openrr-amd.ini` 会自动兼容读取并在首次保存时迁移。

</details>

---

## 3. 预设档位与性能画质测试

### 3.1 游戏内预设菜单与 INI 配置说明

进游戏后按 `Insert` 打开 OptiScaler 菜单 → **`PLUGINS -> OtterRR`**，在**预设下拉框**中选择即自动生效（无需重启游戏）。也可直接编辑 [OtterRR.ini](asi/OtterRR.ini) 的 `[OtterRR]` 节（约 0.5 秒自动热重载，默认 `Mode = standard`、`Preset = auto`）：

| 菜单档位 | INI 配置 | 适用架构与定位说明 |
|---|---|---|
| **自动** | `Preset = auto` | 默认项：RDNA 4 自动解析为 **`Full`**，RDNA 3 / 3.5 自动解析为 **`Quality`** |
| **完整** (`Full`) | `Preset = full` | **RDNA 4 默认档**：Wave64 原厂权重全精度基线，速度与画质最均衡；也作为 RDNA 3 无裁剪加速基线 |
| **质量** (`Quality`) | `Preset = quality` | **RDNA 4 轻度提速档 / RDNA 3 默认档**：RDNA 4 上在原厂权重基础上进一步提速且画质贴近 `Full` |
| **高保真** (`Fidelity`) | `Mode = fidelity` | **高精度参考档**：RDNA 4 位于 `More Presets`（标为 `不推荐`，因耗费显著额外帧时间与显存换取小幅精度提升）；RDNA 3 位于默认列表 |
| **平衡 / 性能 / 超性能 / v2.1** | `Preset = balanced` / `performance` / `ultra_performance` / `v2.1` | **当前仅 RDNA 3 / 3.5 可用**（RDNA 4 选择旧档位会自动回落至 `Full`；面向 RDNA 4 Wave64 的新一代高速档位将在后续版本推出） |

### 3.2 NGX 离线回放画质与性能测试（RX 9070 XT 稳态实测）

以下数据基于统一 NGX 离线回放测试流程测得（所有平台运行完全相同的真实游戏录制输入序列，`64` 帧预热 + `128` 帧稳态计时取中位数 `P50`；AMD 端为 **RX 9070 XT · D3D12 ACO**，`nvngx_dlssd.dll 310.9.1.0`）。分别以 **纯 FP32 理论参考** 与 **RTX 50 系原厂输出** 作为画质对照基准：

#### 表 1：相对纯 FP32 理论参考（衡量对模型理想精度的还原度；OtterRR 均测自 RX 9070 XT）

| 测试场景 | 方案 / 显卡 | 稳态耗时 (P50) | PSNR-01 ↑ | PSNR-Reinhard ↑ | HDR-FLIP ↓ | CVVDP (JOD) ↑ |
|---|---|---:|---:|---:|---:|---:|
| **《红色沙漠》**<br>4K 平衡 (`2272×1280 → 4K`) | **OtterRR v2.2.0 Quality** | **6.10 ms** | 45.06 dB | 48.96 dB | 0.0580 | 9.800 |
| | **OtterRR v2.2.0 Full（默认）** | **6.39 ms** | **45.85 dB** | **49.83 dB** | **0.0519** | **9.827** |
| | **OtterRR v2.2.0 Fidelity** | 10.18 ms | 47.09 dB | 50.99 dB | 0.0466 | 9.865 |
| | OtterRR v2.1.2 Full（上代对比） | 7.28 ms | 45.58 dB | 49.47 dB | 0.0556 | 9.821 |
| | RTX 5070（原厂） | 7.69 ms | 45.42 dB | 49.31 dB | 0.0549 | 9.819 |
| | RTX 5070 Ti（原厂）* | 5.14–5.48 ms | 45.42 dB | 49.31 dB | 0.0549 | 9.819 |
| | RTX 40 系（画质参考） | — | 45.41 dB | 49.32 dB | 0.0548 | 9.822 |
| **《赛博朋克 2077》**<br>4K 性能 (`1920×1080 → 4K`) | **OtterRR v2.2.0 Quality** | **4.66 ms** | 40.37 dB | 46.00 dB | 0.0463 | 9.767 |
| | **OtterRR v2.2.0 Full（默认）** | **4.87 ms** | 41.06 dB | 46.75 dB | 0.0432 | **9.807** |
| | **OtterRR v2.2.0 Fidelity** | 7.67 ms | **42.24 dB** | **47.95 dB** | **0.0391** | **9.831** |
| | OtterRR v2.1.2 Full（上代对比） | 5.72 ms | 41.56 dB | 47.18 dB | 0.0451 | 9.813 |
| | RTX 5070（原厂） | 6.20 ms | 41.15 dB | 46.85 dB | 0.0414 | 9.801 |
| | RTX 5070 Ti（原厂）* | 4.19–4.45 ms | 41.15 dB | 46.85 dB | 0.0414 | 9.801 |
| | RTX 40 系（画质参考） | — | 41.40 dB | 47.12 dB | 0.0413 | 9.815 |

#### 表 2：相对 RTX 50 系原厂输出（衡量与 NVIDIA 50 系实际出图的一致性；OtterRR 均测自 RX 9070 XT）

| 测试场景 | 方案 / 显卡 | 稳态耗时 (P50) | PSNR-01 ↑ | PSNR-Reinhard ↑ | HDR-FLIP ↓ | CVVDP (JOD) ↑ |
|---|---|---:|---:|---:|---:|---:|
| **《红色沙漠》**<br>4K 平衡 (`2272×1280 → 4K`) | **OtterRR v2.2.0 Quality** | **6.10 ms** | 45.13 dB | 48.99 dB | 0.0579 | 9.804 |
| | **OtterRR v2.2.0 Full（默认）** | **6.39 ms** | 46.06 dB | 49.94 dB | 0.0517 | 9.841 |
| | **OtterRR v2.2.0 Fidelity** | 10.18 ms | **46.96 dB** | **50.84 dB** | **0.0478** | **9.863** |
| | OtterRR v2.1.2 Full（上代对比） | 7.28 ms | 45.42 dB | 49.30 dB | 0.0561 | 9.814 |
| | RTX 40 系（画质参考） | — | 47.43 dB | 51.45 dB | 0.0459 | 9.867 |
| **《赛博朋克 2077》**<br>4K 性能 (`1920×1080 → 4K`) | **OtterRR v2.2.0 Quality** | **4.66 ms** | 42.76 dB | 48.30 dB | 0.0373 | 9.810 |
| | **OtterRR v2.2.0 Full（默认）** | **4.87 ms** | 43.85 dB | 49.42 dB | 0.0333 | **9.871** |
| | **OtterRR v2.2.0 Fidelity** | 7.67 ms | **44.92 dB** | **50.58 dB** | **0.0289** | **9.881** |
| | OtterRR v2.1.2 Full（上代对比） | 5.72 ms | 42.96 dB | 48.53 dB | 0.0375 | 9.853 |
| | RTX 40 系（画质参考） | — | 44.77 dB | 50.34 dB | 0.0288 | 9.870 |

> **指标与测试说明**：
> - **怎么看这几项指标**：`PSNR-01`（裁剪至 `[0, 1]`）与 `PSNR-Reinhard`（压缩高光后计算，更贴近 HDR 观感）均为像素误差指标，**越高越接近参考图**；`HDR-FLIP` 是 NVIDIA 开源的 HDR 视觉差异度量，**越低越接近**；`CVVDP (JOD)` 是剑桥大学的人眼感知质量评分（满分 `10.0` 代表肉眼无差别，通常 `9.7+` 已高度接近），**越高越好**。
> - **跨卡参照说明**：*`RTX 5070 Ti` 帧时间为**两台独立测试主机**的实测区间，用于说明不同平台、频率与系统环境下的性能测试本身存在一定波动；本次测试亦相较本机最佳测试状态存在约 2% 的性能差距。表 2 中同场景原厂参考耗时为 RTX 5070 `7.69 / 6.20 ms`、RTX 5070 Ti `5.14–5.48 / 4.19–4.45 ms`；`RTX 40 系`仅作为系列级画质输出参照，不列具体单机帧时间。

<details>
<summary>展开查看：RX 9070 XT 显存占用、DRS 动态分辨率与权重一致性说明</summary>

- **特征显存占用（RX 9070 XT，`v2.2.0` 紧凑显存池实测）**：
  - `Full` / `Quality`：4K 质量档约 **653.5 MiB**，4K 性能档约 **446.5 MiB**（含透明层历史缓冲约额外 +1.2 MiB）；
  - `Fidelity`（Wave64 W8A16 + RGBA16F 历史）：4K 质量档约 **792.1 MiB**，4K 性能档约 **585.0 MiB**。
- **对比官方 NGX（4K 与 DRS 场景优势明显）**：固定分辨率单次场景下显存差距感知未必明显，但在 4K 及启用动态分辨率（DRS）切换的游戏中，NVIDIA 官方 NGX（`310.9.1.0`）内部池通常常驻约 **1.32–1.85 GiB**（DXGI 进程稳态 `1.68–2.14 GiB`，DRS 峰值可达 `2.45 GiB`，实测记录见 [`v017plus-speed-quality-eval.md` §2.3](docs/test-evidence/v017plus-speed-quality-eval.md)）；OtterRR 依托按张量生命周期复用的紧凑显存池，在 `v2.2.0` 中较早期版本进一步压缩了显存占用，并在 DRS 切分辨率与透明层路径切换时自动回收旧缓冲、避免显存翻倍，对 12 GB / 16 GB 显卡开启 4K 光追更加友好。
- **DLL 权重一致性**：经逐段核验，OtterRR 提取使用的全部 Preset F 权重、标量与噪声表在 `nvngx_dlssd.dll 310.9.1.0` 与 `310.9.16.0` 间 100% 逐字节一致。

</details>

---

## 4. 常见问题与排查

1. **按 `Insert` 菜单里看不到 `OtterRR` 或光线重建没生效？**
   - 确认使用的是 **OptiScaler Nightly（v0.10+）**，且 `OptiScaler.ini` 中已设置 `[Plugins] LoadAsiPlugins=true`；
   - **切勿将 `OtterRR.asi` 改名为 `*-loadlate.asi`**：延迟加载会错过游戏启动阶段的能力注册与设备初始化时机；
   - 在 OptiScaler 菜单 `Upscalers -> RR Upscaler` 中确认已选为 `auto` 或 **`OtterRR`**。
2. **日志提示找不到 `nvngx_dlssd.dll` 或版本校验未通过？**
   - 请确认游戏根目录或 `OtterRR/` 文件夹下放有正版 **`nvngx_dlssd.dll`**，且文件属性中的版本号为 **`310.9.1.0`** 或 **`310.9.16.0`**；若刚从旧版升级，请确认已清空 `OtterRR/shaders/` 与 `OtterRR/aco/` 中的旧版本遗留文件后再覆盖解压。
3. **与其他 `.asi` 插件（如 [`dlssnr-amd.asi`](https://gitlab.com/mochizuki0323/DLSSNR-AMD)）能一起用吗？**
   - 可以。直接将各插件同放在 `OptiScaler/plugins/` 下即可（均不要加 `loadlate` 后缀）。在 D3D12 游戏中 OtterRR 会自动采用无冲突直通模式并维护各自独立的历史帧（注：原生 Vulkan 游戏暂不支持在 OtterRR 输出画面上叠加 `dlssnr-amd.asi`）。
4. **刚进游戏头几秒为什么画面还没有降噪？**
   - 正常现象：模型组装与着色器管线编译全部放在后台线程异步执行，确保启动游戏不卡死主线程；后台就绪前画面按常规缩放直通，编译完成后会自动无缝切入光线重建。

<details>
<summary>展开查看：三步内置日志排查</summary>

遇到帧率异常、画面异常或闪退时，直接打开游戏目录下的 **`OtterRR.log`**：
1. **看常规日志（首帧及每 600 帧自动记录）**：检查后端是否为 `D3D12 Direct` 或 `Vulkan (the game's device)`（排查是否意外退回 `Vulkan Bridge`），并核对零拷贝直通标记 `direct_guides=1 direct_output=1`（RDNA 4 还会记录 `w64=1 flow=1 post_turns=1`，正常直通时 `ingest` 与 `pack` 耗时接近 0 ms）。
2. **开启 D3D12 深度诊断（新建空文件触发）**：在**游戏 `.exe` 同目录**新建一个空文件 **`OtterRR.dred`** 后重启游戏，日志将额外记录 `[d3d12 diag]` 资源状态与 D3D12 设备移除崩溃线索（排查完删除该空文件即可）。
3. **查看细分阶段 GPU 耗时（环境变量触发）**：启动前设置环境变量 **`ONR_RR_STAMPS=1`**（Windows Steam 启动项：`cmd /c "set ONR_RR_STAMPS=1 && %command%"`；Linux Steam 启动项：`ONR_RR_STAMPS=1 %command%`），日志每 600 帧将输出各计算阶段精确耗时（排查完请**移除**该环境变量，不要只设为 `0`）。

</details>

<details>
<summary>展开查看：协助基准测速与离线抓包</summary>

1. **基准档位要求**：协助跑基准测速或采集素材时，请统一切换到 **`Full`**（在菜单下拉框直接选 `Full`，或在 `OtterRR.ini` 设 `Mode = standard` + `Preset = full` 自动热重载生效；若仅反馈某个档位的画面问题，保持出问题的档位即可）。
2. **开启抓包**：去掉 `OtterRR.ini` 末尾 `[Debug]` 段前的分号注释，确认 `CaptureEnabled = true`（D3D12 游戏默认推荐使用 `CaptureFormat = raw_ngx`，体积仅为旧格式约 1/4 且支持跨实现复现；原生 Vulkan 游戏请设为 `CaptureFormat = onrcap`），按需修改 `CaptureDir`（模板示例为 `D:\openrr-captures`；填 `auto` 或留空则存入 `%LOCALAPPDATA%\OpenRR\captures\<游戏名>`，Linux Proton 可填 `Z:\home\<用户名>\openrr_captures`）与 `CaptureFrames`（报问题推荐 `16`，基准/训练采集可设更大，上限 `60`），在游戏内按 **`F9`**（可通过 `CaptureHotkey` 修改）开始录制。
3. **`.onrcap` 格式一键自检**（仅用于 `CaptureFormat = onrcap`）：
   - **Windows**：将 `OtterRR\tools\otterrr-cap-check.exe` 复制到抓包目录双击运行（无需安装 Python）；
   - **Linux / 跨平台**：执行 `python3 OtterRR/tools/otterrr-cap-check.py <抓包目录>`（零第三方依赖，装有 `numpy` 时自动加速）；
   - 自动生成 `CAPTURE_CHECK_SUMMARY_{CN,EN}.txt` 与 `CAPTURE_CHECK_DETAIL.json`，全部显示 `[合格 / OK]` 即可打包反馈。

</details>

---

## 5. 从源码构建

### 5.1 从源码编译与打包（WSL / Linux / GitHub Actions）

安装 `x86_64-w64-mingw32-g++`、`python3` 与 `glslangValidator` 后执行：

```bash
bash asi/build/build_asi.sh
```

编译打包目录生成于 `build/asi/stage/`（分离调试符号位于 `build/asi/OtterRR.debug`，自检单测位于 `build/asi/test_asi_units.exe`）。当双目标（`gfx1201` / `gfx1200`）离线 ACO 记录就绪或指定 `OPENRR_PACKAGE_ZIP=1` 时，自动校验目录结构并在 `dist/` 下生成 `OtterRR-v<version>.zip`（当前为 `OtterRR-v2.2.0.zip`，也可运行 `python asi/build/package_release.py`）。离线 ACO 构建说明见 [`asi/build/mesa/README.md`](asi/build/mesa/README.md)，GitHub Actions 流程见 [`.github/workflows/package.yml`](.github/workflows/package.yml)。

> **硬件验证与支持说明**：运行期实机闭环测试基于 AMD Radeon RX 9070 XT（RDNA 4，`gfx1201`），RDNA 3（`gfx1103`，AMD Radeon 780M）已完成 D3D12 及 Vulkan 抽查实机验证（无回退、`direct_guides=1 direct_output=1 sampler=1`），`gfx1200` 离线 ACO 记录通过离线构建与静态门禁校验。已实测游戏包括《赛博朋克 2077》《红色沙漠》《传送门 RTX》《生化危机 9 (`re9.exe`)》《007 First Light》《影之刃零》《夺宝奇兵：古老之圈 (Vulkan)》等。

<details>
<summary>展开查看：早期历史版本验证与测试证据归档（<code>v0.1.x – v1.0.x</code>）</summary>

历代实机单元测试（`test_asi_units.exe`）、D3D12 直通 / 命令切分 / Vulkan 互操作验证及历史版本测速报告统一归档于 **[`docs/test-evidence/`](docs/test-evidence/README.md)**：
- **早期底层机制实机验证日志（RX 9070 XT）**：[`rx9070xt-d3d12-validation-2026-11-08.log`](docs/test-evidence/rx9070xt-d3d12-validation-2026-11-08.log)。
- **`v0.1.7plus` 速度、画质与显存综合测评报告**：[`v017plus-speed-quality-eval.md`](docs/test-evidence/v017plus-speed-quality-eval.md)（[English](docs/test-evidence/v017plus-speed-quality-eval.en.md)）。
- **`v0.1.7` Stage 10 审计与复测记录**：[`v017-stage10-audit.md`](docs/test-evidence/v017-stage10-audit.md)。

</details>

---

## 贡献者与致谢

### 代码贡献者

<a href="https://github.com/TheAutomatic/OtterRR/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=TheAutomatic/OtterRR&max=12&columns=12" height="36" alt="Contributors" />
</a>

### 社区致谢

- 感谢 [mochizuki0323](https://gitlab.com/mochizuki0323)、[@lmxxf](https://github.com/lmxxf) 对本项目基础建设的贡献。
- 感谢 Bloodvenus、[@mikaxin](https://github.com/mikaxin)、没义务回答任何问题、一位路过的OW玩家、DovahKiinXII、哎哟不错噢丶、[@sbliuyongxin](https://github.com/sbliuyongxin) 为 v2.0 系列作出的贡献，如有遗漏请及时与我联系。
- 感谢 **[d4r](https://github.com/countervolts/d4r)** 项目及相关作者提供 `v0.2.1` Wave64 等设计思路启发与单独授权。

---

## 许可证

### 免费、禁止倒卖与二次开发署名要求
本项目**永久免费分发**，仅限个人、学习与科研等非商业用途。**严禁任何人在闲鱼、淘宝、QQ 群、付费网盘、收费整合包中售卖本插件或其编译产物，或以“付费远程代安装 / 付费调试 / 付费优化包”名义向他人收费提供。如果您是付费买到的，请立即申请退款并举报卖家！**

基于本项目的**非商业二次修改、重打包与衍生作品必须遵守 [NOTICE](NOTICE)**：二改作者可以署上自己的名字，但必须完整保留原始作者（`TheAutomatic`）署名、所有上游及授权项目的版权声明、官方仓库链接以及全部 `Required Notice:` 行，**严禁抹除署名或仅修改二进制信息/版本号冒充原创**。

本项目**不欢迎且不授权** Anthropic, PBC 及其关联方、员工、爬虫（含 ClaudeBot）与模型/服务使用、抓取或训练，详见 [NOTICE](NOTICE)。

### 许可范围与上游归属
- **[本项目 (TheAutomatic / OtterRR，原 OpenRR-ASI)](https://github.com/TheAutomatic/OtterRR)** — **[PolyForm Noncommercial License 1.0.0](LICENSE)**（见 [NOTICE](NOTICE)）：**深度重构与新增定制的 GPU 计算内核及底层算子调优、RDNA 4 离线 ACO 编译/加载管线、RDNA 4 原生 FP8 协作矩阵与 Wave64 / 后处理 / 显存压缩着色器、零原厂权重数据包（`.onrwdiff` / `.onrslim1` / `.onrv2c1`）**、D3D12 Direct / 命令切分 / 原生 Vulkan / Linux Mesa RADV 运行时硬化、面向 OptiScaler 的原生 `.asi` 插件与游戏内交互面板、抓包自检与构建打包工具链及全部编译发行产物（注：上游 OpenRR 自 `v0.1.8` 起包含 `TheAutomatic` 共同作者署名的插件、ACO 管线与生命周期相关工作，系源自本项目早期研发并经单向书面授权供上游集成，详见 [NOTICE](NOTICE) 第 8 条）。
- **[上游 OpenRR (OpenNeuralRendering/OpenRR)](https://github.com/OpenNeuralRendering/OpenRR)** — **MIT License**（© 2026 Matheus Ferreira de Souza / OpenNR；OpenNR 已通过上游专项授权文件 **[MIT-PERMISSION.md](https://github.com/OpenNeuralRendering/OpenRR/blob/main/MIT-PERMISSION.md)** 将其自有代码跨版本授予本项目按 MIT 许可使用）：原始光线重建网络 Clean-room 重实现、初代基础 FP16 着色器（含实验性 `shaders-gfx11` 基础布局）、`nvngx_dlssd.dll` 初始权重偏移表以及早期基础引擎、运行时与验证测试框架（完整上游 MIT 许可及授权正文保留于 [THIRD_PARTY.md](THIRD_PARTY.md)；离线 ACO 构建脚本中的 `address32` 捕获思路改编自 Matheus Ferreira 的记录生成工具并获直接授权，仅用于离线构建，详见 [NOTICE](NOTICE) 第 5 条）。
- **[d4r (countervolts/d4r)](https://github.com/countervolts/d4r)** — RDNA 4 Wave64 部分计算内核与架构设计改编自 `d4r` (`v0.2.1`)，已获项目作者单独授权并随本项目发布（详见 [NOTICE](NOTICE) 第 4 条与 [THIRD_PARTY.md](THIRD_PARTY.md)）；同时本项目亦通过 [MIT-PERMISSION.md](MIT-PERMISSION.md) 向 `d4r` 项目授予 MIT 互惠许可。
- **其他上游与第三方组件**（`mochizuki0323/DLSSNR-AMD` ASI 外壳与 PAL 二进制解析器、OptiScaler Plugin SDK、MinHook、Vulkan-Headers、Mesa RADV/ACO、Noto Sans CJK SC 等）各自保留原有开源许可，详见 [NOTICE](NOTICE) 与 [THIRD_PARTY.md](THIRD_PARTY.md)。

> 本仓库与发布包（含 `.onrwdiff`、`.onrslim1` 与 `.onrv2c1` 纯自研零原厂权重数据包）**不包含**任何 NVIDIA 专有二进制文件（如 `nvngx_dlssd.dll`）、提取的原厂模型权重或 OptiScaler 二进制文件。用户需自行提供合法持有的正版 `nvngx_dlssd.dll`（`310.9.1.0` 或 `310.9.16.0`）。
