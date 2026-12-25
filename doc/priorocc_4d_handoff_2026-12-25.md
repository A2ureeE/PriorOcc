# PriorOcc4D-next 研究交接与下一步

2026 年 12 月 25 日 · 分支 `PriorOcc4D-next` · 最新代码提交 `a21c5ad`（本文档更新前已核对）

## 接手先看这三点

1. **主线与已验证突破。** 本轮在保持默认 [base](../projects/configs/priorocc/priorocc-4d-next.py) 不变的前提下，完整跑通了此前交接文档第四节的两项诊断，并推进了四条可选研究线（均已本地 `git commit` 存盘，**尚未推远端**）：
   - **效率大幅提升**：精确凸包 Tile 裁剪使地面查询加速 **2.70×–3.21×**（数值误差 `5.96e-08`）；双预算 `nucleus` 稀疏抬升使 3 帧 BEV 抬升加速 **2.57×（中位数）/ 2.66×（P95）**（`257.01 → 100.15 ms`）；稀疏 `_peaks` 与活跃类平流使 200×200 4D 预测模块加速 **4.20×**（`135.05 → 32.15 ms`）。
   - **3D 与 4D 精度显著提升（CPU 模拟）**：对数空间 Bregman 边缘守恒 + 冻结干网解耦地面残差消除了摩托车重训回退且几何零损失（路口 `+1.165 mIoU`，1.6m 横带 `19.49%`）；三频带质量守恒垂直基底 + 可见性阴影 + 高度矩在独立划分 `403000/404000` 上使 `unified` 达到 **`+2.72 ~ +3.26 mIoU / +2.03 ~ +2.09 Geo`**；GLRT 门控 `KinematicTransport` 在 `eval192` 上全面击败 `next_learned`（`mixed` 全 4 时刻、`crowded` `+5.63@1s`、`stopped 2s +4.80`、`occluded 1s +2.04`）。
   - **两项明确负结果 / 边界**：(i) 稀疏体素级 `Z-Field`（`b2a2198`）未通过负对照（`z_full` 相对 `base` 几何掉 `−2.05 ~ −2.88`，且与 `z_zero`/`z_swap` 几乎重合），**不建议并入默认 `unified`**；(ii) James-Stein 收缩二阶加速度仅在连续加减速/转弯有效，在含 `0.3` 格抖动的匀速场景放大二阶差分噪声，因此 `KinematicTransport` 默认保持常速度 + GLRT。
2. **当前本地状态。** 所有后台实验已跑完并暂停，未启动新实验。本地持久化环境 `/Users/azure.zhang/.cache/priorocc-venv`（`arch -arm64`，Python 3.13，`torch 2.8.0`），此前在 `a21c5ad` 代码基础上跑过完整测试套件：**355 passed, 0 failed**（`64.37s`，仅 1 条 `torch.cuda.amp.autocast` 弃用警告；Track B `Z-Field` 有 2 项独立单元测试通过）。
3. **证据边界不变。** **全部精度与耗时指标均来自受控 CPU 模拟与局部微基准，没有真实 nuScenes 全验证集成绩，也没有 4090 整网耗时和训练显存实测。** 归档 ep10 的真实成绩属于旧模型，模拟增量不能直接加到旧分数上。

快速导航　[提交与环境](#commits) · [版本选择](#variants) · [已验证结果与负例](#findings) · [下一步研究](#plan) · [单卡执行清单](#run) · [代码索引](#index)

<a id="commits"></a>

## 1. 本轮提交时间线与本地环境

| 提交 | 内容 | 关键验证 |
|---|---|---|
| `cf8ff12` | 上一轮交接基线（`00aab26` 之后） | 记录 320 项测试 |
| `69e089b` | 亚格容忍度曲线、摩托车回退机制定位、Bregman/一致性门控/解耦地面残差、零参数各向异性四列分解 | 327 passed；[详细研究](subcell_robustness_and_anisotropic_study.md) |
| `0352f6b` | Pillar 1：精确凸包 Tile 裁剪稀疏地面查询 + 尾不变 `nucleus` 深度压缩 | 地面查询 2.70×–3.21×（误差 `5.96e-08`）；`test_efficient_lifting.py` 11 passed |
| `8c8730f` | Pillar 3 v2：可见性阴影 + 连续高度矩 + 三频带质量守恒垂直基底（`visibility_height.py`） | 新划分 `403000/404000`：`unified` `+2.72 ~ +3.26 mIoU`；负对照全部崩溃 |
| `d816f9d` | Track A（Pillar 1 v2）：双预算 `nucleus` 稀疏抬升（Hit-Nucleus 5.5% 与 17ch Side-Support 解耦，历史帧跳过 `surface_sides`） | 3 帧 `257.01 → 100.15 ms`（2.57×，P95 2.66×），`yaw +0.65 Geo / +0.43 Moto` |
| `171ef39` | Track C（Pillar 2 v2/v3）：精确双线性持久性 + 2-DOF $\chi^2$ GLRT + 稀疏 `_peaks` + 活跃类 `_active_advection_fields` + JS 加速度边界消融 | `200×200` `135.05 → 32.15 ms`（4.20×）；`test_kinematic_4d.py`+`test_semantic_history.py` 24 passed |
| `b2a2198` | Track B（负结果归档）：稀疏体素级 `Z-Field`（`z_field.py`）在 `407000/408000` 的确认实验 | 明确未通过 `z_zero`/`z_swap`/`vis_flip` 对照；`test_z_field.py` 2 passed |
| `a21c5ad` | Pillar 4：向检测器/视图变换器/残差预测器接入全部可选开关并新增 3 个可选配置与集成测试 | 默认 `base` 未改动；`test_unified_next.py` 9 passed；全套 **355 passed, 0 failed** |

**本地运行命令前缀**（宿主机默认 shell 为 `x86_64`，必须指定 `arm64` 解释器）：

```bash
cd /Users/azure.zhang/Desktop/work/priorocc/PriorOcc
PYTHONPATH="$PWD" arch -arm64 /Users/azure.zhang/.cache/priorocc-venv/bin/python ...
```

注意：仓库 `.gitignore` 第 21 行包含 `*old*`，会默认忽略文件名含 `old` 的文件（如 `coherent_ground_holdout.csv`）；提交此类 CSV 需 `git add -f` 或改用 `eval`/`confirm` 命名。

<a id="variants"></a>

## 2. 哪些版本值得保留

| 版本或 `NEXT_VARIANT` | 配置文件 / 主要变化 | 接手建议 |
|---|---|---|
| `base`（默认，**未改动**） | [priorocc-4d-next.py](../projects/configs/priorocc/priorocc-4d-next.py) | 真实端到端首个基线对照 |
| `footprint-clipped` | [priorocc-4d-next-footprint-clipped.py](../projects/configs/priorocc/priorocc-4d-next-footprint-clipped.py) | 四行地面细化旧候选 |
| `footprint-bregman` | [priorocc-4d-next-footprint-bregman.py](../projects/configs/priorocc/priorocc-4d-next-footprint-bregman.py)（零新增参数，双重边缘守恒） | 地面细化推荐候选之一，支持 `3d-rows-{sharp,flat,flip}` |
| `footprint-coherent` | [priorocc-4d-next-footprint-coherent.py](../projects/configs/priorocc/priorocc-4d-next-footprint-coherent.py)（`tau=0.005, single_view_shrink=0.85`） | 强噪声/冲突视角保底候选，反向误伤压至 `sharp` 以下 |
| `footprint-nucleus` | [priorocc-4d-next-footprint-nucleus.py](../projects/configs/priorocc/priorocc-4d-next-footprint-nucleus.py)（双预算 `nucleus`） | 纯效率+几何收益候选（3 帧 2.57×，P95 2.66×） |
| `kinematic` | [priorocc-4d-next-kinematic.py](../projects/configs/priorocc/priorocc-4d-next-kinematic.py)（`kinematic_transport=True, full_res_advect=True`） | 单独验证 4D 运动学与全分辨率平流 |
| `unified` | [priorocc-4d-next-unified.py](../projects/configs/priorocc/priorocc-4d-next-unified.py)（`nucleus` + `bregman` + `vertical_basis` + `kinematic` + `full_res_advect`） | 组合全套已验证正增益（**不含**负结果 `Z-Field`）；真机需先消融各单项再定夺 |

<a id="findings"></a>

## 3. 已验证结果与负例

### 3.1 诊断与地面创新（`69e089b` · 详见 [subcell_robustness_and_anisotropic_study.md](subcell_robustness_and_anisotropic_study.md)）

- **亚格位置误差容忍度**（新划分 `391000/392000`，3 种子，[subrow_tolerance.csv](../experiment_reports/subrow_tolerance.csv)）：混合格成对一致性 **≥ 86%** 为安全区（保留 68%–95% 路口 mIoU 与 60%–91% 横带收益）；**60%–73%** 为零交叉区（系统偏移 `shift_100` 一致性 `68.7%`，路口 `−0.101 [−0.218, −0.003]`）；**≤ 60%** 为失效区（`perm_100` 路口 `−0.503 [−0.630, −0.374]`，劣于 `flat −0.302`）。
- **摩托车重训回退机制**（`389000/390000` 与 `391000/392000`，[motorcycle_regression.csv](../experiment_reports/motorcycle_regression.csv)、[motorcycle_mechanism.csv](../experiment_reports/motorcycle_mechanism.csv)）：冻结干网（`frozen_transfer` / `last_layer_refit`）完全消除回退；全量重训在 7/8 组显著下降（`−0.196 ~ −0.508`）。原因：`clipped` 降低道路/人行道 3×3 Laplacian 能量（`−8.4% / −4.2%`），使共享干网 `layers[0]` 地面通道 L2 权重占比在 **6/6 种子**上膨胀 **+24%–25%**（repeat `0.248 → 0.308`；fresh `0.261 → 0.327`）。
- **Bregman + 一致性门控 + 解耦 576 参数地面残差**（新划分 `393000/394000`，严格冻结 `sharp` 干网，[coherent_ground_holdout.csv](../experiment_reports/coherent_ground_holdout.csv)）：全部 **7/7 布局**几何 IoU `+0.000`、摩托车/行人无回退。`bregman_decoupled` 路口 `mIoU +1.165 [+1.030, +1.296]`（相对 `clipped +0.241 [+0.142, +0.348]`）、1.6m 横带 `19.49%`（较 `clipped +4.927 [+3.197, +6.735]`）、0.8m 极窄带 `8.72%`（较 `clipped 5.36%` `+63%`）。`coherent_decoupled` 将反向误伤压至 **`0.57%`**（低于 `sharp 0.69%`，较 `clipped 1.00%` 降低 **43%**）。
- **零参数各向异性亚格分解**（`395000/396000`，[anisotropic_subcell.csv](../experiment_reports/anisotropic_subcell.csv)）：地面读四行、直立 VRU `(6, 7)` 读四列。`yaw` 相对 baseline：摩托车 `+0.294 [+0.135, +0.463]`、行人召回 `+1.184 [+0.174, +2.236]`、漏检 `92.7 → 91.0`；左右翻转（`aniso_flip`）使行人暴跌 `−2.230`（`clean −2.555`）；粗输入学生下界伤行人（`clean −1.084 / yaw −0.732`）。

### 3.2 效率突破（Pillar 1 / Track A · 单线程 CPU 微基准，未计主干网）

| 模块 | 对照基线 | 本轮方案 | 中位数耗时变化 | P95 变化 / 备注 |
|---|---|---|---:|---|
| 地面查询（含分类头，[efficient_ground_timing.csv](../experiment_reports/efficient_ground_timing.csv)） | 稠密 `sharp` / `rows` / `clipped` / `bregman` / `coherent` | 精确凸包 Tile 裁剪 + 视锥稀疏压缩（[ground_lift.py](../projects/mmdet3d_plugin/models/model_utils/ground_lift.py)） | `sharp 25.79 → 9.55 ms` (**2.70×**)<br>`rows 32.35 → 10.59 ms` (**3.06×**)<br>`clipped 27.42 → 9.54 ms` (**2.87×**)<br>`bregman 28.64 → 10.60 ms` (**2.70×**)<br>`coherent 38.57 → 12.81 ms` (**3.01×**) | 前向数值误差 `5.96e-08`（1 FP32 ULP），9 种模式梯度精确一致 |
| 3 帧 BEV 抬升（[nucleus_footprint_timing.csv](../experiment_reports/nucleus_footprint_timing.csv)） | `conditional` (`257.01 ms`)<br>`directional` (`222.29 ms`)<br>`trim` (`194.30 ms`) | 双预算 `nucleus`（Hit-Nucleus 5.5% 与 17ch Side-Support 解耦，历史帧跳过 `surface_sides`） | 3 帧 **`100.15 ms`**<br>主帧 `91.68 → 52.39 ms` (**1.75×**)<br>历史帧 `85.93 → 23.74 ms` (**3.62×**)<br>历史帧2 `79.22 → 23.72 ms` (**3.34×**) | 3 帧 P95 `309.03 → 116.19 ms` (**2.66×**)<br>相对 `directional` **2.22×**、相对 `trim` **1.94×** |
| 200×200 4D 匹配+平流（[semantic_tracks.py](../projects/mmdet3d_plugin/models/model_utils/semantic_tracks.py)） | 初版 `kin_fullres` (`135.05 ms`)<br>`next_coarse` 旧 (`92.18 ms`) | 精确稀疏 `_peaks` (**3.48×**：`11.48 → 3.29 ms`) + 活跃类 `_active_advection_fields` | `kin_fullres` **`32.15 ms` (4.20×)**<br>`next_coarse` 匹配 **`77.77 → 15.77 ms` (4.93×)**（含粗平流 `21.37 ms`） | 注意：[kinematic_4d_timing.csv](../experiment_reports/kinematic_4d_timing.csv) 记录的是优化前的 `92.18 / 105.12 ms`；优化后为即时 200×200 基准 |
| 关键帧 `nucleus` + 垂直基底（[vertical_basis_timing.csv](../experiment_reports/vertical_basis_timing.csv)） | `conditional` (`130.54 ms`, P95 `227.08`) | `nucleus_band2` / `nucleus_tri3`（仅关键帧运行） | `band2 125.93 ms` (P95 `177.58`)<br>`tri3 146.80 ms` (P95 `224.84`) | 历史帧仍走无 `side` 的 `nucleus` (`23.7 ms`)，整窗仍远快于旧 `conditional` |

**双预算 `nucleus` 精度**（`397000/398000`，[nucleus_footprint_eval.csv](../experiment_reports/nucleus_footprint_eval.csv)）：`bend` `33.154 → 33.124`（`Geo +0.32, Moto +0.24`；`nucleus_05 33.151`）；`junction` `31.020 → 30.978`（`Geo +0.33, Moto +0.27`）；`transverse` `33.088 → 33.067`（`Geo +0.32, Moto +0.23`）；`yaw` **`29.845 → 29.931`（`+0.086 mIoU, Geo +0.65, Moto +0.43`）**。

### 3.3 4D 预测突破（Pillar 2 / Track C · `eval192` 未见测试划分）

[kinematic_4d_results.csv](../experiment_reports/kinematic_4d_results.csv)（`move_thresh=2.8, move_slope=2.5, persist_penalty=1.2`，60 步训练，`kin_learned` 对比 `next_learned`，括号内为差值）：

| 场景 | 0.5s | 1.0s | 1.5s | 2.0s | 说明 |
|---|---:|---:|---:|---:|---|
| `mixed` | **61.05 (+0.83)** | **40.26 (+2.16)** | **19.95 (+1.32)** | **9.36 (+0.44)** | 全部 4 时刻胜出 |
| `crowded` | **61.15 (+5.56)** | **40.25 (+5.63)** | **19.75 (+2.82)** | **8.61 (+0.97)** | 三帧中点消歧 + 全分辨率平流收益最大 |
| `slow` | 55.13 (−1.17) | 45.96 (−3.24) | 34.32 (−2.33) | **26.25 (+0.55)** | 与 `stopped` 的 0.3 格抖动重叠区权衡 |
| `stopped` | 99.35 (−0.61) | 95.02 (−2.55) | **92.09 (+1.81)** | **89.57 (+4.80)** | 长时程静止漂移显著压低（`base96 2s: +5.42`） |
| `brake` | **60.68 (+0.38)** | **39.75 (+1.27)** | 20.06 (−0.59) | 10.55 (−2.06) | 前 1s 改善，2s 较弱 |
| `occluded` | 60.51 (−0.05) | **40.22 (+2.04)** | **19.41 (+1.13)** | **9.47 (+0.32)** | 缺中间帧优雅回退 |
| `reverse` | 53.41 (−0.96) | 21.34 (−1.73) | 8.09 (−3.22) | 4.32 (−3.02) | 不可观测掉头下全分辨率清空旧位加重惩罚 |

**边界消融 — James-Stein 收缩二阶加速度**（[kinematic_js_results.csv](../experiment_reports/kinematic_js_results.csv)，`eval192`）：在**可观测连续加减速/转弯**上稳定提升（`decel_cont`: `kin_v2 45.79/19.62/8.65/4.19 → kin_js 46.73/19.96/8.88/4.35`；`curve_cont`: `40.23/14.37/5.16/2.20 → 40.71/14.53/5.30/2.24`，较 `next_init` 0.5s `+2.35`）；但在含 `0.3` 格抖动的匀速场景（`mixed`/`crowded`/`slow`）二阶差分噪声（$\mathrm{Var}(\hat{a})\approx 8.64$）使 1s 掉 `2.1–3.0` 点。因此默认保持 `kin_v2` 常速度 + GLRT。

### 3.4 3D 精度突破（Pillar 3 v2）与 `Z-Field` 负结果（Track B）

**正面确认 — 可见性阴影 + 高度矩 + 三频带质量守恒垂直基底**（`403000/404000`，3 种子，[vertical_basis_confirm.csv](../experiment_reports/vertical_basis_confirm.csv)，相对等参数 `base_wide`）：

| 布局 | `tri_band_vh` ΔmIoU | `unified` (`tri_band_vh+bregman`) ΔmIoU | `unified` ΔGeo | 关键分项 / 配对指标 | `tri_band_swap → tri_band_vh` | `unified_zero → unified` |
|---|---:|---:|---:|---|---:|---:|
| `bend` | +1.666 [+1.330, +2.000] | **+2.971 [+2.594, +3.335]** | **+2.087 [+1.540, +2.639]** | `road +11.62`, `wall +12.51`, `occ_road 10.86 → 25.81%` | +0.342 [+0.201, +0.483] | +7.120 [+6.540, +7.719] |
| `junction` | +1.608 [+1.258, +1.950] | **+3.263 [+2.875, +3.639]** | **+2.025 [+1.466, +2.582]** | `road +14.80`, `walk +5.74`, `wall +12.55` | +0.288 [+0.144, +0.430] | +7.006 [+6.459, +7.590] |
| `transverse` | +1.710 [+1.377, +2.050] | **+2.934 [+2.572, +3.290]** | **+2.093 [+1.542, +2.647]** | `both_correct 5.5 → 13.9%`, `spill 1.25 → 0.81%` | +0.344 [+0.204, +0.481] | +7.089 [+6.516, +7.678] |
| `reverse` | +1.626 [+1.285, +1.967] | **+2.721 [+2.355, +3.093]** | **+2.041 [+1.491, +2.601]** | `both_correct 1.7 → 6.1%`, `spill 0.22 → 0.21%` | +0.311 [+0.171, +0.453] | +7.097 [+6.546, +7.670] |
| `yaw` | **+1.457 [+1.021, +1.872]** | 未生成 `bregman`（见下注） | `tri_band_vh` +1.852 | `wall +12.90`, `road +2.03` | +0.260（+0.260 mIoU） | — |

- **`tri_band_vh` 优于 2 频带 `band2_vh`**：全部 5 种布局稳定胜出（`+0.338 ~ +0.439 mIoU`、`+0.319 ~ +0.328 Geo`）。
- **需诚实说明的权衡与缺陷**：(1) [probe_vertical_basis_3d.py](../tools/eval/probe_vertical_basis_3d.py) 在 `case == 'yaw'` 时未计算 `bregman` 输入，因此 `yaw` 应以 `tri_band_vh` 为准；(2) `unified` 在共享 2D 干网下存在轻微 `car`（`−1.06 ~ −1.16`）、`truck`（`−0.69 ~ −0.72`）及 `junction moto`（`−0.897 [−1.764, −0.007]`）回退；后续若需彻底消除，建议测试“冻结 `tri_band_vh` 干网 + 576 参数解耦 Bregman 残差”。

**明确负结果 — 稀疏体素级 `Z-Field`（`b2a2198` · `407000/408000`，[z_field_3d_confirm.csv](../experiment_reports/z_field_3d_confirm.csv)）**：

| 指标（相对冻结 2D `base`） | `bend` | `junction` | `yaw` | `transverse` | `reverse` |
|---|---:|---:|---:|---:|---:|
| `z_full` ΔmIoU | −0.149 [−0.459, +0.163] | −0.150 [−0.462, +0.160] | +0.135 [−0.165, +0.437] | −0.136 [−0.447, +0.177] | −0.163 [−0.471, +0.152] |
| `z_full` ΔGeo | **−2.839 [−3.567, −2.111]** | **−2.877 [−3.605, −2.155]** | **−2.047 [−2.726, −1.400]** | **−2.772 [−3.498, −2.045]** | **−2.845 [−3.572, −2.115]** |
| `z_zero → z_full` ΔmIoU | +0.060 | +0.060 | +0.050 | +0.065 | +0.052 |
| `z_swap → z_full` ΔmIoU | +0.056 | +0.054 | +0.044 | +0.060 | +0.049 |
| `vis_flip → z_full` ΔmIoU | +0.007 | +0.007 | +0.006 | +0.008 | +0.008 |
| `z_full → z_bregman` ΔmIoU | **+1.961** (`Geo +0.000`) | **+2.342** (`Geo +0.000`) | — | **+1.889** (`Geo +0.000`) | **+1.752** (`Geo +0.000`) |

- **原因**：`volume_targets` 中绝大多数体素处于遮挡内部或自由空间，单点稀疏 `(v_hit, v_front, v_shadow, v_sem)` 命中率极低，`ZFieldResidualHead`（`3,058` 参数）主要过拟合了 `z_norm` / `base_logits` 全局偏置（`z_full ≈ z_zero ≈ z_swap`），导致 `wall −2.5`、`ped −1.1`、`Geo −2.8`。**200×200×16 单线程 CPU 耗时**：`sparse_voxel_vis = 19.72 ms`，`z_head = 446.38 ms`，合计 `466.10 ms`。
- **关键启示**：对比 Pillar 3 v2（2D 柱内汇聚 + 3×3 邻域平滑）的 `+1.6 ~ +1.7 mIoU / +2.1 Geo`，以及 `z_full → z_bregman` 零副作用 `+1.75 ~ +2.34 mIoU`，**可见性与高度信息在 2D BEV 柱级聚合 + 解耦残差中远比体素级稀疏精修有效**。

<a id="plan"></a>

## 4. 暂停后的下一步研究建议

### 继续在本地 CPU 做时（优先级从高到低）

1. **消除 `unified` 中 `tri_band_vh` 的轻微 `car`/`truck`/`moto` 回退**：验证“冻结 `base` 干网 + **仅对垂直/可见性残差解耦**”或“冻结 `tri_band_vh` 干网 + 576 参数 Bregman 地面残差”，补齐 `yaw` 上的 `bregman` 输入，确认能否在保持 `+2.9 ~ +3.3 mIoU` 和 `+2.1 Geo` 的同时将 `car`/`truck`/`moto`/`ped` 全部拉回零损失或正增益。
2. **修复 `reverse`/`brake` 2s 全分辨率清空过猛**：在 `advect_classes` 中测试随 horizon / 置信度衰减的 `vacate_logit(t_k)`，验证能否在不伤 `mixed`/`crowded`/`stopped` 的前提下追平 `next_learned` 在 `reverse`/`brake` 2s 的表现。
3. **补充 `vertical_basis` + `kinematic` 的完整 CCF-A 汇总文档**：等上述两项确认后，再统一撰写论文级总结文档（用户明确要求本轮先不要提前写终稿报告）。

### 有 AutoDL / 4090 后优先验证（真实验证清单）

1. **先查真实二维位置质量**（决定是否开 `bregman`/`coherent`）：运行 `audit_teacher_support.py` 与 `audit_ground_detail.py`，对照第 3.1 节的 `86% / 60%–73% / ≤ 60%` 阈值。
2. **按单项逐步消融，不直接跳全套**：
   - `base`（基准 + `3d-independent` / `3d-reverse` 干预）
   - `footprint-nucleus`（核验真实 GPU 端到端 FPS 与显存收益）
   - `footprint-bregman` / `footprint-coherent`（配合 `3d-rows-{sharp,flat,flip}` 干预）
   - `kinematic`（评估 `eval 0` 全 4 时刻 + `stream 300` 吞吐）
   - `unified`（若上述各单项均有效且无显存/速度瓶颈）
3. **合并标准保持不变**：真实 nuScenes 全验证集 17 类 mIoU 场景配对区间稳定为正、关键交通类别无稳定退化、4D 指标与端到端延迟/显存满足单卡 4090 预算。

<a id="run"></a>

## 5. 最小执行清单

### 本地核对

```bash
cd /Users/azure.zhang/Desktop/work/priorocc/PriorOcc
git status -sb
git log -6 --oneline
PYTHONPATH="$PWD" arch -arm64 /Users/azure.zhang/.cache/priorocc-venv/bin/python -m pytest -q tests
```

（在 `a21c5ad` 基础上已记录 **355 passed, 0 failed, 1 warning**。）

### Linux 单卡 4090 验证入口（供有数据时运行，本次未运行）

```bash
conda activate flash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python tools/prepare_nuscenes_next.py --stage verify
python tools/eval/audit_ground_detail.py /tmp/ground_pixels.csv --test 64

# 逐项替换 NEXT_VARIANT: base | footprint-nucleus | footprint-bregman | footprint-coherent | kinematic | unified
export NEXT_VARIANT=footprint-nucleus
export WORK_DIR="work_dirs/priorocc_4d_next-$NEXT_VARIANT"
bash tools/run_4d_next.sh train
bash tools/run_4d_next.sh 3d 0
bash tools/run_4d_next.sh eval 0
bash tools/run_4d_next.sh stream 300
```

对 `footprint-bregman`、`footprint-coherent` 和 `unified`，还可对同一检查点额外运行 `for mode in 3d-rows-sharp 3d-rows-flat 3d-rows-flip; do bash tools/run_4d_next.sh "$mode" 0; done`。

<a id="index"></a>

## 6. 代码与实验报告索引

| 方向 | 核心代码 | 评估脚本 / 单元测试 | 明细 CSV |
|---|---|---|---|
| 地面容忍度与回退机制 | [ground_lift.py](../projects/mmdet3d_plugin/models/model_utils/ground_lift.py)、[ground_rows.py](../projects/mmdet3d_plugin/models/model_utils/ground_rows.py) | [probe_subrow_tolerance.py](../tools/eval/probe_subrow_tolerance.py)、[probe_motorcycle_regression.py](../tools/eval/probe_motorcycle_regression.py)、[probe_coherent_ground.py](../tools/eval/probe_coherent_ground.py)、[probe_anisotropic_subcell.py](../tools/eval/probe_anisotropic_subcell.py)、[test_coherent_ground.py](../tests/test_coherent_ground.py) | `subrow_tolerance*.csv`、`motorcycle_*.csv`、`coherent_ground_*.csv`、`anisotropic_subcell.csv` |
| 3D 稀疏效率（Pillar 1 / Track A） | [ground_lift.py](../projects/mmdet3d_plugin/models/model_utils/ground_lift.py)（精确 Tile 裁剪）、[semantic_footprint.py](../projects/mmdet3d_plugin/models/model_utils/semantic_footprint.py)（双预算 `nucleus`） | [bench_semantic_footprint.py](../tools/eval/bench_semantic_footprint.py)、[probe_nucleus_footprint.py](../tools/eval/probe_nucleus_footprint.py)、[test_efficient_lifting.py](../tests/test_efficient_lifting.py) | `efficient_ground_*.csv`、`nucleus_footprint_*.csv` |
| 4D 运动学（Pillar 2 / Track C） | [semantic_history.py](../projects/mmdet3d_plugin/models/model_utils/semantic_history.py)、[semantic_tracks.py](../projects/mmdet3d_plugin/models/model_utils/semantic_tracks.py) | [probe_kinematic_4d.py](../tools/eval/probe_kinematic_4d.py)、[probe_kinematic_js.py](../tools/eval/probe_kinematic_js.py)、[test_kinematic_4d.py](../tests/test_kinematic_4d.py) | `kinematic_4d_*.csv`、`kinematic_js_results.csv` |
| 3D 垂直基底（Pillar 3 v2） | [visibility_height.py](../projects/mmdet3d_plugin/models/model_utils/visibility_height.py) | [probe_visibility_height_3d.py](../tools/eval/probe_visibility_height_3d.py)、[probe_vertical_basis_3d.py](../tools/eval/probe_vertical_basis_3d.py)、[bench_vertical_basis.py](../tools/eval/bench_vertical_basis.py)、[test_visibility_height.py](../tests/test_visibility_height.py) | `visibility_height_ablation.csv`、`vertical_basis_*.csv` |
| 稀疏 `Z-Field`（Track B 负结果） | [z_field.py](../projects/mmdet3d_plugin/models/model_utils/z_field.py) | [probe_z_field_3d.py](../tools/eval/probe_z_field_3d.py)、[test_z_field.py](../tests/test_z_field.py) | `z_field_3d_confirm.csv` |
| 可选整网集成（Pillar 4） | [priorocc_4d_next.py](../projects/mmdet3d_plugin/models/detectors/priorocc_4d_next.py)、[priorocc_4d_lite.py](../projects/mmdet3d_plugin/models/detectors/priorocc_4d_lite.py)、[view_transformer.py](../projects/mmdet3d_plugin/models/necks/view_transformer.py)、[ego_residual.py](../projects/mmdet3d_plugin/models/model_utils/ego_residual.py)、[run_4d_next.sh](../tools/run_4d_next.sh) | [test_unified_next.py](../tests/test_unified_next.py) | — |
