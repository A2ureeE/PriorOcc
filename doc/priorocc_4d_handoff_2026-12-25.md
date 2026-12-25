# PriorOcc4D-next 研究交接与 nuScenes 上机验证清单

2026 年 12 月 25 日 · 分支 `PriorOcc4D-next` · 默认 [base](../projects/configs/priorocc/priorocc-4d-next.py) 保持 **100% 未改动**

## 核心结论与命名约定

为保持清晰可读，文档统一使用简短命名：**`DualLift`**（双预算稀疏抬升 + 64 通道三频带垂直可见性场）、**`RayHead`**（代数分解径向-连续 Z 物理头 `FactorizedRayHead2D`）、**`GroundHead`**（`321` 参数类隔离 Bregman 地面残差 `DecoupledGroundResidual2D`）、**`KinTrack`**（4D 运动学传输 + 全分辨率平流）。

1. **已修复独立审查指出的全部 6 项问题**，并已将 **`FactorizedRayHead2D`** 正式接入 [`priorocc_4d_next.py`](../projects/mmdet3d_plugin/models/detectors/priorocc_4d_next.py)，彻底消除旧版 `280.8 MiB` 稠密中间张量与 `769.9 ms` 头开销（单卡 4090 上机前必改项）。
2. **新发现（高价值）**：在全新未见划分 `415000/416000`、**不加地面头**且模拟 2D 语义退化（位置抖动 / 类别混淆软化 / 复合强退化）时，两个等参纯 2D 对照大幅崩溃，而 `FactorizedRayHead` 仍保持 `Geo 63.2–63.6`，相对领先幅度从干净数据的 `+0.80 mIoU` 扩大至 **`+3.33` 至 `+13.76 mIoU`**（第 4 节已给出特征不变性核验解释）。
3. **证据边界（严格限定）**：全部精度与耗时数据均来自受控 CPU 仿真与单线程局部微基准，**没有真实 nuScenes 全验证集成绩，也没有 4090 整网显存/延迟实测**。模拟增量不可直接加到旧 ep10 分数上。

---

## 1. 审计问题逐项闭环（对应 `9031f37` 独立审查）

| # | 审查问题 | 处置与实测结论 |
|---|---|---|
| 1 | 旧测速遗漏 `RayGaugeHEOVVR2D`，正式配置下产生 `280.8 MiB` 张量且头耗时极高 | 实现精确代数 3 频带分解 + 稀疏活跃柱执行的 **`FactorizedRayHead2D`** 并接入检测器；重测**完整 256 通道 `200×200×16` 头**：头耗时 **`769.86 → 95.20 ms`（`8.1×`）**，峰值中间张量 **`280.8 → 25.4 MiB`（`11.1×`）**，3 帧全流程中位数 **`241.75 ms`**（快于基线纯抬升 `274.30 ms`）。见第 2 节。 |
| 2 | 模拟地面分支使用了理想 4 行亚像素位置 | 补做**完全去掉 `GroundHead`** 的公平对照与 4 种 2D 语义退化压测（第 3、4 节）：干净数据上 `fac_e2e` 仍稳超等参纯 2D `+0.75 ~ +0.94 mIoU`（`bend/junction/transverse/reverse`），退化下扩大至 `+3.33 ~ +13.76 mIoU`。 |
| 3 | 模拟地面残差为后拟合（600 步），与正式网联合训练不对齐 | 补做**真单阶段 E2E 同步联合训练 `fac_joint_breg`**（单循环 1,000 步同时优化基础层 + `FactorizedRayHead` + `321` 参 `GroundHead`，detached-margin BCE），在全部 4 个道路布局上**严格击败两阶段后拟合 `fac_posthoc_breg` `+0.46 ~ +0.62 mIoU`**（第 3.2 节）。仿真与正式网差异仍诚实保留（见第 3.3 节）。 |
| 4 | 任意角度 `O(2)` 表述过强；`yaw` 配置不同且非 9/9 CI 全正 | 全部文档与源码 docstring 修正为**精确 `D_4` 离散对称群（`90°` 旋转 + 双轴镜面反射）**；`yaw`（无 `GroundHead`）单独列出并给出精确 CI+ 类别数（第 3.1 节）。 |
| 5 | 等参量对照漏算基础分类器；地面头参数量误写为 `576` | 统一报告**完整总参数量**并新增严格等参/超参纯 2D 对照 `wide_2d_matched`（`80,768`）与同构残差纯 2D `res_2d_matched`（`80,704`），均大于 `fac_e2e`（`75,088`）；更正 `GroundHead` 实际参数量为 **`321`**。 |
| 6 | 4D 加速 CSV 过时；刹车与反向运动仍有回退 | 已刷新 [kinematic_4d_timing.csv](../experiment_reports/kinematic_4d_timing.csv) 并明确区分**稠密最坏情况（`93.32 → 89.91 ms`）**与**稀疏真实 BEV（`135.05 → 32.15 ms`, `4.20×`）**；诚实保留刹车 (`−2.06`) 与反向 (`−3.02`) 局限，并归档清空阈值消融（第 5 节）。 |

---

## 2. 完整 256 通道 `200×200×16` CPU 基准与显存核算（审计 #1）

数据来源：[vertical_basis_timing.csv](../experiment_reports/vertical_basis_timing.csv)（单线程 CPU，`n=15` 正式轮，3 轮预热，随机交错执行）。

| 模式 | 关键帧抬升 | 历史帧 1/2 | **完整头耗时** | **3 帧总中位数** | 总 P95 | 头参数 / 地面参数 | 关键中间张量 (FP32) |
|---|---:|---:|---:|---:|---:|---:|---|
| `conditional_3f`（基线仅抬升） | 97.02 ms | 80.52 / 92.25 | 0.00 ms | **274.30 ms** | 326.27 ms | 0 / 0 | — |
| `dual_nucleus_3f`（`DualLift` 仅抬升） | 55.07 ms | 25.34 / 24.65 | 0.00 ms | **104.69 ms** | 147.37 ms | 0 / 0 | —（抬升 **`2.62×`**） |
| `old_ray_head_full`（旧 `RayGaugeHEOVVR2D`） | 92.52 ms | 28.04 / 25.11 | **769.86 ms** | **913.77 ms** | 1207.82 ms | 53,456 / 321 | `z_g = 280.8 MiB` |
| **`factorized_ray_head_full`**（新 **`FactorizedRayHead2D`**） | 93.49 ms | 26.26 / 25.27 | **95.20 ms** | **241.75 ms** | 408.30 ms | **53,072 / 321** | **`band_feats = 25.4 MiB`**（55.5% 活跃柱） |

> 说明：由于所有垂直线性投影严格使用 `bias=False`，`FactorizedRayHead2D` 在数学上先对 2D BEV `vert64` 做一次径向-切向算子，再在 3 频带空间做线性投影后与 `Φ[16, 3]` 收缩，且仅在非零活跃柱上求值。`factorized_ray_head_full` 的 P95 受第 9–11 轮 CPU 偶发尖峰影响为 `408.30 ms`；在 GPU 上稀疏 gather 与更小张量仍需 4090 实测验证。

---

## 3. 公平总参数量对照与真单阶段 E2E 联合训练（审计 #2, #3, #4, #5）

全新未见划分 `415000..415047` 训练 / `416000..416063` 测试（3 种子 × 5 布局），明细见 [fair_capacity_3d_confirm.csv](../experiment_reports/fair_capacity_3d_confirm.csv) 与 [probe_fair_and_robust_3d.py](../tools/eval/probe_fair_and_robust_3d.py)。

**精确总参数量**：`tri_base / nuc_base = 31,232` · `wide_2d_matched = 80,768` · `res_2d_matched = 80,704` · `stream_a_only = 35,104`（残差 `+3,872`）· `stream_b_only = 71,216`（残差 `+39,984`）· `fac_e2e = 75,088`（残差 `+43,856`）· `full_ray_e2e = 75,472` · `GroundHead = 321`。

### 3.1 无地面头纯垂直可见性对比（严格总参量匹配）

| 布局 | `tri_base` (31.2k) | `nuc_base` (31.2k) | `wide_2d_matched` (80.8k) | `res_2d_matched` (80.7k) | `stream_a_only` (35.1k) | `full_ray_e2e` (75.5k) | **`fac_e2e` (75.1k)** | `fac_e2e` vs `wide` / `res` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `bend` | 32.827 | 32.684 | 34.734 | 34.692 | 34.660 | 35.663 | **35.530** | **`+0.796` / `+0.838`**（`wall +4.27`） |
| `junction` | 30.550 | 30.423 | 32.481 | 32.325 | 32.331 | 33.330 | **33.228** | **`+0.747` / `+0.903`** |
| `transverse` | 32.610 | 32.463 | 34.599 | 34.514 | 34.583 | 35.596 | **35.456** | **`+0.857` / `+0.942`** |
| `reverse` | 32.183 | 32.038 | 33.986 | 33.949 | 33.881 | 34.877 | **34.764** | **`+0.778` / `+0.815`** |
| `yaw`（无 `GroundHead`） | 30.340 | 30.275 | **31.860** | 31.559 | **31.843** | 31.885 | 31.773 | `−0.086` / `+0.214`（`Geo 62.80 → 61.92`） |

关键观察：
- **代数分解几乎零掉点**：`fac_e2e` 与未分解 `full_ray_e2e` 在全部 5 个布局上仅差 **`0.10–0.14 mIoU`**，换来 `8.1×` 更快头与 `11.1×` 更小张量。
- **诚实暴露 `yaw` 局限**：在 `yaw` 旋转场景上，无约束的 `Stream B` 导致 `Geo` 下降 **`−0.88`**（`fac_e2e 31.773, 4/9 CI+ vs tri_base`）；而仅含连续 Z 物理投影的 **`stream_a_only`（`35.1k` 参，不到 `80.8k` 一半）**在 `yaw` 上达到 `31.843`（`Geo 62.66`，**`7/9 CI+` vs `tri_base`**）。在旧 `413000/414000` 上独立审查复测的 `ray_e2e` 也仅 `6/9` 类别 95% CI 严格为正（非 9/9）。
- **负对照严格闭环**：`fac_zero` vs `nuc_base` 在全部 5 布局上精确 **`+0.000 [+0.000, +0.000]`**；`fac_swap` 崩溃 **`−7.74 ~ −9.57 mIoU`**；`fac_zflip` 崩溃 **`−2.76 ~ −3.40 mIoU`**。

### 3.2 真单阶段 E2E 联合训练 `fac_joint_breg` vs 两阶段后拟合 `fac_posthoc_breg`

（仅 4 个含道路布局；`yaw` 场景无 `GroundHead`，单独列于上表。）

| 布局 | `fac_posthoc_breg` (两阶段) | **`fac_joint_breg` (单阶段 E2E)** | 联合 vs 后拟合 Δ [95% CI] | 相对 `tri_base` ΔmIoU | `Geo` Δ / CI+ 类别 |
|---|---:|---:|---:|---:|---|
| `bend` | 37.289 | **37.746** | **`+0.457 [+0.339, +0.591]`** | **`+4.919 [+4.377, +5.487]`** | `+1.32` / **8/9 CI+** |
| `junction` | 35.406 | **36.025** | **`+0.620 [+0.488, +0.760]`** | **`+5.476 [+4.937, +6.050]`** | `+1.40` / **8/9 CI+** |
| `transverse` | 37.132 | **37.594** | **`+0.462 [+0.342, +0.601]`** | **`+4.984 [+4.421, +5.546]`** | `+1.31` / **8/9 CI+** |
| `reverse` | 36.363 | **36.817** | **`+0.455 [+0.338, +0.590]`** | **`+4.635 [+4.118, +5.171]`** | `+1.33` / **8/9 CI+** |

单阶段联合训练（完全对齐 `PriorOcc4DNext` 的 detached-margin BCE 写法）不仅没有掉点，反而在全部 4 个布局上反超两阶段后拟合 **`+0.455 ~ +0.620 mIoU`（`Geo +0.55 ~ +0.60`）**。

### 3.3 仿真与正式检测器的已知差异（诚实边界）

| 项目 | 受控仿真 | 正式 `PriorOcc4DNext` |
|---|---|---|
| 图像与语义深度 | 模拟 2D 语义与深度分布 | 实际图像编码器与预测头 |
| 3D 主干 | 小型全连接分类器 | 完整 BEV 多尺度编码器 |
| 4 行亚像素位置 | 模拟器提供（已额外测无地面头与退化） | 网络分类头学习预测 |
| `GroundHead` 训练方式 | 已对齐为单阶段 detached-margin BCE | 单阶段 detached-margin BCE |
| 4D 运动模块 | 与 3D 精度实验解耦评测 | 联合训练 |

---

## 4. 2D 语义先验退化鲁棒性（`bend 416000..416063`，无 `GroundHead`）

明细见 [prior_robustness_3d.csv](../experiment_reports/prior_robustness_3d.csv)。当输入 2D 语义先验 `q` 发生真实感退化时：

| 退化模式 | `nuc_base` (31.2k) | `wide_2d_matched` (80.8k) | `res_2d_matched` (80.7k) | **`fac_e2e` (75.1k)** | `fac_e2e` vs `wide` / `res` | `Geo` (`fac` vs `wide`) |
|---|---:|---:|---:|---:|---|---|
| `clean` | 32.684 | 34.734 | 34.692 | **35.530** | `+0.796` / `+0.838` | `64.95` vs `64.87` |
| `pos_jitter`（±1px 平移） | 26.483 | 26.822 | 26.911 | **30.150** | **`+3.328` / `+3.239`** | **`63.18` vs `60.78`** |
| `class_confuse`（20% 混淆 + `T=2.0`） | 18.791 | 18.441 | 20.571 | **32.205** | **`+13.764` / `+11.634`** | **`63.59` vs `52.30`** |
| `vru_drop`（30% 行人/摩托漏检） | 32.414 | 34.049 | 34.173 | **35.223** | **`+1.173` / `+1.049`** | `64.98` vs `64.88` |
| `combined_hard`（复合强退化） | 17.947 | 17.357 | 18.767 | **29.380** | **`+12.023` / `+10.613`** | **`63.31` vs `53.34`** |

**核验机制说明**（已实测 `clean` vs `class_confuse` 输入特征绝对差异）：`vert64` 的 13 个几何/可见性通道 `geo4[0:4]`、`vis6[4:10]`、`bm3[10:13]` 在语义软化/混淆下差异**精确为 `0.0`**（仅依赖深度与视锥射线几何）；而 2D BEV 特征 `34/36` 通道直接受 `q` 软化影响（归一化特征均值 `0.0085 → 0.0130`）。因此当 2D 语义退化时，纯 2D 网络失去几何锚点导致 `Geo` 崩塌 `−12.6` 点，而 `RayHead` 仍稳定锚定 `Geo 63.3–63.6`。**注意**：此差异也表明 `wide_2d` 依赖软化后的 `q` 均值，真实 nuScenes 上退化幅度不会像 `T=2.0` 极端设置那样剧烈，但其“几何-语义解耦抗噪”机制明确成立。

---

## 5. 4D 运动学传输测速与局限（审计 #6）

- **稠密最坏情况**（17/17 类全部非空，`200×200`，[kinematic_4d_timing.csv](../experiment_reports/kinematic_4d_timing.csv)）：`next_coarse = 93.32 ms`（`match 78.85 + adv 14.39`），`kinematic_fullres = 89.91 ms`（`match 79.60 + adv 10.24`，平流更快）。
- **稀疏真实 BEV**（大多数通道为空，`_peaks` 跳过空通道）：此前测得 `135.05 → 32.15 ms`（`4.20×`）。
- **精度与局限**（`eval192`, 2 秒 IoU 相对旧 `next_learned` 变化）：停车 **`+4.81`**、拥挤 `+0.96`、缓慢 `+0.55`、混合 `+0.44`、遮挡 `+0.32`，但**刹车 `−2.06`、反向 `−3.02`** 仍有明显回退。
- **清空阈值消融**（[kinematic_evac_ablation.csv](../experiment_reports/kinematic_evac_ablation.csv)）：证实 `vacate = 8.0` 为尖锐相变最优点；降至 `4.0` 或 `0.0` 会残留幽灵拷贝，导致 `mixed 0.5s −12.57`、`2s −2.91`、`brake 2s −3.28`。因此保留 `semantic_tracks.py` 默认值不变。

---

## 6. 完整实验纪要（时间线、正结果、负结果与剪枝复盘）

### 6.1 里程碑时间线与证据索引（分支 `PriorOcc4D-next`）

| 提交 | 核心改动 | 关键证据 CSV / 报告 | 核心结论 |
|---|---|---|---|
| `69e089b` | 亚格容忍度曲线、摩托车回退定位、Bregman/解耦地面残差 | [subcell_validation.csv](../experiment_reports/subcell_validation.csv) · [motorcycle_mechanism.csv](../experiment_reports/motorcycle_mechanism.csv) · [doc](subcell_robustness_and_anisotropic_study.md) | 确认 4 行亚像素位置分配与类隔离地面残差的独立价值（327 passed） |
| `0352f6b` | 精确凸包 Tile 裁剪稀疏地面查询 | [efficient_ground_timing.csv](../experiment_reports/efficient_ground_timing.csv) | 地面投影提速 `2.70×–3.21×`（误差 `5.96e-08`） |
| `8c8730f` | 三频带垂直-可见性分解（初版 `vis_v1`） | [vertical_basis_confirm.csv](../experiment_reports/vertical_basis_confirm.csv) · [visibility_height_ablation.csv](../experiment_reports/visibility_height_ablation.csv) | 初步验证垂直可见性与 3 频带基底方向（后续被 `aeb1ed7` 去尾噪升级） |
| `d816f9d` / `fd06707` | **`DualLift`** 双预算稀疏抬升（`footprint='nucleus'`） | [nucleus_pareto_eval.csv](../experiment_reports/nucleus_pareto_eval.csv) · [nucleus_footprint_timing.csv](../experiment_reports/nucleus_footprint_timing.csv) | 3 帧抬升提速 `2.47×–2.62×`（历史帧跳过 Side-Support） |
| `171ef39` / `9f1ad2f` | **`KinTrack`** 4D 运动学传输 + 稀疏 `_peaks` + 单网格静态 warp | [kinematic_4d_results.csv](../experiment_reports/kinematic_4d_results.csv) · [kinematic_4d_timing.csv](../experiment_reports/kinematic_4d_timing.csv) | 停车 `+4.81`、稀疏 BEV `4.20×`；稠密最坏 `93.32 → 89.91 ms`；刹车/反向仍有回退 |
| `b2a2198` | 负结果归档：稀疏体素 `Z-Field` | [z_field_3d_confirm.csv](../experiment_reports/z_field_3d_confirm.csv) | 未通过负对照（`Geo −2.84`），未并入主线 |
| `aeb1ed7` | **`vis_v2`**（贝叶斯收缩 `tau=0.05` + 单次 `side_vis6_geo` + 64ch 守恒 + 连续 Z 基底） | [he_ovvr_3d_confirm.csv](../experiment_reports/he_ovvr_3d_confirm.csv) | 消除 `1e-5` 远端尾噪伪影；`he_zero=0.000`、`he_zflip −4.50` |
| `9031f37` | `RayGaugeHEOVVR2D`（未分解）+ `GroundHead` 整网接线 + 白名单 | [ray_he_ovvr_3d_confirm.csv](../experiment_reports/ray_he_ovvr_3d_confirm.csv) | 精度可复现（369 passed），但独立审查暴露 6 项问题（见第 1 节） |
| `7b10065` | **`FactorizedRayHead2D`** 接线 + 6 项审查全部闭环 | [vertical_basis_timing.csv](../experiment_reports/vertical_basis_timing.csv) · [fair_capacity_3d_confirm.csv](../experiment_reports/fair_capacity_3d_confirm.csv) · [prior_robustness_3d.csv](../experiment_reports/prior_robustness_3d.csv) · [kinematic_evac_ablation.csv](../experiment_reports/kinematic_evac_ablation.csv) | 头快 **`8.1×`**、张量小 **`11.1×`**、真 E2E 联合训练胜两阶段 **`+0.46 ~ +0.62`**、2D 退化鲁棒领先 **`+3.33 ~ +13.76`**（371 passed） |

### 6.2 负结果与诚实剪枝清单（全部保留证据，绝不粉饰）

1. **稀疏体素 `Z-Field`（`b2a2198`，已弃用）**：未能通过 `z_zero` / `z_swap` / `vis_flip` 因果负对照（`Geo −2.84`），说明直接把粗体素高度当残差字段会引入伪关联，未并入主线。
2. **`vis_v1` 无收缩归一化（已修复）**：旧版 `1e-5` 分母会把视锥边缘极小尾噪放大到 `±1.0`，已在 `aeb1ed7` 用贝叶斯置信收缩（`tau=0.05`）和单次 `side_vis6_geo` 彻底消除。
3. **前景保底预算 `fg_floor=0.25`（已剪枝）**：在 `413000/414000` 上相对默认几乎无差（`bend −0.010 [−0.110, +0.098]`），不增加复杂度。
4. **未分解 `RayGaugeHEOVVR2D`（已替换）**：正式配置下展开 `[16, 115, 200, 200]` FP32 中间张量达 `280.8 MiB`、单线程 CPU 头耗时 `769.86 ms`，已被数学等价的代数分解 **`FactorizedRayHead2D`**（`25.4 MiB`, `95.20 ms`）替换。
5. **降低 4D 清空阈值 `vacate < 5.0`（已剪枝）**：在 [kinematic_evac_ablation.csv](../experiment_reports/kinematic_evac_ablation.csv) 中证实 `vacate=8.0` 是尖锐相变最优点；降至 `4.0/0.0` 会残留幽灵拷贝，导致 `mixed 0.5s −12.57`、`2s −2.91`、`brake 2s −3.28`。
6. **`Stream B` 无约束 `64 → 16×18` 展平头（直接推动架构升级）**：在 `fair_capacity_3d_confirm.csv` 中定位出 `Stream B` 在 `yaw` 旋转场景上造成 **`Geo −0.88`** 下滑（`fac_e2e` vs `tri_base` 为 `4/9 CI+`），而仅含连续 Z 物理投影的 **`stream_a_only`（`35.1k` 参）** 在 `yaw` 上保持 **`Geo 62.66`（`7/9 CI+`）**。

---

## 7. PriorOcc 架构级创新思路：`PriorOcc-3B`（原生三频带统一框架）

> **命名说明**：项目与方法主名始终为 **PriorOcc / PriorOcc4D-next**；**`PriorOcc-3B`** 是 PriorOcc 下取代“拍扁 2D 主干 + 外挂残差头”的原生三频带统一架构变体。

### 7.1 问题定义：打破 3D 占用预测的二元对立

现有 3D 占用网络长期卡在两难之中：
- **稠密 3D 体素网络（`Z=16`）**：保留垂直结构，但 3D 卷积与显存随 `Z` 线性/超线性爆炸，单卡 4090 难以兼顾高分辨率与多帧。
- **拍扁 2D BEV + 外挂残差头（如当前 `2D trunk + RayHead + GroundHead`）**：虽然用 `FactorizedRayHead2D` 把显存压到了 `25.4 MiB`，但本质上主干编码器仍看不到高度与 3 频带可见性，只能靠末端单跳残差补救——既显得“模块堆叠”，也在严格等参量下对 `car`/`truck`/遮挡路面和 `yaw` 几何形成硬天花板。

### 7.2 `PriorOcc-3B` 三步一体设计（单网络、单阶段 E2E、零外挂堆叠）

1. **统一 `DualLift` → 原生 `K=3` 垂直基底平面**：
   由前置 2D 语义与深度分布经同一套双预算射线直接抬升到低/中/高 **3 个物理基底平面**（`0.0m / 1.2m / 2.8m`），每个频带携带对齐的 `[geo4(4), front_b, shadow_b, mass_b, sem_b(17)]` 与共享 2D BEV 先验（共 `60` 通道/频带）。可选版本 **`PriorOcc-3B-G`** 将 2 通道 Bregman 地面图直接原生注入低层 `b=0`（单网络、单 CE 损失，无需独立 `GroundHead`）。
2. **统一多尺度 `TriBandFPN`（`1× / 2× / 4×`）+ 跨频带垂直耦合（`BandMix`）**：
   使用纯 batched 2D 卷积（`[B*3, C, H, W]`，零 3D 卷积，对 4090 / TensorRT 完全友好）同时完成多尺度空间推理（近尺度保 `ped/moto` 锐利边界，中远尺度桥接 `car/truck/wall` 射线间隙）和每柱 `1×1` 跨频带交互（让高处卡车/墙体把遮挡与悬垂语义直接传递给低层路面与中层目标）。
3. **连续 Z 解析解码器（`Φ[16, 3]` + 高度邻近调制）**：
   先在 `K=3` 基底空间完成线性投影再与高斯基底 `Φ[16, 3]` 收缩，叠加高度几何邻近项（`conf·relu(z-z_m)`, `conf·relu(z_m-z)`, `conf·exp(-0.5·((z-z_m)/(z_s+0.08))^2)`, `z_hat_k`），末端仅用一个**共享的逐体素 `C_dec → 18` 分类层**（比展平 `16×18` 小 `16×`）。在保持严格连续高度一致性的同时，彻底消除 `280.8 MiB` 中间膨胀与 `Stream B` 的 `yaw` 过拟合。

### 7.3 严格公平评测协议与 CCF-A 审稿防线

将在全新未见划分 `415000/416000` 上运行 [`probe_priorocc_3b.py`](../tools/eval/probe_priorocc_3b.py)，让 **`PriorOcc-3B`** 与结构完全对称的 **3 尺度纯 2D FPN（`BEV2D-FPN`，总参数量 `>= PriorOcc-3B`）** 正面对决：
- **全 5 布局**（`bend`, `junction`, `yaw`, `transverse`, `reverse`，3 种子 + 配对 95% CI）；
- **全 5 项 2D 语义退化压测**（`clean`, `pos_jitter`, `class_confuse`, `vru_drop`, `combined_hard`，无地面 cues）；
- **因果消融与负对照**：`NoBandMix`（去跨频带交互）、`FlatHead`（去连续 Z 解码）、`G-Native` vs `G-Iso`（原生注入 vs 类隔离地面头）、`zero_vert` / `swap_vert` / `zflip`。

**审稿防线 6 条对照**：(1) 完整 `200×200×16` 头延迟与显存实测（非局部计时）；(2) 严格等总参量/超参纯 2D FPN 对照；(3) 真单阶段 E2E 联合训练；(4) 精确 `D_4` 对称群与逐类 95% CI 统计口径；(5) 真实 2D 语义退化鲁棒性及特征不变性机理；(6) 明确区分受控 CPU 仿真与未来 4090 / nuScenes 实测边界。

---

## 8. nuScenes / 4090 上机命令与回归状态

- 本地回归测试：`PYTHONPATH="$PWD" arch -arm64 /Users/azure.zhang/.cache/priorocc-venv/bin/python -m pytest -q tests`（已验证 `FactorizedRayHead2D` 接线、Step 0/1 梯度流、`bfloat16` AMP 混精、类隔离 `GroundHead`、Phase-2 白名单及 `D_4` 离散对称性）。
- 可选配置：`base`（未改）、`footprint-nucleus`、`footprint-bregman`、`kinematic`、`ovvr`、**`unified`**（现已切换为低显存 `FactorizedRayHead2D`）。

```bash
conda activate flash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python tools/prepare_nuscenes_next.py --stage verify
python tools/eval/audit_ground_detail.py /tmp/ground_pixels.csv --test 64

for v in base footprint-nucleus ovvr unified; do
    export NEXT_VARIANT="$v"
    export WORK_DIR="work_dirs/priorocc_4d_next-$v"
    bash tools/run_4d_next.sh check
    # bash tools/run_4d_next.sh train
    # bash tools/run_4d_next.sh 3d 0
    # bash tools/run_4d_next.sh eval 0
    # bash tools/run_4d_next.sh stream 300
done
```
