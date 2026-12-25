# PriorOcc4D-next 研究交接与 nuScenes 上机验证清单

2026 年 12 月 25 日 · 分支 `PriorOcc4D-next` · 默认 [base](../projects/configs/priorocc/priorocc-4d-next.py) 保持 **100% 未改动**

## 核心结论（可直接上 nuScenes / 4090 验证）

1. **最终主推架构（单阶段端到端，一次训练闭环）**：[`priorocc-4d-next-unified.py`](../projects/configs/priorocc/priorocc-4d-next-unified.py)
   - **双预算稀疏抬升**（`footprint='nucleus'`）：解耦 5.5% `Hit-Nucleus`（`p > 1/D`）与 `Side-Support`（`|sides| > 0.4/D`），历史帧彻底跳过 `surface_sides`。
   - **干净 `vis_v2` 64 通道三频带垂直-可见性分解**（`visibility_height.py`）：平滑贝叶斯置信收缩（`tau=0.05`，消除 `1e-5` 远端尾噪放大伪影）+ 单次 scatter `side_vis6_geo`（修复 `vis_low/vis_high` 符号翻转）+ 精确守恒三频带（`low_c + mid_c + high_c`）。
   - **Ego-Radial `O(2)` 旋转等变 / `Z_2` 镜面对称规范 + 高度等变连续 Z 解析基底正交残差（`RayGaugeHEOVVR2D`）**：严格 `bias=False` 零初始化（`vert64 == 0` ⇒ 精确 `0.000` 残差），保留前后径向遮挡梯度并消除左右 `yaw` 过拟合；AMP `fp16`/`bf16` 安全保护。
   - **576 参数类隔离 Bregman 地面残差（`DecoupledGroundResidual2D`）**：精确只改 `road(11)/sidewalk(13)` 边界，对全部非地面类精确改变 **0 体素**；训练期采用 detached-margin BCE 独立挂接在 `_current_losses`，无干网劫持。
   - **4D 运动学传输（`KinematicTransport` + `full_res_advect=True`）**：精确双线性持久性 + 2-DOF $\chi^2$ GLRT + 稀疏 `_peaks` + 精确单网格静态 warp（`max diff = 0.0`）。
2. **真机排雷全部完成**：
   - 已更新 [tools/check_4d_next.py](../tools/check_4d_next.py) 的 Phase-2 权重加载白名单与反向图连通检查（放行 `ovvr_net.` / `vertical_bev.` / `ground_res_head.`，且 `resume=True` 严格校验缺失）。
   - 已通过全套 **`tests/` 回归测试：`369 passed, 0 failed`**（含 `test_unified_next.py` 17 项：6 相机 64ch 管线、Step 0/1 梯度流、`bfloat16` AMP 混精、类隔离地面残差、Phase-2 白名单；`test_visibility_height.py`：含原点 bit-exact `O(2)` 90° 旋转等变与 `Z_2` 左右镜面不变性）。
3. **证据边界不变**：**全部精度与耗时指标均来自受控 CPU 仿真与单线程局部微基准，没有真实 nuScenes 全验证集成绩，也没有 4090 整网显存/延迟实测。** 模拟增量不可直接加到旧 ep10 分数上。

---

## 1. 关键提交时间线（分支 `PriorOcc4D-next`）

| 提交 | 内容 | 关键验证 |
|---|---|---|
| `69e089b` | 亚格容忍度曲线、摩托车回退机制定位、Bregman/一致性/解耦地面残差 | 327 passed；[研究记录](subcell_robustness_and_anisotropic_study.md) |
| `0352f6b` | 精确凸包 Tile 裁剪稀疏地面查询 | 2.70×–3.21×（误差 `5.96e-08`） |
| `8c8730f` | Pillar 3 v2：可见性阴影 + 三频带垂直基底 | `403000/404000`：`+2.72 ~ +3.26 mIoU` |
| `d816f9d` / `fd06707` | 双预算 `dual_nucleus`（`h10`）Pareto 确认 | 3 帧 **2.47×**（`245.16 → 99.14 ms`），且在两个独立划分全面击败满预算 `tri` |
| `171ef39` / `9f1ad2f` | `KinematicTransport` + 稀疏 `_peaks` + 精确单网格静态 warp | `200×200` **4.20×**（`135.05 → 32.15 ms`），静态 warp 误差 `0.0` |
| `b2a2198` | 负结果归档：稀疏体素 `Z-Field` | 未通过 `z_zero`/`z_swap`/`vis_flip`（`Geo −2.84`），**未并入主线** |
| `3267aac` / `1c75b40` / `f3d8096` | `OVVR-Bregman`、`TwoStreamOVVR` 协同及初版整网接线 | 47ch 阶段正结果与负对照闭环 |
| `aeb1ed7` | **`vis_v2`（贝叶斯收缩 + `side_vis6_geo` + 64ch 守恒 + 连续 Z 基底）+ `HE-OVVR` 确认** | `413000/414000`：消除 `1e-5` 尾噪伪影；`he_zero=0.000`、`he_zflip −4.50`、胜过等参纯 2D `wide_base` `+0.90 ~ +1.03` |
| 本次提交 | **`RayGaugeHEOVVR2D`（`O(2)/Z_2` 规范）+ `DecoupledGroundResidual2D` 整网接线 + AMP 加固 + `check_4d_next.py` 白名单** | `ray_e2e_breg` 全 5 布局 **9/9 类别全线正收益**；`369 passed, 0 failed` |

---

## 2. 最终 3D 确认结果（`413000/414000`，3 种子 × 5 布局，完全干净无尾噪）

明细见 [ray_he_ovvr_3d_confirm.csv](../experiment_reports/ray_he_ovvr_3d_confirm.csv) 与 [he_ovvr_3d_confirm.csv](../experiment_reports/he_ovvr_3d_confirm.csv)。

### 2.1 主方案 `tri_base → ray_e2e_breg`（单阶段端到端，直接对应 nuScenes `unified`）

| 布局 | `tri_base` mIoU | `ray_e2e_breg` mIoU | ΔmIoU [95% CI] | ΔGeo | `Ped` | `Moto` | `Wall` | `Road` | 其他指标 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `bend` | 32.941 | **38.139** | **+5.199 [+4.596, +5.799]** | **+1.77** | **+5.20** | **+3.51** | **+4.73** | **+16.48** | `occ_road 7.11% → 25.07%` (3.53×) |
| `junction` | 31.008 | **36.417** | **+5.409 [+4.900, +5.910]** | **+1.74** | **+5.16** | **+3.38** | **+4.75** | **+17.86** | `walk +5.93`, `veg +4.10` |
| `transverse` | 32.829 | **38.042** | **+5.213 [+4.608, +5.810]** | **+1.77** | **+5.27** | **+3.52** | **+4.73** | **+16.75** | `both_correct 5.3% → 8.9%`, `spill 1.32% → 0.78%` |
| `reverse` | 32.251 | **37.213** | **+4.962 [+4.381, +5.542]** | **+1.77** | **+5.26** | **+3.55** | **+4.74** | **+14.57** | `both_correct 1.35% → 2.71%`, `spill 0.17% → 0.23%` |
| `yaw` (`ray_e2e`) | 28.513 | **30.066** | **+1.553**（9/9 类别全正） | **+0.64** | **+0.17** | **+1.79** | **+1.93** | **+3.25** | 彻底修复 `ovvr_aniso` 的 `yaw ped` 退化 (`8.92 → 11.01`) |

`bend` 上 `tri_base → ray_e2e_breg` **全部 9/9 类别 95% CI 严格大于 0**：`road +16.484 [+14.179, +18.647]`、`sidewalk +4.969 [+4.288, +5.663]`、`pedestrian +5.204 [+3.480, +6.961]`、`motorcycle +3.513 [+2.605, +4.470]`、`car +1.490 [+0.609, +2.451]`、`truck +1.715 [+0.779, +2.696]`、`wall +4.734 [+2.908, +6.588]`、`vegetation +4.152 [+3.178, +5.281]`、`geometry +1.769 [+1.252, +2.277]`。

### 2.2 因果消融、等参量对照与负对照

- **超越等参量纯 2D 对照 `wide_base`**（`54,976` 参 vs `he_ovvr` `36,624` 残差参）：`bend +0.950 [+0.690, +1.208]`、`junction +0.913`、`transverse +1.032`、`reverse +0.901`。
- **双流因果消融**（`he_ovvr_3d_confirm.csv`）：`he_geo_vis_only +1.875`（主导 `ped/truck/veg`）+ `he_sem_only +1.750`（主导 `road/walk`）→ 联合 `he_ovvr +2.676`。
- **规范对称群演化**：`he_ovvr_iso` (`wall 37.68`) → `ray_he_ovvr` (`wall 41.19`, `bend +0.317 [+0.077, +0.561]`, `Geo +0.38`) → 单阶段 `ray_e2e_breg` (`38.139`, **`+0.654 [+0.488, +0.828]`** 超越冻结双阶段 `ray_he_ovvr_breg`)。
- **诚实剪枝**：前景感知预算 `fg_floor=0.25`（`ray_he_fg_breg`）相对 `ray_he_ovvr_breg` 几乎无差（`bend −0.010 [−0.110, +0.098]`），未并入默认配置。
- **负对照闭环**：
  - `ray_zero` vs `nuc_base`：**精确 `+0.000 [+0.000, +0.000]`**（断言 bit-equal）。
  - `ray_swap → ray_he_ovvr`：**`+10.05 ~ +10.40 mIoU`（`yaw +7.46`, `Ped +13.57`, `Wall +11.77`）**。
  - `ray_zflip → ray_he_ovvr`：**`+4.51 ~ +4.64 mIoU`（`yaw +3.24`, `Ped +13.58`, `Wall +9.85`）**。

---

## 3. 无争用真 3 帧 CPU 耗时（6 相机 `200×200` BEV，[vertical_basis_timing.csv](../experiment_reports/vertical_basis_timing.csv)）

| 模式 | 关键帧 | 历史帧 1 | 历史帧 2 | 3 帧中位数 | 3 帧 P95 | 相对基线 |
|---|---:|---:|---:|---:|---:|---:|
| `conditional_3f`（基线） | 88.85 ms | 76.83 ms | 79.09 ms | **245.16 ms** | 275.13 ms | 1.00× |
| `dual_nucleus_3f` | 51.22 ms | 24.16 ms | 23.34 ms | **99.14 ms** | 107.29 ms | **2.47×**（P95 **2.56×**） |
| `dual_vis6_47ch` | 85.39 ms | 23.80 ms | 23.50 ms | **133.21 ms** | 141.59 ms | **1.84×**（P95 **1.94×**） |
| **`dual_vis64_ray_he`**（当前 `ovvr`/`unified`） | 104.64 ms | 24.38 ms | 23.72 ms | **153.77 ms** | 168.48 ms | **1.59×**（P95 **1.63×**） |

---

## 4. 可选配置与 nuScenes / 4090 单卡执行清单

| `NEXT_VARIANT` | 配置文件 | 建议用途 |
|---|---|---|
| `base`（未改） | `priorocc-4d-next.py` | 首个真实基线对照 |
| `footprint-nucleus` | `priorocc-4d-next-footprint-nucleus.py` | 纯加速+几何对照（2.47×） |
| `footprint-bregman` | `priorocc-4d-next-footprint-bregman.py` | 纯 Bregman 地面细化对照 |
| `kinematic` | `priorocc-4d-next-kinematic.py` | 纯 4D 运动学传输对照 |
| `ovvr` | `priorocc-4d-next-ovvr.py` | 3D 终极方案（`nucleus` + `bregman` + `RayGaugeHEOVVR2D` + `ground_res_head`） |
| **`unified`** | **`priorocc-4d-next-unified.py`** | **全套 3D+4D 终极方案（`ovvr` + `kinematic` + `full_res_advect`）** |

```bash
conda activate flash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python tools/prepare_nuscenes_next.py --stage verify
python tools/eval/audit_ground_detail.py /tmp/ground_pixels.csv --test 64

# 建议先跑 check（验证 Phase-2 权重加载、单批显存、反向图全部参数连通），再正式训练与评测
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

> **提示**：因本地无 CUDA / nuScenes 数据，`tools/check_4d_next.py` 的 `main()`（`MMDataParallel` + 真实数据集第 0 批前/反向与显存统计）需要在 4090 上首先运行一次；其核心 `load_weights` 白名单、新头梯度连通性、类隔离地面残差与 `bfloat16` 混合精度已在本地 `tests/test_unified_next.py` 中全面通过。
