# PriorOcc 续作 · v9.5 至 v9.7

用户说明 PriorOcc 前作已发布。续作优先保留**六路原始 RGB 与对应外部二维先验图**，以语义与深度的空间分配、统一空间网络和时序变化为主线。外部先验仅用作监督、推理时直接使用、两者都用、只看 RGB 的分类头必须清楚区分。[交互架构图](priorocc_architecture.html) 可以切换四种接入方式。无外部图是重要对照。单卡批量 4 只是成本建议。暂不租机。

## v9.5 与 v9.6 同协议结果

承接[四种子复验](priorocc_v93_handoff.md)。这里全部只取种子 0、1，均为 6 轮相同冻结图像特征，6 个训练场景 242 帧、206 个训练锚点。固定 17 类分母，4 个重复使用的开发场景 162 帧，138 个合法未来锚点。每个种子一份空间权重和一套时序读出，报告 fixed_flux。按步汇总混淆矩阵再算分数，等权平均种子。不能当独立验证或正式训练指标。

| 版本 | 当前 | 0.5 s | 1 s | 1.5 s | 2 s | 未来均值 | 几何 当前 / 未来 | 行人 当前 / 未来 | 动态八类 未来 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v9.0 early | 14.198 | 13.170 | 12.334 | 11.672 | 11.194 | 12.092 | 53.092 / 52.316 | 16.124 / 10.446 | 6.871 |
| v9.5 binary | 13.911 | 12.929 | 12.107 | 11.443 | 10.946 | 11.856 | 52.702 / 51.723 | 16.164 / 10.359 | 6.652 |
| v9.5 credit | 14.434 | 13.245 | 12.330 | 11.517 | 11.013 | 12.026 | 52.011 / 50.911 | 16.253 / 9.987 | 7.183 |
| v9.6 rows | 13.741 | 12.827 | 12.037 | 11.417 | 11.017 | 11.824 | 52.634 / 51.925 | 15.922 / 10.692 | 6.463 |
| v9.6 peak | 13.215 | 12.283 | 11.501 | 10.869 | 10.377 | 11.258 | 53.171 / 52.340 | 14.822 / 9.396 | 5.600 |
| v9.6 both | 14.287 | 13.321 | 12.470 | 11.815 | 11.360 | 12.241 | 53.280 / 52.622 | 16.341 / 11.058 | 7.060 |

[v9.5 汇总](../experiment_reports/v95_joint/paired.csv) · [错误归因](../experiment_reports/v95_geometry_change/summary.csv) · [v9.6 汇总](../experiment_reports/v96_joint/paired.csv) · [逐种子](../experiment_reports/v96_joint/scene_seed.csv) · [逐一排除场景](../experiment_reports/v96_joint/leave_one_out.csv) · [错误归因](../experiment_reports/v96_geometry_change/summary.csv)。

* v9.5 用最终非空最高类与空类的差值训练空占。binary 减少漏检的贡献是 +2.537 / +2.406 点，增加误报的贡献是 −2.927 / −3.000。credit 的 3D 上升和未来下降在四次排除场景时方向均一致，几何两项都下降。对移动汽车 2 秒已腾空位置的同类残留从 22.64% 升到 38.23%。不提升为主模型。错误分解对两种替换顺序取平均，度量计数变化，不能解释为个体体素的翻转。
* v9.6 将原有 1×1 权重按低高均值 34 通道和高处峰值 17 通道拆开。前者沿用原归一化，峰值独立归一化且无仿射参数。三个实验空间参数均为 150,111。rows 和 peak 分别将指定的部分给共享主干，另一部分留在分类端。both 将两部分都送进共享主干。两部分相互补充，拆到两处效果反而差。不能把 both 的收益解释成增加信息，改变的是两组信息归一化和组合的方式。
* both 相对 early 的 3D 分种子 +0.011 / +0.167，4D +0.218 / +0.080。逐一排除开发场景后，3D +0.013 至 +0.226，4D +0.078 至 +0.263，未来行人 +0.237 至 +0.948。两项几何同时改善。仅两个种子，且受个别类别影响。2 秒移除卡车的增益只剩 0.058 点。3D 摩托车下降 2.321 点，路锥仍极弱。移动汽车进入位置召回 6.00% → 6.65%，腾空残留 22.64% → 30.11%。移动行人分别为 10.03% → 9.54% 和 4.09% → 3.94%。保留为候选，先复验，再与外部图交叉。不能称为重大突破。
* 同一 both 空间模型，current → dual → fixed_flux 的 3D 是 14.058 → 14.145 → 14.287，未来 11.990 → 12.168 → 12.241。历史图像主要帮助未来。单帧对照也用过去自车位姿。dual 控制空占，flux 判断非空类别。尚不能从这个结果推断已学会物体运动。

| 候选 | 实图中位 / P90 ms | 峰值 MiB | 汽车进入 / 腾空 % | 行人进入 / 腾空 % |
|---|---:|---:|---:|---:|
| binary | 23.53 / 24.54 | 305.46 | 6.93 / 28.37 | 10.15 / 5.39 |
| credit | 22.76 / 24.06 | 305.84 | 7.28 / 38.23 | 11.19 / 8.03 |
| rows | 22.32 / 23.40 | 305.46 | 5.58 / 20.29 | 8.89 / 4.07 |
| peak | 24.23 / 26.15 | 305.72 | 5.87 / 18.35 | 7.39 / 3.37 |
| both | 24.64 / 26.72 | 305.65 | 6.65 / 30.11 | 9.54 / 3.94 |

本机 RTX 5060 8 GB，种子 0，151 个预热后历史完整帧，时延不含图像解码。运动为两种子真实运动实例的 2 秒同类比例，进入越高越好，腾空越低越好。数据在各版本的 _rgb、_motion 目录。[v9.5 单帧清单](../experiment_reports/v95_manifest.json) 中 credit 种子 0 的 64 万格有一处非空类改变，无空占翻转，另外三组全等。[v9.6 单帧清单](../experiment_reports/v96_manifest.json) 六组全等。

## 数据集和正式训练的差距

[404 帧对时](../experiment_reports/v96_windows.json) 从传感器元数据重建 BEVDet 格式 infos，所有 K、s2e、相邻变换和时间间隔与原几何缓存逐值一致。冷启动、只有一段位姿、两段位姿分别 10、10、384 帧，另核对含重复的 300 张 RGB。mini sample 时间戳与 LiDAR 时间戳没有差异，仍使用 LiDAR 参考系和相机各自拍摄时刻。
[注册数据集](../experiment_reports/v96_dataset.json) 已用 flash CPU 的实际 build_dataset 构建 PriorOccStudentDataset。训练仅留 206 个锚点，历史在未过滤序列查找。两条跨场景样本的十份 GT 与掩码全部一致。测试保留 162 帧，禁用标签加载下冷启动和完整历史可同批。已核对 [两处接入](../experiment_reports/v97_dataset_both.json) 与 [仅监督](../experiment_reports/v97_dataset_supervise.json)，后者测试时不返回分割图。尚缺正式检测器连接与训练。现有短测的 fixed_4d 同时训练两个独立 18 类损失，部署决策只使用一个头判空和另一个头选类，需验证联合决策损失。短测恢复文件也未用于流式评测。下一步保留短测原实现作对照。

## 外部先验的来源和成本

[本机分割重跑](../experiment_reports/segformer_b2_gpu.json) 使用已缓存的 SegFormer-B2 Cityscapes 权重。模型名含 1024，缓存的处理器实际缩放为 512 × 512。抽取训练集每个场景一帧共 36 张图，FP32 按旧映射与现有 PNG 像素一致率 99.9971%，BF16 为 99.7404%。只说明生成流程高度相符。旧映射将红绿灯、标牌当路锥，把火车当挂车，故 v9.7 仅过滤外部直方图里的 8、9 后重归一化，保留内部分类和三维真值对应类。

* 2 次预热、12 次六视图计时，每次并行 6 张，512 × 512。FP32 纯前向中位 191.27 ms，含读图、处理、传输、取最大类和重映射 279.99 ms，峰值分配 / 预留 4209.89 / 4462 MiB。BF16 分别 79.03、164.52 ms 和 3256.01 / 3584 MiB。没有同时运行占用模型，没计入写 PNG。[CPU 单帧核对](../experiment_reports/segformer_b2_cpu_check.json)。
* [已生成先验读取](../experiment_reports/v97_png_cache.json) 使用 36 组训练帧，六个读线程。六路 PNG 读入并聚合的中位 17.53 ms，内存映射读取已有直方图与过滤 3.25 ms。聚合值逐个相等。这是分项耗时，不能相加替代端到端同进程测试。离线图节省本轮显卡训练成本，在线部署还要单独解决先验生成耗时。不得把分割结果当成免费输入。

## v9.7 设计和接续

在同一 v9.0 early 结构上保持深度、联合配对与空间损失相同。supervise 只更换前置 2D 分类交叉熵目标，prior 只改变训练和推理前向，both 两处都用。三者均不添加可学习参数。直接注入将内部类别概率 p 与外部直方图 q 按相似度 g = Σ√(pq) 组合成 (p+gq)/(1+g)，再送到类别和深度的联合分配。内部预测至少占一半，缺失回退内部预测，深度边缘仍由 RGB 产生。训练加入错误、缺失与弱目标漏检扰动。三个实验在同一个 mini_aligned.pt 读取训练监督，只有两个前向融合实验在推理时读外部图。v9.0 的 v86_rgb.pt 已[逐字段核对相同](../experiment_reports/v86_rgb_cache.json)。

2026-12-26 20:01:49 +08:00 启动单进程顺序队列，exec 会话 17498。先看 work_dirs/v97_run.log 的 BEGIN、END，检查 WSL 进程、显卡和 Git。任务还在跑时不重复启动。生成模型在 work_dirs/v97_geometry。训练完自动做四种时序对照、真实图像回放、运动、汇总、独立清单与分距离错误先验测试。中断时先核查已创建输出，从未写入的阶段用 --start 阶段名 --log work_dirs/v97_resume.log 续接。不要覆盖部分写入结果。

## 复跑

以下在仓库根目录 WSL 执行，需要原始数据和已有缓存。使用未写入的输出位置。

```bash
export PYTHONPATH="$PWD" PYTHONHASHSEED=0
py=/home/azure/miniconda3/envs/avnl/bin/python
flash=/home/azure/miniconda3/envs/flash/bin/python
"$py" tools/eval/run_v95.py --experiment v95
"$py" tools/eval/run_v95.py --experiment v96
"$py" tools/eval/audit_geometry_change.py experiment_reports/v90_early/fixed_flux experiment_reports/v95_binary/fixed_flux experiment_reports/v95_credit/fixed_flux --out experiment_reports/v95_geometry_change
"$py" tools/eval/audit_geometry_change.py experiment_reports/v90_early/fixed_flux experiment_reports/v96_rows/fixed_flux experiment_reports/v96_peak/fixed_flux experiment_reports/v96_both/fixed_flux --out experiment_reports/v96_geometry_change
CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 "$py" tools/eval/check_student_windows.py --out experiment_reports/v96_windows.json
CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 "$flash" tools/eval/check_student_dataset.py --out experiment_reports/v96_dataset.json
CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 "$flash" tools/eval/check_student_dataset.py --prior-usage both --out experiment_reports/v97_dataset_both.json
CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 "$flash" tools/eval/check_student_dataset.py --prior-usage supervise --out experiment_reports/v97_dataset_supervise.json
CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 "$py" tools/eval/bench_prior_cache.py --out experiment_reports/v97_png_cache.json
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$py" -B tools/eval/bench_local_segformer.py --device cuda --sizes native --precision fp32 bf16 --frames 6 --warmup 2 --repeat 2 --out experiment_reports/segformer_b2_gpu.json
"$py" tools/eval/run_v95.py --experiment v97
```

## 20:10 续接 · v9.7 先验前向与 v9.8 格内位置

优先看 work_dirs/v97_run.log 和真实进程。会话 17498 已完成三组各两种子空间训练、prior 的时序、实图、运动，正在做 supervise 后续。先不要并行启动 GPU。所有 v9.7 阶段包含分距离核对，最后一项是 v97_both_ranges。完成后用 audit_geometry_change.py 分解三组相对 v90_early 的几何变化。完整汇总、留一场景、运动、先验关闭及远距离对照仍需写回。

先验直接参与前向、分类仍用可见表面监督的 [v97_prior](../experiment_reports/v97_prior/metrics.csv) 对 v9.0 同两种子，当前 14.198 → 14.844，未来四步约 13.742、12.764、12.032、11.497，均值 12.092 → 12.509。行人当前 / 未来 17.315 / 11.161，动态八类未来 7.171。两个种子的当前与未来均值都提高，但种子 1 的 1.5 与 2 秒退步。几何降到 52.714 / 51.937。移动汽车 2 秒进入 / 残留 7.21 / 27.65%，行人 12.58 / 6.54%，新位置更好且旧位置残留增多。种子 0 六路实图加预先备好先验的网络时延 23.71 / 25.02 ms，峰值分配 305.90 MiB。未计生成和读取先验。不能据此宣称综合最优。

v9.8 关心同一个图像格内的前后景顺序。只加与深度无关的类别偏置，在两类别和两距离正确配对与交换配对的对数比中会抵消。对原始六张先验图在每个 16×16 区域保留各类别相对所有有效像素的横纵重心。图像分类和深度共用 RGB 编码。用邻格同一深度概率的有界差分为方向，和类别重心做内积，直接进入深度与类别联合分数。原有低秩交互加两维，不构造每像素 88×17 体积，不增加学习参数。打散、翻转、缺失的先验干预需要同步处理位置，否则泄漏类别信息。当前做原图、翻转格内位置、取消位置、关闭先验、错类、漏检对照。

[全部 2424 张直方图](../experiment_reports/v98_layout.json) 与旧缓存逐项一致，偏移另存约 116 MB。[训练场景配对](../experiment_reports/v98_order.csv) 在 CPU 有 250362 对，比 GPU 构造多 2 对，未查清临界边界差异，不能宣称逐点相同。其中只有 40787 对在外部图有两类同时支持。在这些配对上，用 v97_prior 两个种子作冻结探针，正确率从 69.83% 到 70.59%，反转偏移为 65.96%。汽车 80.51% → 83.48%，行人 64.70% → 66.23%。没有两类同时支持时不可外推，种子 0 全配对反而下降约 0.063 点。这个诊断不等于重训 mIoU。

下一次显卡空闲后，先用同批输入分别测整条链路，再连续启动 v9.8。分割采用本地缓存与离线 Transformers。已生成 work_dirs/v98_inputs.json、v98_layout.pt。下列前两条仅从空目录重建时需要。已有清单在添加自动生成前手工写入，内容指向同目录两个缓存。注册数据集仍只提供直方图，位置输入先在 mini 和独立清单验证。CPU 回归 579 项通过、7 项跳过，修正候选目录名与汇总目录重名后，位置与先验专项 16 项通过。完整 GPU 回归待空闲。

```bash
CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 "$py" tools/eval/prepare_prior_layout.py --out work_dirs/v98_layout.pt --report experiment_reports/v98_layout.json
CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 "$py" tools/eval/audit_prior_layout.py work_dirs/v90_spatial/Real_v90_early_0.pth work_dirs/v90_spatial/Real_v90_early_1.pth work_dirs/v97_geometry/Real_v97_prior_0.pth work_dirs/v97_geometry/Real_v97_prior_1.pth --out experiment_reports/v98_order.csv
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
"$py" tools/eval/bench_live_prior.py --mode rgb --cache work_dirs/v86_rgb.pt --checkpoint work_dirs/v90_spatial/Real_v90_early_0.pth --routes experiment_reports/v90_early/Real_v90_early_0.json --out experiment_reports/v97_end_rgb.json
for mode in mmap png online; do
  "$py" tools/eval/bench_live_prior.py --mode "$mode" --cache work_dirs/mini_aligned.pt --checkpoint work_dirs/v97_geometry/Real_v97_prior_0.pth --routes experiment_reports/v97_prior/Real_v97_prior_0.json --out "experiment_reports/v97_end_${mode}.json"
done
"$py" tools/eval/run_v95.py --experiment v98
```
