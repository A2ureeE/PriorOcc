# PriorOcc v7 复核及 v6.1 对照

2026-12-26 · 本地 RTX 5060 · 训练版本 `bcf4cb4`、`38ed850` · 推理优化 `8246f35`

**决策**　保留修复和低显存实现。v6.1 未达到原交接提出的精度目标。暂缓租服务器，默认检测器、base、unified 未切换。研究仍以二维先验前置、语义深度联合抬升、共享空间网络、单一主解码器为主，先验证 3D。

## 为什么重测

原 v7 用固定的视觉 BEV 与几何通道，只打乱抬升后的语义，验证最后一维 logit 不变。覆盖不到两条路径。

1. 外部先验进入了深度边缘分布，继而影响保留点、视觉 BEV 和 CDF。现在 v7 用视觉锚点更新边缘深度，外部先验在抬升前通过条件分布 q(c|d) 改变各深度的类别证据。v6_C 和 v6.1 仍保留语义对边缘深度的调制。
2. 原始拼接的 free 概率取决于其他 17 类的指数和。修复版输出 `[log_softmax(z_sem), z_free]`，因此 P(free) = sigmoid(z_free)。有先验时与无先验时的二元几何应一致。18 类最大后验仍会受概率在占用类别间如何分配影响，保留它做主评测。另报合并占用概率后以 0.5 为阈值的二元决策。

四项新检查先在原版失败。格心坐标对应 `align_corners=False`，旧版单位变换可将角点 1 衰减至约 0.25。网格索引改用 floor，避免略低于下界的坐标截断成 0。历史帧只抬升，避免额外更新一次 BN。局部目标限定到可见 VRU 柱，它是被破坏像素的代理。原方程对照 `Real_v7_coupled` 同样使用这些公共修复，历史权重需显式关闭分解和视觉边缘模式。要复现完整旧协议请使用 `bae22cc`。

## 真实 mini 结果

冻结 R50+FPN、离线二维伪标签、相同训练顺序与先验增强，8 场景 323 帧训练、2 场景 81 帧验证。每组 seed 0 和 1，各 6 epoch。按 mask_camera 累加混淆矩阵后算每种子的 IoU，再平均。两种子是训练重复，两个场景已反复使用，无法据此声称泛化或统计显著。

| 方案 | 参数 | clean 两种子 | 平均 | 固定 17 类 | Geo | 行人 | 局部漏检时行人 | 全局错类 mIoU | 关闭先验 mIoU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 原 v7 方程 | 150129 | 12.290 / 12.228 | 12.259 | 11.538 | 45.76 | 7.56 | 1.84 | 8.92 | 10.86 |
| 修复 v7 | 150129 | 12.864 / 12.440 | 12.652 | 11.908 | 46.91 | 8.27 | 2.72 | 9.68 | 11.31 |
| v6_C | 159234 | 12.366 / 13.288 | 12.827 | 11.682 | 46.37 | 9.35 | 1.78 | 8.30 | 10.06 |
| v6.1 | 159234 | 12.488 / 12.372 | 12.430 | 11.699 | 47.60 | 8.77 | 2.00 | 9.30 | 11.06 |

* [场景、种子和两套决策](../experiment_reports/v7_audit/metrics.csv) · [逐帧 18×18 混淆矩阵](../experiment_reports/v7_audit/counts.csv.gz) · [同权重显存与预测核对](../experiment_reports/v7_audit/efficiency.csv)
* 原 v7 全局错类干预相对 clean 的最大空闲概率变化约 0.939。修复版三种干预中最大值为 8.35×10⁻⁷ 以内，二元 Geo 分别保持 46.16 和 48.62。上述证据限于同一输入视觉特征和同一份权重。
* 旧 mIoU 同仓库 Metric_mIoU 取并集非空的占用类。验证 GT 只有 14 类，v6_C 第二个种子只平均 15 类，其他 clean 行平均 16 类。另报缺失类计零的固定 17 类和仅 GT 出现类。三种口径均公开，不能仅挑有利版本。v6.1 对 v6_C 的原口径变化在两个种子方向相反。
* v6.1 保留四层 156 通道及单 64 维解码器，加入融合累加、视觉锚点软 CE、可见 VRU 局部目标。组合实验未隔离两项监督，不能分别归因。两种子同权重关闭融合的 clean mIoU 不变，峰值 367.3 MiB，开启后 368.3 MiB。历史跨结构对比不足以支持融合独省 140 MiB 或通道压缩单独导致精度下降。

## 效率

单帧六相机，FP32，TF32 关闭。从缓存特征到 logits，包含历史重采样，剔除主干、离线分割、拷贝、视锥构建、评分和上一帧 logits。每帧同步，前 5 帧不计入中位耗时，取 81 帧最高 allocated 显存。每行先按种子统计再取两种子均值。

| 方案 | 原峰值 MiB | 优化后两次 MiB | 原耗时 ms | 优化后两次 ms |
|---|---:|---:|---:|---:|
| v6_C | 368.4 | 260.7 / 261.0 | 11.16 | 10.53 / 11.08 |
| 修复 v7 | 269.9 | 186.8 / 186.9 | 11.21 | 11.25 / 11.47 |
| v6.1 | 368.3 | 261.7 / 261.0 | 11.01 | 11.34 / 11.47 |

按图像格预计算与深度无关的能量，空间融合临时量在解码前释放，无梯度时原位加入 Taylor 残差。两次回放同一权重，每份 51,840,000 个体素最多改变 5 个预测，mIoU 最大差 0.00000128 点。CUDA 累加没有逐位确定性。显存下降可复测，延迟没有稳定下降，尚无训练显存收益证据。

## 复跑

在 WSL 仓库根目录下执行。外部 FP16 缓存 `index_v1.pt` 的 SHA256 为 `fee69397553584cbdcd6d11a3c121fec19755a553afe52dbebceade17e141046`，路径可用 `--cache` 覆盖。下例使用新目录。原始权重位于本机 `work_dirs/v7_audit1` 和 `work_dirs/v61_pair`。复跑优化前的推理需使用 `38ed850` 的模型文件，报告工具可用当前版。严格重训对照按上方对应提交，优化后浮点归约顺序可能变化。

```bash
export PYTHONPATH="$PWD" PYTHONHASHSEED=0
py=/home/azure/miniconda3/envs/avnl/bin/python
"$py" -m pytest -q tests/test_priorocc_{v4,v6,v7}.py
"$py" -u tools/eval/eval_real_nuscenes_v7.py --variants Real_v7_coupled Real_PriorOcc_v7_Unified Real_PriorOcc_v6_C Real_PriorOcc_v61 --save-dir work_dirs/retrain --csv work_dirs/retrain.csv
"$py" tools/eval/audit_priorocc_v7.py work_dirs/retrain/*.pth --out work_dirs/replay
"$py" tools/eval/audit_priorocc_v7.py work_dirs/retrain/Real_PriorOcc_v61_*.pth --out work_dirs/unfused --clean-only --lift unfused
"$py" tools/eval/report_priorocc_v7.py work_dirs/replay work_dirs/unfused --out work_dirs/report
```

## 下一步与租机条件

沿 E→F→G 改善语义证据在高度和深度上的归属。保留视觉深度隔离，先在修复 v7 上查明行人及稀有类别的失败原因。对照分母固定后仍要提升，另加种子、留场景交叉验证，并排查预训练权重和伪标签的来源重叠。代码层面需另建配置接通正式检测器，确认推理时先验来源可用、真实输入尺寸训练反传、混合精度、存取权重、续训及验证一致，实测资源余量。当前无完整 trainval、4090 或真实 4D 验证。不得把仅本地探针的收益外推到租机训练。

### 新的探索性对照

修复版 v7 两种子分别将 21930 个可见行人体素中的 12980、12913 判为空闲。先验缺失、前背景错配、类别失衡都可能导致这一现象，不能从混淆矩阵直接区分。保持修复 v7 推理图、参数、训练预算和两种子。W 只改占用 CE，训练集可见占用类别按相对平均频次的负 1/3 次方加权，限制在 0.6 到 3 并归一化，空闲权重为 1。J 在 W 上增加 0.2 倍射线归属损失。对每个有效图像格与类别组合，将 3D 可见同类体素覆盖的所有深度 bin 视为可接受集合，监督其联合概率总量。只使用训练时原始 2D 先验与 3D 可见 GT 一致的支持。优先查 J 对 W 的 clean mIoU 与固定分母、行人召回及 Geo，同时对照原 v7 修复版。存在退化则保留记录，不替换默认模型。

### v7.1 结果与原图训练检查

训练 `e46ae7f`，回放和原图测试 `57ad5f7`。三组从头重训，采用显存优化后的代码。两种子、两场景、每组 150129 参数，主表沿用联合 argmax。局部漏检把三类 VRU 先验移给道路，操作覆盖整个验证序列。

| 方案 | clean mIoU | 固定 17 | GT 14 | Geo | 行人 IoU | 行人精确率 / 召回 | 行人判空 | 漏检时行人 | 错类 mIoU | 关先验 mIoU | ms / MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 修复 v7 | 12.656 | 11.912 | 14.465 | 46.90 | 8.25 | 33.53 / 9.88 | 58.93 | 2.76 | 9.68 | 11.31 | 11.60 / 185.5 |
| W | 12.753 | 12.003 | 14.575 | 46.93 | 12.40 | 22.46 / 21.78 | 53.45 | 6.27 | 8.99 | 10.64 | 11.48 / 185.9 |
| J | 12.307 | 11.939 | 14.497 | 47.73 | 12.60 | 19.95 / 25.51 | 53.28 | 10.64 | 9.90 | 10.58 | 11.59 / 193.1 |

J 对 W 在两个种子、两个验证场景的四组局部漏检对照里，行人 IoU 都更好。正常输入下，行人精确率下降，固定 17 类 mIoU 两种子分别变化 +0.111 和 −0.239。原口径下 J 的种子 0 参与平均的类别从 16 变为 17。不能将局部收益当整体提升。[逐帧计数](../experiment_reports/v71_joint/counts.csv.gz) 和 [分场景指标及权重摘要](../experiment_reports/v71_joint/metrics.csv) 已存档。

使用 J 种子 0 与原始 R50+FPN，在 scene-0061 前两帧检查一次 AdamW 更新。6×256×704 当前帧主干可训练，历史帧停止梯度，外部二维先验离线，几何和损失 FP32。缓存比较用 eval 模式 BF16 主干，当前样本相对误差为零。切到 train 后两种精度均通过有限梯度、关键参数非零梯度和更新检查。总计 25035185 参数，峰值 allocated 分别为 [BF16 主干 1730 MiB](../experiment_reports/v71_joint/step_bf16.json) 和 [FP32 主干 2539 MiB](../experiment_reports/v71_joint/step_fp32.json)。此检查只覆盖一对输入，不能推算正式训练吞吐与内存上限。

全仓测试曾暴露 shell 换行和稠密 / 分块投影舍入差异，已在 `2364c2b` 修复。`1e6c574` 延后可选 CUDA 扩展加载，并为旧 PyTorch 提供分组最大值回退。WSL 的 flash 环境通过外部 MMDetection3D 源码构建正式 v4 CPU 模型（52934224 参数），并跑通小张量 v6/v7 前后向。avnl 环境用于本页 PyTorch 实验，不能据此确认 MMCV 的完整训练环境。正式 v4 配置指定的 `released_ckpts/final-p1-depth_phase2_ep10_ema.pth` 本机缺失。v7 尚未接入正式 4D 检测器。

```bash
"$py" -u tools/eval/eval_real_nuscenes_v7.py --variants Real_v7_weighted Real_v7_joint Real_PriorOcc_v7_Unified --save-dir work_dirs/j --csv work_dirs/j.csv
"$py" tools/eval/audit_priorocc_v7.py work_dirs/j/*.pth --out work_dirs/j_audit
"$py" tools/eval/report_priorocc_v7.py work_dirs/j_audit --out work_dirs/j_report
"$py" tools/eval/check_priorocc_v7_images.py work_dirs/j/Real_v7_joint_0.pth --bf16-encoder
"$py" tools/eval/check_priorocc_v7_images.py work_dirs/j/Real_v7_joint_0.pth
```

### 输入协议核验

* [输入核验记录](../experiment_reports/v71_joint/input_audit.json) 中 404 帧 × 6 路相机的本地 PNG 重新池化为 FP16，与缓存逐元素相等。类别 8 和 9 分别出现于 1734 和 246 张图。仓库 `7658b33` 把原本映射到交通锥的交通灯、标牌和映射到拖车的列车改为忽略。现有 PNG 与当前生成器的输出类别不相容，缺少原始生成记录，不能断言每张标签的来源。禁止用 Occ3D 验证 GT 代替伪标签。可用 `--drop-unmapped` 做孤立干预，不可将其视为重新生成了标签。
* 原缓存把相机时刻的传感器外参直接当作 LiDAR 时刻外参。相机相对 LiDAR 的时差中位数 −25.40 ms，换算到 LiDAR 时刻后相机原点位移中位数 0.081 m、P90 0.361 m、最大 0.652 m，185 个视图超过 0.4 m。重新投影同时修正 PIL 像素中心，1706496 个深度格中 228972 个变化超过 0.25 m，含有效性变化。静态自车位姿补偿无法消除独立物体运动。此项测量没有证明最终 mIoU 改善。
* 上文所有训练保持原协议。另存的 `work_dirs/mini_aligned.pt` 只更改相机位姿、内参和深度监督。使用 `--cache` 时所有对照、训练和评测均应相同。正式训练前需核实实际 GT 参考时刻、图像增广、预训练来源及先验类别定义。

```bash
"$py" tools/eval/audit_priorocc_mini_inputs.py --align --out work_dirs/aligned_new.pt --json work_dirs/aligned_new.json
```
