# PriorOcc v9.3 至 v9.4 研究交接

沿 [上轮语义配对与训练资源验证](priorocc_v91_handoff.md) 继续。仍保留 v9.0 early + fixed_flux。四种子已复验当前和未来 mIoU 优势，但空间几何损失同样复现。反复用过的四个开发场景不能替代外部验证。**暂缓正式训练。**

## 四个种子能否复现

预先保留的种子 2 / 3 与旧的 0 / 1 分开跑。每一组都以相同种子各训练 6 轮 late 基线与 early，再拟合相同预算的 dual 和 flux 读出。新组额外拟合 current，使用同样的相机输入和过去位姿，但不给前一帧图像证据。另加训练时仅在早期注入前截断 51 通道柱语义输入梯度的 detach，嵌入本身、其他路径和原辅助监督继续训练。单元测试保证同权重下 detach 与 early 前向不变、嵌入权重梯度相同、上游深度卷积梯度不同。所有空间模型均 150,111 参数，推理图不增加分支。

[四种子配对结果](../experiment_reports/v93_four/paired.csv) 使用相同校准摘要、训练场景、162 帧当前及 138 个合法未来锚点，核对每帧可见 GT 各类计数后逐种子计算指标，再平均四个种子。[每个种子原始差值](../experiment_reports/v93_four/differences.csv)。均为百分点，四舍五入可能使差值相差 0.001。

| 指标 | v8.6 late | v9.0 early | 平均差 | 四种子差值范围 |
|---|---:|---:|---:|---:|
| 3D | 13.136 | 14.167 | +1.031 | +0.681 至 +1.461 |
| 0.5 秒 | 12.261 | 13.133 | +0.872 | +0.443 至 +1.341 |
| 1 秒 | 11.429 | 12.308 | +0.878 | +0.383 至 +1.328 |
| 1.5 秒 | 10.794 | 11.630 | +0.836 | +0.270 至 +1.303 |
| 2 秒 | 10.439 | 11.190 | +0.751 | +0.283 至 +1.190 |
| 4D 均值 | 11.231 | 12.065 | +0.834 | +0.345 至 +1.290 |
| 几何 3D | 53.418 | 52.956 | −0.463 | −0.728 至 −0.161 |
| 几何 4D | 52.757 | 52.161 | −0.596 | −0.899 至 +0.026 |
| 动态八类 4D | 5.905 | 6.873 | +0.969 | +0.009 至 +1.723 |
| 行人 4D | 9.391 | 9.759 | +0.368 | −2.090 至 +1.948 |

* 四个种子与四个场景的 16 组比较中，3D 有 14 组提升，4D 有 16 组。不同种子复用场景，这些不是独立的道路样本。场景 0553 贡献突出，去掉它重新合并后仍增加 0.575 / 0.507 点。逐一去掉四场景后，各种子在剩余三场景上汇总两项都为正。排除卡车后其余 16 类仍提高 0.714 / 0.548 点。[类别拆解](../experiment_reports/v93_four/classes.csv)。
* 早期注入使当前占用精确率从 67.33% 降至 65.29%，召回从 72.11% 增至 73.71%。未来占用精确率 66.47% → 64.69%，召回 71.89% → 72.93%。双方都判断为占用时，语义正确率从 63.18% / 61.74% 升到 64.30% / 62.77%。增加的假阳性值得优先处理。3D 自行车 0.202 → 0.153、锥桶 0.445 → 0.411，4D 摩托车 3.189 → 3.398。不能把总体收益外推到所有小类别。

## 梯度和历史分别贡献多少

[种子 2 和 3 的完整对照](../experiment_reports/v93_joint/paired.csv)。detach 只阻断指定早期路径，其他深度与语义路径仍可回传。

| 主干与读出 | 3D | 0.5 s | 1 s | 1.5 s | 2 s | 4D 均值 | 几何 3D / 4D | 行人 3D / 4D | 动态八类 4D |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| late fixed_flux | 13.065 | 12.203 | 11.426 | 10.802 | 10.451 | 11.220 | 53.523 / 52.853 | 14.609 / 9.845 | 6.009 |
| early fixed_flux | 14.136 | 13.095 | 12.281 | 11.588 | 11.187 | 12.038 | 52.819 / 52.007 | 14.152 / 9.072 | 6.875 |
| detach fixed_flux | 12.919 | 12.166 | 11.628 | 11.129 | 10.713 | 11.409 | 53.166 / 52.627 | 13.533 / 9.567 | 6.017 |
| early current | 13.913 | 12.839 | 12.013 | 11.352 | 10.947 | 11.788 | 52.721 / 51.700 | 14.079 / 8.793 | 6.760 |
| early dual | 13.971 | 12.916 | 12.225 | 11.558 | 11.134 | 11.958 | 52.819 / 52.007 | 14.105 / 8.768 | 6.850 |

* [去场景检查](../experiment_reports/v93_joint/leave_one_out.csv) 中 early 超过 detach 的差值始终为正，3D +0.996 至 +1.497，4D +0.492 至 +0.914。新种子中 early 的未来行人分数却低于 late，去场景后仍如此。需要保护前置分类与联合分配的梯度，同时控制空占误差。
* early 上 current → dual 使 3D 增加 0.058，4D 增加 0.170，去场景的 4D 收益 +0.132 至 +0.194。额外历史图像对未来更有用。两组独立拟合相应路由，并非同一时序权重的事后清零。2 秒移动汽车已腾空位置的同类残留 33.07% → 28.34%，进入召回 6.88% → 6.83%。行人残留 3.31% → 2.50%，进入召回 6.44% → 5.76%。[运动回放](../experiment_reports/v93_early_motion/motion.csv)。
* 同一新组的 fixed_flux 移动汽车进入召回 / 腾空残留分别为 late 6.71% / 24.84%、early 6.99% / 28.33%、detach 6.58% / 20.79%。行人分别为 5.96% / 2.60%、6.33% / 2.83%、7.26% / 2.72%。种子 2 在线 RGB 中位 / P90 毫秒与峰值 MiB，late 23.00 / 24.72、305.65，early 23.52 / 24.67、306.39，detach 23.49 / 24.97、305.80。early 的 current 约 22.42 ms 与 283 MiB，dual 约 22.04 ms 与 306 MiB。与上一版一样只量预热后具备完整历史的 151 帧，不含解码，单次测量不代表硬件极限。[六权重独立部署核对](../experiment_reports/v93_manifest.json) 在共同训练帧上每组 640,000 个标签完全一致。

## 实际注册数据集的评测入口

给 NuScenes4DOccForecastDataset.evaluate 增加显式选择的 joint_fixed17 指标。要求验证保留全部帧，filter_invalid_forecast=False、load_interval=1。独立重建三帧历史和四帧未来的合法性，核对锚点、时间、历史 token、未来 token 与标签路径。若预测提供 sample_token 则检查其顺序。支持迭代器，仅读当前与相邻真值，未来统一使用目标帧的相机可见掩码。不会事后选择最优预测模式。旧评估指标保留。

* [真值回放](../experiment_reports/v93_metric_echo.json) 通过真实注册类和项目的 forecast 构造函数。4 个场景在相机可见区域没有类别 5 的真值，空并集按零计，即使回放真值 mIoU 也只有 16/17 × 100 = 94.117647，几何 100。这里固定 17 类便于配对，不能直接与忽略空并集的数字比较。
* 用 avnl 环境的 v9.0 early 种子 0 真实权重与 fixed_flux 重新导出 162 份预测。只使用校准、RGB 特征和历史，不读取 GT 占用。再用 flash 环境的真实数据集类从原始 sample 和 scene 表重建排序与时间窗口，单独读 GT。得到 3D 14.313182、未来均值 12.082659，35 个当前和分步指标与原始路由评估最大绝对差 1.78×10⁻¹⁵。[校验记录](../experiment_reports/v93_metric_deployed.json)。此处是单种子部署评测对齐，不增加一个独立样本。
* 环境仍分离。avnl 的 PyTorch 2.7.0+cu128 可运行新学生和 Triton，但导入 mmdet3d 时旧 mmseg 与 MMCV 1.7.2 的版本检查冲突。flash 的 PyTorch 1.10.0+cu111、MMCV 1.5.3、mmdet 2.25.1、mmdet3d 1.0.0rc4 可运行数据集与评估，未安装 Triton。没有修改环境。此次只构造了评测所需的索引，使用空 pipeline，不等于注册检测器训练或图像管线已经打通。旧训练入口仍指向旧网络。正式接入需统一本机训练与检测器依赖、LIDAR_TOP 时刻对齐、半像素内参、跨场景历史边界、数据增强、调度和完整断点恢复。

## v9.4 分开检查柱内的均值和峰值

沿用 v9.2 的固定权重回放。柱内统一按深度质量加权的类别均值，可仅送入低高两行、仅送入高处峰值或同时送入两者，其他通道不变。全部重新计算历史。没有部署新网络。[同协议结果](../experiment_reports/v94_joint/paired.csv)。

| 被换成柱均值的输入 | 3D | 0.5 s | 1 s | 1.5 s | 2 s | 4D 均值 | 几何 3D / 4D | 行人 3D / 4D | 动态八类 4D |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 无 | 14.198 | 13.170 | 12.334 | 11.672 | 11.194 | 12.092 | 53.092 / 52.316 | 16.124 / 10.446 | 6.871 |
| 低高两行 | 13.148 | 12.278 | 11.568 | 10.929 | 10.404 | 11.295 | 52.388 / 51.614 | 12.853 / 8.387 | 6.171 |
| 峰值 | 13.292 | 12.383 | 11.621 | 11.052 | 10.613 | 11.417 | 52.925 / 52.332 | 14.766 / 9.458 | 5.911 |
| 都替换 | 12.500 | 11.768 | 11.094 | 10.539 | 10.081 | 10.870 | 52.298 / 51.667 | 11.555 / 7.394 | 5.626 |

两者都对当前、未来有贡献，对行人的影响以低高两行更明显。逐一排除场景后，保留两行、只扰动峰值比反过来处理的行人 4D 高 0.385 至 1.894 点，但整体名次可能翻转。不能把两类干预的差值相加作为预期训练增益。

[六个训练场景的标签覆盖](../experiment_reports/v94_sources/support.csv)。共 2,543,818 根包含可见非空标签的柱，其中 146,822 根含多个类别。取每根柱可见非空的最低与最高标签，仅 145,735 对类别不同，约 5.73%。行人出现的 7,979 根柱中有 1,776 对末端含行人，汽车为 65,599 中的 6,509。以低层类别 a、高层类别 b 计算 g(a)h(b) 与 g(b)h(a) 的大小。分母为全部类别不同的末端对，包含无抬升证据和打平。g 和 h 是前置嵌入实际读取的两层均值，不是最终类别分数。

[标签顺序检验](../experiment_reports/v94_sources/matching.csv) 使用种子 2 和 3。early 有 61.69% 的配对两行都有质量，49.64% 顺序正确、10.41% 相反，两行各自最高分都正确的仅 6.44%。含汽车的配对正确 28.41%、相反 28.54%。含行人的配对正确 46.73%、相反 14.44%。late 的总体正确 49.89%，detach 为 50.77%，与最终 mIoU 排名不同。多层柱内标签顺序值得进一步研究，需要区分标签、实际射线命中及物理层覆盖，不宜直接把所有末端对当成确定可学的对应。

## 复跑与进度

v9.3 六个模型的训练及完整时序回放命令在[上轮交接末尾](priorocc_v91_handoff.md)。新命令如下。在仓库根目录使用 WSL。先确认目标目录为空或改用新名称，保持权重、路由和输入缓存对应。已完成检测器评测入口、柱内干预和训练场景诊断，全量 559 项测试通过，5 个警告。

```bash
set -eu
export PYTHONPATH="$PWD" PYTHONHASHSEED=0
py=/home/azure/miniconda3/envs/avnl/bin/python
flash=/home/azure/miniconda3/envs/flash/bin/python
"$py" tools/eval/summarize_student_replication.py --out experiment_reports/v93_four
CUDA_VISIBLE_DEVICES=-1 "$flash" tools/eval/check_joint_entry.py --echo --out experiment_reports/v93_metric_echo.json
"$py" tools/eval/check_joint_entry.py --export
CUDA_VISIBLE_DEVICES=-1 "$flash" tools/eval/check_joint_entry.py --out experiment_reports/v93_metric_deployed.json
"$py" tools/eval/audit_live_pairing.py work_dirs/v90_spatial/Real_v90_early_0.pth work_dirs/v90_spatial/Real_v90_early_1.pth --paths experiment_reports/v90_early --out experiment_reports/v94_channels --probes column column_rows column_peak
"$py" tools/eval/report_priorocc_joint.py experiment_reports/v90_early experiment_reports/v92_pairing experiment_reports/v94_channels --out experiment_reports/v94_joint --leave-one-out
"$py" tools/eval/decompose_priorocc_iou.py experiment_reports/v94_channels/clean experiment_reports/v94_channels/column_rows experiment_reports/v94_channels/column_peak experiment_reports/v94_channels/column --out experiment_reports/v94_iou.csv
"$py" tools/eval/audit_column_sources.py work_dirs/v93_replication/Real_v86_surface_2.pth work_dirs/v93_replication/Real_v86_surface_3.pth work_dirs/v93_replication/Real_v90_early_2.pth work_dirs/v93_replication/Real_v90_early_3.pth work_dirs/v93_replication/Real_v93_detach_2.pth work_dirs/v93_replication/Real_v93_detach_3.pth --out experiment_reports/v94_sources
"$py" -m pytest -q tests --disable-warnings --tb=short
```

### v9.5 断点

2026-12-26 19:39:56 +08:00 已在本机启动单个顺序任务。两个新变体与 early 前向、权重形状和推理图相同，只增加训练监督。取最高非空条件对数概率减去空类 logit 做 sigmoid，对条件语义分数停止这项额外梯度，原有类别、联合深度、空间和回投损失继续训练。binary 优化二元占用 log-IoU。credit 按条件类别分布分配空占误差，对每个出现的类别分别优化软交并比。对照 v9.0 同种子 0 和 1，关注几何精确率与召回、行人、小类别及总体 3D / 4D。尚不能据此宣称改善。

* 日志 work_dirs/v95_run.log，空间权重 work_dirs/v95_geometry，进程由 tools/eval/run_v95.py 顺序调度。先查日志 BEGIN 和 END、WSL 进程与显卡，若仍在运行不要重复启动。脚本会在同一个进程中继续时序拟合、在线回放、运动评测、汇总和单帧部署核对。
* 完整命令为 `"$py" tools/eval/run_v95.py`。可用 `--list` 查看列表。若中断，先确认无进程和已完成的最后阶段，再用 `--start 阶段名 --log work_dirs/v95_resume.log` 续接首个尚未创建输出的阶段。部分写入的目录不要覆盖。训练中断只缺部分种子时使用新的目录补齐并校验分割、模型名和哈希。完成后核对 experiment_reports/v95_joint、v95_iou.csv、v95_manifest.json、各自 RGB 和 motion，再提交与交接。保留新旧学生及历史检查。
