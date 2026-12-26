# v9.8 → v10 · 把教师留在训练阶段

[交互架构图](priorocc_architecture.html) · [v9.7 对照与成本](priorocc_v97_handoff.md) · [主交接 §7.1](priorocc_4d_handoff_2026-12-25.md)

PriorOcc 前作已发布。续作保留二维语义先验前置和三个问题。用户希望得到高效且有竞争力的架构，倾向部署时不用 SegFormer，明确允许按实测取舍。优先用已有六路分割图作训练期教师。不要把已经算好的标签当作免费在线输入。

## 先看双输入能提供什么

[汇总](../experiment_reports/v98_joint/paired.csv) · [按种子与场景](../experiment_reports/v98_joint/scene_seed.csv) · [留一场景](../experiment_reports/v98_joint/leave_one_out.csv) · [类别](../experiment_reports/v98_iou.csv) · [距离与先验干预](../experiment_reports/v98_ranges_summary.csv) · [几何分解](../experiment_reports/v98_geometry_change/summary.csv)

沿用相同 6 个训练场景，4 个反复使用的开发场景，冻结图像编码器，种子 0 和 1 各训练 6 轮再拟合时序读出。每个模型每个种子用同一套权重评估 162 帧当前 3D 和 138 个锚点的四步 4D，固定 17 类分母。下面是 fixed_flux。开发集很小，不能据此给出 SOTA 或租机结论。

| 模型 | 当前 | 0.5 秒 | 1 秒 | 1.5 秒 | 2 秒 | 未来均值 | 几何 当前 / 未来 | 行人 当前 / 未来 | 动态八类未来 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v90_early 只读 RGB | 14.198 | 13.170 | 12.334 | 11.672 | 11.194 | 12.092 | 53.092 / 52.316 | 16.124 / 10.446 | 6.871 |
| v97_prior 外部分割比例 | 14.844 | 13.742 | 12.764 | 12.032 | 11.497 | 12.509 | 52.714 / 51.937 | 17.315 / 11.161 | 7.171 |
| v98_layout 再加格内位置 | 14.970 | 13.856 | 12.893 | 12.090 | 11.570 | 12.602 | 52.795 / 51.960 | 17.121 / 11.052 | 7.009 |
| v98_norm 分组归一化 | 14.638 | 13.579 | 12.686 | 11.998 | 11.482 | 12.436 | 52.596 / 51.729 | 16.637 / 10.817 | 6.827 |
| v98_combined 同时用两项 | 14.412 | 13.390 | 12.512 | 11.804 | 11.300 | 12.251 | 52.235 / 51.387 | 17.067 / 11.165 | 6.618 |

v9.8 把图像格里的各类中心偏移与邻近射线的深度概率变化做点积，增加两个低秩分量，直接影响「哪个类别在什么距离」。同 v9.7 都有 150111 个空间模块参数。只在训练时改变损失无法直接证明格内位置有用，因此固定权重再分别清零和翻转偏移。

- 平均比 v97_prior 多 0.126 / 0.093 个点。两个种子的未来变化分别为 +0.229 和 −0.042。每次排除一个开发场景重算，两种子均值变化为 +0.040 至 +0.137。行人和动态类别回落。
- 保留类别比例而清零位置，当前和未来分别掉 0.055 / 0.033。反向位置掉 0.109 / 0.059。移除整个外部输入掉 1.188 / 0.942。误把行人、自行车和摩托车当道路，行人从 17.121 / 11.052 降到 16.164 / 10.382。位置确有影响，但大部分外部输入的作用仍来自类别比例。
- 未来均值由无历史 12.330 到 dual 12.508，再到 fixed_flux 12.602。历史有价值，不能因只讨论教师而拿掉。2 秒汽车进入区与离开区的预测率为 7.09% / 26.10%，行人为 13.15% / 6.67%。离开区仍有残影。
- v98_layout 在本机 RTX 5060 上，已备好 RGB 与先验的模型部分中位 23.58 ms，p90 24.52 ms，峰值 allocated 314.8 MiB。v98_norm 与 combined 中位 24.30 和 24.87 ms。时延只测种子 0。完整链路另见 v9.7，RGB 为 66.97 ms，在线 SegFormer-B2 加模型为 183.30 ms。不能把模型时间当在线总开销，也不能把在线教师的精度等同于 PNG 结果。

## v10 的三问和训练方案

1. **是什么**。共享编码器的 256 通道特征经 1×1 卷积得到六张 17 类语义图，每张 16×44。只多 4369 个参数。原 64 通道上下文分类头仍用可见首表面监督。新增头和原头都能接收三维误差。先验图是粗分辨率的类别分布，尚未复刻高分辨率分割的全部边界。
2. **在哪里**。新头输出 q 与原分类 p 的重叠系数 a 为各类别 √(p q) 的和，先验融合后与 p + a q 成比例，进入类别与距离的联合分配、配对损失和空间抬升。保留视觉深度边缘分布。当前 v10 不需要外部位置数据。
3. **空间如何变化**。高度分层、共享空间网络、前一帧三维概率和过去两段自车运动同时服务当前与未来四步。没有使用未来位姿。

三组的网络、初始化、优化和监督权重相同。只改变新增头学习的目标，分别是 surface 用可见首表面分布 s，prior 用离线 SegFormer 的分割图直方图 q，repair 在可见位置用归一化的 s + √(s q)，无表面时回退 q。被教师漏掉的可见类别保留正质量。既无表面也无教师时忽略。PNG 来自离散标签，没有教师的原始置信度，不能称为原始 logits 蒸馏。训练无需同时加载老师和学生。外部图不参与测试，部署只需 RGB、标定与已有时序信息。

## 运行与接续

在仓库根目录已有 avnl 环境执行，设置 PYTHONPATH 为仓库根目录及 PYTHONHASHSEED=0。下列命令按依赖执行，输出目录已有时不要重跑。断点用 --start 指定首个没有产生输出的阶段并另给 --log，先用 --list 确认。不要覆盖已存档报告。

```bash
python tools/eval/run_v95.py --experiment v98
python tools/eval/audit_geometry_change.py experiment_reports/v97_prior/fixed_flux experiment_reports/v98_layout/fixed_flux experiment_reports/v98_norm/fixed_flux experiment_reports/v98_combined/fixed_flux --out experiment_reports/v98_geometry_change
python tools/eval/report_prior_ranges.py experiment_reports/v97_prior_ranges.csv experiment_reports/v98_layout_ranges.csv experiment_reports/v98_norm_ranges.csv experiment_reports/v98_combined_ranges.csv --base Real_v97_prior --out experiment_reports/v98_ranges_summary.csv
python tools/eval/run_v95.py --experiment v100
python tools/eval/audit_camera_transfer.py work_dirs/v90_spatial/Real_v90_early_0.pth work_dirs/v90_spatial/Real_v90_early_1.pth work_dirs/v100_geometry/Real_v100_surface_0.pth work_dirs/v100_geometry/Real_v100_surface_1.pth work_dirs/v100_geometry/Real_v100_prior_0.pth work_dirs/v100_geometry/Real_v100_prior_1.pth work_dirs/v100_geometry/Real_v100_repair_0.pth work_dirs/v100_geometry/Real_v100_repair_1.pth --out experiment_reports/v100_camera_transfer.csv
python tools/eval/run_v100_checks.py
```

20:34:39 已启动 v100，单 GPU 会话 89364，先看 work_dirs/v100_run.log 与进程。若仍在运行，勿再起同卡进程。训练后自动接时序、RGB、运动、统计、纯 RGB 部署一致性、端到端计时与 CUDA 回归。相机图诊断单独在 CPU 跑，所有候选先预测，随后才读取教师与可见表面来计分。投影标签只是几何代理。补充队列检查切断先验、跨相机错位、类别扰动、真实一步反传、拟合推理决策、B2 与 B4 及恢复。补充队列没有启动在线 SegFormer 的阶段。

## 第一轮空间结果

20:41 完成 6 次空间训练，耗时 387 秒。仅单帧空间头、尚未进行时序读出时，[v10 三组](../experiment_reports/v100_geometry_train.csv) 对 [同阶段 v90_early](../experiment_reports/v90_spatial_train.csv) 暂无整体优势。这里的统计按该脚本的非空并集类别取平均，最终比较统一使用 fixed_flux 的固定 17 类结果。

| 新增头的目标 | 种子 0 | 种子 1 | 均值 | 行人均值 |
|---|---:|---:|---:|---:|
| v9.0 无新增头 | 13.932 | 13.840 | 13.886 | 16.525 |
| 可见表面 | 13.757 | 13.408 | 13.583 | 15.850 |
| 离线教师 | 13.811 | 13.242 | 13.527 | 16.700 |
| 可见表面纠错 | 13.865 | 13.314 | 13.590 | 15.580 |

[先验图诊断](../experiment_reports/v100_camera_transfer.csv)覆盖 162 帧。每个图像格取四个子射线的可见首表面类别，在教师和表面都有有效标签的 475255 个图像格中，检查预测第一类能否命中任一可见类别。该指标不等于二维分割 mIoU，也不能当作绝对真值。教师 PNG 的命中率为 72.26%，原 v9.0 分类头为 64.56%。新头只学教师时为 58.29%，纠错后为 63.12%，只学表面为 63.73%。教师未命中时，纠错把新头恢复可见类别的比例从 21.04% 提高到 33.95%，仍低于只学表面的 34.88%。融合后对应三组命中率为 64.81%、64.98%、64.93%。

冻结图像特征上新增的线性头没有充分学到教师相对原头的优势。下一步优先开展同一权重下清零先验、错位与类别破坏，保留原分类头。在这些诊断前不要因某个种子或单项收益升级主线。后续结构假设是用共享编码器较早、分辨率较高的特征预测子格语义图，把空间细节与联合分配联系起来。与相同容量、只用可见表面和聚合后再预测两个对照比较。避免重复堆叠同尺度分类头。

当前阻塞包括独立验证数据不足，正式检测器集成和训练恢复尚未完成，需确认动态残影和几何误报能否同时改善。不要租服务器。
