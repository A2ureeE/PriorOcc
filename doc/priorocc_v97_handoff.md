# v9.7 · 保留六路图像与六张先验图

承接 [v9.5 和 v9.6](priorocc_v95_handoff.md)。[交互图](priorocc_architecture.html) 选择「v9.7 仅前向融合」可查看 **v97_prior**。让二维分类头用可见表面学习，同时让外部语义图参与空间分配。这个版本的目标是同时回答图像中的物体是什么、在什么距离，以及如何用相邻两帧判断当前与未来。没有启动付费训练。后续见 [v10 自预测先验](priorocc_v100_handoff.md)。

## 直接参与前向和仅用作监督的收益不同

[两种子完整结果](../experiment_reports/v97_joint/paired.csv) · [逐种子及场景](../experiment_reports/v97_joint/scene_seed.csv) · [留一场景](../experiment_reports/v97_joint/leave_one_out.csv) · [逐类分解](../experiment_reports/v97_iou.csv)。

同一套预训练 R50 和特征金字塔，冻结特征，6 轮空间训练，随后拟合时序读出。各 150111 个空间参数，种子 0、1。沿用固定 17 类分母，当前 162 帧，未来每步 138 个锚点。每个种子当前与未来共用一份权重。表中均为 fixed_flux，外部前向使用已生成 PNG，未把 BF16 在线分割精度当成已有 PNG 的精度。

| 配置 | 2D 分类监督 | 外部输入 | 当前 | 0.5 s | 1 s | 1.5 s | 2 s | 未来均值 | 几何 当前 / 未来 | 行人 当前 / 未来 | 动态八类 未来 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v90_early | 首表面 | 无 | 14.198 | 13.170 | 12.334 | 11.672 | 11.194 | 12.092 | 53.092 / 52.316 | 16.124 / 10.446 | 6.871 |
| supervise | PNG | 无 | 13.791 | 12.948 | 12.142 | 11.444 | 11.033 | 11.892 | 53.160 / 52.418 | 15.940 / 10.756 | 6.393 |
| prior | 首表面 | 有 | 14.844 | 13.742 | 12.764 | 12.032 | 11.497 | 12.509 | 52.714 / 51.937 | 17.315 / 11.161 | 7.171 |
| both | PNG | 有 | 14.825 | 13.698 | 12.790 | 12.067 | 11.526 | 12.520 | 52.386 / 51.469 | 15.814 / 10.312 | 7.043 |

* prior 的两种子 3D 分别为 15.234、14.455，未来 12.822、12.196。相对 early 的未来增益分别为 +0.739、+0.094，第二个种子的 1.5 和 2 秒反而退步。综合未来增益按未舍入数值算为 0.4165 点左右。排除任意一个开发场景后，两种子当前增益在 +0.564 至 +0.974，未来 +0.376 至 +0.485，未来行人 +0.299 至 +1.405。该检查不能替代新场景。
* both 相比 prior 未来高约 0.012，几何和行人偏低，种子差异远大于此，暂不优先。supervise 的 3D / 4D 总体均低于 early。v9.7 用外部图替换的只有二维分类监督，v8.6 对照还涉及联合支持目标，不可直接混合。
* 同一 prior 空间模型的 current、dual、fixed_flux 未来为 12.231、12.413、12.509。current 仍用历史位姿，dual 加上一帧图像预测，fixed_flux 再以时序变化判断非空类别。训练的路由不同。移动汽车进入位置召回从 early 的 6.00% 到 prior 的 7.21%，旧位置残留 22.64% → 27.65%。行人分别为 10.03% → 12.58% 和 4.09% → 6.54%。同样口径，supervise 汽车 7.35% / 28.64%、行人 9.30% / 3.88%，both 汽车 7.33% / 29.08%、行人 12.43% / 6.14%。[运动统计](../experiment_reports/v97_prior_motion/motion.csv)。
* [几何分解](../experiment_reports/v97_geometry_change/summary.csv) 给出 prior 当前漏检减少的贡献 +0.298、误报增加的贡献 −0.676，未来分别 +0.126 与 −0.505。both 的未来误报贡献进一步降到 −0.981。[类别计数](../experiment_reports/v97_geometry_change/classes.csv) 中 prior 当前预测为人造物的空地误报比 early 多 92741，植被少 66574，公共汽车多 20765。统计量来自边际计数，无法直接证明是哪几个体素改变了类别。

## 先验带来的收益集中在哪里

[同权重分区与干预](../experiment_reports/v97_ranges_summary.csv)。按目标帧自车 XY 距离划分，预测不使用未来位姿。区域内独立计算固定 17 类 mIoU，三块的 mIoU 不相加。脚本检查每个区域 GT 类别数、权重、锚点，以及分区计数和是否匹配。单位为百分点。

| 对照 | 当前 | 未来 | 行人当前 | 行人未来 |
|---|---:|---:|---:|---:|
| prior 相对 early，20 米内 | +1.310 | +0.773 | +0.858 | +0.781 |
| prior 相对 early，20 至 40 米 | +0.264 | +0.225 | +1.019 | +0.219 |
| prior 相对 early，40 米及以上 | −0.161 | −0.133 | 0.000 | +0.042 |
| prior 原样 | 14.844 | 12.509 | 17.315 | 11.161 |
| prior 关闭先验 | 13.818 | 11.684 | 16.654 | 10.780 |
| prior 行人和两轮车转为道路 | 14.686 | 12.387 | 16.503 | 10.650 |
| prior 类别整体循环错位 | 13.331 | 11.363 | 16.341 | 10.273 |

40 米以上仅包括方形区域的四角，当前只有 261 个可见行人体素。不能推断改善了真正远距离识别。行人、摩托车局部变好，自行车仍弱，路锥接近 0。关闭外部图后低于从头训练的 RGB 对照。缺失时回退为内部图只保证计算路径可用，未保证精度恢复。后续需要加强对错误先验的纠正和独立视觉证据，而不是直接放大类别偏置。

## 实测成本

本机 RTX 5060 8 GB，单组种子 0。原有实图计时不含 JPEG 解码或先验准备，预热后 151 帧，prior / supervise / both 的中位分别 23.71 / 22.39 / 23.85 ms，P90 分别 25.02 / 24.49 / 25.91 ms，峰值分配 305.90 / 305.64 / 306.20 MiB。独立[相机清单](../experiment_reports/v97_manifest.json) 的同一训练帧，六个权重和缓存各 640000 个标签全等。

新端到端计时对六个训练场景各读同一段连续 8 帧，前两帧预热。36 个整帧，每帧同时读六张 JPEG，在线分割与占用共用解码结果。计入图像预处理、拷贝、标定投影、先验和预测五个时刻，结束于 GPU 标签就绪。核对哈希及拷回不计时。每个配置独立进程，无跨帧流水线。

| 从 JPEG 到五份标签 | 中位 ms | P90 ms | 峰值分配 / 预留 MiB |
|---|---:|---:|---:|
| [RGB 对照](../experiment_reports/v97_end_rgb.json) | 66.97 | 73.16 | 303.39 / 526 |
| [prior 读取预聚合直方图](../experiment_reports/v97_end_mmap.json) | 60.90 | 64.24 | 304.50 / 524 |
| [prior 读取 PNG](../experiment_reports/v97_end_png.json) | 76.13 | 82.75 | 304.50 / 524 |
| [prior 在线 B2 BF16](../experiment_reports/v97_end_online.json) | 183.30 | 192.57 | 3391.38 / 3704 |

单轮顺序测试存在文件缓存和机器负载偏差，不能解读为多输入更快。线上分割明显更贵。预存图和缓存输入已逐帧核对，网络输出整段哈希不同，需补充逐体素差异与同输入重复执行的对照。在线先验相对已有 PNG 的每格 17 类平均 L1 距离约 0.00537；尚未证明 BF16 实时生成和已存图语义精度相同。不能把离线模型的 mIoU 与线上推理时延配成同一个模型运行结果。

## 复跑与接续

v9.7 的完整运行和成本命令在[上次交接末尾](priorocc_v95_handoff.md)。以下使用相同 WSL 环境与未写入的目标位置。

```bash
"$py" tools/eval/audit_geometry_change.py experiment_reports/v90_early/fixed_flux experiment_reports/v97_prior/fixed_flux experiment_reports/v97_supervise/fixed_flux experiment_reports/v97_both/fixed_flux --out experiment_reports/v97_geometry_change
"$py" tools/eval/report_prior_ranges.py experiment_reports/v97_baseline_ranges.csv experiment_reports/v97_prior_ranges.csv experiment_reports/v97_supervise_ranges.csv experiment_reports/v97_both_ranges.csv --base Real_v90_early --out experiment_reports/v97_ranges_summary.csv
CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 "$flash" tools/eval/check_student_dataset.py --prior-usage both --use-prior-layout --layout-cache work_dirs/v98_inputs.json --reference-python "$py" --out experiment_reports/v98_dataset_layout.json
```

2026-12-26 20:18:45 +08:00 已启动 tools/eval/run_v95.py --experiment v98，会话 88458，先核对 work_dirs/v98_run.log、WSL 进程与 GPU，不重复启动。v98_layout 在 v97_prior 上增加格内重心与深度变化配对，v98_norm 只做柱内两组归一化，v98_combined 两者都用。完整流程含两种子、时序、实图、运动、清单及干预。保持 v97_prior 为主对照。注册数据集已加入 use_prior_layout 接口，全部 404 帧 2424 张 PNG 的 51 通道逐 token 哈希与缓存一致。[核验记录](../experiment_reports/v98_dataset_layout.json)。额外两个坐标只属于输入，前置分类监督仍为 17 类。正式检测器训练与独立场景仍未通过。
