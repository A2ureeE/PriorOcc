# v10.1 · 在抬升前分清格内类别和距离

承接 [v10](priorocc_v100_handoff.md)。前作 PriorOcc 的核心保留二维先验前置。本实验仍让模型在推理时自己预测先验图。外部 SegFormer 只提供离线训练标签。模型不读开发帧的外部分割。实验依据是 v9.8 证明格内位置具有小幅影响，但依赖外部图，v10 在单一低分辨率特征上学习教师未达到原 RGB 基线。

## 三问和可证伪的假设

1. **是什么**。从同一次 R50 前向中，读取 layer3 和 layer4 首个残差块下采样前的激活，分别为 256×32×88 和 512×16×44。两个 1×1 投影输出 32 通道，粗尺度双线性上采样后相加，经分组归一化和 SiLU，逐相机生成 17 类的 32×88 先验图。原上下文分类头仍用可见三维表面监督。每张图的四个子格按左上、左下、右上、右下排列。
2. **在哪里**。同一组特征还为每个深度档预测四个子格的归属概率。类别分布的均值与原分类头按一致性融合。额外的配对项为各子格类别分数与该深度归属概率偏离 1/4 的乘积之和，即 W(d,c) = Σq [P(q|d) − 1/4] Z(q,c)。这个项加在原有低秩类别与深度相互作用中，不改变深度概率和选档条件。四个系数和为零，用三个正交对比项即可无损表示该乘积，沿用已有的稀疏投影。各子格相同或归属均匀时，额外配对项严格为零。训练用可见首命中深度教归属，用不同类别、不同距离的子射线对惩罚错配。没有使用未来帧预测语义先验。
3. **空间如何组织和变化**。共享空间网络接收视觉、四层高度与类别证据。沿用前一帧三维概率和两段已有自车运动。每个种子只训练一次空间网络，随后拟合 current、dual、flux，组合 fixed_flux。3D 全 162 帧，4D 每步 138 个锚点，0.5 秒至 2 秒。对照 v90_early、v96_both、v100_repair 和需要外部输入的 v98_layout。只看 mini 不足以讨论 SOTA。

[方法代码](../projects/mmdet3d_plugin/models/model_utils/priorocc_subcell.py) · [训练与集成](../tools/eval/eval_real_nuscenes_v7.py) · [独立测试](../tests/test_priorocc_scales.py)

三组空间网络各 178128 个参数，图像主干和时序头另计。对照共享权重初始化、样本及训练预算，均保留原可见表面分类与深度监督。先验头和深度归属头都由三维网络的任务损失或辅助监督更新。

| 变体 | 新增类别图的学习目标 | 使用配对项 |
|---|---|---|
| surface | 可见子射线首表面 | 是 |
| pooled | 首表面与离线教师 | 否，消融保留同样的归属监督与参数 |
| assign | 首表面与离线教师 | 是 |

没有可见占用标签时取可用的教师分布。有标签时按教师在该可见类别上分配的质量加权补充教师分布，完全冲突时保留表面。教师从整数 PNG 按 8×8 区域计数，剔除旧映射中的 8、9 类。零标签不构成负样本。assign 对 pooled 检验配对项，assign 对 surface 检验教师。后续同一权重清零或反转配对、清空先验、错置视角和类别，并在相同被保留的深度对上评估配对排序。推理端检查原始六图和缓存重放，核算完整链路，不能把缓存提前提取当成零开销。

## 已经验证

- [共享特征](../experiment_reports/v101_extraction.json) 来自 404 帧。所有帧的 FPN 与旧缓存相对误差最大值 0。在一帧训练、一帧开发样本上，读取中间激活前后的 FPN 完全相同。5.24 GB BF16 中间激活仅为本机冻结主干筛选缓存，部署按帧计算。提取连同 242 帧标签处理用时 45.29 秒，不含首次教师分割生成。
- [注册数据集](../experiment_reports/v101_dataset.json) 在 flash 的真实 MMDetection3D 注册环境和 CPU 上核对。所有 242 个训练帧、1452 幅相机图的未过滤 8×8 计数逐帧 SHA256 相同。训练批次包含当前帧子格标签，开发批次在禁止调用教师和占用标签读取器的条件下通过。两个不同场景拼批，10 组占用与可见掩码完全匹配。
- 单真实帧 CPU 测试得到 1138 对不同距离、不同类别的子射线，归属头梯度范数 0.05594。数学测试核验正交分解与显式乘积的结果、梯度和象限顺序。此项不能证明 mIoU 提升。

## 运行和后续

仓库根目录 WSL Ubuntu-22.04，avnl 为本机 CUDA 环境。已有同名输出时先看日志与真实进程，不得重复启动。--list 仅列命令，断点从没有产生输出的任务 --start 加新 --log 继续。先完成 v100_checks 的末尾三组时序真实重放和运动分析，再顺序启动 v101。相机图审计在 6 份空间权重写完后用单线程 CPU 跑。

```bash
export PYTHONPATH="$PWD" PYTHONHASHSEED=0
avnl=/home/azure/miniconda3/envs/avnl/bin/python
flash=/home/azure/miniconda3/envs/flash/bin/python
# 以下两条已经完成，不要重复执行
"$avnl" tools/eval/prepare_prior_scales.py
CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 "$flash" tools/eval/check_student_dataset.py --prior-usage subcell --layout-cache work_dirs/v101_inputs.json --reference-python /home/azure/miniconda3/envs/avnl/bin/python --out experiment_reports/v101_dataset.json
# 单 GPU 主队列
"$avnl" tools/eval/run_v95.py --experiment v101
# 独立 CPU 诊断
CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 "$avnl" tools/eval/audit_camera_transfer.py work_dirs/v90_spatial/Real_v90_early_0.pth work_dirs/v90_spatial/Real_v90_early_1.pth work_dirs/v101_geometry/Real_v101_surface_0.pth work_dirs/v101_geometry/Real_v101_surface_1.pth work_dirs/v101_geometry/Real_v101_pooled_0.pth work_dirs/v101_geometry/Real_v101_pooled_1.pth work_dirs/v101_geometry/Real_v101_assign_0.pth work_dirs/v101_geometry/Real_v101_assign_1.pth --features work_dirs/v101_rgb.json --out experiment_reports/v101_camera_transfer.csv
```

本轮分别由 verification、innovation、detector 并行复核实现、探索运动处理、核验真实批数据接口。主线程负责检查结果并按明确路径本地提交。尚无正式训练建议。
