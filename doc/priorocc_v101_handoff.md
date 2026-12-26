# v10.1 · 在抬升前分清格内类别和距离

承接 [v10](priorocc_v100_handoff.md)。前作 PriorOcc 的核心保留二维先验前置。本实验仍让模型在推理时自己预测先验图。外部 SegFormer 只提供离线训练标签。模型不读开发帧的外部分割。实验依据是 v9.8 证明格内位置具有小幅影响，但依赖外部图，v10 在单一低分辨率特征上学习教师未达到原 RGB 基线。

## 三问和可证伪的假设

**基线说明**。这里的主基线是 Real_v90_early + fixed_flux，纯 RGB 推理、前置语义、共享空间网络从入口利用语义，早于 v10 完成了 [四种子复验](../experiment_reports/v93_four/paired.csv)。主实验配种子 0/1，3D 与 4D 为 14.198 / 12.092。还必须超过 [v96_both](../experiment_reports/v98_joint/paired.csv) 这个更强纯 RGB 对照的 14.287 / 12.241，不能只挑较低基线。外部输入的 v98_layout 为 14.970 / 12.602，精度依赖预生成图，计时需另算分割。v100_repair 为 13.991 / 11.886，检验相对上一代教师学习是否改进。这几组都属于续作内部比较，不能当作已发表 PriorOcc 的原论文指标或公开榜单结果。以固定 17 类 mIoU 为准。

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

[独立审查](../experiment_reports/subcell_audit.json)核验了特征文件完整性与训练标签隔离。单线程 CPU 统计 720771 个有归属监督的图像格，仅 78962 个有不同类别和深度的配对。88.53% 只有一类，52.70% 只有一个深度。教师改变有表面监督的子格中约 9.58%，另补充 1276211 个只由教师监督的子格。新增监督使原表面证据在损失中的相对比例也发生变化。CPU 计得 250362 对，CUDA 训练 250360 对，净差 2，需逐索引定位。开发集第 5 类无真实体素。本轮额外保存空间头 miou17，不再仅报告非空并集均值。

**归因必须排除类别偏置**。若所有深度偏向同一象限，额外能量可能只给某个类别固定加分，配对优势仍为零。新增 mean_match 把额外系数按深度概率求均值，保留类别偏置并移除随深度的变化。centered_match 只保留随深度变化的部分。结合相同可达子射线的配对正确率、交叉对数优势与同权重 3D/4D 结果判断。清零整项或翻转象限导致掉点还不足以证明解决了错配。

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

## 两种子结论与保留项

保留 v96_both 为同时兼顾 3D、4D 的纯 RGB 参照。v10.1 不升级。下面每行的当前和未来使用同一套权重，冻结主干，各模型空间训练 6 轮后单独拟合时序读出。用 fixed_flux，3D 是完整 162 帧，未来为 138 个有效锚点，单位均为百分点。时延是种子 0 本机 RTX 5060 的六路 JPEG 读入至 GPU 五时刻标签中位数，36 帧，包含历史缓存更新，不含输出复制。无在线分割。

| 方案 | 当前 | +0.5 s | +1 s | +1.5 s | +2 s | 未来均值 | 未来几何 | 未来动态八类 | 毫秒 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v9.0 原分类 | 14.198 | 13.170 | 12.334 | 11.672 | 11.194 | 12.092 | 52.316 | 6.871 | — |
| v9.6 分开归一化 | 14.287 | 13.321 | 12.470 | 11.815 | 11.360 | 12.241 | 52.622 | 7.060 | — |
| surface | 14.048 | 12.971 | 12.157 | 11.543 | 11.115 | 11.947 | 52.371 | 6.274 | 65.08 |
| pooled | 14.022 | 13.003 | 12.241 | 11.676 | 11.281 | 12.050 | 52.490 | 6.284 | 60.34 |
| assign | 14.196 | 13.130 | 12.337 | 11.696 | 11.255 | 12.105 | 52.486 | 6.272 | 59.96 |

[逐步与逐类结果](../experiment_reports/v101_joint/paired.csv) · [完整链路](../experiment_reports/v101_assign_end_rgb.json) · [数据清单](../experiment_reports/v101_manifest.json) · [贡献分解](../experiment_reports/v101_contributions.csv) · [重算脚本](../tools/eval/audit_v101_contributions.py)

- **历史保留**。assign 的 current、dual、fixed_flux 未来均值依次 11.886、12.024、12.105。current 仍使用自车运动外推。新增历史图像证据与读出拟合有用，但这些差值不能直接解释为物体速度学得更准。
- **教师有代价**。assign 对 surface，两个种子的当前差值分别 +0.366、−0.070，未来分别 +0.394、−0.078。[相机诊断](../experiment_reports/v101_camera_transfer.csv)中，53,876 个混合格的融合先验命中率提高 0.517 点。全部 475,255 个教师和表面都有证据的格子下降 0.215 点。在教师首选没有可见类别支持的 131,841 个位置，恢复率从 37.699% 降至 36.566%，四个场景两个种子方向一致。可见投影本身有遮挡与离散化误差，不能把不一致一概称作真实分割错误。
- **配对增量集中**。assign 对 pooled 的未来差值 +0.054606 点，锥桶贡献 +0.050461，占 92.4%。仅 scene-0103 有锥桶真值，仅 assign 种子 1 在四步中分别命中 16、10、1、0 个。剔除这一场景后差值为 −0.009239。相对 v96_both，assign 未来道路 +2.157，但行人 −1.661，卡车 −3.478。剔除 scene-0916，当前与未来对 v96_both 的差值从 −0.091、−0.137 翻为 +0.210、+0.099。四个反复使用的开发场景不足以判优。
- **内部配对不足以证明泛化**。[种子 0](../experiment_reports/v101_pairing_0.csv)和[种子 1](../experiment_reports/v101_pairing_1.csv)中，在共同保留两个深度的样本上，assign 相对自己关闭配对分别提高正确率 0.348 和 0.636 点。与重训的 pooled 比，正确率仅多 0.095 和 0.250 点，负对数似然都变差。先查 work_dirs/v101_run.log 是否完成同权重空间干预。已有 --verify-content 审查结果，不重复写同名输出。

## 最终同权重干预

21:26:42 全部阶段结束，698 项测试通过。[距离与类别干预](../experiment_reports/v101_ranges_summary.csv)覆盖两种子完整预测。assign 关闭新增先验图使当前和未来分别下降 1.699 和 1.253 点，交换相机下降 2.822 和 1.952，错置类别下降 6.283 和 4.904。说明模型确实使用前置图像语义，且错误先验可能有很大破坏性。关闭整个配对项下降 0.411 和 0.191，但替换为同一射线上所有深度的概率加权均值，仅下降 0.026 和 0.009。保留随深度变化的部分、去掉均值，下降 0.376 和 0.180。主要作用可由同一射线上的类别偏置解释。不能把关闭整项的跌幅归功于准确分开了前后景。进一步研究见 [v10.4](priorocc_v104_handoff.md)。

## 正式接口

[配置](../projects/configs/priorocc/priorocc-camera-student.py)为单轮接入检查，尚未选作正式训练配方。[注册检测器](../projects/mmdet3d_plugin/models/detectors/priorocc_camera_student.py)和[共享计算](../projects/mmdet3d_plugin/models/model_utils/priorocc_camera_core.py)训练时当前帧有梯度，上一帧停止梯度。历史无效时不读额外图像。[输入审计](../experiment_reports/student_inputs_cpu.json)与[注册链路](../experiment_reports/camera_detector_cpu.json)在 flash 环境完成，单线程 CPU 真实 MMCV 拼批、反向传播和冷热混合推理。238 个参数张量梯度非零，12 个首步为零，无缺失。每个时间点 200×200×16，冷启动不计未来。训练的 LiDAR 和先验标签在推理入口均被拒绝。

本机 flash 是 torch 1.10，缺 Triton，不能把 CPU 接入与现代 torch 的单独 GPU 训练说成正式环境全流程通过。复现时先在 avnl 运行 tools/eval/export_student_backbone.py，再在 flash 运行 tools/eval/check_camera_detector.py 和 tools/eval/export_student_batches.py。已有本地模型与样本包无需覆盖。GPU 回放只验证同一计算核心、录制批数据和优化器，不含数据加载及正式 runner 恢复。

本轮分别由 verification、innovation、detector 并行复核实现、探索运动处理、核验真实批数据接口。主线程负责检查结果并按明确路径本地提交。尚无正式训练建议。
