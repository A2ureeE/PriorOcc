# v13.1 双帧六路 RGB 数据与可训练主干验证

## 两个运行环境的位姿差异

真实注册数据集在 flash 环境加载，现代 GPU 训练与冻结特征对照在 avnl 运行。旧的历史变换先把带全局平移的 4×4 矩阵转成 FP32，再求逆相乘。比较 206 个训练窗口和 162 个测试窗口，两环境时间间隔、内外参、训练激光投影一致，历史变换的最大平移分量差为 0.00024414 米。虽然小于一个体素，未来位置带有取整和加速度外推。对 138 个开发起点，比较两条世界路径各自的 40,000 个平面索引，两秒时 23,114 / 11,040,000 即 0.2094% 的采样位置不同。该比例指所取索引不同，不能当作最终预测或 mIoU 的变化。

[历史取样对照](../experiment_reports/v131_positions.csv) · [复算](../tools/eval/check_window_alignment.py)。旧版导出在本机 work_dirs/v131_rgb，历史归档使用的 v86_rgb.pt 不变。比较 v13.1 的主干与教师时给所有组相同的新坐标，先用已有 v96_both 权重在同一数据入口下回放。跨版本原始分数保留区别。

[注册数据集](../projects/mmdet3d_plugin/datasets/priorocc_student_window.py) 现在先在 FP64 减全局平移，再转入当前坐标，最后以 FP32 输出。通过单独读取 sample_data 和 ego_pose 并重新计算相对变换核对 404 帧。加入大坐标、小位移回归，防止 1/64 米增量因绝对地图位置过大丢失。

## 输入边界

通过实际 build_dataset 和 MMCV collate 导出 206 段训练输入与 162 帧评测输入。训练包含 1,030 份体素标注与相机掩码，对照原数据逐一相等。所有 206 帧的六相机稀疏深度也逐值一致。评测输入只有帧标识、两帧六路 RGB、相机标定、历史有效性、过去两次位姿与时间间隔。导出评测时禁止加载 GT 数组。八条训练样本和两条测试样本的 RGB 与独立保存的批次逐字节一致。离线前景监督从另外的 v121 训练表读取，验证全部 token 恰好属于训练折后才允许加入批次。没有在线教师。

[四百零四帧检查](../experiment_reports/v131_alignment.json) · [47 个本地分片摘要](../experiment_reports/v131_inputs.json) · [新导出核对](../experiment_reports/v131_audit.json) · [字段及损坏检测](../tests/test_rgb_archive.py)。本次分片 3,710,130,305 字节，已排除出 Git。归档记录输入哈希，重做导出时使用独立输出名。

```bash
export PYTHONPATH="$PWD" PYTHONHASHSEED=0
avnl=/home/azure/miniconda3/envs/avnl/bin/python
flash=/home/azure/miniconda3/envs/flash/bin/python
CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 "$flash" tools/eval/export_rgb_windows.py
CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 "$avnl" tools/eval/rgb_archive.py
```

这是注册数据集到同一计算核心的跨环境验证。录制后从 CPU 分片读取的时间不能当作完整训练数据加载耗时。

## 预先固定的主干微调方案

把每个种子的 v96_both 空间权重和对应的独立双读出恢复到真实图像训练模型中。六路 RGB 数据相同，BN 统计保持固定。只在训练时算当前帧及四个未来时距的损失。每帧每个时距均匀无放回抽 4,096 个可见体素计算读出损失。其余保持相同的前置语义分类、联合深度分配和当前空间监督。

| 组 | 训练设置 |
|---|---|
| before | 直接用新数据入口重放初始学生，作为同口径参照 |
| locked | 图像主干冻结，空间网络与时间读出联合更新 |
| open | 同上，加入图像主干反传，只更新当前帧的特征 |
| teacher | 和 open 起点完全相同，仅额外加入 v109_both 的训练前景监督 |

固定 3 轮、种子 0 和 1，AdamW 加余弦调度。训练窗口每轮遍历 206 个，51 步每步四段，最后一步两段，不补样本。每个种子各组的时间样本顺序一致。初始学习率为图像主干 0.00001、空间学生 0.0001、时间读出 0.003。保留原始可训练模型中独立双头目标，避免同时改决策和图像输入。训练起点已做过冻结特征小样本学习，本实验不能推断从零训练需要的轮数。所有模型训练完成后，重新加载保存的完整权重并统一评分，不选中间最佳轮。

[训练和重放](../tools/eval/train_camera_mini.py) · [评分](../tools/eval/mini_scores.py) · [单元验证](../tests/test_mini_scores.py)。运行 `python tools/eval/run_joint_replays.py v131`。留意先验组使用 v109 的损失而从 v96 起点开始，与 v109 从头加教师的比较不同。

## 输入检查修复

真实训练首次进入几何核验时发现，缩减元数据为索引列表的代码把 K 和 s2e 也移除了，触发 KeyError，尚未开始任何更新。现在只保留场景、路径、历史有效标识和这两组标定，继续排除特征缓存。新增训练入口测试覆盖 train 和 test 两个注册窗口的标定传递。修复后通过两个数据分区核验，并从起点重跑。
