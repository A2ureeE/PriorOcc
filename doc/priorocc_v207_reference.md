# v20.7 找回预训练中未保留的空间模型

## 为什么重新建立参照

现阶段的成对重训共用 FlashOCC 图像主干、特征金字塔和深度层，同时使用在本地小数据上训练的紧凑空间网络。通过这些对照可以判断模块改动，却无法判断因放弃原空间权重而损失了多少。这里独立恢复手头的完整 R50 权重，采用它原本的单帧 3D 路径。冻结所有参数，全程只有一份模型。该模型没有本项目的前置分类、历史或运动头。只用于定位差距以及后续强基线设计。

## 对齐方式

- 以 [v16.7 来源核验](priorocc_v167_audit.md)绑定的文件和导出摘要为准，加载全部 430 个张量，44,744,312 个参数。图像编码导出逐项同原文件核对。未加载或替换外部在线模型。
- 按公开 [R50 配置](https://github.com/Yzichen/FlashOCC/blob/master/projects/configs/flashocc/flashocc-r50.py)、[相机管线](https://github.com/Yzichen/FlashOCC/blob/master/projects/mmdet3d_plugin/datasets/pipelines/loading.py)、[时刻转换](https://github.com/Yzichen/FlashOCC/blob/master/projects/mmdet3d_plugin/models/detectors/bevdet.py)、[视锥与汇总](https://github.com/Yzichen/FlashOCC/blob/master/projects/mmdet3d_plugin/models/necks/view_transformer.py)、[俯视主干](https://github.com/Yzichen/FlashOCC/blob/master/projects/mmdet3d_plugin/models/backbones/resnet.py)、[融合层](https://github.com/Yzichen/FlashOCC/blob/master/projects/mmdet3d_plugin/models/necks/lss_fpn.py)、[占用头](https://github.com/Yzichen/FlashOCC/blob/master/projects/mmdet3d_plugin/models/dense_heads/bev_occ_head.py)核对。[独立实现](../tools/eval/reference_v207.py)用 PyTorch 按柱累加替代定制算子。浮点运算顺序、等价标定公式与原实现会有差别，不宣称官方逐位复现。
- 以 [v19.7 的几何核验](priorocc_v197_alignment.md)为基础。public 采用 704 × 396 双三次缩放、裁去顶部 140 行、BGR、首相机时刻、两端点格、深度 1 至 44.5 米。公开代码离散前先减下界再除以步长，随后用 long 向零截断。由于只有一个 6.4 米高的柱，最低 −1 米以下仍有一段会落入第 0 层。取整方式改变的是所有三轴，比较结果不能单独归因于高度。

| 标记 | 图像 | 空间参考时刻 | 图像、距离采样 | 离散方式 |
|---|---|---|---|---|
| public | 底裁 BGR | 首相机 | 公开实现 | 向零截断 |
| floor | 同上 | 首相机 | 公开实现 | 向下取整 |
| lidar | 同上 | 雷达 | 公开实现 | 向零截断 |
| lidar_floor | 同上 | 雷达 | 公开实现 | 向下取整 |
| cell | 同上 | 雷达 | 特征格和深度档中心 | 向下取整 |
| student | 全幅双线性 RGB | 雷达 | 特征格和深度档中心 | 向下取整 |

最后一项仍在运行同一套冻结空间权重，仅把输入和几何替换为 v15.0 的约定。其分数不能当作训练后的学生分数。

## 单帧结果与静止外推

四个开发场景的 162 个当前帧、138 个完整起点。所有行使用同一个冻结的 44.74M 参数网络，未拟合任何后处理。每行的未来值仅为静止外推。

| 模式 | 当前 | 未来均值 | 2 秒 |
|---|---:|---:|---:|
| public | 30.113 | 22.952 | 19.778 |
| floor | 31.314 | 24.689 | 21.574 |
| lidar | 30.141 | 22.899 | 19.699 |
| lidar_floor | 31.385 | 24.625 | 21.460 |
| cell | 30.301 | 24.072 | 21.009 |
| student | 13.248 | 10.924 | 9.821 |

[冻结分数](../experiment_reports/v207/metrics.csv) · [参数与输入核验](../experiment_reports/v207/results.json) · [逐帧计数](../experiment_reports/v207/counts.npz)。只替换输入约定就能使原空间模型降到很低的分数。这也意味着用该模型解释轻量学生时必须匹配输入。不改变图像，向下取整相对向零截断约高 1.2 点当前、1.7 点未来均值。此处改了三轴。[v21.2 训练景核验](priorocc_v212_bounds.md)发现低于网格的上下文贡献较大。不同位置保留哪些证据、是否仅需改变总量还需独立比较。

## 评分边界

[评分程序](../tools/eval/score_v207.py)直接从原始元数据重建标定，从占用文件读目标。单帧对四个开发场景 162 帧报告相机可见区域 17 类 mIoU。仅对同景有两段历史里程计和四帧后续目标的 138 个起点计算未来。外推沿用历史自车加速度和当前角速度，按世界静止假设搬运当前硬类别，超出网格填空。未来不读图像、真值或实际自车轨迹。运动头没有参与这种对照。每步在所有有效起点汇总混淆矩阵，再平均四步 mIoU。当前帧完整结果与起点子集分开。图像和雷达之间的时刻差不会靠真值纠正。

原 checkpoint 的训练数据无法完整核实。mini 六个训练景有预训练重叠风险，四个开发场景均属 SDK 全量验证列表，且已反复用于本项目的开发。该参照只决定下一步怎样设计同预算对照。这里两套网络的预训练范围、参数量和计算量不同，禁止把差值写成某个新方法的提升。

[六项单元测试](../tests/test_reference_v207.py)覆盖跨相机时刻、格中心、端点、负边界、碰撞、坐标方向、抬升梯度及评分子集。仅需 CPU，手头数据路径用环境变量指定。

```bash
PYTHONPATH=. OMP_NUM_THREADS=1 python tools/eval/score_v207.py \
  --checkpoint "$FLASH_R50" --root "$NUSCENES" --out experiment_reports/v207 \
  --save-current work_dirs/v207_public.npy
```
