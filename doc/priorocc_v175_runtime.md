# v17.5 单卡原图训练和恢复

## 定位

这是一条从原始图像直接运行的训练路径。与六轮微调的 [v15.0](priorocc_v150_views.md) 对齐，沿用 [v17.3 加载器](../tools/eval/windows_v173.py) 的分场景时间顺序和公开数据划分。使用共享 RGB 主干、前置二维语义与距离、当前三维预测和历史读出。推理不加载 SegFormer。原先的 MMCV 配置仍保留，但不能直接代替本实验。

## 初始权重与边界

- 默认 reflect 从以前使用的 FlashOcc RGB 权重 work_dirs/student_backbone.npz、work_dirs/v96_geometry/Real_v96_both_0.pth 和 experiment_reports/v96_both/Real_v96_both_0.json 启动。种子 1 用对应的 1 号文件。空间和时序初值在官方训练集内的六个 mini 场景学过，属于额外暖启动。只加载已知来源文件，不使用开发景模型作为全量初值。
- 使用 --init backbone 可去掉 mini 专有的空间和时序暖启动。两种起点都加载 FlashOcc 的 ResNet50、FPN，以及输出 88 档深度和 64 维视觉特征的投影层，包含任务相关的初始化。不能将两种起点的结果混在一起。全量方案应把共同起点及其训练成本向所有对照公开。原始 FlashOcc 的逐帧训练清单仍缺失。
- 每步四段、每段历史和当前各六个视角。当前编码器参与反传，历史帧停止梯度。空间、时序、主干三组学习率分别为 0.0001、0.003、0.00001。沿用全程余弦衰减和最后一个尾批。每个样本每两次访问包含一次镜像与一次原视角。longer 全程原视角。
- --mode 支持 reflect、longer、raymean、nopair、mean_nopair，以及 [v17.1](priorocc_v171_history.md) 的 direct、pooled、trade、ego_local。历史按上一帧独立预测，尚未验证递归替代。训练损失可选 [v17.6](priorocc_v176_local.md) 和 [v17.7](priorocc_v177_cuts.md) 的模式。[v18.0](priorocc_v180_vertical.md) 的 joint_z、coarse_z、product_z 在重载后还原高度读出，并检查两张新表的梯度。mini 的比较不能直接证明全量可用。
- --init mini 逐一核对 [reflect](../experiment_reports/v150/reflect) 锁定的两个起点中主干、空间参数及路径文件的 SHA256。只核对六景、空间起点和种子无法排除在同一空间模型上重新拟合过的路径。传输时要按字节保留启动文件，包括 JSON 换行符。--init backbone 没有使用上述暖启动，不依赖六景的路径文件。--evaluate 是实验复核入口，仍需校验训练数据清单和原始起点。实时推理应使用单独推理入口。

## 工程措施

[训练入口](../tools/eval/student_run_v175.py)使用原生 PyTorch 数据加载和独立的随机生成器。断点保留优化器、调度器、模型参数、访问次数、轮内进度和随机数状态。两个文件交替写入，先同步新文件再更新当前清单。恢复时验证摘要、数据和训练签名，重建剩余样本顺序，并检查镜像访问次数。--stop-after 为完整学习率计划中的累计更新数。--resume 继续原计划。更换机器、变更框架或重排数据都需要重新核实可比性。

[逐帧计分](../tools/eval/stream_v175.py)使用仓库原有时间窗、相机可见性和 17 类计分公式。每步只缓存最近五个真值帧，每个样本每个时距归档一张 18 × 18 混淆矩阵。保留所有当前帧，以及只对合法预测起点的当前帧评分。评测模型重新加载，不能携带训练标签投影器。

运行前可先用[原始内容核验](priorocc_v173_content.md)检查实际文件。默认 --workers 0。启用子进程预取时会估算共享内存，空间不足会回退到主进程。默认每 250 步或每轮末保存，以先到者为准。需考虑临时文件与双槽摘要写入，避免将约 300 MB 的单次写入当作全程总量。恢复会再次核对来源签名，直接加载已存的类别权重。内容摘要检查独立于训练入口，训练签名未逐一绑定每张 JPEG。

[恢复测试](../tests/test_student_run_v175.py) · [计分测试](../tests/test_stream_v175.py) · [原始文件回放](../tools/eval/probe_v175.py)。WSL avnl 环境、仓库根目录、PYTHONPATH 设为仓库根目录时可执行以下检查。示例仅用本地 mini，不会启动正式训练。

~~~bash
python -B tools/eval/student_run_v175.py --root /mnt/d/数据/nuscenes_upload/nuscenes --version v1.0-mini --check --out work_dirs/v175_check
python -B tools/eval/probe_v175.py --root /mnt/d/数据/nuscenes_upload/nuscenes
~~~

初步 CPU 核验已完成。读取 206 个训练起点和 162 个验证帧，reflect 参数总量 25,035,323 个，包含图像主干和读出。训练种子 0 的原始首批与旧缓存的图像、标定、历史、目标、标识和权重相同。小模型的连续与重启两次更新逐参数一致。真实 GPU 的重复计算存在浮点舍入差异，需另外报告。以上均不代表完整 trainval 数据或 4090 已实测。
