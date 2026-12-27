# v19.6 先核对图像采样与预训练起点

六路相机标定可以与变换后的图像正确对应，同时图像外观仍与预训练有较大距离。这两件事需要分开验证。在解释前置语义为什么对小物体信号不足、为什么天空占据一定数量的有效射线之前，先检查相机侧的输入。

## 发现和边界

- [本地 RGB 读取](../tools/eval/camera_ingest.py)用双线性插值把 1600 × 900 的全幅图直接变到 704 × 256，垂直尺度约为水平尺度的 64.65%。[相机输入](../projects/mmdet3d_plugin/models/model_utils/priorocc_student_inputs.py)按 RGB 顺序归一化，使用特征格中心和深度档中点。旧标定考虑了像素中心偏移。
- 公开 [FlashOCC R50 配置](https://github.com/Yzichen/FlashOCC/blob/master/projects/configs/flashocc/flashocc-r50.py)和[图像加载器](https://github.com/Yzichen/FlashOCC/blob/master/projects/mmdet3d_plugin/datasets/pipelines/loading.py)给出的评估流程，先按宽度等比缩至 704 × 396，再移去上面 140 行。训练还有随机缩放、镜像和旋转。PIL 先读 RGB，随后把数组交给 MMCV 的 imnormalize 并打开通道翻转。用本机 MMCV 1.7.2，零均值单位方差下输入 [3,5,7] 得到 [7,5,3]。所以另设翻转通道的对照。均值和方差顺序保持不变。本地权重缺少完整的训练管线和样本记录，不能由文件名反推一定使用了某种配置。
- [原始抬升](https://github.com/Yzichen/FlashOCC/blob/master/projects/mmdet3d_plugin/models/necks/view_transformer.py)的视锥位置和本项目也有差别。此轮沿用本项目的深度中点、特征格中心和参考自车时刻，不同时更改多个定义。空间与时间的热启动都来自原来全幅 RGB 方案。因此这组数据检验的是从同一旧起点改变采样能否有益。

## 匹配条件

用 [原始 JPEG 重建](../tools/eval/build_v196.py)逐帧读取六路图像，保留每景起点和每一组镜像访问。单次图像编码计算量不变，裁剪后仍为 704 × 256。对原始图像的像素中心 y，改变高度到 h、裁去顶端 t 行时，新中心为 (y + 0.5) h / 900 − 0.5 − t。水平位置不变。相机内参和时序两帧图像同步变换。训练激光点重新按此位置选格，每格取最近的合法相机 Z。不能裁剪旧深度图代替重投影。其他类别、目标位置、可见掩码和未来时距均不改。评估只允许图像和相机几何、过去的运动输入，不提供监督投影器。

[输入摘要](../experiment_reports/v196_inputs.json)记录全部 242 帧训练图像、162 帧开发图像及校准。原始六路像素与历史、外参和内参按训练 206 个窗口和开发 162 个窗口同旧缓存逐一比对。所有训练窗口的原始激光监督也按旧值逐一核对。新缓存没有复制占用标签，开发分片无激光深度。所有更改的像素与训练深度单独绑定 SHA256。实验的 windows 项是原始监督和时序底表摘要，details.alternate_inputs 是额外采样文件摘要。未经专用预处理的常规评估脚本不能用于变换后的模型。

## 两次检查

1. [固定权重诊断](../tools/eval/probe_v196.py)只取六个训练景。抽取原始特征格内四条象限射线的首个可见命中，要求物理方向在全图、居中裁和底部裁三个画面都可见。在各画面映射到包含同一方向的格子，不根据任何学生得分重选目标。对比未做本地训练的原始深度、两种子 warm start 的深度与类别、条件类别和联合质量。用于解释特征变化。公共视场不能衡量被裁掉区域的总损失。
2. [真实重训](../tools/eval/train_v196.py)用与 v15.0 相同的训练顺序、初值、镜像、优化器和 6 轮 B4。两个种子、末轮重载、四个完整开发场景。深度与语义条件在训练和推理均由初始图像计算。每个版本都保留 2D 前置、单个共享空间网、真实历史以及原始读出。对照评测全部可见体素，包括裁剪以后视觉信息变少的位置。

| 训练方案 | 像素范围 | 插值 | 送入标准化的通道 |
|---|---|---|---|
| reflect | 全幅 | 双线性 | RGB |
| swapped | 全幅 | 双线性 | BGR |
| bottom_rgb | 等比底部 | 双线性 | RGB |
| bottom_bgr | 等比底部 | 双线性 | BGR |
| center_bgr | 等比中部 | 双线性 | BGR |
| cubic_bgr | 等比底部 | 双三次 | BGR |

先看全幅与底部、RGB 与 BGR 的 2 × 2 对照和交互。单独检查中心裁和插值。先报当前 mIoU、未来四步均值、2 秒和几何，再核验分种子、逐景去除、动态八类及行人和卡车，统计额外解码费用。若有效，将这种输入作为后续方法与强基线的共同条件，不能把修正输入产生的提升记在新架构头上。

[几何实现](../tools/eval/camera_v196.py) · [模型约束](../tools/eval/protocol_v196.py) · [独立测试](../tests/test_camera_v196.py) · [训练和计数复核](../tools/eval/run_v196.py)。

~~~bash
CUDA_VISIBLE_DEVICES=-1 python -B tools/eval/build_v196.py --root "$NUSCENES"
CUDA_VISIBLE_DEVICES=-1 python -B tools/eval/train_v196.py --check
python -B tools/eval/probe_v196.py --out experiment_reports/v196_probe
python -B tools/eval/run_v196.py
~~~
