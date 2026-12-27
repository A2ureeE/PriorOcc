# v276 FlashOcc M2 复现与对照边界

[独立推理](../tools/eval/stereo_v276.py)对应[项目内 R50 BEVStereo4DOCC 配置](../projects/configs/flashocc/flashocc-r50-4d-stereo.py)。模型读取三帧六相机图像，输出当前帧 3D 占用。配置名中的 4D 表示使用历史信息。未来预测需要额外的时序读出，比较时应单列该读出及成本。

## 权重和输入

权重文件 `work_dirs/flashocc-r50-4d-stereo-256x704.pth` 的 SHA256 为 `7f9da207d04ee4216cf894a2caa05755a2da9628feb630f58593661c7ed0e0f5`。先校验文件，再用 `weights_only=True` 在 CPU 读入并严格核对全部 562 项参数及缓冲区。共 58,668,414 个参数，文件记录 epoch 23、updates 52,776。

```python
from pathlib import Path
from tools.eval import archive_v211 as cache
from tools.eval.stereo_v276 import Stereo, history_indices

model = Stereo(Path("work_dirs/flashocc-r50-4d-stereo-256x704.pth")).eval().to(device)
table = cache.table.open_geometry(split)
pictures = cache.table.images(split)
cameras = cache.table.reg.Raw(root, ds)
ids = history_indices(table["scenes"], i)
rgb = [pictures[j] for j in ids]
raw = [cameras.frame(table["tokens"][j]) for j in ids]
logits = model(rgb, raw)
```

这里 `ds` 提供同一划分的相机样本索引，`root` 为 mini 数据目录，`i` 从该划分首帧开始编号。模型不读标签、可见掩码或点云。按左前、正前、右前、左后、正后、右后顺序传入底裁 256×704 的 uint8 RGB。内部按 v211 的约定交换通道一次。返回 FP32 的 [X=200,Y=200,Z=16,类别=18]，保留空类和原始 logits。

缓存时，每张新帧只执行 `model.encode(rgb_one)`，按 [t,t−1,t−2] 向 `model.decode(features,raw)` 传入三个 (C2,FPN) 元组。最旧帧的 FPN 可为空。跨景清理缓存，重算每个窗口的深度和投影。公开数据加载器先按整张表下标截断到 0，再将跨景项替为当前帧，因此全表第二帧索引是 [1,0,0]，后续每景第二帧通常为 [i,i−1,i]。测速应区分完整三帧和连续流缓存。

## 容易改变结果的约定

- [外参和历史对齐](../projects/mmdet3d_plugin/models/detectors/bevdet4d.py)使用逐相机位姿，公开时钟取当前左前相机的自车坐标系。先保留加载器的 FP32 精度，再用 FP64 求逆与连乘。上一帧和当前帧直接映入相同自车坐标，拼接顺序是上一帧、当前帧。两份深度 MLP 都使用当前帧 27 维相机条件。可选 `clock="lidar"` 将 BEV 和 MLP 参考时刻改到当前雷达关键帧，保持立体关系固定，作为独立敏感性对照。
- [立体代价](../projects/mmdet3d_plugin/models/model_utils/depthnet.py)分别从 t−1 采样到 t、从 t−2 采样到 t−1。同相机 C2 双线性采样使用 `align_corners=True`。256 通道按每四个累加绝对差，仅当最后一组首通道即编号 252 的重采样值为零时加 5，取负值再按深度 softmax。
- [两套网格](../projects/mmdet3d_plugin/models/necks/view_transformer.py)都在原裁剪图像端点采样，匹配分辨率 64×176，汇总分辨率 16×44。SID 深度为 exp(i/87 × log 44) 米，i 从 0 到 87。保留原单层 6.4 米网格向零截断的坐标规则，包括低于 −1 米的额外支持。

## 核验

单线程 CPU 用 v211 训练表 [18,17,16]，当前 token 为 `bf2938e43c6f487497cda76b51bfc406`。图像归一化与 v211 逐值相同，公开关键帧外参与 v207 一致。冷启动和缓存重放的 11,520,000 个 logits 逐值相同且全部有限。对仓库原始方法作局部数值复算，两套 SID 网格、相机变换、MLP 条件、两次完整匹配代价、深度概率、80 通道图像特征及 BEV 汇总最大绝对差均为零。该逐项对照共用同一图像特征、空间后端和权重。

另按仓库的图像排列、双时刻提取、立体深度、预处理、空间编码及占用头方法顺序做一次整链交叉检查，使用同一组权重和 PyTorch 算子。与独立实现的 logits 最大绝对差 1.72×10⁻⁵，平均绝对差 1.19×10⁻⁶，640,000 个体素的 argmax 全部一致。局部及整链检查是在本地隔离调用各方法完成的额外诊断。仓库已扩展语义接口，原立体检测器与视图转换器对返回项数的约定不同，未直接运行完整 MMDetection 程序。这里用 PyTorch 的 index_add_ 替代原 CUDA BEVPoolV2，GPU 累加次序可能造成数值差异。实卡对照建议关闭 TF32，统一 FP32、批大小与预处理范围。本轮没有使用 GPU 或评价集标签。

[测试](../tests/test_stereo_v276.py)共 13 项，其中真实帧检查需要权重和 v211 存档。以下命令在项目根目录运行。

```bash
export CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PRIOROCC_M2_ROOT=/mnt/d/数据/nuscenes_upload/nuscenes
python -m pytest -q -p no:cacheprovider tests/test_stereo_v276.py
```
