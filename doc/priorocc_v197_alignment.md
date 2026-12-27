# v19.7 原始标定、图像面积与动态监督覆盖

**保留 v175 的时间补偿和 LiDAR 时刻自车坐标。** 在六个训练场景，把整幅图压成 704×256 改为等比缩放到 704×396 再取底部 256 行，仅少容纳 8 个可见行人体素中心，却使真正获得行人首命中的图像特征格增加 47.0%。按不重复体素计算增加 15.1%。代价是上部建筑和其他物体的入画范围缩小。以下均为几何与标签审计，不代表训练后的 mIoU、预测准确率或速度。

## 权重能证明到哪一步

[FlashOCC 官方安装说明](https://raw.githubusercontent.com/Yzichen/FlashOCC/master/doc/install.md)将 `flashocc-r50-256x704.pth` 和 R50 配置配套使用，下载 ID 与[官方结果表](https://github.com/Yzichen/FlashOCC)的 [M1 文件](https://drive.google.com/file/d/1k9BzXB2nRyvXhqf7GQx3XNSej6Oq6I-B/view?usp=drive_link)相同。[公开 R50 配置](https://raw.githubusercontent.com/Yzichen/FlashOCC/master/projects/configs/flashocc/flashocc-r50.py)使用 256 维占用头、64 维视觉上下文和 88 个距离档，训练配置引用检测预训练。

[本地权重复查](../experiment_reports/v197_registration.json)确认原文件散列以 `99f08ddb` 开头，预测头卷积形状为 256×256×3×3，深度投影 152 个通道，与 M1 相符。导出的 318 份图像主干、6 份 FPN 和 2 份深度参数逐项匹配。源文件只记录权重、epoch 23 和 updates 52,776。[更新计数情形](../experiment_reports/v167_sources/scenarios.csv)与全量数据、批量 16、24 轮和 EMA 初值 10,560 的一种组合一致。公开页面没有核对到原文件散列，本地权重也没有具体训练场景、输入版本或日志。不能仅凭文件名、结构和计数认证下载文件身份、真实训练配置或场景独立性。

## 通道与几何约定

[原始加载器](https://raw.githubusercontent.com/Yzichen/FlashOCC/master/projects/mmdet3d_plugin/datasets/pipelines/loading.py)先用 PIL 读取 RGB，再调用带 `to_rgb=True` 的 MMCV 归一化。[MMCV 源码](https://mmcv.readthedocs.io/en/latest/_modules/mmcv/image/photometric.html)说明红蓝通道互换。按项目安装版本 [MMCV 1.5.3 实测](../experiment_reports/v197_color.json)，六景各取一帧六台相机，36 张 RGB JPEG 经处理后与 BGR 排序、再按固定三通道均值和标准差归一化逐值相同。换序影响底裁区域 94.98% 像素。测试环境 Pillow 11.3.0 的默认缩放与显式 BICUBIC 逐值相同，[Pillow 说明](https://pillow.readthedocs.io/en/stable/reference/Image.html#PIL.Image.Image.resize)也给出相同默认值。v175 本地路径实测等于 RGB 顺序和 BILINEAR。通道差异可复现，其性能影响需独立对照。

| 项目 | 公开单帧配置 | v175 |
|---|---|---|
| 图像面积 | 测试 0.44 倍等比缩放，裁去顶部 140 行。训练随机约 0.38 至 0.55 倍缩放，底对齐、随机横向偏移、翻转与旋转 | 1600×900 全幅压至 704×256，训练时逐相机镜像，特征翻回 |
| 相机采样 | [图像坐标含两端，距离从 1.0 至 44.5 米](https://raw.githubusercontent.com/Yzichen/FlashOCC/master/projects/mmdet3d_plugin/models/necks/view_transformer.py) | 图像中心 7.5+16i，距离从 1.25 至 44.75 米 |
| 世界对齐 | [第 0 台相机时刻自车系](https://raw.githubusercontent.com/Yzichen/FlashOCC/master/projects/mmdet3d_plugin/models/detectors/bevdet.py)，使用缩放和裁剪变换 | [LiDAR 时刻自车系](../projects/mmdet3d_plugin/datasets/priorocc_student_window.py)，计算每台相机相对位姿，内参包含半像素校正 |

## 独立投影复算

[校验程序](../tools/eval/registration_v197.py)从 nuScenes 原始 JSON 沿 sensor token 找到关键帧，用双精度、SciPy 旋转矩阵与独立排序选最近 Z。六景 242 帧的样本时刻全部等于 LiDAR 时刻，七路传感器姿态时间都与各自测量相同。逐元素最大差为缩放后 K 5.04×10⁻⁵ 像素以内、相机变换 1.99×10⁻⁷ 以内。第一台相机相对 LiDAR 时刻自车平移中位 0.234 米，最大 0.651 米。左后相机有 34 帧晚于 LiDAR，最多 1.072 毫秒。若严格要求输入在某一时刻前可用，应按整组传感器的最晚采集时间说明。

206 个训练窗口的 7,152,640 个原始点投向 870,144 个特征格。两套实现得到相同的 628,585 个非空深度位置。忽略异步自车位姿会让 139,333 格的深度档或有效性不同。当前实现与独立双精度版本只差 4 个监督档。[逐点追踪](../experiment_reports/v197_depth_edges.csv)找到 13 处深度值差超过 1 毫米，原因均为候选点距图像格界不足 0.000094 像素时跨格换点，影响其中 1 个监督档。另 3 个距离档的变化来自同一点距分箱边界不足 0.00000067 米。

将点云映射至[相机可见区域](https://github.com/Tsinghua-MARS-Lab/Occ3D)后，落在已占用格的点比例分别为 LiDAR 时刻自车系 83.17%、首相机时刻自车系 82.12%、误用原始 LiDAR 传感器轴 59.58%。可见分母也随变换改变，这只是对齐检查，不能据此给相机分割质量打分。

## 图像面积改变了哪些监督

[几何核查](../tools/eval/coverage_v197.py)完全不运行网络。仅更换纵向尺度与图像边界，保留 v175 的 16×44 特征格、88 个距离中心和六相机标定。等比缩放后，中心裁去顶部 70 行，底裁去顶部 140 行。先统计原始相机掩码下已占用体素中心中有多少投影至少落入一台相机、相机 Z 在 [1,45) 米。再沿用[实际四象限监督](../tools/eval/priorocc_surface_pairs.py)逐格追踪最先命中的非空体素，不可见的首个非空体素会阻挡后方。每个监督格最多计一次同类命中，每个真实体素也按同一帧内跨相机去重。

| 六景、206 个训练窗口 | 全图 | 中心 | 底裁 |
|---|---:|---:|---:|
| 入画体素，全部类别 | 4,340,984 | 4,058,241 | 4,047,785 |
| 入画体素，人造结构 | 1,129,299 | 1,112,163 | 1,023,966 |
| 入画体素，行人 | 33,493 | 32,530 | 33,485 |
| 有首命中的行人特征格 | 9,915 | 12,753 | 14,577 |
| 不重复行人首命中体素 | 9,841 | 10,768 | 11,328 |
| 有首命中的动态八类特征格 | 116,323 | 139,193 | 159,205 |
| 不重复动态八类首命中体素 | 93,671 | 100,443 | 105,152 |
| 不重复人造结构首命中体素 | 228,061 | 267,044 | 226,487 |
| 不重复路面首命中体素 | 164,183 | 122,177 | 222,833 |
| LiDAR 深度与某象限首命中相差不超过一档的格 | 261,254 | 324,463 | 299,089 |
| 无有效深度且无有效象限监督的格 | 181,591 | 117,292 | 38,154 |

[分组记录](../experiment_reports/v197_coverage/classes.csv)中动态八类包含停放车辆。[运动实例](../experiment_reports/v197_coverage/moving.csv)另以同一实例在当前与前一关键帧的水平位移估算速度，保留每秒至少 1 米的框。每边扩半个体素，同类别可见体素中心匹配到框，冲突分给归一化距离最小者。同一实例在同一帧最多计一次。这是运动近似，未做单目标跟踪精度评估。

- 1,988 个有同类可见体素的运动框帧次，至少有一个体素得到首命中监督的数量从 1,526 增至底裁 1,579，新增 68，丢失 15。中心裁剪为 1,571。
- 1,113 个运动行人框帧次，全图 718，中心 756，底裁 765。底裁新增 58，丢失 11。四个含行人标签的场景都有净增加，0061 和 1094 两景占新增净量 41/47。相邻帧存在相关性，六景不能当作独立泛化证据。

[逐帧计数](../experiment_reports/v197_coverage/frames.csv)、[全局摘要](../experiment_reports/v197_coverage/summary.json)和[浮点边界追踪](../tools/eval/depth_edges_v197.py)均保留原始分母。应进一步尝试在原有行数内提高行人附近的采样密度，同时保留图像上下界。非均匀分区必须同步修改四象限采样与深度落格。

## 复核

WSL 单线程 CPU，仓库根目录作为 PYTHONPATH，`ROOT` 指向 nuScenes 根目录，`FLASH` 指向本地原始 pth。前三项使用 avnl，颜色核验切换到项目原始 flash 环境。[单测](../tests/test_geometry_v197.py)包含投影边界、遮挡和目标去重。

```bash
python tools/eval/registration_v197.py --root "$ROOT" --checkpoint "$FLASH" --out work_dirs/v197_registration.json
python tools/eval/depth_edges_v197.py --root "$ROOT" --out work_dirs/v197_depth_edges.csv
python tools/eval/coverage_v197.py --root "$ROOT" --out work_dirs/v197_coverage
python -m pytest -q tests/test_geometry_v197.py
conda run -n flash python tools/eval/color_v197.py --root "$ROOT" --inventory work_dirs/v197_coverage/frames.csv --out work_dirs/v197_color.json
```
