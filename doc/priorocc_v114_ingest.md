# v11.4 六张 JPEG 到当前与未来五份占用图

只优化相机输入，单帧空间网络和时序读出未作改动。比较机器为本地 RTX 5060 8 GB 的 WSL 环境。图像保存在挂载盘，CPU 负载、文件系统缓存、相机接口和内存带宽都会影响结果。这里不能推算另一台机器的帧率。

## 输入和完整预测分开计时

[CPU 核查](../experiment_reports/v114_ingest.json) 使用训练六场景，每场景连续 8 帧，合计 288 张真实 JPEG。两种方法都用六个工作线程，逐帧交替先后顺序。原做法先并行 OpenCV 解码和 RGB 色彩转换，再分批用 Pillow 缩放。新做法让每路图像在同一个线程中完成 Pillow 解码与同样的双线性缩放。六张图的中位耗时从 43.50 降至 21.83 ms，输入模型的 RGB 字节逐一相同。

[端到端核查](../experiment_reports/v114_causal.json) 复用 v109_both 种子 0 及同一份 fixed_flux 时序参数。六个场景依次采用三种运行方式的六种排列。每组每场景前两帧预热，余下 36 帧测量。从六个 JPEG 路径开始，到 GPU 上当前与 0.5、1、1.5、2 秒的五份标签全部就绪。输出回拷和校验在整段计时外。每帧同步一次，保留已完成的输出用于同一段逐项比对，所以各组显存峰值均为 323 MiB，含验证开销。

| 输入方式 | 单帧延迟中位 ms | 单帧延迟 P90 ms | 相邻输出间隔中位 ms | 连续处理 帧/秒 |
|---|---:|---:|---:|---:|
| 原始 | 64.10 | 69.65 | 64.11 | 15.83 |
| 每路解码后直接缩放 | 47.38 | 52.54 | 47.40 | 20.94 |
| 文件队列中提前解码下一帧 | 65.15 | 68.99 | 32.13 | 31.01 |

吞吐按测量期相邻输出间隔的均值取倒数。单帧延迟从该帧解码开始算起，包括等待前一帧 GPU 完成的时间。对实时相机优先每路直接缩放，连续离线数据可考虑 CPU 与 GPU 重叠。重叠方式需要队列已有下一组 JPEG，预测端仍按输入顺序读取当前张量和过去状态。没有使用未来帧图像预测当前结果。

计入预热帧和五个时刻，每种方式各对比 153600000 个体素标签。直接缩放与原流程差 5 个，按时刻分别为 1、2、1、1、0。异步解码差 5 个，分别为 1、1、2、1、0。输入字节一致，输出并非逐位等同。下一次用同一预处理重复执行作为数值波动对照。此实验未测 mIoU 增益。现有历史速度表保留原流程，避免不同版本悄悄改变测试口径。

## 接入

[输入模块](../tools/eval/camera_ingest.py) · [流式推理](../tools/eval/stream_priorocc.py) · [完整回放](../tools/eval/bench_causal_camera.py) · [顺序测试](../tests/test_camera_ingest.py)。模型按标准六路顺序接收已缩放为 704×256 的相机内参。相机外参对齐到当前参考系，场景首帧 delta 传 None。输入没有占用真值、激光或外部分割。连续帧使用两次采集之间的实际秒数。

```python
from tools.eval.camera_ingest import CameraReader
from tools.eval.stream_priorocc import Stream

stream = Stream(backbone_path, checkpoint_path, routes_path, "fixed_flux")
with CameraReader() as reader:
    for paths, s2e, K, delta, dt in observations:
        pixels = reader(paths)
        labels = stream.push_pixels(pixels, s2e, K, delta, elapsed=dt)
```

首次完整核查在回放程序内调用相同的归一化、投影和推理，随后将三步提取成 push_pixels 供复用。使用 python tools/eval/bench_causal_camera.py --checkpoint work_dirs/v109_geometry/Real_v109_both_0.pth --routes experiment_reports/v109_both/Real_v109_both_0.json --out 新文件.json --repeat-reference 复查。

## 第二次复测与原程序自重复

[完整记录](../experiment_reports/v114_repeat.json)。6 个训练场景每段取 14 帧，前两帧只预热，每种方案计时 72 帧，比较输出 84 帧。所有方案缩放后的 RGB 字节一致。冻结 v109_both 第一个种子，含读图和当前及四步预测，时延从 64.47 降到 47.47 毫秒，P90 从 72.87 降至 56.27 毫秒。吞吐从 15.60 提升到 20.57 帧每秒。预取时吞吐 30.80 帧每秒，但单帧中位时延为 64.39 毫秒。优先低延迟时使用直接读取。

原程序自身重复一次，有 12 / 268,800,000 个体素标签不同。直接读取与预取分别有 14 和 11 处。首轮和复测都能复现加速，标签差异与自身重跑在同一量级。没有证实逐位等价或所有显卡速度一致。
