# v14.2 固定流式图像和输出缓冲区

## 问题与处理

[v13.7](priorocc_v137_stream.md) 的流式评分中，每帧都在主机组装六路图像、转成浮点数传输，并把五张标签图复制回主机。长序列里 GPU 分配稳定，但 Linux 的匿名驻留内存持续增加。一轮跨四组的回放异常中断。系统内核日志出现过内存不足记录，未能从当时的进程号确定是否为同一进程。已把中断的部分结果移到本地工作目录，按组独立重跑所有参考值。

单独测试重复读同一组图像、只算空间网络、只回拷预测以及纯图像传输，没有独立复现全部增长。保留[分步测量](../experiment_reports/v142_memory.json)。固定输入的传输与归一化中位时间从 2.09 ms 缩短至 0.48 ms，做法是先传 8 位图像，再在 GPU 转成 32 位浮点。规范化后的张量数值、步幅完全相同。

为完整流程分配一份固定的主机输入、一份 GPU 输入和一份主机输出。每次把六个相机的缩放结果按顺序写入同一块页锁定内存。上传的每个像素通道只需一个字节。保持相同模型、后处理和逐帧评分。下一帧覆盖主机输出以前，先让计量器消费当帧结果。即使这样消除了可观测的持续增长，也不能据此认定底层分配器的具体根因。

## 重放结果

RTX 5060 的 open 两个种子依次在一个进程重放。每个种子有 162 帧，计时去掉每景最初两帧，合计 308 个测量值。RSS 增量只计匿名内存，比较同一种子内第 20 帧与第 162 帧。文件映射读入和切换模型时的分配单独记录。

| 方式 | 主机增量 MiB | 端到端中位 ms | 帧/秒 | GPU 峰值分配 MiB |
|---|---|---|---|---|
| 原来 | 1312.625 / 2673.875 | 47.67 / 52.47 | 20.58 / 19.19 | 299.89 / 302.79 |
| 复用 | **2.625 / 0.750** | 46.55 / 47.58 | 21.04 / 20.56 | 304.30 / 307.69 |

两次完整回放均为 15.526 / 13.209。95,234,842 个有效格次按种子、帧和时刻分成 1,428 组混淆矩阵，3 组计数有差异，计数差绝对值总和的一半为 3。只比较计数，无法由此声称恰有三个位置翻转。此轮验证覆盖了两个完整种子，尚不代表全天候常驻服务或另一种显卡。

## 使用

```python
from tools.eval.camera_ingest import CameraReader
from tools.eval.stream_trained_camera import load_stream, ReusableFrames

model = load_stream('work_dirs/v131_finetune/open/student_0.pt')
stage = ReusableFrames()
with CameraReader() as reader:
    for files, s2e, K, delta, seconds in camera_frames:
        views = stage.read(reader, files)
        device_labels = model.push_pixels(views, s2e, K, delta, elapsed=seconds)
        labels = stage.copy(device_labels)
        consume(labels)
```

必须按时间顺序同步使用，场景首帧传空的位姿增量与时长。若要保留主机输出，先复制再写下一帧。运行 `python tools/eval/run_camera_followups.py v142`，再用 `python tools/eval/audit_live_memory.py --compare experiment_reports/v137/open/open_jpeg experiment_reports/v142/open/open_reuse --out experiment_reports/v142/host.json` 汇总到新文件。

[读图实现](../tools/eval/camera_ingest.py) · [重用接口](../tools/eval/stream_trained_camera.py) · [逐帧检查](../experiment_reports/v142/open/timing.json) · [同帧复算](../experiment_reports/v142/host.json) · [精度](../experiment_reports/v142/summary/paired.csv)。
