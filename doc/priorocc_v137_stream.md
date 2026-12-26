# v13.7 联合训练后只给六张新图的流式验证

[v13.1](priorocc_v131_mini.md) 从保存的权重恢复时，每次拿完整的当前和上一时刻窗口，适合核对批量学习。落地时每次只收到六张新图。这里直接从联合训练产生的 `.pt` 和同名 `.json` 恢复整个图像编码器、空间网络与历史读出。原始骨干文件、教师、激光、训练缓存和优化器文件均不需要。前一帧只保留空间预测的半精度概率，以及最近两次自车位姿增量、时间间隔。

```python
from tools.eval.stream_trained_camera import load_stream
from tools.eval.camera_ingest import CameraReader

model = load_stream('work_dirs/v131_finetune/open/student_0.pt')
with CameraReader() as reader:
    for files, s2e, K, previous_to_now, seconds in camera_frames:
        views = reader(files)
        xyz = model.push_pixels(views, s2e, K, previous_to_now, elapsed=seconds)
```

每个场景首帧的位姿增量和秒数均传 None，之后必须提供测得的过去间隔。相机顺序和坐标定义与训练集一致。K 已缩放到 704×256，s2e 是每个相机到当前自车的变换。输出为 GPU 上的 5×200×200×16 字节类别，按当前、0.5、1、1.5、2 秒排列。[接口](../tools/eval/stream_priorocc.py) 沿用既有推理核。

运行 `python tools/eval/stream_trained_camera.py`。评估器用 v13.1 标定和窗口字节复核，全部六路图片由 [JPEG 读取器](../tools/eval/camera_ingest.py) 重新读取，测试场景 162 帧共 972 张图像的缩放 RGB 在独立 CPU 逐值检查中完全相同。每帧从发起六路解码开始，到 GPU 五步输出同步完成为止。输出回拷、逐字节检查和评分不计入。四个场景各跳过前两帧计时，全部帧均参与精度评估。吞吐为平均耗时的倒数。

流式只编码当前帧。两帧批量路径把上一帧的 logits 转成半精度后计算概率，流式直接保存从当前输出计算的半精度概率。批量形状、图像编码和散射求和次序也可能产生数值差异。用同一口径分开报告精度。运行环境为本地单卡，不能由此推断租用设备的速度。

[流式重放](../tools/eval/stream_trained_camera.py) · [输入和计时测试](../tests/test_stream_trained_camera.py)。

## 四组原图回放

原版把四组连续放进同一个进程。前两组完成，第三组写入时异常中断，压缩计数缺尾。没有采用这些部分成绩。新入口 `python tools/eval/run_camera_followups.py v137` 分组重新启动，逐个种子留存耗时与主机驻留内存，并重新核对完整的 1,296 次六路图像输入。各组流式与批量的差异在 0.005 点以内。表中耗时给出两个种子，单个种子各有 154 帧计时，含相机读取、图像缩放、归一化、预测和 GPU 同步。

| 训练方式 | 当前 / 未来 | 2 秒 | 延迟中位 ms | 帧/秒 | 最高 GPU 分配 MiB |
|---|---|---:|---|---|---:|
| 共同起点 | 14.287 / 12.241 | 11.359 | 46.67 / 51.19 | 21.06 / 19.51 | 306.1 |
| 冻结主干 | 14.475 / 12.447 | 11.577 | 46.67 / 45.98 | 20.96 / 21.44 | 306.0 |
| 开放主干 | 15.526 / 13.209 | 12.147 | 47.67 / 52.47 | 20.58 / 19.19 | 302.8 |
| 增加前景教师 | 15.522 / 13.200 | 12.134 | 46.25 / 51.88 | 21.20 / 18.84 | 302.8 |

在同一进程连续执行两个种子时，主机匿名驻留内存随帧数上升，open 组第二个种子末尾已达 6,329 MiB，显存峰值仍约 303 MiB。分组运行保护了本轮测量，不能视为解决了长时间运行的内存问题。保留[逐帧记录](../experiment_reports/v137/open/timing.json)与[八组分数](../experiment_reports/v137/summary/paired.csv)。
