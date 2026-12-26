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
