# v34.9 导出真正训练过的模型并独立测速

**同一台 RTX 5060 上，v35.0 原生投影五个输出 35.86 帧/秒，匹配 M1 为 38.96。** 平均每次多 2.23 毫秒。v34.3 为 35.71 帧/秒。简化投影提高了六景 3D 的稳定性，本机仅快约 0.15 帧/秒，不能据此宣称明显提速。

|四个开发场景，两个副本独立回放|当前 / 四步|平均毫秒|P90 毫秒|帧/秒|分配 / 保留峰值 MiB|
|---|---:|---:|---:|---:|---:|
|M1 加历史|38.531 / 31.560|27.40|28.83|36.49|396 / 490|
|M1 加历史，合并与图执行|38.531 / 31.559|25.66|26.90|38.96|281 / 846|
|v34 近远分配|39.736 / 33.568|29.83|31.72|33.52|417 / 618|
|v34 近远分配，合并与图执行|39.737 / 33.568|28.00|30.01|35.71|268 / 808|
|v35 原生投影|39.554 / 32.995|29.76|31.78|33.60|426 / 638|
|v35 原生投影，合并与图执行|39.555 / 33.005|27.89|29.82|35.86|276 / 822|

**计时范围**为已经裁好的六路内存 RGB、相机标定和过去运动送入推理接口，到五个 200 × 200 × 16 的 GPU 标签可取。包含 CPU 物体关联，排除 JPEG 解码、模型载入、图建立和结果拷回。每个模型 316 次非首帧计时，顺序打乱、前后 CUDA 同步。首帧也计入时，原生投影优化后 35.92 帧/秒。速度为本机研究实现，不外推至 4090 或车端。

- 对应候选均执行过逐帧空间微调和各自 156 个时间系数的再适配。参数相互独立。相对之前原精度回放，所有导出组混淆表绝对差的一半占比均小于 0.029%。同一副本不同优化下的逐体素差异直接比较，单时距最大 81,478 / 103,680,000，约 0.079%。融合归一化、精度与并行累加会影响临界位置。mIoU 仍以各自分折实验的原始结果为准。
- 显存是独立加载第一套副本时 PyTorch 记录的峰值。CUDA Graph 会保留私有池，应同时报告保留量。训练时需要额外的反向、优化器和样本，不能用推理显存换算训练实批。
- 原始单帧 R50 M1 共 44,744,312。加时间头对照 44,744,468。v34 为 44,779,396，v35 为 44,779,332。v35 比单帧多 35,020 个系数，约 0.0783%，其中四个运动拟合值固定。删除 64 个未使用通道值，保留 34,854 个图像学生参数、6 个校正系数和 156 个时间参数。配置与导出文件逐张量核验。

## 复现与使用

```bash
export PYTHONPATH="$PWD"
# 已有 v34.7 的模型和优化器，导出使用原始时间头的版本
python tools/export_priorocc34.py --spatial work_dirs/last399/update-0000052.pt --out work_dirs/spatial.pt
# 有完整的 v34.4 空间与 v35.0 时间拟合时，导出原生投影候选
python tools/export_priorocc34.py --family native --spatial work_dirs/v344_m1/-1/blind.pt \
  --fit experiment_reports/v350/-1 --native-fit experiment_reports/v344_m1/-1 \
  --out work_dirs/native.pt
# 已有两套匹配实验的空间权重时，复测所有六组
python tools/eval/bench_v349.py --root "$ROOT" --store work_dirs/exports \
  --out work_dirs/bench --families m1 prior native
```

```python
from pathlib import Path
import json
from projects.priorocc31 import deploy

path = Path("work_dirs/native.pt")
metadata = json.loads(path.with_suffix(".json").read_text())
model = deploy.load(path, metadata["sha256"], mode="graph")
for frame in observations:
    labels = model.predict(frame)
```

顺序输入 [Frame 定义](../projects/priorocc31/sequence.py)中的未归一化 uint8 图像、原始内参、传感器到自车的变换、截至本帧的两段相对运动与间隔。场景首帧间隔均为零，第二帧只有最近的间隔为正。一个实例仅用于一条按时间顺序到来的流。权重文件是本地导出的模型包，只对可信来源使用。权重无优化器、标签和轨迹。仓库没有托管公开 M1 主干或本机的大模型包。现阶段依赖仓库推理算子、CUDA 与 Triton。

[计划](priorocc_v349_plan.md) · [导出](../tools/export_priorocc34.py) · [接口](../projects/priorocc31/deploy.py) · [计时实现](../tools/eval/bench_v349.py) · [权重来源与显存](../experiment_reports/v349/record.json) · [逐帧计时](../experiment_reports/v349/timings.csv) · [逐类](../experiment_reports/v349/classes.csv)
