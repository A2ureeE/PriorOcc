# v18.0 在真实相机输入上复核高度对照的边际

**逐格取对数会给两个对照引入额外差别。当前的同柱缩放消除了这一混杂因素。** [高度读出](priorocc_v180_vertical.md)的核心问题是模型能否用好某一类落在哪些高度的信息。若打乱高度关系时同时放大了某类总信号，分数变化就可能来自放大本身。

## 比较方法

[CPU 程序](../tools/eval/v180_margins.py)在每个 mini 训练景取合法训练起点中间一帧，使用原始六路 RGB，按 [v17.3](priorocc_v173_full.md) 的标定和输入顺序构造。使用共同的 FlashOcc 图像主干与 v9.6 的两套空间初值。六张不同的六路观察各跑两个种子，合计 12 次，未读取标签、点云或验证图像，也未拟合参数。平均每次覆盖 12,783.5 根柱，其中 79.56% 有多个高度格接收到语义证据。

保持同一帧空间预测和入选点，比较 joint_z 与两种对照。coarse_z 只去掉四格一组内部的类别与高度对应，product_z 去掉全柱的对应。三种输入计算分别为原始表 M、原方案先做独立乘积再逐格计算 log(1 + 17M / (0.25 + 总量))，以及当前方案先对同一柱统一乘 4 / (0.25 + 总量) 再做独立乘积。当前方案实测使用[真实滤波器](../tools/eval/vertical_v180.py)的中心单位脉冲，把核接收到的每个输入值原样输出，逐元素核对。

类别偏差先在每柱内沿高度求和，高度偏差沿类别求和。两列均取与同方案 joint_z 的差值绝对值之和，再除以该帧 joint_z 总量。不同柱上的相反变化无法抵消。完整表一列直接计算逐格相对 L1 差异。表中各项是 12 次检查的等权平均。

| 对照 | 输入 | 总量变化 % | 类别偏差 % | 高度偏差 % | 完整表差异 % |
|---|---|---:|---:|---:|---:|
| coarse_z | 原始表 | <0.000001 | 0.000004 | 0.000005 | 26.14 |
| coarse_z | 逐格对数 | +1.30 | 1.49 | 2.82 | 20.85 |
| coarse_z | 统一缩放 | <0.000001 | 0.000003 | 0.000004 | 21.22 |
| product_z | 原始表 | <0.000001 | 0.000006 | 0.000006 | 54.92 |
| product_z | 逐格对数 | +4.24 | 4.63 | 6.21 | 50.00 |
| product_z | 统一缩放 | <0.000001 | 0.000005 | 0.000006 | 49.98 |

统一缩放时，所有单次检查的两项边际偏差均低于 0.000006%。完整表仍然显著不同，说明对照确实干预了对应关系。这个结论仅适用于同一份相机证据进入高度滤波器的时刻。各臂独立训练后，原始语义和深度也会变化。预检无法证明 mIoU、显存或时延受益。

[逐帧数据](../experiment_reports/v180_margins/frames.csv) · [均值与极值](../experiment_reports/v180_margins/summary.csv) · [输入和源码摘要](../experiment_reports/v180_margins/sources.json) · [单元测试](../tests/test_v180_margins.py)

~~~bash
export CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD"
python -B tools/eval/v180_margins.py --root "$NUSCENES" --out work_dirs/check_height_margins
python -B -m pytest -q tests/test_v180_margins.py tests/test_vertical_v180.py
~~~
