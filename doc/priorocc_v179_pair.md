# v17.9 离线核对两次 v17.5 训练和验证

[训练与验证](../tools/eval/student_run_v175.py)各自结束后，再用[配对工具](../tools/eval/pair_v179.py)和[独立计分程序](../tools/eval/counts_v179.py)检查两边是否可比。默认从每个训练目录的 evaluation 读取分数和混淆矩阵。无需原始图像或 GPU。

## 使用方法

在仓库根目录的 avnl 环境运行。以下名称代表已经完成的两次训练，输出目录必须尚未创建。每个种子单独比一次，另一个种子把三个目录名末尾的 0 换成 1。

~~~bash
export CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD"
python -B tools/eval/pair_v179.py \
  --reference work_dirs/v175_reflect_0 \
  --candidate work_dirs/v175_joint_z_0 \
  --require-checkpoint \
  --out experiment_reports/v179_pair_0
~~~

独立重评可用 --reference-eval 和 --candidate-eval 分别指定包含 scores.json 和 counts.npz 的目录。保留两份 run.json、student.json、student.pt、current.json 和 current.json 指向的最后一个 slot 文件。传入 --require-checkpoint 时缺少末步断点即停止。若只保存了最终学生和分数，可省去这个开关，工具会尽量核验仍在的断点，在 audit.json 记录 checked_both_slots。缺失一边时不能确认两次训练的访问记录和优化器配置相同。

mini 默认配对[已归档索引](../experiment_reports/v173_index/manifest.json)。完整 trainval 需传 --index，路径为[窗口审计](../tools/eval/audit_windows_v173.py)导出的目录。建议制作索引时加 --check-weights，方便对照训练集标签计算出的类别权重。复制数据前后另做[原始内容检查](priorocc_v173_content.md)。

## 不一致时停止

- 两边须有相同的训练和验证清单、种子、真实 batch、轮数、采样数、学习率、软件版本和公共代码摘要。各个方法只能增加自己登记的代码文件。关闭镜像的 longer 只能与自身或 reflect 比较，避免同时更换数据增强和方法。
- mini 热启动逐种子核对 v150 的编码器、空间权重和时序配置，并确认六个起始场景都属于训练侧。[v136 的另一份时序配置](../experiment_reports/v136/base_winner/Real_v96_both_0.json)和标准起点引用了相同空间权重，直接替换它会改变时序头。
- 逐轮核对样本数、保留短尾批次后的更新数、分项损失和方法标记，拒绝额外教师项。核对学生的 445 项公共张量名称、形状、数值类型、有限值、类别权重与冻结 BN。v180 单独检查新增的 17 × 2 × 9 参数，以及语义和占用两组核是否均已更新。空间 BN 在 mini 热启动时从 1452 计数，纯 backbone 从 0 计数。
- 有末步断点时，对照存档学生与断点所有张量、学习率进度、优化器参数组和训练访问次数。检查访问字典的插入顺序是否匹配第一轮打乱顺序。后续每轮的实际读入顺序没有单独留档。
- 重建两个拆分的场景链、历史、未来与可评分时刻。拒绝训练和验证样本或场景重叠。核对逐帧、逐步可见真值的 18 类计数，包含未来第 k 步与第 i+k 帧当前真值的一致性。mini 还与 v150 归档逐项比较。类别计数不能验证逐体素坐标或原始图像内容。

## 结果与证据范围

summary.csv 给出候选减参考的百分点差。3d 覆盖所有当前帧，matched_3d 只保留可以评分未来的起点。固定 17 类 mIoU 不含 free，空并集按零分计算。四个未来时刻先各自汇总混淆矩阵，再对四个分数等权平均得到 avg。另有几何、八个动态类、小类、行人精度与召回、公交和卡车混淆率。分母为零时的零值须结合真实类别支持解释。

classes.csv 的 avg 行将四步真值体素数相加，IoU 仍按四步等权平均。scenes.csv 记录单景，leave_one_out.csv 每次移去一景后从剩余计数重算。若只有部分验证场景与训练共用采集日志，会增列排除全部共享日志的结果。audit.json 保存身份、摘要和可验证范围。v175 最终文件没有完整计时与峰值显存记录，不能从这里推断速度改进。预训练数据出处也需单独查证。

[测试](../tests/test_pair_v179.py)以临时合成目录覆盖错配和正常路径，直接核对 v175 的各模式代码清单。真实 v150 存档的两个种子分别回放 162 个当前帧和 138 × 4 个未来评分项，独立计算与原计分函数一致。两份真实 v175 完整训练与验证尚未成对生成，本次没有新增训练精度结论。

~~~bash
python -B -m pytest -q -p no:cacheprovider tests/test_pair_v179.py
~~~
