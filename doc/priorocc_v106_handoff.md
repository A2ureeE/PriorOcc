# v10.6 分割教师的六种教法

## 2026-12-26 已完成部分

七组两种子空间训练均已完成。详见[六轮曲线](../experiment_reports/v106_curve_report/epoch_means.csv)和[首次达到同种子对照末轮 95%](../experiment_reports/v106_curve_report/thresholds.csv)。单帧无时序均值依次为 plain 13.968、binary 14.028、prob 14.007、edge 13.942、full 13.900、masked 13.519、shared 13.488。缩小教师损失的类别范围没有改善均值。binary 在种子 0 和对照相同，均首次在第 4 轮达标，种子 1 从第 5 轮提前至第 3 轮。计入生成这份缓存的约 69 秒后，两次均未节省总时长。若提前已有标签，边际成本另算。队列顺序、CPU 负载会影响时间。

[原始计数复核](../experiment_reports/v106_binary_history.csv)表明同轮 plain → binary 的 fixed_flux 当前 3D 为 14.233 → 14.325，未来 4D 均值 12.218 → 12.274。当前两种子均提升，未来分别 +0.124、−0.012。四个场景去掉一个后有三组仍然双增，最差转负。[逐类分解](../experiment_reports/v106_binary_attribution.csv)显示卡车贡献超过全部净增量，去掉卡车对剩余 16 类重新取均值，当前与未来的差值为 −0.036、−0.023。尚不能把这个均值当作普遍收益。相对只看当前图片的同权重读出，带历史的 binary 当前和未来分别 +0.216 和 +0.247，行人 +0.204、+0.380，读出也重新拟合。

详见 [行人修复实验](priorocc_v109_plan.md)。前置分类端、原始单帧体素、带历史的最终体素应分开看。已有结果支持保留 binary 作比较，未支持正式租机训练。

## 比较约定 · 2026-12-26 训练前

沿用六路 RGB 和 v9.6 both 结构。学生在深度抬升前先预测 17 类语义，所有组照常接受投影分类和占用监督，推理都不读分割图。两种子 0、1，nuScenes mini 第 5 折，6 个训练场景 242 帧，4 个开发场景 162 帧，其中 138 个未来锚点。冻结图像主干，重跑 plain 作同轮参照。主指标为当前 fixed_flux 的全帧 17 类 mIoU 与 0.5、1、1.5、2 秒等权均值。每项看两种子、逐场景、去掉单场景、动态八类、行人和移动后旧位置残留。关注类别退步和全链路开销。两项平均同时提高才进入复核，单折正结果也仅作筛选。收敛按每轮记录和达到同种子 plain 末轮 95% 的首次时刻观察。

| 组 | 训练时额外提供什么 | 对照问题 |
|---|---|---|
| plain | 无 | 同轮 v9.6 对照 |
| binary | 每像素最优类别汇总为可移动物体和背景比例 | 只教粗分类 |
| prob | 教师原始概率求两组总和 | 保留不确定度能否帮助粗分类 |
| edge | 相邻格类别分布差异 | 能否只传空间布局，绕开类别对应 |
| full | 硬标签汇总到 12 类，学生 17 类归一化 | 教师缺类时的负向压力 |
| masked | 同一硬标签，学生只在 12 类内归一化 | 解除对缺少五类的直接压制 |
| shared | 同一 12 类范围，使用软概率 | 保留不确定度能否帮助细分类 |

额外损失系数固定 0.25，量纲和梯度幅度并未对齐，不能据此给机制排绝对名次。binary/prob 排除天空与火车，采用组内均分梯度，避免直接在同一组内偏向某个类别。并不保证网络更新后组内比例不变。edge 对比步长 16 的邻格，不声称能恢复像素边缘。三种细分类保留有效质量，不会像 v10.3 那样把缺失标签重新放大。分割图只作训练期监督。

[缓存校验](../experiment_reports/v106_teacher_cache.json)记录离线 SegFormer-B2 权重、训练帧和输出摘要。生成耗时约 69 秒，不含权重加载和结果落盘。[运动检查](../experiment_reports/v106_motion.csv)中相机可见且属性明确的 2468 个汽车实例帧有 1589 个停放或暂停，前景不能作为实际运动标签。实际运动继续由历史帧和自车位姿估计。[边界检查](../experiment_reports/v106_teacher_edges.csv)显示格内语义差异的软概率排序 AUC 约 0.629，错移 16 像素仍有 0.627。只能说明粗布局有相关性。

## 执行

核查两类摘要。训练 run.json 的 teacher_sha256 在本轮表示缓存摘要，对应 v106_teacher_cache.json 的 cache_sha256，后者的 teacher_sha256 才是模型权重摘要。硬标签和概率组同时改变了有效质量，粗分类还保留了信号灯和标牌为背景。比较结论限于整套策略。

1. 训练写满 84 行后运行 python tools/eval/report_teacher_stability.py v106 curve。使用新生成缓存的实测秒数，分别列一次性成本和纯训练时间。曲线是单帧空间模型，未拟合历史读出。
2. 时间允许时 CPU 单线程运行 python tools/eval/audit_retained_support.py --group v106。用标准 RGB 缓存核查所有 14 份空间权重，不能给推理注入分割。
3. fixed_flux 以及所有回放完成后，依次运行 python tools/eval/report_teacher_stability.py v106 stability 和 python tools/eval/report_teacher_stability.py v106 compare。相同命令换成 v105 可汇总首表面实验。stability 的场景与剔除场景计数按两种子平均的当前、未来同时严格为正计算。保留原始汇总表核查。离线及运动检查两种子，实图测速只对种子 0。

从仓库根目录使用 WSL avnl，依次运行 tools/eval/prepare_city_teacher.py 和 tools/eval/run_v95.py --experiment v106。已有缓存先校验，不要重写。运行日志 work_dirs/v106_run.log。失败恢复时从首个尚未产生结果的阶段以 --start 和全新 --log 启动。v10.5 完成空间训练后让 v10.6 先做完整对照，之后用 --experiment v105 --start v105_product_fit --log work_dirs/v105_eval.log 补齐未来和回放。单卡不重叠。未通过独立验证前不建议租机。
