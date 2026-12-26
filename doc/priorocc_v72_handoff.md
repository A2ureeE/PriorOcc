# PriorOcc v7.2 与 v7.3 交接

2026-12-26 · 分支 `PriorOcc4D-next` · 先读 [v7 复核、v7.1 和输入核验](priorocc_v7_audit.md)

**暂缓租机。** 双种子小样本上，近远归属对干净输入的独立贡献很小。保留实验代码和反例，默认检测器不切换。下面所有数字来自本地 RTX 5060、既有 FP16 特征缓存、相机可见区域、六轮训练、八场景训练两场景验证。没有用到另存的对时缓存。外部二维先验没有计入推理成本。先验映射与当前标签脚本不一致，完整 trainval、正式检测器续训和 4D 指标未验证。

## 改了什么

`78d1e2e` 的 v7.2 在 J 监督下换了两处。视觉锚点与外部语义按置信度做凸组合，避免外部某类概率为零时抹掉视觉证据。每个像素的各类别再各自给出一个近端比例。若类别概率为 p、比例为 a，近端总量为所有 p×a 之和。以这个总量切分深度 CDF。一个深度格跨越切点时按实际重叠长度混合两个类别池。这样在完整射线上可以同时保留给定的深度和语义边缘分布。裁剪及稀疏化会丢失质量，映射到 BEV 后不能声称仍守恒。无需构造全部深度与类别的笛卡尔积。参数仍为 150129。

## 归属对照

固定整份权重，改变当前和历史帧的分配，独立分配让所有深度共用同一个像素类别分布，反向分配交换近远比例。训练对照 J 的推理仍用原来的联合能量。下表以联合 argmax 为准，ms 和 MiB 从缓存特征计到 logits。

| 方案 | clean mIoU | 固定17 | Geo | 行人 | 漏检时行人 | 全局错类 mIoU | 关闭先验 mIoU | ms | MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| J | 12.307 | 11.939 | 47.73 | 12.60 | 10.64 | 9.90 | 10.58 | 11.59 | 193.1 |
| v7.2 | 12.934 | 12.173 | 47.46 | 12.49 | 9.49 | 9.20 | 11.19 | 11.39 | 191.8 |
| 同权重独立 | 12.915 | 12.155 | 47.45 | 12.52 | 9.55 | 9.33 | 11.32 | 10.69 | 191.8 |
| 同权重反向 | 12.863 | 12.107 | 47.43 | 12.42 | 9.29 | 9.20 | 11.28 | 11.11 | 191.8 |

同权重去掉近远关联只损失 0.019 点。不能把相对 J 的 +0.627 点全部归因于关联。用相同凸组合从头训练独立分配才可衡量训练收益。先验错误时正常分配落后于独立分配。见 `cdd989e` 的 [各场景指标](../experiment_reports/v72_quantile/metrics.csv) 与 [逐帧矩阵](../experiment_reports/v72_quantile/counts.csv.gz)。

## 已排除的捷径

* `072d166` 的按柱解码。所有条件类别的对数概率都不大于零，整根柱子的空闲 logit 严格为正时可以跳过语义线性层和垂直残差。需保留零值处理并列。两种子各两次，从缓存特征到最终标签的四次中位延迟均值为完整 11.73 ms、跳过空柱 12.31 ms。两种子峰值均为 191.2 和 192.5 MiB。每次回放 51840000 个体素，最多四个标签不同，可见区域主指标无变化。动态筛选没有改善整段效率。[时间和计数](../experiment_reports/v72_labels/labels.csv)
* 对已判占用的体素，按中心点投回最正面的有效相机。直接用 16×44 或 256×704 语义替换有效像素，mIoU 仅 8.47 或 8.46。用验证真值挑对的标签才有 15.92 或 15.97。后两个数字只描述互补潜力，严禁当作模型结果。提高语义采样分辨率单独没有足够收益。[原图互补性诊断](../experiment_reports/v72_labels/summary.csv)
* `51e716c` 用训练集混淆矩阵线性化类别 IoU 增量。训练时自行车、交通锥等稀有类交集为零，任何正后验都会产生正增益，导致自由决策几乎全部预测占用，Geo 仅 26.41。维持原有几何再选择类别，clean mIoU 两种子也都下滑。[训练矩阵](../experiment_reports/v72_utility/train.csv) 和 [四种先验对照](../experiment_reports/v72_utility/metrics.csv)

## v7.3 条件语义训练

`afe2575` 在 v7.2 训练目标上加入条件语义 log-IoU。对相机可见且真实占用的体素取 P(类别 | 占用)，按类别累计软交集与并集，只平均本帧 GT 出现的类别的负对数 IoU。无需在空闲位置展开独热标签。这个目标对 free logit 的直接梯度为零，共享特征和最终几何仍可能改变。沿用 v7.2 推理图。两种子分别从头训练。

| 第 0 组 | clean mIoU | 固定17 | Geo | 行人 | 漏检时行人 | 全局错类 mIoU | 关闭先验 mIoU | ms | MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 修复 v7 重训 | 12.656 | 11.912 | 46.90 | 8.25 | 2.76 | 9.68 | 11.31 | 11.60 | 185.5 |
| v7.2 | 12.934 | 12.173 | 47.46 | 12.49 | 9.49 | 9.20 | 11.19 | 11.39 | 191.8 |
| v7.3 | 12.888 | 12.888 | 47.04 | 13.25 | 12.32 | 10.19 | 11.92 | 11.81 | 190.6 |

固定 17 类时 v7.3 相对 v7.2 两种子分别提升 0.761 和 0.670 点。按原口径两者平均差为 −0.046 点，因为 v7.3 对验证集中缺失的类别也产生了非空预测，计分分母从 16 变成 17。正常输入行人精确率 21.86%，召回 26.40%，判空 49.23%。对修复 v7 的行人 IoU 提升伴随精确率下降。错类与漏检改善，尚无推理加速证据。详见 [v7.3 逐帧计数](../experiment_reports/v73_conditional/counts.csv.gz) 和 [按场景回放](../experiment_reports/v73_conditional/metrics.csv)。

## 复跑命令

在 WSL 仓库目录执行，选择未用过的输出目录。权重保留在本机 `work_dirs/v72_quantile1`。主干、缓存和数据路径见前一份交接。

```bash
export PYTHONPATH="$PWD" PYTHONHASHSEED=0
py=/home/azure/miniconda3/envs/avnl/bin/python
"$py" -u tools/eval/eval_real_nuscenes_v7.py --variants Real_v72_quantile --save-dir work_dirs/t --csv work_dirs/t.csv
"$py" tools/eval/audit_priorocc_v7.py work_dirs/t/*.pth --out work_dirs/t_ordered
"$py" tools/eval/audit_priorocc_v7.py work_dirs/t/*.pth --out work_dirs/t_ind --assignment independent
"$py" tools/eval/audit_priorocc_v7.py work_dirs/t/*.pth --out work_dirs/t_rev --assignment reverse
"$py" tools/eval/report_priorocc_v7.py work_dirs/t_ordered work_dirs/t_ind work_dirs/t_rev --out work_dirs/t_report
"$py" tools/eval/probe_priorocc_v7_labels.py work_dirs/t/*.pth --pixel-probe --out work_dirs/t_labels
"$py" tools/eval/probe_priorocc_iou.py work_dirs/t/*.pth --out work_dirs/t_readout --modes clean local_vru_miss global_sem_wrong sem_off
"$py" tools/eval/eval_real_nuscenes_v7.py --variants Real_v73_conditional --save-dir work_dirs/c --csv work_dirs/c.csv
"$py" tools/eval/audit_priorocc_v7.py work_dirs/c/*.pth --out work_dirs/c_replay
"$py" tools/eval/report_priorocc_v7.py work_dirs/c_replay --out work_dirs/c_report
```

## 下一轮验证方式

原两场景是在方法探索中反复使用的开发集。为减少对同一组合的依赖，`e6fae77` 加入按场景轮换。每组都需重训，权重保留同目录的 run.json。原划分为第 0 组，其他组不得复用第 0 组的权重。每帧只在一组作验证。五组仍共享同一批 mini 样本，不能当作独立外部测试集。

| fold | 留出场景 | 训练 / 验证帧 |
|---|---|---|
| 0 | 0103、0916 | 323 / 81 |
| 1 | 0061、0553 | 324 / 80 |
| 2 | 0655、0796 | 323 / 81 |
| 3 | 0757、1094 | 323 / 81 |
| 4 | 1077、1100 | 323 / 81 |

### 已跑的两组

第 1 组将 0061、0553 整场移出训练。两个版本都从原始缓存的相同初始化重训，实际命令只选 `Real_PriorOcc_v7_Unified Real_v73_conditional`，本机权重在 `work_dirs/v73_fold1`。两个种子 clean mIoU 分别为 11.930 → 13.180、11.276 → 13.793，平均 Geo 57.90 → 56.55。第 1 组推理延迟均值 11.67 → 11.63 ms，峰值 182.7 → 188.4 MiB。[逐场景结果](../experiment_reports/v73_fold1/metrics.csv) · [逐帧计数](../experiment_reports/v73_fold1/counts.csv.gz)

将第 0、1 组按种子合并互不重叠的 161 帧留出预测，17 个占用类都有 GT。每帧都由没有在该场景训练过的 mini 分支预测，两组使用不同权重。下表只能用于开发期比较，不能作为单个模型在完整验证集的成绩。合并时检查重复帧、缺失场景和逐帧 GT 边际计数。[汇总结果](../experiment_reports/v73_pairs01/pooled.csv) · [每类 TP、预测量和并集](../experiment_reports/v73_pairs01/classes.csv)

| 合并 161 帧 | clean mIoU | Geo | 行人 | 漏检时行人 | 全局错类 mIoU | 关闭先验 mIoU |
|---|---:|---:|---:|---:|---:|---:|
| 修复 v7 | 11.680 | 50.43 | 5.19 | 1.54 | 9.22 | 10.15 |
| v7.3 | 13.529 | 50.13 | 13.99 | 12.44 | 10.95 | 12.58 |

合并后两种子的增量为 +1.485、+2.215 点。按固定 17 类逐场景看，四场景 × 两种子均提高，但只有四个不同场景。卡车 10.16 → 20.77，摩托车 0 → 5.32。植被 21.29 → 18.75，人造物 19.70 → 18.15，公交车 13.24 → 12.56，行人精确率 35.36% → 27.67%。自行车仅 0.03，路障和拖车仍为零。该比较同时包含 W、J、近远分配、先验混合和条件训练，不能拆分归因。

```bash
"$py" tools/eval/report_priorocc_v7.py experiment_reports/v71_joint experiment_reports/v73_conditional experiment_reports/v73_fold1 --out work_dirs/pooled01 --pool Real_PriorOcc_v7_Unified Real_v73_conditional
```

### 预训练重叠风险

本机 flash 环境中 `nuscenes.utils.splits.create_splits_scenes()` 的 train 与 mini 交集为 0061、0655、0757、1077、1094、1100，val 与 mini 交集为 0103、0553、0796、0916。轮换时 0061 等场景可能在主干预训练中出现。主干文件 `flashocc-r50-256x704.pth` 的 SHA256 为 `99f08ddb759f29adb31a6dcae088f9b159a756db56e533f3d5b65d411c75021b`，只有 epoch、state_dict、updates 三个顶层键，无法凭此确认预训练样本。不要将轮换结果描述成与预训练独立的泛化验证。

另设 `--fold 5` 按完整划分与 mini 的交集做六场景 242 帧训练、四场景 162 帧验证。它与轮换划分重叠，禁止交叉合并。优先在这个划分做结构决策前的压力测试，再使用真正独立数据。该划分无法排除预训练来源不明带来的风险。

下面演示第 1 组。若切换到对时缓存，训练与回放都加 `--cache work_dirs/mini_aligned.pt`，并同时重训相应对照。先验来源、时间对齐、网络和目标函数分别改动。按种子先汇总每帧混淆矩阵再计算跨场景 IoU，同时记录各场景结果。不要直接平均不同分母的各组 mIoU。

```bash
"$py" tools/eval/eval_real_nuscenes_v7.py --fold 1 --variants Real_PriorOcc_v7_Unified Real_v72_quantile Real_v73_conditional --save-dir work_dirs/rot1 --csv work_dirs/rot1.csv
"$py" tools/eval/audit_priorocc_v7.py --fold 1 work_dirs/rot1/*.pth --out work_dirs/rot1_replay
"$py" tools/eval/report_priorocc_v7.py work_dirs/rot1_replay --out work_dirs/rot1_report
```
