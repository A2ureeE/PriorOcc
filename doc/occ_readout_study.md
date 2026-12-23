# 前置 2D 语义能否改善最终的三维占用判断

[全视锥复测](semantic_passage_study.md)增加了物体内部和遮挡区的解析标签，比较前置类别在表面之前、表面之后和两侧的作用。

后续针对语义与深度错位、行人分类和历史帧误匹配做了[分区语义校正实验](semantic_registration_study.md)，含独立复测与共同偏移的反例。

**在受控模拟中可以，真实数据仍待验证。** 把同一图像格里不同距离的证据投向略有差别的方向，三轮重新训练的九类 mIoU 分别提高 2.82、2.89、0.94 个百分点。第三轮同时加入深度误差、语义模糊和相机位置变化。三轮共 13 对初始化，方向一致。没有运行 nuScenes，也没有用这些数字估算真实涨点。

## 方法取舍

假设一个格子左边是近处的车，右边是远墙。只把车分给近处、墙分给远处，二者依然沿着同一条中心线投进三维。现在复用同一次邻格比较，既区分类别在近处还是远处，又将两个距离的投影分别向左、向右移动。每个深度格只投一个点。2D 语义在投影前已进入特征和深度网络，并决定不同距离携带的类别信息。固定深度时，位移本身由深度分布决定。这两个作用要分别验证。

- 沿用 [格内投影公式和实现](subcell_study.md)。正式分支的 `subcell` 同时影响当前帧和两帧历史。保留前置 2D 语义、SGDM 和深度校准。删除原来的可学习排序卷积，相对 Next 少 1,105 个参数。没有额外的 3D 网络。
- 新增实验配置 [priorocc-4d-next-subcell-lean.py](../projects/configs/priorocc/priorocc-4d-next-subcell-lean.py)。训练和推理都跳过分类之后的 XYZ 高度修正。17 个增益值冻结，保留权重键。默认 Next 保持不变。
- **保留完整 subcell 作为准确率候选**。去掉末端修正，在第一轮只损失 0.007 个点，在带噪声的第三轮损失 0.152 个点。精简版适合测省下的运行时间和显存。没有 CUDA 端到端计时。
- 放弃另一个试验方案。让高度修正直接参与空闲与占用的竞争，第一轮完整重训后只多 0.047 个点，95% 场景区间 [−0.072, +0.159]。同一模型训完后关闭这条路径却损失 0.446 个点。模型会利用一条路径，仍可能在删掉它重训后补回效果。

## 三轮配对训练

表内只改变投影位置，两边都使用局部语义分配，都关闭末端修正并分别重训。数值为模拟九类 mIoU，差值和区间单位为百分点。

| 试验 | 训练 / 测试场景数 | 初始化 × 步数 | 中心 | 格内 | 差值 | 配对场景 95% 区间 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [初试](../experiment_reports/occ_readout_validation.csv) | 48 / 64 | 3 × 400 | 65.09 | 67.91 | +2.82 | [2.43, 3.19] |
| [换场景重训](../experiment_reports/occ_readout_confirmation.csv) | 64 / 96 | 5 × 800 | 68.08 | 70.97 | +2.89 | [2.56, 3.21] |
| [带噪声重训](../experiment_reports/occ_readout_stress.csv) | 64 / 96 | 5 × 800 | 53.88 | 54.82 | +0.94 | [0.76, 1.10] |

第二轮共 635,339 个已标注体素，错误填入空地的数量从平均 35,317 降至 28,731，减少 18.65%。漏检从 5,743 降至 5,592。第三轮共 654,772 个体素，误填从 80,391 降至 77,336，漏检从 10,897 降至 10,307。第三轮正确判为占用但分错类的数量几乎持平。三轮是不同训练协议，不能把跨行差异全归因于某一种噪声。

**不能声称所有类别都改善。** 第二轮卡车 +10.72、汽车 +6.34，路面 −0.21。第三轮卡车 +4.25、汽车 +2.06，路面 +0.04。行人三轮依次为 −2.06、+0.36、−0.10。为避免背景压低小物体，曾试过取消语义列归一化。第二轮该修改导致总体 −1.04、行人 −1.53，已放弃。

## 收益来自哪里

在第三轮中固定前置输入、训练预算和测试目标。把每个深度的位移反向，保持移动距离和类别分配不变。再单独训练一个 3×3 卷积、ReLU 和 1×1 卷积组成的排序器。它使用同一套深度和语义分布，训练 300 步，得到的排序器在两种投影位置间共享并冻结，随后各自训练分类器。这个对照使用额外训练监督，和真实 Next 的视觉排序头有区别。

| 排序方式 | 中心投影 | 格内投影 | 反向移动 |
| --- | ---: | ---: | ---: |
| 邻格直接估计 | 53.885 | 54.821 | 53.225 |
| 卷积预测 | 54.044 | 54.860 | 未跑 |

卷积预测的类别次序固定时，改变投影位置依然提高 0.816，区间 [0.638, 0.984]。相同格内位置下，邻格估计比卷积低 0.038，区间 [−0.185, +0.120]。**有证据支持位移方向，尚无证据证明新排序更准确**。单个深度占满全部概率时，唯一有效点的位移为零，语义条件分配也会退化。此极限已写入单测。

### 模型还用不用语义

第二轮结束后，把每张图上每类概率都替换为该类空间均值，保留每张图的类别比例，抹去位置信息。原分类器从 70.97 跌至 16.38。从头训练一个全程只能看到空间均值的分类器，得到 39.29。这个简化模型只有语义和几何输入，缺少真实网络中可替代语义的 RGB 特征。此实验仅证明简化模型在训练结束时仍利用空间语义。

更严格的对照是保留所有位置上的 2D 语义，只关闭类别与深度的配对。固定格内位置，开启配对的收益如下。

| 条件 | 对齐 | 向右错开一个特征格 |
| --- | ---: | ---: |
| 第二轮 | +1.57 | −0.79 |
| 第三轮 | +1.02 | −0.28 |

语义和深度错位会让配对适得其反。位置收益与配对收益共享一个终点，不能相加。真实评估中需要先核对图像增广、标定与先验的对齐，再检查小目标和边界。

## 可以复核的实验定义

[probe_occ_readout.py](../tools/eval/probe_occ_readout.py) 复用仓库里的投影、CPU BEVPoolv2 和高度修正。采用单个针孔相机，路面、人行道、远墙和 19 个随机长方体。每个 16×16 特征格中抽取 64 个像素样本，随机拆成不相交的 20 个深度、20 个类别和 24 个监督样本。三轮训练场景种子起点分别为 0、10000、15000，测试起点为 5000、12000、18000。

- 可见表面按 0.4 米体素投票。沿相机深度方向在表面前 0.8、1.6、3.2、6.4 米取空闲样本。表面优先于空闲，类别最高票并列、视野外及未知位置不计。只评有标签的体素，未覆盖整幅 Occ3D 空间。
- 二维特征由 17 类投影质量按列归一化，再加投影总质量和加权射线纵向坐标构成。稀疏读取 3×3 邻域，32 维 ReLU、64 维 Softplus，输出 16 个高度各 18 类。每步有放回采样 1,024 个体素，用类别频率平方根倒数加权交叉熵。各对照共享初始化与采样序列。没有训练真实图像主干、SGDM、时序网络和完整占用头。
- 第三轮对每张图随机移动相机在水平网格里的相位，两轴各在 ±0.2 米内，标签和投影同步变换。每个特征格独立随机平移 −1、0 或 +1 个深度档，每档 0.5 米，再按 1/4、1/2、1/4 分给相邻深度。类别概率混合一半邻域 3×3 均值。这套扰动同时用于训练和测试。第三轮 CSV 的 clean 表示没有额外语义错位，仍含上述扰动。没有按真实传感器校准噪声。
- 每个种子先汇总混淆矩阵再计算九个模拟类别的平均 IoU，空闲仅参与错判统计，随后对种子取均值。对整场景配对重采样 2,048 次，每次重算 IoU。区间仅描述给定训练结果下的模拟场景抽样误差。各随机种子的差值在 CSV 中独立列出。
- CSV 中 independent 表示把同一格的语义分布分给所有深度，lean 表示全程关闭末端修正，off 表示训练结束后关闭，joint 表示允许高度修正改变空闲决策。anonymous 抹去语义位置，raw 取消列归一化，learned 使用卷积排序，opposite 反转位移。报告内的 false_fill、missed、wrong_class 都是平均个数。

### CPU 复现

在仓库根目录运行，使用 PyTorch 和 NumPy。单机按顺序执行，无需下载数据。

```bash
p=tools/eval/probe_occ_readout.py
python "$p" --modes center subcell subcell-joint subcell-independent center-independent subcell-lean center-lean subcell-independent-lean \
  --noise clean blur shift --output work_dirs/readout.npz
python "$p" --summarize work_dirs/readout.npz --output work_dirs/validation.csv
python "$p" --modes center-lean subcell-lean subcell-raw-lean center-raw-lean subcell-independent-lean subcell-anonymous-lean \
  --noise clean blur shift anonymous --train-start 10000 --train 64 --start 12000 --test 96 --steps 800 --seeds 5 \
  --output work_dirs/repeat.npz
python "$p" --summarize work_dirs/repeat.npz --output work_dirs/confirmation.csv
python "$p" --modes center-lean subcell-lean subcell-independent-lean center subcell center-learned-lean subcell-learned-lean subcell-opposite-lean \
  --noise clean shift --train-start 15000 --train 64 --start 18000 --test 96 --steps 800 --seeds 5 --perturbed \
  --output work_dirs/stress.npz
python "$p" --summarize work_dirs/stress.npz --output work_dirs/stress.csv
```

## 真实数据上的决定性检验

本机缺少 nuScenes、Occ3D、训练权重和 CUDA。下列命令供后续复现，本轮没有执行。现有启动器仍一次训练一个配置。使用相同初始权重、同一训练计划和独立工作目录对比 base、local、subcell。base 判断相比现有 Next 的净提升，local 与 subcell 只差投影位置。分开看原始验证集上的当前 3D 和可预测未来的子集上 0.5、1、1.5、2 秒的 4D。

```bash
export NEXT_VARIANT=subcell
bash tools/run_4d_next.sh train
for mode in 3d 3d-center 3d-independent 3d-flat-prior eval eval-flat-prior; do
  bash tools/run_4d_next.sh "$mode" 0 || exit 1
done
dir=work_dirs/priorocc_4d_next-subcell
python tools/eval/check_4d.py --paired-3d "$dir/epoch_3_ema_3d-center_0.json" "$dir/epoch_3_ema_3d_0.json"
```

- 上面的命令以同一个检查点做干预。3d-center 关闭格内位移。3d-independent 保持位移，关闭类别与深度的关联。flat-prior 在图像融合前用各视图各通道的空间均值替代语义 logits，连同历史帧一起干预。模拟实验均值作用于概率，两者幅度不能直接比较。可对每轮保存的 EMA 权重重复前置干预，追踪语义依赖是否随训练消失。
- 同权重干预能揭示依赖程度。净增益需要用分别重训的 local 与 subcell 报告，以及 base 与 subcell 报告运行同一条 `--paired-3d` 命令。检查帧序列摘要、数据规模和各场景真值计数，用整段驾驶场景配对重采样 4,096 次，不能把相邻帧当作独立样本。只有子集时 full 为 false。
- 判定顺序为完整验证集 3D mIoU、占用 IoU、静态六类、行人及弱势交通参与者、未来各时刻表现和单卡开销。若相对 local 的区间跨零，证据不足以确认位移收益。若仅胜过 local、没有胜过 base，不能宣称改进了原始 Next。若收益仅来自大车或行人持续下降，不将实验配置升为默认。4D 目前只做了带替身依赖的前后向测试与缓存一致性检查。
