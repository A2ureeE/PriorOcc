# PriorOcc4D-next 研究交接与下一步

2026 年 12 月 25 日 · 分支 `PriorOcc4D-next` · 本文核对的代码版本 `00aab26`

## 接手先看这三点

1. **主线仍是二维语义先验前置。** 最值得验证的改进是让同一图像格里不同像素的类别和距离保持对应。例如，近处的行人和远处的路面共用一个图像格时，模型应把两者放到各自的三维位置。首先看当前帧 3D 占用，再看这份对应关系能否帮助历史融合和 4D 预测。
2. **下一步先确认图像里还剩多少位置信息。** 本地模拟表明，保留正确上下位置时，细带和整体分数可以一起改善。只靠整格语义和深度反推位置，横带收益消失。眼下最重要的问题是现有图像特征能否学出足够准确的位置。

快速导航　[版本选择](#variants) · [实验结果](#findings) · [下一步研究](#plan) · [单卡执行清单](#run) · [代码索引](#index)
3. **暂不替换默认配置。** 保留 SGDM、R50、六相机、三帧输入和单卡 4090 预算。优先复用已有分类头和投影计算。候选方法需要同时交代整体 mIoU、道路和人行道双向误判、行人及两轮车、几何 IoU 和端到端开销。

已有代码、CPU 测试和模拟结果。**新版还没有真实 nuScenes 全验证集成绩，也没有 4090 整网耗时和训练显存实测。** 归档 ep10 的真实成绩属于旧模型。下文的模拟增量不能加到旧分数上。

## 1. 从原仓库到现在

| 环节 | 原有做法与问题 | 当前实现和取舍 |
|---|---|---|
| 二维先验 | 原版已有前置语义、深度引导和语义运动预测。同一图像格的类别分布在不同深度间容易重复 | 保留前置语义与 SGDM。Next 进一步学习类别和深度的对应，向当前帧三维特征及历史匹配提供语义证据 |
| 三维学习 | 只关心最近表面时，同格较远类别容易丢失 | 用不同像素提供的近远可见表面监督。比较真实配对与交换类别后的分数，再比较真实表面与已确认空闲的位置。未观测区域不当作空闲 |
| 细小结构 | 整格平均容易把小区域抹平，整体放大弱类别也会误伤邻近区域 | 可选方案将同格证据投向多个空间位置。最新地面实验复用原分类头的四组通道，按三维投影坐标读取上下差异，只改道路和人行道两路输入 |
| 历史与未来 | 旧最终配置使用 PCF 等独立运动估计与预测路径 | Next 使用共享的同类双向匹配，允许找不到对应。对齐后融合历史，也用来预测未来 0.5、1、1.5、2 秒。旧版 1、2、3 秒成绩不能直接横比 |
| 训练与成本 | 旧流程有分阶段训练和未来动态类手工加权 | Next 从 ep10 EMA 热启公共层，单次联合训练。监督当前帧类别和几何，在可靠位置限制部分未来损失的冲突梯度。三轮是单卡成本预算，尚未证明收敛 |

**训练和推理要分清。** 训练使用 SegFormer 离线伪标签，以及 LiDAR 投影和可见 Occ3D 标签提供的实测监督。推理从相机特征产生前置语义，使用标定和已有位姿。真实教师漏标、内部语义头丢失位置、投影放错距离、最终分类器改错类别，需要逐步区分。

<a id="variants"></a>

## 2. 哪些版本值得保留

| 版本或 `NEXT_VARIANT` | 用途 | 接手建议 |
|---|---|---|
| `PriorOcc-4D` · `fbafe45` | 原仓库本地归档，来自上游 `3c64d28` | 查原始结构和历史结果 |
| `7397e05` | Next 引入深度与类别联合分配前的存档 | 追溯改动。新旧参数布局不同，不直接续训 |
| [base](../projects/configs/priorocc/priorocc-4d-next.py) | 当前默认 Next，包含联合分配、体素高度校正、共享时序匹配 | 真实端到端主线的首个参照。默认不会开启下列实验 |
| [directional](../projects/configs/priorocc/priorocc-4d-next-directional.py) → [footprint](../projects/configs/priorocc/priorocc-4d-next-footprint.py) | 在轻量配置上比较单点与三点空间投影 | 检验固定投影次数时，语义和深度共同选择位置是否值得。两者均与默认 Next 有其他差异 |
| [footprint-ground](../projects/configs/priorocc/priorocc-4d-next-footprint-ground.py) | 三点投影加三帧整格地面查询，实验表中叫 `sharp` | 最新细带实验的匹配参照。它和原始仓库是两个不同的对照 |
| [footprint-clipped](../projects/configs/priorocc/priorocc-4d-next-footprint-clipped.py) | 同一套三点投影，使用四行语义和连续坐标读取地面类别 | 当前细带候选。保留每行道路与人行道的合计概率，允许两类之间重新分配，无新增可训练参数 |

`base` 与 `footprint-clipped` 的差值反映整套方案变化。要单独判断四行位置是否有用，应在同一份 clipped 权重上清零或上下翻转四行差异，再做 sharp 和 clipped 的独立重训对照。

<a id="findings"></a>

## 3. 最有用的证据与反例

### 先分清丢的是位置、类别还是占据本身

[早期错误拆分](occ_errors.md)中，弯道模拟的非空目标错误里，约 64% 被判为空，约 36% 被判成其他类别。道路误判大量出现在遮挡区域，行人同时有漏空和近邻误报。类别配对能解决其中一部分问题，漏空时还要检查深度和投影覆盖。不能把所有问题归咎于 SegFormer 或边界模糊。

[三点投影研究](semantic_footprint_study.md)在两批模拟中比较 footprint 与 directional，四种布局的九类 mIoU 分别提高 1.06–1.07 和 0.65–0.73 点。这组试验没有直接提供行位置。后续引入三帧地面查询后，整块道路改善，细带却更容易消失，因此把细带作为单独的验收项目。

### 最新细带实验

两批各 48 个训练场景、64 个测试场景，七种布局复用同批场景，每个三维分类器分别用三个随机种子训练。输入为模拟单前视三帧，输出为小型三维分类器的九类占据 mIoU。下表比较 clipped 与 sharp。**直接保留行位置**使用同一批稀疏二维语义采样点的上下次序，真实图像网络能否提供这种质量仍未知。

| 指标 | 第一批 | 独立复测 |
|---|---:|---:|
| 七种布局整体 mIoU 变化 | +0.39 至 +1.09 点 | +0.29 至 +0.98 点 |
| 1.6 米横带配对正确率 | 1.31% → 11.82% | 2.46% → 16.45% |
| 0.8 米横带配对正确率 | 0.53% → 3.00% | 0.51% → 3.10% |
| 用粗输入预测行位置，1.6 米横带配对正确率 | 1.13% | 2.08% |
| 反向加入窄路，未改动人行道误伤率 | 0.72% → 1.06% | 0.74% → 1.03% |
| 独立重训后摩托车 IoU 变化 | −0.17 至 +0.15 点 | −0.51 至 −0.36 点 |

配对正确率要求原场景和改标后的同一三维位置都答对，分母含被遮挡位置。人工改标不改变几何。该指标不能替代行人召回率，也不能证明细杆或路缘高度得到恢复。

- **位置线索是瓶颈。** 复测将行差异减半、清零、上下反转，1.6 米横带正确率依次为 7.24%、2.15%、1.45%。只从粗输入预测位置时，复测整体 mIoU 还降低 0.68–1.30 点，其中一次初始化严重退化。
- **共享训练值得单独检查。** 固定 sharp 的三维分类器，仅更换为保留行位置的输入，两批摩托车 IoU 变化缩小到 −0.03 至 +0.05 点，整体 mIoU 仍提高 0.18–1.07 点。这支持排查重训的影响，尚不能证明发生了特定的梯度冲突。
- **算力有代价。** 单线程 CPU、三帧各六相机的局部测试中，含末层分类器的地面查询中位数由 22.60 增至 24.04 毫秒，增加约 6.4%。旧四行实现为 28.08 毫秒。未计入主干、主投影、BEV 编码和 4D 预测。

证据可查 [完整细带研究](thin_structure_study.md)、[第一批明细](../experiment_reports/thin_structure.csv)、[复测明细](../experiment_reports/thin_structure_repeat.csv)和[逐次耗时](../experiment_reports/thin_structure_timing.csv)。

<a id="plan"></a>

## 4. 接下来按什么顺序做

### 现在没有 AutoDL，先做一个能改变决策的实验

**第一任务是测清图像位置允许错到什么程度。** 在[现有窄带实验脚本](../tools/eval/probe_thin_structure.py)上扩展对照，保持原来的整格类别、深度、相机、三维位置和读出权重相同，只扰动格内四行的顺序。将相邻行错位与完全丢掉行差异分开。过去已经做过减半、清零和翻转，不需要再重复一遍。

- 用不同于已用场景的新编号，预先固定扰动强度和随机种子。按近远距离、带宽和遮挡分组，对同一批场景做配对比较。
- 每档同时记录混合格位置识别、九类 mIoU、几何 IoU、窄带配对正确率、未改动区域误伤，以及行人、摩托车的漏空和错类。保留逐场景结果，避免只看均值。
- 交付一张“位置错误比例与三维收益”的对照表。若轻微错位就让收益消失，暂停四行细化，优先检查已有图像特征和二维监督。若在合理误差下仍有收益，再用真实样本测落在哪一档。模拟中人为扰动的比例与真实错误分布不能直接画等号。

**第二任务是定位摩托车回退。** 先复用相同模拟输入，分别固定分类器、只重训分类末层、全部重训。按初始化记录变化，检查错误从摩托车流向空闲、其他前景还是地面。如果只有全量重训才下降，再比较共享参数的训练变化。暂不增加小目标专用注意力头，也不直接提高动态类权重。

### 有数据后，先排查二维信息，再花训练预算

1. **查教师。** 在同一批带投影关系的训练样本上统计道路、人行道和行人的二维标签覆盖。确认类别映射、裁剪、翻转、相机顺序、忽略标签和深度对齐。比较实测表面提供的监督与伪标签提供的监督。二维缺失时先定位输入问题。
2. **查内部特征。** 路面同格出现两类且深度不同的位置最有区分力。比较二维像素标签、整格类别、保留上下位置后的结果。若原始 PNG 能区分、整格不能，才有必要保留位置。若 PNG 已经漏掉，优先检查生成与下采样流程。训练集排查只用于定位原因。
3. **只够一次完整训练时，先跑默认 Next。** 保持公共层初始化和单卡预算不变。同一检查点比较正常、独立分配、反向分配。若去掉或颠倒配对关系后没有稳定损失，先检查模型是否实际利用了它。不要仅凭近远配对正确率写出整体提分结论。
4. **确认地面位置有信息后，再验证 clipped。** 先对 clipped 同一检查点做行差异清零、翻转和切回 sharp 三项干预。若正常预测在混合格和整体上都有价值，再按同样预算单独训练 footprint-ground。这样才能分开位置、采样方式、行监督和重新训练的影响。
5. **最后看 4D 和效率。** 当前帧先比较原始验证集的 17 类 mIoU。未来预测用相同历史条件与锚点，另报四个时刻的结果。与旧 ep10 只比较共同样本及共同时间点。测量端到端延迟、显存、吞吐和历史缓存命中，保留无缓存对照。

### 哪些结果会改变研究方向

| 观察到的结果 | 下一步决定 |
|---|---|
| 近远配对改善，整体 mIoU 和几何不动，漏空仍多 | 转查射线的深度覆盖和空间投影，按命中、漏空、误填、错类拆分。优先比较 directional 与 footprint |
| 位置清零或翻转后几乎不变 | 核对行信号强度、标签对齐和输入是否被网络利用。暂停调节投影公式 |
| 横带找回更多，但未改动的人行道被道路吞掉 | 同时报正向和反向改标，核对误伤体素的数量、比例和距离。保留原基线 |
| 只有重训后摩托车或行人下降 | 优先隔离共享训练带来的影响。固定权重的诊断结果不能代替重训验收 |
| 当前 3D 提升但 4D 或效率显著回退 | 先测历史匹配、投影和解码各段成本，在同权重下验证缓存或推理裁剪，再决定是否合并 |

**建议的合并标准**　同样数据与预算下，真实全量验证的 17 类 mIoU 有可重复的正增益，按场景配对的区间支持提升，关键交通类别没有稳定退化，单卡训练能完成，整网成本可接受。收益接近波动时优先换初始化复核。只改善少量人工窄带或局部耗时时继续保留实验配置。这里没有预设已达到的精度或帧率目标。

<a id="run"></a>

## 5. 最小执行清单

以下命令在仓库根目录执行。真实训练命令供 Linux 环境使用，交接时没有运行。先确认机器上有包含 `00aab26` 的代码。交接前本地分支相对已记录的远端跟踪引用 `a61ed11` 领先 39 个提交，未在线核实远端。换机器时先核对版本，避免使用缺少实验配置的旧副本。

### 本地核对

```bash
git status -sb
git log -1 --oneline
git merge-base --is-ancestor 00aab26 HEAD
python3 -m pytest -q tests
```

代码版本 `00aab26` 已记录 320 项测试通过。测试覆盖可验证计算和接口的一部分，不能替代真实训练。CPU 模拟的完整复现命令在[窄带研究末尾](thin_structure_study.md)。

### Linux 单卡首轮

使用已有 `flash` 环境、MMCV、MMDetection3D 和已编译的 BEVPoolv2。按[数据准备指南](priorocc_4d_next.md)选择性解压到高速盘 `/root/autodl-tmp/data/nuscenes`，核对仓库 `data/nuscenes`、Occ3D 标签、训练先验、原始索引及两秒预测索引。默认初始化文件是 `released_ckpts/final-p1-depth_phase2_ep10_ema.pth`。上面的数据准备指南包含先验生成和检查方法。

```bash
conda activate flash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python tools/prepare_nuscenes_next.py --stage verify
for cls in 7 11 13; do
  python tools/eval/audit_teacher_support.py --samples 64 --class-id "$cls" --seed 0
done
python tools/eval/audit_ground_detail.py /tmp/ground_pixels.csv --test 64
```

类别 7、11、13 分别是行人、可行驶路面和人行道。最后一条使用脚本默认的像素关联配置，无需新模型检查点。它只检查已有标签和投影关系。以下训练假定输出目录尚无检查点。`train` 自带单批前向和反向预检，已有完整轮次需要接续时用 `resume`。

```bash
export NEXT_VARIANT=base
export WORK_DIR=work_dirs/priorocc_4d_next
bash tools/run_4d_next.sh train
for mode in 3d 3d-independent 3d-reverse; do
  bash tools/run_4d_next.sh "$mode" 0
done
python tools/eval/check_4d.py --paired-3d \
  "$WORK_DIR/epoch_3_ema_3d-independent_0.json" \
  "$WORK_DIR/epoch_3_ema_3d_0.json"
```

`0` 表示全量。比较脚本按前一份报告为参照，核对样本和场景后做配对重采样。若需要检查语义空间布局与 SGDM 的贡献，可再运行 `3d-flat-prior`、`3d-sgdm-off`。保留每次的配置、Git 版本、初始化、训练日志、检查点、逐场景 JSON 和计时条件。

### 进入细带验证时

训练 clipped 必须使用单独目录。已有该配置的权重可跳过训练。切换其他配置时也要同步更改或取消 `WORK_DIR`，避免读错检查点。

```bash
export NEXT_VARIANT=footprint-clipped
export WORK_DIR=work_dirs/priorocc_4d_next-footprint-clipped
bash tools/run_4d_next.sh train
ckpt="$WORK_DIR/epoch_3_ema.pth"
for mode in 3d 3d-rows-flat 3d-rows-flip 3d-rows-sharp; do
  bash tools/run_4d_next.sh "$mode" 0 "$ckpt"
done
python tools/eval/audit_ground_detail.py "$WORK_DIR/ground_pixels.csv" \
  --config projects/configs/priorocc/priorocc-4d-next-footprint-clipped.py \
  --checkpoint "$ckpt"
```

对保留下来的配置，沿用对应的 `NEXT_VARIANT` 和 `WORK_DIR`，执行 `bash tools/run_4d_next.sh eval 0` 评估 4D，`verify 8` 核验缓存前后一致，`stream 300` 测连续帧。当前帧 `3d` 与 `eval` 的样本范围不同，不能直接相减。单批预检不包括完整优化器和 EMA 显存。

<a id="index"></a>

## 6. 交给下一位研究者

| 要查的问题 | 入口 |
|---|---|
| 训练与评估从哪里启动 | [单卡指南](priorocc_4d_next.md)、[启动脚本](../tools/run_4d_next.sh) |
| 语义如何影响三维和历史预测 | [联合分配和监督](joint_3d.md)、[Next 检测器](../projects/mmdet3d_plugin/models/detectors/priorocc_4d_next.py)、[时序匹配](../projects/mmdet3d_plugin/models/model_utils/semantic_history.py) |
| 从哪里修改投影 | [深度与类别分配](../projects/mmdet3d_plugin/models/model_utils/ray_coupling.py)、[三点投影](../projects/mmdet3d_plugin/models/model_utils/semantic_footprint.py)、[地面查询](../projects/mmdet3d_plugin/models/model_utils/ground_lift.py) |
| 怎样复核负结果 | [类别归属](class_ownership_study.md)、[占用错误](occ_errors.md)、[行人专项](pedestrian_study.md)、[四行监督](depth_rows_study.md) |
| 如何检查真实数据 | [教师覆盖](../tools/eval/audit_teacher_support.py)、[像素与体素对应](../tools/eval/audit_ground_detail.py)、[配对评估](../tools/eval/check_4d.py) |

下一次交接最有价值的产出是两张表。一张给出位置逐渐失真时的三维收益与误伤，另一张区分相同权重与重新训练对行人、摩托车和整体 mIoU 的影响。论文的核心问题应落在**二维语义与深度的对应关系能否让三维预测更准确，并且以单卡可承担的成本实现**。当前证据不足以声称首次提出、超过原模型或达到 SOTA。
