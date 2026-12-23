# PriorOcc4D-next 单卡指南

[行人专项复测](pedestrian_study.md)比较 balanced、passage 和原有格内投影，按体素、距离和模拟行人分别计分。balanced 在常规抽样下缓解了行人回退，远处漏报仍多。[表面两侧语义实验](semantic_passage_study.md)记录了先验的投影方式。两轮尚无真实数据精度，默认 Next 保持不变。

**主指标为当前帧 3D mIoU。** 本次更新的[深度与类别联合分配、边界监督和训练保护](joint_3d.md)都在同一套 Next 中。建议只训练 Next 一次。选择过去 1 秒三帧，在同一组前置语义上同时做当前帧历史融合和未来运动预测。使用 [Cam4DOcc 官方代码](https://github.com/haomo-ai/Cam4DOcc) 的三帧观测和四帧未来设置，时间点可见[论文](https://openaccess.thecvf.com/content/CVPR2024/papers/Ma_Cam4DOcc_Benchmark_for_Camera-Only_4D_Occupancy_Forecasting_in_Autonomous_Driving_CVPR_2024_paper.pdf)。仍用 Occ3D 的网格、语义类别、相机掩码和每个未来时刻的自车坐标系，不能直接对比论文成绩。

## 在 AutoDL 上准备 nuScenes

先进入仓库根目录并激活已有的 `flash` 环境。脚本从只读的公共数据中找 nuScenes 分卷，训练数据默认放在高速盘 `/root/autodl-tmp/data/nuscenes`，并创建仓库的 `data/nuscenes` 软链接。如已有目录或链接指向不同位置，脚本会停止。可用 `--data-root` 指定现有数据集根目录。

~~~bash
conda activate flash
python tools/prepare_nuscenes_next.py --autodl --stage list
python tools/prepare_nuscenes_next.py --autodl
~~~

第一条 Python 命令只列出实际找到的包、目标目录和挂载状态。脚本查找 `/root/autodl-pub/nuScenes` 和 `/autodl-pub/data/nuScenes` 下文件名带 trainval 的分卷。如果所在地区的目录命名不同，在控制台「公开数据」搜索 nuScenes，复制实际路径并替代 `--autodl`，同时指定 `--data-root /root/autodl-tmp/data/nuscenes`。可传多个 tar、tgz、zip 文件或包含压缩包的目录。

**需要已有的 Occ3D 标签和离线先验模型。** 若 `gts/scene-xxxx/<token>/labels.npz` 已放在目标根目录下，脚本会复用。若单独存放，可追加压缩包路径或名为 `gts` 的目录。首次生成先验会读取本地 Hugging Face 缓存中的 `nvidia/segformer-b2-finetuned-cityscapes-1024-1024`，也可传含模型、配置和图像处理器的本地目录。先验齐全时跳过模型加载。下面的两个输入路径为示例。

~~~bash
python tools/prepare_nuscenes_next.py --autodl /root/autodl-fs/data/occ3d/gts.zip \
    --model /root/autodl-fs/models/segformer-b2-cityscapes
~~~

默认保留 nuScenes 元数据、基础地图、六路相机和 LIDAR_TOP 关键帧、Occ3D 标签以及包中已有的 `seg_2d_labels`。跳过雷达、sweeps、CAN bus、地图扩展和归档中的 PKL。生成 train/val 的 3D 和 2 秒 4D 索引。检查标签和样本覆盖后，只对有效训练样本的当前帧生成六路 PNG。深度、语义表面等监督在训练时在线计算。全程不会下载模型、数据或启动训练。

| 需要做的事 | 用法 |
| --- | --- |
| 估算解压增量 | 追加 `--dry-run`。会顺序读取压缩包，耗时较长，不写文件。估算不含新生成的先验和索引 |
| 只解压部分文件 | 追加 `--stage extract --parts meta cameras lidar`。还可选 `occ`、`priors` |
| 无卡准备数据和索引 | 追加 `--stage index`，完成后在 GPU 实例运行 `python tools/prepare_nuscenes_next.py --stage priors` |
| 检查已准备好的数据 | `python tools/prepare_nuscenes_next.py --stage verify`，不加载模型 |
| 断点续跑 | 重复原命令。归档按路径、大小、修改时间及已提取文件大小复用，PNG 检查格式、尺寸与校验信息。不同大小的同名文件会报错 |
| 重建旧索引 | 确认本地索引可信后加 `--rebuild`，保留已有 PNG |

同一地区跨实例保存数据时，可在控制台「文件存储」初始化对应地区，已有实例重新开关机，确认 `/root/autodl-fs` 挂载且容量足够。要直接写到共享存储，在首次运行时加 `--data-root /root/autodl-fs/data/nuscenes`。训练频繁读小文件，建议保留高速盘默认目录。脚本不会自动复制第二份数据。

参见 [AutoDL 公开数据](https://www.autodl.com/docs/public_data/)、[实例目录](https://www.autodl.com/docs/env/) 和 [文件存储](https://www.autodl.com/docs/fs/)。

## 在租用的 Linux 上启动

在含本次改动的仓库根目录使用已有的 flash 环境。需要仓库要求的 MMDetection3D 源码目录、MMCV 和编译好的 BEVPoolv2。数据放在 `data/nuscenes/` 下，沿用原有 BEVDet train/val 信息、相机、Occ3D 标签、训练用 LiDAR 和 `seg_2d_labels/`。默认权重为 `released_ckpts/final-p1-depth_phase2_ep10_ema.pth`。仅加载可信来源的权重和索引。

~~~bash
conda activate flash
bash tools/run_4d_next.sh train
~~~

单卡使用可见的 GPU 0。`train` 先检查权重文件，两个新索引都不存在时自动从原始信息生成 `*_forecast_2s.pkl`。如果只存在一个，先确认原始数据齐全，再用 `python tools/create_4d_forecast_infos.py --root-path data/nuscenes` 重建这一对新索引。旧 `*_forecast.pkl` 保留。训练拒绝带截断标记的调试索引。

随后在独立进程上用一批真实数据检查权重兼容性、语义表面覆盖、四个时刻的损失与反向梯度。预检不更新权重，退出后释放显存。打印的峰值不含 AdamW 状态与 EMA 副本，不能保证正式训练显存充足。训练日志中的 `match_mass` 是每个样本的匹配置信度之和，`forecast_metres` 是按置信度加权的两秒平均提议位移。两者仅用于诊断。单帧为零是允许的，若连续大量样本始终为零，应先检查前置语义、深度投影和对齐。

| 用途 | 仓库根目录命令 |
|---|---|
| 只准备 2 秒索引，无需训练 | `bash tools/run_4d_next.sh prepare` |
| 仅检查一批，正常训练会自动做 | `bash tools/run_4d_next.sh check` |
| 从已有完整轮次继续，恢复优化器和配对 EMA | `bash tools/run_4d_next.sh resume` |
| 首先评估第 3 轮 EMA 的当前帧 3D，原始验证集 | `bash tools/run_4d_next.sh 3d` |
| 评估 4D，默认使用满足预测条件的验证集子集 | `bash tools/run_4d_next.sh eval` |
| 按需只评 100 帧或指定检查点 | `bash tools/run_4d_next.sh eval 100 work_dirs/priorocc_4d_next/epoch_2_ema.pth` |

输出默认在 `work_dirs/priorocc_4d_next/`。用环境变量 `INIT` 指定初始 ep10 EMA 路径，用 `WORK_DIR` 指定输出目录，后续命令保持相同目录。已有检查点时 `train` 会退出。每轮保存，轮中中断只能从上一完整轮次继续。评测另外启动，训练不会自动跑多组对照。无参数时只显示帮助。

## 为什么只推荐这一套

[Next 配置](../projects/configs/priorocc/priorocc-4d-next.py) 和 [独立检测器](../projects/mmdet3d_plugin/models/detectors/priorocc_4d_next.py) 实现主模型。Lite 文件承载复用的训练、损失和评测循环。Next 自己实现相机投影、历史融合、当前分类和运动估计。无需依次训练 Lite、Prior、Height、Guard 或 Track。

用 ep10 EMA 初始化图像、语义、深度、BEV 和占用分类模块，舍弃旧预测模块。保留 R50、六相机、256×704 输入和三帧观测。单卡 batch 1、2 个数据加载进程、3 轮，AdamW 初始学习率 1e-4，旧模块使用十分之一，预热 200 步，第 3 轮降低学习率。未来四步交叉熵的权重为 0.7、0.6、0.5、0.4。保留基于数据频率的类别平衡，取消手工设定的动态类三倍加权和变化点加权。三轮是成本预算，未验证收敛轮次。

## 核心假设与实现

**能否让同一份相机语义证据同时决定体素属于什么、过去哪个位置值得信任，以及未来该向哪里移动？** 旧 PCF 以局部窗口搜索，方向相反的候选可能抵消。原 Track 依赖每类预设速度尺度和中间帧支持。Next 主路径移除了这两套匹配器。

1. **从相机到高度。** 2D 类别分布先进入图像特征与深度分支。每个相机利用其他相机的类别高度分布校准深度，17 类以保持两侧边缘分布的联合概率投影。用实测表面纠正训练伪标签，复用同一图像块中不同像素的近远两类表面，增加前后类别交换对照和表面与已确认空闲点对照。推理只读相机、标定和已有位姿。
2. **从整柱到体素。** [高度校正](../projects/mmdet3d_plugin/models/model_utils/voxel_contrast.py) 复用射线几何，每条射线只取四个高概率深度点。比较具体高度和整个 BEV 柱的类别分布，以深度支持和类别间隔降低不可靠证据的权重。17 个可学习增益从零开始。校正固定最大非空分数和空闲分数，只在非空类间重排。整体训练仍可改变占用几何。当前帧引入 0.075 倍宏平均对数软 IoU 损失，只有可见且有真值的非空类进入平均。
3. **从两帧历史找对应。** [共享匹配网络](../projects/mmdet3d_plugin/models/model_utils/semantic_history.py) 在自车对齐后从每个非空类取最多 32 个峰，再用局部语义质心细化坐标。分别搜索两帧历史同类候选，每个样本上限为 34,816 个候选对。双向匹配结合图像特征、语义分布、时间差和位移，允许无匹配。用全类别共享的可学习尺度惩罚远距离巧合，没有固定搜索半径。离散选峰不求导，匹配分数和连续运动参与反向传播。
4. **让历史和未来共用证据。** 融合局部状态和全场景加权汇总，学习两次匹配的可信度、静止与运动的相对权重及加速度。以置信度加权拟合速度，用两段观测的分歧和同位置语义支持抑制抖动。历史特征从匹配位置读取，按证据与原特征融合，参与当前 BEV 编码。一帧缺失仍能利用另一帧。缺乏两帧匹配时保留原自车对齐输入。
5. **预测未来。** 用同一速度与加速度计算四个时刻的提议位移，在起点与终点按类投票，按类搬运各高度相对于空闲的分数。低分辨率残差头读取共享 FPN 特征、当前类别、历史语义变化、运动与可信度，分时刻修正位置和类别。未来占用及类别投影对齐损失共同训练匹配器。没有真实光流输入，未来标签仅参与损失。

跟踪基于 BEV 平面。历史每列只能取一条主轨迹，未来允许同柱不同类有各自轨迹。同类交叉、分层道路和突然折返仍有局限。合成数据里的中间帧缺失仅指过去 0.5 秒的类别图被清空。

## 实证边界与论文验证

[GMFlow](https://arxiv.org/abs/2111.13680) 启发了跨空间关联，[SuperGlue](https://arxiv.org/abs/1911.11763) 启发了无匹配选项。此处采用稀疏同类双向概率，没有直接复现两篇论文的网络。对照 [RenderOcc](https://arxiv.org/abs/2309.09502) 和 [DSOcc](https://arxiv.org/abs/2505.20951)，论文应检验高度分配和共享时序对应的增量价值。仅使用 2D 语义不足以支撑首创或领先声称。

- 当前帧的 `eval` 在一次前向中同时统计关闭体素校正、正常校正、同柱高度顺序反转三种结果。对比可见全体和多类别柱的 mIoU、改对与改错数。任何二值占用翻转都会报错。这是推理干预，不能替代重训消融。
- [归档 ep10](../experiment_reports/RESULTS_perclass_ep10.md) 在原验证集上相对复制当前帧，1 秒自行车、摩托车、行人分别提高 2.31、1.69、3.73 个 IoU 点。旧分数与新索引不能直接相减。使用下面的命令替代普通 `eval`，同一组样本运行 Next 和已有 ep10 两次推理，核验锚点后比较当前、1 秒、2 秒的三类单项、VRU 三类均值和 17 类整体。无需再训练旧模型。200 只做快速检查，正式报告用 0 全量。

~~~bash
bash tools/run_4d_next.sh vru 200
~~~

## 参数和实际成本

`python tools/eval/probe_next_budget.py` 统计四步残差头 83,064 个参数，匹配、运动和历史融合 3,399 个，加上高度校正 17 个，另有深度类别分配 1,105 个和当前帧语义投影 1,088 个，共 88,673 个。P0 残差头为 89,592 个。复用 FPN 上采样前的 512×100×100 特征，残差头卷积从 2.089 降至 1.519 GMAC，输入拼接张量从 44.25 降至 20.94 MiB。这里未计算新增的 17 通道池化、当前语义投影、语义匹配、历史重采样、17 类运输和稀疏体素校正，无法由此推算整体速度或显存。

`bash tools/run_4d_next.sh verify 8` 逐体素核对缓存输出，`bash tools/run_4d_next.sh stream 300` 用连续样本测时。固定模型、精度和数据流时，最多复用前两帧局部 BEV，像素和几何完全相同才命中。常规评测关闭缓存。

## 可复现的 CPU 实验

~~~bash
python -m pytest -q tests
python tools/eval/probe_next.py --steps 60 --batches 24 --seed 50103000
python tools/eval/probe_voxel_contrast.py
python tools/eval/probe_3d_assignment.py
~~~

[合成结果](next_cpu_results.txt) 中每种情形有 96 个样本，40×64 网格、两层高度、静止自车、理想当前分类、相同的零残差。测试只隔离语义运输。以未来类别图训练共享运动模块 60 步，不用真实运动标签。三类分别为自行车、摩托车、行人。不同情形复用相同随机起点，不能合并为独立样本。`old_track` 是旧稀疏规则，与 ep10 的 PCF 不同。`init` 和 `learned` 是同一模块训练前后。`wrong_ids` 只循环替换历史中这三个类别的身份，其他输入和权重固定。

下表为合成 VRU 宏平均 IoU，单位为百分数。

| 场景 | 旧 Track 1 秒 | Next 1 秒 | 旧 Track 2 秒 | Next 初始 2 秒 | Next 训练后 2 秒 | 错置历史类别 2 秒 |
|---|---:|---:|---:|---:|---:|---:|
| 普通运动 | 32.55 | 39.86 | 3.67 | 8.89 | 8.39 | 0.38 |
| 拥挤 | 25.77 | 36.74 | 4.03 | 8.14 | 6.95 | 0.36 |
| 慢行 | 28.01 | 45.83 | 5.93 | 22.89 | 23.19 | 0.54 |
| 静止 | 100.00 | 98.05 | 100.00 | 85.93 | 86.71 | 17.51 |
| 制动 | 25.60 | 40.02 | 10.00 | 9.71 | 12.29 | 0.64 |
| 中间帧缺失 | 2.87 | 38.29 | 0.49 | 9.08 | 8.23 | 0.32 |
| 折返 | 15.00 | 23.89 | 6.26 | 5.95 | 5.95 | 2.71 |

普通运动和中间帧缺失时，学习后的 2 秒结果低于同结构初始化。静止和折返的 2 秒表现也落后于旧 Track。合成器在部分场景给出相同历史和不同未来，单一轨迹无法从相同输入推断不同的未来决策。置换类别严重降分说明模型依赖语义，也提示错误分类在时间上传播的风险。不能把匹配机制带来的差异全部归因于学习。

高度校正的独立合成实验固定上下层混淆，只学习 17 个增益，在另取的 4,096 柱上四类 mIoU 为原始 26.95、同柱平均 26.95、高度对应 39.27、上下交换 12.34。二值翻转均为 0。这个刻意构造的任务只能验证机制，所有 CPU 结果均不能代替 nuScenes 验证或 4090 性能实测。

## 旧完整版复核

[旧版脚本](../tools/run_4d_full.sh) 独立保留 SCMF + PCF 的 1、2、3 秒协议，仅供复现。执行 `bash tools/run_4d_full.sh prepare` 再用 `bash tools/run_4d_full.sh eval` 评估旧权重。归档说明与命令对第一阶段的深度监督有出入，脚本按[复现命令](../experiment_reports/FINAL_MODEL_ep10.md)第一阶段使用 final-p1，第二阶段使用 final-p1-depth。训练 Next 不会启动旧训练。
