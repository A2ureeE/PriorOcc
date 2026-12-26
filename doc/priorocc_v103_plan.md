# v10.3 · 在 v9.0 上独立测量教师的价值

[队列](../tools/eval/run_v103_teacher.py) · [排程测试](../tests/test_teacher_queue.py) · [学习曲线读出](../tools/eval/report_teacher_curve.py) · [v9.0 交接](priorocc_v90_handoff.md)

## 实验问题

保持 v9.0 原有前置分类头、类别与深度配对、空间网络和时序读出。离线分割图只在训练时提供额外证据。比较有无教师时的收敛速度、当前 3D 和未来 4D 精度，并检查教师错分对稀有类别、几何和移动残影的影响。v10 的高分辨率路线单独推进。

| 新报告目录 | 模型 | 监督约定 |
|---|---|---|
| v103_early | Real_v90_early | 原可见首表面分类监督。与旧 v90_early 独立存档，作为本轮统一参照 |
| v103_add | Real_v103_add | 保留原分类监督，另加教师分布监督 |
| v103_fill | Real_v103_fill | 保留原分类监督，教师只补无可见首表面监督的位置 |
| v103_correct | Real_v103_correct | 无表面时同 fill，有表面时只在可见类别集合内接受教师监督 |

四组都保留权重 0.25 的首表面分类交叉熵。三个教师组另加权重 0.25 的教师项，共用全部有效教师格的数量作分母。教师来自离散 PNG 的类别直方图，不能当作原始置信度。固定离线教师的参数不会随学生更新。

对 correct，在有首表面的格子内，令 S 为表面监督中质量大于零的类别集合，q 为教师在完整类别空间归一化后的比例，z 为学生分类分数。该格的教师项为

$$
L_{\mathrm{correct}} = -\sum_{c\in S} q_c \log \frac{\exp z_c}{\sum_{j\in S}\exp z_j}.
$$

截取 q 后不再归一化。几何排除不支持的类别，教师只能在多个可见类别之间提供相对比例。当 S 只有一个类别或教师与 S 完全冲突时，额外项的梯度为零。对比 correct 和 fill 能隔离这部分条件监督。add 同时改变监督强度，需要结合稀有类召回和误报解读。

## 协议和数据边界

训练前用 [独立监督审计](../tools/eval/audit_teacher_overlap.py) 在 CPU 上复核 [242 帧六相机](../experiment_reports/v103_overlap.csv)。共 1,022,208 个图像格，986,669 个有有效教师标签。其中 246,928 个无首表面标签可作为填补，236,995 个与可见表面类别集合完全无交集，437,546 个与唯一可见类有交集，65,200 个与多个可见类别构成的集合有交集。最后一组教师在支持集上的总概率质量约 54,045，相当于共同分母的 5.48%。这是 correct 相比 fill 实际多出的监督权重，不能等同于梯度大小。add 的有效教师权重明显更大，直接比较 add 与 correct 不能分离额外梯度强度和教师质量。

在表面与教师都有标签的格子中，出现行人的 10,686 个位置有 5,777 个教师没给行人任何概率。卡车为 20,147 / 37,000，道路为 7,476 / 149,215。投影遮挡、标签体系与时间对齐均可能造成分歧。这组数据支持保留原分类监督作为对照，不能用于判定教师真实分割精度。

- 运行目录为仓库根目录。采用 fold 5，六训练场景 242 帧、206 时序锚点，四开发场景 162 帧、138 锚点。空间训练四组各用种子 0、1，6 轮，初始学习率 0.001。沿用冻结编码器和 v9.0 的 150111 个空间参数预算。首先核对新旧基线的参数、种子及复现差值。
- 训练与 `forecast_paths.py` 绑定同一个 `work_dirs/mini_aligned.pt`。只有教师组的空间监督可读取分割标签。路径拟合和验证均剔除外部语义，按无外部语义的标定摘要复核。流式读取、运动审计、单样本清单、JPEG 整链路测速均传 `work_dirs/v86_rgb.pt`。若 RGB 回放与原预测不符，先检查缓存摘要、帧顺序和坐标。
- 保留 current、dual、flux 和 fixed_flux 四个对照，固定过去两段自车运动外推，禁用未来位姿。fixed_flux 用 dual 的空占决策与 flux 的非空类别。每个模型两种子都评测当前和未来。流式回放及测速固定种子 0，运动审计和清单核验覆盖两种子。
- 旧 v90_early、v96_both、v98_layout 作并列参照。队列生成时若 v101_joint 已有 v101_assign 的 fixed_flux 汇总且逐帧、时延和运动文件齐全，则加入 v101_assign。旧 v98_layout 推理需外部先验，成本口径单列。

## 运行

在 avnl 环境中先预览。预览和排程测试不启动训练。正式命令按顺序调用原训练入口和 run_v95 调度器，同一时刻只运行一个子进程。

```bash
export PYTHONPATH="$PWD" PYTHONHASHSEED=0
CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -p no:cacheprovider -q tests/test_teacher_queue.py tests/test_teacher_deploy.py
python tools/eval/run_v103_teacher.py --list
python tools/eval/run_v103_teacher.py
```

权重写入 `work_dirs/v103_geometry`，日志为 `work_dirs/v103_run.log`。保留已经生成的文件。只有在确定前序完成、下一步尚未创建输出时，才用 `--start` 和新日志接续。例子适用于空间训练已完成但曲线报告尚未生成的情况。

```bash
python tools/eval/run_v103_teacher.py --start curve --log work_dirs/v103_resume_curve.log
```

## 读结果

所有结果位于 `experiment_reports`。

1. `v103_geometry_train.csv` 核对参数及原生空间预测。`v103_curve.csv` 应有四组 × 两种子 × 六轮，共 48 行。`v103_curve_report` 对照每轮分数、累计纯训练时间与首次达到同种子基线最终 mIoU 的 95% 所需时间。验证耗时单列。教师离线开销未知时留空，不能当作零成本。
2. `v103_joint/paired.csv` 给出 17 类固定分母下的当前全帧 3D、0.5 至 2 秒四步 4D、几何、动态八类及小目标。未来均值对四个时刻等权。按 `scene_seed.csv` 和 `leave_one_out.csv` 检查每个种子和剔除单场景后是否仍有同向变化。只把本轮同种子 v103_early 当作教师效应的对照。
3. `v103_iou.csv` 和 `v103_geometry_change` 分解误检、漏检和类间混淆。`v103_compare.csv` 汇总 fixed_flux 及相对新基线的差值。以 `sec2_` 开头的列是 2 秒各区域被判为同类的百分比，entered 越高越好，vacated 越低越好。同步检查停放、暂停、站立目标保留率。
4. `stream_ms` 和 `stream_p90_ms` 从已备好图像与几何的模型回放统计，去掉头五帧后只取历史长度 3 的帧。峰值用全程 allocated 显存。`jpeg_ms` 列为六张 JPEG 到当前和未来标签的端到端实测，缺失时留空。外部先验准备时间不在 stream 内。旧报告与本轮测速可能受机器负载影响。

四个开发场景反复使用，结果只支持本地筛选。不能单凭某轮更快、单类改善或一次延迟下降判定可租机训练。

## 启动前已核对

两个缓存的 404 帧顺序、K、s2e、prev2cur、lidar_d、深度头权重和偏置逐元素相同。四个模型的无分割标定摘要均匹配旧 v90_early 的 `90d87a9781f2d686bebd6f6f0a7769f2dfff03c8a42e794e018faa56ad20d80d`。小网格 CPU 推理下，三种教师变体和原版使用相同初始化时，参数与输出逐元素相同。这里只验证结构和数据边界，训练后的性能仍待实验。
