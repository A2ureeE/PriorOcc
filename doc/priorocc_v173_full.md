# v17.3 从原始 nuScenes 数据到六相机时序学生

**目前能用普通 PyTorch 直接生成训练与验证窗口。** 本机已有数据的全部 368 条输入及训练目标均已核对。完整训练集和 4090 尚未实测，以下全量数值给出预算条件。该工具不训练模型，也不根据验证结果选择参数。

## 为什么需要独立数据入口

- [MMCV 接入配置](../projects/configs/priorocc/priorocc-camera-student.py)使用 Real_v101_assign、外部分割子格监督、单卡批量 1、1 轮和单一 1e−5 学习率。[v9.6 继承配置](../projects/configs/priorocc/priorocc-camera-v96.py)只改了模型标识和 prior_usage。直接使用这两个配置都无法复现 [v15.0](priorocc_v150_views.md) 的六轮镜像训练、空间与时间热启动和三组学习率。
- 本机 avnl 的 Torch 2.7.0 与 Triton 3.3.0 可执行当前学生程序，但原 mmdet3d 导入时拒绝 MMCV 1.7.2。flash 环境为 Torch 1.10.0，未安装 Triton。旧[窗口导出器](../tools/eval/export_rgb_windows.py)可以连接两个环境，但会把历史图像和重叠监督逐窗重复写盘。[旧读取器](../tools/eval/rgb_archive.py)也明确限制在原 206 条训练和 162 条验证样本。
- [原 4D 转换器](../tools/create_4d_forecast_infos.py)和这两套 mmdet3d 的数据集按时间全局排序。当两个驾驶日志的时间段交错时，同场景前后帧可能分离。实际 mini 未出现该情况，合成并行采集用例覆盖了这个风险。新读取器跟随原始场景内 prev / next 链，记录全局排序会中断的次数。
- 现有[联合评估函数](../projects/mmdet3d_plugin/core/evaluation/priorocc_joint.py)可直接消费迭代器。两套 mmdet3d 的 single_gpu_test 都先保留整套预测再返回。连续评分更适合只保存按帧、时距、类别的混淆矩阵。

## 数据合同

[索引](../tools/eval/tables_v173.py)按块解码原始 JSON，解析 SDK 给出的 train_detect、train_track 和 val 场景清单。训练使用前两组并集，要求完整 trainval 的场景集合完全相同。显式指定 v1.0-mini 时才用相同划分与官方 mini 的交集。训练、验证均按场景名和场景内前后链排序。各场景必须首尾、方向、时钟和长度匹配，不能重复、遗漏或跨场景。拆分同时记录共用驾驶日志的数量。

原始根目录包含版本表、samples 下六路 JPEG、训练合法起点的 LIDAR_TOP 点云，以及 gts 下每帧的 labels.npz。无需 2D PNG、离线特征、BEVDet pickle、框标注或 sweeps 点云文件。标定使用原始传感器记录。每个关键帧的六相机和 LiDAR 记录必须完整，文件名、通道、时钟、采集日志、位姿和样本身份经过核对。开启默认文件检查时，逐项检查非空与文件身份，拒绝跨行引用同一个 inode。不同文件中的相同字节仍需额外内容校验。

[数据集](../tools/eval/windows_v173.py)直接使用项目原有的[校准与解码](../projects/mmdet3d_plugin/datasets/priorocc_student_window.py)和[输入与点云投影](../projects/mmdet3d_plugin/models/model_utils/priorocc_student_inputs.py)函数，不触发 MMCV 注册。合法训练窗口需要同场景的前两帧、当前与后四帧，时刻相对当前帧的偏差最多 0.3 秒。训练中每段使用过去与当前各六张 RGB、两段实测位姿、两帧的真实标定、五个时刻的占用标签与可见掩码，另用当前点云监督深度。每类权重只从训练侧全部帧的可见标签计算，保留与早期配方一致的边界帧。二维语义先验由模型内部预测，训练和验证输入均不带外部先验图。

验证保留全部帧，包括首帧无历史、第二帧仅一段运动的样本。val.valid 依次为当前、半秒、一秒、一点五秒、两秒的计分资格。只有具备完整 3+4 窗口的起点才同时计入四个未来步长。验证输入仅有 token、rgb、K、s2e、image_valid、prev2cur、gaps。标签限评分端显式调用 val.targets(i)。实际经过训练的迁移权重仍要单独核实来源，尤其要注意 [v16.7](priorocc_v167_audit.md) 的 FlashOcc 预训练边界。

~~~python
from tools.eval.windows_v173 import build_datasets, collate, worker_init
from torch.utils.data import DataLoader

def prepare(root):
    train, val = build_datasets(root, version='v1.0-trainval')
    loader = DataLoader(train, batch_size=4, shuffle=True, drop_last=False,
                        collate_fn=collate, num_workers=2, prefetch_factor=2,
                        multiprocessing_context='spawn', worker_init_fn=worker_init)
    return train, val, loader
~~~

调用方须用 Python 主入口保护 spawn。这里示意数据类型与接口。成对训练需由运行器统一种子和批次顺序。train.weights 可复制到学生类别权重，train 实现所需的 frame 投影接口，可直接赋值给训练模型的 projector。推理另建模型并令 projector 为空。ds.ids 和 ds.batch(ids) 使用当前拆分内的样本序号，ds.indices 映射到 ds.infos 原始帧序号。ds.identity 记录版本、七张原始表的 SHA-256、划分及帧顺序，与磁盘挂载根目录无关。图片和标签的字节摘要不在 identity 中。

## 本机完整对照

[审计](../tools/eval/audit_windows_v173.py)从原始表重建并逐片读取旧窗口，按 token、字段、形状、数值、类型比较。旧分片先检查文件摘要。验证侧在输入构建期间封锁 numpy.load 和 numpy.fromfile，以捕捉误读标签或点云。训练和验证逐批检查总张量字节数。完整结果见[清单](../experiment_reports/v173_index/manifest.json)、[训练帧](../experiment_reports/v173_index/train.csv)、[验证帧](../experiment_reports/v173_index/val.csv)和[批次](../experiment_reports/v173_index/comparison.csv)。

| 拆分 | 场景 / 帧 / 完整窗口 | 核对内容 | 一致记录 |
|---|---|---|---:|
| 训练 | 6 / 242 / 206 | RGB、K、外参、历史、时间、五时刻标签及可见性、点云路径与深度投影 | 206 / 206 |
| 验证 | 4 / 162 / 138 | 全部因果输入、冷启动与历史有效位，不加载标签 | 162 / 162 |

18 类训练权重逐元素相等。共检查 2,424 张 JPEG、404 份标签和 206 份训练点云的文件身份。索引及文件检查用时 9.13 秒，扫描训练标签计算权重 2.82 秒。单线程完整对照包含原数据解码和旧归档读取，115.25 秒，峰值常驻内存 694.4 MiB。该数字不能直接代替每轮训练时间。

## 全量预算边界

项目的[训练配置注释](../projects/configs/priorocc/priorocc-r50-holefill-full.py)和[验证记录](mmdeploy_test.md)给出 28,130、6,019 帧。按本机 SDK 的 700、150 景，假设每景至少 7 帧，所有内部窗口时钟合格，每景减掉首 2 尾 4 个训练起点，得到 23,930 个训练窗口、5,119 个可评未来的验证起点。实际以原始表核对后的清单为准。真实批量 4 每轮 5,983 步，尾批 2，六轮共 35,898 步。

| 项目 | 条件估计 |
|---|---:|
| 每轮训练 JPEG 读取 | 287,160 张 |
| 每轮训练标签 / 点云读取 | 119,650 / 23,930 次 |
| 旧格式展开训练 / 验证张量 | 287.64 / 36.38 GiB |
| 批量 4 的训练张量 | 49.17 MiB |
| 两进程、每进程预取两批 | 196.68 MiB 在途载荷，加当前批约 245.85 MiB |
| 验证五张 uint8 输出全部保留 | 17.94 GiB |
| 每验证帧保存 5 × 18 × 18 个 int32 计数 | 37.20 MiB |

载荷估计不含张量外的 Python 对象、文件头、分配器、模型和计算中间量。共享内存预算还应留出并发和其他进程的空间。训练时只读原始窗口即可避免展开归档的磁盘占用。由此增加的 JPEG 和重复标签解码会影响实际吞吐，应在目标机器记录完整数据加载、计算和保存时长。

## 两个进程的实测收益

[计时程序](../tools/eval/bench_windows_v173.py)在 WSL 的 avnl 环境用 PyTorch 2.7.0 的 DataLoader 实测。每种组合各取 14 批，使用同一批次顺序，前 13 批各 4 个样本，最后一批保留真实的 2 个样本。训练按种子 0 的第一轮打乱顺序抽样，验证取开头的连续帧和最后两帧。稳态统计去掉前两批与最后一批，共 44 个样本。两种加载方式的顺序与张量抽样摘要相同。详细数据见[逐批记录](../experiment_reports/v173_loader/timing.csv)、[计时汇总](../experiment_reports/v173_loader/throughput.csv)和[线程检查](../experiment_reports/v173_loader/processes.json)。

| 拆分 | 加载进程 | 首批秒数 | 54 样本总秒数 | 稳态样本/秒 | 各进程采样 PSS 最高值之和 MiB |
|---|---:|---:|---:|---:|---:|
| 训练 | 0 | 1.13 | 12.48 | 4.38 | 472 |
| 训练 | 2 | 12.22 | 18.70 | 7.62 | 1,309 |
| 验证 | 0 | 0.67 | 10.05 | 5.33 | 402 |
| 验证 | 2 | 11.44 | 16.17 | 10.73 | 1,180 |

稳态读取吞吐分别提高 74% 和 101%。短跑时启动开销超过节约的时间。所有进程的 Torch 算子、互操作、OpenCV 和三个 OpenBLAS 线程池均实测为 1。CUDA 未初始化。父进程同步执行训练点云投影，验证按每样本一次的频率读取真值。计时不含模型、GPU 传输和优化器。PSS 采样时间点不同，其和只能帮助估计内存。双进程训练时观察到共享内存用量增加约 98 MiB，影响该值的因素还包括消费速度。模型执行期间可能积压全部预取批次，容器内 64 MiB 的 /dev/shm 存在风险，可按 512 MiB 或更大预留。

以本机稳态吞吐代入前述帧数，双进程单轮训练数据读取约 52 分钟，验证读数约 9 分钟。实际存储、文件缓存、并发计算、网络卷及完整索引都会影响结果。全量首次核对预计涉及约 26.3 万次文件属性查询，首次计算类别权重还需额外扫描 28,130 份训练标签。训练时 CPU 预取可与 GPU 计算重叠，应以整机计时制定租用预算。

## 复核方法

以下命令在仓库根目录的 Linux avnl 环境执行。两个输出目录需事先不存在。使用完整数据时将版本改为 v1.0-trainval，删除两个 compare 和两个 plan 参数，增加 --check-weights。

~~~bash
export CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD"
python -B -m pytest -q -p no:cacheprovider tests/test_windows_v173.py
python -B tools/eval/audit_windows_v173.py --root "$NUSCENES" --version v1.0-mini \
    --plan-train-frames 28130 --plan-val-frames 6019 \
    --compare-manifest experiment_reports/v131_inputs.json --compare-folder work_dirs/v131_stable \
    --out work_dirs/check_windows
python -B tools/eval/bench_windows_v173.py --root "$NUSCENES" --version v1.0-mini \
    --batch 4 --batches 14 --out work_dirs/check_loader
~~~

[单元测试](../tests/test_windows_v173.py)的 31 个用例均通过。完整 trainval 数据尚未在本机核对。支持读取这一版本的代码与 mini 对照只能证明接口和局部实现，仍需对目标数据逐份验证文件内容，并在实际硬件验证训练和中断恢复。
