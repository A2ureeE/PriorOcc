# v19.5 保留原有采样的图像主干重算对照

**先试只重算前半段。** 在同一批真实四段时序样本上，相比 [v15.0 reflect](../tools/eval/protocol_v150.py) 整个主干重算，重算到 ResNet 的 layer2 为止能少做 212.60 G 卷积 MAC，当前编码器为反向额外保留约 985 MiB 的存储。关闭所有重算可以少做 368.94 G 卷积 MAC，额外保留约 3,603 MiB。这是 CPU 反向保存张量的实测，实际显卡占用和加速须另测。

[v19.1 复用相邻样本](priorocc_v191_reuse.md)需要改变分组、同步镜像并控制空间 BN。这里沿用原始 v150/175 随机顺序、历史、镜像、空间归一化和逐窗口损失。二维先验、联合深度、当前与未来四步预测、原始六路 RGB 和推理部署都不变。先单独验证重算，避免把提速和样本相关性混为一谈。

## 反向与存储

[实现](../tools/eval/protocol_v195.py)让 `replay_full` 和 `replay_none` 直接使用现有 CUDA 路径的原生开关。`replay_early` 只重算 stem、layer1、layer2，后半段保留计算图。编码器一直固定运行统计，所有原本训练的权重仍参与反传。历史不带梯度，三种模式统一独立计算。

[CPU 核验](../tools/eval/check_v195.py)按 v175 数据加载器取 mini 种子 0 第一批，固定六景热启动、四个真实完整窗口、48 张输入图像、五个时刻各 4,096 个采样点。每种策略使用独立单线程进程。模拟 BF16 编码、FP32 空间与 FP16 历史，执行全损失、裁剪及一次非融合 AdamW。[严格配对检查](../experiment_reports/v195_0_compared.json)通过。输入、起点、当前和历史特征、随机状态、全部 243 个梯度张量、更新后模型与优化器的摘要完全相同，七项损失和总损失一致，总损失 6.802872。

| 策略 | 当前编码器反向保存量 MiB | 反向重做的卷积 G MAC | 估算节省整步编码器算量 | CPU 前向加反向秒 |
|---|---:|---:|---:|---:|
| [整干](../experiment_reports/v195_0_full.json) | 49.50 | 368.94 | 0 | 19.42 |
| [前半](../experiment_reports/v195_0_early.json) | 1,034.63 | 156.34 | 11.53% | 23.71 |
| [关闭](../experiment_reports/v195_0_none.json) | 3,652.61 | 0 | 20.00% | 20.59 |

按实际被调用的卷积尺寸统计重算，上表第三个数值列的分母粗略取五次前向，包含一次历史、一次当前、一次重算和约两次前向代价的梯度。计量未包含空间网络、时序头、访存与加载。单步 CPU 观察中两项简化都没有带来稳定墙钟加速。

保存量按当前编码器的 autograd 保存钩子收集，排除已驻留模型参数与缓冲，按底层存储去重，包含保存下来的低精度权重副本。关闭重算时 CPU 池化索引占 132 MiB，实际 GPU 算子可能不同。不能把这笔内存直接加到旧峰值，也不能推断 4090 的可用批量。

## 真实显卡交替比较

[基准](../tools/eval/bench_v195.py)核验原始 v150 数据、两个训练起点和六个场景，按原训练首轮顺序选完整 B4。每步当前训练与历史共 48 幅图，不读取测试标签、教师或预测缓存。默认预热 4 个窗口批次再计时 12 批，每一批两臂共享相同的输入和优化前状态，先后顺序交替。仅整干重算臂的更新进入下一批。增加第三臂时按六种排列轮换。模型、AdamW、余弦调度、镜像访问数和 CPU/GPU 随机状态从同一 CPU 快照恢复，显卡只需留一套模型。

同步墙钟计入从 `train_step` 至完成反传、裁剪、融合 AdamW 和余弦调度。包含输入传输和模型内部日志同步。原 v150 预解码训练输入的拼批、清梯度、快照和恢复在计时外。显存按臂逐步重置峰值，主要比较 allocated。reserved 共用热内存池，不能按不同臂独占解读。报告逐步保留顺序、损失、梯度范数、峰值、采样状态和每臂吞吐。非基线臂的后续状态不会滚入下一步，因此这项比较只说明单步代价和数值稳定性，不能证明整轮收敛或 mIoU。

```bash
python tools/eval/bench_v195.py --check
python tools/eval/bench_v195.py --seed 0 --warmup 4 --steps 12 --out experiment_reports/v195_cuda_0.json
```

有足够显存时增加 `--include-none`，另选新输出路径。若遇到 CUDA 显存不足，报告会标出未完成状态和出错分支。确认适合的策略后，训练入口 `python tools/eval/protocol_v195.py` 沿用 v175 参数，新增 `--mode replay_full`、`--mode replay_early`、`--mode replay_none`，签名独立，避免跨策略续训。这里只提供实验入口，尚未据此启动付费训练。

## CPU 复验

在仓库根目录运行，使用 WSL avnl，设置 `CUDA_VISIBLE_DEVICES=-1`、`PYTHONPATH=$PWD`，OMP、MKL、OpenBLAS 均为单线程。核验只允许新路径。

```bash
python -m pytest -q tests/test_protocol_v195.py tests/test_bench_v195.py
for arm in full early none
do
  python tools/eval/check_v195.py --root "$ROOT" --arm "replay_$arm" --seed 0 --out "work_dirs/v195_0_$arm.json"
done
python tools/eval/check_v195.py --compare work_dirs/v195_0_{full,early,none}.json --out work_dirs/v195_0_compared.json
```

[重算单测](../tests/test_protocol_v195.py)和[基准单测](../tests/test_bench_v195.py)共 14 项，覆盖 FP32/BF16 梯度、模型与存储去重、配对一致性和训练轨迹回放。刻意让非基线臂反向更新，15 步交替之后，基线权重、BN、优化器、调度、访问和 RNG 仍与连续独跑完全一致。
