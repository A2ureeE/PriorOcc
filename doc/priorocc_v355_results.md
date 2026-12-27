# v35.5 从原始 JPEG 到可加载的 v35 模型，独立运行通过

**现在可以脱离以前的分折实验目录，逐步复现主候选。** 输入仅用原始数据、FlashOcc R50 M1 权重和仓库里的[小型初始化包](../experiment_reports/v321_model/record.json)。程序重新训练空间网络与时序读出，保存模型，再从文件重新加载并顺序验证。仅最后的比对程序需要历史实验数据。

|另四个开发场景，第一套初始化|当前|未来四步|两秒|当前 / 未来 VRU|
|---|---:|---:|---:|---:|
|历史分折程序|39.3974|32.8899|28.6458|22.4092 / 14.1735|
|新独立程序|39.4109|32.9048|28.6531|22.4162 / 14.1841|
|差值|+0.0135|+0.0149|+0.0073|+0.0069 / +0.0107|

两次实验的 52 批顺序、校准各类样本数、每帧位置、监督数及 138 个时序起点一致。稀疏投票核对 51,200 个位置，决策一致。混淆表差值绝对和的一半占全部计数 0.0213%，它是不同预测比例的下界。满足[预案](priorocc_v355_plan.md)的精度与计数容差。此处小差异属于复现实验误差，不能算作改进或新的随机样本。

## 实测资源

- 空间阶段使用当前时刻的四套六路 JPEG，51 批为四，最后一批为二。更新 59 个张量共 19,820,192 个参数。单台 RTX 5060 的 PyTorch 分配峰值 2,397.90 MiB，保留 2,868 MiB。训练循环含存盘 22.58 秒，另有进程与数据加载开销。
- 新版从完整训练日志按时间生成观测，**不再要求把所有时间样本同时放进显存**。每个合格起点在主机临时文件占 1,556,480 字节，本次 206 个占约 306 MiB。文件按 5 个时距、每个时距 2,048 个位置、四路类别分布和整数标签存放。运行前会检查磁盘空间。训练每次只传当前批。校准阶段分配峰值 413.38 MiB。该程序从启动主逻辑到完成导出和验证约 87 秒，运行时还有并行实验。
- 独立导出 44,779,332 个系数，权重约 171 MiB。校准后只载入这一份模型。权重、优化器和 JPEG 留在本机。推理吞吐另见 [v34.9](priorocc_v349_results.md)，没有用这里的训练和验证时间推算帧率。
- 这是分阶段训练。学生、图像校正和四个运动参数使用六景训练分区提供的初始化，时序读出重新拟合。文件映射的优化器另有 GPU 测试，和此前所有样本驻留 GPU 的程序逐张量比较。完整 trainval 的读取、训练、收敛、显存和泛化尚未实测，不能据此承诺 4090 上的训练成本。

## 在仓库根目录复现

已有带 CUDA、Triton、nuScenes SDK 的本机环境。ROOT 是含 v1.0-mini、samples、gts 的目录。SOURCE 指向项目配套的 flashocc-r50-256x704.pth。OUT 选一个新的本地目录。临时文件默认使用系统临时目录，可以加 `--scratch` 指定已有的本地高速磁盘目录。

```bash
export PYTHONPATH="$PWD" PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export OUT=work_dirs/v355_new
python tools/train_priorocc34.py --root "$ROOT" --source "$SOURCE" --version v1.0-mini \
  --model m1 --batch 4 --epochs 1 --seed 327 --replica 0 --out "$OUT"
python tools/fit_priorocc35.py --root "$ROOT" --source "$SOURCE" --version v1.0-mini \
  --spatial "$OUT/update-0000052.pt" --out "$OUT/native.pt" --report "$OUT/evaluation"
# 仅核对历史结果时使用
python tools/eval/audit_v355.py --training "$OUT" --fitted "$OUT/evaluation" --out "$OUT/comparison"
```

参数 `--model m1` 使用 M1 的原生投影，前置语义在第二步接入。原生投影的固定图像主干在两步共用。在线预测接口见 [v34.9 导出说明](priorocc_v349_results.md)。

[空间学习](../tools/train_priorocc34.py) · [时间学习与导出](../tools/fit_priorocc35.py) · [一致性核对](../tools/eval/audit_v355.py) · [测试](../tests/test_priorocc_v355.py) · [训练记录](../experiment_reports/v355_review/report.json) · [核对结果](../experiment_reports/v355_review/record.json) · [整体验证](../experiment_reports/v355/scores.csv) · [逐类](../experiment_reports/v355/classes.csv)
