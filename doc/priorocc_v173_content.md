# v17.3 数据内容与训练可用性复核

[窗口和加载检查](priorocc_v173_full.md)核对了元数据、文件身份和映射关系。为降低更换存储设备或复制后才发现问题的成本，[离线工具](../tools/eval/content_v173.py)独立读取所需文件的实际内容。整个过程只使用 CPU，验证标签限离线核对，不会输入学生或参与权重计算。

## 本机结果

[完整记录](../experiment_reports/v173_content/content.json)和[每景摘要](../experiment_reports/v173_content/scenes.csv)覆盖 nuScenes mini 的 404 帧与六路图像。索引和文件检查 11.56 秒，训练、验证内容检查分别用时 33.35、18.71 秒，总计 63.61 秒，单进程峰值 RSS 487 MiB。

| 项目 | 训练 | 验证 |
|---|---:|---:|
| 原始图像 | 1,452 | 972 |
| 占用标签 | 242 | 162 |
| 点云投影 | 206 | 0 |
| 每帧最少相机可见体素 | 33,537 | 7,783 |
| 每段最少非空投影格，六路合计 | 2,770 | 无点云输入 |

[学生的时序损失](../projects/mmdet3d_plugin/models/model_utils/priorocc_camera_core.py)在每个受监督的时刻无放回抽取 4,096 个可见体素。训练集 206 个起点共 1,030 次目标使用，去重后是 230 帧，最少可见 33,537 个。其余 12 帧只参与训练类别统计或历史输入，验证不要求满足训练采样数。18 类训练权重与[窗口清单](../experiment_reports/v173_index/manifest.json)逐项相符。

没有发现完全相同的原始 JPEG、缩放后单路 RGB、六相机组合、标签文件、可见掩码与有效类别组合或训练点云。重复检查不涵盖近似画面。对其他数据若发现相同内容，记录首见及重复的层级和样本，便于核实复制、摄像头冻结或拍摄场景。单项重复不能直接证明训练与评估泄漏。外部预训练权重的来源仍须单独确认。

## 如何在复制前后复核

在 Linux avnl 环境的仓库根目录准备一个新输出目录名。全量版本使用下列命令。mini 检查把版本改成 v1.0-mini。两次检查须使用相同数据版本、采样数和处理逻辑。

~~~bash
export CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD"
python -B tools/eval/content_v173.py --root "$NUSCENES" --version v1.0-trainval \
    --samples 4096 --out work_dirs/source_content
python -B tools/eval/content_v173.py --root "$COPY" --version v1.0-trainval \
    --samples 4096 --compare work_dirs/source_content/content.json --out work_dirs/check_copy
~~~

工具对比三个层次的摘要。第一项覆盖元数据和窗口身份，第二项覆盖逐帧相对文件路径和原始字节，第三项包含模型缩放后 RGB、有效可见目标，以及训练时使用的点云投影。挂载根目录允许不同。解码器和数值库变化可能造成处理后摘要不同。运行前可先用[合成用例](../tests/test_content_v173.py)检查搬迁、内容篡改、视点重复、细小有效范围和损坏文件的处理。

该审计与训练程序解耦，训练和断点签名没有自动加入这些内容摘要。在新的数据副本上，需要使用同一份参考清单另行检查。完整 trainval 尚未在本机实测，这里的通过结论限于 mini。
