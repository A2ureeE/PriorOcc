# PriorOcc v9.1 至 v9.2 研究交接

承接 [v9.0 早期语义](priorocc_v90_handoff.md)。保留 v9.0 early + fixed_flux 作为主对照。v9.1 读出改善移动汽车进入与腾空、行人召回和部分几何，但未保持总体精度与成本。v9.2 指向同一 BEV 柱内的语义分配，比增加预测后处理更值得深挖。没有正式训练结论。

## v9.1 重新检查空类与非空类的竞争

冻结两种子 v9.0 early 及各自 dual 路径，沿用 [v8.9](priorocc_v89_handoff.md) 的 13,989 参数柱时序读出、8 轮和同一批抽样。比较三种训练分布。普通 time 将 18 类一起归一化。margin 用最高非空分数与空分数的差计算非空概率，再乘 17 类条件分布。detached 的前向与 margin 一致，只切断最高非空分数在上述差值里的直接梯度，仍更新条件类别和共享层。三者推理都按原始得分取最大值，训练分布只是可微代理。三个时序头在同一个空间模型上分别训练。保持当帧全 162 帧、未来 138 锚点、固定 17 类的口径。

| 方法 | 3D | 0.5 s | 1 s | 1.5 s | 2 s | 4D 均值 | 几何 3D / 4D | 行人 3D / 4D | 动态八类 4D |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| early fixed_flux | 14.198 | 13.170 | 12.334 | 11.672 | 11.194 | 12.092 | 53.092 / 52.316 | 16.124 / 10.446 | 6.871 |
| time | 13.924 | 12.905 | 12.198 | 11.680 | 11.283 | 12.016 | 52.978 / 52.340 | 16.406 / 11.487 | 7.433 |
| margin | 13.916 | 12.909 | 12.254 | 11.656 | 11.296 | 12.029 | 53.355 / 52.457 | 16.347 / 11.650 | 7.253 |
| detached | 13.928 | 12.863 | 12.248 | 11.747 | 11.282 | 12.035 | 53.280 / 52.389 | 16.066 / 11.199 | 7.086 |

[按类结果](../experiment_reports/v91_joint/paired.csv)和[分解](../experiment_reports/v91_iou.csv)。三种更新的 3D 摩托车均从 6.13 降到 3.72 至 4.15。margin 相对 fixed_flux 的 2 秒增益 0.102 点，排除卡车后其余 16 类均值下降 0.097。按同权重[实际运动位置](../experiment_reports/v91_margin_motion/motion.csv)测 2 秒进入召回 / 已腾空残留。汽车从 6.00% / 22.64% 变为 time 6.77% / 14.80%、margin 7.59% / 18.23%、detached 7.77% / 17.82%。行人从 10.03% / 4.09% 到 21.38% / 14.25%、20.57% / 13.03%、19.59% / 11.34%。后者残留依旧高。种子 0 六路 RGB 计时中位 / P90 分别为 24.72 / 26.27、23.81 / 24.74、23.98 / 25.58 毫秒，分配峰值约 306 MiB。预热和历史筛选与上一版相同，不含图片解码。

## v9.2 保持质量的干预实验

只用原 v9.0 early + fixed_flux 权重，重新生成每种干预下的整个历史。改动发生在选择深度、裁剪越界点之后、聚合入 BEV 之前。深度概率、坐标、支撑点及视觉特征保持不变。

* ray 把同一相机同一特征格内的条件语义换成该格所有保留深度点的加权平均。每条射线保留原本的类别总质量，各深度点保留原本的权重。
* column 对同一个 BEV 柱做相同的加权平均。保留柱内的总类别质量，混合不同高度、射线和相机贡献。改变了峰值统计，不能把影响全归于高度。
* vru_road 把自行车、摩托车、行人的条件语义全部转入行驶区。class_cycle 把所有类别通道循环移动五位。后两项为极端破坏性压力测试，不能当作自然先验误差的估计。

| 干预 | 3D | 0.5 s | 1 s | 1.5 s | 2 s | 4D 均值 | 几何 3D / 4D | 行人 3D / 4D | 动态八类 4D |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 原样回放 | 14.198 | 13.170 | 12.334 | 11.672 | 11.194 | 12.092 | 53.092 / 52.316 | 16.124 / 10.446 | 6.871 |
| ray | 13.726 | 12.714 | 11.961 | 11.335 | 10.826 | 11.709 | 52.617 / 52.081 | 15.619 / 10.095 | 6.752 |
| column | 12.500 | 11.768 | 11.094 | 10.539 | 10.081 | 10.870 | 52.298 / 51.667 | 11.555 / 7.394 | 5.626 |
| vru_road | 11.907 | 11.121 | 10.603 | 10.174 | 9.937 | 10.459 | 53.110 / 52.796 | 0.172 / 0.102 | 4.610 |
| class_cycle | 3.294 | 3.246 | 3.233 | 3.232 | 3.193 | 3.226 | 39.733 / 39.263 | 0.003 / 0.001 | 0.919 |

[按场景复核](../experiment_reports/v92_joint/leave_one_out.csv)。逐一去掉开发场景，原样相对 ray 的优势 3D 在 0.280 至 0.763，4D 在 0.251 至 0.642。相对 column 分别为 1.185 至 2.062、0.800 至 1.447。原样与 v9.0 在三位小数处一致。说明现有预测依赖于位置相关的分类信息。干预会使输入偏离训练分布，这不是从头训练的结构收益。删除弱势交通参与者语义后，几何均值甚至有所提高，却几乎完全失去行人。单看几何或单看类别都容易误判。这组只用来检查因果依赖，临时变换没有部署计时，未生成独立候选模型。

## 单模型真实训练步骤和跨进程恢复

本机 RTX 5060 8 GB，PyTorch 2.7.0+cu128。[成本原始数据](../experiment_reports/v91_window)。每步真实并行 B 段样本，每段读两帧各六路原始 RGB、过去两段位姿，上一帧停止梯度，当前图像主干以 BF16 重算且允许梯度，主干 BN 统计固定。v9.0 空间学生和时序读出共用 AdamW。全当前监督加五个时刻各 2,048 个可见体素。仅几何缓存，无外部教师或分割标签。四个预取线程，预热 8 段，再计时 32 段。计入循环预取与首尾开销的吞吐，数据和训练列为每步中位数。

| 训练的时序读出 | 真实批量 | 段/秒 | 数据 ms | 训练 ms | allocated / reserved MiB |
|---|---:|---:|---:|---:|---:|
| flux | 2 | 7.40 | 31.31 | 237.84 | 2378 / 2652 |
| flux | 4 | 7.57 | 67.70 | 456.12 | 4372 / 4802 |
| dual 与 flux，共同用于 fixed_flux | 2 | 7.27 | 22.71 | 249.94 | 2378 / 2656 |
| dual 与 flux，共同用于 fixed_flux | 4 | 7.28 | 67.39 | 478.76 | 4372 / 4812 |
| dual 与 time | 2 | 6.78 | 32.78 | 259.34 | 2378 / 2616 |
| dual 与 time | 4 | 6.93 | 66.60 | 506.64 | 4374 / 4798 |

固定空占双读出同一组图像与采样，两个读出损失平均，模型共 25,035,323 参数。B4 只比 B2 快约 0.2%，一次短测无法区分这种小差异。此处建议暂以 B2 检查训练，B4 保留为吞吐选项。没有测 4090，也未证明短测训练方式能复现冻结特征的最终精度。首次将构造函数提取成共用入口时预取列表找不到 records，在首步前失败，已修复并重跑。早期失败对应的空目录 fixed_4d_b2 没有数据。

每组在相同进程额外做一次存读并重放，损失一致，参数相对 L2 差小于 2.3×10⁻⁷。另做 [B2 fixed_flux 跨进程验证](../experiment_reports/v91_window/process_restart_b2.json)。两次更新后保存约 301 MB，保存 1.67 秒，读取 1.51 秒。先完成直接更新并退出，再开新进程重建输入顺序、恢复游标、模型、AdamW 和 PyTorch 随机状态。恢复后使用相同的 142 / 147 号训练锚点，步数到 3，损失均为 19.38503838。参数相对 L2 差 3.09×10⁻⁷，动量及二阶矩相对差 9.72×10⁻⁴ 和 1.08×10⁻³，未达到逐位一致。不能推断长训练无漂移。此处没有正式调度器、随机增强、分布式采样或正式检测器数据管线。

## 复跑

按 v9.0 交接生成匹配的空间权重和路由。下面使用已有权重路径，换用重训结果时需同步替换两个位置。压力测试继承同一份路由，只在 audit_live_pairing.py 里执行干预。

```bash
set -eu
export PYTHONPATH="$PWD" PYTHONHASHSEED=0
py=/home/azure/miniconda3/envs/avnl/bin/python
d=$(mktemp -d work_dirs/replay91.XXXXXX)
rgb=work_dirs/v86_rgb.pt
w=(work_dirs/v90_spatial/Real_v90_early_{0,1}.pth)
src=experiment_reports/v90_early
"$py" tools/eval/fit_arrival.py "${w[@]}" --paths "$src" --out "$d/v91_margin" --methods pillar_time pillar_margin pillar_detached
"$py" tools/eval/stream_priorocc.py --checkpoint "${w[0]}" --routes "$d/v91_margin/Real_v90_early_0.json" --cache "$rgb" --method all_paths --out "$d/v91_margin_rgb"
"$py" tools/eval/audit_path_motion.py "${w[@]}" --cache "$rgb" --paths "$d/v91_margin" --out "$d/v91_margin_motion"
"$py" tools/eval/report_priorocc_joint.py experiment_reports/{v85_teacher_acc,v86_surface,v89_pillar} "$src" "$d/v91_margin" --out "$d/v91_joint" --leave-one-out
"$py" tools/eval/decompose_priorocc_iou.py "$src/fixed_flux" "$d"/v91_margin/{pillar_time,pillar_margin,pillar_detached} --out "$d/v91_iou.csv"
"$py" tools/eval/audit_live_pairing.py "${w[@]}" --paths "$src" --out "$d/v92_pairing"
"$py" tools/eval/report_priorocc_joint.py experiment_reports/v86_surface "$src" "$d/v92_pairing" --out "$d/v92_joint" --leave-one-out
"$py" tools/eval/decompose_priorocc_iou.py "$d"/v92_pairing/{clean,ray,column,vru_road,class_cycle} --out "$d/v92_iou.csv"
for mode in surface_4d pillar_4d fixed_4d; do
    for batch in 2 4; do
        "$py" tools/eval/bench_priorocc_window.py --mode "$mode" --student Real_v90_early --batch "$batch" --prefetch 4 --recompute --check-resume --cache work_dirs/v85_geometry.pt --out "$d/v91_window/${mode}_b${batch}"
    done
done
"$py" tools/eval/check_window_restart.py --out "$d/v91_window/process_restart_b2.json"
"$py" -m pytest -q tests --disable-warnings --tb=short
```

## v9.3 复验设计

使用原 fold 5 的新种子 2 和 3，按相同预算重训 v8.6、v9.0 early、以及仅切断柱语义输入回传的 detach。增加 current 只使用当前图像的路径头，保持过去位姿外推不变。训练场景和开发场景均未更新。以下按本轮执行顺序列出命令，输出必须使用空目录。断点恢复先检查运行中的 Python 和权重、报告，不可在已有输出上重新提交。

```bash
set -eu
export PYTHONPATH="$PWD" PYTHONHASHSEED=0
py=/home/azure/miniconda3/envs/avnl/bin/python
"$py" tools/eval/eval_real_nuscenes_v7.py --fold 5 --first-seed 2 --n-seeds 2 --variants Real_v86_surface Real_v90_early Real_v93_detach --cache work_dirs/v86_rgb.pt --save-dir work_dirs/v93_replication --csv experiment_reports/v93_replication_train.csv
"$py" tools/eval/forecast_paths.py work_dirs/v93_replication/Real_v86_surface_2.pth work_dirs/v93_replication/Real_v86_surface_3.pth --cache work_dirs/v86_rgb.pt --out experiment_reports/v93_base --methods current dual flux --with-fixed --ego acceleration
"$py" tools/eval/stream_priorocc.py --checkpoint work_dirs/v93_replication/Real_v86_surface_2.pth --routes experiment_reports/v93_base/Real_v86_surface_2.json --cache work_dirs/v86_rgb.pt --method all_paths --out experiment_reports/v93_base_rgb
"$py" tools/eval/audit_path_motion.py work_dirs/v93_replication/Real_v86_surface_2.pth work_dirs/v93_replication/Real_v86_surface_3.pth --cache work_dirs/v86_rgb.pt --paths experiment_reports/v93_base --out experiment_reports/v93_base_motion
"$py" tools/eval/forecast_paths.py work_dirs/v93_replication/Real_v90_early_2.pth work_dirs/v93_replication/Real_v90_early_3.pth --cache work_dirs/v86_rgb.pt --out experiment_reports/v93_early --methods current dual flux --with-fixed --ego acceleration
"$py" tools/eval/stream_priorocc.py --checkpoint work_dirs/v93_replication/Real_v90_early_2.pth --routes experiment_reports/v93_early/Real_v90_early_2.json --cache work_dirs/v86_rgb.pt --method all_paths --out experiment_reports/v93_early_rgb
"$py" tools/eval/audit_path_motion.py work_dirs/v93_replication/Real_v90_early_2.pth work_dirs/v93_replication/Real_v90_early_3.pth --cache work_dirs/v86_rgb.pt --paths experiment_reports/v93_early --out experiment_reports/v93_early_motion
"$py" tools/eval/forecast_paths.py work_dirs/v93_replication/Real_v93_detach_2.pth work_dirs/v93_replication/Real_v93_detach_3.pth --cache work_dirs/v86_rgb.pt --out experiment_reports/v93_detach --methods current dual flux --with-fixed --ego acceleration
"$py" tools/eval/stream_priorocc.py --checkpoint work_dirs/v93_replication/Real_v93_detach_2.pth --routes experiment_reports/v93_detach/Real_v93_detach_2.json --cache work_dirs/v86_rgb.pt --method all_paths --out experiment_reports/v93_detach_rgb
"$py" tools/eval/audit_path_motion.py work_dirs/v93_replication/Real_v93_detach_2.pth work_dirs/v93_replication/Real_v93_detach_3.pth --cache work_dirs/v86_rgb.pt --paths experiment_reports/v93_detach --out experiment_reports/v93_detach_motion
"$py" tools/eval/report_priorocc_joint.py experiment_reports/v93_base experiment_reports/v93_early experiment_reports/v93_detach --out experiment_reports/v93_joint --leave-one-out --seeds 2 3
"$py" tools/eval/decompose_priorocc_iou.py experiment_reports/v93_base/fixed_flux experiment_reports/v93_early/fixed_flux experiment_reports/v93_detach/fixed_flux --seeds 2 3 --out experiment_reports/v93_iou.csv
"$py" tools/eval/check_student_manifest.py work_dirs/v93_replication/Real_v86_surface_2.pth work_dirs/v93_replication/Real_v86_surface_3.pth work_dirs/v93_replication/Real_v90_early_2.pth work_dirs/v93_replication/Real_v90_early_3.pth work_dirs/v93_replication/Real_v93_detach_2.pth work_dirs/v93_replication/Real_v93_detach_3.pth --cache work_dirs/v86_rgb.pt --out experiment_reports/v93_manifest.json
```
