# PriorOcc v9.0 研究交接

承接 [v8.9 起点语义和历史](priorocc_v89_handoff.md)。目前建议保留 Real_v90_early 作为新的学生主对照。把前置类别证据移到共享空间网络入口后，当前与未来都有较稳定的增益，且参数量保持不变。但相对外部分割加内部历史的参照仍无法确认优势，几何和小目标仍有损失。暂缓正式训练。

## 设计与可归因范围

保持 §7.1 三问。六相机 RGB 共用冻结的预训练 R50/FPN，在特征格上预测语义，沿用 v8.6 的可见首表面语义监督、类别与深度联合分配、象限配对与三维重投影。推理无外部分割和真值输入。这个学生的语义先验由自身图像产生，训练仍需占用标签和激光深度。历史由外部于单帧解码器的轻量路径头处理，同一学生处理当前和上一帧，过去两段自车位姿用于外推。没有在线教师和学生双模型。

v8.6 已经让语义参与抬升。空间网络将物理层统计与视觉特征送入主干，再将 51 通道柱语义经 sem_embed 加在语义解码端。v9.0 early 把这一次加法移到共享主干首层归一化后、SiLU 前，删除末端的重复路径。这样空占、辅助空间损失和细节分支也能使用柱语义。单元测试核对同种子初始参数逐项一致，空类分数对 sem_embed 的梯度从无变为非零。对照验证整体改动有效，无法把收益单独归给某个分支或梯度路径。下一项机制检查可在注入前截断回传给语义生成器的梯度，保留语义前向和嵌入层自身训练。

同时试验按类别表示连续高度。设进入一根柱的保留点有深度质量 w，条件语义 q，归一化高度 z。用 Σwq(1−z) 和 Σwqz 取代原先按基础层和其余层分别归一化的语义，两行共用 Σw+0.05 分母。独立性对照将这两行改为行列和的外积除以总质量，保留每类和每行总量，删除两行内的类别与高度对应。高处类别峰值、物理层信息和原始联合抬升仍在，两组独立重训。这个局部对照不能回答整个语义深度联合建模是否有效。

## 统一评测

同 [v8.6 协议](priorocc_v86_handoff.md)，6 训练场景和 4 个多次使用的开发场景，两个种子分别 6 轮空间、8 轮路径。空间模型均 150,111 参数，不计冻结主干与时序读出。所有 fixed_flux 都在各自空间模型上以相同设置拟合 dual 与 flux。当前全 162 帧、未来 138 个合法锚点，固定 17 类分母。最后对两种子平均。空间训练 CSV 的单帧指标不替代完整时序结果。[全部路径、动态和小目标成绩](../experiment_reports/v90_joint/paired.csv)。

| 模型 | 3D | 0.5 s | 1 s | 1.5 s | 2 s | 4D 均值 | 几何 3D / 4D | 行人 3D / 4D | 动态八类 4D |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v8.5 外部先验参照 | 14.062 | 13.116 | 12.236 | 11.563 | 11.093 | 12.002 | 53.525 / 52.923 | 16.211 / 11.213 | 6.734 |
| v8.6 学生 | 13.207 | 12.319 | 11.433 | 10.786 | 10.428 | 11.241 | 53.314 / 52.661 | 13.957 / 8.938 | 5.800 |
| v8.9 柱时序读出 | 13.792 | 12.726 | 11.899 | 11.336 | 10.922 | 11.721 | 52.761 / 52.238 | 15.296 / 10.060 | 7.281 |
| v9.0 early | 14.198 | 13.170 | 12.334 | 11.672 | 11.194 | 12.092 | 53.092 / 52.316 | 16.124 / 10.446 | 6.871 |
| v9.0 height | 13.402 | 12.437 | 11.553 | 10.951 | 10.456 | 11.349 | 52.837 / 51.863 | 14.609 / 9.888 | 5.649 |
| v9.0 independent | 13.551 | 12.549 | 11.680 | 11.031 | 10.531 | 11.448 | 53.017 / 52.126 | 14.885 / 9.985 | 5.921 |

* early 相对 v8.6，两种子 3D 各 +0.841 / +1.142，4D +0.618 / +1.084。[分场景和种子](../experiment_reports/v90_joint/scene_seed.csv) 共八项配对，3D 七项提升，4D 八项提升。这八项共享数据和权重。逐一排除四个开发场景再合并计数，3D 增益范围 +0.624 至 +1.186，4D +0.623 至 +1.014。相对 v8.5 外部参照的相应区间为 −0.123 至 +0.291，−0.068 至 +0.213。种子 1 两项都未超过外部参照。[去场景检验](../experiment_reports/v90_joint/leave_one_out.csv)。与 v8.9 相比，整体提升但 4D 动态八类低 0.410 点。
* [按类拆解](../experiment_reports/v90_iou.csv)，去掉卡车其余 16 类相对 v8.6 仍增 0.747 / 0.614 点。行人未来精确率从 24.08% 到 22.68%，召回从 12.39% 到 16.13%。其他类未来 IoU 下滑 1.373。3D 摩托车、自行车、锥桶从 6.134 / 0.048 / 0.313 变为 6.127 / 0.069 / 0.062。连续高度配对相对去配对的两行模型低 0.149 / 0.099，当前证据不支持继续替换原层统计。
* 同权重 [2 秒位置诊断](../experiment_reports/v90_early_motion/motion.csv)，移动行人进入位置的同类召回从 6.33% 到 10.03%，已腾空位置的同类残留从 3.09% 到 4.09%。汽车从 6.10% / 22.55% 到 6.00% / 22.64%。height 行人 8.53% / 3.19%，汽车 7.13% / 25.04%。independent 行人 8.46% / 3.41%，汽车 6.11% / 23.50%。不能据此宣称运动估计得到解决。
* RTX 5060，种子 0，预热后完整历史 151 帧，六路 RGB 在线推理计时不含解码。中位 / P90 毫秒、分配峰值 MiB 分别为 v8.6 的 24.79 / 26.24、305.63，[early](../experiment_reports/v90_early_rgb/fixed_flux/timings.csv) 23.92 / 25.29、305.71，height 23.33 / 25.15、306.00，independent 24.55 / 25.54、306.41。单次测量只说明同量级。三个变体 fixed_flux 在线和缓存指标最大绝对差小于 0.00003 点。
* [独立六相机输入检查](../experiment_reports/v90_manifest.json) 取共同训练帧 0，六个空间权重各 640,000 个标签与缓存逐个相同，内外参相同。已核对 SHA-256 与时序路由记录。三个结构能加载同形状参数，必须保留原权重名、run.json 和对应路由。新训练脚本保存文件名和摘要并检查错配。旧记录不回填。

## 复跑

WSL 仓库根目录，复用 v8.6 的无分割特征缓存。此次实验工作目录为 work_dirs/v90_spatial，复跑另建临时目录。原始报告在 experiment_reports。为观察波动保留两种子原始计数，不要求原子聚合逐位相同。

```bash
set -eu
export PYTHONPATH="$PWD" PYTHONHASHSEED=0
py=/home/azure/miniconda3/envs/avnl/bin/python
d=$(mktemp -d work_dirs/replay90.XXXXXX)
rgb=work_dirs/v86_rgb.pt
"$py" tools/eval/eval_real_nuscenes_v7.py --fold 5 --variants Real_v90_{early,height,independent} --cache "$rgb" --save-dir "$d/v90_spatial" --csv "$d/v90_spatial_train.csv"
all=()
for tag in v90_early v90_height v90_independent; do
    w=("$d"/v90_spatial/Real_${tag}_{0,1}.pth)
    all+=("${w[@]}")
    "$py" tools/eval/forecast_paths.py "${w[@]}" --cache "$rgb" --out "$d/$tag" --methods dual flux --with-fixed --ego acceleration
    "$py" tools/eval/stream_priorocc.py --checkpoint "${w[0]}" --routes "$d/$tag/Real_${tag}_0.json" --cache "$rgb" --method all_paths --out "$d/${tag}_rgb"
    "$py" tools/eval/audit_path_motion.py "${w[@]}" --cache "$rgb" --paths "$d/$tag" --out "$d/${tag}_motion"
done
"$py" tools/eval/report_priorocc_joint.py experiment_reports/{v85_teacher_acc,v86_surface,v89_pillar} "$d"/{v90_early,v90_height,v90_independent} --out "$d/v90_joint" --leave-one-out
"$py" tools/eval/decompose_priorocc_iou.py experiment_reports/v86_surface/fixed_flux "$d"/v90_{early,height,independent}/fixed_flux --out "$d/v90_iou.csv"
"$py" tools/eval/check_student_manifest.py "${all[@]}" --cache "$rgb" --out "$d/v90_manifest.json"
"$py" -m pytest -q tests --disable-warnings --tb=short
```
