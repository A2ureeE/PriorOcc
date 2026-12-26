# v14.9 保留前几轮的镜像和教师研究

[v13.1](priorocc_v131_mini.md) 的开放主干微调提升明显。它从 v96_both 的六轮冻结特征训练与八轮时间读出出发。[镜像](priorocc_v123_views.md) 保住更多行人并提高几何分数，却丢了卡车。[粗教师](priorocc_v109_plan.md) 对冻结特征版本的收益集中在个别地块。这里检查开放主干能否改变两者的取舍，避免只用较早的学生决定下一步。

| 组别 | 空间起点 | 读出起点 | 最后三轮 |
|---|---|---|---|
| open | v96_both | 对应 fixed_flux | 主干、空间网络和两读出同时微调 |
| mirror | v12.3 的左右镜像增强 | 与之共同训练后拟合的 fixed_flux | 与 open 相同，不再镜像 |
| mentor | v10.9 的 v109_both | 同一空间权重拟合的 fixed_flux | 与 open 相同，不再加载教师 |

三组图像主干起点相同，两个种子重新核对六个训练场景、206 个训练起点、时间外推方式、相机标定和初始权重摘要，空间参数按同一结构严格加载。每组都保留原始六路 RGB、自预测前置语义以及历史预测。使用不同起点意味着早期训练顺序、教师与时间读出均可能产生影响。这里只检查完整训练路线，不能归因于单独一个模块。

[起点校验](../tools/eval/protocol_v149.py) · [相同微调流程](../tools/eval/train_matched_student.py)。运行 `python tools/eval/run_camera_followups.py v149`。

## 单独重放教师起点

[单独的 v15.8 入口](../tools/eval/protocol_v158.py) 复用上述 mentor 的输入、权重恢复和训练规则。运行 `python tools/eval/run_camera_followups.py v158` 只跑 mentor 两种子，独立生成自己的目录。原 v14.9 两组入口保留。若只完成这一对，不能由此推断镜像空间初始化的效果。相机编码时翻转的 [v15.0](priorocc_v150_views.md) 在训练的不同阶段使用不同表示。
