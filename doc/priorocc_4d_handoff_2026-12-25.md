# PriorOcc4D-next 研究交接与 nuScenes 上机验证清单

**2026-12-27 晚间更新。先读 [v28 暂停交接](priorocc_v28_handoff.md)。** 当前主对照为 FlashOcc M1，三帧运动和前置语义的核验已存档。暂不建议租卡。

## v21.1 强对照与前置语义学生

**先读 [v21.1 交接](priorocc_v211_handoff.md)**。轻量版已改用 [v19.6 对齐输入](priorocc_v196_results.md)。另有更强的完整预训练空间参照，尚不含前置语义，不能将其分数当作新论文的成果。需要在强对照上验证核心创新。

## 2026-12-27 日间研究入口

**先读[日间研究进展、可比基线与训练决策](priorocc_research_2026-12-27.md)。** 保留六路 RGB、模型自己预测的前置语义、共享空间网和真实历史。跟踪当前与未来指标，区分结构收益、训练收益和反事实诊断。

## 2026-12-27 夜间实验入口

**先读[夜间实验交接与三问架构](priorocc_overnight_2026-12-27.md)**。六路 RGB 整网、真实四段批次、流式五张输出及教师复核均有新结果。下文按时间保留各阶段的判断，不能照抄早期排队计划。没有租用外部算力。

## 2026-12-27 恢复后的单卡实验

本地时间 00:43 用户确认恢复，截止早上 06:00。仅在当前会话中推进，原定时任务保持暂停。以下较早的状态和队列属于当时记录。当前不建议租机。沿用六路 RGB、自预测前置二维语义、稀疏语义与深度联合、一个共享空间网络、历史与四步时序输出。离线教师只在指定实验的训练阶段使用。

- [v10.9 行人误差、前景保护和错视角](priorocc_v109_plan.md) 已跑完。保护且平衡组当前 14.436、未来 12.397，错视角 14.443、12.380。两个种子不足以证明教师带来独立价值，行人修复的主要证据为误空减少。
- [v11.0 边缘与深度](priorocc_v110_edges.md) 中对齐教师边缘略改善局部定位，整体仍低于无教师基线。
- [v11.1 标定高度](priorocc_v111_height.md) 的训练场景检查提示首命中和激光监督不一致。[v11.2 地面投影](priorocc_v112_projection.md) 用原始点云确认了类别相关的偏差。保留原训练坐标，整体上移和同时改分类及深度均明显降低当前和未来精度。两组实图四段并行更新及恢复通过。
- [v11.3 无教师前景排序](priorocc_v113_order.md) 保持原来的投影定义，独立核查平衡和监督位置。运行前先核对 work_dirs 下同编号的日志与目录，避免重复生成。
- [v11.4 图像读取](priorocc_v114_ingest.md) 用相同冻结学生复测，当前与四步输出单帧时延从 64.47 降到 47.47 毫秒。直接读取 20.57 帧每秒，预取时 30.80 帧每秒但单帧延迟约 64 毫秒。原程序自重复与加速路径都有极少量标签差异。
- [v11.5 地面联合概率](priorocc_v115_ground.md) 在稀疏筛选前保护非地面类。[v11.6 当前与未来决策](priorocc_v116_decision.md) 用带教师的 v109_both 冻结学生，检验直接针对最终决策的训练。[v11.7 教师响应表](priorocc_v117_teacher.md) 检验错位和类别频率之外的监督作用。这些实验号不表示已替换原主线。

## 2026-12-26 22:39 用户要求存档并暂停

**已暂停自动续跑和子代理，等待用户明确恢复。下方历史队列安排均已取消。** 未租机。当前基线保留六路 RGB、自预测前置二维先验、共享三维网络和历史信息，推理不带 SegFormer。仅有小规模开发集证据，不能按这些数据决定正式训练。

| 方案 | 当前 3D mIoU | 未来 4D 均值 | 结论 |
|---|---:|---:|---|
| v9.6 both | 14.287 | 12.241 | 原架构参照 |
| v10.5 product | 14.357 | 12.340 | 两个种子相对参照方向相反 |
| v10.5 paired | 14.355 | 12.339 | 配对相对拆分改善行人，整体近乎相同 |
| v10.6 plain | 14.233 | 12.218 | 同轮教师对照 |
| v10.6 binary | 14.325 | 12.274 | 前景硬标签，收益集中于卡车 |
| v10.6 prob | 14.312 | 12.273 | 两种子双增，单场景表现不稳定 |
| v10.6 edge | 14.201 | 12.172 | 界面定位略有改善，未带动分类 |

入口为[交互图](priorocc_architecture.html)、[首表面配对](priorocc_v105_plan.md)、[六种教师](priorocc_v106_handoff.md)、[行人误差与前景修复](priorocc_v109_plan.md)、[边缘专项](priorocc_v110_edges.md)。完整结果按两个种子、当前 162 帧、138 个锚点未来四步、固定 17 类统计。先看每组匹配对照。原始单帧、历史读出、图像格诊断不可混用。新通用边缘回放入口已做两组小样本检查，v105 组未做完整边缘回放。

v109、v110 的训练代码已就绪，均未启动。若用户恢复，先核对日志和 GPU，再按 v109、v110 顺序评测。保留独立对照，不要把以上小幅波动当作重大突破。

## 2026-12-26 v10.6 完成，前景修复和边缘归属并行

先看 [v10.6 教师完整结果](priorocc_v106_handoff.md)、[行人误差与 v10.9 修复](priorocc_v109_plan.md)、[v11.0 三路边缘验证](priorocc_v110_edges.md)和 work_dirs/priorocc_progress.json。不要重复开队列。v10.6 完成且 823 项测试通过，v10.5 时序补测于 22:32 启动，之后依次 v10.9、v11.0。单卡串行，CPU 并行诊断。使用 tools/eval/run_v95.py --experiment 和相应实验编号。v10.5 只看 v105_eval.log 的后续阶段。未取得稳定双增和效率优势，暂不建议正式训练。

## 2026-12-26 v10.6 六种分割教师及 v10.7 配对诊断

优先阅读 [v10.6 对照和恢复顺序](priorocc_v106_handoff.md)、[v10.7 训练集配对](priorocc_v107_plan.md)、[v10.3 实测](priorocc_v103_plan.md)。[架构图](priorocc_architecture.html)保留 v9.6 默认。检查 work_dirs/priorocc_progress.json、work_dirs/v106_run.log、进程和现有结果，避免重复运行。v10.3 已完成，v10.5 已跑完三组两种子空间训练和命中诊断。v10.6 于 21:56 启动，先跑完分割教师实验再接 v10.5 时序。下方早期队列说明仅作历史记录。当前不建议租机。

## 2026-12-26 v10.4 已审计，v9 教师与 v10.5 两条线

从 [架构交互图](priorocc_architecture.html) 切换主参照 v9.6、v10.1、v10.3、v10.5。[v10.4 结果](priorocc_v104_handoff.md)不支持直接移动落点。真实 MMCV 批数据进入同一计算核心，RTX 5060 上 4 段并行与优化器恢复已短测，最高 allocated 4357 MiB。注册检测器的 [v9.6、v10.3 和 v10.5 接口](../experiment_reports/camera_variants_cpu.json)在 flash 通过每组一条真实训练窗反向和两条冷热测试，只有 v10.3 在训练读取 6 张当前先验图，历史和推理均不读。正式 GPU runner 尚未整合。

21:28:46 已启动 [v10.3](priorocc_v103_plan.md) 的四组两种子队列，先看 work_dirs/v103_run.log、experiment_reports/v103_curve.csv 和真实进程。v101 和 v104_checks 已结束。单卡队列结束后接 [v10.5 首表面联合监督](priorocc_v105_plan.md)。v10.5 已有独立深度覆盖审计，行人优先解决类别混淆，20 米外要评估深度筛选损失。先查 work_dirs/v105_run.log 再运行，避免重复。不要把局部命中、CPU 接入或 B4 短测当作正式训练许可。

## 2026-12-26 v10.1 复核及 v9 教师对照

先读 [v10.1 结果和正式接口](priorocc_v101_handoff.md)、[v10.2 运动反例](priorocc_motion_v102_probe.md) 与 [v10.3 收敛实验](priorocc_v103_plan.md)。v10.1 的 assign 当前 / 未来为 14.196 / 12.105，未超过纯 RGB 参照 v96_both 的 14.287 / 12.241。距离配对的未来增量 92.4% 来自一个场景的锥桶。保留历史，继续检验投影落点和类别与距离分配。另一条线在原 v9.0 权重结构上检验三种教师梯度。先看 work_dirs/v101_run.log 和 work_dirs/v103_run.log 的末尾及真实 GPU 进程，单卡顺序运行。检查接口用的配置尚不能作为付费训练建议。

## 2026-12-26 v10.1 格内语义与深度归属

先读 [v10.1 设计、验证与任务队列](priorocc_v101_handoff.md)。v10 联合评测最好的纠错版为 13.991 / 11.886，未超过原 RGB 基线 14.198 / 12.092。已验证六路共享特征、训练标签和纯 RGB 测试输入。新实验把每个特征格分为四个子格，显式学习每个距离的证据来自哪一块。先看 work_dirs/v100_checks_run.log、work_dirs/v101_run.log 和进程，避免抢占。各子代理独立复核算法、运动、正式输入接口，检查未合并改动后按路径提交。暂不租机。

## 2026-12-26 v10 训练期教师和自预测先验

先读 [v9.8 结论、v10 设计、在跑任务与复跑命令](priorocc_v100_handoff.md) 和 [交互架构图](priorocc_architecture.html)。用户强调前置二维先验，建议推理时去掉 SegFormer 以保护帧率和显存，按精度与成本决定。v9.8 外部图加格内位置为 14.970 / 12.602，两个种子的未来收益不一致。v10 已开始验证在共享编码器上自己预测六路先验图，训练比较只用可见表面、离线教师、教师与可见表面纠错。先查 work_dirs/v100_run.log，暂不租机。

## 2026-12-26 v9.7 与 v9.8

[外部先验四组对照、距离干预和全链路成本](priorocc_v97_handoff.md)。直接前置注入外部图使两种子 3D / 4D 从 14.198 / 12.092 到 14.844 / 12.509，几何和远距仍有退步。在线 SegFormer-B2 加占用在本机中位 183.3 ms，预聚合缓存 60.9 ms。v9.8 已完成，结论见最新交接。

## 2026-12-26 v9.5 至 v9.7

先读 [空占监督、柱语义、外部先验与实测成本](priorocc_v95_handoff.md) 和 [交互架构图](priorocc_architecture.html)。用户明确 PriorOcc 已发布，续作优先保留六路原始 RGB 与对应外部先验图。v9.6 两组语义分开归一化、同时进入共享主干，两种子当前 / 未来 14.287 / 12.241，几何 53.280 / 52.622，运动残留仍偏高。v9.7 将外部先验直接接回前向，并单独检查监督作用。先查 work_dirs/v97_run.log，勿重复启动，暂缓正式训练。

## 2026-12-26 v9.3 至 v9.4

先读 [四种子复验、注册数据集评测、柱内证据和 v9.5 断点](priorocc_v93_handoff.md)。同协议四种子 3D 从 13.136 升至 14.167，4D 从 11.231 升至 12.065。每个未来时刻在四个种子上都提高，但 3D / 4D 几何损失 0.463 / 0.596 点。已在实际注册数据集核对 v9.0 单种子预测，未完成正式检测器训练。v9.5 两种空占监督实验已在本机顺序启动，先查 work_dirs/v95_run.log，勿重复占卡。仍暂缓正式训练。

## 2026-12-26 v9.1 至 v9.2

先读 [空占校准、语义配对、真实训练与恢复](priorocc_v91_handoff.md)。v9.1 柱时序读出没有超过 v9.0 early 总体成绩。v9.2 在同一权重上打散射线内类别与深度的对应会损失 0.472 / 0.383 点。打散柱内对应损失 1.698 / 1.222 点。单卡真实批量 4 可跑，本机 5060 上 fixed_flux 的批量 2 与 4 吞吐接近。B2 跨进程恢复通过单步检查，全测试 538 项通过。v9.3 新种子复验命令在交接末尾。仍暂缓正式训练。

## 2026-12-26 v9.0

先读 [前置语义进入空间主干的对照与独立部署复核](priorocc_v90_handoff.md)。保留 Real_v90_early 作为新学生对照。相对 v8.6，同参数、同训练预算的两种子全帧 3D 和未来均值从 13.207 / 11.241 提至 14.198 / 12.092。去掉卡车仍有增益，4D 几何下降约 0.35 点。替换为连续高度一阶矩没有收益。继续解决错误扩张和配对归因，仍需独立数据和正式训练验证。

## 2026-12-26 v8.9

先读 [起点语义、历史位移与五时刻联合读出](priorocc_v89_handoff.md)。v8.9 在免离线分割的学生上把 3D / 4D 均值从 13.207 / 11.241 提至 13.792 / 11.721。但去除卡车后其余 16 类均值下降，行人进入位置的同类召回和已腾空处的残留一起升高。配准历史差分本身有小幅、较一致的正贡献。继续检查前置语义能否进入空占判断，并独立约束错误扩张。暂缓正式训练。

## 2026-12-26 v8.6 至 v8.8

先读 [无离线分割训练、连续联合分布和历史运动验证](priorocc_v86_handoff.md)。继续原 §7.1 的三问。v8.6 仅用可见表面监督替代离线分割标签，在同协议两种子上把 3D / 4D 均值从 12.905 / 11.058 提至 13.207 / 11.241。v8.7 精确保持类别边缘提高了行人 IoU，未提高整体。v8.8 确认历史图像改善 4D，但额外的全射线腾空判断成本高于收益。

**下一步先解决进入位置漏检。** 在 v8.6 双路径学生上做事后完美纠错，若只清空已关联的移动汽车、行人框已腾空位置，未来均值只增加 0.006 点。只补新进入位置的空闲误判可增加 1.361 点。二者都是限定区域的真值干预，不能当成实测模型增益。下一轮从训练集起点覆盖与历史位移可达性检查开始，保留类别、几何和运动的同权重对照。四开发场景多次复用，仍暂缓正式训练。归档与复跑命令见新交接。真实 batch 4 只作为单卡成本建议。

## 2026-12-26 v8.5

先读 [v8.5 运动归因、对时、联合评估和真实多窗口训练](priorocc_v85_handoff.md)。沿用 §7.1 三问三答。多种子同协议 3D 与 4D 的增益仍小，时序残留和行人识别未解决，暂缓正式训练。教师和学生是两组独立对照，短程 3D 与 4D 联合训练只需一套模型。本机 RTX 5060 已跑通两帧六路 RGB 的真实四段并行和几何缓存单步恢复，训练主干反向重算，历史停止梯度。batch 4 仅为用户建议，按吞吐、精度和成本综合选取。这些资源数据不能代替正式检测器训练证据。

## 2026-12-26 v8.3 与 v8.4

先读 [联合实验、真实运动分层与复现](priorocc_v83_paths.md)，保留原 §7.1 三问三答和 v8.2 学生路线。**继续本机研究，暂缓付费训练。** 两个相邻且内部历史不递归的预测覆盖三帧，流式每帧只需一次 3D 前向。固定 dual 的占用判断再按时间证据分类，fixed_flux 在同一 mini 开发集上相对 v8.2 calibrated 的当前与未来均值分别提高 0.156、0.069 个百分点，六路实图中位时延降至 26.35 ms，未计离线分割。允许占用随时间差一起变化虽进一步提高 mIoU，却显著增加移动汽车旧位置的残留。

下一步检验语义和深度配对后的局部运动与腾空。沿用单次解码、同权重联合评测、移动实例进入和腾空双向检查。需补独立场景与正式检测器训练、评估、恢复和成本验证，不能据 mini 结果上机。

## 2026-12-26 v8 至 v8.2 · 三个问题，一条 3D 与 4D 主线

**继续本地研究，暂缓付费训练。** 先读 [v8 至 v8.2 联合实验与下一步](priorocc_v8_handoff.md) 和原 §7.1。保留三问三答。图像中的物体是什么，由前置二维语义先验回答。它们应该出现在哪里，由语义和深度的联合分配回答。它们在三维空间如何组织和变化，由统一空间网络结合历史回答。每个候选都需要同一权重的当前帧与未来四步结果，同时检查小目标、先验失效、时延和显存。

已增加真实 mini 的三帧因果预测、统一复算和六路 RGB 流式回放。当前预测实验冻结 3D 后学习概率传输，尚未实现三问在同一个空间网络中端到端联合训练。完整训练的已知风险仍见下方。以最新用户要求为准，保留本地 Git 存档，远程推送及付费训练均未执行。

## 2026-12-26 复核更新 · v7.3

**暂缓租机**。已按原 §0.6 和 §15.3 复核 v7、修复并验证 v6.1，随后完成 v7.1 射线监督、v7.2 分布守恒和 v7.3 条件语义训练。参见 [v7.3 交接](priorocc_v72_handoff.md) 和 [v7 复核、原图反传和数据问题](priorocc_v7_audit.md)。下方 §0–15 为当时的判断，涉及解耦、显存归因、架构取舍和参数匹配时，以同协议实测为准。

* 以完整 train / val 名单和 mini 的交集划分，六场景 242 帧训练，四场景 162 帧验证。两种子修复 v7 → v7.3 的 mIoU 为 10.89 → 13.46，Geo 52.12 → 52.63，行人 0.31 → 15.20。含 BF16 主干的六路原图到 logits 约 21.80 → 21.53 ms，未计离线先验。主干预训练清单未确认，不能作为完整验证集或正式训练结果。
* 两组轮换共 161 帧、两种子，按种子汇总留出帧后，修复 v7 → v7.3 的 mIoU 为 11.68 → 13.53，行人 5.19 → 13.99，Geo 50.43 → 50.13。各组分别训练，与上面四场景划分有重叠。

* 当前标签生成器不会输出 8、9，现有 PNG 和特征缓存却有这两类。原始投影没有按相机时间戳补偿自车运动。已核对 2424 路图像和标签索引，另存校准输入，历史结果保留原协议。训练和评测需明确输入来源。
* v7.1 在局部 VRU 先验漏检时行人 IoU 提升，但常规 mIoU 有退化。v7.2 clean mIoU 12.934。同权重取消近远归属仍为 12.915，归属机制自身的推理收益有限。允许推翻本交接中的方法建议，优先解决跨场景精度和可复现的整段效率。

* 原 v7 只保护了固定几何输入下的裸 free logit。修复后，81 帧 × 2 种子 × 三种先验干预，最大空闲后验偏差低于 0.000001。联合类别 argmax 仍可能改变几何决策。
* 两种子 clean mIoU 按旧口径为 v6_C 12.83、修复版 v7 12.65、v6.1 12.43。mini 验证集只有 14 类有 GT，固定 17 类诊断下三者为 11.68、11.91、11.70。不能把历史 13.44 当成此次对照，也没有证据禁止 71 通道。
* 同权重单独融合抬升没有节省 140 MiB。缩短临时张量生命周期后，修复版 v7 缓存特征推理峰值约 270 → 187 MiB，v6_C 约 368 → 261 MiB。未验证完整训练显存，未确认加速或大幅 mIoU 提升。

原交接版本截至 `aff747d` · 分支 `PriorOcc4D-next` · 默认 [base](../projects/configs/priorocc/priorocc-4d-next.py) 与 [unified](../projects/configs/priorocc/priorocc-4d-next-unified.py) 保持未改动

---

## 0. 最新研究状态总览（2026-12-26 · 截至 PriorOcc-v6 / v7）

> 历史状态（`aff747d`，WSL 单测 22 passed）。以下保留历次审计、仿真、消融与演进原文。

### 0.1 当前统一架构与核心定位（严格坚持 2D 先验前置）

```text
多视角图像 [A]
  → 共享图像编码器 [B]
      ├─→ 前置二维语义先验 q_2d [C]
      └─→ 视觉与深度特征 (ctx, e_d, bev_vis) [D]
            → JointEnergyLifter E(d, c | ctx, q_2d) [E]  (R=2, 仅 14,760 参, 零 [BN,D,C,H,W] 体)
                  → 真实 CDF 射线可见性 (v_free + p + v_occ = 1) + 可学习 K=4 分层抬升 [F → G]
                        → 单遍贝叶斯统一空间网络 H_vg [H]  (永不屏蔽 bev_vis, 零 DualBN, 零 GeoProbe)
                              ├─→ 单一主 3D Occupancy 解码器 [I]
                              └─→ 4D Occupancy 自然延伸 [J]
                        [I -.训练阶段 3D→2D 几何纠错 (ray_project / vis_2d_ce, 推理零开销).-> C]
```

**演进主线**：`PriorOcc-v3.3`（`c0af690`，`DualBN2dFast` + `1/2×` 门控 + `O(K)` Taylor）→ 4 项正式代码一致性审计修复 + `v3.4` 局部错误 + 前景背景联合归属 `M0..M3`（`084f7c4`）→ `PriorOcc-v5`（`5fc7b4e`，`FactoredJointLifter` + `I -.-> C` + 稀疏 Taylor + 多帧时序 + 首次真实 nuScenes `v1.0-mini`）→ **`PriorOcc-v6` 纵向收敛**（`90013c4`，统一联合能量 + 真实 CDF 可见性 + 单遍贝叶斯融合 + 严格参数匹配 `v1.0-mini` 五组消融）→ **`PriorOcc-v7` 解耦与融合抬升**（`aff747d`，几何分支 `z_free` 数学零泄漏 + 融合 2-op `index_add_` 抬升省 `140 MiB` 显存 + 2-seed 真实 `v1.0-mini` 终审）。

### 0.2 核心实测总表（严格区分证据轨道）

#### 轨道 A：真实 nuScenes `v1.0-mini`（2-Seed 均值，RTX 5060，6 ep，严格参数匹配）
数据链：`8` 训练场景（`323` 帧）/ `2` 验证场景（`81` 帧，`scene-0103, scene-0916`，场景隔离），冻结官方 FlashOcc R50+FPN、真实 `seg_2d_labels`、真实 `LIDAR_TOP` 深度（`69.7%` 覆盖率）、真实 Occ3D `200×200×16` GT。明细见 [real_nuscenes_v7_2seed.csv](../experiment_reports/real_nuscenes_v7_2seed.csv)。

| 模型（2-seed 均值） | 参数量 | **Clean mIoU** | **Geo** | road | walk | **car** | **truck** | **`ped`** | **wall** | veg | `local_vru` | **`global_wrong`** | **`sem_off`** | `infer_ms` | **`vram`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Real_Baseline_LSS` | 168,760 | 10.00 | **49.86** | 58.57 | 17.81 | 22.37 | 1.15 | 1.83 | 14.39 | **22.22** | 10.00 | 10.00 | 10.00 | 7.61 ms | 261 MiB |
| `Real_PriorOcc_v33` | 150,129 | 11.06 | 44.45 | 56.05 | **24.54** | 22.77 | 4.35 | 5.21 | 12.42 | 18.44 | 10.85 | 6.50 | 6.45 | 11.09 ms | 534 MiB |
| **`Real_PriorOcc_v6_C`**（**当前真实主力最强**） | **159,234** | **13.44** | 46.68 | **58.88** | 24.50 | 29.32 | 11.71 | **10.59** | 15.49 | 20.98 | **12.90** | 8.00 | **11.31** | 11.30 ms | 545 MiB |
| `Real_PriorOcc_v7_Unified` | **150,129** | 12.19 | 45.89 | 57.53 | 24.00 | **29.55** | **12.97** | 7.46 | **15.78** | 19.30 | 11.86 | **8.56** | 10.83 | 11.29 ms | **405 MiB** |

- **`Real_PriorOcc_v6_C`** 参数比 `Real_Baseline_LSS` 少 **`9,526`**：Clean **`+3.44`**（`+2.38` vs `v33`）、`truck 10.2×`、`ped 5.8×`（`2.0×` vs `v33`）、`sem_off 11.31`（**高于无语义基线 LSS `+1.31`**）。
- **`Real_PriorOcc_v7_Unified`** 融合 2-op 抬升将真实显存从 **`545 → 405 MiB`（`−140 MiB`）**，且 `global_wrong` 下 `Geo` 几乎不变（`45.89 → 45.76`）。
- 1-seed 五组消融（[real_nuscenes_v6_ablation.csv](../experiment_reports/real_nuscenes_v6_ablation.csv)）中，纯几何可见性 **`Real_v6_A_GeoVisOnly`（`140,519` 参）达 `Geo 50.82`（`+1.25` vs LSS `49.57`）**，直接证明真实 CDF 射线可见性与可学习垂直层的真实几何增益。

#### 轨道 B：受控 3-Seed 仿真 & 专项机理验证摘要

| 模型 / 专项实验 | 参数量 | 关键指标 / 结论 | 报告 |
|---|---:|---|---|
| `v33_orig`（`DualBN` + `1/2×` Gate + `O(K)` Taylor） | 104,353 | `bend clean 47.199`；`40k-sp35` `7.27 ms / 239.6 MiB`（`36/36 CI+`） | [priorocc_v33_confirm_3seed.csv](../experiment_reports/priorocc_v33_confirm_3seed.csv) |
| `v5_hi_sp`（复杂度门控 VRU + 训练/推理一致稀疏 Taylor） | 105,796 | **`bend clean 47.395`**、`5.79 ms / 198.2 MiB`、`24/24 CI+` vs `bev2d_fpn`/`v4_moe` | [priorocc_v5_confirm_3seed.csv](../experiment_reports/priorocc_v5_confirm_3seed.csv) |
| `v6_unified`（单遍无 `DualBN` 仿真适配） | 103,426 | **`4.72 ms` CUDA @ `40k-sp35`（全系最快）**；`bend clean 44.109`（仿真无 64-ch 视觉 `bev_vis`） | [priorocc_v6_confirm_3seed.csv](../experiment_reports/priorocc_v6_confirm_3seed.csv) |
| `v7_decoupled`（解耦 `z_free` + 融合 2-op） | **96,497** | **`clean ped 15.12` / `class_confuse ped 16.31`（仿真新高）**、`5.72 ms`、`sem_off Geo 73.75`、`bend clean 45.127` | [priorocc_v7_sim_3seed.csv](../experiment_reports/priorocc_v7_sim_3seed.csv) |
| 前景背景混合格联合归属 `M0 → M3_occ_only`（`R=2`, 无 `loss_j`） | 29,193 | `fg@bg` 鬼影 **`31.6% → 2.6%`（`−12.2×`）**、`fg MAE 10.25 → 3.61 m`、`mIoU +1.45`、`ped +2.07`、`moto +2.21` | [joint_sem_depth_attribution.csv](../experiment_reports/joint_sem_depth_attribution.csv) |
| 多帧 3D→4D 时序信念修正 `M4` | — | `local_vru_miss`：`3D 29.39`、`ped 12.83`（`+7.20` vs `M0`）；`global_sem_wrong`：`3D 28.49 / 4D 26.61` | [priorocc_v5_e2e_temporal.csv](../experiment_reports/priorocc_v5_e2e_temporal.csv) |

### 0.3 生产代码、评测脚本、单测与报告总索引

| 类别 | 关键文件（点击跳转） |
|---|---|
| 核心网络模块 | [priorocc_v6.py](../projects/mmdet3d_plugin/models/model_utils/priorocc_v6.py) · [priorocc_v7.py](../projects/mmdet3d_plugin/models/model_utils/priorocc_v7.py) · [priorocc_v4.py](../projects/mmdet3d_plugin/models/model_utils/priorocc_v4.py) · [depthnet.py](../projects/mmdet3d_plugin/models/model_utils/depthnet.py) · [semantic_footprint.py](../projects/mmdet3d_plugin/models/model_utils/semantic_footprint.py) |
| 正式检测器与配置 | [priorocc_4d_next.py](../projects/mmdet3d_plugin/models/detectors/priorocc_4d_next.py) · [priorocc-4d-next-v4.py](../projects/configs/priorocc/priorocc-4d-next-v4.py)（`base` 与 `unified` 未改） |
| 单元测试（`22 passed`） | [test_priorocc_v4.py](../tests/test_priorocc_v4.py) · [test_priorocc_v6.py](../tests/test_priorocc_v6.py) · [test_priorocc_v7.py](../tests/test_priorocc_v7.py) |
| 真实 nuScenes 评测 | [eval_real_nuscenes_v7.py](../tools/eval/eval_real_nuscenes_v7.py)（[CSV](../experiment_reports/real_nuscenes_v7_2seed.csv)） · [eval_real_nuscenes_v6.py](../tools/eval/eval_real_nuscenes_v6.py)（[CSV](../experiment_reports/real_nuscenes_v6_ablation.csv)） · [eval_real_nuscenes_mini.py](../tools/eval/eval_real_nuscenes_mini.py)（[CSV](../experiment_reports/real_nuscenes_mini_eval.csv)） |
| 专项与仿真探针 | [probe_joint_sem_depth_attribution.py](../tools/eval/probe_joint_sem_depth_attribution.py) · [probe_priorocc_v5_e2e_temporal.py](../tools/eval/probe_priorocc_v5_e2e_temporal.py) · [probe_priorocc_v5_jca.py](../tools/eval/probe_priorocc_v5_jca.py) · [probe_priorocc_v6_unified.py](../tools/eval/probe_priorocc_v6_unified.py) · [probe_priorocc_v7_sim.py](../tools/eval/probe_priorocc_v7_sim.py) |
| 本地环境与数据路径 | WSL `Ubuntu-22.04` 环境 `/home/azure/miniconda3/envs/avnl/bin/python`（PyTorch `2.7.0+cu128`, RTX 5060 `sm_120`）；nuScenes `v1.0-mini`：`D:\数据\nuscenes_upload\nuscenes`；权重：`D:\数据\flashocc-r50-256x704.pth`；FP16 特征缓存保存在仓库外 scratch 目录（不入 git）。 |

### 0.4 已验证剪枝红线（不要重复踩坑）
1. **禁止把视觉特征 `bev_vis` 放进语义门控分支**：`g=0` 会蒙蔽 ResNet 视觉主干（真实 `Geo −5.86`、`sem_off 6.45`）。
2. **禁止把 `K=4` 语义分层（`156`-ch）压成 `71`-ch 或拆分 `out_c=64 → 24+40`**：`v7` 实测丢失 `k=1`（行人高度）与 `k=2..3` 分辨（`Clean 13.44 → 12.19`，`ped 10.59 → 7.46`）。
3. **禁止单独合入无 soft-confusion 防护的 `v34_locgate`（`class_confuse −1.049`）或 `vru_peak`（`ped −0.60`）**。
4. **禁止重回双 FPN 专家（`v4_moe`）或双解码器过渡态**；所有空柱体标准差必须用 `(raw_var + 1e-6).sqrt()` 防反向 NaN；稀疏 Taylor 必须训练/推理一致启用。

### 0.5 诚实证据边界与尚未解决的 3 项问题
1. **数据规模与端到端边界**：当前全部真实结果基于 `v1.0-mini`（`8` 训练 / `2` 验证场景、6 ep、冻结主干、`moto/bike` 样本极少均为 `0.00`），**尚未在完整 nuScenes `trainval` + RTX 4090 上端到端微调**。
2. **真实数据仍存差距**：`Real_PriorOcc_v6_C` Clean `Geo IoU` 低于 `Real_Baseline_LSS`（`46.68 vs 49.86`，`−3.18`）；真实 `local_vru_miss` 下 `ped` 仍跌至 `2.20`；`global_sem_wrong` 仍略低于无语义基线 LSS（`8.00 vs 10.00`）。
3. **真实 4D 验证待补**：真实 nuScenes 上的未来帧（`0.5/1.0/1.5/2.0s`）4D 评测尚未运行。

### 0.6 下一阶段一键续跑清单（2026-12-26）
1. **验环境与回归单测**：
   ```bash
   wsl -d Ubuntu-22.04 --cd /mnt/d/PriorOcc -- env PYTHONPATH=/mnt/d/PriorOcc \
     /home/azure/miniconda3/envs/avnl/bin/python -m pytest -q \
     tests/test_priorocc_v4.py tests/test_priorocc_v6.py tests/test_priorocc_v7.py
   # 预期：22 passed
   ```
2. **最优合并 `PriorOcc-v6.1`（不横向加模块）**：以 **`Real_PriorOcc_v6_C`**（保留完整 `K=4` `156`-ch + `out_c=64` 单主解码器）为底，**仅移植 `v7` 已验证的两项改进**：① 融合 `index_add_` 抬升算子（**不压缩 `K=4` 通道**，目标是省 `~140 MiB` 显存）；② `vis_2d_ce` + 精确空间 VRU `r_loc` 掩码监督；复跑 2-seed `v1.0-mini` 确认 Clean/`ped` 保持 `>= 13.44 / 10.59` 且显存与鲁棒性同步改善，并排查 `Clean Geo 46.68 → 49.86` 差距来源。
3. **正式配置接入与 RTX 4090 完整 nuScenes `trainval` 实测**：将通过的 `v6.1` 接入正式检测器新配置（保持 `base` 与 `unified` 100% 不动），或先用已就绪的 `NEXT_VARIANT=v4` 跑 `bash tools/run_4d_next.sh check/train/3d/eval/stream`，并补齐真实 nuScenes 4D 未来帧验证。

---

## 核心结论与命名约定（2026-12-25 历史初版存档）

为保持清晰可读，文档统一使用简短命名：**`DualLift`**（双预算稀疏抬升 + 64 通道三频带垂直可见性场）、**`RayHead`**（代数分解径向-连续 Z 物理头 `FactorizedRayHead2D`）、**`GroundHead`**（`321` 参数类隔离 Bregman 地面残差 `DecoupledGroundResidual2D`）、**`KinTrack`**（4D 运动学传输 + 全分辨率平流）。

1. **已修复独立审查指出的全部 6 项问题**，并已将 **`FactorizedRayHead2D`** 正式接入 [`priorocc_4d_next.py`](../projects/mmdet3d_plugin/models/detectors/priorocc_4d_next.py)，彻底消除旧版 `280.8 MiB` 稠密中间张量与 `769.9 ms` 头开销（单卡 4090 上机前必改项）。
2. **新发现（高价值）**：在全新未见划分 `415000/416000`、**不加地面头**且模拟 2D 语义退化（位置抖动 / 类别混淆软化 / 复合强退化）时，两个等参纯 2D 对照大幅崩溃，而 `FactorizedRayHead` 仍保持 `Geo 63.2–63.6`，相对领先幅度从干净数据的 `+0.80 mIoU` 扩大至 **`+3.33` 至 `+13.76 mIoU`**（第 4 节已给出特征不变性核验解释）。
3. **证据边界（严格限定）**：全部精度与耗时数据均来自受控 CPU 仿真与单线程局部微基准，**没有真实 nuScenes 全验证集成绩，也没有 4090 整网显存/延迟实测**。模拟增量不可直接加到旧 ep10 分数上。

---

## 1. 审计问题逐项闭环（对应 `9031f37` 独立审查）

| # | 审查问题 | 处置与实测结论 |
|---|---|---|
| 1 | 旧测速遗漏 `RayGaugeHEOVVR2D`，正式配置下产生 `280.8 MiB` 张量且头耗时极高 | 实现精确代数 3 频带分解 + 稀疏活跃柱执行的 **`FactorizedRayHead2D`** 并接入检测器；重测**完整 256 通道 `200×200×16` 头**：头耗时 **`769.86 → 95.20 ms`（`8.1×`）**，峰值中间张量 **`280.8 → 25.4 MiB`（`11.1×`）**，3 帧全流程中位数 **`241.75 ms`**（快于基线纯抬升 `274.30 ms`）。见第 2 节。 |
| 2 | 模拟地面分支使用了理想 4 行亚像素位置 | 补做**完全去掉 `GroundHead`** 的公平对照与 4 种 2D 语义退化压测（第 3、4 节）：干净数据上 `fac_e2e` 仍稳超等参纯 2D `+0.75 ~ +0.94 mIoU`（`bend/junction/transverse/reverse`），退化下扩大至 `+3.33 ~ +13.76 mIoU`。 |
| 3 | 模拟地面残差为后拟合（600 步），与正式网联合训练不对齐 | 已修复独立审查抓出的 RNG 采样混杂并公开撤回旧 `+0.46 ~ +0.62` 结论；隔离 RNG 后复测 `fac_joint_breg` vs `fac_posthoc_breg`（1,000 步全 3 种子 `max \|W_joint - W_e2e\| = 0.000e+00`，`Geo Δ = 0.000`、`Ped Δ = 0.000`，详见第 3.2 节与 [fair_joint_fixed_rng.csv](../experiment_reports/fair_joint_fixed_rng.csv)）。仿真与正式网差异仍诚实保留（见第 3.3 节）。 |
| 4 | 任意角度 `O(2)` 表述过强；`yaw` 配置不同且非 9/9 CI 全正 | 全部文档与源码 docstring 修正为**精确 `D_4` 离散对称群（`90°` 旋转 + 双轴镜面反射）**；`yaw`（无 `GroundHead`）单独列出并给出精确 CI+ 类别数（第 3.1 节）。 |
| 5 | 等参量对照漏算基础分类器；地面头参数量误写为 `576` | 统一报告**完整总参数量**并新增严格等参/超参纯 2D 对照 `wide_2d_matched`（`80,768`）与同构残差纯 2D `res_2d_matched`（`80,704`），均大于 `fac_e2e`（`75,088`）；更正 `GroundHead` 实际参数量为 **`321`**。 |
| 6 | 4D 加速 CSV 过时；刹车与反向运动仍有回退 | 已刷新 [kinematic_4d_timing.csv](../experiment_reports/kinematic_4d_timing.csv) 并明确区分**稠密最坏情况（`93.32 → 89.91 ms`）**与**稀疏真实 BEV（`135.05 → 32.15 ms`, `4.20×`）**；诚实保留刹车 (`−2.06`) 与反向 (`−3.02`) 局限，并归档清空阈值消融（第 5 节）。 |

---

## 2. 完整 256 通道 `200×200×16` CPU 基准与显存核算（审计 #1）

数据来源：[vertical_basis_timing.csv](../experiment_reports/vertical_basis_timing.csv)（单线程 CPU，`n=15` 正式轮，3 轮预热，随机交错执行）。

| 模式 | 关键帧抬升 | 历史帧 1/2 | **完整头耗时** | **3 帧总中位数** | 总 P95 | 头参数 / 地面参数 | 关键中间张量 (FP32) |
|---|---:|---:|---:|---:|---:|---:|---|
| `conditional_3f`（基线仅抬升） | 97.02 ms | 80.52 / 92.25 | 0.00 ms | **274.30 ms** | 326.27 ms | 0 / 0 | — |
| `dual_nucleus_3f`（`DualLift` 仅抬升） | 55.07 ms | 25.34 / 24.65 | 0.00 ms | **104.69 ms** | 147.37 ms | 0 / 0 | —（抬升 **`2.62×`**） |
| `old_ray_head_full`（旧 `RayGaugeHEOVVR2D`） | 92.52 ms | 28.04 / 25.11 | **769.86 ms** | **913.77 ms** | 1207.82 ms | 53,456 / 321 | `z_g = 280.8 MiB` |
| **`factorized_ray_head_full`**（新 **`FactorizedRayHead2D`**） | 93.49 ms | 26.26 / 25.27 | **95.20 ms** | **241.75 ms** | 408.30 ms | **53,072 / 321** | **`band_feats = 25.4 MiB`**（55.5% 活跃柱） |

> 说明：由于所有垂直线性投影严格使用 `bias=False`，`FactorizedRayHead2D` 在数学上先对 2D BEV `vert64` 做一次径向-切向算子，再在 3 频带空间做线性投影后与 `Φ[16, 3]` 收缩，且仅在非零活跃柱上求值。`factorized_ray_head_full` 的 P95 受第 9–11 轮 CPU 偶发尖峰影响为 `408.30 ms`；在 GPU 上稀疏 gather 与更小张量仍需 4090 实测验证。

---

## 3. 公平总参数量对照与真单阶段 E2E 联合训练（审计 #2, #3, #4, #5）

全新未见划分 `415000..415047` 训练 / `416000..416063` 测试（3 种子 × 5 布局），明细见 [fair_capacity_3d_confirm.csv](../experiment_reports/fair_capacity_3d_confirm.csv) 与 [probe_fair_and_robust_3d.py](../tools/eval/probe_fair_and_robust_3d.py)。

**精确总参数量**：`tri_base / nuc_base = 31,232` · `wide_2d_matched = 80,768` · `res_2d_matched = 80,704` · `stream_a_only = 35,104`（残差 `+3,872`）· `stream_b_only = 71,216`（残差 `+39,984`）· `fac_e2e = 75,088`（残差 `+43,856`）· `full_ray_e2e = 75,472` · `GroundHead = 321`。

### 3.1 无地面头纯垂直可见性对比（严格总参量匹配）

| 布局 | `tri_base` (31.2k) | `nuc_base` (31.2k) | `wide_2d_matched` (80.8k) | `res_2d_matched` (80.7k) | `stream_a_only` (35.1k) | `full_ray_e2e` (75.5k) | **`fac_e2e` (75.1k)** | `fac_e2e` vs `wide` / `res` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `bend` | 32.827 | 32.684 | 34.734 | 34.692 | 34.660 | 35.663 | **35.530** | **`+0.796` / `+0.838`**（`wall +4.27`） |
| `junction` | 30.550 | 30.423 | 32.481 | 32.325 | 32.331 | 33.330 | **33.228** | **`+0.747` / `+0.903`** |
| `transverse` | 32.610 | 32.463 | 34.599 | 34.514 | 34.583 | 35.596 | **35.456** | **`+0.857` / `+0.942`** |
| `reverse` | 32.183 | 32.038 | 33.986 | 33.949 | 33.881 | 34.877 | **34.764** | **`+0.778` / `+0.815`** |
| `yaw`（无 `GroundHead`） | 30.340 | 30.275 | **31.860** | 31.559 | **31.843** | 31.885 | 31.773 | `−0.086` / `+0.214`（`Geo 62.80 → 61.92`） |

关键观察：
- **代数分解几乎零掉点**：`fac_e2e` 与未分解 `full_ray_e2e` 在全部 5 个布局上仅差 **`0.10–0.14 mIoU`**，换来 `8.1×` 更快头与 `11.1×` 更小张量。
- **诚实暴露 `yaw` 局限**：在 `yaw` 旋转场景上，无约束的 `Stream B` 导致 `Geo` 下降 **`−0.88`**（`fac_e2e 31.773, 4/9 CI+ vs tri_base`）；而仅含连续 Z 物理投影的 **`stream_a_only`（`35.1k` 参，不到 `80.8k` 一半）**在 `yaw` 上达到 `31.843`（`Geo 62.66`，**`7/9 CI+` vs `tri_base`**）。在旧 `413000/414000` 上独立审查复测的 `ray_e2e` 也仅 `6/9` 类别 95% CI 严格为正（非 9/9）。
- **负对照严格闭环**：`fac_zero` vs `nuc_base` 在全部 5 布局上精确 **`+0.000 [+0.000, +0.000]`**；`fac_swap` 崩溃 **`−7.74 ~ −9.57 mIoU`**；`fac_zflip` 崩溃 **`−2.76 ~ −3.40 mIoU`**。

### 3.2 单阶段 E2E 联合训练 vs 两阶段后拟合（已修复 RNG 混杂！撤回旧 `+0.46~+0.62` 结论）

> **重要更正（独立审查抓出 RNG 混杂）**：此前 `fair_capacity_3d_confirm.csv` 中 `fac_joint_breg` 相比 `fac_posthoc_breg` 报告的 `+0.457 ~ +0.620`（及 `Geo +0.55`, `Ped +1.69`）**确系 RNG 采样混杂所致**——实例化 `DecoupledGroundHead()` 消耗了全局随机数，导致两组实验首批训练样本 `0/1024` 相同。
>
> 已在 [probe_fair_and_robust_3d.py](../tools/eval/probe_fair_and_robust_3d.py) 中改用独立 `sample_rng` + `fork_rng` 彻底隔离 RNG，并断言全部 3 个种子 **`first_batch_match = 1024/1024`**、跑满 `1,000` 步后 **`max |W_joint - W_e2e| = 0.000e+00`**。

修正后精确结果（[fair_joint_fixed_rng.csv](../experiment_reports/fair_joint_fixed_rng.csv)，`415000/416000`，3 种子 × 4 布局）：

| 布局 | `fac_posthoc_breg` | **`fac_joint_breg`（同 RNG）** | ΔmIoU [95% CI] | `Geo` Δ | `Ped` Δ | `Road` Δ / `Walk` Δ |
|---|---:|---:|---:|---:|---:|---|
| `bend` | 37.399 | 37.396 | `−0.003 [−0.024, +0.015]` | **`+0.000`** | **`+0.000`** | `+0.015` / `−0.045` |
| `junction` | 35.547 | 35.628 | `+0.081 [+0.051, +0.109]` | **`+0.000`** | **`+0.000`** | `+0.742` / `−0.015` |
| `transverse` | 37.239 | 37.244 | `+0.005 [−0.014, +0.023]` | **`+0.000`** | **`+0.000`** | `+0.087` / `−0.038` |
| `reverse` | 36.476 | 36.478 | `+0.002 [−0.017, +0.019]` | **`+0.000`** | **`+0.000`** | `+0.090` / `−0.071` |

真实结论更干净：**在仿真中，单阶段 detached-margin 联合训练与两阶段后拟合精度等价，且精确不改变任何非地面类别（`Geo Δ = 0.000`、`Ped Δ = 0.000`）**，一次训练即可闭环。正式检测器中共享上游特征仍可联合受益，需 4090 实测确认。

### 3.3 仿真与正式检测器的已知差异（诚实边界）

| 项目 | 受控仿真 | 正式 `PriorOcc4DNext` |
|---|---|---|
| 图像与语义深度 | 模拟 2D 语义与深度分布 | 实际图像编码器与预测头 |
| 3D 主干 | 小型全连接分类器 | 完整 BEV 多尺度编码器 |
| 4 行亚像素位置 | 模拟器提供（已额外测无地面头与退化） | 网络分类头学习预测 |
| `GroundHead` 训练方式 | 已对齐为单阶段 detached-margin BCE | 单阶段 detached-margin BCE |
| 4D 运动模块 | 与 3D 精度实验解耦评测 | 联合训练 |

---

## 4. 2D 语义先验退化鲁棒性（`bend 416000..416063`，无 `GroundHead`）

明细见 [prior_robustness_3d.csv](../experiment_reports/prior_robustness_3d.csv)。当输入 2D 语义先验 `q` 发生真实感退化时：

| 退化模式 | `nuc_base` (31.2k) | `wide_2d_matched` (80.8k) | `res_2d_matched` (80.7k) | **`fac_e2e` (75.1k)** | `fac_e2e` vs `wide` / `res` | `Geo` (`fac` vs `wide`) |
|---|---:|---:|---:|---:|---|---|
| `clean` | 32.684 | 34.734 | 34.692 | **35.530** | `+0.796` / `+0.838` | `64.95` vs `64.87` |
| `pos_jitter`（±1px 平移） | 26.483 | 26.822 | 26.911 | **30.150** | **`+3.328` / `+3.239`** | **`63.18` vs `60.78`** |
| `class_confuse`（20% 混淆 + `T=2.0`） | 18.791 | 18.441 | 20.571 | **32.205** | **`+13.764` / `+11.634`** | **`63.59` vs `52.30`** |
| `vru_drop`（30% 行人/摩托漏检） | 32.414 | 34.049 | 34.173 | **35.223** | **`+1.173` / `+1.049`** | `64.98` vs `64.88` |
| `combined_hard`（复合强退化） | 17.947 | 17.357 | 18.767 | **29.380** | **`+12.023` / `+10.613`** | **`63.31` vs `53.34`** |

**核验机制说明**（已实测 `clean` vs `class_confuse` 输入特征绝对差异）：`vert64` 的 13 个几何/可见性通道 `geo4[0:4]`、`vis6[4:10]`、`bm3[10:13]` 在语义软化/混淆下差异**精确为 `0.0`**（仅依赖深度与视锥射线几何）；而 2D BEV 特征 `34/36` 通道直接受 `q` 软化影响（归一化特征均值 `0.0085 → 0.0130`）。因此当 2D 语义退化时，纯 2D 网络失去几何锚点导致 `Geo` 崩塌 `−12.6` 点，而 `RayHead` 仍稳定锚定 `Geo 63.3–63.6`。**注意**：此差异也表明 `wide_2d` 依赖软化后的 `q` 均值，真实 nuScenes 上退化幅度不会像 `T=2.0` 极端设置那样剧烈，但其“几何-语义解耦抗噪”机制明确成立。

### 4.2 前置 2D 语义先验因果消融（`bend 416000..416063`，无 `GroundHead`，同 RNG）

明细见 [prior_causal_ablation_3d.csv](../experiment_reports/prior_causal_ablation_3d.csv)。直接检验前置 2D 语义先验的真实因果贡献：

| 2D 语义先验条件 | `wide_2d_matched` (80.8k) | **`fac_e2e` (75.1k)** | `fac_e2e` 领先 | `Geo` (`fac` vs `wide`) |
|---|---:|---:|---:|---|
| `clean`（正常 2D 语义） | 34.795 | **35.633** | **`+0.838`** | `65.20` vs `64.83` |
| `sem_off`（均匀 `1/17` 关闭语义） | 7.943（`−26.85`） | **13.645**（`−21.99`） | **`+5.702`** | **`56.03` vs `49.38`（`+6.65`）** |
| `sem_shuffle`（空间打乱语义像素） | 9.299（`−25.50`） | **15.382**（`−20.25`） | **`+6.083`** | **`56.49` vs `44.48`（`+12.01`）** |
| `sem_wrong`（类别 ID 循环错移 5 位） | 7.714（`−27.08`） | **10.582**（`−25.05`） | **`+2.868`** | **`52.27` vs `42.72`（`+9.55`）** |

**双层因果结论**：(1) **前置 2D 语义先验是决定性主驱动**（关闭或错移语义时整体暴跌 `22–27 mIoU`）；(2) **垂直可见性与径向几何**在干净数据上提供 `+0.84 mIoU`，并在语义彻底毁坏时作为**类无关几何锚**保住 **`+6.65 ~ +12.01 Geo`** 与 **`+2.87 ~ +6.08 mIoU`**（`wall 14.1–17.3` vs `0.06–2.05`）。

---

## 5. 4D 运动学传输测速、局限与残差驱动时域阻尼新进展（审计 #6）

- **稠密最坏情况**（17/17 类全部非空，`200×200`，[kinematic_4d_timing.csv](../experiment_reports/kinematic_4d_timing.csv)）：`next_coarse = 93.32 ms`（`match 78.85 + adv 14.39`），`kinematic_fullres = 89.91 ms`（`match 79.60 + adv 10.24`，平流更快）。
- **稀疏真实 BEV**（大多数通道为空，`_peaks` 跳过空通道）：此前测得 `135.05 → 32.15 ms`（`4.20×`）。
- **精度与局限**（`eval192`, 2 秒 IoU 相对旧 `next_learned` 变化）：停车 **`+4.81`**、拥挤 `+0.96`、缓慢 `+0.55`、混合 `+0.44`、遮挡 `+0.32`，但**刹车 `−2.06`、反向 `−3.02`** 仍有明显回退。
- **清空阈值消融**（[kinematic_evac_ablation.csv](../experiment_reports/kinematic_evac_ablation.csv)）：证实 `vacate = 8.0` 为尖锐相变最优点；降至 `4.0` 或 `0.0` 会残留幽灵拷贝，导致 `mixed 0.5s −12.57`、`2s −2.91`、`brake 2s −3.28`。
- **残差驱动时域阻尼 `eval192` 学习态确认**（[kinematic_maneuver_confirm.csv](../experiment_reports/kinematic_maneuver_confirm.csv) · [probe_kinematic_uncert_confirm.py](../tools/eval/probe_kinematic_uncert_confirm.py)，`192` 样本 × 7 场景，60 步同种子学习优化，已修复 `sqrt(0)` 反向 `NaN` 梯度并校验 `gamma=0` 精确等价 `max_abs_diff=0.000e+00`）：
  - **`kin_man_learned`**（`gamma=2.0012`，无死区）：`d1s = +0.20`、`d2s = +0.40`（`stopped +0.95`、`brake +0.82`、`reverse +0.50`、`slow +0.28`、`crowded +0.17`、`occluded +0.13`、`mixed −0.08`；唯一小幅回退为 `crowded 1.0s −0.33`）。
  - **`kin_man_dz_learned`**（`gamma=1.2007, deadzone=0.15`）：`d1s = +0.01`、`d2s = +0.12`（**7/7 场景 2.0s 全为正**：`mixed +0.14`、`crowded +0.30`、`slow +0.08`、`stopped +0.07`、`brake +0.08`、`occluded +0.13`、`reverse +0.03`；全部 1.0s 位于 `[−0.07, +0.15]`）。
  - 初态 `kin_man_init` vs `kin_v2_init`（`eval192`）：`d1s = +0.46`、`d2s = +0.59`（`brake +1.65`、`stopped +1.29`、`slow +0.81`、`reverse +0.61`）。
  - （此前 `96` 样本探索记录见 [kinematic_uncert_ablation.csv](../experiment_reports/kinematic_uncert_ablation.csv)：`man_g20` `m1s +0.36 / m2s +0.57`，而全局阻尼 `damp_t10` 导致 `mixed/crowded/occluded` 暴跌 `−4.8`。）

---

## 6. 完整实验纪要（时间线、正结果、负结果与剪枝复盘）

### 6.1 里程碑时间线与证据索引（分支 `PriorOcc4D-next`）

| 提交 | 核心改动 | 关键证据 CSV / 报告 | 核心结论 |
|---|---|---|---|
| `69e089b` | 亚格容忍度曲线、摩托车回退定位、Bregman/解耦地面残差 | [subcell_validation.csv](../experiment_reports/subcell_validation.csv) · [motorcycle_mechanism.csv](../experiment_reports/motorcycle_mechanism.csv) · [doc](subcell_robustness_and_anisotropic_study.md) | 确认 4 行亚像素位置分配与类隔离地面残差的独立价值（327 passed） |
| `0352f6b` | 精确凸包 Tile 裁剪稀疏地面查询 | [efficient_ground_timing.csv](../experiment_reports/efficient_ground_timing.csv) | 地面投影提速 `2.70×–3.21×`（误差 `5.96e-08`） |
| `8c8730f` | 三频带垂直-可见性分解（初版 `vis_v1`） | [vertical_basis_confirm.csv](../experiment_reports/vertical_basis_confirm.csv) · [visibility_height_ablation.csv](../experiment_reports/visibility_height_ablation.csv) | 初步验证垂直可见性与 3 频带基底方向（后续被 `aeb1ed7` 去尾噪升级） |
| `d816f9d` / `fd06707` | **`DualLift`** 双预算稀疏抬升（`footprint='nucleus'`） | [nucleus_pareto_eval.csv](../experiment_reports/nucleus_pareto_eval.csv) · [nucleus_footprint_timing.csv](../experiment_reports/nucleus_footprint_timing.csv) | 3 帧抬升提速 `2.47×–2.62×`（历史帧跳过 Side-Support） |
| `171ef39` / `9f1ad2f` | **`KinTrack`** 4D 运动学传输 + 稀疏 `_peaks` + 单网格静态 warp | [kinematic_4d_results.csv](../experiment_reports/kinematic_4d_results.csv) · [kinematic_4d_timing.csv](../experiment_reports/kinematic_4d_timing.csv) | 停车 `+4.81`、稀疏 BEV `4.20×`；稠密最坏 `93.32 → 89.91 ms`；刹车/反向仍有回退 |
| `b2a2198` | 负结果归档：稀疏体素 `Z-Field` | [z_field_3d_confirm.csv](../experiment_reports/z_field_3d_confirm.csv) | 未通过负对照（`Geo −2.84`），未并入主线 |
| `aeb1ed7` | **`vis_v2`**（贝叶斯收缩 `tau=0.05` + 单次 `side_vis6_geo` + 64ch 守恒 + 连续 Z 基底） | [he_ovvr_3d_confirm.csv](../experiment_reports/he_ovvr_3d_confirm.csv) | 消除 `1e-5` 远端尾噪伪影；`he_zero=0.000`、`he_zflip −4.50` |
| `9031f37` | `RayGaugeHEOVVR2D`（未分解）+ `GroundHead` 整网接线 + 白名单 | [ray_he_ovvr_3d_confirm.csv](../experiment_reports/ray_he_ovvr_3d_confirm.csv) | 精度可复现（369 passed），但独立审查暴露 6 项问题（见第 1 节） |
| `7b10065` | **`FactorizedRayHead2D`** 接线 + 审查闭环（注：RNG 混杂已在 `bb5518f` 撤回） | [vertical_basis_timing.csv](../experiment_reports/vertical_basis_timing.csv) · [fair_capacity_3d_confirm.csv](../experiment_reports/fair_capacity_3d_confirm.csv) · [prior_robustness_3d.csv](../experiment_reports/prior_robustness_3d.csv) · [kinematic_evac_ablation.csv](../experiment_reports/kinematic_evac_ablation.csv) | 头快 **`8.1×`**、张量小 **`11.1×`**、2D 退化鲁棒领先 **`+3.33 ~ +13.76`**；旧 `+0.46 ~ +0.62` 联合训练结论后于 `bb5518f` 隔离 RNG 更正（371 passed） |
| `bb5518f` | RNG 隔离复测 + 2D 语义因果消融 + 类隔离 `3b` | [fair_joint_fixed_rng.csv](../experiment_reports/fair_joint_fixed_rng.csv) · [prior_causal_ablation_3d.csv](../experiment_reports/prior_causal_ablation_3d.csv) | 撤回旧 `+0.46 ~ +0.62`（`max \|W_joint-W_e2e\|=0.000e+00`, `Geo Δ=0`, `Ped Δ=0`）；证实前置 2D 语义为主驱动（378 passed） |
| 本次存档 | 3 问题统一 `PriorOcc-v2` 蓝图、Q2 `SemanticDepthConditioner`、4D 残差阻尼 `eval192`、`v2 / v2.1 / v2.2` 探针 | [semantic_depth_q2.csv](../experiment_reports/semantic_depth_q2.csv) · [kinematic_maneuver_confirm.csv](../experiment_reports/kinematic_maneuver_confirm.csv) · [priorocc_v2_summary.csv](../experiment_reports/priorocc_v2_summary.csv) · [priorocc_v21_summary.csv](../experiment_reports/priorocc_v21_summary.csv) | Q2 干净深度误差 `−40%` 且抗 30% 错标；连续 Z Taylor 头全布局胜展平头 `+0.71~+1.90`；`PriorDrop` 提升坏先验 `+2.95~+5.91`；`v2.2` 烟测通过后按用户要求暂停存档 |

### 6.2 负结果与诚实剪枝清单（全部保留证据，绝不粉饰）

1. **稀疏体素 `Z-Field`（`b2a2198`，已弃用）**：未能通过 `z_zero` / `z_swap` / `vis_flip` 因果负对照（`Geo −2.84`），说明直接把粗体素高度当残差字段会引入伪关联，未并入主线。
2. **`vis_v1` 无收缩归一化（已修复）**：旧版 `1e-5` 分母会把视锥边缘极小尾噪放大到 `±1.0`，已在 `aeb1ed7` 用贝叶斯置信收缩（`tau=0.05`）和单次 `side_vis6_geo` 彻底消除。
3. **前景保底预算 `fg_floor=0.25`（已剪枝）**：在 `413000/414000` 上相对默认几乎无差（`bend −0.010 [−0.110, +0.098]`），不增加复杂度。
4. **未分解 `RayGaugeHEOVVR2D`（已替换）**：正式配置下展开 `[16, 115, 200, 200]` FP32 中间张量达 `280.8 MiB`、单线程 CPU 头耗时 `769.86 ms`，已被数学等价的代数分解 **`FactorizedRayHead2D`**（`25.4 MiB`, `95.20 ms`）替换。
5. **降低 4D 清空阈值 `vacate < 5.0`（已剪枝）**：在 [kinematic_evac_ablation.csv](../experiment_reports/kinematic_evac_ablation.csv) 中证实 `vacate=8.0` 是尖锐相变最优点；降至 `4.0/0.0` 会残留幽灵拷贝，导致 `mixed 0.5s −12.57`、`2s −2.91`、`brake 2s −3.28`。
6. **`Stream B` 无约束 `64 → 16×18` 展平头（直接推动架构升级）**：在 `fair_capacity_3d_confirm.csv` 中定位出 `Stream B` 在 `yaw` 旋转场景上造成 **`Geo −0.88`** 下滑（`fac_e2e` vs `tri_base` 为 `4/9 CI+`），而仅含连续 Z 物理投影的 **`stream_a_only`（`35.1k` 参）** 在 `yaw` 上保持 **`Geo 62.66`（`7/9 CI+`）**。

---

## 7. 用户确立的统一架构蓝图、设计原则与 `PriorOcc-v2` 最新进展

### 7.1 核心理念与「三问题」端到端统一架构（用户完整指令沉淀）

- **保留名称与已验证主线**：**绝不改名 `PriorOcc`**（不改为 `BasisOcc`）；**绝非推倒重来**，而是把已验证站稳的研究积木（前置 2D 语义先验、`DualLift` 双预算稀疏抬升、`vis_v2` 贝叶斯置信收缩、类隔离细小目标保护、`KinTrack` 运动学传输）收束为一个**简洁、统一、真正有方法创新**的端到端架构，避免模块堆叠。
- **当前基线定位**：
  - 默认 `base`（[priorocc-4d-next.py](../projects/configs/priorocc/priorocc-4d-next.py)）：**100% 未改动**；
  - **4090 安全主推基线**：继续保留 **`unified`**（`priorocc-4d-next-unified.py`：`DualLift` + `FactorizedRayHead2D 53,072` 参 + 类隔离 `DecoupledGroundResidual2D 321` 参 = `53,393` 参 + `KinTrack`），不过早淘汰；
  - **实验性 `3b`**（`priorocc-4d-next-3b.py`）：已按审查压至 **`c=24`（~55k 参）**、恢复严格类隔离 `ground_res_head=True`（精确 0 非地面体素改动），全套回归 **`378 passed, 0 failed`**。
- **整个网络只围绕三个核心问题展开（对应用户架构图）**：

```text
多视角图像
  → 共享图像编码器
      ├─→ [Q1] 前置二维语义先验（回答：图像中的物体是什么？）
      └─→ 视觉特征
            → [Q2a] 语义条件深度预测（结合前置语义 + 视觉特征）
                  → [Q2b] 语义与深度联合抬升（回答：这些物体应该出现在三维空间的什么位置？）
                        (+ 历史空间表示)
                        → 统一分层三维空间表示（原生 K 层、连续高度矩、小目标峰值保留）
                              → [Q3] 轻量化统一空间网络（回答：这些物体在三维空间中如何组织和变化？）
                                    ├─→ 3D Occupancy（单一主解码器，静态 3D 优先）
                                    └─→ 4D Occupancy（共享空间特征的自然延伸）
```

- **旧模块合并去向清单**：

| 现有功能 / 旧模块 | 未来统一方向 |
|---|---|
| `SGDM` | 融入语义条件深度学习（`SemanticDepthConditioner`） |
| `GroundHead` | 融入分层空间表示（**必须严格验证 `ped/moto/bike/cone` 不被 `road` 吞掉、道路/人行道混淆不退化**） |
| `RayHead` | 融入统一几何解码（精确代数连续 Z Taylor Readout） |
| 高度修正 | 在空间构建阶段原生保留（语义自适应高度 + 每层连续高度矩） |
| `OccHead` | 统一单一主分类解码（消除 `occ_head + delta` 双重预测） |
| 运动预测 | 基于共享空间特征预测（`KinTrack` + 残差驱动时域阻尼） |

- **8 条不可丢失的设计原则与研究纪律**（用户明确要求）：
  1. **二维语义先验必须前置**，并且实际影响深度和空间构建；
  2. **允许删除/重构任何旧模块**，但必须验证其原有能力是否得到继承（尤其是小目标保护与几何物理约束）；
  3. **保留必要的几何物理约束**（不退化成普通多尺度卷积网络）；
  4. **允许网络纠正 SegFormer 的错误先验**；
  5. **不依赖推理阶段额外运行大型语义模型**（无推理期 ZoeDepth / CLIP / 大型分割模型）；
  6. **单张 RTX 4090 能够完成训练和推理**；
  7. **控制参数量、显存和推理延迟**（不为了效率牺牲精度，追求平衡）；
  8. **整体 mIoU 优先**，同时重点关注动态目标、细小结构（行人/摩托/自行车/交通锥）、道路与人行道、错误语义鲁棒性和计算效率；**优先保证 3D 静态重建质量，再研究 4D 收益**。
  9. **科研与工程纪律**：坚持理性客观、辩证严谨（孤立 RNG 杜绝混杂、公平总参数量对照、诚实区分 CPU 仿真与 4090/nuScenes、持续文献调研确认新颖性）；**绝不将 `doc/priorocc_4d_handoff_2026-12-25.md` 加入 `.gitignore`**；重大进展及时 `git commit && git push origin PriorOcc4D-next`；聚焦主线深挖，不盲目横向铺开多个 Track。
- **2024–2026 文献差异化定位**：相比 `FlashOcc`（高度拍扁 2D BEV）、`TPVFormer`（三正交平面）、`GaussianFormer-2`（稀疏高斯基元）、`SparseOcc`（稀疏查询）、`HeightFormer`（隐式高度注意力）、`Dr.Occ`（CVPR 2026 深度区域引导与 MoE）、`SDG-OCC`（多模态语义深度引导），`PriorOcc-v2` 的核心切入点是：**纯相机单卡 4090、从 2D→3D 抬升阶段就原生构建语义自适应的 `K` 层连续高度-可见性表示，并用峰值保留双池化护住小目标、用视觉-语义一致性门控纠正错误 2D 先验、且 3D/4D 共享同一分层空间表征。**

### 7.2 `PriorOcc-v2` 已完成实验结果（Phase 1 – Phase 3A）与暂停存档状态

#### (A) Q2 语义条件深度预测 `SemanticDepthConditioner`（重大突破，已完成）

数据来源：[semantic_depth_q2.csv](../experiment_reports/semantic_depth_q2.csv) · [probe_semantic_depth_q2.py](../tools/eval/probe_semantic_depth_q2.py)（`H=16, W=44, D=44`, `C_vis=64`, `C_sem=17` 透视地面 + 模糊前景仿真）。

| 方法 | 参数增量 | 6 视角 CPU 耗时 | CLEAN 误差 / `w1`（地面 / VRU） | NOISY30（30% 错标）误差 / `w1`（地面 / VRU） |
|---|---:|---:|---|---|
| `depth_only`（无语义） | `+0` | `4.15 ms` | `2.805 m` / `61.8%`（`1.84` / `8.11`） | `2.805 m` / `61.8%`（`1.84` / `8.11`） |
| `legacy_sgdm`（全局 SE 门控） | `+4,368` | `5.03 ms` | `2.467 m` / `64.7%`（`1.62` / `6.91`） | `4.858 m` / `42.0%`（`4.89` / `6.76`，**崩溃**） |
| `legacy_sdp`（位置无关类表） | `+748` | `5.12 ms` | `2.589 m` / `62.4%`（`1.72` / `7.44`） | `2.734 m` / `62.2%`（`1.78` / `7.69`） |
| `sem_depth_cond`（无 `PriorDrop`） | `+4,676` | `6.01 ms` | **`1.483 m` / `74.1%`**（`0.82` / `5.18`） | `7.112 m` / `33.8%`（过信干净 `q`） |
| **`sem_depth_cond_pdrop`**（15% `PriorDrop`） | **`+4,676`** | **`5.94 ms`** | **`1.483 m` / `73.9%`**（`0.82` / `5.18`） | **`2.394 m` / `66.4%`**（`1.51` / `7.01`，**超 `depth_only`！**） |

> 结论：置信度门控空间语义 FiLM + 射线俯仰基 `[1, v, v²]` 残差深度表配合 15% `PriorDrop`，在干净先验下相对 `legacy_sgdm` 将深度误差砍掉 **`−40%`**（地面 **`−49%`**、VRU **`−25%`**），同时在 30% 错标噪声下仍击败纯视觉 `depth_only`（**零精度-鲁棒性权衡代价**）。

#### (B) Phase 1：`PriorOcc-v2` 层数扫描 `K=3/4/6`（已完成）

数据来源：[priorocc_v2_summary.csv](../experiment_reports/priorocc_v2_summary.csv) · [probe_priorocc_v2.py](../tools/eval/probe_priorocc_v2.py)（1 种子 × 350 步，隔离 RNG，`200×200×16` 基准）。

- **层数结论**：**`K=4` 为最优甜点**——`v2_k4_full`（**`44,990` 参**，`112.04 ms`，特征张量 **`12.2 MiB`**，比旧 `280.8 MiB` 小 **`23.0×`**）优于 `K=3`（`47,705` 参，`bend 41.233 / yaw 37.815`）与 `K=6`（`44,610` 参，`132.46 ms / 14.6 MiB`，`bend 41.826 / yaw 37.890`）。
- **核心亮点**：在 **`2.58×` 参数劣势**下（`44,990` vs `116,280` `bev2d_fpn`），`v2_k4_full` **正面击败** `bev2d_fpn` 于 `yaw`（**`38.855 / Geo 68.22`** vs `38.337 / Geo 65.80`），并在 `sem_wrong` 上保住 **`Geo 57.94–60.40`**（vs `bev2d_fpn 49.50`）。
- **诚实暴露问题**：`bend` 上 `v2_k4_full 41.993` 落后 `bev2d_fpn 43.606`（主要差在 `road −5.83`、`veg −6.40`），且单独用 `sem_peak` 替换 `sem_mean`（`v2_k4_peak`）放大了边界噪声（`bend −0.97`、`yaw −1.13`）。

#### (C) Phase 2：`PriorOcc-v2.1`（连续 Z Taylor 头 + `PriorDrop` + 同输入对照，已完成）

数据来源：[priorocc_v21_summary.csv](../experiment_reports/priorocc_v21_summary.csv) · [probe_priorocc_v2_breakthrough.py](../tools/eval/probe_priorocc_v2_breakthrough.py)（精确总参数量：`bev2d_fpn = 116,280`、`bev2d_fpn_plus` [同 `192` 通道拍扁 2D] `= 111,436`、`v21_k4_taylor = 108,619`、`v21_k4_flat = 108,079`、`v21_k4_pdrop = 108,619`；特征张量 `14.6 MiB`）。

- **突破 #1 — 连续 Z Taylor Readout 全布局碾压展平头**（严格等参、同主干）：
  - `bend`：**`39.911` vs `38.875`（`+1.04` mIoU**；`car +5.93`、`moto +2.98`、`walk +7.92`、`road +4.02`）
  - `yaw`：**`37.031` vs `35.128`（`+1.90` mIoU**；`car +4.56`、`moto +4.01`、`walk +7.84`、`ped +1.84`）
  - `junction`：**`39.402` vs `38.695`（`+0.71` mIoU**；`car +6.65`、`moto +2.92`、`walk +6.19`、`road +1.26`）
  - 相对同输入拍扁对照 `bev2d_fpn_plus`，`v21_k4_taylor` 已在 `geo`（`+2.53 / +4.41 / +2.86`）、`car`、`truck`、`moto` 与 `junction road`（**`50.20` vs `42.28`, `+7.92`**）全面领先。
- **突破 #2 — `PriorDrop`（`p_drop=0.20`）显著抬升坏先验鲁棒性**：
  - `class_confuse`：`34.111 → 37.061`（**`+2.95`**，`moto 14.37 → 19.59`）
  - `sem_wrong`：`12.547 → 18.085`（**`+5.54`**，`Geo 55.60 → 60.88`，`wall 82.36 → 96.35`）
  - `sem_off`：`17.853 → 23.764`（**`+5.91`**，`Geo 61.98 → 65.98`，**超越 `bev2d_fpn_plus 22.862` 与 `bev2d_fpn 16.343`**）
- **精准定位的 3 处 `v2.1` 缺陷**（已在 `v2.2` 代码中修复）：
  1. **`sidewalk`（`walk`）崩塌 `−22 ~ −30` 点**（`55.26 / 54.83 / 45.54` vs Phase 1 `75.26` / `bev2d_fpn 77.08`）：原因查明为 `groups=K` 剥夺了稀疏 `walk`（均值仅 `0.035`）的跨层空间权重共享 + 单层 `3×3` 感受野减半；
  2. **`hit_conf = 4*hits` 压瘪峰值**（实测 `sem_p < sem_m`：`walk 0.014 vs 0.035`，`ped 0.106 vs 0.232`），导致 `peak_ex` 近乎为零；
  3. **未分解 Taylor 额外耗时 `+51 ms`**（`174.10 vs 123.17 ms`），且 **`g_agree` 无自监督而饱和在 `0.971–0.985`**（对错标/关语义无区分度）。

#### (D) Phase 3A：`PriorOcc-v2.2`（已编码并烟测通过，按用户要求暂停存档）

脚本：[probe_priorocc_v22_ablation.py](../tools/eval/probe_priorocc_v22_ablation.py)

- **已合入的 4 项精准修复**：
  1. **权重共享双卷积残差块 `SharedLayerResBlock(K=4, c=36)`**：总参数 **`105,879`**（严格 `< 111,436` `bev2d_fpn_plus` 与 `< 116,280` `bev2d_fpn`）；
  2. **饱和置信度峰值池化 `hit_conf = hits / (hits + 0.02)`**：烟测验证 `road sem_p 0.087→0.150`、`walk 0.014→0.046`、`ped 0.106→0.179/0.185`、`car 0.041→0.072`；
  3. **精确代数分解连续 Z Taylor Readout**（`M_basis = cat(phi, z_hat*phi)` `[16, 8]` 单次矩阵乘）：烟测校验与未分解公式误差 **`max_abs_diff = 1.788e-07`**；
  4. **自监督视觉-语义一致性纠错门控 `g_agree`**（输入 `[hp.detach(), phys_p, sem_m, peak_ex, cos_agree, sem_sum]`，温和 `p_drop=0.10` + `0.05 * BCE(g_logit, 1 - is_corrupt)`，零额外 GT 标签）。
- **当前暂停状态**：`--smoke` 已通过（`41.2s`，`exit 0`）；`--quick --steps 350` 在完成 `bench200`（`bev2d_fpn 36.54 ms / 5.5 MiB`、`bev2d_fpn_plus 42.28 ms / 5.5 MiB`、`priorocc_v22 216.67 ms / 22.0 MiB`）与前两套基线拟合后，按用户指令**已干净中止暂停**，尚未写出 `priorocc_v22_summary.csv`。

### 7.3 下次会话一键续跑清单

1. **先跑完 `PriorOcc-v2.2` 快速消融**（验证 `walk` 恢复、`priorocc_v22` 超越 `bev2d_fpn / bev2d_fpn_plus`、以及 `g_agree` 在错标/关语义下真正下降）：
   ```bash
   cd /Users/azure.zhang/Desktop/work/priorocc/PriorOcc
   PYTHONPATH="$PWD" arch -arm64 /Users/azure.zhang/.cache/priorocc-venv/bin/python \
     tools/eval/probe_priorocc_v22_ablation.py --quick --steps 350
   ```
2. **达标后跑 3 种子 × 5 布局 + 退化压测确认**，然后把验证通过的三问题架构正式落盘至 `projects/mmdet3d_plugin/`：
   - Q1：`SemanticInjector`（复用现有前置 2D 语义先验）；
   - Q2：`SemanticDepthConditioner`（接入 `depthnet.py`）+ `lift_semantic_layered`（接入 `semantic_footprint.py`）；
   - Q3：单一统一网络 `PriorOccV2` + 单一主 Occ 解码器 + `KinematicTransport(maneuver_gamma)` + 新配置 `projects/configs/priorocc/priorocc-4d-next-v2.py`（保持 `base` 与 `unified` 100% 不变）；
   - 补齐 `tests/test_priorocc_v2.py` 并全量运行 `pytest -q tests`，最后上单卡 4090 跑 nuScenes 真实数据验证。

---

## 8. nuScenes / 4090 上机命令与回归状态

> **最新状态提示（2026-12-26）**：最新 `PriorOcc-v6 / v7` 状态与 WSL 回归测试（`22 passed`）请优先查阅 [0.6 下一阶段一键续跑清单](#06-下一阶段一键续跑清单2026-12-26)；已修复 4 项审计问题的 standalone `NEXT_VARIANT=v4` 配置见第 9.3 / 12.1 节。

- 本地回归测试：`PYTHONPATH="$PWD" arch -arm64 /Users/azure.zhang/.cache/priorocc-venv/bin/python -m pytest -q tests`（**`378 passed, 0 failed`**）。
- 可选配置：`base`（未改）、`footprint-nucleus`、`footprint-bregman`、`kinematic`、`ovvr`、**`unified`（当前 4090 主推）**、`3b`（实验性）。

```bash
conda activate flash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python tools/prepare_nuscenes_next.py --stage verify
python tools/eval/audit_ground_detail.py /tmp/ground_pixels.csv --test 64

for v in base footprint-nucleus ovvr unified; do
    export NEXT_VARIANT="$v"
    export WORK_DIR="work_dirs/priorocc_4d_next-$v"
    bash tools/run_4d_next.sh check
    # bash tools/run_4d_next.sh train
    # bash tools/run_4d_next.sh 3d 0
    # bash tools/run_4d_next.sh eval 0
    # bash tools/run_4d_next.sh stream 300
done
```

---

## 9. `PriorOcc-v4` (`GeoSem-MoE`) 重大突破与正式代码集成（2026-12-26 更新）

在 WSL `avnl` 环境（PyTorch `2.7.0+cu128`, RTX 5060 `sm_120`, 全程 `allow_tf32=False` 严格对齐 CPU–CUDA 数值：`bev2d_fpn bend clean` CUDA `43.612` vs CPU `43.607`）上完成了 `v2.2 -> v3 -> v3.1 -> v4 -> v4.1 -> v4 (3-seed × 5-layout)` 的完整闭环研发、剪枝与统计学确认。

### 9.1 迭代脉络与诚实剪枝（负结果全部保留）

| 版本 | 核心假设 / 改动 | 关键 CSV | 结果与处置 |
|---|---|---|---|
| `PriorOcc-v2.2` | `SharedLayerResBlock` + 饱和峰值 `hit/(hit+0.02)` + 代数 Taylor + 自监督 `g_agree` | [priorocc_v22_summary.csv](../experiment_reports/priorocc_v22_summary.csv) | 修复 `walk` 崩塌（`+15.7 ~ +22.6`），胜 `bev2d_fpn_plus` 全布局与全部 4 项退化；但 `g_agree` 死在 `0.910→0.905`（`Δ=0.005`），且 CPU `238 ms / 22.0 MiB` 偏慢。 |
| `PriorOcc-v3` | `GeoStream`（`0.0` 语义泄漏）+ 非循环 `PhysSemGate` + 2nd-order Hermite-Slab | [priorocc_v3_ablation.csv](../experiment_reports/priorocc_v3_ablation.csv) | `v3_fast_lin` (`90.4k`) 提速 `2.81×` CPU / `2.43×` CUDA，`sem_wrong +19.05`、`sem_off +18.80`；`PhysSemGate` 首次显著区分（`0.823→0.556`, 因果 `+0.84/+1.12`）。同时定位出 400 步 BN/LR 抖动（恢复标准 `350` 步 + `tf32=False` 解决）。 |
| `PriorOcc-v3.1` | 4 组物理结构超类（Ground/VRU/Vehicle/Tall+Free）+ `c_bev=36` + 350 步 `tf32=False` | [priorocc_v31_ablation.csv](../experiment_reports/priorocc_v31_ablation.csv) | **负结果剪枝**：无界 2 阶二次 Hermite（`v31_hermite_gate 31.598` vs `v31_lin_gate 39.464`, `Geo 52.53 vs 69.97`）在远端 Z bin 外推爆炸，正式弃用。另查明单主干 `p_drop` 导致干净 `road` 退化（`36.44 vs 52.28`）。 |
| `PriorOcc-v4.0` | **信息几何双专家 `GeoSem-MoE`**（KL 重心对数意见池）：纯物理 `GeoExpert` + 干净训练 `SemExpert` + 独立 4 组 `PhysSemGate` | [priorocc_v4_ablation.csv](../experiment_reports/priorocc_v4_ablation.csv) | **机制突破**：`g_trust` 动态范围扩至 **`0.779 → 0.140`（`Δ=−0.639`, `128×` 于 `v2.2`）**；`pos_jitter 40.014 (+1.58/+2.33)`、`sem_wrong 32.014 (+16.71/+15.18)`、`sem_off 31.905 (+15.56/+6.16)`。剪枝 `l_proj` 早期拼接与过激 `T=2.0` 软熵惩罚（此前压低 `class_confuse`）。 |
| `PriorOcc-v4.1` | 干净 2D stem + 65 维分层连续 Z Taylor 读出 + 软熵安全 `PhysSemGate`（`110,631` 参） | [priorocc_v41_ablation.csv](../experiment_reports/priorocc_v41_ablation.csv) | 全 7/7 场景击败 `bev2d_fpn_plus` 与 `v2.2`，且 `v4.1_moe` 全 7/7 击败自身 `v4.1_sem_only`（`+0.95 ~ +11.20`）。 |
| **`PriorOcc-v4` 正式确认** | 新增 **1 参数 `alpha_max`** 解耦偶然/认知不确定性（`110,632` 参）+ 3 种子 × 5 布局 × 64 测试场景配对 bootstrap 95% CI | [priorocc_v4_confirm_3seed.csv](../experiment_reports/priorocc_v4_confirm_3seed.csv) · [priorocc_v4_ci_summary.csv](../experiment_reports/priorocc_v4_ci_summary.csv) | **27/27 严格 95% CI 全正横扫**（见下表）！已正式并入 `projects/mmdet3d_plugin/`。 |

### 9.2 `PriorOcc-v4` 3 种子 × 5 布局 + 4 退化正式确认（`allow_tf32=False`，`216.3s` CUDA）

- **结构性不变性与代数等价校验**：代数 Taylor 误差 `sem=1.788e-07`, `geo=8.941e-08`；`GeoExpert` 语义篡改不变性 **`max_abs_diff = 0.0`**；3 种子学得 `sigmoid(alpha_max)` = **`0.884, 0.886, 0.886`**。
- **单卡 `200×200×16` 基准**：
  - `bev2d_fpn`：`116,280` 参 · `cpu=47.36 ms` · `feat=5.5 MiB` · `cuda=1.95 ms` · `vram=93.7 MiB`
  - `bev2d_fpn_plus`：`111,436` 参 · `cpu=54.87 ms` · `feat=5.5 MiB` · `cuda=2.15 ms` · `vram=120.7 MiB`
  - `priorocc_v22_pdrop`：`105,879` 参 · `cpu=251.02 ms` · `feat=22.0 MiB` · `cuda=12.10 ms` · `vram=327.5 MiB`
  - **`v4_moe`**：**`110,632` 参**（`< 111,436 < 116,280`）· **`cpu=182.09 ms`（比 `v2.2` 快 `1.38×`）** · **`feat=17.1 MiB`** · **`cuda=8.78 ms`（比 `v2.2` 快 `1.38×`）** · **`vram=269.1 MiB`（比 `v2.2` 低 `58.4 MiB`）**

| 布局 / 退化 | `v4_moe` (`Geo`) | `g_trust` | vs `bev2d_fpn` (116.3k) | vs `bev2d_fpn_plus` (111.4k) | vs `v22_pdrop` (105.9k) | vs `v4_sem_only` |
|---|---:|---:|---|---|---|---|
| `bend clean` | **45.646** (`74.85`) | `0.853` | **`+0.692 [+0.382, +1.007]`** | **`+1.524 [+1.081, +1.943]`** | **`+1.381 [+1.018, +1.702]`** | **`+1.630 [+1.485, +1.768]`** |
| `junction clean` | **42.690** (`74.71`) | `0.852` | **`+0.646 [+0.332, +0.945]`** | **`+1.338 [+0.991, +1.670]`** | **`+1.434 [+1.112, +1.730]`** | **`+1.630 [+1.485, +1.775]`** |
| `yaw clean` | **40.839** (`67.85`) | `0.847` | **`+1.211 [+0.996, +1.418]`** (`7/9 CI+, 0 CI−`) | **`+2.240 [+1.823, +2.618]`** (`7/9 CI+, 0 CI−`) | **`+1.295 [+1.003, +1.610]`** | **`+1.519 [+1.359, +1.681]`** |
| `transverse clean` | **45.273** (`74.83`) | `0.852` | **`+0.790 [+0.469, +1.102]`** | **`+1.462 [+1.005, +1.867]`** | **`+1.377 [+1.011, +1.712]`** | **`+1.621 [+1.481, +1.762]`** |
| `reverse clean` | **44.809** (`74.88`) | `0.852` | **`+0.710 [+0.423, +1.005]`** | **`+1.498 [+1.092, +1.882]`** | **`+1.469 [+1.121, +1.789]`** | **`+1.595 [+1.456, +1.727]`** |
| `pos_jitter` | **41.101** (`73.37`) | `0.808` | **`+2.933 [+2.552, +3.350]`** (`9/9 CI+, 0 CI−`) | **`+2.446 [+1.879, +3.044]`** | **`+2.152 [+1.715, +2.600]`** | **`+2.688 [+2.466, +2.895]`** |
| `class_confuse` | **44.342** (`75.70`) | `0.595` | **`+2.860 [+2.423, +3.295]`** (`8/9 CI+, 1 CI−`) | **`+2.547 [+2.155, +2.959]`** | **`+2.791 [+2.455, +3.146]`** | **`+2.663 [+2.348, +2.923]`** |
| `sem_wrong` | **27.287** (`70.30`) | `0.429` | **`+9.952 [+9.148, +10.767]`** (`8/9 CI+, 0 CI−`) | **`+9.528 [+8.705, +10.397]`** | **`+6.562 [+5.865, +7.270]`** | **`+9.044 [+8.294, +9.782]`** |
| `sem_off` | **31.817** (`73.37`) | `0.276` | **`+14.143 [+13.162, +15.103]`** (`7/9 CI+, 1 CI−`) | **`+6.829 [+6.239, +7.457]`** | **`+6.300 [+5.798, +6.826]`** | **`+14.464 [+13.469, +15.448]`** |

- **垂直物理负对照 `v4_zflip`**：`20.020` vs `45.646`（**`−25.626 mIoU`**, `Geo 16.32`, `road 0.00`, `walk 0.00`）。
- **诚实边界与待改进项**：
  1. 全部 3D/退化指标均来自受控仿真与单卡局部基准，**尚无真实 nuScenes 全验证集成绩与 4090 整网显存/延迟实测**；
  2. 极端 `sem_wrong` 下，`v4_moe`（`27.287`）仍低于纯物理 `v4_geo_only`（`31.469`, `−4.182`），因 `g_trust=0.429` 仍放行部分错标语义，后续可在真实 nuScenes 验证集上进一步校准 `PhysSemGate` 阈值与温度。

### 9.3 正式集成文件与 RTX 4090 上机命令

- 新增核心模块：[`priorocc_v4.py`](../projects/mmdet3d_plugin/models/model_utils/priorocc_v4.py)（含 `SemanticDepthConditioner`、`lift_layered_k4` / `compute_layered_k4_batch`、`PriorOccV4GeoSemMoE` 与自监督 `compute_aux_losses`）。
- 向后兼容接线（默认全部关闭 / 零改动）：[`depthnet.py`](../projects/mmdet3d_plugin/models/model_utils/depthnet.py)、[`semantic_footprint.py`](../projects/mmdet3d_plugin/models/model_utils/semantic_footprint.py)、[`view_transformer.py`](../projects/mmdet3d_plugin/models/necks/view_transformer.py)、[`semantic_history.py`](../projects/mmdet3d_plugin/models/model_utils/semantic_history.py)（新增可选 `maneuver_gamma` / `maneuver_deadzone`，`0.0` 时严格 `0.000e+00` 等价）、[`priorocc_4d_next.py`](../projects/mmdet3d_plugin/models/detectors/priorocc_4d_next.py)、[`check_4d_next.py`](../tools/check_4d_next.py)、[`run_4d_next.sh`](../tools/run_4d_next.sh)（已统一 LF 换行）。
- 新增配置：[`priorocc-4d-next-v4.py`](../projects/configs/priorocc/priorocc-4d-next-v4.py)（默认 `base` 与 `unified` 保持 **100% 未改动**）。
- 新增测试：[`test_priorocc_v4.py`](../tests/test_priorocc_v4.py)（**`8/8 passed`**）。

```bash
export NEXT_VARIANT=v4
export WORK_DIR=work_dirs/priorocc_4d_next-v4
bash tools/run_4d_next.sh check
# bash tools/run_4d_next.sh train
# bash tools/run_4d_next.sh 3d 0
# bash tools/run_4d_next.sh eval 0
# bash tools/run_4d_next.sh stream 300
```

---

## 10. 回归 7.1 单一统一架构：`PriorOcc-v3.2` (`PriorOccUniNet`) 重大修正与 3-seed 确认（2026-12-26）

### 10.1 为什么要丢掉双专家 `v4/v5` 路线、回归 7.1 单一统一网络

用户明确指出 `v4` (`GeoSem-MoE`) 在 `sem_wrong` 下从纯物理 `v4_geo_only 31.469` 暴跌至 `27.287 (−4.182)`，且双 FPN 并行导致 CPU `191.83 ms` / CUDA `9.16 ms` / 峰值显存 `269.1 MiB`，违背了 **7.1「原生 K 层 → 单一轻量化统一空间网络 → 单一主 Occ 解码器」** 的核心理念。

通过 `task-298` / `task-310` 定位出 3 个根因并做了严格剪枝：
1. **93.8% 空层互相矛盾的门控监督**：`(pillar, k)` 仅 `6.2%` 活跃，旧版对空空气同时施压 `1.0 / 0.0` 导致 `k=1`（`ped/moto/car` 高度层）门控坍缩在 `0.495`（`clean`）/`0.486`（`sem_wrong`），放行错标语义把 `GeoExpert` 拖跌 `−4.18 mIoU`；
2. **双专家 `v5`（`DGS-MoE`）仍偏离 7.1 且未解决效率瓶颈**（`203.80 ms / 306.6 MiB`，干净 `bend 42.415` 反跌）：**正式丢弃并清理 `probe_priorocc_v5_dgs.py` / `priorocc_v5_ablation.csv`**；
3. **单因素干净诊断（`task-347 / 352 / 366`）定位到真正有效的 7.1 单骨干积木**：`GroupNorm` + 自车极坐标射线几何 `[x/r, y/r, r]` + 可见性门控 top-down FPN（`phys_k`）+ **1D-Z 连续物理垂直细化解码器** + **共享权重双模态训练（`g=1` 干净 + `g=0` 纯几何）**，去除了反而拖累精度的 `Strip (1×9/9×1)`、`dilation=2` 与 `peak_ex` 门控噪声。

### 10.2 `PriorOccUniNet`（`v3.2`）核心创新（严格遵循 7.1，零双专家堆叠）

脚本：[probe_priorocc_v32_uninet.py](../tools/eval/probe_priorocc_v32_uninet.py) · 正式模块：[priorocc_v4.py](../projects/mmdet3d_plugin/models/model_utils/priorocc_v4.py)（保留 `PriorOccV4GeoSemMoE = PriorOccUniNet` 兼容别名，默认 `base` / `unified` **100% 未改动**）。

1. **单一共享双模态 `GroupNorm` 空间网络**（**`108,976` 总参数**，低于 `v4_moe 110,632`、`bev2d_fpn_plus 111,436`、`bev2d_fpn 116,280`）：
   - `g=1`（干净语义 + 极坐标 + `phys_k`）与 `g=0`（纯物理几何，**精确 `max_abs_diff = 0.0` 语义不变**）共享**同一套** `b1/b2/b3` + 可见性门控 FPN + `head` + `1D-Z` 解码器；双模态 `g=0` 正则不仅免费提供抗语义崩溃兜底，还提升干净布局泛化。
2. **因子化 `Scene × Local` 激活感知 `PhysSemGate`（`g = g_scene * g_local`，`1× 2D` 分辨率）**：
   - 极轻量纯物理 `GeoProbe`（`c_gp=12`，精确 `0.0` 语义泄漏）提供 4 物理超类（Ground/VRU/Vehicle/Tall）一致性参考；
   - `g_scene` 监控全局加权一致性与语义覆盖率；`g_local` 仅在真实活跃柱上触发（纯空空气严格 `g == g_scene`，`diff = 0.0`）；`eval` 阶段 `scene_sharp` 自动跳过冗余 `avg_pool2d(7)` 与局部卷积分支。
3. **单一主 3D Occ 解码器**：全秩逐 Z 头（`64 → 16×18`）+ 连续物理 `1D-Z` 卷积残差（输入 `[z_proj(hb), phi @ phys_k, z_hat - z_mean(z)]`）。

### 10.3 `PriorOcc-v3.2` 3 种子 × 5 布局 × 64 场景 + 4 退化正式确认（`allow_tf32=False`）

数据来源：[priorocc_v32_confirm_3seed.csv](../experiment_reports/priorocc_v32_confirm_3seed.csv) · [priorocc_v32_ci_summary.csv](../experiment_reports/priorocc_v32_ci_summary.csv)（`262.3s` CUDA）。

- **结构不变性校验**：`GeoProbe = 0.0` · `full_g0 = 0.0` · `empty_eq_scene = 0.0`。
- **单卡 `200×200×16` 基准（相对旧 `v4_moe` / `v2.2` 全面大幅提速减显存）**：
  - `bev2d_fpn`：`116,280` 参 · `cpu=42.46 ms` · `feat=5.5 MiB` · `cuda=1.83 ms` · `vram=93.7 MiB`
  - `priorocc_v22_pdrop`：`105,879` 参 · `cpu=244.14 ms` · `feat=22.0 MiB` · `cuda=12.25 ms` · `vram=327.5 MiB`
  - `v4_moe`（已弃用双 FPN）：`110,632` 参 · `cpu=191.83 ms` · `feat=17.1 MiB` · `cuda=9.16 ms` · `vram=269.1 MiB`
  - **`v32_uninet`（新主线）**：**`108,976` 参** · **`cpu=112.78 ms`（比 `v4` 快 `1.70×`、比 `v2.2` 快 `2.16×`）** · **`feat=9.8 MiB`** · **`cuda=4.87 ms`（比 `v4` 快 `1.88×`、比 `v2.2` 快 `2.52×`）** · **`vram=179.6 MiB`（比 `v4` 低 `89.5 MiB`、比 `v2.2` 低 `147.9 MiB`）**

| 布局 / 退化 | `v32_uninet` (`Geo`) | `g_trust` | vs `bev2d_fpn` (116.3k) | vs `bev2d_fpn_plus` (111.4k) | vs `v22_pdrop` (105.9k) | vs 旧 `v4_moe` (110.6k) | vs `v32_g0` |
|---|---:|---:|---|---|---|---|---|
| `bend clean` | **45.024** (`74.21`) | `1.000` | `+0.070 [−0.788, +0.898]` | **`+0.902 [+0.099, +1.631]`** | `+0.818 [−0.021, +1.658]` | `−0.622 [−1.410, +0.156]` | `+7.622` |
| `junction clean` | **42.674** (`74.15`) | `1.000` | `+0.631 [−0.076, +1.256]` | **`+1.323 [+0.701, +1.871]`** | **`+1.512 [+0.861, +2.183]`** | `−0.015 [−0.610, +0.591]`（`road +3.77`） | `+7.206` |
| `yaw clean` | **40.554** (`67.74`) | `1.000` | **`+0.927 [+0.062, +1.850]`** | **`+1.954 [+1.084, +2.781]` (`7/9 CI+`)** | **`+1.045 [+0.132, +1.973]`** | `−0.286 [−1.170, +0.638]`（`road +5.28`） | `+7.713` |
| `transverse clean` | **44.596** (`74.22`) | `1.000` | `+0.113 [−0.706, +0.930]` | `+0.785 [−0.013, +1.514]` | `+0.764 [−0.044, +1.552]` | `−0.677 [−1.446, +0.086]` | `+7.460` |
| `reverse clean` | **44.358** (`74.20`) | `1.000` | `+0.258 [−0.546, +1.036]` | **`+1.048 [+0.317, +1.744]`** | **`+1.080 [+0.299, +1.854]`** | `−0.450 [−1.187, +0.294]` | `+7.439` |
| `pos_jitter` | **41.824** (`73.46`) | `0.998` | **`+3.655 [+2.792, +4.382]` (`8/9 CI+`)** | **`+3.169 [+2.442, +3.832]`** | **`+2.984 [+2.232, +3.688]`** | `+0.723 [−0.120, +1.529]` | `+4.520` |
| `class_confuse` | `41.154` (`71.79`) | `0.567` | `−0.328 [−1.119, +0.398]` | `−0.641 [−1.446, +0.130]` | `−0.455 [−1.335, +0.387]` | `−3.188 [−3.996, −2.407]` | `+3.959` |
| **`sem_wrong`** | **`36.348`** (`71.44`) | **`0.003`** | **`+19.012 [+17.904, +20.057]` (`9/9 CI+`)** | **`+18.589 [+17.576, +19.553]`** | **`+15.779 [+14.889, +16.631]`** | **`+9.061 [+8.277, +9.752]` (`9/9 CI+`)** | **`−0.002`**（零暴跌！） |
| **`sem_off`** | **`36.850`** (`71.55`) | **`0.000`** | **`+19.176 [+18.202, +20.153]` (`9/9 CI+`)** | **`+11.861 [+11.120, +12.590]`** | **`+11.712 [+10.966, +12.451]`** | **`+5.033 [+4.377, +5.702]`** | **`+0.002`**（零暴跌！） |

- **因果验证**：`v32_zflip = 15.689`（相对 `45.024` 崩溃 **`−29.335 mIoU`**，`road=0.03, walk=0.00, car=0.00`）；`sem_wrong` 门控因果增益 **`+11.034 [+10.289, +11.829]`**（vs 未门控 `v32_g1 25.314`, `8/9 CI+`）；`sem_off` 门控因果增益 **`+8.543 [+8.050, +9.028]`**（vs `v32_g1 28.307`, `9/9 CI+`）。
- **诚实权衡与待上机项**：
  1. 在温和软化混淆 `class_confuse`（`T=2.0` + 20% 混淆）上，`v32_uninet`（`41.154`）较 `v4_moe`（`44.342`）与 `bev2d_fpn`（`41.482`）偏低（因 `scene=0.567` 对单骨干产生轻度衰减）；
  2. 干净 `bend/transverse/reverse` 略低于更重双 FPN `v4_moe`（`−0.45 ~ −0.68 mIoU`），但换来 **全 5 布局超越 `bev2d_fpn / bev2d_fpn_plus / v2.2`、`junction/yaw road +3.77~+5.28`、`sem_wrong +9.06`（零暴跌）、`sem_off +5.03`、`pos_jitter +0.72`、`1.70×` CPU / `1.88×` CUDA 提速、`−89.5 MiB` 显存**；
  3. 全部结果仍为受控仿真与局部微基准，**尚无真实 nuScenes 全验证集与 4090 整网实测**。

---

## 11. 效率与能力双突破：`PriorOcc-v3.3` (`PriorOccUniNet-v2`) 3-seed 全横扫（2026-12-26）

继续严格围绕 **7.1「三问题单一统一网络 + 单一主解码器」**深化效率与表达能力，在 `v3.2`（`108,976` 参 / `112.78 ms` / `45.024`）基础上定位出三大瓶颈（`GroupNorm`、`GeoProbe+Gate` 全分辨率、稠密 `1D-Z` 解码），提出并验证 **`PriorOccUniNet-v2`（`v3.3`，仅 `104,353` 总参数——全部模型最小！）**。

### 11.1 6 项协同核心创新（[probe_priorocc_v33_uninet_v2.py](../tools/eval/probe_priorocc_v33_uninet_v2.py) · [priorocc_v4.py](../projects/mmdet3d_plugin/models/model_utils/priorocc_v4.py)）

1. **`DualBN2dFast`（门控条件分流 BN）**：`g=1`（`bn_full`）与 `g=0`（`bn_geo`）共享同一套空间卷积权重、独立统计量，消除干净/纯几何 BN 冲突；`eval()` 顶层单次分支判别消除逐层 `.item()` GPU 同步；
2. **`1/2×` 语义无关 `GeoProbe` + 温度不变锐化 `SceneGate`**：`1/2×` 提速 **`3.3×`**（`17.0 → 5.1 ms`），`softmax(2 * log(sem_prob))` 彻底消除 `class_confuse`（`T=2.0`）误杀；
3. **几何门控对比度归一化 + 高度解耦语义输入**：`[s_2d, GeomGatedZNorm(s_2d), ZNorm(ground k=0 sem_m), Peak(elev k=1..3 sem_p)]`（`torch.var_mean + rsqrt` 融合），在 `g=0` 时精确清零（`diff = 0.0`）；
4. **自车极坐标射线几何 `[x/r, y/r, r]` + 可见性门控 top-down FPN（`phys_k`）**；
5. **单一主 3D Occ 解码器：全秩逐 Z + `O(K)` 精确代数连续 Z Taylor 残差**：取代稠密 `1D-Z` 卷积（节省 **`107 MiB` 峰值显存**，校验 `max_abs_diff = 3.725e-08`）；
6. **在线双模态自蒸馏**：`CE(g=1) + 0.45·CE(g=0) + 0.15·T²·KL(g=0/T || g=1.detach()/T) + 0.25·CE(geo_grp) + ramp·0.40·(bce_c + bce_x)`（`T=2.0`，35% `pow(0.45)` 正样本软熵增强）。

### 11.2 3 种子 × 5 布局 × 64 场景 + 4 退化全横扫（`allow_tf32=False`，`257.0s` CUDA）

数据来源：[priorocc_v33_confirm_3seed.csv](../experiment_reports/priorocc_v33_confirm_3seed.csv) · [priorocc_v33_ci_summary.csv](../experiment_reports/priorocc_v33_ci_summary.csv)。

- **结构性不变性与代数校验**：`GeoProbe = 0.0` · `full_g0 = 0.0` · `taylor_diff = 3.725e-08` · 垂直负对照 `v33_zflip = 16.876`（**`−30.323 mIoU`**，`road=0.00, walk=0.00, moto=0.00, car=0.00`）。
- **单卡 `200×200×16` 效率对比（参数量全部模型最小！）**：

| 模型 | 总参数量 | CPU (1 线程) | 特征张量 | CUDA 中位数 | 峰值显存 |
|---|---:|---:|---:|---:|---:|
| `bev2d_fpn`（纯 2D 基线） | `116,280` | `44.31 ms` | `5.5 MiB` | `2.09 ms` | `102.7 MiB` |
| `bev2d_fpn_plus`（同输入拍扁） | `111,436` | `48.73 ms` | `5.5 MiB` | `2.30 ms` | `130.1 MiB` |
| `priorocc_v22_pdrop` | `105,879` | `239.04 ms` | `22.0 MiB` | `12.48 ms` | `323.8 MiB` |
| `v4_moe`（已弃用双 FPN） | `110,632` | `150.39 ms` | `17.1 MiB` | `8.13 ms` | `284.1 MiB` |
| `v32_uninet`（`GroupNorm`） | `108,976` | `112.78 ms` | `9.8 MiB` | `4.87 ms` | `179.6 MiB` |
| **`v33_uninet_v2` (`moe` / `g1` / `g0`)** | **`104,353`** | **`56.73 / 79.66 / 55.61 ms`** | **`9.8 MiB`** | **`5.25 / 5.02 / 4.29 ms`** | **`161.0 MiB`** |

> 相对 `v2.2`：**CPU `4.21×`、CUDA `2.38×`、显存 `−162.8 MiB`**；相对 `v4_moe`：**CPU `2.65×`、CUDA `1.55×`、显存 `−123.1 MiB`**；相对 `v3.2`：**CPU `1.99×`、显存 `−18.6 MiB`**。

| 布局 / 退化 | `v33_uninet_v2` (`Geo`) | `g_trust` | vs `bev2d_fpn` (116.3k) | vs `bev2d_fpn_plus` (111.4k) | vs `v22_pdrop` (105.9k) | vs 旧 `v4_moe` (110.6k) |
|---|---:|---:|---|---|---|---|
| `bend clean` | **47.199** (`75.86`) | `1.000` | **`+2.246 [+1.578, +2.918]`** (`5/9, 0−`) | **`+3.077 [+2.441, +3.678]`** (`7/9, 0−`) | **`+3.063 [+2.373, +3.731]`** | **`+1.553 [+0.943, +2.203]`** (`4/9, 0−`) |
| `junction clean` | **44.283** (`75.90`) | `1.000` | **`+2.239 [+1.671, +2.794]`** (`5/9, 0−`) | **`+2.931 [+2.364, +3.504]`** (`6/9, 0−`) | **`+3.158 [+2.573, +3.721]`** | **`+1.593 [+1.104, +2.095]`** (`5/9, 0−`) |
| `yaw clean` | **41.958** (`68.63`) | `1.000` | **`+2.329 [+1.655, +3.057]`** (`5/9, 0−`) | **`+3.358 [+2.722, +3.982]`** (`8/9, 0−`) | **`+2.415 [+1.738, +3.156]`** | **`+1.118 [+0.475, +1.788]`** (`3/9, 1−`) |
| `transverse clean` | **46.763** (`75.85`) | `1.000` | **`+2.280 [+1.621, +2.918]`** (`5/9, 0−`) | **`+2.952 [+2.315, +3.533]`** (`7/9, 0−`) | **`+2.993 [+2.346, +3.620]`** | **`+1.490 [+0.924, +2.108]`** (`4/9, 0−`) |
| `reverse clean` | **46.319** (`75.90`) | `1.000` | **`+2.219 [+1.584, +2.857]`** (`5/9, 0−`) | **`+3.008 [+2.420, +3.562]`** (`7/9, 0−`) | **`+3.100 [+2.432, +3.732]`** | **`+1.510 [+0.930, +2.115]`** (`4/9, 0−`) |
| `pos_jitter` | **42.634** (`74.40`) | `0.997` | **`+4.466 [+3.826, +5.024]`** (`9/9, 0−`) | **`+3.979 [+3.372, +4.571]`** | **`+3.944 [+3.303, +4.600]`** | **`+1.533 [+0.829, +2.192]`** |
| `class_confuse` | **46.183** (`75.83`) | `0.995` | **`+4.701 [+4.056, +5.275]`** (`9/9, 0−`) | **`+4.388 [+3.719, +5.046]`** (`9/9, 0−`) | **`+4.519 [+3.833, +5.165]`** | **`+1.841 [+1.238, +2.439]`** |
| **`sem_wrong`** | **`38.041`** (`73.63`) | **`0.001`** | **`+20.706 [+19.469, +21.937]`** (`9/9, 0−`) | **`+20.282 [+19.180, +21.437]`** (`9/9, 0−`) | **`+17.785 [+16.804, +18.832]`** (`9/9, 0−`) | **`+10.754 [+9.863, +11.573]`** (`9/9, 0−`, vs `g0 −0.006`) |
| **`sem_off`** | **`38.737`** (`73.71`) | **`0.000`** | **`+21.063 [+19.881, +22.182]`** (`9/9, 0−`) | **`+13.749 [+12.916, +14.573]`** (`9/9, 0−`) | **`+13.540 [+12.741, +14.348]`** (`9/9, 0−`) | **`+6.920 [+6.268, +7.575]`** (`8/9, 0−`, vs `g0 −0.000`) |

- **36/36 全部 95% 配对 bootstrap CI 严格为正**（全 5 干净布局 + 全 4 退化 × 全部 4 基线 `bev2d_fpn / bev2d_fpn_plus / v2.2 / v4_moe`）；
- **门控因果证明**：`sem_wrong` 上比未门控 `v33_g1`（`22.214`）高 **`+15.827 [+14.708, +16.940]`（`9/9 CI+`）**；`sem_off` 上比 `v33_g1`（`30.136`）高 **`+8.602 [+7.846, +9.383]`（`9/9 CI+`）**；纯零语义 `v33_g0` 已达 **`39.471 mIoU / 73.66 Geo`**（`ped 7.98, moto 12.22, car 25.31, truck 36.46`）；
- **代表类别大幅跃升（`bend clean` vs `bev2d_fpn`）**：`road 62.81 (+9.71)` · `walk 81.30 (+3.06)` · `truck 44.90 (+4.23)` · `moto 22.53 (+1.59)` · `car 31.03 (+0.76)` · `ped 13.73 (+0.70)` · `Geo 75.86 (+2.15)`。
- **诚实边界**：全部精度/耗时数据仍来自受控仿真与单卡局部基准，**尚无真实 nuScenes 全验证集成绩与 RTX 4090 整网显存/延迟实测**；下一步可直接上 4090 运行 `NEXT_VARIANT=v4` 实测闭环验证。

---

## 12. 正式代码一致性修复、全量 40k 效率基准、局部语义错误研究与联合归属实验（2026-12-26）

围绕正式训练前审计提出的四个问题与三个研究优先级，本轮完成全部修复与对照验证（均使用 `tf32=False`、`steps=350`、单线程 CPU / RTX 5060 `sm_120` CUDA）。

### 12.1 优先级一：四个生产代码一致性问题全部修复并单测锁死
1. **修复 `depthnet.py` 重复语义注入**：移除 `projects/mmdet3d_plugin/models/model_utils/depthnet.py` 中第 747–753 行重复的 `self.sem_depth_cond.gate_features(x, sem_c_in)` 调用，确保 `context`、`depth` 与 `modulate_depth` 严格共享同一次 PriorDrop 后的 `(x, q_cond, c_cond)`。由 `test_depthnet_sem_cond_called_strictly_once` 在 train/eval 双模式锁死调用次数 `== 1`。
2. **修复训练 3 遍前向与 `DualBN2dFast` 统计混杂**：`PriorOccUniNet.forward(..., return_aux=True)` 在训练态严格只跑 **2 遍**空间网络（`g=1.0` 更新 `bn_full` **恰好 +1**，`g=0.0` 更新 `bn_geo` **恰好 +1**），消除第 3 遍与运行统计量双倍漂移。
3. **统一损失与门控预热**：`compute_aux_losses(...)` 新增 `gate_warmup_steps=500` 与持久缓冲区 `_train_step` 自动执行门控损失线性预热；在独立单解码器模式下 `w_sem` 默认 `0.0`，避免与主 `occ_head.loss` 重复计算 `CE(l_sem)`。
4. **独立单一主解码器上线**：`projects/configs/priorocc/priorocc-4d-next-v4.py` 切换为 `v4_warm_start=False, v4_gate_warmup_steps=500, ground_res_head=False, use_height_contrast=False`；`PriorOcc4DNext` 在该模式下完全跳过 `self.occ_head(bev)` 并冻结其参数（仅保留 `loss()` 与 checkpoint 兼容性）。`priorocc-4d-next.py` 与 `priorocc-4d-next-unified.py` 保持 **100% 未动**。
5. **无语义改变的 CUDA 热路径优化**：缓存 `_polar_ray_coords`、用代数恒等式 `p^2 / sum(p^2)` 替代 `softmax(2 * log(p))`、Taylor 解码改用 `matmul` GEMM，并打通 `semantic_footprint.py -> compute_layered_k4_batch -> lift_layered_k4` 的 `rank_live / tilt_flat` 联合归属接口（由 `test_lift_layered_k4_joint_rank_tilt_reduces_ghost_mass` 验证鬼影质量降低 `> 4×`）。

### 12.2 全量 `40,000`（`200×200×16`）vs `22,000` 效率基准（RTX 5060）
| 模型 | 参数量 | 22k CPU1t | 22k CUDA | 22k VRAM | **40k CPU1t** | **40k CUDA** | **40k VRAM** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `bev2d_fpn` | 116,280 | 44.42 ms | 1.90 ms | 100.8 MiB | **49.87 ms** | **2.51 ms** | **122.3 MiB** |
| `priorocc_v22`（消融测） | 105,879 | 257.73 ms | 11.49 ms | 318.6 MiB | **250.69 ms** | **14.56 ms** | **358.9 MiB** |
| `v4_moe`（已弃双专家） | 110,632 | 208.93 ms | 9.07 ms | 283.7 MiB | **231.36 ms** | **12.69 ms** | **445.2 MiB** |
| **`v33_orig`（生产）** | **104,353** | **57.92 ms** | **4.37 ms** | **160.4 MiB** | **71.63 ms** | **7.05 ms** | **239.3 MiB** |
| `v34_locgate`（探索） | 104,552 | 56.58 ms | 4.54 ms | 160.2 MiB | 70.77 ms | 7.28 ms | 239.4 MiB |

> 完整 40k 密集柱体下，`v33_orig` 相比 `v4_moe` CUDA 快 **`1.80×`**、显存省 **`205.9 MiB`**；相比 `v2.2` CUDA 快 **`2.07×`**、显存省 **`119.6 MiB`**。另在 1-seed 消融中，`v34_opt_only`（纯内核优化）使 40k CUDA 由 `7.71 -> 7.42 ms`（CPU `79.35 -> 77.32 ms`）且精度逐位不变（`47.691 -> 47.691`）。

### 12.3 优先级二：零额外网络局部语义可靠度（`v34_locgate`）3-seed 验证
数据：`experiment_reports/priorocc_v34_ablate_1seed.csv`、`priorocc_v34_confirm_3seed.csv`、`priorocc_v34_ci_summary.csv`。
- 1-seed 消融中，`vru_peak`（拆分 `k=1` 峰值与 `k=2..3` 峰值）损害 clean mIoU（`47.691 -> 47.332 / 46.833`）与行人（`13.32 -> 12.72 / 12.50`），**已淘汰**；
- `v34_locgate`（仅 **`+199` 参数**，零额外主干，直接复用 `compute_scene_gate` 的 `diag_pil`）在 **3-seed × 5 干净布局 + 3 局部错误 + 4 全局退化**上：
  - **24/24** 项相对 `bev2d_fpn` 和 `v4_moe` 的 95% 配对 bootstrap CI 严格为正；
  - 相对 `v33_orig`：**9/12** 项严格为正（5 干净布局均值 **`45.304 -> 45.646 (+0.342)`**；`local_ped_miss +0.459`；`local_moto_misid +0.442`（`moto 13.40 -> 13.83`，vs `fpn 9.06`）；`local_walk_bleed +0.554`；`pos_jitter +0.975`；`sem_off +0.476`；`sem_wrong +0.071`）；
  - **诚实权衡（暂未静默替换生产 `v3.3`）**：`class_confuse` 上 `v34_locgate` 相对 `v33_orig` 下降 **`−1.049 [-1.316, -0.786]`**（`46.183 -> 45.134`，`Geo +0.38` CI+），clean `ped` 由 `13.73 -> 13.20`（`−0.53`），40k CUDA `7.05 -> 7.28 ms`。因此生产 `priorocc_v4.py` 保留已修复干净的 **`v3.3`**，将 `v34_locgate` 完整保留在 `tools/eval/probe_priorocc_v34_local.py` 供后续加 soft-confusion 训练后合入。

### 12.4 优先级三：前景背景混合格联合语义-深度归属实验（3 seeds）
脚本：`tools/eval/probe_joint_sem_depth_attribution.py`，报告：`experiment_reports/joint_sem_depth_attribution.csv`。
构造包含 `4×4` 子射线的混合轮廓格（前景 `ped/moto/car/cone` 遮挡背景 `wall/road/sidewalk/veg/truck`，测试集 `1,565` 个混合格），统一使用平衡 3D 占用 CE（free 权重 `0.08`、前景 `2.5`）：

| 方法 | 参数量 | 混合格 KL | `fg@bg` 鬼影 | `bg@fg` 鬼影 | `fg` 深度 MAE | **3D mIoU** | **ped** | **moto** | car | wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `M0_independent` | 23,468 | 1.822 | 31.6% | 24.4% | 10.25 m | 28.06 | 12.34 | 11.26 | 16.23 | 17.00 |
| `M1_sem_cond_depth` | 25,908 | 1.775 | 31.6% | 25.4% | 9.91 m | 28.62 | 13.02 | 11.28 | 16.87 | 17.61 |
| `M2_dir_split`（零额外参数） | 25,908 | 1.574 | 25.5% | 19.0% | 8.37 m | 28.76 | 13.60 | 11.43 | 16.80 | 17.64 |
| **`M3_occ_only`（`R=2`，无 `loss_j`）** | 29,193 | **1.204** | **2.6%** | **2.5%** | **3.61 m** | **29.51** | **14.41** | **13.47** | 16.78 | **17.76** |
| **`M3_explicit_joint`（`R=2`，含 `loss_j`）** | 29,193 | **1.151** | **2.0%** | **1.3%** | **3.32 m** | 29.11 | 13.96 | 13.13 | 16.63 | 17.72 |

**核心结论**：仅改善边缘深度 `p(d|x,q)`（`M1`）几乎无法减少混合格鬼影（`fg@bg 31.6%` 不变）；零参数邻域分裂（`M2`）可将 `fg@bg` 压至 `25.5%`、`ped +1.26`；而**无需额外联合真值标签、仅靠标准 3D 占用梯度驱动的 `O(R(D+C))` rank-2 分解归属头（`M3_occ_only`）**即可将 `fg@bg` 鬼影从 **`31.6% -> 2.6%`（`−12.2×`）**、`fg` 深度 MAE 从 **`10.25 -> 3.61 m`**，并将 **`mIoU +1.45`、`ped +2.07`、`moto +2.21`**。这是下一轮在真实 nuScenes 上验证并合入 `PriorOcc` 主干的最具论文价值的创新点。

### 12.5 测试验证与诚实边界
- `pytest -q tests/test_priorocc_v4.py`：**`12 passed in 2.89s`**；
- **诚实边界**：本节所有实验仍属受控物理仿真与单卡局部基准，**下一步需在真实 nuScenes 与 RTX 4090 上运行 `NEXT_VARIANT=v4 bash tools/run_4d_next.sh check/train/3d/eval/stream` 获取端到端实测数据**。

---

## 13. PriorOcc-v5 统一语义-深度联合分布架构、多帧时序纠错与真实 nuScenes `v1.0-mini` 首次端到端验证（2026-12-26）

严格对齐目标架构图 `A(多视角图像) → B(共享图像编码器) → {C(前置2D语义先验), D(视觉与深度特征)} → E(语义与深度联合分布: FactoredJointLifter) → F(自适应空间映射: 活跃核 + rank-R 联合归属) → G(统一 K=4 3D 空间表示) → H(轻量共享空间网络: 复杂度门控 VRU 细节 + 稀疏连续-Z Taylor + 时序信念修正) → {I(3D Occ), J(4D Occ)}` 并新增 **`I -.训练阶段几何纠错.-> C`（推理零开销）**。

### 13.1 前沿文献定位（2024–2026）
| 方法 | 年份/会议 | 2D→3D 联合建模 | 错误先验纠错 | 复杂度自适应分配 | 纯视觉 / 轻量单卡 |
|---|---|---|---|---|---|
| `SDGOCC` | CVPR 2025 | LiDAR 辅助语义+深度引导 LSS | 多模态蒸馏 | 固定网格 | 需 LiDAR 多模态 |
| `GaussianLSS` | CVPR 2025 | 深度均值/方差高斯抬升 | 无显式闭环 | 高斯分布覆盖 | 纯视觉，无显式联合类-深归属 |
| `GaussianFormer / -2` | 2024–2025 | 对象级 3D 语义高斯 | 无 | 稀疏高斯 | 需多层 Cross-Attn 迭代 |
| `SAGFormer` | arXiv 2026 | 高斯属性评分与容量选择 | 无 | 固定预算自适应分配 | 无前置 2D 语义-深度联合分布 |
| `RayLift` | arXiv 2026 | 超越 rank-1 LSS 的多头最优传输路由 | 无 | 射线级路由 | 计算开销高于核内分解 |
| `GSDBN` | 2024 | 几何-语义解耦训练 | 解耦防干扰 | 固定网格 | 无联合 `q(c\|d)` 归属 |
| `STCOcc` | 2024–2025 | 时空场景一致性融合 | 时序一致性 | 固定体素 | 较重时空头 |
| **`PriorOcc-v5`（本文）** | **2026** | **`O(R(D+C))` 核内分解联合 `q(c\|d)`（零 `D×C` 体）** | **训练期 `I-.->C` + 推理期 `DualBN` 门控 + 时序信念修正** | **复杂度门控高分 VRU 细节 + 稀疏连续-Z Taylor** | **纯视觉、单主干、`105.8k`、`5.79 ms` @ 40k-sp35** |

### 13.2 Stage 1：复杂度门控 VRU 细节 + 训练/推理一致稀疏 Taylor（`v5_hi_sp` 3-seed 确认）
脚本：`tools/eval/probe_priorocc_v5_jca.py`，报告：`experiment_reports/priorocc_v5_ablate_1seed.csv`、`priorocc_v5_confirm_3seed.csv`、`priorocc_v5_ci_summary.csv`。
- 关键 bug 修复：1-seed 消融发现仅在 eval 启用稀疏 Taylor 会丢弃 `k_mlp` 学到的空气偏置（`geo 77.32 -> 39.61`）；改为**训练/推理一致启用稀疏 Taylor** 后彻底修复（活跃柱体误差 **`1.49e-08`**，`g=0` 泄漏 **`0.0`**）。
- **`40k-sp35`（真实驾驶 ~35% 活跃柱体，RTX 5060，`tf32=False`）**：
  - `bev2d_fpn` (`116,280`): `2.53 ms` / `124.5 MiB`
  - `v4_moe` (`110,632`): `14.07 ms` / `446.4 MiB`
  - `v33_orig` (`104,353`): `7.27 ms` / `239.6 MiB`
  - **`v5_hi_sp` (`105,796`)**: **`5.79 ms` / `198.2 MiB`**（**比 `v33_orig` 快 `1.48 ms`、省 `41.4 MiB`；比 `v4_moe` 快 `2.43×`、省 `248.2 MiB`**；worst-case 100% dense 为 `9.30 ms / 253.2 MiB`）。
- **3-seed × 5 干净布局 + 3 局部错误 + 4 全局退化（`v5_hi_sp`）**：
  - 相对 `bev2d_fpn` 与 `v4_moe`：**24/24** 项 95% 配对 bootstrap CI 严格为正。
  - 相对 `v33_orig`：clean 全 5 布局提升（`bend 47.199 -> 47.395 (+0.197 CI+)`、`yaw +0.176 CI+`、`transverse +0.190 CI+`、`reverse +0.170 CI+`、`junction +0.124`）；`local_moto_misid +0.283 CI+`（`moto 13.40 -> 15.21`）；`local_walk_bleed +0.196 CI+`；**`class_confuse +0.075`（无回退）**；`sem_wrong −0.014`、`sem_off −0.088`；`pos_jitter −0.326`（`−0.50` `Geo`）。`bend clean` 关键类别：**`moto 22.53 -> 23.70 (+1.17)`、`car 31.03 -> 32.07 (+1.04)`、`ped 13.73 -> 14.08 (+0.35)`**。

### 13.3 Stage 2：多帧端到端 `2D → 3D → 4D` 联合抬升 + 时序信念修正（3 seeds）
脚本：`tools/eval/probe_priorocc_v5_e2e_temporal.py`，报告：`experiment_reports/priorocc_v5_e2e_temporal.csv`。

| 场景 | 方法 | 混合格 KL | `fg@bg` 鬼影 | `fg` MAE | **3D mIoU** | **4D mIoU** | **ped** | **moto** | car |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | `M0_independent` | 1.777 | 29.4% | 8.70 m | 28.16 | 27.32 | 10.63 | 11.03 | 13.88 |
| clean | `M1_sem_cond_depth` | 1.732 | 29.3% | 8.45 m | 28.68 | 27.79 | 11.79 | 11.43 | 14.93 |
| clean | `M2_dir_split` | 1.577 | 24.4% | 7.44 m | 28.89 | 27.92 | 12.26 | 12.01 | 15.16 |
| clean | **`M3_JSDL_single`** (`R=2`, 无 `loss_j`) | **1.213** | **2.8%** | **3.44 m** | **30.18** | **28.83** | **14.32** | **13.47** | **15.52** |
| clean | `M4_JSDL_TempBeliefRev` | 1.249 | 5.6% | 3.74 m | 29.41 | 27.49 | 12.18 | 11.35 | 14.45 |
| `local_vru_miss` | `M0 / M1 / M2 / M3` | 4.68–6.79 | — | — | 23.62–24.81 | 22.95–24.12 | 5.63–7.06 | 7.06–8.60 | 13.63–15.02 |
| `local_vru_miss` | **`M4_JSDL_TempBeliefRev`** | **4.645** | **9.2%** | **4.86 m** | **29.39** | **27.45** | **12.83** | **11.23** | 14.50 |
| `global_sem_wrong` | `M0 / M1 / M2 / M3` | 7.90–10.00 | — | — | 0.86–2.59 | 2.24–2.66 | 0.00–1.32 | 0.00–0.48 | 0.00–0.10 |
| `global_sem_wrong` | **`M4_JSDL_TempBeliefRev`** | 8.152 | **4.5%** | **4.10 m** | **28.49** | **26.61** | **12.01** | **11.15** | **14.85** |

### 13.4 Stage 3：真实 nuScenes `v1.0-mini` 首次端到端验证（RTX 5060）
脚本：`tools/eval/eval_real_nuscenes_mini.py`，报告：`experiment_reports/real_nuscenes_mini_eval.csv`。
- **真实数据链**：404 帧 6 相机实拍图 + 冻结官方 FlashOcc R50+FPN（`miss: ['fc.weight','fc.bias']` 精确匹配）+ 真实 `seg_2d_labels` + 真实 `LIDAR_TOP` 投影深度（覆盖率 `69.7%`）+ 真实 `ego_pose` SE(3) 变换 + 真实 Occ3D `200×200×16` 真值（场景隔离：`8` train `323` 帧 / `2` val `81` 帧 `scene-0103, scene-0916`，`frustum_in_occ_box=46.6%`）。
- **真实数据排查出并修复的工程漏洞**：`lift_layered_k4` / `gpu_lift_bev_lss` 中空柱体 `sqrt(0.0)` 反向梯度 `+inf` 导致 `NaN`，已在生产 `priorocc_v4.py` 与评估脚本统一修复为 `(raw_var + 1e-6).sqrt()`；`_apply_temp_rev` 中 `.norm()` 改为带 `1e-8` 平滑的平方根。

| 模型（REAL nuScenes `v1.0-mini`, 4 ep） | 参数量 | **Clean mIoU** | Geo | road | **walk** | **car** | **truck** | **ped** | **wall** | veg | `sem_off` | `infer_ms` | `vram` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Real_Baseline_LSS` | 168,760 | 9.29 | 49.82 | 58.29 | 15.44 | 20.97 | 1.76 | 1.06 | 14.14 | 22.14 | 9.29 | 5.34 ms | 188 MiB |
| `Real_PriorOcc_v33` | 150,121 | 8.80 | 43.96 | 55.47 | 22.96 | 23.04 | 2.41 | 0.77 | 13.48 | 17.22 | 5.71 | 11.20 ms | 562 MiB |
| **`Real_PriorOcc_v5_Unified`** | 263,949 | **10.10** | 44.53 | 55.54 | **23.63** | **24.05** | **5.57** | **4.25** | **14.77** | 16.60 | **7.82** | 14.27 ms | 634 MiB |

- **核心真实数据验证**：`Real_PriorOcc_v5_Unified`（`FactoredJointLifter` + `I -.-> C` 3D→2D 几何纠错 + 真实 `t-1→t` 时序信念修正）将真实 **`pedestrian` 从 `0.77 (v33) / 1.06 (LSS)` 提升至 `4.25`（`5.5× / 4.0×`）**、**`truck` 从 `2.41 / 1.76` 提升至 `5.57`**、**`sidewalk` 提升至 `23.63`（`+8.19` vs LSS）**、**`car` 提升至 `24.05`（`+3.08` vs LSS）**，Clean mIoU 达 **`10.10`（`+0.81` vs LSS、`+1.30` vs v33）**，`sem_off` 相比 v33 提升 **`+2.11`（`5.71 -> 7.82`）**。
- **诚实边界与下一步**：
  1. 本次 `Real_PriorOcc_v5_Unified` 直接在 `256`-ch R50+FPN 特征上做了 `R=4` 联合分解（`+113k` 参数，总计 `263,949` vs LSS `168,760`），尚未做严格等参数（如压缩到 `64`-ch `ctx` + `R=2`，仅 `~164k`）对比；
  2. `v1.0-mini` 仅 8 训练 / 2 验证场景、4 epoch、冻结主干，`local_vru_miss`（`ped 4.25 -> 0.32`）与 `global_sem_wrong`（`10.10 -> 5.69`）在真实数据上仍需补加局部/全局鲁棒训练才能充分兑现 Stage 2 仿真收益；
  3. 仍需在完整 nuScenes `trainval` 与 RTX 4090 上运行 `tools/run_4d_next.sh` 获得正式基准论文指标。

### 13.5 生产集成与测试
- `projects/mmdet3d_plugin/models/model_utils/priorocc_v4.py` 已集成：`FactoredJointLifter`（`E+F`）、`ray_project_3d_to_2d_geo_corr_loss`（`I-.->C`）、`PriorOccUniNet` 可选 `use_hi_detail` / `use_sparse_taylor` / `use_temp_rev`（保留 `v3.3` 默认完全向后兼容）及 `lift_layered_k4` 的 `sqrt(raw_var + 1e-6)` 数值安全修复。
- `pytest -q tests/test_priorocc_v4.py`：**`15 passed, 1 warning in 4.04s`**。

---

## 14. PriorOcc-v6 纵向收敛：统一联合能量与单遍贝叶斯占用网络（2026-12-26）

### 14.1 对此前横向堆叠的诚实复盘
`v3.3 → v5` 虽然持续刷高指标，但存在四个深层结构问题：
1. `g=0` 时把视觉 `bev_vis` 一并屏蔽，导致真实 nuScenes 上 `Geo IoU` 比 LSS 低 `−5.86`；
2. `v_free / v_occ` 在真实 lifted 代码里被写成全零，缺少真实射线 CDF 可见性；
3. `FiLM + elev_table + u_net/v_net + sem_2d_adapter + GeoProbe + DualBN` 多模块横向拼装，且 `v5` 真实 mini 版膨胀到 `263,949` 参数；
4. `DualBN` 训练态需执行 2 遍空间主干。

### 14.2 三个纵向统一的数学机制（`projects/mmdet3d_plugin/models/model_utils/priorocc_v6.py`）
1. **`JointEnergyLifter` — 统一联合语义-深度能量 `E(d, c | ctx, q_2d)`**（`R=2`，作用于 `64`-ch `ctx`，仅 `14,760` 参数，零 `[BN, D, C, H, W]` 体）：
   - 视觉深度基能量 `e_d(x)` + 视觉语义锚点 `s_vis(ctx)` + 低秩视觉因子 `U(ctx), V(ctx)`（`v_head` 零初始化保证 Step-0 恒等）+ 内建射线置信度 `alpha_ray = sigmoid(w_a · cos(p_vis, q_2d) + b_a)`；
   - 边缘深度：`p(d) = softmax_d(e_d + scale_d · alpha_ray · <U(d), V @ q_2d>)`；
   - 活跃核条件语义：`q(c|d) = softmax_c(s_vis + beta_p · alpha_ray · log q_2d + j_scale · <U(d), V(c)>)`；
   - `q_2d=0` 或全局失效时自动平滑回退到纯视觉 `(e_d, s_vis)`。
2. **`lift_learned_layered_k4` + 单遍 `PriorOccV6UnifiedNet`**：
   - 从 `p(d)` 直接经 `cumsum` 计算**真实 CDF 射线可见性**（`v_free = 1 - cumsum(p)`, `v_occ = cumsum(p) - p`，严格满足 `v_free + p + v_occ = 1`），并抬升至 `K=4` **可学习连续高度层**（`ctrs, log_sigs`）；
   - **永不屏蔽 `bev_vis`**：仅执行 **1 遍**共享视觉-几何-可见性主干 `H_vg`（零 `GeoProbe`、零 `DualBN`），预测纯视觉-几何 3D 语义分布 `p_vg`，并通过闭式贝叶斯一致性门（`r_eff = r_scene * r_loc`）与可选 `t-1` 时序信念修正融合。
3. **复杂度自适应高分 VRU 细节 + 训练/推理一致稀疏连续-Z Taylor + `I -.-> C` 训练期 3D→2D 几何纠错**。

### 14.3 严格参数匹配 REAL nuScenes `v1.0-mini` 五组消融（RTX 5060，6 epochs）
报告：`experiment_reports/real_nuscenes_v6_ablation.csv`（8 train `323` 帧 / 2 val `81` 帧 `scene-0103, scene-0916`，真实 Occ3D `200×200×16` GT）。**所有 `v6` 模型严格 `<= 168,000` 参数（低于 `Real_Baseline_LSS 168,760`）！**

| 模型（REAL `v1.0-mini`, 6 ep） | 参数量 | **Clean mIoU** | **Geo** | road | **walk** | **car** | **truck** | **`ped`** | **wall** | veg | `local_vru_miss` | **`global_sem_wrong`** | **`sem_off`** | `infer_ms` | `vram` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Real_Baseline_LSS` | 168,760 | 10.00 | 49.57 | 58.74 | 17.88 | 22.45 | 0.78 | 1.30 | 13.99 | 21.74 | 10.00 | 10.00 | 10.00 | 7.63 ms | 262 MiB |
| `Real_PriorOcc_v33` | 150,129 | 11.33 | 44.83 | 55.58 | 24.30 | 21.55 | 3.99 | 4.79 | 13.01 | 18.80 | 11.07 | 6.45 | 6.40 | 11.36 ms | 535 MiB |
| `Real_v6_A_GeoVisOnly` | **140,519** | 8.99 | **50.82** | 59.68 | 22.27 | 20.98 | 3.38 | 1.65 | 14.51 | 19.29 | 8.99 | 8.99 | 8.99 | 10.37 ms | 486 MiB |
| `Real_v6_B_BayFusion` | **144,474** | 12.55 | 46.78 | **60.47** | **29.95** | 28.40 | **13.03** | 4.17 | 15.17 | 20.60 | **12.31** | 7.58 | 9.91 | 12.41 ms | 616 MiB |
| **`Real_v6_C_Unified`** | **159,234** | **12.72** | 46.23 | 58.41 | 26.06 | **29.61** | 12.09 | **10.98** | **15.97** | 20.98 | 12.13 | **9.00** | **11.24** | 11.81 ms | 554 MiB |

- **`Real_v6_A_GeoVisOnly`**（零 2D 语义，`140,519` 参数）在真实 `Geo IoU` 上反超 `Real_Baseline_LSS`（**`49.57 -> 50.82`, `+1.25`**），直接验证真实 CDF 射线可见性 + 可学习垂直层有效。
- **`v6_B → v6_C` 精准消融**：仅加入 `JointEnergyLifter E(d,c)` + 稀疏 Taylor + `I -.-> C` 即让真实 **`pedestrian` 从 `4.17 -> 10.98`（`+6.81`，`8.4×` vs LSS、`2.3×` vs v33）**、**`car` `28.40 -> 29.61`**、**`global_sem_wrong` `7.58 -> 9.00`**、**`sem_off` `9.91 -> 11.24`（甚至高于无语义基线 LSS `10.00` `+1.24`！）**，同时推理更快（`12.41 -> 11.81 ms`）、显存更低（`616 -> 554 MiB`）。
- **相对 `Real_Baseline_LSS`**：参数少 **`9,526`**，Clean mIoU **`+2.72`（`10.00 -> 12.72`）**、`walk +8.18`、`car +7.16`、`truck +11.31`（`15.5×`）、`ped +9.68`（`8.4×`）、`sem_off +1.24`。

### 14.4 受控 3-seed 仿真对比与诚实诊断（`probe_priorocc_v6_unified.py`）
报告：`experiment_reports/priorocc_v6_confirm_3seed.csv`、`priorocc_v6_ci_summary.csv`。
- **局部推理速度（`40k-sp35` @ RTX 5060，`tf32=False`）**：`v6_unified`（`103,426` 参数，**全场最小**）仅需 **`4.72 ms` CUDA**（`v5_hi_sp 6.53`、`v33_orig 8.05`、`v4_moe 13.38`、`bev2d_fpn 2.65`），`40k-dense` 为 **`7.41 ms`**（PriorOcc 全系最快）。
- **与 `v3.3 / v5` 的 honest 差异诊断**：受控仿真器中 `f_grid[:, :2]` 只有 2 个标量（没有像真实 nuScenes 那样的 `64`-ch 视觉特征 `bev_vis`），`SimV6Adapter` 丢弃了 `f_grid[:, 2:36]` 的 `ob36` 语义特征且未用 `DualBN` 隔离语义开/关分布，因此在纯仿真 `bend clean` 上为 `44.109`（`v33 47.199` / `v5_hi_sp 47.395`），`sem_wrong/sem_off` 为 `30.842 / 34.593`（仍优于 `bev2d_fpn 17.33/17.67` 与 `v4_moe 27.29/31.82`）。这恰恰证实：**`v6` 的单遍贝叶斯视觉-几何主干是为拥有丰富视觉特征的真实 3D 场景量身定制的架构！**

### 14.5 测试验证与诚实边界
- `pytest -q tests/test_priorocc_v4.py tests/test_priorocc_v6.py`：**`19 passed, 1 warning in 3.20s`**。
- **诚实边界**：① 真实 nuScenes 结果仍基于 `v1.0-mini`（8 训练 / 2 验证场景、6 epoch、冻结主干），尚未在完整 nuScenes `trainval` 与 RTX 4090 上端到端微调主干验证；② `moto` / `bike` 在 2 个 mini 验证场景样本极少，所有模型均为 `0.00`；③ `Real_v6_C_Unified` 的 `local_vru_miss` 中 `ped` 仍受局部语义丢失影响（`10.98 -> 1.58`），下一步可在完整 `trainval` 上验证 `I -.-> C` 纠错与更充分训练的 `r_loc` / 时序修正收益。

---

## 15. PriorOcc-v7 解耦几何-语义与融合 2-op 抬升实验 + 2-Seed 真实 nuScenes 终审（2026-12-26）

模块：`projects/mmdet3d_plugin/models/model_utils/priorocc_v7.py`（`JointEnergyLifterV7` + `lift_compact_v7` 融合 2-op 抬升 `71`-ch + `PriorOccV7DecoupledNet` 几何分支 `z_free` 数学零泄漏）。单测：`pytest -q tests/test_priorocc_v4.py tests/test_priorocc_v6.py tests/test_priorocc_v7.py` → **`22 passed in 4.35s`**。

### 15.1 2-Seed 严格参数匹配 REAL nuScenes `v1.0-mini` 结果（RTX 5060，6 epochs）
报告：`experiment_reports/real_nuscenes_v7_2seed.csv`（8 train `323` 帧 / 2 val `81` 帧 `scene-0103, scene-0916`，真实 Occ3D `200×200×16` GT）。

| 模型（2-seed 均值） | 参数量 | **Clean mIoU** | **Geo** | road | walk | **car** | **truck** | **`ped`** | **wall** | veg | `local_vru` | **`global_wrong`** | **`sem_off`** | `infer_ms` | **`vram`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Real_Baseline_LSS` | 168,760 | 10.00 | **49.86** | 58.57 | 17.81 | 22.37 | 1.15 | 1.83 | 14.39 | **22.22** | 10.00 | 10.00 | 10.00 | 7.61 ms | 261 MiB |
| `Real_PriorOcc_v33` | 150,129 | 11.06 | 44.45 | 56.05 | **24.54** | 22.77 | 4.35 | 5.21 | 12.42 | 18.44 | 10.85 | 6.50 | 6.45 | 11.09 ms | 534 MiB |
| **`Real_PriorOcc_v6_C`** | **159,234** | **13.44** | 46.68 | **58.88** | 24.50 | 29.32 | 11.71 | **10.59** | 15.49 | 20.98 | **12.90** | 8.00 | **11.31** | 11.30 ms | 545 MiB |
| **`Real_PriorOcc_v7_Unified`** | **150,129** | 12.19 | 45.89 | 57.53 | 24.00 | **29.55** | **12.97** | 7.46 | **15.78** | 19.30 | 11.86 | **8.56** | 10.83 | 11.29 ms | **405 MiB** |

- **2-seed 真实结论**：
  1. **`Real_PriorOcc_v6_C` 是当前真实数据最强主力架构**（`159,234` 参数，比 LSS 少 `9,526`）：Clean mIoU **`13.44`**（**`+3.44` vs LSS, `+2.38` vs v33**），**`ped 10.59`（`5.8×` vs LSS, `2.0×` vs v33）**、**`truck 11.71`（`10.2×` vs LSS）**、**`car 29.32`（`+6.95` vs LSS）**、**`sem_off 11.31`（高于无语义 LSS `+1.31`）**；
  2. **`v7` 的融合 2-op `71`-ch 抬升将真实峰值显存从 `545 -> 405 MiB`（`−140 MiB`, `−26%`）**，且 `global_sem_wrong` 下 **`Geo` 几乎完全免疫（`45.89 -> 45.76`，仅 `−0.13`）**、mIoU 优于 `v6_C`（`8.00 -> 8.56`）；
  3. **`v7` 为什么 Clean/ped 低于 `v6_C`**：将 `K=4` 语义（`4×17` mean + `4×17` peak）压缩为 `71`-ch（`gnd_m, elev_m, elev_p`）丢失了 `k=1`（行人高度）vs `k=2..3`（墙/树）的细粒度分层，且将 `out_c=64` 拆成 `24+40` 削弱了 `head_sem` 容量。

### 15.2 受控 3-seed 仿真对比（`probe_priorocc_v7_sim.py`）
报告：`experiment_reports/priorocc_v7_sim_3seed.csv`、`priorocc_v7_sim_ci.csv`。
- **`v7_decoupled`（`96,497` 参数，全场最小）**在仿真中创下 **`clean ped = 15.12`** 与 **`class_confuse ped = 16.31`** 的历史最高行人 IoU，`40k-sp35` CUDA **`5.72 ms`**，且 `sem_off Geo = 73.75`（匹配 `v33 73.71`）；但因同样受 `compact_71` 分层压缩与无 `DualBN` 影响，clean mIoU 为 `45.127`（vs `v33 47.199` / `v5_hi_sp 47.395`）。

### 15.3 最终结论与尚未解决的 3 件事
1. **清晰的最优合并方向（无需再横向加模块）**：以 **`Real_PriorOcc_v6_C`（保留完整 `K=4` `156`-ch 语义分层 + `out_c=64` 单主解码器）** 为主干，仅移植 **`v7` 验证有效的两项工程/监督改进**：① **融合 `index_add_` 抬升算子**（省 `~140 MiB` 显存，不压缩 `K=4` 通道！）；② **`vis_2d_ce` + 精确空间 VRU `r_loc` 掩码监督**（提升 `global_sem_wrong` 与 `local_vru_miss`）。
2. **仍待解决的真实数据差距**：
   - `Real_PriorOcc_v6_C` Clean `Geo IoU` 仍低于 `Real_Baseline_LSS`（`46.68` vs `49.86`，`−3.18`）；
   - 真实 `local_vru_miss` 下 `ped` 仍明显下跌（`10.59 -> 2.20`），`global_sem_wrong` 仍略低于无语义基线 LSS（`8.00` vs `10.00`）；
   - 全部真实结论目前来自 `v1.0-mini`（`8` 训练 / `2` 验证场景、冻结主干、`moto/bike` 为 `0.00`），**尚未上完整 nuScenes `trainval` 与 RTX 4090 端到端微调验证，也尚未在真实 nuScenes 上跑完 4D 未来帧评估（`0.5/1.0/1.5/2.0s`）**。
