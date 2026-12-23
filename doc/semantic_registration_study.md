# PriorOcc 研究记录 · 先把类别边界和距离变化对齐

**结论**　最值得保留的发现是，语义类别可以预测正确，但投影时仍然放错位置。在独立的 80 个模拟场景中，相对错位时，利用深度分布校正语义比只锐化高 4.70 个 mIoU 百分点。输入原本对齐时，二者只差 0.03 个点，区间跨零。当前证据支持针对相对错位的鲁棒性改进，无法证明真实数据普遍涨点。

## 1. 本轮改了什么

上一轮 [格内投影](subcell_study.md) 已经尝试把同一图像格里的近车与远墙放在不同位置。那一步默认当前像素的类别分布和距离分布指向相同内容。如果相邻格里的墙占了本该属于行人的位置，分配越坚决，错误也可能越大。

这次在原有 2D 语义进入图像特征和深度网络后、升维前，重估每条射线携带的类别分布。观察哪儿的距离分布突然变化，再查看这附近的语义边界。根据整张图和局部区域的共同证据选择从哪里取类别。当前帧和两个历史帧使用同一条规则，每个相机独立估计。没有引入可学习参数、额外预测头或新的损失项。

[register 实验配置](../projects/configs/priorocc/priorocc-4d-next-register.py) 继承 subcell，保留 SGDM、原有 2D 前置注入、两次池化和高度修正。投影前的跨相机高度校准、类别与深度分配、末端高度修正、关键帧表面监督都读取同一份校正后的概率。图像侧原始融合和 SGDM 先运行一次，没有重跑图像主干。默认配置仍为 Next。

### 算法与限制

[实现](../projects/mmdet3d_plugin/models/model_utils/ray_coupling.py) 对每个横向和纵向相邻对分别计算深度变化和类别变化。深度有远近顺序，先取深度累积分布 $F$。类别编号只表示身份，直接使用类别概率 $q$。

$$
E_D(i,j)=\sum_d [F_i(d)-F_j(d)]^2,\qquad E_S(i,j)=\sum_c [q_i(c)-q_j(c)]^2.
$$

1. 在 3×3 候选偏移内，计算两组边界强度的中心化相关性，横纵方向取平均。用共同有效的内部区域避免环绕。整图相关与 17×17 邻域相关各占一半。局部相关用两次一维均值池化计算。
2. 中心偏移加 0.05，再乘 32 做 softmax。最高原始相关低于或等于 0.15 时保持原位置。九个权重合计为一，所有类别共享同一套权重。位置估计不反传梯度，重采样的语义概率可反传。原有深度权重仍可训练。
3. 对齐后决定边界是否需要恢复。设 $U=\sum_{i,c}q_{ic}(1-q_{ic})$，$G$ 为所有水平和垂直相邻类别向量平方差之和的一半。用 $\lambda=\mathrm{clip}(U/\max(G,10^{-6})-1,0,1)$ 衡量图内类别不确定性相对边界强度的大小。
4. 对每个类别，令 $m$ 为 3×3 局部均值。若 $q\ge m$，取 $r=2q-m$，否则取 $r=q^2/\max(m,10^{-12})$。最后对 $(1-\lambda)q+\lambda r$ 按类别归一化。两段在正数分界处的值和一阶导相同。保留低概率类别的梯度，避免直接截断小目标。

这些窗口、阈值和权重是模拟探索后的选择，尚未在真实摄像头上校准。$U/G$ 只能作为启发式估计，无法区分类别本身难分与成像模糊。深度和语义来自相关特征，二者同时预测错误时，边界一致也可能是错的。能校正的相对偏移每轴最大为一个特征格。相机外参、图像增广和特征坐标仍需正确。

## 2. 锁定方法后再测 80 个新场景

[独立结果](../experiment_reports/registration_independent.csv) 来自 48 个新训练场景和 80 个未参与筛选的测试场景。3 次初始化，每次训练 600 步。与[上一轮三维分类实验](occ_readout_study.md)共用模拟器和稀疏分类器。表中基线是上一轮 subcell，保留末端高度修正。每个对照单独重训。各组训练输入都含深度偏差、语义模糊和相机位置扰动，训练时没有额外的位移标签。

| 测试条件 | subcell | 仅锐化 | 本轮方法 | 相对 subcell | 相对仅锐化的 95% 区间 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 无额外错位 | 54.66 | 55.30 | 55.33 | +0.68 | +0.03 [−0.03, +0.10] |
| 语义整图随机平移 | 48.21 | 48.33 | 53.03 | +4.82 | +4.70 [+3.56, +5.91] |
| 语义在各处平滑变形 | 51.05 | 51.67 | 52.45 | +1.40 | +0.78 [+0.41, +1.21] |
| 深度和语义一起平移 | 51.03 | 51.54 | 51.46 | +0.43 | −0.09 [−0.20, +0.01] |

单位为九类模拟 mIoU 和百分点。每个条件重用同一批场景。平移在水平、垂直轴分别从 −1 至 +1 格均匀抽取。平滑变形由 2×3 位移网格双线性插值得到。最后一行故意让深度与语义共同偏离真实位置，用于检验相对校正的能力边界。

- 无额外错位时，行人 IoU 从 36.34 到 38.76，相比仅锐化的 37.97 多 0.79 个点，区间 [+0.48, +1.11]。摩托车 +1.17，植被 −0.60。二值占用 IoU 只增加 0.02。平均误填多 144 个，漏检少 137 个，已判占用位置的类别错误少 250 个。这个条件下的改进主要来自分类。
- 模拟输入由分离的深度和类别像素统计得到。测试只覆盖可见表面和已知空闲采样，未训练图像主干、完整占用头和时序网络。区间按成对场景重采样 2,048 次，固定已训练的分类器，不包含训练随机性或真实传感器的分布差异。没有做多重检验校正。
- 尚无 nuScenes、Occ3D 或真实 4D 预测精度。本轮的大幅提升发生在刻意破坏对齐的条件下，不能当作标准验证集的预期增益。

## 3. 做过哪些取舍

[清晰输入](../experiment_reports/registration_clean.csv) 使用 48 / 64 个训练和测试场景，3 次初始化、600 步。[带噪声输入](../experiment_reports/registration_stress.csv) 使用 64 / 96 个场景，5 次初始化、800 步。两批用于方案选择。clean 代表各自训练分布上没有额外位置扰动。所有对照共享目标体素、采样预算和种子。

| 条件 | 只做全图对齐与固定锐化 | 分区对齐与固定锐化 | 分区对齐不锐化 | 分区对齐与自适应锐化 |
| --- | ---: | ---: | ---: | ---: |
| 清晰，正常对齐 | −0.33 | −0.38 | −0.03 | −0.03 |
| 带噪声，正常对齐 | +0.48 | +0.57 | −0.14 | +0.58 |
| 带噪声，左右反向平移 | +0.75 | +4.09 | +3.46 | +4.09 |
| 带噪声，整图随机平移 | +5.39 | +5.42 | +4.64 | +5.42 |

各格均相对同协议的 subcell。固定锐化会伤害清晰输入，完全删除则损失部分带噪声收益，所以最终采用自适应强度。清晰输入的差值区间为 [−0.11, +0.07]，带噪声正常对齐的区间为 [+0.40, +0.74]。两组均不能证明相对单纯锐化在所有条件下有优势。测试时额外模糊原本清晰的输入也没有明显提升，差值 −0.08，区间 [−0.26, +0.09]。

CSV 名称与代码对应。subcell-register 只用整图位移并固定锐化，subcell-align 只用整图位移，subcell-sharpen 仅锐化。subcell-regional 使用局部和整图位移并固定锐化，subcell-spatial 只做分区对齐，subcell-adaptive 对应最终的 NEXT_VARIANT=register。对照中的 off 仅关闭末端高度修正。

## 4. 静止场景会不会凭空出现运动

[时序诊断](../tools/eval/probe_registration_history.py) 固定当前帧，只扰动过去两帧的语义位置。64 个新场景均静止。使用仓库的 SemanticTransport 初始权重，视觉输入只有射线质量与纵向坐标。保持同一个方法内的查询位置和原始匹配权重不变，防止丢掉困难匹配就得到更小的平均偏差。

| 历史帧扰动 | subcell 一秒历史位移变化 | 新方法一秒历史位移变化 | subcell 两秒提议变化 | 新方法两秒提议变化 |
| --- | ---: | ---: | ---: | ---: |
| 随机小数格平移 | 24.56 厘米 | 15.35 厘米 | 0.91 厘米 | 0.45 厘米 |
| 左右反向平移 | 26.12 厘米 | 18.06 厘米 | 1.08 厘米 | 0.78 厘米 |
| 随机八方向整格平移 | 35.00 厘米 | 4.67 厘米 | 1.45 厘米 | 0.07 厘米 |

[逐场景输出](../experiment_reports/registration_history.csv) 内长度单位为米。变化量指相对于三帧输入完全相同的结果，按每个方法自己的未扰动查询置信度加权，再跨场景取平均。两秒提议变化本来就小，无法据此推断真实行驶时的轨迹预测精度。

## 5. 开销、复现与真实数据判据

没有新增可训练参数。Mac CPU 单线程下 6 个相机、88 个深度档、17 类、16×44 特征图，随机输入、无梯度，预热 10 次后再测 30 次。单帧六相机自适应校正耗时中位数约 7.54 ms，整图位移加固定锐化约 1.83 ms。仅为算子计时，未测 4090 延时、显存和整网吞吐。区域版在局部重采样时需要处理九份邻域值，保留额外计算的前提是真实收益足够。

复现时在仓库根目录执行。训练用的模拟测试起点依次为 42000、47000、60000，时序诊断从 51000 开始。也可按方法拆分运行，汇总命令接受同协议的多份 npz。原始数组属于运行产物，只提交可复现代码和汇总。

```bash
set -e
p=tools/eval/probe_occ_readout.py
modes=(subcell subcell-align subcell-sharpen subcell-register subcell-regional subcell-spatial subcell-adaptive)
python "$p" --modes "${modes[@]}" --noise clean blur drift --train-start 40000 --train 48 --start 42000 --test 64 --steps 600 --seeds 3 --output work_dirs/clear.npz
python "$p" --modes "${modes[@]}" --noise clean shift jitter drift local bias --train-start 45000 --train 64 --start 47000 --test 96 --steps 800 --seeds 5 --perturbed --output work_dirs/stress.npz
python "$p" --modes subcell subcell-adaptive subcell-sharpen --noise clean drift warp shared --train-start 58000 --train 48 --start 60000 --test 80 --steps 600 --seeds 3 --perturbed --output work_dirs/independent.npz
for run in clear stress independent; do
  python "$p" --summarize "work_dirs/$run.npz" --output "work_dirs/$run.csv"
done
python tools/eval/probe_registration_history.py --output work_dirs/history.csv
python -m pytest -q tests
```

真实数据的第一项比较应使用同一组 subcell 权重和原始验证帧，分别通过 subcell、register 配置运行 3d。两个配置的权重布局一致。这样可以先检查真实预测中校正是否有帮助，不能用这个对照代替重训。之后用相同初始权重和预算分别训练，直接比较原始 Next、subcell 和 register，验证净收益。以下命令是保留给具备 CUDA、权重和数据的环境的复现入口，本轮未执行。

```bash
set -e
export NEXT_VARIANT=register
bash tools/run_4d_next.sh train
for mode in 3d 3d-reg-off 3d-reg-spatial 3d-reg-sharpen 3d-flat-prior eval eval-reg-off stream; do
  bash tools/run_4d_next.sh "$mode"
done
python tools/eval/check_4d.py --paired-3d \
  work_dirs/priorocc_4d_next-subcell/epoch_3_ema_3d_0.json \
  work_dirs/priorocc_4d_next-register/epoch_3_ema_3d_0.json
```

启动器中的 3d-reg-off 关闭校正，3d-reg-spatial 只做分区对齐，3d-reg-sharpen 仅锐化，3d-reg-align 只做整图对齐，3d-reg-regional 固定锐化强度。3d-flat-prior 从前置融合处抹去空间语义。当前 3D 主指标、行人、静态六类、占用边界和 0.5 至 2 秒未来表现要分别核对。若只在人工错位场景有收益，或标准输入上仅锐化即可达到相同效果，就保留为诊断实验，不替换默认训练方案。

### 相关工作范围

[ALOcc](https://arxiv.org/abs/2411.07725) 已研究自适应升维、深度去噪和语义一致性。[Calibrating LiDAR and Camera using Semantic Mutual information](https://arxiv.org/abs/2104.12023) 已使用语义信息做外参标定。本轮的具体假设是通过相机网络内部两组分布的边界相关性重采样前置先验，不需要额外的相机外参优化或推理时的 LiDAR 输入。现有检索不足以断言学术首创。
