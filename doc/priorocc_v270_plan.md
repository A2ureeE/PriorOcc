# v27.0 回到原四个开发场景复核

[v26.4](priorocc_v264_results.md)使用六个场景轮流留出整份日志。[更早的旧四景重放](priorocc_v263_replay.md)只换视觉分配，没有重新拟合时间头。现在让各前端都在六景完整训练，再把每个传到同样的 162 帧、138 个完整时序起点，核对改善能否保留。开发景已经反复查看过。两套评估分开报告，禁止横向比较绝对分数。

## 预先选择的主对照

- same-original-self 为原学生和完整深度几何。核对 v24.5 读出复现。blind-original-self 检验同一语义分支下近远外观分配的增益。same-original-center 检验提前读取金字塔并平衡训练。[组合](priorocc_v264_results.md) blind-original-center 是主候选。center 和 presence 另用一个不同的语义初始化与采样，时间头始终两个种子。
- matched 和错位类别的邻居选择使用 coupled 和 shuffle。二者与直接分配共用相同语义提示路径。再比较反查时 center、presence、density、merge，和只在类内调整损失的对齐老师、错位老师。每项训练预测均不读取额外的在线教师。
- 重点核对原来的薄弱人群。行人、自行车、摩托车分列当前、未来四步和两秒，查看 TP、FP 的变化与去掉单景的影响。挂车单列。不能只以少数场景的一项收益改写已有的判断。

前置语义的六景全量训练完成后固定末轮，不挑开发集最佳轮次。测试前已经从六路 RGB 重算完整开发景共享层，最后的金字塔结果与原图像缓存逐元素相同。早期选择的先验只涉及额外读取同一网络的中间输出。图像与空间网络仍冻结。测量训练和推理效率时需要另走原始 RGB 输入。

[前置训练](../tools/eval/train_v270.py) · [训练记录](../experiment_reports/v270_prior.json) · [共享层导出](../tools/eval/taps_v270.py) · [一致性](../experiment_reports/v270_pyramid.json) · [完整开发回放](../tools/eval/dev_v270.py)
