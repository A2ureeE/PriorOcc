# v33.9 检查时间适配能否保住位置学习的增益

完全复用 [v33.5](priorocc_v335_results.md) 拟合与核验流程。保留 v33.7 全部五组，连同相同起点重新读原始图像建立自己的历史。每组重新学习相同的 156 个参数，用相同训练样本与总预算。旧时间头也在同一次独立回放中评分。比较四个开发场景、弱势交通参与者和挂车影响。

```bash
python -B tools/eval/compare_v335.py --source "$M1" --root "$NUS" --out experiment_reports/v339 --trials v337/direct v337/mean v337/prior v337/remote v337/only
```
