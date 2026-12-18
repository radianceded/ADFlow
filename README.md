# ADFlow
Anchor-based Dual Flow Matching for Efficient Autonomous Driving Planning

本仓库记录 ADFlow 轨迹规划研究以及轨迹预测、蒸馏和低速控制实验。最新实验日期为 **2026 年 12 月 18 日**。

## 报告和下载

| 材料 | 内容 |
| --- | --- |
| [第二季度实验记录](reports/2026-12/second-quarter.md) | LED、MoFlow 和 Apollo 离线跟踪基线 |
| [第三季度阶段检查预稿](reports/2027-02/third-quarter-draft.md) | 2026 年 12 月完成的预实验与 2027 年 2 月底拟复核事项 |
| [实验附录 PDF](reports/experiments.pdf) | 训练曲线、SDD 轨迹示例、控制误差曲线 |
| [实验说明](experiments/README.md) | 数据来源、配置、复测步骤和限制 |
| [下载实验资料](https://github.com/radianceded/ADFlow/releases/tag/experiments-2026-12-18) | 报告、代码、逐次记录及模型检查点 |

## 主要结果

- **ADFlow**　在 NAVSIM v1 navtest 的 12,146 个场景上，仅用自车历史和驾驶指令的轻量规划头取得一步 PDMS 63.75，原始锚点为 61.58，XY 回归为 65.00。结果为三个种子的均值。未复现完整视觉感知模型。[规划头指标](experiments/navsim/metrics.csv)
- **MoFlow**　在 SDD 上，学生追加训练后，4.8 秒最小平均位移误差从 10.573 降至 9.167 像素，教师为 7.572 像素。误差取 20 条候选中的最小值。[预测误差](experiments/results/summary.csv)
- **低速跟踪**　在 1.2 米/秒的离线弯道实验中，保留仿真车辆当前航向后，平均绝对横向误差从 0.647 米降至 0.264 米。改动后 66.0% 的求解超过 100 毫秒，尚需在线验证。[控制统计](experiments/results/control.csv)

![弯道上的参考轨迹、跟踪轨迹与横向误差](experiments/results/MPC.png)

## 复核结果

在仓库根目录用 Python 3.11 运行以下命令。只需标准库，无需 GPU。

```bash
python verify.py
```

脚本从 120 条分时长推理记录复算 40 行均值和样本标准差，核对 24 组控制结果、12 批蒸馏样本计数及 24 次 LED 参数更新。

LED 的 MUSA 对照、Diffusion Planner 的 Val14 双模式闭环、Apollo 在线联调和目标小车实测参数仍待补充。
