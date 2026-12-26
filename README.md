# A2 Watch Your Step

## 任务目标

让 A2 根据未来落脚点附近的地形，在平地、起伏路面和碎石上跟随速度指令，并完成上楼、正向或倒退下楼、平台衔接与停车。部署时，策略只需四足附近的局部高程，无需读取整张高度图。

## 技术路线

用冻结的 full175 教师采集接触轨迹，训练落脚点预测模型（FPM）。FPM 为每只脚预测下一次落地的平面位置。学生 Actor 将这四个位置及对应的 4 × 7 × 7 局部高程与本体状态、五帧历史观测和路线误差融合。训练时 Critic 还可读取整张高度图和特权状态。

```text
               已完成 · full175 教师采样
                           │
                           ↓
                已完成 · 四足落脚点预测
                           │
              ┌────────────┴────────────┐
              ↓                         ↓
      Actor 读取局部高程         Critic 可读取整图
              │                         │
              └────────────┬────────────┘
                           ↓
                  学生适配与 PPO 课程
                           │
                           ↓
               已开展 · 平地、起伏与碎石
                           │
                           ↓
             当前 · 第 4 课上楼（已中断）
                           │
                           ↓
           计划 · 40 级上楼、正向与倒退下楼
                           │
                           ↓
             计划 · 平台贯通路线与原路返回
                           │
                           ↓
                 计划 · 全课程独立验收
                           │
                           ↓
                通过后导出 Actor 和 FPM
```

**进度快照（2026-12-23）**　`logs/watch_your_step/ppo_core_v11_level4_cuda1/latest.json` 记录了第 2500 轮检查点，最近评估到第 2450 轮。该次运行中断时仍在第 4 课（10 级和 20 级上楼），尚未完成全部 12 课。第 2500 轮的训练记录不能作为验收成绩。

**验收条件**　[课程实现](src/tasks/velocity/watch_your_step/curriculum.py)要求开发评估每组至少通过 10/20，当前课平均通过率至少 85%，复习组至少 92%。连续两次达标可晋级。非末课在满足这些条件、各组至少通过 14/20 且总通过率达到 95% 时，可一次晋级。末课通过后仍须单独完成最终评估。

## 资料与运行入口

- [技术方案、课程、奖励与验收](docs/watch_your_step.md)
- [固定官方参考及 MIT 许可证](src/tasks/velocity/watch_your_step/vendor/provenance.json)
- [源权重身份](weights/watch_your_step/source.json)
- [历史费用摘要](weights/watch_your_step/source_evidence/historical_accounting.json)

```bash
# CPU 检查源权重迁移与预算
~/miniconda3/envs/a2/bin/python scripts/train_watch_your_step.py --mode check

# GPU 1、8096 环境、48 步/轮；已有 latest.json 时恢复
bash scripts/run_watch_your_step.sh

# 独立工程冒烟测试，不作为课程通过证据
OMP_NUM_THREADS=2 MUJOCO_GL=egl ~/miniconda3/envs/a2/bin/python scripts/smoke_watch_your_step.py
```

本机源文件为 `weights/watch_your_step/full175.pt`，权重不随 Git 上传。默认日志与检查点写入 `logs/watch_your_step/run/`，指定 `--output` 时写入对应运行目录。迁移后的技能表现必须重新评估，不能沿用 full175 的成绩。评估硬额度为 5,000 万物理样本；当前完整计划的最坏情况超出此额度，耗尽时停止并记录未通过，不自动扩额。

基础仿真来自 Unitree RL Mjlab，依赖 `mjlab==1.2.0`、`mujoco-warp==3.5.0`。旧 R4、Recovery、D3/full 的训练入口、课程实现和旧权重已从此工作树移除；Git 历史及 `logs/codex_changes.md` 保留。
