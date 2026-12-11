# A2 Watch Your Step

本分支唯一的 A2 训练路线为 `watch_your_step`。第 175 轮 full 权重仅用于初始化和适配教师；学生 actor 只读取四足未来落脚点及对应的 **4 × 7 × 7 局部高程**，critic 在训练时可读取整图。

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

本机源文件为 `weights/watch_your_step/full175.pt`，权重不随 Git 上传。正式日志与检查点写入 `logs/watch_your_step/run/`。迁移后的技能表现必须重新评估，不能沿用 full175 的成绩。评估硬额度为 5,000 万物理样本；当前完整计划的最坏情况超出此额度，耗尽时停止并记录未通过，不自动扩额。

基础仿真来自 Unitree RL Mjlab，依赖 `mjlab==1.2.0`、`mujoco-warp==3.5.0`。旧 R4、Recovery、D3/full 的训练入口、课程实现和旧权重已从此工作树移除；Git 历史及 `logs/codex_changes.md` 保留。
