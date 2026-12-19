# P4 楼梯步态微调

P4 从 P3 的 `flight/best.pt` 初始化。正向直行分支可以学习登顶过渡，倒退和全向分支沿用 P3 残差结构。训练时用父策略约束平地六类动作。加载 P4 权重进行推理可用 `P4Model.from_checkpoint(path, device)`，输入约定与 P3 一致。推理无需 MPC 轨迹。

## 准备参考轨迹

在 A2-mpc 仓库中使用该仓库的 Python 环境。首次生成时将 `RL` 指向本仓库。当前训练使用 A2-mpc 的 `e394509ccc487395c53079d698dbda8b5e425f46`。如已有原始仿真结果，去掉 `--generate` 即可重新编译参考表。使用独立目录重建，保留运行中训练所使用的原始文件。

```bash
RL=/home/xingshenxu/research/unitree_rl_mjlab_a2
PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python "$RL/src/tasks/velocity/p4/references.py" "$RL/logs/a2_v10/p4_mpc_r275" --generate
```

编译器只接收完成的仿真轨迹。上楼使用 V4，倒退下楼使用 trot。按机身水平位置每 5 mm 选择最近的完整参考帧，允许左右镜像。步态参考包含俯仰、关节角、载荷是否超过 5 N 和足端相对机身的世界坐标差。参考表只参与楼梯附近的奖励。上平台后的目标是按速度指令继续走。训练清单记录 `targets.npz` 的 SHA-256，续训时校验源码、参考表、父权重和配置。

## 运行

在本仓库用 a2 环境执行。新训练使用新的输出目录。中断后沿用原参数和原目录并附加 `--resume`，从最近检查点重开仿真回合。

```bash
CUDA_VISIBLE_DEVICES=1 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=1 \
  PYTHONPATH=. OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
  python -Bu -m src.tasks.velocity.p4.train \
    --checkpoint logs/a2_v10/p3_reverse_transfer_B41_gate015/flight/best.pt \
    --config src/tasks/velocity/p4/curriculum.json \
    --num-envs 4096 --lr 1e-5 --max-std .10 --keep-coef 4 \
    --output-dir logs/a2_v10/p4_trot_R275
```

## 解读评估

每阶段先评估父策略，此后每 50 轮评估一次。每个环境只计第一个确定性动作回合。固定探针均分六类平地、正向上楼和倒退下楼。训练时按新回合采样，三类合计分别为 30%、30%、40%。延迟阶段约半数回合保留零延迟，其余回合各链路独立采样固定传输延迟。20 ms 控制周期不变。

- `tasks.{ascend,descend}.by_level` 按方向和级数分别报告。每组的 `success` 是走完数，`quality` 是同时满足本阶段质量门槛的回合数。两项的分母都是该组总回合数。组均值包含失败回合，登顶指标只统计越过平台起点的回合。
- `diagonal` 和 `under` 是楼梯中段恰有两只对角足承重和少于两足承重的时间占比。每个物理子步统计一次。换对角另需滤波确认。单级场景用全楼梯窗口。非足碰撞 `hits` 统计超过 10 N 的连续接触事件。
- `sequence` 用每只脚首次逐级承重的总次数除以四倍级数。跳过的级数不能回补。边距 `margin` 为首次前进到新高度时的最小边距，单位米，上限 0.10。
- 登顶 `peak_ratio` 和 `dip` 从最后一级起至平台首米结束统计，分别表示峰值速度与指令之比和最大低头角度。平台首米纵向速度 `exit_rmse` 从进入平台立即计算。后段要求登顶后再走 10 m。
- 每个方向、每种级数均需达标。平地速度 RMSE 晋级采用 0.15 m/s，最后一阶段采用 0.10 m/s。预算是上限。达标且满足最低轮数后选择阶段最佳权重晋级，耗尽预算仍未达标时恢复最佳权重并停在该阶段。

## 从已能登顶的 P4 权重继续微调

`refine.json` 用于已完成 20 cm 五级上楼的 P4 权重。保留训练命令中的 `--num-envs 4096`，将配置改为 `--config src/tasks/velocity/p4/refine.json`，参数使用 `--lr 6e-6 --keep-coef 5 --max-std .08`。首次启动用新的输出目录和固定的 P4 父权重，后续恢复使用相同参数和 `--resume`。本次运行的父权重为 `logs/a2_v10/p4_crest_R213/parent.pt`，输出目录为 `logs/a2_v10/p4_crest_R213`。

微调模式重新初始化 Adam，继承网络和动作标准差，冻结正向策略最后一层。起始阶段直接使用 20 cm 五级，后续每阶段继续混入五级。每 25 轮固定评估，若上楼最差组完成率或平地最差组晋级率比本阶段最佳模型下降超过 8 个百分点，该模型不能替换最佳模型，并在剩余回退次数内恢复最佳、减半学习率。每阶段最多回退两次。

在最后一级前至平台首米增加逐帧速度跟踪奖励，在倒退下楼中段惩罚超速并奖励稳定对角承重。每只脚首次逐级落地按边距与支撑情况获得局部奖励。时限按楼梯段至少预留 0.22 m/s 对应的通行时间，平地速度指令和最终步态门槛保持不变。
