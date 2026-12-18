# A2 P3 全向移动和倒退下楼

## 权重与输入

从 `p2_focus50_N4096_progressive10ms` 停止时保存的 B41 完整权重初始化。冻结 B41 参考分支和项目自带的 ETH 步态网络，更新另一份 B41 策略、Critic 和动作标准差。通过新指令对应的门控权重混合动作。新动作的初始均值来自直接接收三维指令的 ETH 网络，学习量是可训练 B41 副本相对冻结副本的动作差。纯非负纵向指令和零指令使用冻结 B41，给定相同输入可复现其确定性动作。跨动作切换时的物理状态仍可能不同。

权重包含三个分支。推理应使用完整 P3 模型，单独调用内部 actor 会漏掉混合逻辑。保留原项目 `weights/a2_v10/model_2000.pt` 供构造时做教师身份校验。

```python
from src.tasks.velocity.p3.model import P3Model
model = P3Model.from_checkpoint("logs/a2_v10/p3_omni_reverse_B41/latest.pt", "cuda:0")
action_mean = model(obs)
```

输入保持 V10 的五帧历史、45 维本体、3×40×30 高程图和三维路线误差。本体第 6 至 8 列（从零起算）依次为机身前向、左向速度和偏航角速度，单位为 m/s、m/s、rad/s。自由运动使用中性路线误差 `[0, 0, 1]`，倒退下楼使用相对楼梯中线的真实路线误差。楼梯在机器人后方，指令始终为负前向速度，禁止转身下楼。

## 长训与恢复

从仓库根目录在 a2 环境执行。新任务应指定空输出目录。恢复原任务需保持源码、配置和输入权重一致，并在相同命令后追加 `--resume`。恢复模型、优化器和随机数状态，开启新物理回合。

```bash
CUDA_VISIBLE_DEVICES=1 MUJOCO_GL=egl OMP_NUM_THREADS=4 PYTHONPATH=. python -u -m src.tasks.velocity.p3.train \
  --checkpoint logs/a2_v10/p3_checks/p2_final.pt \
  --output-dir logs/a2_v10/p3_omni_reverse_B41 --num-envs 4096
```

课程由 `src/tasks/velocity/p3/curriculum.json` 定义。共 1800 轮，每轮每个环境 48 个控制步。按预算切换阶段，下一阶段继承上阶段固定测试分数最高的模型。每阶段先评估第 0 轮，每 50 轮及阶段末再评估。相对本阶段最高分下降超过 0.08 时恢复最优权重、重建优化器并减半学习率，每阶段最多两次。所有阶段都保留平地练习，后两段对一半回合引入传输延迟，三条链路分别限制在 5 和 10 ms 以内。控制周期为 20 ms。

| 阶段 | 轮数 | 倒退下楼采样比例 | 台阶 |
|---|---:|---:|---|
| omni | 100 | 0% | 平地倒退、左右侧移、任意方向平移、原地旋转、转向行走 |
| curb10 | 50 | 45% | 10 cm 单级 |
| curb125 | 50 | 50% | 12.5 cm 单级 |
| curb15 | 100 | 50% | 15 cm 单级 |
| curb175 | 100 | 55% | 17.5 cm 单级 |
| edge | 200 | 45% | 20 cm，1、2 级 |
| short | 300 | 60% | 20 cm，1、2、3、5 级 |
| flight | 400 | 65% | 20 cm，3、5、10 级 |
| full | 500 | 65% | 20 cm，5、10、20 级 |

## 指标

每轮的 `updates/*.json` 统计随机采样中的已结束回合。固定评估在各阶段的 `eval_*.json` 中，每个槽只计算首次回合，使用动作均值。平地 5 秒，跳过首秒，水平速度向量 RMSE ≤ 0.10 m/s，偏航角速度 RMSE ≤ 0.20 rad/s，原地旋转漂移 ≤ 0.25 m。楼梯检查物理失败、越界、朝向和超时，四脚离开最后一级且连续 5 帧在底部保持支撑、稳定姿态和倒退速度才计成功。下阶进度单独报告，不能替代完整通过率。阶段分数用于选择权重，阶段切换不代表已通过实机或正式验收。

## 连续倒退下楼专项微调

在仓库根目录执行以下命令。复现实验时请换用空输出目录。断点恢复沿用原参数并加 `--resume`，保留原始 P3 输入文件。

```bash
CUDA_VISIBLE_DEVICES=1 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONPATH=. python -Bu -m src.tasks.velocity.p3.train \
  --checkpoint logs/a2_v10/p3_omni_reverse_B41/latest.pt \
  --config src/tasks/velocity/p3/descent.json --num-envs 4096 \
  --lr 7.5e-6 --keep-coef 4 --max-std 0.12 \
  --output-dir logs/a2_v10/p3_reverse_transfer_B41
```

旧 P3 在两级和五级录像中出现后脚再次下探、前脚滞留顶面、右前大腿触阶。固定两级、无延迟、相同种子的旧模型对照中，单级高度 10、12.5、15、20 cm 分别通过 128、121、4、0 例，各 128 例。15 cm 的旧进度均值已达 1，后脚承重就能拿到整级奖励。

专项配置保留原 P3 模型作冻结参考。按脚记录承重过的最大深度，前脚每只占 35%，后脚每只占 15%。进度取四脚最小深度。楼梯任务扣除静止跟踪收益，惩罚前腿过度伸展、非足碰撞、过快俯仰和下坠。1.6 秒内未将倒退距离纪录推进 5 cm 记停滞。评估中的 stalled 是超时的子集，front_contact 是出现过前大腿接触的回合数，包含轻微碰触后仍成功的情况。

从两级 13 cm 起，每档升高 5 mm 到 20 cm，再引入 3、5、10、20 级，最后加入每条链路上限为 5、10 ms 的延迟。每 25 轮评估，每档至少训练 25 轮。只有本阶段存在各级数分别通过 ≥70%、平地各项通过 ≥85%（带延迟阶段 ≥70%）的评估记录，才会用最佳达标权重进入下一档，包括第 0 轮已达标的情况。若耗尽预算仍未达标，恢复本档最佳模型，在 latest.pt 的 progress.blocked 记录阶段名并停训。

### 课程晋级与正式验收

专项课程在同一批回合上分别统计两个速度阈值。中间阶段按 `transfer.promotion_velocity_rmse`（0.15 m/s）选优、回退和晋级。最后一阶段按 `flat_limits.velocity_rmse`（0.10 m/s）选优与验收。未配置晋级阈值时沿用严格值。两个阈值共用偏航、旋转漂移和物理失败条件，楼梯判定不变。

| 评估字段 | 含义 |
|---|---|
| `tasks.<平地任务>.success`、`flat_min` | 严格通过数、各平地任务中最低的严格通过率 |
| `tasks.<平地任务>.promotion_success`、`promotion_flat_min` | 晋级通过数、各平地任务中最低的晋级通过率 |
| `gate`、`passed` | 当前采用 promotion 或 final，及该阶段是否达标 |
| `strict_passed` | 当前测试在严格阈值下是否达标，仍需满足楼梯分组门槛 |

累计第 619 轮后的运行目录为 `logs/a2_v10/p3_reverse_transfer_B41_gate015`。中断后恢复时，使用上方专项命令，将输出目录换为此路径并追加 `--resume`。首次切换时保留旧目录，用新门槛重新评估当前权重并重新选择本阶段最佳模型。断点来源见新目录中的 `migration.json`。
