# A2 Watch Your Step 技术方案

## 实现边界与官方依据

唯一入口是 `scripts/train_watch_your_step.py`，模式为 check / train / evaluate / play / export。没有 full、heuristic、Recovery 模式。上游机器人基础组件仍在，A2 旧训练任务已取消注册。

参考 [leggedrobotics/foothold-prediction-model](https://github.com/leggedrobotics/foothold-prediction-model/tree/284555bddc9ef4817d82be0a3f6491fbe7a32af4)，固定提交 `284555bddc9ef4817d82be0a3f6491fbe7a32af4`。原始 `model.py`、`labels.py` 和 MIT 许可证保存在 vendor 中。不是把启发式取点命名为 WYS：运行中的取点中心来自训练过的 FPM。

A2 扩展为四足，每足预测一个严格未来触地点。36 维系统状态（机体线速度、角速度、重力、速度指令各 3 维，以及关节位置偏差和速度各 12 维）进入官方 128/128、LayerNorm、LeakyReLU(.1) 网络，输出四足 XY。训练目标由真实接触与足部轨迹向后标注；当前支撑足等待下一次抬脚落地。标签使用源时刻完整姿态转到机体坐标，越过 reset 或未观察到落地的目标不参与损失。当前实现每个 50 Hz 控制帧记录接触，物理接触计算为 200 Hz。

每足 XY 对应一个 7×7、5 cm 网格局部高程。空间宽度 35 cm，首尾采样中心跨度 30 cm。内部 40×30 地图是物理表面缓存，以 10 Hz 发布；缓存保持自己的采样位置和航向，采样时转换坐标，边界重复取最近合法格。它供裁剪和 critic 使用，不进入 actor。高程为当前机体高度减表面高度再减 A2 的 .40 m 参考高度。训练有每回合 ±5 cm XY/Z 漂移和每步 ±.1 输入扰动；评估关闭。没有额外支撑补丁或事件分数头。

Actor 输入是 45 维本体状态、5 帧历史、3 维路线误差和 204 维局部观测（每足 2+49）。局部编码器 204→128→64 接回原网络的融合接口。Actor 通过白名单接收输入。Critic 保留原整图分支，并增加零初始化的局部输入旁路。部署导出 actor/FPM 两个文件，不导出 critic。

## 175 初始化与适配

源文件：`weights/watch_your_step/full175.pt`。
SHA-256：`a9e52486bda04b3c95ee60f33c3b5971ebcd0f41680320e1c0a6877f88bbb376`。

复制 45 个兼容权重/缓冲区；源 actor 的整图编码器只留在隔离的只读教师里。学生局部编码器新建，critic 局部旁路置零。教师输出与原 V10 源实现做过逐值相等验证。转换不复制旧优化器、课程或费用状态。

先用冻结 full175 教师采样建立第一版 FPM；只有这次数据采集允许用当前足部位置作为未训练 FPM 的占位中心，学生采样要求 FPM version≥1。适配前 50 轮仅训练局部编码器并由教师驱动轨迹；之后开放 actor 并用学生驱动轨迹、教师提供监督。损失为动作 MSE + .1×教师地图特征 MSE。最多 200 轮，每 25 轮评估原 740 例套件，连续两次通过才进入 PPO。

适配训练使用独立训练种子，不拿冻结评估地形当训练地形。FPM 每次拟合 25 epochs、batch1024、Adam .005、Huber delta .01，按世界/回合分组划分 80/20 数据；报告平均/中位/P90 XY 误差。候选均值恶化超过旧模型 10% 时拒绝发布；初版没有旧模型可比。每次 PPO rollout 固定 FPM 版本，适配每 25 轮、PPO 每 250 轮及晋级时重新采样拟合。

## 课程

课程以整数 level 0–22 表示。训练环境各一半练当前课程、复习已有课程（首课全练本课）；训练地形每模板八个固定种子。课程不增加横移或转向。

| level | 课程内容 |
|---|---|
| 0 | 平地和 2 cm 起伏：前进 .3/.6、后退 −.15/−.3/−.5 m/s，减速停车、保持20秒、再走3米；原地站立 |
| 1–5 | 2/4/6/8 cm 起伏，最后 8 cm 碎石；维持同样速度、停走和站立训练 |
| 6–8 | 10/20/40级上楼；台阶高/深20 cm，平台宽 .8/1.2/1.6 m，速度 .15/.3/.5；登顶后走3米、停20秒、再走3米 |
| 9–14 | 正向下楼：8cm×4、12cm×8、16cm×10、20cm×10/20/40；到底后走3米再停 |
| 15–20 | 相同六档倒退下楼；到底后倒退3米再停 |
| 21 | 完整正向通行：10/20/40级、3米中间平台、登顶行走停车、正向下楼、落地行走停车 |
| 22 | 完整上楼再倒退返回路线，包含中间平台和各段停车 |

课程每 25 个 PPO 轮次对所有已开放课程做完整评估，每组20例。平地/起伏/停车/站立要求≥18/20，上下楼/完整路线≥19/20；连续两次通过才晋级。最终只允许 level22 的全部141组、每组100例，门槛分别90%/95%。删组、减分母、提前运行 final 均不会得到正式通过。一次物理回合必须按顺序完成所有阶段，途中不重置机器人；评分还检查速度、支撑、滑移、站立漂移、实际行走距离和楼梯端点。

## 奖励与 PPO

当前 PPO 奖励版本为 `wys-task-v2`。指令前后速度在动作时刻的航向系中跟踪，纵向高斯尺度为 max(0.05, 0.25 × 指令速率)，横向和偏航项的尺度分别为 0.10 m/s 和 0.15 rad/s，权重各 0.5。指令速率达到 0.05 m/s 时启用有符号进度，有支撑时给最多 1 分/秒，低于指令的 80% 时按缺口扣最多 1 分/秒。

HOLD 和 STAND 阶段零指令且达到验收使用的稳定姿态、离地高度、四足支撑和速度条件时给 2.5 分/秒。水平漂移按距进入该阶段的位置计算，达到 0.10 m 时扣满 1 分/秒。连续项乘 0.02 秒。物理失败扣 20 分，合格完成整项任务加 5 分。完整正则项和系数见每次交接的 handoff.json。

从已评估的学生启动本次实验可运行：

```bash
bash scripts/run_watch_your_step.sh --ppo-from logs/watch_your_step/run/adaptation_000100_fpm0004_c83fea7671e3.pt
```

输出位于 `logs/watch_your_step/ppo_reward_v2_from100/`，费用记入父实验账本。第 0 和第 25 轮复评原 740 例，第 25 轮还进行课程 0 验收。first_update.json 记录第一次正式 PPO 更新的样本数、权重变化及重载验证。

PPO 使用48步/轮、5 epochs、4 minibatches、256样本微批次累积、γ=.99、GAE=.95、clip=.2、熵系数.005、KL目标.01、梯度范数1。初始学习率1e−4，限制1e−5–1e−3，动作标准差限制.05–.30。不是用 full actor 继续 PPO。

## 预算与恢复

新预算与历史分开：8096环境时适配最多77,721,600样本，PPO最多1,554,432,000样本；FPM和评估各50,000,000样本。所有物理步含结束后的批内填充先登记再执行，崩溃中未确认的费用不退款。历史摘要及原账本哈希保存在 source_evidence/historical_accounting.json，继承过的旧账本可能重叠，不直接相加。

预算不足以保证完整计划：仅最终套件最坏为68,504,200样本，尚未包括课程门禁。`--mode check` 和每次训练的 budget_plan.json 会给出完整计算；耗尽保留检查点，phase设为budget_exhausted，不擅自增加额度，也不宣称训练/验收完成。

每个检查点以唯一文件名原子保存并绑定源码指纹、策略、FPM、优化器、随机状态、课程、采样游标。latest.json 绑定 SHA。重启优先补完待评估/待拟合工作，再采样新轮次；训练进程互斥并锁定物理GPU。**恢复从新回合开始，不恢复中途物理状态，不承诺逐帧复现**；已经消耗的物理样本不回退。中断但尚未保存的更新不会被当作已保存轮次。

## 使用与当前验证

```bash
python scripts/train_watch_your_step.py --mode check
bash scripts/run_watch_your_step.sh --stop-after 1
bash scripts/run_watch_your_step.sh
python scripts/train_watch_your_step.py --mode evaluate --checkpoint /absolute/model.pt --level 8 --output logs/watch_your_step/eval8
python scripts/train_watch_your_step.py --mode evaluate --checkpoint /absolute/model.pt --level 22 --final --output logs/watch_your_step/final
python scripts/train_watch_your_step.py --mode play --checkpoint /absolute/model.pt --level 8 --case-index 0 --output logs/watch_your_step/video
python scripts/train_watch_your_step.py --mode export --checkpoint /absolute/model.pt --output logs/watch_your_step/export
```

play 画出当时实际查询的四足采样点及四块7×7 actor输入，写出绑定检查点和案例结果的 MP4/JSON。它不是渲染一幅与策略无关的装饰性地图。export 生成 actor.pt、fpm.pt 和输入约定/哈希元数据；部署系统仍需本体状态估计、历史缓存、局部地图发布及相同的坐标变换/裁剪。

已验证参数迁移、actor信息隔离、官方标签一致性、地图坐标转换、课程完整性、真实位移恢复、账本不退款、断点评估补做。32环境GPU测试已执行FPM拟合、蒸馏、PPO、检查点往返；此结果只说明管线可运行，不说明新策略已经通过任何课程。
