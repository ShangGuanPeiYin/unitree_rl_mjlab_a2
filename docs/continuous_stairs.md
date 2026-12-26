# A2 连续楼梯实验

从仓库根目录使用 a2 环境。新任务复用 MJLab 场景、真实接触和基础网络。P3 混合控制器、历史课程及终止逻辑不参与训练。旧代码保留供历史实验复评。初始 MLP 和本体归一化参数来自本地 `weights/a2_v10/model_2000.pt`，加载前核对 SHA256。资产和训练产物不进入 Git。

## 仿真和验收

运行 `python -m scripts.check_stairs` 检查本地 R375 #498 反例及双向 200、500、1000 Hz 仿真。需要原始视频目录的 initial.npz、frames.npy、audit.npz、report.json。旧数据缺少部分子步传感器，只能用于否决反例。运行 `python -m pytest -q tests/test_continuous_stairs.py` 检查合成正反例。

正向上楼用 +1，倒退下楼用 -1。实体楼梯宽 0.8 m，无护栏。每级水平 0.2 m，目标高度 0.2 m。最后踏面与平台共面。基座从距楼梯区 3 m 处启动，经过整个楼梯区之后再走 3 m。地面前后各有 5 m。重置扰动为横移 ±8 cm、偏航 ±5°。控制 50 Hz，本体历史五帧，理想高度图 10 Hz、5 cm、纵向 ±1 m。纠偏使用仿真给出的路线偏差，实机需要对应定位。没有验证真实传感器和硬件。

每回合只保留第一次终止。独立验收使用 50 Hz 的 31 列轨迹，列顺序详见 audit.evaluate。记录各控制周期中物理子步非足和足端峰值。第 31 列是物理失败否决，不能单独证明成功。检查超速、失支撑、失控下降、连续滑移、碰撞、越界、主动卸载抬脚及承重序列。前后足组都要覆盖全部踏面，每只脚相邻两次有效承重不可跳级。出楼和平地接近均要求每足至少两次摆动后重新承重。接触与速度阈值为实验初值，修改需重新标定并按新版本复评所有基线。

## 训练与复评

```bash
python -m scripts.train_stairs logs/a2_stairs/down_run --hz 500 --rounds 5000 --profile specialist
python -m scripts.evaluate_stairs logs/a2_stairs/down_test --checkpoint logs/a2_stairs/down_run/latest.pt --levels 5 --direction -1 --seed 93517 --count 500
python -m scripts.evaluate_stairs logs/a2_stairs/down_test
```

训练入口每 60 秒检查一次，连续两次无计算进程、利用率低于 5%、可用显存至少 22000 MiB 才尝试加物理卡锁。若待机时代码版本改变则停止。使用全新输出目录。实际训练前重做 GPU 检查及 8196 环境空跑。显存不足直接报错，不改并行数。每轮 8196 × 24 样本，PPO 4 趟，每趟 4 批，微批 2048。首轮和每 25 轮保存 latest.pt。权重及优化器可读回，尚不支持逐步精确恢复仿真。

## 倒退下楼专项

训练只写新目录中的专家权重，不读取或覆盖 P3。默认 specialist。四种配置共用相同课程和网络初始化，便于使用独立目录进行对照。

| --profile | 换阶奖励 | 支撑与下降速度约束 | 近入口采样 |
|---|---|---|---|
| baseline | 无 | 基础 | 无 |
| transfer | 有 | 基础 | 无 |
| support | 有 | 增强 | 无 |
| specialist | 有 | 增强 | 5 级 65%，长楼梯 20% |

近入口从距楼梯区 0.5～1 m 的上平台启动，其余从 3 m 启动。全部保留出楼后 3 m 的平地。没有经过验证的中途状态，暂不从楼梯中段重置。每条腿从原踏面卸载到 5 N 以下、净空超过 8 mm 持续两帧，随后在相邻下一级持续三帧稳定承重至少 15 N，首次换阶计 0.15。前后足组均覆盖的连续级数每增加一级计 0.30。被动或错误换阶每次扣 0.50。移除终点奖励。事件只结算一次。日志中的 active、passive、paired、short_support 及各奖励均按环境控制步平均。

五级楼梯从 4、8、12、16、18 到 20 cm，随后固定 20 cm 提升至 10、15、20 级。4 cm 使用 −0.20 m/s，其余使用 −0.25 m/s。阶段开始保存 initial 探测，前 100 轮每 25 轮、之后每 100 轮及预算末进行探测。固定 128 环境、种子 4711、完整路线、动作均值。只计算连续两次训练后探测。4～18 cm 和终态 20 级均要求至少 116/128，20 cm 的 5、10、15 级要求至少 122/128。finished.json 的 complete 表示指定范围是否全部通过。candidate 可能为零通过，promoted 才表示通过阶段探测。严格验收仍用 audit.evaluate，首回合逐帧留档。独立复评使用新种子，不用晋级结果代替。

## 接触、奖励与终止

连续楼梯地形 priority=0，足端 priority=1。历史 P3 非连续实体场景保留原覆盖。所有训练配置每步扣 0.5 × clip((非足峰值 N − 15)/30, 0, 4)，达到 40 N 当步失败。按 audit 相同的载荷和踏面高度统计支撑，全路段少于两脚每帧扣 0.06，第 5 帧起扣 0.12，第 9 帧失败。失败仍一次扣 2 分。独立验证场景保留完整轨迹，照旧按 30 N 否决，不使用训练奖励计分。

除 baseline 外，支撑脚水平速度之和每步乘 −0.05，承重相对锚点超过 2.5 cm 的位移之和乘 −0.10。纵向指令绝对值大于 0.04 m/s 且至少两足承重时，每只卸载至 5 N 以下的脚按实际净空与目标之比每步最多加 0.002。平地目标 0.035 m，入口至出口附近为 max(0.04, 0.4 × 级高 + 0.02) m。support、specialist 额外保留支撑运动奖励、垂向超速和二次滑移约束。nonfoot_fail、under_fail 分母是环境控制步数，回合失败数需看探测的 reasons。

## 阶段预算、恢复与退化保护

--start-stage 与 --end-stage 为闭区间，默认 0 到 8。阶段 0～5 对应五级的六档高度，6～8 对应 20 cm 的 10、15、20 级。--stage-budget 默认 1000 次更新，--rounds 限制本次总更新。任一预算到期均做末次探测，未晋级即停止并在 finished.json 保存原因和末次失败分布。

--resume 指向可信权重，在新目录用新的阶段范围和预算热启动，默认载入模型、Adam 和噪声上限。--reset-optimizer 只载入模型，重建 Adam，初始学习率 3e-5、标准差上限 0.20。写入来源 SHA256、原阶段及更新号。仿真、随机流、最佳分及计数器重新初始化。仅做 4 cm 闭环时使用 --start-stage 0 --end-stage 0，不会转入 8 cm。

初始探测也存入 candidate，但不计晋级。最佳通过数 B 至少 32 时，连续两次严格低于 min(B−15, floor(0.85×B)) 会恢复阶段最佳、重置训练环境、重建 Adam。学习率减半，最低 5e-6，噪声上限依次收紧至 0.14、0.10。回滚计数在新高时清零，无新高累计三次则停止。回滚不会退还训练预算。latest.pt 保存回滚后参数，触发回滚的原探测仍按实际轮次存档。

## 与原 P3 组合评估

仅对可信本地 P3 文件使用 --p3。以下示例用原 omni/best.pt，可换成实际基准 P3。正向上楼用纯正向指令和真实路线误差，保持冻结 P2 分支。平地使用原 P3。组合复评对明确指定的倒退下楼路线默认使用 planned_descent，首帧满足倒退指令即由专家从上平台起步。两次新鲜观测确认连续下降后，机身前后覆盖范围连续两次恢复平坦，才用 10 帧退回原策略。若始终未确认楼梯，可能全程保持专家，必须核实 returned。普通 StairController 调用默认不用路线先验。复评添加 --map-only 可重现原有地图触发和 10 帧入楼渐变。每个环境重置时清除切换状态。原 P3 单独采样 −0.8 到 1.2 m 的地图，专家使用 ±1 m。统计 entered 和 returned，分别表示首回合进入专家和结束时已退回的回合数。检查这两项及逐例失败原因，不能用仅专家通过率替代组合验证。

```bash
base=logs/a2_v10/p3_omni_reverse_B41/omni/best.pt
expert=logs/a2_stairs/down_run/promoted_8.pt
python -m scripts.evaluate_stairs logs/a2_stairs/paired_up --p3 "$base" --checkpoint "$expert" --direction 1 --levels 5
python -m scripts.evaluate_stairs logs/a2_stairs/paired_down --p3 "$base" --checkpoint "$expert" --direction -1 --levels 20
```

评估默认 20 cm、0.25 m/s、500 例。4 cm 复评添加 --rise 0.04 --speed 0.20。种子 93517 已用于切换方案选择，后续独立验收须另用未参与调参的新种子。省略 --p3 时仅运行专家，不提供原有上楼能力。组合控制器目前用于仿真评估，尚未验证传感器、实机或部署切换。

## Batch 2 共享卡与阶段晋级

不指定设备参数时沿用空闲单卡排队。共享模式必须同时传入 --gpu-uuid 和 --memory-fraction，后者取值为 (0, 0.90]。指定物理卡加锁后核对源码、UUID 和实时空闲显存。空闲显存低于 floor(总显存 MiB × 比例) + 2048 MiB 就拒绝启动。锁冲突直接退出。比例只约束 PyTorch 分配器，Warp、CUDA 上下文等开销另计。OOM 不自动缩减并行数。

成功晋级后保留模型权重，为下一阶段新建 Adam，学习率恢复到 3e-5，标准差上限恢复到 0.20。不会将已学习的标准差强行放大到上限。manifest.json 和检查点中的 stage_entries 记录各阶段起始更新号、学习率、上限和优化器状态。dry_run_passed 记录 12 步中的终止次数。

以下命令仅用于新的、尚不存在的输出目录。Stage 0–5 均为五级楼梯。

```bash
python -Bu -m scripts.train_stairs logs/a2_stairs/down_stage0_5_r1300_gpu1 \
  --hz 500 --profile specialist --resume logs/a2_stairs/down_276c8cc_gpu0/candidate_0.pt \
  --reset-optimizer --start-stage 0 --end-stage 5 --stage-budget 1000 --rounds 4000 \
  --gpu-uuid GPU-f948f612-bdc7-7c1c-0e5f-a2bb0584c03d --memory-fraction 0.42
```
