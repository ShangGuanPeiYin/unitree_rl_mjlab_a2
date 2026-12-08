# A2 R4 使用说明

实现合同见 [multiskill_r4_spec.md](multiskill_r4_spec.md)。本分支为
`train/a2-multiskill-stairs`，工作目录 `~/research/unitree_rl_mjlab_a2_multiskill`。
按物理 UUID 锁定 GPU 1，V2 允许与已有非本项目任务共享。保留 main 的教师和训练状态。参考论文与官方仓库：
[Watch Your Step](https://arxiv.org/html/2610.29612v1)、
[foothold-prediction-model](https://github.com/leggedrobotics/foothold-prediction-model/tree/20009c33639a55c100c21e0c4747bec13b22f161)。

## Recovery V3 从第 900 轮续训

按 [V3 设计](multiskill_recovery_v3_sds.md) 使用 8096 个环境、GPU 1 和 heuristic 单臂。先执行不采样的检查和真实 CPU 导入回归。后者需要旧 V2 目录及临时账本副本空间。源码、测试和 Python 验收脚本均参与训练身份校验，启动后保持不变。

```bash
cd ~/research/unitree_rl_mjlab_a2_multiskill
py=$HOME/miniconda3/envs/a2/bin/python
project=logs/a2_multiskill/recovery_v3_N8096_heuristic_from900
arm=$project/arms/heuristic
"$py" scripts/with_matched_cuda_driver.py --mode check --training-profile recovery-v3 --perception heuristic --skip-teacher-evaluation --output "$project"
A2_REAL_V3_IMPORT=1 OMP_NUM_THREADS=2 MUJOCO_GL=egl "$py" -m pytest -q tests/test_multiskill_v3_migration.py
tmux new-session -d -s a2_multiskill_v3 -c "$PWD" 'scripts/run_a2_multiskill_v3.sh --bootstrap'
```

启动器持有项目日志锁，每个进程另取物理 GPU UUID 执行锁。等待至少 9216 MiB 空闲显存，运行时主机可用内存低于 8 GiB 或遥测异常即退出。首次导入只读 V2 的 round_000900_002.pt、评估绑定模型和原始证据。不要并行推进旧分支。检查 continuation.json、migration_check.json 和 accepted_901.json、accepted_902.json、accepted_905.json。三段全部通过后自动进入无限定停止轮的长训。出错先排查并保留证据，手动恢复时使用同一命令，启动器按验收凭据跳过已完成阶段。已有本地检查点的恢复使用本地账本和采样器。

```bash
tail -F "$project/train.log" | grep --line-buffered -E '\[V3\]|round_begin|training_error|protection_checked|training_stopped|Traceback'
jq '{event,completed_rounds,round,reason,error}' "$arm/status.json"
jq '{skill_levels,unlocks,guard_stop,protection_reasons,remaining_samples,next_diagnostic,next_development}' "$arm/curriculum_v3.json"
tail -1 "$arm/skill_metrics.jsonl" | jq '[.per_skill[] | select(.role=="BACKWARD") | {speed_band,terrain,physical_samples,mean_actual_velocity,start_events,valid_support_fraction}]'
```

第 925 轮起每 25 轮独立诊断六个方向。第 1000 轮检查倒走两档和另外至少两个方向的进步，1100 轮起六项均须达到完整速度门槛。保护失败停止且普通重启保留停止状态。每轮学习扣 388608 个物理样本，A/B 须保留 C 的 777216000 个样本，按当前历史支出 A 最晚到 1499。五轮验收只能证明运行、更新及恢复正常。

## Recovery V2 从第 800 轮续训

[设计、分组、阈值及验收](multiskill_recovery_v2_sds.md) 记录本次联合实验。旧版第 800 轮必须先用其绑定源码 08ea847 完成开发评估，保留原目录及账本。结束 V1 后使用 V2 源码启动。首次启动从旧目录 latest.pt 读取评估后检查点。GPU 1 空闲显存至少 9 GiB 且执行锁可用时启动。启动前不检查主机可用内存。运行时沿用项目原有的 8 GiB 保护，触发后报错退出。

```bash
cd ~/research/unitree_rl_mjlab_a2_multiskill
tmux new-session -d -s a2_multiskill_v2 -c "$PWD" 'scripts/run_a2_multiskill_v2.sh --bootstrap'
```

首次启动按 801、802、805 轮分三个进程验收，每段核对迁移证明、累计计费、各技能样本、有限值、PPO 更新与模型变化。805 轮还要求完整恢复验证报告。任何一项失败都退出，保留原状供排查。通过后自动进入长训。已通过这三段验收的实验中断后，使用同一命令去掉 `--bootstrap` 续训。单独执行某一段可传 `--stop-after 轮号`。从 900 轮起每 100 轮执行保护检查，失败会将 guard_stop 持久化，普通重启会继续保持停止。

```bash
R=logs/a2_multiskill/recovery_v2_N4096_heuristic_from800
A="$R/arms/heuristic"
tail -F "$R/train.log" | grep --line-buffered -E '(^| )\[V2\]|training_error|protection_checked|training_stopped|Traceback'
# 以下命令可在另一终端单独运行
jq '{event,completed_rounds,round,reason,error,completed_groups,total_groups}' "$A/status.json"
tail -1 "$A/skill_metrics.jsonl" | jq '{completed_rounds,kl,backward:.per_skill.BACKWARD.target_mean_vx,levels:.curriculum.skill_levels}'
cat "$A/diagnostics/round_000825/motor/diagnostic.json"
cat "$A/evaluations/round_000900/protection.json"
```

`status.json` 在评估期间显示组进度。最后一轮训练详情见 `progress.json`，当前课程与停止标记见 `curriculum_v2.json`。诊断和保护报告在相应轮次完成后才生成。项目根目录 `migration_check.json` 和 `evaluation_budget.json` 记录迁移校验和含历史费用的评估计划。

## 启动

```bash
conda activate a2
cd ~/research/unitree_rl_mjlab_a2_multiskill
env -u DISPLAY MUJOCO_GL=egl python scripts/with_safe_cuda_capture.py --mode check --skip-teacher-evaluation
```

`check` 仅检查文件、模型、预算与固定案例，不采样、不签发资源或技能合格证明。
两个源权重必须已经在本机 `weights/a2_v10/`，入口核验完整 SHA256；Git 不传权重。

从头运行三分支对比使用同一个命令启动或恢复。当前支持 4096 和 8096 个环境，
配置与输出目录必须对应。

用户已要求信任现有教师、跳过教师资格采样。使用 `--skip-teacher-evaluation` 保留原有教师辅助域，
直接进入训练初始化；记录来源为用户确认，不生成教师评估通过分数。学生开发/压力/最终评估继续按原方案执行。
该选项属于实验身份，启动和恢复都需保持一致。

本服务器的 `r4_N8096_trusted` 目录承接原 `r4_N8096` 的评价账本，保留此前已花费及中断不确定费用。
旧目录的教师测试和中断状态保留；创建新目录时正式学习费用为0、没有训练checkpoint，因此当时从第0轮开始。当前重新启动会恢复该目录已保存的进度，不会清零。

```bash
env -u DISPLAY MUJOCO_GL=egl python -u scripts/with_safe_cuda_capture.py \
  --mode pilot --skip-teacher-evaluation \
  --device cuda:1 --num-envs 4096 --rollout 48 --seed 42 \
  --output logs/a2_multiskill/r4_N4096_trusted
```

它依次运行 Full、Heuristic、FPM 各 300 轮 A0 对照。只有满足迁移、真实资源、
第 250/300 轮 A0 全量开发集门槛的候选可以入选；按冻结规则选择后只继续一个模型。
添加 `--pilot-only` 会在三路比较和选择完成后停止。无合格候选则退出，不自动降低门槛。
两次 A0 证据绑定不同 checkpoint；胜者从自己的第 300 轮模型进入 B1，剩余 A 额度作废。
正式身份始终保持 `rounds=4000`，不能为了短运行改成 `--rounds 300`。

已有 `pilot_selection.json` 后也可专门恢复胜者：

```bash
env -u DISPLAY MUJOCO_GL=egl python -u scripts/with_safe_cuda_capture.py \
  --mode train --skip-teacher-evaluation \
  --device cuda:1 --num-envs 4096 --rollout 48 --seed 42 \
  --output logs/a2_multiskill/r4_N4096_trusted
```

`--stop-after` 指全局完成轮数，不改变实验身份。恢复物理环境时新开 episode，
丢弃尚未完成的 FPM 未来标签和 shadow 样本，重新采集；不会退款或假装精确恢复物理轨迹。
代码、依赖、源权重、GPU UUID、配置被绑定到运行目录；变更后不能混入旧实验。

## 第500轮后使用新训练课程继续4096环境训练

2026-12-02 起，GPU 整卡显存使用率只记录到遥测，超过 90% 时继续执行。
主机可用内存下限仍为 8 GiB，遥测读取异常会报告失败。

以下命令显式选择 `recovery-v1`，在独立目录接续 heuristic 第500轮模型、
已有Adam状态、感知状态、采样器随机状态和费用。首次从第501轮开始；
目标目录已有检查点时继续其最新轮次。新增critic任务上下文分支初始权重为零，
导入时actor动作与旧模型一致。
恢复时使用 4096 个新 episode，并保留采样器游标和随机状态。
首次完整开发评估在第600轮进行。这是修改训练目标后的单分支实验。

```bash
conda activate a2
cd ~/research/unitree_rl_mjlab_a2_multiskill
env -u DISPLAY MUJOCO_GL=egl OMP_NUM_THREADS=2 python -u scripts/with_matched_cuda_driver.py \
  --mode train --skip-teacher-evaluation \
  --training-profile recovery-v1 \
  --device cuda:1 --num-envs 4096 --rollout 48 --seed 42 --threads 2 \
  --continue-from logs/a2_multiskill/r4_N4096_heuristic_bugfix_resume301/arms/heuristic/round_000500_002.pt \
  --output logs/a2_multiskill/recovery_v1_N4096_heuristic_from500
```

重复执行会恢复新目录的最新检查点。`continuation.json` 记录来源 SHA256、目标配置和来源配置变更、
课程和账本快照。此前学习与评估费用带入新账本，剩余轮数按每轮 196608 样本计算。
旧检查点的源码身份在迁移记录中保留，迁移后的检查点使用当前代码身份。
本机已完成第501、502轮实机验收，此后继续训练至773轮。
2026-12-04驱动更新导致774轮保存前退出，已执行费用保留；上述命令始终取新目录的
最新完整检查点恢复。验收细节及当前保存进度见 [验证记录](multiskill_r4_validation.md)。
12月5日新驱动入口已实测完成774轮及独立进程恢复775轮，当前最新
`round_000775_001.pt`；现在执行上述命令从776轮继续，下次完整开发集评估为800轮。

新配置的A阶段上限为1500轮（包含已有500轮），B/C仍为1500/2000轮，
总上限5000轮；仍需连续两次正式开发评估通过才晋级。新增A预算为
196608000个物理样本，继承的旧费用和执行不确定费用不清零。
旧配置仍采用原4000轮和A阶段500轮上限；不能向旧运行目录混写新配置。

`motor_level=0` 时，A阶段DOWN/ROUGH采样槽先用于平地单方向课程，原UP采样保留。
FLAT/ROUGH/STAND教学回合独立随机为240–400步，命令在整个回合内固定，
实际物理时钟从0开始。完整开发集的六组纯倒退、侧移、转向都达到各18/20后，
才切换 `motor_level=1` 并启用真实下楼/粗糙地形；初级下楼一半案例从更靠近楼梯的位置开始。
教学回合成功使用对应短时长标记，不能用于替代正式20秒评估成功。

训练移除非物理质量不达标导致的延迟终点惩罚，对移动命令使用归一化速度误差，
有序下楼支撑段只首次给进度奖；真实物理失败仍处罚，原UP奖励保留。
critic额外读取阶段、时钟、下楼进度和质量状态，actor输入不变；策略/价值梯度分别裁剪。
逐任务日志增加实际速度、RMSE、奖励分项、终止原因和两类梯度范数。
正式dev/final的案例、时长和通过门槛保持原定义。

### 驱动自动更新后的运行入口

2026-12-04系统用户库升级至580.196.07，但内核仍加载580.178.04，导致NVML及
CUDA初始化失败。新的 `with_matched_cuda_driver.py` 先检查系统CUDA/NVML/EGL，
可用时直接使用系统；不可用时只选择与当前内核版本精确一致、清单和文件哈希全部
通过的项目私有运行库，再通过新解释器执行原 `with_safe_cuda_capture.py`。
两层入口均不改变训练代码指纹、模型、评分、账本或GPU执行锁。

本机匹配库已从Ubuntu签名归档验证并部署到
`logs/nvidia_runtime/580.178.04`。该目录独立于临时播放目录，重启或清理 `/tmp`
不影响它；系统驱动恢复一致后入口优先使用系统，并移除环境中遗留的本项目库路径。
本入口只调整当前训练进程及其子进程的库搜索路径，不安装/回退系统包、不卸载内核模块、
不重启或终止其他任务。物理GPU UUID绑定和原资源遥测继续执行。

仅检查驱动可运行性，不启动训练：

```bash
python scripts/with_matched_cuda_driver.py --probe-only
```

可用 `--driver-dir /已验证目录` 显式指定匹配库；清单必须与入口内批准哈希一致，
且CUDA/NVML实际加载路径必须位于该目录。`--help`、`--mode check` 保留纯CPU行为。
每次GPU启动的库版本、实测GPU、实际加载路径及入口哈希写入
`logs/cuda_driver_runtime/`；CUDA捕获兼容凭据仍写入 `logs/cuda_capture_guard/`。

可复核的来源及逐文件清单见
[`scripts/nvidia_runtime_580.178.04.json`](../scripts/nvidia_runtime_580.178.04.json)：
Canonical 20261001T000000Z jammy-updates签名快照中的compute、gl、extra三个amd64包。
二进制库不提交Git；其他机器缺少匹配缓存或遇到未审核驱动版本时会明确退出，不能
仅复制启动脚本就假定已部署运行库。清单缺失、内容被改、实际CUDA失败也不会绕过检查。

当前评分逐段统计原地转向漂移，并核验下楼及连续任务返程的指令。
评估记录同时提供 `task_completed`、`physical_failure`、`timeout` 和质量失败原因。
仅恢复待完成评估时，控制器从检查点读取采样器状态；需要继续物理训练时才创建完整训练环境。

## 进度与结果

- `evaluation_budget.json`：原三分支计划上界458155160；当前recovery-v1续训计划连同历史费用为382876287，硬上限500000000。
- `learning_costs.jsonl`、`evaluation_costs.jsonl`：项目共享费用，包含 padding、崩溃不确定步。
- `teacher_qualification/trusted_teachers.json`：跳过教师评估时三路共用的用户确认记录，`evaluated=false`，含权重与代码绑定；不声称测量通过。
- 不带跳过选项的新实验仍可执行原有教师资格流程，失败只关闭对应教师辅助项。
- `arms/<arm>/progress.json`、`metrics.jsonl`：当前课程、物理采样、损失、FPM 标签数量、发布门槛、alpha、资源。
- `arms/<arm>/round_*.pt`：每轮不可变快照；`latest.pt` 指最新恢复点。
- `arms/<arm>/resource_admission_*.json`：该难度实测证明；必须 alpha=1 后实际执行 5 轮联合 PPO 并完成恢复检查。FPM 另需完整 ring、拟合和 shadow 路径。
- `pilot_candidates.json`、`pilot_selection.json`：三路证据、排序和固定胜者。single-seed 对照不解释为统计显著优势。
- `arms/<winner>/best.json`：C 内部 400/800/1200/1600/2000 时点，连续 core 过门且同 checkpoint 压力测试合格的最佳候选。
- `arms/<winner>/final_acceptance.json`：固定模型的 core234×100 与独立 pressure20×20；必须两者通过。

alpha=0 表示仍使用源 S1 地图特征桥接，alpha=1 才是新感知路径。
`fit_requested` 不是已完成拟合，`fit_executed` 不是发布成功；`evidence_ready`、
`fpm_version`、coverage、Brier 和 shadow 的联合门槛共同决定发布。样本不足会保持旧版本。
资源准入记录当前配置实际测量到的显存峰值与恢复检查结果。

## 播放与正式终验

```bash
env -u DISPLAY MUJOCO_GL=egl python scripts/with_safe_cuda_capture.py \
  --mode play --device cuda:1 --output logs/a2_multiskill/r4_N8096_trusted \
  --checkpoint /完整路径/round_XXXXXX_XXX.pt --video /完整路径/play.mp4
```

可加 `--case-json` 重放固定失败案例。视频叠加预测触地点、动作后足点及局部 patch 范围；
实际触地仅用于显示和监督，不输入 actor。策略和 FPM 始终来自同一个 checkpoint。
视频、trace、模型描述与物理费用均可追溯；下载示例（在本机执行）：

```bash
scp xingshenxu@192.168.1.140:/完整路径/play.mp4 ./
```

训练完成会自动对冻结 best 做两套终验；手动恢复中断的终验：

```bash
env -u DISPLAY MUJOCO_GL=egl python scripts/with_safe_cuda_capture.py \
  --mode eval --suite final --device cuda:1 --output logs/a2_multiskill/r4_N8096_trusted
```

终验结果不能反过来选择另一个模型。手动评估和播放继续消耗同一项目评价预算。

## 工程检查

```bash
python -m pytest tests/test_multiskill_*.py -q
env -u DISPLAY MUJOCO_GL=egl python scripts/with_safe_cuda_capture.py \
  --mode train --diagnostic --perception fpm --num-envs 24 --rounds 6 \
  --device cuda:1 --output logs/a2_multiskill/r4_engineering_example
```

诊断必须使用独立目录，不具有正式准入资格。已实现不等于已训练达标；新教师替换 main
仍需对应技能验收，本实现不会自动替换主分支权重。

## mjlab 1.2.0 的 CUDA Graph 捕获恢复

本节记录 2026-12-01 的恢复过程。使用当前代码改变环境数量时，按上面的
`--continue-from` 命令建立续训目录。

2026-12-01，Full 第250轮保存后，在 A0 学生评估第48组创建环境时发生 Warp
CUDA 901/906。第250轮 checkpoint 完整，前47/120组已缓存；这不是教师准入失败。
安装的 mjlab 1.2.0 缺少上游的 GC 保护：旧环境的循环引用可能在新 CUDA Graph
捕获过程中被回收，从而释放 GPU 图对象。原日志没有保存最初的 CUDA 错误，
因此这是源码、时序与上游修复支持的诊断，不声称已定位最先失败的 native 调用。

`with_safe_cuda_capture.py` 是针对已核验 mjlab 源码的运行时兼容入口，转发原训练
CLI。它只在 `Simulation.create_graph()` 调用期间暂停自动 GC，并在异常或正常结束后
恢复原状态，保留 CUDA Graph 加速。上游参考：
https://github.com/mujocolab/mjlab/blob/main/src/mjlab/sim/sim.py 。

使用上面的 pilot 命令及原 `r4_N8096_trusted` 路径即可恢复；保持
`--skip-teacher-evaluation`。先恢复未结束的第250轮学生评估，再继续251轮，
不重新评估教师、不重复已经缓存完成的评估组、不清零任何学习或评估费用。
出现 CUDA capture 错误后必须退出该 Python 进程，再通过新进程恢复。

此入口没有修改已绑定的训练/评分源码、依赖安装或模型权重。原代码指纹保持不变，
运行时补丁另以启动器SHA、安装的 sim.py SHA、包版本、代码指纹、参数及输出目录
记录到 `logs/cuda_capture_guard/`，启动时打印凭据位置。它不会修改旧身份、教师记录
或缓存来伪造兼容。未知 mjlab 实现拒绝应用，需另行核验，不能盲目升级后沿用旧实验。
该独立入口和 `tests/test_safe_cuda_capture.py` 不在旧实验的源码指纹范围内；
新实验同样推荐使用此入口。直接运行旧 `train_a2_multiskill.py` 不会启用保护。

运行时保护测试：`python -m pytest tests/test_safe_cuda_capture.py -q`。
