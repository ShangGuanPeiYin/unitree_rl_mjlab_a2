# A2 v1.0 服务器文件

Linux、Python 3.11、NVIDIA GPU/兼容驱动、GitHub CLI（gh）。依赖版本见 requirements-server.txt；系统需提供 EGL/OpenGL 运行库。

## 当前场景范围：仅 G

按 2026-11-29 用户要求，当前 V10 已去掉 U 场景。教师准入、DAgger/PPO 训练采样、学生阶段验收及最终验收统一只使用 G；平台下方保留地面，平台外侧在该地面范围内可测到下方高度。有限地形范围以外仍可出现无效高程格子。

| 课程 | 每套场景组数 | A/B 每套案例数（每组 20 次） |
|---|---:|---:|
| D1 | 82 | 1640 |
| D2 | 118 | 2360 |
| D3 / PPO | 172 | 3440 |

DAgger/PPO 最终验收各 17200 个案例（每组 100 次）。保留的 G 案例身份、初始状态、速度、尺寸、通过门槛不变；全流程仍安排 71 次评估调用，零缓存的计划最大样本数降为 855631980。原累计评估上限 1685390840 保留，历史费用继续计入，不退款或额外赠送预算。学习轮数与每轮步数不变。

旧 G/U 运行配置及 checkpoint 不会被当作新 G 配方直接恢复；显式输入 U 地形会报错。当前尚未开始学生学习的旧运行，更新后使用下文 `--reevaluate-teachers` 命令归档旧结果并重新评估。已进入学习的旧运行不会被该参数清空。场景变更记录见 [G 场景用户覆盖说明](../doc/sds/reviews/v10_grounded_only_user_override_20261129.md)。

## 下载与安装

```bash
git clone https://github.com/ShangGuanPeiYin/unitree_rl_mjlab_a2.git
cd unitree_rl_mjlab_a2
gh release download a2-v10-server-20261128 --repo ShangGuanPeiYin/unitree_rl_mjlab_a2 --dir server_bundle --skip-existing
conda create --name a2 python=3.11 --yes
conda activate a2
python -m pip install --requirement requirements-server.txt
python -m pip install --editable .
python scripts/restore_server_bundle.py --root "$PWD"
```

公开fork不支持Git LFS上传。上述历史 Release 提供 ETH、S2 及费用台账，main 包含校验还原脚本；2026-11-30 晋升的新楼梯教师是服务器本地文件，不包含在该 Release 或 Git 中，新机器还需单独传入下节指定文件。

保留 ETH 盲走教师（4.5MiB）、S2 学生初始化权重（8.5MiB），以及压缩的历史学习/评估费用台账。原始 S1 `logs/good/s1_latest.pt` 随 Git 保留，作为历史来源；当前楼梯教师使用下节专项训练产物。第50轮学生checkpoint及其2940MiB replay按用户要求移除，不再上传、下载或恢复。中间评估轨迹、视频、调试缓存和其他历史模型不包含在迁移包中。

## 当前楼梯教师：S1 专项训练第 400 轮

2026-11-30 按用户“楼梯达标后替换 main 教师”的要求，使用独立 worktree 中第 400 轮 checkpoint 的原始字节。当前服务器已复制到 `weights/a2_v10/s1_stairs_round000400_96ba85a5.pt`（8,683,967 字节）；该路径受 `.gitignore` 排除，`git pull` 不会下载这份新权重。

```text
STAIRS_SHA256
96ba85a5885dbadf407f5d16af56b0b162e688f9c322bd984eae2d2d784098e6
```

来源：`~/research/unitree_rl_mjlab_a2_s1_stairs/logs/s1_stairs/s1_width_8096/round_000400.pt`。同目录 `manual_final/paired_result.json` 的 SHA256 为 `ca82f10fb218b9f3c5c89ea9181a4396ee935b674189c5256c845b28379ea0d9`：平台宽度 0.8/1.0/1.2/1.6/2.4/3.2/4.0 m × 10/20/40 级 × 0.3/0.5/0.6 m/s，共 63 组，每组 100/100，总计 6300/6300，达到每组至少 98/100 的楼梯终验标准。

这份终验只证明上楼梯及登顶，不声明新 S1 的平台行走、停车能力。main 的 `S_ROUTE` 在登顶前使用新 S1；平地、独立平台及登顶后的行走/停车仍由 ETH 盲走教师负责。学生仍从 S2 `logs/good/s2_1_latest.pt` 初始化（SHA256 `b3f31d1e7197654984a513ec6d9c38030a92852a09061aa748c9615670684831`）。原始 S1 文件、ETH 权重、S2 权重均未覆盖。

新服务器需将上述原始 checkpoint 单独复制到指定 `weights/a2_v10/` 路径，再用 `sha256sum weights/a2_v10/s1_stairs_round000400_96ba85a5.pt` 对照完整 SHA256。不要重新序列化或导出替代原文件；入口会拒绝 SHA 不一致的权重。

专项楼梯终验不替代 main 双教师准入。尚未学习的旧 main 运行需使用下节 `--reevaluate-teachers` 重新采样 D1/D2/D3 的 A/B 六套门禁；历史费用保留。main 的 8096 环境资源仍未验证，不能沿用专项 worktree 的资源结果。

## 从第0轮开始训练

先安装上述Python3.11依赖并激活a2环境。在已经下载权重的服务器上更新代码并运行：

```bash
git pull --ff-only origin main
conda activate a2
python -m pip install --requirement requirements-server.txt
python -m pip install --editable .
A2_PYTHON=python bash scripts/run_sds_manual.sh --mode all --device cuda:0 --num-envs 2048 --rollout 48 --seed 42 --resume-reason "服务器从第0轮训练或继续本次训练"
```

首次运行以S2教师参数初始化学生，优化器和replay从空状态开始；ETH和S1两份教师权重保持冻结。通过 G 场景教师门禁后开始D1。从头训练使用独立logs/a2_v10/server_fresh目录，历史50轮及其费用台账保留但不作为本次起点，也不恢复旧checkpoint。再次执行同一命令会恢复本次训练，而非重复从0轮开始。

D1/D2/D3轮数上限500/1000/1500，PPO上限1000（前100轮P0），每50轮保存，rollout为48步。学习并行数由--num-envs设置；教师评估每组20环境、最终评估100环境。奖励、损失、A1纠偏及 G 场景门禁标准未改变。新训练使用自己的完整轮数预算及计费台账，原费用不清除、不退款。不同N在本次已有学习后不能当成新的免费起点。

仅检查文件与配置、不启动物理采样：

```bash
A2_PYTHON=python bash scripts/run_sds_manual.sh --mode check --device cuda:0 --num-envs 2048 --rollout 48 --seed 42 --resume-reason "服务器启动检查"
```

物理协议基准来自原真实环境contract（doc/sds/reviews/v10_server_physical_contract.json），用于实际环境参数一致性校验，不是服务器资源通过证书。终端持续显示子进程日志及进度。服务器资源与教师行为门禁仍按实际结果执行。

恢复脚本拒绝覆盖不同内容的现有文件。已下载旧版本的用户可删除 server_bundle/resume50.pt.part000、part001、part002；请勿覆盖已有更新的费用台账。

楼梯教师使用上述 S1 专项训练第 400 轮，学生仍用 S2 初始化。旧源码/教师身份的执行配置或评估结果不会直接复用。已产生学习进度的旧运行需明确迁移，本次换教师不自动丢弃已有学习进度。

## 教师评估失败后重新采样

普通启动按保存状态恢复。评估子进程正常结束不等于教师通过门禁：之前已完成的失败结果也会复用，此时终端输出 `operation_result_reused`、`physical_samples_executed: 0` 和重评提示。`--resume-reason` 只是恢复说明，不会强制重跑。

学生尚未开始学习时，可以显式使用 `--reevaluate-teachers`。它先核验新教师权重与配置，将当前 N 的旧执行配置和整个运行目录（包括评估结果、逐组缓存和日志）移入 `logs/a2_v10/server_fresh/teacher_reevaluations/`，再按当前代码和教师重新执行全部教师门禁。原学习/评估台账及累计费用保留，新的采样继续计费，不继承旧资源通过结论。该入口也适用于学习前更新代码或教师导致的旧执行配置身份不匹配。存在学习费用、checkpoint 或学习操作时拒绝归档，不清除训练进度。

先只读预览，再启动（这里延续 N=8096；不代表已验证单卡训练资源）：

```bash
conda activate a2
cd ~/research/unitree_rl_mjlab_a2
env -u DISPLAY MUJOCO_GL=egl A2_PYTHON=python bash scripts/run_sds_manual.sh \
  --mode check --reevaluate-teachers --device cuda:0 --num-envs 8096 \
  --rollout 48 --seed 42 --resume-reason "S1楼梯第400轮终验通过，检查新教师重评配置"

env -u DISPLAY MUJOCO_GL=egl A2_PYTHON=python bash scripts/run_sds_manual.sh \
  --mode all --reevaluate-teachers --device cuda:0 --num-envs 8096 \
  --rollout 48 --seed 42 --resume-reason "采用S1楼梯第400轮教师，重新准入后开始双教师训练"
```

`--mode check --reevaluate-teachers` 只检查和显示归档计划，不移动文件、不启动物理采样。正式重评通过后才会进入学习；失败仍会停止，不放宽门槛。后续正常恢复请去掉 `--reevaluate-teachers`，避免重新执行教师评估；如归档过程被中断，按提示带此参数继续完成归档。
