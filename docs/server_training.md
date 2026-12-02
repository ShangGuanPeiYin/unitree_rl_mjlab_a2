# A2 v1.0 服务器文件

Linux、Python 3.11、NVIDIA GPU/兼容驱动、GitHub CLI（gh）。依赖版本见 requirements-server.txt；系统需提供 EGL/OpenGL 运行库。

## 当前场景范围：仅 G

按 2026-11-29 用户要求，当前 V10 已去掉 U 场景。DAgger/PPO 训练采样、setup 验收、学生阶段验收及最终验收统一只使用 G；平台下方保留地面，平台外侧在该地面范围内可测到下方高度。有限地形范围以外仍可出现无效高程格子。

| 课程 | 每套场景组数 | A/B 每套案例数（每组 20 次） |
|---|---:|---:|
| D1 | 82 | 1640 |
| D2 | 118 | 2360 |
| D3 / PPO | 172 | 3440 |

DAgger/PPO 最终验收各 17200 个案例（每组 100 次）。保留的 G 案例身份、初始状态、速度、尺寸、通过门槛不变；原方案的71次评估上限保留作历史记账；当前入口禁止原教师新增评估，仅执行setup和学生所需验收。原累计评估上限 1685390840 保留，历史费用继续计入，不退款或额外赠送预算。学习轮数与每轮步数不变。

旧 G/U 运行配置及 checkpoint 不会被当作新 G 配方直接恢复；显式输入 U 地形会报错。当前尚未开始学生学习的旧运行将归档配置与状态，保留教师证据和费用，迁移到过渡协议；不会重评原教师。已进入学习的旧运行拒绝自动迁移。场景变更记录见 [G 场景用户覆盖说明](../doc/sds/reviews/v10_grounded_only_user_override_20261129.md)。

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

这份终验只证明上楼梯及登顶，不声明新 S1 的平台行走、停车能力。main 的 `S_ROUTE` 在登顶前使用新 S1；平地、独立平台由 ETH 负责；连续楼梯路线在登顶后先由 setup 过渡策略稳定状态，再交给 ETH 行走/停车。学生仍从 S2 `logs/good/s2_1_latest.pt` 初始化（SHA256 `b3f31d1e7197654984a513ec6d9c38030a92852a09061aa748c9615670684831`）。原始 S1 文件、ETH 权重、S2 权重均未覆盖。

新服务器需将上述原始 checkpoint 单独复制到指定 `weights/a2_v10/` 路径，再用 `sha256sum weights/a2_v10/s1_stairs_round000400_96ba85a5.pt` 对照完整 SHA256。不要重新序列化或导出替代原文件；入口会拒绝 SHA 不一致的权重。

## 当前执行流程：教师证据复用 → setup → DAgger → PPO

本次只交付代码与命令；正式训练由用户手动启动。

按 [2026-11-30 用户批准方案](../doc/sds/reviews/v10_setup_user_override_20261130.md)，原教师不再重评。
入口先归档尚未学习的旧配置和控制器至 `logs/a2_v10/server_fresh/transition_migrations/`，
保留原评估记录和共享费用台账。已有兼容案例用于相对比较；缺失或评分协议已改变的参考组
明确标记 `reference_status=unavailable`，执行绝对门槛，绝不为补参考再次采样原教师。
PPO 相对已接纳 DAgger 学生的保持检查继续执行。旧 D3 失败不会改写成教师准入通过。

默认使用8096环境、GPU0，不先运行小规模试训或资源探针。GPU通过实际CUDA UUID绑定，
正确处理CUDA_VISIBLE_DEVICES。按用户要求已删除GPU/进程显存和主机可用内存门槛，
不设固定值或百分比限制；统计只作日志，遥测不可用也不会阻断训练或验收。
GPU1占用不会被算入GPU0。实际CUDA/仿真错误仍会报告。

只读检查：

```bash
conda activate a2
cd ~/research/unitree_rl_mjlab_a2
CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl python scripts/run_a2_v10_formal.py --mode check --num-envs 8096
```

仅训练/恢复过渡策略，验收通过后停止：

```bash
CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl OMP_NUM_THREADS=2 \
  python -u scripts/run_a2_v10_formal.py --mode setup --num-envs 8096
```

完整流程，setup通过后自动进入学生训练：

```bash
CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl OMP_NUM_THREADS=2 A2_PYTHON=python \
  bash scripts/run_sds_manual.sh --mode all --device cuda:0 --num-envs 8096 --rollout 48 --seed 42
```

同一命令用于恢复。已因旧资源门槛停止且尚无采样/更新的setup恢复点会自动完成
明确的源码兼容迁移，checkpoint原字节和已用时间、费用保留，不需删除目录或重评教师。`--mode teachers`只读取现有教师证据，物理采样为零；
`--reevaluate-teachers`现已拒绝。不要删除profile、时间台账或费用台账来重置预算。

setup使用独立的残差actor及critic，两个原教师冻结；真实执行完整爬楼前缀，
登顶不重置关节、接触、观测历史或地图，最多1秒过渡，稳定连续5帧才交给ETH。
ETH接管后2秒的真实折扣回报用于训练setup的最后一个动作。爬楼、尾段及padding
计入物理成本，只有完成的setup轨迹进入PPO。每5次更新评估A：81组×20例、
逐组≥18；A过后固定checkpoint执行独立B。B失败即停，不据此继续调参。
两小时累计限时包括采样、优化与验收；恢复不重置，异常退出未关闭的活动时间保守计费。
到时保存并停止；只有A/B通过才签发setup证书并允许学生学习。

记录位于 `logs/a2_v10/server_fresh/dynamic_N8096/setup/`：

- `latest.pt`及校验旁文件：模型、优化器、RNG、轮次、累计时间/费用。
- `time_budget.json`、`setup_costs.jsonl`：累计时间与物理样本台账；验收继续计入共享`evaluation_costs.jsonl`。
- `updates.jsonl`、`collection_progress.jsonl`、`resource_report.json`：训练、真实爬楼采样和资源状态。
- `round_*/acceptance_{A,B}/`：固定案例、数值轨迹及每组结果。
- `certificate.json`：仅A/B通过后存在；恢复复用证书，不重训、不重评原教师。

setup恢复会重新连续爬楼，`env.state_dict`不是物理状态快照。checkpoint或教师/协议身份
改变会拒绝继续，不能用旧证书批准新权重。D1/D2登顶结束保持不变，D3/PPO连续路线
增加setup状态，盲走首米从实际交接点开始计分；总路程、停车位置及后续阈值保持。

学生仍从S2初始化，DAgger D1/D2/D3上限500/1000/1500轮，PPO上限1000轮（前100轮P0），
rollout48，每50轮保存。学生最终仍每组100例、逐组≥95。学生checkpoint、模型权重和视频不加入Git。

## 2026-12-02 main 评估卡住后的恢复

第200轮学生权重已保存，A集82组执行完成；B集停在第57组第16个控制步，
持续34小时没有新增采样。控制器原先直接无限等待子进程，是已确认的故障处理缺陷。
原进程退出后未取得native栈，不能认定某个CUDA操作是唯一根因；同时回补已安装
mjlab1.2.0缺少的上游CUDA Graph捕获期间GC保护，降低旧GPU图对象析构干扰捕获的风险。

当前恢复入口：

```bash
conda activate a2
cd ~/research/unitree_rl_mjlab_a2
env -u DISPLAY CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl OMP_NUM_THREADS=2 \
  python -u scripts/run_main_with_watchdog.py \
  --mode all --device cuda:0 --num-envs 8096 --rollout 48 --seed 42 \
  --resume-reason "修复评估卡死，保留D1第200轮和已完成B组证据"
```

第200轮checkpoint保存了1个可见CUDA设备的RNG状态；上述命令保持GPU0单卡可见，避免恢复时额外初始化GPU1上下文。

此入口原样转发原main参数，并将子评估进程纳入父进程看门狗。每30秒报告环境初始化、
组ID、控制步、已完成步数和停滞时长；每个实际init/step开始与结束更新心跳。
首次仿真步之前允许900秒初始化停滞；开始步进后固定使用300秒无进展阈值，后续换组不回退。超时记录`worker_stalled`，请求Python堆栈后发送SIGTERM，
最多再等15秒后SIGKILL，只清理该启动器独立创建的子进程会话，不自动重试。
学习worker保留GC保护但不套用评估步骤超时，避免把耗时PPO更新当作评估卡死。
Ctrl+C同样清理自己的子进程。GPU1多技能任务不属于该会话。

启动器、每个子进程的源码/依赖SHA和包版本、原实验代码指纹、参数及运行凭据记录在
`logs/main_runtime_guard/`，并有独立heartbeat与stalled诊断。未知mjlab源码明确拒绝保护，
不自动升级依赖。原`src`、旧训练入口和评分器均不改，原实验身份、checkpoint与setup
证书保持可恢复；新运行时组件由独立SHA记录。直接运行旧入口不会启用这些保护。

本次B集前56组保存的1120条终止轨迹已用原评分器重新计算；全部成功，重构物理样本
2083640，与原进度精确一致。`scripts/recover_main_evaluation.py` 默认只读，显式`--apply`
才在持有控制器/GPU锁时新增严格绑定模型、场景、评分、物理和setup身份的缓存。
恢复凭据保存原始trace哈希及原snapshot；资源报告明确不完整、observe_only、未知GPU
峰值为null，未伪造资源通过。原轨迹、权重和账本不改，新增恢复采样/退款均为0。
这是本次56组专项恢复工具，恢复完成后不用再次运行；不适用于任意后续中断。

重新启动会复用第200轮、A集结果和B集56组恢复缓存，新物理采样从第57组开始。
上次未确认的20个预留样本按原规则保守计费，不退款、不改成已执行。教师不重评。
正式训练仍由用户手动启动；修复诊断不代表整套B集通过或长期无故障保证。

本机修复验证：36项CPU回归通过，包含真实停滞子进程、忽略TERM的后代、
Ctrl+C清理与恢复证据篡改拒绝；独立审核通过。新入口`--mode check`通过且executed=false。
GPU0使用原第200轮模型与第57组相同20案例，完成1931控制步、20/20通过；
耗时223.99秒、追加38620物理样本到原共享评价账本，历史uncertain20保留。
该单组验证写在`logs/main_runtime_guard/step57_recovery_probe/`，明确diagnostic_only，
不会冒充完整B集验收或自动重启训练。正式恢复仍从第57组采样。
