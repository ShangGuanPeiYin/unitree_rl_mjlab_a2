# R4 实施验证记录（2026-11-30）

分支 `train/a2-multiskill-stairs`，R3 回退基线 `d628a01`。
本记录是工程验证，不是新策略技能验收。没有启动三路正式 300 轮对照，没有替换 main 教师。

## 实际检查

| 检查 | 结果 | 证据范围 |
|---|---|---|
| 全部 multiskill CPU tests | 130 passed，44.33 秒 | 模型迁移、因果触地标签、地图旋转/时延/有效格、课程、预算、恢复、选择、录像接口 |
| CLI `--mode check` | 通过 | 三路 alpha0 精确等于 S1；alpha1 前向有限；最终清单234组，预算458155160/500000000 |
| 24 环境真实控制器，6轮 | 通过，6912物理样本 | 前5轮校准，第6轮 critic/adapter 更新及逐轮 checkpoint；GPU峰值884MiB |
| 24 环境三路 alpha1 PPO | 三路均执行联合更新，配对恢复通过 | Full/Heuristic/FPM；工程强制alpha1，不能作为迁移成功证据 |
| FPM 真实16轮ring与拟合 | 768帧，25 epochs/400 optimizer updates | 修复RNG后15804训练起点；拟合前后选定CUDA RNG指纹一致；实际shadow已执行 |
| 8096环境，C3，FPM alpha1工程路径 | 48步/388608物理样本，20次联合PPO更新，恢复通过 | 峰值显存13544MiB；主机可用最低95721279488字节；进程RSS峰值24435011584字节 |
| 真实控制器停止/恢复 | 24环境第5轮停止，恢复至第6轮通过 | selected CUDA RNG=1；总charged=executed=6912，没有重复退款或改用其他GPU |
| 无显示GPU录像 | 1280×720/25fps，43.4秒，ffprobe通过 | 预测/实际足点和patch叠层可见；首次terminal后不再采样；费用2018物理样本 |

8096 测试的 alpha1 和阶段切换是明确标注的工程强制设置，预测器也不是合格发布模型。
因此没有签发正式资源准入：正式还需要正常迁移后的连续5轮alpha1 PPO；FPM还要在8096下
同时经历满16轮ring、实际拟合及shadow的资源路径。正式能力仍由冻结开发集和终验决定。

录像使用alpha0工程checkpoint，来源仍是S1桥接；该次倒下楼梯案例超时失败，不能称为训练成果。
小批FPM数据也未满足完整发布资格，shadow门槛拒绝时保持旧版本，符合实现合同。

本机证据（均被Git忽略）位于 `logs/a2_multiskill/`：

- `r4_engineering_first/`：6轮控制器日志、共享费用和 `smoke_play.mp4`。
- `r4_gpu_validation/20261130T190457_aa21253c/result.json`：三路PPO、真实ring/fit、配对恢复。
- `r4_gpu_validation/20261130T190935_f9eab347/result.json`：8096单轮PPO/恢复；该模块此后仅进行RNG隔离修正，另有小批复验。
- `r4_gpu_validation/20261130T191526_bf8f8701/result.json`：RNG修复后真实拟合、CUDA RNG不变及FPM PPO恢复。
- `r4_engineering_resume/resume_validation.json`：最后代码的真实控制器停止/恢复。

本次累计工程费用443904、播放费用2018，总charged=executed=445922、uncertain=0。
正式目录 `r4_N8096` 已仅建立实验身份与预算清单，其评价账本链接到上述共享账本，
启动正式对照时继续承接这些费用；没有先清零工程成本，也没有开始教师资格采样或正式训练。

## 独立审核与修正

环境、学习、评估分工实现后交叉审核；根据意见修改并再次复核通过：

- 统一排除三路共享教师资格耗时，避免Full臂排名受首次评估成本影响。
- FPM资源证据要求同轮满ring拟合与shadow；alpha1按实际采样时的值计算，不能用轮末刚发布的值。
- metrics在checkpoint持久化后写入并绑定SHA；重复轮先选最新attempt，首次alpha1轮数保存在checkpoint。
- 恢复后的课程判断只用checkpoint内supervisor证据，旧progress假阳性/假阴性都被测试阻断；对旧逻辑的内存反证均失败。
- map噪声混合完整seed，开发/终验实际dropout mask不同，同case跨臂可复现。
- 手动和自动终验使用同一固定目录，不能换目录重新抽取终验。
- checkpoint RNG仅访问选定CUDA设备；FPM初始化仅播种CPU，拟合不改变策略CUDA随机流。

独立审核者另外执行9项针对性回归全部通过。代码、文档与修改日志提交；权重、视频和训练产物不入Git。

## 2026-12-01 第250轮 CUDA Graph 恢复验证

通过独立启动器 `scripts/with_safe_cuda_capture.py` 回补 mjlab 上游捕获期间GC保护，
没有变更旧训练代码身份。35项相关CPU测试通过，独立复核通过；真实CPU check通过。
GPU1上验证8096环境创建、第250轮模型/Adam精确恢复、12次小环境创建/关闭，
随后实际补完原崩溃的学生A0第48组。总97.06秒，显存峰值10764MiB，未出现CUDA错误。
这验证了实际恢复路径，不是全长训练无故障保证。

前47组缓存、原checkpoint、学习费用均不变，教师物理采样为0。
第48组新增20000评价物理样本，如实记录在原共享账本；累计charged5253852，
executed5253832，历史uncertain20不退款。该组为ROUGH倒走，真实成功率0/20，
invalid_count=0；程序完成该组与策略技能达标是两件事。完整120组A0尚未完成。
本次验证完成后已退出，正式pilot未自动重启。

可查 `logs/cuda_capture_guard/gpu_recovery_validation.json` 以及
`/tmp/a2_cuda_capture_recovery_validation.log`；原第250轮checkpoint SHA为
`18473fde2e8a79b1200c364658028fc55ce7b212e2f15d523a1bea2b526470f8`。
复现入口与恢复命令见 [使用说明](multiskill_r4_run.md)。

## 2026-12-02 评分、内存与恢复修复验收

修复五项已确认问题：原地转向漂移跨指令段累计；DOWN/CHAIN返程未核验下发及请求指令；
质量不达标被二次评估误记为物理失败/未完成；rollout重复保存未使用的地图；
仅恢复待完成评估也先创建完整训练环境。质量失败的终止惩罚保留，记录新增
`physical_failure`、`task_completed`、`timeout` 以明确实际原因。

全部 `tests/test_multiskill*.py` 和 `tests/test_safe_cuda_capture.py`：
**198 passed，126.48秒**，只有已有的torch.jit弃用警告。
27种分支/alpha/学习阶段组合对比精简观测前后动作、log-prob、value、BC标签、
advantage、梯度及Adam更新后的参数，逐项精确一致。控制器回归覆盖只恢复评估、
1环境推理计时、课程晋级、RNG/采样器保留、初始化OOM时的持久化恢复点。
独立交叉审核通过，原先零漂移轨迹被误计1.393547米的反例现在计为0米；
篡改下楼指令的反例被明确拒绝。

真实GPU1、4096环境、48步、heuristic alpha=1：

| 验收项 | 结果 |
|---|---|
| 旧301检查点迁移到新代码目录 | 模型、Adam、learner/RNG、采样器、课程、账本逐项相同 |
| 第302轮PPO | 完成196608物理样本及20次联合更新，正常保存/退出 |
| 独立进程恢复第303轮 | 再完成196608物理样本及20次联合更新，正常保存/退出 |
| 本进程显存峰值 | 两次均为6412MiB（约6.26GiB），逐PID外部采样；无CUDA/OOM错误 |
| 进程RSS峰值 | 修复前单轮13932470272字节；修复后两轮最大7677669376字节（约7.15GiB） |
| 费用 | 两轮学习charged=executed=393216；历史费用保留，学习账本pending/uncertain均0 |

精简的是CPU rollout观测存储：当前配置下从10582228992减为4353687552字节，
准确减少6228541440字节（5.80078GiB）。RSS对比来自相邻轮次的真实运行，
不是同一轨迹配对性能基准；显存仍包含Warp图、物理场景和PyTorch，不能用仅PyTorch
allocated推断全进程显存。首次图执行前后的原版探针显示本进程增加2068MiB；
历史OOM当时缺少逐PID记录，无法追溯判定其他任务贡献。本次验收未复现该OOM，
也不把取消90%上限当作消除真实显存不足。

新目录：`logs/a2_multiskill/r4_N4096_heuristic_bugfix_resume301`。
源301检查点SHA256为 `f019586c83adbaa6f42ba64ec9ad2413f07ff30a6ab8e002da6710e004bdcf0a`，
原件保持不变。逐轮持久化记录在该目录的 `arms/heuristic/metrics.jsonl`；
外部显存采样为 `/tmp/a2_bugfix_gpu302.memory.json` 和 `/tmp/a2_bugfix_gpu303.memory.json`。
当前已保存第303轮；使用运行说明的命令会从第304轮继续，首次开发集评估在第400轮。

第303轮另做3例真实小环境评估（batch=1，3485物理样本，约241秒）：

| 案例 | 技能结果 | 新失败分类 |
|---|---|---|
| 平地倒走，-0.15m/s | 跟踪与方向位移不达标 | 完成1000步，task_completed=true，physical_failure=false，timeout=false，无虚假terminal_failure/incomplete_task |
| 平地站立 | 通过 | 完成1000步，无失败 |
| 两级下楼 | 未达底部，1485步超时 | task_completed=false，physical_failure=false，timeout=true；请求/下发指令校验正常 |

3例均valid，软件断言通过；逐PID显存峰值576MiB，无CUDA错误。凭据位于
`bugfix_acceptance/gpu_evaluation_checks.json`，其中明确 `complete_suite=false`。
评价历史uncertain20原样保留，本次没有新增uncertain；累计charged18066607、executed18066587。
第303轮检查点SHA256为 `1b244956cf281d91019599850967182aee504f08d82f2286b30e1517391ac2d3`。
该验收覆盖修复的程序行为，不代表全套技能已通过。没有执行完整120组开发集、
最终技能验收或长时间训练；未重跑与本次无关的历史v10整套测试。
全部验收进程已正常退出，未自动启动长训练，运行产物和权重不提交Git。

## 2026-12-03 recovery-v1训练课程和奖励修改

用户要求按第500轮失败分析修改并提供续训命令。新配置显式使用 `recovery-v1`，
在独立目录承接旧500轮；改变训练目标与A阶段预算，保留正式开发/终验条件。
非UP训练不再把历史质量失败转换为结束时的−10；真实任务失败仍处罚，
短教学任务不发终点+8。移动任务使用按命令幅度归一化的误差，DOWN新增一次性
有序支撑段进度奖（单次下行累计最多1）。UP原奖励逐项保持，包括质量失败惩罚。

FLAT/ROUGH/STAND教学回合240–400步随机错峰，固定一条指令；专用短时长评分
明确标注训练用途。A基础阶段先用平地学习六个弱方向，完整A开发集的这六组通过才
解锁真正下楼/粗糙地形。正式A0/C3/qualification/final清单与修改前SHA完全相同；
final仍23400例、`a6730e8b8451b0689ec209f0652b171fd297793d3acea4fbe22de10ea6e46b05`。

critic新增16维任务上下文（10个阶段one-hot、1个保留槽、2个时钟、下楼分段比例、
历史质量失败、稳定持续比例），经零初始化线性分支进入原首层；actor输入保持。
策略与价值梯度分别裁剪到1，新增实际速度、误差、奖励项、终止原因和分项梯度日志。

最终CPU套件 `tests/test_multiskill*.py tests/test_safe_cuda_capture.py`：
**241 passed，131.69秒**，只有已有torch.jit警告。独立审核补查了完整准入证据、
短课程评分、UP奖励、真实奖励统计接线及预算哈希。真实500检查点的模型、49份已有
Adam状态、随机状态、课程失败历史和全部费用均保留；新增参数初始为零，
导入前后actor动作和critic初值精确一致。迁移不会将失败改成通过。

源检查点SHA256为 `a360f0eb3a6639bc8002804ce65c5f42e8c801b141f1d743f5edd2e17a4a4788`，
代码指纹为 `1ac26ba607b4084b21753d62ec034b1ca601b9f2880f649100c6032bb0f2e719`。
A阶段保留500轮，新增最多1000轮；总轮数上限5000。A学习额度
155904000/352512000，历史宽度偏移57600000保留。未来评价最坏计划
359404040，加历史23472247，总382876287/500000000，重试余量117123713。
重复恢复不重复加额度，也不复用旧代码评分缓存。

真实GPU1、4096环境、48步的正常训练及独立进程恢复均通过：

| 验收项 | 第501轮 | 独立进程恢复第502轮 |
|---|---|---|
| 物理采样 | 196608 | 196608 |
| PPO更新 | 20 | 20 |
| 本进程显存峰值（外部逐PID采样） | 6450MiB | 6448MiB |
| 进程RSS峰值 | 7668244480字节 | 7665147904字节 |
| 保存/退出 | 成功，无CUDA错误 | 成功，无CUDA错误 |

两轮新增学习charged=executed=393216，学习pending/uncertain均0。
新目录为 `logs/a2_multiskill/recovery_v1_N4096_heuristic_from500`，
最新持久化恢复点为 `arms/heuristic/round_000502_001.pt`，SHA256为
`bf225112d41f5ce1919ea1177cb2eccc8bebe8cb8e31416769afb1eb53a69037`。
重复启动运行文档命令会从503轮继续，下一次完整开发集评估在600轮。
外部显存凭据为 `/tmp/a2_recovery501.memory.json`、`/tmp/a2_recovery502.memory.json`。

另从502轮模型在24环境执行11个短rollout，共12672物理样本；覆盖短回合结束/重置、
16维critic上下文、PPO有限值更新，以及工程强制motor_level=1后的真实DOWN/ROUGH路径。
该测试仅更新内存中的模型，不保存正式训练进度，不作为自然课程晋级或技能通过证明。
逐PID显存峰值830MiB，退出码0；源500轮和正式502轮文件SHA均保持不变。
样本全部记入evaluation账本的engineering用途：总charged23484919、executed23484899，
历史uncertain20原样保留；engineering累计456576、无新增uncertain。
凭据位于新目录的 `recovery_acceptance/engineering.json`，外部采样为
`/tmp/a2_recovery_engineering.memory.json`。

以上验证证明修改后的采样、学习、评分边界、保存和恢复路径可运行。
尚未执行新模型完整120组开发集、长期收敛或最终技能验收，不能据此宣称倒走、侧移、
转向或下楼已学会。验收进程均已退出，未自动启动长训练；原目录、GPU0任务未改，
权重、账本和运行产物不提交Git。

## 2026-12-05 匹配当前内核驱动的进程级启动适配

系统于12月4日06:58自动将NVIDIA用户库从580.178.04升级到580.196.07，
内核仍运行580.178.04，原训练因NVML查询失败停止。最新完整检查点为773；
中断前的774轮已执行并计费但没有保存，恢复会重新执行该轮，历史费用不退款。

新增 `scripts/with_matched_cuda_driver.py`，在导入任何GPU库前以独立子进程探测
CUDA/NVML/EGL。系统可用时使用系统；不可用时只选与当前内核完全一致的已审核库。
私有环境经 `execve` 进入原安全捕获入口，PID、信号、参数和下游退出状态保持。
不修改系统包或内核模块，不重启，不更改训练算法、评分、检查点身份或资源执行锁。

本机私有目录 `logs/nvidia_runtime/580.178.04` 来自Canonical签名归档：
20261001T000000Z、jammy-updates、amd64，三个580.178.04包compute/gl/extra。
验证Ubuntu归档签名key指纹 `F6ECB3762474EDA9D21B7022871920D1991BC93C` 后，
逐级验证InRelease中的Packages.xz SHA、索引中的deb SHA、解包后13个ELF及
13个相对链接和EGL配置。没有从临时播放目录复制库，没有运行包安装脚本。
目录同分区原子发布并拒绝覆盖已有目标；库二进制不提交Git。
完整清单见 `scripts/nvidia_runtime_580.178.04.json`，SHA256为
`8bba21f23485ed8c257633a4bb2c8b89cfa5a903d2cc2ae556d85c0c9e0a076a`。
该SHA固定于入口源码，启动时重新检查清单、内容、内部链接及实际加载路径。

独立审核后，原安全捕获测试及新入口测试合计 **45 passed，0.13秒**。
覆盖系统可用/故障回退、版本或哈希不符、缺文件、目录外链接、未审核库、CPU模式
及原CLI缩写、含空格路径、父环境保持、系统恢复后的旧覆盖清理、真实exec同PID及
退出码传递。没有改动训练源码与其测试，训练指纹仍为
`1ac26ba607b4084b21753d62ec034b1ca601b9f2880f649100c6032bb0f2e719`；
无需重新绑定目录或重跑未改动的全部算法套件。

真实 `--probe-only` 从原系统NVML错误18自动回退成功，CUDA识别两张卡，
实际映射的libcuda、NVML、NVIDIA EGL均来自持久私有目录，GPU1 UUID与原训练一致。
第774轮4096×48实际续训已完成196608样本和20次PPO更新，保存与退出成功；
本进程显存峰值6452MiB，其他GPU1计算进程同时占用2478MiB，进程RSS峰值
7664123904字节。遥测无错误，90%门槛未恢复。

独立新进程随后恢复并完成775轮，同样196608样本、20次PPO更新、正常保存/退出；
本进程显存峰值6450MiB，RSS峰值7670398976字节。两轮新增学习charged=executed
393216，学习pending/uncertain均0；heuristic/A累计210167808，已失败的旧774费用保留。
源773文件SHA复核不变，最新 `round_000775_001.pt` SHA256为
`718030d178815a349bb05ecf4f25ca31d0f20afd30fa6fa75dcc37f5fcf160d0`。
当前命令从776继续，下次完整开发集评估800。两次均从清除LD_LIBRARY_PATH和EGL覆盖
的环境启动，验证了真实系统故障后的自动选库，而非依赖调用者预设正确环境。

持久验收凭据为原运行目录 `driver_acceptance/20261205.json`；外部逐PID显存原始记录为
`/tmp/a2_driver_resume774.memory.json` 和 `/tmp/a2_driver_resume775.memory.json`。
此次证明驱动适配、正常采样更新、保存及恢复可用，不代表弱技能已达标或完整终验通过。
没有自动启动长训练，没有终止其他任务，也没有修改系统自动更新设置。
