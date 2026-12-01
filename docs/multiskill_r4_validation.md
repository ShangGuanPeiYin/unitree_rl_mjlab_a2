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
