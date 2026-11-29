# S1 楼梯专项 PPO

本分支从固定的 `logs/good/s1_latest.pt` 继续训练楼梯教师，独立于原 SDS 学生训练入口。
源权重 SHA256 为 `efa9caa8ce99e2cdff967212063e198b7ae68a6415727083b1db027f615ead24`，不覆盖源文件。
新权重、台账、评估和视频写入 `logs/s1_stairs/s1_width_8096/`，不进入 Git。

## 启动与恢复

```bash
conda activate a2
cd ~/research/unitree_rl_mjlab_a2_s1_stairs
env -u DISPLAY MUJOCO_GL=egl python scripts/train_a2_s1_stairs.py --mode check
env -u DISPLAY MUJOCO_GL=egl python scripts/train_a2_s1_stairs.py \
  --mode train --device cuda:0 --num-envs 8096 --rollout 48 --rounds 2000 --seed 42
```

同一命令自动恢复本目录最新的完整 checkpoint。第一次运行从第 0 轮开始；中断后的物理 episode 重新开始，模型、Adam、随机数状态、课程及采样器继续恢复，历史物理采样不退款。
配置、源码、依赖版本或 S1 身份变化会拒绝混用旧目录。多个 worktree 与原项目共用 GPU 执行锁。

前 5 轮计入 2000 轮；必须完成实际采样、更新、落盘和模型/Adam/RNG 恢复核验，才准许继续。整个运行持续检查 GPU 总占用不超过 90%，主机可用内存不少于 8 GiB。失败停止，不自动减少环境数量。
若需仅完成前 5 轮后退出，可增加 `--stop-after 5`，随后去掉该参数运行相同命令继续。

```bash
tail -f logs/s1_stairs/s1_width_8096.console.log
cat logs/s1_stairs/s1_width_8096/progress.json
cat logs/s1_stairs/s1_width_8096/resource_admission.json
```

`s1_width_8096.console.log` 由启动时的 shell 重定向创建，放在运行目录外；训练器自身写 `progress.json`、`metrics.jsonl`、`status.json`。新运行目录必须不存在或为空，程序会先写身份记录。
最大物理学习采样数为 777,216,000，包括保留任务。崩溃遗失的 rollout 仍占额度，因此有崩溃时可能无法完成全部 2000 次更新；程序会如实报告额度耗尽。

## 地形和课程

仅 G 场景。楼梯宽 0.8 m，台阶高/深均 0.2 m，薄踏板厚 0.01 m，10/20/40 级，速度 0.3/0.5/0.6 m/s。顶部平台长 14 m，宽度每次 episode reset 单独采样并保持到该 episode 结束。所有 N/速度组合循环均衡分配新 episode。

| 轮数 | 顶部平台宽度采样 | 更新 |
|---|---|---|
| 1–50 | 20% 为 0.8 m，20% 为 1.2 m，60% 连续均匀 0.8–1.2 m | 仅 critic |
| 51–200 | 同上 | PPO + 保留 BC |
| 201–500 | 20% 为 0.8 m，20% 为 1.2 m，60% 连续均匀 0.8–2.4 m | PPO + 保留 BC |
| 501–2000 | 20% 为 0.8 m，20% 为 4.0 m，60% 连续均匀 0.8–4.0 m | PPO + 保留 BC |

真实 MuJoCo/Warp 的 box `geom_size`、`geom_rbound`、`geom_aabb` 与高程图、支撑边界、通道边界、登顶判定及录像几何使用同一宽度。不是仅改变地图或离散地形编号。

8096 环境中 7286 个执行楼梯策略，810 个由冻结 S1 驱动保留任务：F_WALK/F_STAND/F_STOP/P_WALK/P_STOP 各 162 个。保留轨迹不进入 PPO 比率、价值损失或优势归一化，仅用于 `0.1 × mean((mu_new - mu_S1)^2)`。

## 奖励和学习器

原速度、姿态、进度、足端等奖励及终止条件保持。只在 CLIMB 阶段新增非足端接触惩罚：

```text
-0.02 × mean_over_4_substeps(
    min(sum_over_nonfoot_links(I(force_norm > 10 N) × (1 + min(duration / 0.1 s, 1))), 4))
```

每个物理子步 0.005 s；控制步 0.02 s。连续奖励只乘一次 dt。原持续碰撞 0.1 s、机身接触、姿态/掉落/边界/超时失败条件不放宽；登顶仍为原两帧判定，没有额外停车 2 s 条件。frame 提供各 link 接触峰值/持续时间、足端高度和下一台阶边缘距离供后续诊断。

Actor、地图/历史编码器和归一化参数完整继承 S1；归一化冻结。Critic 继承编码器和隐藏层，仅清零最后价值输出层。Adam 重新初始化，不读取旧 optimizer、课程门禁或旧费用。

| 参数 | 值 |
|---|---|
| 学习率 / Adam | 3e-5 / betas=(0.9,0.999), eps=1e-8, weight_decay=0 |
| rollout / epochs / minibatches | 48 / 5 / 4 |
| GPU microbatch | 256，CPU 保存 rollout，直接索引 microbatch |
| gamma / GAE lambda | 0.99 / 0.95 |
| policy clip / value clip / value coefficient | 0.2 / 0.2 / 1 |
| entropy coefficient / max grad norm | 0.003 / 1 |
| 动作 std | 继承 S1；联合更新时限制 0.05–0.30 |
| approximate KL | 超过 0.02，丢弃该 batch 梯度并停止本轮后续 PPO 更新 |

每 50 轮、课程边界和显式停止点保存完整状态。已完成的 round checkpoint 不覆盖；`latest.pt`、`best.pt` 是原子更新指针。保存执行 SHA/ZIP CRC 校验，恢复校验身份、外部台账及有限模型状态。

## 评估、选优与视频

每 200 轮运行 27 组 × 20 次开发评估：宽 0.8/1.2/4.0 m × 3 种级数 × 3 种速度；配对初始状态相同，源 S1 参考缓存绑定 checkpoint、源码、依赖、设备和完整案例清单。

同时运行 37 组 × 100 次保留评估：10 组平地，9 组平台行走，18 组平台停止。相对原 S1，总成功率下降不得超过 2 个百分点，任一组下降不得超过 5 个百分点。满足保留要求后，先按最差楼梯组成功率、再按均值选择 `best.pt`。

训练结束仅对选出的 best 做最终楼梯验收：0.8/1.0/1.2/1.6/2.4/3.2/4.0 m × 3 种级数 × 3 种速度，共 63 组，每组 100 次且每组至少 98 次通过。失败、超时均计入分母；报告 Wilson 95% 区间和失败原因。开发、最终案例使用不同随机流。最终不达标会保留真实结果，不自动替换原教师。

```bash
# 配对最终验收（可用 --suite dev 或 keep）
env -u DISPLAY MUJOCO_GL=egl python scripts/train_a2_s1_stairs.py --mode eval --suite final

# 录制 best，默认 G、10级、顶部4m、速度0.3m/s；文件需不存在
env -u DISPLAY MUJOCO_GL=egl python scripts/train_a2_s1_stairs.py \
  --mode play --video logs/s1_stairs/s1_width_8096/play.mp4
```

可指定 `--checkpoint <路径>`，或 `--case-json <完整案例JSON>` 复播选定案例。视频保存首个终止帧并停留 3 s，同时保存动作/观测 trace、qpos/qvel、实际宽度 MJB 和身份记录。评估/视频单独记账，不消耗学习额度。原教师、权重与主分支不自动替换或合并。

## 验证

```bash
python -m pytest -q tests/test_s1_stairs*.py
A2_S1_GPU_TEST=1 python -m pytest -q tests/test_s1_stairs_environment.py
```

允许 `--diagnostic --num-envs 20 --rounds 2 --output <新目录>` 做独立实现检查；这种运行不具备正式训练/最终验收资格。真实 GPU 验证及资源结果以本次 `logs/codex_changes.md` 记录和运行目录为准，单元测试不代表训练成功率达到目标。
