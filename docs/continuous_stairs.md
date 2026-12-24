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
| baseline | 无 | 原版 | 无 |
| transfer | 有 | 原版 | 无 |
| support | 有 | 增强 | 无 |
| specialist | 有 | 增强 | 5 级 65%，长楼梯 20% |

近入口从距楼梯区 0.5～1 m 的上平台启动，其余从 3 m 启动。全部保留出楼后 3 m 的平地。没有经过验证的中途状态，暂不从楼梯中段重置。每条腿从原踏面卸载到 5 N 以下、净空超过 8 mm 持续两帧，随后在相邻下一级持续三帧稳定承重至少 15 N，首次换阶计 0.15。前后足组均覆盖的连续级数每增加一级计 0.30。被动或错误换阶每次扣 0.20。完成奖励 2 分使用在线近似判据。连续项乘 0.02，事件项只结算一次。日志中的 active、passive、paired、short_support 及各奖励均按环境控制步平均。

五级楼梯从 4、8、12、16、18 到 20 cm，随后固定 20 cm 提升至 10、15、20 级。4 cm 使用 −0.20 m/s，其余使用 −0.25 m/s。阶段开始保存 initial 探测，前 100 轮每 25 轮、之后每 100 轮及预算末进行探测。固定 128 环境、种子 4711、完整路线、动作均值。连续两次训练后探测通过率至少 95% 才晋级，20 级要求至少 90%。总预算耗尽即停止，finished.json 的 complete 表示所有阶段是否通过。candidate 可能为零通过，promoted 才表示通过阶段探测。严格验收仍用 audit.evaluate，首回合逐帧留档。独立复评使用新种子，不用晋级结果代替。

## 与原 P3 组合评估

仅对可信本地 P3 文件使用 --p3。以下示例用原 omni/best.pt，可换成实际基准 P3。正向上楼用纯正向指令和真实路线误差，保持冻结 P2 分支。平地使用原 P3。倒退时以两次新鲜地图观测确认后方连续下降，10 帧渐变，检测机身前后覆盖范围恢复平坦后退回原策略。每个环境重置时清除切换状态。原 P3 单独采样 −0.8 到 1.2 m 的地图，专家使用 ±1 m。统计 entered 和 returned，分别表示首回合进入专家和结束时已退回的回合数。检查这两项及逐例失败原因，不能用仅专家通过率替代组合验证。

```bash
base=logs/a2_v10/p3_omni_reverse_B41/omni/best.pt
expert=logs/a2_stairs/down_run/promoted_8.pt
python -m scripts.evaluate_stairs logs/a2_stairs/paired_up --p3 "$base" --checkpoint "$expert" --direction 1 --levels 5
python -m scripts.evaluate_stairs logs/a2_stairs/paired_down --p3 "$base" --checkpoint "$expert" --direction -1 --levels 20
```

评估默认 20 cm、0.25 m/s、500 例。4 cm 复评添加 --rise 0.04 --speed 0.20。省略 --p3 时仅运行专家，不提供原有上楼能力。组合控制器目前用于仿真评估，尚未验证传感器、实机或部署切换。
